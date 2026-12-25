"""Boundary tests for the cutoff, leakage and evaluation-label rules, on both backends."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from revamp.db.repository import Repository
from revamp.db.shared import RecallScope
from revamp.db.sqlite_store import SQLiteRepository
from revamp.eval.dataset import build_dual_track_dataset, case_search_scope
from revamp.eval.gates import evaluate_g0_zero_leakage
from revamp.ingest.leakage import LEAKAGE_PATTERNS, detect_leakage_tokens
from revamp.ingest.maude import transform_maude_event
from revamp.models import (
    BoxH9LinkRecord,
    MaudeIngestBundle,
    OemAliasRecord,
    RecallEventRecord,
    SearchFilters,
    WatermarkRecord,
)
from revamp.retrieval.embeddings import DeterministicHashEmbedder, backfill_embeddings
from revamp.retrieval.hybrid import SUPPORTED_MODES, HybridRetriever
from test_eval_integrity import VENT_K, _events, _keys, _seed_recall, _vent_event
from test_eval_integrity import repo as repo  # both backends

DAY = timedelta(days=1)
CUTOFF = date(2024, 1, 1)


def _report(key: str, received: date, text_key: int | None = 1) -> MaudeIngestBundle:
    bundle = _vent_event(key, VENT_K, "NEWPORT")
    bundle.event.date_received = received
    bundle.event.earliest_text_key = text_key
    return bundle


def _watermark(day: date, median: int, highest: int) -> WatermarkRecord:
    return WatermarkRecord(
        date_received=day,
        min_mdr_text_key=0,
        median_min_key=median,
        max_mdr_text_key=highest,
        sample_count=1,
    )


def _visible(repo: Repository, cutoff: date | None) -> set[str]:
    """Return what every read path shows at `cutoff`, after checking that they agree."""
    filters = SearchFilters(k_number=VENT_K, as_of_date=cutoff, query_text="touchscreen froze")
    keys = {event.mdr_report_key for event in repo.get_asof_events(filters)}
    assert repo.count_asof_events(filters) == len(keys)
    assert sum(b.count for b in repo.get_timeline(filters)) == len(keys)
    entity = repo.resolve_entity(k_number=VENT_K, as_of_date=cutoff)
    assert (entity.total_mdrs_as_of if entity else 0) == len(keys)
    vector = DeterministicHashEmbedder(dim=384).embed_query("touchscreen froze")
    assert {key for key, _ in repo.search_bm25(filters)} == keys
    assert {key for key, _ in repo.search_exact_code(filters, ["UNIT"])} == keys
    assert {key for key, _ in repo.search_dense(filters, vector, exact=True)} == keys
    return keys


def test_every_read_path_applies_the_same_date_and_watermark_cutoff(repo: Repository) -> None:
    repo.upsert_maude_batch(
        [
            _report("1", CUTOFF - DAY, 100),
            _report("2", CUTOFF, 100),
            _report("3", CUTOFF - DAY, 101),
            _report("4", CUTOFF - DAY, None),
        ]
    )
    backfill_embeddings(repo, DeterministicHashEmbedder(dim=384))
    assert _visible(repo, None) == {"1", "2", "3", "4"}
    # Without a watermark only the received date can be checked.
    assert _visible(repo, CUTOFF) == {"1", "3", "4"}

    # The first calibrated day on or after the cutoff sets the limit, through its median.
    repo.upsert_watermarks([_watermark(CUTOFF, 100, 900), _watermark(CUTOFF + DAY, 500, 900)])
    assert repo.get_watermark_for_date(CUTOFF) == 100
    assert _visible(repo, CUTOFF) == {"1"}
    # After the last calibrated day, its highest key is the limit.
    assert repo.get_watermark_for_date(CUTOFF + 2 * DAY) == 900
    assert _visible(repo, CUTOFF + 2 * DAY) == {"1", "2", "3"}


def test_a_flagged_report_is_invisible_everywhere(repo: Repository) -> None:
    flagged = _report("2", CUTOFF - DAY)
    flagged.event.leakage_flagged = True
    repo.upsert_maude_batch([_report("1", CUTOFF - DAY), flagged])
    backfill_embeddings(repo, DeterministicHashEmbedder(dim=384))
    assert _visible(repo, None) == _visible(repo, CUTOFF) == {"1"}
    assert set(repo.fetch_events_by_keys(["1", "2"])) == {"1"}
    assert [key for key, _ in repo.get_indexed_texts()] == ["1"]
    assert repo.count_events_by_quarantine() == (1, 1)
    # Before entities are built, the device list counts the reports themselves.
    assert [device["mdr_count"] for device in repo.list_top_entities()] == [1]


def test_a_flagged_report_is_neither_indexed_nor_embedded() -> None:
    """Every read hides flagged reports anyway. This keeps them out of the indexes as well."""
    flagged = _report("2", CUTOFF - DAY)
    flagged.event.leakage_flagged = True
    repo = SQLiteRepository(":memory:")
    repo.init_schema()
    repo.upsert_maude_batch([_report("1", CUTOFF - DAY), flagged])
    indexed = repo._conn.execute("SELECT mdr_report_key FROM maude_events_fts").fetchall()
    assert indexed == [("1",)]
    assert len(repo.get_missing_embedding_texts()) == 1

    # A report that is flagged when it is loaded again leaves the index.
    flagged.event.mdr_report_key = "1"
    repo.upsert_maude_batch([flagged])
    assert repo._conn.execute("SELECT COUNT(*) FROM maude_events_fts").fetchone() == (0,)
    repo.close()


def test_current_problem_codes_are_left_out_of_historical_views(repo: Repository) -> None:
    bundle = _report("1", CUTOFF - DAY)
    bundle.event.product_problems = ["Battery Problem"]
    repo.upsert_maude_batch([bundle])
    backfill_embeddings(repo, DeterministicHashEmbedder(dim=384))
    retriever = HybridRetriever(repo, DeterministicHashEmbedder(dim=384))
    for cutoff, expected in ((None, ["Battery Problem"]), (CUTOFF, [])):
        filters = SearchFilters(k_number=VENT_K, as_of_date=cutoff)
        assert repo.get_asof_events(filters)[0].product_problems == expected
        assert retriever.search(filters).hits[0].product_problems == expected
        filters.query_text, filters.exact_codes = "touchscreen froze", ["UNIT"]
        for mode in SUPPORTED_MODES:
            assert retriever.search(filters, mode).hits[0].product_problems == expected, mode


def test_a_recall_is_visible_from_its_publication_day(repo: Repository) -> None:
    repo.upsert_recall_events(
        [
            RecallEventRecord(
                res_event_number="1",
                recall_number="Z-0001-2024",
                product_code="CBK",
                k_numbers=[VENT_K],
                event_date_initiated=CUTOFF - 60 * DAY,
                recall_initiation_date=CUTOFF - 50 * DAY,
                report_date=CUTOFF,
            )
        ]
    )
    assert repo.get_linked_recalls(RecallScope(k_numbers=[VENT_K]), as_of_date=CUTOFF - DAY) == []
    assert len(repo.get_linked_recalls(RecallScope(k_numbers=[VENT_K]), as_of_date=CUTOFF)) == 1


def test_box_h9_links_match_on_id_or_on_firm_within_45_days(repo: Repository) -> None:
    offsets = {"1": -46, "2": -45, "3": 0, "4": 45, "5": 46}
    bundles = []
    for key in (*offsets, "6", "7", "8"):
        bundle = _report(key, CUTOFF)
        kind, identifier, fei, day = {
            "6": ("cfr806_fei_date", "2222222-X", "2222222", CUTOFF),  # another firm
            "7": ("z_number", "Z-0001-2024", "", None),
            "8": ("res_event", "94228", "", None),
        }.get(key) or (
            "cfr806_fei_date", f"1111111-{key}", "1111111", CUTOFF + offsets[key] * DAY
        )
        bundle.box_h9_links = [
            BoxH9LinkRecord(
                mdr_report_key=key,
                raw_value=identifier,
                link_type=kind,  # type: ignore[arg-type]
                normalized_id=identifier,
                fei_number=fei,
                cr_date=day,
            )
        ]
        bundles.append(bundle)
    repo.upsert_maude_batch(bundles)
    find = repo.get_h9_positives_for_recall
    assert find("", firm_fei_number="1111111", initiation_date=CUTOFF) == {"2", "3", "4"}
    assert find("94228", ["Z-0001-2024"]) == {"7", "8"}
    # An id of one kind never matches a link of the other kind, and nothing given matches nothing.
    assert find("Z-0001-2024", ["94228"]) == set()
    assert find("", firm_fei_number="1111111") == set()


def test_track_1_positives_were_on_file_before_the_recall(repo: Repository) -> None:
    linked = _events(100, 4, VENT_K, "NEWPORT", "94228")
    for bundle, (received, text_key) in zip(
        linked, [(-1, 100), (0, 100), (-1, 101), (-1, None)], strict=True
    ):
        bundle.event.date_received = CUTOFF + received * DAY
        bundle.event.earliest_text_key = text_key
    others = _events(200, 9, VENT_K, "NEWPORT")
    for bundle in others:
        bundle.event.earliest_text_key = 1
    repo.upsert_watermarks([_watermark(CUTOFF, 100, 900)])
    _seed_recall(repo, "94228", [VENT_K], [*linked, *others], initiated=CUTOFF)
    [case] = build_dual_track_dataset(repo).track1_cases
    assert case.positive_ids == {"100"}
    # The search that is scored is held to the same date.
    assert case_search_scope(case).as_of_date == case.cutoff_date == CUTOFF
    assert case.candidate_pool_ids == {"100"} | _keys(200, 9)
    assert case.dropped_positive_ids == set()


@pytest.mark.parametrize("field", ["brand_name", "model_number", "catalog_number"])
def test_a_recall_phrase_in_any_searchable_field_is_quarantined(
    repo: Repository, field: str
) -> None:
    raw = {
        "mdr_report_key": "1",
        "date_received": "20230101",
        "device": [{"device_report_product_code": "CBK", field: "X100 FIELD ACTION KIT"}],
    }
    bundle = transform_maude_event(raw)
    assert bundle is not None and bundle.event.leakage_flagged is True

    # A row that reached the store unflagged is what G0 is there to find.
    bundle.event.leakage_flagged = False
    repo.upsert_maude_batch([bundle])
    assert evaluate_g0_zero_leakage(repo).details["indexed_leakage_hits"] == 1


@pytest.mark.parametrize(
    ("phrase", "text"),
    [
        ("z_number", "See Z-0412-2022."),
        ("fda_res_id", "Refer to FDA RES 88071."),
        ("cfr806_fei_date", "Reported as 3003768277-12/28/2023-01."),
        ("fsca_phrase", "A Field Safety Corrective Action was opened."),
        ("field_safety_notice", "The field safety  notice was sent."),
        ("correction_removal", "Filed under Correction and Removal."),
        ("removal_correction", "Removal / Correction number pending."),
        ("removal_or_correction", "No removal or correction was planned."),
        ("field_action", "Covered by a field action."),
        ("fsca", "Covered by FSCA 12."),
        ("recall", "The pump was recalled."),
        ("fsn", "Covered by FSN 12."),
        ("cfr806_cite", "Reportable under 21 CFR part 806."),
    ],
)
def test_each_recall_phrase_catches_something_no_other_does(phrase: str, text: str) -> None:
    assert [name for name, rule in LEAKAGE_PATTERNS.items() if rule.search(text)] == [phrase]
    assert detect_leakage_tokens(text)


@pytest.mark.parametrize(
    "text", ["FSN123 board", "Fielded a call and took action.", "Error 21806", "Reset 88071."]
)
def test_ordinary_text_is_not_a_recall_phrase(text: str) -> None:
    assert detect_leakage_tokens(text) == []


def test_every_recall_phrase_has_an_example() -> None:
    examples = test_each_recall_phrase_catches_something_no_other_does.pytestmark[0].args[1]
    assert {name for name, _ in examples} == set(LEAKAGE_PATTERNS)


def test_box_h9_and_later_texts_never_reach_a_searchable_field() -> None:
    kind = "Description of Event or Problem"
    bundle = transform_maude_event(
        {
            "mdr_report_key": "1",
            "date_received": "20230101",
            "removal_correction_number": "RES 88071 XQ-4471-B",
            "device": [{"device_report_product_code": "CBK"}],
            "mdr_text": [
                {"mdr_text_key": 90, "text_type_code": kind, "text": "Rewritten later."},
                {"mdr_text_key": 50, "text_type_code": kind, "text": "Unit stopped."},
                {
                    "mdr_text_key": 10,
                    "text_type_code": "Additional Manufacturer Narrative",
                    "text": "Investigation XR-9900.",
                },
            ],
        }
    )
    assert bundle is not None
    event = bundle.event
    # The watermark is compared with, and calibrated from, the key of the text that is shown.
    assert (event.earliest_text_key, event.earliest_description) == (50, "Unit stopped.")
    assert event.extracted_codes == []
    assert event.leakage_flagged is False
    assert [link.normalized_id for link in bundle.box_h9_links] == ["88071"]


def test_excluded_words_and_other_filters_are_applied_literally(repo: Repository) -> None:
    repo.upsert_maude_batch([_report("1", CUTOFF), _report("2", CUTOFF)])
    backfill_embeddings(repo, DeterministicHashEmbedder(dim=384))
    retriever = HybridRetriever(repo, DeterministicHashEmbedder(dim=384))
    filters = SearchFilters(query_text="touchscreen froze", exact_codes=["UNIT"])
    for excluded, expected in (("UNIT 1", {"2"}), ("unit _", {"1", "2"}), ("%", {"1", "2"})):
        filters.exclude_terms = [excluded]
        assert repo.count_asof_events(filters) == len(expected)
        for mode in SUPPORTED_MODES:
            hits = retriever.search(filters, mode).hits
            assert {hit.mdr_report_key for hit in hits} == expected, (mode, excluded)


def test_no_read_names_a_quarantined_column() -> None:
    repo = SQLiteRepository(":memory:")
    repo.init_schema()
    repo.upsert_maude_batch([_report("1", CUTOFF - DAY)])
    backfill_embeddings(repo, DeterministicHashEmbedder(dim=384))
    statements: list[str] = []
    repo._conn.set_trace_callback(statements.append)
    _visible(repo, CUTOFF)
    repo.fetch_events_by_keys(["1"])
    repo.get_indexed_texts()
    repo.list_top_entities()
    repo.close()
    reads = [sql for sql in statements if "maude_events" in sql]
    assert len(reads) > 8
    assert not [sql for sql in reads if "quarantined_" in sql or "SELECT *" in sql]


def test_an_exact_manufacturer_alias_beats_a_longer_name_that_contains_it(
    repo: Repository,
) -> None:
    repo.upsert_oem_aliases(
        [
            OemAliasRecord(alias_norm=name.lower(), raw_name=name, canonical_oem=name.upper())
            for name in ("Change Healthcare", "GE Healthcare", "Zz GE Healthcare")
        ]
    )
    profile = repo.resolve_entity(brand_or_oem="GE Healthcare")
    assert profile is not None and profile.canonical_oem == "GE HEALTHCARE"
