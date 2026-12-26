"""Eval gate integrity: masked G2, searchable G1/G3 pools, and temporal split integrity."""

from __future__ import annotations

import dataclasses
import hashlib
import os
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from psycopg.conninfo import make_conninfo
from typer.testing import CliRunner

from revamp.db.postgres import PostgresRepository
from revamp.db.repository import Repository
from revamp.db.sqlite_store import SQLiteRepository
from revamp.eval import ablation, gates, runner
from revamp.eval.ablation import evaluate_g3_retrieval
from revamp.eval.dataset import DualTrackDataset, build_dual_track_dataset, case_search_scope
from revamp.eval.gates import (
    evaluate_g0_zero_leakage,
    evaluate_g1_dataset_integrity,
    evaluate_g2_oem_resolution,
    evaluate_g4_span_grounding,
    resolve_oem_name_masked,
)
from revamp.eval.report import FULL, README_END, README_START, SAMPLE, render_eval_markdown
from revamp.eval.runner import run_evaluation
from revamp.ingest.maude import transform_maude_event
from revamp.models import (
    BoxH9LinkRecord,
    EvalReport,
    Fda510kRecord,
    GateResult,
    MaudeEventRecord,
    MaudeIngestBundle,
    RecallEventRecord,
    SearchFilters,
)
from revamp.retrieval.clusters import build_failure_clusters
from revamp.retrieval.embeddings import (
    DeterministicHashEmbedder,
    EmbedderUnavailable,
    backfill_embeddings,
)
from revamp.retrieval.hybrid import HybridRetriever

_TEST_POSTGRES_URL = os.environ.get("TEST_POSTGRES_URL", "").strip()
_TRUNCATE_SQL = (
    "TRUNCATE maude_events, maude_raw_snapshots, fda_510k_clearances, recall_events, "
    "text_embeddings CASCADE"
)

BD_K = "K182041"
PHILIPS_K = "K201120"

CLEARANCES = {
    BD_K: Fda510kRecord(
        k_number=BD_K,
        applicant="Alaris Medical Systems, Inc.",
        canonical_oem="BECTON DICKINSON",
        product_code="FRN",
    ),
    PHILIPS_K: Fda510kRecord(
        k_number=PHILIPS_K,
        applicant="Philips Medical Systems, Inc.",
        canonical_oem="PHILIPS",
        product_code="OWB",
    ),
}

# A valid clearance whose OEM equals the wrong "ST PAUL" prediction, so using it as the
# reference would hide the mismatch.
FLATTERING_K = "K999999"
FLATTERING_CLEARANCE = Fda510kRecord(
    k_number=FLATTERING_K, applicant="St Paul", canonical_oem="ST PAUL", product_code="FRN"
)
ALL_CLEARANCES = {**CLEARANCES, FLATTERING_K: FLATTERING_CLEARANCE}

# (mdr_report_key, raw manufacturer, K-number)
CLEAN_EVENTS = [
    ("1", "CAREFUSION SD", BD_K),
    ("2", "CAREFUSION SD", BD_K),
    ("3", "RESPIRONICS, INC.", PHILIPS_K),
    ("4", "PHILIPS INDIA LTD.", PHILIPS_K),
]
# "ST PAUL" resolves to itself but was filed under a Philips clearance: a genuine mismatch.
MISMATCH = ("5", "ST PAUL", PHILIPS_K)


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param(
            "postgres",
            marks=pytest.mark.skipif(not _TEST_POSTGRES_URL, reason="Set TEST_POSTGRES_URL."),
        ),
    ]
)
def repo(request: pytest.FixtureRequest) -> Iterator[Repository]:
    store: Repository
    if request.param == "postgres":
        store = PostgresRepository(_TEST_POSTGRES_URL)
        store.init_schema()
        _execute(store, _TRUNCATE_SQL)
    else:
        store = SQLiteRepository(":memory:")
        store.init_schema()
    store.upsert_510k_records(list(CLEARANCES.values()))
    yield store
    if request.param == "postgres":
        _execute(store, _TRUNCATE_SQL)  # CI seeds its evaluation data into this database next.
    store.close()


def _execute(repo: Repository, sql: str, *params: str) -> None:
    if isinstance(repo, PostgresRepository):
        with repo._pool.connection() as conn:
            conn.execute(sql, params)
    else:
        assert isinstance(repo, SQLiteRepository)
        repo._conn.execute(sql.replace("%s", "?"), params)


def _bundle(
    raw: dict[str, Any], clearances: dict[str, Fda510kRecord] = CLEARANCES
) -> MaudeIngestBundle:
    """Run the real ingestion transform, which trusts the K-number."""
    bundle = transform_maude_event(
        {"date_received": "20220615", **raw},
        k_lookup=clearances,
        allowed_product_codes=("FRN", "CBK", "OWB"),
    )
    assert bundle is not None
    return bundle


def _filing(key: str, raw_name: str, k_number: str) -> dict[str, Any]:
    return {
        "mdr_report_key": key,
        "pma_pmn_number": k_number,
        "device": [{"device_report_product_code": "FRN", "manufacturer_d_name": raw_name}],
    }


def _ingest(repo: Repository, events: list[tuple[str, str, str]]) -> None:
    repo.upsert_maude_batch([_bundle(_filing(*event), ALL_CLEARANCES) for event in events])


def _masked_details(g2: GateResult) -> dict[str, Any]:
    return {k: v for k, v in g2.details.items() if k != "referential_consistency"}


def _recording_resolver(seen: dict[str, str]) -> Any:
    def resolve(raw_name: str) -> str:
        seen[raw_name] = resolve_oem_name_masked(raw_name)
        return seen[raw_name]

    return resolve


def test_g2_passes_on_clean_names_that_differ_from_the_canonical_label(
    repo: Repository,
) -> None:
    _ingest(repo, CLEAN_EVENTS)
    g2 = evaluate_g2_oem_resolution(repo)
    assert g2.passed is True
    assert (g2.metric_name, g2.measured_value) == ("masked_oem_accuracy", 1.0)
    assert g2.details["masked_coverage"] == 1.0
    assert g2.details["sample_mismatches"] == []


def test_wrong_filed_k_number_is_a_mismatch_while_the_join_stays_perfect(
    repo: Repository,
) -> None:
    # The first CareFusion report was filed with a Philips K-number. Ingestion believes it.
    _ingest(repo, [("1", "CAREFUSION SD", PHILIPS_K), *CLEAN_EVENTS[1:]])
    predictions: dict[str, str] = {}
    g2 = evaluate_g2_oem_resolution(repo, resolver=_recording_resolver(predictions))

    assert predictions["CAREFUSION SD"] == "BECTON DICKINSON"
    # The old G2 headline: still perfect on a wrong K-number.
    assert g2.details["referential_consistency"]["match_rate"] == 1.0
    assert g2.passed is False
    assert g2.measured_value == 0.75
    assert g2.details["sample_mismatches"] == [
        {
            "raw_manufacturer": "CAREFUSION SD",
            "predicted_oem": "BECTON DICKINSON",
            "reference_oem": "PHILIPS",
            "fda_applicant": "Philips Medical Systems, Inc.",
            "example_mdr_report_key": "1",
            "example_filed_k_number": PHILIPS_K,
            "rows": 1,
        }
    ]


@pytest.mark.parametrize("new_k_number", ["", FLATTERING_K], ids=["stripped", "substituted"])
@pytest.mark.parametrize("route", ["column_update", "reingest"])
def test_changing_a_mismatched_k_number_cannot_improve_g2(
    repo: Repository, route: str, new_k_number: str
) -> None:
    repo.upsert_510k_records([FLATTERING_CLEARANCE])
    _ingest(repo, [*CLEAN_EVENTS, MISMATCH])
    before = evaluate_g2_oem_resolution(repo)
    assert before.passed is False
    assert (before.details["correct_rows"], before.details["scored_rows"]) == (4, 5)

    if route == "column_update":
        _execute(
            repo,
            "UPDATE maude_events SET pma_pmn_number = %s, canonical_oem = 'ST PAUL' "
            "WHERE mdr_report_key = '5'",
            new_k_number,
        )
    else:
        _ingest(repo, [("5", "ST PAUL", new_k_number)])

    after = evaluate_g2_oem_resolution(repo)
    # Stripping removes the row from the K-number join, which shows the edit was stored.
    expected_pairs = 4 if new_k_number == "" else 5
    assert after.details["referential_consistency"]["pair_count"] == expected_pairs
    assert _masked_details(after) == _masked_details(before)
    assert after.measured_value == 0.8
    assert after.passed is False


@pytest.mark.parametrize("new_k_number", ["", FLATTERING_K], ids=["stripped", "substituted"])
def test_refiling_in_the_same_batch_cannot_replace_the_first_filing(
    repo: Repository, new_k_number: str
) -> None:
    repo.upsert_510k_records([FLATTERING_CLEARANCE])
    bundles = [
        _bundle(_filing("5", "ST PAUL", k_number), ALL_CLEARANCES)
        for k_number in (PHILIPS_K, new_k_number)
    ]
    # Both rows share txn_time. Give the later one the lower hash, so ordering ties by
    # content_sha256 instead of insertion would pick it.
    bundles[0].event.content_sha256 = "f" * 64
    bundles[1].event.content_sha256 = "0" * 64
    repo.upsert_maude_batch([_bundle(_filing(*event)) for event in CLEAN_EVENTS] + bundles)

    g2 = evaluate_g2_oem_resolution(repo)
    assert (g2.details["correct_rows"], g2.details["scored_rows"]) == (4, 5)
    assert g2.passed is False


@pytest.mark.parametrize("new_k_number", ["", FLATTERING_K], ids=["stripped", "substituted"])
def test_earlier_txn_time_batch_cannot_replace_first_inserted_filing(
    repo: Repository, new_k_number: str
) -> None:
    repo.upsert_510k_records([FLATTERING_CLEARANCE])
    _ingest(repo, [*CLEAN_EVENTS, ("5", "ST PAUL", PHILIPS_K)])
    # Simulate an earlier-started concurrent batch inserting a replacement after the
    # original filing already landed (earlier txn_time, later insertion order).
    later_insert = _bundle(_filing("5", "ST PAUL", new_k_number), ALL_CLEARANCES)
    later_insert.event.content_sha256 = "0" * 64
    repo.upsert_maude_batch([later_insert])
    _execute(
        repo,
        "UPDATE maude_raw_snapshots SET txn_time = '2020-01-01T00:00:00+00:00' "
        "WHERE mdr_report_key = '5' AND content_sha256 = %s",
        "0" * 64,
    )

    g2 = evaluate_g2_oem_resolution(repo)
    assert (g2.details["correct_rows"], g2.details["scored_rows"]) == (4, 5)
    assert g2.passed is False


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("product_code", "CBK"),
        ("product_code", "OWB"),
        ("raw_manufacturer", "PHILIPS"),
        ("raw_manufacturer", ""),
    ],
)
def test_editing_a_multi_device_event_cannot_change_g2(
    repo: Repository, column: str, value: str
) -> None:
    repo.upsert_510k_records([FLATTERING_CLEARANCE])
    _ingest(repo, CLEAN_EVENTS)
    # The FRN device is the mismatch. Selecting CBK would match, and OWB would drop the row.
    devices = [("FRN", PHILIPS_K), ("CBK", FLATTERING_K), ("OWB", "")]
    multi_device = _bundle(
        {
            "mdr_report_key": "5",
            "device": [
                {
                    "device_report_product_code": code,
                    "manufacturer_d_name": "ST PAUL",
                    "pma_pmn_number": k_number,
                }
                for code, k_number in devices
            ],
        }
    )
    assert multi_device.event.product_code == "FRN"
    repo.upsert_maude_batch([multi_device])
    before = evaluate_g2_oem_resolution(repo)
    assert (before.details["correct_rows"], before.details["scored_rows"]) == (4, 5)

    _execute(repo, f"UPDATE maude_events SET {column} = %s WHERE mdr_report_key = '5'", value)
    after = evaluate_g2_oem_resolution(repo)
    assert after.details == before.details
    assert after.passed is False


def test_deleting_the_clearance_behind_a_mismatch_cannot_improve_g2(
    repo: Repository,
) -> None:
    lonely_k = "K888888"
    repo.upsert_510k_records(
        [
            Fda510kRecord(
                k_number=lonely_k,
                applicant="Smiths Medical MD, Inc.",
                canonical_oem="SMITHS MEDICAL",
                product_code="FRN",
            )
        ]
    )
    _ingest(repo, [*CLEAN_EVENTS, ("5", "ST PAUL", lonely_k)])
    assert evaluate_g2_oem_resolution(repo).measured_value == 0.8

    _execute(repo, "DELETE FROM fda_510k_clearances WHERE k_number = %s", lonely_k)
    g2 = evaluate_g2_oem_resolution(repo)
    assert g2.measured_value == 0.8
    assert g2.details["missing_reference_rows"] == 1
    assert g2.passed is False


def test_default_resolver_never_forwards_a_k_number(
    repo: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ingest(repo, CLEAN_EVENTS)
    production = gates.resolve_oem_for_event
    calls: list[tuple[str, str, Any]] = []

    def spy(pma_pmn_number: str, raw_manufacturer: str, k_lookup: Any = None) -> Any:
        calls.append((pma_pmn_number, raw_manufacturer, k_lookup))
        return production(pma_pmn_number, raw_manufacturer, k_lookup=k_lookup)

    monkeypatch.setattr(gates, "resolve_oem_for_event", spy)
    evaluate_g2_oem_resolution(repo)
    assert calls == [("", raw_name, None) for _, raw_name, _ in CLEAN_EVENTS]


@pytest.mark.parametrize(("wrong", "passes"), [(2, True), (3, False)])
def test_g2_needs_98_percent_of_what_the_name_allows(
    repo: Repository, wrong: int, passes: bool
) -> None:
    names = [f"SITE {i}" if i < wrong else "RESPIRONICS, INC." for i in range(100)]
    _ingest(repo, [(str(i), name, PHILIPS_K) for i, name in enumerate(names)])
    g2 = evaluate_g2_oem_resolution(repo)
    assert g2.details["attainable_accuracy"] == 1.0
    assert (g2.measured_value, g2.passed) == (1 - wrong / 100, passes)


def test_identity_resolver_fails_with_the_predicted_mismatches(repo: Repository) -> None:
    _ingest(repo, CLEAN_EVENTS)
    g2 = evaluate_g2_oem_resolution(repo, resolver=lambda raw_name: raw_name)

    assert g2.passed is False
    assert g2.measured_value == 0.0
    assert g2.details["masked_coverage"] == 1.0
    assert g2.details["referential_consistency"]["passed"] is True
    assert [
        (m["raw_manufacturer"], m["predicted_oem"], m["reference_oem"], m["rows"])
        for m in g2.details["sample_mismatches"]
    ] == [
        ("CAREFUSION SD", "CAREFUSION SD", "BECTON DICKINSON", 2),
        ("RESPIRONICS, INC.", "RESPIRONICS, INC.", "PHILIPS", 1),
        ("PHILIPS INDIA LTD.", "PHILIPS INDIA LTD.", "PHILIPS", 1),
    ]


def test_blank_names_lower_coverage_but_not_accuracy(repo: Repository) -> None:
    _ingest(repo, [*CLEAN_EVENTS, ("5", "", BD_K)])
    g2 = evaluate_g2_oem_resolution(repo)
    assert g2.measured_value == 1.0
    assert g2.details["masked_coverage"] == 0.8
    assert g2.passed is False


def test_empty_repository_fails_with_a_reason(repo: Repository) -> None:
    g2 = evaluate_g2_oem_resolution(repo)
    assert g2.passed is False
    assert g2.measured_value == 0.0
    assert "reason" in g2.details


def _report(g2: GateResult) -> EvalReport:
    return EvalReport(
        run_id="eval-test",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        backend="sqlite",
        passed_all_gates=g2.passed,
        gates=[g2],
    )


def test_markdown_shows_accuracy_coverage_and_failures_separately(repo: Repository) -> None:
    _ingest(repo, [*CLEAN_EVENTS, ("5", "", BD_K), ("6", "ST PAUL", PHILIPS_K)])
    md = render_eval_markdown(_report(evaluate_g2_oem_resolution(repo)))
    assert "Correct 4/5 (0.8000); attainable from the name alone 1.0000" in md
    assert "Coverage 5/6 (0.8333)" in md
    assert "Stored names that match their clearance 6/6 (an invariant, not accuracy)" in md
    assert "| ST PAUL | ST PAUL | PHILIPS | 1 |" in md


# --- G1/G3 pool eligibility: every pool row must be reachable under the case's search filters ---

VENT_K = "K111146"
OTHER_VENT_K = "K222222"
ACQUIRED_K = "K162832"


def _vent_event(key: str, k_number: str, oem: str, *, recall: str = "") -> MaudeIngestBundle:
    description = (
        f"Ventilator battery failed and the unit shut down, unit {key}."
        if recall
        else f"Touchscreen froze during routine setup, unit {key}."
    )
    sha = hashlib.sha256(description.encode()).hexdigest()
    return MaudeIngestBundle(
        event=MaudeEventRecord(
            mdr_report_key=key,
            date_received=date(2023, 1, 1) + timedelta(days=int(key) % 90),
            product_code="CBK",
            pma_pmn_number=k_number,
            canonical_oem=oem,
            earliest_text_key=int(key),
            earliest_description=description,
            earliest_description_sha256=sha,
            content_sha256=sha,
        ),
        box_h9_links=[
            BoxH9LinkRecord(
                mdr_report_key=key,
                raw_value=f"FDA RES {recall}",
                link_type="res_event",
                normalized_id=recall,
            )
        ]
        if recall
        else [],
        raw_json={"mdr_report_key": key},
    )


def _seed_recall(
    repo: Repository,
    res: str,
    k_numbers: list[str],
    bundles: list[MaudeIngestBundle],
    *,
    initiated: date | None = date(2024, 1, 1),
    oem: str = "NEWPORT",
) -> None:
    repo.upsert_recall_events(
        [
            RecallEventRecord(
                res_event_number=res,
                recall_number=f"Z-{res}-2024",
                classification="Class I",
                product_code="CBK",
                k_numbers=k_numbers,
                canonical_oem=oem,
                reason_for_recall="Ventilator battery failure may cause unexpected shutdown.",
                recall_initiation_date=initiated,
            )
        ]
    )
    repo.upsert_maude_batch(bundles)
    backfill_embeddings(repo, DeterministicHashEmbedder(dim=384))


def _events(start: int, count: int, k_number: str, oem: str, recall: str = "") -> list[Any]:
    return [
        _vent_event(str(key), k_number, oem, recall=recall)
        for key in range(start, start + count)
    ]


def _keys(start: int, count: int) -> set[str]:
    return {str(key) for key in range(start, start + count)}


def _retriever(repo: Repository) -> HybridRetriever:
    return HybridRetriever(
        repo,
        embedder=DeterministicHashEmbedder(dim=384),
    )


def _with_unsearchable_negatives(
    dataset: DualTrackDataset, keys: set[str]
) -> DualTrackDataset:
    """Rebuild the pre-fix pool shape: add out-of-scope rows and the nominal prevalence."""
    (case,) = dataset.track2_cases
    pool = case.candidate_pool_ids | keys
    broken = dataclasses.replace(
        case, candidate_pool_ids=pool, prevalence=len(case.positive_ids) / len(pool)
    )
    return dataclasses.replace(dataset, track2_cases=[broken])


def test_scarce_negatives_are_never_borrowed_from_outside_the_search_scope(
    repo: Repository,
) -> None:
    # Too few same-K negatives for 40% prevalence, and many same-category rows under another K.
    _seed_recall(
        repo,
        "96774",
        [VENT_K],
        _events(100, 6, VENT_K, "NEWPORT", "96774")
        + _events(200, 5, VENT_K, "NEWPORT")
        + _events(300, 40, OTHER_VENT_K, "OTHER"),
    )
    dataset = build_dual_track_dataset(repo)
    (case,) = dataset.track2_cases
    assert case.candidate_pool_ids == _keys(100, 6) | _keys(200, 5)
    assert case.prevalence == 0.5455

    g1 = evaluate_g1_dataset_integrity(dataset, repo)
    assert g1.passed is True
    assert g1.details["invalid_pools"] == []
    assert g1.details["max_prevalence"] == 0.5455


def test_g1_and_g3_catch_searchable_prevalence_hidden_by_unsearchable_rows(
    repo: Repository,
) -> None:
    _seed_recall(
        repo,
        "96774",
        [VENT_K],
        _events(100, 17, VENT_K, "NEWPORT", "96774")
        + _events(200, 1, VENT_K, "NEWPORT")
        + _events(300, 101, OTHER_VENT_K, "OTHER"),
    )
    dataset = _with_unsearchable_negatives(build_dual_track_dataset(repo), _keys(300, 101))
    (case,) = dataset.track2_cases
    assert (len(case.candidate_pool_ids), round(case.prevalence, 4)) == (119, 0.1429)

    g1 = evaluate_g1_dataset_integrity(dataset, repo)
    assert g1.passed is False
    assert g1.measured_value == 0.0
    assert g1.details["max_prevalence"] == 0.9444
    assert g1.details["out_of_band_pools"] == ["t2:96774"]
    assert g1.details["invalid_pools"] == [
        {
            "case_id": "t2:96774",
            "searchable_positives": 17,
            "inaccessible_candidates": 101,
            "inaccessible_positives": 0,
            "attainable_recall": 1.0,
        }
    ]

    g3, *_ = evaluate_g3_retrieval(dataset, _retriever(repo), n_boot=100)
    assert g3.passed is False
    assert g3.details["invalid_pools"] == g1.details["invalid_pools"]


def test_g3_fails_on_an_unsearchable_pool_even_when_the_uplift_passes(
    repo: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_recall(
        repo,
        "96774",
        [VENT_K],
        _events(100, 6, VENT_K, "NEWPORT", "96774")
        + _events(200, 20, VENT_K, "NEWPORT")
        + _events(300, 1, OTHER_VENT_K, "OTHER"),
    )
    monkeypatch.setattr(ablation, "paired_bootstrap_ci", lambda *_, **__: (0.2, 0.1, 0.3))
    clean = build_dual_track_dataset(repo)
    g3, *_ = evaluate_g3_retrieval(clean, _retriever(repo))
    assert g3.passed is True
    assert g3.details["min_attainable_recall"] == 1.0

    g3, *_ = evaluate_g3_retrieval(
        _with_unsearchable_negatives(clean, _keys(300, 1)), _retriever(repo)
    )
    assert g3.passed is False


def test_g1_flags_an_unreachable_positive(repo: Repository) -> None:
    _seed_recall(
        repo,
        "89820",
        [VENT_K],
        _events(100, 7, VENT_K, "NEWPORT", "89820")
        + _events(200, 30, VENT_K, "NEWPORT")
        + _events(300, 1, OTHER_VENT_K, "NEWPORT"),
    )
    dataset = build_dual_track_dataset(repo)
    (case,) = dataset.track2_cases
    case.positive_ids.add("300")
    case.positive_dates["300"] = date(2023, 1, 1)
    case.candidate_pool_ids.add("300")

    g1 = evaluate_g1_dataset_integrity(dataset, repo)
    assert g1.passed is False
    assert g1.details["out_of_band_pools"] == []
    assert g1.details["invalid_pools"] == [
        {
            "case_id": "t2:89820",
            "searchable_positives": 7,
            "inaccessible_candidates": 1,
            "inaccessible_positives": 1,
            "attainable_recall": 0.875,
        }
    ]


def test_out_of_scope_positives_are_dropped_and_reported(repo: Repository) -> None:
    # Two K-numbers make the scope OEM + product code, which misses rows filed under the acquirer.
    _seed_recall(
        repo,
        "94589",
        [VENT_K, ACQUIRED_K],
        _events(100, 1, VENT_K, "NEWPORT", "94589")
        + _events(110, 4, ACQUIRED_K, "ACQUIRER", "94589")
        + _events(200, 30, VENT_K, "NEWPORT"),
    )
    _seed_recall(
        repo,
        "84579",
        [VENT_K, ACQUIRED_K],
        _events(400, 5, VENT_K, "NEWPORT", "84579")
        + _events(410, 2, ACQUIRED_K, "ACQUIRER", "84579"),
    )
    dataset = build_dual_track_dataset(repo)
    (case,) = dataset.track2_cases
    assert case.case_id == "t2:84579"
    assert case.positive_ids == _keys(400, 5)
    assert case.dropped_positive_ids == _keys(410, 2)

    g1 = evaluate_g1_dataset_integrity(dataset, repo)
    assert g1.passed is True
    assert g1.details["track2_pools"][0]["dropped_positives"] == 2
    assert g1.details["excluded_recalls"] == [
        {
            "case_id": "t2:94589",
            "track": "track2_h9_blinded",
            "split": "test",
            "reason": "too_few_searchable_positives",
            "searchable_positives": 1,
            "unsearchable_positives": 4,
        }
    ]


def test_recall_whose_scope_holds_only_positives_is_reported_not_padded(
    repo: Repository,
) -> None:
    _seed_recall(
        repo,
        "96774",
        [VENT_K],
        _events(100, 6, VENT_K, "NEWPORT", "96774") + _events(300, 40, OTHER_VENT_K, "OTHER"),
    )
    dataset = build_dual_track_dataset(repo)
    assert dataset.track2_cases == []
    assert [x.reason for x in dataset.excluded_cases] == ["no_searchable_negatives"]


def test_g3_ranks_every_pool_row_when_the_scope_exceeds_the_api_limit(
    repo: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The query below matches the 600 negatives, so all six positives rank past row 500.
    _seed_recall(
        repo,
        "96774",
        [VENT_K],
        _events(1000, 6, VENT_K, "NEWPORT", "96774") + _events(2000, 600, VENT_K, "NEWPORT"),
    )
    dataset = build_dual_track_dataset(repo)
    (case,) = dataset.track2_cases
    case.query_text = "Touchscreen froze during routine setup"
    retriever = _retriever(repo)

    capped = retriever.search(
        case_search_scope(case).model_copy(update={"query_text": case.query_text, "limit": 500}),
        mode="dense",
    )
    assert case.positive_ids.isdisjoint(h.mdr_report_key for h in capped.hits)

    ranked: dict[str, set[str]] = {}
    production_search = retriever.search

    def spy(filters: SearchFilters, mode: str, **kwargs: Any) -> Any:
        resp = production_search(filters, mode=mode, **kwargs)
        ranked[mode] = {h.mdr_report_key for h in resp.hits}
        return resp

    monkeypatch.setattr(retriever, "search", spy)
    evaluate_g3_retrieval(
        dataclasses.replace(dataset, track1_cases=[]), retriever, n_boot=100
    )
    for mode in ("dense", "hybrid"):
        assert case.candidate_pool_ids <= ranked[mode], mode


def test_track1_exclusions_are_reported(repo: Repository) -> None:
    # The recall's K-number has no pre-recall events; only its OEM's other device does.
    _seed_recall(
        repo, "89820", [VENT_K], _events(100, 6, OTHER_VENT_K, "NEWPORT", "89820")
    )
    # Two K-numbers widen the scope to the OEM, but the only positive sits under a third K-number.
    _seed_recall(
        repo,
        "97502",
        [ACQUIRED_K, FLATTERING_K],
        _events(200, 1, OTHER_VENT_K, "NEWPORT", "97502")
        + _events(300, 5, ACQUIRED_K, "NEWPORT"),
    )
    dataset = build_dual_track_dataset(repo)
    assert dataset.track1_cases == []
    assert dataset.track2_cases == []
    g1 = evaluate_g1_dataset_integrity(dataset, repo)
    assert [
        (x["case_id"], x["reason"], x["searchable_positives"], x["unsearchable_positives"])
        for x in g1.details["excluded_recalls"]
    ] == [
        ("t1:89820", "too_few_searchable_positives", 0, 6),
        ("t1:97502", "too_few_positives_under_recall_k_numbers", 1, 0),
        ("t2:89820", "too_few_searchable_positives", 0, 6),
    ]


def _break_embedding(repo: Repository, key: str, defect: str) -> None:
    sha = repo.fetch_events_by_keys([key])[key].earliest_description_sha256
    if defect == "missing":
        _execute(repo, "DELETE FROM text_embeddings WHERE text_sha256 = %s", sha)
        with repo._session() as session:  # As every writer does, so that readers look again.
            repo.mark_changed(session)
    else:
        repo.upsert_embeddings({sha: [0.0] * 384})


@pytest.fixture
def passing_uplift(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the measured uplift pass, so only the integrity checks can fail G3."""
    monkeypatch.setattr(ablation, "paired_bootstrap_ci", lambda *_, **__: (0.2, 0.1, 0.3))


def _seed_dated_recall(repo: Repository, positives: int) -> None:
    _seed_recall(
        repo,
        "94228",
        [VENT_K],
        _events(100, positives, VENT_K, "NEWPORT", "94228") + _events(200, 30, VENT_K, "NEWPORT"),
    )


def _seed_healthy_recall(repo: Repository, positives: int) -> None:
    _seed_dated_recall(repo, positives)
    dataset = build_dual_track_dataset(repo)
    assert evaluate_g1_dataset_integrity(dataset, repo).passed is True
    assert evaluate_g3_retrieval(dataset, _retriever(repo))[0].passed is True


@pytest.mark.usefixtures("passing_uplift")
@pytest.mark.parametrize("defect", ["missing", "zero_vector"])
@pytest.mark.parametrize("positives", [5, 6], ids=["case_disappears", "case_shrinks"])
def test_broken_positive_embedding_before_the_build_fails_g1_and_g3(
    repo: Repository, positives: int, defect: str
) -> None:
    _seed_healthy_recall(repo, positives)
    _break_embedding(repo, "100", defect)
    dataset = build_dual_track_dataset(repo)
    assert all("100" not in c.candidate_pool_ids for c in dataset.track2_cases)
    assert len(dataset.track2_cases) == positives - 5

    g1 = evaluate_g1_dataset_integrity(dataset, repo)
    assert g1.passed is False
    assert g1.details["invalid_pools"] == []
    assert g1.details["sample_unembedded_events"] == ["100"]
    g3, *_ = evaluate_g3_retrieval(dataset, _retriever(repo))
    assert g3.passed is False
    assert g3.details["unembedded_events"] == 1


def test_a_wholly_redacted_narrative_needs_no_embedding(repo: Repository) -> None:
    redacted = _events(300, 1, VENT_K, "NEWPORT")[0]
    event = redacted.event.model_copy(
        update={"earliest_description": "(B)(4)", "earliest_description_sha256": ""}
    )
    seeded = _events(100, 6, VENT_K, "NEWPORT", "90001") + _events(200, 9, VENT_K, "NEWPORT")
    _seed_recall(
        repo, "90001", [VENT_K], [*seeded, redacted.model_copy(update={"event": event})]
    )
    dataset = build_dual_track_dataset(repo)
    assert not dataset.unembedded_event_ids
    assert "300" not in dataset.track2_cases[0].candidate_pool_ids
    assert evaluate_g1_dataset_integrity(dataset, repo).passed


@pytest.mark.usefixtures("passing_uplift")
def test_positive_embedding_lost_after_the_build_fails_g1_and_g3(repo: Repository) -> None:
    _seed_healthy_recall(repo, 5)
    dataset = dataclasses.replace(build_dual_track_dataset(repo), track1_cases=[])
    _break_embedding(repo, "100", "missing")

    g1 = evaluate_g1_dataset_integrity(dataset, repo)
    assert g1.passed is False
    assert g1.details["invalid_pools"][0]["attainable_recall"] == 0.8
    g3, *_ = evaluate_g3_retrieval(dataset, _retriever(repo))
    assert g3.passed is False
    assert g3.details["min_attainable_recall"] == 0.8
    assert {
        "case_id": "t2:94228",
        "mode": "dense",
        "missing_candidates": 1,
        "missing_positives": 1,
    } in g3.details["retrieval_gaps"]


@pytest.mark.usefixtures("passing_uplift")
def test_g3_fails_when_dense_returns_an_incomplete_ranking(
    repo: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every row is embedded, so only G3's check of the actual results can see this.
    _seed_healthy_recall(repo, 5)
    dataset = build_dual_track_dataset(repo)
    production = repo.search_dense
    monkeypatch.setattr(repo, "search_dense", lambda *a, **kw: production(*a, **kw)[:20])

    assert evaluate_g1_dataset_integrity(dataset, repo).passed is True
    g3, *_ = evaluate_g3_retrieval(dataset, _retriever(repo))
    assert g3.passed is False
    assert g3.details["invalid_pools"] == []
    assert "dense" in {gap["mode"] for gap in g3.details["retrieval_gaps"]}


@pytest.mark.usefixtures("passing_uplift")
@pytest.mark.parametrize("track", ["track1_cases", "track2_cases"])
def test_case_without_positives_fails_g1_and_g3(repo: Repository, track: str) -> None:
    _seed_healthy_recall(repo, 5)
    dataset = build_dual_track_dataset(repo)
    (case,) = getattr(dataset, track)
    dataset = dataclasses.replace(
        dataset, **{track: [dataclasses.replace(case, positive_ids=set())]}
    )

    g1 = evaluate_g1_dataset_integrity(dataset, repo)
    assert g1.passed is False
    assert [p["searchable_positives"] for p in g1.details["invalid_pools"]] == [0]
    g3, *_ = evaluate_g3_retrieval(dataset, _retriever(repo))
    assert g3.passed is False
    assert g3.details["min_attainable_recall"] == 0.0


def test_exact_dense_search_is_complete_where_the_vector_index_is_not(repo: Repository) -> None:
    # 300 nearer rows under another K-number crowd the matching rows out of an HNSW scan.
    _seed_recall(
        repo,
        "96774",
        [VENT_K],
        _events(100, 60, VENT_K, "NEWPORT", "96774")
        + _events(2000, 300, OTHER_VENT_K, "OTHER"),
    )
    scope = SearchFilters(k_number=VENT_K)
    query = DeterministicHashEmbedder(dim=384).embed_query("Touchscreen froze during setup")
    if isinstance(repo, PostgresRepository):
        # Leave the planner no cheaper choice than the index, as on a large corpus.
        dsn = make_conninfo(
            _TEST_POSTGRES_URL, options="-c enable_seqscan=off -c enable_sort=off"
        )
        store = PostgresRepository(dsn)
        try:
            approximate = store.search_dense(scope, query, limit=1000)
            exact = store.search_dense(scope, query, limit=1000, exact=True)
        finally:
            store.close()
        assert len(approximate) < 60
    else:
        exact = repo.search_dense(scope, query, limit=1000, exact=True)
    assert {key for key, _ in exact} == _keys(100, 60)
    scores = [score for _, score in exact]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.usefixtures("passing_uplift")
def test_out_of_pool_embedding_lost_after_build_fails_g1_and_g3(repo: Repository) -> None:
    _seed_recall(
        repo,
        "94228",
        [VENT_K],
        _events(100, 5, VENT_K, "NEWPORT", "94228") + _events(200, 60, VENT_K, "NEWPORT"),
    )
    dataset = build_dual_track_dataset(repo)
    assert not dataset.unembedded_event_ids
    pool = dataset.track2_cases[0].candidate_pool_ids
    out_of_pool = sorted(_keys(200, 60) - pool)
    assert out_of_pool, "Need at least one in-scope event outside the sampled pool"

    _break_embedding(repo, out_of_pool[0], "missing")

    g1 = evaluate_g1_dataset_integrity(dataset, repo)
    assert g1.passed is False
    assert g1.details["unembedded_events"] >= 1
    assert out_of_pool[0] in g1.details["sample_unembedded_events"]

    g3, *_ = evaluate_g3_retrieval(dataset, _retriever(repo))
    assert g3.passed is False
    assert g3.details["unembedded_events"] >= 1


@pytest.mark.usefixtures("passing_uplift")
def test_truncated_sqlite_embedding_blob_does_not_crash_g3(tmp_path: Any) -> None:
    store = SQLiteRepository(tmp_path / "truncated.db")
    try:
        store.init_schema()
        _seed_healthy_recall(store, 5)
        dataset = build_dual_track_dataset(store)
        store._conn.execute(
            "UPDATE text_embeddings SET embedding = ? WHERE text_sha256 = ("
            "  SELECT text_sha256 FROM maude_events WHERE mdr_report_key = '100'"
            ")",
            (b"\x00" * 1535,),
        )
        with store._session() as session:
            store.mark_changed(session)

        g1 = evaluate_g1_dataset_integrity(dataset, store)
        assert g1.passed is False
        assert g1.details["unembedded_events"] >= 1

        g3, *_ = evaluate_g3_retrieval(dataset, _retriever(store))
        assert g3.passed is False
        assert g3.details["unembedded_events"] >= 1
    finally:
        store.close()


# --- Temporal split integrity: undated recalls, train/test overlap, and positive timing ---


def _received(bundles: list[MaudeIngestBundle], day: date) -> list[MaudeIngestBundle]:
    for bundle in bundles:
        bundle.event.date_received = day
    return bundles


def _split_cases(dataset: DualTrackDataset) -> dict[str, str]:
    return {c.case_id: c.split for c in [*dataset.track1_cases, *dataset.track2_cases]}


def _g1_with_both_splits(repo: Repository) -> tuple[DualTrackDataset, GateResult]:
    """Seed one 2022 and one 2024 recall on the same device and OEM.

    There are 21 events, few enough that both Track 2 pools take all of them. Each recall has six
    positives. The 2022 recall has two received before initiation, one on the day,
    and three after. The 2024 recall has five before and one after.
    """
    train_day, test_day = date(2022, 6, 1), date(2024, 1, 1)
    day = timedelta(days=1)
    _seed_recall(
        repo,
        "90001",
        [VENT_K],
        _received(_events(100, 2, VENT_K, "NEWPORT", "90001"), train_day - day)
        + _received(_events(110, 1, VENT_K, "NEWPORT", "90001"), train_day)
        + _received(_events(120, 3, VENT_K, "NEWPORT", "90001"), train_day + day)
        + _received(_events(200, 4, VENT_K, "NEWPORT"), train_day - day)
        + _received(_events(210, 5, VENT_K, "NEWPORT"), test_day - day),
        initiated=train_day,
    )
    _seed_recall(
        repo,
        "90002",
        [VENT_K],
        _received(_events(300, 5, VENT_K, "NEWPORT", "90002"), test_day - day)
        + _received(_events(310, 1, VENT_K, "NEWPORT", "90002"), test_day + day),
        initiated=test_day,
    )
    dataset = build_dual_track_dataset(repo)
    assert _split_cases(dataset) == {
        "t1:90001": "train",
        "t1:90002": "test",
        "t2:90001": "train",
        "t2:90002": "test",
    }
    return dataset, evaluate_g1_dataset_integrity(dataset, repo)


def test_undated_recall_is_excluded_from_both_splits_and_reported(repo: Repository) -> None:
    _seed_dated_recall(repo, 5)
    _seed_recall(
        repo,
        "90003",
        [VENT_K],
        _events(400, 6, VENT_K, "NEWPORT", "90003")
        + _events(410, 1, OTHER_VENT_K, "OTHER", "90003"),
        initiated=None,
    )
    dataset = build_dual_track_dataset(repo)

    assert _split_cases(dataset) == {"t1:94228": "test", "t2:94228": "test"}
    assert [
        (x.case_id, x.split, x.reason, x.searchable_positive_ids, x.unsearchable_positive_ids)
        for x in dataset.excluded_cases
    ] == [
        ("t1:90003", None, "missing_initiation_date", _keys(400, 6), {"410"}),
        ("t2:90003", None, "missing_initiation_date", _keys(400, 6), {"410"}),
    ]
    g1 = evaluate_g1_dataset_integrity(dataset, repo)
    assert g1.passed is True
    assert g1.details["undated_recalls_excluded"] == 1
    assert (g1.details["track2_train"], g1.details["track2_test"]) == (0, 1)
    assert g1.details["excluded_recalls"][1] == {
        "case_id": "t2:90003",
        "track": "track2_h9_blinded",
        "split": None,
        "reason": "missing_initiation_date",
        "searchable_positives": 6,
        "unsearchable_positives": 1,
    }


def test_undated_recall_without_positives_is_still_reported(repo: Repository) -> None:
    _seed_recall(repo, "90003", [VENT_K], [], initiated=None)
    dataset = build_dual_track_dataset(repo)
    assert _split_cases(dataset) == {}
    assert [x.reason for x in dataset.excluded_cases] == ["missing_initiation_date"] * 2


def test_event_initiated_date_is_used_when_the_enforcement_date_is_missing(
    repo: Repository,
) -> None:
    _seed_dated_recall(repo, 5)
    _execute(
        repo,
        "UPDATE recall_events SET recall_initiation_date = NULL, "
        "event_date_initiated = '2022-12-31'",
    )
    # Every event was received in 2023, after this date, so only Track 2 can form a case.
    dataset = build_dual_track_dataset(repo)
    assert _split_cases(dataset) == {"t2:94228": "train"}
    assert dataset.excluded_cases == []


def test_split_overlap_and_positive_timing_are_counted_per_track(repo: Repository) -> None:
    _, g1 = _g1_with_both_splits(repo)
    assert g1.passed is True

    track1 = g1.details["track_diagnostics"]["track1_pre_recall"]
    track2 = g1.details["track_diagnostics"]["track2_h9_blinded"]
    # Track 1 train holds the two early positives and the four 2022 negatives. All six are still
    # on file, as negatives, for the 2024 recall.
    assert track1["cross_split_shared_candidates"] == 6
    assert track2["cross_split_shared_candidates"] == 21
    assert g1.details["cross_split_shared_candidates"] == 21
    assert track1["positive_timing"] == {
        "train": {"positives_before_initiation": 2, "positives_on_or_after_initiation": 0},
        "test": {"positives_before_initiation": 5, "positives_on_or_after_initiation": 0},
    }
    assert track2["positive_timing"] == {
        "train": {"positives_before_initiation": 2, "positives_on_or_after_initiation": 4},
        "test": {"positives_before_initiation": 5, "positives_on_or_after_initiation": 1},
    }
    for details in (g1.details, track1, track2):
        assert details["cross_split_shared_positives"] == 0
        assert details["cross_split_shared_oems"] == ["NEWPORT"]
        assert details["cross_split_shared_k_numbers"] == [VENT_K]
    assert track1["protocol"].startswith("prospective pre-recall")
    assert track2["protocol"] == "retrospective H9-blinded retrieval (cutoff_date = None)"


def test_disjoint_splits_report_no_overlap(repo: Repository) -> None:
    _seed_recall(
        repo,
        "90001",
        [VENT_K],
        _events(100, 5, VENT_K, "NEWPORT", "90001") + _events(200, 30, VENT_K, "NEWPORT"),
        initiated=date(2022, 6, 1),
    )
    _seed_recall(
        repo,
        "90002",
        [OTHER_VENT_K],
        _events(300, 5, OTHER_VENT_K, "OTHER", "90002") + _events(400, 30, OTHER_VENT_K, "OTHER"),
        oem="OTHER",
    )
    g1 = evaluate_g1_dataset_integrity(build_dual_track_dataset(repo), repo)
    assert (g1.details["track2_train"], g1.details["track2_test"]) == (1, 1)
    assert g1.details["cross_split_shared_candidates"] == 0
    assert g1.details["cross_split_shared_oems"] == []
    assert g1.details["cross_split_shared_k_numbers"] == []


def test_positive_shared_across_splits_fails_g1(repo: Repository) -> None:
    _, before = _g1_with_both_splits(repo)
    assert before.passed is True
    # One report now names both recalls in Box H9.
    shared = _received(_events(300, 1, VENT_K, "NEWPORT", "90002"), date(2023, 12, 31))
    shared[0].box_h9_links += _vent_event("300", VENT_K, "NEWPORT", recall="90001").box_h9_links
    repo.upsert_maude_batch(shared)

    g1 = evaluate_g1_dataset_integrity(build_dual_track_dataset(repo), repo)
    assert g1.passed is False
    assert g1.details["cross_split_shared_positives"] == 1
    assert g1.details["sample_cross_split_shared_positives"] == ["300"]
    # Nothing else is wrong with the pools, so the shared positive alone fails the gate.
    assert g1.measured_value == 1.0
    assert g1.details["invalid_pools"] == []
    assert g1.details["unembedded_events"] == 0


def test_positive_shared_only_between_tracks_fails_g1(repo: Repository) -> None:
    dataset, _ = _g1_with_both_splits(repo)
    train_only = next(c for c in dataset.track1_cases if c.split == "train")
    test_only = next(c for c in dataset.track2_cases if c.split == "test")
    test_only.positive_ids.add("100")
    test_only.positive_dates["100"] = date(2022, 5, 31)
    test_only.candidate_pool_ids.add("100")
    crossed = dataclasses.replace(dataset, track1_cases=[train_only], track2_cases=[test_only])

    g1 = evaluate_g1_dataset_integrity(crossed, repo)
    assert g1.passed is False
    assert g1.details["cross_split_shared_positives"] == 1
    assert [
        d["cross_split_shared_positives"] for d in g1.details["track_diagnostics"].values()
    ] == [0, 0]


def test_report_shows_exclusions_overlap_timing_and_protocols(repo: Repository) -> None:
    _g1_with_both_splits(repo)
    _seed_recall(repo, "90003", [VENT_K], [], initiated=None)
    md = render_eval_markdown(
        run_evaluation(
            repo,
            embedder=DeterministicHashEmbedder(dim=384),
            n_boot=100,
            persist=False,
        )
    )
    assert "- `track1_pre_recall`: prospective pre-recall retrieval" in md
    assert "- `track2_h9_blinded`: retrospective H9-blinded retrieval (cutoff_date = None)" in md
    assert "- Recalls excluded for a missing initiation date: 1" in md
    assert (
        "Excluded recall t2:90003 (track2_h9_blinded, no split, missing_initiation_date): "
        "0 searchable and 0 unsearchable positives, not counting 21 CFR 806 links"
    ) in md
    assert f"| `track1_pre_recall` | 6 | 0 | NEWPORT | {VENT_K} |" in md
    assert "| `track2_h9_blinded` | train | 2 | 4 |" in md
    assert "| `track2_h9_blinded` | test | 5 | 1 |" in md
    assert "The test split is not an untouched holdout" in md


# --- G0 scan coverage: a pass must mean every indexed text was read ---

OLD_SCAN_CAP = 5000


def _seed_leak_after_the_old_cap(repo: Repository) -> None:
    """Index 5,003 clean texts, then one unflagged leak that sorts last, and quarantine one more."""
    first = 100_000
    bundles = _events(first, OLD_SCAN_CAP + 3, VENT_K, "NEWPORT")
    for key, flagged in ((first + 90_000, False), (first + 90_001, True)):
        bundle = _vent_event(str(key), VENT_K, "NEWPORT")
        bundle.event.earliest_description = "Unit returned under Class I recall Z-2718-2020."
        bundle.event.leakage_flagged = flagged
        bundles.append(bundle)
    repo.upsert_maude_batch(bundles)


def test_g0_scans_past_5000_rows_and_finds_a_leak_there(repo: Repository) -> None:
    _seed_leak_after_the_old_cap(repo)
    g0 = evaluate_g0_zero_leakage(repo)
    assert g0.passed is False
    assert g0.measured_value == 1.0
    assert g0.details["scanned_rows"] == g0.details["total_rows"] == OLD_SCAN_CAP + 4
    assert g0.details["quarantined_rows"] == 1
    assert g0.details["sample_violations"][0]["mdr_report_key"] == "190000"

    # An explicit cap still misses it, but can no longer be mistaken for a full scan.
    capped = evaluate_g0_zero_leakage(repo, sample_limit=OLD_SCAN_CAP)
    assert capped.passed is True
    assert capped.threshold == "== 0 (sample)"
    assert (capped.details["scanned_rows"], capped.details["total_rows"]) == (5000, 5004)
    assert "scanned: 5000/5004 (partial scan, requested)" in render_eval_markdown(_report(capped))


def test_g0_fails_when_a_full_scan_reads_fewer_rows_than_are_indexed(
    repo: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo.upsert_maude_batch(_events(100, 5, VENT_K, "NEWPORT"))
    assert evaluate_g0_zero_leakage(repo).passed is True

    read_all = repo.get_indexed_texts
    monkeypatch.setattr(repo, "get_indexed_texts", lambda limit=None: read_all(4))
    g0 = evaluate_g0_zero_leakage(repo)
    assert g0.passed is False
    assert g0.measured_value == 0.0  # No leak was found; the scan itself was incomplete.
    assert "scanned: 4/5 (full scan)" in render_eval_markdown(_report(g0))


# --- G4: a cluster quote that is not in its report must fail the gate ---


def test_g0_fails_when_the_canary_fails(
    repo: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert evaluate_g0_zero_leakage(repo).passed is True
    monkeypatch.setattr(gates, "run_g0_live_canary", lambda: (False, {"only_clean": False}))
    assert evaluate_g0_zero_leakage(repo).passed is False


def test_g4_fails_when_there_is_no_quote_to_check(repo: Repository) -> None:
    g4 = evaluate_g4_span_grounding(repo)
    assert (g4.passed, g4.details["total_quotes"]) == (False, 0)


def test_g4_fails_when_a_cluster_shows_an_altered_quote(
    repo: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo.upsert_maude_batch(_events(100, 6, VENT_K, "NEWPORT"))
    assert evaluate_g4_span_grounding(repo).passed is True

    def altered(events: Any, **kwargs: Any) -> Any:
        clusters = build_failure_clusters(events, **kwargs)
        quote = clusters[0].quotes[0]
        clusters[0].quotes[0] = quote.model_copy(update={"quote": quote.quote + "!"})
        return clusters

    monkeypatch.setattr(gates, "build_failure_clusters", altered)
    g4 = evaluate_g4_span_grounding(repo)
    assert g4.passed is False
    assert g4.details["unverified_quotes"] == 1


# --- Report provenance: which code, data, and models produced the numbers ---


def test_report_records_code_data_and_model_provenance(
    repo: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    git_output = {"status": " M src/revamp/eval/gates.py", "rev-parse": "abc1234"}
    monkeypatch.setattr(runner, "_git", lambda command, *_args: git_output[command])
    _seed_recall(repo, "90001", [VENT_K], _events(100, 6, VENT_K, "NEWPORT", "90001"))
    before = repo.data_sha256()
    report = run_evaluation(
        repo,
        embedder=DeterministicHashEmbedder(dim=384, model_name="BAAI/bge-small-en-v1.5"),
        n_boot=100,
        persist=True,
    )
    assert (report.git_sha, report.git_dirty, report.db_sha256) == ("abc1234", True, before)
    assert report.embedder is not None
    # The hash embedder carries the ONNX model's name here, and must not pass for it.
    assert report.embedder.backend == "deterministic-hash"
    assert EvalReport.model_validate_json(report.model_dump_json()) == report

    md = render_eval_markdown(report)
    assert "- **Git SHA**: `abc1234`" in md
    assert "- **Git dirty**: yes (uncommitted changes)" in md
    assert f"- **DB SHA-256**: `{before}`" in md
    assert "(backend `deterministic-hash`)" in md

    # Saving the report must not invalidate its own fingerprint, but changing the data must.
    assert repo.data_sha256() == before
    _execute(repo, "UPDATE recall_events SET reason_for_recall = %s", "Edited.")
    assert repo.data_sha256() != before


@pytest.mark.parametrize(
    ("status", "dirty"), [("", False), ("?? new.py", True), (None, None)]
)
def test_git_state_is_unknown_rather_than_clean_without_a_checkout(
    monkeypatch: pytest.MonkeyPatch, status: str | None, dirty: bool | None
) -> None:
    monkeypatch.setattr(runner, "_git", lambda *_args: status)
    assert runner._detect_git_state()[1] is dirty


def test_publishing_refuses_uncommitted_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "_detect_git_state", lambda: ("abc1234", True))
    monkeypatch.setattr(runner, "create_repository", lambda **_: pytest.fail("started a run"))
    result = CliRunner().invoke(runner.app, ["publish"])
    assert result.exit_code == 1 and "Commit first" in result.output


@pytest.mark.parametrize("complete", [True, False])
def test_each_database_has_its_own_published_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, complete: bool
) -> None:
    package = tmp_path / "src/revamp/eval"
    package.mkdir(parents=True)
    pages = {FULL: tmp_path / FULL.document, SAMPLE: tmp_path / SAMPLE.document}
    for page in pages.values():
        page.parent.mkdir(exist_ok=True)
        page.write_text(f"Before\n{README_START}\nold\n{README_END}\nAfter\n", encoding="utf-8")
    report = EvalReport(
        run_id="eval-new",
        created_at=datetime.now(UTC),
        backend="sqlite",
        passed_all_gates=True,
        gates=[],
    )
    repo = SQLiteRepository(":memory:")  # As released, before the newest tables were added.
    monkeypatch.setattr(runner, "_detect_git_state", lambda: ("abc1234", False))
    monkeypatch.setattr(runner, "create_repository", lambda **_: repo)
    monkeypatch.setattr(repo, "complete_years", lambda: (2019, 2025) if complete else None)
    monkeypatch.setattr(runner, "run_evaluation", lambda *_args, **_kwargs: report)
    monkeypatch.setattr(runner, "__file__", str(package / "runner.py"))
    assert CliRunner().invoke(runner.app, ["publish"]).exit_code == 0
    kept, other = (FULL, SAMPLE) if complete else (SAMPLE, FULL)
    assert "eval-new" in pages[kept].read_text(encoding="utf-8")
    assert "eval-new" in (package / kept.report).read_text(encoding="utf-8")
    assert "old" in pages[other].read_text(encoding="utf-8")
    assert not (package / other.report).exists()


def test_evaluation_refuses_to_run_without_its_model(
    repo: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(**_kwargs: Any) -> Any:
        raise OSError("no model")

    monkeypatch.setattr("fastembed.TextEmbedding", _boom)
    with pytest.raises(EmbedderUnavailable):
        run_evaluation(repo, n_boot=100)


def test_g2_reports_every_mismatch_and_the_name_only_ceiling(repo: Repository) -> None:
    _ingest(repo, [*CLEAN_EVENTS, MISMATCH, ("6", "ST PAUL", BD_K)])
    g2 = evaluate_g2_oem_resolution(repo)
    assert (g2.details["correct_rows"], g2.details["scored_rows"]) == (4, 6)
    assert sum(m["rows"] for m in g2.details["mismatches"]) == 2
    # "ST PAUL" is filed under two OEMs, so no name-only resolver can get both rows right.
    assert g2.details["name_only_ceiling"] == round(5 / 6, 4)
    assert g2.details["stale_reference_k_numbers"] == 0


def test_g2_reports_stale_references_without_crediting_them(repo: Repository) -> None:
    _ingest(repo, CLEAN_EVENTS)
    repo.upsert_510k_records(
        [CLEARANCES[PHILIPS_K].model_copy(update={"canonical_oem": "OLD LABEL"})]
    )
    g2 = evaluate_g2_oem_resolution(repo)
    assert g2.passed is False
    assert g2.measured_value == 0.5
    assert g2.details["stale_reference_k_numbers"] == 1
    assert g2.details["recomputed_reference_accuracy"] == 1.0
