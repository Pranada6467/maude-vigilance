"""Device codes: what counts as one, and that reports containing it come first."""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from datetime import date
from pathlib import Path

import pytest

from revamp.db.sqlite_store import SQLiteRepository
from revamp.dossier.renderer import build_dossier_payload
from revamp.ingest.codes import code_pattern, count_codes, extract_codes, index_codes, query_codes
from revamp.models import MaudeEventRecord, MaudeIngestBundle, SearchFilters
from revamp.retrieval.embeddings import DeterministicHashEmbedder, EmbedderUnavailable
from revamp.retrieval.hybrid import NO_MODEL_NOTICE, HybridRetriever

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reindex_codes import reindex  # noqa: E402

CODES = [
    "K182041",
    "P120001",
    "240.4150",
    "301.100.000",
    "PRT-00490-001",
    "15031-000-0028",
    "21-2120-0102-51",
    "Z-800WF",
    "Z800WF",
    "HAMILTON-C6",
    "HT70M-JP-NA",
    "799EMVP0101",
    "100-105TSA",
    "V60",
    "PB980",
    "INFX8000F",
]


@pytest.mark.parametrize("code", CODES)
def test_a_code_is_found_by_both_ingestion_and_search(code: str) -> None:
    text = f"The nurse saw {code}, then swapped the unit."
    assert code in index_codes(text)
    assert code in query_codes(text)
    assert code.replace("-", "") in index_codes(text)
    for span in extract_codes(text):
        assert text[span.start : span.end] == span.token


@pytest.mark.parametrize(
    "text",
    [
        "a 70-year-old patient (82YEAROLD) on 3-way tubing",
        "gave 500ml, 15kg, 10-12mL and 1500 mL at 40-50 breaths, 12.5 mg",
        "on 2023-12-28, 12-28-2023, 12.28.2023, 20231228, 15-JUN-2022 and in 2024",
        "ZIP code 90210 or 12345-6789",
        "SpO2 and EtCO2 fell during over-infusion; COVID-19 ward",
        "Port 1001, page 4510 and lot 7788",
        "software-5 menu",
    ],
)
def test_quantities_dates_and_ages_are_not_codes(text: str) -> None:
    assert index_codes(text) == []
    assert query_codes(text) == []


def test_digits_alone_need_context_in_a_report_but_not_in_a_query() -> None:
    assert index_codes("Alarm 41626 and model 8100; 1430 calls") == ["41626", "8100"]
    assert query_codes("Alaris 8100 stopped") == ["8100"]
    assert index_codes("Alaris 8100 stopped") == []
    assert query_codes("41626") == ["41626"]


def test_the_word_code_makes_any_mixed_token_a_code() -> None:
    assert query_codes("alarm with code 316-BLOWER") == ["316-BLOWER", "316BLOWER"]
    assert query_codes("alarm with 316-BLOWER") == []


def test_recall_numbers_are_never_stored_as_codes() -> None:
    text = "See Z-2718-2020 and Z 94-2024 for Z-800WF"
    assert index_codes(text) == ["Z-800WF", "Z800WF"]
    assert query_codes(text) == ["Z-800WF", "Z800WF"]


def test_subsystem_names_are_indexed_in_capitals_only_and_searched_as_words() -> None:
    assert index_codes("The LED led to an IUI fault") == ["LED", "IUI"]
    assert query_codes("IUI fault") == query_codes("led") == []


@pytest.mark.parametrize("code", ["PCB", "LED", "HAMILTONC6", "VDR4"])
def test_a_code_typed_alone_is_searched_as_a_code(code: str) -> None:
    assert query_codes(code) == query_codes(f" {code} ") == [code]
    assert query_codes(f"{code} was replaced") == []


@pytest.mark.parametrize("text", ["COVID-19", "Z-0482-2025", "PUMP", "alarm", ""])
def test_a_word_or_recall_number_typed_alone_is_not_a_code(text: str) -> None:
    assert query_codes(text) == []


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("error 240.4150.", True),
        ("(240.4150)", True),
        ("240.41501", False),
        ("1240.4150", False),
        ("X240.4150", False),
        ("240x4150", False),
        ("ERROR240.4150", False),
    ],
)
def test_a_code_must_stand_on_its_own(text: str, found: bool) -> None:
    assert bool(count_codes([text], ["240.4150"])) is found


def test_count_codes_counts_codes_not_mentions() -> None:
    fields = ["Z-800WF z-800wf", "model 8100"]
    assert count_codes(fields, ["Z-800WF", "8100", "V60"]) == 2
    assert count_codes(["E402", "shows E402"], ["E402"]) == 1  # In two fields, still one code.
    # Both databases build their pattern here, so its metacharacters must be escaped.
    assert code_pattern("A.B") == r"(?<![A-Za-z0-9])A\.B(?![A-Za-z0-9])"


def _report(key: str, description: str, received: date = date(2022, 1, 1), **fields: str):
    codes = index_codes(description, fields.get("model_number", ""))
    event = MaudeEventRecord(
        mdr_report_key=key,
        product_code="FRN",
        date_received=received,
        earliest_description=description,
        earliest_description_sha256=f"sha-{key}",
        earliest_text_key=1,
        extracted_codes=codes,
        **fields,
    )
    return MaudeIngestBundle(event=event, raw_json={})


class _BrokenModel:
    model_name = "missing"
    dim = 384

    def embed_texts(self, texts):
        raise EmbedderUnavailable("missing")

    def embed_query(self, text):
        raise EmbedderUnavailable("missing")


@pytest.fixture
def repo():
    repo = SQLiteRepository(":memory:")
    repo.init_schema()
    prose = "pump alarm during use, pump alarm code during use, alarm during use"
    repo.upsert_maude_batch(
        [
            *(_report(f"prose-{n}", f"{prose} {n}") for n in range(8)),
            _report("one-old", "Unit shut down showing 240.4150", date(2020, 1, 1)),
            _report("one-new", "Screen went dark, 240.4150 logged", date(2021, 1, 1)),
            _report("near", "Screen went dark, 240.41501 logged", date(2023, 1, 1)),
            _report("both", "Z-800WF board replaced after 240.4150", date(2019, 1, 1)),
            _report("model", "Went dark", date(2019, 1, 1), model_number="8100"),
        ]
    )
    embedder = DeterministicHashEmbedder(dim=384)
    missing = repo.get_missing_embedding_texts(limit=100)
    repo.upsert_embeddings({s: embedder.embed_query(t) for s, t in missing}, model_name="hash")
    yield repo
    repo.close()


def _keys(response) -> list[str]:
    return [hit.mdr_report_key for hit in response.hits]


def test_exact_mode_ranks_by_codes_matched_then_newest(repo) -> None:
    retriever = HybridRetriever(repo, DeterministicHashEmbedder(dim=384))
    query = SearchFilters(query_text="Z-800WF 240.4150", limit=20)
    assert _keys(retriever.search(query, mode="exact_code")) == ["both", "one-new", "one-old"]


def test_hybrid_puts_every_exact_match_above_every_other_report(repo) -> None:
    retriever = HybridRetriever(repo, DeterministicHashEmbedder(dim=384))
    query = SearchFilters(query_text="pump alarm with code 240.4150 during use", limit=20)
    keys = _keys(retriever.search(query))
    assert set(keys[:3]) == {"both", "one-new", "one-old"}
    assert "near" in keys[3:]
    two_codes = SearchFilters(query_text="pump alarm 240.4150 Z-800WF during use", limit=20)
    assert _keys(retriever.search(two_codes))[0] == "both"
    assert _keys(retriever.search(SearchFilters(query_text="pump alarm 8100")))[0] == "model"


def test_a_missing_model_leaves_a_visible_keyword_search(repo, tmp_path) -> None:
    retriever = HybridRetriever(repo, _BrokenModel())
    query = SearchFilters(query_text="pump alarm 240.4150")
    hybrid = retriever.search(query)
    assert hybrid.retrieval_mode == "keyword_only"
    assert hybrid.notices == [NO_MODEL_NOTICE]
    assert len(hybrid.hits) == 11
    assert all("dense" not in hit.channel_scores for hit in hybrid.hits)

    dense = retriever.search(query, mode="dense")
    assert (dense.hits, dense.notices) == ([], [NO_MODEL_NOTICE])
    assert retriever.search(query, mode="bm25").notices == []

    dossier = build_dossier_payload(
        repo, product_code="FRN", search_query="pump", retriever=retriever
    )
    assert NO_MODEL_NOTICE in dossier.data_caveats


def test_reindexing_updates_visible_reports_and_changes_nothing_but_codes(tmp_path) -> None:
    path = tmp_path / "reports.db"
    stale = {"extracted_codes": ["70-YEAR-OLD"]}
    bundles = [
        _report("visible", "70-year-old patient, unit showed 240.4150"),
        _report("hidden", "Recalled unit showed 240.4150", leakage_flagged=True),
    ]
    repo = SQLiteRepository(path)
    repo.init_schema()
    repo.upsert_maude_batch(
        [b.model_copy(update={"event": b.event.model_copy(update=stale)}) for b in bundles]
    )
    repo.close()

    def read() -> tuple[list[tuple], list[tuple]]:
        with closing(sqlite3.connect(path)) as conn:
            conn.row_factory = sqlite3.Row
            events = [dict(row) for row in conn.execute("SELECT * FROM maude_events ORDER BY 1")]
            index = "SELECT mdr_report_key, extracted_codes_text FROM maude_events_fts"
            return events, [tuple(row) for row in conn.execute(index)]

    def version() -> int:
        with closing(SQLiteRepository(path)) as repo:
            return repo.data_version()

    before, _ = read()
    marked = version()
    assert reindex(path)["reports_changed"] == 2
    after, indexed = read()
    for old, new in zip(before, after, strict=True):
        assert json.loads(new["extracted_codes_json"]) == ["240.4150"]
        changed = {column for column in old if old[column] != new[column]}
        assert changed == {"extracted_codes_json", "extracted_codes_text"}
    assert indexed == [("visible", "240.4150")]
    assert version() == marked + 1  # A running app checks its published evaluation again.
    assert reindex(path)["reports_changed"] == 0
    assert version() == marked + 1
    with pytest.raises(sqlite3.OperationalError):
        reindex(tmp_path / "typo.db")
    assert not (tmp_path / "typo.db").exists()
