"""The shortcuts that keep a large database fast must not change what is found."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, timedelta

import numpy as np
import pytest

from revamp.db import sqlite_store
from revamp.db.shared import rank_scores
from revamp.db.sqlite_store import SQLiteRepository
from revamp.ingest.codes import count_codes
from revamp.ingest.leakage import compute_text_sha256
from revamp.models import MaudeEventRecord, MaudeIngestBundle, SearchFilters
from revamp.retrieval.embeddings import DeterministicHashEmbedder, backfill_embeddings

FAULTS = ["battery failed", "keypad stuck", "alarm silent", "display dim", "motor stalled"]


def _bundle(key: int, text: str, *, hidden: bool = False, **fields: str) -> MaudeIngestBundle:
    event = MaudeEventRecord(
        mdr_report_key=str(key),
        date_received=date(2023, 1, 1) + timedelta(days=key % 300),
        product_code="CBK" if key % 3 == 0 else "FRN",
        canonical_oem=fields.pop("canonical_oem", "BAXTER"),
        earliest_text_key=key,
        earliest_description=text,
        earliest_description_sha256=compute_text_sha256(text),
        leakage_flagged=hidden,
        content_sha256=f"{key}:{text}",
        **fields,
    )
    return MaudeIngestBundle(event=event, raw_json={})


@pytest.fixture
def repo() -> Iterator[SQLiteRepository]:
    store = SQLiteRepository(":memory:")
    store.init_schema()
    # 60 narratives, some filed many times, as in FDA's data.
    store.upsert_maude_batch(
        [
            _bundle(n, f"{FAULTS[n % 5]} in ward {n % 60 // 5}", hidden=n % 7 == 0)
            for n in range(1, 400)
        ]
    )
    backfill_embeddings(store, DeterministicHashEmbedder())
    yield store
    store.close()


@pytest.mark.parametrize("limit", [1, 7, 60, 1000])
@pytest.mark.parametrize(
    "scope", [{}, {"product_code": "CBK"}, {"as_of_date": date(2023, 4, 1)}], ids=str
)
def test_best_first_ranking_equals_scoring_every_report(
    repo: SQLiteRepository, monkeypatch: pytest.MonkeyPatch, scope: dict, limit: int
) -> None:
    filters = SearchFilters(**scope)
    query = np.array(DeterministicHashEmbedder().embed_query("battery failed in ward 3"))
    events = repo.get_asof_events(filters, limit=1000)
    vectors = repo.get_embeddings([e.earliest_description_sha256 for e in events], 384)
    expected = rank_scores(
        (
            (e.mdr_report_key, float(vectors[e.earliest_description_sha256] @ query))
            for e in events
        ),
        limit,
    )
    monkeypatch.setattr(sqlite_store, "_FEW_REPORTS", 0)
    monkeypatch.setattr(sqlite_store, "_FIRST_NARRATIVES", 1)
    found = repo.search_dense(filters, query.tolist(), limit)
    assert [key for key, _ in found] == [key for key, _ in expected]


def test_equal_scores_are_ordered_by_report_and_not_by_when_they_were_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SQLiteRepository(":memory:")
    store.init_schema()
    bundles = [_bundle(n, f"text {n}") for n in range(1, 10)]
    store.upsert_maude_batch(bundles)
    vector = np.eye(1, 384)[0].tolist()
    for bundle in reversed(bundles):  # So the lowest report number is stored last.
        store.upsert_embeddings({bundle.event.earliest_description_sha256: vector})
    monkeypatch.setattr(sqlite_store, "_FEW_REPORTS", 0)
    monkeypatch.setattr(sqlite_store, "_FIRST_NARRATIVES", 1)
    assert [key for key, _ in store.search_dense(SearchFilters(), vector, 2)] == ["1", "2"]
    store.close()


def test_a_changed_narrative_is_found_by_its_new_text_only(repo: SQLiteRepository) -> None:
    embedder = DeterministicHashEmbedder()
    repo.search_dense(SearchFilters(), embedder.embed_query("smoke"), 5)  # Fills the memory.
    repo.upsert_maude_batch([_bundle(1, "smoke from the housing")])
    backfill_embeddings(repo, embedder)
    [(key, score)] = repo.search_dense(
        SearchFilters(), embedder.embed_query("smoke from the housing"), 1
    )
    assert key == "1" and score == pytest.approx(1.0)
    assert [k for k, _ in repo.search_bm25(SearchFilters(query_text="smoke"))] == ["1"]
    assert "1" not in dict(repo.search_bm25(SearchFilters(query_text="keypad"), limit=1000))


def test_a_new_name_is_known_at_once(repo: SQLiteRepository) -> None:
    assert repo.resolve_entity(brand_or_oem="Zephyr") is None
    repo.upsert_maude_batch([_bundle(900, "leak", brand_name="ZEPHYR 5", canonical_oem="ACME")])
    found = repo.resolve_entity(brand_or_oem="Zephyr")
    assert found is not None and found.total_mdrs_as_of == 1


@pytest.mark.parametrize("code", ["8100", "BI-700-02000", "240.4150", "V60", "316-BLOWER", "--"])
def test_code_search_finds_every_report_with_the_code(repo: SQLiteRepository, code: str) -> None:
    texts = [
        "unit 8100 failed", "unit 81001 failed", "x8100", "(8100)", "BI-700-02000 broke",
        "BI-700-020001", "error 240.4150.", "error 240.41501", "a v60, off", "V600",
        "code 316-blower", "nothing -- here", "8100/8015",
    ]
    repo.upsert_maude_batch([_bundle(1000 + n, text) for n, text in enumerate(texts)])
    expected = {str(1000 + n) for n, text in enumerate(texts) if count_codes([text], [code])}
    found = repo.search_exact_code(SearchFilters(), [code], limit=1000)
    assert {key for key, _ in found} == expected


def test_a_batch_is_indexed_with_one_read_of_the_keyword_index(repo: SQLiteRepository) -> None:
    statements: list[str] = []
    repo._conn.set_trace_callback(statements.append)
    repo.upsert_maude_batch([_bundle(n, "new text") for n in range(1, 200)])
    repo._conn.set_trace_callback(None)
    assert sum("DELETE FROM maude_events_fts" in statement for statement in statements) == 1
