"""Lexical field and weight parity between SQLite FTS5 and ParadeDB `pg_search`.

The golden queries run on SQLite always, and on ParadeDB when `TEST_POSTGRES_URL` is set. The
ParadeDB SQL itself is checked offline by capturing what `search_bm25` sends.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from revamp.db.lexical import LEXICAL_FIELD_WEIGHTS
from revamp.db.postgres import PostgresRepository
from revamp.db.sqlite_store import SQLiteRepository
from revamp.models import MaudeEventRecord, MaudeIngestBundle, SearchFilters

_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "db" / "migrations" / "001_schema.sql"
_TEST_POSTGRES_URL = os.environ.get("TEST_POSTGRES_URL", "").strip()

_FIELDS = [column for column, _ in LEXICAL_FIELD_WEIGHTS]
_KEY_PREFIX = "LEXPARITY-"
_K_NUMBER = "K999999"  # scopes searches to this module's rows on a shared ParadeDB


def _bundle(name: str, *, day: int = 1, **fields: Any) -> MaudeIngestBundle:
    key = f"{_KEY_PREFIX}{name}"
    return MaudeIngestBundle(
        event=MaudeEventRecord(
            mdr_report_key=key,
            date_received=date(2022, 1, day),
            product_code="FRN",
            pma_pmn_number=_K_NUMBER,
            content_sha256=key,
            **fields,
        ),
        raw_json={"mdr_report_key": key},
    )


def _search(repo: SQLiteRepository | PostgresRepository, query: str) -> list[tuple[str, float]]:
    hits = repo.search_bm25(SearchFilters(query_text=query, k_number=_K_NUMBER))
    return [(key.removeprefix(_KEY_PREFIX), score) for key, score in hits]


def _delete_rows(repo: PostgresRepository) -> None:
    with repo._pool.connection() as conn:
        for table in ("maude_events", "maude_raw_snapshots"):
            conn.execute(
                f"DELETE FROM {table} WHERE mdr_report_key LIKE %s", (f"{_KEY_PREFIX}%",)
            )


@pytest.fixture()
def sqlite_repo() -> Iterator[SQLiteRepository]:
    repo = SQLiteRepository(":memory:")
    repo.init_schema()
    yield repo
    repo.close()


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param(
            "postgres",
            marks=pytest.mark.skipif(
                not _TEST_POSTGRES_URL, reason="Set TEST_POSTGRES_URL to run on ParadeDB."
            ),
        ),
    ]
)
def any_repo(request: pytest.FixtureRequest) -> Iterator[SQLiteRepository | PostgresRepository]:
    if request.param == "sqlite":
        yield request.getfixturevalue("sqlite_repo")
        return
    repo = PostgresRepository(_TEST_POSTGRES_URL)
    try:
        repo.init_schema()
        _delete_rows(repo)
        yield repo
        _delete_rows(repo)
    finally:
        repo.close()


def _single_field_corpus(token: str) -> list[MaudeIngestBundle]:
    """One event per field, holding `token` in that field only.

    Every event has five one-token fields, so length normalization cancels and only the weights
    can separate the scores. The filler events keep the token's IDF positive.
    """

    def event(name: str, day: int, token_field: str | None) -> MaudeIngestBundle:
        values: dict[str, Any] = {f: token if f == token_field else "filler" for f in _FIELDS}
        values["extracted_codes"] = [values.pop("extracted_codes_text")]
        return _bundle(name, day=day, **values)

    fillers = [event(f"filler{i}", 1, None) for i in range(20)]
    # Low-weight fields get the newest dates, so a tie cannot pass by the date tie-break.
    by_weight = sorted(LEXICAL_FIELD_WEIGHTS, key=lambda fw: -fw[1])
    return fillers + [event(f, 2 + i, f) for i, (f, _) in enumerate(by_weight)]


# ---------------------------------------------------------------------------
# Column order and weights
# ---------------------------------------------------------------------------


def test_field_weights_match_both_index_definitions(sqlite_repo: SQLiteRepository) -> None:
    fts_columns = [
        r[1] for r in sqlite_repo._conn.execute("PRAGMA table_info(maude_events_fts)")
    ]
    assert fts_columns == ["mdr_report_key", *_FIELDS]

    index = re.search(r"USING bm25 \((.*?)\)", _SCHEMA_PATH.read_text(encoding="utf-8"), re.S)
    assert index is not None
    assert [c.strip() for c in index.group(1).split(",")] == ["mdr_report_key", *_FIELDS]


def test_sqlite_passes_one_weight_per_fts_column(sqlite_repo: SQLiteRepository) -> None:
    statements: list[str] = []
    sqlite_repo._conn.set_trace_callback(statements.append)
    _search(sqlite_repo, "bezel")
    sqlite_repo._conn.set_trace_callback(None)

    calls = [m for s in statements for m in re.findall(r"bm25\(maude_events_fts, ([^)]*)\)", s)]
    assert calls == ["0.0, 1.0, 2.5, 0.25, 1.5, 1.5"]


def test_sqlite_scores_each_field_with_its_own_weight(sqlite_repo: SQLiteRepository) -> None:
    sqlite_repo.upsert_maude_batch(_single_field_corpus("zqx77"))
    scores = dict(_search(sqlite_repo, "zqx77"))
    assert set(scores) == set(_FIELDS)

    # With average-length documents and one occurrence, FTS5 scores idf * w * 2.2 / (w + 1.2).
    def saturation(weight: float) -> float:
        return weight * 2.2 / (weight + 1.2)

    base = scores["earliest_description"] / saturation(1.0)
    for field, weight in LEXICAL_FIELD_WEIGHTS:
        assert scores[field] / base == pytest.approx(saturation(weight)), field


@pytest.mark.parametrize(
    ("stronger", "weaker"),
    [
        ("extracted_codes_text", "earliest_description"),
        ("extracted_codes_text", "model_number"),
        ("extracted_codes_text", "canonical_oem"),
        ("model_number", "earliest_description"),
        ("catalog_number", "earliest_description"),
        ("model_number", "canonical_oem"),
        ("earliest_description", "canonical_oem"),
    ],
)
def test_sqlite_ranks_fields_as_intended(
    sqlite_repo: SQLiteRepository, stronger: str, weaker: str
) -> None:
    sqlite_repo.upsert_maude_batch(_single_field_corpus("240.4150"))
    ranked = [name for name, _ in _search(sqlite_repo, "240.4150")]
    assert ranked.index(stronger) < ranked.index(weaker)


# ---------------------------------------------------------------------------
# ParadeDB SQL (offline)
# ---------------------------------------------------------------------------


def test_postgres_lexical_sql_boosts_every_shared_field() -> None:
    executed: list[tuple[str, list[Any]]] = []

    def execute(sql: str, params: list[Any]) -> SimpleNamespace:
        executed.append((sql, params))
        return SimpleNamespace(fetchall=lambda: [{"mdr_report_key": "1", "score": 2}])

    conn = SimpleNamespace(execute=execute)
    repo = PostgresRepository.__new__(PostgresRepository)
    repo._pool = SimpleNamespace(connection=lambda: nullcontext(conn))  # type: ignore[assignment]

    hits = repo.search_bm25(SearchFilters(query_text="Medtronic bezel", product_code="FRN"), 7)
    assert hits == [("1", 2.0)]

    [(sql, params)] = executed
    matches = re.findall(r"e\.(\w+) \|\|\| %s::pdb\.boost\(([\d.]+)\)", sql)
    assert [(column, float(weight)) for column, weight in matches] == [
        ("earliest_description", 1.0),
        ("extracted_codes_text", 2.5),
        ("canonical_oem", 0.25),
        ("model_number", 1.5),
        ("catalog_number", 1.5),
    ]
    assert sql.count("|||") == len(matches)
    assert "pdb.score(e.mdr_report_key) AS score" in sql
    assert "ORDER BY score DESC, e.mdr_report_key ASC" in sql
    # The field matches are one parenthesized group, so OR cannot bypass the leakage filter.
    assert re.search(r"WHERE \([^\n]*\)\n\s*AND e\.leakage_flagged = FALSE", sql)
    assert params == ["Medtronic bezel"] * 5 + ["FRN", 7]
    assert sql.count("%s") == len(params)


# ---------------------------------------------------------------------------
# Golden queries (both backends)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        pytest.param("Medtronic", {"oem"}, id="oem-only"),
        pytest.param("MMT7510", {"model"}, id="model"),
        pytest.param("CAT99812", {"catalog"}, id="catalog"),
        pytest.param("240.4150", {"code"}, id="code"),
        pytest.param("cracked bezel", {"narrative"}, id="narrative"),
        pytest.param("Medtronic cracked bezel", {"oem", "narrative"}, id="oem-and-narrative"),
        pytest.param("sterilizer", set(), id="no-match"),
    ],
)
def test_golden_query_hits(
    any_repo: SQLiteRepository | PostgresRepository, query: str, expected: set[str]
) -> None:
    any_repo.upsert_maude_batch(
        [
            _bundle("oem", canonical_oem="MEDTRONIC", earliest_description="Pump stopped."),
            _bundle("model", model_number="MMT7510", earliest_description="Screen went dark."),
            _bundle("catalog", catalog_number="CAT99812", earliest_description="Door jammed."),
            _bundle("code", extracted_codes=["240.4150"], earliest_description="Alarm sounded."),
            _bundle("narrative", earliest_description="Technician found a cracked bezel post."),
        ]
    )
    hits = _search(any_repo, query)
    assert {name for name, _ in hits} == expected
    assert all(score > 0 for _, score in hits)
