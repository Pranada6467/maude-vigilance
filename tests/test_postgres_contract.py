"""ParadeDB schema checks that need no server, and one end-to-end test that needs a live one.

The shared queries in `revamp.db.repository` run against SQLite in every test, so the offline part
checks that both schemas agree, and that the SQL only ParadeDB runs is built correctly. The live
part runs in CI, or wherever `TEST_POSTGRES_URL` points at a ParadeDB server.
"""

from __future__ import annotations

import hashlib
import os
import re
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlglot
from sqlglot import exp

from revamp.db.lexical import query_terms
from revamp.db.postgres import PostgresRepository, _format_pgvector
from revamp.db.repository import _alias_key, escape_like
from revamp.db.shared import RecallScope
from revamp.db.sqlite_store import SQLiteRepository
from revamp.ingest.codes import code_pattern
from revamp.models import (
    BoxH9LinkRecord,
    DeviceEntityRecord,
    EvalReport,
    Fda510kRecord,
    GateResult,
    MaudeEventRecord,
    MaudeIngestBundle,
    MaudeTextRecord,
    OemAliasRecord,
    QuarantinedMaudeMetadata,
    RecallEventRecord,
    SearchFilters,
    UsageEventCreate,
    WatermarkRecord,
)
from revamp.retrieval.embeddings import DeterministicHashEmbedder
from revamp.retrieval.hybrid import HybridRetriever

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCHEMA_PATH = _REPO_ROOT / "db" / "migrations" / "001_schema.sql"

_TEST_POSTGRES_URL = os.environ.get("TEST_POSTGRES_URL", "").strip()


def _split_schema_sections(ddl: str) -> tuple[list[str], list[str]]:
    """Split `001_schema.sql` into sqlglot-parseable statements and BM25 indexes."""
    code = "\n".join(line for line in ddl.splitlines() if not line.lstrip().startswith("--"))
    statements = [raw.strip() for raw in code.split(";") if raw.strip()]
    bm25 = [s for s in statements if re.search(r"\bUSING\s+bm25\b", s, re.IGNORECASE)]
    return [s for s in statements if s not in bm25], bm25


def _parse_schema_catalog(ddl: str) -> tuple[dict[str, set[str]], dict[str, set[tuple[str, ...]]]]:
    """Return `(table -> columns, table -> set of PK/unique column tuples)` via `sqlglot`."""
    standard_stmts, _ = _split_schema_sections(ddl)
    tables: dict[str, set[str]] = {}
    unique_keys: dict[str, set[tuple[str, ...]]] = {}

    for stmt in standard_stmts:
        if stmt.upper().startswith("CREATE EXTENSION"):
            continue
        parsed = sqlglot.parse_one(stmt, read="postgres")
        if not isinstance(parsed, exp.Create):
            continue
        if (parsed.args.get("kind") or "").upper() != "TABLE":
            continue
        schema_expr = parsed.this
        assert isinstance(schema_expr, exp.Schema)
        tbl_name = schema_expr.this.name.lower()
        cols: set[str] = set()
        pk_tuples: set[tuple[str, ...]] = set()

        for expr in schema_expr.expressions:
            if isinstance(expr, exp.ColumnDef):
                col_name = expr.name.lower()
                cols.add(col_name)
                for constraint in expr.args.get("constraints") or []:
                    if isinstance(
                        constraint.kind,
                        (exp.PrimaryKeyColumnConstraint, exp.UniqueColumnConstraint),
                    ):
                        pk_tuples.add((col_name,))
            elif isinstance(expr, exp.PrimaryKey):
                pk_cols = tuple(c.name.lower() for c in expr.expressions)
                if pk_cols:
                    pk_tuples.add(pk_cols)

        tables[tbl_name] = cols
        unique_keys[tbl_name] = pk_tuples

    return tables, unique_keys


# ---------------------------------------------------------------------------
# Part A: ALWAYS-ON offline static contract tests
# ---------------------------------------------------------------------------


def test_001_schema_sql_parses_cleanly_with_sqlglot_and_defines_required_objects() -> None:
    ddl = _SCHEMA_PATH.read_text(encoding="utf-8")
    standard_stmts, bm25_stmts = _split_schema_sections(ddl)

    # Every standard DDL statement (tables, btree/gin/hnsw indexes) parses cleanly in Postgres
    parsed_count = 0
    for stmt in standard_stmts:
        if stmt.upper().startswith("CREATE EXTENSION"):
            continue
        ast_node = sqlglot.parse_one(stmt, read="postgres")
        assert ast_node is not None
        parsed_count += 1
    assert parsed_count >= 25

    # Required PostgreSQL / ParadeDB extensions
    for ext in ("pg_search", "vector", "pg_trgm"):
        assert re.search(rf"CREATE\s+EXTENSION\s+IF\s+NOT\s+EXISTS\s+{ext}\b", ddl, re.IGNORECASE)

    # ParadeDB BM25 index exists and indexes ONLY clean columns (never quarantined_*)
    assert len(bm25_stmts) == 1
    bm25_sql = bm25_stmts[0]
    assert "idx_maude_events_bm25" in bm25_sql
    assert "key_field = 'mdr_report_key'" in bm25_sql
    assert "quarantined_" not in bm25_sql.lower()


def test_both_schemas_have_the_same_tables_and_columns() -> None:
    """The shared queries run on SQLite in every test, so equal columns let them run on Postgres."""
    tables, unique_keys = _parse_schema_catalog(_SCHEMA_PATH.read_text(encoding="utf-8"))
    repo = SQLiteRepository(":memory:")
    try:
        repo.init_schema()
        stored = [
            name
            for (name,) in repo._conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            if not name.startswith("maude_events_fts")
        ]
        assert set(stored) == set(tables)
        for table in stored:
            info = list(repo._conn.execute(f"PRAGMA table_info({table})"))
            # SQLite keeps a vector's length beside it. Postgres needs a column for row order.
            expected = tables[table] - {"snapshot_seq"} | (
                {"dim"} if table == "text_embeddings" else set()
            )
            assert {row[1] for row in info} == {repo._column(name) for name in expected}, table
            key = tuple(row[1] for row in sorted(info, key=lambda row: row[5]) if row[5])
            assert key in unique_keys[table], table
    finally:
        repo.close()


def test_helpers_keep_user_text_literal() -> None:
    assert _format_pgvector([0.5, -1.25, 0.0]) == "[0.5,-1.25,0]"
    assert escape_like("100%_A\\b\x00") == "100\\%\\_a\\\\b"
    for blank in ("'; -- ", "%%%", "\x00\x00"):
        assert _alias_key(blank) == ""

    terms = query_terms(
        "Device may cause potential patient harm due to bezel post crack error 240.4150 "
        "on PRT-00490-001 rate/therapy."
    )
    assert terms[0] == "240.4150"  # Codes go first, so a long query cannot push them out.
    assert {"PRT-00490-001", "bezel", "rate", "therapy"} <= set(terms)
    assert not {"Device", "may", "potential", "patient", "OR"} & set(terms)


# ---------------------------------------------------------------------------
# Part B: Live ParadeDB integration tests (guarded by TEST_POSTGRES_URL)
# ---------------------------------------------------------------------------


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.mark.skipif(
    not _TEST_POSTGRES_URL,
    reason="Set TEST_POSTGRES_URL to run live ParadeDB integration tests.",
)
def test_paradedb_live_end_to_end_contract() -> None:
    repo = PostgresRepository(_TEST_POSTGRES_URL)
    embedder = DeterministicHashEmbedder(dim=384)
    try:
        repo.init_schema()
        assert repo.backend_name() == "postgres"

        # Clean tables before isolated test assertions
        with repo._pool.connection() as conn:
            conn.execute(
                """
                TRUNCATE TABLE
                    usage_events, eval_runs, text_embeddings, box_h9_links,
                    mdr_text_key_watermarks, maude_product_problems, maude_texts,
                    maude_events, maude_raw_snapshots, recall_events,
                    device_entities, oem_aliases, fda_510k_clearances, ingest_runs
                CASCADE
                """
            )
            conn.commit()

        # 1. 510(k) + OEM alias + device entities (including non-510k PMA entity)
        assert (
            repo.upsert_510k_records(
                [
                    Fda510kRecord(
                        k_number="K182041",
                        applicant="CAREFUSION 303, INC.",
                        canonical_oem="BECTON DICKINSON",
                        device_name="Alaris Pump Module 8100",
                        product_code="FRN",
                        decision_date=date(2018, 9, 10),
                    )
                ]
            )
            == 1
        )
        assert (
            repo.upsert_oem_aliases(
                [
                    OemAliasRecord(
                        alias_norm="carefusion 303 inc",
                        raw_name="CAREFUSION 303, INC.",
                        canonical_oem="BECTON DICKINSON",
                        source="fda_510k",
                        confidence=1.0,
                    )
                ]
            )
            == 1
        )
        assert (
            repo.upsert_device_entities(
                [
                    DeviceEntityRecord(
                        entity_id="K182041",
                        k_number="K182041",
                        product_code="FRN",
                        canonical_oem="BECTON DICKINSON",
                        device_name="Alaris 8100",
                        brand_names=["Alaris"],
                        model_numbers=["8100"],
                        mdr_count=2,
                    ),
                    DeviceEntityRecord(
                        entity_id="P990001",
                        k_number="P990001",  # Not in fda_510k_clearances -> verifies no FK error
                        product_code="CBK",
                        canonical_oem="MEDTRONIC",
                        device_name="PMA Ventilator",
                        mdr_count=1,
                    ),
                ]
            )
            == 2
        )

        # 2. Recalls + watermarks
        assert (
            repo.upsert_recall_events(
                [
                    RecallEventRecord(
                        res_event_number="88071",
                        recall_number="Z-2718-2022",
                        classification="Class I",
                        product_code="FRN",
                        k_numbers=["K182041"],
                        firm_fei_number="3003768277",
                        recalling_firm="CareFusion 303",
                        canonical_oem="BECTON DICKINSON",
                        reason_for_recall="Bezel crack error 240.4150 on PRT-00490-001",
                        recall_initiation_date=date(2022, 7, 15),
                    )
                ]
            )
            == 1
        )
        assert (
            repo.upsert_watermarks(
                [
                    WatermarkRecord(
                        date_received=date(2022, 7, 15),
                        min_mdr_text_key=45000,
                        median_min_key=50000,
                        max_mdr_text_key=55000,
                        sample_count=50,
                    )
                ]
            )
            == 1
        )
        assert repo.get_watermark_for_date(date(2022, 7, 15)) == 50000

        # 3. MAUDE batch: clean pre-recall, post-cutoff, watermark breach, leakage-flagged
        desc_clean = (
            "Alaris 8100 LVP module displayed error 240.4150 after bezel crack on PRT-00490-001."
        )
        desc_post = "Post-recall pump bezel crack error 240.4150."
        desc_wm = "Backfilled narrative beyond watermark key."
        desc_leak = "Returned under Class I recall Z-2718-2022."

        def _mk_bundle(
            key: str,
            dt: date,
            tkey: int,
            desc: str,
            *,
            leaked: bool = False,
            h9: list[BoxH9LinkRecord] | None = None,
            codes: list[str] | None = None,
        ) -> MaudeIngestBundle:
            sha = _sha(desc)
            return MaudeIngestBundle(
                event=MaudeEventRecord(
                    mdr_report_key=key,
                    report_number=f"RPT-{key}",
                    date_received=dt,
                    event_type="Malfunction",
                    product_code="FRN",
                    pma_pmn_number="K182041",
                    raw_manufacturer="CAREFUSION 303, INC.",
                    canonical_oem="BECTON DICKINSON",
                    brand_name="Alaris",
                    model_number="8100",
                    catalog_number="PRT-00490-001",
                    earliest_text_key=tkey,
                    earliest_description=desc,
                    earliest_description_sha256=sha,
                    extracted_codes=codes or ["240.4150", "PRT-00490-001", "K182041"],
                    product_problems=["Pump Stopped"],
                    leakage_flagged=leaked,
                    content_sha256=_sha(f"{key}:{desc}"),
                    quarantined=QuarantinedMaudeMetadata(
                        removal_correction_number="Z-2718-2022",
                        remedial_action=["Recall"],
                        date_changed=date(2022, 8, 1),
                    ),
                ),
                raw_json={
                    "mdr_report_key": key,
                    "pma_pmn_number": "K182041",
                    "manufacturer_name": "CAREFUSION 303, INC.",
                },
                texts=[
                    MaudeTextRecord(
                        mdr_report_key=key,
                        mdr_text_key=tkey,
                        text_type_code="Description of Event or Problem",
                        text_content=desc,
                        text_sha256=sha,
                    )
                ],
                box_h9_links=h9 or [],
            )

        bundles = [
            _mk_bundle(
                "PG-CLEAN-1",
                date(2022, 5, 1),
                40000,
                desc_clean,
                h9=[
                    BoxH9LinkRecord(
                        mdr_report_key="PG-CLEAN-1",
                        raw_value="Z-2718-2022",
                        link_type="z_number",
                        normalized_id="Z-2718-2022",
                    )
                ],
            ),
            _mk_bundle("PG-POST-2", date(2022, 8, 1), 60000, desc_post),
            _mk_bundle("PG-WM-3", date(2022, 6, 1), 65000, desc_wm, codes=["K182041"]),
            _mk_bundle("PG-LEAK-4", date(2022, 4, 1), 35000, desc_leak, leaked=True),
        ]
        assert repo.upsert_maude_batch(bundles) == 4

        # 4. As-of temporal cutoff & G0 quarantine checks
        cutoff = date(2022, 7, 15)
        asof = repo.get_asof_events(SearchFilters(product_code="FRN", as_of_date=cutoff))
        assert [e.mdr_report_key for e in asof] == ["PG-CLEAN-1"]
        assert asof[0].quarantined is None
        assert repo.count_asof_events(SearchFilters(product_code="FRN", as_of_date=cutoff)) == 1

        # 5. Embeddings + ParadeDB BM25 (`|||`, `pdb.score`) + exact_code + pgvector dense
        missing = repo.get_missing_embedding_texts(limit=100)
        assert len(missing) == 3
        vectors = {sha: embedder.embed_query(txt) for sha, txt in missing}
        assert repo.upsert_embeddings(vectors, model_name=embedder.model_name) == 3
        stored = repo.get_embeddings([*vectors, "absent"], embedder.dim)
        assert set(stored) == set(vectors)
        for sha, vector in vectors.items():
            assert stored[sha].tolist() == pytest.approx(vector, abs=1e-5)

        bm25_hits = repo.search_bm25(
            SearchFilters(query_text="bezel crack error 240.4150", as_of_date=cutoff)
        )
        assert bm25_hits and bm25_hits[0][0] == "PG-CLEAN-1"

        exact_hits = repo.search_exact_code(
            SearchFilters(as_of_date=cutoff),
            code_tokens=["240.4150", "PRT-00490-001"],
        )
        assert exact_hits and exact_hits[0][0] == "PG-CLEAN-1"

        dense_hits = repo.search_dense(
            SearchFilters(as_of_date=cutoff),
            query_vector=embedder.embed_query("bezel crack error 240.4150"),
        )
        assert dense_hits and dense_hits[0][0] == "PG-CLEAN-1"

        retriever = HybridRetriever(repo, embedder=embedder)
        resp = retriever.search(
            SearchFilters(query_text="bezel crack 240.4150", as_of_date=cutoff),
            mode="hybrid",
        )
        assert [h.mdr_report_key for h in resp.hits] == ["PG-CLEAN-1"]

        # 6. Analytical, entity, H9, eval, and telemetry parity
        prof = repo.resolve_entity(k_number="K182041", as_of_date=cutoff)
        assert prof is not None and prof.canonical_oem == "BECTON DICKINSON"
        assert prof.total_mdrs_as_of == 1
        assert repo.resolve_entity(brand_or_oem="'; -- ") is None
        assert repo.resolve_entity(brand_or_oem="%%%") is None
        assert repo.resolve_entity(brand_or_oem="\x00\x00") is None
        assert repo.get_h9_positives_for_recall("88071", ["Z-2718-2022"]) == {"PG-CLEAN-1"}
        assert len(repo.get_oem_resolution_pairs()) >= 3
        assert dict(repo.get_first_maude_filings())["PG-CLEAN-1"] == {
            "pma_pmn_number": "K182041",
            "manufacturer_name": "CAREFUSION 303, INC.",
            "device": None,
        }
        assert repo.get_510k_oem_references()["K182041"][1] == "BECTON DICKINSON"
        assert len(repo.get_timeline(SearchFilters(k_number="K182041", as_of_date=cutoff))) == 1
        assert len(repo.get_linked_recalls(RecallScope(k_numbers=["K182041"]))) == 1

        report = EvalReport(
            run_id="pg-test-run",
            created_at=date(2022, 7, 15).strftime("%Y-%m-%dT00:00:00Z"),  # type: ignore[arg-type]
            backend="postgres",
            passed_all_gates=True,
            gates=[
                GateResult(
                    gate_id="G0",
                    name="Zero Leakage",
                    passed=True,
                    metric_name="leakage_violations",
                    measured_value=0.0,
                    threshold="== 0",
                )
            ],
        )
        repo.save_eval_run(report)
        loaded = repo.get_latest_eval_run()
        assert loaded is not None and loaded.run_id == "pg-test-run"

        ev_id = repo.log_usage_event(
            UsageEventCreate(event_type="search", query_text="240.4150", invite_code="PILOT")
        )
        assert ev_id
        summary: dict[str, Any] = repo.get_usage_summary()
        assert summary["unique_sessions"] == 1
        assert summary["total_events"] == 1
        assert summary["by_event_type"]["search"] == 1
    finally:
        with repo._pool.connection() as conn:
            conn.execute(
                """
                TRUNCATE TABLE
                    usage_events, eval_runs, text_embeddings, box_h9_links,
                    mdr_text_key_watermarks, maude_product_problems, maude_texts,
                    maude_events, maude_raw_snapshots, recall_events,
                    device_entities, oem_aliases, fda_510k_clearances, ingest_runs
                CASCADE
                """
            )
            conn.commit()
        repo.close()


def test_repository_session_count():
    repo = SQLiteRepository(":memory:")
    try:
        repo.init_schema()
        assert repo.get_usage_summary()["unique_sessions"] == 0
        for code in ("A", " A ", "B", "", " "):
            repo.log_usage_event(UsageEventCreate(event_type="search", invite_code=code))
        assert repo.get_usage_summary()["unique_sessions"] == 3
    finally:
        repo.close()


def test_postgres_search_and_telemetry_parameters() -> None:
    calls: list[tuple[str, list[Any]]] = []

    def execute(sql: str, params: list[Any]) -> SimpleNamespace:
        calls.append((sql, params))
        return SimpleNamespace(fetchall=list)

    cursor = SimpleNamespace(executemany=lambda sql, rows: calls.extend((sql, r) for r in rows))
    conn = SimpleNamespace(execute=execute, cursor=lambda: nullcontext(cursor))
    repo = PostgresRepository.__new__(PostgresRepository)
    repo._pool = SimpleNamespace(connection=lambda: nullcontext(conn))  # type: ignore[assignment]

    repo.search_exact_code(SearchFilters(), ["a%_\x00"])
    sql, params = calls.pop()
    assert sql.count("ILIKE %s ESCAPE '\\'") == 4
    assert params.count(r"%a\%\_%") == 4
    assert params[0] == code_pattern("A%_")
    assert "~* %s" in sql

    repo.search_dense(SearchFilters(), [1.0])
    assert "vector_norm(te.embedding) > 0" in calls.pop()[0]

    repo.get_embeddings(["a", "a", "b"], 2)
    sql, params = calls.pop()
    assert "vector_dims(embedding) = %s" in sql and "vector_norm(embedding) > 0" in sql
    assert params[-1] == 2

    repo.log_usage_event(
        UsageEventCreate(
            event_type="click",
            query_text="a\x00b",
            filters={"k\x00": ["v\x00"]},
            result_ids=["1\x00"],
        )
    )
    _, params = calls.pop()
    assert params[4] == "ab"
    assert params[5].obj == {"k": ["v"]}
    assert params[6].obj == ["1"]
