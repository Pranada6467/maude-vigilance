"""Static SQL/schema contract tests and optional live ParadeDB integration tests.

Part A (ALWAYS-ON offline static contract tests):
- Validates `db/migrations/001_schema.sql` using `sqlglot` (`dialect="postgres"`), verifying
  every table, column, primary key, ParadeDB BM25 index, pgvector HNSW index, and `asof` SQL
  function (including G0 non-exposure of `quarantined_*` columns).
- Inspects every SQL string in `src/revamp/db/postgres.py` against the authoritative schema
  (`INSERT` columns, `ON CONFLICT` targets, `FROM`/`JOIN` tables, ParadeDB `|||` + `pdb.score`,
  pgvector `::vector` formatting, and G0 quarantine non-exposure on read/search queries).
- Enforces exact `Repository` protocol and method-signature parity between
  `PostgresRepository` and `SQLiteRepository`.

Part B (Live ParadeDB integration tests, guarded by `TEST_POSTGRES_URL`):
- Runs full schema init, upserts, bitemporal snapshots, temporal watermark cutoffs,
  ParadeDB BM25 (`|||`, `pdb.score`), exact-code, pgvector dense cosine, hybrid retrieval,
  entity resolution, timelines, recalls, H9 attribution, eval persistence, and usage telemetry
  against a live `paradedb/paradedb:v0.28.3-pg18` instance.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import os
import re
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import sqlglot
from sqlglot import exp

from revamp.db.postgres import (
    PostgresRepository,
    _escape_like,
    _format_pgvector,
    _norm_alias,
    _sanitize_paradedb_query,
)
from revamp.db.protocol import Repository
from revamp.db.sqlite_store import SQLiteRepository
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
_POSTGRES_PY_PATH = _REPO_ROOT / "src" / "revamp" / "db" / "postgres.py"

_TEST_POSTGRES_URL = os.environ.get("TEST_POSTGRES_URL", "").strip()


def _split_schema_sections(ddl: str) -> tuple[list[str], list[str], list[str]]:
    """Split `001_schema.sql` into sqlglot-parseable statements, BM25 indexes, and functions."""
    # Strip `--` line comments
    cleaned_lines = [line for line in ddl.splitlines() if not line.lstrip().startswith("--")]
    cleaned = "\n".join(cleaned_lines)

    # Extract `CREATE OR REPLACE FUNCTION ... AS $$ ... $$;` blocks first
    func_re = re.compile(
        r"CREATE\s+OR\s+REPLACE\s+FUNCTION\s+.*?AS\s+\$\$.*?\$\$\s*;",
        re.IGNORECASE | re.DOTALL,
    )
    functions = [m.group(0).strip() for m in func_re.finditer(cleaned)]
    remainder = func_re.sub("", cleaned)

    standard_stmts: list[str] = []
    bm25_stmts: list[str] = []
    for raw in remainder.split(";"):
        stmt = raw.strip()
        if not stmt:
            continue
        if re.search(r"\bUSING\s+bm25\b", stmt, re.IGNORECASE):
            bm25_stmts.append(stmt)
        else:
            standard_stmts.append(stmt)
    return standard_stmts, bm25_stmts, functions


def _parse_schema_catalog(ddl: str) -> tuple[dict[str, set[str]], dict[str, set[tuple[str, ...]]]]:
    """Return `(table -> columns, table -> set of PK/unique column tuples)` via `sqlglot`."""
    standard_stmts, _, _ = _split_schema_sections(ddl)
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


def _extract_method_sql_strings(py_path: Path) -> list[tuple[str, str]]:
    """Extract `(method_name, sql_text)` pairs from string/f-string constants in `postgres.py`."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    results: list[tuple[str, str]] = []

    def _flatten_str(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            parts: list[str] = []
            for val in node.values:
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    parts.append(val.value)
                else:
                    parts.append(" __EXPR__ ")
            return "".join(parts)
        return None

    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef) or cls.name != "PostgresRepository":
            continue
        for fn in cls.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            for sub in ast.walk(fn):
                txt = _flatten_str(sub)
                if not txt:
                    continue
                upper = txt.upper()
                if any(
                    kw in upper
                    for kw in ("SELECT ", "INSERT INTO ", "UPDATE ", "DELETE FROM ", "ON CONFLICT ")
                ):
                    results.append((fn.name, txt))
    return results


# ---------------------------------------------------------------------------
# Part A: ALWAYS-ON offline static contract tests
# ---------------------------------------------------------------------------


def test_001_schema_sql_parses_cleanly_with_sqlglot_and_defines_required_objects() -> None:
    ddl = _SCHEMA_PATH.read_text(encoding="utf-8")
    standard_stmts, bm25_stmts, functions = _split_schema_sections(ddl)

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

    # Tables & columns catalog
    tables, unique_keys = _parse_schema_catalog(ddl)
    expected_tables = {
        "ingest_runs",
        "fda_510k_clearances",
        "oem_aliases",
        "device_entities",
        "recall_events",
        "maude_raw_snapshots",
        "maude_events",
        "maude_texts",
        "maude_product_problems",
        "mdr_text_key_watermarks",
        "box_h9_links",
        "text_embeddings",
        "usage_events",
        "eval_runs",
    }
    assert expected_tables.issubset(tables.keys())
    for tbl in expected_tables:
        assert unique_keys[tbl], f"Table {tbl} missing primary key"

    # Required helper functions exist and `asof_maude_events` never exposes quarantined columns
    fn_blob = "\n".join(functions)
    assert "mdr_text_key_watermark" in fn_blob
    assert "asof_maude_events" in fn_blob
    asof_fn = next(f for f in functions if "asof_maude_events" in f)
    assert "quarantined_" not in asof_fn.lower()
    assert "e.leakage_flagged = FALSE" in asof_fn
    assert "e.date_received < cutoff_date" in asof_fn


def test_postgres_py_queries_match_001_schema_tables_columns_conflicts_and_g0() -> None:
    ddl = _SCHEMA_PATH.read_text(encoding="utf-8")
    tables, unique_keys = _parse_schema_catalog(ddl)
    allowed_relations = set(tables.keys()) | {"asof_maude_events", "pg_catalog"}

    sql_entries = _extract_method_sql_strings(_POSTGRES_PY_PATH)
    assert len(sql_entries) >= 20

    insert_re = re.compile(
        r"INSERT\s+INTO\s+([a-z_][a-z0-9_]*)\s*\(([^)]+)\)",
        re.IGNORECASE | re.DOTALL,
    )
    conflict_re = re.compile(
        r"INSERT\s+INTO\s+([a-z_][a-z0-9_]*).*?ON\s+CONFLICT\s*\(([^)]+)\)",
        re.IGNORECASE | re.DOTALL,
    )
    from_join_re = re.compile(
        r"\b(?:FROM|JOIN)\s+([a-z_][a-z0-9_]*)\b",
        re.IGNORECASE,
    )

    for method_name, sql in sql_entries:
        # 1. Verify every INSERT target table & column exists in 001_schema.sql
        for m in insert_re.finditer(sql):
            tbl = m.group(1).lower()
            assert tbl in tables, f"{method_name}: unknown INSERT table {tbl!r}"
            cols = [c.strip().lower() for c in m.group(2).split(",") if c.strip()]
            for col in cols:
                assert col in tables[tbl], (
                    f"{method_name}: column {col!r} not in schema table {tbl!r}"
                )

        # 2. Verify every ON CONFLICT target matches a real PK/UNIQUE constraint
        for m in conflict_re.finditer(sql):
            tbl = m.group(1).lower()
            target = tuple(c.strip().lower() for c in m.group(2).split(",") if c.strip())
            assert target in unique_keys[tbl], (
                f"{method_name}: ON CONFLICT {target} does not match PK/UNIQUE on {tbl!r} "
                f"({unique_keys[tbl]})"
            )

        # 3. Verify every FROM / JOIN references a real table or SQL function
        for m in from_join_re.finditer(sql):
            rel = m.group(1).lower()
            if rel == "__expr__":
                continue
            assert rel in allowed_relations, f"{method_name}: unknown relation {rel!r}"

        # 4. G0 quarantine static invariant: no read/search method may ever reference quarantined_*
        if method_name != "upsert_maude_batch":
            assert "quarantined_" not in sql.lower(), (
                f"{method_name}: leaked quarantined_* column reference in SQL!"
            )

    # 5. Verify ParadeDB v0.28 BM25 syntax (`|||` + `pdb.score`) and pgvector `::vector` casts
    pg_src = _POSTGRES_PY_PATH.read_text(encoding="utf-8")
    assert "pdb.score(e.mdr_report_key)" in pg_src
    assert "||| %s::pdb.boost(" in pg_src
    assert "paradedb.score(" not in pg_src
    assert "%s::vector" in pg_src
    assert "te.embedding <=> %s::vector" in pg_src


def test_postgres_helper_functions_vector_format_and_bm25_pruning() -> None:
    assert _format_pgvector([0.5, -1.25, 0.0]) == "[0.5,-1.25,0]"
    assert _escape_like("100%_a\\b\x00") == "100\\%\\_a\\\\b"
    assert _norm_alias("'; -- ") == ""
    assert _norm_alias("%%%") == ""
    assert _norm_alias("\x00\x00") == ""

    q = _sanitize_paradedb_query(
        "Device may cause potential patient harm due to bezel post crack error 240.4150 "
        "on PRT-00490-001 rate/therapy."
    )
    tokens = q.split()
    assert "240.4150" in tokens
    assert "PRT-00490-001" in tokens
    assert "bezel" in tokens
    assert "rate" in tokens and "therapy" in tokens
    for stop in ("device", "may", "potential", "patient", "OR"):
        assert stop not in tokens


def test_postgres_and_sqlite_repository_protocol_and_signature_parity() -> None:
    proto_methods = [
        name
        for name, member in inspect.getmembers(Repository, predicate=inspect.isfunction)
        if not name.startswith("_")
    ]
    assert len(proto_methods) >= 20

    for name in proto_methods:
        assert hasattr(PostgresRepository, name), f"PostgresRepository missing {name}"
        assert hasattr(SQLiteRepository, name), f"SQLiteRepository missing {name}"

        pg_sig = inspect.signature(getattr(PostgresRepository, name))
        sq_sig = inspect.signature(getattr(SQLiteRepository, name))
        pg_params = list(pg_sig.parameters.keys())
        sq_params = list(sq_sig.parameters.keys())
        assert pg_params == sq_params, (
            f"Signature mismatch on {name}: postgres={pg_params} vs sqlite={sq_params}"
        )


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
        assert len(repo.get_timeline(entity_k_numbers=["K182041"], as_of_date=cutoff)) == 1
        assert len(repo.get_linked_recalls(entity_k_numbers=["K182041"])) == 1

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


def test_postgres_search_and_telemetry_parameters():
    from unittest.mock import MagicMock

    repo = MagicMock(spec=PostgresRepository)
    repo._pool = MagicMock()
    conn = repo._pool.connection.return_value.__enter__.return_value
    repo._build_filter_where.return_value = ("TRUE", [])
    PostgresRepository.search_exact_code(repo, SearchFilters(), ["a%_\x00"])
    sql, params = conn.execute.call_args.args
    assert sql.count("ILIKE %s ESCAPE '\\'") == 4
    assert params.count(r"%A\%\_%") == 4
    assert params[0] == ["A%_"]
    PostgresRepository.search_dense(repo, SearchFilters(), [1.0])
    assert "vector_norm(te.embedding) > 0" in conn.execute.call_args.args[0]
    PostgresRepository.log_usage_event(
        repo,
        UsageEventCreate(
            event_type="click",
            query_text="a\x00b",
            filters={"k\x00": ["v\x00"]},
            result_ids=["1\x00"],
        ),
    )
    params = conn.execute.call_args.args[1]
    assert params[3] == "ab"
    assert params[4].obj == {"k": ["v"]}
    assert params[5].obj == ["1"]
