"""ParadeDB (PostgreSQL 18 + pg_search + pgvector + pg_trgm) `Repository` implementation."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from revamp.db.entity import preferred_oem
from revamp.db.lexical import LEXICAL_FIELD_WEIGHTS
from revamp.db.protocol import FINGERPRINT_EXCLUDED_TABLES
from revamp.models import (
    DeviceEntityRecord,
    EvalReport,
    Fda510kRecord,
    LinkedRecallSummary,
    MaudeEventRecord,
    MaudeIngestBundle,
    OemAliasRecord,
    RecallEventRecord,
    ResolvedEntityProfile,
    SearchFilters,
    TimelineBucket,
    UsageEventCreate,
    WatermarkRecord,
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_BM25_SAFE_RE = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*")
# One boosted `|||` match per searchable field; each takes the query text as its parameter.
_BM25_MATCH_SQL = " OR ".join(
    f"e.{column} ||| %s::pdb.boost({weight})" for column, weight in LEXICAL_FIELD_WEIGHTS
)
_DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[3] / "db" / "migrations" / "001_schema.sql"

_BM25_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for",
        "from", "had", "has", "have", "in", "into", "is", "it", "its", "of", "on",
        "or", "that", "the", "their", "them", "there", "these", "this", "those",
        "to", "was", "were", "which", "while", "with", "within", "would",
        # FDA/MAUDE regulatory boilerplate
        "affected", "cause", "causing", "could", "customer", "customers", "device",
        "devices", "during", "event", "events", "fda", "following", "issue", "issues",
        "manufacturer", "may", "medical", "patient", "patients", "potential",
        "potentially", "problem", "problems", "product", "products", "recall",
        "recalled", "report", "reported", "result", "resulting", "results",
        "system", "systems", "unit", "units", "use", "used", "user", "users", "using",
    }
)


def _norm_alias(text: str) -> str:
    return _NON_ALNUM_RE.sub(" ", text.replace("\x00", "").lower()).strip()


def _escape_like(text: str) -> str:
    """Escape SQL LIKE wildcards (`\\`, `%`, `_`) and strip NUL bytes."""
    return text.replace("\x00", "").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _strip_nuls(value: Any) -> Any:
    """Postgres rejects NULs in both text and nested JSONB strings."""
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [_strip_nuls(item) for item in value]
    if isinstance(value, dict):
        return {_strip_nuls(k): _strip_nuls(v) for k, v in value.items()}
    return value


def _dedupe_clean_list(values: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        item = raw.strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _format_pgvector(vec: Sequence[float]) -> str:
    """Format a float vector as a canonical pgvector text literal (`[v1,v2,...]`)."""
    return "[" + ",".join(f"{float(x):.8g}" for x in vec) + "]"


def _sanitize_paradedb_query(query_text: str, max_terms: int = 24) -> str:
    """Build a pruned space-separated token string for ParadeDB `|||` BM25 disjunction."""
    raw_tokens = _BM25_SAFE_RE.findall(query_text.replace("/", " "))
    if not raw_tokens:
        return ""
    filtered: list[str] = []
    seen_lower: set[str] = set()
    for tok in raw_tokens:
        low = tok.lower()
        if low in seen_lower:
            continue
        if len(low) <= 1 and not low.isdigit():
            continue
        if low in _BM25_STOPWORDS:
            continue
        seen_lower.add(low)
        filtered.append(tok)
    if not filtered:
        # Fallback to deduplicated raw tokens when query consists solely of stopwords
        for tok in raw_tokens:
            low = tok.lower()
            if low not in seen_lower:
                seen_lower.add(low)
                filtered.append(tok)
    return " ".join(filtered[:max_terms])


class PostgresRepository:
    """Production ParadeDB (`pg_search` + `pgvector` + `pg_trgm`) repository."""

    def __init__(
        self,
        dsn: str,
        schema_path: Path | None = None,
        min_pool_size: int = 1,
        max_pool_size: int = 10,
    ) -> None:
        self._dsn = dsn
        self._schema_path = schema_path or _DEFAULT_SCHEMA_PATH
        self._pool = ConnectionPool(
            conninfo=dsn,
            min_size=min_pool_size,
            max_size=max_pool_size,
            configure=self._configure_conn,
            open=True,
        )

    @staticmethod
    def _configure_conn(conn: psycopg.Connection[Any]) -> None:
        conn.row_factory = dict_row
        try:
            register_vector(conn)
        except psycopg.Error:
            # Extension may not exist yet before `init_schema()` runs.
            conn.rollback()

    def backend_name(self) -> str:
        return "postgres"

    def init_schema(self) -> None:
        ddl = self._schema_path.read_text(encoding="utf-8")
        with self._pool.connection() as conn:
            conn.execute(ddl)
            conn.commit()
            register_vector(conn)

    def close(self) -> None:
        self._pool.close()

    def record_ingest_run(
        self,
        run_id: str,
        source: str,
        status: str,
        records_read: int = 0,
        records_written: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        finished = datetime.now(UTC) if status in ("completed", "failed") else None
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO ingest_runs (
                    run_id, source, finished_at, status,
                    records_read, records_written, metadata
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (run_id) DO UPDATE SET
                    finished_at = COALESCE(EXCLUDED.finished_at, ingest_runs.finished_at),
                    status = EXCLUDED.status,
                    records_read = EXCLUDED.records_read,
                    records_written = EXCLUDED.records_written,
                    metadata = EXCLUDED.metadata
                """,
                (
                    run_id,
                    source,
                    finished,
                    status,
                    records_read,
                    records_written,
                    Jsonb(metadata or {}),
                ),
            )
            conn.commit()

    # --- Bulk upserts ---

    def upsert_510k_records(self, records: Sequence[Fda510kRecord]) -> int:
        if not records:
            return 0
        rows = [
            (
                r.k_number.strip().upper(),
                r.applicant,
                r.canonical_oem,
                r.device_name,
                r.product_code.strip().upper(),
                r.decision_date,
                r.decision_code,
                r.clearance_type,
                r.statement_or_summary,
                r.advisory_committee,
                r.source_file,
            )
            for r in records
        ]
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO fda_510k_clearances (
                    k_number, applicant, canonical_oem, device_name, product_code,
                    decision_date, decision_code, clearance_type, statement_or_summary,
                    advisory_committee, source_file
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (k_number) DO UPDATE SET
                    applicant = EXCLUDED.applicant,
                    canonical_oem = EXCLUDED.canonical_oem,
                    device_name = EXCLUDED.device_name,
                    product_code = EXCLUDED.product_code,
                    decision_date = EXCLUDED.decision_date,
                    decision_code = EXCLUDED.decision_code,
                    clearance_type = EXCLUDED.clearance_type,
                    statement_or_summary = EXCLUDED.statement_or_summary,
                    advisory_committee = EXCLUDED.advisory_committee,
                    source_file = EXCLUDED.source_file,
                    ingested_at = NOW()
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def upsert_device_entities(self, records: Sequence[DeviceEntityRecord]) -> int:
        if not records:
            return 0
        rows = [
            (
                r.entity_id,
                r.k_number.strip().upper() if r.k_number else None,
                r.product_code.strip().upper(),
                r.canonical_oem,
                r.device_name,
                Jsonb(r.brand_names),
                Jsonb(r.model_numbers),
                Jsonb(r.catalog_numbers),
                Jsonb(r.oem_aliases),
                Jsonb(r.provenance),
                r.mdr_count,
            )
            for r in records
        ]
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO device_entities (
                    entity_id, k_number, product_code, canonical_oem, device_name,
                    brand_names, model_numbers, catalog_numbers, oem_aliases,
                    provenance, mdr_count
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (entity_id) DO UPDATE SET
                    k_number = EXCLUDED.k_number,
                    product_code = EXCLUDED.product_code,
                    canonical_oem = EXCLUDED.canonical_oem,
                    device_name = EXCLUDED.device_name,
                    brand_names = EXCLUDED.brand_names,
                    model_numbers = EXCLUDED.model_numbers,
                    catalog_numbers = EXCLUDED.catalog_numbers,
                    oem_aliases = EXCLUDED.oem_aliases,
                    provenance = EXCLUDED.provenance,
                    mdr_count = EXCLUDED.mdr_count,
                    updated_at = NOW()
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def upsert_oem_aliases(self, records: Sequence[OemAliasRecord]) -> int:
        if not records:
            return 0
        rows = [
            (r.alias_norm.strip().lower(), r.raw_name, r.canonical_oem, r.source, r.confidence)
            for r in records
        ]
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO oem_aliases (alias_norm, raw_name, canonical_oem, source, confidence)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (alias_norm) DO UPDATE SET
                    raw_name = EXCLUDED.raw_name,
                    canonical_oem = EXCLUDED.canonical_oem,
                    source = EXCLUDED.source,
                    confidence = EXCLUDED.confidence,
                    updated_at = NOW()
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def upsert_recall_events(self, records: Sequence[RecallEventRecord]) -> int:
        if not records:
            return 0
        rows = [
            (
                r.recall_number.strip().upper(),
                r.res_event_number.strip(),
                r.classification,
                r.product_code.strip().upper(),
                Jsonb([k.strip().upper() for k in r.k_numbers if k.strip()]),
                r.firm_fei_number.strip(),
                r.recalling_firm,
                r.canonical_oem,
                r.reason_for_recall,
                r.root_cause_description,
                r.event_date_initiated,
                r.recall_initiation_date,
                r.report_date,
                r.status,
                r.product_description,
                r.code_info,
            )
            for r in records
        ]
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO recall_events (
                    recall_number, res_event_number, classification, product_code,
                    k_numbers, firm_fei_number, recalling_firm, canonical_oem,
                    reason_for_recall, root_cause_description, event_date_initiated,
                    recall_initiation_date, report_date, status, product_description, code_info
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (recall_number) DO UPDATE SET
                    res_event_number = EXCLUDED.res_event_number,
                    classification = EXCLUDED.classification,
                    product_code = EXCLUDED.product_code,
                    k_numbers = EXCLUDED.k_numbers,
                    firm_fei_number = EXCLUDED.firm_fei_number,
                    recalling_firm = EXCLUDED.recalling_firm,
                    canonical_oem = EXCLUDED.canonical_oem,
                    reason_for_recall = EXCLUDED.reason_for_recall,
                    root_cause_description = EXCLUDED.root_cause_description,
                    event_date_initiated = EXCLUDED.event_date_initiated,
                    recall_initiation_date = EXCLUDED.recall_initiation_date,
                    report_date = EXCLUDED.report_date,
                    status = EXCLUDED.status,
                    product_description = EXCLUDED.product_description,
                    code_info = EXCLUDED.code_info,
                    ingested_at = NOW()
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def upsert_maude_batch(self, items: Sequence[MaudeIngestBundle]) -> int:
        if not items:
            return 0
        snapshot_rows: list[tuple[Any, ...]] = []
        event_rows: list[tuple[Any, ...]] = []
        text_rows: list[tuple[Any, ...]] = []
        problem_rows: list[tuple[str, str]] = []
        h9_rows: list[tuple[Any, ...]] = []

        for item in items:
            ev = item.event
            key = ev.mdr_report_key.strip()
            codes = _dedupe_clean_list([c.upper() for c in ev.extracted_codes])
            codes_text = " ".join(codes)
            problems = _dedupe_clean_list(ev.product_problems)
            q = ev.quarantined

            snapshot_rows.append((key, ev.content_sha256, ev.date_received, Jsonb(item.raw_json)))
            event_rows.append(
                (
                    key,
                    ev.report_number,
                    ev.date_received,
                    ev.date_of_event,
                    ev.event_type,
                    ev.product_code.strip().upper(),
                    ev.pma_pmn_number.strip().upper(),
                    ev.raw_manufacturer,
                    ev.canonical_oem,
                    ev.brand_name,
                    ev.generic_name,
                    ev.model_number,
                    ev.catalog_number,
                    ev.lot_number,
                    ev.earliest_text_key,
                    ev.earliest_description,
                    ev.earliest_description_sha256,
                    Jsonb(codes),
                    codes_text,
                    ev.leakage_flagged,
                    q.removal_correction_number if q else None,
                    Jsonb(q.remedial_action) if q else None,
                    q.date_changed if q else None,
                    ev.content_sha256,
                )
            )
            for t in item.texts:
                text_rows.append(
                    (
                        key,
                        t.mdr_text_key,
                        t.text_type_code,
                        t.text_content,
                        t.text_sha256,
                        t.date_report,
                    )
                )
            for prob in problems:
                problem_rows.append((key, prob))
            for h9 in item.box_h9_links:
                h9_rows.append(
                    (
                        key,
                        h9.raw_value,
                        h9.link_type,
                        h9.normalized_id.strip().upper(),
                        h9.fei_number.strip(),
                        h9.cr_date,
                    )
                )

        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO maude_raw_snapshots (
                    mdr_report_key, content_sha256, valid_time, raw_json
                )
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (mdr_report_key, content_sha256) DO NOTHING
                """,
                snapshot_rows,
            )
            cur.executemany(
                """
                INSERT INTO maude_events (
                    mdr_report_key, report_number, date_received, date_of_event, event_type,
                    product_code, pma_pmn_number, raw_manufacturer, canonical_oem, brand_name,
                    generic_name, model_number, catalog_number, lot_number,
                    earliest_text_key, earliest_description, earliest_description_sha256,
                    extracted_codes, extracted_codes_text, leakage_flagged,
                    quarantined_removal_correction_number, quarantined_remedial_action,
                    quarantined_date_changed, content_sha256
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                ON CONFLICT (mdr_report_key) DO UPDATE SET
                    report_number = EXCLUDED.report_number,
                    date_received = EXCLUDED.date_received,
                    date_of_event = EXCLUDED.date_of_event,
                    event_type = EXCLUDED.event_type,
                    product_code = EXCLUDED.product_code,
                    pma_pmn_number = EXCLUDED.pma_pmn_number,
                    raw_manufacturer = EXCLUDED.raw_manufacturer,
                    canonical_oem = EXCLUDED.canonical_oem,
                    brand_name = EXCLUDED.brand_name,
                    generic_name = EXCLUDED.generic_name,
                    model_number = EXCLUDED.model_number,
                    catalog_number = EXCLUDED.catalog_number,
                    lot_number = EXCLUDED.lot_number,
                    earliest_text_key = EXCLUDED.earliest_text_key,
                    earliest_description = EXCLUDED.earliest_description,
                    earliest_description_sha256 = EXCLUDED.earliest_description_sha256,
                    extracted_codes = EXCLUDED.extracted_codes,
                    extracted_codes_text = EXCLUDED.extracted_codes_text,
                    leakage_flagged = EXCLUDED.leakage_flagged,
                    quarantined_removal_correction_number = (
                        EXCLUDED.quarantined_removal_correction_number
                    ),
                    quarantined_remedial_action = EXCLUDED.quarantined_remedial_action,
                    quarantined_date_changed = EXCLUDED.quarantined_date_changed,
                    content_sha256 = EXCLUDED.content_sha256,
                    ingested_at = NOW()
                """,
                event_rows,
            )
            if text_rows:
                cur.executemany(
                    """
                    INSERT INTO maude_texts (
                        mdr_report_key, mdr_text_key, text_type_code,
                        text_content, text_sha256, date_report
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (mdr_report_key, mdr_text_key) DO UPDATE SET
                        text_type_code = EXCLUDED.text_type_code,
                        text_content = EXCLUDED.text_content,
                        text_sha256 = EXCLUDED.text_sha256,
                        date_report = EXCLUDED.date_report
                    """,
                    text_rows,
                )
            if problem_rows:
                cur.executemany(
                    """
                    INSERT INTO maude_product_problems (mdr_report_key, problem)
                    VALUES (%s, %s)
                    ON CONFLICT (mdr_report_key, problem) DO NOTHING
                    """,
                    problem_rows,
                )
            if h9_rows:
                cur.executemany(
                    """
                    INSERT INTO box_h9_links (
                        mdr_report_key, raw_value, link_type, normalized_id, fei_number, cr_date
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (mdr_report_key, link_type, normalized_id) DO NOTHING
                    """,
                    h9_rows,
                )
            conn.commit()
        return len(items)

    def upsert_watermarks(self, records: Sequence[WatermarkRecord]) -> int:
        if not records:
            return 0
        rows = [
            (
                r.date_received,
                r.min_mdr_text_key,
                r.median_min_key,
                r.max_mdr_text_key,
                r.sample_count,
            )
            for r in records
        ]
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO mdr_text_key_watermarks (
                    date_received, min_mdr_text_key, median_min_key,
                    max_mdr_text_key, sample_count
                )
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (date_received) DO UPDATE SET
                    min_mdr_text_key = EXCLUDED.min_mdr_text_key,
                    median_min_key = EXCLUDED.median_min_key,
                    max_mdr_text_key = EXCLUDED.max_mdr_text_key,
                    sample_count = EXCLUDED.sample_count
                """,
                rows,
            )
            conn.commit()
        return len(rows)

    def upsert_embeddings(
        self,
        rows: Mapping[str, Sequence[float]],
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> int:
        if not rows:
            return 0
        payload = [(sha, model_name, _format_pgvector(vec)) for sha, vec in rows.items()]
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO text_embeddings (text_sha256, model_name, embedding)
                VALUES (%s, %s, %s::vector)
                ON CONFLICT (text_sha256) DO UPDATE SET
                    model_name = EXCLUDED.model_name,
                    embedding = EXCLUDED.embedding,
                    created_at = NOW()
                """,
                payload,
            )
            conn.commit()
        return len(payload)

    # --- Internal filter & hydration helpers ---

    def _build_filter_where(
        self,
        filters: SearchFilters,
        conn: psycopg.Connection[Any],
        alias: str = "e",
        enforce_asof: bool = True,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []

        if enforce_asof:
            clauses.append(f"{alias}.leakage_flagged = FALSE")
            if filters.as_of_date is not None:
                clauses.append(f"{alias}.date_received < %s")
                params.append(filters.as_of_date)
                wm_row = conn.execute(
                    "SELECT mdr_text_key_watermark(%s) AS wm",
                    (filters.as_of_date,),
                ).fetchone()
                wm = wm_row["wm"] if wm_row else None
                if wm is not None:
                    clauses.append(
                        f"({alias}.earliest_text_key IS NOT NULL "
                        f"AND {alias}.earliest_text_key <= %s)"
                    )
                    params.append(wm)

        if filters.k_number:
            clean_k = filters.k_number.replace("\x00", "").strip().upper()
            if clean_k:
                clauses.append(f"UPPER({alias}.pma_pmn_number) = %s")
                params.append(clean_k)

        if filters.product_code:
            clauses.append(f"{alias}.product_code = %s")
            params.append(filters.product_code.strip().upper())

        if filters.brand_or_oem:
            clean_brand = filters.brand_or_oem.replace("\x00", "").strip().lower()
            if not _norm_alias(clean_brand):
                clauses.append("FALSE")
            else:
                pat = f"%{_escape_like(clean_brand)}%"
                clauses.append(
                    f"(LOWER({alias}.canonical_oem) LIKE %s ESCAPE '\\' "
                    f"OR LOWER({alias}.brand_name) LIKE %s ESCAPE '\\' "
                    f"OR LOWER({alias}.raw_manufacturer) LIKE %s ESCAPE '\\' "
                    f"OR LOWER({alias}.model_number) LIKE %s ESCAPE '\\' "
                    f"OR LOWER({alias}.catalog_number) LIKE %s ESCAPE '\\')"
                )
                params.extend([pat, pat, pat, pat, pat])

        if filters.event_types:
            clean_types = [t.replace("\x00", "").strip() for t in filters.event_types if t.strip()]
            if clean_types:
                clauses.append(f"{alias}.event_type = ANY(%s)")
                params.append(clean_types)

        for term in filters.exclude_terms:
            clean = term.replace("\x00", "").strip().lower()
            if clean:
                clauses.append(f"POSITION(%s IN LOWER({alias}.earliest_description)) = 0")
                params.append(clean)

        return (" AND ".join(clauses) if clauses else "TRUE"), params

    def _fetch_problems_map(
        self,
        conn: psycopg.Connection[Any],
        keys: Sequence[str],
    ) -> dict[str, list[str]]:
        if not keys:
            return {}
        out: dict[str, list[str]] = defaultdict(list)
        rows = conn.execute(
            """
            SELECT mdr_report_key, problem
            FROM maude_product_problems
            WHERE mdr_report_key = ANY(%s)
            ORDER BY problem ASC
            """,
            (list(keys),),
        ).fetchall()
        for r in rows:
            out[r["mdr_report_key"]].append(r["problem"])
        return out

    @staticmethod
    def _row_to_maude_event(row: dict[str, Any], problems: list[str]) -> MaudeEventRecord:
        raw_codes = row.get("extracted_codes")
        codes = raw_codes if isinstance(raw_codes, list) else json.loads(raw_codes or "[]")
        return MaudeEventRecord(
            mdr_report_key=row["mdr_report_key"],
            report_number=row["report_number"],
            date_received=row["date_received"],
            date_of_event=row["date_of_event"],
            event_type=row["event_type"],
            product_code=row["product_code"],
            pma_pmn_number=row["pma_pmn_number"],
            raw_manufacturer=row["raw_manufacturer"],
            canonical_oem=row["canonical_oem"],
            brand_name=row["brand_name"],
            generic_name=row["generic_name"],
            model_number=row["model_number"],
            catalog_number=row["catalog_number"],
            lot_number=row["lot_number"],
            earliest_text_key=row["earliest_text_key"],
            earliest_description=row["earliest_description"],
            earliest_description_sha256=row["earliest_description_sha256"],
            extracted_codes=codes,
            product_problems=problems,
            leakage_flagged=False,
            content_sha256=row["content_sha256"],
            quarantined=None,
        )

    # --- Domain & analytical queries ---

    def get_watermark_for_date(self, cutoff: date) -> int | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT mdr_text_key_watermark(%s) AS wm",
                (cutoff,),
            ).fetchone()
            return int(row["wm"]) if row and row["wm"] is not None else None

    def resolve_entity(
        self,
        k_number: str | None = None,
        product_code: str | None = None,
        brand_or_oem: str | None = None,
        as_of_date: date | None = None,
    ) -> ResolvedEntityProfile | None:
        k_number = k_number.replace("\x00", "").strip() if k_number else None
        product_code = product_code.replace("\x00", "").strip() if product_code else None
        brand_or_oem = brand_or_oem.replace("\x00", "").strip() if brand_or_oem else None

        query_parts = [p for p in (k_number, product_code, brand_or_oem) if p]
        if not query_parts:
            return None
        if brand_or_oem and not k_number and not product_code and not _norm_alias(brand_or_oem):
            return None
        query_input = " | ".join(query_parts)

        with self._pool.connection() as conn:
            k_numbers: list[str] = []
            product_codes: list[str] = []
            canonical_oem = ""
            oem_aliases: list[str] = []
            brand_names: list[str] = []
            model_numbers: list[str] = []
            catalog_numbers: list[str] = []
            provenance: list[dict[str, str]] = []

            ev_filters = SearchFilters(
                k_number=k_number.strip().upper() if k_number else None,
                product_code=product_code.strip().upper() if product_code else None,  # type: ignore[arg-type]
                as_of_date=as_of_date,
            )

            if k_number:
                k_clean = k_number.strip().upper()
                k_numbers.append(k_clean)
                row_510k = conn.execute(
                    "SELECT * FROM fda_510k_clearances WHERE k_number = %s",
                    (k_clean,),
                ).fetchone()
                if row_510k:
                    canonical_oem = row_510k["canonical_oem"]
                    product_codes.append(row_510k["product_code"])
                    if row_510k["applicant"]:
                        oem_aliases.append(row_510k["applicant"])
                    if row_510k["device_name"]:
                        brand_names.append(row_510k["device_name"])
                    provenance.append(
                        {
                            "source": "fda_510k_clearances",
                            "ref": k_clean,
                            "detail": f"{row_510k['applicant']} ({row_510k['product_code']})",
                        }
                    )
                ent = conn.execute(
                    "SELECT * FROM device_entities WHERE k_number = %s LIMIT 1",
                    (k_clean,),
                ).fetchone()
                if ent:
                    canonical_oem = canonical_oem or ent["canonical_oem"]
                    product_codes.append(ent["product_code"])
                    brand_names.extend(ent["brand_names"] or [])
                    model_numbers.extend(ent["model_numbers"] or [])
                    catalog_numbers.extend(ent["catalog_numbers"] or [])
                    oem_aliases.extend(ent["oem_aliases"] or [])
                    provenance.extend(ent["provenance"] or [])

            elif brand_or_oem:
                norm_q = _norm_alias(brand_or_oem)
                if norm_q:
                    query = brand_or_oem.strip().lower()
                    prefix = _escape_like(query) + "%"
                    match_where, match_params = self._build_filter_where(
                        ev_filters, conn
                    )
                    matches = conn.execute(
                        rf"""
                        SELECT e.canonical_oem, e.brand_name, COUNT(*) AS cnt
                        FROM maude_events e
                        WHERE {match_where} AND (LOWER(e.canonical_oem) LIKE %s ESCAPE '\'
                            OR LOWER(e.brand_name) LIKE %s ESCAPE '\')
                        GROUP BY e.canonical_oem, e.brand_name
                        """,
                        [*match_params, prefix, prefix],
                    ).fetchall()
                    canonical_oem = preferred_oem(matches, query)
                if norm_q and not canonical_oem:
                    alias_row = conn.execute(
                        """
                        SELECT canonical_oem, raw_name FROM oem_aliases
                        WHERE alias_norm = %s OR alias_norm LIKE %s ESCAPE '\\'
                        ORDER BY confidence DESC LIMIT 1
                        """,
                        (norm_q, f"%{_escape_like(norm_q)}%"),
                    ).fetchone()
                    if alias_row:
                        canonical_oem = alias_row["canonical_oem"]
                        oem_aliases.append(alias_row["raw_name"])
                        provenance.append(
                            {
                                "source": "oem_aliases",
                                "ref": norm_q,
                                "detail": f"Resolved to {canonical_oem}",
                            }
                        )
                    else:
                        pat = f"%{_escape_like(brand_or_oem.lower())}%"
                        f510 = conn.execute(
                            """
                            SELECT k_number, canonical_oem, product_code, applicant
                            FROM fda_510k_clearances
                            WHERE LOWER(canonical_oem) LIKE %s ESCAPE '\\'
                               OR LOWER(applicant) LIKE %s ESCAPE '\\'
                               OR LOWER(device_name) LIKE %s ESCAPE '\\'
                            LIMIT 25
                            """,
                            (pat, pat, pat),
                        ).fetchall()
                        for r in f510:
                            canonical_oem = canonical_oem or r["canonical_oem"]
                            k_numbers.append(r["k_number"])
                            product_codes.append(r["product_code"])
                            oem_aliases.append(r["applicant"])

            if product_code:
                product_codes.append(product_code.strip().upper())

            if canonical_oem:
                for ar in conn.execute(
                    "SELECT raw_name FROM oem_aliases WHERE canonical_oem = %s LIMIT 50",
                    (canonical_oem,),
                ).fetchall():
                    oem_aliases.append(ar["raw_name"])

            if not canonical_oem and not k_number:
                ev_filters.brand_or_oem = brand_or_oem
            if as_of_date is not None:
                where_sql, params = self._build_filter_where(
                    ev_filters, conn, alias="e", enforce_asof=False
                )
                from_sql = "asof_maude_events(%s) e"
                all_params: list[Any] = [as_of_date, *params]
            else:
                where_sql, params = self._build_filter_where(
                    ev_filters, conn, alias="e", enforce_asof=True
                )
                from_sql = "maude_events e"
                all_params = params

            if canonical_oem and not k_number:
                where_sql += " AND LOWER(e.canonical_oem) = %s"
                all_params.append(canonical_oem.lower())
            cnt_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM {from_sql} WHERE {where_sql}",
                all_params,
            ).fetchone()
            total_mdrs = int(cnt_row["cnt"]) if cnt_row else 0

            sample_rows = conn.execute(
                f"""
                SELECT DISTINCT
                    e.pma_pmn_number, e.product_code, e.canonical_oem,
                    e.raw_manufacturer, e.brand_name, e.model_number, e.catalog_number
                FROM {from_sql}
                WHERE {where_sql}
                LIMIT 200
                """,
                all_params,
            ).fetchall()

            for r in sample_rows:
                if r["pma_pmn_number"]:
                    k_numbers.append(r["pma_pmn_number"])
                if r["product_code"]:
                    product_codes.append(r["product_code"])
                if (k_number or brand_or_oem) and not canonical_oem and r["canonical_oem"]:
                    canonical_oem = r["canonical_oem"]
                if r["raw_manufacturer"]:
                    oem_aliases.append(r["raw_manufacturer"])
                if r["brand_name"]:
                    brand_names.append(r["brand_name"])
                if r["model_number"]:
                    model_numbers.append(r["model_number"])
                if r["catalog_number"]:
                    catalog_numbers.append(r["catalog_number"])

            if total_mdrs == 0 and not provenance and not k_numbers and not canonical_oem:
                return None

            if total_mdrs > 0:
                provenance.append(
                    {
                        "source": "maude_events",
                        "ref": as_of_date.isoformat() if as_of_date else "latest",
                        "detail": f"{total_mdrs} clean MDR events matched",
                    }
                )

            return ResolvedEntityProfile(
                query_input=query_input,
                canonical_oem=canonical_oem,
                k_numbers=_dedupe_clean_list(k_numbers)[:50],
                product_codes=_dedupe_clean_list(product_codes),
                oem_aliases=_dedupe_clean_list(oem_aliases)[:30],
                brand_names=_dedupe_clean_list(brand_names)[:30],
                model_numbers=_dedupe_clean_list(model_numbers)[:30],
                catalog_numbers=_dedupe_clean_list(catalog_numbers)[:30],
                provenance=provenance[:20],
                total_mdrs_as_of=total_mdrs,
            )

    def list_top_entities(
        self,
        limit: int = 50,
        product_code: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._pool.connection() as conn:
            params: list[Any] = []
            where = ""
            if product_code:
                where = "WHERE product_code = %s"
                params.append(product_code.strip().upper())
            rows = conn.execute(
                f"""
                SELECT entity_id, k_number, product_code, canonical_oem, device_name,
                       brand_names, model_numbers, mdr_count
                FROM device_entities
                {where}
                ORDER BY mdr_count DESC, entity_id ASC
                LIMIT %s
                """,
                [*params, limit],
            ).fetchall()
            if rows:
                return [
                    {
                        "entity_id": r["entity_id"],
                        "k_number": r["k_number"],
                        "product_code": r["product_code"],
                        "canonical_oem": r["canonical_oem"],
                        "device_name": r["device_name"],
                        "brand_names": r["brand_names"] or [],
                        "model_numbers": r["model_numbers"] or [],
                        "mdr_count": int(r["mdr_count"]),
                    }
                    for r in rows
                ]

            ev_where = "WHERE leakage_flagged = FALSE"
            ev_params: list[Any] = []
            if product_code:
                ev_where += " AND product_code = %s"
                ev_params.append(product_code.strip().upper())
            agg_rows = conn.execute(
                f"""
                SELECT
                    pma_pmn_number AS k_number,
                    product_code,
                    canonical_oem,
                    MIN(brand_name) AS sample_brand,
                    COUNT(*) AS mdr_count
                FROM maude_events
                {ev_where}
                GROUP BY pma_pmn_number, product_code, canonical_oem
                ORDER BY mdr_count DESC
                LIMIT %s
                """,
                [*ev_params, limit],
            ).fetchall()
            return [
                {
                    "entity_id": r["k_number"] or f"{r['product_code']}:{r['canonical_oem']}",
                    "k_number": r["k_number"] or None,
                    "product_code": r["product_code"],
                    "canonical_oem": r["canonical_oem"],
                    "device_name": r["sample_brand"] or "",
                    "brand_names": [r["sample_brand"]] if r["sample_brand"] else [],
                    "model_numbers": [],
                    "mdr_count": int(r["mdr_count"]),
                }
                for r in agg_rows
            ]

    def get_asof_events(
        self,
        filters: SearchFilters,
        limit: int | None = None,
    ) -> list[MaudeEventRecord]:
        row_limit = limit if limit is not None else filters.limit
        with self._pool.connection() as conn:
            if filters.as_of_date is not None:
                where_sql, params = self._build_filter_where(
                    filters, conn, alias="e", enforce_asof=False
                )
                sql = f"""
                    SELECT *
                    FROM asof_maude_events(%s) e
                    WHERE {where_sql}
                    ORDER BY e.date_received DESC, e.mdr_report_key DESC
                    LIMIT %s
                """
                rows = conn.execute(sql, [filters.as_of_date, *params, row_limit]).fetchall()
            else:
                where_sql, params = self._build_filter_where(
                    filters, conn, alias="e", enforce_asof=True
                )
                sql = f"""
                    SELECT
                        e.mdr_report_key, e.report_number, e.date_received, e.date_of_event,
                        e.event_type, e.product_code, e.pma_pmn_number, e.raw_manufacturer,
                        e.canonical_oem, e.brand_name, e.generic_name, e.model_number,
                        e.catalog_number, e.lot_number, e.earliest_text_key,
                        e.earliest_description, e.earliest_description_sha256,
                        e.extracted_codes, e.content_sha256
                    FROM maude_events e
                    WHERE {where_sql}
                    ORDER BY e.date_received DESC, e.mdr_report_key DESC
                    LIMIT %s
                """
                rows = conn.execute(sql, [*params, row_limit]).fetchall()
            keys = [r["mdr_report_key"] for r in rows]
            problems_map = self._fetch_problems_map(conn, keys)
            return [
                self._row_to_maude_event(r, problems_map.get(r["mdr_report_key"], []))
                for r in rows
            ]

    def count_asof_events(self, filters: SearchFilters) -> int:
        with self._pool.connection() as conn:
            if filters.as_of_date is not None:
                where_sql, params = self._build_filter_where(
                    filters, conn, alias="e", enforce_asof=False
                )
                row = conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM asof_maude_events(%s) e WHERE {where_sql}",
                    [filters.as_of_date, *params],
                ).fetchone()
            else:
                where_sql, params = self._build_filter_where(
                    filters, conn, alias="e", enforce_asof=True
                )
                row = conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM maude_events e WHERE {where_sql}",
                    params,
                ).fetchone()
            return int(row["cnt"]) if row else 0

    def get_usable_embedding_hashes(self, text_sha256s: Sequence[str], dim: int) -> set[str]:
        hashes = _dedupe_clean_list(text_sha256s)
        if not hashes:
            return set()
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT text_sha256
                FROM text_embeddings
                WHERE text_sha256 = ANY(%s)
                  AND vector_dims(embedding) = %s
                  AND vector_norm(embedding) > 0
                """,
                (hashes, dim),
            ).fetchall()
            return {r["text_sha256"] for r in rows}

    def get_missing_embedding_texts(self, limit: int = 1000) -> list[tuple[str, str]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT e.earliest_description_sha256 AS sha, MIN(e.earliest_description) AS descr
                FROM maude_events e
                LEFT JOIN text_embeddings te
                    ON te.text_sha256 = e.earliest_description_sha256
                WHERE e.leakage_flagged = FALSE
                  AND e.earliest_description_sha256 != ''
                  AND e.earliest_description != ''
                  AND te.text_sha256 IS NULL
                GROUP BY e.earliest_description_sha256
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
            return [(r["sha"], r["descr"]) for r in rows]

    def get_timeline(
        self,
        entity_k_numbers: Sequence[str] = (),
        product_code: str | None = None,
        canonical_oem: str | None = None,
        as_of_date: date | None = None,
    ) -> list[TimelineBucket]:
        with self._pool.connection() as conn:
            clauses: list[str] = []
            params: list[Any] = []
            if as_of_date is not None:
                from_sql = "asof_maude_events(%s) e"
                params.append(as_of_date)
            else:
                from_sql = "maude_events e"
                clauses.append("e.leakage_flagged = FALSE")

            k_clean = [k.strip().upper() for k in entity_k_numbers if k.strip()]
            if k_clean:
                clauses.append("UPPER(e.pma_pmn_number) = ANY(%s)")
                params.append(k_clean)
            if product_code:
                clauses.append("e.product_code = %s")
                params.append(product_code.strip().upper())
            if canonical_oem and not k_clean:
                clauses.append("LOWER(e.canonical_oem) = %s")
                params.append(canonical_oem.strip().lower())

            where_sql = " AND ".join(clauses) if clauses else "TRUE"
            rows = conn.execute(
                f"""
                SELECT TO_CHAR(e.date_received, 'YYYY-MM') AS period,
                       e.event_type,
                       COUNT(*) AS cnt
                FROM {from_sql}
                WHERE {where_sql}
                GROUP BY period, e.event_type
                ORDER BY period ASC
                """,
                params,
            ).fetchall()

            buckets: dict[str, dict[str, int]] = defaultdict(dict)
            totals: dict[str, int] = defaultdict(int)
            for r in rows:
                period = r["period"]
                ev_type = r["event_type"] or "Unknown"
                cnt = int(r["cnt"])
                buckets[period][ev_type] = buckets[period].get(ev_type, 0) + cnt
                totals[period] += cnt

            return [
                TimelineBucket(period=p, count=totals[p], event_types=buckets[p])
                for p in sorted(totals.keys())
            ]

    def get_linked_recalls(
        self,
        entity_k_numbers: Sequence[str] = (),
        product_code: str | None = None,
        canonical_oem: str | None = None,
        as_of_date: date | None = None,
    ) -> list[LinkedRecallSummary]:
        with self._pool.connection() as conn:
            clauses = ["TRUE"]
            params: list[Any] = []
            if product_code:
                clauses.append("product_code = %s")
                params.append(product_code.strip().upper())
            if as_of_date is not None:
                clauses.append(
                    "COALESCE(report_date, recall_initiation_date, event_date_initiated) <= %s"
                )
                params.append(as_of_date)

            rows = conn.execute(
                f"""
                SELECT *
                FROM recall_events
                WHERE {' AND '.join(clauses)}
                ORDER BY COALESCE(recall_initiation_date, event_date_initiated) DESC
                """,
                params,
            ).fetchall()

            target_ks = {k.strip().upper() for k in entity_k_numbers if k.strip()}
            target_oem = canonical_oem.strip().lower() if canonical_oem else ""

            results: list[LinkedRecallSummary] = []
            for r in rows:
                r_ks = [k.strip().upper() for k in (r["k_numbers"] or [])]
                if target_ks:
                    if not (target_ks & set(r_ks)) and not (
                        not r_ks and target_oem and r["canonical_oem"].strip().lower() == target_oem
                    ):
                        continue
                elif target_oem and r["canonical_oem"].strip().lower() != target_oem:
                    continue

                init_date: date | None = r["recall_initiation_date"] or r["event_date_initiated"]
                precursor_count = 0
                first_precursor: date | None = None
                lead_months: float | None = None

                if init_date is not None:
                    eff_cutoff = (
                        min(init_date, as_of_date) if as_of_date is not None else init_date
                    )
                    p_clauses = ["TRUE"]
                    p_params: list[Any] = [eff_cutoff]
                    if r_ks:
                        p_clauses.append("UPPER(e.pma_pmn_number) = ANY(%s)")
                        p_params.append(r_ks)
                    else:
                        p_clauses.append("e.product_code = %s")
                        p_params.append(r["product_code"])
                        if r["canonical_oem"]:
                            p_clauses.append("LOWER(e.canonical_oem) = %s")
                            p_params.append(r["canonical_oem"].strip().lower())

                    stat = conn.execute(
                        f"""
                        SELECT COUNT(*) AS cnt, MIN(e.date_received) AS first_dt
                        FROM asof_maude_events(%s) e
                        WHERE {' AND '.join(p_clauses)}
                        """,
                        p_params,
                    ).fetchone()
                    if stat:
                        precursor_count = int(stat["cnt"])
                        first_precursor = stat["first_dt"]
                        if first_precursor is not None and init_date > first_precursor:
                            lead_months = round((init_date - first_precursor).days / 30.4375, 2)

                results.append(
                    LinkedRecallSummary(
                        res_event_number=r["res_event_number"],
                        recall_number=r["recall_number"],
                        classification=r["classification"],
                        initiation_date=init_date,
                        reason_for_recall=r["reason_for_recall"],
                        root_cause_description=r["root_cause_description"],
                        k_numbers=r_ks,
                        precursor_count=precursor_count,
                        first_precursor_date=first_precursor,
                        lead_time_months=lead_months,
                    )
                )
            return results

    # --- Retrieval channels ---

    def search_bm25(
        self,
        filters: SearchFilters,
        limit: int = 100,
    ) -> list[tuple[str, float]]:
        query = _sanitize_paradedb_query(filters.query_text)
        if not query:
            return []
        with self._pool.connection() as conn:
            where_sql, params = self._build_filter_where(
                filters, conn, alias="e", enforce_asof=True
            )
            rows = conn.execute(
                f"""
                SELECT e.mdr_report_key, pdb.score(e.mdr_report_key) AS score
                FROM maude_events e
                WHERE ({_BM25_MATCH_SQL})
                  AND {where_sql}
                ORDER BY score DESC, e.date_received DESC
                LIMIT %s
                """,
                [*[query] * len(LEXICAL_FIELD_WEIGHTS), *params, limit],
            ).fetchall()
            return [(r["mdr_report_key"], float(r["score"])) for r in rows]

    def search_exact_code(
        self,
        filters: SearchFilters,
        code_tokens: Sequence[str],
        limit: int = 100,
    ) -> list[tuple[str, float]]:
        clean_tokens = _dedupe_clean_list([t.replace("\x00", "").upper() for t in code_tokens])
        if not clean_tokens:
            return []
        with self._pool.connection() as conn:
            where_sql, params = self._build_filter_where(
                filters, conn, alias="e", enforce_asof=True
            )
            like_clauses = []
            like_params: list[Any] = []
            for tok in clean_tokens:
                pat = f"%{_escape_like(tok)}%"
                like_clauses.append(
                    "(e.extracted_codes_text ILIKE %s ESCAPE '\\' "
                    "OR e.earliest_description ILIKE %s ESCAPE '\\' "
                    "OR e.model_number ILIKE %s ESCAPE '\\' "
                    "OR e.catalog_number ILIKE %s ESCAPE '\\')"
                )
                like_params.extend([pat, pat, pat, pat])

            rows = conn.execute(
                f"""
                SELECT
                    e.mdr_report_key,
                    (
                        CASE WHEN e.extracted_codes ?| %s THEN 2.0 ELSE 0.0 END
                        + GREATEST(
                            similarity(e.extracted_codes_text, %s),
                            similarity(e.earliest_description, %s)
                        )
                    ) AS score
                FROM maude_events e
                WHERE (e.extracted_codes ?| %s OR {' OR '.join(like_clauses)})
                  AND {where_sql}
                ORDER BY score DESC, e.date_received DESC
                LIMIT %s
                """,
                [
                    clean_tokens,
                    " ".join(clean_tokens),
                    " ".join(clean_tokens),
                    clean_tokens,
                    *like_params,
                    *params,
                    limit,
                ],
            ).fetchall()
            return [(r["mdr_report_key"], float(r["score"])) for r in rows]

    def search_dense(
        self,
        filters: SearchFilters,
        query_vector: Sequence[float],
        limit: int = 100,
        *,
        exact: bool = False,
    ) -> list[tuple[str, float]]:
        if not query_vector:
            return []
        vec_literal = _format_pgvector(query_vector)
        # HNSW filters after collecting `hnsw.ef_search` neighbors, so it can miss matching rows.
        # It only serves a bare `<=>` ordering; adding 0 rules it out whatever the planner prefers.
        order_by = (
            "(te.embedding <=> %s::vector) + 0 ASC, e.mdr_report_key ASC"
            if exact
            else "te.embedding <=> %s::vector ASC"
        )
        with self._pool.connection() as conn:
            where_sql, params = self._build_filter_where(
                filters, conn, alias="e", enforce_asof=True
            )
            rows = conn.execute(
                f"""
                SELECT e.mdr_report_key, (1.0 - (te.embedding <=> %s::vector)) AS score
                FROM maude_events e
                JOIN text_embeddings te ON te.text_sha256 = e.earliest_description_sha256
                WHERE {where_sql} AND vector_norm(te.embedding) > 0
                ORDER BY {order_by}
                LIMIT %s
                """,
                [vec_literal, *params, vec_literal, limit],
            ).fetchall()
            return [(r["mdr_report_key"], float(r["score"])) for r in rows]

    def fetch_events_by_keys(
        self,
        mdr_report_keys: Sequence[str],
    ) -> dict[str, MaudeEventRecord]:
        unique_keys = _dedupe_clean_list(mdr_report_keys)
        if not unique_keys:
            return {}
        with self._pool.connection() as conn:
            problems_map = self._fetch_problems_map(conn, unique_keys)
            rows = conn.execute(
                """
                SELECT
                    mdr_report_key, report_number, date_received, date_of_event,
                    event_type, product_code, pma_pmn_number, raw_manufacturer,
                    canonical_oem, brand_name, generic_name, model_number,
                    catalog_number, lot_number, earliest_text_key,
                    earliest_description, earliest_description_sha256,
                    extracted_codes, content_sha256
                FROM maude_events
                WHERE mdr_report_key = ANY(%s)
                  AND leakage_flagged = FALSE
                """,
                (unique_keys,),
            ).fetchall()
            return {
                r["mdr_report_key"]: self._row_to_maude_event(
                    r, problems_map.get(r["mdr_report_key"], [])
                )
                for r in rows
            }

    # --- Evaluation helpers ---

    def get_eval_recalls(
        self,
        product_codes: Sequence[str] = ("FRN", "CBK", "OWB"),
    ) -> list[RecallEventRecord]:
        clean_codes = [c.strip().upper() for c in product_codes if c.strip()]
        with self._pool.connection() as conn:
            if clean_codes:
                rows = conn.execute(
                    """
                    SELECT * FROM recall_events
                    WHERE product_code = ANY(%s)
                    ORDER BY COALESCE(recall_initiation_date, event_date_initiated) ASC,
                             recall_number ASC
                    """,
                    (clean_codes,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM recall_events
                    ORDER BY COALESCE(recall_initiation_date, event_date_initiated) ASC,
                             recall_number ASC
                    """
                ).fetchall()
            return [
                RecallEventRecord(
                    res_event_number=r["res_event_number"],
                    recall_number=r["recall_number"],
                    classification=r["classification"],
                    product_code=r["product_code"],
                    k_numbers=r["k_numbers"] or [],
                    firm_fei_number=r["firm_fei_number"],
                    recalling_firm=r["recalling_firm"],
                    canonical_oem=r["canonical_oem"],
                    reason_for_recall=r["reason_for_recall"],
                    root_cause_description=r["root_cause_description"],
                    event_date_initiated=r["event_date_initiated"],
                    recall_initiation_date=r["recall_initiation_date"],
                    report_date=r["report_date"],
                    status=r["status"],
                    product_description=r["product_description"],
                    code_info=r["code_info"],
                )
                for r in rows
            ]

    def get_h9_positives_for_recall(
        self,
        res_event_number: str,
        recall_numbers: Sequence[str] = (),
        firm_fei_number: str = "",
        initiation_date: date | None = None,
    ) -> set[str]:
        clauses: list[str] = []
        params: list[Any] = []

        if res_event_number.strip():
            clauses.append("(link_type = 'res_event' AND normalized_id = %s)")
            params.append(res_event_number.strip().upper())

        clean_z = [z.strip().upper() for z in recall_numbers if z.strip()]
        if clean_z:
            clauses.append("(link_type = 'z_number' AND normalized_id = ANY(%s))")
            params.append(clean_z)

        if firm_fei_number.strip() and initiation_date is not None:
            clauses.append(
                "(link_type = 'cfr806_fei_date' AND fei_number = %s AND cr_date BETWEEN %s AND %s)"
            )
            params.extend(
                [
                    firm_fei_number.strip(),
                    initiation_date - timedelta(days=45),
                    initiation_date + timedelta(days=45),
                ]
            )

        if not clauses:
            return set()

        with self._pool.connection() as conn:
            rows = conn.execute(
                f"SELECT DISTINCT mdr_report_key FROM box_h9_links WHERE {' OR '.join(clauses)}",
                params,
            ).fetchall()
            return {r["mdr_report_key"] for r in rows}

    def get_indexed_texts(self, limit: int | None = None) -> list[tuple[str, str]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT mdr_report_key, earliest_description
                FROM maude_events
                WHERE leakage_flagged = FALSE
                ORDER BY mdr_report_key ASC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
            return [(r["mdr_report_key"], r["earliest_description"]) for r in rows]

    def count_events_by_quarantine(self) -> tuple[int, int]:
        with self._pool.connection() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) FILTER (WHERE NOT leakage_flagged) AS indexed,
                       COUNT(*) FILTER (WHERE leakage_flagged) AS quarantined
                FROM maude_events
                """
            ).fetchone()
            assert row is not None
            return (row["indexed"], row["quarantined"])

    def data_sha256(self) -> str:
        digest = hashlib.sha256()
        with self._pool.connection() as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            # Row text depends on these session settings, so pin them for this transaction.
            conn.execute("SET LOCAL TIME ZONE 'UTC'")
            conn.execute("SET LOCAL extra_float_digits = 1")
            tables = conn.execute(
                """
                SELECT c.relname AS name
                FROM pg_catalog.pg_class c
                WHERE c.relkind = 'r' AND c.relnamespace = current_schema()::regnamespace
                ORDER BY c.relname
                """
            ).fetchall()
            for name in sorted(t["name"] for t in tables):
                if name in FINGERPRINT_EXCLUDED_TABLES:
                    continue
                row = conn.execute(
                    sql.SQL(
                        """
                        SELECT encode(sha256(convert_to(
                            COALESCE(string_agg(hashed.h, '' ORDER BY hashed.h), ''), 'UTF8'
                        )), 'hex') AS digest
                        FROM (
                            SELECT encode(sha256(convert_to(t::text, 'UTF8')), 'hex') AS h
                            FROM {} t
                        ) hashed
                        """
                    ).format(sql.Identifier(name))
                ).fetchone()
                assert row is not None
                digest.update(f"{name}\n{row['digest']}\n".encode())
        return digest.hexdigest()

    def get_oem_resolution_pairs(self) -> list[tuple[str, str, str]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT UPPER(e.pma_pmn_number) AS k_num,
                       e.canonical_oem AS maude_oem,
                       f.canonical_oem AS fda_oem
                FROM maude_events e
                JOIN fda_510k_clearances f ON UPPER(e.pma_pmn_number) = f.k_number
                WHERE e.pma_pmn_number != ''
                  AND e.canonical_oem != ''
                  AND f.canonical_oem != ''
                """
            ).fetchall()
            return [(r["k_num"], r["maude_oem"], r["fda_oem"]) for r in rows]

    def get_first_maude_filings(self) -> list[tuple[str, dict[str, Any]]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT ON (mdr_report_key)
                       mdr_report_key,
                       jsonb_build_object(
                           'pma_pmn_number', raw_json -> 'pma_pmn_number',
                           'manufacturer_name', raw_json -> 'manufacturer_name',
                           'device', raw_json -> 'device'
                       ) AS filing
                FROM maude_raw_snapshots
                ORDER BY mdr_report_key, snapshot_seq
                """
            ).fetchall()
            return [(r["mdr_report_key"], r["filing"]) for r in rows]

    def get_510k_oem_references(self) -> dict[str, tuple[str, str]]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT k_number, applicant, canonical_oem FROM fda_510k_clearances"
            ).fetchall()
            return {r["k_number"]: (r["applicant"], r["canonical_oem"]) for r in rows}

    def save_eval_run(self, report: EvalReport) -> None:
        summary = {
            "passed_all_gates": report.passed_all_gates,
            "gates": {g.gate_id: g.passed for g in report.gates},
            "ablations": report.ablations,
        }
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    run_id, created_at, git_sha, backend, passed_all_gates, summary, report
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (run_id) DO UPDATE SET
                    created_at = EXCLUDED.created_at,
                    git_sha = EXCLUDED.git_sha,
                    backend = EXCLUDED.backend,
                    passed_all_gates = EXCLUDED.passed_all_gates,
                    summary = EXCLUDED.summary,
                    report = EXCLUDED.report
                """,
                (
                    report.run_id,
                    report.created_at,
                    report.git_sha,
                    report.backend,
                    report.passed_all_gates,
                    Jsonb(summary),
                    Jsonb(report.model_dump(mode="json")),
                ),
            )
            conn.commit()

    def get_latest_eval_run(self) -> EvalReport | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT report FROM eval_runs ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            return EvalReport.model_validate(row["report"])

    # --- Usage telemetry ---

    def log_usage_event(self, ev: UsageEventCreate) -> str:
        ev = UsageEventCreate.model_validate(_strip_nuls(ev.model_dump(mode="json")))
        event_id = uuid.uuid4().hex
        with self._pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO usage_events (
                    event_id, invite_code, event_type, query_text, filters,
                    result_ids, clicked_id, feedback_mdr_key, feedback_vote
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    event_id,
                    ev.invite_code,
                    ev.event_type,
                    ev.query_text,
                    Jsonb(ev.filters),
                    Jsonb(ev.result_ids),
                    ev.clicked_id,
                    ev.feedback_mdr_key,
                    ev.feedback_vote,
                ),
            )
            conn.commit()
        return event_id

    def get_usage_summary(self) -> dict[str, Any]:
        with self._pool.connection() as conn:
            type_rows = conn.execute(
                "SELECT event_type, COUNT(*) AS cnt FROM usage_events GROUP BY event_type"
            ).fetchall()
            vote_rows = conn.execute(
                """
                SELECT feedback_vote, COUNT(*) AS cnt
                FROM usage_events
                WHERE feedback_vote IS NOT NULL
                GROUP BY feedback_vote
                """
            ).fetchall()
            total_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt,
                       COUNT(DISTINCT COALESCE(TRIM(invite_code), '')) AS unique_sessions
                FROM usage_events
                """
            ).fetchone()
            return {
                "total_events": int(total_row["cnt"]) if total_row else 0,
                "unique_sessions": int(total_row["unique_sessions"]) if total_row else 0,
                "by_event_type": {r["event_type"]: int(r["cnt"]) for r in type_rows},
                "feedback_votes": {r["feedback_vote"]: int(r["cnt"]) for r in vote_rows},
            }
