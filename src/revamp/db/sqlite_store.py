"""SQLite + FTS5 + NumPy cosine implementation of the `Repository` protocol.

Mirrors the exact ParadeDB schema semantics and leakage invariants so full ingestion,
hybrid RRF retrieval, FastAPI/React, Chrome PDF export, and G0–G4 evaluation run locally
without Docker.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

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

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")
_FTS_CODE_TOKEN_RE = re.compile(r"(?:\d+[A-Za-z]|[A-Za-z]+\d|\d+\.\d+|\b\d{4}\b)")
_FTS_MASKED_CODE_RE = re.compile(r"(?:^|-)x{2,}(?:-|$)", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# `bm25()` takes one weight per FTS5 column by position, and UNINDEXED columns count. Column 0 is
# `mdr_report_key UNINDEXED`, so it needs its own 0.0; without it every weight shifts one column.
_FTS_BM25_WEIGHTS_SQL = ", ".join(
    str(weight) for weight in (0.0, *(weight for _, weight in LEXICAL_FIELD_WEIGHTS))
)

_FTS_STOPWORDS = frozenset(
    {
        # Standard English stopwords
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "by",
        "with",
        "from",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "do",
        "does",
        "did",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "as",
        "if",
        "so",
        "but",
        "not",
        "no",
        "nor",
        "can",
        "could",
        "may",
        "might",
        "must",
        "shall",
        "should",
        "will",
        "would",
        "any",
        "all",
        "some",
        "such",
        "more",
        "most",
        "other",
        "than",
        "then",
        "when",
        "while",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "what",
        "how",
        "also",
        "only",
        "very",
        "just",
        "into",
        "onto",
        "upon",
        "over",
        "under",
        "through",
        "between",
        "during",
        "after",
        "before",
        "within",
        "without",
        "about",
        "above",
        "below",
        "against",
        "per",
        "via",
        "each",
        "both",
        "there",
        "their",
        "they",
        "them",
        "we",
        "our",
        "you",
        "your",
        "he",
        "she",
        "his",
        "her",
        # FDA regulatory & MAUDE boilerplate stopwords
        "device",
        "devices",
        "potential",
        "potentially",
        "patient",
        "patients",
        "recall",
        "recalled",
        "recalls",
        "issue",
        "issues",
        "problem",
        "problems",
        "reported",
        "report",
        "reports",
        "customer",
        "customers",
        "user",
        "users",
        "using",
        "use",
        "used",
        "cause",
        "causes",
        "causing",
        "caused",
        "result",
        "results",
        "resulting",
        "resulted",
        "affected",
        "affect",
        "affects",
        "system",
        "systems",
        "product",
        "products",
        "unit",
        "units",
        "lead",
        "leading",
        "multiple",
        "different",
        "possible",
        "possibly",
        "occur",
        "occurs",
        "occurring",
        "occurred",
        "include",
        "including",
        "includes",
        "associated",
        "related",
        "due",
        "continue",
        "continues",
        "continuing",
        "require",
        "requires",
        "required",
        "necessitate",
        "state",
        "states",
        "condition",
        "conditions",
        "hospital",
        "clinical",
        "procedure",
        "procedures",
        "treatment",
        "event",
        "events",
        "malfunction",
        "harm",
        "injury",
        "death",
        "inability",
        "unrecognized",
        "awareness",
        "response",
        "recommended",
        "unspecified",
        "additional",
        "information",
        "provided",
        "involvement",
        "known",
        "unknown",
    }
)

_SQLITE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    records_read INTEGER NOT NULL DEFAULT 0,
    records_written INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS fda_510k_clearances (
    k_number TEXT PRIMARY KEY,
    applicant TEXT NOT NULL,
    canonical_oem TEXT NOT NULL,
    device_name TEXT NOT NULL DEFAULT '',
    product_code TEXT NOT NULL,
    decision_date TEXT,
    decision_code TEXT NOT NULL DEFAULT '',
    clearance_type TEXT NOT NULL DEFAULT '',
    statement_or_summary TEXT NOT NULL DEFAULT '',
    advisory_committee TEXT NOT NULL DEFAULT '',
    source_file TEXT NOT NULL DEFAULT '',
    ingested_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fda_510k_product_code ON fda_510k_clearances (product_code);
CREATE INDEX IF NOT EXISTS idx_fda_510k_canonical_oem ON fda_510k_clearances (canonical_oem);
CREATE INDEX IF NOT EXISTS idx_fda_510k_decision_date ON fda_510k_clearances (decision_date);

CREATE TABLE IF NOT EXISTS oem_aliases (
    alias_norm TEXT PRIMARY KEY,
    raw_name TEXT NOT NULL,
    canonical_oem TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'curated_rule',
    confidence REAL NOT NULL DEFAULT 1.0,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_oem_aliases_canonical ON oem_aliases (canonical_oem);

CREATE TABLE IF NOT EXISTS device_entities (
    entity_id TEXT PRIMARY KEY,
    k_number TEXT,
    product_code TEXT NOT NULL,
    canonical_oem TEXT NOT NULL,
    device_name TEXT NOT NULL DEFAULT '',
    brand_names_json TEXT NOT NULL DEFAULT '[]',
    model_numbers_json TEXT NOT NULL DEFAULT '[]',
    catalog_numbers_json TEXT NOT NULL DEFAULT '[]',
    oem_aliases_json TEXT NOT NULL DEFAULT '[]',
    provenance_json TEXT NOT NULL DEFAULT '[]',
    mdr_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_device_entities_code_oem
    ON device_entities (product_code, canonical_oem);
CREATE INDEX IF NOT EXISTS idx_device_entities_k_number
    ON device_entities (k_number);

CREATE TABLE IF NOT EXISTS recall_events (
    recall_number TEXT PRIMARY KEY,
    res_event_number TEXT NOT NULL,
    classification TEXT NOT NULL DEFAULT '',
    product_code TEXT NOT NULL,
    k_numbers_json TEXT NOT NULL DEFAULT '[]',
    firm_fei_number TEXT NOT NULL DEFAULT '',
    recalling_firm TEXT NOT NULL DEFAULT '',
    canonical_oem TEXT NOT NULL DEFAULT '',
    reason_for_recall TEXT NOT NULL DEFAULT '',
    root_cause_description TEXT NOT NULL DEFAULT '',
    event_date_initiated TEXT,
    recall_initiation_date TEXT,
    report_date TEXT,
    status TEXT NOT NULL DEFAULT '',
    product_description TEXT NOT NULL DEFAULT '',
    code_info TEXT NOT NULL DEFAULT '',
    ingested_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_recall_events_res_event ON recall_events (res_event_number);
CREATE INDEX IF NOT EXISTS idx_recall_events_code_init
    ON recall_events (product_code, recall_initiation_date);
CREATE INDEX IF NOT EXISTS idx_recall_events_oem ON recall_events (canonical_oem);

CREATE TABLE IF NOT EXISTS maude_raw_snapshots (
    mdr_report_key TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    valid_time TEXT NOT NULL,
    txn_time TEXT NOT NULL,
    raw_json TEXT NOT NULL,
    PRIMARY KEY (mdr_report_key, content_sha256)
);

CREATE INDEX IF NOT EXISTS idx_maude_raw_snapshots_key_txn
    ON maude_raw_snapshots (mdr_report_key, txn_time DESC);

CREATE TABLE IF NOT EXISTS maude_events (
    mdr_report_key TEXT PRIMARY KEY,
    report_number TEXT NOT NULL DEFAULT '',
    date_received TEXT NOT NULL,
    date_of_event TEXT,
    event_type TEXT NOT NULL DEFAULT '',
    product_code TEXT NOT NULL,
    pma_pmn_number TEXT NOT NULL DEFAULT '',
    raw_manufacturer TEXT NOT NULL DEFAULT '',
    canonical_oem TEXT NOT NULL DEFAULT '',
    brand_name TEXT NOT NULL DEFAULT '',
    generic_name TEXT NOT NULL DEFAULT '',
    model_number TEXT NOT NULL DEFAULT '',
    catalog_number TEXT NOT NULL DEFAULT '',
    lot_number TEXT NOT NULL DEFAULT '',
    earliest_text_key INTEGER,
    earliest_description TEXT NOT NULL DEFAULT '',
    earliest_description_sha256 TEXT NOT NULL DEFAULT '',
    extracted_codes_json TEXT NOT NULL DEFAULT '[]',
    extracted_codes_text TEXT NOT NULL DEFAULT '',
    leakage_flagged INTEGER NOT NULL DEFAULT 0,
    quarantined_removal_correction_number TEXT,
    quarantined_remedial_action_json TEXT,
    quarantined_date_changed TEXT,
    content_sha256 TEXT NOT NULL DEFAULT '',
    ingested_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_maude_events_product_date
    ON maude_events (product_code, date_received);
CREATE INDEX IF NOT EXISTS idx_maude_events_knum_date
    ON maude_events (pma_pmn_number, date_received);
CREATE INDEX IF NOT EXISTS idx_maude_events_oem_date
    ON maude_events (canonical_oem, date_received);
CREATE INDEX IF NOT EXISTS idx_maude_events_date_received
    ON maude_events (date_received);
CREATE INDEX IF NOT EXISTS idx_maude_events_earliest_text_key
    ON maude_events (earliest_text_key);
CREATE INDEX IF NOT EXISTS idx_maude_events_desc_sha256
    ON maude_events (earliest_description_sha256);

CREATE VIRTUAL TABLE IF NOT EXISTS maude_events_fts USING fts5(
    mdr_report_key UNINDEXED,
    earliest_description,
    extracted_codes_text,
    canonical_oem,
    model_number,
    catalog_number,
    tokenize = 'unicode61'
);

CREATE TABLE IF NOT EXISTS maude_code_tokens (
    mdr_report_key TEXT NOT NULL REFERENCES maude_events (mdr_report_key) ON DELETE CASCADE,
    token_upper TEXT NOT NULL,
    PRIMARY KEY (mdr_report_key, token_upper)
);

CREATE INDEX IF NOT EXISTS idx_maude_code_tokens_token ON maude_code_tokens (token_upper);

CREATE TABLE IF NOT EXISTS maude_texts (
    mdr_report_key TEXT NOT NULL REFERENCES maude_events (mdr_report_key) ON DELETE CASCADE,
    mdr_text_key INTEGER NOT NULL,
    text_type_code TEXT NOT NULL,
    text_content TEXT NOT NULL,
    text_sha256 TEXT NOT NULL,
    date_report TEXT,
    PRIMARY KEY (mdr_report_key, mdr_text_key)
);

CREATE INDEX IF NOT EXISTS idx_maude_texts_key ON maude_texts (mdr_text_key);
CREATE INDEX IF NOT EXISTS idx_maude_texts_type ON maude_texts (text_type_code);

CREATE TABLE IF NOT EXISTS maude_product_problems (
    mdr_report_key TEXT NOT NULL REFERENCES maude_events (mdr_report_key) ON DELETE CASCADE,
    problem TEXT NOT NULL,
    PRIMARY KEY (mdr_report_key, problem)
);

CREATE INDEX IF NOT EXISTS idx_maude_product_problems_problem
    ON maude_product_problems (problem);

CREATE TABLE IF NOT EXISTS mdr_text_key_watermarks (
    date_received TEXT PRIMARY KEY,
    min_mdr_text_key INTEGER NOT NULL,
    median_min_key INTEGER NOT NULL,
    max_mdr_text_key INTEGER NOT NULL,
    sample_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS box_h9_links (
    mdr_report_key TEXT NOT NULL REFERENCES maude_events (mdr_report_key) ON DELETE CASCADE,
    raw_value TEXT NOT NULL,
    link_type TEXT NOT NULL,
    normalized_id TEXT NOT NULL,
    fei_number TEXT NOT NULL DEFAULT '',
    cr_date TEXT,
    PRIMARY KEY (mdr_report_key, link_type, normalized_id)
);

CREATE INDEX IF NOT EXISTS idx_box_h9_links_norm_id ON box_h9_links (normalized_id);
CREATE INDEX IF NOT EXISTS idx_box_h9_links_type_norm_id
    ON box_h9_links (link_type, normalized_id);
CREATE INDEX IF NOT EXISTS idx_box_h9_links_fei_date ON box_h9_links (fei_number, cr_date);

CREATE TABLE IF NOT EXISTS text_embeddings (
    text_sha256 TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    embedding BLOB NOT NULL,
    dim INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS usage_events (
    event_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    invite_code TEXT NOT NULL DEFAULT '',
    event_type TEXT NOT NULL,
    query_text TEXT NOT NULL DEFAULT '',
    filters_json TEXT NOT NULL DEFAULT '{}',
    result_ids_json TEXT NOT NULL DEFAULT '[]',
    clicked_id TEXT,
    feedback_mdr_key TEXT,
    feedback_vote TEXT
);

CREATE INDEX IF NOT EXISTS idx_usage_events_created_at ON usage_events (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_usage_events_type ON usage_events (event_type);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    git_sha TEXT NOT NULL DEFAULT '',
    backend TEXT NOT NULL,
    passed_all_gates INTEGER NOT NULL,
    summary_json TEXT NOT NULL,
    report_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_created_at ON eval_runs (created_at DESC);
"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _date_to_str(val: date | None) -> str | None:
    return val.isoformat() if val is not None else None


def _str_to_date(val: str | None) -> date | None:
    if not val:
        return None
    return date.fromisoformat(val[:10])


def _norm_alias(text: str) -> str:
    return _NON_ALNUM_RE.sub(" ", text.replace("\x00", "").lower()).strip()


def _escape_like(text: str) -> str:
    """Escape SQL LIKE wildcards and strip NUL bytes for literal substring matching."""
    cleaned = text.replace("\x00", "").strip().lower()
    return cleaned.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _build_fts5_query(query_text: str, *, max_terms: int = 20) -> str:
    """Build a pruned, code-preserving FTS5 OR query from free-text or FDA recall prose.

    Splits slash-joined compounds (e.g. `alarm/infusion`, `and/or`), deduplicates
    case-insensitively, removes English and regulatory boilerplate stopwords, prioritizes
    exact hardware/error/K/SKU codes, and caps to the top-K discriminative lead tokens.
    """
    normalized = query_text.replace("/", " ")
    tokens = _FTS_TOKEN_RE.findall(normalized)
    if not tokens:
        return ""

    seen_lower: set[str] = set()
    code_tokens: list[str] = []
    content_tokens: list[str] = []
    fallback_tokens: list[str] = []

    for tok in tokens:
        low = tok.lower()
        if low in seen_lower:
            continue
        seen_lower.add(low)

        if len(tok) >= 2:
            fallback_tokens.append(tok)

        if low in _FTS_STOPWORDS:
            continue
        # Skip single-char tokens and short numbered-list bullets (e.g. "1", "2")
        if len(tok) < 2 or (tok.isdigit() and len(tok) < 3):
            continue

        # Convert masked error templates like "255-XX-XXX" into their numeric prefix ("255")
        if _FTS_MASKED_CODE_RE.search(low):
            prefix = tok.split("-")[0]
            if prefix.isdigit() and len(prefix) >= 2 and prefix.lower() not in seen_lower:
                seen_lower.add(prefix.lower())
                code_tokens.append(prefix)
            continue

        if _FTS_CODE_TOKEN_RE.search(tok):
            code_tokens.append(tok)
        else:
            content_tokens.append(tok)

    selected = (code_tokens + content_tokens)[:max_terms]
    if not selected:
        selected = (
            fallback_tokens[:max_terms]
            if fallback_tokens
            else list(dict.fromkeys(tokens))[:max_terms]
        )

    terms = [f'"{tok.replace(chr(34), "")}"' for tok in selected]
    return " OR ".join(terms)


def _dedupe_clean_list(values: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        item = raw.strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


class SQLiteRepository:
    """Thread-safe SQLite implementation of `Repository` with FTS5 BM25 & NumPy dense search."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
                self._conn.execute("PRAGMA synchronous = NORMAL;")

    def backend_name(self) -> str:
        return "sqlite"

    def init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_SQLITE_SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def record_ingest_run(
        self,
        run_id: str,
        source: str,
        status: str,
        records_read: int = 0,
        records_written: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = _utc_now_iso()
        finished = now if status in ("completed", "failed") else None
        meta_json = json.dumps(metadata or {}, separators=(",", ":"))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO ingest_runs (
                    run_id, source, started_at, finished_at, status,
                    records_read, records_written, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (run_id) DO UPDATE SET
                    finished_at = COALESCE(excluded.finished_at, ingest_runs.finished_at),
                    status = excluded.status,
                    records_read = excluded.records_read,
                    records_written = excluded.records_written,
                    metadata_json = excluded.metadata_json
                """,
                (run_id, source, now, finished, status, records_read, records_written, meta_json),
            )
            self._conn.commit()

    # --- Bulk upserts ---

    def upsert_510k_records(self, records: Sequence[Fda510kRecord]) -> int:
        if not records:
            return 0
        now = _utc_now_iso()
        rows = [
            (
                r.k_number.strip().upper(),
                r.applicant,
                r.canonical_oem,
                r.device_name,
                r.product_code.strip().upper(),
                _date_to_str(r.decision_date),
                r.decision_code,
                r.clearance_type,
                r.statement_or_summary,
                r.advisory_committee,
                r.source_file,
                now,
            )
            for r in records
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO fda_510k_clearances (
                    k_number, applicant, canonical_oem, device_name, product_code,
                    decision_date, decision_code, clearance_type, statement_or_summary,
                    advisory_committee, source_file, ingested_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (k_number) DO UPDATE SET
                    applicant = excluded.applicant,
                    canonical_oem = excluded.canonical_oem,
                    device_name = excluded.device_name,
                    product_code = excluded.product_code,
                    decision_date = excluded.decision_date,
                    decision_code = excluded.decision_code,
                    clearance_type = excluded.clearance_type,
                    statement_or_summary = excluded.statement_or_summary,
                    advisory_committee = excluded.advisory_committee,
                    source_file = excluded.source_file,
                    ingested_at = excluded.ingested_at
                """,
                rows,
            )
            self._conn.commit()
        return len(rows)

    def upsert_device_entities(self, records: Sequence[DeviceEntityRecord]) -> int:
        if not records:
            return 0
        now = _utc_now_iso()
        rows = [
            (
                r.entity_id,
                r.k_number.strip().upper() if r.k_number else None,
                r.product_code.strip().upper(),
                r.canonical_oem,
                r.device_name,
                json.dumps(r.brand_names, separators=(",", ":")),
                json.dumps(r.model_numbers, separators=(",", ":")),
                json.dumps(r.catalog_numbers, separators=(",", ":")),
                json.dumps(r.oem_aliases, separators=(",", ":")),
                json.dumps(r.provenance, separators=(",", ":")),
                r.mdr_count,
                now,
            )
            for r in records
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO device_entities (
                    entity_id, k_number, product_code, canonical_oem, device_name,
                    brand_names_json, model_numbers_json, catalog_numbers_json,
                    oem_aliases_json, provenance_json, mdr_count, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (entity_id) DO UPDATE SET
                    k_number = excluded.k_number,
                    product_code = excluded.product_code,
                    canonical_oem = excluded.canonical_oem,
                    device_name = excluded.device_name,
                    brand_names_json = excluded.brand_names_json,
                    model_numbers_json = excluded.model_numbers_json,
                    catalog_numbers_json = excluded.catalog_numbers_json,
                    oem_aliases_json = excluded.oem_aliases_json,
                    provenance_json = excluded.provenance_json,
                    mdr_count = excluded.mdr_count,
                    updated_at = excluded.updated_at
                """,
                rows,
            )
            self._conn.commit()
        return len(rows)

    def upsert_oem_aliases(self, records: Sequence[OemAliasRecord]) -> int:
        if not records:
            return 0
        now = _utc_now_iso()
        rows = [
            (r.alias_norm.strip().lower(), r.raw_name, r.canonical_oem, r.source, r.confidence, now)
            for r in records
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO oem_aliases (
                    alias_norm, raw_name, canonical_oem, source, confidence, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (alias_norm) DO UPDATE SET
                    raw_name = excluded.raw_name,
                    canonical_oem = excluded.canonical_oem,
                    source = excluded.source,
                    confidence = excluded.confidence,
                    updated_at = excluded.updated_at
                """,
                rows,
            )
            self._conn.commit()
        return len(rows)

    def upsert_recall_events(self, records: Sequence[RecallEventRecord]) -> int:
        if not records:
            return 0
        now = _utc_now_iso()
        rows = [
            (
                r.recall_number.strip().upper(),
                r.res_event_number.strip(),
                r.classification,
                r.product_code.strip().upper(),
                json.dumps(
                    [k.strip().upper() for k in r.k_numbers if k.strip()],
                    separators=(",", ":"),
                ),
                r.firm_fei_number.strip(),
                r.recalling_firm,
                r.canonical_oem,
                r.reason_for_recall,
                r.root_cause_description,
                _date_to_str(r.event_date_initiated),
                _date_to_str(r.recall_initiation_date),
                _date_to_str(r.report_date),
                r.status,
                r.product_description,
                r.code_info,
                now,
            )
            for r in records
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO recall_events (
                    recall_number, res_event_number, classification, product_code,
                    k_numbers_json, firm_fei_number, recalling_firm, canonical_oem,
                    reason_for_recall, root_cause_description, event_date_initiated,
                    recall_initiation_date, report_date, status, product_description,
                    code_info, ingested_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (recall_number) DO UPDATE SET
                    res_event_number = excluded.res_event_number,
                    classification = excluded.classification,
                    product_code = excluded.product_code,
                    k_numbers_json = excluded.k_numbers_json,
                    firm_fei_number = excluded.firm_fei_number,
                    recalling_firm = excluded.recalling_firm,
                    canonical_oem = excluded.canonical_oem,
                    reason_for_recall = excluded.reason_for_recall,
                    root_cause_description = excluded.root_cause_description,
                    event_date_initiated = excluded.event_date_initiated,
                    recall_initiation_date = excluded.recall_initiation_date,
                    report_date = excluded.report_date,
                    status = excluded.status,
                    product_description = excluded.product_description,
                    code_info = excluded.code_info,
                    ingested_at = excluded.ingested_at
                """,
                rows,
            )
            self._conn.commit()
        return len(rows)

    def upsert_maude_batch(self, items: Sequence[MaudeIngestBundle]) -> int:
        if not items:
            return 0
        now = _utc_now_iso()
        snapshot_rows: list[tuple[Any, ...]] = []
        event_rows: list[tuple[Any, ...]] = []
        fts_delete_keys: list[tuple[str]] = []
        fts_insert_rows: list[tuple[Any, ...]] = []
        code_token_rows: list[tuple[str, str]] = []
        text_rows: list[tuple[Any, ...]] = []
        problem_rows: list[tuple[str, str]] = []
        h9_rows: list[tuple[Any, ...]] = []

        for item in items:
            ev = item.event
            key = ev.mdr_report_key.strip()
            codes = _dedupe_clean_list(ev.extracted_codes)
            codes_text = " ".join(codes)
            problems = _dedupe_clean_list(ev.product_problems)
            q = ev.quarantined

            snapshot_rows.append(
                (
                    key,
                    ev.content_sha256,
                    _date_to_str(ev.date_received),
                    now,
                    json.dumps(item.raw_json, separators=(",", ":")),
                )
            )
            event_rows.append(
                (
                    key,
                    ev.report_number,
                    _date_to_str(ev.date_received),
                    _date_to_str(ev.date_of_event),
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
                    json.dumps(codes, separators=(",", ":")),
                    codes_text,
                    1 if ev.leakage_flagged else 0,
                    q.removal_correction_number if q else None,
                    json.dumps(q.remedial_action, separators=(",", ":")) if q else None,
                    _date_to_str(q.date_changed) if q else None,
                    ev.content_sha256,
                    now,
                )
            )
            fts_delete_keys.append((key,))
            if not ev.leakage_flagged:
                fts_insert_rows.append(
                    (
                        key,
                        ev.earliest_description,
                        codes_text,
                        ev.canonical_oem,
                        ev.model_number,
                        ev.catalog_number,
                    )
                )
                for code in codes:
                    code_token_rows.append((key, code.upper()))

            for t in item.texts:
                text_rows.append(
                    (
                        key,
                        t.mdr_text_key,
                        t.text_type_code,
                        t.text_content,
                        t.text_sha256,
                        _date_to_str(t.date_report),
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
                        _date_to_str(h9.cr_date),
                    )
                )

        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO maude_raw_snapshots (
                    mdr_report_key, content_sha256, valid_time, txn_time, raw_json
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (mdr_report_key, content_sha256) DO NOTHING
                """,
                snapshot_rows,
            )
            self._conn.executemany(
                """
                INSERT INTO maude_events (
                    mdr_report_key, report_number, date_received, date_of_event, event_type,
                    product_code, pma_pmn_number, raw_manufacturer, canonical_oem, brand_name,
                    generic_name, model_number, catalog_number, lot_number,
                    earliest_text_key, earliest_description, earliest_description_sha256,
                    extracted_codes_json, extracted_codes_text, leakage_flagged,
                    quarantined_removal_correction_number, quarantined_remedial_action_json,
                    quarantined_date_changed, content_sha256, ingested_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (mdr_report_key) DO UPDATE SET
                    report_number = excluded.report_number,
                    date_received = excluded.date_received,
                    date_of_event = excluded.date_of_event,
                    event_type = excluded.event_type,
                    product_code = excluded.product_code,
                    pma_pmn_number = excluded.pma_pmn_number,
                    raw_manufacturer = excluded.raw_manufacturer,
                    canonical_oem = excluded.canonical_oem,
                    brand_name = excluded.brand_name,
                    generic_name = excluded.generic_name,
                    model_number = excluded.model_number,
                    catalog_number = excluded.catalog_number,
                    lot_number = excluded.lot_number,
                    earliest_text_key = excluded.earliest_text_key,
                    earliest_description = excluded.earliest_description,
                    earliest_description_sha256 = excluded.earliest_description_sha256,
                    extracted_codes_json = excluded.extracted_codes_json,
                    extracted_codes_text = excluded.extracted_codes_text,
                    leakage_flagged = excluded.leakage_flagged,
                    quarantined_removal_correction_number = (
                        excluded.quarantined_removal_correction_number
                    ),
                    quarantined_remedial_action_json = excluded.quarantined_remedial_action_json,
                    quarantined_date_changed = excluded.quarantined_date_changed,
                    content_sha256 = excluded.content_sha256,
                    ingested_at = excluded.ingested_at
                """,
                event_rows,
            )
            self._conn.executemany(
                "DELETE FROM maude_events_fts WHERE mdr_report_key = ?",
                fts_delete_keys,
            )
            if fts_insert_rows:
                self._conn.executemany(
                    """
                    INSERT INTO maude_events_fts (
                        mdr_report_key, earliest_description, extracted_codes_text,
                        canonical_oem, model_number, catalog_number
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    fts_insert_rows,
                )
            self._conn.executemany(
                "DELETE FROM maude_code_tokens WHERE mdr_report_key = ?",
                fts_delete_keys,
            )
            if code_token_rows:
                self._conn.executemany(
                    """
                    INSERT OR IGNORE INTO maude_code_tokens (mdr_report_key, token_upper)
                    VALUES (?, ?)
                    """,
                    code_token_rows,
                )
            if text_rows:
                self._conn.executemany(
                    """
                    INSERT INTO maude_texts (
                        mdr_report_key, mdr_text_key, text_type_code,
                        text_content, text_sha256, date_report
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT (mdr_report_key, mdr_text_key) DO UPDATE SET
                        text_type_code = excluded.text_type_code,
                        text_content = excluded.text_content,
                        text_sha256 = excluded.text_sha256,
                        date_report = excluded.date_report
                    """,
                    text_rows,
                )
            if problem_rows:
                self._conn.executemany(
                    """
                    INSERT OR IGNORE INTO maude_product_problems (mdr_report_key, problem)
                    VALUES (?, ?)
                    """,
                    problem_rows,
                )
            if h9_rows:
                self._conn.executemany(
                    """
                    INSERT OR IGNORE INTO box_h9_links (
                        mdr_report_key, raw_value, link_type, normalized_id, fei_number, cr_date
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    h9_rows,
                )
            self._conn.commit()
        return len(items)

    def upsert_watermarks(self, records: Sequence[WatermarkRecord]) -> int:
        if not records:
            return 0
        rows = [
            (
                _date_to_str(r.date_received),
                r.min_mdr_text_key,
                r.median_min_key,
                r.max_mdr_text_key,
                r.sample_count,
            )
            for r in records
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO mdr_text_key_watermarks (
                    date_received, min_mdr_text_key, median_min_key,
                    max_mdr_text_key, sample_count
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (date_received) DO UPDATE SET
                    min_mdr_text_key = excluded.min_mdr_text_key,
                    median_min_key = excluded.median_min_key,
                    max_mdr_text_key = excluded.max_mdr_text_key,
                    sample_count = excluded.sample_count
                """,
                rows,
            )
            self._conn.commit()
        return len(rows)

    def upsert_embeddings(
        self,
        rows: Mapping[str, Sequence[float]],
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> int:
        if not rows:
            return 0
        now = _utc_now_iso()
        payload: list[tuple[str, str, bytes, int, str]] = []
        for text_sha256, vec in rows.items():
            arr = np.asarray(vec, dtype=np.float32)
            payload.append((text_sha256, model_name, arr.tobytes(), int(arr.size), now))
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO text_embeddings (text_sha256, model_name, embedding, dim, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (text_sha256) DO UPDATE SET
                    model_name = excluded.model_name,
                    embedding = excluded.embedding,
                    dim = excluded.dim,
                    created_at = excluded.created_at
                """,
                payload,
            )
            self._conn.commit()
        return len(payload)

    # --- Internal filter & row hydration helpers ---

    def _get_watermark_unlocked(self, cutoff: date) -> int | None:
        cutoff_str = cutoff.isoformat()
        row = self._conn.execute(
            """
            SELECT median_min_key
            FROM mdr_text_key_watermarks
            WHERE date_received >= ?
            ORDER BY date_received ASC
            LIMIT 1
            """,
            (cutoff_str,),
        ).fetchone()
        if row is not None:
            return int(row[0])
        fallback = self._conn.execute(
            """
            SELECT max_mdr_text_key
            FROM mdr_text_key_watermarks
            WHERE date_received < ?
            ORDER BY date_received DESC
            LIMIT 1
            """,
            (cutoff_str,),
        ).fetchone()
        return int(fallback[0]) if fallback is not None else None

    def _build_filter_where(
        self,
        filters: SearchFilters,
        alias: str = "e",
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = [f"{alias}.leakage_flagged = 0"]
        params: list[Any] = []

        if filters.as_of_date is not None:
            clauses.append(f"{alias}.date_received < ?")
            params.append(filters.as_of_date.isoformat())
            wm = self._get_watermark_unlocked(filters.as_of_date)
            if wm is not None:
                clauses.append(
                    f"({alias}.earliest_text_key IS NOT NULL AND {alias}.earliest_text_key <= ?)"
                )
                params.append(wm)

        if filters.k_number:
            clauses.append(f"UPPER({alias}.pma_pmn_number) = ?")
            params.append(filters.k_number.strip().upper())

        if filters.product_code:
            clauses.append(f"{alias}.product_code = ?")
            params.append(filters.product_code.strip().upper())

        if filters.brand_or_oem:
            if not _norm_alias(filters.brand_or_oem):
                clauses.append("1 = 0")
            else:
                pattern = f"%{_escape_like(filters.brand_or_oem)}%"
                clauses.append(
                    f"(LOWER({alias}.canonical_oem) LIKE ? ESCAPE '\\' "
                    f"OR LOWER({alias}.brand_name) LIKE ? ESCAPE '\\' "
                    f"OR LOWER({alias}.raw_manufacturer) LIKE ? ESCAPE '\\' "
                    f"OR LOWER({alias}.model_number) LIKE ? ESCAPE '\\' "
                    f"OR LOWER({alias}.catalog_number) LIKE ? ESCAPE '\\')"
                )
                params.extend([pattern, pattern, pattern, pattern, pattern])

        if filters.event_types:
            clean_types = [t.strip() for t in filters.event_types if t.strip()]
            if clean_types:
                placeholders = ",".join("?" for _ in clean_types)
                clauses.append(f"{alias}.event_type IN ({placeholders})")
                params.extend(clean_types)

        for term in filters.exclude_terms:
            clean = term.strip().lower()
            if clean:
                clauses.append(f"INSTR(LOWER({alias}.earliest_description), ?) = 0")
                params.append(clean)

        return " AND ".join(clauses), params

    def _fetch_problems_map_unlocked(self, keys: Sequence[str]) -> dict[str, list[str]]:
        if not keys:
            return {}
        out: dict[str, list[str]] = defaultdict(list)
        chunk_size = 500
        for idx in range(0, len(keys), chunk_size):
            chunk = keys[idx : idx + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT mdr_report_key, problem FROM maude_product_problems "
                f"WHERE mdr_report_key IN ({placeholders}) ORDER BY problem ASC",
                list(chunk),
            ).fetchall()
            for r in rows:
                out[r["mdr_report_key"]].append(r["problem"])
        return out

    def _row_to_maude_event(
        self,
        row: sqlite3.Row,
        problems: list[str],
    ) -> MaudeEventRecord:
        return MaudeEventRecord(
            mdr_report_key=row["mdr_report_key"],
            report_number=row["report_number"],
            date_received=date.fromisoformat(row["date_received"]),
            date_of_event=_str_to_date(row["date_of_event"]),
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
            extracted_codes=json.loads(row["extracted_codes_json"] or "[]"),
            product_problems=problems,
            leakage_flagged=bool(row["leakage_flagged"]),
            content_sha256=row["content_sha256"],
            quarantined=None,
        )

    # --- Domain & analytical queries ---

    def get_watermark_for_date(self, cutoff: date) -> int | None:
        with self._lock:
            return self._get_watermark_unlocked(cutoff)

    def resolve_entity(
        self,
        k_number: str | None = None,
        product_code: str | None = None,
        brand_or_oem: str | None = None,
        as_of_date: date | None = None,
    ) -> ResolvedEntityProfile | None:
        query_parts = [p for p in (k_number, product_code, brand_or_oem) if p]
        if not query_parts:
            return None
        if brand_or_oem and not k_number and not product_code and not _norm_alias(brand_or_oem):
            return None
        query_input = " | ".join(query_parts)

        with self._lock:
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
                row_510k = self._conn.execute(
                    "SELECT * FROM fda_510k_clearances WHERE k_number = ?",
                    (k_clean,),
                ).fetchone()
                if row_510k is not None:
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
                ent = self._conn.execute(
                    "SELECT * FROM device_entities WHERE k_number = ? LIMIT 1",
                    (k_clean,),
                ).fetchone()
                if ent is not None:
                    canonical_oem = canonical_oem or ent["canonical_oem"]
                    product_codes.append(ent["product_code"])
                    brand_names.extend(json.loads(ent["brand_names_json"] or "[]"))
                    model_numbers.extend(json.loads(ent["model_numbers_json"] or "[]"))
                    catalog_numbers.extend(json.loads(ent["catalog_numbers_json"] or "[]"))
                    oem_aliases.extend(json.loads(ent["oem_aliases_json"] or "[]"))
                    provenance.extend(json.loads(ent["provenance_json"] or "[]"))

            elif brand_or_oem:
                norm_q = _norm_alias(brand_or_oem)
                if norm_q:
                    query = brand_or_oem.strip().lower()
                    prefix = _escape_like(query) + "%"
                    match_where, match_params = self._build_filter_where(
                        ev_filters
                    )
                    matches = self._conn.execute(
                        rf"""
                        SELECT e.canonical_oem, e.brand_name, COUNT(*) AS cnt
                        FROM maude_events e
                        WHERE {match_where} AND (LOWER(e.canonical_oem) LIKE ? ESCAPE '\'
                            OR LOWER(e.brand_name) LIKE ? ESCAPE '\')
                        GROUP BY e.canonical_oem, e.brand_name
                        """,
                        [*match_params, prefix, prefix],
                    ).fetchall()
                    canonical_oem = preferred_oem(matches, query)
                if norm_q and not canonical_oem:
                    norm_like = f"%{_escape_like(norm_q)}%"
                    alias_row = self._conn.execute(
                        "SELECT canonical_oem, raw_name FROM oem_aliases "
                        "WHERE alias_norm = ? OR alias_norm LIKE ? ESCAPE '\\' "
                        "ORDER BY confidence DESC LIMIT 1",
                        (norm_q, norm_like),
                    ).fetchone()
                    if alias_row is not None:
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
                        like_pat = f"%{_escape_like(brand_or_oem)}%"
                        f510 = self._conn.execute(
                            "SELECT k_number, canonical_oem, product_code, applicant, device_name "
                            "FROM fda_510k_clearances "
                            "WHERE LOWER(canonical_oem) LIKE ? ESCAPE '\\' "
                            "OR LOWER(applicant) LIKE ? ESCAPE '\\' "
                            "OR LOWER(device_name) LIKE ? ESCAPE '\\' LIMIT 25",
                            (like_pat, like_pat, like_pat),
                        ).fetchall()
                        for r in f510:
                            canonical_oem = canonical_oem or r["canonical_oem"]
                            k_numbers.append(r["k_number"])
                            product_codes.append(r["product_code"])
                            oem_aliases.append(r["applicant"])

            if product_code:
                product_codes.append(product_code.strip().upper())

            # Pull OEM aliases if we resolved a canonical OEM
            if canonical_oem:
                for ar in self._conn.execute(
                    "SELECT raw_name FROM oem_aliases WHERE canonical_oem = ? LIMIT 50",
                    (canonical_oem,),
                ).fetchall():
                    oem_aliases.append(ar["raw_name"])

            # Enrich from clean as-of MAUDE events
            if not canonical_oem and not k_number:
                ev_filters.brand_or_oem = brand_or_oem
            where_sql, params = self._build_filter_where(ev_filters, alias="e")
            if canonical_oem and not k_number:
                where_sql += " AND LOWER(e.canonical_oem) = ?"
                params.append(canonical_oem.lower())
            count_row = self._conn.execute(
                f"SELECT COUNT(*) AS cnt FROM maude_events e WHERE {where_sql}",
                params,
            ).fetchone()
            total_mdrs = int(count_row["cnt"]) if count_row is not None else 0

            sample_rows = self._conn.execute(
                f"""
                SELECT DISTINCT
                    e.pma_pmn_number, e.product_code, e.canonical_oem,
                    e.raw_manufacturer, e.brand_name, e.model_number, e.catalog_number
                FROM maude_events e
                WHERE {where_sql}
                LIMIT 200
                """,
                params,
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
        with self._lock:
            params: list[Any] = []
            where = ""
            if product_code:
                where = "WHERE product_code = ?"
                params.append(product_code.strip().upper())
            rows = self._conn.execute(
                f"""
                SELECT entity_id, k_number, product_code, canonical_oem, device_name,
                       brand_names_json, model_numbers_json, mdr_count
                FROM device_entities
                {where}
                ORDER BY mdr_count DESC, entity_id ASC
                LIMIT ?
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
                        "brand_names": json.loads(r["brand_names_json"] or "[]"),
                        "model_numbers": json.loads(r["model_numbers_json"] or "[]"),
                        "mdr_count": int(r["mdr_count"]),
                    }
                    for r in rows
                ]

            # Fallback to live aggregation over clean maude_events if device_entities is empty
            ev_where = "WHERE leakage_flagged = 0"
            ev_params: list[Any] = []
            if product_code:
                ev_where += " AND product_code = ?"
                ev_params.append(product_code.strip().upper())
            agg_rows = self._conn.execute(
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
                LIMIT ?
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
        with self._lock:
            where_sql, params = self._build_filter_where(filters, alias="e")
            rows = self._conn.execute(
                f"""
                SELECT
                    e.mdr_report_key, e.report_number, e.date_received, e.date_of_event,
                    e.event_type, e.product_code, e.pma_pmn_number, e.raw_manufacturer,
                    e.canonical_oem, e.brand_name, e.generic_name, e.model_number,
                    e.catalog_number, e.lot_number, e.earliest_text_key,
                    e.earliest_description, e.earliest_description_sha256,
                    e.extracted_codes_json, e.leakage_flagged, e.content_sha256
                FROM maude_events e
                WHERE {where_sql}
                ORDER BY e.date_received DESC, e.mdr_report_key DESC
                LIMIT ?
                """,
                [*params, row_limit],
            ).fetchall()
            keys = [r["mdr_report_key"] for r in rows]
            problems_map = self._fetch_problems_map_unlocked(keys)
            return [
                self._row_to_maude_event(r, problems_map.get(r["mdr_report_key"], []))
                for r in rows
            ]

    def count_asof_events(self, filters: SearchFilters) -> int:
        with self._lock:
            where_sql, params = self._build_filter_where(filters, alias="e")
            row = self._conn.execute(
                f"SELECT COUNT(*) FROM maude_events e WHERE {where_sql}",
                params,
            ).fetchone()
            return int(row[0]) if row is not None else 0

    def get_usable_embedding_hashes(self, text_sha256s: Sequence[str], dim: int) -> set[str]:
        hashes = _dedupe_clean_list(text_sha256s)
        usable: set[str] = set()
        with self._lock:
            for idx in range(0, len(hashes), 500):
                chunk = hashes[idx : idx + 500]
                placeholders = ",".join("?" for _ in chunk)
                for sha, blob in self._conn.execute(
                    f"SELECT text_sha256, embedding FROM text_embeddings "
                    f"WHERE text_sha256 IN ({placeholders}) AND LENGTH(embedding) = ?",
                    [*chunk, dim * 4],
                ):
                    norm = float(np.linalg.norm(np.frombuffer(blob, dtype=np.float32)))
                    if np.isfinite(norm) and norm > 0.0:
                        usable.add(sha)
        return usable

    def get_missing_embedding_texts(self, limit: int = 1000) -> list[tuple[str, str]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT e.earliest_description_sha256, MIN(e.earliest_description) AS description
                FROM maude_events e
                LEFT JOIN text_embeddings te
                    ON te.text_sha256 = e.earliest_description_sha256
                WHERE e.leakage_flagged = 0
                  AND e.earliest_description_sha256 != ''
                  AND e.earliest_description != ''
                  AND te.text_sha256 IS NULL
                GROUP BY e.earliest_description_sha256
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [(r[0], r[1]) for r in rows]

    def get_timeline(
        self,
        entity_k_numbers: Sequence[str] = (),
        product_code: str | None = None,
        canonical_oem: str | None = None,
        as_of_date: date | None = None,
    ) -> list[TimelineBucket]:
        with self._lock:
            clauses = ["e.leakage_flagged = 0"]
            params: list[Any] = []
            if as_of_date is not None:
                clauses.append("e.date_received < ?")
                params.append(as_of_date.isoformat())
                wm = self._get_watermark_unlocked(as_of_date)
                if wm is not None:
                    clauses.append("(e.earliest_text_key IS NOT NULL AND e.earliest_text_key <= ?)")
                    params.append(wm)

            k_clean = [k.strip().upper() for k in entity_k_numbers if k.strip()]
            if k_clean:
                placeholders = ",".join("?" for _ in k_clean)
                clauses.append(f"UPPER(e.pma_pmn_number) IN ({placeholders})")
                params.extend(k_clean)
            if product_code:
                clauses.append("e.product_code = ?")
                params.append(product_code.strip().upper())
            if canonical_oem and not k_clean:
                clauses.append("LOWER(e.canonical_oem) = ?")
                params.append(canonical_oem.strip().lower())

            rows = self._conn.execute(
                f"""
                SELECT SUBSTR(e.date_received, 1, 7) AS period, e.event_type, COUNT(*) AS cnt
                FROM maude_events e
                WHERE {' AND '.join(clauses)}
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
        with self._lock:
            clauses = ["1=1"]
            params: list[Any] = []
            if product_code:
                clauses.append("product_code = ?")
                params.append(product_code.strip().upper())
            if as_of_date is not None:
                clauses.append(
                    "COALESCE(report_date, recall_initiation_date, event_date_initiated) <= ?"
                )
                params.append(as_of_date.isoformat())

            rows = self._conn.execute(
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
                r_ks = [k.strip().upper() for k in json.loads(r["k_numbers_json"] or "[]")]
                if target_ks:
                    if not (target_ks & set(r_ks)) and not (
                        not r_ks and target_oem and r["canonical_oem"].strip().lower() == target_oem
                    ):
                        continue
                elif target_oem and r["canonical_oem"].strip().lower() != target_oem:
                    continue

                init_date = _str_to_date(r["recall_initiation_date"]) or _str_to_date(
                    r["event_date_initiated"]
                )
                precursor_count = 0
                first_precursor: date | None = None
                lead_months: float | None = None

                if init_date is not None:
                    eff_cutoff = (
                        min(init_date, as_of_date) if as_of_date is not None else init_date
                    )
                    p_clauses = ["e.leakage_flagged = 0", "e.date_received < ?"]
                    p_params: list[Any] = [eff_cutoff.isoformat()]
                    wm = self._get_watermark_unlocked(eff_cutoff)
                    if wm is not None:
                        p_clauses.append(
                            "(e.earliest_text_key IS NOT NULL AND e.earliest_text_key <= ?)"
                        )
                        p_params.append(wm)

                    if r_ks:
                        placeholders = ",".join("?" for _ in r_ks)
                        p_clauses.append(f"UPPER(e.pma_pmn_number) IN ({placeholders})")
                        p_params.extend(r_ks)
                    else:
                        p_clauses.append("e.product_code = ?")
                        p_params.append(r["product_code"])
                        if r["canonical_oem"]:
                            p_clauses.append("LOWER(e.canonical_oem) = ?")
                            p_params.append(r["canonical_oem"].strip().lower())

                    stat = self._conn.execute(
                        f"""
                        SELECT COUNT(*) AS cnt, MIN(e.date_received) AS first_dt
                        FROM maude_events e
                        WHERE {' AND '.join(p_clauses)}
                        """,
                        p_params,
                    ).fetchone()
                    if stat is not None:
                        precursor_count = int(stat["cnt"])
                        first_precursor = _str_to_date(stat["first_dt"])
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
        fts_query = _build_fts5_query(filters.query_text)
        if not fts_query:
            return []
        with self._lock:
            where_sql, params = self._build_filter_where(filters, alias="e")
            rows = self._conn.execute(
                f"""
                SELECT
                    e.mdr_report_key,
                    (-bm25(maude_events_fts, {_FTS_BM25_WEIGHTS_SQL})) AS score
                FROM maude_events_fts
                JOIN maude_events e ON e.mdr_report_key = maude_events_fts.mdr_report_key
                WHERE maude_events_fts MATCH ?
                  AND {where_sql}
                ORDER BY score DESC, e.date_received DESC
                LIMIT ?
                """,
                [fts_query, *params, limit],
            ).fetchall()
            return [(r[0], float(r[1])) for r in rows]

    def search_exact_code(
        self,
        filters: SearchFilters,
        code_tokens: Sequence[str],
        limit: int = 100,
    ) -> list[tuple[str, float]]:
        clean_tokens = _dedupe_clean_list([t.upper() for t in code_tokens if t.strip()])
        if not clean_tokens:
            return []
        with self._lock:
            where_sql, params = self._build_filter_where(filters, alias="e")
            placeholders = ",".join("?" for _ in clean_tokens)

            # Score 1: exact token matches in maude_code_tokens (weight 2.0 per matched token)
            token_rows = self._conn.execute(
                f"""
                SELECT e.mdr_report_key, COUNT(DISTINCT t.token_upper) * 2.0 AS score
                FROM maude_code_tokens t
                JOIN maude_events e ON e.mdr_report_key = t.mdr_report_key
                WHERE t.token_upper IN ({placeholders})
                  AND {where_sql}
                GROUP BY e.mdr_report_key
                ORDER BY score DESC, e.date_received DESC
                LIMIT ?
                """,
                [*clean_tokens, *params, limit],
            ).fetchall()
            scores: dict[str, float] = {r[0]: float(r[1]) for r in token_rows}

            # Score 2: case-insensitive substring fallback across codes/description/model/catalog
            if len(scores) < limit:
                sub_clauses = []
                sub_params: list[Any] = []
                for tok in clean_tokens:
                    low = tok.lower()
                    sub_clauses.append(
                        "(INSTR(LOWER(e.extracted_codes_text), ?) > 0 "
                        "OR INSTR(LOWER(e.earliest_description), ?) > 0 "
                        "OR INSTR(LOWER(e.model_number), ?) > 0 "
                        "OR INSTR(LOWER(e.catalog_number), ?) > 0)"
                    )
                    sub_params.extend([low, low, low, low])
                fallback_rows = self._conn.execute(
                    f"""
                    SELECT e.mdr_report_key
                    FROM maude_events e
                    WHERE ({' OR '.join(sub_clauses)})
                      AND {where_sql}
                    ORDER BY e.date_received DESC
                    LIMIT ?
                    """,
                    [*sub_params, *params, limit],
                ).fetchall()
                for r in fallback_rows:
                    key = r[0]
                    scores[key] = scores.get(key, 0.0) + 1.0

            ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
            return ranked[:limit]

    def search_dense(
        self,
        filters: SearchFilters,
        query_vector: Sequence[float],
        limit: int = 100,
        *,
        exact: bool = False,  # SQLite scores every matching row either way.
    ) -> list[tuple[str, float]]:
        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q.size == 0 or q_norm == 0.0:
            return []
        q = q / q_norm

        with self._lock:
            where_sql, params = self._build_filter_where(filters, alias="e")
            cand_rows = self._conn.execute(
                f"""
                SELECT e.mdr_report_key, e.earliest_description_sha256
                FROM maude_events e
                WHERE {where_sql}
                  AND e.earliest_description_sha256 != ''
                """,
                params,
            ).fetchall()
            if not cand_rows:
                return []

            sha_to_keys: dict[str, list[str]] = defaultdict(list)
            for r in cand_rows:
                sha_to_keys[r[1]].append(r[0])

            unique_shas = list(sha_to_keys.keys())
            emb_shas: list[str] = []
            emb_vecs: list[np.ndarray] = []

            chunk_size = 500
            for idx in range(0, len(unique_shas), chunk_size):
                chunk = unique_shas[idx : idx + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                emb_rows = self._conn.execute(
                    f"SELECT text_sha256, embedding, dim FROM text_embeddings "
                    f"WHERE text_sha256 IN ({placeholders})",
                    chunk,
                ).fetchall()
                for er in emb_rows:
                    raw = er[1]
                    if (
                        not isinstance(raw, (bytes, bytearray, memoryview))
                        or len(raw) != q.size * 4
                    ):
                        continue
                    vec = np.frombuffer(raw, dtype=np.float32)
                    if vec.size == q.size and bool(np.all(np.isfinite(vec))):
                        emb_shas.append(er[0])
                        emb_vecs.append(vec)

            if not emb_vecs:
                return []

            matrix = np.vstack(emb_vecs)
            norms = np.linalg.norm(matrix, axis=1)
            safe_norms = np.where(norms == 0.0, 1.0, norms)
            sims = (matrix @ q) / safe_norms

            scored: list[tuple[str, float]] = []
            for sha, sim in zip(emb_shas, sims.tolist(), strict=True):
                for mdr_key in sha_to_keys[sha]:
                    scored.append((mdr_key, float(sim)))

            scored.sort(key=lambda kv: (-kv[1], kv[0]))
            return scored[:limit]

    def fetch_events_by_keys(
        self,
        mdr_report_keys: Sequence[str],
    ) -> dict[str, MaudeEventRecord]:
        unique_keys = _dedupe_clean_list(mdr_report_keys)
        if not unique_keys:
            return {}
        with self._lock:
            out: dict[str, MaudeEventRecord] = {}
            problems_map = self._fetch_problems_map_unlocked(unique_keys)
            chunk_size = 500
            for idx in range(0, len(unique_keys), chunk_size):
                chunk = unique_keys[idx : idx + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"""
                    SELECT
                        mdr_report_key, report_number, date_received, date_of_event,
                        event_type, product_code, pma_pmn_number, raw_manufacturer,
                        canonical_oem, brand_name, generic_name, model_number,
                        catalog_number, lot_number, earliest_text_key,
                        earliest_description, earliest_description_sha256,
                        extracted_codes_json, leakage_flagged, content_sha256
                    FROM maude_events
                    WHERE mdr_report_key IN ({placeholders})
                      AND leakage_flagged = 0
                    """,
                    chunk,
                ).fetchall()
                for r in rows:
                    key = r["mdr_report_key"]
                    out[key] = self._row_to_maude_event(r, problems_map.get(key, []))
            return out

    # --- Evaluation helpers ---

    def get_eval_recalls(
        self,
        product_codes: Sequence[str] = ("FRN", "CBK", "OWB"),
    ) -> list[RecallEventRecord]:
        clean_codes = [c.strip().upper() for c in product_codes if c.strip()]
        with self._lock:
            if clean_codes:
                placeholders = ",".join("?" for _ in clean_codes)
                rows = self._conn.execute(
                    f"""
                    SELECT * FROM recall_events
                    WHERE product_code IN ({placeholders})
                    ORDER BY COALESCE(recall_initiation_date, event_date_initiated) ASC,
                             recall_number ASC
                    """,
                    clean_codes,
                ).fetchall()
            else:
                rows = self._conn.execute(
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
                    k_numbers=json.loads(r["k_numbers_json"] or "[]"),
                    firm_fei_number=r["firm_fei_number"],
                    recalling_firm=r["recalling_firm"],
                    canonical_oem=r["canonical_oem"],
                    reason_for_recall=r["reason_for_recall"],
                    root_cause_description=r["root_cause_description"],
                    event_date_initiated=_str_to_date(r["event_date_initiated"]),
                    recall_initiation_date=_str_to_date(r["recall_initiation_date"]),
                    report_date=_str_to_date(r["report_date"]),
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
            clauses.append("(link_type = 'res_event' AND normalized_id = ?)")
            params.append(res_event_number.strip().upper())

        clean_z = [z.strip().upper() for z in recall_numbers if z.strip()]
        if clean_z:
            placeholders = ",".join("?" for _ in clean_z)
            clauses.append(f"(link_type = 'z_number' AND normalized_id IN ({placeholders}))")
            params.extend(clean_z)

        if firm_fei_number.strip() and initiation_date is not None:
            start_dt = (initiation_date - timedelta(days=45)).isoformat()
            end_dt = (initiation_date + timedelta(days=45)).isoformat()
            clauses.append(
                "(link_type = 'cfr806_fei_date' AND fei_number = ? AND cr_date BETWEEN ? AND ?)"
            )
            params.extend([firm_fei_number.strip(), start_dt, end_dt])

        if not clauses:
            return set()

        with self._lock:
            rows = self._conn.execute(
                f"SELECT DISTINCT mdr_report_key FROM box_h9_links WHERE {' OR '.join(clauses)}",
                params,
            ).fetchall()
            return {r[0] for r in rows}

    def get_indexed_texts(self, limit: int | None = None) -> list[tuple[str, str]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT mdr_report_key, earliest_description
                FROM maude_events
                WHERE leakage_flagged = 0
                ORDER BY mdr_report_key ASC
                LIMIT ?
                """,
                (-1 if limit is None else limit,),
            ).fetchall()
            return [(r[0], r[1]) for r in rows]

    def count_events_by_quarantine(self) -> tuple[int, int]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) FILTER (WHERE leakage_flagged = 0),
                       COUNT(*) FILTER (WHERE leakage_flagged != 0)
                FROM maude_events
                """
            ).fetchone()
            return (row[0], row[1])

    def data_sha256(self) -> str:
        digest = hashlib.sha256()
        with self._lock:
            # `shadow` tables are FTS5 internals whose layout can change without a data change.
            tables = self._conn.execute(
                """
                SELECT name, type FROM pragma_table_list
                WHERE schema = 'main' AND type IN ('table', 'virtual')
                  AND name NOT LIKE 'sqlite_%'
                ORDER BY name
                """
            ).fetchall()
            for name, kind in tables:
                if name in FINGERPRINT_EXCLUDED_TABLES:
                    continue
                digest.update(f"{name}\n".encode())
                # Insertion order is data: G2 scores each report's first raw filing.
                scan = "" if kind == "virtual" else " NOT INDEXED"
                for row in self._conn.execute(f'SELECT * FROM "{name}"{scan}'):
                    digest.update(f"{tuple(row)!r}\n".encode())
        return digest.hexdigest()

    def get_oem_resolution_pairs(self) -> list[tuple[str, str, str]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT UPPER(e.pma_pmn_number), e.canonical_oem, f.canonical_oem
                FROM maude_events e
                JOIN fda_510k_clearances f ON UPPER(e.pma_pmn_number) = f.k_number
                WHERE e.pma_pmn_number != ''
                  AND e.canonical_oem != ''
                  AND f.canonical_oem != ''
                """
            ).fetchall()
            return [(r[0], r[1], r[2]) for r in rows]

    def get_first_maude_filings(self) -> list[tuple[str, dict[str, Any]]]:
        with self._lock:
            # rowid is the strict insertion order, so an earlier-timestamped concurrent
            # batch inserted later cannot overwrite the first-seen raw filing.
            rows = self._conn.execute(
                """
                SELECT s.mdr_report_key, json_object(
                           'pma_pmn_number', json_extract(s.raw_json, '$.pma_pmn_number'),
                           'manufacturer_name', json_extract(s.raw_json, '$.manufacturer_name'),
                           'device', json_extract(s.raw_json, '$.device')
                       )
                FROM maude_raw_snapshots s
                WHERE s.rowid = (
                    SELECT first.rowid
                    FROM maude_raw_snapshots first
                    WHERE first.mdr_report_key = s.mdr_report_key
                    ORDER BY first.rowid
                    LIMIT 1
                )
                ORDER BY s.mdr_report_key
                """
            ).fetchall()
            return [(r[0], json.loads(r[1])) for r in rows]

    def get_510k_oem_references(self) -> dict[str, tuple[str, str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT k_number, applicant, canonical_oem FROM fda_510k_clearances"
            ).fetchall()
            return {r[0]: (r[1], r[2]) for r in rows}

    def save_eval_run(self, report: EvalReport) -> None:
        summary = {
            "passed_all_gates": report.passed_all_gates,
            "gates": {g.gate_id: g.passed for g in report.gates},
            "ablations": report.ablations,
        }
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO eval_runs (
                    run_id, created_at, git_sha, backend, passed_all_gates,
                    summary_json, report_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (run_id) DO UPDATE SET
                    created_at = excluded.created_at,
                    git_sha = excluded.git_sha,
                    backend = excluded.backend,
                    passed_all_gates = excluded.passed_all_gates,
                    summary_json = excluded.summary_json,
                    report_json = excluded.report_json
                """,
                (
                    report.run_id,
                    report.created_at.isoformat(),
                    report.git_sha,
                    report.backend,
                    1 if report.passed_all_gates else 0,
                    json.dumps(summary, separators=(",", ":")),
                    report.model_dump_json(),
                ),
            )
            self._conn.commit()

    def get_latest_eval_run(self) -> EvalReport | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT report_json FROM eval_runs ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            return EvalReport.model_validate_json(row[0])

    # --- Usage telemetry ---

    def log_usage_event(self, ev: UsageEventCreate) -> str:
        event_id = uuid.uuid4().hex
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO usage_events (
                    event_id, created_at, invite_code, event_type, query_text,
                    filters_json, result_ids_json, clicked_id, feedback_mdr_key, feedback_vote
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    now,
                    ev.invite_code,
                    ev.event_type,
                    ev.query_text,
                    json.dumps(ev.filters, separators=(",", ":")),
                    json.dumps(ev.result_ids, separators=(",", ":")),
                    ev.clicked_id,
                    ev.feedback_mdr_key,
                    ev.feedback_vote,
                ),
            )
            self._conn.commit()
        return event_id

    def get_usage_summary(self) -> dict[str, Any]:
        with self._lock:
            type_rows = self._conn.execute(
                "SELECT event_type, COUNT(*) FROM usage_events GROUP BY event_type"
            ).fetchall()
            vote_rows = self._conn.execute(
                """
                SELECT feedback_vote, COUNT(*)
                FROM usage_events
                WHERE feedback_vote IS NOT NULL
                GROUP BY feedback_vote
                """
            ).fetchall()
            total_row = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt,
                       COUNT(DISTINCT COALESCE(TRIM(invite_code), '')) AS unique_sessions
                FROM usage_events
                """
            ).fetchone()
            return {
                "total_events": int(total_row[0]) if total_row else 0,
                "unique_sessions": int(total_row[1]) if total_row else 0,
                "by_event_type": {r[0]: int(r[1]) for r in type_rows},
                "feedback_votes": {r[0]: int(r[1]) for r in vote_rows},
            }
