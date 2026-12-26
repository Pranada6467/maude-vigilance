"""SQLite backend: FTS5 for keywords and NumPy for vectors, so nothing needs to be installed."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from revamp.db.lexical import LEXICAL_FIELD_WEIGHTS, query_terms
from revamp.db.repository import (
    FINGERPRINT_EXCLUDED_TABLES,
    Repository,
    Row,
    Scores,
    Session,
    chunks,
    unique,
)
from revamp.db.shared import rank_scores
from revamp.ingest.codes import count_codes
from revamp.models import SearchFilters

# `bm25()` takes one weight per FTS5 column by position, and UNINDEXED columns count. Column 0 is
# `mdr_report_key UNINDEXED`, so it needs its own 0.0; without it every weight shifts one column.
_FTS_BM25_WEIGHTS_SQL = ", ".join(
    str(weight) for weight in (0.0, *(weight for _, weight in LEXICAL_FIELD_WEIGHTS))
)
_FTS_SCORE_SQL = f"ROUND(-bm25(maude_events_fts, {_FTS_BM25_WEIGHTS_SQL}), 6)"
_FTS_COLUMNS = ("mdr_report_key", *(column for column, _ in LEXICAL_FIELD_WEIGHTS))
# A search that matches no more reports than this reads them all to rank them by meaning.
_FEW_REPORTS = 50_000
# Otherwise it goes through the narratives best first, starting with this many.
_FIRST_NARRATIVES = 100
# A keyword search looks up this many times the reports it was asked for before it tries them all.
_KEYWORD_DEPTH = 10
# A code search checks this many reports at a time.
_CODE_CHECKS = 1000
# Stored as text in a column whose name carries this suffix.
_JSON_SUFFIX = "_json"
_JSON_COLUMNS = frozenset(
    {
        "metadata",
        "brand_names",
        "model_numbers",
        "catalog_numbers",
        "oem_aliases",
        "provenance",
        "k_numbers",
        "extracted_codes",
        "quarantined_remedial_action",
        "filters",
        "result_ids",
        "summary",
        "report",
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
-- Everything a device page filters, groups or counts by, for the reports a reader may see. In the
-- table itself, long narratives and the many hidden reports are in the way.
CREATE INDEX IF NOT EXISTS idx_maude_events_visible ON maude_events (
    product_code, date_received, earliest_text_key, canonical_oem, raw_manufacturer, brand_name,
    model_number, catalog_number, pma_pmn_number, event_type, mdr_report_key,
    earliest_description_sha256, leakage_flagged
) WHERE leakage_flagged = FALSE;
-- The same for a manufacturer, with only what a search reads.
CREATE INDEX IF NOT EXISTS idx_maude_events_visible_oem ON maude_events (
    canonical_oem, date_received, mdr_report_key, earliest_description_sha256, leakage_flagged
) WHERE leakage_flagged = FALSE;

CREATE VIRTUAL TABLE IF NOT EXISTS maude_events_fts USING fts5(
    mdr_report_key UNINDEXED,
    earliest_description,
    extracted_codes_text,
    canonical_oem,
    model_number,
    catalog_number,
    tokenize = 'unicode61'
);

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

CREATE TABLE IF NOT EXISTS data_revision (
    id INTEGER PRIMARY KEY,
    revision INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS data_summary (
    id INTEGER PRIMARY KEY,
    revision INTEGER NOT NULL,
    fingerprint TEXT NOT NULL,
    searchable INTEGER NOT NULL,
    hidden INTEGER NOT NULL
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


def _to_sqlite(value: Any) -> Any:
    if isinstance(value, date):  # Includes datetime.
        return value.isoformat()
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(",", ":"))
    return value


class _SqliteSession:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def rows(self, sql: str, params: Sequence[Any] = ()) -> list[Row]:
        cursor = self._conn.execute(sql, [_to_sqlite(value) for value in params])
        columns = [column[0] for column in cursor.description]
        names = [name.removesuffix(_JSON_SUFFIX) for name in columns]
        encoded = {i for i, name in enumerate(columns) if name.endswith(_JSON_SUFFIX)}
        return [
            {
                name: json.loads(value) if i in encoded and value else value
                for i, (name, value) in enumerate(zip(names, row, strict=True))
            }
            for row in cursor
        ]

    def write(self, sql: str, rows: Iterable[Sequence[Any]]) -> None:
        self._conn.executemany(sql, ([_to_sqlite(value) for value in row] for row in rows))


def _has_code(code: str, *fields: str | None) -> int:
    return count_codes([field for field in fields if field], [code])


@dataclass(frozen=True, slots=True)
class _VectorIndex:
    """The unit vector of each distinct narrative, one matrix row each, kept in memory.

    Copies of a narrative share its vector, so this grows with what reports say, not with how many
    there are: about 1.5 KB for each narrative.
    """

    revision: int
    dim: int
    hashes: list[str]
    position: dict[str, int]
    matrix: np.ndarray

    @classmethod
    def load(cls, conn: sqlite3.Connection, revision: int, dim: int) -> _VectorIndex:
        size = (dim * 4,)
        [count] = conn.execute(
            "SELECT COUNT(*) FROM text_embeddings WHERE LENGTH(embedding) = ?", size
        ).fetchone()
        matrix = np.empty((count, dim), dtype=np.float32)
        hashes: list[str] = []
        stored = conn.execute(
            "SELECT text_sha256, embedding FROM text_embeddings WHERE LENGTH(embedding) = ?", size
        )
        while rows := stored.fetchmany(10_000):
            vectors = np.frombuffer(b"".join([blob for _, blob in rows]), dtype=np.float32)
            vectors = vectors.reshape(-1, dim)
            norms = np.sqrt(np.array([vector.dot(vector) for vector in vectors]))
            usable = np.isfinite(norms) & (norms > 0.0)
            start = len(hashes)
            hashes += [sha for (sha, _), use in zip(rows, usable, strict=True) if use]
            matrix[start : len(hashes)] = vectors[usable] / norms[usable, None]
        position = {sha: i for i, sha in enumerate(hashes)}
        return cls(revision, dim, hashes, position, matrix[: len(hashes)])


class SQLiteRepository(Repository):
    """One connection behind a lock, shared by every thread.

    A database file has a second connection for keyword search, so it can run beside the rest.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._vector_index: _VectorIndex | None = None
        self._vector_lock = threading.Lock()
        self._conn = self._connect()
        self._keyword_lock, self._keyword_conn = self._lock, self._conn
        if self._db_path != ":memory:":
            self._keyword_lock, self._keyword_conn = threading.RLock(), self._connect()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.create_function("has_code", -1, _has_code, deterministic=True)
        conn.execute("PRAGMA foreign_keys = ON;")
        if self._db_path != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            # Up to 256 MB of cache, and the file read as memory. A search of the full database
            # reads thousands of pages, and on a cloud host each separate read is slow.
            conn.execute("PRAGMA cache_size = -262144;")
            conn.execute(f"PRAGMA mmap_size = {8 << 30};")
            conn.execute("PRAGMA temp_store = MEMORY;")
        return conn

    def backend_name(self) -> str:
        return "sqlite"

    def init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_SQLITE_SCHEMA_SQL)

    def refresh_statistics(self) -> None:
        # Without these, a search with a cutoff date picks an index that reads most of the table.
        with self._lock, self._conn:
            self._conn.execute("ANALYZE")

    def close(self) -> None:
        with self._keyword_lock:
            self._keyword_conn.close()
        with self._lock:
            self._conn.close()

    @contextmanager
    def _session(self) -> Iterator[Session]:
        with self._lock, self._conn:  # The connection commits, or rolls back on an error.
            yield _SqliteSession(self._conn)

    @contextmanager
    def _keyword_session(self) -> Iterator[Session]:
        """A session that only reads. It sees everything committed before it began."""
        with self._keyword_lock, self._keyword_conn:
            yield _SqliteSession(self._keyword_conn)

    def _column(self, name: str) -> str:
        return name + _JSON_SUFFIX if name in _JSON_COLUMNS else name

    def _index_text(self, session: Session, events: Sequence[Row]) -> None:
        # FTS5 cannot look a report up by key, so each DELETE reads the whole index. One statement
        # per batch keeps loading linear in the number of reports.
        session.write(
            "DELETE FROM maude_events_fts "
            "WHERE mdr_report_key IN (SELECT value FROM json_each(?))",
            [([event["mdr_report_key"] for event in events],)],
        )
        session.write(
            f"INSERT INTO maude_events_fts ({', '.join(_FTS_COLUMNS)}) "
            f"VALUES ({', '.join('?' for _ in _FTS_COLUMNS)})",
            [
                tuple(event[column] for column in _FTS_COLUMNS)
                for event in events
                if not event["leakage_flagged"]
            ],
        )

    def upsert_embeddings(
        self,
        rows: Mapping[str, Sequence[float]],
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> int:
        now = datetime.now(UTC)
        vectors = {sha: np.asarray(vector, dtype=np.float32) for sha, vector in rows.items()}
        with self._session() as session:
            return self._upsert(
                session,
                "text_embeddings",
                ["text_sha256"],
                [
                    {
                        "text_sha256": sha,
                        "model_name": model_name,
                        "embedding": vector.tobytes(),
                        "dim": vector.size,
                        "created_at": now,
                    }
                    for sha, vector in vectors.items()
                ],
            )

    def _vectors(self, dim: int) -> _VectorIndex:
        """Return every usable stored embedding, read once and again only after the data changed.

        Call it inside a session, so that the vectors and the reports are of the same moment.
        """
        row = self._conn.execute("SELECT revision FROM data_revision").fetchone()
        revision = row[0] if row else 0
        index = self._vector_index
        if index is None or (index.revision, index.dim) != (revision, dim):
            index = self._vector_index = _VectorIndex.load(self._conn, revision, dim)
        return index

    def _load_vectors_ahead(self, dim: int) -> None:
        """Read the vectors of a large database without holding up everyone else.

        `_vectors` still checks them inside the session, and reads them again if data changed.
        """
        if self._db_path == ":memory:":
            return
        with self._vector_lock:
            revision = self.data_version()
            index = self._vector_index
            if index is None or (index.revision, index.dim) != (revision, dim):
                conn = self._connect()
                try:
                    self._vector_index = _VectorIndex.load(conn, revision, dim)
                finally:
                    conn.close()

    def get_usable_embedding_hashes(self, text_sha256s: Sequence[str], dim: int) -> set[str]:
        with self._session():
            return set(text_sha256s) & self._vectors(dim).position.keys()

    def get_embeddings(self, text_sha256s: Sequence[str], dim: int) -> dict[str, np.ndarray]:
        with self._session():
            index = self._vectors(dim)
            return {
                sha: index.matrix[index.position[sha]]
                for sha in unique(text_sha256s)
                if sha in index.position
            }

    def search_bm25(self, filters: SearchFilters, limit: int = 100) -> Scores:
        terms = query_terms(filters.query_text)
        if not terms:
            return []
        match = " OR ".join(f'"{term}"' for term in terms)
        with self._keyword_session() as session:
            where, params = self._matching(session, filters)
            rows = self._best_keyword_matches(session, match, where, params, limit)
            if rows is None:
                rows = session.rows(
                    f"""
                    -- Not a join, which would read the whole record of every match from disk.
                    SELECT mdr_report_key, {_FTS_SCORE_SQL} AS score
                    FROM maude_events_fts
                    WHERE maude_events_fts MATCH ?
                      AND mdr_report_key IN (
                          SELECT e.mdr_report_key FROM maude_events e WHERE {where}
                      )
                    ORDER BY score DESC, mdr_report_key ASC
                    LIMIT ?
                    """,
                    [match, *params, limit],
                )
        return rank_scores(((row["mdr_report_key"], row["score"]) for row in rows), limit)

    @staticmethod
    def _best_keyword_matches(
        session: Session, match: str, where: str, params: Sequence[Any], limit: int
    ) -> list[Row] | None:
        """Look up only the best matches, or return None if too few of them pass the filters.

        A long query matches a third of all reports, and looking each one up takes longer than
        ranking them.
        """
        [[in_scope, everything]] = [
            row.values()
            for row in session.rows(
                f"SELECT (SELECT COUNT(*) FROM maude_events e WHERE {where}) AS in_scope, "
                "(SELECT COUNT(*) FROM maude_events WHERE leakage_flagged = FALSE) AS everything",
                params,
            )
        ]
        if in_scope * _KEYWORD_DEPTH < everything:  # Too few of the best would be in scope.
            return None
        depth = limit * _KEYWORD_DEPTH
        best = session.rows(
            f"SELECT rowid AS id, {_FTS_SCORE_SQL} AS score FROM maude_events_fts "
            "WHERE maude_events_fts MATCH ? ORDER BY score DESC LIMIT ?",
            [match, depth + 1],
        )
        complete = len(best) <= depth
        if not complete:  # More reports may share the last score, so leave that score out.
            best = [row for row in best if row["score"] > best[-1]["score"]]
        scores = {row["id"]: row["score"] for row in best}
        rows = session.rows(
            "SELECT e.mdr_report_key, f.rowid AS id FROM maude_events_fts f "
            "JOIN maude_events e ON e.mdr_report_key = f.mdr_report_key "
            f"WHERE f.rowid IN (SELECT value FROM json_each(?)) AND {where}",
            [list(scores), *params],
        )
        if not complete and len(rows) < limit:
            return None
        return [{**row, "score": scores[row["id"]]} for row in rows]

    def _code_rows(
        self,
        session: Session,
        codes: Sequence[str],
        where: str,
        params: Sequence[Any],
        limit: int,
    ) -> list[Row]:
        """Check reports newest first, and stop once `limit` of them contain every code.

        One code can be in most reports, and checking a report reads its whole record from disk.
        """
        count, count_params, may_match, may_match_params = self._code_match(codes)
        # Each + steers SQLite away from an index that would send it to the table for every report.
        newest = session.rows(
            f"SELECT e.mdr_report_key FROM maude_events e WHERE {may_match} AND {where} "
            "ORDER BY +e.date_received DESC, e.mdr_report_key",
            [*may_match_params, *params],
        )
        found: list[Row] = []
        complete = 0
        for keys in chunks([row["mdr_report_key"] for row in newest], _CODE_CHECKS):
            scores = {
                row["mdr_report_key"]: row["score"]
                for row in session.rows(
                    f"SELECT e.mdr_report_key, {count} AS score FROM maude_events e "
                    "WHERE e.mdr_report_key IN (SELECT value FROM json_each(?))",
                    [*count_params, keys],
                )
            }
            found += [{"mdr_report_key": key, "score": scores[key]} for key in keys if scores[key]]
            complete += sum(score == len(codes) for score in scores.values())
            if complete >= limit:
                break
        return sorted(found, key=lambda row: -row["score"])[:limit]  # Stable, so newest first.

    def _code_match(self, codes: Sequence[str]) -> tuple[str, list[Any], str, list[Any]]:
        columns = "e.extracted_codes_text, e.earliest_description, e.model_number, e.catalog_number"
        # The keyword index splits text where a code may start or end, so it finds every candidate.
        phrases = [" ".join(re.findall(r"[^\W_]+", code)) for code in codes]
        if not all(phrases):
            return " + ".join(f"has_code(?, {columns})" for _ in codes), [*codes], "1 = 1", []
        return (
            " + ".join(f"has_code(?, {columns})" for _ in codes),
            [*codes],
            "+e.mdr_report_key IN "
            "(SELECT mdr_report_key FROM maude_events_fts WHERE maude_events_fts MATCH ?)",
            [" OR ".join(f'"{phrase}"' for phrase in phrases)],
        )

    def search_dense(
        self,
        filters: SearchFilters,
        query_vector: Sequence[float],
        limit: int = 100,
        *,
        exact: bool = False,  # SQLite always returns the true best.
    ) -> Scores:
        query = np.asarray(query_vector, dtype=np.float32)
        norm = float(np.linalg.norm(query))
        if norm == 0.0:
            return []
        self._load_vectors_ahead(query.size)
        with self._session() as session:
            where, params = self._matching(session, filters)
            index = self._vectors(query.size)
            similarities = index.matrix @ (query / norm)
            select = (
                "SELECT e.mdr_report_key, e.earliest_description_sha256 AS sha "
                f"FROM maude_events e WHERE {where}"
            )
            rows = session.rows(f"{select} LIMIT ?", [*params, _FEW_REPORTS + 1])
            if len(rows) > _FEW_REPORTS:
                rows = self._most_similar(session, select, params, index, similarities, limit)
        return rank_scores(
            (
                (row["mdr_report_key"], similarities[index.position[row["sha"]]])
                for row in rows
                if row["sha"] in index.position
            ),
            limit,
        )

    @staticmethod
    def _most_similar(
        session: Session,
        select: str,
        params: Sequence[Any],
        index: _VectorIndex,
        similarities: np.ndarray,
        limit: int,
    ) -> list[Row]:
        """Return the reports of the most similar narratives, at least the best `limit` of them.

        Reading every matching report to rank it would take most of a search. Going through the
        narratives best first finds the same reports and can stop early.
        """
        order = np.argsort(-similarities, kind="stable")
        rows: list[Row] = []
        start, size = 0, max(limit, _FIRST_NARRATIVES)
        while start < len(order):
            stop = min(start + size, len(order))
            # Scores are compared to six decimals, so narratives that tie at the edge belong too.
            edge = similarities[order[stop - 1]] - 2e-6
            stop = max(stop, int(np.searchsorted(-similarities[order], -edge, side="right")))
            hashes = [index.hashes[i] for i in order[start:stop]]
            rows += session.rows(
                f"{select} AND e.earliest_description_sha256 IN (SELECT value FROM json_each(?))",
                [*params, hashes],
            )
            if len(rows) >= limit:
                break
            start, size = stop, size * 4
        return rows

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
