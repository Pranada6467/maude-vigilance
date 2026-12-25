"""ParadeDB backend: PostgreSQL with `pg_search` for keywords and `pgvector` for vectors."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from revamp.db.lexical import LEXICAL_FIELD_WEIGHTS, query_terms
from revamp.db.repository import (
    FINGERPRINT_EXCLUDED_TABLES,
    Repository,
    Row,
    Scores,
    Session,
    chunks,
    escape_like,
    one_of,
    unique,
)
from revamp.db.shared import rank_scores
from revamp.ingest.codes import code_pattern
from revamp.models import SearchFilters

# One boosted `|||` match per searchable field; each takes the query text as its parameter.
_BM25_MATCH_SQL = " OR ".join(
    f"e.{column} ||| ?::pdb.boost({weight})" for column, weight in LEXICAL_FIELD_WEIGHTS
)
_DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[3] / "db" / "migrations" / "001_schema.sql"


def _strip_nuls(value: Any) -> Any:
    """Postgres rejects NULs in both text and nested JSONB strings."""
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [_strip_nuls(item) for item in value]
    if isinstance(value, dict):
        return {_strip_nuls(k): _strip_nuls(v) for k, v in value.items()}
    return value


def _to_postgres(value: Any) -> Any:
    value = _strip_nuls(value)
    return Jsonb(value) if isinstance(value, (list, dict)) else value


def _placeholders(query: str) -> str:
    return query.replace("%", "%%").replace("?", "%s")


class _PostgresSession:
    def __init__(self, conn: psycopg.Connection[Any]) -> None:
        self._conn = conn

    def rows(self, sql: str, params: Sequence[Any] = ()) -> list[Row]:
        return self._conn.execute(
            _placeholders(sql), [_to_postgres(value) for value in params]
        ).fetchall()

    def write(self, sql: str, rows: Iterable[Sequence[Any]]) -> None:
        with self._conn.cursor() as cursor:
            cursor.executemany(
                _placeholders(sql), [[_to_postgres(value) for value in row] for row in rows]
            )


def _format_pgvector(vec: Sequence[float]) -> str:
    """Format a float vector as a canonical pgvector text literal (`[v1,v2,...]`)."""
    return "[" + ",".join(f"{float(x):.8g}" for x in vec) + "]"


class PostgresRepository(Repository):
    """A pool of connections to ParadeDB."""

    def __init__(
        self,
        dsn: str,
        schema_path: Path | None = None,
        min_pool_size: int = 1,
        max_pool_size: int = 10,
    ) -> None:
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

    @contextmanager
    def _session(self) -> Iterator[Session]:
        with self._pool.connection() as conn:  # The pool commits, or rolls back on an error.
            yield _PostgresSession(conn)

    def _column(self, name: str) -> str:
        return name

    def _index_text(self, session: Session, events: Sequence[Row]) -> None:
        """Do nothing: `pg_search` keeps its index in step with the table."""

    def upsert_embeddings(
        self,
        rows: Mapping[str, Sequence[float]],
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> int:
        now = datetime.now(UTC)
        with self._session() as session:
            return self._upsert(
                session,
                "text_embeddings",
                ["text_sha256"],
                [
                    {
                        "text_sha256": sha,
                        "model_name": model_name,
                        "embedding": _format_pgvector(vector),
                        "created_at": now,
                    }
                    for sha, vector in rows.items()
                ],
            )

    def get_usable_embedding_hashes(self, text_sha256s: Sequence[str], dim: int) -> set[str]:
        usable: set[str] = set()
        with self._session() as session:
            for hashes in chunks(unique(text_sha256s)):
                usable.update(
                    row["text_sha256"]
                    for row in session.rows(
                        "SELECT text_sha256 FROM text_embeddings "
                        f"WHERE {one_of('text_sha256', hashes)} "
                        "AND vector_dims(embedding) = ? AND vector_norm(embedding) > 0",
                        [*hashes, dim],
                    )
                )
        return usable

    def get_embeddings(self, text_sha256s: Sequence[str], dim: int) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        with self._session() as session:
            for hashes in chunks(unique(text_sha256s)):
                for row in session.rows(
                    "SELECT text_sha256, embedding::text AS embedding FROM text_embeddings "
                    f"WHERE {one_of('text_sha256', hashes)} "
                    "AND vector_dims(embedding) = ? AND vector_norm(embedding) > 0",
                    [*hashes, dim],
                ):
                    vector = np.array(json.loads(row["embedding"]), dtype=np.float32)
                    found[row["text_sha256"]] = vector / np.linalg.norm(vector)
        return found

    def search_bm25(self, filters: SearchFilters, limit: int = 100) -> Scores:
        query = " ".join(query_terms(filters.query_text))
        if not query:
            return []
        with self._session() as session:
            where, params = self._matching(session, filters)
            rows = session.rows(
                f"""
                SELECT e.mdr_report_key, pdb.score(e.mdr_report_key) AS score
                FROM maude_events e
                WHERE ({_BM25_MATCH_SQL})
                  AND {where}
                ORDER BY score DESC, e.mdr_report_key ASC
                LIMIT ?
                """,
                [*[query] * len(LEXICAL_FIELD_WEIGHTS), *params, limit],
            )
        return rank_scores(((row["mdr_report_key"], row["score"]) for row in rows), limit)

    def _code_match(self, codes: Sequence[str]) -> tuple[str, list[Any], str, list[Any]]:
        fields = ("extracted_codes_text", "earliest_description", "model_number", "catalog_number")
        columns = ", ".join(f"e.{field}" for field in fields)
        # ILIKE can use the trigram indexes. The pattern then applies the whole-code rule.
        contains = " OR ".join(f"e.{field} ILIKE ? ESCAPE '\\'" for _ in codes for field in fields)
        return (
            " + ".join(f"(concat_ws(E'\\n', {columns}) ~* ?)::int" for _ in codes),
            [code_pattern(code) for code in codes],
            f"({contains})",
            [f"%{escape_like(code)}%" for code in codes for _ in fields],
        )

    def search_dense(
        self,
        filters: SearchFilters,
        query_vector: Sequence[float],
        limit: int = 100,
        *,
        exact: bool = False,
    ) -> Scores:
        if not any(query_vector):
            return []
        vector = _format_pgvector(query_vector)
        # HNSW filters after collecting `hnsw.ef_search` neighbors, so it can miss matching rows.
        # It only serves a bare `<=>` ordering; adding 0 rules it out whatever the planner prefers.
        order_by = (
            "(te.embedding <=> ?::vector) + 0 ASC, e.mdr_report_key ASC"
            if exact
            else "te.embedding <=> ?::vector ASC"
        )
        with self._session() as session:
            where, params = self._matching(session, filters)
            rows = session.rows(
                f"""
                SELECT e.mdr_report_key, (1.0 - (te.embedding <=> ?::vector)) AS score
                FROM maude_events e
                JOIN text_embeddings te ON te.text_sha256 = e.earliest_description_sha256
                WHERE {where} AND vector_norm(te.embedding) > 0
                ORDER BY {order_by}
                LIMIT ?
                """,
                [vector, *params, vector, limit],
            )
        return rank_scores(((row["mdr_report_key"], row["score"]) for row in rows), limit)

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
