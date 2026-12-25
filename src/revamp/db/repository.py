"""The data store: every rule and query that SQLite and ParadeDB share, written once.

A backend supplies a connection, full-text and vector search, and little else. Queries here use `?`
for parameters and stay inside the SQL that both engines read the same way.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from typing import Any, NamedTuple, Protocol

import numpy as np

from revamp.db.shared import RecallScope, build_timeline, match_linked_recalls
from revamp.ingest.entity_resolution import canonicalize_oem_name, normalize_alias_key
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

# Written by evaluations and pilot usage rather than by ingestion, or only counts the writes.
FINGERPRINT_EXCLUDED_TABLES: tuple[str, ...] = (
    "eval_runs", "usage_events", "data_revision", "data_summary",
)
# The source of an ingestion run that loaded every FDA report of the years in its metadata.
COMPLETE_SOURCE = "fda_maude:complete"
# A Box H9 field that names only a firm and a date is linked to that firm's recalls this close by.
H9_WINDOW = timedelta(days=45)

# The columns a reader may see. The quarantined ones are not here, so no query can return them.
_EVENT_COLUMNS = (
    "mdr_report_key", "report_number", "date_received", "date_of_event", "event_type",
    "product_code", "pma_pmn_number", "raw_manufacturer", "canonical_oem", "brand_name",
    "generic_name", "model_number", "catalog_number", "lot_number", "earliest_text_key",
    "earliest_description", "earliest_description_sha256", "extracted_codes", "content_sha256",
)
# FDA's files also hold trademark signs as a stray "¿".
_MARKS_RE = re.compile("[®™©¿]")

Row = Mapping[str, Any]


class DataSummary(NamedTuple):
    """What a visitor should know about the stored reports."""

    fingerprint: str
    searchable: int
    hidden: int


Scores = list[tuple[str, float]]


class Session(Protocol):
    """One transaction. It commits when its block ends and rolls back if the block raises."""

    def rows(self, sql: str, params: Sequence[Any] = ()) -> list[Row]:
        """Run a query. JSON columns come back decoded, under the same names on both backends."""
        ...

    def write(self, sql: str, rows: Iterable[Sequence[Any]]) -> None:
        """Run a statement once per row. Lists and dicts are stored as JSON."""
        ...


def clean(text: str | None) -> str:
    """Strip whitespace and the NUL bytes that PostgreSQL rejects."""
    return (text or "").replace("\x00", "").strip()


def unique(values: Iterable[str]) -> list[str]:
    """Drop blanks and repeats, keeping the first of each."""
    return list(dict.fromkeys(value for raw in values if (value := raw.strip())))


def escape_like(text: str) -> str:
    """Escape the wildcards of a LIKE pattern, so user text only ever matches literally."""
    return clean(text).lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


# Words that end a firm's name without telling it apart.
_LEGAL_FORMS = frozenset(
    {"ag", "co", "company", "corp", "corporation", "gmbh", "inc", "kgaa", "llc", "ltd"}
)


def _alias_key(text: str) -> str:
    return normalize_alias_key(_MARKS_RE.sub(" ", clean(text)))


def _plain(text: str) -> str:
    """Return a name without case, signs or hyphens, so "CADD®-Solis" is "cadd solis"."""
    text = _MARKS_RE.sub("", unicodedata.normalize("NFC", text)).casefold()
    return " ".join(text.replace("-", " ").split())


# For stored names only, so what a visitor types is never kept.
_stored_plain = lru_cache(maxsize=50_000)(_plain)


# What two spellings of one part number may differ by, once `_plain` has turned hyphens into spaces.
# A dot is not listed, because "3.5" is not "35".
_NUMBER_GAPS_RE = re.compile("[ _\u2010-\u2015\u2212]")
_NUMBER_COLUMNS = ("model_number", "catalog_number")
_NAME_COLUMNS = ("canonical_oem", "brand_name", "raw_manufacturer", *_NUMBER_COLUMNS)


def _firm(text: str) -> str:
    """Return a firm's name without its legal form: "Hamilton Medical AG" is Hamilton Medical."""
    return " ".join(word for word in _alias_key(text).split() if word not in _LEGAL_FORMS)


def one_of(column: str, values: Sequence[Any]) -> str:
    return f"{column} IN ({', '.join('?' for _ in values)})"


def chunks(values: Sequence[str], size: int = 500) -> Iterator[Sequence[str]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


class NameScope(NamedTuple):
    """What a typed device or company name stands for in every view."""

    text: str
    is_manufacturer: bool = False
    filed_as: list[str] = []


class Repository(ABC):
    """Everything the application reads and writes.

    `_visible` decides which reports exist for a reader, and every read goes through it. It hides
    quarantined reports and, when a cutoff date is given, those that were not on file by then.
    """

    # The distinct stored names, by the columns they come from, and the revision they were read at.
    _names_read: tuple[int, dict[tuple[str, ...], list[Row]]] = (-1, {})

    # --- What a backend supplies ---

    @abstractmethod
    def backend_name(self) -> str:
        """Return `'postgres'` or `'sqlite'`."""

    @abstractmethod
    def init_schema(self) -> None:
        """Create tables and indexes that do not exist yet."""

    @abstractmethod
    def close(self) -> None:
        """Release open database connections."""

    @abstractmethod
    def _session(self) -> AbstractContextManager[Session]:
        """Open a transaction. Sessions must not be nested."""

    @abstractmethod
    def _column(self, name: str) -> str:
        """Return the stored name of a column. SQLite marks JSON columns with a suffix."""

    @abstractmethod
    def upsert_embeddings(
        self,
        rows: Mapping[str, Sequence[float]],
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> int:
        """Store embeddings by the hash of their text."""

    @abstractmethod
    def get_usable_embedding_hashes(self, text_sha256s: Sequence[str], dim: int) -> set[str]:
        """Return the hashes whose stored embedding is finite, nonzero, and `dim`-dimensional."""

    @abstractmethod
    def get_embeddings(self, text_sha256s: Sequence[str], dim: int) -> dict[str, np.ndarray]:
        """Return the usable embeddings, scaled to unit length, by the hash of their text."""

    @abstractmethod
    def search_bm25(self, filters: SearchFilters, limit: int = 100) -> Scores:
        """Rank visible reports by keyword relevance."""

    @abstractmethod
    def search_dense(
        self,
        filters: SearchFilters,
        query_vector: Sequence[float],
        limit: int = 100,
        *,
        exact: bool = False,
    ) -> Scores:
        """Rank visible reports by cosine similarity.

        An approximate index may return fewer than `limit` matching rows. `exact=True` forbids
        that: every matching row is scored.
        """

    @abstractmethod
    def _code_match(self, codes: Sequence[str]) -> tuple[str, list[Any], str, list[Any]]:
        """Return SQL that counts the `codes` in report `e`, and a cheap test that some may match.

        Each comes with its parameters. The count follows `revamp.ingest.codes.count_codes`.
        """

    @abstractmethod
    def data_sha256(self) -> str:
        """Fingerprint every stored row except `FINGERPRINT_EXCLUDED_TABLES`.

        Saving an evaluation or logging usage leaves it unchanged, so it can be recomputed later to
        check that a report describes this database. It is not the database file's own hash, and
        the same data hashes differently on SQLite and PostgreSQL.
        """

    def data_version(self) -> int:
        """Return how often fingerprinted data was written, a cheap sign that it may differ."""
        with self._session() as session:
            return self._revision(session)

    def data_summary(self) -> DataSummary:
        """Return the fingerprint and report counts, from the saved copy if no data changed since.

        Working them out reads every row, about half a minute at 1.6 million reports. Like
        `data_version`, the saved copy does not see edits made around this class.
        """
        version = self.data_version()
        with self._session() as session:
            saved = session.rows(
                "SELECT fingerprint, searchable, hidden FROM data_summary WHERE revision = ?",
                [version],
            )
        if saved:
            return DataSummary(**saved[0])
        # Data written from here on raises the revision, so this copy is then not used.
        summary = DataSummary(self.data_sha256(), *self.count_events_by_quarantine())
        with self._session() as session:
            row = {"id": 1, "revision": version, **summary._asdict()}
            self._upsert(session, "data_summary", ["id"], [row])
        return summary

    def complete_years(self) -> tuple[int, int] | None:
        """Return the first and last year of which every FDA report is stored, if any."""
        with self._session() as session:
            runs = session.rows(
                f"SELECT {self._column('metadata')} FROM ingest_runs "
                "WHERE source = ? AND status = ? ORDER BY finished_at DESC LIMIT 1",
                [COMPLETE_SOURCE, "completed"],
            )
        if not runs:
            return None
        first, last = runs[0]["metadata"]["years"]
        return first, last

    @staticmethod
    def _revision(session: Session) -> int:
        rows = session.rows("SELECT revision FROM data_revision")
        return rows[0]["revision"] if rows else 0

    @abstractmethod
    def get_first_maude_filings(self) -> list[tuple[str, dict[str, Any]]]:
        """Return `(mdr_report_key, filing)` from each report's first inserted raw snapshot.

        `filing` holds `pma_pmn_number`, `manufacturer_name`, and `device`. It is read only from
        the append-only `maude_raw_snapshots`, so edits to `maude_events` and later snapshots of
        the same report cannot change it.
        """

    @abstractmethod
    def _index_text(self, session: Session, events: Sequence[Row]) -> None:
        """Update the keyword index after `events` were written."""

    def refresh_statistics(self) -> None:  # noqa: B027
        """Tell the query planner what is stored, after a load. PostgreSQL does this by itself."""

    # --- Writing ---

    def _upsert(
        self,
        session: Session,
        table: str,
        key: Sequence[str],
        rows: Sequence[Row],
        *,
        replace: bool = True,
    ) -> int:
        """Insert rows that share the same columns. One with a known key replaces the old row."""
        if not rows:
            return 0
        names = [self._column(name) for name in rows[0]]
        updates = ", ".join(f"{name} = excluded.{name}" for name in names if name not in key)
        session.write(
            f"INSERT INTO {table} ({', '.join(names)}) "
            f"VALUES ({', '.join('?' for _ in names)}) ON CONFLICT ({', '.join(key)}) "
            + (f"DO UPDATE SET {updates}" if replace else "DO NOTHING"),
            [tuple(row.values()) for row in rows],
        )
        if table not in FINGERPRINT_EXCLUDED_TABLES:
            self.mark_changed(session)
        return len(rows)

    @staticmethod
    def mark_changed(session: Session) -> None:
        """Count one more write to the fingerprinted data, in the same transaction."""
        session.write(
            "INSERT INTO data_revision (id, revision) VALUES (?, 1) "
            "ON CONFLICT (id) DO UPDATE SET revision = data_revision.revision + 1",
            [(1,)],
        )

    def record_ingest_run(
        self,
        run_id: str,
        source: str,
        status: str,
        records_read: int = 0,
        records_written: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or update the record of an ingestion run."""
        now = datetime.now(UTC)
        finished = now if status in ("completed", "failed") else None
        details = self._column("metadata")
        with self._session() as session:
            session.write(
                f"""
                INSERT INTO ingest_runs (
                    run_id, source, started_at, finished_at, status,
                    records_read, records_written, {details}
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (run_id) DO UPDATE SET
                    finished_at = COALESCE(excluded.finished_at, ingest_runs.finished_at),
                    status = excluded.status,
                    records_read = excluded.records_read,
                    records_written = excluded.records_written,
                    {details} = excluded.{details}
                """,
                [
                    (
                        run_id, source, now, finished, status,
                        records_read, records_written, metadata or {},
                    )
                ],
            )
            self.mark_changed(session)

    def upsert_510k_records(self, records: Sequence[Fda510kRecord]) -> int:
        now = datetime.now(UTC)
        rows = [
            {
                **dict(record),
                "k_number": record.k_number.strip().upper(),
                "product_code": record.product_code.strip().upper(),
                "ingested_at": now,
            }
            for record in records
        ]
        with self._session() as session:
            return self._upsert(session, "fda_510k_clearances", ["k_number"], rows)

    def upsert_device_entities(self, records: Sequence[DeviceEntityRecord]) -> int:
        now = datetime.now(UTC)
        rows = [
            {
                **dict(record),
                "k_number": record.k_number.strip().upper() if record.k_number else None,
                "product_code": record.product_code.strip().upper(),
                "updated_at": now,
            }
            for record in records
        ]
        with self._session() as session:
            return self._upsert(session, "device_entities", ["entity_id"], rows)

    def upsert_oem_aliases(self, records: Sequence[OemAliasRecord]) -> int:
        now = datetime.now(UTC)
        rows = [
            {
                **dict(record),
                "alias_norm": record.alias_norm.strip().lower(),
                "updated_at": now,
            }
            for record in records
        ]
        with self._session() as session:
            return self._upsert(session, "oem_aliases", ["alias_norm"], rows)

    def upsert_recall_events(self, records: Sequence[RecallEventRecord]) -> int:
        now = datetime.now(UTC)
        rows = [
            {
                **dict(record),
                "recall_number": record.recall_number.strip().upper(),
                "res_event_number": record.res_event_number.strip(),
                "product_code": record.product_code.strip().upper(),
                "k_numbers": [k.strip().upper() for k in record.k_numbers if k.strip()],
                "firm_fei_number": record.firm_fei_number.strip(),
                "ingested_at": now,
            }
            for record in records
        ]
        with self._session() as session:
            return self._upsert(session, "recall_events", ["recall_number"], rows)

    def upsert_watermarks(self, records: Sequence[WatermarkRecord]) -> int:
        with self._session() as session:
            return self._upsert(
                session, "mdr_text_key_watermarks", ["date_received"], [dict(r) for r in records]
            )

    def upsert_maude_batch(self, items: Sequence[MaudeIngestBundle]) -> int:
        """Write raw snapshots, events, texts, problems and Box H9 links in one transaction.

        A changed report adds a raw snapshot. It never replaces an earlier one.
        """
        now = datetime.now(UTC)
        snapshots: list[Row] = []
        events: list[Row] = []
        texts: list[Row] = []
        problems: list[Row] = []
        links: list[Row] = []
        for item in items:
            event = item.event
            key = event.mdr_report_key.strip()
            codes = unique(code.upper() for code in event.extracted_codes)
            hidden = event.quarantined
            snapshots.append(
                {
                    "mdr_report_key": key,
                    "content_sha256": event.content_sha256,
                    "valid_time": event.date_received,
                    "txn_time": now,
                    "raw_json": item.raw_json,
                }
            )
            events.append(
                {
                    **{name: getattr(event, name) for name in _EVENT_COLUMNS},
                    "mdr_report_key": key,
                    "product_code": event.product_code.strip().upper(),
                    "pma_pmn_number": event.pma_pmn_number.strip().upper(),
                    "extracted_codes": codes,
                    "extracted_codes_text": " ".join(codes),
                    "leakage_flagged": event.leakage_flagged,
                    "quarantined_removal_correction_number": (
                        hidden.removal_correction_number if hidden else None
                    ),
                    "quarantined_remedial_action": hidden.remedial_action if hidden else None,
                    "quarantined_date_changed": hidden.date_changed if hidden else None,
                    "ingested_at": now,
                }
            )
            texts.extend({**dict(text), "mdr_report_key": key} for text in item.texts)
            problems.extend(
                {"mdr_report_key": key, "problem": problem}
                for problem in unique(event.product_problems)
            )
            links.extend(
                {
                    **dict(link),
                    "mdr_report_key": key,
                    "normalized_id": link.normalized_id.strip().upper(),
                    "fei_number": link.fei_number.strip(),
                }
                for link in item.box_h9_links
            )
        report = "mdr_report_key"
        with self._session() as session:
            self._upsert(
                session, "maude_raw_snapshots", [report, "content_sha256"], snapshots, replace=False
            )
            self._upsert(session, "maude_events", [report], events)
            self._index_text(session, events)
            self._upsert(session, "maude_texts", [report, "mdr_text_key"], texts)
            self._upsert(
                session, "maude_product_problems", [report, "problem"], problems, replace=False
            )
            self._upsert(
                session,
                "box_h9_links",
                [report, "link_type", "normalized_id"],
                links,
                replace=False,
            )
        return len(items)

    # --- Which reports a reader may see ---

    def _watermark(self, session: Session, cutoff: date) -> int | None:
        """Return the highest `mdr_text_key` taken to be on file at `cutoff`.

        The first calibrated day on or after the cutoff gives a typical key, its median. After the
        last calibrated day, the highest key seen is all there is.
        """
        [row] = session.rows(
            """
            SELECT COALESCE(
                (SELECT median_min_key FROM mdr_text_key_watermarks
                 WHERE date_received >= ? ORDER BY date_received ASC LIMIT 1),
                (SELECT max_mdr_text_key FROM mdr_text_key_watermarks
                 WHERE date_received < ? ORDER BY date_received DESC LIMIT 1)
            ) AS watermark
            """,
            [cutoff, cutoff],
        )
        return row["watermark"]

    def _visible(self, session: Session, as_of_date: date | None) -> tuple[list[str], list[Any]]:
        """Return the conditions, and their parameters, that any report shown to a reader meets."""
        clauses = ["e.leakage_flagged = FALSE"]
        params: list[Any] = []
        if as_of_date is not None:
            clauses.append("e.date_received < ?")
            params.append(as_of_date)
            watermark = self._watermark(session, as_of_date)
            if watermark is not None:
                clauses.append("e.earliest_text_key <= ?")  # A report without a key fails this.
                params.append(watermark)
        return clauses, params

    def _matching(self, session: Session, filters: SearchFilters) -> tuple[str, list[Any]]:
        """Return the WHERE condition for the visible reports that match `filters`."""
        clauses, params = self._visible(session, filters.as_of_date)
        if k_number := clean(filters.k_number).upper():
            clauses.append("UPPER(e.pma_pmn_number) = ?")
            params.append(k_number)
        if filters.product_code:
            clauses.append("e.product_code = ?")
            params.append(filters.product_code)
        if filters.brand_or_oem and not _alias_key(filters.brand_or_oem):
            clauses.append("1 = 0")
        elif filters.brand_or_oem:
            clauses.append(self._named(session, filters, params))
        if event_types := unique(map(clean, filters.event_types)):
            clauses.append(one_of("e.event_type", event_types))
            params += event_types
        for term in unique(map(clean, filters.exclude_terms)):
            clauses.append("LOWER(e.earliest_description) NOT LIKE ? ESCAPE '\\'")
            params.append(f"%{escape_like(term)}%")
        return " AND ".join(clauses), params

    def _named(self, session: Session, filters: SearchFilters, params: list[Any]) -> str:
        """Return the condition for reports of `filters.brand_or_oem`, adding to `params`.

        A manufacturer has the reports credited to it and those it filed. A part number typed
        another way has those that carry one of its stored spellings, and never a longer number.
        Any other name matches inside a stored name. Names are compared here, so both databases
        follow one rule.
        """
        name = clean(filters.brand_or_oem)
        matches: list[str] = []
        if filters.is_manufacturer:
            values = {"canonical_oem": [name], "raw_manufacturer": filters.filed_as}
        elif filters.filed_as:
            values = {column: filters.filed_as for column in _NUMBER_COLUMNS}
        else:
            values = self._names_with(session, name)
        for column, found in values.items():
            if found:
                matches.append(one_of(f"e.{column}", found))
                params += found
        return f"({' OR '.join(matches or ['1 = 0'])})"

    def _distinct(self, session: Session, *columns: str) -> list[Row]:
        """Return the distinct values of `columns` over all reports.

        Finding them reads every report and one page asks many times, so they are kept until the
        data changes. There are few: names repeat far more than reports do.
        """
        revision = self._revision(session)
        if self._names_read[0] != revision:
            self._names_read = (revision, {})
        names = self._names_read[1]
        if columns not in names:
            names[columns] = session.rows(f"SELECT DISTINCT {', '.join(columns)} FROM maude_events")
        return names[columns]

    def _names_with(self, session: Session, part: str) -> dict[str, list[str]]:
        """Return the stored names that contain `part`, by column."""
        wanted = _plain(part)
        return {
            column: [
                row[column]
                for row in self._distinct(session, column)
                if wanted in _stored_plain(row[column] or "")
            ]
            for column in _NAME_COLUMNS
        }

    def _part_number(self, session: Session, name: str, as_of_date: date | None) -> NameScope:
        """Return `name` with the stored spellings of the part number it writes another way.

        "BI-700-02000" is on file as "BI70002000". Only a name that finds nothing as typed is
        looked up like this, and only as a whole number, never as part of a longer one. A spelling
        first filed after the cutoff was not known then, so it is left out.
        """
        number = _NUMBER_GAPS_RE.sub("", _plain(name))
        if not any(map(str.isdigit, number)) or any(self._names_with(session, name).values()):
            return NameScope(name)
        clauses, params = self._visible(session, as_of_date)
        spellings = {
            row["value"]
            for column in _NUMBER_COLUMNS
            for row in session.rows(
                f"SELECT DISTINCT e.{column} AS value FROM maude_events e "
                f"WHERE {' AND '.join(clauses)}",
                params,
            )
            if _NUMBER_GAPS_RE.sub("", _stored_plain(row["value"] or "")) == number
        }
        return NameScope(name, filed_as=sorted(spellings))

    def _events(
        self, session: Session, rows: Sequence[Row], as_of_date: date | None
    ) -> list[MaudeEventRecord]:
        problems: dict[str, list[str]] = defaultdict(list)
        # openFDA publishes only the current codes, so what they were on a past date is unknown.
        if as_of_date is None:
            for keys in chunks([row["mdr_report_key"] for row in rows]):
                for row in session.rows(
                    "SELECT mdr_report_key, problem FROM maude_product_problems "
                    f"WHERE {one_of('mdr_report_key', keys)} ORDER BY problem",
                    keys,
                ):
                    problems[row["mdr_report_key"]].append(row["problem"])
        return [
            MaudeEventRecord(**row, product_problems=problems[row["mdr_report_key"]])
            for row in rows
        ]

    def _event_columns(self) -> str:
        return ", ".join(f"e.{self._column(name)}" for name in _EVENT_COLUMNS)

    # --- Reports ---

    def get_watermark_for_date(self, cutoff: date) -> int | None:
        """Return the highest `mdr_text_key` taken to be on file at `cutoff`, if calibrated."""
        with self._session() as session:
            return self._watermark(session, cutoff)

    def get_asof_events(
        self, filters: SearchFilters, limit: int | None = None
    ) -> list[MaudeEventRecord]:
        """Return the visible reports that match `filters`, newest first."""
        with self._session() as session:
            where, params = self._matching(session, filters)
            rows = session.rows(
                f"SELECT {self._event_columns()} FROM maude_events e WHERE {where} "
                "ORDER BY e.date_received DESC, e.mdr_report_key DESC LIMIT ?",
                [*params, filters.limit if limit is None else limit],
            )
            return self._events(session, rows, filters.as_of_date)

    def count_asof_events(self, filters: SearchFilters) -> int:
        """Count the visible reports that match `filters`."""
        with self._session() as session:
            where, params = self._matching(session, filters)
            [row] = session.rows(f"SELECT COUNT(*) AS n FROM maude_events e WHERE {where}", params)
            return row["n"]

    def fetch_events_by_keys(
        self, mdr_report_keys: Sequence[str], as_of_date: date | None = None
    ) -> dict[str, MaudeEventRecord]:
        """Return the visible reports among `mdr_report_keys`.

        FDA's product-problem codes can change later and only their current values are published,
        so they are left empty whenever `as_of_date` is set, here and in `get_asof_events`.
        """
        found: dict[str, MaudeEventRecord] = {}
        with self._session() as session:
            clauses, params = self._visible(session, as_of_date)
            for keys in chunks(unique(mdr_report_keys)):
                where = " AND ".join([one_of("e.mdr_report_key", keys), *clauses])
                rows = session.rows(
                    f"SELECT {self._event_columns()} FROM maude_events e WHERE {where}",
                    [*keys, *params],
                )
                for event in self._events(session, rows, as_of_date):
                    found[event.mdr_report_key] = event
        return found

    def search_exact_code(
        self, filters: SearchFilters, code_tokens: Sequence[str], limit: int = 100
    ) -> Scores:
        """Return reports that contain a whole code, scored by how many of the codes they contain.

        Newest first within a score.
        """
        codes = unique(clean(code).upper() for code in code_tokens)
        if not codes:
            return []
        with self._session() as session:
            where, params = self._matching(session, filters)
            rows = self._code_rows(session, codes, where, params, limit)
            return [(row["mdr_report_key"], float(row["score"])) for row in rows]

    def _code_rows(
        self,
        session: Session,
        codes: Sequence[str],
        where: str,
        params: Sequence[Any],
        limit: int,
    ) -> list[Row]:
        count, count_params, may_match, may_match_params = self._code_match(codes)
        return session.rows(
            f"""
            SELECT mdr_report_key, score FROM (
                SELECT e.mdr_report_key, e.date_received, {count} AS score
                FROM maude_events e
                WHERE {may_match} AND {where}
            ) matched
            WHERE score > 0
            ORDER BY score DESC, date_received DESC, mdr_report_key
            LIMIT ?
            """,
            [*count_params, *may_match_params, *params, limit],
        )

    def get_missing_embedding_texts(self, limit: int = 1000) -> list[tuple[str, str]]:
        """Return `(text_sha256, earliest_description)` for texts that have no embedding yet."""
        with self._session() as session:
            rows = session.rows(
                """
                SELECT e.earliest_description_sha256 AS sha, MIN(e.earliest_description) AS body
                FROM maude_events e
                LEFT JOIN text_embeddings te ON te.text_sha256 = e.earliest_description_sha256
                WHERE e.leakage_flagged = FALSE
                  AND e.earliest_description_sha256 != ''
                  AND e.earliest_description != ''
                  AND te.text_sha256 IS NULL
                GROUP BY e.earliest_description_sha256
                LIMIT ?
                """,
                [limit],
            )
            return [(row["sha"], row["body"]) for row in rows]

    # --- Devices, timelines and recalls ---

    def name_scope(self, name: str, as_of_date: date | None = None) -> NameScope:
        """Return what every view filters by for `name`.

        "Philips" means the whole manufacturer, but "Trilogy" and "1054260" stay as typed, so a
        product never widens to everything its maker sells. A known alias such as "BD" becomes its
        manufacturer, whose reports include those it filed on a device another firm cleared.
        A part number typed with other spaces or hyphens brings the spellings on file by the cutoff.
        """
        name = clean(name)
        if not (key := _alias_key(name)):
            return NameScope(name)
        # "Dräger", "Draeger" and "Drager" shorten a manufacturer's one-word name. Only the whole
        # input may name it: "Dräger Evita V300" is a product.
        plain = _firm(name)
        words = [word for word in plain.split() if word != "medical"]
        short = words[0] if len(words) == 1 and len(words[0]) > 4 else ""
        owner = _alias_key(canonicalize_oem_name(short)) if short else ""
        with self._session() as session:
            rows = self._distinct(session, "canonical_oem", "raw_manufacturer")
            filers = self._known_makers(session, unique(row["raw_manufacturer"] for row in rows))
            firms = sorted({row["canonical_oem"] for row in rows} | set(filers.values()))
            makers = [
                firm
                for firm in firms
                if (maker := _alias_key(firm))
                and (
                    f"{maker} ".startswith(f"{plain or key} ")
                    or maker == owner
                    and maker.replace("ae", "a").startswith(short.replace("ae", "a"))
                )
            ]
            if len(makers) != 1:
                makers = list(self._known_makers(session, [name]).values())
                if not makers and " " in plain:  # "Smiths Medical ASD" is filed with an "Inc."
                    longer = session.rows(
                        "SELECT alias_norm, canonical_oem FROM oem_aliases WHERE alias_norm LIKE ?",
                        [f"{plain} %"],
                    )
                    owners = {
                        row["canonical_oem"] for row in longer if _firm(row["alias_norm"]) == plain
                    }
                    makers = list(owners & set(firms)) if len(owners) == 1 else []
                # A name that reports use as a brand is a product, even if it is an alias too:
                # "980 VENTILATOR" was once filed as the manufacturer.
                if makers:
                    brands = self._distinct(session, "brand_name")
                    if any(_alias_key(row["brand_name"]) in (key, plain) for row in brands):
                        return NameScope(name if key == plain else plain)
            if not makers:  # Recalls hold more legal names, such as "Philips North America".
                recallers = session.rows("SELECT DISTINCT recalling_firm FROM recall_events")
                if any(_firm(row["recalling_firm"]) == plain for row in recallers):
                    makers = [firm for firm in firms if firm == canonicalize_oem_name(name)]
            if not makers:
                return self._part_number(session, name, as_of_date)
        others = {row["raw_manufacturer"] for row in rows if row["canonical_oem"] != makers[0]}
        filed_as = [raw for raw, firm in filers.items() if firm == makers[0] and raw in others]
        return NameScope(makers[0], True, sorted(filed_as))

    @staticmethod
    def _known_makers(session: Session, raw_names: Sequence[str]) -> dict[str, str]:
        """Return the manufacturer behind each filing name that the alias list has."""
        makers: dict[str, str] = {}
        for keys in chunks(unique(map(_alias_key, raw_names))):
            for row in session.rows(
                f"SELECT alias_norm, canonical_oem FROM oem_aliases "
                f"WHERE {one_of('alias_norm', keys)}",
                keys,
            ):
                makers[row["alias_norm"]] = row["canonical_oem"]
        return {raw: makers[key] for raw in raw_names if (key := _alias_key(raw)) in makers}

    def resolve_entity(
        self,
        k_number: str | None = None,
        product_code: str | None = None,
        brand_or_oem: str | None = None,
        as_of_date: date | None = None,
    ) -> ResolvedEntityProfile | None:
        """Resolve a K-number, product code, or brand/OEM string into one device profile."""
        given = [clean(k_number), clean(product_code), clean(brand_or_oem)]
        k_number, product_code, brand_or_oem = given[0].upper(), given[1].upper(), given[2]
        if not any(given) or (brand_or_oem and not _alias_key(brand_or_oem)):
            return None

        name, is_maker, filed_as = self.name_scope(brand_or_oem, as_of_date)
        oem = name if is_maker and not k_number else ""
        names: dict[str, list[str]] = defaultdict(list)
        provenance: list[dict[str, str]] = []

        def note(source: str, ref: str, detail: str) -> None:
            provenance.append({"source": source, "ref": ref, "detail": detail})

        scope = SearchFilters(
            k_number=k_number or None,
            product_code=product_code or None,  # type: ignore[arg-type]
            as_of_date=as_of_date,
            brand_or_oem=name or None,
            filed_as=filed_as,
            is_manufacturer=is_maker,
        )
        with self._session() as session:
            if k_number:
                names["k_numbers"].append(k_number)
                decided, decided_params = self._decided_before(as_of_date)
                for row in session.rows(
                    f"SELECT * FROM fda_510k_clearances WHERE k_number = ?{decided}",
                    [k_number, *decided_params],
                ):
                    oem = row["canonical_oem"]
                    names["product_codes"].append(row["product_code"])
                    names["oem_aliases"].append(row["applicant"])
                    names["brand_names"].append(row["device_name"])
                    detail = f"{row['applicant']} ({row['product_code']})"
                    note("fda_510k_clearances", k_number, detail)
                # The stored profile is built from every report, so a dated view leaves it out.
                for row in session.rows(
                    "SELECT * FROM device_entities WHERE k_number = ? LIMIT 1", [k_number]
                ) if as_of_date is None else []:
                    oem = oem or row["canonical_oem"]
                    names["product_codes"].append(row["product_code"])
                    for field in ("brand_names", "model_numbers", "catalog_numbers", "oem_aliases"):
                        names[field] += row[field]
                    provenance += row["provenance"]

            if product_code:
                names["product_codes"].append(product_code)
            if oem:
                names["oem_aliases"] += (
                    row["raw_name"]
                    for row in session.rows(
                        "SELECT raw_name FROM oem_aliases WHERE canonical_oem = ? LIMIT 50", [oem]
                    )
                )

            where, params = self._matching(session, scope)
            makers = session.rows(
                "SELECT e.canonical_oem AS name, COUNT(*) AS n FROM maude_events e "
                f"WHERE {where} GROUP BY e.canonical_oem ORDER BY n DESC, name",
                params,
            )
            # A firm can file reports on a device whose clearance another firm holds.
            filings = session.rows(
                "SELECT e.raw_manufacturer AS raw, e.canonical_oem AS holder, COUNT(*) AS n "
                f"FROM maude_events e WHERE {where} AND e.raw_manufacturer != '' "
                "AND e.canonical_oem != '' GROUP BY e.raw_manufacturer, e.canonical_oem "
                "ORDER BY n DESC, raw, holder",
                params,
            ) if name and not k_number else []
            owners = self._known_makers(session, [row["raw"] for row in filings])
            sample = session.rows(
                f"""
                SELECT DISTINCT
                    e.pma_pmn_number, e.product_code, e.canonical_oem,
                    e.raw_manufacturer, e.brand_name, e.model_number, e.catalog_number
                FROM maude_events e
                WHERE {where}
                LIMIT 200
                """,
                params,
            )
        for row in sample:
            names["k_numbers"].append(row["pma_pmn_number"])
            names["product_codes"].append(row["product_code"])
            names["oem_aliases"].append(row["raw_manufacturer"])
            names["brand_names"].append(row["brand_name"])
            names["model_numbers"].append(row["model_number"])
            names["catalog_numbers"].append(row["catalog_number"])
        if not oem and (k_number or name):
            # A model number can belong to several makers, so name each one the reports name.
            oem = " / ".join(row["name"] for row in makers if row["name"])
        total = sum(row["n"] for row in makers)
        # "Respironics" is part of several names, while "Respironics, Inc." is all of Philips.
        partial = bool(name and not is_maker and not k_number and total)
        spellings = filed_as if total and not is_maker else []
        if spellings:
            stored = " or ".join(f"“{number}”" for number in spellings)
            detail = f"Only reports with the model or catalog number {stored}, for “{name}”"
            note("maude_events", name, detail)
        elif partial:
            detail = f"Only reports with “{name}” in a brand, model, catalog number or company name"
            note("maude_events", name, detail)
        whole = [row["name"] for row in makers if row["name"]]
        filed = [
            row
            for row in filings
            if (owner := owners.get(row["raw"])) and owner != row["holder"]
            and (owner == name or f"{_alias_key(row['raw'])} ".startswith(f"{_alias_key(name)} "))
        ]
        if filed:
            firms: list[str] = []
            for row in filed:  # One spelling is enough: "VYAIRE MEDICAL" covers "... INC."
                if not any(_alias_key(row["raw"]).startswith(_alias_key(firm)) for firm in firms):
                    firms.append(row["raw"])
            count = sum(row["n"] for row in filed)
            note(
                "maude_events", name,
                f"{'All' if count == total else f'{count} of the'} {total} reports were filed by "
                f"{', '.join(firms)} on devices credited to "
                f"{', '.join(unique(row['holder'] for row in filed))}",
            )

        known = provenance if k_number else oem or (product_code and not name)
        if not (total or known):
            return None
        if total:
            latest = as_of_date.isoformat() if as_of_date else "latest"
            note("maude_events", latest, f"{total} clean MDR events matched")
        return ResolvedEntityProfile(
            query_input=" | ".join(part for part in given if part),
            canonical_oem=oem,
            k_numbers=unique(names["k_numbers"])[:50],
            product_codes=unique(names["product_codes"]),
            oem_aliases=unique(names["oem_aliases"])[:30],
            brand_names=unique(names["brand_names"])[:30],
            model_numbers=unique(names["model_numbers"])[:30],
            catalog_numbers=unique(names["catalog_numbers"])[:30],
            provenance=provenance[:20],
            total_mdrs_as_of=total,
            partial_name=name if partial else "",
            number_spellings=spellings,
            whole_manufacturer=whole[0] if partial and len(whole) == 1 else "",
        )

    @staticmethod
    def _decided_before(as_of_date: date | None) -> tuple[str, list[Any]]:
        """Return SQL that hides clearances FDA had not decided by the cutoff."""
        return (" AND decision_date < ?", [as_of_date]) if as_of_date else ("", [])

    def list_top_entities(
        self, limit: int = 50, product_code: str | None = None
    ) -> list[dict[str, Any]]:
        """Return the devices with the most reports in this sample."""
        code = clean(product_code).upper()
        only = " AND product_code = ?" if code else ""
        params = [code, limit] if code else [limit]
        with self._session() as session:
            rows = session.rows(
                f"""
                SELECT entity_id, k_number, product_code, canonical_oem, device_name,
                       {self._column('brand_names')}, {self._column('model_numbers')}, mdr_count
                FROM device_entities
                WHERE 1 = 1{only}
                ORDER BY mdr_count DESC, entity_id
                LIMIT ?
                """,
                params,
            )
            if rows:
                return [dict(row) for row in rows]
            # Entities are built after ingestion. Until then, group the reports themselves.
            return [
                {
                    "entity_id": row["k_number"] or f"{row['product_code']}:{row['canonical_oem']}",
                    "k_number": row["k_number"] or None,
                    "product_code": row["product_code"],
                    "canonical_oem": row["canonical_oem"],
                    "device_name": row["brand"],
                    "brand_names": [row["brand"]] if row["brand"] else [],
                    "model_numbers": [],
                    "mdr_count": row["mdr_count"],
                }
                for row in session.rows(
                    f"""
                    SELECT pma_pmn_number AS k_number, product_code, canonical_oem,
                           MIN(brand_name) AS brand, COUNT(*) AS mdr_count
                    FROM maude_events
                    WHERE leakage_flagged = FALSE{only}
                    GROUP BY pma_pmn_number, product_code, canonical_oem
                    ORDER BY mdr_count DESC, pma_pmn_number, canonical_oem
                    LIMIT ?
                    """,
                    params,
                )
            ]

    def get_timeline(self, filters: SearchFilters) -> list[TimelineBucket]:
        """Count the visible reports that match `filters` by month and event type."""
        with self._session() as session:
            where, params = self._matching(session, filters)
            return build_timeline(
                session.rows(
                    f"""
                    SELECT SUBSTR(CAST(e.date_received AS TEXT), 1, 7) AS period,
                           e.event_type, COUNT(*) AS cnt
                    FROM maude_events e
                    WHERE {where}
                    GROUP BY 1, e.event_type
                    ORDER BY 1
                    """,
                    params,
                )
            )

    def recall_scope(self, filters: SearchFilters, manufacturer: str = "") -> RecallScope:
        """Return what links recalls to the reports and clearance that `filters` select.

        `manufacturer` is set when the visitor searched one: all of its recalls count, and so do
        those of clearances another firm holds but its reports name.
        """
        k_number, typed = clean(filters.k_number).upper(), clean(filters.brand_or_oem)
        with self._session() as session:
            where, params = self._matching(session, filters)
            rows = session.rows(
                "SELECT DISTINCT e.pma_pmn_number AS k, e.brand_name AS brand, "
                "e.model_number AS model, e.catalog_number AS catalog, e.canonical_oem AS maker, "
                "e.product_code AS code "
                f"FROM maude_events e WHERE {where} ORDER BY brand, k, maker, model, catalog",
                params,
            )
            decided, decided_params = self._decided_before(filters.as_of_date)
            # Brands can be misspelled, such as "PLM A+", so the clearance's own name counts too.
            cleared = [
                row
                for keys in chunks(unique([k_number, *(row["k"] for row in rows)]))
                for row in session.rows(
                    "SELECT k_number AS k, device_name AS brand, canonical_oem AS maker "
                    f"FROM fda_510k_clearances WHERE {one_of('k_number', keys)}{decided}",
                    [*keys, *decided_params],
                )
            ]
        if k_number and typed and not rows:
            return RecallScope()  # A clearance and a name that no report has together.
        names = {(row["brand"], row["maker"]) for row in [*rows, *cleared]}
        # "Plum" covers every Plum, but only a word that starts a brand is a device name.
        # A part number typed another way counts as it is stored.
        spellings = [] if filters.is_manufacturer else filters.filed_as
        searched = {name: _alias_key(name) for name in spellings or [typed]}
        names |= {
            (name, row["maker"])
            for row in rows
            for name, key in searched.items()
            if key and not manufacturer and (
                f"{_alias_key(row['brand'])} ".startswith(f"{key} ")
                or key in (_alias_key(row["model"]), _alias_key(row["catalog"]))
            )
        }
        numbers: set[tuple[str, str, str]] = set()
        if typed and not k_number and not manufacturer:
            carried = [{row["model"], row["catalog"]} for row in rows]
            # "Artis icono biplane" is also 11327600, because both find the same reports. "980" is
            # not another name for one of its variants, because it finds more.
            total = self.count_asof_events(filters)
            names_it = {
                number
                for number in set().union(*carried)
                if _alias_key(number) in searched.values() or (
                    all(number in pair for pair in carried)
                    and total == self.count_asof_events(
                        filters.model_copy(update={"brand_or_oem": number, "filed_as": []})
                    )
                )
            }
            numbers = {
                (number, row["code"], row["maker"])
                for row in rows
                for number in names_it & {row["model"], row["catalog"]}
                if any(map(str.isdigit, number))
            }
        return RecallScope(
            k_numbers=[k_number] if k_number else unique(row["k"] for row in rows),
            manufacturer=manufacturer,
            devices=sorted(names),
            typed=next(iter(searched)),
            numbers=sorted(numbers),
        )

    def get_linked_recalls(
        self,
        scope: RecallScope | None = None,
        product_code: str | None = None,
        as_of_date: date | None = None,
    ) -> list[LinkedRecallSummary]:
        """Return the recalls in `scope`, newest first, that were public on `as_of_date`.

        Unlike a report, a recall counts on the cutoff day itself. Only its publication date is
        known to be public, so the earlier dates are used only when that one is missing.
        """
        clauses = ["1 = 1"]
        params: list[Any] = []
        if product_code:
            clauses.append("product_code = ?")
            params.append(product_code.strip().upper())
        if as_of_date is not None:
            clauses.append(
                "COALESCE(report_date, recall_initiation_date, event_date_initiated) <= ?"
            )
            params.append(as_of_date)
        with self._session() as session:
            rows = session.rows(
                f"""
                SELECT * FROM recall_events
                WHERE {' AND '.join(clauses)}
                ORDER BY COALESCE(recall_initiation_date, event_date_initiated) DESC NULLS LAST,
                         recall_number
                """,
                params,
            )
        return match_linked_recalls(rows, scope)

    # --- Evaluation ---

    def get_eval_recalls(
        self, product_codes: Sequence[str] = ("FRN", "CBK", "OWB")
    ) -> list[RecallEventRecord]:
        """Return the recalls of some product codes, or of all if none are given, oldest first."""
        codes = unique(code.upper() for code in product_codes)
        where = one_of("product_code", codes) if codes else "1 = 1"
        with self._session() as session:
            rows = session.rows(
                f"""
                SELECT * FROM recall_events
                WHERE {where}
                ORDER BY COALESCE(recall_initiation_date, event_date_initiated) ASC NULLS LAST,
                         recall_number
                """,
                codes,
            )
        return [RecallEventRecord.model_validate(row) for row in rows]

    def get_h9_positives_for_recall(
        self,
        res_event_number: str,
        recall_numbers: Sequence[str] = (),
        firm_fei_number: str = "",
        initiation_date: date | None = None,
    ) -> set[str]:
        """Return the reports whose Box H9 names a recall, by its id or by firm and date."""
        clauses: list[str] = []
        params: list[Any] = []
        if event := res_event_number.strip().upper():
            clauses.append("(link_type = 'res_event' AND normalized_id = ?)")
            params.append(event)
        if numbers := unique(number.upper() for number in recall_numbers):
            clauses.append(f"(link_type = 'z_number' AND {one_of('normalized_id', numbers)})")
            params += numbers
        if (firm := firm_fei_number.strip()) and initiation_date is not None:
            clauses.append(
                "(link_type = 'cfr806_fei_date' AND fei_number = ? AND cr_date BETWEEN ? AND ?)"
            )
            params += [firm, initiation_date - H9_WINDOW, initiation_date + H9_WINDOW]
        if not clauses:
            return set()
        with self._session() as session:
            rows = session.rows(
                f"SELECT DISTINCT mdr_report_key FROM box_h9_links WHERE {' OR '.join(clauses)}",
                params,
            )
        return {row["mdr_report_key"] for row in rows}

    def get_indexed_texts(self, limit: int | None = None) -> list[tuple[str, str]]:
        """Return `(mdr_report_key, searchable text)` for indexed reports, all by default."""
        with self._session() as session:
            rows = session.rows(
                f"""
                SELECT mdr_report_key,
                       earliest_description || ' ' || brand_name || ' ' || generic_name || ' '
                       || model_number || ' ' || catalog_number AS searchable_text
                FROM maude_events
                WHERE leakage_flagged = FALSE
                ORDER BY mdr_report_key
                {'' if limit is None else 'LIMIT ?'}
                """,
                [] if limit is None else [limit],
            )
        return [(row["mdr_report_key"], row["searchable_text"]) for row in rows]

    def count_events_by_quarantine(self) -> tuple[int, int]:
        """Return the number of indexed and of quarantined reports. The latter are unsearchable."""
        with self._session() as session:
            [row] = session.rows(
                """
                SELECT COUNT(*) FILTER (WHERE leakage_flagged = FALSE) AS indexed,
                       COUNT(*) FILTER (WHERE leakage_flagged = TRUE) AS quarantined
                FROM maude_events
                """
            )
        return row["indexed"], row["quarantined"]

    def get_oem_resolution_pairs(self) -> list[tuple[str, str, str]]:
        """Return `(k_number, maude_canonical_oem, fda_510k_canonical_oem)` K-number join pairs.

        Ingestion copies `maude_canonical_oem` from the clearance, so these pairs only support
        G2's referential consistency invariant. They cannot measure resolution accuracy.
        """
        with self._session() as session:
            rows = session.rows(
                """
                SELECT UPPER(e.pma_pmn_number) AS k_number,
                       e.canonical_oem AS maude_oem, f.canonical_oem AS fda_oem
                FROM maude_events e
                JOIN fda_510k_clearances f ON UPPER(e.pma_pmn_number) = f.k_number
                WHERE e.pma_pmn_number != '' AND e.canonical_oem != '' AND f.canonical_oem != ''
                """
            )
        return [(row["k_number"], row["maude_oem"], row["fda_oem"]) for row in rows]

    def get_510k_oem_references(self) -> dict[str, tuple[str, str]]:
        """Return `k_number -> (applicant, canonical_oem)` for every 510(k) clearance."""
        with self._session() as session:
            rows = session.rows(
                "SELECT k_number, applicant, canonical_oem FROM fda_510k_clearances"
            )
        return {row["k_number"]: (row["applicant"], row["canonical_oem"]) for row in rows}

    def save_eval_run(self, report: EvalReport) -> None:
        summary = {
            "passed_all_gates": report.passed_all_gates,
            "gates": {gate.gate_id: gate.outcome for gate in report.gates},
        }
        row = {
            "run_id": report.run_id,
            "created_at": report.created_at,
            "git_sha": report.git_sha,
            "backend": report.backend,
            "passed_all_gates": report.passed_all_gates,
            "summary": summary,
            "report": report.model_dump(mode="json"),
        }
        with self._session() as session:
            self._upsert(session, "eval_runs", ["run_id"], [row])

    def get_latest_eval_run(self) -> EvalReport | None:
        with self._session() as session:
            rows = session.rows(
                f"SELECT {self._column('report')} FROM eval_runs ORDER BY created_at DESC LIMIT 1"
            )
        return EvalReport.model_validate(rows[0]["report"]) if rows else None

    # --- Usage telemetry ---

    def log_usage_event(self, ev: UsageEventCreate) -> str:
        """Store a usage or feedback event and return its new `event_id`."""
        row = {"event_id": uuid.uuid4().hex, "created_at": datetime.now(UTC), **dict(ev)}
        with self._session() as session:
            self._upsert(session, "usage_events", ["event_id"], [row])
        return row["event_id"]

    def get_usage_summary(self) -> dict[str, Any]:
        """Count usage events, invite codes and feedback votes."""
        with self._session() as session:
            [total] = session.rows(
                """
                SELECT COUNT(*) AS total_events,
                       COUNT(DISTINCT COALESCE(TRIM(invite_code), '')) AS unique_sessions
                FROM usage_events
                """
            )
            types = session.rows(
                "SELECT event_type, COUNT(*) AS n FROM usage_events GROUP BY event_type"
            )
            votes = session.rows(
                "SELECT feedback_vote, COUNT(*) AS n FROM usage_events "
                "WHERE feedback_vote IS NOT NULL GROUP BY feedback_vote"
            )
        return {
            **total,
            "by_event_type": {row["event_type"]: row["n"] for row in types},
            "feedback_votes": {row["feedback_vote"]: row["n"] for row in votes},
        }
