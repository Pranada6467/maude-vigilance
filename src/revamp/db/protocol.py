"""Repository protocol shared by ParadeDB/PostgreSQL and SQLite backends."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any, Protocol, runtime_checkable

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

# Written by evaluations and pilot usage rather than by ingestion.
FINGERPRINT_EXCLUDED_TABLES: tuple[str, ...] = ("eval_runs", "usage_events")


@runtime_checkable
class Repository(Protocol):
    """Persistence and retrieval contract implemented by both Postgres and SQLite stores.

    Leakage invariants enforced by every implementation:
    - Public/search/as-of queries NEVER read or return quarantined columns
      (`quarantined_removal_correction_number`, `quarantined_remedial_action`,
      `quarantined_date_changed`).
    - When `as_of_date` is provided, only MAUDE rows with `leakage_flagged = FALSE`,
      `date_received < as_of_date`, and (when calibrated) `earliest_text_key <= watermark`
      are eligible.
    """

    def backend_name(self) -> str:
        """Return `'postgres'` or `'sqlite'`."""
        ...

    def init_schema(self) -> None:
        """Create schema tables, indexes, and helper SQL functions idempotently."""
        ...

    def close(self) -> None:
        """Release open database connections or pools."""
        ...

    def record_ingest_run(
        self,
        run_id: str,
        source: str,
        status: str,
        records_read: int = 0,
        records_written: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or update an ingestion run telemetry record."""
        ...

    # --- Bulk upserts ---

    def upsert_510k_records(self, records: Sequence[Fda510kRecord]) -> int:
        """Upsert FDA 510(k) clearance records keyed by `k_number`."""
        ...

    def upsert_device_entities(self, records: Sequence[DeviceEntityRecord]) -> int:
        """Upsert resolved device entity summaries keyed by `entity_id`."""
        ...

    def upsert_oem_aliases(self, records: Sequence[OemAliasRecord]) -> int:
        """Upsert normalized OEM alias mappings keyed by `alias_norm`."""
        ...

    def upsert_recall_events(self, records: Sequence[RecallEventRecord]) -> int:
        """Upsert joined FDA recall + enforcement events keyed by `recall_number`."""
        ...

    def upsert_maude_batch(self, items: Sequence[MaudeIngestBundle]) -> int:
        """Atomically write bitemporal snapshots, events, texts, deduplicated problems, and H9."""
        ...

    def upsert_watermarks(self, records: Sequence[WatermarkRecord]) -> int:
        """Upsert calibrated `mdr_text_key` sequence watermarks keyed by `date_received`."""
        ...

    def upsert_embeddings(
        self,
        rows: Mapping[str, Sequence[float]],
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> int:
        """Upsert deduplicated embeddings keyed by `text_sha256`."""
        ...

    # --- Domain & analytical queries ---

    def get_watermark_for_date(self, cutoff: date) -> int | None:
        """Return the calibrated `mdr_text_key` upper bound for `cutoff`."""
        ...

    def resolve_entity(
        self,
        k_number: str | None = None,
        product_code: str | None = None,
        brand_or_oem: str | None = None,
        as_of_date: date | None = None,
    ) -> ResolvedEntityProfile | None:
        """Resolve a K-number, product code, or brand/OEM string into a canonical entity profile."""
        ...

    def list_top_entities(
        self,
        limit: int = 50,
        product_code: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return top device entities ordered by MDR volume."""
        ...

    def get_asof_events(
        self,
        filters: SearchFilters,
        limit: int | None = None,
    ) -> list[MaudeEventRecord]:
        """Return clean as-of MAUDE events matching structured filters (newest first)."""
        ...

    def count_asof_events(self, filters: SearchFilters) -> int:
        """Count clean as-of MAUDE events matching structured filters."""
        ...

    def get_usable_embedding_hashes(self, text_sha256s: Sequence[str], dim: int) -> set[str]:
        """Return the hashes whose stored embedding is finite, nonzero, and `dim`-dimensional."""
        ...

    def get_missing_embedding_texts(self, limit: int = 1000) -> list[tuple[str, str]]:
        """Return `(text_sha256, earliest_description)` pairs missing from `text_embeddings`."""
        ...

    def get_timeline(
        self,
        entity_k_numbers: Sequence[str] = (),
        product_code: str | None = None,
        canonical_oem: str | None = None,
        as_of_date: date | None = None,
    ) -> list[TimelineBucket]:
        """Aggregate monthly MDR counts and event types for an entity as of `as_of_date`."""
        ...

    def get_linked_recalls(
        self,
        entity_k_numbers: Sequence[str] = (),
        product_code: str | None = None,
        canonical_oem: str | None = None,
        as_of_date: date | None = None,
    ) -> list[LinkedRecallSummary]:
        """Return FDA recalls linked to the entity along with pre-recall precursor stats."""
        ...

    # --- Retrieval channels ---

    def search_bm25(
        self,
        filters: SearchFilters,
        limit: int = 100,
    ) -> list[tuple[str, float]]:
        """Run BM25 lexical search over clean as-of events, returning `(mdr_report_key, score)`."""
        ...

    def search_exact_code(
        self,
        filters: SearchFilters,
        code_tokens: Sequence[str],
        limit: int = 100,
    ) -> list[tuple[str, float]]:
        """Run exact device/error code & substring search over clean as-of events."""
        ...

    def search_dense(
        self,
        filters: SearchFilters,
        query_vector: Sequence[float],
        limit: int = 100,
        *,
        exact: bool = False,
    ) -> list[tuple[str, float]]:
        """Run 384-dim cosine similarity search over deduplicated embeddings of as-of events.

        An approximate index may return fewer than `limit` matching rows. `exact=True` forbids
        that: every matching row is scored.
        """
        ...

    def fetch_events_by_keys(
        self,
        mdr_report_keys: Sequence[str],
    ) -> dict[str, MaudeEventRecord]:
        """Fetch clean `MaudeEventRecord` objects (with deduplicated problems) by key."""
        ...

    # --- Evaluation helpers ---

    def get_eval_recalls(
        self,
        product_codes: Sequence[str] = ("FRN", "CBK", "OWB"),
    ) -> list[RecallEventRecord]:
        """Return recall events for the specified product codes ordered by initiation date."""
        ...

    def get_h9_positives_for_recall(
        self,
        res_event_number: str,
        recall_numbers: Sequence[str] = (),
        firm_fei_number: str = "",
        initiation_date: date | None = None,
    ) -> set[str]:
        """Return `mdr_report_key` positives linked via Box H9 (Z-number, RES ID, or 21 CFR 806)."""
        ...

    def get_indexed_texts(self, limit: int | None = None) -> list[tuple[str, str]]:
        """Return `(mdr_report_key, earliest_description)` for indexed events, all by default."""
        ...

    def count_events_by_quarantine(self) -> tuple[int, int]:
        """Return `(indexed, quarantined)` MAUDE event counts; quarantined rows are unsearchable."""
        ...

    def data_sha256(self) -> str:
        """Fingerprint every stored row except `FINGERPRINT_EXCLUDED_TABLES`.

        Saving an evaluation or logging usage leaves it unchanged, so it can be recomputed later to
        check that a report describes this database. It is not the database file's own hash, and
        the same data hashes differently on SQLite and PostgreSQL.
        """
        ...

    def get_oem_resolution_pairs(self) -> list[tuple[str, str, str]]:
        """Return `(k_number, maude_canonical_oem, fda_510k_canonical_oem)` K-number join pairs.

        Ingestion copies `maude_canonical_oem` from the clearance, so these pairs only support
        G2's referential consistency invariant. They cannot measure resolution accuracy.
        """
        ...

    def get_first_maude_filings(self) -> list[tuple[str, dict[str, Any]]]:
        """Return `(mdr_report_key, filing)` from each report's first inserted raw snapshot.

        `filing` holds `pma_pmn_number`, `manufacturer_name`, and `device`. It is read only from
        the append-only `maude_raw_snapshots`, so edits to `maude_events` and later snapshots of
        the same report cannot change it.
        """
        ...

    def get_510k_oem_references(self) -> dict[str, tuple[str, str]]:
        """Return `k_number -> (applicant, canonical_oem)` for every 510(k) clearance."""
        ...

    def save_eval_run(self, report: EvalReport) -> None:
        """Persist a completed G0–G4 evaluation report."""
        ...

    def get_latest_eval_run(self) -> EvalReport | None:
        """Return the most recently persisted evaluation report, if any."""
        ...

    # --- Usage telemetry ---

    def log_usage_event(self, ev: UsageEventCreate) -> str:
        """Persist a usage or relevance feedback event and return its generated `event_id`."""
        ...

    def get_usage_summary(self) -> dict[str, Any]:
        """Return aggregate counts of usage events and feedback votes."""
        ...
