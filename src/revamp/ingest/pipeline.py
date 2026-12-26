"""Idempotent ingestion DAG orchestration for Revamp (MAUDE Vigilance).

Pipeline order:
``init_schema -> sync_510k -> sync_recalls -> sync_maude -> calibrate_watermarks ->
build_entities_and_aliases -> record_ingest_run`` (with optional ``backfill_embeddings``).
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date
from typing import Any, Literal

import httpx

from revamp.config import Settings
from revamp.db.repository import Repository
from revamp.ingest.entity_resolution import build_device_entities_and_aliases
from revamp.ingest.fda_510k import load_cached_510k_lookup, sync_510k
from revamp.ingest.maude import MAUDE_YEARS, sync_maude_api_slice, sync_maude_bulk
from revamp.ingest.recalls import sync_recalls
from revamp.ingest.watermarks import calibrate_watermarks_from_pairs
from revamp.models import Fda510kRecord, MaudeEventRecord, SearchFilters, WatermarkRecord
from revamp.retrieval.embeddings import backfill_embeddings, get_embedder


@contextmanager
def _recorded_run(repo: Repository, prefix: str, source: str) -> Iterator[dict[str, Any]]:
    """Record a run in `ingest_runs` as running, then as completed or failed.

    The caller fills the yielded summary. Its `records_read` and `records_written` are also stored
    as the counts of the run.
    """
    repo.init_schema()
    run_id = f"{prefix}_{uuid.uuid4().hex[:12]}"
    repo.record_ingest_run(run_id, source=source, status="running")
    summary: dict[str, Any] = {"run_id": run_id}
    try:
        yield summary
    except Exception as exc:
        repo.record_ingest_run(
            run_id, source=source, status="failed", metadata={"error": str(exc)}
        )
        raise
    repo.record_ingest_run(
        run_id,
        source=source,
        status="completed",
        records_read=summary["records_read"],
        records_written=summary["records_written"],
        metadata=summary,
    )


def _fetch_clean_events_for_codes(
    repo: Repository,
    product_codes: Sequence[str],
    per_code_limit: int = 500_000,
) -> list[MaudeEventRecord]:
    events: list[MaudeEventRecord] = []
    for pc in product_codes:
        pc_clean = pc.strip().upper()
        if not pc_clean:
            continue
        events.extend(
            repo.get_asof_events(
                SearchFilters(product_code=pc_clean),  # type: ignore[arg-type]
                limit=per_code_limit,
            )
        )
    return events


def calibrate_watermarks_from_repo(
    repo: Repository,
    product_codes: Sequence[str] = ("FRN", "CBK", "OWB"),
    extra_pairs: Iterable[tuple[date, int]] = (),
) -> list[WatermarkRecord]:
    """Calibrate and store the `mdr_text_key` watermarks of the clean reports on file."""
    pairs: list[tuple[date, int]] = list(extra_pairs)
    for ev in _fetch_clean_events_for_codes(repo, product_codes):
        if ev.earliest_text_key is not None and ev.earliest_text_key > 0:
            pairs.append((ev.date_received, ev.earliest_text_key))

    watermarks = calibrate_watermarks_from_pairs(pairs)
    if watermarks:
        repo.upsert_watermarks(watermarks)
    return watermarks


def build_entities_and_aliases_from_repo(
    repo: Repository,
    product_codes: Sequence[str] = ("FRN", "CBK", "OWB"),
    k_lookup: Mapping[str, Fda510kRecord] | None = None,
) -> tuple[int, int]:
    """Rebuild and upsert `device_entities` and `oem_aliases` from clean MAUDE events."""
    events = _fetch_clean_events_for_codes(repo, product_codes)
    entities, aliases = build_device_entities_and_aliases(events, k_lookup=k_lookup)
    entities_written = repo.upsert_device_entities(entities) if entities else 0
    aliases_written = repo.upsert_oem_aliases(aliases) if aliases else 0
    return entities_written, aliases_written


def run_sync_510k(
    repo: Repository,
    settings: Settings,
    product_codes: Sequence[str] | None = None,
    force_download: bool = False,
    client: httpx.Client | None = None,
) -> tuple[dict[str, Any], dict[str, Fda510kRecord]]:
    """Load the FDA 510(k) clearances."""
    with _recorded_run(repo, "510k", "fda_510k") as summary:
        stats, lookup = sync_510k(
            repo=repo,
            settings=settings,
            product_codes=product_codes,
            force_download=force_download,
            client=client,
        )
        summary.update(stats)
    return summary, lookup


def run_sync_recalls(
    repo: Repository,
    settings: Settings,
    mode: Literal["api-slice", "bulk"] = "api-slice",
    product_codes: Sequence[str] | None = None,
    min_year: int = 2019,
    max_per_code: int = 300,
    force_download: bool = False,
    k_lookup: Mapping[str, Fda510kRecord] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Load recalls joined with their enforcement reports."""
    with _recorded_run(repo, "recalls", f"fda_recalls:{mode}") as summary:
        lookup = k_lookup if k_lookup is not None else load_cached_510k_lookup(settings.data_dir)
        stats, _ = sync_recalls(
            repo=repo,
            settings=settings,
            mode=mode,
            product_codes=product_codes,
            min_year=min_year,
            max_per_code=max_per_code,
            force_download=force_download,
            k_lookup=lookup,
            client=client,
        )
        summary.update(
            mode=mode,
            records_read=stats["raw_recalls_read"] + stats["raw_enforcements_read"],
            **stats,
        )
    return summary


def run_sync_maude(
    repo: Repository,
    settings: Settings,
    mode: Literal["api-slice", "bulk"] = "api-slice",
    product_codes: Sequence[str] | None = None,
    years: Sequence[int] = MAUDE_YEARS,
    max_per_slice: int = 200,
    max_total: int = 4000,
    force_download: bool = False,
    k_lookup: Mapping[str, Fda510kRecord] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Load MAUDE reports, then recalibrate the watermarks and rebuild entities and aliases."""
    codes = tuple(product_codes or settings.product_codes)
    with _recorded_run(repo, "maude", f"fda_maude:{mode}") as summary:
        lookup = k_lookup if k_lookup is not None else load_cached_510k_lookup(settings.data_dir)
        if mode == "bulk":
            stats, pairs = sync_maude_bulk(
                repo=repo,
                settings=settings,
                product_codes=codes,
                years=years,
                force_download=force_download,
                k_lookup=lookup,
                client=client,
            )
        else:
            stats, pairs = sync_maude_api_slice(
                repo=repo,
                settings=settings,
                product_codes=codes,
                min_year=min(years) if years else MAUDE_YEARS[0],
                max_per_slice=max_per_slice,
                max_total=max_total,
                k_lookup=lookup,
                client=client,
            )
        watermarks = calibrate_watermarks_from_repo(repo, product_codes=codes, extra_pairs=pairs)
        entities_written, aliases_written = build_entities_and_aliases_from_repo(
            repo, product_codes=codes, k_lookup=lookup
        )
        repo.refresh_statistics()
        summary.update(
            mode=mode,
            **stats,
            watermarks_written=len(watermarks),
            entities_written=entities_written,
            aliases_written=aliases_written,
        )
    return summary


def run_full_pipeline(
    repo: Repository,
    settings: Settings,
    mode: Literal["api-slice", "bulk"] = "api-slice",
    product_codes: Sequence[str] | None = None,
    years: Sequence[int] = MAUDE_YEARS,
    skip_510k: bool = False,
    embed: bool = False,
    max_per_code_recalls: int = 300,
    max_per_slice_maude: int = 200,
    max_total_maude: int = 4000,
    force_download: bool = False,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Run every load in order. Running it again changes nothing that FDA has not changed."""
    codes = tuple(product_codes or settings.product_codes)
    with _recorded_run(repo, "pipeline", f"pipeline:{mode}") as summary:
        clearances: dict[str, Any] = {"skipped": True, "records_read": 0, "records_written": 0}
        if skip_510k:
            k_lookup = load_cached_510k_lookup(settings.data_dir)
        else:
            clearances, k_lookup = run_sync_510k(
                repo=repo, settings=settings, force_download=force_download, client=client
            )
        recalls = run_sync_recalls(
            repo=repo,
            settings=settings,
            mode=mode,
            product_codes=codes,
            min_year=min(years) if years else MAUDE_YEARS[0],
            max_per_code=max_per_code_recalls,
            force_download=force_download,
            k_lookup=k_lookup,
            client=client,
        )
        maude = run_sync_maude(
            repo=repo,
            settings=settings,
            mode=mode,
            product_codes=codes,
            years=years,
            max_per_slice=max_per_slice_maude,
            max_total=max_total_maude,
            force_download=force_download,
            k_lookup=k_lookup,
            client=client,
        )
        steps = (clearances, recalls, maude)
        summary.update(
            mode=mode,
            fda_510k=clearances,
            recalls=recalls,
            maude=maude,
            embeddings_written=(
                backfill_embeddings(repo, get_embedder(settings)) if embed else 0
            ),
            records_read=sum(step["records_read"] for step in steps),
            records_written=sum(step["records_written"] for step in steps),
        )
    return summary


def get_ingest_status(repo: Repository, settings: Settings) -> dict[str, Any]:
    """Return a concise status snapshot of ingested data across scoped product codes."""
    repo.init_schema()
    mdrs_by_code: dict[str, int] = {}
    total_mdrs = 0
    for pc in settings.product_codes:
        cnt = repo.count_asof_events(SearchFilters(product_code=pc))  # type: ignore[arg-type]
        mdrs_by_code[pc] = cnt
        total_mdrs += cnt

    recalls = repo.get_eval_recalls(settings.product_codes)
    top_entities = repo.list_top_entities(limit=10)
    missing_embeddings = len(repo.get_missing_embedding_texts(limit=1000))

    return {
        "backend": repo.backend_name(),
        "data_dir": str(settings.data_dir),
        "clean_mdr_events_total": total_mdrs,
        "clean_mdr_events_by_product_code": mdrs_by_code,
        "recall_events_total": len(recalls),
        "top_entities_count": len(top_entities),
        "missing_embeddings_sample_1000": missing_embeddings,
        "latest_watermark_2025_12_31": repo.get_watermark_for_date(date(2025, 12, 31)),
    }
