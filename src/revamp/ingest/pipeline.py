"""Idempotent ingestion DAG orchestration for Revamp (MAUDE Vigilance).

Pipeline order:
``init_schema -> sync_510k -> sync_recalls -> sync_maude -> calibrate_watermarks ->
build_entities_and_aliases -> record_ingest_run`` (with optional ``embed_missing_narratives``).
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from typing import Any, Literal

import httpx

from revamp.config import Settings
from revamp.db.protocol import Repository
from revamp.ingest.entity_resolution import build_device_entities_and_aliases
from revamp.ingest.fda_510k import load_cached_510k_lookup, sync_510k
from revamp.ingest.maude import sync_maude
from revamp.ingest.recalls import sync_recalls
from revamp.ingest.watermarks import calibrate_watermarks_from_pairs
from revamp.models import Fda510kRecord, MaudeEventRecord, SearchFilters, WatermarkRecord


def _new_run_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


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
    """Calibrate and persist monotonic `mdr_text_key` watermarks from stored clean MDRs."""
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


def embed_missing_narratives(
    repo: Repository,
    settings: Settings,
    batch_size: int = 256,
    max_texts: int | None = None,
) -> int:
    """Compute and upsert deduplicated 384-dim `fastembed` vectors for unembedded narratives."""
    from fastembed import TextEmbedding

    embedder = TextEmbedding(model_name=settings.embedding_model)
    total_written = 0

    while True:
        fetch_limit = batch_size
        if max_texts is not None:
            remaining = max_texts - total_written
            if remaining <= 0:
                break
            fetch_limit = min(batch_size, remaining)

        missing = repo.get_missing_embedding_texts(limit=fetch_limit)
        if not missing:
            break

        shas = [sha for sha, _ in missing]
        texts = [txt for _, txt in missing]
        vectors = [vec.tolist() for vec in embedder.embed(texts)]
        mapping = dict(zip(shas, vectors, strict=True))
        total_written += repo.upsert_embeddings(mapping, model_name=settings.embedding_model)

        if len(missing) < fetch_limit:
            break

    return total_written


def run_sync_510k(
    repo: Repository,
    settings: Settings,
    product_codes: Sequence[str] | None = None,
    force_download: bool = False,
    client: httpx.Client | None = None,
) -> tuple[dict[str, Any], dict[str, Fda510kRecord]]:
    """Run idempotent FDA 510(k) sync with `ingest_runs` telemetry."""
    repo.init_schema()
    run_id = _new_run_id("510k")
    repo.record_ingest_run(run_id, source="fda_510k", status="running")
    try:
        stats, lookup = sync_510k(
            repo=repo,
            settings=settings,
            product_codes=product_codes,
            force_download=force_download,
            client=client,
        )
        repo.record_ingest_run(
            run_id,
            source="fda_510k",
            status="completed",
            records_read=stats["records_read"],
            records_written=stats["records_written"],
            metadata=stats,
        )
        return {"run_id": run_id, **stats}, lookup
    except Exception as exc:
        repo.record_ingest_run(
            run_id,
            source="fda_510k",
            status="failed",
            metadata={"error": str(exc)},
        )
        raise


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
    """Run idempotent recall + enforcement sync with `ingest_runs` telemetry."""
    repo.init_schema()
    run_id = _new_run_id("recalls")
    repo.record_ingest_run(run_id, source=f"fda_recalls:{mode}", status="running")
    try:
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
        repo.record_ingest_run(
            run_id,
            source=f"fda_recalls:{mode}",
            status="completed",
            records_read=stats["raw_recalls_read"] + stats["raw_enforcements_read"],
            records_written=stats["records_written"],
            metadata=stats,
        )
        return {"run_id": run_id, "mode": mode, **stats}
    except Exception as exc:
        repo.record_ingest_run(
            run_id,
            source=f"fda_recalls:{mode}",
            status="failed",
            metadata={"error": str(exc)},
        )
        raise


def run_sync_maude(
    repo: Repository,
    settings: Settings,
    mode: Literal["api-slice", "bulk"] = "api-slice",
    product_codes: Sequence[str] | None = None,
    years: Sequence[int] = (2019, 2020, 2021, 2022, 2023, 2024, 2025),
    max_per_slice: int = 200,
    max_total: int = 4000,
    force_download: bool = False,
    k_lookup: Mapping[str, Fda510kRecord] | None = None,
    calibrate: bool = True,
    build_entities: bool = True,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Run idempotent MAUDE sync, watermark calibration, and entity/alias resolution."""
    repo.init_schema()
    codes = tuple(product_codes or settings.product_codes)
    run_id = _new_run_id("maude")
    repo.record_ingest_run(run_id, source=f"fda_maude:{mode}", status="running")
    try:
        lookup = k_lookup if k_lookup is not None else load_cached_510k_lookup(settings.data_dir)
        stats, pairs = sync_maude(
            repo=repo,
            settings=settings,
            mode=mode,
            product_codes=codes,
            years=years,
            max_per_slice=max_per_slice,
            max_total=max_total,
            force_download=force_download,
            k_lookup=lookup,
            client=client,
        )

        watermarks_written = 0
        if calibrate:
            wms = calibrate_watermarks_from_repo(repo, product_codes=codes, extra_pairs=pairs)
            watermarks_written = len(wms)

        entities_written = 0
        aliases_written = 0
        if build_entities:
            entities_written, aliases_written = build_entities_and_aliases_from_repo(
                repo,
                product_codes=codes,
                k_lookup=lookup,
            )

        summary: dict[str, Any] = {
            "run_id": run_id,
            "mode": mode,
            **stats,
            "watermarks_written": watermarks_written,
            "entities_written": entities_written,
            "aliases_written": aliases_written,
        }
        repo.record_ingest_run(
            run_id,
            source=f"fda_maude:{mode}",
            status="completed",
            records_read=stats["records_read"],
            records_written=stats["records_written"],
            metadata=summary,
        )
        return summary
    except Exception as exc:
        repo.record_ingest_run(
            run_id,
            source=f"fda_maude:{mode}",
            status="failed",
            metadata={"error": str(exc)},
        )
        raise


def run_full_pipeline(
    repo: Repository,
    settings: Settings,
    mode: Literal["api-slice", "bulk"] = "api-slice",
    product_codes: Sequence[str] | None = None,
    years: Sequence[int] = (2019, 2020, 2021, 2022, 2023, 2024, 2025),
    skip_510k: bool = False,
    embed: bool = False,
    max_per_code_recalls: int = 300,
    max_per_slice_maude: int = 200,
    max_total_maude: int = 4000,
    force_download: bool = False,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Execute the full idempotent Revamp ingestion DAG end-to-end."""
    repo.init_schema()
    codes = tuple(product_codes or settings.product_codes)
    run_id = _new_run_id("pipeline")
    repo.record_ingest_run(run_id, source=f"pipeline:{mode}", status="running")

    try:
        k_lookup: dict[str, Fda510kRecord] = {}
        result_510k: dict[str, Any] = {"skipped": True}
        if not skip_510k:
            result_510k, k_lookup = run_sync_510k(
                repo=repo,
                settings=settings,
                product_codes=None,
                force_download=force_download,
                client=client,
            )
        else:
            k_lookup = load_cached_510k_lookup(settings.data_dir)

        result_recalls = run_sync_recalls(
            repo=repo,
            settings=settings,
            mode=mode,
            product_codes=codes,
            min_year=min(years) if years else 2019,
            max_per_code=max_per_code_recalls,
            force_download=force_download,
            k_lookup=k_lookup,
            client=client,
        )

        result_maude = run_sync_maude(
            repo=repo,
            settings=settings,
            mode=mode,
            product_codes=codes,
            years=years,
            max_per_slice=max_per_slice_maude,
            max_total=max_total_maude,
            force_download=force_download,
            k_lookup=k_lookup,
            calibrate=True,
            build_entities=True,
            client=client,
        )

        embeddings_written = 0
        if embed:
            embeddings_written = embed_missing_narratives(repo=repo, settings=settings)

        summary: dict[str, Any] = {
            "run_id": run_id,
            "mode": mode,
            "fda_510k": result_510k,
            "recalls": result_recalls,
            "maude": result_maude,
            "embeddings_written": embeddings_written,
        }
        repo.record_ingest_run(
            run_id,
            source=f"pipeline:{mode}",
            status="completed",
            records_read=(
                int(result_510k.get("records_read", 0))
                + int(result_recalls.get("raw_recalls_read", 0))
                + int(result_maude.get("records_read", 0))
            ),
            records_written=(
                int(result_510k.get("records_written", 0))
                + int(result_recalls.get("records_written", 0))
                + int(result_maude.get("records_written", 0))
            ),
            metadata=summary,
        )
        return summary
    except Exception as exc:
        repo.record_ingest_run(
            run_id,
            source=f"pipeline:{mode}",
            status="failed",
            metadata={"error": str(exc)},
        )
        raise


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
        "database_url": settings.database_url,
        "data_dir": str(settings.data_dir),
        "clean_mdr_events_total": total_mdrs,
        "clean_mdr_events_by_product_code": mdrs_by_code,
        "recall_events_total": len(recalls),
        "top_entities_count": len(top_entities),
        "missing_embeddings_sample_1000": missing_embeddings,
        "latest_watermark_2025_12_31": repo.get_watermark_for_date(date(2025, 12, 31)),
    }
