"""Typer CLI (`revamp-ingest`) for FDA 510(k), Recall/Enforcement, and MAUDE ingestion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import typer

from revamp.config import Settings, get_settings
from revamp.db.factory import create_repository
from revamp.ingest.pipeline import (
    get_ingest_status,
    run_full_pipeline,
    run_sync_510k,
    run_sync_maude,
    run_sync_recalls,
)

app = typer.Typer(
    name="revamp-ingest",
    help="Revamp (MAUDE Vigilance) idempotent FDA 510(k), Recall, and MAUDE ingestion CLI.",
    no_args_is_help=True,
)

DatabaseUrlOpt = Annotated[
    str | None, typer.Option("--database-url", help="Override DATABASE_URL.")
]
DataDirOpt = Annotated[
    Path | None, typer.Option("--data-dir", help="Override local data dir.")
]


def _resolve_settings(
    database_url: str | None = None,
    data_dir: Path | None = None,
) -> Settings:
    base = get_settings()
    updates: dict[str, object] = {}
    if database_url:
        updates["database_url"] = database_url
    if data_dir:
        updates["data_dir"] = data_dir
    return base.model_copy(update=updates) if updates else base


def _parse_csv_codes(raw: str | None) -> tuple[str, ...] | None:
    if not raw:
        return None
    codes = tuple(c.strip().upper() for c in raw.split(",") if c.strip())
    return codes or None


def _parse_years(raw: str) -> tuple[int, ...]:
    years = tuple(int(y.strip()) for y in raw.split(",") if y.strip())
    if not years:
        raise typer.BadParameter("Provide at least one 4-digit year, e.g. '2019,2020,2021'.")
    return years


@app.command("sync-510k")
def sync_510k_cmd(
    database_url: DatabaseUrlOpt = None,
    data_dir: DataDirOpt = None,
    product_codes: Annotated[
        str | None,
        typer.Option(
            "--product-codes",
            help="Optional comma-separated product codes to filter (default: all ~177k).",
        ),
    ] = None,
    force_download: Annotated[
        bool,
        typer.Option("--force-download", help="Re-download cached FDA zip archives."),
    ] = False,
) -> None:
    """Download and upsert the 5 official FDA pipe-delimited 510(k) clearance files."""
    settings = _resolve_settings(database_url=database_url, data_dir=data_dir)
    repo = create_repository(settings=settings)
    try:
        summary, _ = run_sync_510k(
            repo=repo,
            settings=settings,
            product_codes=_parse_csv_codes(product_codes),
            force_download=force_download,
        )
        typer.echo(json.dumps(summary, indent=2, default=str))
    finally:
        repo.close()


@app.command("sync-recalls")
def sync_recalls_cmd(
    mode: Annotated[
        Literal["api-slice", "bulk"],
        typer.Option("--mode", help="Ingestion mode: 'api-slice' (fast) or 'bulk' (streaming)."),
    ] = "api-slice",
    database_url: DatabaseUrlOpt = None,
    data_dir: DataDirOpt = None,
    product_codes: Annotated[
        str | None,
        typer.Option(
            "--product-codes",
            help="Comma-separated FDA product codes (default: FRN,CBK,OWB).",
        ),
    ] = None,
    min_year: Annotated[
        int, typer.Option("--min-year", help="Minimum recall initiation year.")
    ] = 2019,
    max_per_code: Annotated[
        int,
        typer.Option("--max-per-code", help="Max recall rows per product code (api-slice)."),
    ] = 300,
    force_download: Annotated[
        bool,
        typer.Option("--force-download", help="Re-download cached openFDA bulk zip archives."),
    ] = False,
) -> None:
    """Sync FDA `device/recall.json` joined 1:1 with `device/enforcement.json`."""
    settings = _resolve_settings(database_url=database_url, data_dir=data_dir)
    repo = create_repository(settings=settings)
    try:
        summary = run_sync_recalls(
            repo=repo,
            settings=settings,
            mode=mode,
            product_codes=_parse_csv_codes(product_codes),
            min_year=min_year,
            max_per_code=max_per_code,
            force_download=force_download,
        )
        typer.echo(json.dumps(summary, indent=2, default=str))
    finally:
        repo.close()


@app.command("sync-maude")
def sync_maude_cmd(
    mode: Annotated[
        Literal["api-slice", "bulk"],
        typer.Option("--mode", help="Ingestion mode: 'api-slice' (fast) or 'bulk' (streaming)."),
    ] = "api-slice",
    database_url: DatabaseUrlOpt = None,
    data_dir: DataDirOpt = None,
    product_codes: Annotated[
        str | None,
        typer.Option(
            "--product-codes",
            help="Comma-separated FDA product codes (default: FRN,CBK,OWB).",
        ),
    ] = None,
    years: Annotated[
        str,
        typer.Option("--years", help="Comma-separated MAUDE years to ingest."),
    ] = "2019,2020,2021,2022,2023,2024,2025",
    max_per_slice: Annotated[
        int,
        typer.Option("--max-per-slice", help="Max MDRs per recall K-number slice (api-slice)."),
    ] = 200,
    max_total: Annotated[
        int,
        typer.Option("--max-total", help="Total MDR cap across all slices (api-slice)."),
    ] = 4000,
    force_download: Annotated[
        bool,
        typer.Option("--force-download", help="Re-download cached openFDA bulk zip archives."),
    ] = False,
) -> None:
    """Sync MAUDE adverse events, calibrate watermarks, and rebuild entities/aliases."""
    settings = _resolve_settings(database_url=database_url, data_dir=data_dir)
    repo = create_repository(settings=settings)
    try:
        summary = run_sync_maude(
            repo=repo,
            settings=settings,
            mode=mode,
            product_codes=_parse_csv_codes(product_codes),
            years=_parse_years(years),
            max_per_slice=max_per_slice,
            max_total=max_total,
            force_download=force_download,
        )
        typer.echo(json.dumps(summary, indent=2, default=str))
    finally:
        repo.close()


@app.command("sync-all")
def sync_all_cmd(
    mode: Annotated[
        Literal["api-slice", "bulk"],
        typer.Option("--mode", help="Ingestion mode: 'api-slice' or 'bulk'."),
    ] = "api-slice",
    database_url: DatabaseUrlOpt = None,
    data_dir: DataDirOpt = None,
    product_codes: Annotated[
        str | None,
        typer.Option(
            "--product-codes",
            help="Comma-separated FDA product codes (default: FRN,CBK,OWB).",
        ),
    ] = None,
    years: Annotated[
        str,
        typer.Option("--years", help="Comma-separated MAUDE years to ingest."),
    ] = "2019,2020,2021,2022,2023,2024,2025",
    skip_510k: Annotated[
        bool,
        typer.Option("--skip-510k", help="Skip downloading/re-ingesting 510(k) files."),
    ] = False,
    embed: Annotated[
        bool,
        typer.Option("--embed", help="Compute deduplicated FastEmbed vectors after MAUDE ingest."),
    ] = False,
    max_per_code_recalls: Annotated[
        int,
        typer.Option("--max-per-code-recalls", help="Max recalls per product code (api-slice)."),
    ] = 300,
    max_per_slice: Annotated[
        int,
        typer.Option("--max-per-slice", help="Max MDRs per K-number slice (api-slice)."),
    ] = 200,
    max_total: Annotated[
        int,
        typer.Option("--max-total", help="Total MDR cap across all slices (api-slice)."),
    ] = 4000,
    force_download: Annotated[
        bool,
        typer.Option("--force-download", help="Re-download cached FDA zip archives."),
    ] = False,
) -> None:
    """Run the full idempotent DAG (510k -> recalls -> MAUDE -> watermarks -> entities)."""
    settings = _resolve_settings(database_url=database_url, data_dir=data_dir)
    repo = create_repository(settings=settings)
    try:
        summary = run_full_pipeline(
            repo=repo,
            settings=settings,
            mode=mode,
            product_codes=_parse_csv_codes(product_codes),
            years=_parse_years(years),
            skip_510k=skip_510k,
            embed=embed,
            max_per_code_recalls=max_per_code_recalls,
            max_per_slice_maude=max_per_slice,
            max_total_maude=max_total,
            force_download=force_download,
        )
        typer.echo(json.dumps(summary, indent=2, default=str))
    finally:
        repo.close()


@app.command("status")
def status_cmd(
    database_url: DatabaseUrlOpt = None,
    data_dir: DataDirOpt = None,
) -> None:
    """Display current ingestion counts, recall coverage, and watermark status."""
    settings = _resolve_settings(database_url=database_url, data_dir=data_dir)
    repo = create_repository(settings=settings)
    try:
        summary = get_ingest_status(repo=repo, settings=settings)
        typer.echo(json.dumps(summary, indent=2, default=str))
    finally:
        repo.close()


if __name__ == "__main__":
    app()
