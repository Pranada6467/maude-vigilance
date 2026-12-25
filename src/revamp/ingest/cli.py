"""Command line (`revamp-ingest`) for loading FDA 510(k), recall and MAUDE data."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import typer

from revamp.config import Settings, get_settings
from revamp.db.factory import create_repository
from revamp.db.repository import Repository
from revamp.ingest.maude import MAUDE_YEARS
from revamp.ingest.pipeline import (
    get_ingest_status,
    run_full_pipeline,
    run_sync_510k,
    run_sync_maude,
    run_sync_recalls,
)

app = typer.Typer(
    name="revamp-ingest",
    help="Load FDA 510(k), recall and MAUDE data. Every command can be run again safely.",
    no_args_is_help=True,
)

DatabaseUrlOpt = Annotated[
    str | None, typer.Option("--database-url", help="Override DATABASE_URL.")
]
DataDirOpt = Annotated[
    Path | None, typer.Option("--data-dir", help="Override local data dir.")
]
ModeOpt = Annotated[
    Literal["api-slice", "bulk"],
    typer.Option("--mode", help="'api-slice' (a recall-selected sample) or 'bulk' (every report)."),
]
ProductCodesOpt = Annotated[
    str | None,
    typer.Option(
        "--product-codes", help="Comma-separated FDA product codes (default: FRN,CBK,OWB)."
    ),
]
YearsOpt = Annotated[
    str, typer.Option("--years", help="Comma-separated MAUDE years to ingest.")
]
MaxPerSliceOpt = Annotated[
    int, typer.Option("--max-per-slice", help="Max MDRs per K-number slice (api-slice).")
]
MaxTotalOpt = Annotated[
    int, typer.Option("--max-total", help="Total MDR cap across all slices (api-slice).")
]
ForceDownloadOpt = Annotated[
    bool, typer.Option("--force-download", help="Re-download cached FDA zip archives.")
]
_ALL_YEARS = ",".join(str(year) for year in MAUDE_YEARS)


@contextmanager
def _open(database_url: str | None, data_dir: Path | None) -> Iterator[tuple[Repository, Settings]]:
    updates: dict[str, object] = {}
    if database_url:
        updates["database_url"] = database_url
    if data_dir:
        updates["data_dir"] = data_dir
    settings = get_settings().model_copy(update=updates)
    repo = create_repository(settings=settings)
    try:
        yield repo, settings
    finally:
        repo.close()


def _print(summary: dict[str, Any]) -> None:
    typer.echo(json.dumps(summary, indent=2, default=str))


def _parse_csv_codes(raw: str | None) -> tuple[str, ...] | None:
    return tuple(c.strip().upper() for c in (raw or "").split(",") if c.strip()) or None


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
    force_download: ForceDownloadOpt = False,
) -> None:
    """Download and upsert the 5 official FDA pipe-delimited 510(k) clearance files."""
    with _open(database_url, data_dir) as (repo, settings):
        summary, _ = run_sync_510k(
            repo=repo,
            settings=settings,
            product_codes=_parse_csv_codes(product_codes),
            force_download=force_download,
        )
        _print(summary)


@app.command("sync-recalls")
def sync_recalls_cmd(
    mode: ModeOpt = "api-slice",
    database_url: DatabaseUrlOpt = None,
    data_dir: DataDirOpt = None,
    product_codes: ProductCodesOpt = None,
    min_year: Annotated[
        int, typer.Option("--min-year", help="Minimum recall initiation year.")
    ] = 2019,
    max_per_code: Annotated[
        int,
        typer.Option("--max-per-code", help="Max recall rows per product code (api-slice)."),
    ] = 300,
    force_download: ForceDownloadOpt = False,
) -> None:
    """Sync FDA `device/recall.json` joined 1:1 with `device/enforcement.json`."""
    with _open(database_url, data_dir) as (repo, settings):
        _print(
            run_sync_recalls(
                repo=repo,
                settings=settings,
                mode=mode,
                product_codes=_parse_csv_codes(product_codes),
                min_year=min_year,
                max_per_code=max_per_code,
                force_download=force_download,
            )
        )


@app.command("sync-maude")
def sync_maude_cmd(
    mode: ModeOpt = "api-slice",
    database_url: DatabaseUrlOpt = None,
    data_dir: DataDirOpt = None,
    product_codes: ProductCodesOpt = None,
    years: YearsOpt = _ALL_YEARS,
    max_per_slice: MaxPerSliceOpt = 200,
    max_total: MaxTotalOpt = 4000,
    force_download: ForceDownloadOpt = False,
) -> None:
    """Sync MAUDE adverse events, calibrate watermarks, and rebuild entities/aliases."""
    with _open(database_url, data_dir) as (repo, settings):
        _print(
            run_sync_maude(
                repo=repo,
                settings=settings,
                mode=mode,
                product_codes=_parse_csv_codes(product_codes),
                years=_parse_years(years),
                max_per_slice=max_per_slice,
                max_total=max_total,
                force_download=force_download,
            )
        )


@app.command("sync-all")
def sync_all_cmd(
    mode: ModeOpt = "api-slice",
    database_url: DatabaseUrlOpt = None,
    data_dir: DataDirOpt = None,
    product_codes: ProductCodesOpt = None,
    years: YearsOpt = _ALL_YEARS,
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
    max_per_slice: MaxPerSliceOpt = 200,
    max_total: MaxTotalOpt = 4000,
    force_download: ForceDownloadOpt = False,
) -> None:
    """Load everything in order: 510(k), recalls, MAUDE, watermarks, entities."""
    with _open(database_url, data_dir) as (repo, settings):
        _print(
            run_full_pipeline(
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
        )


@app.command("status")
def status_cmd(database_url: DatabaseUrlOpt = None, data_dir: DataDirOpt = None) -> None:
    """Show how much data is loaded and the latest watermark."""
    with _open(database_url, data_dir) as (repo, settings):
        _print(get_ingest_status(repo=repo, settings=settings))


if __name__ == "__main__":
    app()
