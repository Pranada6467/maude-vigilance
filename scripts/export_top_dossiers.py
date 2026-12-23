#!/usr/bin/env python3
"""Batch-export Markdown, HTML, and headless-Chrome PDF dossiers for top resolved devices.

Selects top resolved devices balanced round-robin across `FRN`, `CBK`, and `OWB` from the
configured repository (default `data/revamp.db`) and writes `.md`, `.html`, and `.pdf`
artifacts plus an `index.json` manifest into `data/dossiers/` (gitignored).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

from revamp.config import Settings, get_settings
from revamp.db.factory import create_repository
from revamp.db.protocol import Repository
from revamp.dossier.pdf import render_pdf_from_html
from revamp.dossier.renderer import build_dossier_payload, render_html, render_markdown

_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")


def _slugify(value: str) -> str:
    cleaned = _SLUG_RE.sub("_", value.strip()).strip("_")
    return cleaned or "device"


def _select_balanced_top_entities(
    repo: Repository,
    product_codes: Sequence[str],
    limit: int,
) -> list[dict[str, Any]]:
    """Select up to `limit` top resolved entities balanced round-robin across `product_codes`."""
    per_code_lists: dict[str, list[dict[str, Any]]] = {}
    per_code_fetch = max(limit * 2, 10)
    for pc in product_codes:
        pc_clean = pc.strip().upper()
        if not pc_clean:
            continue
        rows = repo.list_top_entities(product_code=pc_clean, limit=per_code_fetch)
        # Prefer entities with a resolved 510(k) K-number and higher MDR count
        rows.sort(
            key=lambda r: (
                0 if r.get("k_number") else 1,
                -int(r.get("mdr_count") or 0),
                str(r.get("entity_id") or ""),
            )
        )
        per_code_lists[pc_clean] = rows

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    max_len = max((len(v) for v in per_code_lists.values()), default=0)
    for idx in range(max_len):
        for pc in product_codes:
            pc_clean = pc.strip().upper()
            rows = per_code_lists.get(pc_clean, [])
            if idx >= len(rows):
                continue
            row = rows[idx]
            ent_key = str(
                row.get("k_number")
                or row.get("entity_id")
                or f"{pc_clean}:{row.get('canonical_oem')}"
            )
            if ent_key in seen_ids:
                continue
            seen_ids.add(ent_key)
            selected.append(row)
            if len(selected) >= limit:
                return selected
    return selected


def export_top_dossiers(
    *,
    database_url: str | None = None,
    output_dir: Path = Path("data/dossiers"),
    product_codes: Sequence[str] = ("FRN", "CBK", "OWB"),
    limit: int = 3,
    as_of_date: date | None = None,
    chrome_bin: str | None = None,
    skip_pdf: bool = False,
) -> list[dict[str, Any]]:
    """Export Markdown, HTML, and optional headless-Chrome PDF dossiers for top devices."""
    base_settings = get_settings()
    settings: Settings = (
        base_settings.model_copy(update={"database_url": database_url})
        if database_url
        else base_settings
    )
    repo = create_repository(database_url=settings.database_url, settings=settings)
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: list[dict[str, Any]] = []

    try:
        repo.init_schema()
        entities = _select_balanced_top_entities(
            repo,
            product_codes=product_codes,
            limit=limit,
        )
        if not entities:
            raise RuntimeError(
                f"No resolved device entities found for product codes {list(product_codes)}."
            )

        for ent in entities:
            pc = str(ent.get("product_code") or "").strip().upper()
            k_num = str(ent.get("k_number") or "").strip().upper()
            oem = str(ent.get("canonical_oem") or "").strip()

            entity_query: str | dict[str, Any]
            if k_num:
                entity_query = k_num
                slug = f"{pc}_{_slugify(k_num)}_{_slugify(oem).lower()}"
            else:
                entity_query = {"product_code": pc, "brand_or_oem": oem or pc}
                slug = f"{pc}_{_slugify(oem or pc).lower()}"

            payload = build_dossier_payload(
                repo,
                entity_query=entity_query,
                as_of_date=as_of_date,
                settings=settings,
            )
            md_text = render_markdown(payload)
            html_text = render_html(payload)

            md_path = output_dir / f"{slug}.md"
            html_path = output_dir / f"{slug}.html"
            md_path.write_text(md_text, encoding="utf-8")
            html_path.write_text(html_text, encoding="utf-8")

            pdf_path: Path | None = None
            pdf_bytes_len = 0
            pdf_valid = False
            if not skip_pdf:
                pdf_bytes = render_pdf_from_html(html_text, chrome_bin=chrome_bin)
                pdf_valid = pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) >= 100
                if not pdf_valid:
                    raise RuntimeError(f"Generated PDF failed validation for {slug}.")
                pdf_path = output_dir / f"{slug}.pdf"
                pdf_path.write_bytes(pdf_bytes)
                pdf_bytes_len = len(pdf_bytes)

            exported.append(
                {
                    "slug": slug,
                    "product_code": pc,
                    "k_number": k_num or None,
                    "canonical_oem": payload.entity.canonical_oem,
                    "total_mdrs_as_of": payload.entity.total_mdrs_as_of,
                    "linked_recalls": len(payload.linked_recalls),
                    "clusters": len(payload.clusters),
                    "as_of_date": as_of_date.isoformat() if as_of_date else None,
                    "markdown_path": str(md_path),
                    "markdown_bytes": len(md_text.encode("utf-8")),
                    "html_path": str(html_path),
                    "html_bytes": len(html_text.encode("utf-8")),
                    "pdf_path": str(pdf_path) if pdf_path else None,
                    "pdf_bytes": pdf_bytes_len,
                    "pdf_valid_header": pdf_valid,
                }
            )
    finally:
        repo.close()

    manifest_path = output_dir / "index.json"
    manifest_path.write_text(json.dumps(exported, indent=2) + "\n", encoding="utf-8")
    return exported


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Batch-export Markdown, HTML, and headless-Chrome PDF dossiers for top "
            "resolved devices across FRN, CBK, and OWB."
        )
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Total number of top devices to export (round-robin across product codes).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/dossiers"),
        help="Output directory for exported dossier files (default: data/dossiers).",
    )
    parser.add_argument(
        "--database-url",
        type=str,
        default=None,
        help="Override DATABASE_URL (default: from settings / data/revamp.db).",
    )
    parser.add_argument(
        "--product-codes",
        type=str,
        default="FRN,CBK,OWB",
        help="Comma-separated FDA product codes (default: FRN,CBK,OWB).",
    )
    parser.add_argument(
        "--as-of-date",
        type=str,
        default=None,
        help="Optional ISO YYYY-MM-DD temporal cutoff date.",
    )
    parser.add_argument(
        "--chrome-bin",
        type=str,
        default=None,
        help="Optional Chrome/Chromium binary path override.",
    )
    parser.add_argument(
        "--skip-pdf",
        action="store_true",
        help="Skip headless-Chrome PDF rendering (export Markdown + HTML only).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    codes = tuple(c.strip().upper() for c in args.product_codes.split(",") if c.strip())
    if not codes:
        parser.error("--product-codes must contain at least one product code.")
    if args.limit < 1:
        parser.error("--limit must be >= 1.")

    as_of = date.fromisoformat(args.as_of_date) if args.as_of_date else None
    results = export_top_dossiers(
        database_url=args.database_url,
        output_dir=args.output_dir,
        product_codes=codes,
        limit=args.limit,
        as_of_date=as_of,
        chrome_bin=args.chrome_bin,
        skip_pdf=args.skip_pdf,
    )
    print(json.dumps({"exported_count": len(results), "dossiers": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
