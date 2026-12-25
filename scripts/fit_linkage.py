"""Fit and score the table that links reports to manufacturers.

    uv run python scripts/fit_linkage.py fit     # reports received 2019-2022 -> linkage.json
    uv run python scripts/fit_linkage.py score   # reports received 2023-2025, held out

docs/BENCHMARK.md states the split, the measures and the target. `score` leaves out every report in
the released database, because those were read while the rules were being designed.
"""

from __future__ import annotations

import csv
import gzip
import json
import sqlite3
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
from fetch_benchmark_data import APP_CODES, BENCH_DIR, WORKERS

from revamp.ingest.entity_resolution import canonicalize_oem_name
from revamp.ingest.fda_510k import load_cached_510k_lookup
from revamp.ingest.linkage import (
    TABLE_PATH,
    DeviceFields,
    ManufacturerLinker,
    fit_table,
    reporting_site,
)
from revamp.ingest.maude import extract_filed_oem_fields
from revamp.ingest.openfda import stream_zip_items

FIT_YEARS, HELD_OUT_YEARS = range(2019, 2023), range(2023, 2026)
RESULT = Path("docs/linkage-result.json")
SHEET = Path("docs/manufacturer-review-sheet.csv")
TARGET = 0.95


class Row(NamedTuple):
    key: str
    fields: DeviceFields
    k_number: str
    address: str


def _read(part: Path) -> list[Row]:
    rows = []
    with gzip.open(part, "rt", encoding="utf-8") as lines:
        for line in lines:
            raw = json.loads(line)
            device = next(
                (d for d in raw["device"] if d.get("device_report_product_code") in APP_CODES), None
            )
            if device is None:
                continue
            name, k_number = extract_filed_oem_fields(raw)
            fields = DeviceFields(
                name,
                raw.get("report_number", ""),
                device["device_report_product_code"],
                device.get("brand_name", ""),
                device.get("model_number", ""),
            )
            place = ("manufacturer_d_address_1", "manufacturer_d_city", "manufacturer_d_state")
            address = ", ".join(device[key] for key in place if device.get(key))
            rows.append(Row(raw["mdr_report_key"], fields, k_number, address))
    return rows


def read_reports(years: Iterable[int]) -> Iterator[Row]:
    wanted = {str(year) for year in years}
    parts = [p for p in sorted((BENCH_DIR / "parts").glob("*.gz")) if p.name[:4] in wanted]
    seen: set[str] = set()
    with ProcessPoolExecutor(WORKERS) as pool:
        for rows in pool.map(_read, parts):
            for row in rows:
                if row.key not in seen:
                    seen.add(row.key)
                    yield row


def clearance_holders() -> dict[str, str]:
    clearances = load_cached_510k_lookup(Path("data"))
    return {k: canonicalize_oem_name(c.applicant) for k, c in clearances.items()}


def known_firms() -> set[str]:
    """Firms with a clearance or a registered product under the app's three device codes."""
    names = {
        c.applicant for c in load_cached_510k_lookup(Path("data"), product_codes=APP_CODES).values()
    }
    for path in sorted(BENCH_DIR.glob("registration-*.zip")):
        for listing in stream_zip_items(path):
            if any(p.get("product_code") in APP_CODES for p in listing.get("products") or []):
                site = listing["registration"]
                names.add(site.get("name") or "")
                names.add((site.get("owner_operator") or {}).get("firm_name") or "")
    return {canonicalize_oem_name(name) for name in names} - {""}


def fit() -> None:
    holders = clearance_holders()
    rows = ((row.fields, holders.get(row.k_number, "")) for row in read_reports(FIT_YEARS))
    table = fit_table(rows, known_firms())
    TABLE_PATH.write_text(
        json.dumps(table, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    print({basis: len(keys) for basis, keys in table["holders"].items()}, len(table["sites"]))


def summarize(rows: list[tuple[str, bool, bool]]) -> dict[str, object]:
    """Score `(site, new answer right, name-only answer right)` rows.

    Reports from one site are not independent, so intervals resample whole sites.
    """
    sites: dict[str, list[int]] = {}
    for site, new, old in rows:
        counts = sites.setdefault(site, [0, 0, 0])
        counts[0] += 1
        counts[1] += new
        counts[2] += old
    table = np.array(list(sites.values()), dtype=float)
    picks = np.random.default_rng(42).integers(0, len(table), size=(2000, len(table)))
    sums = table[picks].sum(axis=1)
    rates = table[:, 1:] / table[:, :1]
    macro = rates[picks].mean(axis=1)

    def interval(values: np.ndarray) -> list[float]:
        return [round(float(np.quantile(values, q)), 4) for q in (0.025, 0.975)]

    total = table.sum(axis=0)
    return {
        "reports": int(total[0]),
        "sites": len(table),
        "accuracy": round(total[1] / total[0], 4),
        "accuracy_interval": interval(sums[:, 1] / sums[:, 0]),
        "name_only": round(total[2] / total[0], 4),
        "gain_interval": interval((sums[:, 1] - sums[:, 2]) / sums[:, 0]),
        "site_average": round(float(rates[:, 0].mean()), 4),
        "site_average_interval": interval(macro[:, 0]),
        "site_average_name_only": round(float(rates[:, 1].mean()), 4),
        "site_average_gain_interval": interval(macro[:, 0] - macro[:, 1]),
    }


def score() -> None:
    linker = ManufacturerLinker(json.loads(TABLE_PATH.read_text(encoding="utf-8")))
    holders = clearance_holders()
    with sqlite3.connect("data/revamp.db") as released:
        seen = {key for (key,) in released.execute("SELECT mdr_report_key FROM maude_events")}
    rows = [row for row in read_reports(HELD_OUT_YEARS) if row.key not in seen]

    hidden_name, sure, choice, new_brand = [], [], [], []
    answered = with_holder = 0
    unclear: list[Row] = []
    basis: Counter[str] = Counter()
    for row in rows:
        fields = row.fields
        site = reporting_site(fields.report_number)
        name = canonicalize_oem_name(fields.manufacturer)
        if name in linker.firms and site:
            blank = linker.reporting("", fields.report_number)
            hidden_name.append((site, blank.basis == "reporting site", blank.name == name))
        holder = holders.get(row.k_number)
        if not holder:
            reporter = linker.reporting(fields.manufacturer, fields.report_number)
            basis[reporter.basis] += 1
            if reporter.basis != "filed name":
                unclear.append(row)
            continue
        with_holder += 1
        found = linker.clearance_holder(fields)
        names = [candidate.name for candidate in found.candidates]
        result = (site, bool(names) and names[0] == holder, name == holder)
        (sure if found.sure else choice).append(
            result if found.sure else (site, holder in names, name == holder)
        )
        if found.basis != "brand":
            new_brand.append((site, holder in names, name == holder))
    answered = [(site, right, False) for site, given, right in hidden_name if given]
    result = {
        "held_out_reports": len(rows),
        "without_a_valid_clearance": sum(basis.values()),
        "reporting_manufacturer_basis": dict(basis),
        "site_answers_when_the_name_is_hidden": {
            "answered_share": round(len(answered) / len(hidden_name), 4),
            **summarize(answered),
        },
        "sure_share": round(len(sure) / with_holder, 4),
        "sure_clearance_holder": summarize(sure),
        "offered_as_a_choice": summarize(choice),
        "brand_not_in_table": summarize(new_brand),
    }
    checks = ("site_answers_when_the_name_is_hidden", "sure_clearance_holder")
    result["passed"] = all(
        result[check]["accuracy_interval"][0] >= TARGET and result[check]["site_average"] >= TARGET
        for check in checks
    )
    RESULT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    _write_sheet(unclear)
    print(json.dumps(result, indent=1))


def _write_sheet(rows: list[Row], size: int = 60) -> None:
    """Give a person the unclear reports to label. Our own answers are left out on purpose."""
    order = np.random.default_rng(42).permutation(len(rows))[:size]
    with SHEET.open("w", encoding="utf-8", newline="") as out:
        sheet = csv.writer(out)
        sheet.writerow(
            [
                "mdr_report_key",
                "report_number",
                "product_code",
                "filed_name",
                "filed_address",
                "brand",
                "model",
                "who_reported_it",
                "who_holds_the_clearance",
                "how_sure_1_to_3",
                "source_checked",
            ]
        )
        for i in sorted(order):
            fields = rows[i].fields
            sheet.writerow(
                [
                    rows[i].key,
                    fields.report_number,
                    fields.product_code,
                    fields.manufacturer,
                    rows[i].address,
                    fields.brand,
                    fields.model,
                    "",
                    "",
                    "",
                    "",
                ]
            )


if __name__ == "__main__":
    {"fit": fit, "score": score}[sys.argv[1]]()
