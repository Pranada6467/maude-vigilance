#!/usr/bin/env python3
"""Measure every figure about the data that the documents quote, and write them to one file.

    uv run python scripts/measure_facts.py          # the local databases only, keeps the FDA part
    uv run python scripts/measure_facts.py --fda    # also ask openFDA for its current totals

Measures the full database and the sample, whichever are in `data/`, and keeps what it has for the
other. Writes `docs/facts.json` and the block in SPEC.md that shows it. `tests/test_claims.py`
checks that the two agree, that the README quotes the same figures, and, where the sample is
present, that measuring it again gives the same result.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import date
from pathlib import Path
from typing import Any

from revamp.config import get_settings
from revamp.db.sqlite_store import SQLiteRepository
from revamp.ingest.openfda import get_json, open_client

ROOT = Path(__file__).resolve().parents[1]
DATABASES = {
    "full_database": ROOT / "data" / "full.db",
    "sample_database": ROOT / "data" / "revamp.db",
}
FACTS = ROOT / "docs" / "facts.json"
START, END = "<!-- facts: written by scripts/measure_facts.py -->", "<!-- end of facts -->"
CODES = {
    "FRN": "Infusion pumps",
    "CBK": "Facility ventilators",
    "OWB": "Interventional fluoroscopic X-ray",
}
_API = "https://api.fda.gov/device"


def measure_database(path: Path) -> dict[str, Any]:
    repo = SQLiteRepository(path)
    fingerprint = repo.data_sha256()
    repo.close()
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:

        def one(sql: str) -> Any:
            return conn.execute(sql).fetchone()[0]

        rows = conn.execute(
            "SELECT product_code, SUM(NOT leakage_flagged), SUM(leakage_flagged) "
            "FROM maude_events GROUP BY 1"
        )
        by_code = {code: {"searchable": clean, "hidden": hidden} for code, clean, hidden in rows}
        repeating, problems_are_kept = 0, False
        for (raw,) in conn.execute("SELECT raw_json FROM maude_raw_snapshots"):
            record = json.loads(raw)
            problems_are_kept |= "product_problems" in record
            problems = record.get("product_problems") or []
            repeating += len(problems) != len(set(problems))
        out_of_order = days = highest = 0
        for lowest, top in conn.execute(
            "SELECT MIN(earliest_text_key), MAX(earliest_text_key) FROM maude_events "
            "WHERE earliest_text_key IS NOT NULL AND NOT leakage_flagged "
            "GROUP BY date_received ORDER BY date_received"
        ):
            days += 1
            out_of_order += lowest < highest
            highest = max(highest, top)
        recall_devices = [
            json.loads(k) for (k,) in conn.execute("SELECT k_numbers_json FROM recall_events")
        ]
        return {
            "content_sha256": fingerprint,
            "reports": one("SELECT COUNT(*) FROM maude_events"),
            "reports_by_code": by_code,
            "first_received": one("SELECT MIN(date_received) FROM maude_events"),
            "last_received": one("SELECT MAX(date_received) FROM maude_events"),
            "reports_repeating_a_problem_code": (
                repeating if problems_are_kept else None  # The full database leaves them out.
            ),
            "days_with_reports": days,
            "days_with_a_key_below_an_earlier_day": out_of_order,
            "clearances": one("SELECT COUNT(*) FROM fda_510k_clearances"),
            "recalls": len(recall_devices),
            "recalls_without_a_k_number": sum(not k for k in recall_devices),
            "reports_naming_a_recall_in_box_h9": one(
                "SELECT COUNT(DISTINCT mdr_report_key) FROM box_h9_links"
            ),
            "distinct_narratives": one("SELECT COUNT(*) FROM text_embeddings"),
        }


def measure_openfda() -> dict[str, Any]:
    settings = get_settings()
    period = "date_received:[2019-01-01 TO 2025-12-31]"
    with open_client(60.0) as client:

        def ask(endpoint: str, search: str) -> dict[str, Any]:
            reply = get_json(
                client, settings, f"{_API}/{endpoint}.json", {"search": search, "limit": 1}
            )
            return reply or {"meta": {"results": {"total": 0}}, "results": [{}]}

        def total(endpoint: str, search: str) -> int:
            return ask(endpoint, search)["meta"]["results"]["total"]

        first = ask("event", f"device.device_report_product_code:FRN AND {period}")
        return {
            "asked_on": date.today().isoformat(),
            "event_data_updated": first["meta"]["last_updated"],
            "period": "2019-2025",
            "search": f"device.device_report_product_code:<code> AND {period}",
            "reports_by_code": {
                code: total("event", f"device.device_report_product_code:{code} AND {period}")
                for code in CODES
            },
            "event_texts_with_a_date": total("event", "_exists_:mdr_text.date_report"),
            "enforcement_reports": total("enforcement", "_exists_:recall_number"),
            "enforcement_reports_with_a_device_code": total(
                "enforcement", "_exists_:openfda.product_code"
            ),
            "clearances_listed_on_one_pump_recall": len(
                ask("recall", "product_code:FRN")["results"][0]
                .get("openfda", {})
                .get("k_number", [])
            ),
        }


def render(facts: dict[str, Any]) -> str:
    full, sample, fda = facts["full_database"], facts["sample_database"], facts["openfda"]

    def counted(name: str) -> list[str]:
        return [
            "not stored" if data[name] is None else f"{data[name]:,}" for data in (full, sample)
        ]

    lines = [
        START,
        f"| Code | Devices | FDA reports, {fda['period']} | Full: searchable | Full: hidden "
        "| Sample: searchable | Sample: hidden |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code, name in CODES.items():
        here = [
            f"{data['reports_by_code'][code][kind]:,}"
            for data in (full, sample)
            for kind in ("searchable", "hidden")
        ]
        total = f"{fda['reports_by_code'][code]:,}"
        lines.append(f"| `{code}` | {name} | {' | '.join([total, *here])} |")
    lines += [
        "",
        f"FDA totals: openFDA, data of {fda['event_data_updated']}, asked on {fda['asked_on']}. "
        f"Content SHA-256: full `{full['content_sha256'][:12]}…`, "
        f"sample `{sample['content_sha256'][:12]}…`.",
        "",
        "| Measured | Full | Sample |",
        "| --- | ---: | ---: |",
        *(
            f"| {label} | {' | '.join(values)} |"
            for label, values in {
                "Reports": counted("reports"),
                "Received": [
                    f"{data['first_received']} to {data['last_received']}"
                    for data in (full, sample)
                ],
                "Reports whose raw record repeats a problem code": counted(
                    "reports_repeating_a_problem_code"
                ),
                "Days that contain a text key below one from an earlier day": [
                    f"{data['days_with_a_key_below_an_earlier_day']:,} "
                    f"of {data['days_with_reports']:,}"
                    for data in (full, sample)
                ],
                "510(k) clearances": counted("clearances"),
                "Recalls, and how many name no K-number": [
                    f"{data['recalls']:,}, {data['recalls_without_a_k_number']:,}"
                    for data in (full, sample)
                ],
                "Reports that name a recall in Box H9": counted(
                    "reports_naming_a_recall_in_box_h9"
                ),
                "Distinct narratives, each embedded once": counted("distinct_narratives"),
            }.items()
        ),
        "",
        "| Asked of openFDA | Value |",
        "| --- | ---: |",
        f"| Event reports whose texts have a date | {fda['event_texts_with_a_date']:,} |",
        "| Enforcement reports, and how many have a product code "
        f"| {fda['enforcement_reports']:,}, {fda['enforcement_reports_with_a_device_code']:,} |",
        "| Clearances listed on one infusion pump recall "
        f"| {fda['clearances_listed_on_one_pump_recall']:,} |",
        END,
    ]
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    facts = json.loads(FACTS.read_text(encoding="utf-8")) if FACTS.is_file() else {}
    facts |= {name: measure_database(path) for name, path in DATABASES.items() if path.is_file()}
    if "--fda" in argv or "openfda" not in facts:
        facts["openfda"] = measure_openfda()
    FACTS.write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    spec = ROOT / "SPEC.md"
    before, start, rest = spec.read_text(encoding="utf-8").partition(START)
    after = rest.partition(END)[2]
    if not start:
        raise SystemExit("SPEC.md has no facts markers")
    spec.write_text(before + render(facts) + after, encoding="utf-8")
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
