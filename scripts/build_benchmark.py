"""Build the date-fair search benchmark from the files `fetch_benchmark_data.py` saved.

Writes `data/benchmark/cases.json` (which reports each recall is scored on) and
`data/benchmark/reports.jsonl.gz` (those reports). No search method runs here, so the pools cannot
depend on any score. docs/BENCHMARK.md states the rules and why they were chosen.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import pickle
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from itertools import islice
from pathlib import Path
from typing import Any

from fetch_benchmark_data import APP_CODES, BENCH_DIR, SISTER_CODES

from revamp.eval.dataset import HOLDOUT_FROM_YEAR, _group_recalls_by_res_event, _is_class_i_or_ii
from revamp.ingest.h9_parser import parse_box_h9
from revamp.ingest.leakage import compute_text_sha256
from revamp.ingest.maude import transform_maude_event
from revamp.ingest.openfda import stream_zip_items
from revamp.ingest.recalls import join_recall_and_enforcement

WINDOW_DAYS = 30
MIN_POSITIVES = 5
MAX_POSITIVES = 25
NEGATIVES_PER_POSITIVE = 4
H9_WINDOW_DAYS = 45
WORKERS = 4
# New recalls on the app's own devices, and recalls on other devices from three in ten firms.
TEST_APP, TEST_OTHER = "test-app-devices", "test-other-devices"

# Every recall that the published evaluation has scored or listed. They were seen, so they can be
# used for development but never as the fresh test.
SEEN_RECALLS = frozenset(
    [
        "84579",
        "87387",
        "87838",
        "88071",
        "89044",
        "89437",
        "89820",
        "89913",
        "90076",
        "91293",
        "91874",
        "92048",
        "93105",
        "93106",
        "93474",
        "93734",
        "94124",
        "94228",
        "94589",
        "96620",
        "96774",
        "97502",
    ]
)


@dataclass(frozen=True, slots=True)
class Report:
    key: str
    k_number: str
    received: int
    text_sha256: str
    recalls: frozenset[str]
    part: str


def order(*parts: str) -> str:
    """A fixed pseudo-random order that depends only on public ids."""
    return hashlib.sha256(":".join(("benchmark-v1", *parts)).encode()).hexdigest()


def load_recalls() -> dict[str, dict[str, Any]]:
    with gzip.open(BENCH_DIR / "recalls.jsonl.gz", "rt", encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]
    numbers = {str(row.get("product_res_number", "")).upper() for row in rows}
    events = {str(row.get("res_event_number", "")) for row in rows}
    enforcement = [
        row
        for row in stream_zip_items(BENCH_DIR / "enforcement.zip")
        if row.get("recall_number", "").upper() in numbers or row.get("event_id") in events
    ]
    joined = join_recall_and_enforcement(rows, enforcement, product_codes=())
    recalls = {}
    for group in _group_recalls_by_res_event(joined):
        began = group.initiation_date
        if began is None or not 2019 <= began.year < HOLDOUT_FROM_YEAR:
            continue
        if group.classification and not _is_class_i_or_ii(group.classification):
            continue
        recalls[group.res_event_number] = {
            "id": group.res_event_number,
            "recall_numbers": group.recall_numbers,
            "k_numbers": group.k_numbers,
            "fei": group.firm_fei_number,
            "began": began.isoformat(),
            "firm": group.canonical_oem,
            "product_code": group.product_code,
            "query": group.reason_for_recall or group.root_cause_description,
        }
    return recalls


class Linker:
    """Find the recalls that a Box H9 value names, by the rule the app uses."""

    def __init__(self, recalls: dict[str, dict[str, Any]]) -> None:
        self.ids = set(recalls)
        self.by_number = {n: rid for rid, r in recalls.items() for n in r["recall_numbers"]}
        self.by_firm: dict[str, list[tuple[date, str]]] = defaultdict(list)
        for rid, recall in recalls.items():
            if recall["fei"]:
                self.by_firm[recall["fei"]].append((date.fromisoformat(recall["began"]), rid))

    def __call__(self, box_h9: str) -> frozenset[str]:
        found = set()
        for link in parse_box_h9(box_h9):
            if link.link_type == "z_number":
                found.add(self.by_number.get(link.normalized_id))
            elif link.link_type == "res_event":
                found.add(link.normalized_id if link.normalized_id in self.ids else None)
            elif link.cr_date:
                found |= {
                    rid
                    for began, rid in self.by_firm.get(link.fei_number, ())
                    if abs((link.cr_date - began).days) <= H9_WINDOW_DAYS
                }
        return frozenset(found - {None})


def scan(part: Path, linker: Linker, k_numbers: frozenset[str]) -> list[Report]:
    """Read one file, keeping only reports that search could return for a recalled device.

    The result is saved, because reading all 181 files takes minutes. Delete `scan/` to redo it.
    """
    saved = BENCH_DIR / "scan" / f"{part.name}.pickle"
    if saved.exists():
        return pickle.loads(saved.read_bytes())
    reports = []
    with gzip.open(part, "rt", encoding="utf-8") as lines:
        for line in lines:
            raw = json.loads(line)
            recalls = linker(raw.get("removal_correction_number", ""))
            if not recalls and raw.get("pma_pmn_number", "").strip().upper() not in k_numbers:
                continue
            bundle = transform_maude_event(raw)
            if bundle is None or bundle.event.leakage_flagged:
                continue
            event = bundle.event
            if not event.pma_pmn_number or not event.earliest_description.strip():
                continue
            reports.append(
                Report(
                    event.mdr_report_key,
                    event.pma_pmn_number,
                    event.date_received.toordinal(),
                    compute_text_sha256(event.earliest_description),
                    recalls,
                    part.name,
                )
            )
    saved.parent.mkdir(exist_ok=True)
    saved.write_bytes(pickle.dumps(reports))
    return reports


def _distinct(reports: list[Report], recall_id: str) -> Iterator[Report]:
    """Go through reports in a fixed random order, skipping repeats of the same narrative."""
    seen: set[str] = set()
    for report in sorted(reports, key=lambda r: order(recall_id, r.key)):
        if report.text_sha256 not in seen:
            seen.add(report.text_sha256)
            yield report


def build_case(
    recall: dict[str, Any], linked: list[Report], by_device: dict[str, list[Report]]
) -> dict[str, Any] | None:
    """Give every correct report four others on the same K-number received within 30 days."""
    used_texts: set[str] = set()
    positives: list[str] = []
    negatives: list[str] = []
    for positive in _distinct(linked, recall["id"]):
        if len(positives) == MAX_POSITIVES:
            break
        # "EXEMPT" is filed for thousands of unrelated devices, so it does not mean the same one.
        if not any(character.isdigit() for character in positive.k_number):
            continue
        nearby = [
            r
            for r in by_device[positive.k_number]
            if abs(r.received - positive.received) <= WINDOW_DAYS
            and recall["id"] not in r.recalls
            and r.text_sha256 not in used_texts
        ]
        partners = list(islice(_distinct(nearby, recall["id"]), NEGATIVES_PER_POSITIVE))
        if len(partners) < NEGATIVES_PER_POSITIVE:
            continue
        positives.append(positive.key)
        negatives += [r.key for r in partners]
        used_texts |= {r.text_sha256 for r in partners}
    if len(positives) < MIN_POSITIVES or not recall["query"].strip():
        return None
    return {**recall, "positives": sorted(positives), "negatives": sorted(negatives)}


def split_of(recall: dict[str, Any], codes: set[str]) -> str:
    """Name the split a recall belongs to. Only its id, firm and device codes are read."""
    if codes & set(APP_CODES):
        return "development" if recall["id"] in SEEN_RECALLS else TEST_APP
    if codes & set(SISTER_CODES):
        return "development"
    held_out = int(order("firm", recall["firm"])[:8], 16) % 10 < 3
    return TEST_OTHER if held_out else "development"


def drop_shared(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Leave out a fresh recall if a correct report of it was also one in development."""
    developed = {k for c in cases if c["split"] == "development" for k in c["positives"]}
    return [
        case
        for case in cases
        if case["split"] == "development" or not developed.intersection(case["positives"])
    ]


def main() -> None:
    recalls = load_recalls()
    linker = Linker(recalls)
    recalled = frozenset(k for r in recalls.values() for k in r["k_numbers"])
    parts = sorted((BENCH_DIR / "parts").glob("*.jsonl.gz"))
    linked: dict[str, list[Report]] = defaultdict(list)
    by_device: dict[str, list[Report]] = defaultdict(list)
    seen: set[str] = set()
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(scan, part, linker, recalled) for part in parts]
        for job in jobs:
            for report in job.result():
                if report.key in seen:
                    continue
                seen.add(report.key)
                by_device[report.k_number].append(report)
                for recall_id in report.recalls:
                    linked[recall_id].append(report)
    cases = [
        case
        for recall_id in sorted(linked)
        if (case := build_case(recalls[recall_id], linked[recall_id], by_device))
    ]
    codes = _codes_by_recall()
    for case in cases:
        case["split"] = split_of(case, codes[case["id"]])
    cases = drop_shared(cases)
    wanted = {key for case in cases for key in (*case["positives"], *case["negatives"])}
    where = {r.key: r.part for reports in by_device.values() for r in reports if r.key in wanted}
    _write(cases, where)
    counts: dict[str, int] = defaultdict(int)
    for case in cases:
        counts[case["split"]] += 1
    print(f"{len(parts)} files, {len(recalls)} recalls, {len(linked)} named in Box H9")
    print(f"{len(cases)} cases {dict(counts)}, {len(wanted)} reports")


def _codes_by_recall() -> dict[str, set[str]]:
    codes: dict[str, set[str]] = defaultdict(set)
    with gzip.open(BENCH_DIR / "recalls.jsonl.gz", "rt", encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            codes[str(row.get("res_event_number"))].add(str(row.get("product_code")))
    return codes


def _write(cases: list[dict[str, Any]], where: dict[str, str]) -> None:
    by_part: dict[str, set[str]] = defaultdict(set)
    for key, part in where.items():
        by_part[part].add(key)
    with gzip.open(BENCH_DIR / "reports.jsonl.gz", "wt", encoding="utf-8") as out:
        for part, keys in sorted(by_part.items()):
            with gzip.open(BENCH_DIR / "parts" / part, "rt", encoding="utf-8") as lines:
                out.writelines(line for line in lines if json.loads(line)["mdr_report_key"] in keys)
    (BENCH_DIR / "cases.json").write_text(json.dumps(cases, indent=0) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
