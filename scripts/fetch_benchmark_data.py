"""Fetch the public FDA data behind the search and manufacturer benchmarks, without an API key.

Downloads the recall and registration files (about 450 MB). Then streams the 2019-2025 device event
files of download.open.fda.gov (about 11.4 GB) and keeps a trimmed copy of the reports that may be
needed. Those archives are never stored.

Kept: every report on the device kinds in `SCOPE_CODES`; every report of any device whose Box H9
names a recall; and one in five of the other reports whose K-number was recalled in 2019-2025.

Files of 2026 are never requested, and recalls initiated in 2026 are dropped as they are read.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
import time
import zlib
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

from revamp.config import get_settings
from revamp.ingest.h9_parser import parse_box_h9
from revamp.ingest.openfda import download_file, list_partitions, stream_zip_items

BENCH_DIR = Path("data/benchmark")
# The app's three codes, then the other hospital devices FDA regulates under the same three
# sections (880.5725 infusion pumps, 868.5895 ventilators, 892.1650 fluoroscopes).
APP_CODES = ("FRN", "CBK", "OWB")
SISTER_CODES = tuple(["MEA", "LZH", "MEB", "MRZ", "PHC", "MNS", "MNT", "NOU", "JAA", "OXO", "RCC"])
SCOPE_CODES = frozenset((*APP_CODES, *SISTER_CODES))
FIRST_YEAR, LAST_YEAR = 2019, 2025
SAMPLE_ONE_IN = 5
WORKERS = 4

_RECORD_BREAK = b"\n    },\n    {\n"
_CODE = re.compile(rb'"device_report_product_code": "([A-Z]{3})"')
_K = re.compile(rb'"pma_pmn_number": "[^"]*?(K\d{6})')
_H9 = re.compile(rb'"removal_correction_number": "([^"]*\d{4}[^"]*)"')
_REPORT_FIELDS = [
    "mdr_report_key",
    "report_number",
    "date_received",
    "date_of_event",
    "event_type",
    "pma_pmn_number",
    "product_problems",
    "removal_correction_number",
    "date_changed",
    "remedial_action",
    "manufacturer_name",
    "manufacturer_g1_name",
    "report_source_code",
]
_DEVICE_FIELDS = [
    "device_report_product_code",
    "brand_name",
    "generic_name",
    "manufacturer_d_name",
    "manufacturer_d_address_1",
    "manufacturer_d_city",
    "manufacturer_d_state",
    "manufacturer_d_country",
    "model_number",
    "catalog_number",
    "lot_number",
    "udi_di",
]


def trim(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep the fields ingestion reads. No contact names are kept."""
    out = {key: raw[key] for key in _REPORT_FIELDS if raw.get(key)}
    out["device"] = [
        {key: device[key] for key in _DEVICE_FIELDS if device.get(key)}
        for device in raw.get("device") or []
    ]
    out["mdr_text"] = [
        {key: text.get(key) for key in ("mdr_text_key", "text_type_code", "text")}
        for text in raw.get("mdr_text") or []
        if text.get("text_type_code") == "Description of Event or Problem"
    ]
    return out


def wanted(record: bytes, recalled: frozenset[str]) -> bool:
    if any(code.decode() in SCOPE_CODES for code in _CODE.findall(record)):
        return True
    if (h9 := _H9.search(record)) and parse_box_h9(h9[1].decode("utf-8", "replace")):
        return True
    k_number = _K.search(record)
    key = record.find(b'"mdr_report_key": "')
    return bool(
        k_number
        and k_number[1].decode() in recalled
        and zlib.crc32(record[key + 19 : key + 30].split(b'"')[0]) % SAMPLE_ONE_IN == 0
    )


def stream_records(url: str) -> Iterator[bytes]:
    """Yield the text of each record in a single-member bulk zip while it downloads."""
    inflate = zlib.decompressobj(-15)
    head, buffer, started, body = b"", b"", False, False
    timeout = httpx.Timeout(60.0)
    with httpx.stream("GET", url, timeout=timeout, follow_redirects=True) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes(1 << 20):
            if not started:
                head += chunk
                if len(head) < 1024:
                    continue
                offset = 30 + int.from_bytes(head[26:28], "little")
                offset += int.from_bytes(head[28:30], "little")
                chunk, started = head[offset:], True
            buffer += inflate.decompress(chunk)
            if not body:
                at = buffer.find(b'"results": [\n    {\n')
                if at < 0:
                    continue
                buffer, body = buffer[at + 19 :], True
            *records, buffer = buffer.split(_RECORD_BREAK)
            yield from records
    if not inflate.eof:
        raise RuntimeError(f"Truncated download: {url}")
    yield buffer[: buffer.rindex(b"\n    }")]


def fetch_partition(url: str, recalled: frozenset[str], dest: Path) -> tuple[str, int, int]:
    partial = dest.with_suffix(".part")
    for attempt in range(5):
        try:
            read = kept = 0
            with gzip.open(partial, "wt", encoding="utf-8", compresslevel=4) as out:
                for record in stream_records(url):
                    read += 1
                    if wanted(record, recalled):
                        raw = json.loads(b"{" + record + b"}")
                        out.write(json.dumps(trim(raw), separators=(",", ":")) + "\n")
                        kept += 1
            partial.rename(dest)
            return dest.name, read, kept
        except (httpx.HTTPError, RuntimeError, zlib.error):
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError


def in_period(recall: dict[str, Any]) -> bool:
    return FIRST_YEAR <= int(str(recall.get("event_date_initiated") or "0")[:4]) <= LAST_YEAR


def main() -> None:
    parts_dir = BENCH_DIR / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    settings = get_settings()
    with httpx.Client(timeout=300.0) as client:
        paths = {
            name: download_file(part["file"], BENCH_DIR / f"{name}.zip", client)
            for name in ("recall", "enforcement")
            for part in list_partitions(client, settings, name)
        }
        for number, part in enumerate(list_partitions(client, settings, "registrationlisting")):
            download_file(part["file"], BENCH_DIR / f"registration-{number}.zip", client)
        events = list_partitions(client, settings, "event")
    recalls = [r for r in stream_zip_items(paths["recall"]) if in_period(r)]
    with gzip.open(BENCH_DIR / "recalls.jsonl.gz", "wt", encoding="utf-8") as out:
        for recall in recalls:
            out.write(json.dumps(recall, default=str) + "\n")
    recalled = frozenset(k for r in recalls for k in r.get("k_numbers") or [])
    print(f"{len(recalls)} recalls, {len(recalled)} recalled K-numbers", flush=True)

    jobs = []
    for part in events:
        found = re.search(r"/(20\d\d)(q\d)/device-event-(\d+)", part["file"])
        if found and FIRST_YEAR <= int(found[1]) <= LAST_YEAR:
            dest = parts_dir / f"{found[1]}{found[2]}-{found[3]}.jsonl.gz"
            if not dest.exists():
                jobs.append((part["file"], recalled, dest))
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(jobs)
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        running = [pool.submit(fetch_partition, *job) for job in jobs[:limit]]
        for done, job in enumerate(as_completed(running), 1):
            print(done, len(jobs), *job.result(), f"{time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
