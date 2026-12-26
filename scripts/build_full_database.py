"""Build one database of every 2019-2025 report on the app's three device codes.

    uv run python scripts/build_full_database.py fetch ARCHIVE
    uv run python scripts/build_full_database.py build ARCHIVE DATABASE [DATABASE_WITH_VECTORS]
    uv run python scripts/build_full_database.py check ARCHIVE DATABASE

`fetch` reads FDA's bulk files (about 11.4 GB) and saves each matching record whole, so nothing FDA
published about a report is lost. It can be stopped and started again. `build` keeps in the database
only what search and the evaluation read. `check` compares the counts with openFDA's own.
Files of 2026 are never requested.
"""

from __future__ import annotations

import gzip
import json
import re
import sqlite3
import sys
import time
import zlib
from collections import Counter
from collections.abc import Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from itertools import repeat
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fetch_benchmark_data import APP_CODES, FIRST_YEAR, LAST_YEAR, stream_records

from revamp.config import get_settings
from revamp.db.repository import COMPLETE_SOURCE
from revamp.db.sqlite_store import SQLiteRepository
from revamp.ingest.fda_510k import KNumberSpine
from revamp.ingest.maude import _canonical_json_sha256, transform_maude_event
from revamp.ingest.openfda import first_str, list_partitions, open_client
from revamp.ingest.pipeline import (
    build_entities_and_aliases_from_repo,
    calibrate_watermarks_from_repo,
    run_sync_510k,
    run_sync_recalls,
)
from revamp.models import MaudeIngestBundle, SearchFilters
from revamp.retrieval.embeddings import backfill_embeddings, get_embedder

WORKERS = 5
_CODE = re.compile(rb'"device_report_product_code": "(FRN|CBK|OWB)"')
# What `extract_filed_oem_fields` reads.
_FILED = ("pma_pmn_number", "manufacturer_name")
_FILED_DEVICE = ("device_report_product_code", "manufacturer_d_name", "pma_pmn_number")
_FILE = re.compile(r"/(20\d\d)(q\d)/device-event-(\d+)")


def fetch_file(url: str, dest: Path) -> tuple[str, int, int]:
    """Save every record on the app's device codes, unchanged, one to a line."""
    partial = dest.with_suffix(".part")
    for attempt in range(5):
        try:
            read = kept = 0
            with gzip.open(partial, "wt", encoding="utf-8", compresslevel=6) as out:
                for record in stream_records(url):
                    read += 1
                    if _CODE.search(record):
                        raw = json.loads(b"{" + record + b"}")
                        out.write(json.dumps(raw, ensure_ascii=False, separators=(",", ":")) + "\n")
                        kept += 1
            partial.rename(dest)
            return dest.name, read, kept
        except (httpx.HTTPError, RuntimeError, zlib.error):
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError


def fetch(archive: Path, limit: int | None = None) -> None:
    archive.mkdir(parents=True, exist_ok=True)
    with open_client(300.0) as client:
        files = list_partitions(client, get_settings(), "event")
    jobs = []
    for file in files:
        found = _FILE.search(file["file"])
        if found and FIRST_YEAR <= int(found[1]) <= LAST_YEAR:
            dest = archive / f"{found[1]}{found[2]}-{found[3]}.jsonl.gz"
            if not dest.exists():
                jobs.append((file["file"], dest))
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as workers:
        running = [workers.submit(fetch_file, *job) for job in jobs[:limit]]
        for done, job in enumerate(as_completed(running), 1):
            took = f"{time.time() - started:.0f}s"
            print(f"{done} of {len(running)}", *job.result(), took, flush=True)


def slim(bundle: MaudeIngestBundle) -> MaudeIngestBundle:
    """Drop what no search or evaluation reads. The archive still has every record whole.

    Of the raw record, gate G2 reads only the filed names and numbers. FDA's records also name
    contact people, who have no place in a search database.
    """
    raw = bundle.raw_json
    kept = {key: raw[key] for key in ("mdr_report_key", *_FILED) if key in raw}
    devices = raw.get("device")
    if isinstance(devices, list):
        kept["device"] = [_slim_device(device) for device in devices if isinstance(device, dict)]
    return bundle.model_copy(update={"raw_json": kept, "texts": []})


def _slim_device(device: Mapping[str, Any]) -> dict[str, Any]:
    kept = {key: device[key] for key in _FILED_DEVICE if key in device}
    openfda = device.get("openfda")
    if not first_str(device.get("device_report_product_code")) and isinstance(openfda, dict):
        names = ("product_code", "device_class")
        kept["openfda"] = {key: openfda[key] for key in names if key in openfda}
    return kept


def records(file: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(file, "rt", encoding="utf-8") as lines:
        for line in lines:
            yield json.loads(line)


_spine: KNumberSpine | None = None


def transform_file(file: Path, database: str) -> list[MaudeIngestBundle]:
    global _spine
    if _spine is None:
        _spine = KNumberSpine(repo=SQLiteRepository(database))
    found = (
        transform_maude_event(raw, allowed_product_codes=APP_CODES, spine=_spine)
        for raw in records(file)
    )
    return [slim(bundle) for bundle in found if bundle]


def ordered(archive: Path) -> list[Path]:
    """Every fetched file. Refuses an archive that is still missing some."""
    with open_client(300.0) as client:
        wanted = {
            f"{found[1]}{found[2]}-{found[3]}.jsonl.gz"
            for file in list_partitions(client, get_settings(), "event")
            if (found := _FILE.search(file["file"]))
            and FIRST_YEAR <= int(found[1]) <= LAST_YEAR
        }
    files = sorted(archive.glob("*.jsonl.gz"))
    if missing := wanted - {file.name for file in files}:
        raise SystemExit(f"{len(missing)} files are not fetched yet, such as {min(missing)}.")
    return files


def copy_vectors(repo: SQLiteRepository, source: str) -> int:
    """Reuse the vectors another database has for the same texts and model."""
    missing = [sha for sha, _ in repo.get_missing_embedding_texts(limit=10**9)]
    old = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    copied = 0
    for start in range(0, len(missing), 10_000):
        rows = old.execute(
            "SELECT text_sha256, embedding FROM text_embeddings "
            "WHERE model_name = ? AND text_sha256 IN (SELECT value FROM json_each(?))",
            (get_settings().embedding_model, json.dumps(missing[start : start + 10_000])),
        )
        copied += repo.upsert_embeddings({sha: np.frombuffer(v, np.float32) for sha, v in rows})
    old.close()
    return copied


def build(archive: Path, database: Path, vectors: str | None = None) -> None:
    if database.exists():
        raise SystemExit(f"{database} exists. Remove it first, or name another file.")
    files = ordered(archive)
    settings = get_settings()
    started = time.time()

    def say(*words: object) -> None:
        print(f"{time.time() - started:.0f}s", *words, flush=True)

    # Only a finished build gets the name it was asked for.
    partial = database.with_suffix(".building")
    partial.unlink(missing_ok=True)
    repo = SQLiteRepository(partial)
    repo.init_schema()
    clearances, lookup = run_sync_510k(repo, settings)
    say("clearances", clearances["records_written"])
    recalls = run_sync_recalls(
        repo, settings, mode="bulk", product_codes=APP_CODES, min_year=FIRST_YEAR, k_lookup=lookup
    )
    say("recalls", recalls["records_written"])
    written, pairs = 0, []
    with ProcessPoolExecutor(WORKERS) as workers:
        for bundles in workers.map(transform_file, files, repeat(str(partial))):
            pairs += [
                (bundle.event.date_received, bundle.event.earliest_text_key)
                for bundle in bundles
                if bundle.event.earliest_text_key is not None
            ]
            for start in range(0, len(bundles), 5000):
                written += repo.upsert_maude_batch(bundles[start : start + 5000])
    say("reports", written)
    calibrate_watermarks_from_repo(repo, APP_CODES, extra_pairs=pairs)
    build_entities_and_aliases_from_repo(repo, APP_CODES, k_lookup=lookup)
    say("devices and names")
    if vectors:
        say("vectors copied", copy_vectors(repo, vectors))
    say("vectors made", backfill_embeddings(repo, get_embedder(settings)))
    repo.refresh_statistics()
    repo.record_ingest_run(
        "full-build",
        COMPLETE_SOURCE,
        "completed",
        records_read=written,
        records_written=written,
        metadata={"years": [FIRST_YEAR, LAST_YEAR], "files": len(files)},
    )
    say(repo.data_summary())
    repo.close()  # Closing the last connection folds the write-ahead log into the file.
    partial.rename(database)
    say(f"{database}: {database.stat().st_size / 1e9:.2f} GB")


def fda_total(client: httpx.Client, code: str, year: int) -> int:
    query = (
        f"device.device_report_product_code:{code} AND date_received:[{year}0101 TO {year}1231]"
    )
    reply = client.get(
        "https://api.fda.gov/device/event.json", params={"search": query, "limit": 1}
    )
    reply.raise_for_status()
    return reply.json()["meta"]["results"]["total"]


def filed(file: Path) -> list[tuple[str, str]]:
    return [(raw["mdr_report_key"], _canonical_json_sha256(raw)) for raw in records(file)]


def check(archive: Path, database: Path) -> None:
    """Compare the database with openFDA and the archive, and test what a cutoff lets through."""
    failures = 0

    def expect(name: str, passed: bool, detail: object = "") -> None:
        nonlocal failures
        failures += not passed
        print("ok  " if passed else "FAIL", name, detail, flush=True)

    repo = SQLiteRepository(database)
    db = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    stored = Counter(
        dict(
            ((code, int(year)), count)
            for code, year, count in db.execute(
                "SELECT product_code, substr(date_received, 1, 4), COUNT(*) "
                "FROM maude_events GROUP BY 1, 2"
            )
        )
    )
    years = range(FIRST_YEAR, LAST_YEAR + 1)
    with open_client(60.0) as client:
        for code in APP_CODES:
            ours = [stored[code, year] for year in years]
            theirs = [fda_total(client, code, year) for year in years]
            expect(f"{code}: each year has FDA's count", ours == theirs, (ours, theirs))
    expect("no report from another year", {year for _, year in stored} == set(years))

    in_archive: dict[str, str] = {}
    with ProcessPoolExecutor(WORKERS) as workers:
        for part in workers.map(filed, ordered(archive)):
            in_archive.update(part)
    in_database = dict(db.execute("SELECT mdr_report_key, content_sha256 FROM maude_events"))
    expect("every archived record is stored, unchanged", in_archive == in_database, len(in_archive))

    hidden = {key for (key,) in db.execute(
        "SELECT mdr_report_key FROM maude_events WHERE leakage_flagged"
    )}
    indexed = {key for (key,) in db.execute("SELECT mdr_report_key FROM maude_events_fts")}
    expect("keyword search holds every visible report and no hidden one",
           indexed == in_database.keys() - hidden, (len(indexed), len(hidden)))
    [missing] = db.execute(
        "SELECT COUNT(*) FROM maude_events e WHERE NOT leakage_flagged AND "
        "earliest_description_sha256 != '' AND NOT EXISTS (SELECT 1 FROM text_embeddings t "
        "WHERE t.text_sha256 = e.earliest_description_sha256)"
    ).fetchone()
    expect("every visible narrative has a vector", missing == 0, missing)
    leaked = db.execute(
        "SELECT COUNT(*) FROM maude_raw_snapshots WHERE instr(raw_json, 'manufacturer_contact') > 0"
    ).fetchone()[0]
    expect("no contact field is stored", leaked == 0, leaked)

    keys = dict(db.execute("SELECT mdr_report_key, earliest_text_key FROM maude_events"))
    seen = 0
    late: list[str] = []
    for year in years:
        for month in (1, 7):
            cutoff = date(year, month, 1)
            limit = repo.get_watermark_for_date(cutoff)
            for code in APP_CODES:
                for event in repo.get_asof_events(
                    SearchFilters(product_code=code, as_of_date=cutoff), limit=5000
                ):
                    seen += 1
                    key = keys[event.mdr_report_key]
                    if (
                        event.date_received >= cutoff
                        or event.mdr_report_key in hidden
                        or (key is not None and limit is not None and key > limit)
                    ):
                        late.append(event.mdr_report_key)
    expect("no report is shown before it was on file", not late and seen > 0, (seen, late[:3]))
    saved = repo.data_summary()
    expect("saved fingerprint and counts are right",
           saved == (repo.data_sha256(), *repo.count_events_by_quarantine()), saved)
    if failures:
        raise SystemExit(f"{failures} checks failed")


def main(step: str, archive: str, *rest: str) -> None:
    if step == "fetch":
        fetch(Path(archive), *map(int, rest))
    elif step == "build":
        build(Path(archive), Path(rest[0]), *rest[1:])
    elif step == "check":
        check(Path(archive), Path(rest[0]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
