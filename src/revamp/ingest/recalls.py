"""FDA device recall & enforcement ingestion with 1:1 join and streaming bulk support.

Empirical invariant enforced here:
`device/enforcement.json` has `openfda: {}` on 100% of records. Ingestion joins
`device/recall.json` 1:1 on `product_res_number == recall_number` (with secondary fallback
on `res_event_number == event_id`) to recover `product_code`, `k_numbers`,
`firm_fei_number`, and `root_cause_description`, then resolves `canonical_oem` through
the FDA 510(k) K-number spine.

Supports two modes:
- ``bulk``: fetches partition URLs from ``https://api.fda.gov/download.json`` and
  stream-parses zips with ``ijson`` (never loading multi-GB JSON into RAM).
- ``api-slice``: fetches targeted Class I/II recalls + matching enforcement rows directly
  via openFDA REST endpoints (omitting ``sort=event_date_initiated:desc`` on
  ``recall.json`` to avoid >30s openFDA timeouts).
"""

from __future__ import annotations

import os
import time
import zipfile
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Literal

import httpx
import ijson

from revamp.config import Settings
from revamp.db.protocol import Repository
from revamp.ingest.entity_resolution import canonicalize_oem_name
from revamp.ingest.fda_510k import KNumberSpine, parse_fda_date
from revamp.models import Fda510kRecord, RecallEventRecord

OPENFDA_DOWNLOAD_MANIFEST_URL = "https://api.fda.gov/download.json"
OPENFDA_RECALL_URL = "https://api.fda.gov/device/recall.json"
OPENFDA_ENFORCEMENT_URL = "https://api.fda.gov/device/enforcement.json"


def _extract_k_numbers(recall_row: Mapping[str, Any]) -> list[str]:
    """Extract device-specific 510(k) K-numbers strictly from `recall_row['k_numbers']`.

    Never read `openfda.k_number`: openFDA populates `openfda.k_number` with every
    historical 510(k) sharing the product code across all manufacturers (400+ unrelated
    clearances), which corrupts device-level joins.
    """
    candidates: list[str] = []
    raw_ks = recall_row.get("k_numbers")
    if isinstance(raw_ks, str):
        candidates.extend(raw_ks.replace(",", " ").split())
    elif isinstance(raw_ks, list):
        for item in raw_ks:
            if isinstance(item, str):
                candidates.extend(item.replace(",", " ").split())

    out: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        k = raw.strip().upper()
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _first_str(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list) and val:
        return str(val[0]).strip()
    if val is None:
        return ""
    return str(val).strip()


def _resolve_recall_oem(
    k_numbers: Sequence[str],
    recalling_firm: str,
    spine: KNumberSpine,
) -> str:
    for k_num in k_numbers:
        rec = spine.get(k_num)
        if rec is not None and rec.canonical_oem:
            return rec.canonical_oem
    return canonicalize_oem_name(recalling_firm)


def join_recall_and_enforcement(
    recall_rows: Iterable[Mapping[str, Any]],
    enforcement_rows: Iterable[Mapping[str, Any]],
    k_lookup: Mapping[str, Fda510kRecord] | None = None,
    repo: Repository | None = None,
    product_codes: Collection[str] = ("FRN", "CBK", "OWB"),
    min_year: int = 2019,
) -> list[RecallEventRecord]:
    """Join `device/recall.json` and `device/enforcement.json` rows 1:1.

    Matches primarily on `product_res_number == recall_number`, falling back to
    `res_event_number == event_id`. Filters to `product_codes` and `min_year+`.
    """
    allowed_codes = {c.strip().upper() for c in product_codes if c.strip()}
    spine = KNumberSpine(records=k_lookup, repo=repo)

    enf_by_recall_num: dict[str, Mapping[str, Any]] = {}
    enf_by_event_id: dict[str, Mapping[str, Any]] = {}
    for enf in enforcement_rows:
        r_num = _first_str(enf.get("recall_number")).upper()
        ev_id = _first_str(enf.get("event_id"))
        if r_num:
            enf_by_recall_num[r_num] = enf
        if ev_id and ev_id not in enf_by_event_id:
            enf_by_event_id[ev_id] = enf

    joined_by_recall: dict[str, RecallEventRecord] = {}
    for rec in recall_rows:
        prod_code = _first_str(rec.get("product_code")).upper()
        if not prod_code:
            openfda = rec.get("openfda")
            if isinstance(openfda, Mapping):
                prod_code = _first_str(openfda.get("product_code")).upper()
        if allowed_codes and prod_code not in allowed_codes:
            continue

        recall_num = _first_str(
            rec.get("product_res_number") or rec.get("recall_number")
        ).upper()
        res_event = _first_str(rec.get("res_event_number") or rec.get("event_id"))
        if not recall_num:
            continue

        enf = enf_by_recall_num.get(recall_num) or (
            enf_by_event_id.get(res_event) if res_event else None
        )

        event_dt = parse_fda_date(_first_str(rec.get("event_date_initiated")))
        init_dt = parse_fda_date(
            _first_str(enf.get("recall_initiation_date")) if enf else ""
        ) or event_dt
        report_dt = parse_fda_date(
            _first_str(enf.get("report_date")) if enf else _first_str(rec.get("event_date_posted"))
        )

        anchor_date: date | None = init_dt or event_dt or report_dt
        if min_year and anchor_date is not None and anchor_date.year < min_year:
            continue

        k_numbers = _extract_k_numbers(rec)
        recalling_firm = _first_str(
            rec.get("recalling_firm") or (enf.get("recalling_firm") if enf else "")
        )
        canonical_oem = _resolve_recall_oem(k_numbers, recalling_firm, spine)

        classification = _first_str(
            (enf.get("classification") if enf else "") or rec.get("classification")
        )
        if not classification:
            # openFDA device/recall occasionally stores "1"/"2"/"3" in root_cause or openfda
            raw_cls = _first_str(rec.get("event_classification"))
            if raw_cls in ("1", "2", "3"):
                classification = f"Class {'I' * int(raw_cls)}"

        reason = _first_str(
            (enf.get("reason_for_recall") if enf else "") or rec.get("reason_for_recall")
        )
        root_cause = _first_str(rec.get("root_cause_description"))
        status = _first_str((enf.get("status") if enf else "") or rec.get("recall_status"))
        prod_desc = _first_str(
            (enf.get("product_description") if enf else "") or rec.get("product_description")
        )
        code_info = _first_str(
            (enf.get("code_info") if enf else "") or rec.get("code_info")
        )
        fei = _first_str(rec.get("firm_fei_number"))

        joined_by_recall[recall_num] = RecallEventRecord(
            res_event_number=res_event or _first_str(enf.get("event_id") if enf else ""),
            recall_number=recall_num,
            classification=classification,
            product_code=prod_code,
            k_numbers=k_numbers,
            firm_fei_number=fei,
            recalling_firm=recalling_firm,
            canonical_oem=canonical_oem,
            reason_for_recall=reason,
            root_cause_description=root_cause,
            event_date_initiated=event_dt,
            recall_initiation_date=init_dt,
            report_date=report_dt,
            status=status,
            product_description=prod_desc,
            code_info=code_info,
        )

    return sorted(
        joined_by_recall.values(),
        key=lambda r: (
            r.recall_initiation_date or r.event_date_initiated or date.min,
            r.recall_number,
        ),
    )


def stream_openfda_zip_items(zip_path: Path) -> Iterator[dict[str, Any]]:
    """Stream individual objects from `results[]` inside an openFDA bulk zip using `ijson`."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if not member.lower().endswith(".json") or member.startswith("__MACOSX"):
                continue
            with zf.open(member, "r") as fp:
                yield from ijson.items(fp, "results.item")


def _download_archive(
    url: str,
    dest: Path,
    client: httpx.Client,
    force: bool = False,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url, follow_redirects=True) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as out:
            for chunk in resp.iter_bytes(chunk_size=131_072):
                out.write(chunk)
    os.replace(tmp, dest)
    return dest


def _openfda_get_json(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
    max_retries: int = 4,
) -> dict[str, Any] | None:
    req_params = dict(params)
    api_key = os.environ.get("OPENFDA_API_KEY", "").strip()
    if api_key:
        req_params["api_key"] = api_key

    for attempt in range(max_retries):
        resp = client.get(url, params=req_params)
        if resp.status_code == 404:
            return None
        if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
            time.sleep(min(2.0 ** (attempt + 1), 15.0))
            continue
        resp.raise_for_status()
        return resp.json()
    return None


def _sync_recalls_bulk(
    settings: Settings,
    product_codes: Collection[str],
    min_year: int,
    force_download: bool,
    client: httpx.Client,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    manifest = _openfda_get_json(client, OPENFDA_DOWNLOAD_MANIFEST_URL, {})
    if not manifest:
        return [], []

    device_section = manifest.get("results", {}).get("device", {})
    recall_parts = device_section.get("recall", {}).get("partitions", [])
    enf_parts = device_section.get("enforcement", {}).get("partitions", [])

    cache_dir = settings.data_dir / "raw" / "recalls"
    allowed = {c.strip().upper() for c in product_codes}

    filtered_recalls: list[Mapping[str, Any]] = []
    wanted_recall_nums: set[str] = set()
    wanted_event_ids: set[str] = set()

    for part in recall_parts:
        file_url = part.get("file")
        if not file_url:
            continue
        dest = cache_dir / f"recall_{file_url.rsplit('/', 1)[-1]}"
        zip_path = _download_archive(file_url, dest, client=client, force=force_download)
        for item in stream_openfda_zip_items(zip_path):
            pc = _first_str(item.get("product_code")).upper()
            if allowed and pc not in allowed:
                continue
            dt = parse_fda_date(_first_str(item.get("event_date_initiated")))
            if min_year and dt is not None and dt.year < min_year:
                continue
            filtered_recalls.append(item)
            rn = _first_str(item.get("product_res_number")).upper()
            ev = _first_str(item.get("res_event_number"))
            if rn:
                wanted_recall_nums.add(rn)
            if ev:
                wanted_event_ids.add(ev)

    matched_enforcements: list[Mapping[str, Any]] = []
    for part in enf_parts:
        file_url = part.get("file")
        if not file_url:
            continue
        dest = cache_dir / f"enforcement_{file_url.rsplit('/', 1)[-1]}"
        zip_path = _download_archive(file_url, dest, client=client, force=force_download)
        for item in stream_openfda_zip_items(zip_path):
            rn = _first_str(item.get("recall_number")).upper()
            ev = _first_str(item.get("event_id"))
            if rn in wanted_recall_nums or ev in wanted_event_ids:
                matched_enforcements.append(item)

    return filtered_recalls, matched_enforcements


def _sync_recalls_api_slice(
    product_codes: Sequence[str],
    min_year: int,
    max_per_code: int,
    client: httpx.Client,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    recalls: list[Mapping[str, Any]] = []
    recall_nums: list[str] = []
    seen_nums: set[str] = set()

    for pc in product_codes:
        pc_clean = pc.strip().upper()
        skip = 0
        fetched_for_pc = 0
        # NOTE: Deliberately do NOT pass `sort=event_date_initiated:desc` on device/recall.json
        # because openFDA times out (>30s) when sorting recall.json.
        search_expr = (
            f"product_code:{pc_clean} AND "
            f"event_date_initiated:[{min_year}-01-01 TO 2099-12-31]"
        )
        while fetched_for_pc < max_per_code:
            page_limit = min(100, max_per_code - fetched_for_pc)
            data = _openfda_get_json(
                client,
                OPENFDA_RECALL_URL,
                {"search": search_expr, "limit": page_limit, "skip": skip},
            )
            if not data:
                break
            rows = data.get("results") or []
            if not rows:
                break
            for row in rows:
                recalls.append(row)
                rn = _first_str(row.get("product_res_number")).upper()
                if rn and rn not in seen_nums:
                    seen_nums.add(rn)
                    recall_nums.append(rn)
            fetched_for_pc += len(rows)
            if len(rows) < page_limit:
                break
            skip += len(rows)

    enforcements: list[Mapping[str, Any]] = []
    batch_size = 20
    for idx in range(0, len(recall_nums), batch_size):
        chunk = recall_nums[idx : idx + batch_size]
        or_expr = " OR ".join(f'"{rn}"' for rn in chunk)
        data = _openfda_get_json(
            client,
            OPENFDA_ENFORCEMENT_URL,
            {"search": f"recall_number:({or_expr})", "limit": 100},
        )
        if data and data.get("results"):
            enforcements.extend(data["results"])

    return recalls, enforcements


def sync_recalls(
    repo: Repository,
    settings: Settings,
    mode: Literal["api-slice", "bulk"] = "api-slice",
    product_codes: Sequence[str] | None = None,
    min_year: int = 2019,
    max_per_code: int = 300,
    force_download: bool = False,
    k_lookup: Mapping[str, Fda510kRecord] | None = None,
    client: httpx.Client | None = None,
) -> tuple[dict[str, int], list[RecallEventRecord]]:
    """Fetch, join 1:1, and upsert FDA recall + enforcement events."""
    codes = tuple(product_codes or settings.product_codes)
    owns_client = client is None
    http = client or httpx.Client(
        timeout=60.0,
        headers={"User-Agent": "revamp-maude-vigilance/0.1"},
    )
    try:
        if mode == "bulk":
            raw_recalls, raw_enforcements = _sync_recalls_bulk(
                settings=settings,
                product_codes=codes,
                min_year=min_year,
                force_download=force_download,
                client=http,
            )
        else:
            raw_recalls, raw_enforcements = _sync_recalls_api_slice(
                product_codes=codes,
                min_year=min_year,
                max_per_code=max_per_code,
                client=http,
            )
    finally:
        if owns_client:
            http.close()

    joined = join_recall_and_enforcement(
        recall_rows=raw_recalls,
        enforcement_rows=raw_enforcements,
        k_lookup=k_lookup,
        repo=repo,
        product_codes=codes,
        min_year=min_year,
    )
    written = repo.upsert_recall_events(joined) if joined else 0
    stats = {
        "raw_recalls_read": len(raw_recalls),
        "raw_enforcements_read": len(raw_enforcements),
        "records_written": written,
    }
    return stats, joined
