"""MAUDE adverse event ingestion (streaming bulk + targeted API-slice) and transformation.

Structural invariants enforced per event:
- Bitemporal raw snapshot hash (`content_sha256`) over canonical JSON.
- Deduplicated `product_problems` preserving order (eliminates 94.5% openFDA duplication).
- Earliest clean `Description of Event or Problem` selected by `min(mdr_text_key)` (never
  `Additional Manufacturer Narrative`).
- Deterministic leakage detection (`leakage_flagged`) and normalized `text_sha256`.
- Mutable fields (`removal_correction_number`, `remedial_action`, `date_changed`) strictly
  quarantined in `QuarantinedMaudeMetadata` and parsed into `BoxH9LinkRecord`s solely for
  recall attribution and blinded evaluation — NEVER copied into `earliest_description` or
  `extracted_codes`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import zipfile
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal, get_args

import httpx
import ijson

from revamp.config import Settings
from revamp.db.protocol import Repository
from revamp.ingest.entity_resolution import resolve_oem_for_event
from revamp.ingest.fda_510k import KNumberSpine, parse_fda_date
from revamp.ingest.h9_parser import extract_clean_code_tokens, parse_box_h9
from revamp.ingest.leakage import (
    compute_text_sha256,
    detect_leakage_tokens,
    select_earliest_clean_description,
)
from revamp.models import (
    Fda510kRecord,
    MaudeEventRecord,
    MaudeIngestBundle,
    MaudeTextRecord,
    ProductCode,
    QuarantinedMaudeMetadata,
    RecallEventRecord,
)

OPENFDA_DOWNLOAD_MANIFEST_URL = "https://api.fda.gov/download.json"
OPENFDA_EVENT_URL = "https://api.fda.gov/device/event.json"

_K_TOKEN_RE = re.compile(r"\bK\d{6}\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"(20\d{2})")


def _canonical_json_sha256(raw: Mapping[str, Any]) -> str:
    payload = json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _first_str(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list) and val:
        return str(val[0]).strip()
    if val is None:
        return ""
    return str(val).strip()


def _dedupe_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    raw_items = [val] if isinstance(val, str) else list(val) if isinstance(val, list) else []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        clean = str(item).strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _select_device_dict(
    raw: Mapping[str, Any],
    allowed_product_codes: Collection[str] | None,
) -> Mapping[str, Any]:
    devices = raw.get("device")
    if not isinstance(devices, list) or not devices:
        return {}
    if allowed_product_codes:
        allowed_upper = {c.strip().upper() for c in allowed_product_codes}
        for dev in devices:
            if not isinstance(dev, Mapping):
                continue
            pc = _extract_device_product_code(dev)
            if pc in allowed_upper:
                return dev
    first = devices[0]
    return first if isinstance(first, Mapping) else {}


def _extract_device_product_code(dev: Mapping[str, Any]) -> str:
    pc = _first_str(dev.get("device_report_product_code")).upper()
    if pc:
        return pc
    openfda = dev.get("openfda")
    if isinstance(openfda, Mapping):
        return _first_str(openfda.get("product_code") or openfda.get("device_class")).upper()
    return ""


def _extract_primary_pma_pmn(raw: Mapping[str, Any], dev: Mapping[str, Any]) -> str:
    """Extract device-specific 510(k)/PMA number strictly from report/device fields.

    Never fall back to `dev['openfda']['k_number']`, which lists product-code-wide
    clearances across unrelated manufacturers.
    """
    candidates = [
        _first_str(raw.get("pma_pmn_number")),
        _first_str(dev.get("pma_pmn_number")),
    ]

    for cand in candidates:
        if not cand:
            continue
        m = _K_TOKEN_RE.search(cand)
        if m:
            return m.group(0).upper()
        # Return first whitespace/comma-separated non-empty token if non-K PMA number
        token = cand.replace(",", " ").split()[0].upper()
        if token and token not in ("NONE", "N/A", "NA", "UNKNOWN"):
            return token
    return ""


def _extract_raw_manufacturer(raw: Mapping[str, Any], dev: Mapping[str, Any]) -> str:
    return _first_str(dev.get("manufacturer_d_name") or raw.get("manufacturer_name"))


def extract_filed_oem_fields(raw: Mapping[str, Any]) -> tuple[str, str]:
    """Return `(raw_manufacturer, k_number)` for one device, using only the raw report.

    On multi-device reports this picks the first device with a supported product code, as
    ingestion does by default. `k_number` is `""` if the report has none (e.g. a PMA).
    """
    dev = _select_device_dict(raw, get_args(ProductCode))
    number = _extract_primary_pma_pmn(raw, dev)
    return _extract_raw_manufacturer(raw, dev), number if _K_TOKEN_RE.fullmatch(number) else ""


def _parse_mdr_texts(mdr_report_key: str, raw: Mapping[str, Any]) -> list[MaudeTextRecord]:
    raw_texts = raw.get("mdr_text")
    if not isinstance(raw_texts, list):
        return []
    by_key: dict[int, MaudeTextRecord] = {}
    for entry in raw_texts:
        if not isinstance(entry, Mapping):
            continue
        key_raw = entry.get("mdr_text_key")
        if key_raw is None:
            continue
        try:
            text_key = int(str(key_raw).strip())
        except ValueError:
            continue
        text_type = _first_str(entry.get("text_type_code"))
        content = _first_str(entry.get("text"))
        by_key[text_key] = MaudeTextRecord(
            mdr_report_key=mdr_report_key,
            mdr_text_key=text_key,
            text_type_code=text_type,
            text_content=content,
            text_sha256=compute_text_sha256(content),
            date_report=parse_fda_date(_first_str(entry.get("date_report"))),
        )
    return [by_key[k] for k in sorted(by_key.keys())]


def transform_maude_event(
    raw: Mapping[str, Any],
    k_lookup: Mapping[str, Fda510kRecord] | None = None,
    repo: Repository | None = None,
    allowed_product_codes: Collection[str] | None = None,
    spine: KNumberSpine | None = None,
) -> MaudeIngestBundle | None:
    """Transform a raw openFDA `device/event` dict into an atomic `MaudeIngestBundle`."""
    mdr_report_key = _first_str(raw.get("mdr_report_key"))
    if not mdr_report_key:
        return None

    date_received = parse_fda_date(_first_str(raw.get("date_received")))
    if date_received is None:
        return None

    dev = _select_device_dict(raw, allowed_product_codes)
    product_code = _extract_device_product_code(dev)
    if allowed_product_codes:
        allowed_upper = {c.strip().upper() for c in allowed_product_codes}
        if product_code not in allowed_upper:
            return None
    if not product_code:
        return None

    pma_pmn = _extract_primary_pma_pmn(raw, dev)
    raw_manufacturer = _extract_raw_manufacturer(raw, dev)

    resolver = spine or KNumberSpine(records=k_lookup, repo=repo)
    f510_rec = resolver.get(pma_pmn) if pma_pmn else None
    local_map = {pma_pmn: f510_rec} if f510_rec is not None else None
    oem_res = resolve_oem_for_event(pma_pmn, raw_manufacturer, k_lookup=local_map)

    texts = _parse_mdr_texts(mdr_report_key, raw)
    earliest = select_earliest_clean_description(texts)
    earliest_key = earliest.mdr_text_key if earliest is not None else None
    earliest_desc = earliest.text_content if earliest is not None else ""
    earliest_sha = earliest.text_sha256 if earliest is not None else ""

    leakage_tokens = detect_leakage_tokens(earliest_desc)
    leakage_flagged = bool(leakage_tokens)

    model_number = _first_str(dev.get("model_number"))
    catalog_number = _first_str(dev.get("catalog_number"))
    lot_number = _first_str(dev.get("lot_number"))
    brand_name = _first_str(dev.get("brand_name"))
    generic_name = _first_str(dev.get("generic_name"))

    # Extract device/error/SKU codes strictly from CLEAN fields (never Box H9 or narrative updates)
    extracted_codes = extract_clean_code_tokens(
        earliest_desc,
        model_number,
        catalog_number,
        pma_pmn,
        include_z_numbers=False,
    )

    product_problems = _dedupe_str_list(raw.get("product_problems"))

    # Quarantine mutable fields strictly inside QuarantinedMaudeMetadata + box_h9_links
    raw_h9 = _first_str(raw.get("removal_correction_number"))
    box_h9_links = parse_box_h9(raw_h9, mdr_report_key=mdr_report_key)
    quarantined = QuarantinedMaudeMetadata(
        removal_correction_number=raw_h9 or None,
        remedial_action=_dedupe_str_list(raw.get("remedial_action")),
        date_changed=parse_fda_date(_first_str(raw.get("date_changed"))),
    )

    content_sha256 = _canonical_json_sha256(raw)

    event = MaudeEventRecord(
        mdr_report_key=mdr_report_key,
        report_number=_first_str(raw.get("report_number")),
        date_received=date_received,
        date_of_event=parse_fda_date(_first_str(raw.get("date_of_event"))),
        event_type=_first_str(raw.get("event_type")),
        product_code=product_code,
        pma_pmn_number=pma_pmn,
        raw_manufacturer=raw_manufacturer,
        canonical_oem=oem_res.canonical_oem,
        brand_name=brand_name,
        generic_name=generic_name,
        model_number=model_number,
        catalog_number=catalog_number,
        lot_number=lot_number,
        earliest_text_key=earliest_key,
        earliest_description=earliest_desc,
        earliest_description_sha256=earliest_sha,
        extracted_codes=extracted_codes,
        product_problems=product_problems,
        leakage_flagged=leakage_flagged,
        content_sha256=content_sha256,
        quarantined=quarantined,
    )

    return MaudeIngestBundle(
        event=event,
        raw_json=dict(raw),
        texts=texts,
        box_h9_links=box_h9_links,
    )


def _stream_openfda_zip_events(zip_path: Path) -> Iterator[dict[str, Any]]:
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


def _partition_matches_years(partition: Mapping[str, Any], years: Collection[int]) -> bool:
    if not years:
        return True
    label = f"{partition.get('display_name', '')} {partition.get('file', '')}"
    found_years = {int(y) for y in _YEAR_RE.findall(label)}
    if not found_years:
        return False
    return bool(found_years & set(years))


def sync_maude_bulk(
    repo: Repository,
    settings: Settings,
    product_codes: Sequence[str] | None = None,
    years: Sequence[int] = (2019, 2020, 2021, 2022, 2023, 2024, 2025),
    batch_size: int = 500,
    force_download: bool = False,
    k_lookup: Mapping[str, Fda510kRecord] | None = None,
    local_zips: Sequence[Path] | None = None,
    client: httpx.Client | None = None,
) -> tuple[dict[str, int], list[tuple[date, int]]]:
    """Stream-ingest MAUDE bulk zip partitions (2019-2025) filtered to scoped product codes."""
    codes = tuple(c.strip().upper() for c in (product_codes or settings.product_codes))
    spine = KNumberSpine(records=k_lookup, repo=repo)
    owns_client = client is None
    http = client or httpx.Client(
        timeout=180.0,
        headers={"User-Agent": "revamp-maude-vigilance/0.1"},
    )

    records_read = 0
    records_written = 0
    leakage_flagged = 0
    date_key_pairs: list[tuple[date, int]] = []
    batch: list[MaudeIngestBundle] = []

    try:
        if local_zips is not None:
            zip_paths = list(local_zips)
        else:
            manifest = _openfda_get_json(http, OPENFDA_DOWNLOAD_MANIFEST_URL, {})
            partitions = (
                (manifest or {})
                .get("results", {})
                .get("device", {})
                .get("event", {})
                .get("partitions", [])
            )
            cache_dir = settings.data_dir / "raw" / "maude"
            zip_paths = []
            for part in partitions:
                if not _partition_matches_years(part, years):
                    continue
                file_url = part.get("file")
                if not file_url:
                    continue
                dest = cache_dir / file_url.rsplit("/", 1)[-1]
                zip_paths.append(
                    _download_archive(file_url, dest, client=http, force=force_download)
                )

        for zip_path in zip_paths:
            for raw in _stream_openfda_zip_events(zip_path):
                records_read += 1
                bundle = transform_maude_event(
                    raw,
                    allowed_product_codes=codes,
                    spine=spine,
                )
                if bundle is None:
                    continue
                if bundle.event.leakage_flagged:
                    leakage_flagged += 1
                if bundle.event.earliest_text_key is not None:
                    date_key_pairs.append(
                        (bundle.event.date_received, bundle.event.earliest_text_key)
                    )
                batch.append(bundle)
                if len(batch) >= batch_size:
                    records_written += repo.upsert_maude_batch(batch)
                    batch.clear()

        if batch:
            records_written += repo.upsert_maude_batch(batch)
            batch.clear()
    finally:
        if owns_client:
            http.close()

    stats = {
        "records_read": records_read,
        "records_written": records_written,
        "leakage_flagged": leakage_flagged,
    }
    return stats, date_key_pairs


@dataclass(slots=True)
class _RecallSliceGroup:
    """Recall RES event group used to plan balanced train/test API-slice queries."""

    product_code: str
    res_key: str
    res_event_number: str
    recall_numbers: list[str]
    k_numbers: list[str]
    initiation_date: date | None
    classification: str
    has_reason: bool
    split: Literal["train", "test", "other"]


def _group_and_balance_recalls_by_code(
    recall_list: Sequence[RecallEventRecord],
    codes: Sequence[str],
) -> dict[str, list[_RecallSliceGroup]]:
    """Group Class I/II recalls by RES event and balance train (2020-2022) vs test (2023-2025).

    Within each product code, groups are bucketed into `train` (2020-2022), `test` (2023-2025),
    and `other`. Inside `train` and `test`, groups are round-robined across individual years
    (prioritizing groups with reason text, 510(k) K-numbers, and Class I severity) and then
    strictly interleaved 1:1 (`train[0], test[0], train[1], test[1], ...`).
    """
    code_set = set(codes)
    raw_by_code_res: dict[tuple[str, str], list[RecallEventRecord]] = defaultdict(list)

    for rec in recall_list:
        pc = rec.product_code.strip().upper()
        if pc not in code_set:
            continue
        if rec.classification and rec.classification not in ("Class I", "Class II"):
            continue
        res_key = rec.res_event_number.strip() or rec.recall_number.strip().upper()
        if not res_key:
            continue
        raw_by_code_res[(pc, res_key)].append(rec)

    by_code_buckets: dict[str, dict[str, list[_RecallSliceGroup]]] = {
        pc: {"train": [], "test": [], "other": []} for pc in codes
    }

    cls_rank = {"Class I": 0, "Class II": 1}
    for (pc, res_key), items in raw_by_code_res.items():
        recall_nums = sorted(
            {r.recall_number.strip().upper() for r in items if r.recall_number.strip()}
        )
        res_event = next(
            (r.res_event_number.strip() for r in items if r.res_event_number.strip()), ""
        )
        k_nums = sorted(
            {k.strip().upper() for r in items for k in r.k_numbers if k and k.strip()}
        )
        init_dates = [
            d
            for r in items
            for d in (r.recall_initiation_date, r.event_date_initiated)
            if d is not None
        ]
        init_date = min(init_dates) if init_dates else None
        classifications = [r.classification.strip() for r in items if r.classification.strip()]
        best_cls = (
            min(classifications, key=lambda c: cls_rank.get(c, 9)) if classifications else ""
        )
        has_reason = any(
            (r.reason_for_recall or r.root_cause_description or r.product_description).strip()
            for r in items
        )
        if init_date is not None and 2020 <= init_date.year <= 2022:
            split: Literal["train", "test", "other"] = "train"
        elif init_date is not None and 2023 <= init_date.year <= 2025:
            split = "test"
        else:
            split = "other"

        by_code_buckets[pc][split].append(
            _RecallSliceGroup(
                product_code=pc,
                res_key=res_key,
                res_event_number=res_event,
                recall_numbers=recall_nums,
                k_numbers=k_nums,
                initiation_date=init_date,
                classification=best_cls,
                has_reason=has_reason,
                split=split,
            )
        )

    def _order_year_balanced(groups: list[_RecallSliceGroup]) -> list[_RecallSliceGroup]:
        if not groups:
            return []
        by_year: dict[int, list[_RecallSliceGroup]] = defaultdict(list)
        for g in groups:
            yr = g.initiation_date.year if g.initiation_date else 0
            by_year[yr].append(g)
        for yr_groups in by_year.values():
            yr_groups.sort(
                key=lambda g: (
                    0 if g.has_reason else 1,
                    0 if g.k_numbers else 1,
                    0 if g.classification == "Class I" else 1,
                    g.initiation_date or date.min,
                    g.res_key,
                )
            )
        ordered_years = sorted(by_year.keys())
        out: list[_RecallSliceGroup] = []
        max_len = max(len(v) for v in by_year.values())
        for idx in range(max_len):
            for yr in ordered_years:
                if idx < len(by_year[yr]):
                    out.append(by_year[yr][idx])
        return out

    balanced_by_code: dict[str, list[_RecallSliceGroup]] = {}
    for pc in codes:
        train_ordered = _order_year_balanced(by_code_buckets[pc]["train"])
        test_ordered = _order_year_balanced(by_code_buckets[pc]["test"])
        other_ordered = _order_year_balanced(by_code_buckets[pc]["other"])

        interleaved: list[_RecallSliceGroup] = []
        max_pair = max(len(train_ordered), len(test_ordered))
        for idx in range(max_pair):
            if idx < len(train_ordered):
                interleaved.append(train_ordered[idx])
            if idx < len(test_ordered):
                interleaved.append(test_ordered[idx])
        interleaved.extend(other_ordered)
        balanced_by_code[pc] = interleaved

    return balanced_by_code


def _round_robin_specs(
    per_code_specs: Mapping[str, Sequence[tuple[str, str, int, str | None]]],
    codes: Sequence[str],
) -> list[tuple[str, str, int, str | None]]:
    out: list[tuple[str, str, int, str | None]] = []
    max_len = max((len(per_code_specs.get(pc, ())) for pc in codes), default=0)
    for idx in range(max_len):
        for pc in codes:
            specs = per_code_specs.get(pc, ())
            if idx < len(specs):
                out.append(specs[idx])
    return out


def sync_maude_api_slice(
    repo: Repository,
    settings: Settings,
    product_codes: Sequence[str] | None = None,
    recalls: Sequence[RecallEventRecord] | None = None,
    min_year: int = 2019,
    max_per_slice: int = 200,
    max_total: int = 4000,
    batch_size: int = 200,
    k_lookup: Mapping[str, Fda510kRecord] | None = None,
    client: httpx.Client | None = None,
) -> tuple[dict[str, Any], list[tuple[date, int]]]:
    """Fetch a balanced, multi-product-code live MAUDE slice via `api.fda.gov/device/event.json`.

    Balances budget across `product_codes` (`FRN`, `CBK`, `OWB`) AND explicitly balances
    Class I/II recalls across train (`2020-2022`) and test (`2023-2025`) initiation years.

    Executes four ordered phases with cumulative per-code budget ceilings so neither Box-H9
    hits nor same-device distractors crowd each other out:
    1. Pre-recall Box-H9 harvest (`removal_correction_number` + pre-recall `date_received` window)
    2. All-time Box-H9 harvest via BOTH `removal_correction_number:"<recall_number>"` (Z-number)
       AND `removal_correction_number:"<res_event_number>"` (FDA RES ID)
    3. Pre-recall window MDRs (`date_received:[init-365d TO init-1d]`) prioritizing recalls with
       Box-H9 links so Track 1 has rich pre-recall pools and accurate watermarks
    4. Same-device (`pma_pmn_number`) distractors + product-code fallback so Track 2 pools
       maintain 5–40% prevalence across train and test recalls
    """
    codes = tuple(c.strip().upper() for c in (product_codes or settings.product_codes))
    spine = KNumberSpine(records=k_lookup, repo=repo)
    recall_list = list(recalls) if recalls is not None else repo.get_eval_recalls(codes)

    balanced_by_code = _group_and_balance_recalls_by_code(recall_list, codes)
    split_counts: dict[str, int] = {"train": 0, "test": 0, "other": 0}
    group_by_key: dict[str, _RecallSliceGroup] = {}
    z_to_groups: dict[str, set[str]] = defaultdict(set)
    res_to_groups: dict[str, set[str]] = defaultdict(set)
    for pc in codes:
        for grp in balanced_by_code[pc]:
            split_counts[grp.split] = split_counts.get(grp.split, 0) + 1
            group_by_key[grp.res_key] = grp
            for z_num in grp.recall_numbers:
                z_to_groups[z_num].add(grp.res_key)
            if grp.res_event_number:
                res_to_groups[grp.res_event_number.upper()].add(grp.res_key)

    per_code_budget = max(1, (max_total + len(codes) - 1) // max(1, len(codes)))
    per_code_counts: dict[str, int] = {pc: 0 for pc in codes}

    # Cumulative per-code ceilings across the 4 phases (unused budget rolls forward)
    p1_ceiling = max(1, int(per_code_budget * 0.25))
    p2_ceiling = max(p1_ceiling, int(per_code_budget * 0.48))
    p3_ceiling = max(p2_ceiling, int(per_code_budget * 0.76))
    p4_ceiling = per_code_budget

    h9_pre_cap = min(20, max(8, max_per_slice // 5))
    h9_group_cap = min(28, max(12, max_per_slice // 3))
    pre_win_cap = min(max_per_slice, max(25, max_per_slice // 2))
    max_h9_groups_per_code = 30

    owns_client = client is None
    http = client or httpx.Client(
        timeout=60.0,
        headers={"User-Agent": "revamp-maude-vigilance/0.1"},
    )

    records_read = 0
    records_written = 0
    leakage_flagged = 0
    slices_executed = 0
    seen_mdr_keys: set[str] = set()
    seen_exprs: set[str] = set()
    date_key_pairs: list[tuple[date, int]] = []
    batch: list[MaudeIngestBundle] = []

    group_h9_fetched: dict[str, int] = defaultdict(int)
    matched_groups_any: dict[str, int] = defaultdict(int)
    matched_groups_pre: dict[str, int] = defaultdict(int)
    phase_counts: dict[str, int] = {
        "h9_pre_recall": 0,
        "h9_all": 0,
        "pre_recall_window": 0,
        "device_distractor": 0,
    }

    def _record_bundle_matches(bundle: MaudeIngestBundle) -> None:
        if bundle.event.leakage_flagged or not bundle.event.earliest_description.strip():
            return
        matched_keys: set[str] = set()
        for link in bundle.box_h9_links:
            norm = link.normalized_id.strip().upper()
            if link.link_type == "z_number":
                matched_keys.update(z_to_groups.get(norm, ()))
            elif link.link_type == "res_event":
                matched_keys.update(res_to_groups.get(norm, ()))
        for res_key in matched_keys:
            matched_groups_any[res_key] += 1
            grp = group_by_key.get(res_key)
            if (
                grp is not None
                and grp.initiation_date is not None
                and bundle.event.date_received < grp.initiation_date
            ):
                matched_groups_pre[res_key] += 1

    def _run_phase(
        phase_name: str,
        specs: Sequence[tuple[str, str, int, str | None]],
        phase_code_ceiling: int,
        group_cap: int | None = None,
    ) -> None:
        nonlocal records_read, records_written, leakage_flagged, slices_executed
        for pc, search_expr, slice_cap, res_key in specs:
            if len(seen_mdr_keys) >= max_total:
                break
            if per_code_counts.get(pc, 0) >= min(per_code_budget, phase_code_ceiling):
                continue
            if group_cap is not None and res_key is not None:
                if group_h9_fetched[res_key] >= group_cap:
                    continue
                slice_cap = min(slice_cap, group_cap - group_h9_fetched[res_key])
                if slice_cap <= 0:
                    continue

            slices_executed += 1
            skip = 0
            fetched_slice = 0
            code_limit = min(per_code_budget, phase_code_ceiling)
            while (
                fetched_slice < slice_cap
                and len(seen_mdr_keys) < max_total
                and per_code_counts.get(pc, 0) < code_limit
            ):
                remaining = min(
                    slice_cap - fetched_slice,
                    max_total - len(seen_mdr_keys),
                    code_limit - per_code_counts.get(pc, 0),
                )
                if group_cap is not None and res_key is not None:
                    remaining = min(remaining, group_cap - group_h9_fetched[res_key])
                page_limit = min(100, remaining)
                if page_limit <= 0:
                    break
                data = _openfda_get_json(
                    http,
                    OPENFDA_EVENT_URL,
                    {"search": search_expr, "limit": page_limit, "skip": skip},
                )
                if not data:
                    break
                rows = data.get("results") or []
                if not rows:
                    break

                for raw in rows:
                    records_read += 1
                    bundle = transform_maude_event(
                        raw,
                        allowed_product_codes=codes,
                        spine=spine,
                    )
                    if bundle is None:
                        continue
                    key = bundle.event.mdr_report_key
                    if key in seen_mdr_keys:
                        continue
                    seen_mdr_keys.add(key)
                    per_code_counts[bundle.event.product_code] = (
                        per_code_counts.get(bundle.event.product_code, 0) + 1
                    )
                    phase_counts[phase_name] += 1
                    if res_key is not None and group_cap is not None:
                        group_h9_fetched[res_key] += 1
                    _record_bundle_matches(bundle)
                    if bundle.event.leakage_flagged:
                        leakage_flagged += 1
                    if bundle.event.earliest_text_key is not None:
                        date_key_pairs.append(
                            (bundle.event.date_received, bundle.event.earliest_text_key)
                        )
                    batch.append(bundle)
                    if len(batch) >= batch_size:
                        records_written += repo.upsert_maude_batch(batch)
                        batch.clear()

                fetched_slice += len(rows)
                if len(rows) < page_limit:
                    break
                skip += len(rows)

    try:
        # Phase 1: Pre-recall Box-H9 harvest (Z-number OR RES ID in [init-365d, init-1d])
        p1_by_code: dict[str, list[tuple[str, str, int, str | None]]] = {pc: [] for pc in codes}
        for pc in codes:
            for grp in balanced_by_code[pc][:max_h9_groups_per_code]:
                if grp.initiation_date is None:
                    continue
                h9_clauses: list[str] = []
                for z_num in grp.recall_numbers[:2]:
                    h9_clauses.append(f'removal_correction_number:"{z_num}"')
                if grp.res_event_number and grp.res_event_number not in grp.recall_numbers:
                    h9_clauses.append(f'removal_correction_number:"{grp.res_event_number}"')
                if not h9_clauses:
                    continue
                h9_expr_part = (
                    h9_clauses[0] if len(h9_clauses) == 1 else f"({' OR '.join(h9_clauses)})"
                )
                win_start = (grp.initiation_date - timedelta(days=365)).strftime("%Y%m%d")
                win_end = (grp.initiation_date - timedelta(days=1)).strftime("%Y%m%d")
                expr = (
                    f"device.device_report_product_code:{pc} AND "
                    f"{h9_expr_part} AND "
                    f"date_received:[{win_start} TO {win_end}]"
                )
                if expr not in seen_exprs:
                    seen_exprs.add(expr)
                    p1_by_code[pc].append((pc, expr, h9_pre_cap, grp.res_key))

        _run_phase(
            "h9_pre_recall",
            _round_robin_specs(p1_by_code, codes),
            phase_code_ceiling=p1_ceiling,
            group_cap=h9_pre_cap,
        )

        # Phase 2: All-time Box-H9 harvest via BOTH Z-number AND RES event ID
        p2_by_code: dict[str, list[tuple[str, str, int, str | None]]] = {pc: [] for pc in codes}
        for pc in codes:
            for grp in balanced_by_code[pc][:max_h9_groups_per_code]:
                for z_num in grp.recall_numbers[:2]:
                    z_expr = (
                        f"device.device_report_product_code:{pc} AND "
                        f'removal_correction_number:"{z_num}"'
                    )
                    if z_expr not in seen_exprs:
                        seen_exprs.add(z_expr)
                        p2_by_code[pc].append((pc, z_expr, h9_group_cap, grp.res_key))
                if grp.res_event_number and grp.res_event_number not in grp.recall_numbers:
                    res_expr = (
                        f"device.device_report_product_code:{pc} AND "
                        f'removal_correction_number:"{grp.res_event_number}"'
                    )
                    if res_expr not in seen_exprs:
                        seen_exprs.add(res_expr)
                        p2_by_code[pc].append((pc, res_expr, h9_group_cap, grp.res_key))

        _run_phase(
            "h9_all",
            _round_robin_specs(p2_by_code, codes),
            phase_code_ceiling=p2_ceiling,
            group_cap=h9_group_cap,
        )

        def _prioritize_matched_train_test(
            groups: Sequence[_RecallSliceGroup],
        ) -> list[_RecallSliceGroup]:
            matched_train = [
                g for g in groups if matched_groups_any.get(g.res_key, 0) > 0 and g.split == "train"
            ]
            matched_test = [
                g for g in groups if matched_groups_any.get(g.res_key, 0) > 0 and g.split == "test"
            ]
            matched_other = [
                g for g in groups if matched_groups_any.get(g.res_key, 0) > 0 and g.split == "other"
            ]
            unmatched = [g for g in groups if matched_groups_any.get(g.res_key, 0) == 0]
            ordered: list[_RecallSliceGroup] = []
            max_m = max(len(matched_train), len(matched_test))
            for idx in range(max_m):
                if idx < len(matched_train):
                    ordered.append(matched_train[idx])
                if idx < len(matched_test):
                    ordered.append(matched_test[idx])
            ordered.extend(matched_other)
            ordered.extend(unmatched)
            return ordered

        # Phase 3: Pre-recall window MDRs (`date_received:[init-365d TO init-1d]`)
        p3_by_code: dict[str, list[tuple[str, str, int, str | None]]] = {pc: [] for pc in codes}
        for pc in codes:
            prioritized = _prioritize_matched_train_test(balanced_by_code[pc])
            for grp in prioritized:
                if grp.initiation_date is None:
                    continue
                win_start = (grp.initiation_date - timedelta(days=365)).strftime("%Y%m%d")
                win_end = (grp.initiation_date - timedelta(days=1)).strftime("%Y%m%d")
                if grp.k_numbers:
                    for k_clean in grp.k_numbers[:2]:
                        expr = (
                            f"device.device_report_product_code:{pc} AND "
                            f"pma_pmn_number:{k_clean} AND "
                            f"date_received:[{win_start} TO {win_end}]"
                        )
                        if expr not in seen_exprs:
                            seen_exprs.add(expr)
                            p3_by_code[pc].append((pc, expr, pre_win_cap, None))
                else:
                    expr = (
                        f"device.device_report_product_code:{pc} AND "
                        f"date_received:[{win_start} TO {win_end}]"
                    )
                    if expr not in seen_exprs:
                        seen_exprs.add(expr)
                        p3_by_code[pc].append((pc, expr, min(30, pre_win_cap), None))

        _run_phase(
            "pre_recall_window",
            _round_robin_specs(p3_by_code, codes),
            phase_code_ceiling=p3_ceiling,
        )

        # Phase 4: Same-device (`pma_pmn_number`) distractors + product-code fallback
        p4_by_code: dict[str, list[tuple[str, str, int, str | None]]] = {pc: [] for pc in codes}
        for pc in codes:
            seen_ks_for_pc: set[str] = set()
            prioritized = _prioritize_matched_train_test(balanced_by_code[pc])
            for grp in prioritized:
                for k_clean in grp.k_numbers[:2]:
                    if not k_clean or k_clean in seen_ks_for_pc:
                        continue
                    seen_ks_for_pc.add(k_clean)
                    k_expr = (
                        f"device.device_report_product_code:{pc} AND "
                        f"date_received:[{min_year}0101 TO 20991231] AND "
                        f"pma_pmn_number:{k_clean}"
                    )
                    if k_expr not in seen_exprs:
                        seen_exprs.add(k_expr)
                        p4_by_code[pc].append((pc, k_expr, max_per_slice, None))
            fallback_expr = (
                f"device.device_report_product_code:{pc} AND "
                f"date_received:[{min_year}0101 TO 20991231]"
            )
            if fallback_expr not in seen_exprs:
                seen_exprs.add(fallback_expr)
                p4_by_code[pc].append((pc, fallback_expr, max_per_slice, None))

        _run_phase(
            "device_distractor",
            _round_robin_specs(p4_by_code, codes),
            phase_code_ceiling=p4_ceiling,
        )

        if batch:
            records_written += repo.upsert_maude_batch(batch)
            batch.clear()
    finally:
        if owns_client:
            http.close()

    stats: dict[str, Any] = {
        "slices_queried": slices_executed,
        "records_read": records_read,
        "records_written": records_written,
        "leakage_flagged": leakage_flagged,
        "per_product_code": per_code_counts,
        "recall_groups_by_split": split_counts,
        "h9_matched_groups": sum(1 for v in matched_groups_any.values() if v > 0),
        "h9_pre_recall_matched_groups": sum(1 for v in matched_groups_pre.values() if v > 0),
        "phase_counts": phase_counts,
    }
    return stats, date_key_pairs


def sync_maude(
    repo: Repository,
    settings: Settings,
    mode: Literal["api-slice", "bulk"] = "api-slice",
    product_codes: Sequence[str] | None = None,
    years: Sequence[int] = (2019, 2020, 2021, 2022, 2023, 2024, 2025),
    recalls: Sequence[RecallEventRecord] | None = None,
    max_per_slice: int = 200,
    max_total: int = 4000,
    batch_size: int = 500,
    force_download: bool = False,
    k_lookup: Mapping[str, Fda510kRecord] | None = None,
    client: httpx.Client | None = None,
) -> tuple[dict[str, Any], list[tuple[date, int]]]:
    """Dispatch MAUDE ingestion in either `api-slice` or `bulk` streaming mode."""
    if mode == "bulk":
        return sync_maude_bulk(
            repo=repo,
            settings=settings,
            product_codes=product_codes,
            years=years,
            batch_size=batch_size,
            force_download=force_download,
            k_lookup=k_lookup,
            client=client,
        )
    return sync_maude_api_slice(
        repo=repo,
        settings=settings,
        product_codes=product_codes,
        recalls=recalls,
        min_year=min(years) if years else 2019,
        max_per_slice=max_per_slice,
        max_total=max_total,
        batch_size=min(batch_size, 250),
        k_lookup=k_lookup,
        client=client,
    )
