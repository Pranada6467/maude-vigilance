"""MAUDE adverse event ingestion (streaming bulk + targeted API-slice) and transformation.

Structural invariants enforced per event:
- Bitemporal raw snapshot hash (`content_sha256`) over canonical JSON.
- Deduplicated `product_problems` preserving order (openFDA repeats them in most reports).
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
import re
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal, TypeVar, get_args

import httpx

from revamp.config import Settings
from revamp.db.repository import Repository
from revamp.ingest.codes import index_codes
from revamp.ingest.entity_resolution import resolve_oem_for_event
from revamp.ingest.fda_510k import KNumberSpine, parse_fda_date
from revamp.ingest.h9_parser import parse_box_h9
from revamp.ingest.leakage import (
    compute_text_sha256,
    detect_leakage_tokens,
    select_earliest_clean_description,
)
from revamp.ingest.linkage import get_linker
from revamp.ingest.openfda import (
    download_file,
    first_str,
    get_json,
    list_partitions,
    open_client,
    stream_zip_items,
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

OPENFDA_EVENT_URL = "https://api.fda.gov/device/event.json"
MAUDE_YEARS = tuple(range(2019, 2026))

_K_TOKEN_RE = re.compile(r"\bK\d{6}\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"(20\d{2})")
_T = TypeVar("_T")


def _canonical_json_sha256(raw: Mapping[str, Any]) -> str:
    payload = json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
    pc = first_str(dev.get("device_report_product_code")).upper()
    if pc:
        return pc
    openfda = dev.get("openfda")
    if isinstance(openfda, Mapping):
        return first_str(openfda.get("product_code") or openfda.get("device_class")).upper()
    return ""


def _extract_primary_pma_pmn(raw: Mapping[str, Any], dev: Mapping[str, Any]) -> str:
    """Extract device-specific 510(k)/PMA number strictly from report/device fields.

    Never fall back to `dev['openfda']['k_number']`, which lists product-code-wide
    clearances across unrelated manufacturers.
    """
    candidates = [
        first_str(raw.get("pma_pmn_number")),
        first_str(dev.get("pma_pmn_number")),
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
    return first_str(dev.get("manufacturer_d_name") or raw.get("manufacturer_name"))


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
        text_type = first_str(entry.get("text_type_code"))
        content = first_str(entry.get("text"))
        by_key[text_key] = MaudeTextRecord(
            mdr_report_key=mdr_report_key,
            mdr_text_key=text_key,
            text_type_code=text_type,
            text_content=content,
            text_sha256=compute_text_sha256(content),
            date_report=parse_fda_date(first_str(entry.get("date_report"))),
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
    mdr_report_key = first_str(raw.get("mdr_report_key"))
    if not mdr_report_key:
        return None

    date_received = parse_fda_date(first_str(raw.get("date_received")))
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
    canonical_oem = resolve_oem_for_event(
        pma_pmn, raw_manufacturer, k_lookup=local_map
    ).canonical_oem
    if f510_rec is None:  # Only the filed name is left, and it can be blank or a city.
        reporter = get_linker().reporting(raw_manufacturer, first_str(raw.get("report_number")))
        canonical_oem = reporter.name

    texts = _parse_mdr_texts(mdr_report_key, raw)
    earliest = select_earliest_clean_description(texts)
    earliest_key = earliest.mdr_text_key if earliest is not None else None
    earliest_desc = earliest.text_content if earliest is not None else ""
    earliest_sha = earliest.text_sha256 if earliest is not None else ""

    model_number = first_str(dev.get("model_number"))
    catalog_number = first_str(dev.get("catalog_number"))
    lot_number = first_str(dev.get("lot_number"))
    brand_name = first_str(dev.get("brand_name"))
    generic_name = first_str(dev.get("generic_name"))

    leakage_flagged = any(
        detect_leakage_tokens(text)
        for text in (earliest_desc, brand_name, generic_name, model_number, catalog_number)
    )

    # Extract device/error/SKU codes strictly from CLEAN fields (never Box H9 or narrative updates)
    extracted_codes = index_codes(earliest_desc, model_number, catalog_number, pma_pmn)

    product_problems = _dedupe_str_list(raw.get("product_problems"))

    # Quarantine mutable fields strictly inside QuarantinedMaudeMetadata + box_h9_links
    raw_h9 = first_str(raw.get("removal_correction_number"))
    box_h9_links = parse_box_h9(raw_h9, mdr_report_key=mdr_report_key)
    quarantined = QuarantinedMaudeMetadata(
        removal_correction_number=raw_h9 or None,
        remedial_action=_dedupe_str_list(raw.get("remedial_action")),
        date_changed=parse_fda_date(first_str(raw.get("date_changed"))),
    )

    content_sha256 = _canonical_json_sha256(raw)

    event = MaudeEventRecord(
        mdr_report_key=mdr_report_key,
        report_number=first_str(raw.get("report_number")),
        date_received=date_received,
        date_of_event=parse_fda_date(first_str(raw.get("date_of_event"))),
        event_type=first_str(raw.get("event_type")),
        product_code=product_code,
        pma_pmn_number=pma_pmn,
        raw_manufacturer=raw_manufacturer,
        canonical_oem=canonical_oem,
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
    years: Sequence[int] = MAUDE_YEARS,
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
    http = client or open_client(180.0)

    records_read = 0
    records_written = 0
    leakage_flagged = 0
    date_key_pairs: list[tuple[date, int]] = []
    batch: list[MaudeIngestBundle] = []

    try:
        if local_zips is not None:
            zip_paths = list(local_zips)
        else:
            cache_dir = settings.data_dir / "raw" / "maude"
            zip_paths = [
                download_file(
                    part["file"],
                    cache_dir / part["file"].rsplit("/", 1)[-1],
                    http,
                    force=force_download,
                )
                for part in list_partitions(http, settings, "event")
                if _partition_matches_years(part, years)
            ]

        for zip_path in zip_paths:
            for raw in stream_zip_items(zip_path):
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
        return _interleave(*(by_year[year] for year in sorted(by_year)))

    balanced_by_code: dict[str, list[_RecallSliceGroup]] = {}
    for pc in codes:
        train_ordered = _order_year_balanced(by_code_buckets[pc]["train"])
        test_ordered = _order_year_balanced(by_code_buckets[pc]["test"])
        other_ordered = _order_year_balanced(by_code_buckets[pc]["other"])

        balanced_by_code[pc] = [*_interleave(train_ordered, test_ordered), *other_ordered]

    return balanced_by_code


def _interleave(*queues: Sequence[_T]) -> list[_T]:
    """Take the first item of every queue, then the second of every queue, and so on."""
    longest = max((len(queue) for queue in queues), default=0)
    return [queue[i] for i in range(longest) for queue in queues if i < len(queue)]


def _year_before(initiation_date: date) -> str:
    """Return the openFDA date clause for the 365 days before a recall began."""
    start = (initiation_date - timedelta(days=365)).strftime("%Y%m%d")
    end = (initiation_date - timedelta(days=1)).strftime("%Y%m%d")
    return f"date_received:[{start} TO {end}]"


@dataclass(frozen=True, slots=True)
class _Slice:
    """One openFDA query: the clauses to AND together, how many rows, and which recall it serves."""

    product_code: str
    expression: str
    max_rows: int
    res_key: str | None = None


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
    http = client or open_client(60.0)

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
        slices: Mapping[str, Sequence[_Slice]],
        phase_code_ceiling: int,
        group_cap: int | None = None,
    ) -> None:
        nonlocal records_read, records_written, leakage_flagged, slices_executed
        for spec in _interleave(*(slices[code] for code in codes)):
            pc, slice_cap, res_key = spec.product_code, spec.max_rows, spec.res_key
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
                data = get_json(
                    http,
                    settings,
                    OPENFDA_EVENT_URL,
                    {"search": spec.expression, "limit": page_limit, "skip": skip},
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

    def _new_phase() -> dict[str, list[_Slice]]:
        return {pc: [] for pc in codes}

    def _add(
        slices: dict[str, list[_Slice]],
        pc: str,
        clauses: Sequence[str],
        max_rows: int,
        res_key: str | None = None,
    ) -> None:
        """Queue a query, unless an earlier phase has already asked it."""
        expr = " AND ".join([f"device.device_report_product_code:{pc}", *clauses])
        if expr not in seen_exprs:
            seen_exprs.add(expr)
            slices[pc].append(_Slice(pc, expr, max_rows, res_key))

    def _h9_clauses(grp: _RecallSliceGroup) -> list[str]:
        ids = list(grp.recall_numbers[:2])
        if grp.res_event_number and grp.res_event_number not in grp.recall_numbers:
            ids.append(grp.res_event_number)
        return [f'removal_correction_number:"{recall_id}"' for recall_id in ids]

    def _matched_first(groups: Sequence[_RecallSliceGroup]) -> list[_RecallSliceGroup]:
        """Put recalls that already have a Box H9 report first, alternating train and test."""
        matched = [g for g in groups if matched_groups_any.get(g.res_key, 0) > 0]
        return [
            *_interleave(
                [g for g in matched if g.split == "train"],
                [g for g in matched if g.split == "test"],
            ),
            *(g for g in matched if g.split == "other"),
            *(g for g in groups if matched_groups_any.get(g.res_key, 0) == 0),
        ]

    try:
        # Phase 1: reports naming the recall in Box H9, received in the year before it
        slices = _new_phase()
        for pc in codes:
            for grp in balanced_by_code[pc][:max_h9_groups_per_code]:
                clauses = _h9_clauses(grp)
                if grp.initiation_date is None or not clauses:
                    continue
                any_id = clauses[0] if len(clauses) == 1 else f"({' OR '.join(clauses)})"
                window = _year_before(grp.initiation_date)
                _add(slices, pc, [any_id, window], h9_pre_cap, grp.res_key)
        _run_phase("h9_pre_recall", slices, p1_ceiling, group_cap=h9_pre_cap)

        # Phase 2: reports naming the recall in Box H9 at any time, by Z-number and by RES ID
        slices = _new_phase()
        for pc in codes:
            for grp in balanced_by_code[pc][:max_h9_groups_per_code]:
                for clause in _h9_clauses(grp):
                    _add(slices, pc, [clause], h9_group_cap, grp.res_key)
        _run_phase("h9_all", slices, p2_ceiling, group_cap=h9_group_cap)

        # Phase 3: all reports on the recalled devices in the year before the recall
        slices = _new_phase()
        for pc in codes:
            for grp in _matched_first(balanced_by_code[pc]):
                if grp.initiation_date is None:
                    continue
                window = _year_before(grp.initiation_date)
                for k_number in grp.k_numbers[:2]:
                    _add(slices, pc, [f"pma_pmn_number:{k_number}", window], pre_win_cap)
                if not grp.k_numbers:
                    _add(slices, pc, [window], min(30, pre_win_cap))
        _run_phase("pre_recall_window", slices, p3_ceiling)

        # Phase 4: other reports on the same devices, then on the whole product code
        slices = _new_phase()
        since = f"date_received:[{min_year}0101 TO 20991231]"
        for pc in codes:
            for grp in _matched_first(balanced_by_code[pc]):
                for k_number in grp.k_numbers[:2]:
                    _add(slices, pc, [since, f"pma_pmn_number:{k_number}"], max_per_slice)
            _add(slices, pc, [since], max_per_slice)
        _run_phase("device_distractor", slices, p4_ceiling)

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
