"""MedWatch Box H9 (`removal_correction_number`) parser and device code extractor.

Parses all three real FDA Box H9 formats:
1. Z-numbers: ``Z-2718-2020``, ``Z-0094-2024`` (normalized to ``Z-NNNN-YYYY``)
2. FDA RES event IDs: ``FDA RES 88071``, ``RES #88071``, ``RES 95382``, ``Z-RES-88071``
3. 21 CFR 806 FEI-date C&R codes: ``3003768277-12/28/2023-01`` (including 24-char FDA
   field truncation where the trailing sequence or year may be cut off)

Also extracts hardware/error/K/model/catalog/Z tokens with exact character offsets.
"""

from __future__ import annotations

import re
from datetime import date
from typing import NamedTuple

from revamp.ingest.codes import numeric_codes
from revamp.models import BoxH9LinkRecord

# --- Box H9 regexes ---

# Z-number: e.g., Z-2718-2020, Z-0094-2024, Z 94-2024
_Z_NUMBER_RE = re.compile(
    r"\bZ[-\s]?(\d{1,5})[-\s]?((?:19|20)\d{2})\b",
    re.IGNORECASE,
)

# FDA RES ID: e.g., FDA RES 88071, RES #88071, RES 95382, Z-RES-88071, RES-88071
_RES_EVENT_RE = re.compile(
    r"(?:\bFDA\s+)?(?:\bZ[-/\s]*)?\bRES(?:\s*EVENT)?(?:\s*(?:ID|NO\.?|NUMBER))?\s*[:#-]?\s*(\d{4,7})\b",
    re.IGNORECASE,
)

# Bare 5-6 digit FDA RES ID (when entire Box H9 field is just the RES ID, e.g. "88071")
_BARE_RES_EVENT_RE = re.compile(r"^\s*#?\s*(\d{5,6})\s*$")

# 21 CFR 806 FEI-date (MM/DD/YYYY or MM-DD-YYYY) with optional (possibly truncated) suffix
_CFR806_MDY_RE = re.compile(
    r"\b(\d{7,10})-(\d{1,2})[/-](\d{1,2})[/-]((?:19|20)\d{2})(?:-([A-Za-z0-9-]+))?(?:-)?",
    re.IGNORECASE,
)

# 21 CFR 806 FEI-date (YYYY-MM-DD or YYYY/MM/DD) with optional suffix
_CFR806_YMD_RE = re.compile(
    r"\b(\d{7,10})-((?:19|20)\d{2})[/-](\d{1,2})[/-](\d{1,2})(?:-([A-Za-z0-9-]+))?(?:-)?",
    re.IGNORECASE,
)

# 21 CFR 806 FEI-date with 2-digit year ONLY when followed by a hyphenated sequence suffix
# (avoids misinterpreting truncated 4-digit "20" at the end of a 24-char field as year 2020)
_CFR806_MDY2_RE = re.compile(
    r"\b(\d{7,10})-(\d{1,2})[/-](\d{1,2})[/-](\d{2})-([A-Za-z0-9-]+)",
    re.IGNORECASE,
)

# Truncated 21 CFR 806 FEI-date (e.g. 24-char FDA truncation: "C&R 3003768277-12/28/202"
# or "3003768277-12/28/" or "3003768277-12/")
_CFR806_TRUNCATED_RE = re.compile(
    r"\b(\d{7,10})-(\d{1,2})[/-](?:\d{0,2}(?:[/-]\d{0,3})?)?(?:\s|$)",
    re.IGNORECASE,
)

# --- Code token extraction regexes ---

_K_NUMBER_RE = re.compile(r"\bK\d{6}\b", re.IGNORECASE)

# Dotted device/pump error codes (e.g. 240.4150, 242.4030, 12.34.56)
_DOTTED_ERROR_RE = re.compile(
    r"\b(?:\d{2,4}\.\d{3,5}(?:\.\d{1,4})?|\d{1,4}\.\d{1,4}\.\d{1,4})\b"
)

# Hyphenated SKUs / model / catalog numbers (e.g. PRT-00490-001, 15031-000-0028, Z-800WF)
_HYPHENATED_SKU_RE = re.compile(r"\b[A-Za-z0-9]{1,8}(?:-[A-Za-z0-9]{2,8}){1,4}\b")

# Compact alphanumeric model tokens with letter prefix + >=3 digits + optional letter suffix
# (e.g. Z800WF, PCU8015) - avoids units like 50mL, 120V, 24hr
_COMPACT_MODEL_RE = re.compile(r"\b[A-Za-z]{1,4}\d{3,6}[A-Za-z]{1,4}\b")

# Hardware subsystem acronyms (uppercase to avoid matching lowercase English words like "led")
_SUBSYSTEM_CODE_RE = re.compile(
    r"\b(?:IFT|IUI|DLM|DIMM|LVP|LED|PCU|PCB|PCA|PSU|EEPROM|FPGA|ASIC|BBU)\b"
)

_ISO_DATE_RE = re.compile(r"^(?:19|20)\d{2}-\d{2}-\d{2}$")
_US_DATE_DASH_RE = re.compile(r"^\d{2}-\d{2}-(?:19|20)\d{2}$")


class ExtractedCodeSpan(NamedTuple):
    """Extracted code token with exact character offsets in the source text."""

    token: str
    normalized_token: str
    kind: str
    start: int
    end: int


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_box_h9(
    raw_value: str | None,
    mdr_report_key: str = "",
) -> list[BoxH9LinkRecord]:
    """Parse MedWatch Box H9 (`removal_correction_number`) into structured link records.

    Handles Z-numbers, FDA RES IDs, and 21 CFR 806 FEI-date C&R codes (including 24-char
    FDA field truncation). Deduplicates results by `(link_type, normalized_id)`.
    """
    if not raw_value:
        return []
    text = raw_value.strip()
    if not text:
        return []

    links: list[BoxH9LinkRecord] = []
    seen: set[tuple[str, str]] = set()
    matched_cfr_feis: set[str] = set()

    def _add(
        link_type: str,
        normalized_id: str,
        fei_number: str = "",
        cr_date: date | None = None,
    ) -> None:
        key = (link_type, normalized_id)
        if key in seen:
            return
        seen.add(key)
        links.append(
            BoxH9LinkRecord(
                mdr_report_key=mdr_report_key,
                raw_value=text,
                link_type=link_type,  # type: ignore[arg-type]
                normalized_id=normalized_id,
                fei_number=fei_number,
                cr_date=cr_date,
            )
        )

    # 1. Z-numbers: normalize to uppercase Z-NNNN-YYYY
    for m in _Z_NUMBER_RE.finditer(text):
        seq, year = m.group(1), m.group(2)
        seq_padded = seq.zfill(4) if len(seq) < 4 else seq
        _add("z_number", f"Z-{seq_padded}-{year}")

    # 2. FDA RES event IDs: extract numeric event ID
    for m in _RES_EVENT_RE.finditer(text):
        res_id = m.group(1).lstrip("0") or m.group(1)
        _add("res_event", res_id)

    # 3a. 21 CFR 806 FEI-date (MM/DD/YYYY)
    for m in _CFR806_MDY_RE.finditer(text):
        fei, month_s, day_s, year_s, suffix = (
            m.group(1),
            m.group(2),
            m.group(3),
            m.group(4),
            m.group(5),
        )
        cr_dt = _safe_date(int(year_s), int(month_s), int(day_s))
        matched_cfr_feis.add(fei)
        if cr_dt is not None:
            norm = f"{fei}-{cr_dt.isoformat()}" + (f"-{suffix.upper()}" if suffix else "")
            _add("cfr806_fei_date", norm, fei_number=fei, cr_date=cr_dt)
        else:
            _add("cfr806_fei_date", f"{fei}-INVALID-DATE", fei_number=fei, cr_date=None)

    # 3b. 21 CFR 806 FEI-date (YYYY-MM-DD)
    for m in _CFR806_YMD_RE.finditer(text):
        fei, year_s, month_s, day_s, suffix = (
            m.group(1),
            m.group(2),
            m.group(3),
            m.group(4),
            m.group(5),
        )
        cr_dt = _safe_date(int(year_s), int(month_s), int(day_s))
        matched_cfr_feis.add(fei)
        if cr_dt is not None:
            norm = f"{fei}-{cr_dt.isoformat()}" + (f"-{suffix.upper()}" if suffix else "")
            _add("cfr806_fei_date", norm, fei_number=fei, cr_date=cr_dt)

    # 3c. 21 CFR 806 FEI-date with 2-digit year + explicit sequence suffix
    for m in _CFR806_MDY2_RE.finditer(text):
        fei, month_s, day_s, yy_s, suffix = (
            m.group(1),
            m.group(2),
            m.group(3),
            m.group(4),
            m.group(5),
        )
        if fei in matched_cfr_feis:
            continue
        yy = int(yy_s)
        full_year = 2000 + yy if yy <= 50 else 1900 + yy
        cr_dt = _safe_date(full_year, int(month_s), int(day_s))
        matched_cfr_feis.add(fei)
        if cr_dt is not None:
            norm = f"{fei}-{cr_dt.isoformat()}-{suffix.upper()}"
            _add("cfr806_fei_date", norm, fei_number=fei, cr_date=cr_dt)

    # 3d. 24-char truncated 21 CFR 806 FEI-date (FEI preserved even if date is truncated)
    for m in _CFR806_TRUNCATED_RE.finditer(text):
        fei = m.group(1)
        if fei in matched_cfr_feis:
            continue
        matched_cfr_feis.add(fei)
        _add("cfr806_fei_date", f"{fei}-TRUNCATED", fei_number=fei, cr_date=None)

    # 4. Bare 5-6 digit FDA RES ID fallback (only when no other Box H9 format matched)
    if not links:
        bare_m = _BARE_RES_EVENT_RE.match(text)
        if bare_m:
            res_id = bare_m.group(1).lstrip("0") or bare_m.group(1)
            _add("res_event", res_id)

    return links


def extract_codes_with_offsets(text: str) -> list[ExtractedCodeSpan]:
    """Extract hardware, error, K-number, SKU/model/catalog, and Z tokens with char offsets.

    Returns a list of ``ExtractedCodeSpan(token, normalized_token, kind, start, end)``
    sorted by `(start, end, kind)`. For hyphenated SKUs containing letters (e.g. ``Z-800WF``),
    both the hyphenated form (``kind="sku"``) and hyphen-stripped variant (``Z800WF``,
    ``kind="sku_compact"``) are emitted at the exact same source character offsets.
    """
    if not text:
        return []

    spans: list[ExtractedCodeSpan] = []
    seen: set[tuple[str, str, int, int]] = set()
    z_ranges: list[tuple[int, int]] = []

    def _emit(token: str, normalized: str, kind: str, start: int, end: int) -> None:
        key = (normalized, kind, start, end)
        if key in seen:
            return
        seen.add(key)
        spans.append(ExtractedCodeSpan(token, normalized, kind, start, end))

    # 1. Z-numbers
    for m in _Z_NUMBER_RE.finditer(text):
        seq, year = m.group(1), m.group(2)
        seq_padded = seq.zfill(4) if len(seq) < 4 else seq
        z_ranges.append((m.start(), m.end()))
        _emit(m.group(0), f"Z-{seq_padded}-{year}", "z_number", m.start(), m.end())

    # 2. K-numbers (K\d{6})
    for m in _K_NUMBER_RE.finditer(text):
        tok = m.group(0)
        _emit(tok, tok.upper(), "k_number", m.start(), m.end())

    # 3. Dotted error codes (240.4150, 242.4030, etc.)
    for m in _DOTTED_ERROR_RE.finditer(text):
        tok = m.group(0)
        _emit(tok, tok.upper(), "error_code", m.start(), m.end())

    for kind, match in numeric_codes(text):
        _emit(match[1], match[1], kind, match.start(1), match.end(1))

    # 4. Hyphenated SKUs / catalog / model codes (PRT-00490-001, 15031-000-0028, Z-800WF)
    for m in _HYPHENATED_SKU_RE.finditer(text):
        tok = m.group(0)
        start, end = m.start(), m.end()
        # Require at least one digit so normal hyphenated words (e.g. "pre-recall") are excluded
        if not any(ch.isdigit() for ch in tok):
            continue
        if re.fullmatch(r"\d{5}-\d{4}", tok):  # ZIP+4
            continue
        # Exclude ISO/US dates
        if _ISO_DATE_RE.match(tok) or _US_DATE_DASH_RE.match(tok):
            continue
        # Exclude ranges already captured as Z-numbers
        if any(start >= zs and end <= ze for zs, ze in z_ranges):
            continue
        norm = tok.upper()
        _emit(tok, norm, "sku", start, end)
        compact = norm.replace("-", "")
        if compact != norm:
            _emit(tok, compact, "sku_compact", start, end)

    # 5. Compact alphanumeric model codes (e.g. Z800WF, PCU8015)
    for m in _COMPACT_MODEL_RE.finditer(text):
        tok = m.group(0)
        start, end = m.start(), m.end()
        # Skip if already inside a hyphenated SKU or K-number
        if any(s.start <= start and s.end >= end for s in spans):
            continue
        _emit(tok, tok.upper(), "model_code", start, end)

    # 6. Hardware subsystem acronyms (IFT, IUI, DLM, DIMM, LVP, LED, ...)
    for m in _SUBSYSTEM_CODE_RE.finditer(text):
        tok = m.group(0)
        start, end = m.start(), m.end()
        if any(s.start <= start and s.end >= end for s in spans):
            continue
        _emit(tok, tok.upper(), "hardware_subsystem", start, end)

    spans.sort(key=lambda s: (s.start, s.end, s.kind, s.normalized_token))
    return spans


def extract_clean_code_tokens(
    *texts: str,
    include_z_numbers: bool = False,
) -> list[str]:
    """Return deduplicated uppercase normalized code tokens across one or more clean fields.

    By default excludes Z-numbers (`include_z_numbers=False`) to enforce G0 zero leakage
    on indexed `extracted_codes`.
    """
    tokens: list[str] = []
    seen: set[str] = set()
    for chunk in texts:
        if not chunk:
            continue
        for span in extract_codes_with_offsets(chunk):
            if not include_z_numbers and span.kind == "z_number":
                continue
            if span.normalized_token not in seen:
                seen.add(span.normalized_token)
                tokens.append(span.normalized_token)
    return tokens
