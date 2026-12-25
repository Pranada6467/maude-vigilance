"""MedWatch Box H9 (`removal_correction_number`) parser.

Parses all three real FDA Box H9 formats:
1. Z-numbers: ``Z-2718-2020``, ``Z-0094-2024`` (normalized to ``Z-NNNN-YYYY``)
2. FDA RES event IDs: ``FDA RES 88071``, ``RES #88071``, ``RES 95382``, ``Z-RES-88071``
3. 21 CFR 806 FEI-date C&R codes: ``3003768277-12/28/2023-01`` (including 24-char FDA
   field truncation where the trailing sequence or year may be cut off)
"""

from __future__ import annotations

import re
from datetime import date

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
    r"\b(?P<fei>\d{7,10})-(?P<month>\d{1,2})[/-](?P<day>\d{1,2})[/-](?P<year>(?:19|20)\d{2})"
    r"(?:-(?P<suffix>[A-Za-z0-9-]+))?",
    re.IGNORECASE,
)

# 21 CFR 806 FEI-date (YYYY-MM-DD or YYYY/MM/DD) with optional suffix
_CFR806_YMD_RE = re.compile(
    r"\b(?P<fei>\d{7,10})-(?P<year>(?:19|20)\d{2})[/-](?P<month>\d{1,2})[/-](?P<day>\d{1,2})"
    r"(?:-(?P<suffix>[A-Za-z0-9-]+))?",
    re.IGNORECASE,
)

# 21 CFR 806 FEI-date with 2-digit year ONLY when followed by a hyphenated sequence suffix
# (avoids misinterpreting truncated 4-digit "20" at the end of a 24-char field as year 2020)
_CFR806_MDY2_RE = re.compile(
    r"\b(?P<fei>\d{7,10})-(?P<month>\d{1,2})[/-](?P<day>\d{1,2})[/-](?P<year>\d{2})"
    r"-(?P<suffix>[A-Za-z0-9-]+)",
    re.IGNORECASE,
)

# Truncated 21 CFR 806 FEI-date (e.g. 24-char FDA truncation: "C&R 3003768277-12/28/202"
# or "3003768277-12/28/" or "3003768277-12/")
_CFR806_TRUNCATED_RE = re.compile(
    r"\b(\d{7,10})-(\d{1,2})[/-](?:\d{0,2}(?:[/-]\d{0,3})?)?(?:\s|$)",
    re.IGNORECASE,
)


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

    # 3a. 21 CFR 806 FEI-date with a four-digit year, in either order
    for pattern in (_CFR806_MDY_RE, _CFR806_YMD_RE):
        for m in pattern.finditer(text):
            fei, suffix = m["fei"], m["suffix"]
            cr_dt = _safe_date(int(m["year"]), int(m["month"]), int(m["day"]))
            matched_cfr_feis.add(fei)
            if cr_dt is not None:
                norm = f"{fei}-{cr_dt.isoformat()}" + (f"-{suffix.upper()}" if suffix else "")
                _add("cfr806_fei_date", norm, fei_number=fei, cr_date=cr_dt)
            elif pattern is _CFR806_MDY_RE:
                _add("cfr806_fei_date", f"{fei}-INVALID-DATE", fei_number=fei)

    # 3b. 21 CFR 806 FEI-date with 2-digit year + explicit sequence suffix
    for m in _CFR806_MDY2_RE.finditer(text):
        fei = m["fei"]
        if fei in matched_cfr_feis:
            continue
        short_year = int(m["year"])
        century = 2000 if short_year <= 50 else 1900
        cr_dt = _safe_date(century + short_year, int(m["month"]), int(m["day"]))
        matched_cfr_feis.add(fei)
        if cr_dt is not None:
            norm = f"{fei}-{cr_dt.isoformat()}-{m['suffix'].upper()}"
            _add("cfr806_fei_date", norm, fei_number=fei, cr_date=cr_dt)

    # 3c. 24-char truncated 21 CFR 806 FEI-date (FEI preserved even if date is truncated)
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
