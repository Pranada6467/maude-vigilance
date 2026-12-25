"""Turn a typed query into `SearchFilters` by rule."""

from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from typing import Any

from revamp.ingest.codes import query_codes
from revamp.ingest.entity_resolution import find_known_oem
from revamp.models import ProductCode, SearchFilters
from revamp.retrieval.negation import (
    FAILURE_PROSE_PREFIX_RE,
    MINUS_TOKEN_RE,
    PSEUDO_NEGATION_RE,
)

_MAX_QUERY_CHARS = 2000

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_CONTROL_CHARS_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\ufeff]"
)
_K_NUMBER_RE = re.compile(r"\b(K\d{6})\b", re.IGNORECASE)
_PRODUCT_CODE_EXPLICIT_RE = re.compile(
    r"(?:\b(?:product\s+code|procode|code)\s*[:=]?\s*|\b)(FRN|CBK|OWB)\b",
    re.IGNORECASE,
)

# Temporal cutoff patterns
_DATE_PREFIX_GROUP = r"(as\s+of|before|prior\s+to|cutoff|until|through|up\s+to)"
_AS_OF_ISO_DATE_RE = re.compile(
    rf"\b{_DATE_PREFIX_GROUP}\s+(\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}})\b",
    re.IGNORECASE,
)
_AS_OF_QUARTER_RE = re.compile(
    rf"\b{_DATE_PREFIX_GROUP}\s+(?:Q([1-4])\s*[-/]?\s*(\d{{4}})|(\d{{4}})\s*[-/]?\s*Q([1-4]))\b",
    re.IGNORECASE,
)
_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
_MONTH_NAMES_PATTERN = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_AS_OF_YEAR_MONTH_RE = re.compile(
    rf"\b{_DATE_PREFIX_GROUP}\s+(?:(\d{{4}})[-/](\d{{1,2}})|({_MONTH_NAMES_PATTERN})\.?\s+(\d{{4}}))\b(?!-\d|/\d)",
    re.IGNORECASE,
)
_AS_OF_YEAR_RE = re.compile(
    rf"\b{_DATE_PREFIX_GROUP}\s+(\d{{4}})\b(?!-\d|/\d)",
    re.IGNORECASE,
)

_BAD_DATE = "'{}' is not a valid date from 1980 to 2035."

# Non-cutoff date mentions ("in 2024", "after Q3 2023", "between 2021 and 2024"). These never set a
# filter; they are only compared against an explicit caller cutoff to report a conflict.
_DATE_TOKEN = (
    r"(?:\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?|Q[1-4]\s*[-/]?\s*\d{4}|\d{4}\s*[-/]?\s*Q[1-4]"
    rf"|(?:{_MONTH_NAMES_PATTERN})\.?\s+\d{{4}}|\d{{4}})"
)
_DATE_MENTION_RE = re.compile(
    r"\b(in|during|on|after|post|since|from|between)\s+(?:(?:early|mid|late)[\s-]+)?"
    rf"({_DATE_TOKEN})(?:\s*(?:and|to|through|until|-|\u2013)\s*({_DATE_TOKEN}))?(?![\w-]|\.\d)",
    re.IGNORECASE,
)

_QUOTED_PHRASE_RE = re.compile(r"""["']([^"']{2,64})["']""")
_OEM_PREFIX_RE = re.compile(
    r"\b(?:oem|brand|manufacturer|mfr)\s*[:=]\s*[\"']?([^\W_][^,;:\"]{0,60}?)[\"']?"
    r"(?=[,;]|(?<!\b\w)\.(?:\s|$)|\s*$|\b(?:as\s+of|before|prior\s+to|until|cutoff|without|not|excluding|exclude|"
    r"except|product\s+code)\b)",
    re.IGNORECASE,
)
_QUOTED_OEM_RE = re.compile(
    r"\b(?:oem|brand|manufacturer|mfr)\s*[:=]\s*"
    r"(?:\"([^\"]*[^\W_][^\"]*)\"|'([^']*[^\W_][^']*)'(?!\w))",
    re.IGNORECASE,
)
_LEGAL_TAIL_RE = re.compile(
    r"(?:\.?\s*,?\s*(?:inc|llc|ltd|corp|co|gmbh|kgaa)\b(?!-))+\.?", re.IGNORECASE
)
_OEM_CLAUSE_RE = re.compile(r"\b(?:oem|brand|manufacturer|mfr)\s*[:=]", re.IGNORECASE)
_EVENT_TYPE_RE = re.compile(
    r"\b(?:event\s+type\s*[:=]?\s*|only\s+)(deaths?|injur(?:y|ies)|malfunctions?)\b",
    re.IGNORECASE,
)

# Exclusion extraction patterns
_EXPLICIT_EXCLUDE_LIST_RE = re.compile(
    r"\b(excluding|exclude|without|except)\s+"
    r"""((?:["'][^"']{2,40}["']|[A-Za-z0-9][A-Za-z0-9\-_./ ]{1,48}?))"""
    r"(?=[.;:!?\n]|$|\b(?:but|however|with|for|on|in|before|prior\s+to|as\s+of|until|cutoff|"
    r"from|excluding|exclude|without|except|not|no|product\s+code|event\s+type)\b)",
    re.IGNORECASE,
)
_SIMPLE_NEG_EXCLUDE_RE = re.compile(
    r"\b(not|no)\s+"
    r"""((?:["'][^"']{2,40}["']|[A-Za-z0-9][A-Za-z0-9\-_./ ]{1,36}?))"""
    r"(?=[,.;:!?\n]|$|\b(?:and|or|but|however|with|for|on|in|before|prior\s+to|as\s+of|"
    r"until|cutoff|from|excluding|exclude|without|except|not|no|product\s+code|event\s+type)\b)",
    re.IGNORECASE,
)
_EXCLUDE_SPLIT_RE = re.compile(r"\s*(?:,|/|\band\b|\bor\b)\s*", re.IGNORECASE)
_EXCLUDE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "for",
        "by",
        "with",
        "from",
        "any",
        "all",
        "related",
        "issues",
        "issue",
        "problems",
        "problem",
        "events",
        "event",
        "reports",
        "report",
    }
)


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = item.strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def sanitize_query(raw_query: str) -> str:
    """Strip control characters and ANSI escapes, collapse whitespace, and cap the length."""
    if not raw_query:
        return ""
    text = _ANSI_ESCAPE_RE.sub(" ", raw_query)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > _MAX_QUERY_CHARS:
        text = text[:_MAX_QUERY_CHARS].strip()
    return text


def _is_exclusive_prefix(prefix: str) -> bool:
    low = re.sub(r"\s+", " ", prefix.strip().lower())
    return low in ("before", "prior to")


def _parse_iso_date(raw: str) -> date | None:
    parts = re.split(r"[-/]", raw.strip())
    if len(parts) != 3:
        return None
    try:
        year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
        if not (1980 <= year <= 2035):
            return None
        return date(year, month, day)
    except ValueError:
        return None


def names_a_cutoff(text: str) -> bool:
    """Whether `text` has a phrase such as "before 2024" that `raw_query` would read as a date."""
    try:
        return _extract_temporal_cutoff(text)[0] is not None
    except ValueError:
        return True


def _extract_temporal_cutoff(text: str) -> tuple[date | None, str]:
    """Extract a temporal cutoff date and return `(as_of_date, text_without_date_clause)`.

    Only reports received before the returned day are kept, so "as of 2023" gives 1 January 2024.
    """
    # 1. Exact ISO date ("prior to 2023-08-16", "as of 2022-06-01", "before 2023/08/16")
    m = _AS_OF_ISO_DATE_RE.search(text)
    if m:
        parsed_dt = _parse_iso_date(m.group(2))
        if parsed_dt is not None:
            return (parsed_dt, _AS_OF_ISO_DATE_RE.sub(" ", text, count=1))
        raise ValueError(_BAD_DATE.format(m.group(0).strip()))

    # 2. Quarter + year ("as of Q2 2023", "before Q1 2024", "prior to 2023-Q3")
    m = _AS_OF_QUARTER_RE.search(text)
    if m:
        prefix = m.group(1)
        if m.group(2) and m.group(3):
            quarter, year = int(m.group(2)), int(m.group(3))
        else:
            year, quarter = int(m.group(4)), int(m.group(5))
        if 1980 <= year <= 2035:
            if _is_exclusive_prefix(prefix):
                start_month = (quarter - 1) * 3 + 1
                parsed_dt = date(year, start_month, 1)
            else:
                end_month = quarter * 3
                end_day = calendar.monthrange(year, end_month)[1]
                parsed_dt = date(year, end_month, end_day) + timedelta(days=1)
            return (parsed_dt, _AS_OF_QUARTER_RE.sub(" ", text, count=1))
        raise ValueError(_BAD_DATE.format(m.group(0).strip()))

    # 3. Year-month or Month-name Year ("before 2023-08", "as of Aug 2023")
    m = _AS_OF_YEAR_MONTH_RE.search(text)
    if m:
        prefix = m.group(1)
        if m.group(2) and m.group(3):
            year, month = int(m.group(2)), int(m.group(3))
        else:
            month = _MONTH_MAP[m.group(4).lower()]
            year = int(m.group(5))
        if 1980 <= year <= 2035 and 1 <= month <= 12:
            if _is_exclusive_prefix(prefix):
                parsed_dt = date(year, month, 1)
            else:
                last = date(year, month, calendar.monthrange(year, month)[1])
                parsed_dt = last + timedelta(days=1)
            return (parsed_dt, _AS_OF_YEAR_MONTH_RE.sub(" ", text, count=1))
        raise ValueError(_BAD_DATE.format(m.group(0).strip()))

    # 4. Year-only ("before 2024", "prior to 2024", "as of 2023")
    m = _AS_OF_YEAR_RE.search(text)
    if m:
        prefix = m.group(1)
        year = int(m.group(2))
        if 1980 <= year <= 2035:
            parsed_dt = date(year, 1, 1) if _is_exclusive_prefix(prefix) else date(year + 1, 1, 1)
            return (parsed_dt, _AS_OF_YEAR_RE.sub(" ", text, count=1))

    return (None, text)


def _date_token_period(token: str) -> tuple[date, date] | None:
    """Return the first and last day covered by a `_DATE_TOKEN` match."""
    if re.fullmatch(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", token):
        day = _parse_iso_date(token)
        return (day, day) if day is not None else None
    year_match = re.search(r"\d{4}", token)
    if year_match is None:
        return None
    year = int(year_match.group(0))
    first_month, last_month = 1, 12
    if quarter := re.search(r"Q([1-4])", token, re.IGNORECASE):
        last_month = int(quarter.group(1)) * 3
        first_month = last_month - 2
    elif month_name := re.match(r"[A-Za-z]+", token):
        first_month = last_month = _MONTH_MAP[month_name.group(0).lower()]
    elif month_num := re.fullmatch(r"\d{4}[-/](\d{1,2})", token):
        first_month = last_month = int(month_num.group(1))
    if not (1980 <= year <= 2035 and 1 <= first_month <= 12):
        return None
    last_day = calendar.monthrange(year, last_month)[1]
    return (date(year, first_month, 1), date(year, last_month, last_day))


def _date_mention_conflicts(text: str, cutoff: date) -> list[str]:
    """Report date mentions in `text` that ask for reports on or after an exclusive `cutoff`."""
    notes: list[str] = []
    for m in _DATE_MENTION_RE.finditer(text):
        period = _date_token_period(m.group(2))
        if period is None:
            continue
        first, last = period
        range_end = _date_token_period(m.group(3)) if m.group(3) else None
        if range_end is not None:
            latest_requested = range_end[1]
        elif m.group(1).lower() in ("after", "post"):
            latest_requested = last + timedelta(days=1)
        elif m.group(1).lower() in ("since", "from"):
            latest_requested = first
        else:
            latest_requested = last
        if latest_requested >= cutoff:
            notes.append(
                f"Query mentions '{m.group(0)}', which reaches past the explicit as_of_date "
                f"{cutoff.isoformat()}; only reports received before that date are searched."
            )
    return notes


def enforce_caller_scope(parsed: SearchFilters, caller: SearchFilters | None) -> SearchFilters:
    """Constrain query-derived filters to the scope the caller set explicitly.

    `as_of_date` is a hard upper bound: a parsed date may only move it earlier. Single-valued
    entity filters always keep the caller's value. `event_types` may only shrink and
    `exclude_terms` may only grow. Every rejected parsed value is reported in `scope_notes`.
    """
    if caller is None:
        return parsed

    notes = [*caller.scope_notes, *parsed.scope_notes]
    updates: dict[str, Any] = {}

    if caller.as_of_date is not None:
        if parsed.as_of_date is None:
            updates["as_of_date"] = caller.as_of_date
        elif parsed.as_of_date > caller.as_of_date:
            updates["as_of_date"] = caller.as_of_date
            notes.append(
                f"Query cutoff {parsed.as_of_date.isoformat()} is later than the explicit "
                f"as_of_date {caller.as_of_date.isoformat()}; the explicit as_of_date was kept."
            )

    for field in ("k_number", "product_code", "brand_or_oem"):
        explicit = getattr(caller, field)
        if not explicit:
            continue
        updates[field] = explicit
        requested = getattr(parsed, field)
        if requested and requested.strip().lower() != explicit.strip().lower():
            notes.append(
                f"Query {field} '{requested}' conflicts with the explicit {field} "
                f"'{explicit}'; the explicit value was kept."
            )

    if caller.event_types:
        requested_types = {t.strip().lower() for t in parsed.event_types}
        explicit_types = {t.strip().lower() for t in caller.event_types}
        kept = [t for t in caller.event_types if t.strip().lower() in requested_types]
        updates["event_types"] = kept or list(caller.event_types)
        rejected = [t for t in parsed.event_types if t.strip().lower() not in explicit_types]
        if rejected:
            notes.append(
                f"Query event types {', '.join(rejected)} are outside the explicit event_types "
                f"{', '.join(caller.event_types)} and were ignored."
            )

    updates["scope_notes"] = _dedupe(notes)
    return parsed.model_copy(update=updates)


def _clean_exclusion_fragment(fragment: str) -> str:
    raw = fragment.strip(" ,.;:!?\"'")
    if not raw:
        return ""
    tokens = [tok for tok in re.split(r"\s+", raw.lower()) if tok and tok not in _EXCLUDE_STOPWORDS]
    if not tokens:
        return ""
    return " ".join(tokens[:3])


def _extract_query_exclusions(text: str) -> tuple[list[str], str]:
    """Extract deterministic exclusion terms and strip exclusion clauses from query text."""
    excluded: list[str] = []
    spans_to_strip: list[tuple[int, int]] = []

    for m in MINUS_TOKEN_RE.finditer(text):
        cleaned_tok = _clean_exclusion_fragment(m.group(1))
        if cleaned_tok:
            excluded.append(cleaned_tok)
            spans_to_strip.append((m.start(), m.end()))

    for m in _EXPLICIT_EXCLUDE_LIST_RE.finditer(text):
        full_match = text[m.start() : m.end()]
        if PSEUDO_NEGATION_RE.match(full_match):
            continue
        body = m.group(2).strip()
        if not body:
            continue
        found_any = False
        for part in _EXCLUDE_SPLIT_RE.split(body):
            item = _clean_exclusion_fragment(part)
            if item:
                excluded.append(item)
                found_any = True
        if found_any:
            spans_to_strip.append((m.start(), m.end()))

    for m in _SIMPLE_NEG_EXCLUDE_RE.finditer(text):
        # Skip spans already captured by explicit exclusion list matches
        if any(s <= m.start() < e for s, e in spans_to_strip):
            continue
        full_match = text[m.start() : m.end()]
        if PSEUDO_NEGATION_RE.match(full_match):
            continue
        prefix = text[: m.start()]
        if FAILURE_PROSE_PREFIX_RE.search(prefix):
            continue
        item = _clean_exclusion_fragment(m.group(2))
        if item:
            excluded.append(item)
            spans_to_strip.append((m.start(), m.end()))

    if not spans_to_strip:
        return ([], text)

    # Mask matched exclusion spans out of `text` so excluded words don't stay in positive query_text
    spans_to_strip.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans_to_strip:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    chunks: list[str] = []
    cursor = 0
    for start, end in merged:
        chunks.append(text[cursor:start])
        cursor = end
    chunks.append(text[cursor:])
    stripped = " ".join(chunks)

    return (_dedupe(excluded), stripped)


def parse_query_deterministic(
    raw_query: str,
    defaults: SearchFilters | None = None,
) -> SearchFilters:
    """Deterministically extract structured `SearchFilters` from a natural-language query.

    `defaults` is explicit caller scope: the query may narrow it but never widen or replace it.
    """
    base = defaults.model_copy(deep=True) if defaults is not None else SearchFilters()
    text = sanitize_query(raw_query)
    if not text:
        return base

    # 0. A quoted brand is taken whole, before its punctuation or words can mean anything else.
    quoted_oem = _QUOTED_OEM_RE.search(text)
    if quoted_oem:
        text = f"{text[: quoted_oem.start()]} {text[quoted_oem.end() :]}"
    cleaned = text

    # 1. K-number
    k_match = _K_NUMBER_RE.search(text)
    k_number = k_match.group(1).upper() if k_match else base.k_number
    if k_match:  # It is a filter now, not a word to search for or part of a brand.
        cleaned = re.sub(rf"\b{k_number}\b", " ", cleaned, flags=re.IGNORECASE)

    # 2. Product code (FRN / CBK / OWB)
    product_code: ProductCode | None = base.product_code
    p_match = _PRODUCT_CODE_EXPLICIT_RE.search(text)
    if p_match:
        code_val = p_match.group(1).upper()
        if code_val in ("FRN", "CBK", "OWB"):
            product_code = code_val  # type: ignore[assignment]
            cleaned = _PRODUCT_CODE_EXPLICIT_RE.sub(" ", cleaned, count=1)

    # 3. Temporal cutoff ("prior to 2023-08-16", "as of Q2 2023", "before 2024", ...)
    as_of_date = base.as_of_date
    parsed_dt, cleaned = _extract_temporal_cutoff(cleaned)
    if parsed_dt is not None:
        as_of_date = parsed_dt
    scope_notes = (
        _date_mention_conflicts(cleaned, base.as_of_date) if base.as_of_date is not None else []
    )

    # 4. Explicit event type filters
    event_types: list[str] = []
    for ev_m in _EVENT_TYPE_RE.finditer(cleaned):
        raw_et = ev_m.group(1).lower()
        if raw_et.startswith("death"):
            event_types.append("Death")
        elif raw_et.startswith("injur"):
            event_types.append("Injury")
        elif raw_et.startswith("malfunction"):
            event_types.append("Malfunction")
    cleaned = _EVENT_TYPE_RE.sub(" ", cleaned)

    # 5. Brand / OEM extraction
    brand_or_oem = base.brand_or_oem
    oem_m = quoted_oem or _OEM_PREFIX_RE.search(cleaned)
    if quoted_oem:
        brand_or_oem = (quoted_oem[1] or quoted_oem[2]).strip()
    elif oem_m:
        brand_or_oem, end = oem_m[1].strip(), oem_m.end()
        if tail := _LEGAL_TAIL_RE.match(cleaned, end):  # "Acme, Inc." is one name.
            brand_or_oem, end = brand_or_oem + tail[0], tail.end()
        cleaned = f"{cleaned[: oem_m.start()]} {cleaned[end:]}"
    if _OEM_CLAUSE_RE.search(cleaned):
        raise ValueError("Give one brand or manufacturer, with a letter or a digit in it.")
    if not oem_m and not brand_or_oem:
        brand_or_oem = find_known_oem(text) or None

    # 6. Exclusion terms ("excluding battery", "not software", "without X", "-Z")
    # Run before quoted/code extraction so excluded phrases do not leak into exact_codes.
    new_excludes, cleaned = _extract_query_exclusions(cleaned)
    exclude_terms = _dedupe([*base.exclude_terms, *new_excludes])

    # 7. Quoted exact codes & device codes from remaining positive query text
    quoted = [m.group(1).strip() for m in _QUOTED_PHRASE_RE.finditer(cleaned)]
    exact_codes = _dedupe([*base.exact_codes, *quoted, *query_codes(cleaned)])

    # Tidy residual query text while keeping core failure/code terms intact
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:").removeprefix(". ")

    parsed = SearchFilters(
        k_number=k_number,
        product_code=product_code,
        brand_or_oem=brand_or_oem,
        as_of_date=as_of_date,
        query_text=cleaned,
        exact_codes=exact_codes,
        exclude_terms=exclude_terms,
        event_types=_dedupe(event_types),
        limit=base.limit,
        scope_notes=scope_notes,
    )
    return enforce_caller_scope(parsed, defaults)
