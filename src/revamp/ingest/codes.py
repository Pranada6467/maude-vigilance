"""Find device codes in text. Ingestion, queries and exact matching all use these rules."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import NamedTuple

_Z_NUMBER = re.compile(r"\bZ[-\s]?(\d{1,5})[-\s]?((?:19|20)\d{2})\b", re.IGNORECASE)
_CLEARANCE = re.compile(r"\b[KP]\d{6}\b", re.IGNORECASE)
# 240.4150 and 301.100.000, but not a measurement such as 12.5.
_DOTTED = re.compile(
    r"(?<![\d.])(?:\d{2,5}\.\d{3,5}(?:\.\d{1,4})?|\d{1,4}(?:\.\d{1,4}){2})(?!\.?\d)"
)
# PRT-00490-001, 15031-000-0028, Z-800WF, HAMILTON-C6.
_HYPHENATED = re.compile(r"(?<![\w-])[A-Za-z0-9]{1,8}(?:-[A-Za-z0-9]{1,8}){1,4}(?![\w-])")
# Z800WF, V60, E402, 799EMVP0101: letters mixed with at least two digits, so not SpO2.
_COMPACT = re.compile(r"\b(?=\d*[A-Za-z])(?=[A-Za-z]*\d[A-Za-z]*\d)[A-Za-z0-9]{3,16}\b")
# Digits alone are a code only when the words before them say so.
_LABELLED = re.compile(
    r"\b(?:error|alarm|fault|(?<!zip )(?<!postal )code|model|part|catalog|ref)"
    r"(?:\s+(?:code|number|no\.?))?\s*[:#-]?\s*(\d{3,12})\b(?![-/]|\.\d)",
    re.IGNORECASE,
)
# After the word "code", take any mix of digits with letters or hyphens at its word: 316-BLOWER.
_NAMED = re.compile(
    r"(?<!zip )(?<!postal )\bcode\s*[:#]?\s+(?=[A-Za-z-]*\d)(?=[\d-]*(?:[A-Za-z]|\d-))"
    r"([A-Za-z0-9]{1,16}(?:-[A-Za-z0-9]{1,8}){0,4})(?![\w-])",
    re.IGNORECASE,
)
# A query that is only a number, a bare model such as 8100, or a run too long to be a quantity.
_NUMBER = re.compile(r"^\s*\d{3,14}\s*$|(?<![-\d./])\b(?:\d{4}|\d{6,14})\b(?![-/]?\d|\.\d)")
_COUNTED_THING = re.compile(
    r"\b(?:port|page|section|figure|fig|table|step|item|line|year|lot)\s+$", re.IGNORECASE
)
# Case matters: "led" is usually the verb.
_SUBSYSTEM = re.compile(
    r"\b(?:IFT|IUI|DLM|DIMM|LVP|LED|PCU|PCB|PCA|PSU|EEPROM|FPGA|ASIC|BBU)\b"
)
# A whole query that is one token in capitals with a digit, such as HAMILTONC6.
_ALONE = re.compile(r"\s*([A-Z][A-Z-]*\d[A-Z0-9-]*)\s*")

_UNIT = (
    r"(?:mls?|cc|l|mcg|mg|kg|gm?|lbs?|mm|cm|m|in|hrs?|h|mins?|secs?|s|ms|hz|khz|mhz|kvp?|mv|ma|mah|v|vac|"
    r"vdc|w|lpm|bpm|psi|kpa|mbar|cmh2o|hpa|yo|yrs?|x|f|c|am|pm|units?)"
)
_DATE_OR_ZIP = re.compile(
    r"(?:19|20)\d\d(?:-\d\d?-\d\d?|\d{4})?|\d\d?-\d\d?-\d\d|\d\d?[-.]\d\d?[-.](?:19|20)\d\d|"
    r"\d\d?-?[a-z]{3}-?(?:19|20)\d\d|\d{5}-\d{4}",
    re.IGNORECASE,
)
_ORDINARY = re.compile(
    rf"\d{{1,3}}-\d{{1,3}}|"  # ranges
    rf"(?:\d{{1,4}}-)?\d{{1,5}}-?{_UNIT}|"  # quantities
    rf"\d{{1,3}}(?:-?[a-z]+)+|"  # 70-year-old, 3-way
    rf"[a-z]{{4,}}-\d|"  # software-5
    rf"covid-?19",
    re.IGNORECASE,
)
_UNIT_AFTER = re.compile(rf"\s*{_UNIT}\b", re.IGNORECASE)


class CodeSpan(NamedTuple):
    """A code, its normalized form, and where it was found in the source text."""

    token: str
    normalized: str
    kind: str
    start: int
    end: int


def extract_codes(text: str) -> list[CodeSpan]:
    """Find every code in `text`. A hyphenated code also yields its form without hyphens."""
    spans: list[CodeSpan] = []

    def add(
        match: re.Match[str], kind: str, normalized: str = "", group: int = 0, named: bool = False
    ) -> None:
        token = match[group]
        start, end = match.span(group)
        if any(s.start <= start and end <= s.end for s in spans):
            return
        if not normalized and _DATE_OR_ZIP.fullmatch(token):
            return
        if not named and _ORDINARY.fullmatch(token):
            return
        spans.append(CodeSpan(token, normalized or token.upper(), kind, start, end))
        compact = token.replace("-", "").upper()
        if kind == "sku" and compact != token.upper():
            spans.append(CodeSpan(token, compact, "sku_compact", start, end))

    for match in _Z_NUMBER.finditer(text):
        add(match, "z_number", f"Z-{match[1].zfill(4)}-{match[2]}")
    for match in _CLEARANCE.finditer(text):
        add(match, "k_number")
    for match in _DOTTED.finditer(text):
        add(match, "error_code")
    for match in _NAMED.finditer(text):
        add(match, "sku", group=1, named=True)
    for match in _HYPHENATED.finditer(text):
        if any(char.isdigit() for char in match[0]):
            add(match, "sku")
    for match in _LABELLED.finditer(text):
        add(match, "labelled", group=1)
    for match in _COMPACT.finditer(text):
        add(match, "model_code")
    for match in _NUMBER.finditer(text):
        counted = _COUNTED_THING.search(text, 0, match.start())
        if not counted and not _UNIT_AFTER.match(text, match.end()):
            add(match, "number")
    for match in _SUBSYSTEM.finditer(text):
        add(match, "subsystem")
    return sorted(spans, key=lambda s: (s.start, s.end, s.kind))


def index_codes(*texts: str) -> list[str]:
    """Return the codes to store with a report. Recall numbers are left out because they leak."""
    return _unique(texts, skip=("z_number", "number"))


def query_codes(*texts: str) -> list[str]:
    """Return the codes a searcher typed.

    Subsystem names such as PCU are ordinary words in a sentence, and codes when typed alone.
    """
    found = _unique(texts, skip=("z_number", "subsystem"))
    for text in texts:
        if _SUBSYSTEM.fullmatch(text.strip()):
            found.append(text.strip())
        elif (alone := _ALONE.fullmatch(text)) and not (
            extract_codes(text) or _ORDINARY.fullmatch(alone[1])
        ):
            found.append(alone[1])
    return list(dict.fromkeys(found))


def _unique(texts: Iterable[str], skip: tuple[str, ...]) -> list[str]:
    found = (span for text in texts for span in extract_codes(text) if span.kind not in skip)
    return list(dict.fromkeys(span.normalized for span in found))


def code_pattern(code: str) -> str:
    """Return a pattern for `code` standing on its own, so 240.415 does not match 240.4150.

    Python and Postgres both read it, and both must ignore case.
    """
    return rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])"


def count_codes(fields: Iterable[str], codes: Iterable[str]) -> int:
    """Count how many of `codes` stand on their own in at least one of `fields`."""
    texts = [text.lower() for text in fields]
    found = 0
    for code in codes:
        low = code.lower()
        # The substring test is only there for speed.
        holders = [text for text in texts if low in text]
        found += any(re.search(code_pattern(low), text) for text in holders)
    return found
