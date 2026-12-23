"""Numeric hardware identifiers shared by ingestion and search."""

import re
from collections.abc import Iterator

# Require three or more groups with at least nine digits to skip dates and ZIP+4.
NUMERIC_SKU = re.compile(r"(?<![-\w])(?=(?:\d-?){9})\d{2,8}(?:-\d{2,8}){2,4}(?![-\w])")
_ERROR = re.compile(
    r"(?:^\s*(?=\d{5}\s*$)|\b(?:error|alarm|fault)(?:\s+code)?\s*[:#-]?\s*)"
    r"(\d{5})\b(?![-/]|\.\d)",
    re.IGNORECASE,
)
_MODEL = re.compile(r"\bmodel\s*[:#]?\s*(\d{6,8})\b(?![-/]|\.\d)", re.IGNORECASE)


def numeric_codes(text: str) -> Iterator[tuple[str, re.Match[str]]]:
    """Accept bare five-digit lookups, but require hardware context in prose."""
    for kind, pattern in (("error_code", _ERROR), ("model_code", _MODEL)):
        for match in pattern.finditer(text):
            yield kind, match
