"""Leakage prevention, earliest clean narrative selection, and dedup hashing.

Enforces Revamp's G0 (zero-leakage) and embedding-deduplication invariants:
1. ``select_earliest_clean_description`` picks ONLY ``min(mdr_text_key)`` where
   ``text_type_code == "Description of Event or Problem"`` (and optionally
   ``mdr_text_key <= watermark_key``), NEVER naive lowest ``mdr_text_key``.
2. ``detect_leakage_tokens`` deterministically flags Z-numbers, FDA RES IDs,
   21 CFR 806 C&R codes, and explicit recall / field-action terminology.
3. ``normalize_text_for_hash`` / ``compute_text_sha256`` normalize whitespace, case, and
   FDA redaction noise (``(b)(4)``/``(b)(6)``) solely for hashing while keeping the
   stored verbatim text untouched.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Sequence

from revamp.models import MaudeTextRecord

DESCRIPTION_TEXT_TYPE = "Description of Event or Problem"
_DESCRIPTION_TEXT_TYPE_NORM = DESCRIPTION_TEXT_TYPE.lower()

# Leakage detection patterns
LEAKAGE_PATTERNS = {
    "z_number": re.compile(r"\bZ-\d{1,5}-\d{4}\b", re.IGNORECASE),
    "fda_res_id": re.compile(
        r"(?:\bFDA\s+)?(?:\bZ[-/\s]*)?\bRES(?:\s*EVENT)?(?:\s*(?:ID|NO\.?|NUMBER))?\s*[:#-]?\s*\d{4,7}\b",
        re.IGNORECASE,
    ),
    "cfr806_fei_date": re.compile(
        r"\b\d{7,10}-(?:\d{1,2}[/-]\d{1,2}[/-]\d{4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})(?:-[A-Za-z0-9-]+)?\b",
        re.IGNORECASE,
    ),
    "medical_device_recall": re.compile(r"\bmedical\s+device\s+recall\b", re.IGNORECASE),
    "fsca_phrase": re.compile(r"\bfield\s+safety\s+corrective\s+action\b", re.IGNORECASE),
    "field_safety_notice": re.compile(r"\bfield\s+safety\s+notice\b", re.IGNORECASE),
    "correction_removal": re.compile(r"\bcorrection\s+and\s+removal\b", re.IGNORECASE),
    "removal_correction": re.compile(r"\bremoval\s*/\s*correction\b", re.IGNORECASE),
    "removal_or_correction": re.compile(r"\bremoval\s+or\s+correction\b", re.IGNORECASE),
    "field_action": re.compile(r"\bfield\s+action\b", re.IGNORECASE),
    "fsca": re.compile(r"\bFSCA\b", re.IGNORECASE),
    "recall": re.compile(r"\brecall(?:ed|ing|s)?\b", re.IGNORECASE),
    "fsn": re.compile(r"\bFSN\b", re.IGNORECASE),
    "cfr806_cite": re.compile(r"\b21\s*cfr\s*(?:part\s*)?806\b", re.IGNORECASE),
}

# FDA FOIA redaction markers stripped ONLY during dedup hash computation
_REDACTION_NOISE_RE = re.compile(r"\(\s*b\s*\)\s*\(\s*[46]\s*\)", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def select_earliest_clean_description(
    texts: Sequence[MaudeTextRecord],
    watermark_key: int | None = None,
) -> MaudeTextRecord | None:
    """Select the earliest `Description of Event or Problem` narrative respecting watermark.

    Never selects `Additional Manufacturer Narrative` or other text types even when they
    have a lower `mdr_text_key`.
    """
    candidates: list[MaudeTextRecord] = []
    for rec in texts:
        if rec.text_type_code.strip().lower() != _DESCRIPTION_TEXT_TYPE_NORM:
            continue
        if not rec.text_content.strip():
            continue
        if watermark_key is not None and rec.mdr_text_key > watermark_key:
            continue
        candidates.append(rec)

    if not candidates:
        return None
    return min(candidates, key=lambda r: r.mdr_text_key)


def detect_leakage_tokens(text: str) -> list[str]:
    """Deterministically detect post-recall / field-action leakage tokens in narrative text."""
    if not text:
        return []
    found: list[str] = []
    seen_lower: set[str] = set()
    for pattern in LEAKAGE_PATTERNS.values():
        for match in pattern.finditer(text):
            token = match.group(0).strip()
            key = token.lower()
            if token and key not in seen_lower:
                seen_lower.add(key)
                found.append(token)
    return found


def normalize_text_for_hash(text: str) -> str:
    """Normalize narrative text solely for deduplication hashing.

    Strips FDA FOIA redaction noise ``(b)(4)`` / ``(b)(6)``, folds compatibility Unicode,
    lowercases, and collapses whitespace so boilerplate-heavy narratives (e.g. CareFusion's
    ~42% shared prefixes) deduplicate cleanly without mutating stored verbatim text.
    """
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text)
    norm = _REDACTION_NOISE_RE.sub(" ", norm)
    norm = _WHITESPACE_RE.sub(" ", norm).strip().lower()
    return norm


def compute_text_sha256(text: str) -> str:
    """Compute SHA-256 hex digest over normalized text (empty string if empty)."""
    normalized = normalize_text_for_hash(text)
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
