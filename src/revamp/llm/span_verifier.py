"""Exact-substring evidence quote span verification & structured auditing (Gate G4)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, Field

from revamp.models import EvidenceQuote, MaudeEventRecord

SpanFailureReason = Literal[
    "empty_quote",
    "unknown_mdr_key",
    "number_or_code_mutated",
    "case_only_mismatch",
    "whitespace_mismatch",
    "not_found",
]

_CODE_OR_NUM_TOKEN_RE = re.compile(r"\b\w+(?:[-./]\w+|,\d{3})*\b")
_WHITESPACE_RE = re.compile(r"\s+")


class SpanAuditDetail(BaseModel):
    """Structured Gate G4 audit result for a single evidence quote."""

    mdr_report_key: str
    quote: str
    verified: bool
    char_start: int = Field(default=0, ge=0)
    char_end: int = Field(default=0, ge=0)
    reason: SpanFailureReason | None = None
    mutated_tokens: list[str] = Field(default_factory=list)
    detail: str = ""


def extract_numeric_or_code_tokens(text: str) -> list[str]:
    """Extract tokens containing at least one digit (error codes, models, SKUs, numbers)."""
    tokens: list[str] = []
    seen: set[str] = set()
    for match in _CODE_OR_NUM_TOKEN_RE.finditer(text):
        tok = match.group(0)
        if not any(ch.isdigit() for ch in tok):
            continue
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            tokens.append(tok)
    return tokens


def _classify_span_failure(
    quote: str,
    source_text: str,
) -> tuple[SpanFailureReason, list[str], str]:
    """Classify why a non-matching quote failed exact Gate G4 substring verification."""
    if not quote or not quote.strip():
        return ("empty_quote", [], "Quote is empty or whitespace-only.")

    if not source_text:
        return ("not_found", [], "Source description is empty.")

    if quote.lower() in source_text.lower():
        return (
            "case_only_mismatch",
            [],
            "Quote matches source text only when case-folded; exact casing is required.",
        )

    norm_quote = _WHITESPACE_RE.sub(" ", quote.strip())
    norm_source = _WHITESPACE_RE.sub(" ", source_text)
    if norm_quote and (
        norm_quote in norm_source or norm_quote.lower() in norm_source.lower()
    ):
        return (
            "whitespace_mismatch",
            [],
            "Quote alters whitespace (extra/missing spaces or line breaks) relative to source.",
        )

    quote_codes = extract_numeric_or_code_tokens(quote)
    if quote_codes:
        source_codes_lower = {tok.lower() for tok in extract_numeric_or_code_tokens(source_text)}
        mutated = [tok for tok in quote_codes if tok.lower() not in source_codes_lower]
        if mutated:
            return (
                "number_or_code_mutated",
                mutated,
                f"Quote contains numeric/code token(s) not present verbatim in source: "
                f"{', '.join(mutated)}.",
            )

    return (
        "not_found",
        [],
        "Quote is not an exact verbatim substring of the source description.",
    )


def verify_quote_span(quote: str, source_text: str) -> tuple[bool, int, int]:
    """Verify that `quote` is an exact verbatim substring of `source_text`.

    Returns `(True, char_start, char_end)` strictly when `source_text[start:end] == quote`
    for a non-empty, non-whitespace quote. Any alteration, paraphrase, whitespace normalization,
    or missing substring returns `(False, 0, 0)`.
    """
    if not quote or not quote.strip() or not source_text:
        return (False, 0, 0)

    idx = source_text.find(quote)
    if idx == -1:
        return (False, 0, 0)

    end = idx + len(quote)
    if source_text[idx:end] != quote:
        return (False, 0, 0)

    return (True, idx, end)


def audit_quote_span(
    quote: str,
    source_text: str,
    *,
    mdr_report_key: str = "",
) -> SpanAuditDetail:
    """Verify a single quote against `source_text` and return a structured `SpanAuditDetail`."""
    if not quote or not quote.strip():
        return SpanAuditDetail(
            mdr_report_key=mdr_report_key,
            quote=quote,
            verified=False,
            char_start=0,
            char_end=0,
            reason="empty_quote",
            detail="Quote is empty or whitespace-only.",
        )

    ok, start, end = verify_quote_span(quote, source_text)
    if ok:
        return SpanAuditDetail(
            mdr_report_key=mdr_report_key,
            quote=quote,
            verified=True,
            char_start=start,
            char_end=end,
            reason=None,
            detail="",
        )

    reason, mutated, detail = _classify_span_failure(quote, source_text)
    return SpanAuditDetail(
        mdr_report_key=mdr_report_key,
        quote=quote,
        verified=False,
        char_start=0,
        char_end=0,
        reason=reason,
        mutated_tokens=mutated,
        detail=detail,
    )


def audit_cluster_quotes(
    quotes: Sequence[EvidenceQuote],
    events_by_key: Mapping[str, MaudeEventRecord],
) -> tuple[bool, list[EvidenceQuote], list[SpanAuditDetail]]:
    """Verify and audit every `EvidenceQuote` against `MaudeEventRecord.earliest_description`.

    Returns `(all_valid, checked_quotes, audit_details)`. Gate G4 pass condition remains
    100% strict exact-substring matching (`source[start:end] == quote`).
    """
    all_valid = True
    checked: list[EvidenceQuote] = []
    details: list[SpanAuditDetail] = []

    for q in quotes:
        ev = events_by_key.get(q.mdr_report_key)
        if ev is None:
            all_valid = False
            checked.append(
                q.model_copy(update={"char_start": 0, "char_end": 0, "verified": False})
            )
            details.append(
                SpanAuditDetail(
                    mdr_report_key=q.mdr_report_key,
                    quote=q.quote,
                    verified=False,
                    char_start=0,
                    char_end=0,
                    reason="unknown_mdr_key",
                    detail=f"mdr_report_key {q.mdr_report_key!r} is not in the cluster events.",
                )
            )
            continue

        if not q.quote or not q.quote.strip():
            all_valid = False
            checked.append(
                q.model_copy(update={"char_start": 0, "char_end": 0, "verified": False})
            )
            details.append(
                SpanAuditDetail(
                    mdr_report_key=q.mdr_report_key,
                    quote=q.quote,
                    verified=False,
                    char_start=0,
                    char_end=0,
                    reason="empty_quote",
                    detail="Quote is empty or whitespace-only.",
                )
            )
            continue

        source = ev.earliest_description
        # Preserve caller offsets if they already match verbatim; otherwise locate exact span.
        if (
            0 <= q.char_start < q.char_end <= len(source)
            and source[q.char_start : q.char_end] == q.quote
        ):
            checked.append(q.model_copy(update={"verified": True}))
            details.append(
                SpanAuditDetail(
                    mdr_report_key=q.mdr_report_key,
                    quote=q.quote,
                    verified=True,
                    char_start=q.char_start,
                    char_end=q.char_end,
                    reason=None,
                    detail="",
                )
            )
            continue

        audit = audit_quote_span(q.quote, source, mdr_report_key=q.mdr_report_key)
        details.append(audit)
        if audit.verified:
            checked.append(
                q.model_copy(
                    update={
                        "char_start": audit.char_start,
                        "char_end": audit.char_end,
                        "verified": True,
                    }
                )
            )
        else:
            all_valid = False
            checked.append(
                q.model_copy(update={"char_start": 0, "char_end": 0, "verified": False})
            )

    return (all_valid, checked, details)


def verify_cluster_quotes(
    quotes: Sequence[EvidenceQuote],
    events_by_key: Mapping[str, MaudeEventRecord],
) -> tuple[bool, list[EvidenceQuote]]:
    """Verify every `EvidenceQuote` against its source `MaudeEventRecord.earliest_description`.

    Returns `(all_valid, checked_quotes)`. Each returned `EvidenceQuote` has its `verified` flag
    and exact `(char_start, char_end)` offsets synchronized with the source description; any quote
    failing exact substring verification has `verified=False` and causes `all_valid` to be `False`.
    """
    all_valid, checked, _ = audit_cluster_quotes(quotes, events_by_key)
    return (all_valid, checked)
