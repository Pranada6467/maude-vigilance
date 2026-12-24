"""Exact-quote check (Gate G4): a quote must appear in its report character for character."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from revamp.models import EvidenceQuote, MaudeEventRecord


def verify_quote_span(quote: str, source_text: str) -> tuple[bool, int, int]:
    """Return `(True, start, end)` when `source_text[start:end] == quote`, else `(False, 0, 0)`.

    Any change of case, whitespace, digit or word fails, and so does a blank quote.
    """
    if not quote.strip():
        return (False, 0, 0)
    start = source_text.find(quote)
    return (True, start, start + len(quote)) if start >= 0 else (False, 0, 0)


def verify_cluster_quotes(
    quotes: Sequence[EvidenceQuote], events_by_key: Mapping[str, MaudeEventRecord]
) -> list[EvidenceQuote]:
    """Recheck every quote against the report it cites and set `verified` and its offsets.

    Offsets that already point at the quote are kept, since the same words can occur twice.
    """
    checked: list[EvidenceQuote] = []
    for quote in quotes:
        event = events_by_key.get(quote.mdr_report_key)
        source = event.earliest_description if event is not None else ""
        start, end = quote.char_start, quote.char_end
        verified = bool(quote.quote.strip()) and source[start:end] == quote.quote
        if not verified:
            verified, start, end = verify_quote_span(quote.quote, source)
        checked.append(
            quote.model_copy(update={"char_start": start, "char_end": end, "verified": verified})
        )
    return checked
