"""Bounded LLM Task #2: Grounded cluster labeling with strict Gate G4 span verification."""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import httpx

from revamp.config import Settings, get_settings
from revamp.llm.query_parser import _call_llm_json, _extract_json_object, resolve_llm_model
from revamp.llm.span_verifier import (
    SpanAuditDetail,
    audit_cluster_quotes,
    extract_numeric_or_code_tokens,
    verify_cluster_quotes,
    verify_quote_span,
)
from revamp.models import ClusterLabelAudit, EvidenceQuote, MaudeEventRecord

logger = logging.getLogger(__name__)

# (label, summary, verified quotes, labeled_by)
ClusterLabel = tuple[str, str, list[EvidenceQuote], Literal["llm", "deterministic"]]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_GENERIC_PROBLEMS = frozenset(
    {
        "adverse event without identified device or use problem",
        "no known device problem",
        "appropriate term/code not available",
        "insufficient information",
        "device operates differently than expected",
    }
)

_FDA_BOILERPLATE_WORDS = frozenset(
    {
        "device",
        "devices",
        "reported",
        "report",
        "reports",
        "reporter",
        "customer",
        "customers",
        "patient",
        "patients",
        "event",
        "events",
        "problem",
        "problems",
        "occurred",
        "occur",
        "occurs",
        "stated",
        "states",
        "state",
        "additional",
        "information",
        "incident",
        "alleged",
        "indicated",
        "noted",
        "received",
        "unspecified",
    }
)

_MAX_QUOTE_CHARS = 220
_MAX_G4_RETRIES = 1


def _pick_best_verbatim_excerpt(
    text: str,
    target_terms: Sequence[str],
    max_chars: int = _MAX_QUOTE_CHARS,
) -> str:
    """Select the most informative exact verbatim substring from `text`."""
    if not text or not text.strip():
        return ""

    # Split into raw sentence slices preserving exact original characters (never re-join).
    candidates: list[str] = []
    pos = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        seg = text[pos : match.start()].strip()
        if seg:
            candidates.append(seg)
        pos = match.end()
    tail = text[pos:].strip()
    if tail:
        candidates.append(tail)

    if not candidates:
        candidates = [text.strip()]

    lower_targets = [t.lower() for t in target_terms if t.strip()]

    def _score(sentence: str) -> tuple[int, int]:
        low = sentence.lower()
        hits = sum(1 for t in lower_targets if t in low)
        # Prefer moderate-length sentences that contain failure terms/codes
        length_bonus = 1 if 25 <= len(sentence) <= max_chars else 0
        return (hits, length_bonus)

    best = max(candidates, key=_score)
    if len(best) <= max_chars:
        ok, _, _ = verify_quote_span(best, text)
        if ok:
            return best

    # Truncate cleanly at a word boundary without modifying characters inside `text`
    start_idx = text.find(best)
    if start_idx == -1:
        start_idx = 0
    window = text[start_idx : start_idx + max_chars]
    if start_idx + max_chars < len(text):
        last_space = window.rfind(" ")
        if last_space >= 40:
            window = window[:last_space]
    snippet = window.strip()
    ok, _, _ = verify_quote_span(snippet, text)
    return snippet if ok else text[: min(len(text), max_chars)].strip()


def select_deterministic_quotes(
    events: Sequence[MaudeEventRecord],
    top_codes: Sequence[str],
    top_terms: Sequence[str],
    max_quotes: int = 3,
) -> list[EvidenceQuote]:
    """Select up to `max_quotes` verbatim evidence quotes strictly verified against source text."""
    targets = [*top_codes, *top_terms]
    quotes: list[EvidenceQuote] = []
    seen_texts: set[str] = set()

    # Prefer events whose earliest_description contains target codes/terms
    def _event_rank(ev: MaudeEventRecord) -> tuple[int, str, str]:
        desc_low = ev.earliest_description.lower()
        code_hits = sum(1 for c in top_codes if c.lower() in desc_low)
        term_hits = sum(1 for t in top_terms if t.lower() in desc_low)
        return (code_hits * 2 + term_hits, ev.date_received.isoformat(), ev.mdr_report_key)

    ordered = sorted(
        [ev for ev in events if ev.earliest_description.strip()],
        key=_event_rank,
        reverse=True,
    )

    for ev in ordered:
        if len(quotes) >= max_quotes:
            break
        excerpt = _pick_best_verbatim_excerpt(ev.earliest_description, targets)
        if not excerpt or excerpt in seen_texts:
            continue
        ok, start, end = verify_quote_span(excerpt, ev.earliest_description)
        if not ok:
            continue
        seen_texts.add(excerpt)
        quotes.append(
            EvidenceQuote(
                mdr_report_key=ev.mdr_report_key,
                report_number=ev.report_number,
                date_received=ev.date_received,
                quote=excerpt,
                char_start=start,
                char_end=end,
                verified=True,
            )
        )

    return quotes


def _format_term_title(term: str) -> str:
    if any(ch.isdigit() for ch in term) or (term.isupper() and len(term) <= 6):
        return term.upper()
    if term.lower() in {"iui", "ift", "led", "dlm", "dimm", "lvp", "pcb", "pcu", "pca", "lcd"}:
        return term.upper()
    return term.title()


def _prune_boilerplate_phrase(phrase: str) -> str:
    """Remove FDA narrative boilerplate words from a label keyword or problem phrase."""
    tokens = re.split(r"\s+", phrase.strip())
    kept: list[str] = []
    for tok in tokens:
        bare = tok.strip(".,;:!?()[]{}\"'/-")
        if not bare:
            continue
        if bare.lower() in _FDA_BOILERPLATE_WORDS:
            continue
        if len(bare) == 1 and not bare.isdigit():
            continue
        kept.append(tok.strip(".,;:!?\"'"))
    # Strip dangling conjunctions/prepositions left at edges after pruning
    while kept and kept[0].lower() in {"or", "and", "of", "in", "on", "to", "with", "without"}:
        kept.pop(0)
    while kept and kept[-1].lower() in {"or", "and", "of", "in", "on", "to", "with", "without"}:
        kept.pop()
    return " ".join(kept).strip()


def _prune_boilerplate_terms(terms: Sequence[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for term in terms:
        pruned = _prune_boilerplate_phrase(term)
        if not pruned:
            continue
        low = pruned.lower()
        if low not in seen:
            seen.add(low)
            cleaned.append(pruned)
    return cleaned


def _format_retry_feedback(audit_details: Sequence[SpanAuditDetail], extra_error: str = "") -> str:
    """Build a concise structured Gate G4 failure diagnostic to send on the single retry."""
    lines = ["Previous response failed Gate G4 exact-substring span verification:"]
    if extra_error:
        lines.append(f"- {extra_error}")
    for d in audit_details:
        if d.verified:
            continue
        mutated_note = (
            f", mutated_tokens={d.mutated_tokens}" if d.mutated_tokens else ""
        )
        lines.append(
            f"- mdr_report_key={d.mdr_report_key!r}, reason={d.reason}{mutated_note}, "
            f"quote={d.quote!r}: {d.detail}"
        )
    lines.append(
        "Regenerate the JSON response fixing every failed quote by copying an exact verbatim "
        "character-for-character substring from the matching earliest_description without altering "
        "any digits, error codes, casing, or whitespace."
    )
    return "\n".join(lines)


class ClusterLabeler:
    """Labels hardware failure clusters using optional LLM + strict G4 span verification."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm_fn: Callable[[str, str], str | dict[str, Any] | None] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._llm_fn = llm_fn

    def _label_deterministic(
        self,
        events: Sequence[MaudeEventRecord],
        top_codes: Sequence[str],
        top_terms: Sequence[str],
    ) -> ClusterLabel:
        problem_counts: Counter[str] = Counter()
        for ev in events:
            for prob in ev.product_problems:
                clean = prob.strip()
                if clean and clean.lower() not in _GENERIC_PROBLEMS:
                    problem_counts[clean] += 1

        raw_top_problem = problem_counts.most_common(1)[0][0] if problem_counts else ""
        clean_problem = _prune_boilerplate_phrase(raw_top_problem) if raw_top_problem else ""
        clean_terms = _prune_boilerplate_terms(top_terms)[:3]
        clean_codes = [c.strip().upper() for c in top_codes if c.strip()][:2]

        # Build crisp engineering-theme label free of FDA narrative boilerplate
        label_parts: list[str] = []
        if clean_problem:
            extra_terms = [
                t for t in clean_terms if t.lower() not in clean_problem.lower()
            ][:2]
            if extra_terms:
                terms_str = " / ".join(_format_term_title(t) for t in extra_terms)
                label_parts.append(f"{clean_problem} — {terms_str}")
            else:
                label_parts.append(clean_problem)
        elif clean_terms:
            label_parts.append(" / ".join(_format_term_title(t) for t in clean_terms[:3]))
        else:
            label_parts.append("Hardware Failure Mode")

        if clean_codes:
            code_str = ", ".join(clean_codes)
            if code_str.lower() not in label_parts[0].lower():
                label_parts.append(f"({code_str})")

        label = " ".join(label_parts)

        # Build grounded factual summary
        n = len(events)
        dates = sorted(ev.date_received for ev in events)
        span_text = (
            f" ({dates[0].strftime('%Y-%m')} to {dates[-1].strftime('%Y-%m')})"
            if dates and dates[0] != dates[-1]
            else (f" ({dates[0].strftime('%Y-%m')})" if dates else "")
        )
        detail_bits: list[str] = []
        if clean_problem:
            detail_bits.append(f"primary failure theme '{clean_problem}'")
        if clean_terms:
            detail_bits.append("key terms: " + ", ".join(clean_terms))
        if clean_codes:
            detail_bits.append("codes: " + ", ".join(clean_codes))

        detail_str = "; ".join(detail_bits) if detail_bits else "recurring hardware failure reports"
        summary = (
            f"Cluster of {n} adverse event report{'s' if n != 1 else ''}{span_text} "
            f"characterized by {detail_str}."
        )

        events_by_key: Mapping[str, MaudeEventRecord] = {ev.mdr_report_key: ev for ev in events}
        raw_quotes = select_deterministic_quotes(events, top_codes, clean_terms or top_terms, 3)
        _, verified_quotes = verify_cluster_quotes(raw_quotes, events_by_key)
        strict_quotes = [q for q in verified_quotes if q.verified]
        return (label, summary, strict_quotes, "deterministic")

    def _invoke_llm(
        self,
        events: Sequence[MaudeEventRecord],
        top_codes: Sequence[str],
        top_terms: Sequence[str],
        *,
        retry_feedback: str | None = None,
    ) -> dict[str, Any] | None:
        sample = list(events)[:8]
        excerpts = [
            {
                "mdr_report_key": ev.mdr_report_key,
                "date_received": ev.date_received.isoformat(),
                "product_problems": ev.product_problems[:3],
                "earliest_description": ev.earliest_description[:600],
            }
            for ev in sample
        ]
        system_prompt = (
            "You summarize clusters of FDA MAUDE medical device failure reports. "
            "Return strict JSON: "
            '{"label": "3-8 word title", "summary": "1-2 factual sentences", '
            '"quotes": [{"mdr_report_key": "...", "quote": "EXACT VERBATIM SUBSTRING"}]}. '
            "CRITICAL: Every quote MUST be an exact verbatim character-for-character substring "
            "of the corresponding earliest_description with at least 8 non-whitespace characters. "
            "Return up to 3 quotes. Use only numbers and codes found in the descriptions "
            "in both label and summary."
        )
        user_prompt = (
            f"Cluster size: {len(events)}\n"
            f"Top codes: {list(top_codes)}\n"
            f"Top terms: {list(top_terms)}\n"
            f"Reports: {excerpts}"
        )
        if retry_feedback:
            user_prompt = f"{user_prompt}\n\n{retry_feedback}"

        if self._llm_fn is not None:
            raw = self._llm_fn(system_prompt, user_prompt)
            if isinstance(raw, str):
                return _extract_json_object(raw)
            return raw if isinstance(raw, dict) else None
        return _call_llm_json(self.settings, system_prompt, user_prompt)

    def _validate_llm_payload(
        self,
        payload: dict[str, Any],
        events: Sequence[MaudeEventRecord],
        events_by_key: Mapping[str, MaudeEventRecord],
        has_descriptions: bool,
    ) -> tuple[
        str | None,
        str | None,
        list[EvidenceQuote],
        list[SpanAuditDetail],
        str,
    ]:
        """Parse and Gate-G4-audit an LLM cluster labeling payload."""
        label = payload.get("label")
        summary = payload.get("summary")
        if not isinstance(label, str) or not isinstance(summary, str):
            return (None, None, [], [], "Label and summary must be strings.")
        label, summary = label.strip(), summary.strip()
        raw_quotes_list = payload.get("quotes", [])

        if not label or not summary or not isinstance(raw_quotes_list, list):
            return (
                None,
                None,
                [],
                [],
                "Incomplete JSON payload (missing label, summary, or quotes).",
            )

        if has_descriptions and not raw_quotes_list:
            return (
                None,
                None,
                [],
                [],
                "Returned zero quotes for a cluster with source descriptions.",
            )

        fallback_date = events[0].date_received
        candidate_quotes: list[EvidenceQuote] = []
        for item in raw_quotes_list[:3]:
            if not isinstance(item, dict):
                return (None, None, [], [], "Quote entry must be a JSON object.")
            key = str(item.get("mdr_report_key", "")).strip()
            quote_str = item.get("quote")
            if not isinstance(quote_str, str) or len("".join(quote_str.split())) < 8:
                return (None, None, [], [], "Quotes need at least 8 non-whitespace characters.")
            ev = events_by_key.get(key)
            candidate_quotes.append(
                EvidenceQuote(
                    mdr_report_key=key,
                    report_number=ev.report_number if ev is not None else "",
                    date_received=ev.date_received if ev is not None else fallback_date,
                    quote=quote_str,
                    char_start=0,
                    char_end=0,
                    verified=False,
                )
            )

        all_valid, verified_quotes, audit_details = audit_cluster_quotes(
            candidate_quotes, events_by_key
        )
        if not all_valid:
            return (None, None, verified_quotes, audit_details, "")

        claimed = extract_numeric_or_code_tokens(f"{label} {summary}")
        if claimed:
            supported = {
                token.lower()
                for event in events
                for token in extract_numeric_or_code_tokens(event.earliest_description)
            }
            if any(token.lower() not in supported for token in claimed):
                return (None, None, [], [], "Use only numbers and codes in source narratives.")

        return (label, summary, verified_quotes, audit_details, "")

    @property
    def llm_model(self) -> str | None:
        """Name of the LLM this labeler will call, or None when it can only label by rule."""
        if self._llm_fn is not None:
            return "injected_llm_fn"  # `settings.llm_model` need not be what it calls
        return resolve_llm_model(self.settings)

    def label_cluster(
        self,
        events: Sequence[MaudeEventRecord],
        top_codes: Sequence[str],
        top_terms: Sequence[str],
    ) -> ClusterLabel:
        """Generate a cluster label, summary, and strictly G4-verified evidence quotes.

        If the initial LLM response fails Gate G4 span verification, runs at most 1 structured
        retry passing back the exact `SpanAuditDetail` failure reasons before deterministically
        falling back (`labeled_by="deterministic"`).
        """
        return self.label_cluster_with_audit(events, top_codes, top_terms)[0]

    def label_cluster_with_audit(
        self,
        events: Sequence[MaudeEventRecord],
        top_codes: Sequence[str],
        top_terms: Sequence[str],
    ) -> tuple[ClusterLabel, ClusterLabelAudit]:
        """Label like `label_cluster`, and report what the LLM did on the way to that label."""
        audit = ClusterLabelAudit()
        if not events:
            return (("Empty Cluster", "No events in cluster.", [], "deterministic"), audit)

        audit.llm_model = self.llm_model
        llm_label = (
            self._label_with_llm(events, top_codes, top_terms, audit) if audit.llm_model else None
        )
        return (llm_label or self._label_deterministic(events, top_codes, top_terms), audit)

    def _label_with_llm(
        self,
        events: Sequence[MaudeEventRecord],
        top_codes: Sequence[str],
        top_terms: Sequence[str],
        audit: ClusterLabelAudit,
    ) -> ClusterLabel | None:
        """Return a G4-verified LLM label, or None to fall back. Records every call in `audit`."""
        events_by_key = {ev.mdr_report_key: ev for ev in events}
        has_descriptions = any(ev.earliest_description.strip() for ev in events)
        retry_feedback: str | None = None

        try:
            for attempt in range(_MAX_G4_RETRIES + 1):
                audit.llm_calls += 1
                payload = self._invoke_llm(
                    events,
                    top_codes,
                    top_terms,
                    retry_feedback=retry_feedback,
                )
                if not isinstance(payload, dict):
                    return None

                label, summary, verified_quotes, audit_details, extra_err = (
                    self._validate_llm_payload(payload, events, events_by_key, has_descriptions)
                )
                if label is not None and summary is not None:
                    audit.first_attempt_accepted = attempt == 0
                    return (label, summary, verified_quotes, "llm")

                failed_reasons = [d.reason for d in audit_details if not d.verified]
                audit.quotes_rejected += len(failed_reasons)
                if attempt < _MAX_G4_RETRIES and (audit_details or extra_err):
                    logger.warning(
                        "LLM cluster quotes failed Gate G4 on attempt %d (reasons=%s); "
                        "issuing 1 structured retry.",
                        attempt + 1,
                        failed_reasons or extra_err,
                    )
                    retry_feedback = _format_retry_feedback(audit_details, extra_error=extra_err)
                    continue

                logger.warning(
                    "LLM cluster quotes failed Gate G4 after %d attempt(s) (reasons=%s); "
                    "falling back deterministically.",
                    attempt + 1,
                    failed_reasons or extra_err,
                )
                return None
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            logger.warning("LLM cluster labeling failed (%s); falling back deterministically.", exc)

        return None
