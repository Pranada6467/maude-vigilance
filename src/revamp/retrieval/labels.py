"""Rule-based cluster labels, summaries and evidence quotes."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from revamp.models import EvidenceQuote, MaudeEventRecord
from revamp.retrieval.quotes import verify_quote_span

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

GENERIC_PROBLEMS = frozenset(
    {
        "adverse event without identified device or use problem",
        "no known device problem",
        "appropriate term/code not available",
        "insufficient information",
    }
)
# Common enough to group reports by, but too vague to name a group after.
_VAGUE_PROBLEMS = GENERIC_PROBLEMS | {
    "device operates differently than expected",
    "use of device problem",
    "none",
}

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

# Groups are named only from this list of parts and failures. Picking a group's most distinctive
# words instead gave names like "Provided" and "Passed / Away".
_THEMES = {
    name: re.compile(rf"\b(?:{words})\b", re.IGNORECASE)
    for name, words in {
        "Air in line": r"air[- ]in[- ]?line|air bubbles?",
        "Alarm": r"alarm(?:s|ed|ing)?",
        "Battery": r"batter(?:y|ies)",
        "Blower": r"blowers?",
        "Boot failure": r"(?:re)?boot(?:s|ed|ing)?|boot[- ]?up|start(?:ed|ing)?[- ]up",
        "Broken part": r"broken?|crack(?:s|ed)?|bent|chipped",
        "Calibration": r"(?:re)?calibrat(?:e|ed|es|ing|ion)",
        "Cassette": r"cassettes?",
        "Charging": r"(?:re)?charg(?:e|es|ed|ing|er)(?! nurse)",
        "Circuit board": r"(?:circuit |main |logic |processor )boards?|pcb|motherboard",
        "Collision": r"collisions?|collided",
        "Compressor": r"compressors?",
        "Connector": r"connectors?",
        "Corrosion": r"corro(?:sion|ded)",
        "Display": r"displays?|(?:touch)?screens?|lcd",
        "Door or latch": r"doors?|latch(?:es)?",
        "Error message": r"error (?:codes?|messages?|logs?)",
        "Exhalation": r"exhal(?:ation|ed)|expiratory",
        "Fall": r"fell|fallen",
        "Flow rate": r"flow rates?|(?:low|high|no) flow",
        "Foam": r"foam",
        "Footswitch": r"foot[- ]?switch(?:es)?|foot pedals?",
        "Force sensor": r"force sensors?",
        "Free flow": r"free[- ]?flow",
        "Image loss": r"(?:no|lost|loss of|missing) (?:the )?(?:x-ray )?imag(?:es?|ing)",
        "IUI connector": r"iui",
        "Keypad": r"key ?pads?|buttons?|keys?",
        "Leak": r"leak(?:s|ed|ing|age)?",
        "Motor": r"motors?",
        "Occlusion": r"occlu(?:sion|sions|ded)",
        "Overheating": r"overheat(?:s|ed|ing)?|too hot|excessive heat|burn(?:t|ing) smell|melted",
        "Over-infusion": r"over[- ]?(?:infus|deliver)\w*",
        "Oxygen": r"oxygen(?! saturation)|o2|fio2",
        "Plunger": r"plungers?",
        "Power": r"power(?:ed)?(?: supply| loss| off)?|shut ?down|shut off",
        "Pressure": r"(?<!blood )pressures?|peep",
        "Smoke or fire": r"smok(?:e|ing)|fire|sparks?",
        "Software": r"software|firmware",
        "Syringe": r"syringes?",
        "Table movement": r"table(?:top)? (?:\w+ ){0,4}?(?:mov\w+|motions?|tilt\w*|drift\w*)|"
        r"(?:mov(?:e|ed|es|ing|ement)|motion|tilt(?:ed|ing)?) (?:of |the |patient ){0,3}table",
        "Tubing": r"tub(?:e|es|ing)",
        "Under-infusion": r"under[- ]?(?:infus|deliver)\w*",
        "Valve": r"valves?",
        "Volume": r"(?:tidal|low|high) volumes?",
        "Wireless": r"wireless|wi-?fi",
        "X-ray output": r"(?:no|unable to|loss of) (?:release )?(?:x-?rays?|radiation|fluoroscopy)",
    }.items()
}
# A name must fit at least three in ten of the group's reports.
THEME_MIN_SHARE = 0.3
MAX_THEMES = 3
NO_THEME = "No single failure named"
_CLEARANCE_NUMBER = re.compile(r"K\d{6}")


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
    # "Failure of Device to Self-Test" would otherwise read "Failure of to Self-Test".
    return " ".join(kept).replace(" of to ", " to ").strip()


def failure_themes(
    events: Sequence[MaudeEventRecord], others: Sequence[MaudeEventRecord] = ()
) -> list[str]:
    """Name the parts and failures that these reports mention, and more than other groups do.

    Only the narratives are read, so a view of a past date uses nothing written later.
    """

    def share(pattern: re.Pattern[str], group: Sequence[MaudeEventRecord]) -> float:
        found = sum(bool(pattern.search(event.earliest_description)) for event in group)
        return found / len(group) if group else 0.0

    scored = []
    for name, pattern in _THEMES.items():
        here = share(pattern, events)
        lead = here - 0.5 * share(pattern, others)
        if here >= THEME_MIN_SHARE and lead > 0:
            scored.append((-lead, name))
    return [name for _, name in sorted(scored)[:MAX_THEMES]]


def label_cluster(
    events: Sequence[MaudeEventRecord],
    top_codes: Sequence[str],
    top_terms: Sequence[str],
    others: Sequence[MaudeEventRecord] = (),
) -> tuple[str, str, list[EvidenceQuote]]:
    """Return a label, a factual summary and up to three exact quotes for one cluster.

    `others` are the reports of the other clusters, which the name should set this one apart from.
    """
    problem_counts: Counter[str] = Counter()
    for ev in events:
        for prob in ev.product_problems:
            clean = prob.strip()
            if clean and clean.lower() not in _VAGUE_PROBLEMS:
                problem_counts[clean] += 1

    # Like a theme, the leading problem code must fit enough of the group to name it.
    top_problem, top_count = (problem_counts.most_common(1) or [("", 0)])[0]
    raw_top_problem = top_problem if top_count >= THEME_MIN_SHARE * len(events) else ""
    clean_problem = _prune_boilerplate_phrase(raw_top_problem) if raw_top_problem else ""
    themes = failure_themes(events, others)
    clean_codes: list[str] = []
    seen_codes: set[str] = set()
    for code in top_codes:
        code = code.strip().upper()
        key = code.replace("-", "")
        # The clearance number names the device, and the page already shows it.
        if key and key not in seen_codes and not _CLEARANCE_NUMBER.fullmatch(key):
            clean_codes.append(code)
            seen_codes.add(key)
        if len(clean_codes) == 2:
            break

    label_parts: list[str] = []
    if clean_problem:
        extra = [name for name in themes if name.lower() not in clean_problem.lower()][:2]
        label_parts.append(f"{clean_problem} — {' / '.join(extra)}" if extra else clean_problem)
    else:
        label_parts.append(" / ".join(themes) or NO_THEME)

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
    if themes:
        detail_bits.append("often mentioned: " + ", ".join(name.lower() for name in themes))
    if clean_codes:
        detail_bits.append("codes: " + ", ".join(clean_codes))

    detail_str = "; ".join(detail_bits) if detail_bits else "no shared part or failure"
    summary = (
        f"Cluster of {n} adverse event report{'s' if n != 1 else ''}{span_text} "
        f"characterized by {detail_str}."
    )

    wording = {
        found[0].lower()
        for name in themes
        for event in events
        if (found := _THEMES[name].search(event.earliest_description))
    }
    quotes = select_deterministic_quotes(events, top_codes, sorted(wording) or top_terms, 3)
    return (label, summary, quotes)
