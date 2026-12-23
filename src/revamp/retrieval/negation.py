"""Deterministic NegEx-style negation clause tagging and query exclusion utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Pseudo-negations that look like negation triggers but do NOT negate a clinical/device problem.
_PSEUDO_NEGATION_RE = re.compile(
    r"\b(?:no\s+(?:increase|change|further|other|additional)|"
    r"not\s+(?:only|necessarily|certain|sure|clear|able\s+to\s+rule\s+out)|"
    r"without\s+difficulty|"
    r"gram\s+negative)\b",
    re.IGNORECASE,
)

# Pre-negation triggers scoped forward to the end of the clause.
_PRE_NEGATION_RE = re.compile(
    r"\b(?:"
    r"no\s+evidence\s+of|"
    r"no\s+signs?\s+of|"
    r"no\s+reports?\s+of|"
    r"no\s+indication\s+of|"
    r"negative\s+for|"
    r"absence\s+of|"
    r"free\s+of|"
    r"ruled\s+out|"
    r"rules\s+out|"
    r"did\s+not\s+(?:show|reveal|indicate|occur|experience|have|observe|report)|"
    r"does\s+not\s+(?:show|reveal|indicate|occur|experience|have|observe|report)|"
    r"unable\s+to\s+confirm|"
    r"failed\s+to\s+show|"
    r"denied|denies|"
    r"without|never|not|no"
    r")\b",
    re.IGNORECASE,
)

# Clause boundary terminators after a pre-negation trigger.
_CLAUSE_BREAK_RE = re.compile(
    r"(?:[.;:!?\n()]|\b(?:but|however|although|though|except|while|whereas|yet|which|"
    r"aside\s+from|other\s+than)\b)",
    re.IGNORECASE,
)

# Query-level explicit exclusion patterns (e.g. "without battery", "excluding keypad", "-alarm").
_QUERY_EXCLUDE_PHRASE_RE = re.compile(
    r"\b(without|excluding|exclude|except|not|no)\s+([A-Za-z0-9][A-Za-z0-9\-_./ ]{1,40}?)"
    r"(?=[,.;:!?\n]|$|\b(?:and|but|however|with|for|on|in|before|as\s+of|from|or)\b)",
    re.IGNORECASE,
)
# Preceding modal/auxiliary/causal phrasing indicating a failure description ("may not sound",
# "will not alarm", "when not connected", "results in no KVO") rather than a user exclusion.
_FAILURE_PROSE_NEG_PREFIX_RE = re.compile(
    r"(?:\b(?:may|might|will|would|could|should|can|cannot|does|did|do|is|are|was|were|"
    r"when|if|while|where|results?\s+in|resulting\s+in|resulted\s+in|leads?\s+to|"
    r"leading\s+to|causes?|causing|caused|with|has|have|had)\s+)$",
    re.IGNORECASE,
)
_MINUS_TOKEN_RE = re.compile(r"(?:^|\s)-([A-Za-z0-9][A-Za-z0-9\-_.]{1,30})\b")

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "by",
        "with",
        "from",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "any",
        "all",
        "this",
        "that",
        "these",
        "those",
        "there",
        "their",
        "its",
        "as",
        "it",
        "not",
        "no",
        "without",
        "never",
        "denied",
        "denies",
        "negative",
        "absence",
        "ruled",
        "out",
        "excluding",
        "exclude",
        "except",
        "reported",
        "report",
        "patient",
        "device",
        "event",
        "during",
        "after",
        "before",
        "prior",
    }
)


@dataclass(frozen=True, slots=True)
class NegatedSpan:
    """A single NegEx-tagged negated clause span inside a document or query."""

    trigger: str
    scope_text: str
    start: int
    end: int
    terms: tuple[str, ...]


def _extract_content_terms(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def tag_negations(text: str) -> list[NegatedSpan]:
    """Identify NegEx-style negated clause spans in `text`.

    Detects pre-negation triggers (`no`, `not`, `without`, `denied`, `negative for`, `never`,
    `absence of`, `ruled out`, etc.) scoped forward until clause punctuation or contrast
    conjunctions (`but`, `however`, `.`, `;`), skipping pseudo-negations (`not only`, `no change`).
    """
    if not text or not text.strip():
        return []

    pseudo_ranges = [(m.start(), m.end()) for m in _PSEUDO_NEGATION_RE.finditer(text)]
    valid_matches = [
        m
        for m in _PRE_NEGATION_RE.finditer(text)
        if not any(ps <= m.start() < pe for ps, pe in pseudo_ranges)
    ]

    spans: list[NegatedSpan] = []
    cursor_end = -1

    for idx, match in enumerate(valid_matches):
        m_start, m_end = match.start(), match.end()
        if m_start < cursor_end:
            continue

        remainder = text[m_end:]
        brk = _CLAUSE_BREAK_RE.search(remainder)
        scope_end = m_end + brk.start() if brk is not None else len(text)
        # Terminate before the next negation trigger so chained negations stay separate spans
        if idx + 1 < len(valid_matches):
            scope_end = min(scope_end, valid_matches[idx + 1].start())
        # Bound clause length to prevent runaway spans in unpunctuated text
        scope_end = min(scope_end, m_end + 120)

        scope_raw = text[m_end:scope_end].strip()
        if not scope_raw:
            continue

        terms = tuple(_extract_content_terms(scope_raw))
        if not terms:
            continue

        spans.append(
            NegatedSpan(
                trigger=match.group(0).lower(),
                scope_text=scope_raw,
                start=m_start,
                end=scope_end,
                terms=terms,
            )
        )
        cursor_end = scope_end

    return spans


def extract_excluded_terms(query: str) -> list[str]:
    """Extract explicitly excluded/negated terms from a search query.

    Supports natural-language exclusions (`without battery`, `not occlusion`, `no alarm`,
    `excluding keypad`) and minus syntax (`-battery`).
    """
    if not query or not query.strip():
        return []

    excluded: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        cleaned = " ".join(term.lower().split()).strip(" ,.;:!?\"'")
        if not cleaned or cleaned in _STOPWORDS:
            return
        if cleaned not in seen:
            seen.add(cleaned)
            excluded.append(cleaned)

    for m in _MINUS_TOKEN_RE.finditer(query):
        _add(m.group(1))

    for m in _QUERY_EXCLUDE_PHRASE_RE.finditer(query):
        trigger = m.group(1).lower()
        phrase = m.group(2).strip()
        if not phrase:
            continue
        # Skip pseudo-negations such as "not only"
        full_match = query[m.start() : m.end()]
        if _PSEUDO_NEGATION_RE.match(full_match):
            continue
        # Do not misclassify grammatical failure prose ("alarm may not sound", "when not
        # connected", "results in no low battery alarm") as explicit search exclusions.
        if trigger in ("not", "no"):
            prefix = query[: m.start()]
            if _FAILURE_PROSE_NEG_PREFIX_RE.search(prefix):
                continue
        content = _extract_content_terms(phrase)
        if not content:
            continue
        # Preserve multi-word technical phrase if compact (<= 3 tokens), otherwise individual terms
        if 1 <= len(content) <= 3:
            _add(" ".join(content))
        else:
            for tok in content[:4]:
                _add(tok)

    return excluded


def negation_penalty(query: str, doc_text: str) -> float:
    """Compute a `[0.0, 1.0]` penalty when `doc_text` negates queried terms or asserts exclusions.

    - Positive query terms that appear ONLY inside negated spans of `doc_text` incur up to 0.75
      penalty proportional to the fraction of positive query terms negated.
    - Terms explicitly excluded by the query (`without X`, `not X`, `-X`) that appear
      affirmatively in `doc_text` incur +0.50 penalty per match (capped at 1.0 total).
    """
    if not query.strip() or not doc_text.strip():
        return 0.0

    excluded_phrases = extract_excluded_terms(query)
    excluded_tokens: set[str] = set()
    for phrase in excluded_phrases:
        excluded_tokens.update(_extract_content_terms(phrase))

    query_neg_spans = tag_negations(query)
    query_neg_tokens = {t for sp in query_neg_spans for t in sp.terms} | excluded_tokens
    positive_query_terms = [
        t for t in _extract_content_terms(query) if t not in query_neg_tokens
    ]

    doc_neg_spans = tag_negations(doc_text)
    negated_doc_terms: set[str] = set()
    for sp in doc_neg_spans:
        negated_doc_terms.update(sp.terms)

    # Mask negated spans out of doc_text to collect strictly affirmative terms
    if doc_neg_spans:
        chunks: list[str] = []
        last = 0
        for sp in doc_neg_spans:
            chunks.append(doc_text[last : sp.start])
            last = sp.end
        chunks.append(doc_text[last:])
        affirmative_text = " ".join(chunks)
    else:
        affirmative_text = doc_text

    affirmative_doc_terms = set(_extract_content_terms(affirmative_text))
    affirmative_lower = " ".join(affirmative_text.lower().split())

    penalty = 0.0

    # 1. Positive query terms that only appear negated in the document
    if positive_query_terms and negated_doc_terms:
        negated_only = sum(
            1
            for term in positive_query_terms
            if term in negated_doc_terms and term not in affirmative_doc_terms
        )
        if negated_only > 0:
            penalty += 0.75 * (negated_only / len(positive_query_terms))

    # 2. Query-excluded terms that appear affirmatively in the document
    for phrase in excluded_phrases:
        phrase_terms = _extract_content_terms(phrase)
        if not phrase_terms:
            continue
        if len(phrase_terms) == 1:
            if phrase_terms[0] in affirmative_doc_terms:
                penalty += 0.50
        elif phrase in affirmative_lower or all(t in affirmative_doc_terms for t in phrase_terms):
            penalty += 0.50

    return round(min(1.0, penalty), 4)
