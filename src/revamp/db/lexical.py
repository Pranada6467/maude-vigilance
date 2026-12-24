"""Keyword-search weights and query terms shared by the SQLite and ParadeDB backends."""

from __future__ import annotations

import re

# Every searchable column and its weight, in the column order of `maude_events_fts`
# (sqlite_store.py) and `idx_maude_events_bm25` (001_schema.sql). SQLite's `bm25()` matches
# weights to columns by position, so changing the order here means changing it there too;
# tests/test_lexical_parity.py compares all three.
#
# The engines share fields and relative weights, not absolute scores: FTS5 pools term frequency
# across columns, while ParadeDB adds up one boosted BM25 score per field.
LEXICAL_FIELD_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("earliest_description", 1.0),
    ("extracted_codes_text", 2.5),
    ("canonical_oem", 0.25),
    ("model_number", 1.5),
    ("catalog_number", 1.5),
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")
_CODE_TOKEN_RE = re.compile(r"(?:\d+[A-Za-z]|[A-Za-z]+\d|\d+\.\d+|\b\d{4}\b)")
_MASKED_CODE_RE = re.compile(r"(?:^|-)x{2,}(?:-|$)", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        # Standard English stopwords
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
        "do",
        "does",
        "did",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "as",
        "if",
        "so",
        "but",
        "not",
        "no",
        "nor",
        "can",
        "could",
        "may",
        "might",
        "must",
        "shall",
        "should",
        "will",
        "would",
        "any",
        "all",
        "some",
        "such",
        "more",
        "most",
        "other",
        "than",
        "then",
        "when",
        "while",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "what",
        "how",
        "also",
        "only",
        "very",
        "just",
        "into",
        "onto",
        "upon",
        "over",
        "under",
        "through",
        "between",
        "during",
        "after",
        "before",
        "within",
        "without",
        "about",
        "above",
        "below",
        "against",
        "per",
        "via",
        "each",
        "both",
        "there",
        "their",
        "they",
        "them",
        "we",
        "our",
        "you",
        "your",
        "he",
        "she",
        "his",
        "her",
        # FDA regulatory & MAUDE boilerplate stopwords
        "device",
        "devices",
        "potential",
        "potentially",
        "patient",
        "patients",
        "recall",
        "recalled",
        "recalls",
        "issue",
        "issues",
        "problem",
        "problems",
        "reported",
        "report",
        "reports",
        "customer",
        "customers",
        "user",
        "users",
        "using",
        "use",
        "used",
        "cause",
        "causes",
        "causing",
        "caused",
        "result",
        "results",
        "resulting",
        "resulted",
        "affected",
        "affect",
        "affects",
        "system",
        "systems",
        "product",
        "products",
        "unit",
        "units",
        "lead",
        "leading",
        "multiple",
        "different",
        "possible",
        "possibly",
        "occur",
        "occurs",
        "occurring",
        "occurred",
        "include",
        "including",
        "includes",
        "associated",
        "related",
        "due",
        "continue",
        "continues",
        "continuing",
        "require",
        "requires",
        "required",
        "necessitate",
        "state",
        "states",
        "condition",
        "conditions",
        "hospital",
        "clinical",
        "procedure",
        "procedures",
        "treatment",
        "event",
        "events",
        "malfunction",
        "harm",
        "injury",
        "death",
        "inability",
        "unrecognized",
        "awareness",
        "response",
        "recommended",
        "unspecified",
        "additional",
        "information",
        "provided",
        "involvement",
        "known",
        "unknown",
    }
)


def query_terms(query_text: str, *, max_terms: int = 20) -> list[str]:
    """Pick the words worth searching for in free text or FDA recall prose.

    Splits slash-joined compounds (e.g. `alarm/infusion`, `and/or`), deduplicates
    case-insensitively, removes English and regulatory boilerplate stopwords, prioritizes
    exact hardware/error/K/SKU codes, and caps to the top-K discriminative lead tokens.
    """
    normalized = query_text.replace("/", " ")
    tokens = _TOKEN_RE.findall(normalized)
    if not tokens:
        return []

    seen_lower: set[str] = set()
    code_tokens: list[str] = []
    content_tokens: list[str] = []
    fallback_tokens: list[str] = []

    for tok in tokens:
        low = tok.lower()
        if low in seen_lower:
            continue
        seen_lower.add(low)

        if len(tok) >= 2:
            fallback_tokens.append(tok)

        if low in _STOPWORDS:
            continue
        # Skip single-char tokens and short numbered-list bullets (e.g. "1", "2")
        if len(tok) < 2 or (tok.isdigit() and len(tok) < 3):
            continue

        # Convert masked error templates like "255-XX-XXX" into their numeric prefix ("255")
        if _MASKED_CODE_RE.search(low):
            prefix = tok.split("-")[0]
            if prefix.isdigit() and len(prefix) >= 2 and prefix.lower() not in seen_lower:
                seen_lower.add(prefix.lower())
                code_tokens.append(prefix)
            continue

        if _CODE_TOKEN_RE.search(tok):
            code_tokens.append(tok)
        else:
            content_tokens.append(tok)

    return ((code_tokens + content_tokens) or fallback_tokens or tokens)[:max_terms]
