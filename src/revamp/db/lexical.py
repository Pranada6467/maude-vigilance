"""Lexical (BM25) field weights shared by the SQLite and ParadeDB backends."""

from __future__ import annotations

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
