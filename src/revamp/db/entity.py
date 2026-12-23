"""Rank in-scope MAUDE matches consistently across stores."""

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any


def preferred_oem(rows: Iterable[Mapping[str, Any]], query: str) -> str:
    """Prefer exact matches, then word prefixes (GE Healthcare before Getinge)."""
    counts: Counter[tuple[int, str]] = Counter()
    for row in rows:
        oem = row["canonical_oem"]
        if not oem:
            continue
        names = (oem.lower(), (row["brand_name"] or "").lower())
        rank = 0 if query in names else 1 if any(n.startswith(query + " ") for n in names) else 2
        counts[rank, oem] += row["cnt"]
    if not counts:
        return ""
    return min(counts, key=lambda key: (key[0], -counts[key], key[1]))[1]
