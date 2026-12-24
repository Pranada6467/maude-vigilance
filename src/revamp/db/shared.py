"""Result shaping used by both repositories, so SQLite and Postgres cannot drift apart."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from revamp.models import LinkedRecallSummary, TimelineBucket


def build_timeline(rows: Iterable[Mapping[str, Any]]) -> list[TimelineBucket]:
    """Turn `(period, event_type, cnt)` rows into monthly buckets.

    Months without a report between the first and last one are returned with a count of zero. A
    chart that skips them draws distant months side by side and hides how patchy the sample is.
    """
    months: dict[str, dict[str, int]] = {}
    for row in rows:
        types = months.setdefault(row["period"], {})
        label = row["event_type"] or "Unknown"
        types[label] = types.get(label, 0) + int(row["cnt"])
    if not months:
        return []
    year, month = map(int, min(months).split("-"))
    last = max(months)
    buckets: list[TimelineBucket] = []
    while (period := f"{year:04d}-{month:02d}") <= last:
        types = months.get(period, {})
        buckets.append(
            TimelineBucket(period=period, count=sum(types.values()), event_types=types)
        )
        year, month = (year, month + 1) if month < 12 else (year + 1, 1)
    return buckets


def match_linked_recalls(
    rows: Iterable[Mapping[str, Any]],
    entity_k_numbers: Sequence[str],
    canonical_oem: str | None,
) -> list[LinkedRecallSummary]:
    """Keep the recalls that name one of the K-numbers, or the manufacturer when no K is known."""
    target_ks = {k.strip().upper() for k in entity_k_numbers if k.strip()}
    target_oem = (canonical_oem or "").strip().lower()
    matched: list[LinkedRecallSummary] = []
    for row in rows:
        k_numbers = [k.strip().upper() for k in row["k_numbers"]]
        same_oem = bool(target_oem) and row["canonical_oem"].strip().lower() == target_oem
        if target_ks:
            # A recall without any K-number can only be matched through its manufacturer.
            if not (target_ks & set(k_numbers)) and (k_numbers or not same_oem):
                continue
        elif target_oem and not same_oem:
            continue
        matched.append(
            LinkedRecallSummary(
                res_event_number=row["res_event_number"],
                recall_number=row["recall_number"],
                classification=row["classification"],
                initiation_date=row["recall_initiation_date"] or row["event_date_initiated"],
                reason_for_recall=row["reason_for_recall"],
                root_cause_description=row["root_cause_description"],
                k_numbers=k_numbers,
            )
        )
    return matched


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


def rank_scores(scores: Iterable[tuple[str, float]], limit: int) -> list[tuple[str, float]]:
    """Order `(key, score)` rows best first, breaking ties by key so that no order is left open.

    Rounding drops floating-point noise below the sixth decimal. It cannot make two machines agree
    when their embeddings differ by more than that.
    """
    rounded = ((key, round(float(score), 6)) for key, score in scores)
    return sorted(rounded, key=lambda row: (-row[1], row[0]))[:limit]
