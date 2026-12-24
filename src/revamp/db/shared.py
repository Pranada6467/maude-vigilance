"""Result shaping used by both repositories, so SQLite and Postgres cannot drift apart."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from revamp.models import LinkedRecallSummary, TimelineBucket

# A brand made only of these, such as "INFUSION PUMP", does not say which device is meant.
GENERIC_WORDS = frozenset({
    "a", "an", "and", "for", "of", "the", "with", "system", "systems", "device", "devices",
    "medical", "infusion", "pump", "pumps", "syringe", "ventilator", "ventilators", "set",
    "sets", "battery", "batteries", "module", "unit", "fluoroscopic", "imaging", "x", "ray",
    "unknown", "na", "n",
})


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


@dataclass(frozen=True, slots=True)
class RecallScope:
    """What links a recall to the device on a page. Any one of these is enough."""

    k_numbers: Sequence[str] = ()
    manufacturer: str = ""
    # Names of the device and the makers that reports credit it to. They only count together, and
    # only for a recall that lists no clearance.
    device_names: Sequence[str] = ()
    makers: Sequence[str] = ()


def match_linked_recalls(
    rows: Iterable[Mapping[str, Any]], scope: RecallScope | None
) -> list[LinkedRecallSummary]:
    """Keep the recalls that `scope` links to a device, or all of them without a scope.

    Sharing a manufacturer is not enough on a page about one model: Philips recalled other
    ventilators than the Trilogy 100.
    """
    matched: list[LinkedRecallSummary] = []
    for row in rows:
        reason = _link_reason(row, scope) if scope else "Same product code"
        if not reason:
            continue
        matched.append(
            LinkedRecallSummary(
                res_event_number=row["res_event_number"],
                recall_number=row["recall_number"],
                classification=row["classification"],
                initiation_date=row["recall_initiation_date"] or row["event_date_initiated"],
                reason_for_recall=row["reason_for_recall"],
                root_cause_description=row["root_cause_description"],
                k_numbers=[k.strip().upper() for k in row["k_numbers"]],
                link_reason=reason,
            )
        )
    return matched


def _link_reason(row: Mapping[str, Any], scope: RecallScope) -> str:
    wanted = {k.strip().upper() for k in scope.k_numbers if k.strip()}
    listed = [k.strip().upper() for k in row["k_numbers"]]
    if shared := [k for k in listed if k in wanted]:
        return f"Names clearance {', '.join(shared)}"
    maker = row["canonical_oem"].strip().lower()
    if maker and maker == scope.manufacturer.strip().lower():
        return f"Recalled by {row['canonical_oem']}"
    if not listed and maker in {name.strip().lower() for name in scope.makers}:
        text = f" {_words(row['product_description'])} "
        for name in scope.device_names:
            words = _words(name)
            if set(words.split()) - GENERIC_WORDS and f" {words} " in text:
                return f"Names {name.strip()}, with no clearance listed"
    return ""


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def rank_scores(scores: Iterable[tuple[str, float]], limit: int) -> list[tuple[str, float]]:
    """Order `(key, score)` rows best first, breaking ties by key so that no order is left open.

    Rounding drops floating-point noise below the sixth decimal. It cannot make two machines agree
    when their embeddings differ by more than that.
    """
    rounded = ((key, round(float(score), 6)) for key, score in scores)
    return sorted(rounded, key=lambda row: (-row[1], row[0]))[:limit]
