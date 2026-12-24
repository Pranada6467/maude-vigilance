"""Estimate, for each received date, the highest `mdr_text_key` that was already assigned."""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import date

from revamp.models import WatermarkRecord


def calibrate_watermarks(
    date_to_keys: Mapping[date, Sequence[int]],
) -> list[WatermarkRecord]:
    """Calibrate one `mdr_text_key` limit per received date, never lower than an earlier date's.

    openFDA leaves out the date of each narrative, so a text added to an old report later cannot be
    recognised by date. FDA numbers texts roughly in the order it receives them, which makes an
    unusually high key for a received date the only sign. The order is not strict: most days in the
    bundled sample contain a key below an earlier day's highest. The limit is therefore a filter
    that hides some reports that were on file, and it can miss a text added shortly after filing.
    """
    records: list[WatermarkRecord] = []
    prev_min = 0
    prev_median = 0
    prev_max = 0

    for dt in sorted(date_to_keys.keys()):
        raw_keys = [int(k) for k in date_to_keys[dt] if k is not None and int(k) > 0]
        if not raw_keys:
            continue

        raw_min = min(raw_keys)
        raw_median = int(statistics.median(raw_keys))
        raw_max = max(raw_keys)

        mono_min = max(raw_min, prev_min)
        mono_median = max(raw_median, prev_median, mono_min)
        mono_max = max(raw_max, prev_max, mono_median)

        records.append(
            WatermarkRecord(
                date_received=dt,
                min_mdr_text_key=mono_min,
                median_min_key=mono_median,
                max_mdr_text_key=mono_max,
                sample_count=len(raw_keys),
            )
        )

        prev_min = mono_min
        prev_median = mono_median
        prev_max = mono_max

    return records


def calibrate_watermarks_from_pairs(
    date_key_pairs: Iterable[tuple[date, int]],
) -> list[WatermarkRecord]:
    """Group `(date_received, earliest_text_key)` pairs and calibrate monotonic watermarks."""
    grouped: dict[date, list[int]] = defaultdict(list)
    for dt, key in date_key_pairs:
        if key > 0:
            grouped[dt].append(int(key))
    return calibrate_watermarks(grouped)
