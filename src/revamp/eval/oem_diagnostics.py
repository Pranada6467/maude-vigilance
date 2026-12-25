"""How well manufacturer names can be resolved from the filed name alone."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

import numpy as np


def name_only_diagnostics(
    rows: Iterable[tuple[str, str, bool]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize `(raw_name, normalized_reference, correct)` rows, grouped by raw name.

    `name_only_ceiling` is the best accuracy any function of the raw name alone could reach
    against these references: each name gets its most common reference. A blank reference can
    never be matched. `attainable_accuracy` counts blank references as matchable, so it falls
    below 1.0 only where one name has conflicting references. The interval resamples raw names,
    since rows sharing a name are not independent.
    """
    references: dict[str, Counter[str]] = defaultdict(Counter)
    sizes_by_name: Counter[str] = Counter()
    hits_by_name: Counter[str] = Counter()
    for raw_name, reference, correct in rows:
        sizes_by_name[raw_name] += 1
        hits_by_name[raw_name] += int(correct)
        if reference:
            references[raw_name][reference] += 1

    if not sizes_by_name:
        return {
            "unique_raw_names": 0,
            "name_only_ceiling": None,
            "attainable_accuracy": None,
            "macro_name_accuracy": None,
            "accuracy_ci_by_name": None,
        }

    names = sorted(sizes_by_name)  # Independent of row order, so the interval is reproducible.
    sizes = np.array([sizes_by_name[n] for n in names], dtype=np.float64)
    hits = np.array([hits_by_name[n] for n in names], dtype=np.float64)
    best = sum(max(references[n].values(), default=0) for n in names)

    blank = sum(sizes_by_name[n] - sum(references[n].values()) for n in names)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(names), size=(n_boot, len(names)))
    boot = hits[idx].sum(axis=1) / sizes[idx].sum(axis=1)

    return {
        "unique_raw_names": len(names),
        "name_only_ceiling": round(best / float(sizes.sum()), 4),
        "attainable_accuracy": round((best + blank) / float(sizes.sum()), 4),
        "macro_name_accuracy": round(float((hits / sizes).mean()), 4),
        "accuracy_ci_by_name": [
            round(float(np.quantile(boot, 0.025)), 4),
            round(float(np.quantile(boot, 0.975)), 4),
        ],
    }
