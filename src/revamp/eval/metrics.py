"""Information retrieval ranking metrics and paired bootstrap confidence intervals."""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence

import numpy as np


def _dedupe_ranking(ranked_ids: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for doc_id in ranked_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
    return out


def ndcg_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: Collection[str],
    k: int = 10,
) -> float:
    """Compute binary-relevance Normalized Discounted Cumulative Gain at cutoff `k`."""
    if k <= 0 or not relevant_ids:
        return 0.0

    rel_set = set(relevant_ids)
    ranked = _dedupe_ranking(ranked_ids)[:k]

    dcg = 0.0
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in rel_set:
            dcg += 1.0 / math.log2(rank + 1.0)

    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(rank + 1.0) for rank in range(1, ideal_hits + 1))
    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def recall_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: Collection[str],
    k: int = 50,
) -> float:
    """Compute Recall@k (fraction of `relevant_ids` retrieved within the top `k` ranks)."""
    if k <= 0 or not relevant_ids:
        return 0.0

    rel_set = set(relevant_ids)
    ranked = _dedupe_ranking(ranked_ids)[:k]
    hits = sum(1 for doc_id in ranked if doc_id in rel_set)
    return hits / len(rel_set)


def mrr(
    ranked_ids: Sequence[str],
    relevant_ids: Collection[str],
) -> float:
    """Compute Mean Reciprocal Rank (1 / rank of first relevant document, or 0.0)."""
    if not relevant_ids:
        return 0.0

    rel_set = set(relevant_ids)
    for rank, doc_id in enumerate(_dedupe_ranking(ranked_ids), start=1):
        if doc_id in rel_set:
            return 1.0 / rank
    return 0.0


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute paired bootstrap `(mean_diff, ci_low, ci_high)` for `scores_a - scores_b`.

    Uses a deterministic NumPy PCG64 generator seeded with `seed`.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError(
            f"Paired bootstrap requires equal lengths, got {len(scores_a)} and {len(scores_b)}"
        )
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    n = len(scores_a)
    if n == 0:
        return (0.0, 0.0, 0.0)

    diffs = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    mean_diff = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[indices].mean(axis=1)

    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return (mean_diff, ci_low, ci_high)
