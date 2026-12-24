"""Gate G3: compare search with simple baselines on known recalls.

Every query ranks its whole search scope once. The ranking is then scored inside two candidate
pools: the original one, and a date-matched one where a negative received at about the same time is
paired with each positive. Positives cluster in time around a recall, so in the original pools
sorting by date alone scores well. The date-matched pools take that advantage away.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any

from revamp.db.repository import Repository
from revamp.eval.dataset import (
    DualTrackDataset,
    EvalQueryCase,
    SplitName,
    TrackName,
    case_search_scope,
    date_matched_case,
)
from revamp.eval.gates import audit_pools, invalid_pool_details
from revamp.eval.metrics import mrr, ndcg_at_k, paired_bootstrap_ci, recall_at_k
from revamp.models import EvalComparison, GateResult, ScoreGain
from revamp.retrieval.hybrid import HybridRetriever

CHANNELS: tuple[str, ...] = ("bm25", "exact_code", "dense")
HYBRID = "hybrid"
BASELINES: tuple[str, ...] = ("random", "newest_first")
# Dense scores every embedded event, so these modes must return every pool row.
FULL_COVERAGE_MODES = frozenset({"dense", HYBRID})
METRICS = ("ndcg_at_10", "recall_at_20", "mrr")
DELTA_THRESHOLD = 0.05


@dataclass(frozen=True, slots=True)
class ScoredPool:
    """One case scored in one kind of pool: `scores[mode][metric]`."""

    track: TrackName
    pool: str
    split: SplitName
    scores: Mapping[str, Mapping[str, float]]


def random_order_scores(pool_size: int, positives: int) -> dict[str, float]:
    """Return the exact expected scores of a uniformly random ranking of a pool."""
    if not positives:
        return dict.fromkeys(METRICS, 0.0)
    prevalence = positives / pool_size
    gains = [1.0 / math.log2(rank + 1) for rank in range(1, 11)]
    # P(first positive is at `rank`) is the chance that the earlier ranks are all negative, times
    # the chance that this one is not.
    expected_mrr, no_positive_yet = 0.0, 1.0
    for rank in range(1, pool_size - positives + 2):
        hit = positives / (pool_size - rank + 1)
        expected_mrr += no_positive_yet * hit / rank
        no_positive_yet *= 1.0 - hit
    return {
        "ndcg_at_10": prevalence * sum(gains[:pool_size]) / sum(gains[:positives]),
        "recall_at_20": min(20, pool_size) / pool_size,
        "mrr": expected_mrr,
    }


def ranking_scores(ranked: Sequence[str], positives: Collection[str]) -> dict[str, float]:
    return {
        "ndcg_at_10": ndcg_at_k(ranked, positives, k=10),
        "recall_at_20": recall_at_k(ranked, positives, k=20),
        "mrr": mrr(ranked, positives),
    }


def rank_scope(retriever: HybridRetriever, case: EvalQueryCase, mode: str) -> list[str]:
    """Rank the case's whole search scope, so no pool row is lost to a result cutoff."""
    filters = case_search_scope(case)
    scope_size = retriever.repo.count_asof_events(filters)
    if mode != "newest_first":
        filters = filters.model_copy(update={"query_text": case.query_text})
        response = retriever.search(filters, mode=mode, result_limit=scope_size)
        return [hit.mdr_report_key for hit in response.hits]
    events = retriever.repo.get_asof_events(filters, limit=scope_size)
    return [event.mdr_report_key for event in events]


def score_pool(rankings: Mapping[str, Sequence[str]], case: EvalQueryCase, pool: str) -> ScoredPool:
    scores = {
        mode: ranking_scores(
            [key for key in ranked if key in case.candidate_pool_ids], case.positive_ids
        )
        for mode, ranked in rankings.items()
    }
    scores["random"] = random_order_scores(len(case.candidate_pool_ids), len(case.positive_ids))
    return ScoredPool(track=case.track, pool=pool, split=case.split, scores=scores)


def compare(
    rows: Sequence[ScoredPool],
    *,
    track: TrackName,
    pool: str,
    split: str,
    n_boot: int,
    seed: int,
) -> EvalComparison:
    """Average each mode, and bootstrap the hybrid's nDCG@10 gain over the others."""

    def values(mode: str) -> list[float]:
        return [row.scores[mode]["ndcg_at_10"] for row in rows]

    # The strongest channel is picked on these same cases, which can only make the test harder.
    best = max(CHANNELS, key=lambda mode: (fmean(values(mode)), mode))
    gains = {}
    for other in (*BASELINES, best):
        delta, low, high = paired_bootstrap_ci(
            values(HYBRID), values(other), n_boot=n_boot, alpha=0.05, seed=seed
        )
        gains[other] = ScoreGain(delta=delta, ci_low=low, ci_high=high)
    return EvalComparison(
        track=track,
        pool=pool,
        split=split,
        cases=len(rows),
        modes={
            mode: {metric: fmean(row.scores[mode][metric] for row in rows) for metric in METRICS}
            for mode in (*BASELINES, *CHANNELS, HYBRID)
        },
        best_channel=best,
        hybrid_gain=gains,
    )


def g3_outcome(gain: ScoreGain, *, pools_complete: bool) -> str:
    """Pass needs the threshold and an interval above zero. Fail needs evidence of a smaller gain.

    Anything between is inconclusive, which never counts as a pass. Values must be unrounded:
    0.04996 is below the threshold.
    """
    if not pools_complete:
        return "fail"
    if gain.delta >= DELTA_THRESHOLD and gain.ci_low > 0.0:
        return "pass"
    return "fail" if gain.ci_high < DELTA_THRESHOLD else "inconclusive"


def evaluate_g3_retrieval(
    dataset: DualTrackDataset,
    retriever: HybridRetriever,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[GateResult, list[EvalComparison]]:
    """Gate G3: does the shipped hybrid beat the best single channel on Track 2 test recalls?

    Fails whatever the measured gain if a pool is invalid, an in-scope event lacks an embedding, or
    a mode that must return every pool row does not.
    """
    repo = retriever.repo
    cases = [*dataset.track1_cases, *dataset.track2_cases]
    audits = audit_pools(repo, dataset, cases)
    attainable = [a.attainable_recall for a in audits]
    gaps: list[dict[str, Any]] = []
    scored: list[ScoredPool] = []

    for case in cases:
        rankings = {
            mode: rank_scope(retriever, case, mode) for mode in ("newest_first", *CHANNELS, HYBRID)
        }
        for mode in sorted(FULL_COVERAGE_MODES):
            missing = case.candidate_pool_ids.difference(rankings[mode])
            if missing:
                lost = len(case.positive_ids & missing)
                if case.positive_ids:
                    attainable.append(1 - lost / len(case.positive_ids))
                gaps.append(
                    {
                        "case_id": case.case_id,
                        "mode": mode,
                        "missing_candidates": len(missing),
                        "missing_positives": lost,
                    }
                )
        scored.append(score_pool(rankings, case, "original"))
        matched = _matched_case(repo, dataset, case)
        if matched is not None:
            scored.append(score_pool(rankings, matched, "date_matched"))

    comparisons: list[EvalComparison] = []
    for track in ("track2_h9_blinded", "track1_pre_recall"):
        for pool in ("original", "date_matched"):
            for split in ("test", "train", "all"):
                rows = [
                    s
                    for s in scored
                    if s.track == track and s.pool == pool and split in (s.split, "all")
                ]
                if rows:
                    comparisons.append(
                        compare(
                            rows, track=track, pool=pool, split=split, n_boot=n_boot, seed=seed
                        )
                    )

    invalid_pools = invalid_pool_details(audits)
    unembedded = set(dataset.unembedded_event_ids) | {
        key for audit in audits for key in audit.unembedded_events
    }
    # The gate reads the later recalls. A small development database may hold none, in which case
    # it falls back to everything and says so.
    judged = next(
        (
            c
            for split in ("test", "all")
            for c in comparisons
            if (c.track, c.pool, c.split) == ("track2_h9_blinded", "original", split)
        ),
        None,
    )
    gain = judged.hybrid_gain[judged.best_channel] if judged else None
    outcome = "fail"
    details: dict[str, Any] = {
        "invalid_pools": invalid_pools,
        "retrieval_gaps": gaps,
        "unembedded_events": len(unembedded),
        "min_attainable_recall": round(min(attainable, default=0.0), 4),
    }
    if judged is None or gain is None:
        details["reason"] = "No Track 2 case could be built."
    else:
        outcome = g3_outcome(gain, pools_complete=not (invalid_pools or gaps or unembedded))
        details |= {
            "split": judged.split,
            "cases": judged.cases,
            "best_channel": judged.best_channel,
            **gain.model_dump(),
        }
    gate = GateResult(
        gate_id="G3",
        name="Hybrid search beats the best single channel",
        passed=outcome == "pass",
        outcome=outcome,
        metric_name="ndcg_at_10_gain",
        measured_value=round(gain.delta, 4) if gain else 0.0,
        threshold=f">= {DELTA_THRESHOLD:.2f} with a 95% interval above 0, complete pools",
        details=details,
    )
    return gate, comparisons


def _matched_case(
    repo: Repository, dataset: DualTrackDataset, case: EvalQueryCase
) -> EvalQueryCase | None:
    # With one or two pairs, even a random order scores close to 1, so a small pool says nothing.
    matched = date_matched_case(repo, case, embedding_dim=dataset.embedding_dim)
    return matched if len(matched.positive_ids) >= dataset.min_positives_threshold else None
