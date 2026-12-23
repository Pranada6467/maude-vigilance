"""Tune hybrid fusion on Track 2 train recalls only: `python -m revamp.eval.tune_fusion`.

Skip recalls with positives in any test pool and drop shared negatives before scoring. The tool
prints a recommendation and changes nothing.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from statistics import fmean
from typing import Annotated, Any

import typer

from revamp.config import get_settings
from revamp.db.factory import create_repository
from revamp.eval.dataset import (
    DualTrackDataset,
    EvalQueryCase,
    build_dual_track_dataset,
    case_search_scope,
)
from revamp.eval.metrics import ndcg_at_k
from revamp.retrieval.embeddings import get_embedder
from revamp.retrieval.hybrid import DEFAULT_HYBRID_WEIGHTS, HybridRetriever

MIN_TRAIN_CASES = 3


@dataclasses.dataclass(frozen=True, slots=True)
class FusionConfig:
    bm25_weight: float
    rrf_k: int


DEFAULT_CONFIG = FusionConfig(bm25_weight=DEFAULT_HYBRID_WEIGHTS["bm25"], rrf_k=60)
# The default comes first because ties go to the earliest entry.
GRID: tuple[FusionConfig, ...] = (
    DEFAULT_CONFIG,
    *(
        config
        for weight in (0.1, 0.25, 0.5, 0.75, 1.0)
        for k in (10, 20, 60, 100)
        if (config := FusionConfig(weight, k)) != DEFAULT_CONFIG
    ),
)


def training_cases(dataset: DualTrackDataset) -> list[EvalQueryCase]:
    """Return Track 2 train cases without negatives that also appear in a test pool."""
    test_pool: set[str] = set()
    for case in dataset.track2_cases:
        if case.split == "test":
            test_pool |= case.candidate_pool_ids

    cases: list[EvalQueryCase] = []
    for case in dataset.track2_cases:
        if case.split != "train":
            continue
        # Preserve the full positive set for each scored recall.
        if case.positive_ids & test_pool:
            continue
        pool = case.candidate_pool_ids - test_pool
        if pool <= case.positive_ids:
            raise ValueError(f"{case.case_id} has no negatives outside the test pools")
        cases.append(
            dataclasses.replace(
                case, candidate_pool_ids=pool, prevalence=len(case.positive_ids) / len(pool)
            )
        )
    if len(cases) < MIN_TRAIN_CASES:
        raise ValueError(f"Need at least {MIN_TRAIN_CASES} train cases, got {len(cases)}")
    return cases


def _best(scores: Mapping[FusionConfig, Sequence[float]], indices: Sequence[int]) -> FusionConfig:
    return max(scores, key=lambda config: round(fmean(scores[config][i] for i in indices), 12))


def leave_one_out(scores: Mapping[FusionConfig, Sequence[float]]) -> dict[str, Any]:
    """Score each recall with the configuration chosen on all the other recalls."""
    n = len(scores[DEFAULT_CONFIG])
    held_out: list[float] = []
    fold_choices: list[FusionConfig] = []
    for i in range(n):
        choice = _best(scores, [j for j in range(n) if j != i])
        fold_choices.append(choice)
        held_out.append(scores[choice][i])

    default_mean = fmean(scores[DEFAULT_CONFIG])
    cv_mean = fmean(held_out)
    selected = _best(scores, range(n))
    return {
        "selected": selected,
        "fold_choices": fold_choices,
        "cv_ndcg_at_10": cv_mean,
        "default_ndcg_at_10": default_mean,
        "adopt": selected != DEFAULT_CONFIG and cv_mean > default_mean,
    }


def score_case(retriever: HybridRetriever, case: EvalQueryCase, mode: str) -> float:
    if case.split != "train":
        raise ValueError(f"Refusing to score non-train case {case.case_id}")
    filters = case_search_scope(case).model_copy(update={"query_text": case.query_text})
    limit = retriever.repo.count_asof_events(filters)
    response = retriever.search(filters, mode=mode, result_limit=limit)
    ranked = [
        hit.mdr_report_key for hit in response.hits if hit.mdr_report_key in case.candidate_pool_ids
    ]
    return ndcg_at_k(ranked, case.positive_ids, k=10)


def main(
    database_url: Annotated[
        str | None, typer.Option("--database-url", help="Override DATABASE_URL.")
    ] = None,
    min_positives: Annotated[int, typer.Option("--min-positives", min=1)] = 5,
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Print a train-only fusion recommendation as JSON."""
    settings = get_settings()
    repo = create_repository(database_url=database_url, settings=settings)
    try:
        # A silent fall back to hash embeddings would make the tuning meaningless.
        embedder = get_embedder(settings, allow_fallback=False)
        dataset = build_dual_track_dataset(
            repo,
            product_codes=settings.product_codes,
            min_positives=min_positives,
            seed=seed,
            embedding_dim=embedder.dim,
        )
        cases = training_cases(dataset)
        scores: dict[FusionConfig, list[float]] = {}
        for config in GRID:
            retriever = HybridRetriever(
                repo,
                embedder=embedder,
                rrf_k=config.rrf_k,
                weights={**DEFAULT_HYBRID_WEIGHTS, "bm25": config.bm25_weight},
            )
            scores[config] = [score_case(retriever, case, "hybrid") for case in cases]
        baseline = HybridRetriever(repo, embedder=embedder)
        dense_mean = fmean(score_case(baseline, case, "dense") for case in cases)
    finally:
        repo.close()

    result = leave_one_out(scores)
    typer.echo(
        json.dumps(
            {
                "train_cases": len(cases),
                "dense_ndcg_at_10": round(dense_mean, 4),
                "default_ndcg_at_10": round(result["default_ndcg_at_10"], 4),
                "cv_ndcg_at_10": round(result["cv_ndcg_at_10"], 4),
                "selected": dataclasses.asdict(result["selected"]),
                "fold_choices": [dataclasses.asdict(c) for c in result["fold_choices"]],
                "adopt": result["adopt"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    typer.run(main)
