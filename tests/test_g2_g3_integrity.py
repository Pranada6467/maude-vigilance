"""OEM entity rules, name-only diagnostics, the fixed G3 candidate, and train-only tuning."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from revamp.eval.dataset import DualTrackDataset, EvalQueryCase
from revamp.eval.gates import ABLATION_MODES, _build_split_summary
from revamp.eval.oem_diagnostics import name_only_diagnostics
from revamp.eval.tune_fusion import (
    DEFAULT_CONFIG,
    GRID,
    FusionConfig,
    leave_one_out,
    score_case,
    training_cases,
)
from revamp.ingest.entity_resolution import canonicalize_oem_name
from revamp.models import EvalRecallScore


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("NEWPORT MEDICAL INSTRUMENT, INC.", "NEWPORT MEDICAL INSTRUMENTS"),
        ("NEWPORT MEDICAL INSTRUMENTS, INC.", "NEWPORT MEDICAL INSTRUMENTS"),
        ("ACME PUMPS D/B/A FASTFLOW", "ACME PUMPS"),
    ],
)
def test_entity_specific_names(raw: str, expected: str) -> None:
    assert canonicalize_oem_name(raw) == expected


@pytest.mark.parametrize(
    ("raw", "wrong_parent"),
    [
        ("CARDINAL HEALTH, INC.", "BECTON DICKINSON"),
        ("ABBOTT LABORATORIES", "ICU MEDICAL"),
        ("MALLINCKRODT, INC.", "MEDTRONIC"),
    ],
)
def test_ambiguous_names_are_not_assigned_a_parent(raw: str, wrong_parent: str) -> None:
    assert canonicalize_oem_name(raw) != wrong_parent


def test_name_only_ceiling_counts_conflicting_and_missing_references() -> None:
    rows = [
        ("A", "x", True),
        ("A", "x", True),
        ("A", "y", False),
        ("B", "", False),
        ("C", "z", False),
    ]
    result = name_only_diagnostics(rows)
    assert result["unique_raw_names"] == 3
    assert result["name_only_ceiling"] == 0.6
    assert result["macro_name_accuracy"] == round((2 / 3) / 3, 4)
    assert name_only_diagnostics(reversed(rows)) == result
    assert name_only_diagnostics([])["name_only_ceiling"] is None


def _record(ndcg: float) -> tuple[EvalRecallScore, float, float, float]:
    score = EvalRecallScore(
        res_event_number="1",
        recall_number="Z-1-2024",
        product_code="FRN",
        classification="Class I",
        split="test",
        initiation_date=date(2024, 1, 1),
        pool_size=10,
        positive_count=5,
        recall_at_20=ndcg,
        ndcg_at_20=ndcg,
        mrr=ndcg,
        lead_time_months=None,
    )
    return (score, ndcg, ndcg, 1.0)


def test_a_better_reranker_cannot_replace_the_declared_hybrid() -> None:
    by_mode = dict.fromkeys(ABLATION_MODES, 0.5) | {"hybrid": 0.52, "hybrid_rerank": 0.9}
    summary = _build_split_summary(
        {mode: [_record(value)] * 3 for mode, value in by_mode.items()}, n_boot=100, seed=42
    )
    assert summary["evaluated_hybrid_mode"] == "hybrid"
    assert summary["mean_diff_exact"] == pytest.approx(0.02)
    assert summary["hybrid_comparisons"]["hybrid_rerank"]["mean_diff"] == 0.4


def _case(case_id: str, split: Any, pool: set[str], positives: set[str]) -> EvalQueryCase:
    return EvalQueryCase(
        case_id=case_id,
        track="track2_h9_blinded",
        res_event_number=case_id,
        recall_number=case_id,
        product_code="FRN",
        classification="Class I",
        split=split,
        initiation_date=date(2021 if split == "train" else 2024, 1, 1),
        cutoff_date=None,
        k_numbers=[],
        canonical_oem="",
        query_text="battery failure",
        candidate_pool_ids=pool,
        positive_ids=positives,
    )


def test_tuning_drops_test_cases_and_their_shared_negatives() -> None:
    train = [_case(f"t{i}", "train", {f"p{i}", f"n{i}", "shared"}, {f"p{i}"}) for i in range(3)]
    train.append(_case("overlap", "train", {"q", "n"}, {"q"}))
    test = _case("held", "test", {"q", "shared"}, {"q"})
    cases = training_cases(DualTrackDataset(track1_cases=[], track2_cases=[*train, test]))
    assert [c.case_id for c in cases] == ["t0", "t1", "t2"]
    assert all("shared" not in c.candidate_pool_ids for c in cases)


def test_tuning_refuses_to_score_a_test_case() -> None:
    retriever: Any = None
    with pytest.raises(ValueError, match="non-train"):
        score_case(retriever, _case("held", "test", {"q", "n"}, {"q"}), "hybrid")


def test_leave_one_out_rejects_a_config_that_wins_on_one_recall() -> None:
    other = FusionConfig(bm25_weight=1.0, rrf_k=10)
    result = leave_one_out({DEFAULT_CONFIG: [0.5, 0.5, 0.5], other: [0.9, 0.4, 0.4]})
    assert result["selected"] == other
    assert result["cv_ndcg_at_10"] == pytest.approx((0.5 + 0.4 + 0.4) / 3)
    assert result["adopt"] is False


def test_ties_keep_the_default() -> None:
    assert GRID[0] == DEFAULT_CONFIG
    assert len(set(GRID)) == len(GRID)
    result = leave_one_out({config: [0.5, 0.5, 0.5] for config in GRID})
    assert (result["selected"], result["adopt"]) == (DEFAULT_CONFIG, False)


def test_strongest_baseline_selected_before_rounding() -> None:
    summary = _build_split_summary(
        {
            "bm25": [_record(0.50004)],
            "dense": [_record(0.50001)],
            "hybrid": [_record(0.55002)],
        },
        n_boot=100,
        seed=42,
    )
    assert summary["best_single_mode"] == "bm25"
    assert summary["mean_diff_exact"] < 0.05
