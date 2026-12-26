"""Manufacturer names, baselines, date matching and the G3 decision rule."""

from __future__ import annotations

import itertools
import random
from dataclasses import replace
from datetime import date, timedelta
from statistics import fmean

import pytest

from revamp.db.sqlite_store import SQLiteRepository
from revamp.eval import ablation
from revamp.eval import dataset as dataset_module
from revamp.eval.ablation import (
    ScoredPool,
    compare,
    evaluate_g3_retrieval,
    g3_outcome,
    random_order_scores,
    ranking_scores,
)
from revamp.eval.dataset import build_dual_track_dataset, date_matched_case
from revamp.eval.oem_diagnostics import name_only_diagnostics
from revamp.ingest.entity_resolution import canonicalize_oem_name
from revamp.models import GateResult, ScoreGain
from revamp.retrieval.embeddings import DeterministicHashEmbedder
from revamp.retrieval.hybrid import HybridRetriever
from test_eval_integrity import VENT_K, _events, _received, _seed_recall


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("NEWPORT MEDICAL INSTRUMENT, INC.", "NEWPORT MEDICAL INSTRUMENTS"),
        ("NEWPORT MEDICAL INSTRUMENTS, INC.", "NEWPORT MEDICAL INSTRUMENTS"),
        ("ACME PUMPS D/B/A FASTFLOW", "ACME PUMPS"),
        ("Sigma Intl.", "BAXTER"),
        ("Sigma Intl. General Medical Apparatus, Inc.", "BAXTER"),
        ("Cardinal Health 303,Inc.", "BECTON DICKINSON"),
    ],
)
def test_entity_specific_names(raw: str, expected: str) -> None:
    assert canonicalize_oem_name(raw) == expected


@pytest.mark.parametrize(
    ("raw", "wrong_parent"),
    [
        ("CARDINAL HEALTH, INC.", "BECTON DICKINSON"),
        ("Cardinal Health 200, LLC", "BECTON DICKINSON"),
        ("Sigma Chemical Co.", "BAXTER"),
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
    # The blank reference stays attainable. Only the conflicting "A" row is out of reach.
    assert result["attainable_accuracy"] == 0.8
    assert result["macro_name_accuracy"] == round((2 / 3) / 3, 4)
    assert name_only_diagnostics(reversed(rows)) == result
    assert name_only_diagnostics([])["name_only_ceiling"] is None


@pytest.mark.parametrize(("pool", "positives"), [(2, 1), (5, 2), (7, 6), (4, 4)])
def test_random_baseline_equals_the_average_over_every_ordering(pool: int, positives: int) -> None:
    relevant = {str(i) for i in range(positives)}
    orders = [ranking_scores(o, relevant) for o in itertools.permutations(map(str, range(pool)))]
    expected = random_order_scores(pool, positives)
    for metric, value in expected.items():
        assert value == pytest.approx(fmean(o[metric] for o in orders)), metric


def test_random_baseline_matches_shuffles_of_a_pool_larger_than_the_cutoffs() -> None:
    rng, ids = random.Random(0), [str(i) for i in range(60)]
    relevant = set(ids[:12])
    runs = [ranking_scores(rng.sample(ids, 60), relevant) for _ in range(20_000)]
    for metric, value in random_order_scores(60, 12).items():
        assert value == pytest.approx(fmean(r[metric] for r in runs), abs=0.01), metric


@pytest.mark.parametrize(
    ("delta", "low", "high", "complete", "expected"),
    [
        (0.05, 0.001, 0.1, True, "pass"),
        (0.04996, 0.01, 0.1, True, "inconclusive"),  # Must not round up to 0.05.
        (0.08, 0.0, 0.2, True, "inconclusive"),  # An interval that touches zero is not a pass.
        (0.01, -0.02, 0.05, True, "inconclusive"),
        (0.01, -0.02, 0.0499, True, "fail"),
        (0.2, 0.1, 0.3, False, "fail"),  # Nothing passes on an incomplete pool.
        (0.01, -0.02, 0.1, False, "fail"),
    ],
)
def test_g3_outcome(delta: float, low: float, high: float, complete: bool, expected: str) -> None:
    gain = ScoreGain(delta=delta, ci_low=low, ci_high=high)
    assert g3_outcome(gain, pools_complete=complete) == expected


def test_only_a_passed_gate_can_say_pass() -> None:
    gate = dict(gate_id="G3", name="", metric_name="", measured_value=0.0, threshold="")
    assert GateResult(passed=True, **gate).outcome == "pass"
    assert GateResult(passed=False, **gate).outcome == "fail"
    assert GateResult(passed=False, outcome="inconclusive", **gate).passed is False
    with pytest.raises(ValueError, match="did not pass"):
        GateResult(passed=False, outcome="pass", **gate)


def test_hybrid_is_compared_with_the_strongest_channel_on_unrounded_scores() -> None:
    values = {"bm25": 0.50004, "dense": 0.50001, "exact_code": 0.0, "hybrid": 0.55002}
    values |= {"random": 0.1, "newest_first": 0.9}
    row = ScoredPool(
        track="track2_h9_blinded",
        pool="original",
        split="test",
        scores={m: {"ndcg_at_10": v, "recall_at_20": v, "mrr": v} for m, v in values.items()},
    )
    result = compare(
        [row] * 3, track="track2_h9_blinded", pool="original", split="test", n_boot=100, seed=42
    )
    assert result.best_channel == "bm25"
    assert result.hybrid_gain["bm25"].delta < 0.05
    # Newest first is a baseline, not a search channel, and its lead is reported as it is.
    assert result.hybrid_gain["newest_first"].delta == pytest.approx(-0.34998)


def _dated_repo(negative_days: list[int], *, initiated: date) -> SQLiteRepository:
    """Five positives on consecutive days, and one negative at each given offset."""
    repo, start = SQLiteRepository(":memory:"), date(2023, 6, 1)
    repo.init_schema()
    events = [
        _received(_events(100 + i, 1, VENT_K, "NEWPORT", "96774"), start + timedelta(days=i))[0]
        for i in range(5)
    ] + [
        _received(_events(200 + i, 1, VENT_K, "NEWPORT"), start + timedelta(days=day))[0]
        for i, day in enumerate(negative_days)
    ]
    _seed_recall(repo, "96774", [VENT_K], events, initiated=initiated)
    return repo


def test_date_matching_pairs_each_positive_within_ninety_days() -> None:
    # Day 94 is 90 days after the last positive. Day 95 is 91 after it, one too many.
    repo = _dated_repo([0, 1, 2, 94, 95, 400], initiated=date(2025, 1, 1))
    (case,) = build_dual_track_dataset(repo).track2_cases
    matched = date_matched_case(repo, case, embedding_dim=384)
    assert matched.positive_ids == {"100", "101", "102", "104"}
    assert matched.candidate_pool_ids == {*matched.positive_ids, "200", "201", "202", "203"}
    # The case itself keeps all of its positives.
    assert len(case.positive_ids) == 5


def test_date_matching_takes_the_nearest_day_then_the_lowest_number() -> None:
    # Report 100 has one other report the day before it (200) and two the day after (101, 201).
    repo = _dated_repo([-1, 1, 30, 31, 32], initiated=date(2025, 1, 1))
    (case,) = build_dual_track_dataset(repo).track2_cases
    matched = date_matched_case(repo, replace(case, positive_ids={"100"}), embedding_dim=384)
    assert matched.candidate_pool_ids == {"100", "101"}


@pytest.mark.parametrize(("pairs", "scored"), [(5, True), (4, False)])
def test_a_date_matched_pool_needs_five_pairs(pairs: int, scored: bool) -> None:
    repo = _dated_repo([*range(pairs), 400, 401, 402, 403], initiated=date(2025, 1, 1))
    retriever = HybridRetriever(repo, DeterministicHashEmbedder(dim=384))
    _, comparisons = evaluate_g3_retrieval(build_dual_track_dataset(repo), retriever, n_boot=50)
    track2 = {row.pool for row in comparisons if row.track == "track2_h9_blinded"}
    assert track2 == ({"original", "date_matched"} if scored else {"original"})


def test_an_inconclusive_g3_does_not_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _dated_repo([*range(8)], initiated=date(2025, 1, 1))
    retriever = HybridRetriever(repo, DeterministicHashEmbedder(dim=384))
    monkeypatch.setattr(ablation, "g3_outcome", lambda *_, **__: "inconclusive")
    gate, _ = evaluate_g3_retrieval(build_dual_track_dataset(repo), retriever, n_boot=50)
    assert (gate.passed, gate.outcome) == (False, "inconclusive")


@pytest.mark.parametrize(
    ("classification", "cases"), [("Class I", 1), ("Class II", 1), ("", 1), ("Class III", 0)]
)
def test_track_2_leaves_out_class_iii_recalls(classification: str, cases: int) -> None:
    repo = _dated_repo([*range(8)], initiated=date(2025, 1, 1))
    [recall] = repo.get_eval_recalls(("CBK",))
    repo.upsert_recall_events([recall.model_copy(update={"classification": classification})])
    assert len(build_dual_track_dataset(repo).track2_cases) == cases


def test_recalls_from_the_holdout_year_are_counted_but_never_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert dataset_module.HOLDOUT_FROM_YEAR == 2026
    last_open = _dated_repo([0, 1, 2, 3, 4, 5, 6, 7], initiated=date(2025, 12, 31))
    assert len(build_dual_track_dataset(last_open).track2_cases) == 1

    held = _dated_repo([0, 1, 2, 3, 4, 5, 6, 7], initiated=date(2026, 1, 1))
    monkeypatch.setattr(
        held, "get_h9_positives_for_recall", lambda **_: pytest.fail("read a held-out recall")
    )
    dataset = build_dual_track_dataset(held)
    assert (dataset.track1_cases, dataset.track2_cases) == ([], [])
    assert (dataset.total_recall_groups_scanned, dataset.reserved_recall_groups) == (0, 1)
