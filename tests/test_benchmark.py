"""Rules of the search benchmark in docs/BENCHMARK.md, which make its answer worth trusting."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_benchmark import (  # noqa: E402
    SEEN_RECALLS,
    TEST_APP,
    TEST_OTHER,
    Report,
    build_case,
    drop_shared,
    split_of,
)
from fetch_benchmark_data import in_period  # noqa: E402

RECALL = {"id": "R1", "firm": "ACME", "query": "The battery fails."}


def _report(key: str, day: int, recalls: tuple[str, ...] = (), text: str = "") -> Report:
    return Report(key, "K1", day, text or f"text {key}", frozenset(recalls), "part")


def _pool() -> tuple[list[Report], list[Report]]:
    """Five linked reports 100 days apart, with four others within two days of each."""
    linked = [_report(f"P{i}", 100 * i, ("R1",)) for i in range(5)]
    others = [_report(f"N{i}{d}", 100 * i + d) for i in range(5) for d in (-2, -1, 1, 2)]
    return linked, others


def test_each_correct_report_gets_four_others_received_close_to_it() -> None:
    linked, others = _pool()
    case = build_case(RECALL, linked, {"K1": [*linked, *others]})
    assert case is not None
    assert (len(case["positives"]), len(case["negatives"])) == (5, 20)
    far = [replace(r, received=r.received + 50) for r in others]
    assert build_case(RECALL, linked, {"K1": [*linked, *far]}) is None


def test_a_report_linked_to_the_recall_is_never_a_wrong_answer() -> None:
    linked, others = _pool()
    named = [replace(r, recalls=frozenset({"R1"})) for r in others]
    assert build_case(RECALL, linked, {"K1": [*linked, *named]}) is None


def test_the_same_narrative_is_not_used_twice() -> None:
    linked, others = _pool()
    copies = [_report(r.key, r.received, text="same") for r in others]
    assert build_case(RECALL, linked, {"K1": [*linked, *copies]}) is None
    alike = [_report(r.key, r.received, ("R1",), "same") for r in linked]
    assert build_case(RECALL, alike, {"K1": [*alike, *others]}) is None


def test_exempt_does_not_mean_the_same_device() -> None:
    linked, others = (
        [replace(report, k_number="EXEMPT") for report in reports] for reports in _pool()
    )
    assert build_case(RECALL, linked, {"EXEMPT": [*linked, *others]}) is None


def test_a_fresh_recall_that_shares_a_correct_report_is_dropped() -> None:
    old = {"split": "development", "positives": ["A", "B"]}
    shared = {"split": TEST_APP, "positives": ["B", "C"]}
    fresh = {"split": TEST_APP, "positives": ["C", "D"]}
    assert drop_shared([old, shared, fresh]) == [old, fresh]


def test_recalls_seen_before_never_enter_the_fresh_test() -> None:
    for seen in SEEN_RECALLS:
        assert split_of({"id": seen, "firm": "ACME"}, {"FRN"}) == "development"
    assert split_of({"id": "R1", "firm": "ACME"}, {"FRN"}) == TEST_APP
    assert split_of({"id": "R1", "firm": "ACME"}, {"MEA"}) == "development"


def test_recalls_of_the_holdout_year_are_dropped_while_reading() -> None:
    assert in_period({"event_date_initiated": "2025-12-31"})
    assert not in_period({"event_date_initiated": "2026-01-01"})


def test_the_published_case_list_keeps_the_splits_apart() -> None:
    cases = json.loads((ROOT / "docs/benchmark-cases.json").read_text(encoding="utf-8"))
    splits = Counter(case["split"] for case in cases)
    assert splits == {"development": 74, TEST_APP: 20, TEST_OTHER: 66}
    fresh = [case for case in cases if case["split"] != "development"]
    assert not SEEN_RECALLS & {case["id"] for case in fresh}
    used = {
        key for case in cases if case["split"] == "development" for key in case["positives"]
    }
    assert not used & {key for case in fresh for key in case["positives"]}
    for case in cases:
        assert not set(case["positives"]) & set(case["negatives"])
        assert len(case["negatives"]) == 4 * len(case["positives"])
