"""Dual-track evaluation dataset construction.

- Track 1 is prospective pre-recall retrieval: a historical simulation that only searches what
  was on file before the recall was initiated.
- Track 2 is retrospective Box-H9-blinded retrieval: it searches the whole corpus, so many of its
  positives were received on or after initiation. It does not measure pre-recall prediction.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Literal

from revamp.db.repository import Repository
from revamp.models import MaudeEventRecord, ProductCode, RecallEventRecord, SearchFilters

TrackName = Literal["track1_pre_recall", "track2_h9_blinded"]
SplitName = Literal["train", "test"]
ExclusionReason = Literal[
    "missing_initiation_date",
    "too_few_searchable_positives",
    "too_few_positives_under_recall_k_numbers",
    "no_searchable_negatives",
]
SPLITS: tuple[SplitName, ...] = ("train", "test")
TRACK_PROTOCOLS: dict[TrackName, str] = {
    "track1_pre_recall": (
        "prospective pre-recall retrieval (historical simulation, cutoff_date = initiation_date)"
    ),
    "track2_h9_blinded": "retrospective H9-blinded retrieval (cutoff_date = None)",
}
DEFAULT_EMBEDDING_DIM = 384
# Recalls initiated from this year on are a reserved holdout. No case is built from them and their
# Box H9 links are never read here, so nothing can be tuned against them by accident.
HOLDOUT_FROM_YEAR = 2026
# One quarter: long enough to find a partner for most positives. Chosen from case counts alone,
# before any ranking was scored.
DATE_MATCH_WINDOW_DAYS = 90
NEGATIVES_PER_POSITIVE = 6


@dataclass(slots=True)
class EvalQueryCase:
    """Single recall-derived retrieval evaluation query with candidate pool and ground truth.

    `cutoff_date` equals `initiation_date` on Track 1 (prospective) and is `None` on Track 2
    (retrospective). `positive_dates` holds the received date of every id in `positive_ids`.
    """

    case_id: str
    track: TrackName
    res_event_number: str
    recall_number: str
    product_code: str
    classification: str
    split: SplitName
    initiation_date: date
    cutoff_date: date | None
    k_numbers: list[str]
    canonical_oem: str
    query_text: str
    candidate_pool_ids: set[str]
    positive_ids: set[str]
    positive_dates: dict[str, date] = field(default_factory=dict)
    prevalence: float = 0.0
    dropped_positive_ids: set[str] = field(default_factory=set)


@dataclass(slots=True)
class ExcludedCase:
    """Recall kept out of a track: it has no initiation date, or its H9 positives form no pool.

    `split` is `None` only for `missing_initiation_date`, since such a recall belongs to neither.
    """

    case_id: str
    track: TrackName
    split: SplitName | None
    reason: ExclusionReason
    searchable_positive_ids: set[str]
    unsearchable_positive_ids: set[str]


@dataclass(slots=True)
class DualTrackDataset:
    """Container holding Track 1, Track 2, and summary metadata for G1/G3 evaluation."""

    track1_cases: list[EvalQueryCase]
    track2_cases: list[EvalQueryCase]
    total_recall_groups_scanned: int = 0
    reserved_recall_groups: int = 0
    min_positives_threshold: int = 5
    excluded_cases: list[ExcludedCase] = field(default_factory=list)
    # In-scope events kept out of pools only because their embedding is missing or unusable.
    unembedded_event_ids: set[str] = field(default_factory=set)
    embedding_dim: int = DEFAULT_EMBEDDING_DIM


@dataclass(frozen=True, slots=True)
class SplitOverlap:
    """What the train and test cases have in common."""

    candidate_ids: frozenset[str]
    positive_ids: frozenset[str]
    oems: frozenset[str]
    k_numbers: frozenset[str]


def cross_split_overlap(cases: Sequence[EvalQueryCase]) -> SplitOverlap:
    """Return the event ids, recall OEMs, and recall K-numbers present in both splits."""

    def shared(values: Callable[[EvalQueryCase], Iterable[str]]) -> frozenset[str]:
        train, test = ({v for c in cases if c.split == s for v in values(c)} for s in SPLITS)
        return frozenset(train & test)

    return SplitOverlap(
        candidate_ids=shared(lambda c: c.candidate_pool_ids),
        positive_ids=shared(lambda c: c.positive_ids),
        oems=shared(lambda c: {c.canonical_oem.strip().upper()} - {""}),
        k_numbers=shared(lambda c: c.k_numbers),
    )


def positive_timing_by_split(
    cases: Sequence[EvalQueryCase],
) -> dict[SplitName, dict[str, int]]:
    """Count positives received before vs. on or after their own recall's initiation date.

    Counts are per case, so an event that is a positive for two recalls counts once for each.
    """
    timing: dict[SplitName, dict[str, int]] = {}
    for split in SPLITS:
        before = 0
        on_or_after = 0
        unknown_date = 0
        for c in cases:
            if c.split != split:
                continue
            for key in c.positive_ids:
                received = c.positive_dates.get(key)
                if received is None:
                    unknown_date += 1
                elif received < c.initiation_date:
                    before += 1
                else:
                    on_or_after += 1
        entry = {
            "positives_before_initiation": before,
            "positives_on_or_after_initiation": on_or_after,
        }
        if unknown_date:
            entry["positives_unknown_date"] = unknown_date
        timing[split] = entry
    return timing


@dataclass(slots=True)
class _TrackBuild:
    cases: list[EvalQueryCase] = field(default_factory=list)
    excluded: list[ExcludedCase] = field(default_factory=list)
    unembedded_event_ids: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class ScopeEvents:
    """Events with a narrative under one search scope, split by whether dense can return them."""

    searchable: dict[str, MaudeEventRecord]
    unembedded: set[str]


@dataclass(slots=True)
class _RecallGroup:
    res_event_number: str
    primary_recall_number: str
    recall_numbers: list[str]
    classification: str
    product_code: str
    k_numbers: list[str]
    firm_fei_number: str
    canonical_oem: str
    reason_for_recall: str
    root_cause_description: str
    product_description: str
    initiation_date: date | None


def _group_recalls_by_res_event(recalls: Sequence[RecallEventRecord]) -> list[_RecallGroup]:
    by_res: dict[str, list[RecallEventRecord]] = defaultdict(list)
    for rec in recalls:
        key = rec.res_event_number.strip() or rec.recall_number.strip()
        by_res[key].append(rec)

    groups: list[_RecallGroup] = []
    for res_id in sorted(by_res.keys()):
        items = sorted(by_res[res_id], key=lambda r: r.recall_number)
        first = items[0]
        recall_nums = sorted({r.recall_number.strip().upper() for r in items if r.recall_number})
        k_nums = sorted(
            {k.strip().upper() for r in items for k in r.k_numbers if k and k.strip()}
        )
        init_dates = [
            d
            for r in items
            for d in (r.recall_initiation_date, r.event_date_initiated)
            if d is not None
        ]
        init_date = min(init_dates) if init_dates else None

        # Prefer Class I over Class II over Class III if a RES event spans classifications
        cls_rank = {"class i": 0, "class ii": 1, "class iii": 2}
        classifications = [r.classification.strip() for r in items if r.classification.strip()]
        best_cls = (
            min(classifications, key=lambda c: cls_rank.get(c.lower(), 9))
            if classifications
            else ""
        )

        reasons = [r.reason_for_recall.strip() for r in items if r.reason_for_recall.strip()]
        reason = max(reasons, key=len) if reasons else ""
        root_causes = [
            r.root_cause_description.strip() for r in items if r.root_cause_description.strip()
        ]
        root_cause = max(root_causes, key=len) if root_causes else ""
        prod_descs = [
            r.product_description.strip() for r in items if r.product_description.strip()
        ]
        prod_desc = max(prod_descs, key=len) if prod_descs else ""

        groups.append(
            _RecallGroup(
                res_event_number=res_id,
                primary_recall_number=recall_nums[0] if recall_nums else first.recall_number,
                recall_numbers=recall_nums,
                classification=best_cls,
                product_code=first.product_code.strip().upper(),
                k_numbers=k_nums,
                firm_fei_number=next(
                    (r.firm_fei_number.strip() for r in items if r.firm_fei_number.strip()), ""
                ),
                canonical_oem=next(
                    (r.canonical_oem.strip() for r in items if r.canonical_oem.strip()), ""
                ),
                reason_for_recall=reason,
                root_cause_description=root_cause,
                product_description=prod_desc,
                initiation_date=init_date,
            )
        )

    groups.sort(
        key=lambda g: (
            g.initiation_date.isoformat() if g.initiation_date else "9999-12-31",
            g.res_event_number,
        )
    )
    return groups


def _evaluation_recalls(
    repo: Repository, product_codes: Sequence[str]
) -> tuple[list[_RecallGroup], int]:
    """Return the recalls open to evaluation, and how many are held out for later."""
    groups = _group_recalls_by_res_event(repo.get_eval_recalls(product_codes=product_codes))
    usable = [
        g
        for g in groups
        if g.initiation_date is None or g.initiation_date.year < HOLDOUT_FROM_YEAR
    ]
    return usable, len(groups) - len(usable)


def recall_search_scope(
    *,
    k_numbers: Sequence[str],
    product_code: str,
    canonical_oem: str,
    as_of_date: date | None,
) -> SearchFilters:
    """Return the filters a recall is searched under.

    Pool construction and G3 retrieval must both use this scope. If they differ, pools gain
    rows that the retriever can never return.
    """
    if len(k_numbers) == 1:
        return SearchFilters(k_number=k_numbers[0], as_of_date=as_of_date)
    pcode: ProductCode | None = (
        product_code if product_code in ("FRN", "CBK", "OWB") else None  # type: ignore[assignment]
    )
    return SearchFilters(
        product_code=pcode,
        brand_or_oem=canonical_oem or None,
        as_of_date=as_of_date,
    )


def case_search_scope(case: EvalQueryCase) -> SearchFilters:
    """Return the exact search scope (without query text) that G3 applies to `case`."""
    return recall_search_scope(
        k_numbers=case.k_numbers,
        product_code=case.product_code,
        canonical_oem=case.canonical_oem,
        as_of_date=case.cutoff_date,
    )


def fetch_scope_events(
    repo: Repository, scope: SearchFilters, *, embedding_dim: int
) -> ScopeEvents:
    """Fetch every event under `scope` with no row cap.

    An event is searchable when it has a narrative and a usable embedding for it. Events without
    a narrative are left out, since no embedding is expected for them. That includes one that FDA
    redacted entirely, such as "(b)(4)", which ingestion marks by leaving its text hash empty.
    """
    total = repo.count_asof_events(scope)
    events = {
        ev.mdr_report_key: ev
        for ev in repo.get_asof_events(scope, limit=total)
        if ev.earliest_description_sha256
    }
    usable = repo.get_usable_embedding_hashes(
        [ev.earliest_description_sha256 for ev in events.values()], embedding_dim
    )
    searchable = {k: ev for k, ev in events.items() if ev.earliest_description_sha256 in usable}
    return ScopeEvents(searchable=searchable, unembedded=events.keys() - searchable.keys())


def date_matched_case(
    repo: Repository, case: EvalQueryCase, *, embedding_dim: int
) -> EvalQueryCase:
    """Pair each positive with the unused negative received nearest to it, within the window.

    A positive with no such negative is dropped, so both sides of the pool cover the same dates and
    neither age nor recency can separate them. The result may be too small to use.
    """
    received = {
        key: ev.date_received
        for key, ev in fetch_scope_events(
            repo, case_search_scope(case), embedding_dim=embedding_dim
        ).searchable.items()
    }
    unused: dict[date, list[str]] = defaultdict(list)
    for key in sorted(received.keys() - case.positive_ids, reverse=True):
        unused[received[key]].append(key)  # The first key of a day is last, where pop() takes it.
    pairs: dict[str, str] = {}
    for positive in sorted(case.positive_ids & received.keys(), key=lambda k: (received[k], k)):
        for gap in range(DATE_MATCH_WINDOW_DAYS + 1):
            days = [received[positive] + timedelta(days=days) for days in (-gap, gap)]
            if on_file := [day for day in days if unused.get(day)]:
                pairs[positive] = unused[min(on_file, key=lambda day: unused[day][-1])].pop()
                break
    return replace(
        case,
        positive_ids=set(pairs),
        candidate_pool_ids={*pairs, *pairs.values()},
        positive_dates={key: received[key] for key in pairs},
        prevalence=0.5 if pairs else 0.0,
    )


def _same_device_keys(
    searchable: dict[str, MaudeEventRecord], k_numbers: Sequence[str]
) -> set[str]:
    wanted = set(k_numbers)
    return {key for key, ev in searchable.items() if ev.pma_pmn_number.upper() in wanted}


def _case_rng(seed: int, salt: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{salt}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "little"))


def _split_for_date(init_date: date) -> SplitName:
    return "train" if init_date.year <= 2022 else "test"


def _exclude_undated(
    repo: Repository, grp: _RecallGroup, track: TrackName, *, embedding_dim: int
) -> ExcludedCase:
    """Record a recall that has no initiation date, so it has neither a split nor a cutoff.

    Its positives are counted over the whole corpus, since there is no date to cut them at. The
    count can be low: 21 CFR 806 links match on a date window, so they cannot be attributed here.
    """
    h9_keys = repo.get_h9_positives_for_recall(
        res_event_number=grp.res_event_number, recall_numbers=grp.recall_numbers
    )
    positives = _narrated(repo.fetch_events_by_keys(sorted(h9_keys)))
    scope = recall_search_scope(
        k_numbers=grp.k_numbers,
        product_code=grp.product_code,
        canonical_oem=grp.canonical_oem,
        as_of_date=None,
    )
    searchable = fetch_scope_events(repo, scope, embedding_dim=embedding_dim).searchable.keys()
    return ExcludedCase(
        case_id=f"{'t1' if track == 'track1_pre_recall' else 't2'}:{grp.res_event_number}",
        track=track,
        split=None,
        reason="missing_initiation_date",
        searchable_positive_ids=positives & searchable,
        unsearchable_positive_ids=positives - searchable,
    )


def _is_class_i_or_ii(classification: str) -> bool:
    norm = " ".join(classification.lower().split())
    return norm in ("class i", "class ii", "class 1", "class 2", "i", "ii")


def _narrated(events: dict[str, MaudeEventRecord]) -> set[str]:
    return {key for key, event in events.items() if event.earliest_description.strip()}


def _sample_negatives(
    grp: _RecallGroup,
    searchable: dict[str, MaudeEventRecord],
    positives: set[str],
    seed: int,
) -> set[str]:
    """Pick negatives for Track 2 so that positives are 5-40% of the pool where the scope allows.

    Reports on the recalled K-numbers come first. The rest of the search scope is used only when
    those cannot bring positives down to 40%. If the scope itself holds too few, prevalence stays
    above the target rather than borrowing rows that the search could never return.
    """
    fewest = math.ceil(len(positives) * 1.5)
    most = len(positives) * 19
    available = sorted(_same_device_keys(searchable, grp.k_numbers) - positives)
    if len(available) < fewest:
        available = sorted(searchable.keys() - positives)
    wanted = max(fewest, min(len(positives) * NEGATIVES_PER_POSITIVE, most))
    rng = _case_rng(seed, grp.res_event_number)
    return set(rng.sample(available, min(len(available), wanted)))


def _build_track(
    repo: Repository,
    groups: Sequence[_RecallGroup],
    track: TrackName,
    *,
    min_positives: int,
    seed: int,
    embedding_dim: int,
) -> _TrackBuild:
    """Turn each recall into a query whose correct answers are the reports naming it in Box H9.

    Track 1 searches what was on file when the recall began. Its pool is every searchable report
    in the recall's scope, narrowed to the recalled K-numbers when any match. Track 2 has no cutoff
    and takes Class I and II recalls only; its pool is the positives plus sampled negatives.

    On both tracks, positives and negatives come only from reports the search could return.
    """
    before_recall = track == "track1_pre_recall"
    prefix = "t1" if before_recall else "t2"
    build = _TrackBuild()

    for grp in groups:
        if not before_recall and grp.classification and not _is_class_i_or_ii(grp.classification):
            continue
        if grp.initiation_date is None:
            build.excluded.append(_exclude_undated(repo, grp, track, embedding_dim=embedding_dim))
            continue
        query_text = grp.reason_for_recall or grp.root_cause_description or grp.product_description
        if not query_text.strip():
            continue

        cutoff = grp.initiation_date if before_recall else None
        h9_keys = repo.get_h9_positives_for_recall(
            res_event_number=grp.res_event_number,
            recall_numbers=grp.recall_numbers,
            firm_fei_number=grp.firm_fei_number,
            initiation_date=grp.initiation_date,
        )
        # Reports flagged for leakage, or outside the cutoff, are not returned here.
        eligible = _narrated(repo.fetch_events_by_keys(sorted(h9_keys), cutoff))
        if len(eligible) < min_positives:
            continue

        scope_events = fetch_scope_events(
            repo,
            recall_search_scope(
                k_numbers=grp.k_numbers,
                product_code=grp.product_code,
                canonical_oem=grp.canonical_oem,
                as_of_date=cutoff,
            ),
            embedding_dim=embedding_dim,
        )
        build.unembedded_event_ids |= scope_events.unembedded
        searchable = scope_events.searchable
        found = eligible & searchable.keys()
        pool = set(searchable)
        if before_recall:
            pool = _same_device_keys(searchable, grp.k_numbers) or pool
        positives = found & pool

        reason: ExclusionReason | None = None
        if len(found) < min_positives:
            reason = "too_few_searchable_positives"
        elif len(positives) < min_positives:
            reason = "too_few_positives_under_recall_k_numbers"
        elif not before_recall and positives == pool:
            reason = "no_searchable_negatives"
        if reason is not None:
            build.excluded.append(
                ExcludedCase(
                    case_id=f"{prefix}:{grp.res_event_number}",
                    track=track,
                    split=_split_for_date(grp.initiation_date),
                    reason=reason,
                    searchable_positive_ids=found,
                    unsearchable_positive_ids=eligible - found,
                )
            )
            continue

        if not before_recall:
            pool = positives | _sample_negatives(grp, searchable, positives, seed)
        build.cases.append(
            EvalQueryCase(
                case_id=f"{prefix}:{grp.res_event_number}",
                track=track,
                res_event_number=grp.res_event_number,
                recall_number=grp.primary_recall_number,
                product_code=grp.product_code,
                classification=grp.classification,
                split=_split_for_date(grp.initiation_date),
                initiation_date=grp.initiation_date,
                cutoff_date=cutoff,
                k_numbers=grp.k_numbers,
                canonical_oem=grp.canonical_oem,
                query_text=query_text,
                candidate_pool_ids=pool,
                positive_ids=positives,
                positive_dates={key: searchable[key].date_received for key in positives},
                prevalence=round(len(positives) / len(pool), 4),
                dropped_positive_ids=eligible - positives,
            )
        )

    return build


def build_dual_track_dataset(
    repo: Repository,
    *,
    product_codes: Sequence[str] = ("FRN", "CBK", "OWB"),
    min_positives: int = 5,
    seed: int = 42,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
) -> DualTrackDataset:
    """Build both Track 1 (Pre-Recall) and Track 2 (Box-H9 Blinded) evaluation datasets."""
    groups, reserved = _evaluation_recalls(repo, product_codes)
    track1 = _build_track(
        repo, groups, "track1_pre_recall", min_positives=1, seed=seed, embedding_dim=embedding_dim
    )
    track2 = _build_track(
        repo,
        groups,
        "track2_h9_blinded",
        min_positives=min_positives,
        seed=seed,
        embedding_dim=embedding_dim,
    )
    return DualTrackDataset(
        track1_cases=track1.cases,
        track2_cases=track2.cases,
        total_recall_groups_scanned=len(groups),
        reserved_recall_groups=reserved,
        min_positives_threshold=min_positives,
        excluded_cases=[*track1.excluded, *track2.excluded],
        unembedded_event_ids=track1.unembedded_event_ids | track2.unembedded_event_ids,
        embedding_dim=embedding_dim,
    )
