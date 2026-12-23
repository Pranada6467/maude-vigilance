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
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from revamp.db.protocol import Repository
from revamp.models import MaudeEventRecord, ProductCode, RecallEventRecord, SearchFilters
from revamp.retrieval.hybrid import extract_device_codes
from revamp.retrieval.negation import extract_excluded_terms, tag_negations

TrackName = Literal["track1_pre_recall", "track2_h9_blinded"]
SplitName = Literal["train", "test"]
SPLITS: tuple[SplitName, ...] = ("train", "test")
TRACK_PROTOCOLS: dict[TrackName, str] = {
    "track1_pre_recall": (
        "prospective pre-recall retrieval (historical simulation, cutoff_date = initiation_date)"
    ),
    "track2_h9_blinded": "retrospective H9-blinded retrieval (cutoff_date = None)",
}
DEFAULT_EMBEDDING_DIM = 384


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
    slices: list[str] = field(default_factory=list)
    dropped_positive_ids: set[str] = field(default_factory=set)


@dataclass(slots=True)
class ExcludedCase:
    """Recall kept out of a track: it has no initiation date, or its H9 positives form no pool.

    `split` is `None` only for `missing_initiation_date`, since such a recall belongs to neither.
    """

    case_id: str
    track: TrackName
    split: SplitName | None
    reason: Literal[
        "missing_initiation_date",
        "too_few_searchable_positives",
        "too_few_positives_under_recall_k_numbers",
        "no_searchable_negatives",
    ]
    searchable_positive_ids: set[str]
    unsearchable_positive_ids: set[str]


@dataclass(slots=True)
class DualTrackDataset:
    """Container holding Track 1, Track 2, and summary metadata for G1/G3 evaluation."""

    track1_cases: list[EvalQueryCase]
    track2_cases: list[EvalQueryCase]
    total_recall_groups_scanned: int = 0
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


def tag_query_slices(query_text: str) -> list[str]:
    """Tag evaluation queries into `code_queries` vs `prose_queries` plus `negation_queries`."""
    slices: list[str] = []
    if extract_device_codes(query_text):
        slices.append("code_queries")
    else:
        slices.append("prose_queries")
    if tag_negations(query_text) or extract_excluded_terms(query_text):
        slices.append("negation_queries")
    return slices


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
    a narrative are left out, since no embedding is expected for them.
    """
    total = repo.count_asof_events(scope)
    events = {
        ev.mdr_report_key: ev
        for ev in repo.get_asof_events(scope, limit=total)
        if ev.earliest_description.strip()
    }
    usable = repo.get_usable_embedding_hashes(
        [ev.earliest_description_sha256 for ev in events.values()], embedding_dim
    )
    searchable = {k: ev for k, ev in events.items() if ev.earliest_description_sha256 in usable}
    return ScopeEvents(searchable=searchable, unembedded=events.keys() - searchable.keys())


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
    positives = {
        key
        for key, ev in repo.fetch_events_by_keys(sorted(h9_keys)).items()
        if ev.earliest_description.strip()
    }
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


def _pre_cutoff_keys(
    repo: Repository, events: dict[str, MaudeEventRecord], cutoff: date
) -> set[str]:
    """Return keys of narrated events that were already on file at `cutoff`."""
    watermark = repo.get_watermark_for_date(cutoff)
    return {
        key
        for key, ev in events.items()
        if ev.earliest_description.strip()
        and ev.date_received < cutoff
        and (
            watermark is None
            or (ev.earliest_text_key is not None and ev.earliest_text_key <= watermark)
        )
    }


def build_track1_dataset(
    repo: Repository,
    *,
    product_codes: Sequence[str] = ("FRN", "CBK", "OWB"),
    min_positives: int = 1,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
) -> list[EvalQueryCase]:
    """Build Track 1 (Prospective Pre-Recall Precursor) cases.

    For each recall with an initiation date:
    - `cutoff_date = recall_initiation_date` (fallback `event_date_initiated`)
    - Candidate pool = searchable events under the recall's scope at `as_of(cutoff)`, narrowed to
      the recall's `k_numbers` when any of them match
    - Positives = `repo.get_h9_positives_for_recall(...) ∩ candidate_pool`
    - Query = `recall.reason_for_recall`
    """
    return _build_track1(
        repo,
        product_codes=product_codes,
        min_positives=min_positives,
        embedding_dim=embedding_dim,
    ).cases


def _build_track1(
    repo: Repository,
    *,
    product_codes: Sequence[str],
    min_positives: int,
    embedding_dim: int,
) -> _TrackBuild:
    recalls = repo.get_eval_recalls(product_codes=product_codes)
    groups = _group_recalls_by_res_event(recalls)
    build = _TrackBuild()

    for grp in groups:
        if grp.initiation_date is None:
            build.excluded.append(
                _exclude_undated(repo, grp, "track1_pre_recall", embedding_dim=embedding_dim)
            )
            continue
        query_text = grp.reason_for_recall or grp.root_cause_description or grp.product_description
        if not query_text.strip():
            continue

        h9_all = repo.get_h9_positives_for_recall(
            res_event_number=grp.res_event_number,
            recall_numbers=grp.recall_numbers,
            firm_fei_number=grp.firm_fei_number,
            initiation_date=grp.initiation_date,
        )
        all_pre_recall_pos_ids = _pre_cutoff_keys(
            repo, repo.fetch_events_by_keys(sorted(h9_all)), grp.initiation_date
        )
        if len(all_pre_recall_pos_ids) < min_positives:
            continue

        scope_events = fetch_scope_events(
            repo,
            recall_search_scope(
                k_numbers=grp.k_numbers,
                product_code=grp.product_code,
                canonical_oem=grp.canonical_oem,
                as_of_date=grp.initiation_date,
            ),
            embedding_dim=embedding_dim,
        )
        build.unembedded_event_ids |= scope_events.unembedded
        searchable = scope_events.searchable
        pool_ids = _same_device_keys(searchable, grp.k_numbers) or set(searchable)
        positives = all_pre_recall_pos_ids & pool_ids
        if len(positives) < min_positives:
            searchable_pos_ids = all_pre_recall_pos_ids & searchable.keys()
            build.excluded.append(
                ExcludedCase(
                    case_id=f"t1:{grp.res_event_number}",
                    track="track1_pre_recall",
                    split=_split_for_date(grp.initiation_date),
                    reason=(
                        "too_few_searchable_positives"
                        if len(searchable_pos_ids) < min_positives
                        else "too_few_positives_under_recall_k_numbers"
                    ),
                    searchable_positive_ids=searchable_pos_ids,
                    unsearchable_positive_ids=all_pre_recall_pos_ids - searchable_pos_ids,
                )
            )
            continue

        prevalence = len(positives) / len(pool_ids)
        pos_dates = {k: searchable[k].date_received for k in positives}

        build.cases.append(
            EvalQueryCase(
                case_id=f"t1:{grp.res_event_number}",
                track="track1_pre_recall",
                res_event_number=grp.res_event_number,
                recall_number=grp.primary_recall_number,
                product_code=grp.product_code,
                classification=grp.classification,
                split=_split_for_date(grp.initiation_date),
                initiation_date=grp.initiation_date,
                cutoff_date=grp.initiation_date,
                k_numbers=grp.k_numbers,
                canonical_oem=grp.canonical_oem,
                query_text=query_text,
                candidate_pool_ids=pool_ids,
                positive_ids=positives,
                positive_dates=pos_dates,
                prevalence=round(prevalence, 4),
                slices=tag_query_slices(query_text),
                dropped_positive_ids=all_pre_recall_pos_ids - positives,
            )
        )

    return build


def build_track2_dataset(
    repo: Repository,
    *,
    product_codes: Sequence[str] = ("FRN", "CBK", "OWB"),
    min_positives: int = 5,
    seed: int = 42,
    target_neg_ratio: int = 6,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
) -> list[EvalQueryCase]:
    """Build Track 2 (Retrospective Box-H9 Blinded Failure-Mode Retrieval) cases.

    There is no date cutoff, so positives may have been received after the recall began.

    Selects dated Class I/II recalls with >= `min_positives` clean Box-H9 positives, splits into
    `train` (<=2022) and `test` (>=2023) by initiation year, and builds stratified
    same-device candidate pools targeting 5–40% positive prevalence via deterministic seeded
    negative sampling.

    Positives and negatives both come only from the recall's search scope. If the scope holds too
    few negatives, prevalence is allowed to exceed the target instead of borrowing rows the
    retriever cannot return.
    """
    return _build_track2(
        repo,
        product_codes=product_codes,
        min_positives=min_positives,
        seed=seed,
        target_neg_ratio=target_neg_ratio,
        embedding_dim=embedding_dim,
    ).cases


def _build_track2(
    repo: Repository,
    *,
    product_codes: Sequence[str],
    min_positives: int,
    seed: int,
    embedding_dim: int,
    target_neg_ratio: int = 6,
) -> _TrackBuild:
    recalls = repo.get_eval_recalls(product_codes=product_codes)
    groups = _group_recalls_by_res_event(recalls)
    build = _TrackBuild()

    for grp in groups:
        if grp.classification and not _is_class_i_or_ii(grp.classification):
            continue
        if grp.initiation_date is None:
            build.excluded.append(
                _exclude_undated(repo, grp, "track2_h9_blinded", embedding_dim=embedding_dim)
            )
            continue
        query_text = grp.reason_for_recall or grp.root_cause_description or grp.product_description
        if not query_text.strip():
            continue

        h9_all = repo.get_h9_positives_for_recall(
            res_event_number=grp.res_event_number,
            recall_numbers=grp.recall_numbers,
            firm_fei_number=grp.firm_fei_number,
            initiation_date=grp.initiation_date,
        )
        if len(h9_all) < min_positives:
            continue

        # Only clean (non-leakage-flagged) earliest-description events are eligible
        clean_pos_map = repo.fetch_events_by_keys(sorted(h9_all))
        all_clean_pos_ids = {
            k for k, ev in clean_pos_map.items() if ev.earliest_description.strip()
        }
        if len(all_clean_pos_ids) < min_positives:
            continue

        scope_events = fetch_scope_events(
            repo,
            recall_search_scope(
                k_numbers=grp.k_numbers,
                product_code=grp.product_code,
                canonical_oem=grp.canonical_oem,
                as_of_date=None,
            ),
            embedding_dim=embedding_dim,
        )
        build.unembedded_event_ids |= scope_events.unembedded
        searchable = scope_events.searchable
        clean_pos_ids = all_clean_pos_ids & searchable.keys()
        unsearchable_pos_ids = all_clean_pos_ids - clean_pos_ids
        too_few_positives = len(clean_pos_ids) < min_positives
        if too_few_positives or len(clean_pos_ids) == len(searchable):
            build.excluded.append(
                ExcludedCase(
                    case_id=f"t2:{grp.res_event_number}",
                    track="track2_h9_blinded",
                    split=_split_for_date(grp.initiation_date),
                    reason=(
                        "too_few_searchable_positives"
                        if too_few_positives
                        else "no_searchable_negatives"
                    ),
                    searchable_positive_ids=clean_pos_ids,
                    unsearchable_positive_ids=unsearchable_pos_ids,
                )
            )
            continue

        # Prefer same-K-number negatives; widen to the rest of the search scope only when they
        # cannot bring prevalence down to 40%.
        p_count = len(clean_pos_ids)
        min_neg_for_40pct = math.ceil(p_count * 1.5)
        max_neg_for_5pct = math.floor(p_count * 19.0)
        available_negatives = sorted(
            _same_device_keys(searchable, grp.k_numbers) - clean_pos_ids
        )
        if len(available_negatives) < min_neg_for_40pct:
            available_negatives = sorted(searchable.keys() - clean_pos_ids)

        desired_neg = max(min_neg_for_40pct, min(p_count * target_neg_ratio, max_neg_for_5pct))
        n_neg = min(len(available_negatives), desired_neg)
        rng = _case_rng(seed, grp.res_event_number)
        sampled_neg = set(rng.sample(available_negatives, n_neg))

        pool_ids = clean_pos_ids | sampled_neg
        prevalence = len(clean_pos_ids) / len(pool_ids)
        pos_dates = {k: clean_pos_map[k].date_received for k in clean_pos_ids}

        build.cases.append(
            EvalQueryCase(
                case_id=f"t2:{grp.res_event_number}",
                track="track2_h9_blinded",
                res_event_number=grp.res_event_number,
                recall_number=grp.primary_recall_number,
                product_code=grp.product_code,
                classification=grp.classification,
                split=_split_for_date(grp.initiation_date),
                initiation_date=grp.initiation_date,
                cutoff_date=None,
                k_numbers=grp.k_numbers,
                canonical_oem=grp.canonical_oem,
                query_text=query_text,
                candidate_pool_ids=pool_ids,
                positive_ids=clean_pos_ids,
                positive_dates=pos_dates,
                prevalence=round(prevalence, 4),
                slices=tag_query_slices(query_text),
                dropped_positive_ids=unsearchable_pos_ids,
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
    recalls = repo.get_eval_recalls(product_codes=product_codes)
    total_groups = len(_group_recalls_by_res_event(recalls))
    track1 = _build_track1(
        repo, product_codes=product_codes, min_positives=1, embedding_dim=embedding_dim
    )
    track2 = _build_track2(
        repo,
        product_codes=product_codes,
        min_positives=min_positives,
        seed=seed,
        embedding_dim=embedding_dim,
    )
    return DualTrackDataset(
        track1_cases=track1.cases,
        track2_cases=track2.cases,
        total_recall_groups_scanned=total_groups,
        min_positives_threshold=min_positives,
        excluded_cases=[*track1.excluded, *track2.excluded],
        unembedded_event_ids=track1.unembedded_event_ids | track2.unembedded_event_ids,
        embedding_dim=embedding_dim,
    )
