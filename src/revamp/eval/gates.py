"""Formal evaluation gates G0–G4 (Leakage, Pool Integrity, Masked OEM, Hybrid RRF, G4 Spans)."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from statistics import fmean, median
from typing import Any

import numpy as np

from revamp.db.protocol import Repository
from revamp.db.sqlite_store import SQLiteRepository
from revamp.eval.dataset import (
    TRACK_PROTOCOLS,
    DualTrackDataset,
    EvalQueryCase,
    SplitOverlap,
    case_search_scope,
    cross_split_overlap,
    fetch_scope_events,
    positive_timing_by_split,
)
from revamp.eval.metrics import mrr, ndcg_at_k, paired_bootstrap_ci, recall_at_k
from revamp.eval.oem_diagnostics import name_only_diagnostics
from revamp.ingest.entity_resolution import canonicalize_oem_name, resolve_oem_for_event
from revamp.ingest.leakage import LEAKAGE_PATTERNS
from revamp.ingest.maude import extract_filed_oem_fields
from revamp.llm.cluster_labeler import ClusterLabeler
from revamp.llm.span_verifier import verify_cluster_quotes
from revamp.models import (
    EvalRecallScore,
    EvalTrackResult,
    FailureCluster,
    GateResult,
    MaudeEventRecord,
    MaudeIngestBundle,
    ProductCode,
    QuarantinedMaudeMetadata,
    SearchFilters,
    WatermarkRecord,
)
from revamp.retrieval.clusters import build_failure_clusters
from revamp.retrieval.hybrid import HybridRetriever

ABLATION_MODES: tuple[str, ...] = (
    "bm25",
    "exact_code",
    "dense",
    "bm25_dense",
    "hybrid",
    "hybrid_rerank",
)
SINGLE_CHANNEL_MODES: tuple[str, ...] = ("bm25", "exact_code", "dense")
HYBRID_CANDIDATE_MODES: tuple[str, ...] = ("hybrid", "hybrid_rerank")
# G3 judges the shipped default. Taking the better hybrid on the gate split would be selection
# on test, so `hybrid_rerank` is reported but can never satisfy the gate.
G3_PRIMARY_HYBRID_MODE = "hybrid"
# Dense scores every embedded event, so these modes must return every pool row.
FULL_COVERAGE_MODES = frozenset({"dense", "bm25_dense", "hybrid", "hybrid_rerank"})


def scan_text_for_leakage(text: str) -> list[str]:
    """Return names of any leakage patterns matched inside `text`."""
    if not text:
        return []
    return [name for name, pat in LEAKAGE_PATTERNS.items() if pat.search(text)]


def run_g0_live_canary() -> tuple[bool, dict[str, Any]]:
    """Run an isolated live leakage & temporal-watermark canary test against fresh SQLite."""
    canary_repo = SQLiteRepository(":memory:")
    try:
        canary_repo.init_schema()
        cutoff = date(2023, 6, 1)
        canary_repo.upsert_watermarks(
            [
                WatermarkRecord(
                    date_received=cutoff,
                    min_mdr_text_key=48000,
                    median_min_key=50000,
                    max_mdr_text_key=52000,
                    sample_count=100,
                )
            ]
        )

        def _bundle(
            key: str,
            dt: date,
            text_key: int,
            desc: str,
            *,
            leakage_flagged: bool = False,
            quarantined: QuarantinedMaudeMetadata | None = None,
        ) -> MaudeIngestBundle:
            sha = hashlib.sha256(desc.encode("utf-8")).hexdigest()
            ev = MaudeEventRecord(
                mdr_report_key=key,
                report_number=f"RPT-{key}",
                date_received=dt,
                event_type="Malfunction",
                product_code="FRN",
                pma_pmn_number="K182041",
                canonical_oem="CareFusion",
                brand_name="Alaris",
                model_number="8100",
                earliest_text_key=text_key,
                earliest_description=desc,
                earliest_description_sha256=sha,
                extracted_codes=["8100"],
                product_problems=["Battery Problem"],
                leakage_flagged=leakage_flagged,
                content_sha256=sha,
                quarantined=quarantined,
            )
            return MaudeIngestBundle(event=ev, raw_json={"mdr_report_key": key})

        canary_repo.upsert_maude_batch(
            [
                _bundle(
                    "CANARY_CLEAN",
                    date(2023, 5, 1),
                    40000,
                    "Infusion pump 8100 displayed CANARYCLEANBASE001 low battery warning.",
                ),
                _bundle(
                    "CANARY_POST_CUTOFF",
                    date(2023, 6, 15),
                    60000,
                    "Infusion pump 8100 displayed CANARYPOSTCUTOFF991 after recall date.",
                ),
                _bundle(
                    "CANARY_WATERMARK_BREACH",
                    date(2023, 5, 15),
                    65000,
                    "Infusion pump 8100 backfilled text CANARYWATERMARK992 beyond watermark.",
                ),
                _bundle(
                    "CANARY_RECALL_TAGGED",
                    date(2023, 4, 10),
                    35000,
                    "Infusion pump 8100 returned under Class I recall Z-9999-2023 CANARYLEAK993.",
                    leakage_flagged=True,
                    quarantined=QuarantinedMaudeMetadata(
                        removal_correction_number="Z-9999-2023",
                        remedial_action=["Recall"],
                        date_changed=date(2023, 7, 1),
                    ),
                ),
            ]
        )

        asof_events = canary_repo.get_asof_events(
            SearchFilters(product_code="FRN", as_of_date=cutoff, limit=50)
        )
        asof_keys = [e.mdr_report_key for e in asof_events]
        quarantined_exposed = any(e.quarantined is not None for e in asof_events)

        bm25_post = canary_repo.search_bm25(
            SearchFilters(query_text="CANARYPOSTCUTOFF991", as_of_date=cutoff)
        )
        bm25_wm = canary_repo.search_bm25(
            SearchFilters(query_text="CANARYWATERMARK992", as_of_date=cutoff)
        )
        bm25_leak = canary_repo.search_bm25(
            SearchFilters(query_text="CANARYLEAK993", as_of_date=cutoff)
        )
        bm25_clean = canary_repo.search_bm25(
            SearchFilters(query_text="CANARYCLEANBASE001", as_of_date=cutoff)
        )

        checks = {
            "only_clean_in_asof": asof_keys == ["CANARY_CLEAN"],
            "quarantined_stripped": not quarantined_exposed,
            "bm25_post_cutoff_zero": len(bm25_post) == 0,
            "bm25_watermark_breach_zero": len(bm25_wm) == 0,
            "bm25_leakage_flagged_zero": len(bm25_leak) == 0,
            "bm25_clean_found": [k for k, _ in bm25_clean] == ["CANARY_CLEAN"],
        }
        return all(checks.values()), checks
    finally:
        canary_repo.close()


def evaluate_g0_zero_leakage(
    repo: Repository,
    *,
    sample_limit: int | None = None,
) -> GateResult:
    """Gate G0: Zero leakage tokens in every indexed text + live temporal/quarantine canary.

    Fails if the default full scan reads fewer texts than the database reports as indexed. Passing
    `sample_limit` scans a prefix instead, which the details report as a partial scan.
    """
    indexed_rows, quarantined_rows = repo.count_events_by_quarantine()
    texts = repo.get_indexed_texts(limit=sample_limit)
    leaked_examples: list[dict[str, Any]] = []
    for key, text in texts:
        matched = scan_text_for_leakage(text)
        if matched:
            leaked_examples.append({"mdr_report_key": key, "patterns": matched})

    canary_ok, canary_checks = run_g0_live_canary()
    canary_failures = sum(1 for ok in canary_checks.values() if not ok)
    total_violations = len(leaked_examples) + canary_failures
    full_scan_requested = sample_limit is None
    scan_incomplete = full_scan_requested and len(texts) < indexed_rows

    return GateResult(
        gate_id="G0",
        name="Zero Leakage & Temporal Watermark Canary",
        passed=total_violations == 0 and not scan_incomplete,
        metric_name="leakage_violations",
        measured_value=float(total_violations),
        threshold="== 0, all indexed texts scanned" if full_scan_requested else "== 0 (sample)",
        details={
            "scanned_rows": len(texts),
            "total_rows": indexed_rows,
            "quarantined_rows": quarantined_rows,
            "full_scan_requested": full_scan_requested,
            "indexed_leakage_hits": len(leaked_examples),
            "sample_violations": leaked_examples[:10],
            "canary_passed": canary_ok,
            "canary_checks": canary_checks,
        },
    )


@dataclass(frozen=True, slots=True)
class PoolAudit:
    """What the retriever can actually reach of one case's pool under the case's search scope."""

    case_id: str
    searchable_events: int
    eligible_candidates: int
    eligible_positives: int
    inaccessible_candidates: tuple[str, ...]
    inaccessible_positives: tuple[str, ...]
    unembedded_events: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        """At least one positive, and nothing in the pool the retriever cannot reach."""
        return (
            self.eligible_positives > 0
            and not self.inaccessible_candidates
            and not self.inaccessible_positives
        )

    @property
    def attainable_recall(self) -> float:
        total = self.eligible_positives + len(self.inaccessible_positives)
        return self.eligible_positives / total if total else 0.0

    @property
    def prevalence(self) -> float:
        """Positive share of the pool after dropping rows outside the search scope."""
        if not self.eligible_candidates:
            return 0.0
        return self.eligible_positives / self.eligible_candidates


def audit_case_pool(repo: Repository, case: EvalQueryCase, *, embedding_dim: int) -> PoolAudit:
    """Re-query the case's search scope and compare its pool and positives against the result."""
    scope = fetch_scope_events(
        repo, case_search_scope(case), embedding_dim=embedding_dim
    )
    searchable = scope.searchable.keys()
    eligible = case.candidate_pool_ids & searchable
    return PoolAudit(
        case_id=case.case_id,
        searchable_events=len(searchable),
        eligible_candidates=len(eligible),
        eligible_positives=len(case.positive_ids & eligible),
        inaccessible_candidates=tuple(sorted(case.candidate_pool_ids - searchable)),
        inaccessible_positives=tuple(sorted(case.positive_ids - eligible)),
        unembedded_events=tuple(sorted(scope.unembedded)),
    )


def _audit_pools(
    repo: Repository, dataset: DualTrackDataset, cases: Sequence[EvalQueryCase]
) -> list[PoolAudit]:
    return [audit_case_pool(repo, c, embedding_dim=dataset.embedding_dim) for c in cases]


def _invalid_pool_details(audits: Sequence[PoolAudit]) -> list[dict[str, Any]]:
    return [
        {
            "case_id": a.case_id,
            "searchable_positives": a.eligible_positives,
            "inaccessible_candidates": len(a.inaccessible_candidates),
            "inaccessible_positives": len(a.inaccessible_positives),
            "attainable_recall": round(a.attainable_recall, 4),
        }
        for a in audits
        if not a.valid
    ]


def _pool_summaries(
    cases: Sequence[EvalQueryCase], audits: Sequence[PoolAudit]
) -> list[dict[str, Any]]:
    return [
        {
            "case_id": c.case_id,
            "split": c.split,
            "searchable_events": a.searchable_events,
            "candidates": a.eligible_candidates,
            "positives": a.eligible_positives,
            "prevalence": round(a.prevalence, 4),
            "dropped_positives": len(c.dropped_positive_ids),
        }
        for c, a in zip(cases, audits, strict=True)
    ]


def _overlap_details(overlap: SplitOverlap) -> dict[str, Any]:
    return {
        "cross_split_shared_candidates": len(overlap.candidate_ids),
        "cross_split_shared_positives": len(overlap.positive_ids),
        "cross_split_shared_oems": sorted(overlap.oems),
        "cross_split_shared_k_numbers": sorted(overlap.k_numbers),
    }


def evaluate_g1_dataset_integrity(
    dataset: DualTrackDataset,
    repo: Repository,
    *,
    min_prevalence: float = 0.05,
    max_prevalence: float = 0.60,
) -> GateResult:
    """Gate G1: Searchable pools, Track 2 prevalence within 5%–60%, no positive in both splits.

    Prevalence and positive counts are measured after dropping pool rows the retriever cannot
    return, so those rows never dilute them. A row is searchable when it is inside the case's
    search scope and has a usable embedding. Any in-scope event left out of pool construction for
    lack of an embedding also fails the gate, since it can silently change or remove a case.

    An event that is a positive in both train and test fails the gate, including when the two
    cases are on different tracks. Shared candidates, OEMs, and K-numbers are reported only.
    """
    t1_count = len(dataset.track1_cases)
    t2_cases = dataset.track2_cases
    t2_count = len(t2_cases)
    t2_train = sum(1 for c in t2_cases if c.split == "train")
    t2_test = sum(1 for c in t2_cases if c.split == "test")

    t1_audits = _audit_pools(repo, dataset, dataset.track1_cases)
    t2_audits = _audit_pools(repo, dataset, t2_cases)
    invalid_pools = _invalid_pool_details([*t1_audits, *t2_audits])

    prevalences = [a.prevalence for a in t2_audits]
    out_of_band = [
        a.case_id for a in t2_audits if not (min_prevalence <= a.prevalence <= max_prevalence)
    ]
    under_min_pos = [
        a.case_id
        for a in t2_audits
        if a.eligible_positives < dataset.min_positives_threshold
    ]

    invalid = {*out_of_band, *under_min_pos, *(a.case_id for a in t2_audits if not a.valid)}
    valid_ratio = ((t2_count - len(invalid)) / t2_count) if t2_count > 0 else 0.0
    unembedded = set(dataset.unembedded_event_ids) | {
        k for a in [*t1_audits, *t2_audits] for k in a.unembedded_events
    }
    overlap = cross_split_overlap([*dataset.track1_cases, *t2_cases])
    passed = (
        t2_count >= 1
        and not invalid
        and not invalid_pools
        and not unembedded
        and not overlap.positive_ids
    )

    corpus_scope = "full_corpus" if t2_count >= 10 else "dev_slice"
    return GateResult(
        gate_id="G1",
        name="Eval Pool Integrity & Prevalence",
        passed=passed,
        metric_name="valid_track2_pool_ratio",
        measured_value=round(valid_ratio, 4),
        threshold=(
            f"== 1.0 (searchable prevalence in [{min_prevalence:.2f}, {max_prevalence:.2f}], "
            ">= 1 pool), 0 invalid pools, 0 unembedded events, 0 cross-split shared positives"
        ),
        details={
            "corpus_scope": corpus_scope,
            "recall_groups_scanned": dataset.total_recall_groups_scanned,
            "track1_cases": t1_count,
            "track2_cases": t2_count,
            "track2_train": t2_train,
            "track2_test": t2_test,
            "min_positives_threshold": dataset.min_positives_threshold,
            "min_prevalence": round(min(prevalences), 4) if prevalences else 0.0,
            "max_prevalence": round(max(prevalences), 4) if prevalences else 0.0,
            "mean_prevalence": (
                round(sum(prevalences) / len(prevalences), 4) if prevalences else 0.0
            ),
            "out_of_band_pools": out_of_band,
            "under_min_positive_pools": under_min_pos,
            "invalid_pools": invalid_pools,
            "unembedded_events": len(unembedded),
            "sample_unembedded_events": sorted(unembedded)[:10],
            **_overlap_details(overlap),
            "sample_cross_split_shared_positives": sorted(overlap.positive_ids)[:10],
            "track_diagnostics": {
                track: {
                    "protocol": TRACK_PROTOCOLS[track],
                    **_overlap_details(cross_split_overlap(cases)),
                    "positive_timing": positive_timing_by_split(cases),
                }
                for track, cases in (
                    ("track1_pre_recall", dataset.track1_cases),
                    ("track2_h9_blinded", t2_cases),
                )
            },
            "undated_recalls_excluded": len(
                {
                    x.case_id.partition(":")[2]
                    for x in dataset.excluded_cases
                    if x.reason == "missing_initiation_date"
                }
            ),
            "track1_pools": _pool_summaries(dataset.track1_cases, t1_audits),
            "track2_pools": _pool_summaries(t2_cases, t2_audits),
            "excluded_recalls": [
                {
                    "case_id": x.case_id,
                    "track": x.track,
                    "split": x.split,
                    "reason": x.reason,
                    "searchable_positives": len(x.searchable_positive_ids),
                    "unsearchable_positives": len(x.unsearchable_positive_ids),
                }
                for x in dataset.excluded_cases
            ],
        },
    )


def resolve_oem_name_masked(raw_manufacturer: str) -> str:
    """Resolve an OEM through the production resolver with the K-number path disabled."""
    return resolve_oem_for_event("", raw_manufacturer, k_lookup=None).canonical_oem


def _normalize_oem_label(label: str) -> str:
    return " ".join(label.lower().split())


def _oem_referential_consistency(repo: Repository) -> dict[str, Any]:
    """Check that stored event OEMs still equal the OEM of the clearance they were copied from."""
    pairs = repo.get_oem_resolution_pairs()
    mismatches = [
        {"k_number": k_num, "maude_oem": maude_oem, "fda_510k_oem": fda_oem}
        for k_num, maude_oem, fda_oem in pairs
        if _normalize_oem_label(maude_oem) != _normalize_oem_label(fda_oem)
    ]
    n = len(pairs)
    matches = n - len(mismatches)
    return {
        "description": (
            "Invariant, not accuracy: ingestion copies the event OEM from the K-number-matched "
            "clearance, so this is 1.0 by construction unless stored rows drift."
        ),
        "passed": n > 0 and not mismatches,
        "pair_count": n,
        "exact_matches": matches,
        "match_rate": round(matches / n, 4) if n else 0.0,
        "sample_mismatches": mismatches[:10],
    }


def evaluate_g2_oem_resolution(
    repo: Repository,
    *,
    accuracy_threshold: float = 0.98,
    coverage_threshold: float = 0.95,
    resolver: Callable[[str], str] = resolve_oem_name_masked,
) -> GateResult:
    """Gate G2: K-number-masked OEM resolution from the raw MAUDE manufacturer name.

    `resolver` receives only the raw manufacturer string, so no K-number can reach it. The
    K-number is used on the reference side only, to look up the 510(k) applicant's OEM.

    The manufacturer name, the K-number, and the set of rows all come from each report's first
    raw filing and never from `maude_events`. Editing a stored event (K-number, product code,
    manufacturer) or re-ingesting a changed report therefore cannot move a row out of the
    denominator or swap its label.

    - Coverage: filings where the resolver returned a name / all filings.
    - Accuracy: correct / resolved filings that have a K-number. A name the resolver merely
      passes through (`ST PAUL`) counts as resolved, and is wrong if it disagrees. A filed
      K-number with no clearance in the repository is also counted as wrong.

    The reference is the clearance applicant after `canonicalize_oem_name`, which the default
    resolver also uses. A bad filed K-number or raw name therefore shows up as a mismatch, but
    an error in a shared alias rule that affects both names equally does not.
    """
    consistency = _oem_referential_consistency(repo)
    filings = repo.get_first_maude_filings()
    references = repo.get_510k_oem_references()

    resolved_rows = 0
    eligible_rows = 0
    missing_reference_rows = 0
    scored_rows = 0
    correct_rows = 0
    mismatches: Counter[tuple[str, str, str, str]] = Counter()
    examples: dict[tuple[str, str, str, str], tuple[str, str]] = {}
    name_rows: list[tuple[str, str, bool]] = []
    stale_references: dict[str, dict[str, str]] = {}
    recomputed_correct_rows = 0

    for mdr_key, filing in filings:
        raw_name, k_num = extract_filed_oem_fields(filing)
        predicted = resolver(raw_name).strip()
        resolved_rows += bool(predicted)
        if not k_num:
            continue
        eligible_rows += 1
        applicant, reference = references.get(k_num, ("", ""))
        missing_reference_rows += not reference.strip()
        if not predicted:
            continue
        scored_rows += 1
        predicted_label = _normalize_oem_label(predicted)
        reference_label = _normalize_oem_label(reference)
        current_reference = canonicalize_oem_name(applicant)
        current_label = _normalize_oem_label(current_reference)
        if current_label != reference_label:
            stale_references[k_num] = {
                "k_number": k_num,
                "fda_applicant": applicant,
                "stored_oem": reference,
                "recomputed_oem": current_reference,
            }
        recomputed_correct_rows += bool(current_label) and predicted_label == current_label
        correct = bool(reference_label) and predicted_label == reference_label
        name_rows.append((raw_name, reference_label, correct))
        if correct:
            correct_rows += 1
            continue
        key = (raw_name, predicted, reference, applicant)
        mismatches[key] += 1
        examples.setdefault(key, (mdr_key, k_num))

    event_rows = len(filings)
    accuracy = correct_rows / scored_rows if scored_rows else 0.0
    coverage = resolved_rows / event_rows if event_rows else 0.0
    passed = (
        accuracy >= accuracy_threshold
        and coverage >= coverage_threshold
        and consistency["passed"]
    )

    mismatch_rows = [
        {
            "raw_manufacturer": key[0],
            "predicted_oem": key[1],
            "reference_oem": key[2],
            "fda_applicant": key[3],
            "example_mdr_report_key": examples[key][0],
            "example_filed_k_number": examples[key][1],
            "rows": count,
        }
        for key, count in mismatches.most_common()
    ]
    details: dict[str, Any] = {
        "masked_accuracy": round(accuracy, 4),
        "masked_coverage": round(coverage, 4),
        "event_rows": event_rows,
        "resolved_rows": resolved_rows,
        "eligible_rows": eligible_rows,
        "missing_reference_rows": missing_reference_rows,
        "scored_rows": scored_rows,
        "correct_rows": correct_rows,
        "mismatched_rows": scored_rows - correct_rows,
        "sample_mismatches": mismatch_rows[:10],
        "mismatches": mismatch_rows,
        # Diagnostics only: `passed` still uses the stored reference.
        "stale_reference_k_numbers": len(stale_references),
        "sample_stale_references": [stale_references[k] for k in sorted(stale_references)[:10]],
        "recomputed_reference_accuracy": (
            round(recomputed_correct_rows / scored_rows, 4) if scored_rows else 0.0
        ),
        **name_only_diagnostics(name_rows),
        "referential_consistency": consistency,
    }
    if scored_rows == 0:
        details["reason"] = "No resolved MAUDE rows with a filed 510(k) K-number found."

    return GateResult(
        gate_id="G2",
        name="K-Number-Masked OEM Name Resolution",
        passed=passed,
        metric_name="masked_oem_accuracy",
        measured_value=round(accuracy, 4),
        threshold=(
            f"accuracy >= {accuracy_threshold:.2f}, coverage >= {coverage_threshold:.2f}, "
            "referential consistency == 1.0"
        ),
        details=details,
    )


def _score_case_in_mode(
    retriever: HybridRetriever,
    case: EvalQueryCase,
    mode: str,
) -> tuple[tuple[EvalRecallScore, float, float, float], set[str]]:
    """Evaluate one case in `mode`.

    Returns `(score, ndcg@10, r@50, latency_ms)` and the pool rows the mode did not return. The
    whole search scope is ranked before narrowing to the pool, so a pool row is missing only
    when the mode itself does not match it, never because of a result cutoff.
    """
    filters = case_search_scope(case).model_copy(update={"query_text": case.query_text})
    scope_size = retriever.repo.count_asof_events(filters)
    resp = retriever.search(filters, mode=mode, result_limit=scope_size)
    ranked_in_pool = [
        h.mdr_report_key for h in resp.hits if h.mdr_report_key in case.candidate_pool_ids
    ]

    n10 = ndcg_at_k(ranked_in_pool, case.positive_ids, k=10)
    n20 = ndcg_at_k(ranked_in_pool, case.positive_ids, k=20)
    r20 = recall_at_k(ranked_in_pool, case.positive_ids, k=20)
    r50 = recall_at_k(ranked_in_pool, case.positive_ids, k=50)
    mrr_val = mrr(ranked_in_pool, case.positive_ids)

    lead_months: float | None = None
    if case.track == "track1_pre_recall":
        top20_pos_dates = [
            case.positive_dates[k]
            for k in ranked_in_pool[:20]
            if k in case.positive_dates
        ]
        if top20_pos_dates:
            earliest = min(top20_pos_dates)
            if case.initiation_date > earliest:
                lead_months = round((case.initiation_date - earliest).days / 30.4375, 2)

    score = EvalRecallScore(
        res_event_number=case.res_event_number,
        recall_number=case.recall_number,
        product_code=case.product_code,
        classification=case.classification,
        split=case.split,
        initiation_date=case.initiation_date,
        pool_size=len(case.candidate_pool_ids),
        positive_count=len(case.positive_ids),
        recall_at_20=round(r20, 4),
        ndcg_at_20=round(n20, 4),
        mrr=round(mrr_val, 4),
        lead_time_months=lead_months,
    )
    missing = case.candidate_pool_ids.difference(ranked_in_pool)
    return (score, n10, r50, float(resp.latency_ms)), missing


def _aggregate_mode_metrics(
    records: Sequence[tuple[EvalRecallScore, float, float, float]],
) -> dict[str, float]:
    """Aggregate `(EvalRecallScore, ndcg@10, recall@50, latency_ms)` tuples into metrics."""
    if not records:
        return {
            "ndcg_at_10": 0.0,
            "ndcg_at_20": 0.0,
            "recall_at_20": 0.0,
            "recall_at_50": 0.0,
            "mrr": 0.0,
        }
    n = len(records)
    return {
        "ndcg_at_10": round(sum(n10 for _, n10, _, _ in records) / n, 4),
        "ndcg_at_20": round(sum(sc.ndcg_at_20 for sc, _, _, _ in records) / n, 4),
        "recall_at_20": round(sum(sc.recall_at_20 for sc, _, _, _ in records) / n, 4),
        "recall_at_50": round(sum(r50 for _, _, r50, _ in records) / n, 4),
        "mrr": round(sum(sc.mrr for sc, _, _, _ in records) / n, 4),
    }


def _aggregate_latency_stats(
    records: Sequence[tuple[EvalRecallScore, float, float, float]],
) -> dict[str, float]:
    if not records:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray([lat for _, _, _, lat in records], dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
    }


def _build_split_summary(
    per_mode_records: dict[str, list[tuple[EvalRecallScore, float, float, float]]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Compute per-mode metrics and hybrid/hybrid_rerank vs best-single bootstrap CIs."""
    if not per_mode_records:
        return {"case_count": 0, "modes": {}}

    first_mode = next(iter(per_mode_records))
    case_count = len(per_mode_records[first_mode])
    if case_count == 0:
        return {"case_count": 0, "modes": {}}

    mode_metrics = {
        mode: _aggregate_mode_metrics(recs) for mode, recs in per_mode_records.items()
    }
    available_singles = [m for m in SINGLE_CHANNEL_MODES if m in mode_metrics]
    available_hybrids = [m for m in HYBRID_CANDIDATE_MODES if m in mode_metrics]
    if not available_singles or G3_PRIMARY_HYBRID_MODE not in available_hybrids:
        return {"case_count": case_count, "modes": mode_metrics}

    best_single = max(
        available_singles,
        key=lambda m: (
            fmean(row[1] for row in per_mode_records[m]),
            fmean(row[2] for row in per_mode_records[m]),
            m,
        ),
    )
    single_n10 = [n10 for _, n10, _, _ in per_mode_records[best_single]]

    comparisons: dict[str, dict[str, float]] = {}
    for h_mode in available_hybrids:
        h_n10 = [n10 for _, n10, _, _ in per_mode_records[h_mode]]
        diff, lo, hi = paired_bootstrap_ci(
            h_n10,
            single_n10,
            n_boot=n_boot,
            alpha=0.05,
            seed=seed,
        )
        comparisons[h_mode] = {
            "mean_diff_exact": diff,
            "ci_low_exact": lo,
            "ndcg_at_10": mode_metrics[h_mode]["ndcg_at_10"],
            "recall_at_50": mode_metrics[h_mode]["recall_at_50"],
            "mean_diff": round(diff, 4),
            "ci_low": round(lo, 4),
            "ci_high": round(hi, 4),
        }

    best_hybrid = G3_PRIMARY_HYBRID_MODE
    primary_cmp = comparisons[best_hybrid]
    return {
        "case_count": case_count,
        "modes": mode_metrics,
        "best_single_mode": best_single,
        "evaluated_hybrid_mode": best_hybrid,
        "hybrid_ndcg_at_10": primary_cmp["ndcg_at_10"],
        "best_single_ndcg_at_10": mode_metrics[best_single]["ndcg_at_10"],
        "hybrid_recall_at_50": primary_cmp["recall_at_50"],
        "best_single_recall_at_50": mode_metrics[best_single]["recall_at_50"],
        "mean_diff": primary_cmp["mean_diff"],
        "mean_diff_exact": primary_cmp["mean_diff_exact"],
        "ci_low_exact": primary_cmp["ci_low_exact"],
        "ci_low": primary_cmp["ci_low"],
        "ci_high": primary_cmp["ci_high"],
        "hybrid_comparisons": comparisons,
    }


def evaluate_g3_retrieval_ablation(
    dataset: DualTrackDataset,
    retriever: HybridRetriever,
    *,
    modes: Sequence[str] = ABLATION_MODES,
    delta_threshold: float = 0.05,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[GateResult, list[EvalTrackResult], dict[str, dict[str, float]], str]:
    """Gate G3: Full retrieval ablation across Track 1 & Track 2, train/test splits & slices.

    Fails regardless of the measured delta if any pool is invalid, if an in-scope event lacks an
    embedding, or if a dense-backed mode does not actually return every pool row.
    """
    audits = _audit_pools(
        retriever.repo, dataset, [*dataset.track1_cases, *dataset.track2_cases]
    )
    invalid_pools = _invalid_pool_details(audits)
    attainable_recalls = [a.attainable_recall for a in audits]
    retrieval_gaps: list[dict[str, Any]] = []
    all_tracks: list[EvalTrackResult] = []
    primary_cases = dataset.track2_cases if dataset.track2_cases else dataset.track1_cases
    primary_track_name = (
        "track2_h9_blinded" if dataset.track2_cases else "track1_pre_recall"
    )

    per_mode_primary_records: dict[
        str, list[tuple[EvalRecallScore, float, float, float]]
    ] = {}
    per_mode_split_records: dict[
        str, dict[str, list[tuple[EvalRecallScore, float, float, float]]]
    ] = {
        "train": defaultdict(list),
        "test": defaultdict(list),
    }
    track_mode_records: dict[
        str, dict[str, list[tuple[EvalRecallScore, float, float, float]]]
    ] = {
        "track1_pre_recall": {},
        "track2_h9_blinded": {},
    }
    ablations: dict[str, dict[str, float]] = {}
    latency_summary: dict[str, dict[str, float]] = {}
    slice_records: dict[
        str, dict[str, list[tuple[EvalRecallScore, float, float, float]]]
    ] = defaultdict(lambda: defaultdict(list))

    prose_hits = 0
    for mode in modes:
        for track_name, cases in (
            ("track1_pre_recall", dataset.track1_cases),
            ("track2_h9_blinded", dataset.track2_cases),
        ):
            if not cases:
                continue
            mode_records: list[tuple[EvalRecallScore, float, float, float]] = []
            per_recall: list[EvalRecallScore] = []
            leads: list[float] = []

            for case in cases:
                quad, missing = _score_case_in_mode(retriever, case, mode)
                if (
                    track_name == "track2_h9_blinded"
                    and mode == "exact_code"
                    and "prose_queries" in case.slices
                ):
                    prose_hits += len(case.candidate_pool_ids) - len(missing)
                rec_score = quad[0]
                if missing and mode in FULL_COVERAGE_MODES:
                    missing_positives = len(case.positive_ids & missing)
                    if case.positive_ids:
                        attainable_recalls.append(1 - missing_positives / len(case.positive_ids))
                    retrieval_gaps.append(
                        {
                            "case_id": case.case_id,
                            "mode": mode,
                            "missing_candidates": len(missing),
                            "missing_positives": missing_positives,
                        }
                    )
                mode_records.append(quad)
                per_recall.append(rec_score)
                if rec_score.lead_time_months is not None:
                    leads.append(rec_score.lead_time_months)

                if track_name == primary_track_name:
                    per_mode_split_records[case.split][mode].append(quad)
                    for sl in case.slices:
                        slice_records[sl][mode].append(quad)

            track_mode_records[track_name][mode] = mode_records
            agg = _aggregate_mode_metrics(mode_records)
            med_lead = round(float(median(leads)), 2) if leads else None

            all_tracks.append(
                EvalTrackResult(
                    track_name=track_name,
                    retrieval_mode=mode,
                    recall_count=len(per_recall),
                    mean_recall_at_20=agg["recall_at_20"],
                    mean_ndcg_at_20=agg["ndcg_at_20"],
                    mean_mrr=agg["mrr"],
                    median_lead_time_months=med_lead,
                    per_recall=per_recall,
                )
            )

            if track_name == primary_track_name:
                per_mode_primary_records[mode] = mode_records
                ablations[mode] = agg
                latency_summary[mode] = _aggregate_latency_stats(mode_records)

    if (
        not primary_cases
        or G3_PRIMARY_HYBRID_MODE not in per_mode_primary_records
        or not any(mode in per_mode_primary_records for mode in SINGLE_CHANNEL_MODES)
    ):
        gate = GateResult(
            gate_id="G3",
            name="Hybrid RRF Ablation & Paired Bootstrap CI",
            passed=False,
            metric_name="ndcg_at_10_delta_vs_best_single",
            measured_value=0.0,
            threshold=f"delta >= {delta_threshold:.2f} and ci_low > 0",
            details={
                "primary_track": primary_track_name,
                "g3_eval_split": "none",
                "evaluated_cases": len(primary_cases),
                "recommended_mode": "bm25",
                "reason": "Insufficient cases or missing hybrid or single-channel baseline.",
            },
        )
        return (gate, all_tracks, ablations, "bm25")

    overall_summary = _build_split_summary(
        per_mode_primary_records,
        n_boot=n_boot,
        seed=seed,
    )
    train_summary = _build_split_summary(
        dict(per_mode_split_records["train"]),
        n_boot=n_boot,
        seed=seed,
    )
    test_summary = _build_split_summary(
        dict(per_mode_split_records["test"]),
        n_boot=n_boot,
        seed=seed,
    )

    # Evaluate Gate G3 only on the later-recall test split (>=2023) whenever test cases exist;
    # fall back to overall primary cases only on dev slices without >=2023 recalls.
    if test_summary.get("case_count", 0) > 0 and "mean_diff" in test_summary:
        g3_eval_split = "test"
        eval_summary = test_summary
    else:
        g3_eval_split = "overall_no_test_cases"
        eval_summary = overall_summary

    mean_diff = float(eval_summary["mean_diff"])
    ci_low = float(eval_summary["ci_low"])
    ci_high = float(eval_summary["ci_high"])
    best_single = str(eval_summary["best_single_mode"])
    evaluated_hybrid = str(eval_summary["evaluated_hybrid_mode"])
    eval_modes: dict[str, dict[str, float]] = eval_summary["modes"]

    unembedded = set(dataset.unembedded_event_ids) | {
        k for a in audits for k in a.unembedded_events
    }
    pools_complete = (
        not invalid_pools and not retrieval_gaps and not unembedded
    )
    # Compare unrounded values: 0.04996 must not round up to a pass.
    mean_diff_exact = float(eval_summary["mean_diff_exact"])
    ci_low_exact = float(eval_summary["ci_low_exact"])
    passed = mean_diff_exact >= delta_threshold and ci_low_exact > 0.0 and pools_complete

    # Recommendations are separate from the fixed candidate used for the gate.
    if mean_diff_exact > 0.0 and ci_low_exact > 0.0:
        recommended_mode = evaluated_hybrid
    else:
        recommended_mode = max(
            eval_modes.keys(),
            key=lambda m: (
                eval_modes[m]["ndcg_at_10"],
                eval_modes[m]["ndcg_at_20"],
                eval_modes[m]["recall_at_50"],
                eval_modes[m]["mrr"],
                m == "hybrid",
            ),
        )

    slice_ndcg_summary = {
        sl: {
            m: _aggregate_mode_metrics(recs)["ndcg_at_10"]
            for m, recs in mode_map.items()
            if recs
        }
        for sl, mode_map in slice_records.items()
    }
    slice_full_metrics = {
        sl: {
            "case_count": len(next(iter(mode_map.values()))) if mode_map else 0,
            "modes": {
                m: _aggregate_mode_metrics(recs)
                for m, recs in mode_map.items()
                if recs
            },
        }
        for sl, mode_map in slice_records.items()
    }
    track_summary = {}
    for t_name, cases in (
        ("track1_pre_recall", dataset.track1_cases),
        ("track2_h9_blinded", dataset.track2_cases),
    ):
        mode_map = track_mode_records[t_name]
        track_summary[t_name] = {
            "case_count": len(cases),
            "train_count": sum(1 for c in cases if c.split == "train"),
            "test_count": sum(1 for c in cases if c.split == "test"),
            "modes": {m: _aggregate_mode_metrics(recs) for m, recs in mode_map.items()},
        }

    gate = GateResult(
        gate_id="G3",
        name="Hybrid RRF Ablation & Paired Bootstrap CI",
        passed=passed,
        metric_name="ndcg_at_10_delta_vs_best_single",
        measured_value=round(mean_diff, 4),
        threshold=f"delta >= {delta_threshold:.2f} and ci_low > 0, complete pool retrieval",
        details={
            "primary_track": primary_track_name,
            "g3_eval_split": g3_eval_split,
            "invalid_pools": invalid_pools,
            "retrieval_gaps": retrieval_gaps,
            "unembedded_events": len(unembedded),
            "min_attainable_recall": round(min(attainable_recalls), 4),
            "evaluated_cases": int(eval_summary["case_count"]),
            "overall_cases": len(primary_cases),
            "best_single_mode": best_single,
            "evaluated_hybrid_mode": evaluated_hybrid,
            "hybrid_ndcg_at_10": float(eval_summary["hybrid_ndcg_at_10"]),
            "best_single_ndcg_at_10": float(eval_summary["best_single_ndcg_at_10"]),
            "hybrid_recall_at_50": float(eval_summary["hybrid_recall_at_50"]),
            "best_single_recall_at_50": float(eval_summary["best_single_recall_at_50"]),
            "mean_diff": round(mean_diff, 4),
            "mean_diff_exact": mean_diff_exact,
            "ci_low_exact": ci_low_exact,
            "ci_low": round(ci_low, 4),
            "ci_high": round(ci_high, 4),
            "hybrid_comparisons": eval_summary.get("hybrid_comparisons", {}),
            "latency_ms": latency_summary,
            "overall_summary": {
                "best_single_mode": overall_summary["best_single_mode"],
                "evaluated_hybrid_mode": overall_summary["evaluated_hybrid_mode"],
                "hybrid_ndcg_at_10": overall_summary["hybrid_ndcg_at_10"],
                "best_single_ndcg_at_10": overall_summary["best_single_ndcg_at_10"],
                "mean_diff": overall_summary["mean_diff"],
                "ci_low": overall_summary["ci_low"],
                "ci_high": overall_summary["ci_high"],
                "hybrid_comparisons": overall_summary.get("hybrid_comparisons", {}),
            },
            "split_metrics": {
                "train": train_summary,
                "test": test_summary,
            },
            "track_metrics": track_summary,
            "recommended_mode": recommended_mode,
            "track2_prose_exact_code_hits": prose_hits if "exact_code" in modes else None,
            "slice_ndcg_at_10": slice_ndcg_summary,
            "query_slice_details": slice_full_metrics,
        },
    )
    return (gate, all_tracks, ablations, recommended_mode)


def _g4_event_groups(
    repo: Repository, *, max_entities: int, events_per_entity: int
) -> list[list[MaudeEventRecord]]:
    """Return the events of each top entity, or one corpus-wide group if there are none."""
    groups: list[list[MaudeEventRecord]] = []
    for ent in repo.list_top_entities(limit=max_entities):
        k_num = ent.get("k_number")
        pcode_raw = ent.get("product_code")
        pcode: ProductCode | None = (
            pcode_raw if pcode_raw in ("FRN", "CBK", "OWB") else None  # type: ignore[assignment]
        )
        oem = ent.get("canonical_oem") or None
        filters = SearchFilters(
            k_number=k_num,
            product_code=pcode if not k_num else None,
            brand_or_oem=oem if not k_num else None,
            limit=min(events_per_entity, 500),
        )
        events = repo.get_asof_events(filters, limit=events_per_entity)
        if events:
            groups.append(events)

    # Fallback if list_top_entities returned nothing (e.g. minimal repo)
    if not groups:
        events = repo.get_asof_events(SearchFilters(limit=min(events_per_entity, 500)))
        if events:
            groups.append(events)
    return groups


def evaluate_g4_span_grounding(
    repo: Repository,
    *,
    labeler: ClusterLabeler | None = None,
    max_entities: int = 5,
    events_per_entity: int = 120,
) -> GateResult:
    """Gate G4: Enforce 100.0% exact-substring span verification across cluster quotes.

    The pass condition covers final output only, after any LLM retry or deterministic fallback, so
    it says nothing about how reliable the LLM is. The `llm_*`, `deterministic_fallback`, and
    `quotes_rejected` counters report that separately and never affect the result.
    """
    active_labeler = labeler or ClusterLabeler()
    groups = _g4_event_groups(
        repo, max_entities=max_entities, events_per_entity=events_per_entity
    )

    clusters: list[FailureCluster] = []
    quotes_verified = 0
    unverified_quotes = 0
    for events in groups:
        events_by_key = {ev.mdr_report_key: ev for ev in events}
        built = build_failure_clusters(events, max_clusters=6, labeler=active_labeler)
        clusters.extend(built)
        for cluster in built:
            _, checked = verify_cluster_quotes(cluster.quotes, events_by_key)
            verified_here = sum(1 for q in checked if q.verified)
            quotes_verified += verified_here
            unverified_quotes += len(checked) - verified_here

    total_quotes = quotes_verified + unverified_quotes
    rate = (quotes_verified / total_quotes) if total_quotes > 0 else 0.0
    audits = [c.label_audit for c in clusters]
    models_called = sorted({a.llm_model for a in audits if a.llm_model})

    return GateResult(
        gate_id="G4",
        name="100% Verbatim Quote Span Verification",
        passed=total_quotes > 0 and unverified_quotes == 0,
        metric_name="quote_span_verification_rate",
        measured_value=round(rate, 4),
        threshold="== 1.0 (0 unverified quotes)",
        details={
            "entities_checked": len(groups),
            "clusters_evaluated": len(clusters),
            "llm_attempted": sum(1 for a in audits if a.llm_calls),
            "llm_first_attempt_accepted": sum(1 for a in audits if a.first_attempt_accepted),
            "llm_retried": sum(1 for a in audits if a.llm_calls > 1),
            "deterministic_fallback": sum(1 for c in clusters if c.labeled_by == "deterministic"),
            "quotes_verified": quotes_verified,
            # Everything span verification refused, including LLM quotes later replaced.
            "quotes_rejected": unverified_quotes + sum(a.quotes_rejected for a in audits),
            "model_provenance": ", ".join(models_called) or "deterministic_fallback",
            "total_quotes": total_quotes,
            "unverified_quotes": unverified_quotes,
        },
    )
