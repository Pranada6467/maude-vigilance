"""Gates G0 (leakage), G1 (evaluation pools), G2 (manufacturer names) and G4 (exact quotes)."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from revamp.db.repository import Repository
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
from revamp.eval.oem_diagnostics import name_only_diagnostics
from revamp.ingest.entity_resolution import canonicalize_oem_name, resolve_oem_for_event
from revamp.ingest.leakage import detect_leakage_tokens
from revamp.ingest.maude import extract_filed_oem_fields
from revamp.models import (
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
from revamp.retrieval.quotes import verify_cluster_quotes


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
    """Gate G0: no indexed text matches a known recall phrase, and a live cutoff canary passes.

    The phrases are the ones ingestion quarantines on, so this proves that the quarantine was
    applied to every stored row. It cannot find a leak that none of the phrases describe.

    Fails if the default full scan reads fewer texts than the database reports as indexed. Passing
    `sample_limit` scans a prefix instead, which the details report as a partial scan.
    """
    indexed_rows, quarantined_rows = repo.count_events_by_quarantine()
    texts = repo.get_indexed_texts(limit=sample_limit)
    leaked_examples: list[dict[str, Any]] = []
    for key, text in texts:
        matched = detect_leakage_tokens(text)
        if matched:
            leaked_examples.append({"mdr_report_key": key, "tokens": matched})

    canary_ok, canary_checks = run_g0_live_canary()
    canary_failures = sum(1 for ok in canary_checks.values() if not ok)
    total_violations = len(leaked_examples) + canary_failures
    full_scan_requested = sample_limit is None
    scan_incomplete = full_scan_requested and len(texts) < indexed_rows

    return GateResult(
        gate_id="G0",
        name="No known recall phrase is searchable; cutoff canary",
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


def audit_pools(
    repo: Repository, dataset: DualTrackDataset, cases: Sequence[EvalQueryCase]
) -> list[PoolAudit]:
    return [audit_case_pool(repo, c, embedding_dim=dataset.embedding_dim) for c in cases]


def invalid_pool_details(audits: Sequence[PoolAudit]) -> list[dict[str, Any]]:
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

    t1_audits = audit_pools(repo, dataset, dataset.track1_cases)
    t2_audits = audit_pools(repo, dataset, t2_cases)
    invalid_pools = invalid_pool_details([*t1_audits, *t2_audits])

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
        name="Evaluation pools are complete and separate",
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
            "reserved_recall_groups": dataset.reserved_recall_groups,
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
    share_of_attainable: float = 0.98,
    min_attainable: float = 0.95,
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

    Some raw names are filed for clearances held by different manufacturers, so no function of the
    name alone can score 1.0. The threshold is therefore `share_of_attainable` of the best score
    these rows allow. Two rules stop bad data from lowering that bar: a missing reference still
    counts as attainable, and the gate fails when conflicts push the best score under
    `min_attainable`.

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
    diagnostics = name_only_diagnostics(name_rows)
    attainable = diagnostics["attainable_accuracy"] or 0.0
    required = share_of_attainable * attainable
    passed = (
        scored_rows > 0
        and accuracy >= required
        and attainable >= min_attainable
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
        **diagnostics,
        "required_accuracy": round(required, 4),
        "referential_consistency": consistency,
    }
    if scored_rows == 0:
        details["reason"] = "No resolved MAUDE rows with a filed 510(k) K-number found."

    return GateResult(
        gate_id="G2",
        name="Manufacturer resolved from the filed name alone",
        passed=passed,
        metric_name="masked_oem_accuracy",
        measured_value=round(accuracy, 4),
        threshold=(
            f"accuracy >= {required:.4f} ({share_of_attainable:.0%} of the attainable "
            f"{attainable:.4f}, itself >= {min_attainable:.2f}), "
            f"coverage >= {coverage_threshold:.2f}, "
            "referential consistency == 1.0"
        ),
        details=details,
    )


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
    max_entities: int = 5,
    events_per_entity: int = 120,
) -> GateResult:
    """Gate G4: every quote shown with a cluster is an exact substring of the report it cites."""
    groups = _g4_event_groups(
        repo, max_entities=max_entities, events_per_entity=events_per_entity
    )

    clusters: list[FailureCluster] = []
    quotes_verified = 0
    unverified_quotes = 0
    for events in groups:
        events_by_key = {ev.mdr_report_key: ev for ev in events}
        built = build_failure_clusters(events, max_clusters=6)
        clusters.extend(built)
        for cluster in built:
            checked = verify_cluster_quotes(cluster.quotes, events_by_key)
            verified_here = sum(1 for q in checked if q.verified)
            quotes_verified += verified_here
            unverified_quotes += len(checked) - verified_here

    total_quotes = quotes_verified + unverified_quotes
    rate = (quotes_verified / total_quotes) if total_quotes > 0 else 0.0

    return GateResult(
        gate_id="G4",
        name="Every cluster quote is an exact quote",
        passed=total_quotes > 0 and unverified_quotes == 0,
        metric_name="quote_span_verification_rate",
        measured_value=round(rate, 4),
        threshold="== 1.0 (0 inexact quotes)",
        details={
            "entities_checked": len(groups),
            "clusters_evaluated": len(clusters),
            "quotes_verified": quotes_verified,
            "total_quotes": total_quotes,
            "unverified_quotes": unverified_quotes,
        },
    )
