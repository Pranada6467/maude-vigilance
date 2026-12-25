"""Shared Pydantic v2 domain models for ingestion, retrieval, dossiers, telemetry, and eval."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

ProductCode = Literal["FRN", "CBK", "OWB"]


class Fda510kRecord(BaseModel):
    """FDA 510(k) clearance record from official pipe-delimited files (`pmn7680`–`pmn96cur`)."""

    k_number: str = Field(..., description="Uppercase FDA 510(k) number (e.g. K182041).")
    applicant: str = Field(..., description="Raw applicant/sponsor string from FDA 510(k) file.")
    canonical_oem: str = Field(..., description="Normalized canonical OEM identifier.")
    device_name: str = ""
    product_code: str
    decision_date: date | None = None
    decision_code: str = ""
    clearance_type: str = ""
    statement_or_summary: str = ""
    advisory_committee: str = ""
    source_file: str = ""


class OemAliasRecord(BaseModel):
    """Mapping from normalized raw manufacturer/firm string to canonical OEM."""

    alias_norm: str = Field(..., description="Lowercased, punctuation-normalized alias key.")
    raw_name: str
    canonical_oem: str
    source: str = "curated_rule"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class DeviceEntityRecord(BaseModel):
    """Resolved device entity anchored on a 510(k) K-number or OEM/product-code grouping."""

    entity_id: str
    k_number: str | None = None
    product_code: str
    canonical_oem: str
    device_name: str = ""
    brand_names: list[str] = Field(default_factory=list)
    model_numbers: list[str] = Field(default_factory=list)
    catalog_numbers: list[str] = Field(default_factory=list)
    oem_aliases: list[str] = Field(default_factory=list)
    provenance: list[dict[str, str]] = Field(default_factory=list)
    mdr_count: int = 0


class RecallEventRecord(BaseModel):
    """Combined FDA `device/recall.json` + `device/enforcement.json` record."""

    res_event_number: str = Field(..., description="FDA RES event ID (`event_id`).")
    recall_number: str = Field(..., description="FDA Z-number (`product_res_number`).")
    classification: str = ""
    product_code: str
    k_numbers: list[str] = Field(default_factory=list)
    firm_fei_number: str = ""
    recalling_firm: str = ""
    canonical_oem: str = ""
    reason_for_recall: str = ""
    root_cause_description: str = ""
    event_date_initiated: date | None = None
    recall_initiation_date: date | None = None
    report_date: date | None = None
    status: str = ""
    product_description: str = ""
    code_info: str = ""


class MaudeTextRecord(BaseModel):
    """Individual entry from MAUDE `mdr_text[]`, keyed by monotonic `mdr_text_key`."""

    mdr_report_key: str
    mdr_text_key: int
    text_type_code: str
    text_content: str
    text_sha256: str
    date_report: date | None = None


class BoxH9LinkRecord(BaseModel):
    """Parsed Box H9 (`removal_correction_number`) link for recall attribution & blinded eval."""

    mdr_report_key: str
    raw_value: str
    link_type: Literal["z_number", "res_event", "cfr806_fei_date"]
    normalized_id: str
    fei_number: str = ""
    cr_date: date | None = None


class WatermarkRecord(BaseModel):
    """Calibrated monotonic `mdr_text_key` watermark for a single `date_received`."""

    date_received: date
    min_mdr_text_key: int
    median_min_key: int
    max_mdr_text_key: int
    sample_count: int


class QuarantinedMaudeMetadata(BaseModel):
    """Mutable MAUDE fields quarantined from all search indexes and public read projections."""

    removal_correction_number: str | None = None
    remedial_action: list[str] = Field(default_factory=list)
    date_changed: date | None = None


class MaudeEventRecord(BaseModel):
    """Clean searchable MAUDE event projection with quarantined fields structurally separated.

    `quarantined` is populated only during ingestion and is always `None` when returned from
    `asof` queries, search channels, or public read paths.
    """

    mdr_report_key: str
    report_number: str = ""
    date_received: date
    date_of_event: date | None = None
    event_type: str = ""
    product_code: str
    pma_pmn_number: str = ""
    raw_manufacturer: str = ""
    canonical_oem: str = ""
    brand_name: str = ""
    generic_name: str = ""
    model_number: str = ""
    catalog_number: str = ""
    lot_number: str = ""
    earliest_text_key: int | None = None
    earliest_description: str = ""
    earliest_description_sha256: str = ""
    extracted_codes: list[str] = Field(default_factory=list)
    product_problems: list[str] = Field(default_factory=list)
    leakage_flagged: bool = False
    content_sha256: str = ""
    quarantined: QuarantinedMaudeMetadata | None = None


class MaudeIngestBundle(BaseModel):
    """Atomic ingestion unit written by `Repository.upsert_maude_batch`."""

    event: MaudeEventRecord
    raw_json: dict[str, Any]
    texts: list[MaudeTextRecord] = Field(default_factory=list)
    box_h9_links: list[BoxH9LinkRecord] = Field(default_factory=list)


class SearchFilters(BaseModel):
    """Structured filter & temporal cutoff contract for all retrieval channels."""

    k_number: str | None = None
    product_code: ProductCode | None = None
    brand_or_oem: str | None = None
    filed_as: list[str] = Field(
        default_factory=list,
        description="Names `brand_or_oem` files under, for its reports on others' clearances, "
        "or the stored spellings of a part number typed another way.",
    )
    is_manufacturer: bool = Field(
        default=False,
        description="Whether `brand_or_oem` is a manufacturer's exact name, not part of a name.",
    )
    as_of_date: date | None = None
    query_text: str = ""
    exact_codes: list[str] = Field(default_factory=list)
    exclude_terms: list[str] = Field(default_factory=list)
    event_types: list[str] = Field(default_factory=list)
    limit: int = Field(default=50, ge=1, le=500)
    scope_notes: list[str] = Field(
        default_factory=list,
        description="Conflicts between `raw_query` and explicit caller scope. Never filters rows.",
    )


class SearchHit(BaseModel):
    """Single ranked MAUDE adverse event returned by retrieval."""

    mdr_report_key: str
    report_number: str = ""
    date_received: date
    product_code: str
    pma_pmn_number: str = ""
    canonical_oem: str = ""
    manufacturer_note: str = Field(
        default="",
        description="Set when the reporting firm and clearance holder differ or are uncertain.",
    )
    brand_name: str = ""
    model_number: str = ""
    catalog_number: str = ""
    event_type: str = ""
    earliest_description: str = ""
    extracted_codes: list[str] = Field(default_factory=list)
    product_problems: list[str] = Field(default_factory=list)
    score: float = 0.0
    channel_scores: dict[str, float] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Structured response envelope for hybrid or single-channel search."""

    filters: SearchFilters
    total_candidates: int = 0
    hits: list[SearchHit] = Field(default_factory=list)
    retrieval_mode: str = "hybrid"
    notices: list[str] = Field(
        default_factory=list, description="Ways in which this search ran with less than usual."
    )
    as_of_watermark_key: int | None = None
    latency_ms: float = 0.0


class TimelineBucket(BaseModel):
    """Reports in this sample received in one month, by event type."""

    period: str = Field(..., description="YYYY-MM period label.")
    count: int
    event_types: dict[str, int] = Field(default_factory=dict)


class EvidenceQuote(BaseModel):
    """Exact character-offset quote grounded in an indexed `earliest_description`."""

    mdr_report_key: str
    report_number: str = ""
    date_received: date
    quote: str
    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., ge=0)
    verified: bool = False


class FailureCluster(BaseModel):
    """Cluster of related device hardware failure narratives with exact evidence quotes."""

    cluster_id: str
    label: str
    summary: str
    event_count: int
    share_pct: float
    top_codes: list[str] = Field(default_factory=list)
    quotes: list[EvidenceQuote] = Field(default_factory=list)


class LinkedRecallSummary(BaseModel):
    """Summary of an FDA recall linked to an entity."""

    res_event_number: str
    recall_number: str
    classification: str = ""
    initiation_date: date | None = None
    reason_for_recall: str = ""
    root_cause_description: str = ""
    k_numbers: list[str] = Field(default_factory=list)
    link_reason: str = ""


class ResolvedEntityProfile(BaseModel):
    """Canonical entity profile resolved from K-number, product code, or brand/OEM input."""

    query_input: str
    canonical_oem: str = ""
    k_numbers: list[str] = Field(default_factory=list)
    product_codes: list[str] = Field(default_factory=list)
    oem_aliases: list[str] = Field(default_factory=list)
    brand_names: list[str] = Field(default_factory=list)
    model_numbers: list[str] = Field(default_factory=list)
    catalog_numbers: list[str] = Field(default_factory=list)
    provenance: list[dict[str, str]] = Field(default_factory=list)
    total_mdrs_as_of: int = 0
    # Set when a name matched inside stored names and does not stand for a whole manufacturer.
    partial_name: str = ""
    # The stored spellings of a part number that was typed with other spaces or hyphens.
    number_spellings: list[str] = Field(default_factory=list)
    whole_manufacturer: str = ""


class DossierPayload(BaseModel):
    """Device report dossier rendered to UI and headless Chrome PDF."""

    generated_at: datetime
    as_of_date: date | None = None
    as_of_watermark_key: int | None = None
    entity: ResolvedEntityProfile
    timeline: list[TimelineBucket] = Field(default_factory=list)
    clusters: list[FailureCluster] = Field(default_factory=list)
    linked_recalls: list[LinkedRecallSummary] = Field(default_factory=list)
    sample_hits: list[SearchHit] = Field(default_factory=list)
    search_query: str = ""
    search_mode: str = "hybrid"
    data_caveats: list[str] = Field(default_factory=list)


class UsageEventCreate(BaseModel):
    """Client telemetry and relevance feedback event."""

    invite_code: str = ""
    event_type: Literal["search", "click", "dossier_view", "pdf_export", "feedback"]
    query_text: str = ""
    filters: dict[str, Any] = Field(default_factory=dict)
    result_ids: list[str] = Field(default_factory=list)
    clicked_id: str | None = None
    feedback_mdr_key: str | None = None
    feedback_vote: Literal["up", "down"] | None = None


class GateResult(BaseModel):
    """Pass/fail result for one evaluation gate (`G0`–`G4`)."""

    gate_id: str
    name: str
    passed: bool
    outcome: Literal["pass", "fail", "inconclusive"] = "fail"
    metric_name: str
    measured_value: float
    threshold: str
    details: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _agree(self) -> GateResult:
        # Reports saved before `outcome` existed only carry `passed`.
        if self.passed:
            self.outcome = "pass"
        elif self.outcome == "pass":
            raise ValueError("a gate that did not pass cannot have the outcome 'pass'")
        return self


class ScoreGain(BaseModel):
    """Mean nDCG@10 gain over the same recalls, with a 95% paired bootstrap interval."""

    delta: float
    ci_low: float
    ci_high: float


class EvalComparison(BaseModel):
    """Every ranking method scored on the same recalls, for one track, candidate pool and split.

    `hybrid_gain` compares the hybrid with each baseline and with `best_channel`.
    """

    track: str
    pool: Literal["original", "date_matched"]
    split: Literal["train", "test", "all"]
    cases: int
    modes: dict[str, dict[str, float]]
    best_channel: str
    hybrid_gain: dict[str, ScoreGain]


class ModelProvenance(BaseModel):
    """The model an evaluation actually ran, as opposed to the one it was configured with."""

    model_name: str
    backend: str


class EvalReport(BaseModel):
    """Full persisted `G0`–`G4` evaluation report."""

    run_id: str
    created_at: datetime
    backend: str
    git_sha: str = ""
    git_dirty: bool | None = None  # None when unknown, never a claim that the tree was clean
    db_sha256: str = ""
    embedder: ModelProvenance | None = None
    passed_all_gates: bool
    gates: list[GateResult] = Field(default_factory=list)
    comparisons: list[EvalComparison] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
