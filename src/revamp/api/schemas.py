"""Request and response schemas for the Revamp FastAPI service."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from revamp.models import (
    FailureCluster,
    LinkedRecallSummary,
    ProductCode,
    ResolvedEntityProfile,
    SearchFilters,
    SearchResponse,
    TimelineBucket,
)


class HealthResponse(BaseModel):
    """Service health and capability status."""

    status: Literal["ok"] = "ok"
    backend: str
    product_codes: list[str]
    chrome_available: bool
    latest_eval_summary: dict[str, Any] | None = None
    top_entity_count: int = 0


class TopEntityItem(BaseModel):
    """Top resolved device entity summary for quick-pick selectors."""

    entity_id: str
    k_number: str | None = None
    product_code: str
    canonical_oem: str
    device_name: str = ""
    brand_names: list[str] = Field(default_factory=list)
    model_numbers: list[str] = Field(default_factory=list)
    mdr_count: int = 0


class TopEntitiesResponse(BaseModel):
    """Envelope for `GET /api/entities/top`."""

    items: list[TopEntityItem] = Field(default_factory=list)
    count: int = 0


class EntityResolveResponse(BaseModel):
    """Resolved device entity with timeline, failure clusters, and linked recalls."""

    entity: ResolvedEntityProfile
    timeline: list[TimelineBucket] = Field(default_factory=list)
    clusters: list[FailureCluster] = Field(default_factory=list)
    linked_recalls: list[LinkedRecallSummary] = Field(default_factory=list)
    as_of_watermark_key: int | None = None


class SearchRequest(BaseModel):
    """Scoped as-of hybrid/ablation search request."""

    k_number: str | None = None
    product_code: ProductCode | None = None
    brand_or_oem: str | None = None
    as_of_date: date | None = None
    query_text: str = ""
    raw_query: str = ""
    exact_codes: list[str] = Field(default_factory=list)
    exclude_terms: list[str] = Field(default_factory=list)
    event_types: list[str] = Field(default_factory=list)
    mode: Literal["hybrid", "hybrid_rerank", "bm25", "exact_code", "dense"] = "hybrid"
    limit: int = Field(default=50, ge=1, le=500)
    invite_code: str = ""


class SearchCompareRequest(BaseModel):
    """Side-by-side multi-retriever comparison request on the same query and as-of cutoff."""

    k_number: str | None = None
    product_code: ProductCode | None = None
    brand_or_oem: str | None = None
    as_of_date: date | None = None
    query_text: str = ""
    raw_query: str = ""
    exact_codes: list[str] = Field(default_factory=list)
    exclude_terms: list[str] = Field(default_factory=list)
    event_types: list[str] = Field(default_factory=list)
    modes: list[Literal["hybrid", "hybrid_rerank", "dense", "bm25", "exact_code"]] = Field(
        default_factory=lambda: ["hybrid", "dense", "bm25"]
    )
    limit: int = Field(default=5, ge=1, le=50)
    invite_code: str = ""


class SearchCompareResponse(BaseModel):
    """Side-by-side retrieval comparison results with rank shifts and exact-code overlap."""

    filters: SearchFilters
    as_of_watermark_key: int | None = None
    modes: list[str] = Field(default_factory=list)
    results: dict[str, SearchResponse] = Field(default_factory=dict)
    extracted_query_codes: list[str] = Field(default_factory=list)
    rank_shifts: dict[str, dict[str, int | None]] = Field(default_factory=dict)
    overlap_summary: dict[str, Any] = Field(default_factory=dict)
    total_latency_ms: float = 0.0


class UsageEventResponse(BaseModel):
    """Acknowledgement for recorded usage telemetry or relevance feedback."""

    event_id: str
    status: Literal["recorded"] = "recorded"


class UsageSummaryResponse(BaseModel):
    """Aggregate usage telemetry and relevance feedback counters."""

    total_events: int = 0
    unique_sessions: int = 0
    by_event_type: dict[str, int] = Field(default_factory=dict)
    feedback_votes: dict[str, int] = Field(default_factory=dict)
