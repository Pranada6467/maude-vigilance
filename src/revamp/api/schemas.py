"""Request and response schemas for the Revamp FastAPI service."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Literal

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

# Long inputs would otherwise build queries that the database refuses.
MAX_QUERY_CHARS = 2000
MAX_NAME_CHARS = 256
_Term = Annotated[str, Field(max_length=MAX_NAME_CHARS)]


class HealthResponse(BaseModel):
    """Service health and capability status."""

    status: Literal["ok"] = "ok"
    backend: str
    product_codes: list[str]
    chrome_available: bool
    latest_eval_summary: dict[str, Any] | None = None
    top_entity_count: int = 0
    # Totals for all dates. A hidden count for one device or date would hint at a coming recall.
    searchable_reports: int = 0
    hidden_reports: int = 0
    complete_years: list[int] | None = None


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


class _SearchInput(BaseModel):
    """What to search for, shared by the single and the side-by-side search."""

    k_number: _Term | None = None
    product_code: ProductCode | None = None
    brand_or_oem: _Term | None = None
    as_of_date: date | None = None
    query_text: str = Field(default="", max_length=MAX_QUERY_CHARS)
    raw_query: str = Field(default="", max_length=MAX_QUERY_CHARS)
    exact_codes: list[_Term] = Field(default_factory=list, max_length=50)
    exclude_terms: list[_Term] = Field(default_factory=list, max_length=50)
    event_types: list[_Term] = Field(default_factory=list, max_length=20)
    invite_code: _Term = ""


class SearchRequest(_SearchInput):
    """Scoped as-of search in one mode."""

    mode: Literal["hybrid", "bm25", "exact_code", "dense"] = "hybrid"
    limit: int = Field(default=50, ge=1, le=500)


class RankedReports(SearchResponse):
    """Zero-based positions in hits, grouped in first-appearance order."""

    narrative_groups: list[list[int]]


class SearchCompareRequest(_SearchInput):
    """The same query and as-of cutoff searched in several modes, side by side."""

    modes: list[Literal["hybrid", "dense", "bm25", "exact_code"]] = Field(
        default_factory=lambda: ["hybrid", "dense", "bm25"]
    )
    # Different narratives to return for each mode
    limit: int = Field(default=5, ge=1, le=50)


class SearchCompareResponse(BaseModel):
    """Side-by-side retrieval comparison results with rank shifts and exact-code overlap."""

    filters: SearchFilters
    as_of_watermark_key: int | None = None
    modes: list[str] = Field(default_factory=list)
    results: dict[str, RankedReports] = Field(default_factory=dict)
    extracted_query_codes: list[str] = Field(default_factory=list)
    rank_shifts: dict[str, dict[str, int | None]] = Field(default_factory=dict)
    overlap_summary: dict[str, Any] = Field(default_factory=dict)
    total_latency_ms: float = 0.0


class UsageEventResponse(BaseModel):
    """Acknowledgement for recorded usage telemetry or relevance feedback."""

    event_id: str
    status: Literal["recorded", "not_recorded"] = "recorded"


class UsageSummaryResponse(BaseModel):
    """Aggregate usage telemetry and relevance feedback counters."""

    total_events: int = 0
    unique_sessions: int = 0
    by_event_type: dict[str, int] = Field(default_factory=dict)
    feedback_votes: dict[str, int] = Field(default_factory=dict)
