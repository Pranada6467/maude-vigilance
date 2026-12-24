"""Load everything known about one device as of a date, for both the API and the dossier."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import cast

from revamp.db.repository import Repository
from revamp.models import (
    FailureCluster,
    LinkedRecallSummary,
    MaudeEventRecord,
    ProductCode,
    ResolvedEntityProfile,
    SearchFilters,
    TimelineBucket,
)
from revamp.retrieval.clusters import build_failure_clusters

VALID_PRODUCT_CODES: frozenset[str] = frozenset({"FRN", "CBK", "OWB"})
# Clustering reads the newest reports only, so its percentages are shares of at most this many.
CLUSTERED_REPORT_LIMIT = 250


@dataclass(frozen=True, slots=True)
class DeviceEvidence:
    entity: ResolvedEntityProfile
    timeline: list[TimelineBucket]
    linked_recalls: list[LinkedRecallSummary]
    recent_events: list[MaudeEventRecord]
    clusters: list[FailureCluster]
    scope: SearchFilters
    watermark_key: int | None


def load_device_evidence(
    repo: Repository,
    *,
    k_number: str | None,
    product_code: ProductCode | None,
    brand_or_oem: str | None,
    as_of_date: date | None,
) -> DeviceEvidence:
    """Resolve a device and load its reports, recalls and clusters; `LookupError` if unknown."""
    entity = repo.resolve_entity(
        k_number=k_number,
        product_code=product_code,
        brand_or_oem=brand_or_oem,
        as_of_date=as_of_date,
    )
    if entity is None or not (
        entity.total_mdrs_as_of
        or entity.provenance
        or entity.canonical_oem
        or entity.product_codes
    ):
        raise LookupError("No matching device entity found.")

    oem = entity.canonical_oem or brand_or_oem or None
    only_code = entity.product_codes[0].strip().upper() if len(entity.product_codes) == 1 else ""
    scoped_code = product_code or (
        cast(ProductCode, only_code) if only_code in VALID_PRODUCT_CODES else None
    )
    scoped_k = k_number
    if scoped_k is None and len(entity.k_numbers) == 1 and not brand_or_oem:
        scoped_k = entity.k_numbers[0]
    scope = SearchFilters(
        k_number=scoped_k,
        product_code=scoped_code,
        brand_or_oem=None if scoped_k else oem,
        as_of_date=as_of_date,
    )
    recent_events = repo.get_asof_events(scope, limit=CLUSTERED_REPORT_LIMIT)
    return DeviceEvidence(
        entity=entity,
        timeline=repo.get_timeline(
            entity_k_numbers=[k_number] if k_number else [],
            product_code=product_code,
            canonical_oem=oem,
            as_of_date=as_of_date,
        ),
        linked_recalls=repo.get_linked_recalls(
            entity_k_numbers=[k_number] if k_number else list(entity.k_numbers),
            product_code=scoped_code,
            canonical_oem=oem,
            as_of_date=as_of_date,
        ),
        recent_events=recent_events,
        clusters=build_failure_clusters(recent_events),
        scope=scope,
        watermark_key=repo.get_watermark_for_date(as_of_date) if as_of_date else None,
    )
