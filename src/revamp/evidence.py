"""Load everything known about one device as of a date, for both the API and the dossier."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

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
        when = f" on record before {as_of_date.isoformat()}" if as_of_date else ""
        raise LookupError(f"No matching device entity found{when}.")

    # One scope for the count, chart, groups, search and exports, so they describe the same reports.
    name, is_maker = repo.name_scope(brand_or_oem or "")
    scope = SearchFilters(
        k_number=k_number,
        product_code=product_code,
        brand_or_oem=name or None,
        as_of_date=as_of_date,
    )
    oem = entity.canonical_oem or None
    if k_number:
        recall_ks = [k_number]
    elif name and not is_maker:
        # A brand or model has only its own devices' recalls. "-" matches none when no report
        # names a clearance.
        recall_ks = list(entity.k_numbers) or ["-"]
    else:  # A product code or a manufacturer: its recalls may name devices outside the sample.
        recall_ks = []
    only_code = entity.product_codes[0] if len(entity.product_codes) == 1 else None
    recent_events = repo.get_asof_events(scope, limit=CLUSTERED_REPORT_LIMIT)
    return DeviceEvidence(
        entity=entity,
        timeline=repo.get_timeline(scope),
        linked_recalls=repo.get_linked_recalls(
            entity_k_numbers=recall_ks,
            product_code=product_code or only_code,
            canonical_oem=oem if k_number or name else None,
            as_of_date=as_of_date,
        ),
        recent_events=recent_events,
        clusters=build_failure_clusters(recent_events),
        scope=scope,
        watermark_key=repo.get_watermark_for_date(as_of_date) if as_of_date else None,
    )
