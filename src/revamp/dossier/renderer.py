"""Dossier payload assembly, EU MDR CER/PSUR Markdown export, and Jinja2 HTML rendering."""

from __future__ import annotations

import hashlib
import re
import weakref
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal, cast

from jinja2 import Environment, FileSystemLoader, select_autoescape

from revamp.config import Settings, get_settings
from revamp.db.protocol import Repository
from revamp.models import (
    DossierPayload,
    FailureCluster,
    MaudeEventRecord,
    ProductCode,
    SearchFilters,
    SearchHit,
)

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_K_NUMBER_RE = re.compile(r"^(?:K\d{6}|P\d{6}(?:/S\d+)?|DEN\d{6})$", re.IGNORECASE)
_VALID_PRODUCT_CODES: frozenset[str] = frozenset({"FRN", "CBK", "OWB"})
_SCOPE_CODES_LABEL = "FRN / CBK / OWB"
_SAFE_DOC_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")
_PAYLOAD_WATERMARKS: dict[int, int | None] = {}

DEFAULT_DATA_CAVEATS: tuple[str, ...] = (
    "Weekly openFDA Ingestion Lag: Public openFDA MAUDE files reflect periodic FDA batch releases "
    "rather than real-time complaint feeds; recent events may not yet be reflected.",
    "Passive Surveillance Denominator Caveat: FDA MAUDE is a passive adverse-event reporting "
    "system lacking installed-base or procedure denominators; event counts cannot be interpreted "
    "as failure rates or comparative device safety rankings.",
    "Earliest-Description Temporal Integrity Rule: Under an as-of cutoff date T, only reports "
    "with date_received < T and earliest_text_key <= watermark(T) (computed strictly over "
    "'Description of Event or Problem', excluding retrospective 'Additional Manufacturer "
    "Narrative' updates) are eligible.",
    "Mutable Field Quarantine (Box H9 / Remedial Action): Retrospective recall fields "
    "(removal_correction_number / Box H9, remedial_action, date_changed) are structurally "
    "quarantined from all search indexes, as-of views, and dossier narratives to eliminate "
    "post-recall leakage.",
)

_jinja_env = Environment(
    loader=FileSystemLoader(str(_TEMPLATES_DIR)),
    autoescape=select_autoescape(enabled_extensions=("html", "xml")),
    trim_blocks=True,
    lstrip_blocks=True,
)


def _is_entity_unmatched(entity: Any) -> bool:
    return entity is None or (
        entity.total_mdrs_as_of == 0
        and not entity.provenance
        and not entity.canonical_oem
        and not entity.product_codes
    )


def parse_entity_query_input(
    entity_query: str | Mapping[str, Any] | SearchFilters,
) -> tuple[str | None, ProductCode | None, str | None]:
    """Normalize a string, mapping, or `SearchFilters` into `(k, product_code, oem)`."""
    if isinstance(entity_query, SearchFilters):
        return (
            entity_query.k_number.strip().upper() if entity_query.k_number else None,
            entity_query.product_code,
            entity_query.brand_or_oem.strip() if entity_query.brand_or_oem else None,
        )

    if isinstance(entity_query, Mapping):
        raw_k = entity_query.get("k_number")
        raw_pc = entity_query.get("product_code")
        raw_oem = entity_query.get("brand_or_oem")
        k_val = str(raw_k).strip().upper() if raw_k else None
        pc_str = str(raw_pc).strip().upper() if raw_pc else None
        pc_val: ProductCode | None = (
            cast(ProductCode, pc_str) if pc_str in _VALID_PRODUCT_CODES else None
        )
        oem_val = str(raw_oem).strip() if raw_oem else None
        if k_val or pc_val or oem_val:
            return k_val, pc_val, oem_val
        fallback_q = entity_query.get("query") or entity_query.get("entity_query")
        if fallback_q:
            return parse_entity_query_input(str(fallback_q))
        return None, None, None

    text = str(entity_query).strip()
    if not text:
        return None, None, None

    upper = text.upper()
    if _K_NUMBER_RE.match(upper):
        return upper, None, None
    if upper in _VALID_PRODUCT_CODES:
        return None, cast(ProductCode, upper), None
    return None, None, text


def _event_to_recent_hit(ev: MaudeEventRecord) -> SearchHit:
    return SearchHit(
        mdr_report_key=ev.mdr_report_key,
        report_number=ev.report_number,
        date_received=ev.date_received,
        product_code=ev.product_code,
        pma_pmn_number=ev.pma_pmn_number,
        canonical_oem=ev.canonical_oem,
        brand_name=ev.brand_name,
        model_number=ev.model_number,
        catalog_number=ev.catalog_number,
        event_type=ev.event_type,
        earliest_description=ev.earliest_description,
        extracted_codes=list(ev.extracted_codes),
        product_problems=list(ev.product_problems),
        score=1.0,
        channel_scores={"recency": 1.0},
    )


def _get_default_cluster_builder() -> Callable[..., list[FailureCluster]]:
    from revamp.retrieval.clusters import build_failure_clusters

    return build_failure_clusters


def _get_default_labeler(settings: Settings) -> Any:
    from revamp.llm.cluster_labeler import ClusterLabeler

    return ClusterLabeler(settings=settings)


def _get_default_retriever(repo: Repository, settings: Settings) -> Any:
    from revamp.retrieval.embeddings import get_embedder
    from revamp.retrieval.hybrid import HybridRetriever

    embedder = get_embedder(settings, allow_fallback=True)
    return HybridRetriever(repo=repo, embedder=embedder)


def build_dossier_payload(
    repo: Repository,
    entity_query: str | Mapping[str, Any] | SearchFilters,
    as_of_date: date | None = None,
    search_query: str | None = None,
    retriever: Any = None,
    labeler: Any = None,
    *,
    settings: Settings | None = None,
    cluster_builder: Callable[..., list[FailureCluster]] | None = None,
    max_clusters: int = 6,
    sample_limit: int = 20,
    retrieval_mode: Literal["hybrid", "bm25", "exact_code", "dense"] = "hybrid",
) -> DossierPayload:
    """Assemble a complete, temporally sound pre-recall vigilance dossier payload."""
    resolved_settings = settings or get_settings()
    k_number, product_code, brand_or_oem = parse_entity_query_input(entity_query)

    entity = repo.resolve_entity(
        k_number=k_number,
        product_code=product_code,
        brand_or_oem=brand_or_oem,
        as_of_date=as_of_date,
    )
    if _is_entity_unmatched(entity):
        raise LookupError(f"No matching device entity found for query: {entity_query!r}")
    assert entity is not None

    # Determine entity scoping for timeline, recalls, clustering, and scoped search
    entity_k_numbers = [k_number] if k_number else list(entity.k_numbers)
    scoped_pc: ProductCode | None = product_code
    if scoped_pc is None and len(entity.product_codes) == 1:
        cand_pc = entity.product_codes[0].strip().upper()
        if cand_pc in _VALID_PRODUCT_CODES:
            scoped_pc = cast(ProductCode, cand_pc)
    scoped_oem = entity.canonical_oem or brand_or_oem or None

    timeline = repo.get_timeline(
        entity_k_numbers=[k_number] if k_number else [],
        product_code=product_code,
        canonical_oem=scoped_oem,
        as_of_date=as_of_date,
    )
    linked_recalls = repo.get_linked_recalls(
        entity_k_numbers=entity_k_numbers,
        product_code=scoped_pc,
        canonical_oem=scoped_oem,
        as_of_date=as_of_date,
    )

    filter_k = k_number
    if filter_k is None and len(entity.k_numbers) == 1 and not brand_or_oem:
        filter_k = entity.k_numbers[0]
    filter_oem = None if filter_k else scoped_oem

    clean_query = (search_query or "").strip()
    scope_filters = SearchFilters(
        k_number=filter_k,
        product_code=scoped_pc,
        brand_or_oem=filter_oem,
        as_of_date=as_of_date,
        query_text=clean_query,
        limit=sample_limit,
    )

    asof_events = repo.get_asof_events(scope_filters, limit=250)

    builder = cluster_builder or _get_default_cluster_builder()
    active_labeler = labeler if labeler is not None else _get_default_labeler(resolved_settings)
    clusters = builder(asof_events, max_clusters=max_clusters, labeler=active_labeler)

    if clean_query:
        active_retriever = (
            retriever
            if retriever is not None
            else _get_default_retriever(repo=repo, settings=resolved_settings)
        )
        search_resp = active_retriever.search(scope_filters, mode=retrieval_mode)
        sample_hits = list(search_resp.hits[:sample_limit])
    else:
        sample_hits = [_event_to_recent_hit(ev) for ev in asof_events[:sample_limit]]

    watermark_key = repo.get_watermark_for_date(as_of_date) if as_of_date else None
    payload = DossierPayload(
        generated_at=datetime.now(UTC),
        as_of_date=as_of_date,
        entity=entity,
        timeline=timeline,
        clusters=clusters,
        linked_recalls=linked_recalls,
        sample_hits=sample_hits,
        search_query=clean_query,
        data_caveats=list(DEFAULT_DATA_CAVEATS),
    )
    payload_id = id(payload)
    _PAYLOAD_WATERMARKS[payload_id] = watermark_key
    weakref.finalize(payload, _PAYLOAD_WATERMARKS.pop, payload_id, None)
    return payload


def _md_escape(text: str) -> str:
    return " ".join(text.replace("|", "\\|").splitlines()).strip()


def _truncate(text: str, max_len: int = 360) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rstrip() + "…"


def _resolve_executive_metadata(
    payload: DossierPayload,
    watermark_key: int | None = None,
) -> dict[str, Any]:
    """Compute regulatory-writer executive metadata fields for HTML/PDF and Markdown export."""
    ent = payload.entity
    resolved_wm = (
        watermark_key
        if watermark_key is not None
        else _PAYLOAD_WATERMARKS.get(id(payload))
    )

    raw_slug = (
        (ent.k_numbers[0] if ent.k_numbers else "")
        or ent.canonical_oem
        or ent.query_input
        or "DEVICE"
    )
    slug = _SAFE_DOC_SLUG_RE.sub("-", raw_slug.upper()).strip("-")[:18] or "DEVICE"
    date_part = (payload.as_of_date or payload.generated_at.date()).strftime("%Y%m%d")
    digest_seed = (
        f"{ent.query_input}|{ent.canonical_oem}|{date_part}|"
        f"{ent.total_mdrs_as_of}|{resolved_wm}|{payload.search_query}"
    )
    short_hash = hashlib.sha256(digest_seed.encode("utf-8")).hexdigest()[:8].upper()
    doc_id = f"REVAMP-CER-{slug}-{date_part}-{short_hash}"

    as_of_label = payload.as_of_date.isoformat() if payload.as_of_date else "Latest Available"
    if resolved_wm is not None:
        watermark_label = f"mdr_text_key <= #{resolved_wm:,}"
    elif payload.as_of_date is not None:
        watermark_label = "Date-bounded (no sequence watermark)"
    else:
        watermark_label = "Unbounded (latest corpus)"

    prov_sources = sorted(
        {str(p.get("source", "")).strip() for p in ent.provenance if p.get("source")}
    )
    prov_parts: list[str] = []
    if ent.k_numbers:
        prov_parts.append(f"{len(ent.k_numbers)} 510(k)/PMA")
    if ent.oem_aliases:
        prov_parts.append(f"{len(ent.oem_aliases)} OEM aliases")
    if prov_sources:
        prov_parts.append(f"sources: {', '.join(prov_sources[:3])}")
    provenance_summary = " · ".join(prov_parts) if prov_parts else "Direct FDA entity scope"

    total_quotes = sum(len(cl.quotes) for cl in payload.clusters)
    verified_quotes = sum(1 for cl in payload.clusters for q in cl.quotes if q.verified)
    if total_quotes == 0:
        g4_passed = None
        g4_attestation = "N/A"
    elif verified_quotes == total_quotes:
        g4_passed = True
        g4_attestation = (
            f"PASS — Gate G4 100% Verbatim Span Verified ({verified_quotes}/{total_quotes} spans)"
        )
    else:
        g4_passed = False
        pct = (verified_quotes / total_quotes) * 100.0
        g4_attestation = (
            f"PARTIAL — {verified_quotes}/{total_quotes} Verbatim Spans Verified ({pct:.1f}%)"
        )

    return {
        "doc_id": doc_id,
        "generated_utc": payload.generated_at.strftime("%Y-%m-%d %H:%M UTC"),
        "as_of_label": as_of_label,
        "watermark_key": resolved_wm,
        "watermark_label": watermark_label,
        "scope_label": _SCOPE_CODES_LABEL,
        "active_product_codes": ", ".join(ent.product_codes) if ent.product_codes else "All",
        "provenance_summary": provenance_summary,
        "g4_passed": g4_passed,
        "g4_attestation": g4_attestation,
        "verified_quotes": verified_quotes,
        "total_quotes": total_quotes,
    }


def render_markdown(
    payload: DossierPayload,
    *,
    watermark_key: int | None = None,
) -> str:
    """Render a `DossierPayload` as EU MDR CER/PSUR appendix-ready Markdown."""
    ent = payload.entity
    meta = _resolve_executive_metadata(payload, watermark_key=watermark_key)
    title_target = ent.canonical_oem or ent.query_input

    lines: list[str] = [
        f"# FDA MAUDE Hardware Vigilance & Pre-Recall Dossier — {title_target}",
        "",
        f"- **Document ID:** `{meta['doc_id']}`",
        f"- **Generated:** {meta['generated_utc']}",
        f"- **As-Of Temporal Cutoff:** `{meta['as_of_label']}` (`{meta['watermark_label']}`)",
        f"- **Dataset Scope:** `{meta['scope_label']}` (Active: `{meta['active_product_codes']}`)",
        f"- **Entity Provenance Summary:** {_md_escape(meta['provenance_summary'])}",
        f"- **Gate G4 Attestation:** {meta['g4_attestation']}",
        f"- **Query Input:** `{ent.query_input}`",
        f"- **Total Clean MDRs As-Of Cutoff:** `{ent.total_mdrs_as_of:,}`",
    ]
    if payload.search_query:
        lines.append(f"- **Scoped Evidence Query:** `{payload.search_query}`")
    lines.append("")

    # 1. Resolved Device Entity & Provenance
    lines.extend(
        [
            "## 1. Resolved Device Entity & Provenance",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Canonical OEM | {_md_escape(ent.canonical_oem or 'Unresolved')} |",
            f"| 510(k) / PMA Numbers | {', '.join(f'`{k}`' for k in ent.k_numbers) or '—'} |",
            f"| Product Codes | {', '.join(f'`{c}`' for c in ent.product_codes) or '—'} |",
            f"| Brand Names | {_md_escape(', '.join(ent.brand_names[:10])) or '—'} |",
            f"| Model Numbers | {_md_escape(', '.join(ent.model_numbers[:12])) or '—'} |",
            f"| Catalog Numbers | {_md_escape(', '.join(ent.catalog_numbers[:12])) or '—'} |",
            f"| Merged OEM Aliases | {_md_escape(', '.join(ent.oem_aliases[:12])) or '—'} |",
            f"| Clean MDR Volume (As-Of) | {ent.total_mdrs_as_of:,} |",
            "",
        ]
    )

    if ent.provenance:
        lines.extend(
            [
                "### Resolution Provenance",
                "",
                "| Source | Reference | Detail |",
                "| --- | --- | --- |",
            ]
        )
        for prov in ent.provenance:
            src = _md_escape(prov.get("source", ""))
            ref = _md_escape(prov.get("ref", ""))
            detail = _md_escape(prov.get("detail", ""))
            lines.append(f"| `{src}` | `{ref}` | {detail} |")
        lines.append("")

    # 2. Linked Class I / II Recalls
    lines.extend(["## 2. Linked FDA Class I / II Recalls & Prior MDRs", ""])
    if payload.linked_recalls:
        lines.extend(
            [
                "| Class | Recall Z-Number | RES Event | Initiation Date | Precursor MDRs | "
                "First MDR on file | Months of prior reports | Root Cause |",
                "| --- | --- | --- | --- | ---: | --- | ---: | --- |",
            ]
        )
        for rec in payload.linked_recalls:
            init_str = rec.initiation_date.isoformat() if rec.initiation_date else "—"
            first_str = rec.first_precursor_date.isoformat() if rec.first_precursor_date else "—"
            lead_str = f"{rec.lead_time_months:.1f}" if rec.lead_time_months is not None else "—"
            lines.append(
                f"| {_md_escape(rec.classification or '—')} | `{rec.recall_number}` | "
                f"`{rec.res_event_number}` | {init_str} | {rec.precursor_count:,} | "
                f"{first_str} | {lead_str} | {_md_escape(rec.root_cause_description or '—')} |"
            )
        lines.append("")
        for rec in payload.linked_recalls:
            lead_note = (
                f" *(First MDR on file {rec.lead_time_months:.1f} months before initiation)*"
                if rec.lead_time_months is not None
                else ""
            )
            lines.append(
                f"- **`{rec.recall_number}` ({rec.classification or 'Recall'})**{lead_note}: "
                f"{_md_escape(rec.reason_for_recall or 'No reason description provided.')}"
            )
        lines.append("")
    else:
        lines.extend(
            [
                "_No linked FDA Class I/II recalls matched this device scope as of cutoff._",
                "",
            ]
        )

    # 3. Failure-Mode Clusters
    lines.extend(["## 3. Verified Failure-Mode Clusters", ""])
    if payload.clusters:
        lines.extend(
            [
                "| Cluster | Events | Share | Top Extracted Codes | Labeling |",
                "| --- | ---: | ---: | --- | --- |",
            ]
        )
        for cl in payload.clusters:
            codes_str = ", ".join(f"`{c}`" for c in cl.top_codes[:6]) or "—"
            lines.append(
                f"| {_md_escape(cl.label)} | {cl.event_count:,} | {cl.share_pct:.1f}% | "
                f"{codes_str} | `{cl.labeled_by}` |"
            )
        lines.append("")

        for cl in payload.clusters:
            lines.append(
                f"### {cl.label} ({cl.event_count:,} events · {cl.share_pct:.1f}%)"
            )
            if cl.summary:
                lines.append("")
                lines.append(cl.summary)
            if cl.quotes:
                lines.append("")
                for q in cl.quotes:
                    badge = "VERIFIED" if q.verified else "UNVERIFIED"
                    ref = q.report_number or q.mdr_report_key
                    lines.append(
                        f"> \"{_md_escape(q.quote)}\"  \n"
                        f"> — Report `{ref}` (`{q.date_received.isoformat()}`, "
                        f"offsets `{q.char_start}:{q.char_end}`, **{badge}**)"
                    )
                    lines.append("")
            else:
                lines.append("")
    else:
        lines.extend(["_No failure clusters available for the current scope._", ""])

    # 4. Monthly Adverse Event Timeline
    lines.extend(["## 4. Monthly Adverse Event Timeline", ""])
    if payload.timeline:
        lines.extend(
            [
                "| Period | MDR Count | Event Type Breakdown |",
                "| --- | ---: | --- |",
            ]
        )
        for bucket in payload.timeline:
            breakdown = ", ".join(
                f"{ev_t}: {cnt}" for ev_t, cnt in sorted(bucket.event_types.items())
            )
            lines.append(f"| `{bucket.period}` | {bucket.count:,} | {_md_escape(breakdown)} |")
        lines.append("")
    else:
        lines.extend(["_No timeline buckets recorded within the as-of cutoff._", ""])

    # 5. Scoped Evidence Excerpts
    heading = (
        f"## 5. Scoped Evidence Excerpts (Query: `{payload.search_query}`)"
        if payload.search_query
        else "## 5. Recent Clean As-Of Evidence Excerpts"
    )
    lines.extend([heading, ""])
    if payload.sample_hits:
        lines.extend(
            [
                "| Report Number | Date Received | Type | K-Number | Codes | Verbatim Excerpt |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for hit in payload.sample_hits:
            ref = hit.report_number or hit.mdr_report_key
            codes = ", ".join(f"`{c}`" for c in hit.extracted_codes[:4]) or "—"
            excerpt = _md_escape(_truncate(hit.earliest_description, 260))
            lines.append(
                f"| `{ref}` | `{hit.date_received.isoformat()}` | "
                f"{_md_escape(hit.event_type or '—')} | `{hit.pma_pmn_number or '—'}` | "
                f"{codes} | {excerpt} |"
            )
        lines.append("")
    else:
        lines.extend(["_No matching evidence excerpts found for this scope._", ""])

    # 6. Methodology & Data Integrity Caveats
    lines.extend(["## 6. FDA MAUDE Data Caveats & Temporal Integrity", ""])
    for caveat in payload.data_caveats:
        lines.append(f"- {caveat}")
    lines.append("")

    return "\n".join(lines)


def render_html(
    payload: DossierPayload,
    *,
    watermark_key: int | None = None,
) -> str:
    """Render a print-grade Jinja2 HTML dossier ready for headless Chrome PDF export."""
    template = _jinja_env.get_template("dossier.html")
    max_timeline_count = max((b.count for b in payload.timeline), default=1) or 1
    meta = _resolve_executive_metadata(payload, watermark_key=watermark_key)
    return template.render(
        payload=payload,
        max_timeline_count=max_timeline_count,
        **meta,
    )
