"""Dossier payload assembly, Markdown export, and Jinja2 HTML rendering."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, cast

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from revamp.db.repository import Repository
from revamp.evidence import VALID_PRODUCT_CODES, load_device_evidence
from revamp.models import DossierPayload, ProductCode
from revamp.retrieval.hybrid import HybridRetriever, event_to_hit

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_K_NUMBER_RE = re.compile(r"^(?:K\d{6}|P\d{6}(?:/S\d+)?|DEN\d{6})$", re.IGNORECASE)
_SCOPE_CODES_LABEL = "FRN / CBK / OWB"
_SAFE_DOC_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")

COMPLETE_CAVEAT = (
    "Every Report, Some Hidden: The database holds every FDA MAUDE report received in {first}-"
    "{last} on these product codes. Reports whose text mentions a recall or correction are hidden "
    "and not counted here, so counts, percentages and charts are not FDA totals. The reports do "
    "not show that a recall was foreseeable."
)
DEFAULT_DATA_CAVEATS: tuple[str, ...] = (
    "Recall-Selected Sample: The supplied database holds a small part of FDA MAUDE, gathered "
    "mostly around devices that were later recalled. Counts, percentages and charts describe that "
    "sample. They are not FDA totals, and the reports do not show that a recall was foreseeable.",
    "Weekly openFDA Ingestion Lag: Public openFDA MAUDE files reflect periodic FDA batch releases "
    "rather than real-time complaint feeds; recent events may not yet be reflected.",
    "Passive Surveillance Denominator Caveat: FDA MAUDE is a passive adverse-event reporting "
    "system lacking installed-base or procedure denominators; event counts cannot be interpreted "
    "as failure rates or comparative device safety rankings.",
    "Earliest-Description Temporal Integrity Rule: Under an as-of cutoff date T, only reports "
    "with date_received < T and earliest_text_key <= watermark(T) (computed strictly over "
    "'Description of Event or Problem', excluding retrospective 'Additional Manufacturer "
    "Narrative' updates) are eligible. openFDA does not date narratives, so the watermark is an "
    "estimate: it can hide a text that was on file, or miss one added soon after filing.",
    "Mutable Field Quarantine (Box H9 / Remedial Action): Retrospective recall fields "
    "(removal_correction_number / Box H9, remedial_action, date_changed) are kept out of search, "
    "as-of views, and dossier narratives. Later edits to other fields cannot be detected.",
)

_jinja_env = Environment(
    loader=FileSystemLoader(str(_TEMPLATES_DIR)),
    autoescape=select_autoescape(enabled_extensions=("html", "xml")),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


_MODE_NAMES = {
    "hybrid": "hybrid search",
    "bm25": "keywords, BM25",
    "exact_code": "exact codes",
    "dense": "meaning, dense",
    "keyword_only": "keywords and exact codes",
}


def parse_device_query(query: str) -> tuple[str | None, ProductCode | None, str | None]:
    """Read one free-text device query as `(k_number, product_code, brand_or_oem)`."""
    text = query.strip()
    upper = text.upper()
    if _K_NUMBER_RE.match(upper):
        return upper, None, None
    if upper in VALID_PRODUCT_CODES:
        return None, cast(ProductCode, upper), None
    return None, None, text or None


def build_dossier_payload(
    repo: Repository,
    *,
    k_number: str | None = None,
    product_code: ProductCode | None = None,
    brand_or_oem: str | None = None,
    as_of_date: date | None = None,
    search_query: str | None = None,
    search_mode: str = "hybrid",
    retriever: HybridRetriever | None = None,
    sample_limit: int = 20,
) -> DossierPayload:
    """Assemble a dossier from evidence received before `as_of_date`.

    `search_query` picks the excerpts and needs a `retriever`. Without it they are the most recent
    reports.
    """
    evidence = load_device_evidence(
        repo,
        k_number=k_number,
        product_code=product_code,
        brand_or_oem=brand_or_oem,
        as_of_date=as_of_date,
    )
    clean_query = (search_query or "").strip()
    caveats = list(DEFAULT_DATA_CAVEATS)
    if years := repo.complete_years():
        caveats[0] = COMPLETE_CAVEAT.format(first=years[0], last=years[1])

    if clean_query:
        if retriever is None:
            raise ValueError("A dossier with a search query needs a retriever.")
        found = retriever.search(
            evidence.scope.model_copy(update={"query_text": clean_query, "limit": sample_limit}),
            search_mode,
        )
        search_mode = found.retrieval_mode  # Hybrid falls back to keywords without its model.
        sample_hits = found.hits
        caveats += found.notices
    else:
        sample_hits = [
            event_to_hit(ev, 1.0, {"recency": 1.0}) for ev in evidence.recent_events[:sample_limit]
        ]

    return DossierPayload(
        generated_at=datetime.now(UTC),
        as_of_date=as_of_date,
        as_of_watermark_key=evidence.watermark_key,
        entity=evidence.entity,
        timeline=evidence.timeline,
        clusters=evidence.clusters,
        linked_recalls=evidence.linked_recalls,
        sample_hits=sample_hits,
        search_query=clean_query,
        search_mode=search_mode,
        data_caveats=caveats,
    )


def _cluster_note(payload: DossierPayload) -> str:
    grouped = sum(cluster.event_count for cluster in payload.clusters)
    return (
        f"Grouped by rule from the {grouped:,} most recent reports in this scope. "
        "Percentages are shares of those reports, not failure rates."
    )


def _md_escape(text: str) -> str:
    return " ".join(text.replace("|", "\\|").splitlines()).strip()


def _md_code(text: str) -> str:
    """Show visitor text as inline code that cannot start a new line or close early."""
    return f"`{' '.join(text.replace('`', chr(39)).split())}`"


def _truncate(text: str, max_len: int = 360) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rstrip() + "…"


def _dossier_metadata(payload: DossierPayload) -> dict[str, Any]:
    """Compute the header fields shared by the HTML/PDF and Markdown exports."""
    ent = payload.entity
    watermark = payload.as_of_watermark_key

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
        f"{ent.total_mdrs_as_of}|{watermark}|{payload.search_query}|{payload.search_mode}"
    )
    short_hash = hashlib.sha256(digest_seed.encode("utf-8")).hexdigest()[:8].upper()
    doc_id = f"MAUDE-VIGILANCE-{slug}-{date_part}-{short_hash}"

    as_of_label = payload.as_of_date.isoformat() if payload.as_of_date else "Latest Available"
    if watermark is not None:
        watermark_label = f"mdr_text_key <= #{watermark:,}"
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
        prov_parts.append(f"{len(ent.oem_aliases)} company names on file")
    if prov_sources:
        prov_parts.append(f"sources: {', '.join(prov_sources[:3])}")
    provenance_summary = " · ".join(prov_parts) if prov_parts else "Direct FDA entity scope"

    total_quotes = sum(len(cl.quotes) for cl in payload.clusters)
    exact_quotes = sum(1 for cl in payload.clusters for q in cl.quotes if q.verified)
    quote_check = (
        f"{exact_quotes} of {total_quotes} quotes match the cited report character for character"
        if total_quotes
        else "No quotes shown"
    )

    return {
        "doc_id": doc_id,
        "generated_utc": payload.generated_at.strftime("%Y-%m-%d %H:%M UTC"),
        "as_of_label": as_of_label,
        "watermark_label": watermark_label,
        "scope_label": _SCOPE_CODES_LABEL,
        "active_product_codes": ", ".join(ent.product_codes) if ent.product_codes else "All",
        "provenance_summary": provenance_summary,
        "search_mode_name": _MODE_NAMES[payload.search_mode],
        "quote_check": quote_check,
    }


def render_markdown(payload: DossierPayload) -> str:
    """Render a `DossierPayload` as Markdown."""
    ent = payload.entity
    meta = _dossier_metadata(payload)
    title_target = ent.canonical_oem or ent.query_input

    lines: list[str] = [
        f"# MAUDE Vigilance Device Dossier — {title_target}",
        "",
        f"- **Document ID:** `{meta['doc_id']}`",
        f"- **Generated:** {meta['generated_utc']}",
        f"- **As-Of Temporal Cutoff:** `{meta['as_of_label']}` (`{meta['watermark_label']}`)",
        f"- **Dataset Scope:** `{meta['scope_label']}` (Active: `{meta['active_product_codes']}`)",
        f"- **Entity Provenance Summary:** {_md_escape(meta['provenance_summary'])}",
        f"- **Exact-Quote Check:** {meta['quote_check']}",
        f"- **Query Input:** {_md_code(ent.query_input)}",
        f"- **Searchable Reports Before Cutoff:** `{ent.total_mdrs_as_of:,}` "
        "(not an FDA total, see the data caveats)",
    ]
    if payload.search_query:
        lines.append(
            f"- **Scoped Evidence Query:** {_md_code(payload.search_query)} "
            f"({_MODE_NAMES[payload.search_mode]})"
        )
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
            f"| Company names on file | {_md_escape(', '.join(ent.oem_aliases[:12])) or '—'} |",
            f"| Searchable Reports | {ent.total_mdrs_as_of:,} |",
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

    # 2. Linked FDA Recalls
    lines.extend(["## 2. Linked FDA Recalls", ""])
    if payload.linked_recalls:
        lines.extend(
            [
                "| Class | Recall Z-Number | RES Event | Initiation Date | Root Cause "
                "| Why it is linked |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rec in payload.linked_recalls:
            init_str = rec.initiation_date.isoformat() if rec.initiation_date else "—"
            lines.append(
                f"| {_md_escape(rec.classification or '—')} | `{rec.recall_number}` | "
                f"`{rec.res_event_number}` | {init_str} | "
                f"{_md_escape(rec.root_cause_description or '—')} | "
                f"{_md_escape(rec.link_reason or '—')} |"
            )
        lines.append("")
        for rec in payload.linked_recalls:
            lines.append(
                f"- **`{rec.recall_number}` ({rec.classification or 'Recall'})**: "
                f"{_md_escape(rec.reason_for_recall or 'No reason description provided.')}"
            )
        lines.append("")
    else:
        lines.extend(
            [
                "_No linked FDA recalls matched this device scope as of cutoff._",
                "",
            ]
        )

    # 3. Failure-Mode Clusters
    lines.extend(["## 3. Failure-Mode Clusters", ""])
    if payload.clusters:
        lines.extend([_cluster_note(payload), ""])
        lines.extend(
            [
                "| Cluster | Reports | Share of grouped reports | Top Extracted Codes |",
                "| --- | ---: | ---: | --- |",
            ]
        )
        for cl in payload.clusters:
            codes_str = ", ".join(f"`{c}`" for c in cl.top_codes[:6]) or "—"
            lines.append(
                f"| {_md_escape(cl.label)} | {cl.event_count:,} | {cl.share_pct:.1f}% | "
                f"{codes_str} |"
            )
        lines.append("")

        for cl in payload.clusters:
            lines.append(
                f"### {cl.label} ({cl.event_count:,} reports · {cl.share_pct:.1f}%)"
            )
            if cl.summary:
                lines.append("")
                lines.append(cl.summary)
            if cl.quotes:
                lines.append("")
                for q in cl.quotes:
                    badge = "EXACT QUOTE" if q.verified else "NOT AN EXACT QUOTE"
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
    lines.extend(["## 4. Searchable Reports By Month Received", ""])
    if payload.timeline:
        lines.extend(
            [
                "| Month | Searchable reports | Event Type Breakdown |",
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
        lines.extend(["_No searchable reports before the cutoff._", ""])

    # 5. Scoped Evidence Excerpts
    heading = (
        f"## 5. Scoped Evidence Excerpts (Query: {_md_code(payload.search_query)})"
        if payload.search_query
        else "## 5. Most Recent Reports Before The Cutoff"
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


def render_html(payload: DossierPayload) -> str:
    """Render a print-grade Jinja2 HTML dossier ready for headless Chrome PDF export."""
    template = _jinja_env.get_template("dossier.html")
    max_timeline_count = max((b.count for b in payload.timeline), default=1) or 1
    meta = _dossier_metadata(payload)
    return template.render(
        payload=payload,
        max_timeline_count=max_timeline_count,
        cluster_note=_cluster_note(payload),
        **meta,
    )
