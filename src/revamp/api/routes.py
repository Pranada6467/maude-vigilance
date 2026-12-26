"""API route handlers for MAUDE Vigilance."""

from __future__ import annotations

import re
from datetime import date
from time import perf_counter
from typing import Annotated, Any, Literal, cast

from fastapi import APIRouter, HTTPException, Query, Request, Response

from revamp.api.schemas import (
    MAX_NAME_CHARS,
    MAX_QUERY_CHARS,
    EntityResolveResponse,
    HealthResponse,
    RankedReports,
    SearchCompareRequest,
    SearchCompareResponse,
    SearchRequest,
    TopEntitiesResponse,
    TopEntityItem,
    UsageEventResponse,
    UsageSummaryResponse,
)
from revamp.config import Settings
from revamp.db.repository import Repository
from revamp.dossier.pdf import render_pdf_from_html, resolve_chrome_binary
from revamp.dossier.renderer import (
    build_dossier_payload,
    parse_device_query,
    render_html,
    render_markdown,
)
from revamp.eval.report import load_published_reports
from revamp.evidence import VALID_PRODUCT_CODES, load_device_evidence
from revamp.ingest.codes import query_codes
from revamp.models import (
    EvalReport,
    ProductCode,
    SearchFilters,
    SearchHit,
    SearchResponse,
    UsageEventCreate,
)
from revamp.retrieval.embeddings import get_embedder
from revamp.retrieval.hybrid import HybridRetriever, matched_codes
from revamp.retrieval.query_parser import parse_query_deterministic

router = APIRouter(prefix="/api", tags=["revamp"])

# Reports each mode ranks before copies of a narrative are folded together
COMPARE_DEPTH = 50
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _get_repo(request: Request) -> Repository:
    return cast(Repository, request.app.state.repo)


def _get_settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


def _get_retriever(request: Request) -> Any:
    retriever = getattr(request.app.state, "retriever", None)
    if retriever is not None:
        return retriever
    retriever = HybridRetriever(_get_repo(request), get_embedder(_get_settings(request)))
    request.app.state.retriever = retriever
    return retriever


def _get_eval_report(request: Request, fingerprint: str | None = None) -> EvalReport | None:
    """Return a published run, else the latest stored one, if it scored exactly this data."""
    state = request.app.state
    repo = _get_repo(request)
    if not hasattr(state, "published_evals"):
        state.published_evals = load_published_reports()
    candidates = [run for run in (*state.published_evals, repo.get_latest_eval_run()) if run]
    if not candidates:
        return None
    served = fingerprint or repo.data_summary().fingerprint
    return next((run for run in candidates if run.db_sha256 == served), None)


def _is_chrome_available(settings: Settings) -> bool:
    try:
        resolve_chrome_binary(settings.chrome_bin or None)
        return True
    except RuntimeError:
        return False


def _normalize_product_code(raw: str | None) -> ProductCode | None:
    if not raw or not raw.strip():
        return None
    upper = raw.strip().upper()
    if upper not in VALID_PRODUCT_CODES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported product_code {raw!r}; expected one of FRN, CBK, OWB.",
        )
    return cast(ProductCode, upper)


def _usable_name(name: str | None) -> str | None:
    if name and not any(char.isalnum() for char in name):
        raise HTTPException(status_code=422, detail="A device name needs a letter or a digit.")
    return name


def _device_scope(
    k_number: str | None, product_code: str | None, brand_or_oem: str | None, query: str | None
) -> tuple[str | None, ProductCode | None, str | None]:
    norm_k = k_number.strip().upper() if k_number and k_number.strip() else None
    norm_pc = _normalize_product_code(product_code)
    norm_oem = brand_or_oem.strip() if brand_or_oem and brand_or_oem.strip() else None

    if not (norm_k or norm_pc or norm_oem) and query and query.strip():
        norm_k, norm_pc, norm_oem = parse_device_query(query)

    if not (norm_k or norm_pc or norm_oem):
        raise HTTPException(
            status_code=400,
            detail="Provide at least one of k_number, product_code, brand_or_oem, or query.",
        )
    return norm_k, norm_pc, _usable_name(norm_oem)


def _dossier_filename(
    k_number: str | None,
    product_code: str | None,
    brand_or_oem: str | None,
    as_of_date: date | None,
    ext: str,
) -> str:
    raw_target = k_number or brand_or_oem or product_code or "device"
    slug = _SAFE_SLUG_RE.sub("-", raw_target.strip()).strip("-")[:48] or "device"
    cutoff = as_of_date.isoformat() if as_of_date else "latest"
    return f"maude-dossier-{slug}-{cutoff}.{ext}"


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    """Return service health, storage backend, Chrome PDF readiness, and latest eval summary."""
    repo = _get_repo(request)
    settings = _get_settings(request)

    data = repo.data_summary()
    years = repo.complete_years()
    latest_eval = _get_eval_report(request, data.fingerprint)
    eval_summary: dict[str, Any] | None = None
    if latest_eval is not None:
        eval_summary = {
            "run_id": latest_eval.run_id,
            "created_at": latest_eval.created_at.isoformat(),
            "passed_all_gates": latest_eval.passed_all_gates,
            "gates": {g.gate_id: g.outcome for g in latest_eval.gates},
        }

    top_entities = repo.list_top_entities(limit=200)
    return HealthResponse(
        status="ok",
        backend=repo.backend_name(),
        product_codes=list(settings.product_codes),
        chrome_available=_is_chrome_available(settings),
        latest_eval_summary=eval_summary,
        top_entity_count=len(top_entities),
        searchable_reports=data.searchable,
        hidden_reports=data.hidden,
        complete_years=list(years) if years else None,
    )


@router.get("/entities/top", response_model=TopEntitiesResponse)
def get_top_entities(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    product_code: Annotated[str | None, Query(max_length=MAX_NAME_CHARS)] = None,
) -> TopEntitiesResponse:
    """List top resolved K-numbers and device entities ordered by clean MDR volume."""
    repo = _get_repo(request)
    norm_pc = _normalize_product_code(product_code)
    rows = repo.list_top_entities(limit=limit, product_code=norm_pc)
    items = [TopEntityItem.model_validate(row) for row in rows]
    return TopEntitiesResponse(items=items, count=len(items))


@router.get("/entities/resolve", response_model=EntityResolveResponse)
def resolve_entity_endpoint(
    request: Request,
    k_number: Annotated[str | None, Query(max_length=MAX_NAME_CHARS)] = None,
    product_code: Annotated[str | None, Query(max_length=MAX_NAME_CHARS)] = None,
    brand_or_oem: Annotated[str | None, Query(max_length=MAX_NAME_CHARS)] = None,
    query: Annotated[str | None, Query(max_length=MAX_NAME_CHARS)] = None,
    as_of_date: Annotated[date | None, Query()] = None,
) -> EntityResolveResponse:
    """Resolve a device entity and load its as-of timeline, failure clusters, and linked recalls."""
    repo = _get_repo(request)

    norm_k, norm_pc, norm_oem = _device_scope(k_number, product_code, brand_or_oem, query)

    try:
        evidence = load_device_evidence(
            repo,
            k_number=norm_k,
            product_code=norm_pc,
            brand_or_oem=norm_oem,
            as_of_date=as_of_date,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return EntityResolveResponse(
        entity=evidence.entity,
        timeline=evidence.timeline,
        clusters=evidence.clusters,
        linked_recalls=evidence.linked_recalls,
        as_of_watermark_key=evidence.watermark_key,
    )


def _build_search_filters(
    repo: Repository, payload: SearchRequest | SearchCompareRequest
) -> SearchFilters:
    base_filters = SearchFilters(
        k_number=payload.k_number.strip().upper() if payload.k_number else None,
        product_code=payload.product_code,
        brand_or_oem=(payload.brand_or_oem or "").strip() or None,
        as_of_date=payload.as_of_date,
        query_text=payload.query_text.strip(),
        exact_codes=[c.strip() for c in payload.exact_codes if c.strip()],
        exclude_terms=[t.strip() for t in payload.exclude_terms if t.strip()],
        event_types=[e.strip() for e in payload.event_types if e.strip()],
        limit=payload.limit,
    )
    if payload.raw_query.strip():
        try:
            base_filters = parse_query_deterministic(payload.raw_query, defaults=base_filters)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    # Last, so a name inside `raw_query` means the same as one given on its own.
    named = repo.name_scope(
        _usable_name(base_filters.brand_or_oem) or "", base_filters.as_of_date
    )
    return base_filters.model_copy(
        update={
            "brand_or_oem": named.text or None,
            "filed_as": named.filed_as,
            "is_manufacturer": named.is_manufacturer,
        }
    )


def _log_search(
    request: Request,
    payload: SearchRequest | SearchCompareRequest,
    filters: SearchFilters,
    mode: dict[str, Any],
    hits: list[SearchHit],
) -> None:
    """Record a search, but only for a visitor who gave an invite code."""
    if payload.invite_code.strip():
        _get_repo(request).log_usage_event(
            UsageEventCreate(
                invite_code=payload.invite_code.strip(),
                event_type="search",
                query_text=payload.raw_query.strip() or filters.query_text,
                filters={**filters.model_dump(mode="json"), **mode},
                result_ids=[hit.mdr_report_key for hit in hits[:25]],
            )
        )


def narrative_groups(
    descriptions: list[str], report_keys: list[str] | None = None
) -> list[list[int]]:
    """Keep every word, including negations. Never group missing narratives.

    With `report_keys`, a report without a narrative still matches itself in another list.
    """
    groups: dict[tuple[str, ...] | int | str, list[int]] = {}
    for index, description in enumerate(descriptions):
        words = tuple(re.findall(r"[^\W\d_]+", description.casefold()))
        alone = report_keys[index] if report_keys else index
        groups.setdefault(words or alone, []).append(index)
    return list(groups.values())


def _first_narratives(response: SearchResponse, count: int) -> RankedReports:
    """Keep the reports behind the first `count` different narratives, in rank order."""
    groups = narrative_groups([hit.earliest_description for hit in response.hits])[:count]
    kept = sorted(index for group in groups for index in group)
    position = {index: place for place, index in enumerate(kept)}
    return RankedReports(
        **response.model_dump(exclude={"filters", "hits"}),
        filters=response.filters.model_copy(update={"limit": count}),
        hits=[response.hits[index] for index in kept],
        narrative_groups=[[position[index] for index in group] for group in groups],
    )


@router.post("/search", response_model=RankedReports)
def search_events(request: Request, payload: SearchRequest) -> RankedReports:
    """Run scoped as-of hybrid or single-channel ablation search over clean MAUDE reports."""
    filters = _build_search_filters(_get_repo(request), payload)

    retriever = _get_retriever(request)
    response = retriever.search(filters, mode=payload.mode)

    _log_search(request, payload, filters, {"mode": payload.mode}, response.hits)
    return RankedReports(
        **response.model_dump(),
        narrative_groups=narrative_groups([hit.earliest_description for hit in response.hits]),
    )


@router.post("/search/compare", response_model=SearchCompareResponse)
def compare_search_modes(request: Request, payload: SearchCompareRequest) -> SearchCompareResponse:
    """Run multiple retrieval modes side-by-side on the same query and as-of watermark."""
    filters = _build_search_filters(_get_repo(request), payload)
    retriever = _get_retriever(request)

    ordered_modes = list(dict.fromkeys(payload.modes or ["hybrid", "dense", "bm25"]))

    started = perf_counter()
    # Search deeper than the page, so copies of one narrative do not use up its places.
    deep_filters = filters.model_copy(update={"limit": max(filters.limit, COMPARE_DEPTH)})
    results: dict[str, RankedReports] = {}
    rank_maps: dict[str, dict[str, int]] = {}
    watermark_key: int | None = None
    for mode_name in ordered_modes:
        mode_resp = retriever.search(deep_filters, mode=mode_name)
        rank_maps[mode_name] = {
            hit.mdr_report_key: rank for rank, hit in enumerate(mode_resp.hits, start=1)
        }
        results[mode_name] = _first_narratives(mode_resp, filters.limit)
        if watermark_key is None and mode_resp.as_of_watermark_key is not None:
            watermark_key = mode_resp.as_of_watermark_key

    total_latency_ms = round((perf_counter() - started) * 1000.0, 2)

    typed_codes = query_codes(filters.query_text)
    codes = list(dict.fromkeys([*(c.strip().upper() for c in filters.exact_codes), *typed_codes]))

    # 1-based rank of each shown report in every mode, or None where that mode did not return it
    shown = [(mode_name, hit) for mode_name, result in results.items() for hit in result.hits]
    all_keys = list(dict.fromkeys(hit.mdr_report_key for _, hit in shown))
    rank_shifts = {
        key: {mode_name: ranks.get(key) for mode_name, ranks in rank_maps.items()}
        for key in all_keys
    }
    narratives = narrative_groups(
        [hit.earliest_description for _, hit in shown], [hit.mdr_report_key for _, hit in shown]
    )
    in_all_modes = sum(
        len({shown[i][0] for i in group}) == len(ordered_modes) for group in narratives
    )
    exact_code_match_counts: dict[str, int] = {
        mode_name: sum(
            bool(matched_codes(results[mode_name].hits[group[0]], codes))
            for group in results[mode_name].narrative_groups
        )
        for mode_name in ordered_modes
    }

    _log_search(
        request,
        payload,
        filters,
        {"compare_modes": ordered_modes},
        results[ordered_modes[0]].hits,
    )

    return SearchCompareResponse(
        filters=filters,
        as_of_watermark_key=watermark_key,
        modes=ordered_modes,
        results=results,
        extracted_query_codes=codes,
        rank_shifts=rank_shifts,
        overlap_summary={
            "unique_narratives": len(narratives),
            "in_all_modes": in_all_modes,
            "exact_code_match_counts": exact_code_match_counts,
        },
        total_latency_ms=total_latency_ms,
    )


@router.get("/dossier")
def export_dossier(
    request: Request,
    k_number: Annotated[str | None, Query(max_length=MAX_NAME_CHARS)] = None,
    product_code: Annotated[str | None, Query(max_length=MAX_NAME_CHARS)] = None,
    brand_or_oem: Annotated[str | None, Query(max_length=MAX_NAME_CHARS)] = None,
    query: Annotated[str | None, Query(max_length=MAX_NAME_CHARS)] = None,
    as_of_date: Annotated[date | None, Query()] = None,
    query_text: Annotated[str | None, Query(max_length=MAX_QUERY_CHARS)] = None,
    mode: Annotated[Literal["hybrid", "bm25", "exact_code", "dense"], Query()] = "hybrid",
    format: Annotated[Literal["json", "markdown", "html", "pdf"], Query()] = "json",
    download: Annotated[bool, Query()] = False,
    invite_code: Annotated[str, Query(max_length=MAX_NAME_CHARS)] = "",
) -> Any:
    """Build and export a device dossier as JSON, Markdown, HTML, or Chrome PDF."""
    repo = _get_repo(request)
    settings = _get_settings(request)

    norm_k, norm_pc, norm_oem = _device_scope(k_number, product_code, brand_or_oem, query)

    retriever = _get_retriever(request) if (query_text and query_text.strip()) else None

    try:
        dossier = build_dossier_payload(
            repo=repo,
            k_number=norm_k,
            product_code=norm_pc,
            brand_or_oem=norm_oem,
            as_of_date=as_of_date,
            search_query=query_text,
            search_mode=mode,
            retriever=retriever,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if invite_code.strip():
        repo.log_usage_event(
            UsageEventCreate(
                invite_code=invite_code.strip(),
                event_type="pdf_export" if format == "pdf" else "dossier_view",
                query_text=(query_text or "").strip(),
                filters={
                    "k_number": norm_k,
                    "product_code": norm_pc,
                    "brand_or_oem": norm_oem,
                    "as_of_date": as_of_date.isoformat() if as_of_date else None,
                    "format": format,
                },
                result_ids=[h.mdr_report_key for h in dossier.sample_hits[:25]],
            )
        )

    if format == "json":
        return dossier

    if format == "markdown":
        md_content = render_markdown(dossier)
        filename = _dossier_filename(norm_k, norm_pc, norm_oem, as_of_date, "md")
        return Response(
            content=md_content,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    html_content = render_html(dossier)
    if format == "html":
        filename = _dossier_filename(norm_k, norm_pc, norm_oem, as_of_date, "html")
        disposition = "attachment" if download else "inline"
        return Response(
            content=html_content,
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": f'{disposition}; filename="{filename}"'},
        )

    try:
        pdf_bytes = render_pdf_from_html(
            html_content,
            chrome_bin=settings.chrome_bin or None,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    filename = _dossier_filename(norm_k, norm_pc, norm_oem, as_of_date, "pdf")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/eval/latest")
def get_latest_eval(request: Request) -> EvalReport | dict[str, str]:
    """Return the evaluation of the data being served, or a no-runs status."""
    report = _get_eval_report(request)
    if report is None:
        return {"status": "no_eval_runs"}
    return report


@router.post("/usage", response_model=UsageEventResponse)
def post_usage_event(request: Request, event: UsageEventCreate) -> UsageEventResponse:
    """Persist a client telemetry or relevance feedback event."""
    if not event.invite_code.strip():  # Without a code, nothing a visitor does is stored.
        return UsageEventResponse(event_id="", status="not_recorded")
    event_id = _get_repo(request).log_usage_event(event)
    return UsageEventResponse(event_id=event_id)


@router.get("/usage/summary", response_model=UsageSummaryResponse)
def get_usage_summary(request: Request) -> UsageSummaryResponse:
    """Return aggregate usage telemetry and feedback vote counts directly from the DB."""
    repo = _get_repo(request)
    return UsageSummaryResponse.model_validate(repo.get_usage_summary())
