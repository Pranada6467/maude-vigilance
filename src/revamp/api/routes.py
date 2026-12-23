"""API route handlers for Revamp (MAUDE Vigilance)."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date
from time import perf_counter
from typing import Annotated, Any, Literal, cast

from fastapi import APIRouter, HTTPException, Query, Request, Response

from revamp.api.schemas import (
    EntityResolveResponse,
    HealthResponse,
    SearchCompareRequest,
    SearchCompareResponse,
    SearchRequest,
    TopEntitiesResponse,
    TopEntityItem,
    UsageEventResponse,
    UsageSummaryResponse,
)
from revamp.config import Settings
from revamp.db.protocol import Repository
from revamp.dossier.pdf import render_pdf_from_html, resolve_chrome_binary
from revamp.dossier.renderer import (
    build_dossier_payload,
    parse_entity_query_input,
    render_html,
    render_markdown,
)
from revamp.models import (
    EvalReport,
    FailureCluster,
    ProductCode,
    SearchFilters,
    SearchResponse,
    UsageEventCreate,
)

router = APIRouter(prefix="/api", tags=["revamp"])

_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_VALID_PRODUCT_CODES: frozenset[str] = frozenset({"FRN", "CBK", "OWB"})


def _get_repo(request: Request) -> Repository:
    return cast(Repository, request.app.state.repo)


def _get_settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


def _get_retriever(request: Request) -> Any:
    retriever = getattr(request.app.state, "retriever", None)
    if retriever is not None:
        return retriever
    from revamp.retrieval.embeddings import get_embedder
    from revamp.retrieval.hybrid import HybridRetriever

    settings = _get_settings(request)
    repo = _get_repo(request)
    embedder = get_embedder(settings, allow_fallback=True)
    retriever = HybridRetriever(repo=repo, embedder=embedder)
    request.app.state.retriever = retriever
    return retriever


def _get_labeler(request: Request) -> Any:
    labeler = getattr(request.app.state, "labeler", None)
    if labeler is not None:
        return labeler
    from revamp.llm.cluster_labeler import ClusterLabeler

    settings = _get_settings(request)
    labeler = ClusterLabeler(settings=settings)
    request.app.state.labeler = labeler
    return labeler


def _get_cluster_builder(request: Request) -> Callable[..., list[FailureCluster]]:
    builder = getattr(request.app.state, "cluster_builder", None)
    if builder is not None:
        return cast(Callable[..., list[FailureCluster]], builder)
    from revamp.retrieval.clusters import build_failure_clusters

    return build_failure_clusters


def _get_query_parser(request: Request) -> Callable[..., SearchFilters]:
    parser = getattr(request.app.state, "query_parser", None)
    if parser is not None:
        return cast(Callable[..., SearchFilters], parser)
    from revamp.llm.query_parser import parse_query_to_filters

    return parse_query_to_filters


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
    if upper not in _VALID_PRODUCT_CODES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported product_code {raw!r}; expected one of FRN, CBK, OWB.",
        )
    return cast(ProductCode, upper)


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

    latest_eval = repo.get_latest_eval_run()
    eval_summary: dict[str, Any] | None = None
    if latest_eval is not None:
        eval_summary = {
            "run_id": latest_eval.run_id,
            "created_at": latest_eval.created_at.isoformat(),
            "passed_all_gates": latest_eval.passed_all_gates,
            "gates": {g.gate_id: g.passed for g in latest_eval.gates},
            "ablations": latest_eval.ablations,
        }

    top_entities = repo.list_top_entities(limit=200)
    return HealthResponse(
        status="ok",
        backend=repo.backend_name(),
        product_codes=list(settings.product_codes),
        chrome_available=_is_chrome_available(settings),
        latest_eval_summary=eval_summary,
        top_entity_count=len(top_entities),
    )


@router.get("/entities/top", response_model=TopEntitiesResponse)
def get_top_entities(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    product_code: Annotated[str | None, Query()] = None,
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
    k_number: Annotated[str | None, Query()] = None,
    product_code: Annotated[str | None, Query()] = None,
    brand_or_oem: Annotated[str | None, Query()] = None,
    query: Annotated[str | None, Query()] = None,
    as_of_date: Annotated[date | None, Query()] = None,
) -> EntityResolveResponse:
    """Resolve a device entity and load its as-of timeline, failure clusters, and linked recalls."""
    repo = _get_repo(request)

    norm_k = k_number.strip().upper() if k_number and k_number.strip() else None
    norm_pc = _normalize_product_code(product_code)
    norm_oem = brand_or_oem.strip() if brand_or_oem and brand_or_oem.strip() else None

    if not (norm_k or norm_pc or norm_oem) and query and query.strip():
        norm_k, norm_pc, norm_oem = parse_entity_query_input(query)

    if not (norm_k or norm_pc or norm_oem):
        raise HTTPException(
            status_code=400,
            detail="Provide at least one of k_number, product_code, brand_or_oem, or query.",
        )

    entity = repo.resolve_entity(
        k_number=norm_k,
        product_code=norm_pc,
        brand_or_oem=norm_oem,
        as_of_date=as_of_date,
    )
    if entity is None or (
        entity.total_mdrs_as_of == 0
        and not entity.provenance
        and not entity.canonical_oem
        and not entity.product_codes
    ):
        raise HTTPException(status_code=404, detail="No matching device entity found.")

    entity_ks = [norm_k] if norm_k else list(entity.k_numbers)
    scoped_pc: ProductCode | None = norm_pc
    if scoped_pc is None and len(entity.product_codes) == 1:
        cand_pc = entity.product_codes[0].strip().upper()
        if cand_pc in _VALID_PRODUCT_CODES:
            scoped_pc = cast(ProductCode, cand_pc)
    scoped_oem = entity.canonical_oem or norm_oem or None

    timeline = repo.get_timeline(
        entity_k_numbers=[norm_k] if norm_k else [],
        product_code=norm_pc,
        canonical_oem=scoped_oem,
        as_of_date=as_of_date,
    )
    linked_recalls = repo.get_linked_recalls(
        entity_k_numbers=entity_ks,
        product_code=scoped_pc,
        canonical_oem=scoped_oem,
        as_of_date=as_of_date,
    )

    filter_k = norm_k
    if filter_k is None and len(entity.k_numbers) == 1 and not norm_oem:
        filter_k = entity.k_numbers[0]
    filter_oem = None if filter_k else scoped_oem

    scope_filters = SearchFilters(
        k_number=filter_k,
        product_code=scoped_pc,
        brand_or_oem=filter_oem,
        as_of_date=as_of_date,
        limit=250,
    )
    asof_events = repo.get_asof_events(scope_filters, limit=250)

    builder = _get_cluster_builder(request)
    labeler = _get_labeler(request)
    clusters = builder(asof_events, max_clusters=6, labeler=labeler)

    watermark = repo.get_watermark_for_date(as_of_date) if as_of_date else None
    return EntityResolveResponse(
        entity=entity,
        timeline=timeline,
        clusters=clusters,
        linked_recalls=linked_recalls,
        as_of_watermark_key=watermark,
    )


def _build_search_filters(
    request: Request,
    payload: SearchRequest | SearchCompareRequest,
) -> SearchFilters:
    settings = _get_settings(request)
    base_filters = SearchFilters(
        k_number=payload.k_number.strip().upper() if payload.k_number else None,
        product_code=payload.product_code,
        brand_or_oem=payload.brand_or_oem.strip() if payload.brand_or_oem else None,
        as_of_date=payload.as_of_date,
        query_text=payload.query_text.strip(),
        exact_codes=[c.strip() for c in payload.exact_codes if c.strip()],
        exclude_terms=[t.strip() for t in payload.exclude_terms if t.strip()],
        event_types=[e.strip() for e in payload.event_types if e.strip()],
        limit=payload.limit,
    )
    if payload.raw_query.strip():
        from revamp.llm.query_parser import enforce_caller_scope

        parser = _get_query_parser(request)
        parsed = parser(payload.raw_query.strip(), defaults=base_filters, settings=settings)
        # `app.state.query_parser` is replaceable, so the caller's scope is enforced here too.
        return enforce_caller_scope(parsed, base_filters)
    return base_filters


def _hit_matches_any_code(hit: Any, query_codes: list[str]) -> bool:
    if not query_codes:
        return False
    hit_codes_upper = {c.strip().upper() for c in getattr(hit, "extracted_codes", []) if c}
    haystack = " ".join(
        part
        for part in (
            getattr(hit, "pma_pmn_number", "") or "",
            getattr(hit, "model_number", "") or "",
            getattr(hit, "catalog_number", "") or "",
            getattr(hit, "earliest_description", "") or "",
        )
        if part
    ).upper()
    for code in query_codes:
        up = code.strip().upper()
        if up and (up in hit_codes_upper or up in haystack):
            return True
    return False


def _execute_retriever_mode(
    retriever: Any,
    filters: SearchFilters,
    mode: str,
) -> SearchResponse:
    """Run a retrieval mode, falling back gracefully from `hybrid_rerank` if unsupported."""
    try:
        return cast(SearchResponse, retriever.search(filters, mode=mode))
    except ValueError:
        if mode == "hybrid_rerank":
            return cast(SearchResponse, retriever.search(filters, mode="hybrid"))
        raise


@router.post("/search", response_model=SearchResponse)
def search_events(request: Request, payload: SearchRequest) -> SearchResponse:
    """Run scoped as-of hybrid RRF or single-channel ablation search over clean MAUDE reports."""
    repo = _get_repo(request)
    filters = _build_search_filters(request, payload)

    retriever = _get_retriever(request)
    response = _execute_retriever_mode(retriever, filters, payload.mode)

    if payload.invite_code.strip():
        repo.log_usage_event(
            UsageEventCreate(
                invite_code=payload.invite_code.strip(),
                event_type="search",
                query_text=payload.raw_query.strip() or filters.query_text,
                filters={
                    **filters.model_dump(mode="json"),
                    "mode": payload.mode,
                },
                result_ids=[h.mdr_report_key for h in response.hits[:25]],
            )
        )

    return response


@router.post("/search/compare", response_model=SearchCompareResponse)
def compare_search_modes(request: Request, payload: SearchCompareRequest) -> SearchCompareResponse:
    """Run multiple retrieval modes side-by-side on the same query and as-of watermark."""
    from revamp.retrieval.hybrid import extract_device_codes

    repo = _get_repo(request)
    filters = _build_search_filters(request, payload)
    retriever = _get_retriever(request)

    ordered_modes: list[str] = []
    for mode_name in payload.modes or ["hybrid", "dense", "bm25"]:
        if mode_name not in ordered_modes:
            ordered_modes.append(mode_name)
    if not ordered_modes:
        ordered_modes = ["hybrid", "dense", "bm25"]

    started = perf_counter()
    results: dict[str, SearchResponse] = {}
    watermark_key: int | None = None
    for mode_name in ordered_modes:
        mode_resp = _execute_retriever_mode(retriever, filters, mode_name)
        results[mode_name] = mode_resp
        if watermark_key is None and mode_resp.as_of_watermark_key is not None:
            watermark_key = mode_resp.as_of_watermark_key

    total_latency_ms = round((perf_counter() - started) * 1000.0, 2)

    query_codes: list[str] = []
    seen_codes: set[str] = set()
    for code in [
        *filters.exact_codes,
        *extract_device_codes(payload.raw_query.strip() or filters.query_text),
    ]:
        up = code.strip().upper()
        if up and up not in seen_codes:
            seen_codes.add(up)
            query_codes.append(up)

    # Compute 1-based rank per mode for every surfaced MDR key
    rank_maps: dict[str, dict[str, int]] = {}
    all_keys: list[str] = []
    seen_keys: set[str] = set()
    for mode_name in ordered_modes:
        mode_ranks: dict[str, int] = {}
        for idx, hit in enumerate(results[mode_name].hits, start=1):
            mode_ranks[hit.mdr_report_key] = idx
            if hit.mdr_report_key not in seen_keys:
                seen_keys.add(hit.mdr_report_key)
                all_keys.append(hit.mdr_report_key)
        rank_maps[mode_name] = mode_ranks

    rank_shifts: dict[str, dict[str, int | None]] = {
        key: {mode_name: rank_maps[mode_name].get(key) for mode_name in ordered_modes}
        for key in all_keys
    }

    in_all_modes = sum(
        1
        for key in all_keys
        if all(rank_maps[mode_name].get(key) is not None for mode_name in ordered_modes)
    )
    exact_code_match_counts: dict[str, int] = {
        mode_name: sum(
            1 for hit in results[mode_name].hits if _hit_matches_any_code(hit, query_codes)
        )
        for mode_name in ordered_modes
    }

    if payload.invite_code.strip():
        primary_hits = results[ordered_modes[0]].hits if ordered_modes else []
        repo.log_usage_event(
            UsageEventCreate(
                invite_code=payload.invite_code.strip(),
                event_type="search",
                query_text=payload.raw_query.strip() or filters.query_text,
                filters={
                    **filters.model_dump(mode="json"),
                    "compare_modes": ordered_modes,
                },
                result_ids=[h.mdr_report_key for h in primary_hits[:25]],
            )
        )

    return SearchCompareResponse(
        filters=filters,
        as_of_watermark_key=watermark_key,
        modes=ordered_modes,
        results=results,
        extracted_query_codes=query_codes,
        rank_shifts=rank_shifts,
        overlap_summary={
            "unique_hits": len(all_keys),
            "in_all_modes": in_all_modes,
            "exact_code_match_counts": exact_code_match_counts,
        },
        total_latency_ms=total_latency_ms,
    )


@router.get("/dossier")
def export_dossier(
    request: Request,
    k_number: Annotated[str | None, Query()] = None,
    product_code: Annotated[str | None, Query()] = None,
    brand_or_oem: Annotated[str | None, Query()] = None,
    query: Annotated[str | None, Query()] = None,
    as_of_date: Annotated[date | None, Query()] = None,
    query_text: Annotated[str | None, Query()] = None,
    format: Annotated[Literal["json", "markdown", "html", "pdf"], Query()] = "json",
    download: Annotated[bool, Query()] = False,
    invite_code: Annotated[str, Query()] = "",
) -> Any:
    """Build and export a pre-recall vigilance dossier as JSON, Markdown, HTML, or Chrome PDF."""
    repo = _get_repo(request)
    settings = _get_settings(request)

    norm_k = k_number.strip().upper() if k_number and k_number.strip() else None
    norm_pc = _normalize_product_code(product_code)
    norm_oem = brand_or_oem.strip() if brand_or_oem and brand_or_oem.strip() else None

    if not (norm_k or norm_pc or norm_oem) and query and query.strip():
        norm_k, norm_pc, norm_oem = parse_entity_query_input(query)

    if not (norm_k or norm_pc or norm_oem):
        raise HTTPException(
            status_code=400,
            detail="Provide at least one of k_number, product_code, brand_or_oem, or query.",
        )

    entity_query = {
        "k_number": norm_k,
        "product_code": norm_pc,
        "brand_or_oem": norm_oem,
    }

    retriever = _get_retriever(request) if (query_text and query_text.strip()) else None
    labeler = _get_labeler(request)
    builder = _get_cluster_builder(request)

    try:
        dossier = build_dossier_payload(
            repo=repo,
            entity_query=entity_query,
            as_of_date=as_of_date,
            search_query=query_text,
            retriever=retriever,
            labeler=labeler,
            settings=settings,
            cluster_builder=builder,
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

    watermark_key = repo.get_watermark_for_date(as_of_date) if as_of_date else None

    if format == "json":
        return dossier

    if format == "markdown":
        md_content = render_markdown(dossier, watermark_key=watermark_key)
        filename = _dossier_filename(norm_k, norm_pc, norm_oem, as_of_date, "md")
        return Response(
            content=md_content,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    html_content = render_html(dossier, watermark_key=watermark_key)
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
    """Return the latest persisted G0–G4 evaluation report, or a no-runs status."""
    repo = _get_repo(request)
    report = repo.get_latest_eval_run()
    if report is None:
        return {"status": "no_eval_runs"}
    return report


@router.post("/usage", response_model=UsageEventResponse)
def post_usage_event(request: Request, event: UsageEventCreate) -> UsageEventResponse:
    """Persist a client telemetry or relevance feedback event."""
    repo = _get_repo(request)
    event_id = repo.log_usage_event(event)
    return UsageEventResponse(event_id=event_id)


@router.get("/usage/summary", response_model=UsageSummaryResponse)
def get_usage_summary(request: Request) -> UsageSummaryResponse:
    """Return aggregate usage telemetry and feedback vote counts directly from the DB."""
    repo = _get_repo(request)
    return UsageSummaryResponse.model_validate(repo.get_usage_summary())
