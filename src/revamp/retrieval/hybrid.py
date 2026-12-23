"""Hybrid multi-channel retrieval with Reciprocal Rank Fusion (BM25 + Exact Code + Dense)."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from time import perf_counter

from revamp.db.protocol import Repository
from revamp.ingest.codes import NUMERIC_SKU, numeric_codes
from revamp.models import MaudeEventRecord, SearchFilters, SearchHit, SearchResponse
from revamp.retrieval.embeddings import EmbeddingService, get_embedder
from revamp.retrieval.negation import negation_penalty
from revamp.retrieval.reranker import RerankerService, get_reranker

SUPPORTED_MODES = frozenset(
    {"hybrid", "hybrid_rrf", "hybrid_rerank", "bm25", "exact_code", "dense", "bm25_dense"}
)

DEFAULT_HYBRID_WEIGHTS: dict[str, float] = {
    "bm25": 0.25,
    "exact_code": 1.15,
    "dense": 1.0,
}

# Patterns for industrial / medical device codes, SKUs, error numbers, and acronyms.
_K_OR_PMA_RE = re.compile(r"\b(?:K\d{6}|P\d{6})\b", re.IGNORECASE)
_DOTTED_CODE_RE = re.compile(r"\b\d{2,5}(?:\.\d{1,5})+\b")
_HYPHEN_SKU_RE = re.compile(r"\b[A-Za-z]{1,6}(?:-[A-Za-z0-9]{1,8})+\b")
_ALNUM_MODEL_RE = re.compile(r"\b(?:[A-Za-z]{1,5}\d{2,6}[A-Za-z0-9]{0,4}|\d{2,5}[A-Za-z]{1,4})\b")
_FOUR_DIGIT_MODEL_RE = re.compile(r"(?<![-\d./])\b(\d{4})\b(?![-\d./])")
_NON_MODEL_NUMBER_PREFIX_RE = re.compile(
    r"\b(?:port|page|section|figure|fig|table|step|item|line|year|lot)\s+$",
    re.IGNORECASE,
)

_HARDWARE_ACRONYMS = frozenset(
    {
        "IFT",
        "IUI",
        "DLM",
        "LED",
        "DIMM",
        "LVP",
        "PCB",
        "PCU",
        "PCA",
        "PSU",
        "LCD",
        "OLED",
        "CPU",
        "UPS",
        "SPO2",
        "ETCO2",
        "PEEP",
        "BVM",
    }
)
# High-specificity hardware acronyms that do not substring-collide with common English words
# (unlike "LED" in "failed"/"called", "UPS" in "backups"/"setups", etc.).
_STRONG_HARDWARE_ACRONYMS = _HARDWARE_ACRONYMS - frozenset({"LED", "UPS", "PCA", "LCD", "CPU"})
_ACRONYM_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_HARDWARE_ACRONYMS)) + r")\b",
    re.IGNORECASE,
)
_STRONG_ACRONYM_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_STRONG_HARDWARE_ACRONYMS)) + r")\b",
    re.IGNORECASE,
)


def _numeric_tokens(text: str) -> Iterator[str]:
    for _, match in numeric_codes(text):
        yield match[1]
    for match in NUMERIC_SKU.finditer(text):
        yield match[0]
        yield match[0].replace("-", "")


def extract_device_codes(text: str) -> list[str]:
    """Extract industrial/medical hardware identifiers, error codes, SKUs, and acronyms.

    Captures:
    - FDA K-numbers / PMA numbers (`K182041`, `P120001`)
    - Dotted error/alarm codes (`240.4150`, `242.4030`)
    - Hyphenated SKUs / part numbers (`PRT-00490-001`, `Z-800WF` + stripped `Z800WF`)
    - Alphanumeric model codes (`8100`, `8110`, `Z800WF`, `E402`) while excluding calendar years
    - Hardware acronyms (`IFT`, `IUI`, `DLM`, `LED`, `DIMM`, `LVP`, `PCB`, etc.)
    """
    if not text or not text.strip():
        return []

    found: list[str] = []
    seen: set[str] = set()

    def _add(code: str) -> None:
        up = code.strip().upper()
        if up and up not in seen:
            seen.add(up)
            found.append(up)

    for m in _K_OR_PMA_RE.finditer(text):
        _add(m.group(0))

    for m in _DOTTED_CODE_RE.finditer(text):
        _add(m.group(0))

    for token in _numeric_tokens(text):
        _add(token)

    for m in _HYPHEN_SKU_RE.finditer(text):
        tok = m.group(0)
        # Require at least one digit so ordinary hyphenated English words ("over-infusion") skip.
        if any(ch.isdigit() for ch in tok):
            _add(tok)
            stripped = tok.replace("-", "")
            if len(stripped) >= 4:
                _add(stripped)

    for m in _ALNUM_MODEL_RE.finditer(text):
        tok = m.group(0)
        # Skip common measurement units like "10ml", "50mg", "24hr", "100v" unless technical
        low = tok.lower()
        if re.fullmatch(r"\d+(?:ml|mg|kg|mm|cm|hr|hrs|min|sec|ms|hz|kv|ma|v|w)", low):
            continue
        _add(tok)

    for m in _FOUR_DIGIT_MODEL_RE.finditer(text):
        num_str = m.group(1)
        num = int(num_str)
        # Exclude plausible calendar years (1980–2035)
        if 1980 <= num <= 2035:
            continue
        _add(num_str)

    for m in _ACRONYM_RE.finditer(text):
        _add(m.group(0))

    return found


def extract_strong_device_codes(text: str) -> list[str]:
    """Extract high-specificity hardware/error/K/SKU codes safe for adaptive hybrid boosting.

    Excludes substring-prone 3-letter acronyms (`LED`, `UPS`, `PCA`, `LCD`, `CPU`) and
    contextual non-model 4-digit numbers (e.g. `Port 1001`) so long prose recall queries
    are not degraded by false-positive exact-code hits.
    """
    if not text or not text.strip():
        return []

    found: list[str] = []
    seen: set[str] = set()

    def _add(code: str) -> None:
        up = code.strip().upper()
        if up and up not in seen:
            seen.add(up)
            found.append(up)

    for m in _K_OR_PMA_RE.finditer(text):
        _add(m.group(0))

    for m in _DOTTED_CODE_RE.finditer(text):
        _add(m.group(0))

    for token in _numeric_tokens(text):
        _add(token)

    for m in _HYPHEN_SKU_RE.finditer(text):
        tok = m.group(0)
        if any(ch.isdigit() for ch in tok):
            _add(tok)
            stripped = tok.replace("-", "")
            if len(stripped) >= 4:
                _add(stripped)

    for m in _ALNUM_MODEL_RE.finditer(text):
        tok = m.group(0)
        low = tok.lower()
        if re.fullmatch(r"\d+(?:ml|mg|kg|mm|cm|hr|hrs|min|sec|ms|hz|kv|ma|v|w)", low):
            continue
        _add(tok)

    for m in _FOUR_DIGIT_MODEL_RE.finditer(text):
        num_str = m.group(1)
        num = int(num_str)
        if 1980 <= num <= 2035:
            continue
        prefix = text[max(0, m.start() - 16) : m.start()]
        if _NON_MODEL_NUMBER_PREFIX_RE.search(prefix):
            continue
        _add(num_str)

    for m in _STRONG_ACRONYM_RE.finditer(text):
        _add(m.group(0))

    return found


def rrf_fuse(
    channel_rankings: Mapping[str, Sequence[tuple[str, float]]],
    k: int = 60,
    weights: Mapping[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked lists using weighted Reciprocal Rank Fusion (RRF).

    Score(d) = sum_c w_c / (k + rank_c(d)), with 1-based ranks and deterministic tie-breaking.
    """
    if k <= 0:
        raise ValueError(f"RRF k must be positive, got {k}")

    fused: dict[str, float] = defaultdict(float)
    for channel_name, ranking in channel_rankings.items():
        weight = float(weights.get(channel_name, 1.0)) if weights is not None else 1.0
        if weight <= 0.0:
            continue
        seen_in_channel: set[str] = set()
        rank = 0
        for doc_id, _raw_score in ranking:
            if doc_id in seen_in_channel:
                continue
            seen_in_channel.add(doc_id)
            rank += 1
            fused[doc_id] += weight / (k + rank)

    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


def _event_to_hit(
    ev: MaudeEventRecord,
    score: float,
    channel_scores: dict[str, float],
) -> SearchHit:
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
        extracted_codes=ev.extracted_codes,
        product_problems=ev.product_problems,
        score=round(float(score), 6),
        channel_scores={k: round(float(v), 6) for k, v in channel_scores.items()},
    )


class HybridRetriever:
    """Multi-channel retriever combining BM25, Exact Code, and Dense Cosine via RRF.

    All entity, temporal (`as_of_date`), watermark, exclusion, and leakage filters are enforced
    inside `repo.search_*` SQL queries BEFORE ranking.
    """

    def __init__(
        self,
        repo: Repository,
        embedder: EmbeddingService | None = None,
        *,
        rrf_k: int = 60,
        weights: Mapping[str, float] | None = None,
        use_negation_rerank: bool = True,
        reranker: RerankerService | None = None,
        rerank_top_k: int = 60,
        rerank_ce_weight: float = 2.5,
    ) -> None:
        self.repo = repo
        self._embedder = embedder
        self._reranker = reranker
        self.rrf_k = rrf_k
        self.weights = dict(weights) if weights is not None else dict(DEFAULT_HYBRID_WEIGHTS)
        self.use_negation_rerank = use_negation_rerank
        self.rerank_top_k = max(1, rerank_top_k)
        self.rerank_ce_weight = float(rerank_ce_weight)

    def _get_embedder(self) -> EmbeddingService:
        if self._embedder is None:
            self._embedder = get_embedder(allow_fallback=True)
        return self._embedder

    def _get_reranker(self) -> RerankerService:
        if self._reranker is None:
            self._reranker = get_reranker(allow_fallback=True)
        return self._reranker

    def _collect_code_tokens(self, filters: SearchFilters) -> list[str]:
        tokens: list[str] = []
        seen: set[str] = set()
        for raw in [*filters.exact_codes, *extract_device_codes(filters.query_text)]:
            up = raw.strip().upper()
            if up and up not in seen:
                seen.add(up)
                tokens.append(up)
        return tokens

    def _collect_strong_code_tokens(self, filters: SearchFilters) -> list[str]:
        tokens: list[str] = []
        seen: set[str] = set()
        for raw in [*filters.exact_codes, *extract_strong_device_codes(filters.query_text)]:
            up = raw.strip().upper()
            if up and up not in seen:
                seen.add(up)
                tokens.append(up)
        return tokens

    def _adaptive_exact_code_weight(
        self,
        filters: SearchFilters,
        strong_codes: Sequence[str],
        exact_hit_count: int,
        total_candidates: int,
    ) -> float:
        base_weight = float(self.weights.get("exact_code", DEFAULT_HYBRID_WEIGHTS["exact_code"]))
        if not strong_codes or exact_hit_count == 0 or base_weight <= 0.0:
            return 0.0
        # Caller explicitly supplied exact_codes: always honor full configured weight.
        if filters.exact_codes:
            return base_weight
        word_count = len(filters.query_text.split())
        weight = base_weight
        # On long prose narratives with only one incidental code, keep exact_code supportive
        # rather than overriding dense + BM25 across the full narrative.
        if word_count > 14 and len(strong_codes) == 1:
            weight *= 0.45
        # Selectivity guard: attenuate overly broad code matches (>50% of candidate pool).
        if total_candidates >= 20 and (exact_hit_count / total_candidates) > 0.50:
            weight *= 0.25
        return round(weight, 4)

    def search(
        self,
        filters: SearchFilters,
        mode: str = "hybrid",
        *,
        result_limit: int | None = None,
    ) -> SearchResponse:
        """Execute retrieval in the specified mode while strictly honoring `as_of_date`.

        `result_limit` overrides `filters.limit`, whose API ceiling is 500. Evaluation uses it to
        rank a whole search scope, so it also makes the dense channel exact.
        """
        limit = filters.limit if result_limit is None else result_limit
        norm_mode = mode.strip().lower()
        if norm_mode not in SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported retrieval mode {mode!r}; expected one of {sorted(SUPPORTED_MODES)}"
            )

        t0 = perf_counter()
        watermark_key = (
            self.repo.get_watermark_for_date(filters.as_of_date)
            if filters.as_of_date is not None
            else None
        )
        total_candidates = self.repo.count_asof_events(filters)
        code_tokens = self._collect_code_tokens(filters)
        strong_code_tokens = self._collect_strong_code_tokens(filters)
        query_text = filters.query_text.strip()

        # Filter-only browse mode when no query text or exact codes are provided
        if not query_text and not code_tokens:
            events = self.repo.get_asof_events(filters, limit=limit)
            hits = [_event_to_hit(ev, 0.0, {}) for ev in events]
            latency_ms = round((perf_counter() - t0) * 1000.0, 2)
            return SearchResponse(
                filters=filters,
                total_candidates=total_candidates,
                hits=hits,
                retrieval_mode=norm_mode,
                as_of_watermark_key=watermark_key,
                latency_ms=latency_ms,
            )

        is_hybrid_like = norm_mode in ("hybrid", "hybrid_rrf", "hybrid_rerank")
        candidate_depth = max(
            limit * 3,
            self.rerank_top_k if norm_mode == "hybrid_rerank" else 0,
            120,
        )
        channel_rankings: dict[str, list[tuple[str, float]]] = {}
        per_doc_channels: dict[str, dict[str, float]] = defaultdict(dict)

        def _record_channel(name: str, rows: list[tuple[str, float]]) -> None:
            channel_rankings[name] = rows
            for key, sc in rows:
                per_doc_channels[key][name] = float(sc)

        if (norm_mode in ("bm25", "bm25_dense") or is_hybrid_like) and query_text:
            _record_channel("bm25", self.repo.search_bm25(filters, limit=candidate_depth))

        if norm_mode == "exact_code" and code_tokens:
            _record_channel(
                "exact_code",
                self.repo.search_exact_code(filters, code_tokens, limit=candidate_depth),
            )
        elif is_hybrid_like and strong_code_tokens:
            _record_channel(
                "exact_code",
                self.repo.search_exact_code(filters, strong_code_tokens, limit=candidate_depth),
            )

        if (norm_mode in ("dense", "bm25_dense") or is_hybrid_like) and query_text:
            q_vec = self._get_embedder().embed_query(query_text)
            _record_channel(
                "dense",
                self.repo.search_dense(
                    filters,
                    q_vec,
                    limit=candidate_depth,
                    exact=result_limit is not None,
                ),
            )

        # Fuse or select single-channel ranking
        if norm_mode in ("bm25", "exact_code", "dense"):
            ranked = list(channel_rankings.get(norm_mode, []))
        else:
            effective_weights = dict(self.weights)
            if is_hybrid_like:
                exact_rows = channel_rankings.get("exact_code", [])
                effective_weights["exact_code"] = self._adaptive_exact_code_weight(
                    filters,
                    strong_code_tokens,
                    len(exact_rows),
                    total_candidates,
                )
            else:
                effective_weights["exact_code"] = 0.0

            active_rankings = {
                ch: rows
                for ch, rows in channel_rankings.items()
                if rows and float(effective_weights.get(ch, 1.0)) > 0.0
            }
            if active_rankings:
                ranked = rrf_fuse(active_rankings, k=self.rrf_k, weights=effective_weights)
                for key, rrf_score in ranked:
                    per_doc_channels[key]["rrf"] = float(rrf_score)
            else:
                ranked = []

        # Hydrate enough candidates for negation reranking and/or cross-encoder reranking
        if norm_mode == "hybrid_rerank":
            rerank_window = min(len(ranked), max(limit, self.rerank_top_k))
        elif self.use_negation_rerank and is_hybrid_like and query_text:
            rerank_window = min(len(ranked), max(limit * 2, limit + 25))
        else:
            rerank_window = min(len(ranked), limit)
        top_slice = ranked[:rerank_window]
        events_map = self.repo.fetch_events_by_keys([key for key, _ in top_slice])

        scored_hits: list[tuple[float, str, SearchHit]] = []
        apply_negation = self.use_negation_rerank and is_hybrid_like and bool(query_text)

        for key, score in top_slice:
            ev = events_map.get(key)
            if ev is None:
                continue
            ch_scores = dict(per_doc_channels.get(key, {}))
            final_score = float(score)
            if apply_negation:
                pen = negation_penalty(query_text, ev.earliest_description)
                # Only demote strong negations (explicit user exclusions >= 0.50 or
                # majority-negated query terms >= 0.35), avoiding rank-jitter from single
                # incidental words in long operational narratives ("could not trigger X").
                if pen >= 0.35:
                    ch_scores["negation_penalty"] = pen
                    final_score *= 1.0 - 0.55 * pen
            hit = _event_to_hit(ev, final_score, ch_scores)
            scored_hits.append((final_score, key, hit))

        scored_hits.sort(key=lambda item: (-item[0], item[1]))

        if norm_mode == "hybrid_rerank" and query_text and scored_hits:
            head_n = min(len(scored_hits), self.rerank_top_k)
            head_items = scored_hits[:head_n]
            tail_items = scored_hits[head_n:]
            docs = [item[2].earliest_description for item in head_items]
            ce_scores = self._get_reranker().rerank(query_text, docs)
            if len(ce_scores) == head_n:
                hyb_list = [(item[1], item[0]) for item in head_items]
                ce_list = sorted(
                    [(head_items[i][1], float(ce_scores[i])) for i in range(head_n)],
                    key=lambda kv: (-kv[1], kv[0]),
                )
                fused_head = rrf_fuse(
                    {"hybrid": hyb_list, "cross_encoder": ce_list},
                    k=self.rrf_k,
                    weights={"hybrid": 1.0, "cross_encoder": self.rerank_ce_weight},
                )
                hit_by_key = {item[1]: item[2] for item in head_items}
                ce_by_key = {head_items[i][1]: float(ce_scores[i]) for i in range(head_n)}
                reranked_head: list[tuple[float, str, SearchHit]] = []
                for key, f_score in fused_head:
                    old_hit = hit_by_key[key]
                    new_ch = dict(old_hit.channel_scores)
                    new_ch["cross_encoder"] = round(ce_by_key[key], 6)
                    new_ch["rerank_rrf"] = round(float(f_score), 6)
                    new_hit = old_hit.model_copy(
                        update={"score": round(float(f_score), 6), "channel_scores": new_ch}
                    )
                    reranked_head.append((float(f_score), key, new_hit))
                scored_hits = reranked_head + tail_items

        final_hits = [item[2] for item in scored_hits[:limit]]

        latency_ms = round((perf_counter() - t0) * 1000.0, 2)
        return SearchResponse(
            filters=filters,
            total_candidates=total_candidates,
            hits=final_hits,
            retrieval_mode=norm_mode,
            as_of_watermark_key=watermark_key,
            latency_ms=latency_ms,
        )
