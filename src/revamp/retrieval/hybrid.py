"""Search channels (keywords, exact codes, meaning) and the hybrid that combines them."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from revamp.db.repository import Repository
from revamp.ingest.codes import count_codes, query_codes
from revamp.ingest.linkage import DeviceFields, get_linker
from revamp.models import MaudeEventRecord, SearchFilters, SearchHit, SearchResponse
from revamp.retrieval.embeddings import EmbedderUnavailable, EmbeddingService, get_embedder
from revamp.retrieval.fusion import combine, failure_wording, share_with_neighbors
from revamp.retrieval.negation import negation_penalty
from revamp.retrieval.query_parser import names_a_cutoff

SUPPORTED_MODES = ("hybrid", "bm25", "exact_code", "dense")
# Hybrid search weighs up at least this many reports, however few it returns.
HYBRID_CANDIDATES = 500

# Demote a report only when it denies much of the query or states something the query excludes.
# One stray "could not" in a long narrative stays below this.
NEGATION_THRESHOLD = 0.35

DATE_WORDS_NOTICE = (
    "Dates typed in this search are matched as words and hide nothing. Use the As of date instead."
)
NO_MODEL_NOTICE = (
    "The embedding model could not be loaded, so meaning-based search is off. "
    "Results use keywords and exact codes only."
)


def event_to_hit(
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
        manufacturer_note=get_linker().describe(
            DeviceFields(
                ev.raw_manufacturer, ev.report_number, ev.product_code, ev.brand_name,
                ev.model_number,
            ),
            cited_number=ev.pma_pmn_number,
            canonical_oem=ev.canonical_oem,
        ),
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


def matched_codes(event: MaudeEventRecord | SearchHit, codes: Sequence[str]) -> int:
    """Count the codes a report contains, by the rule `search_exact_code` applies in SQL."""
    fields = (
        " ".join(event.extracted_codes),
        event.earliest_description,
        event.model_number,
        event.catalog_number,
    )
    return count_codes(fields, codes)


class HybridRetriever:
    """Rank reports by keywords, exact codes, meaning, or all three.

    Every date, watermark, leakage and exclusion filter is applied inside `repo.search_*`, before
    ranking.
    """

    def __init__(
        self,
        repo: Repository,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.repo = repo
        self._embedder = embedder or get_embedder()

    def search(
        self,
        filters: SearchFilters,
        mode: str = "hybrid",
        *,
        result_limit: int | None = None,
    ) -> SearchResponse:
        """Search in one mode, as of `filters.as_of_date`.

        `result_limit` overrides `filters.limit`, whose API ceiling is 500. Evaluation uses it to
        rank a whole search scope, so it also makes the dense channel exact.
        """
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported retrieval mode {mode!r}; expected {SUPPORTED_MODES}")
        started = perf_counter()
        limit = filters.limit if result_limit is None else result_limit
        response = SearchResponse(
            filters=filters,
            total_candidates=self.repo.count_asof_events(filters),
            retrieval_mode=mode,
            as_of_watermark_key=(
                self.repo.get_watermark_for_date(filters.as_of_date)
                if filters.as_of_date is not None
                else None
            ),
        )
        query = filters.query_text.strip()
        if names_a_cutoff(query):
            response.notices.append(DATE_WORDS_NOTICE)
        given = [code.strip().upper() for code in filters.exact_codes if code.strip()]
        codes = list(dict.fromkeys([*given, *query_codes(query)]))
        if query or codes:
            depth = max(limit * 3, HYBRID_CANDIDATES if mode == "hybrid" else 120)
            channels = self._search_channels(
                response, mode, query, codes, depth, exact=result_limit is not None
            )
            response.hits = self._rank(mode, filters, codes, channels, limit)
        else:
            events = self.repo.get_asof_events(filters, limit=limit)
            response.hits = [event_to_hit(event, 0.0, {}) for event in events]
        response.latency_ms = round((perf_counter() - started) * 1000.0, 2)
        return response

    def _search_channels(
        self,
        response: SearchResponse,
        mode: str,
        query: str,
        codes: list[str],
        depth: int,
        *,
        exact: bool,
    ) -> dict[str, list[tuple[str, float]]]:
        filters = response.filters
        channels: dict[str, list[tuple[str, float]]] = {}
        with ThreadPoolExecutor(1) as beside:  # Keywords take longest, so they run on their own.
            if mode in ("bm25", "hybrid") and query:
                keywords = beside.submit(self.repo.search_bm25, filters, limit=depth)
            if mode in ("exact_code", "hybrid") and codes:
                channels["exact_code"] = self.repo.search_exact_code(filters, codes, limit=depth)
            if mode in ("dense", "hybrid") and query:
                try:
                    vector = self._query_vector(query, with_failure_wording=mode == "hybrid")
                except EmbedderUnavailable:
                    response.notices.append(NO_MODEL_NOTICE)
                    if mode == "hybrid":
                        response.retrieval_mode = "keyword_only"
                else:
                    channels["dense"] = self.repo.search_dense(
                        filters, vector, limit=depth, exact=exact
                    )
            if mode in ("bm25", "hybrid") and query:
                channels = {"bm25": keywords.result(), **channels}
        return channels

    def _query_vector(self, query: str, *, with_failure_wording: bool) -> list[float]:
        vector = self._embedder.embed_query(query)
        shorter = failure_wording(query) if with_failure_wording else query
        if shorter == query:
            return vector
        # Both are unit vectors, so their sum points halfway between them.
        return np.add(vector, self._embedder.embed_query(shorter)).tolist()

    def _combined_scores(
        self, channels: dict[str, list[tuple[str, float]]], events: Mapping[str, MaudeEventRecord]
    ) -> dict[str, float]:
        """Score each report from its text and the reports most like it.

        Scores lie between 0.6 and 1. `_rank` cuts a report that denies the whole query to 0.59 of
        its score or less, so it falls below every report that denies nothing.
        """
        keys = sorted(events)
        if not keys or not (channels.get("bm25") or channels.get("dense")):
            return dict.fromkeys(keys, 0.0)
        scores = combine({name: dict(rows) for name, rows in channels.items()}, keys)
        hashes = [events[key].earliest_description_sha256 for key in keys]
        if channels.get("dense"):
            vectors = self.repo.get_embeddings(hashes, self._embedder.dim)
            rows = [i for i, sha in enumerate(hashes) if sha in vectors]
            if rows:
                stacked = np.vstack([vectors[hashes[i]] for i in rows])
                scores[rows] = share_with_neighbors(
                    scores[rows], stacked, [hashes[i] for i in rows]
                )
        return dict(zip(keys, (0.6 + 0.4 / (1.0 + np.exp(-scores))).tolist(), strict=True))

    def _rank(
        self,
        mode: str,
        filters: SearchFilters,
        codes: list[str],
        channels: dict[str, list[tuple[str, float]]],
        limit: int,
    ) -> list[SearchHit]:
        query = filters.query_text.strip()
        channel_scores: dict[str, dict[str, float]] = defaultdict(dict)
        for name, rows in channels.items():
            for key, score in rows:
                channel_scores[key][name] = score

        if mode != "hybrid":
            ranked = channels.get(mode, [])[:limit]
            events = self.repo.fetch_events_by_keys(
                [key for key, _ in ranked], filters.as_of_date
            )
            return [
                event_to_hit(events[key], score, channel_scores[key])
                for key, score in ranked
                if key in events
            ]

        ranked_hits: list[tuple[float, str, SearchHit]] = []
        events = self.repo.fetch_events_by_keys(list(channel_scores), filters.as_of_date)
        combined = self._combined_scores(channels, events)
        for key, event in events.items():
            scores = channel_scores[key]
            scores["combined"] = combined[key]
            score = scores["combined"]
            if query:
                penalty = negation_penalty(query, event.earliest_description)
                if penalty >= NEGATION_THRESHOLD:
                    scores["negation_penalty"] = penalty
                    score *= 1.0 - 0.55 * penalty
            # The rest stays below 1, so each matched code outranks any amount of prose.
            score += matched_codes(event, codes)
            ranked_hits.append((-round(score, 6), key, event_to_hit(event, score, scores)))
        return [hit for _, _, hit in sorted(ranked_hits, key=lambda row: row[:2])[:limit]]
