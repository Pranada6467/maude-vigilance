"""Hybrid retrieval, embeddings, negation tagging, and deterministic failure clustering."""

from revamp.retrieval.clusters import build_failure_clusters
from revamp.retrieval.embeddings import (
    DeterministicHashEmbedder,
    EmbeddingService,
    FastEmbedService,
    backfill_embeddings,
    get_embedder,
)
from revamp.retrieval.hybrid import HybridRetriever, extract_device_codes, rrf_fuse
from revamp.retrieval.negation import (
    NegatedSpan,
    extract_excluded_terms,
    negation_penalty,
    tag_negations,
)
from revamp.retrieval.reranker import (
    DEFAULT_RERANKER_MODEL,
    FastEmbedCrossEncoderService,
    LexicalFallbackReranker,
    RerankerService,
    get_reranker,
)

__all__ = [
    "DEFAULT_RERANKER_MODEL",
    "DeterministicHashEmbedder",
    "EmbeddingService",
    "FastEmbedCrossEncoderService",
    "FastEmbedService",
    "HybridRetriever",
    "LexicalFallbackReranker",
    "NegatedSpan",
    "RerankerService",
    "backfill_embeddings",
    "build_failure_clusters",
    "extract_device_codes",
    "extract_excluded_terms",
    "get_embedder",
    "get_reranker",
    "negation_penalty",
    "rrf_fuse",
    "tag_negations",
]
