"""Bounded LLM tasks (query parsing, grounded cluster labeling) and G4 span verification."""

from revamp.llm.cluster_labeler import ClusterLabeler
from revamp.llm.query_parser import (
    enforce_caller_scope,
    parse_query_deterministic,
    parse_query_to_filters,
    sanitize_query,
)
from revamp.llm.span_verifier import (
    SpanAuditDetail,
    SpanFailureReason,
    audit_cluster_quotes,
    audit_quote_span,
    verify_cluster_quotes,
    verify_quote_span,
)

__all__ = [
    "ClusterLabeler",
    "SpanAuditDetail",
    "SpanFailureReason",
    "audit_cluster_quotes",
    "audit_quote_span",
    "enforce_caller_scope",
    "parse_query_deterministic",
    "parse_query_to_filters",
    "sanitize_query",
    "verify_cluster_quotes",
    "verify_quote_span",
]
