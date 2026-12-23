"""Deterministic pure-Python + NumPy failure-mode clustering with G4-verified quotes."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

from revamp.llm.cluster_labeler import ClusterLabeler
from revamp.llm.span_verifier import verify_cluster_quotes
from revamp.models import FailureCluster, MaudeEventRecord

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

_CLUSTER_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "by",
        "with",
        "from",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "as",
        "not",
        "no",
        "during",
        "after",
        "before",
        "while",
        "when",
        "there",
        "their",
        "they",
        "them",
        "customer",
        "reported",
        "report",
        "reports",
        "device",
        "unit",
        "pump",
        "module",
        "system",
        "patient",
        "event",
        "problem",
        "issue",
        "alleged",
        "stated",
        "received",
        "returned",
        "hospital",
        "nurse",
        "clinician",
        "user",
        "use",
        "infusion",
        "ventilator",
        "replaced",
        "found",
        "noted",
        "observed",
        "occurred",
        "indicated",
        "affected",
        "confirmed",
        "per",
        "also",
        "could",
        "would",
        "known",
        "injury",
        "harm",
    }
)

_GENERIC_PROBLEMS = frozenset(
    {
        "adverse event without identified device or use problem",
        "no known device problem",
        "appropriate term/code not available",
        "insufficient information",
    }
)


def _tokenize_event(ev: MaudeEventRecord) -> tuple[Counter[str], dict[str, str]]:
    """Build weighted feature counts for a MAUDE event (problems + codes + narrative terms)."""
    counts: Counter[str] = Counter()
    display_map: dict[str, str] = {}

    # 1. Normalized product problems (strong failure-mode anchor)
    for prob in ev.product_problems:
        norm = " ".join(prob.lower().split())
        if not norm or norm in _GENERIC_PROBLEMS:
            continue
        feat = f"prob:{norm}"
        counts[feat] += 3
        for tok in _TOKEN_RE.findall(norm):
            if len(tok) >= 2 and tok not in _CLUSTER_STOPWORDS:
                counts[tok] += 2
                display_map.setdefault(tok, tok)

    # 2. Extracted hardware/error codes
    for code in ev.extracted_codes:
        c_low = code.strip().lower()
        if c_low:
            counts[f"code:{c_low}"] += 3
            counts[c_low] += 2
            display_map.setdefault(c_low, code.strip().upper())

    # 3. Earliest description unigrams & bigrams
    raw_tokens = [
        tok
        for tok in _TOKEN_RE.findall(ev.earliest_description.lower())
        if len(tok) >= 2 and tok not in _CLUSTER_STOPWORDS and not tok.isdigit()
    ]
    for tok in raw_tokens:
        counts[tok] += 1
        display_map.setdefault(tok, tok)

    for i in range(len(raw_tokens) - 1):
        bg = f"{raw_tokens[i]} {raw_tokens[i + 1]}"
        counts[f"bg:{bg}"] += 1
        display_map.setdefault(f"bg:{bg}", bg)

    return counts, display_map


def _build_tfidf_matrix(
    events: Sequence[MaudeEventRecord],
    max_features: int = 1200,
) -> tuple[np.ndarray, list[str], dict[str, str]]:
    """Construct an L2-normalized TF-IDF matrix `(N, V)` over `events`."""
    n = len(events)
    doc_counters: list[Counter[str]] = []
    df: Counter[str] = Counter()
    display_map: dict[str, str] = {}

    for ev in events:
        cnt, dmap = _tokenize_event(ev)
        doc_counters.append(cnt)
        df.update(cnt.keys())
        display_map.update(dmap)

    if not df:
        return np.zeros((n, 1), dtype=np.float32), [""], display_map

    # Keep informative vocabulary sorted deterministically by (-df, term)
    vocab_items = sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))[:max_features]
    vocab = [term for term, _ in vocab_items]
    term_to_idx = {term: idx for idx, term in enumerate(vocab)}

    mat = np.zeros((n, len(vocab)), dtype=np.float32)
    for row_idx, cnt in enumerate(doc_counters):
        for term, tf in cnt.items():
            col = term_to_idx.get(term)
            if col is not None:
                idf = math.log((1.0 + n) / (1.0 + df[term])) + 1.0
                mat[row_idx, col] = (1.0 + math.log(float(tf))) * idf

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    mat = mat / safe_norms
    return mat, vocab, display_map


def _deterministic_cosine_kmeans(
    x: np.ndarray,
    k: int,
    max_iter: int = 25,
) -> np.ndarray:
    """Run deterministic spherical k-means using farthest-first centroid seeding."""
    n = x.shape[0]
    if k <= 1 or n <= 1:
        return np.zeros(n, dtype=np.int32)
    k = min(k, n)

    # Seed 0: document closest to global mean (or index 0 on tie)
    global_mean = x.mean(axis=0)
    gm_norm = float(np.linalg.norm(global_mean))
    if gm_norm > 0.0:
        sims_to_mean = x @ (global_mean / gm_norm)
        first_idx = int(np.argmax(sims_to_mean))
    else:
        first_idx = 0

    chosen = [first_idx]
    min_dist = 1.0 - (x @ x[first_idx])

    for _ in range(1, k):
        # Deterministic farthest-first selection
        next_idx = int(np.argmax(min_dist))
        if next_idx in chosen:
            for cand in range(n):
                if cand not in chosen:
                    next_idx = cand
                    break
        chosen.append(next_idx)
        dist_new = 1.0 - (x @ x[next_idx])
        min_dist = np.minimum(min_dist, dist_new)

    centroids = x[chosen].copy()
    labels = np.zeros(n, dtype=np.int32)

    for _ in range(max_iter):
        sims = x @ centroids.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        for c in range(k):
            members = x[labels == c]
            if members.shape[0] == 0:
                continue
            mean_vec = members.mean(axis=0)
            norm = float(np.linalg.norm(mean_vec))
            if norm > 0.0:
                centroids[c] = mean_vec / norm

    return labels


def _cosine_silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    """Compute mean cosine silhouette coefficient over `x` (subsampled if N > 250)."""
    n = x.shape[0]
    unique = np.unique(labels)
    if unique.size < 2 or unique.size >= n:
        return -1.0

    if n > 250:
        idx = np.linspace(0, n - 1, num=250, dtype=np.int32)
        x = x[idx]
        labels = labels[idx]
        n = x.shape[0]
        unique = np.unique(labels)
        if unique.size < 2:
            return -1.0

    dist = np.clip(1.0 - (x @ x.T), 0.0, 2.0)
    scores = np.zeros(n, dtype=np.float64)

    for i in range(n):
        c_i = labels[i]
        same_mask = labels == c_i
        same_count = int(np.sum(same_mask))
        if same_count <= 1:
            scores[i] = 0.0
            continue
        a_i = float(np.sum(dist[i, same_mask])) / (same_count - 1)
        b_i = min(
            float(np.mean(dist[i, labels == c_other]))
            for c_other in unique
            if c_other != c_i
        )
        denom = max(a_i, b_i)
        scores[i] = (b_i - a_i) / denom if denom > 0.0 else 0.0

    return float(np.mean(scores))


def _select_best_clustering(x: np.ndarray, max_clusters: int) -> np.ndarray:
    """Select optimal deterministic cluster count `k` in `[1, max_clusters]` via silhouette."""
    n = x.shape[0]
    if n <= 2 or max_clusters <= 1:
        return np.zeros(n, dtype=np.int32)

    k_upper = min(max_clusters, max(2, n // 2))
    best_labels = np.zeros(n, dtype=np.int32)
    best_sil = 0.16  # Minimum separation threshold to split a homogeneous set

    for k in range(2, k_upper + 1):
        cand_labels = _deterministic_cosine_kmeans(x, k)
        if np.unique(cand_labels).size < 2:
            continue
        sil = _cosine_silhouette(x, cand_labels)
        if sil > best_sil + 1e-4:
            best_sil = sil
            best_labels = cand_labels

    return best_labels


def _extract_cluster_top_terms(
    x: np.ndarray,
    member_mask: np.ndarray,
    vocab: Sequence[str],
    display_map: dict[str, str],
    max_terms: int = 6,
) -> list[str]:
    """Identify the most discriminative human-readable terms for a cluster."""
    cluster_mean = x[member_mask].mean(axis=0)
    if np.any(~member_mask):
        rest_mean = x[~member_mask].mean(axis=0)
        contrast = cluster_mean - 0.5 * rest_mean
    else:
        contrast = cluster_mean

    ranked_cols = np.argsort(-contrast)
    terms: list[str] = []
    seen: set[str] = set()

    for col in ranked_cols:
        if contrast[col] <= 0.0:
            break
        raw_feat = vocab[int(col)]
        if not raw_feat or raw_feat.startswith(("prob:", "code:")):
            continue
        pretty = display_map.get(raw_feat, raw_feat.removeprefix("bg:"))
        low = pretty.lower()
        if low in seen:
            continue
        seen.add(low)
        terms.append(pretty)
        if len(terms) >= max_terms:
            break

    return terms


def build_failure_clusters(
    events: Sequence[MaudeEventRecord],
    max_clusters: int = 6,
    labeler: ClusterLabeler | None = None,
) -> list[FailureCluster]:
    """Cluster clean `as_of` events into distinct failure modes with G4-verified quotes.

    Uses deterministic TF-IDF + spherical k-means with cosine silhouette selection over
    normalized `product_problems`, `extracted_codes`, and `earliest_description`. Every
    returned `EvidenceQuote` is verified via `verify_cluster_quotes`.
    """
    if not events or max_clusters <= 0:
        return []

    # Sort deterministically by mdr_report_key before vectorization & seeding
    ordered_events = sorted(events, key=lambda e: e.mdr_report_key)
    x, vocab, display_map = _build_tfidf_matrix(ordered_events)
    assignments = _select_best_clustering(x, max_clusters=max_clusters)

    active_labeler = labeler or ClusterLabeler()
    total_events = len(ordered_events)
    clusters: list[FailureCluster] = []

    for cluster_num in sorted(set(int(c) for c in assignments.tolist())):
        member_mask = assignments == cluster_num
        member_events = [
            ev for ev, is_member in zip(ordered_events, member_mask.tolist(), strict=True)
            if is_member
        ]
        if not member_events:
            continue

        member_events.sort(key=lambda e: (e.date_received, e.mdr_report_key), reverse=True)

        # Top codes across cluster events
        code_counts: Counter[str] = Counter()
        for ev in member_events:
            for code in ev.extracted_codes:
                up = code.strip().upper()
                if up:
                    code_counts[up] += 1
        top_codes = [c for c, _ in code_counts.most_common(5)]

        top_terms = _extract_cluster_top_terms(x, member_mask, vocab, display_map, max_terms=6)
        (label, summary, quotes, labeled_by), audit = active_labeler.label_cluster_with_audit(
            member_events, top_codes, top_terms
        )

        # Defense-in-depth Gate G4 enforcement on every emitted quote
        events_by_key = {ev.mdr_report_key: ev for ev in member_events}
        all_valid, verified_quotes = verify_cluster_quotes(quotes, events_by_key)
        if not all_valid:
            # Never emit unverified quotes — fall back deterministically
            audit.first_attempt_accepted = False
            audit.quotes_rejected += sum(1 for q in verified_quotes if not q.verified)
            label, summary, quotes, labeled_by = active_labeler._label_deterministic(
                member_events, top_codes, top_terms
            )
            _, verified_quotes = verify_cluster_quotes(quotes, events_by_key)

        strict_quotes = [q for q in verified_quotes if q.verified]
        share_pct = round(100.0 * len(member_events) / total_events, 1)

        clusters.append(
            FailureCluster(
                cluster_id="",
                label=label,
                summary=summary,
                event_count=len(member_events),
                share_pct=share_pct,
                top_codes=top_codes,
                quotes=strict_quotes,
                labeled_by=labeled_by,
                label_audit=audit,
            )
        )

    clusters.sort(key=lambda c: (-c.event_count, c.label))
    return [
        c.model_copy(update={"cluster_id": f"cluster-{idx}"})
        for idx, c in enumerate(clusters[:max_clusters], start=1)
    ]
