"""Optional local ONNX cross-encoder reranker with deterministic offline fallback."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "jinaai/jina-reranker-v1-tiny-en"
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_CODE_TOKEN_RE = re.compile(
    r"\b(?:[A-Za-z]\d{4,6}|\d{2,5}\.\d{1,5}|[A-Za-z]{1,5}-\d[A-Za-z0-9-]*)\b"
)


@runtime_checkable
class RerankerService(Protocol):
    """Protocol for cross-encoder document rerankers."""

    model_name: str

    @property
    def using_fallback(self) -> bool:
        """Return True if the reranker is running on its deterministic offline fallback."""
        ...

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return relevance scores aligned 1-to-1 with `documents`."""
        ...


class LexicalFallbackReranker:
    """Zero-network deterministic offline reranker using token & device-code overlap."""

    def __init__(self, model_name: str = "lexical-fallback-reranker") -> None:
        self.model_name = model_name

    @property
    def using_fallback(self) -> bool:
        return True

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        q_tokens = {t for t in _TOKEN_RE.findall(query.lower()) if len(t) >= 2}
        q_codes = {c.upper() for c in _CODE_TOKEN_RE.findall(query)}
        if not q_tokens and not q_codes:
            return [0.0] * len(documents)

        scores: list[float] = []
        for doc in documents:
            d_tokens = set(_TOKEN_RE.findall(doc.lower()))
            tok_overlap = (len(q_tokens & d_tokens) / len(q_tokens)) if q_tokens else 0.0
            code_bonus = 0.0
            if q_codes:
                d_upper = doc.upper()
                matched_codes = sum(1 for c in q_codes if c in d_upper)
                code_bonus = 0.5 * (matched_codes / len(q_codes))
            scores.append(round(tok_overlap + code_bonus, 6))
        return scores


class FastEmbedCrossEncoderService:
    """Lazy-loaded local ONNX cross-encoder via `fastembed.rerank.cross_encoder.TextCrossEncoder`.

    Default model (`jinaai/jina-reranker-v1-tiny-en`, ~134 MB ONNX, 8K context) was selected
    strictly on the Track 2 train split (`<=2022`) over `Xenova/ms-marco-MiniLM-L-6-v2` and
    `jinaai/jina-reranker-v1-turbo-en`.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        allow_fallback: bool = True,
        cache_dir: str | None = None,
        max_doc_chars: int = 900,
    ) -> None:
        self.model_name = model_name
        self._allow_fallback = allow_fallback
        self._cache_dir = cache_dir
        self._max_doc_chars = max_doc_chars
        self._model: Any = None
        self._fallback: LexicalFallbackReranker | None = None

    @property
    def using_fallback(self) -> bool:
        return self._fallback is not None

    def _ensure_backend(self) -> None:
        if self._model is not None or self._fallback is not None:
            return
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            kwargs: dict[str, Any] = {"model_name": self.model_name}
            if self._cache_dir:
                kwargs["cache_dir"] = self._cache_dir
            self._model = TextCrossEncoder(**kwargs)
        except Exception as exc:
            if not self._allow_fallback:
                raise RuntimeError(
                    f"Failed to initialize FastEmbed TextCrossEncoder {self.model_name!r}"
                ) from exc
            logger.warning(
                "FastEmbed cross-encoder initialization failed for %s (%s); "
                "falling back to LexicalFallbackReranker.",
                self.model_name,
                exc,
            )
            self._fallback = LexicalFallbackReranker(
                model_name=f"{self.model_name}#lexical-fallback",
            )

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        if not query.strip():
            return [0.0] * len(documents)

        self._ensure_backend()
        if self._fallback is not None:
            return self._fallback.rerank(query, documents)

        clipped = [doc[: self._max_doc_chars] for doc in documents]
        try:
            raw_scores = list(self._model.rerank(query, clipped))
            return [float(s) for s in raw_scores]
        except Exception as exc:
            if not self._allow_fallback:
                raise
            logger.warning(
                "FastEmbed cross-encoder rerank failed (%s); switching to LexicalFallbackReranker.",
                exc,
            )
            self._model = None
            self._fallback = LexicalFallbackReranker(
                model_name=f"{self.model_name}#lexical-fallback",
            )
            return self._fallback.rerank(query, documents)


def get_reranker(
    model_name: str | None = None,
    *,
    allow_fallback: bool = True,
) -> RerankerService:
    """Return a configured `RerankerService` (lazy ONNX or deterministic offline fallback)."""
    resolved = (
        model_name
        or os.environ.get("REVAMP_RERANKER_MODEL", "").strip()
        or DEFAULT_RERANKER_MODEL
    )
    force_offline = os.environ.get("REVAMP_OFFLINE_RERANKER", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ) or os.environ.get("REVAMP_OFFLINE_EMBEDDER", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if force_offline or resolved.lower().startswith(("lexical", "offline", "fallback")):
        return LexicalFallbackReranker(model_name=resolved)

    return FastEmbedCrossEncoderService(
        model_name=resolved,
        allow_fallback=allow_fallback,
    )
