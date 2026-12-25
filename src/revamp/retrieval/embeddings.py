"""Local embeddings: the ONNX model that ships, and a hash embedder for tests."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from revamp.config import Settings, get_settings
from revamp.db.repository import Repository

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


@runtime_checkable
class EmbeddingService(Protocol):
    """Protocol for narrative and query embedding backends."""

    model_name: str
    dim: int

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document texts into normalized float vectors."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query into a normalized float vector."""
        ...


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    """Map a string feature deterministically to `(bucket_index, signed_unit)` via BLAKE2b."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, byteorder="little", signed=False)
    bucket = val % dim
    sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
    return bucket, sign


class DeterministicHashEmbedder:
    """Offline 384-dim feature-hashed embedder combining words, bigrams, and char trigrams.

    Fully deterministic across Python processes (uses BLAKE2b rather than `hash()`) and requires
    no network access or model downloads.
    """

    def __init__(
        self,
        dim: int = 384,
        model_name: str = "deterministic-hash-384",
    ) -> None:
        if dim <= 0:
            raise ValueError(f"Embedding dimension must be positive, got {dim}")
        self.dim = dim
        self.model_name = model_name

    def _embed_one(self, text: str) -> list[float]:
        normalized = " ".join(text.lower().split())
        if not normalized:
            return [0.0] * self.dim

        vec = np.zeros(self.dim, dtype=np.float32)
        words = _WORD_RE.findall(normalized)

        # Unigrams (primary lexical/code signal)
        for w in words:
            idx, sign = _hash_feature(f"w:{w}", self.dim)
            vec[idx] += sign * 2.0
            # Secondary projection reduces hash collision variance
            idx2, sign2 = _hash_feature(f"w2:{w}", self.dim)
            vec[idx2] += sign2 * 1.0

        # Word bigrams (phrase structure, e.g. "air in", "dim led", "stuck key")
        for i in range(len(words) - 1):
            bg = f"bg:{words[i]}_{words[i + 1]}"
            idx, sign = _hash_feature(bg, self.dim)
            vec[idx] += sign * 1.5

        # Character trigrams (morphology, prefixes, hyphenated SKU / error code overlap)
        padded = f" {normalized[:1500]} "
        for i in range(len(padded) - 2):
            tri = padded[i : i + 3]
            if tri.isspace():
                continue
            idx, sign = _hash_feature(f"c3:{tri}", self.dim)
            vec[idx] += sign * 0.35

        norm = float(np.linalg.norm(vec))
        if norm == 0.0 or not math.isfinite(norm):
            return [0.0] * self.dim
        vec /= norm
        return vec.tolist()

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class EmbedderUnavailable(RuntimeError):
    """The embedding model could not be loaded or run."""


class FastEmbedService:
    """Local ONNX embeddings, loaded on first use.

    A failure raises `EmbedderUnavailable`. It is remembered, so that later queries do not each
    wait for a download that has already failed; restart the process to try again.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dim: int = 384) -> None:
        self.model_name = model_name
        self.dim = dim
        self._model: Any = None
        self._load_error: Exception | None = None

    def _load(self) -> Any:
        if self._model is None and self._load_error is None:
            try:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(model_name=self.model_name)
            except Exception as exc:
                logger.error("Could not load embedding model %s: %s", self.model_name, exc)
                self._load_error = exc
        if self._load_error is not None:
            raise EmbedderUnavailable(
                f"Could not load embedding model {self.model_name!r}"
            ) from self._load_error
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return [_normalize(vector) for vector in self._load().embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            return [0.0] * self.dim
        return _normalize(next(iter(self._load().query_embed([text]))))


def _normalize(vector: Any) -> list[float]:
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    return (array / norm if norm > 0.0 else array).tolist()


def get_embedder(settings: Settings | None = None) -> EmbeddingService:
    """Return the configured embedder, which is loaded on first use.

    Hash vectors are used only when `embedding_model` names them, never as a silent substitute.
    """
    cfg = settings or get_settings()
    if cfg.embedding_model.startswith("deterministic-hash"):
        return DeterministicHashEmbedder(dim=cfg.embedding_dim, model_name=cfg.embedding_model)
    return FastEmbedService(model_name=cfg.embedding_model, dim=cfg.embedding_dim)


def backfill_embeddings(
    repo: Repository,
    embedder: EmbeddingService,
    batch_size: int = 128,
    max_texts: int | None = None,
) -> int:
    """Compute and persist embeddings for all deduplicated `earliest_description` texts missing.

    Pulls batches via `repo.get_missing_embedding_texts` (deduplicated by `text_sha256`) and
    writes via `repo.upsert_embeddings`. Returns the total number of unique texts embedded.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if max_texts is not None and max_texts <= 0:
        return 0

    total_written = 0
    seen_shas: set[str] = set()

    while True:
        if max_texts is not None:
            remaining = max_texts - total_written
            if remaining <= 0:
                break
            fetch_limit = min(batch_size, remaining)
        else:
            fetch_limit = batch_size

        missing = repo.get_missing_embedding_texts(limit=fetch_limit)
        if not missing:
            break

        batch = [(sha, txt) for sha, txt in missing if sha not in seen_shas]
        if not batch:
            break

        shas = [sha for sha, _ in batch]
        texts = [txt for _, txt in batch]
        vectors = embedder.embed_texts(texts)

        rows = {sha: vec for sha, vec in zip(shas, vectors, strict=True)}
        written = repo.upsert_embeddings(rows, model_name=embedder.model_name)
        seen_shas.update(shas)
        total_written += written

        if len(missing) < fetch_limit:
            break

    return total_written
