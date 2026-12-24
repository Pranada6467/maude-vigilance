"""Rankings must not depend on floating-point noise between machines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from revamp.db.shared import rank_scores
from revamp.db.sqlite_store import SQLiteRepository
from revamp.models import SearchFilters

DATABASE = Path(__file__).resolve().parents[1] / "data/revamp.db"


def test_noise_below_the_sixth_decimal_cannot_reorder_tied_reports() -> None:
    noisy = [("b", 0.50000001), ("a", 0.5), ("c", 0.50001)]
    assert [key for key, _ in rank_scores(noisy, 3)] == ["c", "a", "b"]
    assert rank_scores(noisy, 1) == [("c", 0.50001)]


@pytest.mark.skipif(not DATABASE.is_file(), reason="Local MAUDE snapshot unavailable")
def test_query_vector_noise_leaves_the_top_ten_alone_on_real_data() -> None:
    repo = SQLiteRepository(DATABASE)
    try:
        # Stored narrative vectors stand in for queries, so this needs no embedding model.
        rows = repo._conn.execute(
            "SELECT embedding FROM text_embeddings ORDER BY text_sha256 LIMIT 20"
        ).fetchall()
        noise = np.random.default_rng(0)
        for (blob,) in rows:
            query = np.frombuffer(blob, dtype=np.float32)
            jittered = query + noise.normal(0, 1e-5, query.size).astype(np.float32)
            clean = repo.search_dense(SearchFilters(), query, limit=10)
            shaken = repo.search_dense(SearchFilters(), jittered, limit=10)
            assert [key for key, _ in clean] == [key for key, _ in shaken]
    finally:
        repo.close()
