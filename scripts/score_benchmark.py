"""Score search on the benchmark pools, through the same code the app runs.

    uv run python scripts/score_benchmark.py development
    uv run python scripts/score_benchmark.py test          # once, after the protocol is committed

Each recall is searched on its own pool only. `previous` is the hybrid search this one replaced.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from build_benchmark import TEST_APP, TEST_OTHER
from fetch_benchmark_data import BENCH_DIR

from revamp.db.sqlite_store import SQLiteRepository
from revamp.eval.ablation import random_order_scores
from revamp.eval.metrics import ndcg_at_k, paired_bootstrap_ci
from revamp.ingest.fda_510k import load_cached_510k_lookup
from revamp.ingest.maude import transform_maude_event
from revamp.models import SearchFilters, SearchHit
from revamp.retrieval.embeddings import backfill_embeddings, get_embedder
from revamp.retrieval.hybrid import HybridRetriever, matched_codes
from revamp.retrieval.negation import negation_penalty

MODES = ("newest_first", "oldest_first", "bm25", "dense", "previous", "hybrid")
FIRM_CHECKS = ("newest_first", "oldest_first", "random", "previous")
BOOTSTRAP = 10_000


class PoolRepository(SQLiteRepository):
    """A database in which only the reports of one pool can be found."""

    def open_pool(self, keys: Sequence[str]) -> None:
        with self._lock, self._conn:
            self._conn.execute("CREATE TEMP TABLE IF NOT EXISTS pool (key TEXT PRIMARY KEY)")
            self._conn.execute("DELETE FROM pool")
            self._conn.executemany("INSERT INTO pool VALUES (?)", [(key,) for key in keys])

    def _matching(self, session: Any, filters: SearchFilters) -> tuple[str, list[Any]]:
        where, params = super()._matching(session, filters)
        return f"{where} AND e.mdr_report_key IN (SELECT key FROM temp.pool)", params


def load_pools(cases: Sequence[dict[str, Any]], path: Path) -> PoolRepository:
    wanted = {key for case in cases for key in (*case["positives"], *case["negatives"])}
    repo = PoolRepository(path)
    repo.init_schema()
    if not repo.count_events_by_quarantine()[0]:
        clearances = load_cached_510k_lookup(Path("data"))
        bundles = []
        with gzip.open(BENCH_DIR / "reports.jsonl.gz", "rt", encoding="utf-8") as lines:
            for line in lines:
                raw = json.loads(line)
                if raw["mdr_report_key"] in wanted:
                    bundles.append(transform_maude_event(raw, k_lookup=clearances))
        for start in range(0, len(bundles), 500):
            repo.upsert_maude_batch(bundles[start : start + 500])
    backfill_embeddings(repo, get_embedder())
    return repo


def previous_hybrid(query: str, bm25: list[SearchHit], dense: list[SearchHit]) -> list[str]:
    """Rank fusion with weights 0.25 and 1, as it was before this ranking."""
    from revamp.ingest.codes import query_codes

    events = {hit.mdr_report_key: hit for hit in (*bm25, *dense)}
    scores = dict.fromkeys(events, 0.0)
    for weight, hits in ((0.25, bm25), (1.0, dense)):
        for rank, hit in enumerate(hits, 1):
            scores[hit.mdr_report_key] += weight / (60 + rank)
    codes = query_codes(query)
    for key, hit in events.items():
        scores[key] += matched_codes(hit, codes)
        penalty = negation_penalty(query, hit.earliest_description)
        if penalty >= 0.35:
            scores[key] *= 1.0 - 0.55 * penalty
    return sorted(scores, key=lambda key: (-scores[key], key))


def score_case(repo: PoolRepository, retriever: HybridRetriever, case: dict[str, Any]) -> dict:
    pool = [*case["positives"], *case["negatives"]]
    repo.open_pool(pool)
    filters = SearchFilters(query_text=case["query"])
    found = {
        mode: retriever.search(filters, mode=mode, result_limit=len(pool)).hits
        for mode in ("bm25", "dense", "hybrid")
    }
    ranked = {mode: [hit.mdr_report_key for hit in hits] for mode, hits in found.items()}
    ranked["previous"] = previous_hybrid(case["query"], found["bm25"], found["dense"])
    newest = repo.get_asof_events(SearchFilters(), limit=len(pool))
    ranked["newest_first"] = [event.mdr_report_key for event in newest]
    ranked["oldest_first"] = ranked["newest_first"][::-1]
    # A narrative of nothing but redaction marks has no text to rank, so such a report comes last.
    blank = [event.mdr_report_key for event in newest if not event.earliest_description_sha256]
    for mode in ("dense", "hybrid", "previous"):
        ranked[mode] += [key for key in blank if key not in ranked[mode]]
    if any(set(ranked[mode]) != set(pool) for mode in MODES if mode != "bm25"):
        raise RuntimeError(f"Recall {case['id']}: some reports of the pool were not ranked")
    chance = random_order_scores(len(pool), len(case["positives"]))["ndcg_at_10"]
    return {
        "recall": case["id"],
        "firm": case["firm"],
        "product_code": case["product_code"],
        "began": case["began"],
        "correct": len(case["positives"]),
        "pool": len(pool),
        "random": round(chance, 4),
        **{mode: round(ndcg_at_k(ranked[mode], case["positives"], 10), 4) for mode in MODES},
    }


def by_firm(rows: list[dict[str, Any]], mode: str, other: str) -> dict[str, float]:
    """The interval when whole firms are resampled, since one firm's recalls can be alike."""
    firms: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        firms[row["firm"]].append(row[mode] - row[other])
    totals = np.array([[sum(deltas), len(deltas)] for deltas in firms.values()])
    draws = np.random.default_rng(42).integers(len(totals), size=(BOOTSTRAP, len(totals)))
    sums = totals[draws].sum(axis=1)
    low, high = np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5])
    return {"firms": len(firms), "low": round(float(low), 4), "high": round(float(high), 4)}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def gain(mode: str, other: str) -> dict[str, float]:
        delta, low, high = paired_bootstrap_ci(
            [row[mode] for row in rows], [row[other] for row in rows], n_boot=BOOTSTRAP
        )
        return {"delta": round(delta, 4), "low": round(low, 4), "high": round(high, 4)}

    return {
        "recalls": len(rows),
        "mean_ndcg_at_10": {
            mode: round(fmean(row[mode] for row in rows), 4) for mode in ("random", *MODES)
        },
        "hybrid_minus": {o: gain("hybrid", o) for o in ("random", *MODES) if o != "hybrid"},
        "resampling_firms": {o: by_firm(rows, "hybrid", o) for o in FIRM_CHECKS},
        "previous_minus_newest": gain("previous", "newest_first"),
        "newest_minus_random": gain("newest_first", "random"),
        "recalls_where_hybrid_beats_newest": sum(r["hybrid"] > r["newest_first"] for r in rows),
    }


def main(which: str) -> None:
    if which not in ("development", "test"):
        raise SystemExit("Say `development` or `test`.")
    splits = ("development",) if which == "development" else (TEST_APP, TEST_OTHER)
    everything = json.loads((BENCH_DIR / "cases.json").read_text(encoding="utf-8"))
    cases = [case for case in everything if case["split"] in splits]
    started = time.time()
    repo = load_pools(cases, BENCH_DIR / f"{which}.db")
    retriever = HybridRetriever(repo)
    rows = [{"split": c["split"], **score_case(repo, retriever, c)} for c in cases]
    repo.close()
    result: dict[str, Any] = {
        split: summarize([row for row in rows if row["split"] == split]) for split in splits
    }
    if len(splits) > 1:
        result["both"] = summarize(rows)
    print(json.dumps(result, indent=1), f"{time.time() - started:.0f}s")
    result["per_recall"] = rows
    Path(f"docs/benchmark-{which}.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main(sys.argv[1])
