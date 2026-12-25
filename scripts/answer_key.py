"""Build and score the answer key for search over every report on the app's three device codes.

    uv run python scripts/answer_key.py draw                    # recalls, before any search runs
    uv run python scripts/answer_key.py pool DATABASE SHEET     # top reports of every method, mixed
    uv run python scripts/answer_key.py score DATABASE          # against the grades in the key

`draw` needs the recall files that `fetch_benchmark_data.py` saves. docs/ANSWER-KEY.md has the
protocol. The sheet never says which method found a report.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from statistics import fmean
from typing import Any

from build_benchmark import Linker, _codes_by_recall, load_recalls
from fetch_benchmark_data import APP_CODES, BENCH_DIR
from score_benchmark import by_firm, previous_hybrid

from revamp.db.sqlite_store import SQLiteRepository
from revamp.eval.metrics import paired_bootstrap_ci
from revamp.models import SearchFilters
from revamp.retrieval.hybrid import HybridRetriever

KEY = Path("docs/answer-key.json")
PER_CODE = 16
PER_FIRM = 4
DEPTH = 10
PLANTED = 8
WORKERS = 4
MODES = ("hybrid", "previous", "bm25", "dense", "newest")
# Left out after reading the recall's own text, before any search ran.
SCREENED_OUT = {
    "84579": "several unrelated faults",
    "97941": "does not say what goes wrong",
    "87773": "same fault as 87483",
    "83138": "several unrelated faults",
    "83425": "hacking risk, not a fault",
    "96611": "hacking risk, not a fault",
    "98108": "several unrelated faults",
    "87995": "several unrelated faults",
    "86166": "does not say what goes wrong",
    "95848": "paperwork, not a fault",
    "92629": "a laboratory limit, not a fault a user would see",
    "82002": "several unrelated faults",
}


def order(*parts: str) -> str:
    """A fixed pseudo-random order that depends only on public ids."""
    return hashlib.sha256(":".join(("answer-key-v1", *parts)).encode()).hexdigest()


def draw() -> list[dict[str, Any]]:
    """Pick recalls at random within each device code, at most four from one firm."""
    recalls, codes = load_recalls(), _codes_by_recall()
    chosen: list[dict[str, Any]] = []
    for code in APP_CODES:
        firms: Counter[str] = Counter()
        texts: set[str] = set()
        picked = 0
        for rid in sorted(recalls, key=order):
            recall = recalls[rid]
            own = sorted(codes[rid] & set(APP_CODES))
            text = " ".join(recall["query"].split())
            if not own or own[0] != code or text.lower()[:80] in texts:
                continue
            if firms[recall["firm"]] == PER_FIRM or picked == PER_CODE:
                continue
            firms[recall["firm"]] += 1
            texts.add(text.lower()[:80])
            if rid in SCREENED_OUT:
                continue
            picked += 1
            chosen.append(
                {
                    "id": rid,
                    "product_code": code,
                    "firm": recall["firm"],
                    "began": recall["began"],
                    "query": text,
                    "grades": {},
                }
            )
    return chosen


def distinct(repo: SQLiteRepository, keys: Sequence[str]) -> list[tuple[str, str]]:
    """Return (narrative hash, first report with it) in rank order."""
    events = repo.fetch_events_by_keys(list(keys))
    found: dict[str, str] = {}
    for key in keys:
        if key in events:
            found.setdefault(events[key].earliest_description_sha256, key)
    return [(sha, key) for sha, key in found.items() if sha]


def rankings(retriever: HybridRetriever, recall: dict[str, Any]) -> dict[str, list]:
    """The first narratives each method returns, over the recall's whole device code."""
    repo = retriever.repo
    scope = SearchFilters(product_code=recall["product_code"])
    filters = scope.model_copy(update={"query_text": recall["query"]})
    hits = {
        mode: retriever.search(filters, mode=mode, result_limit=500).hits
        for mode in ("hybrid", "bm25", "dense")
    }
    keys = {mode: [hit.mdr_report_key for hit in found] for mode, found in hits.items()}
    keys["previous"] = previous_hybrid(recall["query"], hits["bm25"], hits["dense"])
    keys["newest"] = [e.mdr_report_key for e in repo.get_asof_events(scope, limit=500)]
    return {mode: distinct(repo, keys[mode])[:DEPTH] for mode in MODES}


@cache
def _linker() -> Linker:
    return Linker(load_recalls())


def _named_in(part: Path) -> list[tuple[str, str]]:
    found = []
    with gzip.open(part, "rt", encoding="utf-8") as lines:
        for line in lines:
            raw = json.loads(line)
            if box_h9 := raw.get("removal_correction_number", ""):
                found += [(rid, raw["mdr_report_key"]) for rid in _linker()(box_h9)]
    return found


def reports_naming_a_recall() -> dict[str, list[str]]:
    """Read every saved report's hidden Box H9, which search never sees."""
    named: dict[str, list[str]] = defaultdict(list)
    with ProcessPoolExecutor(WORKERS) as workers:
        for found in workers.map(_named_in, sorted((BENCH_DIR / "parts").glob("*.jsonl.gz"))):
            for rid, key in found:
                named[rid].append(key)
    return named


def pool(database: str, sheet: str) -> None:
    repo = SQLiteRepository(database)
    retriever = HybridRetriever(repo)
    key = json.loads(KEY.read_text(encoding="utf-8"))
    rows, planted, h9 = [], {}, reports_naming_a_recall()
    for recall in key["recalls"]:
        found = {sha: k for ranked in rankings(retriever, recall).values() for sha, k in ranked}
        # Reports whose hidden paperwork names this recall, to check the grader against.
        events = repo.fetch_events_by_keys(h9.get(recall["id"], []))
        same_code = [k for k, e in events.items() if e.product_code == recall["product_code"]]
        keys = sorted(same_code, key=order)
        named = distinct(repo, keys)
        planted[recall["id"]] = [sha for sha, _ in named[:PLANTED]]
        found = {**dict(named[:PLANTED]), **found}
        events = repo.fetch_events_by_keys(list(found.values()))
        rows.append(
            {
                "id": recall["id"],
                "query": recall["query"],
                "reports": [
                    {"sha": sha, "key": found[sha], "text": events[found[sha]].earliest_description}
                    for sha in sorted(found, key=lambda sha: order(recall["id"], sha))
                ],
            }
        )
    Path(sheet).write_text(json.dumps({"recalls": rows, "planted": planted}), encoding="utf-8")
    print(sum(len(row["reports"]) for row in rows), "reports to grade")


def share(ranked: Iterable[tuple[str, str]], grades: dict[str, int], least: int) -> float:
    return sum(grades[sha] >= least for sha, _ in ranked) / DEPTH


def score(database: str) -> dict[str, Any]:
    retriever = HybridRetriever(SQLiteRepository(database))
    key = json.loads(KEY.read_text(encoding="utf-8"))
    rows: dict[int, list[dict[str, Any]]] = {1: [], 2: []}
    for recall in key["recalls"]:
        ranked = rankings(retriever, recall)
        for least, table in rows.items():
            shares = {mode: share(ranked[mode], recall["grades"], least) for mode in MODES}
            info = {name: recall[name] for name in ("id", "firm", "product_code")}
            table.append({**info, **shares})
    return {name: summarize(rows[least]) for name, least in (("same_fault", 2), ("related", 1))}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    leads = {}
    for other in MODES[1:]:
        delta, low, high = paired_bootstrap_ci(
            [row["hybrid"] for row in rows], [row[other] for row in rows], n_boot=10_000
        )
        leads[other] = {
            "lead": round(delta, 3),
            "by_recall": [round(low, 3), round(high, 3)],
            "by_firm": by_firm(rows, "hybrid", other),
        }
    return {
        "recalls": len(rows),
        "share_of_first_ten": {m: round(fmean(r[m] for r in rows), 3) for m in MODES},
        "recalls_with_any_in_first_ten": {m: sum(r[m] > 0 for r in rows) for m in MODES},
        "by_device_code": {
            code: {
                m: round(fmean(r[m] for r in rows if r["product_code"] == code), 3) for m in MODES
            }
            for code in APP_CODES
        },
        "hybrid_minus": leads,
        "per_recall": rows,
    }


def main(command: str, *paths: str) -> None:
    if command == "draw":
        if KEY.exists():
            raise SystemExit(f"{KEY} already exists, and drawing again would erase its grades.")
        recalls = draw()
        KEY.write_text(json.dumps({"recalls": recalls}, indent=1) + "\n", encoding="utf-8")
        print(Counter(recall["product_code"] for recall in recalls))
    elif command == "pool":
        pool(*paths)
    elif command == "score":
        result = score(*paths)
        Path("docs/answer-key-result.json").write_text(
            json.dumps(result, indent=1) + "\n", encoding="utf-8"
        )
        print(json.dumps({k: {**v, "per_recall": "..."} for k, v in result.items()}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
