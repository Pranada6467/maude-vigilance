# Revamp technical brief

Revamp is a pre-recall hardware failure intelligence workstation over public FDA MAUDE, 510(k) clearance, and Recall/Enforcement data across three hospital equipment product codes: FRN (infusion pumps), CBK (facility ventilators), and OWB (interventional fluoroscopic X-ray). The active local database (`data/revamp.db`) holds 5,413 MDRs (5,308 clean, 105 leakage-flagged and quarantined), 177,138 FDA 510(k) clearances, 450 joined recalls (150 per product code), 79 resolved device entities, 1,327 calibrated `mdr_text_key` watermarks, 508 Box H9 links across 467 distinct MDRs, and 4,607 deduplicated 384-dim `BAAI/bge-small-en-v1.5` embeddings. Per product code, the corpus contains 1,728 FRN MDRs (1,676 clean, 52 quarantined), 1,947 CBK MDRs (1,907 clean, 40 quarantined), and 1,738 OWB MDRs (1,725 clean, 13 quarantined).

## Four empirical FDA data traps caught live

1. Split recall schemas and `openfda.k_number` contamination. The openFDA `device/recall.json` endpoint carries `k_numbers` and `root_cause_description` but omits Class I/II severity, while `device/enforcement.json` carries `classification` and `recall_initiation_date` but omits `k_numbers`. Joining both feeds 1:1 on `recall_number` (`product_res_number`) and banning `openfda.k_number` avoids pulling unrelated clearances into device histories.
2. Missing `mdr_text[].date_report` and retrospective narrative edits. FDA adverse event narratives frequently lack per-text timestamps, and manufacturers append `Additional Manufacturer Narrative` entries months after a recall. Calibrating a monotonic `mdr_text_key` sequence watermark per `date_received` and indexing only the earliest `Description of Event or Problem` under `date_received < T` and `earliest_text_key <= watermark(T)` blocks future narrative leakage.
3. In-place Box H9 mutation. FDA updates `removal_correction_number` (Box H9), `remedial_action`, and `date_changed` retroactively on historical MDRs once a recall opens. Quarantining those columns out of all search indexes, `asof` views, and dossiers eliminates target leakage and turns Box H9 (parsed across Z-number, RES event ID, and 21 CFR 806 FEI+date formats) into blinded ground truth for the evaluation.
4. OEM alias drift and noisy lexical queries. Manufacturer names fragment across acquisitions (`CareFusion 303, Inc.`, `BD Alaris`, `Becton Dickinson`), and raw FDA recall prose contains boilerplate terms (`device`, `patient`, `potential`, `reported`) that dilute BM25. Joining on K-number against 177,138 510(k) clearances assigns the clearance's OEM to 5,410 of 5,413 events; resolving from the manufacturer name alone agrees with the clearance on 4,491 of 5,378 scored events (0.8351), so the K-number join is doing real work. Separately, stopword-pruned BM25 plus conditional exact-code matching preserves precision on hardware codes like `240.4150` and `K111275`.

## Hard SQL, retrieval, and LLM boundary

SQL owns all deterministic state and regulatory invariants: ParadeDB/PostgreSQL (`001_schema.sql`) and SQLite (`sqlite_store.py`) share one `Repository` contract that enforces `date_received < T`, `earliest_text_key <= watermark(T)`, Box H9 quarantine, 510(k) entity resolution, monthly timelines, and recall precursor lead times. Multi-channel retrieval owns ranking over clean earliest descriptions via weighted Reciprocal Rank Fusion (`bm25` weight 0.25, `dense` weight 1.0, conditional `exact_code` weight 1.15 when hardware codes are present), with an opt-in local ONNX cross-encoder reranker (`jinaai/jina-reranker-v1-tiny-en`). The LLM layer is strictly bounded to natural-language filter parsing (with deterministic regex and Pydantic v2 fallback) and failure-cluster naming; every cluster quote must pass Gate G4 exact-substring and character-offset verification against the indexed narrative, or the labeler drops back to deterministic output.

## Evaluation results (`eval-20261223T012600Z-09c666a4`)

Every metric in this section comes from that one run on `data/revamp.db`, which writes `data/eval-reports/eval_report.json` and `eval_report.md`. The run used SQLite at git `2c8c62eead074ba432e5df6a461d0c0f4b602fb9` (`git_dirty: false`), the `BAAI/bge-small-en-v1.5` embedder and the `jinaai/jina-reranker-v1-tiny-en` reranker on local ONNX with no fallback, and no LLM. The database fingerprint is `aca0ab669ea33672ffe0f31f64d4d40d89ed7b5bcc5f80b07722b197b7b8fb37`. It covers row contents and skips saved evaluation runs and usage events, so it is not the file's own checksum. Latency varies between runs; the ranking metrics should not on the same code and data.

Evaluation runs two blinded tracks on `data/revamp.db`. Both split recalls by initiation year: train `<=2022`, test `>=2023`.

- Track 1 is prospective pre-recall retrieval: a historical simulation that searches only what was on file before each recall was initiated (11 recall cases: 4 train, 7 test).
- Track 2 is retrospective Box-H9-blinded retrieval: it searches the whole corpus with Box H9 hidden and no date cutoff (16 recall cases: 9 train, 7 test, mean searchable prevalence 0.1833 across 0.1429 to 0.4146).

Only Track 1 says anything about finding problems before a recall. Track 2 measures whether search finds the right failure mode, and most of its positives arrived on or after the recall's initiation date. The headline G3 number comes from Track 2.

RRF weights and reranker choice were tuned on Track 2 train. The test split is not an untouched holdout: the negation threshold was moved to `0.35` after one diagnostic run had exposed test metrics.

The split separates recalls, not events or manufacturers, so train and test overlap:

| Track | Candidates in both splits | Positives in both splits | Recall OEMs in both splits | Train positives before / on or after initiation | Test positives before / on or after initiation |
| --- | ---: | ---: | --- | ---: | ---: |
| Track 1 | 30 | 0 | Philips | 59 / 0 | 30 / 0 |
| Track 2 | 29 | 0 | Philips, Becton Dickinson | 90 / 138 | 27 / 37 |
| Both combined | 184 | 0 | Philips, Becton Dickinson, Smiths Medical | | |

G1 fails if any positive appears in both splits. Recalls with no initiation date are excluded and listed in the report; none of the 215 recall events in this database is undated.

| Gate | Status | Metric | Measured | Threshold |
| --- | --- | --- | ---: | --- |
| G0 | PASS | `leakage_violations` (all 5,308 indexed texts scanned; the other 105 of 5,413 events are quarantined and never indexed; 6/6 canary checks) | 0.0000 | `== 0, all indexed texts scanned` |
| G1 | PASS | `valid_track2_pool_ratio` (`full_corpus`, T1=11, T2=16, 0 invalid pools, 0 unembedded events, 0 positives shared across splits) | 1.0000 | `== 1.0, 0 invalid pools, 0 unembedded events, 0 cross-split shared positives` |
| G2 | FAIL | `masked_oem_accuracy` from manufacturer name only (4,491/5,378; coverage 5,381/5,413 = 0.9941; K-number join consistency 5,410/5,410 is an invariant, not accuracy) | 0.8351 | `accuracy >= 0.98, coverage >= 0.95, consistency == 1.0` |
| G3 | FAIL | `ndcg_at_10_delta_vs_best_single` on Track 2 test (7 cases) | +0.0375 | `delta >= 0.05, ci_low > 0, complete pool retrieval` |
| G4 | PASS | `quote_span_verification_rate` on final output (66/66 quotes, 24 clusters, all labeled by rule) | 1.0000 | `== 1.0` |

G4 is a check on final output, not on LLM reliability. It runs after any retry or fallback, and no LLM was called in this run: `llm_attempted` 0, `llm_first_attempt_accepted` 0, `llm_retried` 0, `deterministic_fallback` 24, `quotes_verified` 66, `quotes_rejected` 0, `model_provenance` `deterministic_fallback`. How often an LLM quotes correctly on its first attempt has not been measured.

Primary Track 2 retrieval ablation (16 cases overall, 9 train, 7 test) and query latency:

| Mode | Overall nDCG@10 | Overall R@50 | Overall MRR | Train nDCG@10 | Test nDCG@10 | Test R@50 | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.5291 | 0.7854 | 0.6715 | 0.4827 | 0.5888 | 0.8536 | 6.8500 | 12.6200 |
| `exact_code` | 0.0212 | 0.0125 | 0.0625 | 0.0377 | 0.0000 | 0.0000 | 1.6500 | 8.2300 |
| `dense` | 0.5797 | 0.8174 | 0.7459 | 0.5318 | 0.6412 | 0.9571 | 19.0600 | 33.1700 |
| `bm25_dense` | 0.6114 | 0.8285 | 0.7854 | 0.5590 | 0.6787 | 0.9571 | 25.5600 | 40.2700 |
| `hybrid` | 0.6114 | 0.8285 | 0.7854 | 0.5590 | 0.6787 | 0.9571 | 36.0200 | 138.3500 |
| `hybrid_rerank` | 0.5755 | 0.8285 | 0.7656 | 0.5747 | 0.5766 | 0.9571 | 472.2300 | 772.7100 |

On Track 2, `exact_code` returns zero in-pool hits for FDA recall prose (`prose_queries`), so `hybrid` and `bm25_dense` score identically there. Across all 16 cases the two modes also have identical aggregate scores, although `exact_code` alone reaches 0.0848 nDCG@10 on the four code-bearing queries. Operators can exercise exact matching with hardware codes and SKUs.

Pools contain only events the recall's own search can reach, and G3 ranks that whole scope. Four pools are excluded for having too few usable positives. On Track 2 those are recalls `84579` (train; 4 of 27 positives searchable) and `94589` (test; 1 of 5). Their other positives were filed under a different OEM than the recall's, which is a real gap in the OEM search scope that these metrics do not measure. Track 1 excludes `89820` (0 of 2 positives searchable) and `97502` (its 1 positive is searchable but filed under a K-number the recall does not list).

Honest Gate G3 assessment: on the Track 2 test split (`>=2023`, 7 cases), `hybrid` beats `dense` by `+0.0375` nDCG@10 with a 95% paired bootstrap CI `[-0.0019, +0.0899]` (`MRR` `0.8333` vs `0.7619`, equal `Recall@50`). Across all 16 cases it beats `dense` on both `code_queries` (4 cases: `0.7420` vs `0.7318`) and `prose_queries` (12 cases: `0.5678` vs `0.5290`), while `dense` leads `negation_queries` (6 cases: `0.6344` vs `0.6180`). On Track 1 pre-recall (11 cases), `hybrid` and `dense` nearly tie on nDCG@10 (`0.3788` vs `0.3787`), and `hybrid` leads on Recall@50 (`0.9293` vs `0.9179`) and MRR (`0.5868` vs `0.4913`). The interval includes zero and the gain falls below 0.0500, so `G3` reports `FAIL` at `+0.0375`, and `hybrid` remains the `recommended_mode`.

Opt-in `hybrid_rerank` beats `hybrid` on overall nDCG@20 (`0.6459` vs `0.6374`) and Recall@20 (`0.6351` vs `0.5846`). Against `dense` it gains on train nDCG@10 (`+0.0429`, CI `[-0.1851, +0.2489]`) but loses on test (`-0.0646`, CI `[-0.1853, +0.0398]`), at more than 13x the p50 latency of `hybrid` (`472.2300 ms` vs `36.0200 ms`). The fusion weights were tuned before the pools and BM25 field weights were corrected and have not been re-tuned. Because one mid-tuning diagnostic run exposed test metrics before the negation threshold moved to `0.35`, treat the `+0.0375` test delta as slightly optimistic until verified on a fresh 2026 holdout slice.

## What transfers to industrial MRO

Revamp has only run on FDA data. It has not been tested on a CMMS export, so none of the metrics above should be read as plant performance.

What transfers directly is the engine: the storage schema, point-in-time cutoffs and field quarantine, hybrid retrieval, failure clustering, and exact-quote verification. Those pieces solve problems that work orders share with adverse event reports, such as messy free text, fault codes buried in prose, and root-cause notes added after the fact.

What a plant deployment adapter adds:

- A connector for SAP PM, Maximo, or Fiix that maps work orders, log entries, and closure fields onto the schema.
- The plant's asset registry and vendor master in place of the 510(k) clearances. G2 fails at 0.8351 on names alone, so vendor matching needs a reliable key.
- Site-specific fault-code and part-number patterns, a CMMS stopword list, and user access control.
- A labeled evaluation set, such as service bulletins or repeat-breakdown CAPAs, to re-tune retrieval and rerun the gates before anyone relies on it.

`docs/MRO-MAPPING.md` has the table-by-table mapping.
