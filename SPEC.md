# Revamp (MAUDE Vigilance) — Architecture & Contract Specification

## 1. Scope & Product Categories

Revamp indexes FDA MAUDE medical device adverse event reports, FDA 510(k) clearances, and FDA device recalls for three hospital hardware categories:

| Product Code | Category | 2019–2025 Volume | `pma_pmn_number` Fill | Evaluation slice (indexed / quarantined) |
| --- | --- | ---: | ---: | ---: |
| `FRN` | Infusion Pumps | ~1.47M MDRs | 73% | 1,676 / 52 |
| `CBK` | Facility Ventilators | ~109k MDRs | 91% | 1,907 / 40 |
| `OWB` | Interventional Fluoroscopic X-Ray | ~38k MDRs | 94% | 1,725 / 13 |

## 2. Empirical Data Invariants (Enforced Structurally)

1. **Recall–Enforcement Join**: `device/enforcement.json` has `openfda: {}` on 100% of records. Ingestion joins `device/recall.json` 1:1 on `recall_number = product_res_number` (and `event_id = res_event_number`) to obtain `product_code`, `k_numbers`, `firm_fei_number`, and `root_cause_description`.
2. **510(k) Spine & OEM Oracle**: The five official pipe-delimited FDA 510(k) files (`pmn7680`–`pmn96cur`, ~177k clearances) populate `fda_510k_clearances` as the K-number spine and canonical OEM applicant oracle (reference side of `G2`; see section 4).
3. **As-Of Temporal Watermarking**: Bulk MAUDE JSON has 0% population on `mdr_text[].date_report`, while `mdr_text_key` is a strictly monotonic FDA sequence counter. We calibrate `mdr_text_key_watermarks(date_received -> min_mdr_text_key, median_min_key, max_mdr_text_key)`. For any cutoff date `T`, the searchable view includes only rows where:
   - `date_received < T`
   - `earliest_text_key <= watermark(T)` where `earliest_text_key` is `min(mdr_text_key)` restricted to `text_type_code = 'Description of Event or Problem'` (never naive `min(mdr_text_key)`, which frequently selects boilerplate `Additional Manufacturer Narrative`)
   - `leakage_flagged = FALSE`
4. **Mutable Field Quarantine (`G0` = 0 Leakage)**: `removal_correction_number` (Box H9), `remedial_action`, and `date_changed` are stored in quarantined columns (`quarantined_*`) that are excluded from all search indexes, `asof_maude_events()`, and public read projections. Box H9 values are parsed across three formats — Z-numbers (`Z-2718-2020`), FDA RES IDs (`FDA RES 88071`), and 21 CFR 806 FEI-date C&R codes (`3003768277-12/28/2023-01`) — into `box_h9_links` solely for recall attribution and blinded evaluation.
5. **Bitemporal Raw Snapshots**: `maude_raw_snapshots` keys rows by `(mdr_report_key, content_sha256)` with `(valid_time = date_received, txn_time = ingested_at)` so future openFDA in-place mutations append new versions without overwriting history.
6. **Product Problem Deduplication**: `maude_product_problems` enforces `PRIMARY KEY (mdr_report_key, problem)` to eliminate openFDA's 94.5% duplicate-append overcounting artifact.
7. **Embedding Deduplication**: ~42% of CareFusion `FRN` reports share duplicate prefixes. `text_embeddings` is keyed by `text_sha256` (`BAAI/bge-small-en-v1.5`, 384-dim via `fastembed`) so each unique normalized narrative is embedded once.

## 3. Storage Backends & Parity

- **Production**: ParadeDB (`paradedb/paradedb:v0.28.3-pg18`) with `pg_search` (BM25), `vector` (pgvector HNSW cosine), and `pg_trgm` (trigram GIN), initialized from `db/migrations/001_schema.sql` and accessed via `src/revamp/db/postgres.py`.
- **Local / Zero-Docker**: SQLite (`src/revamp/db/sqlite_store.py`) implementing the exact same `Repository` protocol (`src/revamp/db/protocol.py`) using stdlib `sqlite3`, FTS5 BM25, an exact-code token table, and NumPy float32 cosine similarity over deduplicated `text_embeddings`.
- Backend selection is controlled by `DATABASE_URL` via `src/revamp/db/factory.py` (`postgresql://...` -> `PostgresRepository`, `sqlite:///...` -> `SQLiteRepository`).

## 4. Retrieval & Evaluation Architecture

Three independent retrieval channels feed Reciprocal Rank Fusion (RRF) and ablations:
1. **Lexical BM25**: ParadeDB `pg_search` / SQLite FTS5 over `earliest_description`, `extracted_codes_text`, `canonical_oem`, `model_number`, `catalog_number`.
2. **Exact Code / Trigram**: Exact token match on extracted device error/alarm/part codes (`extracted_codes`) plus substring/trigram matching.
3. **Dense Semantic**: 384-dim `BAAI/bge-small-en-v1.5` cosine similarity over deduplicated `text_embeddings`.

Dual-Track Evaluation (`G0–G4`):

The two tracks answer different questions, and only Track 1 is evidence about pre-recall retrieval:
- **Track 1 (prospective pre-recall)**: `cutoff_date = initiation_date`. A historical simulation that searches only what was on file before the recall was initiated.
- **Track 2 (retrospective H9-blinded)**: `cutoff_date = None`. Searches the whole corpus with Box H9 hidden, so positives can be received on or after initiation. It measures failure-mode retrieval, not prediction.

Both tracks split recalls by initiation year (train `<= 2022`, test `>= 2023`). Recalls with neither `recall_initiation_date` nor `event_date_initiated` belong to no split and are listed in `excluded_recalls` as `missing_initiation_date`. The split separates recalls, not events, OEMs, or devices.

Gates:
- **G0 (Zero Leakage)**: 0 quarantined or post-cutoff contamination terms in searchable index / `asof_maude_events`. Scans every indexed text by default and fails if it reads fewer (`scanned_rows < total_rows`). Quarantined events are never indexed, so they are counted but not scanned. Measured on `data/revamp.db`: 0 violations in 5,308 of 5,308 indexed texts, 105 of 5,413 events quarantined, 6/6 canary checks, **PASS**.
- **G1 (Pool Integrity)**: Every case on both tracks has at least one positive, and every pool row is searchable: inside the exact search scope G3 uses for that recall (`case_search_scope`) and backed by a usable embedding. Any in-scope event without a usable embedding fails the gate, and so does any event that is a positive in both train and test. Track 2 prevalence, measured on searchable rows only, must be within 5–60%. Recalls that cannot form a pool are listed for both tracks in `excluded_recalls`. Shared candidates, OEMs, and K-numbers, and positives received before vs. on or after initiation, are reported per track and do not fail the gate. Measured on `data/revamp.db`: 0 invalid pools, 0 unembedded events, 11 Track 1 and 16 Track 2 pools (9 train / 7 test), Track 2 prevalence 0.1429–0.4146, 4 exclusions (2 per track), 0 undated recalls among 215 recall events, **PASS**. Train and test share 0 positives and these candidates: 30 on Track 1, 29 on Track 2, 184 with both tracks combined. Shared recall OEMs are Philips on Track 1, Philips and Becton Dickinson on Track 2, and Smiths Medical as well when combined. On Track 2, 90 of 228 train positives and 27 of 64 test positives were received before initiation; the other 138 and 37 were received on or after it.
- **G2 (K-Number-Masked OEM Resolution)**: Accuracy >= 0.98 among resolved rows and coverage >= 0.95 when resolving from the raw MAUDE manufacturer name alone, scored against the canonical OEM of the 510(k) applicant. The name, device, and reference K-number all come from each report's first raw filing in `maude_raw_snapshots` (insertion order), so editing `maude_events` or re-ingesting a changed report cannot change which rows are scored or their labels. Measured on `data/revamp.db`: accuracy 0.8351 (4,491/5,378), coverage 0.9941 (5,381/5,413), **FAIL**. The K-number join is reported separately as a referential consistency invariant (== 1.0), because ingestion copies the event OEM from that same clearance.
- **G3 (Retrieval Ablation)**: On the Track 2 test split (recalls initiated 2023 or later), the default `hybrid` must beat the best single channel by >= 0.05 nDCG@10 with a paired bootstrap 95% CI above 0. The gate compares full-precision values before rounding for display. The report also shows `hybrid_rerank` for comparison. Every mode ranks the recall's whole search scope, with exact rather than approximate dense scoring. The gate fails whatever the uplift if any pool on either track is invalid, an in-scope event lacks a usable embedding, or a dense-backed mode does not return every pool row. Track 1 (pre-recall precursor discovery and lead time) metrics are reported alongside and do not count toward the uplift. Measured on `data/revamp.db`: +0.0375, CI [-0.0019, +0.0899], 7 test recalls, **FAIL**. This split is not an untouched holdout: the negation threshold was changed to 0.35 after one diagnostic run had exposed test metrics.
- **G4 (Verbatim Quote Verification)**: 100% of emitted cluster quotes must match an exact span of their source narrative. This covers final output, after any LLM retry or deterministic fallback, and is not a measure of LLM reliability. The report counts that separately and it does not affect the gate: `clusters_evaluated`, `llm_attempted`, `llm_first_attempt_accepted`, `llm_retried`, `deterministic_fallback`, `quotes_verified`, `quotes_rejected` (every quote that failed verification, including LLM quotes later replaced), and `model_provenance`. Measured on `data/revamp.db`: 66/66 quotes across 24 clusters, all labeled by rule with no LLM called, **PASS**.

The G2 report now includes a name-only accuracy ceiling for the scored rows, a full mismatch breakdown, and a check for outdated clearance labels. Recomputed labels are diagnostic only. Run `uv run python -m revamp.eval.tune_fusion` to compare search settings by leaving out one training recall at a time. The tuner skips training recalls whose positives occur in a test pool and removes shared negatives from scoring. It prints a recommendation without changing the search settings.

The historical run selected the stronger hybrid on the test split. It selected `hybrid`, so the new rule leaves the result unchanged on that snapshot. The measured values above come from SQLite run `eval-20261223T012600Z-09c666a4` at `2c8c62eead074ba432e5df6a461d0c0f4b602fb9` (`git_dirty: false`). Each report records the git SHA, whether the tree was dirty, the embedder and reranker that actually ran, and `db_sha256`, a fingerprint of all stored rows except `eval_runs` and `usage_events`. Saving a report does not change its fingerprint, and `Repository.data_sha256()` recomputes it. CI runs G0, G1, G2, and G4 on a small synthetic database as a contract and smoke check. It does not enforce G3 or measure retrieval quality.

## 5. Package Layout & Module Boundaries

- `src/revamp/config.py`: `Settings` (database URL, data dir, product codes, embedding config, optional LLM config, Chrome binary auto-detection).
- `src/revamp/models.py`: Shared Pydantic v2 schemas for ingestion, retrieval, dossiers, usage telemetry, and evaluation.
- `src/revamp/db/`: `Repository` protocol, `PostgresRepository`, `SQLiteRepository`, and factory.
- `src/revamp/ingest/`: FDA 510(k), recall/enforcement, MAUDE streaming ingest, watermark calibration, and embedding CLI (`revamp-ingest`).
- `src/revamp/eval/`: Dual-track evaluation & gate runner (`revamp-eval`).
- `src/revamp/api/`: FastAPI service, dossier renderer, Chrome PDF export, and UI (`revamp-api`).
