# Architecture decision records

This document records six engineering decisions in Revamp (MAUDE Vigilance). Each decision responds to a measured failure mode in public openFDA datasets or a regulatory integrity requirement for medical device surveillance.

## ADR-01: Join recall.json and enforcement.json 1:1 and ban openfda.k_number

### Context

openFDA splits device recall data across two endpoints with asymmetric schemas. In live openFDA pulls, `device/enforcement.json` has an empty `openfda: {}` object on 100% of records, so enforcement rows contain `classification`, `recall_initiation_date`, `report_date`, and `reason_for_recall`, while omitting `product_code`, `k_numbers`, `firm_fei_number`, and `root_cause_description`. In contrast, `device/recall.json` contains those device identifiers and root cause text, while omitting consistent enforcement classifications and timing out past 30 seconds when queried with `sort=event_date_initiated:desc`.

Separately, openFDA populates `openfda.k_number` on both recall and MAUDE device records by expanding the 3-letter `product_code` to every historical 510(k) clearance in that class across all manufacturers. A single infusion pump record under `FRN` can list more than 400 unrelated K-numbers belonging to competing OEMs.

### Decision

1. Join `device/recall.json` and `device/enforcement.json` 1:1 in `src/revamp/ingest/recalls.py` (`join_recall_and_enforcement`) using `product_res_number == recall_number` as the primary key and `res_event_number == event_id` as the fallback key.
2. Read device-specific 510(k) identifiers strictly from `recall_row["k_numbers"]` in `_extract_k_numbers` and from report or device fields in `src/revamp/ingest/maude.py` (`_extract_primary_pma_pmn`). Ban `openfda.k_number` across all ingestion paths.
3. Resolve `canonical_oem` by joining extracted K-numbers against the official pipe-delimited FDA 510(k) archives (`pmn7680.zip` through `pmn96cur.zip`, parsed in `src/revamp/ingest/fda_510k.py`), falling back to deterministic manufacturer name normalization in `src/revamp/ingest/entity_resolution.py`.
4. Omit `sort=event_date_initiated:desc` during `device/recall.json` API-slice syncs to prevent openFDA timeouts.

### Consequences

- Of the 450 rows in `recall_events`, 422 carry device-level K-numbers. The remaining 28 have empty `k_numbers` lists and use the OEM name fallback described in decision 3.
- Cross-manufacturer contamination from product-code-wide K-number expansion is eliminated for events with a valid filed K-number. The stored event OEM matches its joined clearance on 5,410 of 5,410 rows, but that is a referential consistency invariant and not an accuracy result, because ingestion copies the OEM from the same clearance.
- The name-normalization fallback in decision 3 is weaker than the K-number join. With K-numbers masked, Gate G2 measures accuracy 0.8351 (4,491/5,378) at coverage 0.9941 (5,381/5,413) on `data/revamp.db`, below its 0.98 accuracy bar, so G2 currently reports `FAIL`.
- Recalls that lack a recall-level `k_numbers` field fall back to `(product_code, canonical_oem)` scoping in `get_linked_recalls`, which is broader than a single K-number match.

## ADR-02: Calibrate a monotonic mdr_text_key watermark for missing date_report

### Context

Pre-recall backtesting requires answering a strict point-in-time question: what evidence existed strictly before cutoff date `T`. In bulk openFDA MAUDE JSON, `mdr_text[].date_report` is unpopulated on 100% of text entries. Manufacturers append retrospective `Additional Manufacturer Narrative` entries months or years after `date_received`, often summarizing post-recall root cause investigations. Selecting the naive minimum `mdr_text_key` across all text types can also pick an `Additional Manufacturer Narrative` entry rather than the original complaint text.

### Decision

1. Restrict indexed narrative selection in `src/revamp/ingest/leakage.py` (`select_earliest_clean_description`) to `min(mdr_text_key)` where `text_type_code == "Description of Event or Problem"`. Exclude `Additional Manufacturer Narrative` and all other text types from search and clustering.
2. Exploit the strictly increasing FDA `mdr_text_key` sequence counter by calibrating daily watermarks (`min_mdr_text_key`, `median_min_key`, `max_mdr_text_key`, `sample_count`) in `src/revamp/ingest/watermarks.py` (`calibrate_watermarks`) and persisting them in `mdr_text_key_watermarks`. Enforce non-decreasing monotonicity across sorted `date_received` rows so `watermark(T)` behaves as a monotonic clock.
3. Enforce three conjunctive predicates on every as-of query (`asof_maude_events(cutoff_date)` in `db/migrations/001_schema.sql` and `_build_filter_where` in `src/revamp/db/sqlite_store.py`): `leakage_flagged = FALSE`, `date_received < cutoff_date`, and `(watermark IS NULL OR (earliest_text_key IS NOT NULL AND earliest_text_key <= watermark))`.

### Consequences

- Events received on the exact cutoff date (`date_received == cutoff_date`) and backfilled narratives with `earliest_text_key == watermark + 1` or `NULL` are excluded deterministically across SQL, BM25, exact-code, dense, timeline, and dossier paths.
- Watermark accuracy depends on having representative daily `mdr_text_key` samples in `mdr_text_key_watermarks`. Sparse date ranges fall back to the nearest subsequent `median_min_key` or prior `max_mdr_text_key`.

## ADR-03: Quarantine Box H9 across three formats and reuse it as a blinded eval oracle

### Context

MedWatch Box H9 (`removal_correction_number`), `remedial_action`, and `date_changed` are mutable FDA fields updated retroactively when a firm initiates a recall. Exposing these fields in search indexes or narrative text causes label leakage in pre-recall evaluation. At the same time, public MAUDE reports lack an explicit ground-truth label mapping complaints to recalls.

Inspection of live openFDA MAUDE records shows three distinct Box H9 formats:
- FDA Z-numbers such as `Z-2718-2020` and `Z-0094-2024`.
- FDA RES event IDs such as `FDA RES 88071`, `RES #88071`, `Z-RES-88071`, and bare 5 to 6 digit IDs.
- 21 CFR 806 FEI-date correction and removal codes such as `3003768277-12/28/2023-01`, which openFDA occasionally truncates at 24 characters.

### Decision

1. Isolate `removal_correction_number`, `remedial_action`, and `date_changed` inside dedicated `quarantined_*` columns on `maude_events`. Never include them in `maude_events_fts`, `idx_maude_events_bm25`, `maude_code_tokens`, `asof_maude_events()`, `MaudeEventRecord` read projections, or dossier templates.
2. Scan every `earliest_description` during ingestion with `detect_leakage_tokens` (`src/revamp/ingest/leakage.py`) to set `leakage_flagged = TRUE` on any narrative mentioning Z-numbers, RES IDs, 21 CFR 806 codes, or recall terminology (`recall`, `FSCA`, `field action`, `correction and removal`).
3. Parse Box H9 into normalized rows in `box_h9_links` (`src/revamp/ingest/h9_parser.py`, `parse_box_h9`) covering Z-numbers, RES IDs, and 21 CFR 806 FEI-date codes (including 24-character truncations, matched within a 45-day window around recall initiation).
4. Use `box_h9_links` strictly offline in `src/revamp/eval/dataset.py` and `src/revamp/eval/gates.py` to attribute recall positives on both tracks and to enforce Gate G0 zero leakage via corpus scanning plus an isolated live canary (`run_g0_live_canary`).

### Consequences

- A structural leakage source becomes a reproducible, zero-manual-labeling evaluation oracle across 16 Track 2 recall pools (9 train initiated `<= 2022`, 7 test initiated `>= 2023`) with 0 Gate G0 leakage violations across all 5,308 indexed texts (105 quarantined) in SQLite run `eval-20261223T012600Z-09c666a4` at `2c8c62eead074ba432e5df6a461d0c0f4b602fb9` (`git_dirty: false`).
- Track 2 is retrospective H9-blinded retrieval, not pre-recall prediction. It has no date cutoff, and on `data/revamp.db` 175 of its 292 positives (138 of 228 train, 37 of 64 test) were received on or after their recall's initiation date. Only Track 1, which cuts off at the initiation date, simulates prospective pre-recall retrieval.
- The split separates recalls by initiation year, not events or manufacturers. Track 2 train and test share 29 candidate events and two OEMs (Philips and Becton Dickinson), but no positives. Gate G1 reports this overlap and fails if any positive is shared. Recalls with no initiation date are excluded rather than assigned to a split; the current database has none.
- The test split is not an untouched holdout. The negation threshold was changed to `0.35` after one diagnostic run had exposed test metrics.
- Track 1 depends on pre-recall MDRs with Box H9 links, whereas Track 2 can still generate positives from post-initiation linked reports (8 Track 2 cases have exclusively post-initiation positives, including 28 in recall `89913`). Recalls whose reports are never linked via Box H9 at all are missed on both tracks.

## ADR-04: Pair ParadeDB production storage with SQLite zero-Docker Repository parity

### Context

Production multi-channel search over tens or hundreds of thousands of adverse events requires single-engine ACID storage combining BM25 ranking, dense cosine similarity, trigram exact-code matching, and relational temporal joins. Requiring Docker and a running PostgreSQL cluster for every developer machine, unit test, and pilot laptop blocks fast iteration and local evaluation.

### Decision

1. Define a `@runtime_checkable` `Repository` protocol in `src/revamp/db/protocol.py` specifying all ingestion upserts, temporal queries, retrieval channels, evaluation helpers, and telemetry operations.
2. Implement `PostgresRepository` in `src/revamp/db/postgres.py` against `db/migrations/001_schema.sql` for ParadeDB (`paradedb/paradedb:v0.28.3-pg18`), using `pg_search` BM25 (`idx_maude_events_bm25`, `pdb.score`, `|||`), `pgvector` HNSW cosine search (`vector(384)`, `vector_cosine_ops`), and `pg_trgm` GIN indexes.
3. Implement `SQLiteRepository` in `src/revamp/db/sqlite_store.py` mirroring the exact schema semantics and G0 leakage invariants using SQLite WAL mode, FTS5 (`maude_events_fts` with `unicode61`), `maude_code_tokens`, and NumPy float32 matrix cosine similarity over `text_embeddings.embedding` BLOBs.
4. Route between backends purely by `DATABASE_URL` scheme (`postgresql://` or `sqlite:///`) in `src/revamp/db/factory.py` (`create_repository`).

### Consequences

- Full ingestion, hybrid retrieval, FastAPI routes, React UI, Chrome PDF export, and G0 through G4 evaluation run locally without Docker, while production and CI integration tests deploy unchanged application code against ParadeDB.
- Both stores must maintain identical SQL filter invariants, and static contract tests in `tests/test_postgres_contract.py` are required to prevent schema or signature drift between `postgres.py` and `sqlite_store.py`.

## ADR-05: Deduplicate local ONNX embeddings by normalized text_sha256

### Context

FDA MAUDE narratives contain high boilerplate repetition. Manufacturer complaint templates share identical text across thousands of MDRs (for example, roughly 42% shared narrative prefixes on CareFusion reports) and vary only by whitespace or FDA FOIA redaction markers `(b)(4)` and `(b)(6)`. Sending narratives to hosted embedding APIs introduces recurring cost, network latency, and data-egress concerns for future hospital or factory deployments.

### Decision

1. Compute `earliest_description_sha256` in `src/revamp/ingest/leakage.py` (`normalize_text_for_hash` and `compute_text_sha256`) by applying Unicode NFKC normalization, stripping `(b)(4)` and `(b)(6)` markers, lowercasing, and collapsing whitespace. Keep the stored `earliest_description` column verbatim so exact quote offsets remain untouched.
2. Key the `text_embeddings` table by `text_sha256` rather than `mdr_report_key` so identical normalized narratives compute and store one 384-dimensional vector.
3. Run embeddings locally through FastEmbed ONNX (`BAAI/bge-small-en-v1.5`, 384 dimensions) in `src/revamp/retrieval/embeddings.py` (`FastEmbedService`), with a lazy initialization path and an offline BLAKE2b `DeterministicHashEmbedder` fallback for unit tests and air-gapped CI (`REVAMP_OFFLINE_EMBEDDER=1`).

### Consequences

- Embedding backfill cost and storage scale with unique failure descriptions rather than raw event count, with zero external API calls.
- Switching embedding models requires clearing or versioning `text_embeddings` by `model_name` before recomputing cosine scores.

## ADR-06: Enforce Gate G4 exact-substring spans and a strict SQL and LLM boundary

### Context

In medical vigilance (EU MDR CER and PSUR appendices) and industrial reliability triage, a single fabricated error code or altered number (such as `240.4150` rewritten as `240.4151`) invalidates an evidence dossier. Unrestricted RAG pipelines blur entity resolution, filtering, ranking, and narrative generation inside a single prompt, making hallucinations impossible to audit or bound.

### Decision

1. Keep all quantitative and safety-critical operations strictly deterministic in SQL and Python: 510(k) entity resolution, canonical OEM mapping, `as_of_date` and watermark enforcement, recall linkage, hardware code extraction, BM25, exact-code matching, dense cosine similarity, weighted RRF fusion, negation demotion, and monthly timelines.
2. Restrict the optional LLM layer (`llm_provider="none"` by default) to two bounded tasks: parsing natural-language queries into Pydantic v2 `SearchFilters` (`src/revamp/llm/query_parser.py`) and proposing human-readable labels, summaries, and quotes for pre-computed failure clusters (`src/revamp/llm/cluster_labeler.py`).
3. Enforce Gate G4 in `src/revamp/llm/span_verifier.py` (`verify_quote_span` and `verify_cluster_quotes`): every quote must satisfy `source_text[char_start:char_end] == quote` with zero character, case, whitespace, or numeric alterations. Any LLM response that fails schema validation or span verification falls back deterministically to `parse_query_deterministic` or verbatim sentence extraction (`labeled_by="deterministic"`).

### Consequences

- Gate G4 measures 1.0000 (66/66 quotes across 24 clusters) on `data/revamp.db`. That is final-output integrity only: all 24 clusters were labeled by the deterministic path and no LLM was called, so LLM first-attempt reliability is unmeasured. The report counts LLM attempts, retries, fallbacks, and rejected quotes separately from the pass rate. The application runs without an external LLM key.
- Deterministic fallback labels are more terse than LLM-authored summaries, trading prose fluency for strict auditability.
