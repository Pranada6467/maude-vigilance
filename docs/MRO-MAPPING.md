# Industrial MRO and CMMS deployment mapping

This document maps every table, pipeline stage, and evaluation gate in Revamp from public openFDA MAUDE data onto a factory Computerized Maintenance Management System (CMMS) deployment such as SAP PM, IBM Maximo, or Fiix.

## Core architectural equivalence

Hospital adverse-event surveillance and factory maintenance triage share the same data failure modes: dirty free-text technician logs, fragmented vendor and OEM names across plant sites, exact alphanumeric fault codes and spare-part SKUs buried inside prose, repeated boilerplate templates, and retroactive root-cause edits that contaminate historical backtests. Revamp separates ingestion adapters from storage, hybrid retrieval, clustering, and dossier rendering so a CMMS deployment replaces only the ingestion and entity-spine adapters while reusing the database schema, retrieval engine, and verification gates.

## Table-for-table schema mapping

| Revamp table (`001_schema.sql`) | openFDA MAUDE source | Factory CMMS equivalent (SAP PM / Maximo / Fiix) | Primary key and purpose |
| --- | --- | --- | --- |
| `fda_510k_clearances` | FDA 510(k) archives (`pmn7680` to `pmn96cur`) | Asset master and equipment registry (SAP `EQUI` / `IFLOT`, Maximo `ASSET`, Fiix `Asset`) | Keyed by canonical equipment class or OEM model spec ID; anchors official OEM name, asset family, and commission date. |
| `oem_aliases` | Normalized 510(k) applicants and M&A parent rules | Vendor master alias table (SAP `LFA1` / `LFB1`, Maximo `COMPANIES`) | Keyed by `alias_norm`; maps verified spelling variants to one `canonical_oem`. |
| `device_entities` | Resolved K-number and OEM groupings | Functional location and asset-class rollup (line, machine family, BOM assembly) | Keyed by `entity_id`; stores linked model numbers, spare-part catalog numbers, OEM aliases, and work-order counts. |
| `maude_raw_snapshots` | Immutable openFDA JSON payloads with `content_sha256` | Bitemporal CMMS work-order export snapshots (SAP `AFIH` / `QMEL`, Maximo `WORKORDER`) | Keyed by `(work_order_id, content_sha256)`; preserves exact `valid_time` and `txn_time` for audit replay. |
| `maude_events` | Clean searchable MDR projection | Searchable work-order projection (initial breakdown log only) | Keyed by `work_order_id`; stores asset ID, plant/line code (`product_code` equivalent), `earliest_description`, `extracted_codes`, and `quarantined_*` closure fields. |
| `maude_texts` | `mdr_text[]` entries keyed by `mdr_text_key` | Work-order long-text log entries (`WORKLOG` / SAP `STXL` notes) | Keyed by `(work_order_id, log_seq_id)`; distinguishes initial operator symptom log from later technician repair notes and post-mortem RCA edits. |
| `maude_product_problems` | Deduplicated FDA problem codes | Deduplicated failure hierarchy codes (ISO 14224 / SAP catalog `QMFE` damage and cause codes, Maximo `FAILURECODE`) | Keyed by `(work_order_id, failure_code)`; removes duplicate fault tags emitted by CMMS exports. |
| `maude_code_tokens` | Uppercased hardware, error, and SKU tokens | Uppercased PLC/SCADA alarm codes, OEM fault codes, and spare-part SKUs | Keyed by `(work_order_id, token_upper)`; supports exact fault-code lookup (FDA Track 2 p50 of 1.6500 ms). |
| `mdr_text_key_watermarks` | Daily monotonic `mdr_text_key` sequence table | Daily monotonic work-log sequence watermark (`worklog_id` or immutable append timestamp) | Keyed by `date_opened`; prevents post-closure RCA notes from leaking into point-in-time backtests. |
| `recall_events` | Joined `recall.json` and `enforcement.json` | OEM Technical Service Bulletins (TSBs), Field Modification Instructions (FMIs), and plant CAPAs | Keyed by `bulletin_number`; links bulletin root cause, affected asset models, and issue date to precursor work orders. |
| `box_h9_links` | Parsed Box H9 recall references (3 formats) | Quarantined CAPA / TSB / warranty-claim cross-references added at work-order closure | Keyed by `(work_order_id, link_type, normalized_id)`; excluded from live search and used as a blinded evaluation oracle. |
| `text_embeddings` | `text_sha256` deduplicated 384-dim ONNX vectors | Deduplicated 384-dim local ONNX vectors of normalized symptom descriptions | Keyed by `text_sha256`; eliminates redundant embedding of copy-pasted PM checklists and shift-log templates. |
| `usage_events` | Search, click, dossier export, and vote telemetry | Technician MTTR triage telemetry (queries, opened work orders, helpfulness votes) | Keyed by `event_id`; measures technician adoption and relevance feedback by site or shift. |
| `eval_runs` | Persisted G0 through G4 quality gate reports | Automated weekly retrieval and zero-leakage regression reports | Keyed by `run_id`; tracks nDCG, Recall@50, and span grounding across plant rollouts. |

## Pipeline-for-pipeline mapping

### 1. Ingestion and bitemporal snapshotting

1. In openFDA, `src/revamp/ingest/fda_510k.py`, `recalls.py`, and `maude.py` stream archives, hash raw payloads, deduplicate problem codes, and isolate mutable fields.
2. In a CMMS deployment, replace the HTTP and zip readers with incremental SAP PM (OData or RFC), Maximo (REST or OSLC), or Fiix connectors that write to the same `Repository` batch methods. Map `upsert_510k_records` to the asset registry upsert, `upsert_recall_events` to the TSB and CAPA upsert, and `upsert_maude_batch` to the work-order batch upsert.
3. In CMMS systems, technicians and reliability engineers overwrite work-order closure codes, root-cause fields, and CAPA links weeks after a breakdown. Storing closure-only fields in `quarantined_*` columns and indexing only the initial `Breakdown Symptom` long-text entry enforces the same Gate G0 anti-leakage boundary as openFDA Box H9 quarantine.

### 2. Vendor master canonicalization and asset hierarchy

1. In openFDA, `src/revamp/ingest/entity_resolution.py` maps raw manufacturer strings through the 510(k) K-number spine, transliterates diacritics, strips street addresses and corporate suffixes, fixes known typos, and applies M&A parent rules.
2. In a CMMS deployment, anchor on the ERP asset ID or material master number instead of a K-number. Reuse `normalize_alias_key` and `_CORP_SUFFIX_RE` to merge vendor duplicates across multi-site ERPs while recording explicit resolution provenance on every asset entity. Siemens Energy is a separate company from Siemens AG. Keep its vendor key distinct from Siemens AG and Siemens Industry.

### 3. OEM fault-code tables and spare-part BOM extraction

1. In openFDA, `src/revamp/ingest/h9_parser.py` (`extract_codes_with_offsets`) and `src/revamp/retrieval/hybrid.py` (`extract_device_codes`, `extract_strong_device_codes`) extract dotted error codes (`240.4150`), hyphenated SKUs (`PRT-00490-001`, `Z-800WF` plus compact `Z800WF`), alphanumeric models, and subsystem acronyms (`IFT`, `DIMM`, `PCB`, `PSU`).
2. In a CMMS deployment, extend the exact-code regex patterns with site-specific PLC and CNC fault formats (such as Fanuc `SV0401`, Siemens `F30002`, Allen-Bradley `E04.12`), equipment tag formats (`PMP-104B`, `VFD-22`), and spare-part BOM numbers. Indexing both hyphenated and hyphen-stripped SKU variants ensures a technician typing `Z800WF` retrieves work orders logged as `Z-800WF` and matches against spare-part BOM tables.

### 4. On-premise deduplicated embeddings and hybrid RRF search

1. In openFDA, `src/revamp/retrieval/embeddings.py` runs `BAAI/bge-small-en-v1.5` locally via FastEmbed ONNX over `text_sha256`-deduplicated texts. `HybridRetriever` fuses BM25, adaptive exact-code matching, and dense cosine search via Reciprocal Rank Fusion (`k = 60`) with negation demotion (`src/revamp/retrieval/negation.py`).
2. In a CMMS deployment, run the same retrieval stack inside the plant VPC or on-premise server with zero cloud LLM or embedding egress. Deduplicating by `text_sha256` collapses repetitive preventive-maintenance boilerplate (such as standardized shift-check prefixes and redacted serial numbers). A plant trial could test whether negation demotion reduces false hits when a technician writes "checked hydraulic pressure, no leak observed" during a search for "hydraulic leak".

### 5. MTTR triage, failure clustering, and reliability dossier export

1. In openFDA, `src/revamp/retrieval/clusters.py`, `src/revamp/llm/cluster_labeler.py`, `src/revamp/llm/span_verifier.py`, and `src/revamp/dossier/renderer.py` group recurring failure modes, verify 100% verbatim quotes under Gate G4, compute monthly timelines and pre-recall lead times, and export Markdown, HTML, and headless-Chrome PDF dossiers.
2. In a CMMS deployment, during a line-down breakdown, a maintenance technician enters the asset tag and PLC fault code in the Search panel to inspect matching historical work orders, spare parts replaced, and verified verbatim technician notes. A pilot could compare mean time to repair (MTTR) for similar breakdowns with and without this workflow. No industrial MTTR reduction has been measured. Reliability engineers export the same HTML and PDF dossier template for weekly bad-actor reviews, OEM warranty escalations, and CAPA pre-reads. G4 verifies verbatim quotes in final output. The labeler checks numbers and codes in cluster labels and summaries against source evidence and falls back to deterministic output if validation fails. These checks cannot establish that a quoted value applies to the asset.

### 6. Blinded backtesting with service bulletins and CAPAs

1. In openFDA, Track 1 simulates prospective pre-recall retrieval using only reports on file before `recall_initiation_date`. Track 2 evaluates retrospective blinded retrieval using quarantined `box_h9_links` positives with no date cutoff. Both split recalls by initiation year into train (`<= 2022`) and test (`>= 2023`).
2. In a CMMS deployment, use historical OEM Technical Service Bulletins, repeat-breakdown CAPAs, and warranty claims as ground-truth events. Run `revamp-eval` against chronological train and test cutoffs to measure whether the retrieval configuration retrieves precursor work orders months before unplanned downtime or OEM bulletin publication, gated by G0 (zero closure-field leakage), G2 (vendor resolution accuracy), G3 (hybrid uplift over single-channel search), and G4 (100% verbatim quote verification).

## Reuse boundary summary

| Layer | Reused unchanged | Replaced or configured per plant |
| --- | --- | --- |
| Storage and SQL (`db/migrations/001_schema.sql`, `postgres.py`, `sqlite_store.py`) | ParadeDB BM25, `pgvector` HNSW, `pg_trgm`, SQLite parity, watermark clock, quarantine boundary, `Repository` protocol. | Column aliases or views mapping `product_code` to plant/area code and `k_number` to ERP asset class. |
| Ingestion (`src/revamp/ingest/`) | Bitemporal hashing, `text_sha256` normalization, watermark calibration, leakage flagging, M&A suffix rules. | Source connectors for SAP PM, Maximo, or Fiix exports, plus plant-specific fault-code and BOM SKU regex patterns. |
| Retrieval and LLM (`src/revamp/retrieval/`, `src/revamp/llm/`) | Local ONNX FastEmbed, RRF hybrid fusion, negation demotion, deterministic clustering, Gate G4 exact-substring verifier. | Domain stopword list (replace FDA boilerplate with CMMS boilerplate such as "work order", "technician", "shift") and optional OEM manual fault-code lookup. |
| API, UI, and Dossier (`src/revamp/api/`, `web/`, `src/revamp/dossier/`) | FastAPI endpoints, side-by-side mode compare, temporal as-of jump, usage telemetry, print-grade PDF export. | UI labels ("Work Orders" instead of "MDRs", "Service Bulletins" instead of "Recalls") and plant RBAC middleware. |
