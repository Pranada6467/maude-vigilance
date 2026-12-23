# Revamp — FDA Hardware Failure & Pre-Recall Intelligence

**Live Demo:** [pranada6467--maude-vigilance-web.us-east.modal.run](https://pranada6467--maude-vigilance-web.us-east.modal.run) *(scales to zero on Modal — first cold load takes a few seconds; full 5,413-report SQLite snapshot + local ONNX embeddings/reranker + Chromium PDF export).*

Search, temporal failure-mode clustering, and EU MDR CER/PSUR vigilance dossier generation over FDA medical device adverse events (MAUDE), Recall/Enforcement records, and 510(k) clearances across three hospital hardware product codes:

- `FRN` — Infusion Pumps
- `CBK` — Facility Ventilators
- `OWB` — Interventional Fluoroscopic X-Ray Systems

Full architecture, data invariants, and gate definitions live in [SPEC.md](SPEC.md).

## Core Invariants

1. **1:1 Recall + Enforcement Join:** `device/enforcement.json` has `openfda: {}` on 100% of records, so ingestion joins `device/recall.json` on `product_res_number = recall_number` (fallback `res_event_number = event_id`) to recover `product_code`, device-specific `k_numbers`, `firm_fei_number`, and `root_cause_description`. Product-code-wide `openfda.k_number` lists are never copied onto recalls or MAUDE events.
2. **Temporal Integrity (`as_of_date`):** Bulk MAUDE JSON omits `mdr_text[].date_report`. Ingestion calibrates a daily monotonic `mdr_text_key` watermark from `date_received`, indexes only the earliest `Description of Event or Problem` (`min(mdr_text_key)` restricted to that `text_type_code`), and quarantines mutable fields (`removal_correction_number` / Box H9, `remedial_action`, `date_changed`) from the search index.
3. **Deterministic SQL / Retrieval / LLM Boundary:** PostgreSQL/ParadeDB (or the local SQLite FTS5 + NumPy dev mirror) owns all joins, counts, deduplicated `product_problems`, entity resolution (510(k) K-number spine), and date cutoffs. Language models are restricted to two bounded tasks: cluster labeling (100% exact-substring span check, Gate `G4`) and Pydantic v2 query-filter parsing, with deterministic fallbacks when no API key is configured.
4. **Dual-Track Eval (`G0–G4`):** Uses manufacturer-attested MedWatch Box H9 recall links (Z-numbers, FDA RES IDs, 21 CFR 806 FEI-date C&R codes) stripped from indexed text and queried with FDA's external `reason_for_recall`.

On the real 5,413-report FDA slice, **G2 and G3 fail**. Name-only OEM accuracy was 0.8351 (target 0.9800). Track 2 test nDCG@10 improved by 0.0375 (target 0.0500), with a 95% confidence interval of [-0.0019, +0.0899]. G0, G1 and G4 passed in SQLite run `eval-20261223T012600Z-09c666a4`. See the [evaluation results](docs/FOUNDER-BRIEF.md).

## Quickstart

SQLite is the locally tested path. CI runs ParadeDB integration tests. The `--max-total 1800` quickstart builds a smaller development subset and will produce different metrics.

### 1. Local Dev (Zero-Docker SQLite + Local ONNX Embeddings)

```bash
uv sync
cd web && npm install && npm run build && cd ..

# Ingest 5 official FDA 510(k) files + balanced FRN/CBK/OWB recall & MAUDE slice + local bge-small-en-v1.5 embeddings
uv run revamp-ingest sync-all --mode api-slice --max-per-code-recalls 100 --max-per-slice 80 --max-total 1800 --embed

# Run G0–G4 evaluation gates and persist EvalReport
uv run revamp-eval run --output-dir data/eval-reports

# Start FastAPI + built Vite UI on http://127.0.0.1:8000
uv run revamp-api
```

### 2. Production Database (ParadeDB v0.28.3-pg18: `pg_search` + `pgvector` + `pg_trgm`)

```bash
docker compose up -d
export DATABASE_URL="postgresql://revamp:revamp@localhost:5432/revamp"

# Full 2019–2025 bulk streaming ingest via api.fda.gov/download.json
uv run revamp-ingest sync-all --mode bulk --embed
uv run revamp-eval run --output-dir data/eval-reports
uv run revamp-api
```

## Verification & Tests

```bash
uv run pytest -v
uv run ruff check src tests scripts
```
