-- Revamp (MAUDE Vigilance) authoritative schema for ParadeDB v0.28.3-pg18

CREATE EXTENSION IF NOT EXISTS pg_search;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- 1. Ingestion run tracking
CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    status TEXT NOT NULL,
    records_read BIGINT NOT NULL DEFAULT 0,
    records_written BIGINT NOT NULL DEFAULT 0,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- 2. FDA 510(k) clearances spine & canonical OEM oracle (pmn7680 - pmn96cur)
CREATE TABLE IF NOT EXISTS fda_510k_clearances (
    k_number TEXT PRIMARY KEY,
    applicant TEXT NOT NULL,
    canonical_oem TEXT NOT NULL,
    device_name TEXT NOT NULL DEFAULT '',
    product_code TEXT NOT NULL,
    decision_date DATE,
    decision_code TEXT NOT NULL DEFAULT '',
    clearance_type TEXT NOT NULL DEFAULT '',
    statement_or_summary TEXT NOT NULL DEFAULT '',
    advisory_committee TEXT NOT NULL DEFAULT '',
    source_file TEXT NOT NULL DEFAULT '',
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_fda_510k_product_code ON fda_510k_clearances (product_code);
CREATE INDEX IF NOT EXISTS idx_fda_510k_canonical_oem ON fda_510k_clearances (canonical_oem);
CREATE INDEX IF NOT EXISTS idx_fda_510k_decision_date ON fda_510k_clearances (decision_date);

-- 3. Canonical OEM alias map
CREATE TABLE IF NOT EXISTS oem_aliases (
    alias_norm TEXT PRIMARY KEY,
    raw_name TEXT NOT NULL,
    canonical_oem TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'curated_rule',
    confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_oem_aliases_canonical ON oem_aliases (canonical_oem);

-- 4. Resolved device entities
CREATE TABLE IF NOT EXISTS device_entities (
    entity_id TEXT PRIMARY KEY,
    k_number TEXT,
    product_code TEXT NOT NULL,
    canonical_oem TEXT NOT NULL,
    device_name TEXT NOT NULL DEFAULT '',
    brand_names JSONB NOT NULL DEFAULT '[]'::jsonb,
    model_numbers JSONB NOT NULL DEFAULT '[]'::jsonb,
    catalog_numbers JSONB NOT NULL DEFAULT '[]'::jsonb,
    oem_aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
    provenance JSONB NOT NULL DEFAULT '[]'::jsonb,
    mdr_count BIGINT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_device_entities_code_oem
    ON device_entities (product_code, canonical_oem);
CREATE INDEX IF NOT EXISTS idx_device_entities_k_number
    ON device_entities (k_number);

-- 5. Joined FDA recall + enforcement events
CREATE TABLE IF NOT EXISTS recall_events (
    recall_number TEXT PRIMARY KEY,
    res_event_number TEXT NOT NULL,
    classification TEXT NOT NULL DEFAULT '',
    product_code TEXT NOT NULL,
    k_numbers JSONB NOT NULL DEFAULT '[]'::jsonb,
    firm_fei_number TEXT NOT NULL DEFAULT '',
    recalling_firm TEXT NOT NULL DEFAULT '',
    canonical_oem TEXT NOT NULL DEFAULT '',
    reason_for_recall TEXT NOT NULL DEFAULT '',
    root_cause_description TEXT NOT NULL DEFAULT '',
    event_date_initiated DATE,
    recall_initiation_date DATE,
    report_date DATE,
    status TEXT NOT NULL DEFAULT '',
    product_description TEXT NOT NULL DEFAULT '',
    code_info TEXT NOT NULL DEFAULT '',
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_recall_events_res_event
    ON recall_events (res_event_number);
CREATE INDEX IF NOT EXISTS idx_recall_events_code_init_date
    ON recall_events (product_code, recall_initiation_date);
CREATE INDEX IF NOT EXISTS idx_recall_events_canonical_oem
    ON recall_events (canonical_oem);
CREATE INDEX IF NOT EXISTS idx_recall_events_k_numbers_gin
    ON recall_events USING GIN (k_numbers);

-- 6. Bitemporal immutable raw MAUDE JSON snapshots
CREATE TABLE IF NOT EXISTS maude_raw_snapshots (
    mdr_report_key TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    valid_time DATE NOT NULL,
    txn_time TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    raw_json JSONB NOT NULL,
    -- Insertion order. NOW() is identical for every row of a transaction, so txn_time can tie.
    snapshot_seq BIGSERIAL NOT NULL,
    PRIMARY KEY (mdr_report_key, content_sha256)
);
ALTER TABLE maude_raw_snapshots ADD COLUMN IF NOT EXISTS snapshot_seq BIGSERIAL NOT NULL;

CREATE INDEX IF NOT EXISTS idx_maude_raw_snapshots_key_txn
    ON maude_raw_snapshots (mdr_report_key, txn_time DESC);

-- 7. MAUDE events (searchable clean columns + strictly quarantined mutable columns)
CREATE TABLE IF NOT EXISTS maude_events (
    mdr_report_key TEXT PRIMARY KEY,
    report_number TEXT NOT NULL DEFAULT '',
    date_received DATE NOT NULL,
    date_of_event DATE,
    event_type TEXT NOT NULL DEFAULT '',
    product_code TEXT NOT NULL,
    pma_pmn_number TEXT NOT NULL DEFAULT '',
    raw_manufacturer TEXT NOT NULL DEFAULT '',
    canonical_oem TEXT NOT NULL DEFAULT '',
    brand_name TEXT NOT NULL DEFAULT '',
    generic_name TEXT NOT NULL DEFAULT '',
    model_number TEXT NOT NULL DEFAULT '',
    catalog_number TEXT NOT NULL DEFAULT '',
    lot_number TEXT NOT NULL DEFAULT '',
    earliest_text_key BIGINT,
    earliest_description TEXT NOT NULL DEFAULT '',
    earliest_description_sha256 TEXT NOT NULL DEFAULT '',
    extracted_codes JSONB NOT NULL DEFAULT '[]'::jsonb,
    extracted_codes_text TEXT NOT NULL DEFAULT '',
    leakage_flagged BOOLEAN NOT NULL DEFAULT FALSE,
    -- Quarantined mutable fields: NEVER indexed, NEVER exposed by asof_maude_events()
    quarantined_removal_correction_number TEXT,
    quarantined_remedial_action JSONB,
    quarantined_date_changed DATE,
    content_sha256 TEXT NOT NULL DEFAULT '',
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_maude_events_product_date
    ON maude_events (product_code, date_received);
CREATE INDEX IF NOT EXISTS idx_maude_events_knum_date
    ON maude_events (pma_pmn_number, date_received);
CREATE INDEX IF NOT EXISTS idx_maude_events_oem_date
    ON maude_events (canonical_oem, date_received);
CREATE INDEX IF NOT EXISTS idx_maude_events_date_received
    ON maude_events (date_received);
CREATE INDEX IF NOT EXISTS idx_maude_events_earliest_text_key
    ON maude_events (earliest_text_key);
CREATE INDEX IF NOT EXISTS idx_maude_events_desc_sha256
    ON maude_events (earliest_description_sha256);
CREATE INDEX IF NOT EXISTS idx_maude_events_extracted_codes_gin
    ON maude_events USING GIN (extracted_codes);

-- ParadeDB pg_search BM25 index over clean searchable columns ONLY
CREATE INDEX IF NOT EXISTS idx_maude_events_bm25 ON maude_events
USING bm25 (
    mdr_report_key,
    earliest_description,
    extracted_codes_text,
    canonical_oem,
    model_number,
    catalog_number
)
WITH (key_field = 'mdr_report_key');

-- Trigram GIN indexes for exact/fuzzy code and narrative substring lookups
CREATE INDEX IF NOT EXISTS idx_maude_events_desc_trgm
    ON maude_events USING GIN (earliest_description gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_maude_events_codes_trgm
    ON maude_events USING GIN (extracted_codes_text gin_trgm_ops);

-- 8. Individual MAUDE text entries (preserving monotonic mdr_text_key)
CREATE TABLE IF NOT EXISTS maude_texts (
    mdr_report_key TEXT NOT NULL REFERENCES maude_events (mdr_report_key) ON DELETE CASCADE,
    mdr_text_key BIGINT NOT NULL,
    text_type_code TEXT NOT NULL,
    text_content TEXT NOT NULL,
    text_sha256 TEXT NOT NULL,
    date_report DATE,
    PRIMARY KEY (mdr_report_key, mdr_text_key)
);

CREATE INDEX IF NOT EXISTS idx_maude_texts_key ON maude_texts (mdr_text_key);
CREATE INDEX IF NOT EXISTS idx_maude_texts_type ON maude_texts (text_type_code);

-- 9. Deduplicated product problems per MDR
CREATE TABLE IF NOT EXISTS maude_product_problems (
    mdr_report_key TEXT NOT NULL REFERENCES maude_events (mdr_report_key) ON DELETE CASCADE,
    problem TEXT NOT NULL,
    PRIMARY KEY (mdr_report_key, problem)
);

CREATE INDEX IF NOT EXISTS idx_maude_product_problems_problem
    ON maude_product_problems (problem);

-- 10. Monotonic mdr_text_key sequence clock watermarks by date_received
CREATE TABLE IF NOT EXISTS mdr_text_key_watermarks (
    date_received DATE PRIMARY KEY,
    min_mdr_text_key BIGINT NOT NULL,
    median_min_key BIGINT NOT NULL,
    max_mdr_text_key BIGINT NOT NULL,
    sample_count INTEGER NOT NULL
);

-- 11. Parsed Box H9 recall links (quarantined for attribution & blinded evaluation only)
CREATE TABLE IF NOT EXISTS box_h9_links (
    mdr_report_key TEXT NOT NULL REFERENCES maude_events (mdr_report_key) ON DELETE CASCADE,
    raw_value TEXT NOT NULL,
    link_type TEXT NOT NULL,
    normalized_id TEXT NOT NULL,
    fei_number TEXT NOT NULL DEFAULT '',
    cr_date DATE,
    PRIMARY KEY (mdr_report_key, link_type, normalized_id)
);

CREATE INDEX IF NOT EXISTS idx_box_h9_links_norm_id
    ON box_h9_links (normalized_id);
CREATE INDEX IF NOT EXISTS idx_box_h9_links_type_norm_id
    ON box_h9_links (link_type, normalized_id);
CREATE INDEX IF NOT EXISTS idx_box_h9_links_fei_date
    ON box_h9_links (fei_number, cr_date);

-- 12. Deduplicated narrative embeddings (384-dim BAAI/bge-small-en-v1.5)
CREATE TABLE IF NOT EXISTS text_embeddings (
    text_sha256 TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    embedding vector(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_text_embeddings_hnsw
    ON text_embeddings USING hnsw (embedding vector_cosine_ops);

-- 13. Application usage telemetry & user relevance feedback
CREATE TABLE IF NOT EXISTS usage_events (
    event_id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    invite_code TEXT NOT NULL DEFAULT '',
    event_type TEXT NOT NULL,
    query_text TEXT NOT NULL DEFAULT '',
    filters JSONB NOT NULL DEFAULT '{}'::jsonb,
    result_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    clicked_id TEXT,
    feedback_mdr_key TEXT,
    feedback_vote TEXT
);

CREATE INDEX IF NOT EXISTS idx_usage_events_created_at ON usage_events (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_usage_events_type ON usage_events (event_type);

-- 14. Persisted G0-G4 evaluation runs
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    git_sha TEXT NOT NULL DEFAULT '',
    backend TEXT NOT NULL,
    passed_all_gates BOOLEAN NOT NULL,
    summary JSONB NOT NULL,
    report JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_created_at ON eval_runs (created_at DESC);

-- 15. Deterministic watermark lookup & as-of temporal projection function
CREATE OR REPLACE FUNCTION mdr_text_key_watermark(cutoff_date DATE)
RETURNS BIGINT
LANGUAGE SQL
STABLE
AS $$
    SELECT COALESCE(
        (
            SELECT median_min_key
            FROM mdr_text_key_watermarks
            WHERE date_received >= cutoff_date
            ORDER BY date_received ASC
            LIMIT 1
        ),
        (
            SELECT max_mdr_text_key
            FROM mdr_text_key_watermarks
            WHERE date_received < cutoff_date
            ORDER BY date_received DESC
            LIMIT 1
        )
    );
$$;

CREATE OR REPLACE FUNCTION asof_maude_events(cutoff_date DATE)
RETURNS TABLE (
    mdr_report_key TEXT,
    report_number TEXT,
    date_received DATE,
    date_of_event DATE,
    event_type TEXT,
    product_code TEXT,
    pma_pmn_number TEXT,
    raw_manufacturer TEXT,
    canonical_oem TEXT,
    brand_name TEXT,
    generic_name TEXT,
    model_number TEXT,
    catalog_number TEXT,
    lot_number TEXT,
    earliest_text_key BIGINT,
    earliest_description TEXT,
    earliest_description_sha256 TEXT,
    extracted_codes JSONB,
    extracted_codes_text TEXT,
    content_sha256 TEXT
)
LANGUAGE SQL
STABLE
AS $$
    WITH wm AS (
        SELECT mdr_text_key_watermark(cutoff_date) AS max_key
    )
    SELECT
        e.mdr_report_key,
        e.report_number,
        e.date_received,
        e.date_of_event,
        e.event_type,
        e.product_code,
        e.pma_pmn_number,
        e.raw_manufacturer,
        e.canonical_oem,
        e.brand_name,
        e.generic_name,
        e.model_number,
        e.catalog_number,
        e.lot_number,
        e.earliest_text_key,
        e.earliest_description,
        e.earliest_description_sha256,
        e.extracted_codes,
        e.extracted_codes_text,
        e.content_sha256
    FROM maude_events e
    CROSS JOIN wm
    WHERE e.leakage_flagged = FALSE
      AND e.date_received < cutoff_date
      AND (
          wm.max_key IS NULL
          OR (e.earliest_text_key IS NOT NULL AND e.earliest_text_key <= wm.max_key)
      );
$$;
