export type ProductCode = "FRN" | "CBK" | "OWB";
export type RetrievalMode = "hybrid" | "hybrid_rerank" | "bm25" | "exact_code" | "dense";

export interface HealthResponse {
  status: "ok";
  backend: string;
  product_codes: string[];
  chrome_available: boolean;
  latest_eval_summary: {
    run_id: string;
    created_at: string;
    passed_all_gates: boolean;
    gates: Record<string, boolean>;
    ablations: Record<string, Record<string, number>>;
  } | null;
  top_entity_count: number;
}

export interface TopEntityItem {
  entity_id: string;
  k_number: string | null;
  product_code: string;
  canonical_oem: string;
  device_name: string;
  brand_names: string[];
  model_numbers: string[];
  mdr_count: number;
}

export interface TopEntitiesResponse {
  items: TopEntityItem[];
  count: number;
}

export interface ProvenanceEntry {
  source?: string;
  ref?: string;
  detail?: string;
}

export interface ResolvedEntityProfile {
  query_input: string;
  canonical_oem: string;
  k_numbers: string[];
  product_codes: string[];
  oem_aliases: string[];
  brand_names: string[];
  model_numbers: string[];
  catalog_numbers: string[];
  provenance: ProvenanceEntry[];
  total_mdrs_as_of: number;
}

export interface TimelineBucket {
  period: string;
  count: number;
  event_types: Record<string, number>;
}

export interface EvidenceQuote {
  mdr_report_key: string;
  report_number: string;
  date_received: string;
  quote: string;
  char_start: number;
  char_end: number;
  verified: boolean;
}

export interface FailureCluster {
  cluster_id: string;
  label: string;
  summary: string;
  event_count: number;
  share_pct: number;
  top_codes: string[];
  quotes: EvidenceQuote[];
  labeled_by: "llm" | "deterministic";
}

export interface LinkedRecallSummary {
  res_event_number: string;
  recall_number: string;
  classification: string;
  initiation_date: string | null;
  reason_for_recall: string;
  root_cause_description: string;
  k_numbers: string[];
  precursor_count: number;
  first_precursor_date: string | null;
  lead_time_months: number | null;
}

export interface EntityResolveResponse {
  entity: ResolvedEntityProfile;
  timeline: TimelineBucket[];
  clusters: FailureCluster[];
  linked_recalls: LinkedRecallSummary[];
  as_of_watermark_key: number | null;
}

export interface SearchFilters {
  k_number: string | null;
  product_code: ProductCode | null;
  brand_or_oem: string | null;
  as_of_date: string | null;
  query_text: string;
  exact_codes: string[];
  exclude_terms: string[];
  event_types: string[];
  limit: number;
}

export interface SearchHit {
  mdr_report_key: string;
  report_number: string;
  date_received: string;
  product_code: string;
  pma_pmn_number: string;
  canonical_oem: string;
  brand_name: string;
  model_number: string;
  catalog_number: string;
  event_type: string;
  earliest_description: string;
  extracted_codes: string[];
  product_problems: string[];
  score: number;
  channel_scores: Record<string, number>;
}

export interface SearchResponse {
  filters: SearchFilters;
  total_candidates: number;
  hits: SearchHit[];
  retrieval_mode: string;
  as_of_watermark_key: number | null;
  latency_ms: number;
}

export interface SearchRequestPayload {
  k_number?: string | null;
  product_code?: ProductCode | null;
  brand_or_oem?: string | null;
  as_of_date?: string | null;
  query_text?: string;
  raw_query?: string;
  exact_codes?: string[];
  exclude_terms?: string[];
  event_types?: string[];
  mode: RetrievalMode;
  limit?: number;
  invite_code?: string;
}

export interface SearchCompareRequestPayload {
  k_number?: string | null;
  product_code?: ProductCode | null;
  brand_or_oem?: string | null;
  as_of_date?: string | null;
  query_text?: string;
  raw_query?: string;
  exact_codes?: string[];
  exclude_terms?: string[];
  event_types?: string[];
  modes?: RetrievalMode[];
  limit?: number;
  invite_code?: string;
}

export interface SearchCompareOverlapSummary {
  unique_hits: number;
  in_all_modes: number;
  exact_code_match_counts: Record<string, number>;
}

export interface SearchCompareResponse {
  filters: SearchFilters;
  as_of_watermark_key: number | null;
  modes: string[];
  results: Record<string, SearchResponse>;
  extracted_query_codes: string[];
  rank_shifts: Record<string, Record<string, number | null>>;
  overlap_summary: SearchCompareOverlapSummary;
  total_latency_ms: number;
}

export interface TemporalJumpContext {
  recallNumber: string;
  classification: string;
  initiationDate: string;
  cutoffDate: string;
}

export interface UsageEventPayload {
  invite_code: string;
  event_type: "search" | "click" | "dossier_view" | "pdf_export" | "feedback";
  query_text?: string;
  filters?: Record<string, unknown>;
  result_ids?: string[];
  clicked_id?: string | null;
  feedback_mdr_key?: string | null;
  feedback_vote?: "up" | "down" | null;
}

export interface UsageSummaryResponse {
  total_events: number;
  unique_sessions: number;
  by_event_type: Record<string, number>;
  feedback_votes: Record<string, number>;
}

export interface GateResult {
  gate_id: string;
  name: string;
  passed: boolean;
  metric_name: string;
  measured_value: number;
  threshold: string;
  details: Record<string, unknown>;
}

export interface EvalRecallScore {
  res_event_number: string;
  recall_number: string;
  product_code: string;
  classification: string;
  split: "train" | "test";
  initiation_date: string | null;
  pool_size: number;
  positive_count: number;
  recall_at_20: number;
  ndcg_at_20: number;
  mrr: number;
  lead_time_months: number | null;
}

export interface EvalTrackResult {
  track_name: string;
  retrieval_mode: string;
  recall_count: number;
  mean_recall_at_20: number;
  mean_ndcg_at_20: number;
  mean_mrr: number;
  median_lead_time_months: number | null;
  per_recall?: EvalRecallScore[];
}

export interface EvalReport {
  run_id: string;
  created_at: string;
  backend: string;
  git_sha: string;
  /** Null when git state was unknown; absent on reports saved before it was recorded. */
  git_dirty?: boolean | null;
  passed_all_gates: boolean;
  gates: GateResult[];
  tracks: EvalTrackResult[];
  ablations: Record<string, Record<string, number>>;
  notes: string[];
}

export interface NoEvalRunsResponse {
  status: "no_eval_runs";
}
