"""FDA 510(k), Recall/Enforcement, and MAUDE ingestion package for Revamp."""

from revamp.ingest.entity_resolution import (
    OemResolutionResult,
    build_device_entities_and_aliases,
    canonicalize_oem_name,
    normalize_alias_key,
    resolve_device_and_oem,
    resolve_oem_for_event,
)
from revamp.ingest.fda_510k import (
    FDA_510K_URLS,
    KNumberSpine,
    download_510k_archives,
    load_cached_510k_lookup,
    parse_510k_pipe_stream,
    parse_510k_zip,
    parse_fda_date,
    sync_510k,
)
from revamp.ingest.h9_parser import (
    ExtractedCodeSpan,
    extract_clean_code_tokens,
    extract_codes_with_offsets,
    parse_box_h9,
)
from revamp.ingest.leakage import (
    DESCRIPTION_TEXT_TYPE,
    compute_text_sha256,
    detect_leakage_tokens,
    normalize_text_for_hash,
    select_earliest_clean_description,
)
from revamp.ingest.maude import (
    sync_maude,
    sync_maude_api_slice,
    sync_maude_bulk,
    transform_maude_event,
)
from revamp.ingest.pipeline import (
    build_entities_and_aliases_from_repo,
    calibrate_watermarks_from_repo,
    embed_missing_narratives,
    get_ingest_status,
    run_full_pipeline,
    run_sync_510k,
    run_sync_maude,
    run_sync_recalls,
)
from revamp.ingest.recalls import (
    join_recall_and_enforcement,
    stream_openfda_zip_items,
    sync_recalls,
)
from revamp.ingest.watermarks import (
    calibrate_watermarks,
    calibrate_watermarks_from_pairs,
)

__all__ = [
    "DESCRIPTION_TEXT_TYPE",
    "ExtractedCodeSpan",
    "FDA_510K_URLS",
    "KNumberSpine",
    "OemResolutionResult",
    "build_device_entities_and_aliases",
    "build_entities_and_aliases_from_repo",
    "calibrate_watermarks",
    "calibrate_watermarks_from_pairs",
    "calibrate_watermarks_from_repo",
    "canonicalize_oem_name",
    "compute_text_sha256",
    "detect_leakage_tokens",
    "download_510k_archives",
    "embed_missing_narratives",
    "extract_clean_code_tokens",
    "extract_codes_with_offsets",
    "get_ingest_status",
    "join_recall_and_enforcement",
    "load_cached_510k_lookup",
    "normalize_alias_key",
    "normalize_text_for_hash",
    "parse_510k_pipe_stream",
    "parse_510k_zip",
    "parse_box_h9",
    "parse_fda_date",
    "resolve_device_and_oem",
    "resolve_oem_for_event",
    "run_full_pipeline",
    "run_sync_510k",
    "run_sync_maude",
    "run_sync_recalls",
    "select_earliest_clean_description",
    "stream_openfda_zip_items",
    "sync_510k",
    "sync_maude",
    "sync_maude_api_slice",
    "sync_maude_bulk",
    "sync_recalls",
    "transform_maude_event",
]
