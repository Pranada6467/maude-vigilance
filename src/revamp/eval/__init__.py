"""Dual-track retrieval evaluation metrics, dataset builders, gates G0–G4, and CLI runner."""

from revamp.eval.dataset import (
    DualTrackDataset,
    EvalQueryCase,
    build_dual_track_dataset,
    build_track1_dataset,
    build_track2_dataset,
    tag_query_slices,
)
from revamp.eval.gates import (
    evaluate_g0_zero_leakage,
    evaluate_g1_dataset_integrity,
    evaluate_g2_oem_resolution,
    evaluate_g3_retrieval_ablation,
    evaluate_g4_span_grounding,
    run_g0_live_canary,
    scan_text_for_leakage,
)
from revamp.eval.metrics import mrr, ndcg_at_k, paired_bootstrap_ci, recall_at_k
from revamp.eval.runner import app, render_eval_markdown, run_evaluation

__all__ = [
    "DualTrackDataset",
    "EvalQueryCase",
    "app",
    "build_dual_track_dataset",
    "build_track1_dataset",
    "build_track2_dataset",
    "evaluate_g0_zero_leakage",
    "evaluate_g1_dataset_integrity",
    "evaluate_g2_oem_resolution",
    "evaluate_g3_retrieval_ablation",
    "evaluate_g4_span_grounding",
    "mrr",
    "ndcg_at_k",
    "paired_bootstrap_ci",
    "recall_at_k",
    "render_eval_markdown",
    "run_evaluation",
    "run_g0_live_canary",
    "scan_text_for_leakage",
    "tag_query_slices",
]
