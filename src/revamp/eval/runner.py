"""Evaluation orchestrator and Typer CLI (`revamp-eval`) for Gates G0–G4."""

from __future__ import annotations

import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from revamp.config import Settings, get_settings
from revamp.db.factory import create_repository
from revamp.db.protocol import Repository
from revamp.eval.dataset import build_dual_track_dataset
from revamp.eval.gates import (
    evaluate_g0_zero_leakage,
    evaluate_g1_dataset_integrity,
    evaluate_g2_oem_resolution,
    evaluate_g3_retrieval_ablation,
    evaluate_g4_span_grounding,
)
from revamp.llm.cluster_labeler import ClusterLabeler
from revamp.models import EvalReport, ModelProvenance
from revamp.retrieval.embeddings import (
    DeterministicHashEmbedder,
    EmbeddingService,
    FastEmbedService,
    get_embedder,
)
from revamp.retrieval.hybrid import HybridRetriever
from revamp.retrieval.reranker import (
    FastEmbedCrossEncoderService,
    LexicalFallbackReranker,
    RerankerService,
    get_reranker,
)

app = typer.Typer(
    name="revamp-eval",
    help="Dual-track evaluation and G0–G4 quality gate runner for Revamp (MAUDE Vigilance).",
    no_args_is_help=True,
)


def _git(*args: str) -> str | None:
    """Run git in this package's checkout, whatever directory the CLI was started from."""
    try:
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10.0,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _detect_git_state() -> tuple[str, bool | None]:
    """Return `(full HEAD SHA, dirty)`. Untracked files count as dirty; None means unknown."""
    status = _git("status", "--porcelain")
    return _git("rev-parse", "HEAD") or "", None if status is None else bool(status)


def _embedder_provenance(embedder: EmbeddingService) -> ModelProvenance:
    # The offline embedder can carry the configured ONNX model's name, so report the backend too.
    hashed = isinstance(embedder, DeterministicHashEmbedder)
    fallback = hashed or bool(getattr(embedder, "using_fallback", False))
    onnx = isinstance(embedder, FastEmbedService)
    return ModelProvenance(
        model_name=embedder.model_name,
        backend="deterministic-hash"
        if fallback
        else ("fastembed-onnx" if onnx else type(embedder).__name__),
        using_fallback=fallback,
    )


def _reranker_provenance(reranker: RerankerService) -> ModelProvenance:
    onnx = isinstance(reranker, FastEmbedCrossEncoderService)
    return ModelProvenance(
        model_name=reranker.model_name,
        backend="lexical-overlap"
        if reranker.using_fallback
        else ("fastembed-onnx" if onnx else type(reranker).__name__),
        using_fallback=reranker.using_fallback,
    )


def run_evaluation(
    repo: Repository,
    *,
    embedder: EmbeddingService | None = None,
    reranker: RerankerService | None = None,
    settings: Settings | None = None,
    min_positives: int = 5,
    seed: int = 42,
    n_boot: int = 2000,
    persist: bool = True,
) -> EvalReport:
    """Execute full G0–G4 dual-track evaluation and optionally persist the `EvalReport`."""
    # Describe the code and data as they were before the run, which may save its report to the DB.
    git_sha, git_dirty = _detect_git_state()
    db_sha256 = repo.data_sha256()

    cfg = settings or get_settings()
    active_embedder = embedder or get_embedder(cfg, allow_fallback=True)
    active_reranker = reranker or get_reranker(allow_fallback=True)
    retriever = HybridRetriever(repo, embedder=active_embedder, reranker=active_reranker)
    labeler = ClusterLabeler(settings=cfg)

    dataset = build_dual_track_dataset(
        repo,
        product_codes=cfg.product_codes,
        min_positives=min_positives,
        seed=seed,
        embedding_dim=active_embedder.dim,
    )

    g0 = evaluate_g0_zero_leakage(repo)
    g1 = evaluate_g1_dataset_integrity(dataset, repo)
    g2 = evaluate_g2_oem_resolution(repo)
    g3, tracks, ablations, recommended_mode = evaluate_g3_retrieval_ablation(
        dataset,
        retriever,
        n_boot=n_boot,
        seed=seed,
    )
    g4 = evaluate_g4_span_grounding(repo, labeler=labeler)

    gates = [g0, g1, g2, g3, g4]
    passed_all = all(g.passed for g in gates)

    g3_split = str(g3.details.get("g3_eval_split", "overall"))
    t2_train = sum(1 for c in dataset.track2_cases if c.split == "train")
    t2_test = sum(1 for c in dataset.track2_cases if c.split == "test")
    notes = [
        f"Recommended retrieval mode: {recommended_mode}",
        f"G3 evaluation split: {g3_split} "
        f"(Track 2 train <=2022: {t2_train}, test >=2023: {t2_test})",
        f"Track 1 prospective pre-recall cases: {len(dataset.track1_cases)} | "
        f"Track 2 retrospective Box-H9 blinded cases: {len(dataset.track2_cases)}",
    ]
    if (
        any("prose_queries" in case.slices for case in dataset.track2_cases)
        and g3.details.get("track2_prose_exact_code_hits") == 0
    ):
        notes.append(
            "Track 2 FDA recall prose (prose_queries): exact_code returned 0 in-pool hits. "
            "Use hardware-code or SKU operator queries to exercise exact matching."
        )
    notes.extend(
        f"Excluded recall {x.case_id} ({x.track}, {x.split or 'no split'}, {x.reason}): "
        f"{len(x.searchable_positive_ids)} searchable and "
        f"{len(x.unsearchable_positive_ids)} unsearchable positives"
        + (
            ", not counting 21 CFR 806 links, which need a date to match"
            if x.reason == "missing_initiation_date"
            else ""
        )
        for x in dataset.excluded_cases
    )
    if dataset.unembedded_event_ids:
        notes.append(
            f"{len(dataset.unembedded_event_ids)} in-scope events lack a usable embedding; "
            "backfill embeddings and rerun. G1 and G3 fail until then."
        )
    if g1.details.get("corpus_scope") == "dev_slice":
        notes.append(
            "Dev-slice corpus detected (<10 Track 2 pools); rerun on full 2019-2025 corpus "
            "for production sign-off."
        )

    report = EvalReport(
        run_id=f"eval-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}",
        created_at=datetime.now(UTC),
        backend=repo.backend_name(),
        git_sha=git_sha,
        git_dirty=git_dirty,
        db_sha256=db_sha256,
        # Read after the gates ran: both ONNX models load lazily and can fall back mid-run.
        embedder=_embedder_provenance(active_embedder),
        reranker=_reranker_provenance(active_reranker),
        passed_all_gates=passed_all,
        gates=gates,
        tracks=tracks,
        ablations=ablations,
        notes=notes,
    )

    if persist:
        repo.save_eval_run(report)
    return report


def _format_g2_summary(details: dict[str, Any]) -> str:
    """Summarize masked G2 details, or return `""` for reports persisted before masking."""
    if "masked_accuracy" not in details:
        return ""
    consistency = details["referential_consistency"]
    return (
        f"masked accuracy {details['correct_rows']}/{details['scored_rows']} "
        f"({details['masked_accuracy']:.4f}); "
        f"coverage {details['resolved_rows']}/{details['event_rows']} "
        f"({details['masked_coverage']:.4f}); "
        f"referential consistency {consistency['exact_matches']}/{consistency['pair_count']} "
        "(invariant, not accuracy)"
    )


def _format_split_integrity(details: dict[str, Any]) -> list[str]:
    """Render G1 split overlap and positive timing, or `[]` for reports persisted before them."""
    if "track_diagnostics" not in details:
        return []

    def overlap_row(label: str, d: dict[str, Any]) -> str:
        names = [
            _md_cell(", ".join(d[key]) or "none")
            for key in ("cross_split_shared_oems", "cross_split_shared_k_numbers")
        ]
        return (
            f"| {label} | {d['cross_split_shared_candidates']} | "
            f"{d['cross_split_shared_positives']} | {' | '.join(names)} |"
        )

    diagnostics = details["track_diagnostics"]
    lines = [
        "",
        "## Split Integrity & Positive Timing (G1)",
        "",
        *(f"- `{track}`: {d['protocol']}" for track, d in diagnostics.items()),
        f"- Recalls excluded for a missing initiation date: {details['undated_recalls_excluded']}",
        "",
        "Train and test are separated by recall initiation year only, so they can share events, "
        "OEMs, and devices. A positive shared across splits fails G1.",
        "",
        "| Train and test overlap | Shared candidates | Shared positives | Shared OEMs "
        "| Shared K-numbers |",
        "| --- | ---: | ---: | --- | --- |",
        *(overlap_row(f"`{track}`", d) for track, d in diagnostics.items()),
        overlap_row("Both tracks combined", details),
        "",
        "| Track | Split | Positives received before initiation "
        "| Positives received on or after initiation |",
        "| --- | --- | ---: | ---: |",
    ]
    lines.extend(
        f"| `{track}` | {split} | {counts['positives_before_initiation']} | "
        f"{counts['positives_on_or_after_initiation']} |"
        for track, d in diagnostics.items()
        for split, counts in d["positive_timing"].items()
    )
    return lines


def _format_g0_scan(details: dict[str, Any]) -> list[str]:
    """Render how much of the index G0 read, or `[]` for reports persisted before it was counted."""
    if "scanned_rows" not in details:
        return []
    checks = details["canary_checks"]
    scope = "full scan" if details["full_scan_requested"] else "partial scan, requested"
    return [
        "",
        "## Leakage Scan (G0)",
        "",
        f"- Indexed texts scanned: {details['scanned_rows']}/{details['total_rows']} ({scope})",
        f"- Quarantined events, excluded from every index and not scanned: "
        f"{details['quarantined_rows']}",
        f"- Indexed texts with a leakage hit: {details['indexed_leakage_hits']}",
        f"- Canary checks passed: {sum(map(bool, checks.values()))}/{len(checks)}",
    ]


def _format_g4_provenance(details: dict[str, Any]) -> list[str]:
    """Render G4 counters, or `[]` for reports persisted before they were recorded."""
    if "clusters_evaluated" not in details:
        return []
    counters = (
        "clusters_evaluated",
        "llm_attempted",
        "llm_first_attempt_accepted",
        "llm_retried",
        "deterministic_fallback",
        "quotes_verified",
        "quotes_rejected",
        "model_provenance",
    )
    attempted = details["llm_attempted"]
    accepted = details["llm_first_attempt_accepted"]
    reliability = (
        f"{accepted}/{attempted} ({accepted / attempted:.4f}) of first attempts were accepted."
        if attempted
        else "not measured. No LLM was called, so every label and quote was extracted by rule."
    )
    return [
        "",
        "## Quote Grounding Provenance (G4)",
        "",
        "G4 checks the quotes that are finally emitted, after any LLM retry or deterministic "
        "fallback. It does not measure LLM reliability.",
        "",
        f"- Final output: {details['quotes_verified']}/{details['total_quotes']} quotes verified",
        f"- LLM first-attempt reliability: {reliability}",
        "",
        "| Counter | Value |",
        "| --- | ---: |",
        *(f"| `{name}` | {_md_cell(details[name])} |" for name in counters),
    ]


def _format_provenance(report: EvalReport) -> list[str]:
    dirty = {True: "yes (uncommitted changes)", False: "no", None: "unknown"}[report.git_dirty]
    lines = [
        f"- **Git SHA**: `{report.git_sha or 'unknown'}`",
        f"- **Git dirty**: {dirty}",
        f"- `git_dirty: {str(report.git_dirty).lower()}`",
        f"- **DB SHA-256**: `{report.db_sha256 or 'not recorded'}` "
        "(row contents, excluding `eval_runs` and `usage_events`)",
    ]
    for label, model in (("Embedder", report.embedder), ("Reranker", report.reranker)):
        detail = (
            f"`{model.model_name}` (backend `{model.backend}`, "
            f"fallback: {'yes' if model.using_fallback else 'no'})"
            if model
            else "not recorded"
        )
        lines.append(f"- **{label}**: {detail}")
    return lines


def _md_cell(value: object) -> str:
    return str(value).replace("|", "\\|")


def render_eval_markdown(report: EvalReport) -> str:
    """Render an `EvalReport` into a concise Markdown summary table."""
    status = "PASSED" if report.passed_all_gates else "FAILED"
    lines = [
        f"# Revamp Evaluation Report (`{report.run_id}`)",
        "",
        f"- **Status**: **{status}**",
        f"- **Backend**: `{report.backend}`",
        f"- **Created**: `{report.created_at.isoformat()}`",
        *_format_provenance(report),
        "",
        "## Quality Gates (G0–G4)",
        "",
        "| Gate | Name | Status | Metric | Measured | Threshold |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    for g in report.gates:
        st = "PASS" if g.passed else "FAIL"
        lines.append(
            f"| `{g.gate_id}` | {g.name} | **{st}** | `{g.metric_name}` | "
            f"{g.measured_value:.4f} | `{g.threshold}` |"
        )

    g0_gate = next((g for g in report.gates if g.gate_id == "G0"), None)
    if g0_gate is not None:
        lines.extend(_format_g0_scan(g0_gate.details))

    g1_gate = next((g for g in report.gates if g.gate_id == "G1"), None)
    if g1_gate is not None:
        lines.extend(_format_split_integrity(g1_gate.details))

    g2_gate = next((g for g in report.gates if g.gate_id == "G2"), None)
    g2_summary = _format_g2_summary(g2_gate.details) if g2_gate is not None else ""
    if g2_gate is not None and g2_summary:
        lines.extend(["", "## OEM Resolution (G2, K-Number Masked)", "", f"- {g2_summary}"])
        if g2_gate.details.get("name_only_ceiling") is not None:
            d = g2_gate.details
            lines.append(
                f"Name-only ceiling on scored rows {d['name_only_ceiling']:.4f}; "
                f"accuracy per unique name {d['macro_name_accuracy']:.4f} "
                f"({d['unique_raw_names']} names); "
                f"stale stored references {d['stale_reference_k_numbers']}; "
                f"accuracy against recomputed references {d['recomputed_reference_accuracy']:.4f}"
            )
        g2_mismatches = g2_gate.details["sample_mismatches"]
        if g2_mismatches:
            lines.extend(
                [
                    "",
                    "| Raw manufacturer | Resolved OEM | 510(k) reference OEM | Rows |",
                    "| --- | --- | --- | ---: |",
                ]
            )
            lines.extend(
                f"| {_md_cell(m['raw_manufacturer'])} | {_md_cell(m['predicted_oem'])} | "
                f"{_md_cell(m['reference_oem'])} | {m['rows']} |"
                for m in g2_mismatches
            )

    g3_gate = next((g for g in report.gates if g.gate_id == "G3"), None)
    latency_map = (g3_gate.details.get("latency_ms") or {}) if g3_gate is not None else {}

    if report.ablations:
        lines.extend(
            [
                "",
                "## Retrieval Ablation (Primary Track — Overall)",
                "",
                "| Mode | nDCG@10 | nDCG@20 | Recall@20 | Recall@50 | MRR | p50 ms | p95 ms |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mode, metrics in report.ablations.items():
            lat = latency_map.get(mode) or {}
            p50 = f"{lat['p50_ms']:.4f}" if "p50_ms" in lat else "—"
            p95 = f"{lat['p95_ms']:.4f}" if "p95_ms" in lat else "—"
            lines.append(
                f"| `{mode}` | {metrics.get('ndcg_at_10', 0.0):.4f} | "
                f"{metrics.get('ndcg_at_20', 0.0):.4f} | "
                f"{metrics.get('recall_at_20', 0.0):.4f} | "
                f"{metrics.get('recall_at_50', 0.0):.4f} | "
                f"{metrics.get('mrr', 0.0):.4f} | {p50} | {p95} |"
            )

    if g3_gate is not None:
        split_metrics = g3_gate.details.get("split_metrics") or {}
        train_split = split_metrics.get("train") or {}
        test_split = split_metrics.get("test") or {}

        def _fmt_split_comparisons(sp: dict[str, object]) -> str:
            cmps = sp.get("hybrid_comparisons")
            best_s = sp.get("best_single_mode")
            if isinstance(cmps, dict) and cmps and best_s:
                parts = []
                for h_mode, info in cmps.items():
                    if isinstance(info, dict):
                        parts.append(
                            f"`{h_mode} - {best_s}` = {info.get('mean_diff', 0.0):+.4f} "
                            f"(95% CI [{info.get('ci_low', 0.0):+.4f}, "
                            f"{info.get('ci_high', 0.0):+.4f}])"
                        )
                return " | ".join(parts)
            if "mean_diff" in sp:
                return (
                    f"`hybrid - {best_s}` = {float(sp['mean_diff']):+.4f} "
                    f"(95% CI [{float(sp.get('ci_low', 0.0)):+.4f}, "
                    f"{float(sp.get('ci_high', 0.0)):+.4f}])"
                )
            return ""

        if train_split.get("case_count", 0) > 0 or test_split.get("case_count", 0) > 0:
            tr_cmp = _fmt_split_comparisons(train_split)
            te_cmp = _fmt_split_comparisons(test_split)
            lines.extend(
                [
                    "",
                    "## Train (<=2022) vs Test (>=2023) Split Metrics (Primary Track)",
                    "",
                ]
            )
            if test_split.get("case_count", 0) > 0:
                lines.extend(
                    [
                        "The test split is not an untouched holdout: the negation threshold was "
                        "changed after one diagnostic run had exposed test metrics.",
                        "",
                    ]
                )
            lines.extend(
                [
                    f"- **Train (`<=2022`)**: {train_split.get('case_count', 0)} cases"
                    + (f" | {tr_cmp}" if tr_cmp else ""),
                    f"- **Test (`>=2023`)**: {test_split.get('case_count', 0)} cases"
                    + (f" | {te_cmp}" if te_cmp else ""),
                    "",
                    "| Mode | Train nDCG@10 | Train R@50 | Train MRR "
                    "| Test nDCG@10 | Test R@50 | Test MRR |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            train_modes = train_split.get("modes") or {}
            test_modes = test_split.get("modes") or {}
            ordered_modes = list(report.ablations.keys()) or sorted(
                set(train_modes.keys()) | set(test_modes.keys())
            )
            for mode in ordered_modes:
                tr = train_modes.get(mode)
                te = test_modes.get(mode)
                tr_str = (
                    f"{tr['ndcg_at_10']:.4f} | {tr['recall_at_50']:.4f} | {tr['mrr']:.4f}"
                    if tr
                    else "— | — | —"
                )
                te_str = (
                    f"{te['ndcg_at_10']:.4f} | {te['recall_at_50']:.4f} | {te['mrr']:.4f}"
                    if te
                    else "— | — | —"
                )
                lines.append(f"| `{mode}` | {tr_str} | {te_str} |")

        slice_metrics = g3_gate.details.get("query_slice_details") or {}
        if slice_metrics:
            ordered_modes = list(report.ablations.keys())
            header_modes = " | ".join(f"`{m}`" for m in ordered_modes)
            sep_modes = " | ".join("---:" for _ in ordered_modes)
            lines.extend(
                [
                    "",
                    "## Query Slice Ablation (Primary Track — nDCG@10)",
                    "",
                    f"| Slice | Cases | {header_modes} |",
                    f"| --- | ---: | {sep_modes} |",
                ]
            )
            slice_order = ("code_queries", "prose_queries", "negation_queries")
            seen_slices: set[str] = set()
            for sl in (*slice_order, *sorted(slice_metrics.keys())):
                if sl in seen_slices or sl not in slice_metrics:
                    continue
                seen_slices.add(sl)
                s_info = slice_metrics[sl]
                s_modes = s_info.get("modes") or {}
                vals = " | ".join(
                    f"{s_modes[m]['ndcg_at_10']:.4f}" if m in s_modes else "—"
                    for m in ordered_modes
                )
                lines.append(f"| `{sl}` | {s_info.get('case_count', 0)} | {vals} |")

        track_metrics = g3_gate.details.get("track_metrics") or {}
        t1_info = track_metrics.get("track1_pre_recall") or {}
        t2_info = track_metrics.get("track2_h9_blinded") or {}
        if t1_info.get("case_count", 0) > 0 and t2_info.get("case_count", 0) > 0:
            lines.extend(
                [
                    "",
                    "## Track 1 (Pre-Recall) vs Track 2 (Box-H9 Blinded) Summary",
                    "",
                    "Only Track 1 is evidence of pre-recall retrieval. Track 2 searches the whole "
                    "corpus, including events received after the recall began.",
                    "",
                    "| Mode | T1 nDCG@10 | T1 R@50 | T1 MRR | T2 nDCG@10 | T2 R@50 | T2 MRR |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            t1_modes = t1_info.get("modes") or {}
            t2_modes = t2_info.get("modes") or {}
            for mode in report.ablations:
                m1 = t1_modes.get(mode)
                m2 = t2_modes.get(mode)
                s1 = (
                    f"{m1['ndcg_at_10']:.4f} | {m1['recall_at_50']:.4f} | {m1['mrr']:.4f}"
                    if m1
                    else "— | — | —"
                )
                s2 = (
                    f"{m2['ndcg_at_10']:.4f} | {m2['recall_at_50']:.4f} | {m2['mrr']:.4f}"
                    if m2
                    else "— | — | —"
                )
                lines.append(f"| `{mode}` | {s1} | {s2} |")

    g4_gate = next((g for g in report.gates if g.gate_id == "G4"), None)
    if g4_gate is not None:
        lines.extend(_format_g4_provenance(g4_gate.details))

    if report.notes:
        lines.extend(["", "## Notes", ""])
        for note in report.notes:
            lines.append(f"- {note}")

    return "\n".join(lines) + "\n"


def _write_report_files(report: EvalReport, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "eval_report.json"
    md_path = output_dir / "eval_report.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_eval_markdown(report), encoding="utf-8")
    return json_path, md_path


@app.command("run")
def cmd_run(
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Override DATABASE_URL (sqlite:/// or postgresql://)."),
    ] = None,
    min_positives: Annotated[
        int,
        typer.Option("--min-positives", min=1, help="Minimum Box-H9 positives per Track 2 recall."),
    ] = 5,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic seed for sampling & CI.")] = 42,
    n_boot: Annotated[int, typer.Option("--n-boot", min=100, help="Bootstrap resamples.")] = 2000,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Optional directory to write JSON + Markdown reports."),
    ] = None,
    offline_embedder: Annotated[
        bool,
        typer.Option(
            "--offline-embedder",
            help="Force deterministic hash embedder (no downloads).",
        ),
    ] = False,
    no_persist: Annotated[
        bool,
        typer.Option("--no-persist", help="Do not persist EvalReport into eval_runs table."),
    ] = False,
) -> None:
    """Run the full G0–G4 dual-track evaluation suite and print a Markdown summary."""
    settings = get_settings()
    repo = create_repository(database_url=database_url, settings=settings)
    try:
        repo.init_schema()
        embedder: EmbeddingService | None = (
            DeterministicHashEmbedder(dim=settings.embedding_dim) if offline_embedder else None
        )
        reranker: RerankerService | None = (
            LexicalFallbackReranker() if offline_embedder else None
        )
        report = run_evaluation(
            repo,
            embedder=embedder,
            reranker=reranker,
            settings=settings,
            min_positives=min_positives,
            seed=seed,
            n_boot=n_boot,
            persist=not no_persist,
        )
    finally:
        repo.close()

    md = render_eval_markdown(report)
    typer.echo(md)

    if output_dir is not None:
        json_path, md_path = _write_report_files(report, output_dir)
        typer.echo(f"Wrote {json_path} and {md_path}")


@app.command("check-gates")
def cmd_check_gates(
    database_url: Annotated[
        str | None,
        typer.Option("--database-url", help="Override DATABASE_URL (sqlite:/// or postgresql://)."),
    ] = None,
    latest: Annotated[
        bool,
        typer.Option("--latest", help="Check the most recently persisted EvalReport instead."),
    ] = False,
    min_positives: Annotated[int, typer.Option("--min-positives", min=1)] = 5,
    offline_embedder: Annotated[
        bool,
        typer.Option("--offline-embedder", help="Force deterministic hash embedder."),
    ] = False,
    fail_exit: Annotated[
        bool,
        typer.Option("--fail-exit/--no-fail-exit", help="Exit with code 1 when any gate fails."),
    ] = True,
) -> None:
    """Check G0–G4 quality gates and return exit code 0 (all pass) or 1 (any fail)."""
    settings = get_settings()
    repo = create_repository(database_url=database_url, settings=settings)
    try:
        repo.init_schema()
        if latest:
            report = repo.get_latest_eval_run()
            if report is None:
                typer.echo("No persisted evaluation runs found.", err=True)
                raise typer.Exit(code=1)
        else:
            embedder: EmbeddingService | None = (
                DeterministicHashEmbedder(dim=settings.embedding_dim)
                if offline_embedder
                else None
            )
            reranker: RerankerService | None = (
                LexicalFallbackReranker() if offline_embedder else None
            )
            report = run_evaluation(
                repo,
                embedder=embedder,
                reranker=reranker,
                settings=settings,
                min_positives=min_positives,
                persist=True,
            )
    finally:
        repo.close()

    for g in report.gates:
        status = "PASS" if g.passed else "FAIL"
        typer.echo(
            f"[{status}] {g.gate_id} ({g.name}): {g.metric_name}={g.measured_value:.4f} "
            f"(threshold {g.threshold})"
        )
        if g.gate_id == "G2" and (g2_summary := _format_g2_summary(g.details)):
            typer.echo(f"       {g2_summary}")

    if not report.passed_all_gates and fail_exit:
        raise typer.Exit(code=1)
