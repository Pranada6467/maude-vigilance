"""Run gates G0–G4 (`revamp-eval run`) and publish a run (`revamp-eval publish`)."""

from __future__ import annotations

import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from revamp.config import Settings, get_settings
from revamp.db.factory import create_repository
from revamp.db.repository import Repository
from revamp.eval.ablation import evaluate_g3_retrieval
from revamp.eval.dataset import HOLDOUT_FROM_YEAR, build_dual_track_dataset
from revamp.eval.gates import (
    evaluate_g0_zero_leakage,
    evaluate_g1_dataset_integrity,
    evaluate_g2_oem_resolution,
    evaluate_g4_span_grounding,
)
from revamp.eval.report import (
    FULL,
    SAMPLE,
    render_eval_markdown,
    replace_published_block,
    write_report_files,
)
from revamp.models import EvalReport, ModelProvenance
from revamp.retrieval.embeddings import (
    DeterministicHashEmbedder,
    EmbeddingService,
    FastEmbedService,
    get_embedder,
)
from revamp.retrieval.hybrid import HybridRetriever

app = typer.Typer(
    name="revamp-eval",
    help="Evaluation gates G0–G4 for MAUDE Vigilance.",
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
    # A hash embedder can carry the configured ONNX model's name, so report what actually ran.
    backends = {FastEmbedService: "fastembed-onnx", DeterministicHashEmbedder: "deterministic-hash"}
    kind = type(embedder)
    return ModelProvenance(
        model_name=embedder.model_name, backend=backends.get(kind, kind.__name__)
    )


def run_evaluation(
    repo: Repository,
    *,
    embedder: EmbeddingService | None = None,
    settings: Settings | None = None,
    min_positives: int = 5,
    seed: int = 42,
    n_boot: int = 2000,
    persist: bool = True,
) -> EvalReport:
    """Run every gate and optionally save the report to the database."""
    # Describe the code and data as they were before the run, which may save its report to the DB.
    git_sha, git_dirty = _detect_git_state()
    db_sha256 = repo.data_sha256()

    cfg = settings or get_settings()
    active_embedder = embedder or get_embedder(cfg)
    # Search carries on without a model, but scoring that would describe a different system.
    active_embedder.embed_query("Check that the model loads")
    dataset = build_dual_track_dataset(
        repo,
        product_codes=cfg.product_codes,
        min_positives=min_positives,
        seed=seed,
        embedding_dim=active_embedder.dim,
    )
    g3, comparisons = evaluate_g3_retrieval(
        dataset, HybridRetriever(repo, embedder=active_embedder), n_boot=n_boot, seed=seed
    )
    gates = [
        evaluate_g0_zero_leakage(repo),
        evaluate_g1_dataset_integrity(dataset, repo),
        evaluate_g2_oem_resolution(repo),
        g3,
        evaluate_g4_span_grounding(repo),
    ]

    notes = [
        f"{dataset.reserved_recall_groups} recalls initiated from {HOLDOUT_FROM_YEAR} on are a "
        "reserved holdout. Their outcomes were not read."
    ]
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

    created_at = datetime.now(UTC)
    report = EvalReport(
        run_id=f"eval-{created_at.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}",
        created_at=created_at,
        backend=repo.backend_name(),
        git_sha=git_sha,
        git_dirty=git_dirty,
        db_sha256=db_sha256,
        embedder=_embedder_provenance(active_embedder),
        passed_all_gates=all(g.passed for g in gates),
        gates=gates,
        comparisons=comparisons,
        notes=notes,
    )
    if persist:
        repo.save_eval_run(report)
    return report


_DatabaseUrl = Annotated[
    str | None,
    typer.Option("--database-url", help="Override DATABASE_URL (sqlite:/// or postgresql://)."),
]


@app.command("run")
def cmd_run(
    database_url: _DatabaseUrl = None,
    min_positives: Annotated[
        int,
        typer.Option("--min-positives", min=1, help="Minimum Box H9 positives per Track 2 recall."),
    ] = 5,
    seed: Annotated[int, typer.Option("--seed", help="Seed for sampling and intervals.")] = 42,
    n_boot: Annotated[int, typer.Option("--n-boot", min=100, help="Bootstrap resamples.")] = 2000,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Also write the JSON and Markdown reports here."),
    ] = None,
    offline_embedder: Annotated[
        bool,
        typer.Option("--offline-embedder", help="Use hash embeddings. For synthetic data only."),
    ] = False,
    no_persist: Annotated[
        bool, typer.Option("--no-persist", help="Do not save the report to the database.")
    ] = False,
    fail_exit: Annotated[
        bool, typer.Option("--fail-exit", help="Exit with code 1 unless every gate passes.")
    ] = False,
) -> None:
    """Run the full evaluation and print a Markdown report."""
    settings = get_settings()
    repo = create_repository(database_url=database_url, settings=settings)
    try:
        repo.init_schema()
        report = run_evaluation(
            repo,
            embedder=(
                DeterministicHashEmbedder(dim=settings.embedding_dim) if offline_embedder else None
            ),
            settings=settings,
            min_positives=min_positives,
            seed=seed,
            n_boot=n_boot,
            persist=not no_persist,
        )
    finally:
        repo.close()

    typer.echo(render_eval_markdown(report))
    if output_dir is not None:
        json_path, md_path = write_report_files(report, output_dir)
        typer.echo(f"Wrote {json_path} and {md_path}")
    if fail_exit and not report.passed_all_gates:
        raise typer.Exit(code=1)


@app.command("publish")
def cmd_publish(database_url: _DatabaseUrl = None) -> None:
    """Replace the committed report on this data and its page with a run from a clean commit."""
    if _detect_git_state()[1] is not False:
        typer.echo("Commit first: a published run must name the exact code it ran.", err=True)
        raise typer.Exit(code=1)
    repo = create_repository(database_url=database_url, settings=get_settings())
    try:
        repo.init_schema()  # The released sample is older than the newest tables.
        kept = FULL if repo.complete_years() else SAMPLE
        report = run_evaluation(repo, persist=False)
    finally:
        repo.close()
    package_dir = Path(__file__).resolve().parent
    page = package_dir.parents[2] / kept.document
    updated = replace_published_block(page.read_text(encoding="utf-8"), report, kept.data)
    (package_dir / kept.report).write_text(
        report.model_dump_json(indent=1) + "\n", encoding="utf-8"
    )
    page.write_text(updated, encoding="utf-8")
    typer.echo(f"Published {report.run_id}. Commit {kept.document} and {kept.report}.")
