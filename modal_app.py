"""Modal deployment for MAUDE Vigilance Workbench (ASGI FastAPI + React SPA)."""

from __future__ import annotations

from pathlib import Path

import modal

APP_NAME = "maude-vigilance"
RELEASE_BASE = (
    "https://github.com/Pranada6467/maude-vigilance/releases/download/v0.1.0-demo-data"
)

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "ca-certificates",
        "chromium",
        "curl",
        "fonts-liberation",
        "fonts-dejavu-core",
        "gzip",
        "libpq5",
    )
    .pip_install("uv")
    .env(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "CHROME_BIN": "/usr/bin/chromium",
            "DATA_DIR": "/app/data",
            "DATABASE_URL": "sqlite:////app/data/revamp.db",
            "FASTEMBED_CACHE_PATH": "/app/.cache/fastembed",
            "HF_HOME": "/app/.cache/huggingface",
        }
    )
    .add_local_file("pyproject.toml", remote_path="/app/pyproject.toml", copy=True)
    .add_local_file("README.md", remote_path="/app/README.md", copy=True)
    .add_local_dir("src", remote_path="/app/src", copy=True)
    .add_local_dir("db", remote_path="/app/db", copy=True)
    .add_local_dir("web/dist", remote_path="/app/web/dist", copy=True)
    .run_commands(
        "cd /app && uv pip install --system --no-cache .",
        (
            "mkdir -p /app/data/dossiers /app/data/eval-reports "
            "/app/.cache/fastembed /app/.cache/huggingface"
        ),
        (
            f"curl -fsSL {RELEASE_BASE}/revamp.db.gz | gzip -dc > /app/data/revamp.db "
            f"&& curl -fsSL {RELEASE_BASE}/eval_report.json "
            "-o /app/data/eval-reports/eval_report.json "
            f"&& curl -fsSL {RELEASE_BASE}/eval_report.md "
            "-o /app/data/eval-reports/eval_report.md"
        ),
        (
            "python -c \""
            "from fastembed import TextEmbedding; "
            "from fastembed.rerank.cross_encoder import TextCrossEncoder; "
            "list(TextEmbedding('BAAI/bge-small-en-v1.5').embed(['warmup'])); "
            "list(TextCrossEncoder('jinaai/jina-reranker-v1-tiny-en').rerank('q', ['doc']))"
            "\""
        ),
    )
)


@app.function(
    image=image,
    cpu=1.0,
    memory=2048,
    scaledown_window=120,
    max_containers=1,
)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def web():
    """Serve the FastAPI backend and built React SPA."""
    from revamp.api.app import create_app
    from revamp.config import Settings

    settings = Settings(
        database_url="sqlite:////app/data/revamp.db",
        data_dir=Path("/app/data"),
        chrome_bin="/usr/bin/chromium",
    )
    return create_app(settings=settings, web_dist_dir=Path("/app/web/dist"))
