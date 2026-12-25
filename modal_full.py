"""Private test site with every report, apart from the public demo in `modal_app.py`.

The database comes from the volume `maude-vigilance-full-test`, and every request needs the
password in the secret of the same name. `DB_SHA256` is the only database it will serve.
"""

from __future__ import annotations

import base64
import hashlib
import os
import secrets
import threading
import time
from collections.abc import Awaitable, Callable, MutableMapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

NAME = "maude-vigilance-full-test"
DB_SHA256 = "280e0331511bebd37a13bddb78eae70f0e6c6c6ddabf5d0c3867f9a14093b4c4"
STORED = "/full/full.db"
SERVED = "/app/data/full.db"
_CHUNK = 64 << 20

Scope = MutableMapping[str, Any]
Asgi = Callable[[Scope, Callable[..., Any], Callable[..., Any]], Awaitable[None]]

app = modal.App(NAME)
volume = modal.Volume.from_name(NAME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ca-certificates", "chromium", "fonts-liberation", "fonts-dejavu-core", "libpq5")
    .pip_install("uv")
    .env(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "FASTEMBED_CACHE_PATH": "/app/.cache/fastembed",
            "HF_HOME": "/app/.cache/huggingface",
        }
    )
    .add_local_file("pyproject.toml", remote_path="/app/pyproject.toml", copy=True)
    .add_local_file("README.md", remote_path="/app/README.md", copy=True)
    .add_local_dir("src", remote_path="/app/src", copy=True, ignore=["**/__pycache__"])
    .add_local_dir("db", remote_path="/app/db", copy=True)
    .run_commands(
        "cd /app && uv pip install --system --no-cache . && mkdir -p /app/data",
        "python -c \"from fastembed import TextEmbedding; "
        "list(TextEmbedding('BAAI/bge-small-en-v1.5').embed(['warmup']))\"",
    )
    .add_local_dir("web/dist", remote_path="/app/web/dist", copy=True)
)


def require_password(inner: Asgi, password: str) -> Asgi:
    """Let a request through only with this password. The user name does not matter."""
    if not password:
        raise ValueError("The site needs a password.")

    async def guarded(scope: Scope, receive: Callable[..., Any], send: Callable[..., Any]) -> None:
        if scope["type"] == "lifespan" or secrets.compare_digest(
            _password(scope), password.encode()
        ):
            await inner(scope, receive, send)
        elif scope["type"] == "http":
            headers = [(b"www-authenticate", b'Basic realm="Private test"')]
            await send({"type": "http.response.start", "status": 401, "headers": headers})
            await send({"type": "http.response.body", "body": b"This test site is private."})

    return guarded


def _password(scope: Scope) -> bytes:
    given = dict(scope.get("headers", ())).get(b"authorization", b"")
    kind, _, encoded = given.partition(b" ")
    if kind.lower() != b"basic":
        return b""
    try:
        return base64.b64decode(encoded, validate=True).partition(b":")[2]
    except ValueError:
        return b""


def copy_file(source: str, target: str) -> None:
    """Copy in parallel, which is much faster from network storage."""
    size = os.path.getsize(source)
    read, write = os.open(source, os.O_RDONLY), os.open(target, os.O_WRONLY | os.O_CREAT, 0o600)

    def part(start: int) -> None:
        end = min(start + _CHUNK, size)
        while start < end:
            data = os.pread(read, end - start, start)
            if not data:
                raise RuntimeError("The database ended early.")
            start += os.pwrite(write, data, start)

    with ThreadPoolExecutor(16) as workers:
        list(workers.map(part, range(0, size, _CHUNK)))
    os.close(read)
    os.close(write)


def _warm_up(site: Any) -> None:
    """Load the model, vectors and index while the first visitor is still reading the page."""
    from revamp.models import SearchFilters
    from revamp.retrieval.embeddings import get_embedder
    from revamp.retrieval.hybrid import HybridRetriever

    started = time.perf_counter()
    retriever = HybridRetriever(site.state.repo, get_embedder(site.state.settings))
    retriever.search(SearchFilters(query_text="battery failed"))
    site.state.retriever = retriever
    print(f"warmed up in {time.perf_counter() - started:.1f}s")


@app.function(image=image, volumes={"/full": volume.read_only()}, timeout=900)
def verify() -> str:
    """Check the uploaded database once, after an upload."""
    with open(STORED, "rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != DB_SHA256:
        raise RuntimeError(f"Unexpected database {found}")
    return found


@app.function(
    image=image,
    volumes={"/full": volume.read_only()},
    secrets=[modal.Secret.from_name(NAME)],
    cpu=2.0,
    memory=4096,
    scaledown_window=300,
    max_containers=1,
    timeout=600,
)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def web() -> Asgi:
    from revamp.api.app import create_app
    from revamp.config import Settings

    started = time.perf_counter()
    copy_file(STORED, SERVED)
    print(f"database copied in {time.perf_counter() - started:.1f}s")
    settings = Settings(
        database_url=f"sqlite:///{SERVED}",
        data_dir=Path("/app/data"),
        chrome_bin="/usr/bin/chromium",
    )
    site = create_app(settings=settings, web_dist_dir=Path("/app/web/dist"))
    threading.Thread(target=_warm_up, args=(site,), daemon=True).start()
    return require_password(site, os.environ["SITE_PASSWORD"])
