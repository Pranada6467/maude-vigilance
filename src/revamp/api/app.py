"""FastAPI application factory, SPA static mount, and uvicorn entrypoint."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from revamp.api.routes import router as api_router
from revamp.config import Settings, get_settings
from revamp.db.factory import create_repository
from revamp.db.protocol import Repository

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_WEB_DIST = _REPO_ROOT / "web" / "dist"


def create_app(
    repo: Repository | None = None,
    settings: Settings | None = None,
    *,
    retriever: Any = None,
    labeler: Any = None,
    cluster_builder: Any = None,
    query_parser: Any = None,
    web_dist_dir: Path | None = None,
) -> FastAPI:
    """Construct the Revamp FastAPI application with injected or configured dependencies."""
    resolved_settings = settings or get_settings()
    owns_repo = repo is None
    active_repo = repo if repo is not None else create_repository(settings=resolved_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if owns_repo:
            active_repo.init_schema()
        try:
            yield
        finally:
            if owns_repo:
                active_repo.close()

    app = FastAPI(
        title="Revamp — FDA MAUDE Hardware Vigilance API",
        version="0.1.0",
        description=(
            "Pre-recall hardware failure intelligence over public FDA MAUDE, 510(k), "
            "and Recall/Enforcement datasets (FRN · CBK · OWB)."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = resolved_settings
    app.state.repo = active_repo
    app.state.retriever = retriever
    app.state.labeler = labeler
    app.state.cluster_builder = cluster_builder
    app.state.query_parser = query_parser

    app.include_router(api_router)

    dist_root = (web_dist_dir or _DEFAULT_WEB_DIST).resolve()
    index_html = dist_root / "index.html"
    if index_html.is_file():
        assets_dir = dist_root / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web-assets")

        @app.get("/", include_in_schema=False)
        def serve_spa_root() -> FileResponse:
            return FileResponse(index_html)

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa_fallback(full_path: str) -> FileResponse:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            candidate = (dist_root / full_path).resolve()
            if candidate.is_file() and dist_root in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(index_html)

    return app


def run() -> None:
    """CLI entrypoint matching `revamp-api = 'revamp.api.app:run'`."""
    settings = get_settings()
    uvicorn.run(
        "revamp.api.app:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )
