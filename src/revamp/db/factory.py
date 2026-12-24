"""Repository factory selecting ParadeDB (`postgresql://`) or SQLite (`sqlite://`)."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

from revamp.config import Settings, get_settings
from revamp.db.postgres import PostgresRepository
from revamp.db.repository import Repository
from revamp.db.sqlite_store import SQLiteRepository


def _parse_sqlite_path(database_url: str) -> str:
    """Extract filesystem path or `:memory:` from a `sqlite://` URL."""
    if database_url in ("sqlite:///:memory:", "sqlite://:memory:"):
        return ":memory:"
    if database_url.startswith("sqlite:////"):
        return database_url[len("sqlite:///") :]
    if database_url.startswith("sqlite:///"):
        return database_url[len("sqlite:///") :]
    parsed = urlparse(database_url)
    path = parsed.path or ""
    if not path:
        raise ValueError(f"Invalid SQLite database URL: {database_url!r}")
    return str(Path(path))


def create_repository(
    database_url: str | None = None,
    settings: Settings | None = None,
) -> Repository:
    """Instantiate the configured `Repository` backend from a database URL or `Settings`."""
    resolved_url = database_url or (settings or get_settings()).database_url
    lowered = resolved_url.lower()
    if lowered.startswith(("postgresql://", "postgres://")):
        return PostgresRepository(dsn=resolved_url)
    if lowered.startswith("sqlite://"):
        return SQLiteRepository(db_path=_parse_sqlite_path(resolved_url))
    raise ValueError(
        f"Unsupported database URL scheme in {resolved_url!r}; "
        "expected 'postgresql://' or 'sqlite:///'."
    )
