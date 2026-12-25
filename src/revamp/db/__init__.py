"""Database repository abstraction supporting ParadeDB (Postgres) and SQLite."""

from revamp.db.factory import create_repository
from revamp.db.postgres import PostgresRepository
from revamp.db.repository import Repository
from revamp.db.sqlite_store import SQLiteRepository

__all__ = [
    "PostgresRepository",
    "Repository",
    "SQLiteRepository",
    "create_repository",
]
