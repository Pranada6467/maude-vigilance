"""Runtime configuration for MAUDE Vigilance."""

from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_MACOS_CHROME_PATH = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def detect_chrome_binary() -> str:
    """Locate a local Chrome/Chromium executable for headless PDF export."""
    if _MACOS_CHROME_PATH.is_file():
        return str(_MACOS_CHROME_PATH)
    for candidate in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(candidate)
        if found:
            return found
    return ""


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(
        default="sqlite:///data/revamp.db",
        description="SQLite (`sqlite:///...`) or ParadeDB/PostgreSQL (`postgresql://...`) URL.",
    )
    data_dir: Path = Field(
        default=Path("data"),
        description="Local directory for bulk FDA archives, SQLite DB, and exported artifacts.",
    )
    product_codes: tuple[str, ...] = Field(
        default=("FRN", "CBK", "OWB"),
        description="Scoped FDA device product codes.",
    )
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="FastEmbed model identifier for narrative embeddings.",
    )
    embedding_dim: int = Field(
        default=384,
        description="Dimensionality of stored narrative embeddings.",
    )
    openfda_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="Optional openFDA key, which raises the daily request limit.",
    )
    chrome_bin: str = Field(
        default_factory=detect_chrome_binary,
        description="Path to headless Chrome/Chromium binary for dossier PDF export.",
    )
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached process settings."""
    return Settings()
