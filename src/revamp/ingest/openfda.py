"""Download files and query openFDA. The recall, MAUDE and 510(k) loaders share these."""

from __future__ import annotations

import os
import time
import zipfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx
import ijson

from revamp.config import Settings

MANIFEST_URL = "https://api.fda.gov/download.json"
_RETRY_STATUSES = (429, 500, 502, 503, 504)


def open_client(timeout: float) -> httpx.Client:
    return httpx.Client(timeout=timeout, headers={"User-Agent": "revamp-maude-vigilance/0.1"})


def get_json(
    client: httpx.Client,
    settings: Settings,
    url: str,
    params: Mapping[str, Any] | None = None,
    max_retries: int = 4,
) -> dict[str, Any] | None:
    """Return a decoded response, or None when nothing matches (openFDA answers 404)."""
    query = dict(params or {})
    if key := settings.openfda_api_key.get_secret_value().strip():
        query["api_key"] = key
    for attempt in range(max_retries):
        response = client.get(url, params=query)
        if response.status_code == 404:
            return None
        if response.is_success:
            return response.json()
        if response.status_code not in _RETRY_STATUSES or attempt + 1 == max_retries:
            break
        time.sleep(min(2.0 ** (attempt + 1), 15.0))
    # httpx would put the full URL, and with it the API key, into its own error.
    hint = " Check OPENFDA_API_KEY." if response.status_code == 403 else ""
    raise RuntimeError(f"openFDA answered {response.status_code} for {url}.{hint}")


def list_partitions(client: httpx.Client, settings: Settings, dataset: str) -> list[dict[str, Any]]:
    """List the bulk files of a device dataset: `event`, `recall` or `enforcement`."""
    manifest = get_json(client, settings, MANIFEST_URL) or {}
    device = manifest.get("results", {}).get("device", {})
    return [p for p in device.get(dataset, {}).get("partitions", []) if p.get("file")]


def download_file(url: str, dest: Path, client: httpx.Client, force: bool = False) -> Path:
    """Download to `dest` unless it is there already. A partial file never takes its place."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    partial = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url, follow_redirects=True) as response:
        response.raise_for_status()
        with partial.open("wb") as out:
            for chunk in response.iter_bytes(chunk_size=131_072):
                out.write(chunk)
    os.replace(partial, dest)
    return dest


def stream_zip_items(zip_path: Path) -> Iterator[dict[str, Any]]:
    """Yield each object in `results[]` of a bulk zip without loading the file into memory."""
    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.namelist():
            if member.lower().endswith(".json") and not member.startswith("__MACOSX"):
                with archive.open(member, "r") as handle:
                    yield from ijson.items(handle, "results.item")


def first_str(value: Any) -> str:
    """Read an openFDA field, which may be a string, a list of strings, or missing."""
    if isinstance(value, list):
        value = value[0] if value else None
    return "" if value is None else str(value).strip()
