"""FDA 510(k) pipe-delimited archive downloader, stream parser, and K-number spine loader."""

from __future__ import annotations

import os
import zipfile
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from datetime import date, datetime
from pathlib import Path

import httpx

from revamp.config import Settings
from revamp.db.protocol import Repository
from revamp.ingest.entity_resolution import canonicalize_oem_name, normalize_alias_key
from revamp.models import Fda510kRecord, OemAliasRecord

FDA_510K_URLS: tuple[str, ...] = (
    "https://www.accessdata.fda.gov/premarket/ftparea/pmn7680.zip",
    "https://www.accessdata.fda.gov/premarket/ftparea/pmn8185.zip",
    "https://www.accessdata.fda.gov/premarket/ftparea/pmn8690.zip",
    "https://www.accessdata.fda.gov/premarket/ftparea/pmn9195.zip",
    "https://www.accessdata.fda.gov/premarket/ftparea/pmn96cur.zip",
)


def _decode_line(raw: str | bytes) -> str:
    if isinstance(raw, str):
        return raw.lstrip("\ufeff")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def parse_fda_date(raw: str | None) -> date | None:
    """Parse common FDA date formats (`MM/DD/YYYY`, `YYYYMMDD`, `YYYY-MM-DD`)."""
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%Y%m%d", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s[:10], fmt).date()
        except ValueError:
            continue
    return None


def parse_510k_pipe_stream(
    lines: Iterable[str | bytes],
    source_file: str = "",
    product_codes: Collection[str] | None = None,
) -> Iterator[Fda510kRecord]:
    """Stream-parse an FDA pipe-delimited (`|`) 510(k) release buffer.

    Handles both UTF-8 and legacy Latin-1 FDA exports and ignores unescaped quotes inside
    device names by splitting directly on `|`.
    """
    allowed_codes = {c.strip().upper() for c in product_codes} if product_codes else None
    header_idx: dict[str, int] | None = None

    for raw_line in lines:
        line = _decode_line(raw_line).rstrip("\r\n")
        if not line:
            continue

        fields = line.split("|")
        if header_idx is None:
            upper_fields = [f.strip().upper() for f in fields]
            if "KNUMBER" in upper_fields and "APPLICANT" in upper_fields:
                header_idx = {name: i for i, name in enumerate(upper_fields)}
                continue
            # Fallback to canonical FDA 22-column positional layout if header is omitted
            header_idx = {
                "KNUMBER": 0,
                "APPLICANT": 1,
                "DECISIONDATE": 11,
                "DECISION": 12,
                "REVIEWADVISECOMM": 13,
                "PRODUCTCODE": 14,
                "STATEORSUMM": 15,
                "TYPE": 18,
                "DEVICENAME": 21,
            }

        def _col(
            name: str,
            _fields: list[str] = fields,
            _hidx: dict[str, int] = header_idx,
        ) -> str:
            idx = _hidx.get(name)
            if idx is None or idx >= len(_fields):
                return ""
            return _fields[idx].strip()

        k_number = _col("KNUMBER").upper()
        if not k_number:
            continue

        prod_code = _col("PRODUCTCODE").upper()
        if allowed_codes is not None and prod_code not in allowed_codes:
            continue

        applicant = _col("APPLICANT")
        canonical_oem = canonicalize_oem_name(applicant)
        yield Fda510kRecord(
            k_number=k_number,
            applicant=applicant,
            canonical_oem=canonical_oem,
            device_name=_col("DEVICENAME"),
            product_code=prod_code,
            decision_date=parse_fda_date(_col("DECISIONDATE")),
            decision_code=_col("DECISION"),
            clearance_type=_col("TYPE"),
            statement_or_summary=_col("STATEORSUMM"),
            advisory_committee=_col("REVIEWADVISECOMM"),
            source_file=source_file,
        )


def parse_510k_zip(
    zip_path: Path,
    product_codes: Collection[str] | None = None,
) -> Iterator[Fda510kRecord]:
    """Stream-parse all pipe-delimited text members inside an FDA 510(k) zip archive."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.endswith("/") or member.startswith("__MACOSX"):
                continue
            with zf.open(member, "r") as fp:
                yield from parse_510k_pipe_stream(
                    fp,
                    source_file=f"{zip_path.name}:{member}",
                    product_codes=product_codes,
                )


def _download_file_atomic(
    url: str,
    dest: Path,
    client: httpx.Client,
    force: bool = False,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url, follow_redirects=True) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as out:
            for chunk in resp.iter_bytes(chunk_size=65_536):
                out.write(chunk)
    os.replace(tmp, dest)
    return dest


def download_510k_archives(
    cache_dir: Path,
    urls: Sequence[str] = FDA_510K_URLS,
    force: bool = False,
    client: httpx.Client | None = None,
    timeout: float = 120.0,
) -> list[Path]:
    """Download and cache the 5 official FDA 510(k) zip archives atomically."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    http = client or httpx.Client(
        timeout=timeout,
        headers={"User-Agent": "revamp-maude-vigilance/0.1"},
    )
    paths: list[Path] = []
    try:
        for url in urls:
            filename = url.rsplit("/", 1)[-1]
            dest = cache_dir / filename
            paths.append(_download_file_atomic(url, dest, client=http, force=force))
    finally:
        if owns_client:
            http.close()
    return paths


def load_cached_510k_lookup(
    data_dir: Path,
    product_codes: Collection[str] | None = None,
) -> dict[str, Fda510kRecord]:
    """Load a `k_number -> Fda510kRecord` lookup map from cached local 510(k) zip archives."""
    cache_dir = data_dir / "raw" / "510k"
    if not cache_dir.is_dir():
        return {}
    lookup: dict[str, Fda510kRecord] = {}
    for zip_path in sorted(cache_dir.glob("*.zip")):
        for rec in parse_510k_zip(zip_path, product_codes=product_codes):
            lookup[rec.k_number] = rec
    return lookup


class KNumberSpine:
    """K-number lookup cache backed by an in-memory map with `Repository` protocol fallback."""

    def __init__(
        self,
        records: Mapping[str, Fda510kRecord] | None = None,
        repo: Repository | None = None,
    ) -> None:
        self._cache: dict[str, Fda510kRecord | None] = (
            {k.strip().upper(): v for k, v in records.items()} if records else {}
        )
        self._repo = repo

    def get(self, k_number: str) -> Fda510kRecord | None:
        k_clean = k_number.strip().upper()
        if not k_clean:
            return None
        if k_clean in self._cache:
            return self._cache[k_clean]
        if self._repo is None:
            return None

        profile = self._repo.resolve_entity(k_number=k_clean)
        if profile is None or not profile.canonical_oem:
            self._cache[k_clean] = None
            return None

        has_510k_prov = any(
            p.get("source") == "fda_510k_clearances" for p in profile.provenance
        )
        if not has_510k_prov:
            self._cache[k_clean] = None
            return None

        rec = Fda510kRecord(
            k_number=k_clean,
            applicant=profile.oem_aliases[0] if profile.oem_aliases else profile.canonical_oem,
            canonical_oem=profile.canonical_oem,
            device_name=profile.brand_names[0] if profile.brand_names else "",
            product_code=profile.product_codes[0] if profile.product_codes else "",
        )
        self._cache[k_clean] = rec
        return rec

    def as_mapping(self) -> dict[str, Fda510kRecord]:
        return {k: v for k, v in self._cache.items() if v is not None}


def sync_510k(
    repo: Repository,
    settings: Settings,
    product_codes: Sequence[str] | None = None,
    force_download: bool = False,
    batch_size: int = 2000,
    urls: Sequence[str] = FDA_510K_URLS,
    local_zips: Sequence[Path] | None = None,
    client: httpx.Client | None = None,
) -> tuple[dict[str, int], dict[str, Fda510kRecord]]:
    """Download (if needed), parse, and idempotently upsert FDA 510(k) clearances."""
    cache_dir = settings.data_dir / "raw" / "510k"
    zip_paths = (
        list(local_zips)
        if local_zips is not None
        else download_510k_archives(cache_dir, urls=urls, force=force_download, client=client)
    )

    records_read = 0
    records_written = 0
    batch: list[Fda510kRecord] = []
    aliases: dict[str, OemAliasRecord] = {}
    lookup: dict[str, Fda510kRecord] = {}

    for zip_path in zip_paths:
        for rec in parse_510k_zip(zip_path, product_codes=product_codes):
            records_read += 1
            lookup[rec.k_number] = rec
            batch.append(rec)

            norm = normalize_alias_key(rec.applicant)
            if norm and rec.canonical_oem and norm not in aliases:
                aliases[norm] = OemAliasRecord(
                    alias_norm=norm,
                    raw_name=rec.applicant,
                    canonical_oem=rec.canonical_oem,
                    source="fda_510k_k_number",
                    confidence=1.0,
                )

            if len(batch) >= batch_size:
                records_written += repo.upsert_510k_records(batch)
                batch.clear()

    if batch:
        records_written += repo.upsert_510k_records(batch)
        batch.clear()

    aliases_written = repo.upsert_oem_aliases(list(aliases.values())) if aliases else 0
    stats = {
        "files_processed": len(zip_paths),
        "records_read": records_read,
        "records_written": records_written,
        "aliases_written": aliases_written,
    }
    return stats, lookup
