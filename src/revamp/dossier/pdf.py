"""Headless Chrome/Chromium PDF export for regulatory dossier HTML."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from revamp.config import Settings, detect_chrome_binary


def resolve_chrome_binary(chrome_bin: str | None = None) -> str:
    """Resolve and validate an executable Chrome/Chromium path."""
    candidate = (chrome_bin or "").strip()
    if not candidate:
        candidate = Settings().chrome_bin.strip() or detect_chrome_binary()
    if not candidate:
        raise RuntimeError(
            "Headless Chrome/Chromium binary not found. Install Google Chrome or set CHROME_BIN."
        )

    candidate_path = Path(candidate)
    if candidate_path.is_file():
        return str(candidate_path)

    found = shutil.which(candidate)
    if found:
        return found

    raise RuntimeError(f"Configured Chrome binary does not exist or is not executable: {candidate}")


def render_pdf_from_html(
    html: str,
    chrome_bin: str | None = None,
    *,
    timeout_seconds: int = 45,
) -> bytes:
    """Render an HTML string to PDF bytes via headless Chrome `--print-to-pdf`.

    Writes HTML to a temporary directory, invokes headless Chrome with an isolated profile
    directory, validates the `%PDF-` header, and cleans up all temporary artifacts.
    """
    if not html or not html.strip():
        raise ValueError("Cannot render PDF from empty HTML content.")

    resolved_chrome = resolve_chrome_binary(chrome_bin)

    with tempfile.TemporaryDirectory(prefix="revamp_dossier_pdf_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        html_path = tmp_root / "dossier.html"
        pdf_path = tmp_root / "dossier.pdf"
        profile_dir = tmp_root / "chrome-profile"
        profile_dir.mkdir(parents=True, exist_ok=True)

        html_path.write_text(html, encoding="utf-8")

        cmd = [
            resolved_chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--disable-sync",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile_dir}",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Headless Chrome PDF export timed out after {timeout_seconds}s."
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f"Failed to execute Chrome binary {resolved_chrome!r}: {exc}"
            ) from exc

        if proc.returncode != 0:
            stderr_excerpt = (proc.stderr or "").strip()[:600]
            raise RuntimeError(
                f"Headless Chrome PDF export failed with exit code {proc.returncode}: "
                f"{stderr_excerpt or 'no stderr output'}"
            )

        if not pdf_path.is_file():
            raise RuntimeError(
                "Headless Chrome exited cleanly but did not produce an output PDF file."
            )

        pdf_bytes = pdf_path.read_bytes()
        if not pdf_bytes.startswith(b"%PDF-") or len(pdf_bytes) < 100:
            raise RuntimeError(
                f"Headless Chrome produced an invalid PDF payload ({len(pdf_bytes)} bytes)."
            )

        return pdf_bytes
