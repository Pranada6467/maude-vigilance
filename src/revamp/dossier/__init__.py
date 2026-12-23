"""Dossier assembly, Markdown/HTML rendering, and headless Chrome PDF export."""

from revamp.dossier.pdf import render_pdf_from_html
from revamp.dossier.renderer import (
    DEFAULT_DATA_CAVEATS,
    build_dossier_payload,
    render_html,
    render_markdown,
)

__all__ = [
    "DEFAULT_DATA_CAVEATS",
    "build_dossier_payload",
    "render_html",
    "render_markdown",
    "render_pdf_from_html",
]
