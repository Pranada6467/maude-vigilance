"""The hosted sites: the private one needs its password, and the database copy is exact."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

modal_full = pytest.importorskip("modal_full", reason="needs the modal package")
modal_app = modal_full.modal_app


def _auth(text: str) -> dict[str, str]:
    return {"Authorization": "Basic " + base64.b64encode(text.encode()).decode()}


@pytest.mark.parametrize(
    "headers",
    [
        {},
        _auth("any:wrong"),
        _auth("any:"),
        _auth("right"),
        {"Authorization": "Basic %%%"},
        {"Authorization": "Bearer right"},
    ],
)
@pytest.mark.parametrize("path", ["/", "/docs", "/openapi.json", "/missing"])
def test_nothing_is_served_without_the_password(path: str, headers: dict[str, str]) -> None:
    client = TestClient(modal_full.require_password(FastAPI(), "right"))
    reply = client.get(path, headers=headers)
    assert (reply.status_code, reply.text) == (401, "This test site is private.")
    assert client.get("/docs", headers=_auth("any:right")).status_code == 200


def test_an_empty_password_is_refused() -> None:
    with pytest.raises(ValueError):
        modal_full.require_password(FastAPI(), "")


@pytest.mark.parametrize("size", [0, 9, 10, 11, 35])
def test_the_copy_is_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int) -> None:
    monkeypatch.setattr(modal_app, "_CHUNK", 10)
    source = tmp_path / "a"
    source.write_bytes(bytes(range(size)))
    modal_app.copy_file(str(source), str(tmp_path / "b"))
    assert (tmp_path / "b").read_bytes() == source.read_bytes()
