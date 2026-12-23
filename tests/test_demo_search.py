"""Exercise the same scenarios and search modes as the web demo."""

import json
import shutil
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from revamp.api.app import create_app
from revamp.config import Settings
from revamp.db.sqlite_store import SQLiteRepository
from revamp.ingest.h9_parser import extract_codes_with_offsets
from revamp.llm.query_parser import parse_query_deterministic
from revamp.models import MaudeEventRecord, MaudeIngestBundle
from revamp.retrieval.embeddings import DeterministicHashEmbedder
from revamp.retrieval.hybrid import HybridRetriever, extract_strong_device_codes

ROOT = Path(__file__).resolve().parents[1]
DEMOS = json.loads((ROOT / "web/src/demos.json").read_text())
DATABASE = ROOT / "data/revamp.db"


@pytest.mark.parametrize("code", ["21-2120-0102-51", "41626"])
def test_numeric_codes(code):
    text = f"Pump error code {code}."
    assert code in parse_query_deterministic(code).exact_codes
    assert code in parse_query_deterministic(text).exact_codes
    assert code in extract_strong_device_codes(text)
    assert any(text[s.start : s.end] == code for s in extract_codes_with_offsets(text))


def test_numeric_noise():
    text = "ZIP code 90210 or 12345-6789 on 2024-01-18 in 2024"
    assert not parse_query_deterministic(text).exact_codes
    assert not extract_strong_device_codes(text)
    assert not extract_codes_with_offsets(text)


@pytest.fixture(params=["fixture", "snapshot"])
def client(request, tmp_path):
    path = tmp_path / "demo.db"
    if request.param == "snapshot":
        if not DATABASE.is_file():
            pytest.skip("Local MAUDE snapshot unavailable")
        # Compare records telemetry, so isolate the original snapshot.
        shutil.copyfile(DATABASE, path)
    repo = SQLiteRepository(path)
    if request.param == "fixture":
        repo.init_schema()
        rows = [
            ("K111386", "FRN", "4000", "Primary audible alarm failed"),
            ("K083526", "CBK", "1054260", "Foam in ventilator"),
            ("K181407", "OWB", "10094137", "Collision with CT gantry"),
            ("K111275", "FRN", "2120", "Pump error 41626"),
        ]
        for key, product, model, description in rows:
            event = MaudeEventRecord(
                mdr_report_key=key,
                pma_pmn_number=key,
                product_code=product,
                date_received=date(2020, 1, 1),
                model_number=model,
                catalog_number="21-2120-0102-51" if key == "K111275" else "",
                earliest_description=description,
                earliest_text_key=1,
            )
            repo.upsert_maude_batch([MaudeIngestBundle(event=event, raw_json={})])
    settings = Settings(database_url=f"sqlite:///{path}", data_dir=tmp_path, llm_provider="none")
    retriever = HybridRetriever(repo=repo, embedder=DeterministicHashEmbedder(dim=384))
    try:
        with TestClient(create_app(repo=repo, settings=settings, retriever=retriever)) as api:
            yield api
    finally:
        repo.close()


def test_demo_searches(client):
    for demo in DEMOS:
        cutoff = demo["asOfDate"]
        assert cutoff == demo["jumpContext"]["cutoffDate"] < demo["jumpContext"]["initiationDate"]
        response = client.post(
            "/api/search/compare",
            json={
                **demo["scope"],
                "product_code": None,
                "brand_or_oem": None,
                "as_of_date": cutoff,
                "query_text": demo["query"],
                "invite_code": "",
                "modes": ["hybrid", "dense", "bm25", "exact_code"],
                "limit": 5,
            },
        )
        assert response.status_code == 200, response.text
        results = response.json()["results"]
        for preset, channel in ((demo["model"], "exact_code"), (demo["symptom"], "bm25")):
            quick = client.post(
                "/api/search/compare",
                json={
                    **demo["scope"],
                    "as_of_date": cutoff,
                    "query_text": preset,
                    "modes": [channel, "hybrid"],
                    "limit": 5,
                },
            )
            assert quick.status_code == 200
            assert all(r["hits"] for r in quick.json()["results"].values())
        print(demo["query"], {m: len(r["hits"]) for m, r in results.items()})
        for mode in ("bm25", "exact_code", "hybrid"):
            hits = results[mode]["hits"]
            assert hits and all(h["date_received"] <= cutoff for h in hits)
            assert all(h["pma_pmn_number"] == demo["scope"]["k_number"] for h in hits)
            if mode != "exact_code":
                assert any(demo["symptom"] in h["earliest_description"].lower() for h in hits)


def test_numeric_retrieval(client):
    for code in ("21-2120-0102-51", "41626"):
        response = client.post(
            "/api/search/compare",
            json={
                "k_number": "K111275",
                "query_text": code,
                "modes": ["exact_code", "hybrid"],
            },
        )
        assert response.status_code == 200
        for mode in ("exact_code", "hybrid"):
            hits = response.json()["results"][mode]["hits"]
            assert any(
                "exact_code" in h["channel_scores"]
                and code in (h["catalog_number"] + h["earliest_description"])
                for h in hits
            )
