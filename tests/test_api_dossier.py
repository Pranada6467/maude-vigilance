"""Tests for Revamp FastAPI routes, dossier rendering, Chrome PDF export, and telemetry."""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from revamp.api.app import create_app
from revamp.config import Settings, detect_chrome_binary
from revamp.db.shared import RecallScope
from revamp.db.sqlite_store import SQLiteRepository
from revamp.dossier.pdf import render_pdf_from_html
from revamp.dossier.renderer import build_dossier_payload, render_html, render_markdown
from revamp.models import (
    DeviceEntityRecord,
    EvalReport,
    Fda510kRecord,
    GateResult,
    MaudeEventRecord,
    MaudeIngestBundle,
    MaudeTextRecord,
    OemAliasRecord,
    QuarantinedMaudeMetadata,
    RecallEventRecord,
    WatermarkRecord,
)
from revamp.retrieval.embeddings import DeterministicHashEmbedder
from revamp.retrieval.hybrid import HybridRetriever


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _seed_vigilance_repo(db_path: Path) -> SQLiteRepository:
    """Populate a realistic SQLite repo with 510(k), recalls, watermarks, events, embeddings."""
    repo = SQLiteRepository(db_path)
    repo.init_schema()

    repo.upsert_510k_records(
        [
            Fda510kRecord(
                k_number="K162877",
                applicant="CareFusion 303, Inc.",
                canonical_oem="CareFusion",
                device_name="Alaris Pump Module Model 8100",
                product_code="FRN",
                decision_date=date(2016, 11, 15),
                decision_code="SESE",
            ),
            Fda510kRecord(
                k_number="K191022",
                applicant="Philips Medical Systems",
                canonical_oem="Philips",
                device_name="Azurion 7 M20 Fluoroscopic System",
                product_code="OWB",
                decision_date=date(2019, 6, 20),
                decision_code="SESE",
            ),
        ]
    )

    repo.upsert_oem_aliases(
        [
            OemAliasRecord(
                alias_norm="carefusion 303 inc",
                raw_name="CareFusion 303, Inc.",
                canonical_oem="CareFusion",
                source="fda_510k",
                confidence=1.0,
            ),
            OemAliasRecord(
                alias_norm="bd alaris",
                raw_name="BD Alaris",
                canonical_oem="CareFusion",
                source="curated_rule",
                confidence=0.99,
            ),
        ]
    )

    repo.upsert_device_entities(
        [
            DeviceEntityRecord(
                entity_id="K162877",
                k_number="K162877",
                product_code="FRN",
                canonical_oem="CareFusion",
                device_name="Alaris Pump Module Model 8100",
                brand_names=["Alaris Pump Module", "BD Alaris LVP"],
                model_numbers=["8100", "8015"],
                catalog_numbers=["8100-001", "8015-PCU"],
                oem_aliases=["CareFusion 303, Inc.", "BD Alaris"],
                provenance=[
                    {
                        "source": "fda_510k_clearances",
                        "ref": "K162877",
                        "detail": "CareFusion 303, Inc. (FRN)",
                    }
                ],
                mdr_count=4,
            ),
            DeviceEntityRecord(
                entity_id="K191022",
                k_number="K191022",
                product_code="OWB",
                canonical_oem="Philips",
                device_name="Azurion 7 M20 Fluoroscopic System",
                brand_names=["Azurion 7"],
                model_numbers=["M20"],
                catalog_numbers=["722078"],
                oem_aliases=["Philips Medical Systems"],
                provenance=[
                    {
                        "source": "fda_510k_clearances",
                        "ref": "K191022",
                        "detail": "Philips Medical Systems (OWB)",
                    }
                ],
                mdr_count=1,
            ),
        ]
    )

    repo.upsert_recall_events(
        [
            RecallEventRecord(
                res_event_number="91234",
                recall_number="Z-0122-2024",
                classification="Class I",
                product_code="FRN",
                k_numbers=["K162877"],
                firm_fei_number="2020362",
                recalling_firm="CareFusion 303, Inc.",
                canonical_oem="CareFusion",
                reason_for_recall=(
                    "Intermittent IFT communication cable disconnects causing unexpected PCU "
                    "reboot and error code 240.4150 interruption of infusion."
                ),
                root_cause_description="Component design / IFT connector fatigue",
                event_date_initiated=date(2024, 3, 10),
                recall_initiation_date=date(2024, 3, 15),
                report_date=date(2024, 4, 2),
                status="Ongoing",
                product_description="Alaris Pump Module Model 8100",
            )
        ]
    )

    repo.upsert_watermarks(
        [
            WatermarkRecord(
                date_received=date(2023, 6, 1),
                min_mdr_text_key=1000,
                median_min_key=1500,
                max_mdr_text_key=1900,
                sample_count=50,
            ),
            WatermarkRecord(
                date_received=date(2024, 1, 1),
                min_mdr_text_key=2000,
                median_min_key=2500,
                max_mdr_text_key=2900,
                sample_count=50,
            ),
            WatermarkRecord(
                date_received=date(2024, 6, 1),
                min_mdr_text_key=3000,
                median_min_key=3500,
                max_mdr_text_key=3900,
                sample_count=50,
            ),
        ]
    )

    raw_events = [
        (
            "MDR-1001",
            "2020362-2023-00101",
            date(2023, 5, 10),
            "Malfunction",
            "FRN",
            "K162877",
            "CareFusion",
            "8100",
            "8100-001",
            1200,
            "During ICU infusion, Alaris 8100 displayed error code 240.4150 after IFT cable "
            "disconnect and initiated an unexpected PCU reboot interrupting norepinephrine.",
            ["240.4150", "IFT", "8100", "PCU"],
            ["Communication or Transmission Problem", "Unexpected Shutdown"],
        ),
        (
            "MDR-1002",
            "2020362-2023-00202",
            date(2023, 9, 18),
            "Injury",
            "FRN",
            "K162877",
            "CareFusion",
            "8100",
            "8100-001",
            1800,
            "Clinician reported alarm 240.4150 with IFT harness disconnect causing infusion "
            "channel reboot and transient hypotension.",
            ["240.4150", "IFT"],
            ["Communication or Transmission Problem", "Power Problem"],
        ),
        (
            "MDR-1003",
            "2020362-2023-00303",
            date(2023, 11, 4),
            "Malfunction",
            "FRN",
            "K162877",
            "CareFusion",
            "8100",
            "8100-001",
            2100,
            "Pump keypad exhibited stuck key on numeric pad during rate programming; bezel "
            "membrane delamination suspected.",
            ["8100"],
            ["Mechanical Jam", "Key or Button Problem"],
        ),
        (
            "MDR-1004",
            "2020362-2024-00404",
            date(2024, 5, 22),
            "Malfunction",
            "FRN",
            "K162877",
            "CareFusion",
            "8100",
            "8100-001",
            3200,
            "Post-cutoff event: error code 240.4150 observed after IFT cable swap on unit 8100.",
            ["240.4150", "IFT", "8100"],
            ["Communication or Transmission Problem"],
        ),
        (
            "MDR-2001",
            "3003768277-2023-00010",
            date(2023, 8, 12),
            "Malfunction",
            "OWB",
            "K191022",
            "Philips",
            "M20",
            "722078",
            1700,
            "Fluoroscopy table failed to lock during angiography procedure with DIMM fault.",
            ["DIMM", "M20"],
            ["Positioning Failure"],
        ),
    ]

    bundles: list[MaudeIngestBundle] = []
    embedder = DeterministicHashEmbedder(dim=384)
    emb_rows: dict[str, list[float]] = {}

    for (
        key,
        rep_num,
        dt,
        ev_type,
        pc,
        k_num,
        oem,
        model,
        cat,
        text_key,
        desc,
        codes,
        problems,
    ) in raw_events:
        desc_sha = _sha256(desc)
        emb_rows[desc_sha] = embedder.embed_query(desc)
        ev = MaudeEventRecord(
            mdr_report_key=key,
            report_number=rep_num,
            date_received=dt,
            event_type=ev_type,
            product_code=pc,
            pma_pmn_number=k_num,
            raw_manufacturer=f"{oem} Medical",
            canonical_oem=oem,
            brand_name="Alaris Pump Module" if pc == "FRN" else "Azurion 7",
            model_number=model,
            catalog_number=cat,
            earliest_text_key=text_key,
            earliest_description=desc,
            earliest_description_sha256=desc_sha,
            extracted_codes=codes,
            product_problems=problems,
            leakage_flagged=False,
            content_sha256=_sha256(f"{key}:{desc}"),
            quarantined=QuarantinedMaudeMetadata(
                removal_correction_number="Z-0122-2024" if pc == "FRN" else None,
                remedial_action=["Recall"],
                date_changed=date(2024, 4, 15),
            ),
        )
        bundles.append(
            MaudeIngestBundle(
                event=ev,
                raw_json={"mdr_report_key": key, "report_number": rep_num},
                texts=[
                    MaudeTextRecord(
                        mdr_report_key=key,
                        mdr_text_key=text_key,
                        text_type_code="Description of Event or Problem",
                        text_content=desc,
                        text_sha256=desc_sha,
                    )
                ],
            )
        )

    repo.upsert_maude_batch(bundles)
    repo.upsert_embeddings(emb_rows, model_name=embedder.model_name)
    return repo


@pytest.fixture()
def seeded_env(tmp_path: Path):
    db_path = tmp_path / "revamp_test.db"
    repo = _seed_vigilance_repo(db_path)
    settings = Settings(
        database_url=f"sqlite:///{db_path}",
        data_dir=tmp_path,
        chrome_bin=detect_chrome_binary(),
    )
    embedder = DeterministicHashEmbedder(dim=384)
    retriever = HybridRetriever(repo=repo, embedder=embedder)
    web_dist_dir = tmp_path / "dist"
    web_dist_dir.mkdir()
    (web_dist_dir / "index.html").write_text("<title>Revamp test SPA</title>", encoding="utf-8")
    app = create_app(
        repo=repo, settings=settings, retriever=retriever, web_dist_dir=web_dist_dir
    )
    client = TestClient(app)
    try:
        yield client, repo, settings, retriever
    finally:
        repo.close()


def test_health_and_top_entities_endpoints(seeded_env) -> None:
    client, _repo, _settings, _retriever = seeded_env

    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["backend"] == "sqlite"
    assert body["product_codes"] == ["FRN", "CBK", "OWB"]
    assert body["top_entity_count"] == 2
    assert body["latest_eval_summary"] is None

    top_all = client.get("/api/entities/top", params={"limit": 10})
    assert top_all.status_code == 200
    top_data = top_all.json()
    assert top_data["count"] == 2
    assert top_data["items"][0]["k_number"] == "K162877"

    top_owb = client.get("/api/entities/top", params={"product_code": "OWB"})
    assert top_owb.status_code == 200
    assert top_owb.json()["count"] == 1
    assert top_owb.json()["items"][0]["k_number"] == "K191022"


def test_resolve_entity_as_of_filtering_and_404(seeded_env) -> None:
    client, _repo, _settings, _retriever = seeded_env

    # Full date includes all 4 CareFusion events + linked recall (2024-03-15)
    resp_full = client.get(
        "/api/entities/resolve",
        params={"k_number": "K162877", "as_of_date": "2024-07-01"},
    )
    assert resp_full.status_code == 200
    data_full = resp_full.json()
    assert data_full["entity"]["canonical_oem"] == "CareFusion"
    assert data_full["entity"]["total_mdrs_as_of"] == 4
    assert len(data_full["linked_recalls"]) == 1
    assert data_full["linked_recalls"][0]["recall_number"] == "Z-0122-2024"
    assert len(data_full["clusters"]) >= 1
    assert any(q["verified"] for cl in data_full["clusters"] for q in cl["quotes"])

    # Earlier cutoff (2024-01-01) excludes post-cutoff MDR-1004 and future recall Z-0122-2024
    resp_asof = client.get(
        "/api/entities/resolve",
        params={"k_number": "K162877", "as_of_date": "2024-01-01"},
    )
    assert resp_asof.status_code == 200
    data_asof = resp_asof.json()
    assert data_asof["entity"]["total_mdrs_as_of"] == 3
    assert data_asof["linked_recalls"] == []
    assert data_asof["as_of_watermark_key"] == 2500

    # Unknown entity returns 404
    missing = client.get("/api/entities/resolve", params={"k_number": "K999999"})
    assert missing.status_code == 404


def test_scoped_search_modes_raw_query_and_as_of_cutoff(seeded_env) -> None:
    client, _repo, _settings, _retriever = seeded_env

    # Hybrid search with as_of_date excludes 2024-05-22 event (MDR-1004)
    for mode in ("hybrid", "bm25", "exact_code", "dense"):
        resp = client.post(
            "/api/search",
            json={
                "k_number": "K162877",
                "as_of_date": "2024-01-01",
                "query_text": "240.4150 IFT cable disconnect reboot",
                "mode": mode,
                "limit": 10,
                "invite_code": "pilot-qa-01",
            },
        )
        assert resp.status_code == 200, f"Mode {mode} failed: {resp.text}"
        body = resp.json()
        hit_keys = [h["mdr_report_key"] for h in body["hits"]]
        assert "MDR-1004" not in hit_keys
        assert any(k in hit_keys for k in ("MDR-1001", "MDR-1002"))

    # Raw natural-language query parsing
    raw_resp = client.post(
        "/api/search",
        json={
            "raw_query": "K162877 240.4150 IFT disconnect before 2024-01-01",
            "mode": "hybrid",
            "limit": 10,
        },
    )
    assert raw_resp.status_code == 200
    raw_body = raw_resp.json()
    assert raw_body["filters"]["k_number"] == "K162877"
    assert raw_body["filters"]["as_of_date"] == "2024-01-01"
    assert "MDR-1004" not in [h["mdr_report_key"] for h in raw_body["hits"]]


def test_dossier_renderer_markdown_html_and_api_formats(seeded_env) -> None:
    client, repo, settings, retriever = seeded_env

    payload = build_dossier_payload(
        repo=repo,
        k_number="K162877",
        as_of_date=date(2024, 7, 1),
        search_query="240.4150 IFT disconnect",
        retriever=retriever,
    )
    params = {"k_number": "K162877", "query_text": "alarm", "mode": "exact_code"}
    shown = client.get("/api/dossier", params=params).json()
    assert (shown["search_mode"], shown["sample_hits"]) == ("exact_code", [])
    for style in ("markdown", "html"):
        export = client.get("/api/dossier", params={**params, "format": style})
        assert "(exact codes)" in export.text
    empty = payload.model_copy(update={"clusters": []})
    assert "**Exact-Quote Check:** No quotes shown" in render_markdown(empty)
    assert "match the cited report" not in render_html(empty)
    md = render_markdown(payload)
    assert "# MAUDE Vigilance Device Dossier" in md
    assert "K162877" in md
    assert "Z-0122-2024" in md
    assert "240.4150" in md
    assert "EXACT QUOTE" in md
    assert "NOT AN EXACT QUOTE" not in md
    assert "Passive Surveillance Denominator Caveat" in md

    html = render_html(payload)
    assert "@page" in html
    assert "counter(page)" in html
    assert "counter(pages)" in html
    assert "MAUDE-VIGILANCE-K162877-" in html
    assert "FRN / CBK / OWB" in html
    assert "quotes match the cited report character for character" in html
    assert "Entity Provenance Summary" in html
    assert "mdr_text_key &lt;= #3,900" in html
    assert "CareFusion" in html
    assert "Z-0122-2024" in html
    assert "<svg" in html

    assert "Document ID:" in md
    assert "MAUDE-VIGILANCE-K162877-" in md
    assert "FRN / CBK / OWB" in md
    assert "mdr_text_key <= #3,900" in md

    # JSON endpoint
    resp_json = client.get(
        "/api/dossier",
        params={"k_number": "K162877", "as_of_date": "2024-07-01", "format": "json"},
    )
    assert resp_json.status_code == 200
    assert resp_json.json()["entity"]["canonical_oem"] == "CareFusion"

    # Markdown endpoint
    resp_md = client.get(
        "/api/dossier",
        params={
            "k_number": "K162877",
            "as_of_date": "2024-07-01",
            "format": "markdown",
            "invite_code": "pilot-qa-01",
        },
    )
    assert resp_md.status_code == 200
    assert "text/markdown" in resp_md.headers["content-type"]
    assert "attachment" in resp_md.headers["content-disposition"]
    assert "Z-0122-2024" in resp_md.text

    # HTML endpoint
    resp_html = client.get(
        "/api/dossier",
        params={"k_number": "K162877", "as_of_date": "2024-07-01", "format": "html"},
    )
    assert resp_html.status_code == 200
    assert "text/html" in resp_html.headers["content-type"]
    assert "CareFusion" in resp_html.text


def test_real_headless_chrome_pdf_export(seeded_env) -> None:
    client, repo, settings, retriever = seeded_env
    if not settings.chrome_bin:
        pytest.skip("Local Chrome binary not installed on host.")

    # 1. Direct PDF utility test
    payload = build_dossier_payload(
        repo=repo,
        k_number="K162877",
        as_of_date=date(2024, 7, 1),
        search_query="240.4150",
        retriever=retriever,
    )
    html = render_html(payload)
    pdf_bytes = render_pdf_from_html(html, chrome_bin=settings.chrome_bin)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5_000

    # 2. FastAPI GET /api/dossier?format=pdf test
    resp_pdf = client.get(
        "/api/dossier",
        params={
            "k_number": "K162877",
            "as_of_date": "2024-07-01",
            "query_text": "240.4150",
            "format": "pdf",
            "invite_code": "pilot-qa-01",
        },
    )
    assert resp_pdf.status_code == 200
    assert resp_pdf.headers["content-type"] == "application/pdf"
    assert "attachment" in resp_pdf.headers["content-disposition"]
    assert resp_pdf.content.startswith(b"%PDF-")
    assert len(resp_pdf.content) > 5_000


@pytest.mark.parametrize("same_data", [True, False])
def test_published_run_is_served_only_for_the_data_it_scored(
    seeded_env, monkeypatch: pytest.MonkeyPatch, same_data: bool
) -> None:
    client, repo, _settings, _retriever = seeded_env
    published = EvalReport(
        run_id="eval-published",
        created_at=datetime.now(UTC),
        backend="sqlite",
        git_sha="deadbeef",
        db_sha256=repo.data_sha256() if same_data else "0" * 64,
        passed_all_gates=False,
        gates=[],
    )
    other = published.model_copy(update={"run_id": "eval-other", "db_sha256": "1" * 64})
    monkeypatch.setattr("revamp.api.routes.load_published_reports", lambda: [other, published])
    latest = client.get("/api/eval/latest").json()
    assert latest.get("run_id") == ("eval-published" if same_data else None)


def test_eval_latest_and_usage_telemetry_endpoints(seeded_env) -> None:
    client, repo, _settings, _retriever = seeded_env

    # Before any eval run
    no_eval = client.get("/api/eval/latest")
    assert no_eval.status_code == 200
    assert no_eval.json() == {"status": "no_eval_runs"}

    # Persist an eval report and verify /api/eval/latest & /api/health
    report = EvalReport(
        run_id="eval-test-001",
        created_at=datetime.now(UTC),
        backend="sqlite",
        git_sha="deadbeef",
        db_sha256=repo.data_sha256(),
        passed_all_gates=True,
        gates=[
            GateResult(
                gate_id="G0",
                name="Zero Leakage",
                passed=True,
                metric_name="leaked_count",
                measured_value=0.0,
                threshold="== 0",
            )
        ],
    )
    repo.save_eval_run(report)

    latest = client.get("/api/eval/latest")
    assert latest.status_code == 200
    assert latest.json()["run_id"] == "eval-test-001"
    assert latest.json()["passed_all_gates"] is True

    health = client.get("/api/health").json()
    assert health["latest_eval_summary"]["passed_all_gates"] is True

    # Usage telemetry & relevance votes
    up_resp = client.post(
        "/api/usage",
        json={
            "invite_code": "pilot-qa-01",
            "event_type": "feedback",
            "query_text": "240.4150",
            "feedback_mdr_key": "MDR-1001",
            "feedback_vote": "up",
        },
    )
    assert up_resp.status_code == 200
    assert up_resp.json()["status"] == "recorded"

    down_resp = client.post(
        "/api/usage",
        json={
            "invite_code": "pilot-qa-01",
            "event_type": "feedback",
            "query_text": "240.4150",
            "feedback_mdr_key": "MDR-1003",
            "feedback_vote": "down",
        },
    )
    assert down_resp.status_code == 200

    click_resp = client.post(
        "/api/usage",
        json={
            "invite_code": "pilot-qa-01",
            "event_type": "click",
            "query_text": "240.4150",
            "clicked_id": "MDR-1001",
        },
    )
    assert click_resp.status_code == 200

    summary = client.get("/api/usage/summary")
    assert summary.status_code == 200
    s_data = summary.json()
    assert s_data["total_events"] >= 3
    assert s_data["unique_sessions"] >= 1
    assert s_data["by_event_type"]["feedback"] == 2
    assert s_data["by_event_type"]["click"] == 1
    assert s_data["feedback_votes"] == {"up": 1, "down": 1}

    # Additional distinct invite code increments unique_sessions
    client.post(
        "/api/usage",
        json={
            "invite_code": "pilot-qa-02",
            "event_type": "search",
            "query_text": "IFT cable",
        },
    )
    summary_after = client.get("/api/usage/summary").json()
    assert summary_after["unique_sessions"] >= 2


def test_search_compare_endpoint_and_temporal_cutoff(seeded_env) -> None:
    client, _repo, _settings, _retriever = seeded_env

    resp = client.post(
        "/api/search/compare",
        json={
            "k_number": "K162877",
            "as_of_date": "2024-01-01",
            "query_text": "240.4150 IFT cable disconnect",
            "modes": ["hybrid", "dense", "bm25"],
            "limit": 5,
            "invite_code": "founder-demo-01",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["modes"] == ["hybrid", "dense", "bm25"]
    assert body["as_of_watermark_key"] == 2500
    assert body["extracted_query_codes"] == ["240.4150"]
    assert body["total_latency_ms"] >= 0.0

    for mode_name in ("hybrid", "dense", "bm25"):
        mode_res = body["results"][mode_name]
        hit_keys = [h["mdr_report_key"] for h in mode_res["hits"]]
        assert "MDR-1004" not in hit_keys, f"Post-cutoff leak in {mode_name}"
        assert any(k in hit_keys for k in ("MDR-1001", "MDR-1002"))

    assert body["overlap_summary"]["unique_narratives"] >= 1
    assert body["overlap_summary"]["in_all_modes"] >= 1
    assert body["overlap_summary"]["exact_code_match_counts"]["hybrid"] >= 1
    assert body["overlap_summary"]["exact_code_match_counts"]["bm25"] >= 1

    # Verify rank_shifts maps every surfaced MDR key across all requested modes
    for key, mode_ranks in body["rank_shifts"].items():
        assert key != "MDR-1004"
        assert set(mode_ranks.keys()) == {"hybrid", "dense", "bm25"}

    # Verify telemetry recorded for compare search
    usage = client.get("/api/usage/summary").json()
    assert usage["by_event_type"].get("search", 0) >= 1
    assert usage["unique_sessions"] >= 1


def test_spa_mount_does_not_shadow_api_and_dossier_404(seeded_env) -> None:
    client, _repo, _settings, _retriever = seeded_env

    # Fixture SPA is served at root
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "text/html" in root_resp.headers["content-type"]
    assert "Revamp test SPA" in root_resp.text

    # Unknown API routes must return 404 (never shadowed by SPA index.html)
    unknown_api = client.get("/api/does-not-exist")
    assert unknown_api.status_code == 404

    # Unknown entity dossier returns 404
    missing_dossier = client.get("/api/dossier", params={"k_number": "K999999", "format": "json"})
    assert missing_dossier.status_code == 404

    # Export with invite_code records dossier_view / pdf_export telemetry
    client.get(
        "/api/dossier",
        params={"k_number": "K162877", "format": "markdown", "invite_code": "pilot-spa-01"},
    )
    usage = client.get("/api/usage/summary").json()
    assert usage["by_event_type"].get("dossier_view", 0) >= 1



def test_category_and_brand_timelines_include_unassigned_mdrs(seeded_env) -> None:
    client, repo, *_ = seeded_env
    repo._conn.execute(
        "UPDATE maude_events SET pma_pmn_number = '' WHERE mdr_report_key='MDR-1001'"
    )
    repo._conn.execute(
        "UPDATE fda_510k_clearances SET device_name='Alaris' WHERE k_number='K191022'"
    )
    for query, expected in [("FRN", ""), ("Alaris", "CareFusion")]:
        data = client.get("/api/entities/resolve", params={"query": query}).json()
        assert data["entity"]["canonical_oem"] == expected
        assert sum(b["count"] for b in data["timeline"]) == data["entity"]["total_mdrs_as_of"] == 4


def test_recall_publication_and_explicit_k_precedence(seeded_env) -> None:
    _, repo, *_ = seeded_env
    other = RecallScope(k_numbers=["K999999"], devices=[("Alaris", "CareFusion")])
    own = RecallScope(k_numbers=["K162877"])
    assert not repo.get_linked_recalls(other, "FRN")
    assert not repo.get_linked_recalls(own, as_of_date=date(2024, 4, 1))
    assert len(repo.get_linked_recalls(own, as_of_date=date(2024, 4, 2))) == 1
    repo._conn.execute("UPDATE recall_events SET k_numbers_json='[]', report_date=NULL")
    repo._conn.execute("UPDATE recall_events SET product_description='Infusion pump'")
    assert not repo.get_linked_recalls(other, "FRN", date(2024, 3, 15))
    repo._conn.execute("UPDATE recall_events SET product_description='Alaris pump, model 8100'")
    assert len(repo.get_linked_recalls(other, "FRN", date(2024, 3, 15))) == 1
