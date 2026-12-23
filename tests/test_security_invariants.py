"""Adversarial security, injection, XSS, and Gate G0 temporal/quarantine invariant tests.

Exercises real behavioral boundaries across `SQLiteRepository`, `HybridRetriever`,
FastAPI `TestClient` routes, and `dossier/renderer.py` without mocks.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from revamp.api.app import create_app
from revamp.config import Settings
from revamp.db.sqlite_store import SQLiteRepository
from revamp.dossier.renderer import build_dossier_payload, render_html, render_markdown
from revamp.models import (
    DeviceEntityRecord,
    DossierPayload,
    EvidenceQuote,
    FailureCluster,
    Fda510kRecord,
    LinkedRecallSummary,
    MaudeEventRecord,
    MaudeIngestBundle,
    MaudeTextRecord,
    OemAliasRecord,
    QuarantinedMaudeMetadata,
    RecallEventRecord,
    ResolvedEntityProfile,
    SearchFilters,
    SearchHit,
    TimelineBucket,
    WatermarkRecord,
)
from revamp.retrieval.embeddings import DeterministicHashEmbedder
from revamp.retrieval.hybrid import HybridRetriever

SQLI_AND_FTS5_PAYLOADS: tuple[str, ...] = (
    "'; DROP TABLE maude_events; --",
    '" OR 1=1; DELETE FROM maude_events; --',
    "(unbalanced OR AND",
    'NEAR/5 """ * ',
    "NOT () AND OR NEAR/0 ^column:value",
    "240.4150\x00'; DROP TABLE maude_events; --",
    "\x00\x00\x00",
    "240.4150 " * 2500,  # ~22.5 KB repetitive code string
    "A" * 20_480,  # 20 KB single token
    '(unbalanced OR AND NEAR/5 """ * ' * 650,  # ~21 KB hostile FTS5 operators
)

SQL_ERROR_MARKERS: tuple[str, ...] = (
    "sqlite3",
    "operationalerror",
    "integrityerror",
    "fts5",
    "syntax error",
    "no such table",
    "no such column",
    "unterminated",
    "traceback",
)

XSS_PAYLOADS: tuple[str, ...] = (
    "<script>alert(1)</script>",
    '"><img src=x onerror=alert(1)>',
    "</title><svg/onload=alert(1)>",
)

QUARANTINED_Z_SENTINEL = "Z-7777-2024"
QUARANTINED_RES_SENTINEL = "FDA RES 99887"
QUARANTINED_REMEDIAL_SENTINEL = "QUARANTINED_REMEDIAL_TOKEN_991"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_bundle(
    *,
    key: str,
    report_number: str,
    dt: date,
    text_key: int | None,
    desc: str,
    codes: list[str],
    brand_name: str = "Alaris Pump Module",
    canonical_oem: str = "CareFusion",
    k_number: str = "K162877",
    product_code: str = "FRN",
    leakage_flagged: bool = False,
    quarantined: QuarantinedMaudeMetadata | None = None,
) -> MaudeIngestBundle:
    desc_sha = _sha256(desc)
    ev = MaudeEventRecord(
        mdr_report_key=key,
        report_number=report_number,
        date_received=dt,
        event_type="Malfunction",
        product_code=product_code,
        pma_pmn_number=k_number,
        raw_manufacturer=f"{canonical_oem} 303, Inc.",
        canonical_oem=canonical_oem,
        brand_name=brand_name,
        model_number="8100",
        catalog_number="8100-001",
        earliest_text_key=text_key,
        earliest_description=desc,
        earliest_description_sha256=desc_sha,
        extracted_codes=codes,
        product_problems=["Communication or Transmission Problem"],
        leakage_flagged=leakage_flagged,
        content_sha256=_sha256(f"{key}:{desc}"),
        quarantined=quarantined,
    )
    texts = (
        [
            MaudeTextRecord(
                mdr_report_key=key,
                mdr_text_key=text_key,
                text_type_code="Description of Event or Problem",
                text_content=desc,
                text_sha256=desc_sha,
            )
        ]
        if text_key is not None
        else []
    )
    return MaudeIngestBundle(
        event=ev,
        raw_json={"mdr_report_key": key, "report_number": report_number},
        texts=texts,
    )


def _seed_adversarial_repo(db_path: Path) -> tuple[SQLiteRepository, date, int]:
    """Seed a SQLite repo with exact Gate G0 boundary rows and quarantine sentinels."""
    repo = SQLiteRepository(db_path)
    repo.init_schema()

    cutoff = date(2024, 1, 1)
    watermark = 2500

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
            )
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
            )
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
                brand_names=["Alaris Pump Module"],
                model_numbers=["8100"],
                catalog_numbers=["8100-001"],
                oem_aliases=["CareFusion 303, Inc."],
                provenance=[
                    {
                        "source": "fda_510k_clearances",
                        "ref": "K162877",
                        "detail": "CareFusion 303, Inc. (FRN)",
                    }
                ],
                mdr_count=5,
            )
        ]
    )

    # Recall initiated AFTER cutoff so it must not appear when as_of_date == cutoff
    repo.upsert_recall_events(
        [
            RecallEventRecord(
                res_event_number="99887",
                recall_number="Z-9901-2024",
                classification="Class I",
                product_code="FRN",
                k_numbers=["K162877"],
                firm_fei_number="2020362",
                recalling_firm="CareFusion 303, Inc.",
                canonical_oem="CareFusion",
                reason_for_recall="Future recall initiated after cutoff for error 240.4150.",
                root_cause_description="Connector fatigue",
                event_date_initiated=date(2024, 3, 15),
                recall_initiation_date=date(2024, 3, 15),
                report_date=date(2024, 4, 1),
                status="Ongoing",
                product_description="Alaris Pump Module Model 8100",
            )
        ]
    )

    repo.upsert_watermarks(
        [
            WatermarkRecord(
                date_received=cutoff,
                min_mdr_text_key=2300,
                median_min_key=watermark,
                max_mdr_text_key=2700,
                sample_count=100,
            )
        ]
    )

    bundles = [
        # 1. Clean event strictly BEFORE cutoff and at exact watermark (MUST BE INCLUDED)
        _make_bundle(
            key="MDR-CLEAN-EXACT-WM",
            report_number="2020362-2023-00001",
            dt=date(2023, 12, 31),
            text_key=watermark,
            desc=(
                "Alaris 8100 exhibited error code 240.4150 with IFT cable disconnect "
                "prior to cutoff CLEANBOUNDARY001."
            ),
            codes=["240.4150", "IFT", "8100", "CLEANBOUNDARY001"],
            quarantined=QuarantinedMaudeMetadata(
                removal_correction_number=QUARANTINED_Z_SENTINEL,
                remedial_action=[QUARANTINED_REMEDIAL_SENTINEL, "Recall"],
                date_changed=date(2024, 4, 20),
            ),
        ),
        # 2. Event on EXACT cutoff date (date_received == as_of_date) even with text_key < watermark
        #    MUST BE EXCLUDED because rule is strictly date_received < cutoff
        _make_bundle(
            key="MDR-EXACT-CUTOFF-DATE",
            report_number="2020362-2024-00002",
            dt=cutoff,
            text_key=watermark - 10,
            desc=(
                "Alaris 8100 exhibited error code 240.4150 on exact cutoff date "
                "EXACTCUTOFFLEAK002."
            ),
            codes=["240.4150", "IFT", "8100", "EXACTCUTOFFLEAK002"],
        ),
        # 3. Event strictly before cutoff date BUT with mdr_text_key == watermark + 1
        #    MUST BE EXCLUDED because rule is strictly earliest_text_key <= watermark
        _make_bundle(
            key="MDR-WATERMARK-PLUS-ONE",
            report_number="2020362-2023-00003",
            dt=date(2023, 12, 15),
            text_key=watermark + 1,
            desc=(
                "Alaris 8100 exhibited error code 240.4150 with watermark breach "
                "WATERMARKPLUSONE003."
            ),
            codes=["240.4150", "IFT", "8100", "WATERMARKPLUSONE003"],
        ),
        # 4. Event strictly before cutoff date with NULL earliest_text_key
        #    MUST BE EXCLUDED when watermark is calibrated
        _make_bundle(
            key="MDR-NULL-TEXT-KEY",
            report_number="2020362-2023-00004",
            dt=date(2023, 12, 10),
            text_key=None,
            desc="Alaris 8100 exhibited error code 240.4150 NULLTEXTKEY004.",
            codes=["240.4150", "NULLTEXTKEY004"],
        ),
        # 5. Leakage-flagged event strictly before cutoff and below watermark
        #    MUST BE EXCLUDED everywhere
        _make_bundle(
            key="MDR-LEAKAGE-FLAGGED",
            report_number="2020362-2023-00005",
            dt=date(2023, 11, 1),
            text_key=1500,
            desc=(
                f"Alaris 8100 returned under {QUARANTINED_RES_SENTINEL} and "
                f"{QUARANTINED_Z_SENTINEL} LEAKFLAGGED005 with error 240.4150."
            ),
            codes=["240.4150", "LEAKFLAGGED005"],
            leakage_flagged=True,
            quarantined=QuarantinedMaudeMetadata(
                removal_correction_number=QUARANTINED_RES_SENTINEL,
                remedial_action=[QUARANTINED_REMEDIAL_SENTINEL],
                date_changed=date(2024, 5, 1),
            ),
        ),
    ]

    embedder = DeterministicHashEmbedder(dim=384)
    emb_rows = {
        b.event.earliest_description_sha256: embedder.embed_query(b.event.earliest_description)
        for b in bundles
    }
    repo.upsert_maude_batch(bundles)
    repo.upsert_embeddings(emb_rows, model_name=embedder.model_name)
    return repo, cutoff, watermark


@pytest.fixture()
def adversarial_env(tmp_path: Path):
    db_path = tmp_path / "security_invariants.db"
    repo, cutoff, watermark = _seed_adversarial_repo(db_path)
    settings = Settings(
        database_url=f"sqlite:///{db_path}",
        data_dir=tmp_path,
        llm_provider="none",
    )
    embedder = DeterministicHashEmbedder(dim=384)
    retriever = HybridRetriever(repo=repo, embedder=embedder)
    app = create_app(repo=repo, settings=settings, retriever=retriever)
    client = TestClient(app, raise_server_exceptions=False)
    try:
        yield client, repo, retriever, settings, cutoff, watermark
    finally:
        repo.close()


def _assert_no_sql_error_leak(text: str) -> None:
    low = text.lower()
    for marker in SQL_ERROR_MARKERS:
        assert marker not in low, f"Leaked SQL/internal error marker {marker!r} in: {text[:300]}"


def _count_maude_rows(repo: SQLiteRepository) -> int:
    with repo._lock:
        row = repo._conn.execute("SELECT COUNT(*) FROM maude_events").fetchone()
    assert row is not None
    return int(row[0])


# ---------------------------------------------------------------------------
# 1. Adversarial SQLi & FTS5 Syntax Injection Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("payload", SQLI_AND_FTS5_PAYLOADS)
def test_sqlite_repository_resists_sqli_and_fts5_injection(adversarial_env, payload: str) -> None:
    _client, repo, retriever, _settings, cutoff, _watermark = adversarial_env
    initial_rows = _count_maude_rows(repo)

    # Direct resolve_entity with hostile brand_or_oem and k_number
    repo.resolve_entity(brand_or_oem=payload, as_of_date=cutoff)
    repo.resolve_entity(k_number=payload, as_of_date=cutoff)

    # Direct search_bm25, search_exact_code, and HybridRetriever.search
    bm25_hits = repo.search_bm25(SearchFilters(query_text=payload, as_of_date=cutoff), limit=20)
    assert isinstance(bm25_hits, list)

    exact_hits = repo.search_exact_code(
        SearchFilters(brand_or_oem=payload, as_of_date=cutoff),
        code_tokens=[payload],
        limit=20,
    )
    assert isinstance(exact_hits, list)

    for mode in ("hybrid", "bm25", "exact_code", "dense"):
        resp = retriever.search(
            SearchFilters(query_text=payload, exclude_terms=[payload], as_of_date=cutoff),
            mode=mode,
        )
        assert isinstance(resp.hits, list)

    # Verify table integrity: DROP / DELETE never executed
    assert _count_maude_rows(repo) == initial_rows


@pytest.mark.parametrize("payload", SQLI_AND_FTS5_PAYLOADS)
def test_api_search_compare_and_usage_resist_sqli_and_fts5_injection(
    adversarial_env, payload: str
) -> None:
    client, repo, _retriever, _settings, cutoff, _watermark = adversarial_env
    initial_rows = _count_maude_rows(repo)

    # POST /api/search with hostile query_text, raw_query, brand_or_oem, exact_codes, exclude_terms
    search_resp = client.post(
        "/api/search",
        json={
            "query_text": payload,
            "raw_query": payload,
            "brand_or_oem": payload,
            "exact_codes": [payload],
            "exclude_terms": [payload],
            "as_of_date": cutoff.isoformat(),
            "mode": "hybrid",
            "limit": 10,
            "invite_code": payload[:128],
        },
    )
    assert search_resp.status_code in (200, 400, 422), (
        f"Unexpected status {search_resp.status_code}: {search_resp.text[:300]}"
    )
    _assert_no_sql_error_leak(search_resp.text)

    # POST /api/search/compare across all channels
    compare_resp = client.post(
        "/api/search/compare",
        json={
            "query_text": payload,
            "raw_query": payload,
            "modes": ["hybrid", "dense", "bm25", "exact_code"],
            "as_of_date": cutoff.isoformat(),
            "limit": 5,
        },
    )
    assert compare_resp.status_code in (200, 400, 422), (
        f"Unexpected status {compare_resp.status_code}: {compare_resp.text[:300]}"
    )
    _assert_no_sql_error_leak(compare_resp.text)

    # POST /api/usage with hostile fields
    usage_resp = client.post(
        "/api/usage",
        json={
            "invite_code": payload[:256],
            "event_type": "search",
            "query_text": payload,
            "clicked_id": payload[:256],
            "feedback_mdr_key": payload[:256],
        },
    )
    assert usage_resp.status_code in (200, 400, 422), (
        f"Unexpected status {usage_resp.status_code}: {usage_resp.text[:300]}"
    )
    _assert_no_sql_error_leak(usage_resp.text)

    # GET /api/entities/resolve with hostile query / brand_or_oem
    resolve_resp = client.get(
        "/api/entities/resolve",
        params={"brand_or_oem": payload[:2048], "as_of_date": cutoff.isoformat()},
    )
    assert resolve_resp.status_code in (200, 400, 404, 422), (
        f"Unexpected status {resolve_resp.status_code}: {resolve_resp.text[:300]}"
    )
    _assert_no_sql_error_leak(resolve_resp.text)

    assert _count_maude_rows(repo) == initial_rows


def test_resolve_entity_punctuation_only_does_not_wildcard_match_all_aliases(
    adversarial_env,
) -> None:
    """Punctuation/null-only input must not degrade to SQL `LIKE '%%'` matching arbitrary OEMs."""
    _client, repo, _retriever, _settings, cutoff, _watermark = adversarial_env

    for hostile_empty_norm in ("'; -- ", "\x00\x00", "((()))", "%%%"):
        resolved = repo.resolve_entity(brand_or_oem=hostile_empty_norm, as_of_date=cutoff)
        assert resolved is None, (
            f"Hostile brand_or_oem={hostile_empty_norm!r} spuriously resolved to {resolved}"
        )


# ---------------------------------------------------------------------------
# 2. XSS / HTML Injection Escaping Tests (Jinja2 render_html + /api/dossier)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("xss", XSS_PAYLOADS)
def test_render_html_escapes_xss_in_all_dossier_fields(xss: str) -> None:
    payload = DossierPayload(
        generated_at=datetime.now(UTC),
        as_of_date=date(2024, 1, 1),
        search_query=f"fault {xss}",
        entity=ResolvedEntityProfile(
            query_input=f"brand:{xss}",
            canonical_oem=f"OEM {xss}",
            k_numbers=["K162877"],
            product_codes=["FRN"],
            oem_aliases=[f"Alias {xss}"],
            brand_names=[f"Brand {xss}"],
            model_numbers=[f"Model-{xss}"],
            catalog_numbers=[f"Cat-{xss}"],
            provenance=[
                {
                    "source": f"src-{xss}",
                    "ref": f"ref-{xss}",
                    "detail": f"detail {xss}",
                }
            ],
            total_mdrs_as_of=1,
        ),
        timeline=[
            TimelineBucket(
                period="2023-12",
                count=1,
                event_types={f"Malfunction-{xss}": 1},
            )
        ],
        clusters=[
            FailureCluster(
                cluster_id="c1",
                label=f"Cluster {xss}",
                summary=f"Summary with {xss}",
                event_count=1,
                share_pct=100.0,
                top_codes=[xss],
                quotes=[
                    EvidenceQuote(
                        mdr_report_key="MDR-XSS-1",
                        report_number=f"RPT-{xss}",
                        date_received=date(2023, 12, 1),
                        quote=f"Verbatim quote {xss}",
                        char_start=0,
                        char_end=len(f"Verbatim quote {xss}"),
                        verified=True,
                    )
                ],
                labeled_by="deterministic",
            )
        ],
        linked_recalls=[
            LinkedRecallSummary(
                res_event_number="99001",
                recall_number=f"Z-0001-2024-{xss}",
                classification="Class I",
                initiation_date=date(2023, 12, 20),
                reason_for_recall=f"Reason {xss}",
                root_cause_description=f"Root cause {xss}",
                k_numbers=["K162877"],
                precursor_count=1,
                first_precursor_date=date(2023, 10, 1),
                lead_time_months=2.6,
            )
        ],
        sample_hits=[
            SearchHit(
                mdr_report_key="MDR-XSS-1",
                report_number=f"RPT-{xss}",
                date_received=date(2023, 12, 1),
                product_code="FRN",
                pma_pmn_number="K162877",
                canonical_oem=f"OEM {xss}",
                brand_name=f"Brand {xss}",
                model_number=f"Model-{xss}",
                event_type="Malfunction",
                earliest_description=f"Description containing {xss} payload.",
                extracted_codes=[xss],
                score=1.0,
            )
        ],
    )

    html = render_html(payload, watermark_key=2500)

    # Raw executable HTML/script payloads must NEVER appear unescaped
    assert "<script>" not in html.lower()
    assert "</script>" not in html.lower()
    assert "<img src=x onerror=" not in html.lower()
    assert "<svg/onload=" not in html.lower()
    assert xss not in html

    # Confirm Jinja2 actually rendered the escaped form (not silently dropped)
    assert "&lt;" in html and "&gt;" in html


def test_api_dossier_html_escapes_stored_and_reflected_xss(tmp_path: Path) -> None:
    db_path = tmp_path / "xss_dossier.db"
    repo = SQLiteRepository(db_path)
    repo.init_schema()
    script_xss = "<script>alert(1)</script>"
    img_xss = '"><img src=x onerror=alert(1)>'

    repo.upsert_510k_records(
        [
            Fda510kRecord(
                k_number="K888888",
                applicant=f"CareFusion {script_xss}",
                canonical_oem=f"CareFusion {script_xss}",
                device_name=f"Pump {img_xss}",
                product_code="FRN",
                decision_date=date(2020, 1, 1),
            )
        ]
    )
    bundle = _make_bundle(
        key="MDR-XSS-STORED",
        report_number="RPT-XSS-1",
        dt=date(2023, 10, 5),
        text_key=1000,
        desc=f"Pump error 240.4150 observed on {script_xss} and {img_xss}.",
        codes=["240.4150"],
        brand_name=f"Alaris {img_xss}",
        canonical_oem=f"CareFusion {script_xss}",
        k_number="K888888",
    )
    embedder = DeterministicHashEmbedder(dim=384)
    repo.upsert_maude_batch([bundle])
    repo.upsert_embeddings(
        {
            bundle.event.earliest_description_sha256: embedder.embed_query(
                bundle.event.earliest_description
            )
        },
        model_name=embedder.model_name,
    )

    settings = Settings(database_url=f"sqlite:///{db_path}", data_dir=tmp_path, llm_provider="none")
    retriever = HybridRetriever(repo=repo, embedder=embedder)
    app = create_app(repo=repo, settings=settings, retriever=retriever)
    client = TestClient(app)
    try:
        resp = client.get(
            "/api/dossier",
            params={
                "k_number": "K888888",
                "query_text": f"240.4150 {script_xss} {img_xss}",
                "format": "html",
            },
        )
        assert resp.status_code == 200
        html = resp.text
        assert "<script>" not in html.lower()
        assert "</script>" not in html.lower()
        assert "<img src=x onerror=" not in html.lower()
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
        assert "&#34;&gt;&lt;img src=x onerror=alert(1)&gt;" in html
    finally:
        repo.close()


# ---------------------------------------------------------------------------
# 3. Adversarial Gate G0 Temporal Boundary & Quarantine Isolation Tests
# ---------------------------------------------------------------------------


def test_g0_exact_cutoff_date_and_watermark_plus_one_excluded_across_repo_and_retriever(
    adversarial_env,
) -> None:
    _client, repo, retriever, _settings, cutoff, watermark = adversarial_env

    assert repo.get_watermark_for_date(cutoff) == watermark

    # 1. get_asof_events & count_asof_events: ONLY MDR-CLEAN-EXACT-WM qualifies
    filters = SearchFilters(k_number="K162877", as_of_date=cutoff, limit=50)
    events = repo.get_asof_events(filters, limit=50)
    assert [e.mdr_report_key for e in events] == ["MDR-CLEAN-EXACT-WM"]
    assert repo.count_asof_events(filters) == 1
    assert all(e.quarantined is None for e in events)

    # 2. fetch_events_by_keys must strip quarantined fields and hide leakage_flagged rows
    fetched = repo.fetch_events_by_keys(["MDR-CLEAN-EXACT-WM", "MDR-LEAKAGE-FLAGGED"])
    assert list(fetched.keys()) == ["MDR-CLEAN-EXACT-WM"]
    assert fetched["MDR-CLEAN-EXACT-WM"].quarantined is None

    # 3. resolve_entity & get_timeline must count strictly < cutoff and <= watermark
    entity = repo.resolve_entity(k_number="K162877", as_of_date=cutoff)
    assert entity is not None
    assert entity.total_mdrs_as_of == 1

    timeline = repo.get_timeline(entity_k_numbers=["K162877"], as_of_date=cutoff)
    assert sum(b.count for b in timeline) == 1
    assert [b.period for b in timeline] == ["2023-12"]

    # 4. All retrieval channels & HybridRetriever modes must exclude exact cutoff, wm+1, null, leak
    forbidden_keys = {
        "MDR-EXACT-CUTOFF-DATE",
        "MDR-WATERMARK-PLUS-ONE",
        "MDR-NULL-TEXT-KEY",
        "MDR-LEAKAGE-FLAGGED",
    }
    query_filters = SearchFilters(
        k_number="K162877",
        as_of_date=cutoff,
        query_text="240.4150 EXACTCUTOFFLEAK002 WATERMARKPLUSONE003 NULLTEXTKEY004 LEAKFLAGGED005",
        limit=50,
    )
    for mode in ("hybrid", "bm25", "exact_code", "dense"):
        resp = retriever.search(query_filters, mode=mode)
        returned_keys = {h.mdr_report_key for h in resp.hits}
        assert returned_keys.isdisjoint(forbidden_keys), (
            f"Mode {mode} leaked forbidden G0 boundary rows: {returned_keys & forbidden_keys}"
        )
        assert "MDR-CLEAN-EXACT-WM" in returned_keys

    # Directly targeting the exact cutoff / watermark+1 unique tokens yields zero results
    for forbidden_token in (
        "EXACTCUTOFFLEAK002",
        "WATERMARKPLUSONE003",
        "NULLTEXTKEY004",
        "LEAKFLAGGED005",
    ):
        assert repo.search_bm25(SearchFilters(query_text=forbidden_token, as_of_date=cutoff)) == []
        assert (
            repo.search_exact_code(
                SearchFilters(as_of_date=cutoff), code_tokens=[forbidden_token]
            )
            == []
        )


def test_g0_quarantined_fields_and_boundary_events_never_leak_via_api_or_dossier(
    adversarial_env,
) -> None:
    client, repo, retriever, settings, cutoff, _watermark = adversarial_env

    forbidden_keys = {
        "MDR-EXACT-CUTOFF-DATE",
        "MDR-WATERMARK-PLUS-ONE",
        "MDR-NULL-TEXT-KEY",
        "MDR-LEAKAGE-FLAGGED",
    }
    quarantined_sentinels = (
        QUARANTINED_Z_SENTINEL,
        QUARANTINED_RES_SENTINEL,
        QUARANTINED_REMEDIAL_SENTINEL,
        "EXACTCUTOFFLEAK002",
        "WATERMARKPLUSONE003",
        "NULLTEXTKEY004",
        "LEAKFLAGGED005",
    )

    # 1. POST /api/search for shared error code returns ONLY the clean pre-cutoff row
    for mode in ("hybrid", "bm25", "exact_code", "dense"):
        resp = client.post(
            "/api/search",
            json={
                "k_number": "K162877",
                "as_of_date": cutoff.isoformat(),
                "query_text": "240.4150 IFT",
                "mode": mode,
                "limit": 20,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        hit_keys = {h["mdr_report_key"] for h in body["hits"]}
        assert hit_keys == {"MDR-CLEAN-EXACT-WM"}
        assert hit_keys.isdisjoint(forbidden_keys)
        raw_body = resp.text
        for sentinel in quarantined_sentinels:
            assert sentinel not in raw_body, f"Sentinel {sentinel!r} leaked in /api/search ({mode})"

    # 2. Directly querying for quarantined Box H9 / remedial_action tokens must never match
    #    lexical/exact-code indexes, and hybrid must never score them via bm25/exact_code or
    #    leak any sentinel string in the serialized payload.
    for sentinel in (
        QUARANTINED_Z_SENTINEL,
        QUARANTINED_RES_SENTINEL,
        QUARANTINED_REMEDIAL_SENTINEL,
    ):
        for mode in ("bm25", "exact_code"):
            resp = client.post(
                "/api/search",
                json={
                    "as_of_date": cutoff.isoformat(),
                    "query_text": sentinel,
                    "exact_codes": [sentinel],
                    "mode": mode,
                    "limit": 10,
                },
            )
            assert resp.status_code == 200
            assert resp.json()["hits"] == [], (
                f"Quarantined token {sentinel!r} matched in /api/search ({mode})"
            )

        hybrid_resp = client.post(
            "/api/search",
            json={
                "as_of_date": cutoff.isoformat(),
                "query_text": sentinel,
                "exact_codes": [sentinel],
                "mode": "hybrid",
                "limit": 10,
            },
        )
        assert hybrid_resp.status_code == 200
        hits_json = json.dumps(hybrid_resp.json()["hits"])
        assert sentinel not in hits_json
        for hit in hybrid_resp.json()["hits"]:
            assert "bm25" not in hit["channel_scores"]
            assert "exact_code" not in hit["channel_scores"]

    # 3. POST /api/search/compare enforces exact cutoff & watermark boundaries across all modes
    cmp_resp = client.post(
        "/api/search/compare",
        json={
            "k_number": "K162877",
            "as_of_date": cutoff.isoformat(),
            "query_text": "240.4150 IFT",
            "modes": ["hybrid", "dense", "bm25", "exact_code"],
            "limit": 10,
        },
    )
    assert cmp_resp.status_code == 200
    cmp_body = cmp_resp.json()
    for mode_name, mode_result in cmp_body["results"].items():
        keys = {h["mdr_report_key"] for h in mode_result["hits"]}
        assert keys == {"MDR-CLEAN-EXACT-WM"}, f"Mode {mode_name} returned unexpected keys: {keys}"
    for sentinel in quarantined_sentinels:
        assert sentinel not in cmp_resp.text

    # 4. GET /api/dossier in JSON, Markdown, and HTML must never leak quarantined or boundary rows
    for fmt in ("json", "markdown", "html"):
        d_resp = client.get(
            "/api/dossier",
            params={
                "k_number": "K162877",
                "as_of_date": cutoff.isoformat(),
                "query_text": "240.4150",
                "format": fmt,
            },
        )
        assert d_resp.status_code == 200, f"Dossier format {fmt} failed: {d_resp.text}"
        text = d_resp.text
        for sentinel in quarantined_sentinels:
            assert sentinel not in text, f"Sentinel {sentinel!r} leaked in /api/dossier ({fmt})"
        for bad_key in forbidden_keys:
            assert bad_key not in text, f"Boundary key {bad_key!r} leaked in /api/dossier ({fmt})"
        if fmt == "json":
            parsed = json.loads(text)
            assert parsed["entity"]["total_mdrs_as_of"] == 1
            assert parsed["linked_recalls"] == []
            assert [h["mdr_report_key"] for h in parsed["sample_hits"]] == ["MDR-CLEAN-EXACT-WM"]

    # 5. Direct renderer check (build_dossier_payload + render_markdown + render_html)
    dossier = build_dossier_payload(
        repo=repo,
        entity_query="K162877",
        as_of_date=cutoff,
        search_query="240.4150",
        retriever=retriever,
        settings=settings,
    )
    md = render_markdown(dossier)
    html = render_html(dossier)
    for sentinel in quarantined_sentinels:
        assert sentinel not in md
        assert sentinel not in html


# ---------------------------------------------------------------------------
# 5. `raw_query` Cannot Widen Explicit Caller Scope (Issue #5)
# ---------------------------------------------------------------------------

ALL_MODES = ["hybrid", "hybrid_rerank", "dense", "bm25", "exact_code"]


def _search_both_endpoints(client: TestClient, body: dict) -> list[dict]:
    """POST `body` to search (every mode) and compare; return all `SearchResponse` payloads."""
    responses: list[dict] = []
    for mode in ALL_MODES:
        resp = client.post("/api/search", json={**body, "mode": mode, "limit": 20})
        assert resp.status_code == 200, resp.text
        responses.append(resp.json())
    resp = client.post("/api/search/compare", json={**body, "modes": ALL_MODES, "limit": 20})
    assert resp.status_code == 200, resp.text
    compared = resp.json()
    assert set(compared["results"]) == set(ALL_MODES)
    for result in compared["results"].values():
        assert result["filters"] == compared["filters"]
        responses.append(result)
    return responses


def _assert_only_clean_pre_cutoff_rows(responses: list[dict], cutoff: date) -> None:
    for body in responses:
        assert body["filters"]["as_of_date"] == cutoff.isoformat()
        assert body["as_of_watermark_key"] == 2500
        assert body["total_candidates"] == 1
        # Non-empty, so the cutoff check below cannot pass vacuously.
        assert [h["mdr_report_key"] for h in body["hits"]] == ["MDR-CLEAN-EXACT-WM"]
        assert all(date.fromisoformat(h["date_received"]) < cutoff for h in body["hits"])


@pytest.mark.parametrize(
    "raw_query",
    [
        "240.4150 IFT disconnect before 2025",
        "240.4150 IFT disconnect as of 2024-12-31",
        "240.4150 IFT disconnect in 2024",
        "240.4150 IFT disconnect after 2023",
    ],
)
def test_api_raw_query_later_dates_return_zero_post_cutoff_rows(
    adversarial_env, raw_query: str
) -> None:
    client, _repo, _retriever, _settings, cutoff, _watermark = adversarial_env
    responses = _search_both_endpoints(
        client, {"as_of_date": cutoff.isoformat(), "raw_query": raw_query}
    )
    _assert_only_clean_pre_cutoff_rows(responses, cutoff)
    for body in responses:
        assert len(body["filters"]["scope_notes"]) == 1
        assert cutoff.isoformat() in body["filters"]["scope_notes"][0]


@pytest.mark.parametrize("llm_date", ["2025-01-01", None])
def test_api_llm_parsed_dates_return_zero_post_cutoff_rows(
    adversarial_env, monkeypatch: pytest.MonkeyPatch, llm_date: str | None
) -> None:
    _client, repo, retriever, settings, cutoff, _watermark = adversarial_env
    llm_calls: list[str] = []

    def _fake_llm(_settings: Settings, _system: str, user_prompt: str) -> dict:
        llm_calls.append(user_prompt)
        return {"as_of_date": llm_date, "query_text": "240.4150 IFT disconnect"}

    monkeypatch.setattr("revamp.llm.query_parser._call_llm_json", _fake_llm)
    app = create_app(
        repo=repo,
        settings=settings.model_copy(update={"llm_provider": "openai"}),
        retriever=retriever,
    )
    responses = _search_both_endpoints(
        TestClient(app),
        {"as_of_date": cutoff.isoformat(), "raw_query": "240.4150 IFT disconnect"},
    )
    assert len(llm_calls) == len(ALL_MODES) + 1
    _assert_only_clean_pre_cutoff_rows(responses, cutoff)
    for body in responses:
        assert len(body["filters"]["scope_notes"]) == (0 if llm_date is None else 1)


@pytest.mark.parametrize("parsed_date", [date(2025, 1, 1), None])
def test_api_enforces_scope_on_replaced_query_parser(
    adversarial_env, parsed_date: date | None
) -> None:
    client, _repo, _retriever, _settings, cutoff, _watermark = adversarial_env
    client.app.state.query_parser = lambda raw, defaults, settings: SearchFilters(
        query_text=raw, as_of_date=parsed_date
    )
    responses = _search_both_endpoints(
        client, {"as_of_date": cutoff.isoformat(), "raw_query": "240.4150 IFT disconnect"}
    )
    _assert_only_clean_pre_cutoff_rows(responses, cutoff)


def test_api_raw_query_cannot_escape_explicit_entity_scope(adversarial_env) -> None:
    client, _repo, _retriever, _settings, cutoff, _watermark = adversarial_env
    responses = _search_both_endpoints(
        client,
        {
            "as_of_date": cutoff.isoformat(),
            "k_number": "K191022",
            "product_code": "OWB",
            "brand_or_oem": "Philips",
            "raw_query": "K162877 product code FRN 240.4150 IFT disconnect, oem: CareFusion",
        },
    )
    for body in responses:
        assert body["filters"]["k_number"] == "K191022"
        assert body["filters"]["product_code"] == "OWB"
        assert body["filters"]["brand_or_oem"] == "Philips"
        assert body["hits"] == []
        assert len(body["filters"]["scope_notes"]) == 3
