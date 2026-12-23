"""Comprehensive offline tests for retrieval, bounded LLM tasks, and G0–G4 evaluation."""

from __future__ import annotations

import hashlib
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from revamp.config import Settings
from revamp.db.sqlite_store import SQLiteRepository, _build_fts5_query
from revamp.eval.dataset import build_dual_track_dataset, tag_query_slices
from revamp.eval.gates import (
    evaluate_g0_zero_leakage,
    evaluate_g1_dataset_integrity,
    evaluate_g2_oem_resolution,
    evaluate_g3_retrieval_ablation,
    evaluate_g4_span_grounding,
    run_g0_live_canary,
    scan_text_for_leakage,
)
from revamp.eval.metrics import mrr, ndcg_at_k, paired_bootstrap_ci, recall_at_k
from revamp.eval.runner import app as eval_cli_app
from revamp.eval.runner import render_eval_markdown, run_evaluation
from revamp.llm.cluster_labeler import ClusterLabeler
from revamp.llm.query_parser import parse_query_to_filters
from revamp.llm.span_verifier import verify_cluster_quotes, verify_quote_span
from revamp.models import (
    BoxH9LinkRecord,
    EvidenceQuote,
    Fda510kRecord,
    MaudeEventRecord,
    MaudeIngestBundle,
    QuarantinedMaudeMetadata,
    RecallEventRecord,
    SearchFilters,
    WatermarkRecord,
)
from revamp.retrieval.clusters import build_failure_clusters
from revamp.retrieval.embeddings import (
    DeterministicHashEmbedder,
    FastEmbedService,
    backfill_embeddings,
    get_embedder,
)
from revamp.retrieval.hybrid import (
    HybridRetriever,
    extract_device_codes,
    extract_strong_device_codes,
    rrf_fuse,
)
from revamp.retrieval.negation import (
    extract_excluded_terms,
    negation_penalty,
    tag_negations,
)
from revamp.retrieval.reranker import (
    FastEmbedCrossEncoderService,
    LexicalFallbackReranker,
    get_reranker,
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_event(
    key: str,
    *,
    dt: date = date(2022, 6, 15),
    text_key: int = 10000,
    product_code: str = "FRN",
    k_number: str = "K182041",
    canonical_oem: str = "CareFusion",
    brand_name: str = "Alaris",
    model_number: str = "8100",
    catalog_number: str = "LVP-8100",
    event_type: str = "Malfunction",
    description: str = "",
    extracted_codes: list[str] | None = None,
    product_problems: list[str] | None = None,
    leakage_flagged: bool = False,
    quarantined: QuarantinedMaudeMetadata | None = None,
) -> MaudeEventRecord:
    codes = (
        extracted_codes if extracted_codes is not None else extract_device_codes(description)
    )
    return MaudeEventRecord(
        mdr_report_key=key,
        report_number=f"RPT-{key}",
        date_received=dt,
        event_type=event_type,
        product_code=product_code,
        pma_pmn_number=k_number,
        raw_manufacturer=canonical_oem,
        canonical_oem=canonical_oem,
        brand_name=brand_name,
        model_number=model_number,
        catalog_number=catalog_number,
        earliest_text_key=text_key,
        earliest_description=description,
        earliest_description_sha256=_sha(description) if description else "",
        extracted_codes=codes,
        product_problems=product_problems or [],
        leakage_flagged=leakage_flagged,
        content_sha256=_sha(f"{key}:{description}"),
        quarantined=quarantined,
    )


def _make_bundle(
    ev: MaudeEventRecord,
    h9_links: list[BoxH9LinkRecord] | None = None,
) -> MaudeIngestBundle:
    return MaudeIngestBundle(
        event=ev,
        raw_json={
            "mdr_report_key": ev.mdr_report_key,
            "pma_pmn_number": ev.pma_pmn_number,
            "manufacturer_name": ev.raw_manufacturer,
        },
        texts=[],
        box_h9_links=h9_links or [],
    )


def _seed_eval_repo(db_path: str | Path = ":memory:") -> SQLiteRepository:
    """Create a realistic offline SQLite repo with 510(k)s, recalls, watermarks, H9 & MDRs."""
    repo = SQLiteRepository(db_path)
    repo.init_schema()

    # 1. 510(k) clearances (OEM oracle for G2)
    repo.upsert_510k_records(
        [
            Fda510kRecord(
                k_number="K182041",
                applicant="CAREFUSION 303 INC.",
                canonical_oem="BECTON DICKINSON",
                device_name="Alaris Pump Module 8100",
                product_code="FRN",
                decision_date=date(2018, 9, 10),
            ),
            Fda510kRecord(
                k_number="K193055",
                applicant="MEDTRONIC PURITAN BENNETT",
                canonical_oem="Medtronic",
                device_name="Puritan Bennett 980 Ventilator",
                product_code="CBK",
                decision_date=date(2019, 4, 22),
            ),
            Fda510kRecord(
                k_number="K201120",
                applicant="PHILIPS MEDICAL SYSTEMS",
                canonical_oem="Philips",
                device_name="Azurion Fluoroscopy System",
                product_code="OWB",
                decision_date=date(2020, 2, 14),
            ),
        ]
    )

    # 2. Watermarks covering 2021–2024
    repo.upsert_watermarks(
        [
            WatermarkRecord(
                date_received=date(2021, 1, 1),
                min_mdr_text_key=10000,
                median_min_key=12000,
                max_mdr_text_key=14000,
                sample_count=50,
            ),
            WatermarkRecord(
                date_received=date(2022, 6, 1),
                min_mdr_text_key=20000,
                median_min_key=22000,
                max_mdr_text_key=25000,
                sample_count=80,
            ),
            WatermarkRecord(
                date_received=date(2023, 6, 1),
                min_mdr_text_key=30000,
                median_min_key=32000,
                max_mdr_text_key=35000,
                sample_count=90,
            ),
            WatermarkRecord(
                date_received=date(2024, 6, 1),
                min_mdr_text_key=40000,
                median_min_key=42000,
                max_mdr_text_key=45000,
                sample_count=90,
            ),
        ]
    )

    # 3. Three Class I/II recalls across train (2022) and test (2023–2024)
    repo.upsert_recall_events(
        [
            RecallEventRecord(
                res_event_number="89101",
                recall_number="Z-1101-2022",
                classification="Class I",
                product_code="FRN",
                k_numbers=["K182041"],
                firm_fei_number="3003768277",
                recalling_firm="CareFusion 303 Inc.",
                canonical_oem="BECTON DICKINSON",
                reason_for_recall=(
                    "Alaris 8100 LVP module IUI connector corrosion causes communication "
                    "interruption and error code 240.4150 during infusion."
                ),
                root_cause_description="Inter-unit interface connector pin degradation",
                recall_initiation_date=date(2022, 6, 1),
            ),
            RecallEventRecord(
                res_event_number="92304",
                recall_number="Z-2304-2023",
                classification="Class II",
                product_code="CBK",
                k_numbers=["K193055"],
                firm_fei_number="2020111222",
                recalling_firm="Medtronic Puritan Bennett",
                canonical_oem="Medtronic",
                reason_for_recall=(
                    "Ventilator inspiratory flow transducer IFT cable assembly PRT-00490-001 "
                    "disconnect triggers loss of ventilation without power outage."
                ),
                root_cause_description="IFT cable strain relief fracture",
                recall_initiation_date=date(2023, 6, 1),
            ),
            RecallEventRecord(
                res_event_number="94510",
                recall_number="Z-4510-2024",
                classification="Class I",
                product_code="OWB",
                k_numbers=["K201120"],
                firm_fei_number="3009988776",
                recalling_firm="Philips Medical Systems",
                canonical_oem="Philips",
                reason_for_recall=(
                    "Interventional fluoroscopy C-arm table lock PCB assembly Z-800WF "
                    "unexpectedly releases during vascular procedure."
                ),
                root_cause_description="Table lock solenoid driver PCB fault",
                recall_initiation_date=date(2024, 6, 1),
            ),
        ]
    )

    bundles: list[MaudeIngestBundle] = []

    # --- Recall 1 (FRN, K182041, train 2022): 6 positives + 24 negatives ---
    for i in range(6):
        key = f"FRN_POS_{i:02d}"
        dt = date(2022, 1, 10) + timedelta(days=i * 18)
        desc = (
            f"Hospital reported Alaris 8100 LVP pump channel exhibited IUI connector pin "
            f"corrosion and error code 240.4150 communication failure mid-infusion (case {i})."
        )
        ev = _make_event(
            key,
            dt=dt,
            text_key=15000 + i * 100,
            product_code="FRN",
            k_number="K182041",
            canonical_oem="BECTON DICKINSON",
            brand_name="Alaris",
            model_number="8100",
            description=desc,
            product_problems=["Connection Problem", "Communication or Transmission Problem"],
        )
        h9 = BoxH9LinkRecord(
            mdr_report_key=key,
            raw_value="Z-1101-2022",
            link_type="z_number",
            normalized_id="Z-1101-2022",
        )
        bundles.append(_make_bundle(ev, [h9]))

    frn_neg_templates = [
        (
            "Alaris 8110 syringe module displayed dim LED screen backlight unreadable in dark.",
            ["Display or Visual Feedback Problem"],
            "8110",
        ),
        (
            "Keypad membrane stuck on channel B preventing clinicians from adjusting bolus rate.",
            ["Mechanical Jam", "Key or Button Problem"],
            "8100",
        ),
        (
            "Internal battery pack depleted rapidly during bedside transport after AC unplug.",
            ["Battery Problem"],
            "8100",
        ),
        (
            "Door latch bezel cracked on LVP pump module causing false air-in-line alarm.",
            ["Crack", "False Alarm"],
            "8100",
        ),
    ]
    for i in range(24):
        tmpl_desc, probs, model = frn_neg_templates[i % len(frn_neg_templates)]
        key = f"FRN_NEG_{i:02d}"
        dt = date(2021, 8, 1) + timedelta(days=i * 11)
        desc = f"Biomed evaluation unit {i}: {tmpl_desc}"
        ev = _make_event(
            key,
            dt=dt,
            text_key=13000 + i * 150,
            product_code="FRN",
            k_number="K182041",
            canonical_oem="BECTON DICKINSON",
            brand_name="Alaris",
            model_number=model,
            description=desc,
            product_problems=probs,
        )
        bundles.append(_make_bundle(ev))

    # --- Recall 2 (CBK, K193055, test 2023): 6 positives + 24 negatives ---
    for i in range(6):
        key = f"CBK_POS_{i:02d}"
        dt = date(2023, 1, 15) + timedelta(days=i * 15)
        desc = (
            f"ICU ventilator inspiratory flow transducer IFT cable part PRT-00490-001 "
            f"fractured at strain relief causing sudden loss of ventilation (unit {i})."
        )
        ev = _make_event(
            key,
            dt=dt,
            text_key=26000 + i * 120,
            product_code="CBK",
            k_number="K193055",
            canonical_oem="Medtronic",
            brand_name="Puritan Bennett 980",
            model_number="PB980",
            catalog_number="PRT-00490-001",
            description=desc,
            product_problems=["Disconnect", "Ventilation Problem in Device Environment"],
        )
        h9 = BoxH9LinkRecord(
            mdr_report_key=key,
            raw_value="FDA RES 92304",
            link_type="res_event",
            normalized_id="92304",
        )
        bundles.append(_make_bundle(ev, [h9]))

    cbk_neg_templates = [
        (
            "Ventilator experienced backup battery power outage and shutdown during transfer.",
            ["Power Problem"],
        ),
        (
            "Touchscreen GUI froze on standby menu requiring reboot; ventilation not affected.",
            ["Computer Software Problem"],
        ),
        (
            "Expiratory filter heater failed calibration check prior to patient connection.",
            ["Calibration Problem"],
        ),
        (
            "Oxygen blender valve leak noted during pre-use self test; no disconnect occurred.",
            ["Fluid/Blood Leak"],
        ),
    ]
    for i in range(24):
        tmpl_desc, probs = cbk_neg_templates[i % len(cbk_neg_templates)]
        key = f"CBK_NEG_{i:02d}"
        dt = date(2022, 9, 1) + timedelta(days=i * 10)
        desc = f"Service ticket {i}: {tmpl_desc}"
        ev = _make_event(
            key,
            dt=dt,
            text_key=23000 + i * 120,
            product_code="CBK",
            k_number="K193055",
            canonical_oem="Medtronic",
            brand_name="Puritan Bennett 980",
            model_number="PB980",
            description=desc,
            product_problems=probs,
        )
        bundles.append(_make_bundle(ev))

    # --- Recall 3 (OWB, K201120, test 2024): 6 positives + 24 negatives ---
    for i in range(6):
        key = f"OWB_POS_{i:02d}"
        dt = date(2024, 1, 10) + timedelta(days=i * 15)
        desc = (
            f"Cath lab Azurion fluoroscopy C-arm table lock PCB assembly Z-800WF "
            f"released unexpectedly mid-angiography causing tabletop drift (site {i})."
        )
        ev = _make_event(
            key,
            dt=dt,
            text_key=36000 + i * 110,
            product_code="OWB",
            k_number="K201120",
            canonical_oem="Philips",
            brand_name="Azurion",
            model_number="Z-800WF",
            catalog_number="Z-800WF",
            description=desc,
            product_problems=["Unintended Movement", "Circuit Failure"],
        )
        h9 = BoxH9LinkRecord(
            mdr_report_key=key,
            raw_value="3009988776-06/01/2024-01",
            link_type="cfr806_fei_date",
            normalized_id="3009988776-06/01/2024-01",
            fei_number="3009988776",
            cr_date=date(2024, 6, 1),
        )
        bundles.append(_make_bundle(ev, [h9]))

    owb_neg_templates = [
        (
            "X-ray tube cooling fan emitted loud grinding noise during routine morning warmup.",
            ["Noise, Audible"],
        ),
        (
            "Overhead monitor suspension arm gas spring drifted slightly while parked.",
            ["Mechanical Problem"],
        ),
        (
            "Foot pedal switch cable jacket frayed near connector boot after cleaning.",
            ["Material Frayed"],
        ),
        (
            "DICOM image workstation failed to archive cine loop to hospital PACS server.",
            ["Data Problem"],
        ),
    ]
    for i in range(24):
        tmpl_desc, probs = owb_neg_templates[i % len(owb_neg_templates)]
        key = f"OWB_NEG_{i:02d}"
        dt = date(2023, 8, 1) + timedelta(days=i * 11)
        desc = f"Field engineer report {i}: {tmpl_desc}"
        ev = _make_event(
            key,
            dt=dt,
            text_key=33000 + i * 110,
            product_code="OWB",
            k_number="K201120",
            canonical_oem="Philips",
            brand_name="Azurion",
            model_number="AZ7",
            description=desc,
            product_problems=probs,
        )
        bundles.append(_make_bundle(ev))

    repo.upsert_maude_batch(bundles)

    # Backfill embeddings deterministically offline
    embedder = DeterministicHashEmbedder(dim=384)
    backfill_embeddings(repo, embedder, batch_size=32)
    return repo


# =============================================================================
# 1. Embeddings & Deduplicated Backfill Tests
# =============================================================================


def test_deterministic_hash_embedder_and_backfill_deduplication() -> None:
    embedder = DeterministicHashEmbedder(dim=384)
    v1 = embedder.embed_query("Alaris 8100 IUI connector error 240.4150")
    v2 = embedder.embed_query("Alaris 8100 IUI connector error 240.4150")
    v_rel = embedder.embed_query("IUI connector corrosion causing error 240.4150 on 8100 pump")
    v_unrel = embedder.embed_query("X-ray DICOM workstation failed PACS image archive")

    assert len(v1) == 384
    assert v1 == v2
    assert math.isclose(float(np.linalg.norm(v1)), 1.0, rel_tol=1e-4)

    sim_rel = float(np.dot(v1, v_rel))
    sim_unrel = float(np.dot(v1, v_unrel))
    assert sim_rel > sim_unrel + 0.15

    # Verify deduplication in backfill_embeddings: 3 events share 2 unique descriptions
    repo = SQLiteRepository(":memory:")
    try:
        repo.init_schema()
        dup_desc = "Repeated CareFusion pump alarm 240.4150 on channel A."
        uniq_desc = "Unique ventilator IFT cable disconnect event."
        repo.upsert_maude_batch(
            [
                _make_bundle(_make_event("E1", description=dup_desc)),
                _make_bundle(_make_event("E2", description=dup_desc)),
                _make_bundle(_make_event("E3", description=uniq_desc)),
            ]
        )
        written = backfill_embeddings(repo, embedder, batch_size=2)
        assert written == 2
        assert backfill_embeddings(repo, embedder, batch_size=2) == 0
    finally:
        repo.close()


def test_fastembed_lazy_init_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = get_embedder(
        Settings(embedding_model="BAAI/bge-small-en-v1.5", embedding_dim=384),
        allow_fallback=True,
    )
    assert isinstance(svc, FastEmbedService)
    # Must NOT have initialized model on construction (lazy init)
    assert svc._model is None
    assert not svc.using_fallback

    import fastembed

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise OSError("Offline environment: cannot download model")

    monkeypatch.setattr(fastembed, "TextEmbedding", _boom)

    vec = svc.embed_query("Alaris 8100 error 240.4150")
    assert len(vec) == 384
    assert svc.using_fallback

    # With allow_fallback=False, error must propagate
    strict_svc = FastEmbedService(allow_fallback=False)
    with pytest.raises(RuntimeError, match="Failed to initialize FastEmbed"):
        strict_svc.embed_query("test")


# =============================================================================
# 2. Code Extraction, RRF Fusion, and Hybrid Retrieval Tests
# =============================================================================


def test_extract_device_codes_and_rrf_fusion() -> None:
    text = (
        "In 2023 CareFusion K182041 Alaris 8100 LVP module had IUI connector fault "
        "error 240.4150 and 242.4030; part PRT-00490-001 and PCB Z-800WF / IFT cable "
        "with dim LED and DIMM failure."
    )
    codes = extract_device_codes(text)
    for expected in (
        "K182041",
        "240.4150",
        "242.4030",
        "PRT-00490-001",
        "Z-800WF",
        "Z800WF",
        "8100",
        "LVP",
        "IUI",
        "PCB",
        "IFT",
        "LED",
        "DIMM",
    ):
        assert expected in codes, f"Missing expected code {expected} in {codes}"
    assert "2023" not in codes  # Calendar years must NOT be misclassified as model codes

    fused = rrf_fuse(
        {
            "bm25": [("docA", 10.0), ("docB", 8.0), ("docC", 5.0)],
            "exact_code": [("docB", 4.0), ("docA", 2.0)],
            "dense": [("docB", 0.92), ("docC", 0.85)],
        },
        k=60,
        weights={"bm25": 1.0, "exact_code": 1.35, "dense": 1.0},
    )
    assert fused[0][0] == "docB"
    assert fused[1][0] == "docA"
    assert fused[2][0] == "docC"


def test_hybrid_retriever_code_heavy_and_temporal_filtering() -> None:
    repo = SQLiteRepository(":memory:")
    embedder = DeterministicHashEmbedder(dim=384)
    try:
        repo.init_schema()
        repo.upsert_watermarks(
            [
                WatermarkRecord(
                    date_received=date(2023, 1, 1),
                    min_mdr_text_key=9000,
                    median_min_key=10000,
                    max_mdr_text_key=11000,
                    sample_count=50,
                )
            ]
        )
        repo.upsert_maude_batch(
            [
                _make_bundle(
                    _make_event(
                        "M_8100_240",
                        dt=date(2022, 5, 1),
                        text_key=5000,
                        model_number="8100",
                        description=(
                            "Alaris 8100 LVP module failed with error 240.4150 on IUI connector."
                        ),
                    )
                ),
                _make_bundle(
                    _make_event(
                        "M_8110_DIM",
                        dt=date(2022, 5, 2),
                        text_key=5100,
                        model_number="8110",
                        description="Alaris 8110 syringe module exhibited dim LED display screen.",
                    )
                ),
                _make_bundle(
                    _make_event(
                        "M_IFT_CABLE",
                        dt=date(2022, 5, 3),
                        text_key=5200,
                        product_code="CBK",
                        k_number="K193055",
                        canonical_oem="Medtronic",
                        model_number="PB980",
                        description=(
                            "Ventilator inspiratory flow transducer IFT cable PRT-00490-001 broke."
                        ),
                    )
                ),
                _make_bundle(
                    _make_event(
                        "M_POST_CUTOFF",
                        dt=date(2023, 3, 10),
                        text_key=15000,
                        model_number="8100",
                        description=(
                            "Post-cutoff Alaris 8100 error 240.4150 should never appear as_of 2023."
                        ),
                    )
                ),
            ]
        )
        backfill_embeddings(repo, embedder)
        retriever = HybridRetriever(repo, embedder=embedder)

        # Code-heavy query targeting 8100 + 240.4150 with as_of_date cutoff
        resp = retriever.search(
            SearchFilters(
                query_text="Alaris 8100 error 240.4150",
                as_of_date=date(2023, 1, 1),
                limit=10,
            ),
            mode="hybrid",
        )
        assert resp.hits
        assert resp.hits[0].mdr_report_key == "M_8100_240"
        assert "M_POST_CUTOFF" not in {h.mdr_report_key for h in resp.hits}
        assert "exact_code" in resp.hits[0].channel_scores
        assert "bm25" in resp.hits[0].channel_scores
        assert "dense" in resp.hits[0].channel_scores
        assert "rrf" in resp.hits[0].channel_scores
        assert resp.as_of_watermark_key == 10000
        assert resp.total_candidates == 3
        assert resp.latency_ms >= 0.0

        # IFT cable query
        ift_resp = retriever.search(
            SearchFilters(query_text="IFT cable PRT-00490-001", limit=5),
            mode="exact_code",
        )
        assert ift_resp.hits[0].mdr_report_key == "M_IFT_CABLE"

        # All other modes work cleanly
        for mode in ("bm25", "dense", "bm25_dense"):
            m_resp = retriever.search(SearchFilters(query_text="dim LED 8110", limit=5), mode=mode)
            assert m_resp.hits[0].mdr_report_key == "M_8110_DIM"

        with pytest.raises(ValueError, match="Unsupported retrieval mode"):
            retriever.search(SearchFilters(query_text="test"), mode="invalid_mode")
    finally:
        repo.close()


# =============================================================================
# 3. Negation Tagging & Rerank Penalty Tests
# =============================================================================


def test_negation_tagging_exclusions_and_penalty() -> None:
    doc_neg = "Patient denied air embolism and no free flow occurred; however, battery failed."
    spans = tag_negations(doc_neg)
    assert len(spans) == 2
    neg_terms = {t for sp in spans for t in sp.terms}
    assert "embolism" in neg_terms
    assert "free" in neg_terms
    assert "flow" in neg_terms
    # Clause break "however" stops scope before "battery failed"
    assert "battery" not in neg_terms

    # Pseudo-negation should NOT negate the following problem
    pseudo_spans = tag_negations("Unit showed not only occlusion but also motor stall.")
    assert len(pseudo_spans) == 0

    excludes = extract_excluded_terms(
        "Alaris 8100 infusion failure without battery drain and -keypad"
    )
    assert "keypad" in excludes
    assert any("battery" in ex for ex in excludes)

    # Negation penalty penalizes negated doc much more than affirmative doc
    p_neg = negation_penalty(
        "free flow over-infusion",
        "There was no free flow or over-infusion.",
    )
    p_aff = negation_penalty(
        "free flow over-infusion",
        "Pump caused rapid free flow over-infusion.",
    )
    assert p_neg >= 0.5
    assert p_aff == 0.0

    # Verify HybridRetriever demotes negated document below affirmative document
    repo = SQLiteRepository(":memory:")
    embedder = DeterministicHashEmbedder(dim=384)
    try:
        repo.init_schema()
        repo.upsert_maude_batch(
            [
                _make_bundle(
                    _make_event(
                        "DOC_NEG",
                        description="Inspection confirmed no free flow and no over-infusion.",
                    )
                ),
                _make_bundle(
                    _make_event(
                        "DOC_AFF",
                        description="Pump experienced rapid free flow and severe over-infusion.",
                    )
                ),
            ]
        )
        backfill_embeddings(repo, embedder)
        retriever = HybridRetriever(repo, embedder=embedder, use_negation_rerank=True)
        resp = retriever.search(SearchFilters(query_text="free flow over-infusion"), mode="hybrid")
        assert len(resp.hits) == 2
        assert resp.hits[0].mdr_report_key == "DOC_AFF"
        assert resp.hits[1].mdr_report_key == "DOC_NEG"
        assert resp.hits[1].channel_scores.get("negation_penalty", 0.0) > 0.0
    finally:
        repo.close()

    # Query exclusion penalty fires when excluded term is affirmatively present
    p_excl = negation_penalty(
        "pump alarm without battery",
        "Pump alarm triggered because internal battery failed completely.",
    )
    assert p_excl >= 0.5


# =============================================================================
# 4. Span Verifier (G4), Cluster Labeler, Clustering & Query Parser Tests
# =============================================================================


def test_span_verifier_and_g4_llm_rejection() -> None:
    source = "Alaris 8100 module exhibited IUI connector corrosion and error 240.4150 mid-infusion."
    ok, start, end = verify_quote_span("IUI connector corrosion and error 240.4150", source)
    assert ok is True
    assert source[start:end] == "IUI connector corrosion and error 240.4150"

    # Paraphrased / slightly altered quote MUST be rejected
    bad_ok, bad_start, bad_end = verify_quote_span(
        "IUI connector corrosion with error 240.4150", source
    )
    assert (bad_ok, bad_start, bad_end) == (False, 0, 0)

    ev = _make_event("MDR1", description=source)
    events_by_key = {"MDR1": ev}
    valid_q = EvidenceQuote(
        mdr_report_key="MDR1",
        date_received=ev.date_received,
        quote="error 240.4150 mid-infusion.",
        char_start=0,
        char_end=0,
        verified=False,
    )
    hallucinated_q = EvidenceQuote(
        mdr_report_key="MDR1",
        date_received=ev.date_received,
        quote="hallucinated battery fire",
        char_start=0,
        char_end=0,
        verified=False,
    )

    all_ok, checked = verify_cluster_quotes([valid_q], events_by_key)
    assert all_ok is True
    assert checked[0].verified is True
    assert source[checked[0].char_start : checked[0].char_end] == valid_q.quote

    all_bad, checked_bad = verify_cluster_quotes([valid_q, hallucinated_q], events_by_key)
    assert all_bad is False
    assert checked_bad[0].verified is True
    assert checked_bad[1].verified is False

    # ClusterLabeler MUST reject LLM output failing G4 and fall back deterministically
    def _bad_llm(_sys: str, _usr: str) -> dict[str, Any]:
        return {
            "label": "Hallucinated LLM Label",
            "summary": "Claims something not in source.",
            "quotes": [{"mdr_report_key": "MDR1", "quote": "Alaris 8100 had corroded IUI pins"}],
        }

    labeler_bad = ClusterLabeler(llm_fn=_bad_llm)
    lbl, summ, quotes, by = labeler_bad.label_cluster([ev], ["240.4150"], ["connector", "iui"])
    assert by == "deterministic"
    assert lbl != "Hallucinated LLM Label"
    assert quotes and all(q.verified for q in quotes)

    # ClusterLabeler ACCEPTS LLM output when all quotes verify verbatim
    def _good_llm(_sys: str, _usr: str) -> dict[str, Any]:
        return {
            "label": "IUI Connector Corrosion (240.4150)",
            "summary": "Reports show IUI connector corrosion triggering error 240.4150.",
            "quotes": [
                {"mdr_report_key": "MDR1", "quote": "IUI connector corrosion and error 240.4150"}
            ],
        }

    labeler_good = ClusterLabeler(llm_fn=_good_llm)
    lbl2, _, quotes2, by2 = labeler_good.label_cluster([ev], ["240.4150"], ["connector"])
    assert by2 == "llm"
    assert lbl2 == "IUI Connector Corrosion (240.4150)"
    assert len(quotes2) == 1 and quotes2[0].verified is True


def test_build_failure_clusters_separates_distinct_modes() -> None:
    events: list[MaudeEventRecord] = []
    for i in range(5):
        events.append(
            _make_event(
                f"IUI_{i}",
                dt=date(2022, 1, 1 + i),
                description=(
                    f"Channel {i} failed due to IUI connector pin corrosion and error 240.4150."
                ),
                product_problems=["Connection Problem"],
            )
        )
        events.append(
            _make_event(
                f"LED_{i}",
                dt=date(2022, 2, 1 + i),
                description=(
                    f"Display screen {i} had dim LED backlight making rate display unreadable."
                ),
                product_problems=["Display or Visual Feedback Problem"],
            )
        )
        events.append(
            _make_event(
                f"KEY_{i}",
                dt=date(2022, 3, 1 + i),
                description=(
                    f"Front panel {i} had stuck keypad membrane unresponsive when pressing silence."
                ),
                product_problems=["Key or Button Problem"],
            )
        )

    clusters = build_failure_clusters(events, max_clusters=6)
    assert len(clusters) == 3
    assert sum(c.event_count for c in clusters) == 15
    assert sorted(c.event_count for c in clusters) == [5, 5, 5]

    events_by_key = {e.mdr_report_key: e for e in events}
    for c in clusters:
        assert c.quotes, f"Cluster {c.label} emitted no quotes"
        all_ok, _ = verify_cluster_quotes(c.quotes, events_by_key)
        assert all_ok is True


def test_deterministic_query_parser() -> None:
    parsed = parse_query_to_filters(
        'Alaris K182041 product code FRN "240.4150" IUI connector as of 2022-06-01 without battery',
        settings=Settings(llm_provider="none"),
    )
    assert parsed.k_number == "K182041"
    assert parsed.product_code == "FRN"
    assert parsed.brand_or_oem == "CareFusion"
    assert parsed.as_of_date == date(2022, 6, 1)
    assert "240.4150" in parsed.exact_codes
    assert "IUI" in parsed.exact_codes
    assert any("battery" in t for t in parsed.exclude_terms)


# =============================================================================
# 5. Metrics & Paired Bootstrap CI Tests
# =============================================================================


def test_ranking_metrics_and_paired_bootstrap_ci() -> None:
    ranked = ["d1", "d2", "d3", "d4", "d5"]
    rel = {"d2", "d4"}

    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(5))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert math.isclose(ndcg_at_k(ranked, rel, k=10), expected_dcg / expected_idcg, rel_tol=1e-9)
    assert math.isclose(recall_at_k(ranked, rel, k=2), 0.5, rel_tol=1e-9)
    assert math.isclose(recall_at_k(ranked, rel, k=50), 1.0, rel_tol=1e-9)
    assert math.isclose(mrr(ranked, rel), 0.5, rel_tol=1e-9)

    # Identical score vectors produce zero delta & zero CI
    diff0, lo0, hi0 = paired_bootstrap_ci([0.8, 0.7, 0.9], [0.8, 0.7, 0.9], n_boot=500, seed=42)
    assert (diff0, lo0, hi0) == (0.0, 0.0, 0.0)

    # Consistently higher scores A vs B produce ci_low > 0 and deterministic reproducibility
    a = [0.85, 0.90, 0.80, 0.88, 0.92, 0.84]
    b = [0.60, 0.65, 0.55, 0.62, 0.68, 0.60]
    res1 = paired_bootstrap_ci(a, b, n_boot=2000, seed=42)
    res2 = paired_bootstrap_ci(a, b, n_boot=2000, seed=42)
    assert res1 == res2
    assert res1[0] > 0.20
    assert res1[1] > 0.15
    assert res1[2] > res1[1]


# =============================================================================
# 6. Full End-to-End G0–G4 Evaluation, Negative Gate Tests & CLI Tests
# =============================================================================


def test_full_g0_to_g4_evaluation_and_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "eval_seeded.db"
    repo = _seed_eval_repo(db_file)
    embedder = DeterministicHashEmbedder(dim=384)
    try:
        # Live canary check
        canary_ok, checks = run_g0_live_canary()
        assert canary_ok is True
        assert all(checks.values())

        # Dataset slices & dual tracks
        ds = build_dual_track_dataset(repo, min_positives=5, seed=42)
        assert len(ds.track1_cases) == 3
        assert len(ds.track2_cases) == 3
        assert any("code_queries" in c.slices for c in ds.track2_cases)
        assert any("negation_queries" in c.slices for c in ds.track2_cases)
        assert "code_queries" in tag_query_slices("Alaris 8100 error 240.4150")
        assert "negation_queries" in tag_query_slices("ventilation loss without power outage")

        # Individual gate checks
        g0 = evaluate_g0_zero_leakage(repo)
        g1 = evaluate_g1_dataset_integrity(ds, repo)
        g2 = evaluate_g2_oem_resolution(repo)
        retriever = HybridRetriever(
            repo,
            embedder=embedder,
            reranker=LexicalFallbackReranker(),
        )
        g3, tracks, ablations, rec_mode = evaluate_g3_retrieval_ablation(
            ds, retriever, n_boot=500, seed=42
        )
        g4 = evaluate_g4_span_grounding(repo)

        assert g0.passed is True
        assert g1.passed is True
        assert g1.details["corpus_scope"] == "dev_slice"
        assert g2.passed is True
        assert g2.measured_value == 1.0
        assert g4.passed is True
        assert g4.measured_value == 1.0
        assert set(ablations.keys()) == {
            "bm25",
            "exact_code",
            "dense",
            "bm25_dense",
            "hybrid",
            "hybrid_rerank",
        }
        assert ablations["hybrid"]["ndcg_at_10"] >= 0.90
        assert ablations["hybrid_rerank"]["ndcg_at_10"] >= 0.90
        assert "hybrid_rerank" in g3.details["latency_ms"]
        assert rec_mode in ablations
        assert len(tracks) == 12  # 6 modes x 2 tracks

        # Full runner + persistence + Markdown rendering
        report = run_evaluation(
            repo,
            embedder=embedder,
            reranker=LexicalFallbackReranker(),
            settings=Settings(database_url=f"sqlite:///{db_file}", llm_provider="none"),
            min_positives=5,
            n_boot=500,
            persist=True,
        )
        assert len(report.gates) == 5
        loaded = repo.get_latest_eval_run()
        assert loaded is not None
        assert loaded.run_id == report.run_id

        md = render_eval_markdown(report)
        assert "## Quality Gates (G0–G4)" in md
        assert "## Retrieval Ablation" in md
        assert "## Train (<=2022) vs Test (>=2023) Split Metrics" in md
        assert "## Query Slice Ablation" in md
        assert "## Track 1 (Pre-Recall) vs Track 2 (Box-H9 Blinded) Summary" in md
        assert g3.details["g3_eval_split"] == "test"
        assert g3.details["split_metrics"]["train"]["case_count"] == 1
        assert g3.details["split_metrics"]["test"]["case_count"] == 2
        assert "code_queries" in g3.details["query_slice_details"]
    finally:
        repo.close()

    # CLI test (`run` + `check-gates --latest`)
    cli = CliRunner()
    out_dir = tmp_path / "eval_out"
    res = cli.invoke(
        eval_cli_app,
        [
            "run",
            "--database-url",
            f"sqlite:///{db_file}",
            "--offline-embedder",
            "--n-boot",
            "200",
            "--output-dir",
            str(out_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "eval_report.json").is_file()
    assert (out_dir / "eval_report.md").is_file()

    res_check = cli.invoke(
        eval_cli_app,
        [
            "check-gates",
            "--database-url",
            f"sqlite:///{db_file}",
            "--latest",
            "--no-fail-exit",
        ],
    )
    assert res_check.exit_code == 0
    assert "G0" in res_check.output and "G4" in res_check.output


def test_g0_detects_indexed_leakage_and_g2_detects_oem_mismatch() -> None:
    repo = SQLiteRepository(":memory:")
    try:
        repo.init_schema()
        repo.upsert_510k_records(
            [
                Fda510kRecord(
                    k_number="K182041",
                    applicant="CAREFUSION 303 INC.",
                    canonical_oem="CareFusion",
                    product_code="FRN",
                )
            ]
        )
        leaked_text = "Pump returned under Class I recall Z-2718-2020 per 21 CFR 806."
        assert scan_text_for_leakage(leaked_text)
        repo.upsert_maude_batch(
            [
                _make_bundle(
                    _make_event(
                        "LEAK1",
                        k_number="K182041",
                        canonical_oem="WrongOEM",
                        description=leaked_text,
                        leakage_flagged=False,
                    )
                )
            ]
        )

        g0 = evaluate_g0_zero_leakage(repo)
        assert g0.passed is False
        assert g0.details["indexed_leakage_hits"] == 1

        g2 = evaluate_g2_oem_resolution(repo)
        assert g2.passed is False
        consistency = g2.details["referential_consistency"]
        assert consistency["passed"] is False
        assert consistency["match_rate"] == 0.0
        assert consistency["sample_mismatches"] == [
            {"k_number": "K182041", "maude_oem": "WrongOEM", "fda_510k_oem": "CareFusion"}
        ]
    finally:
        repo.close()


def test_bm25_pruning_conditional_exact_code_and_prose_negation_guard() -> None:
    # 1. BM25 query builder prunes regulatory stopwords, splits slashes, and preserves codes
    long_recall_prose = (
        "1) Error 255-XX-XXX results in inability to edit settings; "
        "device may cause potential patient harm during clinical procedure "
        "due to wireless foot switch connection/interruption issues on model 8100 "
        "with error 240.4150."
    )
    fts_q = _build_fts5_query(long_recall_prose, max_terms=12)
    for stop in ('"device"', '"may"', '"potential"', '"patient"', '"results"', '"issues"'):
        assert stop not in fts_q.lower(), f"Stopword {stop} leaked into FTS query: {fts_q}"
    for kept in ('"255"', '"8100"', '"240.4150"'):
        assert kept in fts_q, f"Expected code token {kept} in FTS query: {fts_q}"

    # Fallback on stopword-only short query still emits valid FTS5 query
    assert _build_fts5_query("device patient issue") != ""

    # 2. Failure-prose negations do not trigger false query exclusions
    assert extract_excluded_terms("The audible alarm may not sound during alarm states") == []
    assert extract_excluded_terms("PC unit will not alarm when not connected to AC mains") == []
    assert extract_excluded_terms("Software error results in no low battery alarm") == []
    assert negation_penalty(
        "The audible alarm may not sound during alarm states",
        "Ventilator alarm did not sound and no audio sound was generated.",
    ) == 0.0

    # 3. Strong code extraction excludes substring-noisy LED / Port 1001 while keeping real codes
    assert "LED" not in extract_strong_device_codes("omni-directional LED visual alarm")
    assert "1001" not in extract_strong_device_codes("Domain Name Server (DNS) Port 1001")
    strong = extract_strong_device_codes("Alaris 8100 IUI error 240.4150 K182041 PRT-00490-001")
    for expected in ("K182041", "240.4150", "PRT-00490-001", "8100", "IUI"):
        assert expected in strong

    # 4. Conditional exact_code in HybridRetriever: zero weight on pure prose queries
    repo = SQLiteRepository(":memory:")
    embedder = DeterministicHashEmbedder(dim=384)
    try:
        repo.init_schema()
        repo.upsert_maude_batch(
            [
                _make_bundle(
                    _make_event(
                        "P1",
                        description="Wireless footswitch lost connection during fluoroscopy.",
                    )
                ),
                _make_bundle(
                    _make_event(
                        "P2",
                        description="Cooling fan failed noisily during morning warmup.",
                    )
                ),
            ]
        )
        backfill_embeddings(repo, embedder)
        retriever = HybridRetriever(repo, embedder=embedder)

        prose_resp = retriever.search(
            SearchFilters(query_text="Wireless footswitch connection interruption fluoroscopy"),
            mode="hybrid",
        )
        assert prose_resp.hits
        assert prose_resp.hits[0].mdr_report_key == "P1"
        assert "exact_code" not in prose_resp.hits[0].channel_scores

        # Slice tagging partitions queries into code_queries vs prose_queries
        assert "prose_queries" in tag_query_slices("Wireless footswitch connection interruption")
        assert "code_queries" not in tag_query_slices("Wireless footswitch connection interruption")
        assert "code_queries" in tag_query_slices("Alaris 8100 error 240.4150")
        assert "prose_queries" not in tag_query_slices("Alaris 8100 error 240.4150")
    finally:
        repo.close()


def test_cross_encoder_reranker_lazy_fallback_and_hybrid_rerank_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = get_reranker(allow_fallback=True)
    assert isinstance(svc, FastEmbedCrossEncoderService)
    assert svc._model is None
    assert not svc.using_fallback

    import fastembed.rerank.cross_encoder as ce_mod

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise OSError("Offline environment: cannot download reranker")

    monkeypatch.setattr(ce_mod, "TextCrossEncoder", _boom)

    scores = svc.rerank(
        "Alaris 8100 error 240.4150",
        [
            "Alaris 8100 IUI connector error 240.4150 failure.",
            "X-ray tube fan emitted noise during warmup.",
        ],
    )
    assert len(scores) == 2
    assert scores[0] > scores[1]
    assert svc.using_fallback

    strict_svc = FastEmbedCrossEncoderService(allow_fallback=False)
    with pytest.raises(RuntimeError, match="Failed to initialize FastEmbed TextCrossEncoder"):
        strict_svc.rerank("query", ["doc"])

    # Verify HybridRetriever mode="hybrid_rerank" applies reranker and respects as_of_date
    class _StubReranker:
        model_name = "stub-ce"

        @property
        def using_fallback(self) -> bool:
            return False

        def rerank(self, query: str, documents: list[str]) -> list[float]:
            return [5.0 if "target-signal" in d else -2.0 for d in documents]

    repo = SQLiteRepository(":memory:")
    embedder = DeterministicHashEmbedder(dim=384)
    try:
        repo.init_schema()
        repo.upsert_watermarks(
            [
                WatermarkRecord(
                    date_received=date(2023, 1, 1),
                    min_mdr_text_key=9000,
                    median_min_key=10000,
                    max_mdr_text_key=11000,
                    sample_count=50,
                )
            ]
        )
        repo.upsert_maude_batch(
            [
                _make_bundle(
                    _make_event(
                        "D_LEX",
                        dt=date(2022, 6, 1),
                        text_key=5000,
                        description="Ventilator battery backup power shutdown ventilator battery.",
                    )
                ),
                _make_bundle(
                    _make_event(
                        "D_TARGET",
                        dt=date(2022, 6, 2),
                        text_key=5100,
                        description="Unit lost backup power target-signal during transport.",
                    )
                ),
                _make_bundle(
                    _make_event(
                        "D_FUTURE",
                        dt=date(2023, 4, 1),
                        text_key=15000,
                        description="Post-cutoff target-signal battery power shutdown.",
                    )
                ),
            ]
        )
        backfill_embeddings(repo, embedder)
        retriever = HybridRetriever(
            repo,
            embedder=embedder,
            reranker=_StubReranker(),
            rerank_top_k=10,
            rerank_ce_weight=2.5,
        )
        resp = retriever.search(
            SearchFilters(
                query_text="ventilator battery backup power shutdown",
                as_of_date=date(2023, 1, 1),
                limit=5,
            ),
            mode="hybrid_rerank",
        )
        keys = [h.mdr_report_key for h in resp.hits]
        assert "D_FUTURE" not in keys
        assert keys[0] == "D_TARGET"
        assert "cross_encoder" in resp.hits[0].channel_scores
        assert "rerank_rrf" in resp.hits[0].channel_scores
        assert resp.retrieval_mode == "hybrid_rerank"
    finally:
        repo.close()


def test_g0_matches_ingestion_leakage():
    from revamp.ingest.leakage import detect_leakage_tokens

    for text in ("FSN", "FSCA", "recalled", "field safety notice", "RES 88071", "21 CFR 806"):
        assert scan_text_for_leakage(text)
        assert detect_leakage_tokens(text)
    assert not scan_text_for_leakage("FSN123")
