"""Deterministic offline unit & integration tests for `revamp.ingest`."""

from __future__ import annotations

import io
import json
import sqlite3
import zipfile
from datetime import date
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from revamp.config import Settings
from revamp.db.factory import create_repository
from revamp.ingest.cli import app as cli_app
from revamp.ingest.entity_resolution import (
    canonicalize_oem_name,
    resolve_oem_for_event,
)
from revamp.ingest.fda_510k import parse_510k_pipe_stream, sync_510k
from revamp.ingest.h9_parser import (
    parse_box_h9,
)
from revamp.ingest.leakage import (
    compute_text_sha256,
    detect_leakage_tokens,
    normalize_text_for_hash,
    select_earliest_clean_description,
)
from revamp.ingest.maude import (
    _group_and_balance_recalls_by_code,
    sync_maude_api_slice,
    sync_maude_bulk,
    transform_maude_event,
)
from revamp.ingest.openfda import get_json, stream_zip_items
from revamp.ingest.pipeline import (
    build_entities_and_aliases_from_repo,
    calibrate_watermarks_from_repo,
    get_ingest_status,
    run_full_pipeline,
    run_sync_recalls,
)
from revamp.ingest.recalls import join_recall_and_enforcement
from revamp.ingest.watermarks import calibrate_watermarks
from revamp.models import Fda510kRecord, MaudeTextRecord, RecallEventRecord, SearchFilters

# ---------------------------------------------------------------------------
# 1. Box H9 parser (all 3 FDA formats + 24-char truncation) & code extractor
# ---------------------------------------------------------------------------


def test_parse_box_h9_all_three_formats_and_truncation() -> None:
    # Format 1: Z-numbers (case & zero-padding normalization)
    z_links = parse_box_h9("z-2718-2020; Z-94-2024", mdr_report_key="MDR1")
    assert [(x.link_type, x.normalized_id) for x in z_links] == [
        ("z_number", "Z-2718-2020"),
        ("z_number", "Z-0094-2024"),
    ]

    # Format 2: FDA RES IDs across variants
    for raw, expected in [
        ("FDA RES 88071", "88071"),
        ("RES #88071", "88071"),
        ("RES 95382", "95382"),
        ("Z-RES-88071", "88071"),
    ]:
        res_links = parse_box_h9(raw, mdr_report_key="MDR2")
        assert len(res_links) == 1, f"Failed on {raw!r}: {res_links}"
        assert res_links[0].link_type == "res_event"
        assert res_links[0].normalized_id == expected

    # Format 3: 21 CFR 806 FEI-date C&R codes (full + 24-char FDA truncation)
    cfr_full = parse_box_h9("3003768277-12/28/2023-01", mdr_report_key="MDR3")
    assert len(cfr_full) == 1
    assert cfr_full[0].link_type == "cfr806_fei_date"
    assert cfr_full[0].fei_number == "3003768277"
    assert cfr_full[0].cr_date == date(2023, 12, 28)

    # 24-char truncation cutting off trailing sequence suffix ("-00" or trailing "-")
    cfr_trunc_suffix = parse_box_h9("3003768277-12/28/2023-", mdr_report_key="MDR4")
    assert len(cfr_trunc_suffix) == 1
    assert cfr_trunc_suffix[0].fei_number == "3003768277"
    assert cfr_trunc_suffix[0].cr_date == date(2023, 12, 28)

    # 24-char truncation cutting off year digits ("C&R 3003768277-12/28/202" = 24 chars)
    cfr_trunc_year = parse_box_h9("C&R 3003768277-12/28/202", mdr_report_key="MDR5")
    assert len(cfr_trunc_year) == 1
    assert cfr_trunc_year[0].link_type == "cfr806_fei_date"
    assert cfr_trunc_year[0].fei_number == "3003768277"
    assert cfr_trunc_year[0].cr_date is None

    # 24-char truncation cutting off before year ("3003768277-12/28/")
    cfr_trunc_date = parse_box_h9("3003768277-12/28/", mdr_report_key="MDR6")
    assert len(cfr_trunc_date) == 1
    assert cfr_trunc_date[0].fei_number == "3003768277"
    assert cfr_trunc_date[0].cr_date is None


# ---------------------------------------------------------------------------
# 2. Earliest clean description selection, leakage detection & dedup hashing
# ---------------------------------------------------------------------------


def test_select_earliest_clean_description_ignores_boilerplate_narrative() -> None:
    texts = [
        MaudeTextRecord(
            mdr_report_key="M1",
            mdr_text_key=100,
            text_type_code="Additional Manufacturer Narrative",
            text_content="Investigation pending per CAPA.",
            text_sha256="h1",
        ),
        MaudeTextRecord(
            mdr_report_key="M1",
            mdr_text_key=250,
            text_type_code="Description of Event or Problem",
            text_content="Alaris pump alarmed 240.4150 and stopped infusing.",
            text_sha256="h2",
        ),
        MaudeTextRecord(
            mdr_report_key="M1",
            mdr_text_key=400,
            text_type_code="Description of Event or Problem",
            text_content="Follow-up report referencing recall Z-2718-2020.",
            text_sha256="h3",
        ),
    ]

    # Must NEVER pick key=100 (Additional Manufacturer Narrative)
    chosen = select_earliest_clean_description(texts)
    assert chosen is not None
    assert chosen.mdr_text_key == 250
    assert "240.4150" in chosen.text_content

    # Respects watermark_key upper bound
    assert select_earliest_clean_description(texts, watermark_key=200) is None
    chosen_at_250 = select_earliest_clean_description(texts, watermark_key=250)
    assert chosen_at_250 is not None
    assert chosen_at_250.mdr_text_key == 250


def test_leakage_detection_and_redaction_hash_normalization() -> None:
    clean = "Infusion pump stopped with error 242.4030 during norepinephrine delivery."
    assert detect_leakage_tokens(clean) == []

    for contaminated in [
        "Device returned under Z-2718-2020.",
        "Linked to FDA RES 88071 investigation.",
        "Reported under 3003768277-12/28/2023-01.",
        "Customer notified via Field Safety Notice and FSCA.",
        "Subject to medical device recall and removal/correction.",
        "Manufacturer initiated a field action for correction and removal.",
    ]:
        hits = detect_leakage_tokens(contaminated)
        assert hits, f"Expected leakage tokens for: {contaminated!r}"

    # (b)(4)/(b)(6) FOIA noise stripped only for hash, keeping verbatim untouched
    v1 = "CareFusion pump (b)(4) stopped   infusing near patient (b)(6)."
    assert normalize_text_for_hash(v1) == "carefusion pump stopped infusing near patient ."
    assert compute_text_sha256("Pump (b)(4) alarmed 240.4150") == compute_text_sha256(
        "  PUMP (b)(6) alarmed 240.4150 "
    )
    assert "(b)(4)" in v1  # verbatim string never mutated


# ---------------------------------------------------------------------------
# 3. Watermark calibration & monotonicity
# ---------------------------------------------------------------------------


def test_watermark_calibration_enforces_monotonicity() -> None:
    date_to_keys = {
        date(2023, 1, 3): [1100, 1150, 1200],
        date(2023, 1, 1): [1000, 1050, 1100],
        # Simulate an out-of-order late-arriving low key on day 2
        date(2023, 1, 2): [900, 1020, 1080],
        date(2023, 1, 4): [1500, 1600, 1700],
    }
    wms = calibrate_watermarks(date_to_keys)
    assert [w.date_received for w in wms] == [
        date(2023, 1, 1),
        date(2023, 1, 2),
        date(2023, 1, 3),
        date(2023, 1, 4),
    ]
    for prev, curr in zip(wms, wms[1:], strict=False):
        assert prev.min_mdr_text_key <= curr.min_mdr_text_key
        assert prev.median_min_key <= curr.median_min_key
        assert prev.max_mdr_text_key <= curr.max_mdr_text_key
    for w in wms:
        assert w.min_mdr_text_key <= w.median_min_key <= w.max_mdr_text_key
    # One text added years later must not lift the limit for the day.
    [only] = calibrate_watermarks({date(2023, 1, 1): [1000, 1010, 9_000_000]})
    assert only.median_min_key == 1010


def test_recall_devices_never_come_from_the_product_code_wide_list() -> None:
    [recall] = join_recall_and_enforcement(
        [
            {
                "product_res_number": "Z-0001-2023",
                "product_code": "FRN",
                "event_date_initiated": "2023-01-01",
                "openfda": {"k_number": ["K182041", "K201120"]},
            }
        ],
        [],
    )
    assert recall.k_numbers == []


# ---------------------------------------------------------------------------
# 4. 510(k) pipe-delimited parsing & OEM canonicalization
# ---------------------------------------------------------------------------


def test_oem_canonicalization_and_k_number_spine() -> None:
    assert canonicalize_oem_name("DRÄGERWERK AG & CO. KGAA") == "DRAEGERWERK"
    assert canonicalize_oem_name("HAMILTON MEDCIAL AG") == "HAMILTON MEDICAL"
    assert canonicalize_oem_name("BAXTER 25212 W. IL. ROUTE 120 ROUND LAKE IL 60073") == "BAXTER"
    assert canonicalize_oem_name("CAREFUSION SD, INC.") == "BECTON DICKINSON"
    assert canonicalize_oem_name("CAREFUSION 303 INC.") == "BECTON DICKINSON"
    assert canonicalize_oem_name("ALARIS MEDICAL SYSTEMS, INC.") == "BECTON DICKINSON"
    assert canonicalize_oem_name("RESPIRONICS, INC.") == "PHILIPS"
    assert canonicalize_oem_name("SMITHS MEDICAL ASD, INC.") == "SMITHS MEDICAL"
    assert canonicalize_oem_name("VENTEC LIFE SYSTEMS, INC.") == "VENTEC LIFE SYSTEMS"
    assert canonicalize_oem_name("REACT HEALTH LLC") == "VENTEC LIFE SYSTEMS"
    assert canonicalize_oem_name("EITAN MEDICAL LTD.") == "EITAN MEDICAL"
    assert canonicalize_oem_name("ZYNO MEDICAL, LLC") == "ZYNO MEDICAL"
    assert canonicalize_oem_name("B. BRAUN MEDICAL INC.") == "B BRAUN"
    assert canonicalize_oem_name("GE MEDICAL SYSTEMS, LLC") == "GE HEALTHCARE"
    assert canonicalize_oem_name("GE HEALTHCARE") == "GE HEALTHCARE"
    assert canonicalize_oem_name("SIEMENS MEDICAL SOLUTIONS USA, INC.") == "SIEMENS HEALTHINEERS"
    assert canonicalize_oem_name("SIEMENS HEALTHINEERS AG") == "SIEMENS HEALTHINEERS"

    # K-number spine resolves cryptic MAUDE firm ("ST PAUL") to SMITHS MEDICAL
    k_lookup = {
        "K170982": Fda510kRecord(
            k_number="K170982",
            applicant="SMITHS MEDICAL ASD, INC.",
            canonical_oem="SMITHS MEDICAL",
            device_name="CADD-SOLIS AMBULATORY INFUSION PUMP",
            product_code="FRN",
        )
    }
    res = resolve_oem_for_event("K170982", "ST PAUL", k_lookup=k_lookup)
    assert res.canonical_oem == "SMITHS MEDICAL"
    assert res.provenance == "fda_510k_k_number"
    assert res.confidence == 1.0
    assert res.alias_record is not None
    assert res.alias_record.alias_norm == "st paul"

    # Without a K-number the reported name is all there is
    res = resolve_oem_for_event("", "RESPIRONICS INC.", k_lookup=k_lookup)
    assert res.canonical_oem == "PHILIPS"
    assert res.provenance == "normalized_manufacturer_name"
    assert res.confidence < 1.0
    assert res.alias_record is not None and res.alias_record.canonical_oem == "PHILIPS"


def test_510k_pipe_stream_latin1_and_unescaped_quotes(tmp_path: Path) -> None:
    header = (
        "KNUMBER|APPLICANT|CONTACT|STREET1|STREET2|CITY|STATE|COUNTRY_CODE|ZIP|"
        "POSTAL_CODE|DATERECEIVED|DECISIONDATE|DECISION|REVIEWADVISECOMM|PRODUCTCODE|"
        "STATEORSUMM|CLASSADVISECOMM|SSPINDICATOR|TYPE|THIRDPARTY|EXPEDITEDREVIEW|DEVICENAME\n"
    )
    row1 = (
        'K182041|CAREFUSION 303, INC.|Jane|10020 Pacific Mesa||San Diego|CA|US|92121||'
        '07/30/2018|11/15/2018|SESE|GH|FRN|Summary|GH||Traditional|N|N|Alaris 8100 3.5" Pump\n'
    )
    # Latin-1 encoded umlaut byte (0xC4 = 'Ä')
    row2_bytes = (
        "K201111|DRÄGERWERK AG & CO. KGAA|Hans|Moislinger Allee||Luebeck||DE||23558|"
        "04/01/2020|08/20/2020|SESE|AN|CBK|Summary|AN||Traditional|N|N|Evita V800\n"
    ).encode("latin-1")

    records = list(
        parse_510k_pipe_stream(
            [header.encode("utf-8"), row1.encode("utf-8"), row2_bytes],
            source_file="pmn96cur.zip:pmn96cur.txt",
        )
    )
    assert len(records) == 2
    assert records[0].k_number == "K182041"
    assert records[0].canonical_oem == "BECTON DICKINSON"
    assert records[0].decision_date == date(2018, 11, 15)
    assert '3.5"' in records[0].device_name
    assert records[1].k_number == "K201111"
    assert records[1].canonical_oem == "DRAEGERWERK"
    assert records[1].product_code == "CBK"

    # Zip-backed sync_510k integration into SQLite repo
    zip_path = tmp_path / "pmn96cur.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("pmn96cur.txt", header.encode("utf-8") + row1.encode("utf-8") + row2_bytes)

    db_path = tmp_path / "revamp.db"
    repo = create_repository(f"sqlite:///{db_path}")
    settings = Settings(database_url=f"sqlite:///{db_path}", data_dir=tmp_path)
    try:
        repo.init_schema()
        stats, lookup = sync_510k(repo=repo, settings=settings, local_zips=[zip_path])
        assert stats["records_written"] == 2
        assert lookup["K182041"].canonical_oem == "BECTON DICKINSON"
        prof = repo.resolve_entity(k_number="K201111")
        assert prof is not None
        assert prof.canonical_oem == "DRAEGERWERK"
    finally:
        repo.close()


# ---------------------------------------------------------------------------
# 5. Recall + enforcement 1:1 join (openfda: {} enrichment)
# ---------------------------------------------------------------------------


def test_recall_enforcement_join_enriches_empty_openfda() -> None:
    k_lookup = {
        "K182041": Fda510kRecord(
            k_number="K182041",
            applicant="CAREFUSION 303, INC.",
            canonical_oem="BECTON DICKINSON",
            device_name="Alaris Pump Module 8100",
            product_code="FRN",
        )
    }
    recall_rows = [
        {
            "res_event_number": "88071",
            "product_res_number": "Z-2718-2020",
            "product_code": "FRN",
            "k_numbers": ["K182041"],
            "firm_fei_number": "3003768277",
            "recalling_firm": "CareFusion 303 Inc",
            "root_cause_description": "Component Design/Selection",
            "event_date_initiated": "2020-07-15",
            "reason_for_recall": "Bezel post crack causing free flow",
        },
        {
            # Secondary fallback join via event_id == res_event_number
            "res_event_number": "95382",
            "product_res_number": "Z-0094-2024",
            "product_code": "CBK",
            "k_numbers": [],
            "firm_fei_number": "1000123456",
            "recalling_firm": "Respironics, Inc.",
            "root_cause_description": "Software design",
            "event_date_initiated": "2024-01-10",
        },
        {
            # Out-of-scope product code (must be filtered out)
            "res_event_number": "99999",
            "product_res_number": "Z-9999-2024",
            "product_code": "ABC",
            "event_date_initiated": "2024-02-01",
        },
    ]
    enforcement_rows = [
        {
            "recall_number": "Z-2718-2020",
            "event_id": "88071",
            "classification": "Class I",
            "recall_initiation_date": "20200715",
            "report_date": "20200819",
            "status": "Terminated",
            "product_description": "Alaris System Pump Module Model 8100",
            "code_info": "All serial numbers",
            "openfda": {},  # Empirical openFDA quirk: 100% empty
        },
        {
            "recall_number": "Z-DIFF-2024",
            "event_id": "95382",
            "classification": "Class II",
            "recall_initiation_date": "20240110",
            "status": "Ongoing",
            "openfda": {},
        },
    ]

    joined = join_recall_and_enforcement(
        recall_rows=recall_rows,
        enforcement_rows=enforcement_rows,
        k_lookup=k_lookup,
        product_codes=("FRN", "CBK", "OWB"),
        min_year=2019,
    )
    assert len(joined) == 2

    r1 = next(r for r in joined if r.recall_number == "Z-2718-2020")
    assert r1.classification == "Class I"
    assert r1.product_code == "FRN"
    assert r1.k_numbers == ["K182041"]
    assert r1.firm_fei_number == "3003768277"
    assert r1.root_cause_description == "Component Design/Selection"
    assert r1.canonical_oem == "BECTON DICKINSON"
    assert r1.recall_initiation_date == date(2020, 7, 15)

    r2 = next(r for r in joined if r.recall_number == "Z-0094-2024")
    assert r2.classification == "Class II"
    assert r2.canonical_oem == "PHILIPS"


# ---------------------------------------------------------------------------
# 6. End-to-end MAUDE transform, dedup, G0 quarantine, bitemporal snapshots,
#    streaming zip ingest, watermarks, entities & CLI smoke test
# ---------------------------------------------------------------------------


def _sample_raw_maude(
    mdr_key: str,
    date_received: str,
    text_key_desc: int,
    desc: str,
    *,
    h9: str = "",
    problems: list[str] | None = None,
    narrative_key: int | None = None,
    k_number: str = "K182041",
    product_code: str = "FRN",
) -> dict[str, object]:
    texts: list[dict[str, str]] = []
    if narrative_key is not None:
        texts.append(
            {
                "mdr_text_key": str(narrative_key),
                "text_type_code": "Additional Manufacturer Narrative",
                "text": "Boilerplate follow-up referencing Z-2718-2020 recall investigation.",
            }
        )
    texts.append(
        {
            "mdr_text_key": str(text_key_desc),
            "text_type_code": "Description of Event or Problem",
            "text": desc,
        }
    )
    return {
        "mdr_report_key": mdr_key,
        "report_number": f"2020-{mdr_key}",
        "date_received": date_received,
        "date_of_event": date_received,
        "event_type": "Malfunction",
        "pma_pmn_number": k_number,
        "removal_correction_number": h9,
        "remedial_action": ["Recall", "Recall"] if h9 else [],
        "date_changed": "20240115" if h9 else "",
        "product_problems": problems or [],
        "device": [
            {
                "device_report_product_code": product_code,
                "manufacturer_d_name": "CAREFUSION 303 INC",
                "brand_name": "Alaris Pump Module",
                "generic_name": "Infusion Pump",
                "model_number": "Z-800WF",
                "catalog_number": "PRT-00490-001",
                "lot_number": "LOT99",
            }
        ],
        "mdr_text": texts,
    }


def test_maude_quarantine_dedup_bitemporal_and_streaming_pipeline(tmp_path: Path) -> None:
    db_path = tmp_path / "test_revamp.db"
    db_url = f"sqlite:///{db_path}"
    settings = Settings(database_url=db_url, data_dir=tmp_path)
    repo = create_repository(db_url)

    k_lookup = {
        "K182041": Fda510kRecord(
            k_number="K182041",
            applicant="CAREFUSION 303, INC.",
            canonical_oem="BECTON DICKINSON",
            device_name="Alaris Pump Module 8100",
            product_code="FRN",
        )
    }

    try:
        repo.init_schema()
        repo.upsert_510k_records(list(k_lookup.values()))

        # Event 1: Clean earliest description, lowest text_key is boilerplate narrative,
        # duplicate product_problems (94.5% openFDA trap), and quarantined Box H9 Z-number.
        raw_clean_h9 = _sample_raw_maude(
            "10001",
            "20200315",
            text_key_desc=5000,
            narrative_key=4000,  # lower key, MUST be ignored for earliest_description
            desc="Pump displayed error 240.4150 on IUI bezel and stopped infusion (b)(4).",
            h9="Z-2718-2020",
            problems=[
                "Pump Stopped",
                "Air in Line",
                "Pump Stopped",
                "Pump Stopped",
                "Air in Line",
            ],
        )
        # Event 2: Leaked description (must be quarantined via leakage_flagged=True)
        raw_leaked = _sample_raw_maude(
            "10002",
            "20200401",
            text_key_desc=6000,
            desc="Device was returned because of medical device recall Z-2718-2020.",
            h9="FDA RES 88071",
        )
        # Event 3: Post-cutoff clean event with 21 CFR 806 Box H9
        raw_post = _sample_raw_maude(
            "10003",
            "20200901",
            text_key_desc=9000,
            desc="Battery LED fault on LVP channel with code 242.4030.",
            h9="3003768277-07/20/2020-01",
        )

        # Write a real bulk zip and stream-ingest via ijson (`sync_maude_bulk`)
        bulk_zip = tmp_path / "device-event-2020.zip"
        with zipfile.ZipFile(bulk_zip, "w") as zf:
            zf.writestr(
                "device-event-0001-of-0001.json",
                json.dumps({"results": [raw_clean_h9, raw_leaked, raw_post]}),
            )

        # Verify ijson streaming helper reads all 3 items
        assert len(list(stream_zip_items(bulk_zip))) == 3

        stats, pairs = sync_maude_bulk(
            repo=repo,
            settings=settings,
            local_zips=[bulk_zip],
            k_lookup=k_lookup,
        )
        assert stats["records_read"] == 3
        assert stats["records_written"] == 3
        assert stats["leakage_flagged"] == 1
        assert len(pairs) == 3

        # G0 Quarantine checks:
        # 1) Leaked event 10002 is NEVER returned by as-of or search queries
        all_clean = repo.get_asof_events(SearchFilters(product_code="FRN"))
        clean_keys = {e.mdr_report_key for e in all_clean}
        assert clean_keys == {"10001", "10003"}

        # 2) Event 10001 selected earliest Description (key=5000), NOT Narrative (key=4000),
        #    stripped duplicates from product_problems, kept quarantined=None on read,
        #    and did NOT leak Z-2718-2020 into extracted_codes or earliest_description.
        ev1 = next(e for e in all_clean if e.mdr_report_key == "10001")
        assert ev1.earliest_text_key == 5000
        assert "240.4150" in ev1.earliest_description
        assert "Z-2718-2020" not in ev1.earliest_description
        assert "Z-2718-2020" not in ev1.extracted_codes
        assert "Z800WF" in ev1.extracted_codes
        assert ev1.product_problems == ["Air in Line", "Pump Stopped"]
        assert ev1.quarantined is None
        assert ev1.canonical_oem == "BECTON DICKINSON"

        # 3) Box H9 attribution links work across all 3 formats via repo helper
        h9_z = repo.get_h9_positives_for_recall(
            res_event_number="", recall_numbers=["Z-2718-2020"]
        )
        assert h9_z == {"10001"}
        h9_res = repo.get_h9_positives_for_recall(res_event_number="88071")
        assert h9_res == {"10002"}
        h9_cfr = repo.get_h9_positives_for_recall(
            res_event_number="",
            firm_fei_number="3003768277",
            initiation_date=date(2020, 7, 15),
        )
        assert h9_cfr == {"10003"}

        # 4) Watermarks + as_of_date temporal cutoff
        wms = calibrate_watermarks_from_repo(repo, product_codes=("FRN",))
        assert len(wms) == 2
        pre_recall = repo.get_asof_events(
            SearchFilters(product_code="FRN", as_of_date=date(2020, 7, 15))
        )
        assert [e.mdr_report_key for e in pre_recall] == ["10001"]

        # 5) Entities & aliases built cleanly
        ent_cnt, alias_cnt = build_entities_and_aliases_from_repo(
            repo, product_codes=("FRN",), k_lookup=k_lookup
        )
        assert ent_cnt == 1
        assert alias_cnt >= 1
        top_ents = repo.list_top_entities(product_code="FRN")
        assert top_ents[0]["k_number"] == "K182041"
        assert top_ents[0]["mdr_count"] == 2

        # 6) Bi-temporal snapshot preservation on openFDA mutation + idempotency on replay
        mutated = _sample_raw_maude(
            "10001",
            "20200315",
            text_key_desc=5000,
            narrative_key=4000,
            desc="Pump displayed error 240.4150 on IUI bezel and stopped infusion (b)(4).",
            h9="Z-2718-2020; FDA RES 88071",  # mutated Box H9 on later openFDA dump
            problems=["Pump Stopped", "Air in Line"],
        )
        bundle_mut = transform_maude_event(mutated, k_lookup=k_lookup)
        assert bundle_mut is not None
        repo.upsert_maude_batch([bundle_mut])
        # Replay identical payload — must remain idempotent
        repo.upsert_maude_batch([bundle_mut])

        with sqlite3.connect(db_path) as conn:
            snap_count = conn.execute(
                "SELECT COUNT(*) FROM maude_raw_snapshots WHERE mdr_report_key = '10001'"
            ).fetchone()[0]
        assert snap_count == 2  # Original + mutated snapshot preserved without overwrite

        # 7) Status summary & CLI verification
        status = get_ingest_status(repo, settings)
        assert status["clean_mdr_events_by_product_code"]["FRN"] == 2
    finally:
        repo.close()

    runner = CliRunner()
    help_res = runner.invoke(cli_app, ["--help"])
    assert help_res.exit_code == 0
    for cmd in ("sync-510k", "sync-recalls", "sync-maude", "sync-all", "status"):
        assert cmd in help_res.output

    status_res = runner.invoke(
        cli_app,
        ["status", "--database-url", db_url, "--data-dir", str(tmp_path)],
    )
    assert status_res.exit_code == 0
    payload = json.loads(status_res.output)
    assert payload["backend"] == "sqlite"
    assert payload["clean_mdr_events_total"] == 2


def test_transform_maude_event_order_preserving_problem_dedup() -> None:
    raw = _sample_raw_maude(
        "20001",
        "20230510",
        text_key_desc=7001,
        desc="Alarm 240.4150 triggered.",
        problems=["Overinfusion", "Battery Issue", "Overinfusion", "Overinfusion", ""],
    )
    bundle = transform_maude_event(raw)
    assert bundle is not None
    assert bundle.event.product_problems == ["Overinfusion", "Battery Issue"]


@pytest.mark.parametrize(
    ("raw_val", "expected_empty"),
    [
        (None, True),
        ("", True),
        ("   ", True),
        ("N/A", True),
    ],
)
def test_parse_box_h9_empty_or_non_matching(raw_val: str | None, expected_empty: bool) -> None:
    assert (len(parse_box_h9(raw_val)) == 0) is expected_empty


def test_openfda_product_wide_k_numbers_never_contaminate_recall_or_maude() -> None:
    recalls = join_recall_and_enforcement(
        recall_rows=[
            {
                "res_event_number": "99835",
                "product_res_number": "Z-0122-2027",
                "product_code": "CBK",
                "k_numbers": ["K162877"],
                "openfda": {"k_number": ["K781161", "K999999", "K000001"]},
                "recalling_firm": "Ventec Life Systems",
                "event_date_initiated": "2025-09-17",
            }
        ],
        enforcement_rows=[
            {
                "recall_number": "Z-0122-2027",
                "event_id": "99835",
                "classification": "Class I",
                "recall_initiation_date": "20250917",
                "openfda": {},
            }
        ],
    )
    assert len(recalls) == 1
    assert recalls[0].k_numbers == ["K162877"]

    raw_maude = _sample_raw_maude(
        "30001",
        "20250110",
        k_number="",
        text_key_desc=9001,
        desc="Flow sensor error.",
    )
    raw_maude["device"][0]["openfda"] = {"k_number": ["K781161", "K999999"]}
    bundle = transform_maude_event(raw_maude)
    assert bundle is not None
    assert bundle.event.pma_pmn_number == ""


def test_parse_box_h9_bare_res_event_id() -> None:
    links = parse_box_h9("88071", mdr_report_key="MDR_BARE_RES")
    assert len(links) == 1
    assert links[0].link_type == "res_event"
    assert links[0].normalized_id == "88071"

    # 4-digit years or 7+ digit FEIs alone must NOT be misparsed as bare RES IDs
    assert parse_box_h9("2024", mdr_report_key="MDR_YR") == []
    assert parse_box_h9("3003768277", mdr_report_key="MDR_FEI") == []


def test_sync_maude_api_slice_balances_codes_train_test_h9_and_prerecall(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "slice_test.db"
    repo = create_repository(f"sqlite:///{db_path}")
    settings = Settings(database_url=f"sqlite:///{db_path}", data_dir=tmp_path)

    recalls = [
        # FRN: train (2021) + test (2024)
        RecallEventRecord(
            res_event_number="88071",
            recall_number="Z-2718-2021",
            classification="Class I",
            product_code="FRN",
            k_numbers=["K182041"],
            canonical_oem="BECTON DICKINSON",
            reason_for_recall="Bezel crack error 240.4150",
            recall_initiation_date=date(2021, 7, 15),
        ),
        RecallEventRecord(
            res_event_number="95382",
            recall_number="Z-0094-2024",
            classification="Class I",
            product_code="FRN",
            k_numbers=["K182041"],
            canonical_oem="BECTON DICKINSON",
            reason_for_recall="Battery power fault 248.9110",
            recall_initiation_date=date(2024, 3, 20),
        ),
        # CBK: train (2022) + test (2023)
        RecallEventRecord(
            res_event_number="91204",
            recall_number="Z-0412-2022",
            classification="Class I",
            product_code="CBK",
            k_numbers=["K193055"],
            canonical_oem="MEDTRONIC",
            reason_for_recall="Expiratory flow drift 242.4030",
            recall_initiation_date=date(2022, 6, 10),
        ),
        RecallEventRecord(
            res_event_number="93501",
            recall_number="Z-0901-2023",
            classification="Class II",
            product_code="CBK",
            k_numbers=["K193055"],
            canonical_oem="MEDTRONIC",
            reason_for_recall="Ventilator alarm silence bug",
            recall_initiation_date=date(2023, 11, 5),
        ),
        # OWB: train (2020) + test (2025)
        RecallEventRecord(
            res_event_number="86400",
            recall_number="Z-1100-2020",
            classification="Class II",
            product_code="OWB",
            k_numbers=["K201120"],
            canonical_oem="PHILIPS",
            reason_for_recall="Fluoroscopy detector freeze 315.8820",
            recall_initiation_date=date(2020, 9, 1),
        ),
        RecallEventRecord(
            res_event_number="97100",
            recall_number="Z-2200-2025",
            classification="Class II",
            product_code="OWB",
            k_numbers=["K201120"],
            canonical_oem="PHILIPS",
            reason_for_recall="X-ray gantry thermal shutdown",
            recall_initiation_date=date(2025, 2, 15),
        ),
    ]

    # Verify grouping explicitly interleaves train (2020-2022) and test (2023-2025)
    grouped = _group_and_balance_recalls_by_code(recalls, ("FRN", "CBK", "OWB"))
    for pc in ("FRN", "CBK", "OWB"):
        assert [g.split for g in grouped[pc]] == ["train", "test"]

    captured_queries: list[str] = []
    seq = {"n": 0}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        search = request.url.params.get("search", "")
        captured_queries.append(search)

        pc = "FRN"
        for candidate in ("FRN", "CBK", "OWB"):
            if f"product_code:{candidate}" in search:
                pc = candidate
                break

        k_map = {"FRN": "K182041", "CBK": "K193055", "OWB": "K201120"}
        k_num = k_map[pc]

        results: list[dict[str, object]] = []
        # Return 2 synthetic clean MDRs per matching query
        for _ in range(2):
            seq["n"] += 1
            idx = seq["n"]
            h9_val = ""
            dt_str = "20210401"
            if '"Z-2718-2021"' in search:
                h9_val = "Z-2718-2021"
                dt_str = "20210501"
            elif '"88071"' in search:
                h9_val = "FDA RES 88071"
                dt_str = "20210515"
            elif '"Z-0094-2024"' in search:
                h9_val = "Z-0094-2024"
                dt_str = "20240110"
            elif '"95382"' in search:
                h9_val = "95382"
                dt_str = "20240201"
            elif '"Z-0412-2022"' in search:
                h9_val = "Z-0412-2022"
                dt_str = "20220401"
            elif '"91204"' in search:
                h9_val = "RES 91204"
                dt_str = "20220410"
            elif '"Z-0901-2023"' in search:
                h9_val = "Z-0901-2023"
                dt_str = "20230901"
            elif '"93501"' in search:
                h9_val = "93501"
                dt_str = "20230915"
            elif '"Z-1100-2020"' in search:
                h9_val = "Z-1100-2020"
                dt_str = "20200701"
            elif '"86400"' in search:
                h9_val = "FDA RES 86400"
                dt_str = "20200715"
            elif '"Z-2200-2025"' in search:
                h9_val = "Z-2200-2025"
                dt_str = "20241201"
            elif '"97100"' in search:
                h9_val = "97100"
                dt_str = "20241215"
            results.append(
                _sample_raw_maude(
                    f"SLICE-{idx}",
                    dt_str,
                    text_key_desc=20_000 + idx,
                    desc=f"Device {pc} malfunction code 240.4150 event #{idx}.",
                    h9=h9_val,
                    k_number=k_num,
                    product_code=pc,
                )
            )
        return httpx.Response(200, json={"results": results})

    try:
        repo.init_schema()
        repo.upsert_recall_events(recalls)
        with httpx.Client(transport=httpx.MockTransport(_mock_handler)) as mock_client:
            stats, _ = sync_maude_api_slice(
                repo=repo,
                settings=settings,
                product_codes=("FRN", "CBK", "OWB"),
                recalls=recalls,
                max_per_slice=20,
                max_total=90,
                client=mock_client,
            )

        # Balanced across FRN, CBK, OWB
        assert stats["per_product_code"]["FRN"] > 0
        assert stats["per_product_code"]["CBK"] > 0
        assert stats["per_product_code"]["OWB"] > 0
        assert stats["recall_groups_by_split"]["train"] == 3
        assert stats["recall_groups_by_split"]["test"] == 3
        assert stats["h9_matched_groups"] == 6

        # Both Z-number AND FDA RES ID Box-H9 queries were issued
        assert any('removal_correction_number:"Z-2718-2021"' in q for q in captured_queries)
        assert any('removal_correction_number:"88071"' in q for q in captured_queries)
        assert any('removal_correction_number:"Z-0094-2024"' in q for q in captured_queries)
        assert any('removal_correction_number:"95382"' in q for q in captured_queries)

        # Pre-recall window queries (`init-365d TO init-1d`) were issued for train AND test
        assert any("date_received:[20200715 TO 20210714]" in q for q in captured_queries)
        assert any("date_received:[20230321 TO 20240319]" in q for q in captured_queries)

        # Same-device (`pma_pmn_number`) distractor queries were issued
        assert any("pma_pmn_number:K182041" in q for q in captured_queries)
        assert any("pma_pmn_number:K193055" in q for q in captured_queries)
        assert any("pma_pmn_number:K201120" in q for q in captured_queries)

        # Repo stored both Z-number and RES-ID Box H9 attribution links
        assert len(repo.get_h9_positives_for_recall("88071", ["Z-2718-2021"])) >= 2
        assert len(repo.get_h9_positives_for_recall("95382", ["Z-0094-2024"])) >= 2
    finally:
        repo.close()


def test_export_top_dossiers_and_seed_ci_eval_db(tmp_path: Path) -> None:
    import importlib.util

    def _load_script(rel_path: str, mod_name: str):
        script_path = Path(__file__).resolve().parents[1] / rel_path
        spec = importlib.util.spec_from_file_location(mod_name, script_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    seed_mod = _load_script("scripts/seed_ci_eval_db.py", "seed_ci_eval_db")
    export_mod = _load_script("scripts/export_top_dossiers.py", "export_top_dossiers")

    db_path = tmp_path / "ci_seed.db"
    summary = seed_mod.seed_ci_eval_db(db_path)
    assert summary["recalls"] == 5
    assert summary["mdr_events"] == 100
    assert summary["entities"] == 3

    out_dir = tmp_path / "dossiers"
    exported = export_mod.export_top_dossiers(
        database_url=f"sqlite:///{db_path}",
        output_dir=out_dir,
        product_codes=("FRN", "CBK", "OWB"),
        limit=3,
        skip_pdf=True,
    )
    assert len(exported) == 3
    assert {item["product_code"] for item in exported} == {"FRN", "CBK", "OWB"}
    for item in exported:
        assert Path(item["markdown_path"]).is_file()
        assert Path(item["html_path"]).is_file()
        assert item["markdown_bytes"] > 200
        assert item["html_bytes"] > 500
    assert (out_dir / "index.json").is_file()


def test_openfda_key_comes_from_settings_and_never_reaches_an_error(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("OPENFDA_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("OPENFDA_API_KEY=not-a-real-key\n")
    settings = Settings(_env_file=env_file)
    assert "not-a-real-key" not in repr(settings)

    seen: list[str | None] = []
    status = 200

    def _answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.params.get("api_key"))
        return httpx.Response(status, json={"results": []})

    with httpx.Client(transport=httpx.MockTransport(_answer)) as client:
        url = "https://api.fda.gov/device/event.json"
        assert get_json(client, settings, url) == {"results": []}
        assert get_json(client, Settings(_env_file=None), url) == {"results": []}
        assert seen == ["not-a-real-key", None]
        status = 404
        assert get_json(client, settings, url) is None
        status = 403
        with pytest.raises(RuntimeError, match="403.*OPENFDA_API_KEY") as error:
            get_json(client, settings, url)
        assert "not-a-real-key" not in str(error.value)
        # An outage must not look like "no reports".
        status = 503
        with pytest.raises(RuntimeError, match="503"):
            get_json(client, settings, url, max_retries=1)


def _fake_fda(request: httpx.Request) -> httpx.Response:
    """Answer the 510(k), recall, enforcement and event requests of one small full load."""
    url = str(request.url)
    if "premarket" in url:
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w") as archive:
            archive.writestr(
                "pmn.txt",
                "KNUMBER|APPLICANT|PRODUCTCODE|DEVICENAME\n"
                "K182041|CAREFUSION 303, INC.|FRN|Alaris Pump\n",
            )
        return httpx.Response(200, content=packed.getvalue())
    if "device/recall" in url:
        rows = [
            {
                "product_res_number": "Z-2718-2021",
                "res_event_number": "88071",
                "product_code": "FRN",
                "k_numbers": ["K182041"],
                "event_date_initiated": "2021-07-15",
                "recalling_firm": "CareFusion",
                "reason_for_recall": "Pump stops.",
            }
        ]
        wanted = "product_code:FRN" in request.url.params["search"]
        return httpx.Response(200, json={"results": rows if wanted else []})
    if "device/enforcement" in url:
        return httpx.Response(404, json={})
    raw = _sample_raw_maude(
        "501", "20210401", text_key_desc=900, desc="Pump stopped.", h9="Z-2718-2021"
    )
    return httpx.Response(200, json={"results": [raw]})


def test_full_load_records_every_step_and_can_be_repeated(tmp_path: Path) -> None:
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'full.db'}", data_dir=tmp_path)
    repo = create_repository(settings=settings)
    try:
        with httpx.Client(transport=httpx.MockTransport(_fake_fda)) as client:
            first = run_full_pipeline(repo, settings, client=client)
            again = run_full_pipeline(repo, settings, skip_510k=True, client=client)
        assert first["fda_510k"]["records_written"] == 5  # the same clearance in five files
        assert first["recalls"]["records_written"] == 1
        assert first["maude"]["records_written"] == 1
        assert first["records_written"] == 7
        assert again["fda_510k"]["skipped"] and again["records_written"] == 2
        assert again["maude"]["entities_written"] == 1

        event = repo.fetch_events_by_keys(["501"])["501"]
        assert event.canonical_oem == "BECTON DICKINSON"  # through the clearance
        assert repo.get_h9_positives_for_recall("88071", ["Z-2718-2021"]) == {"501"}
        with sqlite3.connect(tmp_path / "full.db") as conn:
            runs = conn.execute(
                "SELECT source, status, COUNT(*) FROM ingest_runs GROUP BY source, status"
            ).fetchall()
        assert set(runs) == {
            ("fda_510k", "completed", 1),
            ("fda_recalls:api-slice", "completed", 2),
            ("fda_maude:api-slice", "completed", 2),
            ("pipeline:api-slice", "completed", 2),
        }
    finally:
        repo.close()


def test_a_failed_load_is_recorded_as_failed(tmp_path: Path) -> None:
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'failed.db'}", data_dir=tmp_path)
    repo = create_repository(settings=settings)
    try:
        refused = httpx.MockTransport(lambda _: httpx.Response(400, json={}))
        with httpx.Client(transport=refused) as client, pytest.raises(RuntimeError, match="400"):
            run_sync_recalls(repo, settings, client=client)
        with sqlite3.connect(tmp_path / "failed.db") as conn:
            [(status, metadata)] = conn.execute("SELECT status, metadata_json FROM ingest_runs")
        assert status == "failed" and "400" in metadata
    finally:
        repo.close()


def test_status_never_prints_the_database_password(tmp_path: Path) -> None:
    repo = create_repository(f"sqlite:///{tmp_path / 'status.db'}")
    try:
        settings = Settings(database_url="postgresql://revamp:hunter2@db/revamp")
        assert "hunter2" not in json.dumps(get_ingest_status(repo, settings), default=str)
    finally:
        repo.close()
