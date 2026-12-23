#!/usr/bin/env python3
"""Seed a deterministic offline SQLite database for CI `revamp-eval check-gates` checks.

Creates realistic 510(k) clearances, Class I/II recalls across `FRN`, `CBK`, and `OWB`
(both train `<=2022` and test `>=2023`), monotonic `mdr_text_key` watermarks, clean MAUDE
events with exact hardware error/SKU codes + Box H9 attribution links, resolved entities,
and deterministic embeddings so `revamp-eval check-gates --offline-embedder` runs in CI
without live openFDA network access or checked-in binary databases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

from revamp.config import Settings
from revamp.db.factory import create_repository
from revamp.ingest.h9_parser import extract_clean_code_tokens
from revamp.ingest.pipeline import (
    build_entities_and_aliases_from_repo,
    calibrate_watermarks_from_repo,
)
from revamp.models import (
    BoxH9LinkRecord,
    Fda510kRecord,
    MaudeEventRecord,
    MaudeIngestBundle,
    QuarantinedMaudeMetadata,
    RecallEventRecord,
)
from revamp.retrieval.embeddings import DeterministicHashEmbedder, backfill_embeddings

# Raw MAUDE spellings that differ from the canonical OEM, so an identity resolver fails G2.
_RAW_MANUFACTURERS = {
    "K182041": "CAREFUSION SD",
    "K193055": "COVIDIEN",
    "K201120": "PHILIPS MEDICAL SYSTEMS NEDERLAND B.V.",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seed_ci_eval_db(
    db_path: Path | None = None,
    *,
    database_url: str | None = None,
) -> dict[str, int]:
    """Populate a deterministic offline database (SQLite or ParadeDB) for CI gate checks."""
    resolved_url = database_url
    if not resolved_url:
        target_path = db_path or Path("/tmp/revamp_ci_eval.db")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.exists():
            target_path.unlink()
        resolved_url = f"sqlite:///{target_path}"

    settings = Settings(database_url=resolved_url)
    repo = create_repository(database_url=resolved_url, settings=settings)
    try:
        repo.init_schema()

        clearances = [
            Fda510kRecord(
                k_number="K182041",
                applicant="CAREFUSION 303, INC.",
                canonical_oem="BECTON DICKINSON",
                device_name="Alaris Pump Module 8100",
                product_code="FRN",
                decision_date=date(2018, 9, 10),
            ),
            Fda510kRecord(
                k_number="K193055",
                applicant="MEDTRONIC PURITAN BENNETT",
                canonical_oem="MEDTRONIC",
                device_name="Puritan Bennett 980 Ventilator",
                product_code="CBK",
                decision_date=date(2019, 4, 22),
            ),
            Fda510kRecord(
                k_number="K201120",
                applicant="PHILIPS MEDICAL SYSTEMS",
                canonical_oem="PHILIPS",
                device_name="Azurion Fluoroscopy System",
                product_code="OWB",
                decision_date=date(2020, 2, 14),
            ),
        ]
        repo.upsert_510k_records(clearances)
        k_lookup = {rec.k_number: rec for rec in clearances}

        # 5 recalls spanning train (<=2022) and test (>=2023) across FRN, CBK, OWB
        # Each recall has 3 terse error-code/SKU positives (exact_code strong) and 3
        # clinical-prose positives (BM25/dense strong), plus realistic distractors.
        recall_specs = [
            {
                "res": "88071",
                "z": "Z-2718-2021",
                "cls": "Class I",
                "pc": "FRN",
                "k": "K182041",
                "oem": "BECTON DICKINSON",
                "brand": "Alaris",
                "model": "8100",
                "init": date(2021, 9, 15),
                "sku": "PRT-00490-001",
                "reason": (
                    "Bezel post fracture causing interrupted norepinephrine infusion "
                    "with code 240.4150 on assembly PRT-00490-001."
                ),
                "code_pos": [
                    "Bench log 240.4150 assembly PRT-00490-001.",
                    "Service code 240.4150 on PRT-00490-001.",
                    "Ticket 240.4150 part PRT-00490-001.",
                ],
                "prose_pos": [
                    "Bezel post fracture caused interrupted norepinephrine infusion in ICU.",
                    "Interrupted norepinephrine infusion due to cracked bezel post fracture.",
                    "Bezel post fracture halted norepinephrine infusion during critical therapy.",
                ],
                "neg_templates": [
                    "Routine bezel cleaning during infusion setup completed normally.",
                    "Scheduled infusion inspection found minor label wear on casing.",
                    "Norepinephrine tubing primed normally before power cord inspection.",
                    "Power cord outer jacket nicked during hallway cart transport.",
                    "Keypad membrane adhesive peeling after routine disinfectant wipe.",
                    "Pole clamp thumbscrew stripped during bed mounting setup.",
                    "Battery runtime shorter than expected after five years of service.",
                    "Display backlight slightly dim in bright operating room lighting.",
                    "Handle rubber grip worn from standard hospital sterilization.",
                    "Rear speaker volume lower than nominal during self check.",
                    "Barcode scanner lens smudged causing slow clinician login.",
                    "AC inlet retaining clip bent during biomedical bench inspection.",
                    "Nurse call cable connector loose at wall jack interface.",
                    "Outer plastic housing scuffed after accidental drop from IV pole.",
                ],
            },
            {
                "res": "91204",
                "z": "Z-0412-2022",
                "cls": "Class I",
                "pc": "CBK",
                "k": "K193055",
                "oem": "MEDTRONIC",
                "brand": "Puritan Bennett 980",
                "model": "PB980",
                "init": date(2022, 10, 10),
                "sku": "VLV-980-002",
                "reason": (
                    "Expiratory flow drift forcing safety valve open with code 242.4030 "
                    "on component VLV-980-002."
                ),
                "code_pos": [
                    "Diagnostic 242.4030 component VLV-980-002.",
                    "Log entry 242.4030 spare VLV-980-002.",
                    "Alert 242.4030 module VLV-980-002.",
                ],
                "prose_pos": [
                    "Expiratory flow drift forced safety valve open during ventilation.",
                    "Safety valve open event followed sudden expiratory flow drift.",
                    "Expiratory flow drift triggered safety valve open in ICU bay.",
                ],
                "neg_templates": [
                    "Routine expiratory filter swap during preventive maintenance.",
                    "Safety check verified valve housing clean during inspection.",
                    "Flow calibration verified within tolerance after cart transport.",
                    "Caster wheel lock stiff while rolling ventilator between ICU bays.",
                    "Touchscreen stand tilt knob loosened during cleaning routine.",
                    "Humidifier bracket screw missing from accessory rail kit.",
                    "External air hose quick disconnect o-ring showed surface wear.",
                    "Backup battery indicator LED stayed amber after storage period.",
                    "Side filter cover clip cracked during preventive filter swap.",
                    "Touchscreen protective film bubbling near bottom corner bezel.",
                    "Oxygen wall regulator gauge needle slightly off zero when disconnected.",
                    "Cart storage basket latch bent during elevator transport.",
                    "Power switch guard hinge loose during routine biomed check.",
                    "Monitor arm cable tie broken during room turnover cleaning.",
                ],
            },
            {
                "res": "94115",
                "z": "Z-1188-2023",
                "cls": "Class II",
                "pc": "OWB",
                "k": "K201120",
                "oem": "PHILIPS",
                "brand": "Azurion",
                "model": "AZ7",
                "init": date(2023, 8, 20),
                "sku": "DET-700-014",
                "reason": (
                    "Flat-panel thermal shutdown producing live fluoroscopy freeze "
                    "with code 315.8820 on board DET-700-014."
                ),
                "code_pos": [
                    "Diagnostic 315.8820 board DET-700-014.",
                    "Error 315.8820 spare DET-700-014.",
                    "Log 315.8820 module DET-700-014.",
                ],
                "prose_pos": [
                    "Flat-panel thermal shutdown caused live fluoroscopy freeze mid-case.",
                    "Live fluoroscopy freeze occurred after flat-panel thermal shutdown.",
                    "Flat-panel thermal shutdown produced live fluoroscopy freeze in cath lab.",
                ],
                "neg_templates": [
                    "Routine fluoroscopy room checkout showed loose cable clip.",
                    "Flat-panel exterior bumper scuffed during patient table transfer.",
                    "Thermal printer paper jammed during post-case report printout.",
                    "Tabletop mattress Velcro strap frayed along foot end edge.",
                    "Footswitch pedal rubber pad peeled off during cath lab setup.",
                    "Ceiling suspension cable sleeve scuffed near track bumper.",
                    "Control room intercom button sticky during morning boot check.",
                    "Lead skirt curtain snap button detached from table side rail.",
                    "Operator keyboard wrist rest foam compressed from daily use.",
                    "Exam room monitor bezel dust cover clip loose on boom arm.",
                    "Patient handgrip strap buckle cracked during positioning.",
                    "Table height scale sticker faded near lower column base.",
                    "Mouse scroll wheel skipping lines on review workstation.",
                    "Accessory IV pole clamp knob scuffed during room transfer.",
                ],
            },
            {
                "res": "95802",
                "z": "Z-2209-2024",
                "cls": "Class I",
                "pc": "FRN",
                "k": "K182041",
                "oem": "BECTON DICKINSON",
                "brand": "Alaris",
                "model": "8100",
                "init": date(2024, 6, 12),
                "sku": "PSU-810-009",
                "reason": (
                    "Capacitor short causing sudden blackout loss of mains supply "
                    "with code 248.9110 on unit PSU-810-009."
                ),
                "code_pos": [
                    "Service 248.9110 unit PSU-810-009.",
                    "Code 248.9110 board PSU-810-009.",
                    "Log 248.9110 part PSU-810-009.",
                ],
                "prose_pos": [
                    "Capacitor short caused sudden blackout loss of mains supply.",
                    "Sudden blackout loss of mains supply followed capacitor short.",
                    "Capacitor short led to sudden blackout loss of mains supply.",
                ],
                "neg_templates": [
                    "Mains cord wrap hook cracked during supply cart transfer.",
                    "Routine supply inspection noted smudged barcode on enclosure.",
                    "Short cosmetic scratch observed on rear chassis door.",
                    "Rubber feet missing from underside of pump chassis after bench service.",
                    "Serial number label partially smudged on rear enclosure panel.",
                    "Plastic door latch spring tension slightly stiff during tubing load.",
                    "Hospital asset tag peeling off side housing after washdown.",
                    "Nurse call port dust plug lost in emergency department.",
                    "Carrying handle screw slightly loose during annual inspection.",
                    "Keypad backlight color warmer than neighboring module.",
                    "Power cord wrap hook cracked during transit on supply cart.",
                    "Pole clamp pad slightly worn after multi-year ICU deployment.",
                    "Battery door thumbscrew missing washer during swap.",
                    "External barcode reader coiled cord stretched from heavy use.",
                ],
            },
            {
                "res": "96410",
                "z": "Z-3105-2025",
                "cls": "Class I",
                "pc": "CBK",
                "k": "K193055",
                "oem": "MEDTRONIC",
                "brand": "Puritan Bennett 980",
                "model": "PB980",
                "init": date(2025, 2, 18),
                "sku": "BWR-980-011",
                "reason": (
                    "Blower impeller seizure halting tidal volume delivery "
                    "with code 512.7740 on module BWR-980-011."
                ),
                "code_pos": [
                    "Fault 512.7740 module BWR-980-011.",
                    "Code 512.7740 assembly BWR-980-011.",
                    "Log 512.7740 part BWR-980-011.",
                ],
                "prose_pos": [
                    "Blower impeller seizure halted tidal volume delivery in ICU.",
                    "Tidal volume delivery halted after sudden blower impeller seizure.",
                    "Blower impeller seizure stopped tidal volume delivery during ventilation.",
                ],
                "neg_templates": [
                    "Tidal circuit tubing holder clip cracked during bed move.",
                    "Routine delivery inspection found bent basket bracket.",
                    "Volume knob rubber cap worn after hospital cleaning cycle.",
                    "Cart handle paint chipped near oxygen cylinder cradle.",
                    "Display swivel friction nut loosened after transport.",
                    "Air intake filter door latch squeaked during service check.",
                    "Side rail hook screw missing from accessory kit.",
                    "External Ethernet port dust cover detached during cleaning.",
                    "Rolling stand caster bumper scuffed in corridor.",
                    "Power cord Velcro tie frayed after daily rounds.",
                    "Monitor bezel corner sticker peeling off frame.",
                    "Battery compartment door hinge stiff during swap.",
                    "Humidifier wire guide clip snapped during setup.",
                    "Rear nameplate barcode scratched during transit.",
                ],
            },
        ]

        recalls: list[RecallEventRecord] = []
        bundles: list[MaudeIngestBundle] = []
        mdr_seq = 1
        text_key_seq = 10_000

        for spec in recall_specs:
            init_dt: date = spec["init"]  # type: ignore[assignment]
            recalls.append(
                RecallEventRecord(
                    res_event_number=str(spec["res"]),
                    recall_number=str(spec["z"]),
                    classification=str(spec["cls"]),
                    product_code=str(spec["pc"]),
                    k_numbers=[str(spec["k"])],
                    firm_fei_number="3003768277",
                    recalling_firm=str(spec["oem"]),
                    canonical_oem=str(spec["oem"]),
                    reason_for_recall=str(spec["reason"]),
                    root_cause_description="Component Design/Selection",
                    event_date_initiated=init_dt,
                    recall_initiation_date=init_dt,
                    report_date=init_dt + timedelta(days=20),
                    status="Terminated",
                    product_description=f"{spec['brand']} {spec['model']}",
                )
            )

            pos_items: list[tuple[str, bool]] = [
                (desc, True) for desc in spec["code_pos"]  # type: ignore[union-attr]
            ] + [
                (desc, False) for desc in spec["prose_pos"]  # type: ignore[union-attr]
            ]

            # Positives received BEFORE recall initiation (eligible for BOTH Track 1 & Track 2)
            for idx, (desc, has_code) in enumerate(pos_items):
                dt = init_dt - timedelta(days=120 - idx * 15)
                key = f"CI-MDR-{mdr_seq:05d}"
                mdr_seq += 1
                text_key_seq += 50
                cat_num = str(spec["sku"]) if has_code else ""
                codes = extract_clean_code_tokens(
                    desc,
                    str(spec["model"]),
                    cat_num,
                    str(spec["k"]),
                )
                ev = MaudeEventRecord(
                    mdr_report_key=key,
                    report_number=f"RPT-{key}",
                    date_received=dt,
                    date_of_event=dt - timedelta(days=2),
                    event_type="Malfunction",
                    product_code=str(spec["pc"]),
                    pma_pmn_number=str(spec["k"]),
                    raw_manufacturer=_RAW_MANUFACTURERS[str(spec["k"])],
                    canonical_oem=str(spec["oem"]),
                    brand_name=str(spec["brand"]),
                    model_number=str(spec["model"]),
                    catalog_number=cat_num,
                    earliest_text_key=text_key_seq,
                    earliest_description=desc,
                    earliest_description_sha256=_sha(desc),
                    extracted_codes=codes,
                    product_problems=["Device Operates Differently Than Expected"],
                    leakage_flagged=False,
                    content_sha256=_sha(f"{key}:{desc}"),
                    quarantined=QuarantinedMaudeMetadata(
                        removal_correction_number=str(spec["z"]),
                        remedial_action=["Recall"],
                        date_changed=init_dt + timedelta(days=30),
                    ),
                )
                links = [
                    BoxH9LinkRecord(
                        mdr_report_key=key,
                        raw_value=str(spec["z"]),
                        link_type="z_number",
                        normalized_id=str(spec["z"]),
                    ),
                    BoxH9LinkRecord(
                        mdr_report_key=key,
                        raw_value=f"FDA RES {spec['res']}",
                        link_type="res_event",
                        normalized_id=str(spec["res"]),
                    ),
                ]
                bundles.append(
                    MaudeIngestBundle(
                        event=ev,
                        raw_json={
                            "mdr_report_key": key,
                            "pma_pmn_number": ev.pma_pmn_number,
                            "manufacturer_name": ev.raw_manufacturer,
                        },
                        texts=[],
                        box_h9_links=links,
                    )
                )

            # Negatives received BEFORE recall initiation (clean same-device distractors)
            for idx, desc in enumerate(spec["neg_templates"]):  # type: ignore[arg-type]
                dt = init_dt - timedelta(days=200 - idx * 12)
                key = f"CI-MDR-{mdr_seq:05d}"
                mdr_seq += 1
                text_key_seq += 50
                codes = extract_clean_code_tokens(desc, str(spec["model"]), str(spec["k"]))
                ev = MaudeEventRecord(
                    mdr_report_key=key,
                    report_number=f"RPT-{key}",
                    date_received=dt,
                    date_of_event=dt - timedelta(days=1),
                    event_type="Malfunction",
                    product_code=str(spec["pc"]),
                    pma_pmn_number=str(spec["k"]),
                    raw_manufacturer=_RAW_MANUFACTURERS[str(spec["k"])],
                    canonical_oem=str(spec["oem"]),
                    brand_name=str(spec["brand"]),
                    model_number=str(spec["model"]),
                    earliest_text_key=text_key_seq,
                    earliest_description=desc,
                    earliest_description_sha256=_sha(desc),
                    extracted_codes=codes,
                    product_problems=["Mechanical Problem"],
                    leakage_flagged=False,
                    content_sha256=_sha(f"{key}:{desc}"),
                )
                bundles.append(
                    MaudeIngestBundle(
                        event=ev,
                        raw_json={
                            "mdr_report_key": key,
                            "pma_pmn_number": ev.pma_pmn_number,
                            "manufacturer_name": ev.raw_manufacturer,
                        },
                        texts=[],
                        box_h9_links=[],
                    )
                )

        repo.upsert_recall_events(recalls)
        repo.upsert_maude_batch(bundles)
        wms = calibrate_watermarks_from_repo(repo, product_codes=("FRN", "CBK", "OWB"))
        ent_cnt, alias_cnt = build_entities_and_aliases_from_repo(
            repo,
            product_codes=("FRN", "CBK", "OWB"),
            k_lookup=k_lookup,
        )
        embedder = DeterministicHashEmbedder(dim=settings.embedding_dim)
        emb_cnt = backfill_embeddings(repo, embedder=embedder)

        return {
            "backend": repo.backend_name(),  # type: ignore[dict-item]
            "recalls": len(recalls),
            "mdr_events": len(bundles),
            "watermarks": len(wms),
            "entities": ent_cnt,
            "aliases": alias_cnt,
            "embeddings": emb_cnt,
        }
    finally:
        repo.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Seed a deterministic offline DB (SQLite or ParadeDB) for CI gate checks."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("/tmp/revamp_ci_eval.db"),
        help="Destination SQLite file path (ignored when --database-url is provided).",
    )
    parser.add_argument(
        "--database-url",
        type=str,
        default=None,
        help="Optional DATABASE_URL (sqlite:/// or postgresql://) to seed directly.",
    )
    args = parser.parse_args(argv)
    summary = seed_ci_eval_db(args.db_path, database_url=args.database_url)
    target_label = args.database_url or str(args.db_path)
    print(json.dumps({"target": target_label, **summary}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
