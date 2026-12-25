import json
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from revamp.api.app import create_app
from revamp.api.routes import narrative_groups
from revamp.config import Settings
from revamp.db import create_repository
from revamp.db.repository import Repository, _stored_plain
from revamp.db.shared import _device_named, _number_pattern, _words
from revamp.evidence import load_device_evidence
from revamp.ingest.codes import query_codes
from revamp.models import (
    EvalReport,
    Fda510kRecord,
    MaudeEventRecord,
    MaudeIngestBundle,
    OemAliasRecord,
    RecallEventRecord,
    SearchFilters,
    SearchHit,
    SearchResponse,
    UsageEventCreate,
)
from revamp.retrieval.labels import failure_themes, label_cluster
from revamp.retrieval.query_parser import parse_query_deterministic
from test_rules import _watermark


def _reports(*texts: str, problems: tuple[str, ...] = ()) -> list[MaudeEventRecord]:
    return [
        MaudeEventRecord(
            mdr_report_key=str(i),
            product_code="FRN",
            date_received=date(2023, 1, 1),
            earliest_description=text,
            product_problems=list(problems),
        )
        for i, text in enumerate(texts)
    ]


def test_every_report_keeps_its_rank():
    assert narrative_groups(
        ["Alarm failed #345.", "", "Alarm did not fail", "ALARM failed 27", "123", ""]
    ) == [[0, 3], [1], [2], [4], [5]]


def _hit(key: str, text: str) -> SearchHit:
    return SearchHit(
        mdr_report_key=key,
        product_code="FRN",
        date_received=date(2023, 1, 1),
        earliest_description=text,
        score=1.0,
    )


def test_compare_shows_different_narratives_with_their_true_ranks(tmp_path) -> None:
    ranked = {
        "hybrid": [
            ("a", "Alarm 1"),
            ("b", "Alarm 2"),
            ("c", "Alarm 3"),
            ("d", "Motor"),
            ("e", "X"),
        ],
        "bm25": [("b", "Alarm 2"), ("d", "Motor"), ("a", "Alarm 1")],
    }

    def search(filters, mode):
        hits = [_hit(*pair) for pair in ranked[mode]][: filters.limit]
        return SearchResponse(filters=filters, total_candidates=5, hits=hits, retrieval_mode=mode)

    settings = Settings(database_url=f"sqlite:///{tmp_path}/t.db", data_dir=tmp_path)
    repo = create_repository(settings.database_url)
    repo.init_schema()
    app = create_app(repo=repo, settings=settings, retriever=SimpleNamespace(search=search))
    with TestClient(app) as client:
        body = client.post(
            "/api/search/compare",
            json={"query_text": "alarm", "modes": ["hybrid", "bm25"], "limit": 2},
        ).json()
    repo.close()

    hybrid = body["results"]["hybrid"]
    assert [hit["mdr_report_key"] for hit in hybrid["hits"]] == ["a", "b", "c", "d"]
    assert hybrid["narrative_groups"] == [[0, 1, 2], [3]]
    assert hybrid["filters"]["limit"] == 2
    assert body["results"]["bm25"]["narrative_groups"] == [[0, 2], [1]]
    assert body["rank_shifts"]["d"] == {"hybrid": 4, "bm25": 2}
    assert body["overlap_summary"]["unique_narratives"] == 2
    assert body["overlap_summary"]["in_all_modes"] == 2


def test_filler_never_names_a_group() -> None:
    reports = _reports("A third party provided a report. The patient passed away.")
    terms = ["third", "third party", "provided", "passed away"]
    assert label_cluster(reports, ["K181166"], terms)[0] == "No single failure named"


def test_a_name_must_fit_three_in_ten_reports() -> None:
    assert failure_themes(_reports(*["Battery died."] * 3, *["It stopped."] * 7)) == ["Battery"]
    assert failure_themes(_reports(*["Battery died."] * 2, *["It stopped."] * 8)) == []


def test_a_name_sets_a_group_apart_from_the_others() -> None:
    here = _reports("Alarm and motor.", "Alarm and motor.", "Alarm.")
    others = _reports("Alarm.", "Alarm.")
    assert failure_themes(here, others) == ["Motor", "Alarm"]


def test_label_does_not_repeat_a_code_with_different_spacing() -> None:
    label, _, _ = label_cluster(_reports("Battery died."), ["4000-0105-51", "4000010551"], [])
    assert label == "Battery (4000-0105-51)"


def test_a_shortened_fda_category_still_reads_as_a_phrase() -> None:
    reports = _reports("It stopped.", problems=("Failure of Device to Self-Test",))
    assert label_cluster(reports, [], [])[0] == "Failure to Self-Test"


def test_a_patient_burn_is_not_an_overheating_device() -> None:
    burn = _reports("The patient had burn injuries after the procedure.")
    assert failure_themes(burn) == []
    assert failure_themes(_reports("The charge nurse saw low blood pressure.")) == []
    assert failure_themes(_reports("The patient lay on the table.")) == []
    assert failure_themes(_reports("The table would not move.")) == ["Table movement"]
    assert failure_themes(_reports("The unit overheated.")) == ["Overheating"]


def test_a_problem_code_must_fit_three_in_ten_reports_too() -> None:
    few = _reports("It stopped.", problems=("Mechanical Problem",))
    rest = _reports(*["It stopped."] * 9)
    assert label_cluster([*few, *rest], [], [])[0] == "No single failure named"


def _device(key: str, k: str, code: str, brand: str, day: date = date(2023, 1, 1)):
    event = MaudeEventRecord(
        mdr_report_key=key, product_code=code, pma_pmn_number=k, canonical_oem="PHILIPS",
        raw_manufacturer="PHILIPS", brand_name=brand, date_received=day,
        earliest_text_key=1, earliest_description=f"{brand} stopped.",
    )
    return MaudeIngestBundle(event=event, raw_json={}, texts=[], box_h9_links=[])


@pytest.fixture
def store(tmp_path):
    repo = create_repository(f"sqlite:///{tmp_path}/visitor.db")
    repo.init_schema()
    repo.upsert_maude_batch(
        [_device("1", "K100001", "CBK", "TRILOGY 100"), _device("2", "K100002", "OWB", "ALLURA")]
    )
    repo.upsert_oem_aliases(
        [OemAliasRecord(alias_norm="phg", raw_name="PHG", canonical_oem="PHILIPS")]
    )
    repo.upsert_510k_records(
        [
            Fda510kRecord(
                k_number="K100001", applicant="PHILIPS", canonical_oem="PHILIPS",
                product_code="CBK", device_name="TRILOGY 100", decision_date=date(2018, 8, 15),
            )
        ]
    )
    yield repo
    repo.close()


def _load(repo: Repository, **scope):
    empty = {"k_number": None, "product_code": None, "brand_or_oem": None, "as_of_date": None}
    return load_device_evidence(repo, **{**empty, **scope})


@pytest.mark.parametrize(
    ("name", "reports"), [("Trilogy", {"1"}), ("Philips", {"1", "2"}), ("PHG", {"1", "2"})]
)
def test_every_view_of_a_name_covers_the_same_reports(store, name: str, reports: set) -> None:
    evidence = _load(store, brand_or_oem=name)
    assert {event.mdr_report_key for event in evidence.recent_events} == reports
    assert evidence.entity.total_mdrs_as_of == len(reports)
    assert sum(bucket.count for bucket in evidence.timeline) == len(reports)
    assert sum(cluster.event_count for cluster in evidence.clusters) == len(reports)


def test_a_model_is_credited_to_the_makers_its_reports_name(store) -> None:
    store.upsert_510k_records(
        [
            Fda510kRecord(
                k_number="K000001", applicant="UNRELATED", canonical_oem="UNRELATED",
                product_code="ZZZ", device_name="ALLURA 100 MONITOR",
                decision_date=date(2001, 1, 1),
            )
        ]
    )
    profile = _load(store, brand_or_oem="allura").entity
    assert (profile.canonical_oem, profile.k_numbers) == ("PHILIPS", ["K100002"])
    other = _device("9", "K100009", "OWB", "ALLURA")
    other.event.canonical_oem = "SECOND MAKER"
    store.upsert_maude_batch([other])
    assert _load(store, brand_or_oem="allura").entity.canonical_oem == "PHILIPS / SECOND MAKER"


def test_a_model_without_clearances_borrows_no_recalls(store) -> None:
    store.upsert_maude_batch([_device("8", "", "CBK", "NOVA")])
    store.upsert_recall_events(
        [
            RecallEventRecord(
                recall_number="Z-2", res_event_number="2", product_code="CBK",
                canonical_oem="PHILIPS", k_numbers=["K100001"],
                recall_initiation_date=date(2023, 1, 1),
            )
        ]
    )
    assert _load(store, brand_or_oem="nova").linked_recalls == []


def _recall(number: str, maker: str, *k_numbers: str, about: str = "") -> RecallEventRecord:
    return RecallEventRecord(
        recall_number=number, res_event_number=number, product_code="CBK", canonical_oem=maker,
        k_numbers=list(k_numbers), product_description=about,
        recall_initiation_date=date(2023, 1, 1),
    )


def _linked(store, **scope) -> dict[str, str]:
    recalls = _load(store, **scope).linked_recalls
    return {recall.recall_number: recall.link_reason for recall in recalls}


def test_a_recall_is_linked_only_if_it_concerns_the_device(store) -> None:
    unnamed = _device("8", "", "CBK", "INFUSION PUMP")
    unnamed.event.model_number = "VT-9"
    store.upsert_maude_batch([unnamed])
    store.upsert_recall_events(
        [
            _recall("Z-OWN", "PHILIPS", "K100001"),
            _recall("Z-OTHER", "PHILIPS", "K999999", about="Trilogy 100"),
            _recall("Z-NAMED", "PHILIPS", about="Battery for the Trilogy-100 ventilator"),
            _recall("Z-LONGER", "PHILIPS", about="Trilogy 1000 infusion pump"),
            _recall("Z-RIVAL", "RIVAL", about="Trilogy 100"),
        ]
    )
    own = {
        "Z-OWN": "Names clearance K100001",
        "Z-NAMED": "Names Trilogy-100, with no clearance listed",
    }
    assert _linked(store, k_number="K100001") == own
    assert _linked(store, k_number="K100001", brand_or_oem="Philips") == own
    assert _linked(store, brand_or_oem="Trilogy 100") == own
    assert set(_linked(store, brand_or_oem="Trilogy")) == {*own, "Z-LONGER"}
    assert _linked(store, brand_or_oem="VT-9") == {}
    store.upsert_maude_batch([_device("7", "K100007", "CBK", "TRILOGY EVO")])
    store.upsert_recall_events([_recall("Z-EVO", "PHILIPS", about="Aeris EVO ventilator")])
    assert _linked(store, brand_or_oem="Evo") == {}  # Part of a brand is no device name.
    # The clearance has no report with this name, so nothing is known about the two together.
    assert _linked(store, k_number="K100001", brand_or_oem="Allura") == {}
    assert _linked(store, brand_or_oem="Philips") == {
        "Z-OWN": "Names clearance K100001",
        **dict.fromkeys(["Z-OTHER", "Z-NAMED", "Z-LONGER", "Z-EVO"], "Recalled by PHILIPS"),
    }


@pytest.mark.parametrize(
    ("brand", "about", "words"),
    [
        ("PLUM 360\u00bf INFUSER COMPATIBLE WITH MEDNET", 'used with Plum 360" System', "plum 360"),
        ("HOSPIRA PLUM A+ PUMP, MODEL 1", "Plum Infusion Systems: Plum A+", "plum a"),
        ("PLUM DUO", "Plum Infusion Systems: Plum 360", ""),
        ("MEDFUSION 4000 PUMP", "Medfusion PLUNGER PLATE, used on infusion pump", "medfusion"),
        ("Plum Solo™ Precision IV Pump", "ICU Medical Plum Solos, Item 1", "plum solo"),
        ("PLUM SOLO PUMP", "Infusion Pump, Plum Microbore Infusion Sets", ""),
        ("EVITA V300", "Critical Care Ventilator: Evita V600", ""),
        ("CRITICAL CARE VENTILATOR", "Critical Care Ventilator: Evita V600", ""),
        ("ACME-T1", "Acme-T1 board", "acme t1"),
        ("ACME PRO", "Acme infusion pump", ""),
        ("", "Plum 360", ""),
    ],
)
def test_a_recall_without_a_clearance_must_name_the_family(brand, about, words) -> None:
    assert _device_named(_words(brand), _words(about), ["acme"], typed=False) == words


def test_an_accented_name_finds_its_manufacturer(store) -> None:
    unit = _device("8", "", "CBK", "EVITA")
    unit.event.raw_manufacturer = "DRÄGERWERK AG & CO. KGAA"
    unit.event.canonical_oem = "DRAEGERWERK"
    store.upsert_maude_batch([unit])
    for name in ("DRÄGERWERK AG & CO. KGAA", "Dräger", "Draeger", "Drager", "Dräger Medical"):
        assert store.name_scope(name)[:2] == ("DRAEGERWERK", True)
    # A product name is never its whole manufacturer, whatever symbols it has.
    for name in ("Dräger Evita V300", "Philips Trilogy 100", "Respironics", "Medical"):
        assert store.name_scope(name) == (name, False, [])


def test_a_trademark_sign_is_optional(store) -> None:
    store.upsert_maude_batch(
        [
            _device("7", "", "CBK", "ALARIS® PUMP"),
            _device("8", "", "CBK", "ALARIS ¿ PUMP"),
            _device("9", "", "CBK", "Alaris Pump"),
        ]
    )
    for name in ("ALARIS® PUMP", "alaris pump", "Alaris™  Pump", "Alaris-Pump"):
        assert _load(store, brand_or_oem=name).entity.total_mdrs_as_of == 3
    assert _load(store, brand_or_oem="Trilogy 100™").entity.total_mdrs_as_of == 1
    assert store.name_scope("Philips®") == ("PHILIPS", True, [])


def test_a_product_filed_as_a_manufacturer_stays_a_product(store) -> None:
    store.upsert_maude_batch([_device("8", "", "CBK", "980 VENTILATOR")])
    store.upsert_oem_aliases(
        [
            OemAliasRecord(alias_norm=key, raw_name=key, canonical_oem="PHILIPS")
            for key in ("980 ventilator", "old firm")
        ]
    )
    assert _load(store, brand_or_oem="980 Ventilator™").entity.total_mdrs_as_of == 1
    assert _load(store, brand_or_oem="980-Ventilator").entity.total_mdrs_as_of == 1
    assert store.name_scope("Old Firm")[:2] == ("PHILIPS", True)


def test_a_legal_name_is_its_firm_even_when_filed_as_a_brand(store) -> None:
    unit = _device("8", "", "CBK", "HAMILTON MEDICAL AG")
    unit.event.canonical_oem = "HAMILTON MEDICAL"
    store.upsert_maude_batch([unit])
    for name in ("Hamilton Medical", "HAMILTON MEDICAL AG", "Hamilton Medical, Inc."):
        assert store.name_scope(name)[:2] == ("HAMILTON MEDICAL", True)


def test_a_firm_has_the_recalls_it_issued_for_another_firms_device(store) -> None:
    recall = _recall("Z-ISSUED", "SIGMA", "K999999")
    recall.recalling_firm = "Philips North America"
    store.upsert_recall_events([recall])
    issued = {"Z-ISSUED": "Recalled by Philips North America"}
    for name in ("Philips", "Philips North America"):
        assert _linked(store, brand_or_oem=name) == issued
    assert _linked(store, brand_or_oem="Trilogy") == {}


def test_a_searched_part_number_has_the_recalls_that_list_it(store) -> None:
    unit, short = _device("8", "", "CBK", "PUMP"), _device("9", "K100009", "CBK", "PUMP TWO")
    unit.event.catalog_number, short.event.model_number = "21-2120-0100-02", "8100"
    store.upsert_maude_batch([unit, short])
    rows = {
        "Z-LISTED": ("RIVAL", "Pump, REF 21-2120-0100-02"),
        "Z-JOINED": ("RIVAL", "Pump 21 2120 0100 02."),
        "Z-LONGER": ("RIVAL", "Pumps 21-2120-0100-02-51 and 121-2120-0100-02L"),
        "Z-SHORT": ("PHILIPS", "Pump Module, Model 8100"),
        "Z-RIVAL": ("RIVAL", "8100 units"),
        "Z-OTHER": ("PHILIPS", "Imaging 21-2120-0100-02 and 8100"),
        "Z-LOTS": ("PHILIPS", "Pump"),
    }
    recalls = [_recall(key, maker, "K999999", about=about) for key, (maker, about) in rows.items()]
    recalls[5].product_code = "OWB"
    recalls[6].code_info = "Lots 8100; Material 21-2120-0100-02"
    store.upsert_recall_events(recalls)
    listed = {key: "Lists the number 21-2120-0100-02" for key in ("Z-LISTED", "Z-LOTS")}
    listed["Z-JOINED"] = "Lists the number 21 2120 0100 02"
    assert _linked(store, brand_or_oem="21-2120-0100-02") == listed
    assert _linked(store, brand_or_oem="8100") == {"Z-SHORT": "Lists the number 8100"}
    assert _linked(store, k_number="K100009") == {}
    # Every report of a name carries one number, so both find the same recalls.
    assert _linked(store, brand_or_oem="PUMP TWO") == {"Z-SHORT": "Lists the number 8100"}
    assert _linked(store, brand_or_oem="PUMP") == {}
    variant = _device("10", "K100009", "CBK", "PUMP THREE")
    variant.event.model_number, variant.event.catalog_number = "8100", "8100X1-LONG"
    store.upsert_maude_batch([variant])  # Now 8100 is a family, not another name for PUMP TWO.
    for name in ("PUMP TWO", "PUMP THREE", "8100X1-LONG"):
        assert _linked(store, brand_or_oem=name) == {}
    assert _linked(store, brand_or_oem="8100") == {"Z-SHORT": "Lists the number 8100"}


def test_a_release_shows_the_recalls_that_list_a_searched_part(released) -> None:
    day = date(2025, 12, 31)
    for number, expected in (
        ("21-2120-0100-02", {"Z-0222-2025", "Z-1668-2025"}),
        ("21-2120-0105-02L", {"Z-0107-2022", "Z-0222-2025", "Z-1668-2025"}),
    ):
        assert set(_linked(released, brand_or_oem=number, as_of_date=day)) == expected
    for number, listed in (
        ("722063", "Z-0835-2024"),  # "Azurion 3M12 -722063, 722221"
        ("AZURION 5M20", "Z-0471-2022"),  # "722228 Azurion 5 M20"
        ("BI70002000", "Z-0767-2020"),  # "BI-700-02000"
        ("INTEGRIS ALLURA 15 & 12 MONOPLANE", "Z-0558-2024"),  # "15 & 12 (monoplane)"
    ):
        assert listed in _linked(released, brand_or_oem=number, as_of_date=day)


@pytest.mark.parametrize(
    ("number", "text", "listed"),
    [
        ("722063", "Azurion 3M12 -722063, 722221", True),
        ("722063", "ABC-722063 or 722063-51 or 722063A", False),
        ("722063", "Units 722, 063 and 72 2063", False),
        ("5M20", "Azurion 5 M20", True),
        ("5M20", "Azurion 15M20, 5M200", False),
        ("BI70002000", "BI-700-02000", True),
        ("35700BAX", "35700BAX2 and 40700BAXUS", False),
        ("3500-500", "Lots 3500, 500", False),
    ],
)
def test_a_part_number_is_found_whole_in_any_spacing(number: str, text: str, listed: bool) -> None:
    assert bool(_number_pattern(number).search(text)) == listed


def test_an_accented_product_name_matches_itself(store) -> None:
    store.upsert_maude_batch([_device("8", "", "CBK", "BOMBA DE INFUSIÓN PLUM 360¿")])
    for name in ("BOMBA DE INFUSIÓN PLUM 360¿", "infusión plum 360"):
        assert _load(store, brand_or_oem=name).entity.total_mdrs_as_of == 1
    for name in ("泵 Plum 360", "infusien"):
        with pytest.raises(LookupError):
            _load(store, brand_or_oem=name)


def test_punctuation_does_not_change_the_manufacturer(store) -> None:
    unit = _device("8", "", "FRN", "INFUSOMAT")
    unit.event.canonical_oem = "B BRAUN"
    store.upsert_maude_batch([unit])
    for name in ("B. Braun", "B.Braun", "b braun"):
        assert store.name_scope(name)[:2] == ("B BRAUN", True)


def test_a_misspelled_brand_uses_the_name_on_its_clearance(store) -> None:
    unit = _device("8", "K100001", "CBK", "TRLGY")
    unit.event.catalog_number = "777"
    store.upsert_maude_batch([unit])
    store.upsert_recall_events([_recall("Z-NAMED", "PHILIPS", about="Used with Trilogy 100")])
    assert set(_linked(store, brand_or_oem="777")) == {"Z-NAMED"}


def test_a_recall_of_several_models_names_each(store) -> None:
    unit = _device("8", "", "CBK", "HAMILTON-T1")
    unit.event.canonical_oem = "HAMILTON MEDICAL"
    store.upsert_maude_batch([unit])
    recall = _recall("Z-LIST", "HAMILTON MEDICAL", about="Hamilton C1/T1/MR1, spare part")
    store.upsert_recall_events([recall])
    reason = "Names Hamilton T1, with no clearance listed"
    assert _linked(store, brand_or_oem="Hamilton-T1") == {"Z-LIST": reason}


def test_a_filing_firm_covers_devices_another_firm_cleared(store) -> None:
    store.upsert_oem_aliases(
        [
            OemAliasRecord(alias_norm=key, raw_name=key, canonical_oem="ZOLL MEDICAL")
            for key in ("zoll medical corporation", "zoll medical corporation inc", "old name")
        ]
    )
    reports = [
        _device("7", "K100008", "CBK", "EMV+"),
        _device("8", "K100008", "CBK", "EMV+"),
        _device("9", "K100009", "CBK", "Z VENT"),
    ]
    for report, raw, maker in zip(
        reports,
        ["OLD NAME", "ZOLL MEDICAL CORPORATION, INC.", "ZOLL MEDICAL CORPORATION"],
        ["IMPACT", "IMPACT", "ZOLL MEDICAL"],
        strict=True,
    ):
        report.event.raw_manufacturer, report.event.canonical_oem = raw, maker
    store.upsert_maude_batch(reports)
    store.upsert_recall_events([_recall("Z-EMV", "IMPACT", "K100008")])
    note = (
        "2 of the 3 reports were filed by OLD NAME, ZOLL MEDICAL CORPORATION, INC. "
        "on devices credited to IMPACT"
    )
    for name in ("ZOLL", "Old Name"):
        evidence = _load(store, brand_or_oem=name)
        assert evidence.entity.total_mdrs_as_of == len(evidence.recent_events) == 3
        assert note in [row["detail"] for row in evidence.entity.provenance]
        assert _linked(store, brand_or_oem=name) == {"Z-EMV": "Names clearance K100008"}
    # A firm that is credited with nothing is still known by the first word of its name.
    store.upsert_oem_aliases(
        [
            OemAliasRecord(
                alias_norm="vyaire inc", raw_name="VYAIRE INC", canonical_oem="VYAIRE MEDICAL"
            )
        ]
    )
    lone = _device("6", "K100008", "CBK", "LTV")
    lone.event.raw_manufacturer, lone.event.canonical_oem = "VYAIRE INC", "IMPACT"
    store.upsert_maude_batch([lone])
    assert store.name_scope("Vyaire") == ("VYAIRE MEDICAL", True, ["VYAIRE INC"])
    # "Medical" is part of the filing name, but nobody files as "Medical".
    details = [row["detail"] for row in _load(store, brand_or_oem="Medical").entity.provenance]
    assert not any("were filed by" in detail for detail in details)


def test_a_product_code_lists_recalls_of_devices_outside_the_sample(store) -> None:
    store.upsert_recall_events(
        [
            RecallEventRecord(
                recall_number="Z-1", res_event_number="1", product_code="CBK",
                k_numbers=["K999998"], recall_initiation_date=date(2023, 1, 1),
            )
        ]
    )
    recalls = _load(store, product_code="CBK").linked_recalls
    assert [recall.recall_number for recall in recalls] == ["Z-1"]


def test_a_clearance_is_unknown_until_it_was_decided(store) -> None:
    with pytest.raises(LookupError, match="before 2018-08-15"):
        _load(store, k_number="K100001", as_of_date=date(2018, 8, 15))
    assert _load(store, k_number="K100001", as_of_date=date(2018, 8, 16)).entity.k_numbers
    with pytest.raises(LookupError):
        _load(store, brand_or_oem="Trilogy 100", as_of_date=date(2018, 8, 15))


def test_an_unknown_clearance_is_not_found_with_a_product_code(store) -> None:
    with pytest.raises(LookupError):
        _load(store, k_number="K999999", product_code="FRN")


@pytest.fixture
def client(store, tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path}/visitor.db", data_dir=tmp_path)
    with TestClient(create_app(repo=store, settings=settings)) as client:
        yield client


def test_oversized_and_misdated_searches_are_refused(client) -> None:
    many = [f"AB-{i}" for i in range(1010)]
    bodies = [
        {"exact_codes": many},
        {"exclude_terms": many},
        {"query_text": "K123456 " * 400},
        {"raw_query": "pump before 2023-02-29"},
    ]
    for body in bodies:
        assert client.post("/api/search", json=body).status_code == 422
    longest = " ".join(f"K{100000 + i}" for i in range(250))
    body = {"query_text": longest, "exact_codes": many[:50], "exclude_terms": many[:50]}
    assert client.post("/api/search", json=body).status_code == 200


def test_every_endpoint_reads_combined_filters_the_same_way(client) -> None:
    def totals(**scope: str) -> set[int]:
        body = {**scope, "query_text": "stopped"}
        found = client.post("/api/search", json=body).json()["total_candidates"]
        compared = client.post("/api/search/compare", json=body).json()["results"].values()
        entity = client.get("/api/entities/resolve", params=scope).json()["entity"]
        dossier = client.get("/api/dossier", params=scope).json()["entity"]
        return {
            found,
            entity["total_mdrs_as_of"],
            dossier["total_mdrs_as_of"],
            *(result["total_candidates"] for result in compared),
        }

    assert totals(k_number="K100001", brand_or_oem="Philips") == {1}
    assert totals(k_number="K100001", brand_or_oem="Allura") == {0}
    assert totals(product_code="OWB", brand_or_oem="PHG") == {1}
    for scope in ({"brand_or_oem": "?", "product_code": "CBK"}, {"brand_or_oem": "?"}):
        assert client.get("/api/entities/resolve", params=scope).status_code == 422
        assert client.get("/api/dossier", params=scope).status_code == 422
        assert client.post("/api/search", json=scope).status_code == 422
        assert client.post("/api/search/compare", json=scope).status_code == 422


def test_a_name_inside_a_raw_query_means_the_same_as_one_on_its_own(client) -> None:
    raw = client.post("/api/search", json={"raw_query": "brand: PHG"}).json()
    assert raw["filters"]["brand_or_oem"] == "PHILIPS"


@pytest.mark.parametrize(
    ("raw", "filters"),
    [
        ("brand: PHG", {"brand_or_oem": "PHG"}),
        ('brand: "PHG"', {"brand_or_oem": "PHG"}),
        ("before 2024", {"as_of_date": "2024-01-01"}),
        ("k100001", {"k_number": "K100001"}),
        ("brand: Philips K100001", {"brand_or_oem": "Philips", "k_number": "K100001"}),
    ],
)
def test_a_raw_query_of_filters_equals_the_filters(client, raw: str, filters: dict) -> None:
    def results(body: dict) -> list:
        reply = client.post(
            "/api/search/compare", json={**body, "modes": ["bm25", "exact_code"]}
        ).json()
        assert reply["extracted_query_codes"] == []
        shown = reply["results"].values()
        return [([hit["mdr_report_key"] for hit in r["hits"]], r["notices"]) for r in shown]

    assert results({"raw_query": raw}) == results(filters)
    assert all(keys and not notices for keys, notices in results(filters))


@pytest.mark.parametrize(
    "raw", ["brand: ?", 'brand: "?"', "boot failure, oem=", "brand: GE, brand: ?"]
)
def test_a_brand_filter_without_a_name_is_refused(client, raw: str) -> None:
    assert client.post("/api/search", json={"raw_query": raw}).status_code == 422


@pytest.mark.parametrize(
    ("raw", "name", "words"),
    [
        ("brand: Plum A+", "Plum A+", ""),
        ("oem: B. Braun before 2024", "B. Braun", ""),
        ("mfr: Acme Inc. alarm failure", "Acme Inc", "alarm failure"),
        ("alarm, brand: \"Plum 360\", boot", "Plum 360", "alarm, , boot"),
        ('brand: "B. Braun Medical, Inc."', "B. Braun Medical, Inc.", ""),
        ("mfr: 'Dräger AG & Co. KGaA' alarm", "Dräger AG & Co. KGaA", "alarm"),
        ('brand: "Only Deaths before 2024: FRN"', "Only Deaths before 2024: FRN", ""),
        ("oem: Smiths Medical ASD, Inc. alarm", "Smiths Medical ASD, Inc.", "alarm"),
        ("brand: Dräger AG & Co. KGaA", "Dräger AG & Co. KGaA", ""),
        ("mfr: Acme Co., Ltd. alarm", "Acme Co., Ltd.", "alarm"),
        ("oem: Smiths Medical, co-worker hurt", "Smiths Medical", "co-worker hurt"),
        ("oem: Smiths Medical, incorrect rate", "Smiths Medical", "incorrect rate"),
    ],
)
def test_a_brand_filter_keeps_its_punctuation(raw: str, name: str, words: str) -> None:
    parsed = parse_query_deterministic(raw)
    assert (parsed.brand_or_oem, parsed.query_text) == (name, words)


def test_a_date_typed_into_a_plain_search_is_pointed_out(client) -> None:
    def notices(text: str) -> list[str]:
        return client.post("/api/search", json={"query_text": text}).json()["notices"]

    assert any("As of date" in note for note in notices("boot as of 2024"))
    assert not any("As of date" in note for note in notices("boot failure"))


def test_reports_without_text_overlap_by_report(client, store) -> None:
    blank = [_device("6", "K100006", "OWB", "BLANK"), _device("7", "K100006", "OWB", "BLANK")]
    for bundle in blank:
        bundle.event.earliest_description = ""
    store.upsert_maude_batch(blank)
    body = {"k_number": "K100006", "modes": ["bm25", "exact_code"]}
    overlap = client.post("/api/search/compare", json=body).json()["overlap_summary"]
    assert (overlap["unique_narratives"], overlap["in_all_modes"]) == (2, 2)


def test_nothing_is_stored_without_an_invite_code(client) -> None:
    click = {"event_type": "click", "query_text": "alarm", "clicked_id": "1"}
    assert client.post("/api/usage", json=click).json()["status"] == "not_recorded"
    assert client.get("/api/usage/summary").json()["total_events"] == 0


def test_an_evaluation_disappears_once_the_data_changes(client, store) -> None:
    store.save_eval_run(
        EvalReport(
            run_id="stored", created_at=datetime.now(UTC), backend="sqlite", git_sha="x",
            db_sha256=store.data_sha256(), passed_all_gates=False, gates=[],
        )
    )
    assert client.get("/api/eval/latest").json()["run_id"] == "stored"
    store.upsert_maude_batch([_device("3", "K100001", "CBK", "TRILOGY 200")])
    assert client.get("/api/eval/latest").json() == {"status": "no_eval_runs"}


def test_visitor_text_cannot_add_markdown_structure(client) -> None:
    text = "alarm`\n## Extra heading\nmore"
    scope = {"k_number": "K100001", "query_text": text, "format": "markdown"}
    page = client.get("/api/dossier", params=scope).text
    assert "Extra heading" in page
    assert not any(line.startswith("## Extra") for line in page.splitlines())


@pytest.mark.parametrize(
    "ingest",
    [
        lambda repo: repo.upsert_510k_records(
            [
                Fda510kRecord(
                    k_number="K100001", applicant="X", canonical_oem="X",
                    product_code="CBK", decision_date=date(2018, 8, 15),
                )
            ]
        ),
        lambda repo: repo.upsert_watermarks([_watermark(date(2023, 1, 1), 5, 9)]),
        lambda repo: repo.upsert_oem_aliases(
            [OemAliasRecord(alias_norm="phg", raw_name="PHG", canonical_oem="X")]
        ),
        lambda repo: repo.upsert_recall_events(
            [RecallEventRecord(recall_number="Z-3", res_event_number="3", product_code="CBK")]
        ),
        lambda repo: repo.upsert_embeddings({"known": [0.0, 1.0]}),
        lambda repo: repo.record_ingest_run("run", "maude", "completed"),
    ],
)
def test_every_kind_of_ingestion_changes_the_data_version(store, ingest) -> None:
    store.upsert_embeddings({"known": [1.0, 0.0]})
    before = store.data_version(), store.data_sha256()
    ingest(store)
    assert store.data_sha256() != before[1]
    assert store.data_version() != before[0]


def test_logging_usage_leaves_the_data_version(store) -> None:
    before = store.data_version()
    store.log_usage_event(UsageEventCreate(event_type="search", invite_code="x"))
    assert store.data_version() == before


@pytest.mark.parametrize(
    "stored",
    ["INFINITY ACS - EVITA V300", " ALARIS®  PUMP -MODULE", "INFUSIÓN 360¿", "100% PUMP_1", "A\\B"],
)
def test_a_name_copied_from_the_page_finds_its_reports(store, stored: str) -> None:
    store.upsert_maude_batch([_device("8", "", "CBK", stored)])
    for name in (stored, stored.lower(), stored.replace("-", " ")):
        events = _load(store, brand_or_oem=name).recent_events
        assert [event.mdr_report_key for event in events] == ["8"]


def test_a_manufacturer_leaves_out_products_that_only_mention_it(store) -> None:
    rival = _device("8", "K100008", "CBK", "PHILIPS ADAPTER")
    rival.event.canonical_oem = rival.event.raw_manufacturer = "RIVAL"
    store.upsert_maude_batch([rival])
    evidence = _load(store, brand_or_oem="Philips")
    assert {event.mdr_report_key for event in evidence.recent_events} == {"1", "2"}


def test_a_legal_form_does_not_change_the_manufacturer(store) -> None:
    key = "respironics medical asd inc"
    alias = OemAliasRecord(alias_norm=key, raw_name=key, canonical_oem="PHILIPS")
    store.upsert_oem_aliases([alias])
    for name in ("Respironics Medical ASD", "Respironics Medical ASD, Inc."):
        assert store.name_scope(name)[:2] == ("PHILIPS", True)
    alias = OemAliasRecord(alias_norm="respironics inc", raw_name="x", canonical_oem="PHILIPS")
    store.upsert_oem_aliases([alias])
    assert not store.name_scope("Respironics")[1]  # One word alone may be a product.
    # A former firm whose name lives on as a brand.
    alias = OemAliasRecord(alias_norm="trilogy 100 inc", raw_name="x", canonical_oem="TRILOGY")
    store.upsert_oem_aliases([alias])
    assert store.name_scope("Trilogy 100, Inc.") == ("trilogy 100", False, [])


def test_a_part_of_a_name_is_not_presented_as_the_whole_manufacturer(client) -> None:
    def shown(name: str, **more: str) -> tuple[str, str]:
        params = {"brand_or_oem": name, **more}
        entity = client.get("/api/entities/resolve", params=params).json()["entity"]
        told = any(f"“{name}”" in link["detail"] for link in entity["provenance"])
        assert told == bool(entity["partial_name"])
        return entity["partial_name"], entity["whole_manufacturer"]

    assert shown("Trilogy") == ("Trilogy", "PHILIPS")
    assert shown("PHG") == shown("Philips") == ("", "")
    assert shown("Trilogy", k_number="K100001") == ("", "")


def test_a_name_with_several_makers_offers_none_of_them(client, store) -> None:
    rival = _device("8", "K100008", "CBK", "TRILOGY 100")
    rival.event.canonical_oem = "RIVAL"
    store.upsert_maude_batch([rival])
    reply = client.get("/api/entities/resolve", params={"brand_or_oem": "Trilogy"}).json()
    entity = reply["entity"]
    assert (entity["partial_name"], entity["whole_manufacturer"]) == ("Trilogy", "")


def test_a_name_a_visitor_types_is_not_kept(store) -> None:
    store.name_scope("Trilogy")
    _load(store, brand_or_oem="Trilogy")
    kept = _stored_plain.cache_info().currsize
    assert store.resolve_entity(brand_or_oem="Someone's private note") is None
    assert _stored_plain.cache_info().currsize == kept


def test_a_part_number_is_found_in_another_spelling(client, store) -> None:
    models = {"3": "BI70002000", "4": "BI70002000X", "5": "Z800F", "6": "Z-800F", "7": "SOLO-X",
              "8": "MSIII 3.5", "9": "8 100"}
    devices = [
        _device(key, "K100009" if key == "3" else "", "CBK", f"UNIT {'I' * int(key)}")
        for key in models
    ]
    for device in devices:
        device.event.model_number = models[device.event.mdr_report_key]
    devices[0].event.model_number, devices[0].event.catalog_number = "", "BI70002000"
    store.upsert_maude_batch(devices)
    store.upsert_recall_events([_recall("Z-1", "RIVAL", "K999999", about="REF BI-700-02000")])

    def found(name: str) -> set[str]:
        scope = store.name_scope(name)
        filters = SearchFilters(brand_or_oem=scope.text, filed_as=scope.filed_as)
        return {event.mdr_report_key for event in store.get_asof_events(filters, limit=99)}

    assert found("BI70002000") == {"3", "4"}  # As stored, it is also part of a longer number.
    # Written another way it is only the whole number, so it cannot open some other device.
    for name in ("BI-700-02000", "bi 700_02000", "BI\u2013700\u201302000"):
        assert found(name) == {"3"}
        assert _linked(store, brand_or_oem=name) == {"Z-1": "Lists the number BI-700-02000"}
        sent = client.post("/api/search", json={"raw_query": f"brand: {name}"}).json()
        assert sent["filters"]["filed_as"] == ["BI70002000"]
        reply = client.get("/api/entities/resolve", params={"brand_or_oem": name}).json()
        assert reply["entity"]["number_spellings"] == ["BI70002000"]
        assert reply["entity"]["total_mdrs_as_of"] == 1
        assert "“BI70002000”, for" in reply["entity"]["provenance"][0]["detail"]
    both = store.resolve_entity(brand_or_oem="Z-800-F")
    assert both and both.number_spellings == ["Z-800F", "Z800F"]
    assert store.resolve_entity(brand_or_oem="Z-800F").number_spellings == []
    # A spelling first filed later is not known at an earlier cutoff, on the page or in a search.
    devices[2].event.date_received = date(2023, 6, 1)
    store.upsert_maude_batch([devices[2]])
    for cutoff, stored in (("2023-03-01", ["Z-800F"]), ("2024-01-01", ["Z-800F", "Z800F"])):
        params = {"brand_or_oem": "Z-800-F", "as_of_date": cutoff}
        reply = client.get("/api/entities/resolve", params=params).json()
        assert reply["entity"]["number_spellings"] == stored
        sent = client.post("/api/search", json={**params, "query_text": "alarm"}).json()
        assert sent["filters"]["filed_as"] == stored
    # Beside a clearance the page still names the stored spelling.
    params = {"brand_or_oem": "BI-700-02000", "k_number": devices[0].event.pma_pmn_number}
    assert store.resolve_entity(**params).number_spellings == ["BI70002000"]
    assert found("Z-800-F") == {"5", "6"}
    assert found("Z-800F") == {"6"}  # As typed it finds a report, so nothing else is tried.
    assert found("81-00") == {"9"}
    for name in ("BI-700-02", "I-700-02000", "BI-700-02000 pump", "So-lo X", "MSIII 35"):
        assert found(name) == set()
    kept = _stored_plain.cache_info().currsize
    store.name_scope("Someone's private note 7")
    assert _stored_plain.cache_info().currsize == kept


@pytest.fixture
def released():
    database = Path(__file__).parents[1] / "data" / "revamp.db"
    if not database.is_file():
        pytest.skip("needs the released database")
    repo = create_repository(f"sqlite:///{database}")
    yield repo
    repo.close()


def test_every_released_code_can_be_searched_on_its_own(released) -> None:
    reports = released.get_asof_events(SearchFilters(), limit=100_000)
    codes = {code for report in reports for code in report.extracted_codes}
    assert codes
    assert {code for code in codes if code not in query_codes(code)} == set()


def test_every_released_name_finds_every_report_that_carries_it(released) -> None:
    reports = released.get_asof_events(SearchFilters(), limit=100_000)
    for field in ("brand_name", "raw_manufacturer", "canonical_oem"):
        carrying: dict[str, set[str]] = {}
        for report in reports:
            carrying.setdefault(getattr(report, field), set()).add(report.mdr_report_key)
        for name, keys in carrying.items():
            if name.strip():
                scope = released.name_scope(name)
                filters = SearchFilters(
                    brand_or_oem=scope.text,
                    filed_as=scope.filed_as,
                    is_manufacturer=scope.is_manufacturer,
                )
                found = released.get_asof_events(filters, limit=100_000)
                assert keys <= {report.mdr_report_key for report in found}, name


def test_a_released_part_number_reads_the_same_in_another_spelling(released) -> None:
    day = date(2025, 12, 31)
    for stored, typed, count in (
        ("BI70002000", "BI-700-02000", 50), ("AZURION 5M20", "AZURION 5 M20", 5)
    ):
        evidence = _load(released, brand_or_oem=typed, as_of_date=day)
        as_stored = _load(released, brand_or_oem=stored, as_of_date=day)
        for part in ("recent_events", "timeline", "linked_recalls", "clusters"):
            assert getattr(evidence, part) == getattr(as_stored, part)
        assert evidence.entity.total_mdrs_as_of == count
        assert evidence.entity.number_spellings == [stored]
    # Smiths Medical's 2110 is also inside Philips' DS2110X11B, and was first reported later.
    pump = _load(released, brand_or_oem="21-10", as_of_date=day)
    assert {event.model_number for event in pump.recent_events} == {"2110"}
    with pytest.raises(LookupError):
        _load(released, brand_or_oem="21-10", as_of_date=date(2024, 1, 1))
    # Z800WF was first filed in December 2023, so an earlier page cannot know it.
    for cutoff, stored in (("2023-11-30", ["Z-800WF"]), ("2025-12-31", ["Z-800WF", "Z800WF"])):
        for clearance in (None, "K130690"):
            scoped = {"k_number": clearance, "brand_or_oem": "Z_800_WF"}
            loaded = _load(released, **scoped, as_of_date=date.fromisoformat(cutoff))
            assert loaded.entity.number_spellings == stored
            assert loaded.scope.filed_as == stored
            text = " or ".join(f"“{number}”" for number in stored)
            assert any(f"number {text}, for" in item["detail"] for item in loaded.entity.provenance)
    for name in ("Évo", "Plum Solo", "Dräger Evita V300", "Philips Trilogy 100"):
        with pytest.raises(LookupError):
            _load(released, brand_or_oem=name, as_of_date=day)


def test_the_stories_show_what_the_workbench_shows(released) -> None:
    web = Path(__file__).parents[1] / "web" / "src"
    stories = json.loads((web / "stories.json").read_text())
    for demo in json.loads((web / "demos.json").read_text()):
        key = demo["scope"]["k_number"]
        events = released.get_asof_events(
            SearchFilters(k_number=key, as_of_date=demo["asOfDate"]), limit=10_000
        )
        assert {row["id"] for row in stories[key]["rows"]} == {e.mdr_report_key for e in events}
