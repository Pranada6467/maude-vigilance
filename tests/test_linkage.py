"""Rules for naming who reported a device and who holds its clearance."""

from __future__ import annotations

from datetime import date

import pytest

from revamp.ingest.linkage import (
    DeviceFields,
    ManufacturerLinker,
    fit_table,
    get_linker,
    reporting_site,
)
from revamp.ingest.maude import transform_maude_event
from revamp.models import Fda510kRecord, MaudeEventRecord
from revamp.retrieval.hybrid import event_to_hit

FIRMS = {"ACME", "OTHER"}
SITE = "3000000001-2020-00001"


def _fields(name: str = "ACME INC", brand: str = "PUMP ONE", number: str = SITE) -> DeviceFields:
    return DeviceFields(name, number, "FRN", brand, "M-100")


def _linker(*rows: tuple[DeviceFields, str]) -> ManufacturerLinker:
    return ManufacturerLinker(fit_table(rows, FIRMS))


@pytest.mark.parametrize(
    ("number", "site"),
    [
        ("3012307300-2020-04823", "3012307300"),
        ("0009613350-2020-00373", "9613350"),
        ("MW5095637", ""),  # A voluntary report says nothing about the manufacturer's site.
        ("10477341", ""),
        ("", ""),
    ],
)
def test_only_a_manufacturer_report_number_names_a_site(number: str, site: str) -> None:
    assert reporting_site(number) == site


def test_a_known_filed_name_beats_the_site() -> None:
    linker = _linker(*[(_fields(), "")] * 3)
    assert linker.reporting("OTHER LLC", SITE).name == "OTHER"
    assert linker.reporting("OTHER LLC", SITE).basis == "filed name"


@pytest.mark.parametrize("junk", ["", "ST PAUL"])
def test_the_site_names_the_manufacturer_when_the_filed_name_does_not(junk: str) -> None:
    linker = _linker(*[(_fields(), "")] * 3)
    answer = linker.reporting(junk, SITE)
    assert (answer.name, answer.basis) == ("ACME", "reporting site")


def test_an_unknown_name_from_an_unknown_site_is_unconfirmed() -> None:
    answer = _linker().reporting("ST PAUL", SITE)
    assert (answer.name, answer.basis) == ("ST PAUL", "unconfirmed")


def test_a_site_needs_three_reports_that_mostly_agree() -> None:
    acme, other = (_fields(), ""), (_fields("OTHER"), "")
    assert _linker(acme, acme).sites == {}
    assert _linker(*[acme] * 4, other).sites == {"3000000001": "ACME"}
    assert _linker(*[acme] * 3, other).sites == {}


def test_a_name_that_is_not_a_firm_is_never_learned_for_a_site() -> None:
    assert _linker(*[(_fields("ST PAUL"), "")] * 5).sites == {}


def test_the_brand_decides_before_the_site_does() -> None:
    linker = _linker(
        *[(_fields(brand="BOUGHT PUMP"), "OTHER")] * 3, *[(_fields(brand="PUMP ONE"), "ACME")] * 9
    )
    found = linker.clearance_holder(_fields(brand="Bought-Pump"))
    assert (found.candidates[0].name, found.basis, found.sure) == ("OTHER", "brand", True)


def test_a_split_brand_gives_a_ranked_choice_and_not_an_answer() -> None:
    linker = _linker(*[(_fields(), "ACME")] * 8, *[(_fields(), "OTHER")] * 2)
    found = linker.clearance_holder(_fields())
    assert [(c.name, c.share) for c in found.candidates] == [("ACME", 0.8), ("OTHER", 0.2)]
    assert not found.sure


def test_a_reporter_with_no_history_is_only_a_candidate() -> None:
    found = _linker().clearance_holder(_fields())
    assert ([c.name for c in found.candidates], found.sure) == (["ACME"], False)
    assert _linker().clearance_holder(_fields("ST PAUL")).candidates == ()


def _report(name: str, k_number: str) -> dict[str, object]:
    return {
        "mdr_report_key": "1",
        "report_number": "3012307300-2020-04823",
        "date_received": "20200501",
        "pma_pmn_number": k_number,
        "device": [{"device_report_product_code": "FRN", "manufacturer_d_name": name}],
    }


def test_a_clearance_outranks_the_reporting_site() -> None:
    clearance = Fda510kRecord(
        k_number="K111386", applicant="Medex, Inc.", canonical_oem="MEDEX", product_code="FRN"
    )
    bundle = transform_maude_event(_report("ST PAUL", "K111386"), k_lookup={"K111386": clearance})
    assert bundle is not None and bundle.event.canonical_oem == "MEDEX"


def test_ingestion_repairs_a_city_only_without_a_clearance() -> None:
    bundle = transform_maude_event(_report("ST PAUL", ""))
    assert bundle is not None
    assert bundle.event.canonical_oem == "SMITHS MEDICAL"
    assert bundle.event.raw_manufacturer == "ST PAUL"


def _note(name: str, cited: str, oem: str, brand: str = "") -> str:
    event = MaudeEventRecord(
        mdr_report_key="1",
        report_number="3012307300-2020-04823",
        date_received=date(2020, 5, 1),
        product_code="FRN",
        pma_pmn_number=cited,
        raw_manufacturer=name,
        canonical_oem=oem,
        brand_name=brand,
    )
    return event_to_hit(event, 1.0, {}).manufacturer_note


def test_the_note_separates_the_reporting_firm_from_the_clearance_holder() -> None:
    assert _note("SMITHS MEDICAL ASD", "K111386", "SMITHS MEDICAL") == ""
    assert _note("SMITHS MEDICAL ASD", "K111386", "MEDEX") == (
        "Reported by SMITHS MEDICAL. The clearance was granted to MEDEX."
    )
    for name, wrote in (("ST PAUL", "the name was filed as “ST PAUL”"), ("", "no name was filed")):
        assert _note(name, "K111386", "MEDEX") == (
            f"Reported by SMITHS MEDICAL, judging by its reporting site; {wrote}. "
            "The clearance was granted to MEDEX."
        )
    repaired = _note("ST PAUL", "", "SMITHS MEDICAL")
    assert "judging by its reporting site; the name was filed as “ST PAUL”" in repaired
    assert "No valid clearance number." in repaired


def test_the_note_says_when_the_clearance_holder_is_uncertain() -> None:
    split = [(_fields(), "ACME")] * 8 + [(_fields(), "OTHER")] * 2
    note = _linker(*split).describe(_fields(), cited_number="", canonical_oem="ACME")
    assert note.endswith("The clearance holder is uncertain: possibly ACME or OTHER.")
    unknown = _linker().describe(_fields("ST PAUL"), cited_number="K1", canonical_oem="ST PAUL")
    assert unknown == "No valid clearance number. The manufacturer could not be confirmed."


def test_an_unconfirmed_firm_is_quoted_as_filed() -> None:
    note = _linker().describe(
        _fields("NEW FIRM, LLC"), cited_number="K111386", canonical_oem="ACME"
    )
    assert note == "Filed as “NEW FIRM, LLC”. The clearance was granted to ACME."


def test_the_shipped_table_names_only_known_firms() -> None:
    linker = get_linker()
    assert "ST PAUL" not in linker.firms
    assert set(linker.sites.values()) <= linker.firms
