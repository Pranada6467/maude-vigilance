"""The full database: what it stores, what it saves for the first page, and what it says it is."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date

import pytest
from build_full_database import slim
from fastapi.testclient import TestClient

from revamp.api.app import create_app
from revamp.config import Settings
from revamp.db.repository import COMPLETE_SOURCE
from revamp.db.sqlite_store import SQLiteRepository
from revamp.dossier.renderer import build_dossier_payload
from revamp.ingest.maude import extract_filed_oem_fields, transform_maude_event
from revamp.models import MaudeEventRecord, MaudeIngestBundle


@pytest.fixture
def store() -> Iterator[SQLiteRepository]:
    repo = SQLiteRepository(":memory:")
    repo.init_schema()
    repo.upsert_maude_batch([_report("1"), _report("2"), _report("3", hidden=True)])
    yield repo
    repo.close()


def _report(key: str, *, hidden: bool = False) -> MaudeIngestBundle:
    event = MaudeEventRecord(
        mdr_report_key=key,
        date_received=date(2023, 1, 1),
        product_code="FRN",
        earliest_description="alarm",
        leakage_flagged=hidden,
    )
    return MaudeIngestBundle(event=event, raw_json={})


def _complete(repo: SQLiteRepository, status: str = "completed") -> None:
    repo.record_ingest_run("full", COMPLETE_SOURCE, status, metadata={"years": [2019, 2025]})


@pytest.mark.parametrize(
    "devices",
    [
        [{"device_report_product_code": "FRN", "manufacturer_d_name": "ICU"}],
        [{"device_report_product_code": "FRN", "pma_pmn_number": "K100001"}],
        [
            {"device_report_product_code": "ABC", "manufacturer_d_name": "OTHER"},
            {"device_report_product_code": "CBK", "manufacturer_d_name": "ICU"},
        ],
        [
            {"device_report_product_code": "ABC", "manufacturer_d_name": "OTHER"},
            {"manufacturer_d_name": "ICU", "openfda": {"device_class": "2", "product_code": "FRN"}},
        ],
    ],
)
def test_the_slim_copy_keeps_what_the_evaluation_reads_and_no_contact(devices: list) -> None:
    raw = {
        "mdr_report_key": "1",
        "date_received": "20230101",
        "manufacturer_name": "SITE",
        "manufacturer_contact_l_name": "Someone",
        "mdr_text": [
            {
                "mdr_text_key": "5",
                "text_type_code": "Description of Event or Problem",
                "text": "The alarm failed.",
            }
        ],
        "device": devices,
    }
    full = transform_maude_event(raw, allowed_product_codes=("FRN", "CBK", "OWB"))
    assert full is not None
    small = slim(full)
    assert extract_filed_oem_fields(small.raw_json) == extract_filed_oem_fields(raw)
    assert small.event == full.event
    assert small.event.earliest_description == "The alarm failed."
    assert "Someone" not in small.model_dump_json()
    assert small.texts == []


def test_the_summary_is_worked_out_once_until_the_data_changes(
    store: SQLiteRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = store.data_sha256()
    first = store.data_summary()
    assert first == (before, 2, 1)
    assert store.data_sha256() == before, "saving the summary is not a change to the data"

    reads: list[int] = []
    real = SQLiteRepository.data_sha256
    monkeypatch.setattr(
        SQLiteRepository, "data_sha256", lambda self: reads.append(1) or real(self)
    )
    assert store.data_summary() == first
    assert not reads
    store.upsert_maude_batch([_report("4", hidden=True)])
    assert store.data_summary() == (real(store), 2, 2)
    assert store.data_summary() == (real(store), 2, 2)
    assert len(reads) == 1


def test_a_write_during_the_count_is_not_missed(
    store: SQLiteRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = SQLiteRepository.count_events_by_quarantine

    def count_then_write(self: SQLiteRepository) -> tuple[int, int]:
        counts = real(self)
        monkeypatch.undo()
        self.upsert_maude_batch([_report("4")])
        return counts

    monkeypatch.setattr(SQLiteRepository, "count_events_by_quarantine", count_then_write)
    assert store.data_summary().searchable == 2
    assert store.data_summary() == (store.data_sha256(), 3, 1)


def test_only_a_finished_full_load_makes_the_database_complete(store: SQLiteRepository) -> None:
    assert store.complete_years() is None
    _complete(store, "running")
    assert store.complete_years() is None
    store.record_ingest_run("other", "fda_maude:bulk", "completed", metadata={"years": [1, 2]})
    assert store.complete_years() is None
    _complete(store)
    assert store.complete_years() == (2019, 2025)


def test_the_app_and_dossier_say_whether_the_reports_are_a_sample(store: SQLiteRepository) -> None:
    client = TestClient(create_app(store, Settings(_env_file=None)))
    health = client.get("/api/health").json()
    assert (health["searchable_reports"], health["hidden_reports"]) == (2, 1)
    assert health["complete_years"] is None
    caveat = build_dossier_payload(store, product_code="FRN").data_caveats[0]
    assert "Recall-Selected Sample" in caveat

    _complete(store)
    assert client.get("/api/health").json()["complete_years"] == [2019, 2025]
    caveats = build_dossier_payload(store, product_code="FRN").data_caveats
    assert "every FDA MAUDE report received in 2019-2025" in caveats[0]
    assert not any("Sample" in text for text in caveats)
