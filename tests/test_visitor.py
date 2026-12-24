from datetime import date
from types import SimpleNamespace

from fastapi.testclient import TestClient

from revamp.api.app import create_app
from revamp.api.routes import narrative_groups
from revamp.config import Settings
from revamp.db import create_repository
from revamp.models import MaudeEventRecord, SearchHit, SearchResponse
from revamp.retrieval.labels import failure_themes, label_cluster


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
