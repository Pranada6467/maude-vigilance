from datetime import date

from revamp.api.routes import narrative_groups
from revamp.models import MaudeEventRecord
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
