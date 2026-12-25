"""Tests for the exact-quote check, rule-based cluster labels and the query parser."""

from __future__ import annotations

from datetime import date

import pytest

from revamp.models import EvidenceQuote, MaudeEventRecord, SearchFilters
from revamp.retrieval import clusters
from revamp.retrieval.labels import label_cluster
from revamp.retrieval.query_parser import parse_query_deterministic, sanitize_query
from revamp.retrieval.quotes import verify_cluster_quotes, verify_quote_span


def _make_event(
    mdr_key: str,
    description: str,
    *,
    dt: date = date(2023, 5, 10),
    product_problems: list[str] | None = None,
) -> MaudeEventRecord:
    return MaudeEventRecord(
        mdr_report_key=mdr_key,
        report_number=f"RPT-{mdr_key}",
        date_received=dt,
        event_type="Malfunction",
        product_code="FRN",
        pma_pmn_number="K182041",
        canonical_oem="CareFusion",
        brand_name="Alaris 8100",
        earliest_description=description,
        product_problems=product_problems or [],
    )


SOURCE = "Alaris 8100 showed IUI connector corrosion and error 240.4150 at PRT-00490-001."


@pytest.mark.parametrize(
    "quote",
    [
        "error 240.4151",
        "error 240.415 at",
        "Alaris 8101",
        "PRT-00490-002",
        "IUI CONNECTOR",
        "IUI  connector",
        "IUI\nconnector",
        "thermal runaway",
        "",
        "   ",
    ],
)
def test_a_quote_that_differs_by_one_character_is_not_exact(quote: str) -> None:
    assert verify_quote_span(quote, SOURCE) == (False, 0, 0)


def _quote(text: str, key: str = "MDR1", start: int = 0, end: int = 0) -> EvidenceQuote:
    return EvidenceQuote(
        mdr_report_key=key,
        date_received=date(2023, 5, 10),
        quote=text,
        char_start=start,
        char_end=end,
        verified=True,
    )


def test_quotes_are_rechecked_against_the_report_they_cite() -> None:
    events = {
        "MDR1": _make_event("MDR1", "alarm then alarm"),
        "MDR2": _make_event("MDR2", "no such words"),
    }
    # Every input claims to be verified already, and only a match in the cited report counts.
    checked = verify_cluster_quotes(
        [_quote("alarm"), _quote("alarm", start=11, end=16), _quote("alarm", start=3, end=8)]
        + [_quote("alarm", "MDR2"), _quote("alarm", "UNKNOWN"), _quote(" ")],
        events,
    )
    assert [q.verified for q in checked] == [True, True, True, False, False, False]
    # Correct offsets are kept, and wrong ones are replaced by a real match.
    assert [(q.char_start, q.char_end) for q in checked[:3]] == [(0, 5), (11, 16), (0, 5)]


def test_an_inexact_quote_is_never_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    quotes = [_quote("alarm then alarm"), _quote("alarm then silence")]
    monkeypatch.setattr(clusters, "label_cluster", lambda *_: ("Alarm", "", quotes))
    [cluster] = clusters.build_failure_clusters([_make_event("MDR1", "alarm then alarm")])
    assert [quote.quote for quote in cluster.quotes] == ["alarm then alarm"]


def test_deterministic_cluster_labels_prune_fda_boilerplate() -> None:
    boilerplate_words = {
        "device",
        "reported",
        "customer",
        "patient",
        "event",
        "problem",
        "occurred",
        "stated",
        "additional",
    }
    ev_no_prob = _make_event(
        "MDR1",
        "Customer reported device problem with IUI connector corrosion and error 240.4150.",
        product_problems=[],
    )
    label, summary, quotes = label_cluster(
        [ev_no_prob],
        top_codes=["240.4150"],
        top_terms=[
            "device",
            "reported",
            "customer",
            "patient",
            "event",
            "problem",
            "occurred",
            "stated",
            "additional",
            "iui",
            "connector",
            "corrosion",
        ],
    )
    label_words = {w.strip("()—/,:;.").lower() for w in label.split()}
    assert label_words.isdisjoint(boilerplate_words)
    assert "IUI connector" in label
    assert "Corrosion" in label
    assert "240.4150" in label
    assert quotes and all(q.verified for q in quotes)
    assert "often mentioned: connector, corrosion, iui connector" in summary

    # Product problem titles also prune FDA boilerplate ("Connection Problem" -> "Connection")
    ev_with_prob = _make_event(
        "MDR2",
        "Stuck keypad membrane unresponsive during rate programming.",
        product_problems=["Device Key or Button Problem"],
    )
    label2, _, _ = label_cluster(
        [ev_with_prob],
        top_codes=[],
        top_terms=["reported", "customer", "keypad", "membrane"],
    )
    label2_words = {w.strip("()—/,:;.").lower() for w in label2.split()}
    assert label2_words.isdisjoint(boilerplate_words)
    assert "Keypad" in label2

    # All-boilerplate keywords fall back gracefully to generic engineering title
    label3, _, _ = label_cluster(
        [_make_event("MDR3", "Customer stated an event occurred.", product_problems=[])],
        top_codes=[],
        top_terms=list(boilerplate_words),
    )
    assert label3 == "No single failure named"


@pytest.mark.parametrize(
    ("query", "expected_date"),
    [
        ("Alaris 8100 before 2024", date(2024, 1, 1)),
        ("Alaris 8100 as of Q2 2023", date(2023, 7, 1)),
        ("Alaris 8100 before Q1 2024", date(2024, 1, 1)),
        ("Alaris 8100 prior to 2023-Q3", date(2023, 7, 1)),
        ("Alaris 8100 prior to 2023-08-16", date(2023, 8, 16)),
        ("Alaris 8100 as of Aug 2023", date(2023, 9, 1)),
        ("Alaris 8100 before 2023-08", date(2023, 8, 1)),
        ("Alaris 8100 as of 2023", date(2024, 1, 1)),
    ],
)
def test_deterministic_richer_date_phrases(query: str, expected_date: date) -> None:
    parsed = parse_query_deterministic(query)
    assert parsed.as_of_date == expected_date
    assert "8100" in parsed.exact_codes


def test_deterministic_exclusions_and_codes() -> None:
    parsed = parse_query_deterministic(
        "Alaris K182041 product code FRN error 240.4150 PRT-00490-001 "
        "excluding battery not software prior to 2023-08-16"
    )
    assert parsed.k_number == "K182041"
    assert parsed.product_code == "FRN"
    assert parsed.brand_or_oem == "BECTON DICKINSON"
    assert parsed.as_of_date == date(2023, 8, 16)
    assert "240.4150" in parsed.exact_codes
    assert "PRT-00490-001" in parsed.exact_codes
    assert "battery" in parsed.exclude_terms
    assert "software" in parsed.exclude_terms
    assert "2023-08-16" not in parsed.exclude_terms
    assert "battery" not in parsed.query_text.lower()
    assert "software" not in parsed.query_text.lower()

    # Conjunction list inside excluding clause
    parsed_list = parse_query_deterministic("IUI connector excluding battery and software")
    assert parsed_list.exclude_terms == ["battery", "software"]

    # Failure prose ("alarm may not sound") must NOT become an exclusion
    parsed_prose = parse_query_deterministic("Alaris 8100 occlusion alarm may not sound")
    assert parsed_prose.exclude_terms == []


CALLER_CUTOFF = date(2022, 1, 1)


@pytest.mark.parametrize(
    "query",
    [
        # Cutoff phrases the parser turns into a later as_of_date
        "battery failures before 2025",
        "battery failures as of 2024-06-01",
        "battery failures through Q3 2023",
        "battery failures until March 2022",
        # Date mentions that are not cutoffs but ask for reports past the caller's bound
        "battery failures in 2024",
        "events in 2024",
        "events after 2023",
        "events after 2021",
        "events since 2022-01-01",
        "events during Q1 2023",
        "events in early 2023",
        "events from 2020 to 2024",
        "events between Jan 2021 and Mar 2023",
        "events in 2021-2024",
    ],
)
def test_deterministic_parser_never_widens_caller_as_of_date(query: str) -> None:
    parsed = parse_query_deterministic(query, defaults=SearchFilters(as_of_date=CALLER_CUTOFF))
    assert parsed.as_of_date == CALLER_CUTOFF
    assert len(parsed.scope_notes) == 1, parsed.scope_notes
    assert "2022-01-01" in parsed.scope_notes[0]


@pytest.mark.parametrize(
    "query",
    [
        "events in 2021",
        "events after 2020",
        "events since 2021",
        "events from 2019 to 2021",
        "error 2024.5 on model 8100",
        "failed after 2024.5 hours",
    ],
)
def test_date_mentions_inside_caller_window_raise_no_conflict(query: str) -> None:
    parsed = parse_query_deterministic(query, defaults=SearchFilters(as_of_date=CALLER_CUTOFF))
    assert parsed.as_of_date == CALLER_CUTOFF
    assert parsed.scope_notes == []


def test_parsed_dates_still_narrow_caller_as_of_date() -> None:
    caller = SearchFilters(as_of_date=date(2024, 1, 1))

    parsed = parse_query_deterministic("battery failures before 2022", defaults=caller)
    assert parsed.as_of_date == date(2022, 1, 1)
    assert parsed.scope_notes == []


def test_parsed_dates_apply_unchanged_without_caller_as_of_date() -> None:
    parsed = parse_query_deterministic(
        "battery failures in 2024 before 2025", defaults=SearchFilters(limit=10)
    )
    assert parsed.as_of_date == date(2025, 1, 1)
    assert parsed.scope_notes == []


def test_query_cannot_replace_explicit_entity_or_event_scope() -> None:
    caller = SearchFilters(
        k_number="K162877",
        product_code="FRN",
        brand_or_oem="CareFusion",
        event_types=["Death"],
        exclude_terms=["battery"],
    )
    res = parse_query_deterministic(
        "K191022 product code OWB only injuries oem: Philips excluding software",
        defaults=caller,
    )
    assert res.k_number == "K162877"
    assert res.product_code == "FRN"
    assert res.brand_or_oem == "CareFusion"
    assert res.event_types == ["Death"]
    assert res.exclude_terms == ["battery", "software"]
    notes = "\n".join(res.scope_notes)
    for rejected in ("K191022", "OWB", "Philips", "Injury"):
        assert rejected in notes
    assert len(res.scope_notes) == 4


def test_query_fills_unset_scope_and_narrows_event_types() -> None:
    res = parse_query_deterministic(
        "K162877 product code FRN only deaths",
        defaults=SearchFilters(event_types=["Death", "Injury"]),
    )
    assert res.k_number == "K162877"
    assert res.product_code == "FRN"
    assert res.event_types == ["Death"]
    assert res.scope_notes == []


@pytest.mark.parametrize("invalid", ["2024-02-30", "2024/02/30", "2023-13"])
def test_an_impossible_date_is_refused_not_ignored(invalid: str) -> None:
    with pytest.raises(ValueError, match="not a valid date"):
        parse_query_deterministic(f"pump as of {invalid}")


def test_sanitize_query_strips_control_characters_and_caps_length() -> None:
    dirty = "\x00\x07\x1b[31mAlaris 8100\u200b error\t240.4150\x1b[0m\n"
    assert sanitize_query(dirty) == "Alaris 8100 error 240.4150"
    assert len(sanitize_query("a" * 5000)) == 2000


@pytest.mark.parametrize(
    ("query", "oem"),
    [
        ("Alaris 8100 door latch", "BECTON DICKINSON"),
        ("Smiths Medical occlusion alarm", "SMITHS MEDICAL"),
        ("Dräger ventilator battery", "DRAEGERWERK"),
        ("Drager ventilator battery", "DRAEGERWERK"),
        ("pump battery", None),
    ],
)
def test_a_manufacturer_in_the_query_uses_the_stored_canonical_name(
    query: str, oem: str | None
) -> None:
    assert parse_query_deterministic(query).brand_or_oem == oem
