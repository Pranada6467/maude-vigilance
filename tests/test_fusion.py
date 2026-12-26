"""Rules for combining keyword and meaning scores, and for support between similar reports."""

from __future__ import annotations

import numpy as np
import pytest

from revamp.db.sqlite_store import SQLiteRepository
from revamp.ingest.maude import transform_maude_event
from revamp.models import SearchFilters
from revamp.retrieval import fusion
from revamp.retrieval.embeddings import DeterministicHashEmbedder, backfill_embeddings
from revamp.retrieval.fusion import combine, failure_wording, share_with_neighbors, standardize
from revamp.retrieval.hybrid import HybridRetriever


@pytest.mark.parametrize(
    ("notice", "kept"),
    [
        (
            "The pump is intended for infusion of fluids. The door latch may break, "
            "which could lead to serious injury.",
            "The door latch break, .",
        ),
        ("There is a potential for the battery to overheat.", "the battery to overheat."),
        # What a person types stays as typed.
        ("keypad does not respond", "keypad does not respond"),
        # Nothing useful would be left, so nothing is removed.
        ("May result in death", "May result in death"),
        # A notice made only of device description is better than an empty query.
        ("The pump is intended for infusion.", "The pump is intended for infusion."),
    ],
)
def test_a_notice_is_cut_down_to_its_failure(notice: str, kept: str) -> None:
    assert failure_wording(notice) == kept


def test_meaning_counts_twice_as_much_as_keywords() -> None:
    keyword, meaning = {"A": 9.0, "B": 1.0}, {"A": 0.1, "B": 0.2}
    assert combine({"bm25": keyword}, ["A", "B"]).tolist() == pytest.approx([1, -1])
    assert combine({"dense": meaning}, ["A", "B"]).tolist() == pytest.approx([-2, 2])
    both = combine({"bm25": keyword, "dense": meaning}, ["A", "B"])
    assert both.tolist() == pytest.approx([-1, 1])


def test_a_report_missing_from_a_channel_gets_its_lowest_score() -> None:
    keys = ["A", "B", "C"]
    low = combine({"dense": {"A": 0.9, "B": 0.5}}, keys)
    assert low[2] == pytest.approx(low[1]) and low[0] > low[1]
    unmatched = combine({"bm25": {"A": 9.0, "B": 5.0}}, keys)
    assert unmatched[0] > unmatched[1] > unmatched[2]


def test_equal_scores_do_not_divide_by_zero() -> None:
    assert standardize(np.ones(3)).tolist() == [0, 0, 0]


def test_a_report_rises_when_the_reports_like_it_match() -> None:
    # Two groups of near copies. LONER matches as well as GOOD does, but nothing like it matches.
    vectors = np.array([[1, 0.1], [1, 0.0], [1, -0.1], [0.1, 1], [0.0, 1], [-0.1, 1]], float)
    scores = np.array([2.0, 2.0, 0.5, 2.0, 0.0, 0.0])
    shared = share_with_neighbors(scores, vectors, list("abcdef"))
    good, missed, loner = shared[0], shared[2], shared[3]
    assert good > loner
    assert missed > loner


def test_filing_a_narrative_again_changes_no_ranking() -> None:
    vectors = np.array([[1, 0.1], [1, 0.0], [0.1, 1], [0.0, 1]], float)
    scores = np.array([1.0, 0.8, 1.1, 0.2])
    once = share_with_neighbors(scores, vectors, list("abcd"))
    # "c" is filed twenty more times. It must not climb over "a" by agreeing with itself.
    copied = share_with_neighbors(
        np.append(scores, [1.1] * 20),
        np.vstack([vectors, [vectors[2]] * 20]),
        list("abcd" + "c" * 20),
    )
    assert np.argsort(-once).tolist() == np.argsort(-copied[:4]).tolist()
    assert np.ptp(copied[4:]) == pytest.approx(0)


def test_a_much_copied_narrative_does_not_drown_out_other_neighbours() -> None:
    # MIDDLE reads equally like a report that matches and one that does not. OTHER is further off.
    vectors = np.array([[1, 0], [0, 1], [1, 1], [-1, -1]], float)
    scores = np.array([2.0, -2.0, 0.0, 0.0])
    copied = share_with_neighbors(
        np.append(scores, [-2.0] * 20),
        np.vstack([vectors, [vectors[1]] * 20]),
        list("abcd" + "b" * 20),
    )
    matches, misses, middle = copied[0], copied[1], copied[2]
    assert middle - misses == pytest.approx(matches - middle)


def test_support_is_not_shared_between_fewer_than_three_reports() -> None:
    scores = np.array([2.0, 1.0])
    assert share_with_neighbors(scores, np.eye(2), ["a", "b"]).tolist() == [2.0, 1.0]


def test_stored_vectors_are_returned_at_unit_length_and_bad_ones_are_left_out() -> None:
    repo = SQLiteRepository(":memory:")
    try:
        repo.init_schema()
        repo.upsert_embeddings({"good": [3.0, 4.0], "other": [1.0, 0.0]}, model_name="m")
        found = repo.get_embeddings(["good", "absent", "good"], 2)
        assert list(found) == ["good"]
        assert found["good"].tolist() == pytest.approx([0.6, 0.8])
        assert repo.get_embeddings(["good"], 3) == {}
    finally:
        repo.close()


@pytest.fixture
def repo():
    repo = SQLiteRepository(":memory:")
    repo.init_schema()
    yield repo
    repo.close()


def _store(repo: SQLiteRepository, embedder: DeterministicHashEmbedder, texts: dict) -> None:
    repo.upsert_maude_batch(
        [
            transform_maude_event(
                {
                    "mdr_report_key": key,
                    "date_received": "20200101",
                    "device": [{"device_report_product_code": "FRN"}],
                    "mdr_text": [
                        {
                            "mdr_text_key": str(number),
                            "text_type_code": "Description of Event or Problem",
                            "text": text,
                        }
                    ],
                }
            )
            for number, (key, text) in enumerate(texts.items(), 1)
        ]
    )
    backfill_embeddings(repo, embedder)


def test_only_hybrid_search_adds_the_cleaned_notice(repo: SQLiteRepository) -> None:
    class Recorder(DeterministicHashEmbedder):
        asked: list[str] = []

        def embed_query(self, text: str) -> list[float]:
            self.asked.append(text)
            return super().embed_query(text)

    embedder = Recorder(dim=64)
    _store(repo, embedder, {"A": "The door latch broke."})
    search = HybridRetriever(repo, embedder=embedder).search
    notice = SearchFilters(query_text="There is a potential for the door latch to break.")
    search(notice, mode="dense")
    assert embedder.asked == [notice.query_text]
    embedder.asked.clear()
    search(notice)
    assert embedder.asked == [notice.query_text, "the door latch to break."]


def test_hybrid_search_uses_support_from_similar_reports(repo: SQLiteRepository) -> None:
    class Fixed(DeterministicHashEmbedder):
        vectors = {
            "alpha one": [0.80, 0.60, 0.0],
            "alpha two": [0.80, 0.59, 0.1],
            "alpha three": [0.80, 0.61, -0.1],
            "lone": [0.81, 0.0, 0.59],
            "far one": [0.0, 0.1, 1.0],
            "far two": [0.0, 0.0, 1.0],
            "far three": [0.1, 0.0, 1.0],
            "query": [1.0, 0.0, 0.0],
        }

        def embed_texts(self, texts):
            return [self.vectors[text] for text in texts]

        def embed_query(self, text: str) -> list[float]:
            return self.vectors[text]

    embedder = Fixed(dim=3)
    _store(repo, embedder, {t: t for t in Fixed.vectors if t != "query"})
    search = HybridRetriever(repo, embedder=embedder).search
    filters = SearchFilters(query_text="query")
    assert search(filters, mode="dense").hits[0].mdr_report_key == "lone"
    assert search(filters).hits[0].mdr_report_key.startswith("alpha")


def test_scores_of_reports_without_codes_stay_between_the_code_tiers(
    repo: SQLiteRepository,
) -> None:
    embedder = DeterministicHashEmbedder(dim=64)
    _store(
        repo,
        embedder,
        {
            "CODE": "The nurse saw no alarm and no occlusion. Error 240.4150 was shown.",
            "PROSE": "Alarm: occlusion. The occlusion alarm sounded, occlusion alarm.",
            "OTHER": "The pump was returned for cleaning.",
        },
    )
    filters = SearchFilters(query_text="occlusion alarm 240.4150")
    hits = HybridRetriever(repo, embedder=embedder).search(filters).hits
    assert hits[0].mdr_report_key == "CODE"
    assert "negation_penalty" in hits[0].channel_scores
    assert hits[0].score > 1 > hits[1].score


def test_a_large_ranking_is_worked_out_in_blocks_with_the_same_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(7)
    texts = [str(i) for i in rng.integers(0, 90, 200)]
    by_text = {text: rng.normal(size=16).astype(np.float32) for text in set(texts)}
    vectors, scores = np.vstack([by_text[text] for text in texts]), rng.normal(size=200)
    whole = share_with_neighbors(scores, vectors, texts)
    monkeypatch.setattr(fusion, "_WHOLE_MATRIX", 10)
    monkeypatch.setattr(fusion, "_BLOCK", 7)
    assert share_with_neighbors(scores, vectors, texts) == pytest.approx(whole, abs=1e-5)
