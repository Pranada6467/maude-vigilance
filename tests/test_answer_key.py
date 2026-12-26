"""The answer key must stay complete, balanced and in step with its published result."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

DOCS = Path(__file__).parents[1] / "docs"


def test_the_key_and_its_result_cover_the_same_recalls() -> None:
    recalls = json.loads((DOCS / "answer-key.json").read_text(encoding="utf-8"))["recalls"]
    result = json.loads((DOCS / "answer-key-result.json").read_text(encoding="utf-8"))
    assert Counter(r["product_code"] for r in recalls) == {"FRN": 16, "CBK": 16, "OWB": 16}
    assert all("2019" <= r["began"][:4] <= "2025" for r in recalls)
    grades = Counter(grade for r in recalls for grade in r["grades"].values())
    assert grades == {0: 1071, 1: 338, 2: 221}
    for recall in recalls:
        assert recall["grades"].keys() == recall["reports"].keys()
    for table in result.values():
        assert [row["id"] for row in table["per_recall"]] == [r["id"] for r in recalls]
