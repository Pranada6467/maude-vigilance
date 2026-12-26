"""Hold the project's words to what its data can show.

Each test covers a claim or caveat a reader sees. `docs/EVIDENCE.md` lists which test backs which
claim.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from revamp.db.shared import build_timeline
from revamp.dossier.renderer import DEFAULT_DATA_CAVEATS
from revamp.eval.report import FULL, SAMPLE, Publication, render_published_block

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import measure_facts  # noqa: E402

# EVIDENCE.md is left out because it quotes withdrawn claims in order to explain them.
USER_FACING = [
    ROOT / "README.md",
    ROOT / "SPEC.md",
    ROOT / "pyproject.toml",
    ROOT / "web/index.html",
    *(p for p in sorted((ROOT / "docs").glob("*.md")) if p.name != "EVIDENCE.md"),
    *sorted((ROOT / "src/revamp/api").glob("*.py")),
    *sorted((ROOT / "src/revamp/dossier").rglob("*.*")),
    *(p for p in sorted((ROOT / "web/src").rglob("*.ts*")) if ".test." not in p.name),
]

# Withdrawn because the sample was picked around recalls, so it cannot support them.
WITHDRAWN = {
    "recall prediction": r"pre-?recall\s+(?:hardware\s+failure\s+)?intelligence",
    "lead time before a recall": r"lead[\s_-]times?\b|months of prior reports|precursor",
    "regulatory attestation": r"\bPSUR\b|\bCER\b|attest",
    "quotes called verified rather than exact": r"verified (?:span|quote|verbatim|failure)",
    "strictly ordered text keys": r"strictly (?:monotonic|increasing)",
}


@pytest.mark.parametrize("claim", WITHDRAWN)
def test_withdrawn_claims_stay_out_of_user_facing_text(claim: str) -> None:
    pattern = re.compile(WITHDRAWN[claim], re.IGNORECASE)
    found = [
        f"{path.relative_to(ROOT)}:{number}: {line.strip()[:120]}"
        for path in USER_FACING
        if path.suffix != ".pyc"
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert not found, "\n".join(found)


def test_every_surface_that_shows_counts_says_the_reports_are_a_sample() -> None:
    assert "recall-selected sample" in DEFAULT_DATA_CAVEATS[0].lower()
    for name in (
        "README.md",
        "src/revamp/api/app.py",
        "src/revamp/dossier/renderer.py",
        "src/revamp/dossier/templates/dossier.html",
        "web/src/App.tsx",
        "web/src/Stories.tsx",
        "web/src/components/TimelineChart.tsx",
    ):
        assert "sample" in (ROOT / name).read_text(encoding="utf-8").lower(), name


def test_timeline_keeps_empty_months_and_never_changes_a_count() -> None:
    rows = [
        {"period": "2020-11", "event_type": "Injury", "cnt": 2},
        {"period": "2020-11", "event_type": "", "cnt": 1},
        {"period": "2021-02", "event_type": "Malfunction", "cnt": 4},
    ]
    buckets = build_timeline(rows)
    assert [(b.period, b.count) for b in buckets] == [
        ("2020-11", 3),
        ("2020-12", 0),
        ("2021-01", 0),
        ("2021-02", 4),
    ]
    assert buckets[0].event_types == {"Injury": 2, "Unknown": 1}
    assert build_timeline([]) == []


@pytest.mark.parametrize("kept", [FULL, SAMPLE], ids=["full", "sample"])
def test_each_page_shows_exactly_its_published_run(kept: Publication) -> None:
    report = kept.load()
    assert report is not None
    assert report.git_dirty is False
    assert report.embedder is not None and report.embedder.backend == "fastembed-onnx"
    shown = (ROOT / kept.document).read_text(encoding="utf-8")
    assert render_published_block(report, kept.data) in shown


def _facts() -> dict[str, Any]:
    return json.loads(measure_facts.FACTS.read_text(encoding="utf-8"))


def test_documents_quote_the_measured_facts() -> None:
    facts = _facts()
    assert measure_facts.render(facts) in (ROOT / "SPEC.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    total = sum(facts["openfda"]["reports_by_code"].values())
    assert f"holds {facts['full_database']['reports']:,} reports" in readme
    assert f"roughly {total / 1e6:.1f} million" in readme
    assert f"{facts['sample_database']['reports']:,}-report sample" in readme
    for kept, name in ((FULL, "full_database"), (SAMPLE, "sample_database")):
        published = kept.load()
        assert published is not None and published.db_sha256 == facts[name]["content_sha256"]


def test_the_facts_are_still_true_of_the_released_database() -> None:
    sample = measure_facts.DATABASES["sample_database"]
    if not sample.is_file():
        pytest.skip("The released database is not in this checkout.")
    measured = measure_facts.measure_database(sample)
    if measured["content_sha256"] != _facts()["sample_database"]["content_sha256"]:
        pytest.skip("This checkout holds a different database.")
    assert measured == _facts()["sample_database"]


@pytest.mark.parametrize(
    "document", ["README.md", "SPEC.md", *(f"docs/{p.name}" for p in (ROOT / "docs").glob("*.md"))]
)
def test_every_file_and_test_a_document_names_exists(document: str) -> None:
    text = (ROOT / document).read_text(encoding="utf-8")
    paths = re.findall(r"`((?:src|tests|scripts|db|docs|web/src)/[\w./-]+)`", text)
    links = re.findall(r"\]\((?!http)([^)#]+)\)", text)
    missing = [path for path in paths if not (ROOT / path).exists()]
    missing += [link for link in links if not ((ROOT / document).parent / link).exists()]
    assert not missing
    suites = "\n".join(
        path.read_text(encoding="utf-8")
        for path in [*(ROOT / "tests").glob("*.py"), *(ROOT / "web/src").rglob("*.test.tsx")]
    )
    assert not [name for name in re.findall(r"`(test_\w+)`", text) if f"def {name}(" not in suites]
