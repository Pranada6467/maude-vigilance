"""Export just the three public case studies for the offline-capable landing view."""

import json
from pathlib import Path

from revamp.db import create_repository
from revamp.db.repository import Repository
from revamp.models import SearchFilters

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "src"


def build_stories(repo: Repository) -> dict[str, dict]:
    """Read each case through the same cutoff rule as the workbench."""
    recalls = {recall.recall_number: recall for recall in repo.get_eval_recalls()}
    stories = {}
    for demo in json.loads((WEB / "demos.json").read_text()):
        key = demo["scope"]["k_number"]
        scope = SearchFilters(k_number=key, as_of_date=demo["asOfDate"])
        events = repo.get_asof_events(scope, limit=10_000)
        reason = recalls[demo["jumpContext"]["recallNumber"]].reason_for_recall
        if not events or not reason:
            raise ValueError(f"Missing public case data for {key}")
        events.sort(key=lambda event: (event.date_received, event.mdr_report_key))
        rows = [
            {
                "id": event.mdr_report_key,
                "date": event.date_received.isoformat(),
                "text": event.earliest_description,
            }
            for event in events
        ]
        stories[key] = {"rows": rows, "reason": reason}
    return stories


def main() -> None:
    repo = create_repository(f"sqlite:///{ROOT / 'data/revamp.db'}")
    stories = build_stories(repo)
    repo.close()
    (WEB / "stories.json").write_text(json.dumps(stories, indent=2) + "\n")


if __name__ == "__main__":
    main()
