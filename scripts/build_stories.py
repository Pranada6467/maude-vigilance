"""Export just the three public case studies for the offline-capable landing view."""

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "src"


def main() -> None:
    db = sqlite3.connect(f"file:{ROOT / 'data/revamp.db'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    stories = {}
    for demo in json.loads((WEB / "demos.json").read_text()):
        key = demo["scope"]["k_number"]
        rows = db.execute(
            """SELECT mdr_report_key AS id, date_received AS date, earliest_description AS text
               FROM maude_events WHERE pma_pmn_number = ? AND date_received < ?
               AND leakage_flagged = 0 ORDER BY date_received, mdr_report_key""",
            (key, demo["asOfDate"]),
        ).fetchall()
        reason = db.execute(
            "SELECT reason_for_recall FROM recall_events WHERE recall_number = ?",
            (demo["jumpContext"]["recallNumber"],),
        ).fetchone()
        if not rows or not reason:
            raise ValueError(f"Missing public case data for {key}")
        stories[key] = {"rows": list(map(dict, rows)), "reason": reason[0]}
    db.close()
    (WEB / "stories.json").write_text(json.dumps(stories, indent=2) + "\n")


if __name__ == "__main__":
    main()
