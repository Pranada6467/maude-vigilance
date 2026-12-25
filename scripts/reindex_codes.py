#!/usr/bin/env python3
"""Recalculate the device codes stored with each report, using the current extractor.

Only the stored codes and their keyword index change. Reports, dates, leakage flags, recall links
and embeddings are left as they are. Running it twice changes nothing the second time.

    uv run python scripts/reindex_codes.py data/revamp.db
"""

from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from revamp.ingest.codes import index_codes


def reindex(path: Path) -> dict[str, int]:
    """Update the SQLite database at `path` in one transaction and count what changed."""
    # `mode=rw` refuses to create an empty database when the path is wrong.
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=rw", uri=True)) as conn, conn:
        rows = conn.execute(
            "SELECT mdr_report_key, earliest_description, model_number, catalog_number, "
            "pma_pmn_number, extracted_codes_json FROM maude_events"
        ).fetchall()
        before: set[str] = set()
        after: set[str] = set()
        changes = []
        for key, *fields, stored in rows:
            old, new = json.loads(stored), index_codes(*fields)
            before.update(old)
            after.update(new)
            if old != new:
                changes.append((json.dumps(new), " ".join(new), key))
        conn.executemany(
            "UPDATE maude_events SET extracted_codes_json = ?, extracted_codes_text = ? "
            "WHERE mdr_report_key = ?",
            changes,
        )
        # Hidden reports are not in the keyword index, and this does not add them.
        conn.executemany(
            "UPDATE maude_events_fts SET extracted_codes_text = ? WHERE mdr_report_key = ?",
            [(text, key) for _, text, key in changes],
        )
        if changes:  # Tells a running app that its published evaluation may no longer apply.
            conn.execute(
                "CREATE TABLE IF NOT EXISTS data_revision "
                "(id INTEGER PRIMARY KEY, revision INTEGER NOT NULL)"
            )
            conn.execute(
                "INSERT INTO data_revision (id, revision) VALUES (1, 1) "
                "ON CONFLICT (id) DO UPDATE SET revision = data_revision.revision + 1"
            )
    return {
        "reports": len(rows),
        "reports_changed": len(changes),
        "codes_removed": len(before - after),
        "codes_added": len(after - before),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: reindex_codes.py DATABASE")
    print(json.dumps(reindex(Path(sys.argv[1])), indent=1))
