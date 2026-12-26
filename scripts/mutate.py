#!/usr/bin/env python3
"""Break one rule at a time and check that the test suite notices.

Each mutant is a single edit that weakens a cutoff, leakage, evaluation-label, code or quote rule.
A mutant is "killed" when at least one test fails, and "survived" when the suite still passes, which
means nothing protects that rule. The working tree is never edited: every mutant runs in a temporary
copy of the tracked files.

    uv run python scripts/mutate.py              # all mutants, six at a time
    uv run python scripts/mutate.py cutoff G3    # only mutants whose name contains one of these

Exits non-zero when a mutant survives, or when its original text is no longer in the source (update
the mutant in the same change as the code it targets).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKERS = 6
# Chrome can time out while many copies run at once, which would count as catching any mutant.
_OPTIONS = (
    "-p",
    "no:cacheprovider",
    "--deselect",
    "tests/test_api_dossier.py::test_real_headless_chrome_pdf_export",
)
# The files that hold most rules run first, so that most mutants die within a second or two.
_TEST_ORDER = (
    "tests/test_rules.py",
    "tests/test_codes.py",
    "tests/test_query_and_quotes.py",
    "tests/test_g2_g3_integrity.py",
    "tests/test_claims.py",
    "tests",
)

STORE = "src/revamp/db/repository.py"
SQLITE = "src/revamp/db/sqlite_store.py"
SHARED = "src/revamp/db/shared.py"
CODES = "src/revamp/ingest/codes.py"
H9 = "src/revamp/ingest/h9_parser.py"
LEAKAGE = "src/revamp/ingest/leakage.py"
MAUDE = "src/revamp/ingest/maude.py"
BENCHMARK = "scripts/build_benchmark.py"
FETCH = "scripts/fetch_benchmark_data.py"
FULL = "scripts/build_full_database.py"
RECALLS = "src/revamp/ingest/recalls.py"
LINKAGE = "src/revamp/ingest/linkage.py"
LABELS = "src/revamp/retrieval/labels.py"
FUSION = "src/revamp/retrieval/fusion.py"
OPENFDA = "src/revamp/ingest/openfda.py"
WATERMARKS = "src/revamp/ingest/watermarks.py"
DATASET = "src/revamp/eval/dataset.py"
ABLATION = "src/revamp/eval/ablation.py"
GATES = "src/revamp/eval/gates.py"
OEM = "src/revamp/eval/oem_diagnostics.py"
RUNNER = "src/revamp/eval/runner.py"
CLUSTERS = "src/revamp/retrieval/clusters.py"
HYBRID = "src/revamp/retrieval/hybrid.py"
QUOTES = "src/revamp/retrieval/quotes.py"
PARSER = "src/revamp/retrieval/query_parser.py"
EVIDENCE = "src/revamp/evidence.py"
RENDERER = "src/revamp/dossier/renderer.py"
ROUTES = "src/revamp/api/routes.py"


@dataclass(frozen=True)
class Mutant:
    name: str
    path: str
    old: str
    new: str


# The audit of 9d74ea6 had 23 mutants. Four of them are not listed separately, because the code
# they broke is gone: two changed the withdrawn "months of prior reports" figure, and the search,
# timeline and evaluation cutoffs, once separate, are now the one rule in `Repository._visible`.
MUTANTS = [
    Mutant("copies: lose repeats", ROUTES, ".append(index)", ".clear()"),
    Mutant("copies: merge missing text", ROUTES, "words or alone", "words"),
    Mutant(
        "copies: comparison stops at the page",
        ROUTES,
        "max(filters.limit, COMPARE_DEPTH)",
        "filters.limit",
    ),
    Mutant(
        "copies: comparison renumbers ranks",
        ROUTES,
        "rank for rank, hit in enumerate(mode_resp.hits, start=1)",
        "rank for rank, hit in enumerate(mode_resp.hits, start=0)",
    ),
    Mutant(
        "names: a rare theme names a group",
        LABELS,
        "THEME_MIN_SHARE = 0.3",
        "THEME_MIN_SHARE = 0.2",
    ),
    Mutant(
        "names: other groups are ignored",
        LABELS,
        "here - 0.5 * share(pattern, others)",
        "here",
    ),
    Mutant(
        "names: the clearance number counts as a code",
        LABELS,
        " and not _CLEARANCE_NUMBER.fullmatch(key)",
        "",
    ),
    Mutant(
        "cutoff: a clearance shows before it was decided",
        STORE,
        '" AND decision_date < ?"',
        '" AND ? IS NOT NULL"',
    ),
    Mutant(
        "scope: a product widens to its manufacturer",
        STORE,
        "            brand_or_oem=name or None,\n",
        "            brand_or_oem=self.name_scope(name.split()[0]).text if is_maker else None,\n",
    ),
    Mutant(
        "scope: only one of several makers is named",
        STORE,
        'row["name"] for row in makers if row["name"])\n        total',
        'row["name"] for row in makers[:1] if row["name"])\n        total',
    ),
    Mutant(
        "scope: a model borrows its maker's recalls",
        EVIDENCE,
        'named.text if named.is_manufacturer and not k_number else',
        'entity.canonical_oem if not k_number else',
    ),
    Mutant(
        "recalls: a firm loses those of clearances it filed under",
        SHARED,
        "if shared := [k for k in listed if k in wanted]:",
        "if not scope.manufacturer and (shared := [k for k in listed if k in wanted]):",
    ),
    Mutant(
        "recalls: a generic brand links one",
        SHARED,
        ' or family in GENERIC_WORDS:',
        ':',
    ),
    Mutant(
        "recalls: a family links those of another model",
        SHARED,
        'and after and after <= GENERIC_WORDS',
        'and after and after & GENERIC_WORDS',
    ),
    Mutant(
        "recalls: the maker's name counts as a family",
        SHARED,
        '        if family not in maker and after and',
        '        if after and',
    ),
    Mutant(
        "recalls: a list of models counts as its first",
        SHARED,
        '[first, *more[1:].split("/")]',
        '[first]',
    ),
    Mutant(
        "recalls: a fragment of a brand links one",
        STORE,
        '            if key and not manufacturer and (\n',
        '            if key or (\n',
    ),
    Mutant(
        "recalls: a clearance and an unrelated name share them",
        STORE,
        'if k_number and typed and not rows:',
        'if False:',
    ),
    Mutant(
        "scope: reports under another firm's clearance are lost",
        STORE,
        '"raw_manufacturer": filters.filed_as}',
        '"raw_manufacturer": []}',
    ),
    Mutant(
        "scope: the title's firm files everything it matches",
        STORE,
        '            and (owner == name or',
        '            and (True or',
    ),
    Mutant(
        "search: a second brand filter is ignored",
        PARSER,
        '    if _OEM_CLAUSE_RE.search(cleaned):',
        '    if not oem_m and _OEM_CLAUSE_RE.search(cleaned):',
    ),
    Mutant(
        "search: a K-number filter is also searched",
        PARSER,
        '    if k_match:  # It',
        '    if False:  # It',
    ),
    Mutant(
        "recalls: part of a longer name links one",
        SHARED,
        'tuple(name) in _pairs(text, len(name))',
        '" ".join(name) in " ".join(text)',
    ),
    Mutant(
        "recalls: another maker with the same brand links one",
        SHARED,
        ' if owner.strip().lower() == maker]',
        ']',
    ),
    Mutant(
        "search: a filter is also searched as words",
        PARSER,
        "query_text=cleaned,",
        "query_text=cleaned or text,",
    ),
    Mutant(
        "search: a brand filter without a name is ignored",
        PARSER,
        '    if _OEM_CLAUSE_RE.search(cleaned):',
        '    if False:',
    ),
    Mutant(
        "report: an ingestion run goes unnoticed",
        STORE,
        "            self.mark_changed(session)\n\n",
        "\n",
    ),
    Mutant(
        "scope: a name in raw text is not resolved",
        ROUTES,
        '            "brand_or_oem": named.text or None,\n',
        '',
    ),
    Mutant(
        "scope: a name of symbols is accepted",
        ROUTES,
        "if name and not any(",
        "if False and any(",
    ),
    Mutant(
        "copies: missing text never overlaps",
        ROUTES,
        "report_keys[index] if report_keys else index",
        "index",
    ),
    Mutant(
        "report: new data goes unnoticed",
        STORE,
        "if table not in FINGERPRINT_EXCLUDED_TABLES:",
        "if False:",
    ),
    Mutant(
        "scope: product recalls stop at the sample",
        EVIDENCE,
        'if k_number or named.text\n',
        'if True\n',
    ),
    Mutant(
        "names: a rare problem code names a group",
        LABELS,
        "if top_count >= THEME_MIN_SHARE * len(events)",
        "if top_count",
    ),
    Mutant("names: a burned patient is overheating", LABELS, "|melted", "|melted|burn"),
    Mutant(
        "cutoff: a period leaves out its last day",
        PARSER,
        "else date(year + 1, 1, 1)",
        "else date(year, 12, 31)",
    ),
    Mutant(
        "report: outlives the data it scored",
        STORE,
        "hidden FROM data_summary WHERE revision = ?",
        "hidden FROM data_summary WHERE ? >= 0",
    ),
    Mutant(
        "privacy: visits without a code are stored",
        ROUTES,
        "if not event.invite_code.strip():",
        "if False:",
    ),
    Mutant(
        "scope: a product of one word is its maker",
        STORE,
        '                    and maker.replace("ae", "a").startswith(short.replace("ae", "a"))\n',
        '',
    ),
    Mutant(
        "scope: one word of a product name is its maker",
        STORE,
        'if len(words) == 1 and len(words[0]) > 4',
        'if len(words[0]) > 4',
    ),
    Mutant(
        "recalls: the clearance's own name is ignored",
        STORE,
        'unique([k_number, *(row["k"] for row in rows)])',
        'unique([k_number])',
    ),
    Mutant(
        "recalls: tubing sets count as the pump",
        SHARED,
        ' - _ACCESSORY_WORDS',
        '',
    ),
    Mutant(
        "scope: a product filed as a firm is that firm",
        STORE,
        ' in (key, plain) for row in brands)',
        ' == "" for row in brands)',
    ),
    Mutant(
        "scope: a legal name is a brand",
        STORE,
        '{plain or key}',
        '{key}',
    ),
    Mutant(
        "scope: a trademark sign hides reports",
        STORE,
        '_MARKS_RE.sub("", unicodedata',
        'str(unicodedata',
    ),
    Mutant(
        "scope: a manufacturer includes names that mention it",
        STORE,
        '        if filters.is_manufacturer:\n',
        '        if False:\n',
    ),
    Mutant(
        "scope: a one-word product is an alias's firm",
        STORE,
        'if not makers and " " in plain:',
        'if not makers:',
    ),
    Mutant(
        "recalls: a firm loses those it issued for another's device",
        SHARED,
        'canonicalize_oem_name(row["recalling_firm"])',
        '""',
    ),
    Mutant(
        "scope: a recalling firm's legal name is unknown",
        STORE,
        'if any(_firm(row["recalling_firm"]) == plain for row in recallers):',
        'if False:',
    ),
    Mutant(
        "scope: part of a name passes for the manufacturer",
        STORE,
        'partial = bool(name and',
        'partial = bool(False and',
    ),
    Mutant(
        "scope: one of several makers is offered as the whole",
        STORE,
        'if partial and len(whole) == 1',
        'if partial and whole',
    ),
    Mutant(
        "scope: typed names are kept in memory",
        STORE,
        'wanted = _plain(part)',
        'wanted = _stored_plain(part)',
    ),
    Mutant(
        "part number: a typed spelling is kept in memory",
        STORE,
        '_NUMBER_GAPS_RE.sub("", _plain(name))',
        '_NUMBER_GAPS_RE.sub("", _stored_plain(name))',
    ),
    Mutant(
        "part number: another spelling is not found",
        STORE,
        "return self._part_number(session, name, as_of_date)",
        "return NameScope(name)",
    ),
    Mutant(
        "part number: a part of a longer number counts",
        STORE,
        '_stored_plain(row["value"] or "")) == number',
        '_stored_plain(row["value"] or "")).startswith(number)',
    ),
    Mutant(
        "part number: a name without a digit counts",
        STORE,
        "if not any(map(str.isdigit, number)) or any(",
        "if any(",
    ),
    Mutant(
        "part number: a name that already works is changed",
        STORE,
        " or any(self._names_with(session, name).values()):",
        ":",
    ),
    Mutant(
        "part number: only one stored spelling is found",
        STORE,
        "return NameScope(name, filed_as=sorted(spellings))",
        "return NameScope(name, filed_as=sorted(spellings)[:1])",
    ),
    Mutant(
        "part number: a longer number is opened too",
        STORE,
        "values = {column: filters.filed_as for column in _NUMBER_COLUMNS}",
        "values = self._names_with(session, filters.filed_as[0])",
    ),
    Mutant(
        "part number: recalls look for the typed spelling only",
        STORE,
        "for name in spellings or [typed]}",
        "for name in [typed]}",
    ),
    Mutant(
        "part number: the page does not name the stored spelling",
        STORE,
        "number_spellings=spellings,",
        "number_spellings=[],",
    ),
    Mutant(
        "part number: a later spelling is known before it was filed",
        STORE,
        "return self._part_number(session, name, as_of_date)",
        "return self._part_number(session, name, None)",
    ),
    Mutant(
        "part number: a search ignores the cutoff",
        "src/revamp/api/routes.py",
        ' or "", base_filters.as_of_date\n',
        ' or "", None\n',
    ),
    Mutant(
        "part number: beside a clearance the stored spelling is not named",
        STORE,
        "spellings = filed_as if total and not is_maker else []",
        "spellings = filed_as if partial else []",
    ),
    Mutant(
        "part number: a dot is ignored",
        STORE,
        '_NUMBER_GAPS_RE = re.compile("[ _',
        '_NUMBER_GAPS_RE = re.compile("[ ._',
    ),
    Mutant(
        "scope: a quoted brand ends at its comma",
        PARSER,
        'quoted_oem = _QUOTED_OEM_RE.search(text)',
        'quoted_oem = None',
    ),
    Mutant(
        "linkage: a firm guessed from its site is stated as fact",
        LINKAGE,
        'if reporter.basis == "reporting site":\n            wrote',
        'if False:\n            wrote',
    ),
    Mutant(
        "codes: a part name typed alone is only a word",
        CODES,
        'if _SUBSYSTEM.fullmatch(text.strip()):',
        'if False:',
    ),
    Mutant(
        "codes: a mixed name typed alone is only a word",
        CODES,
        'elif (alone := _ALONE.fullmatch(text)) and not (',
        'elif (alone := None) and not (',
    ),
    Mutant(
        "dossier: the export ignores the chosen method",
        ROUTES,
        'search_mode=mode,',
        'search_mode="hybrid",',
    ),
    Mutant(
        "recalls: a listed part number is ignored",
        SHARED,
        'return f"Lists the number',
        'continue; return f"Lists the number',
    ),
    Mutant(
        "recalls: a part number crosses product codes",
        SHARED,
        'if product_code != row["product_code"]:',
        'if False:',
    ),
    Mutant(
        "recalls: another firm's short number counts",
        SHARED,
        'if short and owner.strip().lower() != maker:',
        'if False:',
    ),
    Mutant(
        "recalls: a longer part number counts",
        SHARED,
        "(?![A-Za-z0-9]|[-.]\\d|-[A-Za-z])",
        "",
    ),
    Mutant(
        "recalls: a name and its only part number disagree",
        STORE,
        'all(number in pair for pair in carried)',
        'False',
    ),
    Mutant(
        "recalls: a variant has the recalls of its whole family",
        STORE,
        'and total == self.count_asof_events(',
        'and total <= self.count_asof_events(',
    ),
    Mutant(
        "recalls: a dash before a part number hides it",
        SHARED,
        '(?<![A-Za-z0-9]-)',
        '(?<!-)',
    ),
    # --- Date cutoff and watermark ---
    Mutant(
        "cutoff: < to <=",
        STORE,
        'clauses.append("e.date_received < ?")',
        'clauses.append("e.date_received <= ?")',
    ),
    Mutant(
        "cutoff: date ignored",
        STORE,
        """            clauses.append("e.date_received < ?")
            params.append(as_of_date)
""",
        "",
    ),
    Mutant(
        "cutoff: watermark dropped",
        STORE,
        "watermark = self._watermark(session, as_of_date)",
        "watermark = None",
    ),
    Mutant(
        "cutoff: watermark <= to <",
        STORE,
        "e.earliest_text_key <= ?",
        "e.earliest_text_key < ?",
    ),
    Mutant(
        "cutoff: reports without a key pass the watermark",
        STORE,
        '"e.earliest_text_key <= ?"',
        '"COALESCE(e.earliest_text_key, 0) <= ?"',
    ),
    Mutant(
        "cutoff: timeline ignores it",
        STORE,
        """by month and event type.\"\"\"
        with self._session() as session:
            where, params = self._matching(session, filters)""",
        """by month and event type.\"\"\"
        filters = filters.model_copy(update={"as_of_date": None})
        with self._session() as session:
            where, params = self._matching(session, filters)""",
    ),
    Mutant(
        "cutoff: fetch by key ignores it",
        STORE,
        """            clauses, params = self._visible(session, as_of_date)
            for keys""",
        """            clauses, params = self._visible(session, None)
            for keys""",
    ),
    Mutant(
        "cutoff: device profile ignores it",
        STORE,
        """            product_code=product_code or None,  # type: ignore[arg-type]
            as_of_date=as_of_date,""",
        """            product_code=product_code or None,  # type: ignore[arg-type]
            as_of_date=None,""",
    ),
    Mutant(
        "cutoff: dossier evidence ignores it",
        EVIDENCE,
        """        is_manufacturer=named.is_manufacturer,
        as_of_date=as_of_date,""",
        """        is_manufacturer=named.is_manufacturer,
        as_of_date=None,""",
    ),
    Mutant(
        "cutoff: dossier recalls ignore it",
        EVIDENCE,
        "            product_code=product_code,\n            as_of_date=as_of_date,",
        "            product_code=product_code,\n            as_of_date=None,",
    ),
    Mutant(
        "cutoff: a typed date can move it later",
        PARSER,
        "elif parsed.as_of_date > caller.as_of_date:",
        "elif False:",
    ),
    Mutant(
        "cutoff: 'before 2024' includes 2024",
        PARSER,
        "date(year, 1, 1) if _is_exclusive_prefix(prefix)",
        "date(year, 12, 31) if _is_exclusive_prefix(prefix)",
    ),
    Mutant(
        "cutoff: watermark date >= to >",
        STORE,
        "WHERE date_received >= ? ORDER BY date_received ASC",
        "WHERE date_received > ? ORDER BY date_received ASC",
    ),
    Mutant(
        "cutoff: watermark median to max",
        STORE,
        "SELECT median_min_key FROM",
        "SELECT max_mdr_text_key FROM",
    ),
    Mutant(
        "cutoff: no watermark after the last calibrated day",
        STORE,
        "WHERE date_received < ? ORDER BY date_received DESC",
        "WHERE 1 = 0 AND date_received < ? ORDER BY date_received DESC",
    ),
    Mutant(
        "cutoff: watermark after the last day uses the median",
        STORE,
        "SELECT max_mdr_text_key FROM",
        "SELECT median_min_key FROM",
    ),
    Mutant(
        "watermark: monotonic median dropped",
        WATERMARKS,
        "max(raw_median, prev_median, mono_min)",
        "raw_median",
    ),
    Mutant(
        "watermark: monotonic maximum dropped",
        WATERMARKS,
        "max(raw_max, prev_max, mono_median)",
        "raw_max",
    ),
    Mutant(
        "watermark: median to maximum",
        WATERMARKS,
        "int(statistics.median(raw_keys))",
        "max(raw_keys)",
    ),
    Mutant(
        "watermark: calibrated from a later narrative's key",
        MAUDE,
        "earliest_key = earliest.mdr_text_key if earliest is not None else None",
        "earliest_key = texts[-1].mdr_text_key if texts else None",
    ),
    # --- Recalls and values that FDA can change later ---
    Mutant(
        "recalls: future ones shown",
        STORE,
        "COALESCE(report_date, recall_initiation_date, event_date_initiated) <= ?",
        "COALESCE(event_date_initiated, recall_initiation_date, report_date) <= ?",
    ),
    Mutant(
        "recalls: hidden on their publication day",
        STORE,
        "COALESCE(report_date, recall_initiation_date, event_date_initiated) <= ?",
        "COALESCE(report_date, recall_initiation_date, event_date_initiated) < ?",
    ),
    Mutant(
        "recalls: a recall of another clearance is linked by name",
        SHARED,
        '    if not listed:\n',
        '    if True:\n',
    ),
    Mutant(
        "recalls: K-numbers read from the product-code-wide list",
        RECALLS,
        'raw_ks = recall_row.get("k_numbers")',
        'raw_ks = recall_row.get("k_numbers") or recall_row.get("openfda", {}).get("k_number")',
    ),
    Mutant(
        "historical views show current problem codes",
        STORE,
        "if as_of_date is None:\n            for keys",
        "if True:\n            for keys",
    ),
    Mutant(
        "a changed report replaces its first snapshot",
        STORE,
        '[report, "content_sha256"], snapshots, replace=False',
        '[report, "content_sha256"], snapshots[:0], replace=False',
    ),
    # --- Leakage quarantine ---
    Mutant(
        "quarantine: flagged reports are visible",
        STORE,
        'clauses = ["e.leakage_flagged = FALSE"]',
        'clauses = ["1 = 1"]',
    ),
    Mutant(
        "quarantine: flagged reports enter the keyword index",
        SQLITE,
        'if not event["leakage_flagged"]',
        "if True",
    ),
    Mutant(
        "quarantine: flagged reports are embedded",
        STORE,
        "WHERE e.leakage_flagged = FALSE\n                  AND e.earliest_description_sha256",
        "WHERE 1 = 1\n                  AND e.earliest_description_sha256",
    ),
    Mutant(
        "quarantine: flagged reports count as top devices",
        STORE,
        "WHERE leakage_flagged = FALSE{only}",
        "WHERE 1 = 1{only}",
    ),
    Mutant(
        "quarantine: Box H9 becomes readable",
        STORE,
        '"extracted_codes", "content_sha256",\n)',
        '"extracted_codes", "content_sha256",\n    "quarantined_removal_correction_number",\n)',
    ),
    Mutant(
        "quarantine: ingestion never flags",
        MAUDE,
        "leakage_flagged=leakage_flagged,",
        "leakage_flagged=False,",
    ),
    Mutant(
        "quarantine: only the narrative is checked",
        MAUDE,
        "for text in (earliest_desc, brand_name, generic_name, model_number, catalog_number)",
        "for text in (earliest_desc,)",
    ),
    Mutant(
        "quarantine: Box H9 text is indexed as codes",
        MAUDE,
        "index_codes(earliest_desc, model_number, catalog_number, pma_pmn)",
        "index_codes(earliest_desc, model_number, catalog_number, pma_pmn, "
        'first_str(raw.get("removal_correction_number")))',
    ),
    Mutant(
        "quarantine: recall numbers are indexed as codes",
        CODES,
        'skip=("z_number", "number")',
        'skip=("number",)',
    ),
    Mutant(
        "narrative: earliest to latest",
        LEAKAGE,
        "return min(candidates",
        "return max(candidates",
    ),
    Mutant(
        "narrative: manufacturer updates count",
        LEAKAGE,
        """        if rec.text_type_code.strip().lower() != _DESCRIPTION_TEXT_TYPE_NORM:
            continue
""",
        "",
    ),
    Mutant(
        "G0: a leak does not fail the gate",
        GATES,
        "passed=total_violations == 0 and not scan_incomplete",
        "passed=canary_ok and not scan_incomplete",
    ),
    Mutant(
        "G0: the canary does not fail the gate",
        GATES,
        "total_violations = len(leaked_examples) + canary_failures",
        "total_violations = len(leaked_examples)",
    ),
    Mutant(
        "G0: an incomplete scan passes",
        GATES,
        "passed=total_violations == 0 and not scan_incomplete",
        "passed=total_violations == 0",
    ),
    Mutant(
        "G0: scans the narrative only",
        STORE,
        "earliest_description || ' ' || brand_name || ' ' || generic_name || ' '\n"
        "                       || model_number || ' ' || catalog_number AS searchable_text",
        "earliest_description AS searchable_text",
    ),
    # --- Box H9 links, the evaluation's labels ---
    Mutant(
        "labels: firm window 45 to 46 days",
        STORE,
        "H9_WINDOW = timedelta(days=45)",
        "H9_WINDOW = timedelta(days=46)",
    ),
    Mutant(
        "labels: firm window 45 to 44 days",
        STORE,
        "H9_WINDOW = timedelta(days=45)",
        "H9_WINDOW = timedelta(days=44)",
    ),
    Mutant(
        "labels: any firm matches by date",
        STORE,
        "AND fei_number = ? AND cr_date",
        "AND fei_number != ? AND cr_date",
    ),
    Mutant(
        "labels: an id matches whatever its kind",
        STORE,
        "(link_type = 'res_event' AND normalized_id = ?)",
        "(normalized_id = ?)",
    ),
    Mutant(
        "labels: recall numbers are not zero-padded",
        H9,
        "seq.zfill(4) if len(seq) < 4 else seq",
        "seq",
    ),
    Mutant(
        "labels: a truncated date is guessed",
        H9,
        'f"{fei}-TRUNCATED", fei_number=fei, cr_date=None',
        'f"{fei}-TRUNCATED", fei_number=fei, cr_date=date(2020, 1, 1)',
    ),
    Mutant(
        "labels: month and day swapped",
        H9,
        r"(?P<month>\d{1,2})[/-](?P<day>\d{1,2})[/-](?P<year>(?:19|20)\d{2})",
        r"(?P<day>\d{1,2})[/-](?P<month>\d{1,2})[/-](?P<year>(?:19|20)\d{2})",
    ),
    Mutant(
        "labels: track 1 positives ignore the cutoff",
        DATASET,
        "repo.fetch_events_by_keys(sorted(h9_keys), cutoff)",
        "repo.fetch_events_by_keys(sorted(h9_keys))",
    ),
    Mutant(
        "labels: track 1 pool ignores the cutoff",
        DATASET,
        "as_of_date=cutoff,\n            ),\n            embedding_dim=embedding_dim,",
        "as_of_date=None,\n            ),\n            embedding_dim=embedding_dim,",
    ),
    Mutant(
        "labels: track 1 search ignores the cutoff",
        DATASET,
        "as_of_date=case.cutoff_date",
        "as_of_date=None",
    ),
    Mutant(
        "labels: track 2 gets a cutoff",
        DATASET,
        "cutoff = grp.initiation_date if before_recall else None",
        "cutoff = grp.initiation_date",
    ),
    Mutant(
        "labels: split boundary 2022 to 2023",
        DATASET,
        "init_date.year <= 2022",
        "init_date.year <= 2023",
    ),
    Mutant(
        "labels: split boundary 2022 to 2021",
        DATASET,
        "init_date.year <= 2022",
        "init_date.year <= 2021",
    ),
    Mutant(
        "labels: holdout year is read",
        DATASET,
        "HOLDOUT_FROM_YEAR = 2026",
        "HOLDOUT_FROM_YEAR = 2027",
    ),
    Mutant(
        "labels: Class III recalls join track 2",
        DATASET,
        'return norm in ("class i", "class ii", "class 1", "class 2", "i", "ii")',
        'return norm.startswith(("class", "i"))',
    ),
    Mutant(
        "labels: unsearchable positives stay in the pool",
        DATASET,
        "found = eligible & searchable.keys()",
        "found = set(eligible)",
    ),
    Mutant(
        "labels: date-match window 90 to 91 days",
        DATASET,
        "DATE_MATCH_WINDOW_DAYS = 90",
        "DATE_MATCH_WINDOW_DAYS = 91",
    ),
    Mutant(
        "labels: date-match window 90 to 89 days",
        DATASET,
        "DATE_MATCH_WINDOW_DAYS = 90",
        "DATE_MATCH_WINDOW_DAYS = 89",
    ),
    Mutant(
        "labels: a negative is paired twice",
        DATASET,
        "key=lambda day: unused[day][-1])].pop()",
        "key=lambda day: unused[day][-1])][-1]",
    ),
    Mutant(
        "labels: date matching prefers the earlier day to the lower number",
        DATASET,
        "unused[min(on_file, key=lambda day: unused[day][-1])]",
        "unused[on_file[0]]",
    ),
    Mutant(
        "labels: date matching takes the last report of a day",
        DATASET,
        "sorted(received.keys() - case.positive_ids, reverse=True)",
        "sorted(received.keys() - case.positive_ids)",
    ),
    Mutant(
        "search: in a large ranking a narrative supports itself",
        FUSION,
        "            near[rows, start + rows] = 0.0\n",
        "",
    ),
    Mutant(
        "search: in a large ranking copies count separately",
        FUSION,
        "np.bincount(narrative, weights=shared) / copies",
        "np.bincount(narrative, weights=shared)",
    ),
    Mutant(
        "labels: a wholly redacted narrative counts as a missing embedding",
        DATASET,
        "        if ev.earliest_description_sha256\n",
        "        if ev.earliest_description.strip()\n",
    ),
    Mutant(
        "labels: tiny date-matched pools are scored",
        ABLATION,
        "if len(matched.positive_ids) >= dataset.min_positives_threshold else None",
        "if matched.positive_ids else None",
    ),
    # --- Gates ---
    Mutant(
        "G1: a positive in both splits passes",
        GATES,
        "        and not overlap.positive_ids\n",
        "",
    ),
    Mutant("G1: missing embeddings pass", GATES, "        and not unembedded\n", ""),
    Mutant("G1: unreachable pools pass", GATES, "        and not invalid_pools\n", ""),
    Mutant(
        "G2: conflicting references lower the bar",
        GATES,
        "        and attainable >= min_attainable\n",
        "",
    ),
    Mutant(
        "G2: a missing reference lowers the bar",
        OEM,
        "round((best + blank) / float(sizes.sum()), 4)",
        "round(best / float(sizes.sum()), 4)",
    ),
    Mutant(
        "G2: accuracy is not checked",
        GATES,
        "        and accuracy >= required\n",
        "",
    ),
    Mutant(
        "G2: 98% of attainable to 90%",
        GATES,
        "share_of_attainable: float = 0.98",
        "share_of_attainable: float = 0.90",
    ),
    Mutant(
        "G2: coverage is not checked",
        GATES,
        "        and coverage >= coverage_threshold\n",
        "",
    ),
    Mutant(
        "G2: the resolver sees the K-number",
        GATES,
        'return resolve_oem_for_event("", raw_manufacturer, k_lookup=None).canonical_oem',
        "return resolve_oem_for_event(raw_manufacturer, raw_manufacturer).canonical_oem",
    ),
    Mutant(
        "G2: scores the latest filing",
        SQLITE,
        "ORDER BY first.rowid\n",
        "ORDER BY first.rowid DESC\n",
    ),
    Mutant(
        "G3: an interval that includes zero passes",
        ABLATION,
        "gain.delta >= DELTA_THRESHOLD and gain.ci_low > 0.0",
        "gain.delta >= DELTA_THRESHOLD",
    ),
    Mutant(
        "G3: threshold 0.05 to 0.03",
        ABLATION,
        "DELTA_THRESHOLD = 0.05",
        "DELTA_THRESHOLD = 0.03",
    ),
    Mutant(
        "G3: inconclusive counts as a pass",
        ABLATION,
        'passed=outcome == "pass"',
        'passed=outcome != "fail"',
    ),
    Mutant(
        "G3: incomplete pools are scored",
        ABLATION,
        """    if not pools_complete:
        return "fail"
""",
        "",
    ),
    Mutant(
        "G3: compares with the weakest channel",
        ABLATION,
        "best = max(CHANNELS",
        "best = min(CHANNELS",
    ),
    Mutant(
        "G3: judged on the training split",
        ABLATION,
        'for split in ("test", "all")\n            for c',
        'for split in ("train", "all")\n            for c',
    ),
    Mutant(
        "G4: an inexact quote passes",
        GATES,
        "passed=total_quotes > 0 and unverified_quotes == 0",
        "passed=total_quotes > 0",
    ),
    Mutant(
        "G4: no quotes passes",
        GATES,
        "passed=total_quotes > 0 and unverified_quotes == 0",
        "passed=unverified_quotes == 0",
    ),
    Mutant(
        "summary: hidden and searchable are swapped",
        STORE,
        "FILTER (WHERE leakage_flagged = FALSE) AS indexed",
        "FILTER (WHERE leakage_flagged = TRUE) AS indexed",
    ),
    Mutant(
        "complete: an unfinished load counts",
        STORE,
        "WHERE source = ? AND status = ? ORDER BY",
        "WHERE source = ? AND status != 'x' || ? ORDER BY",
    ),
    Mutant(
        "complete: any load counts",
        STORE,
        "WHERE source = ? AND status = ? ORDER BY",
        "WHERE source != 'x' || ? AND status = ? ORDER BY",
    ),
    Mutant(
        "complete: the dossier still says sample",
        RENDERER,
        "if years := repo.complete_years():",
        "if (years := repo.complete_years()) and False:",
    ),
    Mutant(
        "full: contact names are stored",
        FULL,
        'for key in ("mdr_report_key", *_FILED) if key in raw}',
        "for key in raw}",
    ),
    Mutant(
        "full: a device without its own code is dropped",
        FULL,
        'if not first_str(device.get("device_report_product_code")) and',
        "if False and",
    ),
    Mutant(
        "report: another database's run is served",
        ROUTES,
        "if run.db_sha256 == served",
        "if run.db_sha256",
    ),
    Mutant(
        "report: the sample's run replaces the full one",
        RUNNER,
        "kept = FULL if repo.complete_years() else SAMPLE",
        "kept = FULL",
    ),
    Mutant(
        "report: published from uncommitted code",
        RUNNER,
        "if _detect_git_state()[1] is not False:",
        "if False:",
    ),
    Mutant(
        "report: scored without the model",
        RUNNER,
        '    active_embedder.embed_query("Check that the model loads")\n',
        "",
    ),
    # --- Codes ---
    Mutant(
        "codes: part of a longer code matches",
        CODES,
        'rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])"',
        "re.escape(code)",
    ),
    Mutant(
        "codes: mentions are counted instead of codes",
        CODES,
        "found += any(re.search(code_pattern(low), text) for text in holders)",
        "found += sum(bool(re.search(code_pattern(low), text)) for text in holders)",
    ),
    Mutant(
        "codes: exact matches lose their tier",
        HYBRID,
        "score += matched_codes(event, codes)",
        "pass",
    ),
    Mutant(
        "codes: hybrid does not look codes up",
        HYBRID,
        'if mode in ("exact_code", "hybrid") and codes:',
        'if mode == "exact_code" and codes:',
    ),
    Mutant(
        "codes: quantities are stored as codes",
        CODES,
        "        if not named and _ORDINARY.fullmatch(token):\n            return\n",
        "",
    ),
    Mutant(
        "codes: dates are stored as codes",
        CODES,
        "        if not normalized and _DATE_OR_ZIP.fullmatch(token):\n            return\n",
        "",
    ),
    Mutant(
        "codes: a missing model is silent",
        HYBRID,
        "                    response.notices.append(NO_MODEL_NOTICE)\n",
        "",
    ),
    Mutant(
        "codes: keyword-only search is still called hybrid",
        HYBRID,
        '                    response.retrieval_mode = "keyword_only"\n',
        "                    pass\n",
    ),
    Mutant(
        "codes: the dossier hides the missing model",
        RENDERER,
        "        caveats += found.notices\n",
        "",
    ),
    Mutant(
        "ties: rounding dropped",
        SHARED,
        "round(float(score), 6)",
        "float(score)",
    ),
    Mutant(
        "ties: order left open",
        SHARED,
        "key=lambda row: (-row[1], row[0])",
        "key=lambda row: -row[1]",
    ),
    # --- Who reported a device, and who holds its clearance ---
    Mutant(
        "makers: the site overrules a known filed name",
        LINKAGE,
        "        if name in self.firms:\n",
        "        if name in self.firms and reporting_site(report_number) not in self.sites:\n",
    ),
    Mutant(
        "makers: an unconfirmed name is called filed",
        LINKAGE,
        'return ReportingManufacturer(name, "unconfirmed")',
        'return ReportingManufacturer(name, "filed name")',
    ),
    Mutant(
        "makers: any name can be learned for a site",
        LINKAGE,
        "if site and name in firms:",
        "if site and name:",
    ),
    Mutant(
        "makers: a site with mixed names gets one",
        LINKAGE,
        " and count >= SITE_SHARE * names.total():",
        ":",
    ),
    Mutant(
        "makers: a split brand is called sure",
        LINKAGE,
        "candidates[0].share >= SURE_SHARE",
        "True",
    ),
    Mutant(
        "makers: a guess from the reporter is called sure",
        LINKAGE,
        '"reporter", False)',
        '"reporter", True)',
    ),
    Mutant(
        "makers: the site replaces a clearance holder",
        MAUDE,
        "    if f510_rec is None:  # Only the filed name",
        "    if True:  # Only the filed name",
    ),
    # --- How hybrid search combines its evidence ---
    Mutant(
        "ranking: similar reports give no support",
        HYBRID,
        "scores[rows] = share_with_neighbors(",
        "share_with_neighbors(",
    ),
    Mutant(
        "ranking: every candidate supports every other equally",
        FUSION,
        "np.exp(NEIGHBOR_SHARPNESS * (centred @ centred.T))",
        "np.ones((len(scores), len(scores)))",
    ),
    Mutant(
        "ranking: copies of a narrative support each other",
        FUSION,
        "support[narrative[:, None] == narrative] = 0.0",
        "np.fill_diagonal(support, 0.0)",
    ),
    Mutant(
        "ranking: a copied narrative counts once per copy",
        FUSION,
        "weight = 1.0 / copies[narrative]",
        "weight = np.ones(len(narrative))",
    ),
    Mutant(
        "ranking: meaning counts no more than keywords",
        FUSION,
        "KEYWORD_WEIGHT, MEANING_WEIGHT = 1.0, 2.0",
        "KEYWORD_WEIGHT, MEANING_WEIGHT = 1.0, 1.0",
    ),
    Mutant(
        "ranking: a report without a vector is average",
        FUSION,
        "min(scores.values())",
        "sum(scores.values()) / len(scores)",
    ),
    Mutant(
        "ranking: a report that denies the query can outrank others",
        HYBRID,
        "(0.6 + 0.4 / (1.0",
        "(0.0 + 1.0 / (1.0",
    ),
    Mutant(
        "ranking: feared consequences stay in the query",
        FUSION,
        '_CONSEQUENCE.sub("", " ".join(kept))',
        '" ".join(kept)',
    ),
    # --- Which reports and recalls the fresh search test may use ---
    Mutant(
        "benchmark: wrong answers may come from any date",
        BENCHMARK,
        "if abs(r.received - positive.received) <= WINDOW_DAYS",
        "if True",
    ),
    Mutant(
        "benchmark: a report that names the recall counts as wrong",
        BENCHMARK,
        '            and recall["id"] not in r.recalls\n',
        "",
    ),
    Mutant(
        "benchmark: EXEMPT counts as one device",
        BENCHMARK,
        "if not any(character.isdigit() for character in positive.k_number):",
        "if False:",
    ),
    Mutant(
        "benchmark: a recall seen before is called fresh",
        BENCHMARK,
        'return "development" if recall["id"] in SEEN_RECALLS else TEST_APP',
        "return TEST_APP",
    ),
    Mutant(
        "benchmark: fresh recalls share answers with development",
        BENCHMARK,
        ' or not developed.intersection(case["positives"])',
        " or True",
    ),
    Mutant(
        "benchmark: recalls of 2026 are read",
        FETCH,
        "FIRST_YEAR, LAST_YEAR = 2019, 2025",
        "FIRST_YEAR, LAST_YEAR = 2019, 2026",
    ),
    # --- Exclusions ---
    Mutant(
        "excluded terms are returned",
        STORE,
        'NOT LIKE ? ESCAPE \'\\\\\'")\n            params.append(f"%{escape_like(term)}%")',
        'LIKE ? ESCAPE \'\\\\\'")\n            params.append("%")',
    ),
    Mutant(
        "negated reports are not demoted",
        HYBRID,
        "score *= 1.0 - 0.55 * penalty",
        "score *= 1.0",
    ),
    # --- What a searcher set explicitly is never widened by the text they typed ---
    Mutant(
        "scope: a typed device replaces the chosen one",
        PARSER,
        "        updates[field] = explicit\n",
        "",
    ),
    Mutant(
        "scope: typed event types widen the chosen ones",
        PARSER,
        'updates["event_types"] = kept or list(caller.event_types)',
        'updates["event_types"] = [*caller.event_types, *parsed.event_types]',
    ),
    Mutant(
        "scope: chosen exclusions are forgotten",
        PARSER,
        "_dedupe([*base.exclude_terms, *new_excludes])",
        "new_excludes",
    ),
    # --- Quotes and counts ---
    Mutant(
        "quotes: case is ignored",
        QUOTES,
        "start = source_text.find(quote)",
        "start = source_text.lower().find(quote.lower())",
    ),
    Mutant(
        "quotes: offsets are trusted",
        QUOTES,
        "verified = bool(quote.quote.strip()) and source[start:end] == quote.quote",
        "verified = bool(quote.quote.strip()) and end > start",
    ),
    Mutant(
        "quotes: inexact ones are shown",
        CLUSTERS,
        "quotes=[q for q in checked if q.verified]",
        "quotes=checked",
    ),
    Mutant(
        "timeline: empty months are skipped",
        SHARED,
        "        types = months.get(period, {})\n",
        "        if period not in months:\n"
        "            year, month = (year, month + 1) if month < 12 else (year + 1, 1)\n"
        "            continue\n"
        "        types = months[period]\n",
    ),
    Mutant(
        "dossier: the sample caveat is dropped",
        RENDERER,
        '    "Recall-Selected Sample: ',
        '    "Sample: ',
    ),
    Mutant(
        "openFDA: the key appears in errors",
        OPENFDA,
        "for {url}.{hint}",
        "for {response.url}.{hint}",
    ),
    Mutant(
        "openFDA: the key is not sent",
        OPENFDA,
        '        query["api_key"] = key\n',
        "        pass\n",
    ),
]


def _leakage_mutants() -> list[Mutant]:
    """Remove each recall phrase in turn."""
    source = (ROOT / LEAKAGE).read_text(encoding="utf-8")
    table = source.partition("LEAKAGE_PATTERNS = {\n")[2].partition("\n}\n")[0]
    entries = re.findall(r'    "(\w+)": re\.compile\((?:.*\),|\n(?:        .*\n)+?    \),)', table)
    blocks = re.findall(r'    "\w+": re\.compile\((?:.*\),|\n(?:        .*\n)+?    \),)', table)
    return [
        Mutant(f"phrase removed: {name}", LEAKAGE, block, "")
        for name, block in zip(entries, blocks, strict=True)
    ]


def _tracked_files() -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [f for f in listed.stdout.splitlines() if (ROOT / f).is_file()]


def _run(source: Path, files: list[str], mutant: Mutant | None) -> tuple[str, str]:
    """Return (status, detail) for one mutant, or for the unmodified tree when it is None."""
    with tempfile.TemporaryDirectory(prefix="mutant-") as tmp:
        box = Path(tmp)
        for name in files:
            (box / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, box / name)
        if mutant is not None:
            target = box / mutant.path
            text = target.read_text(encoding="utf-8")
            if text.count(mutant.old) != 1:
                return "NO MATCH", f"original text found {text.count(mutant.old)} times"
            target.write_text(text.replace(mutant.old, mutant.new), encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": str(box / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
        # Prove the copy is what gets imported, or every mutant would look like a survivor.
        where = subprocess.run(
            [sys.executable, "-c", "import revamp; print(revamp.__file__)"],
            cwd=box,
            env=env,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if not Path(where).resolve().is_relative_to(box.resolve()):
            return "ERROR", f"imported {where!r} instead of the copy"
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-x", "-q", *_OPTIONS, *_TEST_ORDER],
            cwd=box,
            env=env,
            capture_output=True,
            text=True,
        )
    lines = result.stdout.splitlines()
    failed = [line for line in lines if line.startswith(("FAILED", "ERROR"))]
    if result.returncode == 0:
        return "SURVIVED", ""
    # A test file that cannot be imported has not checked anything.
    if result.returncode != 1 or (failed and "::" not in failed[0]):
        return "ERROR", (failed or lines[-1:] or [result.stderr[-200:]])[0]
    return "killed", failed[0][:140] if failed else ""


def main(*patterns: str) -> int:
    # Work from one copy, so that editing files during the run cannot change the results.
    with tempfile.TemporaryDirectory(prefix="mutate-source-") as tmp:
        source, files = Path(tmp), _tracked_files()
        for name in files:
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, source / name)
        return _run_all(source, files, patterns)


def _run_all(source: Path, files: list[str], patterns: tuple[str, ...]) -> int:
    status, detail = _run(source, files, None)
    if status != "SURVIVED":
        print(f"The unmodified suite does not pass: {status} {detail}")
        return 2
    everything = [*MUTANTS, *_leakage_mutants()]
    chosen = [
        m for m in everything if not patterns or any(p.lower() in m.name.lower() for p in patterns)
    ]
    killed = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for mutant, (status, detail) in zip(
            chosen, pool.map(lambda m: _run(source, files, m), chosen), strict=True
        ):
            killed += status == "killed"
            print(f"{status:9} {mutant.name}  {detail}", flush=True)
    print(f"{killed} of {len(chosen)} mutants killed")
    return 0 if chosen and killed == len(chosen) else 1


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
