# MAUDE Vigilance: design and rules

MAUDE Vigilance (Python package `revamp`) searches FDA device reports as they stood on a chosen date. This file states the rules it follows. [docs/EVIDENCE.md](docs/EVIDENCE.md) lists the check behind each one, and [README.md](README.md) shows the current evaluation.

## 1. The data

There are two databases. The **full** one has every report from 2019 to 2025, and the live demo serves it. The **sample** is small, was gathered mostly around devices that were later recalled, and is what Docker downloads. Counts from either are not failure rates.

<!-- facts: written by scripts/measure_facts.py -->
| Code | Devices | FDA reports, 2019-2025 | Full: searchable | Full: hidden | Sample: searchable | Sample: hidden |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `FRN` | Infusion pumps | 1,474,453 | 371,126 | 1,103,327 | 1,676 | 52 |
| `CBK` | Facility ventilators | 108,955 | 106,067 | 2,888 | 1,907 | 40 |
| `OWB` | Interventional fluoroscopic X-ray | 37,739 | 37,714 | 25 | 1,725 | 13 |

FDA totals: openFDA, data of 2026-12-09, asked on 2026-12-24. Content SHA-256: full `c4cc59a02673…`, sample `dae8f60aa29b…`.

| Measured | Full | Sample |
| --- | ---: | ---: |
| Reports | 1,621,147 | 5,413 |
| Received | 2019-01-01 to 2025-12-31 | 2018-11-08 to 2026-11-23 |
| Reports whose raw record repeats a problem code | not stored | 5,283 |
| Days that contain a text key below one from an earlier day | 2,454 of 2,456 | 1,083 of 1,312 |
| 510(k) clearances | 177,138 | 177,138 |
| Recalls, and how many name no K-number | 841, 54 | 450, 28 |
| Reports that name a recall in Box H9 | 1,041,025 | 467 |
| Distinct narratives, each embedded once | 277,343 | 4,607 |

| Asked of openFDA | Value |
| --- | ---: |
| Event reports whose texts have a date | 0 |
| Enforcement reports, and how many have a product code | 40,821, 0 |
| Clearances listed on one infusion pump recall | 850 |
<!-- end of facts -->

### The full database

`scripts/build_full_database.py` builds it. It is too large for a GitHub release, so anyone who wants it builds it. It was built on 2026-12-25 and does not update itself. A report is hidden when its text mentions a recall or correction, which three in four infusion pump reports do. The file is 3.6 GB.

FDA's records are kept whole in a separate archive of compressed files. The database keeps only what search and the evaluation read, so it has no contact names and leaves `maude_texts` empty. The app calls its data complete only if the database records a finished full build.

The page shows how many reports are hidden in total, never for one device or date. A rising number of hidden reports would hint at a recall before it happened.

## 2. Data rules

1. **Recalls.** openFDA splits a recall over two datasets. `device/enforcement` has the class and dates but no product code or K-number, so each row of `device/recall` is joined to it on the recall number, or failing that on the recall event.
2. **Clearances.** A K-number is read only from the report or recall itself. openFDA also offers `openfda.k_number`, which lists every clearance that shares the product code, whoever made the device.
3. **Manufacturers.** A report takes the manufacturer of the 510(k) clearance it cites. Without a valid clearance number, a filed name that belongs to a known firm is used. Otherwise the reporting site, which is the first part of the report number, names the firm if at least 80% of its earlier reports agree. Otherwise the name stays as filed. A result also says when the reporting firm and the clearance holder differ, or when the holder can only be guessed from similar reports. These lookups are in `src/revamp/ingest/linkage.json`, fitted on reports from 2019-2022.
4. **What was on file on a date.** For a cutoff `T`, a report is shown only if all of these hold:
   - it was received before `T`;
   - the key of its earliest "Description of Event or Problem" text is not above the limit for `T`;
   - it is not hidden for mentioning a recall.

   openFDA gives no date for a narrative, so the key of the text stands in for it. The limit for `T` is the median key of the first day with reports on or after `T`. Keys only roughly follow dates (see the table), so this limit is an estimate. It hides some reports that were on file, and it can miss a text added soon after filing.
5. **Fields that can change after a recall.** Box H9 (`removal_correction_number`), `remedial_action` and `date_changed` are stored in `quarantined_*` columns that no query returns. A report whose text or device fields contain a recall phrase is hidden from every search.
6. **Problem codes** are published only with their current values. They are left out of any view that has a cutoff date, and repeats are stored once.
7. **Raw records.** A changed report adds a snapshot to `maude_raw_snapshots` and never replaces an earlier one. The searchable copy is replaced, but Box H9 links and problem codes from earlier versions are kept.

**Limits.** Brand, model, manufacturer and event type are also current values and are shown in historical views. A recall counts as public from its publication day, and a report from the day after it was received. "As of 2023" includes all of 2023.

## 3. Storage

`src/revamp/db/repository.py` holds every rule and query once. Two backends inherit it and add only a connection, keyword search, vector search and a data fingerprint:

- **SQLite** (`sqlite_store.py`): FTS5 and NumPy. Keyword search has its own connection, so it runs beside the search by meaning. This is what the demo and the published evaluation use.
- **ParadeDB/PostgreSQL** (`postgres.py`, `db/migrations/001_schema.sql`): `pg_search`, `pgvector` and `pg_trgm`. CI tests it on synthetic data.

`DATABASE_URL` picks the backend.

The fingerprint and report counts are saved in `data_summary` with the data revision they belong to, and worked out again only after a write. On the full database that takes about half a minute. An edit made with another program does not raise the revision, so it is not noticed.

## 4. Search

- **Exact code** finds whole codes such as `240.4150` or `PRT-00490-001`. `src/revamp/ingest/codes.py` extracts codes from both reports and queries.
- **Keywords** rank by BM25.
- **Meaning** ranks by cosine similarity of local `BAAI/bge-small-en-v1.5` embeddings.
- **Hybrid**, the default, puts reports that contain more of the typed codes first. It then adds the keyword and meaning scores, with meaning counted double. For meaning, a query written like a recall notice is searched both as written and cut down to the failure. Each score is then drawn toward those of the reports that read most like it, so one stray match falls and a group that matches together rises. This covers the best 500 reports from each method. A report that mostly denies what the query asks for is lowered.

If the embedding model cannot be loaded, search says so and uses keywords and codes only. Ties are broken by report key, so equal scores always give the same order.

## 5. Evaluation

The query is a recall's stated reason. The correct answers are the reports that name that recall in Box H9, which search never sees.

- **Track 1** searches only what was on file when the recall began.
- **Track 2** searches everything, so it says nothing about finding a problem early.

Train recalls began in 2022 or before, test recalls in 2023 to 2025. Recalls from 2026 on are a reserved holdout: they are counted and never read. The test split is not untouched, because the negation threshold was changed after one run had shown test scores.

Reports about one recall arrive close together, so sorting by date alone scores well. Every method is therefore also scored on **date-matched** candidates, where each correct report is paired with another received within 90 days. A pool with fewer than five pairs is not scored.

| Gate | Passes when |
| --- | --- |
| G0 | No indexed text contains a known recall phrase, every indexed text was read, and a small built-in test of the cutoff passes. It cannot find a leak that no phrase describes. |
| G1 | Every candidate can be returned by the search being scored, no embedding is missing, no correct report is shared by train and test, and 5% to 60% of each Track 2 pool is correct. |
| G2 | The filed name alone gives the clearance's manufacturer at least 98% as often as is possible. Some names are filed for clearances of several firms, so 100% is out of reach. It also fails if that ceiling is below 95%, or if fewer than 95% of names resolve. |
| G3 | On Track 2 test recalls, hybrid beats the best single method by at least 0.05 nDCG@10 and the 95% interval stays above zero. If the interval allows both a pass and a fail, the result is inconclusive, which is not a pass. |
| G4 | Every quote shown with a failure group is an exact piece of the report it cites. |

`revamp-eval publish` runs from a clean commit and writes a report and the page that shows it together: `src/revamp/eval/published_report.json` and the README for the full database, `src/revamp/eval/published_sample_report.json` and [docs/SAMPLE-EVALUATION.md](docs/SAMPLE-EVALUATION.md) for the sample. The app serves a run only if its fingerprint matches the database being served. CI runs the gates on a small synthetic database to check the code, which says nothing about search quality.

The evaluation ranks every report in a recall's scope, because its pools need a place for each one. The app weighs only the best 500 from each method, so its order can differ. [docs/ANSWER-KEY.md](docs/ANSWER-KEY.md) scores the first ten results as the app gives them. [docs/BENCHMARK.md](docs/BENCHMARK.md) compares search with date order on 86 recalls, kept separate from the published run.

A narrative that FDA blacked out entirely, such as "(B)(4)", counts as blank and needs no embedding.

## 6. Code map

- `src/revamp/ingest/`: loading, code extraction, manufacturer names, the text-key limit (`revamp-ingest`).
- `src/revamp/db/`: storage and the visibility rules.
- `src/revamp/retrieval/`: search, embeddings, failure groups, labels, query parsing and the quote check.
- `src/revamp/evidence.py`: gathers one device's reports, recalls and groups for the API and the dossier.
- `src/revamp/eval/`: evaluation cases, scoring, gates and the report (`revamp-eval`).
- `src/revamp/api/`, `src/revamp/dossier/`: the web service and the dossier export (`revamp-api`).
- `scripts/fetch_benchmark_data.py`, `scripts/build_benchmark.py`, `scripts/score_benchmark.py`: the separate search benchmark.
- `scripts/build_full_database.py`: downloads, builds and checks the full database.
- `modal_app.py`, `modal_full.py`: the public site and its private copy on Modal. [README.md](README.md#deploy-to-modal) has the steps.
- `scripts/fit_linkage.py`: fits and scores the manufacturer lookups.
- `scripts/mutate.py`: breaks one rule at a time and checks that a test fails.
