# Evidence

Every claim and rule in MAUDE Vigilance, the check behind it, and what the check found. The tests named here run with `uv run pytest`. `tests/test_claims.py` fails if this page names a test or file that does not exist.

Three results fall short: on the full database gate G2 fails, search shows no clear lead over date order before a recall (Track 1), and the manufacturer lookup missed its target. [README.md](../README.md#evaluation) has the current figures, and [BENCHMARK.md](BENCHMARK.md) has the separate benchmark.

On this page, "the released database" means the 5,413-report sample.

## What the page, documents and dossier say

| Claim | Check | Result |
| --- | --- | --- |
| The page says whether its data is every report or a sample gathered around recalls | `test_every_surface_that_shows_counts_says_the_reports_are_a_sample` | Holds. README, API, dossier and web pages all do. |
| Sizes, dates and FDA totals in README and SPEC | `test_documents_quote_the_measured_facts`, `test_the_facts_are_still_true_of_the_released_database` | Holds. `scripts/measure_facts.py` writes them. The database is measured again when it is present. The FDA totals are a dated snapshot and need the network to refresh. |
| README evaluation is the published run | `test_each_page_shows_exactly_its_published_run`, `test_publishing_refuses_uncommitted_code` | Holds. |
| The app shows an evaluation only for the data it serves | `test_published_run_is_served_only_for_the_data_it_scored` | Holds. |
| Missing months are shown as zero | `test_timeline_keeps_empty_months_and_never_changes_a_count` | Holds. The old chart skipped them. |
| Every quote is an exact piece of its report | `test_a_quote_that_differs_by_one_character_is_not_exact`, `test_quotes_are_rechecked_against_the_report_they_cite`, `test_an_inexact_quote_is_never_shown` | Holds. An exact quote shows what the report says, not that it is true. |
| Search finds exact codes first | `test_hybrid_puts_every_exact_match_above_every_other_report` | Holds for codes the extractor recognizes. See [Exact codes](#exact-codes). |
| A missing search model is never silent | `test_a_missing_model_leaves_a_visible_keyword_search`, `test_evaluation_refuses_to_run_without_its_model` | Holds. The page says that only keywords and codes were used. The evaluation stops. |
| No text goes to a language model | No code calls one | Holds. The provider code was removed. |
| API keys and passwords stay out of messages | `test_openfda_key_comes_from_settings_and_never_reaches_an_error`, `test_status_never_prints_the_database_password` | Holds. The status command used to print the password. |
| Stored text cannot inject code into a page or query | `test_render_html_escapes_xss_in_all_dossier_fields`, `test_sqlite_repository_resists_sqli_and_fts5_injection` | Holds for the attacks tried. |
| PDF export works | `test_real_headless_chrome_pdf_export` | Holds where Chrome is installed. |
| Story dots work from the keyboard | Web test "opens reports from the keyboard, with the dots as one tab stop" | Holds. |

## What was on file on a date

| Rule | Check | Result |
| --- | --- | --- |
| Every way of reading reports applies the same cutoff | `test_every_read_path_applies_the_same_date_and_watermark_cutoff` | Holds. The rule is written once, in `src/revamp/db/repository.py`. |
| A report received on the cutoff day is excluded | `test_g0_exact_cutoff_date_and_watermark_plus_one_excluded_across_repo_and_retriever` | Holds. |
| A date typed in a query can only move the cutoff earlier | `test_deterministic_parser_never_widens_caller_as_of_date` | Holds for the phrasings tested. |
| Choices made in the form beat words in the query | `test_query_cannot_replace_explicit_entity_or_event_scope` | Holds. |
| Text keys rise with time | `test_the_facts_are_still_true_of_the_released_database` | **False.** In the full database, 2,454 of 2,456 days have some key lower than one from an earlier day, and in the sample 1,083 of 1,312. The limit is now called an estimate everywhere. |
| The limit for a day is a running median that never falls | `test_watermark_calibration_enforces_monotonicity` | Holds. |
| Problem codes are not shown in past views | `test_current_problem_codes_are_left_out_of_historical_views` | Holds. They used to appear. |
| A recall appears from its publication day | `test_a_recall_is_visible_from_its_publication_day` | Holds. |
| Brand, model, manufacturer and event type are as first filed | None possible | **Not provable.** openFDA publishes only current values. SPEC states this limit. |

## Keeping recall answers out of search

| Rule | Check | Result |
| --- | --- | --- |
| Box H9, remedial action and date changed never reach a reader | `test_no_read_names_a_quarantined_column`, `test_box_h9_and_later_texts_never_reach_a_searchable_field` | Holds. |
| A recall phrase in any searchable field hides the report | `test_a_recall_phrase_in_any_searchable_field_is_quarantined` | Holds. |
| Each recall phrase pattern does something | `test_each_recall_phrase_catches_something_no_other_does`, `test_every_recall_phrase_has_an_example` | One did not: every match also matched `recall`. It was removed. |
| A hidden report is absent everywhere | `test_a_flagged_report_is_invisible_everywhere`, `test_a_flagged_report_is_neither_indexed_nor_embedded` | Holds. |
| G0 reads every indexed text | `test_g0_scans_past_5000_rows_and_finds_a_leak_there`, `test_g0_fails_when_a_full_scan_reads_fewer_rows_than_are_indexed` | Holds. |
| No leak of any kind exists | None possible | **Not provable.** G0 finds only phrases it knows. SPEC and the dossier no longer claim more. |

## Recalls, devices and manufacturers

| Rule | Check | Result |
| --- | --- | --- |
| Device links never come from the product-code-wide list | `test_openfda_product_wide_k_numbers_never_contaminate_recall_or_maude`, `test_recall_devices_never_come_from_the_product_code_wide_list` | Holds. One pump recall lists 850 clearances there. |
| Enforcement reports carry no product code | `scripts/measure_facts.py` with `--fda` | Holds for all 40,821 on the date in SPEC. |
| Box H9 links match on id, or on firm within 45 days | `test_box_h9_links_match_on_id_or_on_firm_within_45_days` | Holds on both sides of the boundary. |
| The filed name alone is enough to find the manufacturer | Gate G2 | **Fails.** That is why the clearance number is used first. |
| Without a clearance number, a known filed name comes first, then the site | `test_a_known_filed_name_beats_the_site`, `test_the_site_names_the_manufacturer_when_the_filed_name_does_not`, `test_ingestion_repairs_a_city_only_without_a_clearance` | Holds. On held-out years the site was right 98.7% of the time, but the interval starts at 91.9%, below the 95% target. **Target missed.** |
| A guess at the clearance holder is never shown as certain | `test_a_split_brand_gives_a_ranked_choice_and_not_an_answer`, `test_a_reporter_with_no_history_is_only_a_candidate`, `test_the_note_says_when_the_clearance_holder_is_uncertain` | Holds. |
| Names are never learned from a city or other junk | `test_a_name_that_is_not_a_firm_is_never_learned_for_a_site`, `test_the_shipped_table_names_only_known_firms` | Holds. |
| A manufacturer name is matched exactly before it is matched in part | `test_an_exact_manufacturer_alias_beats_a_longer_name_that_contains_it` | Holds. |
| Repeated problem codes are counted once | `test_transform_maude_event_order_preserving_problem_dedup` | Holds. They repeat in 5,283 of 5,413 raw records. |
| Raw versions are kept | `test_maude_quarantine_dedup_bitemporal_and_streaming_pipeline` | Holds. |

## Evaluation

| Rule | Check | Result |
| --- | --- | --- |
| Track 1 uses only reports on file before the recall | `test_track_1_positives_were_on_file_before_the_recall` | Holds. |
| Recalls from 2026 on are never read | `test_recalls_from_the_holdout_year_are_counted_but_never_read` | Holds in the evaluation code. The reports and recalls themselves are in the database and in ordinary search. |
| Train and test share no correct report | `test_positive_shared_across_splits_fails_g1`, `test_positive_shared_only_between_tracks_fails_g1` | Holds. |
| Date-matched pairs are within 90 days, at least five per pool | `test_date_matching_pairs_each_positive_within_ninety_days`, `test_a_date_matched_pool_needs_five_pairs` | Holds. |
| The random baseline is the true average | `test_random_baseline_equals_the_average_over_every_ordering` | Holds. |
| G2 cannot be passed by editing the reference | `test_changing_a_mismatched_k_number_cannot_improve_g2`, `test_deleting_the_clearance_behind_a_mismatch_cannot_improve_g2` | Holds. |
| G3 says "inconclusive" when the interval allows both answers, and that is not a pass | `test_g3_outcome`, `test_an_inconclusive_g3_does_not_pass` | Holds. |
| Tiny numeric differences between machines cannot reorder ties | `test_noise_below_the_sixth_decimal_cannot_reorder_tied_reports`, `test_query_vector_noise_leaves_the_top_ten_alone_on_real_data` | Holds for ties and for the noise tried. Rounding cannot help when two scores fall on either side of a rounding step, so identical order on every machine is not claimed. |
| Search beats date order | `docs/benchmark-test.json`, scored once on 86 fresh recalls | **Yes**, +0.393 (+0.320 to +0.463) over newest first with dates evened out. On the full database's Track 2 test recalls the lead is +0.306 (+0.019 to +0.594), or +0.247 (+0.158 to +0.331) with dates evened out. On Track 1 no lead is shown: -0.039 (-0.161 to +0.077). In the sample's original pools newest first scores higher. |
| Hybrid search beats its own parts | Same, and the published run | Yes on the 86 recalls, and on the full database's 15 Track 2 test recalls by +0.079 (+0.011 to +0.144). With dates evened out, or on the earlier recalls, that lead is not clear. **Inconclusive** on the sample. |
| The current ranking beats the one before it | Same | Yes on the 86 recalls, by +0.041 (+0.013 to +0.070). On 16 old recalls in the released database it scores **lower**, -0.080 (-0.169 to -0.005), and it shows more repeated narratives. |
| Wrong answers in the benchmark were received close to a correct one, on the same clearance | `test_each_correct_report_gets_four_others_received_close_to_it`, `test_exempt_does_not_mean_the_same_device`, `test_a_report_linked_to_the_recall_is_never_a_wrong_answer` | Holds. |
| Fresh recalls were never used before | `test_recalls_seen_before_never_enter_the_fresh_test`, `test_a_fresh_recall_that_shares_a_correct_report_is_dropped`, `test_the_published_case_list_keeps_the_splits_apart` | Holds. |
| Recalls from 2026 stay out of the benchmark | `test_recalls_of_the_holdout_year_are_dropped_while_reading` | Holds. |
| Similar reports support each other, and a full denial ranks last | `test_a_report_rises_when_the_reports_like_it_match`, `test_negation_tagging_exclusions_and_penalty` | Holds. |

Choices a reader should know about:

- The minimum of five date-matched pairs was applied to Track 1 after its results had been seen.
- G2 requires a ceiling of at least 95%. That figure was chosen knowing the sample's ceiling is 96%.
- The 90-day window was chosen from the number of recalls that survive, not from scores.
- The test split has influenced one earlier choice, the negation threshold. Its recalls were also used to develop the current ranking, so its scores are no longer a test of it.
- The first run on the full database failed G1 and G3 because 45 reports say only "(B)(4)" and have no embedding. They hold no text, so they now count as blank (`test_a_wholly_redacted_narrative_needs_no_embedding`). This was decided after that run's scores were seen. No score changed, but both gates went from fail to pass.
- [BENCHMARK.md](BENCHMARK.md) lists the choices made after seeing benchmark results.

## Exact codes

One extractor, `src/revamp/ingest/codes.py`, serves both reports and queries.

| Rule | Check | Result |
| --- | --- | --- |
| A stored code is found by a search for it | `test_a_code_is_found_by_both_ingestion_and_search` | Holds. |
| Every stored code can be searched on its own | `test_every_released_code_can_be_searched_on_its_own` | Holds. Nine of 481, such as `PCB` and `HAMILTONC6`, had failed. |
| Part of a longer code does not match | `test_a_code_must_stand_on_its_own` | Holds. |
| Quantities, dates and ages are not codes | `test_quantities_dates_and_ages_are_not_codes` | Holds for the forms listed. |
| Recall numbers are never stored as codes | `test_recall_numbers_are_never_stored_as_codes` | Holds. |
| Re-indexing changes the stored codes and nothing else | `test_reindexing_updates_visible_reports_and_changes_nothing_but_codes` | Holds. On the real data, a comparison of every table found no other difference. |

The audit's test draws 120 codes from the released database, searches for each, and measures how many of the first ten results contain it.

| Query | Before | After | Keywords alone |
| --- | ---: | ---: | ---: |
| "pump alarm with code X during use" | 0.520 | 1.000 | 0.996 |
| "X stopped during use" | 0.539 | 0.911 | 1.000 |

A new draw of 120 codes compared the ranking before and after score fusion: 0.969 and 0.967 on the first query, 0.768 and 0.787 on the second. Codes are found as before. A search takes about 0.13 seconds, up from 0.07.

The rule that reads any mixed token after the word "code" as a code was added after seeing misses in this test, so the first row is partly fitted to it. The second row is the fairer figure, and there **hybrid is still worse than keywords alone**. The misses are mostly quantities and ages, such as `15KG` and `70YEAROLD`, that the original snapshot stored as codes. One is a real loss: the product name `HAMILTONC6`, typed without its space or hyphen inside a sentence.

### After re-indexing

`scripts/reindex_codes.py` recalculated the codes in a copy of the released database. It changed 2,166 of 5,413 reports, removed 133 codes and added 185. The sample's published evaluation uses that re-indexed snapshot, released as `v0.2.0-demo-data`.

Every searchable code with a digit was then searched on both copies, with the same answer key, by the ranking before this one and by the current one. The figure is the share of the first ten results that contain the code, for "X stopped during use".

| Codes | Count | Old ranking, old codes | New ranking, old codes | Old ranking, re-indexed | **Both** | Keywords, old codes | Keywords, re-indexed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Every code now stored | 475 | 0.936 | 0.940 | 0.967 | **0.977** | 0.953 | 0.999 |
| Stored before and after | 295 | 0.997 | 0.998 | 0.997 | 0.997 | 0.999 | 0.999 |
| Newly stored | 180 | 0.835 | 0.844 | 0.918 | 0.943 | 0.877 | 1.000 |
| No longer stored | 132 | 0.355 | 0.411 | 0.164 | 0.173 | 0.985 | 0.439 |

The last row is mostly ages, dates, ranges and quantities, so being harder to find is intended. A few are real strings: `316-BLOWER` is now stored as `316`, and `5-FU` is a drug. Some new entries are not device codes either, such as the spine level `L3-4`. Hybrid still misses short bare numbers such as `240`, which a query does not treat as codes.

A report in capitals can hold `LED` as a verb. "THIS ALSO LED TO A DELAY" is stored as the code
`LED`, so a search for `LED` can show it as an exact match. This is an open fault.

## The full database

Built and measured on one laptop on 2026-12-25. `scripts/build_full_database.py check` repeats the first four rows.

| Claim | Check | Result |
| --- | --- | --- |
| No report is missing | Yearly counts per code against openFDA, and each record's hash against the archive | Holds. All 21 counts match and all 1,621,147 records are the same. |
| No hidden report can be found | The keyword index against the hidden flags | Holds for all 1,106,240. |
| Nothing is shown before it was on file | 14 cutoff dates on each code, up to 5,000 reports each | Holds for 180,626 reports read. |
| No contact names are stored | Every stored raw record, and `test_the_slim_copy_keeps_what_the_evaluation_reads_and_no_contact` | Holds. |
| The first page does not read the whole database | `test_the_summary_is_worked_out_once_until_the_data_changes`, `test_a_write_during_the_count_is_not_missed` | Holds. It took 32 seconds and now takes under 0.01. |
| The app says whether its reports are a sample | `test_only_a_finished_full_load_makes_the_database_complete`, `test_the_app_and_dossier_say_whether_the_reports_are_a_sample` | Holds. |
| A search takes under a second | 384 searches: recall notices and short queries, each in eight scopes | 98.4%, with a median of 0.32 seconds and a worst of 1.3. The slowest are long notices about one kind of device, searched among another kind. |
| Search quality is as it was on the test copy | [ANSWER-KEY.md](ANSWER-KEY.md) | The same scores exactly. |

### On a cloud host

The public site (`modal_app.py`) has served the full database since 2026-12-26. `modal_full.py` runs it as a private copy, where every request needs a password (`test_nothing_is_served_without_the_password`). Both use two processor cores on a host in the eastern US. Both tables were measured over the internet from India.

**Public site, 2026-12-26.** Each request opened a new connection. About 0.9 seconds of each time is connection and round trip.

| Request | Time |
| --- | ---: |
| Short searches | 1.1 to 2.4 s |
| First search after a deploy | about 6 s |
| First page after a deploy | about 7 s |
| Device report (`/api/dossier` as JSON), four devices, twice each | 2.6 to 6.9 s |
| PDF export | 7 to 9 s |

**Private copy, 2026-12-25.** A different script measured these, so they cannot be compared directly with the table above. The sample column is the public site as it was then, serving the sample.

| | Public sample site | Full database, private copy |
| --- | ---: | ---: |
| Ten short searches, twice each, median | 0.79 s | 0.83 s |
| Device page, median | 1.28 s | 1.91 s |
| 76 searches, mostly long recall notices, median | not measured | 1.20 s |

After the private copy had slept, the first page took 8 seconds and the first device page another 8. Twice the processor cores did not reliably help. The first ten results matched the laptop's on 76 of 77 searches. The one difference is expected, because processors round the model's numbers differently.

## Do the tests notice a broken rule?

`scripts/mutate.py` breaks one rule at a time in a copy of the project and runs the tests. A break counts as caught only when a test fails, not when a file cannot be imported.

| | Caught |
| --- | --- |
| Audit's 23 breaks, before | 16 |
| All 227 breaks now | 227 |

The audit's breaks are all covered. Two were in precursor code that has been deleted. Several separate cutoff breaks are now one, because the rule is written once. Two breaks turned out to change nothing, so the redundant code behind them was deleted instead: a recall phrase already covered by `recall`, and a second merge of excluded words. The PostgreSQL connection code is not covered by this script, because it needs a server.

## Claims that were withdrawn

| Claim | Why |
| --- | --- |
| "Pre-recall intelligence", "31.3 months of prior reports" and other lead times | The sample was chosen around recalls, so early reports are there by selection. |
| CER, PSUR and attestation wording | Nothing here has been checked against those rules. |
| "Verified" quotes | The check is for an exact copy, not for truth. |
| "Strictly monotonic" text keys | False, see above. |
| "Zero leakage" | Only known phrases can be checked. |
| Shared-prefix and clearance fill percentages | No script reproduced them. |
| Language model labels and reranking | Removed. No published result supported them. |

`test_withdrawn_claims_stay_out_of_user_facing_text` keeps the first four kinds of wording from returning.

## Where this differs from the audit

- **Rounding.** The audit suggested rounding scores to make ranking the same on every machine. Rounding alone moves the problem to the rounding step. Fixed tie-breaking was added too, and the remaining limit is stated.
- **Manufacturer names filed as addresses.** The audit suggested using the report number's prefix for names such as "ST PAUL". All 264 of those reports already get the right manufacturer from their clearance, so for them the change would only raise the G2 score. The rule is used only for reports without a valid clearance number, which are 3 of 5,413 here. G2 is unchanged and still fails.

## Not tested here

- ParadeDB's own keyword ranking. A plain PostgreSQL server ran the other database tests, with that part replaced. CI runs the real thing on synthetic data.
- Reading stored vectors back from ParadeDB, which the new ranking needs. A test covers it in CI, and it was not run here.
- The full load on ParadeDB. On SQLite it is done, see below.
- `data_summary` on PostgreSQL. The tests that would use it need a server.
- Whether any of this helps a person do their work.

## Repeated narratives in the workbench

The single-mode view groups ranked reports with identical sequences of letters by word,
ignoring case, numbers and punctuation. Missing or number-only descriptions stand alone.
These are wording groups, not counts of distinct incidents. Check each report for differences
in quantities and codes. Counts cover the returned hits only. The API keeps the flat ranks
and adds zero-based positions in `narrative_groups`. Comparison, exports and evaluation use
individual reports.

On v0.2.0-demo-data, unscoped hybrid search without a cutoff (166 hits, unchanged candidate
depth) averaged 215/30 = 7.17 groups among the first ten reports and 10 among the first ten
cards. This is a new fixed list, not a reproduction of the earlier 7.0 sample or a relevance test.

pump stopped, infusion pump alarm, battery failure, air in line, occlusion alarm, incorrect dose, pump leaking, flow rate too high, broken syringe, motor failure, ventilator stopped, low pressure alarm, oxygen sensor, breathing circuit, power failure, ventilator alarm, patient injury, screen blank, device overheated, unexpected shutdown, image quality, x ray tube, table movement, detector failure, system error, loss of image, software crash, broken cable, no power, alarm not sounding.

## One scope per page

An independent review before release found that a brand or model search widened to its whole
manufacturer in the chart, groups and dossier: "1054260" showed 100 reports beside a chart of 1,748.
Every view now filters by the same scope. `test_every_view_of_a_name_covers_the_same_reports` and
`test_every_endpoint_reads_combined_filters_the_same_way` hold the rule. A second review found that a
model number such as "8100" was then credited to an unrelated firm with a similar product name, so
the manufacturer is now read from the matching reports, and several are named if there are several.
Afterwards, every brand, model, filing name and manufacturer in the database was tried, with other
names and combined filters: 3,304 cases, with the same total in all four endpoints each time.

Two more reviews found recalls linked by manufacturer alone, and then recalls missed. "1054260", a
Trilogy 100, showed recalls of three other Philips ventilators, while "ZOLL" missed a Class I recall
that names a clearance its reports carry. A recall is now linked if it names one of those
clearances, if the visitor searched its manufacturer or product code, or, when it lists no
clearance, if it names the device and has the same manufacturer. Each one says which. A family and
model are enough, so "PLUM 360 INFUSER COMPATIBLE WITH ..." matches "Plum 360". All 25 recalls
without a clearance up to 2025 were tried against every brand and cleared device in the database:
ten were linked to at least one, and each of those was read and names it. Recalls of tubing sets
for a pump are left out of that pump's page
(`test_a_recall_without_a_clearance_must_name_the_family`).

A manufacturer's reports now include those it filed on a device another firm cleared, such as the
seven that Covidien filed on a Newport ventilator. The page says so
(`test_a_filing_firm_covers_devices_another_firm_cleared`).
Its recalls include those it issued for such a device: "Baxter" had missed 12 of the 40 it issued
(`test_a_firm_has_the_recalls_it_issued_for_another_firms_device`).

A search for a model or catalog number also shows the recalls that list that very number, however
it is spaced and whatever clearance they cite: `21-2120-0105-02L` had missed three. So does a name
that finds exactly the same reports as a number. A number under five characters, such as
8100, also needs the same manufacturer
(`test_a_searched_part_number_has_the_recalls_that_list_it`).

A number that finds nothing as typed is also tried without its spaces, hyphens and underscores, but
only against whole stored numbers: `BI-700-02000` opens the reports filed with `BI70002000`, while
`21-10` never opens a Philips `DS2110X11B`. The page names the stored spellings it used
(`test_a_part_number_is_found_in_another_spelling`).

Every brand and firm name in the database is now looked up as it is stored, and must find every
report that carries it (`test_every_released_name_finds_every_report_that_carries_it`).
"Respironics" is part of several names, while "Respironics, Inc." is all of Philips, so a page
opened by part of a name says so and links to the whole manufacturer
(`test_a_part_of_a_name_is_not_presented_as_the_whole_manufacturer`).

A result had also stated a reporting firm as fact when it was only judged from the reporting site.
It now says how the firm was judged and what name was filed, if any
(`test_the_note_separates_the_reporting_firm_from_the_clearance_holder`).

The first review also found two story reports that the workbench's own cutoff hides, and an
"Overheating" group whose reports described patient burns. Both are fixed.

## Names of failure groups

A group is named after parts and failures from a fixed list, if at least three in ten of its
reports mention them. Before, the most distinctive words were used, which gave names such as
"Provided". A group with no such word says "No single failure named": 47 of the 281 groups on
devices with 20 or more reports, counted with and without a cutoff of 2023-06-01. The name says
what the reports mention, not what caused the failure. No person has judged the names.
