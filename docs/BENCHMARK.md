# Benchmark for search and manufacturer names

This is separate from the two published evaluations: the [README](../README.md#evaluation) scores the
full database and [SAMPLE-EVALUATION.md](SAMPLE-EVALUATION.md) the 5,413-report sample. Below, "the
released database" means that sample. This benchmark uses public FDA data that was downloaded for
the purpose and is not in the repository.

`scripts/fetch_benchmark_data.py` gets the data without an API key. It reads 11.4 GB of 2019-2025
report files and keeps about 0.6 GB. Files from 2026 are never requested, and recalls that began in
2026 are dropped while the recall file is read.

## Search

### What was wrong with the old test

Reports that name a recall arrive in bunches. In the old test pools, the received date alone
separated the correct reports from the rest almost perfectly for six of the seven test recalls. So
"newest first" was partly reading the answer. The date-matched pools fixed that, but only three
test recalls were left, far too few to decide anything.

### Protocol, fixed before the fresh test was scored

- **Recalls:** Class I or II, begun in 2019-2025, on any device. The query is the recall's stated
  reason. The correct answers are the reports that name the recall in Box H9, which search never
  sees.
- **Pools:** each correct report is joined by four others that cite the same clearance number, were
  received within 30 days of it, and do not name the recall. A pool has 5 to 25 correct reports.
  Repeated narratives and reports that mention a recall are left out. Reports are picked in a fixed
  random order, and no search runs while pools are built.
- **Development:** the 22 recalls that the published evaluation had scored or listed, recalls on 11
  related device codes, and 70% of firms on other devices. All choices were made here.
- **Fresh test:** 20 new recalls on the app's own three device codes, and 66 on other devices from
  firms kept out of that part of development. `docs/benchmark-cases.json` lists every case.
- **Measure:** nDCG@10, with each recall counted once.
- **Compared with:** newest first, oldest first, random order, keywords, meaning, and the hybrid
  search that this one replaces.
- **Smallest difference 86 recalls can show** (80% power, spread as in development): 0.10 against
  newest first and 0.04 against the old hybrid. With 20 recalls it is 0.21 and 0.09.
- **Search beats date order** if, over all 86 recalls, its lead over newest first, oldest first and
  random order each has a 95% interval above zero. That must hold when recalls are resampled and
  also when whole firms are, because Medtronic alone has 31 of the 86.
- **For the app's own devices** the same is claimed only if the 20 recalls show it by themselves.
  They come from three firms, too few to resample firms.
- **The new search beats the old one** if that lead also has both intervals above zero.
- **Scored once** by `scripts/score_benchmark.py test`, through the code the app runs.

A related firm can be on both sides: HeartWare is in development and belongs to Medtronic. Four
fresh recalls also share one or two identical narratives, but no correct report, with development.

### What was tried

About 60 variants of 16 ideas were scored, all on development recalls. The gain is over the old
hybrid, with a 95% interval over the 74 development recalls.

| Idea | Best variant | Gain in nDCG@10 |
| --- | --- | --- |
| Keywords alone | BM25 | -0.050 (-0.100 to -0.001) |
| Meaning alone | bge-small | -0.011 (-0.028 to +0.005) |
| Other ways to join ranks | equal ranks, or added scores | -0.006 (-0.035 to +0.024) |
| Meaning, minus what all candidates share | | -0.038 (-0.068 to -0.009) |
| Splitting the query into parts | best part counts | -0.013 (-0.044 to +0.015) |
| Rules that cut the recall notice down | added to the original query | +0.020 (-0.004 to +0.044) |
| Search again with the top reports' meaning | top 5 | +0.025 (-0.012 to +0.064) |
| Search again with the top reports' words | RM3 | +0.001 (-0.035 to +0.037) |
| Support from similar reports | | +0.027 (-0.009 to +0.067) |
| Reranking with a cross-encoder | MiniLM, added to the rest | +0.005 (-0.027 to +0.038) |
| Word-by-word matching | ColBERT-small, added to the rest | -0.001 (-0.029 to +0.029) |
| A larger or different embedding model | bge-base, added to the rest | +0.020 (-0.004 to +0.048) |
| **Shorter query plus similar reports (chosen)** | meaning counted double | **+0.042 (+0.011 to +0.074)** |
| The same with bge-base or the cross-encoder in place of the shorter query | | +0.055 (+0.023 to +0.091) |

Four ideas were tried only on an earlier, flawed version of the pools (see below):

| Idea | Gain in nDCG@10 |
| --- | --- |
| Matching sentence by sentence | -0.039, and -0.008 when added to whole reports. It had looked like +0.066 on 18 recalls |
| A ranker learned from development recalls | +0.041 (+0.010 to +0.073) |
| A learned adjustment of the query's meaning | -0.070 (-0.109 to -0.030) |
| SPLADE, a learned keyword model | About level with the old hybrid. The full run was stopped |

The chosen search needs no new model. Adding a model gained at most 0.013 more, well inside the
noise, for a second model to download and run. The learned ranker gained no more either, and nobody
could say why it ranks as it does. In a harder check on 42 of the
earlier pools, widened until about 7% of reports were correct, the chosen search gained +0.053 (+0.013 to +0.094).

### Choices made after seeing results

- The chosen idea, its settings and the harder check were all picked from development scores.
- The first pools treated "EXEMPT" as a clearance number, so 44 of 200 mixed unrelated devices and
  were too easy. This was found and fixed after development scores and before any fresh score. The
  chosen search stayed the same. One fresh recall was dropped for sharing a correct report with
  development.
- The first run on the fresh recalls stopped before it showed any score, because one report's
  narrative is only the redaction mark "(B)(4)" and cannot be ranked by meaning. Such reports are
  now placed last for every method, and the test was then run.
- Resampling firms was added when the number of recalls per firm was seen, before any fresh score.

### Result on the fresh test

nDCG@10 on recalls that had never been scored. `docs/benchmark-test.json` has every recall.

| Recalls | Random | Newest first | Oldest first | Keywords | Meaning | Old hybrid | New hybrid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All 86 | 0.218 | 0.185 | 0.181 | 0.512 | 0.528 | 0.537 | **0.577** |
| 20 on the app's device codes | 0.212 | 0.178 | 0.172 | 0.558 | 0.518 | 0.531 | **0.584** |
| 66 on other devices | 0.219 | 0.187 | 0.184 | 0.498 | 0.530 | 0.538 | **0.576** |

| New hybrid minus | All 86, by recall | All 86, by firm (17) | 20 on the app's codes, by recall |
| --- | --- | --- | --- |
| Random | +0.360 (+0.289 to +0.428) | (+0.212 to +0.438) | +0.371 (+0.228 to +0.513) |
| Newest first | +0.393 (+0.320 to +0.463) | (+0.246 to +0.469) | +0.405 (+0.262 to +0.545) |
| Oldest first | +0.396 (+0.322 to +0.470) | (+0.261 to +0.470) | +0.412 (+0.255 to +0.567) |
| Old hybrid | +0.041 (+0.013 to +0.070) | (+0.004 to +0.061) | +0.053 (-0.010 to +0.117) |

- **Search beats date order: yes**, by every rule set in advance, and on the app's own devices too.
  It scored higher than newest first on 71 of the 86 recalls. The old hybrid also beat it, by
  +0.352 (+0.279 to +0.422). The old test could not show this.
- **The new hybrid beats the old one: yes over all 86**, by a small margin. The 20 recalls on the
  app's own devices do not settle it by themselves.

### One change after the fresh test

Trying the app showed a problem that the pools hide, because they hold almost no repeated narratives. In the released database, copies of one narrative supported each other and filled the first page. Now each narrative counts once and does not support its own copies.

| Ranking | Different narratives in the first ten results, mean of 30 everyday queries |
| --- | ---: |
| Old hybrid | 8.4 |
| New hybrid, as tested on the 86 recalls | 6.2 |
| New hybrid, as it is now | 7.0 |

The queries are short ones written for this check, such as "battery failed during transport". **Repeats are still more common than before.** What is left is mostly narratives that differ by a few words.

Six of the 86 fresh pools do hold a copied narrative, so the change moves that score from 0.577 to 0.580. The test had been opened by then, so 0.577 remains the result, and `docs/benchmark-test.json` is the run of the ranking as it was frozen.

### What the result does not say

- Dates were evened out on purpose. When someone looks for one known burst of reports, sorting by
  date can still work well. It scored higher in the original pools of the released database.
- **On the released database's old recalls the new hybrid scored lower than the old one.** On the 16
  recalls of Track 2 the change was -0.066 (-0.159 to +0.019) for the ranking as frozen, and is
  -0.080 (-0.169 to -0.005) since the repeat fix, so the drop is no longer within the noise. These
  recalls had all been seen before, but it was the same data the app served then.
- That drop was seen after the fresh test. One more check followed, on development recalls, with
  wrong answers from the whole product code and not one clearance. The rule set beforehand was to
  go back to the old hybrid unless the new one led there too. It led by +0.050 (+0.014 to +0.086)
  over 67 recalls, so it stayed. That one-off script is not in the repository.
- Reports about the same failure that never name the recall count as wrong. This lowers every score.

## Manufacturer names

### Why gate G2 asks the wrong question

G2 scores whether the filed name alone gives the *applicant of the clearance*. That mixes two
questions. On the sample, it also scores them on reports picked around recalls.

- **Who reported it?** The firm that filed the report.
- **Who holds the clearance?** The applicant of the 510(k), who may since have been bought.

`src/revamp/ingest/linkage.py` answers them separately. A valid clearance number still decides the
holder. Without one:

1. The reporting firm is the filed name if that is a known firm. If not, it is the firm that the
   report number's site usually files as. If neither works, the answer is "unconfirmed".
2. The clearance holder is looked up by brand, then model, then site, then name, among reports that
   do cite a clearance. If nine in ten of them agree, that is the answer. Otherwise up to three
   candidates are listed in order.

### Protocol, fixed before the held-out score

- **Fitting:** reports received in 2019-2022 on the app's three device codes. All rules, limits and
  the table (`linkage.json`) come from these.
- **Held out:** reports received in 2023-2025, minus every report in the released database.
- **Known firms:** firms with a clearance or an FDA registration for the three codes. No alias was
  added by hand for this.
- **Test 1, reporting firm.** Hide a known filed name and ask the site for it. This stands in for
  the blank and junk names, which have no correct answer on file.
- **Test 2, clearance holder.** Hide the clearance number and predict its applicant. Only the
  answers given as sure are held to the target. Choices are reported next to them.
- **Baseline:** the filed name alone.
- **Target:** at least 95% right. A page shows 20 reports, and more than one wrong name on it is
  too many. The lower end of the 95% interval must reach it, and so must the average over sites, so
  that one large firm cannot carry the result. Intervals resample whole sites.
- **Scored once** by `scripts/fit_linkage.py score`.

Two things were known when the target was set. The score on the fitting years, with the table fitted
on 2019 to mid-2021 and tested on the rest, was above 99%. And the released database had been read
in detail, which is why its reports are left out.

### Held-out result

Scored once, on 364,144 reports from 2023-2025. **It missed the target.**

| Test | Right | 95% interval over sites | Average over sites | Filed name alone |
| --- | ---: | --- | --- | --- |
| 1. Reporting firm from the site, name hidden | 98.7% | 91.9% to 100.0% | 99.0% (97.6% to 100.0%) | not possible |
| 2. Clearance holder, answers given as sure (97.2% of reports) | 99.1% | 93.0% to 100.0% | 95.4% (91.2% to 98.6%) | 95.4%, average over sites 73.2% |

The rules were not changed afterwards. Most errors are firms that changed hands after the table was
fitted: one former Smiths Medical site now files as ICU Medical. So the table goes out of date, and
needs a new fit each year or so. For the 9,731 reports with a choice, the right holder was among
those listed 98.4% of the time, but only 76.4% as an average over sites.

In the full FDA data, the filed name alone is right about as often as gate G2 asks. The sample's
G2 score of 84.1% is mostly a feature of how it was picked, around recalls. One firm causes 264 of its 855 errors by
filing the city "ST PAUL" as its name.

### One name fix after the held-out result

Two applicants were not joined to the firm that files the reports. "Sigma Intl.", which cleared
the Spectrum pump, was kept apart from Baxter. "Cardinal Health 303", which cleared the Alaris
pumps, was kept apart from Becton Dickinson. In the 2019-2025 files, all but 16 of the reports on
K042121 and K091308 that name a firm were filed by Baxter or CareFusion.

Both are now joined, and the table was fitted again on the same 2019-2022 reports. The held-out
reports had been opened by then, so 99.1% above remains the result. Scored again for information:

| Test 2, answers given as sure | Share of reports | Right | 95% interval over sites | Average over sites |
| --- | ---: | ---: | --- | --- |
| As scored once | 97.2% | 99.1% | 93.0% to 100.0% | 95.4% (91.2% to 98.6%) |
| After the name fix | 99.5% | 99.8% | 98.8% to 100.0% | 96.1% (91.9% to 99.2%) |

Test 1 is unchanged, so the target is still missed. The released database keeps the old names until
it is built again.

`docs/manufacturer-review-sheet.csv` lists unclear held-out reports for a person to label. Its
answer columns are blank, and no person has checked any label here.
