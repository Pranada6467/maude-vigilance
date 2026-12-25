# Answer key for search over every report

`docs/BENCHMARK.md` scores search on small pools, and counts a report as correct only when its
paperwork names the recall. Most such reports are hidden, and reports of the same fault that never
name the recall count as wrong. This key grades reports by what they say, over all 2019-2025
reports on the app's three device codes.

## Protocol, fixed before any search ran for it

- **Recalls:** 48 Class I or II recalls begun in 2019-2025, 16 for each device code, in a fixed
  random order, at most four from one firm per code. Twelve were left out after reading only the
  recall's own text. `SCREENED_OUT` in `scripts/answer_key.py` gives each reason.
- **Query:** the recall's stated reason, over every searchable report on that device code and with
  no cutoff date.
- **Pool:** the first ten different narratives from each of five methods: the current search, the
  hybrid it replaced, keywords, meaning, and newest first. Up to eight reports whose hidden
  paperwork names the recall are added, to check the grader. (It was three. Only seven recalls have
  such reports, so it was raised after the first pool was drawn and before anything was graded.)
- **Grading:** the reports are shuffled and nothing says which method found them.
  - **2, same fault:** the same part or function fails in the way the recall describes.
  - **1, related:** the same symptom, but the text does not show it is this fault, or only part of
    the recall's description fits.
  - **0:** something else, or too little to tell.
  - Any firm's device can earn a 2. The question is whether search finds the fault.
- **Grader:** an AI model, Claude, reading each narrative. No person has checked the grades yet.
- **Measure:** the share of the first ten narratives graded 2. Grades of 1 or 2 are reported too.
- **Search beats another method** if its lead has a 95% interval above zero when recalls are
  resampled and also when whole firms are.
- **Not measured:** how many of all matching reports are found. Only pooled reports are graded.

Search was tuned before this key existed, on the development recalls in `docs/BENCHMARK.md`. Some
of the 48 may be among them, but none of these grades were seen while tuning.

## Grades

1,630 pairs of a recall and a narrative: 221 same fault, 338 related, 1,071 neither. The grades were
committed before any method was scored. `docs/answer-key.json` has all of them.

- **13 recalls have no report graded 2, and 4 of those have none graded 1 either.** They stay in the
  score, where every method gets zero. Either no searchable report describes the fault, or no method
  found it. This key cannot tell which.
- **Check against known reports:** 35 narratives whose hidden paperwork names the recall were mixed
  in, for 7 recalls. 17 were graded 2, 7 were graded 1 and 11 were graded 0. The 11 were read again:
  none describes the fault. Two hold only redaction marks, and one is about an Ethernet port. So
  paperwork that names a recall is not proof that a report describes its fault.
- **Still to do:** `docs/answer-key-check.csv` has 40 graded pairs for a person to grade without
  seeing the answers.

## Result

Share of the first ten different narratives, over 48 recalls. `docs/answer-key-result.json` has each.

| | Current search | Old hybrid | Keywords | Meaning | Newest first |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same fault | **24.0%** | 19.8% | 17.5% | 18.1% | 0.4% |
| Same fault or related | **50.4%** | 49.6% | 49.4% | 45.8% | 2.5% |
| Recalls with a same-fault report in the first ten | 31 | 31 | 30 | 26 | 2 |

Same fault, by device: infusion pumps 33.1%, ventilators 29.4%, X-ray systems 9.4%.

| Current search minus | Same fault, by recall | By firm (21) |
| --- | --- | --- |
| Newest first | +23.5 points (+15.4 to +32.7) | (+15.0 to +33.0) |
| Meaning | +5.8 (+1.7 to +10.4) | (+1.8 to +9.8) |
| Old hybrid | +4.2 (+0.6 to +8.1) | (+0.2 to +8.1) |
| Keywords | +6.5 (-0.2 to +13.3) | (-0.2 to +13.1) |

- **Search beats newest first, meaning alone and the old hybrid** by the rule set beforehand. The lead
  over the old hybrid only just clears it.
- **A lead over keywords is not shown.** Its interval includes zero.
- **When related reports count too, only the lead over newest first is clear.** The others include
  zero. The current search gains by moving the closest matches up, not by finding more on the topic.
- The data was a scratch database of 2019-2025 reports, trimmed as `fetch_benchmark_data.py` does.
