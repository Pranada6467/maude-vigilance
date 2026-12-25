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
