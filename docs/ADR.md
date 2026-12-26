# Decisions

Why MAUDE Vigilance works the way it does. The rules themselves are in [SPEC.md](../SPEC.md), the measurements behind them in its data table, and the checks in [EVIDENCE.md](EVIDENCE.md).

## 1. Join the two recall datasets and ignore `openfda.k_number`

`device/enforcement` has the recall class and dates but no device identifiers. `device/recall` has the identifiers. The two are joined on the recall number.

`openfda.k_number` looks like a device identifier but lists every clearance with the same product code. Using it would link a recall to hundreds of unrelated devices, so only the K-numbers on the recall or report itself are read.

**Cost.** Some recalls name no K-number. They are matched on product code and manufacturer, which is broader.

## 2. Use the text key to estimate when a narrative was written

A report's received date never changes, but narratives can be added later, and openFDA does not say when. Text keys rise roughly with time, so an unusually high key for its date suggests a later text. Only the earliest "Description of Event or Problem" is ever indexed, never a manufacturer's later narrative.

**Cost.** Keys are not strictly in date order. The limit is an estimate, and it hides some reports that were on file. A tighter or looser limit would trade one error for the other, and the public data cannot show which reports fall on which side.

## 3. Hide Box H9 from search and use it only to score search

Box H9 can name the recall that a report led to, and can be filled in after the recall. Shown to a searcher of the past, it gives the answer away. Hidden from search, it is a free set of correct answers.

It comes in three forms: recall numbers, recall event ids, and a firm number with a date. The last names no recall, so it is matched to that firm's recalls within 45 days.

**Cost.** Reports that never name a recall are counted as wrong answers even when they describe the same failure.

## 4. Write each rule once and keep two databases

SQLite runs everywhere without setup and serves the demo, now with every report. ParadeDB was added for a full load, before SQLite was shown to manage one. The two once had separate copies of every query. Now both inherit one set, and each adds only what differs.

**Cost.** ParadeDB has been tested in CI on synthetic data only, never with the full load.

## 5. Embed each distinct narrative once, on this machine

Many reports share the same text. Embeddings are stored by a hash of the text after case, spacing and FDA redaction marks are normalized. The stored narrative itself is never changed, so quotes stay exact. The model runs locally, so no report text leaves the machine.

If the model cannot load, search says so. It used to switch silently to vectors made from hashes, which looked like the real thing.

## 6. No language model

Earlier versions could ask a language model to label failure groups and parse queries. No published result ever used it, so its quality was unknown. Labels and query parsing now follow fixed rules.

An optional reranker was removed as well. On the test recalls it scored lower than the default search and was more than ten times slower.

Rerankers were tried again on 74 development recalls, in two kinds, and added at most 0.013 to the search that ships. They stay out.

**Cost.** Rule-based labels are plain, and the parser understands only the phrasings it was given.

## 7. Judge search against simple baselines

A search score means little alone. The evaluation therefore includes a random order, newest first, and each search method by itself, with intervals. In the small sample, newest first scored higher than the default search on the test recalls, because reports about one recall arrive together. With every report, search leads when it can see them all, and has no clear lead when it sees only those from before a recall. The [README](../README.md#evaluation) and [SAMPLE-EVALUATION.md](SAMPLE-EVALUATION.md) have the two runs.

A separate benchmark evens out the dates over 86 fresh recalls, and there search wins clearly. See [BENCHMARK.md](BENCHMARK.md).

## 8. Name the reporting firm and the clearance holder separately

The firm that files a report is often not the one that was granted the clearance, because firms are bought and supply each other. One name cannot answer both questions. A valid clearance number settles the holder. Without one, a small table of sites, brands and models gives an answer, a short list, or nothing.

**Cost.** The table goes out of date when a firm changes hands. That made it miss its accuracy target on later years.

## 9. Keep FDA's records outside the search database

The full database holds 1.6 million reports. Storing each raw record in it as well would make it several times larger and would put contact names next to the search. The records are kept whole in compressed files instead, and the database has the few filed fields that gate G2 reads. It can be rebuilt from those files in about ten minutes.

**Cost.** The archive has to be kept. Without it, a rebuild means downloading 11.4 GB again.
