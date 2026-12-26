# MAUDE Vigilance in brief

MAUDE Vigilance searches FDA device reports as they stood on a date you choose, groups them by failure, and exports the evidence. It covers infusion pumps, facility ventilators and fluoroscopic X-ray systems.

The figures behind this page are in [README.md](../README.md) (evaluation) and [SPEC.md](../SPEC.md) (data). They are generated, so they are not repeated here.

## What it does

- **Looks back honestly.** A search as of a date returns only what FDA had received by then, and holds back text that was probably added later.
- **Finds exact codes.** A typed error code or part number puts the reports that contain it first.
- **Quotes exactly.** Every quote is copied character for character from the report it cites.
- **Runs locally.** The search model runs on the machine, and no text goes to a language model.

## What the data can and cannot show

The live demo has every report FDA received from 2019 to 2025 on these devices. Two thirds are hidden because their text mentions a recall or correction. Reports do not say how many devices are in use, so they cannot give failure rates, compare manufacturers, or show that a recall could have been predicted.

## Four problems in the public data

1. The recall class and the device identifiers are in different datasets, and the obvious field for joining them lists unrelated devices.
2. Narratives can be added long after a report was received, and openFDA does not say when.
3. Box H9 can name a recall in a report that is older than the recall.
4. One manufacturer appears under many names, and some names are filed for several manufacturers.

## How good is the search?

- **Better than chance** on the retrospective test, by a clear margin.
- **Better than sorting by date**, by a clear margin, on 86 recalls that had never been scored and with dates evened out ([BENCHMARK.md](BENCHMARK.md)). Reports about one recall arrive together, so where dates are not evened out, newest first can still score higher. It does in the sample. Among only the reports on file before a recall, neither has a clear lead.
- **Mixed against its own best single method.** It is better on the 86 recalls and on the full database's 15 Track 2 test recalls. On the sample's seven it scored lower, with an interval that includes zero.
- **Manufacturer names alone are not reliable enough** to pass their own gate. The clearance number is what makes the links work. A new lookup for reports without one missed its target too, because firms change hands.

The main limit in the sample is the number of recalls.

## Beyond hospitals

It has only been run on FDA data. Factory maintenance logs share some of the same problems: free text, codes inside prose, and causes added after the fact. Nothing has been tried there.
