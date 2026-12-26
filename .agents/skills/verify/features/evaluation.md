# Sample evaluation

Export a readable report and its machine-readable counterpart.

## Sub-features

- eval-run computes gates and writes both files.

## How to get to it (user POV)

Run revamp-eval from the repository root.

## Driving it with revamp-eval

Preconditions: use a new proof directory and a disposable sample copy.

- **Prepare.** Run `cp data/revamp.db "$proof/eval.db"`.
- **Export.** Run `DATABASE_URL="sqlite:///$proof/eval.db" .venv/bin/revamp-eval run --output-dir "$proof/report"`.
  Require exit zero and inspect eval_report.json and eval_report.md for matching gate outcomes.
  Remove only the disposable eval.db copy after the process exits.

## Gotchas

Successful export can include failed gates. Report them separately. Never use publish for this check.
