# MAUDE Vigilance

Search FDA device reports as they stood on a chosen date. [SPEC.md](SPEC.md) has the data
and evaluation rules and a code map. [docs/ADR.md](docs/ADR.md) has the decisions.

## Before starting

- Base work on the latest `main` of `Pranada6467/maude-vigilance`, on a new branch. Check open
  branches and pull requests, because the work may already be in progress.
- Run `bash scripts/setup.sh` in a fresh clone. It installs packages, builds the web app and
  downloads the sample database. Hoplite runs it for you through `.hoplite/settings.json`.
- This repository is public. Never commit secrets, databases or anything else from `data/`.

## Working with pstack

The pstack skills are committed in `.agents/skills`, and `.claude/skills` links there. Do not
edit the copied ones ([PSTACK.md](.agents/skills/PSTACK.md)).

Read [poteto-mode](.agents/skills/poteto-mode/SKILL.md) in full and follow it when a task
touches several files, involves a design choice, or is a bug or slowdown whose cause is not
yet known. It picks the playbook and the other skills. Do smaller tasks directly.

Prove changes to the running app with [verify](.agents/skills/verify/SKILL.md): launch it, use
it as a visitor would, and keep evidence. When a route or control changes, update its
[feature map](.agents/skills/verify/features/README.md) in the same change.

- **Models:** [.claude/pstack-models.md](.claude/pstack-models.md) names the Claude model for
  each role. Read it before starting subagents from a Claude session. In a session on another
  provider, such as GPT Astra, ignore its model names and let subagents use the session's
  default, because Hoplite subagents cannot switch provider.
- **On Hoplite:** the skills use Claude Code tool names. Use the matching Hoplite tools
  (`subagent_control` for `Agent`, `task_list` for the todo list, `shell` for `Bash`).
- **Subagents on Hoplite:** use them as the skills ask. The exception is a session paid by a
  Claude subscription, where Hoplite stops them before they start. There, do the work in this
  thread and say in the result that no independent review ran. Never present your own review
  as an independent one. Do not switch billing or start other threads unless asked.

## Where features live

- `web/src/main.tsx` selects the page. Keep each page's CSS imported by its own component so
  the production build loads the right styles.
- `web/src/Stories.tsx` is the default guided demo at `/`. Its cases use sample reports bundled
  in `web/src/stories.json`, which `scripts/build_stories.py` generates.
- `web/src/App.tsx` and `web/src/components/` are the workbench at `/?workbench`. It calls the API.
- Shared data rules are in `src/revamp/db/repository.py`. Query parsing and failure labels are
  rule based, in `src/revamp/retrieval/`. No language model is used.

## Data and results

- `data/revamp.db` is the sample: small, and gathered around recalls. The public site uses the
  full database, which is far larger and not needed for normal work.
- Take figures from README.md and `docs/`, and do not copy them elsewhere.
- Never edit the published reports or generated blocks by hand. `revamp-eval publish` writes them.

## Checks

```sh
uv run pytest -q
uv run ruff check .
npm --prefix web run build && npm --prefix web test
uv run python scripts/mutate.py   # for data rule changes; takes a few minutes
```

## Publishing

Push, merge or deploy only when asked. Merging does not deploy. The site on Modal is deployed
by hand, and its database file must never be overwritten. Follow
[README.md](README.md#deploy-to-modal).
