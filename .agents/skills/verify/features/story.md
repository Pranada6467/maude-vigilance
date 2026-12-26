# Story reveal

Readers can reveal the recall after examining earlier reports.

## Sub-features

- story-show reveals the outcome.
- story-hide returns to the earlier evidence.

## How to get to it (user POV)

Open / on the first device and scroll below the report.

## Driving it with Playwright

Preconditions: “Before the recall” is visible and the outcome is collapsed.

- **Show.** Run `await page.getByRole('button', {name: 'What happened next? →'}).click()`.
  Require “One month after the cutoff” and an expanded “Hide recall ↑” button.
- **Hide.** Run `await page.getByRole('button', {name: 'Hide recall ↑'}).click()`.
  Require the heading to disappear and the original button to return collapsed.

## Gotchas

Stories use bundled reports. This journey cannot prove API search works.
