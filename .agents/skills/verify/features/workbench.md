# Historical workbench

Inspect Smiths Medical evidence at the demo cutoff.

## Sub-features

- bench-demo selects a scenario.
- bench-link restores a device and date from the URL.

## How to get to it (user POV)

Use “Search all devices ↗” or /?workbench, or “Open in workbench ↗” on the first story.

## Driving it with Playwright

Preconditions: the sample contains K111386.

- **Demo.** Run `await page.goto(url + '/?workbench')` and
  `await page.getByRole('button', {name: /Smiths Medical K111386/}).click()`.
  Repeat via `await page.getByRole('link', {name: /Search all devices/}).click()` from /.
- **Link.** From / run `await page.getByRole('link', {name: /Open in workbench/}).click()`.
  Reload the resulting device URL.
- **Check each path.** Require `await page.getByLabel('As-Of Date').inputValue()`
  to equal 2022-03-18, and
  `page.getByRole('region', {name: 'Resolved Device Entity and Provenance'}).getByText('K111386', {exact: true}).first()`
  to be visible.

## Gotchas

Wait for the resolved device. A filled input alone cannot prove resolution. A page-wide search for
K111386 matches a hidden entry under “Top devices” first, so look inside the region.
