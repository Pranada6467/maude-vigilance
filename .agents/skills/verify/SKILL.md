---
name: verify
description: Verify MAUDE Vigilance changes through guided stories, the React workbench, FastAPI or revamp-eval. Use to reproduce a report or prove a fix with live evidence.
---

# Verify MAUDE Vigilance

Read the [feature map](features/README.md) first. Run commands at the repository root.
Use it with [poteto-mode](../poteto-mode/SKILL.md) for larger changes.

## Launch

Prepare the checkout once. This installs packages, builds the web app, and downloads the
sample database and embedding model. It needs Node 22, curl and lsof or ss, but no login.
In Hoplite it has already run; wait for setup to finish.

```bash
scripts/setup.sh
.agents/skills/verify/control launch
```

After a change under web/, run `npm --prefix web run build` before launching.
For a person to look at the app in Hoplite, start the managed preview (port 3000) instead.

Keep the terminal open. Uvicorn prints its PID and a loopback URL on a free port.
Each run copies the sample for telemetry. Share a finished build only while it
stays unchanged. Stop before rebuilding. Use a fresh browser context per run.

## Doctor

In another shell set PID and PORT from that launch. Require exit zero and JSON
with searchable sample reports. This checks listener ownership, the built index
and real database queries. Repeat on unexpected results.

```bash
proof=$(mktemp -d data/proof.XXXXXXXX)
url="http://127.0.0.1:$PORT"
.agents/skills/verify/control doctor "$PID" "$PORT" > "$proof/health.json"
cat "$proof/health.json"
```

## Drive

Use the browser's accessibility locators or Playwright against $url. For example,
open / and click the button named “What happened next? →”. Follow the mapped
assertions for each affected entry point. Use curl for API checks and the installed
CLI for reports. For timing changes capture comparable browser traces before and after.

## Evidence

Save the route, actions, accessible state and before/after screenshots under
$proof. Record video for motion. Capture commands, stdout, stderr, exit codes
and response bodies. Check written files or read back persistent changes independently.
Use real user controls and data. Mock only at an existing external boundary.
For dry runs inspect network and file changes. Tests alone do not prove a journey.

## Cleanup

Close only your tab and press Ctrl-C in the launch terminal, including on failure.
The wrapper discards its private database. Confirm nothing answers at $url and inspect `ls -lh "$proof"`.
Keep the sample and evidence. Never stop processes by name.
