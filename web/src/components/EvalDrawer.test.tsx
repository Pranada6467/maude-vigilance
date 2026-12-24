// @vitest-environment jsdom
import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EvalDrawer } from "./EvalDrawer";

function gate(gate_id: string, outcome: string, details: Record<string, unknown>) {
  return {
    gate_id,
    name: `${gate_id} name`,
    passed: outcome === "pass",
    outcome,
    metric_name: "metric",
    measured_value: 0.0375,
    threshold: "== 1",
    details,
  };
}

function serve(body: unknown) {
  vi.stubGlobal("fetch", async (url: string) =>
    new Response(JSON.stringify(url.includes("/api/eval/latest") ? body : {}), {
      status: url.includes("/api/eval/latest") ? 200 : 500,
      headers: { "Content-Type": "application/json" },
    })
  );
}

const score = (ndcg_at_10: number) => ({ ndcg_at_10, recall_at_20: 0, mrr: 0 });

const report = {
  run_id: "eval-test",
  created_at: "2026-01-01T00:00:00Z",
  backend: "sqlite",
  git_sha: "abc1234",
  git_dirty: true,
  passed_all_gates: false,
  gates: [
    gate("G0", "pass", { scanned_rows: 5309, total_rows: 5309 }),
    gate("G3", "inconclusive", { ci_low: -0.002, ci_high: 0.09, cases: 7 }),
    gate("G4", "pass", { quotes_verified: 9, total_quotes: 9 }),
  ],
  comparisons: [
    {
      track: "track2_h9_blinded",
      pool: "date_matched",
      split: "test",
      cases: 3,
      modes: {
        random: score(0.111),
        newest_first: score(0.222),
        bm25: score(0.333),
        exact_code: score(0),
        dense: score(0.444),
        hybrid: score(0.555),
      },
      best_channel: "dense",
      hybrid_gain: { random: { delta: 0.444, ci_low: -0.1, ci_high: 0.9 } },
    },
  ],
  notes: ["1 recall is reserved."],
};

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("EvalDrawer", () => {
  it("shows an inconclusive gate as inconclusive, not as a pass or a fail", async () => {
    serve(report);
    render(<EvalDrawer open onClose={() => {}} />);
    const card = (await screen.findByText("G3 name")).closest<HTMLElement>(".gate-card")!;
    expect(within(card).getByText("INCONCLUSIVE")).toBeTruthy();
    expect(within(card).queryByText(/PASS|FAIL/)).toBeNull();
    expect(within(card).getByText(/from 7 recalls/)).toBeTruthy();
    expect(screen.getByText(/abc1234 \(dirty\)/)).toBeTruthy();
    expect(screen.getByText(/9 of 9 quotes match their report exactly/)).toBeTruthy();
  });

  it("puts the baselines beside the search scores", async () => {
    serve(report);
    render(<EvalDrawer open onClose={() => {}} />);
    const row = (await screen.findByText(/date-matched, test/)).closest("tr")!;
    expect(row.textContent).toContain("0.1110.2220.3330.0000.4440.555");
    expect(row.textContent).toContain("0.444 (-0.100 to 0.900)");
    expect(screen.getByText(/looked at once during development/)).toBeTruthy();
  });

  it("says when there is no evaluation", async () => {
    serve({ status: "no_eval_runs" });
    render(<EvalDrawer open onClose={() => {}} />);
    expect(await screen.findByText(/no evaluation yet/)).toBeTruthy();
  });
});
