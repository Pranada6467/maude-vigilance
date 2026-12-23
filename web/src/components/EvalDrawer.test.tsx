// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EvalDrawer } from "./EvalDrawer";

function gate(gate_id: string, details: Record<string, unknown>) {
  return {
    gate_id,
    name: gate_id,
    passed: true,
    metric_name: "metric",
    measured_value: 1,
    threshold: "== 1",
    details,
  };
}

function serveReport(gates: unknown[], extra: Record<string, unknown> = {}) {
  const report = {
    run_id: "eval-test",
    created_at: "2026-01-01T00:00:00Z",
    backend: "sqlite",
    git_sha: "abc1234",
    passed_all_gates: true,
    gates,
    tracks: [],
    ablations: {},
    notes: [],
    ...extra,
  };
  vi.stubGlobal("fetch", async (url: string) => {
    const body = url.includes("/api/eval/latest") ? report : {};
    return new Response(JSON.stringify(body), {
      status: url.includes("/api/eval/latest") ? 200 : 500,
      headers: { "Content-Type": "application/json" },
    });
  });
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("EvalDrawer gate summaries", () => {
  const g4 = {
    clusters_evaluated: 4,
    llm_attempted: 4,
    llm_first_attempt_accepted: 1,
    deterministic_fallback: 2,
    quotes_verified: 9,
    total_quotes: 9,
    model_provenance: "gpt-test",
  };

  it("shows scan coverage, a dirty tree, and LLM reliability apart from final quotes", async () => {
    serveReport(
      [gate("G0", { scanned_rows: 5309, total_rows: 5309, canary_passed: true }), gate("G4", g4)],
      { git_dirty: true }
    );
    render(<EvalDrawer open onClose={() => {}} />);
    expect(await screen.findByText(/5,309\/5,309 indexed texts/)).toBeTruthy();
    expect(screen.getByText(/abc1234 \(dirty\)/)).toBeTruthy();
    expect(screen.getByText(/9\/9 final quotes verified · 2\/4 clusters/).textContent).toContain(
      "LLM first attempt accepted: 1/4 (gpt-test)"
    );
  });

  it("says no LLM was called instead of implying it was reliable", async () => {
    serveReport([gate("G4", { ...g4, llm_attempted: 0, deterministic_fallback: 4 })]);
    render(<EvalDrawer open onClose={() => {}} />);
    expect(await screen.findByText(/no LLM called/)).toBeTruthy();
  });

  it("still summarizes reports saved before provenance was recorded", async () => {
    serveReport([
      gate("G0", { texts_scanned: 5000, canary_passed: true }),
      gate("G4", { total_quotes: 66, verified_quotes: 66 }),
    ]);
    render(<EvalDrawer open onClose={() => {}} />);
    expect(await screen.findByText(/Scanned 5,000 texts/)).toBeTruthy();
    expect(screen.getByText(/66\/66 verbatim spans verified/)).toBeTruthy();
  });
});
