import { useCallback, useEffect, useState } from "react";
import { fetchLatestEval, fetchUsageSummary } from "../api";
import type {
  EvalReport,
  GateResult,
  NoEvalRunsResponse,
  UsageSummaryResponse,
} from "../types";

interface EvalDrawerProps {
  open: boolean;
  onClose: () => void;
}

function isEvalReport(val: EvalReport | NoEvalRunsResponse): val is EvalReport {
  return "run_id" in val;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function formatSliceLabel(key: string): string {
  return key
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function extractSliceTables(
  report: EvalReport
): { title: string; rows: Record<string, Record<string, number>> }[] {
  const tables: { title: string; rows: Record<string, Record<string, number>> }[] = [];

  for (const gate of report.gates) {
    const details = asRecord(gate.details);
    if (!details) continue;
    for (const [key, val] of Object.entries(details)) {
      if (!key.startsWith("slice_") && key !== "slices") continue;
      const sliceObj = asRecord(val);
      if (!sliceObj) continue;
      const parsed: Record<string, Record<string, number>> = {};
      for (const [sliceName, modeScores] of Object.entries(sliceObj)) {
        const modeRec = asRecord(modeScores);
        if (!modeRec) continue;
        const numericScores: Record<string, number> = {};
        for (const [m, score] of Object.entries(modeRec)) {
          if (typeof score === "number" && Number.isFinite(score)) {
            numericScores[m] = score;
          }
        }
        if (Object.keys(numericScores).length > 0) {
          parsed[sliceName] = numericScores;
        }
      }
      if (Object.keys(parsed).length > 0) {
        tables.push({ title: formatSliceLabel(key), rows: parsed });
      }
    }
  }
  return tables;
}

function extractSplitSummary(report: EvalReport): {
  corpusScope: string | null;
  trainCount: number | null;
  testCount: number | null;
  track1Cases: number | null;
  track2Cases: number | null;
} {
  const g1 = report.gates.find((g) => g.gate_id === "G1");
  const details = asRecord(g1?.details);
  if (!details) {
    return {
      corpusScope: null,
      trainCount: null,
      testCount: null,
      track1Cases: null,
      track2Cases: null,
    };
  }
  return {
    corpusScope: typeof details.corpus_scope === "string" ? details.corpus_scope : null,
    trainCount: typeof details.track2_train === "number" ? details.track2_train : null,
    testCount: typeof details.track2_test === "number" ? details.track2_test : null,
    track1Cases: typeof details.track1_cases === "number" ? details.track1_cases : null,
    track2Cases: typeof details.track2_cases === "number" ? details.track2_cases : null,
  };
}

function extractTrainTestSplitTable(
  report: EvalReport
): {
  evalSplit: string | null;
  trainCases: number;
  testCases: number;
  rows: {
    mode: string;
    trainNdcg10?: number;
    trainRecall50?: number;
    testNdcg10?: number;
    testRecall50?: number;
  }[];
} | null {
  const g3 = report.gates.find((g) => g.gate_id === "G3");
  const details = asRecord(g3?.details);
  const splitMetrics = asRecord(details?.split_metrics);
  if (!splitMetrics) return null;

  const trainObj = asRecord(splitMetrics.train);
  const testObj = asRecord(splitMetrics.test);
  const trainModes = asRecord(trainObj?.modes);
  const testModes = asRecord(testObj?.modes);
  if (!trainModes && !testModes) return null;

  const modeNames = Array.from(
    new Set([...Object.keys(trainModes ?? {}), ...Object.keys(testModes ?? {})])
  );
  if (modeNames.length === 0) return null;

  const numField = (obj: Record<string, unknown> | null, key: string): number | undefined => {
    const v = obj?.[key];
    return typeof v === "number" && Number.isFinite(v) ? v : undefined;
  };

  return {
    evalSplit: typeof details?.g3_eval_split === "string" ? details.g3_eval_split : null,
    trainCases: typeof trainObj?.case_count === "number" ? trainObj.case_count : 0,
    testCases: typeof testObj?.case_count === "number" ? testObj.case_count : 0,
    rows: modeNames.map((mode) => {
      const tr = asRecord(trainModes?.[mode]);
      const te = asRecord(testModes?.[mode]);
      return {
        mode,
        trainNdcg10: numField(tr, "ndcg_at_10"),
        trainRecall50: numField(tr, "recall_at_50"),
        testNdcg10: numField(te, "ndcg_at_10"),
        testRecall50: numField(te, "recall_at_50"),
      };
    }),
  };
}

function getGateDetailSummary(gate: GateResult): string | null {
  const d = asRecord(gate.details);
  if (!d) return null;
  if (gate.gate_id === "G0" && typeof d.scanned_rows === "number") {
    return `Scanned ${d.scanned_rows.toLocaleString()}/${Number(
      d.total_rows
    ).toLocaleString()} indexed texts · Canary: ${d.canary_passed ? "PASS" : "FAIL"}`;
  }
  // Reports persisted before full-corpus scanning capped the scan without recording a total.
  if (gate.gate_id === "G0" && typeof d.texts_scanned === "number") {
    return `Scanned ${d.texts_scanned.toLocaleString()} texts · Canary: ${
      d.canary_passed ? "PASS" : "FAIL"
    }`;
  }
  if (gate.gate_id === "G1" && typeof d.track2_cases === "number") {
    const train = typeof d.track2_train === "number" ? d.track2_train : "?";
    const test = typeof d.track2_test === "number" ? d.track2_test : "?";
    return `Track 1: ${String(d.track1_cases ?? 0)} · Track 2: ${d.track2_cases} (Train ${train} / Test ${test})`;
  }
  if (gate.gate_id === "G2" && typeof d.scored_rows === "number") {
    const consistency = asRecord(d.referential_consistency);
    return `Masked accuracy: ${String(d.correct_rows ?? 0)}/${d.scored_rows} · Coverage: ${String(
      d.resolved_rows ?? 0
    )}/${String(d.event_rows ?? 0)} · Referential consistency: ${String(
      consistency?.exact_matches ?? 0
    )}/${String(consistency?.pair_count ?? 0)}`;
  }
  // Reports persisted before K-number masking only measured the clearance join.
  if (gate.gate_id === "G2" && typeof d.pair_count === "number") {
    return `Referential consistency only: ${String(d.exact_matches ?? 0)}/${d.pair_count}`;
  }
  if (gate.gate_id === "G3" && typeof d.ci_low === "number" && typeof d.ci_high === "number") {
    return `95% CI [${d.ci_low.toFixed(4)}, ${d.ci_high.toFixed(4)}] · Recommended: ${String(
      d.recommended_mode ?? "hybrid"
    )}`;
  }
  if (gate.gate_id === "G4" && typeof d.clusters_evaluated === "number") {
    const llm =
      d.llm_attempted === 0
        ? "no LLM called"
        : `LLM first attempt accepted: ${String(d.llm_first_attempt_accepted)}/${String(
            d.llm_attempted
          )} (${String(d.model_provenance)})`;
    return `${String(d.quotes_verified)}/${String(
      d.total_quotes
    )} final quotes verified · ${String(d.deterministic_fallback)}/${
      d.clusters_evaluated
    } clusters labeled deterministically · ${llm}`;
  }
  if (gate.gate_id === "G4" && typeof d.total_quotes === "number") {
    return `${String(d.verified_quotes ?? 0)}/${d.total_quotes} verbatim spans verified`;
  }
  return null;
}

export function EvalDrawer({ open, onClose }: EvalDrawerProps) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<EvalReport | NoEvalRunsResponse | null>(null);
  const [usage, setUsage] = useState<UsageSummaryResponse | null>(null);
  const [usageError, setUsageError] = useState<string | null>(null);

  const loadDrawerData = useCallback(() => {
    setLoading(true);
    setError(null);
    setUsageError(null);
    Promise.allSettled([fetchLatestEval(), fetchUsageSummary()])
      .then(([evalRes, usageRes]) => {
        if (evalRes.status === "fulfilled") {
          setData(evalRes.value);
        } else {
          setError(
            evalRes.reason instanceof Error
              ? evalRes.reason.message
              : "Failed to load evaluation report."
          );
        }

        if (usageRes.status === "fulfilled") {
          setUsage(usageRes.value);
        } else {
          setUsageError(
            usageRes.reason instanceof Error
              ? usageRes.reason.message
              : "Failed to load usage telemetry."
          );
        }
      })
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (!open) return;
    loadDrawerData();
  }, [open, loadDrawerData]);

  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement;
    const escape = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    document.addEventListener("keydown", escape);
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    document.querySelector<HTMLButtonElement>(".drawer-header button:last-child")?.focus();
    return () => {
      document.removeEventListener("keydown", escape);
      document.body.style.overflow = overflow;
      if (previous instanceof HTMLElement) previous.focus();
    };
  }, [open, onClose]);

  if (!open) return null;

  const evalReport = data && isEvalReport(data) ? data : null;
  const splitSummary = evalReport ? extractSplitSummary(evalReport) : null;
  const trainTestTable = evalReport ? extractTrainTestSplitTable(evalReport) : null;
  const sliceTables = evalReport ? extractSliceTables(evalReport) : [];
  const g3Details = evalReport
    ? asRecord(evalReport.gates.find((g) => g.gate_id === "G3")?.details)
    : null;
  const recommendedMode =
    typeof g3Details?.recommended_mode === "string" ? g3Details.recommended_mode : null;
  const latencyByMode = asRecord(g3Details?.latency_ms);

  const ablationEntries = evalReport ? Object.entries(evalReport.ablations) : [];
  const ablationMetrics =
    ablationEntries.length > 0 ? Object.keys(ablationEntries[0][1] ?? {}) : [];
  const bestByMetric: Record<string, number> = {};
  for (const metric of ablationMetrics) {
    bestByMetric[metric] = Math.max(
      ...ablationEntries.map(([, vals]) => vals[metric] ?? Number.NEGATIVE_INFINITY)
    );
  }

  const searchCount = usage?.by_event_type.search ?? 0;
  const pdfExportCount = usage?.by_event_type.pdf_export ?? 0;
  const dossierViewCount = usage?.by_event_type.dossier_view ?? 0;
  const totalExports = pdfExportCount + dossierViewCount;
  const clickCount = usage?.by_event_type.click ?? 0;
  const upVotes = usage?.feedback_votes.up ?? 0;
  const downVotes = usage?.feedback_votes.down ?? 0;
  const totalVotes = upVotes + downVotes;

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Evaluation Gates G0-G4 and Live Usage Telemetry"
      onClick={onClose}
    >
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-header">
          <div>
            <h2 className="panel-title">Evaluation and usage</h2>
            <div className="panel-subtitle">
              Quality checks G0–G4 and activity from the current deployment
            </div>
          </div>
          <div className="pill-list">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={loadDrawerData}
              disabled={loading}
            >
              {loading ? "Refreshing…" : "Refresh"}
            </button>
            <button type="button" className="btn btn-secondary btn-sm" onClick={onClose}>
              Close
            </button>
          </div>
        </div>

        <div className="drawer-body">
          {/* Usage summary */}
          <section aria-label="Usage summary">
            <div className="drawer-section-head">
              <h3 className="cluster-title">Usage summary</h3>
              <span className="badge mono">/api/usage/summary</span>
            </div>
            {usageError && <div className="error-banner">{usageError}</div>}
            {!usage && !usageError && loading && (
              <div className="muted-note">Loading usage telemetry…</div>
            )}
            {usage && (
              <div className="telemetry-grid">
                <div className="telemetry-kpi">
                  <div className="telemetry-kpi-label">Unique Sessions</div>
                  <div className="telemetry-kpi-val mono">
                    {usage.unique_sessions.toLocaleString()}
                  </div>
                  <div className="telemetry-kpi-sub">
                    {usage.total_events.toLocaleString()} total events
                  </div>
                </div>
                <div className="telemetry-kpi">
                  <div className="telemetry-kpi-label">Searches</div>
                  <div className="telemetry-kpi-val mono">{searchCount.toLocaleString()}</div>
                  <div className="telemetry-kpi-sub">
                    {clickCount.toLocaleString()} report clicks
                  </div>
                </div>
                <div className="telemetry-kpi">
                  <div className="telemetry-kpi-label">Exports</div>
                  <div className="telemetry-kpi-val mono">{totalExports.toLocaleString()}</div>
                  <div className="telemetry-kpi-sub">
                    PDF: {pdfExportCount} · Views: {dossierViewCount}
                  </div>
                </div>
                <div className="telemetry-kpi">
                  <div className="telemetry-kpi-label">Relevance Votes</div>
                  <div className="telemetry-kpi-val mono">
                    <span className="vote-up-text">👍 {upVotes}</span>
                    <span className="muted-note"> / </span>
                    <span className="vote-down-text">👎 {downVotes}</span>
                  </div>
                  <div className="telemetry-kpi-sub">
                    {totalVotes > 0
                      ? `${Math.round((upVotes / totalVotes) * 100)}% helpful (${totalVotes} votes)`
                      : "No votes recorded yet"}
                  </div>
                </div>
              </div>
            )}
          </section>

          {loading && !data && <div className="muted-note">Loading latest evaluation run…</div>}
          {error && <div className="error-banner">{error}</div>}

          {!loading && !error && data && !evalReport && (
            <div className="gate-card">
              <h3 className="cluster-title">No Evaluation Runs Recorded Yet</h3>
              <p className="muted-note">
                Execute <code className="mono">revamp-eval</code> against the active database to
                verify Gates G0–G4 and populate retrieval ablation metrics.
              </p>
            </div>
          )}

          {evalReport && (
            <>
              {/* Run Overview + G0-G4 Gate Badge Strip */}
              <div className="gate-card">
                <div className="gate-card-head">
                  <div>
                    <strong className="mono">Run {evalReport.run_id}</strong>
                    <div className="muted-note mono">
                      {evalReport.created_at} · backend: {evalReport.backend}
                      {evalReport.git_sha ? ` · ${evalReport.git_sha.slice(0, 8)}` : ""}
                      {evalReport.git_dirty ? " (dirty)" : ""}
                    </div>
                  </div>
                  <span
                    className={`badge ${
                      evalReport.passed_all_gates ? "badge-verified" : "badge-class1"
                    }`}
                  >
                    {evalReport.passed_all_gates ? "ALL GATES PASSED" : "GATE ATTENTION"}
                  </span>
                </div>

                <div className="gate-badge-strip" aria-label="G0 through G4 Gate Status">
                  {evalReport.gates.map((gate) => (
                    <span
                      key={gate.gate_id}
                      className={`gate-pill ${gate.passed ? "gate-pill-pass" : "gate-pill-fail"}`}
                      title={`${gate.gate_id} ${gate.name}: ${gate.measured_value.toFixed(4)} (${gate.threshold})`}
                    >
                      <span className="mono">{gate.gate_id}</span>
                      <span>{gate.passed ? "PASS" : "FAIL"}</span>
                    </span>
                  ))}
                </div>
              </div>

              {/* Detailed Gate Cards */}
              <div>
                <h3 className="cluster-title" style={{ marginBottom: 8 }}>
                  Gate Verification Breakdown (G0–G4)
                </h3>
                <div className="recall-stack">
                  {evalReport.gates.map((gate) => {
                    const extra = getGateDetailSummary(gate);
                    return (
                      <div key={gate.gate_id} className="gate-card">
                        <div className="gate-card-head">
                          <div>
                            <strong className="mono">{gate.gate_id}</strong> — {gate.name}
                          </div>
                          <span
                            className={`badge ${gate.passed ? "badge-verified" : "badge-class1"}`}
                          >
                            {gate.passed ? "PASS" : "FAIL"}
                          </span>
                        </div>
                        <div className="muted-note mono">
                          {gate.metric_name}: <strong>{gate.measured_value.toFixed(4)}</strong>{" "}
                          (threshold: {gate.threshold})
                        </div>
                        {extra && (
                          <div className="muted-note" style={{ marginTop: 3 }}>
                            {extra}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Retrieval Ablation Table + Train/Test Split Context */}
              {ablationEntries.length > 0 && (
                <div>
                  <div className="drawer-section-head">
                    <h3 className="cluster-title">Search performance by method</h3>
                    {recommendedMode && (
                      <span className="badge badge-code">
                        Recommended: {recommendedMode}
                      </span>
                    )}
                  </div>

                  {splitSummary &&
                    (splitSummary.trainCount !== null ||
                      splitSummary.testCount !== null ||
                      splitSummary.corpusScope !== null) && (
                      <div className="split-context-bar">
                        <span className="badge">
                          Split: <strong className="mono">Train {splitSummary.trainCount ?? "—"}</strong>{" "}
                          / <strong className="mono">Test {splitSummary.testCount ?? "—"}</strong>
                        </span>
                        {splitSummary.corpusScope && (
                          <span className="badge mono">Scope: {splitSummary.corpusScope}</span>
                        )}
                        {splitSummary.track1Cases !== null && (
                          <span className="badge mono">
                            Track 1: {splitSummary.track1Cases} · Track 2:{" "}
                            {splitSummary.track2Cases ?? "—"}
                          </span>
                        )}
                      </div>
                    )}

                  <div className="scroll-table" tabIndex={0}><table className="data-table">
                    <thead>
                      <tr>
                        <th>Channel / Mode</th>
                        {ablationMetrics.map((metric) => (
                          <th key={metric} className="num-cell">
                            {metric}
                          </th>
                        ))}
                        {latencyByMode && <th className="num-cell">p50 / p95 ms</th>}
                      </tr>
                    </thead>
                    <tbody>
                      {ablationEntries.map(([modeName, metrics]) => {
                        const lat = asRecord(latencyByMode?.[modeName]);
                        const p50 = typeof lat?.p50_ms === "number" ? lat.p50_ms : null;
                        const p95 = typeof lat?.p95_ms === "number" ? lat.p95_ms : null;
                        return (
                          <tr key={modeName}>
                            <td className="mono" style={{ fontWeight: 600 }}>
                              {modeName}
                              {recommendedMode === modeName && (
                                <span
                                  className="badge badge-verified"
                                  style={{ marginLeft: 6, fontSize: 10 }}
                                >
                                  best
                                </span>
                              )}
                            </td>
                            {ablationMetrics.map((metric) => {
                              const val = metrics[metric];
                              const isBest =
                                typeof val === "number" &&
                                Math.abs(val - bestByMetric[metric]) < 1e-6;
                              return (
                                <td
                                  key={metric}
                                  className={`num-cell ${isBest ? "num-cell-best" : ""}`}
                                >
                                  {typeof val === "number" ? val.toFixed(4) : "—"}
                                </td>
                              );
                            })}
                            {latencyByMode && (
                              <td className="num-cell">
                                {p50 !== null && p95 !== null
                                  ? `${p50.toFixed(1)} / ${p95.toFixed(1)}`
                                  : "—"}
                              </td>
                            )}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table></div>
                </div>
              )}

              {/* Train vs Test Split Metrics Table (graceful when absent) */}
              {trainTestTable && (
                <div>
                  <div className="drawer-section-head">
                    <h3 className="cluster-title">Training and test results</h3>
                    <span className="badge mono">
                      Train (&le;2022): {trainTestTable.trainCases} · Test (&ge;2023):{" "}
                      {trainTestTable.testCases}
                    </span>
                  </div>
                  <div className="scroll-table" tabIndex={0}><table className="data-table">
                    <thead>
                      <tr>
                        <th>Mode</th>
                        <th className="num-cell">Train nDCG@10</th>
                        <th className="num-cell">Train R@50</th>
                        <th className="num-cell">Test nDCG@10</th>
                        <th className="num-cell">Test R@50</th>
                      </tr>
                    </thead>
                    <tbody>
                      {trainTestTable.rows.map((row) => (
                        <tr key={row.mode}>
                          <td className="mono" style={{ fontWeight: 600 }}>
                            {row.mode}
                          </td>
                          <td className="num-cell">
                            {row.trainNdcg10 !== undefined ? row.trainNdcg10.toFixed(4) : "—"}
                          </td>
                          <td className="num-cell">
                            {row.trainRecall50 !== undefined ? row.trainRecall50.toFixed(4) : "—"}
                          </td>
                          <td className="num-cell">
                            {row.testNdcg10 !== undefined ? row.testNdcg10.toFixed(4) : "—"}
                          </td>
                          <td className="num-cell">
                            {row.testRecall50 !== undefined ? row.testRecall50.toFixed(4) : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table></div>
                </div>
              )}

              {/* Optional Slice Breakdown Tables (graceful when absent) */}
              {sliceTables.length > 0 && (
                <div>
                  <h3 className="cluster-title" style={{ marginBottom: 8 }}>
                    Query Slice Breakdown
                  </h3>
                  <div className="recall-stack">
                    {sliceTables.map((sliceTable) => {
                      const sliceEntries = Object.entries(sliceTable.rows);
                      const modeCols =
                        sliceEntries.length > 0 ? Object.keys(sliceEntries[0][1]) : [];
                      return (
                        <div key={sliceTable.title} className="gate-card">
                          <div className="meta-cell-label" style={{ marginBottom: 6 }}>
                            {sliceTable.title}
                          </div>
                          <div className="scroll-table" tabIndex={0}><table className="data-table">
                            <thead>
                              <tr>
                                <th>Query Slice</th>
                                {modeCols.map((m) => (
                                  <th key={m} className="num-cell">
                                    {m}
                                  </th>
                                ))}
                              </tr>
                            </thead>
                            <tbody>
                              {sliceEntries.map(([sliceName, scores]) => (
                                <tr key={sliceName}>
                                  <td style={{ fontWeight: 600 }}>
                                    {formatSliceLabel(sliceName)}
                                  </td>
                                  {modeCols.map((m) => (
                                    <td key={m} className="num-cell">
                                      {typeof scores[m] === "number"
                                        ? scores[m].toFixed(4)
                                        : "—"}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table></div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Run & Slice Notes */}
              {evalReport.notes.length > 0 && (
                <div>
                  <h3 className="cluster-title" style={{ marginBottom: 6 }}>
                    Run &amp; Slice Notes
                  </h3>
                  <ul className="muted-note" style={{ margin: 0, paddingLeft: 18 }}>
                    {evalReport.notes.map((n, i) => (
                      <li key={i}>{n}</li>
                    ))}
                  </ul>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
