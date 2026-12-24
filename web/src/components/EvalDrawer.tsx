import { useCallback, useEffect, useState } from "react";
import { fetchLatestEval, fetchUsageSummary } from "../api";
import type {
  EvalComparison,
  EvalReport,
  GateOutcome,
  GateResult,
  NoEvalRunsResponse,
  UsageSummaryResponse,
} from "../types";

interface EvalDrawerProps {
  open: boolean;
  onClose: () => void;
}

const OUTCOMES: Record<GateOutcome, { label: string; badge: string }> = {
  pass: { label: "PASS", badge: "badge-verified" },
  fail: { label: "FAIL", badge: "badge-class1" },
  inconclusive: { label: "INCONCLUSIVE", badge: "" },
};

const MODES: [id: string, label: string][] = [
  ["random", "Random order"],
  ["newest_first", "Newest first"],
  ["bm25", "Keywords"],
  ["exact_code", "Exact code"],
  ["dense", "Meaning"],
  ["hybrid", "Hybrid"],
];

const SPLITS: Record<EvalComparison["split"], string> = {
  test: "test, 2023 to 2025",
  train: "train, to 2022",
  all: "both",
};

function isEvalReport(val: EvalReport | NoEvalRunsResponse): val is EvalReport {
  return "run_id" in val;
}

function gateNote(gate: GateResult): string | null {
  const d = gate.details as Record<string, number | undefined>;
  switch (gate.gate_id) {
    case "G0":
      return `Read ${d.scanned_rows?.toLocaleString()} of ${d.total_rows?.toLocaleString()} searchable texts. This finds only the recall phrases it knows.`;
    case "G1":
      return `Track 1 has ${d.track1_cases} recalls and Track 2 has ${d.track2_cases}. ${d.reserved_recall_groups ?? 0} later recalls are held out.`;
    case "G2":
      return `${d.correct_rows?.toLocaleString()} of ${d.scored_rows?.toLocaleString()} reports got the right manufacturer from the filed name.`;
    case "G3":
      return typeof d.ci_low === "number" && typeof d.ci_high === "number"
        ? `95% interval ${d.ci_low.toFixed(3)} to ${d.ci_high.toFixed(3)}, from ${d.cases} recalls.`
        : null;
    case "G4":
      return `${d.quotes_verified} of ${d.total_quotes} quotes match their report exactly.`;
    default:
      return null;
  }
}

function ComparisonTable({ rows }: { rows: EvalComparison[] }) {
  return (
    <section aria-label="Ranking quality">
      <h3 className="cluster-title">Does search beat simple baselines?</h3>
      <p className="muted-note">
        Scores are nDCG@10: 1.0 puts every matching report first. Track 1 searches only reports on
        file before the recall began, and Track 2 searches all of them. In the original candidates,
        matching reports cluster near the recall date, so sorting by date scores well on its own.
        Date-matched candidates remove that advantage. The samples are small, and the test recalls
        were also used to develop this ranking, so they no longer test it. The earlier ranking
        scored higher on the 16 original recalls: 0.612 against 0.532.
      </p>
      <div className="scroll-table" tabIndex={0}>
        <table className="data-table">
          <thead>
            <tr>
              <th>Recalls</th>
              {MODES.map(([id, label]) => (
                <th key={id} className="num-cell">{label}</th>
              ))}
              <th className="num-cell">Hybrid minus random (95% interval)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => {
              const gain = row.hybrid_gain.random;
              return (
                <tr key={`${row.track}-${row.pool}-${row.split}`}>
                  <td>
                    Track {row.track.startsWith("track1") ? "1" : "2"},{" "}
                    {row.pool.replace("_", "-")}, {SPLITS[row.split]} ({row.cases})
                  </td>
                  {MODES.map(([id]) => (
                    <td key={id} className="num-cell">{row.modes[id].ndcg_at_10.toFixed(3)}</td>
                  ))}
                  <td className="num-cell">
                    {gain.delta.toFixed(3)} ({gain.ci_low.toFixed(3)} to {gain.ci_high.toFixed(3)})
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function EvalDrawer({ open, onClose }: EvalDrawerProps) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<EvalReport | NoEvalRunsResponse | null>(null);
  const [usage, setUsage] = useState<UsageSummaryResponse | null>(null);

  const loadDrawerData = useCallback(() => {
    setLoading(true);
    setError(null);
    void Promise.allSettled([fetchLatestEval(), fetchUsageSummary()]).then(
      ([evalRes, usageRes]) => {
        if (evalRes.status === "fulfilled") setData(evalRes.value);
        else setError("Failed to load the evaluation report.");
        setUsage(usageRes.status === "fulfilled" ? usageRes.value : null);
        setLoading(false);
      }
    );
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

  const report = data && isEvalReport(data) ? data : null;

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Evaluation and usage"
      onClick={onClose}
    >
      <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-header">
          <div>
            <h2 className="panel-title">Evaluation</h2>
            <div className="panel-subtitle">How well search works on this data, and what is unproven</div>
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
          {loading && !data && <div className="muted-note">Loading the latest evaluation…</div>}
          {error && <div className="error-banner">{error}</div>}
          {!loading && !error && data && !report && (
            <p className="muted-note">
              This database has no evaluation yet. Run{" "}
              <code className="mono">revamp-eval run</code> to create one.
            </p>
          )}

          {report && (
            <>
              <section aria-label="Gates">
                <div className="muted-note mono">
                  {report.run_id} · {report.backend}
                  {report.git_sha ? ` · ${report.git_sha.slice(0, 8)}` : ""}
                  {report.git_dirty ? " (dirty)" : ""}
                </div>
                <div className="recall-stack">
                  {report.gates.map((gate) => {
                    const outcome = OUTCOMES[gate.outcome];
                    return (
                      <div key={gate.gate_id} className="gate-card">
                        <div className="gate-card-head">
                          <div>
                            <strong className="mono">{gate.gate_id}</strong> {gate.name}
                          </div>
                          <span className={`badge ${outcome.badge}`}>{outcome.label}</span>
                        </div>
                        <div className="muted-note mono">
                          {gate.measured_value.toFixed(4)} (needs {gate.threshold})
                        </div>
                        <div className="muted-note">{gateNote(gate)}</div>
                      </div>
                    );
                  })}
                </div>
              </section>
              {report.comparisons.length > 0 && <ComparisonTable rows={report.comparisons} />}
              {report.notes.length > 0 && (
                <section aria-label="Notes">
                  <h3 className="cluster-title">Notes</h3>
                  <ul className="muted-note">
                    {report.notes.map((note) => (
                      <li key={note}>{note}</li>
                    ))}
                  </ul>
                </section>
              )}
            </>
          )}

          {usage && (
            <p className="muted-note">
              Usage on this server: {usage.unique_sessions.toLocaleString()} sessions,{" "}
              {(usage.by_event_type.search ?? 0).toLocaleString()} searches,{" "}
              {usage.feedback_votes.up ?? 0} helpful and {usage.feedback_votes.down ?? 0} unhelpful
              votes.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
