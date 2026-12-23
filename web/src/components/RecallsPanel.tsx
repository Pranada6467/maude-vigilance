import type { LinkedRecallSummary, TemporalJumpContext } from "../types";

interface RecallsPanelProps {
  recalls: LinkedRecallSummary[];
  activeAsOfDate: string;
  isHistoricalCutoff: boolean;
  temporalJump: TemporalJumpContext | null;
  onJumpPreRecall: (recall: LinkedRecallSummary, cutoffDate: string) => void;
  onResetToLatest: () => void;
}

function isClassOne(classification: string): boolean {
  const upper = classification.toUpperCase();
  return upper.includes("CLASS I") && !upper.includes("CLASS II") && !upper.includes("CLASS III");
}

export function subtractDaysIso(isoDate: string, days: number): string | null {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(isoDate.trim());
  if (!match) return null;
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const utcMs = Date.UTC(year, month - 1, day) - days * 86_400_000;
  return new Date(utcMs).toISOString().slice(0, 10);
}

export function RecallsPanel({
  recalls,
  activeAsOfDate,
  isHistoricalCutoff,
  temporalJump,
  onJumpPreRecall,
  onResetToLatest,
}: RecallsPanelProps) {
  return (
    <section className="panel" aria-label="Linked FDA Recalls">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">
            Linked FDA Class I / II Recalls
            <span className="badge mono">{recalls.length}</span>
          </h2>
          <div className="panel-subtitle">
            Joined recall &amp; enforcement records with 1-click 6m pre-recall temporal jump
          </div>
        </div>
        {(isHistoricalCutoff || temporalJump) && (
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={onResetToLatest}
          >
            Reset to Latest
          </button>
        )}
      </div>

      <div className="panel-body">
        {temporalJump && (
          <div className="recall-leakage-proof">
            <div>
              <strong>Pre-Recall Inspection Active:</strong>{" "}
              <span className="mono">{temporalJump.recallNumber}</span> (initiated{" "}
              <span className="mono">{temporalJump.initiationDate}</span>) is structurally
              excluded at cutoff <span className="mono">{temporalJump.cutoffDate}</span>.
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={onResetToLatest}
            >
              Reset to Latest
            </button>
          </div>
        )}

        {recalls.length === 0 ? (
          <div className="muted-note">
            No linked Class I or Class II FDA recalls matched this device scope before{" "}
            <span className="mono">{activeAsOfDate || "latest"}</span>.
            {isHistoricalCutoff && (
              <>
                {" "}
                Recalls are shown from their report date, or initiation date when no report date is available.
              </>
            )}
          </div>
        ) : (
          <div className="recall-stack recall-scroll">
            {recalls.map((rec) => {
              const cls1 = isClassOne(rec.classification);
              const preRecallDate = rec.initiation_date
                ? subtractDaysIso(rec.initiation_date, 180)
                : null;
              const isJumpTarget =
                preRecallDate !== null && activeAsOfDate === preRecallDate;

              return (
                <article
                  key={rec.recall_number}
                  className={`recall-item ${cls1 ? "recall-item-class1" : "recall-item-class2"}`}
                >
                  <div className="recall-item-top">
                    <div className="pill-list">
                      <span className={`badge ${cls1 ? "badge-class1" : "badge-class2"}`}>
                        {rec.classification || "Recall"}
                      </span>
                      <strong className="mono">{rec.recall_number}</strong>
                      <span className="muted-note mono">RES {rec.res_event_number}</span>
                    </div>
                    <span className="muted-note mono">
                      Initiated {rec.initiation_date ?? "—"}
                    </span>
                  </div>

                  {rec.lead_time_months !== null && (
                    <div className="precursor-callout">
                      <span className="precursor-metric mono">
                        {rec.lead_time_months.toFixed(1)} months of prior reports
                      </span>
                      <span>
                        {rec.precursor_count.toLocaleString()} clean pre-recall MDRs since{" "}
                        <span className="mono">{rec.first_precursor_date ?? "—"}</span>
                      </span>
                    </div>
                  )}

                  <p className="recall-text">
                    <strong>Reason:</strong> {rec.reason_for_recall || "Not provided."}
                  </p>
                  {rec.root_cause_description && (
                    <p className="recall-root-cause">
                      <strong>FDA Root Cause:</strong> {rec.root_cause_description}
                    </p>
                  )}

                  {preRecallDate && (
                    <div className="recall-actions-row">
                      <button
                        type="button"
                        className={`btn btn-sm ${
                          isJumpTarget ? "btn-primary" : "btn-temporal"
                        }`}
                        onClick={() => onJumpPreRecall(rec, preRecallDate)}
                      >
                        Inspect 6m Pre-Recall (As-Of {preRecallDate})
                      </button>
                      {(isHistoricalCutoff || isJumpTarget) && (
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={onResetToLatest}
                        >
                          Reset to Latest
                        </button>
                      )}
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
