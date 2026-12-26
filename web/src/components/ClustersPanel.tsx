import type { FailureCluster } from "../types";

interface ClustersPanelProps {
  clusters: FailureCluster[];
  onSelectCode: (code: string) => void;
}

export function ClustersPanel({ clusters, onSelectCode }: ClustersPanelProps) {
  return (
    <section className="panel" aria-label="Failure-Mode Clusters">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">
            Failure modes
            <span className="badge mono">{clusters.length}</span>
          </h2>
          <div className="panel-subtitle">
            Groups the newest 250 reports at most. Percentages are shares of the reports grouped here, not failure rates. Select a code to search for it.
          </div>
        </div>
      </div>

      <div className="panel-body">
        {clusters.length === 0 ? (
          <div className="muted-note">
            No failure modes found for this device and date.
          </div>
        ) : (
          <div className="clusters-grid">
            {clusters.map((cluster) => (
              <article key={cluster.cluster_id} className="cluster-card">
                <div className="cluster-head">
                  <h3 className="cluster-title">{cluster.label}</h3>
                  <div className="pill-list">
                    <span className="badge mono">
                      {cluster.event_count.toLocaleString()} reports ({cluster.share_pct.toFixed(1)}%)
                    </span>
                  </div>
                </div>

                <div className="share-bar-track" aria-hidden="true">
                  <div
                    className="share-bar-fill"
                    style={{ width: `${Math.min(100, Math.max(4, cluster.share_pct))}%` }}
                  />
                </div>

                {cluster.top_codes.length > 0 && (
                  <div className="pill-list">
                    {cluster.top_codes.slice(0, 8).map((code) => (
                      <button
                        key={code}
                        type="button"
                        className="badge badge-code badge-code-clickable"
                        onClick={() => onSelectCode(code)}
                        title={`Search for exact code ${code}`}
                      >
                        {code}
                      </button>
                    ))}
                  </div>
                )}

                {cluster.summary && <div className="muted-note">{cluster.summary}</div>}

                {cluster.quotes.map((q) => (
                  <blockquote key={`${q.mdr_report_key}-${q.char_start}`} className="quote-box">
                    <div>“{q.quote}”</div>
                    <footer className="quote-footer">
                      <span className="mono">
                        Report {q.report_number || q.mdr_report_key} · {q.date_received}
                      </span>
                      {q.verified ? (
                        <span className="badge badge-verified">exact quote</span>
                      ) : (
                        <span className="badge">not an exact quote</span>
                      )}
                    </footer>
                  </blockquote>
                ))}
              </article>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
