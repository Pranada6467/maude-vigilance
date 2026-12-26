import { useMemo, useState } from "react";
import type { LinkedRecallSummary, TimelineBucket } from "../types";

interface TimelineChartProps {
  timeline: TimelineBucket[];
  recalls: LinkedRecallSummary[];
  /** Every FDA report is stored, rather than a sample. */
  complete?: boolean;
}

type Granularity = "monthly" | "quarterly";

function aggregateQuarterly(buckets: TimelineBucket[]): TimelineBucket[] {
  const map = new Map<string, { count: number; eventTypes: Record<string, number> }>();
  for (const b of buckets) {
    const [year, monthStr] = b.period.split("-");
    const month = Number(monthStr);
    if (!year || Number.isNaN(month)) continue;
    const quarter = Math.floor((month - 1) / 3) + 1;
    const key = `${year}-Q${quarter}`;
    const existing = map.get(key) ?? { count: 0, eventTypes: {} };
    existing.count += b.count;
    for (const [k, v] of Object.entries(b.event_types)) {
      existing.eventTypes[k] = (existing.eventTypes[k] ?? 0) + v;
    }
    map.set(key, existing);
  }
  return Array.from(map.entries())
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([period, val]) => ({
      period,
      count: val.count,
      event_types: val.eventTypes,
    }));
}

function recallPeriodForGranularity(initDate: string, granularity: Granularity): string {
  const [year, monthStr] = initDate.split("-");
  if (granularity === "monthly") return `${year}-${monthStr}`;
  const q = Math.floor((Number(monthStr) - 1) / 3) + 1;
  return `${year}-Q${q}`;
}

export function TimelineChart({ timeline, recalls, complete = false }: TimelineChartProps) {
  const [granularity, setGranularity] = useState<Granularity>("monthly");
  const [hoveredPeriod, setHoveredPeriod] = useState<string | null>(null);

  const series = useMemo(
    () => (granularity === "quarterly" ? aggregateQuarterly(timeline) : timeline),
    [timeline, granularity]
  );

  const recallMarkers = useMemo(() => {
    const markers = new Map<string, LinkedRecallSummary[]>();
    for (const r of recalls) {
      if (!r.initiation_date) continue;
      const p = recallPeriodForGranularity(r.initiation_date, granularity);
      const list = markers.get(p) ?? [];
      list.push(r);
      markers.set(p, list);
    }
    return markers;
  }, [recalls, granularity]);

  const activeBucket = useMemo(() => {
    if (!series.length) return null;
    if (hoveredPeriod) {
      return series.find((b) => b.period === hoveredPeriod) ?? series[series.length - 1];
    }
    return series[series.length - 1];
  }, [series, hoveredPeriod]);

  const maxCount = Math.max(...series.map((s) => s.count), 1);
  const svgW = 680;
  const svgH = 200;
  const padL = 42;
  const padR = 14;
  const padT = 18;
  const padB = 34;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;
  const step = series.length > 0 ? plotW / series.length : plotW;
  const barW = Math.min(34, step * 0.72);
  const labelEvery = Math.max(1, Math.ceil(series.length / 8));

  return (
    <section className="panel" aria-label="Failure-Mode Timeline">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">Searchable reports</h2>
          <div className="panel-subtitle">
            By month received.{" "}
            {complete
              ? "Reports that mention a recall or correction are hidden, so a dip here may not exist in the full FDA data."
              : "The sample favours recalled devices, so a rise or gap here may not exist in the full FDA data."}
          </div>
        </div>
        <div className="segmented" role="group" aria-label="Timeline granularity">
          <button
            type="button"
            className={`seg-btn ${granularity === "monthly" ? "seg-btn-active" : ""}`}
            onClick={() => setGranularity("monthly")}
          >
            Monthly
          </button>
          <button
            type="button"
            className={`seg-btn ${granularity === "quarterly" ? "seg-btn-active" : ""}`}
            onClick={() => setGranularity("quarterly")}
          >
            Quarterly
          </button>
        </div>
      </div>

      <div className="panel-body">
        {series.length === 0 ? (
          <div className="muted-note">
            No searchable reports before the selected date.
          </div>
        ) : (
          <div className="chart-wrap">
            <svg
              width="100%"
              viewBox={`0 0 ${svgW} ${svgH}`}
              role="group"
              aria-label="Searchable reports by date received"
            >
              {[0, 0.5, 1].map((frac) => {
                const y = padT + plotH * (1 - frac);
                const val = Math.round(maxCount * frac);
                return (
                  <g key={frac}>
                    <line
                      x1={padL}
                      y1={y}
                      x2={svgW - padR}
                      y2={y}
                      stroke="#e2e8f0"
                      strokeDasharray={frac === 0 ? undefined : "3,3"}
                    />
                    <text
                      x={padL - 6}
                      y={y + 3}
                      fontSize="10"
                      fill="#64748b"
                      textAnchor="end"
                      fontFamily="monospace"
                    >
                      {val}
                    </text>
                  </g>
                );
              })}

              {series.map((bucket, idx) => {
                const h = bucket.count ? Math.max(2, (bucket.count / maxCount) * plotH) : 0;
                const x = padL + idx * step + (step - barW) / 2;
                const y = padT + plotH - h;
                const isActive = activeBucket?.period === bucket.period;
                const hasRecall = recallMarkers.has(bucket.period);

                return (
                  <g
                    key={bucket.period}
                    tabIndex={0}
                    role="button"
                    aria-label={`${bucket.period}, ${bucket.count} ${bucket.count === 1 ? "report" : "reports"}`}
                    aria-pressed={isActive}
                    onClick={() => setHoveredPeriod(bucket.period)}
                    onKeyDown={event => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        setHoveredPeriod(bucket.period);
                      }
                    }}
                    onMouseEnter={() => setHoveredPeriod(bucket.period)}
                    onFocus={() => setHoveredPeriod(bucket.period)}
                    style={{ cursor: "pointer" }}
                  >
                    <rect
                      x={x}
                      y={y}
                      width={barW}
                      height={h}
                      rx={2}
                      fill={isActive ? "#1e40af" : hasRecall ? "#b45309" : "#2563eb"}
                      opacity={isActive ? 1 : 0.85}
                    />
                    {hasRecall && (
                      <line
                        x1={x + barW / 2}
                        y1={padT - 4}
                        x2={x + barW / 2}
                        y2={padT + plotH}
                        stroke="#b91c1c"
                        strokeWidth={1.2}
                        strokeDasharray="3,2"
                      />
                    )}
                    {(series.length - 1 - idx) % labelEvery === 0 && (
                      <text
                        x={x + barW / 2}
                        y={svgH - 10}
                        fontSize="9.5"
                        fill="#475569"
                        textAnchor="middle"
                        fontFamily="monospace"
                      >
                        {bucket.period}
                      </text>
                    )}
                  </g>
                );
              })}
            </svg>

            {activeBucket && (
              <div className="chart-tooltip">
                <div>
                  <strong className="mono">{activeBucket.period}</strong>
                  <span className="muted-note"> · </span>
                  <strong className="mono">{activeBucket.count.toLocaleString()} {activeBucket.count === 1 ? "report" : "reports"}</strong>
                </div>
                <div className="pill-list">
                  {Object.entries(activeBucket.event_types).map(([evType, cnt]) => (
                    <span key={evType} className="badge">
                      {evType}: <span className="mono">{cnt}</span>
                    </span>
                  ))}
                  {recallMarkers.get(activeBucket.period)?.map((r) => (
                    <span key={r.recall_number} className="badge badge-class1 mono">
                      Recall {r.recall_number}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
