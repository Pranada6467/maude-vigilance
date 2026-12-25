import { Fragment, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  postUsageEvent,
  runCompareSearch,
  runScopedSearch,
  type ParsedDeviceScope,
} from "../api";
import { useLatestRequest } from "../latestRequest";
import type {
  RetrievalMode,
  SearchCompareResponse,
  SearchHit,
  SearchResponse,
} from "../types";

interface SearchPanelProps {
  scope: ParsedDeviceScope;
  asOfDate: string;
  inviteCode: string;
  externalQuery?: { query: string; seq: number };
  initialCompareMode?: boolean;
  compareModeTrigger?: number;
  suggestedQueries?: string[];
  onQueryChange: (query: string) => void;
  /** Reports each search as it starts, so the address can describe what is on screen. */
  onSearch?: (query: string, compare: boolean) => void;
}

const MODES: { id: RetrievalMode; label: string }[] = [
  { id: "hybrid", label: "Hybrid" },
  { id: "bm25", label: "BM25" },
  { id: "exact_code", label: "Exact Code" },
  { id: "dense", label: "Dense" },
];

const COMPARE_MODES: RetrievalMode[] = ["hybrid", "dense", "bm25", "exact_code"];

const COMPARE_LABELS: Record<string, string> = {
  hybrid: "Hybrid",
  dense: "Dense Semantic",
  bm25: "BM25 Lexical",
  exact_code: "Exact Code",
};

function SearchNotices({ notes }: { notes: string[] }) {
  if (notes.length === 0) return null;
  return (
    <div className="search-notice" role="status">
      {[...new Set(notes)].map((note) => (
        <p key={note}>{note}</p>
      ))}
    </div>
  );
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

// The server's rule: a code counts only when it stands on its own.
function hitMatchesQueryCodes(hit: SearchHit, queryCodes: string[]): boolean {
  const text = [
    hit.extracted_codes.join(" "),
    hit.model_number,
    hit.catalog_number,
    hit.earliest_description,
  ].join("\n");
  return queryCodes.some((code) =>
    new RegExp(`(?<![a-z0-9])${escapeRegExp(code)}(?![a-z0-9])`, "i").test(text)
  );
}

function HighlightedNarrative({
  text,
  codes,
  query,
  compact = false,
}: {
  text: string;
  codes: string[];
  query: string;
  compact?: boolean;
}) {
  const display = compact && text.length > 240 ? `${text.slice(0, 239).trimEnd()}…` : text;
  const queryTerms = query
    .split(/\s+/)
    .map((t) => t.trim())
    .filter((t) => t.length >= 3);
  const tokens = Array.from(new Set([...codes, ...queryTerms])).filter(Boolean);

  if (tokens.length === 0) {
    return <p className={`hit-narrative ${compact ? "hit-narrative-compact" : ""}`}>{display}</p>;
  }

  const pattern = new RegExp(
    `(${tokens
      .sort((a, b) => b.length - a.length)
      .slice(0, 16)
      .map(escapeRegExp)
      .join("|")})`,
    "gi"
  );

  const parts = display.split(pattern);
  const lowerTokens = new Set(tokens.map((t) => t.toLowerCase()));

  return (
    <p className={`hit-narrative ${compact ? "hit-narrative-compact" : ""}`}>
      {parts.map((part, idx) =>
        lowerTokens.has(part.toLowerCase()) ? (
          <mark key={idx}>{part}</mark>
        ) : (
          <Fragment key={idx}>{part}</Fragment>
        )
      )}
    </p>
  );
}

function RankShiftBadge({
  modeKey,
  rank,
  ranks,
}: {
  modeKey: string;
  rank: number;
  ranks: Record<string, number | null> | undefined;
}) {
  if (!ranks) return null;

  if (modeKey === "hybrid") {
    const dRank = ranks.dense;
    const bRank = ranks.bm25;
    return (
      <span className="rank-shift rank-shift-neutral mono" title="Rank across Dense and BM25">
        Dense {dRank ? `#${dRank}` : "—"} · BM25 {bRank ? `#${bRank}` : "—"}
      </span>
    );
  }

  const hybridRank = ranks.hybrid;
  if (hybridRank === null || hybridRank === undefined) {
    return (
      <span className="rank-shift rank-shift-new mono" title="Not in Hybrid top 50">
        Outside Hybrid top 50
      </span>
    );
  }
  const delta = hybridRank - rank;
  if (delta === 0) {
    return (
      <span className="rank-shift rank-shift-neutral mono" title="Same rank as hybrid search">
        = Hybrid #{hybridRank}
      </span>
    );
  }
  if (delta > 0) {
    return (
      <span
        className="rank-shift rank-shift-up mono"
        title={`Ranked ${delta} higher than Hybrid (#${hybridRank})`}
      >
        ▲ +{delta} vs Hybrid #{hybridRank}
      </span>
    );
  }
  return (
    <span
      className="rank-shift rank-shift-down mono"
      title={`Ranked ${Math.abs(delta)} lower than Hybrid (#${hybridRank})`}
    >
      ▼ {delta} vs Hybrid #{hybridRank}
    </span>
  );
}

export function SearchPanel({
  scope,
  asOfDate,
  inviteCode,
  externalQuery,
  initialCompareMode = false,
  compareModeTrigger = 0,
  suggestedQueries = [],
  onQueryChange,
  onSearch,
}: SearchPanelProps) {
  const [queryText, setQueryText] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [compareMode, setCompareMode] = useState(initialCompareMode);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [visible, setVisible] = useState(10);
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [compareResponse, setCompareResponse] = useState<SearchCompareResponse | null>(null);
  // Single and compare searches share one slot: only one result view is on screen at a time.
  const searchRequests = useLatestRequest();
  const [selectedHit, setSelectedHit] = useState<SearchHit | null>(null);
  const reportDialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (selectedHit) reportDialog.current?.showModal?.();
  }, [selectedHit]);
  const [votes, setVotes] = useState<Record<string, "up" | "down">>({});

  const scopeKey = `${scope.k_number ?? ""}|${scope.product_code ?? ""}|${scope.brand_or_oem ?? ""}`;
  const prevScopeKeyRef = useRef<string>(scopeKey);
  const prevAsOfRef = useRef<string>(asOfDate);
  const prevCompareTriggerRef = useRef<number>(0);
  const prevExternalQueryRef = useRef<number | undefined>(undefined);

  const quickQueries = useMemo(() => {
    const merged: string[] = [];
    const seen = new Set<string>();
    for (const q of suggestedQueries) {
      const clean = q.trim();
      const lower = clean.toLowerCase();
      if (clean && !seen.has(lower)) {
        seen.add(lower);
        merged.push(clean);
      }
    }
    return merged.slice(0, 6);
  }, [suggestedQueries]);

  const beginSearch = (targetQuery: string, compare: boolean) => {
    onSearch?.(targetQuery.trim(), compare);
    const ticket = searchRequests.begin();
    setResponse(null);
    setCompareResponse(null);
    setSelectedHit(null);
    setVotes({});
    if (!targetQuery.trim()) {
      setLoading(false);
      setError("Enter a search term or select a suggestion.");
      return;
    }
    setLoading(true);
    setError(null);
    return ticket;
  };

  const executeSingleSearch = async (
    targetQuery: string,
    targetMode: RetrievalMode,
    targetAsOf: string = asOfDate
  ) => {
    const ticket = beginSearch(targetQuery, false);
    if (!ticket) return;
    try {
      const res = await runScopedSearch(
        {
          k_number: scope.k_number ?? null,
          product_code: scope.product_code ?? null,
          brand_or_oem: scope.brand_or_oem ?? null,
          as_of_date: targetAsOf || null,
          query_text: targetQuery.trim(),
          mode: targetMode,
          // Stay within the existing retrieval depths (500 hybrid, 120 single).
          limit: targetMode === "hybrid" ? 166 : 40,
          invite_code: inviteCode,
        },
        ticket.signal
      );
      if (!ticket.isLatest()) return;
      setVisible(10);
      setResponse(res);
    } catch (err) {
      if (!ticket.isLatest()) return;
      setError(err instanceof Error ? err.message : "Search request failed.");
    } finally {
      if (ticket.isLatest()) setLoading(false);
    }
  };

  const executeCompareSearch = async (
    targetQuery: string,
    targetAsOf: string = asOfDate
  ) => {
    const ticket = beginSearch(targetQuery, true);
    if (!ticket) return;
    try {
      const res = await runCompareSearch(
        {
          k_number: scope.k_number ?? null,
          product_code: scope.product_code ?? null,
          brand_or_oem: scope.brand_or_oem ?? null,
          as_of_date: targetAsOf || null,
          query_text: targetQuery.trim(),
          modes: COMPARE_MODES,
          limit: 5,
          invite_code: inviteCode,
        },
        ticket.signal
      );
      if (!ticket.isLatest()) return;
      setCompareResponse(res);
    } catch (err) {
      if (!ticket.isLatest()) return;
      setError(err instanceof Error ? err.message : "Compare search request failed.");
    } finally {
      if (ticket.isLatest()) setLoading(false);
    }
  };

  const runActiveQuery = (targetQuery: string, isCompare: boolean, targetMode: RetrievalMode) => {
    if (isCompare) {
      void executeCompareSearch(targetQuery);
    } else {
      void executeSingleSearch(targetQuery, targetMode);
    }
  };

  // React to App-driven changes in one place, so a commit that changes several of them at once
  // (a demo scenario sets scope, cutoff, query and compare together) launches a single search.
  // A layout effect, so hits from the previous scope or cutoff are gone before the browser paints
  // the new watermark.
  useLayoutEffect(() => {
    const scopeChanged = prevScopeKeyRef.current !== scopeKey;
    const asOfChanged = prevAsOfRef.current !== asOfDate;
    const compareRequested =
      compareModeTrigger > 0 && prevCompareTriggerRef.current !== compareModeTrigger;
    const queryInjected = externalQuery && externalQuery.seq !== prevExternalQueryRef.current;
    if (scopeChanged && !queryInjected) {
      setQueryText("");
      onQueryChange("");
    }
    prevScopeKeyRef.current = scopeKey;
    prevAsOfRef.current = asOfDate;
    prevCompareTriggerRef.current = compareModeTrigger;
    prevExternalQueryRef.current = externalQuery?.seq;

    if (scopeChanged || asOfChanged) {
      searchRequests.cancel();
      setSelectedHit(null);
      setVotes({});
      setLoading(false);
      setResponse(null);
      setCompareResponse(null);
      setError(null);
    }

    if (compareRequested || queryInjected) {
      const q = (queryInjected ? externalQuery.query : scopeChanged ? "" : queryText).trim();
      const nextCompare = compareMode || compareRequested;
      setCompareMode(nextCompare);
      if (q) {
        setQueryText(q);
        onQueryChange(q);
      }
      runActiveQuery(q, nextCompare, mode);
      return;
    }

    // Same device at a new cutoff: re-run the active search strictly under that cutoff.
    const hadSearch = loading || (compareMode ? compareResponse : response);
    if (asOfChanged && !scopeChanged && (hadSearch || queryText.trim())) {
      runActiveQuery(queryText, compareMode, mode);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scopeKey, asOfDate, compareModeTrigger, externalQuery]);

  // StrictMode replays effects after a simulated unmount, which cancels the first search. Forget
  // the injected query so the replay launches it again.
  useEffect(
    () => () => {
      prevExternalQueryRef.current = undefined;
      prevCompareTriggerRef.current = 0;
    },
    []
  );

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onQueryChange(queryText);
    runActiveQuery(queryText, compareMode, mode);
  };

  const handleModeSwitch = (nextMode: RetrievalMode) => {
    setCompareMode(false);
    setMode(nextMode);
    if (loading || queryText.trim() || response || compareResponse) {
      void executeSingleSearch(queryText, nextMode);
    }
  };

  const handleToggleCompare = () => {
    const next = !compareMode;
    setCompareMode(next);
    if (!queryText.trim()) {
      searchRequests.cancel();
      setLoading(false);
      setResponse(null);
      setCompareResponse(null);
      setError(null);
      onSearch?.("", next);
      return;
    }
    if (next) {
      void executeCompareSearch(queryText);
    } else if (loading || queryText.trim() || compareResponse) {
      void executeSingleSearch(queryText, mode);
    }
  };

  const handleQuickQuery = (q: string) => {
    setQueryText(q);
    onQueryChange(q);
    runActiveQuery(q, compareMode, mode);
  };

  const executedQuery = (compareMode ? compareResponse : response)?.filters.query_text ?? "";

  const handleVote = (hit: SearchHit, vote: "up" | "down", activeMode: string) => {
    setVotes((prev) => ({ ...prev, [activeMode + hit.mdr_report_key]: vote }));
    void postUsageEvent({
      invite_code: inviteCode,
      event_type: "feedback",
      query_text: executedQuery,
      filters: {
        ...scope,
        as_of_date: asOfDate || null,
        mode: activeMode,
      },
      feedback_mdr_key: hit.mdr_report_key,
      feedback_vote: vote,
    });
  };

  const handleReportClick = (hit: SearchHit, activeMode: string) => {
    setSelectedHit(hit);
    void postUsageEvent({
      invite_code: inviteCode,
      event_type: "click",
      query_text: executedQuery,
      filters: {
        ...scope,
        as_of_date: asOfDate || null,
        mode: activeMode,
      },
      clicked_id: hit.mdr_report_key,
    });
  };

  const groups = response?.narrative_groups ?? response?.hits.map((_, i) => [i]) ?? [];
  return (
    <section className="panel" aria-label="Scoped As-Of Hybrid Search">
      {selectedHit && (
        <dialog ref={reportDialog} className="report-dialog" aria-labelledby="report-heading"
          onClose={() => setSelectedHit(null)}
          onClick={event => {
            if (event.target === event.currentTarget) event.currentTarget.close();
          }}>
          <div className="panel-body">
            <div className="panel-header">
              <h2 id="report-heading" className="panel-title">
                Report {selectedHit.report_number || selectedHit.mdr_report_key}
              </h2>
              <button className="btn btn-secondary" onClick={() => reportDialog.current?.close()}>Close</button>
            </div>
            <p>{[selectedHit.brand_name, selectedHit.model_number, selectedHit.event_type,
              selectedHit.date_received].filter(Boolean).join(" · ")}</p>
            <h3>Earliest event description</h3>
            <p className="full-description">{selectedHit.earliest_description || "No description available."}</p>
            {selectedHit.product_problems.length > 0 && <p>{selectedHit.product_problems.join(" · ")}</p>}
          </div>
        </dialog>
      )}
      <div className="panel-header">
        <div>
          <h2 className="panel-title">
            Search reports
          </h2>
          <div className="panel-subtitle">
            {compareMode
              ? "Enter a search term to compare the first five different narratives from each method."
              : "Search the first event descriptions available at the selected date."}
          </div>
        </div>

        <div className="search-mode-controls">
          <button
            type="button"
            className={`btn btn-sm ${compareMode ? "btn-primary" : "btn-secondary"}`}
            onClick={handleToggleCompare}
            aria-pressed={compareMode}
          >
            {compareMode ? "Compare Modes: ON" : "Compare Modes"}
          </button>

          {!compareMode && (
            <div className="segmented" role="group" aria-label="Retriever Mode">
              {MODES.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  className={`seg-btn ${mode === m.id ? "seg-btn-active" : ""}`}
                  onClick={() => handleModeSwitch(m.id)}
                >
                  {m.label}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="panel-body">
        <form className="search-controls-row" onSubmit={handleSubmit}>
          <input
            type="text"
            className="text-input search-input-grow"
            aria-label="Search event descriptions"
            placeholder='Enter a device code or failure symptom...'
            value={queryText}
            onChange={(e) => {
              setError(null);
              setQueryText(e.target.value);
              onQueryChange(e.target.value);
            }}
          />
          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading
              ? compareMode
                ? "Comparing…"
                : "Searching…"
              : compareMode
                ? "Compare Top-5"
                : "Run Search"}
          </button>
        </form>

        <div className="quick-query-row" aria-label="Sample queries">
          <span className="quick-picks-label">Suggestions</span>
          {quickQueries.map((q) => (
            <button
              key={q}
              type="button"
              className={`chip-btn ${queryText.trim().toLowerCase() === q.toLowerCase() ? "chip-btn-active" : ""}`}
              onClick={() => handleQuickQuery(q)}
            >
              <span className="mono">{q}</span>
            </button>
          ))}
        </div>

        {error && <div className="error-banner">{error}</div>}
        {executedQuery && executedQuery !== queryText.trim() && (
          <p role="status">Showing results for “{executedQuery}”. Run the search to update them.</p>
        )}

        {/* Side-by-Side Retriever Comparison Mode */}
        {compareMode && compareResponse && (
          <>
            <div className="compare-summary-bar">
              <div className="pill-list">
                <span className="badge">
                  Overlap:{" "}
                  <strong className="mono">
                    {compareResponse.overlap_summary.in_all_modes}
                  </strong>{" "}
                  in all {compareResponse.modes.length} modes (
                  <span className="mono">{compareResponse.overlap_summary.unique_narratives}</span>{" "}
                  different narratives)
                </span>
                {compareResponse.extracted_query_codes.length > 0 ? (
                  <span className="badge badge-code">
                    Exact Codes: {compareResponse.extracted_query_codes.join(", ")}
                  </span>
                ) : (
                  <span className="badge">Symptom / Narrative Query</span>
                )}
              </div>
              <div className="mono muted-note">
                {compareResponse.total_latency_ms.toFixed(1)} ms total
                {compareResponse.as_of_watermark_key !== null
                  ? ` · watermark <= #${compareResponse.as_of_watermark_key.toLocaleString()}`
                  : ""}
              </div>
            </div>

            <SearchNotices
              notes={[
                ...Object.values(compareResponse.results).flatMap((result) => result.notices),
                ...compareResponse.filters.scope_notes,
              ]}
            />

            <div
              className={`compare-grid ${
                compareResponse.modes.length >= 4 ? "compare-grid-four" : ""
              }`}
            >
              {compareResponse.modes.map((modeKey) => {
                const modeRes = compareResponse.results[modeKey];
                const hits = modeRes?.hits ?? [];
                const modeGroups = modeRes?.narrative_groups ?? hits.map((_, i) => [i]);
                const exactCount =
                  compareResponse.overlap_summary.exact_code_match_counts[modeKey] ?? 0;

                return (
                  <div key={modeKey} className="compare-col">
                    <div className="compare-col-head">
                      <div>
                        <strong className="compare-col-title">
                          {COMPARE_LABELS[modeKey] ?? modeKey}
                        </strong>
                        <div className="muted-note mono" style={{ fontSize: 11 }}>
                          {modeGroups.length} narratives from{" "}
                          {modeRes?.total_candidates.toLocaleString() ?? 0} candidates · {(modeRes?.latency_ms ?? 0).toFixed(1)} ms
                        </div>
                      </div>
                      {compareResponse.extracted_query_codes.length > 0 && (
                        <span
                          className={`badge mono ${
                            exactCount > 0 ? "badge-verified" : ""
                          }`}
                          title="Narratives shown whose report contains an exact query code"
                        >
                          {exactCount}/{modeGroups.length} exact
                        </span>
                      )}
                    </div>

                    {hits.length === 0 ? (
                      <div className="muted-note" style={{ padding: "10px 2px" }}>
                        No clean as-of hits under <span className="mono">{modeKey}</span>.
                      </div>
                    ) : (
                      <div className="compare-hits-stack">
                        {modeGroups.map(([idx, ...others]) => {
                          const hit = hits[idx];
                          const rank =
                            compareResponse.rank_shifts[hit.mdr_report_key]?.[modeKey] ?? idx + 1;
                          const isExact = hitMatchesQueryCodes(
                            hit,
                            compareResponse.extracted_query_codes
                          );
                          const currentVote = votes[modeKey + hit.mdr_report_key];

                          return (
                            <article
                              key={`${modeKey}-${hit.mdr_report_key}`}
                              className={`compare-hit-card ${
                                isExact ? "compare-hit-card-exact" : ""
                              }`}
                              onClick={() => handleReportClick(hit, modeKey)}
                            >
                              <div className="compare-hit-top">
                                <div className="pill-list">
                                  <span className="hit-rank">#{rank}</span>
                                  <button type="button" className="mono report-link" title="Open full report">
                                    {hit.report_number || hit.mdr_report_key}
                                  </button>
                                </div>
                                <span className="badge badge-score">
                                  {hit.score.toFixed(4)}
                                </span>
                              </div>

                              <div className="pill-list" style={{ marginBottom: 6 }}>
                                <span className="badge mono">{hit.date_received}</span>
                                {hit.event_type && (
                                  <span className="badge">{hit.event_type}</span>
                                )}
                                {isExact && (
                                  <span className="badge badge-verified">✓ Exact Code</span>
                                )}
                                <RankShiftBadge
                                  modeKey={modeKey}
                                  rank={rank}
                                  ranks={compareResponse.rank_shifts[hit.mdr_report_key]}
                                />
                              </div>

                              <HighlightedNarrative
                                text={
                                  hit.earliest_description ||
                                  "(No earliest description available)"
                                }
                                codes={[
                                  ...compareResponse.extracted_query_codes,
                                  ...hit.extracted_codes,
                                ]}
                                query={executedQuery}
                                compact
                              />
                              {others.length > 0 && (
                                <details onClick={event => event.stopPropagation()}>
                                  <summary>{others.length + 1} reports with the same words</summary>
                                  {others.map(i => (
                                    <div key={hits[i].mdr_report_key}>
                                      #{compareResponse.rank_shifts[hits[i].mdr_report_key]?.[modeKey] ?? i + 1}{" "}
                                      <button type="button" className="report-link"
                                        onClick={() => handleReportClick(hits[i], modeKey)}>
                                        {hits[i].report_number || hits[i].mdr_report_key}
                                      </button> · {hits[i].date_received}
                                    </div>
                                  ))}
                                </details>
                              )}

                              <div className="compare-hit-footer">
                                <div className="pill-list">
                                  {hit.extracted_codes.slice(0, 4).map((code) => (
                                    <span key={code} className="badge badge-code">
                                      {code}
                                    </span>
                                  ))}
                                </div>
                                <div
                                  hidden={!inviteCode.trim()}
                                  className="vote-group"
                                  onClick={(e) => e.stopPropagation()}
                                  aria-label="Relevance feedback"
                                >
                                  <button
                                    type="button"
                                    className={`vote-btn vote-btn-compact ${
                                      currentVote === "up" ? "vote-btn-up" : ""
                                    }`}
                                    onClick={() => handleVote(hit, "up", modeKey)}
                                    aria-pressed={currentVote === "up"}
                                    title="Mark relevant"
                                  >
                                    👍
                                  </button>
                                  <button
                                    type="button"
                                    className={`vote-btn vote-btn-compact ${
                                      currentVote === "down" ? "vote-btn-down" : ""
                                    }`}
                                    onClick={() => handleVote(hit, "down", modeKey)}
                                    aria-pressed={currentVote === "down"}
                                    title="Mark noise"
                                  >
                                    👎
                                  </button>
                                </div>
                              </div>
                            </article>
                          );
                        })}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </>
        )}

        {/* Single-Mode Search Results */}
        {!compareMode && response && (
          <>
            <SearchNotices notes={[...response.notices, ...response.filters.scope_notes]} />
            <div className="search-meta-bar">
              <div>
                Showing {Math.min(visible, groups.length)} of {groups.length} narratives in the top{" "}
                <strong className="mono">{response.hits.length}</strong> reports from{" "}
                <strong className="mono">{response.total_candidates.toLocaleString()}</strong>{" "}
                candidates · Mode: <strong className="mono">{response.retrieval_mode}</strong>
              </div>
              <div className="mono">
                {response.latency_ms.toFixed(1)} ms
                {response.as_of_watermark_key !== null
                  ? ` · watermark <= #${response.as_of_watermark_key.toLocaleString()}`
                  : ""}
              </div>
            </div>

            {response.hits.length === 0 ? (
              <div className="muted-note">
                No clean as-of reports matched this query under{" "}
                <span className="mono">{response.retrieval_mode}</span>.
              </div>
            ) : (
              <div className="hits-list">
                <small>Reports with the same words in order share a card. Numbers and punctuation may differ.</small>
                {groups.slice(0, visible).map(([idx, ...others]) => {
                  const hit = response.hits[idx];
                  const currentVote = votes[mode + hit.mdr_report_key];
                  return (
                    <article
                      key={hit.mdr_report_key}
                      className="hit-card"
                      onClick={() => handleReportClick(hit, mode)}
                    >
                      <div className="hit-header">
                        <div className="hit-id-row">
                          <span className="hit-rank">#{idx + 1}</span>
                          <button type="button" className="mono report-link" title="Open full report">
                            {hit.report_number || hit.mdr_report_key}
                          </button>
                          <span className="badge mono">{hit.date_received}</span>
                          {hit.event_type && <span className="badge">{hit.event_type}</span>}
                          {hit.pma_pmn_number && (
                            <span className="badge badge-code">{hit.pma_pmn_number}</span>
                          )}
                          {hit.model_number && (
                            <span className="badge mono">Model {hit.model_number}</span>
                          )}
                        </div>

                        <div className="pill-list">
                          <span className="badge badge-score">
                            score {hit.score.toFixed(4)}
                          </span>
                          {Object.entries(hit.channel_scores).map(([ch, val]) => (
                            <span key={ch} className="badge badge-score">
                              {ch}: {val.toFixed(3)}
                            </span>
                          ))}
                        </div>
                      </div>

                      <HighlightedNarrative
                        text={hit.earliest_description || "(No earliest description available)"}
                        codes={hit.extracted_codes}
                        query={executedQuery}
                      />

                      <div>{hit.canonical_oem || "Manufacturer unknown"}</div>
                      {others.length > 0 && (
                        <details onClick={event => event.stopPropagation()}>
                          <summary>{others.length + 1} reports · show other reports</summary>
                          {others.map(rank => {
                            const other = response.hits[rank];
                            return <div key={other.mdr_report_key}>
                              #{rank + 1} <button type="button" className="report-link"
                                onClick={() => handleReportClick(other, mode)}>
                                {other.report_number || other.mdr_report_key}
                              </button> · {other.date_received} · {other.canonical_oem || "Manufacturer unknown"}
                            </div>;
                          })}
                        </details>
                      )}
                      {hit.manufacturer_note && (
                        <p className="muted-note">{hit.manufacturer_note}</p>
                      )}

                      <div className="hit-footer">
                        <div className="pill-list">
                          {hit.extracted_codes.slice(0, 6).map((code) => (
                            <span key={code} className="badge badge-code">
                              {code}
                            </span>
                          ))}
                          {hit.product_problems.slice(0, 4).map((prob) => (
                            <span key={prob} className="badge">
                              {prob}
                            </span>
                          ))}
                        </div>

                        <div
                          hidden={!inviteCode.trim()}
                          className="vote-group"
                          onClick={(e) => e.stopPropagation()}
                          aria-label="Relevance feedback"
                        >
                          <button
                            type="button"
                            className={`vote-btn ${currentVote === "up" ? "vote-btn-up" : ""}`}
                            onClick={() => handleVote(hit, "up", mode)}
                            aria-pressed={currentVote === "up"}
                          >
                            👍 Relevant
                          </button>
                          <button
                            type="button"
                            className={`vote-btn ${currentVote === "down" ? "vote-btn-down" : ""}`}
                            onClick={() => handleVote(hit, "down", mode)}
                            aria-pressed={currentVote === "down"}
                          >
                            👎 Noise
                          </button>
                        </div>
                      </div>
                    </article>
                  );
                })}
                {groups.length > visible && <button type="button" onClick={() => setVisible(visible + 10)}>
                  Show more narratives
                </button>}
              </div>
            )}
          </>
        )}
      </div>
    </section>
  );
}
