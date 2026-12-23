import demos from "./demos.json";
import { useEffect, useMemo, useState } from "react";
import {
  buildDossierUrl,
  fetchHealth,
  fetchTopEntities,
  parseDeviceInput,
  resolveDeviceEntity,
  type ParsedDeviceScope,
} from "./api";
import { ClustersPanel } from "./components/ClustersPanel";
import { EvalDrawer } from "./components/EvalDrawer";
import { RecallsPanel } from "./components/RecallsPanel";
import { SearchPanel } from "./components/SearchPanel";
import { TimelineChart } from "./components/TimelineChart";
import { useLatestRequest } from "./latestRequest";
import type {
  EntityResolveResponse,
  HealthResponse,
  LinkedRecallSummary,
  TemporalJumpContext,
  TopEntityItem,
} from "./types";

const INVITE_STORAGE_KEY = "revamp_invite_code";

interface DemoScenario {
  id: string;
  productCode: "FRN" | "CBK" | "OWB";
  label: string;
  scope: ParsedDeviceScope;
  displayLabel: string;
  asOfDate?: string;
  jumpContext?: TemporalJumpContext;
  query?: string;
  openCompare?: boolean;
}

const DEMO_SCENARIOS = demos as DemoScenario[];

interface EntityRequest {
  scope: ParsedDeviceScope;
  asOfDate: string;
  jumpContext: TemporalJumpContext | null;
  /** Search to run once this entity is on screen. */
  followUp?: { query?: string; openCompare?: boolean };
}

/** Evidence on screen together with the exact scope and cutoff it was fetched for. */
interface LoadedEntity {
  scope: ParsedDeviceScope;
  asOfDate: string;
  jumpContext: TemporalJumpContext | null;
  data: EntityResolveResponse;
}

function describeScope(scope: ParsedDeviceScope): string {
  return scope.k_number ?? scope.brand_or_oem ?? scope.product_code ?? "";
}

function todayIso(): string {
  return new Date().toISOString().slice(0, 10);
}

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [topEntities, setTopEntities] = useState<TopEntityItem[]>([]);
  const [deviceInput, setDeviceInput] = useState("");
  // The date picked for the next request. Anything describing evidence on screen uses `loadedAsOf`.
  const [asOfDate, setAsOfDate] = useState<string>(todayIso);
  const [inviteCode, setInviteCode] = useState<string>(
    () => window.localStorage.getItem(INVITE_STORAGE_KEY) ?? ""
  );

  const entityRequests = useLatestRequest();
  const [loaded, setLoaded] = useState<LoadedEntity | null>(null);
  const [pending, setPending] = useState<EntityRequest | null>(null);
  const [resolveError, setResolveError] = useState<string | null>(null);
  const [activeScenarioId, setActiveScenarioId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [injectedCodeQuery, setInjectedCodeQuery] = useState<{ query: string; seq: number }>();
  const injectQuery = (query: string) =>
    setInjectedCodeQuery((prev) => ({ query, seq: (prev?.seq ?? 0) + 1 }));
  const [compareModeTrigger, setCompareModeTrigger] = useState(0);
  const [initialCompareMode] = useState<boolean>(() => {
    const params = new URLSearchParams(window.location.search);
    return params.get("compare") === "1" || params.get("compare") === "true";
  });
  const [evalOpen, setEvalOpen] = useState(false);

  const resolved = loaded?.data ?? null;
  const activeScope = loaded?.scope ?? null;
  const loadedAsOf = loaded?.asOfDate ?? "";
  const temporalJump = loaded?.jumpContext ?? null;
  const resolving = pending !== null;

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => {
        // Handled cleanly in header status
      });
    fetchTopEntities(18)
      .then((res) => setTopEntities(res.items))
      .catch(() => {
        // Top entities remain empty if DB not seeded yet
      });

    const params = new URLSearchParams(window.location.search);
    const paramInvite = params.get("invite")?.trim() || params.get("invite_code")?.trim() || "";
    if (paramInvite) {
      setInviteCode(paramInvite);
    }
    const paramDevice = params.get("device")?.trim() || params.get("k")?.trim() || "";
    const paramAsOf = params.get("as_of")?.trim() || "";
    const paramQuery = params.get("q")?.trim() || "";
    const effectiveCutoff = paramAsOf || todayIso();
    if (paramAsOf) {
      setAsOfDate(paramAsOf);
    }
    if (paramDevice) {
      const scope = parseDeviceInput(paramDevice);
      if (scope.k_number || scope.product_code || scope.brand_or_oem) {
        void loadEntity(
          {
            scope,
            asOfDate: effectiveCutoff,
            jumpContext: null,
            followUp: paramQuery ? { query: paramQuery } : undefined,
          },
          paramDevice,
          { preserveSearch: Boolean(paramQuery) }
        );
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (inviteCode.trim()) {
      window.localStorage.setItem(INVITE_STORAGE_KEY, inviteCode.trim());
    } else {
      window.localStorage.removeItem(INVITE_STORAGE_KEY);
    }
  }, [inviteCode]);

  const loadEntity = async (
    request: EntityRequest,
    displayLabel: string,
    options?: { preserveSearch?: boolean }
  ) => {
    const { scope, asOfDate: cutoff, jumpContext, followUp } = request;
    const ticket = entityRequests.begin();
    setDeviceInput(displayLabel);
    setPending(request);
    setResolveError(null);
    if (!options?.preserveSearch) {
      setSearchQuery("");
      setInjectedCodeQuery(undefined);
    }

    try {
      const data = await resolveDeviceEntity(scope, cutoff || undefined, ticket.signal);
      if (!ticket.isLatest()) return;
      setLoaded({ scope, asOfDate: cutoff, jumpContext, data });
      setPending(null);
      if (followUp?.query) {
        injectQuery(followUp.query);
        setSearchQuery(followUp.query);
      }
      if (followUp?.openCompare) {
        setCompareModeTrigger((n) => n + 1);
      }
    } catch (err) {
      // Also covers AbortError: a request is only ever aborted after it stops being the latest.
      if (!ticket.isLatest()) return;
      setLoaded(null);
      setPending(null);
      setResolveError(err instanceof Error ? err.message : "Unable to resolve device entity.");
    }
  };

  /** Re-request the current device, including one whose first load has not finished yet. */
  const reloadAt = (cutoff: string) => {
    const current = pending ?? loaded;
    if (!current) return;
    void loadEntity(
      {
        scope: current.scope,
        asOfDate: cutoff,
        jumpContext: null,
        followUp: pending?.followUp,
      },
      deviceInput,
      { preserveSearch: true }
    );
  };

  const handleResolveSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const scope = parseDeviceInput(deviceInput);
    if (!scope.k_number && !scope.product_code && !scope.brand_or_oem) {
      setResolveError("Enter a 510(k) K-number, product code (FRN, CBK, OWB), or brand/OEM.");
      return;
    }
    setActiveScenarioId(null);
    void loadEntity({ scope, asOfDate, jumpContext: null }, deviceInput.trim());
  };

  const handleQuickPick = (item: TopEntityItem) => {
    const scope: ParsedDeviceScope = item.k_number
      ? { k_number: item.k_number }
      : {
          product_code: item.product_code as ParsedDeviceScope["product_code"],
          brand_or_oem: item.canonical_oem,
        };
    const label = item.k_number || item.canonical_oem || item.product_code;
    setActiveScenarioId(null);
    void loadEntity({ scope, asOfDate, jumpContext: null }, label);
  };

  const handleCutoffChange = (nextDate: string) => {
    setActiveScenarioId(null);
    setAsOfDate(nextDate);
    reloadAt(nextDate);
  };

  const handleJumpPreRecall = (recall: LinkedRecallSummary, cutoffDate: string) => {
    if (!activeScope) return;
    const jumpCtx: TemporalJumpContext = {
      recallNumber: recall.recall_number,
      classification: recall.classification || "Recall",
      initiationDate: recall.initiation_date ?? "",
      cutoffDate,
    };
    setActiveScenarioId(null);
    setAsOfDate(cutoffDate);
    void loadEntity(
      { scope: activeScope, asOfDate: cutoffDate, jumpContext: jumpCtx },
      describeScope(activeScope),
      { preserveSearch: true }
    );
  };

  const handleResetToLatest = () => {
    const latest = todayIso();
    setAsOfDate(latest);
    setActiveScenarioId(null);
    reloadAt(latest);
  };

  const handleRunDemoScenario = (scenario: DemoScenario) => {
    const cutoff = scenario.asOfDate ?? todayIso();
    setActiveScenarioId(scenario.id);
    setAsOfDate(cutoff);
    void loadEntity(
      {
        scope: scenario.scope,
        asOfDate: cutoff,
        jumpContext: scenario.jumpContext ?? null,
        followUp: { query: scenario.query, openCompare: scenario.openCompare },
      },
      scenario.displayLabel,
      { preserveSearch: Boolean(scenario.query) }
    );
  };

  const suggestedQueries = useMemo(() => {
    if (!resolved) return [];
    const demo = demos.find(
      (d) => d.scope.k_number === loaded?.scope.k_number && d.asOfDate === loadedAsOf
    );
    if (demo) return [demo.query, demo.model, demo.symptom];
    const codes: string[] = [];
    for (const cl of resolved.clusters) {
      for (const code of cl.top_codes.slice(0, 2)) {
        if (!codes.includes(code)) codes.push(code);
      }
    }
    if (resolved.entity.k_numbers[0] && !codes.includes(resolved.entity.k_numbers[0])) {
      codes.push(resolved.entity.k_numbers[0]);
    }
    return codes;
  }, [resolved, loaded, loadedAsOf]);

  const isHistoricalCutoff = Boolean(loadedAsOf && loadedAsOf < todayIso());
  const evalSummary = health?.latest_eval_summary ?? null;
  const gateDotClass = !evalSummary
    ? "gate-dot-idle"
    : evalSummary.passed_all_gates
      ? "gate-dot-pass"
      : "gate-dot-fail";

  return (
    <div>
      {/* Top Compliance Banner */}
      <div className="compliance-bar">
        <div className="compliance-bar-inner">
          <div className="compliance-notice">
            <span className="compliance-dot" aria-hidden="true" />
            <span>
              Public FDA data only (FRN · CBK · OWB) — do not paste confidential complaint data.
            </span>
          </div>
          <div className="status-controls">
            {health && (
              <>
                <span className="sys-pill">DB: {health.backend}</span>
                <span className="sys-pill">
                  PDF: {health.chrome_available ? "Chrome Ready" : "Unavailable"}
                </span>
              </>
            )}
            <button
              type="button"
              className="eval-trigger-btn"
              onClick={() => setEvalOpen(true)}
            >
              <span className={`gate-dot ${gateDotClass}`} />
              Eval Gates &amp; Telemetry
            </button>
          </div>
        </div>
      </div>

      {/* Workstation Masthead & Controls Bar */}
      <header className="workstation-header">
        <div className="workstation-header-inner">
          <div className="brand-row">
            <div className="brand-title-group">
              <span className="brand-wordmark">REVAMP</span>
              <span className="brand-tag">MAUDE Vigilance Workstation</span>
            </div>
            {loadedAsOf && (
              <div className="watermark-indicator">
                AS-OF CUTOFF: {loadedAsOf}
                {resolved?.as_of_watermark_key !== null &&
                resolved?.as_of_watermark_key !== undefined
                  ? ` · mdr_text_key <= #${resolved.as_of_watermark_key.toLocaleString()}`
                  : ""}
              </div>
            )}
          </div>

          <form className="controls-form" onSubmit={handleResolveSubmit}>
            <div className="field-group">
              <label className="field-label" htmlFor="device-input">
                <span>Device Target (K-Number, Product Code, or Brand / OEM)</span>
              </label>
              <input
                id="device-input"
                type="text"
                className="text-input"
                placeholder="e.g. K133532, K162877, FRN, Baxter, CareFusion, Philips..."
                value={deviceInput}
                onChange={(e) => setDeviceInput(e.target.value)}
              />
            </div>

            <div className="field-group">
              <label className="field-label" htmlFor="asof-input">
                <span>As-Of Date</span>
                {asOfDate && (
                  <button
                    type="button"
                    style={{
                      border: "none",
                      background: "transparent",
                      color: "var(--accent)",
                      cursor: "pointer",
                      fontSize: 11,
                      padding: 0,
                    }}
                    onClick={() => handleCutoffChange("")}
                  >
                    Clear
                  </button>
                )}
              </label>
              <input
                id="asof-input"
                type="date"
                className="text-input mono"
                value={asOfDate}
                onChange={(e) => handleCutoffChange(e.target.value)}
              />
            </div>

            <div className="field-group">
              <label className="field-label" htmlFor="invite-input">
                <span>Invite Code (Optional)</span>
              </label>
              <input
                id="invite-input"
                type="text"
                className="text-input mono"
                placeholder="pilot-team-01"
                value={inviteCode}
                onChange={(e) => setInviteCode(e.target.value)}
              />
            </div>

            <button type="submit" className="btn btn-primary" disabled={resolving}>
              {resolving ? "Resolving…" : "Inspect Device"}
            </button>
          </form>

          <div className="demo-scenarios-bar" aria-label="Demo Scenarios">
            <span className="quick-picks-label">Demo Scenarios:</span>
            {DEMO_SCENARIOS.map((sc) => (
              <button
                key={sc.id}
                type="button"
                className={`demo-scenario-btn ${
                  activeScenarioId === sc.id ? "demo-scenario-btn-active" : ""
                }`}
                onClick={() => handleRunDemoScenario(sc)}
                disabled={resolving}
              >
                <span className="badge badge-code">{sc.productCode}</span>
                <span>{sc.label.replace(/^(?:FRN|CBK|OWB)\s*·\s*/, "")}</span>
              </button>
            ))}
          </div>

          {topEntities.length > 0 && (
            <div className="quick-picks" aria-label="Top resolved devices">
              <span className="quick-picks-label">Quick Pick:</span>
              {topEntities.slice(0, 10).map((item) => {
                const isSelected =
                  (item.k_number && activeScope?.k_number === item.k_number) ||
                  (!item.k_number && activeScope?.brand_or_oem === item.canonical_oem);
                return (
                  <button
                    key={item.entity_id}
                    type="button"
                    className={`chip-btn ${isSelected ? "chip-btn-active" : ""}`}
                    onClick={() => handleQuickPick(item)}
                  >
                    <span className="mono">{item.k_number || item.canonical_oem}</span>
                    <span className="badge mono" style={{ padding: "0 5px", fontSize: 10 }}>
                      {item.product_code}
                    </span>
                    <span className="chip-count">{item.mdr_count.toLocaleString()}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </header>

      {/* Main Workspace */}
      <main className="workspace-main">
        {resolveError && <div className="error-banner">{resolveError}</div>}

        {pending && loaded && (
          <div className="refresh-notice" role="status" aria-live="polite">
            <strong>
              Refreshing to{" "}
              {describeScope(pending.scope) !== describeScope(loaded.scope) && (
                <>{describeScope(pending.scope)} as of </>
              )}
              <span className="mono">{pending.asOfDate || "latest (no cutoff)"}</span>…
            </strong>{" "}
            Evidence below is still {describeScope(loaded.scope)} as of{" "}
            <span className="mono">{loadedAsOf || "latest (no cutoff)"}</span>.
          </div>
        )}

        {/* As-Of Watermark Active Banner */}
        {resolved && loadedAsOf && (
          <div
            className={`watermark-banner ${
              temporalJump || isHistoricalCutoff
                ? "watermark-banner-historical"
                : "watermark-banner-latest"
            }`}
            role="status"
            aria-live="polite"
          >
            <div className="watermark-banner-left">
              <span
                className={`badge mono ${
                  temporalJump || isHistoricalCutoff ? "badge-class2" : "badge-verified"
                }`}
              >
                {temporalJump || isHistoricalCutoff
                  ? `AS-OF WATERMARK ACTIVE · Historical Pre-Recall Cutoff (${loadedAsOf})`
                  : `AS-OF WATERMARK ACTIVE · Latest Snapshot (${loadedAsOf})`}
              </span>
              <div className="watermark-banner-text">
                {temporalJump ? (
                  <>
                    <strong>
                      6m Pre-Recall View for{" "}
                      <span className="mono">{temporalJump.recallNumber}</span> (
                      {temporalJump.classification}, initiated{" "}
                      <span className="mono">{temporalJump.initiationDate}</span>):
                    </strong>{" "}
                    strictly bounded to <span className="mono">date_received &lt; {loadedAsOf}</span>
                  </>
                ) : isHistoricalCutoff ? (
                  <>
                    <strong>Historical Pre-Recall Cutoff:</strong> strictly bounded to{" "}
                    <span className="mono">date_received &lt; {loadedAsOf}</span>
                  </>
                ) : (
                  <>
                    <strong>Latest Snapshot:</strong> bounded to{" "}
                    <span className="mono">date_received &lt; {loadedAsOf}</span>
                  </>
                )}
                {resolved.as_of_watermark_key !== null && (
                  <>
                    {" "}
                    and{" "}
                    <span className="mono">
                      mdr_text_key &lt;= #{resolved.as_of_watermark_key.toLocaleString()}
                    </span>
                  </>
                )}
                . Box H9, remedial action, and post-cutoff narratives are structurally excluded.
              </div>
            </div>
            {(temporalJump || isHistoricalCutoff) && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleResetToLatest}
              >
                Reset to Latest
              </button>
            )}
          </div>
        )}

        {!resolved && !resolving && (
          <section className="empty-hero">
            <h2>Select a Medical Device Entity to Inspect Pre-Recall Hardware Signals</h2>
            <p>
              Revamp resolves FDA 510(k) clearances, OEM aliases, joined Class I/II recalls, and
              temporally watermarked MAUDE narratives across three hospital hardware product codes
              with Box H9 quarantine enforced structurally.
            </p>

            <div className="category-cards">
              {(
                [
                  ["FRN", "Infusion Pumps", "High-volume hospital infusion pumps & tubing alarms"],
                  ["CBK", "Facility Ventilators", "ICU & respiratory life-support ventilators"],
                  [
                    "OWB",
                    "Interventional Fluoroscopic X-Ray",
                    "Catheterization & angiography imaging systems",
                  ],
                ] as const
              ).map(([code, title, desc]) => (
                <button
                  key={code}
                  type="button"
                  className="category-card"
                  onClick={() =>
                    void loadEntity(
                      { scope: { product_code: code }, asOfDate, jumpContext: null },
                      code
                    )
                  }
                >
                  <div className="pill-list" style={{ marginBottom: 6 }}>
                    <span className="badge badge-code">{code}</span>
                    <strong>{title}</strong>
                  </div>
                  <div className="muted-note">{desc}</div>
                </button>
              ))}
            </div>
          </section>
        )}

        {resolved && activeScope && (
          <div
            className={`workspace-evidence ${resolving ? "workspace-evidence-stale" : ""}`}
            aria-busy={resolving}
          >
            {/* 1. Resolved Device Entity & Provenance Card */}
            <section className="panel" aria-label="Resolved Device Entity and Provenance">
              <div className="panel-body">
                <div className="entity-top-row">
                  <div>
                    <h1 className="entity-name">
                      {resolved.entity.canonical_oem || resolved.entity.query_input}
                    </h1>
                    <div className="pill-list">
                      {resolved.entity.product_codes.map((pc) => (
                        <span key={pc} className="badge badge-code">
                          {pc}
                        </span>
                      ))}
                      {resolved.entity.k_numbers.slice(0, 10).map((k) => (
                        <span key={k} className="badge mono">
                          {k}
                        </span>
                      ))}
                      {resolved.entity.k_numbers.length > 10 && (
                        <span className="badge mono">
                          +{resolved.entity.k_numbers.length - 10} more K-numbers
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="entity-kpi-row">
                    <div className="kpi-box">
                      <div className="kpi-label">Clean MDRs As-Of</div>
                      <div className="kpi-value">
                        {resolved.entity.total_mdrs_as_of.toLocaleString()}
                      </div>
                    </div>

                    <div className="export-actions">
                      <a
                        className="btn btn-primary btn-sm"
                        href={buildDossierUrl({
                          scope: activeScope,
                          asOfDate: loadedAsOf,
                          queryText: searchQuery,
                          format: "pdf",
                          inviteCode,
                        })}
                        download
                      >
                        Export PDF
                      </a>
                      <a
                        className="btn btn-secondary btn-sm"
                        href={buildDossierUrl({
                          scope: activeScope,
                          asOfDate: loadedAsOf,
                          queryText: searchQuery,
                          format: "markdown",
                          inviteCode,
                        })}
                        download
                      >
                        Markdown
                      </a>
                      <a
                        className="btn btn-secondary btn-sm"
                        href={buildDossierUrl({
                          scope: activeScope,
                          asOfDate: loadedAsOf,
                          queryText: searchQuery,
                          format: "html",
                          inviteCode,
                        })}
                        target="_blank"
                        rel="noreferrer"
                      >
                        HTML Preview
                      </a>
                    </div>
                  </div>
                </div>

                <div className="entity-meta-grid">
                  <div>
                    <div className="meta-cell-label">Merged OEM Aliases</div>
                    <div className="pill-list">
                      {resolved.entity.oem_aliases.length > 0 ? (
                        <>
                          {resolved.entity.oem_aliases.slice(0, 4).map((alias) => (
                            <span key={alias} className="badge">
                              {alias}
                            </span>
                          ))}
                          {resolved.entity.oem_aliases.length > 4 && (
                            <span className="badge mono">
                              +{resolved.entity.oem_aliases.length - 4} more
                            </span>
                          )}
                        </>
                      ) : (
                        <span className="muted-note">—</span>
                      )}
                    </div>
                  </div>

                  <div>
                    <div className="meta-cell-label">Brand Names</div>
                    <div className="pill-list">
                      {resolved.entity.brand_names.length > 0 ? (
                        <>
                          {resolved.entity.brand_names.slice(0, 4).map((b) => (
                            <span key={b} className="badge">
                              {b}
                            </span>
                          ))}
                          {resolved.entity.brand_names.length > 4 && (
                            <span className="badge mono">
                              +{resolved.entity.brand_names.length - 4} more
                            </span>
                          )}
                        </>
                      ) : (
                        <span className="muted-note">—</span>
                      )}
                    </div>
                  </div>

                  <div>
                    <div className="meta-cell-label">Model Numbers</div>
                    <div className="pill-list">
                      {resolved.entity.model_numbers.length > 0 ? (
                        resolved.entity.model_numbers.slice(0, 8).map((m) => (
                          <span key={m} className="badge mono">
                            {m}
                          </span>
                        ))
                      ) : (
                        <span className="muted-note">—</span>
                      )}
                    </div>
                  </div>

                  <div>
                    <div className="meta-cell-label">Catalog Numbers</div>
                    <div className="pill-list">
                      {resolved.entity.catalog_numbers.length > 0 ? (
                        resolved.entity.catalog_numbers.slice(0, 8).map((c) => (
                          <span key={c} className="badge mono">
                            {c}
                          </span>
                        ))
                      ) : (
                        <span className="muted-note">—</span>
                      )}
                    </div>
                  </div>
                </div>

                {resolved.entity.provenance.length > 0 && (
                  <div className="provenance-strip">
                    <span className="meta-cell-label" style={{ margin: 0 }}>
                      Provenance:
                    </span>
                    {resolved.entity.provenance.slice(0, 8).map((p, idx) => (
                      <span key={idx} className="badge">
                        <span className="mono">{p.source}</span>
                        {p.ref ? ` (${p.ref})` : ""}
                        {p.detail ? `: ${p.detail}` : ""}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </section>

            {/* 2 & 3. Timeline Chart + Linked Recalls */}
            <div className="two-col-grid">
              <TimelineChart timeline={resolved.timeline} recalls={resolved.linked_recalls} />
              <RecallsPanel
                recalls={resolved.linked_recalls}
                activeAsOfDate={loadedAsOf}
                isHistoricalCutoff={isHistoricalCutoff}
                temporalJump={temporalJump}
                onJumpPreRecall={handleJumpPreRecall}
                onResetToLatest={handleResetToLatest}
              />
            </div>

            {/* 4. Failure-Mode Clusters */}
            <ClustersPanel
              clusters={resolved.clusters}
              onSelectCode={injectQuery}
            />

            {/* 5. Scoped As-Of Hybrid Search */}
            <SearchPanel
              scope={activeScope}
              asOfDate={loadedAsOf}
              inviteCode={inviteCode}
              externalQuery={injectedCodeQuery}
              initialCompareMode={initialCompareMode}
              compareModeTrigger={compareModeTrigger}
              suggestedQueries={suggestedQueries}
              onQueryChange={setSearchQuery}
            />
          </div>
        )}
      </main>

      <EvalDrawer open={evalOpen} onClose={() => setEvalOpen(false)} />
    </div>
  );
}
