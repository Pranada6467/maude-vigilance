import "./styles.css";
import { DevicePlate } from "./components/DevicePlate";
import demos from "./demos.json";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  buildDossierUrl,
  fetchHealth,
  fetchTopEntities,
  NotFoundError,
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
  RetrievalMode,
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

const SEARCH_MODES: RetrievalMode[] = ["hybrid", "bm25", "exact_code", "dense"];
const DEMO_SCENARIOS = demos as DemoScenario[];

interface Searched {
  query: string;
  mode: RetrievalMode;
  compare: boolean;
}

interface EntityRequest {
  scope: ParsedDeviceScope;
  asOfDate: string;
  jumpContext: (TemporalJumpContext & { previousDate?: string }) | null;
  /** Search to run once this entity is on screen. */
  followUp?: { query?: string; openCompare?: boolean; mode?: RetrievalMode };
}

/** Evidence on screen together with the exact scope and cutoff it was fetched for. */
interface LoadedEntity {
  scope: ParsedDeviceScope;
  asOfDate: string;
  jumpContext: (TemporalJumpContext & { previousDate?: string }) | null;
  data: EntityResolveResponse;
}

/** A date before the first report of the device that was on screen, and the way back. */
interface MissedDate extends Pick<EntityRequest, "scope" | "asOfDate" | "followUp"> {
  previousDate: string;
}

function describeScope(scope: ParsedDeviceScope): string {
  return scope.k_number ?? scope.brand_or_oem ?? scope.product_code ?? "";
}

function isSameScope(a: ParsedDeviceScope, b: ParsedDeviceScope): boolean {
  return describeScope(a) === describeScope(b) && a.product_code === b.product_code;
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
  const [missed, setMissed] = useState<MissedDate | null>(null);
  const [resolveError, setResolveError] = useState<string | null>(null);
  const [activeScenarioId, setActiveScenarioId] = useState<string | null>(null);
  // The search that ran, which exports repeat. Comparing shows every method, so it exports hybrid.
  const [searched, setSearched] = useState<Searched>(() => {
    const params = new URLSearchParams(window.location.search);
    return {
      query: "",
      mode: SEARCH_MODES.find((known) => known === params.get("mode")) ?? "hybrid",
      compare: ["1", "true"].includes(params.get("compare") ?? ""),
    };
  });
  // A request that ends later reads the search that ran meanwhile here.
  const latestSearch = useRef(searched);
  latestSearch.current = searched;
  const [injectedCodeQuery, setInjectedCodeQuery] = useState<{ query: string; seq: number }>();
  const injectQuery = (query: string) =>
    setInjectedCodeQuery((prev) => ({ query, seq: (prev?.seq ?? 0) + 1 }));
  const [compareModeTrigger, setCompareModeTrigger] = useState(0);
  const [evalOpen, setEvalOpen] = useState(false);
  const closeEval = useCallback(() => setEvalOpen(false), []);

  const resolved = loaded?.data ?? null;
  const activeScope = loaded?.scope ?? null;
  const loadedAsOf = loaded?.asOfDate ?? "";
  const temporalJump = loaded?.jumpContext ?? null;
  const resolving = pending !== null;

  useEffect(() => {
    const dismissMenus = (event: Event) => {
      if (event instanceof KeyboardEvent && event.key !== "Escape") return;
      document.querySelectorAll<HTMLDetailsElement>(".pick[open], .settings[open]").forEach(menu => {
        if (event instanceof KeyboardEvent || !menu.contains(event.target as Node)) {
          menu.open = false;
          if (event instanceof KeyboardEvent) menu.querySelector("summary")?.focus();
        }
      });
    };
    document.addEventListener("click", dismissMenus);
    document.addEventListener("keydown", dismissMenus);
    return () => {
      document.removeEventListener("click", dismissMenus);
      document.removeEventListener("keydown", dismissMenus);
    };
  }, []);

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
    const effectiveCutoff = params.has("as_of") ? paramAsOf : todayIso();
    if (params.has("as_of")) {
      setAsOfDate(paramAsOf);
    }
    if (paramDevice) {
      const scope = parseDeviceInput(paramDevice);
      const code = parseDeviceInput(params.get("product") || "").product_code;
      if (code && scope.brand_or_oem) scope.product_code = code;
      if (scope.k_number || scope.product_code || scope.brand_or_oem) {
        void loadEntity(
          {
            scope,
            asOfDate: effectiveCutoff,
            jumpContext: null,
            followUp: paramQuery
              ? { query: paramQuery, openCompare: searched.compare }
              : undefined,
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

  /** Make the address name the device and date on screen, and only a search that is still there. */
  const showDevice = (
    scope: ParsedDeviceScope,
    cutoff: string,
    keepSearch: boolean,
    followUp?: EntityRequest["followUp"]
  ) => {
    const url = new URL(window.location.href);
    const params = url.searchParams;
    params.delete("k");
    params.delete("product");
    params.set("device", describeScope(scope));
    if (scope.brand_or_oem && scope.product_code) params.set("product", scope.product_code);
    params.set("as_of", cutoff);
    if (!keepSearch) {
      params.delete("q");
      params.delete("compare");
      params.delete("mode");
    }
    if (followUp?.query) params.set("q", followUp.query);
    if (followUp?.openCompare) params.set("compare", "1");
    if (loaded) url.hash = "";
    window.history.replaceState(window.history.state, "", url);
  };

  const loadEntity = async (
    request: EntityRequest,
    displayLabel: string | null,  // Null keeps what is in the device box.
    options?: { preserveSearch?: boolean }
  ) => {
    const { scope, asOfDate: cutoff, jumpContext, followUp } = request;
    const ticket = entityRequests.begin();
    if (displayLabel !== null) setDeviceInput(displayLabel);
    setPending(request);
    setResolveError(null);
    if (!options?.preserveSearch) setInjectedCodeQuery(undefined);

    try {
      const data = await resolveDeviceEntity(scope, cutoff || undefined, ticket.signal);
      if (!ticket.isLatest()) return;
      showDevice(scope, cutoff, Boolean(options?.preserveSearch && !followUp?.query), followUp);
      setLoaded({ scope, asOfDate: cutoff, jumpContext, data });
      setMissed(null);
      setPending(null);
      // Only now, because the old device keeps its search and exports until this one replaces it.
      if (!options?.preserveSearch) setSearched((prev) => ({ ...prev, query: "" }));
      const mode = followUp?.mode;
      if (mode) setSearched((prev) => ({ ...prev, mode }));
      if (followUp?.query) injectQuery(followUp.query);
      if (followUp?.openCompare) {
        setCompareModeTrigger((n) => n + 1);
      }
    } catch (err) {
      // Also covers AbortError: a request is only ever aborted after it stops being the latest.
      if (!ticket.isLatest()) return;
      const shown = loaded ?? missed;
      if (err instanceof NotFoundError && cutoff && shown && isSameScope(shown.scope, scope)) {
        // Going back also brings back the search that was on screen.
        const { query, mode, compare } = latestSearch.current;
        const back = loaded
          ? { previousDate: loaded.asOfDate, followUp: { query, mode, openCompare: compare && Boolean(query) } }
          : missed!;
        setMissed({ ...back, scope, asOfDate: cutoff });
        showDevice(scope, cutoff, false);
      } else {
        setMissed(null);
        setResolveError(err instanceof Error ? err.message : "Unable to resolve device entity.");
      }
      setLoaded(null);
      setPending(null);
      setSearched({ query: "", mode: "hybrid", compare: false });
      setInjectedCodeQuery(undefined);  // Or a search cleared since would run again on the way back.
      setCompareModeTrigger(0);  // The search panel closes, so its last comparison is over.
    }
  };

  // Exports and the address both follow the search that ran, not a draft in the box.
  const showSearch = (query: string, compare: boolean, mode: RetrievalMode) => {
    setSearched({ query, mode: compare ? "hybrid" : mode, compare });
    const url = new URL(window.location.href);
    if (query) url.searchParams.set("q", query);
    else url.searchParams.delete("q");
    if (compare) url.searchParams.set("compare", "1");
    else url.searchParams.delete("compare");
    if (query && !compare && mode !== "hybrid") url.searchParams.set("mode", mode);
    else url.searchParams.delete("mode");
    window.history.replaceState(window.history.state, "", url);
  };

  /** Re-request the current device, including one whose first load has not finished yet. */
  const reloadAt = (cutoff: string) => {
    const current = pending ?? loaded ?? missed;
    if (!current) return;
    void loadEntity(
      {
        scope: current.scope,
        asOfDate: cutoff,
        jumpContext: null,
        followUp: (pending ?? missed)?.followUp,
      },
      null,  // The box may hold another device that is not inspected yet.
      { preserveSearch: true }
    );
  };

  // Choosing the device already on screen keeps its search, its address and its exports.
  const isLoadedScope = (scope: ParsedDeviceScope): boolean =>
    activeScope !== null && isSameScope(activeScope, scope);

  const handleResolveSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const scope = parseDeviceInput(deviceInput);
    if (!scope.k_number && !scope.product_code && !scope.brand_or_oem) {
      setResolveError("Enter a 510(k) K-number, product code (FRN, CBK, OWB), or brand/OEM.");
      return;
    }
    setActiveScenarioId(null);
    void loadEntity({ scope, asOfDate, jumpContext: null }, deviceInput.trim(),
      { preserveSearch: isLoadedScope(scope) });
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
    void loadEntity({ scope, asOfDate, jumpContext: null }, label,
      { preserveSearch: isLoadedScope(scope) });
  };

  const handleWholeManufacturer = (name: string) => {
    setActiveScenarioId(null);
    void loadEntity(
      { scope: { brand_or_oem: name }, asOfDate: loadedAsOf, jumpContext: null },
      name
    );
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
    document.querySelector(".lookup")?.scrollIntoView?.({block: "center"});
    setAsOfDate(cutoffDate);
    void loadEntity(
      { scope: activeScope, asOfDate: cutoffDate, jumpContext: { ...jumpCtx, previousDate: loadedAsOf } },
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
    document.querySelector(".lookup")?.scrollIntoView?.({block: "center"});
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

  useEffect(() => {
    if (!loaded) return;
    const id = window.location.hash.slice(1);
    if (["activity", "patterns", "reports"].includes(id)) {
      document.getElementById(id)?.scrollIntoView?.();
    }
  }, [loaded]);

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

  const categories = [
    ["FRN", "Infusion pumps"],
    ["CBK", "Facility ventilators"],
    ["OWB", "Fluoroscopic X-ray systems"],
  ] as const;
  const cases = (
    <section className="cases" aria-label="Demo scenarios">
      <h2>Three recalled devices</h2>
      {DEMO_SCENARIOS.map((sc) => (
        <button key={sc.id} type="button" aria-label={sc.label}
          className={activeScenarioId === sc.id ? "demo-scenario-btn-active" : ""}
          onClick={() => handleRunDemoScenario(sc)} disabled={resolving}>
          <span className="mono">{sc.productCode}</span>
          <strong>{sc.label.split(" K")[0]}</strong>
          <span>{sc.query}</span>
          <span className="mono">{sc.displayLabel}</span>
          <time>{sc.asOfDate}</time>
          <span className="arrow">→</span>
        </button>
      ))}
    </section>
  );

  return (
    <div className={resolved ? "inspecting" : "exploring"}>
      <header className="mast">
        <nav aria-label="Main">
          <a href="./" className="logo">
            <svg width="32" height="32" viewBox="0 0 32 32" aria-hidden="true">
              <rect width="32" height="32" rx="8" fill="currentColor"/>
              <path d="M4 17H10L14 7L18 25L22 14L24 17H28" stroke="white" strokeWidth="2.3" strokeLinejoin="round" fill="none"/>
            </svg>
            MAUDE <span>Vigilance</span>
          </a>
          <a href="?workbench" className="nav-current">Explorer</a>
          <button type="button" onClick={() => setEvalOpen(true)}>
            <i className={gateDotClass}/> Evaluation
          </button>
          <a className="source-link" href="https://github.com/Pranada6467/maude-vigilance" target="_blank" rel="noreferrer">GitHub ↗</a>
          <details className="settings">
            <summary aria-label="Workspace settings" title="Workspace settings">
              <svg width="20" height="20" viewBox="0 0 20 20" stroke="currentColor" fill="white" strokeWidth="1.6">
                <path d="M2 6H18M2 14H18"/><circle cx="7" cy="6" r="2.4"/><circle cx="13" cy="14" r="2.4"/>
              </svg>
            </summary>
            <div>
              <label htmlFor="invite-input">Invite code (optional)</label>
              <input id="invite-input" className="text-input" value={inviteCode} onChange={e=>setInviteCode(e.target.value)}/>
              {health && <small>Database · {health.backend} / PDF · {health.chrome_available ? "Ready" : "Unavailable"}</small>}
            </div>
          </details>
        </nav>
      </header>
      <main className="workspace-main">
        {!resolved && <div className="intro">
          <h1>Device explorer</h1>
          <p>Search FDA adverse event reports as they stood on a date you choose.</p>
        </div>}
        <div>
          <form className="lookup" onSubmit={handleResolveSubmit}>
            <label className="device-field">
              <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><circle cx="10" cy="10" r="7"/><path d="M15 15L21 21"/></svg>
              <input id="device-input" aria-label="Device Target" placeholder="Search by manufacturer, brand, K-number or product code"
                value={deviceInput} onChange={e=>setDeviceInput(e.target.value)} />
            </label>
            <label className="date-field">As of
              <input id="asof-input" aria-label="As-Of Date" type="date" value={asOfDate} onChange={e=>handleCutoffChange(e.target.value)}/>
            </label>
            <button type="submit" className="btn btn-primary" disabled={resolving}>{resolving ? "Loading…" : "Inspect Device"}</button>
          </form>
          <div className="under-search">
            <span>
              {health?.complete_years
                ? `Every public FDA report on these three device types, ${health.complete_years.join("–")}. `
                : "A sample of public FDA reports, gathered mostly around recalled devices. "}
              {health && <>
                {health.searchable_reports.toLocaleString()} can be searched.{" "}
                {health.hidden_reports.toLocaleString()} are hidden because their text mentions a recall or correction.{" "}
              </>}
              Don’t enter confidential complaint data.
            </span>
            {topEntities.length > 0 && <details className="pick">
              <summary>Top devices</summary>
              <div>{topEntities.map(item=>
                <button key={item.entity_id} type="button" onClick={e=>{
                  e.currentTarget.closest("details")?.removeAttribute("open");
                  handleQuickPick(item);
                }}>
                  <strong>{item.canonical_oem}</strong>
                  <span className="mono">{item.k_number || item.product_code}</span>
                  <span>{item.mdr_count.toLocaleString()} reports</span>
                </button>)}</div>
            </details>}
          </div>
        </div>
        {resolveError && <div className="error-banner">{resolveError}</div>}

        {missed && !pending && (
          <div className="watermark-banner watermark-banner-historical" role="status">
            <div>
              <strong>
                No reports for {describeScope(missed.scope)} before {missed.asOfDate}
              </strong>
              <div className="watermark-banner-text">
                None that can be searched were on file by that date. Choose a later date or go back.
              </div>
            </div>
            <button type="button" className="btn btn-secondary btn-sm"
              onClick={() => handleCutoffChange(missed.previousDate)}>
              Back to {missed.previousDate || "all dates"}
            </button>
          </div>
        )}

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

        {resolved && loadedAsOf && (
          <div className={`watermark-banner ${isHistoricalCutoff ? "watermark-banner-historical" : "watermark-banner-latest"}`} role="status">
            <div>
              <strong className="watermark-indicator">Reports received before {loadedAsOf}</strong>
              {temporalJump && <span> · Before recall {temporalJump.recallNumber} ({temporalJump.classification}, initiated {temporalJump.initiationDate})</span>}
              <div className="watermark-banner-text">
                {resolved.as_of_watermark_key !== null && <>Narrative cutoff #{resolved.as_of_watermark_key.toLocaleString()} · </>}
                Excludes Box H9, remedial actions and, by estimate, narratives added later.
              </div>
            </div>
            {temporalJump?.previousDate !== undefined && (
              <button className="btn btn-secondary btn-sm" onClick={() => handleCutoffChange(temporalJump.previousDate ?? "")}>
                Back to {temporalJump.previousDate || "all dates"}
              </button>
            )}
            {(temporalJump || isHistoricalCutoff) && <button type="button" className="btn btn-secondary btn-sm" onClick={handleResetToLatest}>Reset to Latest</button>}
          </div>
        )}

        {resolved && resolved.entity.total_mdrs_as_of === 0 && (
          <div className="refresh-notice" role="status">
            No searchable reports for the selected device and date. Try a later date or another device.
          </div>
        )}

        {!resolved && <>
          <section className="browse">
            <h2>Browse by device type</h2>
            <div className="plates">
              {categories.map(([code,title]) => (
                <button key={code} type="button" disabled={resolving} onClick={()=>{
                  setActiveScenarioId(null);
                  void loadEntity({scope:{product_code:code},asOfDate,jumpContext:null},code);
                }}>
                  <span className="plate"><span className="mono">{code}</span><DevicePlate code={code}/></span>
                  <strong>{title}<span className="arrow">→</span></strong>
                </button>
              ))}
            </div>
          </section>
          {cases}
        </>}

        {resolved && activeScope && (
          <div
            className={`workspace-evidence ${resolving ? "workspace-evidence-stale" : ""}`}
            aria-busy={resolving}
          >
            {/* 1. Resolved Device Entity & Provenance Card */}
            <section className="panel" key={describeScope(activeScope)} aria-label="Resolved Device Entity and Provenance">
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
                    {resolved.entity.partial_name && (
                      <p className="muted-note">
                        {resolved.entity.number_spellings?.length
                          ? `Only reports with the model or catalog number ${resolved.entity.number_spellings
                              .map((number) => `“${number}”`).join(" or ")}, for “${resolved.entity.partial_name}”.`
                          : `Only reports with “${resolved.entity.partial_name}” in a brand, model, catalog number or company name.`}{" "}
                        {resolved.entity.whole_manufacturer && (
                          <button type="button" className="report-link" disabled={resolving}
                            onClick={() => handleWholeManufacturer(resolved.entity.whole_manufacturer!)}>
                            Show all {resolved.entity.whole_manufacturer} reports
                          </button>
                        )}
                      </p>
                    )}
                  </div>

                  <div className="entity-kpi-row">
                    <div className="kpi-box">
                      <div className="kpi-label">Searchable reports</div>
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
                          queryText: searched.query,
                          mode: searched.mode,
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
                          queryText: searched.query,
                          mode: searched.mode,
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
                          queryText: searched.query,
                          mode: searched.mode,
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

                <details className="identity"><summary>Device identifiers and sources</summary>
                <div className="entity-meta-grid">
                  <div>
                    <div className="meta-cell-label">Company names on file</div>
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
                </details>
              </div>
            </section>

            <nav className="jump-links" aria-label="Evidence sections">
              <a href="#activity">Timeline &amp; recalls</a><a href="#patterns">Failure modes</a><a href="#reports">Search reports</a>
            </nav>
            {/* 2 & 3. Timeline Chart + Linked Recalls */}
            <div className="two-col-grid" id="activity">
              <TimelineChart complete={Boolean(health?.complete_years)} timeline={resolved.timeline} recalls={resolved.linked_recalls} />
              <RecallsPanel
                recalls={resolved.linked_recalls}
                activeAsOfDate={loadedAsOf}
                isHistoricalCutoff={isHistoricalCutoff}
                onJumpPreRecall={handleJumpPreRecall}
              />
            </div>

            {/* 4. Failure-Mode Clusters */}
            <div id="patterns"><ClustersPanel
              clusters={resolved.clusters}
              onSelectCode={(code) => {
                injectQuery(code);
                document.getElementById("reports")?.scrollIntoView?.();
              }}
            /></div>

            {/* 5. Scoped As-Of Hybrid Search */}
            <div id="reports"><SearchPanel
              scope={activeScope}
              asOfDate={loadedAsOf}
              inviteCode={inviteCode}
              externalQuery={injectedCodeQuery}
              initialCompareMode={searched.compare}
              initialMode={searched.mode}
              compareModeTrigger={compareModeTrigger}
              suggestedQueries={suggestedQueries}
              onSearch={showSearch}
            /></div>
            {cases}
          </div>
        )}
      </main>

      <EvalDrawer open={evalOpen} onClose={closeEval} />
    </div>
  );
}
