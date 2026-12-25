// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { StrictMode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

// Every cutoff-bound request is parked here so each test decides the exact order of responses.
interface PendingCall {
  path: string;
  query?: string;
  mode?: string;
  asOf: string | null;
  signal: AbortSignal | null | undefined;
  respond: (body: unknown, status?: number) => Promise<void>;
}

let calls: PendingCall[] = [];
// Off by default: a response that is already on the wire when it is superseded still arrives, so
// the request-ID guard has to discard it without any help from the abort.
let fetchHonorsAbort = false;

const MDRS_BY_DATE: Record<string, number> = {
  "2021-01-01": 2101,
  "2023-06-01": 2306,
  "2024-01-01": 2401,
};

function entityBody(asOf: string, oem = "Smiths Medical") {
  return {
    entity: {
      query_input: "K111275",
      canonical_oem: oem,
      k_numbers: ["K111275"],
      product_codes: ["FRN"],
      oem_aliases: [],
      brand_names: [],
      model_numbers: [],
      catalog_numbers: [],
      provenance: [],
      total_mdrs_as_of: MDRS_BY_DATE[asOf] ?? 1,
    },
    timeline: [],
    clusters: [],
    linked_recalls: [],
    as_of_watermark_key: MDRS_BY_DATE[asOf] ?? null,
  };
}

function searchBody(asOf: string, mode = "hybrid") {
  return {
    filters: { as_of_date: asOf, scope_notes: ["The explicit date was kept."] },
    total_candidates: 1,
    hits: [
      {
        mdr_report_key: `hit-${asOf}`,
        report_number: `REPORT-${asOf}`,
        date_received: "2020-01-01",
        product_code: "FRN",
        pma_pmn_number: "",
        canonical_oem: "",
        brand_name: "",
        model_number: "",
        catalog_number: "",
        event_type: "",
        earliest_description: "alarm",
        extracted_codes: [],
        product_problems: [],
        score: 1,
        channel_scores: {},
      },
    ],
    retrieval_mode: mode,
    notices: ["Keywords only."],
    as_of_watermark_key: null,
    latency_ms: 1,
  };
}

function compareBody(asOf: string) {
  return {
    filters: { as_of_date: asOf, scope_notes: ["The explicit date was kept."] },
    as_of_watermark_key: null,
    modes: ["hybrid"],
    results: { hybrid: searchBody(asOf) },
    extracted_query_codes: [],
    rank_shifts: {},
    overlap_summary: { unique_narratives: 1, in_all_modes: 1, exact_code_match_counts: {} },
    total_latency_ms: 1,
  };
}

function fakeFetch(url: string, init?: RequestInit): Promise<Response> {
  const parsed = new URL(url, "http://localhost");
  if (parsed.pathname === "/api/health" || parsed.pathname === "/api/entities/top") {
    return new Promise(() => {});
  }
  const asOf = init?.body
    ? (JSON.parse(String(init.body)) as { as_of_date: string | null }).as_of_date
    : parsed.searchParams.get("as_of_date");
  return new Promise((resolve, reject) => {
    if (fetchHonorsAbort) {
      init?.signal?.addEventListener("abort", () =>
        reject(new DOMException("The operation was aborted.", "AbortError"))
      );
    }
    calls.push({
      path: parsed.pathname,
      query: init?.body ? JSON.parse(String(init.body)).query_text : undefined,
      mode: init?.body ? JSON.parse(String(init.body)).mode : undefined,
      asOf,
      signal: init?.signal,
      respond: (body, status = 200) =>
        act(async () => {
          resolve(new Response(JSON.stringify(body), { status }));
          // Response.json() settles over several ticks.
          await new Promise((r) => setTimeout(r, 0));
        }),
    });
  });
}

function callsTo(path: string, asOf?: string): PendingCall[] {
  return calls.filter((c) => c.path === path && (asOf === undefined || c.asOf === asOf));
}

function lastCall(path: string, asOf?: string): PendingCall {
  const found = callsTo(path, asOf).at(-1);
  if (!found) throw new Error(`No request to ${path} for ${asOf ?? "any date"}`);
  return found;
}

const RESOLVE = "/api/entities/resolve";
const SEARCH = "/api/search";
const COMPARE = "/api/search/compare";

const pickDate = (value: string) =>
  fireEvent.change(screen.getByLabelText(/As-Of Date/, { selector: "input" }), { target: { value } });
const banner = () => document.querySelector(".watermark-banner")?.textContent ?? "";
const header = () => document.querySelector(".watermark-indicator")?.textContent ?? "";
const kpi = () => document.querySelector(".kpi-value")?.textContent ?? "";
const notice = () => document.querySelector(".refresh-notice")?.textContent ?? "";
const errorBanner = () => document.querySelector(".error-banner");
const dossierHref = () =>
  screen.getByRole("link", { name: "Export PDF" }).getAttribute("href") ?? "";

async function openAt(asOf: string, extraParams = "") {
  window.history.replaceState(null, "", `/?device=K111275&as_of=${asOf}${extraParams}`);
  render(<App />);
  await lastCall(RESOLVE, asOf).respond(entityBody(asOf));
}

beforeEach(() => {
  calls = [];
  fetchHonorsAbort = false;
  vi.stubGlobal("fetch", vi.fn(fakeFetch));
  const store = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, v),
    removeItem: (k: string) => void store.delete(k),
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("as-of cutoff race", () => {
  it("discards the 2021-01-01 response when it lands after 2024-01-01", async () => {
    await openAt("2023-06-01");
    pickDate("2021-01-01");
    pickDate("2024-01-01");

    await lastCall(RESOLVE, "2024-01-01").respond(entityBody("2024-01-01"));
    await lastCall(RESOLVE, "2021-01-01").respond(entityBody("2021-01-01"));

    expect(kpi()).toBe("2,401");
    expect(banner()).toContain("2024-01-01");
    expect(banner()).toContain("#2,401");
    expect(banner()).not.toContain("2021-01-01");
    expect(header()).toContain("2024-01-01");
    expect(dossierHref()).toContain("as_of_date=2024-01-01");
    expect(notice()).toBe("");
  });

  it("aborts the superseded request without surfacing an error", async () => {
    fetchHonorsAbort = true;
    await openAt("2023-06-01");
    pickDate("2021-01-01");
    pickDate("2024-01-01");
    await act(async () => {});

    expect(lastCall(RESOLVE, "2021-01-01").signal?.aborted).toBe(true);
    expect(lastCall(RESOLVE, "2024-01-01").signal?.aborted).toBe(false);
    expect(errorBanner()).toBeNull();
    expect(notice()).toContain("Refreshing to 2024-01-01");

    await lastCall(RESOLVE, "2024-01-01").respond(entityBody("2024-01-01"));
    expect(kpi()).toBe("2,401");
    expect(errorBanner()).toBeNull();
  });

  it("ignores a late failure of the superseded request", async () => {
    await openAt("2023-06-01");
    pickDate("2021-01-01");
    pickDate("2024-01-01");
    await lastCall(RESOLVE, "2024-01-01").respond(entityBody("2024-01-01"));
    await lastCall(RESOLVE, "2021-01-01").respond({ detail: "boom" }, 500);

    expect(errorBanner()).toBeNull();
    expect(kpi()).toBe("2,401");
  });

  it("keeps the watermark on the loaded date and marks evidence stale while refreshing", async () => {
    await openAt("2023-06-01");
    pickDate("2024-01-01");

    expect(kpi()).toBe("2,306");
    expect(banner()).toContain("2023-06-01");
    expect(banner()).not.toContain("2024-01-01");
    expect(header()).toContain("2023-06-01");
    expect(dossierHref()).toContain("as_of_date=2023-06-01");
    expect(notice()).toContain("Refreshing to 2024-01-01");
    expect(document.querySelector("[aria-busy='true'] .kpi-value")).not.toBeNull();

    await lastCall(RESOLVE, "2024-01-01").respond(entityBody("2024-01-01"));
    expect(document.querySelector("[aria-busy='true']")).toBeNull();
  });

  it("re-requests the entity still loading when the date changes before its first response", async () => {
    window.history.replaceState(null, "", "/?device=K111275&as_of=2021-01-01&q=alarm");
    render(<App />);
    pickDate("2024-01-01");
    await lastCall(RESOLVE, "2024-01-01").respond(entityBody("2024-01-01"));
    await lastCall(RESOLVE, "2021-01-01").respond(entityBody("2021-01-01"));

    expect(kpi()).toBe("2,401");
    expect(banner()).toContain("2024-01-01");
    // The deep link's query survives the superseded load.
    expect(callsTo(SEARCH).map((c) => c.asOf)).toEqual(["2024-01-01"]);
  });
});

describe("search evidence under a changed cutoff", () => {
  it("clears old hits and discards a late search from the previous cutoff", async () => {
    await openAt("2023-06-01", "&q=alarm");
    await lastCall(SEARCH, "2023-06-01").respond(searchBody("2023-06-01"));
    expect(screen.getByText("REPORT-2023-06-01")).toBeTruthy();

    // Leave a second search for the old cutoff in flight across the date change.
    fireEvent.click(screen.getByRole("button", { name: "BM25" }));
    const lateSearch = lastCall(SEARCH, "2023-06-01");
    pickDate("2024-01-01");
    await lastCall(RESOLVE, "2024-01-01").respond(entityBody("2024-01-01"));

    expect(banner()).toContain("2024-01-01");
    expect(screen.queryByText("REPORT-2023-06-01")).toBeNull();
    expect(lateSearch.signal?.aborted).toBe(true);

    await lastCall(SEARCH, "2024-01-01").respond(searchBody("2024-01-01"));
    await lateSearch.respond(searchBody("2023-06-01"));
    expect(screen.getByText("REPORT-2024-01-01")).toBeTruthy();
    expect(screen.queryByText("REPORT-2023-06-01")).toBeNull();
  });

  it("shows why a search ran with less than was asked for", async () => {
    await openAt("2023-06-01", "&q=alarm");
    await lastCall(SEARCH).respond(searchBody("2023-06-01"));
    const notices = () => document.querySelector(".search-notice")?.textContent ?? "";
    expect(notices()).toBe("Keywords only.The explicit date was kept.");

    fireEvent.click(screen.getByRole("button", { name: "Compare Modes" }));
    await lastCall(COMPARE).respond(compareBody("2023-06-01"));
    expect(notices()).toBe("Keywords only.The explicit date was kept.");
  });

  it("keeps the address in step with the search on screen", async () => {
    const shown = () => {
      const params = new URLSearchParams(window.location.search);
      return [params.get("q"), params.get("compare")];
    };
    await openAt("2023-06-01", "&q=alarm&compare=true");
    expect(shown()).toEqual(["alarm", "1"]);
    expect(callsTo(COMPARE)).toHaveLength(1);

    fireEvent.click(screen.getByRole("button", { name: /Compare Modes/ }));
    expect(shown()).toEqual(["alarm", null]);
    fireEvent.change(screen.getByLabelText("Search event descriptions"), {target: {value: "boot"}});
    fireEvent.click(screen.getByRole("button", { name: /Compare Modes/ }));
    expect(shown()).toEqual(["boot", "1"]);
  });

  it("exports the search that ran and not a draft", async () => {
    await openAt("2023-06-01", "&q=alarm");
    await lastCall(SEARCH).respond(searchBody("2023-06-01"));
    const box = screen.getByLabelText("Search event descriptions");
    fireEvent.change(box, {target: {value: "battery"}});
    expect(dossierHref()).toContain("query_text=alarm");
    expect(dossierHref()).not.toContain("battery");
    fireEvent.click(screen.getByText("Run Search"));
    expect(dossierHref()).toContain("query_text=battery");
  });

  it("keeps the search method in the address and the exports", async () => {
    await openAt("2023-06-01", "&q=alarm&mode=bm25");
    expect(lastCall(SEARCH).mode).toBe("bm25");
    expect(dossierHref()).toContain("mode=bm25");
    expect(window.location.search).toContain("mode=bm25");
    fireEvent.click(screen.getByRole("button", { name: "Compare Modes" }));
    expect(dossierHref()).not.toContain("mode=");
    expect(window.location.search).not.toContain("mode=");
  });

  it("keeps the export when another device is chosen and the first is chosen again", async () => {
    await openAt("2023-06-01", "&q=alarm");
    const choose = (name: string) => {
      const device = screen.getByLabelText(/Device Target/);
      fireEvent.change(device, {target: {value: name}});
      fireEvent.submit(device.closest("form")!);
    };
    choose("FRN");
    expect(dossierHref()).toContain("query_text=alarm");
    choose("K111275");
    await lastCall(RESOLVE).respond(entityBody("2023-06-01"));
    expect(dossierHref()).toContain("query_text=alarm");
    expect(window.location.search).toContain("q=alarm");
  });

  it("does not turn comparing back on after a failed lookup", async () => {
    await openAt("2023-06-01", "&q=alarm&compare=1");
    fireEvent.click(screen.getByRole("button", { name: /Compare Modes/ }));
    const choose = (name: string) => {
      const device = screen.getByLabelText(/Device Target/);
      fireEvent.change(device, {target: {value: name}});
      fireEvent.submit(device.closest("form")!);
    };
    choose("Plum Solo");
    await lastCall(RESOLVE).respond({detail: "No matching device"}, 404);
    choose("K083526");
    await lastCall(RESOLVE).respond(entityBody("2023-06-01"));
    const toggle = screen.getByRole("button", { name: /Compare Modes/ });
    expect(toggle.getAttribute("aria-pressed")).toBe("false");
  });

  it("drops a search made on the old device while the next one loads", async () => {
    await openAt("2023-06-01");
    const device = screen.getByLabelText(/Device Target/);
    fireEvent.change(device, {target: {value: "FRN"}});
    fireEvent.submit(device.closest("form")!);
    fireEvent.change(screen.getByLabelText("Search event descriptions"), {target: {value: "alarm"}});
    fireEvent.click(screen.getByText("Run Search"));
    await lastCall(RESOLVE).respond(entityBody("2023-06-01"));
    expect(dossierHref()).not.toContain("alarm");
    expect(window.location.search).not.toContain("alarm");
  });

  it("says when a name is only part of a manufacturer and opens the whole", async () => {
    window.history.replaceState(null, "", "/?device=Respironics&product=CBK&as_of=2023-06-01");
    render(<App />);
    const body = entityBody("2023-06-01", "PHILIPS");
    Object.assign(body.entity, {partial_name: "Respironics", whole_manufacturer: "PHILIPS"});
    await lastCall(RESOLVE).respond(body);
    expect(screen.getByText(/Only reports with “Respironics”/)).toBeTruthy();
    fireEvent.click(screen.getByText("Show all PHILIPS reports"));
    await lastCall(RESOLVE).respond(entityBody("2023-06-01", "PHILIPS"));
    expect(window.location.search).toContain("device=PHILIPS");
    expect(window.location.search).not.toContain("product=");
    expect(screen.queryByText(/Only reports with/)).toBeNull();
  });

  it("discards a late compare from the previous cutoff", async () => {
    await openAt("2023-06-01", "&q=alarm&compare=1");
    const lateCompare = lastCall(COMPARE, "2023-06-01");
    pickDate("2024-01-01");
    await lastCall(RESOLVE, "2024-01-01").respond(entityBody("2024-01-01"));
    await lastCall(COMPARE, "2024-01-01").respond(compareBody("2024-01-01"));
    await lateCompare.respond(compareBody("2023-06-01"));

    expect(screen.getByText("REPORT-2024-01-01")).toBeTruthy();
    expect(screen.queryByText("REPORT-2023-06-01")).toBeNull();
  });

  it("waits for a query when comparison is enabled with an empty input", async () => {
    await openAt("2023-06-01");
    fireEvent.click(screen.getByRole("button", { name: "Compare Modes" }));
    pickDate("2024-01-01");
    await lastCall(RESOLVE, "2024-01-01").respond(entityBody("2024-01-01"));
    expect(callsTo(COMPARE)).toHaveLength(0);
    fireEvent.change(screen.getByLabelText("Search event descriptions"), {target: {value: "alarm"}});
    fireEvent.click(screen.getByText("Compare Top-5"));
    await lastCall(COMPARE, "2024-01-01").respond(compareBody("2024-01-01"));
    expect(screen.getByText("REPORT-2024-01-01")).toBeTruthy();
  });

  it("still runs a deep-linked query under StrictMode's effect replay", async () => {
    window.history.replaceState(null, "", "/?device=K111275&as_of=2023-06-01&q=alarm");
    render(<App />, { wrapper: StrictMode });
    await lastCall(RESOLVE).respond(entityBody("2023-06-01"));
    await lastCall(SEARCH).respond(searchBody("2023-06-01"));
    expect(screen.getByText("REPORT-2023-06-01")).toBeTruthy();
  });

  it("opens compare when a demo mounts the search panel for the first time", async () => {
    window.history.replaceState(null, "", "/");
    render(<App />, { wrapper: StrictMode });
    fireEvent.click(screen.getByRole("button", { name: /Smiths Medical K111386/ }));
    await lastCall(RESOLVE).respond(entityBody("2022-03-18"));
    expect(lastCall(COMPARE).asOf).toBe("2022-03-18");
    expect(callsTo(SEARCH)).toHaveLength(0);
  });

  it("runs only the compare search when a demo scenario opens over a loaded device", async () => {
    await openAt("2023-06-01");
    fireEvent.click(screen.getByRole("button", { name: /Smiths Medical K111386/ }));
    await lastCall(RESOLVE, "2022-03-18").respond(entityBody("2022-03-18"));

    await lastCall(COMPARE, "2022-03-18").respond(compareBody("2022-03-18"));
    expect(screen.getByText("REPORT-2022-03-18")).toBeTruthy();
    expect(document.querySelector(".demo-scenario-btn-active")).toBeTruthy();
    pickDate("2024-01-01");
    expect(document.querySelector(".demo-scenario-btn-active")).toBeNull();
    expect(callsTo(SEARCH)).toHaveLength(0);
  });
});

it("replays cluster clicks, attributes votes to results, and resets drafts on device changes", async () => {
  window.localStorage.setItem("revamp_invite_code", "pilot");
  const date = "2024-01-01";
  window.history.replaceState(null, "", `/?device=K111275&as_of=${date}`);
  render(<App />);
  await lastCall(RESOLVE).respond({
    ...entityBody(date),
    clusters: [{ cluster_id: "c", label: "Alarm", event_count: 1, share_pct: 100,
      top_codes: ["A123"], quotes: [] }],
  });
  const chip = screen.getByTitle("Search for exact code A123");
  fireEvent.click(chip);
  fireEvent.click(chip);
  expect(callsTo(SEARCH).map((c) => c.query)).toEqual(["A123", "A123"]);
  await lastCall(SEARCH).respond({
    ...searchBody(date), filters: { as_of_date: date, query_text: "A123", scope_notes: [] },
  });
  const input = screen.getByPlaceholderText(/Enter a device code/) as HTMLInputElement;
  fireEvent.change(input, { target: { value: "draft" } });
  fireEvent.click(document.querySelector(".vote-btn")!);
  expect(lastCall("/api/usage").query).toBe("A123");
  const device = screen.getByLabelText(/Device Target/);
  fireEvent.change(device, { target: { value: "FRN" } });
  fireEvent.submit(device.closest("form")!);
  await lastCall(RESOLVE).respond(entityBody(date, ""));
  expect(input.value).toBe("");
});

it("updates the workbench link after a successful date change", async () => {
  await openAt("2023-06-01");
  pickDate("2024-01-01");
  expect(location.search).toContain("as_of=2023-06-01");
  await lastCall(RESOLVE).respond(entityBody("2024-01-01"));
  expect(location.search).toContain("as_of=2024-01-01");
});

it("opens a full report and removes stale hits if the replacement search fails", async () => {
  await openAt("2023-06-01", "&q=alarm");
  await lastCall(SEARCH).respond(searchBody("2023-06-01"));
  fireEvent.click(screen.getByText("REPORT-2023-06-01"));
  expect(document.querySelector(".full-description")?.textContent).toBe("alarm");
  fireEvent(document.querySelector("dialog")!, new Event("close"));
  fireEvent.click(screen.getByRole("button", {name: "BM25"}));
  await lastCall(SEARCH).respond({detail:"Search unavailable"}, 503);
  expect(screen.queryByText("REPORT-2023-06-01")).toBeNull();
  expect(screen.getByText("Search unavailable")).toBeTruthy();
});

it("dismisses settings on outside click and Escape", async () => {
  await openAt("2023-06-01");
  const menu = document.querySelector<HTMLDetailsElement>(".settings")!;
  fireEvent.click(menu.querySelector("summary")!);
  fireEvent.keyDown(document, {key:"Escape"});
  expect(menu.open).toBe(false);
  fireEvent.click(menu.querySelector("summary")!);
  fireEvent.click(screen.getByText("Export PDF").parentElement!);
  expect(menu.open).toBe(false);
});
