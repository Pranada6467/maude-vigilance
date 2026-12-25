import type {
  EntityResolveResponse,
  EvalReport,
  HealthResponse,
  NoEvalRunsResponse,
  ProductCode,
  RetrievalMode,
  SearchCompareRequestPayload,
  SearchCompareResponse,
  SearchRequestPayload,
  SearchResponse,
  TopEntitiesResponse,
  UsageEventPayload,
  UsageSummaryResponse,
} from "./types";

const K_NUMBER_RE = /^(?:K\d{6}|P\d{6}(?:\/S\d+)?|DEN\d{6})$/i;
const PRODUCT_CODES = new Set<ProductCode>(["FRN", "CBK", "OWB"]);

export interface ParsedDeviceScope {
  k_number?: string;
  product_code?: ProductCode;
  brand_or_oem?: string;
}

export function parseDeviceInput(raw: string): ParsedDeviceScope {
  const trimmed = raw.trim();
  if (!trimmed) return {};
  const upper = trimmed.toUpperCase();
  if (K_NUMBER_RE.test(upper)) {
    return { k_number: upper };
  }
  if (PRODUCT_CODES.has(upper as ProductCode)) {
    return { product_code: upper as ProductCode };
  }
  return { brand_or_oem: trimmed };
}

/** No report matches a device. A stopped host or a missing page also answers 404. */
export class NotFoundError extends Error {}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    let notFound = false;
    try {
      const body = (await resp.json()) as {
        detail?: string | { loc?: (string | number)[]; msg: string }[];
      };
      if (typeof body.detail === "string") {
        detail = body.detail;
        notFound = resp.status === 404 && detail.startsWith("No matching device entity");
      } else if (Array.isArray(body.detail)) {
        detail = body.detail.map(({ loc, msg }) => `${loc?.at(-1) ?? "input"}: ${msg}`).join("; ");
      }
    } catch {
      // keep status text
    }
    throw notFound ? new NotFoundError(detail) : new Error(detail);
  }
  return (await resp.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function fetchTopEntities(limit = 24, productCode?: ProductCode): Promise<TopEntitiesResponse> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (productCode) params.set("product_code", productCode);
  return requestJson<TopEntitiesResponse>(`/api/entities/top?${params.toString()}`);
}

export function resolveDeviceEntity(
  scope: ParsedDeviceScope,
  asOfDate?: string,
  signal?: AbortSignal
): Promise<EntityResolveResponse> {
  const params = new URLSearchParams();
  if (scope.k_number) params.set("k_number", scope.k_number);
  if (scope.product_code) params.set("product_code", scope.product_code);
  if (scope.brand_or_oem) params.set("brand_or_oem", scope.brand_or_oem);
  if (asOfDate) params.set("as_of_date", asOfDate);
  return requestJson<EntityResolveResponse>(`/api/entities/resolve?${params.toString()}`, { signal });
}

export function runScopedSearch(
  payload: SearchRequestPayload,
  signal?: AbortSignal
): Promise<SearchResponse> {
  return requestJson<SearchResponse>("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}

export function runCompareSearch(
  payload: SearchCompareRequestPayload,
  signal?: AbortSignal
): Promise<SearchCompareResponse> {
  return requestJson<SearchCompareResponse>("/api/search/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}

export function fetchLatestEval(): Promise<EvalReport | NoEvalRunsResponse> {
  return requestJson<EvalReport | NoEvalRunsResponse>("/api/eval/latest");
}

export function fetchUsageSummary(): Promise<UsageSummaryResponse> {
  return requestJson<UsageSummaryResponse>("/api/usage/summary");
}

export async function postUsageEvent(event: UsageEventPayload): Promise<void> {
  if (!event.invite_code?.trim()) return;
  try {
    await requestJson<{ event_id: string }>("/api/usage", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(event),
    });
  } catch {
    // Telemetry failures should never interrupt clinical review workflows.
  }
}

export function buildDossierUrl(options: {
  scope: ParsedDeviceScope;
  asOfDate?: string;
  queryText?: string;
  mode?: RetrievalMode;
  format: "pdf" | "markdown" | "html" | "json";
  inviteCode?: string;
}): string {
  const params = new URLSearchParams({ format: options.format });
  if (options.scope.k_number) params.set("k_number", options.scope.k_number);
  if (options.scope.product_code) params.set("product_code", options.scope.product_code);
  if (options.scope.brand_or_oem) params.set("brand_or_oem", options.scope.brand_or_oem);
  if (options.asOfDate) params.set("as_of_date", options.asOfDate);
  if (options.queryText && options.queryText.trim()) {
    params.set("query_text", options.queryText.trim());
    if (options.mode && options.mode !== "hybrid") params.set("mode", options.mode);
  }
  if (options.inviteCode && options.inviteCode.trim()) {
    params.set("invite_code", options.inviteCode.trim());
  }
  return `/api/dossier?${params.toString()}`;
}
