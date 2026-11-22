export interface BackendErrorDetail {
  loc?: unknown[];
  msg?: string;
  type?: string;
}

interface BackendErrorEnvelope {
  error?: {
    code?: number;
    message?: string;
    details?: BackendErrorDetail[];
  };
}

export class ApiError extends Error {
  readonly code: number;
  readonly details?: BackendErrorDetail[];

  constructor(code: number, message: string, details?: BackendErrorDetail[]) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.details = details;
  }

  get isUnauthorized(): boolean {
    return this.code === 401;
  }
}

export interface UserProfile {
  id: string;
  email: string;
  is_active: boolean;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
}

export interface ApiKeyItem {
  id: string;
  name: string;
  key_prefix: string;
  is_active: boolean;
  expires_at: string | null;
  last_used_at: string | null;
  revoked_at: string | null;
  created_at: string;
}

export interface ApiKeyCreateResponse extends ApiKeyItem {
  api_key: string;
}

export interface CreateApiKeyPayload {
  name: string;
  expires_at?: string | null;
}

export interface AnalyticsOverviewSummary {
  total_requests: number;
  cache_hits: number;
  cache_hit_rate: number;
  exact_cache_hits: number;
  semantic_cache_hits: number;
  provider_requests: number;
  total_tokens: number;
  input_tokens: number;
  output_tokens: number;
  actual_cost_usd: string;
  estimated_baseline_cost_usd: string | null;
  estimated_savings_usd: string | null;
  estimated_savings_percentage: string | null;
  average_latency_ms: number;
}

export interface DailyAnalyticsPoint {
  date: string;
  total_requests: number;
  cache_hits: number;
  provider_requests: number;
  actual_cost_usd: string;
  estimated_savings_usd: string | null;
}

export interface ModelBreakdownItem {
  model: string;
  total_requests: number;
  cache_hits: number;
  provider_requests: number;
  total_tokens: number;
  actual_cost_usd: string;
  estimated_savings_usd: string | null;
}

export interface AnalyticsOverviewResponse {
  summary: AnalyticsOverviewSummary;
  daily_series: DailyAnalyticsPoint[];
  model_breakdown: ModelBreakdownItem[];
}

export interface RecentRequestItem {
  id: string;
  model_requested: string;
  model_used: string | null;
  status_code: number;
  latency_ms: number;
  cache_hit: boolean;
  cache_type: "exact" | "semantic" | null;
  created_at: string;
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
  actual_cost_usd: string | null;
}

export interface RecentRequestsResponse {
  items: RecentRequestItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface QuotaWindowStatus {
  limit_usd: string | null;
  spent_usd: string;
  remaining_usd: string | null;
  resets_at: string;
}

export interface APIKeyQuotaItem {
  id: string;
  name: string;
  key_prefix: string;
  daily_spent_usd: string;
  daily_remaining_usd: string | null;
}

export interface QuotaStatusResponse {
  quota_enabled: boolean;
  currency: string;
  daily_user: QuotaWindowStatus;
  monthly_user: QuotaWindowStatus;
  daily_api_key_limit_usd: string | null;
  api_keys: APIKeyQuotaItem[];
}

export const SESSION_TOKEN_KEY = "lco_access_token";

let unauthorizedHandler: ((failedToken: string) => void) | null = null;

export function setUnauthorizedHandler(
  handler: ((failedToken: string) => void) | null
): void {
  unauthorizedHandler = handler;
}

function readCurrentSessionToken(): string | null {
  try {
    return typeof window !== "undefined"
      ? window.sessionStorage.getItem(SESSION_TOKEN_KEY)
      : null;
  } catch {
    return null;
  }
}

interface RequestOptions {
  method?: "GET" | "POST" | "PUT" | "DELETE" | "PATCH";
  body?: unknown;
  token?: string | null;
}

async function apiRequest<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = "GET", body, token } = options;
  const usedToken = typeof token === "string" && token.length > 0 ? token : null;
  const headers: Record<string, string> = {};

  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }
  if (usedToken) {
    headers["Authorization"] = `Bearer ${usedToken}`;
  }

  let response: Response;
  try {
    response = await fetch(path, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new ApiError(0, "Network error: unable to reach the server.");
  }

  if (!response.ok) {
    let parsed: BackendErrorEnvelope | null = null;
    try {
      parsed = (await response.json()) as BackendErrorEnvelope;
    } catch {
      parsed = null;
    }

    const code = parsed?.error?.code ?? response.status;
    const message =
      parsed?.error?.message ?? `Request failed with status ${response.status}.`;
    const details = parsed?.error?.details;

    if (
      response.status === 401 &&
      usedToken &&
      unauthorizedHandler &&
      readCurrentSessionToken() === usedToken
    ) {
      unauthorizedHandler(usedToken);
    }

    throw new ApiError(code, message, details);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError(response.status, "Invalid JSON response from server.");
  }
}

export function registerUser(email: string, password: string): Promise<UserProfile> {
  return apiRequest<UserProfile>("/api/v1/auth/register", {
    method: "POST",
    body: { email, password },
  });
}

export function loginUser(email: string, password: string): Promise<TokenResponse> {
  return apiRequest<TokenResponse>("/api/v1/auth/login", {
    method: "POST",
    body: { email, password },
  });
}

export function getCurrentUser(token: string): Promise<UserProfile> {
  return apiRequest<UserProfile>("/api/v1/auth/me", {
    method: "GET",
    token,
  });
}

export function listApiKeys(token: string): Promise<ApiKeyItem[]> {
  return apiRequest<ApiKeyItem[]>("/api/v1/keys", {
    method: "GET",
    token,
  });
}

export function createApiKey(
  token: string,
  payload: CreateApiKeyPayload
): Promise<ApiKeyCreateResponse> {
  return apiRequest<ApiKeyCreateResponse>("/api/v1/keys", {
    method: "POST",
    token,
    body: payload,
  });
}

export function revokeApiKey(token: string, keyId: string): Promise<ApiKeyItem> {
  return apiRequest<ApiKeyItem>(`/api/v1/keys/${keyId}/revoke`, {
    method: "POST",
    token,
  });
}

export function getAnalyticsOverview(
  token: string,
  days = 30
): Promise<AnalyticsOverviewResponse> {
  return apiRequest<AnalyticsOverviewResponse>(`/api/v1/analytics/overview?days=${days}`, {
    method: "GET",
    token,
  });
}

export function getRecentRequests(
  token: string,
  options: { days?: number; limit?: number; offset?: number } = {}
): Promise<RecentRequestsResponse> {
  const days = options.days ?? 30;
  const limit = options.limit ?? 20;
  const offset = options.offset ?? 0;
  return apiRequest<RecentRequestsResponse>(
    `/api/v1/analytics/requests?limit=${limit}&offset=${offset}&days=${days}`,
    {
      method: "GET",
      token,
    }
  );
}

export function getQuotaStatus(token: string): Promise<QuotaStatusResponse> {
  return apiRequest<QuotaStatusResponse>("/api/v1/analytics/quota", {
    method: "GET",
    token,
  });
}

export type BudgetAlertScope = "daily_user" | "monthly_user";
export type BudgetAlertSeverity = "info" | "warning" | "critical";

export interface BudgetAlertItem {
  id: string;
  scope: BudgetAlertScope;
  period_key: string;
  threshold_pct: number;
  severity: BudgetAlertSeverity;
  spent_usd: string;
  limit_usd: string;
  acknowledged_at: string | null;
  created_at: string;
}

export interface BudgetAlertsResponse {
  items: BudgetAlertItem[];
}

export interface GetBudgetAlertsOptions {
  scope?: BudgetAlertScope;
  limit?: number;
}

export function getBudgetAlerts(
  token: string,
  options: GetBudgetAlertsOptions = {}
): Promise<BudgetAlertsResponse> {
  const params = new URLSearchParams();
  if (options.scope) {
    params.set("scope", options.scope);
  }
  if (typeof options.limit === "number") {
    params.set("limit", String(options.limit));
  }
  const query = params.toString();
  const path = query ? `/api/v1/analytics/alerts?${query}` : "/api/v1/analytics/alerts";
  return apiRequest<BudgetAlertsResponse>(path, {
    method: "GET",
    token,
  });
}

export function acknowledgeBudgetAlert(
  token: string,
  alertId: string
): Promise<BudgetAlertItem> {
  return apiRequest<BudgetAlertItem>(
    `/api/v1/analytics/alerts/${encodeURIComponent(alertId)}/acknowledge`,
    {
      method: "PATCH",
      token,
    }
  );
}

export interface OptimizationSavingsSummary {
  exact_cache_savings_usd: string;
  semantic_cache_savings_usd: string;
  semantic_cache_savings_estimated: boolean;
  routing_savings_usd: string;
  total_attributed_savings_usd: string;
  total_requests: number;
  attributed_requests: number;
  unattributed_requests: number;
  historical_unattributed_requests: number;
  missing_pricing_requests: number;
  savings_data_complete: boolean;
}

export interface OptimizationCachePerformance {
  total_requests: number;
  exact_cache_hits: number;
  semantic_cache_hits: number;
  exact_cache_hit_rate: number;
  semantic_cache_hit_rate: number;
  avg_cache_latency_ms: number | null;
  avg_provider_latency_ms: number | null;
}

export interface ProviderBreakdownItem {
  provider_name: string;
  total_requests: number;
  provider_requests: number;
  cache_hits: number;
  total_tokens: number;
  actual_cost_usd: string;
  avoided_cost_usd: string | null;
}

export interface OptimizationAnalyticsResponse {
  savings: OptimizationSavingsSummary;
  cache_performance: OptimizationCachePerformance;
  provider_breakdown: ProviderBreakdownItem[];
}

export function getOptimizationAnalytics(
  token: string,
  days = 30
): Promise<OptimizationAnalyticsResponse> {
  return apiRequest<OptimizationAnalyticsResponse>(
    `/api/v1/analytics/optimization?days=${encodeURIComponent(String(days))}`,
    {
      method: "GET",
      token,
    }
  );
}
