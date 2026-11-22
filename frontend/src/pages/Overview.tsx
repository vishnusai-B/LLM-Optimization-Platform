import { useEffect, useState } from "react";
import {
  Activity,
  Database,
  DollarSign,
  RefreshCw,
  TrendingDown,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  acknowledgeBudgetAlert,
  ApiError,
  getAnalyticsOverview,
  getBudgetAlerts,
  getOptimizationAnalytics,
  getQuotaStatus,
  getRecentRequests,
  type AnalyticsOverviewResponse,
  type BudgetAlertItem,
  type OptimizationAnalyticsResponse,
  type QuotaStatusResponse,
  type RecentRequestItem,
  type RecentRequestsResponse,
} from "../api/client";
import { Badge } from "../components/ui/Badge";
import { BudgetAlertsCard } from "../components/ui/BudgetAlertsCard";
import { CachePerformance } from "../components/ui/CachePerformance";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "../components/ui/Card";
import { ProviderCostBreakdown } from "../components/ui/ProviderCostBreakdown";
import { QuotaStatusCard } from "../components/ui/QuotaStatusCard";
import { SavingsBreakdown } from "../components/ui/SavingsBreakdown";
import { StatCard } from "../components/ui/StatCard";
import { EmptyState, ErrorState, LoadingState } from "../components/ui/StateViews";
import { useAuth } from "../context/AuthContext";

type DateRangeDays = 1 | 7 | 30 | 90;

const DATE_RANGE_OPTIONS: readonly { label: string; value: DateRangeDays }[] = [
  { label: "1d", value: 1 },
  { label: "7d", value: 7 },
  { label: "30d", value: 30 },
  { label: "90d", value: 90 },
];

const PAGE_LIMIT = 20;

function parseDecimal(value: string | null | undefined): number | null {
  if (value === null || value === undefined) {
    return null;
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function formatUsd(value: string | null | undefined, fallback = "Unavailable"): string {
  const parsed = parseDecimal(value);
  if (parsed === null) {
    return fallback;
  }
  return parsed >= 1 ? `$${parsed.toFixed(2)}` : `$${parsed.toFixed(4)}`;
}

function formatSavingsPct(value: string | null | undefined): string {
  const parsed = parseDecimal(value);
  if (parsed === null) {
    return "Incomplete pricing";
  }
  return `${parsed.toFixed(1)}%`;
}

function formatTimestamp(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function cacheBadge(row: RecentRequestItem): { label: string; variant: "success" | "accent" | "neutral" } {
  if (!row.cache_hit) {
    return { label: "Miss", variant: "neutral" };
  }
  if (row.cache_type === "exact") {
    return { label: "Exact", variant: "success" };
  }
  if (row.cache_type === "semantic") {
    return { label: "Semantic", variant: "accent" };
  }
  return { label: "Hit", variant: "success" };
}

export function Overview() {
  const { token } = useAuth();

  const [days, setDays] = useState<DateRangeDays>(30);
  const [offset, setOffset] = useState(0);
  const [reloadNonce, setReloadNonce] = useState(0);

  const [overview, setOverview] = useState<AnalyticsOverviewResponse | null>(null);
  const [requestsPage, setRequestsPage] = useState<RecentRequestsResponse | null>(null);
  const [quota, setQuota] = useState<QuotaStatusResponse | null>(null);
  const [alerts, setAlerts] = useState<BudgetAlertItem[]>([]);
  const [optimization, setOptimization] = useState<OptimizationAnalyticsResponse | null>(
    null
  );
  const [isLoadingOverview, setIsLoadingOverview] = useState(true);
  const [isLoadingRequests, setIsLoadingRequests] = useState(true);
  const [isLoadingQuota, setIsLoadingQuota] = useState(true);
  const [isLoadingAlerts, setIsLoadingAlerts] = useState(true);
  const [isLoadingOptimization, setIsLoadingOptimization] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [quotaError, setQuotaError] = useState<string | null>(null);
  const [alertsError, setAlertsError] = useState<string | null>(null);
  const [optimizationError, setOptimizationError] = useState<string | null>(null);
  const [ackError, setAckError] = useState<string | null>(null);
  const [acknowledgingIds, setAcknowledgingIds] = useState<Set<string>>(() => new Set());
  const [alertsReloadNonce, setAlertsReloadNonce] = useState(0);
  const [optimizationReloadNonce, setOptimizationReloadNonce] = useState(0);

  useEffect(() => {
    if (!token) {
      setIsLoadingOverview(false);
      return;
    }

    let cancelled = false;
    setIsLoadingOverview(true);
    setOverview(null);
    setError(null);

    getAnalyticsOverview(token, days)
      .then((data) => {
        if (!cancelled) {
          setOverview(data);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err instanceof ApiError ? err.message : "Unable to load analytics overview."
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoadingOverview(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [token, days, reloadNonce]);

  useEffect(() => {
    if (!token) {
      setIsLoadingRequests(false);
      return;
    }

    let cancelled = false;
    setIsLoadingRequests(true);
    setError(null);

    getRecentRequests(token, { days, limit: PAGE_LIMIT, offset })
      .then((page) => {
        if (!cancelled) {
          setRequestsPage(page);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err instanceof ApiError ? err.message : "Unable to load recent requests."
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoadingRequests(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [token, days, offset, reloadNonce]);

  useEffect(() => {
    if (!token) {
      setIsLoadingQuota(false);
      return;
    }

    let cancelled = false;
    setIsLoadingQuota(true);
    setQuota(null);
    setQuotaError(null);

    getQuotaStatus(token)
      .then((data) => {
        if (!cancelled) {
          setQuota(data);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setQuotaError(
            err instanceof ApiError ? err.message : "Unable to load quota status."
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoadingQuota(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [token, reloadNonce]);

  useEffect(() => {
    if (!token) {
      setIsLoadingAlerts(false);
      return;
    }

    let cancelled = false;
    setIsLoadingAlerts(true);
    setAlertsError(null);

    getBudgetAlerts(token, { limit: 20 })
      .then((data) => {
        if (!cancelled) {
          setAlerts(data.items);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setAlertsError(
            err instanceof ApiError ? err.message : "Unable to load budget alerts."
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoadingAlerts(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [token, reloadNonce, alertsReloadNonce]);

  useEffect(() => {
    if (!token) {
      setIsLoadingOptimization(false);
      return;
    }

    let cancelled = false;
    setIsLoadingOptimization(true);
    setOptimizationError(null);

    getOptimizationAnalytics(token, days)
      .then((data) => {
        if (!cancelled) {
          setOptimization(data);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setOptimizationError(
            err instanceof ApiError
              ? err.message
              : "Unable to load optimization analytics."
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoadingOptimization(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [token, days, reloadNonce, optimizationReloadNonce]);

  const handleAcknowledgeAlert = async (alertId: string) => {
    if (!token || acknowledgingIds.has(alertId)) {
      return;
    }

    setAckError(null);
    setAcknowledgingIds((prev) => {
      const next = new Set(prev);
      next.add(alertId);
      return next;
    });

    try {
      const updated = await acknowledgeBudgetAlert(token, alertId);
      setAlerts((prev) =>
        prev.map((item) => (item.id === updated.id ? updated : item))
      );
    } catch (err) {
      setAckError(
        err instanceof ApiError ? err.message : "Unable to acknowledge budget alert."
      );
    } finally {
      setAcknowledgingIds((prev) => {
        const next = new Set(prev);
        next.delete(alertId);
        return next;
      });
    }
  };

  const handleDaysChange = (nextDays: DateRangeDays) => {
    if (nextDays === days) {
      return;
    }
    setOverview(null);
    setRequestsPage(null);
    setOffset(0);
    setDays(nextDays);
  };

  const handleRetry = () => {
    setReloadNonce((n) => n + 1);
  };

  const summary = overview?.summary;
  const totalRequests = requestsPage?.total ?? 0;
  const startRow = totalRequests === 0 ? 0 : offset + 1;
  const endRow = totalRequests === 0 ? 0 : Math.min(offset + PAGE_LIMIT, totalRequests);

  const dailyChartData = (overview?.daily_series ?? []).map((point) => ({
    date: point.date,
    actualUsd: parseDecimal(point.actual_cost_usd) ?? 0,
    savingsUsd: parseDecimal(point.estimated_savings_usd),
  }));

  const modelChartData = (overview?.model_breakdown ?? []).map((item) => ({
    model: item.model,
    providerRequests: item.provider_requests,
    cacheHits: item.cache_hits,
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="text-xs text-textSecondary">
            Live request, cache, token, and estimated cost telemetry for the last{" "}
            <span className="font-medium text-textPrimary">{days}</span>{" "}
            {days === 1 ? "day" : "days"}.
          </p>
        </div>

        <div className="flex items-center gap-1.5 rounded-lg border border-borderSubtle bg-surface p-1">
          {DATE_RANGE_OPTIONS.map((option) => {
            const active = option.value === days;
            return (
              <button
                key={option.value}
                type="button"
                onClick={() => handleDaysChange(option.value)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                  active
                    ? "bg-accent text-white"
                    : "text-textSecondary hover:bg-elevated hover:text-textPrimary"
                }`}
              >
                {option.label}
              </button>
            );
          })}
        </div>
      </div>

      {error && (
        <div className="space-y-3">
          <ErrorState message={error} />
          <div>
            <button
              type="button"
              onClick={handleRetry}
              className="inline-flex items-center gap-1.5 rounded-lg border border-borderSubtle bg-surface px-3 py-1.5 text-xs font-medium text-textPrimary transition-colors hover:border-borderStrong hover:bg-elevated"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>Retry</span>
            </button>
          </div>
        </div>
      )}

      <QuotaStatusCard quota={quota} isLoading={isLoadingQuota} error={quotaError} />

      <BudgetAlertsCard
        alerts={alerts}
        isLoading={isLoadingAlerts}
        error={alertsError}
        ackError={ackError}
        acknowledgingIds={acknowledgingIds}
        onAcknowledge={handleAcknowledgeAlert}
        onRefresh={() => setAlertsReloadNonce((n) => n + 1)}
      />

      {isLoadingOverview ? (
        <LoadingState label="Loading analytics overview..." />
      ) : !error && summary && summary.total_requests === 0 ? (
        <EmptyState
          title="No requests in this date range"
          description="Send authenticated requests to /v1/chat/completions to populate live cost, cache, and token telemetry."
        />
      ) : summary ? (
        <>
          <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard
              label="Actual Spend"
              value={formatUsd(summary.actual_cost_usd, "$0.0000")}
              sublabel={`${summary.provider_requests.toLocaleString()} provider · ${summary.total_tokens.toLocaleString()} tokens`}
              delta={`${summary.average_latency_ms.toFixed(0)}ms avg`}
              icon={DollarSign}
              isPlaceholder={false}
            />
            <StatCard
              label="Estimated Baseline"
              value={formatUsd(summary.estimated_baseline_cost_usd, "Unavailable")}
              sublabel={
                summary.estimated_baseline_cost_usd === null
                  ? "Incomplete pricing"
                  : "Unoptimized model ref"
              }
              delta={`${summary.total_requests.toLocaleString()} requests`}
              icon={Activity}
              isPlaceholder={false}
            />
            <StatCard
              label="Estimated Savings"
              value={formatUsd(summary.estimated_savings_usd, "Unavailable")}
              sublabel={
                summary.estimated_savings_usd === null
                  ? "Incomplete pricing"
                  : "Estimated vs. baseline"
              }
              delta={formatSavingsPct(summary.estimated_savings_percentage)}
              icon={TrendingDown}
              isPlaceholder={false}
            />
            <StatCard
              label="Cache Hit Rate"
              value={`${(summary.cache_hit_rate * 100).toFixed(1)}%`}
              sublabel={`${summary.exact_cache_hits.toLocaleString()} exact · ${summary.semantic_cache_hits.toLocaleString()} semantic`}
              delta={`${summary.cache_hits.toLocaleString()} / ${summary.total_requests.toLocaleString()} hits`}
              icon={Database}
              isPlaceholder={false}
            />
          </section>

          <section className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <Card className="lg:col-span-2">
              <CardHeader>
                <div>
                  <CardTitle>Daily Actual Spend &amp; Estimated Savings</CardTitle>
                  <CardDescription>
                    UTC daily breakdown (missing pricing periods remain unplotted)
                  </CardDescription>
                </div>
              </CardHeader>
              <CardContent>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart
                      data={dailyChartData}
                      margin={{ top: 8, right: 12, left: -8, bottom: 0 }}
                    >
                      <CartesianGrid
                        stroke="rgba(255,255,255,0.06)"
                        strokeDasharray="3 3"
                        vertical={false}
                      />
                      <XAxis
                        dataKey="date"
                        tick={{ fill: "#71717a", fontSize: 11 }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <YAxis
                        tick={{ fill: "#71717a", fontSize: 11 }}
                        axisLine={false}
                        tickLine={false}
                        tickFormatter={(v: number) => `$${v.toFixed(2)}`}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#18181d",
                          borderColor: "rgba(255,255,255,0.12)",
                          borderRadius: "8px",
                          fontSize: "12px",
                          color: "#fafafa",
                        }}
                        formatter={(value: number) => [`$${value.toFixed(4)}`, ""]}
                      />
                      <Area
                        type="monotone"
                        dataKey="actualUsd"
                        name="Actual Spend"
                        stroke="#6366f1"
                        fill="rgba(99,102,241,0.18)"
                        strokeWidth={2}
                      />
                      <Area
                        type="monotone"
                        dataKey="savingsUsd"
                        name="Estimated Savings"
                        stroke="#10b981"
                        fill="rgba(16,185,129,0.12)"
                        strokeWidth={1.75}
                        connectNulls={false}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <div>
                  <CardTitle>Model Breakdown</CardTitle>
                  <CardDescription>Provider requests vs. cache hits</CardDescription>
                </div>
              </CardHeader>
              <CardContent>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={modelChartData}
                      margin={{ top: 8, right: 8, left: -16, bottom: 0 }}
                    >
                      <CartesianGrid
                        stroke="rgba(255,255,255,0.06)"
                        strokeDasharray="3 3"
                        vertical={false}
                      />
                      <XAxis
                        dataKey="model"
                        tick={{ fill: "#71717a", fontSize: 11 }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <YAxis
                        allowDecimals={false}
                        tick={{ fill: "#71717a", fontSize: 11 }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#18181d",
                          borderColor: "rgba(255,255,255,0.12)",
                          borderRadius: "8px",
                          fontSize: "12px",
                          color: "#fafafa",
                        }}
                      />
                      <Bar
                        dataKey="providerRequests"
                        name="Provider Requests"
                        fill="#6366f1"
                        radius={[4, 4, 0, 0]}
                      />
                      <Bar
                        dataKey="cacheHits"
                        name="Cache Hits"
                        fill="#10b981"
                        radius={[4, 4, 0, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </section>

          <section className="space-y-4">
            <div>
              <h2 className="text-base font-semibold tracking-tight text-textPrimary">
                Optimization Insights
              </h2>
              <p className="text-xs text-textSecondary">
                Attributed cache and routing savings, cache latency, and provider cost
                comparison for the last {days} {days === 1 ? "day" : "days"}.
              </p>
            </div>

            <SavingsBreakdown
              savings={optimization?.savings ?? null}
              isLoading={isLoadingOptimization}
              error={optimizationError}
              onRetry={() => setOptimizationReloadNonce((n) => n + 1)}
            />

            <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
              <CachePerformance
                performance={optimization?.cache_performance ?? null}
                isLoading={isLoadingOptimization}
                error={optimizationError}
                onRetry={() => setOptimizationReloadNonce((n) => n + 1)}
              />
              <ProviderCostBreakdown
                providers={optimization?.provider_breakdown ?? []}
                isLoading={isLoadingOptimization}
                error={optimizationError}
                onRetry={() => setOptimizationReloadNonce((n) => n + 1)}
              />
            </div>
          </section>

          <Card>
            <CardHeader>
              <div>
                <CardTitle>Recent Requests</CardTitle>
                <CardDescription>
                  Authenticated request telemetry for the selected window
                </CardDescription>
              </div>
              <span className="text-xs text-textSecondary tabular-nums">
                Showing {startRow}–{endRow} of {totalRequests}
              </span>
            </CardHeader>

            {isLoadingRequests ? (
              <CardContent>
                <LoadingState label="Loading recent requests..." />
              </CardContent>
            ) : (requestsPage?.items ?? []).length === 0 ? (
              <CardContent>
                <EmptyState
                  title="No requests found"
                  description="No requests matched this page or date window."
                />
              </CardContent>
            ) : (
              <>
                <div className="overflow-x-auto">
                  <table className="min-w-full divide-y divide-borderSubtle text-left text-xs">
                    <thead className="bg-elevated/50 text-textMuted">
                      <tr>
                        <th className="px-5 py-3 font-medium">Created</th>
                        <th className="px-5 py-3 font-medium">Requested</th>
                        <th className="px-5 py-3 font-medium">Actual Model</th>
                        <th className="px-5 py-3 font-medium">Cache</th>
                        <th className="px-5 py-3 font-medium text-right">Status</th>
                        <th className="px-5 py-3 font-medium text-right">Input</th>
                        <th className="px-5 py-3 font-medium text-right">Output</th>
                        <th className="px-5 py-3 font-medium text-right">Latency</th>
                        <th className="px-5 py-3 font-medium text-right">Actual Cost</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-borderSubtle text-textSecondary">
                      {(requestsPage?.items ?? []).map((row) => {
                        const badge = cacheBadge(row);
                        return (
                          <tr
                            key={row.id}
                            className="transition-colors duration-100 hover:bg-elevated/40"
                          >
                            <td className="whitespace-nowrap px-5 py-3 text-textMuted">
                              {formatTimestamp(row.created_at)}
                            </td>
                            <td className="px-5 py-3 font-mono text-textPrimary">
                              <span className="inline-flex items-center gap-1.5">
                                <span>{row.model_requested}</span>
                                {row.model_requested.trim().toLowerCase() === "auto" &&
                                row.model_used !== null ? (
                                  <Badge variant="accent">Auto</Badge>
                                ) : null}
                              </span>
                            </td>
                            <td className="px-5 py-3 font-mono text-textPrimary">
                              {row.model_used ?? "—"}
                            </td>
                            <td className="px-5 py-3">
                              <Badge variant={badge.variant}>{badge.label}</Badge>
                            </td>
                            <td className="px-5 py-3 text-right font-mono tabular-nums">
                              {row.status_code}
                            </td>
                            <td className="px-5 py-3 text-right font-mono tabular-nums">
                              {row.input_tokens !== null ? row.input_tokens.toLocaleString() : "—"}
                            </td>
                            <td className="px-5 py-3 text-right font-mono tabular-nums">
                              {row.output_tokens !== null ? row.output_tokens.toLocaleString() : "—"}
                            </td>
                            <td className="px-5 py-3 text-right font-mono tabular-nums">
                              {row.latency_ms}ms
                            </td>
                            <td className="px-5 py-3 text-right font-mono tabular-nums text-textPrimary">
                              {row.actual_cost_usd !== null
                                ? formatUsd(row.actual_cost_usd, "—")
                                : "—"}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                <div className="flex items-center justify-between border-t border-borderSubtle px-5 py-3 text-xs">
                  <span className="text-textSecondary tabular-nums">
                    Showing {startRow}–{endRow} of {totalRequests}
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={offset === 0 || isLoadingRequests}
                      onClick={() => setOffset((prev) => Math.max(0, prev - PAGE_LIMIT))}
                      className="rounded-md border border-borderSubtle bg-surface px-3 py-1 font-medium text-textSecondary transition-colors hover:border-borderStrong hover:text-textPrimary disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      Previous
                    </button>
                    <button
                      type="button"
                      disabled={offset + PAGE_LIMIT >= totalRequests || isLoadingRequests}
                      onClick={() => setOffset((prev) => prev + PAGE_LIMIT)}
                      className="rounded-md border border-borderSubtle bg-surface px-3 py-1 font-medium text-textSecondary transition-colors hover:border-borderStrong hover:text-textPrimary disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      Next
                    </button>
                  </div>
                </div>
              </>
            )}
          </Card>
        </>
      ) : null}
    </div>
  );
}
