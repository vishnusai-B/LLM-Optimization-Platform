import { Cpu, Database, RefreshCw, Sparkles, TrendingDown } from "lucide-react";

import type { OptimizationSavingsSummary } from "../../api/client";
import { Badge } from "./Badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "./Card";
import { EmptyState, ErrorState, LoadingState } from "./StateViews";

interface SavingsBreakdownProps {
  savings: OptimizationSavingsSummary | null;
  isLoading: boolean;
  error: string | null;
  onRetry?: () => void;
}

function formatUsd(raw: string): string {
  const num = Number(raw);
  if (!Number.isFinite(num)) {
    return raw;
  }
  return num.toLocaleString(undefined, {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 2,
    maximumFractionDigits: Math.abs(num) > 0 && Math.abs(num) < 1 ? 4 : 2,
  });
}

export function SavingsBreakdown({
  savings,
  isLoading,
  error,
  onRetry,
}: SavingsBreakdownProps) {
  const coverageBadge = !savings
    ? null
    : savings.savings_data_complete
      ? { variant: "success" as const, label: "Complete coverage" }
      : { variant: "warning" as const, label: "Partial coverage" };

  return (
    <Card>
      <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <TrendingDown className="h-4 w-4 text-emerald-400" aria-hidden="true" />
            <CardTitle>Savings Breakdown</CardTitle>
            {coverageBadge && (
              <Badge variant={coverageBadge.variant}>{coverageBadge.label}</Badge>
            )}
          </div>
          <CardDescription>
            Separated exact cache, estimated semantic cache, and intelligent routing savings
            without double counting.
          </CardDescription>
        </div>

        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            disabled={isLoading}
            aria-label="Refresh savings breakdown"
            className="inline-flex items-center gap-1.5 rounded-md border border-borderSubtle bg-elevated px-2.5 py-1.5 text-xs font-medium text-textSecondary transition-colors hover:border-borderStrong hover:text-textPrimary disabled:cursor-not-allowed disabled:opacity-50"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            Refresh
          </button>
        )}
      </CardHeader>

      <CardContent>
        {isLoading && !savings ? (
          <LoadingState label="Loading savings breakdown..." />
        ) : error ? (
          <div className="space-y-3">
            <ErrorState message={error} />
            {onRetry && (
              <button
                type="button"
                onClick={onRetry}
                className="inline-flex items-center gap-1.5 rounded-md border border-borderSubtle bg-elevated px-3 py-1.5 text-xs font-medium text-textPrimary transition-colors hover:border-borderStrong"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                Retry
              </button>
            )}
          </div>
        ) : !savings || savings.total_requests === 0 ? (
          <EmptyState
            title="No attributed savings yet"
            description="Send requests through the proxy to measure exact cache, semantic cache, and routing savings."
          />
        ) : (
          <div className="space-y-4">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              <div className="rounded-lg border border-borderSubtle bg-elevated/40 p-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-medium text-textSecondary">
                    <Database className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                    Exact cache savings
                  </span>
                  <Badge variant="success">Exact</Badge>
                </div>
                <p className="mt-2 font-mono text-xl font-semibold tabular-nums text-textPrimary">
                  {formatUsd(savings.exact_cache_savings_usd)}
                </p>
                <p className="mt-1.5 text-xs text-textSecondary">
                  Avoided upstream model cost from Redis exact-match cache hits.
                </p>
              </div>

              <div className="rounded-lg border border-borderSubtle bg-elevated/40 p-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-medium text-textSecondary">
                    <Sparkles className="h-3.5 w-3.5 text-amber-300" aria-hidden="true" />
                    Semantic cache savings
                  </span>
                  <Badge variant="warning">
                    {savings.semantic_cache_savings_estimated ? "Estimated" : "Attributed"}
                  </Badge>
                </div>
                <p className="mt-2 font-mono text-xl font-semibold tabular-nums text-textPrimary">
                  {formatUsd(savings.semantic_cache_savings_usd)}
                </p>
                <p className="mt-1.5 text-xs text-textSecondary">
                  Estimated from the cached completion&apos;s tokens and model rate;
                  embedding-generation costs are not included.
                </p>
              </div>

              <div className="rounded-lg border border-borderSubtle bg-elevated/40 p-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-medium text-textSecondary">
                    <Cpu className="h-3.5 w-3.5 text-indigo-300" aria-hidden="true" />
                    Intelligent routing savings
                  </span>
                  <Badge variant="accent">Estimated</Badge>
                </div>
                <p className="mt-2 font-mono text-xl font-semibold tabular-nums text-textPrimary">
                  {formatUsd(savings.routing_savings_usd)}
                </p>
                <p className="mt-1.5 text-xs text-textSecondary">
                  Compares baseline model cost with the automatically selected model cost
                  for non-cached auto requests.
                </p>
              </div>
            </div>

            <div className="flex flex-col gap-2 rounded-lg border border-borderSubtle bg-elevated/30 px-4 py-3 text-xs text-textSecondary sm:flex-row sm:items-center sm:justify-between">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                <span>
                  Total attributed savings:{" "}
                  <strong className="font-mono tabular-nums text-textPrimary">
                    {formatUsd(savings.total_attributed_savings_usd)}
                  </strong>
                </span>
                <span className="tabular-nums">
                  Attribution coverage:{" "}
                  <strong className="text-textPrimary">
                    {savings.attributed_requests.toLocaleString()} /{" "}
                    {savings.total_requests.toLocaleString()}
                  </strong>{" "}
                  requests
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                <span className="tabular-nums">
                  Historical unattributed:{" "}
                  <strong className="text-textPrimary">
                    {savings.historical_unattributed_requests.toLocaleString()}
                  </strong>
                </span>
                <span className="tabular-nums">
                  Missing pricing:{" "}
                  <strong className="text-textPrimary">
                    {savings.missing_pricing_requests.toLocaleString()}
                  </strong>
                </span>
              </div>
            </div>

            {!savings.savings_data_complete && (
              <p className="text-xs text-textMuted">
                Historical requests with NULL attribution or unavailable model pricing are
                excluded from attributed totals rather than fabricated.
              </p>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
