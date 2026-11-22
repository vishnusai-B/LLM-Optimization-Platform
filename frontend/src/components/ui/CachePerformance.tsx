import { Gauge, RefreshCw } from "lucide-react";

import type { OptimizationCachePerformance } from "../../api/client";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "./Card";
import { EmptyState, ErrorState, LoadingState } from "./StateViews";

interface CachePerformanceProps {
  performance: OptimizationCachePerformance | null;
  isLoading: boolean;
  error: string | null;
  onRetry?: () => void;
}

function formatLatencyMs(value: number | null): string {
  if (value === null || !Number.isFinite(value)) {
    return "Not available";
  }
  return `${value.toFixed(1)} ms`;
}

function formatRatePct(rate: number): string {
  if (!Number.isFinite(rate)) {
    return "0.0%";
  }
  return `${(rate * 100).toFixed(1)}%`;
}

export function CachePerformance({
  performance,
  isLoading,
  error,
  onRetry,
}: CachePerformanceProps) {
  return (
    <Card>
      <CardHeader>
        <div>
          <div className="flex items-center gap-2">
            <Gauge className="h-4 w-4 text-textSecondary" aria-hidden="true" />
            <CardTitle>Cache Performance</CardTitle>
          </div>
          <CardDescription>
            Exact vs. semantic cache hit rates and average response latency.
          </CardDescription>
        </div>
      </CardHeader>

      <CardContent>
        {isLoading && !performance ? (
          <LoadingState label="Loading cache performance..." />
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
        ) : !performance || performance.total_requests === 0 ? (
          <EmptyState
            title="No cache telemetry yet"
            description="Cache hit rates and latency comparisons will appear once requests are recorded."
          />
        ) : (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="rounded-lg border border-borderSubtle bg-elevated/40 p-3.5">
              <p className="text-xs text-textSecondary">Exact Cache</p>
              <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-textPrimary">
                {formatRatePct(performance.exact_cache_hit_rate)}
              </p>
              <p className="mt-0.5 text-xs text-textMuted tabular-nums">
                {performance.exact_cache_hits.toLocaleString()} /{" "}
                {performance.total_requests.toLocaleString()} hits
              </p>
            </div>

            <div className="rounded-lg border border-borderSubtle bg-elevated/40 p-3.5">
              <p className="text-xs text-textSecondary">Semantic Cache</p>
              <p className="mt-1 font-mono text-lg font-semibold tabular-nums text-textPrimary">
                {formatRatePct(performance.semantic_cache_hit_rate)}
              </p>
              <p className="mt-0.5 text-xs text-textMuted tabular-nums">
                {performance.semantic_cache_hits.toLocaleString()} /{" "}
                {performance.total_requests.toLocaleString()} hits
              </p>
            </div>

            <div className="rounded-lg border border-borderSubtle bg-elevated/40 p-3.5">
              <p className="text-xs text-textSecondary">Avg Cache Latency</p>
              <p className="mt-1 font-mono text-base font-semibold tabular-nums text-textPrimary">
                {formatLatencyMs(performance.avg_cache_latency_ms)}
              </p>
            </div>

            <div className="rounded-lg border border-borderSubtle bg-elevated/40 p-3.5">
              <p className="text-xs text-textSecondary">Avg Provider Latency</p>
              <p className="mt-1 font-mono text-base font-semibold tabular-nums text-textPrimary">
                {formatLatencyMs(performance.avg_provider_latency_ms)}
              </p>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
