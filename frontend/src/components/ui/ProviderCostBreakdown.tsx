import { Layers, RefreshCw } from "lucide-react";

import type { ProviderBreakdownItem } from "../../api/client";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "./Card";
import { EmptyState, ErrorState, LoadingState } from "./StateViews";

interface ProviderCostBreakdownProps {
  providers: ProviderBreakdownItem[];
  isLoading: boolean;
  error: string | null;
  onRetry?: () => void;
}

function formatUsd(raw: string | null): string {
  if (raw === null) {
    return "Not available";
  }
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

export function ProviderCostBreakdown({
  providers,
  isLoading,
  error,
  onRetry,
}: ProviderCostBreakdownProps) {
  return (
    <Card>
      <CardHeader>
        <div>
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-textSecondary" aria-hidden="true" />
            <CardTitle>Provider Cost Comparison</CardTitle>
          </div>
          <CardDescription>
            Actual provider spend, upstream tokens (excluding cache hits), and avoided cost.
          </CardDescription>
        </div>
      </CardHeader>

      {isLoading && providers.length === 0 ? (
        <CardContent>
          <LoadingState label="Loading provider breakdown..." />
        </CardContent>
      ) : error ? (
        <CardContent>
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
        </CardContent>
      ) : providers.length === 0 ? (
        <CardContent>
          <EmptyState
            title="No provider activity yet"
            description="Provider-level request, token, and cost metrics will appear once requests are logged."
          />
        </CardContent>
      ) : (
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-borderSubtle text-left text-xs">
            <thead className="bg-elevated/50 text-textSecondary">
              <tr>
                <th scope="col" className="px-4 py-2.5 font-medium">
                  Provider
                </th>
                <th scope="col" className="px-4 py-2.5 text-right font-medium">
                  Total
                </th>
                <th scope="col" className="px-4 py-2.5 text-right font-medium">
                  Upstream
                </th>
                <th scope="col" className="px-4 py-2.5 text-right font-medium">
                  Cache Hits
                </th>
                <th scope="col" className="px-4 py-2.5 text-right font-medium">
                  Provider Tokens
                </th>
                <th scope="col" className="px-4 py-2.5 text-right font-medium">
                  Actual Cost
                </th>
                <th scope="col" className="px-4 py-2.5 text-right font-medium">
                  Avoided Cost
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-borderSubtle">
              {providers.map((item) => (
                <tr key={item.provider_name} className="hover:bg-elevated/30">
                  <td className="whitespace-nowrap px-4 py-2.5 font-medium text-textPrimary">
                    {item.provider_name}
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5 text-right font-mono tabular-nums text-textSecondary">
                    {item.total_requests.toLocaleString()}
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5 text-right font-mono tabular-nums text-textSecondary">
                    {item.provider_requests.toLocaleString()}
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5 text-right font-mono tabular-nums text-emerald-400">
                    {item.cache_hits.toLocaleString()}
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5 text-right font-mono tabular-nums text-textSecondary">
                    {item.total_tokens.toLocaleString()}
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5 text-right font-mono tabular-nums text-textPrimary">
                    {formatUsd(item.actual_cost_usd)}
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5 text-right font-mono tabular-nums text-textSecondary">
                    {formatUsd(item.avoided_cost_usd)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}
