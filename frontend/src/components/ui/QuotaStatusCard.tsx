import { ShieldCheck } from "lucide-react";
import type { QuotaStatusResponse, QuotaWindowStatus } from "../../api/client";
import { Badge } from "./Badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "./Card";
import { ErrorState, LoadingState } from "./StateViews";

interface QuotaStatusCardProps {
  quota: QuotaStatusResponse | null;
  isLoading: boolean;
  error: string | null;
}

function parseUsd(value: string | null | undefined): number | null {
  if (value === null || value === undefined) {
    return null;
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function formatUsd(value: string | null | undefined): string {
  const parsed = parseUsd(value);
  if (parsed === null) {
    return "Unlimited";
  }
  const nonNegative = Math.max(0, parsed);
  return nonNegative >= 1 ? `$${nonNegative.toFixed(2)}` : `$${nonNegative.toFixed(4)}`;
}

function formatResetTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function WindowQuotaPanel({
  title,
  windowStatus,
  quotaEnabled,
}: {
  title: string;
  windowStatus: QuotaWindowStatus;
  quotaEnabled: boolean;
}) {
  const limitNum = parseUsd(windowStatus.limit_usd);
  const spentNum = Math.max(0, parseUsd(windowStatus.spent_usd) ?? 0);
  const hasActiveLimit = quotaEnabled && limitNum !== null;
  const noSpendBudget = hasActiveLimit && limitNum === 0;
  const pct =
    hasActiveLimit && limitNum > 0
      ? Math.min(100, Math.max(0, (spentNum / limitNum) * 100))
      : 0;

  const barColor =
    pct >= 100 ? "bg-danger" : pct >= 80 ? "bg-amber-400" : "bg-accent";

  return (
    <div className="rounded-lg border border-borderSubtle bg-elevated/40 p-4">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-textPrimary">{title}</span>
        {!quotaEnabled ? (
          <Badge variant="neutral">Disabled</Badge>
        ) : windowStatus.limit_usd === null ? (
          <Badge variant="neutral">Unlimited</Badge>
        ) : noSpendBudget ? (
          <Badge variant="warning">Zero budget</Badge>
        ) : pct >= 100 ? (
          <Badge variant="danger">Limit reached</Badge>
        ) : (
          <Badge variant={pct >= 80 ? "warning" : "success"}>{Math.min(99, Math.round(pct))}% used</Badge>
        )}
      </div>

      <div className="mt-3 grid grid-cols-3 gap-2 text-xs">
        <div>
          <p className="text-textMuted">Committed Spend</p>
          <p className="mt-0.5 font-mono font-medium text-textPrimary tabular-nums">
            {formatUsd(windowStatus.spent_usd)}
          </p>
        </div>
        <div>
          <p className="text-textMuted">Limit</p>
          <p className="mt-0.5 font-mono font-medium text-textPrimary tabular-nums">
            {hasActiveLimit ? formatUsd(windowStatus.limit_usd) : "Unlimited"}
          </p>
        </div>
        <div>
          <p className="text-textMuted">Remaining</p>
          <p className="mt-0.5 font-mono font-medium text-textPrimary tabular-nums">
            {hasActiveLimit && windowStatus.remaining_usd !== null
              ? formatUsd(windowStatus.remaining_usd)
              : "Unlimited"}
          </p>
        </div>
      </div>

      {hasActiveLimit && !noSpendBudget ? (
        <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-surface">
          <div
            className={`h-full rounded-full transition-all duration-300 ${barColor}`}
            style={{ width: `${pct}%` }}
          />
        </div>
      ) : null}

      <p className="mt-2.5 text-[11px] text-textMuted">
        Resets {formatResetTime(windowStatus.resets_at)}
      </p>
    </div>
  );
}

export function QuotaStatusCard({ quota, isLoading, error }: QuotaStatusCardProps) {
  return (
    <Card>
      <CardHeader>
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-borderSubtle bg-elevated text-textSecondary">
            <ShieldCheck className="h-4 w-4" />
          </div>
          <div>
            <CardTitle>Spend Quotas</CardTitle>
            <CardDescription>
              Committed USD spend against configured budgets (excludes in-flight reservations)
            </CardDescription>
          </div>
        </div>

        {quota && !isLoading && !error ? (
          !quota.quota_enabled ? (
            <Badge variant="neutral">Quotas Disabled</Badge>
          ) : quota.daily_user.limit_usd === null && quota.monthly_user.limit_usd === null ? (
            quota.daily_api_key_limit_usd === null ? (
              <Badge variant="neutral">Unlimited</Badge>
            ) : (
              <Badge variant="accent">API key limit enforced</Badge>
            )
          ) : (
            <Badge variant="accent">Enforced</Badge>
          )
        ) : null}
      </CardHeader>

      <CardContent>
        {isLoading ? (
          <LoadingState label="Loading quota status..." />
        ) : error ? (
          <ErrorState message={error} />
        ) : quota ? (
          <div className="space-y-4">
            {!quota.quota_enabled ? (
              <p className="rounded-lg border border-borderSubtle bg-elevated/40 px-3.5 py-2.5 text-xs text-textSecondary">
                Spend quota enforcement is currently disabled. Committed spend is still tracked below.
              </p>
            ) : null}

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <WindowQuotaPanel
                title="Daily User Budget (UTC)"
                windowStatus={quota.daily_user}
                quotaEnabled={quota.quota_enabled}
              />
              <WindowQuotaPanel
                title="Monthly User Budget (UTC)"
                windowStatus={quota.monthly_user}
                quotaEnabled={quota.quota_enabled}
              />
            </div>

            {quota.quota_enabled &&
            quota.daily_api_key_limit_usd !== null ? (
              <div className="rounded-lg border border-borderSubtle bg-elevated/30 px-4 py-3">
                <p className="text-[11px] font-medium text-textSecondary">
                  Daily limit per API key: {formatUsd(quota.daily_api_key_limit_usd)}
                </p>
                <div className="mt-2 flex flex-wrap gap-3 text-xs">
                  {quota.api_keys.length === 0 && (
                    <p className="text-textMuted">No active API keys.</p>
                  )}
                  {quota.api_keys.map((item) => (
                    <div
                      key={item.id}
                      className="flex items-center gap-2 rounded-md border border-borderSubtle bg-surface px-2.5 py-1.5"
                    >
                      <span className="font-medium text-textPrimary">{item.name}</span>
                      <span className="font-mono text-[11px] text-textMuted">
                        {item.key_prefix}…
                      </span>
                      <span className="font-mono text-[11px] text-textSecondary tabular-nums">
                        {formatUsd(item.daily_spent_usd)} spent
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            ) : null}
          </div>
        ) : null}
      </CardContent>
    </Card>
  );
}
