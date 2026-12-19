import { useState } from "react";
import { Bell, Check, CheckCircle2, RefreshCw } from "lucide-react";

import type {
  BudgetAlertItem,
  BudgetAlertScope,
  BudgetAlertSeverity,
} from "../../api/client";
import { Badge } from "./Badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "./Card";
import { EmptyState, ErrorState, LoadingState } from "./StateViews";

interface BudgetAlertsCardProps {
  alerts: BudgetAlertItem[];
  isLoading: boolean;
  error: string | null;
  ackError: string | null;
  acknowledgingIds: ReadonlySet<string>;
  onAcknowledge: (alertId: string) => void;
  onRefresh: () => void;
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

function formatLocalTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleString(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

function formatScope(scope: BudgetAlertScope): string {
  return scope === "daily_user" ? "Daily" : "Monthly";
}

function getSeverityBadge(severity: BudgetAlertSeverity): {
  variant: "accent" | "warning" | "danger";
  label: string;
} {
  switch (severity) {
    case "critical":
      return { variant: "danger", label: "Critical" };
    case "warning":
      return { variant: "warning", label: "Warning" };
    case "info":
    default:
      return { variant: "accent", label: "Info" };
  }
}

export function BudgetAlertsCard({
  alerts,
  isLoading,
  error,
  ackError,
  acknowledgingIds,
  onAcknowledge,
  onRefresh,
}: BudgetAlertsCardProps) {
  const [showAcknowledged, setShowAcknowledged] = useState(false);

  const unacknowledgedAlerts = alerts.filter((alert) => alert.acknowledged_at === null);
  const acknowledgedAlerts = alerts.filter((alert) => alert.acknowledged_at !== null);
  const ready = !isLoading && !error;
  const visibleAlerts = showAcknowledged ? alerts : unacknowledgedAlerts;

  const hasCriticalUnacked = unacknowledgedAlerts.some(
    (alert) => alert.severity === "critical"
  );
  const hasWarningUnacked = unacknowledgedAlerts.some(
    (alert) => alert.severity === "warning"
  );

  const summaryBadgeVariant =
    unacknowledgedAlerts.length === 0
      ? alerts.length === 0
        ? "neutral"
        : "success"
      : hasCriticalUnacked
        ? "danger"
        : hasWarningUnacked
          ? "warning"
          : "accent";

  const summaryBadgeLabel =
    alerts.length === 0
      ? "No alerts"
      : unacknowledgedAlerts.length === 0
        ? "Recent alerts acknowledged"
        : `${unacknowledgedAlerts.length} unacknowledged`;

  return (
    <Card>
      <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <Bell className="h-4 w-4 text-textSecondary" aria-hidden="true" />
            <CardTitle>Budget Alerts</CardTitle>
            {ready && <Badge variant={summaryBadgeVariant}>{summaryBadgeLabel}</Badge>}
          </div>
          <CardDescription>
            Recent notifications when daily or monthly user spend reaches 50%, 80%, or 100%
            of its budget. Acknowledging a notification does not change a spending limit.
          </CardDescription>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {ready && acknowledgedAlerts.length > 0 && (
            <button
              type="button"
              aria-pressed={showAcknowledged}
              onClick={() => setShowAcknowledged((prev) => !prev)}
              className="inline-flex items-center rounded-md border border-borderSubtle bg-elevated px-2.5 py-1.5 text-xs font-medium text-textSecondary transition-colors hover:border-borderStrong hover:text-textPrimary"
            >
              {showAcknowledged
                ? "Hide acknowledged"
                : `Show acknowledged (${acknowledgedAlerts.length})`}
            </button>
          )}
          <button
            type="button"
            onClick={onRefresh}
            disabled={isLoading}
            aria-label="Refresh budget alerts"
            className="inline-flex items-center gap-1.5 rounded-md border border-borderSubtle bg-elevated px-2.5 py-1.5 text-xs font-medium text-textSecondary transition-colors hover:border-borderStrong hover:text-textPrimary disabled:cursor-not-allowed disabled:opacity-50"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            Refresh
          </button>
        </div>
      </CardHeader>

      <CardContent>
        {ackError && (
          <div
            role="alert"
            className="mb-3 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300"
          >
            {ackError}
          </div>
        )}

        {isLoading ? (
          <LoadingState label="Loading budget alerts…" />
        ) : error ? (
          <div className="space-y-3">
            <ErrorState message={error} />
            <div>
              <button
                type="button"
                onClick={onRefresh}
                className="inline-flex items-center gap-1.5 rounded-md border border-borderSubtle bg-elevated px-3 py-1.5 text-xs font-medium text-textPrimary transition-colors hover:border-borderStrong"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                Retry
              </button>
            </div>
          </div>
        ) : alerts.length === 0 ? (
          <EmptyState
            title="No budget alerts"
            description="No 50%, 80%, or 100% spend thresholds have been triggered yet."
          />
        ) : visibleAlerts.length === 0 ? (
          <div className="flex flex-col items-start justify-between gap-3 rounded-lg border border-borderSubtle bg-elevated/40 px-4 py-3 sm:flex-row sm:items-center">
            <div className="flex items-center gap-2.5">
              <CheckCircle2
                className="h-4 w-4 shrink-0 text-emerald-400"
                aria-hidden="true"
              />
              <div>
                <p className="text-sm font-medium text-textPrimary">
                  All recent budget alerts acknowledged
                </p>
                <p className="text-xs text-textSecondary">
                  {acknowledgedAlerts.length} historical{" "}
                  {acknowledgedAlerts.length === 1 ? "alert" : "alerts"} acknowledged.
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setShowAcknowledged(true)}
              className="inline-flex items-center rounded-md border border-borderSubtle bg-elevated px-2.5 py-1.5 text-xs font-medium text-textSecondary transition-colors hover:border-borderStrong hover:text-textPrimary"
            >
              View history
            </button>
          </div>
        ) : (
          <ul className="divide-y divide-borderSubtle rounded-lg border border-borderSubtle bg-elevated/30">
            {visibleAlerts.map((alert) => {
              const severityBadge = getSeverityBadge(alert.severity);
              const isAcknowledged = alert.acknowledged_at !== null;
              const isPending = acknowledgingIds.has(alert.id);

              return (
                <li
                  key={alert.id}
                  className="flex flex-col gap-3 px-4 py-3 sm:flex-row sm:items-center sm:justify-between"
                >
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-medium text-textPrimary">
                        {formatScope(alert.scope)} Budget ({alert.period_key})
                      </span>
                      <Badge variant={severityBadge.variant}>
                        {severityBadge.label} · {alert.threshold_pct}%
                      </Badge>
                      {isAcknowledged && (
                        <Badge variant="success">
                          <Check className="h-3 w-3" aria-hidden="true" />
                          Acknowledged
                        </Badge>
                      )}
                    </div>
                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-textSecondary">
                      <span className="font-mono tabular-nums">
                        Spend: <strong className="text-textPrimary">{formatUsd(alert.spent_usd)}</strong>{" "}
                        / {formatUsd(alert.limit_usd)}
                      </span>
                      <span>Triggered {formatLocalTimestamp(alert.created_at)}</span>
                      {alert.acknowledged_at && (
                        <span>
                          Acknowledged {formatLocalTimestamp(alert.acknowledged_at)}
                        </span>
                      )}
                    </div>
                  </div>

                  {!isAcknowledged && (
                    <div className="flex shrink-0 items-center">
                      <button
                        type="button"
                        onClick={() => onAcknowledge(alert.id)}
                        disabled={isPending}
                        className="inline-flex items-center gap-1.5 rounded-md border border-accent/40 bg-accentSoft px-3 py-1.5 text-xs font-medium text-indigo-200 transition-colors hover:bg-accent/25 disabled:cursor-not-allowed disabled:opacity-50"
                      >
                        {isPending ? "Acknowledging…" : "Acknowledge"}
                      </button>
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </CardContent>
    </Card>
  );
}
