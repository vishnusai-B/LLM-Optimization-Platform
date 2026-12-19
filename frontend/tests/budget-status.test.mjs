import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

// Exercise the same React components mounted by the Overview route, using only local fixtures.
let vite, QuotaStatusCard, BudgetAlertsCard;
before(async () => {
  vite = await createServer({ server: { middlewareMode: true, hmr: false, watch: null }, appType: "custom" });
  ({ QuotaStatusCard } = await vite.ssrLoadModule("/src/components/ui/QuotaStatusCard.tsx"));
  ({ BudgetAlertsCard } = await vite.ssrLoadModule("/src/components/ui/BudgetAlertsCard.tsx"));
});
after(async () => { await vite?.close(); });

const daily = { limit_usd: null, spent_usd: "0", remaining_usd: null, resets_at: "2026-12-19T00:00:00Z" };
const quota = { quota_enabled: true, currency: "USD", daily_user: daily, monthly_user: daily, daily_api_key_limit_usd: null, api_keys: [] };
const renderQuota = (changes) => renderToStaticMarkup(createElement(QuotaStatusCard, {
  quota: { ...quota, ...changes }, isLoading: false, error: null,
}));
const alert = {
  id: "fixture", scope: "daily_user", period_key: "2026-12-18", threshold_pct: 80, severity: "warning",
  spent_usd: "0.8", limit_usd: "1", created_at: "2026-12-18T10:00:00Z", acknowledged_at: null,
};
const renderAlerts = (props = {}) => renderToStaticMarkup(createElement(BudgetAlertsCard, {
  alerts: [], isLoading: false, error: null, ackError: null, acknowledgingIds: new Set(),
  onAcknowledge() {}, onRefresh() {}, ...props,
}));

test("a per-key cap is enforced even without user caps or active keys", () => {
  const html = renderQuota({ daily_api_key_limit_usd: "2" });
  assert.match(html, /API key limit enforced/);
  assert.match(html, /Daily limit per API key: \$2\.00/);
  assert.match(html, /No active API keys/);
});
test("no caps and disabled quotas stay distinct", () => {
  assert.match(renderQuota({}), />Unlimited</);
  assert.doesNotMatch(renderQuota({}), /enforced/i);
  assert.match(renderQuota({ quota_enabled: false }), /Quotas Disabled/);
});
test("zero does not imply headroom, and near-full never rounds up to 100%", () => {
  assert.match(renderQuota({ daily_user: { ...daily, limit_usd: "0", remaining_usd: "0" } }), /Zero budget/);
  const nearFull = renderQuota({ daily_user: { ...daily, limit_usd: "1", spent_usd: "0.999", remaining_usd: "0.001" } });
  assert.match(nearFull, /99% used/);
  assert.doesNotMatch(nearFull, /100% used|Limit reached/);
  assert.match(renderQuota({ daily_user: { ...daily, limit_usd: "1", spent_usd: "1", remaining_usd: "0" } }), /Limit reached/);
});
test("loading or failed alerts never claim to be empty or show stale results", () => {
  for (const props of [{ isLoading: true }, { error: "Unavailable" }]) {
    for (const alerts of [[], [alert]]) {
      const html = renderAlerts({ ...props, alerts });
      assert.match(html, props.isLoading ? /Loading budget alerts/ : /Unavailable/);
      assert.doesNotMatch(html, /No alerts|No budget alerts|unacknowledged|Daily Budget/);
    }
  }
});
test("distinguish loaded empty, outstanding and acknowledged recent alerts", () => {
  assert.match(renderAlerts(), /No budget alerts/);
  assert.match(renderAlerts({ alerts: [alert] }), /1 unacknowledged/);
  const acknowledged = renderAlerts({ alerts: [{ ...alert, acknowledged_at: alert.created_at }] });
  assert.match(acknowledged, /All recent budget alerts acknowledged/);
  assert.match(acknowledged, /does not change a spending limit/);
  assert.doesNotMatch(acknowledged, /Resolved/);
});
