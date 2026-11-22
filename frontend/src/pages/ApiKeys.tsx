import { useEffect, useRef, useState, type FormEvent } from "react";
import { AlertTriangle, Check, CheckCircle2, Copy, KeyRound, Plus, Trash2, X } from "lucide-react";
import {
  ApiError,
  createApiKey,
  getQuotaStatus,
  listApiKeys,
  revokeApiKey,
  type APIKeyQuotaItem,
  type ApiKeyCreateResponse,
  type ApiKeyItem,
  type QuotaStatusResponse,
} from "../api/client";
import { Badge } from "../components/ui/Badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "../components/ui/Card";
import { EmptyState, ErrorState, LoadingState } from "../components/ui/StateViews";
import { useAuth } from "../context/AuthContext";

const MAX_KEY_NAME_LENGTH = 120;

type KeyStatus = "Active" | "Revoked" | "Expired";

function getKeyStatus(key: ApiKeyItem): KeyStatus {
  if (!key.is_active || key.revoked_at !== null) {
    return "Revoked";
  }
  if (key.expires_at !== null && new Date(key.expires_at).getTime() <= Date.now()) {
    return "Expired";
  }
  return "Active";
}

function formatDate(value: string | null): string {
  if (!value) {
    return "Never";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "Invalid date";
  }
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function toApiKeyItem(created: ApiKeyCreateResponse): ApiKeyItem {
  const { api_key: _raw, ...item } = created;
  return item;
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

export function ApiKeys() {
  const { token } = useAuth();

  const [keys, setKeys] = useState<ApiKeyItem[]>([]);
  const [isLoadingList, setIsLoadingList] = useState(true);
  const [listError, setListError] = useState<string | null>(null);

  const [name, setName] = useState("");
  const [expiresAtInput, setExpiresAtInput] = useState("");
  const [isCreating, setIsCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  // Ephemeral state for one-time raw key display; never persisted.
  const [createdKey, setCreatedKey] = useState<ApiKeyCreateResponse | null>(null);
  const [copied, setCopied] = useState(false);
  const [clipboardNotice, setClipboardNotice] = useState<string | null>(null);
  const copyTimerRef = useRef<number | null>(null);

  const [confirmRevokeId, setConfirmRevokeId] = useState<string | null>(null);
  const [revokingId, setRevokingId] = useState<string | null>(null);
  const [revokeError, setRevokeError] = useState<string | null>(null);
  const [revokeSuccess, setRevokeSuccess] = useState<string | null>(null);

  const [quotaStatus, setQuotaStatus] = useState<QuotaStatusResponse | null>(null);
  const [quotaError, setQuotaError] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (!token) {
      setIsLoadingList(false);
      return;
    }

    let cancelled = false;
    setIsLoadingList(true);
    setListError(null);

    listApiKeys(token)
      .then((items) => {
        if (!cancelled) {
          setKeys(items);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setListError(
            err instanceof ApiError ? err.message : "Unable to load API keys. Please try again."
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoadingList(false);
        }
      });

    setQuotaError(null);
    getQuotaStatus(token)
      .then((data) => {
        if (!cancelled) {
          setQuotaStatus(data);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setQuotaError(
            err instanceof ApiError
              ? err.message
              : "Unable to load daily quota status for API keys."
          );
        }
      });

    return () => {
      cancelled = true;
    };
  }, [token]);

  const handleCreate = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (isCreating || isLoadingList || !token) {
      return;
    }

    const trimmedName = name.trim();
    if (!trimmedName) {
      setCreateError("API key name is required.");
      return;
    }
    if (trimmedName.length > MAX_KEY_NAME_LENGTH) {
      setCreateError(`API key name must be at most ${MAX_KEY_NAME_LENGTH} characters.`);
      return;
    }

    let expiresAtIso: string | null = null;
    if (expiresAtInput) {
      const parsed = new Date(expiresAtInput);
      if (Number.isNaN(parsed.getTime())) {
        setCreateError("Please enter a valid expiration date and time.");
        return;
      }
      if (parsed.getTime() <= Date.now()) {
        setCreateError("Expiration date and time must be in the future.");
        return;
      }
      expiresAtIso = parsed.toISOString();
    }

    setCreateError(null);
    setRevokeSuccess(null);
    setIsCreating(true);

    try {
      const created = await createApiKey(token, {
        name: trimmedName,
        expires_at: expiresAtIso,
      });
      setCreatedKey(created);
      setCopied(false);
      setClipboardNotice(null);
      setKeys((prev) => [toApiKeyItem(created), ...prev]);
      setName("");
      setExpiresAtInput("");
      getQuotaStatus(token)
        .then((data) => {
          setQuotaStatus(data);
          setQuotaError(null);
        })
        .catch(() => {
          // Non-blocking: key creation succeeded even if quota refresh failed.
        });
    } catch (err) {
      setCreateError(
        err instanceof ApiError ? err.message : "Unable to create API key. Please try again."
      );
    } finally {
      setIsCreating(false);
    }
  };

  const handleCopyCreatedKey = async () => {
    if (!createdKey) {
      return;
    }
    setClipboardNotice(null);

    if (!navigator.clipboard?.writeText) {
      setClipboardNotice("Clipboard access is unavailable. Please select and copy the key manually.");
      return;
    }

    try {
      await navigator.clipboard.writeText(createdKey.api_key);
      setCopied(true);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopied(false);
      }, 2000);
    } catch {
      setClipboardNotice("Clipboard access was blocked. Please select and copy the key manually.");
    }
  };

  const handleDismissCreatedKey = () => {
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = null;
    }
    setCreatedKey(null);
    setCopied(false);
    setClipboardNotice(null);
  };

  const handleRevoke = async (key: ApiKeyItem) => {
    if (!token || revokingId !== null) {
      return;
    }

    setRevokeError(null);
    setRevokeSuccess(null);
    setRevokingId(key.id);

    try {
      const updated = await revokeApiKey(token, key.id);
      setKeys((prev) => prev.map((item) => (item.id === updated.id ? updated : item)));
      setConfirmRevokeId(null);
      setRevokeSuccess(`API key "${updated.name}" has been revoked.`);
      getQuotaStatus(token)
        .then((data) => {
          setQuotaStatus(data);
          setQuotaError(null);
        })
        .catch(() => {
          // Non-blocking: key revocation succeeded even if quota refresh failed.
        });
    } catch (err) {
      setRevokeError(
        err instanceof ApiError ? err.message : "Unable to revoke API key. Please try again."
      );
    } finally {
      setRevokingId(null);
    }
  };

  return (
    <div className="space-y-6">
      {createdKey && (
        <Card className="border-amber-500/40 bg-amber-500/10">
          <CardHeader className="border-amber-500/20">
            <div className="flex items-center gap-2.5">
              <AlertTriangle className="h-4 w-4 shrink-0 text-amber-300" />
              <div>
                <CardTitle className="text-amber-200">
                  Save your new API key now
                </CardTitle>
                <CardDescription className="text-amber-200/80">
                  For your security, this key will not be shown again after you dismiss this banner or leave the page.
                </CardDescription>
              </div>
            </div>
            <button
              type="button"
              onClick={handleDismissCreatedKey}
              className="rounded-lg border border-amber-500/30 p-1.5 text-amber-200 transition-colors hover:bg-amber-500/20"
              aria-label="Dismiss API key banner"
            >
              <X className="h-4 w-4" />
            </button>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
              <code className="flex-1 select-all break-all rounded-lg border border-amber-500/30 bg-canvas px-3 py-2 font-mono text-xs text-textPrimary">
                {createdKey.api_key}
              </code>
              <div className="flex shrink-0 items-center gap-2">
                <button
                  type="button"
                  onClick={handleCopyCreatedKey}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-surface px-3 py-2 text-xs font-medium text-textPrimary transition-colors hover:border-borderStrong hover:bg-elevated"
                >
                  {copied ? (
                    <>
                      <Check className="h-3.5 w-3.5 text-emerald-400" />
                      <span>Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3.5 w-3.5" />
                      <span>Copy</span>
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={handleDismissCreatedKey}
                  className="rounded-lg border border-borderSubtle bg-surface px-3 py-2 text-xs font-medium text-textSecondary transition-colors hover:text-textPrimary"
                >
                  Dismiss
                </button>
              </div>
            </div>
            {clipboardNotice && (
              <p className="text-xs text-amber-200">{clipboardNotice}</p>
            )}
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader className="flex-col items-start gap-1">
          <CardTitle>Create API Key</CardTitle>
          <CardDescription>
            Generate a key to authenticate requests to <code className="text-textPrimary">/v1/chat/completions</code>.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {createError && <ErrorState message={createError} />}

          <form onSubmit={handleCreate} className="grid gap-4 sm:grid-cols-12 sm:items-end" noValidate>
            <div className="space-y-1.5 sm:col-span-5">
              <label htmlFor="api-key-name" className="block text-xs font-medium text-textSecondary">
                Key name
              </label>
              <input
                id="api-key-name"
                type="text"
                required
                maxLength={MAX_KEY_NAME_LENGTH}
                disabled={isCreating || isLoadingList}
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. Production Backend"
                className="w-full rounded-lg border border-borderSubtle bg-canvas px-3 py-2 text-sm text-textPrimary placeholder:text-textMuted focus:border-accent focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
              />
            </div>

            <div className="space-y-1.5 sm:col-span-5">
              <label htmlFor="api-key-expires" className="block text-xs font-medium text-textSecondary">
                Expiration (optional)
              </label>
              <input
                id="api-key-expires"
                type="datetime-local"
                disabled={isCreating || isLoadingList}
                value={expiresAtInput}
                onChange={(e) => setExpiresAtInput(e.target.value)}
                className="w-full rounded-lg border border-borderSubtle bg-canvas px-3 py-2 text-sm text-textPrimary focus:border-accent focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
              />
            </div>

            <div className="sm:col-span-2">
              <button
                type="submit"
                disabled={isCreating || isLoadingList}
                className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-60"
              >
                <Plus className="h-4 w-4" />
                <span>{isCreating ? "Creating..." : "Create"}</span>
              </button>
            </div>
          </form>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <div className="flex items-center gap-2">
            <KeyRound className="h-4 w-4 text-indigo-400" />
            <div>
              <CardTitle>Your API Keys</CardTitle>
              <CardDescription>
                Only non-secret key prefixes are stored and displayed after creation.
              </CardDescription>
            </div>
          </div>
          <div className="flex items-center gap-2">
            {quotaStatus ? (
              !quotaStatus.quota_enabled ? (
                <Badge variant="neutral">Quotas Disabled</Badge>
              ) : quotaStatus.daily_api_key_limit_usd !== null ? (
                <Badge variant="accent">
                  Daily Limit: {formatUsd(quotaStatus.daily_api_key_limit_usd)}
                </Badge>
              ) : (
                <Badge variant="neutral">Unlimited</Badge>
              )
            ) : null}
            <Badge variant="neutral">{keys.length} total</Badge>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          {quotaError && (
            <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/25 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              <span>Daily quota status unavailable: {quotaError}</span>
            </div>
          )}
          {revokeError && <ErrorState message={revokeError} />}

          {revokeSuccess && (
            <div className="flex items-start gap-3 rounded-xl border border-emerald-500/25 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-300">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
              <span>{revokeSuccess}</span>
            </div>
          )}

          {isLoadingList ? (
            <LoadingState label="Loading API keys..." />
          ) : listError ? (
            <ErrorState message={listError} />
          ) : keys.length === 0 ? (
            <EmptyState
              title="No API keys yet"
              description="Create your first API key above to start authenticating LLM proxy requests."
            />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-borderSubtle text-textSecondary">
                    <th className="py-2.5 pr-4 font-medium">Name</th>
                    <th className="py-2.5 pr-4 font-medium">Prefix</th>
                    <th className="py-2.5 pr-4 font-medium">Status</th>
                    <th className="py-2.5 pr-4 font-medium">Daily Quota (UTC)</th>
                    <th className="py-2.5 pr-4 font-medium">Created</th>
                    <th className="py-2.5 pr-4 font-medium">Last Used</th>
                    <th className="py-2.5 pr-4 font-medium">Expires</th>
                    <th className="py-2.5 text-right font-medium">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-borderSubtle">
                  {(() => {
                    const quotaById = new Map<string, APIKeyQuotaItem>(
                      (quotaStatus?.api_keys ?? []).map((item) => [item.id, item])
                    );
                    return keys.map((key) => {
                      const status = getKeyStatus(key);
                      const isConfirming = confirmRevokeId === key.id;
                      const isRevoking = revokingId === key.id;
                      const isAnyRevoking = revokingId !== null;
                      const quotaItem = status === "Active" ? quotaById.get(key.id) : undefined;
                      const limitNum = parseUsd(quotaStatus?.daily_api_key_limit_usd);
                      const spentNum = Math.max(0, parseUsd(quotaItem?.daily_spent_usd) ?? 0);
                      const hasConfiguredLimit =
                        Boolean(quotaStatus?.quota_enabled) && limitNum !== null;
                      const pct =
                        hasConfiguredLimit && limitNum !== null && limitNum > 0
                          ? Math.min(100, Math.max(0, (spentNum / limitNum) * 100))
                          : hasConfiguredLimit && limitNum === 0 && spentNum > 0
                            ? 100
                            : 0;
                      const barColor =
                        pct >= 100 ? "bg-danger" : pct >= 80 ? "bg-amber-400" : "bg-accent";

                      return (
                        <tr key={key.id} className="text-textPrimary">
                          <td className="py-3 pr-4 font-medium">{key.name}</td>
                          <td className="py-3 pr-4">
                            <code className="rounded border border-borderSubtle bg-canvas px-1.5 py-0.5 font-mono text-[11px] text-textSecondary">
                              {key.key_prefix}...
                            </code>
                          </td>
                          <td className="py-3 pr-4">
                            <Badge
                              variant={
                                status === "Active"
                                  ? "success"
                                  : status === "Expired"
                                    ? "warning"
                                    : "neutral"
                              }
                            >
                              {status}
                            </Badge>
                          </td>
                          <td className="py-3 pr-4">
                            {status !== "Active" || !quotaItem || !quotaStatus ? (
                              <span className="text-[11px] text-textMuted">—</span>
                            ) : !quotaStatus.quota_enabled ? (
                              <span className="text-[11px] text-textSecondary">Disabled</span>
                            ) : quotaStatus.daily_api_key_limit_usd === null ? (
                              <div className="space-y-0.5 text-[11px]">
                                <span className="font-mono text-textPrimary tabular-nums">
                                  {formatUsd(quotaItem.daily_spent_usd)}
                                </span>{" "}
                                <span className="text-textMuted">· Unlimited</span>
                              </div>
                            ) : (
                              <div className="min-w-[140px] space-y-1 text-[11px]">
                                <div className="flex items-center justify-between gap-2 font-mono tabular-nums">
                                  <span className="text-textPrimary">
                                    {formatUsd(quotaItem.daily_spent_usd)} /{" "}
                                    {formatUsd(quotaStatus.daily_api_key_limit_usd)}
                                  </span>
                                  <span className="text-textMuted">
                                    {formatUsd(quotaItem.daily_remaining_usd ?? "0")} left
                                  </span>
                                </div>
                                <div className="h-1 w-full overflow-hidden rounded-full bg-surface">
                                  <div
                                    className={`h-full rounded-full ${barColor}`}
                                    style={{ width: `${pct}%` }}
                                  />
                                </div>
                              </div>
                            )}
                          </td>
                          <td className="py-3 pr-4 tabular-nums text-textSecondary">
                            {formatDate(key.created_at)}
                          </td>
                          <td className="py-3 pr-4 tabular-nums text-textSecondary">
                            {formatDate(key.last_used_at)}
                          </td>
                          <td className="py-3 pr-4 tabular-nums text-textSecondary">
                            {formatDate(key.expires_at)}
                          </td>
                          <td className="py-3 text-right">
                            {status === "Active" ? (
                              isConfirming ? (
                                <div className="inline-flex items-center justify-end gap-1.5">
                                  <button
                                    type="button"
                                    disabled={isAnyRevoking}
                                    onClick={() => handleRevoke(key)}
                                    className="rounded-md border border-danger/40 bg-danger/15 px-2.5 py-1 text-[11px] font-medium text-red-300 transition-colors hover:bg-danger/25 disabled:cursor-not-allowed disabled:opacity-60"
                                  >
                                    {isRevoking ? "Revoking..." : "Confirm"}
                                  </button>
                                  <button
                                    type="button"
                                    disabled={isAnyRevoking}
                                    onClick={() => setConfirmRevokeId(null)}
                                    className="rounded-md border border-borderSubtle bg-surface px-2.5 py-1 text-[11px] font-medium text-textSecondary hover:text-textPrimary disabled:cursor-not-allowed disabled:opacity-60"
                                  >
                                    Cancel
                                  </button>
                                </div>
                              ) : (
                                <button
                                  type="button"
                                  disabled={isAnyRevoking}
                                  onClick={() => {
                                    setRevokeError(null);
                                    setConfirmRevokeId(key.id);
                                  }}
                                  className="inline-flex items-center gap-1 rounded-md border border-borderSubtle bg-surface px-2.5 py-1 text-[11px] font-medium text-textSecondary transition-colors hover:border-danger/40 hover:text-red-300 disabled:cursor-not-allowed disabled:opacity-60"
                                >
                                  <Trash2 className="h-3 w-3" />
                                  <span>Revoke</span>
                                </button>
                              )
                            ) : (
                              <span className="text-[11px] text-textMuted">—</span>
                            )}
                          </td>
                        </tr>
                      );
                    });
                  })()}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
