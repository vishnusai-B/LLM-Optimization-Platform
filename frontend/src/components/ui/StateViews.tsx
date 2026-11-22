import { AlertCircle, Inbox } from "lucide-react";

export function LoadingState({ label = "Loading..." }: { label?: string }) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 rounded-xl border border-borderSubtle bg-surface py-12 text-center">
      <div className="h-5 w-5 animate-spin rounded-full border-2 border-borderStrong border-t-accent" />
      <p className="text-xs text-textSecondary">{label}</p>
    </div>
  );
}

export function EmptyState({
  title,
  description,
}: {
  title: string;
  description: string;
}) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-borderSubtle bg-surface px-6 py-12 text-center">
      <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-borderSubtle bg-elevated text-textMuted">
        <Inbox className="h-5 w-5" />
      </div>
      <p className="text-sm font-medium text-textPrimary">{title}</p>
      <p className="max-w-sm text-xs text-textSecondary">{description}</p>
    </div>
  );
}

export function ErrorState({ message }: { message: string }) {
  return (
    <div className="flex items-start gap-3 rounded-xl border border-danger/30 bg-danger/10 px-4 py-3 text-xs text-red-300">
      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-danger" />
      <span>{message}</span>
    </div>
  );
}
