import type { LucideIcon } from "lucide-react";
import { Badge } from "./Badge";
import { Card } from "./Card";

interface StatCardProps {
  label: string;
  value: string;
  sublabel: string;
  delta: string;
  icon: LucideIcon;
  isPlaceholder?: boolean;
}

export function StatCard({
  label,
  value,
  sublabel,
  delta,
  icon: Icon,
  isPlaceholder = true,
}: StatCardProps) {
  return (
    <Card className="p-5">
      <div className="flex items-start justify-between gap-2">
        <span className="text-xs font-medium text-textSecondary">{label}</span>
        <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-borderSubtle bg-elevated text-textSecondary">
          <Icon className="h-4 w-4" />
        </div>
      </div>

      <div className="mt-3 flex items-baseline justify-between gap-2">
        <span className="font-mono text-2xl font-semibold tracking-tight text-textPrimary tabular-nums">
          {value}
        </span>
        {isPlaceholder && <Badge variant="placeholder">Placeholder</Badge>}
      </div>

      <div className="mt-2 flex items-center justify-between text-xs text-textMuted">
        <span>{sublabel}</span>
        <span className="font-mono text-[11px] text-textSecondary">{delta}</span>
      </div>
    </Card>
  );
}
