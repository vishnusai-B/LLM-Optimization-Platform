import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  KeyRound,
  LayoutDashboard,
  Settings,
  Terminal,
  X,
  Zap,
} from "lucide-react";
import { Link } from "react-router-dom";
import type { LucideIcon } from "lucide-react";

export type NavSectionId =
  | "overview"
  | "playground"
  | "requests"
  | "cache"
  | "routing"
  | "cost"
  | "keys"
  | "settings";

interface NavItem {
  id: NavSectionId;
  label: string;
  icon: LucideIcon;
  implemented: boolean;
  to?: string;
}

const NAV_ITEMS: NavItem[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard, implemented: true, to: "/" },
  { id: "playground", label: "API Playground", icon: Terminal, implemented: false },
  { id: "requests", label: "Requests", icon: Activity, implemented: false },
  { id: "cache", label: "Cache Analytics", icon: Database, implemented: false },
  { id: "routing", label: "Model Routing", icon: Cpu, implemented: false },
  { id: "cost", label: "Cost Analytics", icon: BarChart3, implemented: false },
  { id: "keys", label: "API Keys", icon: KeyRound, implemented: true, to: "/keys" },
  { id: "settings", label: "Settings", icon: Settings, implemented: false },
];

interface SidebarProps {
  activeSection: NavSectionId;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export function Sidebar({ activeSection, mobileOpen, onCloseMobile }: SidebarProps) {
  const navContent = (
    <div className="flex h-full flex-col justify-between bg-surface px-3 py-4">
      <div>
        <div className="flex items-center justify-between px-2 pb-5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-accent/30 bg-accentSoft text-indigo-400">
              <Zap className="h-4 w-4" />
            </div>
            <div>
              <p className="text-sm font-semibold tracking-tight text-textPrimary">
                Cost Optimizer
              </p>
              <p className="text-[11px] text-textMuted">Phase 1 · Foundation</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onCloseMobile}
            className="rounded-md p-1 text-textSecondary hover:bg-elevated lg:hidden"
            aria-label="Close navigation"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = item.id === activeSection;
            const baseClass = `flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-xs font-medium transition-colors duration-150 ${
              isActive
                ? "border border-borderStrong bg-elevated text-textPrimary"
                : item.implemented
                  ? "text-textSecondary hover:bg-elevated/60 hover:text-textPrimary"
                  : "cursor-not-allowed text-textMuted/70"
            }`;
            const inner = (
              <>
                <span className="flex items-center gap-2.5">
                  <Icon className={`h-4 w-4 ${isActive ? "text-indigo-400" : ""}`} />
                  {item.label}
                </span>
                {!item.implemented && (
                  <span className="rounded border border-borderSubtle px-1.5 py-0.5 text-[10px] text-textMuted">
                    Soon
                  </span>
                )}
              </>
            );

            if (item.implemented && item.to) {
              return (
                <Link
                  key={item.id}
                  to={item.to}
                  onClick={onCloseMobile}
                  title={item.label}
                  className={baseClass}
                >
                  {inner}
                </Link>
              );
            }

            return (
              <button
                key={item.id}
                type="button"
                disabled={!item.implemented}
                title={item.implemented ? item.label : "Planned for a later phase"}
                className={baseClass}
              >
                {inner}
              </button>
            );
          })}
        </nav>
      </div>

      <div className="rounded-lg border border-borderSubtle bg-canvas/70 p-3">
        <p className="text-[11px] font-medium text-textSecondary">Workspace Status</p>
        <p className="mt-1 text-[11px] leading-relaxed text-textMuted">
          Design system &amp; shell active. Caching, routing, and live telemetry connect in Phase 2+.
        </p>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden w-64 shrink-0 border-r border-borderSubtle lg:block">
        {navContent}
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div className="fixed inset-0 bg-black/70" onClick={onCloseMobile} />
          <aside className="relative z-50 w-64 border-r border-borderSubtle">
            {navContent}
          </aside>
        </div>
      )}
    </>
  );
}
