import { LogOut, Menu } from "lucide-react";
import { useAuth } from "../../context/AuthContext";
import { Badge } from "../ui/Badge";

interface HeaderProps {
  title: string;
  subtitle: string;
  onOpenMobileNav: () => void;
}

export function Header({ title, subtitle, onOpenMobileNav }: HeaderProps) {
  const { logout } = useAuth();

  return (
    <header className="sticky top-0 z-20 flex h-16 items-center justify-between border-b border-borderSubtle bg-canvas/85 px-4 backdrop-blur-md sm:px-6">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileNav}
          className="rounded-lg border border-borderSubtle bg-surface p-2 text-textSecondary hover:text-textPrimary lg:hidden"
          aria-label="Open navigation"
        >
          <Menu className="h-4 w-4" />
        </button>
        <div>
          <h1 className="text-sm font-semibold tracking-tight text-textPrimary sm:text-base">
            {title}
          </h1>
          <p className="text-xs text-textSecondary">{subtitle}</p>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <Badge variant="accent">Live Telemetry</Badge>
        <button
          type="button"
          onClick={logout}
          className="inline-flex items-center gap-1.5 rounded-lg border border-borderSubtle bg-surface px-2.5 py-1.5 text-xs font-medium text-textSecondary transition-colors hover:border-borderStrong hover:text-textPrimary"
        >
          <LogOut className="h-3.5 w-3.5" />
          <span>Sign out</span>
        </button>
      </div>
    </header>
  );
}
