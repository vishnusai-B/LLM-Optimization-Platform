import { useState, type ReactNode } from "react";
import { Header } from "./Header";
import { Sidebar, type NavSectionId } from "./Sidebar";

interface DashboardShellProps {
  activeSection: NavSectionId;
  title: string;
  subtitle: string;
  children: ReactNode;
}

export function DashboardShell({
  activeSection,
  title,
  subtitle,
  children,
}: DashboardShellProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <div className="flex min-h-screen bg-canvas text-textPrimary">
      <Sidebar
        activeSection={activeSection}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />
      <div className="flex min-w-0 flex-1 flex-col">
        <Header
          title={title}
          subtitle={subtitle}
          onOpenMobileNav={() => setMobileOpen(true)}
        />
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
          {children}
        </main>
      </div>
    </div>
  );
}
