"use client";

import { useCallback, useSyncExternalStore } from "react";
import { useRouter } from "next/navigation";
import {
  ArrowLeft,
  Building2,
  Link2,
  Plug,
  ShieldCheck,
  SlidersHorizontal,
  UserRound,
} from "lucide-react";

import { RequireAuth } from "@/components/auth/RequireAuth";
import { useAuth } from "@/lib/auth";
import {
  IntegrationsProvider,
  useIntegrations,
} from "@/components/settings/integrations-context";
import ConnectedAccounts from "@/components/settings/ConnectedAccounts";
import DropboxSettings from "@/components/settings/DropboxSettings";
import GoogleDriveSettings from "@/components/settings/GoogleDriveSettings";
import PreferencesSettings from "@/components/settings/PreferencesSettings";
import ProfileSettings from "@/components/settings/ProfileSettings";
import SecuritySettings from "@/components/settings/SecuritySettings";
import WorkspaceSettings from "@/components/settings/WorkspaceSettings";
import { cn } from "@/lib/utils";

type SectionId =
  | "profile"
  | "preferences"
  | "workspace"
  | "integrations"
  | "accounts"
  | "security";

type SettingsSection = {
  id: SectionId;
  label: string;
  group: string;
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  description: string;
};

const SECTIONS: SettingsSection[] = [
  {
    id: "profile",
    label: "Profile",
    group: "General",
    icon: UserRound,
    title: "Profile",
    description:
      "How you appear in Genova, plus the details attached to your account.",
  },
  {
    id: "preferences",
    label: "Preferences",
    group: "General",
    icon: SlidersHorizontal,
    title: "Preferences",
    description: "Theme, reading size, and where the desk opens on this device.",
  },
  {
    id: "workspace",
    label: "Workspace",
    group: "Workspace",
    icon: Building2,
    title: "Workspace",
    description: "Your personal Genova desk and how access works today.",
  },
  {
    id: "integrations",
    label: "Integrations",
    group: "Connected services",
    icon: Link2,
    title: "Integrations",
    description: "Connect Google Drive or Dropbox and import folders.",
  },
  {
    id: "accounts",
    label: "Connected accounts",
    group: "Connected services",
    icon: Plug,
    title: "Connected accounts",
    description:
      "Review the Google Drive and Dropbox accounts linked to Genova.",
  },
  {
    id: "security",
    label: "Security & password",
    group: "Security",
    icon: ShieldCheck,
    title: "Security & password",
    description:
      "Change your password and review how this account is protected.",
  },
];

const SECTION_IDS = new Set<string>(SECTIONS.map((entry) => entry.id));

function sectionFromLocation(): SectionId {
  if (typeof window === "undefined") return "profile";
  const requested = new URLSearchParams(window.location.search).get("section");
  return requested && SECTION_IDS.has(requested)
    ? (requested as SectionId)
    : "profile";
}

const subscribeToLocation = (onChange: () => void) => {
  window.addEventListener("popstate", onChange);
  return () => window.removeEventListener("popstate", onChange);
};

function useSettingsSection(): SectionId {
  return useSyncExternalStore(
    subscribeToLocation,
    sectionFromLocation,
    () => "profile" as SectionId,
  );
}

function initials(username?: string) {
  if (!username) return "?";
  const parts = username.trim().split(/[\s._-]+/).filter(Boolean);
  if (parts.length >= 2) return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
  return username.slice(0, 2).toUpperCase();
}

function SettingsNav({
  section,
  onSelect,
}: {
  section: SectionId;
  onSelect: (id: SectionId) => void;
}) {
  const { summary } = useIntegrations();
  const { user } = useAuth();
  const groups = Array.from(new Set(SECTIONS.map((entry) => entry.group)));

  return (
    <div className="flex h-[calc(100dvh-7.5rem)] flex-col">
      <nav aria-label="Settings sections" className="min-h-0 flex-1 space-y-5 overflow-y-auto pr-1">
        {groups.map((group) => (
          <div key={group}>
            <p className="mb-1.5 px-2.5 text-[11px] font-medium tracking-[0.06em] text-[var(--gd-faint)] uppercase">
              {group}
            </p>
            <ul className="space-y-0.5">
              {SECTIONS.filter((entry) => entry.group === group).map((entry) => {
                const Icon = entry.icon;
                const active = entry.id === section;
                return (
                  <li key={entry.id}>
                    <button
                      type="button"
                      onClick={() => onSelect(entry.id)}
                      aria-current={active ? "page" : undefined}
                      className={cn(
                        "group flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-[13px] transition-colors duration-150",
                        active
                          ? "bg-[var(--gd-surface)] font-medium text-[var(--gd-text)] shadow-[var(--gd-shadow)] ring-1 ring-[var(--gd-border)]"
                          : "text-[var(--gd-muted)] hover:bg-[color-mix(in_oklab,var(--gd-raised)_85%,transparent)] hover:text-[var(--gd-text)]",
                      )}
                    >
                      <Icon
                        className={cn(
                          "h-4 w-4 shrink-0 transition-colors",
                          active
                            ? "text-[var(--gd-accent)]"
                            : "text-[var(--gd-faint)] group-hover:text-[var(--gd-muted)]",
                        )}
                      />
                      <span className="min-w-0 flex-1 truncate">
                        {entry.label}
                      </span>
                      {entry.id === "integrations" && summary.totalSources > 0 ? (
                        <span
                          className={cn(
                            "rounded-full px-1.5 py-0.5 text-[10px] font-medium tabular-nums",
                            active
                              ? "bg-[var(--gd-raised)] text-[var(--gd-muted)]"
                              : "bg-[var(--gd-raised)] text-[var(--gd-faint)]",
                          )}
                        >
                          {summary.totalSources}
                        </span>
                      ) : null}
                      {entry.id === "integrations" &&
                      summary.needsAttention > 0 ? (
                        <span
                          className="h-1.5 w-1.5 rounded-full bg-[var(--gd-negative)]"
                          aria-label="Sync issues"
                        />
                      ) : null}
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </nav>

      {user ? (
        <div className="mt-4 shrink-0 rounded-xl border border-[var(--gd-border)] bg-[var(--gd-surface)] p-3 shadow-[var(--gd-shadow)]">
          <div className="flex items-center gap-2.5">
            <div
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[var(--gd-accent-soft)] text-[11px] font-semibold text-[var(--gd-accent)]"
              aria-hidden
            >
              {initials(user.username)}
            </div>
            <div className="min-w-0">
              <p className="truncate text-[12px] font-medium text-[var(--gd-text)]">
                {user.username}
              </p>
              <p className="truncate text-[11px] text-[var(--gd-muted)]">
                {user.email}
              </p>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}

function SettingsContent() {
  const router = useRouter();
  const { user } = useAuth();
  const section = useSettingsSection();

  const selectSection = useCallback((id: SectionId) => {
    const url = new URL(window.location.href);
    url.searchParams.set("section", id);
    window.history.pushState({}, "", url);
    window.dispatchEvent(new PopStateEvent("popstate"));
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, []);

  const active = SECTIONS.find((entry) => entry.id === section) ?? SECTIONS[0];

  const renderSection = () => {
    switch (section) {
      case "profile":
        return <ProfileSettings />;
      case "preferences":
        return <PreferencesSettings />;
      case "workspace":
        return <WorkspaceSettings />;
      case "integrations":
        return (
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <GoogleDriveSettings />
            <DropboxSettings />
          </div>
        );
      case "accounts":
        return <ConnectedAccounts />;
      case "security":
        return <SecuritySettings />;
      default:
        return <ProfileSettings />;
    }
  };

  return (
    <div className="relative min-h-dvh overflow-x-hidden bg-[var(--gd-ground)] text-[var(--gd-text)]">
      <div
        className="pointer-events-none absolute inset-x-0 top-0 h-[280px] bg-[radial-gradient(900px_180px_at_20%_-10%,color-mix(in_oklab,var(--gd-accent)_14%,transparent),transparent_70%)]"
        aria-hidden
      />

      <header className="sticky top-0 z-30 border-b border-[var(--gd-border)] bg-[color-mix(in_oklab,var(--gd-ground)_88%,transparent)] backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-[1200px] items-center justify-between gap-3 px-4 md:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              className="flex items-center gap-2 rounded-lg px-1 py-1 transition-opacity hover:opacity-90"
              onClick={() => router.push("/dashboard")}
              aria-label="Back to workspace"
            >
              <span className="flex h-7 w-7 items-center justify-center rounded-md bg-[var(--gd-text)] text-[12px] font-semibold text-[var(--gd-ground)]">
                G
              </span>
              <span className="text-[14px] font-semibold tracking-tight">
                Genova
              </span>
            </button>
            <span className="text-[var(--gd-border)]" aria-hidden>
              /
            </span>
            <span className="text-[13px] text-[var(--gd-muted)]">Settings</span>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => router.push("/dashboard")}
              className="hidden items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[12px] font-medium text-[var(--gd-muted)] transition-colors hover:bg-[var(--gd-raised)] hover:text-[var(--gd-text)] sm:inline-flex"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Back to desk
            </button>
            {user ? (
              <div
                className="flex h-7 w-7 items-center justify-center rounded-full border border-[var(--gd-border)] bg-[var(--gd-surface)] text-[11px] font-semibold text-[var(--gd-text)] shadow-[var(--gd-shadow)]"
                title={`${user.username} · ${user.email}`}
                aria-label={`Signed in as ${user.username}`}
              >
                {initials(user.username)}
              </div>
            ) : null}
          </div>
        </div>
      </header>

      <div className="relative mx-auto flex max-w-[1200px] gap-8 px-4 py-7 md:px-6 md:py-10">
        <aside className="hidden w-[232px] shrink-0 lg:block">
          <div className="sticky top-[88px]">
            <SettingsNav section={section} onSelect={selectSection} />
          </div>
        </aside>

        <main className="min-w-0 flex-1 pb-16">
          <div className="mb-5 -mx-1 overflow-x-auto px-1 pb-1 lg:hidden">
            <div className="flex gap-1.5" role="tablist" aria-label="Settings">
              {SECTIONS.map((entry) => (
                <button
                  key={entry.id}
                  type="button"
                  role="tab"
                  aria-selected={entry.id === section}
                  onClick={() => selectSection(entry.id)}
                  className={cn(
                    "shrink-0 rounded-full border px-3 py-1.5 text-[12px] font-medium transition-colors",
                    entry.id === section
                      ? "border-[var(--gd-border)] bg-[var(--gd-surface)] text-[var(--gd-text)] shadow-[var(--gd-shadow)]"
                      : "border-transparent bg-[var(--gd-raised)] text-[var(--gd-muted)] hover:text-[var(--gd-text)]",
                  )}
                >
                  {entry.label}
                </button>
              ))}
            </div>
          </div>

          <div className="mb-7 max-w-[860px]">
            <p className="text-[11px] font-medium tracking-[0.06em] text-[var(--gd-faint)] uppercase">
              {active.group}
            </p>
            <h1 className="mt-1.5 text-[28px] leading-[1.15] font-semibold tracking-tight text-[var(--gd-text)]">
              {active.title}
            </h1>
            <p className="mt-2 max-w-2xl text-[14px] leading-relaxed text-[var(--gd-muted)]">
              {active.description}
            </p>
          </div>

          <div
            key={section}
            className="max-w-[860px] duration-200 animate-in fade-in-0 slide-in-from-bottom-1"
          >
            {renderSection()}
          </div>
        </main>
      </div>
    </div>
  );
}

export default function SettingsPage() {
  return (
    <RequireAuth>
      <IntegrationsProvider>
        <SettingsContent />
      </IntegrationsProvider>
    </RequireAuth>
  );
}
