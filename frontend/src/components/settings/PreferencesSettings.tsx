"use client";

import { useSyncExternalStore } from "react";
import {
  FileText,
  LayoutDashboard,
  Monitor,
  Moon,
  Sun,
} from "lucide-react";
import { useTheme } from "next-themes";

import {
  SettingsCard,
  SettingsSkeleton,
  StatusPill,
} from "@/components/settings/settings-ui";
import {
  useSettingsStore,
  type DefaultLanding,
  type FontSize,
} from "@/store/settings-store";
import { cn } from "@/lib/utils";

const THEME_OPTIONS = [
  {
    id: "light",
    label: "Light",
    description: "Bright surfaces for daytime work.",
    icon: Sun,
  },
  {
    id: "dark",
    label: "Dark",
    description: "Low-light palette for long sessions.",
    icon: Moon,
  },
  {
    id: "system",
    label: "System",
    description: "Follow your operating system setting.",
    icon: Monitor,
  },
] as const;

const FONT_OPTIONS: { id: FontSize; label: string; className: string }[] = [
  { id: "small", label: "Small", className: "text-[12px]" },
  { id: "medium", label: "Medium", className: "text-[14px]" },
  { id: "large", label: "Large", className: "text-[16px]" },
];

const LANDING_OPTIONS: {
  id: DefaultLanding;
  label: string;
  description: string;
  icon: typeof LayoutDashboard;
}[] = [
  {
    id: "workspace",
    label: "Chat workspace",
    description: "Open the desk with chat and the document viewer.",
    icon: LayoutDashboard,
  },
  {
    id: "documents",
    label: "Documents library",
    description: "Start in your document list and uploads.",
    icon: FileText,
  },
];

export default function PreferencesSettings() {
  const { theme, setTheme } = useTheme();
  const fontSize = useSettingsStore((state) => state.fontSize);
  const setFontSize = useSettingsStore((state) => state.setFontSize);
  const defaultLanding = useSettingsStore((state) => state.defaultLanding);
  const setDefaultLanding = useSettingsStore((state) => state.setDefaultLanding);
  const mounted = useSyncExternalStore(
    () => () => {},
    () => true,
    () => false,
  );

  if (!mounted) {
    return (
      <SettingsCard title="Appearance" description="Loading your preferences…">
        <SettingsSkeleton rows={2} />
      </SettingsCard>
    );
  }

  return (
    <div className="space-y-4">
      <SettingsCard
        title="Appearance"
        description="Choose how Genova looks on this device. Saved in this browser."
      >
        <div
          className="grid grid-cols-1 gap-3 sm:grid-cols-3"
          role="radiogroup"
          aria-label="Theme"
        >
          {THEME_OPTIONS.map((option) => {
            const Icon = option.icon;
            const active = theme === option.id;
            return (
              <button
                key={option.id}
                type="button"
                role="radio"
                aria-checked={active}
                onClick={() => setTheme(option.id)}
                className={cn(
                  "flex flex-col items-start gap-2 rounded-xl border p-3.5 text-left transition duration-200",
                  active
                    ? "border-[var(--gd-accent)] bg-[var(--gd-accent-soft)] shadow-[0_0_0_1px_color-mix(in_oklab,var(--gd-accent)_20%,transparent)]"
                    : "border-[var(--gd-border)] bg-[var(--gd-ground)] hover:border-[color-mix(in_oklab,var(--gd-text)_18%,transparent)]",
                )}
              >
                <span
                  className={cn(
                    "flex h-8 w-8 items-center justify-center rounded-lg border",
                    active
                      ? "border-[color-mix(in_oklab,var(--gd-accent)_30%,transparent)] text-[var(--gd-accent)]"
                      : "border-[var(--gd-border)] text-[var(--gd-muted)]",
                  )}
                  aria-hidden
                >
                  <Icon className="h-4 w-4" />
                </span>
                <span className="text-[13px] font-medium text-[var(--gd-text)]">
                  {option.label}
                </span>
                <span className="text-[11px] leading-snug text-[var(--gd-muted)]">
                  {option.description}
                </span>
              </button>
            );
          })}
        </div>
      </SettingsCard>

      <SettingsCard
        title="Default landing"
        description="Where Genova opens after you sign in or return to the desk."
      >
        <div
          className="grid grid-cols-1 gap-3 sm:grid-cols-2"
          role="radiogroup"
          aria-label="Default landing page"
        >
          {LANDING_OPTIONS.map((option) => {
            const Icon = option.icon;
            const active = defaultLanding === option.id;
            return (
              <button
                key={option.id}
                type="button"
                role="radio"
                aria-checked={active}
                onClick={() => setDefaultLanding(option.id)}
                className={cn(
                  "flex items-start gap-3 rounded-xl border p-3.5 text-left transition duration-200",
                  active
                    ? "border-[var(--gd-accent)] bg-[var(--gd-accent-soft)]"
                    : "border-[var(--gd-border)] bg-[var(--gd-ground)] hover:border-[color-mix(in_oklab,var(--gd-text)_18%,transparent)]",
                )}
              >
                <span
                  className={cn(
                    "mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border",
                    active
                      ? "border-[color-mix(in_oklab,var(--gd-accent)_30%,transparent)] text-[var(--gd-accent)]"
                      : "border-[var(--gd-border)] text-[var(--gd-muted)]",
                  )}
                  aria-hidden
                >
                  <Icon className="h-4 w-4" />
                </span>
                <span className="min-w-0">
                  <span className="block text-[13px] font-medium text-[var(--gd-text)]">
                    {option.label}
                  </span>
                  <span className="mt-0.5 block text-[11px] leading-snug text-[var(--gd-muted)]">
                    {option.description}
                  </span>
                </span>
              </button>
            );
          })}
        </div>
        <p className="mt-3 text-[11px] text-[var(--gd-muted)]">
          Applies the next time you open the desk without a specific view in
          the URL.
        </p>
      </SettingsCard>

      <SettingsCard
        title="Reading"
        description="Message text size in conversations. Document text has its own zoom controls."
      >
        <div className="flex flex-wrap items-center gap-3">
          <div
            className="inline-flex rounded-lg border border-[var(--gd-border)] bg-[var(--gd-ground)] p-1"
            role="radiogroup"
            aria-label="Message text size"
          >
            {FONT_OPTIONS.map((option) => (
              <button
                key={option.id}
                type="button"
                role="radio"
                aria-checked={fontSize === option.id}
                onClick={() => setFontSize(option.id)}
                className={cn(
                  "rounded-md px-3 py-1.5 text-[12px] font-medium transition",
                  fontSize === option.id
                    ? "bg-[var(--gd-surface)] text-[var(--gd-text)] shadow-[var(--gd-shadow)]"
                    : "text-[var(--gd-muted)] hover:text-[var(--gd-text)]",
                )}
              >
                {option.label}
              </button>
            ))}
          </div>
          <StatusPill tone="neutral">Saved on this device</StatusPill>
        </div>

        <div className="mt-4 rounded-xl border border-[var(--gd-border)] bg-[var(--gd-ground)] p-4">
          <p className="text-[11px] font-medium tracking-wide text-[var(--gd-faint)] uppercase">
            Preview
          </p>
          <p
            className={cn(
              "mt-2 leading-relaxed text-[var(--gd-text)]",
              FONT_OPTIONS.find((option) => option.id === fontSize)
                ?.className ?? "text-[14px]",
            )}
          >
            Genova summarizes this document and cites the pages it used, so you
            can verify every answer.
          </p>
        </div>
      </SettingsCard>
    </div>
  );
}
