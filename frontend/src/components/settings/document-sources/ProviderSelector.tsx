"use client";

import type { ReactNode } from "react";
import { Link2 } from "lucide-react";

import { cn } from "@/lib/utils";

import { PROVIDERS, type ProviderId, type ProviderStatus } from "./providers";

export type ImportSource = ProviderId | "link";

export function ChoiceTile({
  name,
  value,
  checked,
  onSelect,
  icon,
  title,
  description,
  className,
}: {
  name: string;
  value: string;
  checked: boolean;
  onSelect: () => void;
  icon: ReactNode;
  title: string;
  description: ReactNode;
  className?: string;
}) {
  return (
    <label
      className={cn(
        "relative flex min-h-11 cursor-pointer items-center gap-2.5 rounded-xl border bg-[var(--gd-surface)] px-3 py-2 transition-colors",
        "has-[input:focus-visible]:ring-2 has-[input:focus-visible]:ring-[color-mix(in_oklab,var(--gd-accent)_35%,transparent)]",
        checked
          ? "border-[var(--gd-accent)] bg-[color-mix(in_oklab,var(--gd-accent)_6%,var(--gd-surface))]"
          : "border-[var(--gd-border)] hover:border-[color-mix(in_oklab,var(--gd-text)_22%,var(--gd-border))] hover:bg-[var(--gd-ground)]",
        className,
      )}
    >
      <input
        type="radio"
        name={name}
        value={value}
        checked={checked}
        onChange={onSelect}
        className="sr-only"
      />
      <span
        className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-[var(--gd-border)] bg-[var(--gd-surface)]"
        aria-hidden
      >
        {icon}
      </span>
      <span className="min-w-0 flex-1">
        <span className="block truncate text-[13px] font-medium text-[var(--gd-text)]">
          {title}
        </span>
        <span className="block truncate text-[12px] text-[var(--gd-muted)]">{description}</span>
      </span>
    </label>
  );
}

function StatusDot({ connected }: { connected: boolean }) {
  return (
    <span className="inline-flex items-center gap-1">
      <span
        className={cn(
          "h-1.5 w-1.5 rounded-full",
          connected ? "bg-[var(--gd-positive)]" : "bg-[var(--gd-faint)]",
        )}
        aria-hidden
      />
      {connected ? "Connected" : "Not connected"}
    </span>
  );
}

export function ProviderSelector({
  value,
  onChange,
  statusFor,
}: {
  value: ImportSource;
  onChange: (value: ImportSource) => void;
  statusFor: (id: ProviderId) => ProviderStatus | undefined;
}) {
  return (
    <div
      role="radiogroup"
      aria-label="Import source"
      className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4"
    >
      {PROVIDERS.map((entry) => {
        const Icon = entry.icon;
        return (
          <ChoiceTile
            key={entry.id}
            name="import-source"
            value={entry.id}
            checked={value === entry.id}
            onSelect={() => onChange(entry.id)}
            icon={<Icon className="h-4 w-4" />}
            title={entry.name}
            description={<StatusDot connected={Boolean(statusFor(entry.id)?.connected)} />}
          />
        );
      })}
      <ChoiceTile
        name="import-source"
        value="link"
        checked={value === "link"}
        onSelect={() => onChange("link")}
        icon={<Link2 className="h-4 w-4 text-[var(--gd-accent)]" />}
        title="Shared Link"
        description="Folder or file URL"
      />
    </div>
  );
}
