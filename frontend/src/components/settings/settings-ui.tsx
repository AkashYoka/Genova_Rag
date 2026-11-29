"use client";

import type { ReactNode } from "react";
import { formatDistanceToNow } from "date-fns";
import { Loader2 } from "lucide-react";

import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

export const settingsInputClass =
  "h-10 w-full rounded-lg border border-[var(--gd-border)] bg-[var(--gd-ground)] px-3 text-sm text-[var(--gd-text)] outline-none transition placeholder:text-[var(--gd-faint)] focus-visible:border-[var(--gd-accent)] focus-visible:ring-2 focus-visible:ring-[color-mix(in_oklab,var(--gd-accent)_25%,transparent)] disabled:cursor-not-allowed disabled:opacity-60";

export function SettingsCard({
  title,
  description,
  action,
  children,
  footer,
  className,
}: {
  title?: string;
  description?: string;
  action?: ReactNode;
  children: ReactNode;
  footer?: ReactNode;
  className?: string;
}) {
  return (
    <section
      className={cn(
        "overflow-hidden rounded-xl border border-[var(--gd-border)] bg-[var(--gd-surface)]",
        className,
      )}
    >
      {title ? (
        <header className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--gd-rule)] px-5 py-4">
          <div className="min-w-0">
            <h2 className="text-[15px] font-semibold tracking-tight text-[var(--gd-text)]">
              {title}
            </h2>
            {description ? (
              <p className="mt-1 max-w-prose text-[13px] leading-relaxed text-[var(--gd-muted)]">
                {description}
              </p>
            ) : null}
          </div>
          {action ? <div className="shrink-0">{action}</div> : null}
        </header>
      ) : null}
      <div className="px-5 py-5">{children}</div>
      {footer ? (
        <div className="border-t border-[var(--gd-rule)] bg-[color-mix(in_oklab,var(--gd-ground)_55%,transparent)] px-5 py-3.5">
          {footer}
        </div>
      ) : null}
    </section>
  );
}

export function SettingsRow({
  title,
  description,
  children,
  className,
}: {
  title: string;
  description?: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "flex flex-wrap items-center justify-between gap-x-6 gap-y-3 py-4 first:pt-0 last:pb-0",
        className,
      )}
    >
      <div className="min-w-0">
        <p className="text-[13px] font-medium text-[var(--gd-text)]">{title}</p>
        {description ? (
          <p className="mt-1 max-w-md text-[12px] leading-relaxed text-[var(--gd-muted)]">
            {description}
          </p>
        ) : null}
      </div>
      <div className="shrink-0">{children}</div>
    </div>
  );
}

export function SettingsField({
  label,
  htmlFor,
  hint,
  error,
  optional,
  children,
}: {
  label: string;
  htmlFor: string;
  hint?: string;
  error?: string | null;
  optional?: boolean;
  children: ReactNode;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between gap-3">
        <label
          htmlFor={htmlFor}
          className="text-[13px] font-medium text-[var(--gd-text)]"
        >
          {label}
        </label>
        {optional ? (
          <span className="text-[11px] text-[var(--gd-faint)]">Optional</span>
        ) : null}
      </div>
      {children}
      {error ? (
        <p role="alert" className="text-[12px] text-[var(--gd-negative)]">
          {error}
        </p>
      ) : hint ? (
        <p className="text-[12px] text-[var(--gd-muted)]">{hint}</p>
      ) : null}
    </div>
  );
}

const pillTones = {
  neutral:
    "bg-[var(--gd-raised)] text-[var(--gd-muted)] border-[var(--gd-border)]",
  positive:
    "bg-[color-mix(in_oklab,var(--gd-positive)_12%,transparent)] text-[var(--gd-positive)] border-[color-mix(in_oklab,var(--gd-positive)_25%,transparent)]",
  warning:
    "bg-[color-mix(in_oklab,var(--gd-warning)_12%,transparent)] text-[var(--gd-warning)] border-[color-mix(in_oklab,var(--gd-warning)_25%,transparent)]",
  negative:
    "bg-[color-mix(in_oklab,var(--gd-negative)_12%,transparent)] text-[var(--gd-negative)] border-[color-mix(in_oklab,var(--gd-negative)_25%,transparent)]",
  accent:
    "bg-[var(--gd-accent-soft)] text-[var(--gd-accent)] border-[color-mix(in_oklab,var(--gd-accent)_25%,transparent)]",
} as const;

export type StatusTone = keyof typeof pillTones;

const dotTones: Record<StatusTone, string> = {
  neutral: "bg-[var(--gd-faint)]",
  positive: "bg-[var(--gd-positive)]",
  warning: "bg-[var(--gd-warning)]",
  negative: "bg-[var(--gd-negative)]",
  accent: "bg-[var(--gd-accent)]",
};

export function StatusPill({
  tone = "neutral",
  children,
  dot = false,
  pulse = false,
  className,
}: {
  tone?: StatusTone;
  children: ReactNode;
  dot?: boolean;
  pulse?: boolean;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium whitespace-nowrap",
        pillTones[tone],
        className,
      )}
    >
      {dot ? (
        <span
          className={cn(
            "h-1.5 w-1.5 rounded-full",
            dotTones[tone],
            pulse ? "animate-pulse" : "",
          )}
          aria-hidden
        />
      ) : null}
      {children}
    </span>
  );
}

export function SettingsSkeleton({ rows = 3 }: { rows?: number }) {
  return (
    <div className="space-y-3" aria-label="Loading" role="status">
      {Array.from({ length: rows }).map((_, index) => (
        <div
          key={index}
          className="h-12 animate-pulse rounded-lg bg-[var(--gd-raised)]"
        />
      ))}
    </div>
  );
}

export function SettingsEmpty({
  icon,
  title,
  description,
  action,
}: {
  icon?: ReactNode;
  title: string;
  description?: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-[var(--gd-border)] px-6 py-10 text-center">
      {icon ? (
        <div className="mb-3 flex h-9 w-9 items-center justify-center rounded-lg bg-[var(--gd-raised)] text-[var(--gd-muted)]">
          {icon}
        </div>
      ) : null}
      <p className="text-[13px] font-medium text-[var(--gd-text)]">{title}</p>
      {description ? (
        <p className="mt-1 max-w-sm text-[12px] leading-relaxed text-[var(--gd-muted)]">
          {description}
        </p>
      ) : null}
      {action ? <div className="mt-4">{action}</div> : null}
    </div>
  );
}

export function ConfirmDialog({
  open,
  onOpenChange,
  title,
  description,
  confirmLabel = "Confirm",
  destructive = false,
  loading = false,
  onConfirm,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description: ReactNode;
  confirmLabel?: string;
  destructive?: boolean;
  loading?: boolean;
  onConfirm: () => void | Promise<void>;
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
          <DialogDescription>{description}</DialogDescription>
        </DialogHeader>
        <DialogFooter showCloseButton={false}>
          <Button
            type="button"
            variant="outline"
            onClick={() => onOpenChange(false)}
            disabled={loading}
          >
            Cancel
          </Button>
          <Button
            type="button"
            variant={destructive ? "destructive" : "default"}
            onClick={() => void onConfirm()}
            disabled={loading}
          >
            {loading ? <Loader2 className="animate-spin" /> : null}
            {confirmLabel}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

export function formatRelativeTime(value: string | null): string {
  if (!value) return "Never";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "Never";
  return `${formatDistanceToNow(date)} ago`;
}

export function SettingsInlineError({ children }: { children: ReactNode }) {
  return (
    <div
      role="alert"
      className="rounded-lg border border-[color-mix(in_oklab,var(--gd-negative)_25%,transparent)] bg-[color-mix(in_oklab,var(--gd-negative)_8%,var(--gd-surface))] px-3 py-2 text-[12px] text-[var(--gd-negative)]"
    >
      {children}
    </div>
  );
}

export function MetaItem({
  label,
  value,
}: {
  label: string;
  value: ReactNode;
}) {
  return (
    <div>
      <dt className="text-[11px] font-medium tracking-wide text-[var(--gd-faint)] uppercase">
        {label}
      </dt>
      <dd className="mt-1 text-[13px] text-[var(--gd-text)]">{value}</dd>
    </div>
  );
}
