"use client";

import type { ReactNode } from "react";

export function IntegrationCard({
  name,
  description,
  icon,
  status,
  meta,
  action,
  children,
  footer,
}: {
  name: string;
  description: string;
  icon: ReactNode;
  status?: ReactNode;
  meta?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
  footer?: ReactNode;
}) {
  return (
    <section className="flex h-full flex-col overflow-hidden rounded-xl border border-[var(--gd-border)] bg-[var(--gd-surface)]">
      <header className="flex items-start gap-3 px-5 pt-5 pb-4">
        <div
          className="flex h-10 w-10 shrink-0 items-center justify-center rounded-[10px] border border-[var(--gd-border)] bg-[var(--gd-ground)]"
          aria-hidden
        >
          {icon}
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <h3 className="text-[15px] font-semibold tracking-tight text-[var(--gd-text)]">
              {name}
            </h3>
            {status}
          </div>
          <p className="mt-1 text-[13px] leading-snug text-[var(--gd-muted)]">
            {description}
          </p>
          {meta ? (
            <div className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] text-[var(--gd-faint)]">
              {meta}
            </div>
          ) : null}
        </div>
        {action ? <div className="shrink-0">{action}</div> : null}
      </header>

      <div className="flex flex-1 flex-col gap-4 px-5 pb-5">{children}</div>

      {footer ? (
        <footer className="flex flex-wrap items-center gap-2 border-t border-[var(--gd-rule)] px-5 py-3">
          {footer}
        </footer>
      ) : null}
    </section>
  );
}

export function GoogleDriveMark({ className = "h-5 w-5" }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={className} aria-hidden>
      <path fill="#4285F4" d="M12.01 2.5 4.52 15.52h4.98L17 2.5z" />
      <path fill="#34A853" d="m8.5 21.5 3.5-6H2.52L6 21.5z" />
      <path fill="#FBBC04" d="M22 15.52H12.52l-3.5 6H18.5z" />
    </svg>
  );
}

export function OneDriveMark({ className = "h-5 w-5" }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={className} aria-hidden>
      <path
        fill="#0364B8"
        d="M14.2 8.1A5.2 5.2 0 0 0 4.6 10a4.1 4.1 0 0 0 .4 8.2h9.4a3.8 3.8 0 0 0 .3-7.6 5.1 5.1 0 0 0-.5-2.5z"
      />
      <path
        fill="#0078D4"
        d="M19.2 10.4a3.7 3.7 0 0 0-3.5-2.6 4.6 4.6 0 0 0-4.3 3.1 3.3 3.3 0 0 0 .4 6.6h7a3.2 3.2 0 0 0 .4-6.4z"
      />
      <path
        fill="#28A8EA"
        d="M9.4 18.2h9.2a3.4 3.4 0 0 0 .2-6.8 4.8 4.8 0 0 0-9.1-1.3 3.6 3.6 0 0 0-.3 8.1z"
      />
    </svg>
  );
}

export function DropboxMark({ className = "h-5 w-5" }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={className} aria-hidden>
      <path
        fill="#0061FF"
        d="M6 2.5 1 5.75 6 9l5-3.25L6 2.5zm12 0L13 5.75 18 9l5-3.25L18 2.5zM1 12.25 6 15.5l5-3.25L6 9l-5 3.25zm17 0L13 9l-5 3.25 5 3.25 5-3.25zM6 17.1l5 3.25L16 17.1l-5-3.25L6 17.1z"
      />
    </svg>
  );
}
