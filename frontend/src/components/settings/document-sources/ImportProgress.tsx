"use client";

import { CheckCircle2, CircleSlash, Loader2, RotateCcw, X, XCircle } from "lucide-react";

import { Button } from "@/components/ui/button";

export type ImportRow = {
  file_id: string;
  name: string;
  status: string;
  document_id?: string;
  document_status?: string;
  error?: string | null;
  progress?: number;
  stage?: string | null;
};

type RowState = "ready" | "duplicate" | "failed" | "working";

function rowState(row: ImportRow): RowState {
  if (row.status === "duplicate") return "duplicate";
  if (row.status === "failed" || row.document_status === "failed" || row.document_status === "error") {
    return "failed";
  }
  if (row.document_status === "ready") return "ready";
  return "working";
}

function humanize(value: string) {
  return value.replace(/[_-]+/g, " ").replace(/^\w/, (char) => char.toUpperCase());
}

export function ImportProgress({
  rows,
  retrying,
  onRetry,
  onDismiss,
}: {
  rows: ImportRow[];
  retrying: boolean;
  onRetry: () => void;
  onDismiss: () => void;
}) {
  const states = rows.map(rowState);
  const ready = states.filter((state) => state === "ready").length;
  const failed = states.filter((state) => state === "failed").length;
  const duplicates = states.filter((state) => state === "duplicate").length;
  const working = states.filter((state) => state === "working").length;

  const summary = working
    ? `Importing ${working} of ${rows.length}…`
    : failed
      ? `${ready} imported, ${failed} failed`
      : `${ready + duplicates} of ${rows.length} ready`;

  return (
    <div
      className="border-t border-[var(--gd-rule)] bg-[var(--gd-ground)] px-4 py-3"
      aria-live="polite"
    >
      <div className="mb-2 flex items-center justify-between gap-2">
        <p className="flex items-center gap-2 text-[13px] font-medium text-[var(--gd-text)]">
          {working ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--gd-accent)]" />
          ) : failed ? (
            <XCircle className="h-3.5 w-3.5 text-[var(--gd-negative)]" />
          ) : (
            <CheckCircle2 className="h-3.5 w-3.5 text-[var(--gd-positive)]" />
          )}
          {summary}
        </p>
        <div className="flex items-center gap-1">
          {failed && !working ? (
            <Button variant="outline" size="sm" disabled={retrying} onClick={onRetry}>
              {retrying ? <Loader2 className="animate-spin" /> : <RotateCcw />}
              Retry failed
            </Button>
          ) : null}
          {!working ? (
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label="Dismiss import results"
              title="Dismiss"
              onClick={onDismiss}
            >
              <X className="h-3.5 w-3.5" />
            </Button>
          ) : null}
        </div>
      </div>

      <ul className="max-h-48 space-y-1 overflow-y-auto">
        {rows.map((row, index) => {
          const state = states[index];
          return (
            <li key={row.file_id} className="flex items-center gap-2.5 py-1 text-[12px]">
              {state === "ready" ? (
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[var(--gd-positive)]" />
              ) : state === "failed" ? (
                <XCircle className="h-3.5 w-3.5 shrink-0 text-[var(--gd-negative)]" />
              ) : state === "duplicate" ? (
                <CircleSlash className="h-3.5 w-3.5 shrink-0 text-[var(--gd-faint)]" />
              ) : (
                <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--gd-accent)]" />
              )}
              <span className="min-w-0 flex-1 truncate text-[var(--gd-text)]">{row.name}</span>
              {state === "working" && row.progress ? (
                <span
                  className="hidden h-1 w-16 overflow-hidden rounded-full bg-[var(--gd-raised)] sm:block"
                  aria-hidden
                >
                  <span
                    className="block h-full rounded-full bg-[var(--gd-accent)] transition-[width]"
                    style={{ width: `${Math.min(row.progress, 100)}%` }}
                  />
                </span>
              ) : null}
              <span
                className={`max-w-[45%] shrink-0 truncate ${
                  state === "failed" ? "text-[var(--gd-negative)]" : "text-[var(--gd-muted)]"
                }`}
                title={state === "failed" ? row.error ?? undefined : undefined}
              >
                {state === "ready"
                  ? "Ready"
                  : state === "duplicate"
                    ? "Already imported"
                    : state === "failed"
                      ? row.error || "Import failed"
                      : `${humanize(row.stage || row.document_status || row.status || "queued")}${
                          row.progress ? ` · ${row.progress}%` : ""
                        }`}
              </span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
