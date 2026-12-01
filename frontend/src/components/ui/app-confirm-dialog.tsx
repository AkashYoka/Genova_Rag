"use client";

import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

export type ConfirmDialogOptions = {
  title: string;
  description?: string;
  confirmLabel?: string;
  cancelLabel?: string;
  /** Styles the confirm button as destructive (trash / permanent delete). */
  destructive?: boolean;
};

type ConfirmState = ConfirmDialogOptions & {
  open: boolean;
};

type Resolver = (value: boolean) => void;

let resolver: Resolver | null = null;
let state: ConfirmState = {
  open: false,
  title: "",
};
const listeners = new Set<() => void>();

function emit() {
  listeners.forEach((listener) => listener());
}

function setState(next: ConfirmState) {
  state = next;
  emit();
}

function closeWith(result: boolean) {
  const resolve = resolver;
  resolver = null;
  setState({ ...state, open: false });
  resolve?.(result);
}

/**
 * App-wide confirm dialog (replaces window.confirm).
 * Safe to call from hooks and event handlers.
 */
export function confirmDialog(options: ConfirmDialogOptions): Promise<boolean> {
  if (typeof window === "undefined") return Promise.resolve(false);

  // Dismiss any pending confirm so only one dialog is active.
  if (resolver) {
    const prev = resolver;
    resolver = null;
    prev(false);
  }

  return new Promise<boolean>((resolve) => {
    resolver = resolve;
    setState({
      open: true,
      title: options.title,
      description: options.description,
      confirmLabel: options.confirmLabel ?? "Confirm",
      cancelLabel: options.cancelLabel ?? "Cancel",
      destructive: options.destructive ?? false,
    });
  });
}

/** Host mounted once in the root layout. */
export function AppConfirmDialogHost() {
  const [snapshot, setSnapshot] = useState<ConfirmState>(state);

  useEffect(() => {
    const listener = () => setSnapshot({ ...state });
    listeners.add(listener);
    listener();
    return () => {
      listeners.delete(listener);
    };
  }, []);

  return (
    <Dialog
      open={snapshot.open}
      onOpenChange={(open) => {
        if (!open) closeWith(false);
      }}
    >
      <DialogContent
        showCloseButton={false}
        className="gap-0 overflow-hidden border border-[var(--gd-border)] bg-[var(--gd-surface)] p-0 text-[var(--gd-text)] sm:max-w-md"
      >
        <DialogHeader className="gap-1.5 px-5 pt-5 pb-3">
          <DialogTitle className="font-display text-base font-medium text-[var(--gd-text)]">
            {snapshot.title}
          </DialogTitle>
          {snapshot.description ? (
            <DialogDescription className="text-[13px] leading-relaxed text-[var(--gd-muted)]">
              {snapshot.description}
            </DialogDescription>
          ) : null}
        </DialogHeader>
        <DialogFooter
          showCloseButton={false}
          className="-mx-0 -mb-0 mx-0 mb-0 rounded-b-xl border-t border-[var(--gd-border)] bg-[var(--gd-ground)] px-5 py-3 sm:justify-end"
        >
          <Button
            type="button"
            variant="outline"
            className="h-8 rounded-md border-[var(--gd-border)] bg-[var(--gd-surface)] text-xs text-[var(--gd-text)] hover:bg-[var(--gd-raised)]"
            onClick={() => closeWith(false)}
          >
            {snapshot.cancelLabel ?? "Cancel"}
          </Button>
          <Button
            type="button"
            variant={snapshot.destructive ? "destructive" : "default"}
            className={
              snapshot.destructive
                ? "h-8 rounded-md text-xs"
                : "h-8 rounded-md bg-[var(--gd-primary)] text-xs text-[var(--gd-primary-ink)] hover:bg-[var(--gd-primary)]/90"
            }
            onClick={() => closeWith(true)}
          >
            {snapshot.confirmLabel ?? "Confirm"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
