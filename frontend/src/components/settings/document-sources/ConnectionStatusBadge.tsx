"use client";

import { StatusPill, type StatusTone } from "@/components/settings/settings-ui";

export type ConnectionState =
  | "connected"
  | "disconnected"
  | "connecting"
  | "failed"
  | "unavailable";

const STATES: Record<ConnectionState, { tone: StatusTone; label: string }> = {
  connected: { tone: "positive", label: "Connected" },
  disconnected: { tone: "neutral", label: "Not connected" },
  connecting: { tone: "accent", label: "Connecting…" },
  failed: { tone: "negative", label: "Connection failed" },
  unavailable: { tone: "warning", label: "Unavailable" },
};

export function ConnectionStatusBadge({ state }: { state: ConnectionState }) {
  const { tone, label } = STATES[state];
  return (
    <StatusPill tone={tone} dot pulse={state === "connecting"}>
      {label}
    </StatusPill>
  );
}
