"use client";

import { Loader2 } from "lucide-react";

import { Button } from "@/components/ui/button";

import { FolderBrowser } from "./FolderBrowser";
import { providerMeta, type ProviderId, type ProviderStatus } from "./providers";

const CONNECT_COPY: Record<ProviderId, { prompt: string; action: string }> = {
  drive: {
    prompt: "Connect your Google account to browse and import documents.",
    action: "Connect Google Drive",
  },
  dropbox: {
    prompt: "Connect your Dropbox account to browse and import documents.",
    action: "Connect Dropbox",
  },
  onedrive: {
    prompt: "Connect your Microsoft account to browse and import documents.",
    action: "Connect OneDrive",
  },
};

export function AccountConnectionPanel({
  provider,
  status,
  connecting,
  connectDisabled,
  error,
  onConnect,
  onManage,
  onDisconnect,
  onImported,
}: {
  provider: ProviderId;
  status: ProviderStatus | undefined;
  connecting: boolean;
  connectDisabled: boolean;
  error: string | undefined;
  onConnect: () => void;
  onManage: () => void;
  onDisconnect: () => void;
  onImported: () => void;
}) {
  const meta = providerMeta(provider);

  if (status?.connected) {
    const account = status.email || status.display_name;
    return (
      <div className="space-y-3">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <p className="min-w-0 truncate text-[13px] text-[var(--gd-muted)]">
            <span className="font-medium text-[var(--gd-text)]">{meta.shortName}</span>
            {" · Connected as "}
            <span className="text-[var(--gd-text)]">
              {account || "your connected account"}
            </span>
          </p>
          <div className="flex shrink-0 items-center gap-1">
            <Button variant="ghost" size="sm" onClick={onManage}>
              Manage Account
            </Button>
            <Button
              variant="ghost"
              size="sm"
              className="text-[var(--gd-muted)] hover:text-[var(--gd-negative)]"
              onClick={onDisconnect}
            >
              Disconnect
            </Button>
          </div>
        </div>
        <FolderBrowser
          key={provider}
          provider={provider}
          accessMode="oauth"
          rootId={meta.rootId}
          rootName={meta.name}
          onImported={onImported}
        />
      </div>
    );
  }

  const unavailable = status?.configured === false;
  const copy = CONNECT_COPY[provider];

  return (
    <div className="rounded-lg bg-[var(--gd-ground)] px-4 py-5">
      <p className="text-[15px] font-semibold text-[var(--gd-text)]">{meta.name}</p>
      <p className="mt-1 max-w-lg text-[13px] leading-relaxed text-[var(--gd-muted)]">
        {unavailable
          ? `${meta.name} sign-in isn't configured on this server. You can still import from a shared link.`
          : copy.prompt}
      </p>
      {error && !unavailable ? (
        <p role="alert" className="mt-2 text-[12px] text-[var(--gd-negative)]">
          {error}
        </p>
      ) : null}
      {!unavailable ? (
        <Button className="mt-4" disabled={connectDisabled} onClick={onConnect}>
          {connecting ? <Loader2 className="animate-spin" /> : null}
          {connecting ? "Waiting for sign-in…" : copy.action}
        </Button>
      ) : null}
    </div>
  );
}
