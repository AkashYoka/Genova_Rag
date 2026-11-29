"use client";

import { useState } from "react";
import { Loader2, Plug, Unplug } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import {
  ConfirmDialog,
  SettingsCard,
  SettingsInlineError,
  SettingsSkeleton,
  StatusPill,
} from "@/components/settings/settings-ui";
import {
  useIntegrations,
  type IntegrationProvider,
} from "@/components/settings/integrations-context";
import {
  DropboxMark,
  GoogleDriveMark,
} from "@/components/settings/IntegrationProviderCard";

export default function ConnectedAccounts() {
  const {
    driveConnected,
    dropboxConnected,
    dropboxConfigured,
    dropboxDisplayName,
    driveFolders,
    dropboxConnections,
    errors,
    loading,
    connect,
    disconnect,
  } = useIntegrations();

  const [pending, setPending] = useState<IntegrationProvider | null>(null);
  const [disconnectTarget, setDisconnectTarget] =
    useState<IntegrationProvider | null>(null);

  const handleConnect = async (provider: IntegrationProvider) => {
    setPending(provider);
    try {
      await connect(provider);
    } catch (error) {
      toast.error(
        error instanceof Error
          ? error.message
          : `Failed to start ${provider === "drive" ? "Google Drive" : "Dropbox"} connect`,
      );
      setPending(null);
    }
  };

  const handleDisconnect = async () => {
    if (!disconnectTarget) return;
    setPending(disconnectTarget);
    try {
      await disconnect(disconnectTarget);
      toast.success(
        disconnectTarget === "drive"
          ? "Google Drive disconnected"
          : "Dropbox disconnected",
      );
      setDisconnectTarget(null);
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Could not disconnect account",
      );
    } finally {
      setPending(null);
    }
  };

  const accounts = [
    {
      id: "drive" as const,
      name: "Google Drive",
      icon: <GoogleDriveMark className="h-5 w-5" />,
      connected: driveConnected,
      detail: driveConnected
        ? "Read-only access granted for private Drive folders."
        : "Not linked. Public folder links can still be imported.",
      sources: driveFolders.length,
    },
    {
      id: "dropbox" as const,
      name: "Dropbox",
      icon: <DropboxMark className="h-5 w-5" />,
      connected: dropboxConnected,
      detail: dropboxConnected
        ? dropboxDisplayName
          ? `Signed in as ${dropboxDisplayName}.`
          : "Dropbox account linked."
        : dropboxConfigured
          ? "Not linked. Shared links can still be imported."
          : "Dropbox OAuth is not configured on this server. Shared links still work.",
      sources: dropboxConnections.length,
    },
  ];

  return (
    <div className="space-y-4">
      <SettingsCard
        title="Account connections"
        description="Account links let Genova read the folders you choose. Genova never stores your provider password."
      >
        {loading ? (
          <SettingsSkeleton rows={2} />
        ) : (
          <ul className="divide-y divide-[var(--gd-rule)]">
            {accounts.map((account) => (
              <li
                key={account.id}
                className="flex flex-wrap items-center gap-4 py-4 first:pt-0 last:pb-0"
              >
                <span
                  className="flex h-10 w-10 shrink-0 items-center justify-center rounded-[10px] border border-[var(--gd-border)] bg-[var(--gd-ground)]"
                  aria-hidden
                >
                  {account.icon}
                </span>
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <p className="text-[13px] font-semibold text-[var(--gd-text)]">
                      {account.name}
                    </p>
                    <StatusPill
                      tone={account.connected ? "positive" : "neutral"}
                      dot
                    >
                      {account.connected ? "Connected" : "Not connected"}
                    </StatusPill>
                  </div>
                  <p className="mt-1 text-[12px] text-[var(--gd-muted)]">
                    {account.detail}
                  </p>
                  <p className="mt-0.5 text-[11px] text-[var(--gd-faint)]">
                    {account.sources} source
                    {account.sources === 1 ? "" : "s"} attached
                  </p>
                </div>
                {account.connected ? (
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={pending !== null}
                    onClick={() => setDisconnectTarget(account.id)}
                  >
                    <Unplug className="h-3.5 w-3.5" />
                    Disconnect
                  </Button>
                ) : (
                  <Button
                    size="sm"
                    disabled={
                      pending !== null ||
                      (account.id === "dropbox" && !dropboxConfigured)
                    }
                    onClick={() => void handleConnect(account.id)}
                  >
                    {pending === account.id ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Plug className="h-3.5 w-3.5" />
                    )}
                    Connect
                  </Button>
                )}
              </li>
            ))}
          </ul>
        )}
      </SettingsCard>

      {errors.drive || errors.dropbox ? (
        <SettingsInlineError>
          {[errors.drive, errors.dropbox].filter(Boolean).join(" · ")}
        </SettingsInlineError>
      ) : null}

      <p className="px-1 text-[12px] leading-relaxed text-[var(--gd-muted)]">
        Disconnecting an account pauses syncs for sources that use it. Sources
        imported through public or shared links continue to work independently.
      </p>

      <ConfirmDialog
        open={disconnectTarget !== null}
        onOpenChange={(open) => {
          if (!open) setDisconnectTarget(null);
        }}
        title={`Disconnect ${disconnectTarget === "drive" ? "Google Drive" : "Dropbox"}?`}
        description="Sources that rely on this connection will stop syncing until you reconnect. Documents already imported remain available."
        confirmLabel="Disconnect"
        destructive
        loading={pending !== null}
        onConfirm={handleDisconnect}
      />
    </div>
  );
}
