"use client";

import { useState } from "react";
import { toast } from "sonner";

import { ConfirmDialog, SettingsInlineError } from "@/components/settings/settings-ui";

import { AccountConnectionPanel } from "./AccountConnectionPanel";
import { ManageProviderSheet } from "./ManageProviderSheet";
import { ProviderSelector, type ImportSource } from "./ProviderSelector";
import { PublicLinkImportForm } from "./PublicLinkImportForm";
import { errorText, providerMeta, type ProviderId } from "./providers";
import type { CloudSources } from "./useCloudSources";

export function ImportDocumentsSection({
  cloud,
  source,
  onSourceChange,
}: {
  cloud: CloudSources;
  source: ImportSource;
  onSourceChange: (source: ImportSource) => void;
}) {
  const provider = source === "link" ? null : source;
  const [manageOpen, setManageOpen] = useState(false);
  const [disconnectId, setDisconnectId] = useState<ProviderId | null>(null);
  const [disconnecting, setDisconnecting] = useState(false);
  const onImported = () => void cloud.refreshAll();

  const handleDisconnect = async () => {
    if (!disconnectId) return;
    setDisconnecting(true);
    try {
      await cloud.disconnect(disconnectId);
      setDisconnectId(null);
      setManageOpen(false);
    } catch (err) {
      toast.error(errorText(err, "Could not disconnect this account"));
    } finally {
      setDisconnecting(false);
    }
  };

  return (
    <section
      aria-labelledby="import-source-heading"
      className="overflow-hidden rounded-xl border border-[var(--gd-border)] bg-[var(--gd-surface)]"
    >
      <div className="grid gap-4 px-4 py-4 sm:px-5">
        {cloud.loadError ? <SettingsInlineError>{cloud.loadError}</SettingsInlineError> : null}

        <div>
          <h2
            id="import-source-heading"
            className="mb-2 text-[13px] font-medium text-[var(--gd-text)]"
          >
            Choose a source
          </h2>
          <ProviderSelector value={source} onChange={onSourceChange} statusFor={cloud.statusFor} />
        </div>

        {provider ? (
          cloud.loading ? (
            <div className="h-40 animate-pulse rounded-lg bg-[var(--gd-raised)]" aria-hidden />
          ) : (
            <AccountConnectionPanel
              provider={provider}
              status={cloud.statusFor(provider)}
              connecting={cloud.connecting === provider}
              connectDisabled={cloud.connecting !== null}
              error={cloud.connectErrors[provider]}
              onConnect={() => void cloud.connect(provider)}
              onManage={() => setManageOpen(true)}
              onDisconnect={() => setDisconnectId(provider)}
              onImported={onImported}
            />
          )
        ) : (
          <PublicLinkImportForm key={source} onImported={onImported} />
        )}
      </div>

      <ManageProviderSheet
        provider={manageOpen && provider ? provider : null}
        status={provider ? cloud.statusFor(provider) : undefined}
        connecting={cloud.connecting === provider}
        onOpenChange={(open) => setManageOpen(open)}
        onBrowse={() => setManageOpen(false)}
        onReconnect={(id) => void cloud.connect(id)}
        onDisconnect={(id) => setDisconnectId(id)}
        onChanged={() => void cloud.loadStatus()}
      />

      <ConfirmDialog
        open={disconnectId !== null}
        onOpenChange={(open) => {
          if (!open) setDisconnectId(null);
        }}
        title={`Disconnect ${disconnectId ? providerMeta(disconnectId).name : "account"}?`}
        description="You won't be able to browse private folders until you reconnect. Documents you've already imported stay in your library."
        confirmLabel="Disconnect"
        destructive
        loading={disconnecting}
        onConfirm={handleDisconnect}
      />
    </section>
  );
}
