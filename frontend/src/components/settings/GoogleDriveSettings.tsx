"use client";

import { useState } from "react";
import {
  ChevronDown,
  FolderPlus,
  Loader2,
  RefreshCw,
  Unplug,
} from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import {
  GoogleDriveMark,
  IntegrationCard,
} from "@/components/settings/IntegrationProviderCard";
import {
  ConfirmDialog,
  SettingsEmpty,
  SettingsInlineError,
  SettingsSkeleton,
  StatusPill,
  settingsInputClass,
} from "@/components/settings/settings-ui";
import {
  isSourceBusy,
  normalizeSyncStatus,
  useIntegrations,
  type UnifiedSource,
} from "@/components/settings/integrations-context";
import { SourceRow } from "@/components/settings/ConnectedSources";

export default function GoogleDriveSettings() {
  const {
    driveConnected,
    driveFolders,
    sources,
    errors,
    loading,
    connect,
    disconnect,
    addDriveFolder,
    syncAll,
    removeSource,
  } = useIntegrations();

  const [connecting, setConnecting] = useState(false);
  const [folderInput, setFolderInput] = useState("");
  const [adding, setAdding] = useState(false);
  const [syncingAll, setSyncingAll] = useState(false);
  const [manageOpen, setManageOpen] = useState(true);
  const [disconnectOpen, setDisconnectOpen] = useState(false);
  const [disconnecting, setDisconnecting] = useState(false);
  const [removeTarget, setRemoveTarget] = useState<UnifiedSource | null>(null);
  const [removing, setRemoving] = useState(false);

  const driveSources = sources.filter((source) => source.provider === "drive");
  const documentCount = driveFolders.reduce(
    (total, folder) => total + (folder.document_count || 0),
    0,
  );
  const anyBusy = driveSources.some((source) =>
    isSourceBusy(source.syncStatus),
  );
  const hasFailure = driveSources.some(
    (source) => normalizeSyncStatus(source.syncStatus) === "failed",
  );

  const handleConnect = async () => {
    setConnecting(true);
    try {
      await connect("drive");
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Failed to start Drive connect",
      );
      setConnecting(false);
    }
  };

  const handleDisconnect = async () => {
    setDisconnecting(true);
    try {
      await disconnect("drive");
      toast.success("Google Drive disconnected");
      setDisconnectOpen(false);
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Failed to disconnect Drive",
      );
    } finally {
      setDisconnecting(false);
    }
  };

  const handleAddFolder = async () => {
    const url = folderInput.trim();
    if (!url) {
      toast.message("Paste a Google Drive folder link");
      return;
    }
    setAdding(true);
    try {
      await addDriveFolder(url);
      toast.success("Folder attached — sync started");
      setFolderInput("");
      setManageOpen(true);
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Could not add folder";
      toast.error(
        /private|connect google drive|oauth/i.test(message)
          ? "This folder is private. Connect Google Drive above, then import the link again."
          : message,
      );
    } finally {
      setAdding(false);
    }
  };

  const handleSyncAll = async () => {
    if (!driveSources.length) return;
    setSyncingAll(true);
    try {
      const result = await syncAll("drive");
      toast.success(
        result.alreadyRunning ? "Sync already running" : result.message,
      );
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Sync failed");
    } finally {
      setSyncingAll(false);
    }
  };

  const handleRemove = async () => {
    if (!removeTarget) return;
    setRemoving(true);
    try {
      await removeSource(removeTarget);
      toast.success("Drive folder removed");
      setRemoveTarget(null);
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Could not remove folder",
      );
    } finally {
      setRemoving(false);
    }
  };

  return (
    <>
      <IntegrationCard
        name="Google Drive"
        description="Bring PDFs from Drive folders into Genova for search and cited chat."
        icon={<GoogleDriveMark />}
        status={
          hasFailure ? (
            <StatusPill tone="negative" dot>
              Needs attention
            </StatusPill>
          ) : anyBusy ? (
            <StatusPill tone="accent" dot pulse>
              Syncing
            </StatusPill>
          ) : driveConnected ? (
            <StatusPill tone="positive" dot>
              Connected
            </StatusPill>
          ) : driveSources.length ? (
            <StatusPill tone="neutral" dot>
              Link import only
            </StatusPill>
          ) : (
            <StatusPill tone="neutral" dot>
              Not connected
            </StatusPill>
          )
        }
        meta={
          <>
            <span>
              {driveFolders.length} source
              {driveFolders.length === 1 ? "" : "s"}
            </span>
            <span aria-hidden>·</span>
            <span>
              {documentCount} document{documentCount === 1 ? "" : "s"}
            </span>
          </>
        }
        footer={
          <>
            <Button
              variant="outline"
              size="sm"
              disabled={syncingAll || anyBusy || driveSources.length === 0}
              onClick={() => void handleSyncAll()}
            >
              {syncingAll || anyBusy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <RefreshCw className="h-3.5 w-3.5" />
              )}
              Sync all
            </Button>
            <button
              type="button"
              className="ml-auto flex items-center gap-1.5 text-[12px] font-medium text-[var(--gd-muted)] transition-colors hover:text-[var(--gd-text)]"
              aria-expanded={manageOpen}
              onClick={() => setManageOpen((open) => !open)}
            >
              Manage sources
              <ChevronDown
                className={`h-3.5 w-3.5 transition-transform ${manageOpen ? "rotate-180" : ""}`}
              />
            </button>
          </>
        }
      >
        {loading ? (
          <SettingsSkeleton rows={2} />
        ) : (
          <>
            {errors.drive ? (
              <SettingsInlineError>{errors.drive}</SettingsInlineError>
            ) : null}

            <div className="rounded-lg border border-[var(--gd-border)] bg-[var(--gd-ground)] p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="min-w-0">
                  <p className="text-[13px] font-medium text-[var(--gd-text)]">
                    {driveConnected
                      ? "Google account linked"
                      : "Connect your account"}
                  </p>
                  <p className="mt-0.5 text-[12px] leading-snug text-[var(--gd-muted)]">
                    {driveConnected
                      ? "Read-only Drive access is active for private folders."
                      : "Sign in with Google to sync private Drive folders."}
                  </p>
                </div>
                {driveConnected ? (
                  <Button
                    variant="ghost"
                    size="sm"
                    className="text-[var(--gd-muted)]"
                    disabled={connecting}
                    onClick={() => setDisconnectOpen(true)}
                  >
                    <Unplug className="h-3.5 w-3.5" />
                    Disconnect
                  </Button>
                ) : (
                  <Button
                    size="sm"
                    disabled={connecting}
                    onClick={() => void handleConnect()}
                  >
                    {connecting ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <GoogleDriveMark className="h-4 w-4" />
                    )}
                    Connect
                  </Button>
                )}
              </div>
            </div>

            <div className="space-y-2">
              <label
                htmlFor="drive-folder-url"
                className="text-[12px] font-medium text-[var(--gd-text)]"
              >
                Import with a public link
              </label>
              <div className="flex flex-col gap-2 sm:flex-row">
                <input
                  id="drive-folder-url"
                  value={folderInput}
                  onChange={(event) => setFolderInput(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") void handleAddFolder();
                  }}
                  placeholder="https://drive.google.com/drive/folders/…"
                  className={settingsInputClass}
                  disabled={adding}
                />
                <Button
                  size="sm"
                  className="h-10 shrink-0"
                  disabled={adding || !folderInput.trim()}
                  onClick={() => void handleAddFolder()}
                >
                  {adding ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <FolderPlus className="h-3.5 w-3.5" />
                  )}
                  Import
                </Button>
              </div>
              <p className="text-[11px] text-[var(--gd-muted)]">
                Public folders import immediately. Private folders need the
                account connection above.
              </p>
            </div>

            {manageOpen ? (
              <div className="space-y-2">
                <p className="text-[12px] font-medium text-[var(--gd-text)]">
                  Drive sources
                </p>
                {driveSources.length ? (
                  <ul className="divide-y divide-[var(--gd-rule)] overflow-hidden rounded-lg border border-[var(--gd-border)]">
                    {driveSources.map((source) => (
                      <SourceRow
                        key={source.key}
                        source={source}
                        onRemove={setRemoveTarget}
                      />
                    ))}
                  </ul>
                ) : (
                  <SettingsEmpty
                    title="No Drive folders attached"
                    description="Import a folder link to start your first sync."
                  />
                )}
              </div>
            ) : null}
          </>
        )}
      </IntegrationCard>

      <ConfirmDialog
        open={disconnectOpen}
        onOpenChange={setDisconnectOpen}
        title="Disconnect Google Drive?"
        description="Private Drive folders will stop syncing until you reconnect. Documents already imported stay available."
        confirmLabel="Disconnect"
        destructive
        loading={disconnecting}
        onConfirm={handleDisconnect}
      />

      <ConfirmDialog
        open={Boolean(removeTarget)}
        onOpenChange={(open) => {
          if (!open) setRemoveTarget(null);
        }}
        title="Remove Drive folder?"
        description="This folder will stop syncing. Documents already imported remain in your library."
        confirmLabel="Remove folder"
        destructive
        loading={removing}
        onConfirm={handleRemove}
      />
    </>
  );
}
