"use client";

import { useCallback, useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronLeft,
  FileText,
  FolderOpen,
  FolderPlus,
  Loader2,
  RefreshCw,
  Unplug,
} from "lucide-react";
import { toast } from "sonner";

import { api } from "@/lib/api";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  DropboxMark,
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

type DropboxEntry = {
  id: string | null;
  name: string;
  path: string;
  is_folder: boolean;
  is_pdf: boolean;
  size?: number | null;
  lifecycle_status?: string | null;
  document_id?: string | null;
};

function parentPath(path: string) {
  const trimmed = (path || "").replace(/\/+$/, "");
  if (!trimmed) return "";
  const index = trimmed.lastIndexOf("/");
  return index <= 0 ? "" : trimmed.slice(0, index);
}

function formatBytes(size?: number | null) {
  if (!size || size <= 0) return "";
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

export default function DropboxSettings() {
  const {
    dropboxConnected,
    dropboxConfigured,
    dropboxDisplayName,
    dropboxConnections,
    sources,
    errors,
    loading,
    connect,
    disconnect,
    importDropboxLink,
    importDropboxFolder,
    reimportDropboxFiles,
    syncAll,
    removeSource,
  } = useIntegrations();

  const [connecting, setConnecting] = useState(false);
  const [linkInput, setLinkInput] = useState("");
  const [importingLink, setImportingLink] = useState(false);
  const [syncingAll, setSyncingAll] = useState(false);
  const [manageOpen, setManageOpen] = useState(true);
  const [disconnectOpen, setDisconnectOpen] = useState(false);
  const [disconnecting, setDisconnecting] = useState(false);
  const [removeTarget, setRemoveTarget] = useState<UnifiedSource | null>(null);
  const [removing, setRemoving] = useState(false);

  const [browserOpen, setBrowserOpen] = useState(false);
  const [browseConnectionId, setBrowseConnectionId] = useState<string | null>(
    null,
  );
  const [path, setPath] = useState("");
  const [entries, setEntries] = useState<DropboxEntry[]>([]);
  const [browsing, setBrowsing] = useState(false);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [importing, setImporting] = useState(false);

  const dropboxSources = sources.filter(
    (source) => source.provider === "dropbox",
  );
  const documentCount = dropboxConnections.reduce(
    (total, connection) => total + (connection.document_count || 0),
    0,
  );
  const anyBusy = dropboxSources.some((source) =>
    isSourceBusy(source.syncStatus),
  );
  const hasFailure = dropboxSources.some(
    (source) => normalizeSyncStatus(source.syncStatus) === "failed",
  );

  const reimportMode = Boolean(browseConnectionId);
  const selectedEntries = useMemo(
    () => entries.filter((entry) => selected.has(entry.id || entry.path)),
    [entries, selected],
  );
  const deletedSelected = selectedEntries.filter(
    (entry) =>
      entry.is_pdf &&
      entry.lifecycle_status === "USER_DELETED" &&
      Boolean(entry.id),
  );
  const importableSelected = selectedEntries.filter(
    (entry) =>
      entry.is_pdf &&
      entry.lifecycle_status !== "USER_DELETED" &&
      Boolean(entry.id),
  );

  const loadBrowse = useCallback(
    async (targetPath: string, connectionId: string | null) => {
      if (!dropboxConnected) return;
      setBrowsing(true);
      setSelected(new Set());
      try {
        const params = new URLSearchParams();
        if (targetPath) params.set("path", targetPath);
        if (connectionId) params.set("connection_id", connectionId);
        const query = params.toString() ? `?${params.toString()}` : "";
        const data = await api.get<{
          path: string;
          entries: DropboxEntry[];
        }>(`/api/v1/dropbox/folders${query}`);
        setEntries(data.entries || []);
        setPath(data.path || targetPath || "");
      } catch (error) {
        toast.error(
          error instanceof Error ? error.message : "Could not browse Dropbox",
        );
      } finally {
        setBrowsing(false);
      }
    },
    [dropboxConnected],
  );

  const openRootBrowse = async () => {
    setBrowseConnectionId(null);
    setPath("");
    setEntries([]);
    setBrowserOpen(true);
    await loadBrowse("", null);
  };

  const openConnectionBrowse = async (source: UnifiedSource) => {
    const connection = dropboxConnections.find(
      (candidate) => candidate.id === source.id,
    );
    if (!connection) return;
    setBrowseConnectionId(connection.id);
    setPath(connection.folder_path || "");
    setEntries([]);
    setBrowserOpen(true);
    await loadBrowse(connection.folder_path || "", connection.id);
  };

  const closeBrowser = () => {
    setBrowserOpen(false);
    setBrowseConnectionId(null);
    setSelected(new Set());
    setEntries([]);
    setPath("");
  };

  const handleConnect = async () => {
    setConnecting(true);
    try {
      await connect("dropbox");
    } catch (error) {
      toast.error(
        error instanceof Error
          ? error.message
          : "Failed to start Dropbox connect",
      );
      setConnecting(false);
    }
  };

  const handleDisconnect = async () => {
    setDisconnecting(true);
    try {
      await disconnect("dropbox");
      toast.success("Dropbox disconnected");
      setDisconnectOpen(false);
      closeBrowser();
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Failed to disconnect Dropbox",
      );
    } finally {
      setDisconnecting(false);
    }
  };

  const handleImportLink = async () => {
    const link = linkInput.trim();
    if (!link) {
      toast.message("Paste a Dropbox shared link");
      return;
    }
    setImportingLink(true);
    try {
      await importDropboxLink(link);
      toast.success("Dropbox link import queued");
      setLinkInput("");
      setManageOpen(true);
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Could not import Dropbox link",
      );
    } finally {
      setImportingLink(false);
    }
  };

  const handleImportFolder = async () => {
    if (!dropboxConnected) {
      toast.error("Connect Dropbox to import folders");
      return;
    }
    if (selected.size === 0 && !path) {
      toast.message("Open a folder to import");
      return;
    }
    setImporting(true);
    try {
      const fileIds = importableSelected.map((entry) => entry.id as string);
      await importDropboxFolder(path, fileIds);
      toast.success(
        fileIds.length
          ? `Import queued for ${fileIds.length} PDF${fileIds.length === 1 ? "" : "s"}`
          : "Folder import queued",
      );
      setManageOpen(true);
      closeBrowser();
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Could not import folder",
      );
    } finally {
      setImporting(false);
    }
  };

  const handleReimport = async () => {
    if (!browseConnectionId || deletedSelected.length === 0) {
      toast.message("Select at least one PDF marked Deleted in Genova");
      return;
    }
    setImporting(true);
    try {
      await reimportDropboxFiles(
        browseConnectionId,
        deletedSelected.map((entry) => entry.id as string),
      );
      toast.success("Re-import queued");
      await loadBrowse(path, browseConnectionId);
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Could not re-import files",
      );
    } finally {
      setImporting(false);
    }
  };

  const handleSyncAll = async () => {
    if (!dropboxSources.length) return;
    setSyncingAll(true);
    try {
      const result = await syncAll("dropbox");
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
      toast.success("Dropbox source removed");
      if (browseConnectionId === removeTarget.id) closeBrowser();
      setRemoveTarget(null);
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Could not remove Dropbox source",
      );
    } finally {
      setRemoving(false);
    }
  };

  const toggleSelected = (entry: DropboxEntry) => {
    const key = entry.id || entry.path;
    setSelected((previous) => {
      const next = new Set(previous);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  return (
    <>
      <IntegrationCard
        name="Dropbox"
        description="Bring PDFs from Dropbox folders and shared links into Genova."
        icon={<DropboxMark />}
        status={
          hasFailure ? (
            <StatusPill tone="negative" dot>
              Needs attention
            </StatusPill>
          ) : anyBusy ? (
            <StatusPill tone="accent" dot pulse>
              Syncing
            </StatusPill>
          ) : dropboxConnected ? (
            <StatusPill tone="positive" dot>
              Connected
            </StatusPill>
          ) : dropboxSources.length ? (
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
              {dropboxConnections.length} source
              {dropboxConnections.length === 1 ? "" : "s"}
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
              disabled={syncingAll || anyBusy || dropboxSources.length === 0}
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
            {errors.dropbox ? (
              <SettingsInlineError>{errors.dropbox}</SettingsInlineError>
            ) : null}

            <div className="rounded-lg border border-[var(--gd-border)] bg-[var(--gd-ground)] p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="min-w-0">
                  <p className="text-[13px] font-medium text-[var(--gd-text)]">
                    {dropboxConnected
                      ? dropboxDisplayName
                        ? `Signed in as ${dropboxDisplayName}`
                        : "Dropbox account linked"
                      : "Connect your account"}
                  </p>
                  <p className="mt-0.5 text-[12px] leading-snug text-[var(--gd-muted)]">
                    {dropboxConnected
                      ? "Browse folders to import PDFs and keep them in sync."
                      : "Sign in with Dropbox to browse folders and sync them."}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  {dropboxConnected ? (
                    <>
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={() => void openRootBrowse()}
                      >
                        <FolderOpen className="h-3.5 w-3.5" />
                        Browse folders
                      </Button>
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
                    </>
                  ) : (
                    <Button
                      size="sm"
                      disabled={connecting || !dropboxConfigured}
                      onClick={() => void handleConnect()}
                    >
                      {connecting ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <DropboxMark className="h-4 w-4" />
                      )}
                      Connect
                    </Button>
                  )}
                </div>
              </div>
              {!dropboxConfigured ? (
                <p className="mt-2 text-[11px] text-[var(--gd-warning)]">
                  Dropbox OAuth is not configured on the server. Public shared
                  links still work.
                </p>
              ) : null}
            </div>

            <div className="space-y-2">
              <label
                htmlFor="dropbox-link"
                className="text-[12px] font-medium text-[var(--gd-text)]"
              >
                Import with a shared link
              </label>
              <div className="flex flex-col gap-2 sm:flex-row">
                <input
                  id="dropbox-link"
                  value={linkInput}
                  onChange={(event) => setLinkInput(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") void handleImportLink();
                  }}
                  placeholder="https://www.dropbox.com/scl/fo/…"
                  className={settingsInputClass}
                  disabled={importingLink}
                />
                <Button
                  size="sm"
                  className="h-10 shrink-0"
                  disabled={importingLink || !linkInput.trim()}
                  onClick={() => void handleImportLink()}
                >
                  {importingLink ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <FolderPlus className="h-3.5 w-3.5" />
                  )}
                  Import
                </Button>
              </div>
              <p className="text-[11px] text-[var(--gd-muted)]">
                Works with public shared folder or file links.
              </p>
            </div>

            {manageOpen ? (
              <div className="space-y-2">
                <p className="text-[12px] font-medium text-[var(--gd-text)]">
                  Dropbox sources
                </p>
                {dropboxSources.length ? (
                  <ul className="divide-y divide-[var(--gd-rule)] overflow-hidden rounded-lg border border-[var(--gd-border)]">
                    {dropboxSources.map((source) => (
                      <SourceRow
                        key={source.key}
                        source={source}
                        onRemove={setRemoveTarget}
                        onOpen={
                          dropboxConnected && source.accessMode === "oauth"
                            ? (target) => void openConnectionBrowse(target)
                            : undefined
                        }
                      />
                    ))}
                  </ul>
                ) : (
                  <SettingsEmpty
                    title="No Dropbox sources yet"
                    description="Browse a folder or paste a shared link to import documents."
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
        title="Disconnect Dropbox?"
        description="Folder sources will stop syncing until you reconnect. Documents already imported stay available."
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
        title="Remove Dropbox source?"
        description="This source will stop syncing. Documents already imported remain in your library."
        confirmLabel="Remove source"
        destructive
        loading={removing}
        onConfirm={handleRemove}
      />

      <Dialog
        open={browserOpen}
        onOpenChange={(open) => {
          if (!open) closeBrowser();
        }}
      >
        <DialogContent className="flex max-h-[85vh] w-full flex-col sm:max-w-2xl">
          <DialogHeader>
            <DialogTitle>
              {reimportMode ? "Restore deleted files" : "Browse Dropbox"}
            </DialogTitle>
            <DialogDescription>
              {reimportMode
                ? "Select PDFs you previously deleted in Genova to re-import them."
                : "Open a folder to import its PDFs, or select specific files."}
            </DialogDescription>
          </DialogHeader>

          <div className="flex flex-wrap items-center justify-between gap-2 border-y border-[var(--gd-rule)] py-2">
            <div className="flex min-w-0 items-center gap-1.5">
              <Button
                variant="ghost"
                size="icon-sm"
                title="Back"
                aria-label="Back to parent folder"
                disabled={browsing || !path}
                onClick={() =>
                  void loadBrowse(parentPath(path), browseConnectionId)
                }
              >
                <ChevronLeft className="h-4 w-4" />
              </Button>
              <p className="truncate text-[12px] text-[var(--gd-muted)]">
                {path || "Dropbox"}
              </p>
            </div>
            <div className="flex items-center gap-2">
              {reimportMode ? (
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => {
                    setBrowseConnectionId(null);
                    setPath("");
                    void loadBrowse("", null);
                  }}
                >
                  Exit restore
                </Button>
              ) : null}
              {!reimportMode ? (
                <Button
                  size="sm"
                  disabled={
                    importing || browsing || (!path && importableSelected.length === 0)
                  }
                  onClick={() => void handleImportFolder()}
                >
                  {importing ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <FolderOpen className="h-3.5 w-3.5" />
                  )}
                  {importableSelected.length
                    ? `Import ${importableSelected.length} file${importableSelected.length === 1 ? "" : "s"}`
                    : "Import folder"}
                </Button>
              ) : (
                <Button
                  size="sm"
                  disabled={importing || deletedSelected.length === 0}
                  onClick={() => void handleReimport()}
                >
                  {importing ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <RefreshCw className="h-3.5 w-3.5" />
                  )}
                  Re-import {deletedSelected.length ? `(${deletedSelected.length})` : ""}
                </Button>
              )}
            </div>
          </div>

          <div className="min-h-[180px] flex-1 overflow-y-auto">
            {browsing ? (
              <div className="flex items-center gap-2 py-8 text-[12px] text-[var(--gd-muted)]">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Loading folder…
              </div>
            ) : entries.length === 0 ? (
              <SettingsEmpty
                title={reimportMode ? "No deleted PDFs here" : "This folder is empty"}
                description={
                  reimportMode
                    ? "Switch folders to find PDFs removed from Genova."
                    : "There are no folders or PDFs to import in this location."
                }
              />
            ) : (
              <ul className="divide-y divide-[var(--gd-rule)]">
                {entries.map((entry) => {
                  const key = entry.id || entry.path;
                  const deleted = entry.lifecycle_status === "USER_DELETED";
                  const selectable =
                    entry.is_pdf && (reimportMode ? deleted : true);
                  return (
                    <li
                      key={key}
                      className="flex items-center justify-between gap-3 px-1 py-2"
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        {selectable ? (
                          <input
                            type="checkbox"
                            className="h-3.5 w-3.5 accent-[var(--gd-accent)]"
                            checked={selected.has(key)}
                            onChange={() => toggleSelected(entry)}
                            aria-label={
                              deleted
                                ? `Select ${entry.name} to re-import`
                                : `Select ${entry.name}`
                            }
                          />
                        ) : (
                          <span className="h-3.5 w-3.5" aria-hidden />
                        )}
                        {entry.is_folder ? (
                          <FolderOpen
                            className="h-3.5 w-3.5 shrink-0 text-[var(--gd-muted)]"
                            aria-hidden
                          />
                        ) : (
                          <FileText
                            className="h-3.5 w-3.5 shrink-0 text-[var(--gd-muted)]"
                            aria-hidden
                          />
                        )}
                        {entry.is_folder ? (
                          <button
                            type="button"
                            className="truncate text-left text-[12px] text-[var(--gd-text)] hover:underline"
                            onClick={() =>
                              void loadBrowse(entry.path, browseConnectionId)
                            }
                          >
                            {entry.name}
                          </button>
                        ) : (
                          <span className="truncate text-[12px] text-[var(--gd-text)]">
                            {entry.name}
                            {entry.size ? (
                              <span className="ml-1.5 text-[10px] text-[var(--gd-faint)]">
                                {formatBytes(entry.size)}
                              </span>
                            ) : null}
                          </span>
                        )}
                      </div>
                      <span className="shrink-0 text-[10px]">
                        {deleted ? (
                          <span className="text-[var(--gd-warning)]">
                            Deleted in Genova
                          </span>
                        ) : entry.document_id ? (
                          <span className="text-[var(--gd-positive)]">
                            Imported
                          </span>
                        ) : entry.is_pdf ? (
                          <span className="text-[var(--gd-faint)]">PDF</span>
                        ) : null}
                      </span>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>

          <div className="flex items-center justify-between border-t border-[var(--gd-rule)] pt-3 text-[11px] text-[var(--gd-faint)]">
            <span>
              {selected.size} selected
              {entries.some((entry) => entry.lifecycle_status === "USER_DELETED")
                ? " · select a deleted PDF to restore it"
                : ""}
            </span>
            <Button variant="ghost" size="sm" onClick={closeBrowser}>
              Close
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
