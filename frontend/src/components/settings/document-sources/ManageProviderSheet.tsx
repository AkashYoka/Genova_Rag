"use client";

import { useCallback, useEffect, useState } from "react";
import { FolderOpen, Loader2, RefreshCw, Trash2, Unplug } from "lucide-react";
import { toast } from "sonner";

import { api } from "@/lib/api";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import {
  ConfirmDialog,
  SettingsEmpty,
  SettingsSkeleton,
  formatRelativeTime,
} from "@/components/settings/settings-ui";
import { SourceRow } from "@/components/settings/ConnectedSources";
import {
  useIntegrations,
  type UnifiedSource,
} from "@/components/settings/integrations-context";

import { ConnectionStatusBadge } from "./ConnectionStatusBadge";
import { errorText, plural, providerMeta, type ProviderId, type ProviderStatus } from "./providers";

type OneDriveRow = {
  id: string;
  name: string;
  sync_status: string;
  document_count: number;
  last_synced_at: string | null;
};

type RemoveTarget =
  | { kind: "source"; source: UnifiedSource }
  | { kind: "onedrive"; row: OneDriveRow };

export function ManageProviderSheet({
  provider,
  status,
  connecting,
  onOpenChange,
  onBrowse,
  onReconnect,
  onDisconnect,
  onChanged,
}: {
  provider: ProviderId | null;
  status: ProviderStatus | undefined;
  connecting: boolean;
  onOpenChange: (open: boolean) => void;
  onBrowse: (provider: ProviderId) => void;
  onReconnect: (provider: ProviderId) => void;
  onDisconnect: (provider: ProviderId) => void;
  onChanged: () => void;
}) {
  const integrations = useIntegrations();
  const [oneDriveRows, setOneDriveRows] = useState<OneDriveRow[] | null>(null);
  const [syncingAll, setSyncingAll] = useState(false);
  const [removeTarget, setRemoveTarget] = useState<RemoveTarget | null>(null);
  const [removing, setRemoving] = useState(false);

  const loadOneDrive = useCallback(async () => {
    try {
      const data = await api.listCloudConnections();
      setOneDriveRows(data.onedrive || []);
    } catch (err) {
      setOneDriveRows([]);
      toast.error(errorText(err, "Could not load OneDrive folders"));
    }
  }, []);

  useEffect(() => {
    if (provider !== "onedrive") return;
    void (async () => {
      await loadOneDrive();
    })();
  }, [provider, loadOneDrive]);

  const meta = provider ? providerMeta(provider) : null;
  const Icon = meta?.icon;
  const sources =
    provider && provider !== "onedrive"
      ? integrations.sources.filter((source) => source.provider === provider)
      : [];

  const handleSyncAll = async () => {
    if (!provider || provider === "onedrive") return;
    setSyncingAll(true);
    try {
      const result = await integrations.syncAll(provider);
      toast.success(result.alreadyRunning ? "A sync is already running" : result.message);
    } catch (err) {
      toast.error(errorText(err, "Could not start sync"));
    } finally {
      setSyncingAll(false);
    }
  };

  const handleRemove = async () => {
    if (!removeTarget) return;
    setRemoving(true);
    try {
      if (removeTarget.kind === "source") {
        await integrations.removeSource(removeTarget.source);
      } else {
        await api.removeOneDriveConnection(removeTarget.row.id);
        await loadOneDrive();
      }
      toast.success("Folder removed");
      setRemoveTarget(null);
      onChanged();
    } catch (err) {
      toast.error(errorText(err, "Could not remove folder"));
    } finally {
      setRemoving(false);
    }
  };

  const removeName =
    removeTarget?.kind === "source" ? removeTarget.source.name : removeTarget?.row.name;

  return (
    <>
      <Sheet open={provider !== null} onOpenChange={onOpenChange}>
        <SheetContent
          side="right"
          className="w-full gap-0 bg-[var(--gd-surface)] p-0 text-[var(--gd-text)] sm:max-w-md"
        >
          {meta && Icon ? (
            <>
              <SheetHeader className="border-b border-[var(--gd-rule)] px-5 py-4 pr-12">
                <div className="flex items-center gap-3">
                  <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-[var(--gd-border)] bg-[var(--gd-ground)]">
                    <Icon className="h-[18px] w-[18px]" />
                  </span>
                  <div className="min-w-0">
                    <SheetTitle className="text-[16px] font-semibold text-[var(--gd-text)]">
                      {meta.name}
                    </SheetTitle>
                    <SheetDescription className="truncate text-[12px] text-[var(--gd-muted)]">
                      {status?.email || status?.display_name || "Connected account"}
                    </SheetDescription>
                  </div>
                </div>
                <div className="mt-3 flex flex-wrap items-center gap-2">
                  <ConnectionStatusBadge state={status?.connected ? "connected" : "disconnected"} />
                  <p className="text-[12px] text-[var(--gd-muted)] tabular-nums">
                    {plural(status?.folders ?? 0, "folder")} ·{" "}
                    {plural(status?.documents ?? 0, "document")} imported
                  </p>
                </div>
              </SheetHeader>

              <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
                <div className="mb-2 flex items-center justify-between gap-2">
                  <h4 className="text-[13px] font-medium">Imported folders</h4>
                  {provider !== "onedrive" && sources.length ? (
                    <Button
                      variant="ghost"
                      size="sm"
                      disabled={syncingAll}
                      onClick={() => void handleSyncAll()}
                    >
                      {syncingAll ? <Loader2 className="animate-spin" /> : <RefreshCw />}
                      Sync all
                    </Button>
                  ) : null}
                </div>

                {provider === "onedrive" ? (
                  oneDriveRows === null ? (
                    <SettingsSkeleton rows={2} />
                  ) : oneDriveRows.length ? (
                    <ul className="divide-y divide-[var(--gd-rule)] overflow-hidden rounded-lg border border-[var(--gd-border)]">
                      {oneDriveRows.map((row) => (
                        <li key={row.id} className="flex items-center gap-3 px-4 py-3">
                          <div className="min-w-0 flex-1">
                            <p className="truncate text-[13px] font-medium">{row.name}</p>
                            <p className="mt-0.5 text-[11px] text-[var(--gd-muted)]">
                              {plural(row.document_count, "document")} · Synced{" "}
                              {formatRelativeTime(row.last_synced_at)}
                            </p>
                          </div>
                          <Button
                            variant="ghost"
                            size="icon-sm"
                            aria-label={`Remove ${row.name}`}
                            title="Remove folder"
                            className="text-[var(--gd-muted)] hover:text-[var(--gd-negative)]"
                            onClick={() => setRemoveTarget({ kind: "onedrive", row })}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </Button>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <SettingsEmpty
                      icon={<FolderOpen className="h-4 w-4" />}
                      title="No folders imported yet"
                      description="Import documents from OneDrive and their folder will be listed here."
                    />
                  )
                ) : sources.length ? (
                  <ul className="divide-y divide-[var(--gd-rule)] overflow-hidden rounded-lg border border-[var(--gd-border)]">
                    {sources.map((source) => (
                      <SourceRow
                        key={source.key}
                        source={source}
                        onRemove={(target) => setRemoveTarget({ kind: "source", source: target })}
                      />
                    ))}
                  </ul>
                ) : (
                  <SettingsEmpty
                    icon={<FolderOpen className="h-4 w-4" />}
                    title="No folders imported yet"
                    description={`Import documents from ${meta.name} and their folder will be listed here.`}
                  />
                )}
              </div>

              <div className="grid gap-2 border-t border-[var(--gd-rule)] px-5 py-3">
                <Button className="w-full" onClick={() => provider && onBrowse(provider)}>
                  <FolderOpen />
                  Back to files
                </Button>
                <div className="grid grid-cols-2 gap-2">
                  <Button
                    variant="outline"
                    disabled={connecting}
                    onClick={() => provider && onReconnect(provider)}
                  >
                    {connecting ? <Loader2 className="animate-spin" /> : <RefreshCw />}
                    Reconnect
                  </Button>
                  <Button
                    variant="outline"
                    className="text-[var(--gd-muted)] hover:border-[color-mix(in_oklab,var(--gd-negative)_35%,var(--gd-border))] hover:text-[var(--gd-negative)]"
                    onClick={() => provider && onDisconnect(provider)}
                  >
                    <Unplug />
                    Disconnect
                  </Button>
                </div>
              </div>
            </>
          ) : null}
        </SheetContent>
      </Sheet>

      <ConfirmDialog
        open={removeTarget !== null}
        onOpenChange={(open) => {
          if (!open) setRemoveTarget(null);
        }}
        title="Remove folder?"
        description={
          <>
            <span className="font-medium text-[var(--gd-text)]">{removeName}</span> will stop
            syncing. Documents already imported stay in your library.
          </>
        }
        confirmLabel="Remove folder"
        destructive
        loading={removing}
        onConfirm={handleRemove}
      />
    </>
  );
}
