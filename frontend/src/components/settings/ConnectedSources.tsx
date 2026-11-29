"use client";

import { useMemo, useState } from "react";
import {
  ChevronDown,
  ExternalLink,
  FolderOpen,
  Loader2,
  RefreshCw,
  Search,
  Trash2,
} from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import {
  ConfirmDialog,
  SettingsCard,
  SettingsEmpty,
  SettingsInlineError,
  SettingsSkeleton,
  StatusPill,
  formatRelativeTime,
  settingsInputClass,
  type StatusTone,
} from "@/components/settings/settings-ui";
import {
  isSourceBusy,
  normalizeSyncStatus,
  syncStatusLabel,
  useIntegrations,
  type UnifiedSource,
} from "@/components/settings/integrations-context";
import {
  DropboxMark,
  GoogleDriveMark,
} from "@/components/settings/IntegrationProviderCard";

export function sourceTone(source: UnifiedSource): StatusTone {
  const status = normalizeSyncStatus(source.syncStatus);
  if (status === "failed") return "negative";
  if (status === "processing" || status === "queued") return "accent";
  if (status === "completed") return "positive";
  return "neutral";
}

export function SourceRow({
  source,
  onRemove,
  onOpen,
  syncing,
}: {
  source: UnifiedSource;
  onRemove?: (source: UnifiedSource) => void;
  onOpen?: (source: UnifiedSource) => void;
  syncing?: boolean;
}) {
  const busy = isSourceBusy(source.syncStatus);
  const { syncSource } = useIntegrations();
  const [localSyncing, setLocalSyncing] = useState(false);
  const isSyncing = syncing || localSyncing;

  const handleSync = async () => {
    setLocalSyncing(true);
    try {
      const result = await syncSource(source);
      toast.success(result.alreadyRunning ? "Sync already running" : "Sync queued");
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Could not start sync",
      );
    } finally {
      setLocalSyncing(false);
    }
  };

  return (
    <li className="flex flex-wrap items-center gap-3 px-4 py-3 sm:flex-nowrap">
      <div
        className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[var(--gd-border)] bg-[var(--gd-ground)]"
        aria-hidden
      >
        {source.provider === "drive" ? (
          <GoogleDriveMark className="h-4 w-4" />
        ) : (
          <DropboxMark className="h-4 w-4" />
        )}
      </div>

      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <p className="truncate text-[13px] font-medium text-[var(--gd-text)]">
            {source.name}
          </p>
          <StatusPill tone={sourceTone(source)} dot pulse={busy}>
            {syncStatusLabel(source.syncStatus)}
          </StatusPill>
        </div>
        <p className="mt-0.5 flex flex-wrap items-center gap-x-1.5 text-[11px] text-[var(--gd-muted)]">
          <span>
            {source.provider === "drive" ? "Google Drive" : "Dropbox"} ·{" "}
            {source.accessMode === "oauth"
              ? "Connected account"
              : source.accessMode === "link"
                ? "Shared link"
                : "Public link"}
          </span>
          <span aria-hidden>·</span>
          <span>
            {source.documentCount} document
            {source.documentCount === 1 ? "" : "s"}
          </span>
          <span aria-hidden>·</span>
          <span>Synced {formatRelativeTime(source.lastSyncedAt)}</span>
        </p>
        {source.lastError ? (
          <p className="mt-1 line-clamp-2 text-[11px] text-[var(--gd-negative)]">
            {source.lastError}
          </p>
        ) : null}
      </div>

      <div className="ml-auto flex shrink-0 items-center gap-1">
        {source.url ? (
          <a
            href={source.url}
            target="_blank"
            rel="noopener noreferrer"
            title="Open source folder"
            aria-label={`Open ${source.name}`}
            className="inline-flex h-8 w-8 items-center justify-center rounded-md text-[var(--gd-muted)] transition-colors hover:bg-[var(--gd-raised)] hover:text-[var(--gd-text)]"
          >
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
        ) : onOpen ? (
          <Button
            variant="ghost"
            size="icon-sm"
            title="Browse source"
            aria-label={`Browse ${source.name}`}
            onClick={() => onOpen(source)}
          >
            <FolderOpen className="h-3.5 w-3.5" />
          </Button>
        ) : null}
        <Button
          variant="ghost"
          size="icon-sm"
          title={busy ? "Sync in progress" : "Sync now"}
          aria-label={`Sync ${source.name}`}
          disabled={busy || isSyncing}
          onClick={() => void handleSync()}
        >
          {busy || isSyncing ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <RefreshCw className="h-3.5 w-3.5" />
          )}
        </Button>
        {onRemove ? (
          <Button
            variant="ghost"
            size="icon-sm"
            title="Remove source"
            aria-label={`Remove ${source.name}`}
            className="text-[var(--gd-muted)] hover:text-[var(--gd-negative)]"
            onClick={() => onRemove(source)}
          >
            <Trash2 className="h-3.5 w-3.5" />
          </Button>
        ) : null}
      </div>
    </li>
  );
}

export default function ConnectedSources() {
  const { sources, loading, errors, refresh, refreshing } = useIntegrations();
  const [query, setQuery] = useState("");
  const [removeTarget, setRemoveTarget] = useState<UnifiedSource | null>(null);
  const [removing, setRemoving] = useState(false);
  // `true` means the group panel is open (expanded).
  const [openGroups, setOpenGroups] = useState<Record<string, boolean>>({
    drive: true,
    dropbox: true,
  });
  const { removeSource } = useIntegrations();

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return sources;
    return sources.filter(
      (source) =>
        source.name.toLowerCase().includes(needle) ||
        source.provider.includes(needle),
    );
  }, [sources, query]);

  const groups = useMemo(
    () => [
      {
        id: "drive",
        label: "Google Drive",
        items: filtered.filter((source) => source.provider === "drive"),
      },
      {
        id: "dropbox",
        label: "Dropbox",
        items: filtered.filter((source) => source.provider === "dropbox"),
      },
    ],
    [filtered],
  );

  const handleRemove = async () => {
    if (!removeTarget) return;
    setRemoving(true);
    try {
      await removeSource(removeTarget);
      toast.success("Source removed");
      setRemoveTarget(null);
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Could not remove source",
      );
    } finally {
      setRemoving(false);
    }
  };

  return (
    <SettingsCard
      title="Connected sources"
      description="Folders and links feeding documents into Genova. Removing a source stops future syncs; documents already imported stay in your library."
      action={
        <Button
          variant="outline"
          size="sm"
          disabled={refreshing}
          onClick={() => void refresh()}
        >
          {refreshing ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <RefreshCw className="h-3.5 w-3.5" />
          )}
          Refresh
        </Button>
      }
    >
      {loading ? (
        <SettingsSkeleton rows={3} />
      ) : errors.drive || errors.dropbox ? (
        <SettingsInlineError>
          {errors.drive ?? errors.dropbox}
        </SettingsInlineError>
      ) : sources.length === 0 ? (
        <SettingsEmpty
          icon={<FolderOpen className="h-4 w-4" />}
          title="No sources connected yet"
          description="Connect a Google Drive or Dropbox account, or import a public link to start syncing documents."
        />
      ) : (
        <div className="space-y-4">
          <div className="relative">
            <Search
              className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-[var(--gd-faint)]"
              aria-hidden
            />
            <input
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search sources"
              aria-label="Search connected sources"
              className={`${settingsInputClass} pl-9`}
            />
          </div>

          {filtered.length === 0 ? (
            <p className="rounded-lg border border-dashed border-[var(--gd-border)] px-4 py-6 text-center text-[12px] text-[var(--gd-muted)]">
              No sources match “{query}”.
            </p>
          ) : (
            groups
              .filter((group) => group.items.length > 0)
              .map((group) => {
                const open = openGroups[group.id] ?? true;
                return (
                  <div
                    key={group.id}
                    className="overflow-hidden rounded-lg border border-[var(--gd-border)]"
                  >
                    <button
                      type="button"
                      className="flex w-full items-center justify-between gap-2 bg-[var(--gd-ground)] px-4 py-2.5 text-left"
                      aria-expanded={open}
                      onClick={() =>
                        setOpenGroups((previous) => ({
                          ...previous,
                          [group.id]: !open,
                        }))
                      }
                    >
                      <span className="flex items-center gap-2 text-[12px] font-medium text-[var(--gd-text)]">
                        {group.id === "drive" ? (
                          <GoogleDriveMark className="h-3.5 w-3.5" />
                        ) : (
                          <DropboxMark className="h-3.5 w-3.5" />
                        )}
                        {group.label}
                        <span className="rounded-full bg-[var(--gd-raised)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--gd-muted)]">
                          {group.items.length}
                        </span>
                      </span>
                      <ChevronDown
                        className={`h-3.5 w-3.5 text-[var(--gd-muted)] transition-transform ${open ? "rotate-180" : ""}`}
                      />
                    </button>
                    {open ? (
                      <ul className="divide-y divide-[var(--gd-rule)] bg-[var(--gd-surface)]">
                        {group.items.map((source) => (
                          <SourceRow
                            key={source.key}
                            source={source}
                            onRemove={setRemoveTarget}
                          />
                        ))}
                      </ul>
                    ) : null}
                  </div>
                );
              })
          )}
        </div>
      )}

      <ConfirmDialog
        open={Boolean(removeTarget)}
        onOpenChange={(open) => {
          if (!open) setRemoveTarget(null);
        }}
        title="Remove source?"
        description={
          <>
            <span className="font-medium text-[var(--gd-text)]">
              {removeTarget?.name}
            </span>{" "}
            will stop syncing. Documents already imported remain available in
            your library.
          </>
        }
        confirmLabel="Remove source"
        destructive
        loading={removing}
        onConfirm={handleRemove}
      />
    </SettingsCard>
  );
}
