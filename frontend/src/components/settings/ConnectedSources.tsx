"use client";

import { useState } from "react";
import {
  ExternalLink,
  FolderOpen,
  Loader2,
  RefreshCw,
  Trash2,
} from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import {
  StatusPill,
  formatRelativeTime,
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
