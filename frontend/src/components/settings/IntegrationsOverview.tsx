"use client";

import {
  AlertTriangle,
  FileText,
  FolderSync,
  Link2,
  Loader2,
} from "lucide-react";

import {
  SettingsCard,
  SettingsEmpty,
  SettingsInlineError,
  StatusPill,
  formatRelativeTime,
} from "@/components/settings/settings-ui";
import {
  normalizeSyncStatus,
  syncStatusLabel,
  useIntegrations,
} from "@/components/settings/integrations-context";
import { sourceTone } from "@/components/settings/ConnectedSources";
import {
  DropboxMark,
  GoogleDriveMark,
} from "@/components/settings/IntegrationProviderCard";

function KpiTile({
  label,
  value,
  caption,
  icon,
  tone = "neutral",
}: {
  label: string;
  value: string;
  caption: string;
  icon: React.ReactNode;
  tone?: "neutral" | "warning";
}) {
  return (
    <div className="rounded-xl border border-[var(--gd-border)] bg-[var(--gd-surface)] p-4">
      <div className="flex items-center justify-between gap-2">
        <p className="text-[12px] font-medium text-[var(--gd-muted)]">
          {label}
        </p>
        <span
          className={
            tone === "warning"
              ? "text-[var(--gd-warning)]"
              : "text-[var(--gd-faint)]"
          }
          aria-hidden
        >
          {icon}
        </span>
      </div>
      <p className="mt-2 text-[26px] leading-none font-semibold tracking-tight text-[var(--gd-text)]">
        {value}
      </p>
      <p className="mt-2 text-[11px] text-[var(--gd-muted)]">{caption}</p>
    </div>
  );
}

export default function IntegrationsOverview() {
  const {
    summary,
    sources,
    recentSources,
    errors,
    loading,
    refreshing,
  } = useIntegrations();

  const attentionSources = sources.filter(
    (source) => normalizeSyncStatus(source.syncStatus) === "failed",
  );

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <KpiTile
          label="Connected services"
          value={`${summary.connectedServices}/2`}
          caption="Drive and Dropbox account links"
          icon={<Link2 className="h-4 w-4" />}
        />
        <KpiTile
          label="Connected sources"
          value={String(summary.totalSources)}
          caption="Folders and imported links"
          icon={<FolderSync className="h-4 w-4" />}
        />
        <KpiTile
          label="Indexed documents"
          value={String(summary.totalDocuments)}
          caption="Imported from connected sources"
          icon={<FileText className="h-4 w-4" />}
        />
        <KpiTile
          label="Needs attention"
          value={String(summary.needsAttention)}
          caption={
            summary.syncing
              ? `${summary.syncing} source${summary.syncing === 1 ? "" : "s"} syncing`
              : "Sources without sync errors"
          }
          icon={<AlertTriangle className="h-4 w-4" />}
          tone={summary.needsAttention > 0 ? "warning" : "neutral"}
        />
      </div>

      {refreshing && !loading ? (
        <p className="flex items-center gap-2 text-[11px] text-[var(--gd-muted)]">
          <Loader2 className="h-3 w-3 animate-spin" /> Refreshing integration
          status…
        </p>
      ) : null}

      {errors.drive || errors.dropbox ? (
        <SettingsInlineError>
          {[errors.drive, errors.dropbox].filter(Boolean).join(" · ")}
        </SettingsInlineError>
      ) : null}

      {attentionSources.length > 0 ? (
        <SettingsCard
          title="Sync issues"
          description="These sources could not complete their last sync. Retry from the source list, or reconnect the account."
        >
          <ul className="divide-y divide-[var(--gd-rule)]">
            {attentionSources.map((source) => (
              <li
                key={source.key}
                className="flex flex-wrap items-start justify-between gap-2 py-3 first:pt-0 last:pb-0"
              >
                <div className="min-w-0">
                  <p className="text-[13px] font-medium text-[var(--gd-text)]">
                    {source.name}
                  </p>
                  <p className="mt-0.5 text-[11px] text-[var(--gd-negative)]">
                    {source.lastError || "Last sync failed"}
                  </p>
                </div>
                <StatusPill tone="negative" dot>
                  Needs attention
                </StatusPill>
              </li>
            ))}
          </ul>
        </SettingsCard>
      ) : null}

      <SettingsCard
        title="Recent sync activity"
        description="The latest completed source syncs across your connections."
      >
        {recentSources.length === 0 ? (
          <SettingsEmpty
            icon={<FolderSync className="h-4 w-4" />}
            title="No sync history yet"
            description="Sync a connected source and its last update will appear here."
          />
        ) : (
          <ul className="divide-y divide-[var(--gd-rule)]">
            {recentSources.map((source) => (
              <li
                key={source.key}
                className="flex flex-wrap items-center gap-3 py-3 first:pt-0 last:pb-0"
              >
                <span
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[var(--gd-border)] bg-[var(--gd-ground)]"
                  aria-hidden
                >
                  {source.provider === "drive" ? (
                    <GoogleDriveMark className="h-4 w-4" />
                  ) : (
                    <DropboxMark className="h-4 w-4" />
                  )}
                </span>
                <div className="min-w-0 flex-1">
                  <p className="truncate text-[13px] font-medium text-[var(--gd-text)]">
                    {source.name}
                  </p>
                  <p className="text-[11px] text-[var(--gd-muted)]">
                    {source.provider === "drive" ? "Google Drive" : "Dropbox"} ·{" "}
                    {formatRelativeTime(source.lastSyncedAt)}
                  </p>
                </div>
                <StatusPill tone={sourceTone(source)} dot>
                  {syncStatusLabel(source.syncStatus)}
                </StatusPill>
              </li>
            ))}
          </ul>
        )}
      </SettingsCard>
    </div>
  );
}
