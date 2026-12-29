"use client";

import { useState } from "react";
import { RefreshCw } from "lucide-react";

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { ImportDocumentsSection } from "@/components/settings/document-sources/ImportDocumentsSection";
import type { ImportSource } from "@/components/settings/document-sources/ProviderSelector";
import { PROVIDERS } from "@/components/settings/document-sources/providers";
import { useCloudSources } from "@/components/settings/document-sources/useCloudSources";

const iconButtonClass =
  "inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--gd-border)] bg-[var(--gd-surface)] text-[var(--gd-muted)] outline-none transition-colors hover:bg-[var(--gd-raised)] hover:text-[var(--gd-text)] focus-visible:ring-2 focus-visible:ring-[color-mix(in_oklab,var(--gd-accent)_35%,transparent)] disabled:opacity-50";

export default function DocumentSourcesPage() {
  const cloud = useCloudSources();
  const [sourceOverride, setSourceOverride] = useState<ImportSource | null>(null);
  const connectedDefault =
    PROVIDERS.find((entry) => cloud.statusFor(entry.id)?.connected)?.id ?? "drive";
  const source = sourceOverride ?? connectedDefault;

  return (
    <div className="space-y-5">
      <header className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <nav aria-label="Breadcrumb" className="text-[12px] text-[var(--gd-faint)]">
            <ol className="flex items-center gap-1.5">
              <li>Settings</li>
              <li aria-hidden>/</li>
              <li aria-current="page" className="text-[var(--gd-muted)]">
                Integrations
              </li>
            </ol>
          </nav>
          <h1 className="mt-1 text-[24px] leading-tight font-semibold tracking-tight text-[var(--gd-text)] sm:text-[26px]">
            Document Sources
          </h1>
          <p className="mt-1 text-[14px] text-[var(--gd-muted)]">
            Import documents from your cloud storage or a shared link into Genova.
          </p>
        </div>
        <Tooltip>
          <TooltipTrigger
            type="button"
            className={`${iconButtonClass} mt-5`}
            aria-label="Refresh connections"
            disabled={cloud.refreshing}
            onClick={() => void cloud.refreshAll()}
          >
            <RefreshCw className={cloud.refreshing ? "h-4 w-4 animate-spin" : "h-4 w-4"} />
          </TooltipTrigger>
          <TooltipContent side="bottom">Refresh connections</TooltipContent>
        </Tooltip>
      </header>

      <ImportDocumentsSection
        cloud={cloud}
        source={source}
        onSourceChange={setSourceOverride}
      />
    </div>
  );
}
