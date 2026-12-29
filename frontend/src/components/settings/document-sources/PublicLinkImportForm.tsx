"use client";

import { useState, type FormEvent } from "react";
import { Link2, Loader2 } from "lucide-react";

import { api } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { settingsInputClass } from "@/components/settings/settings-ui";

import { FolderBrowser } from "./FolderBrowser";
import {
  detectProviderFromUrl,
  errorText,
  providerMeta,
  validatePublicLinkUrl,
  type ProviderId,
} from "./providers";

type OpenedLink = {
  provider: ProviderId;
  folderId: string;
  folderName: string;
  publicUrl: string;
};

export function PublicLinkImportForm({
  onImported,
}: {
  onImported: () => void;
}) {
  const [link, setLink] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [inspecting, setInspecting] = useState(false);
  const [opened, setOpened] = useState<OpenedLink | null>(null);

  const trimmed = link.trim();
  const detected = trimmed ? detectProviderFromUrl(trimmed) : null;

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const result = validatePublicLinkUrl(link);
    if ("error" in result) {
      setError(result.error);
      return;
    }
    setInspecting(true);
    setError(null);
    try {
      const data = await api.inspectCloudPublicLink(trimmed, result.provider);
      setOpened({
        provider: data.provider,
        folderId: data.folder_id || "",
        folderName: data.folder_name || "Shared folder",
        publicUrl: data.public_url,
      });
    } catch (err) {
      setError(
        errorText(
          err,
          "We couldn't open that link. Make sure sharing is set to “Anyone with the link”.",
        ),
      );
    } finally {
      setInspecting(false);
    }
  };

  if (opened) {
    const meta = providerMeta(opened.provider);
    const Icon = meta.icon;
    return (
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="flex min-w-0 items-center gap-2 text-[13px] text-[var(--gd-muted)]">
            <Icon className="h-3.5 w-3.5 shrink-0" />
            <span className="truncate">
              Shared {meta.name} ·{" "}
              <span className="font-medium text-[var(--gd-text)]">{opened.folderName}</span>
            </span>
          </p>
          <Button variant="ghost" size="sm" onClick={() => setOpened(null)}>
            Use a different link
          </Button>
        </div>
        <FolderBrowser
          key={opened.publicUrl}
          provider={opened.provider}
          accessMode="public"
          rootId={opened.folderId}
          rootName={opened.folderName}
          publicUrl={opened.publicUrl}
          onImported={onImported}
        />
      </div>
    );
  }

  return (
    <form onSubmit={(event) => void handleSubmit(event)} noValidate className="space-y-3">
      <div>
        <h2 className="text-[15px] font-semibold text-[var(--gd-text)]">Import from Shared Link</h2>
        <p className="mt-1 text-[13px] text-[var(--gd-muted)]">
          Paste a publicly accessible folder or document URL.
        </p>
      </div>

      <div className="space-y-1.5">
        <label htmlFor="public-link-url" className="sr-only">
          Shared folder or document URL
        </label>
        <div className="flex flex-col gap-2 sm:flex-row">
          <div className="relative min-w-0 flex-1">
            <Link2
              className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-[var(--gd-faint)]"
              aria-hidden
            />
            <input
              id="public-link-url"
              type="url"
              inputMode="url"
              autoComplete="off"
              spellCheck={false}
              value={link}
              onChange={(event) => {
                setLink(event.target.value);
                if (error) setError(null);
              }}
              placeholder="Paste your shared link here"
              aria-invalid={Boolean(error)}
              aria-describedby={error ? "public-link-error" : detected ? "public-link-detected" : undefined}
              className={`${settingsInputClass} pl-9 ${
                error ? "border-[var(--gd-negative)] focus-visible:border-[var(--gd-negative)]" : ""
              }`}
              disabled={inspecting}
            />
          </div>
          <Button type="submit" className="h-10 w-full sm:w-auto" disabled={inspecting}>
            {inspecting ? <Loader2 className="animate-spin" /> : null}
            {inspecting ? "Opening link…" : "Import from Link"}
          </Button>
        </div>
        {error ? (
          <p id="public-link-error" role="alert" className="text-[12px] text-[var(--gd-negative)]">
            {error}
          </p>
        ) : detected ? (
          <p id="public-link-detected" className="text-[12px] text-[var(--gd-muted)]">
            {providerMeta(detected).name} link
          </p>
        ) : null}
      </div>
    </form>
  );
}
