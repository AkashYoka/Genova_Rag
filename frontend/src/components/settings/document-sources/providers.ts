import type { ComponentType } from "react";

import {
  DropboxMark,
  GoogleDriveMark,
  OneDriveMark,
} from "@/components/settings/IntegrationProviderCard";

export type ProviderId = "drive" | "dropbox" | "onedrive";
export type ImportMethod = "oauth" | "public";

export type ProviderStatus = {
  provider: ProviderId;
  connected: boolean;
  configured: boolean;
  display_name: string | null;
  email: string | null;
  folders: number;
  documents: number;
};

export type ProviderMeta = {
  id: ProviderId;
  name: string;
  shortName: string;
  icon: ComponentType<{ className?: string }>;
  /** Folder id the provider's browse API treats as the account root. */
  rootId: string;
};

export const PROVIDERS: ProviderMeta[] = [
  { id: "drive", name: "Google Drive", shortName: "Drive", icon: GoogleDriveMark, rootId: "root" },
  { id: "dropbox", name: "Dropbox", shortName: "Dropbox", icon: DropboxMark, rootId: "" },
  { id: "onedrive", name: "Microsoft OneDrive", shortName: "OneDrive", icon: OneDriveMark, rootId: "" },
];

export function providerMeta(id: ProviderId): ProviderMeta {
  return PROVIDERS.find((entry) => entry.id === id) ?? PROVIDERS[0];
}

export function validatePublicLinkUrl(
  value: string,
): { error: string } | { provider: ProviderId } {
  const url = value.trim();
  if (!url) return { error: "Paste a link to a shared folder or file." };
  if (!/^https?:\/\//i.test(url)) {
    return { error: "That doesn't look like a link. It should start with https://" };
  }
  const provider = detectProviderFromUrl(url);
  if (!provider) {
    return { error: "Only Google Drive, Dropbox, and OneDrive links are supported." };
  }
  return { provider };
}

export function detectProviderFromUrl(url: string): ProviderId | null {
  try {
    const host = new URL(url).hostname.toLowerCase();
    if (host === "drive.google.com" || host === "docs.google.com") return "drive";
    if (host === "dropbox.com" || host === "www.dropbox.com") return "dropbox";
    if (
      host === "1drv.ms" ||
      host === "onedrive.live.com" ||
      host.endsWith(".sharepoint.com")
    ) {
      return "onedrive";
    }
    return null;
  } catch {
    return null;
  }
}

export function plural(count: number, word: string): string {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}

export function formatBytes(size?: number | null): string {
  if (!size || size <= 0) return "—";
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatDate(value?: string | null): string {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return date.toLocaleDateString();
}

export function errorText(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}
