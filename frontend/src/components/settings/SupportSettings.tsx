"use client";

import { ExternalLink, Info, LifeBuoy } from "lucide-react";

import { API_BASE } from "@/lib/api";
import {
  SettingsCard,
  StatusPill,
} from "@/components/settings/settings-ui";

const APP_VERSION = process.env.NEXT_PUBLIC_APP_VERSION || "0.1.0";
const REPOSITORY_URL = "https://github.com/AkashYoka/Genova_Rag";

const FAQ = [
  {
    question: "How do I add documents from Google Drive or Dropbox?",
    answer:
      "Open Integrations and either connect your account to browse folders, or paste a public or shared folder link. Genova queues the import and shows sync progress on the source.",
  },
  {
    question: "Why does a source show Needs attention?",
    answer:
      "The last sync failed, usually because the source was disconnected, the link was revoked, or the provider was unreachable. Retry the sync, or reconnect the account under Connected accounts.",
  },
  {
    question: "Does removing a source delete my documents?",
    answer:
      "No. Removing a source stops future syncs. Documents already imported remain in your library and stay searchable.",
  },
  {
    question: "What happens when I change my password?",
    answer:
      "Your new password is hashed on the server and every active session is signed out. Sign in again with the new password afterwards.",
  },
];

export function HelpSettings() {
  return (
    <div className="space-y-4">
      <SettingsCard
        title="Help & support"
        description="Guides for the parts of Genova you are configuring here."
      >
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <a
            href={`${API_BASE}/docs`}
            target="_blank"
            rel="noopener noreferrer"
            className="group flex items-start gap-3 rounded-lg border border-[var(--gd-border)] bg-[var(--gd-ground)] p-3 transition hover:border-[var(--gd-faint)]"
          >
            <span
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[var(--gd-raised)] text-[var(--gd-muted)]"
              aria-hidden
            >
              <LifeBuoy className="h-4 w-4" />
            </span>
            <span className="min-w-0">
              <span className="flex items-center gap-1 text-[13px] font-medium text-[var(--gd-text)]">
                API reference
                <ExternalLink className="h-3 w-3 text-[var(--gd-faint)]" />
              </span>
              <span className="mt-0.5 block text-[11px] leading-snug text-[var(--gd-muted)]">
                Browse the live OpenAPI documentation served by this deployment.
              </span>
            </span>
          </a>

          <a
            href={REPOSITORY_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="group flex items-start gap-3 rounded-lg border border-[var(--gd-border)] bg-[var(--gd-ground)] p-3 transition hover:border-[var(--gd-faint)]"
          >
            <span
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[var(--gd-raised)] text-[var(--gd-muted)]"
              aria-hidden
            >
              <Info className="h-4 w-4" />
            </span>
            <span className="min-w-0">
              <span className="flex items-center gap-1 text-[13px] font-medium text-[var(--gd-text)]">
                Project repository
                <ExternalLink className="h-3 w-3 text-[var(--gd-faint)]" />
              </span>
              <span className="mt-0.5 block text-[11px] leading-snug text-[var(--gd-muted)]">
                Source code, setup steps, and issue tracking for Genova.
              </span>
            </span>
          </a>
        </div>
      </SettingsCard>

      <SettingsCard
        title="Frequently asked"
        description="Common questions about sources, sync, and account security."
      >
        <div className="divide-y divide-[var(--gd-rule)]">
          {FAQ.map((item) => (
            <details key={item.question} className="group py-3 first:pt-0 last:pb-0">
              <summary className="flex cursor-pointer list-none items-center justify-between gap-3 text-[13px] font-medium text-[var(--gd-text)]">
                {item.question}
                <span className="text-[var(--gd-faint)] transition-transform group-open:rotate-45">
                  +
                </span>
              </summary>
              <p className="mt-2 text-[12px] leading-relaxed text-[var(--gd-muted)]">
                {item.answer}
              </p>
            </details>
          ))}
        </div>
      </SettingsCard>

      <p className="px-1 text-[12px] leading-relaxed text-[var(--gd-muted)]">
        For account-specific problems, contact the administrator of this Genova
        deployment.
      </p>
    </div>
  );
}

export function AboutSettings() {
  return (
    <div className="space-y-4">
      <SettingsCard>
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start">
          <div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl bg-[var(--gd-text)] text-[20px] font-semibold text-[var(--gd-ground)]">
            G
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-[18px] font-semibold tracking-tight text-[var(--gd-text)]">
                Genova
              </h2>
              <StatusPill tone="neutral">v{APP_VERSION}</StatusPill>
            </div>
            <p className="mt-1 text-[13px] leading-relaxed text-[var(--gd-muted)]">
              AI-powered document intelligence. Upload complex PDFs, connect
              document sources, and ask questions answered with retrieval and
              page-level citations.
            </p>
          </div>
        </div>

        <dl className="mt-5 grid grid-cols-1 gap-x-8 gap-y-4 border-t border-[var(--gd-rule)] pt-4 sm:grid-cols-2">
          <div>
            <dt className="text-[11px] font-medium tracking-wide text-[var(--gd-faint)] uppercase">
              Application
            </dt>
            <dd className="mt-1 text-[13px] text-[var(--gd-text)]">
              Genova document workspace
            </dd>
          </div>
          <div>
            <dt className="text-[11px] font-medium tracking-wide text-[var(--gd-faint)] uppercase">
              Version
            </dt>
            <dd className="mt-1 text-[13px] text-[var(--gd-text)]">
              {APP_VERSION}
            </dd>
          </div>
          <div>
            <dt className="text-[11px] font-medium tracking-wide text-[var(--gd-faint)] uppercase">
              API endpoint
            </dt>
            <dd className="mt-1 truncate text-[13px] text-[var(--gd-text)]">
              {API_BASE}
            </dd>
          </div>
          <div>
            <dt className="text-[11px] font-medium tracking-wide text-[var(--gd-faint)] uppercase">
              Source
            </dt>
            <dd className="mt-1 text-[13px]">
              <a
                href={REPOSITORY_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-[var(--gd-accent)] hover:underline"
              >
                Genova_Rag
                <ExternalLink className="h-3 w-3" />
              </a>
            </dd>
          </div>
        </dl>
      </SettingsCard>
    </div>
  );
}
