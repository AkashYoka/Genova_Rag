"use client";

import { Building2, UserRound } from "lucide-react";

import { useAuth } from "@/lib/auth";
import {
  MetaItem,
  SettingsCard,
  StatusPill,
} from "@/components/settings/settings-ui";

/**
 * Desk is personal today. Backend workspace APIs exist, but the product UI
 * does not yet expose team membership — so this section stays scoped.
 */
export default function WorkspaceSettings() {
  const { user } = useAuth();
  const isAdmin = user?.is_admin || user?.role === "admin";

  return (
    <div className="space-y-4">
      <SettingsCard
        title="Your desk"
        description="Genova currently runs as a personal document workspace for your signed-in account."
      >
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start">
          <div
            className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl border border-[var(--gd-border)] bg-[var(--gd-ground)] text-[var(--gd-muted)]"
            aria-hidden
          >
            <Building2 className="h-5 w-5" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-[15px] font-semibold tracking-tight text-[var(--gd-text)]">
                Personal workspace
              </h3>
              <StatusPill tone="neutral" dot>
                Single-user desk
              </StatusPill>
            </div>
            <p className="mt-1.5 text-[13px] leading-relaxed text-[var(--gd-muted)]">
              Documents, chat sessions, sticky notes, and connected sources stay
              private to{" "}
              <span className="font-medium text-[var(--gd-text)]">
                {user?.email || "your account"}
              </span>
              . Team invites and shared workspaces are not enabled in this UI.
            </p>
          </div>
        </div>

        <dl className="mt-5 grid grid-cols-1 gap-x-8 gap-y-5 border-t border-[var(--gd-rule)] pt-5 sm:grid-cols-2">
          <MetaItem
            label="Owner"
            value={
              <span className="inline-flex items-center gap-1.5">
                <UserRound className="h-3.5 w-3.5 text-[var(--gd-muted)]" />
                {user?.username || "—"}
              </span>
            }
          />
          <MetaItem
            label="Your role"
            value={isAdmin ? "Admin" : "Member"}
          />
          <MetaItem label="Visibility" value="Private to this account" />
          <MetaItem
            label="Team features"
            value="Not available in this deployment"
          />
        </dl>
      </SettingsCard>
    </div>
  );
}
