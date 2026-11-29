"use client";

import { useMemo, useState } from "react";
import { format } from "date-fns";
import { CheckCircle2, Loader2, Mail, Pencil, ShieldCheck } from "lucide-react";
import { toast } from "sonner";

import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { Button } from "@/components/ui/button";
import {
  MetaItem,
  SettingsCard,
  SettingsField,
  StatusPill,
  settingsInputClass,
} from "@/components/settings/settings-ui";

function initials(username: string) {
  const cleaned = username.trim();
  if (!cleaned) return "?";
  const parts = cleaned.split(/[\s._-]+/).filter(Boolean);
  if (parts.length >= 2) {
    return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
  }
  return cleaned.slice(0, 2).toUpperCase();
}

function formatDate(value?: string | null) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return format(date, "MMM d, yyyy");
}

export default function ProfileSettings() {
  const { user, setUser } = useAuth();
  const [editing, setEditing] = useState(false);
  const [saving, setSaving] = useState(false);
  const [username, setUsername] = useState(user?.username || "");
  const [email, setEmail] = useState(user?.email || "");
  const [errors, setErrors] = useState<{ username?: string; email?: string }>(
    {},
  );

  const isAdmin = user?.is_admin || user?.role === "admin";
  const roleLabel = isAdmin ? "Admin" : "Member";

  const profileChanged = useMemo(() => {
    return (
      username.trim() !== (user?.username || "") ||
      email.trim() !== (user?.email || "")
    );
  }, [username, email, user?.username, user?.email]);

  const startEditing = () => {
    setUsername(user?.username || "");
    setEmail(user?.email || "");
    setErrors({});
    setEditing(true);
  };

  const cancelEditing = () => {
    setUsername(user?.username || "");
    setEmail(user?.email || "");
    setErrors({});
    setEditing(false);
  };

  const validate = () => {
    const next: { username?: string; email?: string } = {};
    const trimmedUsername = username.trim();
    const trimmedEmail = email.trim();

    if (trimmedUsername.length < 3) {
      next.username = "Username must be at least 3 characters.";
    } else if (trimmedUsername.length > 80) {
      next.username = "Username must be 80 characters or fewer.";
    }

    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(trimmedEmail)) {
      next.email = "Enter a valid email address.";
    }

    setErrors(next);
    return Object.keys(next).length === 0;
  };

  const handleSave = async () => {
    if (!validate() || !user) return;
    setSaving(true);
    try {
      const result = await api.put<{
        id: string;
        username: string;
        email: string;
      }>("/api/v1/auth/update", {
        username: username.trim(),
        email: email.trim(),
      });
      setUser({
        ...user,
        id: result.id,
        username: result.username,
        email: result.email,
      });
      toast.success("Profile updated");
      setEditing(false);
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Could not update profile";
      if (/username/i.test(message)) {
        setErrors({ username: message });
      } else if (/email/i.test(message)) {
        setErrors({ email: message });
      }
      toast.error(message);
    } finally {
      setSaving(false);
    }
  };

  if (!user) return null;

  return (
    <div className="space-y-4">
      <section className="overflow-hidden rounded-2xl border border-[var(--gd-border)] bg-[var(--gd-surface)] shadow-[var(--gd-shadow)]">
        <div className="h-16 bg-[linear-gradient(135deg,color-mix(in_oklab,var(--gd-accent)_22%,transparent),color-mix(in_oklab,var(--gd-raised)_80%,transparent)_55%,transparent)]" />
        <div className="-mt-8 flex flex-col gap-5 px-5 pb-5 sm:flex-row sm:items-end">
          <div className="flex h-16 w-16 shrink-0 items-center justify-center rounded-2xl border border-[var(--gd-border)] bg-[var(--gd-surface)] text-[22px] font-semibold tracking-tight text-[var(--gd-accent)] shadow-[var(--gd-shadow)] ring-4 ring-[var(--gd-surface)]">
            {initials(user.username)}
          </div>
          <div className="min-w-0 flex-1 sm:pb-1">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="truncate text-[18px] font-semibold tracking-tight text-[var(--gd-text)]">
                {user.username}
              </h2>
              <StatusPill tone={isAdmin ? "accent" : "neutral"}>
                {roleLabel}
              </StatusPill>
              {user.is_verified ? (
                <StatusPill tone="positive" dot>
                  Verified
                </StatusPill>
              ) : (
                <StatusPill tone="warning" dot>
                  Email unverified
                </StatusPill>
              )}
            </div>
            <p className="mt-1 flex items-center gap-1.5 truncate text-[13px] text-[var(--gd-muted)]">
              <Mail className="h-3.5 w-3.5 shrink-0" aria-hidden />
              {user.email}
            </p>
            <p className="mt-1 text-[12px] text-[var(--gd-faint)]">
              Member since {formatDate(user.created_at)}
            </p>
          </div>
          {!editing ? (
            <Button variant="outline" size="sm" onClick={startEditing}>
              <Pencil className="h-3.5 w-3.5" />
              Edit profile
            </Button>
          ) : null}
        </div>
      </section>

      {editing ? (
        <SettingsCard
          title="Edit profile"
          description="Your username is how you appear in Genova. Email changes take effect immediately."
        >
          <form
            className="space-y-4"
            onSubmit={(event) => {
              event.preventDefault();
              void handleSave();
            }}
          >
            <SettingsField
              label="Username"
              htmlFor="profile-username"
              error={errors.username}
              hint="Between 3 and 80 characters."
            >
              <input
                id="profile-username"
                value={username}
                onChange={(event) => setUsername(event.target.value)}
                autoComplete="username"
                className={settingsInputClass}
                aria-invalid={Boolean(errors.username)}
              />
            </SettingsField>

            <SettingsField
              label="Email address"
              htmlFor="profile-email"
              error={errors.email}
              hint="Used to sign in and for account notifications."
            >
              <input
                id="profile-email"
                type="email"
                value={email}
                onChange={(event) => setEmail(event.target.value)}
                autoComplete="email"
                className={settingsInputClass}
                aria-invalid={Boolean(errors.email)}
              />
            </SettingsField>

            <div className="flex items-center justify-end gap-2">
              <Button
                type="button"
                variant="outline"
                onClick={cancelEditing}
                disabled={saving}
              >
                Cancel
              </Button>
              <Button
                type="submit"
                disabled={saving || !profileChanged || !username.trim() || !email.trim()}
              >
                {saving ? <Loader2 className="animate-spin" /> : null}
                Save changes
              </Button>
            </div>
          </form>
        </SettingsCard>
      ) : (
        <SettingsCard
          title="Account details"
          description="Information attached to this Genova account."
        >
          <dl className="grid grid-cols-1 gap-x-8 gap-y-5 sm:grid-cols-2">
            <MetaItem label="Username" value={user.username} />
            <MetaItem label="Email" value={user.email} />
            <MetaItem
              label="Role"
              value={
                <span className="inline-flex items-center gap-1.5">
                  <ShieldCheck className="h-3.5 w-3.5 text-[var(--gd-muted)]" />
                  {roleLabel}
                </span>
              }
            />
            <MetaItem
              label="Email status"
              value={
                user.is_verified ? (
                  <span className="inline-flex items-center gap-1.5 text-[var(--gd-positive)]">
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    Verified
                  </span>
                ) : (
                  "Not verified"
                )
              }
            />
            <MetaItem label="Account created" value={formatDate(user.created_at)} />
            <MetaItem
              label="Last sign-in"
              value={
                user.last_login
                  ? format(new Date(user.last_login), "MMM d, yyyy · h:mm a")
                  : "Not recorded"
              }
            />
          </dl>
        </SettingsCard>
      )}
    </div>
  );
}
