"use client";

import { useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import {
  Check,
  Eye,
  EyeOff,
  Loader2,
  X,
} from "lucide-react";
import { toast } from "sonner";

import { api } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import { Button } from "@/components/ui/button";
import {
  SettingsCard,
  SettingsField,
  settingsInputClass,
} from "@/components/settings/settings-ui";
import {
  evaluatePasswordRules,
  getPasswordStrength,
  getPasswordStrengthProgress,
  isPasswordValid,
  type PasswordRuleId,
} from "@/lib/password-validation";

const RULE_LABELS: Record<PasswordRuleId, string> = {
  minLength: "At least 8 characters",
  uppercase: "One uppercase letter",
  lowercase: "One lowercase letter",
  number: "One number",
  special: "One special character",
  notCommon: "Not a commonly used password",
};

const STRENGTH_COPY = {
  weak: { label: "Weak", color: "var(--gd-negative)" },
  medium: { label: "Medium", color: "var(--gd-warning)" },
  strong: { label: "Strong", color: "var(--gd-positive)" },
} as const;

function PasswordInput({
  id,
  label,
  value,
  onChange,
  autoComplete,
  error,
  hint,
}: {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  autoComplete: string;
  error?: string | null;
  hint?: string;
}) {
  const [visible, setVisible] = useState(false);
  return (
    <SettingsField label={label} htmlFor={id} error={error} hint={hint}>
      <div className="relative">
        <input
          id={id}
          type={visible ? "text" : "password"}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          autoComplete={autoComplete}
          className={`${settingsInputClass} pr-10`}
          aria-invalid={Boolean(error)}
        />
        <button
          type="button"
          className="absolute top-1/2 right-2 flex h-7 w-7 -translate-y-1/2 items-center justify-center rounded-md text-[var(--gd-muted)] transition-colors hover:bg-[var(--gd-raised)] hover:text-[var(--gd-text)]"
          onClick={() => setVisible((current) => !current)}
          aria-label={visible ? `Hide ${label}` : `Show ${label}`}
          title={visible ? "Hide password" : "Show password"}
        >
          {visible ? (
            <EyeOff className="h-4 w-4" />
          ) : (
            <Eye className="h-4 w-4" />
          )}
        </button>
      </div>
    </SettingsField>
  );
}

export default function SecuritySettings() {
  const { logout } = useAuth();
  const router = useRouter();
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [submitted, setSubmitted] = useState(false);
  const [saving, setSaving] = useState(false);
  const [currentError, setCurrentError] = useState<string | null>(null);

  const rules = useMemo(
    () => evaluatePasswordRules(newPassword),
    [newPassword],
  );
  const strength = getPasswordStrength(newPassword);
  const valid = isPasswordValid(newPassword);
  const mismatch = Boolean(confirmPassword) && newPassword !== confirmPassword;
  const canSubmit =
    Boolean(currentPassword) && valid && Boolean(confirmPassword) && !mismatch;

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    setSubmitted(true);
    setCurrentError(null);

    if (!currentPassword) {
      return;
    }
    if (!valid || !confirmPassword || mismatch) {
      return;
    }

    setSaving(true);
    try {
      await api.post("/api/v1/auth/change-password", {
        current_password: currentPassword,
        new_password: newPassword,
      });
      toast.success("Password updated. Sign in again with your new password.");
      await logout();
      router.replace("/login");
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Could not update password";
      if (/current password/i.test(message)) {
        setCurrentError(message);
      }
      toast.error(message);
    } finally {
      setSaving(false);
    }
  };

  return (
    <SettingsCard
      title="Change password"
      description="Choose a strong password you do not use elsewhere. Changing it signs out every active session."
    >
      <form className="space-y-4" onSubmit={handleSubmit} noValidate>
        <PasswordInput
          id="security-current-password"
          label="Current password"
          value={currentPassword}
          onChange={setCurrentPassword}
          autoComplete="current-password"
          error={
            submitted && !currentPassword
              ? "Enter your current password."
              : currentError
          }
        />

        <div className="space-y-2">
          <PasswordInput
            id="security-new-password"
            label="New password"
            value={newPassword}
            onChange={setNewPassword}
            autoComplete="new-password"
            error={
              submitted && !valid
                ? "Your new password does not meet every requirement below."
                : null
            }
          />

          <div className="rounded-lg border border-[var(--gd-border)] bg-[var(--gd-ground)] p-3">
            <div className="flex items-center justify-between gap-3">
              <span className="text-[11px] font-medium text-[var(--gd-muted)]">
                Password strength
              </span>
              <span
                className="text-[11px] font-medium"
                style={{ color: STRENGTH_COPY[strength].color }}
              >
                {newPassword ? STRENGTH_COPY[strength].label : "—"}
              </span>
            </div>
            <div
              className="mt-2 h-1.5 overflow-hidden rounded-full bg-[var(--gd-raised)]"
              role="meter"
              aria-label="Password strength"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={
                newPassword ? getPasswordStrengthProgress(strength) : 0
              }
            >
              <div
                className="h-full rounded-full transition-all"
                style={{
                  width: newPassword
                    ? `${getPasswordStrengthProgress(strength)}%`
                    : "0%",
                  backgroundColor: STRENGTH_COPY[strength].color,
                }}
              />
            </div>
            <ul className="mt-3 grid grid-cols-1 gap-x-4 gap-y-1 sm:grid-cols-2">
              {rules.map((rule) => (
                <li
                  key={rule.id}
                  className="flex items-center gap-1.5 text-[11px]"
                  style={{
                    color: rule.passed
                      ? "var(--gd-muted)"
                      : "var(--gd-faint)",
                  }}
                >
                  {rule.passed ? (
                    <Check
                      className="h-3 w-3 shrink-0 text-[var(--gd-positive)]"
                      aria-hidden
                    />
                  ) : (
                    <X className="h-3 w-3 shrink-0" aria-hidden />
                  )}
                  {RULE_LABELS[rule.id]}
                </li>
              ))}
            </ul>
          </div>
        </div>

        <PasswordInput
          id="security-confirm-password"
          label="Confirm new password"
          value={confirmPassword}
          onChange={setConfirmPassword}
          autoComplete="new-password"
          error={
            mismatch
              ? "Passwords do not match."
              : submitted && !confirmPassword
                ? "Confirm your new password."
                : null
          }
        />

        <div className="flex justify-end">
          <Button type="submit" disabled={saving || !canSubmit}>
            {saving ? <Loader2 className="animate-spin" /> : null}
            Update password
          </Button>
        </div>
      </form>
    </SettingsCard>
  );
}
