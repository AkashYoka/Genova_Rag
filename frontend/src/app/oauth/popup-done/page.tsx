"use client";

import { Suspense, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";

import {
  OAUTH_CHANNEL_NAME,
  OAUTH_MESSAGE_SOURCE,
  OAUTH_STORAGE_KEY,
  type OAuthProvider,
} from "@/lib/oauth-popup";

/**
 * Runs inside the OAuth popup only. Must not call /auth/me or refresh —
 * that races the opener session and can log the main app out.
 */
function PopupDoneInner() {
  const params = useSearchParams();
  const [label, setLabel] = useState("Finishing sign-in…");

  useEffect(() => {
    const provider = (params.get("provider") || "") as OAuthProvider;
    const success = params.get("success") === "1" || params.get("success") === "true";
    const message =
      params.get("message") ||
      (success ? "Connected successfully." : "Sign-in failed.");

    const payload = {
      source: OAUTH_MESSAGE_SOURCE,
      provider,
      success,
      message,
    };

    setLabel(success ? "Connected — closing…" : "Sign-in failed — closing…");

    try {
      const channel = new BroadcastChannel(OAUTH_CHANNEL_NAME);
      channel.postMessage(payload);
      channel.close();
    } catch {
      /* ignore */
    }

    try {
      if (window.opener && !window.opener.closed) {
        window.opener.postMessage(payload, window.location.origin);
      }
    } catch {
      /* ignore */
    }

    try {
      localStorage.setItem(
        OAUTH_STORAGE_KEY,
        JSON.stringify({ ...payload, ts: Date.now() }),
      );
      // Trigger storage listeners in other windows, then clean up.
      localStorage.removeItem(OAUTH_STORAGE_KEY);
    } catch {
      /* ignore */
    }

    const timer = window.setTimeout(() => {
      try {
        window.close();
      } catch {
        /* ignore */
      }
    }, 400);

    return () => window.clearTimeout(timer);
  }, [params]);

  return (
    <main className="flex min-h-screen items-center justify-center bg-background px-6 text-center text-sm text-muted-foreground">
      <p>{label}</p>
    </main>
  );
}

export default function OAuthPopupDonePage() {
  return (
    <Suspense
      fallback={
        <main className="flex min-h-screen items-center justify-center text-sm text-muted-foreground">
          Finishing sign-in…
        </main>
      }
    >
      <PopupDoneInner />
    </Suspense>
  );
}
