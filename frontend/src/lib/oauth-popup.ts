/**
 * Open provider OAuth in a fresh window so Settings stays put.
 *
 * Microsoft/Google OAuth often severs `window.opener` (COOP), so we:
 * 1. Listen for a same-origin `/oauth/popup-done` bridge (BroadcastChannel /
 *    postMessage / storage)
 * 2. After the popup closes, poll the provider "connected" API a few times
 *
 * Important: do NOT poll authenticated APIs while the popup is open — that can
 * race token refresh with the popup's AuthProvider and log the user out
 * (refresh-token reuse → token_version bump).
 */

import { api } from "@/lib/api";

export type OAuthProvider = "drive" | "dropbox" | "onedrive";

export type OAuthResult = {
  provider: OAuthProvider;
  success: boolean;
  message?: string;
};

export const OAUTH_MESSAGE_SOURCE = "genova-oauth";
export const OAUTH_CHANNEL_NAME = "genova-oauth";
export const OAUTH_STORAGE_KEY = "genova-oauth-result";

type OAuthMessage = {
  source?: string;
  provider?: string;
  success?: boolean;
  message?: string;
};

function isOAuthPayload(
  data: unknown,
  provider: OAuthProvider,
): data is OAuthMessage {
  if (!data || typeof data !== "object") return false;
  const msg = data as OAuthMessage;
  return msg.source === OAUTH_MESSAGE_SOURCE && msg.provider === provider;
}

export async function isOAuthProviderConnected(
  provider: OAuthProvider,
): Promise<boolean> {
  if (provider === "drive") {
    const data = await api.get<{ connected: boolean }>(
      "/api/v1/auth/google-drive/status",
    );
    return Boolean(data.connected);
  }
  if (provider === "dropbox") {
    const data = await api.get<{ connected: boolean }>("/api/v1/dropbox/status");
    return Boolean(data.connected);
  }
  const data = await api.cloudSourceStatus();
  const row = data.providers.find((item) => item.provider === "onedrive");
  return Boolean(row?.connected);
}

export function openOAuthPopup(
  authUrl: string,
  provider: OAuthProvider,
): Promise<OAuthResult> {
  const width = 560;
  const height = 720;
  const left = Math.max(0, Math.round(window.screenX + (window.outerWidth - width) / 2));
  const top = Math.max(0, Math.round(window.screenY + (window.outerHeight - height) / 2));

  const popup = window.open(
    authUrl,
    `genova-oauth-${provider}`,
    [
      `width=${width}`,
      `height=${height}`,
      `left=${left}`,
      `top=${top}`,
      "menubar=no",
      "toolbar=no",
      "status=no",
      "resizable=yes",
      "scrollbars=yes",
    ].join(","),
  );

  if (!popup) {
    return Promise.reject(
      new Error("Popup blocked — allow popups for this site and try again."),
    );
  }

  popup.focus();

  return new Promise((resolve) => {
    let settled = false;
    let channel: BroadcastChannel | null = null;
    let closeGraceTimer: number | null = null;

    const cleanup = () => {
      window.removeEventListener("message", onMessage);
      window.removeEventListener("storage", onStorage);
      window.clearInterval(closeWatch);
      if (closeGraceTimer != null) window.clearTimeout(closeGraceTimer);
      try {
        channel?.close();
      } catch {
        /* ignore */
      }
    };

    const finish = (result: OAuthResult) => {
      if (settled) return;
      settled = true;
      cleanup();
      try {
        if (!popup.closed) popup.close();
      } catch {
        /* ignore */
      }
      resolve(result);
    };

    const acceptPayload = (data: OAuthMessage) => {
      finish({
        provider,
        success: Boolean(data.success),
        message: typeof data.message === "string" ? data.message : undefined,
      });
    };

    const onMessage = (event: MessageEvent<unknown>) => {
      if (!isOAuthPayload(event.data, provider)) return;
      acceptPayload(event.data);
    };

    const onStorage = (event: StorageEvent) => {
      if (event.key !== OAUTH_STORAGE_KEY || !event.newValue) return;
      try {
        const data = JSON.parse(event.newValue) as OAuthMessage;
        if (!isOAuthPayload(data, provider)) return;
        acceptPayload(data);
      } catch {
        /* ignore */
      }
    };

    try {
      channel = new BroadcastChannel(OAUTH_CHANNEL_NAME);
      channel.onmessage = (event: MessageEvent<unknown>) => {
        if (!isOAuthPayload(event.data, provider)) return;
        acceptPayload(event.data);
      };
    } catch {
      channel = null;
    }

    window.addEventListener("message", onMessage);
    window.addEventListener("storage", onStorage);

    // After close: verify connection a few times (backup if postMessage was blocked).
    // Do not call authenticated APIs while the popup is still open.
    const closeWatch = window.setInterval(() => {
      if (!popup.closed || closeGraceTimer != null || settled) return;
      closeGraceTimer = window.setTimeout(() => {
        void (async () => {
          for (let i = 0; i < 8 && !settled; i += 1) {
            try {
              if (await isOAuthProviderConnected(provider)) {
                finish({
                  provider,
                  success: true,
                  message: "Connected successfully.",
                });
                return;
              }
            } catch {
              /* retry — avoid treating transient errors as cancel */
            }
            await new Promise((r) => window.setTimeout(r, 400));
          }
          if (!settled) {
            finish({
              provider,
              success: false,
              message: "Sign-in window was closed before finishing.",
            });
          }
        })();
      }, 500);
    }, 400);
  });
}
