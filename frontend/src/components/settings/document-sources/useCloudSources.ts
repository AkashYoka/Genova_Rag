"use client";

import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";

import { api } from "@/lib/api";
import { openOAuthPopup } from "@/lib/oauth-popup";
import { useIntegrations } from "@/components/settings/integrations-context";

import {
  errorText,
  providerMeta,
  type ProviderId,
  type ProviderStatus,
} from "./providers";

export type CloudSources = ReturnType<typeof useCloudSources>;

export function useCloudSources() {
  const integrations = useIntegrations();
  const [statuses, setStatuses] = useState<ProviderStatus[]>([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [connecting, setConnecting] = useState<ProviderId | null>(null);
  const [connectErrors, setConnectErrors] = useState<
    Partial<Record<ProviderId, string>>
  >({});

  const loadStatus = useCallback(async () => {
    try {
      const data = await api.cloudSourceStatus();
      setStatuses(data.providers);
      setLoadError(null);
    } catch (err) {
      setLoadError(errorText(err, "Could not load your storage connections"));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void (async () => {
      await loadStatus();
    })();
  }, [loadStatus]);

  const { refresh: refreshIntegrations, connect: connectLegacy, disconnect: disconnectLegacy } =
    integrations;

  const refreshAll = useCallback(async () => {
    setRefreshing(true);
    try {
      await Promise.all([loadStatus(), refreshIntegrations()]);
    } finally {
      setRefreshing(false);
    }
  }, [loadStatus, refreshIntegrations]);

  const statusFor = useCallback(
    (id: ProviderId) => statuses.find((entry) => entry.provider === id),
    [statuses],
  );

  const connect = useCallback(
    async (id: ProviderId) => {
      setConnecting(id);
      setConnectErrors((previous) => ({ ...previous, [id]: undefined }));
      try {
        if (id === "onedrive") {
          const data = await api.connectOneDrive();
          const result = await openOAuthPopup(data.auth_url, "onedrive");
          if (!result.success) {
            throw new Error(result.message || "Sign-in was cancelled or failed");
          }
          await refreshIntegrations();
        } else {
          await connectLegacy(id);
        }
        await loadStatus();
        toast.success(`${providerMeta(id).name} connected`);
        return true;
      } catch (err) {
        const message = errorText(err, "Could not start the sign-in flow");
        setConnectErrors((previous) => ({ ...previous, [id]: message }));
        toast.error(message);
        return false;
      } finally {
        setConnecting(null);
      }
    },
    [connectLegacy, loadStatus, refreshIntegrations],
  );

  const disconnect = useCallback(
    async (id: ProviderId) => {
      if (id === "onedrive") await api.disconnectOneDrive();
      else await disconnectLegacy(id);
      await Promise.all([loadStatus(), refreshIntegrations()]);
      toast.success(`${providerMeta(id).name} disconnected`);
    },
    [disconnectLegacy, loadStatus, refreshIntegrations],
  );

  return {
    statuses,
    statusFor,
    loading,
    refreshing,
    loadError,
    connecting,
    connectErrors,
    connect,
    disconnect,
    loadStatus,
    refreshAll,
  };
}
