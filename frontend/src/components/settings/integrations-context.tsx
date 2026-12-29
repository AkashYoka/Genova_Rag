"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

import { api } from "@/lib/api";
import { openOAuthPopup } from "@/lib/oauth-popup";

export type IntegrationProvider = "drive" | "dropbox";

export type DriveFolder = {
  id: string;
  folder_id: string;
  folder_name: string | null;
  folder_url: string | null;
  access_mode?: string;
  enabled: boolean;
  sync_status: string;
  task_id?: string | null;
  last_error: string | null;
  last_synced_at: string | null;
  document_count: number;
};

export type DropboxConnection = {
  id: string;
  connection_kind: string;
  remote_folder_id: string;
  folder_path: string | null;
  folder_name: string | null;
  folder_url: string | null;
  access_mode: string;
  enabled: boolean;
  sync_status: string;
  task_id?: string | null;
  last_error: string | null;
  last_synced_at: string | null;
  document_count: number;
};

export type UnifiedSource = {
  key: string;
  id: string;
  provider: IntegrationProvider;
  name: string;
  accessMode: "oauth" | "public" | "link";
  syncStatus: string;
  lastError: string | null;
  lastSyncedAt: string | null;
  documentCount: number;
  /** Provider-native link the user can open, when the backend exposes one. */
  url: string | null;
  folderPath: string | null;
};

type NormalizedStatus = "idle" | "queued" | "processing" | "completed" | "failed";

export function normalizeSyncStatus(status: string): NormalizedStatus {
  switch ((status || "").toLowerCase()) {
    case "ok":
    case "completed":
      return "completed";
    case "syncing":
    case "processing":
      return "processing";
    case "queued":
      return "queued";
    case "error":
    case "failed":
      return "failed";
    default:
      return "idle";
  }
}

export function isSourceBusy(status: string): boolean {
  const normalized = normalizeSyncStatus(status);
  return normalized === "queued" || normalized === "processing";
}

export function syncStatusLabel(status: string): string {
  switch (normalizeSyncStatus(status)) {
    case "completed":
      return "Up to date";
    case "processing":
      return "Syncing";
    case "queued":
      return "Queued";
    case "failed":
      return "Needs attention";
    default:
      return "Idle";
  }
}

type LoadErrors = {
  drive: string | null;
  dropbox: string | null;
};

type IntegrationsContextValue = {
  loading: boolean;
  refreshing: boolean;
  errors: LoadErrors;
  driveConnected: boolean;
  driveFolders: DriveFolder[];
  dropboxConnected: boolean;
  dropboxConfigured: boolean;
  dropboxDisplayName: string | null;
  dropboxConnections: DropboxConnection[];
  sources: UnifiedSource[];
  summary: {
    connectedServices: number;
    totalSources: number;
    totalDocuments: number;
    needsAttention: number;
    syncing: number;
  };
  recentSources: UnifiedSource[];
  refresh: () => Promise<void>;
  connect: (provider: IntegrationProvider) => Promise<void>;
  disconnect: (provider: IntegrationProvider) => Promise<void>;
  addDriveFolder: (url: string) => Promise<void>;
  importDropboxLink: (link: string) => Promise<void>;
  importDropboxFolder: (
    folderPath: string,
    fileIds: string[],
  ) => Promise<{ importedFiles: number }>;
  reimportDropboxFiles: (
    connectionId: string,
    fileIds: string[],
  ) => Promise<void>;
  syncSource: (source: UnifiedSource) => Promise<{ alreadyRunning: boolean }>;
  syncAll: (
    provider: IntegrationProvider,
  ) => Promise<{ alreadyRunning: boolean; message: string }>;
  removeSource: (source: UnifiedSource) => Promise<void>;
};

const IntegrationsContext = createContext<IntegrationsContextValue | null>(null);

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error && error.message ? error.message : fallback;
}

export function IntegrationsProvider({ children }: { children: ReactNode }) {
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [driveConnected, setDriveConnected] = useState(false);
  const [driveFolders, setDriveFolders] = useState<DriveFolder[]>([]);
  const [dropboxConnected, setDropboxConnected] = useState(false);
  const [dropboxConfigured, setDropboxConfigured] = useState(false);
  const [dropboxDisplayName, setDropboxDisplayName] = useState<string | null>(
    null,
  );
  const [dropboxConnections, setDropboxConnections] = useState<
    DropboxConnection[]
  >([]);
  const [errors, setErrors] = useState<LoadErrors>({
    drive: null,
    dropbox: null,
  });
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const load = useCallback(async (silent = false) => {
    if (!silent) setRefreshing(true);

    const [driveResult, dropboxStatusResult, dropboxConnectionsResult] =
      await Promise.allSettled([
        api.get<{ connected: boolean; folders: DriveFolder[] }>(
          "/api/v1/drive/folders",
        ),
        api.get<{
          connected: boolean;
          configured: boolean;
          display_name?: string | null;
        }>("/api/v1/dropbox/status"),
        api.get<{ connections: DropboxConnection[] }>(
          "/api/v1/dropbox/connections",
        ),
      ]);

    if (!mountedRef.current) return;

    let driveError: string | null = null;
    if (driveResult.status === "fulfilled") {
      setDriveConnected(Boolean(driveResult.value.connected));
      setDriveFolders(driveResult.value.folders || []);
    } else {
      driveError = errorMessage(
        driveResult.reason,
        "Could not load Google Drive sources",
      );
    }

    let dropboxError: string | null = null;
    if (dropboxStatusResult.status === "fulfilled") {
      setDropboxConnected(Boolean(dropboxStatusResult.value.connected));
      setDropboxConfigured(Boolean(dropboxStatusResult.value.configured));
      setDropboxDisplayName(dropboxStatusResult.value.display_name ?? null);
    } else {
      dropboxError = errorMessage(
        dropboxStatusResult.reason,
        "Could not load Dropbox status",
      );
    }

    if (dropboxConnectionsResult.status === "fulfilled") {
      setDropboxConnections(dropboxConnectionsResult.value.connections || []);
    } else {
      dropboxError =
        dropboxError ??
        errorMessage(
          dropboxConnectionsResult.reason,
          "Could not load Dropbox sources",
        );
    }

    setErrors({ drive: driveError, dropbox: dropboxError });
    setRefreshing(false);
  }, []);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      await load();
      if (!cancelled) setLoading(false);
    })();
    return () => {
      cancelled = true;
    };
  }, [load]);

  const sources = useMemo<UnifiedSource[]>(() => {
    const drive = driveFolders.map((folder) => ({
      key: `drive:${folder.id}`,
      id: folder.id,
      provider: "drive" as const,
      name: folder.folder_name || folder.folder_id,
      accessMode: (folder.access_mode === "oauth" ? "oauth" : "public") as
        | "oauth"
        | "public",
      syncStatus: folder.sync_status,
      lastError: folder.last_error,
      lastSyncedAt: folder.last_synced_at,
      documentCount: folder.document_count,
      url: folder.folder_url,
      folderPath: null,
    }));

    const dropbox = dropboxConnections.map((connection) => ({
      key: `dropbox:${connection.id}`,
      id: connection.id,
      provider: "dropbox" as const,
      name: connection.folder_name || connection.remote_folder_id,
      accessMode: (connection.connection_kind === "link"
        ? "link"
        : "oauth") as "link" | "oauth",
      syncStatus: connection.sync_status,
      lastError: connection.last_error,
      lastSyncedAt: connection.last_synced_at,
      documentCount: connection.document_count,
      url: connection.folder_url,
      folderPath: connection.folder_path,
    }));

    return [...drive, ...dropbox];
  }, [driveFolders, dropboxConnections]);

  const busyKey = useMemo(
    () =>
      sources
        .filter((source) => isSourceBusy(source.syncStatus))
        .map((source) => source.key)
        .sort()
        .join(","),
    [sources],
  );

  useEffect(() => {
    if (!busyKey) return;
    const busySources = sources.filter((source) =>
      busyKey.split(",").includes(source.key),
    );
    let cancelled = false;

    const poll = async () => {
      const updates = await Promise.allSettled(
        busySources.map(async (source) => {
          if (source.provider === "drive") {
            const data = await api.get<{
              connection_id: string;
              sync_status: string;
              task_id?: string | null;
              last_error: string | null;
              last_synced_at: string | null;
              document_count: number;
              folder_name?: string | null;
            }>(`/api/v1/drive/folders/${source.id}/status`);
            return { provider: "drive" as const, source, data };
          }
          const data = await api.get<{
            connection_id: string;
            sync_status: string;
            task_id?: string | null;
            last_error: string | null;
            last_synced_at: string | null;
            document_count: number;
          }>(`/api/v1/dropbox/connections/${source.id}/status`);
          return { provider: "dropbox" as const, source, data };
        }),
      );

      if (cancelled || !mountedRef.current) return;

      updates.forEach((result) => {
        if (result.status !== "fulfilled") return;
        const { provider, source, data } = result.value;
        if (provider === "drive") {
          setDriveFolders((previous) =>
            previous.map((folder) =>
              folder.id === source.id
                ? {
                    ...folder,
                    sync_status: data.sync_status,
                    task_id: data.task_id ?? folder.task_id,
                    last_error: data.last_error,
                    last_synced_at: data.last_synced_at,
                    document_count: data.document_count,
                  }
                : folder,
            ),
          );
        } else {
          setDropboxConnections((previous) =>
            previous.map((connection) =>
              connection.id === source.id
                ? {
                    ...connection,
                    sync_status: data.sync_status,
                    task_id: data.task_id ?? connection.task_id,
                    last_error: data.last_error,
                    last_synced_at: data.last_synced_at,
                    document_count: data.document_count,
                  }
                : connection,
            ),
          );
        }
      });
    };

    void poll();
    const timer = window.setInterval(() => void poll(), 2500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [busyKey, sources]);

  const summary = useMemo(() => {
    let needsAttention = 0;
    let syncing = 0;
    let totalDocuments = 0;
    for (const source of sources) {
      if (normalizeSyncStatus(source.syncStatus) === "failed") needsAttention += 1;
      if (isSourceBusy(source.syncStatus)) syncing += 1;
      totalDocuments += source.documentCount || 0;
    }
    return {
      connectedServices:
        (driveConnected ? 1 : 0) + (dropboxConnected ? 1 : 0),
      totalSources: sources.length,
      totalDocuments,
      needsAttention,
      syncing,
    };
  }, [sources, driveConnected, dropboxConnected]);

  const recentSources = useMemo(
    () =>
      sources
        .filter((source) => source.lastSyncedAt)
        .sort(
          (a, b) =>
            new Date(b.lastSyncedAt as string).getTime() -
            new Date(a.lastSyncedAt as string).getTime(),
        )
        .slice(0, 4),
    [sources],
  );

  const connect = useCallback(async (provider: IntegrationProvider) => {
    const path =
      provider === "drive"
        ? "/api/v1/auth/google-drive/connect"
        : "/api/v1/dropbox/connect";
    const data = await api.get<{ auth_url: string }>(path);
    const result = await openOAuthPopup(data.auth_url, provider);
    if (!result.success) {
      throw new Error(result.message || "Sign-in was cancelled or failed");
    }
    await load(true);
  }, [load]);

  const disconnect = useCallback(
    async (provider: IntegrationProvider) => {
      await api.delete(
        provider === "drive"
          ? "/api/v1/auth/google-drive/disconnect"
          : "/api/v1/dropbox/disconnect",
      );
      await load(true);
    },
    [load],
  );

  const addDriveFolder = useCallback(
    async (url: string) => {
      await api.post("/api/v1/drive/folders", { url });
      await load(true);
    },
    [load],
  );

  const importDropboxLink = useCallback(
    async (link: string) => {
      await api.post("/api/v1/dropbox/connections", { shared_link: link });
      await load(true);
    },
    [load],
  );

  const importDropboxFolder = useCallback(
    async (folderPath: string, fileIds: string[]) => {
      await api.post("/api/v1/dropbox/connections", {
        folder_path: folderPath,
        file_ids: fileIds,
      });
      await load(true);
      return { importedFiles: fileIds.length };
    },
    [load],
  );

  const reimportDropboxFiles = useCallback(
    async (connectionId: string, fileIds: string[]) => {
      await api.post(`/api/v1/dropbox/connections/${connectionId}/import`, {
        file_ids: fileIds,
      });
      await load(true);
    },
    [load],
  );

  const syncSource = useCallback(
    async (source: UnifiedSource) => {
      const path =
        source.provider === "drive"
          ? `/api/v1/drive/folders/${source.id}/sync`
          : `/api/v1/dropbox/connections/${source.id}/sync`;
      const result = await api.post<{ already_running?: boolean }>(path);
      await load(true);
      return { alreadyRunning: Boolean(result.already_running) };
    },
    [load],
  );

  const syncAll = useCallback(
    async (provider: IntegrationProvider) => {
      const result = await api.post<{
        already_running?: boolean;
        message?: string;
        error?: string;
      }>(provider === "drive" ? "/api/v1/drive/sync" : "/api/v1/dropbox/sync");
      await load(true);
      if (result.error) {
        throw new Error(result.error);
      }
      return {
        alreadyRunning: Boolean(result.already_running),
        message:
          result.message ||
          (provider === "drive" ? "Drive sync queued" : "Dropbox sync queued"),
      };
    },
    [load],
  );

  const removeSource = useCallback(
    async (source: UnifiedSource) => {
      await api.delete(
        source.provider === "drive"
          ? `/api/v1/drive/folders/${source.id}`
          : `/api/v1/dropbox/connections/${source.id}`,
      );
      await load(true);
    },
    [load],
  );

  const value = useMemo<IntegrationsContextValue>(
    () => ({
      loading,
      refreshing,
      errors,
      driveConnected,
      driveFolders,
      dropboxConnected,
      dropboxConfigured,
      dropboxDisplayName,
      dropboxConnections,
      sources,
      summary,
      recentSources,
      refresh: () => load(false),
      connect,
      disconnect,
      addDriveFolder,
      importDropboxLink,
      importDropboxFolder,
      reimportDropboxFiles,
      syncSource,
      syncAll,
      removeSource,
    }),
    [
      loading,
      refreshing,
      errors,
      driveConnected,
      driveFolders,
      dropboxConnected,
      dropboxConfigured,
      dropboxDisplayName,
      dropboxConnections,
      sources,
      summary,
      recentSources,
      load,
      connect,
      disconnect,
      addDriveFolder,
      importDropboxLink,
      importDropboxFolder,
      reimportDropboxFiles,
      syncSource,
      syncAll,
      removeSource,
    ],
  );

  return (
    <IntegrationsContext.Provider value={value}>
      {children}
    </IntegrationsContext.Provider>
  );
}

export function useIntegrations(): IntegrationsContextValue {
  const context = useContext(IntegrationsContext);
  if (!context) {
    throw new Error(
      "useIntegrations must be used inside <IntegrationsProvider>",
    );
  }
  return context;
}
