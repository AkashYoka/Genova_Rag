/**
 * API client for the FastAPI backend.
 * Handles authentication headers, base URL configuration,
 * and automatic token refresh on 401 responses.
 */


const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:7860";
const CONNECTION_ERROR_MESSAGE = "Could not connect to the server. Please try again later.";
const CONNECTION_ERROR_BANNER_MESSAGE = `⚠️ ${CONNECTION_ERROR_MESSAGE}`;

const AUTH_MARKER_COOKIE = "genova_auth";
const CSRF_COOKIE = "csrf_token";
const CSRF_HEADER = "X-CSRF-Token";
/** Sentinel: session is carried by HttpOnly cookies, not JS-readable JWTs. */
export const COOKIE_SESSION = "cookie";
const PROTECTED_PATH_PREFIXES = ["/dashboard", "/documents", "/admin", "/settings"];

interface FetchOptions extends RequestInit {
  token?: string;
  /** Skip auto-refresh for this request (used internally for the refresh call itself) */
  _skipRefresh?: boolean;
}

function setAuthMarkerCookie(present: boolean): void {
  if (typeof document === "undefined") return;
  if (present) {
    // Session marker cookie (not the JWT). Soft client hint only — RequireAuth
    // and API get_current_user remain authoritative under static export.
    document.cookie = `${AUTH_MARKER_COOKIE}=1; Path=/; SameSite=Lax; Max-Age=${60 * 60 * 24 * 7}`;
  } else {
    document.cookie = `${AUTH_MARKER_COOKIE}=; Path=/; SameSite=Lax; Max-Age=0`;
  }
}

function readCookie(name: string): string | null {
  if (typeof document === "undefined") return null;
  const parts = document.cookie.split(";").map((p) => p.trim());
  for (const part of parts) {
    if (part.startsWith(`${name}=`)) {
      return decodeURIComponent(part.slice(name.length + 1));
    }
  }
  return null;
}

function purgeLegacyJwtStorage(): void {
  if (typeof window === "undefined") return;
  localStorage.removeItem("token");
  localStorage.removeItem("refresh_token");
}

export type CloudBrowseItem = {
  provider: string;
  file_id: string;
  name: string;
  mime_type: string;
  size: number | null;
  modified_at: string | null;
  folder_id: string | null;
  is_folder: boolean;
  is_pdf: boolean;
  path: string | null;
  page_count: number | null;
  imported?: boolean;
  document_id?: string | null;
  document_status?: string | null;
};

class ApiClient {
  private baseUrl: string;
  /** Guards against multiple concurrent refresh attempts */
  private refreshPromise: Promise<string | null> | null = null;

  constructor(baseUrl: string) {
    this.baseUrl = baseUrl;
  }

  private getToken(): string | null {
    if (typeof window === "undefined") return null;
    // Prefer HttpOnly cookie sessions. Legacy localStorage JWTs are purged on login.
    const legacy = localStorage.getItem("token");
    if (legacy && legacy !== COOKIE_SESSION) return legacy;
    if (readCookie(AUTH_MARKER_COOKIE) || readCookie(CSRF_COOKIE)) return COOKIE_SESSION;
    return legacy;
  }

  private getRefreshToken(): string | null {
    if (typeof window === "undefined") return null;
    return localStorage.getItem("refresh_token");
  }

  private hasCookieSession(): boolean {
    return Boolean(readCookie(AUTH_MARKER_COOKIE) || readCookie(CSRF_COOKIE));
  }

  /** Public accessor — returns null for cookie sessions (WS uses cookies). */
  getAccessToken(): string | null {
    const token = this.getToken();
    if (!token || token === COOKIE_SESSION) return null;
    return token;
  }

  private applyAuthHeaders(
    headers: Record<string, string>,
    token?: string | null,
  ): void {
    const authToken = token === undefined ? this.getToken() : token;
    // Never send the cookie-session sentinel as a Bearer JWT.
    if (authToken && authToken !== COOKIE_SESSION) {
      headers["Authorization"] = `Bearer ${authToken}`;
    }
    const csrf = readCookie(CSRF_COOKIE);
    if (csrf) {
      headers[CSRF_HEADER] = csrf;
    }
  }

  private getHeaders(token?: string): HeadersInit {
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
    };
    this.applyAuthHeaders(headers, token);
    return headers;
  }

  private async fetchWithConnectionError(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
    try {
      // Always include cookies so HttpOnly session cookies reach the API
      // (required for static-export frontends on a different origin/port).
      const mergedInit = {
        credentials: "include" as const,
        ...init,
      };
      return await fetch(input, mergedInit);
    } catch (error) {
      if (error instanceof TypeError) {
        throw new Error(CONNECTION_ERROR_MESSAGE);
      }
      throw error;
    }
  }

  /**
   * Attempt to refresh the access token using the stored refresh token.
   * Uses a mutex so only one refresh happens at a time — concurrent
   * 401s all wait on the same promise.
   *
   * Network failures do NOT clear tokens (avoids unexpected logout).
   * Only definitive auth failures (401/403 from refresh) clear the session.
   */
  private async tryRefreshToken(): Promise<string | null> {
    // If a refresh is already in-flight, wait for it
    if (this.refreshPromise) {
      return this.refreshPromise;
    }

    const refreshToken = this.getRefreshToken();
    // Cookie sessions refresh via HttpOnly refresh_token cookie (empty body).
    const hasCookieSession = Boolean(readCookie(AUTH_MARKER_COOKIE) || readCookie(CSRF_COOKIE));
    if (!refreshToken && !hasCookieSession) return null;

    this.refreshPromise = (async () => {
      try {
        const headers: HeadersInit = { "Content-Type": "application/json" };
        const csrf = readCookie(CSRF_COOKIE);
        if (csrf) headers[CSRF_HEADER] = csrf;
        const res = await this.fetchWithConnectionError(`${this.baseUrl}/api/v1/auth/refresh`, {
          method: "POST",
          headers,
          body: JSON.stringify(refreshToken ? { refresh_token: refreshToken } : {}),
        });

        if (!res.ok) {
          // Only force logout when the refresh token is genuinely invalid
          if (res.status === 401 || res.status === 403) {
            this.clearTokens();
          }
          return null;
        }

        const data = await res.json();
        purgeLegacyJwtStorage();
        setAuthMarkerCookie(true);

        window.dispatchEvent(
          new CustomEvent("auth:tokens-refreshed", {
            detail: {
              accessToken: COOKIE_SESSION,
              refreshToken: undefined,
              user: data.user,
            },
          })
        );

        return COOKIE_SESSION;
      } catch {
        // Network / transient failure — keep existing session so the user is not logged out
        return null;
      } finally {
        this.refreshPromise = null;
      }
    })();

    return this.refreshPromise;
  }

  private isProtectedPath(pathname: string): boolean {
    return PROTECTED_PATH_PREFIXES.some(
      (prefix) => pathname === prefix || pathname.startsWith(`${prefix}/`),
    );
  }

  private handleUnauthorized(): void {
    this.clearTokens();
    if (typeof window === "undefined") return;

    if (this.isProtectedPath(window.location.pathname)) {
      window.location.href = "/login";
    }
  }

  private clearTokens(): void {
    localStorage.removeItem("token");
    localStorage.removeItem("refresh_token");
    localStorage.removeItem("auth_user");
    setAuthMarkerCookie(false);
    // Notify AuthProvider (same tab) and other tabs via storage event on token keys
    window.dispatchEvent(new CustomEvent("auth:logged-out"));
  }

  /** Mark an authenticated session without exposing JWTs to JavaScript. */
  persistSession(_accessToken?: string, _refreshToken?: string): void {
    purgeLegacyJwtStorage();
    setAuthMarkerCookie(true);
  }

  clearSession(): void {
    this.clearTokens();
  }

  private getPayloadMessage(payload: unknown): string | null {
    if (typeof payload === "string" && payload.trim()) {
      return payload;
    }

    if (Array.isArray(payload)) {
      const messages = payload
        .map((item) => {
          if (typeof item === "string") return item;
          if (item && typeof item === "object" && "msg" in item && typeof item.msg === "string") {
            return item.msg;
          }
          return null;
        })
        .filter((message): message is string => Boolean(message));

      return messages.length > 0 ? messages.join(", ") : null;
    }

    if (payload && typeof payload === "object") {
      const obj = payload as { message?: unknown; code?: unknown };
      if (typeof obj.message === "string" && obj.message.trim()) {
        return obj.message;
      }
    }

    return null;
  }

  private async getErrorMessage(res: Response, fallback: string): Promise<string> {
    const payload = await res.json().catch(() => null);

    if (payload && typeof payload === "object") {
      const errorPayload = payload as { detail?: unknown; error?: unknown; message?: unknown };
      return (
        this.getPayloadMessage(errorPayload.detail) ||
        this.getPayloadMessage(errorPayload.message) ||
        this.getPayloadMessage(errorPayload.error) ||
        fallback
      );
    }

    return this.getPayloadMessage(payload) || fallback;
  }

  /**
   * On 401: try refresh once. Logout only when the session is definitively gone
   * (no refresh token, or refresh returned 401/403 and cleared tokens).
   */
  private async handleAuthFailure<T>(
    retry: (newToken: string) => Promise<T>,
    skipRefresh?: boolean,
  ): Promise<T | null> {
    if (skipRefresh) return null;

    const newToken = await this.tryRefreshToken();
    if (newToken) {
      return retry(newToken);
    }

    // Definitive auth loss: no refresh JWT and no cookie-session marker left
    if (!this.getRefreshToken() && !this.hasCookieSession()) {
      this.handleUnauthorized();
    }
    return null;
  }

  async get<T>(path: string, options?: FetchOptions): Promise<T> {
    const res = await this.fetchWithConnectionError(`${this.baseUrl}${path}`, {
      method: "GET",
      headers: this.getHeaders(options?.token),
      ...options,
    });

    if (res.status === 401 && !options?._skipRefresh) {
      const retried = await this.handleAuthFailure(
        (newToken) => this.get<T>(path, { ...options, token: newToken, _skipRefresh: true }),
        options?._skipRefresh,
      );
      if (retried !== null) return retried;
      // Tokens still present ⇒ refresh failed transiently (network) — do not treat as logout
      if (this.getRefreshToken()) {
        throw new Error(CONNECTION_ERROR_MESSAGE);
      }
      throw new Error(await this.getErrorMessage(res, "Unauthorized"));
    }

    if (!res.ok) {
      throw new Error(await this.getErrorMessage(res, res.statusText || "Request failed"));
    }

    return res.json();
  }

  /** Download binary/file responses (e.g. admin DB export). */
  async getBlob(path: string, options?: FetchOptions): Promise<Blob> {
    const res = await this.fetchWithConnectionError(`${this.baseUrl}${path}`, {
      method: "GET",
      headers: this.getHeaders(options?.token),
      ...options,
    });

    if (res.status === 401 && !options?._skipRefresh) {
      const retried = await this.handleAuthFailure(
        (newToken) =>
          this.getBlob(path, { ...options, token: newToken, _skipRefresh: true }),
        options?._skipRefresh,
      );
      if (retried !== null) return retried;
      if (this.getRefreshToken()) {
        throw new Error(CONNECTION_ERROR_MESSAGE);
      }
      throw new Error(await this.getErrorMessage(res, "Unauthorized"));
    }

    if (!res.ok) {
      throw new Error(await this.getErrorMessage(res, res.statusText || "Request failed"));
    }

    return res.blob();
  }

  async post<T>(path: string, body?: unknown, options?: FetchOptions): Promise<T> {
    const res = await this.fetchWithConnectionError(`${this.baseUrl}${path}`, {
      method: "POST",
      headers: this.getHeaders(options?.token),
      body: body ? JSON.stringify(body) : undefined,
      ...options,
    });

    if (res.status === 401 && !options?._skipRefresh) {
      const retried = await this.handleAuthFailure(
        (newToken) => this.post<T>(path, body, { ...options, token: newToken, _skipRefresh: true }),
        options?._skipRefresh,
      );
      if (retried !== null) return retried;
      throw new Error(await this.getErrorMessage(res, "Unauthorized"));
    }

    if (!res.ok) {
      throw new Error(await this.getErrorMessage(res, res.statusText || "Request failed"));
    }

    return res.json();
  }

  async put<T>(path: string, body?: unknown, options?: FetchOptions): Promise<T> {
    const res = await this.fetchWithConnectionError(`${this.baseUrl}${path}`, {
      method: "PUT",
      headers: this.getHeaders(options?.token),
      body: body ? JSON.stringify(body) : undefined,
      ...options,
    });

    if (res.status === 401 && !options?._skipRefresh) {
      const retried = await this.handleAuthFailure(
        (newToken) => this.put<T>(path, body, { ...options, token: newToken, _skipRefresh: true }),
        options?._skipRefresh,
      );
      if (retried !== null) return retried;
      throw new Error(await this.getErrorMessage(res, "Unauthorized"));
    }

    if (!res.ok) {
      throw new Error(await this.getErrorMessage(res, res.statusText || "Request failed"));
    }

    return res.json();
  }

  async patch<T>(path: string, body?: unknown, options?: FetchOptions): Promise<T> {
    const res = await this.fetchWithConnectionError(`${this.baseUrl}${path}`, {
      method: "PATCH",
      headers: this.getHeaders(options?.token),
      body: body ? JSON.stringify(body) : undefined,
      ...options,
    });

    if (res.status === 401 && !options?._skipRefresh) {
      const retried = await this.handleAuthFailure(
        (newToken) => this.patch<T>(path, body, { ...options, token: newToken, _skipRefresh: true }),
        options?._skipRefresh,
      );
      if (retried !== null) return retried;
      throw new Error(await this.getErrorMessage(res, "Unauthorized"));
    }

    if (!res.ok) {
      throw new Error(await this.getErrorMessage(res, res.statusText || "Request failed"));
    }

    return res.json();
  }

  async renameDocument<T>(documentId: string, name: string): Promise<T> {
    return this.patch<T>(`/api/v1/documents/${documentId}`, { name });
  }

  async pauseDocumentIngest<T = unknown>(documentId: string): Promise<T> {
    return this.post<T>(`/api/v1/documents/${documentId}/pause`);
  }

  async resumeDocumentIngest<T = unknown>(documentId: string): Promise<T> {
    return this.post<T>(`/api/v1/documents/${documentId}/resume`);
  }

  async cancelDocumentIngest<T = unknown>(documentId: string): Promise<T> {
    return this.post<T>(`/api/v1/documents/${documentId}/cancel`);
  }

  async retryDocumentIngest<T = unknown>(documentId: string): Promise<T> {
    return this.post<T>(`/api/v1/documents/${documentId}/retry`);
  }

  async postForm<T>(path: string, formData: FormData, options?: FetchOptions): Promise<T> {
    // Do not set Content-Type — browser must add multipart boundary.
    const { token, _skipRefresh, ...fetchInit } = options ?? {};
    const headers: Record<string, string> = {};
    this.applyAuthHeaders(headers, token);

    const res = await this.fetchWithConnectionError(`${this.baseUrl}${path}`, {
      ...fetchInit,
      method: "POST",
      headers,
      body: formData,
    });

    if (res.status === 401 && !_skipRefresh) {
      const retried = await this.handleAuthFailure(
        (newToken) =>
          this.postForm<T>(path, formData, {
            ...options,
            token: newToken === COOKIE_SESSION ? undefined : newToken,
            _skipRefresh: true,
          }),
        _skipRefresh,
      );
      if (retried !== null) return retried;
      throw new Error(await this.getErrorMessage(res, "Unauthorized"));
    }

    if (!res.ok) {
      throw new Error(await this.getErrorMessage(res, res.statusText || "Upload failed"));
    }

    return res.json();
  }

  async delete<T>(path: string, options?: FetchOptions): Promise<T> {
    const { token, _skipRefresh, ...fetchInit } = options ?? {};
    const res = await this.fetchWithConnectionError(`${this.baseUrl}${path}`, {
      ...fetchInit,
      method: "DELETE",
      headers: this.getHeaders(token),
    });

    if (res.status === 401 && !_skipRefresh) {
      const retried = await this.handleAuthFailure(
        (newToken) => this.delete<T>(path, { ...options, token: newToken, _skipRefresh: true }),
        _skipRefresh,
      );
      if (retried !== null) return retried;
      throw new Error(await this.getErrorMessage(res, "Unauthorized"));
    }

    if (!res.ok) {
      throw new Error(await this.getErrorMessage(res, res.statusText || "Delete failed"));
    }

    if (res.status === 204 || res.status === 205) {
      return undefined as T;
    }
    const text = await res.text();
    if (!text) {
      return undefined as T;
    }
    return JSON.parse(text) as T;
  }

  /**
   * Stream a POST request as Server-Sent Events.
   * Yields parsed SSE data objects.
   */
  async *streamPost(path: string, body: unknown, signal?: AbortSignal): AsyncGenerator<{ type: string; data?: unknown }> {
    let res = await this.fetchWithConnectionError(`${this.baseUrl}${path}`, {
      method: "POST",
      headers: this.getHeaders(),
      body: JSON.stringify(body),
      signal,
    });

    if (res.status === 401) {
      const newToken = await this.tryRefreshToken();
      if (newToken) {
        res = await this.fetchWithConnectionError(`${this.baseUrl}${path}`, {
          method: "POST",
          headers: this.getHeaders(newToken),
          body: JSON.stringify(body),
          signal,
        });
      } else if (!this.getRefreshToken() && !this.hasCookieSession()) {
        this.handleUnauthorized();
      }
    }

    if (!res.ok) {
      throw new Error(await this.getErrorMessage(res, res.statusText || "Stream request failed"));
    }

    const reader = res.body?.getReader();
    if (!reader) throw new Error("No response body");

    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (line.startsWith("data: ")) {
          try {
            const data = JSON.parse(line.slice(6));
            yield data;
          } catch {
            // Skip malformed lines
          }
        }
      }
    }
  }

  /**
   * Download a protected resource with Authorization header (avoids JWT in URL).
   */
  async downloadAuthenticated(
    path: string,
    init?: { method?: "GET" | "POST"; body?: unknown },
  ): Promise<{ blob: Blob; filename: string | null }> {
    const method = init?.method ?? "GET";
    const buildOpts = (token?: string | null): RequestInit => ({
      method,
      headers: this.getHeaders(token ?? undefined),
      body:
        method !== "GET" && init?.body !== undefined
          ? JSON.stringify(init.body)
          : undefined,
    });

    let res = await this.fetchWithConnectionError(
      `${this.baseUrl}${path}`,
      buildOpts(),
    );

    if (res.status === 401) {
      const newToken = await this.tryRefreshToken();
      if (newToken) {
        res = await this.fetchWithConnectionError(
          `${this.baseUrl}${path}`,
          buildOpts(newToken),
        );
      } else if (!this.getRefreshToken() && !this.hasCookieSession()) {
        this.handleUnauthorized();
      }
    }

    if (!res.ok) {
      throw new Error(await this.getErrorMessage(res, "Download failed"));
    }

    const disposition = res.headers.get("Content-Disposition") ?? "";
    const filename = /filename="?([^";]+)"?/.exec(disposition)?.[1] ?? null;
    const blob = await res.blob();
    return { blob, filename };
  }

  cloudSourceStatus() {
    return this.get<{
      providers: Array<{
        provider: "drive" | "dropbox" | "onedrive";
        connected: boolean;
        configured: boolean;
        display_name: string | null;
        email: string | null;
        account_id: string | null;
        folders: number;
        documents: number;
      }>;
    }>("/api/v1/cloud-sources/status");
  }

  browseCloudSource(params: {
    provider: string;
    folder_id?: string;
    access_mode: "oauth" | "public";
    public_url?: string;
    search?: string;
    sort?: string;
    file_type?: string;
    page?: number;
    page_size?: number;
  }) {
    const query = new URLSearchParams();
    Object.entries(params).forEach(([key, value]) => {
      if (value !== undefined && value !== "") query.set(key, String(value));
    });
    return this.get<{
      provider: string;
      folder_id: string;
      folder_name: string;
      items: CloudBrowseItem[];
      page: number;
      page_size: number;
      total: number;
      has_more: boolean;
    }>(`/api/v1/cloud-sources/browse?${query.toString()}`);
  }

  inspectCloudPublicLink(url: string, provider?: string) {
    return this.post<{
      provider: "drive" | "dropbox" | "onedrive";
      folder_id: string;
      folder_name: string;
      public_url: string;
      item_count: number;
      pdf_count: number;
      folder_count: number;
    }>("/api/v1/cloud-sources/public-link", { url, provider });
  }

  previewCloudFile(params: {
    provider: string;
    file_id: string;
    access_mode: "oauth" | "public";
    public_url?: string;
    path?: string | null;
    name?: string;
  }) {
    const query = new URLSearchParams();
    Object.entries(params).forEach(([key, value]) => {
      if (value !== undefined && value !== null && value !== "") {
        query.set(key, String(value));
      }
    });
    return this.getBlob(`/api/v1/cloud-sources/preview?${query.toString()}`);
  }

  importCloudFiles(body: {
    provider: string;
    access_mode: "oauth" | "public";
    folder_id?: string;
    folder_name?: string;
    public_url?: string;
    retry_failed?: boolean;
    files: Array<{
      file_id: string;
      name: string;
      path?: string | null;
      modified_at?: string | null;
    }>;
  }) {
    return this.post<{
      queued: number;
      duplicates: number;
      failed: number;
      results: Array<{
        file_id: string;
        name: string;
        status: string;
        document_id?: string;
        document_status?: string;
        error?: string | null;
      }>;
    }>("/api/v1/cloud-sources/import", body);
  }

  cloudImportStatus(documentIds: string[]) {
    return this.post<{
      documents: Array<{
        document_id: string;
        status: string;
        processing_progress: number;
        processing_stage: string | null;
        error_message: string | null;
        original_name: string | null;
        page_count?: number;
      }>;
    }>("/api/v1/cloud-sources/import/status", { document_ids: documentIds });
  }

  retryCloudImport(documentIds: string[]) {
    return this.post<{ results: Array<{ document_id: string; status: string; error?: string }> }>(
      "/api/v1/cloud-sources/import/retry",
      { document_ids: documentIds },
    );
  }

  connectOneDrive() {
    return this.get<{ auth_url: string }>("/api/v1/onedrive/connect");
  }

  disconnectOneDrive() {
    return this.delete<{ connected: boolean }>("/api/v1/onedrive/disconnect");
  }

  listCloudConnections() {
    return this.get<{
      onedrive: Array<{
        id: string;
        name: string;
        access_mode: string;
        sync_status: string;
        last_error: string | null;
        last_synced_at: string | null;
        folder_url: string | null;
        document_count: number;
      }>;
    }>("/api/v1/cloud-sources/connections");
  }

  removeOneDriveConnection(id: string) {
    return this.delete<{ removed: boolean }>(
      `/api/v1/cloud-sources/onedrive/connections/${id}`,
    );
  }

  /** @deprecated Prefer Authorization header fetches; kept for legacy callers. */
  getPdfUrl(documentId: string): string {
    return `${this.baseUrl}/api/v1/documents/${documentId}/pdf`;
  }

  async meddraSearch(term: string, limit = 15, currentOnly = true) {
    const params = new URLSearchParams({
      term,
      limit: String(limit),
      current_only: currentOnly ? "1" : "0",
    });
    return this.get<{ version: string; count: number; results: unknown[] }>(
      `/api/v1/meddra/search?${params.toString()}`,
    );
  }

  async meddraAnalyze(narrative: string, release?: string, limit = 8) {
    return this.post<unknown>("/api/v1/meddra/coding/analyze", {
      narrative,
      release,
      limit,
    });
  }

  async meddraMap(text: string, useAi = true, debug = false) {
    return this.post<unknown>("/api/v1/meddra/coding/mapping/jobs", {
      text,
      use_ai: useAi,
      debug,
    });
  }

  async meddraAssessCase(narrative: string, debug = false) {
    return this.post<unknown>("/api/v1/meddra/cases/assess", {
      narrative,
      debug,
    });
  }

  async meddraIngest(payload: { archive?: File; files?: File[]; embed?: boolean }) {
    const form = new FormData();
    if (payload.archive) {
      form.append("archive", payload.archive);
    }
    for (const file of payload.files || []) {
      form.append("files", file);
    }
    form.append("embed", payload.embed === false ? "false" : "true");
    return this.postForm<unknown>("/api/v1/meddra/admin/ingest", form);
  }
}

export const api = new ApiClient(API_BASE);
export { API_BASE, CONNECTION_ERROR_BANNER_MESSAGE, CONNECTION_ERROR_MESSAGE, setAuthMarkerCookie };
