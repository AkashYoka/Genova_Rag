"use client";

import { create } from "zustand";
import { api } from "@/lib/api";
import { saveSessionAttachments } from "@/lib/chat-attachments";

export interface SourceBoundingBox {
  left: number;
  top: number;
  width: number;
  height: number;
  unit?: "percent" | "pixels" | "pdf";
}

export interface SourceChunk {
  text: string;
  filename: string;
  /** 1-based PDF page from the backend; 0 means page unknown. */
  page: number;
  score?: number;
  confidence?: number;
  /** JSON bbox string from the API (`[[x0,y0,x1,y1], ...]` normalized). */
  bbox?: string | null;
  highlightRects?: SourceBoundingBox[];
  /** Layout/content kind from retrieval: table, paragraph, list, heading, … */
  chunk_type?: string | null;
}

export interface LlmUsage {
  input_tokens?: number;
  output_tokens?: number;
  total_tokens?: number;
  estimated_cost_usd?: number;
  pricing_note?: string;
  cost_type?: "estimated" | "billed";
  model_id?: string;
  provider?: string;
}

/** User-safe Answer Details metrics (no internal scores / prompts). */
export interface AnswerMetrics {
  total_ms?: number | null;
  retrieval_ms?: number | null;
  embed_ms?: number | null;
  rerank_ms?: number | null;
  hydrate_ms?: number | null;
  generation_ms?: number | null;
  documents_referenced?: string[];
  sources_used?: number | null;
  model?: string | null;
  provider?: string | null;
  input_tokens?: number | null;
  output_tokens?: number | null;
  compaction_triggered?: boolean | null;
  compaction_tokens_before?: number | null;
  compaction_tokens_after?: number | null;
  compaction_ratio?: number | null;
}

export interface QuizOption {
  id: string;
  text: string;
}

export interface QuizSourceRef {
  filename?: string | null;
  page?: number | null;
}

export interface QuizQuestion {
  id: string;
  question: string;
  options: QuizOption[];
  correct_option_id: string;
  explanation?: string;
  source?: QuizSourceRef | null;
}

export interface QuizState {
  current_index: number;
  answers: Record<string, string>;
  completed: boolean;
}

export interface QuizPayload {
  id: string;
  mode: "conversation" | "document" | "summary" | string;
  title: string;
  questions: QuizQuestion[];
  state?: QuizState;
}

export interface AttachedDocument {
  id: string;
  filename: string;
}

export interface ChatMsg {
  branch_id?: string;
  parent_message_id?: string;
  id: string;
  role: "user" | "assistant";
  content: string;
  sources: SourceChunk[];
  attachments?: AttachedDocument[];
  feedback?: "up" | "down" | null;
  isStreaming?: boolean;
  response_time_ms?: number;
  usage?: LlmUsage;
  llm_provider?: string;
  answer_metrics?: AnswerMetrics | null;
  quiz?: QuizPayload | null;
}

export interface ChatSession {
  id: string;
  title: string;
  created_at: string;
}

type Setter<T> = T | ((prev: T) => T);

interface ChatStore {
  messages: ChatMsg[];
  input: string;
  streaming: boolean;
  isTyping: boolean;
  historyLoading: boolean;
  sessions: ChatSession[];
  activeSessionId: string | null;

  currentBranchId: string | null;
  setCurrentBranchId: (id: string | null) => void;

  setMessages: (value: Setter<ChatMsg[]>) => void;
  setInput: (value: Setter<string>) => void;
  setStreaming: (value: Setter<boolean>) => void;
  setIsTyping: (value: Setter<boolean>) => void;
  setHistoryLoading: (value: Setter<boolean>) => void;
  setSessions: (value: Setter<ChatSession[]>) => void;
  setActiveSessionId: (value: Setter<string | null>) => void;
  fetchSessions: () => Promise<void>;
  createSession: (
    title: string,
    options?: { attachments?: AttachedDocument[] },
  ) => Promise<string>;
  renameSession: (id: string, title: string) => Promise<void>;
  deleteSession: (id: string) => Promise<void>;
  fetchSessionHistory: (id: string) => Promise<void>;
  resetChat: () => void;
}

const resolveValue = <T>(value: Setter<T>, current: T): T =>
  typeof value === "function" ? (value as (prev: T) => T)(current) : value;

export const useChatStore = create<ChatStore>((set, get) => ({
  messages: [],
  input: "",
  streaming: false,
  isTyping: false,
  historyLoading: false,
  sessions: [],
  activeSessionId: null,
  currentBranchId: null,

  setMessages(value) {
    set((state) => ({ messages: resolveValue(value, state.messages) }));
  },

  setInput(value) {
    set((state) => ({ input: resolveValue(value, state.input) }));
  },

  setStreaming(value) {
    set((state) => ({ streaming: resolveValue(value, state.streaming) }));
  },

  setIsTyping(value) {
    set((state) => ({ isTyping: resolveValue(value, state.isTyping) }));
  },

  setHistoryLoading(value) {
    set((state) => ({
      historyLoading: resolveValue(value, state.historyLoading),
    }));
  },

  setSessions(value) {
    set((state) => ({ sessions: resolveValue(value, state.sessions) }));
  },

  setActiveSessionId(value) {
    set((state) => ({
      activeSessionId: resolveValue(value, state.activeSessionId),
    }));
  },

  setCurrentBranchId(id) {
    set({ currentBranchId: id });
  },

  async fetchSessions() {
    try {
      const data = await api.get<ChatSession[]>("/api/v1/chat/sessions");

      set({ sessions: data });

      if (data.length > 0 && !get().activeSessionId) {
        set({ activeSessionId: data[0].id });
        await get().fetchSessionHistory(data[0].id);
      }
    } catch (err) {
      // Gracefully ignore missing endpoint during CI/tests
      console.warn("Chat sessions endpoint unavailable:", err);

      set({
        sessions: [],
        activeSessionId: null,
      });
    }
  },

  async createSession(title, options) {
    try {
      const session = await api.post<ChatSession>("/api/v1/chat/sessions", {
        title,
      });
      // Persist chips before activating so ChatPanel's restore effect sees them.
      if (options?.attachments?.length) {
        saveSessionAttachments(session.id, options.attachments);
      }
      set((state) => ({
        sessions: [session, ...state.sessions],
        activeSessionId: session.id,
        messages: [],
      }));
      return session.id;
    } catch (err) {
      console.error("Failed to create chat session:", err);
      throw err;
    }
  },

  async renameSession(id, title) {
    try {
      const updated = await api.put<ChatSession>(
        `/api/v1/chat/sessions/${id}`,
        { title },
      );
      set((state) => ({
        sessions: state.sessions.map((s) => (s.id === id ? updated : s)),
      }));
    } catch (err) {
      console.error("Failed to rename chat session:", err);
      throw err;
    }
  },

  async deleteSession(id) {
    try {
      await api.delete(`/api/v1/chat/sessions/${encodeURIComponent(id)}`);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      // Idempotent: first click may have deleted on the server while the
      // client failed parsing an empty 204 — treat "not found" as success.
      if (!/not found/i.test(message)) {
        console.error("Failed to delete chat session:", err);
        throw err;
      }
    }

    set((state) => {
      const nextSessions = state.sessions.filter((s) => s.id !== id);
      let nextActiveId = state.activeSessionId;
      if (state.activeSessionId === id) {
        nextActiveId = nextSessions.length > 0 ? nextSessions[0].id : null;
      }
      return {
        sessions: nextSessions,
        activeSessionId: nextActiveId,
      };
    });
    const activeId = get().activeSessionId;
    if (activeId) {
      await get().fetchSessionHistory(activeId);
    } else {
      set({ messages: [] });
    }
  },

  async fetchSessionHistory(id) {
    set({ historyLoading: true });
    try {
      const data = await api.get<{ messages: ChatMsg[] }>(
        `/api/v1/chat/history/session/${id}`,
      );
      // Ignore stale responses if the user already switched sessions.
      if (get().activeSessionId !== id) return;
      set({ messages: data.messages });
    } catch (err) {
      console.error("Failed to fetch session history:", err);
    } finally {
      if (get().activeSessionId === id) {
        set({ historyLoading: false });
      }
    }
  },

  resetChat() {
    set({
      messages: [],
      input: "",
      streaming: false,
      isTyping: false,
      historyLoading: false,
      sessions: [],
      activeSessionId: null,
      currentBranchId: null,
    });
  },
}));
