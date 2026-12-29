"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  AlertCircle,
  ArrowLeft,
  MessageSquare,
  RefreshCw,
} from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  clearHierarchyCache,
  collectAllTables,
  countTablesInTree,
  fetchDocumentHierarchy,
  fetchDocumentIndexStatus,
  fetchRelatedSections,
  fetchSectionChunks,
  fetchSectionTables,
  findSectionById,
  findSectionPath,
  flattenSections,
} from "@/lib/document-hierarchy";
import {
  collectExpandableSectionIds,
  type SectionChunksLoading,
  type SectionChunksMap,
} from "@/lib/hierarchy-tree-model";
import { queueDocChat } from "@/lib/chat-attachments";
import type {
  DocumentHierarchyResponse,
  DocumentIndexStatusResponse,
  ExplorerSelection,
  ExplorerTab,
  HierarchyChunk,
  RelatedSectionsResponse,
  SectionTableMeta,
} from "@/types/document-hierarchy";
import { HierarchyExplorer } from "./HierarchyExplorer";
import { HowToRead } from "./HowToRead";
import { SectionDetailPanel } from "./SectionDetailPanel";
import { TablesPanel } from "./TablesPanel";

interface DocumentExplorerProps {
  documentId: string;
  fallbackName?: string;
  pageCount?: number;
}

export function DocumentExplorer({
  documentId,
  fallbackName,
  pageCount,
}: DocumentExplorerProps) {
  const [hierarchy, setHierarchy] = useState<DocumentHierarchyResponse | null>(
    null,
  );
  const [indexStatus, setIndexStatus] =
    useState<DocumentIndexStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selection, setSelection] = useState<ExplorerSelection>({
    kind: "document",
  });
  const [expandedIds, setExpandedIds] = useState<Set<string>>(new Set());
  const [tab, setTab] = useState<ExplorerTab>("contents");

  const [chunks, setChunks] = useState<HierarchyChunk[]>([]);
  const [sectionTables, setSectionTables] = useState<SectionTableMeta[]>([]);
  const [related, setRelated] = useState<RelatedSectionsResponse | null>(null);
  const [loadingChunks, setLoadingChunks] = useState(false);
  const [loadingRelated, setLoadingRelated] = useState(false);
  const [chunksError, setChunksError] = useState<string | null>(null);
  const [relatedError, setRelatedError] = useState<string | null>(null);
  const [chunksBySection, setChunksBySection] = useState<SectionChunksMap>({});
  const [loadingBySection, setLoadingBySection] =
    useState<SectionChunksLoading>({});
  const chunksBySectionRef = useRef<SectionChunksMap>({});
  const chunkFetchInflight = useRef<Set<string>>(new Set());

  useEffect(() => {
    chunksBySectionRef.current = chunksBySection;
  }, [chunksBySection]);

  const loadRoot = useCallback(
    async (opts?: { bustCache?: boolean }) => {
      setLoading(true);
      setError(null);
      if (opts?.bustCache) clearHierarchyCache(documentId);
      try {
        const [hier, status] = await Promise.all([
          fetchDocumentHierarchy(documentId),
          fetchDocumentIndexStatus(documentId).catch(() => null),
        ]);
        setHierarchy(hier);
        setIndexStatus(status);
        if ((hier.section_count ?? 0) === 0) {
          setError(
            "This document has no hierarchical index yet.",
          );
        }
      } catch (err) {
        setHierarchy(null);
        setIndexStatus(null);
        setError(
          err instanceof Error
            ? err.message
            : "Could not load document hierarchy.",
        );
      } finally {
        setLoading(false);
      }
    },
    [documentId],
  );

  useEffect(() => {
    void loadRoot();
  }, [loadRoot]);

  // Tree starts fully collapsed (document → top-level sections only).

  // Lazily load section chunks for expanded branches (paragraph/table leaves).
  useEffect(() => {
    if (!hierarchy) return;
    let cancelled = false;
    const pending = [...expandedIds].filter((sectionId) => {
      const section = findSectionById(hierarchy.sections, sectionId);
      if (!section) return false;
      if ((section.chunk_count ?? 0) <= 0 && (section.tables?.length ?? 0) <= 0) {
        return false;
      }
      if (chunksBySectionRef.current[sectionId] !== undefined) return false;
      if (chunkFetchInflight.current.has(sectionId)) return false;
      return true;
    });
    if (!pending.length) return;

    for (const id of pending) chunkFetchInflight.current.add(id);
    setLoadingBySection((prev) => {
      const next = { ...prev };
      for (const id of pending) next[id] = true;
      return next;
    });

    void Promise.all(
      pending.map(async (sectionId) => {
        try {
          const resp = await fetchSectionChunks(documentId, sectionId, {
            includeContent: true,
            limit: 500,
          });
          if (cancelled) return;
          setChunksBySection((prev) => ({
            ...prev,
            [sectionId]: resp.chunks ?? [],
          }));
        } catch {
          if (cancelled) return;
          setChunksBySection((prev) => ({
            ...prev,
            [sectionId]: [],
          }));
        } finally {
          chunkFetchInflight.current.delete(sectionId);
          if (cancelled) return;
          setLoadingBySection((prev) => ({
            ...prev,
            [sectionId]: false,
          }));
        }
      }),
    );

    return () => {
      cancelled = true;
    };
  }, [hierarchy, expandedIds, documentId]);

  const flatSections = useMemo(
    () => (hierarchy ? flattenSections(hierarchy.sections) : []),
    [hierarchy],
  );

  const selectedSectionId =
    selection.kind === "section" || selection.kind === "chunk"
      ? selection.sectionId
      : null;

  const selectedSection = useMemo(() => {
    if (!hierarchy || !selectedSectionId) return null;
    return findSectionById(hierarchy.sections, selectedSectionId);
  }, [hierarchy, selectedSectionId]);

  const breadcrumb = useMemo(() => {
    if (!hierarchy || !selectedSectionId) return [];
    return findSectionPath(hierarchy.sections, selectedSectionId);
  }, [hierarchy, selectedSectionId]);

  const partNumberById = useMemo(() => {
    const map: Record<string, number> = {};
    flatSections.forEach((section, index) => {
      map[section.section_id] = index + 1;
    });
    return map;
  }, [flatSections]);

  const partNumber = selectedSectionId
    ? partNumberById[selectedSectionId] ?? 0
    : 0;

  useEffect(() => {
    if (!selectedSectionId) {
      setChunks([]);
      setSectionTables([]);
      setRelated(null);
      setChunksError(null);
      setRelatedError(null);
      return;
    }

    const cached = chunksBySectionRef.current[selectedSectionId];
    if (cached) {
      setChunks(cached);
      setLoadingChunks(false);
    }

    let cancelled = false;
    const run = async () => {
      if (!cached) setLoadingChunks(true);
      setLoadingRelated(true);
      setChunksError(null);
      setRelatedError(null);
      try {
        const [chunkResp, tableResp, relatedResp] = await Promise.all([
          fetchSectionChunks(documentId, selectedSectionId),
          fetchSectionTables(documentId, selectedSectionId).catch(() => null),
          fetchRelatedSections(documentId, selectedSectionId),
        ]);
        if (cancelled) return;
        const loaded = chunkResp.chunks ?? [];
        setChunks(loaded);
        setChunksBySection((prev) => ({
          ...prev,
          [selectedSectionId]: loaded,
        }));
        setSectionTables(tableResp?.tables ?? selectedSection?.tables ?? []);
        setRelated(relatedResp);
      } catch (err) {
        if (cancelled) return;
        if (!cached) setChunks([]);
        setRelated(null);
        const message =
          err instanceof Error ? err.message : "Failed to load section details.";
        setChunksError(message);
        setRelatedError(message);
      } finally {
        if (!cancelled) {
          setLoadingChunks(false);
          setLoadingRelated(false);
        }
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, [documentId, selectedSectionId, selectedSection?.tables]);

  const allTables = useMemo(
    () => (hierarchy ? collectAllTables(hierarchy.sections) : []),
    [hierarchy],
  );
  const tableCount = useMemo(
    () => (hierarchy ? countTablesInTree(hierarchy.sections) : 0),
    [hierarchy],
  );

  const report = hierarchy?.report ?? indexStatus?.report ?? null;
  const resolvedPageCount =
    report?.page_count ??
    pageCount ??
    (typeof report?.pages_covered === "number" ? report.pages_covered : null);
  const documentName = hierarchy?.filename || fallbackName || "Document";
  const showTablesTab = tableCount > 0;

  useEffect(() => {
    if (tab === "tables" && !showTablesTab) setTab("contents");
  }, [tab, showTablesTab]);

  const expandAllSections = useCallback(() => {
    if (!hierarchy) return;
    setExpandedIds((prev) => {
      const ids = collectExpandableSectionIds(hierarchy.sections);
      if (ids.length === prev.size && ids.every((id) => prev.has(id))) {
        return prev;
      }
      return new Set(ids);
    });
  }, [hierarchy]);

  const onToggleExpand = (sectionId: string) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(sectionId)) next.delete(sectionId);
      else next.add(sectionId);
      return next;
    });
  };

  const selectSection = (sectionId: string) => {
    setSelection({ kind: "section", sectionId });
    setTab("contents");
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (hierarchy) {
        for (const node of findSectionPath(hierarchy.sections, sectionId)) {
          next.add(node.section_id);
        }
      }
      return next;
    });
  };

  const selectChunk = (chunkId: string, sectionId?: string) => {
    const targetSection = sectionId || selectedSectionId;
    if (!targetSection) return;
    if (!chunkId) {
      setSelection({ kind: "section", sectionId: targetSection });
      return;
    }
    setSelection({ kind: "chunk", sectionId: targetSection, chunkId });
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (hierarchy) {
        for (const node of findSectionPath(hierarchy.sections, targetSection)) {
          next.add(node.section_id);
        }
      } else {
        next.add(targetSection);
      }
      return next;
    });
  };

  const selectTreeChunk = (sectionId: string, chunkId: string) => {
    selectChunk(chunkId, sectionId);
  };

  const openInChat = () => {
    queueDocChat({ id: documentId, filename: documentName });
    window.location.href = `/dashboard?docId=${encodeURIComponent(documentId)}`;
  };

  if (loading) {
    return (
      <div className="flex h-full min-h-[60vh] flex-col gap-4 p-6">
        <Skeleton className="h-12 w-full max-w-xl" />
        <Skeleton className="h-[min(70vh,640px)] w-full" />
      </div>
    );
  }

  if (error && !hierarchy) {
    return (
      <div className="flex min-h-[50vh] flex-col items-center justify-center gap-3 px-6 text-center">
        <AlertCircle className="h-7 w-7 text-[var(--gd-negative)]" />
        <p className="max-w-md text-sm text-[var(--gd-text)]">{error}</p>
        <div className="flex gap-2">
          <Button
            variant="outline"
            onClick={() => void loadRoot({ bustCache: true })}
          >
            <RefreshCw className="mr-1.5 h-3.5 w-3.5" />
            Retry
          </Button>
          <Link
            href="/documents"
            className="inline-flex h-9 items-center rounded-md px-3 text-sm text-[var(--gd-muted)] hover:text-[var(--gd-text)]"
          >
            Back to documents
          </Link>
        </div>
      </div>
    );
  }

  if (!hierarchy) return null;

  const isTreeMap = tab === "contents";
  const showInlineDetail = Boolean(selectedSection) && !isTreeMap;

  const detailPanel = selectedSection ? (
    <SectionDetailPanel
      section={selectedSection}
      partNumber={partNumber || 1}
      partTotal={flatSections.length || hierarchy.section_count}
      breadcrumb={breadcrumb}
      chunks={chunks}
      tables={sectionTables}
      related={related}
      selectedChunkId={
        selection.kind === "chunk" ? selection.chunkId : null
      }
      loadingChunks={loadingChunks}
      loadingRelated={loadingRelated}
      chunksError={chunksError}
      relatedError={relatedError}
      onSelectChunk={(chunkId) => selectChunk(chunkId)}
      onSelectSection={selectSection}
      onBackToContents={() => setSelection({ kind: "document" })}
      onBackToParent={
        selectedSection.parent_section_id
          ? () => selectSection(selectedSection.parent_section_id!)
          : undefined
      }
    />
  ) : null;

  return (
    <div className="flex h-full min-h-0 flex-col bg-[var(--gd-ground)]">
      <header className="shrink-0 border-b border-[var(--gd-border)] bg-[var(--gd-surface)] px-4 py-2 md:px-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0 space-y-1">
            <div className="flex items-center gap-2 text-xs text-[var(--gd-muted)]">
              <Link
                href="/documents"
                className="inline-flex items-center gap-1 hover:text-[var(--gd-text)]"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                Documents
              </Link>
              <span>/</span>
              <span>Explorer</span>
            </div>
            <h1 className="truncate text-lg font-semibold tracking-tight text-[var(--gd-text)]">
              {documentName}
            </h1>
            <p className="text-xs text-[var(--gd-muted)]">
              {[
                `${hierarchy.section_count} parts`,
                `${hierarchy.chunk_count} chunks`,
                resolvedPageCount != null ? `${resolvedPageCount} pages` : null,
                hierarchy.chunk_strategy || null,
              ]
                .filter(Boolean)
                .join(" · ")}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              className="h-8 gap-1.5"
              onClick={() => {
                void loadRoot({ bustCache: true });
                toast.message("Refreshing…");
              }}
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh
            </Button>
            <Button size="sm" className="h-8 gap-1.5" onClick={openInChat}>
              <MessageSquare className="h-3.5 w-3.5" />
              Open chat
            </Button>
          </div>
        </div>

        {error ? (
          <p className="mb-2 text-xs text-[var(--gd-warning)]">{error}</p>
        ) : null}
      </header>

      {isTreeMap ? (
        <div className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[minmax(280px,0.82fr)_minmax(420px,1.18fr)]">
          <div className="min-h-[42vh] min-w-0 border-b border-[var(--gd-border)] lg:min-h-0 lg:border-r lg:border-b-0">
            <HierarchyExplorer
              documentName={documentName}
              pageCount={resolvedPageCount}
              partCount={hierarchy.section_count}
              chunkCount={hierarchy.chunk_count}
              partNumbers={partNumberById}
              sections={hierarchy.sections}
              expandedIds={expandedIds}
              selectedSectionId={selectedSectionId}
              selectedChunkId={
                selection.kind === "chunk" ? selection.chunkId : null
              }
              chunksBySection={chunksBySection}
              loadingBySection={loadingBySection}
              onToggleExpand={onToggleExpand}
              onSelectDocument={() => setSelection({ kind: "document" })}
              onSelectSection={selectSection}
              onSelectChunk={selectTreeChunk}
              onExpandAll={expandAllSections}
              onCollapseAll={() => setExpandedIds(new Set())}
              onSearchActive={(active) => {
                if (active) expandAllSections();
              }}
            />
          </div>
          <aside className="min-h-0 min-w-0 overflow-y-auto bg-[var(--gd-ground)] px-4 py-4 md:px-5">
            {selectedSection ? (
              detailPanel
            ) : (
              <div className="rounded-lg border border-[var(--gd-border)] bg-[var(--gd-surface)] p-4">
                <h2 className="text-sm font-semibold text-[var(--gd-text)]">
                  {documentName}
                </h2>
                <p className="mt-1 text-[13px] leading-relaxed text-[var(--gd-muted)]">
                  This document is split into {hierarchy.section_count} section
                  {hierarchy.section_count === 1 ? "" : "s"} and{" "}
                  {hierarchy.chunk_count} passage
                  {hierarchy.chunk_count === 1 ? "" : "s"}
                  {resolvedPageCount != null
                    ? ` across ${resolvedPageCount} pages`
                    : ""}
                  . Open a section to see the passages that belong to it.
                </p>
                <button
                  type="button"
                  className="mt-3 text-[13px] text-[var(--gd-accent)] hover:underline"
                  onClick={() => setSelection({ kind: "document" })}
                >
                  Back to document
                </button>
              </div>
            )}
          </aside>
        </div>
      ) : (
        <div className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[minmax(300px,440px)_minmax(0,1fr)]">
          <aside className="min-h-0 border-b border-[var(--gd-border)] bg-[var(--gd-surface)] lg:border-b-0 lg:border-r">
            {tab === "tables" ? (
              <div className="h-full overflow-y-auto p-4">
                <TablesPanel
                  tables={allTables}
                  emptyLabel="No tables were indexed for this document."
                  onSelectSection={selectSection}
                />
              </div>
            ) : null}
          </aside>

          <main className="min-h-0 overflow-y-auto px-4 py-5 md:px-8 md:py-6">
            {!selectedSection ? (
              <div className="mx-auto max-w-xl">
                <HowToRead />
              </div>
            ) : null}

            {showInlineDetail ? detailPanel : null}
          </main>
        </div>
      )}
    </div>
  );
}
