"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  FileText,
  FoldVertical,
  Search,
  Table2,
  UnfoldVertical,
} from "lucide-react";

import { cn } from "@/lib/utils";
import {
  buildEnrichedTree,
  collectExpandableSectionIds,
  collectVisibleMatchIds,
  flattenEnrichedTree,
  nodeMatchesQuery,
  sectionChildSummary,
  type EnrichedTreeNode,
  type HierarchyKindFilter,
  type HierarchyRow,
  type SectionChunksLoading,
  type SectionChunksMap,
} from "@/lib/hierarchy-tree-model";
import type { SectionTreeNode } from "@/types/document-hierarchy";

const KIND_FILTERS: Array<{ id: HierarchyKindFilter; label: string }> = [
  { id: "all", label: "All" },
  { id: "section", label: "Sections" },
  { id: "paragraph", label: "Passages" },
  { id: "table", label: "Tables" },
];

const ROW_HEIGHT = 56;
const OVERSCAN = 10;
const VIRTUALIZE_AFTER = 180;
const CONNECTOR = "color-mix(in oklab, var(--gd-muted) 78%, var(--gd-text))";

function kindLabel(kind: EnrichedTreeNode["kind"]): string {
  if (kind === "document") return "Document";
  if (kind === "section") return "Section";
  if (kind === "table") return "Table";
  if (kind === "loading") return "Loading";
  return "Passage";
}

function fileTypeLabel(name: string): string {
  const ext = name.split(".").pop()?.toUpperCase();
  return ext && ext !== name.toUpperCase() ? ext : "Document";
}

function TreeConnectors({
  depth,
  isLast,
  ancestorContinues,
}: {
  depth: number;
  isLast: boolean;
  ancestorContinues: boolean[];
}) {
  if (depth <= 0) return <span className="w-3 shrink-0" aria-hidden />;
  return (
    <span className="relative flex shrink-0 self-stretch" aria-hidden>
      {Array.from({ length: depth }).map((_, index) => {
        const lastCol = index === depth - 1;
        const continueLine = lastCol ? !isLast : Boolean(ancestorContinues[index]);
        return (
          <span key={index} className="relative w-5">
            {lastCol || continueLine ? (
              <span
                className="absolute left-[9px] w-[1.5px]"
                style={{
                  background: CONNECTOR,
                  top: 0,
                  height: lastCol && isLast ? "50%" : "100%",
                }}
              />
            ) : null}
            {lastCol ? (
              <span
                className="absolute top-1/2 left-[9px] h-[1.5px] w-2.5"
                style={{ background: CONNECTOR }}
              />
            ) : null}
          </span>
        );
      })}
    </span>
  );
}

function nodeMeta(node: EnrichedTreeNode): string {
  const parts = [kindLabel(node.kind)];
  if (node.pageLabel) parts.push(node.pageLabel);
  if (node.kind === "section") {
    const summary = sectionChildSummary(node);
    if (summary) parts.push(summary);
  } else if (node.kind === "document" && node.subtitle) {
    parts.push(node.subtitle);
  } else if (
    (node.kind === "paragraph" || node.kind === "table") &&
    node.preview &&
    node.preview !== node.title
  ) {
    parts.push(node.preview);
  }
  return parts.join(" · ");
}

function HierarchyRowView({
  row,
  expanded,
  selected,
  parentSelected,
  siblingOfSelected,
  matched,
  onToggle,
  onSelect,
}: {
  row: HierarchyRow;
  expanded: boolean;
  selected: boolean;
  parentSelected: boolean;
  siblingOfSelected: boolean;
  matched: boolean;
  onToggle: () => void;
  onSelect: () => void;
}) {
  const { node, depth } = row;
  const canExpand =
    node.kind === "section" && (node.childCount > 0 || node.children.length > 0);
  const Icon = node.kind === "table" ? Table2 : FileText;
  const heading =
    node.kind === "section" && node.partNumber
      ? `${node.partNumber}. ${node.title}`
      : node.title;

  return (
    <div
      role="treeitem"
      aria-level={depth + 1}
      aria-expanded={canExpand ? expanded : undefined}
      aria-selected={selected}
      data-node-id={node.id}
      className={cn(
        "flex h-14 items-stretch border-b border-[var(--gd-rule)]",
        selected
          ? "bg-[var(--gd-accent-soft)]"
          : parentSelected
            ? "bg-[color-mix(in_oklab,var(--gd-accent)_6%,var(--gd-surface))]"
            : siblingOfSelected
              ? "bg-[var(--gd-raised)]/70"
              : node.kind === "document"
                ? "bg-[var(--gd-raised)]/45"
                : "bg-[var(--gd-surface)] hover:bg-[var(--gd-raised)]/55",
        matched && !selected ? "ring-1 ring-inset ring-[var(--gd-accent)]/35" : null,
      )}
    >
      <TreeConnectors
        depth={depth}
        isLast={row.isLast}
        ancestorContinues={row.ancestorContinues}
      />
      <div className="flex min-w-0 flex-1 items-center gap-1.5 pr-3">
        {canExpand ? (
          <button
            type="button"
            aria-label={expanded ? `Collapse ${node.title}` : `Expand ${node.title}`}
            className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-[var(--gd-muted)] outline-none hover:bg-[var(--gd-raised)] hover:text-[var(--gd-text)] focus-visible:ring-2 focus-visible:ring-[color-mix(in_oklab,var(--gd-accent)_30%,transparent)]"
            onClick={(event) => {
              event.stopPropagation();
              onToggle();
            }}
          >
            {expanded ? (
              <ChevronDown className="h-4 w-4" />
            ) : (
              <ChevronRight className="h-4 w-4" />
            )}
          </button>
        ) : (
          <span
            className={cn(
              "inline-flex h-7 w-7 shrink-0 items-center justify-center",
              node.kind === "document"
                ? "text-[var(--gd-accent)]"
                : "text-[var(--gd-faint)]",
            )}
          >
            <Icon className="h-3.5 w-3.5" />
          </span>
        )}
        <button
          type="button"
          onClick={onSelect}
          title={heading}
          className="flex min-w-0 flex-1 items-center gap-3 py-1.5 text-left outline-none focus-visible:underline"
        >
          <span className="min-w-0 flex-1">
            <span
              className={cn(
                "block truncate text-[13px] text-[var(--gd-text)]",
                node.kind === "document" || node.kind === "section"
                  ? "font-medium"
                  : "font-normal",
              )}
            >
              {heading}
            </span>
            <span className="mt-0.5 block truncate text-[11px] text-[var(--gd-muted)]">
              {nodeMeta(node)}
            </span>
          </span>
          {node.kind === "section" && node.childCount > 0 ? (
            <span className="shrink-0 rounded-md bg-[var(--gd-raised)] px-1.5 py-0.5 text-[11px] tabular-nums text-[var(--gd-muted)]">
              {node.childCount}
            </span>
          ) : null}
          {node.kind === "document" && node.childCount > 0 ? (
            <span className="shrink-0 rounded-md bg-[var(--gd-surface)] px-1.5 py-0.5 text-[11px] tabular-nums text-[var(--gd-muted)]">
              {node.childCount}
            </span>
          ) : null}
        </button>
      </div>
    </div>
  );
}

export function HierarchyExplorer({
  documentName,
  pageCount,
  partCount,
  chunkCount,
  partNumbers,
  sections,
  expandedIds,
  selectedSectionId,
  selectedChunkId,
  chunksBySection,
  loadingBySection,
  onToggleExpand,
  onSelectDocument,
  onSelectSection,
  onSelectChunk,
  onExpandAll,
  onCollapseAll,
  onSearchActive,
}: {
  documentName: string;
  pageCount?: number | null;
  partCount: number;
  chunkCount: number;
  partNumbers?: Record<string, number>;
  sections: SectionTreeNode[];
  expandedIds: Set<string>;
  selectedSectionId: string | null;
  selectedChunkId?: string | null;
  chunksBySection: SectionChunksMap;
  loadingBySection: SectionChunksLoading;
  onToggleExpand: (sectionId: string) => void;
  onSelectDocument: () => void;
  onSelectSection: (sectionId: string) => void;
  onSelectChunk: (sectionId: string, chunkId: string) => void;
  onExpandAll: () => void;
  onCollapseAll: () => void;
  onSearchActive?: (active: boolean) => void;
}) {
  const [query, setQuery] = useState("");
  const [kindFilter, setKindFilter] = useState<HierarchyKindFilter>("all");
  const scrollerRef = useRef<HTMLDivElement>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [viewportHeight, setViewportHeight] = useState(640);

  const enrichedRoot = useMemo(
    () =>
      buildEnrichedTree({
        documentName,
        pageCount,
        sectionCount: partCount,
        chunkCount,
        sections,
        expandedIds,
        chunksBySection,
        loadingBySection,
        partNumbers,
      }),
    [
      documentName,
      pageCount,
      partCount,
      chunkCount,
      sections,
      expandedIds,
      chunksBySection,
      loadingBySection,
      partNumbers,
    ],
  );

  const matchIds = useMemo(
    () => collectVisibleMatchIds(enrichedRoot, query, kindFilter),
    [enrichedRoot, query, kindFilter],
  );

  const rows = useMemo(() => {
    const flat = flattenEnrichedTree(enrichedRoot);
    if (!matchIds) return flat;
    return flat.filter((row) => matchIds.has(row.node.id));
  }, [enrichedRoot, matchIds]);

  const selectedNodeId = selectedChunkId && selectedSectionId
    ? `chunk:${selectedSectionId}:${selectedChunkId}`
    : selectedSectionId;

  const selectedRow = rows.find((row) => row.node.id === selectedNodeId) ?? null;
  const matchCount = query.trim()
    ? rows.filter((row) => nodeMatchesQuery(row.node, query)).length
    : 0;
  const hasVisibleMatches = rows.some((row) => row.node.kind !== "document");
  const loadingContent = Object.values(loadingBySection).some(Boolean);
  const expandableIds = useMemo(
    () => collectExpandableSectionIds(sections),
    [sections],
  );
  const allExpanded =
    expandableIds.length > 0 &&
    expandableIds.every((id) => expandedIds.has(id));

  const searchActive = Boolean(query.trim()) || kindFilter !== "all";
  useEffect(() => {
    if (searchActive) onSearchActive?.(true);
  }, [searchActive, onSearchActive]);

  useEffect(() => {
    const el = scrollerRef.current;
    if (!el) return;
    const update = () => setViewportHeight(el.clientHeight);
    update();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!selectedNodeId || !scrollerRef.current) return;
    const index = rows.findIndex((row) => row.node.id === selectedNodeId);
    if (index < 0) return;
    const top = index * ROW_HEIGHT;
    const bottom = top + ROW_HEIGHT;
    const viewTop = scrollerRef.current.scrollTop;
    const viewBottom = viewTop + scrollerRef.current.clientHeight;
    if (top < viewTop || bottom > viewBottom) {
      const nextTop = Math.max(0, top - ROW_HEIGHT * 2);
      if (typeof scrollerRef.current.scrollTo === "function") {
        scrollerRef.current.scrollTo({ top: nextTop });
      } else {
        scrollerRef.current.scrollTop = nextTop;
      }
    }
  }, [selectedNodeId, rows]);

  const virtualize = rows.length > VIRTUALIZE_AFTER;
  const start = virtualize
    ? Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - OVERSCAN)
    : 0;
  const end = virtualize
    ? Math.min(
        rows.length,
        Math.ceil((scrollTop + viewportHeight) / ROW_HEIGHT) + OVERSCAN,
      )
    : rows.length;
  const visibleRows = rows.slice(start, end);

  const selectRow = (node: EnrichedTreeNode) => {
    if (node.kind === "document") {
      onSelectDocument();
      return;
    }
    if (node.kind === "section" && node.sectionId) {
      onSelectSection(node.sectionId);
      return;
    }
    if ((node.kind === "paragraph" || node.kind === "table") && node.sectionId) {
      if (node.chunkId) onSelectChunk(node.sectionId, node.chunkId);
      else onSelectSection(node.sectionId);
    }
  };

  return (
    <div
      className="flex h-full min-h-0 flex-col bg-[var(--gd-surface)]"
      data-testid="hierarchy-explorer"
    >
      <div className="shrink-0 border-b border-[var(--gd-border)] px-3 py-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative min-w-[180px] flex-1">
            <Search
              className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--gd-faint)]"
              aria-hidden
            />
            <input
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search sections, passages, or IDs"
              aria-label="Search document hierarchy"
              className="h-8 w-full rounded-lg border border-[var(--gd-border)] bg-[var(--gd-ground)] pr-3 pl-8 text-[13px] text-[var(--gd-text)] outline-none placeholder:text-[var(--gd-faint)] focus-visible:ring-2 focus-visible:ring-[color-mix(in_oklab,var(--gd-accent)_30%,transparent)]"
            />
          </div>
          <div className="inline-flex rounded-lg border border-[var(--gd-border)] bg-[var(--gd-ground)] p-0.5">
            {KIND_FILTERS.map((entry) => (
              <button
                key={entry.id}
                type="button"
                onClick={() => setKindFilter(entry.id)}
                className={cn(
                  "h-7 rounded-md px-2 text-[11px]",
                  kindFilter === entry.id
                    ? "bg-[var(--gd-surface)] font-medium text-[var(--gd-text)]"
                    : "text-[var(--gd-muted)] hover:text-[var(--gd-text)]",
                )}
              >
                {entry.label}
              </button>
            ))}
          </div>
          <button
            type="button"
            aria-pressed={allExpanded}
            onClick={allExpanded ? onCollapseAll : onExpandAll}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--gd-border)] px-2.5 text-[12px] text-[var(--gd-text)] hover:bg-[var(--gd-raised)]"
          >
            {allExpanded ? (
              <FoldVertical className="h-3.5 w-3.5" />
            ) : (
              <UnfoldVertical className="h-3.5 w-3.5" />
            )}
            {allExpanded ? "Collapse all" : "Expand all"}
          </button>
        </div>
        <p className="mt-2 text-[12px] text-[var(--gd-muted)]">
          {fileTypeLabel(documentName)}
          {" · "}
          {partCount} section{partCount === 1 ? "" : "s"}
          {" · "}
          {chunkCount} passage{chunkCount === 1 ? "" : "s"}
          {pageCount != null ? ` · ${pageCount} pages` : ""}
          {query.trim() ? ` · ${matchCount} match${matchCount === 1 ? "" : "es"}` : ""}
          {loadingContent ? " · Loading passages" : ""}
        </p>
      </div>

      <div
        ref={scrollerRef}
        role="tree"
        aria-label={`${documentName} hierarchy`}
        className="min-h-0 flex-1 overflow-auto"
        onScroll={(event) => setScrollTop(event.currentTarget.scrollTop)}
      >
        {rows.length <= 1 && sections.length === 0 ? (
          <p className="px-4 py-10 text-center text-sm text-[var(--gd-muted)]">
            No sections indexed for this document.
          </p>
        ) : searchActive && !hasVisibleMatches && !loadingContent ? (
          <p className="px-4 py-10 text-center text-sm text-[var(--gd-muted)]">
            No sections or passages match this search.
          </p>
        ) : (
          <div
            style={
              virtualize
                ? { height: rows.length * ROW_HEIGHT, position: "relative" }
                : undefined
            }
          >
            <div
              style={
                virtualize
                  ? {
                      position: "absolute",
                      top: start * ROW_HEIGHT,
                      right: 0,
                      left: 0,
                    }
                  : undefined
              }
            >
              {visibleRows.map((row) => {
                const selected = row.node.id === selectedNodeId;
                const parentSelected = Boolean(
                  selectedRow && row.node.id === selectedRow.parentId,
                );
                const siblingOfSelected = Boolean(
                  selectedRow &&
                    row.parentId &&
                    row.parentId === selectedRow.parentId &&
                    row.node.id !== selectedRow.node.id,
                );
                return (
                  <HierarchyRowView
                    key={row.node.id}
                    row={row}
                    expanded={
                      row.node.kind === "section" &&
                      Boolean(row.node.sectionId) &&
                      expandedIds.has(row.node.sectionId!)
                    }
                    selected={selected || (!selectedNodeId && row.node.kind === "document")}
                    parentSelected={parentSelected}
                    siblingOfSelected={siblingOfSelected}
                    matched={Boolean(
                      query.trim() && nodeMatchesQuery(row.node, query),
                    )}
                    onToggle={() => {
                      if (row.node.sectionId) onToggleExpand(row.node.sectionId);
                    }}
                    onSelect={() => selectRow(row.node)}
                  />
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
