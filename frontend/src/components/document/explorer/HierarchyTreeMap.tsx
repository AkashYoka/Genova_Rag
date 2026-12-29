"use client";

import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type MouseEvent as ReactMouseEvent,
} from "react";
import {
  Background,
  Handle,
  MarkerType,
  MiniMap,
  Panel,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { Maximize2, Minus, Plus } from "lucide-react";
import { useTheme } from "next-themes";
import { cn } from "@/lib/utils";
import {
  buildEnrichedTree,
  countVisibleNodes,
  type EnrichedTreeNode,
  type SectionChunksLoading,
  type SectionChunksMap,
  type TreeNodeKind,
} from "@/lib/hierarchy-tree-model";
import type { SectionTreeNode } from "@/types/document-hierarchy";

const FLOW_THEME_VARS = {
  "--xy-background-color": "var(--gd-ground)",
  "--xy-edge-stroke-default": "var(--gd-border)",
  "--xy-edge-stroke-selected-default": "var(--gd-accent)",
  "--xy-minimap-background-color-default": "var(--gd-surface)",
  "--xy-minimap-mask-background-color-default":
    "color-mix(in oklab, var(--gd-ground) 72%, transparent)",
  "--xy-minimap-node-background-color-default": "var(--gd-raised)",
  "--xy-controls-button-background-color-default": "var(--gd-surface)",
  "--xy-controls-button-background-color-hover-default": "var(--gd-raised)",
  "--xy-controls-button-color-default": "var(--gd-text)",
  "--xy-controls-button-color-hover-default": "var(--gd-text)",
  "--xy-controls-button-border-color-default": "var(--gd-border)",
  "--xy-controls-box-shadow-default": "var(--gd-shadow)",
  "--xy-attribution-background-color-default":
    "color-mix(in oklab, var(--gd-surface) 80%, transparent)",
} as CSSProperties;

const ROOT_ID = "__doc_root__";
const NODE_W = 280;
const GAP_X = 28;
const GAP_Y = 44;
const PAD = 56;

function wrappedLines(text: string, charsPerLine: number, maxLines: number): number {
  const words = text.trim().split(/\s+/).filter(Boolean);
  if (!words.length) return 1;
  let lines = 1;
  let used = 0;
  for (const word of words) {
    const next = used === 0 ? word.length : used + 1 + word.length;
    if (next > charsPerLine) {
      lines += 1;
      used = Math.min(word.length, charsPerLine);
    } else {
      used = next;
    }
  }
  return Math.min(maxLines, Math.max(1, lines));
}

function nodeHeight(node: EnrichedTreeNode, expanded: boolean): number {
  const titleLines = wrappedLines(node.title || "", 32, 8);
  let height = 36 + titleLines * 20 + 16;
  if (node.subtitle) {
    height += 8 + wrappedLines(node.subtitle, 36, 3) * 16;
  }
  if (node.kind === "paragraph" && node.preview) {
    height += 8 + wrappedLines(node.preview, 36, 3) * 16;
  }
  if (node.kind === "table") {
    if (node.tableHeaders?.length) {
      const headerText = node.tableHeaders.join(" ");
      height += 10 + wrappedLines(headerText, 28, 6) * 22;
    } else if (node.preview) {
      height += 8 + wrappedLines(node.preview, 34, 3) * 16;
    }
  }
  if (node.kind === "section" && node.preview && !node.subtitle) {
    height += 8 + wrappedLines(node.preview, 36, 3) * 16;
  }
  if (
    node.kind === "section" &&
    (node.childCount > 0 || node.children.length > 0)
  ) {
    height += 32;
  }
  if (node.kind === "loading") return 88;
  if (node.kind === "document") return Math.max(104, height);
  void expanded;
  return Math.max(120, height);
}

type MapNodeData = {
  kind: TreeNodeKind;
  title: string;
  subtitle?: string;
  pageLabel?: string | null;
  preview?: string;
  tableHeaders?: string[];
  tableShape?: string;
  childCount?: number;
  sectionId?: string;
  chunkId?: string;
  selected?: boolean;
  hasChildren?: boolean;
  expanded?: boolean;
  onSelect?: () => void;
  onToggleExpand?: () => void;
};

type MapNode = Node<MapNodeData, "docPart">;

type TreeSelection =
  | { kind: "section"; sectionId: string }
  | { kind: "chunk"; sectionId: string; chunkId: string };

function layoutTree(
  root: EnrichedTreeNode,
  opts: {
    expandedIds: Set<string>;
    selected: TreeSelection | null;
    onSelect: (selection: TreeSelection) => void;
    onToggleExpand: (sectionId: string) => void;
    measuredHeights?: Record<string, number>;
  },
): { nodes: MapNode[]; edges: Edge[] } {
  const nodes: MapNode[] = [];
  const edges: Edge[] = [];

  const selectedId =
    opts.selected?.kind === "chunk"
      ? `chunk:${opts.selected.chunkId}`
      : opts.selected?.kind === "section"
        ? opts.selected.sectionId
        : null;

  const heightFor = (node: EnrichedTreeNode) =>
    Math.max(
      nodeHeight(node, opts.expandedIds.has(node.id)),
      opts.measuredHeights?.[node.id] ?? 0,
    );

  const wrapColumns = (_node: EnrichedTreeNode) => 0;

  const subtreeSize = (
    node: EnrichedTreeNode,
  ): { width: number; height: number } => {
    const ownHeight = heightFor(node);
    if (!node.children.length) return { width: NODE_W, height: ownHeight };
    const kids = node.children.map(subtreeSize);
    const cols = wrapColumns(node);
    if (cols > 0) {
      let width = NODE_W;
      let height = ownHeight + GAP_Y;
      for (let i = 0; i < kids.length; i += cols) {
        const row = kids.slice(i, i + cols);
        const rowWidth =
          row.reduce((sum, kid) => sum + kid.width, 0) +
          GAP_X * (row.length - 1);
        const rowHeight = Math.max(...row.map((kid) => kid.height));
        width = Math.max(width, rowWidth);
        height += rowHeight + GAP_Y;
      }
      return { width, height };
    }
    const width = Math.max(
      NODE_W,
      kids.reduce((sum, kid) => sum + kid.width, 0) +
        GAP_X * (kids.length - 1),
    );
    const height =
      ownHeight + GAP_Y + Math.max(...kids.map((kid) => kid.height));
    return { width, height };
  };

  const place = (
    node: EnrichedTreeNode,
    left: number,
    top: number,
    parentId: string | null,
  ) => {
    const height = heightFor(node);
    const size = subtreeSize(node);
    const x = left + (size.width - NODE_W) / 2;
    const visibleChildren = node.children;

    const isSection = node.kind === "section";
    const expanded = isSection && opts.expandedIds.has(node.id);
    const canExpand =
      isSection &&
      (node.childCount > 0 || (node.children?.length ?? 0) > 0);

    nodes.push({
      id: node.id,
      type: "docPart",
      position: {
        x,
        y: top,
      },
      style: { width: NODE_W, height },
      data: {
        kind: node.kind,
        title: node.title,
        subtitle: node.subtitle,
        pageLabel: node.pageLabel,
        preview: node.preview,
        tableHeaders: node.tableHeaders,
        tableShape: node.tableShape,
        childCount: node.childCount,
        sectionId: node.sectionId,
        chunkId: node.chunkId,
        selected:
          selectedId === node.id ||
          (node.kind === "document" && !selectedId),
        hasChildren: canExpand || visibleChildren.length > 0,
        expanded: node.kind === "document" ? true : expanded,
        onSelect: () => {
          if (node.kind === "document") return;
          if (node.kind === "loading") return;
          if (node.chunkId && node.sectionId) {
            opts.onSelect({
              kind: "chunk",
              sectionId: node.sectionId,
              chunkId: node.chunkId,
            });
            return;
          }
          if (node.sectionId) {
            opts.onSelect({ kind: "section", sectionId: node.sectionId });
          }
        },
        onToggleExpand:
          canExpand && node.sectionId
            ? () => opts.onToggleExpand(node.sectionId!)
            : undefined,
      },
      draggable: false,
      selectable: node.kind !== "document" && node.kind !== "loading",
    });

    if (parentId) {
      edges.push({
        id: `${parentId}->${node.id}`,
        source: parentId,
        target: node.id,
        type: "smoothstep",
        markerEnd: {
          type: MarkerType.ArrowClosed,
          width: 12,
          height: 12,
          color: "var(--gd-border)",
        },
        style: {
          stroke: "var(--gd-border)",
          strokeWidth: 1.4,
        },
      });
    }

    const cols = wrapColumns(node);
    if (cols > 0) {
      let y = top + height + GAP_Y;
      for (let i = 0; i < visibleChildren.length; i += cols) {
        const row = visibleChildren.slice(i, i + cols);
        const sizes = row.map(subtreeSize);
        const rowWidth =
          sizes.reduce((sum, kid) => sum + kid.width, 0) +
          GAP_X * (sizes.length - 1);
        let cursor = left + (size.width - rowWidth) / 2;
        let rowHeight = 0;
        row.forEach((child, index) => {
          place(child, cursor, y, node.id);
          cursor += sizes[index].width + GAP_X;
          rowHeight = Math.max(rowHeight, sizes[index].height);
        });
        y += rowHeight + GAP_Y;
      }
      return;
    }

    const childSizes = visibleChildren.map(subtreeSize);
    const childrenWidth =
      childSizes.reduce((sum, kid) => sum + kid.width, 0) +
      GAP_X * Math.max(0, childSizes.length - 1);
    let cursor = left + (size.width - childrenWidth) / 2;
    const childTop = top + height + GAP_Y;
    visibleChildren.forEach((child, index) => {
      place(child, cursor, childTop, node.id);
      cursor += childSizes[index].width + GAP_X;
    });
  };

  place(root, PAD, PAD + 52, null);
  return { nodes, edges };
}

function KindBadge({ kind }: { kind: TreeNodeKind }) {
  const label =
    kind === "document"
      ? "Document"
      : kind === "section"
        ? "Section"
        : kind === "paragraph"
          ? "Paragraph"
          : kind === "table"
            ? "Table"
            : "…";
  const tone =
    kind === "table"
      ? "border-[color-mix(in_oklab,var(--gd-accent)_35%,var(--gd-border))] text-[var(--gd-accent)]"
      : kind === "paragraph"
        ? "border-[var(--gd-border)] text-[var(--gd-muted)]"
        : kind === "document"
          ? "border-[var(--gd-accent)] text-[var(--gd-accent)]"
          : "border-[var(--gd-border)] text-[var(--gd-muted)]";
  return (
    <span
      className={cn(
        "rounded-md border px-1.5 py-0.5 text-[9px] font-medium uppercase tracking-[0.06em]",
        tone,
      )}
    >
      {label}
    </span>
  );
}

function DocPartNodeView({ data }: NodeProps<MapNode>) {
  const isRoot = data.kind === "document";

  return (
    <div
      data-tree-card=""
      className={cn(
        "flex h-full w-[280px] flex-col rounded-2xl border bg-[var(--gd-surface)] px-3.5 py-3 shadow-[0_8px_24px_rgba(15,23,42,0.06)] transition-colors",
        data.selected
          ? "border-[var(--gd-accent)] ring-2 ring-[var(--gd-accent-soft)]"
          : "border-[var(--gd-border)] hover:border-[var(--gd-muted)]",
        data.kind === "table" &&
          "bg-[color-mix(in_oklab,var(--gd-surface)_92%,var(--gd-accent)_8%)]",
        data.kind === "document" &&
          "bg-[color-mix(in_oklab,var(--gd-surface)_88%,var(--gd-accent)_12%)]",
        data.kind === "loading" && "opacity-80",
      )}
    >
      <Handle
        type="target"
        position={Position.Top}
        className="!h-2.5 !w-2.5 !border-0 !bg-[var(--gd-accent)]"
      />
      <button
        type="button"
        className="flex min-h-0 w-full flex-1 cursor-pointer flex-col text-left"
        onClick={() => data.onSelect?.()}
        disabled={isRoot || data.kind === "loading"}
      >
        <div className="flex items-start justify-between gap-2">
          <KindBadge kind={data.kind} />
          {data.pageLabel ? (
            <span className="shrink-0 rounded-md bg-[var(--gd-raised)] px-1.5 py-0.5 text-[10px] tabular-nums text-[var(--gd-muted)]">
              {data.pageLabel}
            </span>
          ) : null}
        </div>
        <p
          className={cn(
            "mt-2 whitespace-normal break-words text-[13px] leading-5 text-[var(--gd-text)]",
            data.selected || isRoot ? "font-semibold" : "font-medium",
          )}
          title={data.title}
        >
          {data.title}
        </p>
        {data.subtitle ? (
          <p className="mt-1 whitespace-normal break-words text-[11px] leading-4 text-[var(--gd-muted)]">
            {data.subtitle}
          </p>
        ) : null}
        {data.kind === "paragraph" && data.preview ? (
          <p className="mt-1.5 line-clamp-3 whitespace-normal break-words text-[11px] leading-4 text-[var(--gd-muted)]">
            {data.preview}
          </p>
        ) : null}
        {data.kind === "table" ? (
          <div className="mt-1.5 space-y-1">
            {data.tableHeaders && data.tableHeaders.length > 0 ? (
              <div className="flex flex-wrap gap-1">
                {data.tableHeaders.map((header, headerIdx) => (
                  <span
                    key={`${headerIdx}:${header}`}
                    className="max-w-full whitespace-normal break-words rounded border border-[var(--gd-border)] px-1.5 py-0.5 text-[10px] text-[var(--gd-muted)]"
                    title={header}
                  >
                    {header}
                  </span>
                ))}
              </div>
            ) : data.preview ? (
              <pre className="line-clamp-3 overflow-hidden whitespace-pre-wrap break-words font-[family-name:var(--font-geist-mono),ui-monospace,monospace] text-[10px] leading-snug text-[var(--gd-muted)]">
                {data.preview}
              </pre>
            ) : null}
          </div>
        ) : null}
        {data.kind === "section" && data.preview && !data.subtitle ? (
          <p className="mt-1.5 line-clamp-3 whitespace-normal break-words text-[11px] leading-4 text-[var(--gd-muted)]">
            {data.preview}
          </p>
        ) : null}
      </button>
      {data.hasChildren && data.onToggleExpand ? (
        <button
          type="button"
          className="mt-2 inline-flex h-6 w-fit cursor-pointer items-center rounded-md bg-[var(--gd-accent-soft)] px-2 text-[11px] font-medium text-[var(--gd-accent)] hover:underline"
          onClick={(e) => {
            e.stopPropagation();
            data.onToggleExpand?.();
          }}
        >
          {data.expanded
            ? "Collapse"
            : `Expand${data.childCount ? ` (${data.childCount})` : ""}`}
        </button>
      ) : null}
      <Handle
        type="source"
        position={Position.Bottom}
        className="!h-2.5 !w-2.5 !border-0 !bg-[var(--gd-accent)]"
      />
    </div>
  );
}

function TreeMapControls({
  onFit,
  onExpandAll,
  onCollapseAll,
  onFocusBranch,
}: {
  onFit: () => void;
  onExpandAll?: () => void;
  onCollapseAll?: () => void;
  onFocusBranch?: () => void;
}) {
  const { zoomIn, zoomOut } = useReactFlow();
  const actionClass =
    "inline-flex h-8 w-full items-center justify-center rounded-lg px-2.5 text-[12px] font-medium text-[var(--gd-text)] hover:bg-[var(--gd-raised)]";
  return (
    <Panel position="top-right" className="!m-3">
      <div
        className="flex w-[118px] flex-col gap-1 rounded-xl border border-[var(--gd-border)] bg-[var(--gd-surface)] p-1.5 shadow-[0_10px_30px_rgba(15,23,42,0.12)]"
        role="toolbar"
        aria-label="Tree map controls"
      >
        {onExpandAll ? (
          <button type="button" className={actionClass} onClick={onExpandAll}>
            Expand all
          </button>
        ) : null}
        {onCollapseAll ? (
          <button type="button" className={actionClass} onClick={onCollapseAll}>
            Collapse all
          </button>
        ) : null}
        {onFocusBranch ? (
          <button type="button" className={actionClass} onClick={onFocusBranch}>
            Focus branch
          </button>
        ) : null}
        <div className="my-0.5 h-px bg-[var(--gd-border)]" />
        <div className="flex items-center justify-center gap-1">
          <button
            type="button"
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--gd-text)] hover:bg-[var(--gd-raised)]"
            onClick={() => zoomOut({ duration: 160 })}
            aria-label="Zoom Out"
            title="Zoom Out"
          >
            <Minus className="h-4 w-4" />
          </button>
          <button
            type="button"
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-[var(--gd-text)] hover:bg-[var(--gd-raised)]"
            onClick={() => zoomIn({ duration: 160 })}
            aria-label="Zoom In"
            title="Zoom In"
          >
            <Plus className="h-4 w-4" />
          </button>
        </div>
        <button
          type="button"
          className="inline-flex h-8 w-full items-center justify-center gap-1.5 rounded-lg bg-[var(--gd-accent)] px-2.5 text-[12px] font-medium text-white hover:opacity-90"
          onClick={onFit}
          aria-label="Fit View"
          title="Fit View"
        >
          <Maximize2 className="h-3.5 w-3.5" />
          Fit view
        </button>
      </div>
    </Panel>
  );
}

const nodeTypes = { docPart: memo(DocPartNodeView) };

function HierarchyTreeMapCanvas({
  documentName,
  pageCount,
  partCount,
  sections,
  expandedIds,
  selectedSectionId,
  selectedChunkId,
  chunksBySection,
  loadingBySection,
  onSelectSection,
  onSelectChunk,
  onToggleExpand,
  onExpandAll,
  onCollapseAll,
}: {
  documentName: string;
  pageCount?: number | null;
  partCount: number;
  sections: SectionTreeNode[];
  expandedIds: Set<string>;
  selectedSectionId: string | null;
  selectedChunkId?: string | null;
  chunksBySection: SectionChunksMap;
  loadingBySection: SectionChunksLoading;
  onSelectSection: (sectionId: string) => void;
  onSelectChunk: (sectionId: string, chunkId: string) => void;
  onToggleExpand: (sectionId: string) => void;
  onExpandAll?: () => void;
  onCollapseAll?: () => void;
}) {
  const { fitView, getNodes, setViewport } = useReactFlow();
  const { resolvedTheme } = useTheme();
  const colorMode = resolvedTheme === "dark" ? "dark" : "light";

  const selection = useMemo<TreeSelection | null>(() => {
    if (!selectedSectionId) return null;
    if (selectedChunkId) {
      return {
        kind: "chunk",
        sectionId: selectedSectionId,
        chunkId: selectedChunkId,
      };
    }
    return { kind: "section", sectionId: selectedSectionId };
  }, [selectedSectionId, selectedChunkId]);

  const enrichedRoot = useMemo(
    () =>
      buildEnrichedTree({
        documentName,
        pageCount,
        sectionCount: partCount,
        sections,
        expandedIds,
        chunksBySection,
        loadingBySection,
      }),
    [
      documentName,
      pageCount,
      partCount,
      sections,
      expandedIds,
      chunksBySection,
      loadingBySection,
    ],
  );

  const visibleCount = useMemo(
    () => countVisibleNodes(enrichedRoot),
    [enrichedRoot],
  );

  const onSelect = useCallback(
    (next: TreeSelection) => {
      if (next.kind === "chunk") {
        onSelectChunk(next.sectionId, next.chunkId);
        return;
      }
      onSelectSection(next.sectionId);
    },
    [onSelectChunk, onSelectSection],
  );

  const [measuredHeights, setMeasuredHeights] = useState<
    Record<string, number>
  >({});

  const graph = useMemo(
    () =>
      layoutTree(enrichedRoot, {
        expandedIds,
        selected: selection,
        onSelect,
        onToggleExpand,
        measuredHeights,
      }),
    [
      enrichedRoot,
      expandedIds,
      selection,
      onSelect,
      onToggleExpand,
      measuredHeights,
    ],
  );

  const [nodes, setNodes, onNodesChange] = useNodesState(graph.nodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState(graph.edges);
  const initialFitDoneRef = useRef(false);

  /** Readable opening zoom so section titles stay legible. */
  const INITIAL_ZOOM = 0.9;

  const centerTree = useCallback(
    (mode: "readable" | "overview", duration = 220) => {
      const visible = typeof getNodes === "function" ? getNodes() : [];
      const flow = document
        .querySelector(".hierarchy-tree-map")
        ?.getBoundingClientRect();
      if (!visible.length || !flow) return;

      const minX = Math.min(...visible.map((node) => node.position.x));
      const maxX = Math.max(
        ...visible.map((node) => node.position.x + NODE_W),
      );
      const minY = Math.min(...visible.map((node) => node.position.y));
      const maxY = Math.max(
        ...visible.map(
          (node) => node.position.y + Number(node.style?.height ?? 120),
        ),
      );
      const width = Math.max(1, maxX - minX);
      const height = Math.max(1, maxY - minY);
      const root = visible.find((node) => node.id === ROOT_ID) ?? visible[0];
      const usableWidth = Math.max(240, flow.width - 32);
      const usableHeight = Math.max(180, flow.height - 32);
      const fitZoom = Math.min(usableWidth / width, usableHeight / height);

      let zoom: number;
      if (mode === "overview") {
        zoom = Math.min(1.05, Math.max(0.08, fitZoom * 0.92));
      } else if (fitZoom >= 0.82) {
        zoom = Math.min(1.05, Math.max(0.86, fitZoom * 0.94));
      } else {
        zoom = 0.92;
      }

      const graphFitsWidth = width * zoom <= usableWidth;
      const graphFitsHeight = height * zoom <= usableHeight;
      const x = graphFitsWidth
        ? (flow.width - width * zoom) / 2 - minX * zoom
        : flow.width / 2 - (root.position.x + NODE_W / 2) * zoom;
      const y = graphFitsHeight
        ? (flow.height - height * zoom) / 2 - minY * zoom
        : Math.max(36, (flow.height - height * zoom) / 2) - minY * zoom;

      void setViewport({ x, y, zoom }, { duration });
    },
    [getNodes, setViewport],
  );

  const fitReadable = useCallback(
    (mode: "overview" | "branch" | "initial" = "overview") => {
      const visible = typeof getNodes === "function" ? getNodes() : [];
      if (!visible.length) {
        void fitView({
          padding: 0.2,
          duration: 280,
          minZoom: INITIAL_ZOOM,
          maxZoom: INITIAL_ZOOM,
        });
        return;
      }

      if (mode === "initial") {
        centerTree("readable", 0);
        return;
      }

      if (mode === "branch" && selectedSectionId) {
        const focusNodes = visible.filter((node) => {
          if (node.id === ROOT_ID || node.id === selectedSectionId) return true;
          const data = node.data as MapNodeData;
          return data.sectionId === selectedSectionId;
        });
        void fitView({
          nodes: focusNodes.length ? focusNodes : visible,
          padding: 0.28,
          duration: 280,
          minZoom: 0.45,
          maxZoom: 1.25,
        });
        return;
      }

      centerTree("overview", 280);
    },
    [centerTree, fitView, getNodes, selectedSectionId, visibleCount],
  );

  useEffect(() => {
    setNodes(graph.nodes);
    setEdges(graph.edges);
  }, [graph.nodes, graph.edges, setNodes, setEdges]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      const root = document.querySelector(".hierarchy-tree-map");
      if (!root) return;
      const next: Record<string, number> = {};
      let changed = false;
      root.querySelectorAll<HTMLElement>(".react-flow__node").forEach((nodeEl) => {
        const id = nodeEl.getAttribute("data-id");
        const card = nodeEl.querySelector<HTMLElement>("[data-tree-card]");
        if (!id || !card) return;
        const contentHeight = Math.ceil(card.scrollHeight) + 2;
        next[id] = Math.max(contentHeight, measuredHeights[id] ?? 0);
        const assigned = card.clientHeight;
        if (card.scrollHeight > assigned + 1) changed = true;
        if (
          measuredHeights[id] != null &&
          Math.abs(measuredHeights[id] - next[id]) > 2 &&
          card.scrollHeight > assigned + 1
        ) {
          changed = true;
        }
        if (measuredHeights[id] == null && card.scrollHeight > assigned + 1) {
          changed = true;
        }
      });
      if (changed) {
        setMeasuredHeights((prev) => ({ ...prev, ...next }));
      }
    }, 40);
    return () => window.clearTimeout(timer);
  }, [graph.nodes, measuredHeights]);

  const layoutSignature = graph.nodes
    .map(
      (node) =>
        `${node.id}:${Math.round(node.position.x)}:${Math.round(node.position.y)}`,
    )
    .join("|");

  const centerExpandedSection = useCallback(() => {
    if (expandedIds.size !== 1) {
      centerTree("readable", 180);
      return;
    }
    const sectionId = [...expandedIds][0];
    const visible = typeof getNodes === "function" ? getNodes() : [];
    const flow = document
      .querySelector(".hierarchy-tree-map")
      ?.getBoundingClientRect();
    const section = visible.find((node) => node.id === sectionId);
    if (!section || !flow) {
      centerTree("readable", 180);
      return;
    }
    const group = visible.filter((node) => {
      if (node.id === sectionId) return true;
      const data = node.data as MapNodeData;
      return data.sectionId === sectionId;
    });
    const minX = Math.min(...group.map((node) => node.position.x));
    const maxX = Math.max(...group.map((node) => node.position.x + NODE_W));
    const minY = Math.min(...group.map((node) => node.position.y));
    const maxY = Math.max(
      ...group.map(
        (node) => node.position.y + Number(node.style?.height ?? 120),
      ),
    );
    const width = Math.max(1, maxX - minX);
    const height = Math.max(1, maxY - minY);
    const zoom = 0.9;
    const fitsWidth = width * zoom <= flow.width - 48;
    const fitsHeight = height * zoom <= flow.height - 48;
    const x = fitsWidth
      ? (flow.width - width * zoom) / 2 - minX * zoom
      : flow.width / 2 - (section.position.x + NODE_W / 2) * zoom;
    const y = fitsHeight
      ? (flow.height - height * zoom) / 2 - minY * zoom
      : 48 - section.position.y * zoom;
    void setViewport({ x, y, zoom }, { duration: 180 });
  }, [centerTree, expandedIds, getNodes, setViewport]);

  useEffect(() => {
    if (!initialFitDoneRef.current) return;
    const timer = window.setTimeout(() => {
      centerExpandedSection();
    }, 220);
    return () => window.clearTimeout(timer);
  }, [layoutSignature, centerExpandedSection]);

  // One-shot readable initial viewport for the collapsed tree.
  useEffect(() => {
    if (initialFitDoneRef.current) return;
    if (!graph.nodes.length) return;
    const timer = window.setTimeout(() => {
      fitReadable("initial");
      initialFitDoneRef.current = true;
    }, 50);
    return () => window.clearTimeout(timer);
  }, [graph.nodes.length, fitReadable]);

  useEffect(() => {
    const onResize = () => {
      if (!initialFitDoneRef.current) return;
      window.setTimeout(() => fitReadable("initial"), 120);
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [fitReadable]);

  const onNodeClick = useCallback(
    (_: ReactMouseEvent, node: Node) => {
      if (node.id === ROOT_ID) return;
      const data = node.data as MapNodeData;
      data.onSelect?.();
    },
    [],
  );

  if (!sections.length) {
    return (
      <p className="px-4 py-10 text-center text-sm text-[var(--gd-muted)]">
        No sections indexed for this document.
      </p>
    );
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="min-h-0 flex-1 overflow-hidden bg-[var(--gd-ground)] text-[var(--gd-text)]">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onNodeClick={onNodeClick}
          nodeTypes={nodeTypes}
          colorMode={colorMode}
          className="hierarchy-tree-map"
          style={FLOW_THEME_VARS}
          minZoom={0.05}
          maxZoom={1.9}
          defaultViewport={{ x: 0, y: 0, zoom: 0.9 }}
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable
          panOnDrag
          panOnScroll
          zoomOnScroll
          zoomOnPinch
          preventScrolling={false}
          proOptions={{ hideAttribution: true }}
          defaultEdgeOptions={{
            type: "smoothstep",
          }}
          onlyRenderVisibleElements={visibleCount > 120}
        >
          <Background
            gap={22}
            size={1}
            bgColor="var(--gd-ground)"
            color="color-mix(in oklab, var(--gd-border) 55%, transparent)"
          />
          <TreeMapControls
            onFit={() => fitReadable("overview")}
            onExpandAll={onExpandAll}
            onCollapseAll={
              onCollapseAll
                ? () => {
                    onCollapseAll();
                    window.setTimeout(() => fitReadable("initial"), 80);
                  }
                : undefined
            }
            onFocusBranch={
              selectedSectionId ? () => fitReadable("branch") : undefined
            }
          />
          <MiniMap
            pannable
            zoomable
            position="bottom-left"
            className="!mb-3 !mr-3 !hidden !overflow-hidden !rounded-lg !border !border-[var(--gd-border)] !bg-[var(--gd-surface)] md:!block"
            style={{ width: 132, height: 88 }}
            bgColor="var(--gd-surface)"
            maskColor="color-mix(in oklab, var(--gd-ground) 70%, transparent)"
            nodeColor={(node) => {
              const kind = (node.data as MapNodeData | undefined)?.kind;
              if (node.id === selectedSectionId || node.id === ROOT_ID) {
                return "var(--gd-accent)";
              }
              if (kind === "table") return "color-mix(in oklab, var(--gd-accent) 55%, var(--gd-raised))";
              if (kind === "paragraph") return "var(--gd-muted)";
              return "var(--gd-raised)";
            }}
            nodeStrokeColor="var(--gd-border)"
          />
        </ReactFlow>
      </div>
    </div>
  );
}

/** Visual document hierarchy map — recursive sections + content leaves. */
export function HierarchyTreeMap(props: {
  documentName: string;
  pageCount?: number | null;
  partCount: number;
  sections: SectionTreeNode[];
  expandedIds: Set<string>;
  selectedSectionId: string | null;
  selectedChunkId?: string | null;
  chunksBySection: SectionChunksMap;
  loadingBySection: SectionChunksLoading;
  onSelectSection: (sectionId: string) => void;
  onSelectChunk: (sectionId: string, chunkId: string) => void;
  onToggleExpand: (sectionId: string) => void;
  onExpandAll?: () => void;
  onCollapseAll?: () => void;
}) {
  return (
    <ReactFlowProvider>
      <HierarchyTreeMapCanvas {...props} />
    </ReactFlowProvider>
  );
}
