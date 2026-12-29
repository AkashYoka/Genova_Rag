"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import dynamic from "next/dynamic";
import {
  ArrowDownUp,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Download,
  Eye,
  FileText,
  Folder,
  Loader2,
  Search,
} from "lucide-react";
import { toast } from "sonner";

import { api, type CloudBrowseItem } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { SettingsEmpty, settingsInputClass } from "@/components/settings/settings-ui";

import { ImportProgress, type ImportRow } from "./ImportProgress";
import { errorText, formatBytes, formatDate, plural, type ImportMethod, type ProviderId } from "./providers";

const CloudPdfPreview = dynamic(
  () => import("@/components/settings/CloudPdfPreview").then((mod) => mod.CloudPdfPreview),
  { ssr: false },
);

type Crumb = { id: string; name: string };

const FILE_TYPES = [
  { value: "all", label: "All items" },
  { value: "pdf", label: "PDFs only" },
  { value: "folders", label: "Folders only" },
];

const SORTS = [
  { value: "name", label: "Name (A–Z)" },
  { value: "name_desc", label: "Name (Z–A)" },
  { value: "modified", label: "Last modified" },
  { value: "size_desc", label: "Largest first" },
];

const toolbarButtonClass =
  "inline-flex h-9 items-center gap-1.5 rounded-lg border border-[var(--gd-border)] bg-[var(--gd-surface)] px-3 text-[13px] text-[var(--gd-text)] outline-none transition-colors hover:bg-[var(--gd-raised)] focus-visible:ring-2 focus-visible:ring-[color-mix(in_oklab,var(--gd-accent)_30%,transparent)]";

export function FolderBrowser({
  provider,
  accessMode,
  rootId,
  rootName,
  publicUrl,
  sourceName,
  onImported,
}: {
  provider: ProviderId;
  accessMode: ImportMethod;
  rootId: string;
  rootName: string;
  publicUrl?: string;
  sourceName?: string;
  onImported: () => void;
}) {
  const [crumbs, setCrumbs] = useState<Crumb[]>([{ id: rootId, name: rootName }]);
  const [items, setItems] = useState<CloudBrowseItem[]>([]);
  const [folderName, setFolderName] = useState("");
  const [browsing, setBrowsing] = useState(true);
  const [browseError, setBrowseError] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const [hasMore, setHasMore] = useState(false);
  const [total, setTotal] = useState(0);
  const [search, setSearch] = useState("");
  const [sort, setSort] = useState("name");
  const [fileType, setFileType] = useState("all");
  const [selected, setSelected] = useState<Record<string, CloudBrowseItem>>({});
  const [previewIndex, setPreviewIndex] = useState<number | null>(null);
  const [importing, setImporting] = useState(false);
  const [retrying, setRetrying] = useState(false);
  const [importRows, setImportRows] = useState<ImportRow[]>([]);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const folderId = crumbs[crumbs.length - 1]?.id ?? rootId;

  const loadFolder = useCallback(
    async (nextPage = 1) => {
      setBrowsing(true);
      setBrowseError(null);
      try {
        const data = await api.browseCloudSource({
          provider,
          folder_id: folderId,
          access_mode: accessMode,
          public_url: publicUrl,
          search,
          sort,
          file_type: fileType,
          page: nextPage,
          page_size: 40,
        });
        if (!mountedRef.current) return;
        setItems(data.items || []);
        setFolderName(data.folder_name || "");
        setPage(data.page);
        setHasMore(data.has_more);
        setTotal(data.total);
        setCrumbs((previous) => {
          const copy = [...previous];
          const last = copy[copy.length - 1];
          copy[copy.length - 1] = { ...last, name: data.folder_name || last.name };
          return copy;
        });
      } catch (err) {
        if (mountedRef.current) setBrowseError(errorText(err, "Could not open this folder"));
      } finally {
        if (mountedRef.current) setBrowsing(false);
      }
    },
    [provider, folderId, accessMode, publicUrl, search, sort, fileType],
  );

  useEffect(() => {
    const timer = window.setTimeout(() => void loadFolder(1), 180);
    return () => window.clearTimeout(timer);
  }, [loadFolder]);

  const pdfs = useMemo(() => items.filter((item) => item.is_pdf), [items]);
  const selectedList = Object.values(selected);
  const allVisibleSelected = pdfs.length > 0 && pdfs.every((item) => selected[item.file_id]);
  const importActive = importRows.some(
    (row) =>
      row.status !== "duplicate" &&
      row.status !== "failed" &&
      !["ready", "failed", "error"].includes(row.document_status || ""),
  );

  const openFolder = (item: CloudBrowseItem) => {
    setCrumbs((previous) => [
      ...previous,
      {
        id: provider === "dropbox" ? item.path || item.file_id : item.file_id,
        name: item.name,
      },
    ]);
  };

  const toggle = (item: CloudBrowseItem) => {
    setSelected((previous) => {
      const next = { ...previous };
      if (next[item.file_id]) delete next[item.file_id];
      else next[item.file_id] = item;
      return next;
    });
  };

  const toggleAll = () => {
    setSelected((previous) => {
      const next = { ...previous };
      if (allVisibleSelected) pdfs.forEach((item) => delete next[item.file_id]);
      else pdfs.forEach((item) => (next[item.file_id] = item));
      return next;
    });
  };

  const pollImports = async (rows: ImportRow[]) => {
    const ids = rows.map((row) => row.document_id).filter(Boolean) as string[];
    if (!ids.length) return;
    for (let attempt = 0; attempt < 40; attempt += 1) {
      if (!mountedRef.current) return;
      const status = await api.cloudImportStatus(ids);
      if (!mountedRef.current) return;
      setImportRows((previous) =>
        previous.map((row) => {
          const match = status.documents.find((doc) => doc.document_id === row.document_id);
          if (!match) return row;
          return {
            ...row,
            document_status: match.status,
            progress: match.processing_progress,
            stage: match.processing_stage,
            error: match.error_message || row.error,
            status:
              row.status === "duplicate"
                ? "duplicate"
                : match.status === "failed"
                  ? "failed"
                  : match.status,
          };
        }),
      );
      const pending = status.documents.some(
        (doc) => !["ready", "failed", "error"].includes(doc.status),
      );
      if (!pending) break;
      await new Promise((resolve) => window.setTimeout(resolve, 2000));
    }
    onImported();
  };

  const handleImport = async () => {
    if (!selectedList.length) return;
    setImporting(true);
    try {
      const result = await api.importCloudFiles({
        provider,
        access_mode: accessMode,
        folder_id: folderId,
        folder_name: sourceName?.trim() || folderName,
        public_url: publicUrl,
        files: selectedList.map((item) => ({
          file_id: item.file_id,
          name: item.name,
          path: item.path,
          modified_at: item.modified_at,
        })),
      });
      setImportRows(result.results);
      setSelected({});
      if (result.queued) {
        toast.success(`Importing ${plural(result.queued, "document")}`);
      }
      if (result.duplicates) toast.message(`${plural(result.duplicates, "document")} already in your library`);
      if (result.failed) toast.error(`${plural(result.failed, "document")} could not be imported`);
      setImporting(false);
      await pollImports(result.results);
    } catch (err) {
      toast.error(errorText(err, "Import failed. Check your connection and try again."));
    } finally {
      if (mountedRef.current) setImporting(false);
    }
  };

  const retryFailed = async () => {
    const ids = importRows
      .filter((row) => row.status === "failed" && row.document_id)
      .map((row) => row.document_id as string);
    if (!ids.length) return;
    setRetrying(true);
    try {
      await api.retryCloudImport(ids);
      setImportRows((previous) =>
        previous.map((row) =>
          ids.includes(row.document_id || "")
            ? { ...row, status: "queued", document_status: "queued", error: null }
            : row,
        ),
      );
      setRetrying(false);
      await pollImports(importRows);
    } catch (err) {
      toast.error(errorText(err, "Could not retry these imports"));
    } finally {
      if (mountedRef.current) setRetrying(false);
    }
  };

  const fileTypeLabel = FILE_TYPES.find((entry) => entry.value === fileType)?.label;

  return (
    <div className="overflow-hidden rounded-lg border border-[var(--gd-border)] bg-[var(--gd-ground)]">
      <div className="flex items-center gap-1 border-b border-[var(--gd-rule)] px-2 py-2">
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label="Back to parent folder"
          title="Back"
          disabled={crumbs.length <= 1 || browsing}
          onClick={() => setCrumbs((previous) => previous.slice(0, -1))}
        >
          <ChevronLeft className="h-4 w-4" />
        </Button>
        <nav aria-label="Folder path" className="min-w-0 flex-1 overflow-x-auto">
          <ol className="flex items-center gap-0.5 text-[13px] whitespace-nowrap">
            {crumbs.map((crumb, index) => {
              const last = index === crumbs.length - 1;
              return (
                <li key={`${crumb.id}-${index}`} className="flex items-center gap-0.5">
                  {index > 0 ? (
                    <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[var(--gd-faint)]" aria-hidden />
                  ) : null}
                  <button
                    type="button"
                    disabled={last}
                    aria-current={last ? "location" : undefined}
                    className={cn(
                      "max-w-[160px] truncate rounded px-1.5 py-0.5 outline-none focus-visible:ring-2 focus-visible:ring-[color-mix(in_oklab,var(--gd-accent)_30%,transparent)]",
                      last
                        ? "font-medium text-[var(--gd-text)]"
                        : "text-[var(--gd-muted)] hover:bg-[var(--gd-raised)] hover:text-[var(--gd-text)]",
                    )}
                    onClick={() => setCrumbs((previous) => previous.slice(0, index + 1))}
                  >
                    {crumb.name}
                  </button>
                </li>
              );
            })}
          </ol>
        </nav>
      </div>

      <div className="flex flex-wrap items-center gap-2 px-3 py-2.5">
        <div className="relative min-w-0 flex-1 basis-full sm:basis-[200px]">
          <Search
            className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-[var(--gd-faint)]"
            aria-hidden
          />
          <input
            type="search"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Search this folder"
            aria-label="Search this folder"
            className={`${settingsInputClass} h-9 pl-9`}
          />
        </div>
        <DropdownMenu>
          <DropdownMenuTrigger className={toolbarButtonClass} aria-label="Filter by type">
            {fileTypeLabel}
            <ChevronDown className="h-3.5 w-3.5 text-[var(--gd-muted)]" />
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            {FILE_TYPES.map((entry) => (
              <DropdownMenuItem key={entry.value} onClick={() => setFileType(entry.value)}>
                {entry.label}
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
        <DropdownMenu>
          <DropdownMenuTrigger className={toolbarButtonClass} aria-label="Sort items">
            <ArrowDownUp className="h-3.5 w-3.5 text-[var(--gd-muted)]" />
            <span className="hidden sm:inline">
              {SORTS.find((entry) => entry.value === sort)?.label}
            </span>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            {SORTS.map((entry) => (
              <DropdownMenuItem key={entry.value} onClick={() => setSort(entry.value)}>
                {entry.label}
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      </div>

      {pdfs.length && !browsing && !browseError ? (
        <label className="flex cursor-pointer items-center gap-3 border-y border-[var(--gd-rule)] bg-[var(--gd-ground)] px-4 py-2 text-[12px] text-[var(--gd-muted)]">
          <input
            type="checkbox"
            className="h-4 w-4 accent-[var(--gd-accent)]"
            checked={allVisibleSelected}
            onChange={toggleAll}
          />
          {allVisibleSelected ? "Deselect all PDFs" : `Select all ${plural(pdfs.length, "PDF")}`}
          {selectedList.length ? (
            <span className="ml-auto font-medium text-[var(--gd-accent)]">
              {selectedList.length} selected
            </span>
          ) : null}
        </label>
      ) : (
        <div className="border-t border-[var(--gd-rule)]" />
      )}

      <div className="min-h-[240px]">
        {browsing ? (
          <div className="space-y-1 p-3" role="status" aria-label="Loading folder">
            {[0, 1, 2, 3, 4].map((key) => (
              <div key={key} className="flex items-center gap-3 px-1 py-2">
                <div className="h-4 w-4 animate-pulse rounded bg-[var(--gd-raised)]" />
                <div className="h-4 flex-1 animate-pulse rounded bg-[var(--gd-raised)]" />
              </div>
            ))}
          </div>
        ) : browseError ? (
          <div className="p-4">
            <SettingsEmpty
              icon={<Folder className="h-4 w-4" />}
              title="Couldn't open this folder"
              description={browseError}
              action={
                <Button variant="outline" size="sm" onClick={() => void loadFolder(page)}>
                  Try again
                </Button>
              }
            />
          </div>
        ) : items.length === 0 ? (
          <div className="p-4">
            <SettingsEmpty
              icon={<Folder className="h-4 w-4" />}
              title={search || fileType !== "all" ? "No matches" : "This folder is empty"}
              description={
                search || fileType !== "all"
                  ? "Try a different search or filter."
                  : "There are no folders or PDFs here."
              }
            />
          </div>
        ) : (
          <ul className="divide-y divide-[var(--gd-rule)]">
            {items.map((item) => {
              const isSelected = Boolean(selected[item.file_id]);
              const meta = item.is_folder
                ? "Folder"
                : [
                    formatBytes(item.size),
                    item.page_count ? plural(item.page_count, "page") : null,
                    formatDate(item.modified_at),
                  ]
                    .filter(Boolean)
                    .join(" · ");
              return (
                <li
                  key={item.file_id}
                  className={cn(
                    "group flex items-center gap-3 px-4 transition-colors",
                    isSelected
                      ? "bg-[var(--gd-accent-soft)]"
                      : "hover:bg-[color-mix(in_oklab,var(--gd-raised)_60%,transparent)]",
                  )}
                >
                  {item.is_folder ? (
                    <button
                      type="button"
                      className="flex min-w-0 flex-1 items-center gap-3 py-2.5 text-left outline-none focus-visible:underline"
                      onClick={() => openFolder(item)}
                    >
                      <span className="w-4" aria-hidden />
                      <Folder className="h-4 w-4 shrink-0 fill-[color-mix(in_oklab,var(--gd-muted)_20%,transparent)] text-[var(--gd-muted)]" />
                      <span className="min-w-0 flex-1">
                        <span className="block truncate text-[13px] font-medium text-[var(--gd-text)]">
                          {item.name}
                        </span>
                        <span className="block text-[11px] text-[var(--gd-faint)]">{meta}</span>
                      </span>
                      <ChevronRight className="h-4 w-4 shrink-0 text-[var(--gd-faint)]" aria-hidden />
                    </button>
                  ) : (
                    <label
                      className={cn(
                        "flex min-w-0 flex-1 items-center gap-3 py-2.5",
                        item.is_pdf ? "cursor-pointer" : "opacity-60",
                      )}
                    >
                      {item.is_pdf ? (
                        <input
                          type="checkbox"
                          className="h-4 w-4 shrink-0 accent-[var(--gd-accent)]"
                          checked={isSelected}
                          onChange={() => toggle(item)}
                          aria-label={`Select ${item.name}`}
                        />
                      ) : (
                        <span className="w-4" aria-hidden />
                      )}
                      <FileText className="h-4 w-4 shrink-0 text-[var(--gd-accent)]" />
                      <span className="min-w-0 flex-1">
                        <span className="block truncate text-[13px] font-medium text-[var(--gd-text)]">
                          {item.name}
                        </span>
                        <span className="block truncate text-[11px] text-[var(--gd-faint)]">
                          {meta}
                          {item.imported ? (
                            <span className="ml-1.5 text-[var(--gd-positive)]">· In library</span>
                          ) : null}
                        </span>
                      </span>
                    </label>
                  )}
                  {item.is_pdf ? (
                    <Button
                      variant="ghost"
                      size="icon-sm"
                      aria-label={`Preview ${item.name}`}
                      title="Preview"
                      className="text-[var(--gd-muted)]"
                      onClick={() =>
                        setPreviewIndex(pdfs.findIndex((pdf) => pdf.file_id === item.file_id))
                      }
                    >
                      <Eye className="h-3.5 w-3.5" />
                    </Button>
                  ) : null}
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <div className="flex flex-col gap-2 border-t border-[var(--gd-rule)] px-3 py-2.5">
        <div className="flex items-center justify-between gap-2 text-[12px] text-[var(--gd-muted)]">
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label="Previous page"
            title="Previous page"
            disabled={page <= 1 || browsing}
            onClick={() => void loadFolder(page - 1)}
          >
            <ChevronLeft className="h-4 w-4" />
          </Button>
          <span className="tabular-nums">
            Page {page} · {plural(total, "item")}
          </span>
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label="Next page"
            title="Next page"
            disabled={!hasMore || browsing}
            onClick={() => void loadFolder(page + 1)}
          >
            <ChevronRight className="h-4 w-4" />
          </Button>
        </div>
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-[12px] font-medium text-[var(--gd-text)]">
            {plural(selectedList.length, "document")} selected
          </p>
          <div className="flex flex-col-reverse gap-2 sm:flex-row">
            <Button
              variant="outline"
              className="w-full sm:w-auto"
              disabled={selectedList.length === 0 || importing}
              onClick={() => setSelected({})}
            >
              Clear Selection
            </Button>
            <Button
              className="w-full sm:w-auto"
              disabled={importing || importActive || selectedList.length === 0}
              onClick={() => void handleImport()}
            >
              {importing ? <Loader2 className="animate-spin" /> : <Download />}
              {importing ? "Starting import…" : "Import Documents"}
            </Button>
          </div>
        </div>
      </div>

      {importRows.length ? (
        <ImportProgress
          rows={importRows}
          retrying={retrying}
          onRetry={() => void retryFailed()}
          onDismiss={() => setImportRows([])}
        />
      ) : null}

      <CloudPdfPreview
        open={previewIndex !== null && previewIndex >= 0}
        files={pdfs}
        index={Math.max(previewIndex ?? 0, 0)}
        selectedIds={new Set(Object.keys(selected))}
        accessMode={accessMode}
        publicUrl={publicUrl}
        onIndexChange={setPreviewIndex}
        onToggleSelect={toggle}
        onClose={() => setPreviewIndex(null)}
      />
    </div>
  );
}
