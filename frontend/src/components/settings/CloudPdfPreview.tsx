"use client";

import { useEffect, useMemo, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import {
  ChevronLeft,
  ChevronRight,
  Loader2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";

import { api, type CloudBrowseItem } from "@/lib/api";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

import "react-pdf/dist/Page/AnnotationLayer.css";
import "react-pdf/dist/Page/TextLayer.css";

pdfjs.GlobalWorkerOptions.workerSrc = "/pdf.worker.min.mjs";

function formatBytes(size?: number | null) {
  if (!size || size <= 0) return "—";
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDate(value?: string | null) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
}

export function CloudPdfPreview({
  open,
  files,
  index,
  selectedIds,
  accessMode,
  publicUrl,
  onIndexChange,
  onToggleSelect,
  onClose,
}: {
  open: boolean;
  files: CloudBrowseItem[];
  index: number;
  selectedIds: Set<string>;
  accessMode: "oauth" | "public";
  publicUrl?: string;
  onIndexChange: (index: number) => void;
  onToggleSelect: (file: CloudBrowseItem) => void;
  onClose: () => void;
}) {
  const file = files[index];
  const [url, setUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const [pages, setPages] = useState(0);
  const [scale, setScale] = useState(1);

  useEffect(() => {
    if (!open || !file) return;
    let revoked: string | null = null;
    let cancelled = false;
    setLoading(true);
    setError(null);
    setPage(1);
    setPages(0);
    setUrl(null);
    void api
      .previewCloudFile({
        provider: file.provider,
        file_id: file.file_id,
        access_mode: accessMode,
        public_url: publicUrl,
        path: file.path,
        name: file.name,
      })
      .then((blob) => {
        if (cancelled) return;
        const objectUrl = URL.createObjectURL(blob);
        revoked = objectUrl;
        setUrl(objectUrl);
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Could not load preview");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
      if (revoked) URL.revokeObjectURL(revoked);
    };
  }, [open, file, accessMode, publicUrl]);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "ArrowLeft" && page > 1) setPage((value) => value - 1);
      if (event.key === "ArrowRight" && pages && page < pages) {
        setPage((value) => value + 1);
      }
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, page, pages, onClose]);

  const selected = file ? selectedIds.has(file.file_id) : false;
  const fileData = useMemo(() => (url ? { url } : null), [url]);

  return (
    <Dialog open={open} onOpenChange={(next) => !next && onClose()}>
      <DialogContent
        showCloseButton
        className="flex h-[min(92vh,860px)] w-[min(96vw,1080px)] max-w-none flex-col gap-0 overflow-hidden p-0 sm:max-w-none"
      >
        <DialogHeader className="border-b border-[var(--gd-rule)] px-5 py-4 pr-12">
          <DialogTitle className="truncate text-[15px]">
            {file?.name || "PDF preview"}
          </DialogTitle>
          <DialogDescription className="flex flex-wrap gap-x-3 gap-y-1 text-[12px]">
            <span>{formatBytes(file?.size)}</span>
            <span>{pages || file?.page_count || "—"} pages</span>
            <span>{formatDate(file?.modified_at)}</span>
          </DialogDescription>
        </DialogHeader>

        <div className="flex flex-wrap items-center gap-2 border-b border-[var(--gd-rule)] px-4 py-2">
          <Button
            variant="outline"
            size="sm"
            disabled={index <= 0}
            onClick={() => onIndexChange(index - 1)}
          >
            <ChevronLeft className="h-3.5 w-3.5" />
            Previous PDF
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={index >= files.length - 1}
            onClick={() => onIndexChange(index + 1)}
          >
            Next PDF
            <ChevronRight className="h-3.5 w-3.5" />
          </Button>
          <div className="ml-auto flex items-center gap-1">
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label="Zoom out"
              onClick={() => setScale((value) => Math.max(0.6, value - 0.15))}
            >
              <ZoomOut className="h-4 w-4" />
            </Button>
            <span className="w-12 text-center text-[12px] tabular-nums text-[var(--gd-muted)]">
              {Math.round(scale * 100)}%
            </span>
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label="Zoom in"
              onClick={() => setScale((value) => Math.min(2.2, value + 0.15))}
            >
              <ZoomIn className="h-4 w-4" />
            </Button>
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label="Previous page"
              disabled={page <= 1}
              onClick={() => setPage((value) => Math.max(1, value - 1))}
            >
              <ChevronLeft className="h-4 w-4" />
            </Button>
            <span className="min-w-16 text-center text-[12px] tabular-nums">
              {pages ? `${page} / ${pages}` : "—"}
            </span>
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label="Next page"
              disabled={!pages || page >= pages}
              onClick={() => setPage((value) => Math.min(pages, value + 1))}
            >
              <ChevronRight className="h-4 w-4" />
            </Button>
          </div>
        </div>

        <div className="min-h-0 flex-1 overflow-auto bg-[var(--gd-ground)] px-4 py-4">
          {loading ? (
            <div className="mx-auto flex h-full max-w-xl flex-col gap-3 py-8" aria-live="polite">
              <div className="h-4 w-1/3 animate-pulse rounded bg-[var(--gd-raised)]" />
              <div className="h-[420px] animate-pulse rounded-xl bg-[var(--gd-raised)]" />
              <p className="flex items-center gap-2 text-[12px] text-[var(--gd-muted)]">
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Loading preview…
              </p>
            </div>
          ) : error ? (
            <div className="flex h-full items-center justify-center text-[13px] text-[var(--gd-negative)]">
              {error}
            </div>
          ) : !fileData ? (
            <div className="flex h-full items-center justify-center text-[13px] text-[var(--gd-muted)]">
              No preview available.
            </div>
          ) : (
            <div className="flex justify-center">
              <Document
                file={fileData}
                loading={null}
                onLoadSuccess={({ numPages }) => {
                  setPages(numPages);
                  setPage(1);
                }}
                onLoadError={() => setError("This PDF could not be displayed.")}
              >
                <Page
                  pageNumber={page}
                  scale={scale}
                  renderTextLayer
                  renderAnnotationLayer={false}
                />
              </Document>
            </div>
          )}
        </div>

        <div className="flex items-center justify-between border-t border-[var(--gd-rule)] px-5 py-3">
          <p className="text-[12px] text-[var(--gd-muted)]">
            {index + 1} of {files.length} PDF{files.length === 1 ? "" : "s"}
          </p>
          <div className="flex items-center gap-2">
            {file ? (
              <Button
                variant={selected ? "outline" : "default"}
                size="sm"
                onClick={() => onToggleSelect(file)}
              >
                {selected ? "Deselect" : "Select"}
              </Button>
            ) : null}
            <Button variant="ghost" size="sm" onClick={onClose}>
              Close
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
