import React, { useEffect, useId, useMemo, useRef, useState, type MouseEvent } from "react";
import { BookOpen, Search, X } from "lucide-react";
import {
  TOOL_GUIDE_CATEGORIES,
  TOOL_GUIDE_LIST,
  type ToolGuideCategory,
} from "@/lib/toolGuide";

export interface MethodsGuideDialogProps {
  open: boolean;
  onClose: () => void;
}

/**
 * Searchable plain-English Methods & Tools Guide modal for historical linguists.
 * Uses native `<dialog closedby="any">` with Safari bounding-box fallback.
 */
export function MethodsGuideDialog({ open, onClose }: MethodsGuideDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const [query, setQuery] = useState("");
  const [selectedCategory, setSelectedCategory] = useState<ToolGuideCategory | "all">("all");

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    dialog.setAttribute("closedby", "any");
    if (open) {
      if (!dialog.open) dialog.showModal();
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Ensure Escape ALWAYS closes the dialog cleanly (capture-phase keydown complements
  // native `<dialog onCancel>` so search-input focus/value never swallows Escape).
  useEffect(() => {
    if (!open) return;
    const handleEscapeKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !e.isComposing) {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", handleEscapeKey, true);
    return () => {
      window.removeEventListener("keydown", handleEscapeKey, true);
    };
  }, [open, onClose]);

  const handleDialogClick = (e: MouseEvent<HTMLDialogElement>) => {
    const dialog = dialogRef.current;
    if (!dialog || "closedBy" in HTMLDialogElement.prototype) return;
    if (e.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    const inside =
      e.clientX >= rect.left &&
      e.clientX <= rect.right &&
      e.clientY >= rect.top &&
      e.clientY <= rect.bottom;
    if (!inside) onClose();
  };

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return TOOL_GUIDE_LIST.filter((entry) => {
      if (selectedCategory !== "all" && entry.category !== selectedCategory) {
        return false;
      }
      if (!q) return true;
      return (
        entry.title.toLowerCase().includes(q) ||
        entry.name.toLowerCase().includes(q) ||
        entry.category.toLowerCase().includes(q) ||
        entry.explanation.toLowerCase().includes(q) ||
        entry.howToRead.toLowerCase().includes(q)
      );
    });
  }, [query, selectedCategory]);

  const grouped = useMemo(() => {
    const map = new Map<ToolGuideCategory, typeof filtered>();
    for (const cat of TOOL_GUIDE_CATEGORIES) {
      const items = filtered.filter((e) => e.category === cat);
      if (items.length > 0) map.set(cat, items);
    }
    return map;
  }, [filtered]);

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      className="workbench-dialog"
      style={{ maxWidth: "min(860px, calc(100vw - 28px))" }}
      onClick={handleDialogClick}
      onClose={() => {
        if (open) onClose();
      }}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
    >
      <div className="flex max-h-[calc(100vh-44px)] flex-col overflow-hidden bg-[var(--surface)] text-[var(--fg)]">
        {/* Header */}
        <div className="flex shrink-0 items-center justify-between gap-3 border-b border-[var(--border)] px-5 py-3">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 shrink-0 text-[var(--accent-focus)]" aria-hidden="true" />
            <div>
              <h2 id={titleId} className="text-[14.5px] font-semibold text-[var(--fg)]">
                Methods &amp; Tools Guide
              </h2>
              <p className="text-[11.5px] text-[var(--fg-muted)]">
                Plain-English guide to all {TOOL_GUIDE_LIST.length} comparative linguistic methods used during reconstruction.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Methods Guide"
            className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Search + Category Pills */}
        <div className="shrink-0 space-y-2.5 border-b border-[var(--border)] bg-[var(--bg)]/60 px-5 py-3">
          <div className="flex items-center gap-2 rounded-md border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 py-1.5 focus-within:border-[var(--accent-focus)]">
            <Search className="h-3.5 w-3.5 shrink-0 text-[var(--fg-subtle)]" aria-hidden="true" />
            <input
              type="text"
              role="searchbox"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search methods by name, topic, or metric (e.g. polarize, borrowings, root)…"
              aria-label="Search methods guide"
              className="w-full bg-transparent text-[12.5px] text-[var(--fg)] placeholder:text-[var(--fg-subtle)] focus:outline-none"
            />
            {query && (
              <button
                type="button"
                onClick={() => setQuery("")}
                aria-label="Clear search"
                className="rounded p-0.5 text-[var(--fg-subtle)] hover:text-[var(--fg)]"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Method categories">
            <button
              type="button"
              role="tab"
              aria-selected={selectedCategory === "all"}
              onClick={() => setSelectedCategory("all")}
              className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                selectedCategory === "all"
                  ? "border-[var(--accent-focus)] bg-[var(--accent-focus-soft)] text-[var(--accent-focus)]"
                  : "border-[var(--border)] bg-[var(--surface)] text-[var(--fg-muted)] hover:text-[var(--fg)]"
              }`}
            >
              All ({TOOL_GUIDE_LIST.length})
            </button>
            {TOOL_GUIDE_CATEGORIES.map((cat) => {
              const active = selectedCategory === cat;
              return (
                <button
                  key={cat}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => setSelectedCategory(cat)}
                  className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                    active
                      ? "border-[var(--accent-focus)] bg-[var(--accent-focus-soft)] text-[var(--accent-focus)]"
                      : "border-[var(--border)] bg-[var(--surface)] text-[var(--fg-muted)] hover:text-[var(--fg)]"
                  }`}
                >
                  {cat}
                </button>
              );
            })}
          </div>
        </div>

        {/* Categorized Tool List */}
        <div className="min-h-0 flex-1 space-y-5 overflow-y-auto px-5 py-4">
          {grouped.size === 0 ? (
            <div className="py-10 text-center text-xs text-[var(--fg-muted)]">
              No methods matched &ldquo;{query}&rdquo;.
            </div>
          ) : (
            Array.from(grouped.entries()).map(([category, entries]) => (
              <section key={category} className="space-y-2">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                  {category} ({entries.length})
                </h3>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {entries.map((entry) => (
                    <div
                      key={entry.name}
                      className="flex min-w-0 flex-col justify-between gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--bg)]/60 p-3"
                    >
                      <div>
                        <div className="flex flex-wrap items-baseline justify-between gap-1.5">
                          <span className="text-[12.5px] font-semibold text-[var(--fg)]">
                            {entry.title}
                          </span>
                          <code className="rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--fg-subtle)]">
                            {entry.name}
                          </code>
                        </div>
                        <p className="mt-1 text-[12px] leading-relaxed text-[var(--fg-muted)]">
                          {entry.explanation}
                        </p>
                      </div>
                      <p className="border-t border-[var(--border)]/70 pt-1.5 text-[11px] leading-relaxed text-[var(--fg-subtle)]">
                        <strong className="font-medium text-[var(--fg-muted)]">How to read: </strong>
                        {entry.howToRead}
                      </p>
                    </div>
                  ))}
                </div>
              </section>
            ))
          )}
        </div>
      </div>
    </dialog>
  );
}
