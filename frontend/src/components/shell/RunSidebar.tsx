import React, { useMemo, useState } from "react";
import {
  Archive,
  GitBranch,
  Lock,
  Plus,
  RefreshCw,
  Search,
  Terminal,
} from "lucide-react";
import type { RunSummaryDTO } from "@/types/api";

export interface RunSidebarProps {
  runs: RunSummaryDTO[];
  runsDir: string;
  activeRunId: string | null;
  loading?: boolean;
  onSelectRun: (runId: string) => void;
  onRefresh: () => void;
  onOpenNewRun: () => void;
}

const SHORT_MONTHS = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
] as const;

function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

/**
 * Format an ISO UTC timestamp into a clean, scannable local date/time label:
 * - Today: `Today 17:50`
 * - Yesterday: `Yesterday 14:20`
 * - Same year: `Dec 30 · 13:15`
 * - Earlier year: `Dec 30, 2025 · 13:15`
 */
export function formatRunTimestamp(
  iso: string | null | undefined,
  now: Date = new Date(),
): string | null {
  if (!iso) return null;
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return null;

  const hhmm = `${pad2(parsed.getHours())}:${pad2(parsed.getMinutes())}`;
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const startOfParsed = new Date(
    parsed.getFullYear(),
    parsed.getMonth(),
    parsed.getDate(),
  );
  const dayDiff = Math.round(
    (startOfToday.getTime() - startOfParsed.getTime()) / 86_400_000,
  );

  if (dayDiff === 0) return `Today ${hhmm}`;
  if (dayDiff === 1) return `Yesterday ${hhmm}`;

  const mon = SHORT_MONTHS[parsed.getMonth()];
  const day = parsed.getDate();
  if (parsed.getFullYear() === now.getFullYear()) {
    return `${mon} ${day} · ${hhmm}`;
  }
  return `${mon} ${day}, ${parsed.getFullYear()} · ${hhmm}`;
}

function runActivityEpoch(run: RunSummaryDTO): number {
  const raw = run.last_activity_utc ?? run.created_utc;
  if (!raw) return 0;
  const t = Date.parse(raw);
  return Number.isNaN(t) ? 0 : t;
}

/**
 * Auto-collapsing 240px Run Switcher Sidebar (§2.4, §3.1).
 * Pure chronological newest-first list with clean scannable date/time labels
 * (no status-group buckets splitting today's runs apart).
 */
export function RunSidebar({
  runs,
  runsDir,
  activeRunId,
  loading = false,
  onSelectRun,
  onRefresh,
  onOpenNewRun,
}: RunSidebarProps) {
  const [query, setQuery] = useState("");

  const sortedAndFiltered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const base = q
      ? runs.filter(
          (r) =>
            r.display_name.toLowerCase().includes(q) ||
            r.run_id.toLowerCase().includes(q) ||
            (r.dataset_id ?? "").toLowerCase().includes(q) ||
            (r.model_id ?? "").toLowerCase().includes(q),
        )
      : runs;
    // Maintain pure chronological newest-first order (matching backend's sort)
    return [...base].sort((a, b) => runActivityEpoch(b) - runActivityEpoch(a));
  }, [runs, query]);

  return (
    <aside
      aria-label="Reconstruction runs"
      className="flex h-full w-[248px] shrink-0 flex-col border-r border-[var(--border)] bg-[var(--surface)] text-xs"
    >
      <div className="flex items-center justify-between border-b border-[var(--border)] px-2.5 py-2">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--fg-muted)]">
          Runs ({runs.length})
        </span>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={onRefresh}
            title="Refresh run discovery"
            aria-label="Refresh run discovery"
            className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          </button>
          <button
            type="button"
            onClick={onOpenNewRun}
            title="Start new reconstruction"
            aria-label="Start new reconstruction"
            className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
          >
            <Plus className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Search */}
      <div className="border-b border-[var(--border)] p-2">
        <div className="flex items-center gap-1.5 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 focus-within:border-[var(--accent-focus)]">
          <Search className="h-3 w-3 text-[var(--fg-subtle)]" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter runs…"
            className="w-full bg-transparent text-[11.5px] text-[var(--fg)] placeholder:text-[var(--fg-subtle)] focus:outline-none"
          />
        </div>
      </div>

      {/* Pure Chronological Date-Sorted Run List */}
      <div className="min-h-0 flex-1 space-y-1 overflow-y-auto p-1.5">
        {sortedAndFiltered.length === 0 ? (
          <div className="p-3 text-center text-[11px] text-[var(--fg-muted)]">
            No matching runs in <span className="ipa-dsl">{runsDir || "runs/"}</span>.
          </div>
        ) : (
          sortedAndFiltered.map((run) => {
            const isActive = run.run_id === activeRunId;
            const isLegacy = run.kind === "legacy" || run.status === "legacy";
            const rawTs = run.last_activity_utc ?? run.created_utc;
            const dateLabel = formatRunTimestamp(rawTs);
            return (
              <button
                key={run.run_id}
                type="button"
                onClick={() => onSelectRun(run.run_id)}
                className={`w-full rounded-md border px-2 py-1.5 text-left transition-colors ${
                  isActive
                    ? "border-[var(--accent-focus)] bg-[var(--accent-focus-soft)]"
                    : "border-transparent hover:border-[var(--border)] hover:bg-[var(--surface-subtle)]"
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="truncate font-medium text-[var(--fg)]">
                    {run.display_name || run.run_id}
                  </span>
                  <span
                    className={`shrink-0 rounded-full px-1.5 py-0 text-[9.5px] font-semibold uppercase ${
                      run.status === "live"
                        ? "bg-[var(--accent-focus-soft)] text-[var(--accent-focus)]"
                        : run.status === "waiting"
                          ? "bg-[var(--accent-human-soft)] text-[var(--accent-human)]"
                          : run.status === "paused"
                            ? "bg-[var(--accent-attention-soft)] text-[var(--accent-attention)]"
                            : run.status === "crashed"
                              ? "bg-[var(--error-soft)] text-[var(--error)]"
                              : "bg-[var(--surface-subtle)] text-[var(--fg-muted)]"
                    }`}
                  >
                    {run.status}
                  </span>
                </div>

                <div className="mt-0.5 flex items-center justify-between gap-1.5 text-[10.5px] tabular-nums text-[var(--fg-muted)]">
                  <span className="flex min-w-0 flex-wrap items-center gap-1">
                    <span>rev {run.latest_rev}</span>
                    {run.taxon_count > 0 && <span>· {run.taxon_count}t</span>}
                    {run.is_hierarchical && (
                      <span className="inline-flex items-center gap-0.5 text-[var(--fg-subtle)]">
                        <GitBranch className="h-2.5 w-2.5" />
                        hier
                      </span>
                    )}
                    {run.is_external && !isLegacy && (
                      <span className="inline-flex items-center gap-0.5 text-[var(--accent-attention)]">
                        <Terminal className="h-2.5 w-2.5" />
                        CLI
                      </span>
                    )}
                    {run.kind === "historical" && (
                      <span className="inline-flex items-center gap-0.5 text-[var(--fg-subtle)]">
                        <Archive className="h-2.5 w-2.5" />
                        hist
                      </span>
                    )}
                    {isLegacy && (
                      <span className="inline-flex items-center gap-0.5 text-[var(--fg-subtle)]">
                        <Lock className="h-2.5 w-2.5" />
                        fixed
                      </span>
                    )}
                  </span>

                  {dateLabel && (
                    <span
                      className="shrink-0 text-[10px] text-[var(--fg-subtle)]"
                      title={rawTs ?? undefined}
                    >
                      {dateLabel}
                    </span>
                  )}
                </div>
              </button>
            );
          })
        )}
      </div>

      {/* Footer note */}
      <div className="truncate border-t border-[var(--border)] px-2.5 py-1.5 text-[10px] text-[var(--fg-subtle)]">
        {runsDir || "Local workspace runs"}
      </div>
    </aside>
  );
}
