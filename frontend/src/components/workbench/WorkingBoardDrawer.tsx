import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  Check,
  Copy,
  GitBranch,
  LayoutList,
  RefreshCw,
  X,
} from "lucide-react";
import type { SelectedEntity } from "@/types/workbench";
import type { NodeBoardRollup, WorkingBoard } from "@/types/workspace";

export interface WorkingBoardDrawerProps {
  board: WorkingBoard | null;
  loading?: boolean;
  onClose: () => void;
  onRefresh?: () => void;
  onSelectEntity?: (entity: SelectedEntity) => void;
}

const BOARD_TOKEN_CEILING = 3500;

function statusBadgeTone(status: NodeBoardRollup["proto_status"]): string {
  switch (status) {
    case "finalized":
    case "verified":
      return "bg-[var(--accent-focus-soft)] text-[var(--accent-focus)]";
    case "needs_revision":
      return "bg-[var(--accent-attention-soft)] text-[var(--accent-attention)]";
    case "draft":
      return "bg-[var(--surface-subtle)] text-[var(--fg)]";
    default:
      return "bg-[var(--surface-subtle)]/70 text-[var(--fg-subtle)]";
  }
}

/**
 * Live Toggleable WorkingBoard Drawer (Hidden by default; shortcut `B`).
 *
 * Strictly obeys §5.6 portability discipline: zero direct fetch, EventSource,
 * BroadcastChannel, or localStorage calls. Receives live `WorkingBoard` snapshots
 * via props as the run unfolds.
 */
export function WorkingBoardDrawer({
  board,
  loading = false,
  onClose,
  onRefresh,
  onSelectEntity,
}: WorkingBoardDrawerProps) {
  const [viewMode, setViewMode] = useState<"summary" | "raw">("summary");
  const [copied, setCopied] = useState(false);

  const rawJson = useMemo(
    () => (board ? JSON.stringify(board, null, 2) : ""),
    [board],
  );

  const handleCopyRaw = async () => {
    if (!rawJson || typeof navigator === "undefined" || !navigator.clipboard) return;
    try {
      await navigator.clipboard.writeText(rawJson);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard errors
    }
  };

  const tokenEst = board?.board_token_estimate ?? 0;
  const nearCeiling = tokenEst >= 3200;

  const focusedRuleEntries = useMemo(
    () => Object.entries(board?.focused_branch_rules ?? {}),
    [board?.focused_branch_rules],
  );

  return (
    <aside
      aria-label="Live Working Board"
      data-testid="working-board-drawer"
      className="flex h-full w-[360px] shrink-0 flex-col border-l border-[var(--border)] bg-[var(--surface)] text-xs xl:w-[400px]"
    >
      {/* Slim 40px Header */}
      <div className="flex h-[40px] shrink-0 items-center justify-between gap-2 border-b border-[var(--border)] px-3">
        <div className="flex min-w-0 items-center gap-1.5">
          <LayoutList className="h-3.5 w-3.5 shrink-0 text-[var(--accent-focus)]" />
          <span className="truncate font-semibold text-[var(--fg)]">Working Board</span>
          {board && (
            <span className="shrink-0 font-mono text-[10.5px] tabular-nums text-[var(--fg-muted)]">
              rev {board.rev}
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1">
          {/* [Summary | Raw Board] compact toggle */}
          <div
            className="inline-flex items-center rounded bg-[var(--surface-subtle)] p-0.5"
            role="tablist"
            aria-label="Working Board view mode"
          >
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === "summary"}
              onClick={() => setViewMode("summary")}
              className={`rounded px-1.5 py-0.5 text-[10.5px] font-medium transition-colors ${
                viewMode === "summary"
                  ? "bg-[var(--surface)] text-[var(--fg)] shadow-xs"
                  : "text-[var(--fg-muted)] hover:text-[var(--fg)]"
              }`}
            >
              Summary
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={viewMode === "raw"}
              onClick={() => setViewMode("raw")}
              className={`rounded px-1.5 py-0.5 text-[10.5px] font-medium transition-colors ${
                viewMode === "raw"
                  ? "bg-[var(--surface)] text-[var(--fg)] shadow-xs"
                  : "text-[var(--fg-muted)] hover:text-[var(--fg)]"
              }`}
            >
              Raw Board
            </button>
          </div>

          {onRefresh && (
            <button
              type="button"
              onClick={onRefresh}
              title="Refresh Working Board"
              aria-label="Refresh Working Board"
              className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            </button>
          )}

          <button
            type="button"
            onClick={onClose}
            title="Close Working Board (B)"
            aria-label="Close Working Board"
            className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Token Budget Strip */}
      {board && (
        <div className="flex items-center justify-between gap-2 border-b border-[var(--border)]/70 bg-[var(--bg)]/60 px-3 py-1.5 text-[11px]">
          <span className="truncate font-mono text-[var(--fg-muted)]">
            {board.dataset_id || "workspace"}
          </span>
          <span
            className={`shrink-0 rounded-full px-2 py-0.5 font-mono text-[10.5px] font-medium tabular-nums ${
              nearCeiling
                ? "bg-[var(--accent-attention-soft)] text-[var(--accent-attention)]"
                : "bg-[var(--surface-subtle)] text-[var(--fg-muted)]"
            }`}
            title="Bounded WorkingBoard prompt token budget"
          >
            {tokenEst.toLocaleString()} / {BOARD_TOKEN_CEILING.toLocaleString()} tok
          </span>
        </div>
      )}

      {/* Body */}
      <div className="min-h-0 flex-1 overflow-y-auto p-3">
        {!board ? (
          <div className="flex h-40 flex-col items-center justify-center gap-1.5 text-center text-[11.5px] text-[var(--fg-muted)]">
            <LayoutList className="h-5 w-5 opacity-40" />
            <p>{loading ? "Loading live Working Board…" : "No Working Board available yet."}</p>
          </div>
        ) : viewMode === "raw" ? (
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[11px] text-[var(--fg-muted)]">
                Exact bounded model board state
              </span>
              <button
                type="button"
                onClick={() => void handleCopyRaw()}
                className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-0.5 text-[10.5px] text-[var(--fg-muted)] hover:text-[var(--fg)]"
              >
                {copied ? <Check className="h-3 w-3 text-[var(--accent-focus)]" /> : <Copy className="h-3 w-3" />}
                <span>{copied ? "Copied" : "Copy JSON"}</span>
              </button>
            </div>
            <pre className="ipa-msa overflow-x-auto whitespace-pre-wrap break-words rounded-md border border-[var(--border)] bg-[var(--bg)] p-2.5 text-[10.5px] leading-relaxed text-[var(--fg)]">
              {rawJson}
            </pre>
          </div>
        ) : (
          <div className="space-y-4">
            {/* Active Focus Nodes & Topology */}
            <section className="space-y-1.5">
              <div className="flex items-center justify-between">
                <h3 className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                  Tier B · Active Focus
                </h3>
                {board.polytomy_nodes.length > 0 && (
                  <span className="text-[10.5px] text-[var(--fg-subtle)]">
                    Polytomies: {board.polytomy_nodes.join(", ")}
                  </span>
                )}
              </div>

              <div className="flex flex-wrap gap-1">
                {board.active_focus_node_ids.length > 0 ? (
                  board.active_focus_node_ids.map((nid) => (
                    <button
                      key={nid}
                      type="button"
                      onClick={() => onSelectEntity?.({ kind: "node", nodeId: nid })}
                      className="inline-flex items-center gap-1 rounded-full bg-[var(--accent-focus-soft)] px-2 py-0.5 font-mono text-[11px] font-medium text-[var(--accent-focus)] hover:opacity-85"
                    >
                      <span>★</span>
                      <span>{nid}</span>
                    </button>
                  ))
                ) : (
                  <span className="text-[11px] text-[var(--fg-subtle)]">None</span>
                )}
              </div>

              {board.topology_ascii && (
                <pre className="ipa-msa max-h-36 overflow-auto rounded border border-[var(--border)]/80 bg-[var(--bg)] p-2 text-[10.5px] leading-snug text-[var(--fg-muted)]">
                  {board.topology_ascii}
                </pre>
              )}
            </section>

            {/* Tier A: Node Rollups Table */}
            <section className="space-y-1.5">
              <div className="flex items-center justify-between">
                <h3 className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                  Tier A · Node Rollups ({board.node_rollups.length})
                </h3>
                <span className="text-[10.5px] tabular-nums text-[var(--fg-subtle)]">
                  {board.total_archived_clades} arch · {board.total_unresolved_donors} ?donor
                </span>
              </div>

              {board.node_rollups.length === 0 ? (
                <div className="text-[11px] text-[var(--fg-subtle)]">No node rollups recorded.</div>
              ) : (
                <div className="overflow-x-auto rounded border border-[var(--border)]/80 bg-[var(--bg)]">
                  <table className="w-full border-collapse text-left text-[11px]">
                    <thead>
                      <tr className="border-b border-[var(--border)] text-[10px] uppercase tracking-wider text-[var(--fg-subtle)]">
                        <th className="px-2 py-1 font-medium">Node</th>
                        <th className="px-1.5 py-1 font-medium">Status</th>
                        <th className="px-1.5 py-1 text-right font-medium">Proto</th>
                        <th className="px-1.5 py-1 text-right font-medium">Fit</th>
                        <th className="px-1.5 py-1 text-right font-medium">R</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border)]/50">
                      {board.node_rollups.map((row) => {
                        const isLeaf = row.proto_status === "leaf";
                        return (
                          <tr
                            key={row.node_id}
                            className="hover:bg-[var(--surface-subtle)]/50"
                          >
                            <td className="max-w-[115px] truncate px-2 py-1">
                              <button
                                type="button"
                                onClick={() =>
                                  onSelectEntity?.(
                                    isLeaf
                                      ? { kind: "leaf", taxonId: row.node_id }
                                      : { kind: "node", nodeId: row.node_id },
                                  )
                                }
                                className="ipa-dsl truncate font-medium text-[var(--fg)] hover:text-[var(--accent-focus)] hover:underline"
                                title={row.node_id}
                              >
                                {row.node_id}
                              </button>
                            </td>
                            <td className="px-1.5 py-1">
                              <span
                                className={`inline-block rounded px-1.5 py-px text-[9.5px] font-medium ${statusBadgeTone(
                                  row.proto_status,
                                )}`}
                              >
                                {row.proto_status}
                              </span>
                            </td>
                            <td className="px-1.5 py-1 text-right font-mono tabular-nums text-[var(--fg-muted)]">
                              {isLeaf ? "—" : `${row.proto_draft_count}/${row.proto_target_count}`}
                            </td>
                            <td className="px-1.5 py-1 text-right font-mono tabular-nums text-[var(--fg)]">
                              {row.forward_fit_pct !== null && row.forward_fit_pct !== undefined
                                ? `${Math.round(row.forward_fit_pct)}%`
                                : "—"}
                            </td>
                            <td className="px-1.5 py-1 text-right font-mono tabular-nums text-[var(--fg-muted)]">
                              {row.rule_count}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            {/* Tier B: Focused Branch Rules */}
            {focusedRuleEntries.length > 0 && (
              <section className="space-y-1.5">
                <h3 className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                  Focused Branch Rules ({focusedRuleEntries.length} edges)
                </h3>
                <div className="space-y-1.5">
                  {focusedRuleEntries.map(([edgeKey, rules]) => {
                    const sep = edgeKey.includes("->") ? "->" : edgeKey.includes("→") ? "→" : null;
                    const parts = sep ? edgeKey.split(sep).map((s) => s.trim()) : null;
                    return (
                      <div
                        key={edgeKey}
                        className="rounded border border-[var(--border)]/80 bg-[var(--bg)] p-2"
                      >
                        <button
                          type="button"
                          onClick={() => {
                            if (parts && parts.length === 2) {
                              onSelectEntity?.({
                                kind: "branch",
                                parentId: parts[0],
                                childId: parts[1],
                                edgeKey: `${parts[0]}->${parts[1]}`,
                              });
                            }
                          }}
                          className="mb-1 inline-flex items-center gap-1 font-mono text-[11px] font-semibold text-[var(--fg)] hover:text-[var(--accent-focus)]"
                        >
                          <GitBranch className="h-3 w-3 text-[var(--fg-subtle)]" />
                          <span>{edgeKey}</span>
                        </button>
                        {rules.length === 0 ? (
                          <div className="text-[11px] text-[var(--fg-subtle)]">No rules yet</div>
                        ) : (
                          <ul className="space-y-0.5 pl-4 font-mono text-[11px] text-[var(--fg-muted)]">
                            {rules.map((r, i) => (
                              <li key={i} className="ipa-dsl break-words">
                                {r}
                              </li>
                            ))}
                          </ul>
                        )}
                      </div>
                    );
                  })}
                </div>
              </section>
            )}

            {/* Open Borrowings & Shifts */}
            {board.focused_open_borrowings_and_shifts.length > 0 && (
              <section className="space-y-1">
                <h3 className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--accent-contact)]">
                  Open Borrowings &amp; Shifts ({board.focused_open_borrowings_and_shifts.length})
                </h3>
                <ul className="space-y-1 rounded border border-[var(--border)]/80 bg-[var(--bg)] p-2 text-[11px] text-[var(--fg-muted)]">
                  {board.focused_open_borrowings_and_shifts.map((line, i) => (
                    <li key={i} className="break-words">
                      {line}
                    </li>
                  ))}
                </ul>
              </section>
            )}

            {/* Open Diagnostics */}
            {board.focused_open_diagnostics.length > 0 && (
              <section className="space-y-1">
                <h3 className="flex items-center gap-1 text-[10.5px] font-semibold uppercase tracking-wider text-[var(--accent-attention)]">
                  <AlertTriangle className="h-3 w-3" />
                  <span>Open Diagnostics ({board.focused_open_diagnostics.length})</span>
                </h3>
                <ul className="space-y-1 rounded border border-[var(--accent-attention)]/35 bg-[var(--accent-attention-soft)]/50 p-2 text-[11px] text-[var(--fg)]">
                  {board.focused_open_diagnostics.map((d, i) => (
                    <li key={i} className="break-words">
                      {d}
                    </li>
                  ))}
                </ul>
              </section>
            )}

            {/* Repairs, Tombstones, Revert Notes & Overflow Hints */}
            {(board.focused_repairs_summary.length > 0 ||
              board.focused_archived_clade_tombstones.length > 0 ||
              board.reverted_history_notes.length > 0 ||
              board.overflow_hints.length > 0) && (
              <section className="space-y-1.5 text-[11px] text-[var(--fg-muted)]">
                {board.focused_repairs_summary.length > 0 && (
                  <div>
                    <div className="mb-0.5 text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                      Repairs
                    </div>
                    <ul className="list-disc space-y-0.5 pl-4">
                      {board.focused_repairs_summary.map((s, i) => (
                        <li key={i}>{s}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {board.focused_archived_clade_tombstones.length > 0 && (
                  <div>
                    <div className="mb-0.5 text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                      Archived Clades
                    </div>
                    <ul className="list-disc space-y-0.5 pl-4">
                      {board.focused_archived_clade_tombstones.map((s, i) => (
                        <li key={i}>{s}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {board.reverted_history_notes.length > 0 && (
                  <div>
                    <div className="mb-0.5 text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                      Reverted History
                    </div>
                    <ul className="list-disc space-y-0.5 pl-4">
                      {board.reverted_history_notes.map((s, i) => (
                        <li key={i}>{s}</li>
                      ))}
                    </ul>
                  </div>
                )}
                {board.overflow_hints.length > 0 && (
                  <div className="rounded border border-[var(--border)] bg-[var(--surface-subtle)]/50 px-2 py-1 text-[10.5px]">
                    {board.overflow_hints.join(" · ")}
                  </div>
                )}
              </section>
            )}
          </div>
        )}
      </div>

      {/* Footer: Context Window Watermark */}
      {board && board.context_ceiling_tokens > 0 && (
        <div className="flex shrink-0 items-center justify-between border-t border-[var(--border)] px-3 py-1.5 text-[10.5px] tabular-nums text-[var(--fg-subtle)]">
          <span>
            Context: {Math.round(board.context_tokens_used / 1000)}k /{" "}
            {Math.round(board.context_ceiling_tokens / 1000)}k tok
          </span>
          {board.compaction_count > 0 && <span>{board.compaction_count} compactions</span>}
        </div>
      )}
    </aside>
  );
}
