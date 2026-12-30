import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  GitBranch,
  RefreshCw,
} from "lucide-react";
import type { SelectedEntity } from "@/types/workbench";
import type { NodeBoardRollup, WorkingBoard } from "@/types/workspace";

export interface WorkingBoardBarProps {
  board: WorkingBoard | null;
  open: boolean;
  loading?: boolean;
  onToggleOpen: () => void;
  onRefresh?: () => void;
  onSelectEntity?: (entity: SelectedEntity) => void;
}

const BOARD_TOKEN_CEILING = 3500;

function friendlyProtoStatus(status: NodeBoardRollup["proto_status"]): string {
  switch (status) {
    case "finalized":
      return "Finalized";
    case "verified":
      return "Verified";
    case "needs_revision":
      return "Needs revision";
    case "draft":
      return "Draft";
    case "unstarted":
      return "Not started";
    default:
      return "Leaf";
  }
}

function progressBarColor(status: NodeBoardRollup["proto_status"]): string {
  switch (status) {
    case "finalized":
    case "verified":
      return "var(--accent-focus)";
    case "needs_revision":
      return "var(--accent-attention)";
    default:
      return "var(--fg-subtle)";
  }
}

/**
 * Digestible Foldable Sticky Working Board Bar pinned at the top of the Left Chat Pane (Shortcut: B).
 *
 * Keeps the right-side tree canvas 100% full-width and unclipped while offering:
 * - Quiet single-line summary bar (`▸ Working Board · Focusing on Proto_East · 5/5 proto-nodes · 2 open puzzles`)
 * - Smoothly unfolded scrollable panel with linguist-friendly `Overview` (default) + `Raw Board` JSON.
 */
export function WorkingBoardBar({
  board,
  open,
  loading = false,
  onToggleOpen,
  onRefresh,
  onSelectEntity,
}: WorkingBoardBarProps) {
  const [tab, setTab] = useState<"overview" | "raw">("overview");
  const [copied, setCopied] = useState(false);

  const protoNodes = useMemo(
    () => (board?.node_rollups ?? []).filter((r) => r.proto_status !== "leaf"),
    [board?.node_rollups],
  );

  const completedProtoCount = useMemo(
    () =>
      protoNodes.filter(
        (r) =>
          r.proto_status === "finalized" ||
          r.proto_status === "verified" ||
          (r.proto_target_count > 0 && r.proto_draft_count >= r.proto_target_count),
      ).length,
    [protoNodes],
  );

  const openPuzzles = useMemo(() => {
    if (!board) return [];
    const bullets: { kind: "borrowing" | "polytomy" | "diagnostic" | "ruled_out"; text: string }[] = [];

    if (board.total_unresolved_donors > 0) {
      bullets.push({
        kind: "borrowing",
        text: `${board.total_unresolved_donors} loanword${board.total_unresolved_donors === 1 ? "" : "s"} with an unknown donor still to be traced.`,
      });
    }
    for (const line of board.focused_open_borrowings_and_shifts) {
      bullets.push({ kind: "borrowing", text: line });
    }
    for (const poly of board.polytomy_nodes) {
      bullets.push({
        kind: "polytomy",
        text: `Unresolved branching (polytomy) at ${poly} — subgrouping still open.`,
      });
    }
    for (const diag of board.focused_open_diagnostics) {
      bullets.push({ kind: "diagnostic", text: diag });
    }
    for (const tomb of board.focused_archived_clade_tombstones) {
      bullets.push({ kind: "ruled_out", text: `Ruled-out subgroup: ${tomb}` });
    }
    for (const revNote of board.reverted_history_notes) {
      bullets.push({ kind: "ruled_out", text: `Rollback note: ${revNote}` });
    }
    return bullets;
  }, [board]);

  const openPuzzleCount = useMemo(() => {
    if (!board) return 0;
    const rawCount =
      board.total_unresolved_donors +
      board.polytomy_nodes.length +
      board.focused_open_diagnostics.length;
    return rawCount > 0 ? rawCount : board.focused_open_borrowings_and_shifts.length;
  }, [board]);

  const focusSummary = useMemo(() => {
    const ids = board?.active_focus_node_ids ?? [];
    if (ids.length === 0) return "Root";
    if (ids.length <= 2) return ids.join(", ");
    return `${ids.slice(0, 2).join(", ")} +${ids.length - 2}`;
  }, [board?.active_focus_node_ids]);

  const focusedRuleEntries = useMemo(
    () => Object.entries(board?.focused_branch_rules ?? {}),
    [board?.focused_branch_rules],
  );

  const rawJson = useMemo(() => (board ? JSON.stringify(board, null, 2) : ""), [board]);
  const tokenEst = board?.board_token_estimate ?? 0;
  const nearCeiling = tokenEst >= 3200;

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

  return (
    <div
      data-testid="working-board-bar"
      className="shrink-0 border-b border-[var(--border)] bg-[var(--surface)]/95 text-xs"
    >
      {/* Single-line quiet sticky toggle bar */}
      <div className="flex items-center justify-between gap-2 px-3 py-1.5">
        <button
          type="button"
          onClick={onToggleOpen}
          aria-expanded={open}
          aria-controls="working-board-panel"
          className="flex min-w-0 flex-1 items-center gap-1.5 text-left text-[11.5px] text-[var(--fg-muted)] transition-colors hover:text-[var(--fg)]"
        >
          {open ? (
            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--accent-focus)]" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[var(--fg-subtle)]" aria-hidden="true" />
          )}
          <span className="shrink-0 font-semibold text-[var(--fg)]">Working Board</span>
          {board ? (
            <span className="min-w-0 truncate tabular-nums text-[var(--fg-muted)]">
              <span className="mx-1 text-[var(--border-strong)]">·</span>
              <span>Focusing on {focusSummary}</span>
              {protoNodes.length > 0 && (
                <>
                  <span className="mx-1 text-[var(--border-strong)]">·</span>
                  <span>
                    {completedProtoCount}/{protoNodes.length} proto-nodes
                  </span>
                </>
              )}
              <span className="mx-1 text-[var(--border-strong)]">·</span>
              <span className={openPuzzleCount > 0 ? "font-medium text-[var(--accent-attention)]" : ""}>
                {openPuzzleCount} open {openPuzzleCount === 1 ? "puzzle" : "puzzles"}
              </span>
            </span>
          ) : (
            <span className="truncate text-[var(--fg-subtle)]">
              · {loading ? "Loading…" : "Waiting for workspace state"}
            </span>
          )}
        </button>

        <div className="flex shrink-0 items-center gap-1">
          {open && onRefresh && (
            <button
              type="button"
              onClick={onRefresh}
              title="Refresh Working Board"
              aria-label="Refresh Working Board"
              className="rounded p-0.5 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
            >
              <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} />
            </button>
          )}
          <kbd
            title="Press B to fold or unfold Working Board"
            className="hidden rounded border border-[var(--border)] bg-[var(--bg)] px-1 py-px font-mono text-[9.5px] text-[var(--fg-subtle)] sm:inline"
          >
            B
          </kbd>
        </div>
      </div>

      {/* Smoothly Unfolded Scrollable Panel */}
      {open && (
        <div
          id="working-board-panel"
          className="max-h-[46vh] overflow-y-auto border-t border-[var(--border)] bg-[var(--bg)]/55 px-3 py-2.5"
        >
          {!board ? (
            <div className="py-4 text-center text-[11.5px] text-[var(--fg-muted)]">
              {loading ? "Loading live Working Board…" : "No Working Board available yet."}
            </div>
          ) : (
            <div className="space-y-3">
              {/* Sub-bar: [Overview | Raw Board] tabs + revision/budget pill */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div
                  className="inline-flex items-center rounded-md bg-[var(--surface-subtle)] p-0.5"
                  role="tablist"
                  aria-label="Working Board sections"
                >
                  <button
                    type="button"
                    role="tab"
                    aria-selected={tab === "overview"}
                    onClick={() => setTab("overview")}
                    className={`rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
                      tab === "overview"
                        ? "bg-[var(--surface)] text-[var(--fg)] shadow-xs"
                        : "text-[var(--fg-muted)] hover:text-[var(--fg)]"
                    }`}
                  >
                    Overview
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={tab === "raw"}
                    onClick={() => setTab("raw")}
                    className={`rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
                      tab === "raw"
                        ? "bg-[var(--surface)] text-[var(--fg)] shadow-xs"
                        : "text-[var(--fg-muted)] hover:text-[var(--fg)]"
                    }`}
                  >
                    Raw Board
                  </button>
                </div>

                <div className="flex items-center gap-1.5 text-[10.5px] tabular-nums text-[var(--fg-subtle)]">
                  <span>rev {board.rev}</span>
                  {tab === "raw" && (
                    <span
                      className={`rounded-full px-2 py-0.5 font-mono font-medium ${
                        nearCeiling
                          ? "bg-[var(--accent-attention-soft)] text-[var(--accent-attention)]"
                          : "bg-[var(--surface-subtle)] text-[var(--fg-muted)]"
                      }`}
                    >
                      {tokenEst.toLocaleString()} / {BOARD_TOKEN_CEILING.toLocaleString()} tok
                    </span>
                  )}
                </div>
              </div>

              {tab === "overview" ? (
                <div className="space-y-3">
                  {/* 1. Currently Working On */}
                  <section className="space-y-1.5">
                    <h3 className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                      Currently Working On
                    </h3>
                    <div className="flex flex-wrap gap-1.5">
                      {board.active_focus_node_ids.length > 0 ? (
                        board.active_focus_node_ids.map((nid) => (
                          <button
                            key={nid}
                            type="button"
                            onClick={() => onSelectEntity?.({ kind: "node", nodeId: nid })}
                            className="inline-flex items-center gap-1 rounded-full bg-[var(--accent-focus-soft)] px-2.5 py-0.5 font-mono text-[11px] font-medium text-[var(--accent-focus)] hover:opacity-85"
                          >
                            <span>★</span>
                            <span>{nid}</span>
                          </button>
                        ))
                      ) : (
                        <span className="text-[11px] text-[var(--fg-subtle)]">
                          Surveying full family tree
                        </span>
                      )}
                    </div>

                    {focusedRuleEntries.length > 0 && (
                      <div className="space-y-1.5 pt-0.5">
                        {focusedRuleEntries.map(([edgeKey, rules]) => {
                          const sep = edgeKey.includes("->")
                            ? "->"
                            : edgeKey.includes("→")
                              ? "→"
                              : null;
                          const parts = sep ? edgeKey.split(sep).map((s) => s.trim()) : null;
                          return (
                            <div
                              key={edgeKey}
                              className="rounded border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1.5"
                            >
                              <div className="flex items-center justify-between gap-2">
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
                                  className="inline-flex items-center gap-1 font-mono text-[11px] font-semibold text-[var(--fg)] hover:text-[var(--accent-focus)]"
                                >
                                  <GitBranch className="h-3 w-3 text-[var(--fg-subtle)]" />
                                  <span>{edgeKey.replace("->", " → ")}</span>
                                </button>
                                <span className="text-[10.5px] tabular-nums text-[var(--fg-subtle)]">
                                  {rules.length} {rules.length === 1 ? "sound change" : "sound changes"}
                                </span>
                              </div>
                              {rules.length > 0 ? (
                                <ul className="mt-1 space-y-0.5 pl-4 font-mono text-[11px] text-[var(--fg-muted)]">
                                  {rules.slice(0, 6).map((r, i) => (
                                    <li key={i} className="ipa-dsl break-words">
                                      {r}
                                    </li>
                                  ))}
                                  {rules.length > 6 && (
                                    <li className="text-[10.5px] italic text-[var(--fg-subtle)]">
                                      +{rules.length - 6} more rules on branch
                                    </li>
                                  )}
                                </ul>
                              ) : (
                                <p className="mt-0.5 text-[11px] text-[var(--fg-subtle)]">
                                  No sound changes committed yet.
                                </p>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </section>

                  {/* 2. Reconstruction Progress */}
                  {protoNodes.length > 0 && (
                    <section className="space-y-1.5">
                      <h3 className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                        Reconstruction Progress ({completedProtoCount}/{protoNodes.length} proto-nodes)
                      </h3>
                      <div className="space-y-1.5 rounded border border-[var(--border)] bg-[var(--surface)] p-2">
                        {protoNodes.map((node) => {
                          const pct =
                            node.proto_target_count > 0
                              ? Math.min(
                                  100,
                                  Math.round(
                                    (node.proto_draft_count / node.proto_target_count) * 100,
                                  ),
                                )
                              : node.proto_status === "finalized" || node.proto_status === "verified"
                                ? 100
                                : 0;
                          const statusLabel = friendlyProtoStatus(node.proto_status);
                          const fitLabel =
                            node.forward_fit_pct !== null && node.forward_fit_pct !== undefined
                              ? `${Math.round(node.forward_fit_pct)}% fit`
                              : null;

                          return (
                            <div key={node.node_id} className="space-y-1">
                              <div className="flex flex-wrap items-center justify-between gap-1.5 text-[11px]">
                                <button
                                  type="button"
                                  onClick={() =>
                                    onSelectEntity?.({ kind: "node", nodeId: node.node_id })
                                  }
                                  className="ipa-dsl font-medium text-[var(--fg)] hover:text-[var(--accent-focus)] hover:underline"
                                >
                                  {node.node_id}
                                </button>
                                <span className="tabular-nums text-[10.5px] text-[var(--fg-muted)]">
                                  {node.proto_draft_count}/{node.proto_target_count} forms ·{" "}
                                  <span className="font-medium text-[var(--fg)]">{statusLabel}</span>
                                  {node.rule_count > 0 && ` · ${node.rule_count} rules`}
                                  {fitLabel && ` · ${fitLabel}`}
                                </span>
                              </div>
                              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--surface-subtle)]">
                                <div
                                  className="h-full rounded-full transition-[width] duration-300"
                                  style={{
                                    width: `${pct}%`,
                                    backgroundColor: progressBarColor(node.proto_status),
                                  }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </section>
                  )}

                  {/* 3. Open Puzzles & Unresolved Items */}
                  <section className="space-y-1.5">
                    <h3 className="flex items-center gap-1 text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                      {openPuzzles.length > 0 && (
                        <AlertTriangle className="h-3 w-3 text-[var(--accent-attention)]" />
                      )}
                      <span>Open Puzzles &amp; Unresolved Items</span>
                    </h3>
                    {openPuzzles.length === 0 ? (
                      <p className="rounded border border-[var(--border)] bg-[var(--surface)] px-2.5 py-2 text-[11.5px] text-[var(--fg-muted)]">
                        No open puzzles, unresolved polytomies, or pending diagnostics.
                      </p>
                    ) : (
                      <ul className="space-y-1 rounded border border-[var(--border)] bg-[var(--surface)] px-3 py-2 text-[11.5px] text-[var(--fg-muted)] list-disc pl-6">
                        {openPuzzles.map((p, idx) => (
                          <li key={idx} className="break-words leading-relaxed">
                            {p.text}
                          </li>
                        ))}
                      </ul>
                    )}
                  </section>
                </div>
              ) : (
                /* Raw Board Technical Tab */
                <div className="space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--fg-muted)]">
                    <span>
                      Exact bounded model board state
                      {board.context_ceiling_tokens > 0 && (
                        <span className="ml-2 font-mono tabular-nums text-[var(--fg-subtle)]">
                          · Context {Math.round(board.context_tokens_used / 1000)}k /{" "}
                          {Math.round(board.context_ceiling_tokens / 1000)}k tok
                        </span>
                      )}
                    </span>
                    <button
                      type="button"
                      onClick={() => void handleCopyRaw()}
                      className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-0.5 text-[10.5px] text-[var(--fg-muted)] hover:text-[var(--fg)]"
                    >
                      {copied ? (
                        <Check className="h-3 w-3 text-[var(--accent-focus)]" />
                      ) : (
                        <Copy className="h-3 w-3" />
                      )}
                      <span>{copied ? "Copied" : "Copy JSON"}</span>
                    </button>
                  </div>
                  <pre className="ipa-msa max-h-60 overflow-auto whitespace-pre-wrap break-words rounded border border-[var(--border)] bg-[var(--surface)] p-2.5 text-[10.5px] leading-relaxed text-[var(--fg)]">
                    {rawJson}
                  </pre>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
