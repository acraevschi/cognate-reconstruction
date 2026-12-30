/**
 * Tool Call Card with Milestone `rev N` Spine & Expandable Detail (§4.3).
 */

import * as Accordion from "@radix-ui/react-accordion";
import {
  Activity,
  AlignLeft,
  ArrowLeftRight,
  ArrowUpRight,
  BookOpen,
  CheckCircle2,
  ChevronRight,
  Database,
  Eye,
  FileCheck2,
  GitBranch,
  GitCompare,
  GitMerge,
  Layers,
  MessageSquare,
  RotateCcw,
  Scissors,
  Search,
  Sparkles,
  Wrench,
  XCircle,
} from "lucide-react";
import { ToolDetailView } from "@/components/stream/primitives";
import {
  extractToolDeepLink,
  formatToolOneLineSummary,
  getToolSpec,
  isMilestoneTool,
  type ToolPrimitive,
} from "@/lib/toolTemplates";
import type { UIStreamItem } from "@/types/api";
import type { TreeFocusTarget, WorkbenchTab } from "@/types/workbench";

export interface ToolCallCardProps {
  item: UIStreamItem;
  onViewOnTree?: (target: TreeFocusTarget | { tab: WorkbenchTab; rev?: number }) => void;
  onOpenDiff?: (fromRev: number, toRev: number) => void;
  defaultExpanded?: boolean;
  compact?: boolean;
  variant?: "clean" | "detailed";
  nested?: boolean;
}

function getToolIcon(toolName: string, primitive: ToolPrimitive | undefined) {
  switch (toolName) {
    case "propose_clade":
    case "commit_macro_triage":
      return GitMerge;
    case "dissolve_clade":
    case "move_subclade":
    case "reroot_tree":
      return GitBranch;
    case "revert_workspace":
    case "revert_orthography_emendation":
      return RotateCcw;
    case "edit_branch_rules":
      return Layers;
    case "mark_borrowing":
    case "check_loan_stratum":
      return ArrowLeftRight;
    case "segment_morphemes":
    case "apply_morpheme_pattern":
    case "remove_morpheme_pattern":
      return Scissors;
    case "realign":
    case "get_alignments":
      return AlignLeft;
    case "read_working_board":
    case "query_workspace_ledger":
      return Database;
    case "read_lexicon_slice":
    case "inspect_paradigms":
      return BookOpen;
    case "set_board_focus":
      return Eye;
    case "finalize_reconstruction":
      return FileCheck2;
    case "ask_linguist":
      return MessageSquare;
    case "commit_node_proto_lexicon":
      return CheckCircle2;
    case "emend_form_orthography":
    case "revise_promoted_proto_form":
      return Sparkles;
    default:
      break;
  }

  switch (primitive) {
    case "DRV":
      return Activity;
    case "MSA":
      return AlignLeft;
    case "TPL":
      return GitBranch;
    case "RUL":
      return Layers;
    case "LEX":
      return BookOpen;
    case "KV":
      return Search;
    default:
      return Wrench;
  }
}

function formatDuration(seconds: number | null): string | null {
  if (seconds === null || !Number.isFinite(seconds)) return null;
  if (seconds < 1) return `${Math.round(seconds * 1000)}ms`;
  return `${seconds.toFixed(1)}s`;
}

export function ToolCallCard({
  item,
  onViewOnTree,
  onOpenDiff,
  defaultExpanded = false,
  compact = false,
  variant = "detailed",
  nested = false,
}: ToolCallCardProps) {
  const toolName = item.tool_name ?? "tool";
  const spec = getToolSpec(toolName);
  const milestone = isMilestoneTool(toolName);
  const isError = item.ok === false || Boolean(item.error);
  const Icon = isError ? XCircle : getToolIcon(toolName, spec?.primitive);

  const summary = formatToolOneLineSummary(
    toolName,
    item.arguments,
    item.result,
    item.summary,
  );
  const deepLink = extractToolDeepLink(toolName, item.arguments, item.result, item.rev);
  const durationLabel = formatDuration(item.duration_seconds);

  const isRevert = toolName === "revert_workspace";
  const prevRev = isRevert && item.rev > 0 ? item.rev - 1 : null;

  const isBorrowing = toolName === "mark_borrowing";
  const isAsk = toolName === "ask_linguist";

  // Antigravity-Clean borderless rendering (zero outer card box, quiet inline rev, hover-revealed ↗)
  if (variant === "clean") {
    return (
      <div
        className={`${nested || compact ? "" : "deferred-stream-item"} ${
          isError && !nested ? "border-l-2 border-[var(--error)] pl-2.5" : ""
        }`}
        data-tool-name={toolName}
        data-milestone={milestone ? "true" : "false"}
      >
        <Accordion.Root
          type="single"
          collapsible
          defaultValue={defaultExpanded ? "detail" : undefined}
          className="border-0 bg-transparent"
        >
          <Accordion.Item value="detail" className="border-0">
            <div className="group/row flex items-center gap-1 rounded px-1 py-0.5 transition-colors hover:bg-[var(--surface-subtle)]/50">
              <Accordion.Header className="m-0 min-w-0 flex-1">
                <Accordion.Trigger className="group flex w-full min-w-0 items-center gap-2 py-0.5 text-left">
                  {!nested && (
                    <Icon
                      className={`h-3.5 w-3.5 shrink-0 stroke-[1.7] ${
                        isError
                          ? "text-[var(--error)]"
                          : isAsk
                            ? "text-[var(--accent-human)]"
                            : isBorrowing
                              ? "text-[var(--accent-contact)]"
                              : milestone
                                ? "text-[var(--accent-focus)]"
                                : "text-[var(--fg-subtle)]"
                      }`}
                      aria-hidden="true"
                    />
                  )}
                  <span
                    className={`min-w-0 truncate ${
                      nested
                        ? "text-[12px] text-[var(--fg-muted)] group-hover:text-[var(--fg)]"
                        : isError
                          ? "text-[12.5px] font-medium text-[var(--error)]"
                          : milestone
                            ? "text-[12.5px] font-medium text-[var(--fg)]"
                            : "text-[12px] text-[var(--fg-muted)] group-hover:text-[var(--fg)]"
                    }`}
                    title={summary}
                  >
                    {summary}
                  </span>
                  {milestone && !nested && (
                    <span
                      className="shrink-0 font-mono text-[10.5px] tabular-nums text-[var(--fg-subtle)]"
                      title={`Workspace revision ${item.rev}`}
                    >
                      rev {item.rev}
                    </span>
                  )}
                  {durationLabel && nested && (
                    <span className="shrink-0 font-mono text-[10px] tabular-nums text-[var(--fg-subtle)]">
                      {durationLabel}
                    </span>
                  )}
                  <ChevronRight
                    className="h-3 w-3 shrink-0 stroke-[1.75] text-[var(--fg-subtle)] opacity-60 transition-transform duration-150 group-hover:opacity-100 group-data-[state=open]:rotate-90"
                    aria-hidden="true"
                  />
                </Accordion.Trigger>
              </Accordion.Header>

              {isRevert && prevRev !== null && onOpenDiff && (
                <button
                  type="button"
                  onClick={() => onOpenDiff(prevRev, item.rev)}
                  title={`Diff rev ${prevRev} → ${item.rev}`}
                  className="inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-[var(--fg-muted)] opacity-0 transition-opacity hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)] group-hover/row:opacity-100 focus-visible:opacity-100"
                >
                  <GitCompare className="h-3 w-3" />
                  <span>
                    {prevRev}→{item.rev}
                  </span>
                </button>
              )}

              {milestone && deepLink && onViewOnTree && (
                <button
                  type="button"
                  onClick={() => onViewOnTree(deepLink)}
                  title="View on tree"
                  aria-label="View on tree"
                  className="inline-flex shrink-0 items-center justify-center rounded p-1 text-[var(--accent-focus)] opacity-0 transition-opacity hover:bg-[var(--accent-focus-soft)] group-hover/row:opacity-100 focus-visible:opacity-100"
                >
                  <ArrowUpRight className="h-3.5 w-3.5" />
                </button>
              )}
            </div>

            <Accordion.Content className="mt-1 mb-1.5 ml-4 overflow-hidden rounded-md border border-[var(--border)]/75 bg-[var(--surface)]">
              <ToolDetailView
                toolName={toolName}
                args={item.arguments}
                result={item.result}
                error={item.error}
                ok={item.ok}
                truncated={item.truncated}
                originalBytes={item.original_bytes}
              />
            </Accordion.Content>
          </Accordion.Item>
        </Accordion.Root>
      </div>
    );
  }

  const accentBorder = isError
    ? "border-[var(--error)]/45"
    : isAsk
      ? "border-[var(--accent-human)]/45"
      : isBorrowing
        ? "border-[var(--accent-contact)]/40"
        : milestone
          ? "border-[var(--border-strong)]"
          : "border-[var(--border)]";

  return (
    <div
      className={`flex items-stretch gap-2 ${compact ? "" : "deferred-stream-item"}`}
      data-tool-name={toolName}
      data-milestone={milestone ? "true" : "false"}
    >
      {/* Left-margin Milestone `rev N` Spine */}
      {!compact && (
        <div className="flex w-[54px] shrink-0 justify-end pt-1.5">
          {milestone ? (
            <span
              className="inline-flex h-5 items-center rounded border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-1.5 font-mono text-[10.5px] font-semibold tabular-nums text-[var(--fg)]"
              title={`Workspace revision ${item.rev}`}
            >
              rev {item.rev}
            </span>
          ) : (
            <span className="h-5 w-1" aria-hidden="true" />
          )}
        </div>
      )}

      {/* Card Body */}
      <div className="min-w-0 flex-1">
        <Accordion.Root
          type="single"
          collapsible
          defaultValue={defaultExpanded ? "detail" : undefined}
          className={`overflow-hidden rounded-md border bg-[var(--surface)] ${accentBorder}`}
        >
          <Accordion.Item value="detail" className="border-0">
            <div className="flex items-center gap-1 pr-2">
              <Accordion.Header className="m-0 min-w-0 flex-1">
                <Accordion.Trigger className="group flex w-full min-w-0 items-center gap-2 px-2.5 py-1.5 text-left transition-colors hover:bg-[var(--surface-subtle)]">
                  <Icon
                    className={`h-3.5 w-3.5 shrink-0 stroke-[1.75] ${
                      isError
                        ? "text-[var(--error)]"
                        : isAsk
                          ? "text-[var(--accent-human)]"
                          : isBorrowing
                            ? "text-[var(--accent-contact)]"
                            : milestone
                              ? "text-[var(--fg)]"
                              : "text-[var(--fg-muted)]"
                    }`}
                    aria-hidden="true"
                  />
                  <span
                    className={`min-w-0 flex-1 truncate text-[12px] ${
                      milestone
                        ? "font-medium text-[var(--fg)]"
                        : "font-normal text-[var(--fg-muted)]"
                    }`}
                    title={summary}
                  >
                    {summary}
                  </span>
                  {durationLabel && (
                    <span className="shrink-0 font-mono text-[10.5px] tabular-nums text-[var(--fg-subtle)]">
                      {durationLabel}
                    </span>
                  )}
                  <ChevronRight
                    className="h-3.5 w-3.5 shrink-0 stroke-[1.75] text-[var(--fg-subtle)] transition-transform duration-150 group-data-[state=open]:rotate-90"
                    aria-hidden="true"
                  />
                </Accordion.Trigger>
              </Accordion.Header>

              {/* Inline quick actions */}
              {isRevert && prevRev !== null && onOpenDiff && (
                <button
                  type="button"
                  onClick={() => onOpenDiff(prevRev, item.rev)}
                  className="inline-flex shrink-0 items-center gap-1 rounded border border-[var(--border)] bg-[var(--bg)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
                >
                  <GitCompare className="h-3 w-3" />
                  <span>
                    Diff {prevRev}→{item.rev}
                  </span>
                </button>
              )}

              {milestone && deepLink && onViewOnTree && (
                <button
                  type="button"
                  onClick={() => onViewOnTree(deepLink)}
                  className="inline-flex shrink-0 items-center gap-1 rounded border border-[var(--border)] bg-[var(--bg)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--accent-focus)] hover:bg-[var(--accent-focus-soft)]"
                >
                  <span>View on tree</span>
                  <ArrowUpRight className="h-3 w-3" />
                </button>
              )}
            </div>

            <Accordion.Content>
              <ToolDetailView
                toolName={toolName}
                args={item.arguments}
                result={item.result}
                error={item.error}
                ok={item.ok}
                truncated={item.truncated}
                originalBytes={item.original_bytes}
              />
            </Accordion.Content>
          </Accordion.Item>
        </Accordion.Root>
      </div>
    </div>
  );
}
