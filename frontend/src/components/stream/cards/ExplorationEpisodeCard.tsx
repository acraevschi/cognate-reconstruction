/**
 * Cross-Turn Exploration Episode & Antigravity-Clean Activity Group (§4.3).
 *
 * - `variant="clean"` (default in Clean stream mode):
 *   Renders ONE quiet, borderless collapsible summary line modeled directly on Antigravity's UI
 *   (e.g. `Thought & explored Proto_ASP · 6 steps ⌄`), ZERO outer box border!
 *   Expanding reveals clean borderless indented rows with subtle `>` chevrons.
 * - `variant="detailed"`:
 *   Bordered episode card aligned to the `54px` Milestone Spine for Detailed inspection mode.
 */

import * as Accordion from "@radix-ui/react-accordion";
import { ChevronDown, ChevronRight, Search } from "lucide-react";
import type { ActivityStep } from "@/lib/streamTimeline";
import { getToolSpec } from "@/lib/toolTemplates";
import type { UIStreamItem } from "@/types/api";
import type { TreeFocusTarget, WorkbenchTab } from "@/types/workbench";
import { ToolCallCard } from "./ToolCallCard";

export interface ExplorationEpisodeCardProps {
  items: UIStreamItem[];
  steps?: ActivityStep[];
  variant?: "clean" | "detailed";
  onViewOnTree?: (target: TreeFocusTarget | { tab: WorkbenchTab; rev?: number }) => void;
  onOpenDiff?: (fromRev: number, toRev: number) => void;
  defaultOpen?: boolean;
}

export interface EpisodeSummary {
  targetNode: string | null;
  turnCount: number;
  checkCount: number;
  thoughtCount: number;
  visibleThoughtCount: number;
  opaqueTokensTotal: number;
  breakdown: string;
  totalDurationSeconds: number | null;
}

function formatDurationShort(seconds: number | null): string | null {
  if (seconds === null || !Number.isFinite(seconds) || seconds <= 0) return null;
  if (seconds < 60) {
    return seconds < 10 ? `${seconds.toFixed(1)}s` : `${Math.round(seconds)}s`;
  }
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  return secs > 0 ? `${mins}m ${secs}s` : `${mins}m`;
}

function firstLinePreview(text: string | null | undefined, maxLen = 88): string {
  if (!text) return "";
  const line =
    text
      .split(/\r?\n/)
      .map((l) => l.trim())
      .find((l) => l.length > 0) ?? "";
  if (line.length <= maxLen) return line;
  return `${line.slice(0, maxLen - 1)}…`;
}

export function summarizeEpisode(
  items: UIStreamItem[],
  steps?: ActivityStep[],
): EpisodeSummary {
  const effectiveSteps: ActivityStep[] =
    steps ?? items.map((item) => ({ kind: "tool" as const, item }));

  const nodeCounts = new Map<string, number>();
  const toolCounts = new Map<string, number>();
  const turns = new Set<number>();
  let durationSum = 0;
  let hasDuration = false;
  let checkCount = 0;
  let thoughtCount = 0;
  let visibleThoughtCount = 0;
  let opaqueTokensTotal = 0;

  for (const step of effectiveSteps) {
    const item = step.item;
    if (item.turn !== null && item.turn !== undefined) {
      turns.add(item.turn);
    }
    if (item.duration_seconds !== null && Number.isFinite(item.duration_seconds)) {
      durationSum += item.duration_seconds;
      hasDuration = true;
    }

    if (step.kind === "thought") {
      thoughtCount += 1;
      if (item.thinking_state === "visible") {
        visibleThoughtCount += 1;
      } else if (item.thinking_tokens && item.thinking_tokens > 0) {
        opaqueTokensTotal += item.thinking_tokens;
      }
      continue;
    }

    checkCount += 1;
    const args = item.arguments ?? {};
    const node =
      (typeof args.node_id === "string" && args.node_id) ||
      (typeof args.parent_id === "string" && args.parent_id) ||
      (typeof args.language_id === "string" && args.language_id) ||
      (typeof args.taxon_id === "string" && args.taxon_id) ||
      null;
    if (node) {
      nodeCounts.set(node, (nodeCounts.get(node) ?? 0) + 1);
    }

    const toolName = item.tool_name ?? "check";
    const shortLabel = getToolSpec(toolName)?.shortLabel ?? toolName.replaceAll("_", " ");
    toolCounts.set(shortLabel, (toolCounts.get(shortLabel) ?? 0) + 1);
  }

  let targetNode: string | null = null;
  let bestCount = 0;
  for (const [node, count] of nodeCounts.entries()) {
    if (count > bestCount) {
      targetNode = node;
      bestCount = count;
    }
  }

  const breakdownParts = [...toolCounts.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4)
    .map(([label, count]) => (count > 1 ? `${count} ${label}s` : label));

  if (toolCounts.size > 4) {
    breakdownParts.push(`+${toolCounts.size - 4} more`);
  }

  return {
    targetNode,
    turnCount: turns.size,
    checkCount,
    thoughtCount,
    visibleThoughtCount,
    opaqueTokensTotal,
    breakdown: breakdownParts.join(", "),
    totalDurationSeconds: hasDuration ? durationSum : null,
  };
}

export function ExplorationEpisodeCard({
  items,
  steps,
  variant = "detailed",
  onViewOnTree,
  onOpenDiff,
  defaultOpen = false,
}: ExplorationEpisodeCardProps) {
  const effectiveSteps: ActivityStep[] =
    steps ?? items.map((item) => ({ kind: "tool" as const, item }));

  if (effectiveSteps.length === 0) return null;

  const summary = summarizeEpisode(items, effectiveSteps);
  const durationText = formatDurationShort(summary.totalDurationSeconds);

  // Antigravity-Clean borderless collapsible summary line (Screenshot 2 benchmark!)
  if (variant === "clean") {
    const hasExpandableContent = summary.checkCount > 0 || summary.visibleThoughtCount > 0;

    // Pure opaque-reasoning group with zero tools and zero visible thoughts:
    // render a whisper-quiet borderless muted text line (no button, no chevron, no box).
    if (!hasExpandableContent) {
      const tokLabel =
        summary.opaqueTokensTotal > 0
          ? `Reasoned · ${summary.opaqueTokensTotal.toLocaleString()} tok`
          : "Reasoned";
      return (
        <div
          className="deferred-stream-item py-0.5 text-[12px] text-[var(--fg-subtle)]"
          data-activity-group="opaque-only"
        >
          <span className="tabular-nums">{tokLabel}</span>
          {durationText && <span className="ml-1.5 tabular-nums opacity-75">· {durationText}</span>}
        </div>
      );
    }

    const totalSteps = effectiveSteps.length;
    const stepWord = totalSteps === 1 ? "step" : "steps";
    let cleanTitle: string;
    if (summary.checkCount > 0 && summary.thoughtCount > 0) {
      cleanTitle = `Thought & explored ${summary.targetNode ?? "workspace"} · ${totalSteps} ${stepWord}`;
    } else if (summary.checkCount > 0) {
      cleanTitle = `Explored ${summary.targetNode ?? "workspace"} · ${summary.checkCount} ${
        summary.checkCount === 1 ? "step" : "steps"
      }`;
    } else {
      const thoughtLabel =
        summary.visibleThoughtCount > 1
          ? `Thought (${summary.visibleThoughtCount} turns)`
          : "Thought";
      cleanTitle = durationText ? `${thoughtLabel} · ${durationText}` : thoughtLabel;
    }

    return (
      <div className="deferred-stream-item min-w-0 max-w-full" data-activity-group="clean">
        <Accordion.Root
          type="single"
          collapsible
          defaultValue={defaultOpen ? "activity" : undefined}
          className="min-w-0 max-w-full border-0 bg-transparent"
        >
          <Accordion.Item value="activity" className="min-w-0 max-w-full border-0">
            <Accordion.Header className="m-0 min-w-0">
              <Accordion.Trigger className="group inline-flex max-w-full items-center gap-1.5 py-0.5 text-left text-[12.5px] text-[var(--fg-muted)] transition-colors hover:text-[var(--fg)]">
                <span className="truncate">{cleanTitle}</span>
                {summary.checkCount > 0 && durationText && (
                  <span className="shrink-0 tabular-nums text-[11.5px] text-[var(--fg-subtle)]">
                    · {durationText}
                  </span>
                )}
                <ChevronDown
                  className="h-3.5 w-3.5 shrink-0 stroke-[1.7] text-[var(--fg-subtle)] -rotate-90 transition-transform duration-150 group-data-[state=open]:rotate-0"
                  aria-hidden="true"
                />
              </Accordion.Trigger>
            </Accordion.Header>

            <Accordion.Content className="mt-1 ml-1.5 min-w-0 max-w-full space-y-0.5 overflow-hidden border-l border-[var(--border)]/60 pl-2.5 sm:pl-3">
              {effectiveSteps.map((step, idx) => {
                if (step.kind === "thought") {
                  const it = step.item;
                  if (it.thinking_state === "opaque") {
                    const tokLabel =
                      it.thinking_tokens && it.thinking_tokens > 0
                        ? `Reasoned · ${it.thinking_tokens.toLocaleString()} tok`
                        : "Reasoned (signature)";
                    return (
                      <div
                        key={`th:${it.item_id}:${idx}`}
                        className="px-1 py-0.5 text-[11.5px] tabular-nums text-[var(--fg-subtle)]"
                        data-thinking-state="opaque"
                      >
                        {tokLabel}
                      </div>
                    );
                  }

                  const preview = (
                    it.thinking_preview?.trim() || firstLinePreview(it.thinking_text)
                  ).replace(/\s+/g, " ");
                  const dur = formatDurationShort(it.duration_seconds);
                  const meta = ["Thought", dur].filter(Boolean).join(" · ");

                  return (
                    <Accordion.Root
                      key={`th:${it.item_id}:${idx}`}
                      type="single"
                      collapsible
                      className="border-0 bg-transparent"
                    >
                      <Accordion.Item value="t" className="border-0">
                        <Accordion.Header className="m-0">
                          <Accordion.Trigger className="group flex w-full min-w-0 items-center gap-1.5 rounded px-1 py-0.5 text-left text-[12px] text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)]/50 hover:text-[var(--fg)]">
                            <span className="shrink-0">{meta}</span>
                            {preview && (
                              <span className="min-w-0 truncate italic text-[var(--fg-subtle)]">
                                — {preview}
                              </span>
                            )}
                            <ChevronRight
                              className="h-3 w-3 shrink-0 text-[var(--fg-subtle)] transition-transform duration-150 group-data-[state=open]:rotate-90"
                              aria-hidden="true"
                            />
                          </Accordion.Trigger>
                        </Accordion.Header>
                        <Accordion.Content className="my-1 ml-2 max-h-72 overflow-y-auto whitespace-pre-wrap break-words rounded border border-[var(--border)]/60 bg-[var(--surface)] px-2.5 py-2 text-[12px] leading-relaxed text-[var(--fg-muted)]">
                          {it.thinking_text?.trim() || preview || "No additional reasoning recorded."}
                        </Accordion.Content>
                      </Accordion.Item>
                    </Accordion.Root>
                  );
                }

                return (
                  <ToolCallCard
                    key={`tl:${step.item.item_id}:${idx}`}
                    item={step.item}
                    variant="clean"
                    compact
                    nested
                    onViewOnTree={onViewOnTree}
                    onOpenDiff={onOpenDiff}
                  />
                );
              })}
            </Accordion.Content>
          </Accordion.Item>
        </Accordion.Root>
      </div>
    );
  }

  // Detailed Mode: classic bordered episode accordion aligned to Milestone Spine
  const titleParts: string[] = [
    summary.targetNode ? `Explored ${summary.targetNode}` : "Explored workspace",
  ];
  if (summary.turnCount > 1) {
    titleParts.push(`${summary.turnCount} turns`);
  }
  titleParts.push(
    `${summary.checkCount} ${summary.checkCount === 1 ? "check" : "checks"}`,
  );

  return (
    <div className="deferred-stream-item flex items-stretch gap-2">
      {/* Spacer matching Milestone Spine width */}
      <div className="w-[54px] shrink-0" aria-hidden="true" />

      <div className="min-w-0 flex-1">
        <Accordion.Root
          type="single"
          collapsible
          defaultValue={defaultOpen ? "episode" : undefined}
          className="overflow-hidden rounded-md border border-[var(--border)] bg-[var(--surface)]"
        >
          <Accordion.Item value="episode" className="border-0">
            <Accordion.Header className="m-0">
              <Accordion.Trigger className="group flex w-full min-w-0 items-center gap-2 px-2.5 py-1.5 text-left text-[11.5px] text-[var(--fg-muted)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]">
                <Search
                  className="h-3.5 w-3.5 shrink-0 stroke-[1.75] text-[var(--fg-subtle)]"
                  aria-hidden="true"
                />
                <span className="shrink-0 font-medium text-[var(--fg-muted)]">
                  {titleParts.join(" · ")}
                </span>
                {summary.breakdown && (
                  <span className="min-w-0 flex-1 truncate text-[var(--fg-subtle)]">
                    ({summary.breakdown})
                  </span>
                )}
                {durationText && (
                  <span className="shrink-0 font-mono text-[10.5px] tabular-nums text-[var(--fg-subtle)]">
                    {durationText}
                  </span>
                )}
                <ChevronRight
                  className="h-3.5 w-3.5 shrink-0 stroke-[1.75] text-[var(--fg-subtle)] transition-transform duration-150 group-data-[state=open]:rotate-90"
                  aria-hidden="true"
                />
              </Accordion.Trigger>
            </Accordion.Header>
            <Accordion.Content className="space-y-1.5 border-t border-[var(--border)] bg-[var(--bg)] p-2">
              {items.map((item) => (
                <ToolCallCard
                  key={item.item_id}
                  item={item}
                  compact
                  onViewOnTree={onViewOnTree}
                  onOpenDiff={onOpenDiff}
                />
              ))}
            </Accordion.Content>
          </Accordion.Item>
        </Accordion.Root>
      </div>
    </div>
  );
}
