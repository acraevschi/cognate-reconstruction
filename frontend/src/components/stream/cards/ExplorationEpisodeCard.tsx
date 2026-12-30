/**
 * Cross-Turn Exploration Episode Folding Card (§4.3).
 *
 * Folds consecutive read-only investigation calls (both within one turn AND
 * across consecutive single-tool read-only turns) into a single calm Radix accordion.
 */

import * as Accordion from "@radix-ui/react-accordion";
import { ChevronRight, Search } from "lucide-react";
import { getToolSpec } from "@/lib/toolTemplates";
import type { UIStreamItem } from "@/types/api";
import type { TreeFocusTarget, WorkbenchTab } from "@/types/workbench";
import { ToolCallCard } from "./ToolCallCard";

export interface ExplorationEpisodeCardProps {
  items: UIStreamItem[];
  onViewOnTree?: (target: TreeFocusTarget | { tab: WorkbenchTab; rev?: number }) => void;
  onOpenDiff?: (fromRev: number, toRev: number) => void;
  defaultOpen?: boolean;
}

export interface EpisodeSummary {
  targetNode: string | null;
  turnCount: number;
  checkCount: number;
  breakdown: string;
  totalDurationSeconds: number | null;
}

export function summarizeEpisode(items: UIStreamItem[]): EpisodeSummary {
  const nodeCounts = new Map<string, number>();
  const toolCounts = new Map<string, number>();
  const turns = new Set<number>();
  let durationSum = 0;
  let hasDuration = false;

  for (const item of items) {
    if (item.turn !== null && item.turn !== undefined) {
      turns.add(item.turn);
    }
    if (item.duration_seconds !== null && Number.isFinite(item.duration_seconds)) {
      durationSum += item.duration_seconds;
      hasDuration = true;
    }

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
    checkCount: items.length,
    breakdown: breakdownParts.join(", "),
    totalDurationSeconds: hasDuration ? durationSum : null,
  };
}

export function ExplorationEpisodeCard({
  items,
  onViewOnTree,
  onOpenDiff,
  defaultOpen = false,
}: ExplorationEpisodeCardProps) {
  if (items.length === 0) return null;

  const summary = summarizeEpisode(items);
  const titleParts: string[] = [
    summary.targetNode ? `Explored ${summary.targetNode}` : "Explored workspace",
  ];
  if (summary.turnCount > 1) {
    titleParts.push(`${summary.turnCount} turns`);
  }
  titleParts.push(
    `${summary.checkCount} ${summary.checkCount === 1 ? "check" : "checks"}`,
  );

  const durationText =
    summary.totalDurationSeconds !== null
      ? `${summary.totalDurationSeconds < 10 ? summary.totalDurationSeconds.toFixed(1) : Math.round(summary.totalDurationSeconds)}s`
      : null;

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
