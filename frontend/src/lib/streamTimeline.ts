/**
 * Pure Cross-Turn Exploration Episode Folding & Stream Filter Engine (§4.1, §4.3).
 *
 * Folds consecutive read-only investigation tool calls — BOTH within one turn AND
 * across consecutive single-tool read-only turns (whenever no workspace mutation,
 * error, HITL event, compaction, or multi-sentence prose synthesis intervenes) —
 * into a single collapsible Exploration Episode.
 */

import { isMilestoneTool, isToolFoldable } from "@/lib/toolTemplates";
import type { StreamFilterMode } from "@/store/workbenchStore";
import type { UIStreamItem } from "@/types/api";

export type TimelineEntry =
  | {
      kind: "episode";
      id: string;
      items: UIStreamItem[];
    }
  | {
      kind: "model_turn";
      id: string;
      item: UIStreamItem;
    }
  | {
      kind: "tool";
      id: string;
      item: UIStreamItem;
    }
  | {
      kind: "compaction";
      id: string;
      item: UIStreamItem;
    }
  | {
      kind: "revert";
      id: string;
      item: UIStreamItem;
    }
  | {
      kind: "human_steering";
      id: string;
      item: UIStreamItem;
    }
  | {
      kind: "finalize";
      id: string;
      item: UIStreamItem;
    }
  | {
      kind: "ask_linguist";
      id: string;
      item: UIStreamItem;
    }
  | {
      kind: "system_notice";
      id: string;
      item: UIStreamItem;
    };

function isSubstantiveProse(text: string | null | undefined): boolean {
  if (!text) return false;
  const trimmed = text.trim();
  if (!trimmed) return false;
  // Multi-sentence or > 110 chars prose synthesis breaks an exploration episode (§4.3)
  if (trimmed.length > 110) return true;
  const sentences = trimmed.split(/[.!?]\s+/).filter((s) => s.trim().length > 0);
  return sentences.length >= 2;
}

function isFoldableReadOnlyTool(item: UIStreamItem): boolean {
  if (item.ok === false || item.error) return false;
  if (item.kind !== "tool_detail" && item.kind !== "tool_called") return false;
  if (!item.tool_name) return false;
  if (isMilestoneTool(item.tool_name)) return false;
  return isToolFoldable(item.tool_name, item.arguments);
}

function isRejectedFinalize(item: UIStreamItem): boolean {
  if (item.tool_name !== "finalize_reconstruction") return false;
  if (item.ok === false || Boolean(item.error)) return true;
  if (item.result && typeof item.result === "object" && !Array.isArray(item.result)) {
    const res = item.result as Record<string, unknown>;
    if (res.accepted === false || res.status === "rejected") return true;
  }
  if (item.payload_excerpt?.accepted === false) return true;
  return false;
}

/**
 * Deduplicate overlapping `tool_called` / `workspace_mutated` / `session_finalized`
 * against richer `tool_detail` entries by pre-indexing across the full stream so
 * events emitted before `tool_detail` are still cleanly coalesced.
 */
export function coalesceStreamItems(items: readonly UIStreamItem[]): UIStreamItem[] {
  const detailByCallId = new Set<string>();
  const detailByRevTool = new Set<string>();
  const acceptedFinalizeRevs = new Set<number>();

  for (const item of items) {
    if (item.kind === "tool_detail") {
      if (item.call_id) detailByCallId.add(item.call_id);
      if (item.tool_name) detailByRevTool.add(`${item.rev}::${item.tool_name}`);
      if (item.tool_name === "finalize_reconstruction" && !isRejectedFinalize(item)) {
        acceptedFinalizeRevs.add(item.rev);
      }
    }
  }

  const emittedFinalizeRevs = new Set<number>();
  const out: UIStreamItem[] = [];

  for (const item of items) {
    // Drop pure turn_started / board_snapshot noise from visible stream (turn_started drives live timer)
    if (item.kind === "turn_started" || item.kind === "board_snapshot") continue;

    // Prefer richer tool_detail over sparse workspace_event tool_called
    if (
      item.kind === "tool_called" &&
      ((item.call_id && detailByCallId.has(item.call_id)) ||
        (item.tool_name && detailByRevTool.has(`${item.rev}::${item.tool_name}`)))
    ) {
      continue;
    }

    // Drop duplicate workspace_mutated whenever a tool_detail exists at (rev, tool_name)
    if (
      item.kind === "workspace_mutated" &&
      item.tool_name &&
      detailByRevTool.has(`${item.rev}::${item.tool_name}`)
    ) {
      continue;
    }

    // Collapse multiple finalization signals (workspace_mutated + tool_detail + session_finalized) at same rev
    const isAcceptedFinalizeEvent =
      item.kind === "session_finalized" ||
      (item.tool_name === "finalize_reconstruction" && !isRejectedFinalize(item));

    if (isAcceptedFinalizeEvent) {
      if (item.kind === "session_finalized" && acceptedFinalizeRevs.has(item.rev)) {
        continue;
      }
      if (emittedFinalizeRevs.has(item.rev)) {
        continue;
      }
      emittedFinalizeRevs.add(item.rev);
    }

    out.push(item);
  }
  return out;
}

/**
 * Group stream items into renderable timeline entries with cross-turn Exploration Episode folding
 * and optional `[All | Milestones & Prose | HITL]` + subsession filtering (§4.1, §4.3).
 */
export function buildStreamTimeline(
  rawItems: readonly UIStreamItem[],
  options: {
    filter: StreamFilterMode;
    subsessionId?: string | null;
  },
): TimelineEntry[] {
  const scoped = options.subsessionId
    ? rawItems.filter(
        (item) =>
          item.subsession_id === options.subsessionId ||
          item.kind === "session_started" ||
          item.kind === "session_finalized",
      )
    : rawItems;

  const items = coalesceStreamItems(scoped);
  const rawEntries: TimelineEntry[] = [];
  let episodeBuffer: UIStreamItem[] = [];

  const flushEpisode = () => {
    if (episodeBuffer.length === 0) return;
    if (episodeBuffer.length >= 2) {
      rawEntries.push({
        kind: "episode",
        id: `ep:${episodeBuffer[0].item_id}:${episodeBuffer[episodeBuffer.length - 1].item_id}`,
        items: [...episodeBuffer],
      });
    } else {
      rawEntries.push({
        kind: "tool",
        id: episodeBuffer[0].item_id,
        item: episodeBuffer[0],
      });
    }
    episodeBuffer = [];
  };

  for (const item of items) {
    // Special lifecycle items always flush active exploration episodes
    if (
      item.kind === "compaction_triggered" ||
      item.kind === "compaction_completed" ||
      item.kind === "compaction_prespill_paused" ||
      item.tool_name === "compact_context"
    ) {
      flushEpisode();
      rawEntries.push({ kind: "compaction", id: item.item_id, item });
      continue;
    }

    if (item.tool_name === "revert_workspace") {
      flushEpisode();
      rawEntries.push({ kind: "revert", id: item.item_id, item });
      continue;
    }

    if (item.kind === "human_intervention_injected") {
      flushEpisode();
      rawEntries.push({ kind: "human_steering", id: item.item_id, item });
      continue;
    }

    if (item.kind === "ask_linguist_waiting" || item.tool_name === "ask_linguist") {
      flushEpisode();
      rawEntries.push({ kind: "ask_linguist", id: item.item_id, item });
      continue;
    }

    if (
      item.kind === "session_finalized" ||
      (item.tool_name === "finalize_reconstruction" && !isRejectedFinalize(item))
    ) {
      flushEpisode();
      rawEntries.push({ kind: "finalize", id: item.item_id, item });
      continue;
    }

    if (
      item.kind === "session_paused" ||
      item.kind === "session_resumed" ||
      item.kind === "provider_retry" ||
      item.kind === "session_started"
    ) {
      flushEpisode();
      rawEntries.push({ kind: "system_notice", id: item.item_id, item });
      continue;
    }

    // Foldable read-only tool call: accumulate across consecutive read-only turns!
    if (isFoldableReadOnlyTool(item)) {
      episodeBuffer.push(item);
      continue;
    }

    // Model turn: if it has NO substantive prose AND NO visible thought and only calls foldable tools,
    // allow the exploration episode to keep spanning across turns!
    if (item.kind === "model_turn") {
      const hasProse = isSubstantiveProse(item.assistant_text);
      const hasVisibleOrOpaqueThought = item.thinking_state !== "none";
      const allToolCallsFoldable =
        item.tool_calls.length > 0 &&
        item.tool_calls.every((tc) => {
          const name = typeof tc.name === "string" ? tc.name : "";
          const args =
            tc.arguments && typeof tc.arguments === "object"
              ? (tc.arguments as Record<string, unknown>)
              : null;
          return Boolean(name) && isToolFoldable(name, args) && !isMilestoneTool(name);
        });

      if (!hasProse && !hasVisibleOrOpaqueThought && allToolCallsFoldable && episodeBuffer.length > 0) {
        // Silent transitional read-only turn: stay inside current cross-turn episode
        continue;
      }

      if (hasProse || hasVisibleOrOpaqueThought || (item.assistant_text && item.assistant_text.trim())) {
        flushEpisode();
        rawEntries.push({ kind: "model_turn", id: item.item_id, item });
      }
      continue;
    }

    // Mutating tool or non-foldable tool
    flushEpisode();
    rawEntries.push({ kind: "tool", id: item.item_id, item });
  }

  flushEpisode();

  // Apply top stream filter bar: [All | Milestones & Prose | HITL]
  if (options.filter === "all") return rawEntries;

  if (options.filter === "milestones") {
    return rawEntries.filter((entry) => {
      if (entry.kind === "episode") return false;
      if (entry.kind === "model_turn") {
        return Boolean(entry.item.assistant_text?.trim());
      }
      if (entry.kind === "tool") {
        return Boolean(entry.item.tool_name && isMilestoneTool(entry.item.tool_name));
      }
      return (
        entry.kind === "revert" ||
        entry.kind === "finalize" ||
        entry.kind === "compaction" ||
        entry.kind === "ask_linguist" ||
        entry.kind === "human_steering"
      );
    });
  }

  // HITL filter
  return rawEntries.filter(
    (entry) =>
      entry.kind === "human_steering" ||
      entry.kind === "ask_linguist" ||
      entry.kind === "compaction" ||
      entry.kind === "system_notice",
  );
}
