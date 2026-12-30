/**
 * Pure Cross-Turn Exploration Episode & Antigravity-Clean Activity Folding Engine (§4.1, §4.3).
 *
 * - In `clean` mode (default): folds ALL consecutive intermediate thinking (`visible` AND `opaque`)
 *   and read-only tool steps between prose paragraphs and milestones into ONE quiet, borderless
 *   collapsible summary line (`activity_group`). Standalone opaque reasoning never renders as noisy
 *   turn-by-turn boxes.
 * - In `detailed` mode: preserves full turn-by-turn `T1`/`T2` markers, `ThinkingAccordion`s,
 *   cross-turn read-only `episode` folding, and boxed `rev N` milestone spine.
 */

import { isMilestoneTool, isToolFoldable } from "@/lib/toolTemplates";
import type { StreamFilterMode } from "@/store/workbenchStore";
import type { UIStreamItem } from "@/types/api";

export type ActivityStep =
  | { kind: "thought"; item: UIStreamItem }
  | { kind: "tool"; item: UIStreamItem };

export type TimelineEntry =
  | {
      kind: "activity_group";
      id: string;
      steps: ActivityStep[];
    }
  | {
      kind: "episode";
      id: string;
      items: UIStreamItem[];
    }
  | {
      kind: "model_turn";
      id: string;
      item: UIStreamItem;
      suppressThinking?: boolean;
      inlineOpaqueTokens?: number | null;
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
 * Returns true if the stream contains any human-in-the-loop items (ask_linguist or steering).
 */
export function hasHitlTimelineItems(rawItems: readonly UIStreamItem[]): boolean {
  return rawItems.some(
    (item) =>
      item.kind === "human_intervention_injected" ||
      item.kind === "ask_linguist_waiting" ||
      item.tool_name === "ask_linguist",
  );
}

/**
 * Group stream items into renderable timeline entries supporting:
 * - `clean`: Antigravity-style unified folding of consecutive thoughts + read-only tool steps
 * - `detailed`: full turn-by-turn transcript with cross-turn exploration episodes
 * - `hitl`: human steering, ask_linguist, compaction & pause notices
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

  if (options.filter === "clean") {
    return buildCleanTimeline(items);
  }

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

  if (options.filter === "detailed") return rawEntries;

  // HITL filter
  return rawEntries.filter(
    (entry) =>
      entry.kind === "human_steering" ||
      entry.kind === "ask_linguist" ||
      entry.kind === "compaction" ||
      (entry.kind === "system_notice" && entry.item.kind !== "session_started"),
  );
}

/**
 * Antigravity-Clean Timeline Builder:
 * Folds ALL consecutive intermediate thinking (both visible & opaque) and read-only tool steps
 * between prose paragraphs and milestones into ONE quiet borderless `activity_group`.
 */
function buildCleanTimeline(items: readonly UIStreamItem[]): TimelineEntry[] {
  const entries: TimelineEntry[] = [];
  let activityBuffer: ActivityStep[] = [];

  const flushActivity = () => {
    if (activityBuffer.length === 0) return;
    const firstId = activityBuffer[0].item.item_id;
    const lastId = activityBuffer[activityBuffer.length - 1].item.item_id;
    entries.push({
      kind: "activity_group",
      id: `act:${firstId}:${lastId}`,
      steps: [...activityBuffer],
    });
    activityBuffer = [];
  };

  for (const item of items) {
    // Skip noisy `session_started` boilerplate row in Clean mode (shown in Detailed mode)
    if (item.kind === "session_started") {
      continue;
    }

    // Special lifecycle items always flush active activity groups
    if (
      item.kind === "compaction_triggered" ||
      item.kind === "compaction_completed" ||
      item.kind === "compaction_prespill_paused" ||
      item.tool_name === "compact_context"
    ) {
      flushActivity();
      entries.push({ kind: "compaction", id: item.item_id, item });
      continue;
    }

    if (item.tool_name === "revert_workspace") {
      flushActivity();
      entries.push({ kind: "revert", id: item.item_id, item });
      continue;
    }

    if (item.kind === "human_intervention_injected") {
      flushActivity();
      entries.push({ kind: "human_steering", id: item.item_id, item });
      continue;
    }

    if (item.kind === "ask_linguist_waiting" || item.tool_name === "ask_linguist") {
      flushActivity();
      entries.push({ kind: "ask_linguist", id: item.item_id, item });
      continue;
    }

    if (
      item.kind === "session_finalized" ||
      (item.tool_name === "finalize_reconstruction" && !isRejectedFinalize(item))
    ) {
      flushActivity();
      entries.push({ kind: "finalize", id: item.item_id, item });
      continue;
    }

    if (
      item.kind === "session_paused" ||
      item.kind === "session_resumed" ||
      item.kind === "provider_retry"
    ) {
      flushActivity();
      entries.push({ kind: "system_notice", id: item.item_id, item });
      continue;
    }

    // Foldable read-only tool call: accumulate into unified activity group
    if (isFoldableReadOnlyTool(item)) {
      activityBuffer.push({ kind: "tool", item });
      continue;
    }

    // Model turn: fold intermediate thinking seamlessly; emit prose cleanly
    if (item.kind === "model_turn") {
      const hasText = Boolean(item.assistant_text?.trim());
      const hasThinking = item.thinking_state !== "none";

      if (!hasText) {
        if (hasThinking) {
          activityBuffer.push({ kind: "thought", item });
        }
        continue;
      }

      // Has prose text:
      if (hasThinking) {
        if (activityBuffer.length > 0 || item.thinking_state === "visible") {
          activityBuffer.push({ kind: "thought", item });
          flushActivity();
          entries.push({
            kind: "model_turn",
            id: item.item_id,
            item,
            suppressThinking: true,
          });
        } else {
          // Standalone opaque thought immediately before prose with no preceding steps:
          // never render a noisy box — attach quietly inline or omit noise
          entries.push({
            kind: "model_turn",
            id: item.item_id,
            item,
            suppressThinking: true,
            inlineOpaqueTokens: item.thinking_tokens,
          });
        }
      } else {
        flushActivity();
        entries.push({
          kind: "model_turn",
          id: item.item_id,
          item,
          suppressThinking: true,
        });
      }
      continue;
    }

    // Milestone, error, or mutating tool breaks the activity group
    flushActivity();
    entries.push({ kind: "tool", id: item.item_id, item });
  }

  flushActivity();
  return entries;
}
