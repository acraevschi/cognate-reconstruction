/**
 * Pure Cross-Turn Exploration Episode, Compaction Notebook Detection &
 * Antigravity-Clean Activity Folding Engine (§4.1, §4.3).
 *
 * - Detects `CompactionNotebook` JSON payloads even when emitted inside assistant prose
 *   turns and coalesces them with adjacent compaction lifecycle events into ONE quiet,
 *   collapsed chapter divider so raw notebook JSON NEVER dumps into the chat stream.
 * - In `clean` mode (default): folds ALL consecutive intermediate thinking (`visible` AND `opaque`)
 *   and read-only tool steps between prose paragraphs and milestones into ONE quiet, borderless
 *   collapsible summary line (`activity_group`).
 * - In `detailed` mode: preserves full turn-by-turn `T1`/`T2` markers, `ThinkingAccordion`s,
 *   cross-turn read-only `episode` folding, and boxed `rev N` milestone spine.
 */

import { isMilestoneTool, isToolFoldable } from "@/lib/toolTemplates";
import type { StreamFilterMode } from "@/store/workbenchStore";
import type { UIStreamItem } from "@/types/api";

export interface ParsedCompactionNotebook {
  rev: number | null;
  active_hypotheses_in_flight: string[];
  ruled_out_ideas: string[];
  open_concept_puzzles: string[];
  immediate_next_steps: string[];
  raw: Record<string, unknown>;
}

const COMPACTION_NOTEBOOK_KEYS = [
  "active_hypotheses_in_flight",
  "ruled_out_ideas",
  "open_concept_puzzles",
  "immediate_next_steps",
] as const;

function normalizeStringArray(val: unknown): string[] {
  if (!Array.isArray(val)) return [];
  return val
    .map((entry) => {
      if (typeof entry === "string") return entry.trim();
      if (entry && typeof entry === "object") {
        const obj = entry as Record<string, unknown>;
        const preferred =
          obj.summary ?? obj.description ?? obj.hypothesis ?? obj.text ?? obj.step;
        if (typeof preferred === "string" && preferred.trim()) return preferred.trim();
        return JSON.stringify(obj);
      }
      return entry === null || entry === undefined ? "" : String(entry).trim();
    })
    .filter((s) => s.length > 0);
}

function asNotebookRecord(obj: unknown): ParsedCompactionNotebook | null {
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return null;
  const rec = obj as Record<string, unknown>;
  let hits = 0;
  for (const key of COMPACTION_NOTEBOOK_KEYS) {
    if (key in rec && Array.isArray(rec[key])) {
      hits += 1;
    }
  }
  if (hits < 2) return null;
  return {
    rev: typeof rec.rev === "number" && Number.isFinite(rec.rev) ? rec.rev : null,
    active_hypotheses_in_flight: normalizeStringArray(rec.active_hypotheses_in_flight),
    ruled_out_ideas: normalizeStringArray(rec.ruled_out_ideas),
    open_concept_puzzles: normalizeStringArray(rec.open_concept_puzzles),
    immediate_next_steps: normalizeStringArray(rec.immediate_next_steps),
    raw: rec,
  };
}

/**
 * Parse a `CompactionNotebook` JSON payload from either a raw object or an
 * assistant text block (raw JSON, fenced ```json ... ``` block, or embedded JSON object).
 */
export function extractCompactionNotebook(
  input: unknown,
): ParsedCompactionNotebook | null {
  if (!input) return null;

  if (typeof input === "object" && !Array.isArray(input)) {
    const direct = asNotebookRecord(input);
    if (direct) return direct;
    const obj = input as Record<string, unknown>;
    if (obj.notebook) {
      const nested = extractCompactionNotebook(obj.notebook);
      if (nested) return nested;
    }
    if (obj.compaction_notebook) {
      const nested = extractCompactionNotebook(obj.compaction_notebook);
      if (nested) return nested;
    }
    return null;
  }

  if (typeof input !== "string") return null;
  const trimmed = input.trim();
  if (!trimmed) return null;

  // Quick pre-filter so normal linguistic prose avoids JSON.parse work
  let keyMatches = 0;
  for (const k of COMPACTION_NOTEBOOK_KEYS) {
    if (trimmed.includes(`"${k}"`)) keyMatches += 1;
  }
  if (keyMatches < 2) return null;

  const candidates: string[] = [];
  if (trimmed.startsWith("{") && trimmed.endsWith("}")) {
    candidates.push(trimmed);
  }
  const fenceRe = /```(?:json)?\s*(\{[\s\S]*?\})\s*```/gi;
  let match: RegExpExecArray | null;
  while ((match = fenceRe.exec(trimmed)) !== null) {
    if (match[1]) candidates.push(match[1].trim());
  }
  const firstBrace = trimmed.indexOf("{");
  const lastBrace = trimmed.lastIndexOf("}");
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    candidates.push(trimmed.slice(firstBrace, lastBrace + 1));
  }

  for (const rawCandidate of candidates) {
    try {
      const parsed = JSON.parse(rawCandidate);
      const nb = asNotebookRecord(parsed);
      if (nb) return nb;
    } catch {
      // try next candidate
    }
  }
  return null;
}

export function extractNotebookFromStreamItem(
  item: UIStreamItem,
): ParsedCompactionNotebook | null {
  return (
    extractCompactionNotebook(item.assistant_text) ??
    extractCompactionNotebook(item.payload_excerpt) ??
    extractCompactionNotebook(item.result) ??
    extractCompactionNotebook(item.summary)
  );
}

function isCompactionLifecycleItem(item: UIStreamItem): boolean {
  return (
    item.kind === "compaction_triggered" ||
    item.kind === "compaction_completed" ||
    item.kind === "compaction_prespill_paused" ||
    item.tool_name === "compact_context"
  );
}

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
      notebook?: ParsedCompactionNotebook | null;
      mergedItems?: UIStreamItem[];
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
 * Push a compaction entry onto `entries`, coalescing adjacent compaction events
 * (e.g., `compaction_triggered` + `model_turn` CompactionNotebook JSON + `compaction_completed`
 * + `compaction_prespill_paused`) into ONE unified quiet chapter divider!
 */
function pushOrMergeCompaction(
  entries: TimelineEntry[],
  item: UIStreamItem,
  notebook: ParsedCompactionNotebook | null,
): void {
  const prev = entries[entries.length - 1];
  if (prev && prev.kind === "compaction") {
    const mergedItems = prev.mergedItems ? [...prev.mergedItems, item] : [prev.item, item];
    // Prefer compaction_completed / prespill_paused as primary metadata item over raw model_turn
    const primaryItem =
      item.kind === "compaction_prespill_paused" ||
      (item.kind === "compaction_completed" && prev.item.kind !== "compaction_prespill_paused") ||
      (isCompactionLifecycleItem(item) && !isCompactionLifecycleItem(prev.item))
        ? item
        : prev.item;

    entries[entries.length - 1] = {
      kind: "compaction",
      id: prev.id,
      item: primaryItem,
      notebook: notebook ?? prev.notebook ?? null,
      mergedItems,
    };
    return;
  }

  entries.push({
    kind: "compaction",
    id: item.item_id,
    item,
    notebook,
    mergedItems: [item],
  });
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
    // Special lifecycle compaction events (coalesced into ONE chapter divider)
    if (isCompactionLifecycleItem(item)) {
      flushEpisode();
      pushOrMergeCompaction(rawEntries, item, extractNotebookFromStreamItem(item));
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

    // Model turn: intercept CompactionNotebook JSON payloads so they NEVER dump raw JSON!
    if (item.kind === "model_turn") {
      const parsedNotebook = extractCompactionNotebook(item.assistant_text);
      if (parsedNotebook) {
        flushEpisode();
        pushOrMergeCompaction(rawEntries, item, parsedNotebook);
        continue;
      }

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
 * Absorbs CompactionNotebook JSON turns seamlessly into a single collapsed chapter divider.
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

    // Special lifecycle compaction events (coalesced into ONE quiet divider)
    if (isCompactionLifecycleItem(item)) {
      flushActivity();
      pushOrMergeCompaction(entries, item, extractNotebookFromStreamItem(item));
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

    // Model turn: intercept CompactionNotebook JSON turns, fold intermediate thinking, emit prose
    if (item.kind === "model_turn") {
      const parsedNotebook = extractCompactionNotebook(item.assistant_text);
      if (parsedNotebook) {
        flushActivity();
        pushOrMergeCompaction(entries, item, parsedNotebook);
        continue;
      }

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
