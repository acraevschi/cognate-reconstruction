import { beforeEach, describe, expect, it } from "vitest";
import { shouldAcceptPopoutMessage } from "@/lib/broadcastSync";
import { buildAll40ToolFixtureItems, FIXTURE_SNAPSHOT_REV0 } from "@/lib/fixtures";
import { parseSseFrames } from "@/lib/sseClient";
import { buildStreamTimeline } from "@/lib/streamTimeline";
import {
  formatToolOneLineSummary,
  isMilestoneTool,
  TOOL_REGISTRY,
} from "@/lib/toolTemplates";
import { useWorkbenchStore } from "@/store/workbenchStore";
import type { UIStreamItem } from "@/types/api";

function makeToolItem(overrides: Partial<UIStreamItem>): UIStreamItem {
  return {
    item_id: overrides.item_id ?? "it-1",
    source: "ui_trace",
    timestamp_utc: "2026-12-30T10:00:00Z",
    stage: "single",
    subsession_id: null,
    turn: 1,
    rev: 0,
    event_id: 1,
    kind: "tool_detail",
    tool_name: "read_working_board",
    summary: "",
    payload_excerpt: {},
    board: null,
    model_id: null,
    provider_id: null,
    finish_reason: null,
    duration_seconds: 0.3,
    assistant_text: null,
    thinking_state: "none",
    thinking_text: null,
    thinking_tokens: null,
    thinking_preview: null,
    tool_calls: [],
    usage: null,
    call_id: null,
    ok: true,
    arguments: {},
    result: {},
    error: null,
    truncated: false,
    original_bytes: null,
    ...overrides,
  };
}

describe("40 Declarative Tool Templates (§4.3)", () => {
  it("registers all 40 blind-workspace tools with non-empty formatted summaries", () => {
    const names = Object.keys(TOOL_REGISTRY);
    expect(names).toHaveLength(40);

    const fixtureItems = buildAll40ToolFixtureItems();
    expect(fixtureItems).toHaveLength(40);

    for (const item of fixtureItems) {
      const summary = formatToolOneLineSummary(
        item.tool_name!,
        item.arguments,
        item.result,
        item.summary,
      );
      expect(summary.length).toBeGreaterThan(4);
    }

    expect(isMilestoneTool("propose_clade")).toBe(true);
    expect(isMilestoneTool("edit_branch_rules")).toBe(true);
    expect(isMilestoneTool("revert_workspace")).toBe(true);
    expect(isMilestoneTool("set_board_focus")).toBe(false);
    expect(isMilestoneTool("get_alignments")).toBe(false);
  });
});

describe("Cross-turn Exploration Episode folding & Stream Filtering (§4.1, §4.3)", () => {
  it("folds consecutive read-only investigation calls across turns and breaks on milestone mutations", () => {
    const items: UIStreamItem[] = [
      makeToolItem({ item_id: "t1", turn: 1, tool_name: "survey_node_dossier", arguments: { node_id: "N01" } }),
      makeToolItem({
        item_id: "m2",
        turn: 2,
        kind: "model_turn",
        tool_name: null,
        assistant_text: null,
        thinking_state: "none",
        tool_calls: [{ name: "get_alignments", arguments: { node_id: "N01" } }],
      }),
      makeToolItem({ item_id: "t2", turn: 2, tool_name: "get_alignments", arguments: { node_id: "N01" } }),
      makeToolItem({ item_id: "t3", turn: 3, tool_name: "test_sound_law", arguments: { node_id: "N01", dsl: "p > f" } }),
      makeToolItem({ item_id: "mut4", turn: 4, rev: 1, tool_name: "propose_clade", arguments: { proposed_node_id: "N02", children: ["L01", "L02"] } }),
    ];

    const all = buildStreamTimeline(items, { filter: "all" });
    expect(all).toHaveLength(2);
    expect(all[0].kind).toBe("episode");
    if (all[0].kind === "episode") {
      expect(all[0].items).toHaveLength(3);
    }
    expect(all[1].kind).toBe("tool");

    const milestonesOnly = buildStreamTimeline(items, { filter: "milestones" });
    expect(milestonesOnly).toHaveLength(1);
    expect(milestonesOnly[0].kind).toBe("tool");
  });

  it("coalesces workspace_mutated + tool_detail + session_finalized into one Finalize card and keeps rejected finalize as tool", () => {
    const items: UIStreamItem[] = [
      // Rejected finalize_reconstruction at rev 37 -> must remain kind: "tool"
      makeToolItem({
        item_id: "fin-37-mut",
        kind: "workspace_mutated",
        rev: 37,
        tool_name: "finalize_reconstruction",
      }),
      makeToolItem({
        item_id: "fin-37-detail",
        kind: "tool_detail",
        rev: 37,
        tool_name: "finalize_reconstruction",
        result: { accepted: false, reason: "Missing root proto forms" },
      }),
      // Accepted finalize at rev 40 with workspace_mutated BEFORE tool_detail + session_finalized
      makeToolItem({
        item_id: "fin-40-mut",
        kind: "workspace_mutated",
        rev: 40,
        tool_name: "finalize_reconstruction",
      }),
      makeToolItem({
        item_id: "fin-40-detail",
        kind: "tool_detail",
        rev: 40,
        tool_name: "finalize_reconstruction",
        result: { accepted: true, newick: "(L01,L02)Root;" },
      }),
      makeToolItem({
        item_id: "fin-40-evt",
        kind: "session_finalized",
        rev: 40,
        tool_name: null,
      }),
    ];

    const timeline = buildStreamTimeline(items, { filter: "all" });
    const finalizeCards = timeline.filter((e) => e.kind === "finalize");
    const toolCards = timeline.filter((e) => e.kind === "tool");
    expect(finalizeCards).toHaveLength(1);
    expect(finalizeCards[0].kind === "finalize" && finalizeCards[0].item.rev).toBe(40);
    expect(toolCards).toHaveLength(1);
    expect(toolCards[0].kind === "tool" && toolCards[0].item.rev).toBe(37);
  });
});

describe("Idempotent Store Reducer, SSE framing & BroadcastChannel Echo Immunity (§3.2, §7.2)", () => {
  beforeEach(() => {
    useWorkbenchStore.getState().selectRun("test-run");
  });

  it("deduplicates stream items strictly by item_id and tracks hydrated vs liveBoardRev separately", () => {
    const store = useWorkbenchStore.getState();
    const item = makeToolItem({ item_id: "evt-42", rev: 5, kind: "workspace_mutated", tool_name: "propose_clade" });
    store.applyStreamItem(item, "we:100|ut:0|rq:0|ck:0");
    store.applyStreamItem(item, "we:100|ut:0|rq:0|ck:0");

    expect(useWorkbenchStore.getState().streamItems).toHaveLength(1);
    expect(useWorkbenchStore.getState().liveBoardRev).toBe(5);

    store.applySnapshotResponse(
      {
        snapshot: FIXTURE_SNAPSHOT_REV0,
        watermark: {
          rev: 0,
          stage: "single",
          subsession_id: null,
          hydrated_up_to_offset: "we:100",
          synthesized_rev0: true,
          latest_available_rev: 0,
          live_board_rev: 5,
        },
        rev_meta: null,
        available_revs: [0],
      },
      { setAsView: true },
    );

    expect(useWorkbenchStore.getState().hydratedSnapshotRev).toBe(0);
    expect(useWorkbenchStore.getState().liveBoardRev).toBe(5);
  });

  it("parses chunked composite-cursor SSE frames without dropping remainders", () => {
    const chunk1 = 'id: we:120|ut:0|rq:0|ck:1\nevent: heartbeat\ndata: {"timestamp_utc":"2026-12-30T10:00:00Z"}\n\nid: we:240';
    const res1 = parseSseFrames(chunk1);
    expect(res1.messages).toHaveLength(1);
    expect(res1.messages[0].id).toBe("we:120|ut:0|rq:0|ck:1");
    expect(res1.messages[0].event).toBe("heartbeat");
    expect(res1.remainder).toBe("id: we:240");

    const res2 = parseSseFrames(`${res1.remainder}\nevent: liveness\ndata: {"status":"live"}\n\n`);
    expect(res2.messages).toHaveLength(1);
    expect(res2.messages[0].id).toBe("we:240");
    expect(res2.remainder).toBe("");
  });

  it("drops BroadcastChannel messages from its own originatorWindowId (echo immunity)", () => {
    expect(
      shouldAcceptPopoutMessage(
        { type: "HELLO", originatorWindowId: "win_A", ts: 1 },
        "win_A",
      ),
    ).toBe(false);
    expect(
      shouldAcceptPopoutMessage(
        { type: "HELLO", originatorWindowId: "win_B", ts: 1 },
        "win_A",
      ),
    ).toBe(true);
  });
});
