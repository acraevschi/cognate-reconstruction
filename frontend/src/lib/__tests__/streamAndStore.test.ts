import { beforeEach, describe, expect, it } from "vitest";
import { shouldAcceptPopoutMessage } from "@/lib/broadcastSync";
import { buildAll40ToolFixtureItems, FIXTURE_SNAPSHOT_REV0 } from "@/lib/fixtures";
import { parseSseFrames } from "@/lib/sseClient";
import {
  buildStreamTimeline,
  extractCompactionNotebook,
  hasHitlTimelineItems,
} from "@/lib/streamTimeline";
import { TOOL_GUIDE, TOOL_GUIDE_CATEGORIES } from "@/lib/toolGuide";
import {
  formatToolOneLineSummary,
  isMilestoneTool,
  TOOL_REGISTRY,
} from "@/lib/toolTemplates";
import {
  isLivenessEffectivelyEqual,
  useWorkbenchStore,
} from "@/store/workbenchStore";
import type { RunLivenessInfo, UIStreamItem } from "@/types/api";
import type { WorkingBoard } from "@/types/workspace";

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

  it("documents all 40 workspace tools in plain-English TOOL_GUIDE across the 7 linguist categories", () => {
    const registryNames = Object.keys(TOOL_REGISTRY).sort();
    const guideNames = Object.keys(TOOL_GUIDE).sort();
    expect(guideNames).toHaveLength(40);
    expect(guideNames).toEqual(registryNames);

    const validCategories = new Set<string>(TOOL_GUIDE_CATEGORIES);
    for (const name of guideNames) {
      const entry = TOOL_GUIDE[name];
      expect(entry.title.trim().length).toBeGreaterThan(3);
      expect(validCategories.has(entry.category)).toBe(true);
      expect(entry.explanation.trim().length).toBeGreaterThan(15);
      expect(entry.howToRead.trim().length).toBeGreaterThan(10);
    }
  });
});

describe("CompactionNotebook JSON detection & coalescing", () => {
  it("detects raw and fenced CompactionNotebook JSON in assistant turns and coalesces into ONE compaction divider", () => {
    const notebookJson = JSON.stringify({
      rev: 12,
      active_hypotheses_in_flight: [
        "Proto_East shares *p > f lenition",
        "Checking *t palatalization in L03",
        "Comparing vowel harmony triggers",
      ],
      ruled_out_ideas: ["Rejected (L01, L06) grouping due to 9 conflicts"],
      open_concept_puzzles: ["WATER in L04", "SUN in L06"],
      immediate_next_steps: ["Verify Proto_East forward cascade"],
    });

    const parsed = extractCompactionNotebook(`\`\`\`json\n${notebookJson}\n\`\`\``);
    expect(parsed).not.toBeNull();
    expect(parsed!.active_hypotheses_in_flight).toHaveLength(3);
    expect(parsed!.open_concept_puzzles).toHaveLength(2);

    const items: UIStreamItem[] = [
      makeToolItem({
        item_id: "c-trig",
        kind: "compaction_triggered",
        tool_name: null,
        rev: 12,
        payload_excerpt: { tokens_before: 185000 },
      }),
      makeToolItem({
        item_id: "c-turn",
        kind: "model_turn",
        tool_name: null,
        rev: 12,
        assistant_text: notebookJson,
      }),
      makeToolItem({
        item_id: "c-done",
        kind: "compaction_completed",
        tool_name: null,
        rev: 12,
        payload_excerpt: { tokens_after: 14000 },
      }),
    ];

    for (const mode of ["clean", "detailed"] as const) {
      const timeline = buildStreamTimeline(items, { filter: mode });
      expect(timeline).toHaveLength(1);
      expect(timeline[0].kind).toBe("compaction");
      if (timeline[0].kind === "compaction") {
        expect(timeline[0].notebook?.active_hypotheses_in_flight).toHaveLength(3);
        expect(timeline[0].notebook?.open_concept_puzzles).toHaveLength(2);
        expect(timeline[0].mergedItems).toHaveLength(3);
      }
    }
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

    const detailed = buildStreamTimeline(items, { filter: "detailed" });
    expect(detailed).toHaveLength(2);
    expect(detailed[0].kind).toBe("episode");
    if (detailed[0].kind === "episode") {
      expect(detailed[0].items).toHaveLength(3);
    }
    expect(detailed[1].kind).toBe("tool");

    const clean = buildStreamTimeline(items, { filter: "clean" });
    expect(clean).toHaveLength(2);
    expect(clean[0].kind).toBe("activity_group");
    if (clean[0].kind === "activity_group") {
      expect(clean[0].steps).toHaveLength(3);
    }
    expect(clean[1].kind).toBe("tool");
  });

  it("folds consecutive visible + opaque thinking and read-only tools into ONE activity_group in Clean mode", () => {
    const items: UIStreamItem[] = [
      makeToolItem({ item_id: "start", kind: "session_started", tool_name: null, summary: "Started run" }),
      makeToolItem({
        item_id: "m1",
        turn: 1,
        kind: "model_turn",
        tool_name: null,
        thinking_state: "opaque",
        thinking_tokens: 53,
        assistant_text: "Starting flat polytomy survey.",
      }),
      makeToolItem({ item_id: "t1", turn: 1, tool_name: "survey_node_dossier", arguments: { node_id: "Proto_ASP" } }),
      makeToolItem({
        item_id: "m2",
        turn: 2,
        kind: "model_turn",
        tool_name: null,
        thinking_state: "opaque",
        thinking_tokens: 472,
        assistant_text: null,
      }),
      makeToolItem({ item_id: "t2", turn: 2, tool_name: "polarize", arguments: { node_id: "Proto_ASP" } }),
      makeToolItem({
        item_id: "m3",
        turn: 3,
        kind: "model_turn",
        tool_name: null,
        thinking_state: "visible",
        thinking_text: "Proto_ASP shows clean shared innovations.",
        assistant_text: "Proposing Proto_ASP now.",
      }),
      makeToolItem({
        item_id: "mut1",
        turn: 3,
        rev: 1,
        tool_name: "propose_clade",
        arguments: { proposed_node_id: "Proto_ASP", children: ["L04", "L05"] },
      }),
    ];

    expect(hasHitlTimelineItems(items)).toBe(false);

    const clean = buildStreamTimeline(items, { filter: "clean" });
    // session_started omitted; m1 prose -> 1 unified activity_group (t1 + m2 opaque + t2 + m3 visible) -> m3 prose -> propose_clade
    expect(clean.map((e) => e.kind)).toEqual([
      "model_turn",
      "activity_group",
      "model_turn",
      "tool",
    ]);
    if (clean[1].kind === "activity_group") {
      expect(clean[1].steps).toHaveLength(4);
      expect(clean[1].steps.map((s) => s.kind)).toEqual(["tool", "thought", "tool", "thought"]);
    }
    if (clean[0].kind === "model_turn") {
      expect(clean[0].suppressThinking).toBe(true);
    }

    // Adding an ask_linguist item enables HITL pill & filter
    const withHitl = [
      ...items,
      makeToolItem({ item_id: "ask1", kind: "ask_linguist_waiting", tool_name: "ask_linguist" }),
    ];
    expect(hasHitlTimelineItems(withHitl)).toBe(true);
    const hitlOnly = buildStreamTimeline(withHitl, { filter: "hitl" });
    expect(hitlOnly).toHaveLength(1);
    expect(hitlOnly[0].kind).toBe("ask_linguist");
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

    const timeline = buildStreamTimeline(items, { filter: "detailed" });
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

  it("guards applyLivenessUpdate against unchanged frames (0 re-renders) and hydrates WorkingBoard cleanly", () => {
    const baseLiveness: RunLivenessInfo = {
      status: "finalized",
      pid: null,
      pid_alive: false,
      last_activity_utc: "2026-12-30T10:00:00Z",
      seconds_since_activity: 12.1,
      has_ui_trace: true,
      has_checkpoint: true,
      has_workspace_events: true,
      has_request_journal: true,
      is_legacy_fixed_tree: false,
      inbox_path: null,
      inbox_size_bytes: 0,
      checkpoint_inbox_offset: 0,
      inbox_unacknowledged: false,
      active_turn_started_utc: null,
      active_model_id: "claude-sonnet-4-5",
      last_error: null,
      stderr_tail: null,
      exit_code: 0,
    };

    useWorkbenchStore.getState().applyLivenessUpdate(baseLiveness);

    let notifications = 0;
    const unsub = useWorkbenchStore.subscribe(() => {
      notifications += 1;
    });

    // Volatile seconds_since_activity ticking must cause ZERO store notifications
    useWorkbenchStore.getState().applyLivenessUpdate({
      ...baseLiveness,
      seconds_since_activity: 15.8,
    });
    expect(isLivenessEffectivelyEqual(baseLiveness, { ...baseLiveness, seconds_since_activity: 99 })).toBe(true);
    expect(notifications).toBe(0);

    // Meaningful change (crash + last_error) notifies immediately
    useWorkbenchStore.getState().applyLivenessUpdate({
      ...baseLiveness,
      status: "crashed",
      last_error: "provider request failed: authentication_configuration",
      exit_code: 1,
    });
    expect(notifications).toBe(1);
    expect(useWorkbenchStore.getState().liveness?.status).toBe("crashed");
    expect(useWorkbenchStore.getState().liveness?.last_error).toContain("authentication_configuration");

    // Defaults: Bottom inspector closed & WorkingBoard drawer hidden
    expect(useWorkbenchStore.getState().selectedEntity).toBeNull();
    expect(useWorkbenchStore.getState().boardDrawerOpen).toBe(false);

    // WorkingBoard updates cleanly and skips duplicate no-ops
    const sampleBoard: WorkingBoard = {
      rev: 3,
      dataset_id: "SYNTH_TEST",
      topology_ascii: "Root(Proto_ASP(L04,L05),L01)",
      polytomy_nodes: [],
      node_rollups: [],
      total_archived_clades: 0,
      total_unresolved_donors: 0,
      active_focus_node_ids: ["Proto_ASP"],
      focused_branch_rules: { "Root->Proto_ASP": ["R1: p > f / #_"] },
      focused_open_borrowings_and_shifts: [],
      focused_repairs_summary: [],
      focused_open_diagnostics: [],
      focused_archived_clade_tombstones: [],
      reverted_history_notes: [],
      overflow_hints: [],
      board_token_estimate: 1420,
      context_tokens_used: 48000,
      context_ceiling_tokens: 300000,
      soft_compaction_watermark_tokens: 210000,
      hard_reserve_watermark_tokens: 270000,
      compaction_count: 0,
    };

    const prevNotif = notifications;
    useWorkbenchStore.getState().applyBoardResponse({
      run_id: "test-run",
      stage: "single",
      subsession_id: null,
      rev: 3,
      source: "workspace_event",
      board: sampleBoard,
    });
    expect(notifications).toBe(prevNotif + 1);
    expect(useWorkbenchStore.getState().latestBoard?.rev).toBe(3);

    // Identical board update causes 0 additional notifications
    useWorkbenchStore.getState().applyBoardResponse({
      run_id: "test-run",
      stage: "single",
      subsession_id: null,
      rev: 3,
      source: "workspace_event",
      board: { ...sampleBoard },
    });
    expect(notifications).toBe(prevNotif + 1);

    // can_resume_checkpoint change is detected by isLivenessEffectivelyEqual
    const crashedWithResume: RunLivenessInfo = {
      ...baseLiveness,
      status: "crashed",
      last_error: "KeyError",
      stderr_tail: "Traceback...",
      exit_code: 1,
      can_resume_checkpoint: true,
    };
    expect(
      isLivenessEffectivelyEqual(
        { ...crashedWithResume, can_resume_checkpoint: false },
        crashedWithResume,
      ),
    ).toBe(false);
    useWorkbenchStore.getState().applyLivenessUpdate(crashedWithResume);
    expect(useWorkbenchStore.getState().liveness?.can_resume_checkpoint).toBe(true);

    // markCheckpointResumed clears stale crash state & transitions cleanly back to live
    useWorkbenchStore.getState().markCheckpointResumed({
      run_id: "test-run",
      run_dir: "/tmp/test-run",
      pid: 7777,
      resumed_from_rev: 5,
      command_preview: ["python", "-m", "cognate_reconstruction", "--resume"],
      status: "live",
    });
    const resumedState = useWorkbenchStore.getState();
    expect(resumedState.liveness?.status).toBe("live");
    expect(resumedState.liveness?.pid).toBe(7777);
    expect(resumedState.liveness?.pid_alive).toBe(true);
    expect(resumedState.liveness?.can_resume_checkpoint).toBe(false);
    expect(resumedState.liveness?.last_error).toBeNull();
    expect(resumedState.liveness?.stderr_tail).toBeNull();
    expect(resumedState.liveness?.exit_code).toBeNull();
    expect(resumedState.activeTurnStartedUtc).not.toBeNull();
    expect(resumedState.latestRev).toBe(5);
    unsub();
  });
});
