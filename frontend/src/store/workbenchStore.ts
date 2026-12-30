/**
 * Idempotent Zustand Workbench Store (§3.2, §4, §5, §7.2).
 *
 * - Deduplicates stream items strictly by `item_id`.
 * - Separates `hydratedSnapshotRev` from `liveBoardRev` so mid-turn external runs never break.
 * - Caches snapshots per `(stage, subsessionId, rev)`.
 * - Persists browser-local workbench preferences (outside tree/ & inspectors/ to obey §5.6!).
 * - Auto-collapses the Run Sidebar when a run is opened (§2.4).
 */

import { create } from "zustand";
import type {
  CheckpointHydratedEventDTO,
  HierarchicalStage,
  HierarchicalSummaryDTO,
  PendingAskLinguistDTO,
  QueuedInterventionDTO,
  ResumeCheckpointResponse,
  RevisionDiffResponse,
  RevisionMetaDTO,
  RunDetailResponse,
  RunLivenessInfo,
  RunStatus,
  RunSummaryDTO,
  RunUsageSummary,
  SnapshotResponse,
  UIStreamItem,
  UsageUpdateEventDTO,
  WordlistResponse,
  WorkingBoardResponse,
} from "@/types/api";
import type { SseConnectionState } from "@/lib/sseClient";
import type {
  SelectedEntity,
  TreeWorkbenchPreferences,
  WorkbenchTab,
} from "@/types/workbench";
import type {
  InputForm,
  LexemeParadigm,
  NodeBoardRollup,
  TaxonSpec,
  WorkingBoard,
  WorkspaceSnapshot,
} from "@/types/workspace";

export type StreamFilterMode = "clean" | "detailed" | "hitl";

/**
 * Structural equality helper for RunLivenessInfo ignoring volatile `seconds_since_activity`
 * so unchanged SSE liveness frames cause ZERO React re-renders.
 */
export function isLivenessEffectivelyEqual(
  a: RunLivenessInfo | null | undefined,
  b: RunLivenessInfo | null | undefined,
): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.status === b.status &&
    a.pid === b.pid &&
    a.pid_alive === b.pid_alive &&
    a.last_activity_utc === b.last_activity_utc &&
    a.has_ui_trace === b.has_ui_trace &&
    a.has_checkpoint === b.has_checkpoint &&
    a.has_workspace_events === b.has_workspace_events &&
    a.has_request_journal === b.has_request_journal &&
    a.is_legacy_fixed_tree === b.is_legacy_fixed_tree &&
    a.inbox_path === b.inbox_path &&
    a.inbox_size_bytes === b.inbox_size_bytes &&
    a.checkpoint_inbox_offset === b.checkpoint_inbox_offset &&
    a.inbox_unacknowledged === b.inbox_unacknowledged &&
    a.active_turn_started_utc === b.active_turn_started_utc &&
    a.active_model_id === b.active_model_id &&
    (a.last_error ?? null) === (b.last_error ?? null) &&
    (a.stderr_tail ?? null) === (b.stderr_tail ?? null) &&
    (a.exit_code ?? null) === (b.exit_code ?? null) &&
    Boolean(a.can_resume_checkpoint) === Boolean(b.can_resume_checkpoint)
  );
}

function isUsageEffectivelyEqual(
  a: RunUsageSummary | null | undefined,
  b: RunUsageSummary | null | undefined,
): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.provider_turn_count === b.provider_turn_count &&
    a.input_tokens === b.input_tokens &&
    a.cached_input_tokens === b.cached_input_tokens &&
    a.output_tokens === b.output_tokens &&
    a.reasoning_output_tokens === b.reasoning_output_tokens &&
    a.total_tokens === b.total_tokens &&
    a.cost_usd === b.cost_usd &&
    a.elapsed_seconds === b.elapsed_seconds &&
    a.context_tokens_used === b.context_tokens_used &&
    a.context_ceiling_tokens === b.context_ceiling_tokens &&
    a.soft_compaction_watermark_tokens === b.soft_compaction_watermark_tokens &&
    a.hard_reserve_watermark_tokens === b.hard_reserve_watermark_tokens &&
    a.compaction_count === b.compaction_count
  );
}

function isStreamItemEffectivelyEqual(a: UIStreamItem, b: UIStreamItem): boolean {
  return (
    a.item_id === b.item_id &&
    a.kind === b.kind &&
    a.rev === b.rev &&
    a.turn === b.turn &&
    a.summary === b.summary &&
    a.ok === b.ok &&
    a.assistant_text === b.assistant_text &&
    a.thinking_text === b.thinking_text &&
    a.thinking_tokens === b.thinking_tokens &&
    a.timestamp_utc === b.timestamp_utc &&
    (a.board?.rev ?? null) === (b.board?.rev ?? null) &&
    (a.board?.board_token_estimate ?? null) === (b.board?.board_token_estimate ?? null)
  );
}

const PREFS_STORAGE_KEY = "cognate-ui:workbench-prefs";

const DEFAULT_PREFS: TreeWorkbenchPreferences = {
  ruleDisplayMode: "ticks",
  contactDisplayMode: "markers",
  showClearedInherited: false,
  skipFocusOnlyRevs: true,
  publicationLightExport: true,
};

function loadStoredPrefs(): TreeWorkbenchPreferences {
  try {
    const raw = localStorage.getItem(PREFS_STORAGE_KEY);
    if (!raw) return DEFAULT_PREFS;
    return { ...DEFAULT_PREFS, ...(JSON.parse(raw) as Partial<TreeWorkbenchPreferences>) };
  } catch {
    return DEFAULT_PREFS;
  }
}

function saveStoredPrefs(prefs: TreeWorkbenchPreferences): void {
  try {
    localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // ignore
  }
}

export function snapshotCacheKey(
  stage: HierarchicalStage,
  subsessionId: string | null,
  rev: number,
): string {
  return `${stage}::${subsessionId ?? ""}::${rev}`;
}

export interface WorkbenchState {
  /* Discovery & Navigation */
  runs: RunSummaryDTO[];
  runsDir: string;
  activeRunId: string | null;
  sidebarOpen: boolean;

  /* Active Run Detail & Liveness */
  runDetail: RunDetailResponse | null;
  liveness: RunLivenessInfo | null;
  usage: RunUsageSummary | null;
  hierarchical: HierarchicalSummaryDTO | null;
  activeStage: HierarchicalStage;
  activeSubsessionId: string | null;
  pendingAskLinguist: PendingAskLinguistDTO | null;
  queuedInterventions: QueuedInterventionDTO[];
  deliveredInterventions: QueuedInterventionDTO[];
  availableArtifacts: string[];
  substanceAudit: Record<string, unknown> | null;

  /* Wordlist lookups */
  formsById: Record<string, InputForm>;
  taxaById: Record<string, TaxonSpec>;
  paradigms: LexemeParadigm[];
  includeParadigms: boolean;

  /* Dual Revision & Snapshot Watermarks (§7.2) */
  latestRev: number;
  viewRev: number;
  hydratedSnapshotRev: number | null;
  liveBoardRev: number | null;
  isLiveLocked: boolean;
  availableRevs: number[];
  revisions: RevisionMetaDTO[];
  snapshotsByKey: Record<string, WorkspaceSnapshot>;
  latestBoard: WorkingBoard | null;
  nodeRollups: Record<string, NodeBoardRollup>;

  /* Stream State (idempotent by item_id) */
  streamItems: UIStreamItem[];
  streamItemIds: Record<string, number>;
  streamCursor: string;
  streamFilter: StreamFilterMode;
  streamSubsessionFilter: string | null;
  highlightedEventId: number | null;
  activeTurnStartedUtc: string | null;
  activeModelId: string | null;
  providerRetryBanner: string | null;
  connectionState: SseConnectionState;
  hydratedFromFallback: boolean;

  /* Workbench UI & Pop-out State */
  activeTab: WorkbenchTab;
  selectedEntity: SelectedEntity | null;
  boardDrawerOpen: boolean;
  activeDiff: RevisionDiffResponse | null;
  diffLoading: boolean;
  composerDraft: string;
  preferences: TreeWorkbenchPreferences;
  isPoppedOut: boolean;
  staleNotice: { message: string; targetRev?: number } | null;
  loadingRun: boolean;
  errorBanner: string | null;

  /* Actions */
  setRuns: (runs: RunSummaryDTO[], runsDir: string) => void;
  setSidebarOpen: (open: boolean) => void;
  selectRun: (runId: string | null) => void;
  hydrateRunDetail: (detail: RunDetailResponse) => void;
  hydrateWordlist: (wl: WordlistResponse) => void;
  hydrateHistory: (items: UIStreamItem[], cursor: string, fromFallback: boolean) => void;
  applySnapshotResponse: (
    resp: SnapshotResponse,
    opts?: { setAsView?: boolean; stage?: HierarchicalStage; subsessionId?: string | null },
  ) => void;
  applyStreamItem: (item: UIStreamItem, cursor?: string) => void;
  applyBoardResponse: (resp: WorkingBoardResponse) => void;
  applyCheckpointHydrated: (evt: CheckpointHydratedEventDTO, cursor?: string) => void;
  applyUsageUpdate: (evt: UsageUpdateEventDTO) => void;
  applyLivenessUpdate: (liveness: RunLivenessInfo) => void;
  markCheckpointResumed: (resp: ResumeCheckpointResponse) => void;
  setConnectionState: (state: SseConnectionState) => void;
  setActiveStage: (stage: HierarchicalStage, subsessionId?: string | null) => void;
  setViewRev: (rev: number | "live") => void;
  setActiveTab: (tab: WorkbenchTab) => void;
  setSelectedEntity: (entity: SelectedEntity | null) => void;
  setBoardDrawerOpen: (open: boolean) => void;
  toggleBoardDrawer: () => void;
  setActiveDiff: (diff: RevisionDiffResponse | null) => void;
  setDiffLoading: (loading: boolean) => void;
  setStreamFilter: (filter: StreamFilterMode) => void;
  setStreamSubsessionFilter: (subsessionId: string | null) => void;
  setHighlightedEventId: (eventId: number | null) => void;
  setComposerDraft: (text: string) => void;
  appendComposerDraft: (snippet: string) => void;
  updatePreferences: (patch: Partial<TreeWorkbenchPreferences>) => void;
  setIsPoppedOut: (popped: boolean) => void;
  setStaleNotice: (notice: { message: string; targetRev?: number } | null) => void;
  setLoadingRun: (loading: boolean) => void;
  setErrorBanner: (msg: string | null) => void;
  setSteeringUnlocked: (unlocked: boolean, inboxPath?: string) => void;
  setQueuedInterventions: (items: QueuedInterventionDTO[]) => void;
  clearPendingAskLinguist: () => void;
}

function extractRollupsMap(board: WorkingBoard | null | undefined): Record<string, NodeBoardRollup> {
  if (!board?.node_rollups) return {};
  const map: Record<string, NodeBoardRollup> = {};
  for (const r of board.node_rollups) {
    map[r.node_id] = r;
  }
  return map;
}

export const useWorkbenchStore = create<WorkbenchState>((set, get) => ({
  runs: [],
  runsDir: "",
  activeRunId: null,
  sidebarOpen: true,

  runDetail: null,
  liveness: null,
  usage: null,
  hierarchical: null,
  activeStage: "single",
  activeSubsessionId: null,
  pendingAskLinguist: null,
  queuedInterventions: [],
  deliveredInterventions: [],
  availableArtifacts: [],
  substanceAudit: null,

  formsById: {},
  taxaById: {},
  paradigms: [],
  includeParadigms: false,

  latestRev: 0,
  viewRev: 0,
  hydratedSnapshotRev: null,
  liveBoardRev: null,
  isLiveLocked: true,
  availableRevs: [0],
  revisions: [],
  snapshotsByKey: {},
  latestBoard: null,
  nodeRollups: {},

  streamItems: [],
  streamItemIds: {},
  streamCursor: "",
  streamFilter: "clean",
  streamSubsessionFilter: null,
  highlightedEventId: null,
  activeTurnStartedUtc: null,
  activeModelId: null,
  providerRetryBanner: null,
  connectionState: "closed",
  hydratedFromFallback: false,

  activeTab: "tree",
  selectedEntity: null,
  boardDrawerOpen: false,
  activeDiff: null,
  diffLoading: false,
  composerDraft: "",
  preferences: loadStoredPrefs(),
  isPoppedOut: false,
  staleNotice: null,
  loadingRun: false,
  errorBanner: null,

  setRuns: (runs, runsDir) => set({ runs, runsDir }),

  setSidebarOpen: (open) => set({ sidebarOpen: open }),

  selectRun: (runId) =>
    set({
      activeRunId: runId,
      // Auto-collapse sidebar when a run is opened (§2.4)
      sidebarOpen: runId ? false : true,
      runDetail: null,
      liveness: null,
      usage: null,
      hierarchical: null,
      activeStage: "single",
      activeSubsessionId: null,
      pendingAskLinguist: null,
      queuedInterventions: [],
      deliveredInterventions: [],
      availableArtifacts: [],
      substanceAudit: null,
      formsById: {},
      taxaById: {},
      paradigms: [],
      includeParadigms: false,
      latestRev: 0,
      viewRev: 0,
      hydratedSnapshotRev: null,
      liveBoardRev: null,
      isLiveLocked: true,
      availableRevs: [0],
      revisions: [],
      snapshotsByKey: {},
      latestBoard: null,
      nodeRollups: {},
      streamItems: [],
      streamItemIds: {},
      streamCursor: "",
      activeTurnStartedUtc: null,
      activeModelId: null,
      providerRetryBanner: null,
      selectedEntity: null,
      activeDiff: null,
      staleNotice: null,
      errorBanner: null,
      loadingRun: Boolean(runId),
    }),

  hydrateRunDetail: (detail) =>
    set((state) => {
      const defaultStage: HierarchicalStage = detail.hierarchical.is_hierarchical
        ? detail.hierarchical.views.find((v) => v.stage === "stitched" && v.available)
            ?.stage ??
          detail.hierarchical.views.find((v) => v.available)?.stage ??
          "stage1"
        : "single";

      const keepCurrentStage =
        state.activeStage !== "single" && detail.hierarchical.is_hierarchical;

      const nextBoard = detail.latest_board ?? state.latestBoard;
      const nextRollups = nextBoard ? extractRollupsMap(nextBoard) : state.nodeRollups;

      return {
        runDetail: detail,
        liveness: detail.liveness,
        usage: detail.run.usage,
        hierarchical: detail.hierarchical,
        activeStage: keepCurrentStage ? state.activeStage : defaultStage,
        pendingAskLinguist: detail.pending_ask_linguist,
        queuedInterventions: detail.queued_interventions,
        deliveredInterventions: detail.delivered_interventions,
        availableArtifacts: detail.available_artifacts,
        availableRevs:
          detail.available_revs.length > 0 ? detail.available_revs : [0],
        revisions: detail.rev_metadata,
        substanceAudit: detail.substance_v2_audit,
        latestRev: Math.max(state.latestRev, detail.run.latest_rev),
        viewRev: state.isLiveLocked
          ? Math.max(state.viewRev, detail.run.latest_rev)
          : state.viewRev,
        hydratedSnapshotRev:
          detail.run.hydrated_snapshot_rev ?? state.hydratedSnapshotRev,
        liveBoardRev: Math.max(
          detail.run.live_board_rev ?? 0,
          nextBoard?.rev ?? 0,
          state.liveBoardRev ?? 0,
        ) || detail.run.live_board_rev || state.liveBoardRev,
        latestBoard: nextBoard,
        nodeRollups: nextRollups,
        activeTurnStartedUtc:
          detail.liveness.status === "live"
            ? detail.liveness.active_turn_started_utc ?? state.activeTurnStartedUtc
            : null,
        activeModelId: detail.liveness.active_model_id ?? detail.run.model_id,
        includeParadigms: detail.run.include_paradigms,
        loadingRun: false,
      };
    }),

  hydrateWordlist: (wl) => {
    const formsById: Record<string, InputForm> = {};
    for (const f of wl.forms) formsById[f.form_id] = f;
    const taxaById: Record<string, TaxonSpec> = {};
    for (const t of wl.taxa) taxaById[t.taxon_id] = t;
    set({
      formsById,
      taxaById,
      paradigms: wl.paradigms ?? [],
      includeParadigms: Boolean(wl.include_paradigms),
    });
  },

  hydrateHistory: (items, cursor, fromFallback) =>
    set((state) => {
      const nextItems = [...state.streamItems];
      const nextMap = { ...state.streamItemIds };
      let latestBoard = state.latestBoard;
      let liveBoardRev = state.liveBoardRev;
      let recoveredTurnStart = state.activeTurnStartedUtc;
      let activeModelId = state.activeModelId;

      for (const item of items) {
        const existingIdx = nextMap[item.item_id];
        if (existingIdx !== undefined) {
          nextItems[existingIdx] = item;
        } else {
          nextMap[item.item_id] = nextItems.length;
          nextItems.push(item);
        }
        if (item.board) {
          latestBoard = item.board;
          liveBoardRev = Math.max(liveBoardRev ?? 0, item.board.rev);
        }
        if (item.kind === "turn_started") {
          recoveredTurnStart = item.timestamp_utc;
          if (item.model_id) activeModelId = item.model_id;
        } else if (
          item.kind === "model_turn" ||
          item.kind === "tool_called" ||
          item.kind === "tool_detail" ||
          item.kind === "session_paused" ||
          item.kind === "session_finalized"
        ) {
          recoveredTurnStart = null;
        }
      }

      const isLive = (state.liveness?.status ?? state.runDetail?.run.status) === "live";

      return {
        streamItems: nextItems,
        streamItemIds: nextMap,
        streamCursor: cursor || state.streamCursor,
        hydratedFromFallback: fromFallback,
        latestBoard,
        liveBoardRev,
        nodeRollups: latestBoard ? extractRollupsMap(latestBoard) : state.nodeRollups,
        activeTurnStartedUtc: isLive ? recoveredTurnStart : null,
        activeModelId,
      };
    }),

  applySnapshotResponse: (resp, opts) =>
    set((state) => {
      const stage = opts?.stage ?? resp.watermark.stage ?? state.activeStage;
      const sub = opts?.subsessionId ?? resp.watermark.subsession_id ?? state.activeSubsessionId;
      const rev = resp.snapshot.rev;
      const key = snapshotCacheKey(stage, sub, rev);

      const nextLatestRev = Math.max(
        state.latestRev,
        resp.watermark.latest_available_rev,
        rev,
      );
      const nextAvail =
        resp.available_revs.length > 0
          ? resp.available_revs
          : Array.from(new Set([...state.availableRevs, rev])).sort((a, b) => a - b);

      let nextRevs = state.revisions;
      if (resp.rev_meta && !state.revisions.some((r) => r.rev === resp.rev_meta!.rev)) {
        nextRevs = [...state.revisions, resp.rev_meta].sort((a, b) => a.rev - b.rev);
      }

      return {
        snapshotsByKey: {
          ...state.snapshotsByKey,
          [key]: resp.snapshot,
        },
        latestRev: nextLatestRev,
        viewRev:
          opts?.setAsView || state.isLiveLocked ? rev : state.viewRev,
        hydratedSnapshotRev: Math.max(state.hydratedSnapshotRev ?? 0, rev),
        liveBoardRev: Math.max(
          state.liveBoardRev ?? 0,
          resp.watermark.live_board_rev,
          rev,
        ),
        availableRevs: nextAvail,
        revisions: nextRevs,
      };
    }),

  applyStreamItem: (item, cursor) =>
    set((state) => {
      // Strictly idempotent by item_id (§7.2) with no-op guard for identical replays
      const existingIdx = state.streamItemIds[item.item_id];
      if (
        existingIdx !== undefined &&
        isStreamItemEffectivelyEqual(state.streamItems[existingIdx], item) &&
        (!cursor || cursor === state.streamCursor)
      ) {
        return state;
      }

      const nextItems = [...state.streamItems];
      const nextMap = { ...state.streamItemIds };
      if (existingIdx !== undefined) {
        nextItems[existingIdx] = item;
      } else {
        nextMap[item.item_id] = nextItems.length;
        nextItems.push(item);
      }

      let activeTurnStartedUtc = state.activeTurnStartedUtc;
      let activeModelId = state.activeModelId;
      let providerRetryBanner = state.providerRetryBanner;
      let latestBoard = state.latestBoard;
      let nodeRollups = state.nodeRollups;
      let liveBoardRev = state.liveBoardRev;
      let latestRev = state.latestRev;
      let pendingAskLinguist = state.pendingAskLinguist;

      if (item.kind === "turn_started") {
        activeTurnStartedUtc = item.timestamp_utc;
        if (item.model_id) activeModelId = item.model_id;
        providerRetryBanner = null;
      } else if (
        item.kind === "model_turn" ||
        item.kind === "tool_called" ||
        item.kind === "tool_detail" ||
        item.kind === "session_paused" ||
        item.kind === "session_finalized"
      ) {
        activeTurnStartedUtc = null;
        if (item.kind !== "tool_called") providerRetryBanner = null;
      } else if (item.kind === "provider_retry") {
        providerRetryBanner = item.summary || "Provider retry — backing off…";
      }

      if (item.board) {
        latestBoard = item.board;
        nodeRollups = extractRollupsMap(item.board);
        liveBoardRev = Math.max(liveBoardRev ?? 0, item.board.rev);
      }

      if (item.kind === "workspace_mutated" && item.rev > latestRev) {
        liveBoardRev = Math.max(liveBoardRev ?? 0, item.rev);
      }

      if (item.kind === "ask_linguist_waiting") {
        const ex = item.payload_excerpt ?? {};
        pendingAskLinguist = {
          event_id: item.event_id,
          timestamp_utc: item.timestamp_utc,
          stage: item.stage,
          subsession_id: item.subsession_id,
          question_category: (ex.question_category as PendingAskLinguistDTO["question_category"]) ?? "root_polarization_tie",
          rationale: String(ex.rationale ?? ""),
          what_was_checked_already: String(ex.what_was_checked_already ?? ""),
          candidate_options: Array.isArray(ex.candidate_options)
            ? ex.candidate_options.map(String)
            : [],
          question: String(ex.question ?? item.summary ?? ""),
          calls_used: Number(ex.ask_calls_used ?? ex.calls_used ?? 0),
          max_calls: Number(ex.max_ask_linguist_calls ?? ex.max_calls ?? 3),
        };
      } else if (item.kind === "human_intervention_injected") {
        // Clear pending ask if intervention satisfied it
        const src = item.payload_excerpt?.source;
        if (src === "ask_linguist") {
          pendingAskLinguist = null;
        }
      }

      return {
        streamItems: nextItems,
        streamItemIds: nextMap,
        streamCursor: cursor || state.streamCursor,
        activeTurnStartedUtc,
        activeModelId,
        providerRetryBanner,
        latestBoard,
        nodeRollups,
        liveBoardRev,
        latestRev,
        pendingAskLinguist,
      };
    }),

  applyBoardResponse: (resp) =>
    set((state) => {
      if (!resp.board) return state;
      const cur = state.latestBoard;
      if (
        cur &&
        cur.rev === resp.board.rev &&
        cur.board_token_estimate === resp.board.board_token_estimate &&
        cur.topology_ascii === resp.board.topology_ascii &&
        cur.active_focus_node_ids.join(",") === resp.board.active_focus_node_ids.join(",") &&
        cur.node_rollups.length === resp.board.node_rollups.length &&
        cur.focused_open_diagnostics.length === resp.board.focused_open_diagnostics.length
      ) {
        return state;
      }
      return {
        latestBoard: resp.board,
        nodeRollups: extractRollupsMap(resp.board),
        liveBoardRev: Math.max(state.liveBoardRev ?? 0, resp.board.rev),
      };
    }),

  applyCheckpointHydrated: (evt, cursor) =>
    set((state) => {
      const nextLatest = Math.max(state.latestRev, evt.latest_rev, evt.watermark.rev);
      let nextRevs = state.revisions;
      if (evt.rev_meta && !state.revisions.some((r) => r.rev === evt.rev_meta!.rev)) {
        nextRevs = [...state.revisions, evt.rev_meta].sort((a, b) => a.rev - b.rev);
      }
      const nextBoard = evt.latest_board ?? state.latestBoard;
      const nextRollups = evt.latest_board
        ? extractRollupsMap(evt.latest_board)
        : state.nodeRollups;
      const livenessChanged = !isLivenessEffectivelyEqual(state.liveness, evt.liveness);
      return {
        streamCursor: cursor || state.streamCursor,
        latestRev: nextLatest,
        hydratedSnapshotRev: Math.max(state.hydratedSnapshotRev ?? 0, evt.watermark.rev),
        liveBoardRev: Math.max(
          state.liveBoardRev ?? 0,
          evt.watermark.live_board_rev,
          nextBoard?.rev ?? 0,
          nextLatest,
        ),
        availableRevs:
          evt.available_revs.length > 0 ? evt.available_revs : state.availableRevs,
        revisions: nextRevs,
        latestBoard: nextBoard,
        nodeRollups: nextRollups,
        liveness: livenessChanged ? evt.liveness : state.liveness,
        runDetail:
          livenessChanged && state.runDetail
            ? {
                ...state.runDetail,
                liveness: evt.liveness,
                run: {
                  ...state.runDetail.run,
                  status: evt.liveness.status,
                  can_resume_checkpoint:
                    evt.liveness.can_resume_checkpoint ??
                    state.runDetail.run.can_resume_checkpoint,
                },
              }
            : state.runDetail,
        activeTurnStartedUtc:
          evt.liveness.status === "live"
            ? evt.liveness.active_turn_started_utc ?? state.activeTurnStartedUtc
            : null,
      };
    }),

  applyUsageUpdate: (evt) =>
    set((state) => {
      const nextTurnStart =
        evt.last_request_event === "request_start"
          ? evt.active_turn_started_utc ?? state.activeTurnStartedUtc ?? new Date().toISOString()
          : evt.last_request_event === "request_end" ||
              evt.last_request_event === "request_error"
            ? null
            : state.activeTurnStartedUtc;
      const nextModelId = evt.active_model_id ?? state.activeModelId;
      if (
        isUsageEffectivelyEqual(state.usage, evt.usage) &&
        nextTurnStart === state.activeTurnStartedUtc &&
        nextModelId === state.activeModelId
      ) {
        return state;
      }
      return {
        usage: evt.usage,
        activeTurnStartedUtc: nextTurnStart,
        activeModelId: nextModelId,
      };
    }),

  applyLivenessUpdate: (liveness) =>
    set((state) => {
      if (isLivenessEffectivelyEqual(state.liveness, liveness)) {
        return state;
      }
      return {
        liveness,
        activeTurnStartedUtc:
          liveness.status === "live"
            ? liveness.active_turn_started_utc ?? state.activeTurnStartedUtc
            : null,
        activeModelId: liveness.active_model_id ?? state.activeModelId,
        runDetail: state.runDetail
          ? {
              ...state.runDetail,
              liveness,
              run: {
                ...state.runDetail.run,
                status: liveness.status,
                can_resume_checkpoint:
                  liveness.can_resume_checkpoint ??
                  state.runDetail.run.can_resume_checkpoint,
              },
            }
          : null,
      };
    }),

  markCheckpointResumed: (resp) =>
    set((state) => {
      const nextStatus: RunStatus = resp.status ?? "live";
      const resumedStartedAt = new Date().toISOString();
      const baseLiveness = state.liveness ?? state.runDetail?.liveness ?? null;
      const nextLiveness: RunLivenessInfo | null = baseLiveness
        ? {
            ...baseLiveness,
            status: nextStatus,
            pid: resp.pid,
            pid_alive: true,
            can_resume_checkpoint: false,
            last_error: null,
            stderr_tail: null,
            exit_code: null,
            active_turn_started_utc:
              baseLiveness.active_turn_started_utc ?? resumedStartedAt,
          }
        : null;
      const nextRunDetail: RunDetailResponse | null = state.runDetail
        ? {
            ...state.runDetail,
            liveness: nextLiveness ?? state.runDetail.liveness,
            run: {
              ...state.runDetail.run,
              status: nextStatus,
              can_resume_checkpoint: false,
              read_only: state.runDetail.run.is_external
                ? !state.runDetail.run.steering_unlocked
                : false,
              latest_rev: Math.max(
                state.runDetail.run.latest_rev,
                resp.resumed_from_rev,
              ),
            },
          }
        : null;
      return {
        liveness: nextLiveness,
        runDetail: nextRunDetail,
        activeTurnStartedUtc: nextStatus === "live" ? resumedStartedAt : null,
        providerRetryBanner: null,
        errorBanner: null,
        latestRev: Math.max(state.latestRev, resp.resumed_from_rev),
        runs: state.runs.map((r) =>
          r.run_id === resp.run_id
            ? {
                ...r,
                status: nextStatus,
                can_resume_checkpoint: false,
                read_only: r.is_external ? !r.steering_unlocked : false,
              }
            : r,
        ),
      };
    }),

  setConnectionState: (connectionState) => set({ connectionState }),

  setActiveStage: (stage, subsessionId = null) =>
    set({
      activeStage: stage,
      activeSubsessionId: subsessionId,
      isLiveLocked: true,
      selectedEntity: null,
      activeDiff: null,
    }),

  setViewRev: (rev) =>
    set((state) => {
      if (rev === "live") {
        return { isLiveLocked: true, viewRev: state.latestRev };
      }
      return {
        isLiveLocked: rev >= state.latestRev,
        viewRev: Math.max(0, rev),
      };
    }),

  setActiveTab: (activeTab) => set({ activeTab }),
  setSelectedEntity: (selectedEntity) => set({ selectedEntity }),
  setBoardDrawerOpen: (boardDrawerOpen) => set({ boardDrawerOpen }),
  toggleBoardDrawer: () => set((state) => ({ boardDrawerOpen: !state.boardDrawerOpen })),
  setActiveDiff: (activeDiff) => set({ activeDiff }),
  setDiffLoading: (diffLoading) => set({ diffLoading }),
  setStreamFilter: (streamFilter) => set({ streamFilter }),
  setStreamSubsessionFilter: (streamSubsessionFilter) =>
    set({ streamSubsessionFilter }),
  setHighlightedEventId: (highlightedEventId) => set({ highlightedEventId }),
  setComposerDraft: (composerDraft) => set({ composerDraft }),
  appendComposerDraft: (snippet) =>
    set((state) => ({
      composerDraft: state.composerDraft
        ? `${state.composerDraft.trimEnd()} ${snippet}`
        : snippet,
    })),

  updatePreferences: (patch) =>
    set((state) => {
      const next = { ...state.preferences, ...patch };
      saveStoredPrefs(next);
      return { preferences: next };
    }),

  setIsPoppedOut: (isPoppedOut) => set({ isPoppedOut }),
  setStaleNotice: (staleNotice) => set({ staleNotice }),
  setLoadingRun: (loadingRun) => set({ loadingRun }),
  setErrorBanner: (errorBanner) => set({ errorBanner }),

  setSteeringUnlocked: (unlocked, inboxPath) =>
    set((state) => ({
      runDetail: state.runDetail
        ? {
            ...state.runDetail,
            run: {
              ...state.runDetail.run,
              steering_unlocked: unlocked,
              read_only: unlocked ? false : state.runDetail.run.read_only,
            },
            liveness: {
              ...state.runDetail.liveness,
              inbox_path: inboxPath ?? state.runDetail.liveness.inbox_path,
            },
          }
        : null,
    })),

  setQueuedInterventions: (queuedInterventions) => set({ queuedInterventions }),
  clearPendingAskLinguist: () => set({ pendingAskLinguist: null }),
}));

/**
 * Selector helper returning the active WorkspaceSnapshot for current (stage, subsessionId, viewRev),
 * falling back cleanly to the nearest cached snapshot <= viewRev so transitions never flash empty.
 */
export function selectCurrentSnapshot(state: WorkbenchState): WorkspaceSnapshot | null {
  const exactKey = snapshotCacheKey(state.activeStage, state.activeSubsessionId, state.viewRev);
  if (state.snapshotsByKey[exactKey]) return state.snapshotsByKey[exactKey];

  // Fallback to closest cached rev in same stage/subsession
  const prefix = `${state.activeStage}::${state.activeSubsessionId ?? ""}::`;
  let bestRev = -1;
  let bestSnap: WorkspaceSnapshot | null = null;
  for (const [key, snap] of Object.entries(state.snapshotsByKey)) {
    if (!key.startsWith(prefix)) continue;
    if (snap.rev <= state.viewRev && snap.rev > bestRev) {
      bestRev = snap.rev;
      bestSnap = snap;
    }
  }
  if (bestSnap) return bestSnap;

  // Or any cached snapshot for this stage/subsession
  for (const [key, snap] of Object.entries(state.snapshotsByKey)) {
    if (key.startsWith(prefix)) return snap;
  }
  return null;
}
