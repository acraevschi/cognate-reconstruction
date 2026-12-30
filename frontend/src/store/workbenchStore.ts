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
  RevisionDiffResponse,
  RevisionMetaDTO,
  RunDetailResponse,
  RunLivenessInfo,
  RunSummaryDTO,
  RunUsageSummary,
  SnapshotResponse,
  UIStreamItem,
  UsageUpdateEventDTO,
  WordlistResponse,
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

export type StreamFilterMode = "all" | "milestones" | "hitl";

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
  applyCheckpointHydrated: (evt: CheckpointHydratedEventDTO, cursor?: string) => void;
  applyUsageUpdate: (evt: UsageUpdateEventDTO) => void;
  applyLivenessUpdate: (liveness: RunLivenessInfo) => void;
  setConnectionState: (state: SseConnectionState) => void;
  setActiveStage: (stage: HierarchicalStage, subsessionId?: string | null) => void;
  setViewRev: (rev: number | "live") => void;
  setActiveTab: (tab: WorkbenchTab) => void;
  setSelectedEntity: (entity: SelectedEntity | null) => void;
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
  streamFilter: "all",
  streamSubsessionFilter: null,
  highlightedEventId: null,
  activeTurnStartedUtc: null,
  activeModelId: null,
  providerRetryBanner: null,
  connectionState: "closed",
  hydratedFromFallback: false,

  activeTab: "tree",
  selectedEntity: null,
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
        liveBoardRev: detail.run.live_board_rev ?? state.liveBoardRev,
        activeTurnStartedUtc: detail.liveness.active_turn_started_utc,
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
      }

      return {
        streamItems: nextItems,
        streamItemIds: nextMap,
        streamCursor: cursor || state.streamCursor,
        hydratedFromFallback: fromFallback,
        latestBoard,
        liveBoardRev,
        nodeRollups: latestBoard ? extractRollupsMap(latestBoard) : state.nodeRollups,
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
      // Strictly idempotent by item_id (§7.2)
      const nextItems = [...state.streamItems];
      const nextMap = { ...state.streamItemIds };
      const existingIdx = nextMap[item.item_id];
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

  applyCheckpointHydrated: (evt, cursor) =>
    set((state) => {
      const nextLatest = Math.max(state.latestRev, evt.latest_rev, evt.watermark.rev);
      let nextRevs = state.revisions;
      if (evt.rev_meta && !state.revisions.some((r) => r.rev === evt.rev_meta!.rev)) {
        nextRevs = [...state.revisions, evt.rev_meta].sort((a, b) => a.rev - b.rev);
      }
      return {
        streamCursor: cursor || state.streamCursor,
        latestRev: nextLatest,
        hydratedSnapshotRev: Math.max(state.hydratedSnapshotRev ?? 0, evt.watermark.rev),
        liveBoardRev: Math.max(state.liveBoardRev ?? 0, evt.watermark.live_board_rev, nextLatest),
        availableRevs:
          evt.available_revs.length > 0 ? evt.available_revs : state.availableRevs,
        revisions: nextRevs,
        liveness: evt.liveness,
        activeTurnStartedUtc: evt.liveness.active_turn_started_utc,
      };
    }),

  applyUsageUpdate: (evt) =>
    set((state) => ({
      usage: evt.usage,
      activeTurnStartedUtc:
        evt.last_request_event === "request_start"
          ? evt.active_turn_started_utc ?? new Date().toISOString()
          : evt.last_request_event === "request_end" ||
              evt.last_request_event === "request_error"
            ? null
            : state.activeTurnStartedUtc,
      activeModelId: evt.active_model_id ?? state.activeModelId,
    })),

  applyLivenessUpdate: (liveness) =>
    set((state) => ({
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
            },
          }
        : null,
    })),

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
