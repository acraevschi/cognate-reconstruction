import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Archive, FolderOpen, Plus, Terminal } from "lucide-react";
import { Group, Panel, Separator } from "react-resizable-panels";
import { NewRunDialog, type NewRunInitialConfig } from "@/components/launcher";
import {
  AppHeader,
  CommandJumpPalette,
  MethodsGuideDialog,
  RunSidebar,
  UnlockExternalModal,
} from "@/components/shell";
import { formatRunTimestamp } from "@/components/shell/RunSidebar";
import { AgentStreamPane } from "@/components/stream";
import { TreeWorkbench } from "@/components/tree";
import { apiClient, getWorkbenchAuthToken } from "@/lib/apiClient";
import {
  createPopoutSyncBridge,
  getOrCreateOwnerTabId,
  openOrFocusTreePopout,
  type PopoutSyncBridge,
} from "@/lib/broadcastSync";
import type { EntityLinkerContext, EntityLinkMatch } from "@/lib/entityLinks";
import { connectRunStream } from "@/lib/sseClient";
import {
  applyThemePreference,
  readStoredTheme,
  subscribeCrossTabTheme,
  type ThemePreference,
} from "@/lib/theme";
import {
  selectCurrentSnapshot,
  snapshotCacheKey,
  useWorkbenchStore,
} from "@/store/workbenchStore";
import type { HierarchicalStage } from "@/types/api";
import type { SelectedEntity, TreeFocusTarget, WorkbenchTab } from "@/types/workbench";

/**
 * Primary Standalone Workbench Route (`/`) (§1–§7).
 *
 * Orchestrates:
 * - Auto-collapsing 240px Run Sidebar + clean 44px AppHeader
 * - `react-resizable-panels` split pane (42% Agent Stream / 58% Tree Workbench)
 *   expanding cleanly to centered 820px stream when tree is popped out
 * - Reconnecting composite-cursor SSE + snapshot/diff fetching
 * - Hardened BroadcastChannel pop-out sync (PING_POPOUT reload handshake, auto-redock)
 * - Global keyboard shortcuts (`Cmd/Ctrl+K`, `Cmd/Ctrl+B`, `/`, `←`/`→`)
 */
export function MainWorkbenchRoute() {
  const store = useWorkbenchStore();
  const currentSnapshot = useWorkbenchStore(selectCurrentSnapshot);

  const [theme, setTheme] = useState<ThemePreference>(() => readStoredTheme());
  const [newRunOpen, setNewRunOpen] = useState(false);
  const [cloneConfig, setCloneConfig] = useState<NewRunInitialConfig | null>(null);
  const [boardLoading, setBoardLoading] = useState(false);
  const [unlockOpen, setUnlockOpen] = useState(false);
  const [unlockBusy, setUnlockBusy] = useState(false);
  const [unlockError, setUnlockError] = useState<string | null>(null);
  const [jumpOpen, setJumpOpen] = useState(false);
  const [methodsGuideOpen, setMethodsGuideOpen] = useState(false);
  const [loadingRuns, setLoadingRuns] = useState(false);
  const [resumingCheckpoint, setResumingCheckpoint] = useState(false);
  const [resumeCheckpointError, setResumeCheckpointError] = useState<string | null>(null);

  const ownerTabIdRef = useRef<string>(getOrCreateOwnerTabId());
  const popoutRef = useRef<Window | null>(null);
  const bridgeRef = useRef<PopoutSyncBridge | null>(null);
  const lastPopoutHeartbeatRef = useRef<number>(0);
  const sseRef = useRef<ReturnType<typeof connectRunStream> | null>(null);

  // Sync theme with cross-tab storage events
  useEffect(() => {
    applyThemePreference(theme, false);
    return subscribeCrossTabTheme((next) => setTheme(next));
  }, [theme]);

  const handleChangeTheme = useCallback((next: ThemePreference) => {
    setTheme(next);
    applyThemePreference(next, true);
  }, []);

  // Load initial runs + session default_run_id
  const refreshRuns = useCallback(async () => {
    setLoadingRuns(true);
    try {
      const [session, list] = await Promise.all([
        apiClient.sessionInfo().catch(() => null),
        apiClient.listRuns(),
      ]);
      useWorkbenchStore.getState().setRuns(list.runs, list.runs_dir);

      const urlRun = new URLSearchParams(window.location.search).get("run");
      const current = useWorkbenchStore.getState().activeRunId;
      if (!current) {
        const initialId = urlRun ?? session?.default_run_id ?? null;
        if (initialId && list.runs.some((r) => r.run_id === initialId)) {
          useWorkbenchStore.getState().selectRun(initialId);
        }
      }
    } catch (err) {
      useWorkbenchStore
        .getState()
        .setErrorBanner(err instanceof Error ? err.message : "Failed to load runs");
    } finally {
      setLoadingRuns(false);
    }
  }, []);

  useEffect(() => {
    void refreshRuns();
  }, [refreshRuns]);

  // Helper to fetch snapshot for a given (runId, stage, subsessionId, rev)
  const fetchSnapshot = useCallback(
    async (
      runId: string,
      opts?: { rev?: number; stage?: HierarchicalStage; subsessionId?: string | null; setAsView?: boolean },
    ) => {
      try {
        const resp = await apiClient.getSnapshot(runId, {
          rev: opts?.rev,
          stage: opts?.stage,
          subsessionId: opts?.subsessionId,
        });
        useWorkbenchStore.getState().applySnapshotResponse(resp, {
          setAsView: opts?.setAsView,
          stage: opts?.stage,
          subsessionId: opts?.subsessionId,
        });
      } catch (err) {
        useWorkbenchStore
          .getState()
          .setErrorBanner(
            err instanceof Error ? err.message : "Failed to hydrate snapshot",
          );
      }
    },
    [],
  );

  // Reset per-run checkpoint resume UI state on run switch
  useEffect(() => {
    setResumingCheckpoint(false);
    setResumeCheckpointError(null);
  }, [store.activeRunId]);

  // Attach (or reconnect) composite-cursor SSE stream for the active run
  const attachSseStream = useCallback(
    (
      runId: string,
      stage: HierarchicalStage,
      subsessionId: string | null,
      initialCursor: string,
    ) => {
      sseRef.current?.close();
      sseRef.current = connectRunStream({
        runId,
        stage,
        subsessionId,
        initialCursor,
        callbacks: {
          onConnectionChange: (conn) =>
            useWorkbenchStore.getState().setConnectionState(conn),
          onWorkspaceEvent: (item, cursor) => {
            useWorkbenchStore.getState().applyStreamItem(item, cursor);
          },
          onUiTrace: (item, cursor) => {
            useWorkbenchStore.getState().applyStreamItem(item, cursor);
          },
          onCheckpointHydrated: (evt, cursor) => {
            const st = useWorkbenchStore.getState();
            st.applyCheckpointHydrated(evt, cursor);
            if (st.isLiveLocked) {
              void fetchSnapshot(runId, {
                rev: evt.latest_rev,
                stage: st.activeStage,
                subsessionId: st.activeSubsessionId,
                setAsView: true,
              });
            }
          },
          onUsageUpdate: (evt) => {
            useWorkbenchStore.getState().applyUsageUpdate(evt);
          },
          onLiveness: (live) => {
            useWorkbenchStore.getState().applyLivenessUpdate(live);
          },
          onBoardUpdate: (boardResp) => {
            useWorkbenchStore.getState().applyBoardResponse(boardResp);
          },
        },
      });
    },
    [fetchSnapshot],
  );

  // Hydrate active run detail, wordlist, history, initial snapshot, and connect SSE
  useEffect(() => {
    const runId = store.activeRunId;
    if (!runId) return;

    let cancelled = false;

    const bootstrap = async () => {
      useWorkbenchStore.getState().setLoadingRun(true);
      try {
        const [detail, wordlist, history] = await Promise.all([
          apiClient.getRunDetail(runId),
          apiClient.getRunWordlist(runId).catch(() => null),
          apiClient.getRunHistory(runId, {
            stage: store.activeStage,
            subsessionId: store.activeSubsessionId,
          }),
        ]);
        if (cancelled) return;

        useWorkbenchStore.getState().hydrateRunDetail(detail);
        if (wordlist) useWorkbenchStore.getState().hydrateWordlist(wordlist);
        useWorkbenchStore
          .getState()
          .hydrateHistory(history.items, history.cursor, history.hydrated_from_fallback);

        const resolvedStage = useWorkbenchStore.getState().activeStage;
        const resolvedSub = useWorkbenchStore.getState().activeSubsessionId;
        await fetchSnapshot(runId, {
          stage: resolvedStage,
          subsessionId: resolvedSub,
          setAsView: true,
        });

        if (cancelled) return;

        // Open composite-cursor SSE stream (§7.2)
        attachSseStream(runId, resolvedStage, resolvedSub, history.cursor);
      } catch (err) {
        if (!cancelled) {
          useWorkbenchStore
            .getState()
            .setErrorBanner(err instanceof Error ? err.message : "Failed to load run");
          useWorkbenchStore.getState().setLoadingRun(false);
        }
      }
    };

    void bootstrap();
    return () => {
      cancelled = true;
      sseRef.current?.close();
      sseRef.current = null;
    };
    // Re-bootstrap when activeRunId, activeStage, or activeSubsessionId changes
  }, [
    store.activeRunId,
    store.activeStage,
    store.activeSubsessionId,
    fetchSnapshot,
    attachSseStream,
  ]);

  // Hardened BroadcastChannel sync & Main-Tab Reload Handshake (§3.2)
  useEffect(() => {
    const runId = store.activeRunId;
    if (!runId) return;

    const bridge = createPopoutSyncBridge({
      runId,
      ownerTabId: ownerTabIdRef.current,
      onMessage: (msg) => {
        const st = useWorkbenchStore.getState();
        switch (msg.type) {
          case "HELLO":
          case "HEARTBEAT":
            lastPopoutHeartbeatRef.current = Date.now();
            if (!st.isPoppedOut) st.setIsPoppedOut(true);
            break;
          case "POPOUT_CLOSING":
            st.setIsPoppedOut(false);
            popoutRef.current = null;
            break;
          case "SELECT_ENTITY":
            st.setSelectedEntity(msg.entity);
            break;
          case "SCRUB_REV":
            st.setViewRev(msg.rev);
            if (typeof msg.rev === "number") {
              void fetchSnapshot(runId, {
                rev: msg.rev,
                stage: msg.stage ?? st.activeStage,
                subsessionId: msg.subsessionId ?? st.activeSubsessionId,
                setAsView: true,
              });
            }
            break;
          case "JUMP_TO_EVENT":
            if (msg.eventId) st.setHighlightedEventId(msg.eventId);
            break;
          case "STEER_DRAFT_INSERT":
            st.appendComposerDraft(msg.text);
            break;
          default:
            break;
        }
      },
    });
    bridgeRef.current = bridge;

    // Reload handshake: ping any already-open pop-out window for this tab
    bridge.send({ type: "PING_POPOUT", ts: Date.now() });

    return () => {
      bridge.close();
      bridgeRef.current = null;
    };
  }, [store.activeRunId, fetchSnapshot]);

  // Auto-redock watchdog runs ONLY while actually popped out (zero idle timers!)
  useEffect(() => {
    if (!store.isPoppedOut) return;
    const watchdog = window.setInterval(() => {
      const st = useWorkbenchStore.getState();
      if (!st.isPoppedOut) return;
      const closedByRef = popoutRef.current && popoutRef.current.closed;
      const heartbeatExpired =
        lastPopoutHeartbeatRef.current > 0 &&
        Date.now() - lastPopoutHeartbeatRef.current > 3500;
      if (closedByRef || heartbeatExpired) {
        st.setIsPoppedOut(false);
        popoutRef.current = null;
      }
    }, 1000);
    return () => window.clearInterval(watchdog);
  }, [store.isPoppedOut]);

  // Fetch latest WorkingBoard on run activation (for sticky summary bar) & on explicit refresh
  const fetchWorkingBoard = useCallback(
    async (runId: string, stage: HierarchicalStage, subsessionId: string | null) => {
      setBoardLoading(true);
      try {
        const resp = await apiClient.getRunBoard(runId, { stage, subsessionId });
        useWorkbenchStore.getState().applyBoardResponse(resp);
      } catch {
        // ignore transient errors
      } finally {
        setBoardLoading(false);
      }
    },
    [],
  );

  useEffect(() => {
    if (!store.activeRunId) return;
    if (!store.latestBoard && !store.loadingRun) {
      void fetchWorkingBoard(
        store.activeRunId,
        store.activeStage,
        store.activeSubsessionId,
      );
    }
  }, [
    store.activeRunId,
    store.activeStage,
    store.activeSubsessionId,
    store.latestBoard,
    store.loadingRun,
    fetchWorkingBoard,
  ]);

  // Global keyboard shortcuts (§2.4): Cmd/Ctrl+K jump, Cmd/Ctrl+B sidebar, '/' composer, ←/→ scrubber
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inEditable =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable);

      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setJumpOpen(true);
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "b") {
        e.preventDefault();
        useWorkbenchStore
          .getState()
          .setSidebarOpen(!useWorkbenchStore.getState().sidebarOpen);
        return;
      }
      if (!inEditable && !e.metaKey && !e.ctrlKey && !e.altKey && e.key.toLowerCase() === "b") {
        if (useWorkbenchStore.getState().activeRunId) {
          e.preventDefault();
          useWorkbenchStore.getState().toggleBoardDrawer();
        }
        return;
      }
      if (!inEditable && e.key === "/") {
        e.preventDefault();
        document.getElementById("steering-composer-input")?.focus();
        return;
      }
      if (!inEditable && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
        const st = useWorkbenchStore.getState();
        if (!st.activeRunId || st.latestRev <= 0) return;
        const delta = e.key === "ArrowLeft" ? -1 : 1;
        const nextRev = Math.max(0, Math.min(st.latestRev, st.viewRev + delta));
        if (nextRev !== st.viewRev) {
          e.preventDefault();
          handleScrubRev(nextRev === st.latestRev ? "live" : nextRev);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSelectEntity = useCallback(
    (entity: SelectedEntity | null) => {
      store.setSelectedEntity(entity);
      bridgeRef.current?.send({
        type: "SELECT_ENTITY",
        minRev: store.viewRev,
        entity,
      });
    },
    [store],
  );

  const handleScrubRev = useCallback(
    (rev: number | "live") => {
      const st = useWorkbenchStore.getState();
      st.setViewRev(rev);
      const targetRev = rev === "live" ? st.latestRev : rev;
      if (st.activeRunId) {
        const key = snapshotCacheKey(st.activeStage, st.activeSubsessionId, targetRev);
        if (!st.snapshotsByKey[key]) {
          void fetchSnapshot(st.activeRunId, {
            rev: targetRev,
            stage: st.activeStage,
            subsessionId: st.activeSubsessionId,
            setAsView: true,
          });
        }
      }
      bridgeRef.current?.send({
        type: "SCRUB_REV",
        rev,
        stage: st.activeStage,
        subsessionId: st.activeSubsessionId,
      });
    },
    [fetchSnapshot],
  );

  const handleRequestDiff = useCallback(
    async (
      fromRev: number,
      toRev: number,
      stage?: HierarchicalStage,
      subsessionId?: string | null,
    ) => {
      const runId = useWorkbenchStore.getState().activeRunId;
      if (!runId) return;
      useWorkbenchStore.getState().setDiffLoading(true);
      try {
        const diff = await apiClient.getRevisionDiff(runId, fromRev, toRev, {
          stage: stage ?? useWorkbenchStore.getState().activeStage,
          subsessionId: subsessionId ?? useWorkbenchStore.getState().activeSubsessionId,
        });
        useWorkbenchStore.getState().setActiveDiff(diff);
      } catch (err) {
        useWorkbenchStore
          .getState()
          .setErrorBanner(err instanceof Error ? err.message : "Failed to load diff");
      } finally {
        useWorkbenchStore.getState().setDiffLoading(false);
      }
    },
    [],
  );

  const handleViewOnTree = useCallback(
    (target: TreeFocusTarget | { tab: WorkbenchTab; rev?: number }) => {
      if ("entity" in target) {
        if (target.tab) store.setActiveTab(target.tab);
        else store.setActiveTab("tree");
        if (typeof target.rev === "number" && target.rev !== store.viewRev) {
          handleScrubRev(target.rev);
        }
        handleSelectEntity(target.entity);
        bridgeRef.current?.send({
          type: "VIEW_ON_TREE",
          minRev: target.rev ?? store.viewRev,
          target,
        });
      } else {
        store.setActiveTab(target.tab);
        if (typeof target.rev === "number" && target.rev !== store.viewRev) {
          handleScrubRev(target.rev);
        }
      }
    },
    [store, handleScrubRev, handleSelectEntity],
  );

  const handleClickProseEntity = useCallback(
    (ent: EntityLinkMatch) => {
      const snap = currentSnapshot;
      if (ent.kind === "node") {
        handleViewOnTree({ entity: { kind: "node", nodeId: ent.id }, tab: "tree" });
      } else if (ent.kind === "leaf") {
        handleViewOnTree({ entity: { kind: "leaf", taxonId: ent.id }, tab: "tree" });
      } else if (ent.kind === "rule" && snap) {
        for (const [edgeKey, rules] of Object.entries(snap.branch_rules)) {
          if (rules.some((r) => r.rule_id === ent.id)) {
            const sep = edgeKey.includes("->") ? "->" : "→";
            const [parentId, childId] = edgeKey.split(sep);
            handleViewOnTree({
              entity: {
                kind: "branch",
                parentId,
                childId,
                edgeKey: `${parentId}->${childId}`,
                ruleId: ent.id,
              },
              tab: "tree",
            });
            return;
          }
        }
      } else if (ent.kind === "borrowing" && snap) {
        const match = Object.values(snap.borrowings).find((b) => b.borrowing_id === ent.id);
        if (match) {
          const rec = match.recipient_node_id || match.taxon_id;
          const bundleKey = [
            match.donor,
            rec,
            match.after_rule ?? "",
            match.before_rule ?? "",
            match.status,
          ].join("|");
          handleViewOnTree({
            entity: { kind: "borrowing", bundleKey, borrowingIds: [match.borrowing_id] },
            tab: "tree",
          });
        }
      } else if (
        ent.kind === "cluster" ||
        ent.kind === "shift" ||
        ent.kind === "morpheme_pattern" ||
        ent.kind === "emendation"
      ) {
        store.setActiveTab("lexicon");
      } else if (ent.kind === "archive") {
        store.setActiveTab("diagnostics");
      }
    },
    [currentSnapshot, handleViewOnTree, store],
  );

  const handlePopout = useCallback(() => {
    const runId = store.activeRunId;
    if (!runId) return;
    const win = openOrFocusTreePopout({
      runId,
      ownerTabId: ownerTabIdRef.current,
      stage: store.activeStage,
      subsessionId: store.activeSubsessionId,
      token: getWorkbenchAuthToken(),
      existingRef: popoutRef.current,
    });
    if (win) {
      popoutRef.current = win;
      lastPopoutHeartbeatRef.current = Date.now();
      store.setIsPoppedOut(true);
    }
  }, [store]);

  const entityContext = useMemo<EntityLinkerContext>(() => {
    const knownNodeIds = new Set<string>();
    const knownLeafIds = new Set<string>();
    const knownRuleIds = new Set<string>();
    if (currentSnapshot) {
      for (const n of Object.values(currentSnapshot.nodes)) {
        if (n.is_leaf) knownLeafIds.add(n.node_id);
        else knownNodeIds.add(n.node_id);
      }
      for (const rules of Object.values(currentSnapshot.branch_rules)) {
        for (const r of rules) knownRuleIds.add(r.rule_id);
      }
    }
    return { knownNodeIds, knownLeafIds, knownRuleIds };
  }, [currentSnapshot]);

  const run = store.runDetail?.run;
  const runStatus = store.liveness?.status ?? run?.status ?? "unknown";
  const isLegacy = Boolean(run?.kind === "legacy" || run?.status === "legacy");
  const canControlAgent = Boolean(
    run && !run.read_only && (!run.is_external || run.steering_unlocked),
  );

  // Steering & lifecycle actions
  const refreshRunControls = useCallback(async (runId: string) => {
    try {
      const detail = await apiClient.getRunDetail(runId);
      useWorkbenchStore.getState().hydrateRunDetail(detail);
    } catch {
      // ignore
    }
  }, []);

  const handleSubmitSteering = async (opts: {
    text: string;
    pauseAfterDelivery: boolean;
    resumeIfPaused: boolean;
  }) => {
    if (!store.activeRunId) return;
    await apiClient.enqueueIntervention(store.activeRunId, {
      text: opts.text,
      pause_after_delivery: opts.pauseAfterDelivery,
      resume_if_paused: opts.resumeIfPaused,
      subsession_id: store.activeSubsessionId,
    });
    store.setComposerDraft("");
    await refreshRunControls(store.activeRunId);
  };

  const handleEditQueued = async (id: string, text: string, pauseAfter: boolean) => {
    if (!store.activeRunId) return;
    await apiClient.editIntervention(store.activeRunId, id, {
      text,
      pause_after_delivery: pauseAfter,
      subsession_id: store.activeSubsessionId,
    });
    await refreshRunControls(store.activeRunId);
  };

  const handleCancelQueued = async (id: string) => {
    if (!store.activeRunId) return;
    await apiClient.cancelIntervention(store.activeRunId, id, store.activeSubsessionId);
    await refreshRunControls(store.activeRunId);
  };

  const handleSubmitAskLinguist = async (text: string, optionIndex: number | null) => {
    if (!store.activeRunId) return;
    await apiClient.answerAskLinguist(store.activeRunId, {
      text,
      selected_option_index: optionIndex,
      subsession_id: store.pendingAskLinguist?.subsession_id ?? store.activeSubsessionId,
    });
    store.clearPendingAskLinguist();
    await refreshRunControls(store.activeRunId);
  };

  const handleFocusAgent = async (nodeIds: string[]) => {
    if (!store.activeRunId || !canControlAgent) return;
    await apiClient.focusNodes(store.activeRunId, {
      node_ids: nodeIds.slice(0, 4),
      subsession_id: store.activeSubsessionId,
    });
    await refreshRunControls(store.activeRunId);
  };

  const handleUnlockExternal = async () => {
    if (!store.activeRunId) return;
    setUnlockBusy(true);
    setUnlockError(null);
    try {
      const res = await apiClient.unlockSteering(store.activeRunId);
      store.setSteeringUnlocked(res.steering_unlocked, res.inbox_path);
      setUnlockOpen(false);
      await refreshRunControls(store.activeRunId);
    } catch (err) {
      setUnlockError(err instanceof Error ? err.message : "Failed to unlock steering");
    } finally {
      setUnlockBusy(false);
    }
  };

  const handleCloneAndFixConfig = useCallback(() => {
    const r = useWorkbenchStore.getState().runDetail?.run;
    setCloneConfig({
      runName: r?.display_name ? `${r.display_name}_retry` : "",
      model: r?.model_id ?? "",
    });
    setNewRunOpen(true);
  }, []);

  const handleResumeFromCheckpoint = useCallback(async () => {
    const runId = useWorkbenchStore.getState().activeRunId;
    if (!runId || resumingCheckpoint) return;
    setResumingCheckpoint(true);
    setResumeCheckpointError(null);
    try {
      const resp = await apiClient.resumeFromCheckpoint(runId);
      const st = useWorkbenchStore.getState();
      if (st.activeRunId !== runId) {
        void refreshRuns();
        return;
      }

      // Immediately clear stale crash state & transition UI cleanly back to LIVE
      st.markCheckpointResumed(resp);

      // Immediately reload authoritative run detail + refresh run sidebar list
      const [detail] = await Promise.all([
        apiClient.getRunDetail(runId).catch(() => null),
        refreshRuns(),
      ]);
      if (useWorkbenchStore.getState().activeRunId !== runId) return;
      if (detail) {
        useWorkbenchStore.getState().hydrateRunDetail(detail);
      }

      // Reconnect SSE from current composite cursor so live updates flow immediately
      const cur = useWorkbenchStore.getState();
      const cursor = sseRef.current?.getCursor() || cur.streamCursor;
      attachSseStream(runId, cur.activeStage, cur.activeSubsessionId, cursor);
    } catch (err) {
      setResumeCheckpointError(
        err instanceof Error ? err.message : "Failed to resume from checkpoint",
      );
    } finally {
      setResumingCheckpoint(false);
    }
  }, [resumingCheckpoint, refreshRuns, attachSseStream]);

  return (
    <div className="flex h-full w-full flex-col overflow-hidden bg-[var(--bg)] text-[var(--fg)]">
      <AppHeader
        runDetail={store.runDetail}
        usage={store.usage}
        latestRev={store.latestRev}
        theme={theme}
        isPoppedOut={store.isPoppedOut}
        canControlAgent={canControlAgent}
        resumingCheckpoint={resumingCheckpoint}
        onToggleSidebar={() => store.setSidebarOpen(!store.sidebarOpen)}
        onOpenNewRun={() => {
          setCloneConfig(null);
          setNewRunOpen(true);
        }}
        onOpenCommandJump={() => setJumpOpen(true)}
        onOpenMethodsGuide={() => setMethodsGuideOpen(true)}
        onChangeTheme={handleChangeTheme}
        onPause={() => {
          if (store.activeRunId) {
            void apiClient
              .pauseRun(store.activeRunId, store.activeSubsessionId)
              .then(() => refreshRunControls(store.activeRunId!));
          }
        }}
        onResume={() => {
          if (store.activeRunId) {
            void apiClient
              .resumeRun(store.activeRunId, store.activeSubsessionId)
              .then(() => refreshRunControls(store.activeRunId!));
          }
        }}
        onResumeFromCheckpoint={() => void handleResumeFromCheckpoint()}
        onStop={(force = false) => {
          if (store.activeRunId) {
            void apiClient
              .stopRun(store.activeRunId, store.activeSubsessionId, force)
              .then(() => refreshRunControls(store.activeRunId!));
          }
        }}
        onPopout={handlePopout}
      />

      {store.errorBanner && (
        <div
          role="alert"
          className="flex items-center justify-between border-b border-[var(--error)]/40 bg-[var(--error-soft)] px-3 py-1.5 text-xs text-[var(--error)]"
        >
          <span>{store.errorBanner}</span>
          <button
            type="button"
            onClick={() => store.setErrorBanner(null)}
            className="underline"
          >
            Dismiss
          </button>
        </div>
      )}

      <div className="flex min-h-0 flex-1 overflow-hidden">
        {store.sidebarOpen && (
          <RunSidebar
            runs={store.runs}
            runsDir={store.runsDir}
            activeRunId={store.activeRunId}
            loading={loadingRuns}
            onSelectRun={(id) => store.selectRun(id)}
            onRefresh={() => void refreshRuns()}
            onOpenNewRun={() => setNewRunOpen(true)}
          />
        )}

        <main className="min-w-0 flex-1 overflow-hidden">
          {!store.activeRunId ? (
            /* Empty State Launcher (§2.5) */
            <div className="flex h-full flex-col items-center justify-center p-6">
              <div className="w-full max-w-xl rounded-xl border border-[var(--border-strong)] bg-[var(--surface)] p-6 shadow-sm">
                <h2 className="text-base font-semibold text-[var(--fg)]">
                  Cognate Reconstruction Workbench
                </h2>
                <p className="mt-1 text-xs leading-relaxed text-[var(--fg-muted)]">
                  Launch a new blind-workspace phylogenetic reconstruction or attach live to
                  an active CLI run or historical checkpoint.
                </p>

                <div className="mt-4 flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => setNewRunOpen(true)}
                    className="inline-flex items-center gap-1.5 rounded-md bg-[var(--accent-focus)] px-3.5 py-2 text-xs font-medium text-white hover:opacity-95"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    <span>Start New Reconstruction</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => store.setSidebarOpen(true)}
                    className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border-strong)] bg-[var(--surface)] px-3.5 py-2 text-xs font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
                  >
                    <FolderOpen className="h-3.5 w-3.5" />
                    <span>Browse Local Runs ({store.runs.length})</span>
                  </button>
                </div>

                {store.runs.length > 0 && (
                  <div className="mt-5 border-t border-[var(--border)] pt-4">
                    <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                      Recent Runs
                    </div>
                    <div className="divide-y divide-[var(--border)] rounded-md border border-[var(--border)]">
                      {store.runs.slice(0, 6).map((r) => (
                        <button
                          key={r.run_id}
                          type="button"
                          onClick={() => store.selectRun(r.run_id)}
                          className="flex w-full items-center justify-between gap-3 px-3 py-2 text-left text-xs hover:bg-[var(--surface-subtle)]"
                        >
                          <span className="flex min-w-0 items-center gap-2">
                            {r.is_external ? (
                              <Terminal className="h-3.5 w-3.5 shrink-0 text-[var(--accent-attention)]" />
                            ) : (
                              <Archive className="h-3.5 w-3.5 shrink-0 text-[var(--fg-muted)]" />
                            )}
                            <span className="truncate font-medium text-[var(--fg)]">
                              {r.display_name || r.run_id}
                            </span>
                          </span>
                          <span className="shrink-0 tabular-nums text-[11px] text-[var(--fg-muted)]">
                            {formatRunTimestamp(r.last_activity_utc ?? r.created_utc)
                              ? `${formatRunTimestamp(r.last_activity_utc ?? r.created_utc)} · `
                              : ""}
                            {r.status} · rev {r.latest_rev}
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : isLegacy ? (
            /* Legacy Fixed-Tree Run Notice (§1.2) */
            <div className="flex h-full flex-col items-center justify-center p-6 text-center">
              <div className="max-w-md rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] p-5 text-xs">
                <h2 className="font-semibold text-[var(--fg)]">Legacy Fixed-Tree Run</h2>
                <p className="mt-1.5 leading-relaxed text-[var(--fg-muted)]">
                  This directory contains a legacy fixed-tree <code className="ipa-dsl">events.jsonl</code>{" "}
                  run without <code className="ipa-dsl">workspace_events.jsonl</code>. Inspect it using{" "}
                  <code className="ipa-dsl">cognate-reconstruct visualize</code>.
                </p>
              </div>
            </div>
          ) : store.isPoppedOut ? (
            /* Popped-out Mode: centered calm stream (max-width 820px §2.4) */
            <AgentStreamPane
              runDetail={store.runDetail}
              items={store.streamItems}
              filter={store.streamFilter}
              subsessionFilter={store.streamSubsessionFilter}
              hierarchical={store.hierarchical}
              pendingAskLinguist={store.pendingAskLinguist}
              queuedInterventions={store.queuedInterventions}
              availableArtifacts={store.availableArtifacts}
              substanceAudit={store.substanceAudit}
              activeTurnStartedUtc={store.activeTurnStartedUtc}
              activeModelId={store.activeModelId}
              providerRetryBanner={store.providerRetryBanner}
              connectionState={store.connectionState}
              composerDraft={store.composerDraft}
              canControlAgent={canControlAgent}
              highlightedEventId={store.highlightedEventId}
              entityContext={entityContext}
              expandedWidth={true}
              workingBoard={store.latestBoard}
              workingBoardOpen={store.boardDrawerOpen}
              workingBoardLoading={boardLoading}
              latestRev={store.latestRev}
              resumingCheckpoint={resumingCheckpoint}
              resumeCheckpointError={resumeCheckpointError}
              onToggleWorkingBoard={store.toggleBoardDrawer}
              onRefreshWorkingBoard={() => {
                if (store.activeRunId) {
                  void fetchWorkingBoard(
                    store.activeRunId,
                    store.activeStage,
                    store.activeSubsessionId,
                  );
                }
              }}
              onFilterChange={store.setStreamFilter}
              onSubsessionFilterChange={store.setStreamSubsessionFilter}
              onComposerDraftChange={store.setComposerDraft}
              onSubmitSteering={handleSubmitSteering}
              onEditQueued={handleEditQueued}
              onCancelQueued={handleCancelQueued}
              onSubmitAskLinguist={handleSubmitAskLinguist}
              onResume={async () => {
                if (store.activeRunId) {
                  await apiClient.resumeRun(store.activeRunId, store.activeSubsessionId);
                  await refreshRunControls(store.activeRunId);
                }
              }}
              onRequestUnlockExternal={() => setUnlockOpen(true)}
              onViewOnTree={handleViewOnTree}
              onClickProseEntity={handleClickProseEntity}
              onOpenDiff={(a, b) => void handleRequestDiff(a, b)}
              onExportArtifact={(name) => {
                if (store.activeRunId) {
                  window.open(apiClient.artifactUrl(store.activeRunId, name), "_blank");
                }
              }}
              onResumeFromCheckpoint={() => void handleResumeFromCheckpoint()}
              onCloneAndFixConfig={handleCloneAndFixConfig}
            />
          ) : (
            /* Desktop Split-Pane: 42% Agent Stream / 58% Tree Workbench (§2.4) */
            <Group orientation="horizontal" className="h-full w-full">
              <Panel defaultSize="42%" minSize="26%" maxSize="65%">
                <AgentStreamPane
                  runDetail={store.runDetail}
                  items={store.streamItems}
                  filter={store.streamFilter}
                  subsessionFilter={store.streamSubsessionFilter}
                  hierarchical={store.hierarchical}
                  pendingAskLinguist={store.pendingAskLinguist}
                  queuedInterventions={store.queuedInterventions}
                  availableArtifacts={store.availableArtifacts}
                  substanceAudit={store.substanceAudit}
                  activeTurnStartedUtc={store.activeTurnStartedUtc}
                  activeModelId={store.activeModelId}
                  providerRetryBanner={store.providerRetryBanner}
                  connectionState={store.connectionState}
                  composerDraft={store.composerDraft}
                  canControlAgent={canControlAgent}
                  highlightedEventId={store.highlightedEventId}
                  entityContext={entityContext}
                  workingBoard={store.latestBoard}
                  workingBoardOpen={store.boardDrawerOpen}
                  workingBoardLoading={boardLoading}
                  latestRev={store.latestRev}
                  resumingCheckpoint={resumingCheckpoint}
                  resumeCheckpointError={resumeCheckpointError}
                  onToggleWorkingBoard={store.toggleBoardDrawer}
                  onRefreshWorkingBoard={() => {
                    if (store.activeRunId) {
                      void fetchWorkingBoard(
                        store.activeRunId,
                        store.activeStage,
                        store.activeSubsessionId,
                      );
                    }
                  }}
                  onFilterChange={store.setStreamFilter}
                  onSubsessionFilterChange={store.setStreamSubsessionFilter}
                  onComposerDraftChange={store.setComposerDraft}
                  onSubmitSteering={handleSubmitSteering}
                  onEditQueued={handleEditQueued}
                  onCancelQueued={handleCancelQueued}
                  onSubmitAskLinguist={handleSubmitAskLinguist}
                  onResume={async () => {
                    if (store.activeRunId) {
                      await apiClient.resumeRun(store.activeRunId, store.activeSubsessionId);
                      await refreshRunControls(store.activeRunId);
                    }
                  }}
                  onRequestUnlockExternal={() => setUnlockOpen(true)}
                  onViewOnTree={handleViewOnTree}
                  onClickProseEntity={handleClickProseEntity}
                  onOpenDiff={(a, b) => void handleRequestDiff(a, b)}
                  onExportArtifact={(name) => {
                    if (store.activeRunId) {
                      window.open(apiClient.artifactUrl(store.activeRunId, name), "_blank");
                    }
                  }}
                  onResumeFromCheckpoint={() => void handleResumeFromCheckpoint()}
                  onCloneAndFixConfig={handleCloneAndFixConfig}
                />
              </Panel>
              <Separator className="w-1.5 cursor-col-resize border-x border-[var(--border)] bg-[var(--surface-subtle)] hover:bg-[var(--border-strong)]" />
              <Panel defaultSize="58%" minSize="35%">
                <TreeWorkbench
                  snapshot={currentSnapshot}
                  latestRev={store.latestRev}
                  viewRev={store.viewRev}
                  hydratedSnapshotRev={store.hydratedSnapshotRev}
                  liveBoardRev={store.liveBoardRev}
                  isLiveLocked={store.isLiveLocked}
                  runStatus={runStatus}
                  availableRevs={store.availableRevs}
                  revisions={store.revisions}
                  nodeRollups={store.nodeRollups}
                  formsById={store.formsById}
                  taxaById={store.taxaById}
                  paradigms={store.paradigms}
                  includeParadigms={store.includeParadigms}
                  interventionsLog={[
                    ...store.deliveredInterventions,
                    ...store.queuedInterventions,
                  ]}
                  substanceAudit={store.substanceAudit}
                  hierarchical={store.hierarchical}
                  activeStage={store.activeStage}
                  activeSubsessionId={store.activeSubsessionId}
                  activeTab={store.activeTab}
                  selectedEntity={store.selectedEntity}
                  activeDiff={store.activeDiff}
                  diffLoading={store.diffLoading}
                  layoutMode="inline"
                  canControlAgent={canControlAgent}
                  preferences={store.preferences}
                  loadingMessage={
                    store.loadingRun
                      ? `Hydrating rev 0..${store.latestRev} from checkpoint.json…`
                      : null
                  }
                  staleNotice={store.staleNotice}
                  onTabChange={store.setActiveTab}
                  onSelect={handleSelectEntity}
                  onScrubRev={handleScrubRev}
                  onRequestSnapshot={(rev, stg, sub) => {
                    if (store.activeRunId) {
                      void fetchSnapshot(store.activeRunId, {
                        rev,
                        stage: stg ?? store.activeStage,
                        subsessionId: sub ?? store.activeSubsessionId,
                        setAsView: true,
                      });
                    }
                  }}
                  onRequestDiff={(fromR, toR, stg, sub) =>
                    void handleRequestDiff(fromR, toR, stg, sub)
                  }
                  onCloseDiff={() => store.setActiveDiff(null)}
                  onFocusAgent={(nids) => void handleFocusAgent(nids)}
                  onInsertSteer={(txt) => {
                    store.appendComposerDraft(txt);
                    document.getElementById("steering-composer-input")?.focus();
                  }}
                  onPopout={handlePopout}
                  onJumpToStreamEvent={(query) => {
                    if (query.eventId) {
                      store.setHighlightedEventId(query.eventId);
                    } else if (typeof query.rev === "number") {
                      const match = store.streamItems.find(
                        (it) =>
                          it.rev === query.rev &&
                          (!query.tool || it.tool_name === query.tool),
                      );
                      if (match?.event_id) store.setHighlightedEventId(match.event_id);
                    }
                  }}
                  onSelectHierarchicalView={(stg, sub) => store.setActiveStage(stg, sub)}
                  onPreferencesChange={store.updatePreferences}
                  onDismissStaleNotice={() => store.setStaleNotice(null)}
                />
              </Panel>
            </Group>
          )}
        </main>
      </div>

      {/* Modals */}
      <MethodsGuideDialog
        open={methodsGuideOpen}
        onClose={() => setMethodsGuideOpen(false)}
      />

      <NewRunDialog
        open={newRunOpen}
        initialConfig={cloneConfig}
        onClose={() => {
          setNewRunOpen(false);
          setCloneConfig(null);
        }}
        onRunCreated={(created) => {
          setNewRunOpen(false);
          setCloneConfig(null);
          void refreshRuns().then(() => {
            useWorkbenchStore.getState().selectRun(created.run_id);
          });
        }}
      />

      <UnlockExternalModal
        open={unlockOpen}
        runName={run?.display_name ?? store.activeRunId ?? ""}
        inboxPath={store.liveness?.inbox_path ?? null}
        submitting={unlockBusy}
        error={unlockError}
        onClose={() => setUnlockOpen(false)}
        onConfirmUnlock={handleUnlockExternal}
      />

      <CommandJumpPalette
        open={jumpOpen}
        snapshot={currentSnapshot}
        onClose={() => setJumpOpen(false)}
        onSelectEntity={(ent) => handleViewOnTree({ entity: ent, tab: "tree" })}
      />
    </div>
  );
}
