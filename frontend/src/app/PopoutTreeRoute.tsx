import React, { useCallback, useEffect, useRef, useState } from "react";
import { ArrowLeft, Moon, Sun } from "lucide-react";
import { TreeWorkbench } from "@/components/tree";
import { apiClient } from "@/lib/apiClient";
import {
  createPopoutSyncBridge,
  type PopoutSyncBridge,
} from "@/lib/broadcastSync";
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
import type { SelectedEntity } from "@/types/workbench";
import type { WorkspaceSnapshot } from "@/types/workspace";

function entityExistsInSnapshot(
  entity: SelectedEntity,
  snapshot: WorkspaceSnapshot,
): boolean {
  if (entity.kind === "node") return Boolean(snapshot.nodes[entity.nodeId]);
  if (entity.kind === "leaf") return Boolean(snapshot.nodes[entity.taxonId]);
  if (entity.kind === "branch") {
    return Boolean(snapshot.nodes[entity.parentId] && snapshot.nodes[entity.childId]);
  }
  if (entity.kind === "borrowing") {
    return entity.borrowingIds.some((id) =>
      Object.values(snapshot.borrowings).some((b) => b.borrowing_id === id),
    );
  }
  return true;
}

/**
 * Hardened Synced Pop-Out Tree Route (`/tree?run=<id>&owner=<tabId>&stage=<stage>&sub=<sub>`) (§3.2).
 *
 * - Independent SSE stream so background tab throttling of main tab never freezes the tree.
 * - Scoped BroadcastChannel with originatorWindowId echo immunity.
 * - minRev selection buffering (3s buffer while SSE catches up, else quiet stale-selection toast).
 * - Responds HELLO to main-tab PING_POPOUT reload handshake + sends HEARTBEAT & POPOUT_CLOSING.
 * - Full-screen layoutMode="popout" renders Inspector Shelf as 400px right flex column (>=1150px).
 */
export function PopoutTreeRoute() {
  const params = new URLSearchParams(window.location.search);
  const runId = params.get("run");
  const ownerTabId = params.get("owner") ?? "default";
  const initialStage = (params.get("stage") as HierarchicalStage | null) ?? "single";
  const initialSub = params.get("sub");

  const store = useWorkbenchStore();
  const currentSnapshot = useWorkbenchStore(selectCurrentSnapshot);
  const [theme, setTheme] = useState<ThemePreference>(() => readStoredTheme());

  const bridgeRef = useRef<PopoutSyncBridge | null>(null);
  const bufferedSelectionRef = useRef<{
    minRev: number;
    entity: SelectedEntity | null;
    timer: number;
  } | null>(null);

  useEffect(() => {
    applyThemePreference(theme, false);
    return subscribeCrossTabTheme((next) => setTheme(next));
  }, [theme]);

  const fetchSnapshot = useCallback(
    async (
      id: string,
      opts?: { rev?: number; stage?: HierarchicalStage; subsessionId?: string | null; setAsView?: boolean },
    ) => {
      try {
        const resp = await apiClient.getSnapshot(id, {
          rev: opts?.rev,
          stage: opts?.stage,
          subsessionId: opts?.subsessionId,
        });
        useWorkbenchStore.getState().applySnapshotResponse(resp, {
          setAsView: opts?.setAsView,
          stage: opts?.stage,
          subsessionId: opts?.subsessionId,
        });
      } catch {
        // ignore transient fetch errors
      }
    },
    [],
  );

  // Initialize run + independent SSE
  useEffect(() => {
    if (!runId) return;
    let cancelled = false;
    let sse: ReturnType<typeof connectRunStream> | null = null;

    useWorkbenchStore.getState().selectRun(runId);
    if (initialStage !== "single" || initialSub) {
      useWorkbenchStore.getState().setActiveStage(initialStage, initialSub);
    }

    const init = async () => {
      try {
        const [detail, wordlist] = await Promise.all([
          apiClient.getRunDetail(runId),
          apiClient.getRunWordlist(runId).catch(() => null),
        ]);
        if (cancelled) return;
        useWorkbenchStore.getState().hydrateRunDetail(detail);
        if (wordlist) useWorkbenchStore.getState().hydrateWordlist(wordlist);

        const st = useWorkbenchStore.getState();
        await fetchSnapshot(runId, {
          stage: st.activeStage,
          subsessionId: st.activeSubsessionId,
          setAsView: true,
        });
        if (cancelled) return;

        sse = connectRunStream({
          runId,
          stage: st.activeStage,
          subsessionId: st.activeSubsessionId,
          callbacks: {
            onConnectionChange: (conn) =>
              useWorkbenchStore.getState().setConnectionState(conn),
            onCheckpointHydrated: (evt, cursor) => {
              const cur = useWorkbenchStore.getState();
              cur.applyCheckpointHydrated(evt, cursor);
              if (cur.isLiveLocked) {
                void fetchSnapshot(runId, {
                  rev: evt.latest_rev,
                  stage: cur.activeStage,
                  subsessionId: cur.activeSubsessionId,
                  setAsView: true,
                });
              }
            },
            onLiveness: (live) => useWorkbenchStore.getState().applyLivenessUpdate(live),
            onBoardUpdate: (boardResp) =>
              useWorkbenchStore.getState().applyBoardResponse(boardResp),
          },
        });
      } catch (err) {
        if (!cancelled) {
          useWorkbenchStore
            .getState()
            .setErrorBanner(err instanceof Error ? err.message : "Failed to connect pop-out");
        }
      }
    };

    void init();
    return () => {
      cancelled = true;
      sse?.close();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId, fetchSnapshot]);

  // Apply buffered minRev selection once snapshot catches up
  useEffect(() => {
    const buf = bufferedSelectionRef.current;
    if (!buf || !currentSnapshot) return;
    if (currentSnapshot.rev >= buf.minRev) {
      window.clearTimeout(buf.timer);
      bufferedSelectionRef.current = null;
      useWorkbenchStore.getState().setSelectedEntity(buf.entity);
      useWorkbenchStore.getState().setStaleNotice(null);
    }
  }, [currentSnapshot]);

  // Hardened BroadcastChannel sync with main tab
  useEffect(() => {
    if (!runId) return;

    const applyRemoteSelection = (minRev: number, entity: SelectedEntity | null) => {
      const st = useWorkbenchStore.getState();
      const snap = selectCurrentSnapshot(st);

      if (!entity) {
        st.setSelectedEntity(null);
        return;
      }

      // If user intentionally scrubbed to an earlier rev where entity doesn't exist, show quiet toast (§3.2)
      if (!st.isLiveLocked && snap && st.viewRev < minRev && !entityExistsInSnapshot(entity, snap)) {
        const label =
          entity.kind === "node"
            ? entity.nodeId
            : entity.kind === "leaf"
              ? entity.taxonId
              : entity.kind === "branch"
                ? entity.edgeKey
                : entity.borrowingIds[0] ?? "Entity";
        st.setStaleNotice({
          message: `${label} does not exist at rev ${st.viewRev}`,
          targetRev: minRev,
        });
        return;
      }

      // If SSE is catching up to minRev, buffer for up to 3s (§3.2)
      if (minRev > st.latestRev) {
        if (bufferedSelectionRef.current) {
          window.clearTimeout(bufferedSelectionRef.current.timer);
        }
        const timer = window.setTimeout(() => {
          bufferedSelectionRef.current = null;
          useWorkbenchStore.getState().setSelectedEntity(entity);
        }, 3000);
        bufferedSelectionRef.current = { minRev, entity, timer };
        return;
      }

      st.setSelectedEntity(entity);
    };

    const bridge = createPopoutSyncBridge({
      runId,
      ownerTabId,
      onMessage: (msg) => {
        const st = useWorkbenchStore.getState();
        switch (msg.type) {
          case "PING_POPOUT":
            bridge.send({ type: "HELLO", ts: Date.now() });
            break;
          case "SELECT_ENTITY":
            applyRemoteSelection(msg.minRev, msg.entity);
            break;
          case "VIEW_ON_TREE":
            if (msg.target.tab) st.setActiveTab(msg.target.tab);
            applyRemoteSelection(msg.minRev, msg.target.entity);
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
          default:
            break;
        }
      },
    });
    bridgeRef.current = bridge;
    bridge.send({ type: "HELLO", ts: Date.now() });

    const hb = window.setInterval(() => {
      bridge.send({ type: "HEARTBEAT", ts: Date.now() });
    }, 1200);

    const onUnload = () => {
      bridge.send({ type: "POPOUT_CLOSING", ts: Date.now() });
    };
    window.addEventListener("beforeunload", onUnload);

    return () => {
      window.removeEventListener("beforeunload", onUnload);
      window.clearInterval(hb);
      if (bufferedSelectionRef.current) {
        window.clearTimeout(bufferedSelectionRef.current.timer);
      }
      bridge.send({ type: "POPOUT_CLOSING", ts: Date.now() });
      bridge.close();
      bridgeRef.current = null;
    };
  }, [runId, ownerTabId, fetchSnapshot]);

  const handleSelect = (entity: SelectedEntity | null) => {
    store.setSelectedEntity(entity);
    bridgeRef.current?.send({
      type: "SELECT_ENTITY",
      minRev: store.viewRev,
      entity,
    });
  };

  const handleScrubRev = (rev: number | "live") => {
    const st = useWorkbenchStore.getState();
    st.setViewRev(rev);
    const targetRev = rev === "live" ? st.latestRev : rev;
    if (runId) {
      const key = snapshotCacheKey(st.activeStage, st.activeSubsessionId, targetRev);
      if (!st.snapshotsByKey[key]) {
        void fetchSnapshot(runId, {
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
  };

  const handleRequestDiff = async (
    fromRev: number,
    toRev: number,
    stage?: HierarchicalStage,
    subsessionId?: string | null,
  ) => {
    if (!runId) return;
    store.setDiffLoading(true);
    try {
      const diff = await apiClient.getRevisionDiff(runId, fromRev, toRev, {
        stage: stage ?? store.activeStage,
        subsessionId: subsessionId ?? store.activeSubsessionId,
      });
      store.setActiveDiff(diff);
    } finally {
      store.setDiffLoading(false);
    }
  };

  if (!runId) {
    return (
      <div className="flex h-full items-center justify-center p-6 text-xs text-[var(--fg-muted)]">
        Missing <code className="ipa-dsl mx-1">?run=&lt;run_id&gt;</code> parameter for pop-out tree.
      </div>
    );
  }

  const run = store.runDetail?.run;
  const canControlAgent = Boolean(
    run && !run.read_only && (!run.is_external || run.steering_unlocked),
  );

  return (
    <div className="flex h-full w-full flex-col overflow-hidden bg-[var(--bg)] text-[var(--fg)]">
      {/* Compact Pop-Out Header */}
      <header className="flex h-[40px] shrink-0 items-center justify-between border-b border-[var(--border)] bg-[var(--surface)] px-3 text-xs">
        <div className="flex items-center gap-2 min-w-0">
          <span className="truncate font-semibold">
            {run?.display_name ?? runId} — Tree Workbench
          </span>
          <span className="rounded-full bg-[var(--accent-focus-soft)] px-2 py-0.5 text-[10.5px] font-medium tabular-nums text-[var(--accent-focus)]">
            rev {store.viewRev}/{store.latestRev}
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              const next: ThemePreference = theme === "dark" ? "light" : "dark";
              setTheme(next);
              applyThemePreference(next, true);
            }}
            aria-label="Toggle theme"
            className="rounded border border-[var(--border)] p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)]"
          >
            {theme === "dark" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
          </button>
          <button
            type="button"
            onClick={() => window.close()}
            className="inline-flex items-center gap-1 rounded border border-[var(--border)] px-2 py-1 text-[11px] text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
          >
            <ArrowLeft className="h-3 w-3" />
            <span>Redock</span>
          </button>
        </div>
      </header>

      <div className="min-h-0 flex-1 overflow-hidden">
        <TreeWorkbench
          snapshot={currentSnapshot}
          latestRev={store.latestRev}
          viewRev={store.viewRev}
          hydratedSnapshotRev={store.hydratedSnapshotRev}
          liveBoardRev={store.liveBoardRev}
          isLiveLocked={store.isLiveLocked}
          runStatus={store.liveness?.status ?? run?.status}
          availableRevs={store.availableRevs}
          revisions={store.revisions}
          nodeRollups={store.nodeRollups}
          formsById={store.formsById}
          taxaById={store.taxaById}
          paradigms={store.paradigms}
          includeParadigms={store.includeParadigms}
          interventionsLog={[...store.deliveredInterventions, ...store.queuedInterventions]}
          substanceAudit={store.substanceAudit}
          hierarchical={store.hierarchical}
          activeStage={store.activeStage}
          activeSubsessionId={store.activeSubsessionId}
          activeTab={store.activeTab}
          selectedEntity={store.selectedEntity}
          activeDiff={store.activeDiff}
          diffLoading={store.diffLoading}
          layoutMode="popout"
          canControlAgent={canControlAgent}
          preferences={store.preferences}
          staleNotice={store.staleNotice}
          onTabChange={store.setActiveTab}
          onSelect={handleSelect}
          onScrubRev={handleScrubRev}
          onRequestDiff={(a, b, s, sub) => void handleRequestDiff(a, b, s, sub)}
          onCloseDiff={() => store.setActiveDiff(null)}
          onFocusAgent={(nids) => {
            if (canControlAgent) {
              void apiClient.focusNodes(runId, {
                node_ids: nids.slice(0, 4),
                subsession_id: store.activeSubsessionId,
              });
            }
          }}
          onInsertSteer={(text) => {
            bridgeRef.current?.send({ type: "STEER_DRAFT_INSERT", text });
          }}
          onJumpToStreamEvent={(q) => {
            bridgeRef.current?.send({ type: "JUMP_TO_EVENT", ...q });
          }}
          onSelectHierarchicalView={(stg, sub) => store.setActiveStage(stg, sub)}
          onPreferencesChange={store.updatePreferences}
          onDismissStaleNotice={() => store.setStaleNotice(null)}
        />
      </div>
    </div>
  );
}
