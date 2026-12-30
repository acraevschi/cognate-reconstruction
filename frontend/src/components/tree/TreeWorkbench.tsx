import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as Tabs from "@radix-ui/react-tabs";
import { AlertCircle, BookOpen, GitCompare, Network, ShieldAlert, X } from "lucide-react";
import { Group, Panel, Separator } from "react-resizable-panels";
import {
  DiagnosticsLedgerTab,
  InspectorShelf,
  LexiconCognatesTab,
  RevisionDiffPanel,
} from "@/components/inspectors";
import type { BorrowingOverlayGeometry } from "@/lib/borrowingLayout";
import { exportCladogramAsPng, exportCladogramAsSvg } from "@/lib/svgExport";
import { computeAutoCollapsedClades } from "@/lib/treeLayout";
import type {
  BorrowingChronologyWarning,
  TreeWorkbenchPreferences,
  TreeWorkbenchProps,
  WorkbenchTab,
} from "@/types/workbench";
import { CladogramSvg, type CladogramSvgHandle } from "./CladogramSvg";
import { HierarchicalStageBar } from "./HierarchicalStageBar";
import { RevisionScrubber } from "./RevisionScrubber";
import { TreeToolbar } from "./TreeToolbar";

export type { TreeWorkbenchProps } from "@/types/workbench";

const DEFAULT_PREFERENCES: TreeWorkbenchPreferences = {
  ruleDisplayMode: "ticks",
  contactDisplayMode: "markers",
  showClearedInherited: false,
  skipFocusOnlyRevs: true,
  publicationLightExport: true,
};

/**
 * Portable Phylogenetic Tree & Linguistic Workbench (§5.1–§5.6).
 *
 * STRICT PORTABILITY INVARIANT (§5.6):
 * Zero direct calls to fetch, EventSource, BroadcastChannel, or localStorage.
 * Reused identically across the standalone web workbench, `/tree` pop-out,
 * and the Phase-2 Antigravity MCP App side-pane bundle.
 */
export function TreeWorkbench({
  snapshot,
  latestRev,
  viewRev,
  hydratedSnapshotRev,
  liveBoardRev,
  isLiveLocked,
  runStatus,
  availableRevs,
  revisions = [],
  nodeRollups,
  formsById,
  taxaById,
  paradigms = [],
  includeParadigms = false,
  interventionsLog = [],
  substanceAudit = null,
  hierarchical = null,
  activeStage = "single",
  activeSubsessionId = null,
  activeTab,
  selectedEntity,
  activeDiff = null,
  diffLoading = false,
  layoutMode = "inline",
  canControlAgent = false,
  preferences: propPreferences,
  loadingMessage = null,
  staleNotice = null,
  onTabChange,
  onSelect,
  onScrubRev,
  onRequestDiff,
  onCloseDiff,
  onFocusAgent,
  onInsertSteer,
  onPopout,
  onJumpToStreamEvent,
  onSelectHierarchicalView,
  onPreferencesChange,
  onDismissStaleNotice,
}: TreeWorkbenchProps) {
  const svgHandleRef = useRef<CladogramSvgHandle | null>(null);

  // Local fallback preferences when host does not control them (zero localStorage)
  const [localPrefs, setLocalPrefs] = useState<TreeWorkbenchPreferences>(DEFAULT_PREFERENCES);
  const prefs: TreeWorkbenchPreferences = useMemo(
    () => ({ ...localPrefs, ...propPreferences }),
    [localPrefs, propPreferences],
  );

  const handlePrefsChange = useCallback(
    (patch: Partial<TreeWorkbenchPreferences>) => {
      setLocalPrefs((prev) => ({ ...prev, ...patch }));
      onPreferencesChange?.(patch);
    },
    [onPreferencesChange],
  );

  // Clade collapsing state (auto-collapse > 25 leaves in Stitched Full Tree §5.1)
  const [collapsedNodeIds, setCollapsedNodeIds] = useState<Set<string>>(() => new Set());
  const autoCollapsedKeyRef = useRef<string>("");

  useEffect(() => {
    if (!snapshot) return;
    const key = `${activeStage}:${activeSubsessionId ?? ""}:${Object.keys(snapshot.nodes).length}`;
    if (autoCollapsedKeyRef.current !== key) {
      autoCollapsedKeyRef.current = key;
      const auto = computeAutoCollapsedClades(snapshot, 25);
      setCollapsedNodeIds(auto);
    }
  }, [snapshot, activeStage, activeSubsessionId]);

  const toggleCollapseNode = useCallback((nodeId: string) => {
    setCollapsedNodeIds((prev) => {
      const next = new Set(prev);
      if (next.has(nodeId)) next.delete(nodeId);
      else next.add(nodeId);
      return next;
    });
  }, []);

  const expandAllClades = useCallback(() => {
    setCollapsedNodeIds(new Set());
  }, []);

  // Track Inspector Shelf collapse state
  const [shelfCollapsed, setShelfCollapsed] = useState(false);

  // Track Diff overlay state
  const [diffOpen, setDiffOpen] = useState(false);
  const [diffRange, setDiffRange] = useState<{ from: number; to: number }>({
    from: 0,
    to: Math.max(0, latestRev),
  });

  useEffect(() => {
    if (activeDiff) {
      setDiffOpen(true);
      setDiffRange({ from: activeDiff.from_rev, to: activeDiff.to_rev });
    }
  }, [activeDiff]);

  const handleOpenDiff = useCallback(
    (fromRev: number, toRev: number) => {
      setDiffRange({ from: fromRev, to: toRev });
      setDiffOpen(true);
      onRequestDiff?.(fromRev, toRev, activeStage, activeSubsessionId);
    },
    [onRequestDiff, activeStage, activeSubsessionId],
  );

  const handleCloseDiff = useCallback(() => {
    setDiffOpen(false);
    onCloseDiff?.();
  }, [onCloseDiff]);

  // Borrowing geometry computed inside CladogramSvg (shared with BorrowingInspector & DiagnosticsTab)
  const [borrowingGeometry, setBorrowingGeometry] =
    useState<BorrowingOverlayGeometry | null>(null);

  const borrowingWarnings = useMemo(() => {
    if (!borrowingGeometry) return [];
    const list: {
      bundleKey: string;
      donor: string;
      recipientNodeId: string;
      warning: BorrowingChronologyWarning;
    }[] = [];
    for (const bundle of borrowingGeometry.bundles) {
      for (const warning of bundle.warnings) {
        if (warning.severity !== "info") {
          list.push({
            bundleKey: bundle.bundleKey,
            donor: bundle.donor,
            recipientNodeId: bundle.recipientNodeId,
            warning,
          });
        }
      }
    }
    return list;
  }, [borrowingGeometry]);

  // Responsive check for Pop-out side column (>= 1150px) vs inline bottom shelf
  const [widePopout, setWidePopout] = useState<boolean>(
    () =>
      layoutMode === "popout" &&
      typeof window !== "undefined" &&
      window.innerWidth >= 1150,
  );

  useEffect(() => {
    if (layoutMode !== "popout" || typeof window === "undefined") {
      setWidePopout(false);
      return;
    }
    const onResize = () => setWidePopout(window.innerWidth >= 1150);
    onResize();
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, [layoutMode]);

  const totalLeafCount = useMemo(
    () => (snapshot ? Object.values(snapshot.nodes).filter((n) => n.is_leaf).length : 0),
    [snapshot],
  );

  const denseMacroMode = activeStage === "stitched" && totalLeafCount > 25;

  const diagnosticAlertCount = useMemo(() => {
    if (!snapshot) return 0;
    return snapshot.open_diagnostics.length + borrowingWarnings.length;
  }, [snapshot, borrowingWarnings.length]);

  const handleExportSvg = useCallback(
    (publicationLight: boolean) => {
      const svgEl = svgHandleRef.current?.getSvgElement();
      if (!svgEl) return;
      exportCladogramAsSvg(svgEl, `cladogram_rev${viewRev}.svg`, { publicationLight });
    },
    [viewRev],
  );

  const handleExportPng = useCallback(
    (publicationLight: boolean) => {
      const svgEl = svgHandleRef.current?.getSvgElement();
      if (!svgEl) return;
      void exportCladogramAsPng(svgEl, `cladogram_rev${viewRev}.png`, { publicationLight });
    },
    [viewRev],
  );

  const effectiveRevs = useMemo(() => {
    if (availableRevs && availableRevs.length > 0) return availableRevs;
    return Array.from({ length: Math.max(1, latestRev + 1) }, (_, i) => i);
  }, [availableRevs, latestRev]);

  const inspectorProps =
    snapshot && selectedEntity
      ? {
          snapshot,
          selectedEntity,
          layoutMode: widePopout ? ("popout" as const) : layoutMode,
          collapsed: shelfCollapsed,
          onToggleCollapse: () => setShelfCollapsed((c) => !c),
          onClose: () => onSelect?.(null),
          nodeRollups,
          formsById,
          taxaById,
          paradigms,
          includeParadigms,
          bundledBorrowings: borrowingGeometry?.bundlesByKey,
          canControlAgent,
          isNodeCollapsed: (nid: string) => collapsedNodeIds.has(nid),
          onToggleNodeCollapse: toggleCollapseNode,
          onSelect,
          onFocusAgent,
          onInsertSteer,
          onJumpToStreamEvent,
          onSelectHierarchicalView,
        }
      : null;

  return (
    <div className="flex h-full w-full flex-col overflow-hidden bg-[var(--bg)] text-[var(--fg)]">
      {/* Top Workbench Tabs */}
      <Tabs.Root
        value={activeTab}
        onValueChange={(v) => onTabChange?.(v as WorkbenchTab)}
        className="flex h-full min-h-0 flex-col"
      >
        {/* Merged slim 40px single bar: Tabs on left, Fit / View ▾ / Pop out ↗ on right */}
        <div className="flex h-[40px] shrink-0 items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--surface)] px-2.5">
          <Tabs.List className="flex h-full items-center gap-1" aria-label="Workbench views">
            <Tabs.Trigger
              value="tree"
              className="inline-flex h-full items-center gap-1.5 border-b-2 border-transparent px-2 text-xs font-medium text-[var(--fg-muted)] transition-colors hover:text-[var(--fg)] data-[state=active]:border-[var(--accent-focus)] data-[state=active]:text-[var(--fg)]"
            >
              <Network className="h-3.5 w-3.5" />
              <span>Tree</span>
            </Tabs.Trigger>
            <Tabs.Trigger
              value="lexicon"
              className="inline-flex h-full items-center gap-1.5 border-b-2 border-transparent px-2 text-xs font-medium text-[var(--fg-muted)] transition-colors hover:text-[var(--fg)] data-[state=active]:border-[var(--accent-focus)] data-[state=active]:text-[var(--fg)]"
            >
              <BookOpen className="h-3.5 w-3.5" />
              <span>Lexicon</span>
            </Tabs.Trigger>
            <Tabs.Trigger
              value="diagnostics"
              className="inline-flex h-full items-center gap-1.5 border-b-2 border-transparent px-2 text-xs font-medium text-[var(--fg-muted)] transition-colors hover:text-[var(--fg)] data-[state=active]:border-[var(--accent-focus)] data-[state=active]:text-[var(--fg)]"
            >
              <ShieldAlert className="h-3.5 w-3.5" />
              <span>Diagnostics</span>
              {diagnosticAlertCount > 0 && (
                <span className="rounded-full bg-[var(--accent-attention-soft)] px-1.5 py-0 text-[10px] font-semibold tabular-nums text-[var(--accent-attention)]">
                  {diagnosticAlertCount}
                </span>
              )}
            </Tabs.Trigger>
          </Tabs.List>

          <div className="flex items-center gap-1.5">
            {diffOpen && (
              <button
                type="button"
                onClick={handleCloseDiff}
                className="inline-flex items-center gap-1 rounded border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-2 py-0.5 text-[11px] font-medium text-[var(--fg)]"
              >
                <GitCompare className="h-3 w-3 text-[var(--accent-focus)]" />
                <span>
                  Diff rev {diffRange.from} → {diffRange.to}
                </span>
                <X className="h-3 w-3" />
              </button>
            )}

            {activeTab === "tree" && (
              <TreeToolbar
                preferences={prefs}
                layoutMode={layoutMode}
                hasCollapsedClades={collapsedNodeIds.size > 0}
                onFit={() => svgHandleRef.current?.fitToView()}
                onResetZoom={() => svgHandleRef.current?.resetZoom()}
                onExpandAllClades={expandAllClades}
                onPreferencesChange={handlePrefsChange}
                onExportSvg={handleExportSvg}
                onExportPng={handleExportPng}
                onPopout={onPopout}
              />
            )}
          </div>
        </div>

        {/* Hierarchical 4-View Stage Selector (> 15 Taxa §5.1) */}
        {hierarchical?.is_hierarchical && (
          <HierarchicalStageBar
            hierarchical={hierarchical}
            activeStage={activeStage}
            activeSubsessionId={activeSubsessionId}
            onSelectView={(s, sub) => onSelectHierarchicalView?.(s, sub)}
          />
        )}

        {/* Stale selection toast (§3.2) */}
        {staleNotice && (
          <div
            role="status"
            aria-live="polite"
            className="flex items-center justify-between gap-2 border-b border-[var(--accent-attention)]/35 bg-[var(--accent-attention-soft)] px-3 py-1.5 text-xs text-[var(--fg)]"
          >
            <span className="flex items-center gap-1.5">
              <AlertCircle className="h-3.5 w-3.5 text-[var(--accent-attention)]" />
              <span>{staleNotice.message}</span>
            </span>
            <div className="flex items-center gap-2">
              {typeof staleNotice.targetRev === "number" && onScrubRev && (
                <button
                  type="button"
                  onClick={() => {
                    onScrubRev(staleNotice.targetRev!);
                    onDismissStaleNotice?.();
                  }}
                  className="rounded border border-[var(--border-strong)] bg-[var(--surface)] px-2 py-0.5 text-[11px] font-medium"
                >
                  Jump to rev {staleNotice.targetRev}
                </button>
              )}
              {onDismissStaleNotice && (
                <button
                  type="button"
                  onClick={onDismissStaleNotice}
                  aria-label="Dismiss notice"
                  className="text-[var(--fg-muted)] hover:text-[var(--fg)]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          </div>
        )}

        {/* Tab 1: Interactive Tree + Docked Bottom Shelf (or 400px right column in pop-out) */}
        <Tabs.Content
          value="tree"
          className="flex min-h-0 flex-1 flex-col overflow-hidden data-[state=inactive]:hidden"
        >
          <div className="relative flex min-h-0 flex-1 overflow-hidden">
            {diffOpen ? (
              <div className="h-full w-full overflow-y-auto bg-[var(--surface)]">
                <RevisionDiffPanel
                  diff={activeDiff}
                  loading={diffLoading}
                  availableRevs={effectiveRevs}
                  fromRev={diffRange.from}
                  toRev={diffRange.to}
                  onChangeRange={(fromR, toR) => {
                    setDiffRange({ from: fromR, to: toR });
                    onRequestDiff?.(fromR, toR, activeStage, activeSubsessionId);
                  }}
                  onClose={handleCloseDiff}
                  onSelect={(ent) => {
                    handleCloseDiff();
                    onSelect?.(ent);
                  }}
                />
              </div>
            ) : !snapshot ? (
              <div className="flex h-full w-full flex-col items-center justify-center gap-2 bg-[var(--tree-canvas-bg)] p-6 text-center text-xs text-[var(--fg-muted)]">
                <div className="h-5 w-5 animate-spin rounded-full border-2 border-[var(--border-strong)] border-t-[var(--accent-focus)]" />
                <p>{loadingMessage ?? "Hydrating workspace snapshot…"}</p>
              </div>
            ) : widePopout ? (
              /* Full-screen Pop-Out (>=1150px): non-overlapping 400px right flex sibling (§2.4, §5.5) */
              <div className="flex h-full w-full min-h-0">
                <div className="min-w-0 flex-1">
                  <CladogramSvg
                    ref={svgHandleRef}
                    snapshot={snapshot}
                    nodeRollups={nodeRollups}
                    taxaById={taxaById}
                    ruleDisplayMode={prefs.ruleDisplayMode}
                    contactDisplayMode={prefs.contactDisplayMode}
                    showClearedInherited={prefs.showClearedInherited}
                    collapsedNodeIds={collapsedNodeIds}
                    selectedEntity={selectedEntity}
                    denseMacroMode={denseMacroMode}
                    inspectorOpen={Boolean(inspectorProps && !shelfCollapsed)}
                    onSelect={(ent) => onSelect?.(ent)}
                    onToggleCollapse={toggleCollapseNode}
                    onBorrowingGeometryChange={setBorrowingGeometry}
                  />
                </div>
                {inspectorProps && (
                  <div className="w-[400px] shrink-0 border-l border-[var(--border)] bg-[var(--surface)]">
                    <InspectorShelf {...inspectorProps} />
                  </div>
                )}
              </div>
            ) : inspectorProps && !shelfCollapsed ? (
              /* Inline Mode: Resizable Docked Bottom Inspector Shelf (~42% height, 100% width §2.4, §5.5) */
              <Group orientation="vertical" className="h-full w-full">
                <Panel defaultSize="58%" minSize="28%">
                  <CladogramSvg
                    ref={svgHandleRef}
                    snapshot={snapshot}
                    nodeRollups={nodeRollups}
                    taxaById={taxaById}
                    ruleDisplayMode={prefs.ruleDisplayMode}
                    contactDisplayMode={prefs.contactDisplayMode}
                    showClearedInherited={prefs.showClearedInherited}
                    collapsedNodeIds={collapsedNodeIds}
                    selectedEntity={selectedEntity}
                    denseMacroMode={denseMacroMode}
                    inspectorOpen={true}
                    onSelect={(ent) => onSelect?.(ent)}
                    onToggleCollapse={toggleCollapseNode}
                    onBorrowingGeometryChange={setBorrowingGeometry}
                  />
                </Panel>
                <Separator className="h-1.5 cursor-row-resize border-y border-[var(--border)] bg-[var(--surface-subtle)] hover:bg-[var(--border-strong)]" />
                <Panel defaultSize="42%" minSize="22%" maxSize="68%">
                  <InspectorShelf {...inspectorProps} />
                </Panel>
              </Group>
            ) : (
              /* No entity selected or shelf collapsed */
              <div className="flex h-full w-full flex-col">
                <div className="min-h-0 flex-1">
                  <CladogramSvg
                    ref={svgHandleRef}
                    snapshot={snapshot}
                    nodeRollups={nodeRollups}
                    taxaById={taxaById}
                    ruleDisplayMode={prefs.ruleDisplayMode}
                    contactDisplayMode={prefs.contactDisplayMode}
                    showClearedInherited={prefs.showClearedInherited}
                    collapsedNodeIds={collapsedNodeIds}
                    selectedEntity={selectedEntity}
                    denseMacroMode={denseMacroMode}
                    inspectorOpen={false}
                    onSelect={(ent) => onSelect?.(ent)}
                    onToggleCollapse={toggleCollapseNode}
                    onBorrowingGeometryChange={setBorrowingGeometry}
                  />
                </div>
                {inspectorProps && shelfCollapsed && (
                  <div className="border-t border-[var(--border)] bg-[var(--surface)]">
                    <InspectorShelf {...inspectorProps} />
                  </div>
                )}
              </div>
            )}
          </div>

          <RevisionScrubber
            viewRev={viewRev}
            latestRev={latestRev}
            hydratedSnapshotRev={hydratedSnapshotRev}
            liveBoardRev={liveBoardRev}
            isLiveLocked={isLiveLocked}
            runStatus={runStatus}
            availableRevs={effectiveRevs}
            revisions={revisions}
            skipFocusOnlyRevs={prefs.skipFocusOnlyRevs}
            onToggleSkipFocus={(next) => handlePrefsChange({ skipFocusOnlyRevs: next })}
            onScrubRev={(rev) => onScrubRev?.(rev)}
            onOpenDiff={handleOpenDiff}
          />
        </Tabs.Content>

        {/* Tab 2: Lexicon & Cognates */}
        <Tabs.Content
          value="lexicon"
          className="min-h-0 flex-1 overflow-y-auto bg-[var(--bg)] data-[state=inactive]:hidden"
        >
          {snapshot ? (
            <LexiconCognatesTab
              snapshot={snapshot}
              formsById={formsById}
              paradigms={paradigms}
              includeParadigms={includeParadigms}
              onSelect={(ent) => {
                onSelect?.(ent);
                if (ent) onTabChange?.("tree");
              }}
            />
          ) : (
            <div className="p-6 text-xs text-[var(--fg-muted)]">
              {loadingMessage ?? "Waiting for workspace snapshot…"}
            </div>
          )}
        </Tabs.Content>

        {/* Tab 3: Diagnostics & Ledger */}
        <Tabs.Content
          value="diagnostics"
          className="min-h-0 flex-1 overflow-y-auto bg-[var(--bg)] data-[state=inactive]:hidden"
        >
          {snapshot ? (
            <DiagnosticsLedgerTab
              snapshot={snapshot}
              interventionsLog={interventionsLog}
              substanceAudit={substanceAudit}
              borrowingWarnings={borrowingWarnings}
              onSelect={(ent) => {
                onSelect?.(ent);
                if (ent) onTabChange?.("tree");
              }}
            />
          ) : (
            <div className="p-6 text-xs text-[var(--fg-muted)]">
              {loadingMessage ?? "Waiting for workspace snapshot…"}
            </div>
          )}
        </Tabs.Content>
      </Tabs.Root>
    </div>
  );
}
