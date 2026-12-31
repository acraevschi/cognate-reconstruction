import React, { useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import { select } from "d3-selection";
import { zoom, zoomIdentity, type ZoomBehavior, type ZoomTransform } from "d3-zoom";
import { computeBorrowingBundles, type BorrowingOverlayGeometry } from "@/lib/borrowingLayout";
import {
  computeCladogramLayout,
  rectangularElbowPath,
  type CladogramLayout,
  type LayoutEdge,
  type LayoutNode,
} from "@/lib/treeLayout";
import type {
  BundledBorrowing,
  ContactDisplayMode,
  RuleDisplayMode,
  SelectedEntity,
} from "@/types/workbench";
import type {
  NodeBoardRollup,
  TaxonSpec,
  WorkspaceSnapshot,
} from "@/types/workspace";
import { BranchRulesLayer } from "./BranchRulesLayer";
import { BorrowingsLayer } from "./BorrowingsLayer";

export interface CladogramSvgHandle {
  fitToView: () => void;
  resetZoom: () => void;
  getSvgElement: () => SVGSVGElement | null;
}

export interface CladogramSvgProps {
  snapshot: WorkspaceSnapshot;
  nodeRollups?: Record<string, NodeBoardRollup>;
  taxaById?: Record<string, TaxonSpec>;
  ruleDisplayMode: RuleDisplayMode;
  contactDisplayMode: ContactDisplayMode;
  showClearedInherited: boolean;
  collapsedNodeIds: ReadonlySet<string>;
  selectedEntity: SelectedEntity | null;
  denseMacroMode?: boolean;
  /** Unoccluded height hint for auto-panning when Bottom Inspector Shelf is open */
  inspectorOpen?: boolean;
  onSelect: (entity: SelectedEntity | null) => void;
  onToggleCollapse: (nodeId: string) => void;
  onBorrowingGeometryChange?: (geometry: BorrowingOverlayGeometry) => void;
}

function nodeRingStyle(
  node: LayoutNode,
  rollup: NodeBoardRollup | undefined,
  lexiconStatus: string | undefined,
): { strokeDasharray?: string; stroke: string; hasCheck: boolean; hasAttentionDot: boolean } {
  const status = lexiconStatus ?? rollup?.proto_status ?? "unstarted";
  switch (status) {
    case "finalized":
      return { stroke: "var(--accent-focus)", hasCheck: true, hasAttentionDot: false };
    case "verified":
      return { stroke: "var(--accent-focus)", hasCheck: false, hasAttentionDot: false };
    case "needs_revision":
      return {
        stroke: "var(--accent-attention)",
        strokeDasharray: "4 2",
        hasCheck: false,
        hasAttentionDot: true,
      };
    case "draft":
      return {
        stroke: "var(--fg)",
        strokeDasharray: "4 2.5",
        hasCheck: false,
        hasAttentionDot: false,
      };
    default:
      // unstarted
      return {
        stroke: "var(--fg-muted)",
        strokeDasharray: "1.6 2.4",
        hasCheck: false,
        hasAttentionDot: false,
      };
  }
}

/**
 * Interactive pan/zoom horizontal rectangular SVG cladogram (§5.2–§5.4).
 * Pure presentational + d3-zoom component — ZERO fetch/EventSource/BroadcastChannel/localStorage.
 */
export const CladogramSvg = React.forwardRef<CladogramSvgHandle, CladogramSvgProps>(
  function CladogramSvg(
    {
      snapshot,
      nodeRollups,
      taxaById,
      ruleDisplayMode,
      contactDisplayMode,
      showClearedInherited,
      collapsedNodeIds,
      selectedEntity,
      denseMacroMode = false,
      inspectorOpen = false,
      onSelect,
      onToggleCollapse,
      onBorrowingGeometryChange,
    },
    ref,
  ) {
    const containerRef = useRef<HTMLDivElement | null>(null);
    const svgRef = useRef<SVGSVGElement | null>(null);
    const zoomBehaviorRef = useRef<ZoomBehavior<SVGSVGElement, unknown> | null>(null);

    const [viewport, setViewport] = useState({ width: 760, height: 480 });
    const [transform, setTransform] = useState<ZoomTransform>(zoomIdentity);
    const userAdjustedZoomRef = useRef(false);
    const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
    const [hoveredEdgeKey, setHoveredEdgeKey] = useState<string | null>(null);
    const [hoveredBundleKey, setHoveredBundleKey] = useState<string | null>(null);

    // Measure container responsively without causing layout loops
    useEffect(() => {
      const el = containerRef.current;
      if (!el) return;
      const update = () => {
        const rect = el.getBoundingClientRect();
        if (rect.width > 40 && rect.height > 40) {
          setViewport((prev) =>
            Math.abs(prev.width - rect.width) > 4 || Math.abs(prev.height - rect.height) > 4
              ? { width: Math.round(rect.width), height: Math.round(rect.height) }
              : prev,
          );
        }
      };
      update();
      const ro = new ResizeObserver(update);
      ro.observe(el);
      return () => ro.disconnect();
    }, []);

    const layout: CladogramLayout = useMemo(
      () =>
        computeCladogramLayout(snapshot, {
          viewportWidth: viewport.width,
          viewportHeight: viewport.height,
          collapsedNodeIds,
          denseMacroMode,
          showExternalRail: false,
        }),
      [snapshot, viewport.width, viewport.height, collapsedNodeIds, denseMacroMode],
    );

    const borrowingGeometry = useMemo(
      () =>
        computeBorrowingBundles(snapshot, layout, {
          includeClearedInherited: showClearedInherited,
        }),
      [snapshot, layout, showClearedInherited],
    );

    useEffect(() => {
      onBorrowingGeometryChange?.(borrowingGeometry);
    }, [borrowingGeometry, onBorrowingGeometryChange]);

    const focusedNodeIds = useMemo(
      () => new Set(snapshot.active_focus_node_ids ?? ["Root"]),
      [snapshot.active_focus_node_ids],
    );

    // Setup d3-zoom (0.25x..4.0x)
    useEffect(() => {
      const svg = svgRef.current;
      if (!svg) return;
      const behavior = zoom<SVGSVGElement, unknown>()
        .scaleExtent([0.25, 4.0])
        .on("zoom", (event) => {
          if (event.sourceEvent) {
            userAdjustedZoomRef.current = true;
          }
          setTransform(event.transform);
        });
      zoomBehaviorRef.current = behavior;
      select(svg).call(behavior);
      return () => {
        select(svg).on(".zoom", null);
      };
    }, []);

    const fitToView = () => {
      const svg = svgRef.current;
      const behavior = zoomBehaviorRef.current;
      if (!svg || !behavior) return;
      userAdjustedZoomRef.current = false;
      const pad = 16;
      const scaleX = (viewport.width - pad * 2) / Math.max(layout.width, 1);
      const scaleY = (viewport.height - pad * 2) / Math.max(layout.height, 1);
      const k = Math.max(0.25, Math.min(1.15, Math.min(scaleX, scaleY)));
      const tx = (viewport.width - layout.width * k) / 2;
      const ty = (viewport.height - layout.height * k) / 2;
      select(svg).call(behavior.transform, zoomIdentity.translate(tx, ty).scale(k));
    };

    const resetZoom = () => {
      const svg = svgRef.current;
      const behavior = zoomBehaviorRef.current;
      if (!svg || !behavior) return;
      userAdjustedZoomRef.current = false;
      select(svg).call(behavior.transform, zoomIdentity);
    };

    // Auto-fit cladogram cleanly into container until the user manually pans/zooms
    useEffect(() => {
      if (userAdjustedZoomRef.current) return;
      fitToView();
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [viewport.width, viewport.height, layout.width, layout.height, layout.maxDepth]);

    useImperativeHandle(ref, () => ({
      fitToView,
      resetZoom,
      getSvgElement: () => svgRef.current,
    }));

    // Auto-pan selected node/branch into unoccluded canvas rectangle (§2.4, §5.2)
    useEffect(() => {
      if (!selectedEntity) return;
      const svg = svgRef.current;
      const behavior = zoomBehaviorRef.current;
      if (!svg || !behavior) return;

      let targetX: number | null = null;
      let targetY: number | null = null;
      if (selectedEntity.kind === "node") {
        const ln = layout.nodesById[selectedEntity.nodeId];
        if (ln) {
          targetX = ln.x;
          targetY = ln.y;
        }
      } else if (selectedEntity.kind === "leaf") {
        const ln = layout.nodesById[selectedEntity.taxonId];
        if (ln) {
          targetX = ln.x;
          targetY = ln.y;
        }
      } else if (selectedEntity.kind === "branch") {
        const edge = layout.edgesByKey[selectedEntity.edgeKey];
        if (edge) {
          targetX = (edge.horizontalStartX + edge.horizontalEndX) / 2;
          targetY = edge.horizontalY;
        }
      }
      if (targetX === null || targetY === null) return;

      const screenX = targetX * transform.k + transform.x;
      const screenY = targetY * transform.k + transform.y;
      const margin = 44;
      const inView =
        screenX >= margin &&
        screenX <= viewport.width - margin &&
        screenY >= margin &&
        screenY <= viewport.height - margin;

      if (!inView) {
        const nextX = viewport.width * 0.5 - targetX * transform.k;
        const nextY = viewport.height * (inspectorOpen ? 0.45 : 0.5) - targetY * transform.k;
        select(svg).call(
          behavior.transform,
          zoomIdentity.translate(nextX, nextY).scale(transform.k),
        );
      }
      // Only trigger when selectedEntity or inspectorOpen changes
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [selectedEntity, inspectorOpen]);

    // Keyboard shortcut: 'R' resets zoom when focus is inside canvas
    const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
      if (e.key === "r" || e.key === "R") {
        if (
          document.activeElement?.tagName !== "INPUT" &&
          document.activeElement?.tagName !== "TEXTAREA"
        ) {
          e.preventDefault();
          resetZoom();
        }
      }
    };

    const handleSelectRule = (edge: LayoutEdge, ruleId?: string) => {
      onSelect({
        kind: "branch",
        parentId: edge.parentId,
        childId: edge.childId,
        edgeKey: edge.edgeKey,
        ruleId,
      });
    };

    const handleSelectBundle = (bundle: BundledBorrowing) => {
      onSelect({
        kind: "borrowing",
        bundleKey: bundle.bundleKey,
        borrowingIds: bundle.items.map((i) => i.borrowing_id),
      });
    };

    return (
      <div
        ref={containerRef}
        tabIndex={0}
        onKeyDown={handleKeyDown}
        className="relative h-full w-full overflow-hidden bg-[var(--tree-canvas-bg)] focus:outline-none"
        aria-label="Phylogenetic cladogram canvas"
      >
        <svg
          ref={svgRef}
          className="h-full w-full cursor-grab active:cursor-grabbing select-none"
          viewBox={`0 0 ${viewport.width} ${viewport.height}`}
          onClick={() => onSelect(null)}
        >
          <g transform={`translate(${transform.x}, ${transform.y}) scale(${transform.k})`}>
            {/* 1. Rectangular elbow branches with wide invisible 16px hit targets (§1.3, §5.2) */}
            <g className="tree-branches">
              {layout.edges.map((edge) => {
                const d = rectangularElbowPath(edge);
                const isSelected =
                  selectedEntity?.kind === "branch" &&
                  selectedEntity.edgeKey === edge.edgeKey;
                const isFocusedEdge =
                  focusedNodeIds.has(edge.childId) || focusedNodeIds.has(edge.parentId);
                const isHovered = hoveredEdgeKey === edge.edgeKey;

                return (
                  <g
                    key={edge.edgeKey}
                    className="cursor-pointer"
                    onMouseEnter={() => setHoveredEdgeKey(edge.edgeKey)}
                    onMouseLeave={() => setHoveredEdgeKey(null)}
                    onClick={(e) => {
                      e.stopPropagation();
                      handleSelectRule(edge);
                    }}
                  >
                    {/* Wide 16px invisible hit path */}
                    <path d={d} fill="none" stroke="transparent" strokeWidth={16} />
                    {/* Visible quiet neutral ink branch (1.25px default, 2.2px selected/focused) */}
                    <path
                      d={d}
                      fill="none"
                      stroke={
                        isSelected
                          ? "var(--accent-focus)"
                          : isHovered
                            ? "var(--fg)"
                            : isFocusedEdge
                              ? "var(--fg)"
                              : "var(--fg-muted)"
                      }
                      strokeWidth={isSelected ? 2.4 : isHovered ? 1.9 : 1.25}
                      style={{
                        transition: "d 300ms ease, stroke 150ms ease, stroke-width 150ms ease",
                      }}
                    />
                  </g>
                );
              })}
            </g>

            {/* 2. Ordered Sound-Change Rules (Ticks + Summary Badge / Focus Lens / Compact Chips) */}
            <BranchRulesLayer
              edges={layout.edges}
              ruleDisplayMode={ruleDisplayMode}
              selectedEntity={selectedEntity}
              hoveredEdgeKey={hoveredEdgeKey}
              focusedNodeIds={focusedNodeIds}
              denseMacroMode={denseMacroMode}
              onSelectRule={handleSelectRule}
            />

            {/* 3. Bundled Relative-Chronology Borrowings + External Contact Rail + On-Demand Bézier Arcs */}
            <BorrowingsLayer
              layout={layout}
              geometry={borrowingGeometry}
              contactDisplayMode={contactDisplayMode}
              selectedEntity={selectedEntity}
              hoveredBundleKey={hoveredBundleKey}
              hoveredNodeId={hoveredNodeId}
              hoveredEdgeKey={hoveredEdgeKey}
              onHoverBundle={setHoveredBundleKey}
              onSelectBundle={handleSelectBundle}
            />

            {/* 4. Keyed Tree Nodes (stable nodeId keys for smooth 300ms polytomy -> clade morphing) */}
            <g className="tree-nodes">
              {layout.nodes.map((ln) => {
                const rollup = nodeRollups?.[ln.nodeId];
                const lexicon = snapshot.node_proto_lexicons[ln.nodeId];
                const taxonSpec = taxaById?.[ln.nodeId];
                const isPromotedLeaf =
                  ln.isLeaf &&
                  (taxonSpec?.origin === "llm_reconstructed" ||
                    rollup?.input_taxon_origin === "llm_reconstructed");
                const isHumanSteered = ln.node.origin === "human_steered";
                const isFocused = focusedNodeIds.has(ln.nodeId);
                const isSelected =
                  (selectedEntity?.kind === "node" && selectedEntity.nodeId === ln.nodeId) ||
                  (selectedEntity?.kind === "leaf" && selectedEntity.taxonId === ln.nodeId);
                const ring = nodeRingStyle(ln, rollup, lexicon?.status);
                const fitPct =
                  lexicon?.forward_exact_match_rate !== undefined &&
                  lexicon?.forward_exact_match_rate !== null
                    ? Math.round(lexicon.forward_exact_match_rate * 100)
                    : rollup?.forward_fit_pct !== undefined && rollup?.forward_fit_pct !== null
                      ? Math.round(rollup.forward_fit_pct)
                      : null;

                return (
                  <g
                    key={ln.nodeId}
                    transform={`translate(${ln.x}, ${ln.y})`}
                    style={{ transition: "transform 300ms ease" }}
                    className="cursor-pointer"
                    onMouseEnter={() => setHoveredNodeId(ln.nodeId)}
                    onMouseLeave={() => setHoveredNodeId(null)}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelect(
                        ln.isLeaf
                          ? { kind: "leaf", taxonId: ln.nodeId }
                          : { kind: "node", nodeId: ln.nodeId },
                      );
                    }}
                  >
                    {/* Full canonical ID tooltip (especially useful when shared dataset prefix is stripped) */}
                    {ln.isLeaf && <title>{ln.nodeId}</title>}

                    {/* Wide r=15 invisible hit target (§1.3) */}
                    <circle r={15} fill="transparent" />

                    {/* Selected halo ring */}
                    {isSelected && (
                      <circle
                        r={10.5}
                        fill="var(--accent-focus-soft)"
                        stroke="var(--accent-focus)"
                        strokeWidth={1.5}
                      />
                    )}

                    {/* Human-steered outer double ring in --accent-human (§2.2) */}
                    {isHumanSteered && (
                      <circle
                        r={8.5}
                        fill="none"
                        stroke="var(--accent-human)"
                        strokeWidth={1.3}
                      />
                    )}

                    {/* Node Glyph (Redundant shape + hue encoding §2.2) */}
                    {ln.isLeaf ? (
                      isPromotedLeaf ? (
                        <g>
                          {/* Promoted Stage-2 Clade leaf: diamond-in-circle */}
                          <circle
                            r={6}
                            fill="var(--tree-canvas-bg)"
                            stroke="var(--fg)"
                            strokeWidth={1.4}
                          />
                          <polygon points="0,-3.6 3.6,0 0,3.6 -3.6,0" fill="var(--fg)" />
                        </g>
                      ) : (
                        /* Attested leaf taxon: solid ink circle */
                        <circle
                          r={4.5}
                          fill="var(--fg)"
                          stroke="var(--tree-canvas-bg)"
                          strokeWidth={1.2}
                        />
                      )
                    ) : (
                      /* Internal proto-node: hollow circle with status stroke */
                      <g>
                        <circle
                          r={6}
                          fill="var(--tree-canvas-bg)"
                          stroke={ring.stroke}
                          strokeWidth={1.7}
                          strokeDasharray={ring.strokeDasharray}
                        />
                        {ring.hasCheck && (
                          <path
                            d="M -2.5 0.2 L -0.7 2.1 L 2.8 -2"
                            fill="none"
                            stroke="var(--accent-focus)"
                            strokeWidth={1.4}
                            strokeLinecap="round"
                            strokeLinejoin="round"
                          />
                        )}
                        {ring.hasAttentionDot && (
                          <circle r={2.2} fill="var(--accent-attention)" />
                        )}
                      </g>
                    )}

                    {/* Teal Focus Star when in active_focus_node_ids (§2.2) */}
                    {isFocused && (
                      <text
                        x={ln.isLeaf ? -9 : 8}
                        y={-6}
                        fontSize={10}
                        fill="var(--accent-focus)"
                        className="svg-halo select-none"
                      >
                        ★
                      </text>
                    )}

                    {/* Node / Taxon Label + micro-caption strictly clear of incoming horizontal branch (y=0) */}
                    {(() => {
                      const hasCaption = !ln.isLeaf && Boolean(lexicon || fitPct !== null);
                      const isNonRootInternal = !ln.isLeaf && ln.depth > 0;
                      const labelY = isNonRootInternal && hasCaption ? -21 : ln.labelPlacement.dy;
                      const captionY = isNonRootInternal ? -10 : ln.labelPlacement.dy + 11;
                      return (
                        <>
                          <text
                            x={ln.labelPlacement.dx}
                            y={labelY}
                            textAnchor={ln.labelPlacement.anchor}
                            fontSize={ln.isLeaf ? 12 : 11}
                            fill={isSelected ? "var(--accent-focus)" : "var(--fg)"}
                            className={`svg-halo select-none ${ln.isLeaf ? "taxon-label" : ""}`}
                          >
                            {ln.displayLabel}
                          </text>

                          {hasCaption && (
                            <text
                              x={ln.labelPlacement.dx}
                              y={captionY}
                              textAnchor={ln.labelPlacement.anchor}
                              fontSize={8.8}
                              fill="var(--fg-subtle)"
                              className="svg-halo tabular-nums select-none"
                            >
                              {lexicon
                                ? `${lexicon.reconstructed_concept_count}/${lexicon.total_target_concepts}${fitPct !== null ? ` · ${fitPct}%` : ""}`
                                : fitPct !== null
                                  ? `${fitPct}%`
                                  : ""}
                            </text>
                          )}
                        </>
                      );
                    })()}

                    {/* Collapsed clade badge & click toggle */}
                    {!ln.isLeaf && ln.nodeId !== "Root" && (
                      <g
                        transform={`translate(${ln.isCollapsed ? 16 : 0}, ${ln.isCollapsed ? 0 : 14})`}
                        onClick={(e) => {
                          e.stopPropagation();
                          onToggleCollapse(ln.nodeId);
                        }}
                        className="cursor-pointer"
                      >
                        {ln.isCollapsed ? (
                          <g>
                            <rect
                              x={-4}
                              y={-9}
                              width={52}
                              height={18}
                              rx={9}
                              fill="var(--surface)"
                              stroke="var(--border-strong)"
                              strokeWidth={1}
                            />
                            <text
                              x={22}
                              y={3.5}
                              textAnchor="middle"
                              fontSize={9.5}
                              fill="var(--fg-muted)"
                              className="tabular-nums select-none"
                            >
                              +{ln.hiddenLeafCount} taxa
                            </text>
                          </g>
                        ) : (
                          <g opacity={hoveredNodeId === ln.nodeId || isSelected ? 0.95 : 0.35}>
                            <circle
                              r={6}
                              fill="var(--surface)"
                              stroke="var(--border-strong)"
                              strokeWidth={0.9}
                            />
                            <text
                              y={3}
                              textAnchor="middle"
                              fontSize={9}
                              fill="var(--fg-muted)"
                              className="select-none"
                            >
                              −
                            </text>
                          </g>
                        )}
                      </g>
                    )}
                  </g>
                );
              })}
            </g>
          </g>
        </svg>

        {/* Quiet bottom-left zoom indicator */}
        <div className="pointer-events-none absolute bottom-2 left-2.5 flex items-center gap-1.5 rounded border border-[var(--border)] bg-[var(--surface)]/90 px-2 py-0.5 text-[11px] tabular-nums text-[var(--fg-muted)]">
          <span>{Math.round(transform.k * 100)}%</span>
          <span className="text-[var(--border-strong)]">·</span>
          <span>
            {layout.visibleLeafCount}
            {layout.visibleLeafCount < layout.totalLeafCount
              ? `/${layout.totalLeafCount}`
              : ""}{" "}
            taxa
          </span>
        </div>
      </div>
    );
  },
);
