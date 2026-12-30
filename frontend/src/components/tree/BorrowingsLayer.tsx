import React from "react";
import * as Popover from "@radix-ui/react-popover";
import {
  computeBorrowingArcPath,
  describeBorrowingTiming,
  formatBorrowingBranchPill,
  type BorrowingOverlayGeometry,
} from "@/lib/borrowingLayout";
import { branchTToX, type CladogramLayout } from "@/lib/treeLayout";
import type {
  BundledBorrowing,
  ContactDisplayMode,
  SelectedEntity,
} from "@/types/workbench";

export interface BorrowingsLayerProps {
  layout: CladogramLayout;
  geometry: BorrowingOverlayGeometry;
  contactDisplayMode: ContactDisplayMode;
  selectedEntity: SelectedEntity | null;
  hoveredBundleKey: string | null;
  hoveredNodeId: string | null;
  hoveredEdgeKey: string | null;
  onHoverBundle: (bundleKey: string | null) => void;
  onSelectBundle: (bundle: BundledBorrowing) => void;
}

type BorrowingTone = "contact" | "attention" | "error" | "inherited";

function bundleTone(bundle: BundledBorrowing): BorrowingTone {
  if (bundle.warnings.some((w) => w.kind === "invalid_order")) {
    return "error";
  }
  if (bundle.status === "suspect") {
    return "attention";
  }
  if (bundle.status === "inherited") {
    return "inherited";
  }
  return "contact";
}

function bundleStrokeColor(bundle: BundledBorrowing): string {
  switch (bundleTone(bundle)) {
    case "error":
      return "var(--error)";
    case "attention":
      return "var(--accent-attention)";
    case "inherited":
      return "var(--fg-subtle)";
    default:
      return "var(--accent-contact)";
  }
}

function bundleArrowMarkerId(bundle: BundledBorrowing): string {
  return `borrowing-arrow-${bundleTone(bundle)}`;
}

function bundleWarningBadge(bundle: BundledBorrowing): { text: string; color: string } | null {
  const invalid = bundle.warnings.find((w) => w.kind === "invalid_order");
  if (invalid) return { text: "!", color: "var(--error)" };
  const stale = bundle.warnings.find((w) => w.kind === "stale_rule_removed");
  if (stale) return { text: "⚠", color: "var(--accent-attention)" };
  const anach = bundle.warnings.find((w) => w.kind === "anachronistic_donor");
  if (anach) return { text: "!", color: "var(--accent-attention)" };
  return null;
}

/**
 * Renders clean, linguist-friendly borrowing overlays on the cladogram:
 * - External / unknown-source loans render plainly right on the recipient branch
 *   (`← external / unknown (1)`, `← Arabic (4)`) — zero External Contact Rail clutter!
 * - Subtle chronological timing brackets appear ONLY on hover or selection of a
 *   borrowing, with a plain-English tooltip explaining timing relative to sound changes.
 * - Curved internal-to-internal contact arcs carry crisp SVG `<marker>` directional
 *   arrowheads (`marker-end`) so donor ⟶ recipient direction is immediately unmistakable.
 * - Zero pointer hit paths along mid-span arcs — hit targets attach ONLY to pills & anchors.
 */
export function BorrowingsLayer({
  layout,
  geometry,
  contactDisplayMode,
  selectedEntity,
  hoveredBundleKey,
  hoveredNodeId,
  hoveredEdgeKey,
  onHoverBundle,
  onSelectBundle,
}: BorrowingsLayerProps) {
  const isBundleActive = (bundle: BundledBorrowing): boolean => {
    if (hoveredBundleKey === bundle.bundleKey) return true;
    return (
      selectedEntity?.kind === "borrowing" &&
      selectedEntity.bundleKey === bundle.bundleKey
    );
  };

  const shouldDrawArcForBundle = (bundle: BundledBorrowing): boolean => {
    if (bundle.isExternalDonor) return false;
    if (contactDisplayMode === "arcs") return true;
    if (isBundleActive(bundle)) return true;
    if (
      selectedEntity?.kind === "node" &&
      (selectedEntity.nodeId === bundle.recipientNodeId ||
        selectedEntity.nodeId === bundle.donor)
    ) {
      return true;
    }
    if (
      selectedEntity?.kind === "leaf" &&
      (selectedEntity.taxonId === bundle.recipientNodeId ||
        selectedEntity.taxonId === bundle.donor)
    ) {
      return true;
    }
    if (
      selectedEntity?.kind === "branch" &&
      selectedEntity.edgeKey === bundle.recipientEdgeKey
    ) {
      return true;
    }
    if (
      hoveredNodeId &&
      (hoveredNodeId === bundle.recipientNodeId || hoveredNodeId === bundle.donor)
    ) {
      return true;
    }
    if (hoveredEdgeKey && hoveredEdgeKey === bundle.recipientEdgeKey) {
      return true;
    }
    return false;
  };

  return (
    <g className="borrowings-layer">
      {/* Crisp SVG directional arrowhead markers for borrowing arcs */}
      <defs>
        {(
          [
            { id: "borrowing-arrow-contact", fill: "var(--accent-contact)" },
            { id: "borrowing-arrow-attention", fill: "var(--accent-attention)" },
            { id: "borrowing-arrow-error", fill: "var(--error)" },
            { id: "borrowing-arrow-inherited", fill: "var(--fg-subtle)" },
          ] as const
        ).map((m) => (
          <marker
            key={m.id}
            id={m.id}
            viewBox="0 0 10 10"
            refX={8.5}
            refY={5}
            markerWidth={7.5}
            markerHeight={7.5}
            markerUnits="userSpaceOnUse"
            orient="auto"
          >
            <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill={m.fill} />
          </marker>
        ))}
      </defs>

      {/* 1. On-demand curved Bézier contact arcs with crisp directional arrowheads */}
      <g className="contact-arcs pointer-events-none">
        {geometry.bundles.map((bundle) => {
          if (!shouldDrawArcForBundle(bundle)) return null;
          const arc = computeBorrowingArcPath(bundle, layout);
          if (!arc) return null;
          const color = bundleStrokeColor(bundle);
          const markerId = bundleArrowMarkerId(bundle);
          const isHighlighted = isBundleActive(bundle);
          return (
            <g key={`arc-${bundle.bundleKey}`} data-borrowing-arc={bundle.bundleKey}>
              <path
                d={arc.path}
                fill="none"
                stroke={color}
                strokeWidth={isHighlighted ? arc.strokeWidth + 0.65 : arc.strokeWidth}
                strokeOpacity={isHighlighted ? 0.92 : 0.65}
                strokeDasharray={bundle.status === "suspect" ? "4 3" : undefined}
                markerEnd={`url(#${markerId})`}
              />
              {/* Clean donor source origin dot */}
              <circle cx={arc.sx} cy={arc.sy} r={2.8} fill={color} fillOpacity={0.85} />
            </g>
          );
        })}
      </g>

      {/* 2. Recipient-branch anchor dots + hover/selection-only timing brackets */}
      <g className="recipient-chronology-markers">
        {geometry.bundles.map((bundle) => {
          if (!bundle.recipientEdgeKey) return null;
          const edge = layout.edgesByKey[bundle.recipientEdgeKey];
          if (!edge) return null;

          const color = bundleStrokeColor(bundle);
          const xLow = branchTToX(edge, bundle.tLow);
          const xHigh = branchTToX(edge, bundle.tHigh);
          const xMid = branchTToX(edge, bundle.tMid);
          const y = edge.horizontalY;
          const isStaleOrInvalid = bundle.warnings.some(
            (w) => w.kind === "stale_rule_removed" || w.kind === "invalid_order",
          );
          const active = isBundleActive(bundle);
          const timingTooltip = describeBorrowingTiming(bundle, edge.rules);
          const bracketW = Math.max(18, xHigh - xLow);

          return (
            <g
              key={`marker-${bundle.bundleKey}`}
              className="cursor-pointer"
              onMouseEnter={() => onHoverBundle(bundle.bundleKey)}
              onMouseLeave={() => onHoverBundle(null)}
              onClick={(e) => {
                e.stopPropagation();
                onSelectBundle(bundle);
              }}
            >
              <title>{timingTooltip}</title>

              {/* Subtle timing bracket + instant plain-English timing caption ONLY on hover or selection */}
              {active && (
                <g data-timing-bracket={bundle.bundleKey} className="pointer-events-none">
                  {bundle.placementKind !== "slot" && (
                    <>
                      <rect
                        x={xLow}
                        y={y - 4.5}
                        width={bracketW}
                        height={9}
                        rx={3}
                        fill={
                          bundle.status === "suspect"
                            ? "var(--accent-attention-soft)"
                            : bundle.warnings.some((w) => w.kind === "invalid_order")
                              ? "var(--error-soft)"
                              : "var(--accent-contact-soft)"
                        }
                        stroke={color}
                        strokeWidth={1.1}
                        strokeOpacity={0.85}
                        strokeDasharray={isStaleOrInvalid ? "3 2" : "2 2"}
                      />
                      {/* Bracket end ticks */}
                      <line x1={xLow} y1={y - 7} x2={xLow} y2={y + 7} stroke={color} strokeWidth={1.2} />
                      <line x1={xHigh} y1={y - 7} x2={xHigh} y2={y + 7} stroke={color} strokeWidth={1.2} />
                    </>
                  )}
                  <text
                    x={xMid}
                    y={y - 11}
                    textAnchor="middle"
                    fontSize={9.5}
                    fill={color}
                    className="svg-halo select-none"
                  >
                    {timingTooltip}
                  </text>
                </g>
              )}

              {/* Subtle branch anchor dot (always lightweight, never heavy purple bar) */}
              <circle
                cx={xMid}
                cy={y}
                r={active ? 4.6 : 3.2}
                fill={color}
                stroke="var(--tree-canvas-bg)"
                strokeWidth={1.4}
              />
              <circle cx={xMid} cy={y} r={9} fill="transparent" />
            </g>
          );
        })}
      </g>

      {/* 3. Shared-slot bundled donor pills right on the recipient branch (`<= 2` pills + `+k` popover) */}
      <g className="borrowing-pill-stacks">
        {geometry.slotStacks.map((stack) => {
          const edge = layout.edgesByKey[stack.edgeKey];
          const edgeRules = edge?.rules ?? [];
          const visible = stack.bundles.slice(0, 2);
          const overflow = stack.bundles.slice(2);
          return (
            <foreignObject
              key={stack.stackKey}
              x={stack.x - 94}
              y={stack.y + 8}
              width={188}
              height={48}
              className="overflow-visible pointer-events-none"
            >
              <div className="flex flex-wrap items-start justify-center gap-0.5 overflow-visible">
                {visible.map((bundle) => {
                  const color = bundleStrokeColor(bundle);
                  const warn = bundleWarningBadge(bundle);
                  const isSelected =
                    selectedEntity?.kind === "borrowing" &&
                    selectedEntity.bundleKey === bundle.bundleKey;
                  const label = formatBorrowingBranchPill(bundle);
                  const timingExplanation = describeBorrowingTiming(bundle, edgeRules);

                  return (
                    <button
                      key={bundle.bundleKey}
                      type="button"
                      onMouseEnter={() => onHoverBundle(bundle.bundleKey)}
                      onMouseLeave={() => onHoverBundle(null)}
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelectBundle(bundle);
                      }}
                      title={`${label} (${bundle.status}) · ${timingExplanation}`}
                      className="pointer-events-auto inline-flex items-center gap-1 whitespace-nowrap rounded-full px-1.5 py-0.5 text-[10px] leading-none transition-colors"
                      style={{
                        background: isSelected
                          ? "var(--accent-contact-soft)"
                          : "var(--surface)",
                        border: `1px solid ${color}`,
                        color,
                      }}
                    >
                      <span className="tabular-nums font-medium">{label}</span>
                      {warn && (
                        <span
                          className="font-bold"
                          style={{ color: warn.color }}
                          aria-label={bundle.warnings[0]?.label}
                        >
                          {warn.text}
                        </span>
                      )}
                    </button>
                  );
                })}

                {overflow.length > 0 && (
                  <Popover.Root>
                    <Popover.Trigger asChild>
                      <button
                        type="button"
                        onClick={(e) => e.stopPropagation()}
                        className="pointer-events-auto inline-flex items-center rounded-full border border-[var(--accent-contact)] bg-[var(--surface)] px-1.5 py-0.5 text-[10px] font-medium tabular-nums text-[var(--accent-contact)]"
                      >
                        +{overflow.length}
                      </button>
                    </Popover.Trigger>
                    <Popover.Portal>
                      <Popover.Content
                        side="bottom"
                        sideOffset={4}
                        className="z-50 w-72 rounded-md border border-[var(--border-strong)] bg-[var(--surface)] p-2 text-xs shadow-lg"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <div className="mb-1 border-b border-[var(--border)] pb-1 font-medium text-[var(--fg)]">
                          Borrowings at Branch Slot ({stack.bundles.length})
                        </div>
                        <div className="space-y-1">
                          {stack.bundles.map((b) => {
                            const c = bundleStrokeColor(b);
                            return (
                              <button
                                key={b.bundleKey}
                                type="button"
                                onMouseEnter={() => onHoverBundle(b.bundleKey)}
                                onMouseLeave={() => onHoverBundle(null)}
                                onClick={() => onSelectBundle(b)}
                                title={describeBorrowingTiming(b, edgeRules)}
                                className="flex w-full items-center justify-between gap-2 rounded px-1.5 py-1 text-left hover:bg-[var(--surface-subtle)]"
                              >
                                <span style={{ color: c }} className="font-medium">
                                  {formatBorrowingBranchPill(b)}
                                </span>
                                <span className="truncate text-[10px] text-[var(--fg-muted)]">
                                  {b.warnings[0]?.label ?? b.status}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      </Popover.Content>
                    </Popover.Portal>
                  </Popover.Root>
                )}
              </div>
            </foreignObject>
          );
        })}
      </g>
    </g>
  );
}
