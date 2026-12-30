import React from "react";
import * as Popover from "@radix-ui/react-popover";
import {
  computeBorrowingArcPath,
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

function bundleStrokeColor(bundle: BundledBorrowing): string {
  if (bundle.warnings.some((w) => w.kind === "invalid_order")) {
    return "var(--error)";
  }
  if (bundle.status === "suspect") {
    return "var(--accent-attention)";
  }
  if (bundle.status === "inherited") {
    return "var(--fg-subtle)";
  }
  return "var(--accent-contact)";
}

function bundlePillLabel(bundle: BundledBorrowing): string {
  const donorShort = bundle.donor.length > 10 ? `${bundle.donor.slice(0, 9)}…` : bundle.donor;
  return `←${donorShort} ×${bundle.count}`;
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
 * Renders bundled relative-chronology borrowing markers, top External Contact Rail,
 * shared-slot pill stacks (<=2 pills + "+k" Radix popover), and on-demand cubic Bézier contact arcs (§5.4).
 *
 * Strictly zero pointer hit paths along mid-span arcs — hit targets attach ONLY to pills & endpoint anchors!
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
  const shouldDrawArcForBundle = (bundle: BundledBorrowing): boolean => {
    if (contactDisplayMode === "arcs") return true;
    if (hoveredBundleKey === bundle.bundleKey) return true;
    if (
      selectedEntity?.kind === "borrowing" &&
      selectedEntity.bundleKey === bundle.bundleKey
    ) {
      return true;
    }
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
      {/* 1. Quiet top External Contact Rail for '?' or external adstrate/substrate donors */}
      {geometry.externalRailAnchors.length > 0 && (
        <g className="external-contact-rail">
          <line
            x1={layout.leftPad}
            y1={layout.topRailY}
            x2={Math.max(layout.leftPad + 280, layout.width - layout.rightPad)}
            y2={layout.topRailY}
            stroke="var(--border)"
            strokeDasharray="3 3"
            strokeWidth={1}
          />
          <text
            x={layout.leftPad}
            y={layout.topRailY - 14}
            fontSize={9.5}
            fill="var(--fg-subtle)"
            className="uppercase tracking-wider select-none"
          >
            External Contact Rail
          </text>
          {geometry.externalRailAnchors.map((anchor) => (
            <g key={anchor.donor} transform={`translate(${anchor.x}, ${anchor.y})`}>
              <rect
                x={-54}
                y={-11}
                width={108}
                height={22}
                rx={11}
                fill="var(--surface)"
                stroke={
                  anchor.isUnknown ? "var(--accent-attention)" : "var(--accent-contact)"
                }
                strokeWidth={1}
              />
              <text
                x={0}
                y={3.5}
                textAnchor="middle"
                fontSize={10}
                fill={anchor.isUnknown ? "var(--accent-attention)" : "var(--accent-contact)"}
                className="select-none"
              >
                {anchor.label} ×{anchor.totalCount}
              </text>
            </g>
          ))}
        </g>
      )}

      {/* 2. On-demand curved Bézier contact arcs (pointer-events="none" so mid-span arcs never hijack branch clicks) */}
      <g className="contact-arcs pointer-events-none">
        {geometry.bundles.map((bundle) => {
          if (!shouldDrawArcForBundle(bundle)) return null;
          const arc = computeBorrowingArcPath(
            bundle,
            layout,
            geometry.externalAnchorByDonor,
          );
          if (!arc) return null;
          const color = bundleStrokeColor(bundle);
          const isHighlighted =
            hoveredBundleKey === bundle.bundleKey ||
            (selectedEntity?.kind === "borrowing" &&
              selectedEntity.bundleKey === bundle.bundleKey);
          return (
            <g key={`arc-${bundle.bundleKey}`}>
              <path
                d={arc.path}
                fill="none"
                stroke={color}
                strokeWidth={isHighlighted ? arc.strokeWidth + 0.7 : arc.strokeWidth}
                strokeOpacity={isHighlighted ? 0.9 : 0.58}
                strokeDasharray={bundle.status === "suspect" ? "4 3" : undefined}
              />
              {/* Source & target crisp endpoint dots */}
              <circle cx={arc.sx} cy={arc.sy} r={3} fill={color} fillOpacity={0.85} />
              <circle
                cx={arc.tx}
                cy={arc.ty}
                r={3.4}
                fill={color}
                stroke="var(--tree-canvas-bg)"
                strokeWidth={1.2}
              />
            </g>
          );
        })}
      </g>

      {/* 3. Recipient-branch relative-chronology slot dots & translucent interval brackets */}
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
          const isSelected =
            selectedEntity?.kind === "borrowing" &&
            selectedEntity.bundleKey === bundle.bundleKey;

          if (bundle.placementKind === "slot") {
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
                <circle
                  cx={xMid}
                  cy={y}
                  r={isSelected ? 5.2 : 4}
                  fill={color}
                  stroke="var(--tree-canvas-bg)"
                  strokeWidth={1.5}
                />
                <circle cx={xMid} cy={y} r={10} fill="transparent" />
              </g>
            );
          }

          // Translucent interval bracket (height 10px, 14% opacity) or whole-branch dashed bracket for stale/invalid
          const bracketW = Math.max(16, xHigh - xLow);
          return (
            <g
              key={`bracket-${bundle.bundleKey}`}
              className="cursor-pointer"
              onMouseEnter={() => onHoverBundle(bundle.bundleKey)}
              onMouseLeave={() => onHoverBundle(null)}
              onClick={(e) => {
                e.stopPropagation();
                onSelectBundle(bundle);
              }}
            >
              <rect
                x={xLow}
                y={y - 5}
                width={bracketW}
                height={10}
                rx={3}
                fill={
                  bundle.status === "suspect"
                    ? "var(--accent-attention-soft)"
                    : bundle.warnings.some((w) => w.kind === "invalid_order")
                      ? "var(--error-soft)"
                      : "var(--accent-contact-soft)"
                }
                stroke={color}
                strokeWidth={isSelected ? 1.5 : 1}
                strokeDasharray={isStaleOrInvalid ? "3 2" : undefined}
              />
            </g>
          );
        })}
      </g>

      {/* 4. Shared-slot bundled donor-count pills (`<= 2` stacked pills + `+k` Radix popover) */}
      <g className="borrowing-pill-stacks">
        {geometry.slotStacks.map((stack) => {
          const visible = stack.bundles.slice(0, 2);
          const overflow = stack.bundles.slice(2);
          return (
            <foreignObject
              key={stack.stackKey}
              x={stack.x - 62}
              y={stack.y + 8}
              width={124}
              height={46}
              className="overflow-visible pointer-events-none"
            >
              <div className="flex flex-wrap items-start justify-center gap-0.5 overflow-visible">
                {visible.map((bundle) => {
                  const color = bundleStrokeColor(bundle);
                  const warn = bundleWarningBadge(bundle);
                  const isSelected =
                    selectedEntity?.kind === "borrowing" &&
                    selectedEntity.bundleKey === bundle.bundleKey;
                  const clampNote = bundle.warnings.find(
                    (w) => w.kind === "cross_branch_clamp",
                  );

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
                      title={[
                        `${bundlePillLabel(bundle)} (${bundle.status})`,
                        clampNote ? clampNote.label : null,
                        ...bundle.warnings.map((w) => w.detail),
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                      className="pointer-events-auto inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 text-[10px] leading-none transition-colors"
                      style={{
                        background: isSelected ? "var(--accent-contact-soft)" : "var(--surface)",
                        border: `1px solid ${color}`,
                        color,
                      }}
                    >
                      <span className="tabular-nums font-medium">
                        {bundlePillLabel(bundle)}
                      </span>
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
                        className="z-50 w-64 rounded-md border border-[var(--border-strong)] bg-[var(--surface)] p-2 text-xs shadow-lg"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <div className="mb-1 border-b border-[var(--border)] pb-1 font-medium text-[var(--fg)]">
                          Contact Strata at Slot ({stack.bundles.length})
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
                                className="flex w-full items-center justify-between rounded px-1.5 py-1 text-left hover:bg-[var(--surface-subtle)]"
                              >
                                <span style={{ color: c }} className="font-medium">
                                  {bundlePillLabel(b)}
                                </span>
                                <span className="text-[10px] text-[var(--fg-muted)]">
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
