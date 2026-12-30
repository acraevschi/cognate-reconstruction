import React from "react";
import * as Popover from "@radix-ui/react-popover";
import { ruleOperationGlyph, ruleTierGlyph } from "@/lib/ipa";
import {
  branchTToX,
  branchUsableSpan,
  ruleOrdinalPosition,
  type LayoutEdge,
} from "@/lib/treeLayout";
import type { RuleDisplayMode, SelectedEntity } from "@/types/workbench";
import type { OrderedSoundRule } from "@/types/workspace";

export interface BranchRulesLayerProps {
  edges: LayoutEdge[];
  ruleDisplayMode: RuleDisplayMode;
  selectedEntity: SelectedEntity | null;
  hoveredEdgeKey: string | null;
  focusedNodeIds: ReadonlySet<string>;
  denseMacroMode?: boolean;
  onSelectRule: (edge: LayoutEdge, ruleId?: string) => void;
}

/**
 * Selects up to maxChips rules prioritizing defining_rule_ids and needs_reorientation (§5.3).
 */
export function selectPriorityRules(
  rules: readonly OrderedSoundRule[],
  definingRuleIds: ReadonlySet<string>,
  maxChips = 3,
): { visible: { rule: OrderedSoundRule; ordinal: number }[]; hiddenCount: number } {
  if (rules.length <= maxChips) {
    return {
      visible: rules.map((rule, idx) => ({ rule, ordinal: idx + 1 })),
      hiddenCount: 0,
    };
  }

  const scored = rules.map((rule, idx) => {
    let score = 0;
    if (rule.status === "needs_reorientation") score += 4;
    if (definingRuleIds.has(rule.rule_id)) score += 3;
    return { rule, ordinal: idx + 1, score };
  });

  const picked = [...scored]
    .sort((a, b) => b.score - a.score || a.ordinal - b.ordinal)
    .slice(0, maxChips)
    .sort((a, b) => a.ordinal - b.ordinal)
    .map(({ rule, ordinal }) => ({ rule, ordinal }));

  return {
    visible: picked,
    hiddenCount: rules.length - picked.length,
  };
}

function summarizeBranchTiers(rules: readonly OrderedSoundRule[]): string {
  const glyphs = new Set<string>();
  for (const r of rules) {
    const g = ruleTierGlyph(r.tier);
    if (g) glyphs.add(g);
  }
  return Array.from(glyphs).join("");
}

/**
 * Renders ordinal ink ticks, compact summary badges (`5R · NR`), and
 * Focus/Selection Lens chips (`<=3` chips + `+k` Radix popover) along branches (§5.3).
 * Pure SVG/DOM component — zero fetch/storage/EventSource.
 */
export function BranchRulesLayer({
  edges,
  ruleDisplayMode,
  selectedEntity,
  hoveredEdgeKey,
  focusedNodeIds,
  denseMacroMode = false,
  onSelectRule,
}: BranchRulesLayerProps) {
  return (
    <g className="branch-rules-layer">
      {edges.map((edge) => {
        const rules = edge.rules;
        if (rules.length === 0) return null;

        const isSelectedBranch =
          selectedEntity?.kind === "branch" && selectedEntity.edgeKey === edge.edgeKey;
        const isSelectedEndpoint =
          (selectedEntity?.kind === "node" &&
            (selectedEntity.nodeId === edge.childId ||
              selectedEntity.nodeId === edge.parentId)) ||
          (selectedEntity?.kind === "leaf" && selectedEntity.taxonId === edge.childId);
        const isFocused = focusedNodeIds.has(edge.childId);
        const isHovered = hoveredEdgeKey === edge.edgeKey;

        const expandLens =
          !denseMacroMode &&
          (ruleDisplayMode === "chips" ||
            (ruleDisplayMode === "focus" &&
              (isSelectedBranch || isSelectedEndpoint || isFocused || isHovered)) ||
            (ruleDisplayMode === "ticks" && (isSelectedBranch || isHovered)));

        const { startX: usableStartX, endX: usableEndX, usable: usableSpan } =
          branchUsableSpan(edge);
        const nrCount = rules.filter((r) => r.status === "needs_reorientation").length;
        const tierGlyphs = summarizeBranchTiers(rules);
        const midX = (usableStartX + usableEndX) / 2;

        if (expandLens && usableSpan >= 84) {
          const maxChips = usableSpan >= 175 ? 3 : 2;
          const { visible, hiddenCount } = selectPriorityRules(
            rules,
            edge.definingRuleIds,
            maxChips,
          );
          const chipSlotCount = visible.length + (hiddenCount > 0 ? 1 : 0);

          return (
            <g key={`rules-lens-${edge.edgeKey}`}>
              {/* Subtle ordinal ticks remain on the line so chronology coordinates stay visually anchored */}
              {rules.map((rule, idx) => {
                const tx = branchTToX(edge, ruleOrdinalPosition(idx, rules.length));
                const isNr = rule.status === "needs_reorientation";
                const isPickedRule =
                  isSelectedBranch && selectedEntity?.ruleId === rule.rule_id;
                return (
                  <g
                    key={rule.rule_id}
                    className="cursor-pointer"
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectRule(edge, rule.rule_id);
                    }}
                  >
                    <circle
                      cx={tx}
                      cy={edge.horizontalY}
                      r={isPickedRule ? 4 : 2.6}
                      fill={
                        isNr
                          ? "var(--accent-attention)"
                          : isPickedRule
                            ? "var(--accent-focus)"
                            : "var(--fg)"
                      }
                      stroke="var(--tree-canvas-bg)"
                      strokeWidth={1.2}
                    />
                  </g>
                );
              })}

              {/* Compact Focus Lens chip strip rendered via foreignObject clear of internal node labels */}
              <foreignObject
                x={usableStartX - 4}
                y={edge.horizontalY - 26}
                width={Math.max(82, usableSpan + 8)}
                height={24}
                className="overflow-visible pointer-events-none"
              >
                <div className="flex h-full items-center justify-center gap-1 overflow-visible">
                  {visible.map(({ rule, ordinal }) => {
                    const isNr = rule.status === "needs_reorientation";
                    const isPickedRule =
                      isSelectedBranch && selectedEntity?.ruleId === rule.rule_id;
                    const tGlyph = ruleTierGlyph(rule.tier);
                    const opGlyph = ruleOperationGlyph(rule.operation);
                    const compactDsl =
                      rule.dsl.length > (chipSlotCount >= 3 ? 11 : 15)
                        ? `${rule.dsl.slice(0, chipSlotCount >= 3 ? 10 : 14)}…`
                        : rule.dsl;

                    return (
                      <button
                        key={rule.rule_id}
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelectRule(edge, rule.rule_id);
                        }}
                        title={`#${ordinal} ${rule.rule_id}: ${rule.dsl} (${rule.operation}, ${rule.tier})`}
                        className="pointer-events-auto inline-flex max-w-full items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] leading-none transition-colors"
                        style={{
                          background: isPickedRule
                            ? "var(--accent-focus-soft)"
                            : "var(--surface)",
                          border: `1px solid ${
                            isNr
                              ? "var(--accent-attention)"
                              : isPickedRule
                                ? "var(--accent-focus)"
                                : "var(--border-strong)"
                          }`,
                          color: isNr ? "var(--accent-attention)" : "var(--fg)",
                        }}
                      >
                        <span className="tabular-nums text-[9px] text-[var(--fg-subtle)]">
                          {ordinal}
                        </span>
                        <span className="ipa-dsl truncate">{compactDsl}</span>
                        {(tGlyph || opGlyph) && (
                          <span className="text-[9px] text-[var(--fg-muted)]">
                            {tGlyph || opGlyph}
                          </span>
                        )}
                      </button>
                    );
                  })}

                  {hiddenCount > 0 && (
                    <Popover.Root>
                      <Popover.Trigger asChild>
                        <button
                          type="button"
                          onClick={(e) => e.stopPropagation()}
                          className="pointer-events-auto inline-flex items-center rounded border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] font-medium tabular-nums text-[var(--fg-muted)] hover:text-[var(--fg)]"
                          aria-label={`Show all ${rules.length} ordered rules on ${edge.edgeKey}`}
                        >
                          +{hiddenCount}
                        </button>
                      </Popover.Trigger>
                      <Popover.Portal>
                        <Popover.Content
                          side="top"
                          sideOffset={6}
                          className="z-50 w-72 rounded-md border border-[var(--border-strong)] bg-[var(--surface)] p-2.5 text-xs text-[var(--fg)] shadow-lg"
                          onClick={(e) => e.stopPropagation()}
                        >
                          <div className="mb-1.5 flex items-center justify-between border-b border-[var(--border)] pb-1">
                            <span className="font-medium text-[var(--fg)]">
                              Ordered Cascade · {edge.parentId} → {edge.childId}
                            </span>
                            <span className="tabular-nums text-[11px] text-[var(--fg-muted)]">
                              {rules.length} rules
                            </span>
                          </div>
                          <ol className="max-h-56 space-y-1 overflow-y-auto pr-1">
                            {rules.map((r, idx) => {
                              const isNr = r.status === "needs_reorientation";
                              const g = ruleTierGlyph(r.tier);
                              return (
                                <li key={r.rule_id}>
                                  <button
                                    type="button"
                                    onClick={() => onSelectRule(edge, r.rule_id)}
                                    className="flex w-full items-center justify-between gap-2 rounded px-1.5 py-1 text-left hover:bg-[var(--surface-subtle)]"
                                  >
                                    <span className="flex min-w-0 items-center gap-1.5">
                                      <span className="tabular-nums text-[10px] text-[var(--fg-subtle)]">
                                        #{idx + 1}
                                      </span>
                                      <span className="ipa-dsl truncate font-medium">
                                        {r.dsl}
                                      </span>
                                      {g && (
                                        <span className="text-[10px] text-[var(--fg-muted)]">
                                          {g}
                                        </span>
                                      )}
                                    </span>
                                    <span className="flex shrink-0 items-center gap-1 text-[10px]">
                                      <span className="ipa-dsl text-[var(--fg-subtle)]">
                                        {r.rule_id}
                                      </span>
                                      {isNr && (
                                        <span className="rounded bg-[var(--accent-attention-soft)] px-1 text-[var(--accent-attention)]">
                                          NR
                                        </span>
                                      )}
                                    </span>
                                  </button>
                                </li>
                              );
                            })}
                          </ol>
                        </Popover.Content>
                      </Popover.Portal>
                    </Popover.Root>
                  )}
                </div>
              </foreignObject>
            </g>
          );
        }

        // Default view: crisp ordinal ink ticks + compact summary badge centered over usable rule span
        const tickSpacing = usableSpan / (rules.length + 1);
        const showTickNumbers = rules.length <= 4 && tickSpacing >= 18;
        const badgeW = (nrCount > 0 ? 54 : 32) + (tierGlyphs ? 11 : 0);
        const badgeCenterX = Math.max(
          edge.horizontalStartX + badgeW / 2 + 4,
          Math.min(usableEndX - badgeW / 2 - 2, midX),
        );

        return (
          <g key={`rules-ticks-${edge.edgeKey}`}>
            {rules.map((rule, idx) => {
              const tx = branchTToX(edge, ruleOrdinalPosition(idx, rules.length));
              const isNr = rule.status === "needs_reorientation";
              const isDef = edge.definingRuleIds.has(rule.rule_id);
              return (
                <g
                  key={rule.rule_id}
                  className="cursor-pointer"
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectRule(edge, rule.rule_id);
                  }}
                >
                  <title>{`#${idx + 1} ${rule.rule_id}: ${rule.dsl} (${rule.tier})`}</title>
                  <circle
                    cx={tx}
                    cy={edge.horizontalY}
                    r={isDef ? 3 : 2.2}
                    fill={isNr ? "var(--accent-attention)" : "var(--fg)"}
                    stroke="var(--tree-canvas-bg)"
                    strokeWidth={1}
                  />
                  {showTickNumbers && (
                    <text
                      x={tx}
                      y={edge.horizontalY + 11}
                      textAnchor="middle"
                      fontSize={8}
                      className="svg-halo tabular-nums select-none"
                      fill={isNr ? "var(--accent-attention)" : "var(--fg-subtle)"}
                    >
                      {idx + 1}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Centered compact summary badge (`5R`, `5R · NR`, tier micro-glyphs) clear of internal node labels */}
            {!denseMacroMode && (
              <g
                className="cursor-pointer"
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectRule(edge);
                }}
              >
                <rect
                  x={badgeCenterX - badgeW / 2}
                  y={edge.horizontalY - 21}
                  width={badgeW}
                  height={14}
                  rx={3}
                  fill="var(--surface)"
                  stroke={nrCount > 0 ? "var(--accent-attention)" : "var(--border-strong)"}
                  strokeWidth={0.9}
                />
                <text
                  x={badgeCenterX}
                  y={edge.horizontalY - 11}
                  textAnchor="middle"
                  fontSize={9.2}
                  className="tabular-nums select-none"
                  fill={nrCount > 0 ? "var(--accent-attention)" : "var(--fg-muted)"}
                >
                  {`${rules.length}R${nrCount > 0 ? " · NR" : ""}${tierGlyphs ? ` ${tierGlyphs}` : ""}`}
                </text>
              </g>
            )}
          </g>
        );
      })}
    </g>
  );
}
