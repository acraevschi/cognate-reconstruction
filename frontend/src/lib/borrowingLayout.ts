/**
 * Mandatory Relative-Chronology Borrowing Edge Bundling & Chronology Edge-Case Engine (§5.4).
 *
 * Handles ALL 6 specification edge cases cleanly (zero NaN, zero silent drops):
 * 1. Mandatory edge bundling by (donor, recipient_node_id, normalized_chronology_window, status)
 * 2. Shared-slot collisions -> grouped slot stacks (<=2 pills + "+k" popover)
 * 3. Cross-branch rule bound (ancestor/descendant rule) -> clamp bracket edge + annotation ("after ancestral R2")
 * 4. Deleted / missing rule_id -> degrade to whole-branch dashed bracket + amber "stale constraint" warning
 * 5. Contradictory bounds (index(after_rule) >= index(before_rule)) -> crimson "! invalid order" warning
 * 6. Non-contemporaneous / ancestor-descendant donor -> amber "! anachronistic donor" warning
 * + External Contact Rail placement for unknown ("?") or external adstrate/substrate donors.
 */

import type {
  BorrowingChronologyWarning,
  BundledBorrowing,
} from "@/types/workbench";
import type {
  BorrowingAnnotation,
  OrderedSoundRule,
  TreeNodeState,
  WorkspaceSnapshot,
} from "@/types/workspace";
import {
  branchTToX,
  getBranchRulesForEdge,
  makeEdgeKey,
  ruleOrdinalPosition,
  type CladogramLayout,
  type LayoutEdge,
} from "./treeLayout";

export interface ExternalDonorAnchor {
  donor: string;
  label: string;
  isUnknown: boolean;
  totalCount: number;
  x: number;
  y: number;
}

export interface SlotStackGroup {
  stackKey: string;
  edgeKey: string;
  x: number;
  y: number;
  bundles: BundledBorrowing[];
}

export interface BorrowingOverlayGeometry {
  bundles: BundledBorrowing[];
  bundlesByKey: Record<string, BundledBorrowing>;
  slotStacks: SlotStackGroup[];
  externalRailAnchors: ExternalDonorAnchor[];
  externalAnchorByDonor: Record<string, ExternalDonorAnchor>;
}

/**
 * Format a clean plain-English label for a borrowing pill right on the recipient branch.
 * - Unknown/external donor (`?` or `unknown`): `← external / unknown (1)`
 * - Named external donor (e.g. `Arabic`): `← Arabic (4)`
 * - Internal tree donor (e.g. `L06`): `← L06 (2)`
 */
export function formatBorrowingBranchPill(bundle: BundledBorrowing): string {
  if (bundle.isUnknownDonor) {
    return `← external / unknown (${bundle.count})`;
  }
  if (bundle.donor.toUpperCase() === "EXT_SUBSTRATE") {
    const strata = Array.from(
      new Set(
        bundle.items
          .map((item) => item.stratum_label?.trim())
          .filter((s): s is string => Boolean(s)),
      ),
    );
    const label = strata.length === 1 ? strata[0] : "external";
    const shortLabel = label.length > 14 ? `${label.slice(0, 13)}…` : label;
    return `← ${shortLabel} (${bundle.count})`;
  }
  const donorShort = bundle.donor.length > 14 ? `${bundle.donor.slice(0, 13)}…` : bundle.donor;
  return `← ${donorShort} (${bundle.count})`;
}

/**
 * Produce a plain-English explanation of when a borrowing entered relative to sound changes
 * along its recipient branch (for hover tooltips and subtle timing brackets).
 */
export function describeBorrowingTiming(
  bundle: BundledBorrowing,
  branchRules: readonly OrderedSoundRule[] = [],
): string {
  const indexById = new Map<string, number>();
  branchRules.forEach((r, idx) => indexById.set(r.rule_id, idx + 1));

  const formatRuleRef = (ruleId: string): string => {
    const ord = indexById.get(ruleId);
    return ord !== undefined ? `rule #${ord}` : ruleId;
  };

  let timingText: string;
  if (bundle.afterRule && bundle.beforeRule) {
    timingText = `Entered after ${formatRuleRef(bundle.afterRule)}, before ${formatRuleRef(bundle.beforeRule)}`;
  } else if (bundle.afterRule) {
    timingText = `Entered after ${formatRuleRef(bundle.afterRule)}`;
  } else if (bundle.beforeRule) {
    timingText = `Entered before ${formatRuleRef(bundle.beforeRule)}`;
  } else {
    timingText = "Timing relative to sound changes: anywhere along this branch";
  }

  const warningNotes = bundle.warnings.map((w) => w.detail).filter(Boolean);
  if (warningNotes.length > 0) {
    return `${timingText} · ${warningNotes.join(" · ")}`;
  }
  return timingText;
}
export function getAncestorIds(
  nodes: Record<string, TreeNodeState>,
  nodeId: string,
): Set<string> {
  const ancestors = new Set<string>();
  let cur = nodes[nodeId]?.parent_id ?? null;
  const guard = new Set<string>();
  while (cur && !guard.has(cur)) {
    guard.add(cur);
    ancestors.add(cur);
    cur = nodes[cur]?.parent_id ?? null;
  }
  return ancestors;
}

/**
 * Walk descendants of nodeId (excluding nodeId itself).
 */
export function getDescendantIds(
  nodes: Record<string, TreeNodeState>,
  nodeId: string,
): Set<string> {
  const descendants = new Set<string>();
  const stack = [...(nodes[nodeId]?.children ?? [])];
  while (stack.length > 0) {
    const cur = stack.pop()!;
    if (descendants.has(cur)) continue;
    descendants.add(cur);
    const childNode = nodes[cur];
    if (childNode) {
      for (const grand of childNode.children) {
        stack.push(grand);
      }
    }
  }
  return descendants;
}

interface RuleLocation {
  edgeKey: string;
  parentId: string;
  childId: string;
  index: number;
  totalOnBranch: number;
  relationToRecipient: "same_branch" | "ancestor_branch" | "descendant_branch" | "other_branch";
}

function buildRuleLocationIndex(
  snapshot: WorkspaceSnapshot,
): Map<string, { edgeKey: string; parentId: string; childId: string; index: number; totalOnBranch: number }> {
  const index = new Map<
    string,
    { edgeKey: string; parentId: string; childId: string; index: number; totalOnBranch: number }
  >();
  for (const [edgeKey, rules] of Object.entries(snapshot.branch_rules)) {
    const sep = edgeKey.includes("->") ? "->" : edgeKey.includes("→") ? "→" : ":";
    const [parentId, childId] = edgeKey.split(sep);
    if (!parentId || !childId) continue;
    rules.forEach((rule: OrderedSoundRule, idx: number) => {
      index.set(rule.rule_id, {
        edgeKey: makeEdgeKey(parentId, childId),
        parentId,
        childId,
        index: idx,
        totalOnBranch: rules.length,
      });
    });
  }
  return index;
}

function locateRuleRelativeToRecipient(
  ruleId: string,
  recipientNodeId: string,
  recipientEdgeKey: string | null,
  ancestors: Set<string>,
  descendants: Set<string>,
  ruleIndex: ReturnType<typeof buildRuleLocationIndex>,
): RuleLocation | null {
  const hit = ruleIndex.get(ruleId);
  if (!hit) return null;
  if (recipientEdgeKey && hit.edgeKey === recipientEdgeKey) {
    return { ...hit, relationToRecipient: "same_branch" };
  }
  if (ancestors.has(hit.childId)) {
    return { ...hit, relationToRecipient: "ancestor_branch" };
  }
  if (descendants.has(hit.childId) || hit.parentId === recipientNodeId) {
    return { ...hit, relationToRecipient: "descendant_branch" };
  }
  return { ...hit, relationToRecipient: "other_branch" };
}

/**
 * Resolve the effective visible recipient node when a clade is collapsed.
 */
function resolveVisibleRecipientNode(
  recipientNodeId: string,
  snapshot: WorkspaceSnapshot,
  layout: CladogramLayout,
): string | null {
  let cur: string | null = recipientNodeId;
  const guard = new Set<string>();
  while (cur && !guard.has(cur)) {
    guard.add(cur);
    if (layout.nodesById[cur]) return cur;
    cur = snapshot.nodes[cur]?.parent_id ?? null;
  }
  return null;
}

/**
 * Bundle all BorrowingAnnotation entries from snapshot and compute relative-chronology
 * coordinates, all 6 chronology warnings, shared-slot stacks, and External Contact Rail anchors.
 */
export function computeBorrowingBundles(
  snapshot: WorkspaceSnapshot,
  layout: CladogramLayout,
  options: { includeClearedInherited?: boolean } = {},
): BorrowingOverlayGeometry {
  const includeCleared = Boolean(options.includeClearedInherited);
  const allAnnotations = Object.values(snapshot.borrowings);
  const ruleIndex = buildRuleLocationIndex(snapshot);

  const rawGroups = new Map<string, BorrowingAnnotation[]>();

  for (const ann of allAnnotations) {
    if (!includeCleared && ann.status === "inherited") continue;
    const rawRecipient = ann.recipient_node_id || ann.taxon_id;
    const visibleRecipient =
      resolveVisibleRecipientNode(rawRecipient, snapshot, layout) ?? rawRecipient;
    const key = [
      ann.donor,
      visibleRecipient,
      ann.after_rule ?? "",
      ann.before_rule ?? "",
      ann.status,
    ].join("|");
    const bucket = rawGroups.get(key) ?? [];
    bucket.push(ann);
    rawGroups.set(key, bucket);
  }

  const bundles: BundledBorrowing[] = [];
  const bundlesByKey: Record<string, BundledBorrowing> = {};

  for (const [bundleKey, items] of rawGroups.entries()) {
    items.sort((a, b) => a.borrowing_id.localeCompare(b.borrowing_id));
    const sample = items[0];
    const rawRecipient = sample.recipient_node_id || sample.taxon_id;
    const visibleRecipient =
      resolveVisibleRecipientNode(rawRecipient, snapshot, layout) ?? rawRecipient;

    const recipientNode = snapshot.nodes[visibleRecipient];
    const recipientEdge: LayoutEdge | undefined = layout.edgesByChildId[visibleRecipient];
    const recipientEdgeKey =
      recipientEdge?.edgeKey ??
      (recipientNode?.parent_id
        ? makeEdgeKey(recipientNode.parent_id, visibleRecipient)
        : null);

    const branchRules =
      recipientNode?.parent_id
        ? getBranchRulesForEdge(snapshot.branch_rules, recipientNode.parent_id, visibleRecipient)
        : [];
    const m = branchRules.length;

    const ancestors = getAncestorIds(snapshot.nodes, visibleRecipient);
    const descendants = getDescendantIds(snapshot.nodes, visibleRecipient);

    const warnings: BorrowingChronologyWarning[] = [];

    // Check donor status: unknown, external, or anachronistic (ancestor/descendant/self)
    const isUnknownDonor = sample.donor === "?" || sample.donor.toLowerCase() === "unknown";
    const donorInTree = Boolean(snapshot.nodes[sample.donor]);
    const isExternalDonor = isUnknownDonor || !donorInTree;

    if (
      donorInTree &&
      (sample.donor === visibleRecipient ||
        ancestors.has(sample.donor) ||
        descendants.has(sample.donor))
    ) {
      warnings.push({
        kind: "anachronistic_donor",
        severity: "attention",
        label: "! anachronistic donor",
        detail:
          sample.donor === visibleRecipient
            ? `Donor ${sample.donor} is identical to recipient ${visibleRecipient}.`
            : ancestors.has(sample.donor)
              ? `Donor ${sample.donor} is an ancestor of recipient ${visibleRecipient} (non-contemporaneous lineage).`
              : `Donor ${sample.donor} is a descendant of recipient ${visibleRecipient} (non-contemporaneous lineage).`,
      });
    }

    // Evaluate after_rule and before_rule bounds
    const afterLoc = sample.after_rule
      ? locateRuleRelativeToRecipient(
          sample.after_rule,
          visibleRecipient,
          recipientEdgeKey,
          ancestors,
          descendants,
          ruleIndex,
        )
      : null;

    const beforeLoc = sample.before_rule
      ? locateRuleRelativeToRecipient(
          sample.before_rule,
          visibleRecipient,
          recipientEdgeKey,
          ancestors,
          descendants,
          ruleIndex,
        )
      : null;

    let hasStaleRule = false;
    let hasInvalidOrder = false;

    if (sample.after_rule && !afterLoc) {
      hasStaleRule = true;
      warnings.push({
        kind: "stale_rule_removed",
        severity: "attention",
        label: `stale constraint (${sample.after_rule} removed)`,
        detail: `Referenced after_rule ${sample.after_rule} no longer exists on any active branch.`,
      });
    }
    if (sample.before_rule && !beforeLoc) {
      hasStaleRule = true;
      warnings.push({
        kind: "stale_rule_removed",
        severity: "attention",
        label: `stale constraint (${sample.before_rule} removed)`,
        detail: `Referenced before_rule ${sample.before_rule} no longer exists on any active branch.`,
      });
    }

    // Cross-branch clamping annotations
    let tLow = 0.06;
    let tHigh = 0.94;
    let afterSameIdx: number | null = null;
    let beforeSameIdx: number | null = null;

    if (afterLoc) {
      if (afterLoc.relationToRecipient === "same_branch") {
        afterSameIdx = afterLoc.index;
        tLow = ruleOrdinalPosition(afterLoc.index, m);
      } else if (afterLoc.relationToRecipient === "ancestor_branch") {
        tLow = 0.04;
        warnings.push({
          kind: "cross_branch_clamp",
          severity: "info",
          label: `after ancestral ${sample.after_rule}`,
          detail: `Rule ${sample.after_rule} sits on ancestral branch ${afterLoc.edgeKey}; lower bound clamped to start of ${recipientEdgeKey ?? visibleRecipient}.`,
        });
      } else if (afterLoc.relationToRecipient === "descendant_branch") {
        tLow = 0.96;
        warnings.push({
          kind: "cross_branch_clamp",
          severity: "info",
          label: `after descendant ${sample.after_rule}`,
          detail: `Rule ${sample.after_rule} sits on descendant branch ${afterLoc.edgeKey}; lower bound clamped to end of ${recipientEdgeKey ?? visibleRecipient}.`,
        });
      } else {
        // Donor-lineage or unrelated branch rule: note without NaN
        warnings.push({
          kind: "cross_branch_clamp",
          severity: "info",
          label: `after ${afterLoc.edgeKey} ${sample.after_rule}`,
          detail: `Rule ${sample.after_rule} lies on branch ${afterLoc.edgeKey} (outside recipient lineage).`,
        });
      }
    }

    if (beforeLoc) {
      if (beforeLoc.relationToRecipient === "same_branch") {
        beforeSameIdx = beforeLoc.index;
        tHigh = ruleOrdinalPosition(beforeLoc.index, m);
      } else if (beforeLoc.relationToRecipient === "descendant_branch") {
        tHigh = 0.96;
        warnings.push({
          kind: "cross_branch_clamp",
          severity: "info",
          label: `before descendant ${sample.before_rule}`,
          detail: `Rule ${sample.before_rule} sits on descendant branch ${beforeLoc.edgeKey}; upper bound clamped to end of ${recipientEdgeKey ?? visibleRecipient}.`,
        });
      } else if (beforeLoc.relationToRecipient === "ancestor_branch") {
        tHigh = 0.04;
        warnings.push({
          kind: "cross_branch_clamp",
          severity: "info",
          label: `before ancestral ${sample.before_rule}`,
          detail: `Rule ${sample.before_rule} sits on ancestral branch ${beforeLoc.edgeKey}; upper bound clamped to start of ${recipientEdgeKey ?? visibleRecipient}.`,
        });
      } else {
        warnings.push({
          kind: "cross_branch_clamp",
          severity: "info",
          label: `before ${beforeLoc.edgeKey} ${sample.before_rule}`,
          detail: `Rule ${sample.before_rule} lies on branch ${beforeLoc.edgeKey} (outside recipient lineage).`,
        });
      }
    }

    // Check contradictory bounds: after_rule >= before_rule on same branch, or descendant-after + ancestor-before
    if (afterSameIdx !== null && beforeSameIdx !== null && afterSameIdx >= beforeSameIdx) {
      hasInvalidOrder = true;
      warnings.push({
        kind: "invalid_order",
        severity: "error",
        label: "! invalid order",
        detail: `Contradictory chronology: after_rule ${sample.after_rule} (#${afterSameIdx + 1}) is not earlier than before_rule ${sample.before_rule} (#${beforeSameIdx + 1}).`,
      });
    } else if (
      afterLoc &&
      beforeLoc &&
      afterLoc.relationToRecipient === "descendant_branch" &&
      beforeLoc.relationToRecipient === "ancestor_branch"
    ) {
      hasInvalidOrder = true;
      warnings.push({
        kind: "invalid_order",
        severity: "error",
        label: "! invalid order",
        detail: `Contradictory cross-branch chronology: after descendant ${sample.after_rule} yet before ancestral ${sample.before_rule}.`,
      });
    } else if (
      afterLoc?.relationToRecipient === "descendant_branch" &&
      beforeLoc?.relationToRecipient === "same_branch"
    ) {
      hasInvalidOrder = true;
      warnings.push({
        kind: "invalid_order",
        severity: "error",
        label: "! invalid order",
        detail: `Contradictory chronology: after descendant ${sample.after_rule} yet before recipient-branch ${sample.before_rule}.`,
      });
    } else if (
      afterLoc?.relationToRecipient === "same_branch" &&
      beforeLoc?.relationToRecipient === "ancestor_branch"
    ) {
      hasInvalidOrder = true;
      warnings.push({
        kind: "invalid_order",
        severity: "error",
        label: "! invalid order",
        detail: `Contradictory chronology: after recipient-branch ${sample.after_rule} yet before ancestral ${sample.before_rule}.`,
      });
    }

    // Determine visual placementKind: tight inter-rule slot vs interval bracket vs whole-branch dashed bracket
    let placementKind: BundledBorrowing["placementKind"] = "interval";
    if (hasStaleRule || hasInvalidOrder) {
      placementKind = "whole_branch";
      tLow = 0.08;
      tHigh = 0.92;
    } else if (m === 0) {
      placementKind = "slot";
      tLow = 0.5;
      tHigh = 0.5;
    } else if (
      afterSameIdx !== null &&
      beforeSameIdx !== null &&
      beforeSameIdx === afterSameIdx + 1
    ) {
      // Exact tight inter-rule slot between r_i and r_{i+1}
      placementKind = "slot";
      const mid = (tLow + tHigh) / 2;
      tLow = mid;
      tHigh = mid;
    } else if (afterSameIdx !== null && beforeSameIdx === null && afterSameIdx === m - 1 && !sample.before_rule) {
      // Strictly after last rule -> tight post-cascade slot
      placementKind = "slot";
      const slotT = (ruleOrdinalPosition(m - 1, m) + 1) / 2;
      tLow = slotT;
      tHigh = slotT;
    } else if (beforeSameIdx !== null && afterSameIdx === null && beforeSameIdx === 0 && !sample.after_rule) {
      // Strictly before first rule -> tight pre-cascade slot
      placementKind = "slot";
      const slotT = ruleOrdinalPosition(0, m) / 2;
      tLow = slotT;
      tHigh = slotT;
    } else if (!sample.after_rule && !sample.before_rule) {
      // Unbounded on branch with rules -> full branch interval bracket
      placementKind = "interval";
      tLow = 0.08;
      tHigh = 0.92;
    } else {
      // Multi-rule or partially bounded window
      placementKind = "interval";
      if (tLow > tHigh) {
        const tmp = tLow;
        tLow = tHigh;
        tHigh = tmp;
      }
      if (Math.abs(tHigh - tLow) < 0.04) {
        placementKind = "slot";
      }
    }

    const tMid = (tLow + tHigh) / 2;
    const stratumLabels = Array.from(
      new Set(items.map((i) => i.stratum_label).filter((s): s is string => Boolean(s))),
    );

    const bundle: BundledBorrowing = {
      bundleKey,
      donor: sample.donor,
      recipientNodeId: visibleRecipient,
      recipientEdgeKey,
      status: sample.status,
      afterRule: sample.after_rule,
      beforeRule: sample.before_rule,
      items,
      count: items.length,
      stratumLabels,
      placementKind,
      tLow,
      tHigh,
      tMid,
      isExternalDonor,
      isUnknownDonor,
      warnings,
    };

    bundles.push(bundle);
    bundlesByKey[bundleKey] = bundle;
  }

  // Group shared-slot collisions (within 12px on the same recipient edge) into stacks (§5.4)
  const slotStacks: SlotStackGroup[] = [];
  const edgeBuckets = new Map<string, { x: number; y: number; bundle: BundledBorrowing }[]>();

  for (const bundle of bundles) {
    if (!bundle.recipientEdgeKey) continue;
    const edge = layout.edgesByKey[bundle.recipientEdgeKey];
    if (!edge) continue;
    const x = branchTToX(edge, bundle.tMid);
    const y = edge.horizontalY;
    const list = edgeBuckets.get(edge.edgeKey) ?? [];
    list.push({ x, y, bundle });
    edgeBuckets.set(edge.edgeKey, list);
  }

  for (const [edgeKey, entries] of edgeBuckets.entries()) {
    entries.sort((a, b) => a.x - b.x || a.bundle.donor.localeCompare(b.bundle.donor));
    const clusters: { xSum: number; count: number; y: number; bundles: BundledBorrowing[] }[] = [];
    for (const entry of entries) {
      const last = clusters[clusters.length - 1];
      if (last && Math.abs(entry.x - last.xSum / last.count) <= 18) {
        last.xSum += entry.x;
        last.count += 1;
        last.bundles.push(entry.bundle);
      } else {
        clusters.push({
          xSum: entry.x,
          count: 1,
          y: entry.y,
          bundles: [entry.bundle],
        });
      }
    }
    clusters.forEach((c, idx) => {
      slotStacks.push({
        stackKey: `${edgeKey}#slot${idx}`,
        edgeKey,
        x: c.xSum / c.count,
        y: c.y,
        bundles: c.bundles,
      });
    });
  }

  // External / unknown-source loans render plainly right on the recipient branch
  // (no top External Contact Rail or "? Unresolved" rail pill).
  const externalRailAnchors: ExternalDonorAnchor[] = [];
  const externalAnchorByDonor: Record<string, ExternalDonorAnchor> = {};

  return {
    bundles,
    bundlesByKey,
    slotStacks,
    externalRailAnchors,
    externalAnchorByDonor,
  };
}

/**
 * Compute smooth bundled cubic Bézier path for on-demand internal-to-internal contact arcs (§5.4).
 * External / unknown donors render plainly on the recipient branch and have no curved rail arc.
 */
export function computeBorrowingArcPath(
  bundle: BundledBorrowing,
  layout: CladogramLayout,
  _externalAnchorByDonor?: Record<string, ExternalDonorAnchor>,
): { path: string; sx: number; sy: number; tx: number; ty: number; strokeWidth: number } | null {
  if (bundle.isExternalDonor) return null;
  if (!bundle.recipientEdgeKey) return null;
  const targetEdge = layout.edgesByKey[bundle.recipientEdgeKey];
  if (!targetEdge) return null;

  const tx = branchTToX(targetEdge, bundle.tMid);
  const ty = targetEdge.horizontalY;
  // Logarithmic stroke width scaling 1.25..2.5px by form count (§5.4)
  const strokeWidth = Math.min(2.5, 1.25 + Math.log2(Math.max(1, bundle.count)) * 0.35);

  const donorNode = layout.nodesById[bundle.donor];
  if (!donorNode) return null;

  const sx = donorNode.x;
  const sy = donorNode.y;
  const dy = ty - sy;
  const absDy = Math.abs(dy);

  // Route via gentle outward bow / vertical gutter outside internal branch trunks
  const sameDepthOrLeaf = donorNode.isLeaf && Math.abs(sx - tx) < 120;
  if (sameDepthOrLeaf) {
    const gx = Math.max(sx, tx) + Math.min(90, 36 + absDy * 0.18);
    const path = `M ${sx} ${sy} C ${gx} ${sy}, ${gx} ${ty}, ${tx} ${ty}`;
    return { path, sx, sy, tx, ty, strokeWidth };
  }

  const bow = Math.min(84, Math.max(26, absDy * 0.28));
  const c1x = sx + (tx >= sx ? bow * 0.55 : -bow * 0.55);
  const c1y = sy + (dy >= 0 ? bow * 0.25 : -bow * 0.25);
  const c2x = tx + (sx >= tx ? bow * 0.45 : -bow * 0.45);
  const c2y = ty + (dy >= 0 ? -bow * 0.35 : bow * 0.35);
  const path = `M ${sx} ${sy} C ${c1x} ${c1y}, ${c2x} ${c2y}, ${tx} ${ty}`;
  return { path, sx, sy, tx, ty, strokeWidth };
}
