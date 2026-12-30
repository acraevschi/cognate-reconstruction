/**
 * Fixed Cladistic-Depth Horizontal Rectangular Cladogram Layout Engine (§5.2).
 *
 * Invariants:
 * - TreeNodeState has NO branch_length: every cladistic depth level receives a uniform
 *   horizontal column step (COL_STEP). Leaves align strictly on the terminal column.
 *   Branch width NEVER stretches by rule count!
 * - Stable node_id keys allow smooth CSS/SVG interpolation during polytomy -> clade morphing.
 * - Supports clade collapsing (auto-collapsing > 25 leaves in Stitched Full Tree mode).
 * - Polytomy-gap-aware collision-free node label placement (scoreCladoBox pattern).
 */

import { hierarchy, type HierarchyNode } from "d3-hierarchy";
import type { OrderedSoundRule, TreeNodeState, WorkspaceSnapshot } from "@/types/workspace";

export interface LayoutNode {
  nodeId: string;
  displayLabel: string;
  node: TreeNodeState;
  depth: number;
  maxSubtreeDepth: number;
  x: number;
  y: number;
  isLeaf: boolean;
  isCollapsed: boolean;
  hiddenLeafCount: number;
  labelPlacement: {
    dx: number;
    dy: number;
    anchor: "start" | "middle" | "end";
  };
}

export interface LayoutEdge {
  edgeKey: string;
  parentId: string;
  childId: string;
  childIsLeaf: boolean;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  /** Elbow corner at (x1, y2) -> horizontal segment runs from x1 to x2 at y2 */
  horizontalStartX: number;
  horizontalEndX: number;
  horizontalY: number;
  rules: OrderedSoundRule[];
  definingRuleIds: Set<string>;
}

export interface CladogramLayout {
  nodes: LayoutNode[];
  nodesById: Record<string, LayoutNode>;
  edges: LayoutEdge[];
  edgesByKey: Record<string, LayoutEdge>;
  edgesByChildId: Record<string, LayoutEdge>;
  width: number;
  height: number;
  rowHeight: number;
  colStep: number;
  maxDepth: number;
  visibleLeafCount: number;
  totalLeafCount: number;
  topRailY: number;
  leftPad: number;
  rightPad: number;
  gutterX: number;
}

export interface TreeLayoutOptions {
  viewportWidth: number;
  viewportHeight: number;
  collapsedNodeIds?: ReadonlySet<string>;
  denseMacroMode?: boolean;
  showExternalRail?: boolean;
}

interface TreeDatum {
  nodeId: string;
  node: TreeNodeState;
  children?: TreeDatum[];
  isCollapsed?: boolean;
  hiddenLeafCount: number;
}

function countLeaves(nodes: Record<string, TreeNodeState>, nodeId: string): number {
  const n = nodes[nodeId];
  if (!n) return 0;
  if (n.is_leaf || n.children.length === 0) return 1;
  return n.children.reduce((acc, c) => acc + countLeaves(nodes, c), 0);
}

/**
 * Compute default auto-collapsed internal clades when > 25 leaves (e.g., Stitched Full Tree §5.1).
 */
export function computeAutoCollapsedClades(
  snapshot: WorkspaceSnapshot,
  leafThreshold = 25,
): Set<string> {
  const totalLeaves = Object.values(snapshot.nodes).filter((n) => n.is_leaf).length;
  const collapsed = new Set<string>();
  if (totalLeaves <= leafThreshold) return collapsed;

  const root = snapshot.nodes["Root"];
  if (!root) return collapsed;
  for (const childId of root.children) {
    const child = snapshot.nodes[childId];
    if (child && !child.is_leaf) {
      collapsed.add(childId);
    }
  }
  return collapsed;
}

/**
 * Canonical edge key format used across FamilyWorkspace (`parent->child`).
 * Also tolerates `parent→child` lookups if ever encountered.
 */
export function makeEdgeKey(parentId: string, childId: string): string {
  return `${parentId}->${childId}`;
}

export function getBranchRulesForEdge(
  branchRules: Record<string, OrderedSoundRule[]>,
  parentId: string,
  childId: string,
): OrderedSoundRule[] {
  const arrow = `${parentId}->${childId}`;
  if (branchRules[arrow]) return branchRules[arrow];
  const unicodeArrow = `${parentId}→${childId}`;
  if (branchRules[unicodeArrow]) return branchRules[unicodeArrow];
  const colon = `${parentId}:${childId}`;
  if (branchRules[colon]) return branchRules[colon];
  return [];
}

/**
 * Strip a shared `<dataset>:` prefix across all leaf taxon IDs for cleaner SVG canvas labels
 * (e.g. `DavletshinAztecan:ClassicalNahuatl` -> `ClassicalNahuatl`), preserving natural casing.
 * Canonical full IDs remain untouched on `nodeId` for tooltips, inspectors, and API calls.
 */
export function computeDisplayLeafLabels(
  nodes: Record<string, TreeNodeState>,
): Record<string, string> {
  const leafIds = Object.values(nodes)
    .filter((n) => n.is_leaf)
    .map((n) => n.node_id);

  const out: Record<string, string> = {};
  if (leafIds.length === 0) return out;

  let sharedPrefix: string | null = null;
  let allSharePrefix = true;

  for (const id of leafIds) {
    const colonIdx = id.indexOf(":");
    if (colonIdx <= 0 || colonIdx >= id.length - 1) {
      allSharePrefix = false;
      break;
    }
    const prefix = id.slice(0, colonIdx);
    if (sharedPrefix === null) {
      sharedPrefix = prefix;
    } else if (sharedPrefix !== prefix) {
      allSharePrefix = false;
      break;
    }
  }

  for (const id of leafIds) {
    out[id] = allSharePrefix && sharedPrefix ? id.slice(sharedPrefix.length + 1) : id;
  }
  return out;
}

/**
 * Compute fixed cladistic-depth cladogram layout from WorkspaceSnapshot.
 */
export function computeCladogramLayout(
  snapshot: WorkspaceSnapshot,
  options: TreeLayoutOptions,
): CladogramLayout {
  const nodesMap = snapshot.nodes;
  const collapsedSet = options.collapsedNodeIds ?? new Set<string>();
  const totalLeafCount = Object.values(nodesMap).filter((n) => n.is_leaf).length;
  const displayLeafLabels = computeDisplayLeafLabels(nodesMap);

  function buildDatum(nodeId: string, visited: Set<string>): TreeDatum {
    const node = nodesMap[nodeId];
    if (!node || visited.has(nodeId)) {
      return {
        nodeId,
        node: node ?? {
          node_id: nodeId,
          rationale: "",
          parent_id: null,
          children: [],
          is_leaf: true,
          defining_rule_ids: [],
          created_at_rev: 0,
          origin: "initial_polytomy",
        },
        hiddenLeafCount: 0,
      };
    }
    visited.add(nodeId);

    const isCollapsed = !node.is_leaf && nodeId !== "Root" && collapsedSet.has(nodeId);
    if (node.is_leaf || node.children.length === 0 || isCollapsed) {
      const hiddenLeafCount = isCollapsed ? countLeaves(nodesMap, nodeId) : 0;
      return {
        nodeId,
        node,
        isCollapsed,
        hiddenLeafCount,
      };
    }

    const validChildren = node.children.filter((cid) => Boolean(nodesMap[cid]));
    return {
      nodeId,
      node,
      isCollapsed: false,
      hiddenLeafCount: 0,
      children: validChildren.map((cid) => buildDatum(cid, new Set(visited))),
    };
  }

  const rootDatum = buildDatum("Root", new Set<string>());
  const rootHierarchy = hierarchy<TreeDatum>(rootDatum, (d) => d.children);

  // Order leaves cleanly (deterministic clade ordering preserving child order)
  const visibleLeaves = rootHierarchy.leaves();
  const visibleLeafCount = Math.max(visibleLeaves.length, 1);

  const maxDepth = Math.max(
    1,
    ...rootHierarchy.descendants().map((d) => d.depth),
  );

  // §5.2 Vertical spacing & top external contact rail clearance
  const topRailY = options.showExternalRail ? 44 : 20;
  const topPad = options.showExternalRail ? 82 : 42;
  const bottomPad = 48;
  const leftPad = 68;
  const maxLeafLabelLen = Math.max(
    6,
    ...visibleLeaves.map((l) => (displayLeafLabels[l.data.nodeId] ?? l.data.nodeId).length),
  );
  const rightPad = Math.max(148, Math.min(240, Math.round(maxLeafLabelLen * 7.2 + 44))); // Clearance for leaf taxon labels + gutter

  const availH = Math.max(240, options.viewportHeight - topPad - bottomPad);
  const rawRowH = availH / Math.max(visibleLeafCount, 6);
  const rowHeight = options.denseMacroMode
    ? Math.max(34, Math.min(48, rawRowH))
    : Math.max(46, Math.min(56, rawRowH));

  // §5.2 Fixed cladistic-depth column step (scaled cleanly to viewport width; never by rule count)
  const availW = Math.max(360, options.viewportWidth - leftPad - rightPad);
  const colStep = Math.max(138, Math.min(240, availW / maxDepth));

  const leafTerminalX = leftPad + maxDepth * colStep;

  // Assign Y bottom-up: leaves spaced by rowHeight, internal nodes centered on children
  const yByNode = new Map<HierarchyNode<TreeDatum>, number>();
  visibleLeaves.forEach((leaf, idx) => {
    yByNode.set(leaf, topPad + idx * rowHeight);
  });

  rootHierarchy.eachAfter((hNode) => {
    if (hNode.children && hNode.children.length > 0) {
      const firstY = yByNode.get(hNode.children[0]) ?? topPad;
      const lastY = yByNode.get(hNode.children[hNode.children.length - 1]) ?? topPad;
      yByNode.set(hNode, (firstY + lastY) / 2);
    }
  });

  // Compute max subtree depth for each node so internal nodes sit on fixed cladistic depth columns,
  // while terminal leaves (and collapsed clade terminals) right-align at leafTerminalX.
  const layoutNodes: LayoutNode[] = [];
  const nodesById: Record<string, LayoutNode> = {};

  rootHierarchy.each((hNode) => {
    const isTerminal = !hNode.children || hNode.children.length === 0;
    const x = isTerminal ? leafTerminalX : leftPad + hNode.depth * colStep;
    const y = yByNode.get(hNode) ?? topPad;

    // Polytomy-gap-aware internal label placement (strictly clear of y=0 incoming horizontal branch!)
    let labelPlacement: LayoutNode["labelPlacement"];
    if (isTerminal) {
      labelPlacement = { dx: 12, dy: 4, anchor: "start" };
    } else if (hNode.depth === 0) {
      labelPlacement = { dx: -12, dy: -2, anchor: "end" };
    } else {
      // Lift internal clade ID + micro-caption cleanly above the incoming horizontal branch (y=0)
      labelPlacement = { dx: -8, dy: -11, anchor: "end" };
    }

    const ln: LayoutNode = {
      nodeId: hNode.data.nodeId,
      displayLabel: hNode.data.node.is_leaf
        ? displayLeafLabels[hNode.data.nodeId] ?? hNode.data.nodeId
        : hNode.data.nodeId,
      node: hNode.data.node,
      depth: hNode.depth,
      maxSubtreeDepth: hNode.height,
      x,
      y,
      isLeaf: hNode.data.node.is_leaf,
      isCollapsed: Boolean(hNode.data.isCollapsed),
      hiddenLeafCount: hNode.data.hiddenLeafCount,
      labelPlacement,
    };
    layoutNodes.push(ln);
    nodesById[ln.nodeId] = ln;
  });

  const edges: LayoutEdge[] = [];
  const edgesByKey: Record<string, LayoutEdge> = {};
  const edgesByChildId: Record<string, LayoutEdge> = {};

  rootHierarchy.links().forEach((link) => {
    const parent = nodesById[link.source.data.nodeId];
    const child = nodesById[link.target.data.nodeId];
    if (!parent || !child) return;
    const edgeKey = makeEdgeKey(parent.nodeId, child.nodeId);
    const rules = getBranchRulesForEdge(snapshot.branch_rules, parent.nodeId, child.nodeId);
    const definingRuleIds = new Set(child.node.defining_rule_ids ?? []);
    const edge: LayoutEdge = {
      edgeKey,
      parentId: parent.nodeId,
      childId: child.nodeId,
      childIsLeaf: child.isLeaf,
      x1: parent.x,
      y1: parent.y,
      x2: child.x,
      y2: child.y,
      horizontalStartX: parent.x,
      horizontalEndX: child.x,
      horizontalY: child.y,
      rules,
      definingRuleIds,
    };
    edges.push(edge);
    edgesByKey[edgeKey] = edge;
    edgesByChildId[child.nodeId] = edge;
  });

  const width = Math.max(options.viewportWidth, leafTerminalX + rightPad);
  const height = Math.max(
    options.viewportHeight,
    topPad + Math.max(visibleLeafCount - 1, 1) * rowHeight + bottomPad,
  );

  // Vertical gutter X to the right of leaf labels for clean Bézier contact arc routing (§5.4)
  const gutterX = leafTerminalX + 118;

  return {
    nodes: layoutNodes,
    nodesById,
    edges,
    edgesByKey,
    edgesByChildId,
    width,
    height,
    rowHeight,
    colStep,
    maxDepth,
    visibleLeafCount,
    totalLeafCount,
    topRailY,
    leftPad,
    rightPad,
    gutterX,
  };
}

/**
 * Rectangular elbow SVG path: M x1 y1 L x1 y2 L x2 y2 (§1.3).
 */
export function rectangularElbowPath(edge: LayoutEdge): string {
  return `M ${edge.x1} ${edge.y1} L ${edge.x1} ${edge.y2} L ${edge.x2} ${edge.y2}`;
}

/**
 * Normalized ordinal rule position along a branch: pos(r_i) = i / (m + 1) (1-indexed),
 * invariant to chip collapse (§5.4).
 */
export function ruleOrdinalPosition(ruleIndex0: number, totalRules: number): number {
  if (totalRules <= 0) return 0.5;
  return (ruleIndex0 + 1) / (totalRules + 1);
}

/**
 * Reserve right-hand horizontal clearance on branches ending at internal nodes
 * so rule ticks and badges stay cleanly clear of internal clade labels (e.g. Former_Root, Proto_35).
 */
export function branchUsableSpan(edge: LayoutEdge): { startX: number; endX: number; usable: number } {
  const span = Math.max(20, edge.horizontalEndX - edge.horizontalStartX);
  const padStart = Math.min(14, span * 0.1);
  const internalLabelReserve = edge.childIsLeaf
    ? Math.min(16, span * 0.12)
    : Math.min(span * 0.46, Math.max(32, edge.childId.length * 5.6 + 14));
  const startX = edge.horizontalStartX + padStart;
  const endX = Math.max(startX + 12, edge.horizontalEndX - internalLabelReserve);
  return { startX, endX, usable: Math.max(12, endX - startX) };
}

/**
 * Convert normalized branch coordinate t in [0, 1] into pixel X on horizontal branch segment,
 * padded cleanly away from parent vertical trunk and internal child node labels.
 */
export function branchTToX(edge: LayoutEdge, t: number): number {
  const { startX, usable } = branchUsableSpan(edge);
  const clamped = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0.5));
  return startX + usable * clamped;
}
