import { describe, expect, it } from "vitest";
import {
  computeBorrowingArcPath,
  computeBorrowingBundles,
  describeBorrowingTiming,
  formatBorrowingBranchPill,
} from "@/lib/borrowingLayout";
import {
  buildFixture28LeafSnapshot,
  FIXTURE_SNAPSHOT_REV0,
  FIXTURE_SNAPSHOT_REV14,
} from "@/lib/fixtures";
import {
  computeAutoCollapsedClades,
  computeCladogramLayout,
  computeDisplayLeafLabels,
  ruleOrdinalPosition,
} from "@/lib/treeLayout";

describe("Fixed cladistic-depth cladogram layout (§5.2)", () => {
  it("right-aligns all terminal leaves and NEVER stretches branch length by rule count", () => {
    const layoutBase = computeCladogramLayout(FIXTURE_SNAPSHOT_REV14, {
      viewportWidth: 900,
      viewportHeight: 540,
      showExternalRail: true,
    });

    // Clone snapshot with 15 extra rules on Root->N01 and 0 on Root->N02
    const heavyRulesSnap = structuredClone(FIXTURE_SNAPSHOT_REV14);
    for (let i = 20; i < 35; i++) {
      heavyRulesSnap.branch_rules["Root->N01"].push({
        rule_id: `R${i}`,
        operation: "substitute",
        dsl: `a > o / _ #`,
        tier: "vowel",
        rationale: "Extra test rule",
        notes: "",
        status: "active",
        created_at_rev: 14,
      });
    }

    const layoutHeavy = computeCladogramLayout(heavyRulesSnap, {
      viewportWidth: 900,
      viewportHeight: 540,
      showExternalRail: true,
    });

    expect(layoutHeavy.colStep).toBe(layoutBase.colStep);
    expect(layoutHeavy.nodesById["N01"].x).toBe(layoutBase.nodesById["N01"].x);
    expect(layoutHeavy.nodesById["N02"].x).toBe(layoutBase.nodesById["N02"].x);

    // All terminal leaves share identical X coordinate
    const leafXs = new Set(
      layoutBase.nodes.filter((n) => n.isLeaf).map((n) => n.x),
    );
    expect(leafXs.size).toBe(1);
  });

  it("lays out rev=0 flat polytomy cleanly with stable node_id keys", () => {
    const layout0 = computeCladogramLayout(FIXTURE_SNAPSHOT_REV0, {
      viewportWidth: 800,
      viewportHeight: 500,
    });
    expect(layout0.nodesById["Root"].depth).toBe(0);
    expect(layout0.visibleLeafCount).toBe(8);
    expect(layout0.edges).toHaveLength(8);
  });

  it("auto-collapses top-level clades when > 25 leaves (§5.1)", () => {
    const snap28 = buildFixture28LeafSnapshot();
    const collapsed = computeAutoCollapsedClades(snap28, 25);
    expect(collapsed.size).toBe(3);
    expect(collapsed.has("C1")).toBe(true);

    const layoutCollapsed = computeCladogramLayout(snap28, {
      viewportWidth: 900,
      viewportHeight: 540,
      collapsedNodeIds: collapsed,
    });
    expect(layoutCollapsed.visibleLeafCount).toBe(3);
    expect(layoutCollapsed.nodesById["C1"].hiddenLeafCount).toBe(10);
  });

  it("computes ordinal rule positions invariant to chip collapse", () => {
    expect(ruleOrdinalPosition(0, 3)).toBeCloseTo(0.25);
    expect(ruleOrdinalPosition(1, 3)).toBeCloseTo(0.5);
    expect(ruleOrdinalPosition(2, 3)).toBeCloseTo(0.75);
  });

  it("strips shared <dataset>: prefix from SVG leaf display labels while preserving casing and full nodeId", () => {
    const prefixedSnap = structuredClone(FIXTURE_SNAPSHOT_REV0);
    prefixedSnap.nodes = {
      Root: {
        node_id: "Root",
        rationale: "",
        parent_id: null,
        children: [
          "DavletshinAztecan:ClassicalNahuatl",
          "DavletshinAztecan:Pipil",
          "DavletshinAztecan:Pochutec",
        ],
        is_leaf: false,
        defining_rule_ids: [],
        created_at_rev: 0,
        origin: "initial_polytomy",
      },
      "DavletshinAztecan:ClassicalNahuatl": {
        node_id: "DavletshinAztecan:ClassicalNahuatl",
        rationale: "",
        parent_id: "Root",
        children: [],
        is_leaf: true,
        defining_rule_ids: [],
        created_at_rev: 0,
        origin: "initial_polytomy",
      },
      "DavletshinAztecan:Pipil": {
        node_id: "DavletshinAztecan:Pipil",
        rationale: "",
        parent_id: "Root",
        children: [],
        is_leaf: true,
        defining_rule_ids: [],
        created_at_rev: 0,
        origin: "initial_polytomy",
      },
      "DavletshinAztecan:Pochutec": {
        node_id: "DavletshinAztecan:Pochutec",
        rationale: "",
        parent_id: "Root",
        children: [],
        is_leaf: true,
        defining_rule_ids: [],
        created_at_rev: 0,
        origin: "initial_polytomy",
      },
    };

    const labels = computeDisplayLeafLabels(prefixedSnap.nodes);
    expect(labels["DavletshinAztecan:ClassicalNahuatl"]).toBe("ClassicalNahuatl");
    expect(labels["DavletshinAztecan:Pipil"]).toBe("Pipil");
    expect(labels["DavletshinAztecan:Pochutec"]).toBe("Pochutec");

    const layout = computeCladogramLayout(prefixedSnap, {
      viewportWidth: 800,
      viewportHeight: 400,
    });
    expect(layout.nodesById["DavletshinAztecan:ClassicalNahuatl"].displayLabel).toBe(
      "ClassicalNahuatl",
    );
    expect(layout.nodesById["DavletshinAztecan:ClassicalNahuatl"].nodeId).toBe(
      "DavletshinAztecan:ClassicalNahuatl",
    );

    // Mixed prefixes must NOT be stripped
    const mixedLabels = computeDisplayLeafLabels({
      ...prefixedSnap.nodes,
      "OtherFamily:Pochutec": {
        ...prefixedSnap.nodes["DavletshinAztecan:Pochutec"],
        node_id: "OtherFamily:Pochutec",
      },
    });
    expect(mixedLabels["DavletshinAztecan:ClassicalNahuatl"]).toBe(
      "DavletshinAztecan:ClassicalNahuatl",
    );
  });
});

describe("Borrowing bundling & ALL 6 relative-chronology edge cases (§5.4)", () => {
  const layout = computeCladogramLayout(FIXTURE_SNAPSHOT_REV14, {
    viewportWidth: 960,
    viewportHeight: 560,
    showExternalRail: true,
  });
  const geom = computeBorrowingBundles(FIXTURE_SNAPSHOT_REV14, layout, {
    includeClearedInherited: false,
  });

  it("1. Bundles duplicate (donor, recipient, bounds, status) annotations into one pill (←L05 ×2)", () => {
    const b = geom.bundles.find(
      (x) => x.donor === "L05" && x.recipientNodeId === "N01",
    );
    expect(b).toBeDefined();
    expect(b!.count).toBe(2);
    expect(b!.placementKind).toBe("slot");
    expect(b!.warnings).toHaveLength(0);
  });

  it("2. Groups shared-slot collisions on Root->N01 into one SlotStackGroup with >= 3 bundles", () => {
    const n01Stack = geom.slotStacks.find(
      (s) => s.edgeKey === "Root->N01" && s.bundles.length >= 3,
    );
    expect(n01Stack).toBeDefined();
    expect(n01Stack!.bundles.map((b) => b.donor).sort()).toEqual(["?", "Arabic", "L05"]);
  });

  it("3. Clamps cross-branch ancestral rule bound (R1 on Root->N01 for recipient N03) with annotation", () => {
    const b = geom.bundles.find(
      (x) => x.donor === "L06" && x.recipientNodeId === "N03",
    );
    expect(b).toBeDefined();
    expect(b!.tLow).toBeCloseTo(0.04);
    expect(b!.warnings.some((w) => w.kind === "cross_branch_clamp" && w.label.includes("ancestral R1"))).toBe(
      true,
    );
  });

  it("4. Degrades deleted/missing rule_id (R99) to whole-branch dashed bracket with stale warning", () => {
    const b = geom.bundles.find(
      (x) => x.donor === "L03" && x.recipientNodeId === "L05",
    );
    expect(b).toBeDefined();
    expect(b!.placementKind).toBe("whole_branch");
    expect(b!.warnings.some((w) => w.kind === "stale_rule_removed")).toBe(true);
  });

  it("5. Flags contradictory bounds (after_rule R11 >= before_rule R10) as crimson invalid_order with finite coords", () => {
    const b = geom.bundles.find(
      (x) => x.donor === "L07" && x.recipientNodeId === "N02",
    );
    expect(b).toBeDefined();
    expect(b!.warnings.some((w) => w.kind === "invalid_order" && w.severity === "error")).toBe(
      true,
    );
    expect(Number.isFinite(b!.tLow)).toBe(true);
    expect(Number.isFinite(b!.tHigh)).toBe(true);
    expect(Number.isFinite(b!.tMid)).toBe(true);
  });

  it("6. Flags ancestral/descendant donor (N01 -> L01) as anachronistic_donor", () => {
    const b = geom.bundles.find(
      (x) => x.donor === "N01" && x.recipientNodeId === "L01",
    );
    expect(b).toBeDefined();
    expect(b!.warnings.some((w) => w.kind === "anachronistic_donor")).toBe(true);
  });

  it("removes External Contact Rail, formats external/unknown branch pills plainly, and generates valid internal Bézier arcs", () => {
    expect(geom.externalRailAnchors).toHaveLength(0);
    expect(Object.keys(geom.externalAnchorByDonor)).toHaveLength(0);

    const unknownBundle = geom.bundles.find((b) => b.donor === "?");
    const arabicBundle = geom.bundles.find((b) => b.donor === "Arabic");
    const internalBundle = geom.bundles.find((b) => b.donor === "L05" && b.recipientNodeId === "N01");

    expect(unknownBundle).toBeDefined();
    expect(formatBorrowingBranchPill(unknownBundle!)).toBe("← external / unknown (1)");
    expect(computeBorrowingArcPath(unknownBundle!, layout)).toBeNull();

    expect(arabicBundle).toBeDefined();
    expect(formatBorrowingBranchPill(arabicBundle!)).toBe("← Arabic (1)");
    expect(computeBorrowingArcPath(arabicBundle!, layout)).toBeNull();

    // EXT_SUBSTRATE renders cleanly as single shared stratum_label or "external"
    expect(
      formatBorrowingBranchPill({
        ...arabicBundle!,
        donor: "EXT_SUBSTRATE",
        count: 3,
        items: [{ ...arabicBundle!.items[0]!, stratum_label: "Spanish" }],
      }),
    ).toBe("← Spanish (3)");
    expect(
      formatBorrowingBranchPill({
        ...arabicBundle!,
        donor: "EXT_SUBSTRATE",
        count: 2,
        items: [{ ...arabicBundle!.items[0]!, stratum_label: null }],
      }),
    ).toBe("← external (2)");

    expect(internalBundle).toBeDefined();
    expect(formatBorrowingBranchPill(internalBundle!)).toBe("← L05 (2)");
    const arc = computeBorrowingArcPath(internalBundle!, layout);
    expect(arc).not.toBeNull();
    expect(arc!.path).not.toContain("NaN");
    expect(arc!.strokeWidth).toBeGreaterThanOrEqual(1.25);
    expect(arc!.strokeWidth).toBeLessThanOrEqual(2.5);

    // Plain-English timing explanations
    const edgeRules = layout.edgesByKey[internalBundle!.recipientEdgeKey!]?.rules ?? [];
    expect(describeBorrowingTiming(internalBundle!, edgeRules)).toMatch(
      /Entered after rule #1, before rule #2/,
    );
    expect(
      describeBorrowingTiming(
        { ...unknownBundle!, afterRule: null, beforeRule: null, warnings: [] },
        [],
      ),
    ).toBe("Timing relative to sound changes: anywhere along this branch");
  });
});
