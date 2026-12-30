import { describe, expect, it } from "vitest";
import type { WorkspaceSnapshot } from "@/types/workspace";
import {
  formatEntityModelContext,
  formatFocusModelContext,
  formatSteerModelContext,
} from "./contextFormatter";

const SAMPLE_SNAPSHOT: WorkspaceSnapshot = {
  rev: 4,
  trigger_tool: "mark_borrowing",
  trigger_rationale: "Quarantine loan in D",
  nodes: {
    Root: {
      node_id: "Root",
      rationale: "Initial root",
      parent_id: null,
      children: ["Proto_AB", "C", "D"],
      is_leaf: false,
      created_at_rev: 0,
      origin: "initial_polytomy",
      defining_rule_ids: [],
    },
    Proto_AB: {
      node_id: "Proto_AB",
      rationale: "Shared *p > f lenition",
      parent_id: "Root",
      children: ["A", "B"],
      is_leaf: false,
      created_at_rev: 1,
      origin: "agent_proposed",
      defining_rule_ids: ["r1"],
    },
    A: {
      node_id: "A",
      rationale: "",
      parent_id: "Proto_AB",
      children: [],
      is_leaf: true,
      created_at_rev: 0,
      origin: "initial_polytomy",
      defining_rule_ids: [],
    },
    B: {
      node_id: "B",
      rationale: "",
      parent_id: "Proto_AB",
      children: [],
      is_leaf: true,
      created_at_rev: 0,
      origin: "initial_polytomy",
      defining_rule_ids: [],
    },
    C: {
      node_id: "C",
      rationale: "",
      parent_id: "Root",
      children: [],
      is_leaf: true,
      created_at_rev: 0,
      origin: "initial_polytomy",
      defining_rule_ids: [],
    },
    D: {
      node_id: "D",
      rationale: "",
      parent_id: "Root",
      children: [],
      is_leaf: true,
      created_at_rev: 0,
      origin: "initial_polytomy",
      defining_rule_ids: [],
    },
  },
  active_focus_node_ids: ["Root", "Proto_AB"],
  branch_rules: {
    "Root->Proto_AB": [
      {
        rule_id: "r1",
        rationale: "Regular bilabial stop lenition",
        dsl: "p > f",
        operation: "substitute",
        tier: "segmental",
        status: "active",
        notes: "",
        created_at_rev: 2,
      },
    ],
  },
  cognate_clusters: {},
  borrowings: {
    "D:C012:1": {
      borrowing_id: "b1",
      form_id: "D:C012:1",
      taxon_id: "D",
      concept_id: "C012",
      recipient_node_id: "D",
      donor: "Arabic",
      status: "borrowed",
      after_rule: "r1",
      before_rule: null,
      stratum_label: "post-lenition",
      rationale: "Exotic uvular q and z outside inherited inventory",
      created_at_rev: 4,
      updated_at_rev: 4,
    },
  },
  semantic_shifts: [],
  morpheme_patterns: [],
  orthography_emendations: {},
  promoted_proto_revisions: {},
  node_proto_lexicons: {
    Proto_AB: {
      node_id: "Proto_AB",
      hypothesis_id: "h1",
      committed_at_rev: 2,
      proto_forms_by_concept: {
        C001: ["f", "a", "t", "a"],
      },
      source_cluster_by_concept: {},
      beam_candidates_by_concept: {},
      backfilled_concepts: [],
      reconstructed_concept_count: 1,
      total_target_concepts: 12,
      forward_exact_match_rate: 1.0,
      unaccounted_column_rate: 0.0,
      status: "draft",
      anomalies: [],
    },
  },
  archived_clades: [],
  reverted_history_notes: [],
  open_diagnostics: [],
  root_ambiguity_declared: false,
  declared_ambiguities: [],
  final_summary_notes: "",
  active_alignment_overlay_id: null,
  active_segmentation_overlay_id: null,
  segmentation_overlays: {},
  alignment_overlays: {},
};

describe("MCP App contextFormatter", () => {
  it("formats proto-node selection with sample proto-forms and incoming rules", () => {
    const ctx = formatEntityModelContext(
      { kind: "node", nodeId: "Proto_AB" },
      SAMPLE_SNAPSHOT,
      { datasetId: "demo_fam" },
    );
    expect(ctx.label).toBe("Node Proto_AB (rev 4)");
    expect(ctx.text).toContain("Selected Proto-Node: Proto_AB");
    expect(ctx.text).toContain("C001=*f a t a");
    expect(ctx.text).toContain("r1: p > f");
  });

  it("formats branch & specific rule selection cleanly", () => {
    const ctx = formatEntityModelContext(
      {
        kind: "branch",
        parentId: "Root",
        childId: "Proto_AB",
        edgeKey: "Root->Proto_AB",
        ruleId: "r1",
      },
      SAMPLE_SNAPSHOT,
      { datasetId: "demo_fam" },
    );
    expect(ctx.label).toContain("r1: p > f");
    expect(ctx.text).toContain("Focused Rule: r1 (p > f)");
    expect(ctx.text).toContain("<-- selected");
  });

  it("formats leaf and borrowing bundle selections", () => {
    const leaf = formatEntityModelContext(
      { kind: "leaf", taxonId: "D" },
      SAMPLE_SNAPSHOT,
      { datasetId: "demo_fam" },
    );
    expect(leaf.label).toBe("Taxon D");
    expect(leaf.text).toContain("b1 form=D:C012:1");

    const loan = formatEntityModelContext(
      { kind: "borrowing", bundleKey: "Arabic->D", borrowingIds: ["b1"] },
      SAMPLE_SNAPSHOT,
      { datasetId: "demo_fam" },
    );
    expect(loan.label).toContain("Arabic");
    expect(loan.text).toContain("after r1");
  });

  it("formats focus and steering helpers", () => {
    const focus = formatFocusModelContext(["Root", "Proto_AB"], 4, "demo_fam");
    expect(focus.label).toBe("Focus: Root, Proto_AB");
    expect(focus.text).toContain("set_board_focus");

    const steer = formatSteerModelContext("Check *p > f conditioning on Proto_AB", 4, "demo_fam");
    expect(steer.text).toContain("rev=4");
    expect(steer.text).toContain("Check *p > f");
  });
});
