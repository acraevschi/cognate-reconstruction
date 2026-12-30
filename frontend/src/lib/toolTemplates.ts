/**
 * Declarative 40-tool registry for Cognate Reconstruction Agent Stream (§4.3).
 *
 * Covers all 35 always-on tools + 4 gated tools + Stage-1 macro-triage:
 * - Gating metadata
 * - Read-only exploration folding eligibility (including dry-run detection)
 * - Milestone `rev` Spine flags
 * - Detail primitive mapping (TPL/RUL/DRV/MSA/LEX/KV/DIVIDER/MARKER/QA/AUDIT)
 * - 1-line domain summary formatting
 * - Deep-link extraction to the Tree / Workbench
 */

import type { TreeFocusTarget, WorkbenchTab } from "@/types/workbench";

export type ToolGate =
  | "always"
  | "include_paradigms"
  | "enable_ask_linguist"
  | "enable_promotion"
  | "stage1_triage";

export type ToolPrimitive =
  | "TPL"
  | "RUL"
  | "DRV"
  | "MSA"
  | "LEX"
  | "KV"
  | "DIVIDER"
  | "MARKER"
  | "QA"
  | "AUDIT";

export type DeepLinkTarget = TreeFocusTarget | { tab: WorkbenchTab; rev?: number } | null;

export interface ToolTemplateSpec {
  name: string;
  gate: ToolGate;
  foldable: boolean | "dry_run";
  isMilestone: boolean;
  primitive: ToolPrimitive;
  shortLabel: string;
  formatSummary: (
    args: Record<string, unknown> | null | undefined,
    result: unknown,
    fallbackSummary?: string,
  ) => string;
  extractDeepLink: (
    args: Record<string, unknown> | null | undefined,
    result: unknown,
    rev: number,
  ) => DeepLinkTarget;
}

/* -------------------------------------------------------------------------- */
/* Safe extraction helpers                                                    */
/* -------------------------------------------------------------------------- */

function asObj(val: unknown): Record<string, unknown> | null {
  return val !== null && typeof val === "object" && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

function asStr(val: unknown): string | null {
  if (typeof val === "string" && val.trim().length > 0) return val.trim();
  return null;
}

function asNum(val: unknown): number | null {
  if (typeof val === "number" && Number.isFinite(val)) return val;
  if (typeof val === "string" && val.trim() !== "") {
    const n = Number(val);
    if (Number.isFinite(n)) return n;
  }
  return null;
}

function asArr(val: unknown): unknown[] | null {
  return Array.isArray(val) ? val : null;
}

function pickStr(
  primary: Record<string, unknown> | null | undefined,
  secondary: Record<string, unknown> | null | undefined,
  ...keys: string[]
): string | null {
  for (const k of keys) {
    const v = asStr(primary?.[k]);
    if (v) return v;
  }
  for (const k of keys) {
    const v = asStr(secondary?.[k]);
    if (v) return v;
  }
  return null;
}

function pickNum(
  primary: Record<string, unknown> | null | undefined,
  secondary: Record<string, unknown> | null | undefined,
  ...keys: string[]
): number | null {
  for (const k of keys) {
    const v = asNum(primary?.[k]);
    if (v !== null) return v;
  }
  for (const k of keys) {
    const v = asNum(secondary?.[k]);
    if (v !== null) return v;
  }
  return null;
}

function pickCount(
  obj: Record<string, unknown> | null | undefined,
  ...keys: string[]
): number | null {
  if (!obj) return null;
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === "number" && Number.isFinite(v)) return v;
    if (Array.isArray(v)) return v.length;
    if (v && typeof v === "object") return Object.keys(v).length;
  }
  return null;
}

function formatPct(value: number | null): string | null {
  if (value === null) return null;
  const pct = value <= 1 && value >= 0 ? value * 100 : value;
  return `${Number.isInteger(pct) ? pct : pct.toFixed(1)}%`;
}

function parseEdgeKey(edgeKey: string | null): { parentId: string; childId: string } | null {
  if (!edgeKey) return null;
  const sep = edgeKey.includes("->") ? "->" : edgeKey.includes("→") ? "→" : null;
  if (!sep) return null;
  const [p, c] = edgeKey.split(sep).map((s) => s.trim());
  if (!p || !c) return null;
  return { parentId: p, childId: c };
}

function truncateText(text: string, maxLen = 42): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (clean.length <= maxLen) return clean;
  return `${clean.slice(0, maxLen - 1)}…`;
}

function formatStringList(val: unknown, maxItems = 4): string | null {
  const arr = asArr(val);
  if (!arr || arr.length === 0) return null;
  const items = arr.map((x) => (typeof x === "string" ? x : String(x))).filter(Boolean);
  if (items.length === 0) return null;
  if (items.length <= maxItems) return items.join(", ");
  return `${items.slice(0, maxItems).join(", ")}, +${items.length - maxItems}`;
}

function formatSegmentsInline(val: unknown): string | null {
  if (typeof val === "string" && val.trim()) return val.trim();
  const arr = asArr(val);
  if (!arr || arr.length === 0) return null;
  return arr.map((x) => String(x)).join(" ");
}

function branchLink(
  args: Record<string, unknown> | null | undefined,
  res: Record<string, unknown> | null,
  rev: number,
  includeRev: boolean,
): DeepLinkTarget {
  let parentId = pickStr(args, res, "parent_id", "parent");
  let childId = pickStr(args, res, "child_id", "child");
  const rawEdge = pickStr(args, res, "edge_key", "edge");
  if ((!parentId || !childId) && rawEdge) {
    const parsed = parseEdgeKey(rawEdge);
    if (parsed) {
      parentId = parentId ?? parsed.parentId;
      childId = childId ?? parsed.childId;
    }
  }
  if (parentId && childId) {
    const edgeKey = `${parentId}->${childId}`;
    const ruleId = pickStr(args, res, "rule_id") ?? undefined;
    return {
      entity: { kind: "branch", parentId, childId, edgeKey, ruleId },
      ...(includeRev ? { rev } : {}),
      tab: "tree",
    };
  }
  const nodeId = pickStr(args, res, "node_id", "target_node_id");
  if (nodeId) {
    return {
      entity: { kind: "node", nodeId },
      ...(includeRev ? { rev } : {}),
      tab: "tree",
    };
  }
  return null;
}

function nodeLink(
  args: Record<string, unknown> | null | undefined,
  res: Record<string, unknown> | null,
  rev: number,
  includeRev: boolean,
  ...keys: string[]
): DeepLinkTarget {
  const nodeId = pickStr(args, res, ...keys);
  if (!nodeId) return null;
  return {
    entity: { kind: "node", nodeId },
    ...(includeRev ? { rev } : {}),
    tab: "tree",
  };
}

function leafLink(
  args: Record<string, unknown> | null | undefined,
  res: Record<string, unknown> | null,
  rev: number,
  includeRev: boolean,
  ...keys: string[]
): DeepLinkTarget {
  const taxonId = pickStr(args, res, ...keys);
  if (!taxonId) return null;
  return {
    entity: { kind: "leaf", taxonId },
    ...(includeRev ? { rev } : {}),
    tab: "tree",
  };
}

function actionVerb(action: string | null, defaultVerb = "Updated"): string {
  if (!action) return defaultVerb;
  const a = action.toLowerCase();
  if (a.includes("add") || a.includes("insert") || a.includes("append")) return "Added";
  if (a.includes("remove") || a.includes("delete") || a.includes("drop")) return "Removed";
  if (a.includes("reorder") || a.includes("move") || a.includes("swap")) return "Reordered";
  if (a.includes("replace") || a.includes("edit") || a.includes("modify") || a.includes("update")) {
    return "Edited";
  }
  if (a.includes("merge")) return "Merged";
  if (a.includes("split")) return "Split";
  if (a.includes("create")) return "Created";
  return action.charAt(0).toUpperCase() + action.slice(1);
}

/* -------------------------------------------------------------------------- */
/* Complete 40-Tool Declarative Registry (§4.3)                               */
/* -------------------------------------------------------------------------- */

const SPECS: ToolTemplateSpec[] = [
  /* 1. read_working_board */
  {
    name: "read_working_board",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "KV",
    shortLabel: "board read",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const rev = pickNum(res, args, "rev");
      if (rev !== null) return `Read working board (rev ${rev})`;
      return fallback || "Read working board";
    },
    extractDeepLink: () => null,
  },

  /* 2. read_lexicon_slice */
  {
    name: "read_lexicon_slice",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "KV",
    shortLabel: "lexicon scan",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const count =
        pickCount(res, "total_matching", "count", "forms", "rows", "entries") ??
        (Array.isArray(result) ? result.length : null);
      const filterParts: string[] = [];
      const taxon = pickStr(args, res, "taxon_id", "language_id");
      const concept = pickStr(args, res, "concept_id");
      const node = pickStr(args, res, "node_id");
      if (taxon) filterParts.push(taxon);
      if (concept) filterParts.push(concept);
      if (node) filterParts.push(node);
      const filter = filterParts.length > 0 ? ` · ${filterParts.join(", ")}` : "";
      if (count !== null) return `Scanned lexicon (${count} forms${filter})`;
      return fallback || `Scanned lexicon${filter}`;
    },
    extractDeepLink: () => ({ tab: "lexicon" }),
  },

  /* 3. set_board_focus */
  {
    name: "set_board_focus",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "KV",
    shortLabel: "focus shift",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const ids =
        formatStringList(args?.node_ids ?? res?.active_focus_node_ids ?? res?.node_ids) ??
        pickStr(args, res, "node_id");
      if (ids) return `Shifted focus to ${ids}`;
      return fallback || "Shifted board focus";
    },
    extractDeepLink: (args, result) => {
      const res = asObj(result);
      const arr = asArr(args?.node_ids ?? res?.active_focus_node_ids ?? res?.node_ids);
      const first = arr && arr.length > 0 ? asStr(arr[0]) : pickStr(args, res, "node_id");
      return first ? { entity: { kind: "node", nodeId: first }, tab: "tree" } : null;
    },
  },

  /* 4. query_workspace_ledger */
  {
    name: "query_workspace_ledger",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "KV",
    shortLabel: "ledger query",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const kind = pickStr(args, res, "kind", "ledger_kind", "section", "table") ?? "workspace";
      const count =
        pickCount(res, "count", "total", "entries", "items", "rows", "records") ??
        (Array.isArray(result) ? result.length : null);
      if (count !== null) return `Queried ${kind} ledger (${count} entries)`;
      return fallback || `Queried ${kind} ledger`;
    },
    extractDeepLink: (args, result) => {
      const res = asObj(result);
      const kind = (pickStr(args, res, "kind", "ledger_kind", "section") ?? "").toLowerCase();
      if (
        kind.includes("cognate") ||
        kind.includes("cluster") ||
        kind.includes("morpheme") ||
        kind.includes("semantic") ||
        kind.includes("shift") ||
        kind.includes("emend") ||
        kind.includes("orthograph") ||
        kind.includes("paradigm") ||
        kind.includes("borrow") ||
        kind.includes("lexicon")
      ) {
        return { tab: "lexicon" };
      }
      return { tab: "diagnostics" };
    },
  },

  /* 5. compact_context */
  {
    name: "compact_context",
    gate: "always",
    foldable: false,
    isMilestone: false,
    primitive: "DIVIDER",
    shortLabel: "compaction",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const phase = pickStr(args, res, "phase_completed", "phase", "reason");
      if (phase) return `Compacted context after ${phase}`;
      return fallback || "Compacted context";
    },
    extractDeepLink: () => null,
  },

  /* 6. propose_clade */
  {
    name: "propose_clade",
    gate: "always",
    foldable: false,
    isMilestone: true,
    primitive: "TPL",
    shortLabel: "propose clade",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const nodeId =
        pickStr(res, args, "proposed_node_id", "node_id", "new_node_id") ?? "clade";
      const children =
        formatStringList(args?.children ?? args?.member_ids ?? res?.children) ?? "";
      if (children) return `Proposed clade ${nodeId} {${children}}`;
      return fallback || `Proposed clade ${nodeId}`;
    },
    extractDeepLink: (args, result, rev) =>
      nodeLink(asObj(result), args ?? null, rev, true, "proposed_node_id", "node_id", "new_node_id"),
  },

  /* 7. dissolve_clade */
  {
    name: "dissolve_clade",
    gate: "always",
    foldable: false,
    isMilestone: true,
    primitive: "TPL",
    shortLabel: "dissolve clade",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const nodeId = pickStr(args, res, "node_id", "dissolved_node_id") ?? "clade";
      const arch = pickStr(res, args, "archive_id");
      if (arch) return `Dissolved clade ${nodeId} → ${arch}`;
      return fallback || `Dissolved clade ${nodeId}`;
    },
    extractDeepLink: (_args, _result, rev) => ({ tab: "diagnostics", rev }),
  },

  /* 8. move_subclade */
  {
    name: "move_subclade",
    gate: "always",
    foldable: false,
    isMilestone: true,
    primitive: "TPL",
    shortLabel: "move subclade",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const nodeId = pickStr(args, res, "node_id", "subclade_id") ?? "node";
      const newParent = pickStr(args, res, "new_parent_id", "target_parent_id", "parent_id");
      if (newParent) return `Moved ${nodeId} under ${newParent}`;
      return fallback || `Moved ${nodeId}`;
    },
    extractDeepLink: (args, result, rev) =>
      nodeLink(args, asObj(result), rev, true, "node_id", "subclade_id", "new_parent_id"),
  },

  /* 9. test_clade_consistency */
  {
    name: "test_clade_consistency",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "KV",
    shortLabel: "consistency check",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const nodeId = pickStr(args, res, "node_id") ?? "clade";
      const conflicts = pickCount(res, "conflict_count", "conflicts", "violations", "issues");
      if (conflicts !== null) return `Tested consistency of ${nodeId} (${conflicts} conflicts)`;
      return fallback || `Tested consistency of ${nodeId}`;
    },
    extractDeepLink: (args, result, rev) =>
      nodeLink(args, asObj(result), rev, false, "node_id"),
  },

  /* 10. diagnose_root_asymmetries */
  {
    name: "diagnose_root_asymmetries",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "KV",
    shortLabel: "root diagnostics",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const candidates = pickCount(
        res,
        "candidate_count",
        "candidates",
        "reroot_candidates",
        "asymmetries",
      );
      if (candidates !== null) return `Diagnosed root asymmetries (${candidates} candidates)`;
      return fallback || "Diagnosed root asymmetries";
    },
    extractDeepLink: () => ({ entity: { kind: "node", nodeId: "Root" }, tab: "tree" }),
  },

  /* 11. reroot_tree */
  {
    name: "reroot_tree",
    gate: "always",
    foldable: false,
    isMilestone: true,
    primitive: "TPL",
    shortLabel: "reroot tree",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const outgroup =
        formatStringList(args?.outgroup_ids ?? args?.new_outgroup ?? args?.outgroup) ??
        pickStr(args, res, "target_node_id", "outgroup_id", "target_summary", "new_root_summary");
      if (outgroup) return `Rerooted tree (${outgroup})`;
      return fallback || "Rerooted tree";
    },
    extractDeepLink: (_args, _result, rev) => ({
      entity: { kind: "node", nodeId: "Root" },
      rev,
      tab: "tree",
    }),
  },

  /* 12. revert_workspace */
  {
    name: "revert_workspace",
    gate: "always",
    foldable: false,
    isMilestone: true,
    primitive: "MARKER",
    shortLabel: "revert",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const toRev = pickNum(args, res, "target_rev", "to_rev", "reverted_to_rev", "rev");
      const newRev = pickNum(res, null, "new_rev", "committed_rev", "rev");
      if (toRev !== null && newRev !== null) {
        return `Reverted to rev ${toRev} (committed as rev ${newRev})`;
      }
      if (toRev !== null) return `Reverted to rev ${toRev}`;
      return fallback || "Reverted workspace";
    },
    extractDeepLink: (_args, _result, rev) => ({ tab: "tree", rev }),
  },

  /* 13. edit_branch_rules */
  {
    name: "edit_branch_rules",
    gate: "always",
    foldable: false,
    isMilestone: true,
    primitive: "RUL",
    shortLabel: "edit rules",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const verb = actionVerb(pickStr(args, res, "action", "operation", "mode"), "Updated");
      let parentId = pickStr(args, res, "parent_id");
      let childId = pickStr(args, res, "child_id");
      const edge = parseEdgeKey(pickStr(args, res, "edge_key", "branch"));
      if (edge) {
        parentId = parentId ?? edge.parentId;
        childId = childId ?? edge.childId;
      }
      const edgeLabel = parentId && childId ? `${parentId}→${childId}` : "branch";
      const rulesArr = asArr(args?.rules ?? args?.add_rules ?? res?.added_rules);
      const firstRule = rulesArr && rulesArr.length > 0 ? asObj(rulesArr[0]) : null;
      const previewDsl =
        pickStr(args, res, "dsl", "rule_dsl") ??
        pickStr(firstRule, null, "dsl") ??
        (rulesArr ? `${rulesArr.length} rule(s)` : null);
      const preview = previewDsl ? ` (${truncateText(previewDsl, 36)})` : "";
      return `${verb} rule(s) on ${edgeLabel}${preview}`;
    },
    extractDeepLink: (args, result, rev) => branchLink(args, asObj(result), rev, true),
  },

  /* 14. test_sound_law */
  {
    name: "test_sound_law",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "DRV",
    shortLabel: "sound-law test",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const dsl =
        pickStr(args, res, "dsl", "rule_dsl", "sound_law") ??
        pickStr(asObj(args?.rule), null, "dsl") ??
        "rule";
      const nodeId = pickStr(args, res, "parent_id", "node_id") ?? "node";
      const childId = pickStr(args, res, "child_id");
      const childPart = childId ? `→${childId}` : "";
      const pct = formatPct(
        pickNum(res, null, "exact_match_rate", "match_rate", "accuracy", "exact_match_pct"),
      );
      return `Tested sound law ${truncateText(dsl, 28)} on ${nodeId}${childPart}${pct ? ` (${pct})` : ""}`;
    },
    extractDeepLink: (args, result, rev) => branchLink(args, asObj(result), rev, false),
  },

  /* 15. test_rule_cascade */
  {
    name: "test_rule_cascade",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "DRV",
    shortLabel: "cascade test",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const n =
        pickCount(args, "rules", "rule_cascade", "cascade") ??
        pickCount(res, "rule_count", "rules") ??
        null;
      const nodeId = pickStr(args, res, "parent_id", "node_id") ?? "node";
      const childId = pickStr(args, res, "child_id");
      const childPart = childId ? `→${childId}` : "";
      const pct = formatPct(
        pickNum(res, null, "exact_match_rate", "match_rate", "accuracy", "exact_match_pct"),
      );
      return `Tested ${n !== null ? `${n}-rule ` : ""}cascade on ${nodeId}${childPart}${pct ? ` (${pct})` : ""}`;
    },
    extractDeepLink: (args, result, rev) => branchLink(args, asObj(result), rev, false),
  },

  /* 16. verify_branch_derivation */
  {
    name: "verify_branch_derivation",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "DRV",
    shortLabel: "branch verify",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      let parentId = pickStr(args, res, "parent_id");
      let childId = pickStr(args, res, "child_id");
      const edge = parseEdgeKey(pickStr(args, res, "edge_key"));
      if (edge) {
        parentId = parentId ?? edge.parentId;
        childId = childId ?? edge.childId;
      }
      const edgeLabel = parentId && childId ? `${parentId}→${childId}` : "branch";
      const exact = pickNum(res, null, "exact_match_count", "exact_matches", "matched");
      const total = pickNum(res, null, "total_checked", "total_forms", "total");
      const pct = formatPct(
        pickNum(res, null, "exact_match_rate", "match_rate", "exact_match_pct") ??
          (exact !== null && total !== null && total > 0 ? exact / total : null),
      );
      if (exact !== null && total !== null) {
        return `Verified ${edgeLabel} (${exact}/${total}${pct ? `, ${pct}` : ""})`;
      }
      if (pct) return `Verified ${edgeLabel} (${pct})`;
      return fallback || `Verified ${edgeLabel}`;
    },
    extractDeepLink: (args, result, rev) => branchLink(args, asObj(result), rev, false),
  },

  /* 17. verify_family_derivation */
  {
    name: "verify_family_derivation",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "DRV",
    shortLabel: "family verify",
    formatSummary: (_args, result, fallback) => {
      const res = asObj(result);
      const exact = pickNum(res, null, "exact_match_count", "exact_matches", "matched");
      const total = pickNum(res, null, "total_checked", "total_forms", "total");
      const pct = formatPct(
        pickNum(res, null, "exact_match_rate", "family_exact_match_rate", "overall_rate") ??
          (exact !== null && total !== null && total > 0 ? exact / total : null),
      );
      if (exact !== null && total !== null) {
        return `Verified family derivation (${exact}/${total}${pct ? `, ${pct}` : ""})`;
      }
      if (pct) return `Verified family derivation (${pct})`;
      return fallback || "Verified family derivation";
    },
    extractDeepLink: () => ({ tab: "tree" }),
  },

  /* 18. survey_node_dossier */
  {
    name: "survey_node_dossier",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "MSA",
    shortLabel: "node dossier",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const nodeId = pickStr(args, res, "node_id") ?? "node";
      const patterns = pickCount(
        res,
        "pattern_count",
        "patterns",
        "correspondence_sets",
        "concepts",
      );
      if (patterns !== null) return `Surveyed dossier for ${nodeId} (${patterns} patterns)`;
      return fallback || `Surveyed dossier for ${nodeId}`;
    },
    extractDeepLink: (args, result, rev) =>
      nodeLink(args, asObj(result), rev, false, "node_id"),
  },

  /* 19. summarize_correspondences */
  {
    name: "summarize_correspondences",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "MSA",
    shortLabel: "correspondences",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const nodeId = pickStr(args, res, "node_id") ?? "node";
      const count = pickCount(res, "set_count", "correspondence_sets", "correspondences", "count");
      if (count !== null) return `Summarized correspondences at ${nodeId} (${count} sets)`;
      return fallback || `Summarized correspondences at ${nodeId}`;
    },
    extractDeepLink: (args, result, rev) =>
      nodeLink(args, asObj(result), rev, false, "node_id"),
  },

  /* 20. get_alignments */
  {
    name: "get_alignments",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "MSA",
    shortLabel: "alignments",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const nodeId = pickStr(args, res, "node_id") ?? "node";
      const concepts = pickCount(
        res,
        "concept_count",
        "alignments",
        "concepts",
        "concept_ids",
      );
      if (concepts !== null) return `Inspected alignments at ${nodeId} (${concepts} concepts)`;
      return fallback || `Inspected alignments at ${nodeId}`;
    },
    extractDeepLink: (args, result, rev) =>
      nodeLink(args, asObj(result), rev, false, "node_id"),
  },

  /* 21. polarize */
  {
    name: "polarize",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "MSA",
    shortLabel: "polarization",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const nodeId = pickStr(args, res, "node_id") ?? "node";
      const target =
        pickStr(args, res, "pattern", "correspondence", "correspondence_id", "target") ??
        "correspondence";
      return `Polarized ${truncateText(target, 28)} at ${nodeId}`;
    },
    extractDeepLink: (args, result, rev) =>
      nodeLink(args, asObj(result), rev, false, "node_id"),
  },

  /* 22. realign */
  {
    name: "realign",
    gate: "always",
    foldable: false,
    isMilestone: false,
    primitive: "MSA",
    shortLabel: "realign overlay",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const nodeId = pickStr(args, res, "node_id") ?? "node";
      const n =
        pickCount(args, "concepts", "edits", "updates", "alignments") ??
        pickCount(res, "updated_count", "concepts", "count");
      if (n !== null) return `Updated alignment overlay at ${nodeId} (${n} concepts)`;
      return fallback || `Updated alignment overlay at ${nodeId}`;
    },
    extractDeepLink: (args, result, rev) =>
      nodeLink(args, asObj(result), rev, false, "node_id"),
  },

  /* 23. segment_morphemes */
  {
    name: "segment_morphemes",
    gate: "always",
    foldable: false,
    isMilestone: false,
    primitive: "MSA",
    shortLabel: "segmentation",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const nodeId = pickStr(args, res, "node_id") ?? "node";
      const n =
        pickCount(args, "forms", "segmentations", "updates") ??
        pickCount(res, "updated_count", "form_count", "count");
      if (n !== null) return `Segmented morphemes at ${nodeId} (${n} forms)`;
      return fallback || `Segmented morphemes at ${nodeId}`;
    },
    extractDeepLink: (args, result, rev) =>
      nodeLink(args, asObj(result), rev, false, "node_id"),
  },

  /* 24. test_proto_assembly */
  {
    name: "test_proto_assembly",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "MSA",
    shortLabel: "proto-assembly test",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const nodeId = pickStr(args, res, "node_id") ?? "node";
      const hyp = pickStr(res, args, "hypothesis_id", "id") ?? "hypothesis";
      const n = pickCount(res, "reconstructed_count", "concepts", "forms", "proto_forms");
      return `Tested proto-assembly ${hyp} for ${nodeId}${n !== null ? ` (${n})` : ""}`;
    },
    extractDeepLink: (args, result, rev) =>
      nodeLink(args, asObj(result), rev, false, "node_id"),
  },

  /* 25. commit_node_proto_lexicon */
  {
    name: "commit_node_proto_lexicon",
    gate: "always",
    foldable: false,
    isMilestone: true,
    primitive: "MSA",
    shortLabel: "commit proto-lexicon",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const nodeId = pickStr(args, res, "node_id") ?? "node";
      const n = pickNum(
        res,
        null,
        "reconstructed_concept_count",
        "committed_count",
        "concept_count",
      );
      const total = pickNum(res, null, "total_target_concepts", "total_concepts", "total");
      if (n !== null && total !== null) {
        return `Committed proto-lexicon for ${nodeId} (${n}/${total})`;
      }
      if (n !== null) return `Committed proto-lexicon for ${nodeId} (${n})`;
      return fallback || `Committed proto-lexicon for ${nodeId}`;
    },
    extractDeepLink: (args, result, rev) =>
      nodeLink(args, asObj(result), rev, true, "node_id"),
  },

  /* 26. mark_borrowing */
  {
    name: "mark_borrowing",
    gate: "always",
    foldable: false,
    isMilestone: true,
    primitive: "LEX",
    shortLabel: "mark borrowing",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const formId = pickStr(args, res, "form_id") ?? "form";
      const status = pickStr(args, res, "status") ?? "borrowed";
      const donor = pickStr(args, res, "donor") ?? "?";
      const recipient = pickStr(args, res, "recipient_node_id", "taxon_id", "recipient") ?? "?";
      return `Marked ${formId} as ${status} (${donor}→${recipient})`;
    },
    extractDeepLink: (args, result, rev) => {
      const res = asObj(result);
      const borrowingId = pickStr(res, args, "borrowing_id");
      const donor = pickStr(args, res, "donor") ?? "?";
      const recipient = pickStr(args, res, "recipient_node_id", "taxon_id") ?? "";
      if (borrowingId) {
        return {
          entity: {
            kind: "borrowing",
            bundleKey: `${donor}->${recipient}`,
            borrowingIds: [borrowingId],
          },
          rev,
          tab: "tree",
        };
      }
      if (recipient) {
        return { entity: { kind: "node", nodeId: recipient }, rev, tab: "tree" };
      }
      return { tab: "lexicon", rev };
    },
  },

  /* 27. check_loan_stratum */
  {
    name: "check_loan_stratum",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "LEX",
    shortLabel: "loan stratum check",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const formId = pickStr(args, res, "form_id") ?? "form";
      const donors = pickCount(res, "donor_count", "donors", "candidate_donors", "matches");
      if (donors !== null) return `Checked loan stratum for ${formId} (${donors} donors)`;
      return fallback || `Checked loan stratum for ${formId}`;
    },
    extractDeepLink: (args, result, rev) =>
      leafLink(args, asObj(result), rev, false, "taxon_id", "language_id"),
  },

  /* 28. link_semantic_shift */
  {
    name: "link_semantic_shift",
    gate: "always",
    foldable: false,
    isMilestone: false,
    primitive: "LEX",
    shortLabel: "semantic shift",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const src = pickStr(args, res, "source_concept_id", "source_concept") ?? "?";
      const tgt = pickStr(args, res, "target_concept_id", "target_concept") ?? "?";
      const shiftId = pickStr(res, args, "shift_id");
      return `Linked semantic shift ${src} ↔ ${tgt}${shiftId ? ` (${shiftId})` : ""}`;
    },
    extractDeepLink: () => ({ tab: "lexicon" }),
  },

  /* 29. inspect_cognate_candidates */
  {
    name: "inspect_cognate_candidates",
    gate: "always",
    foldable: true,
    isMilestone: false,
    primitive: "LEX",
    shortLabel: "cognate candidates",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const concepts = pickCount(res, "concept_count", "concepts", "candidates", "clusters");
      if (concepts !== null) return `Inspected cognate candidates (${concepts} concepts)`;
      return fallback || "Inspected cognate candidates";
    },
    extractDeepLink: () => ({ tab: "lexicon" }),
  },

  /* 30. edit_cognate_clusters */
  {
    name: "edit_cognate_clusters",
    gate: "always",
    foldable: false,
    isMilestone: false,
    primitive: "LEX",
    shortLabel: "edit cognate cluster",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const verb = actionVerb(pickStr(args, res, "action", "operation"), "Updated");
      const clusterId = pickStr(args, res, "cluster_id") ?? "cluster";
      const concept = pickStr(args, res, "concept_id");
      return `${verb} cognate cluster ${clusterId}${concept ? ` (${concept})` : ""}`;
    },
    extractDeepLink: () => ({ tab: "lexicon" }),
  },

  /* 31. apply_morpheme_pattern */
  {
    name: "apply_morpheme_pattern",
    gate: "always",
    foldable: "dry_run",
    isMilestone: false,
    primitive: "LEX",
    shortLabel: "morpheme pattern",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const isDry = args?.dry_run === true || res?.dry_run === true;
      const kind = pickStr(args, res, "pattern_kind", "kind") ?? "affix";
      const affix =
        formatSegmentsInline(args?.affix_segments ?? args?.affix ?? res?.affix_segments) ?? "";
      const lang = pickStr(args, res, "language_id", "taxon_id") ?? "taxon";
      const n = pickCount(res, "affected_form_ids", "affected_count", "matched_count", "forms");
      return `${isDry ? "Dry-ran" : "Applied"} ${kind}${affix ? ` -${affix}` : ""} on ${lang}${n !== null ? ` (${n})` : ""}`;
    },
    extractDeepLink: (args, result, rev) =>
      leafLink(args, asObj(result), rev, false, "language_id", "taxon_id"),
  },

  /* 32. remove_morpheme_pattern */
  {
    name: "remove_morpheme_pattern",
    gate: "always",
    foldable: false,
    isMilestone: false,
    primitive: "LEX",
    shortLabel: "remove morpheme",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const pid = pickStr(args, res, "pattern_id") ?? "pattern";
      return `Removed morpheme pattern ${pid}`;
    },
    extractDeepLink: () => ({ tab: "lexicon" }),
  },

  /* 33. emend_form_orthography */
  {
    name: "emend_form_orthography",
    gate: "always",
    foldable: false,
    isMilestone: false,
    primitive: "LEX",
    shortLabel: "orthography emendation",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const formId = pickStr(args, res, "form_id") ?? "form";
      const orig = formatSegmentsInline(res?.original_segments ?? args?.original_segments);
      const emended = formatSegmentsInline(args?.emended_segments ?? res?.emended_segments);
      const errKind = pickStr(args, res, "error_kind");
      if (orig && emended) {
        return `Emended ${formId}: ${orig} → ${emended}${errKind ? ` (${errKind})` : ""}`;
      }
      if (emended) {
        return `Emended ${formId} → ${emended}${errKind ? ` (${errKind})` : ""}`;
      }
      return fallback || `Emended orthography for ${formId}`;
    },
    extractDeepLink: (args, result, rev) =>
      leafLink(args, asObj(result), rev, false, "taxon_id", "language_id") ?? { tab: "lexicon" },
  },

  /* 34. revert_orthography_emendation */
  {
    name: "revert_orthography_emendation",
    gate: "always",
    foldable: false,
    isMilestone: false,
    primitive: "LEX",
    shortLabel: "revert emendation",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const eid = pickStr(args, res, "emendation_id") ?? "emendation";
      return `Reverted emendation ${eid}`;
    },
    extractDeepLink: () => ({ tab: "lexicon" }),
  },

  /* 35. finalize_reconstruction */
  {
    name: "finalize_reconstruction",
    gate: "always",
    foldable: false,
    isMilestone: true,
    primitive: "AUDIT",
    shortLabel: "finalize",
    formatSummary: (_args, result, fallback) => {
      const res = asObj(result);
      const rev = pickNum(res, null, "rev", "final_rev");
      if (rev !== null) return `Finalized reconstruction (rev ${rev})`;
      return fallback || "Finalized reconstruction";
    },
    extractDeepLink: (_args, _result, rev) => ({ tab: "diagnostics", rev }),
  },

  /* 36. inspect_paradigms (gated: include_paradigms) */
  {
    name: "inspect_paradigms",
    gate: "include_paradigms",
    foldable: true,
    isMilestone: false,
    primitive: "LEX",
    shortLabel: "paradigm inspection",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const taxa = pickCount(args, "taxa", "taxon_ids", "variety_ids") ?? pickCount(res, "taxa");
      const n = pickCount(res, "table_count", "paradigms", "tables", "count");
      if (taxa !== null && n !== null) return `Inspected paradigms (${taxa} taxa, ${n} tables)`;
      if (n !== null) return `Inspected paradigms (${n} tables)`;
      return fallback || "Inspected paradigms";
    },
    extractDeepLink: (args, result, rev) =>
      leafLink(args, asObj(result), rev, false, "variety_id", "taxon_id") ?? { tab: "lexicon" },
  },

  /* 37. ask_linguist (gated: enable_ask_linguist) */
  {
    name: "ask_linguist",
    gate: "enable_ask_linguist",
    foldable: false,
    isMilestone: true,
    primitive: "QA",
    shortLabel: "ask linguist",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const cat = pickStr(args, res, "question_category", "category") ?? "clarification";
      return `Asked linguist (${cat})`;
    },
    extractDeepLink: () => null,
  },

  /* 38. inspect_clade_witnesses (gated: enable_promotion) */
  {
    name: "inspect_clade_witnesses",
    gate: "enable_promotion",
    foldable: true,
    isMilestone: false,
    primitive: "MSA",
    shortLabel: "clade witnesses",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const taxon = pickStr(args, res, "taxon_id", "clade_id") ?? "?";
      const concept = pickStr(args, res, "concept_id") ?? "?";
      return `Inspected Stage-2 witnesses for ${taxon}:${concept}`;
    },
    extractDeepLink: (args, result, rev) =>
      leafLink(args, asObj(result), rev, false, "taxon_id", "clade_id"),
  },

  /* 39. revise_promoted_proto_form (gated: enable_promotion) */
  {
    name: "revise_promoted_proto_form",
    gate: "enable_promotion",
    foldable: false,
    isMilestone: true,
    primitive: "LEX",
    shortLabel: "revise promoted form",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const taxon = pickStr(args, res, "taxon_id") ?? "?";
      const concept = pickStr(args, res, "concept_id") ?? "?";
      const pr = pickStr(res, args, "revision_id", "pr_id");
      return `Revised promoted proto-form ${taxon}:${concept}${pr ? ` (${pr})` : ""}`;
    },
    extractDeepLink: (args, result, rev) =>
      leafLink(args, asObj(result), rev, true, "taxon_id"),
  },

  /* 40. commit_macro_triage (gated: stage1_triage) */
  {
    name: "commit_macro_triage",
    gate: "stage1_triage",
    foldable: false,
    isMilestone: true,
    primitive: "TPL",
    shortLabel: "macro-triage",
    formatSummary: (args, result, fallback) => {
      const res = asObj(result);
      const clades = pickCount(args, "fat_clades", "clades") ?? pickCount(res, "clades", "clade_count");
      const isolates =
        pickCount(args, "isolates", "isolate_ids") ?? pickCount(res, "isolates", "isolate_count");
      if (clades !== null && isolates !== null) {
        return `Committed macro-triage (${clades} clades, ${isolates} isolates)`;
      }
      if (clades !== null) return `Committed macro-triage (${clades} clades)`;
      return fallback || "Committed macro-triage";
    },
    extractDeepLink: (_args, _result, rev) => ({ tab: "tree", rev }),
  },
];

export const TOOL_REGISTRY: Record<string, ToolTemplateSpec> = Object.fromEntries(
  SPECS.map((spec) => [spec.name, spec]),
);

export function getToolSpec(toolName: string): ToolTemplateSpec | undefined {
  return TOOL_REGISTRY[toolName];
}

export function isToolFoldable(
  toolName: string,
  args?: Record<string, unknown> | null,
): boolean {
  const spec = TOOL_REGISTRY[toolName];
  if (!spec) return false;
  if (spec.foldable === "dry_run") {
    return args?.dry_run === true;
  }
  return spec.foldable;
}

export function isMilestoneTool(toolName: string): boolean {
  return TOOL_REGISTRY[toolName]?.isMilestone === true;
}

export function formatToolOneLineSummary(
  toolName: string,
  args?: Record<string, unknown> | null,
  result?: unknown,
  fallback?: string,
): string {
  const spec = TOOL_REGISTRY[toolName];
  if (!spec) {
    return fallback?.trim() || toolName;
  }
  try {
    return spec.formatSummary(args, result, fallback);
  } catch {
    return fallback?.trim() || toolName;
  }
}

export function extractToolDeepLink(
  toolName: string,
  args?: Record<string, unknown> | null,
  result?: unknown,
  rev = 0,
): DeepLinkTarget {
  const spec = TOOL_REGISTRY[toolName];
  if (!spec) return null;
  try {
    return spec.extractDeepLink(args, result, rev);
  } catch {
    return null;
  }
}
