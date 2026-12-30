/**
 * Pure formatters translating Phylogeny Tree selections & actions into crisp
 * linguistic model-context pills for Antigravity's `app.updateModelContext(...)`.
 */

import type { SelectedEntity } from "@/types/workbench";
import type {
  BorrowingAnnotation,
  InputForm,
  NodeBoardRollup,
  TaxonSpec,
  WorkspaceSnapshot,
} from "@/types/workspace";

export interface FormattedModelContext {
  label: string;
  description: string;
  text: string;
}

function formatSegments(segments: string[]): string {
  return segments.join(" ");
}

function summarizeBorrowings(
  borrowings: BorrowingAnnotation[],
  formsById?: Record<string, InputForm>,
): string[] {
  return borrowings.slice(0, 8).map((b) => {
    const form = formsById?.[b.form_id];
    const formSegs = form ? ` [${formatSegments(form.segments)}]` : "";
    const bounds: string[] = [];
    if (b.after_rule) bounds.push(`after ${b.after_rule}`);
    if (b.before_rule) bounds.push(`before ${b.before_rule}`);
    const stratum = bounds.length > 0 ? ` (${bounds.join(", ")})` : "";
    return `- ${b.borrowing_id} form=${b.form_id}${formSegs} status=${b.status} donor=${b.donor}${stratum}: ${b.rationale}`;
  });
}

export function formatEntityModelContext(
  entity: SelectedEntity,
  snapshot: WorkspaceSnapshot,
  opts?: {
    datasetId?: string | null;
    nodeRollups?: Record<string, NodeBoardRollup>;
    formsById?: Record<string, InputForm>;
    taxaById?: Record<string, TaxonSpec>;
  },
): FormattedModelContext {
  const header = `Workspace ${opts?.datasetId ?? "(active)"} @ rev=${snapshot.rev}`;

  if (entity.kind === "node") {
    const node = snapshot.nodes[entity.nodeId];
    const lex = snapshot.node_proto_lexicons[entity.nodeId];
    const rollup = opts?.nodeRollups?.[entity.nodeId];
    const incomingEdge = node?.parent_id ? `${node.parent_id}->${node.node_id}` : null;
    const incomingRules = incomingEdge ? snapshot.branch_rules[incomingEdge] ?? [] : [];
    const lines: string[] = [
      `[${header}] Selected Proto-Node: ${entity.nodeId}`,
      node
        ? `Parent: ${node.parent_id ?? "(root)"} | Children: ${node.children.join(", ") || "(none)"} | Origin: ${node.origin} | Created rev=${node.created_at_rev}`
        : `Node ${entity.nodeId} (not present at rev=${snapshot.rev})`,
    ];
    if (lex) {
      const count = Object.keys(lex.proto_forms_by_concept).length;
      const fit =
        lex.forward_exact_match_rate != null
          ? ` | Forward fit: ${(lex.forward_exact_match_rate * 100).toFixed(1)}%`
          : "";
      lines.push(`Proto-lexicon: status=${lex.status}, ${count} concepts${fit}`);
      const sampleForms = Object.entries(lex.proto_forms_by_concept)
        .slice(0, 8)
        .map(([cid, segs]) => `${cid}=*${formatSegments(segs)}`);
      if (sampleForms.length > 0) {
        lines.push(`Sample proto-forms: ${sampleForms.join("; ")}`);
      }
    } else if (rollup) {
      lines.push(
        `Proto status: ${rollup.proto_status} (${rollup.proto_draft_count}/${rollup.proto_target_count})`,
      );
    }
    if (incomingRules.length > 0) {
      lines.push(
        `Incoming rules (${incomingEdge}): ${incomingRules
          .slice(0, 8)
          .map((r, idx) => `#${idx + 1} ${r.rule_id}: ${r.dsl}${r.status === "needs_reorientation" ? " [NR]" : ""}`)
          .join(" >> ")}`,
      );
    }
    if (node?.rationale) {
      lines.push(`Node rationale: ${node.rationale}`);
    }
    return {
      label: `Node ${entity.nodeId} (rev ${snapshot.rev})`,
      description: node
        ? `${node.origin} · ${node.children.length} children${lex ? ` · ${Object.keys(lex.proto_forms_by_concept).length} proto-forms` : ""}`
        : `Proto-node ${entity.nodeId}`,
      text: lines.join("\n"),
    };
  }

  if (entity.kind === "branch") {
    const rules = snapshot.branch_rules[entity.edgeKey] ?? [];
    const highlightedRule = entity.ruleId
      ? rules.find((r) => r.rule_id === entity.ruleId)
      : undefined;
    const branchBorrowings = Object.values(snapshot.borrowings).filter(
      (b) => b.recipient_node_id === entity.childId,
    );
    const lines: string[] = [
      `[${header}] Selected Branch: ${entity.parentId} -> ${entity.childId} (${rules.length} ordered rules)`,
    ];
    if (highlightedRule) {
      lines.push(
        `Focused Rule: ${highlightedRule.rule_id} (${highlightedRule.dsl}) | op=${highlightedRule.operation} | tier=${highlightedRule.tier} | status=${highlightedRule.status}`,
      );
      if (highlightedRule.rationale) {
        lines.push(`Rule rationale: ${highlightedRule.rationale}`);
      }
    }
    if (rules.length > 0) {
      lines.push("Ordered rule cascade:");
      rules.forEach((r, idx) => {
        const marker = r.rule_id === entity.ruleId ? " <-- selected" : "";
        const nr = r.status === "needs_reorientation" ? " [needs_reorientation]" : "";
        lines.push(`  #${idx + 1} ${r.rule_id}: ${r.dsl} (${r.tier}/${r.operation})${nr}${marker}`);
      });
    } else {
      lines.push("Ordered rule cascade: (no rules installed on this branch yet)");
    }
    if (branchBorrowings.length > 0) {
      lines.push(`Borrowings on ${entity.childId} (${branchBorrowings.length}):`);
      lines.push(...summarizeBorrowings(branchBorrowings, opts?.formsById));
    }
    const label = highlightedRule
      ? `${highlightedRule.rule_id}: ${highlightedRule.dsl} (${entity.parentId}→${entity.childId})`
      : `Branch ${entity.parentId}→${entity.childId} (${rules.length}R)`;
    return {
      label,
      description: highlightedRule
        ? `Sound-change rule on ${entity.edgeKey}`
        : `${rules.length} ordered sound-change rules on ${entity.edgeKey}`,
      text: lines.join("\n"),
    };
  }

  if (entity.kind === "leaf") {
    const node = snapshot.nodes[entity.taxonId];
    const taxon = opts?.taxaById?.[entity.taxonId];
    const incomingEdge = node?.parent_id ? `${node.parent_id}->${entity.taxonId}` : null;
    const incomingRules = incomingEdge ? snapshot.branch_rules[incomingEdge] ?? [] : [];
    const leafBorrowings = Object.values(snapshot.borrowings).filter(
      (b) => b.recipient_node_id === entity.taxonId,
    );
    const leafMorphs = snapshot.morpheme_patterns.filter(
      (m) => m.language_id === entity.taxonId,
    );
    const lines: string[] = [
      `[${header}] Selected Leaf Taxon: ${entity.taxonId}`,
      `Parent: ${node?.parent_id ?? "(unknown)"} | Origin: ${taxon?.origin ?? node?.origin ?? "attested"} | Incoming rules: ${incomingRules.length} | Borrowings: ${leafBorrowings.length} | Morpheme patterns: ${leafMorphs.length}`,
    ];
    if (incomingRules.length > 0) {
      lines.push(
        `Incoming cascade (${incomingEdge}): ${incomingRules
          .slice(0, 8)
          .map((r, idx) => `#${idx + 1} ${r.rule_id}: ${r.dsl}`)
          .join(" >> ")}`,
      );
    }
    if (leafBorrowings.length > 0) {
      lines.push("Borrowings:");
      lines.push(...summarizeBorrowings(leafBorrowings, opts?.formsById));
    }
    return {
      label: `Taxon ${entity.taxonId}`,
      description: `${taxon?.origin ?? "attested"} · ${incomingRules.length} rules · ${leafBorrowings.length} loans`,
      text: lines.join("\n"),
    };
  }

  // Bundled borrowing selection
  const idSet = new Set(entity.borrowingIds);
  const items = Object.values(snapshot.borrowings).filter((b) => idSet.has(b.borrowing_id));
  const donor = items[0]?.donor ?? "?";
  const recipient = items[0]?.recipient_node_id ?? "(unknown)";
  const status = items[0]?.status ?? "borrowed";
  const lines: string[] = [
    `[${header}] Selected Borrowing Bundle: donor=${donor} -> recipient=${recipient} (${items.length} form(s), status=${status})`,
    ...summarizeBorrowings(items, opts?.formsById),
  ];
  return {
    label: `Loan ←${donor}→${recipient} (×${items.length || entity.borrowingIds.length})`,
    description: `${status} borrowing bundle (${entity.borrowingIds.join(", ")})`,
    text: lines.join("\n"),
  };
}

export function formatFocusModelContext(
  nodeIds: string[],
  rev: number,
  datasetId?: string | null,
): FormattedModelContext {
  const unique = Array.from(new Set(nodeIds)).slice(0, 4);
  return {
    label: `Focus: ${unique.join(", ")}`,
    description: `Request agent WorkingBoard focus on ${unique.join(", ")}`,
    text: [
      `[Workspace ${datasetId ?? "(active)"} @ rev=${rev}] User requested focusing the WorkingBoard Active Focus Lens on: ${unique.join(", ")}.`,
      `Call set_board_focus(rationale=..., node_ids=${JSON.stringify(unique)}) and inspect those node(s) next.`,
    ].join("\n"),
  };
}

export function formatSteerModelContext(
  steerText: string,
  rev: number,
  datasetId?: string | null,
): FormattedModelContext {
  const trimmed = steerText.trim();
  return {
    label: trimmed.length > 42 ? `${trimmed.slice(0, 39)}…` : trimmed,
    description: `Phylogeny Tree steering note @ rev=${rev}`,
    text: `[Workspace ${datasetId ?? "(active)"} @ rev=${rev}] ${trimmed}`,
  };
}
