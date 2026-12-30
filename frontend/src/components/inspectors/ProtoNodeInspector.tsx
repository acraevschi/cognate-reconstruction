import React, { useMemo, useState } from "react";
import * as Tabs from "@radix-ui/react-tabs";
import {
  AlertTriangle,
  ArrowUpRight,
  ChevronDown,
  ChevronRight,
  Crosshair,
  FolderMinus,
  FolderPlus,
  GitCommitHorizontal,
  MessageSquarePlus,
  Search,
  Sparkles,
} from "lucide-react";
import { IpaText } from "@/components/common/IpaText";
import { ruleOperationGlyph, ruleTierGlyph } from "@/lib/ipa";
import { getBranchRulesForEdge, makeEdgeKey } from "@/lib/treeLayout";
import type { SelectedEntity } from "@/types/workbench";
import type {
  NodeBoardRollup,
  OrderedSoundRule,
  PromotedProtoRevision,
  WorkspaceAlignmentOverlayRecord,
  WorkspaceSnapshot,
} from "@/types/workspace";

export interface ProtoNodeInspectorProps {
  nodeId: string;
  snapshot: WorkspaceSnapshot;
  nodeRollup?: NodeBoardRollup;
  canControlAgent?: boolean;
  isCollapsed?: boolean;
  onToggleNodeCollapse?: (nodeId: string) => void;
  onSelect?: (entity: SelectedEntity | null) => void;
  onFocusAgent?: (nodeIds: string[]) => void;
  onInsertSteer?: (text: string) => void;
  onJumpToStreamEvent?: (query: {
    tool?: string;
    rev?: number;
    entityId?: string;
    eventId?: number;
  }) => void;
}

function formatPct(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const pct = value <= 1 ? value * 100 : value;
  return `${pct.toFixed(1)}%`;
}

function statusBadgeStyle(status: string): React.CSSProperties {
  if (status === "verified" || status === "finalized") {
    return {
      color: "var(--accent-focus)",
      backgroundColor: "var(--accent-focus-soft)",
      borderColor: "color-mix(in srgb, var(--accent-focus) 30%, transparent)",
    };
  }
  if (status === "needs_revision") {
    return {
      color: "var(--accent-attention)",
      backgroundColor: "var(--accent-attention-soft)",
      borderColor: "color-mix(in srgb, var(--accent-attention) 30%, transparent)",
    };
  }
  return {
    color: "var(--fg-muted)",
    backgroundColor: "var(--surface-subtle)",
    borderColor: "var(--border)",
  };
}

function findMatchingOverlays(
  snapshot: WorkspaceSnapshot,
  nodeId: string,
): WorkspaceAlignmentOverlayRecord[] {
  const seen = new Set<string>();
  const out: WorkspaceAlignmentOverlayRecord[] = [];
  for (const [key, list] of Object.entries(snapshot.alignment_overlays ?? {})) {
    for (const rec of list) {
      if (rec.node_id === nodeId || key === nodeId) {
        const sig = `${rec.node_id}|${rec.concept_id}|${rec.unit_id ?? ""}|${rec.rationale}`;
        if (!seen.has(sig)) {
          seen.add(sig);
          out.push(rec);
        }
      }
    }
  }
  return out;
}

function findRuleAcrossBranches(
  snapshot: WorkspaceSnapshot,
  ruleId: string,
): { edgeKey: string; parentId: string; childId: string; index: number; rule: OrderedSoundRule } | null {
  for (const [edgeKey, rules] of Object.entries(snapshot.branch_rules ?? {})) {
    const sep = edgeKey.includes("->") ? "->" : edgeKey.includes("→") ? "→" : ":";
    const [parentId, childId] = edgeKey.split(sep);
    const idx = rules.findIndex((r) => r.rule_id === ruleId);
    if (idx !== -1 && parentId && childId) {
      return {
        edgeKey: makeEdgeKey(parentId, childId),
        parentId,
        childId,
        index: idx,
        rule: rules[idx],
      };
    }
  }
  return null;
}

export function ProtoNodeInspector({
  nodeId,
  snapshot,
  nodeRollup,
  canControlAgent = false,
  isCollapsed = false,
  onToggleNodeCollapse,
  onSelect,
  onFocusAgent,
  onInsertSteer,
  onJumpToStreamEvent,
}: ProtoNodeInspectorProps) {
  const [conceptQuery, setConceptQuery] = useState("");
  const [expandedBeams, setExpandedBeams] = useState<Set<string>>(() => new Set());
  const [activeTab, setActiveTab] = useState("proto-forms");

  const node = snapshot.nodes[nodeId];
  const lexicon = snapshot.node_proto_lexicons[nodeId];
  const isFocused = snapshot.active_focus_node_ids.includes(nodeId);

  const promotedRevsByConcept = useMemo(() => {
    const map = new Map<string, PromotedProtoRevision[]>();
    for (const rev of Object.values(snapshot.promoted_proto_revisions ?? {})) {
      if (rev.taxon_id === nodeId) {
        const list = map.get(rev.concept_id) ?? [];
        list.push(rev);
        map.set(rev.concept_id, list);
      }
    }
    return map;
  }, [snapshot.promoted_proto_revisions, nodeId]);

  const backfilledSet = useMemo(
    () => new Set(lexicon?.backfilled_concepts ?? []),
    [lexicon?.backfilled_concepts],
  );

  const concepts = useMemo(() => {
    if (!lexicon) return [];
    const all = Object.keys(lexicon.proto_forms_by_concept).sort((a, b) => a.localeCompare(b));
    const q = conceptQuery.trim().toLowerCase();
    if (!q) return all;
    return all.filter((cid) => {
      if (cid.toLowerCase().includes(q)) return true;
      const form = (lexicon.proto_forms_by_concept[cid] ?? []).join(" ").toLowerCase();
      if (form.includes(q)) return true;
      const cluster = (lexicon.source_cluster_by_concept[cid] ?? "").toLowerCase();
      return cluster.includes(q);
    });
  }, [lexicon, conceptQuery]);

  const definingRules = useMemo(() => {
    if (!node) return [];
    const ids = node.defining_rule_ids ?? [];
    const resolved: {
      edgeKey: string;
      parentId: string;
      childId: string;
      index: number;
      rule: OrderedSoundRule;
    }[] = [];
    const seen = new Set<string>();
    for (const rid of ids) {
      const hit = findRuleAcrossBranches(snapshot, rid);
      if (hit) {
        seen.add(rid);
        resolved.push(hit);
      }
    }
    if (node.parent_id) {
      const branchRules = getBranchRulesForEdge(snapshot.branch_rules, node.parent_id, nodeId);
      const edgeKey = makeEdgeKey(node.parent_id, nodeId);
      branchRules.forEach((rule, index) => {
        if (!seen.has(rule.rule_id) && ids.includes(rule.rule_id)) {
          seen.add(rule.rule_id);
          resolved.push({ edgeKey, parentId: node.parent_id!, childId: nodeId, index, rule });
        }
      });
    }
    return resolved;
  }, [node, snapshot, nodeId]);

  const branchRulesCount = useMemo(() => {
    if (!node?.parent_id) return 0;
    return getBranchRulesForEdge(snapshot.branch_rules, node.parent_id, nodeId).length;
  }, [node, snapshot.branch_rules, nodeId]);

  const overlays = useMemo(() => findMatchingOverlays(snapshot, nodeId), [snapshot, nodeId]);
  const anomalies = lexicon?.anomalies ?? [];

  if (!node) {
    return (
      <div className="p-4 text-[12.5px] text-[var(--fg-muted)]">
        Node <span className="ipa-dsl">{nodeId}</span> is not present at revision{" "}
        <span className="ipa-dsl tabular-nums">{snapshot.rev}</span>.
      </div>
    );
  }

  const toggleBeam = (conceptId: string) => {
    setExpandedBeams((prev) => {
      const next = new Set(prev);
      if (next.has(conceptId)) next.delete(conceptId);
      else next.add(conceptId);
      return next;
    });
  };

  const canCollapse = !node.is_leaf && nodeId !== "Root" && Boolean(onToggleNodeCollapse);
  const protoStatus = lexicon?.status ?? nodeRollup?.proto_status ?? "unstarted";
  const fitRate =
    lexicon?.forward_exact_match_rate !== undefined && lexicon?.forward_exact_match_rate !== null
      ? lexicon.forward_exact_match_rate
      : nodeRollup?.forward_fit_pct ?? null;

  return (
    <div className="flex flex-col gap-2 px-3 py-2">
      {/* Compact single-strip metadata + metrics + actions so proto-forms are visible immediately */}
      <div className="flex flex-col gap-1.5 rounded-md border border-[var(--border)] bg-[var(--surface-subtle)]/50 px-2.5 py-1.5">
        <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="ipa-dsl text-[13px] font-semibold text-[var(--fg)]">
              {node.node_id}
            </span>
            <span
              className="rounded border px-1.5 py-px text-[10px] font-medium"
              style={
                node.origin === "human_steered"
                  ? {
                      color: "var(--accent-human)",
                      backgroundColor: "var(--accent-human-soft)",
                      borderColor: "color-mix(in srgb, var(--accent-human) 30%, transparent)",
                    }
                  : {
                      color: "var(--fg-muted)",
                      backgroundColor: "var(--surface)",
                      borderColor: "var(--border)",
                    }
              }
            >
              {node.origin}
            </span>
            <span
              className="rounded border px-1.5 py-px text-[10px] font-medium"
              style={statusBadgeStyle(protoStatus)}
            >
              {protoStatus}
            </span>
            {isFocused && (
              <span
                className="inline-flex items-center gap-1 rounded border px-1.5 py-px text-[10px] font-medium"
                style={{
                  color: "var(--accent-focus)",
                  backgroundColor: "var(--accent-focus-soft)",
                  borderColor: "color-mix(in srgb, var(--accent-focus) 35%, transparent)",
                }}
              >
                <Crosshair className="h-2.5 w-2.5" />
                focused
              </span>
            )}
            <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
              · rev {node.created_at_rev}
            </span>
          </div>

          {/* Inline compact key metrics */}
          <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[11px]">
            <span className="text-[var(--fg-muted)]">
              Fit{" "}
              <strong className="ipa-dsl tabular-nums text-[var(--fg)]">
                {formatPct(fitRate)}
              </strong>
            </span>
            <span className="text-[var(--fg-muted)]">
              Unacct{" "}
              <strong className="ipa-dsl tabular-nums text-[var(--fg)]">
                {lexicon ? formatPct(lexicon.unaccounted_column_rate) : "—"}
              </strong>
            </span>
            <span className="text-[var(--fg-muted)]">
              Proto{" "}
              <strong className="ipa-dsl tabular-nums text-[var(--fg)]">
                {lexicon
                  ? `${lexicon.reconstructed_concept_count}/${lexicon.total_target_concepts}`
                  : `${nodeRollup?.proto_draft_count ?? 0}/${nodeRollup?.proto_target_count ?? 0}`}
              </strong>
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border)] pt-1">
          {node.rationale ? (
            <p
              className="min-w-0 flex-1 truncate text-[11px] text-[var(--fg-muted)]"
              title={node.rationale}
            >
              {node.rationale}
            </p>
          ) : (
            <span className="flex-1" />
          )}

          {/* Compact inline action buttons */}
          <div className="flex shrink-0 flex-wrap items-center gap-1">
            {onFocusAgent && (
              <button
                type="button"
                disabled={!canControlAgent}
                onClick={() => onFocusAgent([nodeId])}
                className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--fg)] transition-colors hover:border-[var(--accent-focus)] hover:text-[var(--accent-focus)] disabled:cursor-not-allowed disabled:opacity-45"
              >
                <Crosshair className="h-3 w-3" />
                Focus
              </button>
            )}
            {onInsertSteer && (
              <button
                type="button"
                onClick={() => onInsertSteer(`@${nodeId} `)}
                className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--fg)] transition-colors hover:border-[var(--accent-human)] hover:text-[var(--accent-human)]"
              >
                <MessageSquarePlus className="h-3 w-3" />
                Steer @{nodeId}
              </button>
            )}
            {canCollapse && (
              <button
                type="button"
                onClick={() => onToggleNodeCollapse?.(nodeId)}
                className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--fg)] transition-colors hover:border-[var(--border-strong)]"
              >
                {isCollapsed ? (
                  <>
                    <FolderPlus className="h-3 w-3" />
                    Expand
                  </>
                ) : (
                  <>
                    <FolderMinus className="h-3 w-3" />
                    Collapse
                  </>
                )}
              </button>
            )}
            {onJumpToStreamEvent && (
              <button
                type="button"
                onClick={() =>
                  onJumpToStreamEvent({
                    tool: node.origin === "initial_polytomy" ? undefined : "propose_clade",
                    rev: node.created_at_rev,
                    entityId: nodeId,
                  })
                }
                className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--fg-muted)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
              >
                <ArrowUpRight className="h-3 w-3" />
                Propose
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Radix Tabs + Inline Concept Filter */}
      <Tabs.Root value={activeTab} onValueChange={setActiveTab} className="flex flex-col gap-1.5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)]">
          <Tabs.List className="flex items-center gap-1">
            <Tabs.Trigger
              value="proto-forms"
              className="border-b-2 border-transparent px-2 py-1 text-[11.5px] font-medium text-[var(--fg-muted)] transition-colors hover:text-[var(--fg)] data-[state=active]:border-[var(--accent-focus)] data-[state=active]:text-[var(--fg)]"
            >
              Proto-Forms{" "}
              <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                ({lexicon ? Object.keys(lexicon.proto_forms_by_concept).length : 0})
              </span>
            </Tabs.Trigger>
            <Tabs.Trigger
              value="defining-rules"
              className="border-b-2 border-transparent px-2 py-1 text-[11.5px] font-medium text-[var(--fg-muted)] transition-colors hover:text-[var(--fg)] data-[state=active]:border-[var(--accent-focus)] data-[state=active]:text-[var(--fg)]"
            >
              Defining Rules{" "}
              <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                ({definingRules.length})
              </span>
            </Tabs.Trigger>
            <Tabs.Trigger
              value="anomalies-overlays"
              className="border-b-2 border-transparent px-2 py-1 text-[11.5px] font-medium text-[var(--fg-muted)] transition-colors hover:text-[var(--fg)] data-[state=active]:border-[var(--accent-focus)] data-[state=active]:text-[var(--fg)]"
            >
              Anomalies &amp; Overlays{" "}
              <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                ({anomalies.length + overlays.length})
              </span>
            </Tabs.Trigger>
          </Tabs.List>

          {activeTab === "proto-forms" && lexicon && (
            <div className="relative mb-1 w-48 sm:w-56">
              <Search className="pointer-events-none absolute left-2 top-1/2 h-3 w-3 -translate-y-1/2 text-[var(--fg-subtle)]" />
              <input
                type="text"
                value={conceptQuery}
                onChange={(e) => setConceptQuery(e.target.value)}
                placeholder="Filter concept, form, cg*…"
                className="w-full rounded border border-[var(--border)] bg-[var(--surface)] py-0.5 pl-6 pr-2 text-[11px] text-[var(--fg)] placeholder:text-[var(--fg-subtle)]"
              />
            </div>
          )}
        </div>

        {/* Proto-Forms tab */}
        <Tabs.Content value="proto-forms" className="flex flex-col gap-1.5 outline-none">
          {!lexicon ? (
            <div className="rounded border border-dashed border-[var(--border)] p-3 text-[12px] text-[var(--fg-muted)]">
              No proto-lexicon reconstructed for <span className="ipa-dsl">{nodeId}</span> at rev{" "}
              <span className="ipa-dsl tabular-nums">{snapshot.rev}</span>.
            </div>
          ) : (
            <div className="flex flex-col divide-y divide-[var(--border)] rounded-md border border-[var(--border)] bg-[var(--surface)]">
              {concepts.length === 0 ? (
                <div className="p-2.5 text-[12px] text-[var(--fg-muted)]">
                  No concepts match &ldquo;{conceptQuery}&rdquo;.
                </div>
              ) : (
                concepts.map((conceptId) => {
                  const segs = lexicon.proto_forms_by_concept[conceptId] ?? [];
                  const isBackfilled = backfilledSet.has(conceptId);
                  const sourceCluster = lexicon.source_cluster_by_concept[conceptId];
                  const beam = lexicon.beam_candidates_by_concept[conceptId] ?? [];
                  const isBeamOpen = expandedBeams.has(conceptId);
                  const stage3Revs = promotedRevsByConcept.get(conceptId) ?? [];

                  return (
                    <div key={conceptId} className="flex flex-col gap-1 px-2.5 py-1.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-[12px] font-medium text-[var(--fg)]">
                              {conceptId}
                            </span>
                            <IpaText
                              segments={segs}
                              proto
                              morphemeChips
                              className="text-[13.5px] font-medium text-[var(--fg)]"
                            />
                            {isBackfilled && (
                              <span
                                className="rounded border px-1.5 py-0.5 text-[10px] font-medium"
                                style={{
                                  color: "var(--accent-attention)",
                                  backgroundColor: "var(--accent-attention-soft)",
                                  borderColor:
                                    "color-mix(in srgb, var(--accent-attention) 30%, transparent)",
                                }}
                              >
                                backfilled
                              </span>
                            )}
                          </div>
                          <div className="flex items-center gap-1.5">
                            {sourceCluster && (
                              <span className="ipa-dsl rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                                {sourceCluster}
                              </span>
                            )}
                            {beam.length > 0 && (
                              <button
                                type="button"
                                onClick={() => toggleBeam(conceptId)}
                                className="inline-flex items-center gap-0.5 rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
                              >
                                {isBeamOpen ? (
                                  <ChevronDown className="h-3 w-3" />
                                ) : (
                                  <ChevronRight className="h-3 w-3" />
                                )}
                                beam ({beam.length})
                              </button>
                            )}
                          </div>
                        </div>

                        {/* Stage-3 pr* revision diff */}
                        {stage3Revs.map((pr) => (
                          <div
                            key={pr.revision_id}
                            className="flex flex-col gap-1 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/70 px-2 py-1.5 text-[11.5px]"
                          >
                            <div className="flex flex-wrap items-center gap-1.5">
                              <Sparkles className="h-3.5 w-3.5 text-[var(--accent-focus)]" />
                              <span className="ipa-dsl font-medium text-[var(--fg)]">
                                {pr.revision_id}
                              </span>
                              <span className="text-[var(--fg-subtle)]">Stage-3 revision</span>
                              <IpaText
                                segments={pr.original_segments}
                                proto
                                className="text-[var(--fg-muted)] line-through"
                              />
                              <span className="text-[var(--fg-subtle)]">→</span>
                              <IpaText
                                segments={pr.revised_segments}
                                proto
                                className="font-medium text-[var(--fg)]"
                              />
                              {pr.selected_candidate_rank !== null && (
                                <span className="ipa-dsl tabular-nums text-[10px] text-[var(--fg-subtle)]">
                                  rank #{pr.selected_candidate_rank}
                                </span>
                              )}
                            </div>
                            {pr.rationale && (
                              <div className="text-[11px] text-[var(--fg-muted)]">
                                {pr.rationale}
                              </div>
                            )}
                            {pr.witness_form_ids_cited.length > 0 && (
                              <div className="flex flex-wrap items-center gap-1 text-[10.5px] text-[var(--fg-subtle)]">
                                <span>Witnesses:</span>
                                {pr.witness_form_ids_cited.map((fid) => (
                                  <span
                                    key={fid}
                                    className="ipa-dsl rounded bg-[var(--surface)] px-1 py-0.5 text-[10px]"
                                  >
                                    {fid}
                                  </span>
                                ))}
                              </div>
                            )}
                          </div>
                        ))}

                        {/* Expandable beam candidates */}
                        {isBeamOpen && beam.length > 0 && (
                          <div className="mt-0.5 flex flex-col gap-1 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/50 p-2">
                            <div className="text-[10.5px] font-medium text-[var(--fg-subtle)]">
                              Beam Candidates
                            </div>
                            {beam.map(([candSegs, score], idx) => (
                              <div
                                key={`${conceptId}-beam-${idx}`}
                                className="flex items-center justify-between gap-2 text-[11.5px]"
                              >
                                <div className="flex items-center gap-2">
                                  <span className="ipa-dsl tabular-nums text-[10px] text-[var(--fg-subtle)]">
                                    #{idx + 1}
                                  </span>
                                  <IpaText segments={candSegs} proto />
                                </div>
                                <span className="ipa-dsl tabular-nums text-[11px] text-[var(--fg-muted)]">
                                  {Number.isFinite(score) ? score.toFixed(3) : String(score)}
                                </span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })
                )}
              </div>
          )}
        </Tabs.Content>

        {/* Defining Rules tab */}
        <Tabs.Content value="defining-rules" className="flex flex-col gap-2 outline-none">
          {node.parent_id && branchRulesCount > 0 && onSelect && (
            <button
              type="button"
              onClick={() =>
                onSelect({
                  kind: "branch",
                  parentId: node.parent_id!,
                  childId: nodeId,
                  edgeKey: makeEdgeKey(node.parent_id!, nodeId),
                })
              }
              className="inline-flex items-center justify-between rounded border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1.5 text-[11.5px] text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
            >
              <span className="inline-flex items-center gap-1.5">
                <GitCommitHorizontal className="h-3.5 w-3.5" />
                View all <span className="ipa-dsl tabular-nums">{branchRulesCount}</span> ordered
                rules on <span className="ipa-dsl">{node.parent_id}→{nodeId}</span>
              </span>
              <ArrowUpRight className="h-3.5 w-3.5" />
            </button>
          )}
          {definingRules.length === 0 ? (
            <div className="rounded border border-dashed border-[var(--border)] p-3 text-[12px] text-[var(--fg-muted)]">
              No defining rules linked to <span className="ipa-dsl">{nodeId}</span>.
            </div>
          ) : (
            <div className="flex flex-col gap-1.5">
              {definingRules.map(({ edgeKey, parentId, childId, index, rule }) => {
                const tierGlyph = ruleTierGlyph(rule.tier);
                const opGlyph = ruleOperationGlyph(rule.operation);
                return (
                  <button
                    key={rule.rule_id}
                    type="button"
                    onClick={() =>
                      onSelect?.({
                        kind: "branch",
                        parentId,
                        childId,
                        edgeKey,
                        ruleId: rule.rule_id,
                      })
                    }
                    className="flex flex-col gap-1 rounded-md border border-[var(--border)] bg-[var(--surface)] p-2 text-left transition-colors hover:border-[var(--border-strong)]"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                          #{index + 1}
                        </span>
                        <span className="ipa-dsl text-[11.5px] font-semibold text-[var(--fg)]">
                          {rule.rule_id}
                        </span>
                        <span className="ipa-dsl rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                          {opGlyph ? `${opGlyph} ` : ""}
                          {rule.operation}
                        </span>
                        <span className="rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                          {tierGlyph ? `${tierGlyph} ` : ""}
                          {rule.tier}
                        </span>
                        {rule.status === "needs_reorientation" && (
                          <span
                            className="rounded border px-1.5 py-0.5 text-[10px] font-medium"
                            style={{
                              color: "var(--accent-attention)",
                              backgroundColor: "var(--accent-attention-soft)",
                              borderColor:
                                "color-mix(in srgb, var(--accent-attention) 30%, transparent)",
                            }}
                          >
                            needs_reorientation
                          </span>
                        )}
                      </div>
                      <span className="ipa-dsl text-[10.5px] text-[var(--fg-subtle)]">
                        {parentId}→{childId}
                      </span>
                    </div>
                    <div className="ipa-dsl text-[12.5px] font-medium text-[var(--fg)]">
                      {rule.dsl}
                    </div>
                    {rule.rationale && (
                      <div className="text-[11.5px] text-[var(--fg-muted)]">{rule.rationale}</div>
                    )}
                  </button>
                );
              })}
            </div>
          )}
        </Tabs.Content>

        {/* Anomalies & Overlays tab */}
        <Tabs.Content value="anomalies-overlays" className="flex flex-col gap-3 outline-none">
          {anomalies.length === 0 && overlays.length === 0 ? (
            <div className="rounded border border-dashed border-[var(--border)] p-3 text-[12px] text-[var(--fg-muted)]">
              No anomalies or alignment overlays recorded for{" "}
              <span className="ipa-dsl">{nodeId}</span>.
            </div>
          ) : (
            <>
              {anomalies.length > 0 && (
                <div className="flex flex-col gap-1.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
                    Anomalies ({anomalies.length})
                  </div>
                  {anomalies.map((an, idx) => (
                    <div
                      key={idx}
                      className="flex flex-col gap-1 rounded-md border p-2 text-[11.5px]"
                      style={{
                        borderColor:
                          "color-mix(in srgb, var(--accent-attention) 35%, transparent)",
                        backgroundColor: "var(--accent-attention-soft)",
                      }}
                    >
                      <div className="flex flex-wrap items-center gap-1.5 font-medium text-[var(--accent-attention)]">
                        <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                        <span>{an.category ?? an.kind ?? "anomaly"}</span>
                        {an.concept_id && (
                          <span className="ipa-dsl rounded bg-[var(--surface)] px-1 py-0.5 text-[10px] text-[var(--fg)]">
                            {an.concept_id}
                          </span>
                        )}
                        {an.form_id && (
                          <span className="ipa-dsl rounded bg-[var(--surface)] px-1 py-0.5 text-[10px] text-[var(--fg)]">
                            {an.form_id}
                          </span>
                        )}
                        {(an.taxon_id ?? an.variety_id) && (
                          <span className="taxon-label rounded bg-[var(--surface)] px-1 py-0.5 text-[10px] text-[var(--fg)]">
                            {an.taxon_id ?? an.variety_id}
                          </span>
                        )}
                      </div>
                      {(an.message ?? an.description ?? an.rationale) && (
                        <div className="text-[var(--fg)]">
                          {String(an.message ?? an.description ?? an.rationale)}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}

              {overlays.length > 0 && (
                <div className="flex flex-col gap-2">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
                    MSA Alignment Overlays ({overlays.length})
                  </div>
                  {overlays.map((ov, oIdx) => {
                    const maxCols = ov.rows.reduce((m, r) => Math.max(m, r.length), 0);
                    return (
                      <div
                        key={`${ov.concept_id}-${ov.unit_id ?? oIdx}`}
                        className="flex flex-col gap-1.5 rounded-md border border-[var(--border)] bg-[var(--surface)] p-2"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2 text-[11.5px]">
                          <div className="flex items-center gap-1.5">
                            <span className="font-medium text-[var(--fg)]">{ov.concept_id}</span>
                            {ov.unit_id && (
                              <span className="ipa-dsl rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                                {ov.unit_id}
                              </span>
                            )}
                          </div>
                          <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                            {ov.rows.length}×{maxCols}
                          </span>
                        </div>
                        {ov.rows.length > 0 && (
                          <div className="overflow-x-auto rounded border border-[var(--border)] bg-[var(--surface-subtle)]/50 p-1.5">
                            <table className="ipa-msa border-collapse text-[12px]">
                              <thead>
                                <tr>
                                  {Array.from({ length: maxCols }).map((_, cIdx) => (
                                    <th
                                      key={cIdx}
                                      className="border-b border-[var(--border)] px-1.5 pb-0.5 text-center text-[9.5px] font-normal text-[var(--fg-subtle)] tabular-nums"
                                    >
                                      {cIdx + 1}
                                    </th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                {ov.rows.map((row, rIdx) => (
                                  <tr key={rIdx}>
                                    {Array.from({ length: maxCols }).map((_, cIdx) => {
                                      const cell = row[cIdx];
                                      const isGap = cell === null || cell === undefined || cell === "-";
                                      return (
                                        <td
                                          key={cIdx}
                                          className={`px-1.5 py-0.5 text-center ${
                                            isGap ? "text-[var(--fg-subtle)]" : "text-[var(--fg)]"
                                          }`}
                                        >
                                          {isGap ? "—" : cell}
                                        </td>
                                      );
                                    })}
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                        {ov.rationale && (
                          <div className="text-[11px] text-[var(--fg-muted)]">{ov.rationale}</div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </>
          )}
        </Tabs.Content>
      </Tabs.Root>
    </div>
  );
}
