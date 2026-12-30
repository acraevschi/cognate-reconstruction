import React, { useMemo } from "react";
import {
  AlertTriangle,
  ArrowRight,
  GitBranch,
  Link2,
  MessageSquarePlus,
  ShieldAlert,
} from "lucide-react";
import { ruleOperationGlyph, ruleTierGlyph } from "@/lib/ipa";
import { getBranchRulesForEdge } from "@/lib/treeLayout";
import type { BundledBorrowing, SelectedEntity } from "@/types/workbench";
import type { WorkspaceSnapshot } from "@/types/workspace";

export interface BranchInspectorProps {
  parentId: string;
  childId: string;
  edgeKey: string;
  highlightedRuleId?: string;
  snapshot: WorkspaceSnapshot;
  bundledBorrowings?: Record<string, BundledBorrowing>;
  onSelect?: (entity: SelectedEntity | null) => void;
  onInsertSteer?: (text: string) => void;
  onJumpToStreamEvent?: (query: {
    tool?: string;
    rev?: number;
    entityId?: string;
    eventId?: number;
  }) => void;
}

export function BranchInspector({
  parentId,
  childId,
  edgeKey,
  highlightedRuleId,
  snapshot,
  bundledBorrowings,
  onSelect,
  onInsertSteer,
  onJumpToStreamEvent,
}: BranchInspectorProps) {
  const rules = useMemo(
    () => getBranchRulesForEdge(snapshot.branch_rules, parentId, childId),
    [snapshot.branch_rules, parentId, childId],
  );

  const childNode = snapshot.nodes[childId];
  const definingSet = useMemo(
    () => new Set(childNode?.defining_rule_ids ?? []),
    [childNode?.defining_rule_ids],
  );

  const attachedBundles = useMemo(() => {
    if (!bundledBorrowings) return [];
    return Object.values(bundledBorrowings).filter(
      (b) => b.recipientEdgeKey === edgeKey || b.recipientNodeId === childId,
    );
  }, [bundledBorrowings, edgeKey, childId]);

  const fallbackBorrowings = useMemo(() => {
    if (bundledBorrowings && Object.keys(bundledBorrowings).length > 0) return [];
    return Object.values(snapshot.borrowings ?? {}).filter(
      (b) => b.recipient_node_id === childId,
    );
  }, [bundledBorrowings, snapshot.borrowings, childId]);

  const needsReorientationCount = rules.filter((r) => r.status === "needs_reorientation").length;

  return (
    <div className="flex flex-col gap-3 p-3">
      {/* Header */}
      <div className="flex flex-col gap-2 rounded-md border border-[var(--border)] bg-[var(--surface-subtle)]/50 p-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 ipa-dsl text-[13.5px] font-semibold text-[var(--fg)]">
            <GitBranch className="h-3.5 w-3.5 text-[var(--fg-muted)]" />
            <span>{parentId}</span>
            <ArrowRight className="h-3.5 w-3.5 text-[var(--fg-subtle)]" />
            <span>{childId}</span>
          </div>
          <div className="flex items-center gap-1.5 text-[11px] text-[var(--fg-muted)]">
            <span className="ipa-dsl tabular-nums">{rules.length} rules</span>
            {needsReorientationCount > 0 && (
              <span
                className="rounded border px-1.5 py-0.5 text-[10px] font-medium"
                style={{
                  color: "var(--accent-attention)",
                  backgroundColor: "var(--accent-attention-soft)",
                  borderColor: "color-mix(in srgb, var(--accent-attention) 30%, transparent)",
                }}
              >
                {needsReorientationCount} needs_reorientation
              </span>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {onInsertSteer && (
            <button
              type="button"
              onClick={() => onInsertSteer(`${parentId}→${childId} `)}
              className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-[11.5px] font-medium text-[var(--fg)] transition-colors hover:border-[var(--accent-human)] hover:text-[var(--accent-human)]"
            >
              <MessageSquarePlus className="h-3.5 w-3.5" />
              Steer about {parentId}→{childId}
            </button>
          )}
          {onSelect && childNode && (
            <button
              type="button"
              onClick={() =>
                onSelect(
                  childNode.is_leaf
                    ? { kind: "leaf", taxonId: childId }
                    : { kind: "node", nodeId: childId },
                )
              }
              className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-[11.5px] text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
            >
              Inspect <span className="ipa-dsl">{childId}</span>
            </button>
          )}
        </div>
      </div>

      {/* Ordered branch rules */}
      <div className="flex flex-col gap-1.5">
        <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
          <span>Ordered Sound Rules</span>
          <span className="ipa-dsl tabular-nums">{rules.length}</span>
        </div>

        {rules.length === 0 ? (
          <div className="rounded border border-dashed border-[var(--border)] p-3 text-[12px] text-[var(--fg-muted)]">
            No ordered rules defined on <span className="ipa-dsl">{parentId}→{childId}</span>.
          </div>
        ) : (
          <div className="flex flex-col gap-1.5">
            {rules.map((rule, idx) => {
              const isHighlighted = highlightedRuleId === rule.rule_id;
              const isDefining = definingSet.has(rule.rule_id);
              const tierGlyph = ruleTierGlyph(rule.tier);
              const opGlyph = ruleOperationGlyph(rule.operation);
              const needsReorient = rule.status === "needs_reorientation";

              return (
                <div
                  key={rule.rule_id}
                  onClick={() =>
                    onSelect?.({
                      kind: "branch",
                      parentId,
                      childId,
                      edgeKey,
                      ruleId: rule.rule_id,
                    })
                  }
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSelect?.({
                        kind: "branch",
                        parentId,
                        childId,
                        edgeKey,
                        ruleId: rule.rule_id,
                      });
                    }
                  }}
                  className="flex cursor-pointer flex-col gap-1.5 rounded-md border p-2.5 transition-colors"
                  style={
                    isHighlighted
                      ? {
                          borderColor: "var(--accent-focus)",
                          backgroundColor: "var(--accent-focus-soft)",
                        }
                      : needsReorient
                        ? {
                            borderColor:
                              "color-mix(in srgb, var(--accent-attention) 40%, transparent)",
                            backgroundColor: "var(--surface)",
                          }
                        : {
                            borderColor: "var(--border)",
                            backgroundColor: "var(--surface)",
                          }
                  }
                >
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="ipa-dsl tabular-nums text-[11px] font-semibold text-[var(--fg-subtle)]">
                        #{idx + 1}
                      </span>
                      <span className="ipa-dsl text-[12px] font-semibold text-[var(--fg)]">
                        {rule.rule_id}
                      </span>
                      {isDefining && (
                        <span className="rounded border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--fg)]">
                          defining
                        </span>
                      )}
                      <span className="ipa-dsl rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                        {opGlyph ? `${opGlyph} ` : ""}
                        {rule.operation}
                      </span>
                      <span className="rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                        {tierGlyph ? `${tierGlyph} ` : ""}
                        {rule.tier}
                      </span>
                      <span
                        className="rounded border px-1.5 py-0.5 text-[10px] font-medium"
                        style={
                          needsReorient
                            ? {
                                color: "var(--accent-attention)",
                                backgroundColor: "var(--accent-attention-soft)",
                                borderColor:
                                  "color-mix(in srgb, var(--accent-attention) 35%, transparent)",
                              }
                            : {
                                color: "var(--fg-muted)",
                                backgroundColor: "var(--surface-subtle)",
                                borderColor: "var(--border)",
                              }
                        }
                      >
                        {rule.status}
                      </span>
                    </div>
                    <span className="ipa-dsl tabular-nums text-[10px] text-[var(--fg-subtle)]">
                      rev {rule.created_at_rev}
                    </span>
                  </div>

                  <div className="ipa-dsl rounded border border-[var(--border)] bg-[var(--surface-subtle)]/60 px-2 py-1 text-[12.5px] font-medium text-[var(--fg)]">
                    {rule.dsl}
                  </div>

                  {rule.rationale && (
                    <p className="text-[11.5px] leading-relaxed text-[var(--fg-muted)]">
                      {rule.rationale}
                    </p>
                  )}
                  {rule.notes && (
                    <p className="border-t border-[var(--border)] pt-1 text-[11px] italic text-[var(--fg-subtle)]">
                      {rule.notes}
                    </p>
                  )}

                  {onJumpToStreamEvent && (
                    <div className="flex justify-end">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onJumpToStreamEvent({
                            rev: rule.created_at_rev,
                            entityId: rule.rule_id,
                          });
                        }}
                        className="text-[10.5px] font-medium text-[var(--fg-subtle)] hover:text-[var(--fg)]"
                      >
                        Jump to rev {rule.created_at_rev} →
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Attached bundled borrowings */}
      {(attachedBundles.length > 0 || fallbackBorrowings.length > 0) && (
        <div className="flex flex-col gap-1.5 border-t border-[var(--border)] pt-2.5">
          <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
            <span className="inline-flex items-center gap-1">
              <Link2 className="h-3.5 w-3.5 text-[var(--accent-contact)]" />
              Attached Borrowings
            </span>
            <span className="ipa-dsl tabular-nums">
              {attachedBundles.length || fallbackBorrowings.length}
            </span>
          </div>

          {attachedBundles.map((bundle) => (
            <button
              key={bundle.bundleKey}
              type="button"
              onClick={() =>
                onSelect?.({
                  kind: "borrowing",
                  bundleKey: bundle.bundleKey,
                  borrowingIds: bundle.items.map((i) => i.borrowing_id),
                })
              }
              className="flex flex-col gap-1 rounded-md border p-2 text-left transition-colors"
              style={{
                borderColor:
                  bundle.status === "suspect"
                    ? "color-mix(in srgb, var(--accent-attention) 40%, transparent)"
                    : "color-mix(in srgb, var(--accent-contact) 35%, transparent)",
                backgroundColor:
                  bundle.status === "suspect"
                    ? "var(--accent-attention-soft)"
                    : "var(--accent-contact-soft)",
              }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[12px] font-medium text-[var(--fg)]">
                  <span className="ipa-dsl">{bundle.donor}</span>
                  <ArrowRight className="h-3 w-3 text-[var(--accent-contact)]" />
                  <span className="ipa-dsl">{bundle.recipientNodeId}</span>
                  <span className="ipa-dsl tabular-nums rounded bg-[var(--surface)] px-1.5 py-0.5 text-[10px] text-[var(--accent-contact)]">
                    {bundle.count} {bundle.count === 1 ? "form" : "forms"}
                  </span>
                </div>
                <span className="rounded bg-[var(--surface)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                  {bundle.status}
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-[10.5px] text-[var(--fg-muted)]">
                <span className="ipa-dsl">
                  [{bundle.afterRule ?? "start"} … {bundle.beforeRule ?? "end"}]
                </span>
                {bundle.stratumLabels.map((lbl) => (
                  <span key={lbl} className="rounded bg-[var(--surface)] px-1 py-0.5 text-[10px]">
                    {lbl}
                  </span>
                ))}
              </div>
              {bundle.warnings.length > 0 && (
                <div className="flex flex-wrap gap-1 pt-0.5">
                  {bundle.warnings.map((w, idx) => (
                    <span
                      key={idx}
                      className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium"
                      style={{
                        color:
                          w.severity === "error"
                            ? "var(--error)"
                            : w.severity === "attention"
                              ? "var(--accent-attention)"
                              : "var(--fg-muted)",
                        backgroundColor: "var(--surface)",
                      }}
                    >
                      {w.severity === "error" ? (
                        <ShieldAlert className="h-3 w-3" />
                      ) : (
                        <AlertTriangle className="h-3 w-3" />
                      )}
                      {w.label}
                    </span>
                  ))}
                </div>
              )}
            </button>
          ))}

          {fallbackBorrowings.map((ann) => (
            <div
              key={ann.borrowing_id}
              className="flex flex-wrap items-center justify-between gap-2 rounded-md border p-2 text-[11.5px]"
              style={{
                borderColor: "color-mix(in srgb, var(--accent-contact) 30%, transparent)",
                backgroundColor: "var(--accent-contact-soft)",
              }}
            >
              <span className="ipa-dsl font-medium text-[var(--fg)]">
                {ann.borrowing_id}: {ann.donor} → {ann.recipient_node_id}
              </span>
              <span className="ipa-dsl text-[10.5px] text-[var(--fg-muted)]">
                {ann.concept_id} ({ann.status})
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
