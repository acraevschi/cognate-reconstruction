/**
 * 6 Shared Structural Detail Primitives (§4.3) + ToolDetailView wrapper.
 *
 * Replaces 40 bespoke components with:
 * - TplDetail (Topology & Clade Card)
 * - RulDetail (Ordered Rule Diff)
 * - DrvDetail (Derivation Accuracy & Residuals)
 * - MsaDetail (IPA Alignment & Correspondence Matrix)
 * - LexDetail (Lexical, Borrowing, Morpheme, Emendation & Paradigm Card)
 * - KvDetail  (Generic Formatted KV / Paginated Table)
 */

import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Code2,
  GitBranch,
  Info,
  List,
  Table2,
} from "lucide-react";
import { IpaText } from "@/components/common/IpaText";
import { ruleOperationGlyph, ruleTierGlyph } from "@/lib/ipa";
import { getToolSpec, type ToolPrimitive } from "@/lib/toolTemplates";

export interface DetailPrimitiveProps {
  toolName?: string;
  args?: Record<string, unknown> | null;
  result?: unknown;
}

/* -------------------------------------------------------------------------- */
/* Helpers                                                                    */
/* -------------------------------------------------------------------------- */

function asObj(val: unknown): Record<string, unknown> | null {
  return val !== null && typeof val === "object" && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

function asArr(val: unknown): unknown[] | null {
  return Array.isArray(val) ? val : null;
}

function asStr(val: unknown): string | null {
  return typeof val === "string" && val.length > 0 ? val : null;
}

function asNum(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function toSegments(val: unknown): string[] | null {
  if (Array.isArray(val)) {
    return val.map((x) => (x === null || x === undefined ? "∅" : String(x)));
  }
  if (typeof val === "string" && val.trim().length > 0) {
    return val.trim().split(/\s+/);
  }
  return null;
}

function formatScalar(val: unknown): string {
  if (val === null || val === undefined) return "—";
  if (typeof val === "boolean") return val ? "true" : "false";
  if (typeof val === "number") return Number.isInteger(val) ? String(val) : val.toFixed(3);
  if (typeof val === "string") return val;
  if (Array.isArray(val)) {
    if (val.every((x) => typeof x !== "object" || x === null)) {
      return val.map((x) => String(x)).join(", ");
    }
    return `[${val.length} items]`;
  }
  return JSON.stringify(val);
}

function SectionHeading({ children }: { children: React.ReactNode }) {
  return (
    <div className="mb-1 text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
      {children}
    </div>
  );
}

function EmptyNote({ children }: { children: React.ReactNode }) {
  return <div className="text-[12px] italic text-[var(--fg-subtle)]">{children}</div>;
}

/* -------------------------------------------------------------------------- */
/* 1. TPL — Topology & Clade Card                                             */
/* -------------------------------------------------------------------------- */

export function TplDetail({ args, result }: DetailPrimitiveProps) {
  const res = asObj(result);
  const a = args ?? {};

  const rationale = asStr(a.rationale) ?? asStr(res?.rationale) ?? asStr(a.dissolution_rationale);
  const nodeId =
    asStr(res?.proposed_node_id) ??
    asStr(res?.node_id) ??
    asStr(a.node_id) ??
    asStr(a.proposed_node_id);
  const parentId =
    asStr(a.new_parent_id) ??
    asStr(a.parent_id) ??
    asStr(res?.parent_id) ??
    asStr(res?.new_parent_id);
  const oldParentId = asStr(res?.old_parent_id) ?? asStr(a.old_parent_id);

  const childrenBefore = asArr(res?.children_before ?? res?.previous_children ?? a.children_before);
  const childrenAfter = asArr(
    res?.children_after ?? res?.children ?? a.children ?? a.member_ids,
  );
  const definingRules = asArr(
    a.defining_rule_ids ?? res?.defining_rule_ids ?? res?.defining_rules_attempted,
  );
  const conflictSummary =
    asStr(a.conflict_evidence_summary) ?? asStr(res?.conflict_evidence_summary);
  const archiveId = asStr(res?.archive_id);
  const fatClades = asArr(a.fat_clades ?? res?.clades ?? res?.fat_clades);
  const isolates = asArr(a.isolates ?? res?.isolates);

  return (
    <div className="space-y-2.5 text-[12px]">
      {(nodeId || parentId || archiveId) && (
        <div className="flex flex-wrap items-center gap-2">
          {nodeId && (
            <span className="rounded border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[11px] font-medium text-[var(--fg)]">
              {nodeId}
            </span>
          )}
          {oldParentId && parentId && oldParentId !== parentId && (
            <span className="inline-flex items-center gap-1 text-[11.5px] text-[var(--fg-muted)]">
              <span className="font-mono">{oldParentId}</span>
              <ArrowRight className="h-3 w-3" />
              <span className="font-mono font-medium text-[var(--fg)]">{parentId}</span>
            </span>
          )}
          {!oldParentId && parentId && (
            <span className="text-[11.5px] text-[var(--fg-muted)]">
              parent: <span className="font-mono text-[var(--fg)]">{parentId}</span>
            </span>
          )}
          {archiveId && (
            <span className="rounded border border-[var(--accent-attention)]/40 bg-[var(--accent-attention-soft)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--accent-attention)]">
              archived → {archiveId}
            </span>
          )}
        </div>
      )}

      {(childrenBefore || childrenAfter) && (
        <div>
          <SectionHeading>Parent / Children</SectionHeading>
          <div className="space-y-1 rounded border border-[var(--border)] bg-[var(--bg)] p-2 font-mono text-[11.5px]">
            {childrenBefore && (
              <div className="flex items-start gap-1.5 text-[var(--fg-muted)]">
                <span className="select-none text-[var(--error)]">−</span>
                <span>{childrenBefore.map(String).join(", ") || "∅"}</span>
              </div>
            )}
            {childrenAfter && (
              <div className="flex items-start gap-1.5 text-[var(--fg)]">
                <span className="select-none text-[var(--accent-focus)]">+</span>
                <span>{childrenAfter.map(String).join(", ") || "∅"}</span>
              </div>
            )}
          </div>
        </div>
      )}

      {definingRules && definingRules.length > 0 && (
        <div>
          <SectionHeading>Defining Rules</SectionHeading>
          <div className="flex flex-wrap gap-1">
            {definingRules.map((r, i) => (
              <span
                key={i}
                className="ipa-dsl rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[11px] text-[var(--fg)]"
              >
                {typeof r === "string" ? r : formatScalar(r)}
              </span>
            ))}
          </div>
        </div>
      )}

      {conflictSummary && (
        <div className="rounded border border-[var(--accent-attention)]/35 bg-[var(--accent-attention-soft)] p-2 text-[11.5px] text-[var(--fg)]">
          <div className="mb-0.5 flex items-center gap-1 font-medium text-[var(--accent-attention)]">
            <AlertTriangle className="h-3.5 w-3.5" />
            <span>Archived Conflict Summary</span>
          </div>
          <p className="whitespace-pre-wrap text-[var(--fg-muted)]">{conflictSummary}</p>
        </div>
      )}

      {fatClades && (
        <div>
          <SectionHeading>Macro-Triage Partition</SectionHeading>
          <div className="space-y-1">
            {fatClades.map((c, idx) => {
              const co = asObj(c);
              const label = asStr(co?.clade_id) ?? asStr(co?.id) ?? `clade_${idx + 1}`;
              const members = asArr(co?.member_leaf_ids ?? co?.members ?? co?.taxa);
              return (
                <div
                  key={idx}
                  className="flex flex-wrap items-center gap-1.5 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 font-mono text-[11px]"
                >
                  <span className="font-semibold text-[var(--fg)]">{label}</span>
                  <span className="text-[var(--fg-muted)]">
                    {members ? `{${members.map(String).join(", ")}}` : formatScalar(c)}
                  </span>
                </div>
              );
            })}
            {isolates && isolates.length > 0 && (
              <div className="text-[11px] text-[var(--fg-muted)]">
                Isolates: <span className="font-mono">{isolates.map(String).join(", ")}</span>
              </div>
            )}
          </div>
        </div>
      )}

      {rationale && (
        <div>
          <SectionHeading>Rationale</SectionHeading>
          <p className="whitespace-pre-wrap text-[12px] leading-relaxed text-[var(--fg-muted)]">
            {rationale}
          </p>
        </div>
      )}

      {!nodeId && !childrenBefore && !childrenAfter && !definingRules && !conflictSummary && !fatClades && !rationale && (
        <KvDetail args={args} result={result} />
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 2. RUL — Ordered Rule Diff                                                 */
/* -------------------------------------------------------------------------- */

interface NormalizedRuleRow {
  ruleId: string;
  dsl: string;
  operation: string;
  tier: string;
  status: string;
  diffKind: "added" | "removed" | "reordered" | "same";
}

function normalizeRuleList(raw: unknown): NormalizedRuleRow[] {
  const arr = asArr(raw);
  if (!arr) return [];
  return arr.map((item, idx) => {
    const obj = asObj(item);
    if (!obj) {
      return {
        ruleId: `#${idx + 1}`,
        dsl: String(item),
        operation: "",
        tier: "segmental",
        status: "active",
        diffKind: "same",
      };
    }
    return {
      ruleId: asStr(obj.rule_id) ?? `#${idx + 1}`,
      dsl: asStr(obj.dsl) ?? asStr(obj.rule) ?? formatScalar(obj),
      operation: asStr(obj.operation) ?? "",
      tier: asStr(obj.tier) ?? "segmental",
      status: asStr(obj.status) ?? "active",
      diffKind: "same",
    };
  });
}

export function RulDetail({ args, result }: DetailPrimitiveProps) {
  const res = asObj(result);
  const a = args ?? {};

  const edgeLabel =
    asStr(res?.edge_key) ??
    asStr(a.edge_key) ??
    (asStr(a.parent_id) && asStr(a.child_id) ? `${String(a.parent_id)}→${String(a.child_id)}` : null);
  const action = asStr(a.action) ?? asStr(res?.action);
  const rationale = asStr(a.rationale) ?? asStr(res?.rationale);

  const beforeRules = normalizeRuleList(res?.before_rules ?? res?.previous_rules);
  const afterRules = normalizeRuleList(
    res?.after_rules ?? res?.branch_rules ?? res?.updated_rules ?? a.rules,
  );

  // Compute diff tags between beforeRules and afterRules
  const taggedRows = useMemo(() => {
    if (beforeRules.length === 0 && afterRules.length === 0) return [];
    if (beforeRules.length === 0) {
      return afterRules.map((r) => ({ ...r, diffKind: "added" as const }));
    }
    const beforeIndex = new Map(beforeRules.map((r, i) => [r.ruleId !== `#${i + 1}` ? r.ruleId : r.dsl, i]));
    const afterKeys = new Set(afterRules.map((r, i) => (r.ruleId !== `#${i + 1}` ? r.ruleId : r.dsl)));
    const rows: NormalizedRuleRow[] = [];

    afterRules.forEach((r, idx) => {
      const key = r.ruleId !== `#${idx + 1}` ? r.ruleId : r.dsl;
      const prevIdx = beforeIndex.get(key);
      if (prevIdx === undefined) {
        rows.push({ ...r, diffKind: "added" });
      } else if (prevIdx !== idx) {
        rows.push({ ...r, diffKind: "reordered" });
      } else {
        rows.push({ ...r, diffKind: "same" });
      }
    });

    beforeRules.forEach((r, idx) => {
      const key = r.ruleId !== `#${idx + 1}` ? r.ruleId : r.dsl;
      if (!afterKeys.has(key)) {
        rows.push({ ...r, diffKind: "removed" });
      }
    });

    return rows;
  }, [beforeRules, afterRules]);

  const singleDsl = taggedRows.length === 0 ? asStr(a.dsl) ?? asStr(res?.dsl) : null;

  return (
    <div className="space-y-2.5 text-[12px]">
      {(edgeLabel || action) && (
        <div className="flex flex-wrap items-center gap-2">
          {edgeLabel && (
            <span className="inline-flex items-center gap-1 rounded border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[11px] font-medium text-[var(--fg)]">
              <GitBranch className="h-3 w-3 text-[var(--fg-muted)]" />
              {edgeLabel}
            </span>
          )}
          {action && (
            <span className="rounded border border-[var(--border)] px-1.5 py-0.5 text-[11px] text-[var(--fg-muted)]">
              {action}
            </span>
          )}
        </div>
      )}

      {taggedRows.length > 0 && (
        <div className="overflow-x-auto rounded border border-[var(--border)] bg-[var(--bg)]">
          <table className="w-full border-collapse text-[11.5px]">
            <tbody>
              {taggedRows.map((row, idx) => {
                const tierGlyph = ruleTierGlyph(row.tier);
                const opGlyph = ruleOperationGlyph(row.operation);
                const isNR = row.status === "needs_reorientation";
                const marker =
                  row.diffKind === "added"
                    ? "+"
                    : row.diffKind === "removed"
                      ? "−"
                      : row.diffKind === "reordered"
                        ? "↕"
                        : "·";
                const markerClass =
                  row.diffKind === "added"
                    ? "text-[var(--accent-focus)] font-semibold"
                    : row.diffKind === "removed"
                      ? "text-[var(--error)] font-semibold"
                      : row.diffKind === "reordered"
                        ? "text-[var(--accent-attention)] font-semibold"
                        : "text-[var(--fg-subtle)]";

                return (
                  <tr
                    key={`${row.ruleId}-${idx}`}
                    className={`border-b border-[var(--border)] last:border-b-0 ${
                      row.diffKind === "removed" ? "opacity-65 line-through" : ""
                    }`}
                  >
                    <td className={`w-6 px-2 py-1 text-center font-mono ${markerClass}`}>
                      {marker}
                    </td>
                    <td className="w-10 px-1 py-1 font-mono text-[10.5px] text-[var(--fg-subtle)] tabular-nums">
                      {row.ruleId}
                    </td>
                    <td className="px-1.5 py-1">
                      <span className="ipa-dsl text-[var(--fg)]">{row.dsl}</span>
                    </td>
                    <td className="whitespace-nowrap px-2 py-1 text-right">
                      <span className="inline-flex items-center gap-1.5">
                        {tierGlyph && (
                          <span
                            title={`tier: ${row.tier}`}
                            className="font-mono text-[11px] text-[var(--fg-muted)]"
                          >
                            {tierGlyph}
                          </span>
                        )}
                        {opGlyph && (
                          <span
                            title={`operation: ${row.operation}`}
                            className="font-mono text-[11px] text-[var(--fg-subtle)]"
                          >
                            {opGlyph}
                          </span>
                        )}
                        {isNR && (
                          <span
                            title="Needs reorientation"
                            className="rounded border border-[var(--accent-attention)]/40 bg-[var(--accent-attention-soft)] px-1 py-px text-[10px] font-semibold text-[var(--accent-attention)]"
                          >
                            NR
                          </span>
                        )}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {singleDsl && (
        <div className="rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5">
          <span className="ipa-dsl text-[12px] text-[var(--fg)]">{singleDsl}</span>
        </div>
      )}

      {rationale && (
        <div>
          <SectionHeading>Rationale</SectionHeading>
          <p className="whitespace-pre-wrap text-[12px] leading-relaxed text-[var(--fg-muted)]">
            {rationale}
          </p>
        </div>
      )}

      {taggedRows.length === 0 && !singleDsl && !rationale && (
        <KvDetail args={args} result={result} />
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 3. DRV — Derivation Accuracy & Residuals                                   */
/* -------------------------------------------------------------------------- */

export function DrvDetail({ args, result }: DetailPrimitiveProps) {
  const res = asObj(result);
  const a = args ?? {};

  const exact = asNum(res?.exact_match_count) ?? asNum(res?.exact_matches) ?? asNum(res?.matched);
  const total = asNum(res?.total_checked) ?? asNum(res?.total_forms) ?? asNum(res?.total);
  const rawRate =
    asNum(res?.exact_match_rate) ??
    asNum(res?.match_rate) ??
    asNum(res?.accuracy) ??
    asNum(res?.family_exact_match_rate) ??
    (exact !== null && total !== null && total > 0 ? exact / total : null);
  const pct =
    rawRate !== null
      ? Math.max(0, Math.min(100, rawRate <= 1 && rawRate >= 0 ? rawRate * 100 : rawRate))
      : null;

  const swapRows = asArr(
    res?.order_swap_sensitivity ?? res?.swap_results ?? res?.pairwise_swaps,
  );
  const residuals = asArr(
    res?.residuals ?? res?.failing_stems ?? res?.mismatches ?? res?.failures,
  );
  const testedDsl = asStr(a.dsl) ?? asStr(res?.dsl);

  return (
    <div className="space-y-3 text-[12px]">
      {testedDsl && (
        <div className="rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1">
          <span className="text-[11px] text-[var(--fg-subtle)]">Rule: </span>
          <span className="ipa-dsl text-[11.5px] text-[var(--fg)]">{testedDsl}</span>
        </div>
      )}

      {pct !== null && (
        <div>
          <div className="mb-1 flex items-center justify-between text-[11.5px]">
            <span className="font-medium text-[var(--fg)]">Exact-match derivation fit</span>
            <span className="font-mono tabular-nums text-[var(--fg-muted)]">
              {exact !== null && total !== null ? `${exact}/${total} · ` : ""}
              {pct.toFixed(1)}%
            </span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--surface-subtle)]">
            <div
              className="h-full rounded-full transition-[width] duration-300"
              style={{
                width: `${pct}%`,
                backgroundColor:
                  pct >= 90
                    ? "var(--accent-focus)"
                    : pct >= 70
                      ? "var(--accent-attention)"
                      : "var(--error)",
              }}
            />
          </div>
        </div>
      )}

      {swapRows && swapRows.length > 0 && (
        <div>
          <SectionHeading>Pairwise Order-Swap Sensitivity</SectionHeading>
          <div className="overflow-x-auto rounded border border-[var(--border)]">
            <table className="w-full border-collapse text-[11px]">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-left text-[var(--fg-subtle)]">
                  <th className="px-2 py-1 font-medium">Pair</th>
                  <th className="px-2 py-1 font-medium text-right">Δ Exact</th>
                  <th className="px-2 py-1 font-medium">Relation</th>
                </tr>
              </thead>
              <tbody>
                {swapRows.map((row, i) => {
                  const ro = asObj(row);
                  const pair =
                    asStr(ro?.pair) ??
                    (ro?.rule_a && ro?.rule_b ? `${String(ro.rule_a)} ↔ ${String(ro.rule_b)}` : `#${i + 1}`);
                  const delta = asNum(ro?.delta) ?? asNum(ro?.delta_exact_matches);
                  const relation = asStr(ro?.relation) ?? asStr(ro?.status) ?? "—";
                  return (
                    <tr key={i} className="border-b border-[var(--border)] last:border-b-0">
                      <td className="ipa-dsl px-2 py-1 text-[var(--fg)]">{pair}</td>
                      <td className="px-2 py-1 text-right font-mono tabular-nums text-[var(--fg-muted)]">
                        {delta !== null ? (delta > 0 ? `+${delta}` : String(delta)) : "—"}
                      </td>
                      <td className="px-2 py-1 text-[var(--fg-muted)]">{relation}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {residuals && residuals.length > 0 && (
        <div>
          <SectionHeading>Failing Residual Stems ({residuals.length})</SectionHeading>
          <div className="max-h-56 overflow-y-auto rounded border border-[var(--border)]">
            <table className="w-full border-collapse text-[11.5px]">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-left text-[10.5px] text-[var(--fg-subtle)]">
                  <th className="px-2 py-1 font-medium">Concept</th>
                  <th className="px-2 py-1 font-medium">*Proto</th>
                  <th className="px-2 py-1 font-medium">Predicted</th>
                  <th className="px-2 py-1 font-medium">Attested</th>
                </tr>
              </thead>
              <tbody>
                {residuals.slice(0, 40).map((item, idx) => {
                  const ro = asObj(item);
                  const concept = asStr(ro?.concept_id) ?? asStr(ro?.concept) ?? "—";
                  const proto = toSegments(ro?.proto_segments ?? ro?.proto_form ?? ro?.proto);
                  const pred = toSegments(
                    ro?.predicted_segments ?? ro?.predicted_form ?? ro?.predicted,
                  );
                  const att = toSegments(
                    ro?.attested_segments ?? ro?.attested_form ?? ro?.attested ?? ro?.target,
                  );
                  return (
                    <tr key={idx} className="border-b border-[var(--border)] last:border-b-0">
                      <td className="px-2 py-1 font-mono text-[10.5px] text-[var(--fg-muted)]">
                        {concept}
                      </td>
                      <td className="px-2 py-1">
                        {proto ? <IpaText segments={proto} proto /> : "—"}
                      </td>
                      <td className="px-2 py-1 text-[var(--error)]">
                        {pred ? <IpaText segments={pred} /> : "—"}
                      </td>
                      <td className="px-2 py-1 text-[var(--accent-focus)]">
                        {att ? <IpaText segments={att} /> : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {residuals.length > 40 && (
            <div className="mt-1 text-[10.5px] text-[var(--fg-subtle)]">
              Showing first 40 of {residuals.length} residual stems.
            </div>
          )}
        </div>
      )}

      {pct === null && !swapRows && !residuals && <KvDetail args={args} result={result} />}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 4. MSA — IPA Alignment & Correspondence Matrix                             */
/* -------------------------------------------------------------------------- */

export function MsaDetail({ args, result }: DetailPrimitiveProps) {
  const res = asObj(result);

  const correspondences = asArr(
    res?.correspondence_sets ?? res?.correspondences ?? res?.patterns,
  );
  const alignments = asArr(res?.alignments ?? res?.msa ?? res?.rows);
  const beam = asArr(res?.beam_candidates ?? res?.candidates ?? res?.proto_beam);
  const rebind = asObj(res?.overlay_rebind_summary ?? res?.rebind_summary);
  const protoCount = asNum(res?.reconstructed_concept_count) ?? asNum(res?.committed_count);
  const totalCount = asNum(res?.total_target_concepts) ?? asNum(res?.total_concepts);

  return (
    <div className="space-y-3 text-[12px]">
      {protoCount !== null && (
        <div className="flex items-center gap-2 rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 text-[11.5px]">
          <span className="text-[var(--fg-muted)]">Proto-lexicon coverage:</span>
          <span className="font-mono font-medium tabular-nums text-[var(--accent-focus)]">
            {totalCount !== null ? `${protoCount}/${totalCount}` : protoCount}
          </span>
        </div>
      )}

      {rebind && (
        <div className="rounded border border-[var(--accent-focus)]/30 bg-[var(--accent-focus-soft)] p-2 text-[11.5px]">
          <SectionHeading>Overlay Rebind Summary</SectionHeading>
          <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-[var(--fg)]">
            {Object.entries(rebind).map(([k, v]) => (
              <span key={k}>
                <span className="text-[var(--fg-muted)]">{k}: </span>
                {formatScalar(v)}
              </span>
            ))}
          </div>
        </div>
      )}

      {correspondences && correspondences.length > 0 && (
        <div>
          <SectionHeading>Correspondence Sets ({correspondences.length})</SectionHeading>
          <div className="max-h-56 overflow-auto rounded border border-[var(--border)] bg-[var(--bg)]">
            <table className="w-full border-collapse text-[11.5px]">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-left text-[10.5px] text-[var(--fg-subtle)]">
                  <th className="px-2 py-1 font-medium">Set / Reflex</th>
                  <th className="px-2 py-1 font-medium">Class</th>
                  <th className="px-2 py-1 font-medium text-right">Support</th>
                  <th className="px-2 py-1 font-medium">Proto</th>
                </tr>
              </thead>
              <tbody>
                {correspondences.slice(0, 35).map((item, idx) => {
                  const co = asObj(item);
                  const label =
                    asStr(co?.pattern) ??
                    asStr(co?.reflexes) ??
                    asStr(co?.set_id) ??
                    formatScalar(item);
                  const cls =
                    asStr(co?.class_tag) ??
                    asStr(co?.tag) ??
                    (co?.polarized === true ? "P*" : co?.unaccounted === true ? "U*" : "—");
                  const support = asNum(co?.support_count) ?? asNum(co?.support) ?? asNum(co?.count);
                  const proto = asStr(co?.proto_segment) ?? asStr(co?.proto);
                  return (
                    <tr key={idx} className="border-b border-[var(--border)] last:border-b-0">
                      <td className="ipa-msa whitespace-pre px-2 py-1 text-[var(--fg)]">{label}</td>
                      <td className="px-2 py-1 font-mono text-[10.5px]">
                        <span
                          className={
                            cls.startsWith("U")
                              ? "font-semibold text-[var(--accent-attention)]"
                              : cls.startsWith("P")
                                ? "font-semibold text-[var(--accent-focus)]"
                                : "text-[var(--fg-muted)]"
                          }
                        >
                          {cls}
                        </span>
                      </td>
                      <td className="px-2 py-1 text-right font-mono tabular-nums text-[var(--fg-muted)]">
                        {support ?? "—"}
                      </td>
                      <td className="px-2 py-1">
                        {proto ? <IpaText text={proto} proto /> : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {alignments && alignments.length > 0 && (
        <div>
          <SectionHeading>Alignment Matrix (MSA)</SectionHeading>
          <div className="max-h-60 overflow-auto rounded border border-[var(--border)] bg-[var(--bg)] p-2">
            {alignments.slice(0, 20).map((row, idx) => {
              const ro = asObj(row);
              if (!ro) {
                return (
                  <div key={idx} className="ipa-msa whitespace-pre text-[11.5px] text-[var(--fg)]">
                    {formatScalar(row)}
                  </div>
                );
              }
              const header = asStr(ro.concept_id) ?? asStr(ro.taxon_id) ?? asStr(ro.label);
              const matrixRows = asArr(ro.rows ?? ro.alignment ?? ro.segments);
              return (
                <div key={idx} className="mb-2 border-b border-[var(--border)] pb-1.5 last:mb-0 last:border-b-0 last:pb-0">
                  {header && (
                    <div className="mb-0.5 font-mono text-[10.5px] font-semibold text-[var(--fg-muted)]">
                      {header}
                    </div>
                  )}
                  {matrixRows ? (
                    <div className="ipa-msa space-y-0.5 overflow-x-auto text-[11.5px]">
                      {matrixRows.map((mr, mi) => {
                        const cells = asArr(mr);
                        if (cells) {
                          return (
                            <div key={mi} className="flex gap-1 whitespace-pre">
                              {cells.map((c, ci) => (
                                <span
                                  key={ci}
                                  className="inline-block min-w-[2ch] text-center text-[var(--fg)]"
                                >
                                  {c === null || c === undefined ? "—" : String(c)}
                                </span>
                              ))}
                            </div>
                          );
                        }
                        return <div key={mi}>{String(mr)}</div>;
                      })}
                    </div>
                  ) : (
                    <div className="ipa-msa whitespace-pre text-[11.5px] text-[var(--fg)]">
                      {formatScalar(ro)}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {beam && beam.length > 0 && (
        <div>
          <SectionHeading>Proto Beam Candidates</SectionHeading>
          <div className="space-y-1">
            {beam.slice(0, 12).map((cand, idx) => {
              if (Array.isArray(cand) && cand.length >= 2) {
                const segs = toSegments(cand[0]);
                const score = asNum(cand[1]);
                return (
                  <div
                    key={idx}
                    className="flex items-center justify-between rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[11.5px]"
                  >
                    {segs ? <IpaText segments={segs} proto /> : <span className="ipa-msa">{String(cand[0])}</span>}
                    <span className="font-mono text-[11px] tabular-nums text-[var(--fg-muted)]">
                      {score !== null ? score.toFixed(3) : String(cand[1])}
                    </span>
                  </div>
                );
              }
              const co = asObj(cand);
              const segs = toSegments(co?.segments ?? co?.proto_segments ?? co?.form);
              const score = asNum(co?.score) ?? asNum(co?.log_prob);
              return (
                <div
                  key={idx}
                  className="flex items-center justify-between rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[11.5px]"
                >
                  {segs ? <IpaText segments={segs} proto /> : <span className="ipa-msa">{formatScalar(cand)}</span>}
                  {score !== null && (
                    <span className="font-mono text-[11px] tabular-nums text-[var(--fg-muted)]">
                      {score.toFixed(3)}
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {!correspondences && !alignments && !beam && !rebind && protoCount === null && (
        <KvDetail args={args} result={result} />
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 5. LEX — Lexical, Borrowing, Morpheme, Emendation & Paradigm Card          */
/* -------------------------------------------------------------------------- */

export function LexDetail({ args, result }: DetailPrimitiveProps) {
  const res = asObj(result);
  const a = args ?? {};

  // Borrowing fields
  const donor = asStr(a.donor) ?? asStr(res?.donor);
  const recipient = asStr(a.recipient_node_id) ?? asStr(res?.recipient_node_id) ?? asStr(a.taxon_id);
  const status = asStr(a.status) ?? asStr(res?.status);
  const afterRule = asStr(a.after_rule) ?? asStr(res?.after_rule);
  const beforeRule = asStr(a.before_rule) ?? asStr(res?.before_rule);
  const stratum = asStr(a.stratum_label) ?? asStr(res?.stratum_label);

  // Orthography emendation fields
  const origSegs = toSegments(res?.original_segments ?? a.original_segments);
  const emendedSegs = toSegments(a.emended_segments ?? res?.emended_segments ?? a.revised_segments);
  const ruleOut1 =
    asStr(a.ruling_out_untouched_retention) ?? asStr(res?.ruling_out_untouched_retention);
  const ruleOut2 =
    asStr(a.ruling_out_unrecognized_conditioning) ??
    asStr(res?.ruling_out_unrecognized_conditioning);
  const ruleOut3 =
    asStr(a.ruling_out_borrowing_or_analogy) ?? asStr(res?.ruling_out_borrowing_or_analogy);

  // Morpheme pattern fields
  const affixSegs = toSegments(a.affix_segments ?? res?.affix_segments);
  const patternKind = asStr(a.pattern_kind) ?? asStr(res?.pattern_kind);
  const affectedForms = asArr(res?.affected_form_ids ?? res?.affected_forms);

  // Paradigms
  const paradigms = asArr(res?.paradigms ?? res?.tables);

  // Generic IPA forms
  const rationale = asStr(a.rationale) ?? asStr(res?.rationale);
  const hasRichContent = Boolean(
    donor || origSegs || emendedSegs || affixSegs || paradigms || ruleOut1 || ruleOut2 || ruleOut3,
  );

  return (
    <div className="space-y-2.5 text-[12px]">
      {(donor || status || afterRule || beforeRule || stratum) && (
        <div className="rounded border border-[var(--accent-contact)]/35 bg-[var(--accent-contact-soft)] p-2">
          <SectionHeading>Borrowing Chronology</SectionHeading>
          <div className="flex flex-wrap items-center gap-2 text-[11.5px]">
            {status && (
              <span
                className="rounded border px-1.5 py-0.5 font-mono text-[10.5px] font-semibold"
                style={{
                  borderColor:
                    status === "suspect" ? "var(--accent-attention)" : "var(--accent-contact)",
                  color:
                    status === "suspect" ? "var(--accent-attention)" : "var(--accent-contact)",
                }}
              >
                {status}
              </span>
            )}
            {donor && (
              <span className="inline-flex items-center gap-1 font-mono text-[11px] text-[var(--fg)]">
                <span>{donor}</span>
                <ArrowRight className="h-3 w-3 text-[var(--fg-muted)]" />
                <span>{recipient ?? "?"}</span>
              </span>
            )}
            {stratum && (
              <span className="rounded bg-[var(--surface)] px-1.5 py-0.5 text-[10.5px] text-[var(--fg-muted)]">
                {stratum}
              </span>
            )}
          </div>
          {(afterRule || beforeRule) && (
            <div className="mt-1.5 flex flex-wrap gap-3 font-mono text-[11px] text-[var(--fg-muted)]">
              <span>after_rule: {afterRule ?? "—"}</span>
              <span>before_rule: {beforeRule ?? "—"}</span>
            </div>
          )}
        </div>
      )}

      {(origSegs || emendedSegs) && (
        <div>
          <SectionHeading>Form Diff</SectionHeading>
          <div className="flex flex-wrap items-center gap-2 rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5">
            {origSegs && (
              <span className="line-through opacity-75">
                <IpaText segments={origSegs} />
              </span>
            )}
            {origSegs && emendedSegs && <ArrowRight className="h-3.5 w-3.5 text-[var(--fg-muted)]" />}
            {emendedSegs && (
              <span className="font-medium text-[var(--accent-focus)]">
                <IpaText segments={emendedSegs} />
              </span>
            )}
          </div>
        </div>
      )}

      {(ruleOut1 || ruleOut2 || ruleOut3) && (
        <div className="space-y-1.5">
          <SectionHeading>Ruling-Out Justifications</SectionHeading>
          <div className="space-y-1 rounded border border-[var(--border)] bg-[var(--bg)] p-2 text-[11.5px]">
            <div>
              <span className="font-medium text-[var(--fg)]">1. Untouched retention: </span>
              <span className="text-[var(--fg-muted)]">{ruleOut1 ?? "—"}</span>
            </div>
            <div>
              <span className="font-medium text-[var(--fg)]">2. Unrecognized conditioning: </span>
              <span className="text-[var(--fg-muted)]">{ruleOut2 ?? "—"}</span>
            </div>
            <div>
              <span className="font-medium text-[var(--fg)]">3. Borrowing or analogy: </span>
              <span className="text-[var(--fg-muted)]">{ruleOut3 ?? "—"}</span>
            </div>
          </div>
        </div>
      )}

      {affixSegs && (
        <div>
          <SectionHeading>Morpheme Pattern</SectionHeading>
          <div className="flex flex-wrap items-center gap-2 rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5">
            {patternKind && (
              <span className="rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10.5px] text-[var(--fg-muted)]">
                {patternKind}
              </span>
            )}
            <IpaText segments={affixSegs} morphemeChips />
            {affectedForms && (
              <span className="text-[11px] text-[var(--fg-muted)]">
                ({affectedForms.length} forms)
              </span>
            )}
          </div>
        </div>
      )}

      {paradigms && paradigms.length > 0 && (
        <div>
          <SectionHeading>Inflectional Paradigms ({paradigms.length})</SectionHeading>
          <div className="max-h-60 space-y-2 overflow-y-auto">
            {paradigms.slice(0, 8).map((p, idx) => {
              const po = asObj(p);
              const title = [asStr(po?.variety_id), asStr(po?.concept_id)].filter(Boolean).join(" · ") || `Table ${idx + 1}`;
              const cells = asArr(po?.cells);
              return (
                <div key={idx} className="overflow-x-auto rounded border border-[var(--border)] bg-[var(--bg)]">
                  <div className="border-b border-[var(--border)] bg-[var(--surface-subtle)] px-2 py-1 font-mono text-[10.5px] font-medium text-[var(--fg)]">
                    {title}
                  </div>
                  {cells && cells.length > 0 ? (
                    <table className="w-full border-collapse text-[11.5px]">
                      <tbody>
                        {cells.map((c, ci) => {
                          const co = asObj(c);
                          const cellId = asStr(co?.cell_id) ?? `#${ci + 1}`;
                          const segs = toSegments(co?.segments);
                          const isCit = co?.is_citation === true;
                          return (
                            <tr key={ci} className="border-b border-[var(--border)] last:border-b-0">
                              <td className="px-2 py-0.5 font-mono text-[10.5px] text-[var(--fg-muted)]">
                                {cellId}
                                {isCit && (
                                  <span className="ml-1 text-[9.5px] text-[var(--accent-focus)]">
                                    cit
                                  </span>
                                )}
                              </td>
                              <td className="px-2 py-0.5">
                                {segs ? <IpaText segments={segs} /> : formatScalar(c)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  ) : (
                    <div className="p-2">
                      <EmptyNote>No paradigm cells present.</EmptyNote>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {rationale && (
        <div>
          <SectionHeading>Rationale</SectionHeading>
          <p className="whitespace-pre-wrap text-[12px] leading-relaxed text-[var(--fg-muted)]">
            {rationale}
          </p>
        </div>
      )}

      {!hasRichContent && !rationale && <KvDetail args={args} result={result} />}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 6. KV — Generic Formatted Key-Value / Paginated Table                      */
/* -------------------------------------------------------------------------- */

const PAGE_SIZE = 15;

export function KvDetail({ args, result }: DetailPrimitiveProps) {
  const [page, setPage] = useState(0);

  // Detect primary tabular array inside result
  const tableData = useMemo(() => {
    if (Array.isArray(result) && result.length > 0 && asObj(result[0])) {
      return { label: "Rows", rows: result.map((r) => asObj(r)!) };
    }
    const resObj = asObj(result);
    if (resObj) {
      for (const key of ["entries", "rows", "items", "forms", "records", "candidates", "conflicts"]) {
        const arr = asArr(resObj[key]);
        if (arr && arr.length > 0 && asObj(arr[0])) {
          return { label: key, rows: arr.map((r) => asObj(r)!) };
        }
      }
    }
    return null;
  }, [result]);

  const scalarEntries = useMemo(() => {
    const out: [string, unknown][] = [];
    const resObj = asObj(result);
    if (resObj) {
      for (const [k, v] of Object.entries(resObj)) {
        if (tableData && k === tableData.label) continue;
        out.push([k, v]);
      }
    } else if (result !== undefined && result !== null && !Array.isArray(result)) {
      out.push(["result", result]);
    }
    if (out.length === 0 && args) {
      for (const [k, v] of Object.entries(args)) {
        out.push([k, v]);
      }
    }
    return out;
  }, [args, result, tableData]);

  const totalPages = tableData ? Math.max(1, Math.ceil(tableData.rows.length / PAGE_SIZE)) : 1;
  const safePage = Math.min(page, totalPages - 1);
  const pageRows = tableData
    ? tableData.rows.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE)
    : [];
  const columns = useMemo(() => {
    if (pageRows.length === 0) return [];
    const keySet = new Set<string>();
    for (const row of pageRows) {
      for (const k of Object.keys(row)) keySet.add(k);
    }
    return [...keySet].slice(0, 6);
  }, [pageRows]);

  if (scalarEntries.length === 0 && !tableData) {
    return <EmptyNote>No structured payload recorded.</EmptyNote>;
  }

  return (
    <div className="space-y-2.5 text-[11.5px]">
      {scalarEntries.length > 0 && (
        <dl className="grid grid-cols-[minmax(110px,34%)_1fr] gap-x-3 gap-y-1 rounded border border-[var(--border)] bg-[var(--bg)] p-2">
          {scalarEntries.slice(0, 18).map(([k, v]) => (
            <React.Fragment key={k}>
              <dt className="truncate font-mono text-[10.5px] text-[var(--fg-subtle)]" title={k}>
                {k}
              </dt>
              <dd className="break-words font-mono text-[11px] text-[var(--fg)]">
                {formatScalar(v)}
              </dd>
            </React.Fragment>
          ))}
        </dl>
      )}

      {tableData && pageRows.length > 0 && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1 text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
              <Table2 className="h-3 w-3" />
              {tableData.label} ({tableData.rows.length})
            </span>
            {totalPages > 1 && (
              <div className="inline-flex items-center gap-1 text-[10.5px] text-[var(--fg-muted)]">
                <button
                  type="button"
                  disabled={safePage === 0}
                  onClick={() => setPage((p) => Math.max(0, p - 1))}
                  className="rounded border border-[var(--border)] p-0.5 hover:bg-[var(--surface-subtle)] disabled:opacity-40"
                  aria-label="Previous page"
                >
                  <ChevronLeft className="h-3 w-3" />
                </button>
                <span className="font-mono tabular-nums">
                  {safePage + 1}/{totalPages}
                </span>
                <button
                  type="button"
                  disabled={safePage >= totalPages - 1}
                  onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                  className="rounded border border-[var(--border)] p-0.5 hover:bg-[var(--surface-subtle)] disabled:opacity-40"
                  aria-label="Next page"
                >
                  <ChevronRight className="h-3 w-3" />
                </button>
              </div>
            )}
          </div>
          <div className="overflow-x-auto rounded border border-[var(--border)] bg-[var(--bg)]">
            <table className="w-full border-collapse text-[11px]">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-left text-[10px] text-[var(--fg-subtle)]">
                  {columns.map((col) => (
                    <th key={col} className="whitespace-nowrap px-2 py-1 font-medium">
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {pageRows.map((row, rIdx) => (
                  <tr key={rIdx} className="border-b border-[var(--border)] last:border-b-0">
                    {columns.map((col) => (
                      <td
                        key={col}
                        className="max-w-[200px] truncate px-2 py-1 font-mono text-[var(--fg)]"
                        title={formatScalar(row[col])}
                      >
                        {formatScalar(row[col])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Wrapper: ToolDetailView with [Formatted | Raw JSON] + truncation notice    */
/* -------------------------------------------------------------------------- */

export interface ToolDetailViewProps {
  toolName: string;
  args?: Record<string, unknown> | null;
  result?: unknown;
  error?: Record<string, unknown> | null;
  ok?: boolean | null;
  truncated?: boolean;
  originalBytes?: number | null;
  defaultView?: "formatted" | "json";
}

function renderPrimitive(primitive: ToolPrimitive, props: DetailPrimitiveProps) {
  switch (primitive) {
    case "TPL":
      return <TplDetail {...props} />;
    case "RUL":
      return <RulDetail {...props} />;
    case "DRV":
      return <DrvDetail {...props} />;
    case "MSA":
      return <MsaDetail {...props} />;
    case "LEX":
      return <LexDetail {...props} />;
    default:
      return <KvDetail {...props} />;
  }
}

export function ToolDetailView({
  toolName,
  args,
  result,
  error,
  ok,
  truncated = false,
  originalBytes = null,
  defaultView = "formatted",
}: ToolDetailViewProps) {
  const [mode, setMode] = useState<"formatted" | "json">(defaultView);
  const spec = getToolSpec(toolName);
  const primitive: ToolPrimitive = spec?.primitive ?? "KV";

  const rawJson = useMemo(() => {
    try {
      return JSON.stringify({ arguments: args ?? null, result: result ?? null, error: error ?? null }, null, 2);
    } catch {
      return String(result ?? "");
    }
  }, [args, result, error]);

  return (
    <div className="space-y-2 border-t border-[var(--border)] bg-[var(--surface)] p-2.5">
      {/* Header bar with [Formatted | Raw JSON] toggle */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-mono text-[10.5px] text-[var(--fg-subtle)]">
          <span>{toolName}</span>
          <span className="rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1 py-px text-[9.5px]">
            {primitive}
          </span>
        </div>
        <div
          className="inline-flex overflow-hidden rounded border border-[var(--border)] bg-[var(--bg)] text-[10.5px]"
          role="group"
          aria-label="Detail view mode"
        >
          <button
            type="button"
            onClick={() => setMode("formatted")}
            aria-pressed={mode === "formatted"}
            className={`inline-flex items-center gap-1 px-2 py-0.5 transition-colors ${
              mode === "formatted"
                ? "bg-[var(--surface-subtle)] font-medium text-[var(--fg)]"
                : "text-[var(--fg-muted)] hover:text-[var(--fg)]"
            }`}
          >
            <List className="h-3 w-3" />
            Formatted
          </button>
          <button
            type="button"
            onClick={() => setMode("json")}
            aria-pressed={mode === "json"}
            className={`inline-flex items-center gap-1 border-l border-[var(--border)] px-2 py-0.5 transition-colors ${
              mode === "json"
                ? "bg-[var(--surface-subtle)] font-medium text-[var(--fg)]"
                : "text-[var(--fg-muted)] hover:text-[var(--fg)]"
            }`}
          >
            <Code2 className="h-3 w-3" />
            Raw JSON
          </button>
        </div>
      </div>

      {/* Error banner */}
      {(ok === false || error) && (
        <div className="rounded border border-[var(--error)]/40 bg-[var(--error-soft)] p-2 text-[11.5px] text-[var(--error)]">
          <div className="flex items-center gap-1.5 font-medium">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            <span>Tool Error</span>
          </div>
          {error && (
            <div className="mt-1 font-mono text-[11px] text-[var(--fg)]">
              {asStr(error.message) ?? formatScalar(error)}
            </div>
          )}
        </div>
      )}

      {/* Body */}
      {mode === "formatted" ? (
        renderPrimitive(primitive, { toolName, args, result })
      ) : (
        <pre className="ipa-msa max-h-72 overflow-auto rounded border border-[var(--border)] bg-[var(--bg)] p-2 text-[11px] leading-relaxed text-[var(--fg)]">
          {rawJson}
        </pre>
      )}

      {/* Truncation notice */}
      {truncated && (
        <div className="flex items-center gap-1.5 rounded border border-[var(--accent-attention)]/35 bg-[var(--accent-attention-soft)] px-2 py-1 text-[11px] text-[var(--accent-attention)]">
          <Info className="h-3.5 w-3.5 shrink-0" />
          <span>
            Payload truncated for stream display
            {originalBytes !== null
              ? ` (original ${(originalBytes / 1024).toFixed(1)} KB)`
              : ""}
            .
          </span>
        </div>
      )}
    </div>
  );
}
