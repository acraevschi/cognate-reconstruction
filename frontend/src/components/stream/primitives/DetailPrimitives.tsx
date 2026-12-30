/**
 * Shared Linguist-First Structural Detail Primitives (§4.3) + ToolDetailView wrapper.
 *
 * Designed for non-technical historical linguists with optional technical JSON depth:
 * - Toggle cleanly named `Summary | Technical JSON` (default `Summary`)
 * - Strict `min-w-0 max-w-full overflow-x-auto` containment & wrapping so zero text
 *   ever escapes past card borders on narrow screens
 * - Dedicated linguist-first renderers for `polarize` (candidate proto-segment table)
 *   and `test_clade_consistency` (plain-English metrics + expandable synapomorphies,
 *   conflicts, and alternative groupings)
 * - Humanized `snake_case` keys and structured nested badges/mini-tables in generic
 *   `KV` and `MSA` renderers (zero raw JSON string dumps or mid-word truncated labels!)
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
import { getToolGuide } from "@/lib/toolGuide";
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

const KEY_ACRONYMS: Record<string, string> = {
  id: "ID",
  ids: "IDs",
  ipa: "IPA",
  dsl: "DSL",
  msa: "MSA",
  ir: "IR",
  ned: "NED",
  rev: "Revision",
  pct: "%",
};

/**
 * Convert technical `snake_case` or `camelCase` keys into clean, readable English labels.
 */
export function humanizeKey(rawKey: string): string {
  const spaced = rawKey
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/[_-]+/g, " ")
    .trim();
  if (!spaced) return rawKey;
  const words = spaced.split(/\s+/).map((w, idx) => {
    const low = w.toLowerCase();
    if (KEY_ACRONYMS[low]) return KEY_ACRONYMS[low];
    if (idx === 0) return low.charAt(0).toUpperCase() + low.slice(1);
    return low;
  });
  return words.join(" ");
}

function formatScalarText(val: unknown): string {
  if (val === null || val === undefined) return "—";
  if (typeof val === "boolean") return val ? "Yes" : "No";
  if (typeof val === "number") return Number.isInteger(val) ? String(val) : val.toFixed(3);
  if (typeof val === "string") return val;
  if (Array.isArray(val)) {
    if (val.length === 0) return "None";
    if (val.every((x) => typeof x !== "object" || x === null)) {
      return val.map((x) => (x === null ? "∅" : String(x))).join(", ");
    }
    return `${val.length} ${val.length === 1 ? "entry" : "entries"}`;
  }
  const obj = asObj(val);
  if (obj) {
    const keys = Object.keys(obj);
    if (keys.length === 0) return "None";
    return keys
      .slice(0, 4)
      .map((k) => `${humanizeKey(k)}: ${formatScalarText(obj[k])}`)
      .join(" · ");
  }
  return String(val);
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

/**
 * Structured, overflow-safe value renderer for arbitrary nested objects & arrays
 * (never dumps raw single-line JSON strings or overflows card borders).
 */
function StructuredValue({
  value,
  depth = 0,
}: {
  value: unknown;
  depth?: number;
}) {
  const [expandedList, setExpandedList] = useState(false);

  if (value === null || value === undefined) {
    return <span className="text-[var(--fg-subtle)]">—</span>;
  }
  if (typeof value === "boolean") {
    return (
      <span
        className={`inline-block rounded px-1.5 py-px text-[10.5px] font-medium ${
          value
            ? "bg-[var(--accent-focus-soft)] text-[var(--accent-focus)]"
            : "bg-[var(--surface-subtle)] text-[var(--fg-muted)]"
        }`}
      >
        {value ? "Yes" : "No"}
      </span>
    );
  }
  if (typeof value === "number") {
    return (
      <span className="font-mono tabular-nums text-[var(--fg)]">
        {Number.isInteger(value) ? String(value) : value.toFixed(3)}
      </span>
    );
  }
  if (typeof value === "string") {
    return <span className="break-words text-[var(--fg)]">{value}</span>;
  }

  if (Array.isArray(value)) {
    if (value.length === 0) {
      return <span className="text-[var(--fg-subtle)]">None</span>;
    }

    const allPrimitives = value.every(
      (item) => item === null || item === undefined || typeof item !== "object",
    );
    if (allPrimitives) {
      const limit = expandedList ? value.length : 12;
      const visible = value.slice(0, limit);
      const remaining = value.length - visible.length;
      return (
        <div className="flex min-w-0 flex-wrap items-center gap-1">
          {visible.map((item, idx) => (
            <span
              key={idx}
              className="max-w-full break-words rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-px font-mono text-[10.5px] text-[var(--fg)]"
            >
              {item === null || item === undefined ? "∅" : String(item)}
            </span>
          ))}
          {remaining > 0 && (
            <button
              type="button"
              onClick={() => setExpandedList(true)}
              className="rounded bg-[var(--surface-subtle)] px-1.5 py-px text-[10.5px] font-medium text-[var(--accent-focus)] hover:underline"
            >
              +{remaining} more
            </button>
          )}
        </div>
      );
    }

    // Array of objects -> clean collapsible list / mini-table
    const objRows = value.map((v) => asObj(v)).filter((o): o is Record<string, unknown> => o !== null);
    if (objRows.length > 0 && depth < 2) {
      const cols = Array.from(
        new Set(objRows.slice(0, 8).flatMap((r) => Object.keys(r))),
      ).slice(0, 5);
      const limit = expandedList ? objRows.length : 6;
      return (
        <div className="min-w-0 max-w-full space-y-1">
          <details className="min-w-0 max-w-full rounded border border-[var(--border)] bg-[var(--surface)]">
            <summary className="cursor-pointer select-none px-2 py-1 text-[11px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)]">
              Inspect {objRows.length} {objRows.length === 1 ? "item" : "items"}
            </summary>
            <div className="min-w-0 max-w-full overflow-x-auto border-t border-[var(--border)]">
              <table className="w-full border-collapse text-[11px]">
                <thead>
                  <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-left text-[10px] text-[var(--fg-subtle)]">
                    {cols.map((col) => (
                      <th key={col} className="whitespace-nowrap px-2 py-1 font-medium">
                        {humanizeKey(col)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {objRows.slice(0, limit).map((row, idx) => (
                    <tr key={idx} className="border-b border-[var(--border)] last:border-b-0">
                      {cols.map((col) => (
                        <td
                          key={col}
                          className="max-w-[200px] break-words px-2 py-1 align-top text-[var(--fg)]"
                        >
                          {formatScalarText(row[col])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
              {objRows.length > limit && (
                <div className="border-t border-[var(--border)] px-2 py-1">
                  <button
                    type="button"
                    onClick={() => setExpandedList(true)}
                    className="text-[10.5px] font-medium text-[var(--accent-focus)] hover:underline"
                  >
                    Show all {objRows.length} items
                  </button>
                </div>
              )}
            </div>
          </details>
        </div>
      );
    }

    return (
      <span className="text-[var(--fg-muted)]">
        {value.length} {value.length === 1 ? "entry" : "entries"}
      </span>
    );
  }

  // Nested object
  const obj = asObj(value);
  if (obj) {
    const entries = Object.entries(obj);
    if (entries.length === 0) {
      return <span className="text-[var(--fg-subtle)]">None</span>;
    }
    if (depth >= 2) {
      return <span className="break-words text-[var(--fg-muted)]">{formatScalarText(obj)}</span>;
    }
    return (
      <div className="min-w-0 max-w-full space-y-1 rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-1.5 text-[11px]">
        {entries.slice(0, 10).map(([k, v]) => (
          <div key={k} className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-0.5">
            <span className="break-words text-[10.5px] font-medium text-[var(--fg-subtle)]">
              {humanizeKey(k)}:
            </span>
            <div className="min-w-0 flex-1 break-words">
              <StructuredValue value={v} depth={depth + 1} />
            </div>
          </div>
        ))}
        {entries.length > 10 && (
          <div className="text-[10px] text-[var(--fg-subtle)]">
            +{entries.length - 10} more fields
          </div>
        )}
      </div>
    );
  }

  return <span className="break-words">{String(value)}</span>;
}

/* -------------------------------------------------------------------------- */
/* Dedicated Linguist-First Renderer A: `polarize`                            */
/* -------------------------------------------------------------------------- */

function naturalnessCue(logPrior: number): string {
  if (logPrior >= -0.6) return "Very natural";
  if (logPrior >= -1.8) return "Plausible";
  if (logPrior >= -3.5) return "Moderate cost";
  return "Costly change";
}

export function PolarizeDetail({ args, result }: DetailPrimitiveProps) {
  const res = asObj(result);
  const a = args ?? {};

  if (!res) {
    return <KvDetail args={args} result={result} />;
  }

  const nodeId = asStr(res.node_id) ?? asStr(a.node_id);
  const patternId = asStr(res.pattern_id) ?? asStr(a.pattern_id) ?? asStr(res.set_id);
  const reflexes = asArr(res.reflexes ?? res.correspondence ?? a.correspondence);
  const outgroups = asArr(res.outgroup_node_ids);
  const matchedConcepts = asArr(res.matched_concept_ids);
  const note = asStr(res.note);
  const irSignals = asArr(res.internal_reconstruction_signals);
  const rawCandidates = asArr(res.candidates);
  const legacyNodes = asArr(res.nodes);

  // Normalize candidates from WorkspacePolarizeResult OR legacy PolarizeResult
  const normalizedCandidates = useMemo(() => {
    if (!rawCandidates) return [];
    return rawCandidates
      .map((item) => {
        const obj = asObj(item);
        if (!obj) return null;
        const segment =
          asStr(obj.candidate_segment) ?? asStr(obj.segment) ?? asStr(obj.proto_segment);
        if (!segment) return null;

        // WorkspacePolarizeResult shape
        if ("outgroup_attestation_count" in obj || "outgroup_branch_fraction" in obj) {
          const count = asNum(obj.outgroup_attestation_count) ?? 0;
          const frac = asNum(obj.outgroup_branch_fraction) ?? 0;
          const nat = asNum(obj.naturalness_log_prior);
          const combined = asNum(obj.combined_score);
          const irSupported = obj.paradigm_ir_supported === true;
          return {
            segment,
            attestationCount: count,
            outgroupSharePct: Math.round(Math.max(0, Math.min(1, frac)) * 100),
            naturalnessLogPrior: nat,
            combinedScore: combined,
            paradigmIrSupported: irSupported,
            observedNodeIds: [] as string[],
            reconstructedNodeIds: [] as string[],
          };
        }

        // Legacy PolarizeResult shape
        const obs = (asArr(obj.observed_node_ids) ?? []).map(String);
        const rec = (asArr(obj.reconstructed_node_ids) ?? []).map(String);
        const totalOutside = Math.max(1, legacyNodes?.length ?? obs.length + rec.length);
        const count = obs.length + rec.length;
        return {
          segment,
          attestationCount: count,
          outgroupSharePct: Math.round((count / totalOutside) * 100),
          naturalnessLogPrior: null,
          combinedScore: null,
          paradigmIrSupported: false,
          observedNodeIds: obs,
          reconstructedNodeIds: rec,
        };
      })
      .filter((c): c is NonNullable<typeof c> => c !== null);
  }, [rawCandidates, legacyNodes]);

  return (
    <div className="min-w-0 max-w-full space-y-3 text-[12px]" data-detail-kind="polarize">
      {/* Scope header pills */}
      <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
        {nodeId && (
          <span className="rounded border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono font-medium text-[var(--fg)]">
            {nodeId}
          </span>
        )}
        {patternId && (
          <span className="rounded border border-[var(--border)] bg-[var(--bg)] px-1.5 py-0.5 font-mono text-[var(--fg-muted)]">
            {patternId}
          </span>
        )}
        {reflexes && reflexes.length > 0 && (
          <span className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-0.5 text-[var(--fg)]">
            <span className="text-[10.5px] text-[var(--fg-subtle)]">Reflexes:</span>
            <span className="ipa-form">
              {reflexes.map((r) => (r === null || r === undefined ? "∅" : String(r))).join(" / ")}
            </span>
          </span>
        )}
        {outgroups && outgroups.length > 0 && (
          <span className="text-[10.5px] text-[var(--fg-subtle)]">
            {outgroups.length} outgroup {outgroups.length === 1 ? "witness" : "witnesses"}
          </span>
        )}
      </div>

      {/* Candidate proto-segments table (horizontally scrollable, ZERO raw JSON strings!) */}
      {normalizedCandidates.length > 0 ? (
        <div className="min-w-0 max-w-full">
          <SectionHeading>
            Candidate Proto-Segments ({normalizedCandidates.length})
          </SectionHeading>
          <div className="min-w-0 max-w-full overflow-x-auto rounded border border-[var(--border)] bg-[var(--bg)]">
            <table className="w-full min-w-[420px] border-collapse text-[11.5px]">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-left text-[10.5px] text-[var(--fg-subtle)]">
                  <th className="whitespace-nowrap px-2.5 py-1.5 font-medium">Candidate</th>
                  <th className="whitespace-nowrap px-2 py-1.5 text-right font-medium">
                    Outgroup attestations
                  </th>
                  <th className="whitespace-nowrap px-2 py-1.5 font-medium">
                    Outgroup share
                  </th>
                  <th className="whitespace-nowrap px-2.5 py-1.5 font-medium">
                    Directionality &amp; support
                  </th>
                </tr>
              </thead>
              <tbody>
                {normalizedCandidates.map((cand, idx) => {
                  const isTop = idx === 0;
                  return (
                    <tr
                      key={`${cand.segment}-${idx}`}
                      className={`border-b border-[var(--border)] last:border-b-0 ${
                        isTop ? "bg-[var(--accent-focus-soft)]/35" : ""
                      }`}
                    >
                      <td className="whitespace-nowrap px-2.5 py-1.5">
                        <div className="inline-flex items-center gap-1.5">
                          <IpaText
                            text={cand.segment}
                            proto
                            className="text-[13px] font-semibold text-[var(--fg)]"
                          />
                          {isTop && (
                            <span className="rounded-full bg-[var(--accent-focus-soft)] px-1.5 py-px text-[9.5px] font-semibold text-[var(--accent-focus)]">
                              Top
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="whitespace-nowrap px-2 py-1.5 text-right font-mono tabular-nums text-[var(--fg)]">
                        {cand.attestationCount}
                      </td>
                      <td className="whitespace-nowrap px-2 py-1.5">
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 w-14 overflow-hidden rounded-full bg-[var(--surface-subtle)]">
                            <div
                              className="h-full rounded-full"
                              style={{
                                width: `${cand.outgroupSharePct}%`,
                                backgroundColor:
                                  cand.outgroupSharePct >= 50
                                    ? "var(--accent-focus)"
                                    : "var(--fg-subtle)",
                              }}
                            />
                          </div>
                          <span className="font-mono text-[11px] tabular-nums text-[var(--fg-muted)]">
                            {cand.outgroupSharePct}%
                          </span>
                        </div>
                      </td>
                      <td className="px-2.5 py-1.5 text-[11px] text-[var(--fg-muted)]">
                        <div className="flex flex-wrap items-center gap-1.5">
                          {cand.naturalnessLogPrior !== null && (
                            <span
                              className="rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-px text-[10.5px] text-[var(--fg)]"
                              title={`Directional naturalness log-prior: ${cand.naturalnessLogPrior.toFixed(2)}`}
                            >
                              {naturalnessCue(cand.naturalnessLogPrior)} (
                              <span className="font-mono tabular-nums">
                                {cand.naturalnessLogPrior.toFixed(2)}
                              </span>
                              )
                            </span>
                          )}
                          {cand.paradigmIrSupported && (
                            <span className="rounded bg-[var(--accent-focus-soft)] px-1.5 py-px text-[10px] font-semibold text-[var(--accent-focus)]">
                              Paradigm IR ✓
                            </span>
                          )}
                          {cand.combinedScore !== null && (
                            <span className="font-mono text-[10.5px] tabular-nums text-[var(--fg-subtle)]">
                              score {cand.combinedScore >= 0 ? "+" : ""}
                              {cand.combinedScore.toFixed(2)}
                            </span>
                          )}
                          {cand.observedNodeIds.length > 0 && (
                            <span className="text-[10.5px]">
                              Observed in {cand.observedNodeIds.join(", ")}
                            </span>
                          )}
                          {cand.reconstructedNodeIds.length > 0 && (
                            <span className="text-[10.5px]">
                              Reconstructed in {cand.reconstructedNodeIds.join(", ")}
                            </span>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <EmptyNote>No competing candidate proto-segments were returned.</EmptyNote>
      )}

      {/* Optional Paradigm Internal Reconstruction signals */}
      {irSignals && irSignals.length > 0 && (
        <div className="rounded border border-[var(--accent-focus)]/35 bg-[var(--accent-focus-soft)]/50 p-2 text-[11.5px]">
          <SectionHeading>Paradigm Alternation Signals ({irSignals.length})</SectionHeading>
          <ul className="list-disc space-y-0.5 pl-4 text-[var(--fg)]">
            {irSignals.slice(0, 6).map((sig, idx) => (
              <li key={idx} className="break-words">
                {formatScalarText(sig)}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Linguist Note */}
      {note && (
        <p className="break-words rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-2 text-[11.5px] leading-relaxed text-[var(--fg-muted)]">
          {note}
        </p>
      )}

      {/* Matched example concepts */}
      {matchedConcepts && matchedConcepts.length > 0 && (
        <div className="min-w-0">
          <SectionHeading>Matched Concepts ({matchedConcepts.length})</SectionHeading>
          <StructuredValue value={matchedConcepts} />
        </div>
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Dedicated Linguist-First Renderer B: `test_clade_consistency`              */
/* -------------------------------------------------------------------------- */

function formatReflexGroup(val: unknown): string {
  const arr = asArr(val);
  if (!arr || arr.length === 0) return "—";
  return arr.map((x) => (x === null || x === undefined ? "∅" : String(x))).join(" / ");
}

export function CladeConsistencyDetail({ args, result }: DetailPrimitiveProps) {
  const res = asObj(result);
  const a = args ?? {};

  if (!res) {
    return <KvDetail args={args} result={result} />;
  }

  const nodeId = asStr(res.node_id) ?? asStr(a.node_id) ?? "Clade";
  const memberLeaves = (asArr(res.member_leaves) ?? []).map(String);
  const outgroupLeaves = (asArr(res.outgroup_leaves) ?? []).map(String);
  const synapomorphies = (asArr(res.consistent_synapomorphies) ?? [])
    .map((x) => asObj(x))
    .filter((x): x is Record<string, unknown> => x !== null);
  const conflicts = (asArr(res.cross_branch_conflicts) ?? [])
    .map((x) => asObj(x))
    .filter((x): x is Record<string, unknown> => x !== null);
  const totalConflictPatterns =
    asNum(res.total_cross_branch_conflict_patterns) ?? conflicts.length;
  const consistentWitnessTotal = asNum(res.consistent_witness_total) ?? 0;
  const conflictingWitnessTotal = asNum(res.conflicting_witness_total) ?? 0;
  const consistentWeighted = asNum(res.consistent_weighted_score);
  const netWeighted = asNum(res.net_weighted_score);
  const chronViolations = asArr(res.chronology_prefix_violations) ?? [];
  const alternatives = (asArr(res.alternative_clade_suggestions) ?? [])
    .map((x) => asObj(x))
    .filter((x): x is Record<string, unknown> => x !== null);

  return (
    <div
      className="min-w-0 max-w-full space-y-3 text-[12px]"
      data-detail-kind="test_clade_consistency"
    >
      {/* Scope badge */}
      <div className="flex flex-wrap items-center gap-2 text-[11px]">
        <span className="rounded border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-2 py-0.5 font-mono font-semibold text-[var(--fg)]">
          {nodeId === "Root" ? "Whole-Tree Consistency Audit" : `Clade ${nodeId}`}
        </span>
        {memberLeaves.length > 0 && (
          <span className="text-[var(--fg-muted)]">
            {memberLeaves.length} member {memberLeaves.length === 1 ? "language" : "languages"}
            {outgroupLeaves.length > 0 ? ` · ${outgroupLeaves.length} outside` : ""}
          </span>
        )}
      </div>

      {/* 4 Plain-English Linguistic Summary Metrics */}
      <div className="grid grid-cols-2 gap-2">
        <div className="min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-2">
          <div className="break-words text-[10.5px] text-[var(--fg-muted)]">
            Shared innovations supporting clade
          </div>
          <div className="mt-0.5 flex items-baseline gap-1.5 font-mono tabular-nums">
            <span className="text-[15px] font-semibold text-[var(--accent-focus)]">
              {synapomorphies.length}
            </span>
            {consistentWeighted !== null && (
              <span className="text-[10.5px] text-[var(--fg-subtle)]">
                (score {consistentWeighted.toFixed(1)})
              </span>
            )}
          </div>
        </div>

        <div className="min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-2">
          <div className="break-words text-[10.5px] text-[var(--fg-muted)]">
            Cross-branch conflicts
          </div>
          <div className="mt-0.5 flex items-baseline gap-1.5 font-mono tabular-nums">
            <span
              className={`text-[15px] font-semibold ${
                totalConflictPatterns > 0
                  ? "text-[var(--accent-attention)]"
                  : "text-[var(--accent-focus)]"
              }`}
            >
              {totalConflictPatterns}
            </span>
            {conflictingWitnessTotal > 0 && (
              <span className="text-[10.5px] text-[var(--fg-subtle)]">
                ({conflictingWitnessTotal} words)
              </span>
            )}
          </div>
        </div>

        <div className="min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-2">
          <div className="break-words text-[10.5px] text-[var(--fg-muted)]">
            Supporting witnesses
          </div>
          <div className="mt-0.5 font-mono text-[15px] font-semibold tabular-nums text-[var(--fg)]">
            {consistentWitnessTotal}
          </div>
        </div>

        <div className="min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-2">
          <div className="break-words text-[10.5px] text-[var(--fg-muted)]">
            Net support
          </div>
          <div
            className={`mt-0.5 font-mono text-[15px] font-semibold tabular-nums ${
              netWeighted !== null && netWeighted > 0
                ? "text-[var(--accent-focus)]"
                : netWeighted !== null && netWeighted < 0
                  ? "text-[var(--error)]"
                  : "text-[var(--fg)]"
            }`}
          >
            {netWeighted !== null
              ? `${netWeighted >= 0 ? "+" : ""}${netWeighted.toFixed(1)}`
              : "—"}
          </div>
        </div>
      </div>

      {/* Expandable 1: Shared Innovations (Synapomorphies) */}
      {synapomorphies.length > 0 && (
        <details className="min-w-0 max-w-full rounded border border-[var(--border)] bg-[var(--bg)]">
          <summary className="cursor-pointer select-none px-2.5 py-1.5 text-[11.5px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]/50">
            Shared innovations supporting clade ({synapomorphies.length})
          </summary>
          <div className="max-h-64 divide-y divide-[var(--border)]/70 overflow-y-auto border-t border-[var(--border)]">
            {synapomorphies.slice(0, 30).map((syn, idx) => {
              const pid = asStr(syn.pattern_id) ?? `#${idx + 1}`;
              const cid = asStr(syn.clade_id);
              const support = asNum(syn.support);
              const inRef = formatReflexGroup(syn.ingroup_reflexes);
              const outRef = formatReflexGroup(syn.outgroup_reflexes);
              const ctx = asStr(syn.dominant_context);
              const examples = (asArr(syn.example_concepts) ?? []).map(String);
              return (
                <div key={`${pid}-${idx}`} className="min-w-0 space-y-1 px-2.5 py-2 text-[11.5px]">
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="rounded bg-[var(--accent-focus-soft)] px-1.5 py-px font-mono text-[10.5px] font-semibold text-[var(--accent-focus)]">
                        {pid}
                      </span>
                      {cid && (
                        <span className="font-mono text-[10.5px] text-[var(--fg-muted)]">
                          {cid}
                        </span>
                      )}
                      <span className="ipa-form text-[var(--fg)]">
                        ingroup <strong>{inRef}</strong> vs. outgroup <strong>{outRef}</strong>
                      </span>
                    </div>
                    {support !== null && (
                      <span className="font-mono text-[10.5px] tabular-nums text-[var(--fg-subtle)]">
                        {support} {support === 1 ? "word" : "words"}
                      </span>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5 text-[10.5px] text-[var(--fg-muted)]">
                    {ctx && ctx !== "anywhere" && <span>Context: {ctx}</span>}
                    {syn.is_merger_participant === true && (
                      <span className="rounded bg-[var(--accent-focus-soft)] px-1.5 py-px text-[10px] text-[var(--accent-focus)]">
                        merger
                      </span>
                    )}
                    {syn.is_conditioned_homoplasy_prone === true && (
                      <span className="rounded bg-[var(--accent-attention-soft)] px-1.5 py-px text-[10px] text-[var(--accent-attention)]">
                        parallel-change prone
                      </span>
                    )}
                    {examples.length > 0 && (
                      <span className="break-words text-[var(--fg-subtle)]">
                        Examples: {examples.slice(0, 5).join(", ")}
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
            {synapomorphies.length > 30 && (
              <div className="px-2.5 py-1.5 text-[10.5px] text-[var(--fg-subtle)]">
                Showing top 30 of {synapomorphies.length} shared innovations.
              </div>
            )}
          </div>
        </details>
      )}

      {/* Expandable 2: Cross-Branch Conflicts */}
      {conflicts.length > 0 && (
        <details className="min-w-0 max-w-full rounded border border-[var(--accent-attention)]/40 bg-[var(--bg)]">
          <summary className="cursor-pointer select-none px-2.5 py-1.5 text-[11.5px] font-medium text-[var(--accent-attention)] hover:bg-[var(--accent-attention-soft)]/30">
            Cross-branch conflicts ({totalConflictPatterns})
          </summary>
          <div className="max-h-64 divide-y divide-[var(--border)]/70 overflow-y-auto border-t border-[var(--border)]">
            {conflicts.map((conf, idx) => {
              const pid = asStr(conf.pattern_id) ?? `#${idx + 1}`;
              const cid = asStr(conf.clade_id);
              const support = asNum(conf.support);
              const crossingState = asStr(conf.crossing_state);
              const crossingTaxa = (asArr(conf.crossing_taxa) ?? []).map(String);
              const sharedStates = (asArr(conf.shared_conflict_states) ?? []).map(String);
              const examples = (asArr(conf.example_concepts) ?? []).map(String);
              return (
                <div key={`${pid}-${idx}`} className="min-w-0 space-y-1 px-2.5 py-2 text-[11.5px]">
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="rounded bg-[var(--accent-attention-soft)] px-1.5 py-px font-mono text-[10.5px] font-semibold text-[var(--accent-attention)]">
                        {pid}
                      </span>
                      {cid && (
                        <span className="font-mono text-[10.5px] text-[var(--fg-muted)]">
                          {cid}
                        </span>
                      )}
                      {crossingState && (
                        <span className="ipa-form text-[var(--fg)]">
                          shared sound <strong>{crossingState}</strong> across{" "}
                          <span className="font-mono text-[11px]">{crossingTaxa.join(", ")}</span>
                        </span>
                      )}
                    </div>
                    {support !== null && (
                      <span className="font-mono text-[10.5px] tabular-nums text-[var(--fg-subtle)]">
                        {support} {support === 1 ? "word" : "words"}
                      </span>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-[10.5px] text-[var(--fg-muted)]">
                    {sharedStates.length > 0 && (
                      <span>Competing sounds: {sharedStates.join(" / ")}</span>
                    )}
                    {examples.length > 0 && (
                      <span className="break-words text-[var(--fg-subtle)]">
                        Examples: {examples.slice(0, 5).join(", ")}
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </details>
      )}

      {/* Expandable 3: Alternative Groupings */}
      {alternatives.length > 0 && (
        <details
          open={synapomorphies.length === 0}
          className="min-w-0 max-w-full rounded border border-[var(--border)] bg-[var(--bg)]"
        >
          <summary className="cursor-pointer select-none px-2.5 py-1.5 text-[11.5px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]/50">
            Alternative groupings suggested ({alternatives.length})
          </summary>
          <div className="divide-y divide-[var(--border)]/70 border-t border-[var(--border)]">
            {alternatives.map((alt, idx) => {
              const part = asArr(alt.partition);
              const sideA = part && Array.isArray(part[0]) ? part[0].map(String) : [];
              const sideB = part && Array.isArray(part[1]) ? part[1].map(String) : [];
              const summary = asStr(alt.summary);
              const score = asNum(alt.net_weighted_score) ?? asNum(alt.weighted_specificity_score);
              return (
                <div key={idx} className="min-w-0 space-y-1 px-2.5 py-2 text-[11.5px]">
                  {sideA.length > 0 && sideB.length > 0 && (
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <span className="break-words font-mono text-[11px] font-medium text-[var(--fg)]">
                        ({sideA.join(", ")}) vs. ({sideB.join(", ")})
                      </span>
                      {score !== null && (
                        <span className="rounded bg-[var(--accent-focus-soft)] px-1.5 py-px font-mono text-[10.5px] font-semibold tabular-nums text-[var(--accent-focus)]">
                          {score >= 0 ? "+" : ""}
                          {score.toFixed(1)}
                        </span>
                      )}
                    </div>
                  )}
                  {summary && (
                    <p className="break-words text-[11px] leading-relaxed text-[var(--fg-muted)]">
                      {summary}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        </details>
      )}

      {/* Expandable 4: Chronology Prefix Violations */}
      {chronViolations.length > 0 && (
        <details className="min-w-0 max-w-full rounded border border-[var(--error)]/40 bg-[var(--error-soft)]/35">
          <summary className="cursor-pointer select-none px-2.5 py-1.5 text-[11.5px] font-medium text-[var(--error)]">
            Chronology violations ({chronViolations.length})
          </summary>
          <ul className="list-disc space-y-1 border-t border-[var(--error)]/25 px-6 py-2 text-[11px] text-[var(--fg)]">
            {chronViolations.map((v, i) => (
              <li key={i} className="break-words">
                {formatScalarText(v)}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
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
    <div className="min-w-0 max-w-full space-y-2.5 text-[12px]">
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
        <div className="min-w-0">
          <SectionHeading>Parent / Children</SectionHeading>
          <div className="space-y-1 rounded border border-[var(--border)] bg-[var(--bg)] p-2 font-mono text-[11.5px]">
            {childrenBefore && (
              <div className="flex items-start gap-1.5 break-words text-[var(--fg-muted)]">
                <span className="select-none text-[var(--error)]">−</span>
                <span className="min-w-0 break-words">{childrenBefore.map(String).join(", ") || "∅"}</span>
              </div>
            )}
            {childrenAfter && (
              <div className="flex items-start gap-1.5 break-words text-[var(--fg)]">
                <span className="select-none text-[var(--accent-focus)]">+</span>
                <span className="min-w-0 break-words">{childrenAfter.map(String).join(", ") || "∅"}</span>
              </div>
            )}
          </div>
        </div>
      )}

      {definingRules && definingRules.length > 0 && (
        <div className="min-w-0">
          <SectionHeading>Defining Rules</SectionHeading>
          <div className="flex flex-wrap gap-1">
            {definingRules.map((r, i) => (
              <span
                key={i}
                className="ipa-dsl break-words rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[11px] text-[var(--fg)]"
              >
                {typeof r === "string" ? r : formatScalarText(r)}
              </span>
            ))}
          </div>
        </div>
      )}

      {conflictSummary && (
        <div className="rounded border border-[var(--accent-attention)]/35 bg-[var(--accent-attention-soft)] p-2 text-[11.5px] text-[var(--fg)]">
          <div className="mb-0.5 flex items-center gap-1 font-medium text-[var(--accent-attention)]">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            <span>Archived Conflict Summary</span>
          </div>
          <p className="whitespace-pre-wrap break-words text-[var(--fg-muted)]">{conflictSummary}</p>
        </div>
      )}

      {fatClades && (
        <div className="min-w-0">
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
                  <span className="break-words text-[var(--fg-muted)]">
                    {members ? `{${members.map(String).join(", ")}}` : formatScalarText(c)}
                  </span>
                </div>
              );
            })}
            {isolates && isolates.length > 0 && (
              <div className="break-words text-[11px] text-[var(--fg-muted)]">
                Isolates: <span className="font-mono">{isolates.map(String).join(", ")}</span>
              </div>
            )}
          </div>
        </div>
      )}

      {rationale && (
        <div className="min-w-0">
          <SectionHeading>Rationale</SectionHeading>
          <p className="whitespace-pre-wrap break-words text-[12px] leading-relaxed text-[var(--fg-muted)]">
            {rationale}
          </p>
        </div>
      )}

      {!nodeId &&
        !childrenBefore &&
        !childrenAfter &&
        !definingRules &&
        !conflictSummary &&
        !fatClades &&
        !rationale && <KvDetail args={args} result={result} />}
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
      dsl: asStr(obj.dsl) ?? asStr(obj.rule) ?? formatScalarText(obj),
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

  const taggedRows = useMemo(() => {
    if (beforeRules.length === 0 && afterRules.length === 0) return [];
    if (beforeRules.length === 0) {
      return afterRules.map((r) => ({ ...r, diffKind: "added" as const }));
    }
    const beforeIndex = new Map(
      beforeRules.map((r, i) => [r.ruleId !== `#${i + 1}` ? r.ruleId : r.dsl, i]),
    );
    const afterKeys = new Set(
      afterRules.map((r, i) => (r.ruleId !== `#${i + 1}` ? r.ruleId : r.dsl)),
    );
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
    <div className="min-w-0 max-w-full space-y-2.5 text-[12px]">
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
              {humanizeKey(action)}
            </span>
          )}
        </div>
      )}

      {taggedRows.length > 0 && (
        <div className="min-w-0 max-w-full overflow-x-auto rounded border border-[var(--border)] bg-[var(--bg)]">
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
                    <td className="w-10 px-1 py-1 font-mono text-[10.5px] tabular-nums text-[var(--fg-subtle)]">
                      {row.ruleId}
                    </td>
                    <td className="px-1.5 py-1">
                      <span className="ipa-dsl break-words text-[var(--fg)]">{row.dsl}</span>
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
        <div className="min-w-0 max-w-full overflow-x-auto rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5">
          <span className="ipa-dsl break-words text-[12px] text-[var(--fg)]">{singleDsl}</span>
        </div>
      )}

      {rationale && (
        <div className="min-w-0">
          <SectionHeading>Rationale</SectionHeading>
          <p className="whitespace-pre-wrap break-words text-[12px] leading-relaxed text-[var(--fg-muted)]">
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
    <div className="min-w-0 max-w-full space-y-3 text-[12px]">
      {testedDsl && (
        <div className="min-w-0 max-w-full overflow-x-auto rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1">
          <span className="text-[11px] text-[var(--fg-subtle)]">Rule: </span>
          <span className="ipa-dsl break-words text-[11.5px] text-[var(--fg)]">{testedDsl}</span>
        </div>
      )}

      {pct !== null && (
        <div className="min-w-0">
          <div className="mb-1 flex items-center justify-between gap-2 text-[11.5px]">
            <span className="font-medium text-[var(--fg)]">Exact-match derivation fit</span>
            <span className="shrink-0 font-mono tabular-nums text-[var(--fg-muted)]">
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
        <div className="min-w-0 max-w-full">
          <SectionHeading>Rule-Order Sensitivity</SectionHeading>
          <div className="min-w-0 max-w-full overflow-x-auto rounded border border-[var(--border)]">
            <table className="w-full border-collapse text-[11px]">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-left text-[var(--fg-subtle)]">
                  <th className="px-2 py-1 font-medium">Pair</th>
                  <th className="px-2 py-1 text-right font-medium">Δ Exact</th>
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
                      <td className="ipa-dsl whitespace-nowrap px-2 py-1 text-[var(--fg)]">{pair}</td>
                      <td className="whitespace-nowrap px-2 py-1 text-right font-mono tabular-nums text-[var(--fg-muted)]">
                        {delta !== null ? (delta > 0 ? `+${delta}` : String(delta)) : "—"}
                      </td>
                      <td className="break-words px-2 py-1 text-[var(--fg-muted)]">{relation}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {residuals && residuals.length > 0 && (
        <div className="min-w-0 max-w-full">
          <SectionHeading>Failing Residual Stems ({residuals.length})</SectionHeading>
          <div className="max-h-56 min-w-0 max-w-full overflow-auto rounded border border-[var(--border)]">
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

export function MsaDetail({ toolName, args, result }: DetailPrimitiveProps) {
  if (toolName === "polarize") {
    return <PolarizeDetail toolName={toolName} args={args} result={result} />;
  }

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
    <div className="min-w-0 max-w-full space-y-3 text-[12px]">
      {protoCount !== null && (
        <div className="flex items-center gap-2 rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 text-[11.5px]">
          <span className="text-[var(--fg-muted)]">Proto-lexicon coverage:</span>
          <span className="font-mono font-medium tabular-nums text-[var(--accent-focus)]">
            {totalCount !== null ? `${protoCount}/${totalCount}` : protoCount}
          </span>
        </div>
      )}

      {rebind && (
        <div className="min-w-0 max-w-full rounded border border-[var(--accent-focus)]/30 bg-[var(--accent-focus-soft)] p-2 text-[11.5px]">
          <SectionHeading>Overlay Rebind Summary</SectionHeading>
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-[var(--fg)]">
            {Object.entries(rebind).map(([k, v]) => (
              <span key={k} className="break-words">
                <span className="text-[var(--fg-muted)]">{humanizeKey(k)}: </span>
                <span className="font-mono">{formatScalarText(v)}</span>
              </span>
            ))}
          </div>
        </div>
      )}

      {correspondences && correspondences.length > 0 && (
        <div className="min-w-0 max-w-full">
          <SectionHeading>Correspondence Sets ({correspondences.length})</SectionHeading>
          <div className="max-h-56 min-w-0 max-w-full overflow-auto rounded border border-[var(--border)] bg-[var(--bg)]">
            <table className="w-full border-collapse text-[11.5px]">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-left text-[10.5px] text-[var(--fg-subtle)]">
                  <th className="px-2 py-1 font-medium">Set / Reflex</th>
                  <th className="px-2 py-1 font-medium">Class</th>
                  <th className="px-2 py-1 text-right font-medium">Support</th>
                  <th className="px-2 py-1 font-medium">Proto</th>
                </tr>
              </thead>
              <tbody>
                {correspondences.slice(0, 35).map((item, idx) => {
                  const co = asObj(item);
                  const label =
                    asStr(co?.pattern) ??
                    asStr(co?.reflexes) ??
                    (Array.isArray(co?.segments)
                      ? co.segments.map((s) => (s === null ? "∅" : String(s))).join(" / ")
                      : null) ??
                    asStr(co?.set_id) ??
                    formatScalarText(item);
                  const cls =
                    asStr(co?.class_tag) ??
                    asStr(co?.tag) ??
                    (co?.polarized === true ? "P*" : co?.unaccounted === true ? "U*" : "—");
                  const support = asNum(co?.support_count) ?? asNum(co?.support) ?? asNum(co?.count);
                  const proto = asStr(co?.proto_segment) ?? asStr(co?.proto);
                  return (
                    <tr key={idx} className="border-b border-[var(--border)] last:border-b-0">
                      <td className="ipa-msa whitespace-nowrap px-2 py-1 text-[var(--fg)]">{label}</td>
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
        <div className="min-w-0 max-w-full">
          <SectionHeading>Alignment Matrix (MSA)</SectionHeading>
          <div className="max-h-60 min-w-0 max-w-full overflow-auto rounded border border-[var(--border)] bg-[var(--bg)] p-2">
            {alignments.slice(0, 20).map((row, idx) => {
              const ro = asObj(row);
              if (!ro) {
                return (
                  <div key={idx} className="ipa-msa whitespace-pre text-[11.5px] text-[var(--fg)]">
                    {formatScalarText(row)}
                  </div>
                );
              }
              const header = asStr(ro.concept_id) ?? asStr(ro.taxon_id) ?? asStr(ro.label);
              const matrixRows = asArr(ro.rows ?? ro.alignment ?? ro.segments);
              return (
                <div
                  key={idx}
                  className="mb-2 border-b border-[var(--border)] pb-1.5 last:mb-0 last:border-b-0 last:pb-0"
                >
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
                    <div className="break-words text-[11.5px] text-[var(--fg)]">
                      <StructuredValue value={ro} />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {beam && beam.length > 0 && (
        <div className="min-w-0 max-w-full">
          <SectionHeading>Proto Beam Candidates</SectionHeading>
          <div className="space-y-1">
            {beam.slice(0, 12).map((cand, idx) => {
              if (Array.isArray(cand) && cand.length >= 2) {
                const segs = toSegments(cand[0]);
                const score = asNum(cand[1]);
                return (
                  <div
                    key={idx}
                    className="flex items-center justify-between gap-2 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[11.5px]"
                  >
                    {segs ? (
                      <IpaText segments={segs} proto />
                    ) : (
                      <span className="ipa-msa break-words">{String(cand[0])}</span>
                    )}
                    <span className="shrink-0 font-mono text-[11px] tabular-nums text-[var(--fg-muted)]">
                      {score !== null ? score.toFixed(3) : String(cand[1])}
                    </span>
                  </div>
                );
              }
              const co = asObj(cand);
              const segs = toSegments(
                co?.segments ?? co?.proto_segments ?? co?.candidate_segment ?? co?.form,
              );
              const score = asNum(co?.score) ?? asNum(co?.combined_score) ?? asNum(co?.log_prob);
              return (
                <div
                  key={idx}
                  className="flex items-center justify-between gap-2 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[11.5px]"
                >
                  {segs ? (
                    <IpaText segments={segs} proto />
                  ) : (
                    <span className="break-words text-[var(--fg)]">{formatScalarText(cand)}</span>
                  )}
                  {score !== null && (
                    <span className="shrink-0 font-mono text-[11px] tabular-nums text-[var(--fg-muted)]">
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

  const donor = asStr(a.donor) ?? asStr(res?.donor);
  const recipient = asStr(a.recipient_node_id) ?? asStr(res?.recipient_node_id) ?? asStr(a.taxon_id);
  const status = asStr(a.status) ?? asStr(res?.status);
  const afterRule = asStr(a.after_rule) ?? asStr(res?.after_rule);
  const beforeRule = asStr(a.before_rule) ?? asStr(res?.before_rule);
  const stratum = asStr(a.stratum_label) ?? asStr(res?.stratum_label);

  const origSegs = toSegments(res?.original_segments ?? a.original_segments);
  const emendedSegs = toSegments(a.emended_segments ?? res?.emended_segments ?? a.revised_segments);
  const ruleOut1 =
    asStr(a.ruling_out_untouched_retention) ?? asStr(res?.ruling_out_untouched_retention);
  const ruleOut2 =
    asStr(a.ruling_out_unrecognized_conditioning) ??
    asStr(res?.ruling_out_unrecognized_conditioning);
  const ruleOut3 =
    asStr(a.ruling_out_borrowing_or_analogy) ?? asStr(res?.ruling_out_borrowing_or_analogy);

  const affixSegs = toSegments(a.affix_segments ?? res?.affix_segments);
  const patternKind = asStr(a.pattern_kind) ?? asStr(res?.pattern_kind);
  const affectedForms = asArr(res?.affected_form_ids ?? res?.affected_forms);

  const paradigms = asArr(res?.paradigms ?? res?.tables);
  const rationale = asStr(a.rationale) ?? asStr(res?.rationale);
  const hasRichContent = Boolean(
    donor || origSegs || emendedSegs || affixSegs || paradigms || ruleOut1 || ruleOut2 || ruleOut3,
  );

  return (
    <div className="min-w-0 max-w-full space-y-2.5 text-[12px]">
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
                <span>{donor === "?" ? "external / unknown" : donor}</span>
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
            <div className="mt-1.5 flex flex-wrap gap-3 text-[11px] text-[var(--fg-muted)]">
              <span>
                After rule: <code className="font-mono text-[var(--fg)]">{afterRule ?? "branch start"}</code>
              </span>
              <span>
                Before rule: <code className="font-mono text-[var(--fg)]">{beforeRule ?? "branch end"}</code>
              </span>
            </div>
          )}
        </div>
      )}

      {(origSegs || emendedSegs) && (
        <div className="min-w-0">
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
        <div className="min-w-0 space-y-1.5">
          <SectionHeading>Ruling-Out Justifications</SectionHeading>
          <div className="space-y-1 rounded border border-[var(--border)] bg-[var(--bg)] p-2 text-[11.5px]">
            <div className="break-words">
              <span className="font-medium text-[var(--fg)]">1. Untouched retention: </span>
              <span className="text-[var(--fg-muted)]">{ruleOut1 ?? "—"}</span>
            </div>
            <div className="break-words">
              <span className="font-medium text-[var(--fg)]">2. Unrecognized conditioning: </span>
              <span className="text-[var(--fg-muted)]">{ruleOut2 ?? "—"}</span>
            </div>
            <div className="break-words">
              <span className="font-medium text-[var(--fg)]">3. Borrowing or analogy: </span>
              <span className="text-[var(--fg-muted)]">{ruleOut3 ?? "—"}</span>
            </div>
          </div>
        </div>
      )}

      {affixSegs && (
        <div className="min-w-0">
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
        <div className="min-w-0 max-w-full">
          <SectionHeading>Inflectional Paradigms ({paradigms.length})</SectionHeading>
          <div className="max-h-60 space-y-2 overflow-y-auto">
            {paradigms.slice(0, 8).map((p, idx) => {
              const po = asObj(p);
              const title =
                [asStr(po?.variety_id), asStr(po?.concept_id)].filter(Boolean).join(" · ") ||
                `Table ${idx + 1}`;
              const cells = asArr(po?.cells);
              return (
                <div
                  key={idx}
                  className="min-w-0 max-w-full overflow-x-auto rounded border border-[var(--border)] bg-[var(--bg)]"
                >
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
                                {segs ? <IpaText segments={segs} /> : formatScalarText(c)}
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
        <div className="min-w-0">
          <SectionHeading>Rationale</SectionHeading>
          <p className="whitespace-pre-wrap break-words text-[12px] leading-relaxed text-[var(--fg-muted)]">
            {rationale}
          </p>
        </div>
      )}

      {!hasRichContent && !rationale && <KvDetail args={args} result={result} />}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 6. KV — Generic Linguist-Friendly Key-Value / Paginated Table              */
/* -------------------------------------------------------------------------- */

const PAGE_SIZE = 15;

export function KvDetail({ toolName, args, result }: DetailPrimitiveProps) {
  if (toolName === "test_clade_consistency") {
    return <CladeConsistencyDetail toolName={toolName} args={args} result={result} />;
  }
  if (toolName === "polarize") {
    return <PolarizeDetail toolName={toolName} args={args} result={result} />;
  }

  const [page, setPage] = useState(0);

  // Detect primary tabular array inside result
  const tableData = useMemo(() => {
    if (Array.isArray(result) && result.length > 0 && asObj(result[0])) {
      return { label: "Rows", rows: result.map((r) => asObj(r)!) };
    }
    const resObj = asObj(result);
    if (resObj) {
      for (const key of [
        "entries",
        "rows",
        "items",
        "forms",
        "records",
        "candidates",
        "ranked_candidates",
        "conflicts",
      ]) {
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
    <div className="min-w-0 max-w-full space-y-2.5 text-[11.5px]">
      {scalarEntries.length > 0 && (
        <dl className="min-w-0 max-w-full divide-y divide-[var(--border)]/50 rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1">
          {scalarEntries.slice(0, 20).map(([k, v]) => (
            <div
              key={k}
              className="grid min-w-0 grid-cols-1 gap-x-3 gap-y-0.5 py-1.5 sm:grid-cols-[minmax(120px,36%)_minmax(0,1fr)]"
            >
              <dt
                className="min-w-0 break-words text-[11px] font-medium text-[var(--fg-muted)]"
                title={k}
              >
                {humanizeKey(k)}
              </dt>
              <dd className="min-w-0 break-words text-[11.5px] text-[var(--fg)]">
                <StructuredValue value={v} />
              </dd>
            </div>
          ))}
        </dl>
      )}

      {tableData && pageRows.length > 0 && (
        <div className="min-w-0 max-w-full space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1 text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
              <Table2 className="h-3 w-3 shrink-0" />
              {humanizeKey(tableData.label)} ({tableData.rows.length})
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
          <div className="min-w-0 max-w-full overflow-x-auto rounded border border-[var(--border)] bg-[var(--bg)]">
            <table className="w-full border-collapse text-[11px]">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-left text-[10px] text-[var(--fg-subtle)]">
                  {columns.map((col) => (
                    <th key={col} className="whitespace-nowrap px-2 py-1 font-medium">
                      {humanizeKey(col)}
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
                        className="max-w-[220px] break-words px-2 py-1 align-top text-[var(--fg)]"
                      >
                        {formatScalarText(row[col])}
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
/* Wrapper: ToolDetailView with [Summary | Technical JSON] + overflow guards  */
/* -------------------------------------------------------------------------- */

export interface ToolDetailViewProps {
  toolName: string;
  args?: Record<string, unknown> | null;
  result?: unknown;
  error?: Record<string, unknown> | null;
  ok?: boolean | null;
  truncated?: boolean;
  originalBytes?: number | null;
  defaultView?: "summary" | "formatted" | "json";
}

function renderPrimitive(primitive: ToolPrimitive, props: DetailPrimitiveProps) {
  if (props.toolName === "polarize") {
    return <PolarizeDetail {...props} />;
  }
  if (props.toolName === "test_clade_consistency") {
    return <CladeConsistencyDetail {...props} />;
  }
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
  defaultView = "summary",
}: ToolDetailViewProps) {
  const [mode, setMode] = useState<"summary" | "json">(
    defaultView === "json" ? "json" : "summary",
  );
  const spec = getToolSpec(toolName);
  const guide = getToolGuide(toolName);
  const primitive: ToolPrimitive = spec?.primitive ?? "KV";

  const rawJson = useMemo(() => {
    try {
      return JSON.stringify(
        { arguments: args ?? null, result: result ?? null, error: error ?? null },
        null,
        2,
      );
    } catch {
      return String(result ?? "");
    }
  }, [args, result, error]);

  return (
    <div className="min-w-0 max-w-full space-y-2 overflow-hidden border-t border-[var(--border)] bg-[var(--surface)] p-2.5">
      {/* Header bar with Friendly Title + [Summary | Technical JSON] toggle */}
      <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 flex-wrap items-center gap-1.5 text-[11px] text-[var(--fg-subtle)]">
          <span className="truncate font-medium text-[var(--fg)]">
            {guide?.title ?? humanizeKey(toolName)}
          </span>
          <code className="rounded bg-[var(--surface-subtle)] px-1 py-px font-mono text-[10px] text-[var(--fg-subtle)]">
            {toolName}
          </code>
        </div>
        <div
          className="inline-flex shrink-0 overflow-hidden rounded border border-[var(--border)] bg-[var(--bg)] text-[10.5px]"
          role="group"
          aria-label="Detail view mode"
        >
          <button
            type="button"
            onClick={() => setMode("summary")}
            aria-pressed={mode === "summary"}
            className={`inline-flex items-center gap-1 px-2 py-0.5 transition-colors ${
              mode === "summary"
                ? "bg-[var(--surface-subtle)] font-medium text-[var(--fg)]"
                : "text-[var(--fg-muted)] hover:text-[var(--fg)]"
            }`}
          >
            <List className="h-3 w-3" />
            Summary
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
            Technical JSON
          </button>
        </div>
      </div>

      {/* Error banner */}
      {(ok === false || error) && (
        <div className="min-w-0 max-w-full rounded border border-[var(--error)]/40 bg-[var(--error-soft)] p-2 text-[11.5px] text-[var(--error)]">
          <div className="flex items-center gap-1.5 font-medium">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            <span>Tool Error</span>
          </div>
          {error && (
            <div className="mt-1 break-words font-mono text-[11px] text-[var(--fg)]">
              {asStr(error.message) ?? formatScalarText(error)}
            </div>
          )}
        </div>
      )}

      {/* Body */}
      {mode === "summary" ? (
        <div className="min-w-0 max-w-full overflow-x-auto">
          {renderPrimitive(primitive, { toolName, args, result })}
        </div>
      ) : (
        <pre className="ipa-msa max-h-72 max-w-full overflow-x-auto whitespace-pre-wrap break-words rounded border border-[var(--border)] bg-[var(--bg)] p-2 text-[11px] leading-relaxed text-[var(--fg)]">
          {rawJson}
        </pre>
      )}

      {/* Truncation notice */}
      {truncated && (
        <div className="flex items-center gap-1.5 rounded border border-[var(--accent-attention)]/35 bg-[var(--accent-attention-soft)] px-2 py-1 text-[11px] text-[var(--accent-attention)]">
          <Info className="h-3.5 w-3.5 shrink-0" />
          <span className="break-words">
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
