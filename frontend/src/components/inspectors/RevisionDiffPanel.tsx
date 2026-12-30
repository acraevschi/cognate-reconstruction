import React from "react";
import {
  ArrowLeftRight,
  ArrowRight,
  GitCompare,
  GitFork,
  Link2,
  Loader2,
  X,
} from "lucide-react";
import { IpaText } from "@/components/common/IpaText";
import type { RevisionDiffResponse } from "@/types/api";
import type { SelectedEntity } from "@/types/workbench";

export interface RevisionDiffPanelProps {
  diff: RevisionDiffResponse | null;
  loading?: boolean;
  availableRevs: number[];
  fromRev: number;
  toRev: number;
  onChangeRange: (fromRev: number, toRev: number) => void;
  onClose: () => void;
  onSelect?: (entity: SelectedEntity | null) => void;
}

function asString(v: unknown): string {
  if (v === null || v === undefined) return "";
  if (typeof v === "string") return v;
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  return JSON.stringify(v);
}

function extractSegments(v: unknown): string[] | null {
  if (Array.isArray(v) && v.every((item) => typeof item === "string")) {
    return v as string[];
  }
  return null;
}

function formatRuleBrief(rec: Record<string, unknown>): {
  id: string;
  dsl: string;
  meta: string;
} {
  const id = asString(rec.rule_id ?? rec.id ?? "rule");
  const dsl = asString(rec.dsl ?? rec.after_dsl ?? rec.before_dsl ?? "");
  const metaParts = [rec.operation, rec.tier, rec.status]
    .filter((p) => typeof p === "string" && p.length > 0)
    .map(String);
  return { id, dsl, meta: metaParts.join(" · ") };
}

export function RevisionDiffPanel({
  diff,
  loading = false,
  availableRevs,
  fromRev,
  toRev,
  onChangeRange,
  onClose,
  onSelect,
}: RevisionDiffPanelProps) {
  const sortedRevs = [...availableRevs].sort((a, b) => a - b);

  const selectNodeById = (nodeId: string) => {
    if (!onSelect || !nodeId) return;
    onSelect({ kind: "node", nodeId });
  };

  return (
    <aside
      aria-label="Revision Diff"
      className="flex h-full w-full flex-col border-l border-[var(--border)] bg-[var(--surface)]"
    >
      {/* Header & Revision selector */}
      <div className="flex shrink-0 flex-col gap-2 border-b border-[var(--border)] bg-[var(--surface-subtle)]/60 px-3 py-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-[12.5px] font-semibold text-[var(--fg)]">
            <GitCompare className="h-3.5 w-3.5 text-[var(--fg-muted)]" />
            <span>Revision Diff</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close diff panel"
            className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface)] hover:text-[var(--fg)]"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 text-[12px]">
          <label className="flex items-center gap-1 text-[var(--fg-muted)]">
            <span className="text-[11px]">From</span>
            <select
              value={fromRev}
              onChange={(e) => onChangeRange(Number(e.target.value), toRev)}
              className="ipa-dsl rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5 text-[11.5px] text-[var(--fg)]"
            >
              {sortedRevs.map((r) => (
                <option key={r} value={r}>
                  rev {r}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            onClick={() => onChangeRange(toRev, fromRev)}
            title="Swap from and to revisions"
            className="rounded border border-[var(--border)] bg-[var(--surface)] p-1 text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
          >
            <ArrowLeftRight className="h-3 w-3" />
          </button>
          <label className="flex items-center gap-1 text-[var(--fg-muted)]">
            <span className="text-[11px]">To</span>
            <select
              value={toRev}
              onChange={(e) => onChangeRange(fromRev, Number(e.target.value))}
              className="ipa-dsl rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5 text-[11.5px] text-[var(--fg)]"
            >
              {sortedRevs.map((r) => (
                <option key={r} value={r}>
                  rev {r}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      {/* Body */}
      <div className="min-h-0 flex-1 overflow-y-auto p-3">
        {loading ? (
          <div className="flex items-center gap-2 p-4 text-[12.5px] text-[var(--fg-muted)]">
            <Loader2 className="h-4 w-4 animate-spin" />
            Computing diff rev {fromRev} → rev {toRev}…
          </div>
        ) : !diff ? (
          <div className="rounded border border-dashed border-[var(--border)] p-4 text-[12px] text-[var(--fg-muted)]">
            Select two revisions to compare workspace changes.
          </div>
        ) : (
          <div className="flex flex-col gap-3">
            {/* Summary */}
            {diff.summary && (
              <div className="rounded-md border border-[var(--border)] bg-[var(--surface-subtle)]/50 p-2.5 text-[12px] text-[var(--fg)]">
                {diff.summary}
              </div>
            )}

            {/* Topology changes */}
            <section className="flex flex-col gap-1.5 rounded-md border border-[var(--border)] p-2.5">
              <div className="flex items-center justify-between gap-2">
                <h4 className="flex items-center gap-1.5 text-[11.5px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
                  <GitFork className="h-3.5 w-3.5" />
                  Topology Changes
                </h4>
                {diff.topology.rerooted && (
                  <span
                    className="rounded border px-1.5 py-0.5 text-[10px] font-medium"
                    style={{
                      color: "var(--accent-attention)",
                      backgroundColor: "var(--accent-attention-soft)",
                      borderColor: "color-mix(in srgb, var(--accent-attention) 35%, transparent)",
                    }}
                  >
                    rerooted
                  </span>
                )}
              </div>

              {diff.topology.added_nodes.length === 0 &&
              diff.topology.removed_nodes.length === 0 &&
              diff.topology.moved_nodes.length === 0 &&
              diff.topology.children_changed.length === 0 &&
              !diff.topology.rerooted ? (
                <div className="text-[11.5px] text-[var(--fg-muted)]">No topology changes.</div>
              ) : (
                <div className="flex flex-col gap-1.5 text-[11.5px]">
                  {diff.topology.added_nodes.length > 0 && (
                    <div>
                      <span className="font-semibold text-[var(--accent-focus)]">
                        Added nodes ({diff.topology.added_nodes.length}):
                      </span>{" "}
                      <span className="inline-flex flex-wrap gap-1">
                        {diff.topology.added_nodes.map((n, i) => {
                          const nid = asString(n.node_id ?? n.id ?? i);
                          return (
                            <button
                              key={`${nid}-${i}`}
                              type="button"
                              onClick={() => selectNodeById(nid)}
                              className="ipa-dsl rounded border px-1.5 py-0.5 text-[10.5px]"
                              style={{
                                color: "var(--accent-focus)",
                                backgroundColor: "var(--accent-focus-soft)",
                                borderColor:
                                  "color-mix(in srgb, var(--accent-focus) 30%, transparent)",
                              }}
                            >
                              +{nid}
                            </button>
                          );
                        })}
                      </span>
                    </div>
                  )}
                  {diff.topology.removed_nodes.length > 0 && (
                    <div>
                      <span className="font-semibold text-[var(--error)]">
                        Removed nodes ({diff.topology.removed_nodes.length}):
                      </span>{" "}
                      <span className="inline-flex flex-wrap gap-1">
                        {diff.topology.removed_nodes.map((n, i) => {
                          const nid = asString(n.node_id ?? n.id ?? i);
                          return (
                            <span
                              key={`${nid}-${i}`}
                              className="ipa-dsl rounded border px-1.5 py-0.5 text-[10.5px] line-through"
                              style={{
                                color: "var(--error)",
                                backgroundColor: "var(--error-soft)",
                                borderColor: "color-mix(in srgb, var(--error) 30%, transparent)",
                              }}
                            >
                              -{nid}
                            </span>
                          );
                        })}
                      </span>
                    </div>
                  )}
                  {diff.topology.moved_nodes.length > 0 && (
                    <div className="flex flex-col gap-1">
                      <span className="font-semibold text-[var(--accent-attention)]">
                        Moved nodes ({diff.topology.moved_nodes.length}):
                      </span>
                      {diff.topology.moved_nodes.map((n, i) => {
                        const nid = asString(n.node_id ?? n.id ?? i);
                        const fromP = asString(n.from_parent ?? n.before_parent ?? "?");
                        const toP = asString(n.to_parent ?? n.after_parent ?? "?");
                        return (
                          <div key={`${nid}-${i}`} className="ipa-dsl flex items-center gap-1.5 text-[11px]">
                            <button
                              type="button"
                              onClick={() => selectNodeById(nid)}
                              className="font-semibold text-[var(--fg)] hover:underline"
                            >
                              {nid}
                            </button>
                            <span className="text-[var(--fg-muted)]">{fromP}</span>
                            <ArrowRight className="h-3 w-3 text-[var(--fg-subtle)]" />
                            <span className="text-[var(--fg)]">{toP}</span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                  {diff.topology.children_changed.length > 0 && (
                    <div className="text-[11px] text-[var(--fg-muted)]">
                      Children changed:{" "}
                      {diff.topology.children_changed
                        .map((c) => asString(c.node_id ?? c.id ?? ""))
                        .filter(Boolean)
                        .join(", ")}
                    </div>
                  )}
                </div>
              )}
            </section>

            {/* Branch rule diffs */}
            <section className="flex flex-col gap-2 rounded-md border border-[var(--border)] p-2.5">
              <h4 className="text-[11.5px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
                Branch Rule Diffs ({diff.branch_rules.length})
              </h4>
              {diff.branch_rules.length === 0 ? (
                <div className="text-[11.5px] text-[var(--fg-muted)]">No branch rule changes.</div>
              ) : (
                diff.branch_rules.map((br) => (
                  <div
                    key={br.edge_key}
                    className="flex flex-col gap-1.5 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/40 p-2 text-[11.5px]"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="ipa-dsl font-semibold text-[var(--fg)]">{br.edge_key}</span>
                      {br.reordered && (
                        <span
                          className="rounded border px-1.5 py-0.5 text-[10px] font-medium"
                          style={{
                            color: "var(--accent-attention)",
                            backgroundColor: "var(--accent-attention-soft)",
                            borderColor:
                              "color-mix(in srgb, var(--accent-attention) 35%, transparent)",
                          }}
                        >
                          reordered
                        </span>
                      )}
                    </div>

                    {br.reordered && (
                      <div className="ipa-dsl flex flex-wrap items-center gap-1.5 text-[10.5px] text-[var(--fg-muted)]">
                        <span>[{br.before_order.join(", ")}]</span>
                        <ArrowRight className="h-3 w-3 text-[var(--fg-subtle)]" />
                        <span className="text-[var(--fg)]">[{br.after_order.join(", ")}]</span>
                      </div>
                    )}

                    {br.added.map((r, i) => {
                      const b = formatRuleBrief(r);
                      return (
                        <div
                          key={`add-${i}`}
                          className="rounded border px-2 py-1 ipa-dsl text-[11px]"
                          style={{
                            borderColor: "color-mix(in srgb, var(--accent-focus) 30%, transparent)",
                            backgroundColor: "var(--accent-focus-soft)",
                          }}
                        >
                          + {b.id}: <span className="font-medium">{b.dsl}</span>
                          {b.meta && <span className="text-[var(--fg-muted)]"> ({b.meta})</span>}
                        </div>
                      );
                    })}

                    {br.removed.map((r, i) => {
                      const b = formatRuleBrief(r);
                      return (
                        <div
                          key={`rem-${i}`}
                          className="rounded border px-2 py-1 ipa-dsl text-[11px] line-through"
                          style={{
                            borderColor: "color-mix(in srgb, var(--error) 30%, transparent)",
                            backgroundColor: "var(--error-soft)",
                          }}
                        >
                          - {b.id}: {b.dsl}
                        </div>
                      );
                    })}

                    {br.modified.map((r, i) => {
                      const rid = asString(r.rule_id ?? r.id ?? `rule-${i}`);
                      const beforeDsl = asString(
                        (r.before as Record<string, unknown> | undefined)?.dsl ?? r.before_dsl,
                      );
                      const afterDsl = asString(
                        (r.after as Record<string, unknown> | undefined)?.dsl ?? r.after_dsl,
                      );
                      return (
                        <div
                          key={`mod-${i}`}
                          className="flex flex-col gap-0.5 rounded border px-2 py-1 ipa-dsl text-[11px]"
                          style={{
                            borderColor:
                              "color-mix(in srgb, var(--accent-attention) 30%, transparent)",
                            backgroundColor: "var(--accent-attention-soft)",
                          }}
                        >
                          <span className="font-semibold">~ {rid}</span>
                          {beforeDsl || afterDsl ? (
                            <span className="flex flex-wrap items-center gap-1">
                              <span className="text-[var(--fg-muted)] line-through">
                                {beforeDsl || "—"}
                              </span>
                              <ArrowRight className="h-3 w-3" />
                              <span className="text-[var(--fg)]">{afterDsl || "—"}</span>
                            </span>
                          ) : (
                            <span className="text-[var(--fg-muted)]">{JSON.stringify(r)}</span>
                          )}
                        </div>
                      );
                    })}
                  </div>
                ))
              )}
            </section>

            {/* Proto-lexicon deltas */}
            <section className="flex flex-col gap-2 rounded-md border border-[var(--border)] p-2.5">
              <h4 className="text-[11.5px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
                Proto-Lexicon Deltas ({diff.proto_lexicons.length})
              </h4>
              {diff.proto_lexicons.length === 0 ? (
                <div className="text-[11.5px] text-[var(--fg-muted)]">
                  No proto-lexicon changes.
                </div>
              ) : (
                diff.proto_lexicons.map((pl) => (
                  <div
                    key={pl.node_id}
                    className="flex flex-col gap-1.5 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/40 p-2 text-[11.5px]"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => selectNodeById(pl.node_id)}
                        className="ipa-dsl font-semibold text-[var(--fg)] hover:underline"
                      >
                        {pl.node_id}
                      </button>
                      <div className="flex flex-wrap items-center gap-2 ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-muted)]">
                        <span>
                          forms: {pl.before_count} → {pl.after_count}
                        </span>
                        {(pl.before_status || pl.after_status) && (
                          <span>
                            {pl.before_status ?? "none"} → {pl.after_status ?? "none"}
                          </span>
                        )}
                        {(pl.before_fit !== null || pl.after_fit !== null) && (
                          <span>
                            fit:{" "}
                            {pl.before_fit !== null
                              ? `${(pl.before_fit <= 1 ? pl.before_fit * 100 : pl.before_fit).toFixed(1)}%`
                              : "—"}{" "}
                            →{" "}
                            {pl.after_fit !== null
                              ? `${(pl.after_fit <= 1 ? pl.after_fit * 100 : pl.after_fit).toFixed(1)}%`
                              : "—"}
                          </span>
                        )}
                      </div>
                    </div>

                    {pl.added_concepts.length > 0 && (
                      <div className="text-[11px] text-[var(--accent-focus)]">
                        + Added concepts: {pl.added_concepts.join(", ")}
                      </div>
                    )}
                    {pl.removed_concepts.length > 0 && (
                      <div className="text-[11px] text-[var(--error)]">
                        - Removed concepts: {pl.removed_concepts.join(", ")}
                      </div>
                    )}

                    {pl.changed_forms.length > 0 && (
                      <div className="flex flex-col gap-1 border-t border-[var(--border)] pt-1">
                        {pl.changed_forms.map((cf, idx) => {
                          const cid = asString(cf.concept_id ?? cf.concept ?? `concept-${idx}`);
                          const beforeSegs = extractSegments(cf.before ?? cf.before_segments);
                          const afterSegs = extractSegments(cf.after ?? cf.after_segments);
                          return (
                            <div
                              key={`${cid}-${idx}`}
                              className="flex flex-wrap items-center gap-1.5 text-[11.5px]"
                            >
                              <span className="font-medium text-[var(--fg)]">{cid}:</span>
                              {beforeSegs ? (
                                <IpaText
                                  segments={beforeSegs}
                                  proto
                                  className="text-[var(--fg-muted)] line-through"
                                />
                              ) : (
                                <span className="ipa-form text-[var(--fg-muted)] line-through">
                                  {asString(cf.before ?? "—")}
                                </span>
                              )}
                              <ArrowRight className="h-3 w-3 text-[var(--fg-subtle)]" />
                              {afterSegs ? (
                                <IpaText segments={afterSegs} proto className="font-medium" />
                              ) : (
                                <span className="ipa-form font-medium">
                                  {asString(cf.after ?? "—")}
                                </span>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                ))
              )}
            </section>

            {/* Borrowing deltas */}
            <section className="flex flex-col gap-2 rounded-md border border-[var(--border)] p-2.5">
              <h4 className="flex items-center gap-1.5 text-[11.5px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
                <Link2 className="h-3.5 w-3.5 text-[var(--accent-contact)]" />
                Borrowing Deltas ({diff.borrowings.length})
              </h4>
              {diff.borrowings.length === 0 ? (
                <div className="text-[11.5px] text-[var(--fg-muted)]">No borrowing changes.</div>
              ) : (
                <div className="flex flex-col gap-1.5">
                  {diff.borrowings.map((bd, idx) => (
                    <div
                      key={`${bd.borrowing_id}-${idx}`}
                      className="flex flex-col gap-0.5 rounded border p-2 text-[11.5px]"
                      style={{
                        borderColor: "color-mix(in srgb, var(--accent-contact) 32%, transparent)",
                        backgroundColor: "var(--accent-contact-soft)",
                      }}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="ipa-dsl font-semibold text-[var(--fg)]">
                          {bd.borrowing_id} ({bd.form_id})
                        </span>
                        <span className="rounded bg-[var(--surface)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--accent-contact)]">
                          {bd.change}
                        </span>
                      </div>
                      {(bd.before || bd.after) && (
                        <div className="ipa-dsl flex flex-wrap items-center gap-1 text-[10.5px] text-[var(--fg-muted)]">
                          {bd.before && (
                            <span>
                              {asString(bd.before.donor ?? "?")}→
                              {asString(bd.before.recipient_node_id ?? "?")} (
                              {asString(bd.before.status ?? "")})
                            </span>
                          )}
                          {bd.before && bd.after && <ArrowRight className="h-3 w-3" />}
                          {bd.after && (
                            <span className="text-[var(--fg)]">
                              {asString(bd.after.donor ?? "?")}→
                              {asString(bd.after.recipient_node_id ?? "?")} (
                              {asString(bd.after.status ?? "")})
                            </span>
                          )}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        )}
      </div>
    </aside>
  );
}
