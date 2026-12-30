import React, { useMemo, useState } from "react";
import * as Tabs from "@radix-ui/react-tabs";
import {
  ArrowRight,
  ArrowUpRight,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  Link2,
  MessageSquarePlus,
  Search,
  Sparkles,
} from "lucide-react";
import { IpaText } from "@/components/common/IpaText";
import type { HierarchicalStage } from "@/types/api";
import type { BundledBorrowing, SelectedEntity } from "@/types/workbench";
import type {
  InputForm,
  LexemeParadigm,
  MorphemePatternRule,
  OrthographyEmendation,
  TaxonSpec,
  WorkspaceSnapshot,
} from "@/types/workspace";

export interface LeafInspectorProps {
  taxonId: string;
  snapshot: WorkspaceSnapshot;
  formsById?: Record<string, InputForm>;
  taxonSpec?: TaxonSpec;
  paradigms?: LexemeParadigm[];
  includeParadigms?: boolean;
  bundledBorrowings?: Record<string, BundledBorrowing>;
  onSelect?: (entity: SelectedEntity | null) => void;
  onInsertSteer?: (text: string) => void;
  onJumpToStreamEvent?: (query: {
    tool?: string;
    rev?: number;
    entityId?: string;
    eventId?: number;
  }) => void;
  onSelectHierarchicalView?: (stage: HierarchicalStage, subsessionId?: string | null) => void;
}

export function LeafInspector({
  taxonId,
  snapshot,
  formsById = {},
  taxonSpec,
  paradigms = [],
  includeParadigms = false,
  bundledBorrowings,
  onSelect,
  onInsertSteer,
  onJumpToStreamEvent,
  onSelectHierarchicalView,
}: LeafInspectorProps) {
  const [formQuery, setFormQuery] = useState("");
  const [expandedEmendations, setExpandedEmendations] = useState<Set<string>>(() => new Set());
  const [activeTab, setActiveTab] = useState("forms");

  const node = snapshot.nodes[taxonId];
  const origin = taxonSpec?.origin ?? (node?.origin === "human_steered" ? "human_steered" : "attested");

  const taxonForms = useMemo(() => {
    const all = Object.values(formsById).filter((f) => f.taxon_id === taxonId);
    all.sort((a, b) => a.concept_id.localeCompare(b.concept_id) || a.form_id.localeCompare(b.form_id));
    const q = formQuery.trim().toLowerCase();
    if (!q) return all;
    return all.filter(
      (f) =>
        f.concept_id.toLowerCase().includes(q) ||
        f.form_id.toLowerCase().includes(q) ||
        f.segments.join(" ").toLowerCase().includes(q),
    );
  }, [formsById, taxonId, formQuery]);

  const emendationsByFormId = useMemo(() => {
    const map = new Map<string, OrthographyEmendation[]>();
    for (const e of Object.values(snapshot.orthography_emendations ?? {})) {
      if (e.taxon_id === taxonId) {
        const list = map.get(e.form_id) ?? [];
        list.push(e);
        map.set(e.form_id, list);
      }
    }
    return map;
  }, [snapshot.orthography_emendations, taxonId]);

  const morphemePatternsByFormId = useMemo(() => {
    const map = new Map<string, MorphemePatternRule[]>();
    for (const mp of snapshot.morpheme_patterns ?? []) {
      if (mp.language_id !== taxonId) continue;
      for (const fid of mp.affected_form_ids) {
        const list = map.get(fid) ?? [];
        list.push(mp);
        map.set(fid, list);
      }
    }
    return map;
  }, [snapshot.morpheme_patterns, taxonId]);

  const leafMorphemePatterns = useMemo(
    () => (snapshot.morpheme_patterns ?? []).filter((mp) => mp.language_id === taxonId),
    [snapshot.morpheme_patterns, taxonId],
  );

  const leafBorrowings = useMemo(
    () =>
      Object.values(snapshot.borrowings ?? {}).filter(
        (b) => b.taxon_id === taxonId || b.recipient_node_id === taxonId,
      ),
    [snapshot.borrowings, taxonId],
  );

  const leafBundles = useMemo(() => {
    if (!bundledBorrowings) return [];
    const borrowingIdSet = new Set(leafBorrowings.map((b) => b.borrowing_id));
    return Object.values(bundledBorrowings).filter(
      (bundle) =>
        bundle.recipientNodeId === taxonId ||
        bundle.items.some((i) => borrowingIdSet.has(i.borrowing_id)),
    );
  }, [bundledBorrowings, leafBorrowings, taxonId]);

  const leafParadigms = useMemo(
    () => paradigms.filter((p) => p.variety_id === taxonId),
    [paradigms, taxonId],
  );

  const promotedRevs = useMemo(
    () =>
      Object.values(snapshot.promoted_proto_revisions ?? {}).filter((r) => r.taxon_id === taxonId),
    [snapshot.promoted_proto_revisions, taxonId],
  );

  const toggleEmendation = (id: string) => {
    setExpandedEmendations((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const totalForms = Object.values(formsById).filter((f) => f.taxon_id === taxonId).length;
  const totalEmendations = Array.from(emendationsByFormId.values()).reduce(
    (acc, list) => acc + list.length,
    0,
  );

  return (
    <div className="flex flex-col gap-3 p-3">
      {/* Header */}
      <div className="flex flex-col gap-2 rounded-md border border-[var(--border)] bg-[var(--surface-subtle)]/50 p-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="taxon-label text-[14px] font-semibold text-[var(--fg)]">
              {taxonId}
            </span>
            <span
              className="rounded border px-1.5 py-0.5 text-[10.5px] font-medium"
              style={
                origin === "human_steered"
                  ? {
                      color: "var(--accent-human)",
                      backgroundColor: "var(--accent-human-soft)",
                      borderColor: "color-mix(in srgb, var(--accent-human) 30%, transparent)",
                    }
                  : origin === "llm_reconstructed"
                    ? {
                        color: "var(--accent-focus)",
                        backgroundColor: "var(--accent-focus-soft)",
                        borderColor: "color-mix(in srgb, var(--accent-focus) 30%, transparent)",
                      }
                    : {
                        color: "var(--fg-muted)",
                        backgroundColor: "var(--surface)",
                        borderColor: "var(--border)",
                      }
              }
            >
              {origin}
            </span>
          </div>
          <span className="ipa-dsl tabular-nums text-[11px] text-[var(--fg-subtle)]">
            {totalForms} forms · {leafBorrowings.length} loans · {totalEmendations} emend.
          </span>
        </div>

        {/* Promoted LLM inventory & Stage-2 subsession jump */}
        {origin === "llm_reconstructed" && (
          <div className="flex flex-col gap-1.5 border-t border-[var(--border)] pt-2">
            {taxonSpec?.promoted_inventory && taxonSpec.promoted_inventory.length > 0 && (
              <div className="flex flex-wrap items-center gap-1 text-[11px]">
                <span className="text-[var(--fg-subtle)]">Promoted inventory:</span>
                {taxonSpec.promoted_inventory.map((sym, idx) => (
                  <span
                    key={`${sym}-${idx}`}
                    className="ipa-form rounded border border-[var(--border)] bg-[var(--surface)] px-1 py-0.2 text-[11.5px]"
                  >
                    {sym}
                  </span>
                ))}
              </div>
            )}
            {onSelectHierarchicalView && (
              <button
                type="button"
                onClick={() =>
                  onSelectHierarchicalView("stage2", taxonSpec?.subsession_id ?? null)
                }
                className="inline-flex w-fit items-center gap-1 rounded border px-2 py-1 text-[11.5px] font-medium transition-colors"
                style={{
                  color: "var(--accent-focus)",
                  backgroundColor: "var(--accent-focus-soft)",
                  borderColor: "color-mix(in srgb, var(--accent-focus) 35%, transparent)",
                }}
              >
                <ExternalLink className="h-3.5 w-3.5" />
                Open Stage-2 subsession
                {taxonSpec?.subsession_id && (
                  <span className="ipa-dsl text-[10.5px]">({taxonSpec.subsession_id})</span>
                )}
              </button>
            )}
          </div>
        )}

        {/* Action bar */}
        <div className="flex flex-wrap items-center gap-1.5 border-t border-[var(--border)] pt-1.5">
          {onInsertSteer && (
            <button
              type="button"
              onClick={() => onInsertSteer(`@${taxonId} `)}
              className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-[11.5px] font-medium text-[var(--fg)] transition-colors hover:border-[var(--accent-human)] hover:text-[var(--accent-human)]"
            >
              <MessageSquarePlus className="h-3.5 w-3.5" />
              Steer about @{taxonId}
            </button>
          )}
          {onJumpToStreamEvent && (
            <button
              type="button"
              onClick={() => onJumpToStreamEvent({ entityId: taxonId })}
              className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-[11.5px] text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
            >
              <ArrowUpRight className="h-3.5 w-3.5" />
              Jump to Stream
            </button>
          )}
        </div>
      </div>

      {/* Stage-3 promoted proto revisions summary if any */}
      {promotedRevs.length > 0 && (
        <div className="flex flex-col gap-1 rounded-md border border-[var(--border)] bg-[var(--surface)] p-2">
          <div className="flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
            <Sparkles className="h-3.5 w-3.5 text-[var(--accent-focus)]" />
            Promoted Proto Revisions ({promotedRevs.length})
          </div>
          {promotedRevs.map((pr) => (
            <div key={pr.revision_id} className="flex flex-wrap items-center gap-1.5 text-[11.5px]">
              <span className="ipa-dsl font-medium">{pr.revision_id}</span>
              <span className="text-[var(--fg-muted)]">{pr.concept_id}:</span>
              <IpaText segments={pr.original_segments} proto className="text-[var(--fg-subtle)] line-through" />
              <ArrowRight className="h-3 w-3 text-[var(--fg-subtle)]" />
              <IpaText segments={pr.revised_segments} proto className="font-medium" />
            </div>
          ))}
        </div>
      )}

      {/* Radix Tabs */}
      <Tabs.Root value={activeTab} onValueChange={setActiveTab} className="flex flex-col gap-2">
        <Tabs.List className="flex items-center gap-1 border-b border-[var(--border)]">
          <Tabs.Trigger
            value="forms"
            className="border-b-2 border-transparent px-2.5 py-1.5 text-[11.5px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)] data-[state=active]:border-[var(--accent-focus)] data-[state=active]:text-[var(--fg)]"
          >
            Attested Forms{" "}
            <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
              ({totalForms})
            </span>
          </Tabs.Trigger>
          <Tabs.Trigger
            value="borrowings"
            className="border-b-2 border-transparent px-2.5 py-1.5 text-[11.5px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)] data-[state=active]:border-[var(--accent-contact)] data-[state=active]:text-[var(--fg)]"
          >
            Borrowings{" "}
            <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
              ({leafBorrowings.length})
            </span>
          </Tabs.Trigger>
          {includeParadigms && (
            <Tabs.Trigger
              value="paradigms"
              className="border-b-2 border-transparent px-2.5 py-1.5 text-[11.5px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)] data-[state=active]:border-[var(--accent-focus)] data-[state=active]:text-[var(--fg)]"
            >
              Inflectional Paradigms{" "}
              <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                ({leafParadigms.length})
              </span>
            </Tabs.Trigger>
          )}
        </Tabs.List>

        {/* Attested Forms */}
        <Tabs.Content value="forms" className="flex flex-col gap-2 outline-none">
          {leafMorphemePatterns.length > 0 && (
            <div className="flex flex-wrap items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/50 px-2 py-1.5 text-[11px]">
              <span className="text-[var(--fg-subtle)]">Active morpheme patterns:</span>
              {leafMorphemePatterns.map((mp) => (
                <span
                  key={mp.pattern_id}
                  title={mp.rationale}
                  className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5"
                >
                  <span className="ipa-dsl font-medium text-[var(--fg)]">{mp.pattern_id}</span>
                  <span className="text-[var(--fg-muted)]">{mp.pattern_kind}</span>
                  <IpaText segments={mp.affix_segments} spaced={false} className="text-[11px]" />
                </span>
              ))}
            </div>
          )}

          <div className="relative">
            <Search className="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--fg-subtle)]" />
            <input
              type="text"
              value={formQuery}
              onChange={(e) => setFormQuery(e.target.value)}
              placeholder="Filter forms by concept, ID, or IPA..."
              className="w-full rounded border border-[var(--border)] bg-[var(--surface)] py-1 pl-7 pr-2 text-[12px] text-[var(--fg)] placeholder:text-[var(--fg-subtle)]"
            />
          </div>

          {taxonForms.length === 0 ? (
            <div className="rounded border border-dashed border-[var(--border)] p-3 text-[12px] text-[var(--fg-muted)]">
              No attested forms available for <span className="taxon-label">{taxonId}</span>.
            </div>
          ) : (
            <div className="flex flex-col divide-y divide-[var(--border)] rounded-md border border-[var(--border)] bg-[var(--surface)]">
              {taxonForms.map((form) => {
                const emendations = emendationsByFormId.get(form.form_id) ?? [];
                const activeMps = morphemePatternsByFormId.get(form.form_id) ?? [];
                return (
                  <div key={form.form_id} className="flex flex-col gap-1.5 px-2.5 py-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-[12px] font-medium text-[var(--fg)]">
                          {form.concept_id}
                        </span>
                        <IpaText
                          segments={form.segments}
                          morphemeChips
                          className="text-[13px] text-[var(--fg)]"
                        />
                        {form.pos && (
                          <span className="rounded bg-[var(--surface-subtle)] px-1 py-0.5 text-[10px] text-[var(--fg-subtle)]">
                            {form.pos}
                          </span>
                        )}
                        {form.witness_role && (
                          <span className="rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1 py-0.5 text-[10px] text-[var(--fg-muted)]">
                            {form.witness_role}
                          </span>
                        )}
                      </div>
                      <div className="flex flex-wrap items-center gap-1">
                        {activeMps.map((mp) => (
                          <span
                            key={mp.pattern_id}
                            title={`${mp.pattern_kind}: ${mp.rationale}`}
                            className="ipa-dsl rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1 py-0.5 text-[10px] text-[var(--fg-muted)]"
                          >
                            {mp.pattern_id}
                          </span>
                        ))}
                        <span className="ipa-dsl text-[10.5px] text-[var(--fg-subtle)]">
                          {form.form_id}
                        </span>
                      </div>
                    </div>

                    {/* Orthography emendations with all 3 ruling-out justifications */}
                    {emendations.map((em) => {
                      const isExpanded = expandedEmendations.has(em.emendation_id);
                      return (
                        <div
                          key={em.emendation_id}
                          className="flex flex-col gap-1 rounded border p-2 text-[11.5px]"
                          style={{
                            borderColor:
                              "color-mix(in srgb, var(--accent-attention) 35%, transparent)",
                            backgroundColor: "var(--accent-attention-soft)",
                          }}
                        >
                          <button
                            type="button"
                            onClick={() => toggleEmendation(em.emendation_id)}
                            className="flex flex-wrap items-center justify-between gap-2 text-left"
                          >
                            <div className="flex flex-wrap items-center gap-1.5">
                              {isExpanded ? (
                                <ChevronDown className="h-3.5 w-3.5 text-[var(--accent-attention)]" />
                              ) : (
                                <ChevronRight className="h-3.5 w-3.5 text-[var(--accent-attention)]" />
                              )}
                              <span className="ipa-dsl font-semibold text-[var(--fg)]">
                                {em.emendation_id}
                              </span>
                              <span className="rounded bg-[var(--surface)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--accent-attention)]">
                                {em.error_kind}
                              </span>
                              <IpaText
                                segments={em.original_segments}
                                className="text-[var(--fg-muted)] line-through"
                              />
                              <ArrowRight className="h-3 w-3 text-[var(--fg-subtle)]" />
                              <IpaText segments={em.emended_segments} className="font-medium text-[var(--fg)]" />
                            </div>
                            <span className="ipa-dsl text-[10px] text-[var(--fg-subtle)]">
                              rev {em.created_at_rev}
                            </span>
                          </button>

                          {em.rationale && (
                            <div className="pl-5 text-[11px] text-[var(--fg-muted)]">
                              {em.rationale}
                            </div>
                          )}

                          {isExpanded && (
                            <div className="mt-1 flex flex-col gap-1 border-t border-[var(--border)] pl-5 pt-1.5 text-[11px]">
                              <div>
                                <span className="font-semibold text-[var(--fg)]">
                                  1. Ruling out untouched retention:{" "}
                                </span>
                                <span className="text-[var(--fg-muted)]">
                                  {em.ruling_out_untouched_retention || "—"}
                                </span>
                              </div>
                              <div>
                                <span className="font-semibold text-[var(--fg)]">
                                  2. Ruling out unrecognized conditioning:{" "}
                                </span>
                                <span className="text-[var(--fg-muted)]">
                                  {em.ruling_out_unrecognized_conditioning || "—"}
                                </span>
                              </div>
                              <div>
                                <span className="font-semibold text-[var(--fg)]">
                                  3. Ruling out borrowing or analogy:{" "}
                                </span>
                                <span className="text-[var(--fg-muted)]">
                                  {em.ruling_out_borrowing_or_analogy || "—"}
                                </span>
                              </div>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                );
              })}
            </div>
          )}
        </Tabs.Content>

        {/* Borrowings */}
        <Tabs.Content value="borrowings" className="flex flex-col gap-1.5 outline-none">
          {leafBorrowings.length === 0 ? (
            <div className="rounded border border-dashed border-[var(--border)] p-3 text-[12px] text-[var(--fg-muted)]">
              No borrowing annotations recorded on <span className="taxon-label">{taxonId}</span>.
            </div>
          ) : leafBundles.length > 0 ? (
            leafBundles.map((bundle) => (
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
                <div className="flex items-center justify-between gap-2 text-[12px]">
                  <span className="inline-flex items-center gap-1.5 font-medium text-[var(--fg)]">
                    <Link2 className="h-3.5 w-3.5 text-[var(--accent-contact)]" />
                    <span className="ipa-dsl">{bundle.donor}</span>
                    <ArrowRight className="h-3 w-3 text-[var(--accent-contact)]" />
                    <span className="ipa-dsl">{bundle.recipientNodeId}</span>
                  </span>
                  <span className="ipa-dsl tabular-nums rounded bg-[var(--surface)] px-1.5 py-0.5 text-[10px] text-[var(--accent-contact)]">
                    {bundle.count} {bundle.count === 1 ? "form" : "forms"}
                  </span>
                </div>
                <div className="ipa-dsl text-[10.5px] text-[var(--fg-muted)]">
                  [{bundle.afterRule ?? "start"} … {bundle.beforeRule ?? "end"}] · {bundle.status}
                </div>
              </button>
            ))
          ) : (
            leafBorrowings.map((b) => (
              <div
                key={b.borrowing_id}
                className="flex flex-col gap-1 rounded-md border p-2 text-[11.5px]"
                style={{
                  borderColor: "color-mix(in srgb, var(--accent-contact) 35%, transparent)",
                  backgroundColor: "var(--accent-contact-soft)",
                }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="ipa-dsl font-semibold text-[var(--fg)]">
                    {b.borrowing_id} · {b.donor} → {b.recipient_node_id ?? b.taxon_id}
                  </span>
                  <span className="rounded bg-[var(--surface)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                    {b.status}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="font-medium text-[var(--fg)]">{b.concept_id}</span>
                  {formsById[b.form_id] && (
                    <IpaText segments={formsById[b.form_id].segments} morphemeChips />
                  )}
                </div>
                {b.rationale && (
                  <div className="text-[11px] text-[var(--fg-muted)]">{b.rationale}</div>
                )}
              </div>
            ))
          )}
        </Tabs.Content>

        {/* Inflectional Paradigms */}
        {includeParadigms && (
          <Tabs.Content value="paradigms" className="flex flex-col gap-2 outline-none">
            {leafParadigms.length === 0 ? (
              <div className="rounded border border-dashed border-[var(--border)] p-3 text-[12px] text-[var(--fg-muted)]">
                No inflectional paradigms recorded for{" "}
                <span className="taxon-label">{taxonId}</span>.
              </div>
            ) : (
              leafParadigms.map((p) => (
                <div
                  key={`${p.variety_id}-${p.concept_id}`}
                  className="flex flex-col gap-1.5 rounded-md border border-[var(--border)] bg-[var(--surface)] p-2"
                >
                  <div className="flex items-center justify-between text-[12px]">
                    <span className="font-semibold text-[var(--fg)]">{p.concept_id}</span>
                    <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                      {p.cells.length} cells
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {p.cells.map((cell) => (
                      <div
                        key={cell.cell_form_id}
                        className="flex flex-col gap-0.5 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/50 px-2 py-1"
                      >
                        <div className="flex items-center justify-between gap-1 text-[10px] text-[var(--fg-subtle)]">
                          <span className="ipa-dsl">{cell.cell_id}</span>
                          {cell.is_citation && (
                            <span className="rounded border border-[var(--border)] bg-[var(--surface)] px-1 text-[9.5px] text-[var(--fg-muted)]">
                              citation
                            </span>
                          )}
                        </div>
                        <IpaText segments={cell.segments} className="text-[12.5px] text-[var(--fg)]" />
                      </div>
                    ))}
                  </div>
                </div>
              ))
            )}
          </Tabs.Content>
        )}
      </Tabs.Root>
    </div>
  );
}
