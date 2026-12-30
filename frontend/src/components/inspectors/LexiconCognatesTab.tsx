import React, { useMemo, useState } from "react";
import * as Tabs from "@radix-ui/react-tabs";
import { ArrowRight, Search } from "lucide-react";
import { IpaText } from "@/components/common/IpaText";
import type { SelectedEntity } from "@/types/workbench";
import type { InputForm, LexemeParadigm, WorkspaceSnapshot } from "@/types/workspace";

export interface LexiconCognatesTabProps {
  snapshot: WorkspaceSnapshot;
  formsById?: Record<string, InputForm>;
  paradigms?: LexemeParadigm[];
  includeParadigms?: boolean;
  onSelect?: (entity: SelectedEntity | null) => void;
}

export function LexiconCognatesTab({
  snapshot,
  formsById = {},
  paradigms = [],
  includeParadigms = false,
  onSelect,
}: LexiconCognatesTabProps) {
  const [subTab, setSubTab] = useState("clusters");
  const [query, setQuery] = useState("");
  const q = query.trim().toLowerCase();

  const clusters = useMemo(() => {
    const all = Object.values(snapshot.cognate_clusters ?? {}).sort((a, b) =>
      a.cluster_id.localeCompare(b.cluster_id),
    );
    if (!q) return all;
    return all.filter(
      (c) =>
        c.cluster_id.toLowerCase().includes(q) ||
        c.concept_id.toLowerCase().includes(q) ||
        c.origin.toLowerCase().includes(q) ||
        c.rationale.toLowerCase().includes(q) ||
        c.form_ids.some((fid) => {
          if (fid.toLowerCase().includes(q)) return true;
          const f = formsById[fid];
          return (
            f &&
            (f.taxon_id.toLowerCase().includes(q) ||
              f.segments.join(" ").toLowerCase().includes(q))
          );
        }),
    );
  }, [snapshot.cognate_clusters, formsById, q]);

  const shifts = useMemo(() => {
    const all = [...(snapshot.semantic_shifts ?? [])].sort((a, b) =>
      a.shift_id.localeCompare(b.shift_id),
    );
    if (!q) return all;
    return all.filter(
      (s) =>
        s.shift_id.toLowerCase().includes(q) ||
        s.source_concept_id.toLowerCase().includes(q) ||
        s.target_concept_id.toLowerCase().includes(q) ||
        s.rationale.toLowerCase().includes(q) ||
        s.shift_direction_rationale.toLowerCase().includes(q) ||
        (s.proposed_root_proto_form ?? []).join(" ").toLowerCase().includes(q),
    );
  }, [snapshot.semantic_shifts, q]);

  const patterns = useMemo(() => {
    const all = [...(snapshot.morpheme_patterns ?? [])].sort((a, b) =>
      a.pattern_id.localeCompare(b.pattern_id),
    );
    if (!q) return all;
    return all.filter(
      (mp) =>
        mp.pattern_id.toLowerCase().includes(q) ||
        mp.language_id.toLowerCase().includes(q) ||
        mp.pattern_kind.toLowerCase().includes(q) ||
        mp.affix_segments.join("").toLowerCase().includes(q) ||
        mp.rationale.toLowerCase().includes(q),
    );
  }, [snapshot.morpheme_patterns, q]);

  const emendations = useMemo(() => {
    const all = Object.values(snapshot.orthography_emendations ?? {}).sort((a, b) =>
      a.emendation_id.localeCompare(b.emendation_id),
    );
    if (!q) return all;
    return all.filter(
      (e) =>
        e.emendation_id.toLowerCase().includes(q) ||
        e.form_id.toLowerCase().includes(q) ||
        e.taxon_id.toLowerCase().includes(q) ||
        e.concept_id.toLowerCase().includes(q) ||
        e.error_kind.toLowerCase().includes(q) ||
        e.rationale.toLowerCase().includes(q),
    );
  }, [snapshot.orthography_emendations, q]);

  const filteredParadigms = useMemo(() => {
    if (!includeParadigms) return [];
    const all = [...paradigms].sort(
      (a, b) =>
        a.variety_id.localeCompare(b.variety_id) || a.concept_id.localeCompare(b.concept_id),
    );
    if (!q) return all;
    return all.filter(
      (p) =>
        p.variety_id.toLowerCase().includes(q) ||
        p.concept_id.toLowerCase().includes(q) ||
        p.cells.some(
          (c) =>
            c.cell_id.toLowerCase().includes(q) ||
            c.segments.join(" ").toLowerCase().includes(q),
        ),
    );
  }, [paradigms, includeParadigms, q]);

  return (
    <div className="flex h-full min-h-0 flex-col bg-[var(--bg)]">
      {/* Search + sub-tab switcher */}
      <Tabs.Root
        value={subTab}
        onValueChange={setSubTab}
        className="flex min-h-0 flex-1 flex-col"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--surface)] px-3 py-2">
          <Tabs.List className="flex flex-wrap items-center gap-1">
            <Tabs.Trigger
              value="clusters"
              className="rounded border border-transparent px-2.5 py-1 text-[11.5px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)] data-[state=active]:border-[var(--border-strong)] data-[state=active]:bg-[var(--surface-subtle)] data-[state=active]:text-[var(--fg)]"
            >
              Cognate Clusters{" "}
              <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                ({Object.keys(snapshot.cognate_clusters ?? {}).length})
              </span>
            </Tabs.Trigger>
            <Tabs.Trigger
              value="shifts"
              className="rounded border border-transparent px-2.5 py-1 text-[11.5px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)] data-[state=active]:border-[var(--border-strong)] data-[state=active]:bg-[var(--surface-subtle)] data-[state=active]:text-[var(--fg)]"
            >
              Semantic Shifts{" "}
              <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                ({(snapshot.semantic_shifts ?? []).length})
              </span>
            </Tabs.Trigger>
            <Tabs.Trigger
              value="morphemes"
              className="rounded border border-transparent px-2.5 py-1 text-[11.5px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)] data-[state=active]:border-[var(--border-strong)] data-[state=active]:bg-[var(--surface-subtle)] data-[state=active]:text-[var(--fg)]"
            >
              Morpheme Patterns{" "}
              <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                ({(snapshot.morpheme_patterns ?? []).length})
              </span>
            </Tabs.Trigger>
            <Tabs.Trigger
              value="emendations"
              className="rounded border border-transparent px-2.5 py-1 text-[11.5px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)] data-[state=active]:border-[var(--border-strong)] data-[state=active]:bg-[var(--surface-subtle)] data-[state=active]:text-[var(--fg)]"
            >
              Orthography Emendations{" "}
              <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                ({Object.keys(snapshot.orthography_emendations ?? {}).length})
              </span>
            </Tabs.Trigger>
            {includeParadigms && (
              <Tabs.Trigger
                value="paradigms"
                className="rounded border border-transparent px-2.5 py-1 text-[11.5px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)] data-[state=active]:border-[var(--border-strong)] data-[state=active]:bg-[var(--surface-subtle)] data-[state=active]:text-[var(--fg)]"
              >
                Paradigms{" "}
                <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                  ({paradigms.length})
                </span>
              </Tabs.Trigger>
            )}
          </Tabs.List>

          <div className="relative w-64 max-w-full">
            <Search className="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--fg-subtle)]" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search IDs, concepts, taxa, IPA..."
              className="w-full rounded border border-[var(--border)] bg-[var(--bg)] py-1 pl-7 pr-2 text-[12px] text-[var(--fg)] placeholder:text-[var(--fg-subtle)]"
            />
          </div>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto p-3">
          {/* Cognate Clusters */}
          <Tabs.Content value="clusters" className="flex flex-col gap-2 outline-none">
            {clusters.length === 0 ? (
              <div className="rounded border border-dashed border-[var(--border)] p-4 text-[12px] text-[var(--fg-muted)]">
                No cognate clusters match the current view.
              </div>
            ) : (
              clusters.map((c) => (
                <div
                  key={c.cluster_id}
                  className="flex flex-col gap-2 rounded-md border border-[var(--border)] bg-[var(--surface)] p-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="ipa-dsl rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[11.5px] font-semibold text-[var(--fg)]">
                        {c.cluster_id}
                      </span>
                      <span className="text-[12.5px] font-semibold text-[var(--fg)]">
                        {c.concept_id}
                      </span>
                      <span
                        className="rounded border px-1.5 py-0.5 text-[10px] font-medium"
                        style={
                          c.origin === "human_steered"
                            ? {
                                color: "var(--accent-human)",
                                backgroundColor: "var(--accent-human-soft)",
                                borderColor:
                                  "color-mix(in srgb, var(--accent-human) 30%, transparent)",
                              }
                            : {
                                color: "var(--fg-muted)",
                                backgroundColor: "var(--surface-subtle)",
                                borderColor: "var(--border)",
                              }
                        }
                      >
                        {c.origin}
                      </span>
                    </div>
                    <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                      {c.form_ids.length} forms · rev {c.updated_at_rev}
                    </span>
                  </div>

                  <div className="flex flex-wrap gap-1.5">
                    {c.form_ids.map((fid) => {
                      const f = formsById[fid];
                      return (
                        <button
                          key={fid}
                          type="button"
                          onClick={() => f && onSelect?.({ kind: "leaf", taxonId: f.taxon_id })}
                          className="inline-flex items-center gap-1.5 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/60 px-2 py-0.5 text-[11.5px] hover:border-[var(--border-strong)]"
                        >
                          {f ? (
                            <>
                              <span className="taxon-label text-[10.5px] text-[var(--fg-muted)]">
                                {f.taxon_id}
                              </span>
                              <IpaText segments={f.segments} morphemeChips />
                            </>
                          ) : (
                            <span className="ipa-dsl text-[var(--fg-muted)]">{fid}</span>
                          )}
                        </button>
                      );
                    })}
                  </div>

                  {c.rationale && (
                    <p className="text-[11.5px] leading-relaxed text-[var(--fg-muted)]">
                      {c.rationale}
                    </p>
                  )}
                </div>
              ))
            )}
          </Tabs.Content>

          {/* Semantic Shifts */}
          <Tabs.Content value="shifts" className="flex flex-col gap-2 outline-none">
            {shifts.length === 0 ? (
              <div className="rounded border border-dashed border-[var(--border)] p-4 text-[12px] text-[var(--fg-muted)]">
                No semantic shift links recorded.
              </div>
            ) : (
              shifts.map((s) => (
                <div
                  key={s.shift_id}
                  className="flex flex-col gap-2 rounded-md border border-[var(--border)] bg-[var(--surface)] p-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="ipa-dsl rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[11.5px] font-semibold text-[var(--fg)]">
                        {s.shift_id}
                      </span>
                      <span className="text-[12.5px] font-medium text-[var(--fg)]">
                        {s.source_concept_id}
                      </span>
                      <ArrowRight className="h-3.5 w-3.5 text-[var(--fg-subtle)]" />
                      <span className="text-[12.5px] font-medium text-[var(--fg)]">
                        {s.target_concept_id}
                      </span>
                      {s.proposed_root_proto_form && s.proposed_root_proto_form.length > 0 && (
                        <IpaText
                          segments={s.proposed_root_proto_form}
                          proto
                          className="rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[12.5px]"
                        />
                      )}
                      {s.target_cognate_cluster_id && (
                        <span className="ipa-dsl rounded border border-[var(--border)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                          → {s.target_cognate_cluster_id}
                        </span>
                      )}
                    </div>
                    <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                      rev {s.created_at_rev}
                    </span>
                  </div>

                  {s.root_concept_candidates.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-[var(--fg-muted)]">
                      <span>Root candidates:</span>
                      {s.root_concept_candidates.map((cand) => (
                        <span
                          key={cand}
                          className={`rounded border px-1.5 py-0.5 text-[10.5px] ${
                            cand === s.preferred_root_concept_id
                              ? "border-[var(--accent-focus)] bg-[var(--accent-focus-soft)] font-medium text-[var(--accent-focus)]"
                              : "border-[var(--border)] bg-[var(--surface-subtle)]"
                          }`}
                        >
                          {cand}
                        </span>
                      ))}
                    </div>
                  )}

                  {s.linked_form_ids.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {s.linked_form_ids.map((fid) => {
                        const f = formsById[fid];
                        return (
                          <button
                            key={fid}
                            type="button"
                            onClick={() => f && onSelect?.({ kind: "leaf", taxonId: f.taxon_id })}
                            className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/50 px-1.5 py-0.5 text-[11px] hover:border-[var(--border-strong)]"
                          >
                            {f ? (
                              <>
                                <span className="taxon-label text-[10px] text-[var(--fg-muted)]">
                                  {f.taxon_id}
                                </span>
                                <IpaText segments={f.segments} />
                              </>
                            ) : (
                              <span className="ipa-dsl text-[var(--fg-muted)]">{fid}</span>
                            )}
                          </button>
                        );
                      })}
                    </div>
                  )}

                  {s.shift_direction_rationale && (
                    <div className="text-[11.5px] text-[var(--fg-muted)]">
                      <span className="font-semibold text-[var(--fg)]">Direction rationale: </span>
                      {s.shift_direction_rationale}
                    </div>
                  )}
                  {s.rationale && (
                    <div className="text-[11.5px] text-[var(--fg-muted)]">{s.rationale}</div>
                  )}
                </div>
              ))
            )}
          </Tabs.Content>

          {/* Morpheme Patterns */}
          <Tabs.Content value="morphemes" className="flex flex-col gap-2 outline-none">
            {patterns.length === 0 ? (
              <div className="rounded border border-dashed border-[var(--border)] p-4 text-[12px] text-[var(--fg-muted)]">
                No morpheme segmentation patterns recorded.
              </div>
            ) : (
              patterns.map((mp) => (
                <div
                  key={mp.pattern_id}
                  className="flex flex-col gap-2 rounded-md border border-[var(--border)] bg-[var(--surface)] p-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="ipa-dsl rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[11.5px] font-semibold text-[var(--fg)]">
                        {mp.pattern_id}
                      </span>
                      <button
                        type="button"
                        onClick={() => onSelect?.({ kind: "leaf", taxonId: mp.language_id })}
                        className="taxon-label text-[12px] font-semibold text-[var(--fg)] hover:underline"
                      >
                        {mp.language_id}
                      </button>
                      <span className="rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10.5px] text-[var(--fg-muted)]">
                        {mp.pattern_kind}
                      </span>
                      <span className="inline-flex items-center gap-0.5 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/70 px-1.5 py-0.5 text-[12px]">
                        <span className="ipa-dsl text-[var(--fg-subtle)]">{mp.boundary_marker}</span>
                        <IpaText segments={mp.affix_segments} spaced={false} />
                      </span>
                      {mp.pos_filter && (
                        <span className="rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                          POS: {mp.pos_filter}
                        </span>
                      )}
                      {mp.irregular_exception && (
                        <span
                          className="rounded border px-1.5 py-0.5 text-[10px] font-medium"
                          style={{
                            color: "var(--accent-attention)",
                            backgroundColor: "var(--accent-attention-soft)",
                            borderColor:
                              "color-mix(in srgb, var(--accent-attention) 30%, transparent)",
                          }}
                        >
                          irregular exception
                        </span>
                      )}
                    </div>
                    <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                      {mp.affected_form_ids.length} affected · min stem {mp.min_stem_length} · rev{" "}
                      {mp.created_at_rev}
                    </span>
                  </div>

                  {mp.rationale && (
                    <p className="text-[11.5px] leading-relaxed text-[var(--fg-muted)]">
                      {mp.rationale}
                    </p>
                  )}

                  {mp.exclude_form_ids.length > 0 && (
                    <div className="rounded border border-[var(--border)] bg-[var(--surface-subtle)]/50 p-2 text-[11px]">
                      <div className="font-semibold text-[var(--fg)]">
                        Excluded forms ({mp.exclude_form_ids.length})
                      </div>
                      <ul className="mt-1 flex flex-col gap-0.5 text-[var(--fg-muted)]">
                        {mp.exclude_form_ids.map((fid) => (
                          <li key={fid}>
                            <span className="ipa-dsl text-[var(--fg)]">{fid}</span>
                            {mp.exclude_rationales[fid] ? `: ${mp.exclude_rationales[fid]}` : ""}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              ))
            )}
          </Tabs.Content>

          {/* Orthography Emendations (always shows all 3 ruling-out justifications!) */}
          <Tabs.Content value="emendations" className="flex flex-col gap-2 outline-none">
            {emendations.length === 0 ? (
              <div className="rounded border border-dashed border-[var(--border)] p-4 text-[12px] text-[var(--fg-muted)]">
                No orthography emendations recorded.
              </div>
            ) : (
              emendations.map((em) => (
                <div
                  key={em.emendation_id}
                  className="flex flex-col gap-2 rounded-md border p-3"
                  style={{
                    borderColor: "color-mix(in srgb, var(--accent-attention) 35%, transparent)",
                    backgroundColor: "var(--surface)",
                  }}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="ipa-dsl rounded bg-[var(--accent-attention-soft)] px-1.5 py-0.5 text-[11.5px] font-semibold text-[var(--accent-attention)]">
                        {em.emendation_id}
                      </span>
                      <button
                        type="button"
                        onClick={() => onSelect?.({ kind: "leaf", taxonId: em.taxon_id })}
                        className="taxon-label text-[12px] font-semibold text-[var(--fg)] hover:underline"
                      >
                        {em.taxon_id}
                      </button>
                      <span className="text-[12px] font-medium text-[var(--fg)]">
                        {em.concept_id}
                      </span>
                      <span className="rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                        {em.error_kind}
                      </span>
                    </div>
                    <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                      {em.form_id} · rev {em.created_at_rev}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/50 px-2.5 py-1.5">
                    <IpaText
                      segments={em.original_segments}
                      morphemeChips
                      className="text-[var(--fg-muted)] line-through"
                    />
                    <ArrowRight className="h-3.5 w-3.5 text-[var(--fg-subtle)]" />
                    <IpaText
                      segments={em.emended_segments}
                      morphemeChips
                      className="font-semibold text-[var(--fg)]"
                    />
                  </div>

                  {em.rationale && (
                    <p className="text-[11.5px] text-[var(--fg-muted)]">{em.rationale}</p>
                  )}

                  <div className="grid gap-1.5 border-t border-[var(--border)] pt-2 text-[11.5px] md:grid-cols-3">
                    <div className="rounded border border-[var(--border)] bg-[var(--surface-subtle)]/40 p-2">
                      <div className="text-[10.5px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
                        1. Untouched retention
                      </div>
                      <div className="mt-0.5 text-[var(--fg-muted)]">
                        {em.ruling_out_untouched_retention || "—"}
                      </div>
                    </div>
                    <div className="rounded border border-[var(--border)] bg-[var(--surface-subtle)]/40 p-2">
                      <div className="text-[10.5px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
                        2. Unrecognized conditioning
                      </div>
                      <div className="mt-0.5 text-[var(--fg-muted)]">
                        {em.ruling_out_unrecognized_conditioning || "—"}
                      </div>
                    </div>
                    <div className="rounded border border-[var(--border)] bg-[var(--surface-subtle)]/40 p-2">
                      <div className="text-[10.5px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
                        3. Borrowing or analogy
                      </div>
                      <div className="mt-0.5 text-[var(--fg-muted)]">
                        {em.ruling_out_borrowing_or_analogy || "—"}
                      </div>
                    </div>
                  </div>
                </div>
              ))
            )}
          </Tabs.Content>

          {/* Paradigms */}
          {includeParadigms && (
            <Tabs.Content value="paradigms" className="flex flex-col gap-2 outline-none">
              {filteredParadigms.length === 0 ? (
                <div className="rounded border border-dashed border-[var(--border)] p-4 text-[12px] text-[var(--fg-muted)]">
                  No inflectional paradigms match the current filter.
                </div>
              ) : (
                filteredParadigms.map((p) => (
                  <div
                    key={`${p.variety_id}-${p.concept_id}`}
                    className="flex flex-col gap-2 rounded-md border border-[var(--border)] bg-[var(--surface)] p-3"
                  >
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => onSelect?.({ kind: "leaf", taxonId: p.variety_id })}
                          className="taxon-label text-[12.5px] font-semibold text-[var(--fg)] hover:underline"
                        >
                          {p.variety_id}
                        </button>
                        <span className="text-[12.5px] font-medium text-[var(--fg)]">
                          {p.concept_id}
                        </span>
                      </div>
                      <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                        {p.cells.length} cells
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 md:grid-cols-4">
                      {p.cells.map((cell) => (
                        <div
                          key={cell.cell_form_id}
                          className="flex flex-col gap-0.5 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/50 px-2 py-1"
                        >
                          <div className="flex items-center justify-between gap-1 text-[10px] text-[var(--fg-subtle)]">
                            <span className="ipa-dsl">{cell.cell_id}</span>
                            {cell.is_citation && (
                              <span className="rounded border border-[var(--border)] bg-[var(--surface)] px-1 text-[9.5px] text-[var(--fg-muted)]">
                                cite
                              </span>
                            )}
                          </div>
                          <IpaText segments={cell.segments} className="text-[12.5px]" />
                        </div>
                      ))}
                    </div>
                  </div>
                ))
              )}
            </Tabs.Content>
          )}
        </div>
      </Tabs.Root>
    </div>
  );
}
