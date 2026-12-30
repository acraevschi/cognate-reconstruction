import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Info,
  SlidersHorizontal,
} from "lucide-react";
import type { DatasetInspectResponse } from "@/types/api";

/**
 * Determine which taxa should be excluded by default because they look like
 * reconstructed proto-languages (when at least 2 non-proto varieties remain).
 */
export function getAutoExcludedProtoTaxa(inspect: DatasetInspectResponse): string[] {
  if (inspect.auto_excluded_proto_taxa && inspect.auto_excluded_proto_taxa.length > 0) {
    return inspect.auto_excluded_proto_taxa;
  }
  const protoIds = inspect.varieties
    .filter((v) => Boolean(v.looks_like_proto))
    .map((v) => v.taxon_id);
  const nonProtoCount = inspect.varieties.length - protoIds.length;
  if (protoIds.length > 0 && nonProtoCount >= 2) {
    return protoIds;
  }
  return [];
}

/**
 * Compute initial explicit `selected_taxa` after a fresh `inspectDataset` call
 * (returns explicit non-proto list if proto varieties were auto-excluded, else null).
 */
export function computeInitialSelectedTaxa(
  inspect: DatasetInspectResponse | null,
): string[] | null {
  if (!inspect || inspect.needs_taxon_selection) return null;
  const excluded = getAutoExcludedProtoTaxa(inspect);
  if (excluded.length === 0) return null;
  const excludedSet = new Set(excluded);
  const kept = inspect.varieties
    .map((v) => v.taxon_id)
    .filter((id) => !excludedSet.has(id));
  return kept.length >= 2 ? kept : null;
}

export interface DatasetLanguageSelectorProps {
  inspect: DatasetInspectResponse;
  selectedTaxa: string[] | null;
  selectedConcepts: string[] | null;
  topKConcepts: number | null;
  onApplySelection: (opts: {
    taxa: string[] | null;
    concepts: string[] | null;
    topK: number | null;
  }) => void;
}

/**
 * Always-available collapsible Language Selector (`> 2` taxa) + Proto-Language
 * Auto-Exclusion callout + Large-Dataset Subsetter (Stage-A selection & Top-K concepts).
 *
 * - Collapsed by default on small datasets (`<= 15` taxa, `<= 300` concepts) with
 *   NO detected proto-languages.
 * - Auto-expanded whenever any variety has `looks_like_proto === true`, OR
 *   `needs_taxon_selection === true`, OR `total_available_taxa > 15` /
 *   `total_available_concepts > 300`.
 */
export function DatasetLanguageSelector({
  inspect,
  selectedTaxa,
  selectedConcepts,
  topKConcepts,
  onApplySelection,
}: DatasetLanguageSelectorProps) {
  const [varietyFilter, setVarietyFilter] = useState("");
  const [localTopK, setLocalTopK] = useState<number>(topKConcepts ?? 150);

  // Optimistic local taxa selection keyed to current dataset & parent prop reference
  // so rapid multi-clicks compose smoothly while inspect requests are in-flight.
  const [optimistic, setOptimistic] = useState<{
    datasetPath: string;
    baseProp: string[] | null;
    taxa: string[] | null;
  } | null>(null);

  const needsTaxonSelection = Boolean(inspect.needs_taxon_selection);
  const hasProtoVarieties = useMemo(
    () => inspect.varieties.some((v) => Boolean(v.looks_like_proto)),
    [inspect.varieties],
  );
  const isLargeDataset =
    needsTaxonSelection ||
    inspect.total_available_taxa > 15 ||
    inspect.total_available_concepts > 300;
  const shouldAutoExpand = hasProtoVarieties || isLargeDataset;
  const showLanguageChecklist = needsTaxonSelection || inspect.varieties.length > 2;
  const showTopKSelector =
    inspect.total_available_concepts > 300 || topKConcepts !== null;

  const [expandedState, setExpandedState] = useState<{
    datasetPath: string;
    wasAutoExpand: boolean;
    expanded: boolean;
  }>(() => ({
    datasetPath: inspect.dataset_path,
    wasAutoExpand: shouldAutoExpand,
    expanded: shouldAutoExpand,
  }));

  // Compute current expansion synchronously so dataset switches never flash
  const isExpanded =
    expandedState.datasetPath === inspect.dataset_path
      ? !expandedState.wasAutoExpand && shouldAutoExpand
        ? true
        : expandedState.expanded
      : shouldAutoExpand;

  useEffect(() => {
    setExpandedState((prev) => {
      if (prev.datasetPath !== inspect.dataset_path) {
        return {
          datasetPath: inspect.dataset_path,
          wasAutoExpand: shouldAutoExpand,
          expanded: shouldAutoExpand,
        };
      }
      if (!prev.wasAutoExpand && shouldAutoExpand) {
        return {
          datasetPath: inspect.dataset_path,
          wasAutoExpand: true,
          expanded: true,
        };
      }
      return prev;
    });
  }, [inspect.dataset_path, shouldAutoExpand]);

  useEffect(() => {
    setVarietyFilter("");
  }, [inspect.dataset_path]);

  useEffect(() => {
    if (topKConcepts !== null) {
      setLocalTopK(topKConcepts);
    }
  }, [topKConcepts]);

  const effectiveSelectedTaxa =
    optimistic &&
    optimistic.datasetPath === inspect.dataset_path &&
    optimistic.baseProp === selectedTaxa
      ? optimistic.taxa
      : selectedTaxa;

  const defaultExcludedProtos = useMemo(
    () => new Set(getAutoExcludedProtoTaxa(inspect)),
    [inspect],
  );

  const activeTaxaSet = useMemo(() => {
    if (effectiveSelectedTaxa !== null) {
      return new Set(effectiveSelectedTaxa);
    }
    if (needsTaxonSelection) {
      return new Set<string>();
    }
    return new Set(
      inspect.varieties
        .map((v) => v.taxon_id)
        .filter((id) => !defaultExcludedProtos.has(id)),
    );
  }, [effectiveSelectedTaxa, needsTaxonSelection, inspect.varieties, defaultExcludedProtos]);

  const excludedProtoVarieties = useMemo(() => {
    if (needsTaxonSelection) return [];
    return inspect.varieties.filter(
      (v) => Boolean(v.looks_like_proto) && !activeTaxaSet.has(v.taxon_id),
    );
  }, [inspect.varieties, needsTaxonSelection, activeTaxaSet]);

  const filteredVarieties = useMemo(() => {
    const q = varietyFilter.trim().toLowerCase();
    if (!q) return inspect.varieties;
    return inspect.varieties.filter(
      (v) =>
        v.taxon_id.toLowerCase().includes(q) ||
        (v.name && v.name.toLowerCase().includes(q)) ||
        (v.glottocode && v.glottocode.toLowerCase().includes(q)),
    );
  }, [inspect.varieties, varietyFilter]);

  const MAX_RENDERED_VARIETIES = 200;
  const visibleVarieties = useMemo(
    () => filteredVarieties.slice(0, MAX_RENDERED_VARIETIES),
    [filteredVarieties],
  );

  const maxTopK = Math.max(10, Math.min(300, inspect.total_available_concepts || 300));
  const clampedTopK = Math.max(10, Math.min(maxTopK, localTopK));
  const topConceptPreview = inspect.top_shared_concepts.slice(0, Math.min(clampedTopK, 8));

  const totalVarieties = inspect.varieties.length;
  const selectedTaxaCount = activeTaxaSet.size;
  const atMinimumTwo = !needsTaxonSelection && selectedTaxaCount <= 2;

  if (!showLanguageChecklist && !showTopKSelector) {
    return null;
  }

  const commitTaxa = (nextList: string[], triggerInspect: boolean) => {
    // CRITICAL: When proto varieties exist, NEVER collapse to `null` when all are checked;
    // backend treats `selected_taxa: null` as "auto-exclude proto taxa"!
    const isAll = nextList.length === totalVarieties;
    const wireTaxa = isAll && !hasProtoVarieties && !needsTaxonSelection ? null : nextList;

    setOptimistic({
      datasetPath: inspect.dataset_path,
      baseProp: selectedTaxa,
      taxa: wireTaxa,
    });

    if (triggerInspect) {
      onApplySelection({
        taxa: wireTaxa,
        concepts: selectedConcepts,
        topK: inspect.total_available_concepts > 300 ? clampedTopK : topKConcepts,
      });
    }
  };

  const handleToggleTaxon = (taxonId: string) => {
    const next = new Set(activeTaxaSet);
    if (next.has(taxonId)) {
      if (!needsTaxonSelection && next.size <= 2) return; // WordlistInput requires >= 2 taxa
      next.delete(taxonId);
    } else {
      next.add(taxonId);
    }
    // Preserve stable variety ordering from inspect.varieties
    const nextList = inspect.varieties
      .map((v) => v.taxon_id)
      .filter((id) => next.has(id));
    // Append any IDs not in inspect.varieties (defensive)
    for (const id of next) {
      if (!nextList.includes(id)) nextList.push(id);
    }

    if (needsTaxonSelection) {
      commitTaxa(nextList, nextList.length >= 2);
      return;
    }

    commitTaxa(nextList, true);
  };

  const handlePresetTaxa = (mode: "all" | "nonProto" | "first8" | "first15") => {
    let nextList: string[];
    if (mode === "all") {
      nextList = inspect.varieties.map((v) => v.taxon_id);
    } else if (mode === "nonProto") {
      const nonProto = inspect.varieties
        .filter((v) => !v.looks_like_proto)
        .map((v) => v.taxon_id);
      nextList = nonProto.length >= 2 ? nonProto : inspect.varieties.map((v) => v.taxon_id);
    } else {
      const count = mode === "first8" ? 8 : 15;
      const nonProto = inspect.varieties.filter((v) => !v.looks_like_proto);
      const pool = nonProto.length >= count ? nonProto : inspect.varieties;
      nextList = pool.slice(0, count).map((v) => v.taxon_id);
    }
    commitTaxa(nextList, nextList.length >= 2);
  };

  const handleApplyTopK = (k: number) => {
    const bounded = Math.max(10, Math.min(maxTopK, k));
    setLocalTopK(bounded);
    const topIds = inspect.top_shared_concepts.slice(0, bounded).map((c) => c.concept_id);
    const taxaToSend =
      effectiveSelectedTaxa !== null
        ? effectiveSelectedTaxa
        : hasProtoVarieties && !needsTaxonSelection
          ? Array.from(activeTaxaSet)
          : null;
    onApplySelection({
      taxa: taxaToSend,
      concepts: topIds.length >= bounded && bounded >= 10 ? topIds : null,
      topK: bounded,
    });
  };

  const excludedProtoBannerText = (() => {
    if (excludedProtoVarieties.length === 0) return null;
    const names = excludedProtoVarieties.map((v) => v.taxon_id);
    if (names.length === 1) {
      return `Excluded ${names[0]} (looks like a proto-language — re-check to include)`;
    }
    return `Excluded ${names.join(", ")} (look like proto-languages — re-check to include)`;
  })();

  const toggleExpanded = () => {
    setExpandedState({
      datasetPath: inspect.dataset_path,
      wasAutoExpand: shouldAutoExpand,
      expanded: !isExpanded,
    });
  };

  return (
    <div
      className="rounded-md border border-[var(--border-strong)] bg-[var(--surface-subtle)]/45"
      data-testid={isLargeDataset ? "large-dataset-subsetter" : "dataset-language-selector"}
    >
      {/* Clean 1-line Collapsible Header */}
      <button
        type="button"
        onClick={toggleExpanded}
        aria-expanded={isExpanded}
        data-testid="language-selector-toggle"
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left transition-colors hover:bg-[var(--surface-subtle)]/80"
      >
        <span className="flex min-w-0 items-center gap-1.5 text-[12px] font-medium text-[var(--fg)]">
          {isExpanded ? (
            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--fg-muted)]" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[var(--fg-muted)]" aria-hidden="true" />
          )}
          {showLanguageChecklist ? (
            <span>
              Select Languages{" "}
              <span className="tabular-nums text-[var(--fg-muted)]">
                ({selectedTaxaCount}/{totalVarieties.toLocaleString()})
              </span>
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5">
              <SlidersHorizontal className="h-3.5 w-3.5 text-[var(--fg-muted)]" strokeWidth={1.6} />
              Concept Subsetting
            </span>
          )}
        </span>

        <span className="flex shrink-0 items-center gap-1.5 text-[11px]">
          {excludedProtoVarieties.length > 0 && !isExpanded && (
            <span className="rounded-full border border-[var(--accent-attention)]/45 bg-[var(--accent-attention-soft)] px-2 py-0 text-[10.5px] font-medium text-[var(--accent-attention)]">
              {excludedProtoVarieties.length} proto excluded
            </span>
          )}
          {!isExpanded &&
            excludedProtoVarieties.length === 0 &&
            showLanguageChecklist &&
            selectedTaxaCount < totalVarieties && (
              <span className="text-[var(--fg-muted)]">
                {totalVarieties - selectedTaxaCount} excluded
              </span>
            )}
          {isLargeDataset && (
            <span className="rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0 text-[10px] text-[var(--fg-muted)]">
              Large dataset
            </span>
          )}
        </span>
      </button>

      {/* Expandable Body */}
      {isExpanded && (
        <div className="space-y-3 border-t border-[var(--border)] p-3">
          {/* Guidance strip on large datasets */}
          {(isLargeDataset || selectedTaxaCount > 15) && (
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-[var(--fg-muted)]">
              <span>
                <strong className="text-[var(--fg)]">≤15</strong> single session
              </span>
              <span aria-hidden="true">·</span>
              <span>
                <strong className="text-[var(--fg)]">16–40</strong> hierarchical recommended
              </span>
              <span aria-hidden="true">·</span>
              <span
                className={
                  selectedTaxaCount > 60 ? "font-medium text-[var(--accent-attention)]" : ""
                }
              >
                <strong>&gt;60</strong> high cost/runtime warning
              </span>
            </div>
          )}

          {selectedTaxaCount > 60 && (
            <div className="flex items-start gap-1.5 rounded border border-[var(--accent-attention)]/50 bg-[var(--accent-attention-soft)] px-2 py-1.5 text-[11.5px] text-[var(--accent-attention)]">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" strokeWidth={1.7} />
              <span>
                {selectedTaxaCount} varieties selected. Consider narrowing to 15–40 varieties for
                faster hierarchical reconstruction.
              </span>
            </div>
          )}

          {/* Fast Stage-A Large Family Taxon Selection Banner (e.g., ABVD 1,400+ taxa) */}
          {needsTaxonSelection && (
            <div
              data-testid="needs-taxon-selection-banner"
              className="flex flex-wrap items-center justify-between gap-2 rounded border border-[var(--accent-focus)]/40 bg-[var(--accent-focus-soft)] px-2.5 py-2 text-[11.5px] text-[var(--fg)]"
            >
              <span>
                {inspect.info_message ||
                  `Large family (${inspect.total_available_taxa.toLocaleString()} taxa) — select 2–40 varieties to preview & validate forms.`}
              </span>
              <button
                type="button"
                onClick={() => handlePresetTaxa("first8")}
                className="shrink-0 rounded border border-[var(--accent-focus)] bg-[var(--surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--accent-focus)] transition-colors hover:bg-[var(--accent-focus)] hover:text-white"
              >
                Pick first 8
              </button>
            </div>
          )}

          {/* Calm Amber Callout Banner when >= 1 proto-language is currently excluded */}
          {excludedProtoBannerText && (
            <div
              role="status"
              data-testid="excluded-proto-callout"
              className="flex items-start gap-2 rounded border border-[var(--accent-attention)]/45 bg-[var(--accent-attention-soft)] px-2.5 py-1.5 text-[11.5px] text-[var(--accent-attention)]"
            >
              <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
              <span>{excludedProtoBannerText}</span>
            </div>
          )}

          {/* Variety / Language Checklist */}
          {showLanguageChecklist && totalVarieties > 0 && (
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11.5px] font-medium text-[var(--fg-muted)]">
                  {selectedTaxaCount} of {totalVarieties.toLocaleString()} selected
                  {!needsTaxonSelection && " · min 2 required"}
                </span>
                <div className="flex flex-wrap items-center gap-1.5">
                  {(needsTaxonSelection || totalVarieties > 15) && (
                    <>
                      <button
                        type="button"
                        onClick={() => handlePresetTaxa("first8")}
                        className="rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-0.5 text-[11px] text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
                      >
                        Pick first 8
                      </button>
                      <button
                        type="button"
                        onClick={() => handlePresetTaxa("first15")}
                        className="rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-0.5 text-[11px] text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
                      >
                        First 15
                      </button>
                    </>
                  )}
                  {!needsTaxonSelection &&
                    hasProtoVarieties &&
                    excludedProtoVarieties.length === 0 &&
                    totalVarieties - inspect.varieties.filter((v) => v.looks_like_proto).length >= 2 && (
                      <button
                        type="button"
                        onClick={() => handlePresetTaxa("nonProto")}
                        className="rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-0.5 text-[11px] text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
                      >
                        Exclude Proto
                      </button>
                    )}
                  {!needsTaxonSelection &&
                    totalVarieties <= 80 &&
                    selectedTaxaCount < totalVarieties && (
                      <button
                        type="button"
                        onClick={() => handlePresetTaxa("all")}
                        className="rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-0.5 text-[11px] text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
                      >
                        Select All
                      </button>
                    )}
                </div>
              </div>

              {totalVarieties > 10 && (
                <input
                  type="search"
                  value={varietyFilter}
                  onChange={(e) => setVarietyFilter(e.target.value)}
                  placeholder="Filter varieties by ID or name…"
                  aria-label="Filter varieties"
                  className="w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1 text-[12px] text-[var(--fg)] placeholder:text-[var(--fg-subtle)]"
                />
              )}

              {needsTaxonSelection && selectedTaxaCount === 1 && (
                <div className="text-[11px] text-[var(--fg-muted)]">
                  Select at least 1 more variety (minimum 2) to load and validate forms.
                </div>
              )}

              {atMinimumTwo && (
                <div
                  role="status"
                  className="text-[11px] text-[var(--fg-muted)]"
                  data-testid="min-languages-hint"
                >
                  At least 2 languages must remain selected — check another language before
                  unchecking these.
                </div>
              )}

              <div className="grid max-h-44 grid-cols-1 gap-1 overflow-y-auto rounded border border-[var(--border)] bg-[var(--bg)] p-2 sm:grid-cols-2">
                {visibleVarieties.map((v) => {
                  const checked = activeTaxaSet.has(v.taxon_id);
                  const lockUncheck = checked && atMinimumTwo;
                  return (
                    <label
                      key={v.taxon_id}
                      title={
                        lockUncheck
                          ? "At least 2 languages must remain selected"
                          : v.name && v.name !== v.taxon_id
                            ? v.name
                            : v.taxon_id
                      }
                      className={`flex items-center justify-between gap-2 rounded px-1.5 py-1 text-[11.5px] ${
                        lockUncheck
                          ? "cursor-not-allowed opacity-85"
                          : "cursor-pointer hover:bg-[var(--surface-subtle)]"
                      }`}
                    >
                      <span className="flex min-w-0 items-center gap-1.5">
                        <input
                          type="checkbox"
                          checked={checked}
                          disabled={lockUncheck}
                          onChange={() => handleToggleTaxon(v.taxon_id)}
                          className="h-3.5 w-3.5 shrink-0"
                        />
                        <span className="truncate font-mono text-[11px] text-[var(--fg)]">
                          {v.taxon_id}
                        </span>
                        {v.looks_like_proto && (
                          <span
                            data-testid={`proto-badge-${v.taxon_id}`}
                            className="shrink-0 rounded-full border border-[var(--accent-attention)]/45 bg-[var(--accent-attention-soft)] px-1.5 py-0 text-[9.5px] font-semibold leading-4 text-[var(--accent-attention)]"
                            title={
                              v.is_historical
                                ? "Marked as historical/proto-language in dataset metadata"
                                : "Name matches a proto-language"
                            }
                          >
                            Proto
                          </span>
                        )}
                        {v.name && v.name !== v.taxon_id && (
                          <span className="truncate text-[var(--fg-muted)]">{v.name}</span>
                        )}
                      </span>
                      {v.concept_count > 0 && (
                        <span className="shrink-0 tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                          {v.concept_count}c
                        </span>
                      )}
                    </label>
                  );
                })}
              </div>

              {filteredVarieties.length > MAX_RENDERED_VARIETIES && (
                <div className="text-[10.5px] text-[var(--fg-subtle)]">
                  Showing first {MAX_RENDERED_VARIETIES} of{" "}
                  {filteredVarieties.length.toLocaleString()} matching varieties — type above to
                  narrow.
                </div>
              )}
            </div>
          )}

          {/* Top-K Shared-Concept Selector (10..300) */}
          {showTopKSelector && (
            <div className="space-y-1.5 border-t border-[var(--border)] pt-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label
                  htmlFor="topk-concepts-number"
                  className="text-[11.5px] font-medium text-[var(--fg)]"
                >
                  Top-K Shared Concepts (ranked by taxon coverage)
                </label>
                <span className="tabular-nums text-[11px] text-[var(--fg-muted)]">
                  Ceiling: 300 · Available: {inspect.total_available_concepts}
                </span>
              </div>

              <div className="flex items-center gap-2.5">
                <input
                  type="range"
                  min={10}
                  max={maxTopK}
                  step={1}
                  value={clampedTopK}
                  onChange={(e) => setLocalTopK(Number(e.target.value))}
                  aria-label="Top-K shared concepts slider"
                  className="flex-1"
                />
                <input
                  id="topk-concepts-number"
                  type="number"
                  min={10}
                  max={maxTopK}
                  value={clampedTopK}
                  onChange={(e) => {
                    const n = Number(e.target.value);
                    if (!Number.isNaN(n)) setLocalTopK(n);
                  }}
                  className="w-20 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 tabular-nums text-[12px] text-[var(--fg)]"
                />
                <button
                  type="button"
                  onClick={() => handleApplyTopK(clampedTopK)}
                  className="rounded border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
                >
                  Apply
                </button>
              </div>

              {topConceptPreview.length > 0 && (
                <div className="flex flex-wrap gap-1 pt-0.5">
                  {topConceptPreview.map((c) => (
                    <span
                      key={c.concept_id}
                      className="rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5 text-[10.5px] text-[var(--fg-muted)]"
                      title={c.gloss ?? c.concept_id}
                    >
                      <span className="font-mono text-[var(--fg)]">{c.concept_id}</span>{" "}
                      <span className="tabular-nums text-[var(--fg-subtle)]">
                        {c.taxon_coverage}/{inspect.total_available_taxa || inspect.taxon_count}
                      </span>
                    </span>
                  ))}
                  {inspect.top_shared_concepts.length > topConceptPreview.length && (
                    <span className="px-1 py-0.5 text-[10.5px] text-[var(--fg-subtle)]">
                      +{Math.min(clampedTopK, inspect.top_shared_concepts.length) - topConceptPreview.length} more
                    </span>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
