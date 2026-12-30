import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Database,
  RefreshCw,
  Search,
  SlidersHorizontal,
} from "lucide-react";
import { apiClient, ApiError } from "@/lib/apiClient";
import type {
  DatasetInspectResponse,
  LocalDatasetEntryDTO,
} from "@/types/api";

export interface LocalDatasetSelection {
  datasetPath: string;
  entry: LocalDatasetEntryDTO | null;
  inspect: DatasetInspectResponse | null;
  selectedTaxa: string[] | null;
  selectedConcepts: string[] | null;
  topKConcepts: number | null;
}

export interface LocalDatasetPickerProps {
  selectedPath: string | null;
  includeParadigms: boolean;
  paradigmsPath: string | null;
  hierarchicalThreshold: number;
  inspect: DatasetInspectResponse | null;
  selectedTaxa: string[] | null;
  selectedConcepts: string[] | null;
  topKConcepts: number | null;
  onInspectStart: () => void;
  onSelectionChange: (sel: LocalDatasetSelection) => void;
  onInspectError: (message: string) => void;
}

type SourceFilter = "all" | "synthphylo" | "cldf" | "wordlist_json" | "examples";

function getBadgeLabel(entry: LocalDatasetEntryDTO): string {
  if (entry.kind === "synthphylo_solver_input" || entry.source_root === "synthphylo") {
    return "synthphylo";
  }
  if (entry.source_root === "examples") return "examples";
  if (entry.kind === "cldf") return "cldf";
  if (entry.kind === "wordlist_json") return "wordlist_json";
  return entry.kind;
}

function matchesSourceFilter(entry: LocalDatasetEntryDTO, filter: SourceFilter): boolean {
  if (filter === "all") return true;
  if (filter === "synthphylo") {
    return entry.source_root === "synthphylo" || entry.kind === "synthphylo_solver_input";
  }
  if (filter === "examples") return entry.source_root === "examples";
  if (filter === "cldf") return entry.kind === "cldf";
  if (filter === "wordlist_json") return entry.kind === "wordlist_json";
  return true;
}

/**
 * Lazy-indexed local dataset picker with variety checklist & Top-K shared-concept
 * selector for large Lexibank/CLDF repositories (§6.1.1).
 */
export function LocalDatasetPicker({
  selectedPath,
  includeParadigms,
  paradigmsPath,
  hierarchicalThreshold,
  inspect,
  selectedTaxa,
  selectedConcepts,
  topKConcepts,
  onInspectStart,
  onSelectionChange,
  onInspectError,
}: LocalDatasetPickerProps) {
  const [datasets, setDatasets] = useState<LocalDatasetEntryDTO[]>([]);
  const [roots, setRoots] = useState<string[]>([]);
  const [loadingList, setLoadingList] = useState(false);
  const [listError, setListError] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [sourceFilter, setSourceFilter] = useState<SourceFilter>("all");
  const [varietyFilter, setVarietyFilter] = useState("");
  const [localTopK, setLocalTopK] = useState<number>(topKConcepts ?? 150);
  const [draftTaxa, setDraftTaxa] = useState<string[]>([]);

  const hasLoadedRef = useRef(false);
  const inspectSeqRef = useRef(0);
  const abortControllerRef = useRef<AbortController | null>(null);

  // Abort any in-flight inspect request on unmount
  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  const loadList = useCallback(async () => {
    setLoadingList(true);
    setListError(null);
    try {
      const res = await apiClient.listLocalDatasets();
      setDatasets(res.datasets);
      setRoots(res.roots);
    } catch (err) {
      setListError(err instanceof ApiError ? err.detail : String(err));
    } finally {
      setLoadingList(false);
    }
  }, []);

  // Lazy-load only when this picker mounts (i.e. Local Datasets tab opened).
  useEffect(() => {
    if (!hasLoadedRef.current) {
      hasLoadedRef.current = true;
      void loadList();
    }
  }, [loadList]);

  useEffect(() => {
    if (topKConcepts !== null) {
      setLocalTopK(topKConcepts);
    }
  }, [topKConcepts]);

  // Sync local draft taxa when switching dataset or receiving validated selection
  useEffect(() => {
    if (selectedTaxa !== null) {
      setDraftTaxa(selectedTaxa);
    } else if (inspect?.needs_taxon_selection) {
      setDraftTaxa([]);
    }
  }, [selectedPath, selectedTaxa, inspect?.needs_taxon_selection]);

  const runInspect = useCallback(
    async (
      entry: LocalDatasetEntryDTO | null,
      path: string,
      opts: {
        taxa: string[] | null;
        concepts: string[] | null;
        topK: number | null;
      },
    ) => {
      // Immediately cancel any previous in-flight inspection (e.g., ABVD) on dataset switch
      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      const reqId = ++inspectSeqRef.current;
      onInspectStart();
      try {
        const res = await apiClient.inspectDataset(
          {
            dataset_path: path,
            include_paradigms: includeParadigms,
            paradigms_path: paradigmsPath,
            selected_taxa: opts.taxa && opts.taxa.length > 0 ? opts.taxa : null,
            selected_concepts: opts.concepts && opts.concepts.length > 0 ? opts.concepts : null,
            top_k_concepts: opts.topK,
            hierarchical_threshold: hierarchicalThreshold,
          },
          { signal: controller.signal },
        );
        if (controller.signal.aborted || reqId !== inspectSeqRef.current) return;
        onSelectionChange({
          datasetPath: path,
          entry,
          inspect: res,
          selectedTaxa: opts.taxa,
          selectedConcepts: opts.concepts,
          topKConcepts: opts.topK,
        });
      } catch (err) {
        if (
          controller.signal.aborted ||
          reqId !== inspectSeqRef.current ||
          (err instanceof Error && err.name === "AbortError")
        ) {
          return;
        }
        onInspectError(err instanceof ApiError ? err.detail : String(err));
      }
    },
    [
      hierarchicalThreshold,
      includeParadigms,
      onInspectError,
      onInspectStart,
      onSelectionChange,
      paradigmsPath,
    ],
  );

  const filteredDatasets = useMemo(() => {
    const q = search.trim().toLowerCase();
    return datasets.filter((d) => {
      if (!matchesSourceFilter(d, sourceFilter)) return false;
      if (!q) return true;
      return (
        d.name.toLowerCase().includes(q) ||
        d.id.toLowerCase().includes(q) ||
        d.path.toLowerCase().includes(q)
      );
    });
  }, [datasets, search, sourceFilter]);

  const activeEntry = useMemo(
    () => datasets.find((d) => d.path === selectedPath) ?? null,
    [datasets, selectedPath],
  );

  const needsTaxonSelection = Boolean(inspect?.needs_taxon_selection);

  const showSubsetter =
    Boolean(inspect) &&
    inspect!.dataset_path === selectedPath &&
    (needsTaxonSelection ||
      inspect!.total_available_taxa > 15 ||
      inspect!.total_available_concepts > 300);

  const activeTaxaSet = useMemo(() => {
    if (!inspect) return new Set<string>();
    if (needsTaxonSelection) return new Set(draftTaxa);
    if (selectedTaxa !== null) return new Set(selectedTaxa);
    return new Set(inspect.varieties.map((v) => v.taxon_id));
  }, [inspect, needsTaxonSelection, draftTaxa, selectedTaxa]);

  const filteredVarieties = useMemo(() => {
    if (!inspect) return [];
    const q = varietyFilter.trim().toLowerCase();
    if (!q) return inspect.varieties;
    return inspect.varieties.filter(
      (v) =>
        v.taxon_id.toLowerCase().includes(q) ||
        (v.name && v.name.toLowerCase().includes(q)),
    );
  }, [inspect, varietyFilter]);

  const MAX_RENDERED_VARIETIES = 200;
  const visibleVarieties = useMemo(
    () => filteredVarieties.slice(0, MAX_RENDERED_VARIETIES),
    [filteredVarieties],
  );

  const maxTopK = inspect
    ? Math.max(10, Math.min(300, inspect.total_available_concepts || 300))
    : 300;
  const clampedTopK = Math.max(10, Math.min(maxTopK, localTopK));

  const selectedTaxaCount = activeTaxaSet.size;
  const topConceptPreview = inspect?.top_shared_concepts.slice(0, Math.min(clampedTopK, 8)) ?? [];

  const handleToggleTaxon = (taxonId: string) => {
    if (!inspect || !selectedPath) return;
    const next = new Set(activeTaxaSet);
    if (next.has(taxonId)) {
      if (!needsTaxonSelection && next.size <= 2) return; // WordlistInput requires >= 2 taxa
      next.delete(taxonId);
    } else {
      next.add(taxonId);
    }
    const nextList = Array.from(next);

    if (needsTaxonSelection) {
      setDraftTaxa(nextList);
      if (nextList.length >= 2) {
        void runInspect(activeEntry, selectedPath, {
          taxa: nextList,
          concepts: selectedConcepts,
          topK: inspect.total_available_concepts > 300 ? clampedTopK : topKConcepts,
        });
      }
      return;
    }

    const isAll = nextList.length === inspect.varieties.length;
    void runInspect(activeEntry, selectedPath, {
      taxa: isAll ? null : nextList,
      concepts: selectedConcepts,
      topK: inspect.total_available_concepts > 300 ? clampedTopK : topKConcepts,
    });
  };

  const handlePresetTaxa = (mode: "all" | "first8" | "first15") => {
    if (!inspect || !selectedPath) return;
    const taxa =
      mode === "all"
        ? null
        : inspect.varieties
            .slice(0, mode === "first8" ? 8 : 15)
            .map((v) => v.taxon_id);
    if (taxa) setDraftTaxa(taxa);
    void runInspect(activeEntry, selectedPath, {
      taxa,
      concepts: selectedConcepts,
      topK: inspect.total_available_concepts > 300 ? clampedTopK : topKConcepts,
    });
  };

  const handleApplyTopK = (k: number) => {
    if (!inspect || !selectedPath) return;
    const bounded = Math.max(10, Math.min(maxTopK, k));
    setLocalTopK(bounded);
    const topIds = inspect.top_shared_concepts.slice(0, bounded).map((c) => c.concept_id);
    void runInspect(activeEntry, selectedPath, {
      taxa: selectedTaxa,
      concepts: topIds.length >= bounded && bounded >= 10 ? topIds : null,
      topK: bounded,
    });
  };

  const sourceChips: { id: SourceFilter; label: string }[] = [
    { id: "all", label: "All" },
    { id: "synthphylo", label: "synthphylo" },
    { id: "cldf", label: "cldf" },
    { id: "wordlist_json", label: "wordlist_json" },
    { id: "examples", label: "examples" },
  ];

  return (
    <div className="space-y-3">
      {/* Search + filter chips */}
      <div className="space-y-2">
        <div className="flex items-center gap-2">
          <div className="relative flex-1">
            <Search
              className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--fg-subtle)]"
              strokeWidth={1.6}
              aria-hidden="true"
            />
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search local datasets (Lexibank, SynthPhylo, examples)…"
              aria-label="Search local datasets"
              className="w-full rounded border border-[var(--border)] bg-[var(--bg)] py-1.5 pl-8 pr-2.5 text-[12.5px] text-[var(--fg)] placeholder:text-[var(--fg-subtle)]"
            />
          </div>
          <button
            type="button"
            onClick={() => void loadList()}
            disabled={loadingList}
            className="inline-flex h-[32px] items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-2.5 text-[12px] text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)] disabled:opacity-50"
            title="Refresh local dataset index"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${loadingList ? "animate-spin" : ""}`}
              strokeWidth={1.6}
              aria-hidden="true"
            />
            Refresh
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter by source">
          {sourceChips.map((chip) => {
            const active = sourceFilter === chip.id;
            return (
              <button
                key={chip.id}
                type="button"
                aria-pressed={active}
                onClick={() => setSourceFilter(chip.id)}
                className={`rounded border px-2 py-0.5 text-[11px] font-medium transition-colors ${
                  active
                    ? "border-[var(--accent-focus)] bg-[var(--accent-focus-soft)] text-[var(--accent-focus)]"
                    : "border-[var(--border)] bg-[var(--surface)] text-[var(--fg-muted)] hover:border-[var(--border-strong)]"
                }`}
              >
                {chip.label}
              </button>
            );
          })}
          {roots.length > 0 && (
            <span className="ml-auto text-[10.5px] text-[var(--fg-subtle)]">
              {filteredDatasets.length} indexed · {roots.length} root{roots.length === 1 ? "" : "s"}
            </span>
          )}
        </div>
      </div>

      {/* Dataset list */}
      {listError ? (
        <div
          className="rounded border border-[var(--error)]/50 bg-[var(--error-soft)] px-3 py-2 text-[12px] text-[var(--error)]"
          role="alert"
        >
          Failed to index local datasets: {listError}
        </div>
      ) : loadingList && datasets.length === 0 ? (
        <div className="flex items-center gap-2 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/40 px-3 py-6 text-[12.5px] text-[var(--fg-muted)]">
          <Database className="h-4 w-4 animate-pulse" strokeWidth={1.5} aria-hidden="true" />
          Scanning configured dataset directories lazily…
        </div>
      ) : filteredDatasets.length === 0 ? (
        <div className="rounded border border-dashed border-[var(--border-strong)] px-3 py-6 text-center text-[12.5px] text-[var(--fg-muted)]">
          No local datasets matched your filter. Try uploading files or using the Custom Format Converter.
        </div>
      ) : (
        <ul
          className="max-h-52 divide-y divide-[var(--border)]/70 overflow-y-auto rounded-md border border-[var(--border)] bg-[var(--bg)]"
          role="listbox"
          aria-label="Local datasets"
        >
          {filteredDatasets.map((entry) => {
            const isSelected = entry.path === selectedPath;
            const badge = getBadgeLabel(entry);
            return (
              <li key={entry.path} role="option" aria-selected={isSelected}>
                <button
                  type="button"
                  onClick={() => {
                    void runInspect(entry, entry.path, {
                      taxa: null,
                      concepts: null,
                      topK: null,
                    });
                  }}
                  className={`flex w-full items-center justify-between gap-2 px-3 py-2 text-left transition-colors ${
                    isSelected
                      ? "bg-[var(--accent-focus-soft)]"
                      : "hover:bg-[var(--surface-subtle)]/75"
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span
                        className={`truncate text-[12.5px] font-medium ${
                          isSelected ? "text-[var(--accent-focus)]" : "text-[var(--fg)]"
                        }`}
                      >
                        {entry.name}
                      </span>
                      <span className="shrink-0 rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0 font-mono text-[10px] text-[var(--fg-muted)]">
                        {badge}
                      </span>
                      {entry.has_paradigms && (
                        <span className="shrink-0 rounded border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-1.5 py-0 text-[10px] text-[var(--fg-muted)]">
                          paradigms
                        </span>
                      )}
                    </div>
                    <div className="truncate font-mono text-[10.5px] text-[var(--fg-subtle)]">
                      {entry.path}
                    </div>
                  </div>
                  {(entry.taxon_count_hint !== null || entry.concept_count_hint !== null) && (
                    <div className="shrink-0 text-right tabular-nums text-[11px] text-[var(--fg-muted)]">
                      {entry.taxon_count_hint !== null && `${entry.taxon_count_hint}t`}
                      {entry.taxon_count_hint !== null && entry.concept_count_hint !== null && " · "}
                      {entry.concept_count_hint !== null && `${entry.concept_count_hint}c`}
                    </div>
                  )}
                </button>
              </li>
            );
          })}
        </ul>
      )}

      {/* Large-dataset subsetting controls (varieties + Top-K shared concepts) */}
      {showSubsetter && inspect && (
        <div
          className="space-y-3 rounded-md border border-[var(--border-strong)] bg-[var(--surface-subtle)]/45 p-3"
          data-testid="large-dataset-subsetter"
        >
          <div className="flex items-center gap-1.5 text-[12px] font-medium text-[var(--fg)]">
            <SlidersHorizontal className="h-3.5 w-3.5 text-[var(--fg-muted)]" strokeWidth={1.6} />
            Large Dataset Subsetting
          </div>

          {/* Guidance strip */}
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

          {selectedTaxaCount > 60 && (
            <div className="flex items-start gap-1.5 rounded border border-[var(--accent-attention)]/50 bg-[var(--accent-attention-soft)] px-2 py-1.5 text-[11.5px] text-[var(--accent-attention)]">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" strokeWidth={1.7} />
              <span>
                {selectedTaxaCount} varieties selected. Consider narrowing to 15–40 varieties for faster hierarchical reconstruction.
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
                className="shrink-0 rounded border border-[var(--accent-focus)] bg-[var(--surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--accent-focus)] hover:bg-[var(--accent-focus)] hover:text-white transition-colors"
              >
                Pick first 8
              </button>
            </div>
          )}

          {/* Variety checklist */}
          {(needsTaxonSelection || inspect.total_available_taxa > 15) && inspect.varieties.length > 0 && (
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11.5px] font-medium text-[var(--fg)]">
                  Varieties ({selectedTaxaCount} of {inspect.varieties.length.toLocaleString()} selected)
                </span>
                <div className="flex items-center gap-1.5">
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
                  {!needsTaxonSelection && inspect.varieties.length <= 80 && (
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
              <input
                type="search"
                value={varietyFilter}
                onChange={(e) => setVarietyFilter(e.target.value)}
                placeholder="Filter varieties by ID or name…"
                aria-label="Filter varieties"
                className="w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1 text-[12px] text-[var(--fg)] placeholder:text-[var(--fg-subtle)]"
              />
              {needsTaxonSelection && selectedTaxaCount === 1 && (
                <div className="text-[11px] text-[var(--fg-muted)]">
                  Select at least 1 more variety (minimum 2) to load and validate forms.
                </div>
              )}
              <div className="grid max-h-40 grid-cols-1 gap-1 overflow-y-auto rounded border border-[var(--border)] bg-[var(--bg)] p-2 sm:grid-cols-2">
                {visibleVarieties.map((v) => {
                  const checked = activeTaxaSet.has(v.taxon_id);
                  return (
                    <label
                      key={v.taxon_id}
                      className="flex cursor-pointer items-center justify-between gap-2 rounded px-1.5 py-1 text-[11.5px] hover:bg-[var(--surface-subtle)]"
                    >
                      <span className="flex min-w-0 items-center gap-1.5">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => handleToggleTaxon(v.taxon_id)}
                          className="h-3.5 w-3.5 shrink-0"
                        />
                        <span className="truncate font-mono text-[11px] text-[var(--fg)]">
                          {v.taxon_id}
                        </span>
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
                  {filteredVarieties.length.toLocaleString()} matching varieties — type above to narrow.
                </div>
              )}
            </div>
          )}

          {/* Top-K Shared-Concept Selector (10..300) */}
          {(inspect.total_available_concepts > 300 || inspect.top_shared_concepts.length > 0) && (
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
