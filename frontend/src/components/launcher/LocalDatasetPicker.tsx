import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Database,
  RefreshCw,
  Search,
} from "lucide-react";
import { apiClient, ApiError } from "@/lib/apiClient";
import type {
  DatasetInspectResponse,
  LocalDatasetEntryDTO,
} from "@/types/api";
import {
  computeInitialSelectedTaxa,
  DatasetLanguageSelector,
} from "./DatasetLanguageSelector";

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
        const resolvedTaxa =
          opts.taxa !== null ? opts.taxa : computeInitialSelectedTaxa(res);
        onSelectionChange({
          datasetPath: path,
          entry,
          inspect: res,
          selectedTaxa: resolvedTaxa,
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

  const showLanguageSelector =
    Boolean(inspect) &&
    Boolean(selectedPath) &&
    inspect!.dataset_path === selectedPath &&
    (inspect!.varieties.length > 2 ||
      Boolean(inspect!.needs_taxon_selection) ||
      inspect!.total_available_taxa > 15 ||
      inspect!.total_available_concepts > 300);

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

      {/* Always-available collapsible Language Selector (> 2 taxa) + Large-Dataset Subsetter */}
      {showLanguageSelector && inspect && selectedPath && (
        <DatasetLanguageSelector
          inspect={inspect}
          selectedTaxa={selectedTaxa}
          selectedConcepts={selectedConcepts}
          topKConcepts={topKConcepts}
          onApplySelection={(opts) => {
            void runInspect(activeEntry, selectedPath, opts);
          }}
        />
      )}
    </div>
  );
}
