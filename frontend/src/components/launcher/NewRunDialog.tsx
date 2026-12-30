import { useEffect, useId, useRef, useState, type FormEvent, type MouseEvent } from "react";
import {
  ChevronDown,
  ChevronRight,
  Database,
  FileCode2,
  Loader2,
  Play,
  Radar,
  Upload,
  X,
  XCircle,
} from "lucide-react";
import { apiClient, ApiError } from "@/lib/apiClient";
import type {
  CreateRunResponse,
  DatasetInspectResponse,
  DatasetUploadResponse,
  ProviderPreset,
} from "@/types/api";
import { CustomFormatConverterDrawer } from "./CustomFormatConverterDrawer";
import { DatasetPreviewPanel } from "./DatasetPreviewPanel";
import { LocalDatasetPicker, type LocalDatasetSelection } from "./LocalDatasetPicker";
import { UploadDropzone } from "./UploadDropzone";

export interface NewRunInitialConfig {
  runName?: string;
  model?: string;
  preset?: ProviderPreset | null;
  apiBase?: string;
  datasetPath?: string | null;
}

export interface NewRunDialogProps {
  open: boolean;
  initialConfig?: NewRunInitialConfig | null;
  onClose: () => void;
  onRunCreated: (run: CreateRunResponse) => void;
}

type SourceTab = "local" | "upload" | "convert";
type ReasoningEffortChoice = "auto" | "off" | "low" | "medium" | "high";

interface ModelPreset {
  id: string;
  label: string;
  provider: string;
  backendPreset: ProviderPreset | null;
  model: string;
  subtitle: string;
  apiBase?: string;
  isLocal?: boolean;
}

const MODEL_PRESETS: ModelPreset[] = [
  {
    id: "anthropic-sonnet-4-5",
    label: "Claude Sonnet 4.5",
    provider: "Anthropic",
    backendPreset: "anthropic",
    model: "claude-sonnet-4-5",
    subtitle: "claude-sonnet-4-5",
  },
  {
    id: "openai-gpt-5",
    label: "GPT-5",
    provider: "OpenAI",
    backendPreset: "openai",
    model: "gpt-5",
    subtitle: "gpt-5",
  },
  {
    id: "gemini-2-5-pro",
    label: "Gemini 2.5 Pro",
    provider: "Gemini",
    backendPreset: "gemini",
    model: "gemini-2.5-pro",
    subtitle: "gemini-2.5-pro",
  },
  {
    id: "lm-studio-local",
    label: "LM Studio (local)",
    provider: "Local",
    backendPreset: "lm-studio",
    model: "",
    subtitle: "127.0.0.1:1234/v1",
    apiBase: "http://127.0.0.1:1234/v1",
    isLocal: true,
  },
  {
    id: "unsloth-studio-local",
    label: "Unsloth Studio (local)",
    provider: "Local",
    backendPreset: "unsloth-studio",
    model: "",
    subtitle: "127.0.0.1:8000/v1",
    apiBase: "http://127.0.0.1:8000/v1",
    isLocal: true,
  },
  {
    id: "custom",
    label: "Custom Model",
    provider: "Custom",
    backendPreset: null,
    model: "",
    subtitle: "specify below",
  },
];

/**
 * Unified "New Run" modal using native `<dialog closedby="any">` with Safari
 * bounding-box light-dismiss fallback (§6.1 & Modern Web Guidance).
 */
export function NewRunDialog({ open, initialConfig = null, onClose, onRunCreated }: NewRunDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const statusId = useId();

  // Source tab + inline converter drawer
  const [sourceTab, setSourceTab] = useState<SourceTab>("local");
  const [converterDrawerOpen, setConverterDrawerOpen] = useState(false);

  // Provisioned dataset state
  const [datasetPath, setDatasetPath] = useState<string | null>(null);
  const [inspect, setInspect] = useState<DatasetInspectResponse | null>(null);
  const [inspectLoading, setInspectLoading] = useState(false);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [selectedTaxa, setSelectedTaxa] = useState<string[] | null>(null);
  const [selectedConcepts, setSelectedConcepts] = useState<string[] | null>(null);
  const [topKConcepts, setTopKConcepts] = useState<number | null>(null);
  const [datasetUpload, setDatasetUpload] = useState<DatasetUploadResponse | null>(null);
  const [paradigmsUpload, setParadigmsUpload] = useState<DatasetUploadResponse | null>(null);

  // Run configuration state
  const [runName, setRunName] = useState("");
  const [presetId, setPresetId] = useState<string>(MODEL_PRESETS[0].id);
  const [modelInput, setModelInput] = useState<string>(MODEL_PRESETS[0].model);
  const [apiBase, setApiBase] = useState("");
  const [detectedModels, setDetectedModels] = useState<string[]>([]);
  const [loadedLocalModels, setLoadedLocalModels] = useState<Set<string>>(() => new Set());
  const [detectingModels, setDetectingModels] = useState(false);
  const [detectModelsError, setDetectModelsError] = useState<string | null>(null);
  const [reasoningEffort, setReasoningEffort] = useState<ReasoningEffortChoice>("auto");
  const [includeParadigms, setIncludeParadigms] = useState(false);
  const [enableAskLinguist, setEnableAskLinguist] = useState(true);
  const [hierarchicalThreshold, setHierarchicalThreshold] = useState(15);
  const [maxTurns, setMaxTurns] = useState("120");
  const [maxCostUsd, setMaxCostUsd] = useState("");

  // Priors
  const [priorsOpen, setPriorsOpen] = useState(false);
  const [initialTreeNewick, setInitialTreeNewick] = useState("");
  const [knownLoanFormIds, setKnownLoanFormIds] = useState("");
  const [cognateClustersJson, setCognateClustersJson] = useState("");
  const [initialPriorText, setInitialPriorText] = useState("");

  // Submission & validation feedback
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [liveAnnouncement, setLiveAnnouncement] = useState("");

  const activePreset = MODEL_PRESETS.find((p) => p.id === presetId) ?? MODEL_PRESETS[0];
  const resolvedModel = modelInput.trim();
  const isLocalPreset = Boolean(activePreset.isLocal);
  const effectiveParadigmsPath =
    paradigmsUpload?.paradigms_path ?? paradigmsUpload?.staged_path ?? datasetUpload?.paradigms_path ?? null;

  // Apply initialConfig whenever opening from `[Clone & Fix Config]`
  useEffect(() => {
    if (!open || !initialConfig) return;
    if (initialConfig.runName !== undefined) setRunName(initialConfig.runName);
    if (initialConfig.preset) {
      const match = MODEL_PRESETS.find((p) => p.backendPreset === initialConfig.preset);
      if (match) {
        setPresetId(match.id);
        setApiBase(initialConfig.apiBase ?? match.apiBase ?? "");
      }
    } else if (initialConfig.model) {
      const lower = initialConfig.model.toLowerCase();
      if (lower.includes("claude")) setPresetId("anthropic-sonnet-4-5");
      else if (lower.includes("gemini")) setPresetId("gemini-2-5-pro");
      else if (lower.startsWith("gpt-")) setPresetId("openai-gpt-5");
      else if (lower.includes("mlx") || lower.includes("unsloth") || lower.startsWith("openai/")) {
        setPresetId("unsloth-studio-local");
        setApiBase(initialConfig.apiBase ?? "http://127.0.0.1:8000/v1");
      } else {
        setPresetId("custom");
      }
    }
    if (initialConfig.model !== undefined) {
      setModelInput(initialConfig.model.replace(/^openai\//, ""));
    }
    if (initialConfig.apiBase !== undefined) setApiBase(initialConfig.apiBase);
    if (initialConfig.datasetPath) setDatasetPath(initialConfig.datasetPath);
    setSubmitError(null);
    setFieldErrors({});
  }, [open, initialConfig]);

  // Keep native `<dialog>` open/close state in sync and attach `closedby="any"`.
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    dialog.setAttribute("closedby", "any");

    if (open) {
      if (!dialog.open) {
        dialog.showModal();
      }
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Safari fallback: click outside bounding box when `closedBy` is unsupported.
  const handleDialogClick = (e: MouseEvent<HTMLDialogElement>) => {
    const dialog = dialogRef.current;
    if (!dialog || "closedBy" in HTMLDialogElement.prototype) return;
    if (e.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    const inside =
      e.clientX >= rect.left &&
      e.clientX <= rect.right &&
      e.clientY >= rect.top &&
      e.clientY <= rect.bottom;
    if (!inside) {
      onClose();
    }
  };

  // Re-inspect active dataset when `includeParadigms` or `effectiveParadigmsPath` changes.
  const prevParadigmsKeyRef = useRef<string>(`${includeParadigms}|${effectiveParadigmsPath ?? ""}`);
  useEffect(() => {
    const nextKey = `${includeParadigms}|${effectiveParadigmsPath ?? ""}`;
    if (nextKey === prevParadigmsKeyRef.current) return;
    prevParadigmsKeyRef.current = nextKey;

    if (!open || !datasetPath) return;
    const controller = new AbortController();
    setInspectLoading(true);
    setInspectError(null);
    apiClient
      .inspectDataset(
        {
          dataset_path: datasetPath,
          include_paradigms: includeParadigms,
          paradigms_path: effectiveParadigmsPath,
          selected_taxa: selectedTaxa,
          selected_concepts: selectedConcepts,
          top_k_concepts: topKConcepts,
          hierarchical_threshold: hierarchicalThreshold,
        },
        { signal: controller.signal },
      )
      .then((res) => {
        if (!controller.signal.aborted) {
          setInspect(res);
          setLiveAnnouncement(
            res.valid
              ? `Validated ${res.dataset_id}: ${res.taxon_count} taxa, ${res.concept_count} concepts.`
              : `Dataset validation found ${res.errors.length} error(s).`,
          );
        }
      })
      .catch((err) => {
        if (!controller.signal.aborted && !(err instanceof Error && err.name === "AbortError")) {
          setInspectError(err instanceof ApiError ? err.detail : String(err));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setInspectLoading(false);
      });

    return () => {
      controller.abort();
    };
  }, [
    datasetPath,
    effectiveParadigmsPath,
    hierarchicalThreshold,
    includeParadigms,
    open,
    selectedConcepts,
    selectedTaxa,
    topKConcepts,
  ]);

  const handleSelectPreset = (preset: ModelPreset) => {
    setPresetId(preset.id);
    setDetectedModels([]);
    setLoadedLocalModels(new Set());
    setDetectModelsError(null);
    if (preset.isLocal) {
      setApiBase(preset.apiBase ?? "");
      // Clear default cloud model strings when switching into a local preset so user can pick/detect cleanly
      if (MODEL_PRESETS.some((p) => !p.isLocal && p.model && p.model === modelInput.trim())) {
        setModelInput("");
      }
    } else if (preset.id !== "custom") {
      setModelInput(preset.model);
      setApiBase("");
    }
    setFieldErrors((prev) => {
      const next = { ...prev };
      delete next.model;
      return next;
    });
  };

  const handleDetectLocalModels = async () => {
    setDetectingModels(true);
    setDetectModelsError(null);
    try {
      const res = await apiClient.getLocalModels({
        preset: activePreset.backendPreset,
        apiBase: apiBase.trim() || activePreset.apiBase || null,
      });
      if (!res.ok) {
        setDetectedModels([]);
        setLoadedLocalModels(new Set());
        setDetectModelsError(
          res.error || `Could not reach ${res.api_base} — ensure local server is running.`,
        );
        return;
      }
      setDetectedModels(res.models);
      setLoadedLocalModels(new Set(res.loaded_models ?? []));
      if (res.api_base && !apiBase.trim()) {
        setApiBase(res.api_base);
      }
      if (res.models.length === 0) {
        setDetectModelsError(`Server at ${res.api_base} reported 0 models.`);
      } else if (!modelInput.trim()) {
        setModelInput(res.models[0]);
      }
    } catch (err) {
      setDetectedModels([]);
      setLoadedLocalModels(new Set());
      setDetectModelsError(err instanceof ApiError ? err.detail : String(err));
    } finally {
      setDetectingModels(false);
    }
  };

  const handleLocalSelection = (sel: LocalDatasetSelection) => {
    setDatasetPath(sel.datasetPath);
    setInspect(sel.inspect);
    setSelectedTaxa(sel.selectedTaxa);
    setSelectedConcepts(sel.selectedConcepts);
    setTopKConcepts(sel.topKConcepts);
    setInspectLoading(false);
    setInspectError(null);
    setFieldErrors((prev) => {
      const next = { ...prev };
      delete next.dataset;
      return next;
    });
    if (sel.inspect) {
      setLiveAnnouncement(
        sel.inspect.valid
          ? `Loaded ${sel.inspect.dataset_id} with ${sel.inspect.taxon_count} taxa and ${sel.inspect.concept_count} concepts.`
          : `Validation issues detected for ${sel.inspect.dataset_id}.`,
      );
    }
  };

  const handleDatasetUploaded = (res: DatasetUploadResponse | null) => {
    setDatasetUpload(res);
    setInspectLoading(false);
    if (!res) {
      setDatasetPath(null);
      setInspect(null);
      return;
    }
    setDatasetPath(res.staged_path);
    setInspect(res.inspect);
    setSelectedTaxa(null);
    setSelectedConcepts(null);
    setTopKConcepts(null);
    setInspectError(res.errors.length > 0 ? res.errors.join(" ") : null);
    if (res.inspect?.has_paradigms_available) {
      setIncludeParadigms(true);
    }
    setFieldErrors((prev) => {
      const next = { ...prev };
      delete next.dataset;
      return next;
    });
  };

  const handleParadigmsUploaded = (res: DatasetUploadResponse | null) => {
    setParadigmsUpload(res);
    if (res && res.errors.length === 0) {
      setIncludeParadigms(true);
    }
  };

  const handleUseConverted = (payload: {
    datasetPath: string;
    inspect: DatasetInspectResponse | null;
  }) => {
    setDatasetPath(payload.datasetPath);
    setInspect(payload.inspect);
    setSelectedTaxa(null);
    setSelectedConcepts(null);
    setTopKConcepts(null);
    setInspectError(null);
    setConverterDrawerOpen(false);
    setSourceTab("local");
    setFieldErrors((prev) => {
      const next = { ...prev };
      delete next.dataset;
      return next;
    });
    setLiveAnnouncement(
      payload.inspect
        ? `Using converted dataset ${payload.inspect.dataset_id}.`
        : "Using converted dataset.",
    );
  };

  const validateAndBuildPriors = (): {
    priors: Record<string, unknown> | null;
    error: string | null;
  } => {
    const priors: Record<string, unknown> = {};
    const newick = initialTreeNewick.trim();
    if (newick) {
      priors.initial_tree_newick = newick;
    }
    const loans = knownLoanFormIds
      .split(/[\s,;]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (loans.length > 0) {
      priors.known_loan_form_ids = Array.from(new Set(loans));
    }
    const clustersRaw = cognateClustersJson.trim();
    if (clustersRaw) {
      try {
        const parsed = JSON.parse(clustersRaw);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          return {
            priors: null,
            error: "cognate_clusters must be a JSON object mapping cluster IDs to form ID arrays.",
          };
        }
        priors.cognate_clusters = parsed;
      } catch (err) {
        return {
          priors: null,
          error: `Invalid cognate_clusters JSON: ${(err as Error).message}`,
        };
      }
    }
    return {
      priors: Object.keys(priors).length > 0 ? priors : null,
      error: null,
    };
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setSubmitError(null);

    const errors: Record<string, string> = {};
    if (!datasetPath) {
      errors.dataset = "Select, upload, or convert a dataset before launching.";
    } else if (inspect?.needs_taxon_selection) {
      errors.dataset = "Select 2–40 varieties above to validate forms before launching.";
    } else if (inspect && !inspect.valid) {
      errors.dataset = "Resolve dataset validation errors before launching.";
    }

    if (!resolvedModel) {
      errors.model = "Provide a model identifier (or pick a preset).";
    }

    const parsedMaxTurns = maxTurns.trim() === "" ? null : Number(maxTurns);
    if (parsedMaxTurns !== null && (Number.isNaN(parsedMaxTurns) || parsedMaxTurns < 0)) {
      errors.maxTurns = "max_turns must be a non-negative integer.";
    }

    const parsedMaxCost = maxCostUsd.trim() === "" ? null : Number(maxCostUsd);
    if (parsedMaxCost !== null && (Number.isNaN(parsedMaxCost) || parsedMaxCost <= 0)) {
      errors.maxCostUsd = "max_cost_usd must be a positive number.";
    }

    if (hierarchicalThreshold < 3 || hierarchicalThreshold > 100) {
      errors.hierarchicalThreshold = "hierarchical_threshold must be between 3 and 100.";
    }

    const { priors, error: priorsErr } = validateAndBuildPriors();
    if (priorsErr) {
      errors.cognateClusters = priorsErr;
      setPriorsOpen(true);
    }

    if (Object.keys(errors).length > 0) {
      setFieldErrors(errors);
      const firstMsg = Object.values(errors)[0];
      setLiveAnnouncement(`Form error: ${firstMsg}`);
      return;
    }

    setFieldErrors({});
    setSubmitting(true);
    try {
      const trimmedBase = apiBase.trim() || null;

      const effortWire =
        reasoningEffort === "auto"
          ? null
          : reasoningEffort === "off"
            ? "none"
            : reasoningEffort;

      const res = await apiClient.createRun({
        dataset_path: datasetPath!,
        run_name: runName.trim() || null,
        model: resolvedModel,
        preset: activePreset.backendPreset,
        api_base: trimmedBase,
        provider_options: trimmedBase ? { api_base: trimmedBase } : {},
        reasoning_effort: effortWire,
        include_paradigms: includeParadigms,
        paradigms_path: effectiveParadigmsPath,
        enable_ask_linguist: enableAskLinguist,
        hierarchical_threshold: hierarchicalThreshold,
        max_turns: parsedMaxTurns,
        max_cost_usd: parsedMaxCost,
        selected_taxa: selectedTaxa && selectedTaxa.length > 0 ? selectedTaxa : null,
        selected_concepts:
          selectedConcepts && selectedConcepts.length > 0 ? selectedConcepts : null,
        partial_priors: priors,
        initial_prior_text: initialPriorText.trim() || null,
      });

      setLiveAnnouncement(`Run ${res.run_id} launched.`);
      onRunCreated(res);
      onClose();
    } catch (err) {
      const msg = err instanceof ApiError ? err.detail : String(err);
      setSubmitError(msg);
      setLiveAnnouncement(`Failed to create run: ${msg}`);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      className="workbench-dialog"
      style={
        converterDrawerOpen
          ? { maxWidth: "min(1260px, calc(100vw - 24px))", width: "100%" }
          : undefined
      }
      onClick={handleDialogClick}
      onClose={() => {
        if (open) onClose();
      }}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
    >
      <div className="flex max-h-[calc(100vh-36px)] overflow-hidden">
        {/* Main New Run form column */}
        <form
          onSubmit={(e) => void handleSubmit(e)}
          noValidate
          className={`flex min-w-0 flex-1 flex-col ${converterDrawerOpen ? "max-w-[680px]" : ""}`}
        >
          {/* Header */}
          <div className="flex shrink-0 items-center justify-between border-b border-[var(--border)] px-5 py-3">
            <div>
              <h2 id={titleId} className="text-[14.5px] font-semibold text-[var(--fg)]">
                New Reconstruction Run
              </h2>
              <p className="text-[11.5px] text-[var(--fg-muted)]">
                Provision a dataset, configure model &amp; budget caps, and launch a detached CLI session.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  if (sourceTab === "convert") {
                    setSourceTab("local");
                    setConverterDrawerOpen(true);
                  } else {
                    setConverterDrawerOpen((v) => !v);
                  }
                }}
                aria-expanded={converterDrawerOpen || sourceTab === "convert"}
                className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 text-[12px] font-medium transition-colors ${
                  converterDrawerOpen || sourceTab === "convert"
                    ? "border-[var(--accent-focus)] bg-[var(--accent-focus-soft)] text-[var(--accent-focus)]"
                    : "border-[var(--border-strong)] bg-[var(--surface-subtle)] text-[var(--fg)] hover:border-[var(--fg-muted)]"
                }`}
              >
                <FileCode2 className="h-3.5 w-3.5" strokeWidth={1.65} aria-hidden="true" />
                Convert Custom Format
              </button>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close New Run dialog"
                className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
              >
                <X className="h-4 w-4" strokeWidth={1.7} />
              </button>
            </div>
          </div>

          {/* Scrollable content */}
          <div className="flex-1 space-y-4 overflow-y-auto px-5 py-4">
            {/* Screen-reader polite live region */}
            <div id={statusId} role="status" aria-live="polite" className="visually-hidden">
              {liveAnnouncement}
            </div>

            {/* Section 1: Input Dataset Source Tabs */}
            <section className="space-y-2.5" aria-label="Dataset Source">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div
                  role="tablist"
                  aria-label="Dataset source tabs"
                  className="inline-flex rounded-md border border-[var(--border)] bg-[var(--surface-subtle)] p-0.5"
                >
                  <SourceTabButton
                    active={sourceTab === "local"}
                    onClick={() => setSourceTab("local")}
                    icon={<Database className="h-3.5 w-3.5" strokeWidth={1.6} aria-hidden="true" />}
                    label="Local Datasets"
                  />
                  <SourceTabButton
                    active={sourceTab === "upload"}
                    onClick={() => setSourceTab("upload")}
                    icon={<Upload className="h-3.5 w-3.5" strokeWidth={1.6} aria-hidden="true" />}
                    label="Upload Files"
                  />
                  <SourceTabButton
                    active={sourceTab === "convert"}
                    onClick={() => {
                      setConverterDrawerOpen(false);
                      setSourceTab("convert");
                    }}
                    icon={<FileCode2 className="h-3.5 w-3.5" strokeWidth={1.6} aria-hidden="true" />}
                    label="Convert Custom Format"
                  />
                </div>

                {/* Paradigms toggle */}
                <label className="flex cursor-pointer items-center gap-2 text-[12px]">
                  <input
                    type="checkbox"
                    checked={includeParadigms}
                    onChange={(e) => setIncludeParadigms(e.target.checked)}
                    className="h-3.5 w-3.5"
                  />
                  <span className="font-medium text-[var(--fg)]">Include Paradigms</span>
                  <span className="hidden text-[11px] text-[var(--fg-muted)] sm:inline">
                    (Off = <code>inspect_paradigms</code> unregistered, 0 prompt tokens)
                  </span>
                </label>
              </div>

              {sourceTab === "local" && (
                <LocalDatasetPicker
                  selectedPath={datasetPath}
                  includeParadigms={includeParadigms}
                  paradigmsPath={effectiveParadigmsPath}
                  hierarchicalThreshold={hierarchicalThreshold}
                  inspect={inspect}
                  selectedTaxa={selectedTaxa}
                  selectedConcepts={selectedConcepts}
                  topKConcepts={topKConcepts}
                  onInspectStart={() => {
                    setInspectLoading(true);
                    setInspectError(null);
                  }}
                  onSelectionChange={handleLocalSelection}
                  onInspectError={(msg) => {
                    setInspectLoading(false);
                    setInspectError(msg);
                  }}
                />
              )}

              {sourceTab === "upload" && (
                <UploadDropzone
                  includeParadigms={includeParadigms}
                  datasetUpload={datasetUpload}
                  paradigmsUpload={paradigmsUpload}
                  onUploadStart={() => {
                    setInspectLoading(true);
                    setInspectError(null);
                  }}
                  onDatasetUploaded={handleDatasetUploaded}
                  onParadigmsUploaded={handleParadigmsUploaded}
                  onUploadError={(msg) => {
                    setInspectLoading(false);
                    setInspectError(msg);
                  }}
                />
              )}

              {sourceTab === "convert" && (
                <CustomFormatConverterDrawer
                  embedded
                  includeParadigms={includeParadigms}
                  paradigmsPath={effectiveParadigmsPath}
                  hierarchicalThreshold={hierarchicalThreshold}
                  onUseConvertedDataset={handleUseConverted}
                />
              )}

              {fieldErrors.dataset && (
                <p className="text-[11.5px] text-[var(--error)]" role="alert">
                  {fieldErrors.dataset}
                </p>
              )}

              <DatasetPreviewPanel
                inspect={inspect}
                loading={inspectLoading}
                error={inspectError}
                hierarchicalThreshold={hierarchicalThreshold}
              />
            </section>

            {/* Section 2: Model & Provider Presets */}
            <section className="space-y-2.5 border-t border-[var(--border)] pt-3.5" aria-label="Model Configuration">
              <div className="flex items-center justify-between">
                <h3 className="text-[12.5px] font-semibold text-[var(--fg)]">
                  Model &amp; Provider
                </h3>
                <span className="text-[11px] text-[var(--fg-muted)]">
                  Full LiteLLMProvider parity
                </span>
              </div>

              <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
                {MODEL_PRESETS.map((preset) => {
                  const selected = presetId === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => handleSelectPreset(preset)}
                      className={`rounded border px-2.5 py-1.5 text-left transition-colors ${
                        selected
                          ? "border-[var(--accent-focus)] bg-[var(--accent-focus-soft)]"
                          : "border-[var(--border)] bg-[var(--surface)] hover:border-[var(--border-strong)]"
                      }`}
                    >
                      <div
                        className={`text-[12px] font-medium ${
                          selected ? "text-[var(--accent-focus)]" : "text-[var(--fg)]"
                        }`}
                      >
                        {preset.label}
                      </div>
                      <div className="truncate font-mono text-[10px] text-[var(--fg-subtle)]">
                        {preset.subtitle}
                      </div>
                    </button>
                  );
                })}
              </div>

              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                <div className="sm:col-span-2">
                  <label
                    htmlFor="new-run-model"
                    className="mb-1 block text-[11.5px] text-[var(--fg-muted)]"
                  >
                    Model Identifier *
                  </label>
                  <input
                    id="new-run-model"
                    type="text"
                    required
                    value={modelInput}
                    onChange={(e) => {
                      const nextVal = e.target.value;
                      setModelInput(nextVal);
                      // Preserve local preset selection when typing a local model ID!
                      if (!isLocalPreset && presetId !== "custom" && nextVal !== activePreset.model) {
                        setPresetId("custom");
                      }
                      if (fieldErrors.model) {
                        setFieldErrors((prev) => {
                          const next = { ...prev };
                          delete next.model;
                          return next;
                        });
                      }
                    }}
                    placeholder={
                      isLocalPreset
                        ? "e.g. mlx-community/Qwen3-30B or click Detect Models below"
                        : "e.g. claude-sonnet-4-5, gpt-5, gemini-2.5-pro"
                    }
                    aria-invalid={Boolean(fieldErrors.model)}
                    className="w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 font-mono text-[12px] text-[var(--fg)]"
                  />
                  {isLocalPreset && (
                    <p className="mt-1 text-[10.5px] text-[var(--fg-subtle)]">
                      Enter the exact model ID served by {activePreset.label} — no{" "}
                      <code className="ipa-dsl">openai/</code> prefix needed (applied automatically).
                    </p>
                  )}
                  {fieldErrors.model && (
                    <p className="mt-0.5 text-[11px] text-[var(--error)]" role="alert">
                      {fieldErrors.model}
                    </p>
                  )}
                </div>

                <div>
                  <label
                    htmlFor="new-run-reasoning"
                    className="mb-1 block text-[11.5px] text-[var(--fg-muted)]"
                  >
                    Reasoning Effort
                  </label>
                  <select
                    id="new-run-reasoning"
                    value={reasoningEffort}
                    onChange={(e) => setReasoningEffort(e.target.value as ReasoningEffortChoice)}
                    className="w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1.5 text-[12px] text-[var(--fg)]"
                  >
                    <option value="auto">auto (provider default)</option>
                    <option value="off">off</option>
                    <option value="low">low</option>
                    <option value="medium">medium</option>
                    <option value="high">high</option>
                  </select>
                </div>
              </div>

              {(presetId === "lm-studio-local" ||
                presetId === "unsloth-studio-local" ||
                presetId === "custom") && (
                <div className="space-y-2">
                  <div>
                    <label
                      htmlFor="new-run-api-base"
                      className="mb-1 block text-[11.5px] text-[var(--fg-muted)]"
                    >
                      OpenAI-Compatible API Base {isLocalPreset ? "" : "(optional)"}
                    </label>
                    <div className="flex items-center gap-2">
                      <input
                        id="new-run-api-base"
                        type="url"
                        value={apiBase}
                        onChange={(e) => setApiBase(e.target.value)}
                        placeholder={
                          presetId === "unsloth-studio-local"
                            ? "http://127.0.0.1:8000/v1"
                            : "http://127.0.0.1:1234/v1"
                        }
                        className="min-w-0 flex-1 rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 font-mono text-[12px] text-[var(--fg)]"
                      />
                      <button
                        type="button"
                        onClick={() => void handleDetectLocalModels()}
                        disabled={detectingModels}
                        className="inline-flex shrink-0 items-center gap-1.5 rounded border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-2.5 py-1.5 text-[11.5px] font-medium text-[var(--fg)] hover:border-[var(--accent-focus)] hover:text-[var(--accent-focus)] disabled:opacity-50"
                      >
                        {detectingModels ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                        ) : (
                          <Radar className="h-3.5 w-3.5" aria-hidden="true" />
                        )}
                        <span>Detect Models</span>
                      </button>
                    </div>
                  </div>

                  {detectModelsError && (
                    <p className="text-[11px] text-[var(--error)]" role="alert">
                      {detectModelsError}
                    </p>
                  )}

                  {detectedModels.length > 0 && (
                    <div className="space-y-1">
                      <div className="text-[10.5px] text-[var(--fg-muted)]">
                        Detected local models (click to select):
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {detectedModels.map((mid) => {
                          const isLoaded = loadedLocalModels.has(mid);
                          const active = modelInput.trim() === mid;
                          return (
                            <button
                              key={mid}
                              type="button"
                              onClick={() => {
                                setModelInput(mid);
                                setFieldErrors((prev) => {
                                  const next = { ...prev };
                                  delete next.model;
                                  return next;
                                });
                              }}
                              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-[11px] transition-colors ${
                                active
                                  ? "border-[var(--accent-focus)] bg-[var(--accent-focus-soft)] text-[var(--accent-focus)]"
                                  : "border-[var(--border)] bg-[var(--surface)] text-[var(--fg)] hover:border-[var(--border-strong)]"
                              }`}
                            >
                              {isLoaded && (
                                <span
                                  className="h-1.5 w-1.5 rounded-full bg-[var(--accent-focus)]"
                                  title="Currently loaded in memory"
                                />
                              )}
                              <span>{mid}</span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </section>

            {/* Section 3: Run Name, Guardrails & Budget Caps */}
            <section className="space-y-2.5 border-t border-[var(--border)] pt-3.5" aria-label="Execution and Budget Caps">
              <h3 className="text-[12.5px] font-semibold text-[var(--fg)]">
                Session Controls &amp; Budget Caps
              </h3>

              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-4">
                <div className="sm:col-span-2">
                  <label
                    htmlFor="new-run-name"
                    className="mb-1 block text-[11.5px] text-[var(--fg-muted)]"
                  >
                    Run Name (optional)
                  </label>
                  <input
                    id="new-run-name"
                    type="text"
                    value={runName}
                    onChange={(e) => setRunName(e.target.value)}
                    placeholder="Auto-generated if blank"
                    className="w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 text-[12px] text-[var(--fg)]"
                  />
                </div>

                <div>
                  <label
                    htmlFor="new-run-max-turns"
                    className="mb-1 block text-[11.5px] text-[var(--fg-muted)]"
                  >
                    Max Turns
                  </label>
                  <input
                    id="new-run-max-turns"
                    type="number"
                    min={0}
                    value={maxTurns}
                    onChange={(e) => setMaxTurns(e.target.value)}
                    aria-invalid={Boolean(fieldErrors.maxTurns)}
                    className="w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 tabular-nums text-[12px] text-[var(--fg)]"
                  />
                  {fieldErrors.maxTurns && (
                    <p className="mt-0.5 text-[11px] text-[var(--error)]">{fieldErrors.maxTurns}</p>
                  )}
                </div>

                <div>
                  <label
                    htmlFor="new-run-max-cost"
                    className="mb-1 block text-[11.5px] text-[var(--fg-muted)]"
                  >
                    Max Cost USD (optional)
                  </label>
                  <input
                    id="new-run-max-cost"
                    type="number"
                    min={0.01}
                    step={0.1}
                    value={maxCostUsd}
                    onChange={(e) => setMaxCostUsd(e.target.value)}
                    placeholder="No cap"
                    aria-invalid={Boolean(fieldErrors.maxCostUsd)}
                    className="w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 tabular-nums text-[12px] text-[var(--fg)]"
                  />
                  {fieldErrors.maxCostUsd && (
                    <p className="mt-0.5 text-[11px] text-[var(--error)]">{fieldErrors.maxCostUsd}</p>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-6 pt-1">
                <label className="flex cursor-pointer items-center gap-2 text-[12px]">
                  <input
                    type="checkbox"
                    checked={enableAskLinguist}
                    onChange={(e) => setEnableAskLinguist(e.target.checked)}
                    className="h-3.5 w-3.5"
                  />
                  <span className="font-medium text-[var(--fg)]">Enable ask_linguist (HITL)</span>
                </label>

                <div className="flex items-center gap-2 text-[12px]">
                  <label htmlFor="new-run-hier-thresh" className="text-[var(--fg-muted)]">
                    Hierarchical threshold
                  </label>
                  <input
                    id="new-run-hier-thresh"
                    type="number"
                    min={3}
                    max={100}
                    value={hierarchicalThreshold}
                    onChange={(e) => {
                      const n = Number(e.target.value);
                      if (!Number.isNaN(n)) setHierarchicalThreshold(n);
                    }}
                    aria-invalid={Boolean(fieldErrors.hierarchicalThreshold)}
                    className="w-16 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 tabular-nums text-[12px] text-[var(--fg)]"
                  />
                  <span className="text-[11px] text-[var(--fg-subtle)]">taxa</span>
                </div>
              </div>
              {fieldErrors.hierarchicalThreshold && (
                <p className="text-[11px] text-[var(--error)]">
                  {fieldErrors.hierarchicalThreshold}
                </p>
              )}
            </section>

            {/* Section 4: Pre-run Guidance & Collapsible PartialStructuredPriors */}
            <section className="space-y-2.5 border-t border-[var(--border)] pt-3.5" aria-label="Linguist Priors">
              <div>
                <label
                  htmlFor="new-run-prior-text"
                  className="mb-1 flex items-center justify-between text-[12px]"
                >
                  <span className="font-semibold text-[var(--fg)]">
                    Pre-run Linguist Guidance{" "}
                    <span className="font-normal text-[var(--fg-muted)]">(optional)</span>
                  </span>
                  <code className="text-[10.5px] text-[var(--fg-subtle)]">
                    [INITIAL_LINGUIST_PRIORS]
                  </code>
                </label>
                <div
                  className="growable-textarea-wrap"
                  data-replicated-value={initialPriorText}
                >
                  <textarea
                    id="new-run-prior-text"
                    value={initialPriorText}
                    onChange={(e) => setInitialPriorText(e.target.value)}
                    placeholder="e.g. Check Arabic/Persian borrowings in basic vocabulary; suspect *k > ʃ palatalization in northern varieties…"
                    className="growable-textarea-field rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-2 text-[12.5px] text-[var(--fg)] placeholder:text-[var(--fg-subtle)]"
                  />
                </div>
              </div>

              <div className="rounded-md border border-[var(--border)] bg-[var(--surface-subtle)]/35">
                <button
                  type="button"
                  onClick={() => setPriorsOpen((v) => !v)}
                  aria-expanded={priorsOpen}
                  className="flex w-full items-center justify-between px-3 py-2 text-left text-[12px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]/70"
                >
                  <span className="flex items-center gap-1.5">
                    {priorsOpen ? (
                      <ChevronDown className="h-3.5 w-3.5 text-[var(--fg-muted)]" />
                    ) : (
                      <ChevronRight className="h-3.5 w-3.5 text-[var(--fg-muted)]" />
                    )}
                    PartialStructuredPriors (optional human-steered hints)
                  </span>
                  <span className="font-mono text-[10.5px] text-[var(--fg-subtle)]">
                    Newick · Loans · Cognates
                  </span>
                </button>

                {priorsOpen && (
                  <div className="space-y-2.5 border-t border-[var(--border)] p-3">
                    <div>
                      <label
                        htmlFor="prior-newick"
                        className="mb-1 block text-[11.5px] text-[var(--fg-muted)]"
                      >
                        <code>initial_tree_newick</code>
                      </label>
                      <input
                        id="prior-newick"
                        type="text"
                        value={initialTreeNewick}
                        onChange={(e) => setInitialTreeNewick(e.target.value)}
                        placeholder="((L01,L04),(L02,L03));"
                        className="w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 font-mono text-[12px] text-[var(--fg)]"
                      />
                    </div>
                    <div>
                      <label
                        htmlFor="prior-loans"
                        className="mb-1 block text-[11.5px] text-[var(--fg-muted)]"
                      >
                        <code>known_loan_form_ids</code> (comma or newline separated)
                      </label>
                      <input
                        id="prior-loans"
                        type="text"
                        value={knownLoanFormIds}
                        onChange={(e) => setKnownLoanFormIds(e.target.value)}
                        placeholder="f_L01_004, f_L03_019"
                        className="w-full rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 font-mono text-[12px] text-[var(--fg)]"
                      />
                    </div>
                    <div>
                      <label
                        htmlFor="prior-cognates"
                        className="mb-1 block text-[11.5px] text-[var(--fg-muted)]"
                      >
                        <code>cognate_clusters</code> (JSON object)
                      </label>
                      <textarea
                        id="prior-cognates"
                        rows={3}
                        value={cognateClustersJson}
                        onChange={(e) => {
                          setCognateClustersJson(e.target.value);
                          if (fieldErrors.cognateClusters) {
                            setFieldErrors((prev) => {
                              const next = { ...prev };
                              delete next.cognateClusters;
                              return next;
                            });
                          }
                        }}
                        aria-invalid={Boolean(fieldErrors.cognateClusters)}
                        placeholder='{"cg1": ["f_L01_001", "f_L02_001"]}'
                        className="w-full rounded border border-[var(--border)] bg-[var(--bg)] p-2 font-mono text-[11.5px] text-[var(--fg)]"
                      />
                      {fieldErrors.cognateClusters && (
                        <p className="mt-0.5 text-[11px] text-[var(--error)]" role="alert">
                          {fieldErrors.cognateClusters}
                        </p>
                      )}
                    </div>
                  </div>
                )}
              </div>
            </section>

            {submitError && (
              <div
                className="flex items-start gap-2 rounded border border-[var(--error)]/50 bg-[var(--error-soft)] px-3 py-2 text-[12px] text-[var(--error)]"
                role="alert"
              >
                <XCircle className="mt-0.5 h-4 w-4 shrink-0" strokeWidth={1.7} aria-hidden="true" />
                <span>{submitError}</span>
              </div>
            )}
          </div>

          {/* Footer */}
          <div className="flex shrink-0 items-center justify-between border-t border-[var(--border)] bg-[var(--surface-subtle)]/40 px-5 py-3">
            <div className="truncate text-[11.5px] text-[var(--fg-muted)]">
              {datasetPath ? (
                <span>
                  Dataset: <strong className="text-[var(--fg)]">{inspect?.dataset_id ?? datasetPath}</strong>
                  {inspect && ` (${inspect.taxon_count}t · ${inspect.concept_count}c)`}
                </span>
              ) : (
                "No dataset selected yet"
              )}
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onClose}
                className="rounded border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-[12.5px] text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={submitting}
                className="inline-flex items-center gap-1.5 rounded border border-[var(--accent-focus)] bg-[var(--accent-focus)] px-4 py-1.5 text-[12.5px] font-medium text-[var(--surface)] hover:opacity-90 disabled:opacity-55"
              >
                {submitting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <Play className="h-3.5 w-3.5" strokeWidth={1.8} aria-hidden="true" />
                )}
                {submitting ? "Launching…" : "Launch Reconstruction"}
              </button>
            </div>
          </div>
        </form>

        {/* Inline side-drawer for Custom Format Converter v1 */}
        {converterDrawerOpen && (
          <div className="w-[540px] shrink-0 overflow-hidden">
            <CustomFormatConverterDrawer
              open={converterDrawerOpen}
              includeParadigms={includeParadigms}
              paradigmsPath={effectiveParadigmsPath}
              hierarchicalThreshold={hierarchicalThreshold}
              onClose={() => setConverterDrawerOpen(false)}
              onUseConvertedDataset={handleUseConverted}
            />
          </div>
        )}
      </div>
    </dialog>
  );
}

function SourceTabButton({
  active,
  onClick,
  icon,
  label,
}: {
  active: boolean;
  onClick: () => void;
  icon: React.ReactNode;
  label: string;
}) {
  return (
    <button
      type="button"
      role="tab"
      aria-selected={active}
      onClick={onClick}
      className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-[12px] font-medium transition-colors ${
        active
          ? "bg-[var(--surface)] text-[var(--fg)] shadow-xs"
          : "text-[var(--fg-muted)] hover:text-[var(--fg)]"
      }`}
    >
      {icon}
      {label}
    </button>
  );
}
