import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type MouseEvent,
} from "react";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Database,
  Eye,
  EyeOff,
  FileCode2,
  KeyRound,
  Loader2,
  Play,
  RefreshCw,
  Upload,
  WifiOff,
  X,
  XCircle,
} from "lucide-react";
import { apiClient, ApiError } from "@/lib/apiClient";
import type {
  CreateRunResponse,
  DatasetInspectResponse,
  DatasetUploadResponse,
  ProviderModelOption,
  ProviderPreset,
  ProvidersStatusResponse,
  ProviderStatusItem,
} from "@/types/api";
import { CustomFormatConverterDrawer } from "./CustomFormatConverterDrawer";
import {
  computeInitialSelectedTaxa,
  DatasetLanguageSelector,
} from "./DatasetLanguageSelector";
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

export type ProviderChoiceId =
  | "anthropic"
  | "openai"
  | "gemini"
  | "unsloth-studio"
  | "lm-studio"
  | "custom"
  | "custom-local";

interface ProviderChoiceDef {
  id: ProviderChoiceId;
  label: string;
  backendPreset: ProviderPreset | null;
  fetchProvider: ProviderPreset | null;
  isLocal: boolean;
  defaultModel: string;
  defaultApiBase: string;
  keyEnvHint: string;
  subtitle: string;
}

export const DEFAULT_UNSLOTH_API_BASE = "http://127.0.0.1:8888/v1";
export const DEFAULT_LM_STUDIO_API_BASE = "http://localhost:1234/v1";

const ONLINE_PROVIDER_CHOICES: readonly ProviderChoiceDef[] = [
  {
    id: "anthropic",
    label: "Anthropic",
    backendPreset: "anthropic",
    fetchProvider: "anthropic",
    isLocal: false,
    defaultModel: "claude-sonnet-4-5",
    defaultApiBase: "",
    keyEnvHint: "ANTHROPIC_API_KEY",
    subtitle: "Claude models",
  },
  {
    id: "openai",
    label: "OpenAI",
    backendPreset: "openai",
    fetchProvider: "openai",
    isLocal: false,
    defaultModel: "gpt-5",
    defaultApiBase: "",
    keyEnvHint: "OPENAI_API_KEY",
    subtitle: "GPT & o-series",
  },
  {
    id: "gemini",
    label: "Gemini",
    backendPreset: "gemini",
    fetchProvider: "gemini",
    isLocal: false,
    defaultModel: "gemini-2.5-pro",
    defaultApiBase: "",
    keyEnvHint: "GEMINI_API_KEY",
    subtitle: "Google Gemini",
  },
  {
    id: "unsloth-studio",
    label: "Unsloth Studio (local)",
    backendPreset: "unsloth-studio",
    fetchProvider: "unsloth-studio",
    isLocal: true,
    defaultModel: "",
    defaultApiBase: DEFAULT_UNSLOTH_API_BASE,
    keyEnvHint: "UNSLOTH_STUDIO_API_KEY",
    subtitle: "127.0.0.1:8888/v1",
  },
  {
    id: "lm-studio",
    label: "LM Studio (local)",
    backendPreset: "lm-studio",
    fetchProvider: "lm-studio",
    isLocal: true,
    defaultModel: "",
    defaultApiBase: DEFAULT_LM_STUDIO_API_BASE,
    keyEnvHint: "LM_STUDIO_API_KEY",
    subtitle: "localhost:1234/v1",
  },
  {
    id: "custom",
    label: "Custom",
    backendPreset: null,
    fetchProvider: null,
    isLocal: false,
    defaultModel: "",
    defaultApiBase: "",
    keyEnvHint: "API Key / Token",
    subtitle: "Any OpenAI-compatible endpoint",
  },
];

const OFFLINE_PROVIDER_CHOICES: readonly ProviderChoiceDef[] = [
  ONLINE_PROVIDER_CHOICES[3], // Unsloth Studio (local)
  ONLINE_PROVIDER_CHOICES[4], // LM Studio (local)
  {
    id: "custom-local",
    label: "Custom Local Server",
    backendPreset: null,
    fetchProvider: "unsloth-studio",
    isLocal: true,
    defaultModel: "",
    defaultApiBase: DEFAULT_UNSLOTH_API_BASE,
    keyEnvHint: "Local auth token",
    subtitle: "Custom localhost URL",
  },
];

function findProviderChoice(id: ProviderChoiceId): ProviderChoiceDef {
  return (
    ONLINE_PROVIDER_CHOICES.find((p) => p.id === id) ??
    OFFLINE_PROVIDER_CHOICES.find((p) => p.id === id) ??
    ONLINE_PROVIDER_CHOICES[0]
  );
}

/**
 * Unified "New Run" modal using native `<dialog closedby="any">` with Safari
 * bounding-box light-dismiss fallback (§6.1 & Modern Web Guidance).
 *
 * Features:
 * - Automatic offline detection (`GET /api/providers/status` + `navigator.onLine`)
 *   restricting cleanly to local servers with `[Retry connection]` (`?refresh=1`).
 * - Two-step Provider -> Live Searchable Model Dropdown (`POST /api/providers/models`)
 *   preserving the chosen provider even when typing arbitrary custom model IDs.
 * - Optional memory-only Session API key / Unsloth token (never saved to disk).
 */
export function NewRunDialog({
  open,
  initialConfig = null,
  onClose,
  onRunCreated,
}: NewRunDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const scrollBodyRef = useRef<HTMLDivElement>(null);
  const modelPickerRef = useRef<HTMLDivElement>(null);
  const modelInputWrapRef = useRef<HTMLDivElement>(null);
  const modelsAbortRef = useRef<AbortController | null>(null);
  const statusAbortRef = useRef<AbortController | null>(null);
  const directInspectAbortRef = useRef<AbortController | null>(null);
  const directInspectSeqRef = useRef(0);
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

  // Connectivity & Provider status state
  const [browserOnline, setBrowserOnline] = useState<boolean>(() =>
    typeof navigator === "undefined" ? true : navigator.onLine !== false,
  );
  const [providerStatus, setProviderStatus] = useState<ProvidersStatusResponse | null>(null);
  const [checkingConnection, setCheckingConnection] = useState(false);

  // Run configuration state (Two-Step Provider -> Live Model Dropdown)
  const [runName, setRunName] = useState("");
  const [providerId, setProviderId] = useState<ProviderChoiceId>("anthropic");
  const [modelInput, setModelInput] = useState<string>("claude-sonnet-4-5");
  const [modelDropdownOpen, setModelDropdownOpen] = useState(false);
  const [modelDropdownPlacement, setModelDropdownPlacement] = useState<"down" | "up">("down");
  const [apiBase, setApiBase] = useState("");
  const [sessionApiKey, setSessionApiKey] = useState("");
  const [showApiKey, setShowApiKey] = useState(false);
  const [keySectionOpen, setKeySectionOpen] = useState(false);
  const [includeAllModels, setIncludeAllModels] = useState(false);

  const [liveModels, setLiveModels] = useState<ProviderModelOption[]>([]);
  const [fetchingModels, setFetchingModels] = useState(false);
  const [fetchModelsError, setFetchModelsError] = useState<string | null>(null);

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

  const isOffline =
    !browserOnline || (providerStatus !== null && !providerStatus.internet_available);

  const visibleProviders = isOffline ? OFFLINE_PROVIDER_CHOICES : ONLINE_PROVIDER_CHOICES;
  const activeProvider = findProviderChoice(providerId);

  const statusByProvider = useMemo(() => {
    const map = new Map<ProviderPreset, ProviderStatusItem>();
    for (const item of providerStatus?.providers ?? []) {
      map.set(item.id, item);
    }
    return map;
  }, [providerStatus]);

  const activeProviderStatus = activeProvider.backendPreset
    ? statusByProvider.get(activeProvider.backendPreset) ?? null
    : null;

  const resolvedModel = modelInput.trim();
  const effectiveParadigmsPath =
    paradigmsUpload?.paradigms_path ??
    paradigmsUpload?.staged_path ??
    datasetUpload?.paradigms_path ??
    null;

  // Listen to browser online/offline transitions
  useEffect(() => {
    if (typeof window === "undefined") return;
    const onOnline = () => setBrowserOnline(true);
    const onOffline = () => setBrowserOnline(false);
    window.addEventListener("online", onOnline);
    window.addEventListener("offline", onOffline);
    return () => {
      window.removeEventListener("online", onOnline);
      window.removeEventListener("offline", onOffline);
    };
  }, []);

  // Close model dropdown on outside click & compute smart placement (flip up near modal footer)
  useEffect(() => {
    if (!modelDropdownOpen) return;
    const updatePlacement = () => {
      const inputEl = modelInputWrapRef.current;
      if (!inputEl) return;
      const inputRect = inputEl.getBoundingClientRect();
      const scrollRect = scrollBodyRef.current?.getBoundingClientRect();
      const bottomBound = scrollRect?.bottom ?? window.innerHeight;
      const topBound = scrollRect?.top ?? 0;
      const spaceBelow = bottomBound - inputRect.bottom;
      const spaceAbove = inputRect.top - topBound;
      if (spaceBelow < 248 && spaceAbove > spaceBelow) {
        setModelDropdownPlacement("up");
      } else {
        setModelDropdownPlacement("down");
      }
    };
    updatePlacement();

    const onDocClick = (e: globalThis.MouseEvent) => {
      if (
        modelPickerRef.current &&
        !modelPickerRef.current.contains(e.target as Node)
      ) {
        setModelDropdownOpen(false);
      }
    };
    const scrollEl = scrollBodyRef.current;
    document.addEventListener("mousedown", onDocClick);
    scrollEl?.addEventListener("scroll", updatePlacement, { passive: true });
    window.addEventListener("resize", updatePlacement, { passive: true });
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      scrollEl?.removeEventListener("scroll", updatePlacement);
      window.removeEventListener("resize", updatePlacement);
    };
  }, [modelDropdownOpen, liveModels.length]);

  // Abort any in-flight direct upload/converted inspect on unmount or dialog close
  useEffect(() => {
    if (!open) {
      directInspectAbortRef.current?.abort();
    }
    return () => {
      directInspectAbortRef.current?.abort();
    };
  }, [open]);

  // Fetch provider status (`GET /api/providers/status`)
  const loadProviderStatus = useCallback(async (refresh = false) => {
    statusAbortRef.current?.abort();
    const controller = new AbortController();
    statusAbortRef.current = controller;
    setCheckingConnection(true);
    try {
      const res = await apiClient.getProvidersStatus({
        refresh,
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      setProviderStatus(res);
      if (res.internet_available && typeof navigator !== "undefined" && navigator.onLine !== false) {
        setBrowserOnline(true);
      }
    } catch (err) {
      if (controller.signal.aborted || (err instanceof Error && err.name === "AbortError")) {
        return;
      }
      // Do not block dialog usage if status check fails transiently
    } finally {
      if (!controller.signal.aborted) {
        setCheckingConnection(false);
      }
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    setBrowserOnline(typeof navigator === "undefined" ? true : navigator.onLine !== false);
    void loadProviderStatus(false);
    return () => {
      statusAbortRef.current?.abort();
    };
  }, [open, loadProviderStatus]);

  // Automatically switch to a localhost provider when entering offline mode
  useEffect(() => {
    if (!open) return;
    if (isOffline && !activeProvider.isLocal) {
      const lmReachable = statusByProvider.get("lm-studio")?.reachable === true;
      const unslothReachable = statusByProvider.get("unsloth-studio")?.reachable === true;
      const nextLocal: ProviderChoiceId =
        !unslothReachable && lmReachable ? "lm-studio" : "unsloth-studio";
      const def = findProviderChoice(nextLocal);
      setProviderId(nextLocal);
      setApiBase(
        statusByProvider.get(nextLocal as ProviderPreset)?.default_api_base ||
          def.defaultApiBase,
      );
      if (
        ONLINE_PROVIDER_CHOICES.some(
          (p) => !p.isLocal && p.defaultModel && p.defaultModel === modelInput.trim(),
        )
      ) {
        setModelInput("");
      }
    } else if (!isOffline && providerId === "custom-local") {
      setProviderId("custom");
    }
  }, [open, isOffline, activeProvider.isLocal, providerId, statusByProvider, modelInput]);

  // Fetch live models via `POST /api/providers/models`
  const fetchLiveModels = useCallback(
    async (opts: {
      choiceId: ProviderChoiceId;
      overrideApiBase?: string;
      overrideApiKey?: string;
      includeAll?: boolean;
      autoSelectFirstIfEmpty?: boolean;
    }) => {
      const def = findProviderChoice(opts.choiceId);
      const targetProvider = def.fetchProvider;
      if (!targetProvider) {
        setLiveModels([]);
        setFetchModelsError(null);
        return;
      }

      modelsAbortRef.current?.abort();
      const controller = new AbortController();
      modelsAbortRef.current = controller;

      const baseToSend =
        (opts.overrideApiBase ?? "").trim() ||
        statusByProvider.get(targetProvider)?.default_api_base ||
        def.defaultApiBase ||
        null;
      const keyToSend = (opts.overrideApiKey ?? "").trim() || null;

      setFetchingModels(true);
      setFetchModelsError(null);

      try {
        const res = await apiClient.getProviderModels(
          {
            provider: targetProvider,
            api_base: def.isLocal ? baseToSend : baseToSend || undefined,
            api_key: keyToSend,
            include_all: opts.includeAll ?? false,
          },
          { signal: controller.signal },
        );
        if (controller.signal.aborted) return;

        if (!res.ok) {
          setLiveModels([]);
          setFetchModelsError(
            res.error ||
              (def.isLocal
                ? `Could not reach ${res.api_base || baseToSend || def.defaultApiBase} — ensure the local server is running.`
                : `Could not fetch models for ${def.label}.`),
          );
          return;
        }

        setLiveModels(res.models ?? []);
        setFetchModelsError(null);
        if (def.isLocal && res.api_base && !(opts.overrideApiBase ?? "").trim()) {
          setApiBase(res.api_base);
        }
        if (opts.autoSelectFirstIfEmpty && (res.models?.length ?? 0) > 0) {
          setModelInput((cur) => {
            if (cur.trim()) return cur;
            const preferred =
              res.models.find((m) => m.loaded) ??
              res.models.find((m) => m.recommended) ??
              res.models[0];
            return preferred?.id ?? cur;
          });
        }
      } catch (err) {
        if (controller.signal.aborted || (err instanceof Error && err.name === "AbortError")) {
          return;
        }
        setLiveModels([]);
        setFetchModelsError(err instanceof ApiError ? err.detail : String(err));
      } finally {
        if (!controller.signal.aborted) {
          setFetchingModels(false);
        }
      }
    },
    [statusByProvider],
  );

  // Auto-fetch live models whenever dialog opens or provider / includeAllModels changes
  useEffect(() => {
    if (!open) return;
    const def = findProviderChoice(providerId);
    if (!def.fetchProvider) {
      setLiveModels([]);
      setFetchModelsError(null);
      return;
    }
    // Avoid attempting cloud model fetch when offline
    if (isOffline && !def.isLocal) return;

    void fetchLiveModels({
      choiceId: providerId,
      overrideApiBase: def.isLocal ? apiBase || def.defaultApiBase : "",
      overrideApiKey: sessionApiKey,
      includeAll: includeAllModels,
      autoSelectFirstIfEmpty: def.isLocal,
    });

    return () => {
      modelsAbortRef.current?.abort();
    };
    // Intentionally triggered on dialog open, provider switch, offline toggle, or includeAll toggle
    // (manual typing of apiKey / apiBase uses the explicit [Fetch models] button to avoid hammering APIs per keystroke)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, providerId, isOffline, includeAllModels]);

  // Apply initialConfig whenever opening from `[Clone & Fix Config]`
  useEffect(() => {
    if (!open || !initialConfig) return;
    if (initialConfig.runName !== undefined) setRunName(initialConfig.runName);
    if (initialConfig.preset) {
      const def = findProviderChoice(initialConfig.preset);
      setProviderId(def.id);
      setApiBase(initialConfig.apiBase ?? def.defaultApiBase ?? "");
    } else if (initialConfig.model) {
      const lower = initialConfig.model.toLowerCase();
      if (lower.includes("claude")) setProviderId("anthropic");
      else if (lower.includes("gemini")) setProviderId("gemini");
      else if (lower.startsWith("gpt-") || lower.startsWith("o1") || lower.startsWith("o3")) {
        setProviderId("openai");
      } else if (
        lower.includes("mlx") ||
        lower.includes("unsloth") ||
        lower.startsWith("openai/")
      ) {
        setProviderId("unsloth-studio");
        setApiBase(initialConfig.apiBase ?? DEFAULT_UNSLOTH_API_BASE);
      } else {
        setProviderId("custom");
      }
    }
    if (initialConfig.model !== undefined) {
      setModelInput(initialConfig.model.replace(/^openai\//, "").replace(/^gemini\//, ""));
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

  const handleSelectProvider = (choice: ProviderChoiceDef) => {
    setProviderId(choice.id);
    setLiveModels([]);
    setFetchModelsError(null);
    setModelDropdownOpen(false);

    const statusInfo = choice.backendPreset
      ? statusByProvider.get(choice.backendPreset)
      : null;

    if (choice.isLocal) {
      setApiBase(statusInfo?.default_api_base || choice.defaultApiBase);
      // Clear default cloud model names when switching to local so fetched local models populate cleanly
      if (
        ONLINE_PROVIDER_CHOICES.some(
          (p) => !p.isLocal && p.defaultModel && p.defaultModel === modelInput.trim(),
        )
      ) {
        setModelInput("");
      }
    } else if (choice.id !== "custom") {
      setModelInput(choice.defaultModel);
      setApiBase("");
      if (statusInfo && !statusInfo.key_configured) {
        setKeySectionOpen(true);
      }
    }

    setFieldErrors((prev) => {
      const next = { ...prev };
      delete next.model;
      return next;
    });
  };

  // Filter live models cleanly as the user types in the model input (free-text ALWAYS allowed!)
  const filteredModels = useMemo(() => {
    const q = modelInput.trim().toLowerCase();
    if (!q) return liveModels;
    // If input matches an exact model ID already selected, show all options so user can switch easily
    if (liveModels.some((m) => m.id.toLowerCase() === q)) {
      return liveModels;
    }
    return liveModels.filter(
      (m) => m.id.toLowerCase().includes(q) || m.label.toLowerCase().includes(q),
    );
  }, [liveModels, modelInput]);

  const showKeyField =
    keySectionOpen ||
    Boolean(sessionApiKey) ||
    (!activeProvider.isLocal &&
      activeProvider.backendPreset !== null &&
      activeProviderStatus !== null &&
      !activeProviderStatus.key_configured);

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
    directInspectAbortRef.current?.abort();
    setDatasetUpload(res);
    setInspectLoading(false);
    if (!res) {
      setDatasetPath(null);
      setInspect(null);
      setSelectedTaxa(null);
      setSelectedConcepts(null);
      setTopKConcepts(null);
      return;
    }
    setDatasetPath(res.inspect?.dataset_path || res.staged_path);
    setInspect(res.inspect);
    setSelectedTaxa(computeInitialSelectedTaxa(res.inspect));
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
    directInspectAbortRef.current?.abort();
    setDatasetPath(payload.datasetPath);
    setInspect(payload.inspect);
    setSelectedTaxa(computeInitialSelectedTaxa(payload.inspect));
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

  // AbortController-protected inspect handler for uploaded / converted datasets
  const handleDirectSubsetterApply = useCallback(
    async (opts: {
      taxa: string[] | null;
      concepts: string[] | null;
      topK: number | null;
    }) => {
      if (!datasetPath) return;
      directInspectAbortRef.current?.abort();
      const controller = new AbortController();
      directInspectAbortRef.current = controller;
      const seq = ++directInspectSeqRef.current;

      setInspectLoading(true);
      setInspectError(null);
      try {
        const res = await apiClient.inspectDataset(
          {
            dataset_path: datasetPath,
            include_paradigms: includeParadigms,
            paradigms_path: effectiveParadigmsPath,
            selected_taxa: opts.taxa && opts.taxa.length > 0 ? opts.taxa : null,
            selected_concepts:
              opts.concepts && opts.concepts.length > 0 ? opts.concepts : null,
            top_k_concepts: opts.topK,
            hierarchical_threshold: hierarchicalThreshold,
          },
          { signal: controller.signal },
        );
        if (controller.signal.aborted || seq !== directInspectSeqRef.current) return;
        const resolvedTaxa =
          opts.taxa !== null ? opts.taxa : computeInitialSelectedTaxa(res);
        setInspect(res);
        setSelectedTaxa(resolvedTaxa);
        setSelectedConcepts(opts.concepts);
        setTopKConcepts(opts.topK);
        setLiveAnnouncement(
          res.valid
            ? `Validated ${res.dataset_id}: ${res.taxon_count} taxa, ${res.concept_count} concepts.`
            : `Validation issues detected for ${res.dataset_id}.`,
        );
      } catch (err) {
        if (
          controller.signal.aborted ||
          seq !== directInspectSeqRef.current ||
          (err instanceof Error && err.name === "AbortError")
        ) {
          return;
        }
        setInspectError(err instanceof ApiError ? err.detail : String(err));
      } finally {
        if (!controller.signal.aborted && seq === directInspectSeqRef.current) {
          setInspectLoading(false);
        }
      }
    },
    [datasetPath, effectiveParadigmsPath, hierarchicalThreshold, includeParadigms],
  );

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
      errors.model = "Provide or choose a model identifier.";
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
      const trimmedBase =
        activeProvider.isLocal || activeProvider.id === "custom"
          ? apiBase.trim() || activeProvider.defaultApiBase || null
          : null;
      const trimmedKey = sessionApiKey.trim() || null;

      const effortWire =
        reasoningEffort === "auto"
          ? null
          : reasoningEffort === "off"
            ? "none"
            : reasoningEffort;

      const effectiveLaunchTaxa =
        selectedTaxa && selectedTaxa.length > 0
          ? selectedTaxa
          : computeInitialSelectedTaxa(inspect);

      const res = await apiClient.createRun({
        dataset_path: datasetPath!,
        run_name: runName.trim() || null,
        model: resolvedModel,
        preset: activeProvider.backendPreset,
        api_base: trimmedBase,
        api_key: trimmedKey,
        provider_options: trimmedBase ? { api_base: trimmedBase } : {},
        reasoning_effort: effortWire,
        include_paradigms: includeParadigms,
        paradigms_path: effectiveParadigmsPath,
        enable_ask_linguist: enableAskLinguist,
        hierarchical_threshold: hierarchicalThreshold,
        max_turns: parsedMaxTurns,
        max_cost_usd: parsedMaxCost,
        selected_taxa:
          effectiveLaunchTaxa && effectiveLaunchTaxa.length > 0
            ? effectiveLaunchTaxa
            : null,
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
                Choose your wordlist, pick a provider &amp; model, and launch a live reconstruction.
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
          <div
            ref={scrollBodyRef}
            className="flex-1 space-y-4 overflow-y-auto px-5 pt-4 pb-8"
          >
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
                    (inflectional alternation evidence)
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

              {/* Always-available Language Selector for Uploaded / Converted datasets (> 2 taxa) */}
              {sourceTab !== "local" &&
                inspect &&
                datasetPath &&
                inspect.dataset_path === datasetPath &&
                (inspect.varieties.length > 2 ||
                  Boolean(inspect.needs_taxon_selection) ||
                  inspect.total_available_taxa > 15 ||
                  inspect.total_available_concepts > 300) && (
                  <DatasetLanguageSelector
                    inspect={inspect}
                    selectedTaxa={selectedTaxa}
                    selectedConcepts={selectedConcepts}
                    topKConcepts={topKConcepts}
                    onApplySelection={(opts) => {
                      void handleDirectSubsetterApply(opts);
                    }}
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

            {/* Section 2: Two-Step Provider -> Live Model Dropdown + Automatic Offline Mode */}
            <section
              className="space-y-3 border-t border-[var(--border)] pt-3.5"
              aria-label="Model Configuration"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-[12.5px] font-semibold text-[var(--fg)]">
                  1. Provider &amp; 2. Model
                </h3>
                {!isOffline && (
                  <span className="text-[11px] text-[var(--fg-muted)]">
                    Select a provider to list live models, or type any model ID
                  </span>
                )}
              </div>

              {/* Automatic Offline Mode Banner */}
              {isOffline && (
                <div
                  role="status"
                  data-testid="offline-mode-banner"
                  className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--accent-attention)]/40 bg-[var(--accent-attention-soft)] px-3 py-2 text-[11.5px] text-[var(--fg)]"
                >
                  <span className="inline-flex items-center gap-1.5 font-medium">
                    <WifiOff className="h-3.5 w-3.5 shrink-0 text-[var(--accent-attention)]" />
                    <span>Offline mode — showing local servers only</span>
                  </span>
                  <button
                    type="button"
                    onClick={() => void loadProviderStatus(true)}
                    disabled={checkingConnection}
                    className="inline-flex items-center gap-1 rounded border border-[var(--border-strong)] bg-[var(--surface)] px-2 py-0.5 text-[11px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)] disabled:opacity-50"
                  >
                    <RefreshCw
                      className={`h-3 w-3 ${checkingConnection ? "animate-spin" : ""}`}
                      aria-hidden="true"
                    />
                    <span>Retry connection</span>
                  </button>
                </div>
              )}

              {/* Step 1: Provider Selector Grid */}
              <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
                {visibleProviders.map((choice) => {
                  const selected = providerId === choice.id;
                  const st = choice.backendPreset
                    ? statusByProvider.get(choice.backendPreset)
                    : null;

                  let dotColor = "var(--fg-subtle)";
                  let statusText = choice.subtitle;

                  if (!choice.isLocal && choice.backendPreset) {
                    const hasKey = Boolean(
                      st?.key_configured || (selected && sessionApiKey.trim()),
                    );
                    dotColor = hasKey ? "var(--accent-focus)" : "var(--fg-subtle)";
                    statusText = st
                      ? hasKey
                        ? "Key detected"
                        : "No key set"
                      : choice.subtitle;
                  } else if (choice.isLocal && st) {
                    if (st.reachable === true) {
                      dotColor = "var(--accent-focus)";
                      statusText = `Reachable · ${choice.subtitle}`;
                    } else if (st.reachable === false) {
                      dotColor = "var(--fg-subtle)";
                      statusText = `Local · ${choice.subtitle}`;
                    }
                  }

                  return (
                    <button
                      key={choice.id}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => handleSelectProvider(choice)}
                      className={`rounded border px-2.5 py-2 text-left transition-colors ${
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
                        {choice.label}
                      </div>
                      <div className="mt-0.5 flex items-center gap-1.5 text-[10.5px] text-[var(--fg-subtle)]">
                        {choice.backendPreset && (
                          <span
                            className="h-1.5 w-1.5 shrink-0 rounded-full"
                            style={{ background: dotColor }}
                            aria-hidden="true"
                          />
                        )}
                        <span className="truncate">{statusText}</span>
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Step 2: Live Searchable Model Dropdown + Free-Text Model Input + Reasoning */}
              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                <div className="relative sm:col-span-2" ref={modelPickerRef}>
                  <div className="mb-1 flex items-center justify-between gap-2">
                    <label
                      htmlFor="new-run-model"
                      className="text-[11.5px] font-medium text-[var(--fg-muted)]"
                    >
                      Model ({activeProvider.label}) *
                    </label>
                    <div className="flex items-center gap-2">
                      {activeProvider.fetchProvider && !activeProvider.isLocal && (
                        <label className="inline-flex cursor-pointer items-center gap-1 text-[10.5px] text-[var(--fg-subtle)]">
                          <input
                            type="checkbox"
                            checked={includeAllModels}
                            onChange={(e) => setIncludeAllModels(e.target.checked)}
                            className="h-3 w-3"
                          />
                          <span>All models</span>
                        </label>
                      )}
                      {activeProvider.fetchProvider && (
                        <button
                          type="button"
                          onClick={() =>
                            void fetchLiveModels({
                              choiceId: providerId,
                              overrideApiBase: apiBase,
                              overrideApiKey: sessionApiKey,
                              includeAll: includeAllModels,
                              autoSelectFirstIfEmpty: activeProvider.isLocal,
                            })
                          }
                          disabled={fetchingModels}
                          className="inline-flex items-center gap-1 text-[10.5px] font-medium text-[var(--accent-focus)] hover:underline disabled:opacity-50"
                        >
                          <RefreshCw
                            className={`h-3 w-3 ${fetchingModels ? "animate-spin" : ""}`}
                            aria-hidden="true"
                          />
                          <span>Fetch models</span>
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="relative flex items-center" ref={modelInputWrapRef}>
                    <input
                      id="new-run-model"
                      type="text"
                      required
                      role="combobox"
                      aria-expanded={modelDropdownOpen}
                      aria-autocomplete="list"
                      value={modelInput}
                      onFocus={() => {
                        if (liveModels.length > 0) setModelDropdownOpen(true);
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Escape" && modelDropdownOpen) {
                          e.preventDefault();
                          e.stopPropagation();
                          setModelDropdownOpen(false);
                        }
                        if (e.key === "ArrowDown" && liveModels.length > 0) {
                          setModelDropdownOpen(true);
                        }
                      }}
                      onChange={(e) => {
                        // CRITICAL: Keep the chosen provider active when typing ANY custom model ID!
                        setModelInput(e.target.value);
                        if (liveModels.length > 0) setModelDropdownOpen(true);
                        if (fieldErrors.model) {
                          setFieldErrors((prev) => {
                            const next = { ...prev };
                            delete next.model;
                            return next;
                          });
                        }
                      }}
                      placeholder={
                        activeProvider.isLocal
                          ? `Search or type a ${activeProvider.label} model ID…`
                          : `Search live ${activeProvider.label} models or type any model ID…`
                      }
                      aria-invalid={Boolean(fieldErrors.model)}
                      className="w-full rounded border border-[var(--border)] bg-[var(--bg)] py-1.5 pr-8 pl-2.5 font-mono text-[12px] text-[var(--fg)] focus:border-[var(--accent-focus)] focus:outline-none"
                    />
                    {liveModels.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setModelDropdownOpen((v) => !v)}
                        aria-label="Toggle live model list"
                        className="absolute right-1.5 rounded p-1 text-[var(--fg-muted)] hover:text-[var(--fg)]"
                      >
                        <ChevronDown
                          className={`h-3.5 w-3.5 transition-transform ${
                            modelDropdownOpen ? "rotate-180" : ""
                          }`}
                        />
                      </button>
                    )}

                    {/* Live Searchable Model Dropdown Menu (auto-flips upward near modal footer) */}
                    {modelDropdownOpen && liveModels.length > 0 && (
                      <div
                        role="listbox"
                        data-placement={modelDropdownPlacement}
                        aria-label={`Live models for ${activeProvider.label}`}
                        className={`absolute left-0 right-0 z-50 max-h-60 w-full overflow-y-auto rounded-md border border-[var(--border-strong)] bg-[var(--surface)] pt-1 pb-2 shadow-xl ${
                          modelDropdownPlacement === "up"
                            ? "bottom-full mb-1"
                            : "top-full mt-1"
                        }`}
                      >
                        {filteredModels.length === 0 ? (
                          <div className="px-2.5 py-2 text-[11px] text-[var(--fg-muted)]">
                            No listed models match &ldquo;{modelInput}&rdquo; — press Launch to use this exact model ID with {activeProvider.label}.
                          </div>
                        ) : (
                          filteredModels.map((opt) => {
                            const selected = modelInput.trim() === opt.id;
                            return (
                              <button
                                key={opt.id}
                                type="button"
                                role="option"
                                aria-selected={selected}
                                onClick={() => {
                                  setModelInput(opt.id);
                                  setModelDropdownOpen(false);
                                  setFieldErrors((prev) => {
                                    const next = { ...prev };
                                    delete next.model;
                                    return next;
                                  });
                                }}
                                className={`flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left text-[11.5px] transition-colors ${
                                  selected
                                    ? "bg-[var(--accent-focus-soft)] text-[var(--accent-focus)]"
                                    : "text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
                                }`}
                              >
                                <div className="min-w-0 flex-1">
                                  <div className="truncate font-mono text-[11.5px] font-medium">
                                    {opt.id}
                                  </div>
                                  {opt.label && opt.label !== opt.id && (
                                    <div className="truncate text-[10.5px] text-[var(--fg-subtle)]">
                                      {opt.label}
                                    </div>
                                  )}
                                </div>
                                <div className="flex shrink-0 items-center gap-1">
                                  {opt.loaded && (
                                    <span className="rounded-full bg-[var(--accent-focus-soft)] px-1.5 py-px text-[9.5px] font-semibold text-[var(--accent-focus)]">
                                      Loaded
                                    </span>
                                  )}
                                  {opt.recommended && !opt.loaded && (
                                    <span className="rounded-full bg-[var(--surface-subtle)] px-1.5 py-px text-[9.5px] font-medium text-[var(--fg-muted)]">
                                      Recommended
                                    </span>
                                  )}
                                  {selected && <Check className="h-3.5 w-3.5" />}
                                </div>
                              </button>
                            );
                          })
                        )}
                      </div>
                    )}
                  </div>

                  {fetchModelsError && (
                    <p className="mt-1 text-[11px] text-[var(--accent-attention)]" role="status">
                      {fetchModelsError}
                    </p>
                  )}

                  {!fetchModelsError && liveModels.length > 0 && (
                    <p className="mt-1 text-[10.5px] text-[var(--fg-subtle)]">
                      {liveModels.length} live {liveModels.length === 1 ? "model" : "models"} discovered for{" "}
                      <strong>{activeProvider.label}</strong> — click the input to choose or type any model ID.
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

              {/* Local / Custom API Base URL */}
              {(activeProvider.isLocal || activeProvider.id === "custom") && (
                <div>
                  <label
                    htmlFor="new-run-api-base"
                    className="mb-1 block text-[11.5px] text-[var(--fg-muted)]"
                  >
                    Server URL {activeProvider.isLocal ? "(localhost)" : "(optional)"}
                  </label>
                  <div className="flex items-center gap-2">
                    <input
                      id="new-run-api-base"
                      type="url"
                      value={apiBase}
                      onChange={(e) => setApiBase(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && activeProvider.fetchProvider) {
                          e.preventDefault();
                          void fetchLiveModels({
                            choiceId: providerId,
                            overrideApiBase: apiBase,
                            overrideApiKey: sessionApiKey,
                            includeAll: includeAllModels,
                            autoSelectFirstIfEmpty: true,
                          });
                        }
                      }}
                      placeholder={
                        activeProvider.id === "lm-studio"
                          ? DEFAULT_LM_STUDIO_API_BASE
                          : DEFAULT_UNSLOTH_API_BASE
                      }
                      className="min-w-0 flex-1 rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 font-mono text-[12px] text-[var(--fg)]"
                    />
                  </div>
                </div>
              )}

              {/* Optional Collapsible / Inline Session API Key / Unsloth Token */}
              <div className="rounded-md border border-[var(--border)] bg-[var(--surface-subtle)]/30 px-3 py-2">
                <button
                  type="button"
                  onClick={() => setKeySectionOpen((v) => !v)}
                  aria-expanded={showKeyField}
                  className="flex w-full items-center justify-between gap-2 text-left text-[11.5px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)]"
                >
                  <span className="inline-flex items-center gap-1.5">
                    <KeyRound className="h-3.5 w-3.5 text-[var(--fg-subtle)]" aria-hidden="true" />
                    <span>Session API key / auth token (memory only — never saved to disk)</span>
                  </span>
                  {showKeyField ? (
                    <ChevronDown className="h-3.5 w-3.5 shrink-0" />
                  ) : (
                    <ChevronRight className="h-3.5 w-3.5 shrink-0" />
                  )}
                </button>

                {showKeyField && (
                  <div className="mt-2 space-y-1.5">
                    <div className="flex items-center gap-2">
                      <div className="relative flex min-w-0 flex-1 items-center">
                        <input
                          id="new-run-session-api-key"
                          type={showApiKey ? "text" : "password"}
                          autoComplete="off"
                          spellCheck={false}
                          value={sessionApiKey}
                          onChange={(e) => setSessionApiKey(e.target.value)}
                          placeholder={`Optional ${
                            activeProviderStatus?.key_env_hint || activeProvider.keyEnvHint
                          } override…`}
                          className="w-full rounded border border-[var(--border)] bg-[var(--bg)] py-1.5 pr-8 pl-2.5 font-mono text-[12px] text-[var(--fg)]"
                        />
                        <button
                          type="button"
                          onClick={() => setShowApiKey((v) => !v)}
                          aria-label={showApiKey ? "Hide session key" : "Show session key"}
                          className="absolute right-1.5 rounded p-1 text-[var(--fg-muted)] hover:text-[var(--fg)]"
                        >
                          {showApiKey ? (
                            <EyeOff className="h-3.5 w-3.5" />
                          ) : (
                            <Eye className="h-3.5 w-3.5" />
                          )}
                        </button>
                      </div>

                      {activeProvider.fetchProvider && (
                        <button
                          type="button"
                          onClick={() =>
                            void fetchLiveModels({
                              choiceId: providerId,
                              overrideApiBase: apiBase,
                              overrideApiKey: sessionApiKey,
                              includeAll: includeAllModels,
                              autoSelectFirstIfEmpty: activeProvider.isLocal,
                            })
                          }
                          disabled={fetchingModels}
                          className="inline-flex shrink-0 items-center gap-1 rounded border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 py-1.5 text-[11.5px] font-medium text-[var(--fg)] hover:border-[var(--accent-focus)] hover:text-[var(--accent-focus)] disabled:opacity-50"
                        >
                          <RefreshCw
                            className={`h-3 w-3 ${fetchingModels ? "animate-spin" : ""}`}
                            aria-hidden="true"
                          />
                          <span>Test &amp; fetch</span>
                        </button>
                      )}
                    </div>
                    <p className="text-[10.5px] text-[var(--fg-subtle)]">
                      Passed only to this session&apos;s process environment (
                      <code className="ipa-dsl">
                        {activeProviderStatus?.key_env_hint || activeProvider.keyEnvHint}
                      </code>
                      ); never written to disk, run logs, or browser storage.
                    </p>
                  </div>
                )}
              </div>
            </section>

            {/* Section 3: Run Name, Guardrails & Budget Caps */}
            <section
              className="space-y-2.5 border-t border-[var(--border)] pt-3.5"
              aria-label="Execution and Budget Caps"
            >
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
                    <p className="mt-0.5 text-[11px] text-[var(--error)]">
                      {fieldErrors.maxCostUsd}
                    </p>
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
            <section
              className="space-y-2.5 border-t border-[var(--border)] pt-3.5"
              aria-label="Linguist Priors"
            >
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
                  Dataset:{" "}
                  <strong className="text-[var(--fg)]">{inspect?.dataset_id ?? datasetPath}</strong>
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
