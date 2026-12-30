/**
 * Typed REST API client matching cognate_reconstruction/ui/schemas.py & §7.4–§7.5.
 * Note: ONLY imported by app shell, launcher, and store — NEVER inside components/tree/ or components/inspectors/.
 */

import type {
  AskLinguistAnswerRequest,
  CreateRunRequest,
  CreateRunResponse,
  CustomConvertPreviewRequest,
  CustomConvertPreviewResponse,
  DatasetInspectRequest,
  DatasetInspectResponse,
  DatasetUploadResponse,
  EditInterventionRequest,
  EnqueueInterventionRequest,
  FocusShiftRequest,
  HealthResponse,
  HierarchicalStage,
  InterventionActionResponse,
  LifecycleControlResponse,
  LocalDatasetsResponse,
  LocalModelsResponse,
  ProviderModelsRequest,
  ProviderModelsResponse,
  ProviderPreset,
  ProvidersStatusResponse,
  ResumeCheckpointRequest,
  ResumeCheckpointResponse,
  RevisionDiffResponse,
  RunDetailResponse,
  RunHistoryResponse,
  RunListResponse,
  SessionInfoResponse,
  SnapshotResponse,
  UnlockSteeringResponse,
  WordlistResponse,
  WorkingBoardResponse,
} from "@/types/api";

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

let inMemoryAuthToken: string | null = null;

export function setWorkbenchAuthToken(token: string | null): void {
  inMemoryAuthToken = token;
}

export function getWorkbenchAuthToken(): string | null {
  return inMemoryAuthToken;
}

function buildHeaders(extra?: Record<string, string>): Headers {
  const headers = new Headers(extra);
  if (inMemoryAuthToken) {
    headers.set("X-Workbench-Token", inMemoryAuthToken);
  }
  return headers;
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const headers = buildHeaders(
    init.body instanceof FormData
      ? undefined
      : { "Content-Type": "application/json" },
  );
  if (init.headers) {
    const incoming = new Headers(init.headers);
    incoming.forEach((value, key) => headers.set(key, value));
  }

  const res = await fetch(path, {
    credentials: "same-origin",
    ...init,
    headers,
  });

  if (!res.ok) {
    let detail = res.statusText;
    try {
      const payload = await res.json();
      if (typeof payload?.detail === "string") {
        detail = payload.detail;
      } else if (payload?.detail) {
        detail = JSON.stringify(payload.detail);
      }
    } catch {
      try {
        const text = await res.text();
        if (text) detail = text;
      } catch {
        // ignore
      }
    }
    throw new ApiError(res.status, detail);
  }

  return (await res.json()) as T;
}

function withQuery(path: string, params: Record<string, string | number | null | undefined>): string {
  const qs = new URLSearchParams();
  for (const [key, val] of Object.entries(params)) {
    if (val !== undefined && val !== null && val !== "") {
      qs.set(key, String(val));
    }
  }
  const encoded = qs.toString();
  return encoded ? `${path}?${encoded}` : path;
}

export const apiClient = {
  health(): Promise<HealthResponse> {
    return requestJson<HealthResponse>("/api/health");
  },

  sessionInfo(): Promise<SessionInfoResponse> {
    return requestJson<SessionInfoResponse>("/api/session");
  },

  listRuns(): Promise<RunListResponse> {
    return requestJson<RunListResponse>("/api/runs");
  },

  createRun(payload: CreateRunRequest): Promise<CreateRunResponse> {
    return requestJson<CreateRunResponse>("/api/runs", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  getRunDetail(runId: string): Promise<RunDetailResponse> {
    return requestJson<RunDetailResponse>(`/api/runs/${encodeURIComponent(runId)}`);
  },

  getRunHistory(
    runId: string,
    opts?: { stage?: HierarchicalStage; subsessionId?: string | null },
  ): Promise<RunHistoryResponse> {
    return requestJson<RunHistoryResponse>(
      withQuery(`/api/runs/${encodeURIComponent(runId)}/history`, {
        stage: opts?.stage,
        subsession: opts?.subsessionId ?? undefined,
      }),
    );
  },

  getRunWordlist(runId: string): Promise<WordlistResponse> {
    return requestJson<WordlistResponse>(
      `/api/runs/${encodeURIComponent(runId)}/wordlist`,
    );
  },

  getRunBoard(
    runId: string,
    opts?: { stage?: HierarchicalStage; subsessionId?: string | null; signal?: AbortSignal },
  ): Promise<WorkingBoardResponse> {
    return requestJson<WorkingBoardResponse>(
      withQuery(`/api/runs/${encodeURIComponent(runId)}/board`, {
        stage: opts?.stage,
        subsession: opts?.subsessionId ?? undefined,
      }),
      { signal: opts?.signal },
    );
  },

  getSnapshot(
    runId: string,
    opts?: { rev?: number; stage?: HierarchicalStage; subsessionId?: string | null },
  ): Promise<SnapshotResponse> {
    return requestJson<SnapshotResponse>(
      withQuery(`/api/runs/${encodeURIComponent(runId)}/snapshot`, {
        rev: opts?.rev,
        stage: opts?.stage,
        subsession: opts?.subsessionId ?? undefined,
      }),
    );
  },

  getRevisionDiff(
    runId: string,
    fromRev: number,
    toRev: number,
    opts?: { stage?: HierarchicalStage; subsessionId?: string | null },
  ): Promise<RevisionDiffResponse> {
    return requestJson<RevisionDiffResponse>(
      withQuery(`/api/runs/${encodeURIComponent(runId)}/diff`, {
        from_rev: fromRev,
        to_rev: toRev,
        stage: opts?.stage,
        subsession: opts?.subsessionId ?? undefined,
      }),
    );
  },

  artifactUrl(runId: string, name: string): string {
    const base = `/api/runs/${encodeURIComponent(runId)}/artifacts/${encodeURIComponent(name)}`;
    return inMemoryAuthToken ? withQuery(base, { token: inMemoryAuthToken }) : base;
  },

  unlockSteering(runId: string): Promise<UnlockSteeringResponse> {
    return requestJson<UnlockSteeringResponse>(
      `/api/runs/${encodeURIComponent(runId)}/unlock-steering`,
      {
        method: "POST",
        body: JSON.stringify({ acknowledged_blind_warning: true }),
      },
    );
  },

  enqueueIntervention(
    runId: string,
    payload: EnqueueInterventionRequest,
  ): Promise<InterventionActionResponse> {
    return requestJson<InterventionActionResponse>(
      `/api/runs/${encodeURIComponent(runId)}/interventions`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    );
  },

  editIntervention(
    runId: string,
    msgId: string,
    payload: EditInterventionRequest,
  ): Promise<InterventionActionResponse> {
    return requestJson<InterventionActionResponse>(
      `/api/runs/${encodeURIComponent(runId)}/interventions/${encodeURIComponent(msgId)}`,
      {
        method: "PATCH",
        body: JSON.stringify(payload),
      },
    );
  },

  cancelIntervention(
    runId: string,
    msgId: string,
    subsessionId?: string | null,
  ): Promise<InterventionActionResponse> {
    return requestJson<InterventionActionResponse>(
      withQuery(
        `/api/runs/${encodeURIComponent(runId)}/interventions/${encodeURIComponent(msgId)}`,
        { subsession: subsessionId ?? undefined },
      ),
      { method: "DELETE" },
    );
  },

  answerAskLinguist(
    runId: string,
    payload: AskLinguistAnswerRequest,
  ): Promise<LifecycleControlResponse> {
    return requestJson<LifecycleControlResponse>(
      `/api/runs/${encodeURIComponent(runId)}/ask-linguist-answer`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    );
  },

  focusNodes(runId: string, payload: FocusShiftRequest): Promise<LifecycleControlResponse> {
    return requestJson<LifecycleControlResponse>(
      `/api/runs/${encodeURIComponent(runId)}/focus`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    );
  },

  pauseRun(runId: string, subsessionId?: string | null): Promise<LifecycleControlResponse> {
    return requestJson<LifecycleControlResponse>(
      `/api/runs/${encodeURIComponent(runId)}/pause`,
      {
        method: "POST",
        body: JSON.stringify({ subsession_id: subsessionId ?? null }),
      },
    );
  },

  resumeRun(runId: string, subsessionId?: string | null): Promise<LifecycleControlResponse> {
    return requestJson<LifecycleControlResponse>(
      `/api/runs/${encodeURIComponent(runId)}/resume`,
      {
        method: "POST",
        body: JSON.stringify({ subsession_id: subsessionId ?? null }),
      },
    );
  },

  resumeFromCheckpoint(
    runId: string,
    body?: ResumeCheckpointRequest,
  ): Promise<ResumeCheckpointResponse> {
    return requestJson<ResumeCheckpointResponse>(
      `/api/runs/${encodeURIComponent(runId)}/resume-checkpoint`,
      {
        method: "POST",
        body: JSON.stringify(body ?? {}),
      },
    );
  },

  stopRun(
    runId: string,
    subsessionId?: string | null,
    force = false,
  ): Promise<LifecycleControlResponse> {
    return requestJson<LifecycleControlResponse>(
      `/api/runs/${encodeURIComponent(runId)}/stop`,
      {
        method: "POST",
        body: JSON.stringify({ subsession_id: subsessionId ?? null, force }),
      },
    );
  },

  getLocalModels(opts?: {
    preset?: ProviderPreset | null;
    apiBase?: string | null;
    signal?: AbortSignal;
  }): Promise<LocalModelsResponse> {
    return requestJson<LocalModelsResponse>(
      withQuery("/api/providers/local-models", {
        preset: opts?.preset ?? undefined,
        api_base: opts?.apiBase ?? undefined,
      }),
      { signal: opts?.signal },
    );
  },

  getProvidersStatus(opts?: {
    refresh?: boolean;
    signal?: AbortSignal;
  }): Promise<ProvidersStatusResponse> {
    return requestJson<ProvidersStatusResponse>(
      withQuery("/api/providers/status", {
        refresh: opts?.refresh ? 1 : undefined,
      }),
      { signal: opts?.signal },
    );
  },

  getProviderModels(
    payload: ProviderModelsRequest,
    opts?: { signal?: AbortSignal },
  ): Promise<ProviderModelsResponse> {
    return requestJson<ProviderModelsResponse>("/api/providers/models", {
      method: "POST",
      body: JSON.stringify(payload),
      signal: opts?.signal,
    });
  },

  listLocalDatasets(): Promise<LocalDatasetsResponse> {
    return requestJson<LocalDatasetsResponse>("/api/datasets/local");
  },

  inspectDataset(
    payload: DatasetInspectRequest,
    opts?: { signal?: AbortSignal },
  ): Promise<DatasetInspectResponse> {
    return requestJson<DatasetInspectResponse>("/api/datasets/inspect", {
      method: "POST",
      body: JSON.stringify(payload),
      signal: opts?.signal,
    });
  },

  uploadDatasetFiles(
    files: File[],
    opts?: { role?: "dataset" | "paradigms"; includeParadigms?: boolean },
  ): Promise<DatasetUploadResponse> {
    const form = new FormData();
    for (const file of files) {
      form.append("files", file, file.webkitRelativePath || file.name);
    }
    if (opts?.role) form.append("role", opts.role);
    if (opts?.includeParadigms !== undefined) {
      form.append("include_paradigms", String(opts.includeParadigms));
    }
    return requestJson<DatasetUploadResponse>("/api/datasets/upload", {
      method: "POST",
      body: form,
    });
  },

  convertCustomPreview(
    payload: CustomConvertPreviewRequest,
  ): Promise<CustomConvertPreviewResponse> {
    return requestJson<CustomConvertPreviewResponse>("/api/datasets/convert-preview", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
};
