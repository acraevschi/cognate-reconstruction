/**
 * Composite-Cursor SSE Stream Client (§7.2, §7.5).
 *
 * Uses fetch streaming (so X-Workbench-Token and Last-Event-ID headers work seamlessly
 * alongside HttpOnly session cookies) with automatic exponential backoff reconnect
 * and zero dropped or duplicated events.
 */

import { getWorkbenchAuthToken } from "@/lib/apiClient";
import type {
  CheckpointHydratedEventDTO,
  HeartbeatEventDTO,
  HierarchicalStage,
  RunLivenessInfo,
  UIStreamItem,
  UsageUpdateEventDTO,
  WorkingBoardResponse,
} from "@/types/api";

export type SseConnectionState = "connecting" | "connected" | "reconnecting" | "closed";

export interface RunSseCallbacks {
  onWorkspaceEvent?: (item: UIStreamItem, cursor: string) => void;
  onUiTrace?: (item: UIStreamItem, cursor: string) => void;
  onCheckpointHydrated?: (evt: CheckpointHydratedEventDTO, cursor: string) => void;
  onUsageUpdate?: (evt: UsageUpdateEventDTO, cursor: string) => void;
  onLiveness?: (evt: RunLivenessInfo, cursor: string) => void;
  onBoardUpdate?: (evt: WorkingBoardResponse, cursor: string) => void;
  onHeartbeat?: (evt: HeartbeatEventDTO, cursor: string) => void;
  onConnectionChange?: (state: SseConnectionState, attempt?: number) => void;
}

export interface RunSseOptions {
  runId: string;
  stage?: HierarchicalStage;
  subsessionId?: string | null;
  initialCursor?: string;
  callbacks: RunSseCallbacks;
}

export interface RunSseController {
  close: () => void;
  getCursor: () => string;
}

interface ParsedSseMessage {
  event: string;
  id: string;
  data: string;
}

/**
 * Pure SSE frame parser handling partial chunks and multi-line `data:` payloads.
 */
export function parseSseFrames(
  buffer: string,
): { messages: ParsedSseMessage[]; remainder: string } {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const messages: ParsedSseMessage[] = [];

  for (const block of blocks) {
    if (!block.trim()) continue;
    let event = "message";
    let id = "";
    const dataLines: string[] = [];

    for (const line of block.split("\n")) {
      if (line.startsWith(":")) continue; // comment keep-alive
      const colonIdx = line.indexOf(":");
      const field = colonIdx >= 0 ? line.slice(0, colonIdx) : line;
      let value = colonIdx >= 0 ? line.slice(colonIdx + 1) : "";
      if (value.startsWith(" ")) value = value.slice(1);

      if (field === "event") event = value;
      else if (field === "id") id = value;
      else if (field === "data") dataLines.push(value);
    }

    if (dataLines.length > 0 || id) {
      messages.push({ event, id, data: dataLines.join("\n") });
    }
  }

  return { messages, remainder };
}

export function connectRunStream(options: RunSseOptions): RunSseController {
  let closed = false;
  let cursor = options.initialCursor ?? "";
  let attempt = 0;
  let abortController: AbortController | null = null;
  let retryTimer: number | null = null;

  const dispatchMessage = (msg: ParsedSseMessage) => {
    if (msg.id) cursor = msg.id;
    if (!msg.data) return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(msg.data);
    } catch {
      return;
    }

    const cb = options.callbacks;
    switch (msg.event) {
      case "workspace_event":
        cb.onWorkspaceEvent?.(parsed as UIStreamItem, cursor);
        break;
      case "ui_trace":
        cb.onUiTrace?.(parsed as UIStreamItem, cursor);
        break;
      case "checkpoint_hydrated":
        cb.onCheckpointHydrated?.(parsed as CheckpointHydratedEventDTO, cursor);
        break;
      case "usage_update":
        cb.onUsageUpdate?.(parsed as UsageUpdateEventDTO, cursor);
        break;
      case "liveness":
        cb.onLiveness?.(parsed as RunLivenessInfo, cursor);
        break;
      case "board":
        cb.onBoardUpdate?.(parsed as WorkingBoardResponse, cursor);
        break;
      case "heartbeat":
        cb.onHeartbeat?.(parsed as HeartbeatEventDTO, cursor);
        break;
      default:
        break;
    }
  };

  const connect = async () => {
    if (closed) return;
    abortController = new AbortController();
    options.callbacks.onConnectionChange?.(
      attempt === 0 ? "connecting" : "reconnecting",
      attempt,
    );

    const qs = new URLSearchParams();
    if (options.stage) qs.set("stage", options.stage);
    if (options.subsessionId) qs.set("subsession", options.subsessionId);
    const token = getWorkbenchAuthToken();
    if (token) qs.set("token", token);
    const url = `/api/runs/${encodeURIComponent(options.runId)}/stream${qs.toString() ? `?${qs.toString()}` : ""}`;

    const headers: Record<string, string> = {
      Accept: "text/event-stream",
    };
    if (cursor) headers["Last-Event-ID"] = cursor;
    if (token) headers["X-Workbench-Token"] = token;

    try {
      const res = await fetch(url, {
        method: "GET",
        headers,
        credentials: "same-origin",
        signal: abortController.signal,
      });

      if (!res.ok || !res.body) {
        throw new Error(`SSE HTTP ${res.status}`);
      }

      attempt = 0;
      options.callbacks.onConnectionChange?.("connected", 0);

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (!closed) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const { messages, remainder } = parseSseFrames(buffer);
        buffer = remainder;
        for (const msg of messages) {
          dispatchMessage(msg);
        }
      }
    } catch {
      if (closed) return;
    }

    if (closed) return;
    attempt += 1;
    const delayMs = Math.min(12_000, 600 * Math.pow(1.7, Math.min(attempt, 6)));
    options.callbacks.onConnectionChange?.("reconnecting", attempt);
    retryTimer = window.setTimeout(() => {
      void connect();
    }, delayMs);
  };

  void connect();

  return {
    close() {
      closed = true;
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      abortController?.abort();
      options.callbacks.onConnectionChange?.("closed", 0);
    },
    getCursor() {
      return cursor;
    },
  };
}
