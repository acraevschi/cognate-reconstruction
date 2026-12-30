/**
 * Hardened Pop-Out Tree Synchronization (§3.2).
 *
 * Guarantees:
 * - Scoped channel: `cognate-ui:run:<run_id>:<owner_tab_id>` so separate tabs never collide.
 * - Echo-loop immunity: every message carries `originatorWindowId`; receivers drop own messages.
 * - Stale-selection protection: carries `minRev`; receiver buffers up to 3s while SSE catches up.
 * - Main-tab reload handshake: main broadcasts `PING_POPOUT`; open pop-out responds `HELLO`.
 * - Auto-redock: `POPOUT_CLOSING` + 3s missed-heartbeat + `popoutRef.closed` fallback.
 * - Window launch omits invalid `noopener=no` and reuses existing pop-out window via `.focus()`.
 */

import type { HierarchicalStage } from "@/types/api";
import type { SelectedEntity, TreeFocusTarget } from "@/types/workbench";

export type PopoutMessage =
  | {
      type: "HELLO" | "PING_POPOUT" | "HEARTBEAT" | "POPOUT_CLOSING";
      originatorWindowId: string;
      ts: number;
    }
  | {
      type: "SELECT_ENTITY";
      originatorWindowId: string;
      minRev: number;
      entity: SelectedEntity | null;
    }
  | {
      type: "SCRUB_REV";
      originatorWindowId: string;
      rev: number | "live";
      stage?: HierarchicalStage;
      subsessionId?: string | null;
    }
  | {
      type: "VIEW_ON_TREE";
      originatorWindowId: string;
      minRev: number;
      target: TreeFocusTarget;
    }
  | {
      type: "JUMP_TO_EVENT";
      originatorWindowId: string;
      eventId?: number;
      rev?: number;
      tool?: string;
      entityId?: string;
    }
  | {
      type: "STEER_DRAFT_INSERT";
      originatorWindowId: string;
      text: string;
    };

export function createWindowId(prefix = "win"): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `${prefix}_${crypto.randomUUID().slice(0, 12)}`;
  }
  return `${prefix}_${Math.random().toString(36).slice(2, 12)}_${Date.now().toString(36)}`;
}

export function getOrCreateOwnerTabId(): string {
  try {
    const existing = sessionStorage.getItem("cognate-ui:owner-tab-id");
    if (existing) return existing;
    const fresh = createWindowId("tab");
    sessionStorage.setItem("cognate-ui:owner-tab-id", fresh);
    return fresh;
  } catch {
    return createWindowId("tab");
  }
}

export function popoutChannelName(runId: string, ownerTabId: string): string {
  return `cognate-ui:run:${runId}:${ownerTabId}`;
}

/**
 * Pure filter function enforcing originatorWindowId echo immunity (§3.2).
 */
export function shouldAcceptPopoutMessage(
  msg: PopoutMessage | null | undefined,
  localWindowId: string,
): msg is PopoutMessage {
  if (!msg || typeof msg !== "object" || typeof msg.type !== "string") return false;
  if (msg.originatorWindowId === localWindowId) return false;
  return true;
}

export type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;

export type OutgoingPopoutMessage = DistributiveOmit<PopoutMessage, "originatorWindowId">;

export interface PopoutSyncBridge {
  windowId: string;
  channelName: string;
  send: (msg: OutgoingPopoutMessage) => void;
  close: () => void;
}

export function createPopoutSyncBridge(params: {
  runId: string;
  ownerTabId: string;
  windowId?: string;
  onMessage: (msg: PopoutMessage) => void;
}): PopoutSyncBridge {
  const windowId = params.windowId ?? createWindowId();
  const channelName = popoutChannelName(params.runId, params.ownerTabId);

  const channel =
    typeof BroadcastChannel !== "undefined" ? new BroadcastChannel(channelName) : null;

  if (channel) {
    channel.onmessage = (event: MessageEvent<PopoutMessage>) => {
      if (!shouldAcceptPopoutMessage(event.data, windowId)) return;
      params.onMessage(event.data);
    };
  }

  return {
    windowId,
    channelName,
    send(payload) {
      if (!channel) return;
      const full = { ...payload, originatorWindowId: windowId } as PopoutMessage;
      try {
        channel.postMessage(full);
      } catch {
        // Channel may already be closed during unload
      }
    },
    close() {
      try {
        channel?.close();
      } catch {
        // ignore
      }
    },
  };
}

/**
 * Opens or focuses the single synced `/tree` pop-out window for (runId, ownerTabId).
 * Deliberately omits invalid `noopener=no` (§3.2).
 */
export function openOrFocusTreePopout(params: {
  runId: string;
  ownerTabId: string;
  stage?: HierarchicalStage;
  subsessionId?: string | null;
  token?: string | null;
  existingRef: Window | null;
}): Window | null {
  if (params.existingRef && !params.existingRef.closed) {
    params.existingRef.focus();
    return params.existingRef;
  }

  const qs = new URLSearchParams({
    run: params.runId,
    owner: params.ownerTabId,
  });
  if (params.stage && params.stage !== "single") qs.set("stage", params.stage);
  if (params.subsessionId) qs.set("sub", params.subsessionId);
  if (params.token) qs.set("token", params.token);

  const url = `/tree?${qs.toString()}`;
  const windowName = `cognate_tree_${params.runId.replace(/[^A-Za-z0-9_]/g, "_")}`;
  return window.open(url, windowName, "width=1280,height=860");
}
