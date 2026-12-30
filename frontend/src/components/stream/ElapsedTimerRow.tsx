import React, { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";

export interface ElapsedTimerRowProps {
  startedAtUtc: string | null;
  modelId?: string | null;
  /** Interval runs strictly when live AND visible (zero idle CPU on completed/hidden runs). */
  isLive?: boolean;
}

function shortModelName(modelId?: string | null): string {
  if (!modelId) return "model";
  const parts = modelId.split("/");
  return parts[parts.length - 1] || modelId;
}

function formatElapsed(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds));
  if (whole < 60) return `${whole}s`;
  const mins = Math.floor(whole / 60);
  const secs = whole % 60;
  return `${mins}m ${secs}s`;
}

/**
 * Zero-idle-CPU 1000ms client-side elapsed turn timer for non-streaming LLM calls.
 * Runs ONLY when `isLive && startedAtUtc && document.visibilityState === "visible"`.
 */
export function ElapsedTimerRow({
  startedAtUtc,
  modelId,
  isLive = true,
}: ElapsedTimerRowProps) {
  const [elapsedSec, setElapsedSec] = useState<number>(0);

  useEffect(() => {
    if (!isLive || !startedAtUtc) {
      setElapsedSec(0);
      return;
    }

    const startMs = Date.parse(startedAtUtc);
    const baseMs = Number.isFinite(startMs) ? startMs : Date.now();
    let timerId: number | null = null;

    const tick = () => {
      setElapsedSec(Math.max(0, (Date.now() - baseMs) / 1000));
    };

    const stop = () => {
      if (timerId !== null) {
        window.clearInterval(timerId);
        timerId = null;
      }
    };

    const startIfVisible = () => {
      if (typeof document !== "undefined" && document.visibilityState !== "visible") {
        stop();
        return;
      }
      tick();
      if (timerId === null) {
        timerId = window.setInterval(tick, 1000);
      }
    };

    startIfVisible();

    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        startIfVisible();
      } else {
        stop();
      }
    };

    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      stop();
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [isLive, startedAtUtc]);

  if (!isLive || !startedAtUtc) return null;

  return (
    <div
      role="status"
      aria-live="polite"
      className="flex items-center gap-2 py-1.5 text-[12.5px] text-[var(--fg-muted)]"
    >
      <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[var(--accent-focus)]" />
      <span>
        Thinking · awaiting{" "}
        <span className="ipa-dsl font-medium text-[var(--fg)]">
          {shortModelName(modelId)}
        </span>
      </span>
      <span className="tabular-nums text-[12px] text-[var(--fg-subtle)]">
        {formatElapsed(elapsedSec)}
      </span>
    </div>
  );
}
