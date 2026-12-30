import React, { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";

export interface ElapsedTimerRowProps {
  startedAtUtc: string | null;
  modelId?: string | null;
}

function shortModelName(modelId?: string | null): string {
  if (!modelId) return "model";
  const parts = modelId.split("/");
  return parts[parts.length - 1] || modelId;
}

/**
 * Live 200ms client-side elapsed turn timer for non-streaming LLM calls (§4.1, D2).
 * Prevents 30–90s reasoning turns from appearing hung.
 */
export function ElapsedTimerRow({ startedAtUtc, modelId }: ElapsedTimerRowProps) {
  const [elapsedSec, setElapsedSec] = useState<number>(0);

  useEffect(() => {
    if (!startedAtUtc) {
      setElapsedSec(0);
      return;
    }
    const startMs = Date.parse(startedAtUtc);
    const baseMs = Number.isFinite(startMs) ? startMs : Date.now();

    const tick = () => {
      setElapsedSec(Math.max(0, (Date.now() - baseMs) / 1000));
    };
    tick();
    const id = window.setInterval(tick, 200);
    return () => window.clearInterval(id);
  }, [startedAtUtc]);

  if (!startedAtUtc) return null;

  return (
    <div
      role="status"
      aria-live="polite"
      className="my-2 flex items-center gap-2 rounded-md border border-[var(--border)] bg-[var(--surface-subtle)]/75 px-3 py-1.5 text-xs text-[var(--fg-muted)]"
    >
      <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--accent-focus)]" />
      <span>
        Thinking / awaiting{" "}
        <span className="ipa-dsl font-medium text-[var(--fg)]">
          {shortModelName(modelId)}
        </span>
        …
      </span>
      <span className="ml-auto tabular-nums font-medium text-[var(--fg)]">
        {elapsedSec.toFixed(1)}s
      </span>
    </div>
  );
}
