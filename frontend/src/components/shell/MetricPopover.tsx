import React from "react";
import * as Popover from "@radix-ui/react-popover";
import { ChevronDown, Cpu, DollarSign, Layers } from "lucide-react";
import type { RunUsageSummary } from "@/types/api";

export interface MetricPopoverProps {
  usage: RunUsageSummary | null;
  modelId?: string | null;
  turnCount?: number;
  toolCallCount?: number;
}

function formatCompactTokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${Math.round(n / 1_000)}k`;
  return String(n);
}

/**
 * Compact header Metric Popover (`142k/400k · $0.48 ▾`) revealing context watermarks,
 * compaction count, and token/cost breakdown on click (§2.4).
 */
export function MetricPopover({
  usage,
  modelId,
  turnCount = 0,
  toolCallCount = 0,
}: MetricPopoverProps) {
  const ctxUsed = usage?.context_tokens_used ?? 0;
  const ctxCeil = usage?.context_ceiling_tokens ?? 400_000;
  const softWm = usage?.soft_compaction_watermark_tokens ?? 330_000;
  const hardWm = usage?.hard_reserve_watermark_tokens ?? 388_000;
  const costUsd = usage?.cost_usd ?? 0;
  const compactions = usage?.compaction_count ?? 0;

  const fillPct = Math.min(100, ctxCeil > 0 ? (ctxUsed / ctxCeil) * 100 : 0);
  const softPct = Math.min(100, ctxCeil > 0 ? (softWm / ctxCeil) * 100 : 82);
  const nearCompaction = ctxUsed >= softWm * 0.9;

  return (
    <Popover.Root>
      <Popover.Trigger asChild>
        <button
          type="button"
          className="inline-flex items-center gap-1.5 rounded-md border border-[var(--border)] bg-[var(--surface-subtle)]/70 px-2 py-1 text-[11.5px] tabular-nums text-[var(--fg)] transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--surface-subtle)]"
          title="Context window, token usage, and cost breakdown"
        >
          <span className={nearCompaction ? "font-medium text-[var(--accent-attention)]" : ""}>
            {formatCompactTokens(ctxUsed)}/{formatCompactTokens(ctxCeil)}
          </span>
          <span className="text-[var(--fg-subtle)]">·</span>
          <span>${costUsd.toFixed(2)}</span>
          <ChevronDown className="h-3 w-3 text-[var(--fg-muted)]" />
        </button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          side="bottom"
          align="end"
          sideOffset={6}
          className="z-50 w-80 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] p-3 text-xs text-[var(--fg)] shadow-xl"
        >
          <div className="mb-2 flex items-center justify-between border-b border-[var(--border)] pb-1.5">
            <span className="font-semibold text-[var(--fg)]">Session Telemetry</span>
            {modelId && (
              <span className="ipa-dsl max-w-[165px] truncate text-[11px] text-[var(--fg-muted)]">
                {modelId}
              </span>
            )}
          </div>

          {/* Context budget gauge with soft compaction watermark marker */}
          <div className="mb-3">
            <div className="mb-1 flex items-center justify-between text-[11px]">
              <span className="text-[var(--fg-muted)]">Context Window</span>
              <span className="tabular-nums font-medium">
                {ctxUsed.toLocaleString()} / {ctxCeil.toLocaleString()} tok
              </span>
            </div>
            <div className="relative h-2 w-full overflow-hidden rounded-full bg-[var(--surface-subtle)]">
              <div
                className="h-full rounded-full transition-all"
                style={{
                  width: `${fillPct}%`,
                  background: nearCompaction
                    ? "var(--accent-attention)"
                    : "var(--accent-focus)",
                }}
              />
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-[var(--accent-attention)]"
                style={{ left: `${softPct}%` }}
                title={`Soft compaction watermark: ${formatCompactTokens(softWm)}`}
              />
            </div>
            <div className="mt-1 flex items-center justify-between text-[10px] tabular-nums text-[var(--fg-subtle)]">
              <span>Soft compact: {formatCompactTokens(softWm)}</span>
              <span>Hard reserve: {formatCompactTokens(hardWm)}</span>
            </div>
          </div>

          {/* Token & Cost breakdown */}
          <dl className="grid grid-cols-2 gap-x-3 gap-y-1.5 border-t border-[var(--border)] pt-2 text-[11px]">
            <div className="flex items-center justify-between">
              <dt className="text-[var(--fg-muted)]">Input</dt>
              <dd className="tabular-nums font-medium">
                {(usage?.input_tokens ?? 0).toLocaleString()}
              </dd>
            </div>
            <div className="flex items-center justify-between">
              <dt className="text-[var(--fg-muted)]">Cached</dt>
              <dd className="tabular-nums font-medium text-[var(--accent-focus)]">
                {(usage?.cached_input_tokens ?? 0).toLocaleString()}
              </dd>
            </div>
            <div className="flex items-center justify-between">
              <dt className="text-[var(--fg-muted)]">Output</dt>
              <dd className="tabular-nums font-medium">
                {(usage?.output_tokens ?? 0).toLocaleString()}
              </dd>
            </div>
            <div className="flex items-center justify-between">
              <dt className="text-[var(--fg-muted)]">Reasoning</dt>
              <dd className="tabular-nums font-medium">
                {(usage?.reasoning_output_tokens ?? 0).toLocaleString()}
              </dd>
            </div>
          </dl>

          <div className="mt-2.5 flex items-center justify-between border-t border-[var(--border)] pt-2 text-[11px] text-[var(--fg-muted)]">
            <span className="inline-flex items-center gap-1 tabular-nums">
              <Cpu className="h-3 w-3" />
              {usage?.provider_turn_count ?? turnCount} turns · {toolCallCount} tools
            </span>
            <span className="inline-flex items-center gap-1 tabular-nums">
              <Layers className="h-3 w-3" />
              {compactions} compact{compactions === 1 ? "" : "s"}
            </span>
            <span className="inline-flex items-center gap-0.5 tabular-nums font-medium text-[var(--fg)]">
              <DollarSign className="h-3 w-3" />
              {costUsd.toFixed(4)}
            </span>
          </div>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}
