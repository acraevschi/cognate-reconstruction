/**
 * Strict 3-State Thinking / Reasoning Display (§4.2).
 *
 * - "visible": Collapsed Radix Accordion showing duration, tokens, and 1-line truncated preview.
 * - "opaque":  Non-interactive <div> pill ("Reasoned · 412 tok" or "Reasoned (signature)").
 *              ZERO chevron, ZERO click handler, NO <button> rendered.
 * - "none":    Returns null.
 */

import * as Accordion from "@radix-ui/react-accordion";
import { ChevronRight, Diamond } from "lucide-react";
import type { ThinkingState } from "@/types/api";

export interface ThinkingAccordionProps {
  thinkingState: ThinkingState;
  thinkingText?: string | null;
  thinkingPreview?: string | null;
  thinkingTokens?: number | null;
  durationSeconds?: number | null;
  defaultOpen?: boolean;
  className?: string;
}

function firstLinePreview(text: string | null | undefined, maxLen = 96): string {
  if (!text) return "";
  const line =
    text
      .split(/\r?\n/)
      .map((l) => l.trim())
      .find((l) => l.length > 0) ?? "";
  if (line.length <= maxLen) return line;
  return `${line.slice(0, maxLen - 1)}…`;
}

function formatDuration(seconds: number | null | undefined): string | null {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return null;
  if (seconds < 10) return `${seconds.toFixed(1)}s`;
  return `${Math.round(seconds)}s`;
}

export function ThinkingAccordion({
  thinkingState,
  thinkingText,
  thinkingPreview,
  thinkingTokens,
  durationSeconds,
  defaultOpen = false,
  className = "",
}: ThinkingAccordionProps) {
  if (thinkingState === "none") {
    return null;
  }

  if (thinkingState === "opaque") {
    const label =
      thinkingTokens !== null && thinkingTokens !== undefined && thinkingTokens > 0
        ? `Reasoned · ${thinkingTokens.toLocaleString()} tok`
        : "Reasoned (signature)";

    return (
      <div
        className={`inline-flex w-fit items-center gap-1.5 rounded-full border border-[var(--border)] bg-[var(--surface-subtle)] px-2.5 py-0.5 text-[11px] text-[var(--fg-muted)] ${className}`}
        data-thinking-state="opaque"
      >
        <Diamond className="h-3 w-3 shrink-0 stroke-[1.75] text-[var(--fg-subtle)]" aria-hidden="true" />
        <span className="tabular-nums">{label}</span>
      </div>
    );
  }

  // thinkingState === "visible"
  const durationLabel = formatDuration(durationSeconds);
  const tokensLabel =
    thinkingTokens !== null && thinkingTokens !== undefined && thinkingTokens > 0
      ? `${thinkingTokens.toLocaleString()} tok`
      : null;
  const preview = (thinkingPreview?.trim() || firstLinePreview(thinkingText)).replace(/\s+/g, " ");

  const metaParts = ["Thought", durationLabel, tokensLabel].filter(Boolean);

  return (
    <Accordion.Root
      type="single"
      collapsible
      defaultValue={defaultOpen ? "thought" : undefined}
      className={`rounded-md border border-[var(--border)] bg-[var(--surface)] ${className}`}
      data-thinking-state="visible"
    >
      <Accordion.Item value="thought" className="border-0">
        <Accordion.Header className="m-0">
          <Accordion.Trigger className="group flex w-full min-w-0 items-center gap-1.5 px-2.5 py-1.5 text-left text-[11.5px] text-[var(--fg-muted)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]">
            <ChevronRight
              className="h-3.5 w-3.5 shrink-0 stroke-[1.75] text-[var(--fg-subtle)] transition-transform duration-150 group-data-[state=open]:rotate-90"
              aria-hidden="true"
            />
            <span className="shrink-0 font-medium tabular-nums text-[var(--fg-muted)]">
              {metaParts.join(" · ")}
            </span>
            {preview && (
              <span className="min-w-0 flex-1 truncate italic text-[var(--fg-subtle)]">
                — &ldquo;{preview}&rdquo;
              </span>
            )}
          </Accordion.Trigger>
        </Accordion.Header>
        <Accordion.Content className="border-t border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-[12px] leading-relaxed text-[var(--fg-muted)]">
          <div className="max-h-80 overflow-y-auto whitespace-pre-wrap break-words">
            {thinkingText?.trim() || preview || "No additional reasoning text recorded."}
          </div>
        </Accordion.Content>
      </Accordion.Item>
    </Accordion.Root>
  );
}
