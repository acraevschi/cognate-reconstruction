/**
 * Interactive `ask_linguist` Q&A Card (§4.4).
 *
 * Uses strict `--accent-human` (indigo) provenance accent.
 * Collapses cleanly into a resolved summary card once submitted.
 */

import React, { useId, useState } from "react";
import * as Accordion from "@radix-ui/react-accordion";
import { CheckCircle2, ChevronRight, Loader2, MessageSquare } from "lucide-react";
import type { PendingAskLinguistDTO } from "@/types/api";

export interface AskLinguistResolvedReply {
  human_reply: string;
  selected_option_index?: number | null;
  rev?: number;
}

export interface AskLinguistCardProps {
  prompt: PendingAskLinguistDTO;
  resolvedReply?: AskLinguistResolvedReply | null;
  canAnswer: boolean;
  submitting?: boolean;
  onSubmitAnswer?: (text: string, optionIndex: number | null) => Promise<void> | void;
}

export function AskLinguistCard({
  prompt,
  resolvedReply = null,
  canAnswer,
  submitting = false,
  onSubmitAnswer,
}: AskLinguistCardProps) {
  const radioGroupName = useId();
  const [selectedIndex, setSelectedIndex] = useState<number | null>(
    prompt.candidate_options.length > 0 ? 0 : null,
  );
  const [noteText, setNoteText] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const quotaLabel = `Q${prompt.calls_used + 1} of ${prompt.max_calls}`;

  // Resolved collapsed summary card
  if (resolvedReply) {
    const chosenOption =
      resolvedReply.selected_option_index !== null &&
      resolvedReply.selected_option_index !== undefined
        ? prompt.candidate_options[resolvedReply.selected_option_index] ?? null
        : null;

    return (
      <Accordion.Root
        type="single"
        collapsible
        className="overflow-hidden rounded-lg border border-[var(--accent-human)]/45 bg-[var(--accent-human-soft)]"
        data-ask-linguist-state="resolved"
      >
        <Accordion.Item value="resolved" className="border-0">
          <Accordion.Header className="m-0">
            <Accordion.Trigger className="group flex w-full min-w-0 items-center gap-2 px-3 py-2 text-left text-[12px]">
              <CheckCircle2
                className="h-3.5 w-3.5 shrink-0 stroke-[1.85] text-[var(--accent-human)]"
                aria-hidden="true"
              />
              <span className="shrink-0 font-medium text-[var(--fg)]">
                Answered · {prompt.question_category}
              </span>
              <span className="min-w-0 flex-1 truncate text-[var(--fg-muted)]">
                {chosenOption ?? resolvedReply.human_reply}
              </span>
              {resolvedReply.rev !== undefined && (
                <span className="shrink-0 rounded border border-[var(--accent-human)]/35 bg-[var(--surface)] px-1.5 py-px font-mono text-[10.5px] tabular-nums text-[var(--accent-human)]">
                  rev {resolvedReply.rev}
                </span>
              )}
              <ChevronRight
                className="h-3.5 w-3.5 shrink-0 text-[var(--fg-subtle)] transition-transform duration-150 group-data-[state=open]:rotate-90"
                aria-hidden="true"
              />
            </Accordion.Trigger>
          </Accordion.Header>
          <Accordion.Content className="space-y-2 border-t border-[var(--accent-human)]/25 bg-[var(--surface)] px-3 py-2.5 text-[12px]">
            <div className="text-[var(--fg-muted)]">{prompt.question}</div>
            {chosenOption && (
              <div className="text-[11.5px]">
                <span className="font-medium text-[var(--fg)]">Selected option: </span>
                <span className="text-[var(--fg-muted)]">{chosenOption}</span>
              </div>
            )}
            {resolvedReply.human_reply && (
              <div className="rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 text-[11.5px] text-[var(--fg)]">
                {resolvedReply.human_reply}
              </div>
            )}
          </Accordion.Content>
        </Accordion.Item>
      </Accordion.Root>
    );
  }

  const handleSubmit = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!canAnswer || submitting || !onSubmitAnswer) return;

    const chosenOption =
      selectedIndex !== null ? prompt.candidate_options[selectedIndex] ?? "" : "";
    const trimmedNote = noteText.trim();
    const finalText = trimmedNote || chosenOption;
    if (!finalText) {
      setErrorMsg("Select an option or enter a note before submitting.");
      return;
    }

    setErrorMsg(null);
    try {
      await onSubmitAnswer(finalText, selectedIndex);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to submit answer.");
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.nativeEvent.isComposing || e.keyCode === 229) return;
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      void handleSubmit();
    }
  };

  return (
    <form
      onSubmit={(e) => void handleSubmit(e)}
      className="space-y-3 rounded-lg border-2 border-[var(--accent-human)]/65 bg-[var(--surface)] p-3.5 shadow-sm"
      data-ask-linguist-state="waiting"
      aria-live="polite"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <MessageSquare
            className="h-4 w-4 shrink-0 stroke-[1.85] text-[var(--accent-human)]"
            aria-hidden="true"
          />
          <span className="text-[12.5px] font-semibold text-[var(--fg)]">
            Agent Question (ask_linguist)
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="rounded border border-[var(--accent-human)]/35 bg-[var(--accent-human-soft)] px-1.5 py-0.5 font-mono text-[10.5px] font-medium text-[var(--accent-human)]">
            {prompt.question_category}
          </span>
          <span className="rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10.5px] tabular-nums text-[var(--fg-muted)]">
            {quotaLabel}
          </span>
        </div>
      </div>

      {/* Collapsible what_was_checked_already */}
      {prompt.what_was_checked_already && (
        <Accordion.Root
          type="single"
          collapsible
          className="overflow-hidden rounded border border-[var(--border)] bg-[var(--bg)]"
        >
          <Accordion.Item value="checked" className="border-0">
            <Accordion.Header className="m-0">
              <Accordion.Trigger className="group flex w-full items-center gap-1.5 px-2.5 py-1.5 text-left text-[11.5px] font-medium text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)]">
                <ChevronRight
                  className="h-3.5 w-3.5 shrink-0 text-[var(--fg-subtle)] transition-transform duration-150 group-data-[state=open]:rotate-90"
                  aria-hidden="true"
                />
                <span>What was checked already</span>
              </Accordion.Trigger>
            </Accordion.Header>
            <Accordion.Content className="border-t border-[var(--border)] px-2.5 py-2 text-[11.5px] leading-relaxed text-[var(--fg-muted)] whitespace-pre-wrap">
              {prompt.what_was_checked_already}
            </Accordion.Content>
          </Accordion.Item>
        </Accordion.Root>
      )}

      {/* Question prose */}
      <div className="space-y-1">
        <p className="text-[13px] font-medium leading-relaxed text-[var(--fg)]">
          {prompt.question}
        </p>
        {prompt.rationale && (
          <p className="text-[11.5px] leading-relaxed text-[var(--fg-muted)]">
            {prompt.rationale}
          </p>
        )}
      </div>

      {/* Clickable candidate options */}
      {prompt.candidate_options.length > 0 && (
        <fieldset className="space-y-1.5" disabled={!canAnswer || submitting}>
          <legend className="visually-hidden">Candidate options</legend>
          {prompt.candidate_options.map((opt, idx) => {
            const checked = selectedIndex === idx;
            return (
              <label
                key={idx}
                className={`flex cursor-pointer items-start gap-2 rounded-md border px-2.5 py-1.5 text-[12px] transition-colors ${
                  checked
                    ? "border-[var(--accent-human)] bg-[var(--accent-human-soft)] text-[var(--fg)]"
                    : "border-[var(--border)] bg-[var(--bg)] text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)]"
                } ${!canAnswer || submitting ? "cursor-not-allowed opacity-70" : ""}`}
              >
                <input
                  type="radio"
                  name={radioGroupName}
                  checked={checked}
                  onChange={() => setSelectedIndex(idx)}
                  className="mt-0.5 shrink-0"
                  style={{ accentColor: "var(--accent-human)" }}
                />
                <span className="leading-snug">{opt}</span>
              </label>
            );
          })}
        </fieldset>
      )}

      {/* Optional free-text note */}
      <div className="growable-textarea-wrap" data-replicated-value={noteText}>
        <textarea
          value={noteText}
          onChange={(e) => setNoteText(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={!canAnswer || submitting}
          placeholder={
            canAnswer
              ? "Optional note or custom instruction…"
              : "Read-only session — unlock steering to answer this question."
          }
          rows={2}
          className="growable-textarea-field rounded-md border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 text-[12px] text-[var(--fg)] placeholder:text-[var(--fg-subtle)] disabled:cursor-not-allowed disabled:opacity-65"
        />
      </div>

      {errorMsg && (
        <div className="text-[11.5px] text-[var(--error)]" role="alert">
          {errorMsg}
        </div>
      )}

      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] text-[var(--fg-subtle)]">
          {canAnswer ? "Cmd/Ctrl+Enter to submit" : "Waiting for unlocked control"}
        </span>
        <button
          type="submit"
          disabled={!canAnswer || submitting || !onSubmitAnswer}
          className="inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[12px] font-medium text-white transition-opacity disabled:cursor-not-allowed disabled:opacity-50"
          style={{ backgroundColor: "var(--accent-human)" }}
        >
          {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
          <span>Submit Answer</span>
        </button>
      </div>
    </form>
  );
}
