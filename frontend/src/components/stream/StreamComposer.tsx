import React, { useRef, useState } from "react";
import { CornerDownLeft, PauseCircle, Play } from "lucide-react";

export interface StreamComposerProps {
  value: string;
  disabled: boolean;
  disabledReason?: string;
  isPaused: boolean;
  pausedRev?: number;
  submitting?: boolean;
  onChange: (value: string) => void;
  onSubmit: (opts: { text: string; pauseAfterDelivery: boolean; resumeIfPaused: boolean }) => Promise<void> | void;
  onResume?: () => Promise<void> | void;
}

/**
 * IME-safe, auto-growing Steering Composer (§2.4, §7.1, Modern Web Guidance).
 *
 * - Blocks Enter submission during IME composition via BOTH `!e.nativeEvent.isComposing`
 *   AND `e.keyCode !== 229` (Safari WebKit bug 165004 fallback).
 * - Uses `field-sizing: content` with CSS Grid `data-replicated-value` fallback.
 */
export function StreamComposer({
  value,
  disabled,
  disabledReason,
  isPaused,
  pausedRev,
  submitting = false,
  onChange,
  onSubmit,
  onResume,
}: StreamComposerProps) {
  const [pauseAfter, setPauseAfter] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const handleSubmit = async (resumeIfPaused: boolean) => {
    const trimmed = value.trim();
    if (!trimmed || disabled || submitting) return;
    await onSubmit({
      text: trimmed,
      pauseAfterDelivery: pauseAfter,
      resumeIfPaused,
    });
    setPauseAfter(false);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      // Modern Web Guidance: IME-safe Enter-to-submit (Chrome/Firefox isComposing + Safari keyCode 229)
      if (e.nativeEvent.isComposing || e.keyCode === 229) {
        return;
      }
      e.preventDefault();
      void handleSubmit(isPaused);
    }
  };

  return (
    <div className="border-t border-[var(--border)] bg-[var(--surface)]">
      {/* Paused Status Bar (§2.5, §7.1) */}
      {isPaused && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--accent-attention)]/35 bg-[var(--accent-attention-soft)] px-3 py-1.5 text-xs">
          <span className="flex items-center gap-1.5 font-medium text-[var(--fg)]">
            <PauseCircle className="h-3.5 w-3.5 text-[var(--accent-attention)]" />
            <span>
              Paused{typeof pausedRev === "number" ? ` at rev ${pausedRev}` : ""} · 0 tok/min
            </span>
          </span>
          {onResume && !disabled && (
            <button
              type="button"
              onClick={() => void onResume()}
              className="inline-flex items-center gap-1 rounded bg-[var(--accent-focus)] px-2.5 py-0.5 text-[11px] font-medium text-white hover:opacity-95"
            >
              <Play className="h-3 w-3" />
              <span>Resume</span>
            </button>
          )}
        </div>
      )}

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void handleSubmit(isPaused);
        }}
        className="p-2.5"
      >
        <label htmlFor="steering-composer-input" className="visually-hidden">
          Steer reconstruction agent
        </label>
        <div
          className="growable-textarea-wrap rounded-md border border-[var(--border-strong)] bg-[var(--bg)] focus-within:border-[var(--accent-focus)]"
          data-replicated-value={value}
        >
          <textarea
            ref={textareaRef}
            id="steering-composer-input"
            value={value}
            disabled={disabled || submitting}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={handleKeyDown}
            rows={2}
            placeholder={
              disabled
                ? disabledReason ?? "Read-only run — steering disabled"
                : "Steer agent mid-run or reference @N02, @Root, R3… (Enter to queue, Shift+Enter newline)"
            }
            className="growable-textarea-field block bg-transparent px-2.5 py-2 text-xs text-[var(--fg)] placeholder:text-[var(--fg-subtle)] focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
          />
        </div>

        <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <label
            className={`inline-flex items-center gap-1.5 text-[var(--fg-muted)] select-none ${
              disabled ? "opacity-50" : "cursor-pointer"
            }`}
          >
            <input
              type="checkbox"
              checked={pauseAfter}
              disabled={disabled}
              onChange={(e) => setPauseAfter(e.target.checked)}
              className="h-3 w-3 accent-[var(--accent-human)]"
            />
            <span>Pause after delivery</span>
          </label>

          <div className="flex items-center gap-1.5">
            <button
              type="submit"
              disabled={disabled || submitting || !value.trim()}
              className="inline-flex items-center gap-1 rounded bg-[var(--accent-human)] px-2.5 py-1 text-[11px] font-medium text-white transition-opacity hover:opacity-95 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <span>{isPaused ? "Send & Resume" : "Queue Steer"}</span>
              <CornerDownLeft className="h-3 w-3" />
            </button>
          </div>
        </div>
      </form>
    </div>
  );
}
