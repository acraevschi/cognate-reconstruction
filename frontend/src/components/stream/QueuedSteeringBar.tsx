import React, { useState } from "react";
import { Check, Pencil, PauseCircle, X } from "lucide-react";
import type { QueuedInterventionDTO } from "@/types/api";

export interface QueuedSteeringBarProps {
  items: QueuedInterventionDTO[];
  onEdit: (id: string, text: string, pauseAfter: boolean) => Promise<void>;
  onCancel: (id: string) => Promise<void>;
}

/**
 * Muted Queued Steering Pill Bar above composer (§7.1).
 * Supports inline Edit, Pause-after toggle, and Cancel over file-backed interventions_inbox.jsonl
 * (handles 409 Conflict gracefully if already drained by orchestrator).
 */
export function QueuedSteeringBar({ items, onEdit, onCancel }: QueuedSteeringBarProps) {
  const pending = items.filter((i) => i.status === "queued");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editText, setEditText] = useState("");
  const [editPause, setEditPause] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [conflictNote, setConflictNote] = useState<string | null>(null);

  if (pending.length === 0 && !conflictNote) return null;

  const startEdit = (item: QueuedInterventionDTO) => {
    setEditingId(item.intervention_id);
    setEditText(item.text);
    setEditPause(item.pause_after_delivery);
    setConflictNote(null);
  };

  const commitEdit = async (id: string) => {
    if (!editText.trim()) return;
    setBusyId(id);
    setConflictNote(null);
    try {
      await onEdit(id, editText.trim(), editPause);
      setEditingId(null);
    } catch (err) {
      setConflictNote(
        err instanceof Error ? err.message : "Already drained at turn boundary.",
      );
      setEditingId(null);
    } finally {
      setBusyId(null);
    }
  };

  const handleCancel = async (id: string) => {
    setBusyId(id);
    setConflictNote(null);
    try {
      await onCancel(id);
    } catch (err) {
      setConflictNote(
        err instanceof Error ? err.message : "Already drained at turn boundary.",
      );
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="border-t border-[var(--border)] bg-[var(--surface-subtle)]/80 px-3 py-1.5 text-xs">
      {conflictNote && (
        <div className="mb-1 flex items-center justify-between text-[11px] text-[var(--accent-attention)]">
          <span>{conflictNote}</span>
          <button
            type="button"
            onClick={() => setConflictNote(null)}
            className="text-[var(--fg-muted)] hover:text-[var(--fg)]"
          >
            <X className="h-3 w-3" />
          </button>
        </div>
      )}

      <div className="space-y-1">
        {pending.map((item) => {
          const isEditing = editingId === item.intervention_id;
          const isBusy = busyId === item.intervention_id;
          return (
            <div
              key={item.intervention_id}
              className="flex flex-wrap items-center gap-1.5 rounded border border-[var(--accent-human)]/30 bg-[var(--surface)] px-2 py-1"
            >
              <span className="text-[10.5px] font-semibold uppercase tracking-wide text-[var(--accent-human)]">
                Queued
              </span>
              {isEditing ? (
                <div className="flex min-w-0 flex-1 flex-wrap items-center gap-1.5">
                  <input
                    type="text"
                    value={editText}
                    onChange={(e) => setEditText(e.target.value)}
                    onKeyDown={(e) => {
                      if (
                        e.key === "Enter" &&
                        !e.nativeEvent.isComposing &&
                        e.keyCode !== 229
                      ) {
                        e.preventDefault();
                        void commitEdit(item.intervention_id);
                      } else if (e.key === "Escape") {
                        setEditingId(null);
                      }
                    }}
                    className="min-w-[140px] flex-1 rounded border border-[var(--border-strong)] bg-[var(--bg)] px-1.5 py-0.5 text-xs text-[var(--fg)]"
                    autoFocus
                  />
                  <label className="inline-flex cursor-pointer items-center gap-1 text-[11px] text-[var(--fg-muted)]">
                    <input
                      type="checkbox"
                      checked={editPause}
                      onChange={(e) => setEditPause(e.target.checked)}
                    />
                    <span>Pause after</span>
                  </label>
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => void commitEdit(item.intervention_id)}
                    className="rounded bg-[var(--accent-human)] px-1.5 py-0.5 text-[11px] text-white"
                    aria-label="Save edited message"
                  >
                    <Check className="h-3 w-3" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setEditingId(null)}
                    className="rounded border border-[var(--border)] px-1.5 py-0.5 text-[11px] text-[var(--fg-muted)]"
                    aria-label="Cancel edit"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
              ) : (
                <>
                  <span className="min-w-0 flex-1 truncate text-[var(--fg)]">
                    “{item.text}”
                  </span>
                  {item.pause_after_delivery && (
                    <span className="inline-flex items-center gap-0.5 rounded bg-[var(--accent-attention-soft)] px-1.5 py-0.5 text-[10px] text-[var(--accent-attention)]">
                      <PauseCircle className="h-2.5 w-2.5" />
                      Pause after
                    </span>
                  )}
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => startEdit(item)}
                    title="Edit pending message"
                    aria-label="Edit pending message"
                    className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
                  >
                    <Pencil className="h-3 w-3" />
                  </button>
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => void handleCancel(item.intervention_id)}
                    title="Cancel pending message"
                    aria-label="Cancel pending message"
                    className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--error-soft)] hover:text-[var(--error)]"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
