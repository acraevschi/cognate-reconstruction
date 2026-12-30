import React, { useEffect, useRef } from "react";
import { AlertTriangle, ShieldAlert, Unlock, X } from "lucide-react";

export interface UnlockExternalModalProps {
  open: boolean;
  runName: string;
  inboxPath: string | null;
  submitting?: boolean;
  error?: string | null;
  onClose: () => void;
  onConfirmUnlock: () => Promise<void> | void;
}

/**
 * Native <dialog closedby="any"> Blind Benchmark Warning unlock modal (§7.4, Modern Web Guidance).
 */
export function UnlockExternalModal({
  open,
  runName,
  inboxPath,
  submitting = false,
  error = null,
  onClose,
  onConfirmUnlock,
}: UnlockExternalModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Safari fallback for closedby="any" backdrop click
  const handleDialogClick = (e: React.MouseEvent<HTMLDialogElement>) => {
    const dialog = dialogRef.current;
    if (!dialog || "closedBy" in HTMLDialogElement.prototype) return;
    if (e.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    const inside =
      rect.top <= e.clientY &&
      e.clientY <= rect.top + rect.height &&
      rect.left <= e.clientX &&
      e.clientX <= rect.left + rect.width;
    if (!inside) dialog.close();
  };

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: "any" } as Record<string, unknown>)}
      onClose={onClose}
      onClick={handleDialogClick}
      aria-labelledby="unlock-external-title"
      className="workbench-dialog max-w-lg"
    >
      <div className="flex items-center justify-between border-b border-[var(--border)] bg-[var(--accent-attention-soft)] px-4 py-3">
        <h2
          id="unlock-external-title"
          className="flex items-center gap-2 text-sm font-semibold text-[var(--fg)]"
        >
          <ShieldAlert className="h-4 w-4 text-[var(--accent-attention)]" />
          <span>Blind Benchmark Integrity Warning</span>
        </h2>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close modal"
          className="rounded p-1 text-[var(--fg-muted)] hover:bg-[var(--surface)]"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="space-y-3 p-4 text-xs text-[var(--fg)]">
        <p className="leading-relaxed">
          You are attached to an <strong>externally launched CLI run</strong> (
          <code className="ipa-dsl">{runName}</code>). Injecting steering messages, focus
          shifts, or lifecycle commands will modify its blind zero-prior evaluation trajectory.
        </p>

        <div className="rounded-md border border-[var(--border-strong)] bg-[var(--surface-subtle)] p-2.5">
          <div className="text-[11px] font-medium text-[var(--fg-muted)]">
            Target file-drop inbox:
          </div>
          <code className="ipa-dsl mt-1 block break-all text-[11px] text-[var(--fg)]">
            {inboxPath ?? "<run_dir>/interventions_inbox.jsonl"}
          </code>
        </div>

        <p className="flex items-start gap-1.5 text-[11px] text-[var(--fg-muted)]">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--accent-attention)]" />
          <span>
            This unlock is strictly <strong>in-memory for this server session</strong> and
            never persisted. If the external CLI process was not started with{" "}
            <code className="ipa-dsl">--interventions-inbox</code>, queued entries will remain
            unacknowledged.
          </span>
        </p>

        {error && (
          <div role="alert" className="rounded bg-[var(--error-soft)] px-2.5 py-1.5 text-[11px] text-[var(--error)]">
            {error}
          </div>
        )}
      </div>

      <div className="flex items-center justify-end gap-2 border-t border-[var(--border)] bg-[var(--surface-subtle)]/50 px-4 py-2.5">
        <button
          type="button"
          onClick={onClose}
          className="rounded border border-[var(--border-strong)] bg-[var(--surface)] px-3 py-1.5 text-xs font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
        >
          Keep Read-Only
        </button>
        <button
          type="button"
          disabled={submitting}
          onClick={() => void onConfirmUnlock()}
          className="inline-flex items-center gap-1.5 rounded bg-[var(--accent-attention)] px-3 py-1.5 text-xs font-medium text-white hover:opacity-95 disabled:opacity-50"
        >
          <Unlock className="h-3.5 w-3.5" />
          <span>{submitting ? "Unlocking…" : "Unlock Steering (Session Only)"}</span>
        </button>
      </div>
    </dialog>
  );
}
