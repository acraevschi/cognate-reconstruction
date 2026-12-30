import React from "react";
import { AlertTriangle, Lock, Unlock } from "lucide-react";

export interface ExternalRunBannerProps {
  isExternal: boolean;
  steeringUnlocked: boolean;
  isHistorical: boolean;
  inboxPath?: string | null;
  inboxUnacknowledged?: boolean;
  onRequestUnlock: () => void;
}

/**
 * External CLI Run Read-Only banner + Inbox Acknowledgement Warning (§1.2, §7.1, §7.4).
 */
export function ExternalRunBanner({
  isExternal,
  steeringUnlocked,
  isHistorical,
  inboxPath,
  inboxUnacknowledged = false,
  onRequestUnlock,
}: ExternalRunBannerProps) {
  if (isHistorical) {
    return (
      <div className="flex items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--surface-subtle)] px-3 py-1.5 text-xs text-[var(--fg-muted)]">
        <span className="flex items-center gap-1.5">
          <Lock className="h-3.5 w-3.5" />
          <span>Historical completed run · Read-only replay &amp; artifact inspection</span>
        </span>
      </div>
    );
  }

  if (!isExternal) return null;

  return (
    <div className="flex flex-col border-b border-[var(--border)]">
      {!steeringUnlocked ? (
        <div className="flex flex-wrap items-center justify-between gap-2 bg-[var(--accent-attention-soft)] px-3 py-1.5 text-xs text-[var(--fg)]">
          <span className="flex items-center gap-1.5">
            <Lock className="h-3.5 w-3.5 shrink-0 text-[var(--accent-attention)]" />
            <span>
              <strong>External CLI run (Read-Only)</strong> — zero-prior benchmark integrity protected.
            </span>
          </span>
          <button
            type="button"
            onClick={onRequestUnlock}
            className="inline-flex items-center gap-1 rounded border border-[var(--accent-attention)]/60 bg-[var(--surface)] px-2 py-0.5 text-[11px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
          >
            <Unlock className="h-3 w-3 text-[var(--accent-attention)]" />
            <span>Unlock steering (session only)</span>
          </button>
        </div>
      ) : (
        <div className="flex flex-wrap items-center justify-between gap-2 bg-[var(--accent-human-soft)] px-3 py-1.5 text-xs text-[var(--fg)]">
          <span className="flex items-center gap-1.5">
            <Unlock className="h-3.5 w-3.5 shrink-0 text-[var(--accent-human)]" />
            <span>
              External steering unlocked (session only)
              {inboxPath && (
                <span className="ml-1.5 ipa-dsl text-[10.5px] text-[var(--fg-muted)]">
                  → {inboxPath}
                </span>
              )}
            </span>
          </span>
        </div>
      )}

      {steeringUnlocked && inboxUnacknowledged && (
        <div
          role="alert"
          className="flex items-center gap-1.5 border-t border-[var(--accent-attention)]/30 bg-[var(--accent-attention-soft)] px-3 py-1 text-[11px] text-[var(--accent-attention)]"
        >
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
          <span>
            Inbox not acknowledged — external CLI process may not be polling{" "}
            <code className="ipa-dsl">interventions_inbox.jsonl</code>.
          </span>
        </div>
      )}
    </div>
  );
}
