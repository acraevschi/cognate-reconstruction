import React from "react";
import {
  AlertTriangle,
  Archive,
  CheckCircle2,
  ClipboardCheck,
  History,
  Info,
  MessageSquare,
  ShieldAlert,
  XCircle,
} from "lucide-react";
import type { QueuedInterventionDTO } from "@/types/api";
import type { BorrowingChronologyWarning, SelectedEntity } from "@/types/workbench";
import type { HumanInterventionMessage, WorkspaceSnapshot } from "@/types/workspace";

export interface DiagnosticsLedgerTabProps {
  snapshot: WorkspaceSnapshot;
  interventionsLog?: (HumanInterventionMessage | QueuedInterventionDTO)[];
  substanceAudit?: Record<string, unknown> | null;
  borrowingWarnings?: {
    bundleKey: string;
    donor: string;
    recipientNodeId: string;
    warning: BorrowingChronologyWarning;
  }[];
  onSelect?: (entity: SelectedEntity | null) => void;
}

function isQueuedIntervention(
  item: HumanInterventionMessage | QueuedInterventionDTO,
): item is QueuedInterventionDTO {
  return "status" in item;
}

function AuditChecklistEntries({ data, depth = 0 }: { data: Record<string, unknown>; depth?: number }) {
  const entries = Object.entries(data);
  if (entries.length === 0) {
    return <span className="text-[11.5px] text-[var(--fg-subtle)]">Empty audit object.</span>;
  }

  return (
    <div className={`flex flex-col gap-1.5 ${depth > 0 ? "border-l border-[var(--border)] pl-3" : ""}`}>
      {entries.map(([key, value]) => {
        if (typeof value === "boolean") {
          return (
            <div
              key={key}
              className="flex items-center justify-between gap-2 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/40 px-2.5 py-1.5 text-[12px]"
            >
              <span className="ipa-dsl text-[var(--fg)]">{key}</span>
              <span
                className="inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10.5px] font-medium"
                style={
                  value
                    ? {
                        color: "var(--accent-focus)",
                        backgroundColor: "var(--accent-focus-soft)",
                        borderColor: "color-mix(in srgb, var(--accent-focus) 30%, transparent)",
                      }
                    : {
                        color: "var(--accent-attention)",
                        backgroundColor: "var(--accent-attention-soft)",
                        borderColor: "color-mix(in srgb, var(--accent-attention) 30%, transparent)",
                      }
                }
              >
                {value ? (
                  <>
                    <CheckCircle2 className="h-3 w-3" /> pass
                  </>
                ) : (
                  <>
                    <XCircle className="h-3 w-3" /> flag
                  </>
                )}
              </span>
            </div>
          );
        }

        if (typeof value === "number" || typeof value === "string" || value === null) {
          return (
            <div
              key={key}
              className="flex flex-wrap items-center justify-between gap-2 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/30 px-2.5 py-1 text-[12px]"
            >
              <span className="ipa-dsl text-[var(--fg-muted)]">{key}</span>
              <span className="ipa-dsl tabular-nums text-[var(--fg)]">
                {value === null ? "null" : String(value)}
              </span>
            </div>
          );
        }

        if (Array.isArray(value)) {
          return (
            <div
              key={key}
              className="flex flex-col gap-1 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/30 px-2.5 py-1.5 text-[12px]"
            >
              <div className="flex items-center justify-between">
                <span className="ipa-dsl font-medium text-[var(--fg)]">{key}</span>
                <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                  {value.length} items
                </span>
              </div>
              {value.length > 0 && (
                <ul className="flex flex-col gap-0.5 pl-3 text-[11.5px] text-[var(--fg-muted)]">
                  {value.map((item, idx) => (
                    <li key={idx} className="list-disc">
                      {typeof item === "string" || typeof item === "number" || typeof item === "boolean"
                        ? String(item)
                        : JSON.stringify(item)}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          );
        }

        if (typeof value === "object") {
          return (
            <div key={key} className="flex flex-col gap-1.5">
              <div className="ipa-dsl text-[11.5px] font-semibold text-[var(--fg)]">{key}</div>
              <AuditChecklistEntries data={value as Record<string, unknown>} depth={depth + 1} />
            </div>
          );
        }

        return null;
      })}
    </div>
  );
}

export function DiagnosticsLedgerTab({
  snapshot,
  interventionsLog = [],
  substanceAudit = null,
  borrowingWarnings = [],
  onSelect,
}: DiagnosticsLedgerTabProps) {
  const openDiagnostics = snapshot.open_diagnostics ?? [];
  const archivedClades = snapshot.archived_clades ?? [];
  const revertedNotes = snapshot.reverted_history_notes ?? [];
  const declaredAmbiguities = snapshot.declared_ambiguities ?? [];

  const handleSelectBundle = (bundleKey: string) => {
    if (!onSelect) return;
    const ids = Object.values(snapshot.borrowings ?? {})
      .filter((b) => {
        const rec = b.recipient_node_id || b.taxon_id;
        return bundleKey.startsWith(`${b.donor}|${rec}|`);
      })
      .map((b) => b.borrowing_id);
    onSelect({ kind: "borrowing", bundleKey, borrowingIds: ids });
  };

  return (
    <div className="flex h-full min-h-0 flex-col overflow-y-auto bg-[var(--bg)] p-3">
      <div className="mx-auto flex w-full max-w-5xl flex-col gap-4">
        {/* 1. Open Diagnostics */}
        <section className="flex flex-col gap-2 rounded-md border border-[var(--border)] bg-[var(--surface)] p-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-1.5 text-[12px] font-semibold uppercase tracking-wide text-[var(--fg)]">
              <AlertTriangle
                className="h-3.5 w-3.5"
                style={{
                  color:
                    openDiagnostics.length > 0 ? "var(--accent-attention)" : "var(--fg-subtle)",
                }}
              />
              Open Diagnostics
            </h3>
            <span className="ipa-dsl tabular-nums text-[11px] text-[var(--fg-subtle)]">
              {openDiagnostics.length}
            </span>
          </div>
          {openDiagnostics.length === 0 ? (
            <div className="text-[12px] text-[var(--fg-muted)]">
              No open diagnostics at revision{" "}
              <span className="ipa-dsl tabular-nums">{snapshot.rev}</span>.
            </div>
          ) : (
            <ul className="flex flex-col gap-1.5">
              {openDiagnostics.map((msg, idx) => (
                <li
                  key={idx}
                  className="rounded border px-2.5 py-1.5 text-[12px] text-[var(--fg)]"
                  style={{
                    borderColor: "color-mix(in srgb, var(--accent-attention) 35%, transparent)",
                    backgroundColor: "var(--accent-attention-soft)",
                  }}
                >
                  {msg}
                </li>
              ))}
            </ul>
          )}
        </section>

        {/* 2. Borrowing Chronology Contradictions & Warnings */}
        <section className="flex flex-col gap-2 rounded-md border border-[var(--border)] bg-[var(--surface)] p-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-1.5 text-[12px] font-semibold uppercase tracking-wide text-[var(--fg)]">
              <ShieldAlert
                className="h-3.5 w-3.5"
                style={{
                  color: borrowingWarnings.some((w) => w.warning.severity === "error")
                    ? "var(--error)"
                    : borrowingWarnings.length > 0
                      ? "var(--accent-attention)"
                      : "var(--fg-subtle)",
                }}
              />
              Borrowing Chronology Warnings
            </h3>
            <span className="ipa-dsl tabular-nums text-[11px] text-[var(--fg-subtle)]">
              {borrowingWarnings.length}
            </span>
          </div>
          {borrowingWarnings.length === 0 ? (
            <div className="text-[12px] text-[var(--fg-muted)]">
              No borrowing chronology contradictions or stale constraints detected.
            </div>
          ) : (
            <div className="flex flex-col gap-1.5">
              {borrowingWarnings.map((entry, idx) => {
                const { severity, label, detail } = entry.warning;
                const isErr = severity === "error";
                const isAttn = severity === "attention";
                return (
                  <button
                    key={`${entry.bundleKey}-${idx}`}
                    type="button"
                    onClick={() => handleSelectBundle(entry.bundleKey)}
                    className="flex flex-col gap-0.5 rounded border p-2 text-left transition-colors hover:brightness-95"
                    style={{
                      borderColor: isErr
                        ? "color-mix(in srgb, var(--error) 40%, transparent)"
                        : isAttn
                          ? "color-mix(in srgb, var(--accent-attention) 40%, transparent)"
                          : "var(--border)",
                      backgroundColor: isErr
                        ? "var(--error-soft)"
                        : isAttn
                          ? "var(--accent-attention-soft)"
                          : "var(--surface-subtle)",
                    }}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[12px]">
                      <span
                        className="inline-flex items-center gap-1.5 font-semibold"
                        style={{
                          color: isErr
                            ? "var(--error)"
                            : isAttn
                              ? "var(--accent-attention)"
                              : "var(--fg)",
                        }}
                      >
                        {isErr ? (
                          <ShieldAlert className="h-3.5 w-3.5" />
                        ) : isAttn ? (
                          <AlertTriangle className="h-3.5 w-3.5" />
                        ) : (
                          <Info className="h-3.5 w-3.5" />
                        )}
                        {label}
                      </span>
                      <span className="ipa-dsl text-[11px] text-[var(--accent-contact)]">
                        {entry.donor} → {entry.recipientNodeId}
                      </span>
                    </div>
                    <div className="text-[11.5px] text-[var(--fg-muted)]">{detail}</div>
                  </button>
                );
              })}
            </div>
          )}
        </section>

        {/* 3. Declared Ambiguities & Root Ambiguity Flag */}
        <section className="flex flex-col gap-2 rounded-md border border-[var(--border)] bg-[var(--surface)] p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="flex items-center gap-1.5 text-[12px] font-semibold uppercase tracking-wide text-[var(--fg)]">
              <Info className="h-3.5 w-3.5 text-[var(--fg-subtle)]" />
              Declared Ambiguities
            </h3>
            <div className="flex items-center gap-2">
              <span
                className="rounded border px-1.5 py-0.5 text-[10.5px] font-medium"
                style={
                  snapshot.root_ambiguity_declared
                    ? {
                        color: "var(--accent-attention)",
                        backgroundColor: "var(--accent-attention-soft)",
                        borderColor: "color-mix(in srgb, var(--accent-attention) 35%, transparent)",
                      }
                    : {
                        color: "var(--fg-subtle)",
                        backgroundColor: "var(--surface-subtle)",
                        borderColor: "var(--border)",
                      }
                }
              >
                root_ambiguity_declared: {snapshot.root_ambiguity_declared ? "true" : "false"}
              </span>
              <span className="ipa-dsl tabular-nums text-[11px] text-[var(--fg-subtle)]">
                {declaredAmbiguities.length}
              </span>
            </div>
          </div>
          {declaredAmbiguities.length === 0 ? (
            <div className="text-[12px] text-[var(--fg-muted)]">No ambiguities declared.</div>
          ) : (
            <ul className="flex flex-col gap-1.5">
              {declaredAmbiguities.map((amb, idx) => (
                <li
                  key={idx}
                  className="rounded border border-[var(--border)] bg-[var(--surface-subtle)]/50 px-2.5 py-1.5 text-[12px] text-[var(--fg)]"
                >
                  {amb}
                </li>
              ))}
            </ul>
          )}
        </section>

        {/* 4. Archived Clades (arch*) */}
        <section className="flex flex-col gap-2 rounded-md border border-[var(--border)] bg-[var(--surface)] p-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-1.5 text-[12px] font-semibold uppercase tracking-wide text-[var(--fg)]">
              <Archive className="h-3.5 w-3.5 text-[var(--fg-subtle)]" />
              Archived Clades
            </h3>
            <span className="ipa-dsl tabular-nums text-[11px] text-[var(--fg-subtle)]">
              {archivedClades.length}
            </span>
          </div>
          {archivedClades.length === 0 ? (
            <div className="text-[12px] text-[var(--fg-muted)]">No dissolved clades archived.</div>
          ) : (
            <div className="flex flex-col gap-2">
              {archivedClades.map((arch) => (
                <div
                  key={arch.archive_id}
                  className="flex flex-col gap-1.5 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/40 p-2.5 text-[11.5px]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="ipa-dsl rounded bg-[var(--surface)] px-1.5 py-0.5 text-[11px] font-semibold text-[var(--fg)]">
                        {arch.archive_id}
                      </span>
                      <span className="ipa-dsl font-medium text-[var(--fg)]">
                        {arch.dissolved_node_id}
                      </span>
                      <span className="text-[var(--fg-subtle)]">
                        ({arch.member_leaf_ids.join(", ")})
                      </span>
                    </div>
                    <span className="ipa-dsl tabular-nums text-[10.5px] text-[var(--fg-subtle)]">
                      rev {arch.proposed_at_rev} → dissolved rev {arch.dissolved_at_rev}
                    </span>
                  </div>
                  {arch.original_rationale && (
                    <div>
                      <span className="font-semibold text-[var(--fg)]">Original rationale: </span>
                      <span className="text-[var(--fg-muted)]">{arch.original_rationale}</span>
                    </div>
                  )}
                  {arch.defining_rules_attempted.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1">
                      <span className="font-semibold text-[var(--fg)]">Attempted rules:</span>
                      {arch.defining_rules_attempted.map((r, i) => (
                        <span
                          key={i}
                          className="ipa-dsl rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5 text-[10.5px]"
                        >
                          {r}
                        </span>
                      ))}
                    </div>
                  )}
                  {arch.conflict_evidence_summary && (
                    <div>
                      <span className="font-semibold text-[var(--fg)]">Conflict evidence: </span>
                      <span className="text-[var(--fg-muted)]">
                        {arch.conflict_evidence_summary}
                      </span>
                    </div>
                  )}
                  {arch.dissolution_rationale && (
                    <div>
                      <span className="font-semibold text-[var(--fg)]">Dissolution: </span>
                      <span className="text-[var(--fg-muted)]">{arch.dissolution_rationale}</span>
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </section>

        {/* 5. Reverted History Notes */}
        <section className="flex flex-col gap-2 rounded-md border border-[var(--border)] bg-[var(--surface)] p-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-1.5 text-[12px] font-semibold uppercase tracking-wide text-[var(--fg)]">
              <History className="h-3.5 w-3.5 text-[var(--fg-subtle)]" />
              Reverted History Notes
            </h3>
            <span className="ipa-dsl tabular-nums text-[11px] text-[var(--fg-subtle)]">
              {revertedNotes.length}
            </span>
          </div>
          {revertedNotes.length === 0 ? (
            <div className="text-[12px] text-[var(--fg-muted)]">No revert events recorded.</div>
          ) : (
            <ul className="flex flex-col gap-1">
              {revertedNotes.map((note, idx) => (
                <li
                  key={idx}
                  className="rounded border border-[var(--border)] bg-[var(--surface-subtle)]/40 px-2.5 py-1.5 text-[12px] text-[var(--fg-muted)]"
                >
                  {note}
                </li>
              ))}
            </ul>
          )}
        </section>

        {/* 6. Human Interventions Log */}
        <section className="flex flex-col gap-2 rounded-md border border-[var(--border)] bg-[var(--surface)] p-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-1.5 text-[12px] font-semibold uppercase tracking-wide text-[var(--fg)]">
              <MessageSquare className="h-3.5 w-3.5 text-[var(--accent-human)]" />
              Human Interventions Log
            </h3>
            <span className="ipa-dsl tabular-nums text-[11px] text-[var(--fg-subtle)]">
              {interventionsLog.length}
            </span>
          </div>
          {interventionsLog.length === 0 ? (
            <div className="text-[12px] text-[var(--fg-muted)]">
              No human interventions logged.
            </div>
          ) : (
            <div className="flex flex-col gap-1.5">
              {interventionsLog.map((item) => {
                const queued = isQueuedIntervention(item);
                return (
                  <div
                    key={item.intervention_id}
                    className="flex flex-col gap-1 rounded border p-2.5 text-[12px]"
                    style={{
                      borderColor: "color-mix(in srgb, var(--accent-human) 30%, transparent)",
                      backgroundColor: "var(--accent-human-soft)",
                    }}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="ipa-dsl font-semibold text-[var(--accent-human)]">
                          {item.intervention_id}
                        </span>
                        <span className="rounded bg-[var(--surface)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                          {item.source}
                        </span>
                        {queued && (
                          <span className="rounded bg-[var(--surface)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--fg)]">
                            {item.status}
                          </span>
                        )}
                        {item.delivered_at_rev !== null && (
                          <span className="ipa-dsl tabular-nums text-[10px] text-[var(--fg-subtle)]">
                            delivered rev {item.delivered_at_rev}
                          </span>
                        )}
                      </div>
                      <span className="ipa-dsl text-[10px] text-[var(--fg-subtle)]">
                        {item.timestamp_utc}
                      </span>
                    </div>
                    <p className="text-[var(--fg)]">{item.text}</p>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* 7. substance_v2_audit structured checklist */}
        <section className="flex flex-col gap-2 rounded-md border border-[var(--border)] bg-[var(--surface)] p-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="flex items-center gap-1.5 text-[12px] font-semibold uppercase tracking-wide text-[var(--fg)]">
              <ClipboardCheck className="h-3.5 w-3.5 text-[var(--fg-subtle)]" />
              Substance Audit (v2)
            </h3>
          </div>
          {!substanceAudit ? (
            <div className="text-[12px] text-[var(--fg-muted)]">
              No <span className="ipa-dsl">substance_v2_audit</span> artifact available yet.
            </div>
          ) : (
            <AuditChecklistEntries data={substanceAudit} />
          )}
        </section>
      </div>
    </div>
  );
}
