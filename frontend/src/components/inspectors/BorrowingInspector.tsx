import React, { useMemo } from "react";
import {
  AlertTriangle,
  ArrowRight,
  ArrowUpRight,
  Info,
  Link2,
  MessageSquarePlus,
  ShieldAlert,
} from "lucide-react";
import { IpaText } from "@/components/common/IpaText";
import type { BundledBorrowing, SelectedEntity } from "@/types/workbench";
import type { BorrowingAnnotation, InputForm, WorkspaceSnapshot } from "@/types/workspace";

export interface BorrowingInspectorProps {
  bundleKey: string;
  borrowingIds: string[];
  snapshot: WorkspaceSnapshot;
  bundledBorrowings?: Record<string, BundledBorrowing>;
  formsById?: Record<string, InputForm>;
  onSelect?: (entity: SelectedEntity | null) => void;
  onInsertSteer?: (text: string) => void;
  onJumpToStreamEvent?: (query: {
    tool?: string;
    rev?: number;
    entityId?: string;
    eventId?: number;
  }) => void;
}

export function BorrowingInspector({
  bundleKey,
  borrowingIds,
  snapshot,
  bundledBorrowings,
  formsById = {},
  onSelect,
  onInsertSteer,
  onJumpToStreamEvent,
}: BorrowingInspectorProps) {
  const bundle = bundledBorrowings?.[bundleKey];

  const items: BorrowingAnnotation[] = useMemo(() => {
    if (bundle && bundle.items.length > 0) return bundle.items;
    const found: BorrowingAnnotation[] = [];
    for (const bid of borrowingIds) {
      for (const ann of Object.values(snapshot.borrowings ?? {})) {
        if (ann.borrowing_id === bid) {
          found.push(ann);
          break;
        }
      }
    }
    return found;
  }, [bundle, borrowingIds, snapshot.borrowings]);

  const sample = items[0];
  const donor = bundle?.donor ?? sample?.donor ?? "?";
  const recipientNodeId =
    bundle?.recipientNodeId ?? sample?.recipient_node_id ?? sample?.taxon_id ?? "?";
  const status = bundle?.status ?? sample?.status ?? "borrowed";
  const afterRule = bundle?.afterRule ?? sample?.after_rule ?? null;
  const beforeRule = bundle?.beforeRule ?? sample?.before_rule ?? null;
  const warnings = bundle?.warnings ?? [];

  if (items.length === 0) {
    return (
      <div className="p-4 text-[12.5px] text-[var(--fg-muted)]">
        Borrowing bundle <span className="ipa-dsl">{bundleKey}</span> has no matching annotations at
        revision <span className="ipa-dsl tabular-nums">{snapshot.rev}</span>.
      </div>
    );
  }

  const jumpToRecipientRule = (ruleId: string) => {
    if (!onSelect) return;
    const node = snapshot.nodes[recipientNodeId];
    if (node?.parent_id) {
      onSelect({
        kind: "branch",
        parentId: node.parent_id,
        childId: recipientNodeId,
        edgeKey: `${node.parent_id}->${recipientNodeId}`,
        ruleId,
      });
    }
  };

  return (
    <div className="flex flex-col gap-3 p-3">
      {/* Bundle header */}
      <div
        className="flex flex-col gap-2 rounded-md border p-2.5"
        style={{
          borderColor:
            status === "suspect"
              ? "color-mix(in srgb, var(--accent-attention) 40%, transparent)"
              : status === "inherited"
                ? "var(--border)"
                : "color-mix(in srgb, var(--accent-contact) 38%, transparent)",
          backgroundColor:
            status === "suspect"
              ? "var(--accent-attention-soft)"
              : status === "inherited"
                ? "var(--surface-subtle)"
                : "var(--accent-contact-soft)",
        }}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5 text-[13.5px] font-semibold text-[var(--fg)]">
            <Link2
              className="h-3.5 w-3.5"
              style={{
                color:
                  status === "inherited"
                    ? "var(--fg-muted)"
                    : status === "suspect"
                      ? "var(--accent-attention)"
                      : "var(--accent-contact)",
              }}
            />
            <span className="ipa-dsl">{donor}</span>
            <ArrowRight className="h-3.5 w-3.5 text-[var(--fg-subtle)]" />
            <span className="ipa-dsl">{recipientNodeId}</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="ipa-dsl tabular-nums rounded bg-[var(--surface)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--accent-contact)]">
              {items.length} {items.length === 1 ? "form" : "forms"}
            </span>
            <span className="rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--fg-muted)]">
              {status}
            </span>
          </div>
        </div>

        {/* Relative chronology bounds */}
        <div className="flex flex-wrap items-center gap-2 border-t border-[var(--border)] pt-2 text-[11px] text-[var(--fg-muted)]">
          <span>Chronology window:</span>
          <span className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5 ipa-dsl text-[10.5px]">
            <span>after:</span>
            {afterRule ? (
              <button
                type="button"
                onClick={() => jumpToRecipientRule(afterRule)}
                className="font-semibold text-[var(--fg)] underline-offset-2 hover:underline"
              >
                {afterRule}
              </button>
            ) : (
              <span className="text-[var(--fg-subtle)]">branch start</span>
            )}
          </span>
          <span className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5 ipa-dsl text-[10.5px]">
            <span>before:</span>
            {beforeRule ? (
              <button
                type="button"
                onClick={() => jumpToRecipientRule(beforeRule)}
                className="font-semibold text-[var(--fg)] underline-offset-2 hover:underline"
              >
                {beforeRule}
              </button>
            ) : (
              <span className="text-[var(--fg-subtle)]">branch end</span>
            )}
          </span>
          {bundle?.placementKind && (
            <span className="rounded bg-[var(--surface)] px-1.5 py-0.5 text-[10px] text-[var(--fg-subtle)]">
              placement: {bundle.placementKind}
            </span>
          )}
        </div>

        {bundle?.stratumLabels && bundle.stratumLabels.length > 0 && (
          <div className="flex flex-wrap items-center gap-1 text-[10.5px]">
            <span className="text-[var(--fg-subtle)]">Strata:</span>
            {bundle.stratumLabels.map((lbl) => (
              <span
                key={lbl}
                className="rounded border border-[var(--border)] bg-[var(--surface)] px-1.5 py-0.5 text-[var(--fg)]"
              >
                {lbl}
              </span>
            ))}
          </div>
        )}

        {onInsertSteer && (
          <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
            <button
              type="button"
              onClick={() => onInsertSteer(`contact ${donor}→${recipientNodeId} `)}
              className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-[11.5px] font-medium text-[var(--fg)] transition-colors hover:border-[var(--accent-human)] hover:text-[var(--accent-human)]"
            >
              <MessageSquarePlus className="h-3.5 w-3.5" />
              Steer about contact
            </button>
          </div>
        )}
      </div>

      {/* ALL Chronology Warnings */}
      {warnings.length > 0 && (
        <div className="flex flex-col gap-1.5">
          <div className="text-[11px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
            Chronology Diagnostics ({warnings.length})
          </div>
          {warnings.map((w, idx) => {
            const isErr = w.severity === "error";
            const isAttn = w.severity === "attention";
            return (
              <div
                key={idx}
                className="flex items-start gap-2 rounded-md border p-2 text-[11.5px]"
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
                {isErr ? (
                  <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--error)]" />
                ) : isAttn ? (
                  <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--accent-attention)]" />
                ) : (
                  <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--fg-muted)]" />
                )}
                <div className="flex flex-col gap-0.5">
                  <span
                    className="font-semibold"
                    style={{
                      color: isErr
                        ? "var(--error)"
                        : isAttn
                          ? "var(--accent-attention)"
                          : "var(--fg)",
                    }}
                  >
                    {w.label}
                  </span>
                  <span className="text-[var(--fg-muted)]">{w.detail}</span>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Annotations list */}
      <div className="flex flex-col gap-1.5">
        <div className="text-[11px] font-semibold uppercase tracking-wide text-[var(--fg-subtle)]">
          Bundled Annotations ({items.length})
        </div>

        <div className="flex flex-col gap-2">
          {items.map((ann) => {
            const form = formsById[ann.form_id];
            return (
              <div
                key={ann.borrowing_id}
                className="flex flex-col gap-1.5 rounded-md border border-[var(--border)] bg-[var(--surface)] p-2.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span
                      className="ipa-dsl rounded border px-1.5 py-0.5 text-[11px] font-semibold"
                      style={{
                        color: "var(--accent-contact)",
                        backgroundColor: "var(--accent-contact-soft)",
                        borderColor: "color-mix(in srgb, var(--accent-contact) 30%, transparent)",
                      }}
                    >
                      {ann.borrowing_id}
                    </span>
                    <span className="text-[12px] font-medium text-[var(--fg)]">
                      {ann.concept_id}
                    </span>
                    {ann.stratum_label && (
                      <span className="rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 text-[10px] text-[var(--fg-muted)]">
                        {ann.stratum_label}
                      </span>
                    )}
                  </div>
                  <span className="ipa-dsl text-[10.5px] text-[var(--fg-subtle)]">
                    {ann.form_id}
                  </span>
                </div>

                {/* Attested IPA segments */}
                <div className="flex flex-wrap items-center gap-2 rounded border border-[var(--border)] bg-[var(--surface-subtle)]/50 px-2 py-1">
                  <button
                    type="button"
                    onClick={() => onSelect?.({ kind: "leaf", taxonId: ann.taxon_id })}
                    className="taxon-label text-[11.5px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)]"
                  >
                    {ann.taxon_id}
                  </button>
                  {form ? (
                    <IpaText
                      segments={form.segments}
                      morphemeChips
                      className="text-[13px] font-medium text-[var(--fg)]"
                    />
                  ) : (
                    <span className="text-[11px] italic text-[var(--fg-subtle)]">
                      (form segments unavailable)
                    </span>
                  )}
                </div>

                {/* Exact bounds per annotation */}
                <div className="flex flex-wrap items-center gap-2 ipa-dsl text-[10.5px] text-[var(--fg-muted)]">
                  <span>after_rule: {ann.after_rule ?? "null"}</span>
                  <span>·</span>
                  <span>before_rule: {ann.before_rule ?? "null"}</span>
                  <span>·</span>
                  <span>rev {ann.updated_at_rev}</span>
                </div>

                {ann.rationale && (
                  <p className="text-[11.5px] leading-relaxed text-[var(--fg-muted)]">
                    {ann.rationale}
                  </p>
                )}

                {onJumpToStreamEvent && (
                  <div className="flex justify-end border-t border-[var(--border)] pt-1">
                    <button
                      type="button"
                      onClick={() =>
                        onJumpToStreamEvent({
                          tool: "mark_borrowing",
                          rev: ann.updated_at_rev,
                          entityId: ann.borrowing_id,
                        })
                      }
                      className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--accent-contact)] hover:underline"
                    >
                      <ArrowUpRight className="h-3.5 w-3.5" />
                      Jump to mark_borrowing in stream
                    </button>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
