/**
 * Special Lifecycle Cards (§4.4):
 * - CompactionDividerCard
 * - RevertWorkspaceCard
 * - HumanSteeringBubble
 * - FinalizeAuditCard
 */

import { useState } from "react";
import * as Accordion from "@radix-ui/react-accordion";
import {
  AlertOctagon,
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  Code2,
  Download,
  FileCheck2,
  GitCompare,
  Image as ImageIcon,
  Loader2,
  PauseCircle,
  Play,
  RotateCcw,
  Square,
  UserCheck,
  Wrench,
} from "lucide-react";
import {
  extractNotebookFromStreamItem,
  type ParsedCompactionNotebook,
} from "@/lib/streamTimeline";
import type { UIStreamItem } from "@/types/api";

function asObj(val: unknown): Record<string, unknown> | null {
  return val !== null && typeof val === "object" && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

function asNum(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function asStr(val: unknown): string | null {
  return typeof val === "string" && val.trim().length > 0 ? val.trim() : null;
}

function asArr(val: unknown): unknown[] | null {
  return Array.isArray(val) ? val : null;
}

function fmtK(tokens: number | null): string {
  if (tokens === null) return "?";
  if (tokens >= 1000) return `${Math.round(tokens / 1000)}k`;
  return String(tokens);
}

/* -------------------------------------------------------------------------- */
/* 1. Context Compaction Divider                                              */
/* -------------------------------------------------------------------------- */

export interface CompactionDividerCardProps {
  item: UIStreamItem;
  notebook?: ParsedCompactionNotebook | null;
  mergedItems?: UIStreamItem[];
  onResume?: () => void;
}

export function CompactionDividerCard({
  item,
  notebook: propNotebook,
  mergedItems = [],
  onResume,
}: CompactionDividerCardProps) {
  const [showRawJson, setShowRawJson] = useState(false);

  const allItems = mergedItems.length > 0 ? mergedItems : [item];
  const notebook =
    propNotebook ??
    allItems.reduce<ParsedCompactionNotebook | null>(
      (acc, cur) => acc ?? extractNotebookFromStreamItem(cur),
      null,
    );

  // Merge metadata across coalesced compaction items (triggered + notebook turn + completed)
  let tokensBefore: number | null = null;
  let tokensAfter: number | null = null;
  let phase: string | null = null;
  let isPrespillPaused = item.kind === "compaction_prespill_paused";

  for (const it of allItems) {
    const ex = it.payload_excerpt ?? {};
    const r = asObj(it.result);
    if (tokensBefore === null) {
      tokensBefore =
        asNum(ex.tokens_before) ??
        asNum(ex.context_tokens_before) ??
        asNum(r?.tokens_before);
    }
    if (tokensAfter === null) {
      tokensAfter =
        asNum(ex.tokens_after) ??
        asNum(ex.context_tokens_after) ??
        asNum(it.board?.context_tokens_used) ??
        asNum(r?.tokens_after);
    }
    if (phase === null) {
      phase = asStr(ex.phase_completed) ?? asStr(it.arguments?.phase_completed);
    }
    if (it.kind === "compaction_prespill_paused") {
      isPrespillPaused = true;
    }
  }

  const activeCount = notebook?.active_hypotheses_in_flight.length ?? 0;
  const puzzleCount = notebook?.open_concept_puzzles.length ?? 0;
  const ruledOutCount = notebook?.ruled_out_ideas.length ?? 0;
  const nextStepsCount = notebook?.immediate_next_steps.length ?? 0;

  const summaryBits: string[] = [];
  if (activeCount > 0) {
    summaryBits.push(
      `${activeCount} active ${activeCount === 1 ? "hypothesis" : "hypotheses"}`,
    );
  }
  if (puzzleCount > 0) {
    summaryBits.push(`${puzzleCount} open ${puzzleCount === 1 ? "puzzle" : "puzzles"}`);
  }
  if (summaryBits.length === 0 && nextStepsCount > 0) {
    summaryBits.push(`${nextStepsCount} next ${nextStepsCount === 1 ? "step" : "steps"}`);
  }
  if (summaryBits.length === 0 && (tokensBefore !== null || tokensAfter !== null)) {
    summaryBits.push(`${fmtK(tokensBefore)} → ${fmtK(tokensAfter)} tok`);
  }

  const headline =
    summaryBits.length > 0
      ? `Memory summarized · ${summaryBits.join(", ")}`
      : "Memory summarized";

  const rawJsonString = notebook
    ? JSON.stringify(notebook.raw, null, 2)
    : JSON.stringify(
        {
          kind: item.kind,
          rev: item.rev,
          summary: item.summary,
          payload_excerpt: item.payload_excerpt,
          result: item.result ?? null,
        },
        null,
        2,
      );

  const sections = notebook
    ? (
        [
          { title: "Working Summary", items: notebook.active_hypotheses_in_flight },
          { title: "Ruled-Out Ideas", items: notebook.ruled_out_ideas },
          { title: "Open Puzzles", items: notebook.open_concept_puzzles },
          { title: "Next Steps", items: notebook.immediate_next_steps },
        ] as const
      ).filter((s) => s.items.length > 0)
    : [];

  return (
    <div className="min-w-0 max-w-full space-y-2 py-1" data-lifecycle="compaction">
      <Accordion.Root type="single" collapsible>
        <Accordion.Item value="notebook" className="border-0">
          <div className="flex min-w-0 items-center gap-2 text-[11px] text-[var(--fg-subtle)]">
            <div className="h-px flex-1 bg-[var(--border)]" />
            <Accordion.Header className="m-0 min-w-0">
              <Accordion.Trigger className="group inline-flex max-w-full items-center gap-1.5 rounded-full border border-[var(--border)] bg-[var(--surface-subtle)]/80 px-2.5 py-0.5 text-[11px] text-[var(--fg-muted)] transition-colors hover:border-[var(--border-strong)] hover:text-[var(--fg)]">
                <span className="truncate font-medium">{headline}</span>
                <ChevronRight
                  className="h-3 w-3 shrink-0 text-[var(--fg-subtle)] transition-transform duration-150 group-data-[state=open]:rotate-90"
                  aria-hidden="true"
                />
              </Accordion.Trigger>
            </Accordion.Header>
            <div className="h-px flex-1 bg-[var(--border)]" />
          </div>

          <Accordion.Content className="mt-2 min-w-0 max-w-full overflow-hidden rounded-md border border-[var(--border)] bg-[var(--surface)] p-3 text-[12px] text-[var(--fg-muted)]">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)]/70 pb-1.5 text-[11px]">
              <div className="flex flex-wrap items-center gap-2 text-[var(--fg-subtle)]">
                {phase && (
                  <span>
                    Phase: <strong className="font-medium text-[var(--fg)]">{phase}</strong>
                  </span>
                )}
                {(tokensBefore !== null || tokensAfter !== null) && (
                  <span className="font-mono tabular-nums">
                    {fmtK(tokensBefore)} → {fmtK(tokensAfter)} tok
                  </span>
                )}
                {ruledOutCount > 0 && (
                  <span>
                    {ruledOutCount} ruled-out {ruledOutCount === 1 ? "idea" : "ideas"}
                  </span>
                )}
              </div>
              <button
                type="button"
                onClick={() => setShowRawJson((v) => !v)}
                aria-pressed={showRawJson}
                className="inline-flex shrink-0 items-center gap-1 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-0.5 text-[10.5px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)]"
              >
                <Code2 className="h-3 w-3" aria-hidden="true" />
                <span>{showRawJson ? "Summary" : "Technical JSON"}</span>
              </button>
            </div>

            {showRawJson ? (
              <pre className="ipa-msa max-h-64 max-w-full overflow-x-auto whitespace-pre-wrap break-words rounded border border-[var(--border)] bg-[var(--bg)] p-2.5 text-[10.5px] leading-relaxed text-[var(--fg)]">
                {rawJsonString}
              </pre>
            ) : sections.length > 0 ? (
              <div className="space-y-3">
                {sections.map((sec) => (
                  <div key={sec.title} className="min-w-0">
                    <h4 className="mb-1 text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                      {sec.title}
                    </h4>
                    <ul className="list-disc space-y-1 pl-4 text-[12px] leading-relaxed text-[var(--fg)]">
                      {sec.items.map((line, i) => (
                        <li key={i} className="break-words">
                          {line}
                        </li>
                      ))}
                    </ul>
                  </div>
                ))}
              </div>
            ) : (
              <div className="break-words text-[11.5px] text-[var(--fg-muted)]">
                {item.summary || "Conversation memory was summarized while retaining the full family tree, sound changes, and your notes."}
              </div>
            )}
          </Accordion.Content>
        </Accordion.Item>
      </Accordion.Root>

      {isPrespillPaused && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--accent-attention)]/45 bg-[var(--accent-attention-soft)] px-3 py-2 text-[12px]">
          <div className="flex items-center gap-2 text-[var(--fg)]">
            <PauseCircle className="h-4 w-4 shrink-0 text-[var(--accent-attention)]" />
            <span>
              <strong>Pre-spill pause:</strong> Memory summarization completed cleanly and paused before the next turn.
            </span>
          </div>
          {onResume && (
            <button
              type="button"
              onClick={onResume}
              className="inline-flex items-center gap-1 rounded border border-[var(--accent-attention)]/50 bg-[var(--surface)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--accent-attention)] hover:bg-[var(--bg)]"
            >
              <Play className="h-3 w-3" />
              <span>Resume</span>
            </button>
          )}
        </div>
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 2. Revert Workspace Monotonic Marker                                       */
/* -------------------------------------------------------------------------- */

export interface RevertWorkspaceCardProps {
  item: UIStreamItem;
  cleanMode?: boolean;
  onOpenDiff?: (fromRev: number, toRev: number) => void;
}

export function RevertWorkspaceCard({
  item,
  cleanMode = false,
  onOpenDiff,
}: RevertWorkspaceCardProps) {
  const res = asObj(item.result);
  const args = item.arguments ?? {};
  const excerpt = item.payload_excerpt ?? {};

  const newRev = asNum(res?.new_rev) ?? asNum(excerpt.new_rev) ?? item.rev;
  const prevRev = newRev > 0 ? newRev - 1 : 0;
  const restoredFromRev =
    asNum(args.target_rev) ??
    asNum(args.to_rev) ??
    asNum(res?.reverted_to_rev) ??
    asNum(excerpt.reverted_to_rev) ??
    asNum(excerpt.to_rev);
  const rationale = asStr(args.rationale) ?? asStr(res?.rationale);

  return (
    <div className="flex items-stretch gap-2" data-lifecycle="revert_workspace">
      {!cleanMode && (
        <div className="flex w-[54px] shrink-0 justify-end pt-1.5">
          <span className="inline-flex h-5 items-center rounded border border-[var(--accent-attention)]/45 bg-[var(--accent-attention-soft)] px-1.5 font-mono text-[10.5px] font-semibold tabular-nums text-[var(--accent-attention)]">
            rev {newRev}
          </span>
        </div>
      )}

      <div className="min-w-0 flex-1 rounded-md border border-[var(--accent-attention)]/45 bg-[var(--accent-attention-soft)] px-3 py-2 text-[12px]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5 text-[var(--fg)]">
            <RotateCcw className="h-3.5 w-3.5 shrink-0 text-[var(--accent-attention)]" />
            <span className="font-mono font-semibold tabular-nums">
              rev {prevRev} → rev {newRev}
            </span>
            {restoredFromRev !== null && (
              <span className="text-[var(--fg-muted)]">
                (restored from rev {restoredFromRev})
              </span>
            )}
            <span className="text-[var(--fg-muted)]">· lexical annotations preserved</span>
          </div>

          {onOpenDiff && (
            <button
              type="button"
              onClick={() => onOpenDiff(prevRev, newRev)}
              className="inline-flex shrink-0 items-center gap-1 rounded border border-[var(--border-strong)] bg-[var(--surface)] px-2 py-0.5 text-[11px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
            >
              <GitCompare className="h-3 w-3" />
              <span>
                Diff rev {prevRev} vs rev {newRev} ↗
              </span>
            </button>
          )}
        </div>

        {rationale && (
          <p className="mt-1 text-[11.5px] text-[var(--fg-muted)]">{rationale}</p>
        )}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 3. Human Steering Bubble                                                   */
/* -------------------------------------------------------------------------- */

export interface HumanSteeringBubbleProps {
  item: UIStreamItem;
  cleanMode?: boolean;
}

export function HumanSteeringBubble({ item, cleanMode = false }: HumanSteeringBubbleProps) {
  const excerpt = item.payload_excerpt ?? {};
  const text = asStr(excerpt.text) ?? asStr(excerpt.human_reply) ?? item.summary;
  const turn = item.turn ?? asNum(excerpt.delivered_at_turn);
  const rev = item.rev ?? asNum(excerpt.delivered_at_rev) ?? 0;

  return (
    <div
      className="flex items-stretch gap-2"
      data-lifecycle="human_steering"
    >
      {!cleanMode && <div className="w-[54px] shrink-0" aria-hidden="true" />}
      <div className="min-w-0 flex-1 rounded-lg border border-[var(--accent-human)]/50 bg-[var(--accent-human-soft)] px-3 py-2 text-[12.5px]">
        <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-[var(--accent-human)]">
            <UserCheck className="h-3.5 w-3.5 shrink-0" />
            <span>Linguist Steering</span>
          </div>
          <span className="rounded border border-[var(--accent-human)]/30 bg-[var(--surface)] px-1.5 py-px font-mono text-[10.5px] tabular-nums text-[var(--accent-human)]">
            {turn !== null ? `Delivered at turn ${turn} · rev ${rev}` : `Delivered · rev ${rev}`}
          </span>
        </div>
        <p className="whitespace-pre-wrap break-words leading-relaxed text-[var(--fg)]">
          {text}
        </p>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 4. Finalize Reconstruction Audit & Export Card                             */
/* -------------------------------------------------------------------------- */

export interface FinalizeAuditCardProps {
  item: UIStreamItem;
  substanceAudit?: Record<string, unknown> | null;
  availableArtifacts?: string[];
  cleanMode?: boolean;
  onExportArtifact?: (name: string) => void;
  onExportSvg?: () => void;
}

export function FinalizeAuditCard({
  item,
  substanceAudit = null,
  availableArtifacts = [],
  cleanMode = false,
  onExportArtifact,
  onExportSvg,
}: FinalizeAuditCardProps) {
  const res = asObj(item.result);
  const excerpt = item.payload_excerpt ?? {};

  const finalNewick =
    asStr(res?.newick) ?? asStr(res?.final_newick) ?? asStr(excerpt.newick) ?? null;
  const protoCoverage =
    asStr(res?.proto_coverage) ??
    (asNum(res?.proto_form_count) !== null && asNum(res?.total_expected_proto_forms) !== null
      ? `${res?.proto_form_count}/${res?.total_expected_proto_forms}`
      : null);
  const rawFit =
    asNum(res?.forward_exact_match_rate) ??
    asNum(res?.family_exact_match_rate) ??
    asNum(excerpt.forward_exact_match_rate);
  const fitPct =
    rawFit !== null
      ? `${(rawFit <= 1 && rawFit >= 0 ? rawFit * 100 : rawFit).toFixed(1)}%`
      : null;

  const declaredAmbiguities =
    asArr(res?.declared_ambiguities) ?? asArr(excerpt.declared_ambiguities) ?? [];

  const auditSource = substanceAudit ?? asObj(res?.substance_v2_audit);
  const auditPassed =
    typeof auditSource?.passed === "boolean" ? auditSource.passed : null;
  const evaluatorVersion = asStr(auditSource?.evaluator_version);
  const blockingCount =
    asNum(auditSource?.blocking_count) ?? asNum(auditSource?.tier1_defects);
  const advisoryCount =
    asNum(auditSource?.advisory_count) ?? asNum(auditSource?.tier2_warnings);
  const backfilledSlotCount = asNum(auditSource?.backfilled_proto_slot_count);
  const backfilledByNode = asObj(auditSource?.backfilled_proto_slots_by_node);
  const checksExecuted = asArr(auditSource?.checks_executed)?.filter(
    (c): c is string => typeof c === "string",
  );
  const countsByCheck = asObj(auditSource?.counts_by_check);
  const auditFindings = (asArr(auditSource?.findings) ?? [])
    .map((f) => asObj(f))
    .filter((f): f is Record<string, unknown> => f !== null);

  // Fallback primitive-only entries for simple custom audit dicts (never String(object)!)
  const extraScalarChecks = auditSource
    ? Object.entries(auditSource).filter(
        ([k, v]) =>
          ![
            "passed",
            "evaluator_version",
            "audit_mode",
            "dataset_id",
            "rev",
            "blocking_count",
            "advisory_count",
            "tier1_defects",
            "tier2_warnings",
            "backfilled_proto_slot_count",
          ].includes(k) &&
          (typeof v === "boolean" || typeof v === "number" || typeof v === "string"),
      )
    : [];

  const exportTargets =
    availableArtifacts.length > 0
      ? availableArtifacts.filter(
          (name) =>
            name.endsWith(".json") ||
            name.endsWith(".nwk") ||
            name.endsWith(".newick") ||
            name.endsWith(".md"),
        )
      : ["synthphylo_submission.json", "substance_v2_audit.json"];

  return (
    <div className="flex items-stretch gap-2" data-lifecycle="finalize_audit">
      {!cleanMode && (
        <div className="flex w-[54px] shrink-0 justify-end pt-1.5">
          <span className="inline-flex h-5 items-center rounded border border-[var(--accent-focus)]/50 bg-[var(--accent-focus-soft)] px-1.5 font-mono text-[10.5px] font-semibold tabular-nums text-[var(--accent-focus)]">
            rev {item.rev}
          </span>
        </div>
      )}

      <div className="min-w-0 flex-1 space-y-3 overflow-hidden rounded-lg border-2 border-[var(--accent-focus)]/50 bg-[var(--surface)] p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-[13px] font-semibold text-[var(--fg)]">
            <FileCheck2 className="h-4 w-4 shrink-0 text-[var(--accent-focus)]" />
            <span>Reconstruction Finalized</span>
          </div>
          <span className="inline-flex items-center gap-1 rounded-full border border-[var(--accent-focus)]/40 bg-[var(--accent-focus-soft)] px-2 py-0.5 text-[10.5px] font-medium text-[var(--accent-focus)]">
            <CheckCircle2 className="h-3 w-3" />
            rev {item.rev}
          </span>
        </div>

        {/* KPI strip */}
        {(protoCoverage || fitPct) && (
          <div className="grid grid-cols-2 gap-2 text-[11.5px] sm:grid-cols-3">
            {fitPct && (
              <div className="rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5">
                <div className="text-[10px] uppercase tracking-wider text-[var(--fg-subtle)]">
                  Exact-Match Fit
                </div>
                <div className="font-mono text-[14px] font-semibold tabular-nums text-[var(--accent-focus)]">
                  {fitPct}
                </div>
              </div>
            )}
            {protoCoverage && (
              <div className="rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5">
                <div className="text-[10px] uppercase tracking-wider text-[var(--fg-subtle)]">
                  Proto Coverage
                </div>
                <div className="font-mono text-[14px] font-semibold tabular-nums text-[var(--fg)]">
                  {protoCoverage}
                </div>
              </div>
            )}
            <div className="rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5">
              <div className="text-[10px] uppercase tracking-wider text-[var(--fg-subtle)]">
                Ambiguities
              </div>
              <div className="font-mono text-[14px] font-semibold tabular-nums text-[var(--fg)]">
                {declaredAmbiguities.length}
              </div>
            </div>
          </div>
        )}

        {/* Final Newick */}
        {finalNewick && (
          <div>
            <div className="mb-1 text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
              Final Newick
            </div>
            <pre className="ipa-msa overflow-x-auto rounded border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 text-[11px] text-[var(--fg)]">
              {finalNewick}
            </pre>
          </div>
        )}

        {/* Structured substance_v2_audit summary (never renders raw [object Object]) */}
        {auditSource && (
          <div className="space-y-2 rounded border border-[var(--border)] bg-[var(--bg)] p-2.5 text-[11px]">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] pb-1.5">
              <div className="flex min-w-0 items-center gap-1.5">
                <span className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                  substance_v2_audit
                </span>
                {evaluatorVersion && (
                  <span className="ipa-dsl rounded bg-[var(--surface-subtle)] px-1.5 py-px text-[10px] text-[var(--fg-muted)]">
                    {evaluatorVersion}
                  </span>
                )}
              </div>
              {auditPassed !== null && (
                <span
                  className={`rounded-full px-2 py-px font-mono text-[10.5px] font-semibold ${
                    auditPassed
                      ? "bg-[var(--accent-focus-soft)] text-[var(--accent-focus)]"
                      : "bg-[var(--error-soft)] text-[var(--error)]"
                  }`}
                >
                  {auditPassed ? "PASS" : "FAIL"}
                </span>
              )}
            </div>

            {/* Key audit counts */}
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px]">
              {blockingCount !== null && (
                <span className="tabular-nums">
                  <span className="text-[var(--fg-muted)]">Blocking: </span>
                  <strong
                    className={
                      blockingCount > 0 ? "text-[var(--error)]" : "text-[var(--accent-focus)]"
                    }
                  >
                    {blockingCount}
                  </strong>
                </span>
              )}
              {advisoryCount !== null && (
                <span className="tabular-nums">
                  <span className="text-[var(--fg-muted)]">Advisory: </span>
                  <strong
                    className={
                      advisoryCount > 0 ? "text-[var(--accent-attention)]" : "text-[var(--fg)]"
                    }
                  >
                    {advisoryCount}
                  </strong>
                </span>
              )}
              {backfilledSlotCount !== null && (
                <span
                  className="tabular-nums"
                  title={
                    backfilledByNode
                      ? Object.entries(backfilledByNode)
                          .map(([n, c]) => `${n}: ${String(c)}`)
                          .join(", ")
                      : undefined
                  }
                >
                  <span className="text-[var(--fg-muted)]">Backfilled slots: </span>
                  <strong className="text-[var(--fg)]">{backfilledSlotCount}</strong>
                </span>
              )}
              {checksExecuted && checksExecuted.length > 0 && (
                <span className="tabular-nums text-[var(--fg-muted)]">
                  Checks run: <strong className="text-[var(--fg)]">{checksExecuted.length}</strong>
                </span>
              )}
              {auditFindings.length > 0 && (
                <span className="tabular-nums text-[var(--fg-muted)]">
                  Findings: <strong className="text-[var(--fg)]">{auditFindings.length}</strong>
                </span>
              )}
            </div>

            {/* Per-check counts_by_check pills */}
            {countsByCheck && Object.keys(countsByCheck).length > 0 && (
              <div className="grid grid-cols-1 gap-x-4 gap-y-1 border-t border-[var(--border)] pt-1.5 sm:grid-cols-2">
                {Object.entries(countsByCheck).map(([checkName, rawCount]) => {
                  const count = typeof rawCount === "number" ? rawCount : 0;
                  return (
                    <div
                      key={checkName}
                      className="flex min-w-0 items-center justify-between gap-2"
                    >
                      <span
                        className="min-w-0 flex-1 truncate font-mono text-[10.5px] text-[var(--fg-muted)]"
                        title={checkName}
                      >
                        {checkName.replaceAll("_", " ")}
                      </span>
                      <span
                        className={`shrink-0 rounded px-1.5 py-px font-mono text-[10px] font-semibold tabular-nums ${
                          count === 0
                            ? "bg-[var(--surface-subtle)] text-[var(--accent-focus)]"
                            : "bg-[var(--accent-attention-soft)] text-[var(--accent-attention)]"
                        }`}
                      >
                        {count}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}

            {/* Collapsible findings details */}
            {auditFindings.length > 0 && (
              <details className="border-t border-[var(--border)] pt-1.5">
                <summary className="cursor-pointer select-none text-[11px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)]">
                  Inspect {auditFindings.length} audit finding{auditFindings.length === 1 ? "" : "s"}
                </summary>
                <ul className="mt-1.5 max-h-40 space-y-1 overflow-y-auto pr-1">
                  {auditFindings.slice(0, 12).map((finding, idx) => {
                    const sev = asStr(finding.severity) ?? "advisory";
                    const subj = asStr(finding.subject_id) ?? asStr(finding.node_id);
                    const msg =
                      asStr(finding.summary) ??
                      asStr(finding.check_kind) ??
                      "Audit finding";
                    return (
                      <li
                        key={idx}
                        className="flex items-start gap-1.5 rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-[10.5px]"
                      >
                        <span
                          className={`mt-px shrink-0 rounded px-1 py-px font-mono text-[9.5px] uppercase ${
                            sev === "blocking" || sev === "error"
                              ? "bg-[var(--error-soft)] text-[var(--error)]"
                              : "bg-[var(--accent-attention-soft)] text-[var(--accent-attention)]"
                          }`}
                        >
                          {sev}
                        </span>
                        <span className="min-w-0 flex-1 break-words text-[var(--fg-muted)]">
                          {subj && (
                            <span className="ipa-dsl mr-1 font-medium text-[var(--fg)]">
                              {subj}
                            </span>
                          )}
                          {msg}
                        </span>
                      </li>
                    );
                  })}
                </ul>
              </details>
            )}

            {/* Extra primitive scalar fields if no counts_by_check */}
            {!countsByCheck && extraScalarChecks.length > 0 && (
              <div className="grid grid-cols-1 gap-x-4 gap-y-1 border-t border-[var(--border)] pt-1.5 sm:grid-cols-2">
                {extraScalarChecks.slice(0, 8).map(([k, v]) => {
                  const isPass = v === true || v === "pass" || v === "ok";
                  const isFail = v === false || v === "fail";
                  return (
                    <div key={k} className="flex min-w-0 items-center justify-between gap-2">
                      <span className="min-w-0 flex-1 truncate font-mono text-[var(--fg-muted)]" title={k}>
                        {k}
                      </span>
                      <span
                        className={`shrink-0 font-mono font-medium ${
                          isPass
                            ? "text-[var(--accent-focus)]"
                            : isFail
                              ? "text-[var(--error)]"
                              : "text-[var(--fg)]"
                        }`}
                      >
                        {typeof v === "boolean" ? (v ? "PASS" : "FAIL") : String(v)}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {/* Declared ambiguities */}
        {declaredAmbiguities.length > 0 && (
          <div className="rounded border border-[var(--accent-attention)]/35 bg-[var(--accent-attention-soft)] p-2 text-[11.5px]">
            <div className="mb-1 flex items-center gap-1 font-medium text-[var(--accent-attention)]">
              <AlertTriangle className="h-3.5 w-3.5" />
              <span>Declared Ambiguities ({declaredAmbiguities.length})</span>
            </div>
            <ul className="list-disc space-y-0.5 pl-4 text-[var(--fg-muted)]">
              {declaredAmbiguities.map((amb, idx) => (
                <li key={idx}>{typeof amb === "string" ? amb : JSON.stringify(amb)}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Export actions */}
        {(onExportArtifact || onExportSvg) && (
          <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
            {onExportArtifact &&
              exportTargets.slice(0, 4).map((name) => (
                <button
                  key={name}
                  type="button"
                  onClick={() => onExportArtifact(name)}
                  className="inline-flex items-center gap-1 rounded border border-[var(--border-strong)] bg-[var(--bg)] px-2 py-1 text-[11px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
                >
                  <Download className="h-3 w-3 text-[var(--fg-muted)]" />
                  <span className="font-mono">{name}</span>
                </button>
              ))}
            {onExportSvg && (
              <button
                type="button"
                onClick={onExportSvg}
                className="inline-flex items-center gap-1 rounded border border-[var(--border-strong)] bg-[var(--bg)] px-2 py-1 text-[11px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
              >
                <ImageIcon className="h-3 w-3 text-[var(--fg-muted)]" />
                <span>Publication Light SVG</span>
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 5. Subprocess Crashed / Provider Error Card                                */
/* -------------------------------------------------------------------------- */

export interface RunErrorCardProps {
  status: string;
  lastError?: string | null;
  stderrTail?: string | null;
  exitCode?: number | null;
  modelId?: string | null;
  canResumeCheckpoint?: boolean;
  latestRev?: number | null;
  resumingCheckpoint?: boolean;
  resumeError?: string | null;
  onResumeFromCheckpoint?: () => void;
  onCloneAndFixConfig?: () => void;
}

export function RunErrorCard({
  status,
  lastError,
  stderrTail,
  exitCode,
  modelId,
  canResumeCheckpoint = false,
  latestRev = null,
  resumingCheckpoint = false,
  resumeError = null,
  onResumeFromCheckpoint,
  onCloneAndFixConfig,
}: RunErrorCardProps) {
  const isCrashed = status === "crashed";
  const headline = isCrashed ? "Subprocess Crashed" : "Provider / Run Error";
  const message =
    lastError?.trim() ||
    (isCrashed
      ? "The reconstruction subprocess exited unexpectedly before completing."
      : "An error occurred while running the model.");
  const showResumeButton = Boolean(
    isCrashed && canResumeCheckpoint && onResumeFromCheckpoint,
  );
  const resumeLabel =
    typeof latestRev === "number"
      ? `Resume from Checkpoint (rev ${latestRev})`
      : "Resume from Checkpoint";

  return (
    <div
      role="alert"
      data-lifecycle="run_error"
      className="my-2 space-y-2.5 rounded-lg border border-[var(--error)]/55 bg-[var(--error-soft)] p-3.5 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 font-semibold text-[var(--error)]">
          <AlertOctagon className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{headline}</span>
          {exitCode !== null && exitCode !== undefined && (
            <span className="rounded bg-[var(--surface)] px-1.5 py-0.5 font-mono text-[10.5px] tabular-nums text-[var(--error)]">
              exit {exitCode}
            </span>
          )}
        </div>

        {(showResumeButton || onCloneAndFixConfig) && (
          <div className="flex flex-wrap items-center gap-1.5">
            {showResumeButton && (
              <button
                type="button"
                disabled={resumingCheckpoint}
                onClick={onResumeFromCheckpoint}
                className="inline-flex items-center gap-1.5 rounded bg-[var(--accent-focus)] px-2.5 py-1 text-[11.5px] font-medium text-white shadow-xs transition-opacity hover:opacity-95 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {resumingCheckpoint ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    <span>Resuming…</span>
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{resumeLabel}</span>
                  </>
                )}
              </button>
            )}

            {onCloneAndFixConfig && (
              <button
                type="button"
                onClick={onCloneAndFixConfig}
                className="inline-flex items-center gap-1.5 rounded border border-[var(--error)]/50 bg-[var(--surface)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
              >
                <Wrench className="h-3.5 w-3.5 text-[var(--error)]" aria-hidden="true" />
                <span>Clone &amp; Fix Config</span>
              </button>
            )}
          </div>
        )}
      </div>

      {resumeError && (
        <div
          role="alert"
          data-testid="resume-checkpoint-error"
          className="rounded border border-[var(--error)]/50 bg-[var(--surface)] px-2.5 py-1.5 text-[11.5px] text-[var(--error)]"
        >
          {resumeError}
        </div>
      )}

      <p className="select-text break-words font-mono text-[12px] leading-relaxed text-[var(--fg)]">
        {message}
      </p>

      {modelId && (
        <div className="text-[11px] text-[var(--fg-muted)]">
          Model: <code className="ipa-dsl text-[var(--fg)]">{modelId}</code>
        </div>
      )}

      {stderrTail?.trim() && (
        <details className="rounded border border-[var(--error)]/30 bg-[var(--surface)]/80 px-2.5 py-1.5">
          <summary className="cursor-pointer select-none text-[11px] font-medium text-[var(--fg-muted)] hover:text-[var(--fg)]">
            Inspect subprocess stderr log
          </summary>
          <pre className="ipa-msa mt-2 max-h-56 overflow-auto whitespace-pre-wrap break-words rounded border border-[var(--border)] bg-[var(--bg)] p-2 text-[11px] text-[var(--fg-muted)]">
            {stderrTail.trim()}
          </pre>
        </details>
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 6. Run Stopped Notice Card (Resumable Checkpoint)                          */
/* -------------------------------------------------------------------------- */

export interface RunStoppedCardProps {
  latestRev?: number | null;
  modelId?: string | null;
  canResumeCheckpoint?: boolean;
  resumingCheckpoint?: boolean;
  resumeError?: string | null;
  onResumeFromCheckpoint?: () => void;
  onCloneAndFixConfig?: () => void;
}

export function RunStoppedCard({
  latestRev = null,
  modelId,
  canResumeCheckpoint = false,
  resumingCheckpoint = false,
  resumeError = null,
  onResumeFromCheckpoint,
  onCloneAndFixConfig,
}: RunStoppedCardProps) {
  const showResumeButton = Boolean(canResumeCheckpoint && onResumeFromCheckpoint);
  const resumeLabel =
    typeof latestRev === "number"
      ? `Resume from Checkpoint (rev ${latestRev})`
      : "Resume from Checkpoint";

  return (
    <div
      role="status"
      data-lifecycle="run_stopped"
      className="my-2 space-y-2.5 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] p-3.5 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 font-semibold text-[var(--fg)]">
          <Square className="h-3.5 w-3.5 shrink-0 text-[var(--fg-muted)]" aria-hidden="true" />
          <span>Run Stopped</span>
          {typeof latestRev === "number" && (
            <span className="rounded bg-[var(--surface-subtle)] px-1.5 py-0.5 font-mono text-[10.5px] tabular-nums text-[var(--fg-muted)]">
              rev {latestRev}
            </span>
          )}
        </div>

        {(showResumeButton || onCloneAndFixConfig) && (
          <div className="flex flex-wrap items-center gap-1.5">
            {showResumeButton && (
              <button
                type="button"
                disabled={resumingCheckpoint}
                onClick={onResumeFromCheckpoint}
                className="inline-flex items-center gap-1.5 rounded bg-[var(--accent-focus)] px-2.5 py-1 text-[11.5px] font-medium text-white shadow-xs transition-opacity hover:opacity-95 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {resumingCheckpoint ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    <span>Resuming…</span>
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{resumeLabel}</span>
                  </>
                )}
              </button>
            )}

            {onCloneAndFixConfig && (
              <button
                type="button"
                onClick={onCloneAndFixConfig}
                className="inline-flex items-center gap-1.5 rounded border border-[var(--border-strong)] bg-[var(--bg)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
              >
                <Wrench className="h-3.5 w-3.5 text-[var(--fg-muted)]" aria-hidden="true" />
                <span>Clone &amp; Fix Config</span>
              </button>
            )}
          </div>
        )}
      </div>

      {resumeError && (
        <div
          role="alert"
          data-testid="resume-checkpoint-error"
          className="rounded border border-[var(--error)]/45 bg-[var(--error-soft)] px-2.5 py-1.5 text-[11.5px] text-[var(--error)]"
        >
          {resumeError}
        </div>
      )}

      <p className="text-[12px] leading-relaxed text-[var(--fg-muted)]">
        This reconstruction run was stopped
        {typeof latestRev === "number" ? ` at rev ${latestRev}` : ""}. Resume from the saved
        checkpoint to continue in-place without losing progress.
      </p>

      {modelId && (
        <div className="text-[11px] text-[var(--fg-muted)]">
          Model: <code className="ipa-dsl text-[var(--fg)]">{modelId}</code>
        </div>
      )}
    </div>
  );
}
