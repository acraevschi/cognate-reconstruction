import React, { useEffect, useMemo, useRef } from "react";
import { AlertCircle, ArrowDown, Bell, RefreshCw, WifiOff } from "lucide-react";
import { useStickToBottom } from "use-stick-to-bottom";
import type { EntityLinkerContext, EntityLinkMatch } from "@/lib/entityLinks";
import type { SseConnectionState } from "@/lib/sseClient";
import { buildStreamTimeline } from "@/lib/streamTimeline";
import type { StreamFilterMode } from "@/store/workbenchStore";
import type {
  HierarchicalSummaryDTO,
  PendingAskLinguistDTO,
  QueuedInterventionDTO,
  RunDetailResponse,
  UIStreamItem,
} from "@/types/api";
import type { TreeFocusTarget, WorkbenchTab } from "@/types/workbench";
import {
  AskLinguistCard,
  CompactionDividerCard,
  ExplorationEpisodeCard,
  FinalizeAuditCard,
  HumanSteeringBubble,
  RevertWorkspaceCard,
  ThinkingAccordion,
  ToolCallCard,
} from "./cards";
import { ElapsedTimerRow } from "./ElapsedTimerRow";
import { ExternalRunBanner } from "./ExternalRunBanner";
import { ProseBlock } from "./ProseBlock";
import { QueuedSteeringBar } from "./QueuedSteeringBar";
import { StreamComposer } from "./StreamComposer";

export interface AgentStreamPaneProps {
  runDetail: RunDetailResponse | null;
  items: UIStreamItem[];
  filter: StreamFilterMode;
  subsessionFilter: string | null;
  hierarchical: HierarchicalSummaryDTO | null;
  pendingAskLinguist: PendingAskLinguistDTO | null;
  queuedInterventions: QueuedInterventionDTO[];
  availableArtifacts: string[];
  substanceAudit: Record<string, unknown> | null;
  activeTurnStartedUtc: string | null;
  activeModelId: string | null;
  providerRetryBanner: string | null;
  connectionState: SseConnectionState;
  composerDraft: string;
  canControlAgent: boolean;
  highlightedEventId: number | null;
  entityContext?: EntityLinkerContext;
  expandedWidth?: boolean;
  onFilterChange: (filter: StreamFilterMode) => void;
  onSubsessionFilterChange: (sub: string | null) => void;
  onComposerDraftChange: (val: string) => void;
  onSubmitSteering: (opts: {
    text: string;
    pauseAfterDelivery: boolean;
    resumeIfPaused: boolean;
  }) => Promise<void>;
  onEditQueued: (id: string, text: string, pauseAfter: boolean) => Promise<void>;
  onCancelQueued: (id: string) => Promise<void>;
  onSubmitAskLinguist: (text: string, optionIndex: number | null) => Promise<void>;
  onResume: () => Promise<void>;
  onRequestUnlockExternal: () => void;
  onViewOnTree: (target: TreeFocusTarget | { tab: WorkbenchTab; rev?: number }) => void;
  onClickProseEntity: (entity: EntityLinkMatch) => void;
  onOpenDiff: (fromRev: number, toRev: number) => void;
  onExportArtifact?: (name: string) => void;
}

/**
 * Left Pane — Coding-Agent Control Stream (§4).
 *
 * Features:
 * - [All | Milestones & Prose | HITL] + sub-session scope dropdown in Hierarchical mode
 * - Sticky "Action Needed" jump banner when ask_linguist is waiting and user scrolled up
 * - `use-stick-to-bottom` calm auto-scroll with manual jump-to-bottom pill
 * - Cross-turn Exploration Episode folding + left-margin rev N Milestone Spine
 * - 3-state ThinkingAccordion, Guarded ProseBlock, all 40 tool templates, lifecycle cards
 * - Live 200ms elapsed turn timer, QueuedSteeringBar, IME-safe StreamComposer
 */
export function AgentStreamPane({
  runDetail,
  items,
  filter,
  subsessionFilter,
  hierarchical,
  pendingAskLinguist,
  queuedInterventions,
  availableArtifacts,
  substanceAudit,
  activeTurnStartedUtc,
  activeModelId,
  providerRetryBanner,
  connectionState,
  composerDraft,
  canControlAgent,
  highlightedEventId,
  entityContext,
  expandedWidth = false,
  onFilterChange,
  onSubsessionFilterChange,
  onComposerDraftChange,
  onSubmitSteering,
  onEditQueued,
  onCancelQueued,
  onSubmitAskLinguist,
  onResume,
  onRequestUnlockExternal,
  onViewOnTree,
  onClickProseEntity,
  onOpenDiff,
  onExportArtifact,
}: AgentStreamPaneProps) {
  const { scrollRef, contentRef, isAtBottom, scrollToBottom } = useStickToBottom();
  const askAnchorRef = useRef<HTMLDivElement | null>(null);

  const timeline = useMemo(
    () =>
      buildStreamTimeline(items, {
        filter,
        subsessionId: subsessionFilter,
      }),
    [items, filter, subsessionFilter],
  );

  // Scroll highlighted stream event into view when jumping from tree/inspector
  useEffect(() => {
    if (!highlightedEventId) return;
    const container = scrollRef.current;
    if (!container) return;
    const el = container.querySelector<HTMLElement>(
      `[data-event-id="${highlightedEventId}"]`,
    );
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [highlightedEventId, scrollRef]);

  const run = runDetail?.run;
  const liveness = runDetail?.liveness;
  const status = liveness?.status ?? run?.status ?? "unknown";
  const isPaused = status === "paused";
  const isHistorical =
    run?.kind === "historical" || status === "finalized" || status === "stopped";
  const isExternal = Boolean(run?.is_external);
  const steeringUnlocked = Boolean(run?.steering_unlocked);

  const subsessions = hierarchical?.subsessions ?? [];

  return (
    <div className="flex h-full min-h-0 flex-col bg-[var(--bg)] text-[var(--fg)]">
      {/* Top Stream Filter Bar (§4.1) */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-xs">
        <div className="flex items-center gap-1" role="tablist" aria-label="Stream filter">
          {(
            [
              { id: "all", label: "All" },
              { id: "milestones", label: "Milestones & Prose" },
              { id: "hitl", label: "HITL" },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={filter === tab.id}
              onClick={() => onFilterChange(tab.id)}
              className={`rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
                filter === tab.id
                  ? "bg-[var(--surface-subtle)] text-[var(--fg)] border border-[var(--border-strong)]"
                  : "text-[var(--fg-muted)] hover:text-[var(--fg)] border border-transparent"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* Sub-session filter dropdown in Hierarchical mode */}
        {hierarchical?.is_hierarchical && subsessions.length > 0 && (
          <select
            aria-label="Filter stream by subsession"
            value={subsessionFilter ?? ""}
            onChange={(e) => onSubsessionFilterChange(e.target.value || null)}
            className="rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-0.5 text-[11px] text-[var(--fg)]"
          >
            <option value="">All sessions</option>
            <option value="stage1">Stage 1 · Macro-Triage</option>
            {subsessions.map((s) => (
              <option key={s.subsession_id ?? s.label} value={s.subsession_id ?? ""}>
                Stage 2 · {s.clade_id ?? s.label}
              </option>
            ))}
            <option value="stage3">Stage 3 · Root Session</option>
          </select>
        )}
      </div>

      {/* External Run Read-Only Banner & Inbox Ack Warning (§7.1, §7.4) */}
      <ExternalRunBanner
        isExternal={isExternal}
        steeringUnlocked={steeringUnlocked}
        isHistorical={isHistorical}
        inboxPath={liveness?.inbox_path}
        inboxUnacknowledged={liveness?.inbox_unacknowledged}
        onRequestUnlock={onRequestUnlockExternal}
      />

      {/* Non-blocking Connection / Provider Retry Banner (§2.5) */}
      {connectionState === "reconnecting" && (
        <div
          role="status"
          aria-live="polite"
          className="flex items-center gap-2 border-b border-[var(--accent-attention)]/30 bg-[var(--accent-attention-soft)] px-3 py-1 text-[11px] text-[var(--accent-attention)]"
        >
          <WifiOff className="h-3.5 w-3.5 shrink-0" />
          <span>Reconnecting stream via Last-Event-ID…</span>
        </div>
      )}

      {providerRetryBanner && (
        <div
          role="status"
          aria-live="polite"
          className="flex items-center gap-2 border-b border-[var(--accent-attention)]/30 bg-[var(--accent-attention-soft)] px-3 py-1 text-[11px] text-[var(--accent-attention)]"
        >
          <RefreshCw className="h-3.5 w-3.5 shrink-0 animate-spin" />
          <span>{providerRetryBanner}</span>
        </div>
      )}

      {/* Sticky jump banner if ask_linguist is waiting and user scrolled up (§2.5) */}
      {pendingAskLinguist && !isAtBottom && (
        <button
          type="button"
          onClick={() => askAnchorRef.current?.scrollIntoView({ behavior: "smooth" })}
          className="flex items-center justify-between gap-2 border-b border-[var(--accent-human)]/40 bg-[var(--accent-human-soft)] px-3 py-1.5 text-left text-xs font-medium text-[var(--accent-human)] hover:opacity-95"
        >
          <span className="inline-flex items-center gap-1.5">
            <Bell className="h-3.5 w-3.5" />
            <span>Action Needed — Agent question waiting for your reply</span>
          </span>
          <span className="text-[11px] underline">Jump ↓</span>
        </button>
      )}

      {/* Scrollable Execution Feed */}
      <div className="relative min-h-0 flex-1 overflow-hidden">
        <div
          ref={scrollRef}
          className="h-full overflow-y-auto px-3 py-3"
        >
          <div
            ref={contentRef}
            className={`space-y-2.5 ${expandedWidth ? "mx-auto max-w-[820px]" : ""}`}
          >
            {timeline.length === 0 && !pendingAskLinguist && !activeTurnStartedUtc ? (
              <div className="py-10 text-center text-xs text-[var(--fg-muted)]">
                {items.length === 0
                  ? "No stream events yet for this run."
                  : "No items match the current stream filter."}
              </div>
            ) : (
              timeline.map((entry) => {
                if (entry.kind === "episode") {
                  return (
                    <ExplorationEpisodeCard
                      key={entry.id}
                      items={entry.items}
                      onViewOnTree={onViewOnTree}
                      onOpenDiff={onOpenDiff}
                    />
                  );
                }

                if (entry.kind === "model_turn") {
                  const item = entry.item;
                  const isHighlighted =
                    highlightedEventId !== null && item.event_id === highlightedEventId;
                  return (
                    <div
                      key={entry.id}
                      data-event-id={item.event_id ?? undefined}
                      className={`deferred-stream-item flex items-stretch gap-2 rounded-md transition-colors ${
                        isHighlighted ? "ring-1 ring-[var(--accent-focus)] bg-[var(--accent-focus-soft)]/30" : ""
                      }`}
                    >
                      <div className="w-[54px] shrink-0 pt-1 text-right font-mono text-[10px] tabular-nums text-[var(--fg-subtle)]">
                        {item.turn !== null ? `T${item.turn}` : ""}
                      </div>
                      <div className="min-w-0 flex-1 space-y-1.5">
                        <ThinkingAccordion
                          thinkingState={item.thinking_state}
                          thinkingText={item.thinking_text}
                          thinkingPreview={item.thinking_preview}
                          thinkingTokens={item.thinking_tokens}
                          durationSeconds={item.duration_seconds}
                        />
                        {item.assistant_text && (
                          <ProseBlock
                            text={item.assistant_text}
                            entityContext={entityContext}
                            onClickEntity={onClickProseEntity}
                          />
                        )}
                      </div>
                    </div>
                  );
                }

                if (entry.kind === "compaction") {
                  return (
                    <CompactionDividerCard
                      key={entry.id}
                      item={entry.item}
                      onResume={canControlAgent ? () => void onResume() : undefined}
                    />
                  );
                }

                if (entry.kind === "revert") {
                  return (
                    <div
                      key={entry.id}
                      data-event-id={entry.item.event_id ?? undefined}
                    >
                      <RevertWorkspaceCard
                        item={entry.item}
                        onOpenDiff={onOpenDiff}
                      />
                    </div>
                  );
                }

                if (entry.kind === "human_steering") {
                  return (
                    <div
                      key={entry.id}
                      data-event-id={entry.item.event_id ?? undefined}
                    >
                      <HumanSteeringBubble item={entry.item} />
                    </div>
                  );
                }

                if (entry.kind === "finalize") {
                  return (
                    <div
                      key={entry.id}
                      data-event-id={entry.item.event_id ?? undefined}
                    >
                      <FinalizeAuditCard
                        item={entry.item}
                        substanceAudit={substanceAudit}
                        availableArtifacts={availableArtifacts}
                        onExportArtifact={onExportArtifact}
                      />
                    </div>
                  );
                }

                if (entry.kind === "ask_linguist") {
                  const it = entry.item;
                  const resObj =
                    it.result && typeof it.result === "object"
                      ? (it.result as Record<string, unknown>)
                      : null;
                  const argsObj = it.arguments ?? it.payload_excerpt ?? {};
                  // If resolved tool_detail exists, render collapsed resolved AskLinguistCard;
                  // live waiting prompt is rendered explicitly at tail via pendingAskLinguist.
                  if (it.kind === "ask_linguist_waiting" && pendingAskLinguist) {
                    return null;
                  }
                  const promptDTO: PendingAskLinguistDTO = {
                    event_id: it.event_id,
                    timestamp_utc: it.timestamp_utc,
                    stage: it.stage,
                    subsession_id: it.subsession_id,
                    question_category:
                      (argsObj.question_category as PendingAskLinguistDTO["question_category"]) ??
                      "root_polarization_tie",
                    rationale: String(argsObj.rationale ?? ""),
                    what_was_checked_already: String(argsObj.what_was_checked_already ?? ""),
                    candidate_options: Array.isArray(argsObj.candidate_options)
                      ? argsObj.candidate_options.map(String)
                      : [],
                    question: String(argsObj.question ?? it.summary ?? ""),
                    calls_used: Number(resObj?.ask_calls_used ?? 1) - 1,
                    max_calls: 3,
                  };
                  const resolvedReply = resObj?.human_reply
                    ? {
                        human_reply: String(resObj.human_reply),
                        selected_option_index:
                          typeof resObj.selected_option_index === "number"
                            ? resObj.selected_option_index
                            : null,
                        rev: it.rev,
                      }
                    : null;

                  return (
                    <div key={entry.id} data-event-id={it.event_id ?? undefined}>
                      <AskLinguistCard
                        prompt={promptDTO}
                        resolvedReply={resolvedReply}
                        canAnswer={false}
                      />
                    </div>
                  );
                }

                if (entry.kind === "system_notice") {
                  const it = entry.item;
                  return (
                    <div
                      key={entry.id}
                      data-event-id={it.event_id ?? undefined}
                      className="flex items-center gap-2 py-0.5 text-[11px] text-[var(--fg-subtle)]"
                    >
                      <div className="w-[54px] shrink-0 text-right font-mono tabular-nums">
                        rev {it.rev}
                      </div>
                      <AlertCircle className="h-3 w-3 shrink-0" />
                      <span className="truncate">{it.summary || it.kind}</span>
                    </div>
                  );
                }

                // Default: single ToolCallCard
                return (
                  <div
                    key={entry.id}
                    data-event-id={entry.item.event_id ?? undefined}
                  >
                    <ToolCallCard
                      item={entry.item}
                      onViewOnTree={onViewOnTree}
                      onOpenDiff={onOpenDiff}
                    />
                  </div>
                );
              })
            )}

            {/* Interactive Pending ask_linguist Card (§4.4) */}
            {pendingAskLinguist && (
              <div ref={askAnchorRef}>
                <AskLinguistCard
                  prompt={pendingAskLinguist}
                  canAnswer={canControlAgent}
                  onSubmitAnswer={onSubmitAskLinguist}
                />
              </div>
            )}

            {/* Live Elapsed Turn Timer (§4.1) */}
            <ElapsedTimerRow
              startedAtUtc={activeTurnStartedUtc}
              modelId={activeModelId ?? run?.model_id}
            />
          </div>
        </div>

        {/* Floating scroll-to-bottom button when scrolled up */}
        {!isAtBottom && (
          <button
            type="button"
            onClick={() => void scrollToBottom()}
            aria-label="Scroll to latest stream output"
            className="absolute right-4 bottom-3 inline-flex items-center gap-1 rounded-full border border-[var(--border-strong)] bg-[var(--surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--fg)] shadow-md hover:bg-[var(--surface-subtle)]"
          >
            <ArrowDown className="h-3 w-3" />
            <span>Latest</span>
          </button>
        )}
      </div>

      {/* Queued Steering Pill Bar (§7.1) */}
      <QueuedSteeringBar
        items={queuedInterventions}
        onEdit={onEditQueued}
        onCancel={onCancelQueued}
      />

      {/* IME-Safe Auto-Growing Steering Composer (§2.4, §7.1) */}
      <StreamComposer
        value={composerDraft}
        disabled={!canControlAgent || isHistorical}
        disabledReason={
          isHistorical
            ? "Run finished — clone config or start a new run to continue"
            : isExternal && !steeringUnlocked
              ? "External CLI run is Read-Only — click 'Unlock steering' above to steer"
              : "Steering unavailable"
        }
        isPaused={isPaused}
        pausedRev={run?.latest_rev}
        onChange={onComposerDraftChange}
        onSubmit={onSubmitSteering}
        onResume={canControlAgent ? onResume : undefined}
      />
    </div>
  );
}
