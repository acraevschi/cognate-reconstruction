import React, { useEffect, useMemo, useRef } from "react";
import { AlertCircle, ArrowDown, Bell, Lock, RefreshCw, WifiOff } from "lucide-react";
import { useStickToBottom } from "use-stick-to-bottom";
import type { EntityLinkerContext, EntityLinkMatch } from "@/lib/entityLinks";
import type { SseConnectionState } from "@/lib/sseClient";
import { buildStreamTimeline, hasHitlTimelineItems } from "@/lib/streamTimeline";
import type { StreamFilterMode } from "@/store/workbenchStore";
import type {
  HierarchicalSummaryDTO,
  PendingAskLinguistDTO,
  QueuedInterventionDTO,
  RunDetailResponse,
  UIStreamItem,
} from "@/types/api";
import type { TreeFocusTarget, WorkbenchTab } from "@/types/workbench";
import type { WorkingBoard } from "@/types/workspace";
import { WorkingBoardBar } from "@/components/workbench/WorkingBoardBar";
import {
  AskLinguistCard,
  CompactionDividerCard,
  ExplorationEpisodeCard,
  FinalizeAuditCard,
  HumanSteeringBubble,
  RevertWorkspaceCard,
  RunErrorCard,
  RunStoppedCard,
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
  workingBoard?: WorkingBoard | null;
  workingBoardOpen?: boolean;
  workingBoardLoading?: boolean;
  latestRev?: number;
  resumingCheckpoint?: boolean;
  resumeCheckpointError?: string | null;
  onToggleWorkingBoard?: () => void;
  onRefreshWorkingBoard?: () => void;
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
  onResumeFromCheckpoint?: () => void;
  onCloneAndFixConfig?: () => void;
}

/**
 * Left Pane — Antigravity-Clean Coding-Agent Control Stream (§4).
 *
 * - Default mode = `Clean`: borderless collapsible thought + exploration summaries,
 *   clean prose with generous breathing room, calm borderless milestone rows with hover ↗,
 *   and zero turn-by-turn opaque reasoning boxes.
 * - `Detailed` mode: full `T1`/`T2` markers, `ThinkingAccordion`s, boxed `rev N` Milestone Spine.
 * - Conditional `HITL` filter pill shown only when HITL items exist.
 * - Prominent `RunErrorCard` on crashed runs / provider errors + live 1000ms zero-idle-CPU timer.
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
  workingBoard = null,
  workingBoardOpen = false,
  workingBoardLoading = false,
  latestRev,
  resumingCheckpoint = false,
  resumeCheckpointError = null,
  onToggleWorkingBoard,
  onRefreshWorkingBoard,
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
  onResumeFromCheckpoint,
  onCloneAndFixConfig,
}: AgentStreamPaneProps) {
  const { scrollRef, contentRef, isAtBottom, scrollToBottom } = useStickToBottom();
  const askAnchorRef = useRef<HTMLDivElement | null>(null);

  const hasHitlItems = useMemo(
    () =>
      Boolean(pendingAskLinguist) ||
      queuedInterventions.length > 0 ||
      hasHitlTimelineItems(items),
    [pendingAskLinguist, queuedInterventions.length, items],
  );

  // Fall back gracefully if HITL filter was active when switching to a run without HITL items
  const effectiveFilter: StreamFilterMode =
    filter === "hitl" && !hasHitlItems ? "clean" : filter;

  const isCleanMode = effectiveFilter === "clean";

  const timeline = useMemo(
    () =>
      buildStreamTimeline(items, {
        filter: effectiveFilter,
        subsessionId: subsessionFilter,
      }),
    [items, effectiveFilter, subsessionFilter],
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
  const isLive = status === "live";
  const isPaused = status === "paused";
  const canResumeCheckpoint = Boolean(
    liveness?.can_resume_checkpoint ?? run?.can_resume_checkpoint,
  );
  const effectiveLatestRev = latestRev ?? run?.latest_rev ?? null;
  const isCrashedOrErrored = status === "crashed" || Boolean(liveness?.last_error);
  const isStoppedResumable =
    status === "stopped" && canResumeCheckpoint && !isCrashedOrErrored;
  const isHistorical =
    run?.kind === "historical" ||
    status === "finalized" ||
    status === "stopped" ||
    status === "crashed";
  const isExternal = Boolean(run?.is_external);
  const steeringUnlocked = Boolean(run?.steering_unlocked);

  const subsessions = hierarchical?.subsessions ?? [];

  return (
    <div className="flex h-full min-h-0 flex-col bg-[var(--bg)] text-[var(--fg)]">
      {/* Slim 40px Stream Header: quiet [Clean | Detailed] toggle + conditional HITL + quiet Read-only pill */}
      <div className="flex h-[40px] shrink-0 items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--surface)] px-3 text-xs">
        <div className="flex items-center gap-1.5">
          <div
            className="inline-flex items-center rounded-md bg-[var(--surface-subtle)] p-0.5"
            role="tablist"
            aria-label="Stream display mode"
          >
            {(
              [
                { id: "clean", label: "Clean" },
                { id: "detailed", label: "Detailed" },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={effectiveFilter === tab.id}
                onClick={() => onFilterChange(tab.id)}
                className={`rounded px-2 py-0.5 text-[11px] font-medium transition-colors ${
                  effectiveFilter === tab.id
                    ? "bg-[var(--surface)] text-[var(--fg)] shadow-xs"
                    : "text-[var(--fg-muted)] hover:text-[var(--fg)]"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {hasHitlItems && (
            <button
              type="button"
              role="tab"
              aria-selected={effectiveFilter === "hitl"}
              onClick={() =>
                onFilterChange(effectiveFilter === "hitl" ? "clean" : "hitl")
              }
              className={`rounded-full px-2 py-0.5 text-[11px] font-medium transition-colors ${
                effectiveFilter === "hitl"
                  ? "bg-[var(--accent-human-soft)] text-[var(--accent-human)]"
                  : "text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
              }`}
            >
              HITL
            </button>
          )}
        </div>

        <div className="flex items-center gap-2">
          {isHistorical && (
            <span
              className="inline-flex items-center gap-1 rounded-full bg-[var(--surface-subtle)] px-2 py-0.5 text-[10.5px] text-[var(--fg-subtle)]"
              title="Historical completed run · Read-only replay & artifact inspection"
            >
              <Lock className="h-2.5 w-2.5" aria-hidden="true" />
              <span>Read-only</span>
            </span>
          )}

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
      </div>

      {/* Digestible Foldable Sticky Working Board pinned at top of left chat pane (Shortcut: B) */}
      {onToggleWorkingBoard && (
        <WorkingBoardBar
          board={workingBoard}
          open={workingBoardOpen}
          loading={workingBoardLoading}
          onToggleOpen={onToggleWorkingBoard}
          onRefresh={onRefreshWorkingBoard}
          onSelectEntity={(ent) => onViewOnTree({ entity: ent, tab: "tree" })}
        />
      )}

      {/* External CLI Run Read-Only Banner & Inbox Ack Warning (only for live external CLI runs) */}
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
      <div className="relative min-h-0 min-w-0 flex-1 overflow-hidden">
        <div
          ref={scrollRef}
          className={`h-full min-w-0 overflow-x-hidden overflow-y-auto ${isCleanMode ? "px-4 py-4 sm:px-5" : "px-3 py-3"}`}
        >
          <div
            ref={contentRef}
            className={`min-w-0 max-w-full ${isCleanMode ? "space-y-3" : "space-y-2.5"} ${
              expandedWidth ? "mx-auto max-w-[820px]" : ""
            }`}
          >
            {timeline.length === 0 &&
            !pendingAskLinguist &&
            !(isLive && activeTurnStartedUtc) &&
            !isCrashedOrErrored &&
            !isStoppedResumable ? (
              <div className="py-10 text-center text-xs text-[var(--fg-muted)]">
                {items.length === 0
                  ? isLive
                    ? "Starting reconstruction session…"
                    : "No stream events yet for this run."
                  : "No items match the current stream filter."}
              </div>
            ) : (
              timeline.map((entry) => {
                if (entry.kind === "activity_group") {
                  return (
                    <ExplorationEpisodeCard
                      key={entry.id}
                      items={entry.steps
                        .filter((s) => s.kind === "tool")
                        .map((s) => s.item)}
                      steps={entry.steps}
                      variant="clean"
                      onViewOnTree={onViewOnTree}
                      onOpenDiff={onOpenDiff}
                    />
                  );
                }

                if (entry.kind === "episode") {
                  return (
                    <ExplorationEpisodeCard
                      key={entry.id}
                      items={entry.items}
                      variant="detailed"
                      onViewOnTree={onViewOnTree}
                      onOpenDiff={onOpenDiff}
                    />
                  );
                }

                if (entry.kind === "model_turn") {
                  const item = entry.item;
                  const isHighlighted =
                    highlightedEventId !== null && item.event_id === highlightedEventId;

                  if (isCleanMode) {
                    return (
                      <div
                        key={entry.id}
                        data-event-id={item.event_id ?? undefined}
                        className={`deferred-stream-item rounded-md transition-colors ${
                          isHighlighted
                            ? "ring-1 ring-[var(--accent-focus)] bg-[var(--accent-focus-soft)]/30 px-2"
                            : ""
                        }`}
                      >
                        {item.assistant_text && (
                          <ProseBlock
                            text={item.assistant_text}
                            entityContext={entityContext}
                            onClickEntity={onClickProseEntity}
                          />
                        )}
                      </div>
                    );
                  }

                  return (
                    <div
                      key={entry.id}
                      data-event-id={item.event_id ?? undefined}
                      className={`deferred-stream-item flex items-stretch gap-2 rounded-md transition-colors ${
                        isHighlighted
                          ? "ring-1 ring-[var(--accent-focus)] bg-[var(--accent-focus-soft)]/30"
                          : ""
                      }`}
                    >
                      <div className="w-[54px] shrink-0 pt-1 text-right font-mono text-[10px] tabular-nums text-[var(--fg-subtle)]">
                        {item.turn !== null ? `T${item.turn}` : ""}
                      </div>
                      <div className="min-w-0 flex-1 space-y-1.5">
                        {!entry.suppressThinking && (
                          <ThinkingAccordion
                            thinkingState={item.thinking_state}
                            thinkingText={item.thinking_text}
                            thinkingPreview={item.thinking_preview}
                            thinkingTokens={item.thinking_tokens}
                            durationSeconds={item.duration_seconds}
                          />
                        )}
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
                      notebook={entry.notebook}
                      mergedItems={entry.mergedItems}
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
                        cleanMode={isCleanMode}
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
                      <HumanSteeringBubble
                        item={entry.item}
                        cleanMode={isCleanMode}
                      />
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
                        cleanMode={isCleanMode}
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
                  if (isCleanMode) {
                    return (
                      <div
                        key={entry.id}
                        data-event-id={it.event_id ?? undefined}
                        className="flex items-center gap-1.5 py-0.5 text-[11.5px] text-[var(--fg-subtle)]"
                      >
                        <AlertCircle className="h-3 w-3 shrink-0" />
                        <span className="truncate">{it.summary || it.kind}</span>
                      </div>
                    );
                  }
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

                // Default: single ToolCallCard (borderless in Clean mode, bordered Milestone Spine in Detailed)
                return (
                  <div
                    key={entry.id}
                    data-event-id={entry.item.event_id ?? undefined}
                  >
                    <ToolCallCard
                      item={entry.item}
                      variant={isCleanMode ? "clean" : "detailed"}
                      onViewOnTree={onViewOnTree}
                      onOpenDiff={onOpenDiff}
                    />
                  </div>
                );
              })
            )}

            {/* Prominent Subprocess Crashed / Provider Error Card */}
            {isCrashedOrErrored && (
              <RunErrorCard
                status={status}
                lastError={liveness?.last_error}
                stderrTail={liveness?.stderr_tail}
                exitCode={liveness?.exit_code}
                modelId={activeModelId ?? run?.model_id}
                canResumeCheckpoint={canResumeCheckpoint}
                latestRev={effectiveLatestRev}
                resumingCheckpoint={resumingCheckpoint}
                resumeError={resumeCheckpointError}
                onResumeFromCheckpoint={onResumeFromCheckpoint}
                onCloneAndFixConfig={onCloneAndFixConfig}
              />
            )}

            {/* Calm Run Stopped Notice Card (when resumable from checkpoint) */}
            {isStoppedResumable && (
              <RunStoppedCard
                latestRev={effectiveLatestRev}
                modelId={activeModelId ?? run?.model_id}
                canResumeCheckpoint={canResumeCheckpoint}
                resumingCheckpoint={resumingCheckpoint}
                resumeError={resumeCheckpointError}
                onResumeFromCheckpoint={onResumeFromCheckpoint}
                onCloneAndFixConfig={onCloneAndFixConfig}
              />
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

            {/* Zero-Idle-CPU 1000ms Elapsed Turn Timer (immediately active on turn_started at rev 0) */}
            <ElapsedTimerRow
              startedAtUtc={activeTurnStartedUtc}
              modelId={activeModelId ?? run?.model_id}
              isLive={isLive}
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
          status === "crashed"
            ? canResumeCheckpoint
              ? "Run crashed — click 'Resume from Checkpoint' above to continue or 'Clone & Fix Config' to adjust settings"
              : "Run crashed — click 'Clone & Fix Config' above to adjust settings and relaunch"
            : status === "stopped"
              ? canResumeCheckpoint
                ? "Run stopped — click 'Resume from Checkpoint' above to continue in-place"
                : "Run stopped — clone config or start a new run to continue"
              : isHistorical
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
