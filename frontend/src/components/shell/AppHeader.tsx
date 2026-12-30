import React from "react";
import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import * as Popover from "@radix-ui/react-popover";
import {
  CircleHelp,
  ExternalLink,
  Loader2,
  Menu,
  Monitor,
  Moon,
  Pause,
  Play,
  Plus,
  Search,
  Square,
  Sun,
} from "lucide-react";
import type { ThemePreference } from "@/lib/theme";
import type { RunDetailResponse, RunStatus, RunUsageSummary } from "@/types/api";
import { MetricPopover } from "./MetricPopover";

export interface AppHeaderProps {
  runDetail: RunDetailResponse | null;
  usage: RunUsageSummary | null;
  latestRev: number;
  theme: ThemePreference;
  isPoppedOut: boolean;
  canControlAgent: boolean;
  resumingCheckpoint?: boolean;
  onToggleSidebar: () => void;
  onOpenNewRun: () => void;
  onOpenCommandJump: () => void;
  onOpenMethodsGuide: () => void;
  onChangeTheme: (pref: ThemePreference) => void;
  onPause: () => void;
  onResume: () => void;
  onResumeFromCheckpoint?: () => void;
  onStop: (force?: boolean) => void;
  onPopout: () => void;
}

function statusPillStyle(status: RunStatus): { label: string; bg: string; fg: string; dot: string } {
  switch (status) {
    case "live":
      return {
        label: "LIVE",
        bg: "var(--accent-focus-soft)",
        fg: "var(--accent-focus)",
        dot: "var(--accent-focus)",
      };
    case "waiting":
      return {
        label: "Action Needed",
        bg: "var(--accent-human-soft)",
        fg: "var(--accent-human)",
        dot: "var(--accent-human)",
      };
    case "paused":
      return {
        label: "PAUSED",
        bg: "var(--accent-attention-soft)",
        fg: "var(--accent-attention)",
        dot: "var(--accent-attention)",
      };
    case "finalized":
      return {
        label: "FINALIZED",
        bg: "var(--surface-subtle)",
        fg: "var(--fg)",
        dot: "var(--accent-focus)",
      };
    case "crashed":
      return {
        label: "CRASHED",
        bg: "var(--error-soft)",
        fg: "var(--error)",
        dot: "var(--error)",
      };
    case "legacy":
      return {
        label: "LEGACY",
        bg: "var(--surface-subtle)",
        fg: "var(--fg-muted)",
        dot: "var(--fg-subtle)",
      };
    default:
      return {
        label: status.toUpperCase(),
        bg: "var(--surface-subtle)",
        fg: "var(--fg-muted)",
        dot: "var(--fg-subtle)",
      };
  }
}

/**
 * Clean 44px Header Bar (§2.4, §3.1):
 * Run sidebar toggle, run title + taxa/concept summary, status pill,
 * compact Metric Popover (`142k/400k · $0.48 ▾`), Pause/Resume, Stop (with confirm popover),
 * Theme switcher (Light / Dark / System), and Pop out ↗.
 */
export function AppHeader({
  runDetail,
  usage,
  latestRev,
  theme,
  isPoppedOut,
  canControlAgent,
  resumingCheckpoint = false,
  onToggleSidebar,
  onOpenNewRun,
  onOpenCommandJump,
  onOpenMethodsGuide,
  onChangeTheme,
  onPause,
  onResume,
  onResumeFromCheckpoint,
  onStop,
  onPopout,
}: AppHeaderProps) {
  const run = runDetail?.run;
  const status = runDetail?.liveness.status ?? run?.status ?? "unknown";
  const pill = statusPillStyle(status);
  const canForceStop = Boolean(run && !run.is_external);
  const canResumeCheckpoint = Boolean(
    runDetail?.liveness.can_resume_checkpoint ?? run?.can_resume_checkpoint,
  );
  const showCheckpointResume = Boolean(
    onResumeFromCheckpoint &&
      canResumeCheckpoint &&
      (status === "crashed" || status === "stopped"),
  );

  return (
    <header className="flex h-[44px] shrink-0 items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--surface)] px-2.5 text-xs">
      {/* Left: Sidebar Toggle, Title, New Run */}
      <div className="flex min-w-0 items-center gap-2">
        <button
          type="button"
          onClick={onToggleSidebar}
          title="Toggle run sidebar (Cmd/Ctrl+B)"
          aria-label="Toggle run sidebar"
          className="rounded p-1.5 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
        >
          <Menu className="h-4 w-4" />
        </button>

        {run ? (
          <div className="flex min-w-0 items-baseline gap-2">
            <h1 className="truncate text-[13px] font-semibold tracking-tight text-[var(--fg)]">
              {run.display_name || run.run_id}
            </h1>
            <span className="hidden shrink-0 text-[11px] tabular-nums text-[var(--fg-muted)] md:inline">
              {run.taxon_count} taxa · {run.concept_count} concepts
            </span>
          </div>
        ) : (
          <h1 className="truncate text-[13px] font-semibold tracking-tight text-[var(--fg)]">
            Cognate Reconstruction Workbench
          </h1>
        )}

        <button
          type="button"
          onClick={onOpenNewRun}
          className="ml-1 inline-flex shrink-0 items-center gap-1 rounded border border-[var(--border-strong)] bg-[var(--surface)] px-2 py-1 text-[11px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
        >
          <Plus className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">New Run</span>
        </button>
      </div>

      {/* Right: Status, Metric Popover, Controls, Theme, Pop-out */}
      <div className="flex shrink-0 items-center gap-1.5">
        {run && (
          <>
            {/* Status + Rev Pill */}
            <span
              role="status"
              aria-live="polite"
              className="inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[11px] font-semibold tabular-nums"
              style={{ background: pill.bg, color: pill.fg }}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${status === "live" ? "animate-pulse" : ""}`}
                style={{ background: pill.dot }}
              />
              <span>{pill.label}</span>
              <span className="opacity-75">rev {latestRev}</span>
            </span>

            {/* Metric Popover (`142k/400k · $0.48 ▾`) */}
            <MetricPopover
              usage={usage ?? run.usage}
              modelId={run.model_id}
              turnCount={run.turn_count}
              toolCallCount={run.tool_call_count}
            />

            {/* Quick Jump (Cmd/Ctrl+K) */}
            <button
              type="button"
              onClick={onOpenCommandJump}
              title="Jump to node, rule, concept, or borrowing (Cmd/Ctrl+K)"
              aria-label="Quick jump"
              className="hidden items-center gap-1 rounded px-1.5 py-1 text-[11px] text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)] lg:inline-flex"
            >
              <Search className="h-3 w-3" />
              <kbd className="font-mono text-[10px]">⌘K</kbd>
            </button>

            {/* Compact 1-click Resume button for resumable crashed/stopped runs */}
            {showCheckpointResume && (
              <div className="flex items-center gap-1 border-l border-[var(--border)] pl-1.5">
                <button
                  type="button"
                  disabled={resumingCheckpoint}
                  onClick={onResumeFromCheckpoint}
                  title={`Resume from Checkpoint (rev ${latestRev})`}
                  className="inline-flex items-center gap-1 rounded bg-[var(--accent-focus)] px-2.5 py-1 text-[11px] font-medium text-white shadow-xs transition-opacity hover:opacity-95 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {resumingCheckpoint ? (
                    <>
                      <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                      <span>Resuming…</span>
                    </>
                  ) : (
                    <>
                      <Play className="h-3 w-3" aria-hidden="true" />
                      <span>Resume</span>
                    </>
                  )}
                </button>
              </div>
            )}

            {/* Pause / Resume & Stop (Graceful + Force Stop for UI-launched runs) */}
            {canControlAgent && (status === "live" || status === "paused" || status === "waiting") && (
              <div className="flex items-center gap-1 border-l border-[var(--border)] pl-1.5">
                {status === "paused" ? (
                  <button
                    type="button"
                    onClick={onResume}
                    className="inline-flex items-center gap-1 rounded border border-[var(--accent-focus)]/50 bg-[var(--accent-focus-soft)] px-2 py-1 text-[11px] font-medium text-[var(--accent-focus)] hover:opacity-90"
                  >
                    <Play className="h-3 w-3" />
                    <span>Resume</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={onPause}
                    className="inline-flex items-center gap-1 rounded border border-[var(--border-strong)] bg-[var(--surface)] px-2 py-1 text-[11px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
                  >
                    <Pause className="h-3 w-3" />
                    <span>Pause</span>
                  </button>
                )}

                <Popover.Root>
                  <Popover.Trigger asChild>
                    <button
                      type="button"
                      className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-[11px] font-medium text-[var(--fg-muted)] hover:border-[var(--error)]/50 hover:bg-[var(--error-soft)] hover:text-[var(--error)]"
                    >
                      <Square className="h-3 w-3" />
                      <span>Stop</span>
                    </button>
                  </Popover.Trigger>
                  <Popover.Portal>
                    <Popover.Content
                      side="bottom"
                      align="end"
                      sideOffset={6}
                      className="z-50 w-72 rounded-md border border-[var(--border-strong)] bg-[var(--surface)] p-3 text-xs shadow-xl"
                    >
                      <p className="font-semibold text-[var(--fg)]">Stop reconstruction?</p>
                      <p className="mt-1 text-[11px] leading-relaxed text-[var(--fg-muted)]">
                        Graceful stop saves a clean checkpoint at the next turn boundary.
                        {canForceStop
                          ? " Use Force Stop Now if a local provider request is hung."
                          : ""}
                      </p>
                      <div className="mt-3 flex flex-col gap-1.5">
                        <Popover.Close asChild>
                          <button
                            type="button"
                            onClick={() => onStop(false)}
                            className="w-full rounded border border-[var(--border-strong)] bg-[var(--surface-subtle)] px-2.5 py-1.5 text-left text-[11.5px] font-medium text-[var(--fg)] hover:bg-[var(--border)]/50"
                          >
                            Stop after current turn
                          </button>
                        </Popover.Close>
                        {canForceStop && (
                          <Popover.Close asChild>
                            <button
                              type="button"
                              onClick={() => onStop(true)}
                              className="w-full rounded bg-[var(--error)] px-2.5 py-1.5 text-left text-[11.5px] font-medium text-white hover:opacity-90"
                            >
                              Force Stop Now
                            </button>
                          </Popover.Close>
                        )}
                        <Popover.Close asChild>
                          <button
                            type="button"
                            className="self-end rounded px-2 py-0.5 text-[11px] text-[var(--fg-muted)] hover:text-[var(--fg)]"
                          >
                            Cancel
                          </button>
                        </Popover.Close>
                      </div>
                    </Popover.Content>
                  </Popover.Portal>
                </Popover.Root>
              </div>
            )}
          </>
        )}

        {/* Quiet Methods & Tools Guide button (?) */}
        <button
          type="button"
          onClick={onOpenMethodsGuide}
          title="Methods & Tools Guide — plain-English glossary of all 40 linguistic methods"
          aria-label="Methods Guide"
          className="rounded border border-[var(--border)] p-1.5 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
        >
          <CircleHelp className="h-3.5 w-3.5" />
        </button>

        {/* Theme Switcher (Warm Archival Paper Light / Warm Carbon Dark / System) */}
        <DropdownMenu.Root>
          <DropdownMenu.Trigger asChild>
            <button
              type="button"
              title="Switch theme (Warm Archival Paper / Warm Carbon / System)"
              aria-label="Switch color theme"
              className="rounded border border-[var(--border)] p-1.5 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
            >
              {theme === "dark" ? (
                <Moon className="h-3.5 w-3.5" />
              ) : theme === "system" ? (
                <Monitor className="h-3.5 w-3.5" />
              ) : (
                <Sun className="h-3.5 w-3.5" />
              )}
            </button>
          </DropdownMenu.Trigger>
          <DropdownMenu.Portal>
            <DropdownMenu.Content
              sideOffset={4}
              align="end"
              className="z-50 min-w-[195px] rounded-md border border-[var(--border-strong)] bg-[var(--surface)] p-1 text-xs shadow-lg"
            >
              {(
                [
                  { id: "light", label: "Warm Archival Paper", icon: Sun },
                  { id: "dark", label: "Warm Carbon Dark", icon: Moon },
                  { id: "system", label: "Follow System", icon: Monitor },
                ] as const
              ).map(({ id, label, icon: Icon }) => (
                <DropdownMenu.Item
                  key={id}
                  onSelect={() => onChangeTheme(id)}
                  className="flex cursor-pointer items-center justify-between gap-2 rounded px-2 py-1.5 text-[var(--fg)] outline-none hover:bg-[var(--surface-subtle)]"
                >
                  <span className="inline-flex items-center gap-1.5">
                    <Icon className="h-3.5 w-3.5 text-[var(--fg-muted)]" />
                    <span>{label}</span>
                  </span>
                  {theme === id && <span className="text-[var(--accent-focus)]">✓</span>}
                </DropdownMenu.Item>
              ))}
            </DropdownMenu.Content>
          </DropdownMenu.Portal>
        </DropdownMenu.Root>

        {/* Focus Tree button ONLY when popped out (inline Pop out lives solely in the right pane toolbar!) */}
        {run && isPoppedOut && (
          <button
            type="button"
            onClick={onPopout}
            title="Focus popped-out tree window"
            className="inline-flex items-center gap-1 rounded border border-[var(--accent-focus)] bg-[var(--accent-focus-soft)] px-2 py-1 text-[11px] font-medium text-[var(--accent-focus)]"
          >
            <span className="hidden sm:inline">Focus Tree</span>
            <ExternalLink className="h-3 w-3" />
          </button>
        )}
      </div>
    </header>
  );
}
