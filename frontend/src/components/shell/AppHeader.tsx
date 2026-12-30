import React from "react";
import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import * as Popover from "@radix-ui/react-popover";
import {
  ExternalLink,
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
  onToggleSidebar: () => void;
  onOpenNewRun: () => void;
  onOpenCommandJump: () => void;
  onChangeTheme: (pref: ThemePreference) => void;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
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
  onToggleSidebar,
  onOpenNewRun,
  onOpenCommandJump,
  onChangeTheme,
  onPause,
  onResume,
  onStop,
  onPopout,
}: AppHeaderProps) {
  const run = runDetail?.run;
  const status = runDetail?.liveness.status ?? run?.status ?? "unknown";
  const pill = statusPillStyle(status);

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
              className="hidden items-center gap-1 rounded border border-[var(--border)] px-1.5 py-1 text-[11px] text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)] lg:inline-flex"
            >
              <Search className="h-3 w-3" />
              <kbd className="font-mono text-[10px]">⌘K</kbd>
            </button>

            {/* Pause / Resume & Stop (with confirmation popover §7.1) */}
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
                      className="z-50 w-64 rounded-md border border-[var(--border-strong)] bg-[var(--surface)] p-3 text-xs shadow-xl"
                    >
                      <p className="font-semibold text-[var(--fg)]">Stop reconstruction cleanly?</p>
                      <p className="mt-1 text-[11px] text-[var(--fg-muted)]">
                        Writes a clean checkpoint at the next turn boundary and exits the subprocess.
                      </p>
                      <div className="mt-2.5 flex justify-end gap-1.5">
                        <Popover.Close asChild>
                          <button
                            type="button"
                            className="rounded border border-[var(--border)] px-2 py-1 text-[11px] text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)]"
                          >
                            Cancel
                          </button>
                        </Popover.Close>
                        <Popover.Close asChild>
                          <button
                            type="button"
                            onClick={onStop}
                            className="rounded bg-[var(--error)] px-2.5 py-1 text-[11px] font-medium text-white"
                          >
                            Confirm Stop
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

        {/* Pop out ↗ */}
        {run && (
          <button
            type="button"
            onClick={onPopout}
            title={isPoppedOut ? "Focus popped-out tree window" : "Pop out tree workbench"}
            className={`inline-flex items-center gap-1 rounded border px-2 py-1 text-[11px] font-medium ${
              isPoppedOut
                ? "border-[var(--accent-focus)] bg-[var(--accent-focus-soft)] text-[var(--accent-focus)]"
                : "border-[var(--border)] bg-[var(--surface)] text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
            }`}
          >
            <span className="hidden sm:inline">{isPoppedOut ? "Focus Tree" : "Pop out"}</span>
            <ExternalLink className="h-3 w-3" />
          </button>
        )}
      </div>
    </header>
  );
}
