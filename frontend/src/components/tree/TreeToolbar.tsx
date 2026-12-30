import React from "react";
import * as Popover from "@radix-ui/react-popover";
import {
  Check,
  ChevronDown,
  Download,
  ExternalLink,
  Maximize2,
  RotateCcw,
  SlidersHorizontal,
} from "lucide-react";
import type {
  ContactDisplayMode,
  RuleDisplayMode,
  TreeWorkbenchPreferences,
} from "@/types/workbench";

export interface TreeToolbarProps {
  preferences: TreeWorkbenchPreferences;
  layoutMode: "inline" | "popout" | "embedded";
  hasCollapsedClades: boolean;
  onFit: () => void;
  onResetZoom: () => void;
  onExpandAllClades: () => void;
  onPreferencesChange: (patch: Partial<TreeWorkbenchPreferences>) => void;
  onExportSvg: (publicationLight: boolean) => void;
  onExportPng: (publicationLight: boolean) => void;
  onPopout?: () => void;
}

const RULE_MODE_OPTIONS: { id: RuleDisplayMode; label: string }[] = [
  { id: "ticks", label: "Ticks + Summary" },
  { id: "focus", label: "Focus Lens" },
  { id: "chips", label: "Compact Chips" },
];

const CONTACT_MODE_OPTIONS: { id: ContactDisplayMode; label: string }[] = [
  { id: "markers", label: "Borrowing pills (arrows on hover)" },
  { id: "arcs", label: "Show all borrowing arrows" },
];

/**
 * Compact single-bar right-pane controls cluster:
 * `Fit`, `View ▾` Radix Popover (Zoom 100%, Rules mode, Contacts mode, Export SVG/PNG),
 * and a single `Pop out ↗` button (no duplicate header button, no second stacked bar!).
 */
export function TreeToolbar({
  preferences,
  layoutMode,
  hasCollapsedClades,
  onFit,
  onResetZoom,
  onExpandAllClades,
  onPreferencesChange,
  onExportSvg,
  onExportPng,
  onPopout,
}: TreeToolbarProps) {
  return (
    <div className="flex shrink-0 items-center gap-1 text-[11px]">
      {hasCollapsedClades && (
        <button
          type="button"
          onClick={onExpandAllClades}
          className="rounded px-2 py-1 text-[var(--fg-muted)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
        >
          Expand clades
        </button>
      )}

      <button
        type="button"
        onClick={onFit}
        className="inline-flex items-center gap-1 rounded px-2 py-1 text-[var(--fg-muted)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
        title="Fit tree to canvas"
      >
        <Maximize2 className="h-3 w-3" />
        <span>Fit</span>
      </button>

      {/* Compact View ▾ Radix Popover consolidating Rules, Contacts, Zoom 100%, and Export */}
      <Popover.Root>
        <Popover.Trigger asChild>
          <button
            type="button"
            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[var(--fg-muted)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
            aria-label="Tree view and export options"
          >
            <SlidersHorizontal className="h-3 w-3" />
            <span>View</span>
            <ChevronDown className="h-3 w-3 opacity-70" />
          </button>
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content
            side="bottom"
            align="end"
            sideOffset={6}
            className="z-50 w-[240px] space-y-3 rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] p-3 text-xs shadow-xl"
          >
            {/* Rules mode */}
            <div className="space-y-1">
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                Branch Rules
              </div>
              <div className="space-y-0.5">
                {RULE_MODE_OPTIONS.map((opt) => {
                  const active = preferences.ruleDisplayMode === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => onPreferencesChange({ ruleDisplayMode: opt.id })}
                      className={`flex w-full items-center justify-between rounded px-2 py-1 text-left transition-colors ${
                        active
                          ? "bg-[var(--accent-focus-soft)] font-medium text-[var(--accent-focus)]"
                          : "text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
                      }`}
                    >
                      <span>{opt.label}</span>
                      {active && <Check className="h-3 w-3" />}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Contacts mode */}
            <div className="space-y-1 border-t border-[var(--border)] pt-2.5">
              <div className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                Contacts &amp; Loans
              </div>
              <div className="space-y-0.5">
                {CONTACT_MODE_OPTIONS.map((opt) => {
                  const active = preferences.contactDisplayMode === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => onPreferencesChange({ contactDisplayMode: opt.id })}
                      className={`flex w-full items-center justify-between rounded px-2 py-1 text-left transition-colors ${
                        active
                          ? "bg-[var(--accent-contact-soft)] font-medium text-[var(--accent-contact)]"
                          : "text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
                      }`}
                    >
                      <span>{opt.label}</span>
                      {active && <Check className="h-3 w-3" />}
                    </button>
                  );
                })}
              </div>
              <label className="mt-1 flex cursor-pointer items-center gap-2 rounded px-2 py-1 text-[11.5px] text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)]">
                <input
                  type="checkbox"
                  checked={preferences.showClearedInherited}
                  onChange={(e) =>
                    onPreferencesChange({ showClearedInherited: e.target.checked })
                  }
                  className="h-3 w-3 accent-[var(--accent-focus)]"
                />
                <span>Show cleared inherited loans</span>
              </label>
            </div>

            {/* Zoom & Export */}
            <div className="space-y-1.5 border-t border-[var(--border)] pt-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[10.5px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
                  Export &amp; Zoom
                </span>
                <button
                  type="button"
                  onClick={onResetZoom}
                  className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
                  title="Reset zoom to 100% (R)"
                >
                  <RotateCcw className="h-3 w-3" />
                  <span>100%</span>
                </button>
              </div>
              <label className="flex cursor-pointer items-center gap-2 rounded px-2 py-1 text-[11.5px] text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)]">
                <input
                  type="checkbox"
                  checked={preferences.publicationLightExport}
                  onChange={(e) =>
                    onPreferencesChange({ publicationLightExport: e.target.checked })
                  }
                  className="h-3 w-3 accent-[var(--accent-focus)]"
                />
                <span>Publication Light tokens</span>
              </label>
              <div className="grid grid-cols-2 gap-1.5 pt-0.5">
                <Popover.Close asChild>
                  <button
                    type="button"
                    onClick={() => onExportSvg(preferences.publicationLightExport)}
                    className="inline-flex items-center justify-center gap-1 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[11px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
                  >
                    <Download className="h-3 w-3 text-[var(--fg-muted)]" />
                    <span>SVG</span>
                  </button>
                </Popover.Close>
                <Popover.Close asChild>
                  <button
                    type="button"
                    onClick={() => onExportPng(preferences.publicationLightExport)}
                    className="inline-flex items-center justify-center gap-1 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[11px] font-medium text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
                  >
                    <Download className="h-3 w-3 text-[var(--fg-muted)]" />
                    <span>PNG 2×</span>
                  </button>
                </Popover.Close>
              </div>
            </div>
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>

      {layoutMode === "inline" && onPopout && (
        <button
          type="button"
          onClick={onPopout}
          className="inline-flex items-center gap-1 rounded px-2 py-1 text-[var(--fg-muted)] transition-colors hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
          title="Pop out interactive tree workbench into synced window"
        >
          <span className="hidden sm:inline">Pop out</span>
          <ExternalLink className="h-3 w-3" />
        </button>
      )}
    </div>
  );
}
