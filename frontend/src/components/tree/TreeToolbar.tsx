import React from "react";
import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import {
  ChevronDown,
  Download,
  ExternalLink,
  Maximize2,
  RotateCcw,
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

const RULE_MODE_LABELS: Record<RuleDisplayMode, string> = {
  ticks: "Ticks + Summary",
  focus: "Focus Lens",
  chips: "Compact Chips",
};

const CONTACT_MODE_LABELS: Record<ContactDisplayMode, string> = {
  markers: "Markers",
  arcs: "All Contact Arcs",
};

/**
 * Quiet archival toolbar for cladogram controls, rule/contact modes, and Publication Light SVG/PNG export (§5.2–§5.4).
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
    <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-[var(--border)] bg-[var(--surface)] px-2.5 py-1 text-[11px]">
      <div className="flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          onClick={onFit}
          className="inline-flex items-center gap-1 rounded border border-[var(--border)] px-2 py-0.5 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
          title="Fit tree to canvas"
        >
          <Maximize2 className="h-3 w-3" />
          <span>Fit</span>
        </button>

        <button
          type="button"
          onClick={onResetZoom}
          className="inline-flex items-center gap-1 rounded border border-[var(--border)] px-2 py-0.5 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
          title="Reset zoom (R)"
        >
          <RotateCcw className="h-3 w-3" />
          <span>100%</span>
        </button>

        {hasCollapsedClades && (
          <button
            type="button"
            onClick={onExpandAllClades}
            className="rounded border border-[var(--border)] px-2 py-0.5 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
          >
            Expand clades
          </button>
        )}

        {/* Rules display mode dropdown */}
        <DropdownMenu.Root>
          <DropdownMenu.Trigger asChild>
            <button
              type="button"
              className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-0.5 text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
            >
              <span className="text-[var(--fg-subtle)]">Rules:</span>
              <span className="font-medium">
                {RULE_MODE_LABELS[preferences.ruleDisplayMode]}
              </span>
              <ChevronDown className="h-3 w-3 text-[var(--fg-subtle)]" />
            </button>
          </DropdownMenu.Trigger>
          <DropdownMenu.Portal>
            <DropdownMenu.Content
              sideOffset={4}
              align="start"
              className="z-50 min-w-[180px] rounded-md border border-[var(--border-strong)] bg-[var(--surface)] p-1 text-xs shadow-lg"
            >
              {(["ticks", "focus", "chips"] as RuleDisplayMode[]).map((mode) => (
                <DropdownMenu.Item
                  key={mode}
                  onSelect={() => onPreferencesChange({ ruleDisplayMode: mode })}
                  className="flex cursor-pointer items-center justify-between rounded px-2 py-1.5 text-[var(--fg)] outline-none hover:bg-[var(--surface-subtle)] data-[highlighted]:bg-[var(--surface-subtle)]"
                >
                  <span>{RULE_MODE_LABELS[mode]}</span>
                  {preferences.ruleDisplayMode === mode && (
                    <span className="text-[var(--accent-focus)]">✓</span>
                  )}
                </DropdownMenu.Item>
              ))}
            </DropdownMenu.Content>
          </DropdownMenu.Portal>
        </DropdownMenu.Root>

        {/* Borrowings / Contacts display mode dropdown */}
        <DropdownMenu.Root>
          <DropdownMenu.Trigger asChild>
            <button
              type="button"
              className="inline-flex items-center gap-1 rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-0.5 text-[var(--fg)] hover:bg-[var(--surface-subtle)]"
            >
              <span className="text-[var(--fg-subtle)]">Contacts:</span>
              <span className="font-medium text-[var(--accent-contact)]">
                {CONTACT_MODE_LABELS[preferences.contactDisplayMode]}
              </span>
              <ChevronDown className="h-3 w-3 text-[var(--fg-subtle)]" />
            </button>
          </DropdownMenu.Trigger>
          <DropdownMenu.Portal>
            <DropdownMenu.Content
              sideOffset={4}
              align="start"
              className="z-50 min-w-[210px] rounded-md border border-[var(--border-strong)] bg-[var(--surface)] p-1 text-xs shadow-lg"
            >
              {(["markers", "arcs"] as ContactDisplayMode[]).map((mode) => (
                <DropdownMenu.Item
                  key={mode}
                  onSelect={() => onPreferencesChange({ contactDisplayMode: mode })}
                  className="flex cursor-pointer items-center justify-between rounded px-2 py-1.5 text-[var(--fg)] outline-none hover:bg-[var(--surface-subtle)] data-[highlighted]:bg-[var(--surface-subtle)]"
                >
                  <span>{CONTACT_MODE_LABELS[mode]}</span>
                  {preferences.contactDisplayMode === mode && (
                    <span className="text-[var(--accent-contact)]">✓</span>
                  )}
                </DropdownMenu.Item>
              ))}
              <DropdownMenu.Separator className="my-1 h-px bg-[var(--border)]" />
              <DropdownMenu.CheckboxItem
                checked={preferences.showClearedInherited}
                onCheckedChange={(checked) =>
                  onPreferencesChange({ showClearedInherited: Boolean(checked) })
                }
                className="flex cursor-pointer items-center justify-between rounded px-2 py-1.5 text-[var(--fg-muted)] outline-none hover:bg-[var(--surface-subtle)] data-[highlighted]:bg-[var(--surface-subtle)]"
              >
                <span>Show cleared inherited loans</span>
                {preferences.showClearedInherited && (
                  <span className="text-[var(--accent-focus)]">✓</span>
                )}
              </DropdownMenu.CheckboxItem>
            </DropdownMenu.Content>
          </DropdownMenu.Portal>
        </DropdownMenu.Root>
      </div>

      <div className="flex items-center gap-1.5">
        {/* Export SVG / PNG (Publication Light default §2.2) */}
        <DropdownMenu.Root>
          <DropdownMenu.Trigger asChild>
            <button
              type="button"
              className="inline-flex items-center gap-1 rounded border border-[var(--border)] px-2 py-0.5 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
            >
              <Download className="h-3 w-3" />
              <span>Export</span>
            </button>
          </DropdownMenu.Trigger>
          <DropdownMenu.Portal>
            <DropdownMenu.Content
              sideOffset={4}
              align="end"
              className="z-50 min-w-[225px] rounded-md border border-[var(--border-strong)] bg-[var(--surface)] p-1 text-xs shadow-lg"
            >
              <DropdownMenu.CheckboxItem
                checked={preferences.publicationLightExport}
                onCheckedChange={(checked) =>
                  onPreferencesChange({ publicationLightExport: Boolean(checked) })
                }
                className="flex cursor-pointer items-center justify-between rounded px-2 py-1.5 text-[var(--fg-muted)] outline-none hover:bg-[var(--surface-subtle)]"
              >
                <span>Publication Light tokens</span>
                {preferences.publicationLightExport && (
                  <span className="text-[var(--accent-focus)]">✓</span>
                )}
              </DropdownMenu.CheckboxItem>
              <DropdownMenu.Separator className="my-1 h-px bg-[var(--border)]" />
              <DropdownMenu.Item
                onSelect={() => onExportSvg(preferences.publicationLightExport)}
                className="cursor-pointer rounded px-2 py-1.5 text-[var(--fg)] outline-none hover:bg-[var(--surface-subtle)]"
              >
                Export Cladogram SVG
              </DropdownMenu.Item>
              <DropdownMenu.Item
                onSelect={() => onExportPng(preferences.publicationLightExport)}
                className="cursor-pointer rounded px-2 py-1.5 text-[var(--fg)] outline-none hover:bg-[var(--surface-subtle)]"
              >
                Export Cladogram PNG (2×)
              </DropdownMenu.Item>
            </DropdownMenu.Content>
          </DropdownMenu.Portal>
        </DropdownMenu.Root>

        {layoutMode === "inline" && onPopout && (
          <button
            type="button"
            onClick={onPopout}
            className="inline-flex items-center gap-1 rounded border border-[var(--border)] px-2 py-0.5 text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)]"
            title="Pop out interactive tree workbench into synced window"
          >
            <span>Pop out</span>
            <ExternalLink className="h-3 w-3" />
          </button>
        )}
      </div>
    </div>
  );
}
