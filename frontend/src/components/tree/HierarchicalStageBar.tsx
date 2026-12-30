import React from "react";
import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import { ChevronDown, GitBranch, Layers, Network, TreePine } from "lucide-react";
import type { HierarchicalStage, HierarchicalSummaryDTO } from "@/types/api";

export interface HierarchicalStageBarProps {
  hierarchical: HierarchicalSummaryDTO;
  activeStage: HierarchicalStage;
  activeSubsessionId: string | null;
  onSelectView: (stage: HierarchicalStage, subsessionId?: string | null) => void;
}

/**
 * 4-View Hierarchical Stage Selector for > 15 Taxa runs (§5.1):
 * [1. Macro-Triage] -> [2. Clades (sub-session selector ▾)] -> [3. Root Session] -> [4. Stitched Full Tree]
 */
export function HierarchicalStageBar({
  hierarchical,
  activeStage,
  activeSubsessionId,
  onSelectView,
}: HierarchicalStageBarProps) {
  if (!hierarchical.is_hierarchical) return null;

  const stage1View = hierarchical.views.find((v) => v.stage === "stage1");
  const stage2Views =
    hierarchical.subsessions.length > 0
      ? hierarchical.subsessions
      : hierarchical.views.filter((v) => v.stage === "stage2");
  const stage3View = hierarchical.views.find((v) => v.stage === "stage3");
  const stitchedView = hierarchical.views.find((v) => v.stage === "stitched");

  const activeClade =
    stage2Views.find((s) => s.subsession_id === activeSubsessionId) ?? stage2Views[0];

  const pillClass = (active: boolean, disabled = false) =>
    `inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium transition-colors ${
      active
        ? "bg-[var(--accent-focus-soft)] text-[var(--accent-focus)] border border-[var(--accent-focus)]/50"
        : disabled
          ? "text-[var(--fg-subtle)] opacity-50 cursor-not-allowed border border-transparent"
          : "text-[var(--fg-muted)] hover:bg-[var(--surface-subtle)] hover:text-[var(--fg)] border border-transparent"
    }`;

  return (
    <div
      className="flex flex-wrap items-center gap-1 border-b border-[var(--border)] bg-[var(--surface-subtle)]/60 px-2.5 py-1 text-xs"
      role="navigation"
      aria-label="Hierarchical reconstruction stages"
    >
      <span className="mr-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--fg-subtle)]">
        Stages
      </span>

      {/* 1. Macro-Triage */}
      <button
        type="button"
        disabled={stage1View ? !stage1View.available : false}
        onClick={() => onSelectView("stage1", stage1View?.subsession_id ?? null)}
        className={pillClass(activeStage === "stage1", stage1View ? !stage1View.available : false)}
      >
        <Layers className="h-3 w-3" />
        <span>1. Macro-Triage</span>
      </button>

      {/* 2. Clades Sub-session Selector */}
      <DropdownMenu.Root>
        <DropdownMenu.Trigger asChild>
          <button
            type="button"
            disabled={stage2Views.length === 0}
            className={pillClass(activeStage === "stage2", stage2Views.length === 0)}
          >
            <GitBranch className="h-3 w-3" />
            <span>
              2. Clades
              {activeStage === "stage2" && activeClade
                ? `: ${activeClade.clade_id ?? activeClade.label}`
                : stage2Views.length > 0
                  ? ` (${stage2Views.length})`
                  : ""}
            </span>
            <ChevronDown className="h-3 w-3" />
          </button>
        </DropdownMenu.Trigger>
        <DropdownMenu.Portal>
          <DropdownMenu.Content
            sideOffset={4}
            align="start"
            className="z-50 min-w-[230px] rounded-md border border-[var(--border-strong)] bg-[var(--surface)] p-1 text-xs shadow-lg"
          >
            {stage2Views.map((sub) => (
              <DropdownMenu.Item
                key={sub.subsession_id ?? sub.label}
                onSelect={() => onSelectView("stage2", sub.subsession_id)}
                className="flex cursor-pointer items-center justify-between gap-2 rounded px-2 py-1.5 text-[var(--fg)] outline-none hover:bg-[var(--surface-subtle)] data-[highlighted]:bg-[var(--surface-subtle)]"
              >
                <span className="truncate font-medium">
                  {sub.clade_id ?? sub.label}
                  {sub.member_leaf_ids.length > 0 && (
                    <span className="ml-1 text-[10.5px] font-normal text-[var(--fg-muted)]">
                      ({sub.member_leaf_ids.length} taxa)
                    </span>
                  )}
                </span>
                <span className="tabular-nums text-[10px] text-[var(--fg-subtle)]">
                  rev {sub.latest_rev}
                  {sub.finalized ? " ✓" : ""}
                </span>
              </DropdownMenu.Item>
            ))}
          </DropdownMenu.Content>
        </DropdownMenu.Portal>
      </DropdownMenu.Root>

      {/* 3. Root Session (Promoted Clades as diamond leaves) */}
      <button
        type="button"
        disabled={stage3View ? !stage3View.available : false}
        onClick={() => onSelectView("stage3", stage3View?.subsession_id ?? "stage3")}
        className={pillClass(activeStage === "stage3", stage3View ? !stage3View.available : false)}
      >
        <Network className="h-3 w-3" />
        <span>3. Root Session</span>
      </button>

      {/* 4. Stitched Full Tree */}
      <button
        type="button"
        disabled={stitchedView ? !stitchedView.available : false}
        onClick={() => onSelectView("stitched", null)}
        className={pillClass(
          activeStage === "stitched",
          stitchedView ? !stitchedView.available : false,
        )}
      >
        <TreePine className="h-3 w-3" />
        <span>4. Stitched Full Tree</span>
      </button>
    </div>
  );
}
