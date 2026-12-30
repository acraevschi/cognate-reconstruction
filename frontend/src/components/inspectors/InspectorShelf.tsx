import React from "react";
import {
  ChevronDown,
  ChevronUp,
  CircleDot,
  GitBranch,
  Leaf,
  Link2,
  X,
} from "lucide-react";
import type { HierarchicalStage } from "@/types/api";
import type { BundledBorrowing, SelectedEntity } from "@/types/workbench";
import type {
  InputForm,
  LexemeParadigm,
  NodeBoardRollup,
  TaxonSpec,
  WorkspaceSnapshot,
} from "@/types/workspace";
import { BorrowingInspector } from "./BorrowingInspector";
import { BranchInspector } from "./BranchInspector";
import { LeafInspector } from "./LeafInspector";
import { ProtoNodeInspector } from "./ProtoNodeInspector";

export interface InspectorShelfProps {
  snapshot: WorkspaceSnapshot;
  selectedEntity: SelectedEntity;
  layoutMode: "inline" | "popout" | "embedded";
  collapsed: boolean;
  onToggleCollapse: () => void;
  onClose: () => void;
  nodeRollups?: Record<string, NodeBoardRollup>;
  formsById?: Record<string, InputForm>;
  taxaById?: Record<string, TaxonSpec>;
  paradigms?: LexemeParadigm[];
  includeParadigms?: boolean;
  bundledBorrowings?: Record<string, BundledBorrowing>;
  canControlAgent?: boolean;
  isNodeCollapsed?: (nodeId: string) => boolean;
  onToggleNodeCollapse?: (nodeId: string) => void;
  onSelect?: (entity: SelectedEntity | null) => void;
  onFocusAgent?: (nodeIds: string[]) => void;
  onInsertSteer?: (text: string) => void;
  onJumpToStreamEvent?: (query: {
    tool?: string;
    rev?: number;
    entityId?: string;
    eventId?: number;
  }) => void;
  onSelectHierarchicalView?: (stage: HierarchicalStage, subsessionId?: string | null) => void;
}

function getHeaderInfo(
  selectedEntity: SelectedEntity,
  bundledBorrowings?: Record<string, BundledBorrowing>,
): { icon: React.ReactNode; kindLabel: string; title: string; accentColor?: string } {
  switch (selectedEntity.kind) {
    case "node":
      return {
        icon: <CircleDot className="h-3.5 w-3.5 text-[var(--fg-muted)]" />,
        kindLabel: "Proto-Node",
        title: selectedEntity.nodeId,
      };
    case "branch":
      return {
        icon: <GitBranch className="h-3.5 w-3.5 text-[var(--fg-muted)]" />,
        kindLabel: "Branch",
        title: `${selectedEntity.parentId} → ${selectedEntity.childId}${
          selectedEntity.ruleId ? ` · ${selectedEntity.ruleId}` : ""
        }`,
      };
    case "leaf":
      return {
        icon: <Leaf className="h-3.5 w-3.5 text-[var(--fg-muted)]" />,
        kindLabel: "Leaf Taxon",
        title: selectedEntity.taxonId,
      };
    case "borrowing": {
      const b = bundledBorrowings?.[selectedEntity.bundleKey];
      return {
        icon: <Link2 className="h-3.5 w-3.5 text-[var(--accent-contact)]" />,
        kindLabel: "Borrowing Bundle",
        title: b
          ? `${b.donor} → ${b.recipientNodeId} (${b.count})`
          : `${selectedEntity.borrowingIds.length} annotations`,
        accentColor: "var(--accent-contact)",
      };
    }
  }
}

export function InspectorShelf({
  snapshot,
  selectedEntity,
  layoutMode,
  collapsed,
  onToggleCollapse,
  onClose,
  nodeRollups,
  formsById,
  taxaById,
  paradigms,
  includeParadigms,
  bundledBorrowings,
  canControlAgent,
  isNodeCollapsed,
  onToggleNodeCollapse,
  onSelect,
  onFocusAgent,
  onInsertSteer,
  onJumpToStreamEvent,
  onSelectHierarchicalView,
}: InspectorShelfProps) {
  const header = getHeaderInfo(selectedEntity, bundledBorrowings);

  const containerClass =
    layoutMode === "popout"
      ? collapsed
        ? "flex w-auto shrink-0 flex-col border-l border-[var(--border)] bg-[var(--surface)]"
        : "flex h-full w-[400px] shrink-0 flex-col border-l border-[var(--border)] bg-[var(--surface)]"
      : layoutMode === "inline"
        ? "flex h-full w-full min-h-0 flex-col border-t border-[var(--border)] bg-[var(--surface)]"
        : "flex w-full flex-col rounded-md border border-[var(--border)] bg-[var(--surface)]";

  const bodyClass =
    layoutMode === "popout" || layoutMode === "inline"
      ? "min-h-0 flex-1 overflow-y-auto"
      : "max-h-[420px] overflow-y-auto";

  return (
    <aside
      aria-label={`${header.kindLabel} Inspector`}
      className={containerClass}
      data-layout-mode={layoutMode}
    >
      {/* Header bar */}
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-[var(--border)] bg-[var(--surface-subtle)]/60 px-3 py-1.5">
        <button
          type="button"
          onClick={onToggleCollapse}
          className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
          title={collapsed ? "Expand inspector" : "Collapse inspector"}
        >
          {header.icon}
          <span
            className="text-[11px] font-semibold uppercase tracking-wide"
            style={{ color: header.accentColor ?? "var(--fg-subtle)" }}
          >
            {header.kindLabel}
          </span>
          <span className="truncate ipa-dsl text-[12.5px] font-semibold text-[var(--fg)]">
            {header.title}
          </span>
        </button>

        <div className="flex shrink-0 items-center gap-1">
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label={collapsed ? "Expand inspector" : "Collapse inspector"}
            className="rounded p-1 text-[var(--fg-muted)] transition-colors hover:bg-[var(--surface)] hover:text-[var(--fg)]"
          >
            {collapsed ? (
              <ChevronUp className="h-3.5 w-3.5" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5" />
            )}
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close inspector"
            className="rounded p-1 text-[var(--fg-muted)] transition-colors hover:bg-[var(--surface)] hover:text-[var(--fg)]"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Body */}
      {!collapsed && (
        <div className={bodyClass}>
          {selectedEntity.kind === "node" && (
            <ProtoNodeInspector
              nodeId={selectedEntity.nodeId}
              snapshot={snapshot}
              nodeRollup={nodeRollups?.[selectedEntity.nodeId]}
              canControlAgent={canControlAgent}
              isCollapsed={isNodeCollapsed?.(selectedEntity.nodeId)}
              onToggleNodeCollapse={onToggleNodeCollapse}
              onSelect={onSelect}
              onFocusAgent={onFocusAgent}
              onInsertSteer={onInsertSteer}
              onJumpToStreamEvent={onJumpToStreamEvent}
            />
          )}
          {selectedEntity.kind === "branch" && (
            <BranchInspector
              parentId={selectedEntity.parentId}
              childId={selectedEntity.childId}
              edgeKey={selectedEntity.edgeKey}
              highlightedRuleId={selectedEntity.ruleId}
              snapshot={snapshot}
              bundledBorrowings={bundledBorrowings}
              onSelect={onSelect}
              onInsertSteer={onInsertSteer}
              onJumpToStreamEvent={onJumpToStreamEvent}
            />
          )}
          {selectedEntity.kind === "leaf" && (
            <LeafInspector
              taxonId={selectedEntity.taxonId}
              snapshot={snapshot}
              formsById={formsById}
              taxonSpec={taxaById?.[selectedEntity.taxonId]}
              paradigms={paradigms}
              includeParadigms={includeParadigms}
              bundledBorrowings={bundledBorrowings}
              onSelect={onSelect}
              onInsertSteer={onInsertSteer}
              onJumpToStreamEvent={onJumpToStreamEvent}
              onSelectHierarchicalView={onSelectHierarchicalView}
            />
          )}
          {selectedEntity.kind === "borrowing" && (
            <BorrowingInspector
              bundleKey={selectedEntity.bundleKey}
              borrowingIds={selectedEntity.borrowingIds}
              snapshot={snapshot}
              bundledBorrowings={bundledBorrowings}
              formsById={formsById}
              onSelect={onSelect}
              onInsertSteer={onInsertSteer}
              onJumpToStreamEvent={onJumpToStreamEvent}
            />
          )}
        </div>
      )}
    </aside>
  );
}
