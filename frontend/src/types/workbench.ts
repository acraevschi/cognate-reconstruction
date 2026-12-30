/**
 * Portable UI contract for <TreeWorkbench /> and Inspector components (§5.6).
 * Strictly zero browser transport/storage dependencies inside tree/ & inspectors/.
 */

import type {
  HierarchicalStage,
  HierarchicalSummaryDTO,
  QueuedInterventionDTO,
  RevisionDiffResponse,
  RevisionMetaDTO,
  RunStatus,
} from "./api";
import type {
  BorrowingAnnotation,
  HumanInterventionMessage,
  InputForm,
  LexemeParadigm,
  NodeBoardRollup,
  TaxonSpec,
  WorkspaceSnapshot,
} from "./workspace";

export type WorkbenchTab = "tree" | "lexicon" | "diagnostics";
export type RuleDisplayMode = "ticks" | "focus" | "chips";
export type ContactDisplayMode = "markers" | "arcs";

export type SelectedEntity =
  | { kind: "node"; nodeId: string }
  | { kind: "branch"; parentId: string; childId: string; edgeKey: string; ruleId?: string }
  | { kind: "borrowing"; bundleKey: string; borrowingIds: string[] }
  | { kind: "leaf"; taxonId: string };

export interface TreeFocusTarget {
  entity: SelectedEntity;
  rev?: number;
  tab?: WorkbenchTab;
}

export interface TreeWorkbenchPreferences {
  ruleDisplayMode: RuleDisplayMode;
  contactDisplayMode: ContactDisplayMode;
  showClearedInherited: boolean;
  skipFocusOnlyRevs: boolean;
  publicationLightExport: boolean;
}

export interface TreeWorkbenchProps {
  /** Active WorkspaceSnapshot at viewRev (null while loading/hydrating) */
  snapshot: WorkspaceSnapshot | null;
  /** Latest known revision in current scope */
  latestRev: number;
  /** Revision currently displayed (may be < latestRev when scrubbing) */
  viewRev: number;
  /** Optional hydrated vs live rev split for external runs */
  hydratedSnapshotRev?: number | null;
  liveBoardRev?: number | null;
  /** Whether the scrubber is locked to live updates */
  isLiveLocked: boolean;
  /** Optional active/completed run status controlling LIVE vs Latest pill on scrubber */
  runStatus?: RunStatus;
  /** Optional list of available revision numbers */
  availableRevs?: number[];
  /** Per-rev metadata for milestone ticks, skip-focus filtering, and revert markers */
  revisions?: RevisionMetaDTO[];
  /** Node rollups from WorkingBoard (for fit %, promoted badges, etc.) */
  nodeRollups?: Record<string, NodeBoardRollup>;
  /** Attested/promoted input forms indexed by form_id (for leaf/lexicon/borrowing display) */
  formsById?: Record<string, InputForm>;
  /** Input taxa metadata (origin, promoted_inventory, subsession_id) */
  taxaById?: Record<string, TaxonSpec>;
  /** Optional paradigms when include_paradigms=True */
  paradigms?: LexemeParadigm[];
  includeParadigms?: boolean;
  /** Human interventions log & optional substance_v2 audit for Diagnostics tab */
  interventionsLog?: (HumanInterventionMessage | QueuedInterventionDTO)[];
  substanceAudit?: Record<string, unknown> | null;
  /** Hierarchical 4-view metadata (when > 15 taxa) */
  hierarchical?: HierarchicalSummaryDTO | null;
  activeStage?: HierarchicalStage;
  activeSubsessionId?: string | null;
  /** Active workbench tab */
  activeTab: WorkbenchTab;
  /** Currently selected entity (synced with stream / pop-out / MCP App) */
  selectedEntity: SelectedEntity | null;
  /** Optional active rev A vs rev B diff payload */
  activeDiff?: RevisionDiffResponse | null;
  diffLoading?: boolean;
  /** Layout mode: inline uses Docked Bottom Shelf; popout uses 400px right column (>=1150px); embedded for MCP App */
  layoutMode?: "inline" | "popout" | "embedded";
  /** Whether steering/focus mutations are currently permitted */
  canControlAgent?: boolean;
  /** Controlled UI preferences (zero localStorage inside tree/ & inspectors/) */
  preferences?: Partial<TreeWorkbenchPreferences>;
  /** Loading / hydration banner message */
  loadingMessage?: string | null;
  /** Optional stale selection toast (e.g. "N03 does not exist at rev 6") */
  staleNotice?: { message: string; targetRev?: number } | null;

  /* Pure callback boundary (zero direct fetch/EventSource/BroadcastChannel/localStorage) */
  onTabChange?: (tab: WorkbenchTab) => void;
  onSelect?: (entity: SelectedEntity | null) => void;
  onScrubRev?: (rev: number | "live") => void;
  onRequestSnapshot?: (rev: number, stage?: HierarchicalStage, subsessionId?: string | null) => void;
  onRequestDiff?: (
    fromRev: number,
    toRev: number,
    stage?: HierarchicalStage,
    subsessionId?: string | null,
  ) => void;
  onCloseDiff?: () => void;
  onFocusAgent?: (nodeIds: string[]) => void;
  onInsertSteer?: (text: string) => void;
  onPopout?: () => void;
  onJumpToStreamEvent?: (query: { tool?: string; rev?: number; entityId?: string; eventId?: number }) => void;
  onSelectHierarchicalView?: (stage: HierarchicalStage, subsessionId?: string | null) => void;
  onPreferencesChange?: (patch: Partial<TreeWorkbenchPreferences>) => void;
  onDismissStaleNotice?: () => void;
}

export interface BundledBorrowing {
  bundleKey: string;
  donor: string;
  recipientNodeId: string;
  recipientEdgeKey: string | null;
  status: "borrowed" | "suspect" | "inherited";
  afterRule: string | null;
  beforeRule: string | null;
  items: BorrowingAnnotation[];
  count: number;
  stratumLabels: string[];
  /* Relative-chronology placement & edge-case diagnostics (§5.4) */
  placementKind: "slot" | "interval" | "whole_branch";
  tLow: number;
  tHigh: number;
  tMid: number;
  isExternalDonor: boolean;
  isUnknownDonor: boolean;
  warnings: BorrowingChronologyWarning[];
}

export interface BorrowingChronologyWarning {
  kind:
    | "cross_branch_clamp"
    | "stale_rule_removed"
    | "invalid_order"
    | "anachronistic_donor";
  severity: "info" | "attention" | "error";
  label: string;
  detail: string;
}
