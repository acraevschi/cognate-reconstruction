/**
 * Strict TypeScript mirrors of Python domain schemas:
 * - cognate_reconstruction/schemas/workspace.py
 * - cognate_reconstruction/schemas/wordlist_input.py
 * - cognate_reconstruction/schemas/promotion.py
 */

export type NodeOrigin = "initial_polytomy" | "agent_proposed" | "human_steered";
export type TaxonOrigin = "attested" | "llm_reconstructed" | "human_steered";
export type ProtoLexiconStatus = "draft" | "verified" | "needs_revision" | "finalized";
export type BoardProtoStatus =
  | "leaf"
  | "unstarted"
  | "draft"
  | "verified"
  | "needs_revision"
  | "finalized";

export type ForwardRuleOperationName =
  | "substitute"
  | "delete"
  | "epenthesis"
  | "coalesce"
  | "split"
  | "metathesis"
  | "compensatory_lengthening"
  | "vowel_harmony"
  | "tonogenesis_coda"
  | "registrogenesis_onset";

export type ProsodicTierName =
  | "segmental"
  | "vowel"
  | "consonant"
  | "tone"
  | "syllable"
  | "register";

export type BorrowingStatus = "borrowed" | "suspect" | "inherited";

export type MorphemePatternKind =
  | "prefix"
  | "suffix"
  | "infix"
  | "circumfix"
  | "reduplication";

export type OrthographyErrorKind =
  | "digraph_typo"
  | "fieldwork_typo"
  | "ocr_glitch"
  | "orthographic_convention"
  | "diacritic_omission";

export interface TreeNodeState {
  node_id: string;
  rationale: string;
  parent_id: string | null;
  children: string[];
  is_leaf: boolean;
  defining_rule_ids: string[];
  created_at_rev: number;
  origin: NodeOrigin;
}

export interface OrderedSoundRule {
  rule_id: string;
  operation: ForwardRuleOperationName;
  dsl: string;
  tier: ProsodicTierName;
  rationale: string;
  notes: string;
  status: "active" | "needs_reorientation";
  created_at_rev: number;
}

export interface CognateClusterState {
  cluster_id: string;
  concept_id: string;
  form_ids: string[];
  origin: "bootstrap" | "agent_edited" | "human_steered" | "semantic_shift";
  rationale: string;
  updated_at_rev: number;
}

export interface BorrowingAnnotation {
  borrowing_id: string;
  form_id: string;
  taxon_id: string;
  concept_id: string;
  status: BorrowingStatus;
  donor: string;
  recipient_node_id: string | null;
  after_rule: string | null;
  before_rule: string | null;
  stratum_label: string | null;
  rationale: string;
  created_at_rev: number;
  updated_at_rev: number;
}

export interface SemanticShiftLink {
  shift_id: string;
  source_concept_id: string;
  target_concept_id: string;
  linked_form_ids: string[];
  target_cognate_cluster_id: string | null;
  proposed_root_proto_form: string[] | null;
  root_concept_candidates: string[];
  preferred_root_concept_id: string | null;
  shift_direction_rationale: string;
  rationale: string;
  created_at_rev: number;
}

export interface MorphemePatternRule {
  pattern_id: string;
  language_id: string;
  pattern_kind: MorphemePatternKind;
  affix_segments: string[];
  boundary_marker: "-" | "+";
  pos_filter: string | null;
  min_stem_length: number;
  exclude_form_ids: string[];
  exclude_rationales: Record<string, string>;
  irregular_exception: boolean;
  exception_form_ids: string[];
  affected_form_ids: string[];
  segmentation_overlay_id: string | null;
  rationale: string;
  created_at_rev: number;
}

export interface OrthographyEmendation {
  emendation_id: string;
  form_id: string;
  taxon_id: string;
  concept_id: string;
  error_kind: OrthographyErrorKind;
  original_segments: string[];
  emended_segments: string[];
  rationale: string;
  ruling_out_untouched_retention: string;
  ruling_out_unrecognized_conditioning: string;
  ruling_out_borrowing_or_analogy: string;
  created_at_rev: number;
}

export interface ArchivedCladeRecord {
  archive_id: string;
  dissolved_node_id: string;
  member_children: string[];
  member_leaf_ids: string[];
  proposed_at_rev: number;
  dissolved_at_rev: number;
  original_rationale: string;
  defining_rules_attempted: string[];
  conflict_evidence_summary: string;
  dissolution_rationale: string;
}

export interface WorkspaceAlignmentOverlayRecord {
  node_id: string;
  concept_id: string;
  unit_id: string | null;
  rows: (string | null)[][];
  rationale: string;
}

export interface AnomalyReport {
  concept_id?: string;
  form_id?: string;
  taxon_id?: string;
  variety_id?: string;
  category?: string;
  kind?: string;
  message?: string;
  description?: string;
  rationale?: string;
  severity?: string;
  [key: string]: unknown;
}

export interface NodeProtoLexiconState {
  node_id: string;
  hypothesis_id: string | null;
  committed_at_rev: number;
  proto_forms_by_concept: Record<string, string[]>;
  source_cluster_by_concept: Record<string, string>;
  beam_candidates_by_concept: Record<string, [string[], number][]>;
  backfilled_concepts: string[];
  anomalies: AnomalyReport[];
  reconstructed_concept_count: number;
  total_target_concepts: number;
  unaccounted_column_rate: number;
  forward_exact_match_rate: number | null;
  status: ProtoLexiconStatus;
}

export interface PromotedProtoRevision {
  revision_id: string;
  taxon_id: string;
  concept_id: string;
  original_segments: string[];
  revised_segments: string[];
  selected_candidate_rank: number | null;
  witness_form_ids_cited: string[];
  rationale: string;
  revised_at_rev: number;
}

export interface WorkspaceSnapshot {
  rev: number;
  trigger_tool: string;
  trigger_rationale: string;
  nodes: Record<string, TreeNodeState>;
  active_focus_node_ids: string[];
  branch_rules: Record<string, OrderedSoundRule[]>;
  cognate_clusters: Record<string, CognateClusterState>;
  borrowings: Record<string, BorrowingAnnotation>;
  semantic_shifts: SemanticShiftLink[];
  morpheme_patterns: MorphemePatternRule[];
  orthography_emendations: Record<string, OrthographyEmendation>;
  promoted_proto_revisions: Record<string, PromotedProtoRevision>;
  node_proto_lexicons: Record<string, NodeProtoLexiconState>;
  archived_clades: ArchivedCladeRecord[];
  reverted_history_notes: string[];
  open_diagnostics: string[];
  root_ambiguity_declared: boolean;
  declared_ambiguities: string[];
  final_summary_notes: string;
  active_alignment_overlay_id: string | null;
  active_segmentation_overlay_id: string | null;
  segmentation_overlays: Record<string, Record<string, string[]>>;
  alignment_overlays: Record<string, WorkspaceAlignmentOverlayRecord[]>;
}

export interface NodeBoardRollup {
  node_id: string;
  origin: NodeOrigin;
  input_taxon_origin: TaxonOrigin | null;
  epistemic_badge: string | null;
  proto_draft_count: number;
  proto_target_count: number;
  proto_status: BoardProtoStatus;
  forward_fit_pct: number | null;
  rule_count: number;
  quarantined_loan_count: number;
  unresolved_donor_count: number;
  semantic_shift_count: number;
  repair_count: number;
}

export interface WorkingBoard {
  rev: number;
  dataset_id: string;
  topology_ascii: string;
  polytomy_nodes: string[];
  node_rollups: NodeBoardRollup[];
  total_archived_clades: number;
  total_unresolved_donors: number;
  active_focus_node_ids: string[];
  focused_branch_rules: Record<string, string[]>;
  focused_open_borrowings_and_shifts: string[];
  focused_repairs_summary: string[];
  focused_open_diagnostics: string[];
  focused_archived_clade_tombstones: string[];
  reverted_history_notes: string[];
  overflow_hints: string[];
  board_token_estimate: number;
  context_tokens_used: number;
  context_ceiling_tokens: number;
  soft_compaction_watermark_tokens: number;
  hard_reserve_watermark_tokens: number;
  compaction_count: number;
}

export interface BoardDelta {
  from_rev: number;
  to_rev: number;
  trigger_tool: string;
  changed_fields: string[];
  added_node_ids: string[];
  removed_node_ids: string[];
  updated_edges: string[];
  active_focus_node_ids: string[];
  topology_changed: boolean;
  topology_ascii: string | null;
  summary: string;
}

export interface TaxonSpec {
  taxon_id: string;
  origin: TaxonOrigin;
  subsession_id?: string | null;
  member_leaf_ids?: string[];
  subsession_checkpoint_ref?: string | null;
  promoted_inventory?: string[];
}

export interface InputForm {
  form_id: string;
  taxon_id: string;
  concept_id: string;
  segments: string[];
  pos?: string | null;
  origin?: TaxonOrigin;
  candidate_rank?: number | null;
  confidence?: number | null;
  ambiguous_slots?: Record<number, string[]>;
  witness_role?: "primary_proto" | "relic_archaism" | null;
  witness_support_count?: number | null;
}

export interface ParadigmCellForm {
  cell_form_id: string;
  cell_id: string;
  is_citation: boolean;
  segments: string[];
}

export interface LexemeParadigm {
  variety_id: string;
  concept_id: string;
  citation_form_id: string | null;
  cells: ParadigmCellForm[];
}

export interface HumanInterventionMessage {
  intervention_id: string;
  timestamp_utc: string;
  source: "cli_live" | "web_ui" | "file_drop" | "ask_linguist";
  text: string;
  pause_after_delivery: boolean;
  delivered_at_rev: number | null;
}
