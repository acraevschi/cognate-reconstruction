/**
 * Exact TypeScript mirrors of cognate_reconstruction/ui/schemas.py (59 Pydantic v2 DTOs).
 */

import type {
  InputForm,
  LexemeParadigm,
  TaxonSpec,
  WorkingBoard,
  WorkspaceSnapshot,
} from "./workspace";

export type RunStatus =
  | "live"
  | "paused"
  | "waiting"
  | "finalized"
  | "stopped"
  | "crashed"
  | "legacy"
  | "unknown";

export type RunKind = "ui_launched" | "external" | "historical" | "legacy";
export type ProviderPreset = "unsloth-studio" | "lm-studio" | "openai" | "anthropic" | "gemini";
export type ThinkingState = "visible" | "opaque" | "none";
export type HierarchicalStage = "single" | "stage1" | "stage2" | "stage3" | "stitched";
export type InterventionSource = "cli_live" | "web_ui" | "file_drop" | "ask_linguist";
export type AskLinguistCategory =
  | "root_polarization_tie"
  | "crossing_dialect_continuum"
  | "ambiguous_orthography"
  | "semantic_shift_direction"
  | "contact_history";

export type DatasetKind =
  | "synthphylo_solver_input"
  | "cldf"
  | "wordlist_json"
  | "csv_table"
  | "converted_custom"
  | "paradigms_csv"
  | "directory";

export type DatasetSourceRoot = "datasets_dir" | "examples" | "synthphylo" | "uploaded";
export type TokenizationMode = "pre_segmented" | "lingpy_ipa";

/* Session Bootstrap & Health */
export interface HealthResponse {
  ok: boolean;
  version: string;
  auth_required: boolean;
}

export interface SessionInfoResponse {
  authenticated: boolean;
  runs_dir: string;
  datasets_dir: string | null;
  default_run_id: string | null;
  explicit_run_ids: string[];
}

/* Run Discovery, Liveness, Usage & Hierarchical Views */
export interface RunUsageSummary {
  provider_turn_count: number;
  input_tokens: number;
  cached_input_tokens: number;
  output_tokens: number;
  reasoning_output_tokens: number;
  total_tokens: number;
  cost_usd: number;
  elapsed_seconds: number;
  context_tokens_used: number;
  context_ceiling_tokens: number;
  soft_compaction_watermark_tokens: number;
  hard_reserve_watermark_tokens: number;
  compaction_count: number;
}

export interface RunLivenessInfo {
  status: RunStatus;
  pid: number | null;
  pid_alive: boolean;
  last_activity_utc: string | null;
  seconds_since_activity: number | null;
  has_ui_trace: boolean;
  has_checkpoint: boolean;
  has_workspace_events: boolean;
  has_request_journal: boolean;
  is_legacy_fixed_tree: boolean;
  inbox_path: string | null;
  inbox_size_bytes: number;
  checkpoint_inbox_offset: number;
  inbox_unacknowledged: boolean;
  active_turn_started_utc: string | null;
  active_model_id: string | null;
  last_error?: string | null;
  stderr_tail?: string | null;
  exit_code?: number | null;
  can_resume_checkpoint?: boolean;
}

export interface PendingAskLinguistDTO {
  event_id: number | null;
  timestamp_utc: string | null;
  stage: HierarchicalStage;
  subsession_id: string | null;
  question_category: AskLinguistCategory;
  rationale: string;
  what_was_checked_already: string;
  candidate_options: string[];
  question: string;
  calls_used: number;
  max_calls: number;
}

export interface QueuedInterventionDTO {
  intervention_id: string;
  timestamp_utc: string;
  source: InterventionSource;
  text: string;
  pause_after_delivery: boolean;
  subsession_id: string | null;
  status: "queued" | "delivered" | "cancelled";
  delivered_at_rev: number | null;
  delivered_at_turn: number | null;
}

export interface HierarchicalViewItem {
  stage: HierarchicalStage;
  subsession_id: string | null;
  clade_id: string | null;
  label: string;
  member_leaf_ids: string[];
  latest_rev: number;
  finalized: boolean;
  available: boolean;
}

export interface HierarchicalSummaryDTO {
  is_hierarchical: boolean;
  hierarchical_threshold: number;
  triage_partition: Record<string, unknown> | null;
  manifest: Record<string, unknown> | null;
  views: HierarchicalViewItem[];
  subsessions: HierarchicalViewItem[];
}

export interface RevisionMetaDTO {
  rev: number;
  trigger_tool: string;
  trigger_rationale: string;
  changed_fields: string[];
  is_focus_only: boolean;
  is_revert: boolean;
  reverted_to_rev: number | null;
  timestamp_utc: string | null;
  event_id: number | null;
}

export interface RunSummaryDTO {
  run_id: string;
  display_name: string;
  run_dir: string;
  dataset_id: string | null;
  model_id: string | null;
  kind: RunKind;
  is_external: boolean;
  read_only: boolean;
  steering_unlocked: boolean;
  status: RunStatus;
  latest_rev: number;
  hydrated_snapshot_rev: number | null;
  live_board_rev: number | null;
  turn_count: number;
  tool_call_count: number;
  taxon_count: number;
  concept_count: number;
  include_paradigms: boolean;
  is_hierarchical: boolean;
  has_pending_ask_linguist: boolean;
  created_utc: string | null;
  last_activity_utc: string | null;
  can_resume_checkpoint?: boolean;
  usage: RunUsageSummary;
}

export interface RunListResponse {
  runs: RunSummaryDTO[];
  runs_dir: string;
  explicit_runs: string[];
}

/* Telemetry, Stream Items & SSE Payloads */
export interface UIStreamItem {
  item_id: string;
  source: "workspace_event" | "ui_trace" | "fallback_checkpoint" | "request_journal";
  timestamp_utc: string;
  stage: HierarchicalStage;
  subsession_id: string | null;
  turn: number | null;
  rev: number;
  event_id: number | null;
  kind: string;
  tool_name: string | null;
  summary: string;
  payload_excerpt: Record<string, unknown>;
  board: WorkingBoard | null;
  /* model_turn fields */
  model_id: string | null;
  provider_id: string | null;
  finish_reason: string | null;
  duration_seconds: number | null;
  assistant_text: string | null;
  thinking_state: ThinkingState;
  thinking_text: string | null;
  thinking_tokens: number | null;
  thinking_preview: string | null;
  tool_calls: Record<string, unknown>[];
  usage: Record<string, unknown> | null;
  /* tool_detail fields */
  call_id: string | null;
  ok: boolean | null;
  arguments: Record<string, unknown> | null;
  result: unknown;
  error: Record<string, unknown> | null;
  truncated: boolean;
  original_bytes: number | null;
}

export interface SnapshotWatermarkDTO {
  rev: number;
  stage: HierarchicalStage;
  subsession_id: string | null;
  hydrated_up_to_offset: string;
  synthesized_rev0: boolean;
  latest_available_rev: number;
  live_board_rev: number;
}

export interface SnapshotResponse {
  snapshot: WorkspaceSnapshot;
  watermark: SnapshotWatermarkDTO;
  rev_meta: RevisionMetaDTO | null;
  available_revs: number[];
}

export interface CheckpointHydratedEventDTO {
  watermark: SnapshotWatermarkDTO;
  available_revs: number[];
  latest_rev: number;
  rev_meta: RevisionMetaDTO | null;
  fallback_items_count: number;
  liveness: RunLivenessInfo;
  latest_board?: WorkingBoard | null;
}

export interface WorkingBoardResponse {
  run_id: string;
  stage: HierarchicalStage;
  subsession_id: string | null;
  rev: number;
  source: "workspace_event" | "synthesized_checkpoint" | "none";
  board: WorkingBoard | null;
}

export interface LocalModelsResponse {
  ok: boolean;
  api_base: string;
  models: string[];
  loaded_models: string[];
  error: string | null;
}

export interface ProviderStatusItem {
  id: ProviderPreset;
  label: string;
  is_local: boolean;
  default_api_base: string;
  key_configured: boolean;
  key_env_hint: string;
  reachable: boolean | null;
}

export interface ProvidersStatusResponse {
  internet_available: boolean;
  checked_utc: string;
  providers: ProviderStatusItem[];
}

export interface ProviderModelsRequest {
  provider: ProviderPreset;
  api_base?: string | null;
  api_key?: string | null;
  include_all?: boolean;
}

export interface ProviderModelOption {
  id: string;
  label: string;
  loaded: boolean | null;
  recommended: boolean;
}

export interface ProviderModelsResponse {
  ok: boolean;
  provider: ProviderPreset;
  api_base: string;
  models: ProviderModelOption[];
  error: string | null;
}

export interface UsageUpdateEventDTO {
  usage: RunUsageSummary;
  turn_count: number;
  tool_call_count: number;
  active_turn_started_utc: string | null;
  active_model_id: string | null;
  last_request_event: string | null;
}

export interface HeartbeatEventDTO {
  timestamp_utc: string;
  cursor: string;
}

export interface RunHistoryResponse {
  run_id: string;
  stage: HierarchicalStage;
  subsession_id: string | null;
  items: UIStreamItem[];
  cursor: string;
  hydrated_from_fallback: boolean;
}

export interface WordlistResponse {
  dataset_id: string;
  taxa: TaxonSpec[];
  concept_ids: string[];
  forms: InputForm[];
  include_paradigms: boolean;
  paradigms: LexemeParadigm[];
}

export interface RunDetailResponse {
  run: RunSummaryDTO;
  liveness: RunLivenessInfo;
  hierarchical: HierarchicalSummaryDTO;
  pending_ask_linguist: PendingAskLinguistDTO | null;
  pending_ask_linguist_queue: PendingAskLinguistDTO[];
  queued_interventions: QueuedInterventionDTO[];
  delivered_interventions: QueuedInterventionDTO[];
  available_artifacts: string[];
  available_revs: number[];
  rev_metadata: RevisionMetaDTO[];
  substance_v2_audit: Record<string, unknown> | null;
  latest_board?: WorkingBoard | null;
}

/* Revision Diff DTOs */
export interface CladeTopologyDiffDTO {
  added_nodes: Record<string, unknown>[];
  removed_nodes: Record<string, unknown>[];
  moved_nodes: Record<string, unknown>[];
  children_changed: Record<string, unknown>[];
  rerooted: boolean;
}

export interface BranchRuleDiffItem {
  edge_key: string;
  added: Record<string, unknown>[];
  removed: Record<string, unknown>[];
  modified: Record<string, unknown>[];
  reordered: boolean;
  before_order: string[];
  after_order: string[];
}

export interface ProtoLexiconDiffItem {
  node_id: string;
  before_count: number;
  after_count: number;
  before_status: string | null;
  after_status: string | null;
  before_fit: number | null;
  after_fit: number | null;
  added_concepts: string[];
  removed_concepts: string[];
  changed_forms: Record<string, unknown>[];
}

export interface BorrowingDiffItem {
  form_id: string;
  borrowing_id: string;
  change: "added" | "removed" | "modified";
  before: Record<string, unknown> | null;
  after: Record<string, unknown> | null;
}

export interface RevisionDiffResponse {
  from_rev: number;
  to_rev: number;
  stage: HierarchicalStage;
  subsession_id: string | null;
  topology: CladeTopologyDiffDTO;
  branch_rules: BranchRuleDiffItem[];
  proto_lexicons: ProtoLexiconDiffItem[];
  borrowings: BorrowingDiffItem[];
  summary: string;
}

/* Run Creation, Steering & Lifecycle Controls */
export interface CreateRunRequest {
  dataset_path: string;
  run_name?: string | null;
  model: string;
  preset?: ProviderPreset | null;
  api_base?: string | null;
  api_key?: string | null;
  provider_config_path?: string | null;
  provider_options?: Record<string, unknown>;
  reasoning_effort?: string | null;
  reasoning_history?: "auto" | "keep" | "drop" | null;
  include_paradigms: boolean;
  paradigms_path?: string | null;
  enable_ask_linguist: boolean;
  max_ask_linguist_calls?: number;
  hierarchical_threshold: number;
  max_turns?: number | null;
  max_tool_calls?: number | null;
  max_cost_usd?: number | null;
  max_run_seconds?: number | null;
  selected_taxa?: string[] | null;
  selected_concepts?: string[] | null;
  partial_priors?: Record<string, unknown> | null;
  initial_prior_text?: string | null;
}

export interface CreateRunResponse {
  run_id: string;
  run_dir: string;
  pid: number;
  command_preview: string[];
  status: RunStatus;
}

export interface ResumeCheckpointRequest {
  api_key?: string | null;
  resume_max_turns?: number | null;
  resume_max_tool_calls?: number | null;
}

export interface ResumeCheckpointResponse {
  run_id: string;
  run_dir: string;
  pid: number;
  resumed_from_rev: number;
  command_preview: string[];
  status: RunStatus;
}

export interface UnlockSteeringRequest {
  acknowledged_blind_warning: boolean;
}

export interface UnlockSteeringResponse {
  run_id: string;
  steering_unlocked: boolean;
  read_only: boolean;
  inbox_path: string;
  warning: string;
}

export interface EnqueueInterventionRequest {
  text: string;
  pause_after_delivery?: boolean;
  subsession_id?: string | null;
  resume_if_paused?: boolean;
}

export interface EditInterventionRequest {
  text: string;
  pause_after_delivery?: boolean | null;
  subsession_id?: string | null;
}

export interface InterventionActionResponse {
  ok: boolean;
  intervention: QueuedInterventionDTO | null;
  inbox_size_bytes: number;
  warning: string | null;
}

export interface AskLinguistAnswerRequest {
  text: string;
  selected_option_index?: number | null;
  subsession_id?: string | null;
}

export interface FocusShiftRequest {
  node_ids: string[];
  subsession_id?: string | null;
}

export interface LifecycleControlRequest {
  subsession_id?: string | null;
  force?: boolean;
}

export interface LifecycleControlResponse {
  ok: boolean;
  action: "pause" | "resume" | "stop" | "focus_shift" | "ask_linguist_answer";
  run_id: string;
  inbox_size_bytes: number;
  warning: string | null;
  status?: RunStatus | null;
  pid_terminated?: boolean;
}

/* Dataset Picker, Upload, Paradigms & Custom Format Converter v1 */
export interface LocalDatasetEntryDTO {
  id: string;
  name: string;
  path: string;
  kind: DatasetKind;
  source_root: DatasetSourceRoot;
  has_paradigms: boolean;
  taxon_count_hint: number | null;
  concept_count_hint: number | null;
}

export interface LocalDatasetsResponse {
  datasets: LocalDatasetEntryDTO[];
  roots: string[];
}

export interface DatasetInspectRequest {
  dataset_path: string;
  include_paradigms?: boolean;
  paradigms_path?: string | null;
  selected_taxa?: string[] | null;
  selected_concepts?: string[] | null;
  top_k_concepts?: number | null;
  hierarchical_threshold?: number;
}

export interface DatasetVarietyStatDTO {
  taxon_id: string;
  name: string | null;
  glottocode?: string | null;
  is_historical?: boolean;
  looks_like_proto?: boolean;
  form_count: number;
  concept_count: number;
}

export interface DatasetConceptStatDTO {
  concept_id: string;
  gloss: string | null;
  taxon_coverage: number;
  form_count: number;
}

export interface DatasetPreviewRowDTO {
  concept_id: string;
  forms_by_taxon: Record<string, string[]>;
  segments_by_taxon: Record<string, string[][]>;
}

export interface DatasetInspectResponse {
  valid: boolean;
  dataset_id: string;
  dataset_path: string;
  kind: DatasetKind;
  taxon_count: number;
  concept_count: number;
  form_count: number;
  paradigm_count: number;
  has_paradigms_available: boolean;
  include_paradigms: boolean;
  is_synthphylo_blind_bundle: boolean;
  zero_leakage_verified: boolean;
  hierarchical_recommended: boolean;
  large_taxa_warning: boolean;
  needs_concept_subsetting: boolean;
  needs_taxon_selection?: boolean;
  total_forms_estimate?: number | null;
  info_message?: string | null;
  total_available_taxa: number;
  total_available_concepts: number;
  auto_excluded_proto_taxa?: string[];
  varieties: DatasetVarietyStatDTO[];
  top_shared_concepts: DatasetConceptStatDTO[];
  preview_taxa: string[];
  preview_rows: DatasetPreviewRowDTO[];
  warnings: string[];
  errors: string[];
}

export interface DatasetUploadResponse {
  upload_id: string;
  staged_path: string;
  kind: DatasetKind;
  files: string[];
  paradigms_path: string | null;
  inspect: DatasetInspectResponse | null;
  warnings: string[];
  errors: string[];
}

export interface CustomColumnMapping {
  taxon_col: string | null;
  concept_col: string | null;
  form_col: string | null;
  form_id_col: string | null;
  pos_col: string | null;
}

export interface CustomConvertPreviewRequest {
  staged_path?: string | null;
  raw_content?: string | null;
  filename?: string;
  dataset_id?: string | null;
  delimiter?: string | null;
  column_mapping?: CustomColumnMapping | null;
  tokenization_mode?: TokenizationMode;
  include_paradigms?: boolean;
  paradigms_path?: string | null;
  save_converted?: boolean;
  hierarchical_threshold?: number;
}

export interface ConvertedFormSampleDTO {
  form_id: string;
  taxon_id: string;
  concept_id: string;
  raw_value: string;
  segments: string[];
  pos: string | null;
}

export interface CustomConvertPreviewResponse {
  staged_source_path: string | null;
  converted_dataset_path: string | null;
  detected_columns: string[];
  suggested_mapping: CustomColumnMapping;
  raw_preview_rows: Record<string, unknown>[];
  converted_sample_forms: ConvertedFormSampleDTO[];
  valid: boolean;
  inspect: DatasetInspectResponse | null;
  warnings: string[];
  errors: string[];
}
