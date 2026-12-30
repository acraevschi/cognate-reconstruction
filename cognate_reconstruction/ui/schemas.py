"""Strict Pydantic wire DTOs for the Cognate Reconstruction Agent UI backend.

This module is the single source of truth for REST responses, request payloads,
composite-offset SSE events, and ``ui_trace.jsonl`` telemetry records shared
between the FastAPI backend and the React/TypeScript frontend.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class UIModel(BaseModel):
    """Base DTO for UI wire contracts (strict schema, JSON-friendly)."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Shared Literal Enums
# ---------------------------------------------------------------------------

RunStatus = Literal[
    "live",
    "paused",
    "waiting",
    "finalized",
    "stopped",
    "crashed",
    "legacy",
    "unknown",
]
RunKind = Literal["ui_launched", "external", "historical", "legacy"]
ThinkingState = Literal["visible", "opaque", "none"]
HierarchicalStage = Literal["single", "stage1", "stage2", "stage3", "stitched"]
InterventionSource = Literal["cli_live", "web_ui", "file_drop", "ask_linguist"]
AskLinguistCategory = Literal[
    "root_polarization_tie",
    "crossing_dialect_continuum",
    "ambiguous_orthography",
    "semantic_shift_direction",
    "contact_history",
]
DatasetKind = Literal[
    "synthphylo_solver_input",
    "cldf",
    "wordlist_json",
    "csv_table",
    "converted_custom",
    "paradigms_csv",
    "directory",
]
DatasetSourceRoot = Literal["datasets_dir", "examples", "synthphylo", "uploaded"]
TokenizationMode = Literal["pre_segmented", "lingpy_ipa"]
ProviderPreset = Literal[
    "unsloth-studio", "lm-studio", "openai", "anthropic", "gemini"
]


# ---------------------------------------------------------------------------
# Session Bootstrap & Health DTOs
# ---------------------------------------------------------------------------


class HealthResponse(UIModel):
    ok: bool = True
    version: str = "0.2.0"
    auth_required: bool = True


class SessionInfoResponse(UIModel):
    authenticated: bool = True
    runs_dir: str
    datasets_dir: str | None = None
    default_run_id: str | None = None
    explicit_run_ids: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Run Discovery, Liveness, Usage & Hierarchical Views
# ---------------------------------------------------------------------------


class RunUsageSummary(UIModel):
    provider_turn_count: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    elapsed_seconds: float = 0.0
    context_tokens_used: int = 0
    context_ceiling_tokens: int = 400_000
    soft_compaction_watermark_tokens: int = 330_000
    hard_reserve_watermark_tokens: int = 388_000
    compaction_count: int = 0


class RunLivenessInfo(UIModel):
    status: RunStatus
    pid: int | None = None
    pid_alive: bool = False
    last_activity_utc: str | None = None
    seconds_since_activity: float | None = None
    has_ui_trace: bool = False
    has_checkpoint: bool = False
    has_workspace_events: bool = False
    has_request_journal: bool = False
    is_legacy_fixed_tree: bool = False
    inbox_path: str | None = None
    inbox_size_bytes: int = 0
    checkpoint_inbox_offset: int = 0
    inbox_unacknowledged: bool = False
    active_turn_started_utc: str | None = None
    active_model_id: str | None = None
    last_error: str | None = None
    stderr_tail: str | None = None
    exit_code: int | None = None
    can_resume_checkpoint: bool = False


class PendingAskLinguistDTO(UIModel):
    event_id: int | None = None
    timestamp_utc: str | None = None
    stage: HierarchicalStage = "single"
    subsession_id: str | None = None
    question_category: AskLinguistCategory
    rationale: str
    what_was_checked_already: str
    candidate_options: list[str] = Field(default_factory=list)
    question: str
    calls_used: int = 0
    max_calls: int = 3


class QueuedInterventionDTO(UIModel):
    intervention_id: str
    timestamp_utc: str
    source: InterventionSource = "web_ui"
    text: str
    pause_after_delivery: bool = False
    subsession_id: str | None = None
    status: Literal["queued", "delivered", "cancelled"] = "queued"
    delivered_at_rev: int | None = None
    delivered_at_turn: int | None = None


class HierarchicalViewItem(UIModel):
    stage: HierarchicalStage
    subsession_id: str | None = None
    clade_id: str | None = None
    label: str
    member_leaf_ids: list[str] = Field(default_factory=list)
    latest_rev: int = 0
    finalized: bool = False
    available: bool = True


class HierarchicalSummaryDTO(UIModel):
    is_hierarchical: bool = False
    hierarchical_threshold: int = 15
    triage_partition: dict[str, Any] | None = None
    manifest: dict[str, Any] | None = None
    views: list[HierarchicalViewItem] = Field(default_factory=list)
    subsessions: list[HierarchicalViewItem] = Field(default_factory=list)


class RevisionMetaDTO(UIModel):
    rev: int
    trigger_tool: str
    trigger_rationale: str = ""
    changed_fields: list[str] = Field(default_factory=list)
    is_focus_only: bool = False
    is_revert: bool = False
    reverted_to_rev: int | None = None
    timestamp_utc: str | None = None
    event_id: int | None = None


class RunSummaryDTO(UIModel):
    run_id: str
    display_name: str
    run_dir: str
    dataset_id: str | None = None
    model_id: str | None = None
    kind: RunKind
    is_external: bool
    read_only: bool
    steering_unlocked: bool = False
    status: RunStatus
    latest_rev: int = 0
    hydrated_snapshot_rev: int | None = None
    live_board_rev: int | None = None
    turn_count: int = 0
    tool_call_count: int = 0
    taxon_count: int = 0
    concept_count: int = 0
    include_paradigms: bool = False
    is_hierarchical: bool = False
    has_pending_ask_linguist: bool = False
    created_utc: str | None = None
    last_activity_utc: str | None = None
    can_resume_checkpoint: bool = False
    usage: RunUsageSummary = Field(default_factory=RunUsageSummary)


class RunListResponse(UIModel):
    runs: list[RunSummaryDTO] = Field(default_factory=list)
    runs_dir: str
    explicit_runs: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Telemetry, Stream Items & Composite-Cursor SSE Payloads
# ---------------------------------------------------------------------------


class UITraceRecord(UIModel):
    """Schema persisted per line in ``ui_trace.jsonl`` (opt-in via ``--ui-trace``)."""

    trace_id: int = Field(ge=1)
    timestamp_utc: str
    stage: HierarchicalStage = "single"
    subsession_id: str | None = None
    turn: int = Field(default=0, ge=0)
    rev: int = Field(default=0, ge=0)
    kind: Literal["model_turn", "tool_detail"]
    # model_turn fields
    model_id: str | None = None
    provider_id: str | None = None
    finish_reason: str | None = None
    duration_seconds: float | None = None
    assistant_text: str | None = None
    thinking_state: ThinkingState = "none"
    thinking_text: str | None = None
    thinking_tokens: int | None = None
    thinking_preview: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, Any] | None = None
    # tool_detail fields
    call_id: str | None = None
    tool_name: str | None = None
    ok: bool | None = None
    arguments: dict[str, Any] | None = None
    result: Any = None
    error: dict[str, Any] | None = None
    truncated: bool = False
    original_bytes: int | None = None


class UIStreamItem(UIModel):
    """Canonical event/turn item rendered in the Left Agent Stream and emitted via SSE."""

    item_id: str
    source: Literal[
        "workspace_event", "ui_trace", "fallback_checkpoint", "request_journal"
    ]
    timestamp_utc: str
    stage: HierarchicalStage = "single"
    subsession_id: str | None = None
    turn: int | None = None
    rev: int = 0
    event_id: int | None = None
    kind: str
    tool_name: str | None = None
    summary: str = ""
    payload_excerpt: dict[str, Any] = Field(default_factory=dict)
    board: dict[str, Any] | None = None
    # model_turn fields
    model_id: str | None = None
    provider_id: str | None = None
    finish_reason: str | None = None
    duration_seconds: float | None = None
    assistant_text: str | None = None
    thinking_state: ThinkingState = "none"
    thinking_text: str | None = None
    thinking_tokens: int | None = None
    thinking_preview: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, Any] | None = None
    # tool_detail fields
    call_id: str | None = None
    ok: bool | None = None
    arguments: dict[str, Any] | None = None
    result: Any = None
    error: dict[str, Any] | None = None
    truncated: bool = False
    original_bytes: int | None = None


class SnapshotWatermarkDTO(UIModel):
    rev: int
    stage: HierarchicalStage = "single"
    subsession_id: str | None = None
    hydrated_up_to_offset: str
    synthesized_rev0: bool = False
    latest_available_rev: int = 0
    live_board_rev: int = 0


class SnapshotResponse(UIModel):
    """Exact ``WorkspaceSnapshot`` JSON + consistency watermark."""

    snapshot: dict[str, Any]
    watermark: SnapshotWatermarkDTO
    rev_meta: RevisionMetaDTO | None = None
    available_revs: list[int] = Field(default_factory=list)


class CheckpointHydratedEventDTO(UIModel):
    watermark: SnapshotWatermarkDTO
    available_revs: list[int] = Field(default_factory=list)
    latest_rev: int = 0
    rev_meta: RevisionMetaDTO | None = None
    fallback_items_count: int = 0
    liveness: RunLivenessInfo
    latest_board: dict[str, Any] | None = None


class WorkingBoardResponse(UIModel):
    run_id: str
    stage: HierarchicalStage = "single"
    subsession_id: str | None = None
    rev: int = 0
    source: Literal["workspace_event", "synthesized_checkpoint", "none"] = "none"
    board: dict[str, Any] | None = None


class UsageUpdateEventDTO(UIModel):
    usage: RunUsageSummary
    turn_count: int = 0
    tool_call_count: int = 0
    active_turn_started_utc: str | None = None
    active_model_id: str | None = None
    last_error: str | None = None
    stderr_tail: str | None = None
    exit_code: int | None = None
    last_request_event: str | None = None


class HeartbeatEventDTO(UIModel):
    timestamp_utc: str
    cursor: str


class RunHistoryResponse(UIModel):
    run_id: str
    stage: HierarchicalStage = "single"
    subsession_id: str | None = None
    items: list[UIStreamItem] = Field(default_factory=list)
    cursor: str = ""
    hydrated_from_fallback: bool = False


class WordlistResponse(UIModel):
    dataset_id: str
    taxa: list[dict[str, Any]] = Field(default_factory=list)
    concept_ids: list[str] = Field(default_factory=list)
    forms: list[dict[str, Any]] = Field(default_factory=list)
    include_paradigms: bool = False
    paradigms: list[dict[str, Any]] = Field(default_factory=list)


class RunDetailResponse(UIModel):
    run: RunSummaryDTO
    liveness: RunLivenessInfo
    hierarchical: HierarchicalSummaryDTO = Field(default_factory=HierarchicalSummaryDTO)
    pending_ask_linguist: PendingAskLinguistDTO | None = None
    pending_ask_linguist_queue: list[PendingAskLinguistDTO] = Field(
        default_factory=list
    )
    queued_interventions: list[QueuedInterventionDTO] = Field(default_factory=list)
    delivered_interventions: list[QueuedInterventionDTO] = Field(default_factory=list)
    available_artifacts: list[str] = Field(default_factory=list)
    available_revs: list[int] = Field(default_factory=list)
    rev_metadata: list[RevisionMetaDTO] = Field(default_factory=list)
    substance_v2_audit: dict[str, Any] | None = None
    latest_board: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Revision A vs Revision B Diff DTOs
# ---------------------------------------------------------------------------


class CladeTopologyDiffDTO(UIModel):
    added_nodes: list[dict[str, Any]] = Field(default_factory=list)
    removed_nodes: list[dict[str, Any]] = Field(default_factory=list)
    moved_nodes: list[dict[str, Any]] = Field(default_factory=list)
    children_changed: list[dict[str, Any]] = Field(default_factory=list)
    rerooted: bool = False


class BranchRuleDiffItem(UIModel):
    edge_key: str
    added: list[dict[str, Any]] = Field(default_factory=list)
    removed: list[dict[str, Any]] = Field(default_factory=list)
    modified: list[dict[str, Any]] = Field(default_factory=list)
    reordered: bool = False
    before_order: list[str] = Field(default_factory=list)
    after_order: list[str] = Field(default_factory=list)


class ProtoLexiconDiffItem(UIModel):
    node_id: str
    before_count: int = 0
    after_count: int = 0
    before_status: str | None = None
    after_status: str | None = None
    before_fit: float | None = None
    after_fit: float | None = None
    added_concepts: list[str] = Field(default_factory=list)
    removed_concepts: list[str] = Field(default_factory=list)
    changed_forms: list[dict[str, Any]] = Field(default_factory=list)


class BorrowingDiffItem(UIModel):
    form_id: str
    borrowing_id: str
    change: Literal["added", "removed", "modified"]
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None


class RevisionDiffResponse(UIModel):
    from_rev: int
    to_rev: int
    stage: HierarchicalStage = "single"
    subsession_id: str | None = None
    topology: CladeTopologyDiffDTO = Field(default_factory=CladeTopologyDiffDTO)
    branch_rules: list[BranchRuleDiffItem] = Field(default_factory=list)
    proto_lexicons: list[ProtoLexiconDiffItem] = Field(default_factory=list)
    borrowings: list[BorrowingDiffItem] = Field(default_factory=list)
    summary: str = ""


# ---------------------------------------------------------------------------
# Run Creation, Steering & Lifecycle Control DTOs
# ---------------------------------------------------------------------------


class CreateRunRequest(UIModel):
    dataset_path: str = Field(min_length=1)
    run_name: str | None = None
    model: str = Field(min_length=1)
    preset: ProviderPreset | None = None
    api_base: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    provider_config_path: str | None = None
    provider_options: dict[str, Any] = Field(default_factory=dict)
    reasoning_effort: str | None = None
    reasoning_history: Literal["auto", "keep", "drop"] | None = None
    include_paradigms: bool = False
    paradigms_path: str | None = None
    enable_ask_linguist: bool = True
    max_ask_linguist_calls: int = Field(default=3, ge=1, le=20)
    hierarchical_threshold: int = Field(default=15, ge=3, le=100)
    max_turns: int | None = Field(default=120, ge=0)
    max_tool_calls: int | None = Field(default=320, ge=0)
    max_cost_usd: float | None = Field(default=None, gt=0.0)
    max_run_seconds: float | None = Field(default=None, gt=0.0)
    selected_taxa: list[str] | None = None
    selected_concepts: list[str] | None = None
    partial_priors: dict[str, Any] | None = None
    initial_prior_text: str | None = None


class ProviderStatusItem(UIModel):
    id: ProviderPreset
    label: str
    is_local: bool
    default_api_base: str
    key_configured: bool
    key_env_hint: str
    reachable: bool | None = None


class ProvidersStatusResponse(UIModel):
    internet_available: bool
    checked_utc: str
    providers: list[ProviderStatusItem] = Field(default_factory=list)


class ProviderModelsRequest(UIModel):
    provider: ProviderPreset
    api_base: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    include_all: bool = False


class ProviderModelOption(UIModel):
    id: str
    label: str
    loaded: bool | None = None
    recommended: bool = False


class ProviderModelsResponse(UIModel):
    ok: bool
    provider: ProviderPreset
    api_base: str
    models: list[ProviderModelOption] = Field(default_factory=list)
    error: str | None = None


class LocalModelsResponse(UIModel):
    ok: bool
    api_base: str
    models: list[str] = Field(default_factory=list)
    loaded_models: list[str] = Field(default_factory=list)
    error: str | None = None


class CreateRunResponse(UIModel):
    run_id: str
    run_dir: str
    pid: int
    command_preview: list[str] = Field(default_factory=list)
    status: RunStatus = "live"


class ResumeCheckpointRequest(UIModel):
    api_key: str | None = Field(default=None, repr=False)
    resume_max_turns: int | None = Field(default=None, ge=1)
    resume_max_tool_calls: int | None = Field(default=None, ge=1)


class ResumeCheckpointResponse(UIModel):
    run_id: str
    run_dir: str
    pid: int
    resumed_from_rev: int
    command_preview: list[str] = Field(default_factory=list)
    status: RunStatus = "live"


class UnlockSteeringRequest(UIModel):
    acknowledged_blind_warning: bool = True


class UnlockSteeringResponse(UIModel):
    run_id: str
    steering_unlocked: bool
    read_only: bool
    inbox_path: str
    warning: str


class EnqueueInterventionRequest(UIModel):
    text: str = Field(min_length=1)
    pause_after_delivery: bool = False
    subsession_id: str | None = None
    resume_if_paused: bool = False


class EditInterventionRequest(UIModel):
    text: str = Field(min_length=1)
    pause_after_delivery: bool | None = None
    subsession_id: str | None = None


class InterventionActionResponse(UIModel):
    ok: bool = True
    intervention: QueuedInterventionDTO | None = None
    inbox_size_bytes: int = 0
    warning: str | None = None


class AskLinguistAnswerRequest(UIModel):
    text: str = Field(min_length=1)
    selected_option_index: int | None = Field(default=None, ge=0)
    subsession_id: str | None = None


class FocusShiftRequest(UIModel):
    node_ids: list[str] = Field(min_length=1, max_length=4)
    subsession_id: str | None = None


class LifecycleControlRequest(UIModel):
    subsession_id: str | None = None
    force: bool = False


class LifecycleControlResponse(UIModel):
    ok: bool = True
    action: Literal[
        "pause", "resume", "stop", "focus_shift", "ask_linguist_answer"
    ]
    run_id: str
    inbox_size_bytes: int = 0
    warning: str | None = None
    status: RunStatus | None = None
    pid_terminated: bool = False


# ---------------------------------------------------------------------------
# Dataset Picker, Upload, Paradigms & Custom Format Converter v1 DTOs
# ---------------------------------------------------------------------------


class LocalDatasetEntryDTO(UIModel):
    id: str
    name: str
    path: str
    kind: DatasetKind
    source_root: DatasetSourceRoot
    has_paradigms: bool = False
    taxon_count_hint: int | None = None
    concept_count_hint: int | None = None


class LocalDatasetsResponse(UIModel):
    datasets: list[LocalDatasetEntryDTO] = Field(default_factory=list)
    roots: list[str] = Field(default_factory=list)


class DatasetInspectRequest(UIModel):
    dataset_path: str = Field(min_length=1)
    include_paradigms: bool = False
    paradigms_path: str | None = None
    selected_taxa: list[str] | None = None
    selected_concepts: list[str] | None = None
    top_k_concepts: int | None = Field(default=None, ge=10, le=300)
    hierarchical_threshold: int = Field(default=15, ge=3, le=100)


class DatasetVarietyStatDTO(UIModel):
    taxon_id: str
    name: str | None = None
    glottocode: str | None = None
    form_count: int = 0
    concept_count: int = 0
    is_historical: bool = False
    looks_like_proto: bool = False


class DatasetConceptStatDTO(UIModel):
    concept_id: str
    gloss: str | None = None
    taxon_coverage: int = 0
    form_count: int = 0


class DatasetPreviewRowDTO(UIModel):
    concept_id: str
    forms_by_taxon: dict[str, list[str]] = Field(default_factory=dict)
    segments_by_taxon: dict[str, list[list[str]]] = Field(default_factory=dict)


class DatasetInspectResponse(UIModel):
    valid: bool
    dataset_id: str
    dataset_path: str
    kind: DatasetKind
    taxon_count: int = 0
    concept_count: int = 0
    form_count: int = 0
    paradigm_count: int = 0
    has_paradigms_available: bool = False
    include_paradigms: bool = False
    is_synthphylo_blind_bundle: bool = False
    zero_leakage_verified: bool = False
    hierarchical_recommended: bool = False
    large_taxa_warning: bool = False
    needs_concept_subsetting: bool = False
    needs_taxon_selection: bool = False
    total_forms_estimate: int | None = None
    info_message: str | None = None
    total_available_taxa: int = 0
    total_available_concepts: int = 0
    varieties: list[DatasetVarietyStatDTO] = Field(default_factory=list)
    auto_excluded_proto_taxa: list[str] = Field(default_factory=list)
    top_shared_concepts: list[DatasetConceptStatDTO] = Field(default_factory=list)
    preview_taxa: list[str] = Field(default_factory=list)
    preview_rows: list[DatasetPreviewRowDTO] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class DatasetUploadResponse(UIModel):
    upload_id: str
    staged_path: str
    kind: DatasetKind
    files: list[str] = Field(default_factory=list)
    paradigms_path: str | None = None
    inspect: DatasetInspectResponse | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class CustomColumnMapping(UIModel):
    taxon_col: str | None = None
    concept_col: str | None = None
    form_col: str | None = None
    form_id_col: str | None = None
    pos_col: str | None = None


class CustomConvertPreviewRequest(UIModel):
    staged_path: str | None = None
    raw_content: str | None = None
    filename: str = "custom_wordlist.csv"
    dataset_id: str | None = None
    delimiter: str | None = None
    column_mapping: CustomColumnMapping | None = None
    tokenization_mode: TokenizationMode = "lingpy_ipa"
    include_paradigms: bool = False
    paradigms_path: str | None = None
    save_converted: bool = True
    hierarchical_threshold: int = Field(default=15, ge=3, le=100)


class ConvertedFormSampleDTO(UIModel):
    form_id: str
    taxon_id: str
    concept_id: str
    raw_value: str
    segments: list[str] = Field(default_factory=list)
    pos: str | None = None


class CustomConvertPreviewResponse(UIModel):
    staged_source_path: str | None = None
    converted_dataset_path: str | None = None
    detected_columns: list[str] = Field(default_factory=list)
    suggested_mapping: CustomColumnMapping = Field(default_factory=CustomColumnMapping)
    raw_preview_rows: list[dict[str, Any]] = Field(default_factory=list)
    converted_sample_forms: list[ConvertedFormSampleDTO] = Field(default_factory=list)
    valid: bool = False
    inspect: DatasetInspectResponse | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


__all__ = [
    "AskLinguistAnswerRequest",
    "AskLinguistCategory",
    "BorrowingDiffItem",
    "BranchRuleDiffItem",
    "CheckpointHydratedEventDTO",
    "CladeTopologyDiffDTO",
    "ConvertedFormSampleDTO",
    "CreateRunRequest",
    "CreateRunResponse",
    "CustomColumnMapping",
    "CustomConvertPreviewRequest",
    "CustomConvertPreviewResponse",
    "DatasetConceptStatDTO",
    "DatasetInspectRequest",
    "DatasetInspectResponse",
    "DatasetKind",
    "DatasetPreviewRowDTO",
    "DatasetSourceRoot",
    "DatasetUploadResponse",
    "DatasetVarietyStatDTO",
    "EditInterventionRequest",
    "EnqueueInterventionRequest",
    "FocusShiftRequest",
    "HealthResponse",
    "HeartbeatEventDTO",
    "HierarchicalStage",
    "HierarchicalSummaryDTO",
    "HierarchicalViewItem",
    "InterventionActionResponse",
    "InterventionSource",
    "LifecycleControlRequest",
    "LifecycleControlResponse",
    "LocalDatasetEntryDTO",
    "LocalDatasetsResponse",
    "LocalModelsResponse",
    "PendingAskLinguistDTO",
    "ProtoLexiconDiffItem",
    "ProviderModelOption",
    "ProviderModelsRequest",
    "ProviderModelsResponse",
    "ProviderPreset",
    "ProviderStatusItem",
    "ProvidersStatusResponse",
    "QueuedInterventionDTO",
    "ResumeCheckpointRequest",
    "ResumeCheckpointResponse",
    "RevisionDiffResponse",
    "RevisionMetaDTO",
    "RunDetailResponse",
    "RunHistoryResponse",
    "RunKind",
    "RunListResponse",
    "RunLivenessInfo",
    "RunStatus",
    "RunSummaryDTO",
    "RunUsageSummary",
    "SessionInfoResponse",
    "SnapshotResponse",
    "SnapshotWatermarkDTO",
    "ThinkingState",
    "TokenizationMode",
    "UIModel",
    "UIStreamItem",
    "UITraceRecord",
    "UnlockSteeringRequest",
    "UnlockSteeringResponse",
    "UsageUpdateEventDTO",
    "WordlistResponse",
    "WorkingBoardResponse",
]
