"""Schemas for FamilyWorkspace state, snapshots, Two-Tier WorkingBoard, and workspace events.

All models inherit from ``WorkbenchModel`` (``strict=True, extra="forbid", frozen=True``).
``TreeNodeState`` deliberately contains NO ``branch_length`` field: relative chronology
lives purely in ordered per-branch rule cascades (``branch_rules``).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from cognate_reconstruction.alignment.short_ids import (
    is_archived_clade_id,
    is_borrowing_id,
    is_branch_rule_id,
    is_cognate_cluster_id,
    is_morpheme_pattern_id,
    is_orthography_emendation_id,
    is_promoted_revision_id,
    is_semantic_shift_id,
)
from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel
from cognate_reconstruction.schemas.rules import AnomalyReport
from cognate_reconstruction.schemas.wordlist_input import TaxonOrigin

NodeOrigin = Literal["initial_polytomy", "agent_proposed", "human_steered"]
ProtoLexiconStatus = Literal["draft", "verified", "needs_revision", "finalized"]
BoardProtoStatus = Literal[
    "leaf", "unstarted", "draft", "verified", "needs_revision", "finalized"
]
ForwardRuleOperationName = Literal[
    "substitute",
    "delete",
    "epenthesis",
    "coalesce",
    "split",
    "metathesis",
    "compensatory_lengthening",
    "vowel_harmony",
    "tonogenesis_coda",
    "registrogenesis_onset",
]
ProsodicTierName = Literal[
    "segmental", "vowel", "consonant", "tone", "syllable", "register"
]
LedgerKind = Literal[
    "branch_rules",
    "borrowings",
    "semantic_shifts",
    "morpheme_patterns",
    "orthography_emendations",
    "promoted_proto_revisions",
    "archived_clades",
    "cognate_clusters",
    "reverted_history_notes",
]

MAX_WORKING_BOARD_TOKENS = 3_500


class TreeNodeState(WorkbenchModel):
    """Internal topology-only workspace node (NO branch_length field)."""

    node_id: NonEmptyStr
    rationale: str = ""
    parent_id: NonEmptyStr | None = None
    children: tuple[NonEmptyStr, ...] = ()
    is_leaf: bool
    defining_rule_ids: tuple[NonEmptyStr, ...] = ()
    created_at_rev: int = Field(default=0, ge=0)
    origin: NodeOrigin = "initial_polytomy"

    @model_validator(mode="after")
    def _validate_topology_node(self) -> TreeNodeState:
        if self.node_id == "Root":
            if self.parent_id is not None:
                raise ValueError("Root node must have parent_id=None")
            if self.is_leaf:
                raise ValueError("Root node cannot be a leaf")
        else:
            if self.parent_id is None:
                raise ValueError(f"Non-Root node {self.node_id!r} must have parent_id")
        if self.is_leaf:
            if self.children:
                raise ValueError(f"Leaf node {self.node_id!r} must not have children")
        else:
            if len(self.children) < 2:
                raise ValueError(
                    f"Internal node {self.node_id!r} must have >= 2 children, got {len(self.children)}"
                )
            if len(set(self.children)) != len(self.children):
                raise ValueError(
                    f"Internal node {self.node_id!r} has duplicate children: {self.children}"
                )
        for rule_id in self.defining_rule_ids:
            if not is_branch_rule_id(rule_id):
                raise ValueError(
                    f"Invalid defining rule_id {rule_id!r} on node {self.node_id!r}"
                )
        return self


class OrderedSoundRule(WorkbenchModel):
    """Ordered diachronic sound rule on a directed tree branch (relative chronology)."""

    rule_id: NonEmptyStr
    operation: ForwardRuleOperationName = "substitute"
    dsl: NonEmptyStr
    tier: ProsodicTierName = "segmental"
    rationale: str = ""
    notes: str = ""
    status: Literal["active", "needs_reorientation"] = "active"
    created_at_rev: int = Field(default=0, ge=0)

    @field_validator("rule_id", mode="after")
    @classmethod
    def _validate_rule_id(cls, value: str) -> str:
        if not is_branch_rule_id(value):
            raise ValueError(
                f"Invalid branch rule_id {value!r}; must match ^[A-Za-z][A-Za-z0-9_]{{0,11}}$"
            )
        return value


class CognateClusterState(WorkbenchModel):
    """Editable cognate cluster persisted in FamilyWorkspace (compact ``cg*`` ID)."""

    cluster_id: NonEmptyStr
    concept_id: NonEmptyStr
    form_ids: tuple[NonEmptyStr, ...] = Field(min_length=1)
    origin: Literal["bootstrap", "agent_edited", "human_steered", "semantic_shift"] = (
        "bootstrap"
    )
    rationale: str = ""
    updated_at_rev: int = Field(default=0, ge=0)

    @field_validator("cluster_id", mode="after")
    @classmethod
    def _validate_cluster_id(cls, value: str) -> str:
        if not is_cognate_cluster_id(value):
            raise ValueError(f"Cognate cluster ID must match cg<N>, got {value!r}")
        return value


class BorrowingAnnotation(WorkbenchModel):
    """Incremental borrowing quarantine record persisted in FamilyWorkspace (compact ``b*`` ID)."""

    borrowing_id: NonEmptyStr
    form_id: NonEmptyStr
    taxon_id: NonEmptyStr
    concept_id: NonEmptyStr
    status: Literal["borrowed", "suspect", "inherited"] = "borrowed"
    donor: NonEmptyStr = "?"
    recipient_node_id: NonEmptyStr | None = None
    after_rule: NonEmptyStr | None = None
    before_rule: NonEmptyStr | None = None
    stratum_label: str | None = None
    rationale: NonEmptyStr
    created_at_rev: int = Field(default=0, ge=0)
    updated_at_rev: int = Field(default=0, ge=0)

    @field_validator("borrowing_id", mode="after")
    @classmethod
    def _validate_borrowing_id(cls, value: str) -> str:
        if not is_borrowing_id(value):
            raise ValueError(f"Borrowing ID must match b<N>, got {value!r}")
        return value


class SemanticShiftLink(WorkbenchModel):
    """Cross-concept semantic shift link persisted in FamilyWorkspace (compact ``s*`` ID)."""

    shift_id: NonEmptyStr
    source_concept_id: NonEmptyStr
    target_concept_id: NonEmptyStr
    linked_form_ids: tuple[NonEmptyStr, ...] = Field(min_length=2)
    target_cognate_cluster_id: NonEmptyStr | None = None
    proposed_root_proto_form: tuple[NonEmptyStr, ...] | None = None
    root_concept_candidates: tuple[NonEmptyStr, ...] = Field(min_length=1)
    preferred_root_concept_id: NonEmptyStr | None = None
    shift_direction_rationale: str = ""
    rationale: NonEmptyStr
    created_at_rev: int = Field(default=0, ge=0)

    @field_validator("shift_id", mode="after")
    @classmethod
    def _validate_shift_id(cls, value: str) -> str:
        if not is_semantic_shift_id(value):
            raise ValueError(f"Semantic shift ID must match s<N>, got {value!r}")
        return value


class MorphemePatternRule(WorkbenchModel):
    """Lexicon-wide morpheme segmentation pattern persisted in FamilyWorkspace (compact ``mp*`` ID)."""

    pattern_id: NonEmptyStr
    language_id: NonEmptyStr
    pattern_kind: Literal["prefix", "suffix", "infix", "circumfix", "reduplication"]
    affix_segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    boundary_marker: Literal["-", "+"] = "-"
    pos_filter: NonEmptyStr | None = None
    min_stem_length: int = Field(default=2, ge=1)
    exclude_form_ids: tuple[NonEmptyStr, ...] = ()
    exclude_rationales: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    irregular_exception: bool = False
    exception_form_ids: tuple[NonEmptyStr, ...] = ()
    affected_form_ids: tuple[NonEmptyStr, ...] = ()
    segmentation_overlay_id: NonEmptyStr | None = None
    rationale: NonEmptyStr
    created_at_rev: int = Field(default=0, ge=0)

    @field_validator("pattern_id", mode="after")
    @classmethod
    def _validate_pattern_id(cls, value: str) -> str:
        if not is_morpheme_pattern_id(value):
            raise ValueError(f"Morpheme pattern ID must match mp<N>, got {value!r}")
        return value


class OrthographyEmendation(WorkbenchModel):
    """Non-destructive transcription overlay restricted strictly to ``origin == 'attested'`` forms (``e*``)."""

    emendation_id: NonEmptyStr
    form_id: NonEmptyStr
    taxon_id: NonEmptyStr
    concept_id: NonEmptyStr
    error_kind: Literal[
        "digraph_typo",
        "fieldwork_typo",
        "ocr_glitch",
        "orthographic_convention",
        "diacritic_omission",
    ]
    original_segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    emended_segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    rationale: NonEmptyStr
    ruling_out_untouched_retention: NonEmptyStr
    ruling_out_unrecognized_conditioning: NonEmptyStr
    ruling_out_borrowing_or_analogy: NonEmptyStr
    created_at_rev: int = Field(default=0, ge=0)

    @field_validator("emendation_id", mode="after")
    @classmethod
    def _validate_emendation_id(cls, value: str) -> str:
        if not is_orthography_emendation_id(value):
            raise ValueError(f"Orthography emendation ID must match e<N>, got {value!r}")
        return value


class ArchivedCladeRecord(WorkbenchModel):
    """Full rejected-clade record persisted at 0 prompt tokens in FamilyWorkspace."""

    archive_id: NonEmptyStr
    dissolved_node_id: NonEmptyStr
    member_children: tuple[NonEmptyStr, ...] = Field(min_length=2)
    member_leaf_ids: tuple[NonEmptyStr, ...] = ()
    proposed_at_rev: int = Field(ge=0)
    dissolved_at_rev: int = Field(ge=0)
    original_rationale: NonEmptyStr
    defining_rules_attempted: tuple[str, ...] = ()
    conflict_evidence_summary: NonEmptyStr
    dissolution_rationale: NonEmptyStr

    @field_validator("archive_id", mode="after")
    @classmethod
    def _validate_archive_id(cls, value: str) -> str:
        if not is_archived_clade_id(value):
            raise ValueError(f"Archived clade ID must match arch<N>, got {value!r}")
        return value


class WorkspaceAlignmentOverlayRecord(WorkbenchModel):
    """Typed manual alignment override persisted inside a versioned workspace overlay."""

    node_id: NonEmptyStr
    concept_id: NonEmptyStr
    unit_id: NonEmptyStr | None = None
    rows: tuple[tuple[str | None, ...], ...] = Field(min_length=2)
    rationale: NonEmptyStr


class PersistedNodeHypothesis(WorkbenchModel):
    """Checkpoint-persisted compact ``h*`` node assembly hypothesis state."""

    hypothesis_id: NonEmptyStr
    node_id: NonEmptyStr
    child_ids: tuple[NonEmptyStr, ...] = ()
    evidence_revision: NonEmptyStr | None = None
    claims_by_pattern: dict[NonEmptyStr, dict[str, Any]] = Field(default_factory=dict)
    claim_reflexes_by_pattern: dict[NonEmptyStr, tuple[str | None, ...]] = Field(
        default_factory=dict
    )
    concept_overrides: dict[NonEmptyStr, tuple[NonEmptyStr, ...]] = Field(
        default_factory=dict
    )
    residue_policy: Literal["retain_from_witness", "drop"] = "retain_from_witness"
    residue_witness_child_id: NonEmptyStr | None = None
    proto_forms_by_concept: dict[NonEmptyStr, tuple[NonEmptyStr, ...]] = Field(
        default_factory=dict
    )
    displayed_proto_forms_by_concept: dict[NonEmptyStr, tuple[NonEmptyStr, ...]] = Field(
        default_factory=dict
    )
    source_cluster_by_concept: dict[NonEmptyStr, NonEmptyStr] = Field(
        default_factory=dict
    )
    beam_by_concept: dict[
        NonEmptyStr, tuple[tuple[tuple[NonEmptyStr, ...], float], ...]
    ] = Field(default_factory=dict)
    unaccounted_column_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    tie_break_policy: NonEmptyStr = "segment-lexicographic"
    aligner_kind: Literal["feature_msa", "syllable_tier"] = "feature_msa"


class PersistedUnitsV3LocalIdEntry(WorkbenchModel):
    """One persisted ``units-v3`` canonical local ``U*`` correspondence-set ID entry."""

    reflexes: tuple[str | None, ...]
    scope_id: str | None = None
    set_id: NonEmptyStr


class PersistedUnitsV3PatternIdEntry(WorkbenchModel):
    """One persisted ``units-v3`` canonical recurrence pattern ``P*`` ID entry."""

    reflexes: tuple[str | None, ...]
    category: NonEmptyStr
    pattern_id: NonEmptyStr


class PersistedUnitsV3IdMap(WorkbenchModel):
    """Checkpoint-persisted ``units-v3`` canonical ``P*``/``U*`` ID tables for one node."""

    cache_key: NonEmptyStr
    node_id: NonEmptyStr
    aligner_kind: Literal["feature_msa", "syllable_tier"] = "feature_msa"
    variety_ids: tuple[NonEmptyStr, ...] = ()
    evidence_revision: NonEmptyStr | None = None
    concept_revisions: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    local_id_entries: tuple[PersistedUnitsV3LocalIdEntry, ...] = ()
    pattern_id_entries: tuple[PersistedUnitsV3PatternIdEntry, ...] = ()


class OverlayRebindSummary(WorkbenchModel):
    """Deterministic report of localized ``units-v3`` correspondence & hypothesis re-binding."""

    old_evidence_revision: NonEmptyStr | None = None
    new_evidence_revision: NonEmptyStr | None = None
    affected_concept_ids: tuple[NonEmptyStr, ...] = ()
    unaffected_concept_count: int = Field(default=0, ge=0)
    total_concept_count: int = Field(default=0, ge=0)
    preserved_pattern_id_count: int = Field(default=0, ge=0)
    total_base_pattern_count: int = Field(default=0, ge=0)
    preserved_pattern_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    preserved_local_set_id_count: int = Field(default=0, ge=0)
    total_base_local_set_count: int = Field(default=0, ge=0)
    preserved_local_set_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    newly_minted_pattern_ids: tuple[NonEmptyStr, ...] = ()
    newly_minted_local_set_ids: tuple[NonEmptyStr, ...] = ()
    invalidated_pattern_ids: tuple[NonEmptyStr, ...] = ()
    invalidated_local_set_ids: tuple[NonEmptyStr, ...] = ()
    rebound_commitment_count: int = Field(default=0, ge=0)
    rebound_shared_claim_count: int = Field(default=0, ge=0)
    dropped_claim_count: int = Field(default=0, ge=0)
    rebound_hypothesis_id: NonEmptyStr | None = None


class NodeProtoLexiconState(WorkbenchModel):
    """Reconstructed proto-forms & correspondence claims for one internal clade or Root."""

    node_id: NonEmptyStr
    hypothesis_id: NonEmptyStr | None = None
    committed_at_rev: int = Field(ge=0)
    proto_forms_by_concept: dict[NonEmptyStr, tuple[NonEmptyStr, ...]] = Field(
        default_factory=dict
    )
    source_cluster_by_concept: dict[NonEmptyStr, NonEmptyStr] = Field(
        default_factory=dict
    )
    beam_candidates_by_concept: dict[
        NonEmptyStr, tuple[tuple[tuple[NonEmptyStr, ...], float], ...]
    ] = Field(default_factory=dict)
    backfilled_concepts: tuple[NonEmptyStr, ...] = ()
    anomalies: tuple[AnomalyReport, ...] = ()
    reconstructed_concept_count: int = Field(ge=0)
    total_target_concepts: int = Field(ge=0)
    unaccounted_column_rate: float = Field(ge=0.0, le=1.0)
    forward_exact_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    override_count: int = Field(default=0, ge=0)
    revision_count: int = Field(default=0, ge=0)
    status: ProtoLexiconStatus = "draft"


class PromotedProtoRevision(WorkbenchModel):
    """Audited revision to a Stage-2 ``llm_reconstructed`` proto-form during a Stage-3 Root session."""

    revision_id: NonEmptyStr
    taxon_id: NonEmptyStr
    concept_id: NonEmptyStr
    original_segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    revised_segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    selected_candidate_rank: int | None = Field(default=None, ge=1)
    witness_form_ids_cited: tuple[NonEmptyStr, ...] = ()
    rationale: NonEmptyStr
    revised_at_rev: int = Field(ge=0)

    @field_validator("revision_id", mode="after")
    @classmethod
    def _validate_revision_id(cls, value: str) -> str:
        if not is_promoted_revision_id(value):
            raise ValueError(f"Promoted revision ID must match pr<N>, got {value!r}")
        return value


class WorkspaceSnapshot(WorkbenchModel):
    """Immutable copy-on-write state at revision ``rev`` holding 100% of ledgers at 0 prompt tokens."""

    rev: int = Field(ge=0)
    trigger_tool: NonEmptyStr
    trigger_rationale: str = ""
    nodes: dict[NonEmptyStr, TreeNodeState]
    active_focus_node_ids: tuple[NonEmptyStr, ...] = Field(
        default=("Root",), min_length=1, max_length=4
    )
    branch_rules: dict[str, tuple[OrderedSoundRule, ...]] = Field(default_factory=dict)
    cognate_clusters: dict[NonEmptyStr, CognateClusterState] = Field(
        default_factory=dict
    )
    borrowings: dict[NonEmptyStr, BorrowingAnnotation] = Field(default_factory=dict)
    semantic_shifts: tuple[SemanticShiftLink, ...] = ()
    morpheme_patterns: tuple[MorphemePatternRule, ...] = ()
    orthography_emendations: dict[NonEmptyStr, OrthographyEmendation] = Field(
        default_factory=dict
    )
    promoted_proto_revisions: dict[str, PromotedProtoRevision] = Field(
        default_factory=dict
    )
    node_proto_lexicons: dict[NonEmptyStr, NodeProtoLexiconState] = Field(
        default_factory=dict
    )
    archived_clades: tuple[ArchivedCladeRecord, ...] = ()
    reverted_history_notes: tuple[str, ...] = ()
    open_diagnostics: tuple[str, ...] = ()
    root_ambiguity_declared: bool = False
    declared_ambiguities: tuple[str, ...] = ()
    final_summary_notes: str = ""
    active_alignment_overlay_id: NonEmptyStr | None = None
    active_segmentation_overlay_id: NonEmptyStr | None = None
    segmentation_overlays: dict[
        NonEmptyStr, dict[NonEmptyStr, tuple[NonEmptyStr, ...]]
    ] = Field(default_factory=dict)
    alignment_overlays: dict[
        NonEmptyStr, tuple[WorkspaceAlignmentOverlayRecord, ...]
    ] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_focus_nodes_exist(self) -> WorkspaceSnapshot:
        if "Root" not in self.nodes:
            raise ValueError("WorkspaceSnapshot.nodes must contain 'Root'")
        unknown_focus = [nid for nid in self.active_focus_node_ids if nid not in self.nodes]
        if unknown_focus:
            raise ValueError(
                f"active_focus_node_ids reference unknown nodes: {unknown_focus}"
            )
        return self


class NodeBoardRollup(WorkbenchModel):
    """Tier-A O(1) summary row for one workspace node (~25-45 tokens)."""

    node_id: NonEmptyStr
    origin: NodeOrigin = "initial_polytomy"
    input_taxon_origin: TaxonOrigin | None = None
    epistemic_badge: str | None = None
    proto_draft_count: int = Field(default=0, ge=0)
    proto_target_count: int = Field(default=0, ge=0)
    proto_status: BoardProtoStatus = "leaf"
    forward_fit_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    rule_count: int = Field(default=0, ge=0)
    quarantined_loan_count: int = Field(default=0, ge=0)
    unresolved_donor_count: int = Field(default=0, ge=0)
    semantic_shift_count: int = Field(default=0, ge=0)
    repair_count: int = Field(default=0, ge=0)


class WorkingBoard(WorkbenchModel):
    """Two-Tier bounded projection of FamilyWorkspace (HARD CAP <= 3,500 tokens / ~14 KB; NEVER LLM-summarized)."""

    rev: int = Field(ge=0)
    dataset_id: NonEmptyStr
    # --- Tier A: Global Family Map (O(nodes), ~500-1,200 tokens) ---
    topology_ascii: NonEmptyStr
    polytomy_nodes: tuple[NonEmptyStr, ...] = ()
    node_rollups: tuple[NodeBoardRollup, ...] = ()
    total_archived_clades: int = Field(default=0, ge=0)
    total_unresolved_donors: int = Field(default=0, ge=0)
    # --- Tier B: Active Focus Lens (active_focus_node_ids, ~1,000-2,000 tokens) ---
    active_focus_node_ids: tuple[NonEmptyStr, ...] = Field(min_length=1, max_length=4)
    focused_branch_rules: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    focused_open_borrowings_and_shifts: tuple[str, ...] = ()
    focused_repairs_summary: tuple[str, ...] = ()
    focused_open_diagnostics: tuple[str, ...] = Field(default=(), max_length=5)
    focused_archived_clade_tombstones: tuple[str, ...] = Field(default=(), max_length=10)
    reverted_history_notes: tuple[str, ...] = Field(default=(), max_length=5)
    overflow_hints: tuple[str, ...] = ()
    # --- Context & Compaction Telemetry ---
    board_token_estimate: int = Field(ge=0, le=MAX_WORKING_BOARD_TOKENS)
    context_tokens_used: int = Field(default=0, ge=0)
    context_ceiling_tokens: int = Field(default=400_000, ge=16_384)
    soft_compaction_watermark_tokens: int = Field(default=330_000, ge=4_096)
    hard_reserve_watermark_tokens: int = Field(default=388_000, ge=4_096)
    compaction_count: int = Field(default=0, ge=0)


class BoardDelta(WorkbenchModel):
    """Compact cache-safe delta emitted on normal mutating turns (never dumping full WorkingBoard)."""

    from_rev: int = Field(ge=0)
    to_rev: int = Field(ge=0)
    trigger_tool: NonEmptyStr
    changed_fields: tuple[NonEmptyStr, ...] = ()
    added_node_ids: tuple[NonEmptyStr, ...] = ()
    removed_node_ids: tuple[NonEmptyStr, ...] = ()
    updated_edges: tuple[NonEmptyStr, ...] = ()
    active_focus_node_ids: tuple[NonEmptyStr, ...] = Field(min_length=1, max_length=4)
    topology_changed: bool = False
    topology_ascii: NonEmptyStr | None = None
    summary: NonEmptyStr


class WorkspaceDeltaEntry(WorkbenchModel):
    """Compact reverse-patchable journal entry enabling lossless snapshot reconstruction for rev=0..R."""

    rev: int = Field(ge=1)
    parent_rev: int = Field(ge=0)
    trigger_tool: NonEmptyStr
    trigger_rationale: str = ""
    changed_fields: tuple[NonEmptyStr, ...] = ()
    previous_field_values: dict[str, Any] = Field(default_factory=dict)


class MutationCommitResult(WorkbenchModel):
    """Standard compact return envelope for FamilyWorkspace.commit_mutation."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    summary: NonEmptyStr
    board_delta: BoardDelta
    diagnostics: tuple[str, ...] = ()


class WorkspaceEvent(WorkbenchModel):
    """Typed session/workspace event emitted to WorkspaceEventBus or event listeners."""

    event_id: int = Field(ge=1)
    timestamp_utc: NonEmptyStr
    rev: int = Field(ge=0)
    kind: Literal[
        "session_started",
        "turn_started",
        "tool_called",
        "workspace_mutated",
        "board_snapshot",
        "provider_retry",
        "compaction_triggered",
        "compaction_prespill_paused",
        "compaction_completed",
        "session_paused",
        "human_intervention_injected",
        "ask_linguist_waiting",
        "session_resumed",
        "session_finalized",
    ]
    tool_name: str | None = None
    summary: NonEmptyStr
    board: WorkingBoard | None = None
    payload_excerpt: dict[str, Any] = Field(default_factory=dict)


class HumanInterventionMessage(WorkbenchModel):
    """Human linguist live steering message persisted verbatim across compactions."""

    intervention_id: NonEmptyStr
    timestamp_utc: NonEmptyStr
    source: Literal["cli_live", "web_ui", "file_drop", "ask_linguist"] = "cli_live"
    text: NonEmptyStr
    pause_after_delivery: bool = False
    delivered_at_rev: int | None = Field(default=None, ge=0)


class VerifyBranchDerivationArgs(WorkbenchModel):
    """Read-only exception-first derivation verifier arguments (no rationale; failures_only=True default)."""

    parent_id: NonEmptyStr
    child_id: NonEmptyStr
    concept_ids: tuple[NonEmptyStr, ...] = ()
    test_pairwise_order_swaps: bool = True
    failures_only: bool = True
    include_passing: bool = False
    max_residuals: int = Field(default=15, ge=1, le=50)
    residual_offset: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_exception_first_flags(self) -> VerifyBranchDerivationArgs:
        if self.include_passing and self.failures_only:
            # Explicit include_passing=True overrides default failures_only=True cleanly when callers
            # pass only include_passing=True, while rejecting contradictory explicit both-True only if needed.
            # Keep deterministic: callers inspect effective_failures_only property.
            pass
        return self

    @property
    def effective_failures_only(self) -> bool:
        """Return True unless ``include_passing=True`` or ``failures_only=False`` was explicitly requested."""
        return self.failures_only and not self.include_passing


class VerifyFamilyDerivationArgs(WorkbenchModel):
    """Read-only exception-first whole-family cascade verifier arguments (no rationale)."""

    concept_ids: tuple[NonEmptyStr, ...] = ()
    failures_only: bool = True
    include_passing: bool = False
    max_residuals: int = Field(default=15, ge=1, le=50)

    @property
    def effective_failures_only(self) -> bool:
        """Return True unless ``include_passing=True`` or ``failures_only=False`` was explicitly requested."""
        return self.failures_only and not self.include_passing


def filter_derivation_entries_exception_first(
    entries: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    *,
    failures_only: bool = True,
    include_passing: bool = False,
    max_residuals: int = 15,
) -> dict[str, Any]:
    """Apply exception-first payload diet to derivation verification entries.

    By default (``failures_only=True, include_passing=False``), omits passing stems
    and returns exact match counts/rates plus bounded failure residuals.
    """
    total_count = len(entries)
    passing = [item for item in entries if bool(item.get("exact_match"))]
    failing = [item for item in entries if not bool(item.get("exact_match"))]
    effective_failures_only = failures_only and not include_passing
    returned_failures = failing[:max_residuals]
    payload: dict[str, Any] = {
        "total_checked": total_count,
        "exact_match_count": len(passing),
        "failure_count": len(failing),
        "exact_match_rate": (len(passing) / total_count) if total_count else 1.0,
        "failures_only": effective_failures_only,
        "residuals": returned_failures,
        "residuals_truncated": len(failing) > len(returned_failures),
        "omitted_passing_count": len(passing) if effective_failures_only else 0,
    }
    if not effective_failures_only:
        payload["passing"] = passing
    return payload


__all__ = [
    "ArchivedCladeRecord",
    "BoardDelta",
    "BoardProtoStatus",
    "BorrowingAnnotation",
    "CognateClusterState",
    "ForwardRuleOperationName",
    "HumanInterventionMessage",
    "LedgerKind",
    "MAX_WORKING_BOARD_TOKENS",
    "MorphemePatternRule",
    "MutationCommitResult",
    "NodeBoardRollup",
    "NodeOrigin",
    "OrderedSoundRule",
    "OrthographyEmendation",
    "OverlayRebindSummary",
    "PersistedNodeHypothesis",
    "PersistedUnitsV3IdMap",
    "PersistedUnitsV3LocalIdEntry",
    "PersistedUnitsV3PatternIdEntry",
    "PromotedProtoRevision",
    "ProsodicTierName",
    "ProtoLexiconStatus",
    "SemanticShiftLink",
    "TreeNodeState",
    "VerifyBranchDerivationArgs",
    "VerifyFamilyDerivationArgs",
    "WorkingBoard",
    "WorkspaceAlignmentOverlayRecord",
    "WorkspaceDeltaEntry",
    "WorkspaceEvent",
    "WorkspaceSnapshot",
    "filter_derivation_entries_exception_first",
]
