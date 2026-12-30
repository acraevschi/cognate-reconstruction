"""Rationale-first polytomy topology, rooting, and rollback tools for FamilyWorkspace.

Strictly enforces rationale-first Pydantic field & JSON Schema ordering:
- All 5 mutating topology tools (``propose_clade``, ``dissolve_clade``,
  ``move_subclade``, ``reroot_tree``, ``revert_workspace``) AND nested
  ``OrderedSoundRuleSpec`` place ``rationale`` strictly at key #1 (and ``required[0]``).
- Both read-only diagnostic tools (``test_clade_consistency``,
  ``diagnose_root_asymmetries``) strictly omit ``rationale``.
- Registered into ``default_workspace_tool_registry()`` via
  ``register_topology_tools()``, never touching legacy fixed-tree
  ``default_tool_registry()``.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import ConfigDict, Field, field_validator

from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.alignment.short_ids import validate_branch_rule_id
from cognate_reconstruction.schemas.common import (
    MinLen8Str,
    MinLen10Str,
    MinLen12Str,
    MinLen16Str,
    NonEmptyStr,
    WorkbenchModel,
    order_json_schema_properties,
)
from cognate_reconstruction.schemas.workspace import (
    BoardDelta,
    ForwardRuleOperationName,
    ProsodicTierName,
)
from cognate_reconstruction.workspace import topology as topology_engine
from cognate_reconstruction.workspace.state import FamilyWorkspace


# =============================================================================
# Rationale-First Argument Schemas (§4.2 & §5.2)
# =============================================================================


class OrderedSoundRuleSpec(WorkbenchModel):
    """Rationale-first ordered rule specification for a single directed tree branch."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            ("rationale", "rule_id", "operation", "dsl", "tier", "notes")
        )
    )

    rationale: MinLen10Str = Field(
        description="Comparative linguistic justification for this ordered sound-change rule (strictly key #1).",
    )
    rule_id: NonEmptyStr | None = Field(
        default=None,
        description="Optional custom compact ID (e.g. 'W1', 'E1', 'A1'); auto-mints 'r1', 'r2'... when omitted.",
    )
    operation: ForwardRuleOperationName = Field(
        default="substitute",
        description="Forward sound-change operation kind.",
    )
    dsl: NonEmptyStr = Field(
        description="Ordered forward rule DSL (e.g. 'p > f / _', 'θ > ð / $VOWEL _ $VOWEL').",
    )
    tier: ProsodicTierName = Field(
        default="segmental",
        description="Phonological/prosodic tier targeted by this rule.",
    )
    notes: str = Field(
        default="",
        description="Optional short annotation for this rule.",
    )

    @field_validator("rule_id", mode="after")
    @classmethod
    def _validate_optional_rule_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_branch_rule_id(value)


class ProposeCladeArgs(WorkbenchModel):
    """Group >=2 sibling children of parent_id under a new internal clade node (rationale strictly key #1)."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "parent_id",
                "children",
                "proposed_node_id",
                "defining_rules",
                "supporting_pattern_ids",
                "origin",
                "reopen_archived_id",
            )
        )
    )

    rationale: MinLen12Str = Field(
        description="Positive shared-innovation evidence uniting children under proposed_node_id (strictly key #1).",
    )
    parent_id: NonEmptyStr = Field(
        description="Existing internal parent node ID (e.g. 'Root' or an existing clade).",
    )
    children: tuple[NonEmptyStr, ...] = Field(
        min_length=2,
        description="2 to len(parent.children)-1 direct children of parent_id to group together.",
    )
    proposed_node_id: NonEmptyStr = Field(
        description="Unique unused name for the new internal clade (e.g. 'Proto_West').",
    )
    defining_rules: tuple[OrderedSoundRuleSpec, ...] = Field(
        default=(),
        description="Optional initial shared sound-change rules seeded onto (parent_id -> proposed_node_id).",
    )
    supporting_pattern_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Optional compact correspondence pattern IDs (e.g. 'P1', 'P2') supporting this clade.",
    )
    origin: Literal["agent_proposed", "human_steered"] = Field(
        default="agent_proposed",
        description="Epistemic origin of this clade proposal ('agent_proposed' or 'human_steered').",
    )
    reopen_archived_id: NonEmptyStr | None = Field(
        default=None,
        description="Required arch* ID if children match ANY previously dissolved archived clade.",
    )


class TestCladeConsistencyArgs(WorkbenchModel):
    """Pure read-only diagnostic projecting active correspondence patterns onto the topology (no rationale)."""

    __test__: ClassVar[bool] = False

    node_id: NonEmptyStr = Field(
        description="Internal clade node_id to audit, or 'Root' for a whole-tree audit.",
    )
    include_member_examples: bool = Field(
        default=True,
        description="Whether to include bounded example concept IDs on synapomorphies and conflicts.",
    )
    max_conflicts: int = Field(
        default=15,
        ge=1,
        le=50,
        description="Maximum cross-branch conflict patterns returned (1..50).",
    )


class DissolveCladeArgs(WorkbenchModel):
    """Surgical undo: remove an internal clade, return children to parent_id, archive failure rationale."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "node_id",
                "conflict_evidence_summary",
                "keep_daughter_rules",
            )
        )
    )

    rationale: MinLen12Str = Field(
        description="Why this clade is falsified and must be dissolved (persisted in archived_clades; strictly key #1).",
    )
    node_id: NonEmptyStr = Field(
        description="Existing non-Root internal clade ID to dissolve.",
    )
    conflict_evidence_summary: MinLen8Str = Field(
        description="Concise quantitative conflict summary surfaced on Tier-B tombstones and duplicate-guard rejections.",
    )
    keep_daughter_rules: bool = Field(
        default=False,
        description="If True, prepend the dissolved clade's defining rules onto each child edge instead of dropping them.",
    )


class MoveSubcladeArgs(WorkbenchModel):
    """Relocate an existing taxon or subclade under a different internal parent_id (rationale strictly key #1)."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "node_id",
                "new_parent_id",
                "dissolve_unary_old_parent",
            )
        )
    )

    rationale: MinLen12Str = Field(
        description="Comparative linguistic reason for relocating node_id under new_parent_id (strictly key #1).",
    )
    node_id: NonEmptyStr = Field(
        description="Existing non-Root node ID (taxon or subclade) to move.",
    )
    new_parent_id: NonEmptyStr = Field(
        description="Target internal parent node ID (cannot be node_id or any descendant of node_id).",
    )
    dissolve_unary_old_parent: bool = Field(
        default=True,
        description="Auto-collapse and archive old parent if relocating node_id leaves it with only 1 child.",
    )


class DiagnoseRootAsymmetriesArgs(WorkbenchModel):
    """Pure read-only comparative rooting diagnostic without branch lengths (no rationale)."""

    include_paradigms: bool = Field(
        default=False,
        description="Whether to include Sturtevant paradigm IR signals when WordlistInput supplies paradigms.",
    )
    max_candidates: int = Field(
        default=10,
        ge=1,
        le=30,
        description="Maximum ranked root candidates returned (1..30).",
    )


class RerootTreeArgs(WorkbenchModel):
    """Reroot topology via irreversible merger / counterbleeding / naturalness asymmetry (NO branch lengths)."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "asymmetry_evidence_summary",
                "target_mode",
                "edge_parent_id",
                "edge_child_id",
                "promote_node_id",
                "declare_root_ambiguous",
            )
        )
    )

    rationale: MinLen16Str = Field(
        description="Irreversible merger, lost-trigger, or directional naturalness evidence justifying this root (strictly key #1).",
    )
    asymmetry_evidence_summary: MinLen12Str = Field(
        description="Concise summary of the comparative rooting asymmetry evidence (zero branch-length terms).",
    )
    target_mode: Literal["split_edge", "promote_node_to_root"] = Field(
        default="split_edge",
        description="'split_edge' inserts Root between edge_parent_id and edge_child_id; 'promote_node_to_root' promotes promote_node_id as a root polytomy.",
    )
    edge_parent_id: NonEmptyStr | None = Field(
        default=None,
        description="Required when target_mode == 'split_edge': parent endpoint of the edge to split.",
    )
    edge_child_id: NonEmptyStr | None = Field(
        default=None,
        description="Required when target_mode == 'split_edge': child endpoint of the edge to split.",
    )
    promote_node_id: NonEmptyStr | None = Field(
        default=None,
        description="Required when target_mode == 'promote_node_to_root': internal node to promote to Root.",
    )
    declare_root_ambiguous: bool = Field(
        default=False,
        description="Honest epistemic flag persisted on workspace/snapshot when multiple root placements tie.",
    )


class RevertWorkspaceArgs(WorkbenchModel):
    """Atomic monotonic snapshot rollback to an earlier revision to_rev (rationale strictly key #1)."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "to_rev",
                "preserve_lexical_annotations",
            )
        )
    )

    rationale: MinLen12Str = Field(
        description="Why rolling back to to_rev is needed (recorded in WorkingBoard.reverted_history_notes; strictly key #1).",
    )
    to_rev: int = Field(
        ge=0,
        description="Target historical revision (0 <= to_rev < current rev) to restore into rev + 1.",
    )
    preserve_lexical_annotations: bool = Field(
        default=True,
        description="When True (default), carry forward valid borrowings, semantic shifts, morpheme patterns, orthography emendations, and promoted proto revisions added after to_rev.",
    )


# =============================================================================
# Strict Result Envelopes
# =============================================================================


class ProposeCladeResult(WorkbenchModel):
    """Compact cache-safe result returned by propose_clade."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    summary: NonEmptyStr
    topology_ascii: NonEmptyStr
    new_branch_id: NonEmptyStr
    proposed_node_id: NonEmptyStr
    seeded_rule_ids: tuple[NonEmptyStr, ...] = ()
    supporting_pattern_ids: tuple[NonEmptyStr, ...] = ()
    reopen_audit_note: str | None = None
    board_delta: BoardDelta
    quick_consistency_preview: dict[str, Any] = Field(default_factory=dict)


class TestCladeConsistencyResult(WorkbenchModel):
    """Read-only diagnostic projection of correspondence patterns onto a clade or whole tree."""

    __test__: ClassVar[bool] = False

    rev: int = Field(ge=0)
    node_id: NonEmptyStr
    member_leaves: tuple[NonEmptyStr, ...] = ()
    outgroup_leaves: tuple[NonEmptyStr, ...] = ()
    audited_clade_ids: tuple[NonEmptyStr, ...] = ()
    consistent_synapomorphies: tuple[dict[str, Any], ...] = ()
    consistent_witness_total: int = Field(default=0, ge=0)
    consistent_weighted_score: float = 0.0
    cross_branch_conflicts: tuple[dict[str, Any], ...] = ()
    total_cross_branch_conflict_patterns: int = Field(default=0, ge=0)
    conflicts_truncated: bool = False
    conflicting_witness_total: int = Field(default=0, ge=0)
    conflicting_weighted_score: float = 0.0
    net_weighted_score: float = 0.0
    symplesiomorphy_retention_warning: str | None = None
    chronology_prefix_violations: tuple[dict[str, Any], ...] = ()
    alternative_clade_suggestions: tuple[dict[str, Any], ...] = ()


class DissolveCladeResult(WorkbenchModel):
    """Compact cache-safe result returned by dissolve_clade."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    dissolved_node_id: NonEmptyStr
    archive_id: NonEmptyStr
    parent_id: NonEmptyStr
    returned_children: tuple[NonEmptyStr, ...] = Field(min_length=2)
    keep_daughter_rules: bool = False
    topology_ascii: NonEmptyStr
    summary: NonEmptyStr
    board_delta: BoardDelta


class MoveSubcladeResult(WorkbenchModel):
    """Compact cache-safe result returned by move_subclade."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    node_id: NonEmptyStr
    old_parent_id: NonEmptyStr
    new_parent_id: NonEmptyStr
    collapsed_unary_parent_id: NonEmptyStr | None = None
    collapsed_archive_id: NonEmptyStr | None = None
    topology_ascii: NonEmptyStr
    summary: NonEmptyStr
    board_delta: BoardDelta


class DiagnoseRootAsymmetriesResult(WorkbenchModel):
    """Read-only comparative rooting asymmetry report (ZERO branch lengths)."""

    rev: int = Field(ge=0)
    uses_branch_lengths: Literal[False] = False
    detected_merger_pairs: tuple[dict[str, Any], ...] = ()
    lost_trigger_witnesses: tuple[dict[str, Any], ...] = ()
    paradigm_ir_signals: tuple[dict[str, Any], ...] = ()
    branch_rule_merger_hints: tuple[str, ...] = ()
    is_root_ambiguous: bool = False
    ambiguity_reason: str | None = None
    ranked_candidates: tuple[dict[str, Any], ...] = ()
    total_candidates_evaluated: int = Field(default=0, ge=0)


class RerootTreeResult(WorkbenchModel):
    """Compact cache-safe result returned by reroot_tree."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    target_mode: Literal["split_edge", "promote_node_to_root"]
    declare_root_ambiguous: bool = False
    preserved_former_root_id: NonEmptyStr | None = None
    reversed_edges: tuple[NonEmptyStr, ...] = ()
    reorientation_diagnostics: tuple[str, ...] = ()
    topology_ascii: NonEmptyStr
    summary: NonEmptyStr
    board_delta: BoardDelta


class RevertWorkspaceResult(WorkbenchModel):
    """Compact cache-safe result returned by revert_workspace."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    reverted_from_rev: int = Field(ge=1)
    reverted_to_rev: int = Field(ge=0)
    preserve_lexical_annotations: bool = True
    preserved_archived_clade_count: int = Field(default=0, ge=0)
    breadcrumb: NonEmptyStr
    topology_ascii: NonEmptyStr
    summary: NonEmptyStr
    board_delta: BoardDelta


# =============================================================================
# Tool Handlers
# =============================================================================


def _resolve_workspace(context: Any) -> FamilyWorkspace:
    if isinstance(context, FamilyWorkspace):
        return context
    workspace = getattr(context, "workspace", None)
    if isinstance(workspace, FamilyWorkspace):
        return workspace
    raise TypeError(
        "Topology tool requires a FamilyWorkspace or session context exposing .workspace"
    )


def propose_clade_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> ProposeCladeResult:
    """Group >=2 direct children under a new internal clade with 0-token duplicate protection."""
    del call_id
    args = ProposeCladeArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    payload = topology_engine.propose_clade(
        workspace,
        rationale=args.rationale,
        parent_id=args.parent_id,
        children=args.children,
        proposed_node_id=args.proposed_node_id,
        defining_rules=args.defining_rules,
        supporting_pattern_ids=args.supporting_pattern_ids,
        origin=args.origin,
        reopen_archived_id=args.reopen_archived_id,
    )
    return ProposeCladeResult(**payload)


def test_clade_consistency_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> TestCladeConsistencyResult:
    """Read-only projection of active correspondence patterns onto the current topology."""
    del call_id
    args = TestCladeConsistencyArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    payload = topology_engine.test_clade_consistency(
        workspace,
        node_id=args.node_id,
        include_member_examples=args.include_member_examples,
        max_conflicts=args.max_conflicts,
    )
    return TestCladeConsistencyResult(
        rev=payload["rev"],
        node_id=payload["node_id"],
        member_leaves=tuple(payload["member_leaves"]),
        outgroup_leaves=tuple(payload["outgroup_leaves"]),
        audited_clade_ids=tuple(payload.get("audited_clade_ids", ())),
        consistent_synapomorphies=tuple(payload["consistent_synapomorphies"]),
        consistent_witness_total=payload["consistent_witness_total"],
        consistent_weighted_score=payload["consistent_weighted_score"],
        cross_branch_conflicts=tuple(payload["cross_branch_conflicts"]),
        total_cross_branch_conflict_patterns=payload["total_cross_branch_conflict_patterns"],
        conflicts_truncated=payload["conflicts_truncated"],
        conflicting_witness_total=payload["conflicting_witness_total"],
        conflicting_weighted_score=payload["conflicting_weighted_score"],
        net_weighted_score=payload.get("net_weighted_score", 0.0),
        symplesiomorphy_retention_warning=payload.get(
            "symplesiomorphy_retention_warning"
        ),
        chronology_prefix_violations=tuple(payload["chronology_prefix_violations"]),
        alternative_clade_suggestions=tuple(payload["alternative_clade_suggestions"]),
    )


def dissolve_clade_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> DissolveCladeResult:
    """Surgically undo an internal clade, archive rejection rationale, and preserve lexical annotations."""
    del call_id
    args = DissolveCladeArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    payload = topology_engine.dissolve_clade(
        workspace,
        rationale=args.rationale,
        node_id=args.node_id,
        conflict_evidence_summary=args.conflict_evidence_summary,
        keep_daughter_rules=args.keep_daughter_rules,
    )
    return DissolveCladeResult(**payload)


def move_subclade_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> MoveSubcladeResult:
    """Relocate a taxon or subclade under a different internal parent with unary collapse support."""
    del call_id
    args = MoveSubcladeArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    payload = topology_engine.move_subclade(
        workspace,
        rationale=args.rationale,
        node_id=args.node_id,
        new_parent_id=args.new_parent_id,
        dissolve_unary_old_parent=args.dissolve_unary_old_parent,
    )
    return MoveSubcladeResult(**payload)


def diagnose_root_asymmetries_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> DiagnoseRootAsymmetriesResult:
    """Read-only comparative rooting asymmetry diagnostic (zero branch lengths)."""
    del call_id
    args = DiagnoseRootAsymmetriesArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    payload = topology_engine.diagnose_root_asymmetries(
        workspace,
        include_paradigms=args.include_paradigms,
        max_candidates=args.max_candidates,
    )
    return DiagnoseRootAsymmetriesResult(
        rev=payload["rev"],
        uses_branch_lengths=False,
        detected_merger_pairs=tuple(payload["detected_merger_pairs"]),
        lost_trigger_witnesses=tuple(payload["lost_trigger_witnesses"]),
        paradigm_ir_signals=tuple(payload["paradigm_ir_signals"]),
        branch_rule_merger_hints=tuple(payload["branch_rule_merger_hints"]),
        is_root_ambiguous=payload["is_root_ambiguous"],
        ambiguity_reason=payload["ambiguity_reason"],
        ranked_candidates=tuple(payload["ranked_candidates"]),
        total_candidates_evaluated=payload["total_candidates_evaluated"],
    )


def reroot_tree_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> RerootTreeResult:
    """Reroot the topology via split_edge or promote_node_to_root without branch lengths."""
    del call_id
    args = RerootTreeArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    payload = topology_engine.reroot_tree(
        workspace,
        rationale=args.rationale,
        asymmetry_evidence_summary=args.asymmetry_evidence_summary,
        target_mode=args.target_mode,
        edge_parent_id=args.edge_parent_id,
        edge_child_id=args.edge_child_id,
        promote_node_id=args.promote_node_id,
        declare_root_ambiguous=args.declare_root_ambiguous,
    )
    return RerootTreeResult(**payload)


def revert_workspace_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> RevertWorkspaceResult:
    """Monotonically roll back to snapshot to_rev into rev + 1 while preserving archives and breadcrumbs."""
    del call_id
    args = RevertWorkspaceArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    payload = topology_engine.revert_workspace(
        workspace,
        rationale=args.rationale,
        to_rev=args.to_rev,
        preserve_lexical_annotations=args.preserve_lexical_annotations,
    )
    return RevertWorkspaceResult(**payload)


def topology_tool_specs() -> tuple[ToolSpec, ...]:
    """Return ToolSpecs for all 7 polytomy topology, rooting, and revert tools."""
    return (
        ToolSpec(
            name="propose_clade",
            description=(
                "Group 2..(len(parent.children)-1) direct children of parent_id under a new internal clade "
                "while preserving all remaining siblings in parent_id's polytomy. Enforces a 0-token Python "
                "duplicate guard across 100% of archived_clades (require reopen_archived_id to reopen). "
                "Rationale strictly key #1."
            ),
            args_model=ProposeCladeArgs,
            handler=propose_clade_tool,
        ),
        ToolSpec(
            name="test_clade_consistency",
            description=(
                "Read-only diagnostic projecting active non-borrowed, overlay-applied correspondence patterns "
                "(collapsing committed descendant subclades into their proto-forms) onto node_id, or 'Root' "
                "for a whole-tree audit and Fitch-ranked ungrouped candidate-clade discovery. Reports "
                "weighted Fitch synapomorphies, multistate 4-gamete cross-branch conflicts, relative-chronology "
                "prefix violations, and alternative splits."
            ),
            args_model=TestCladeConsistencyArgs,
            handler=test_clade_consistency_tool,
        ),
        ToolSpec(
            name="dissolve_clade",
            description=(
                "Surgical undo: remove a non-Root internal clade, return its children to parent_id, and archive "
                "the full failure record in archived_clades while strictly preserving borrowings, semantic shifts, "
                "morpheme patterns, orthography emendations, promoted revisions, and cognate clusters. Rationale key #1."
            ),
            args_model=DissolveCladeArgs,
            handler=dissolve_clade_tool,
        ),
        ToolSpec(
            name="move_subclade",
            description=(
                "Relocate a non-Root taxon or subclade under a different internal parent_id with acyclicity checks, "
                "branch-rule re-keying, and optional auto-collapse of unary old parents. Rationale strictly key #1."
            ),
            args_model=MoveSubcladeArgs,
            handler=move_subclade_tool,
        ),
        ToolSpec(
            name="diagnose_root_asymmetries",
            description=(
                "Read-only comparative rooting diagnostic (ZERO branch lengths): scores every unrooted edge and "
                "internal node by irreversible 2-to-1 merger asymmetry, lost-trigger/counterbleeding asymmetry, "
                "directional phonetic naturalness, and optional paradigm IR, plus honest is_root_ambiguous detection."
            ),
            args_model=DiagnoseRootAsymmetriesArgs,
            handler=diagnose_root_asymmetries_tool,
        ),
        ToolSpec(
            name="reroot_tree",
            description=(
                "Re-orient the tree topology via split_edge or promote_node_to_root (honest root polytomy) "
                "justified by comparative asymmetry (NO branch lengths). Flags reversed branch rules with "
                "status='needs_reorientation' and persists declare_root_ambiguous. Rationale strictly key #1."
            ),
            args_model=RerootTreeArgs,
            handler=reroot_tree_tool,
        ),
        ToolSpec(
            name="revert_workspace",
            description=(
                "Monotonically roll back workspace state to snapshot to_rev as a new rev + 1 without erasing "
                "history. Always preserves archived_clades and WorkingBoard.reverted_history_notes breadcrumbs, "
                "and optionally carries forward lexical annotations. Rationale strictly key #1."
            ),
            args_model=RevertWorkspaceArgs,
            handler=revert_workspace_tool,
        ),
    )


def register_topology_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register all 7 topology, rooting, and revert tools into ``registry``."""
    for spec in topology_tool_specs():
        registry.register(spec)
    return registry


__all__ = [
    "DiagnoseRootAsymmetriesArgs",
    "DiagnoseRootAsymmetriesResult",
    "DissolveCladeArgs",
    "DissolveCladeResult",
    "MoveSubcladeArgs",
    "MoveSubcladeResult",
    "OrderedSoundRuleSpec",
    "ProposeCladeArgs",
    "ProposeCladeResult",
    "RerootTreeArgs",
    "RerootTreeResult",
    "RevertWorkspaceArgs",
    "RevertWorkspaceResult",
    "TestCladeConsistencyArgs",
    "TestCladeConsistencyResult",
    "diagnose_root_asymmetries_tool",
    "dissolve_clade_tool",
    "move_subclade_tool",
    "propose_clade_tool",
    "register_topology_tools",
    "reroot_tree_tool",
    "revert_workspace_tool",
    "test_clade_consistency_tool",
    "topology_tool_specs",
]
