"""Contact and semantic shift tools for ``FamilyWorkspace``.

Follows strict rationale-first Pydantic field ordering:
- ``mark_borrowing`` (Class A2): ``rationale: MinLen12Str`` strictly key #1.
- ``check_loan_stratum`` (Class C read-only): strictly omits ``rationale``.
- ``link_semantic_shift`` (Class A2): ``rationale: MinLen12Str`` strictly key #1.
"""

from __future__ import annotations

from typing import Any

from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.schemas.common import WorkbenchModel
from cognate_reconstruction.schemas.contact import (
    CheckLoanStratumArgs,
    CheckLoanStratumResult,
    LinkSemanticShiftArgs,
    LinkSemanticShiftResult,
    MarkBorrowingArgs,
    MarkBorrowingResult,
)
from cognate_reconstruction.workspace.contact import (
    check_loan_stratum as _check_loan_stratum,
    link_semantic_shift as _link_semantic_shift,
    mark_borrowing as _mark_borrowing,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace


def _resolve_workspace(context: Any) -> FamilyWorkspace:
    if isinstance(context, FamilyWorkspace):
        return context
    workspace = getattr(context, "workspace", None)
    if isinstance(workspace, FamilyWorkspace):
        return workspace
    raise TypeError(
        "Contact tool requires a FamilyWorkspace or session context exposing .workspace"
    )


def mark_borrowing_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> MarkBorrowingResult:
    """Tag, update in-place, or clear borrowing metadata on a form (rationale strictly first)."""
    del call_id
    args = MarkBorrowingArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    return _mark_borrowing(
        workspace,
        rationale=args.rationale,
        form_id=args.form_id,
        status=args.status,
        donor=args.donor,
        recipient_node_id=args.recipient_node_id,
        after_rule=args.after_rule,
        before_rule=args.before_rule,
        stratum_label=args.stratum_label,
    )


def check_loan_stratum_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> CheckLoanStratumResult:
    """Read-only diagnostic running ForwardRuleEngine across donor & recipient rule prefixes."""
    del call_id
    args = CheckLoanStratumArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    return _check_loan_stratum(
        workspace,
        form_id=args.form_id,
        candidate_donor_ids=args.candidate_donor_ids,
    )


def link_semantic_shift_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> LinkSemanticShiftResult:
    """Link cross-concept cognates into a shared ``cg*`` unit and track root-concept candidates."""
    del call_id
    args = LinkSemanticShiftArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    return _link_semantic_shift(
        workspace,
        rationale=args.rationale,
        source_concept_id=args.source_concept_id,
        target_concept_id=args.target_concept_id,
        linked_form_ids=args.linked_form_ids,
        target_cognate_cluster_id=args.target_cognate_cluster_id,
        proposed_root_proto_form=args.proposed_root_proto_form,
        root_concept_candidates=args.root_concept_candidates,
        preferred_root_concept_id=args.preferred_root_concept_id,
        shift_direction_rationale=args.shift_direction_rationale,
    )


def contact_tool_specs() -> tuple[ToolSpec, ...]:
    """Return ``ToolSpec``s for ``mark_borrowing``, ``check_loan_stratum``, and ``link_semantic_shift``."""
    return (
        ToolSpec(
            name="mark_borrowing",
            description=(
                "Tag or update borrowing metadata for a form (b*). status='borrowed' immediately "
                "quarantines the form out of inherited correspondences and verification even with "
                "donor='?' (stratum refined in-place later); status='suspect' adds a non-exclusive "
                "[suspect-loan] watchlist flag; status='inherited' removes a prior tag (rationale strictly first)."
            ),
            args_model=MarkBorrowingArgs,
            handler=mark_borrowing_tool,
        ),
        ToolSpec(
            name="check_loan_stratum",
            description=(
                "Read-only deterministic loan stratum diagnostic running ForwardRuleEngine across "
                "candidate donor lineages and recipient rule prefixes (p, q) to identify baked-in "
                "donor rules, skipped vs undergone recipient rules, best (donor, after_rule, before_rule) "
                "brackets, and MarginalSegmentProfile exotic-phoneme signals."
            ),
            args_model=CheckLoanStratumArgs,
            handler=check_loan_stratum_tool,
        ),
        ToolSpec(
            name="link_semantic_shift",
            description=(
                "Link cognate forms across two distinct concepts into a unified cross-concept cognate "
                "alignment unit (s* -> cg*) while explicitly tracking root_concept_candidates and "
                "preferred_root_concept_id with localized units-v3 Merkle re-binding (rationale strictly first)."
            ),
            args_model=LinkSemanticShiftArgs,
            handler=link_semantic_shift_tool,
        ),
    )


def register_contact_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register contact & semantic shift tools into ``registry``."""
    for spec in contact_tool_specs():
        registry.register(spec)
    return registry


__all__ = [
    "CheckLoanStratumArgs",
    "CheckLoanStratumResult",
    "LinkSemanticShiftArgs",
    "LinkSemanticShiftResult",
    "MarkBorrowingArgs",
    "MarkBorrowingResult",
    "check_loan_stratum_tool",
    "contact_tool_specs",
    "link_semantic_shift_tool",
    "mark_borrowing_tool",
    "register_contact_tools",
]
