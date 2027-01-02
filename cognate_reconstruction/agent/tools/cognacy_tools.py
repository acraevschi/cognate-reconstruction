"""Blind cognate candidate inspection and cluster revision tools for ``FamilyWorkspace``.

Follows strict rationale-first Pydantic field ordering:
- ``inspect_cognate_candidates`` (Class C read-only): strictly omits ``rationale``.
- ``edit_cognate_clusters`` (Class A2 mutation): ``rationale: MinLen12Str`` strictly key #1.
"""

from __future__ import annotations

from typing import Any

from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.schemas.cognacy import (
    EditCognateClustersArgs,
    EditCognateClustersResult,
    InspectCognateCandidatesArgs,
    InspectCognateCandidatesResult,
)
from cognate_reconstruction.schemas.common import WorkbenchModel
from cognate_reconstruction.workspace.cognacy import (
    edit_cognate_clusters as _edit_cognate_clusters,
    inspect_cognate_candidates as _inspect_cognate_candidates,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace


def _resolve_workspace(context: Any) -> FamilyWorkspace:
    if isinstance(context, FamilyWorkspace):
        return context
    workspace = getattr(context, "workspace", None)
    if isinstance(workspace, FamilyWorkspace):
        return workspace
    raise TypeError(
        "Cognacy tool requires a FamilyWorkspace or session context exposing .workspace"
    )


def inspect_cognate_candidates_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> InspectCognateCandidatesResult:
    """Read-only scanner for borderline cognates, cluster outliers, and cross-concept shifts."""
    del call_id
    args = InspectCognateCandidatesArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    return _inspect_cognate_candidates(
        workspace,
        concept_ids=args.concept_ids,
        include_cross_concept_shifts=args.include_cross_concept_shifts,
        category=args.category,
        offset=args.offset,
        limit=args.limit,
    )


def edit_cognate_clusters_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> EditCognateClustersResult:
    """Edit workspace cognate clusters (``cg*``) for one concept with localized ``units-v3`` re-binding."""
    del call_id
    args = EditCognateClustersArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    return _edit_cognate_clusters(
        workspace,
        rationale=args.rationale,
        concept_id=args.concept_id,
        action=args.action,
        form_ids=args.form_ids,
        target_cluster_id=args.target_cluster_id,
    )


def cognacy_tool_specs() -> tuple[ToolSpec, ...]:
    """Return ``ToolSpec``s for ``inspect_cognate_candidates`` and ``edit_cognate_clusters``."""
    return (
        ToolSpec(
            name="inspect_cognate_candidates",
            description=(
                "Read-only deterministic scanner surfacing (a) borderline within-concept cognate pairs "
                "(0.25 <= P_PMI < 0.62), (b) cluster/forward-rule outlier forms (candidates for "
                "eject_false_cognate or mark_borrowing), and (c) cross-concept forward-projection "
                "matches (Dist_BIPA <= 0.15) for semantic shift discovery."
            ),
            args_model=InspectCognateCandidatesArgs,
            handler=inspect_cognate_candidates_tool,
        ),
        ToolSpec(
            name="edit_cognate_clusters",
            description=(
                "Merge, split, or eject false cognates in workspace cognate_clusters (cg*) for one "
                "concept and trigger localized units-v3 Merkle re-binding (rationale strictly first)."
            ),
            args_model=EditCognateClustersArgs,
            handler=edit_cognate_clusters_tool,
        ),
    )


def register_cognacy_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register blind cognacy discovery & revision tools into ``registry``."""
    for spec in cognacy_tool_specs():
        registry.register(spec)
    return registry


__all__ = [
    "EditCognateClustersArgs",
    "EditCognateClustersResult",
    "InspectCognateCandidatesArgs",
    "InspectCognateCandidatesResult",
    "cognacy_tool_specs",
    "edit_cognate_clusters_tool",
    "inspect_cognate_candidates_tool",
    "register_cognacy_tools",
]
