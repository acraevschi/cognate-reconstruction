"""Opt-in read-only ``inspect_paradigms`` tool (strictly unregistered when ``include_paradigms=False``).

Follows strict v3.2 contracts:
- Pure read-only Class C diagnostic -> strictly omits ``rationale``.
- Registered ONLY when ``include_paradigms=True`` (0 prompt tokens, 0 CPU when off).
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.morphology.internal_reconstruction import (
    InternalReconstructionSignal,
    LearnedCellAffix,
    analyze_family_paradigms,
)
from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel
from cognate_reconstruction.schemas.wordlist_input import LexemeParadigm
from cognate_reconstruction.workspace.state import FamilyWorkspace


class InspectParadigmsArgs(WorkbenchModel):
    """Pure read-only inspection of opt-in inflectional paradigms & Sturtevant IR signals (no rationale)."""

    variety_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Optional taxon/variety filter; empty inspects all varieties with paradigms.",
    )
    concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Optional concept_id filter.",
    )
    include_signals: bool = Field(
        default=True,
        description="Run deterministic MDL affix stripping & Sturtevant neutralization polarization.",
    )
    max_paradigms: int = Field(
        default=30,
        ge=1,
        le=100,
        description="Maximum number of raw LexemeParadigm entries returned.",
    )


class InspectParadigmsResult(WorkbenchModel):
    """Compact read-only paradigm internal-reconstruction report."""

    rev: int = Field(ge=0)
    paradigm_count: int = Field(ge=0)
    returned_paradigm_count: int = Field(ge=0)
    affixes: tuple[LearnedCellAffix, ...] = ()
    signals: tuple[InternalReconstructionSignal, ...] = ()
    paradigms: tuple[LexemeParadigm, ...] = ()


def _resolve_workspace(context: Any) -> FamilyWorkspace:
    if isinstance(context, FamilyWorkspace):
        return context
    workspace = getattr(context, "workspace", None)
    if isinstance(workspace, FamilyWorkspace):
        return workspace
    raise TypeError(
        "inspect_paradigms requires a FamilyWorkspace or session context exposing .workspace"
    )


def inspect_paradigms(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> InspectParadigmsResult:
    """Inspect opt-in paradigms and return MDL affix stripping + Sturtevant IR signals."""
    del call_id
    args = InspectParadigmsArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    wl = workspace.wordlist_input
    if not wl.include_paradigms:
        raise ToolInputError(
            "inspect_paradigms is disabled because WordlistInput.include_paradigms is False.",
            code="empty-scope",
            remediation="Paradigm internal reconstruction is strictly opt-in via include_paradigms=True.",
        )

    v_filter = set(args.variety_ids)
    c_filter = set(args.concept_ids)
    matched = [
        p
        for p in wl.paradigms
        if (not v_filter or p.variety_id in v_filter)
        and (not c_filter or p.concept_id in c_filter)
    ]

    if args.include_signals:
        # Analyze all paradigms for requested varieties so MDL/Sturtevant statistics are full-lexicon.
        variety_pool = (
            [p for p in wl.paradigms if not v_filter or p.variety_id in v_filter]
        )
        report = analyze_family_paradigms(variety_pool, variety_ids=args.variety_ids or None)
        affixes = report.affixes
        signals = report.signals
    else:
        affixes = ()
        signals = ()

    shown = tuple(matched[: args.max_paradigms])
    return InspectParadigmsResult(
        rev=workspace.rev,
        paradigm_count=len(matched),
        returned_paradigm_count=len(shown),
        affixes=affixes,
        signals=signals,
        paradigms=shown,
    )


def inspect_paradigms_tool_spec() -> ToolSpec:
    """Return the ``ToolSpec`` for opt-in ``inspect_paradigms``."""
    return ToolSpec(
        name="inspect_paradigms",
        description=(
            "Read-only opt-in paradigm internal reconstruction tool (available ONLY when "
            "include_paradigms=True): runs intra-language MDL affix stripping and Sturtevant's "
            "Paradox neutralization polarization to recover neutralized underlying contrasts."
        ),
        args_model=InspectParadigmsArgs,
        handler=inspect_paradigms,
    )


def register_paradigm_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register ``inspect_paradigms`` into ``registry`` (call ONLY when ``include_paradigms=True``)."""
    registry.register(inspect_paradigms_tool_spec())
    return registry


__all__ = [
    "InspectParadigmsArgs",
    "InspectParadigmsResult",
    "inspect_paradigms",
    "inspect_paradigms_tool_spec",
    "register_paradigm_tools",
]
