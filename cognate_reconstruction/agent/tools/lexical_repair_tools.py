"""Lexicon-wide morpheme pattern and conservative ``attested``-only orthography tools.

Follows strict rationale-first Pydantic field ordering:
- ``apply_morpheme_pattern`` (``dry_run=True`` Class C / ``dry_run=False`` Class A1):
  ``rationale: MinLen12Str`` strictly key #1.
- ``remove_morpheme_pattern`` (Class A2): ``rationale: MinLen12Str`` strictly key #1.
- ``emend_form_orthography`` (Class A2, ALWAYS registered, strictly ``origin == 'attested'``):
  ``rationale: MinLen16Str`` strictly key #1 + mandatory 3-part ``MinLen20Str`` falsification checklist.
- ``revert_orthography_emendation`` (Class A2): ``rationale: MinLen12Str`` strictly key #1.
"""

from __future__ import annotations

from typing import Any

from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.schemas.common import WorkbenchModel
from cognate_reconstruction.schemas.lexical_repairs import (
    ApplyMorphemePatternArgs,
    ApplyMorphemePatternResult,
    EmendFormOrthographyArgs,
    EmendFormOrthographyResult,
    RemoveMorphemePatternArgs,
    RemoveMorphemePatternResult,
    RevertOrthographyEmendationArgs,
    RevertOrthographyEmendationResult,
)
from cognate_reconstruction.workspace.lexical_repairs import (
    apply_morpheme_pattern as _apply_morpheme_pattern,
    emend_form_orthography as _emend_form_orthography,
    remove_morpheme_pattern as _remove_morpheme_pattern,
    revert_orthography_emendation as _revert_orthography_emendation,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace


def _resolve_workspace(context: Any) -> FamilyWorkspace:
    if isinstance(context, FamilyWorkspace):
        return context
    workspace = getattr(context, "workspace", None)
    if isinstance(workspace, FamilyWorkspace):
        return workspace
    raise TypeError(
        "Lexical repair tool requires a FamilyWorkspace or session context exposing .workspace"
    )


def apply_morpheme_pattern_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> ApplyMorphemePatternResult:
    """Preview (dry_run=True) or apply (dry_run=False) a recurring morpheme boundary lexicon-wide."""
    del call_id
    args = ApplyMorphemePatternArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    return _apply_morpheme_pattern(
        workspace,
        rationale=args.rationale,
        language_id=args.language_id,
        pattern_kind=args.pattern_kind,
        affix_segments=args.affix_segments,
        boundary_marker=args.boundary_marker,
        pos_filter=args.pos_filter,
        min_stem_length=args.min_stem_length,
        exclude_form_ids=args.exclude_form_ids,
        exclude_rationales=args.exclude_rationales,
        irregular_exception=args.irregular_exception,
        exception_form_ids=args.exception_form_ids,
        dry_run=args.dry_run,
    )


def remove_morpheme_pattern_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> RemoveMorphemePatternResult:
    """Retract a committed morpheme pattern (mp*) and rebuild active segmentation overlay."""
    del call_id
    args = RemoveMorphemePatternArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    return _remove_morpheme_pattern(
        workspace,
        rationale=args.rationale,
        pattern_id=args.pattern_id,
    )


def emend_form_orthography_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> EmendFormOrthographyResult:
    """Apply a conservative non-destructive orthography overlay (e*) strictly on origin=='attested' forms."""
    del call_id
    args = EmendFormOrthographyArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    return _emend_form_orthography(
        workspace,
        rationale=args.rationale,
        ruling_out_untouched_retention=args.ruling_out_untouched_retention,
        ruling_out_unrecognized_conditioning=args.ruling_out_unrecognized_conditioning,
        ruling_out_borrowing_or_analogy=args.ruling_out_borrowing_or_analogy,
        form_id=args.form_id,
        error_kind=args.error_kind,
        original_segments=args.original_segments,
        emended_segments=args.emended_segments,
    )


def revert_orthography_emendation_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> RevertOrthographyEmendationResult:
    """Retract a non-destructive orthography emendation overlay (e*) and restore raw segments."""
    del call_id
    args = RevertOrthographyEmendationArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    return _revert_orthography_emendation(
        workspace,
        rationale=args.rationale,
        emendation_id=args.emendation_id,
    )


def lexical_repair_tool_specs() -> tuple[ToolSpec, ...]:
    """Return ``ToolSpec``s for all 4 M5 lexical repair & orthography emendation tools."""
    return (
        ToolSpec(
            name="apply_morpheme_pattern",
            description=(
                "Preview (dry_run=True, Class C) or commit (dry_run=False, Class A1) a recurring "
                "prefix, suffix, infix, circumfix, or reduplication boundary consistently across an "
                "attested language's lexicon (requires >= 3 matches unless irregular_exception=True; "
                "rationale strictly first)."
            ),
            args_model=ApplyMorphemePatternArgs,
            handler=apply_morpheme_pattern_tool,
        ),
        ToolSpec(
            name="remove_morpheme_pattern",
            description=(
                "Retract a committed MorphemePatternRule (mp*), rebuild active segmentation overlay "
                "(m*), and run localized units-v3 Merkle re-binding without losing clade or borrowing "
                "state (rationale strictly first)."
            ),
            args_model=RemoveMorphemePatternArgs,
            handler=remove_morpheme_pattern_tool,
        ),
        ToolSpec(
            name="emend_form_orthography",
            description=(
                "STRICT LAST RESORT — ALWAYS available, restricted strictly to origin='attested' forms "
                "(hard-rejects llm_reconstructed forms). Requires a 3-part falsification checklist "
                "and verbatim original_segments stale-read guard; records non-destructive overlay e* "
                "(rationale strictly first)."
            ),
            args_model=EmendFormOrthographyArgs,
            handler=emend_form_orthography_tool,
        ),
        ToolSpec(
            name="revert_orthography_emendation",
            description=(
                "Retract a non-destructive orthography emendation overlay (e*), restoring raw attested "
                "segments and triggering localized units-v3 re-binding (rationale strictly first)."
            ),
            args_model=RevertOrthographyEmendationArgs,
            handler=revert_orthography_emendation_tool,
        ),
    )


def register_lexical_repair_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register morpheme pattern & orthography emendation tools into ``registry``."""
    for spec in lexical_repair_tool_specs():
        registry.register(spec)
    return registry


__all__ = [
    "ApplyMorphemePatternArgs",
    "ApplyMorphemePatternResult",
    "EmendFormOrthographyArgs",
    "EmendFormOrthographyResult",
    "RemoveMorphemePatternArgs",
    "RemoveMorphemePatternResult",
    "RevertOrthographyEmendationArgs",
    "RevertOrthographyEmendationResult",
    "apply_morpheme_pattern_tool",
    "emend_form_orthography_tool",
    "lexical_repair_tool_specs",
    "register_lexical_repair_tools",
    "remove_morpheme_pattern_tool",
    "revert_orthography_emendation_tool",
]
