"""Schemas for lexicon-wide morpheme consistency & conservative ``attested``-only orthography emendation.

Integrates directly with ``MorphemePatternRule`` and ``OrthographyEmendation`` in
``cognate_reconstruction.schemas.workspace``.

Follows strict rationale-first Pydantic field ordering:
- ``ApplyMorphemePatternArgs``, ``RemoveMorphemePatternArgs``, ``RevertOrthographyEmendationArgs``:
  ``rationale: MinLen12Str`` strictly key #1.
- ``EmendFormOrthographyArgs``: ``rationale: MinLen16Str`` strictly key #1, followed immediately
  by the mandatory 3-part ``MinLen20Str`` falsification checklist before ``form_id`` / segments.
"""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field

from cognate_reconstruction.schemas.common import (
    MinLen12Str,
    MinLen16Str,
    MinLen20Str,
    NonEmptyStr,
    WorkbenchModel,
    order_json_schema_properties,
)
from cognate_reconstruction.schemas.workspace import (
    BoardDelta,
    MorphemePatternRule,
    OrthographyEmendation,
    OverlayRebindSummary,
)

MorphemePatternKind = Literal[
    "prefix", "suffix", "infix", "circumfix", "reduplication"
]
MorphemeBoundaryMarker = Literal["-", "+"]
OrthographyErrorKind = Literal[
    "digraph_typo",
    "fieldwork_typo",
    "ocr_glitch",
    "orthographic_convention",
    "diacritic_omission",
]


class ApplyMorphemePatternArgs(WorkbenchModel):
    """Preview (``dry_run=True``) or commit (``dry_run=False``) a recurring morpheme boundary across an attested lexicon."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "language_id",
                "pattern_kind",
                "affix_segments",
                "boundary_marker",
                "pos_filter",
                "min_stem_length",
                "exclude_form_ids",
                "exclude_rationales",
                "irregular_exception",
                "exception_form_ids",
                "dry_run",
            )
        )
    )

    rationale: MinLen12Str = Field(
        description=(
            "Comparative morphological justification for segmenting this recurring affix/reduplication "
            "pattern consistently across language_id."
        ),
    )
    language_id: NonEmptyStr = Field(
        description="Attested taxon_id (must have TaxonSpec.origin == 'attested').",
    )
    pattern_kind: MorphemePatternKind = Field(
        description="Morpheme process kind: 'prefix', 'suffix', 'infix', 'circumfix', or 'reduplication'.",
    )
    affix_segments: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description=(
            "Segment sequence of the affix (e.g., ['t','a'] for suffix/prefix/infix; "
            "for 'circumfix', use interior '...' or '_' separator e.g. ['k','a','...','a','n'] or "
            "a 2-segment (prefix, suffix) pair; for 'reduplication', use ['FULL'], ['CV'], ['CVC'], "
            "['AUTO'], or literal reduplicant segments)."
        ),
    )
    boundary_marker: MorphemeBoundaryMarker = Field(
        default="-",
        description="Boundary marker inserted into segmentation overlay ('-' for affix, '+' for compound).",
    )
    pos_filter: NonEmptyStr | None = Field(
        default=None,
        description="Optional part-of-speech filter (e.g., 'verb') when POS metadata is present.",
    )
    min_stem_length: int = Field(
        default=2,
        ge=1,
        description="Minimum remaining stem length in segments to prevent over-stripping monosyllabic roots.",
    )
    exclude_form_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Form IDs where the matching sequence is root-internal (every ID requires an entry in exclude_rationales).",
    )
    exclude_rationales: dict[NonEmptyStr, NonEmptyStr] = Field(
        default_factory=dict,
        description="Required per-form justification mapping for every form_id in exclude_form_ids.",
    )
    irregular_exception: bool = Field(
        default=False,
        description=(
            "Must stay False for regular patterns (enforcing >= 3 matches lexicon-wide); "
            "set True ONLY for documented fossilized irregular exceptions with explicit exception_form_ids."
        ),
    )
    exception_form_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Allowed ONLY when irregular_exception=True; strictly limits segmentation to these fossil forms.",
    )
    dry_run: bool = Field(
        default=True,
        description=(
            "Defaults to True (Class C read-only preview, rev unchanged) so all lexicon matches "
            "are audited before committing dry_run=False (Class A1 Milestone Mutation)."
        ),
    )


class MorphemePatternSampleSplit(WorkbenchModel):
    """One matched form previewed or segmented by ``apply_morpheme_pattern``."""

    form_id: NonEmptyStr
    concept_id: NonEmptyStr
    pos: str | None = None
    original_segments: tuple[str, ...]
    segmented_segments: tuple[str, ...]
    stem_segments: tuple[str, ...]
    sister_corroborated: bool = False


class ApplyMorphemePatternResult(WorkbenchModel):
    """Output of ``apply_morpheme_pattern`` (both ``dry_run=True`` preview and ``dry_run=False`` commit)."""

    rev: int = Field(ge=0)
    status: Literal["preview", "committed"]
    dry_run: bool
    language_id: NonEmptyStr
    pattern_kind: MorphemePatternKind
    affix_segments: tuple[NonEmptyStr, ...]
    boundary_marker: MorphemeBoundaryMarker
    pattern_id: NonEmptyStr | None = None
    segmentation_overlay_id: NonEmptyStr | None = None
    matched_count: int = Field(ge=0)
    sister_corroborated_count: int = Field(default=0, ge=0)
    already_segmented_count: int = Field(default=0, ge=0)
    replaces_existing_boundary_count: int = Field(default=0, ge=0)
    excluded_count: int = Field(default=0, ge=0)
    skipped_short_stem_count: int = Field(default=0, ge=0)
    skipped_short_stem_form_ids: tuple[NonEmptyStr, ...] = ()
    affected_form_ids: tuple[NonEmptyStr, ...] = ()
    sample_splits: tuple[MorphemePatternSampleSplit, ...] = ()
    pattern_preview_hash: NonEmptyStr
    consistency_gate_passed: bool
    pattern_rule: MorphemePatternRule | None = None
    rebind_summary: OverlayRebindSummary | None = None
    summary: NonEmptyStr
    board_delta: BoardDelta | None = None


class RemoveMorphemePatternArgs(WorkbenchModel):
    """Retract a committed ``MorphemePatternRule`` (``mp*``) and rebuild active segmentation overlay."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(("rationale", "pattern_id"))
    )

    rationale: MinLen12Str = Field(
        description="Why this morpheme pattern should be retracted from the lexicon.",
    )
    pattern_id: NonEmptyStr = Field(
        description="Compact morpheme pattern ID (e.g., 'mp1') to remove.",
    )


class RemoveMorphemePatternResult(WorkbenchModel):
    """Compact cache-safe result returned by ``remove_morpheme_pattern``."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    removed_pattern_id: NonEmptyStr
    language_id: NonEmptyStr
    restored_form_count: int = Field(ge=0)
    active_segmentation_overlay_id: NonEmptyStr | None = None
    rebind_summary: OverlayRebindSummary | None = None
    summary: NonEmptyStr
    board_delta: BoardDelta


class EmendFormOrthographyArgs(WorkbenchModel):
    """Conservative, non-destructive transcription overlay — STRICTLY ``origin == 'attested'``, LAST RESORT ONLY."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "ruling_out_untouched_retention",
                "ruling_out_unrecognized_conditioning",
                "ruling_out_borrowing_or_analogy",
                "form_id",
                "error_kind",
                "original_segments",
                "emended_segments",
            )
        )
    )

    rationale: MinLen16Str = Field(
        description="Positive evidence that this attested form contains a transcription/digraph/OCR artifact.",
    )
    ruling_out_untouched_retention: MinLen20Str = Field(
        description="Explain why the anomalous segment(s) CANNOT be an untouched archaic retention lost in sisters.",
    )
    ruling_out_unrecognized_conditioning: MinLen20Str = Field(
        description="Explain why it CANNOT be an undiscovered phonological/prosodic conditioning environment.",
    )
    ruling_out_borrowing_or_analogy: MinLen20Str = Field(
        description="Explain why it CANNOT be a loanword (mark_borrowing) or morphological leveling/analogy.",
    )
    form_id: NonEmptyStr = Field(
        description="Target form_id (MUST have InputForm.origin == 'attested'; llm_reconstructed forms are hard-rejected).",
    )
    error_kind: OrthographyErrorKind = Field(
        description="Artifact classification: digraph_typo, fieldwork_typo, ocr_glitch, orthographic_convention, or diacritic_omission.",
    )
    original_segments: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description="Current raw InputForm.segments verbatim (stale-read guard).",
    )
    emended_segments: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description="Proposed emended segments recorded strictly as a non-destructive audited overlay (e*).",
    )


class EmendFormOrthographyResult(WorkbenchModel):
    """Compact cache-safe result returned by ``emend_form_orthography``."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    action: Literal["created", "updated_in_place"]
    emendation_id: NonEmptyStr
    form_id: NonEmptyStr
    taxon_id: NonEmptyStr
    concept_id: NonEmptyStr
    error_kind: OrthographyErrorKind
    original_segments: tuple[NonEmptyStr, ...]
    emended_segments: tuple[NonEmptyStr, ...]
    emendation: OrthographyEmendation
    attested_emendation_rate: float = Field(ge=0.0, le=1.0)
    rebind_summary: OverlayRebindSummary | None = None
    diagnostics: tuple[str, ...] = ()
    summary: NonEmptyStr
    board_delta: BoardDelta


class RevertOrthographyEmendationArgs(WorkbenchModel):
    """Retract a non-destructive orthography overlay (``e*``) and restore raw attested segments."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(("rationale", "emendation_id"))
    )

    rationale: MinLen12Str = Field(
        description="Why this orthography emendation should be retracted.",
    )
    emendation_id: NonEmptyStr = Field(
        description="Compact orthography emendation ID (e.g., 'e1') to revert.",
    )


class RevertOrthographyEmendationResult(WorkbenchModel):
    """Compact cache-safe result returned by ``revert_orthography_emendation``."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    reverted_emendation_id: NonEmptyStr
    form_id: NonEmptyStr
    taxon_id: NonEmptyStr
    concept_id: NonEmptyStr
    restored_raw_segments: tuple[NonEmptyStr, ...]
    rebind_summary: OverlayRebindSummary | None = None
    summary: NonEmptyStr
    board_delta: BoardDelta


__all__ = [
    "ApplyMorphemePatternArgs",
    "ApplyMorphemePatternResult",
    "EmendFormOrthographyArgs",
    "EmendFormOrthographyResult",
    "MorphemeBoundaryMarker",
    "MorphemePatternKind",
    "MorphemePatternSampleSplit",
    "OrthographyErrorKind",
    "RemoveMorphemePatternArgs",
    "RemoveMorphemePatternResult",
    "RevertOrthographyEmendationArgs",
    "RevertOrthographyEmendationResult",
]
