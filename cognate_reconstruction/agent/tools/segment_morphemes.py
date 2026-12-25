"""Create immutable, session-local morphological segmentation overlays."""

from __future__ import annotations

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.schemas import (
    SegmentMorphemesArgs,
    SegmentMorphemesResult,
)
from cognate_reconstruction.agent.tools.errors import ToolInputError
from cognate_reconstruction.phonology.features import reattach_standalone_stress_tokens
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS, WorkbenchModel
from cognate_reconstruction.schemas.lexicon import LexicalForm
from cognate_reconstruction.schemas.evidence import EvidencePiece, FormAnalysis, PieceSource
from cognate_reconstruction.alignment.units import source_analyses


def remap_analysis(original, segments):
    if original.analysis is None:
        return None
    old_phonetic = [i for i, t in enumerate(original.segments) if t not in MORPHOLOGICAL_BOUNDARY_TOKENS]
    new_phonetic = [i for i, t in enumerate(segments) if t not in MORPHOLOGICAL_BOUNDARY_TOKENS]
    mapping = dict(zip(old_phonetic, new_phonetic, strict=True))
    piece_by_old_index = {
        index: piece
        for piece in original.analysis.pieces
        for index in piece.segment_indices
    }
    # Existing boundaries survive only at the same phonetic offset and spelling,
    # and only as explicit boundary pieces (never absorbed into phonetic pieces).
    for index, token in enumerate(original.segments):
        if token not in MORPHOLOGICAL_BOUNDARY_TOKENS:
            continue
        orig_piece = piece_by_old_index.get(index)
        if orig_piece is None or orig_piece.kind != "boundary":
            continue
        offset = sum(i < index for i in old_phonetic)
        match = next(
            (
                i
                for i, t in enumerate(segments)
                if t == token and sum(j < i for j in new_phonetic) == offset
            ),
            None,
        )
        if match is not None:
            mapping[index] = match
    labels = {
        mapping[index]: piece
        for piece in original.analysis.pieces
        for index in piece.segment_indices
        if index in mapping
    }
    pieces: list[EvidencePiece] = []
    for index, token in enumerate(segments):
        piece = labels.get(index)
        if piece is None or (
            token in MORPHOLOGICAL_BOUNDARY_TOKENS and piece.kind != "boundary"
        ):
            piece = EvidencePiece(
                unit_id=f"boundary:{original.form_id}:{index}",
                kind="boundary",
                segment_indices=(index,),
            )
        if (
            pieces
            and pieces[-1].unit_id == piece.unit_id
            and pieces[-1].kind == piece.kind
        ):
            previous = pieces.pop()
            pieces.append(
                previous.model_copy(
                    update={"segment_indices": (*previous.segment_indices, index)}
                )
            )
        else:
            pieces.append(piece.model_copy(update={"segment_indices": (index,)}))
    # Disambiguate any piece unit_id split across a newly inserted boundary so
    # FormAnalysis.unique_occurrences stays valid and boundaries stay isolated.
    counts: dict[str, int] = {}
    for piece in pieces:
        counts[piece.unit_id] = counts.get(piece.unit_id, 0) + 1
    seen: dict[str, int] = {}
    final_pieces: list[EvidencePiece] = []
    for piece in pieces:
        if counts[piece.unit_id] > 1:
            occ = seen.get(piece.unit_id, 0) + 1
            seen[piece.unit_id] = occ
            new_kind = (
                "cognate"
                if piece.kind == "whole" and piece.cognate_set_id is not None
                else "unknown"
                if piece.kind == "whole"
                else piece.kind
            )
            new_unit_id = piece.unit_id if occ == 1 else f"{piece.unit_id}#{occ}"
            final_pieces.append(
                piece.model_copy(
                    update={
                        "unit_id": new_unit_id,
                        "kind": new_kind,
                    }
                )
            )
        else:
            final_pieces.append(piece)
    return FormAnalysis.model_validate({
        **original.analysis.model_dump(mode="python"),
        "pieces": tuple(final_pieces),
    })


def _remap_memberships(
    original: LexicalForm,
    new_segments: tuple[str, ...],
) -> tuple:
    """Project source slice positions through boundary-only edits."""
    original_phonetic_ordinal = {}
    ordinal = 0
    for index, segment in enumerate(original.segments):
        if segment in MORPHOLOGICAL_BOUNDARY_TOKENS:
            continue
        original_phonetic_ordinal[index] = ordinal
        ordinal += 1
    new_index_by_ordinal = {}
    ordinal = 0
    for index, segment in enumerate(new_segments):
        if segment in MORPHOLOGICAL_BOUNDARY_TOKENS:
            continue
        new_index_by_ordinal[ordinal] = index
        ordinal += 1
    return tuple(
        membership.model_copy(
            update={
                "segment_indices": tuple(
                    new_index_by_ordinal[original_phonetic_ordinal[index]]
                    for index in membership.segment_indices
                    if index in original_phonetic_ordinal
                )
            }
        )
        for membership in original.cognate_memberships
    )


def segment_morphemes(
    raw_arguments: WorkbenchModel,
    context: AgentContext,
    call_id: str,  # noqa: ARG001 - uniform tool signature
) -> SegmentMorphemesResult:
    arguments = SegmentMorphemesArgs.model_validate(raw_arguments)
    ids = [item.form_id for item in arguments.segmentations]
    if len(ids) != len(set(ids)):
        raise ToolInputError(
            "a segmentation request may edit each form only once",
            code="overlay-invalid-edit",
        )
    base_forms = context.forms_for_overlay(arguments.base_overlay_id)
    edited = []
    for segmentation in arguments.segmentations:
        try:
            original = base_forms[segmentation.form_id]
        except KeyError as error:
            raise ToolInputError(
                f"unknown form {segmentation.form_id!r}",
                code="unknown-form",
            ) from error
        norm_segments = reattach_standalone_stress_tokens(segmentation.segments)
        phonetic = tuple(
            segment
            for segment in norm_segments
            if segment not in MORPHOLOGICAL_BOUNDARY_TOKENS
        )
        orig_phonetic = reattach_standalone_stress_tokens(original.phonetic_segments)
        if phonetic != orig_phonetic:
            raise ToolInputError(
                f"segmentation for {segmentation.form_id!r} changes phonetic tokens",
                code="overlay-invalid-edit",
            )
        updated = original.model_dump(mode="python")
        updated["segments"] = norm_segments
        updated["analysis"] = remap_analysis(original, norm_segments)
        if segmentation.analysis_claim is not None:
            sources = tuple(source for analysis in source_analyses(original)
                for piece in analysis.pieces for source in piece.sources)
            analysis = FormAnalysis(claim="model", pieces=tuple(EvidencePiece(
                unit_id=claim.unit_id, cognate_set_id=claim.cognate_set_id,
                kind=(
                    "cognate"
                    if claim.cognate_set_id
                    else "boundary"
                    if (
                        claim.segment_indices
                        and all(
                            0 <= idx < len(norm_segments)
                            and norm_segments[idx] in MORPHOLOGICAL_BOUNDARY_TOKENS
                            for idx in claim.segment_indices
                        )
                    )
                    else "unknown"
                ),
                segment_indices=claim.segment_indices, sources=sources,
            ) for claim in segmentation.analysis_claim))
            try:
                analysis.validate_segments(len(norm_segments))
            except ValueError as error:
                raise ToolInputError(str(error), code="overlay-invalid-edit",
                    remediation="Cover each segment once in surface order; keep unknown pieces explicit.") from error
            updated["analysis"] = analysis
        updated["cognate_memberships"] = _remap_memberships(
            original,
            norm_segments,
        )
        edited.append(LexicalForm.model_validate(updated))
    forms = tuple(edited)
    overlay_id = context.store_overlay(
        forms,
        base_overlay_id=arguments.base_overlay_id,
    )
    return SegmentMorphemesResult(
        segmentation_overlay_id=overlay_id,
        forms=forms,
        rationale=arguments.rationale,
    )
