"""Explicit analysis and column provenance, independent of reference forms."""

from __future__ import annotations

import hashlib
from typing import Annotated, Any, Literal

from pydantic import Field, model_serializer, model_validator

from .common import NonEmptyStr, WorkbenchModel

EVIDENCE_CONTRACT_VERSION = "units-v2"
UNITS_V3_CONTRACT_VERSION = "units-v3"
COUNT_SEMANTICS_VERSION = "independent-etyma-v1"


def digest(value: object) -> str:
    import json
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()[:24]


class PieceSource(WorkbenchModel):
    form_id: NonEmptyStr
    membership_id: NonEmptyStr | None = None
    cognate_set_id: NonEmptyStr | None = None
    segment_indices: tuple[int, ...] = ()


PieceRole = Literal["root", "prefix", "suffix", "infix", "reduplicant"]


class EvidencePiece(WorkbenchModel):
    unit_id: NonEmptyStr
    cognate_set_id: NonEmptyStr | None = None
    kind: Literal["whole", "cognate", "unknown", "boundary", "restoration"]
    segment_indices: tuple[int, ...] = Field(min_length=1)
    sources: tuple[PieceSource, ...] = ()
    column_ids: tuple[NonEmptyStr, ...] = ()
    occurrence_index: int = Field(default=1, ge=1)
    piece_role: PieceRole | None = None
    discontinuous_group_id: NonEmptyStr | None = None

    @model_validator(mode="after")
    def indices_in_order(self):
        if tuple(sorted(set(self.segment_indices))) != self.segment_indices:
            raise ValueError("piece positions must be unique, non-negative and ordered")
        if self.segment_indices[0] < 0:
            raise ValueError("piece positions must be non-negative")
        return self

    @model_serializer(mode="wrap")
    def _serialize_piece(self, handler: Any) -> dict[str, Any]:
        # Omit units-v3 optional metadata when at default values so legacy units-v2
        # digests and JSON payloads stay 100% byte-identical.
        data: dict[str, Any] = handler(self)
        if self.occurrence_index == 1:
            data.pop("occurrence_index", None)
        if self.piece_role is None:
            data.pop("piece_role", None)
        if self.discontinuous_group_id is None:
            data.pop("discontinuous_group_id", None)
        return data


class FormAnalysis(WorkbenchModel):
    version: Literal["units-v1"] = "units-v1"  # Piece representation is unchanged.
    pieces: tuple[EvidencePiece, ...] = Field(min_length=1)
    order_status: Literal["source", "model_claim", "unresolved"] = "source"
    notes: tuple[NonEmptyStr, ...] = ()
    claim: Literal["source", "model", "approved_assembly", "identity", "unresolved_rules"]

    @model_validator(mode="after")
    def unique_occurrences(self):
        occ_keys = [(piece.unit_id, piece.occurrence_index) for piece in self.pieces]
        if len(set(occ_keys)) != len(occ_keys):
            raise ValueError(
                "repeated units need distinct (unit_id, occurrence_index) keys; no piece may overwrite another"
            )
        return self

    def validate_segments(self, length: int) -> None:
        positions = tuple(index for piece in self.pieces for index in piece.segment_indices)
        if positions != tuple(range(length)):
            raise ValueError("analysis must partition every segment in surface order")

    def compatibility_key(self) -> str:
        """Linguistic claims, excluding their separately retained histories."""
        has_v3_meta = any(
            p.occurrence_index != 1
            or p.piece_role is not None
            or p.discontinuous_group_id is not None
            for p in self.pieces
        )
        if has_v3_meta:
            return digest(
                [
                    self.order_status,
                    [
                        (
                            p.unit_id,
                            p.cognate_set_id,
                            p.kind,
                            p.segment_indices,
                            p.occurrence_index,
                            p.piece_role,
                            p.discontinuous_group_id,
                        )
                        for p in self.pieces
                    ],
                ]
            )
        return digest([self.order_status, [(p.unit_id, p.cognate_set_id, p.kind, p.segment_indices)
                                          for p in self.pieces]])


def merge_compatible_analyses(analyses):
    if not analyses or analyses[0] is None:
        return None
    if len({analysis.compatibility_key() for analysis in analyses}) != 1:
        raise ValueError("cannot merge incompatible unit claims")
    pieces = tuple(piece.model_copy(update={
        "sources": tuple(dict.fromkeys(source for analysis in analyses for source in analysis.pieces[index].sources)),
        "column_ids": tuple(dict.fromkeys(column for analysis in analyses for column in analysis.pieces[index].column_ids)),
    }) for index, piece in enumerate(analyses[0].pieces))
    claim = next((claim for claim in ("unresolved_rules", "approved_assembly", "model", "source")
                  if any(analysis.claim == claim for analysis in analyses)), analyses[0].claim)
    return analyses[0].model_copy(update={"pieces": pieces, "claim": claim,
        "notes": tuple(dict.fromkeys(note for analysis in analyses for note in analysis.notes))})


class PieceAnalysisClaim(WorkbenchModel):
    """One morphological or cognate piece slice partitioning part of a lexical form."""

    unit_id: NonEmptyStr = Field(
        description=(
            "Stable occurrence identifier for this piece within the form; must be "
            "unique across pieces in the same FormAnalysis."
        ),
    )
    cognate_set_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional cognate set identifier linking this piece across varieties; "
            "omit or set null if unknown."
        ),
    )
    segment_indices: tuple[Annotated[int, Field(ge=0)], ...] = Field(
        min_length=1,
        description=(
            "Ordered, non-negative 0-based segment indices for this piece; across "
            "all pieces of a FormAnalysis, indices must form a contiguous "
            "partition of 0..len(segments)-1 in surface order without gaps or overlaps."
        ),
    )


class UnitOrderClaim(WorkbenchModel):
    """Explicit left-to-right morpheme-unit ordering for a multi-unit concept."""

    concept_id: NonEmptyStr = Field(
        description="Concept ID whose multi-unit morpheme order is being resolved.",
    )
    rationale: NonEmptyStr = Field(
        description="Required explanation of why this morpheme order resolves the conflict.",
    )
    unit_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description=(
            "Ordered sequence of unique unit_ids specifying left-to-right morpheme "
            "order across children for this concept; changing this changes evidence_revision."
        ),
    )

    @model_validator(mode="after")
    def unique_units(self):
        if len(set(self.unit_ids)) != len(self.unit_ids):
            raise ValueError("unit order must name each unit once")
        return self


class EvidenceColumn(WorkbenchModel):
    column_id: NonEmptyStr
    unit_id: NonEmptyStr
    scope_id: NonEmptyStr
    etymon_id: NonEmptyStr | None = None
    kind: Literal["whole", "cognate", "unknown", "boundary", "restoration"] = "unknown"
    sources: tuple[PieceSource, ...] = ()


class ColumnBinding(WorkbenchModel):
    column_id: NonEmptyStr
    set_id: NonEmptyStr
    reflexes: tuple[str | None, ...]


class AssemblyWork(WorkbenchModel):
    projected_columns: int = Field(default=0, ge=0)
    candidate_tuples: int = Field(default=0, ge=0)
    alignment_calls: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    pruned_candidates: int = Field(default=0, ge=0)
