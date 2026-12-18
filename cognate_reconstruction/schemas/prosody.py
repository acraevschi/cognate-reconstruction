"""Autosegmental syllable templates and coupled tone/phonation tier schemas.

Derived deterministically from flat ``LexicalForm.segments`` without ever
altering ``LexicalForm.segments`` or legacy ``units-v2`` digests.
"""

from __future__ import annotations

import warnings
from typing import Literal

from pydantic import Field, model_validator

from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel

SyllableType = Literal["open", "sonorant_coda", "checked_stop_coda"]
ProsodicSlotRole = Literal["onset", "medial", "nucleus", "coda", "tone", "boundary"]
PhonationState = Literal["modal", "breathy", "creaky", "glottalized", "voiceless"]
RegisterState = Literal["H", "L"]


with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r'Field name "register" in "SyllableTemplate" shadows an attribute.*',
        category=UserWarning,
    )

    class SyllableTemplate(WorkbenchModel):
        """Structured syllable template referencing 0-based indices into ``segments``."""

        syllable_index: int = Field(ge=0)
        onset_indices: tuple[int, ...] = ()
        medial_indices: tuple[int, ...] = ()
        nucleus_indices: tuple[int, ...] = ()
        coda_indices: tuple[int, ...] = ()
        tone_indices: tuple[int, ...] = ()
        phonation: PhonationState = "modal"
        register: RegisterState | None = None
        stressed: bool = False
        syllable_type: SyllableType = "open"
        tone_value: str | None = None

        @property
        def all_indices(self) -> tuple[int, ...]:
            return tuple(
                sorted(
                    (
                        *self.onset_indices,
                        *self.medial_indices,
                        *self.nucleus_indices,
                        *self.coda_indices,
                        *self.tone_indices,
                    )
                )
            )

        @property
        def segmental_indices(self) -> tuple[int, ...]:
            return tuple(
                sorted(
                    (
                        *self.onset_indices,
                        *self.medial_indices,
                        *self.nucleus_indices,
                        *self.coda_indices,
                    )
                )
            )


class ProsodicWordStructure(WorkbenchModel):
    """Deterministic autosegmental decomposition of a flat IPA segment sequence."""

    form_id: NonEmptyStr | None = None
    segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    syllables: tuple[SyllableTemplate, ...] = ()
    boundary_indices: tuple[int, ...] = ()
    slot_roles: tuple[ProsodicSlotRole, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_partition(self) -> ProsodicWordStructure:
        if len(self.slot_roles) != len(self.segments):
            raise ValueError(
                f"slot_roles length ({len(self.slot_roles)}) must equal segments length ({len(self.segments)})"
            )
        covered: list[int] = list(self.boundary_indices)
        for syl in self.syllables:
            covered.extend(syl.all_indices)
        if tuple(sorted(covered)) != tuple(range(len(self.segments))):
            raise ValueError(
                "SyllableTemplate indices + boundary_indices must exactly partition 0..len(segments)-1"
            )
        return self

    def syllable_for_index(self, token_index: int) -> SyllableTemplate | None:
        for syl in self.syllables:
            if token_index in syl.all_indices:
                return syl
        return None


__all__ = [
    "PhonationState",
    "ProsodicSlotRole",
    "ProsodicWordStructure",
    "RegisterState",
    "SyllableTemplate",
    "SyllableType",
]
