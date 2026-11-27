"""Initial payload and tree-artifact schemas."""

from __future__ import annotations

from enum import StrEnum
import math
from typing import Literal

from pydantic import Field, model_validator

from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel
from cognate_reconstruction.schemas.historical import HistoricalFormBinding
from cognate_reconstruction.schemas.lexicon import ConceptMetadata, LanguageLexicon


class TreeOrigin(StrEnum):
    PROVIDED = "provided"
    INDUCED = "induced"


class DistanceMatrix(WorkbenchModel):
    taxa: tuple[NonEmptyStr, ...] = Field(min_length=2)
    values: tuple[tuple[float, ...], ...]
    method: NonEmptyStr

    @model_validator(mode="after")
    def validate_square_symmetric_matrix(self) -> DistanceMatrix:
        size = len(self.taxa)
        if len(set(self.taxa)) != size or len(self.values) != size:
            raise ValueError("distance matrix taxa must be unique and dimensions square")
        for i, row in enumerate(self.values):
            if len(row) != size:
                raise ValueError("distance matrix dimensions must be square")
            if not math.isfinite(row[i]) or abs(row[i]) > 1e-9:
                raise ValueError("distance matrix diagonal must be zero")
            for j, value in enumerate(row):
                if not math.isfinite(value):
                    raise ValueError("distance matrix values must be finite")
                if value < 0 or abs(value - self.values[j][i]) > 1e-9:
                    raise ValueError("distance matrix must be non-negative and symmetric")
        return self


class TreeArtifact(WorkbenchModel):
    newick: NonEmptyStr
    origin: TreeOrigin
    leaf_variety_ids: tuple[NonEmptyStr, ...]
    induction_method: Literal["neighbor", "upgma"] | None = None
    distance_matrix: DistanceMatrix | None = None

    @model_validator(mode="after")
    def validate_origin_metadata(self) -> TreeArtifact:
        if len(set(self.leaf_variety_ids)) != len(self.leaf_variety_ids):
            raise ValueError("tree leaf IDs must be unique")
        if self.origin is TreeOrigin.INDUCED and self.induction_method is None:
            raise ValueError("induced trees require induction_method")
        if self.origin is TreeOrigin.PROVIDED and self.induction_method is not None:
            raise ValueError("provided trees cannot declare induction_method")
        return self


class WorkbenchPayload(WorkbenchModel):
    lexicons: tuple[LanguageLexicon, ...] = Field(min_length=2)
    concepts: tuple[ConceptMetadata, ...] = ()
    newick: str | None = None
    historical_form_bindings: tuple[HistoricalFormBinding, ...] = ()
    tree_method: Literal["neighbor", "upgma"] = "neighbor"
    random_seed: int = 0

    @model_validator(mode="after")
    def validate_varieties(self) -> WorkbenchPayload:
        ids = [lexicon.variety_id for lexicon in self.lexicons]
        if len(ids) != len(set(ids)):
            raise ValueError("lexicon variety IDs must be unique")
        if self.newick is not None and not self.newick.strip():
            raise ValueError("newick must be non-empty when supplied")
        concept_ids = [concept.concept_id for concept in self.concepts]
        if len(concept_ids) != len(set(concept_ids)):
            raise ValueError("concept metadata IDs must be unique")
        sources = [
            binding.source_variety_id
            for binding in self.historical_form_bindings
        ]
        if len(sources) != len(set(sources)):
            raise ValueError(
                "historical source varieties must be unique within a payload"
            )
        if self.historical_form_bindings and self.newick is None:
            raise ValueError(
                "historical form roles require a supplied Newick tree with "
                "explicit internal node IDs"
            )
        return self


class IngestedDataset(WorkbenchModel):
    lexicons: tuple[LanguageLexicon, ...]
    tree: TreeArtifact
    concepts: tuple[ConceptMetadata, ...] = ()
    historical_form_bindings: tuple[HistoricalFormBinding, ...] = ()
