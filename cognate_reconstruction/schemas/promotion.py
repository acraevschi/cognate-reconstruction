"""Schemas for Hierarchical 'Fat Clade' Macro-Family Scaling (> 15 Taxa).

All models inherit from ``WorkbenchModel`` (``strict=True, extra="forbid", frozen=True``)
and enforce rationale-first JSON key ordering on decision records (``MacroTriagePartition``
and ``MacroTriageCladeSpec``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from cognate_reconstruction.schemas.common import (
    MinLen12Str,
    MinLen16Str,
    NonEmptyStr,
    WorkbenchModel,
    order_json_schema_properties,
)
from cognate_reconstruction.schemas.wordlist_input import InputForm, TaxonSpec

PROMOTED_CLADE_DOSSIER_SCHEMA_VERSION: Literal["promoted-clade-dossier-v1"] = (
    "promoted-clade-dossier-v1"
)
MACRO_TRIAGE_PARTITION_SCHEMA_VERSION: Literal["macro-triage-partition-v1"] = (
    "macro-triage-partition-v1"
)
HIERARCHICAL_MANIFEST_SCHEMA_VERSION: Literal["hierarchical-manifest-v1"] = (
    "hierarchical-manifest-v1"
)


class PromotedCladeDossier(WorkbenchModel):
    """Structured Stage-2 -> Stage-3 handoff compiled deterministically from a Clade Sub-Session."""

    schema_version: Literal["promoted-clade-dossier-v1"] = (
        PROMOTED_CLADE_DOSSIER_SCHEMA_VERSION
    )
    subsession_id: NonEmptyStr
    taxon_spec: TaxonSpec
    primary_forms: tuple[InputForm, ...] = Field(min_length=1)
    runner_up_candidates: tuple[InputForm, ...] = ()
    relic_archaism_forms: tuple[InputForm, ...] = ()
    stripped_intra_clade_loan_count: int = Field(default=0, ge=0)
    clade_internal_merger_summary: tuple[str, ...] = ()
    final_r07_tier1_defects: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_promoted_dossier(self) -> PromotedCladeDossier:
        if self.taxon_spec.origin != "llm_reconstructed":
            raise ValueError(
                "PromotedCladeDossier.taxon_spec must have origin == 'llm_reconstructed', "
                f"got {self.taxon_spec.origin!r}"
            )
        if self.taxon_spec.subsession_id != self.subsession_id:
            raise ValueError(
                f"PromotedCladeDossier.subsession_id ({self.subsession_id!r}) must match "
                f"taxon_spec.subsession_id ({self.taxon_spec.subsession_id!r})"
            )

        expected_tid = self.taxon_spec.taxon_id
        seen_form_ids: set[str] = set()
        seen_primary_concepts: set[str] = set()

        for form in self.primary_forms:
            if form.origin != "llm_reconstructed":
                raise ValueError(
                    f"primary_forms entry {form.form_id!r} must have origin == 'llm_reconstructed'"
                )
            if form.taxon_id != expected_tid:
                raise ValueError(
                    f"primary_forms entry {form.form_id!r} taxon_id {form.taxon_id!r} "
                    f"!= {expected_tid!r}"
                )
            if form.witness_role != "primary_proto":
                raise ValueError(
                    f"primary_forms entry {form.form_id!r} must have witness_role == 'primary_proto'"
                )
            if form.candidate_rank != 1:
                raise ValueError(
                    f"primary_forms entry {form.form_id!r} must have candidate_rank == 1, "
                    f"got {form.candidate_rank!r}"
                )
            if form.concept_id in seen_primary_concepts:
                raise ValueError(
                    f"Duplicate primary_proto concept_id {form.concept_id!r} in PromotedCladeDossier"
                )
            seen_primary_concepts.add(form.concept_id)
            if form.form_id in seen_form_ids:
                raise ValueError(
                    f"Duplicate form_id {form.form_id!r} in PromotedCladeDossier"
                )
            seen_form_ids.add(form.form_id)

        for form in self.runner_up_candidates:
            if form.origin != "llm_reconstructed":
                raise ValueError(
                    f"runner_up_candidates entry {form.form_id!r} must have origin == 'llm_reconstructed'"
                )
            if form.taxon_id != expected_tid:
                raise ValueError(
                    f"runner_up_candidates entry {form.form_id!r} taxon_id {form.taxon_id!r} "
                    f"!= {expected_tid!r}"
                )
            if form.witness_role != "primary_proto":
                raise ValueError(
                    f"runner_up_candidates entry {form.form_id!r} must have witness_role == 'primary_proto'"
                )
            if form.candidate_rank is None or form.candidate_rank < 2:
                raise ValueError(
                    f"runner_up_candidates entry {form.form_id!r} must have candidate_rank >= 2, "
                    f"got {form.candidate_rank!r}"
                )
            if form.form_id in seen_form_ids:
                raise ValueError(
                    f"Duplicate form_id {form.form_id!r} in PromotedCladeDossier"
                )
            seen_form_ids.add(form.form_id)

        for form in self.relic_archaism_forms:
            if form.origin != "llm_reconstructed":
                raise ValueError(
                    f"relic_archaism_forms entry {form.form_id!r} must have origin == 'llm_reconstructed'"
                )
            if form.taxon_id != expected_tid:
                raise ValueError(
                    f"relic_archaism_forms entry {form.form_id!r} taxon_id {form.taxon_id!r} "
                    f"!= {expected_tid!r}"
                )
            if form.witness_role != "relic_archaism":
                raise ValueError(
                    f"relic_archaism_forms entry {form.form_id!r} must have witness_role == 'relic_archaism'"
                )
            if form.form_id in seen_form_ids:
                raise ValueError(
                    f"Duplicate form_id {form.form_id!r} in PromotedCladeDossier"
                )
            seen_form_ids.add(form.form_id)

        return self

    def primary_form_for_concept(self, concept_id: str) -> InputForm | None:
        """Return the rank-1 ``primary_proto`` form for ``concept_id`` if present."""
        for form in self.primary_forms:
            if form.concept_id == concept_id:
                return form
        return None

    def all_candidates_for_concept(self, concept_id: str) -> tuple[InputForm, ...]:
        """Return all Stage-2 forms (rank-1 primary, rank 2..K runner-ups, and relics) for ``concept_id``."""
        matching = [
            form
            for form in (
                *self.primary_forms,
                *self.runner_up_candidates,
                *self.relic_archaism_forms,
            )
            if form.concept_id == concept_id
        ]
        matching.sort(
            key=lambda f: (
                f.candidate_rank if f.candidate_rank is not None else 999,
                0 if f.witness_role == "primary_proto" else 1,
                f.form_id,
            )
        )
        return tuple(matching)


class MacroTriageCladeSpec(WorkbenchModel):
    """One high-confidence Stage-1 Fat Clade scheduled for an isolated Stage-2 Sub-Session."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "clade_id",
                "subsession_id",
                "member_taxon_ids",
                "mean_similarity",
                "supporting_innovations",
            )
        )
    )

    rationale: MinLen12Str
    clade_id: NonEmptyStr
    subsession_id: NonEmptyStr
    member_taxon_ids: tuple[NonEmptyStr, ...] = Field(min_length=2)
    mean_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    supporting_innovations: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _validate_clade_spec(self) -> MacroTriageCladeSpec:
        if self.clade_id == "Root":
            raise ValueError("MacroTriageCladeSpec.clade_id must not be 'Root'")
        if len(set(self.member_taxon_ids)) != len(self.member_taxon_ids):
            raise ValueError(
                f"MacroTriageCladeSpec {self.clade_id!r} contains duplicate member_taxon_ids"
            )
        if self.clade_id in set(self.member_taxon_ids):
            raise ValueError(
                f"MacroTriageCladeSpec.clade_id {self.clade_id!r} cannot collide with a member taxon_id"
            )
        if self.mean_similarity is not None and not math.isfinite(self.mean_similarity):
            raise ValueError("mean_similarity must be finite")
        return self


class MacroTriagePartition(WorkbenchModel):
    """Rationale-first Stage-1 coarse partition into disjoint Fat Clades + untouched isolates."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "schema_version",
                "dataset_id",
                "hierarchical_threshold",
                "fat_clades",
                "untouched_isolates",
            )
        )
    )

    rationale: MinLen16Str
    schema_version: Literal["macro-triage-partition-v1"] = (
        MACRO_TRIAGE_PARTITION_SCHEMA_VERSION
    )
    dataset_id: NonEmptyStr
    hierarchical_threshold: int = Field(default=15, ge=3)
    fat_clades: tuple[MacroTriageCladeSpec, ...] = ()
    untouched_isolates: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _validate_partition(self) -> MacroTriagePartition:
        seen_clade_ids: set[str] = set()
        seen_subsession_ids: set[str] = set()
        seen_taxa: set[str] = set()

        for clade in self.fat_clades:
            if clade.clade_id in seen_clade_ids:
                raise ValueError(f"Duplicate clade_id {clade.clade_id!r} in MacroTriagePartition")
            seen_clade_ids.add(clade.clade_id)
            if clade.subsession_id in seen_subsession_ids:
                raise ValueError(
                    f"Duplicate subsession_id {clade.subsession_id!r} in MacroTriagePartition"
                )
            seen_subsession_ids.add(clade.subsession_id)
            if len(clade.member_taxon_ids) > self.hierarchical_threshold:
                raise ValueError(
                    f"Fat clade {clade.clade_id!r} has {len(clade.member_taxon_ids)} members, "
                    f"exceeding hierarchical_threshold={self.hierarchical_threshold}"
                )
            for tid in clade.member_taxon_ids:
                if tid in seen_taxa:
                    raise ValueError(
                        f"Taxon {tid!r} appears in multiple clades in MacroTriagePartition"
                    )
                seen_taxa.add(tid)

        for iso in self.untouched_isolates:
            if iso in seen_taxa:
                raise ValueError(
                    f"Isolate {iso!r} duplicates a taxon already assigned in MacroTriagePartition"
                )
            seen_taxa.add(iso)

        collisions = seen_clade_ids & seen_taxa
        if collisions:
            raise ValueError(
                f"Fat clade IDs collide with input taxon IDs: {sorted(collisions)}"
            )
        if len(seen_taxa) < 2:
            raise ValueError("MacroTriagePartition must cover at least 2 taxa")
        return self

    @property
    def covered_taxon_ids(self) -> frozenset[str]:
        covered = set(self.untouched_isolates)
        for clade in self.fat_clades:
            covered.update(clade.member_taxon_ids)
        return frozenset(covered)

    @property
    def stage3_taxon_count(self) -> int:
        return len(self.fat_clades) + len(self.untouched_isolates)

    def validate_covers_taxa(self, expected_taxon_ids: Sequence[str]) -> None:
        """Validate exact disjoint cover of ``expected_taxon_ids``."""
        expected = frozenset(expected_taxon_ids)
        covered = self.covered_taxon_ids
        if covered != expected:
            missing = sorted(expected - covered)
            extra = sorted(covered - expected)
            raise ValueError(
                "MacroTriagePartition does not form an exact disjoint cover of input taxa "
                f"(missing={missing}, extra={extra})"
            )


class HierarchicalSubsessionRecord(WorkbenchModel):
    """Audit summary for one Stage-2 isolated Fat Clade sub-session."""

    subsession_id: NonEmptyStr
    clade_id: NonEmptyStr
    member_leaf_ids: tuple[NonEmptyStr, ...] = Field(min_length=2)
    final_rev: int = Field(ge=0)
    finalized: bool
    turn_count: int = Field(default=0, ge=0)
    tool_call_count: int = Field(default=0, ge=0)
    primary_form_count: int = Field(ge=0)
    runner_up_candidate_count: int = Field(default=0, ge=0)
    relic_archaism_count: int = Field(default=0, ge=0)
    stripped_intra_clade_loan_count: int = Field(default=0, ge=0)
    final_r07_tier1_defects: int = Field(default=0, ge=0)
    checkpoint_path: NonEmptyStr | None = None
    dossier_path: NonEmptyStr | None = None


class HierarchicalRunManifest(WorkbenchModel):
    """Top-level manifest persisted to ``<run_dir>/hierarchical_manifest.json``."""

    schema_version: Literal["hierarchical-manifest-v1"] = (
        HIERARCHICAL_MANIFEST_SCHEMA_VERSION
    )
    run_id: NonEmptyStr
    dataset_id: NonEmptyStr
    hierarchical_threshold: int = Field(ge=3)
    recursion_depth: int = Field(default=0, ge=0)
    input_taxon_count: int = Field(ge=2)
    stage3_taxon_ids: tuple[NonEmptyStr, ...] = Field(min_length=2)
    untouched_isolate_ids: tuple[NonEmptyStr, ...] = ()
    subsessions: tuple[HierarchicalSubsessionRecord, ...] = ()
    promoted_proto_revision_count: int = Field(default=0, ge=0)
    stitched_final_rev: int = Field(ge=0)
    final_r07_passed: bool = False
    final_r07_blocking_count: int = Field(default=0, ge=0)
    triage_manifest_path: str | None = None
    stitched_checkpoint_path: str | None = None
    submission_path: str | None = None
    substance_v2_audit_path: str | None = None


__all__ = [
    "HIERARCHICAL_MANIFEST_SCHEMA_VERSION",
    "MACRO_TRIAGE_PARTITION_SCHEMA_VERSION",
    "PROMOTED_CLADE_DOSSIER_SCHEMA_VERSION",
    "HierarchicalRunManifest",
    "HierarchicalSubsessionRecord",
    "MacroTriageCladeSpec",
    "MacroTriagePartition",
    "PromotedCladeDossier",
]
