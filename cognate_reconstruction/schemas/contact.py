"""Schemas for incremental borrowing quarantine, loan stratum diagnostics & cross-concept semantic shifts.

Integrates directly with ``BorrowingAnnotation`` and ``SemanticShiftLink`` in
``cognate_reconstruction.schemas.workspace`` without duplicating ledger models.

Follows strict rationale-first Pydantic field ordering:
- ``MarkBorrowingArgs`` and ``LinkSemanticShiftArgs`` declare ``rationale: MinLen12Str`` strictly key #1.
- ``CheckLoanStratumArgs`` is pure read-only (Class C) and strictly omits ``rationale``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from cognate_reconstruction.phonology.conservatism import MarginalSegmentProfile
from cognate_reconstruction.schemas.common import (
    MinLen12Str,
    NonEmptyStr,
    WorkbenchModel,
    order_json_schema_properties,
)
from cognate_reconstruction.schemas.workspace import (
    BoardDelta,
    BorrowingAnnotation,
    CognateClusterState,
    OverlayRebindSummary,
    SemanticShiftLink,
)

BorrowingStatus = Literal["borrowed", "suspect", "inherited"]
LoanDirectionVerdict = Literal[
    "forward_supported",
    "reverse_supported",
    "ambiguous_symmetric",
    "native_regular",
    "insufficient_evidence",
]


class MarkBorrowingArgs(WorkbenchModel):
    """Tag or update borrowing metadata for a form; 'borrowed' immediately excludes it from inherited tables."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "form_id",
                "status",
                "donor",
                "recipient_node_id",
                "after_rule",
                "before_rule",
                "stratum_label",
            )
        )
    )

    rationale: MinLen12Str = Field(
        description=(
            "Comparative phonological/distributional evidence for tagging, updating, "
            "or clearing this borrowing annotation."
        ),
    )
    form_id: NonEmptyStr = Field(
        description="Target form_id from WordlistInput (resolved via workspace.forms_by_id).",
    )
    status: BorrowingStatus = Field(
        default="borrowed",
        description=(
            "'borrowed' immediately quarantines the form out of inherited correspondences/verification; "
            "'suspect' adds a non-exclusive [suspect-loan] watchlist flag; "
            "'inherited' removes a prior borrowing/suspect tag."
        ),
    )
    donor: NonEmptyStr = Field(
        default="?",
        description=(
            "Donor lineage: '?' (unknown, quarantine immediately), 'EXT_SUBSTRATE', "
            "or an active workspace node_id (leaf or internal clade != recipient)."
        ),
    )
    recipient_node_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional recipient clade node_id for clade-level borrowings (loan entered parent(C)->C "
            "and was co-inherited by C's daughters); omit or pass leaf taxon for leaf-level loans."
        ),
    )
    after_rule: NonEmptyStr | None = Field(
        default=None,
        description="Optional rule_id on recipient/donor lineage that occurred BEFORE borrowing.",
    )
    before_rule: NonEmptyStr | None = Field(
        default=None,
        description="Optional rule_id on recipient lineage that occurred AFTER borrowing (loan underwent it).",
    )
    stratum_label: str | None = Field(
        default=None,
        description="Optional human-readable contact stratum label (e.g., 'late_C_to_A').",
    )


class MarkBorrowingResult(WorkbenchModel):
    """Compact cache-safe result returned by ``mark_borrowing``."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    action: Literal["created", "updated_in_place", "reverted_to_inherited"]
    borrowing_id: NonEmptyStr | None = None
    form_id: NonEmptyStr
    taxon_id: NonEmptyStr
    concept_id: NonEmptyStr
    borrowing_status: BorrowingStatus
    previous_status: BorrowingStatus | None = None
    donor: NonEmptyStr
    previous_donor: NonEmptyStr | None = None
    recipient_node_id: NonEmptyStr | None = None
    propagated_sister_form_ids: tuple[NonEmptyStr, ...] = ()
    reverted_sister_form_ids: tuple[NonEmptyStr, ...] = ()
    after_rule: NonEmptyStr | None = None
    before_rule: NonEmptyStr | None = None
    stratum_label: str | None = None
    annotation: BorrowingAnnotation | None = None
    taxon_quarantined_loan_count: int = Field(ge=0)
    taxon_unresolved_donor_count: int = Field(ge=0)
    total_unresolved_donors: int = Field(ge=0)
    rebind_summary: OverlayRebindSummary | None = None
    summary: NonEmptyStr
    board_delta: BoardDelta


class CheckLoanStratumArgs(WorkbenchModel):
    """Read-only diagnostic probing donor lineages and relative-rule stratum brackets (no rationale)."""

    form_id: NonEmptyStr = Field(
        description="Target form_id to evaluate against candidate donor lineages and recipient rule prefixes.",
    )
    candidate_donor_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Optional subset of donor node_ids to probe (empty probes all non-ancestor leaves "
            "and internal clades with proto-forms)."
        ),
    )


class LoanStratumCandidate(WorkbenchModel):
    """One ranked ``(donor, after_rule, before_rule)`` stratum fit for a candidate loan form."""

    donor_id: NonEmptyStr
    donor_form_id: NonEmptyStr | None = None
    donor_stage_segments: tuple[str, ...]
    predicted_recipient_segments: tuple[str, ...]
    feature_ned: float = Field(ge=0.0, le=1.0)
    exact_match: bool
    donor_rules_baked_in: tuple[NonEmptyStr, ...] = ()
    recipient_rules_skipped: tuple[NonEmptyStr, ...] = ()
    recipient_rules_undergone: tuple[NonEmptyStr, ...] = ()
    suggested_after_rule: NonEmptyStr | None = None
    suggested_before_rule: NonEmptyStr | None = None
    explanation: NonEmptyStr


class CheckLoanStratumResult(WorkbenchModel):
    """Deterministic output of read-only ``check_loan_stratum``."""

    rev: int = Field(ge=0)
    form_id: NonEmptyStr
    recipient_taxon_id: NonEmptyStr
    concept_id: NonEmptyStr
    observed_segments: tuple[str, ...]
    recipient_lineage_rules: tuple[NonEmptyStr, ...] = ()
    inherited_expected_segments: tuple[str, ...] | None = None
    inherited_feature_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    candidates: tuple[LoanStratumCandidate, ...] = ()
    exotic_segment_signals: tuple[MarginalSegmentProfile, ...] = ()
    suggested_donor: NonEmptyStr = "?"
    suggested_after_rule: NonEmptyStr | None = None
    suggested_before_rule: NonEmptyStr | None = None
    inferred_recipient_clade: NonEmptyStr | None = None
    co_recipient_form_ids: tuple[NonEmptyStr, ...] = ()
    donor_inherited_feature_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    reverse_direction_feature_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    direction_verdict: LoanDirectionVerdict | None = None
    summary: NonEmptyStr


class LinkSemanticShiftArgs(WorkbenchModel):
    """Link cognate forms across distinct concepts and track root-concept candidates."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "source_concept_id",
                "target_concept_id",
                "linked_form_ids",
                "target_cognate_cluster_id",
                "proposed_root_proto_form",
                "root_concept_candidates",
                "preferred_root_concept_id",
                "shift_direction_rationale",
            )
        )
    )

    rationale: MinLen12Str = Field(
        description="Regular sound correspondence + semantic plausibility justification for linking these forms.",
    )
    source_concept_id: NonEmptyStr = Field(
        description="First concept_id participating in the semantic shift (e.g., 'C041' 'fire').",
    )
    target_concept_id: NonEmptyStr = Field(
        description="Second distinct concept_id participating in the shift (e.g., 'C089' 'warm').",
    )
    linked_form_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=2,
        description="At least 2 cognate form_ids spanning >= 2 taxa across source_concept_id and target_concept_id.",
    )
    target_cognate_cluster_id: NonEmptyStr | None = Field(
        default=None,
        description="Optional existing cognate cluster ID (e.g., 'cg41') to merge the shifted forms into.",
    )
    proposed_root_proto_form: tuple[NonEmptyStr, ...] | None = Field(
        default=None,
        description="Optional proposed shared ancestral proto-form segments (e.g., ['q', 'a', 'l', 'u']).",
    )
    root_concept_candidates: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description="Candidate original proto-root concept_ids (e.g., ['C041', 'C089']).",
    )
    preferred_root_concept_id: NonEmptyStr | None = Field(
        default=None,
        description="Preferred root concept_id (must be in root_concept_candidates) or None if genuinely ambiguous.",
    )
    shift_direction_rationale: str = Field(
        default="",
        description="Optional typological/phylogenetic rationale for shift directionality (or why ambiguous).",
    )

    @model_validator(mode="after")
    def _validate_shift_contract(self) -> LinkSemanticShiftArgs:
        if self.source_concept_id == self.target_concept_id:
            raise ValueError(
                f"source_concept_id and target_concept_id must be distinct, got {self.source_concept_id!r}"
            )
        if len(set(self.linked_form_ids)) != len(self.linked_form_ids):
            raise ValueError(
                f"Duplicate form_ids in linked_form_ids: {self.linked_form_ids}"
            )
        if (
            self.preferred_root_concept_id is not None
            and self.preferred_root_concept_id not in self.root_concept_candidates
        ):
            raise ValueError(
                f"preferred_root_concept_id {self.preferred_root_concept_id!r} must be a member of "
                f"root_concept_candidates {list(self.root_concept_candidates)}"
            )
        return self


class LinkSemanticShiftResult(WorkbenchModel):
    """Compact cache-safe result returned by ``link_semantic_shift``."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    shift_id: NonEmptyStr
    source_concept_id: NonEmptyStr
    target_concept_id: NonEmptyStr
    cognate_cluster_id: NonEmptyStr
    linked_form_ids: tuple[NonEmptyStr, ...]
    root_concept_candidates: tuple[NonEmptyStr, ...]
    preferred_root_concept_id: NonEmptyStr | None = None
    shift_link: SemanticShiftLink
    merged_cluster: CognateClusterState
    rebind_summary: OverlayRebindSummary | None = None
    summary: NonEmptyStr
    board_delta: BoardDelta


__all__ = [
    "BorrowingStatus",
    "CheckLoanStratumArgs",
    "CheckLoanStratumResult",
    "LinkSemanticShiftArgs",
    "LinkSemanticShiftResult",
    "LoanDirectionVerdict",
    "LoanStratumCandidate",
    "MarkBorrowingArgs",
    "MarkBorrowingResult",
]
