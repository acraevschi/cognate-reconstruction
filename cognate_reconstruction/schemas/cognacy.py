"""Schemas for cold-start blind cognate discovery and real-time cluster revision.

Follows strict rationale-first Pydantic field ordering:
- ``EditCognateClustersArgs`` declares ``rationale: MinLen12Str`` strictly as key #1.
- ``InspectCognateCandidatesArgs`` is pure read-only (Class C) and strictly omits ``rationale``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field

from cognate_reconstruction.schemas.common import (
    MinLen12Str,
    NonEmptyStr,
    WorkbenchModel,
    order_json_schema_properties,
)
from cognate_reconstruction.schemas.workspace import (
    BoardDelta,
    CognateClusterState,
    OverlayRebindSummary,
)

CognateEditAction = Literal["merge_forms", "split_form", "eject_false_cognate"]


CognateCandidateCategory = Literal[
    "all",
    "borderline_pairs",
    "cluster_outliers",
    "cross_concept_shifts",
]


class InspectCognateCandidatesArgs(WorkbenchModel):
    """Read-only deterministic scanner for borderline cognates, outliers, and cross-concept shifts (no rationale)."""

    concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Optional concept_ids to scan (empty scans all workspace concepts).",
    )
    include_cross_concept_shifts: bool = Field(
        default=True,
        description=(
            "Whether to project draft/committed proto-forms and sister stems forward across "
            "concepts to surface cross-concept semantic shift candidates (Dist_BIPA <= 0.15)."
        ),
    )
    category: CognateCandidateCategory = Field(
        default="all",
        description=(
            "Optional bucket filter ('all', 'borderline_pairs', 'cluster_outliers', or "
            "'cross_concept_shifts') for focused pagination."
        ),
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="Zero-based pagination offset into returned candidate bucket(s).",
    )
    limit: int = Field(
        default=25,
        ge=1,
        le=100,
        description="Maximum candidates returned per diagnostic bucket (1..100).",
    )


class BorderlineCognatePair(WorkbenchModel):
    """Within-concept form pair in the borderline LexStat-PMI band (0.25 <= P_PMI < 0.62)."""

    concept_id: NonEmptyStr
    form_a_id: NonEmptyStr
    taxon_a: NonEmptyStr
    segments_a: tuple[str, ...]
    cluster_a_id: NonEmptyStr | None = None
    form_b_id: NonEmptyStr
    taxon_b: NonEmptyStr
    segments_b: tuple[str, ...]
    cluster_b_id: NonEmptyStr | None = None
    pmi_score: float = Field(ge=0.0, le=1.0)
    feature_ned: float = Field(ge=0.0, le=1.0)
    suggestion: NonEmptyStr


class ClusterOutlierCandidate(WorkbenchModel):
    """Form inside a cognate cluster showing weak LexStat-PMI or forward-rule residual fit."""

    concept_id: NonEmptyStr
    cluster_id: NonEmptyStr
    form_id: NonEmptyStr
    taxon_id: NonEmptyStr
    segments: tuple[str, ...]
    mean_cluster_pmi: float = Field(ge=0.0, le=1.0)
    forward_predicted_segments: tuple[str, ...] | None = None
    forward_feature_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    recommended_action: Literal["eject_false_cognate", "check_loan_stratum"]
    inferred_recipient_clade: NonEmptyStr | None = None
    co_recipient_form_ids: tuple[NonEmptyStr, ...] = ()
    reason: NonEmptyStr


class CrossConceptShiftCandidate(WorkbenchModel):
    """Cross-concept forward-projection match (Dist_BIPA <= 0.15) indicating a possible semantic shift."""

    source_concept_id: NonEmptyStr
    source_cluster_id: NonEmptyStr | None = None
    source_node_id: NonEmptyStr
    source_proto_or_stem: tuple[str, ...]
    target_concept_id: NonEmptyStr
    candidate_form_id: NonEmptyStr
    candidate_taxon_id: NonEmptyStr
    candidate_segments: tuple[str, ...]
    projected_segments: tuple[str, ...]
    applied_rule_ids: tuple[NonEmptyStr, ...] = ()
    feature_ned: float = Field(ge=0.0, le=0.15)
    source_member_form_ids: tuple[NonEmptyStr, ...] = ()
    explanation: NonEmptyStr


class InspectCognateCandidatesResult(WorkbenchModel):
    """Deterministic output of read-only ``inspect_cognate_candidates``."""

    rev: int = Field(ge=0)
    tau_seed: float = Field(default=0.62, ge=0.0, le=1.0)
    borderline_min: float = Field(default=0.25, ge=0.0, le=1.0)
    cross_concept_max_ned: float = Field(default=0.15, ge=0.0, le=1.0)
    scanned_concept_count: int = Field(ge=0)
    category: CognateCandidateCategory = "all"
    offset: int = Field(default=0, ge=0)
    total_borderline_pairs: int = Field(default=0, ge=0)
    total_cluster_outliers: int = Field(default=0, ge=0)
    total_cross_concept_shift_candidates: int = Field(default=0, ge=0)
    next_offset: int | None = Field(default=None, ge=0)
    borderline_pairs: tuple[BorderlineCognatePair, ...] = ()
    cluster_outliers: tuple[ClusterOutlierCandidate, ...] = ()
    cross_concept_shift_candidates: tuple[CrossConceptShiftCandidate, ...] = ()
    summary: NonEmptyStr


class EditCognateClustersArgs(WorkbenchModel):
    """Edit workspace cognate clusters (``cg*``) for one concept with localized ``units-v3`` re-binding."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            ("rationale", "concept_id", "action", "form_ids", "target_cluster_id")
        )
    )

    rationale: MinLen12Str = Field(
        description=(
            "Comparative justification (regular sound correspondences or non-cognate mismatch) "
            "for merging, splitting, or ejecting these forms."
        ),
    )
    concept_id: NonEmptyStr = Field(
        description="Target concept_id whose cognate clusters are being revised.",
    )
    action: CognateEditAction = Field(
        description="Cluster mutation: 'merge_forms', 'split_form', or 'eject_false_cognate'.",
    )
    form_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description="One or more form_ids to merge, split, or eject.",
    )
    target_cluster_id: NonEmptyStr | None = Field(
        default=None,
        description="Optional existing cognate cluster ID (e.g., 'cg41') to merge/move into.",
    )


class EditCognateClustersResult(WorkbenchModel):
    """Compact cache-safe result returned by ``edit_cognate_clusters``."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    concept_id: NonEmptyStr
    action: CognateEditAction
    affected_cluster_ids: tuple[NonEmptyStr, ...] = ()
    updated_clusters: tuple[CognateClusterState, ...] = ()
    removed_cluster_ids: tuple[NonEmptyStr, ...] = ()
    rebind_summary: OverlayRebindSummary | None = None
    summary: NonEmptyStr
    board_delta: BoardDelta


__all__ = [
    "BorderlineCognatePair",
    "ClusterOutlierCandidate",
    "CognateCandidateCategory",
    "CognateEditAction",
    "CrossConceptShiftCandidate",
    "EditCognateClustersArgs",
    "EditCognateClustersResult",
    "InspectCognateCandidatesArgs",
    "InspectCognateCandidatesResult",
]
