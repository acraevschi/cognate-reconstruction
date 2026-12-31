"""Polytomy-aware, branch-length-free SynthPhylo evaluation suite (`synthphylo-eval-v2.1`).

Consumes ONLY held-out ``truth/`` sidecars (:func:`load_synthphylo_truth_bundle`) and
never imports ``conlang_cognate_generation`` or ``scipy``. Remaps opaque shuffled solver
leaf IDs via ``truth.blind_leaf_id_map``, aligns inferred internal clades strictly via
leaf-set bijection ``L(u_hat) == L(u*)``, and compresses unresolved polytomy branches
onto exact true ancestor-descendant paths ``P*(u* ~> v*)``.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
import itertools
import math
import random
import statistics
from typing import TYPE_CHECKING, Any, Literal
import unicodedata

from pydantic import Field, ValidationInfo, field_validator, model_validator

from cognate_reconstruction.evaluation.diagnostics import strip_suprasegmental_tokens
from cognate_reconstruction.evaluation.forward import compute_corpus_contrast_equivalence
from cognate_reconstruction.evaluation.metrics import (
    compare_to_nearest,
    normalized_edit_distance,
)
from cognate_reconstruction.evaluation.synthphylo_rules import (
    ALL_RULE_OPERATIONS,
    CoalescedRuleMatch,
    InferredBranchRule,
    MatchedRulePair,
    PrecisionRecallF1,
    RuleChronologyEvaluation,
    RuleFormChange,
    _effective_truth_rules_and_extensions,
    _extract_step_changes,
    compute_prf,
    evaluate_branch_rules_axis,
    feature_normalized_edit_distance,
    hungarian_max_weight_matching,
    is_stress_bookkeeper_rule,
)
from cognate_reconstruction.phonology.features import (
    reattach_standalone_stress_tokens,
    strip_stress_from_segments,
    strip_stress_marks,
)
from cognate_reconstruction.phonology.prosody import (
    explicit_stressed_syllable_indices,
    explicit_stressed_vowel_indices,
)

if TYPE_CHECKING:
    from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.ingestion.synthphylo import (
    DEFAULT_SYNTHPHYLO_REGIME,
    DEFAULT_SYNTHPHYLO_VIEW,
    SynthPhyloProtoForm,
    SynthPhyloTruthBundle,
)
from cognate_reconstruction.ingestion.tree_normalization import to_newick
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    NonEmptyStr,
    WorkbenchModel,
)
from cognate_reconstruction.schemas.historical import TargetValidity
from cognate_reconstruction.tree import TreeNode, assign_node_ids, parse_newick

SYNTHPHYLO_EVAL_SCHEMA_VERSION: Literal["synthphylo-eval-v2.1"] = "synthphylo-eval-v2.1"
SYNTHPHYLO_SUBMISSION_SCHEMA_VERSION: Literal["synthphylo-submission-v1"] = (
    "synthphylo-submission-v1"
)
OUTGROUP_ORACLE_REGIME: str = "blind_observed__with_outgroups"
DEFAULT_CRS_WEIGHTS: tuple[float, float, float] = (0.45, 0.35, 0.20)

BORROWING_STRATA: tuple[str, ...] = (
    "late_internal",
    "early_cryptic",
    "external_substrate",
    "wanderwort",
)


# ---------------------------------------------------------------------------
# 1. Submission Schemas (`WorkbenchModel`, consumed from M6/M7 runs & CLI)
# ---------------------------------------------------------------------------


class InferredBorrowing(WorkbenchModel):
    """One solver-submitted borrowing annotation (aligned with ``mark_borrowing``)."""

    form_id: NonEmptyStr
    status: Literal["borrowed", "suspect", "inherited"] = "borrowed"
    donor: NonEmptyStr = "?"
    after_rule: NonEmptyStr | None = None
    before_rule: NonEmptyStr | None = None
    stratum_label: str | None = None


class InferredCognateSpan(WorkbenchModel):
    """One morpheme/span member inside an inferred span-level cognate cluster."""

    form_id: NonEmptyStr
    segment_indices: tuple[int, ...] = Field(min_length=1)


class InferredSemanticShift(WorkbenchModel):
    """One solver-submitted cross-concept semantic shift link."""

    source_concept_id: NonEmptyStr
    target_concept_id: NonEmptyStr
    linked_form_ids: tuple[NonEmptyStr, ...] = ()
    root_concept_candidates: tuple[NonEmptyStr, ...] = ()
    preferred_root_concept_id: NonEmptyStr | None = None


class InferredOrthographyEmendation(WorkbenchModel):
    """One solver-submitted non-destructive orthography emendation overlay."""

    form_id: NonEmptyStr
    original_segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    emended_segments: tuple[NonEmptyStr, ...] = Field(min_length=1)

    @field_validator("original_segments", "emended_segments", mode="after")
    @classmethod
    def _normalize_stress_tokens(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return reattach_standalone_stress_tokens(value)


class InferredPromotedProtoRevision(WorkbenchModel):
    """One Stage-3 deep-time revision of a Stage-2 promoted clade proto-form (Axis 6)."""

    taxon_id: NonEmptyStr
    concept_id: NonEmptyStr
    member_leaf_ids: tuple[NonEmptyStr, ...] = Field(min_length=2)
    before_segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    after_segments: tuple[NonEmptyStr, ...] = Field(min_length=1)

    @field_validator("before_segments", "after_segments", mode="after")
    @classmethod
    def _normalize_stress_tokens(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return reattach_standalone_stress_tokens(value)


class SynthPhyloRunSubmission(WorkbenchModel):
    """Unified evaluation submission contract for blind, steered, and hierarchical runs."""

    schema_version: Literal["synthphylo-submission-v1"] = (
        SYNTHPHYLO_SUBMISSION_SCHEMA_VERSION
    )
    dataset_id: NonEmptyStr
    inferred_newick: NonEmptyStr
    root_ambiguity_declared: bool = False
    declared_ambiguities: tuple[str, ...] = ()
    branch_rules: tuple[InferredBranchRule, ...] = ()
    node_proto_forms: dict[NonEmptyStr, dict[NonEmptyStr, tuple[NonEmptyStr, ...]]] = (
        Field(default_factory=dict)
    )
    node_proto_candidates: dict[
        NonEmptyStr, dict[NonEmptyStr, tuple[tuple[NonEmptyStr, ...], ...]]
    ] = Field(default_factory=dict)
    forward_leaf_predictions: dict[
        NonEmptyStr, dict[NonEmptyStr, tuple[NonEmptyStr, ...]]
    ] = Field(default_factory=dict)
    borrowings: tuple[InferredBorrowing, ...] = ()
    cognate_clusters: dict[NonEmptyStr, tuple[NonEmptyStr, ...]] = Field(
        default_factory=dict
    )
    span_cognate_clusters: dict[NonEmptyStr, tuple[InferredCognateSpan, ...]] = Field(
        default_factory=dict
    )
    morpheme_boundaries: dict[NonEmptyStr, tuple[int, ...]] = Field(
        default_factory=dict
    )
    semantic_shifts: tuple[InferredSemanticShift, ...] = ()
    orthography_emendations: tuple[InferredOrthographyEmendation, ...] = ()
    promoted_proto_revisions: tuple[InferredPromotedProtoRevision, ...] = ()
    include_paradigms: bool = False

    @field_validator("declared_ambiguities", mode="before")
    @classmethod
    def _coerce_declared_ambiguities(cls, value: Any) -> Any:
        if isinstance(value, list):
            return tuple(value)
        return value

    @field_validator("node_proto_forms", "forward_leaf_predictions", mode="after")
    @classmethod
    def _normalize_nested_segment_maps(
        cls, value: dict[str, dict[str, tuple[str, ...]]]
    ) -> dict[str, dict[str, tuple[str, ...]]]:
        return {
            nid: {
                cid: reattach_standalone_stress_tokens(segs)
                for cid, segs in fmap.items()
            }
            for nid, fmap in value.items()
        }

    @field_validator("node_proto_candidates", mode="after")
    @classmethod
    def _normalize_candidate_maps(
        cls, value: dict[str, dict[str, tuple[tuple[str, ...], ...]]]
    ) -> dict[str, dict[str, tuple[tuple[str, ...], ...]]]:
        return {
            nid: {
                cid: tuple(reattach_standalone_stress_tokens(c) for c in cands)
                for cid, cands in cmap.items()
            }
            for nid, cmap in value.items()
        }


# ---------------------------------------------------------------------------
# 2. Report Schemas (`synthphylo-eval-v2`)
# ---------------------------------------------------------------------------


class PhylogenyRootingEvaluation(WorkbenchModel):
    """Axis 1: Polytomy-aware topology, generalized RF (CID), quartets & rooting."""

    generalized_rf_cid: float = Field(ge=0.0, le=1.0)
    generalized_rf_similarity: float = Field(ge=0.0, le=1.0)
    classic_normalized_rf: float = Field(ge=0.0, le=1.0)
    unrooted_splits: PrecisionRecallF1
    rooted_splits: PrecisionRecallF1
    quartets: PrecisionRecallF1
    clade_matched_node_coverage: float = Field(ge=0.0, le=1.0)
    matched_internal_node_count: int = Field(ge=0)
    total_true_internal_node_count: int = Field(ge=0)
    polytomy_calibration_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    root_exact: bool
    root_distance_edges: int = Field(ge=0)
    root_ambiguity_declared: bool = False
    matched_node_map: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    compressed_branch_paths: dict[NonEmptyStr, tuple[NonEmptyStr, ...]] = Field(
        default_factory=dict
    )
    # Observable reference tree T*_obs (zero-inherited-change edges contracted)
    observable_tree_newick: str = ""
    contracted_zero_change_nodes: tuple[NonEmptyStr, ...] = ()
    observable_generalized_rf_similarity: float = Field(ge=0.0, le=1.0)
    observable_rooted_splits: PrecisionRecallF1
    observable_unrooted_splits: PrecisionRecallF1
    observable_quartets: PrecisionRecallF1

    @model_validator(mode="before")
    @classmethod
    def _backfill_observable_fields(cls, data: Any, info: ValidationInfo) -> Any:
        if not isinstance(data, Mapping):
            return data
        updated: dict[str, Any] | None = None
        for obs_key, raw_key in (
            ("observable_generalized_rf_similarity", "generalized_rf_similarity"),
            ("observable_rooted_splits", "rooted_splits"),
            ("observable_unrooted_splits", "unrooted_splits"),
            ("observable_quartets", "quartets"),
        ):
            if obs_key not in data and raw_key in data:
                if updated is None:
                    updated = dict(data)
                updated[obs_key] = data[raw_key]
        if info.mode == "json":
            if updated is None:
                updated = dict(data)
            cbp = updated.get("compressed_branch_paths")
            if isinstance(cbp, Mapping):
                updated["compressed_branch_paths"] = {
                    k: tuple(v) if isinstance(v, list) else v for k, v in cbp.items()
                }
            czn = updated.get("contracted_zero_change_nodes")
            if isinstance(czn, list):
                updated["contracted_zero_change_nodes"] = tuple(czn)
        return updated if updated is not None else data


class BorrowingEvaluation(WorkbenchModel):
    """Axis 3: Stratified borrowing detection, donor identification & relative stratum."""

    loan_detection: PrecisionRecallF1
    by_stratum: dict[NonEmptyStr, PrecisionRecallF1] = Field(default_factory=dict)
    stratum_recall: dict[NonEmptyStr, float | None] = Field(default_factory=dict)
    unknown_donor_quarantine_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    donor_clade_exact_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    direction_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    relative_stratum_specified_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    relative_stratum_containment_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class CognacyMorphemeShiftOrthographyEvaluation(WorkbenchModel):
    """Axis 4: Form/span B-Cubed cognacy, morpheme boundaries, semantic shifts & orthography."""

    form_cognacy_bcubed: PrecisionRecallF1
    span_cognacy_bcubed: PrecisionRecallF1
    morpheme_boundary_overall: PrecisionRecallF1
    morpheme_boundary_explicit: PrecisionRecallF1
    morpheme_boundary_fused: PrecisionRecallF1
    cross_concept_shift: PrecisionRecallF1
    strict_cross_concept_shift: PrecisionRecallF1 | None = None
    neutral_t0_identical_pair_count: int = Field(default=0, ge=0)
    root_concept_candidate_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    orthography_false_emendation_rate: float = Field(ge=0.0, le=1.0)
    orthography_false_emendation_count: int = Field(default=0, ge=0)
    clean_attested_form_count: int = Field(default=0, ge=0)
    typo_recovery: PrecisionRecallF1 | None = None


class ProtoSliceMetrics(WorkbenchModel):
    """Aggregated proto-form reconstruction metrics over a slice of ``(node, concept)`` items."""

    count: int = Field(ge=0)
    evaluated_count: int = Field(ge=0)
    raw_exact_rate: float = Field(ge=0.0, le=1.0)
    raw_mean_token_ned: float = Field(ge=0.0, le=1.0)
    raw_mean_feature_ned: float = Field(ge=0.0, le=1.0)
    raw_relabel_invariant_corpus_bcubed_f1: float = Field(ge=0.0, le=1.0)
    suprasegmental_stripped_exact_rate: float = Field(ge=0.0, le=1.0)
    suprasegmental_stripped_mean_token_ned: float = Field(ge=0.0, le=1.0)
    suprasegmental_stripped_mean_feature_ned: float = Field(ge=0.0, le=1.0)
    suprasegmental_stripped_relabel_invariant_bcubed_f1: float = Field(ge=0.0, le=1.0)


class ProtoItemScore(WorkbenchModel):
    """Per-``(true_node_id, concept_id)`` score retained for paired ablation slicing."""

    true_node_id: NonEmptyStr
    concept_id: NonEmptyStr
    target_validity: NonEmptyStr
    exact: bool
    token_ned: float = Field(ge=0.0, le=1.0)
    feature_ned: float = Field(ge=0.0, le=1.0)
    suprasegmental_stripped_exact: bool


class ProtoReconstructionEvaluation(WorkbenchModel):
    """Axis 5: Oracle-stratified proto-form reconstruction across Root & matched internals."""

    overall: ProtoSliceMetrics
    full_tree_overall: ProtoSliceMetrics | None = Field(default=None)
    full_tree_validated_target: ProtoSliceMetrics | None = Field(default=None)
    root_only: ProtoSliceMetrics | None = None
    by_node: dict[NonEmptyStr, ProtoSliceMetrics] = Field(default_factory=dict)
    by_target_validity: dict[NonEmptyStr, ProtoSliceMetrics] = Field(default_factory=dict)
    by_level_0: dict[NonEmptyStr, ProtoSliceMetrics] = Field(default_factory=dict)
    by_level_i_failure_mode: dict[NonEmptyStr, ProtoSliceMetrics] = Field(
        default_factory=dict
    )
    level_i_efficiency_ratio: float | None = Field(default=None, ge=0.0)
    level_i_consistent_tie_efficiency_ratio: float | None = Field(default=None, ge=0.0)
    # Canonical whole-family Oracle-normalized metrics (`blind_observed__with_outgroups`, regime-invariant)
    full_tree_oracle_normalized_accuracy: float | None = Field(default=None, ge=0.0)
    full_tree_oracle_ceiling: float | None = Field(default=None, ge=0.0, le=1.0)
    matched_clade_oracle_normalized_accuracy: float | None = Field(default=None, ge=0.0)
    matched_clade_oracle_ceiling: float | None = Field(default=None, ge=0.0, le=1.0)
    full_tree_consistent_tie_normalized_accuracy: float | None = Field(
        default=None, ge=0.0
    )
    # Deprecated backward-compatible aliases (populated identically to canonical fields above)
    full_tree_outgroup_oracle_ceiling: float | None = Field(
        default=None, ge=0.0, le=1.0
    )
    full_tree_outgroup_oracle_efficiency: float | None = Field(default=None, ge=0.0)
    full_tree_outgroup_consistent_tie_efficiency: float | None = Field(
        default=None, ge=0.0
    )
    matched_clade_outgroup_oracle_ceiling: float | None = Field(
        default=None, ge=0.0, le=1.0
    )
    matched_clade_outgroup_oracle_efficiency: float | None = Field(
        default=None, ge=0.0
    )
    delta_ned_vs_sankoff: float | None = None
    delta_ned_vs_loo_ctmc: float | None = None
    delta_exact_vs_sankoff: float | None = None
    delta_exact_vs_loo_ctmc: float | None = None
    lexical_stress_exact_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    # SetCons / CRS subgroup-coupled summaries (additive, strictly bounded in [0, 1])
    root_set_consistent_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    matched_internal_set_consistent_accuracy: float | None = Field(
        default=None, ge=0.0, le=1.0
    )
    matched_internal_innovation_accuracy: float | None = Field(
        default=None, ge=0.0, le=1.0
    )
    subgroup_innovation_score: float | None = Field(default=None, ge=0.0, le=1.0)
    per_node_set_consistent_accuracy: dict[NonEmptyStr, float] = Field(
        default_factory=dict
    )
    item_scores: dict[NonEmptyStr, ProtoItemScore] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _sync_oracle_normalized_aliases(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        updated: dict[str, Any] | None = None
        for canonical, legacy in (
            (
                "full_tree_oracle_normalized_accuracy",
                "full_tree_outgroup_oracle_efficiency",
            ),
            ("full_tree_oracle_ceiling", "full_tree_outgroup_oracle_ceiling"),
            (
                "matched_clade_oracle_normalized_accuracy",
                "matched_clade_outgroup_oracle_efficiency",
            ),
            ("matched_clade_oracle_ceiling", "matched_clade_outgroup_oracle_ceiling"),
            (
                "full_tree_consistent_tie_normalized_accuracy",
                "full_tree_outgroup_consistent_tie_efficiency",
            ),
        ):
            c_val = data.get(canonical)
            l_val = data.get(legacy)
            if c_val is None and l_val is not None:
                if updated is None:
                    updated = dict(data)
                updated[canonical] = l_val
            elif l_val is None and c_val is not None:
                if updated is None:
                    updated = dict(data)
                updated[legacy] = c_val
        return updated if updated is not None else data


class MacroPromotionEvaluation(WorkbenchModel):
    """Axis 6 (Part B): Stage-2 vs. Stage-3 promoted proto-form revision gain."""

    total_revisions_evaluated: int = Field(ge=0)
    improved_count: int = Field(ge=0)
    regressed_count: int = Field(ge=0)
    exact_before_rate: float = Field(ge=0.0, le=1.0)
    exact_after_rate: float = Field(ge=0.0, le=1.0)
    exact_net_gain: float
    mean_ned_before: float = Field(ge=0.0, le=1.0)
    mean_ned_after: float = Field(ge=0.0, le=1.0)
    promoted_proto_revision_net_gain: float


class PairedParadigmAblationReport(WorkbenchModel):
    """Axis 6 (Part A): Paired ``(include_paradigms=True) - (include_paradigms=False)`` delta."""

    schema_version: Literal["synthphylo-eval-v2.1"] = SYNTHPHYLO_EVAL_SCHEMA_VERSION
    dataset_id: NonEmptyStr
    resolvable_item_count: int = Field(ge=0)
    control_item_count: int = Field(ge=0)
    delta_resolvable_top1_exact: float | None = None
    delta_resolvable_ned: float | None = None
    delta_root_exact: int
    delta_chronology_pair_accuracy: float | None = None
    control_subset_delta: float | None = None


class ComparativeReconstructionScoreSummary(WorkbenchModel):
    """Unified Comparative Reconstruction Score (CRS) headline summary on ``T*_obs``."""

    crs: float = Field(ge=0.0, le=1.0)
    weights: tuple[float, float, float]
    root_set_consistent_accuracy: float = Field(ge=0.0, le=1.0)
    root_mean_feature_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    subgroup_innovation_score: float = Field(ge=0.0, le=1.0)
    subgroup_topology_ceiling: float = Field(ge=0.0, le=1.0)
    matched_internal_set_consistent_accuracy: float | None = Field(
        default=None, ge=0.0, le=1.0
    )
    matched_internal_innovation_accuracy: float | None = Field(
        default=None, ge=0.0, le=1.0
    )
    coalesced_rule_f1: float = Field(ge=0.0, le=1.0)
    observable_tree_grf_similarity: float = Field(ge=0.0, le=1.0)
    false_clade_penalty_mass: float = Field(ge=0.0)
    per_node_set_consistent_accuracy: dict[NonEmptyStr, float] = Field(
        default_factory=dict
    )
    per_node_changed_set_consistent_accuracy: dict[NonEmptyStr, float] = Field(
        default_factory=dict
    )
    per_node_subgroup_weights: dict[NonEmptyStr, float] = Field(
        default_factory=dict
    )
    per_node_innovation_quality: dict[NonEmptyStr, float] = Field(
        default_factory=dict
    )


class SynthPhyloEvalReport(WorkbenchModel):
    """Complete 6-axis ``synthphylo-eval-v2.1`` evaluation report."""

    schema_version: Literal["synthphylo-eval-v2.1"] = SYNTHPHYLO_EVAL_SCHEMA_VERSION
    dataset_id: NonEmptyStr
    family_id: NonEmptyStr
    regime: NonEmptyStr
    view: NonEmptyStr
    include_paradigms: bool = False
    phylogeny: PhylogenyRootingEvaluation
    rules_chronology: RuleChronologyEvaluation
    borrowing: BorrowingEvaluation
    cognacy_morphology_orthography: CognacyMorphemeShiftOrthographyEvaluation
    proto_reconstruction: ProtoReconstructionEvaluation
    macro_promotion: MacroPromotionEvaluation | None = None
    comparative_reconstruction: ComparativeReconstructionScoreSummary | None = None


# ---------------------------------------------------------------------------
# 3. Tree & Clade Bijection Utilities (Axis 1 Core)
# ---------------------------------------------------------------------------


def _canonical_split(
    side: frozenset[str], all_leaves: frozenset[str]
) -> frozenset[str]:
    other = all_leaves - side
    if len(side) < len(other):
        return side
    if len(other) < len(side):
        return other
    return side if sorted(side) <= sorted(other) else other


def _clone_and_normalize_tree(
    root: TreeNode,
    *,
    strip_prefix: str | Sequence[str | None] | None = None,
    leaf_remap: Mapping[str, str] | None = None,
) -> tuple[TreeNode, dict[int, str], dict[str, TreeNode]]:
    """Copy a parsed TreeNode stripping optional family/blind prefixes and remapping leaf IDs."""
    if strip_prefix is None:
        prefixes: tuple[str, ...] = ()
    elif isinstance(strip_prefix, str):
        prefixes = (f"{strip_prefix}:",) if strip_prefix else ()
    else:
        prefixes = tuple(f"{p}:" for p in dict.fromkeys(p for p in strip_prefix if p))

    def _visit(node: TreeNode) -> TreeNode:
        label = node.label
        if label is not None and prefixes:
            for pfx in prefixes:
                if label.startswith(pfx):
                    label = label[len(pfx) :]
                    break
        if node.is_leaf and label is not None and leaf_remap is not None:
            label = leaf_remap.get(label, label)
        children = [_visit(c) for c in node.children]
        cloned = TreeNode(label=label, children=children, branch_length=None)
        for child in children:
            child.parent = cloned
        return cloned

    cloned_root = _visit(root)
    id_map = assign_node_ids(cloned_root)
    by_id: dict[str, TreeNode] = {}

    def _index(node: TreeNode) -> None:
        by_id[id_map[id(node)]] = node
        for child in node.children:
            _index(child)

    _index(cloned_root)
    return cloned_root, id_map, by_id


def _clade_leaf_sets(
    root: TreeNode,
    id_map: Mapping[int, str],
    *,
    leaf_remap: Mapping[str, str] | None = None,
) -> tuple[dict[str, frozenset[str]], dict[frozenset[str], str]]:
    """Compute true-leaf-namespace clade sets while keeping node keys in tree-native ID space."""
    node_to_leaves: dict[str, frozenset[str]] = {}
    leaves_to_node: dict[frozenset[str], str] = {}

    def _visit(node: TreeNode) -> frozenset[str]:
        nid = id_map[id(node)]
        if node.is_leaf:
            mapped_leaf = leaf_remap.get(nid, nid) if leaf_remap is not None else nid
            lset = frozenset({mapped_leaf})
        else:
            acc: set[str] = set()
            for child in node.children:
                acc.update(_visit(child))
            lset = frozenset(acc)
        node_to_leaves[nid] = lset
        leaves_to_node[lset] = nid
        return lset

    _visit(root)
    return node_to_leaves, leaves_to_node


def _nontrivial_unrooted_splits(
    node_to_leaves: Mapping[str, frozenset[str]],
    all_leaves: frozenset[str],
) -> set[frozenset[str]]:
    n = len(all_leaves)
    splits: set[frozenset[str]] = set()
    for lset in node_to_leaves.values():
        if 2 <= len(lset) <= n - 2:
            splits.add(_canonical_split(lset, all_leaves))
    return splits


def _nontrivial_rooted_clades(
    node_to_leaves: Mapping[str, frozenset[str]],
    all_leaves: frozenset[str],
) -> set[frozenset[str]]:
    n = len(all_leaves)
    return {lset for lset in node_to_leaves.values() if 2 <= len(lset) <= n - 1}


def _split_entropy(size_a: int, n: int) -> float:
    size_b = n - size_a
    if size_a <= 0 or size_b <= 0 or n <= 0:
        return 0.0
    pa = size_a / n
    pb = size_b / n
    return -(pa * math.log2(pa) + pb * math.log2(pb))


def _mutual_clustering_info(
    s1: frozenset[str], s2: frozenset[str], all_leaves: frozenset[str]
) -> float:
    """Smith (2020) mutual clustering information I(s1, s2) in bits."""
    n = len(all_leaves)
    if n == 0:
        return 0.0
    a1, b1 = s1, all_leaves - s1
    a2, b2 = s2, all_leaves - s2
    mi = 0.0
    for x in (a1, b1):
        lx = len(x)
        if lx == 0:
            continue
        for y in (a2, b2):
            ly = len(y)
            if ly == 0:
                continue
            inter = len(x & y)
            if inter > 0:
                mi += (inter / n) * math.log2((n * inter) / (lx * ly))
    return max(0.0, mi)


def _generalized_rf_cid(
    inferred_splits: set[frozenset[str]],
    true_splits: set[frozenset[str]],
    all_leaves: frozenset[str],
) -> float:
    """Normalized Smith (2020) Clustering Information Distance in [0.0, 1.0]."""
    n = len(all_leaves)
    if not inferred_splits and not true_splits:
        return 0.0
    h_inf = sum(_split_entropy(len(s), n) for s in inferred_splits)
    h_true = sum(_split_entropy(len(s), n) for s in true_splits)
    h_tot = h_inf + h_true
    if h_tot <= 0.0:
        return 0.0
    if not inferred_splits or not true_splits:
        return 1.0
    inf_list = sorted(inferred_splits, key=lambda s: (len(s), sorted(s)))
    true_list = sorted(true_splits, key=lambda s: (len(s), sorted(s)))
    mi_matrix = [
        [_mutual_clustering_info(s1, s2, all_leaves) for s2 in true_list]
        for s1 in inf_list
    ]
    matched = hungarian_max_weight_matching(mi_matrix)
    matched_mi = sum(w for _, _, w in matched)
    cid = 1.0 - (2.0 * matched_mi / h_tot)
    return min(1.0, max(0.0, cid))


def _resolve_quartet(
    quad: tuple[str, str, str, str],
    splits: set[frozenset[str]],
) -> tuple[frozenset[str], frozenset[str]] | None:
    """Return canonical resolved bipartition of a 4-leaf quartet, or None if unresolved star."""
    qset = frozenset(quad)
    for sp in splits:
        in_side = qset & sp
        if len(in_side) == 2:
            out_side = qset - in_side
            p1, p2 = sorted((in_side, out_side), key=lambda s: sorted(s))
            return (p1, p2)
    return None


def _evaluate_quartets(
    inferred_splits: set[frozenset[str]],
    true_splits: set[frozenset[str]],
    all_leaves: frozenset[str],
    *,
    max_exact_leaves: int = 25,
    sample_size: int = 5000,
) -> PrecisionRecallF1:
    sorted_leaves = sorted(all_leaves)
    n = len(sorted_leaves)
    if n < 4:
        return compute_prf(0, 0, 0)

    if n <= max_exact_leaves:
        quartets_iter = itertools.combinations(sorted_leaves, 4)
    else:
        rng = random.Random(20260401)
        seen: set[tuple[str, str, str, str]] = set()
        sampled: list[tuple[str, str, str, str]] = []
        while len(sampled) < sample_size:
            q = tuple(sorted(rng.sample(sorted_leaves, 4)))
            if q not in seen:
                seen.add(q)
                sampled.append(q)
        quartets_iter = iter(sampled)

    tp = 0
    fp = 0
    fn = 0
    for quad in quartets_iter:
        inf_res = _resolve_quartet(quad, inferred_splits)
        true_res = _resolve_quartet(quad, true_splits)
        if inf_res is None and true_res is None:
            continue
        if inf_res is not None and true_res is not None:
            if inf_res == true_res:
                tp += 1
            else:
                fp += 1
                fn += 1
        elif inf_res is not None:
            fp += 1
        else:
            fn += 1
    return compute_prf(tp, fp, fn)


def _compute_root_metrics(
    inferred_root: TreeNode,
    true_root: TreeNode,
    inferred_id_map: Mapping[int, str],
    true_id_map: Mapping[int, str],
    inferred_leaves_map: Mapping[str, frozenset[str]],
    true_leaves_map: Mapping[str, frozenset[str]],
    all_leaves: frozenset[str],
) -> tuple[bool, int]:
    """Compute branch-length-free ``(root_exact, root_distance_edges)`` cleanly for binary & polytomous trees."""
    inf_root_partition = frozenset(
        inferred_leaves_map[inferred_id_map[id(c)]] for c in inferred_root.children
    )
    true_root_partition = frozenset(
        true_leaves_map[true_id_map[id(c)]] for c in true_root.children
    )
    if inf_root_partition == true_root_partition:
        return True, 0

    # Build the subdivided unrooted graph of T*:
    # - Vertices are all non-root-degree-2 nodes of T* (leaves + internal nodes; binary true_root
    #   is suppressed into the edge connecting its two children, with its midpoint representing true_root!).
    adj: dict[str, set[str]] = defaultdict(set)
    split_to_edge_mid: dict[frozenset[str], str] = {}
    vertex_to_partition: dict[str, frozenset[frozenset[str]]] = {}

    def _add_subdivided_edge(u_id: str, v_id: str, side_leaves: frozenset[str]) -> str:
        split_key = _canonical_split(side_leaves, all_leaves)
        mid = f"__edge__:{min(u_id, v_id)}--{max(u_id, v_id)}"
        adj[u_id].add(mid)
        adj[mid].add(u_id)
        adj[v_id].add(mid)
        adj[mid].add(v_id)
        split_to_edge_mid[split_key] = mid
        return mid

    true_root_id = true_id_map[id(true_root)]
    if len(true_root.children) == 2:
        c0, c1 = true_root.children
        c0_id = true_id_map[id(c0)]
        c1_id = true_id_map[id(c1)]
        true_root_anchor = _add_subdivided_edge(
            c0_id, c1_id, true_leaves_map[c0_id]
        )
        start_nodes = [c0, c1]
    else:
        true_root_anchor = true_root_id
        vertex_to_partition[true_root_id] = true_root_partition
        start_nodes = [true_root]

    stack = list(start_nodes)
    visited_tree_nodes: set[int] = set()
    while stack:
        node = stack.pop()
        if id(node) in visited_tree_nodes:
            continue
        visited_tree_nodes.add(id(node))
        nid = true_id_map[id(node)]
        if not node.is_leaf:
            part_sets: list[frozenset[str]] = [
                true_leaves_map[true_id_map[id(ch)]] for ch in node.children
            ]
            outside = all_leaves - true_leaves_map[nid]
            if outside:
                part_sets.append(outside)
            vertex_to_partition[nid] = frozenset(part_sets)
        for child in node.children:
            cid = true_id_map[id(child)]
            _add_subdivided_edge(nid, cid, true_leaves_map[cid])
            stack.append(child)

    # Locate inferred root anchor in subdivided U(T*) if compatible
    inf_anchor: str | None = None
    if len(inf_root_partition) == 2:
        part_list = list(inf_root_partition)
        inf_split = _canonical_split(part_list[0], all_leaves)
        inf_anchor = split_to_edge_mid.get(inf_split)
    else:
        for vid, vpart in vertex_to_partition.items():
            if vpart == inf_root_partition:
                inf_anchor = vid
                break

    if inf_anchor is not None:
        # Shortest path in subdivided graph: 2 half-steps == 1 topological edge!
        dist_half: dict[str, int] = {true_root_anchor: 0}
        queue: deque[str] = deque([true_root_anchor])
        while queue:
            cur = queue.popleft()
            if cur == inf_anchor:
                return False, max(1, (dist_half[cur] + 1) // 2)
            for nxt in adj.get(cur, ()):
                if nxt not in dist_half:
                    dist_half[nxt] = dist_half[cur] + 1
                    queue.append(nxt)

    # Fallback when inferred root bipartition crosses a topology error:
    # count flipped shared unrooted split orientations (+1 since root is not exact).
    inf_unrooted = _nontrivial_unrooted_splits(inferred_leaves_map, all_leaves)
    true_unrooted = _nontrivial_unrooted_splits(true_leaves_map, all_leaves)
    shared = inf_unrooted & true_unrooted
    inf_rooted = _nontrivial_rooted_clades(inferred_leaves_map, all_leaves)
    true_rooted = _nontrivial_rooted_clades(true_leaves_map, all_leaves)
    flipped = 0
    for sp in shared:
        comp = all_leaves - sp
        inf_orient = (sp in inf_rooted, comp in inf_rooted)
        true_orient = (sp in true_rooted, comp in true_rooted)
        if inf_orient != true_orient:
            flipped += 1
    return False, max(1, flipped)


def _true_ancestor_path(
    u_true_id: str,
    v_true_id: str,
    true_by_id: Mapping[str, TreeNode],
    true_id_map: Mapping[int, str],
) -> tuple[str, ...] | None:
    """Return ordered true ``branch_id`` path ``P*(u* ~> v*)`` if ``u*`` is a strict ancestor of ``v*``."""
    cur = true_by_id.get(v_true_id)
    if cur is None or u_true_id == v_true_id:
        return None
    edges_rev: list[str] = []
    while cur.parent is not None:
        p_id = true_id_map[id(cur.parent)]
        c_id = true_id_map[id(cur)]
        edges_rev.append(f"{p_id}->{c_id}")
        if p_id == u_true_id:
            return tuple(reversed(edges_rev))
        cur = cur.parent
    return None


def _normalize_tokens_for_view(
    tokens: Sequence[str],
    view: str,
) -> tuple[str, ...]:
    """Normalize form tokens identically to ``_evaluate_proto_reconstruction_axis`` for ``view``."""
    nfc = tuple(unicodedata.normalize("NFC", t) for t in tokens)
    seg = strip_stress_from_segments(nfc)
    if not seg:
        return ()
    if view in {"segmental_only", "boundary_stripped_relabel"}:
        strip_bounds = view == "boundary_stripped_relabel"
        return strip_suprasegmental_tokens(seg, strip_boundaries=strip_bounds)
    return seg


def _normalize_branch_id(
    branch_id: str,
    truth: SynthPhyloTruthBundle,
) -> str:
    if "->" in branch_id:
        p_raw, c_raw = branch_id.split("->", 1)
        return (
            f"{truth.strip_family_prefix(p_raw.strip())}"
            f"->{truth.strip_family_prefix(c_raw.strip())}"
        )
    return truth.strip_family_prefix(branch_id.strip())


def _combine_branch_lengths(
    upper: float | None,
    lower: float | None,
) -> float | None:
    if upper is None:
        return lower
    if lower is None:
        return upper
    return upper + lower


def _clone_tree_with_lengths(
    root: TreeNode,
    *,
    strip_prefix: str | Sequence[str | None] | None = None,
) -> tuple[TreeNode, dict[int, str], dict[str, TreeNode]]:
    """Copy a parsed TreeNode stripping optional family/blind prefixes while preserving branch lengths."""
    if strip_prefix is None:
        prefixes: tuple[str, ...] = ()
    elif isinstance(strip_prefix, str):
        prefixes = (f"{strip_prefix}:",) if strip_prefix else ()
    else:
        prefixes = tuple(f"{p}:" for p in dict.fromkeys(p for p in strip_prefix if p))

    def _visit(node: TreeNode) -> TreeNode:
        label = node.label
        if label is not None and prefixes:
            for pfx in prefixes:
                if label.startswith(pfx):
                    label = label[len(pfx) :]
                    break
        children = [_visit(c) for c in node.children]
        cloned = TreeNode(
            label=label,
            children=children,
            branch_length=node.branch_length,
        )
        for child in children:
            child.parent = cloned
        return cloned

    cloned_root = _visit(root)
    id_map = assign_node_ids(cloned_root)
    by_id: dict[str, TreeNode] = {}

    def _index(node: TreeNode) -> None:
        by_id[id_map[id(node)]] = node
        for child in node.children:
            _index(child)

    _index(cloned_root)
    return cloned_root, id_map, by_id


def _build_observable_reference_tree(
    truth: SynthPhyloTruthBundle,
    true_parsed: TreeNode,
    *,
    view: str,
) -> tuple[
    TreeNode,
    dict[int, str],
    dict[str, TreeNode],
    dict[str, frozenset[str]],
    str,
    tuple[str, ...],
    dict[str, frozenset[str]],
    dict[str, float],
]:
    """Contract zero-inherited-change internal edges of ``T*`` into ``T*_obs``."""
    len_root, len_id_map, len_by_id = _clone_tree_with_lengths(
        true_parsed, strip_prefix=truth.family_id
    )
    root_id = len_id_map[id(len_root)]

    proto_norm_by_node: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
    for pf in truth.proto_lexicons.proto_forms:
        proto_norm_by_node[pf.node_id][pf.concept_id] = _normalize_tokens_for_view(
            pf.tokens, view
        )

    borrowed_concepts_by_branch: dict[str, set[str]] = defaultdict(set)
    for ev in truth.events.events:
        if ev.event_kind != "borrowing":
            continue
        norm_b = _normalize_branch_id(ev.branch_id, truth)
        cids = {truth.strip_family_prefix(c) for c in ev.affected_concept_ids}
        if not cids and isinstance(ev.details.get("concept_id"), str):
            raw_det_c = str(ev.details["concept_id"]).strip()
            if raw_det_c:
                cids.add(truth.strip_family_prefix(raw_det_c))
        borrowed_concepts_by_branch[norm_b].update(cids)

    inh_changed_by_node: dict[str, frozenset[str]] = {}
    delta_fned_inh_by_node: dict[str, float] = {}
    contracted_set: set[str] = set()

    for nid, node in sorted(len_by_id.items()):
        if node.is_leaf or nid == root_id or node.parent is None:
            continue
        pid = len_id_map[id(node.parent)]
        branch_id = f"{pid}->{nid}"
        borr_cids = borrowed_concepts_by_branch.get(branch_id, set())
        p_forms = proto_norm_by_node.get(pid)
        u_forms = proto_norm_by_node.get(nid)
        if p_forms and u_forms:
            changed: set[str] = set()
            delta_fned = 0.0
            for cid in sorted(set(p_forms) | set(u_forms)):
                if cid in borr_cids:
                    continue
                p_toks = p_forms.get(cid, ())
                u_toks = u_forms.get(cid, ())
                if p_toks != u_toks:
                    changed.add(cid)
                    delta_fned += feature_normalized_edit_distance(p_toks, u_toks)
            inh_changed_by_node[nid] = frozenset(changed)
            delta_fned_inh_by_node[nid] = delta_fned
            if not changed:
                contracted_set.add(nid)
        else:
            inh_changed_by_node[nid] = frozenset()
            delta_fned_inh_by_node[nid] = 0.0

    def _contract(node: TreeNode) -> list[TreeNode]:
        nid = len_id_map[id(node)]
        rebuilt_children: list[TreeNode] = []
        for child in node.children:
            rebuilt_children.extend(_contract(child))
        if nid in contracted_set:
            for ch in rebuilt_children:
                ch.branch_length = _combine_branch_lengths(
                    node.branch_length, ch.branch_length
                )
            return rebuilt_children
        rebuilt = TreeNode(
            label=node.label,
            children=rebuilt_children,
            branch_length=node.branch_length,
        )
        for ch in rebuilt_children:
            ch.parent = rebuilt
        return [rebuilt]

    obs_root = _contract(len_root)[0]
    obs_root.parent = None
    obs_id_map = assign_node_ids(obs_root)
    obs_by_id: dict[str, TreeNode] = {}

    def _index_obs(node: TreeNode) -> None:
        obs_by_id[obs_id_map[id(node)]] = node
        for ch in node.children:
            _index_obs(ch)

    _index_obs(obs_root)
    obs_node_leaves, _ = _clade_leaf_sets(obs_root, obs_id_map)
    obs_newick = to_newick(obs_root)
    return (
        obs_root,
        obs_id_map,
        obs_by_id,
        obs_node_leaves,
        obs_newick,
        tuple(sorted(contracted_set)),
        inh_changed_by_node,
        delta_fned_inh_by_node,
    )


def _evaluate_phylogeny_axis(
    truth: SynthPhyloTruthBundle,
    submission: SynthPhyloRunSubmission,
    *,
    view: str = DEFAULT_SYNTHPHYLO_VIEW,
) -> tuple[
    PhylogenyRootingEvaluation,
    dict[str, str],
    dict[tuple[str, str], tuple[str, ...]],
    dict[tuple[str, str], tuple[tuple[str, str], ...]],
    dict[str, frozenset[str]],
    dict[str, frozenset[str]],
    dict[str, str],
    dict[str, TreeNode],
    str,
    dict[str, TreeNode],
    str,
    dict[str, frozenset[str]],
    dict[str, frozenset[str]],
    dict[str, float],
]:
    true_parsed = parse_newick(truth.tree_newick)
    inf_parsed = parse_newick(submission.inferred_newick)

    # Keep inf_root node IDs strictly in solver namespace (avoiding permutation collisions like L01<->L02!),
    # remapping leaves only when computing each node's true-namespace leaf set L(u_hat).
    true_root, true_id_map, true_by_id = _clone_and_normalize_tree(
        true_parsed,
        strip_prefix=(truth.family_id, truth.blind_dataset_id),
    )
    inf_root, inf_id_map, inf_by_id = _clone_and_normalize_tree(
        inf_parsed,
        strip_prefix=(truth.family_id, truth.blind_dataset_id, submission.dataset_id),
        leaf_remap=None,
    )

    true_node_leaves, true_leaves_to_node = _clade_leaf_sets(true_root, true_id_map)
    inf_node_leaves, _ = _clade_leaf_sets(
        inf_root, inf_id_map, leaf_remap=truth.blind_leaf_id_map
    )

    true_root_id = true_id_map[id(true_root)]
    inf_root_id = inf_id_map[id(inf_root)]
    all_true_leaves = true_node_leaves[true_root_id]
    all_inf_leaves = inf_node_leaves[inf_root_id]
    if all_true_leaves != all_inf_leaves:
        raise ValueError(
            f"Inferred tree leaf set (remapped) {sorted(all_inf_leaves)} does not match "
            f"true tree leaf set {sorted(all_true_leaves)}"
        )

    # Leaf-set bijection L(u_hat) == L(u*) strictly in solver_node_id -> true_node_id
    matched_node_map: dict[str, str] = {}
    for inf_nid, lset in inf_node_leaves.items():
        true_nid = true_leaves_to_node.get(lset)
        if true_nid is not None:
            matched_node_map[inf_nid] = true_nid

    # Alias map when inferred Newick omitted the root label ("internal:root") while submission uses "Root"
    root_alias_map: dict[str, str] = {}
    if inf_root_id == "internal:root" and "Root" not in inf_by_id:
        root_alias_map["Root"] = inf_root_id

    # Aligned true path mapping P*(u* ~> v*) for every matched submission node v_sub:
    # walk up submission parent pointers to its lowest matched proper ancestor u_sub.
    # - Direct matched edge u_sub -> v_sub (chain length 1): key "u_sub->v_sub"
    # - Multi-edge chain through unmatched intermediate subclades u_sub -> w_1 -> ... -> v_sub:
    #   key "u_sub->w_1->...->v_sub", preserving the ordered edge chain for rule composition.
    branch_to_true_path: dict[tuple[str, str], tuple[str, ...]] = {}
    branch_chains: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {}
    compressed_branch_paths: dict[str, tuple[str, ...]] = {}

    def _walk_aligned_paths(node: TreeNode) -> None:
        v_id = inf_id_map[id(node)]
        v_true = matched_node_map.get(v_id)
        if v_true is not None and node.parent is not None:
            nodes_rev: list[str] = [v_id]
            cur = node.parent
            u_id: str | None = None
            u_true: str | None = None
            while cur is not None:
                cid = inf_id_map[id(cur)]
                nodes_rev.append(cid)
                ctrue = matched_node_map.get(cid)
                if ctrue is not None and ctrue != v_true:
                    u_id = cid
                    u_true = ctrue
                    break
                cur = cur.parent
            if u_id is not None and u_true is not None:
                tpath = _true_ancestor_path(u_true, v_true, true_by_id, true_id_map)
                if tpath is not None:
                    node_chain = tuple(reversed(nodes_rev))
                    edge_chain = tuple(
                        (node_chain[i], node_chain[i + 1])
                        for i in range(len(node_chain) - 1)
                    )
                    branch_to_true_path[(u_id, v_id)] = tpath
                    branch_chains[(u_id, v_id)] = edge_chain
                    compressed_branch_paths["->".join(node_chain)] = tpath
        for child in node.children:
            _walk_aligned_paths(child)

    _walk_aligned_paths(inf_root)

    # Unrooted & rooted split P/R/F1
    inf_unrooted = _nontrivial_unrooted_splits(inf_node_leaves, all_true_leaves)
    true_unrooted = _nontrivial_unrooted_splits(true_node_leaves, all_true_leaves)
    unrooted_tp = len(inf_unrooted & true_unrooted)
    unrooted_fp = len(inf_unrooted - true_unrooted)
    unrooted_fn = len(true_unrooted - inf_unrooted)
    unrooted_prf = compute_prf(unrooted_tp, unrooted_fp, unrooted_fn)

    inf_rooted = _nontrivial_rooted_clades(inf_node_leaves, all_true_leaves)
    true_rooted = _nontrivial_rooted_clades(true_node_leaves, all_true_leaves)
    rooted_tp = len(inf_rooted & true_rooted)
    rooted_fp = len(inf_rooted - true_rooted)
    rooted_fn = len(true_rooted - inf_rooted)
    rooted_prf = compute_prf(rooted_tp, rooted_fp, rooted_fn)

    # Generalized RF (Smith CID) & classic normalized RF
    gen_rf_cid = _generalized_rf_cid(inf_unrooted, true_unrooted, all_true_leaves)
    classic_denom = len(inf_unrooted) + len(true_unrooted)
    classic_rf = (
        len(inf_unrooted ^ true_unrooted) / classic_denom
        if classic_denom > 0
        else 0.0
    )

    # Quartets
    quartets_prf = _evaluate_quartets(inf_unrooted, true_unrooted, all_true_leaves)

    # Clade-matched non-root internal node coverage
    true_non_root_internals = {
        nid
        for nid, node in true_by_id.items()
        if not node.is_leaf and nid != true_root_id
    }
    matched_true_non_root = {
        t_nid for t_nid in matched_node_map.values() if t_nid in true_non_root_internals
    }
    clade_cov = (
        len(matched_true_non_root) / len(true_non_root_internals)
        if true_non_root_internals
        else 1.0
    )

    # Polytomy calibration rate over true polytomies & linkage-radiation clades
    linkage_parent_nodes: set[str] = set()
    for tr in truth.branch_rules.rules:
        if tr.linkage_group_id is not None and "->" in tr.branch_id:
            linkage_parent_nodes.add(tr.branch_id.split("->", 1)[0])
    true_polytomy_nodes = {
        nid
        for nid, node in true_by_id.items()
        if (not node.is_leaf and len(node.children) >= 3) or nid in linkage_parent_nodes
    }
    polytomy_cal: float | None = None
    if true_polytomy_nodes:
        true_to_inf_node = {v: k for k, v in matched_node_map.items() if k in inf_by_id}
        calibrated = 0
        for t_nid in true_polytomy_nodes:
            inf_nid = true_to_inf_node.get(t_nid)
            if inf_nid is not None and len(inf_by_id[inf_nid].children) >= 3:
                calibrated += 1
        polytomy_cal = calibrated / len(true_polytomy_nodes)

    # Branch-length-free rooting accuracy
    root_exact, root_dist = _compute_root_metrics(
        inf_root,
        true_root,
        inf_id_map,
        true_id_map,
        inf_node_leaves,
        true_node_leaves,
        all_true_leaves,
    )

    # Observable reference tree T*_obs (zero-inherited-change internal edges contracted)
    (
        obs_true_root,
        obs_true_id_map,
        obs_true_by_id,
        obs_true_node_leaves,
        obs_tree_newick,
        contracted_zero_change_nodes,
        inh_changed_by_node,
        delta_fned_inh_by_node,
    ) = _build_observable_reference_tree(truth, true_parsed, view=view)
    obs_true_root_id = obs_true_id_map[id(obs_true_root)]

    obs_true_unrooted = _nontrivial_unrooted_splits(
        obs_true_node_leaves, all_true_leaves
    )
    obs_unrooted_prf = compute_prf(
        len(inf_unrooted & obs_true_unrooted),
        len(inf_unrooted - obs_true_unrooted),
        len(obs_true_unrooted - inf_unrooted),
    )
    obs_true_rooted = _nontrivial_rooted_clades(
        obs_true_node_leaves, all_true_leaves
    )
    obs_rooted_prf = compute_prf(
        len(inf_rooted & obs_true_rooted),
        len(inf_rooted - obs_true_rooted),
        len(obs_true_rooted - inf_rooted),
    )
    obs_gen_rf_cid = _generalized_rf_cid(
        inf_unrooted, obs_true_unrooted, all_true_leaves
    )
    obs_quartets_prf = _evaluate_quartets(
        inf_unrooted, obs_true_unrooted, all_true_leaves
    )

    report = PhylogenyRootingEvaluation(
        generalized_rf_cid=gen_rf_cid,
        generalized_rf_similarity=1.0 - gen_rf_cid,
        classic_normalized_rf=classic_rf,
        unrooted_splits=unrooted_prf,
        rooted_splits=rooted_prf,
        quartets=quartets_prf,
        clade_matched_node_coverage=clade_cov,
        matched_internal_node_count=len(matched_true_non_root) + 1,
        total_true_internal_node_count=len(true_non_root_internals) + 1,
        polytomy_calibration_rate=polytomy_cal,
        root_exact=root_exact,
        root_distance_edges=root_dist,
        root_ambiguity_declared=submission.root_ambiguity_declared,
        matched_node_map=matched_node_map,
        compressed_branch_paths=compressed_branch_paths,
        observable_tree_newick=obs_tree_newick,
        contracted_zero_change_nodes=contracted_zero_change_nodes,
        observable_generalized_rf_similarity=1.0 - obs_gen_rf_cid,
        observable_rooted_splits=obs_rooted_prf,
        observable_unrooted_splits=obs_unrooted_prf,
        observable_quartets=obs_quartets_prf,
    )
    return (
        report,
        matched_node_map,
        branch_to_true_path,
        branch_chains,
        inf_node_leaves,
        true_node_leaves,
        root_alias_map,
        inf_by_id,
        inf_root_id,
        obs_true_by_id,
        obs_true_root_id,
        obs_true_node_leaves,
        inh_changed_by_node,
        delta_fned_inh_by_node,
    )


def _safe_set_prf(
    n_matched_inf: int,
    n_total_inf: int,
    n_matched_true: int,
    n_total_true: int,
) -> PrecisionRecallF1:
    """Compute set-level P/R/F1 safely under polytomy compression and multi-edge chains."""
    if n_total_inf == 0 and n_total_true == 0:
        return PrecisionRecallF1(
            precision=1.0,
            recall=1.0,
            f1=1.0,
            true_positives=0,
            false_positives=0,
            false_negatives=0,
        )
    precision = (n_matched_inf / n_total_inf) if n_total_inf > 0 else 1.0
    recall = (n_matched_true / n_total_true) if n_total_true > 0 else 0.0
    denom = precision + recall
    f1 = (
        (2.0 * precision * recall / denom)
        if (denom > 0 and precision > 0.0 and recall > 0.0)
        else 0.0
    )
    return PrecisionRecallF1(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positives=n_matched_true,
        false_positives=max(0, n_total_inf - n_matched_inf),
        false_negatives=max(0, n_total_true - n_matched_true),
    )


def _evaluate_branch_rules_with_chains(
    *,
    truth: SynthPhyloTruthBundle,
    inferred_rules: Sequence[InferredBranchRule],
    branch_to_true_path: Mapping[tuple[str, str], tuple[str, ...]],
    branch_chains: Mapping[tuple[str, str], tuple[tuple[str, str], ...]],
    inferred_node_proto_forms: Mapping[str, Mapping[str, Sequence[str]]],
    matched_node_map: Mapping[str, str],
    forward_leaf_predictions: Mapping[str, Mapping[str, Sequence[str]]],
    match_threshold: float,
) -> RuleChronologyEvaluation:
    """Evaluate Axis 2 rules across direct matched edges and multi-edge composed chains.

    When every aligned path is a single direct matched edge (no unmatched intermediate
    submission nodes), delegates directly to :func:`evaluate_branch_rules_axis` for
    bit-for-bit identical behavior.

    When a submission inserts unmatched intermediate subclades (e.g., over-resolving a
    true polytomy ``u_sub -> w_1 -> ... -> w_m -> v_sub``), composes the ordered rule
    sequence ``[rules(u_sub -> w_1), ..., rules(w_m -> v_sub)]`` chronologically against
    ``P*(u* ~> v*)``, maps matched pairs back to their original submission edges/IDs, and
    deduplicates shared-prefix rules so every unique submitted rule
    ``(parent_id, child_id, rule_id)`` is counted at most once in precision/FP accounting.
    """
    has_multi_edge_chain = any(len(chain) > 1 for chain in branch_chains.values())
    if not has_multi_edge_chain:
        return evaluate_branch_rules_axis(
            truth=truth,
            inferred_rules=inferred_rules,
            branch_to_true_path=branch_to_true_path,
            inferred_node_proto_forms=inferred_node_proto_forms,
            matched_node_map=matched_node_map,
            forward_leaf_predictions=forward_leaf_predictions,
            match_threshold=match_threshold,
        )

    orig_by_edge: dict[tuple[str, str], list[InferredBranchRule]] = defaultdict(list)
    for ir in inferred_rules:
        orig_by_edge[(ir.parent_id, ir.child_id)].append(ir)
    for edge_key in orig_by_edge:
        orig_by_edge[edge_key].sort(key=lambda r: (r.step_order, r.rule_id))

    composed_rules: list[InferredBranchRule] = []
    synth_to_orig: dict[tuple[str, str], InferredBranchRule] = {}

    for chain_idx, ((u_sub, v_sub), edge_chain) in enumerate(
        sorted(branch_chains.items())
    ):
        if (u_sub, v_sub) not in branch_to_true_path:
            continue
        composed_branch_str = f"{u_sub}->{v_sub}"
        composed_pos = 0
        for edge in edge_chain:
            for orig_ir in orig_by_edge.get(edge, ()):
                synth_rid = f"__chain_{chain_idx}_{composed_pos}__:{orig_ir.rule_id}"
                synth_to_orig[(composed_branch_str, synth_rid)] = orig_ir
                composed_rules.append(
                    orig_ir.model_copy(
                        update={
                            "parent_id": u_sub,
                            "child_id": v_sub,
                            "step_order": composed_pos,
                            "rule_id": synth_rid,
                        }
                    )
                )
                composed_pos += 1

    chain_orig_key_map: dict[tuple[str, str], tuple[str, str, str]] = {
        k: (ir.parent_id, ir.child_id, ir.rule_id)
        for k, ir in synth_to_orig.items()
    }
    composed_chain_branches = frozenset(
        (u_sub, v_sub)
        for (u_sub, v_sub), edge_chain in branch_chains.items()
        if (u_sub, v_sub) in branch_to_true_path and len(edge_chain) > 1
    )
    raw_eval = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=tuple(composed_rules),
        branch_to_true_path=branch_to_true_path,
        inferred_node_proto_forms=inferred_node_proto_forms,
        matched_node_map=matched_node_map,
        forward_leaf_predictions=forward_leaf_predictions,
        match_threshold=match_threshold,
        chain_orig_key_map=chain_orig_key_map,
        composed_chain_branches=composed_chain_branches,
    )

    # Map synthetic composed matches back to original submission edges/IDs and deduplicate
    # shared-prefix matches targeting the exact same (true_branch, true_rule_id).
    dedup_pairs: dict[
        tuple[str, str, str, str], tuple[MatchedRulePair, InferredBranchRule]
    ] = {}
    for mr in raw_eval.matched_rules:
        orig_ir = synth_to_orig.get((mr.inferred_branch, mr.inferred_rule_id))
        if orig_ir is None:
            continue
        orig_branch_str = f"{orig_ir.parent_id}->{orig_ir.child_id}"
        remapped_mr = mr.model_copy(
            update={
                "inferred_branch": orig_branch_str,
                "inferred_rule_id": orig_ir.rule_id,
            }
        )
        pair_key = (orig_branch_str, orig_ir.rule_id, mr.true_branch, mr.true_rule_id)
        existing = dedup_pairs.get(pair_key)
        if existing is None or (
            remapped_mr.similarity > existing[0].similarity
            or (
                remapped_mr.similarity == existing[0].similarity
                and (remapped_mr.inferred_order, remapped_mr.true_order)
                < (existing[0].inferred_order, existing[0].true_order)
            )
        ):
            dedup_pairs[pair_key] = (remapped_mr, orig_ir)

    # Order deterministically with highest similarity last per (inferred_branch, inferred_rule_id)
    # so single-entry downstream lookups (e.g. HTML visualizer) reflect the strongest match.
    ordered_entries = sorted(
        dedup_pairs.values(),
        key=lambda item: (
            item[0].inferred_branch,
            item[0].inferred_order,
            item[0].inferred_rule_id,
            item[0].similarity,
            item[0].true_branch,
            item[0].true_rule_id,
        ),
    )

    remapped_matched_pairs: list[MatchedRulePair] = []
    matched_true_keys: set[tuple[str, str]] = set()
    matched_orig_inf_keys: set[tuple[str, str, str]] = set()
    matched_true_by_op: dict[str, set[tuple[str, str]]] = defaultdict(set)
    matched_orig_inf_by_op: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    nat_class_f1s: list[float] = []

    best_qual_map: dict[str, tuple[float, str]] = {}
    best_bare_map: dict[str, tuple[float, str]] = {}

    for remapped_mr, orig_ir in ordered_entries:
        remapped_matched_pairs.append(remapped_mr)
        t_key = (remapped_mr.true_branch, remapped_mr.true_rule_id)
        i_key = (orig_ir.parent_id, orig_ir.child_id, orig_ir.rule_id)
        matched_true_keys.add(t_key)
        matched_orig_inf_keys.add(i_key)
        matched_true_by_op[remapped_mr.true_operation].add(t_key)
        matched_orig_inf_by_op[orig_ir.operation].add(i_key)
        if remapped_mr.natural_class_f1 is not None:
            nat_class_f1s.append(remapped_mr.natural_class_f1)

        true_target_str = f"{remapped_mr.true_branch}:{remapped_mr.true_rule_id}"
        qual_key = f"{remapped_mr.inferred_branch}:{orig_ir.rule_id}"
        prev_q = best_qual_map.get(qual_key)
        if prev_q is None or remapped_mr.similarity >= prev_q[0]:
            best_qual_map[qual_key] = (remapped_mr.similarity, true_target_str)
        prev_b = best_bare_map.get(orig_ir.rule_id)
        if prev_b is None or remapped_mr.similarity >= prev_b[0]:
            best_bare_map[orig_ir.rule_id] = (remapped_mr.similarity, true_target_str)

    inferred_to_true_rule_map: dict[str, str] = {}
    for bare_id, (_, t_str) in best_bare_map.items():
        inferred_to_true_rule_map[bare_id] = t_str
    for qual_key, (_, t_str) in best_qual_map.items():
        inferred_to_true_rule_map[qual_key] = t_str
    # Preserve any prosody_shift mappings for syllable-tier STRESS > ... rules from raw_eval
    for (composed_branch_str, synth_rid), orig_ir in synth_to_orig.items():
        if not is_stress_bookkeeper_rule(orig_ir):
            continue
        mapped_t = raw_eval.inferred_to_true_rule_map.get(
            f"{composed_branch_str}:{synth_rid}"
        ) or raw_eval.inferred_to_true_rule_map.get(synth_rid)
        if mapped_t is not None:
            orig_branch_str = f"{orig_ir.parent_id}->{orig_ir.child_id}"
            inferred_to_true_rule_map.setdefault(orig_ir.rule_id, mapped_t)
            inferred_to_true_rule_map.setdefault(
                f"{orig_branch_str}:{orig_ir.rule_id}", mapped_t
            )

    eff_truth = _effective_truth_rules_and_extensions(truth)
    unobservable_true_keys: set[tuple[str, str]] = set(eff_truth.unobservable_true_keys)
    all_true_keys = {
        (tr.branch_id, tr.rule_id)
        for tr in eff_truth.rules
        if (tr.branch_id, tr.rule_id) not in unobservable_true_keys
    }
    seg_orig_inferred = [
        ir for ir in inferred_rules if not is_stress_bookkeeper_rule(ir)
    ]
    all_orig_inf_keys = {
        (ir.parent_id, ir.child_id, ir.rule_id) for ir in seg_orig_inferred
    }
    overall_prf = _safe_set_prf(
        len(matched_orig_inf_keys),
        len(all_orig_inf_keys),
        len(matched_true_keys),
        len(all_true_keys),
    )

    true_by_op: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for tr in eff_truth.rules:
        if (tr.branch_id, tr.rule_id) not in unobservable_true_keys:
            true_by_op[tr.operation].add((tr.branch_id, tr.rule_id))
    inf_by_op: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    for ir in seg_orig_inferred:
        inf_by_op[ir.operation].add((ir.parent_id, ir.child_id, ir.rule_id))

    per_operation: dict[str, PrecisionRecallF1] = {
        op: _safe_set_prf(
            len(matched_orig_inf_by_op[op]),
            len(inf_by_op[op]),
            len(matched_true_by_op[op]),
            len(true_by_op[op]),
        )
        for op in ALL_RULE_OPERATIONS
    }

    nat_f1_mean = statistics.fmean(nat_class_f1s) if nat_class_f1s else None

    # Remap post-Hungarian coalesced matches and constituent rule maps back to original submission
    # edges/IDs, deduplicating exact (true_branch, true_rule_id, orig_unit_keys) entries across
    # shared ancestor chains and preventing any orig_key overlap across distinct units for the
    # same (true_branch, true_rule_id) so no orig_key is double-counted in coalesced_distinct_units.
    dedup_coalesced: dict[
        tuple[str, str, frozenset[tuple[str, str, str]]],
        tuple[CoalescedRuleMatch, list[tuple[InferredBranchRule, int]]],
    ] = {}
    for cm in raw_eval.coalesced_matches:
        mapped_constituents: list[tuple[InferredBranchRule, int]] = []
        for synth_rid, ord_idx in zip(
            cm.constituent_rule_ids, cm.constituent_orders, strict=True
        ):
            orig_ir = synth_to_orig.get((cm.inferred_branch, synth_rid))
            if orig_ir is not None:
                mapped_constituents.append((orig_ir, ord_idx))
        if not mapped_constituents:
            continue

        orig_rule_ids = tuple(ir.rule_id for ir, _ in mapped_constituents)
        orig_branches = tuple(
            f"{ir.parent_id}->{ir.child_id}" for ir, _ in mapped_constituents
        )
        orig_orders = tuple(ord_idx for _, ord_idx in mapped_constituents)
        remapped_cm = cm.model_copy(
            update={
                "constituent_rule_ids": orig_rule_ids,
                "constituent_branches": orig_branches,
                "constituent_orders": orig_orders,
            }
        )
        unit_keys = frozenset(
            (ir.parent_id, ir.child_id, ir.rule_id) for ir, _ in mapped_constituents
        )
        c_dedup_key = (cm.true_branch, cm.true_rule_id, unit_keys)
        existing_c = dedup_coalesced.get(c_dedup_key)
        if existing_c is None or (
            remapped_cm.similarity > existing_c[0].similarity
            or (
                remapped_cm.similarity == existing_c[0].similarity
                and (remapped_cm.constituent_orders, remapped_cm.inferred_branch)
                < (existing_c[0].constituent_orders, existing_c[0].inferred_branch)
            )
        ):
            dedup_coalesced[c_dedup_key] = (remapped_cm, mapped_constituents)

    by_true_target: dict[
        tuple[str, str],
        list[
            tuple[
                frozenset[tuple[str, str, str]],
                CoalescedRuleMatch,
                list[tuple[InferredBranchRule, int]],
            ]
        ],
    ] = defaultdict(list)
    for (tb, tr_id, u_keys), (r_cm, m_const) in dedup_coalesced.items():
        by_true_target[(tb, tr_id)].append((u_keys, r_cm, m_const))

    kept_coalesced_entries: list[
        tuple[
            frozenset[tuple[str, str, str]],
            CoalescedRuleMatch,
            list[tuple[InferredBranchRule, int]],
        ]
    ] = []
    for _t_key, entries in sorted(by_true_target.items()):
        entries.sort(
            key=lambda item: (
                -round(item[1].similarity, 12),
                -len(item[0]),
                tuple(sorted(item[0])),
                item[1].inferred_branch,
            )
        )
        used_orig_for_t: set[tuple[str, str, str]] = set()
        for u_keys, r_cm, m_const in entries:
            if not u_keys.isdisjoint(used_orig_for_t):
                continue
            used_orig_for_t.update(u_keys)
            kept_coalesced_entries.append((u_keys, r_cm, m_const))

    kept_coalesced_entries.sort(
        key=lambda item: (
            item[1].inferred_branch,
            item[1].true_order,
            item[1].true_branch,
            item[1].true_rule_id,
            item[1].constituent_orders,
        )
    )

    remapped_coalesced_matches: list[CoalescedRuleMatch] = []
    coalesced_matched_true_keys: set[tuple[str, str]] = set()
    coalesced_matched_orig_inf_keys: set[tuple[str, str, str]] = set()
    coalesced_distinct_units: set[frozenset[tuple[str, str, str]]] = set()
    best_c_qual_map: dict[str, tuple[float, str]] = {}
    best_c_bare_map: dict[str, tuple[float, str]] = {}

    seen_orig_target: dict[tuple[str, str, str], tuple[str, str]] = {}
    for unit_keys, remapped_cm, mapped_constituents in kept_coalesced_entries:
        t_key = (remapped_cm.true_branch, remapped_cm.true_rule_id)
        for o_key in unit_keys:
            prev_t = seen_orig_target.get(o_key)
            assert prev_t is None or prev_t == t_key, (
                f"Cloned orig_key {o_key!r} mapped to two distinct truth rules: "
                f"{prev_t!r} vs {t_key!r}"
            )
            seen_orig_target[o_key] = t_key
        remapped_coalesced_matches.append(remapped_cm)
        coalesced_matched_true_keys.add(t_key)
        coalesced_matched_orig_inf_keys.update(unit_keys)
        coalesced_distinct_units.add(unit_keys)

        true_target_str = f"{remapped_cm.true_branch}:{remapped_cm.true_rule_id}"
        for orig_ir, _ in mapped_constituents:
            orig_branch_str = f"{orig_ir.parent_id}->{orig_ir.child_id}"
            qual_key = f"{orig_branch_str}:{orig_ir.rule_id}"
            prev_q = best_c_qual_map.get(qual_key)
            if prev_q is None or remapped_cm.similarity >= prev_q[0]:
                best_c_qual_map[qual_key] = (remapped_cm.similarity, true_target_str)
            prev_b = best_c_bare_map.get(orig_ir.rule_id)
            if prev_b is None or remapped_cm.similarity >= prev_b[0]:
                best_c_bare_map[orig_ir.rule_id] = (remapped_cm.similarity, true_target_str)

    coalesced_inferred_to_true_rule_map: dict[str, str] = {}
    for bare_id, (_, t_str) in best_c_bare_map.items():
        coalesced_inferred_to_true_rule_map[bare_id] = t_str
    for qual_key, (_, t_str) in best_c_qual_map.items():
        coalesced_inferred_to_true_rule_map[qual_key] = t_str
    for k, v in inferred_to_true_rule_map.items():
        coalesced_inferred_to_true_rule_map.setdefault(k, v)

    coalesced_unmatched_orig_count = len(
        all_orig_inf_keys - coalesced_matched_orig_inf_keys
    )
    coalesced_inferred_unit_count = (
        len(coalesced_distinct_units) + coalesced_unmatched_orig_count
    )
    coalesced_prf = _safe_set_prf(
        len(coalesced_distinct_units),
        coalesced_inferred_unit_count,
        len(coalesced_matched_true_keys),
        len(all_true_keys),
    )

    remapped_unparseable: dict[str, str] = {}
    for err_key, err_msg in raw_eval.unparseable_rule_errors.items():
        if ":" in err_key:
            b_str, s_rid = err_key.split(":", 1)
            orig_ir = synth_to_orig.get((b_str, s_rid))
            if orig_ir is not None:
                remapped_unparseable[
                    f"{orig_ir.parent_id}->{orig_ir.child_id}:{orig_ir.rule_id}"
                ] = err_msg
                continue
        remapped_unparseable[err_key] = err_msg

    return raw_eval.model_copy(
        update={
            "rule_extension_overall": overall_prf,
            "per_operation": per_operation,
            "natural_class_generalization_f1": nat_f1_mean,
            "matched_rules": tuple(remapped_matched_pairs),
            "inferred_to_true_rule_map": inferred_to_true_rule_map,
            "unparseable_rule_errors": remapped_unparseable,
            "coalesced_matched_truth_count": len(coalesced_matched_true_keys),
            "coalesced_inferred_unit_count": coalesced_inferred_unit_count,
            "coalesced_extensional_precision": coalesced_prf.precision,
            "coalesced_extensional_recall": coalesced_prf.recall,
            "coalesced_extensional_f1": coalesced_prf.f1,
            "coalesced_matches": tuple(remapped_coalesced_matches),
            "coalesced_inferred_to_true_rule_map": coalesced_inferred_to_true_rule_map,
        }
    )


# ---------------------------------------------------------------------------
# 4. Axis 3: Borrowing Detection, Donor & Relative Stratum
# ---------------------------------------------------------------------------


def _classify_borrowing_stratum(
    donor_node_id: str | None,
    details: Mapping[str, object],
) -> str:
    if details.get("wanderwort_chain_id") or int(details.get("wanderwort_hop") or 0) >= 1:
        return "wanderwort"
    if donor_node_id == "EXT_SUBSTRATE" or bool(details.get("is_external_substrate")):
        return "external_substrate"
    if bool(details.get("is_cryptic")) or float(details.get("loan_age_fraction") or 0.0) >= 0.35:
        return "early_cryptic"
    return "late_internal"


def _build_inferred_parent_map(
    inferred_newick: str,
) -> tuple[dict[str, str], set[str]]:
    """Return ``(child_id -> parent_id, leaf_ids)`` in normalized Newick node-ID namespace."""
    inf_root = parse_newick(inferred_newick)
    inf_id_map = assign_node_ids(inf_root)
    parent_map: dict[str, str] = {}
    leaf_ids: set[str] = set()

    def _walk(node: TreeNode) -> None:
        nid = inf_id_map[id(node)]
        if node.is_leaf:
            leaf_ids.add(nid)
            return
        for child in node.children:
            cid = inf_id_map[id(child)]
            parent_map[cid] = nid
            _walk(child)

    _walk(inf_root)
    return parent_map, leaf_ids


def _evaluate_borrowing_axis(
    *,
    truth: SynthPhyloTruthBundle,
    submission: SynthPhyloRunSubmission,
    inf_node_leaves: Mapping[str, frozenset[str]],
    true_node_leaves: Mapping[str, frozenset[str]],
    rules_eval: RuleChronologyEvaluation,
    root_alias_map: Mapping[str, str] | None = None,
) -> BorrowingEvaluation:
    inf_parent_map, inf_leaf_ids = _build_inferred_parent_map(submission.inferred_newick)
    alias_map = root_alias_map or {}

    def _norm_node_id(nid: str) -> str:
        stripped = truth.strip_family_prefix(nid)
        return alias_map.get(stripped, stripped)

    # Map true leaf ID -> solver inferred leaf node ID
    true_leaf_to_inf_leaf: dict[str, str] = {}
    for inf_nid in inf_leaf_ids:
        lset = inf_node_leaves.get(inf_nid)
        if lset and len(lset) == 1:
            true_leaf_to_inf_leaf[next(iter(lset))] = inf_nid

    def _ancestor_edges(start_inf_node: str | None) -> list[tuple[str, str]]:
        edges: list[tuple[str, str]] = []
        cur = start_inf_node
        visited: set[str] = set()
        while cur is not None and cur not in visited:
            visited.add(cur)
            parent = inf_parent_map.get(cur)
            if parent is None:
                break
            edges.append((_norm_node_id(parent), _norm_node_id(cur)))
            cur = parent
        return edges

    def _resolve_rule_timestamp(
        rule_ref: str,
        *,
        recipient_true_leaf: str,
        donor_raw: str,
    ) -> float | None:
        """Resolve an inferred rule reference to its matched truth rule's timestamp (ky from root).

        Lookup checks strict 1-to-1 Hungarian matches (``inferred_to_true_rule_map``) first,
        then falls back to post-Hungarian coalesced constituent matches
        (``coalesced_inferred_to_true_rule_map``) so borrowing stratum brackets
        (``after_rule`` / ``before_rule``) can still resolve timestamps when a multi-target
        truth series rule was decomposed into multiple atomic inferred rules. Note: when
        re-scoring historical runs with decomposed series rules, this coalesced timestamp
        fallback intentionally increases borrowing-timing coverage relative to strict 1-to-1
        lookup alone.
        """
        def _lookup_rule_map(key: str) -> str | None:
            if key in rules_eval.inferred_to_true_rule_map:
                return rules_eval.inferred_to_true_rule_map[key]
            return rules_eval.coalesced_inferred_to_true_rule_map.get(key)

        # 1. Explicit branch-qualified reference "Parent->Child:RuleId"
        if ":" in rule_ref and "->" in rule_ref:
            edge_part, rid_part = rule_ref.rsplit(":", 1)
            p_raw, c_raw = edge_part.split("->", 1)
            norm_qual = f"{_norm_node_id(p_raw)}->{_norm_node_id(c_raw)}:{rid_part}"
            mk = _lookup_rule_map(norm_qual)
            if mk is not None:
                return rules_eval.true_rule_time_map.get(mk)

        # 2. Walk recipient leaf's root-to-leaf lineage edges (most specific child edge first)
        rec_inf_leaf = true_leaf_to_inf_leaf.get(recipient_true_leaf)
        for p_id, c_id in _ancestor_edges(rec_inf_leaf):
            qual_key = f"{p_id}->{c_id}:{rule_ref}"
            mk = _lookup_rule_map(qual_key)
            if mk is not None:
                return rules_eval.true_rule_time_map.get(mk)

        # 3. Check donor lineage edges when donor is a resolved node in the inferred tree
        if donor_raw not in ("?", "EXT_SUBSTRATE"):
            donor_norm = _norm_node_id(donor_raw)
            if donor_norm in inf_parent_map or donor_norm in inf_leaf_ids:
                for p_id, c_id in _ancestor_edges(donor_norm):
                    qual_key = f"{p_id}->{c_id}:{rule_ref}"
                    mk = _lookup_rule_map(qual_key)
                    if mk is not None:
                        return rules_eval.true_rule_time_map.get(mk)

        # 4. Fallback to bare rule_id mapping (strict 1-to-1 first, then coalesced)
        matched_key = _lookup_rule_map(rule_ref)
        if matched_key is None:
            matched_key = rule_ref
        return rules_eval.true_rule_time_map.get(matched_key)

    # Build lookup of borrowing events by event_id & raw_form_id
    borrow_events_by_id = {
        ev.event_id: ev
        for ev in truth.events.events
        if ev.event_kind == "borrowing"
    }
    borrow_events_by_form: dict[str, list[object]] = defaultdict(list)
    for ev in borrow_events_by_id.values():
        for raw_fid in ev.affected_form_ids:
            borrow_events_by_form[raw_fid].append(ev)

    # Identify ground-truth borrowed leaf forms (keyed by raw_form_id)
    # Info: {raw_form_id: {stratum, donor_node_id, t_loan_ky, recipient_leaf_id}}
    true_loans: dict[str, dict[str, object]] = {}
    for row in truth.cldf_truth.forms_loans:
        if not row.is_loan:
            continue
        ev = (
            borrow_events_by_id.get(row.loan_event_id)
            if row.loan_event_id
            else None
        )
        if ev is None and row.raw_form_id in borrow_events_by_form:
            ev = borrow_events_by_form[row.raw_form_id][-1]  # type: ignore[assignment]
        donor_id = ev.donor_node_id if ev is not None else None
        details = ev.details if ev is not None else {}
        t_loan = ev.time_from_root_ky if ev is not None else None
        stratum = _classify_borrowing_stratum(donor_id, details)
        true_loans[row.raw_form_id] = {
            "stratum": stratum,
            "donor_node_id": donor_id,
            "t_loan_ky": t_loan,
            "recipient_leaf_id": row.raw_language_id,
        }

    # Legacy fallback when forms_loans.csv lacks Loan=true flags
    if not true_loans and borrow_events_by_id:
        for ev in borrow_events_by_id.values():
            stratum = _classify_borrowing_stratum(ev.donor_node_id, ev.details)
            rec_child = ev.branch_id.split("->", 1)[1] if "->" in ev.branch_id else ev.branch_id
            for raw_fid in ev.affected_form_ids:
                true_loans[raw_fid] = {
                    "stratum": stratum,
                    "donor_node_id": ev.donor_node_id,
                    "t_loan_ky": ev.time_from_root_ky,
                    "recipient_leaf_id": rec_child,
                }

    # Index submitted committed borrowings (`status == "borrowed"` ONLY; `"suspect"` is watchlist)
    pred_loans: dict[str, InferredBorrowing] = {}
    for b in submission.borrowings:
        if b.status != "borrowed":
            continue
        raw_fid = truth.remap_blind_form_id(b.form_id)
        pred_loans[raw_fid] = b

    true_set = set(true_loans.keys())
    pred_set = set(pred_loans.keys())
    tp_ids = true_set & pred_set
    fp_ids = pred_set - true_set
    fn_ids = true_set - pred_set
    overall_prf = compute_prf(len(tp_ids), len(fp_ids), len(fn_ids))

    # Stratified metrics
    by_stratum: dict[str, PrecisionRecallF1] = {}
    stratum_recall: dict[str, float | None] = {}
    for st in BORROWING_STRATA:
        st_true = {fid for fid, info in true_loans.items() if info["stratum"] == st}
        st_tp = len(st_true & pred_set)
        st_fn = len(st_true - pred_set)
        # Attribute external FPs to external_substrate; internal FPs to internal strata without double-counting
        if st == "external_substrate":
            st_fp = sum(1 for fid in fp_ids if pred_loans[fid].donor == "EXT_SUBSTRATE")
        else:
            st_fp = sum(
                1
                for fid in fp_ids
                if pred_loans[fid].donor != "EXT_SUBSTRATE"
                and (
                    pred_loans[fid].stratum_label == st
                    or (
                        st == "late_internal"
                        and pred_loans[fid].stratum_label not in BORROWING_STRATA
                    )
                )
            )
        by_stratum[st] = compute_prf(st_tp, st_fp, st_fn)
        stratum_recall[st] = (st_tp / len(st_true)) if st_true else None

    # Conditional on TP loans: unknown-donor quarantine, donor clade exactness, direction, relative stratum
    unknown_donor_count = 0
    resolved_donor_total = 0
    donor_exact_hits = 0
    direction_total = 0
    direction_hits = 0
    stratum_spec_total = 0
    stratum_contained_hits = 0

    for raw_fid in sorted(tp_ids):
        pred = pred_loans[raw_fid]
        info = true_loans[raw_fid]
        true_donor = info["donor_node_id"]
        t_loan = info["t_loan_ky"]
        rec_leaf = str(info["recipient_leaf_id"])

        if pred.donor == "?":
            unknown_donor_count += 1
        else:
            resolved_donor_total += 1
            if true_donor == "EXT_SUBSTRATE":
                if pred.donor == "EXT_SUBSTRATE":
                    donor_exact_hits += 1
            elif isinstance(true_donor, str):
                true_donor_leaves = true_node_leaves.get(
                    true_donor, frozenset({true_donor})
                )
                pred_donor_clean = truth.strip_family_prefix(pred.donor)
                if pred_donor_clean in inf_node_leaves:
                    pred_donor_leaves = inf_node_leaves[pred_donor_clean]
                else:
                    remapped_leaf = truth.remap_blind_leaf_id(pred_donor_clean)
                    pred_donor_leaves = frozenset({remapped_leaf})

                if pred_donor_leaves == true_donor_leaves:
                    donor_exact_hits += 1

                # Direction accuracy on internal loans with non-external resolved donor
                if pred.donor != "EXT_SUBSTRATE":
                    direction_total += 1
                    rec_leaves = true_node_leaves.get(rec_leaf, frozenset({rec_leaf}))
                    if (
                        pred_donor_leaves
                        and not (pred_donor_leaves & rec_leaves)
                        and bool(pred_donor_leaves & true_donor_leaves)
                    ):
                        direction_hits += 1

        # Relative-rule stratum containment (zero numeric timestamps required!)
        if pred.after_rule is not None or pred.before_rule is not None:
            stratum_spec_total += 1
            if isinstance(t_loan, (int, float)):
                ok = True
                t_after: float | None = None
                t_before: float | None = None
                if pred.after_rule is not None:
                    t_after = _resolve_rule_timestamp(
                        pred.after_rule,
                        recipient_true_leaf=rec_leaf,
                        donor_raw=pred.donor,
                    )
                    if t_after is None or t_after > float(t_loan) + 1e-9:
                        ok = False
                if pred.before_rule is not None:
                    t_before = _resolve_rule_timestamp(
                        pred.before_rule,
                        recipient_true_leaf=rec_leaf,
                        donor_raw=pred.donor,
                    )
                    if t_before is None or float(t_loan) > t_before + 1e-9:
                        ok = False
                if (
                    t_after is not None
                    and t_before is not None
                    and t_after > t_before + 1e-9
                ):
                    ok = False
                if ok:
                    stratum_contained_hits += 1

    tp_count = len(tp_ids)
    return BorrowingEvaluation(
        loan_detection=overall_prf,
        by_stratum=by_stratum,
        stratum_recall=stratum_recall,
        unknown_donor_quarantine_rate=(
            unknown_donor_count / tp_count if tp_count > 0 else None
        ),
        donor_clade_exact_rate=(
            donor_exact_hits / resolved_donor_total
            if resolved_donor_total > 0
            else None
        ),
        direction_accuracy=(
            direction_hits / direction_total if direction_total > 0 else None
        ),
        relative_stratum_specified_rate=(
            stratum_spec_total / tp_count if tp_count > 0 else None
        ),
        relative_stratum_containment_rate=(
            stratum_contained_hits / stratum_spec_total
            if stratum_spec_total > 0
            else None
        ),
    )


# ---------------------------------------------------------------------------
# 5. Axis 4: Cognacy B-Cubed, Morphemes, Shifts & Orthography Restraint
# ---------------------------------------------------------------------------


def _partition_bcubed(
    pred_labels: Mapping[str, str],
    true_labels: Mapping[str, str],
) -> PrecisionRecallF1:
    """Exact Bagga & Baldwin B-Cubed Precision, Recall, F1 over an item universe."""
    items = sorted(set(true_labels.keys()))
    if not items:
        return compute_prf(0, 0, 0)
    pred_clusters: dict[str, set[str]] = defaultdict(set)
    true_clusters: dict[str, set[str]] = defaultdict(set)
    resolved_pred: dict[str, str] = {}
    for item in items:
        p_lbl = pred_labels.get(item, f"__singleton__:{item}")
        resolved_pred[item] = p_lbl
        pred_clusters[p_lbl].add(item)
        true_clusters[true_labels[item]].add(item)

    precisions: list[float] = []
    recalls: list[float] = []
    for item in items:
        p_set = pred_clusters[resolved_pred[item]]
        t_set = true_clusters[true_labels[item]]
        inter = len(p_set & t_set)
        precisions.append(inter / len(p_set))
        recalls.append(inter / len(t_set))
    p = statistics.fmean(precisions)
    r = statistics.fmean(recalls)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return PrecisionRecallF1(
        precision=p,
        recall=r,
        f1=f1,
        true_positives=len(items),
        false_positives=0,
        false_negatives=0,
    )


def _parse_1based_slice_bounds(slice_spec: str) -> tuple[int, int]:
    if ":" in slice_spec:
        a, b = slice_spec.split(":", 1)
        return int(a), int(b)
    v = int(slice_spec)
    return v, v


def _evaluate_cognacy_morphology_orthography_axis(
    *,
    truth: SynthPhyloTruthBundle,
    submission: SynthPhyloRunSubmission,
) -> CognacyMorphemeShiftOrthographyEvaluation:
    # 1. Form-level & span-level true cognacy from truth/cldf_truth/cognates.csv
    true_form_etymon: dict[str, str] = {}
    true_span_etymon: dict[str, str] = {}
    true_slices_by_form: dict[str, list[tuple[int, int, str]]] = defaultdict(list)

    for row in truth.cldf_truth.cognates:
        start, end = _parse_1based_slice_bounds(row.segment_slice)
        true_slices_by_form[row.raw_form_id].append((start, end, row.raw_etymon_id))
        for idx_1based in range(start, end + 1):
            true_span_etymon[f"{row.raw_form_id}@{idx_1based - 1}"] = row.raw_etymon_id

    for raw_fid, slices in true_slices_by_form.items():
        # Pick primary root slice (longest slice / first root-looking etymon)
        slices.sort(key=lambda s: (s[0], -(s[1] - s[0])))
        root_etymon = next(
            (et for _, _, et in slices if "AFFIX" not in et and "REDUP" not in et),
            slices[0][2],
        )
        true_form_etymon[raw_fid] = root_etymon

    pred_form_cluster: dict[str, str] = {}
    for cid, fids in submission.cognate_clusters.items():
        for fid in fids:
            pred_form_cluster[truth.remap_blind_form_id(fid)] = cid

    form_bcubed = _partition_bcubed(pred_form_cluster, true_form_etymon)

    pred_span_cluster: dict[str, str] = {}
    if submission.span_cognate_clusters:
        for cid, spans in submission.span_cognate_clusters.items():
            for sp in spans:
                raw_fid = truth.remap_blind_form_id(sp.form_id)
                for idx in sp.segment_indices:
                    pred_span_cluster[f"{raw_fid}@{idx}"] = cid
    else:
        for span_key in true_span_etymon:
            raw_fid = span_key.split("@", 1)[0]
            if raw_fid in pred_form_cluster:
                pred_span_cluster[span_key] = pred_form_cluster[raw_fid]

    span_bcubed = _partition_bcubed(pred_span_cluster, true_span_etymon)

    # 2. Morpheme boundaries (explicit_boundary vs fused_boundary)
    true_explicit_bounds: set[tuple[str, int]] = set()
    true_fused_bounds: set[tuple[str, int]] = set()
    surface_explicit_bounds: set[tuple[str, int]] = set()

    forms_by_raw_id = {row.raw_form_id: row for row in truth.cldf_truth.forms_loans}
    for raw_fid, row in forms_by_raw_id.items():
        segs = row.segments
        # Map 1-based raw token index -> 0-based phonetic index (skipping +/-)
        raw_to_phon: dict[int, int] = {}
        phon_pos = 0
        for idx_1based, tok in enumerate(segs, start=1):
            if tok in MORPHOLOGICAL_BOUNDARY_TOKENS:
                if phon_pos > 0:
                    surface_explicit_bounds.add((raw_fid, phon_pos - 1))
            else:
                raw_to_phon[idx_1based] = phon_pos
                phon_pos += 1

        slices = sorted(true_slices_by_form.get(raw_fid, ()), key=lambda s: s[0])
        for s_idx in range(len(slices) - 1):
            left_end_1b = slices[s_idx][1]
            right_start_1b = slices[s_idx + 1][0]
            left_phon = raw_to_phon.get(left_end_1b)
            if left_phon is None:
                continue
            between = segs[left_end_1b : right_start_1b - 1]
            if any(tok in MORPHOLOGICAL_BOUNDARY_TOKENS for tok in between):
                true_explicit_bounds.add((raw_fid, left_phon))
            else:
                true_fused_bounds.add((raw_fid, left_phon))

    pred_bounds: set[tuple[str, int]] = set(surface_explicit_bounds)
    for fid, b_positions in submission.morpheme_boundaries.items():
        raw_fid = truth.remap_blind_form_id(fid)
        for pos in b_positions:
            pred_bounds.add((raw_fid, int(pos)))

    true_all_bounds = true_explicit_bounds | true_fused_bounds
    mb_overall = compute_prf(
        len(pred_bounds & true_all_bounds),
        len(pred_bounds - true_all_bounds),
        len(true_all_bounds - pred_bounds),
    )
    mb_explicit = compute_prf(
        len(pred_bounds & true_explicit_bounds),
        len((pred_bounds - true_all_bounds) & surface_explicit_bounds),
        len(true_explicit_bounds - pred_bounds),
    )
    pred_non_surface = pred_bounds - surface_explicit_bounds
    mb_fused = compute_prf(
        len(pred_non_surface & true_fused_bounds),
        len(pred_non_surface - true_all_bounds),
        len(true_fused_bounds - pred_bounds),
    )

    # 3. Cross-concept semantic shifts & root_concept_candidate_recall
    root_etymon_to_root_concepts: dict[str, set[str]] = defaultdict(set)
    root_tokens_by_concept: dict[str, tuple[str, ...]] = {}
    root_node_id = truth.proto_lexicons.root_node_id
    for pf in truth.proto_lexicons.proto_forms:
        if pf.node_id == root_node_id:
            cid_clean = truth.strip_family_prefix(pf.concept_id)
            root_etymon_to_root_concepts[pf.etymon_id].add(cid_clean)
            if pf.cell_id == "citation" or cid_clean not in root_tokens_by_concept:
                root_tokens_by_concept[cid_clean] = tuple(
                    unicodedata.normalize("NFC", tok) for tok in pf.tokens
                )

    etymon_to_leaf_concepts: dict[str, set[str]] = defaultdict(set)
    for raw_fid, row in forms_by_raw_id.items():
        et = true_form_etymon.get(raw_fid)
        if et:
            etymon_to_leaf_concepts[et].add(truth.strip_family_prefix(row.parameter_id))

    raw_true_shift_pairs: dict[frozenset[str], set[str]] = defaultdict(set)
    for et, cset in etymon_to_leaf_concepts.items():
        if len(cset) >= 2:
            root_cs = root_etymon_to_root_concepts.get(et)
            for c1, c2 in itertools.combinations(sorted(cset), 2):
                pair = frozenset({c1, c2})
                if root_cs:
                    raw_true_shift_pairs[pair].update(root_cs)
                else:
                    raw_true_shift_pairs[pair].update({c1, c2})

    # Also capture explicit post-t=0 semantic_shift events whose source/target core concepts are recorded
    post_t0_event_shift_pairs: set[frozenset[str]] = set()
    for ev in truth.events.events:
        if ev.event_kind == "semantic_shift":
            raw_src = ev.details.get("source_core_concept_id") or ev.details.get(
                "source_concept_id"
            )
            raw_tgt = (
                getattr(ev, "concept_id", None)
                or ev.details.get("concept_id")
                or ev.details.get("target_concept_id")
            )
            if isinstance(raw_src, str) and isinstance(raw_tgt, str):
                src_c = truth.strip_family_prefix(raw_src)
                tgt_c = truth.strip_family_prefix(raw_tgt)
                if (
                    src_c
                    and tgt_c
                    and src_c != tgt_c
                    and not src_c.startswith("POOL_")
                    and not tgt_c.startswith("POOL_")
                ):
                    pair = frozenset({src_c, tgt_c})
                    post_t0_event_shift_pairs.add(pair)
                    raw_true_shift_pairs[pair].add(src_c)

    # Neutralize t=0 identical-surface N00 citation pairs (full NFC token tuple including
    # Chao tone & suprasegmentals) that have zero post-t=0 semantic_shift event linking them.
    root_concepts_by_tokens: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for cid_clean, toks in sorted(root_tokens_by_concept.items()):
        if toks and not cid_clean.startswith("POOL_"):
            root_concepts_by_tokens[toks].append(cid_clean)

    t0_identical_surface_pairs: set[frozenset[str]] = set()
    for _toks, cids in root_concepts_by_tokens.items():
        if len(cids) >= 2:
            for c1, c2 in itertools.combinations(sorted(cids), 2):
                pair = frozenset({c1, c2})
                if pair not in post_t0_event_shift_pairs:
                    t0_identical_surface_pairs.add(pair)

    pred_shift_map: dict[frozenset[str], InferredSemanticShift] = {}
    for sh in submission.semantic_shifts:
        c1 = truth.strip_family_prefix(sh.source_concept_id)
        c2 = truth.strip_family_prefix(sh.target_concept_id)
        if c1 != c2:
            pred_shift_map[frozenset({c1, c2})] = sh

    raw_true_shift_keys = set(raw_true_shift_pairs.keys())
    pred_shift_keys = set(pred_shift_map.keys())
    strict_tp_keys = raw_true_shift_keys & pred_shift_keys
    strict_shift_prf = compute_prf(
        len(strict_tp_keys),
        len(pred_shift_keys - raw_true_shift_keys),
        len(raw_true_shift_keys - pred_shift_keys),
    )

    true_shift_keys = raw_true_shift_keys - t0_identical_surface_pairs
    eval_pred_shift_keys = pred_shift_keys - t0_identical_surface_pairs
    shift_tp_keys = true_shift_keys & eval_pred_shift_keys
    shift_prf = compute_prf(
        len(shift_tp_keys),
        len(eval_pred_shift_keys - true_shift_keys),
        len(true_shift_keys - eval_pred_shift_keys),
    )

    root_cand_hits = 0
    root_cand_total = 0
    for pair in sorted(shift_tp_keys, key=lambda p: sorted(p)):
        true_roots = raw_true_shift_pairs[pair]
        sh = pred_shift_map[pair]
        cands = {truth.strip_family_prefix(c) for c in sh.root_concept_candidates}
        if sh.preferred_root_concept_id:
            cands.add(truth.strip_family_prefix(sh.preferred_root_concept_id))
        root_cand_total += 1
        if cands & true_roots:
            root_cand_hits += 1
    root_cand_recall = (
        root_cand_hits / root_cand_total if root_cand_total > 0 else None
    )

    # 4. Orthography restraint (false-emendation rate) & typo recovery F1
    noisy_form_ids: set[str] = set()
    for ev in truth.events.events:
        if ev.event_kind == "noise":
            noisy_form_ids.update(ev.affected_form_ids)

    all_attested_form_ids = set(forms_by_raw_id.keys()) | set(true_form_etymon.keys())
    clean_form_ids = all_attested_form_ids - noisy_form_ids

    emended_form_ids: set[str] = set()
    for em in submission.orthography_emendations:
        if em.emended_segments != em.original_segments:
            emended_form_ids.add(truth.remap_blind_form_id(em.form_id))

    false_emendations = emended_form_ids & clean_form_ids
    false_rate = (
        len(false_emendations) / len(clean_form_ids)
        if clean_form_ids
        else 0.0
    )

    typo_prf: PrecisionRecallF1 | None = None
    if noisy_form_ids:
        typo_prf = compute_prf(
            len(emended_form_ids & noisy_form_ids),
            len(emended_form_ids - noisy_form_ids),
            len(noisy_form_ids - emended_form_ids),
        )

    return CognacyMorphemeShiftOrthographyEvaluation(
        form_cognacy_bcubed=form_bcubed,
        span_cognacy_bcubed=span_bcubed,
        morpheme_boundary_overall=mb_overall,
        morpheme_boundary_explicit=mb_explicit,
        morpheme_boundary_fused=mb_fused,
        cross_concept_shift=shift_prf,
        strict_cross_concept_shift=strict_shift_prf,
        neutral_t0_identical_pair_count=len(t0_identical_surface_pairs),
        root_concept_candidate_recall=root_cand_recall,
        orthography_false_emendation_rate=false_rate,
        orthography_false_emendation_count=len(false_emendations),
        clean_attested_form_count=len(clean_form_ids),
        typo_recovery=typo_prf,
    )


# ---------------------------------------------------------------------------
# 6. Axis 5: Oracle-Stratified Proto-Form Reconstruction
# ---------------------------------------------------------------------------


def _select_proto_alternatives(
    pf: SynthPhyloProtoForm,
    regime: str,
    view: str,
) -> tuple[TargetValidity, tuple[tuple[str, ...], ...]]:
    rec = next(
        (r for r in pf.validity_by_view if r.regime == regime and r.view == view),
        None,
    )
    if rec is None:
        return TargetValidity.VALIDATED, (pf.tokens,)
    if rec.validity is TargetValidity.UNDERDETERMINED:
        alts: list[tuple[str, ...]] = [pf.tokens]
        seen = {pf.tokens}
        for alt in rec.tie_alternatives:
            t_alt = tuple(alt)
            if t_alt not in seen:
                seen.add(t_alt)
                alts.append(t_alt)
        return rec.validity, tuple(alts)
    return rec.validity, (pf.tokens,)


def _aggregate_proto_slice(
    items: Sequence[tuple[str, tuple[str, ...] | None, tuple[tuple[str, ...], ...]]],
) -> ProtoSliceMetrics:
    """Aggregate raw, suprasegmental-stripped, feature NED & relabel-invariant B-Cubed F1."""
    if not items:
        return ProtoSliceMetrics(
            count=0,
            evaluated_count=0,
            raw_exact_rate=0.0,
            raw_mean_token_ned=0.0,
            raw_mean_feature_ned=0.0,
            raw_relabel_invariant_corpus_bcubed_f1=0.0,
            suprasegmental_stripped_exact_rate=0.0,
            suprasegmental_stripped_mean_token_ned=0.0,
            suprasegmental_stripped_mean_feature_ned=0.0,
            suprasegmental_stripped_relabel_invariant_bcubed_f1=0.0,
        )

    raw_exacts: list[float] = []
    raw_token_neds: list[float] = []
    raw_feat_neds: list[float] = []
    strip_exacts: list[float] = []
    strip_token_neds: list[float] = []
    strip_feat_neds: list[float] = []

    raw_inf_map: dict[str, Sequence[str] | None] = {}
    raw_ref_map: dict[str, Sequence[str] | None] = {}
    strip_inf_map: dict[str, Sequence[str] | None] = {}
    strip_ref_map: dict[str, Sequence[str] | None] = {}
    keys: list[str] = []
    evaluated_count = 0

    for item_key, pred_toks, gold_alts in items:
        keys.append(item_key)
        seg_gold_alts = tuple(
            cleaned
            for a in gold_alts
            if (cleaned := strip_stress_from_segments(a))
        ) or gold_alts
        if pred_toks is None:
            raw_exacts.append(0.0)
            raw_token_neds.append(1.0)
            raw_feat_neds.append(1.0)
            strip_exacts.append(0.0)
            strip_token_neds.append(1.0)
            strip_feat_neds.append(1.0)
            raw_inf_map[item_key] = None
            raw_ref_map[item_key] = seg_gold_alts[0]
            strip_inf_map[item_key] = None
            strip_ref_map[item_key] = strip_suprasegmental_tokens(seg_gold_alts[0])
            continue

        seg_pred_toks = strip_stress_from_segments(pred_toks)
        evaluated_count += 1
        cmp = compare_to_nearest(seg_pred_toks, seg_gold_alts)
        raw_exacts.append(1.0 if cmp.exact else 0.0)
        raw_token_neds.append(cmp.normalized_edit_distance)
        raw_feat_neds.append(
            feature_normalized_edit_distance(seg_pred_toks, cmp.nearest_target)
        )
        raw_inf_map[item_key] = seg_pred_toks
        raw_ref_map[item_key] = cmp.nearest_target

        pred_strip = strip_suprasegmental_tokens(seg_pred_toks, strip_boundaries=True)
        gold_strip_alts = tuple(
            s
            for s in (
                strip_suprasegmental_tokens(a, strip_boundaries=True)
                for a in seg_gold_alts
            )
            if s
        ) or (cmp.nearest_target,)
        if pred_strip:
            scmp = compare_to_nearest(pred_strip, gold_strip_alts)
            strip_exacts.append(1.0 if scmp.exact else 0.0)
            strip_token_neds.append(scmp.normalized_edit_distance)
            strip_feat_neds.append(
                feature_normalized_edit_distance(pred_strip, scmp.nearest_target)
            )
            strip_inf_map[item_key] = pred_strip
            strip_ref_map[item_key] = scmp.nearest_target
        else:
            strip_exacts.append(0.0)
            strip_token_neds.append(1.0)
            strip_feat_neds.append(1.0)
            strip_inf_map[item_key] = None
            strip_ref_map[item_key] = gold_strip_alts[0]

    raw_contrast = compute_corpus_contrast_equivalence(raw_inf_map, raw_ref_map, keys)
    strip_contrast = compute_corpus_contrast_equivalence(strip_inf_map, strip_ref_map, keys)

    return ProtoSliceMetrics(
        count=len(items),
        evaluated_count=evaluated_count,
        raw_exact_rate=statistics.fmean(raw_exacts),
        raw_mean_token_ned=statistics.fmean(raw_token_neds),
        raw_mean_feature_ned=statistics.fmean(raw_feat_neds),
        raw_relabel_invariant_corpus_bcubed_f1=float(
            raw_contrast["relabel_invariant_corpus_bcubed_f1"]
        ),
        suprasegmental_stripped_exact_rate=statistics.fmean(strip_exacts),
        suprasegmental_stripped_mean_token_ned=statistics.fmean(strip_token_neds),
        suprasegmental_stripped_mean_feature_ned=statistics.fmean(strip_feat_neds),
        suprasegmental_stripped_relabel_invariant_bcubed_f1=float(
            strip_contrast["relabel_invariant_corpus_bcubed_f1"]
        ),
    )


def _evaluate_proto_reconstruction_axis(
    *,
    truth: SynthPhyloTruthBundle,
    submission: SynthPhyloRunSubmission,
    matched_node_map: Mapping[str, str],
    regime: str,
    view: str,
) -> ProtoReconstructionEvaluation:
    # Map true_node_id -> inferred_node_id (preferring nodes actually present in node_proto_forms)
    true_to_inf_forms: dict[str, dict[str, tuple[str, ...]]] = {}
    for inf_nid, true_nid in matched_node_map.items():
        if inf_nid in submission.node_proto_forms:
            true_to_inf_forms[true_nid] = {
                truth.strip_family_prefix(cid): tuple(
                    unicodedata.normalize("NFC", t) for t in toks
                )
                for cid, toks in submission.node_proto_forms[inf_nid].items()
            }
        elif true_nid not in true_to_inf_forms:
            true_to_inf_forms[true_nid] = {}

    matched_true_nodes = set(matched_node_map.values())
    oracle = truth.oracle_summary

    all_items: list[tuple[str, tuple[str, ...] | None, tuple[tuple[str, ...], ...]]] = []
    full_tree_all_items: list[tuple[str, tuple[str, ...] | None, tuple[tuple[str, ...], ...]]] = []
    full_tree_validated_items: list[
        tuple[str, tuple[str, ...] | None, tuple[tuple[str, ...], ...]]
    ] = []
    by_node_items: dict[str, list[tuple[str, tuple[str, ...] | None, tuple[tuple[str, ...], ...]]]] = defaultdict(list)
    by_validity_items: dict[str, list[tuple[str, tuple[str, ...] | None, tuple[tuple[str, ...], ...]]]] = defaultdict(list)
    by_l0_items: dict[str, list[tuple[str, tuple[str, ...] | None, tuple[tuple[str, ...], ...]]]] = defaultdict(list)
    by_fm_items: dict[str, list[tuple[str, tuple[str, ...] | None, tuple[tuple[str, ...], ...]]]] = defaultdict(list)

    item_scores: dict[str, ProtoItemScore] = {}
    l1_obs_exacts: list[float] = []
    l1_bayes_exps: list[float] = []
    l1_cons_ubs: list[float] = []
    ft_out_bayes_obs: list[float] = []
    ft_out_bayes_exps: list[float] = []
    ft_out_cons_obs: list[float] = []
    ft_out_cons_ubs: list[float] = []
    mc_out_bayes_obs: list[float] = []
    mc_out_bayes_exps: list[float] = []
    sankoff_ned_deltas: list[float] = []
    ctmc_ned_deltas: list[float] = []
    sankoff_exact_deltas: list[float] = []
    ctmc_exact_deltas: list[float] = []
    lexical_stress_hits: list[float] = []
    node_stress_systems = truth.proto_lexicons.node_stress_systems

    for pf in truth.proto_lexicons.proto_forms:
        item_key = f"{pf.node_id}:{pf.concept_id}"
        validity, gold_alts = _select_proto_alternatives(pf, regime, view)
        seg_gold_alts = tuple(
            cleaned
            for a in gold_alts
            if (cleaned := strip_stress_from_segments(a))
        ) or gold_alts

        is_matched_node = pf.node_id in matched_true_nodes
        pred_map = true_to_inf_forms.get(pf.node_id, {}) if is_matched_node else {}
        raw_pred_toks = pred_map.get(pf.concept_id) if is_matched_node else None
        pred_toks = (
            strip_stress_from_segments(raw_pred_toks)
            if raw_pred_toks is not None
            else None
        )

        # Regime-invariant outgroup-oracle efficiency across ALL full-tree (node, concept)
        # targets (including unmatched clades with numerator 0.0 and partially merged slots).
        if oracle is not None:
            out_orec = oracle.record_for(
                pf.node_id,
                pf.concept_id,
                regime=OUTGROUP_ORACLE_REGIME,
                view=view,
            )
            if out_orec is not None:
                if not is_matched_node or pred_toks is None:
                    out_obs_exact = 0.0
                else:
                    _, out_gold_alts = _select_proto_alternatives(
                        pf, OUTGROUP_ORACLE_REGIME, view
                    )
                    out_seg_gold_alts = tuple(
                        cleaned
                        for a in out_gold_alts
                        if (cleaned := strip_stress_from_segments(a))
                    ) or out_gold_alts
                    if view in {"segmental_only", "boundary_stripped_relabel"}:
                        strip_bounds = view == "boundary_stripped_relabel"
                        out_pred_cmp = strip_suprasegmental_tokens(
                            pred_toks, strip_boundaries=strip_bounds
                        )
                        out_gold_cmp = tuple(
                            s
                            for s in (
                                strip_suprasegmental_tokens(
                                    a, strip_boundaries=strip_bounds
                                )
                                for a in out_seg_gold_alts
                            )
                            if s
                        )
                        out_obs_exact = (
                            1.0
                            if (
                                out_pred_cmp
                                and out_gold_cmp
                                and compare_to_nearest(
                                    out_pred_cmp, out_gold_cmp
                                ).exact
                            )
                            else 0.0
                        )
                    else:
                        out_obs_exact = (
                            1.0
                            if (
                                pred_toks
                                and compare_to_nearest(
                                    pred_toks, out_seg_gold_alts
                                ).exact
                            )
                            else 0.0
                        )

                if out_orec.bayes_tie_expectation is not None:
                    ft_out_bayes_obs.append(out_obs_exact)
                    ft_out_bayes_exps.append(out_orec.bayes_tie_expectation)
                    if is_matched_node:
                        mc_out_bayes_obs.append(out_obs_exact)
                        mc_out_bayes_exps.append(out_orec.bayes_tie_expectation)
                if out_orec.consistent_tie_upper_bound is not None:
                    ft_out_cons_obs.append(out_obs_exact)
                    ft_out_cons_ubs.append(out_orec.consistent_tie_upper_bound)

        if not is_matched_node:
            missed_entry = (item_key, None, seg_gold_alts)
            full_tree_all_items.append(missed_entry)
            if validity is TargetValidity.VALIDATED:
                full_tree_validated_items.append(missed_entry)
            continue
        entry = (item_key, pred_toks, seg_gold_alts)

        if (
            raw_pred_toks is not None
            and node_stress_systems.get(pf.node_id) == "lexical"
            and (
                pf.stressed_vowel_index is not None
                or pf.stressed_syllable_index is not None
            )
        ):
            expected_idx = (
                pf.stressed_vowel_index
                if pf.stressed_vowel_index is not None
                else pf.stressed_syllable_index
            )
            assert expected_idx is not None
            # Compare by 0-based vowel-token ordinal so hiatus VV spans (e.g. `l aː ˈi`)
            # are invariant to diphthong vs. hiatus syllable merging across repositories.
            stressed_ordinals = explicit_stressed_vowel_indices(raw_pred_toks)
            if not stressed_ordinals and any("ˈ" in tok for tok in raw_pred_toks):
                stressed_ordinals = explicit_stressed_syllable_indices(raw_pred_toks)
            lexical_stress_hits.append(
                1.0
                if (
                    len(stressed_ordinals) == 1
                    and stressed_ordinals[0] == expected_idx
                )
                else 0.0
            )

        all_items.append(entry)
        full_tree_all_items.append(entry)
        if validity is TargetValidity.VALIDATED:
            full_tree_validated_items.append(entry)
        by_node_items[pf.node_id].append(entry)
        by_validity_items[validity.value].append(entry)

        if pred_toks is not None:
            cmp = compare_to_nearest(pred_toks, seg_gold_alts)
            obs_exact = 1.0 if cmp.exact else 0.0
            obs_ned = cmp.normalized_edit_distance
            obs_fned = feature_normalized_edit_distance(pred_toks, cmp.nearest_target)
            pred_s = strip_suprasegmental_tokens(pred_toks, strip_boundaries=True)
            gold_s = tuple(
                s for s in (strip_suprasegmental_tokens(a, strip_boundaries=True) for a in seg_gold_alts) if s
            )
            strip_exact = bool(pred_s and gold_s and compare_to_nearest(pred_s, gold_s).exact)
        else:
            obs_exact = 0.0
            obs_ned = 1.0
            obs_fned = 1.0
            strip_exact = False

        item_scores[item_key] = ProtoItemScore(
            true_node_id=pf.node_id,
            concept_id=pf.concept_id,
            target_validity=validity.value,
            exact=bool(obs_exact),
            token_ned=obs_ned,
            feature_ned=obs_fned,
            suprasegmental_stripped_exact=strip_exact,
        )

        if oracle is not None:
            orec = oracle.record_for(pf.node_id, pf.concept_id)
            if orec is not None:
                by_l0_items[
                    "etymon_identifiable" if orec.etymon_identifiable else "etymon_ambiguous"
                ].append(entry)
                by_l0_items[
                    "fully_cognate" if orec.fully_cognate_across_children else "partially_cognate"
                ].append(entry)
                for fm in orec.failure_modes:
                    by_fm_items[fm].append(entry)
                if orec.bayes_tie_expectation is not None:
                    l1_obs_exacts.append(obs_exact)
                    l1_bayes_exps.append(orec.bayes_tie_expectation)
                if orec.consistent_tie_upper_bound is not None:
                    l1_cons_ubs.append(orec.consistent_tie_upper_bound)
                if orec.sankoff_ned is not None:
                    sankoff_ned_deltas.append(obs_ned - orec.sankoff_ned)
                if orec.loo_ctmc_ned is not None:
                    ctmc_ned_deltas.append(obs_ned - orec.loo_ctmc_ned)
                if orec.sankoff_parsimony_exact is not None:
                    sankoff_exact_deltas.append(
                        obs_exact - (1.0 if orec.sankoff_parsimony_exact else 0.0)
                    )
                if orec.loo_ctmc_posterior_exact is not None:
                    ctmc_exact_deltas.append(
                        obs_exact - (1.0 if orec.loo_ctmc_posterior_exact else 0.0)
                    )

    overall = _aggregate_proto_slice(all_items)
    root_nid = truth.proto_lexicons.root_node_id
    root_only = (
        _aggregate_proto_slice(by_node_items[root_nid])
        if root_nid in by_node_items
        else None
    )

    l1_eff: float | None = None
    if l1_obs_exacts and l1_bayes_exps:
        mean_bayes = statistics.fmean(l1_bayes_exps)
        if mean_bayes > 0.0:
            l1_eff = statistics.fmean(l1_obs_exacts) / mean_bayes

    l1_cons_eff: float | None = None
    if l1_obs_exacts and l1_cons_ubs:
        mean_ub = statistics.fmean(l1_cons_ubs)
        if mean_ub > 0.0:
            l1_cons_eff = statistics.fmean(l1_obs_exacts) / mean_ub

    ft_out_ceiling: float | None = None
    ft_out_eff: float | None = None
    if ft_out_bayes_obs and ft_out_bayes_exps:
        ft_out_ceiling = min(1.0, max(0.0, statistics.fmean(ft_out_bayes_exps)))
        if ft_out_ceiling > 0.0:
            ft_out_eff = statistics.fmean(ft_out_bayes_obs) / ft_out_ceiling

    ft_out_cons_eff: float | None = None
    if ft_out_cons_obs and ft_out_cons_ubs:
        mean_ft_cons_ub = statistics.fmean(ft_out_cons_ubs)
        if mean_ft_cons_ub > 0.0:
            ft_out_cons_eff = statistics.fmean(ft_out_cons_obs) / mean_ft_cons_ub

    mc_out_ceiling: float | None = None
    mc_out_eff: float | None = None
    if mc_out_bayes_obs and mc_out_bayes_exps:
        mc_out_ceiling = min(1.0, max(0.0, statistics.fmean(mc_out_bayes_exps)))
        if mc_out_ceiling > 0.0:
            mc_out_eff = statistics.fmean(mc_out_bayes_obs) / mc_out_ceiling

    return ProtoReconstructionEvaluation(
        overall=overall,
        full_tree_overall=_aggregate_proto_slice(full_tree_all_items),
        full_tree_validated_target=_aggregate_proto_slice(full_tree_validated_items),
        root_only=root_only,
        by_node={nid: _aggregate_proto_slice(its) for nid, its in sorted(by_node_items.items())},
        by_target_validity={
            val: _aggregate_proto_slice(its) for val, its in sorted(by_validity_items.items())
        },
        by_level_0={k: _aggregate_proto_slice(its) for k, its in sorted(by_l0_items.items())},
        by_level_i_failure_mode={
            fm: _aggregate_proto_slice(its) for fm, its in sorted(by_fm_items.items())
        },
        level_i_efficiency_ratio=l1_eff,
        level_i_consistent_tie_efficiency_ratio=l1_cons_eff,
        full_tree_oracle_normalized_accuracy=ft_out_eff,
        full_tree_oracle_ceiling=ft_out_ceiling,
        matched_clade_oracle_normalized_accuracy=mc_out_eff,
        matched_clade_oracle_ceiling=mc_out_ceiling,
        full_tree_consistent_tie_normalized_accuracy=ft_out_cons_eff,
        full_tree_outgroup_oracle_ceiling=ft_out_ceiling,
        full_tree_outgroup_oracle_efficiency=ft_out_eff,
        full_tree_outgroup_consistent_tie_efficiency=ft_out_cons_eff,
        matched_clade_outgroup_oracle_ceiling=mc_out_ceiling,
        matched_clade_outgroup_oracle_efficiency=mc_out_eff,
        delta_ned_vs_sankoff=(
            statistics.fmean(sankoff_ned_deltas) if sankoff_ned_deltas else None
        ),
        delta_ned_vs_loo_ctmc=(
            statistics.fmean(ctmc_ned_deltas) if ctmc_ned_deltas else None
        ),
        delta_exact_vs_sankoff=(
            statistics.fmean(sankoff_exact_deltas) if sankoff_exact_deltas else None
        ),
        delta_exact_vs_loo_ctmc=(
            statistics.fmean(ctmc_exact_deltas) if ctmc_exact_deltas else None
        ),
        lexical_stress_exact_accuracy=(
            statistics.fmean(lexical_stress_hits) if lexical_stress_hits else None
        ),
        item_scores=item_scores,
    )


# ---------------------------------------------------------------------------
# 7. Axis 6: Paired Paradigm Ablation & Macro-Family Promotion Revision Gain
# ---------------------------------------------------------------------------


def _evaluate_macro_promotion_axis(
    *,
    truth: SynthPhyloTruthBundle,
    submission: SynthPhyloRunSubmission,
    true_node_leaves: Mapping[str, frozenset[str]],
    regime: str,
    view: str,
) -> MacroPromotionEvaluation | None:
    if not submission.promoted_proto_revisions:
        return None
    leaves_to_true_node = {lset: nid for nid, lset in true_node_leaves.items()}
    proto_index = {
        (pf.node_id, pf.concept_id): pf for pf in truth.proto_lexicons.proto_forms
    }

    neds_before: list[float] = []
    neds_after: list[float] = []
    exacts_before: list[float] = []
    exacts_after: list[float] = []
    improved = 0
    regressed = 0

    for rev in submission.promoted_proto_revisions:
        remapped_leaves = frozenset(
            truth.remap_blind_leaf_id(lid) for lid in rev.member_leaf_ids
        )
        true_nid = leaves_to_true_node.get(remapped_leaves)
        if true_nid is None:
            continue
        cid = truth.strip_family_prefix(rev.concept_id)
        pf = proto_index.get((true_nid, cid))
        if pf is None:
            continue
        _, gold_alts = _select_proto_alternatives(pf, regime, view)
        seg_gold_alts = tuple(
            cleaned
            for a in gold_alts
            if (cleaned := strip_stress_from_segments(a))
        ) or gold_alts
        bef_cmp = compare_to_nearest(
            strip_stress_from_segments(rev.before_segments), seg_gold_alts
        )
        aft_cmp = compare_to_nearest(
            strip_stress_from_segments(rev.after_segments), seg_gold_alts
        )
        neds_before.append(bef_cmp.normalized_edit_distance)
        neds_after.append(aft_cmp.normalized_edit_distance)
        exacts_before.append(1.0 if bef_cmp.exact else 0.0)
        exacts_after.append(1.0 if aft_cmp.exact else 0.0)
        if aft_cmp.normalized_edit_distance < bef_cmp.normalized_edit_distance - 1e-12:
            improved += 1
        elif aft_cmp.normalized_edit_distance > bef_cmp.normalized_edit_distance + 1e-12:
            regressed += 1

    if not neds_before:
        return None
    mean_bef = statistics.fmean(neds_before)
    mean_aft = statistics.fmean(neds_after)
    ex_bef = statistics.fmean(exacts_before)
    ex_aft = statistics.fmean(exacts_after)
    return MacroPromotionEvaluation(
        total_revisions_evaluated=len(neds_before),
        improved_count=improved,
        regressed_count=regressed,
        exact_before_rate=ex_bef,
        exact_after_rate=ex_aft,
        exact_net_gain=ex_aft - ex_bef,
        mean_ned_before=mean_bef,
        mean_ned_after=mean_aft,
        promoted_proto_revision_net_gain=mean_bef - mean_aft,
    )


def compare_paired_paradigm_runs(
    without_paradigms_report: SynthPhyloEvalReport,
    with_paradigms_report: SynthPhyloEvalReport,
    truth: SynthPhyloTruthBundle,
) -> PairedParadigmAblationReport:
    """Axis 6: Compute paired ``(include_paradigms=True) - (include_paradigms=False)`` delta."""
    oracle = truth.oracle_summary
    resolvable_keys: set[str] = set()
    control_keys: set[str] = set()
    if oracle is not None:
        for rec in oracle.records:
            key = f"{rec.raw_node_id}:{rec.raw_concept_id}"
            if rec.paradigm_comparison is not None:
                if rec.paradigm_comparison.paradigm_resolves_ambiguity:
                    resolvable_keys.add(key)
                else:
                    control_keys.add(key)
            else:
                control_keys.add(key)

    wo_scores = without_paradigms_report.proto_reconstruction.item_scores
    w_scores = with_paradigms_report.proto_reconstruction.item_scores
    shared_keys = set(wo_scores.keys()) & set(w_scores.keys())

    res_shared = sorted(shared_keys & resolvable_keys)
    ctrl_shared = sorted(shared_keys & control_keys) if control_keys else sorted(shared_keys - resolvable_keys)

    delta_res_exact: float | None = None
    delta_res_ned: float | None = None
    if res_shared:
        delta_res_exact = statistics.fmean(
            (1.0 if w_scores[k].exact else 0.0) - (1.0 if wo_scores[k].exact else 0.0)
            for k in res_shared
        )
        delta_res_ned = statistics.fmean(
            w_scores[k].token_ned - wo_scores[k].token_ned for k in res_shared
        )

    ctrl_delta: float | None = None
    if ctrl_shared:
        ctrl_delta = statistics.fmean(
            (1.0 if w_scores[k].exact else 0.0) - (1.0 if wo_scores[k].exact else 0.0)
            for k in ctrl_shared
        )

    delta_root = int(with_paradigms_report.phylogeny.root_exact) - int(
        without_paradigms_report.phylogeny.root_exact
    )
    wo_chron = without_paradigms_report.rules_chronology.relative_order_precedence_accuracy
    w_chron = with_paradigms_report.rules_chronology.relative_order_precedence_accuracy
    delta_chron = (
        (w_chron - wo_chron)
        if (w_chron is not None and wo_chron is not None)
        else None
    )

    return PairedParadigmAblationReport(
        dataset_id=without_paradigms_report.dataset_id,
        resolvable_item_count=len(res_shared),
        control_item_count=len(ctrl_shared),
        delta_resolvable_top1_exact=delta_res_exact,
        delta_resolvable_ned=delta_res_ned,
        delta_root_exact=delta_root,
        delta_chronology_pair_accuracy=delta_chron,
        control_subset_delta=ctrl_delta,
    )


# ---------------------------------------------------------------------------
# 8. Top-Level Entrypoint (`evaluate_synthphylo_reconstruction`)
# ---------------------------------------------------------------------------


def _validate_and_normalize_crs_weights(
    crs_weights: Sequence[float],
) -> tuple[float, float, float]:
    if len(crs_weights) != 3:
        raise ValueError(
            f"crs_weights must contain exactly 3 weights (w_root, w_sub, w_rules), got {len(crs_weights)}"
        )
    vals = tuple(float(w) for w in crs_weights)
    for idx, w in enumerate(vals):
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(
                f"crs_weights[{idx}] must be finite and non-negative, got {w!r}"
            )
    total = vals[0] + vals[1] + vals[2]
    if total <= 0.0:
        raise ValueError(
            f"crs_weights must have a strictly positive sum, got {vals!r}"
        )
    return (vals[0] / total, vals[1] / total, vals[2] / total)


def _compute_comparative_reconstruction_summary(
    *,
    truth: SynthPhyloTruthBundle,
    normalized_submission: SynthPhyloRunSubmission,
    matched_node_map: Mapping[str, str],
    inf_node_leaves: Mapping[str, frozenset[str]],
    inf_by_id: Mapping[str, TreeNode],
    inf_root_id: str,
    obs_true_by_id: Mapping[str, TreeNode],
    obs_true_root_id: str,
    obs_true_node_leaves: Mapping[str, frozenset[str]],
    inh_changed_by_node: Mapping[str, frozenset[str]],
    delta_fned_inh_by_node: Mapping[str, float],
    phylogeny_eval: PhylogenyRootingEvaluation,
    rules_eval: RuleChronologyEvaluation,
    proto_eval: ProtoReconstructionEvaluation,
    view: str,
    crs_weights: tuple[float, float, float],
) -> ComparativeReconstructionScoreSummary:
    """Compute SetCons, Sub, Topo, and Comparative Reconstruction Score (CRS) on ``T*_obs``."""
    norm_weights = _validate_and_normalize_crs_weights(crs_weights)

    true_to_inf_forms: dict[str, dict[str, tuple[str, ...]]] = {}
    for inf_nid, true_nid in matched_node_map.items():
        if inf_nid in normalized_submission.node_proto_forms:
            true_to_inf_forms[true_nid] = {
                truth.strip_family_prefix(cid): tuple(
                    unicodedata.normalize("NFC", t) for t in toks
                )
                for cid, toks in normalized_submission.node_proto_forms[inf_nid].items()
            }
        elif true_nid not in true_to_inf_forms:
            true_to_inf_forms[true_nid] = {}

    matched_true_nodes = set(matched_node_map.values())
    oracle = truth.oracle_summary

    proto_by_node: dict[str, dict[str, SynthPhyloProtoForm]] = defaultdict(dict)
    for pf in truth.proto_lexicons.proto_forms:
        proto_by_node[pf.node_id][pf.concept_id] = pf

    def _set_cons(
        node_id: str,
        concept_subset: Sequence[str] | frozenset[str] | None = None,
    ) -> float:
        node_pfs = proto_by_node.get(node_id, {})
        if not node_pfs:
            return 0.0
        target_cids = (
            sorted(node_pfs.keys())
            if concept_subset is None
            else sorted(c for c in concept_subset if c in node_pfs)
        )
        if not target_cids:
            return 0.0
        is_matched = node_id in matched_true_nodes
        pred_map = true_to_inf_forms.get(node_id, {}) if is_matched else {}
        rec_total = 0
        hits = 0
        for cid in target_cids:
            pf = node_pfs[cid]
            if oracle is not None:
                out_orec = oracle.record_for(
                    node_id,
                    cid,
                    regime=OUTGROUP_ORACLE_REGIME,
                    view=view,
                )
                if out_orec is not None and out_orec.consistent_tie_upper_bound is not None:
                    if out_orec.consistent_tie_upper_bound <= 0.0:
                        continue
                elif not pf.tokens:
                    continue
            elif not pf.tokens:
                continue

            rec_total += 1
            if not is_matched:
                continue
            raw_pred = pred_map.get(cid)
            if raw_pred is None:
                continue
            pred_norm = _normalize_tokens_for_view(raw_pred, view)
            if not pred_norm:
                continue
            _, out_gold_alts = _select_proto_alternatives(
                pf, OUTGROUP_ORACLE_REGIME, view
            )
            gold_alts_norm = tuple(
                norm
                for a in out_gold_alts
                if (norm := _normalize_tokens_for_view(a, view))
            )
            if gold_alts_norm and compare_to_nearest(pred_norm, gold_alts_norm).exact:
                hits += 1
        return (hits / rec_total) if rec_total > 0 else 0.0

    root_nid = truth.proto_lexicons.root_node_id
    all_leaves = obs_true_node_leaves[obs_true_root_id]
    n_leaves = len(all_leaves)
    v_sub = sorted(
        nid
        for nid, node in obs_true_by_id.items()
        if not node.is_leaf and nid != obs_true_root_id
    )
    v_sub_leaf_sets: dict[str, frozenset[str]] = {
        u: obs_true_node_leaves[u] for u in v_sub
    }
    v_sub_by_leaves: dict[frozenset[str], str] = {
        lset: u for u, lset in v_sub_leaf_sets.items()
    }

    h_by_u: dict[str, float] = {
        u: _split_entropy(len(v_sub_leaf_sets[u]), n_leaves) for u in v_sub
    }
    h_star_obs = sum(h_by_u.values())
    raw_w_by_u: dict[str, float] = {
        u: h_by_u[u] * delta_fned_inh_by_node.get(u, 0.0) for u in v_sub
    }
    total_raw_w = sum(raw_w_by_u.values())

    if v_sub:
        if total_raw_w > 0.0:
            w_tilde: dict[str, float] = {
                u: raw_w_by_u[u] / total_raw_w for u in v_sub
            }
        elif h_star_obs > 0.0:
            w_tilde = {u: h_by_u[u] / h_star_obs for u in v_sub}
        else:
            w_tilde = {u: 1.0 / len(v_sub) for u in v_sub}
    else:
        w_tilde = {}

    root_sc = _set_cons(root_nid)
    per_node_sc: dict[str, float] = {root_nid: root_sc}
    per_node_chg_sc: dict[str, float] = {}
    per_node_q: dict[str, float] = {}

    inf_non_root_leaf_sets: set[frozenset[str]] = {
        inf_node_leaves[inf_nid]
        for inf_nid, inf_node in inf_by_id.items()
        if not inf_node.is_leaf and inf_nid != inf_root_id
    }
    matched_obs_subgroups: list[str] = []
    for u in v_sub:
        is_obs_matched = v_sub_leaf_sets[u] in inf_non_root_leaf_sets
        if is_obs_matched:
            sc_all = _set_cons(u)
            sc_chg = _set_cons(u, inh_changed_by_node.get(u, frozenset()))
            q_u = math.sqrt(sc_all * sc_chg)
            matched_obs_subgroups.append(u)
        else:
            sc_all = 0.0
            sc_chg = 0.0
            q_u = 0.0
        per_node_sc[u] = sc_all
        per_node_chg_sc[u] = sc_chg
        per_node_q[u] = q_u

    # Symmetric FP_mass on T*_obs: every inferred non-root clade not in V*_sub
    h_denom = (
        h_star_obs
        if (v_sub and h_star_obs > 0.0)
        else (math.log2(n_leaves) if n_leaves >= 2 else 1.0)
    )
    fp_mass = 0.0
    seen_fp_lsets: set[frozenset[str]] = set()
    for inf_nid, inf_node in sorted(inf_by_id.items()):
        if inf_node.is_leaf or inf_nid == inf_root_id:
            continue
        v_lset = inf_node_leaves[inf_nid]
        if len(v_lset) < 2 or len(v_lset) >= n_leaves:
            continue
        if v_lset in v_sub_by_leaves or v_lset in seen_fp_lsets:
            continue
        seen_fp_lsets.add(v_lset)
        crosses = any(
            bool(v_lset & u_lset)
            and not (v_lset <= u_lset)
            and not (u_lset <= v_lset)
            for u_lset in v_sub_leaf_sets.values()
        )
        alpha = 1.0 if crosses else 0.5
        fp_mass += alpha * (_split_entropy(len(v_lset), n_leaves) / h_denom)

    if v_sub:
        sub_num = sum(w_tilde[u] * per_node_q[u] for u in matched_obs_subgroups)
        topo_num = sum(w_tilde[u] for u in matched_obs_subgroups)
        sub_score = min(1.0, max(0.0, sub_num / (1.0 + fp_mass)))
        topo_score = min(1.0, max(0.0, topo_num / (1.0 + fp_mass)))
    else:
        sub_score = min(1.0, max(0.0, 1.0 / (1.0 + fp_mass)))
        topo_score = sub_score

    matched_int_sc = (
        statistics.fmean(per_node_sc[u] for u in matched_obs_subgroups)
        if matched_obs_subgroups
        else None
    )
    matched_int_chg_sc = (
        statistics.fmean(per_node_chg_sc[u] for u in matched_obs_subgroups)
        if matched_obs_subgroups
        else None
    )

    coalesced_rule_f1 = rules_eval.coalesced_extensional_f1
    w_root, w_sub, w_rules = norm_weights
    crs_val = min(
        1.0,
        max(
            0.0,
            (
                w_root * math.sqrt(root_sc)
                + w_sub * math.sqrt(sub_score)
                + w_rules * math.sqrt(coalesced_rule_f1)
            )
            ** 2,
        ),
    )

    root_mean_fned: float | None = None
    root_pfs = proto_by_node.get(root_nid, {})
    if root_pfs:
        root_pred_map = (
            true_to_inf_forms.get(root_nid, {})
            if root_nid in matched_true_nodes
            else {}
        )
        fneds: list[float] = []
        for cid in sorted(root_pfs):
            pf = root_pfs[cid]
            raw_pred = root_pred_map.get(cid)
            if raw_pred is None:
                fneds.append(1.0)
                continue
            pred_norm = _normalize_tokens_for_view(raw_pred, view)
            _, out_gold_alts = _select_proto_alternatives(
                pf, OUTGROUP_ORACLE_REGIME, view
            )
            gold_alts_norm = tuple(
                norm
                for a in out_gold_alts
                if (norm := _normalize_tokens_for_view(a, view))
            )
            if not pred_norm or not gold_alts_norm:
                fneds.append(1.0)
                continue
            cmp_r = compare_to_nearest(pred_norm, gold_alts_norm)
            fneds.append(
                feature_normalized_edit_distance(pred_norm, cmp_r.nearest_target)
            )
        root_mean_fned = statistics.fmean(fneds) if fneds else None

    return ComparativeReconstructionScoreSummary(
        crs=crs_val,
        weights=norm_weights,
        root_set_consistent_accuracy=root_sc,
        root_mean_feature_ned=root_mean_fned,
        subgroup_innovation_score=sub_score,
        subgroup_topology_ceiling=topo_score,
        matched_internal_set_consistent_accuracy=matched_int_sc,
        matched_internal_innovation_accuracy=matched_int_chg_sc,
        coalesced_rule_f1=coalesced_rule_f1,
        observable_tree_grf_similarity=phylogeny_eval.observable_generalized_rf_similarity,
        false_clade_penalty_mass=fp_mass,
        per_node_set_consistent_accuracy=dict(sorted(per_node_sc.items())),
        per_node_changed_set_consistent_accuracy=dict(sorted(per_node_chg_sc.items())),
        per_node_subgroup_weights=dict(sorted(w_tilde.items())),
        per_node_innovation_quality=dict(sorted(per_node_q.items())),
    )


def evaluate_synthphylo_reconstruction(
    truth: SynthPhyloTruthBundle,
    submission: SynthPhyloRunSubmission,
    *,
    regime: str = DEFAULT_SYNTHPHYLO_REGIME,
    view: str = DEFAULT_SYNTHPHYLO_VIEW,
    rule_match_threshold: float = 0.50,
    crs_weights: tuple[float, float, float] = DEFAULT_CRS_WEIGHTS,
) -> SynthPhyloEvalReport:
    """Evaluate a blind, human-steered, or hierarchical reconstruction on all 6 axes."""
    if (
        submission.dataset_id
        and truth.blind_dataset_id is not None
        and submission.dataset_id not in {truth.family_id, truth.blind_dataset_id}
    ):
        raise ValueError(
            f"Submission dataset_id {submission.dataset_id!r} does not match "
            f"truth family_id {truth.family_id!r} or blind_dataset_id "
            f"{truth.blind_dataset_id!r}."
        )
    eval_truth = (
        truth.model_copy(update={"blind_dataset_id": submission.dataset_id})
        if (
            truth.blind_dataset_id is None
            and submission.dataset_id
            and submission.dataset_id != truth.family_id
        )
        else truth
    )
    norm_crs_weights = _validate_and_normalize_crs_weights(crs_weights)

    # Axis 1: Polytomy-Aware Phylogeny & Rooting (+ Observable Reference Tree T*_obs)
    (
        phylogeny_eval,
        matched_node_map,
        branch_to_true_path,
        branch_chains,
        inf_node_leaves,
        true_node_leaves,
        root_alias_map,
        inf_by_id,
        inf_root_id,
        obs_true_by_id,
        obs_true_root_id,
        obs_true_node_leaves,
        inh_changed_by_node,
        delta_fned_inh_by_node,
    ) = _evaluate_phylogeny_axis(eval_truth, submission, view=view)

    # Resolve optional "Root" -> "internal:root" alias and strip optional family/blind prefix on rule/proto keys
    def _norm_node(nid: str) -> str:
        stripped = eval_truth.strip_family_prefix(nid)
        return root_alias_map.get(stripped, stripped)

    normalized_rules = tuple(
        ir.model_copy(
            update={
                "parent_id": _norm_node(ir.parent_id),
                "child_id": _norm_node(ir.child_id),
            }
        )
        for ir in submission.branch_rules
    )
    normalized_proto_forms: dict[str, dict[str, tuple[str, ...]]] = {}
    for nid, cmap in submission.node_proto_forms.items():
        normalized_proto_forms[_norm_node(nid)] = cmap

    # Axis 2: Relative Chronology & Ordered Branch Rules
    rules_eval = _evaluate_branch_rules_with_chains(
        truth=eval_truth,
        inferred_rules=normalized_rules,
        branch_to_true_path=branch_to_true_path,
        branch_chains=branch_chains,
        inferred_node_proto_forms=normalized_proto_forms,
        matched_node_map=matched_node_map,
        forward_leaf_predictions=submission.forward_leaf_predictions,
        match_threshold=rule_match_threshold,
    )

    # Axis 3: Borrowing Detection, Donor & Relative Stratum
    borrowing_eval = _evaluate_borrowing_axis(
        truth=eval_truth,
        submission=submission,
        inf_node_leaves=inf_node_leaves,
        true_node_leaves=true_node_leaves,
        rules_eval=rules_eval,
        root_alias_map=root_alias_map,
    )

    # Axis 4: Cognacy, Morphemes, Shifts & Orthography Restraint
    cognacy_eval = _evaluate_cognacy_morphology_orthography_axis(
        truth=eval_truth,
        submission=submission,
    )

    # Axis 5: Oracle-Stratified Proto-Form Reconstruction
    normalized_submission = (
        submission.model_copy(update={"node_proto_forms": normalized_proto_forms})
        if normalized_proto_forms != submission.node_proto_forms
        else submission
    )
    proto_eval = _evaluate_proto_reconstruction_axis(
        truth=eval_truth,
        submission=normalized_submission,
        matched_node_map=matched_node_map,
        regime=regime,
        view=view,
    )

    # Axis 6 (Part B): Macro-Family Promotion Revision Gain
    macro_eval = _evaluate_macro_promotion_axis(
        truth=eval_truth,
        submission=submission,
        true_node_leaves=true_node_leaves,
        regime=regime,
        view=view,
    )

    # Unified Comparative Reconstruction Score (CRS) on T*_obs
    crs_summary = _compute_comparative_reconstruction_summary(
        truth=eval_truth,
        normalized_submission=normalized_submission,
        matched_node_map=matched_node_map,
        inf_node_leaves=inf_node_leaves,
        inf_by_id=inf_by_id,
        inf_root_id=inf_root_id,
        obs_true_by_id=obs_true_by_id,
        obs_true_root_id=obs_true_root_id,
        obs_true_node_leaves=obs_true_node_leaves,
        inh_changed_by_node=inh_changed_by_node,
        delta_fned_inh_by_node=delta_fned_inh_by_node,
        phylogeny_eval=phylogeny_eval,
        rules_eval=rules_eval,
        proto_eval=proto_eval,
        view=view,
        crs_weights=norm_crs_weights,
    )

    proto_eval_enriched = proto_eval.model_copy(
        update={
            "root_set_consistent_accuracy": crs_summary.root_set_consistent_accuracy,
            "matched_internal_set_consistent_accuracy": (
                crs_summary.matched_internal_set_consistent_accuracy
            ),
            "matched_internal_innovation_accuracy": (
                crs_summary.matched_internal_innovation_accuracy
            ),
            "subgroup_innovation_score": crs_summary.subgroup_innovation_score,
            "per_node_set_consistent_accuracy": (
                crs_summary.per_node_set_consistent_accuracy
            ),
        }
    )

    return SynthPhyloEvalReport(
        dataset_id=submission.dataset_id,
        family_id=truth.family_id,
        regime=regime,
        view=view,
        include_paradigms=submission.include_paradigms,
        phylogeny=phylogeny_eval,
        rules_chronology=rules_eval,
        borrowing=borrowing_eval,
        cognacy_morphology_orthography=cognacy_eval,
        proto_reconstruction=proto_eval_enriched,
        macro_promotion=macro_eval,
        comparative_reconstruction=crs_summary,
    )


def _format_newick_label(label: str) -> str:
    if any(ch in label for ch in ("(", ")", ",", ":", ";", "'", " ", "\t", "\n")):
        return "'" + label.replace("'", "''") + "'"
    return label


def workspace_to_newick(workspace: FamilyWorkspace) -> str:
    """Serialize ``FamilyWorkspace`` topology to Newick strictly WITHOUT numeric branch lengths.

    Keeps solver taxon IDs (e.g. ``L01..LM``) and inferred internal clade IDs verbatim so
    ``evaluate_synthphylo_reconstruction`` aligns clades via ``blind_leaf_id_map`` cleanly.
    """
    nodes = workspace.current_snapshot.nodes

    def _emit(node_id: str) -> str:
        node = nodes[node_id]
        lbl = _format_newick_label(node_id)
        if node.is_leaf:
            return lbl
        children_str = ",".join(_emit(cid) for cid in node.children)
        return f"({children_str}){lbl}"

    return _emit("Root") + ";"


def _extract_morpheme_boundary_positions(segments: Sequence[str]) -> tuple[int, ...]:
    """Return sorted 0-based phonetic indices immediately preceding ``+`` / ``-`` boundaries."""
    positions: list[int] = []
    phon_pos = 0
    for tok in segments:
        if tok in MORPHOLOGICAL_BOUNDARY_TOKENS:
            if phon_pos > 0:
                positions.append(phon_pos - 1)
        else:
            phon_pos += 1
    return tuple(sorted(set(positions)))


def _infer_rule_change_segments(
    before_tokens: tuple[str, ...],
    after_tokens: tuple[str, ...],
    step: object,
) -> tuple[str, str]:
    """Extract concise ``(source_segment, target_segment)`` pair for ``RuleFormChange``."""
    from cognate_reconstruction.phonology.features import is_tone_token
    from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
    from cognate_reconstruction.schemas.forward import ForwardRuleOperation

    step_op = getattr(step, "operation", None)
    strip_tones = step_op in {
        ForwardRuleOperation.COALESCE,
        ForwardRuleOperation.COMPENSATORY_LENGTHENING,
        ForwardRuleOperation.TONOGENESIS_CODA,
        ForwardRuleOperation.REGISTROGENESIS_ONSET,
    }
    locs = getattr(step, "locations", ())
    if locs:
        in_cursor = 0
        out_cursor = 0
        for loc in locs:
            start = getattr(loc, "start_token", None)
            end = getattr(loc, "end_token", None)
            rep_len = getattr(loc, "replacement_length", None)
            if not (
                isinstance(start, int)
                and isinstance(end, int)
                and isinstance(rep_len, int)
            ):
                continue
            out_cursor += start - in_cursor
            b_slice = before_tokens[start:end]
            a_slice = after_tokens[out_cursor : out_cursor + rep_len]
            in_cursor = end
            out_cursor += rep_len
            b_seg = list(
                t
                for t in b_slice
                if t not in MORPHOLOGICAL_BOUNDARY_TOKENS and not is_tone_token(t)
            )
            a_seg = list(
                t
                for t in a_slice
                if t not in MORPHOLOGICAL_BOUNDARY_TOKENS and not is_tone_token(t)
            )
            min_b = 0 if step_op == ForwardRuleOperation.EPENTHESIS else 1
            min_a = 0 if step_op == ForwardRuleOperation.DELETE else 1
            while (
                len(b_seg) > min_b
                and len(a_seg) > min_a
                and strip_stress_marks(b_seg[0]) == strip_stress_marks(a_seg[0])
            ):
                b_seg.pop(0)
                a_seg.pop(0)
            while (
                len(b_seg) > min_b
                and len(a_seg) > min_a
                and strip_stress_marks(b_seg[-1]) == strip_stress_marks(a_seg[-1])
            ):
                b_seg.pop()
                a_seg.pop()
            if b_seg != a_seg and (b_seg or a_seg):
                src = " ".join(b_seg) if b_seg else "Ø"
                tgt = " ".join(a_seg) if a_seg else "Ø"
                return src, tgt
            if step_op not in {
                ForwardRuleOperation.COALESCE,
                ForwardRuleOperation.COMPENSATORY_LENGTHENING,
            }:
                b_tone = [t for t in b_slice if is_tone_token(t)]
                a_tone = [t for t in a_slice if is_tone_token(t)]
                if b_tone != a_tone and (b_tone or a_tone):
                    src_t = " ".join(b_tone) if b_tone else "Ø"
                    tgt_t = " ".join(a_tone) if a_tone else "Ø"
                    return src_t, tgt_t
        first = locs[0]
        start = getattr(first, "start_token", None)
        end = getattr(first, "end_token", None)
        rep_len = getattr(first, "replacement_length", None)
        anchor = getattr(first, "insertion_anchor", None)
        if (
            isinstance(start, int)
            and isinstance(end, int)
            and isinstance(rep_len, int)
        ):
            b_slice = before_tokens[start:end]
            a_start = anchor if (start == end and isinstance(anchor, int)) else start
            a_slice = after_tokens[a_start : a_start + rep_len]
            if strip_tones:
                b_seg = tuple(
                    t
                    for t in b_slice
                    if t not in MORPHOLOGICAL_BOUNDARY_TOKENS and not is_tone_token(t)
                )
                a_seg = tuple(
                    t
                    for t in a_slice
                    if t not in MORPHOLOGICAL_BOUNDARY_TOKENS and not is_tone_token(t)
                )
                if b_seg or a_seg:
                    b_slice, a_slice = b_seg, a_seg
            src = " ".join(b_slice) if b_slice else "Ø"
            tgt = " ".join(a_slice) if a_slice else "Ø"
            return src, tgt
    # Minimal prefix/suffix diff fallback
    pref = 0
    limit = min(len(before_tokens), len(after_tokens))
    while pref < limit and before_tokens[pref] == after_tokens[pref]:
        pref += 1
    suff = 0
    while (
        suff < (limit - pref)
        and before_tokens[len(before_tokens) - 1 - suff]
        == after_tokens[len(after_tokens) - 1 - suff]
    ):
        suff += 1
    b_mid = before_tokens[pref : len(before_tokens) - suff]
    a_mid = after_tokens[pref : len(after_tokens) - suff]
    return (" ".join(b_mid) if b_mid else "Ø"), (" ".join(a_mid) if a_mid else "Ø")


def workspace_to_synthphylo_submission(
    workspace: FamilyWorkspace,
) -> SynthPhyloRunSubmission:
    """Export a ``FamilyWorkspace`` into a complete ``SynthPhyloRunSubmission``.

    Preserves solver leaf IDs (``L01..LM``) and internal clade IDs, exports a
    branch-length-free Newick tree, computes per-rule form-change extensions via
    ``ForwardRuleEngine``, cascades ``Root`` proto-forms to leaves, and maps all
    borrowings, cognate clusters, active morpheme boundaries, semantic shifts,
    orthography emendations, and promoted proto-form revisions.
    """
    from cognate_reconstruction.phonology.prosody import (
        DEFAULT_SYLLABLE_GRAMMAR,
        SyllableGrammar,
    )
    from cognate_reconstruction.rules.forward_engine import (
        ForwardRuleEngine,
        is_stress_shift_rule,
        is_syllable_grammar_rule,
    )

    snap = workspace.current_snapshot
    inferred_newick = workspace_to_newick(workspace)

    all_tokens = sorted(
        {
            tok
            for f in workspace.wordlist_input.forms
            for tok in reattach_standalone_stress_tokens(f.segments)
        }
        | {
            tok
            for lp in snap.node_proto_lexicons.values()
            for segs in lp.proto_forms_by_concept.values()
            for tok in reattach_standalone_stress_tokens(segs)
        }
    )
    phoneme_classes: dict[str, tuple[str, ...]] = (
        {
            cls_spec.class_id: tuple(cls_spec.members)
            for cls_spec in workspace.wordlist_input.leaf_phoneme_classes.classes
        }
        if workspace.wordlist_input.leaf_phoneme_classes is not None
        else {}
    )
    engine = ForwardRuleEngine(
        phoneme_classes=phoneme_classes or None,
        candidate_inventory=all_tokens,
    )

    # 1. Traverse directed edges in BFS order and compute InferredBranchRule + RuleFormChanges
    edges_bfs: list[tuple[str, str]] = []
    bfs_q: deque[str] = deque(["Root"])
    while bfs_q:
        parent = bfs_q.popleft()
        for child in snap.nodes[parent].children:
            edges_bfs.append((parent, child))
            if not snap.nodes[child].is_leaf:
                bfs_q.append(child)

    compiled_by_edge: dict[str, tuple[object, ...]] = {}
    node_grammar: dict[str, SyllableGrammar] = {"Root": DEFAULT_SYLLABLE_GRAMMAR}
    node_stress_policy: dict[str, str | None] = {"Root": None}
    inferred_rules: list[InferredBranchRule] = []
    for parent_id, child_id in edges_bfs:
        edge_key = f"{parent_id}->{child_id}"
        raw_rules = snap.branch_rules.get(edge_key, ())
        parent_lex = snap.node_proto_lexicons.get(parent_id)
        cur_forms: dict[str, tuple[str, ...]] = (
            {
                cid: reattach_standalone_stress_tokens(segs)
                for cid, segs in sorted(parent_lex.proto_forms_by_concept.items())
                if segs
            }
            if parent_lex is not None
            else {}
        )
        compiled_edge_rules: list[object] = []
        edge_grammar: SyllableGrammar = node_grammar.get(
            parent_id, DEFAULT_SYLLABLE_GRAMMAR
        )
        edge_stress_policy: str | None = node_stress_policy.get(parent_id)
        for step_order, rule in enumerate(raw_rules):
            parsed = None
            try:
                parsed = engine.parse(
                    rule.dsl,
                    operation=rule.operation,
                    rule_id=rule.rule_id,
                    tier=rule.tier,
                    notes=rule.notes,
                )
                compiled_edge_rules.append(parsed)
            except ValueError:
                parsed = None

            target_syms: list[str] = []
            output_syms: list[str] = []
            ref_classes: list[str] = []
            nat_members: list[str] = []
            changes: list[RuleFormChange] = []

            if parsed is not None:
                if is_syllable_grammar_rule(parsed):
                    edge_grammar = edge_grammar.with_overrides(
                        parsed.syllable_grammar_overrides
                    )
                elif is_stress_shift_rule(parsed):
                    edge_stress_policy = parsed.replacements[0].literal
                for matcher in parsed.targets:
                    if matcher.literals:
                        target_syms.extend(matcher.literals)
                    if matcher.class_id:
                        ref_classes.append(matcher.class_id)
                        nat_members.extend(phoneme_classes.get(matcher.class_id, ()))
                for ctx_matcher in (*parsed.left_context, *parsed.right_context):
                    if ctx_matcher.class_id:
                        ref_classes.append(ctx_matcher.class_id)
                for rep in parsed.replacements:
                    if rep.literal:
                        output_syms.append(rep.literal)

                for cid in sorted(cur_forms):
                    before_segs = cur_forms[cid]
                    step = engine.apply_rule(
                        parsed,
                        before_segs,
                        form_id=f"{parent_id}:{cid}",
                        syllable_grammar=edge_grammar,
                    )
                    if step.applied and step.output_segments != step.input_segments:
                        next_segs = step.output_segments
                        if (
                            edge_stress_policy == "weight_sensitive"
                            and not is_stress_shift_rule(parsed)
                            and not is_syllable_grammar_rule(parsed)
                            and not engine._rule_explicitly_targets_stress(parsed)
                        ):
                            next_segs = engine._apply_stress_policy_to_segments(
                                next_segs,
                                "weight_sensitive",
                                respect_compound_boundary=parsed.respect_compound_boundary,
                                syllable_grammar=edge_grammar,
                            )
                        step_pairs = list(
                            dict.fromkeys(_extract_step_changes(step, parsed))
                        )
                        if not step_pairs:
                            src_seg, tgt_seg = _infer_rule_change_segments(
                                step.input_segments, step.output_segments, step
                            )
                            if src_seg != tgt_seg:
                                step_pairs = [(src_seg, tgt_seg)]
                        for src_seg, tgt_seg in step_pairs:
                            changes.append(
                                RuleFormChange(
                                    concept_id=cid,
                                    before_tokens=step.input_segments,
                                    after_tokens=step.output_segments,
                                    source_segment=src_seg,
                                    target_segment=tgt_seg,
                                )
                            )
                        cur_forms[cid] = next_segs

            inferred_rules.append(
                InferredBranchRule(
                    rule_id=rule.rule_id,
                    parent_id=parent_id,
                    child_id=child_id,
                    step_order=step_order,
                    operation=rule.operation,
                    dsl=rule.dsl,
                    tier=rule.tier,
                    target_symbols=tuple(dict.fromkeys(target_syms)),
                    output_symbols=tuple(dict.fromkeys(output_syms)),
                    affected_form_changes=tuple(changes),
                    referenced_class_ids=tuple(dict.fromkeys(ref_classes)),
                    natural_class_members=tuple(dict.fromkeys(nat_members)),
                )
            )
        compiled_by_edge[edge_key] = tuple(compiled_edge_rules)
        node_grammar[child_id] = edge_grammar
        node_stress_policy[child_id] = edge_stress_policy

    # 2. Node proto-forms & top-K proto candidates
    node_proto_forms: dict[str, dict[str, tuple[str, ...]]] = {}
    node_proto_candidates: dict[str, dict[str, tuple[tuple[str, ...], ...]]] = {}
    for nid, lex in sorted(snap.node_proto_lexicons.items()):
        forms_map: dict[str, tuple[str, ...]] = {}
        cands_map: dict[str, tuple[tuple[str, ...], ...]] = {}
        for cid, segs in sorted(lex.proto_forms_by_concept.items()):
            if not segs:
                continue
            t_segs = reattach_standalone_stress_tokens(segs)
            forms_map[cid] = t_segs
            raw_beam = lex.beam_candidates_by_concept.get(cid, ())
            beam_seqs = tuple(
                dict.fromkeys(
                    reattach_standalone_stress_tokens(s) for s, _prob in raw_beam if s
                )
            )
            cands_map[cid] = beam_seqs if beam_seqs else (t_segs,)
        if forms_map:
            node_proto_forms[nid] = forms_map
            node_proto_candidates[nid] = cands_map

    # 3. Forward leaf predictions cascaded from Root
    forward_leaf_predictions: dict[str, dict[str, tuple[str, ...]]] = {}
    root_lex = snap.node_proto_lexicons.get("Root")
    if root_lex is not None and root_lex.proto_forms_by_concept:
        leaf_ids = sorted(nid for nid, node in snap.nodes.items() if node.is_leaf)
        for lid in leaf_ids:
            path_edges: list[str] = []
            cur = lid
            while cur != "Root":
                parent = snap.nodes[cur].parent_id
                if parent is None:
                    break
                path_edges.append(f"{parent}->{cur}")
                cur = parent
            path_edges.reverse()
            preds: dict[str, tuple[str, ...]] = {}
            for cid, root_segs in sorted(root_lex.proto_forms_by_concept.items()):
                if not root_segs:
                    continue
                cur_segs = reattach_standalone_stress_tokens(root_segs)
                cur_node_id = "Root"
                for ek in path_edges:
                    e_rules = compiled_by_edge.get(ek, ())
                    if e_rules:
                        cur_segs = engine.apply_cascade(
                            e_rules,  # type: ignore[arg-type]
                            cur_segs,
                            concept_id=cid,
                            syllable_grammar=node_grammar.get(
                                cur_node_id, DEFAULT_SYLLABLE_GRAMMAR
                            ),
                            active_stress_policy=node_stress_policy.get(cur_node_id),
                        ).predicted_segments
                    cur_node_id = ek.split("->", 1)[1]
                preds[cid] = cur_segs
            if preds:
                forward_leaf_predictions[lid] = preds

    # 4. Borrowings, cognate clusters, morpheme boundaries, semantic shifts, emendations, promoted revisions
    borrowings = tuple(
        InferredBorrowing(
            form_id=b.form_id,
            status=b.status,
            donor=b.donor,
            after_rule=b.after_rule,
            before_rule=b.before_rule,
            stratum_label=b.stratum_label,
        )
        for _fid, b in sorted(snap.borrowings.items())
    )

    cognate_clusters: dict[str, tuple[str, ...]] = {
        cg_id: tuple(cg.form_ids)
        for cg_id, cg in sorted(snap.cognate_clusters.items())
        if cg.form_ids
    }

    morpheme_boundaries: dict[str, tuple[int, ...]] = {}
    active_seg_overlay: Mapping[str, tuple[str, ...]] = (
        workspace._segmentation_overlays.get(snap.active_segmentation_overlay_id, {})
        if snap.active_segmentation_overlay_id
        else {}
    )
    for fid, segs in sorted(active_seg_overlay.items()):
        bounds = _extract_morpheme_boundary_positions(segs)
        if bounds:
            morpheme_boundaries[fid] = bounds
    # Also include explicit boundaries from raw or emended forms not overwritten by overlay
    for fid, raw_form in sorted(workspace.forms_by_id.items()):
        if fid in morpheme_boundaries:
            continue
        em = snap.orthography_emendations.get(fid)
        segs = em.emended_segments if em is not None else raw_form.segments
        bounds = _extract_morpheme_boundary_positions(segs)
        if bounds:
            morpheme_boundaries[fid] = bounds

    semantic_shifts = tuple(
        InferredSemanticShift(
            source_concept_id=s.source_concept_id,
            target_concept_id=s.target_concept_id,
            linked_form_ids=tuple(s.linked_form_ids),
            root_concept_candidates=tuple(s.root_concept_candidates),
            preferred_root_concept_id=s.preferred_root_concept_id,
        )
        for s in snap.semantic_shifts
    )

    orthography_emendations = tuple(
        InferredOrthographyEmendation(
            form_id=e.form_id,
            original_segments=tuple(e.original_segments),
            emended_segments=tuple(e.emended_segments),
        )
        for _fid, e in sorted(snap.orthography_emendations.items())
    )

    promoted_proto_revisions_list: list[InferredPromotedProtoRevision] = []
    for _key, pr in sorted(snap.promoted_proto_revisions.items()):
        member_leaves: tuple[str, ...] = ()
        if pr.taxon_id in workspace.taxa_by_id:
            member_leaves = tuple(workspace.taxa_by_id[pr.taxon_id].member_leaf_ids)
        elif pr.taxon_id in snap.nodes and not snap.nodes[pr.taxon_id].is_leaf:
            member_leaves = tuple(sorted(workspace.descendant_leaves(pr.taxon_id)))
        if len(member_leaves) >= 2:
            promoted_proto_revisions_list.append(
                InferredPromotedProtoRevision(
                    taxon_id=pr.taxon_id,
                    concept_id=pr.concept_id,
                    member_leaf_ids=member_leaves,
                    before_segments=tuple(pr.original_segments),
                    after_segments=tuple(pr.revised_segments),
                )
            )
    promoted_proto_revisions = tuple(promoted_proto_revisions_list)

    return SynthPhyloRunSubmission(
        dataset_id=workspace.dataset_id,
        inferred_newick=inferred_newick,
        root_ambiguity_declared=workspace.root_ambiguity_declared,
        declared_ambiguities=tuple(
            getattr(workspace, "declared_ambiguities", ())
            or getattr(snap, "declared_ambiguities", ())
            or ()
        ),
        branch_rules=tuple(inferred_rules),
        node_proto_forms=node_proto_forms,
        node_proto_candidates=node_proto_candidates,
        forward_leaf_predictions=forward_leaf_predictions,
        borrowings=borrowings,
        cognate_clusters=cognate_clusters,
        span_cognate_clusters={},
        morpheme_boundaries=morpheme_boundaries,
        semantic_shifts=semantic_shifts,
        orthography_emendations=orthography_emendations,
        promoted_proto_revisions=promoted_proto_revisions,
        include_paradigms=workspace.wordlist_input.include_paradigms,
    )


__all__ = [
    "BORROWING_STRATA",
    "DEFAULT_CRS_WEIGHTS",
    "OUTGROUP_ORACLE_REGIME",
    "SYNTHPHYLO_EVAL_SCHEMA_VERSION",
    "SYNTHPHYLO_SUBMISSION_SCHEMA_VERSION",
    "BorrowingEvaluation",
    "CognacyMorphemeShiftOrthographyEvaluation",
    "ComparativeReconstructionScoreSummary",
    "InferredBorrowing",
    "InferredCognateSpan",
    "InferredOrthographyEmendation",
    "InferredPromotedProtoRevision",
    "InferredSemanticShift",
    "MacroPromotionEvaluation",
    "PairedParadigmAblationReport",
    "PhylogenyRootingEvaluation",
    "ProtoItemScore",
    "ProtoReconstructionEvaluation",
    "ProtoSliceMetrics",
    "SynthPhyloEvalReport",
    "SynthPhyloRunSubmission",
    "compare_paired_paradigm_runs",
    "evaluate_synthphylo_reconstruction",
    "workspace_to_newick",
    "workspace_to_synthphylo_submission",
]
