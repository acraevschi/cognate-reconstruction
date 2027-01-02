"""Schemas for the unified 10-operation ForwardRuleEngine and branch/family verification."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field

from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel
from cognate_reconstruction.schemas.evidence import FormAnalysis
from cognate_reconstruction.schemas.rules import ApplicationStatus, MatchLocation


class ForwardRuleOperation(StrEnum):
    """Exact 10 forward sound-change operations executed by ``ForwardRuleEngine``."""

    SUBSTITUTE = "substitute"
    DELETE = "delete"
    EPENTHESIS = "epenthesis"
    COALESCE = "coalesce"
    SPLIT = "split"
    METATHESIS = "metathesis"
    COMPENSATORY_LENGTHENING = "compensatory_lengthening"
    VOWEL_HARMONY = "vowel_harmony"
    TONOGENESIS_CODA = "tonogenesis_coda"
    REGISTROGENESIS_ONSET = "registrogenesis_onset"


class ProsodicTier(StrEnum):
    """Segmental or autosegmental tier on which a forward rule operates."""

    SEGMENTAL = "segmental"
    VOWEL = "vowel"
    CONSONANT = "consonant"
    TONE = "tone"
    SYLLABLE = "syllable"
    REGISTER = "register"


SyllablePositionAnchor = Literal[
    "any",
    "onset",
    "medial",
    "nucleus",
    "coda",
    "stressed",
    "unstressed",
    "checked_stop_coda",
    "sonorant_coda",
    "open",
    "initial_syllable",
    "final_syllable",
    "penultimate_syllable",
]


class ForwardTokenMatcher(WorkbenchModel):
    """Matcher for one segmental/class/feature position in a forward rule."""

    kind: Literal["literal", "disjunction", "class", "feature_predicate", "any_vowel", "any_consonant", "zero"]
    literals: tuple[NonEmptyStr, ...] = ()
    class_id: NonEmptyStr | None = None
    feature_predicates: tuple[NonEmptyStr, ...] = ()
    prosodic_slot: SyllablePositionAnchor = "any"


class ForwardReplacementAtom(WorkbenchModel):
    """One replacement atom in a forward rule RHS (literal, set_map, feature delta, back-ref, or zero)."""

    kind: Literal["literal", "set_map", "feature_delta", "backref", "backref_delta", "zero"]
    literal: NonEmptyStr | None = None
    set_map: tuple[tuple[NonEmptyStr, NonEmptyStr], ...] = ()
    feature_deltas: tuple[NonEmptyStr, ...] = ()
    backref_index: int | None = Field(default=None, ge=1)


class ParsedForwardRule(WorkbenchModel):
    """Parsed executable representation of one forward sound-change rule."""

    rule_id: NonEmptyStr = "r1"
    operation: ForwardRuleOperation
    dsl: NonEmptyStr
    tier: ProsodicTier = ProsodicTier.SEGMENTAL
    targets: tuple[ForwardTokenMatcher, ...] = ()
    replacements: tuple[ForwardReplacementAtom, ...] = ()
    left_context: tuple[ForwardTokenMatcher, ...] = ()
    right_context: tuple[ForwardTokenMatcher, ...] = ()
    word_initial: bool = False
    word_final: bool = False
    environment_prosodic_anchor: SyllablePositionAnchor = "any"
    environment_prosodic_side: Literal["left", "right", "either"] = "either"
    coupled_tone_value: NonEmptyStr | None = None
    coupled_register_value: Literal["H", "L"] | None = None
    affix_tone_policy: Literal["toneless", "stem_spread", "default_low", "polar"] | None = None
    tone_split_high: tuple[tuple[NonEmptyStr, NonEmptyStr], ...] = ()
    tone_split_low: tuple[tuple[NonEmptyStr, NonEmptyStr], ...] = ()
    sonorant_register: Literal["low", "high"] = "low"
    syllable_grammar_overrides: tuple[
        tuple[NonEmptyStr, bool | int | tuple[NonEmptyStr, ...]], ...
    ] = ()
    respect_compound_boundary: bool = True
    notes: str = ""


class ForwardFormStep(WorkbenchModel):
    """Execution diff for applying one ``ParsedForwardRule`` to one form."""

    rule_id: NonEmptyStr
    operation: ForwardRuleOperation
    dsl: NonEmptyStr
    input_segments: tuple[str, ...]
    output_segments: tuple[str, ...]
    status: ApplicationStatus
    locations: tuple[MatchLocation, ...] = ()
    applied: bool = False
    remapped_analysis: FormAnalysis | None = None
    explanation: NonEmptyStr


class ForwardDerivationTrace(WorkbenchModel):
    """Complete ordered cascade derivation trace for one concept/form."""

    concept_id: NonEmptyStr
    parent_form_id: NonEmptyStr | None = None
    input_segments: tuple[str, ...]
    predicted_segments: tuple[str, ...]
    steps: tuple[ForwardFormStep, ...] = ()
    final_analysis: FormAnalysis | None = None


class RuleApplicationStats(WorkbenchModel):
    """Per-rule application count and vacuity flag on a branch."""

    rule_id: NonEmptyStr
    operation: ForwardRuleOperation
    dsl: NonEmptyStr
    application_count: int = Field(ge=0)
    eligible_form_count: int = Field(ge=0)
    target_present_form_count: int | None = Field(default=None, ge=0)
    would_empty_count: int = Field(default=0, ge=0)
    flag: Literal["ok", "vacuous_zero_applications", "single_etymon_only"] = "ok"


InteractionKind = Literal[
    "feeding",
    "bleeding",
    "counterfeeding",
    "counterbleeding",
    "push_chain",
    "drag_chain",
    "neutral",
]


class OrderingSwapDiagnostic(WorkbenchModel):
    """Empirical feeding/bleeding/counterbleeding swap test between two rules on a branch."""

    rule_a_id: NonEmptyStr
    rule_b_id: NonEmptyStr
    current_order: tuple[NonEmptyStr, NonEmptyStr]
    swapped_order: tuple[NonEmptyStr, NonEmptyStr]
    interaction_kind: InteractionKind
    current_exact_matches: int = Field(ge=0)
    swapped_exact_matches: int = Field(ge=0)
    exact_match_delta: int
    mean_feature_ned_delta: float
    improved_concept_ids: tuple[NonEmptyStr, ...] = ()
    regressed_concept_ids: tuple[NonEmptyStr, ...] = ()
    causes_vacuous_rule_ids: tuple[NonEmptyStr, ...] = ()
    causes_net_noop_rule_ids: tuple[NonEmptyStr, ...] = ()
    example_traces: tuple[str, ...] = ()
    summary: NonEmptyStr


class ResidualCluster(WorkbenchModel):
    """Grouped recurring derivation mismatch pattern on a branch."""

    cluster_key: NonEmptyStr
    count: int = Field(ge=1)
    mismatch_pattern: NonEmptyStr
    sample_concepts: tuple[NonEmptyStr, ...] = ()
    explanation: NonEmptyStr


class BranchDerivationItem(WorkbenchModel):
    """Derivation comparison for one inherited concept along a branch."""

    concept_id: NonEmptyStr
    child_form_id: NonEmptyStr | None = None
    parent_segments: tuple[str, ...]
    predicted_segments: tuple[str, ...]
    observed_segments: tuple[str, ...]
    exact_match: bool
    ambiguous_slot_compatible: bool = False
    feature_ned: float = Field(ge=0.0, le=1.0)
    leveling_masked: bool = False
    suspect_loan: bool = False
    flags: tuple[str, ...] = ()
    applied_rule_ids: tuple[NonEmptyStr, ...] = ()
    step_trace: tuple[str, ...] = ()


class VerifyBranchDerivationResult(WorkbenchModel):
    """Exception-first output of ``verify_branch_derivation``."""

    rev: int = Field(ge=0)
    parent_id: NonEmptyStr
    child_id: NonEmptyStr
    rule_order: tuple[NonEmptyStr, ...] = ()
    evaluated_concept_count: int = Field(ge=0)
    excluded_borrowed_count: int = Field(default=0, ge=0)
    excluded_lexical_replacement_count: int = Field(default=0, ge=0)
    suspect_loan_count: int = Field(default=0, ge=0)
    masked_leveling_count: int = Field(default=0, ge=0)
    exact_match_count: int = Field(ge=0)
    residual_count: int = Field(ge=0)
    stress_only_residual_count: int = Field(default=0, ge=0)
    tone_only_residual_count: int = Field(default=0, ge=0)
    exact_match_rate: float = Field(ge=0.0, le=1.0)
    stress_adjusted_exact_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    segmental_exact_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_feature_ned: float = Field(ge=0.0, le=1.0)
    stress_adjusted_mean_feature_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    segmental_mean_feature_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    failures_only: bool = True
    omitted_passing_count: int = Field(default=0, ge=0)
    truncated_residual_count: int = Field(default=0, ge=0)
    residual_offset: int = Field(default=0, ge=0)
    next_residual_offset: int | None = Field(default=None, ge=0)
    rule_stats: tuple[RuleApplicationStats, ...] = ()
    recurring_residual_clusters: tuple[ResidualCluster, ...] = ()
    ordering_diagnostics: tuple[OrderingSwapDiagnostic, ...] = ()
    entries: tuple[BranchDerivationItem, ...] = ()
    advisories: tuple[str, ...] = ()


class FamilyBranchRollup(WorkbenchModel):
    """Compact per-branch summary inside ``verify_family_derivation``."""

    edge_key: NonEmptyStr
    parent_id: NonEmptyStr
    child_id: NonEmptyStr
    rule_count: int = Field(ge=0)
    evaluated_concept_count: int = Field(ge=0)
    exact_match_rate: float = Field(ge=0.0, le=1.0)
    stress_adjusted_exact_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    segmental_exact_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_feature_ned: float = Field(ge=0.0, le=1.0)
    stress_adjusted_mean_feature_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    segmental_mean_feature_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    residual_count: int = Field(ge=0)
    stress_only_residual_count: int = Field(default=0, ge=0)
    tone_only_residual_count: int = Field(default=0, ge=0)
    vacuous_rule_ids: tuple[NonEmptyStr, ...] = ()
    e2e_vacuous_rule_ids: tuple[NonEmptyStr, ...] = ()
    beneficial_swap_count: int = Field(default=0, ge=0)


class LeafResidualAttribution(WorkbenchModel):
    """Pinpoints which directed branch introduced an end-to-end leaf residual."""

    leaf_id: NonEmptyStr
    concept_id: NonEmptyStr
    root_segments: tuple[str, ...]
    predicted_leaf_segments: tuple[str, ...]
    observed_leaf_segments: tuple[str, ...]
    exact_match: bool
    feature_ned: float = Field(ge=0.0, le=1.0)
    first_diverging_branch: NonEmptyStr | None = None
    path_trace: tuple[str, ...] = ()


class VerifyFamilyDerivationResult(WorkbenchModel):
    """Exception-first Root-to-Leaves cascade output of ``verify_family_derivation``."""

    rev: int = Field(ge=0)
    evaluated_leaf_pairs: int = Field(ge=0)
    excluded_borrowed_count: int = Field(default=0, ge=0)
    end_to_end_exact_match_count: int = Field(ge=0)
    end_to_end_residual_count: int = Field(ge=0)
    stress_only_residual_count: int = Field(default=0, ge=0)
    end_to_end_exact_match_rate: float = Field(ge=0.0, le=1.0)
    segmental_end_to_end_exact_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    end_to_end_mean_feature_ned: float = Field(ge=0.0, le=1.0)
    failures_only: bool = True
    omitted_passing_count: int = Field(default=0, ge=0)
    truncated_residual_count: int = Field(default=0, ge=0)
    branch_rollups: tuple[FamilyBranchRollup, ...] = ()
    leaf_attributions: tuple[LeafResidualAttribution, ...] = ()
    residuals_by_first_diverging_branch: dict[str, int] = Field(default_factory=dict)
    open_residual_concept_ids: tuple[NonEmptyStr, ...] = ()
    advisories: tuple[str, ...] = ()


__all__ = [
    "BranchDerivationItem",
    "FamilyBranchRollup",
    "ForwardDerivationTrace",
    "ForwardFormStep",
    "ForwardReplacementAtom",
    "ForwardRuleOperation",
    "ForwardTokenMatcher",
    "InteractionKind",
    "LeafResidualAttribution",
    "OrderingSwapDiagnostic",
    "ParsedForwardRule",
    "ProsodicTier",
    "ResidualCluster",
    "RuleApplicationStats",
    "SyllablePositionAnchor",
    "VerifyBranchDerivationResult",
    "VerifyFamilyDerivationResult",
]
