"""Versioned, report-only comparisons. Gold is consumed only after inference."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from cognate_reconstruction.evaluation.metrics import compare_to_nearest
from cognate_reconstruction.evaluation.diagnostics import token_diagnostics, with_unit_diagnostics
from cognate_reconstruction.schemas.beam import ConceptCandidateDistribution
from cognate_reconstruction.schemas.historical import (
    GradedTargetMetrics, HistoricalFormBinding, HistoricalTargetEvaluation,
    TargetConceptEvaluation, TargetValidity, SelectionEvaluation,
)
from cognate_reconstruction.schemas.metrics import MetricDistribution
from cognate_reconstruction.schemas.lexicon import LexicalForm, LanguageLexicon
from cognate_reconstruction.schemas.traversal import ReconstructionStep
from cognate_reconstruction.traversal.beam import TIE_BREAK_EPSILON

EVALUATOR_VERSION = "task02-v1"
TIE_DIAGNOSTICS_VERSION = "ties-v1"

# Explicit migration of one known legacy binding; never interpret reference prose.
LEGACY_BINDINGS = {
    ("burmic", "hillburmish:OldBurmese"): (
        TargetValidity.PROVISIONAL_PROXY,
        "Old Burmese is ancestral to Burmese only, not Achang or Xiandao; "
        "legacy exact-identity annotation; raw scores retained.",
    ),
}

def binding_validity(node_id, source_variety_id, declared=None, note=None):
    if declared is not None:
        return declared, note
    return LEGACY_BINDINGS.get((node_id, source_variety_id), (None, note))

def _graded_metrics(
    concepts: Sequence[TargetConceptEvaluation],
) -> GradedTargetMetrics:
    """Summarize the graded per-concept scores, means beside their spread.

    Concepts with no reconstruction at all are skipped rather than scored as
    maximally wrong: a missing form is a coverage fact, already counted by
    `missing_reconstruction_concepts`, and folding it in as NED 1.0 would let a
    node improve its distance by producing fewer forms.
    """
    top_ned = [
        concept.top_normalized_edit_distance
        for concept in concepts
        if concept.top_normalized_edit_distance is not None
    ]
    beam_ned = [
        concept.beam_best_normalized_edit_distance
        for concept in concepts
        if concept.beam_best_normalized_edit_distance is not None
    ]
    gap = None
    if top_ned and beam_ned:
        gap = max(
            0.0,
            sum(top_ned) / len(top_ned) - sum(beam_ned) / len(beam_ned),
        )
    return GradedTargetMetrics(
        top_edit_distance=MetricDistribution.of(
            [
                concept.top_edit_distance
                for concept in concepts
                if concept.top_edit_distance is not None
            ]
        ),
        top_normalized_edit_distance=MetricDistribution.of(top_ned),
        beam_best_normalized_edit_distance=MetricDistribution.of(beam_ned),
        top_bcubed_f1=MetricDistribution.of(
            [
                concept.top_bcubed_f1
                for concept in concepts
                if concept.top_bcubed_f1 is not None
            ]
        ),
        normalized_edit_distance_selection_gap=gap,
    )


def _evaluate_target(
    binding: HistoricalFormBinding,
    step: ReconstructionStep | None,
    *,
    observed_lexicons: Sequence[LanguageLexicon] | None = None,
    model_committed: bool | None = None,
    descendant_fallback_node_ids: tuple[str, ...] | None = None,
) -> HistoricalTargetEvaluation:
    target_by_concept: dict[str, list[LexicalForm]] = defaultdict(list)
    for form in binding.forms:
        target_by_concept[form.concept_id].append(form)
    distributions = {
        distribution.concept_id: distribution
        for distribution in (step.output_beam.distributions if step else ())
    }
    concepts = []
    missing = top_matches = beam_matches = 0
    for concept_id, forms in sorted(target_by_concept.items()):
        alternatives = tuple(dict.fromkeys(form.segments for form in forms))
        distribution = distributions.get(concept_id)
        graded: dict[str, object] = {}
        top = None
        if distribution is None or not distribution.candidates:
            missing += 1
            top_id = None
            top_segments = None
            top_exact = beam_exact = False
        else:
            top = distribution.candidates[0]
            top_id = top.candidate_id
            top_segments = top.segments
            top_exact = top.segments in alternatives
            beam_exact = any(
                candidate.segments in alternatives
                for candidate in distribution.candidates
            )
            comparison = compare_to_nearest(top.segments, alternatives)
            # Which retained candidate came closest, not merely whether one was
            # exact. Ties go to the earlier candidate, which is the higher-mass
            # one, so the reported best is the one the beam ranked highest among
            # equally close candidates.
            best_candidate, best_comparison = min(
                (
                    (candidate, compare_to_nearest(candidate.segments, alternatives))
                    for candidate in distribution.candidates
                ),
                key=lambda item: item[1].normalized_edit_distance,
            )
            graded = {
                "nearest_target_segments": comparison.nearest_target,
                "top_edit_distance": comparison.edit_distance,
                "top_normalized_edit_distance": comparison.normalized_edit_distance,
                "top_bcubed_precision": comparison.bcubed_precision,
                "top_bcubed_recall": comparison.bcubed_recall,
                "top_bcubed_f1": comparison.bcubed_f1,
                "beam_best_candidate_id": best_candidate.candidate_id,
                "beam_best_candidate_segments": best_candidate.segments,
                "beam_best_edit_distance": best_comparison.edit_distance,
                "beam_best_normalized_edit_distance": (
                    best_comparison.normalized_edit_distance
                ),
            }
        top_matches += top_exact
        beam_matches += beam_exact
        concepts.append(
            TargetConceptEvaluation(
                concept_id=concept_id,
                target_form_ids=tuple(form.form_id for form in forms),
                target_segment_alternatives=alternatives,
                top_candidate_id=top_id,
                top_candidate_segments=top_segments,
                top_exact_match=top_exact,
                beam_exact_match=beam_exact,
                token_diagnostics=with_unit_diagnostics(token_diagnostics(
                    top_segments, alternatives,
                    unresolved_scope=(binding.source_variety_id == "hillburmish:ProtoBurmish"
                                      and concept_id == "406"),
                ), top, forms),
                **graded,
            )
        )
    denominator = len(concepts)
    selection = None
    if observed_lexicons is not None:
        observed: dict[str, set[tuple[str, ...]]] = defaultdict(set)
        for lexicon in observed_lexicons:
            for form in lexicon.forms:
                observed[form.concept_id].add(form.segments)
        eligible = tuple(c.concept_id for c in concepts if observed[c.concept_id])
        reachable = tuple(c.concept_id for c in concepts
                          if observed[c.concept_id].intersection(c.target_segment_alternatives))
        outside_top = tuple(c.concept_id for c in concepts
                            if c.concept_id in eligible and c.concept_id not in reachable
                            and c.top_exact_match)
        outside_beam = tuple(c.concept_id for c in concepts
                             if c.concept_id in eligible and c.concept_id not in reachable
                             and c.beam_exact_match)
        selection = SelectionEvaluation(
            eligible_concept_ids=eligible, oracle_reachable_concept_ids=reachable,
            outside_selection_top_hit_ids=outside_top,
            outside_selection_beam_hit_ids=outside_beam,
            eligible_concepts=len(eligible), oracle_reachable_concepts=len(reachable),
            outside_selection_top_hits=len(outside_top), outside_selection_beam_hits=len(outside_beam),
        )
    validity, validity_note = binding_validity(
        binding.node_id, binding.source_variety_id,
        binding.target_validity, binding.target_validity_note,
    )
    return HistoricalTargetEvaluation(
        node_id=binding.node_id,
        source_variety_id=binding.source_variety_id,
        source_reference=binding.source_reference,
        target_form_count=len(binding.forms),
        evaluated_concepts=denominator,
        missing_reconstruction_concepts=missing,
        top_exact_matches=top_matches,
        beam_exact_matches=beam_matches,
        top_exact_rate=top_matches / denominator if denominator else 0.0,
        beam_exact_rate=beam_matches / denominator if denominator else 0.0,
        concepts=tuple(concepts),
        gold_evidence_kind=binding.gold_evidence_kind,
        failure_fallback=step.diagnostics.failure_fallback if step else False,
        graded=_graded_metrics(concepts),
        evaluator_version=EVALUATOR_VERSION,
        target_validity=validity, target_validity_note=validity_note,
        model_committed=model_committed,
        descendant_fallback_node_ids=descendant_fallback_node_ids,
        selection=selection,
    )


def evaluate_concept_tie_diagnostics(
    concept_id: str,
    distribution: ConceptCandidateDistribution | None,
    alternatives: Sequence[tuple[str, ...]],
    *,
    beam_width: int | None = None,
) -> dict[str, Any]:
    """Compute `ties-v1` top-tie fractional exactness for a single evaluated concept."""
    if distribution is None or not distribution.candidates:
        return {
            "concept_id": concept_id,
            "missing_output": True,
            "top_tie_size": 0,
            "is_tied_top": False,
            "is_tie_saturated": False,
            "tied_top_exact_count": 0,
            "expected_top_exact": 0.0,
        }

    best_log_score = max(cand.log_score for cand in distribution.candidates)
    tied_cands = tuple(
        cand
        for cand in distribution.candidates
        if abs(cand.log_score - best_log_score) < TIE_BREAK_EPSILON
    )
    mass_by_segments: dict[tuple[str, ...], float] = {}
    for cand in tied_cands:
        mass_by_segments[cand.segments] = (
            mass_by_segments.get(cand.segments, 0.0) + float(cand.probability)
        )
    tied_top_segments = tuple(mass_by_segments.keys())
    k = len(tied_top_segments)
    gold_set = set(alternatives)
    tied_top_exact_count = sum(1 for segs in tied_top_segments if segs in gold_set)
    total_tied_mass = sum(mass_by_segments.values())
    if total_tied_mass > 0.0:
        gold_tied_mass = sum(
            mass for segs, mass in mass_by_segments.items() if segs in gold_set
        )
        expected_top_exact = gold_tied_mass / total_tied_mass
    else:
        expected_top_exact = (
            sum(1 for cand in tied_cands if cand.segments in gold_set) / len(tied_cands)
            if tied_cands
            else 0.0
        )
    is_tied_top = k >= 2
    all_slots_tied = all(
        abs(cand.log_score - best_log_score) < TIE_BREAK_EPSILON
        for cand in distribution.candidates
    )
    is_tie_saturated = bool(
        beam_width is not None
        and beam_width >= 2
        and len(distribution.candidates) >= beam_width
        and all_slots_tied
    )
    return {
        "concept_id": concept_id,
        "missing_output": False,
        "top_tie_size": k,
        "is_tied_top": is_tied_top,
        "is_tie_saturated": is_tie_saturated,
        "tied_top_exact_count": tied_top_exact_count,
        "expected_top_exact": expected_top_exact,
    }


def evaluate_target_tie_diagnostics(
    binding: HistoricalFormBinding,
    step: ReconstructionStep | None,
) -> dict[str, Any]:
    """Compute additive `ties-v1` tie-awareness metrics for one historical target node.

    Leaves `task02-v1` headline `top_exact_matches` / `beam_exact_matches` untouched.
    """
    target_by_concept: dict[str, list[LexicalForm]] = defaultdict(list)
    for form in binding.forms:
        target_by_concept[form.concept_id].append(form)

    beam_width = step.output_beam.beam_width if step is not None else None
    distributions = {
        distribution.concept_id: distribution
        for distribution in (step.output_beam.distributions if step is not None else ())
    }

    concept_records: list[dict[str, Any]] = []
    missing = 0
    tied_top_ids: list[str] = []
    tie_saturated_ids: list[str] = []
    expected_top_matches = 0.0

    for concept_id, forms in sorted(target_by_concept.items()):
        alternatives = tuple(dict.fromkeys(form.segments for form in forms))
        rec = evaluate_concept_tie_diagnostics(
            concept_id,
            distributions.get(concept_id),
            alternatives,
            beam_width=beam_width,
        )
        concept_records.append(rec)
        if rec["missing_output"]:
            missing += 1
        if rec["is_tied_top"]:
            tied_top_ids.append(concept_id)
        if rec["is_tie_saturated"]:
            tie_saturated_ids.append(concept_id)
        expected_top_matches += float(rec["expected_top_exact"])

    denominator = len(concept_records)
    return {
        "version": TIE_DIAGNOSTICS_VERSION,
        "node_id": binding.node_id,
        "beam_width": beam_width,
        "evaluated_concepts": denominator,
        "missing_reconstruction_concepts": missing,
        "tied_top_concept_count": len(tied_top_ids),
        "tie_saturated_concept_count": len(tie_saturated_ids),
        "expected_top_exact_matches_under_ties": expected_top_matches,
        "expected_top_exact_rate_under_ties": (
            expected_top_matches / denominator if denominator else 0.0
        ),
        "tied_top_concept_ids": tied_top_ids,
        "tie_saturated_concept_ids": tie_saturated_ids,
        "concepts": concept_records,
    }


def summarize_tie_diagnostics(
    target_tie_reports: Sequence[Mapping[str, Any]],
    *,
    output_kinds: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate `ties-v1` tie-awareness metrics across evaluated targets."""
    planned = 0
    tied_top = 0
    tie_saturated = 0
    expected_matches = 0.0

    committed_planned = 0
    committed_tied_top = 0
    committed_tie_saturated = 0
    committed_expected_matches = 0.0

    for idx, report in enumerate(target_tie_reports):
        eval_n = int(report.get("evaluated_concepts", 0))
        t_top = int(report.get("tied_top_concept_count", 0))
        t_sat = int(report.get("tie_saturated_concept_count", 0))
        exp_m = float(report.get("expected_top_exact_matches_under_ties", 0.0))

        planned += eval_n
        tied_top += t_top
        tie_saturated += t_sat
        expected_matches += exp_m

        if output_kinds is not None and idx < len(output_kinds) and output_kinds[idx] == "committed":
            committed_planned += eval_n
            committed_tied_top += t_top
            committed_tie_saturated += t_sat
            committed_expected_matches += exp_m

    out: dict[str, Any] = {
        "version": TIE_DIAGNOSTICS_VERSION,
        "planned_concepts": planned,
        "tied_top_concept_count": tied_top,
        "tie_saturated_concept_count": tie_saturated,
        "expected_top_exact_matches_under_ties": expected_matches,
        "expected_top_exact_rate_under_ties": (
            expected_matches / planned if planned else None
        ),
    }
    if output_kinds is not None:
        out.update(
            {
                "committed_node_concepts": committed_planned,
                "committed_tied_top_concept_count": committed_tied_top,
                "committed_tie_saturated_concept_count": committed_tie_saturated,
                "committed_expected_top_exact_matches_under_ties": committed_expected_matches,
                "conditional_committed_expected_top_exact_rate_under_ties": (
                    committed_expected_matches / committed_planned
                    if committed_planned
                    else None
                ),
                "end_to_end_model_expected_top_exact_rate_under_ties": (
                    committed_expected_matches / planned if planned else None
                ),
            }
        )
    return out
