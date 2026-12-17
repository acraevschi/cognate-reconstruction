"""Offline verification suite for Workstream B upgrades ($0, 0 live calls).

Covers:
  - P5 `evaluation/forward.py`: `compute_forward_rule_support`, `majority_min3`,
    `ge2hit`, LOO support, cascade-position intermediate firing, `eval_zero_dev_support_rule_ids`,
    and unchanged `ForwardComplexityReport.as_dict()`.
  - P0a `evaluation/targets.py`, `run.py`, `diagnostics.py`: `ties-v1` fractional
    tie-awareness metrics (untied, tied, duplicate-segment dedup, beam-saturated)
    and `task01-v1` target-level `segment_only` headline summaries (tonal vs non-tonal gold).
  - P1 & P5 `evaluation/critic.py`: gold-free `diagnostics_version == "p1p5-v1"`,
    uncapped `assembly_provenance`, and `contrastive_branch_support` (all 9 Q4 edge cases:
    etymon inheritance, compound `mixed`, boundary/residue exclusion, `None` insertion/deletion,
    unseen `(0, 0, 0)` competitors, legacy `concepts-legacy`, `leaf|reconstructed`, deterministic
    None-safe sorting).
  - `tools/real_family_benchmark_probe.py`: P1 observational locus join (`>= 11/16` B06b root
    misses), `ties-v1` + `segment_only` surfacing, and P3 `BeamPolicy` counterfactual replay on
    banked B06b Polynesian and B04 Burmish runs without mutating `runs/`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction.evaluation.critic import (
    CRITIC_DIAGNOSTICS_VERSION,
    CRITIC_EVALUATOR_VERSION,
    REAL_RUN_DEFECT_CATEGORIES,
    _build_node_contrastive_branch_support,
    audit_run_directory,
)
from cognate_reconstruction.evaluation.diagnostics import (
    SEGMENT_ONLY_DIAGNOSTICS_VERSION,
    gold_has_superscript_tones,
    summarize_segment_only_targets,
    summarize_target_segment_only,
)
from cognate_reconstruction.evaluation.forward import (
    RULE_SUPPORT_VERSION,
    ForwardBranchHypothesis,
    ForwardComplexityReport,
    compare_forward_hypotheses,
    compute_forward_rule_support,
    evaluate_forward_split,
)
from cognate_reconstruction.evaluation.run import evaluate_run, evaluate_run_diagnostics
from cognate_reconstruction.evaluation.targets import (
    EVALUATOR_VERSION,
    TIE_DIAGNOSTICS_VERSION,
    _evaluate_target,
    evaluate_target_tie_diagnostics,
    summarize_tie_diagnostics,
)
from cognate_reconstruction.schemas.beam import (
    CandidateDerivation,
    ConceptCandidateDistribution,
    NodeBeamState,
    ReconstructionCandidate,
)
from cognate_reconstruction.schemas.evidence import (
    COUNT_SEMANTICS_VERSION,
    EvidencePiece,
    FormAnalysis,
    PieceSource,
)
from cognate_reconstruction.schemas.historical import (
    HistoricalFormBinding,
    HistoricalFormRole,
)
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.inventory import (
    ColumnResolution,
    CompetingChoice,
    ConceptAssemblyReport,
)
from cognate_reconstruction.schemas.lexicon import (
    ConceptMetadata,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.traversal import (
    ReconstructionDiagnostics,
    ReconstructionStep,
)
from tools.real_family_benchmark_probe import (
    counterfactual_assembly_replay,
    evaluate_benchmark_run,
    join_assembly_provenance_with_targets,
)

ROOT = Path(__file__).resolve().parents[2]
B06B_POLY_EXP = ROOT / "runs/experiments/b06b-polynesian-gemini-b05-benchmark"
B06B_POLY_RUN = B06B_POLY_EXP / "runs/polynesian-gemini"
B04_POLY_EXP = ROOT / "runs/experiments/b04-polynesian-gemini-b03-benchmark"
B04_POLY_RUN = B04_POLY_EXP / "runs/polynesian-gemini"
B04_POLY_PAYLOAD = B04_POLY_EXP / "inputs/polynesian.payload.json"
B04_BURM_EXP = ROOT / "runs/experiments/b04-burmish-gemini-b03-benchmark"
B04_BURM_RUN = B04_BURM_EXP / "runs/burmish-gemini"
B04_BURM_PAYLOAD = B04_BURM_EXP / "inputs/burmish.payload.json"


# ===========================================================================
# 1. P5 Forward Rule Support (`evaluation/forward.py`)
# ===========================================================================


def test_forward_complexity_report_as_dict_keys_unchanged() -> None:
    report = ForwardComplexityReport(
        rule_count=1,
        total_target_tokens=1,
        total_replacement_tokens=1,
        total_context_tokens=0,
        boundary_constraint_count=0,
        lexical_exception_count=0,
        max_lexical_exceptions=1,
        exception_bound_exceeded=False,
        single_etymon_dev_rule_ids=(),
        zero_application_dev_rule_ids=(),
        description_token_complexity=2,
        assumptions_note="note",
    )
    assert set(report.as_dict().keys()) == {
        "rule_count",
        "total_target_tokens",
        "total_replacement_tokens",
        "total_context_tokens",
        "boundary_constraint_count",
        "lexical_exception_count",
        "max_lexical_exceptions",
        "exception_bound_exceeded",
        "single_etymon_dev_rule_ids",
        "zero_application_dev_rule_ids",
        "description_token_complexity",
        "assumptions_note",
    }


def test_forward_rule_support_cascade_position_thresholds_and_loo() -> None:
    # Cascade:
    #   r0: a > o   (fires on 4 dev etyma: e1, e2, e3, e4 — all 4 exact -> n=4, x=4; LOO (3,3) passes both!)
    #   r1: o > u   (fires ONLY on intermediate `o` produced by r0 on e1..e4, NOT raw ancestor -> n=4, x=4!)
    #   r2: p > f   (fires on 3 dev etyma: e1, e2 exact; e5 wrong -> n=3, x=2 -> passes maj3 & ge2hit;
    #                LOO on e1/e2 leaves (2, 1) -> 0.5 not > 0.5 -> fails both!)
    #   r3: t > s   (fires on 2 dev etyma: e6, e7 exact -> n=2, x=2 -> maj3=False, ge2hit=True;
    #                LOO leaves (1, 1) -> fails both!)
    #   r4: k > x   (fires on 0 dev etyma -> n=0, x=0; fires on eval test concept `t1`!)
    hyp = ForwardBranchHypothesis(
        hypothesis_id="h_cascade_support",
        parent_node_id="r",
        child_node_id="d",
        rule_sources=("a > o", "o > u", "p > f", "t > s", "k > x"),
    )
    dev_anc = {
        "c1": ("p", "a"),
        "c1_dup": ("p", "a"),  # shares etymon e1 with c1 -> must NOT double-count!
        "c2": ("p", "a", "m"),
        "c3": ("m", "a"),
        "c4": ("n", "a"),
        "c5": ("p", "i"),  # r2 fires (p>f -> f i), target is p i (miss!)
        "c6": ("t", "i"),  # r3 fires (t>s -> s i), exact
        "c7": ("t", "e"),  # r3 fires (t>s -> s e), exact
    }
    dev_tgt = {
        "c1": ("f", "u"),
        "c1_dup": ("f", "u"),
        "c2": ("f", "u", "m"),
        "c3": ("m", "u"),
        "c4": ("n", "u"),
        "c5": ("p", "i"),  # mismatch for r2
        "c6": ("s", "i"),
        "c7": ("s", "e"),
    }
    dev_etym: dict[str, str | None] = {
        "c1": "e1",
        "c1_dup": "e1",
        "c2": "e2",
        "c3": "e3",
        "c4": "e4",
        "c5": "e5",
        "c6": None,  # None etymon -> counted per ("concept", "c6")
        "c7": None,  # None etymon -> counted per ("concept", "c7")
    }

    # Evaluate on held-out split where r4 (k > x) fires despite 0 dev support
    test_eval = evaluate_forward_split(
        hyp,
        split_name="held_out_test",
        concept_ids=("t1",),
        concept_to_etymon_id={"t1": "et1"},
        ancestor_forms={"t1": ("k", "i")},
        target_daughter_forms={"t1": ("x", "i")},
        dev_ancestor_forms_for_complexity=dev_anc,
        dev_concept_to_etymon_id={k: v for k, v in dev_etym.items() if v is not None},
        dev_target_daughter_forms=dev_tgt,
    )

    rs = test_eval["rule_support"]
    assert rs["support_version"] == RULE_SUPPORT_VERSION
    assert rs["display_only"] is True
    assert rs["dev_targets_available"] is True
    assert rs["dev_etymon_count"] == 7  # e1..e5 + ("concept", c6) + ("concept", c7)
    assert rs["dev_exact_etymon_count"] == 6  # all except e5

    by_idx = {row["step_index"]: row for row in rs["rules"]}

    # r0 (a > o) and r1 (o > u on intermediate forms!): both n=4, x=4
    assert by_idx[0]["dev_scope_etymon_count"] == 4
    assert by_idx[0]["dev_exact_hit_etymon_count"] == 4
    assert by_idx[0]["passes_majority_min3"] is True
    assert by_idx[0]["passes_ge2hit"] is True

    assert by_idx[1]["dev_scope_etymon_count"] == 4
    assert by_idx[1]["dev_exact_hit_etymon_count"] == 4
    assert by_idx[1]["passes_majority_min3"] is True
    assert by_idx[1]["passes_ge2hit"] is True

    # r2 (p > f): e1, e2 exact; e5 miss -> n=3, x=2
    assert by_idx[2]["dev_scope_etymon_count"] == 3
    assert by_idx[2]["dev_exact_hit_etymon_count"] == 2
    assert by_idx[2]["passes_majority_min3"] is True
    assert by_idx[2]["passes_ge2hit"] is True

    # r3 (t > s): c6, c7 exact -> n=2, x=2 (fails maj3, passes ge2hit)
    assert by_idx[3]["dev_scope_etymon_count"] == 2
    assert by_idx[3]["dev_exact_hit_etymon_count"] == 2
    assert by_idx[3]["passes_majority_min3"] is False
    assert by_idx[3]["passes_ge2hit"] is True

    # r4 (k > x): 0 dev etyma, fired on eval split t1 -> listed in eval_zero_dev_support_rule_ids
    assert by_idx[4]["dev_scope_etymon_count"] == 0
    assert by_idx[4]["dev_exact_hit_etymon_count"] == 0
    assert by_idx[4]["eval_fired_concept_count"] == 1
    assert rs["eval_zero_dev_support_rule_ids"] == [by_idx[4]["rule_id"]]

    # LOO check:
    # - e3, e4 only use r0, r1 (n=4, x=4 -> LOO (3,3) passes both maj3 and ge2hit) -> 2 etyma!
    # - e1, e2 use r0, r1, r2 (r2 LOO is (2,1) -> 0.5 not > 0.5 -> fails both)
    # - e5 is not exact
    # - c6, c7 use r3 (r3 LOO is (1,1) -> fails both maj3 and ge2hit)
    loo = rs["loo"]
    assert loo["loo_supported_exact_etymon_count_majority_min3"] == 2
    assert loo["loo_supported_exact_etymon_count_ge2hit"] == 2

    # Direct helper check with explicit None values in dev_concept_to_etymon_id
    direct = compute_forward_rule_support(
        hyp,
        dev_ancestor_forms=dev_anc,
        dev_target_daughter_forms=dev_tgt,
        dev_concept_to_etymon_id=dev_etym,
    )
    assert direct["dev_etymon_count"] == 7
    assert direct["loo"]["loo_supported_exact_etymon_count_majority_min3"] == 2

    # Compare propagation check
    diff = compare_forward_hypotheses(test_eval, test_eval)
    assert diff["before_rule_support_loo"] == loo
    assert diff["after_rule_support_loo"] == loo


# ===========================================================================
# 2. P0a Tie Metrics (`ties-v1`) & Segment-Only Headline (`task01-v1`)
# ===========================================================================


def _make_step_from_distributions(
    node_id: str,
    distributions: tuple[ConceptCandidateDistribution, ...],
    *,
    beam_width: int = 5,
) -> ReconstructionStep:
    return ReconstructionStep(
        parent_node_id=node_id,
        child_node_ids=("c1", "c2"),
        input_beams=(
            NodeBeamState(node_id="c1", distributions=(), beam_width=beam_width),
            NodeBeamState(node_id="c2", distributions=(), beam_width=beam_width),
        ),
        output_beam=NodeBeamState(
            node_id=node_id,
            distributions=distributions,
            beam_width=beam_width,
            source_child_ids=("c1", "c2"),
        ),
        diagnostics=ReconstructionDiagnostics(
            rule_count=0,
            rule_complexity_cost=0,
            rule_results_evaluated=0,
            successful_applications=0,
            target_absent=0,
            context_mismatches=0,
            anchor_mismatches=0,
            rule_coverage=0.0,
            anomaly_count=0,
            anomaly_rate=0.0,
            identity_reconstruction=False,
        ),
    )


def _cand(
    cid: str,
    segs: tuple[str, ...],
    prob: float,
    log_score: float,
    *,
    analysis: FormAnalysis | None = None,
) -> ReconstructionCandidate:
    return ReconstructionCandidate(
        candidate_id=cid,
        segments=segs,
        probability=prob,
        log_score=log_score,
        analysis=analysis,
        derivations=(
            CandidateDerivation(
                derivation_id=f"d:{cid}",
                child_candidate_ids=("x",),
            ),
        ),
    )


def test_ties_v1_metrics_untied_tied_dedup_and_saturated() -> None:
    binding = HistoricalFormBinding(
        node_id="proto",
        role=HistoricalFormRole.TARGET,
        source_variety_id="gold:proto",
        forms=(
            LexicalForm(form_id="g:1", variety_id="proto", concept_id="c1", segments=("p", "a")),
            LexicalForm(form_id="g:2", variety_id="proto", concept_id="c2", segments=("t", "i")),
            LexicalForm(form_id="g:3", variety_id="proto", concept_id="c3", segments=("k", "u")),
            LexicalForm(form_id="g:4", variety_id="proto", concept_id="c4", segments=("m", "a")),
            LexicalForm(form_id="g:4b", variety_id="proto", concept_id="c4", segments=("n", "a")),
        ),
    )

    # c1: untied winner matching gold -> k=1, expected=1.0
    d1 = ConceptCandidateDistribution(
        concept_id="c1",
        candidates=(
            _cand("c1_0", ("p", "a"), 0.8, math.log(0.8)),
            _cand("c1_1", ("b", "a"), 0.2, math.log(0.2)),
        ),
    )
    # c2: 2-way tie within TIE_BREAK_EPSILON across ALL 3 beam slots (duplicate segment tuple
    #     with different FormAnalysis fills slot 2), gold ("t", "i") is 1 of 2 distinct tied tuples
    #     -> k=2, expected=0.5, AND beam-slot saturated (3 tied slots >= beam_width=3)!
    a1 = FormAnalysis(
        claim="source",
        pieces=(EvidencePiece(unit_id="u1", kind="whole", segment_indices=(0, 1)),),
    )
    a2 = FormAnalysis(
        claim="source",
        pieces=(EvidencePiece(unit_id="u2", kind="whole", segment_indices=(0, 1)),),
    )
    d2 = ConceptCandidateDistribution(
        concept_id="c2",
        candidates=(
            _cand("c2_0", ("d", "i"), 1 / 3, -1.0, analysis=a1),
            _cand("c2_1", ("d", "i"), 1 / 3, -1.0, analysis=a2),
            _cand("c2_2", ("t", "i"), 1 / 3, -1.0),
        ),
    )
    # c3: unsaturated 2-way tie (only 2 slots < beam_width=3, 1 matches gold) -> k=2, expected=0.5, saturated=False
    d3 = ConceptCandidateDistribution(
        concept_id="c3",
        candidates=(
            _cand("c3_0", ("g", "u"), 0.5, -1.0),
            _cand("c3_1", ("k", "u"), 0.5, -1.0),
        ),
    )
    # c4: tie-saturated with multi-gold alternatives ("m","a") and ("n","a") both in top-3 tie -> expected=2/3
    d4 = ConceptCandidateDistribution(
        concept_id="c4",
        candidates=(
            _cand("c4_0", ("l", "a"), 1 / 3, -1.0),
            _cand("c4_1", ("m", "a"), 1 / 3, -1.0),
            _cand("c4_2", ("n", "a"), 1 / 3, -1.0),
        ),
    )

    step = _make_step_from_distributions("proto", (d1, d2, d3, d4), beam_width=3)

    # task02-v1 untouched: only c1 has top_exact_match=True; all 4 have beam_exact_match=True
    ev = _evaluate_target(binding, step)
    assert ev.evaluator_version == EVALUATOR_VERSION == "task02-v1"
    assert ev.top_exact_matches == 1
    assert ev.beam_exact_matches == 4

    # ties-v1 additive diagnostics
    ties = evaluate_target_tie_diagnostics(binding, step)
    assert ties["version"] == TIE_DIAGNOSTICS_VERSION == "ties-v1"
    assert ties["evaluated_concepts"] == 4
    assert ties["tied_top_concept_count"] == 3  # c2, c3, c4
    # [MED-9]: c2 (3 tied slots across 2 distinct segment tuples) & c4 are beam-slot saturated; c3 (2 slots < 3) is NOT!
    assert ties["tie_saturated_concept_count"] == 2
    assert ties["tie_saturated_concept_ids"] == ["c2", "c4"]
    # Mass-weighted deduplication on d2: two ("d","i") slots (2/3 mass) + one gold ("t","i") slot (1/3 mass) -> 1/3.
    expected_total = 1.0 + (1.0 / 3.0) + 0.5 + (2.0 / 3.0)
    assert math.isclose(ties["expected_top_exact_matches_under_ties"], expected_total, rel_tol=1e-9)
    assert math.isclose(ties["expected_top_exact_rate_under_ties"], expected_total / 4.0, rel_tol=1e-9)

    summary = summarize_tie_diagnostics([ties], output_kinds=["committed"])
    assert summary["version"] == "ties-v1"
    assert summary["committed_tied_top_concept_count"] == 3
    assert summary["committed_tie_saturated_concept_count"] == 2
    assert math.isclose(
        summary["conditional_committed_expected_top_exact_rate_under_ties"],
        expected_total / 4.0,
        rel_tol=1e-9,
    )


def test_segment_only_headline_detects_superscript_tones_and_scores_beam() -> None:
    tonal_binding = HistoricalFormBinding(
        node_id="proto_tonal",
        role=HistoricalFormRole.TARGET,
        source_variety_id="gold:tonal",
        forms=(
            LexicalForm(form_id="t:1", variety_id="proto_tonal", concept_id="c1", segments=("ŋ", "a", "¹")),
            LexicalForm(form_id="t:2", variety_id="proto_tonal", concept_id="c2", segments=("p", "o", "²")),
        ),
    )
    # c1: top has leaf contour ⁵⁵ (full miss, segment-only exact!)
    # c2: top has wrong segment ("b","o","⁵¹"), beam candidate 2 has ("p","o","⁵¹") (segment-only beam exact!)
    d1 = ConceptCandidateDistribution(
        concept_id="c1",
        candidates=(_cand("c1_0", ("ŋ", "a", "⁵⁵"), 1.0, 0.0),),
    )
    d2 = ConceptCandidateDistribution(
        concept_id="c2",
        candidates=(
            _cand("c2_0", ("b", "o", "⁵¹"), 0.7, math.log(0.7)),
            _cand("c2_1", ("p", "o", "⁵¹"), 0.3, math.log(0.3)),
        ),
    )
    step = _make_step_from_distributions("proto_tonal", (d1, d2), beam_width=5)
    ev = _evaluate_target(tonal_binding, step)
    assert ev.top_exact_matches == 0
    assert ev.beam_exact_matches == 0

    seg = summarize_target_segment_only(ev, step)
    assert seg["version"] == SEGMENT_ONLY_DIAGNOSTICS_VERSION == "task01-v1"
    assert seg["has_superscript_tones_in_gold"] is True
    assert seg["segment_only_top_exact_matches"] == 1
    assert seg["segment_only_top_exact_rate"] == 0.5
    assert seg["segment_only_beam_exact_matches"] == 2
    assert seg["segment_only_beam_exact_rate"] == 1.0
    assert math.isclose(seg["mean_segment_only_top_ned"], 0.25, rel_tol=1e-9)
    assert math.isclose(seg["mean_segment_only_beam_ned"], 0.0, rel_tol=1e-9)

    # Non-tonal gold must report has_superscript_tones_in_gold=False
    non_tonal_binding = HistoricalFormBinding(
        node_id="proto_plain",
        role=HistoricalFormRole.TARGET,
        source_variety_id="gold:plain",
        forms=(
            LexicalForm(form_id="p:1", variety_id="proto_plain", concept_id="c1", segments=("m", "a", "t", "a")),
        ),
    )
    assert gold_has_superscript_tones(non_tonal_binding) is False


# ===========================================================================
# 3. P5 Critic Contrastive Branch Support Unit Tests (All 9 Q4 Edge Cases)
# ===========================================================================


def test_contrastive_branch_support_edge_cases() -> None:
    # Active children: "leaf_a" (leaf) and "int_b" (reconstructed)
    # c1: compound with etymon E1 occurring TWICE under proto *p:
    #     - col 0: reflexes ('p', 'p') -> *p (with competing choice *b)
    #     - col 1: boundary '+' -> MUST BE SKIPPED
    #     - col 2: reflexes ('f', 'p') -> *p (same etymon E1 -> leaf_a has {'p','f'} => mixed=1, not x!)
    #     - col 3: residue_policy -> MUST BE SKIPPED
    # c2: etymon E2 under proto *p: reflexes ('p', None) -> *p (deletion in int_b; None competitor labeled "Ø")
    # c3: unresolved unit (etymon_id=None, unit_id="whole:unknown") under proto None (insertion in leaf_a):
    #     - reflexes ('ʔ', None) -> None
    r1 = ConceptAssemblyReport(
        concept_id="c1",
        alignment_id="a1",
        assembled_segments=("p", "+", "p", "a"),
        column_count=4,
        columns=(
            ColumnResolution(
                column_index=0,
                reflexes=("p", "p"),
                set_id="csu-1",
                proto_segment="p",
                resolved_by="set",
                unit_id="cog:E1",
                source_positions=(PieceSource(form_id="f1", cognate_set_id="E1", segment_indices=(0,)),),
                competing_choices=(CompetingChoice(set_id="csu-alt", proto_segment="b", confidence=0.5),),
            ),
            ColumnResolution(
                column_index=1,
                reflexes=("+", "+"),
                set_id="csu-bnd",
                proto_segment="+",
                resolved_by="set",
                unit_id="boundary:E1:E1:+",
            ),
            ColumnResolution(
                column_index=2,
                reflexes=("f", "p"),
                set_id="csu-2",
                proto_segment="p",
                resolved_by="conditioned_set",
                unit_id="cog:E1",
                source_positions=(PieceSource(form_id="f2", cognate_set_id="E1", segment_indices=(2,)),),
            ),
            ColumnResolution(
                column_index=3,
                reflexes=("a", "o"),
                set_id=None,
                proto_segment="a",
                resolved_by="residue_policy",
                unit_id="cog:E1",
            ),
        ),
    )
    r2 = ConceptAssemblyReport(
        concept_id="c2",
        alignment_id="a2",
        assembled_segments=("p",),
        column_count=1,
        columns=(
            ColumnResolution(
                column_index=0,
                reflexes=("p", None),
                set_id="csu-3",
                proto_segment="p",
                resolved_by="set",
                unit_id="cog:E2",
                source_positions=(PieceSource(form_id="f3", cognate_set_id="E2", segment_indices=(0,)),),
            ),
        ),
    )
    r3 = ConceptAssemblyReport(
        concept_id="c3",
        alignment_id="a3",
        assembled_segments=(),
        column_count=1,
        columns=(
            ColumnResolution(
                column_index=0,
                reflexes=("ʔ", None),
                set_id="csu-4",
                proto_segment=None,
                resolved_by="set",
                unit_id="whole:unknown",
                source_positions=(PieceSource(form_id="f4", cognate_set_id=None, segment_indices=(0,)),),
            ),
        ),
    )

    attesting = {
        "c1": {"leaf_a", "int_b"},
        "c2": {"leaf_a", "int_b"},
        "c3": {"leaf_a", "int_b"},
    }
    res = _build_node_contrastive_branch_support(
        "root",
        (r1, r2, r3),
        ("leaf_a", "int_b"),
        attesting_by_concept=attesting,
        reconstructed_node_ids=frozenset({"int_b", "root"}),
        has_evidence_revision=True,
    )

    assert res["count_semantics"] == COUNT_SEMANTICS_VERSION
    assert res["committed_column_count"] == 4  # boundary + residue excluded!
    assert [c["child_node_id"] for c in res["children"]] == ["leaf_a", "int_b"]
    assert [c["child_kind"] for c in res["children"]] == ["leaf", "reconstructed"]

    # Check leaf_a under ('p', 'p') -> *p:
    # E1 has {'p', 'f'} -> mixed=1; E2 has {'p'} -> x=1; total n=2
    leaf_a = res["children"][0]
    grp_pp = next(g for g in leaf_a["groups"] if g["reflexes"] == ["p", "p"])
    assert grp_pp["chosen_support"] == {"x": 1, "mixed": 1, "n": 2}
    # Competitor *b was NEVER chosen at node -> (0, 0, 0), not NaN!
    comp_b = next(c for c in grp_pp["competitors"] if c["proto_segment"] == "b")
    assert (comp_b["x"], comp_b["mixed"], comp_b["n"]) == (0, 0, 0)
    assert comp_b["competitor_sources"] == ["competing_choice"]

    # Check ('p', None) -> *p on int_b (reconstructed):
    # E1 has {'p'}, E2 has {None} -> chosen *p -> None has x=1, mixed=0, n=2;
    # competitor None ("Ø") was chosen once in c3 where int_b had None -> (1, 0, 1)!
    int_b = res["children"][1]
    grp_pnone = next(g for g in int_b["groups"] if g["reflexes"] == ["p", None])
    assert grp_pnone["chosen_mapping_kind"] == "deletion_in_child"
    assert grp_pnone["chosen_support"] == {"x": 1, "mixed": 0, "n": 2}
    comp_zero = next(c for c in grp_pnone["competitors"] if c["proto_segment"] is None)
    assert comp_zero["proto_label"] == "Ø"
    assert comp_zero["mapping_kind"] == "absent_in_both"
    assert (comp_zero["x"], comp_zero["mixed"], comp_zero["n"]) == (1, 0, 1)

    # Check insertion ('ʔ', None) -> None on leaf_a
    grp_ins = next(g for g in leaf_a["groups"] if g["reflexes"] == ["ʔ", None])
    assert grp_ins["chosen_proto_label"] == "Ø"
    assert grp_ins["chosen_mapping_kind"] == "insertion_in_child"
    assert grp_ins["chosen_support"] == {"x": 1, "mixed": 0, "n": 1}

    # Legacy trajectory (has_evidence_revision=False) -> count_semantics == "concepts-legacy"
    legacy = _build_node_contrastive_branch_support(
        "root",
        (r1, r2, r3),
        ("leaf_a", "int_b"),
        attesting_by_concept=attesting,
        reconstructed_node_ids=frozenset({"int_b", "root"}),
        has_evidence_revision=False,
    )
    assert legacy["count_semantics"] == "concepts-legacy"

    # Neutrality check: zero prescriptive / "overconfidence" wording
    dumped = json.dumps(res).lower()
    for forbidden in ("overconfiden", "defect", "suspicious", "wrong"):
        assert forbidden not in dumped


# ===========================================================================
# 4. Banked B04 & B06b Real-Family Audits and Benchmark Probe Integration
# ===========================================================================


@pytest.mark.skipif(
    not (B04_POLY_RUN.is_dir() and B04_BURM_RUN.is_dir() and B06B_POLY_RUN.is_dir()),
    reason="Banked B04/B06b run directories not present",
)
def test_banked_b04_b05_pins_unchanged_and_diagnostics_populated() -> None:
    poly_payload = WorkbenchPayload.model_validate_json(
        B04_POLY_PAYLOAD.read_text(encoding="utf-8")
    )
    burm_payload = WorkbenchPayload.model_validate_json(
        B04_BURM_PAYLOAD.read_text(encoding="utf-8")
    )

    poly_audit = audit_run_directory(B04_POLY_RUN, payload=poly_payload)
    assert poly_audit["evaluator_version"] == CRITIC_EVALUATOR_VERSION == "r07-critic-v1"
    assert poly_audit["diagnostics_version"] == CRITIC_DIAGNOSTICS_VERSION == "p1p5-v1"
    assert set(poly_audit["defect_counts_by_category"]) == set(REAL_RUN_DEFECT_CATEGORIES)
    assert poly_audit["defect_counts_by_category"]["uninspected_outgroup_citation"] == 1
    assert poly_audit["nodes"]["marquesic"]["defect_count"] >= 1
    assert "assembly_provenance" in poly_audit["diagnostics"]
    assert "contrastive_branch_support" in poly_audit["diagnostics"]

    burm_audit = audit_run_directory(B04_BURM_RUN, payload=burm_payload)
    assert burm_audit["evaluator_version"] == CRITIC_EVALUATOR_VERSION == "r07-critic-v1"
    assert burm_audit["diagnostics_version"] == CRITIC_DIAGNOSTICS_VERSION == "p1p5-v1"
    assert set(burm_audit["defect_counts_by_category"]) == set(REAL_RUN_DEFECT_CATEGORIES)
    assert burm_audit["defect_counts_by_category"]["uninspected_outgroup_citation"] == 27
    maruic_og = [
        d
        for d in burm_audit["nodes"]["maruic"]["defects"]
        if d["category"] == "uninspected_outgroup_citation"
    ]
    assert len(maruic_og) == 27
    for nid in burm_audit["nodes_audited"]:
        assert nid in burm_audit["diagnostics"]["assembly_provenance"]
        assert nid in burm_audit["diagnostics"]["contrastive_branch_support"]


@pytest.mark.skipif(
    not (B06B_POLY_RUN.is_dir() and B04_BURM_RUN.is_dir()),
    reason="Banked B06b/B04 run directories not present",
)
def test_banked_b06b_and_b04_evaluate_benchmark_run_read_only() -> None:
    # Read-only evaluation (write_artifacts=False) must NOT touch runs/!
    b06b = evaluate_benchmark_run(
        B06B_POLY_RUN,
        experiment_dir=B06B_POLY_EXP,
        stage="B06",
        family="polynesian",
        write_artifacts=False,
    )
    assert b06b["critic_audit"]["diagnostics_version"] == "p1p5-v1"
    assert b06b["tie_diagnostics"]["version"] == "ties-v1"
    assert b06b["segment_only_diagnostics"]["version"] == "task01-v1"
    assert b06b["segment_only_diagnostics"]["has_superscript_tones_in_gold"] is False

    # P1 join on B06b root must flag >= 11/16 root misses
    root_join = b06b["assembly_provenance_target_join"]["targets"]["proto_polynesian"]
    assert root_join["top_miss_count"] == 16
    assert root_join["categories"]["provenance_flagged_any"]["flagged_on_misses"] >= 11

    # P3 BeamPolicy regime included alongside single_winner_none and tied_beam_0_5
    regimes = b06b["counterfactual_tied_beam_replay"]["regimes"]
    assert {"single_winner_none", "tied_beam_0_5", "p3_norm_soft_res"} <= set(regimes)
    base_root = regimes["single_winner_none"]["targets"]["proto_polynesian"]
    p3_root = regimes["p3_norm_soft_res"]["targets"]["proto_polynesian"]
    assert p3_root["beam_exact_matches"] > base_root["beam_exact_matches"]
    assert p3_root["mean_beam_ned"] < base_root["mean_beam_ned"]
    assert p3_root["tie_diagnostics"]["version"] == "ties-v1"

    # [MED-1]: replayed committed nodes retain output_kind="committed" -> non-zero committed_* metrics!
    for rname in ("single_winner_none", "tied_beam_0_5", "p3_norm_soft_res"):
        rsum = regimes[rname]["raw_target_summary"]
        assert rsum["committed_node_concepts"] == 46
        assert rsum["committed_top_hits"] >= 30
        assert rsum["end_to_end_model_top_exact_rate"] > 0.6
        tsum = regimes[rname]["tie_diagnostics"]["raw_target_summary"]
        assert tsum["committed_node_concepts"] == 46
        assert tsum["committed_expected_top_exact_matches_under_ties"] >= 29.0
        assert tsum["conditional_committed_expected_top_exact_rate_under_ties"] > 0.6
    # [LOW-7]: p3 deltas included in node_deltas
    assert "p3_beam_candidates_changed_concepts" in b06b["counterfactual_tied_beam_replay"]["node_deltas"]["proto_polynesian"]
    # [LOW-2]: critic assembly_provenance resolves compact P* (or legacy csp-*) set_id for uncommitted patterns
    from cognate_reconstruction.alignment.short_ids import is_pattern_id

    root_patterns = b06b["critic_audit"]["diagnostics"]["assembly_provenance"]["proto_polynesian"]["uncommitted_patterns"]
    assert root_patterns and any(p["set_id"] and is_pattern_id(p["set_id"]) for p in root_patterns)

    # Banked B04 Burmish: superscript tones detected, segment-only headline surfaced, and validated committed_* non-zero!
    b04_burm = evaluate_benchmark_run(
        B04_BURM_RUN,
        experiment_dir=B04_BURM_EXP,
        stage="B04",
        family="burmish",
        write_artifacts=False,
    )
    assert b04_burm["segment_only_diagnostics"]["has_superscript_tones_in_gold"] is True
    pb_seg = b04_burm["segment_only_diagnostics"]["by_target"]["proto_burmish"]
    assert pb_seg["has_superscript_tones_in_gold"] is True
    assert pb_seg["segment_only_top_exact_matches"] == 3
    assert pb_seg["evaluated_concepts"] == 54
    assert "p3_norm_soft_res" in b04_burm["counterfactual_tied_beam_replay"]["regimes"]
    for rname in ("single_winner_none", "tied_beam_0_5", "p3_norm_soft_res"):
        b_reg = b04_burm["counterfactual_tied_beam_replay"]["regimes"][rname]
        assert b_reg["validated_target_summary"]["committed_node_concepts"] == 54
        assert b_reg["tie_diagnostics"]["validated_target_summary"]["committed_node_concepts"] == 54
        assert b_reg["segment_only_diagnostics"]["validated_target_summary"]["committed_node_concepts"] == 54


# ===========================================================================
# 5. Clean-Room Review Regression Tests ([HIGH-5], [HIGH-6], [MED-8], [MED-9], [LOW-5], [LOW-6])
# ===========================================================================


def test_forward_held_out_zero_leakage_overlap_rejection_and_boundary_only_form() -> None:
    """[HIGH-5] & [LOW-5]: zero held-out target leakage, overlap ValueError, boundary-only ('+',) safety."""
    hyp = ForwardBranchHypothesis(
        hypothesis_id="h_leak_guard",
        parent_node_id="r",
        child_node_id="d",
        rule_sources=("a > o", "k > x"),
    )

    # 1. Held-out split WITHOUT dev_* must NOT fall back to test targets!
    no_dev = evaluate_forward_split(
        hyp,
        split_name="held_out_test",
        concept_ids=("t1", "t2"),
        concept_to_etymon_id={"t1": "et1", "t2": "et2"},
        ancestor_forms={"t1": ("p", "a"), "t2": ("k", "a")},
        target_daughter_forms={"t1": ("p", "o"), "t2": ("x", "o")},
    )
    rs_no_dev = no_dev["rule_support"]
    assert rs_no_dev["dev_scope_available"] is False
    assert rs_no_dev["dev_targets_available"] is False
    assert rs_no_dev["dev_etymon_count"] == 0
    assert rs_no_dev["dev_exact_etymon_count"] is None
    assert rs_no_dev["loo"]["loo_supported_exact_etymon_count_majority_min3"] is None
    assert rs_no_dev["loo"]["loo_supported_exact_etymon_count_ge2hit"] is None
    assert all(r["dev_scope_etymon_count"] is None for r in rs_no_dev["rules"])
    assert all(r["dev_exact_hit_etymon_count"] is None for r in rs_no_dev["rules"])

    # 2. Held-out split WITH dev_ancestor_forms_for_complexity ONLY (no dev targets):
    #    reports dev_scope_etymon_count & eval_zero_dev_support_rule_ids, but keeps LOO None!
    scope_only = evaluate_forward_split(
        hyp,
        split_name="held_out_test",
        concept_ids=("t1", "t2"),
        concept_to_etymon_id={"t1": "et1", "t2": "et2"},
        ancestor_forms={"t1": ("p", "a"), "t2": ("k", "a")},
        target_daughter_forms={"t1": ("p", "o"), "t2": ("x", "o")},
        dev_ancestor_forms_for_complexity={"d1": ("m", "a")},
        dev_concept_to_etymon_id={"d1": "ed1"},
    )
    rs_scope = scope_only["rule_support"]
    assert rs_scope["dev_scope_available"] is True
    assert rs_scope["dev_targets_available"] is False
    assert rs_scope["rules"][0]["dev_scope_etymon_count"] == 1
    assert rs_scope["rules"][1]["dev_scope_etymon_count"] == 0
    assert rs_scope["eval_zero_dev_support_rule_ids"] == [rs_scope["rules"][1]["rule_id"]]
    assert rs_scope["loo"]["loo_supported_exact_etymon_count_majority_min3"] is None

    # 3. Empty dev_ancestor_forms={} must set dev_targets_available=False!
    empty_rs = compute_forward_rule_support(
        hyp,
        dev_ancestor_forms={},
        dev_target_daughter_forms={},
    )
    assert empty_rs["dev_targets_available"] is False
    assert empty_rs["loo"]["loo_supported_exact_etymon_count_majority_min3"] is None

    # 4. Concept overlap on held-out split raises ValueError
    with pytest.raises(ValueError, match="overlaps dev concept_ids"):
        evaluate_forward_split(
            hyp,
            split_name="held_out_test",
            concept_ids=("t1",),
            concept_to_etymon_id={"t1": "et1"},
            ancestor_forms={"t1": ("p", "a")},
            target_daughter_forms={"t1": ("p", "o")},
            dev_ancestor_forms_for_complexity={"t1": ("p", "a")},
            dev_target_daughter_forms={"t1": ("p", "o")},
            dev_concept_to_etymon_id={"t1": "et1"},
        )

    # 5. Etymon overlap across distinct concept IDs on held-out split raises ValueError
    with pytest.raises(ValueError, match="overlaps dev etymon IDs"):
        evaluate_forward_split(
            hyp,
            split_name="held_out_test",
            concept_ids=("t1",),
            concept_to_etymon_id={"t1": "SHARED_ETYM"},
            ancestor_forms={"t1": ("p", "a")},
            target_daughter_forms={"t1": ("p", "o")},
            dev_ancestor_forms_for_complexity={"d1": ("m", "a")},
            dev_target_daughter_forms={"d1": ("m", "o")},
            dev_concept_to_etymon_id={"d1": "SHARED_ETYM"},
        )

    # 6. [LOW-5] Boundary-only ancestor form ("+",) does not raise ValidationError!
    bnd_eval = evaluate_forward_split(
        hyp,
        split_name="dev_boundary_check",
        concept_ids=("d1", "d_bnd"),
        concept_to_etymon_id={"d1": "e1", "d_bnd": "e_bnd"},
        ancestor_forms={"d1": ("p", "a"), "d_bnd": ("+",)},
        target_daughter_forms={"d1": ("p", "o"), "d_bnd": ("p", "o")},
    )
    bnd_rec = next(r for r in bnd_eval["per_concept"] if r["concept_id"] == "d_bnd")
    assert bnd_rec["missing_output"] is True
    assert bnd_eval["rule_support"]["dev_etymon_count"] == 1


def test_contrastive_branch_support_three_child_unattested_vs_attested_deletion() -> None:
    """[MED-8]: 3-child clade distinguishes unattested-child None from attested phonological deletion."""
    # c1: only A and B attest c1 (C is unattested -> None in col 0 and col 1).
    # c2: all three A, B, C attest c2; C preserves 'p' in col 0 and genuinely deletes 'k' in col 1!
    r1 = ConceptAssemblyReport(
        concept_id="c1",
        alignment_id="a1",
        assembled_segments=("k", "a"),
        column_count=2,
        columns=(
            ColumnResolution(
                column_index=0,
                reflexes=("k", "k", None),
                set_id="csu-k1",
                proto_segment="k",
                resolved_by="set",
                unit_id="cog:E1",
                source_positions=(PieceSource(form_id="f1", cognate_set_id="E1", segment_indices=(0,)),),
            ),
            ColumnResolution(
                column_index=1,
                reflexes=("a", "a", None),
                set_id="csu-a1",
                proto_segment="a",
                resolved_by="set",
                unit_id="cog:E1",
                source_positions=(PieceSource(form_id="f1", cognate_set_id="E1", segment_indices=(1,)),),
            ),
        ),
    )
    r2 = ConceptAssemblyReport(
        concept_id="c2",
        alignment_id="a2",
        assembled_segments=("p", "k"),
        column_count=2,
        columns=(
            ColumnResolution(
                column_index=0,
                reflexes=("p", "p", "p"),
                set_id="csu-p2",
                proto_segment="p",
                resolved_by="set",
                unit_id="cog:E2",
                source_positions=(PieceSource(form_id="f2", cognate_set_id="E2", segment_indices=(0,)),),
            ),
            ColumnResolution(
                column_index=1,
                reflexes=("k", "k", None),
                set_id="csu-k2",
                proto_segment="k",
                resolved_by="set",
                unit_id="cog:E2",
                source_positions=(PieceSource(form_id="f2", cognate_set_id="E2", segment_indices=(1,)),),
            ),
        ),
    )

    res = _build_node_contrastive_branch_support(
        "proto",
        (r1, r2),
        ("A", "B", "C"),
        attesting_by_concept={"c1": {"A", "B"}, "c2": {"A", "B", "C"}},
        reconstructed_node_ids=frozenset({"proto"}),
        has_evidence_revision=True,
    )
    by_child = {c["child_node_id"]: c for c in res["children"]}

    # Child C: must NOT get a "deletion_in_child" row for unattested c1 ('a','a',None),
    # and for ('k','k',None) -> *k must only count attested E2 (x=1, n=1), NOT unattested E1!
    c_groups = by_child["C"]["groups"]
    assert all(g["chosen_proto_segment"] != "a" for g in c_groups)
    c_k_grp = next(g for g in c_groups if g["chosen_proto_segment"] == "k")
    assert c_k_grp["chosen_mapping_kind"] == "deletion_in_child"
    assert c_k_grp["chosen_support"] == {"x": 1, "mixed": 0, "n": 1}

    # Child A: for unattested-C group ('a','a',None) -> *a, C's unattested None must NOT
    # be injected as an "Ø" competitor!
    a_a_grp = next(g for g in by_child["A"]["groups"] if g["chosen_proto_segment"] == "a")
    assert a_a_grp["competitors"] == []

    # Meanwhile for attested-C deletion group ('k','k',None) in c2, C's attested deletion None
    # IS a valid "Ø" competitor on A, while unattested-C ('k','k',None) in c1 has NO "Ø" competitor!
    a_k_groups = [g for g in by_child["A"]["groups"] if g["chosen_proto_segment"] == "k"]
    assert len(a_k_groups) == 2
    comp_labels_by_k = sorted([c["proto_label"] for c in g["competitors"]] for g in a_k_groups)
    assert comp_labels_by_k == [[], ["Ø"]]


def test_segment_only_committed_vs_fallback_separation_and_full_beam_scoring() -> None:
    """[MED-9] & [LOW-6]: committed vs fallback separation + full-beam segment-only scoring."""
    # Concept where top is ("b","a","¹") (full NED=1/3, seg NED=1/2),
    # beam cand 2 is ("b","a","¹")? No: top ("b","a","²") (full NED=2/3),
    # cand 2 ("b","a","¹") (full NED=1/3 -> full beam_best!),
    # cand 3 ("p","a","⁵⁵") (full NED=1/3 tie -> NOT picked as full beam_best,
    #                        yet segment-only EXACT ("p","a") == ("p","a")!).
    binding = HistoricalFormBinding(
        node_id="proto_t",
        role=HistoricalFormRole.TARGET,
        source_variety_id="gold:t",
        forms=(
            LexicalForm(form_id="g:1", variety_id="proto_t", concept_id="c1", segments=("p", "a", "¹")),
        ),
    )
    d1 = ConceptCandidateDistribution(
        concept_id="c1",
        candidates=(
            _cand("c1_0", ("b", "a", "²"), 0.5, math.log(0.5)),
            _cand("c1_1", ("b", "a", "¹"), 0.3, math.log(0.3)),
            _cand("c1_2", ("p", "a", "⁵⁵"), 0.2, math.log(0.2)),
        ),
    )
    step = _make_step_from_distributions("proto_t", (d1,), beam_width=5)
    ev = _evaluate_target(binding, step)
    assert ev.concepts[0].beam_best_candidate_segments == ("b", "a", "¹")

    # With step supplied, full beam finds cand 3 ("p","a","⁵⁵") as segment-only beam exact!
    seg_full = summarize_target_segment_only(ev, step)
    assert seg_full["beam_evaluated_from_full_beam"] is True
    assert seg_full["segment_only_top_exact_matches"] == 0
    assert seg_full["segment_only_beam_exact_matches"] == 1
    assert seg_full["mean_segment_only_beam_ned"] == 0.0

    # Committed vs identity_fallback separation in summarize_segment_only_targets
    fake_fb = {
        **seg_full,
        "node_id": "fb_node",
        "segment_only_top_exact_matches": 1,
        "mean_segment_only_top_ned": 0.0,
    }
    agg = summarize_segment_only_targets(
        [seg_full, fake_fb], output_kinds=["committed", "identity_fallback"]
    )
    assert agg["planned_concepts"] == 2
    assert agg["segment_only_top_exact_matches"] == 1
    assert agg["committed_node_concepts"] == 1
    assert agg["committed_segment_only_top_exact_matches"] == 0
    assert agg["conditional_committed_segment_only_top_exact_rate"] == 0.0
    assert agg["fallback_node_concepts"] == 1
    assert agg["fallback_segment_only_top_exact_matches"] == 1


def test_stripped_last_preview_provenance_and_count_semantics(tmp_path: Path) -> None:
    """[HIGH-6]: stripped `last_preview` does not fabricate passthroughs, keeps units-v2 count_semantics, and is skipped by target join."""
    payload = WorkbenchPayload(
        newick="(A,B)R;",
        concepts=(ConceptMetadata(concept_id="c1", gloss="water"),),
        lexicons=(
            LanguageLexicon(
                variety_id="A",
                name="A",
                forms=(LexicalForm(form_id="A:c1", variety_id="A", concept_id="c1", segments=("p", "a")),),
            ),
            LanguageLexicon(
                variety_id="B",
                name="B",
                forms=(LexicalForm(form_id="B:c1", variety_id="B", concept_id="c1", segments=("p", "a")),),
            ),
        ),
        historical_form_bindings=(
            HistoricalFormBinding(
                node_id="R",
                role=HistoricalFormRole.TARGET,
                source_variety_id="gold:R",
                forms=(LexicalForm(form_id="R:c1", variety_id="R", concept_id="c1", segments=("p", "a")),),
            ),
        ),
    )

    # Synthetic incomplete run whose only evidence on R is a summary-stripped `test_proto_assembly` preview
    run_dir = tmp_path / "stripped_preview_run"
    run_dir.mkdir()
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "run_id": "r-stripped",
                "status": "interrupted",
                "attempted_node_ids": ["R"],
            }
        ),
        encoding="utf-8",
    )
    # Build minimal trajectory JSONL with an accepted SUMMARY-stripped test_proto_assembly preview
    from datetime import UTC, datetime

    from cognate_reconstruction.agent.schemas import (
        LLMMessage,
        LLMToolCall,
        MessageRole,
        NodeLexiconSummary,
        NodePromptPayload,
    )
    from cognate_reconstruction.agent.trajectory import AgentNodeMetrics, AgentTrajectory

    stripped_concept = ConceptAssemblyReport(
        concept_id="c1",
        alignment_id="aln-1",
        assembled_segments=("p", "a"),
        columns=(),  # Stripped by detail="summary"!
        column_count=2,
        unaccounted_column_count=0,
    )
    now = datetime(2026, 1, 1, tzinfo=UTC)
    sha = "0" * 64
    traj = AgentTrajectory(
        trajectory_id="traj-R",
        run_id="r-stripped",
        configuration_sha256=sha,
        node_id="R",
        provider_adapter="fake",
        instruction_sha256=sha,
        tool_schema_sha256=sha,
        payload_schema_sha256=sha,
        trajectory_schema_sha256=sha,
        initial_payload=NodePromptPayload(
            node_id="R",
            active_children=(
                NodeLexiconSummary(node_id="A", name="A", form_count=1, concept_count=1),
                NodeLexiconSummary(node_id="B", name="B", form_count=1, concept_count=1),
            ),
        ),
        tool_definitions=(),
        messages=(
            LLMMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=(
                    LLMToolCall(
                        call_id="call-1",
                        name="test_proto_assembly",
                        arguments={"residue_policy": "retain_from_witness"},
                    ),
                ),
            ),
            LLMMessage(
                role=MessageRole.TOOL,
                tool_call_id="call-1",
                name="test_proto_assembly",
                content=json.dumps(
                    {
                        "ok": True,
                        "result": {
                            "evidence_revision": "rev-units-v2-abc",
                            "residue_policy": "retain_from_witness",
                            "unaccounted_column_rate": 0.0,
                            "concepts": [stripped_concept.model_dump(mode="json")],
                        },
                    }
                ),
            ),
        ),
        completed=False,
        failure="turn limit reached",
        metrics=AgentNodeMetrics(
            started_at=now,
            finished_at=now,
            duration_seconds=0.0,
            turn_count=1,
            provider_attempts=1,
            retry_count=0,
            tool_call_count=1,
            inspection_tool_calls=0,
            sound_law_tests=0,
            cascade_tests=0,
            committed_rule_count=0,
            committed_anomaly_count=0,
            committed_without_inspection=False,
            identity_without_testing=False,
        ),
    )
    (run_dir / "trajectories.jsonl").write_text(
        traj.model_dump_json() + "\n", encoding="utf-8"
    )

    audit = audit_run_directory(run_dir, payload=payload)
    prov_r = audit["diagnostics"]["assembly_provenance"]["R"]
    assert prov_r["columns_stripped"] is True
    assert prov_r["single_clade_passthrough_concepts"] == 0
    assert prov_r["concept_ids"]["single_clade_passthrough"] == []

    # Evidence revision from last_preview preserves units-v2 count_semantics!
    cbs_r = audit["diagnostics"]["contrastive_branch_support"]["R"]
    assert cbs_r["count_semantics"] == COUNT_SEMANTICS_VERSION

    # Target join skips uncommitted / stripped targets cleanly
    eval_rep = evaluate_run(payload, json.loads((run_dir / "run_summary.json").read_text()), [traj])
    joined = join_assembly_provenance_with_targets(audit, eval_rep)
    assert "R" not in joined["targets"]
    assert "R" in joined["skipped_targets"]


# ===========================================================================
# 6. Round-2 Review Polish Regression Tests ([R2-HIGH-2], [R2-MED-3], [R2-MED-4])
# ===========================================================================


def test_r2_high2_full_corpus_etymon_map_and_implicit_etymon_overlap() -> None:
    """[R2-HIGH-2]: full-corpus `dev_concept_to_etymon_id` succeeds on disjoint dev forms; `None` still catches shared etymon & deduplicates dev etyma."""
    hyp = ForwardBranchHypothesis(
        hypothesis_id="h_r2_high2",
        parent_node_id="r",
        child_node_id="d",
        rule_sources=("a > o",),
    )
    full_etym_map = {
        "d1": "DEV_E1",
        "d2": "DEV_E1",  # shares DEV_E1 with d1
        "d3": "DEV_E2",
        "t1": "TEST_E1",
    }

    # (a) Passing full-corpus concept_to_etymon_id as dev_concept_to_etymon_id with
    #     disjoint dev_ancestor_forms & dev_target_daughter_forms must NOT raise!
    ok_eval = evaluate_forward_split(
        hyp,
        split_name="held_out_test",
        concept_ids=("t1",),
        concept_to_etymon_id=full_etym_map,
        ancestor_forms={"t1": ("k", "a")},
        target_daughter_forms={"t1": ("k", "o")},
        dev_ancestor_forms_for_complexity={
            "d1": ("p", "a"),
            "d2": ("p", "a", "m"),
            "d3": ("t", "a"),
        },
        dev_target_daughter_forms={
            "d1": ("p", "o"),
            "d2": ("p", "o", "m"),
            "d3": ("t", "o"),
        },
        dev_concept_to_etymon_id=full_etym_map,
    )
    assert ok_eval["rule_support"]["dev_targets_available"] is True
    assert ok_eval["rule_support"]["dev_etymon_count"] == 2  # DEV_E1 (deduped) + DEV_E2

    # (b) When dev_concept_to_etymon_id=None, dev etyma still slice from concept_to_etymon_id
    #     (no dev double-counting!)
    sliced_eval = evaluate_forward_split(
        hyp,
        split_name="held_out_test",
        concept_ids=("t1",),
        concept_to_etymon_id=full_etym_map,
        ancestor_forms={"t1": ("k", "a")},
        target_daughter_forms={"t1": ("k", "o")},
        dev_ancestor_forms_for_complexity={
            "d1": ("p", "a"),
            "d2": ("p", "a", "m"),
            "d3": ("t", "a"),
        },
        dev_target_daughter_forms={
            "d1": ("p", "o"),
            "d2": ("p", "o", "m"),
            "d3": ("t", "o"),
        },
        dev_concept_to_etymon_id=None,
    )
    assert sliced_eval["rule_support"]["dev_etymon_count"] == 2

    # (c) When dev_concept_to_etymon_id=None and concept_to_etymon_id shares LEAKED_ETYM
    #     between dev concept d1 and held-out concept t1, ValueError MUST be raised!
    leaky_map = {"d1": "LEAKED_ETYM", "t1": "LEAKED_ETYM"}
    with pytest.raises(ValueError, match="overlaps dev etymon IDs"):
        evaluate_forward_split(
            hyp,
            split_name="held_out_test",
            concept_ids=("t1",),
            concept_to_etymon_id=leaky_map,
            ancestor_forms={"t1": ("k", "a")},
            target_daughter_forms={"t1": ("k", "o")},
            dev_ancestor_forms_for_complexity={"d1": ("p", "a")},
            dev_target_daughter_forms={"d1": ("p", "o")},
            dev_concept_to_etymon_id=None,
        )


def test_r2_med3_forward_probe_uses_hypothesis_specific_dev_ancestors() -> None:
    """[R2-MED-3]: `forward_prediction_probe.run_study` passes hypothesis-specific dev ancestors (`inferred_r_G` for h2, `sister_b` for h7)."""
    from tools.forward_prediction_probe import run_study

    study = run_study()
    h2_rs = study["test_evaluations"]["h2_equivalent_ancestral_label"]["rule_support"]
    assert h2_rs["dev_targets_available"] is True
    g_rule = next(r for r in h2_rs["rules"] if r["rule_source"] == "ɢ > x")
    assert g_rule["dev_scope_etymon_count"] >= 2
    assert g_rule["dev_exact_hit_etymon_count"] == g_rule["dev_scope_etymon_count"]

    h7_rs = study["test_evaluations"]["h7_direct_sister_b_cascade"]["rule_support"]
    assert h7_rs["dev_targets_available"] is True
    h7_g_rule = next(r for r in h7_rs["rules"] if r["rule_source"] == "ɢ > x")
    assert h7_g_rule["dev_scope_etymon_count"] >= 2


def test_r2_med4_counterfactual_replay_preserves_live_fallback_status(tmp_path: Path) -> None:
    """[R2-MED-4]: `counterfactual_assembly_replay` preserves `identity_fallback` for live fallback nodes rather than turning them into `unknown_commitment`."""
    payload = WorkbenchPayload(
        newick="(A,B)R;",
        concepts=(ConceptMetadata(concept_id="c1", gloss="water"),),
        lexicons=(
            LanguageLexicon(
                variety_id="A",
                name="A",
                forms=(LexicalForm(form_id="A:c1", variety_id="A", concept_id="c1", segments=("p", "a")),),
            ),
            LanguageLexicon(
                variety_id="B",
                name="B",
                forms=(LexicalForm(form_id="B:c1", variety_id="B", concept_id="c1", segments=("p", "a")),),
            ),
        ),
        historical_form_bindings=(
            HistoricalFormBinding(
                node_id="R",
                role=HistoricalFormRole.TARGET,
                source_variety_id="gold:R",
                forms=(LexicalForm(form_id="R:c1", variety_id="R", concept_id="c1", segments=("p", "a")),),
            ),
        ),
    )

    # Create a live fallback step on R (failure_fallback=True) + node_failures entry in result.json
    fb_step = ReconstructionStep(
        parent_node_id="R",
        child_node_ids=("A", "B"),
        input_beams=(
            NodeBeamState(node_id="A", distributions=(), beam_width=5),
            NodeBeamState(node_id="B", distributions=(), beam_width=5),
        ),
        output_beam=NodeBeamState(
            node_id="R",
            distributions=(
                ConceptCandidateDistribution(
                    concept_id="c1",
                    candidates=(_cand("R:c1:0", ("p", "a"), 1.0, 0.0),),
                ),
            ),
            beam_width=5,
            source_child_ids=("A", "B"),
        ),
        diagnostics=ReconstructionDiagnostics(
            rule_count=0,
            rule_complexity_cost=0,
            rule_results_evaluated=0,
            successful_applications=0,
            target_absent=0,
            context_mismatches=0,
            anchor_mismatches=0,
            rule_coverage=0.0,
            anomaly_count=0,
            anomaly_rate=0.0,
            identity_reconstruction=True,
            failure_fallback=True,
        ),
    )
    run_dir = tmp_path / "fallback_replay_run"
    run_dir.mkdir()
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "run_id": "fb-run",
                "status": "completed",
                "node_failures": [
                    {
                        "node_id": "R",
                        "error_type": "AgentLoopLimitError",
                        "failure_kind": "model_protocol_failure",
                    }
                ],
                "snapshot": {
                    "root_node_id": "R",
                    "steps": [fb_step.model_dump(mode="json", exclude_computed_fields=True)],
                },
            }
        ),
        encoding="utf-8",
    )

    replay = counterfactual_assembly_replay(run_dir, payload)
    for rname in ("single_winner_none", "tied_beam_0_5", "p3_norm_soft_res"):
        rsum = replay["regimes"][rname]["raw_target_summary"]
        assert rsum["fallback_outputs"] == 1
        assert rsum["unknown_commitment_outputs"] == 0
        assert rsum["committed_outputs"] == 0


