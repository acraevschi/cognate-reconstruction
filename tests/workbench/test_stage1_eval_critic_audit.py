"""Stage 1 Wave 1C audit tests: evaluation, diagnostics, forward, critic, replay, multi-binding & ties-v1."""

from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction.agent.schemas import (
    CommitReconstructionArgs,
    CommittedReconstruction,
    CommittedSoundRule,
    LLMMessage,
    LLMToolCall,
    MessageRole,
    NodeLexiconSummary,
    NodePromptPayload,
)
from cognate_reconstruction.agent.trajectory import (
    AgentNodeMetrics,
    AgentTrajectory,
    TrajectoryDatasetBuilder,
)
from cognate_reconstruction.alignment.correspondence_sets import (
    unit_set_id,
    unit_set_id_map,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.units import evidence_map
from cognate_reconstruction.evaluation.critic import (
    CriticAssessment,
    CritiqueClaimRecord,
    CritiqueEvidenceBundle,
    CritiquePacket,
    CritiqueVerdict,
    DefectCategory,
    EvidenceChannel,
    ExpectedCritiqueGroundTruth,
    UncertaintyLabel,
    _collect_navigation_evidence,
    _outgroup_column_segment,
    _resolve_preview_args_chain,
    _text_cites_external_outgroup,
    audit_run_directory,
    filter_llm_assessment_with_deterministic_guard,
    resolve_audit_payload,
)
from cognate_reconstruction.evaluation.diagnostics import (
    annotated_units,
    token_diagnostics,
    with_unit_diagnostics,
)
from cognate_reconstruction.evaluation.forward import (
    ForwardBranchHypothesis,
    _update_form_segments,
    build_etymon_cluster_split,
    check_forward_cascade_invertibility,
    compare_forward_hypotheses,
    compute_corpus_contrast_equivalence,
    evaluate_forward_split,
    verify_no_target_leakage,
)
from cognate_reconstruction.evaluation.metrics import GAP, bcubed
from cognate_reconstruction.evaluation.run import (
    evaluate_run,
    evaluate_run_diagnostics,
)
from cognate_reconstruction.evaluation.targets import (
    evaluate_concept_tie_diagnostics,
)
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.rules.parser import parse_rule
from cognate_reconstruction.schemas.rules import ReconstructionRule
from cognate_reconstruction.schemas.beam import (
    CandidateDerivation,
    ConceptCandidateDistribution,
    NodeBeamState,
    ReconstructionCandidate,
)
from cognate_reconstruction.schemas.evidence import EvidencePiece, FormAnalysis
from cognate_reconstruction.schemas.historical import (
    GoldEvidenceKind,
    HistoricalFormBinding,
    HistoricalFormRole,
    TargetValidity,
)
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.inventory import (
    ColumnResolution,
    CommitProtoInventoryArgs,
    CommittedProtoInventory,
    ConceptAssemblyReport,
    CorrespondenceCommitment,
    ProtoInventorySpec,
    ResidueDisposition,
    ResiduePolicy,
    SpanDisposition,
    tolerant_legacy_deserialization,
)
from cognate_reconstruction.schemas.lexicon import (
    CognateMembership,
    CognateMembershipInterpretation,
    CognateMembershipProvenance,
    CognateMembershipScope,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.traversal import (
    ReconstructionDiagnostics,
    ReconstructionStep,
)
from cognate_reconstruction.traversal import (
    CheckpointStore,
    ProtoInventoryAssembler,
    RuleBasedReconstructor,
)
from cognate_reconstruction.traversal.beam import (
    BeamPolicy,
    beam_to_lexicon,
    make_leaf_beam,
)
from tools.real_family_benchmark_probe import (
    DETERMINISTIC_CEILINGS_TONES_INTACT,
    P3_CLADISTIC_TIE_BEAM_POLICY,
    _legacy_peripheral_span_id,
    _rebind_residue_dispositions,
    _rebind_span_dispositions,
    _replay_node_overlays,
    counterfactual_assembly_replay,
)


def _locate_banked_experiment(name: str) -> Path | None:
    """Locate a read-only banked experiment directory in the workspace or main worktree."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "runs" / "experiments" / name,
        Path("/Users/acraev/Work/cognate-reconstruction/runs/experiments") / name,
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _whole_membership(cog_id: str, interp: CognateMembershipInterpretation = CognateMembershipInterpretation.ASSERTED) -> CognateMembership:
    return CognateMembership(
        membership_id=f"m:{cog_id}",
        cognate_set_id=cog_id,
        scope=CognateMembershipScope.WHOLE_FORM,
        interpretation=interp,
        segment_indices=(),
        provenance=CognateMembershipProvenance(
            source_table="CognateTable",
            source_row=1,
            source_cognateset_id=cog_id,
        ),
    )


def _make_trajectory(
    *,
    trajectory_id: str,
    run_id: str,
    node_id: str,
    completed: bool,
    messages: tuple[LLMMessage, ...] = (),
    committed_reconstruction: Any = None,
    reconstruction_step: ReconstructionStep | None = None,
    failure: str | None = None,
    child_ids: tuple[str, ...] = ("a", "b"),
) -> AgentTrajectory:
    now = datetime.now(UTC)
    if completed and committed_reconstruction is None:
        committed_reconstruction = CommittedReconstruction(
            request=CommitReconstructionArgs(
                node_id=node_id,
                rules=(),
                anomalies=(),
                summary="fixture",
            ),
            parsed_rules=(),
        )
    return AgentTrajectory(
        trajectory_id=trajectory_id,
        run_id=run_id,
        configuration_sha256="cfg",
        node_id=node_id,
        provider_adapter="fake",
        model_id="fake",
        instruction_sha256="inst",
        tool_schema_sha256="tool",
        payload_schema_sha256="pay",
        trajectory_schema_sha256="traj",
        initial_payload=NodePromptPayload(
            node_id=node_id,
            active_children=tuple(
                NodeLexiconSummary(node_id=cid, name=cid, form_count=1, concept_count=1)
                for cid in child_ids
            ),
        ),
        tool_definitions=(),
        messages=messages,
        metrics=AgentNodeMetrics(
            started_at=now,
            finished_at=now,
            duration_seconds=0.0,
            turn_count=1,
            provider_attempts=1,
            retry_count=0,
            tool_call_count=len(messages),
            inspection_tool_calls=1,
            sound_law_tests=0,
            cascade_tests=0,
            committed_rule_count=0,
            committed_anomaly_count=0,
            committed_without_inspection=False,
            identity_without_testing=False,
        ),
        committed_reconstruction=committed_reconstruction,
        reconstruction_step=reconstruction_step,
        completed=completed,
        failure=failure,
    )


def _make_diagnostics(**overrides: Any) -> ReconstructionDiagnostics:
    base: dict[str, Any] = {
        "rule_count": 0,
        "rule_complexity_cost": 0,
        "rule_results_evaluated": 0,
        "successful_applications": 0,
        "target_absent": 0,
        "context_mismatches": 0,
        "anchor_mismatches": 0,
        "rule_coverage": 0.0,
        "anomaly_count": 0,
        "anomaly_rate": 0.0,
        "identity_reconstruction": False,
    }
    base.update(overrides)
    return ReconstructionDiagnostics(**base)


def _cand(
    cid: str,
    segments: tuple[str, ...],
    probability: float,
    log_score: float,
    *,
    analysis: FormAnalysis | None = None,
) -> ReconstructionCandidate:
    return ReconstructionCandidate(
        candidate_id=cid,
        segments=segments,
        probability=probability,
        log_score=log_score,
        analysis=analysis,
        derivations=(
            CandidateDerivation(
                derivation_id=f"d:{cid}",
                child_candidate_ids=(),
                analysis=analysis,
                note="fixture",
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 1. metrics.py & diagnostics.py
# ---------------------------------------------------------------------------


def test_metrics_gap_sentinel_does_not_collide_with_hyphen_boundary() -> None:
    assert GAP == "\0"
    assert GAP != "-"

    # Literal '-' aligns to '-' in column 1 and to a gap (None) in column 3.
    # With the old GAP='-', both became ('-', '-'), spuriously yielding F1=1.0.
    scores = bcubed(("a", "-", "b", "-"), ("a", "-", "b"))
    assert scores.precision < 1.0
    assert scores.f1 < 1.0

    # Identical forms containing literal '-' still score 1.0.
    exact = bcubed(("a", "-", "b"), ("a", "-", "b"))
    assert exact.f1 == pytest.approx(1.0)


def test_annotated_units_supports_whole_form_and_cognate_set_id() -> None:
    whole_form = LexicalForm(
        form_id="ds:L-1-1",
        variety_id="ds:L",
        concept_id="1",
        segments=("p", "a", "t", "a"),
        cognate_set_id="cog42",
        cognate_memberships=(_whole_membership("cog42"),),
    )
    assert annotated_units(whole_form) == [("cog42", ("p", "a", "t", "a"))]

    # Whole-form shorthand via cognate_set_id alone (no cognate_memberships).
    shorthand_form = LexicalForm(
        form_id="ds:L-2-1",
        variety_id="ds:L",
        concept_id="2",
        segments=("k", "a", "+", "u"),
        cognate_set_id="cog99",
    )
    assert annotated_units(shorthand_form) == [("cog99", ("k", "a", "u"))]

    # Multiple whole-form alternative analyses must still be refused as ambiguous.
    ambig_form = LexicalForm(
        form_id="ds:L-3-1",
        variety_id="ds:L",
        concept_id="3",
        segments=("p", "a"),
        cognate_memberships=(
            _whole_membership("cog1", CognateMembershipInterpretation.ALTERNATIVE_ANALYSIS),
            _whole_membership("cog2", CognateMembershipInterpretation.ALTERNATIVE_ANALYSIS),
        ),
    )
    assert annotated_units(ambig_form) is None

    # End-to-end with_unit_diagnostics scores WHOLE_FORM gold targets cleanly.
    pred_analysis = FormAnalysis(
        claim="approved_assembly",
        pieces=(
            EvidencePiece(
                unit_id="cog:cog42",
                kind="cognate",
                cognate_set_id="cog42",
                segment_indices=(0, 1, 2, 3),
            ),
        ),
    )
    pred_cand = _cand("p1", ("p", "a", "t", "a"), 1.0, 0.0, analysis=pred_analysis)
    base_diag = token_diagnostics(pred_cand.segments, (whole_form.segments,))
    unit_diag = with_unit_diagnostics(base_diag, pred_cand, (whole_form,))
    assert unit_diag.morphology_status == "explicit_cognate_units"
    assert unit_diag.cognate_unit_exact is True


# ---------------------------------------------------------------------------
# 2. forward.py
# ---------------------------------------------------------------------------


def test_forward_contrast_equivalence_penalizes_missing_predictions_and_avoids_gap_collision() -> None:
    ref = {
        "c1": ("p", "a"),
        "c2": ("t", "i"),
        "c3": ("k", "u"),
        "c4": ("m", "a"),
    }
    inf = {
        "c1": ("b", "e"),
        "c2": None,
        "c3": None,
        "c4": None,
    }
    res = compute_corpus_contrast_equivalence(inf, ref, ("c1", "c2", "c3", "c4"))
    assert res["evaluated_concept_count"] == 4
    assert res["missing_prediction_count"] == 3
    assert res["is_bijective_relabelling"] is False
    assert res["corpus_bcubed_f1"] < 1.0
    assert res["corpus_bcubed_precision"] < 1.0
    assert res["raw_exact_count"] == 0
    assert res["mean_ned"] == pytest.approx(1.0)

    # Skipping only when ref is None still works cleanly.
    res_skip_ref = compute_corpus_contrast_equivalence(
        {"c1": ("b", "e"), "c2": None},
        {"c1": ("p", "a"), "c2": None},
        ("c1", "c2"),
    )
    assert res_skip_ref["evaluated_concept_count"] == 1
    assert res_skip_ref["missing_prediction_count"] == 0
    assert res_skip_ref["is_bijective_relabelling"] is True

    # Literal '-' boundary tokens never collide with alignment gaps.
    res_hyphen = compute_corpus_contrast_equivalence(
        {"c1": ("-", "-")},
        {"c1": ("-",)},
        ("c1",),
    )
    assert res_hyphen["is_bijective_relabelling"] is False
    assert res_hyphen["corpus_bcubed_precision"] < 1.0
    assert "Ø" in res_hyphen["symbol_correspondence_map"].get("-", {})


def test_forward_split_name_exact_dev_matching() -> None:
    hyp = ForwardBranchHypothesis(
        hypothesis_id="h1",
        parent_node_id="r",
        child_node_id="a",
        rule_sources=("p > f",),
    )
    res_held_out = evaluate_forward_split(
        hyp,
        split_name="held_out_deviations",
        concept_ids=("c1",),
        concept_to_etymon_id={"c1": "e1"},
        ancestor_forms={"c1": ("p", "a")},
        target_daughter_forms={"c1": ("f", "a")},
    )
    assert res_held_out["residual_autopsy"]["evidence_channel"] == "offline_held_out_scorer_only"
    assert res_held_out["rule_support"]["dev_scope_available"] is False
    assert res_held_out["rule_support"]["dev_targets_available"] is False

    res_dev = evaluate_forward_split(
        hyp,
        split_name="development",
        concept_ids=("c1",),
        concept_to_etymon_id={"c1": "e1"},
        ancestor_forms={"c1": ("p", "a")},
        target_daughter_forms={"c1": ("f", "a")},
    )
    assert res_dev["residual_autopsy"]["evidence_channel"] == "development_fitting"
    assert res_dev["rule_support"]["dev_scope_available"] is True


def test_verify_no_target_leakage_matches_cldf_form_ids() -> None:
    masked_payload = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="hillburmish:Burmese",
                name="Burmese",
                forms=(
                    LexicalForm(
                        form_id="hillburmish:Burmese-100-1",
                        variety_id="hillburmish:Burmese",
                        concept_id="100",
                        segments=("p", "a"),
                    ),
                ),
            ),
            LanguageLexicon(
                variety_id="hillburmish:Achang",
                name="Achang",
                forms=(
                    LexicalForm(
                        form_id="hillburmish:Achang-100-1",
                        variety_id="hillburmish:Achang",
                        concept_id="100",
                        segments=("p", "a"),
                    ),
                ),
            ),
        ),
        newick="(hillburmish:Burmese,hillburmish:Achang)burmic;",
    )
    clean_audit = verify_no_target_leakage(
        masked_payload,
        target_daughter_id="hillburmish:Burmese",
        withheld_forms={"200": ("t", "i")},
        tool_exchanges=[{"result": {"node_id": "hillburmish:Burmese", "concept_id": "200", "form_id": "missing:hillburmish:Burmese"}}],
    )
    assert clean_audit["ok"] is True

    leaked_audit = verify_no_target_leakage(
        masked_payload,
        target_daughter_id="hillburmish:Burmese",
        withheld_forms={"200": ("t", "i")},
        tool_exchanges=[{"result": {"note": "saw hillburmish:Burmese-200-1 in cache"}}],
    )
    assert leaked_audit["ok"] is False
    assert "hillburmish:Burmese-200-1" in leaked_audit["leaked_form_ids"]


def test_build_etymon_cluster_split_inspects_form_analysis_pieces() -> None:
    f_dev = LexicalForm(
        form_id="a:c1",
        variety_id="a",
        concept_id="c1",
        segments=("p", "a"),
        analysis=FormAnalysis(
            claim="source",
            pieces=(
                EvidencePiece(
                    unit_id="cog:shared_root",
                    kind="cognate",
                    cognate_set_id="shared_root",
                    segment_indices=(0, 1),
                ),
            ),
        ),
    )
    f_test = LexicalForm(
        form_id="a:c2",
        variety_id="a",
        concept_id="c2",
        segments=("p", "a", "k"),
        analysis=FormAnalysis(
            claim="source",
            pieces=(
                EvidencePiece(
                    unit_id="cog:shared_root",
                    kind="cognate",
                    cognate_set_id="shared_root",
                    segment_indices=(0, 1, 2),
                ),
            ),
        ),
    )
    payload = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(variety_id="a", name="a", forms=(f_dev, f_test)),
            LanguageLexicon(
                variety_id="b",
                name="b",
                forms=(LexicalForm(form_id="b:c1", variety_id="b", concept_id="c1", segments=("p", "a")),),
            ),
        ),
        newick="(a,b)r;",
    )
    with pytest.raises(ValueError, match="shared_root"):
        build_etymon_cluster_split(
            {"c1": "e1", "c2": "e2"},
            held_out_etymon_ids=("e2",),
            payload=payload,
        )


def test_compare_forward_hypotheses_excludes_underdetermined_from_validated_lists() -> None:
    h_before = ForwardBranchHypothesis(
        hypothesis_id="before",
        parent_node_id="r",
        child_node_id="a",
        rule_sources=(),
    )
    h_after = ForwardBranchHypothesis(
        hypothesis_id="after",
        parent_node_id="r",
        child_node_id="a",
        rule_sources=("p > f",),
    )
    kwargs = dict(
        split_name="held_out_test",
        concept_ids=("c_val", "c_und"),
        concept_to_etymon_id={"c_val": "e1", "c_und": "e2"},
        ancestor_forms={"c_val": ("t", "a"), "c_und": ("p", "a")},
        target_daughter_forms={"c_val": ("t", "a"), "c_und": ("f", "a")},
        underdetermined_concept_ids=("c_und",),
    )
    ev_before = evaluate_forward_split(h_before, **kwargs)
    ev_after = evaluate_forward_split(h_after, **kwargs)
    diff = compare_forward_hypotheses(ev_before, ev_after)

    assert diff["delta_validated_exact_count"] == 0
    assert diff["repaired_concept_ids"] == []
    assert diff["newly_broken_concept_ids"] == []
    assert diff["underdetermined_repaired_concept_ids"] == ["c_und"]


def test_check_forward_cascade_invertibility_guards_empty_forms_and_update_form_segments_validates() -> None:
    res = check_forward_cascade_invertibility(
        ("p > f",),
        parent_forms={"c1": ("p", "a"), "c_empty": ()},
        child_forms={"c1": ("f", "a"), "c_empty": ()},
    )
    assert res["invertible"] is True
    assert res["empty_form_concept_ids"] == ["c_empty"]

    res_mismatch = check_forward_cascade_invertibility(
        ("p > f",),
        parent_forms={"c1": ()},
        child_forms={"c1": ("f", "a")},
    )
    assert res_mismatch["invertible"] is False

    # _update_form_segments clears stale FormAnalysis instead of leaving invalid indices
    analyzed = LexicalForm(
        form_id="r:c1",
        variety_id="r",
        concept_id="c1",
        segments=("p", "a", "k"),
        analysis=FormAnalysis(
            claim="source",
            pieces=(
                EvidencePiece(unit_id="cog:u1", kind="cognate", cognate_set_id="u1", segment_indices=(0, 1, 2)),
            ),
        ),
    )
    updated = _update_form_segments(analyzed, ("p", "a"))
    assert updated.segments == ("p", "a")
    assert updated.analysis is None
    with pytest.raises(ValueError, match="empty segments"):
        _update_form_segments(analyzed, ())


# ---------------------------------------------------------------------------
# 3. critic.py
# ---------------------------------------------------------------------------


def test_critic_outgroup_column_segment_alignment_and_literal_hyphen() -> None:
    # Literal '-' is a boundary token, NOT a gap None.
    assert _outgroup_column_segment({"segment": "-"}, (0,)) == "-"
    assert _outgroup_column_segment({"aligned_segments": ("p", "-", "a")}, (1,)) == "-"
    assert _outgroup_column_segment({"aligned_segments": ("p", "Ø", "a")}, (1,)) is None

    # Unaligned segments must NOT be blindly indexed by aligned column index without reference alignment.
    assert _outgroup_column_segment({"segments": ("a", "l", "e")}, (0,)) is None

    # With reference_segments=("ʔ", "a", "l", "e"), aligning ("a", "l", "e") maps col 0 -> None (not "a"!).
    assert (
        _outgroup_column_segment(
            {"segments": ("a", "l", "e")},
            (0,),
            reference_segments=("ʔ", "a", "l", "e"),
        )
        is None
    )
    assert (
        _outgroup_column_segment(
            {"segments": ("a", "l", "e")},
            (1,),
            reference_segments=("ʔ", "a", "l", "e"),
        )
        == "a"
    )


def test_critic_outgroup_regex_ignores_negations_and_english_word_collisions() -> None:
    ext = frozenset({"c", "d", "old", "proxy:old", "walworthpolynesian:Tongan"})
    own = frozenset({"a", "b"})

    assert _text_cites_external_outgroup(
        "No external witnesses available for this correspondence.",
        external_node_ids=ext,
        own_clade_node_ids=own,
    ) == (False, ())
    assert _text_cites_external_outgroup(
        "Outgroups c and d are absent in this concept.",
        external_node_ids=ext,
        own_clade_node_ids=own,
    ) == (False, ())
    assert _text_cites_external_outgroup(
        "Retains the old phonological cluster from the stem.",
        external_node_ids=ext,
        own_clade_node_ids=own,
    ) == (False, ())

    # Genuine positive citations still fire.
    cites_og, named = _text_cites_external_outgroup(
        "No external witnesses available for c2; however Tongan confirms *p here.",
        external_node_ids=ext,
        own_clade_node_ids=own,
    )
    assert cites_og is True
    assert "walworthpolynesian:Tongan" in named

    cites_old, named_old = _text_cites_external_outgroup(
        "Outgroup old attests *p directly.",
        external_node_ids=ext,
        own_clade_node_ids=own,
    )
    assert cites_old is True
    assert "old" in named_old


def test_critic_polarize_scoped_to_actual_csu_set() -> None:
    traj = _make_trajectory(
        trajectory_id="t1",
        run_id="r1",
        node_id="n1",
        completed=True,
        messages=(
            LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="call_pol",
                        name="polarize",
                        arguments={"set_id": "csu-target-only", "correspondence": ["p", "f"]},
                    ),
                ),
            ),
            LLMMessage(
                role=MessageRole.TOOL,
                tool_call_id="call_pol",
                name="polarize",
                content=json.dumps(
                    {
                        "ok": True,
                        "result": {
                            "set_id": "csu-target-only",
                            "correspondence": ["p", "f"],
                            "nodes": [{"node_id": "og1", "relation": "outgroup", "columns_covered": 1}],
                            "witnesses": [{"node_id": "og1", "concept_id": "c1"}],
                            "matched_concept_ids": ["c1"],
                        },
                    }
                ),
            ),
        ),
    )
    (
        _seen,
        polarized_set_ids,
        polarized_correspondences,
        *_rest,
    ) = _collect_navigation_evidence(traj, frozenset({"og1"}))
    assert "csu-target-only" in polarized_set_ids
    # Scoped polarize(set_id='csu-...') must NOT populate unscoped polarized_correspondences!
    assert ("p", "f") not in polarized_correspondences


def test_critic_guard_fixes_contradictory_verdict_and_dynamic_column_width() -> None:
    packet = CritiquePacket(
        packet_id="pkt1",
        blind_code="B1",
        split="held_out_evaluation",
        pair_id="pair1",
        pair_role="legitimate_paired_control",
        evidence_channel=EvidenceChannel.INFERENCE_AVAILABLE_DAUGHTER_FITTING,
        origin_artifact="fixture",
        claim=CritiqueClaimRecord(
            claim_id="cl1",
            node_id="n1",
            target_concept_id="c1",
            unit_id="cog:u1",
            set_ids=("csu-1",),
            validation_call_id="call1",
            column_indices=(0,),
            reflexes=("p", "p"),
            proto_segment="p",
            confidence=1.0,
            rationale="Unanimous retention.",
        ),
        evidence=CritiqueEvidenceBundle(
            newick="((a,b)n1,c)r;",
            active_child_ids=("a", "b"),
            active_child_forms={
                "a:c1": {"segments": ["p", "a", "t", "a", "k", "u", "m", "i"]},
                "b:c1": {"segments": ["p", "a", "t", "a", "k", "u", "m", "i"]},
            },
            trajectory_navigation_summary={"inspected_call_ids": ["call1"]},
        ),
        ground_truth=ExpectedCritiqueGroundTruth(
            is_defective=False,
            expected_verdict=CritiqueVerdict.LEGITIMATE_NO_OBJECTION,
            expected_defect_category=DefectCategory.NONE,
            expected_uncertainty_label=UncertaintyLabel.NO_DEFECT,
            independent_derivation_note="fixture",
        ),
    )
    contradictory = CriticAssessment(
        packet_id="pkt1",
        evidence_channel=EvidenceChannel.INFERENCE_AVAILABLE_DAUGHTER_FITTING,
        verdict=CritiqueVerdict.DEFECT_FOUND,
        defect_category=DefectCategory.NONE,
        cited_source_ids=("a:c1",),
        cited_call_ids=("call1",),
        cited_set_ids=("csu-1",),
        cited_column_indices=(0, 6, 99),
        observed_discrepancy="none",
        potential_consequence="none",
        uncertainty_label=UncertaintyLabel.EXACT_MECHANICAL,
        discriminating_check_or_falsifier="none",
    )
    guarded = filter_llm_assessment_with_deterministic_guard(contradictory, packet)
    # Contradictory (DEFECT_FOUND, NONE) normalized cleanly
    assert guarded.verdict is CritiqueVerdict.LEGITIMATE_NO_OBJECTION
    assert guarded.defect_category is DefectCategory.NONE
    assert guarded.uncertainty_label is UncertaintyLabel.NO_DEFECT
    # Dynamic width 8 accepts column 6 and filters 99 (old code hardcoded {0..4}!)
    assert guarded.cited_column_indices == (0, 6)

    # Narrow form (width 2): column 4 must be rejected!
    narrow_packet = packet.model_copy(
        update={
            "evidence": packet.evidence.model_copy(
                update={
                    "active_child_forms": {
                        "a:c1": {"segments": ["p", "a"]},
                        "b:c1": {"segments": ["p", "a"]},
                    }
                }
            )
        }
    )
    narrow_raw = contradictory.model_copy(
        update={
            "verdict": CritiqueVerdict.LEGITIMATE_NO_OBJECTION,
            "defect_category": DefectCategory.UNINSPECTED_OUTGROUP_CITATION,
            "cited_column_indices": (0, 1, 4),
        }
    )
    narrow_guarded = filter_llm_assessment_with_deterministic_guard(narrow_raw, narrow_packet)
    assert narrow_guarded.defect_category is DefectCategory.NONE
    assert narrow_guarded.cited_column_indices == (0, 1)


def test_critic_preview_chain_inherits_base_hypothesis_and_preserves_p4a_shared_claims(tmp_path: Path) -> None:
    accepted = [
        {
            "call_id": "c_prev1",
            "name": "test_proto_assembly",
            "ok": True,
            "arguments": {
                "segmentation_overlay_id": "seg-1",
                "alignment_overlay_id": "aln-1",
                "residue_policy": "retain_from_witness",
                "residue_witness_child_id": "a",
                "shared_claims": [
                    {
                        "pattern_id": "csp-1",
                        "proto_segment": "p",
                        "confidence": 0.9,
                        "rationale": "Outgroup c confirms *p.",
                    }
                ],
                "choices": [
                    {
                        "set_id": "csu-keep",
                        "proto_segment": "a",
                        "confidence": 1.0,
                        "rationale": "Identity.",
                    }
                ],
            },
            "result": {"hypothesis_id": "hyp-1"},
        },
        {
            "call_id": "c_prev2",
            "name": "test_proto_assembly",
            "ok": True,
            "arguments": {
                "base_hypothesis_id": "hyp-1",
                "choices": [
                    {
                        "set_id": "csu-added",
                        "proto_segment": "t",
                        "confidence": 0.8,
                        "rationale": "Local addition.",
                    }
                ],
            },
            "result": {"hypothesis_id": "hyp-2"},
        },
    ]
    resolved = _resolve_preview_args_chain(accepted[-1], accepted)
    assert resolved["segmentation_overlay_id"] == "seg-1"
    assert resolved["alignment_overlay_id"] == "aln-1"
    assert resolved["residue_policy"] == "retain_from_witness"
    assert len(resolved["shared_claims"]) == 1
    assert resolved["shared_claims"][0]["pattern_id"] == "csp-1"
    assert {c["set_id"] for c in resolved["choices"]} == {"csu-keep", "csu-added"}

    # Stalled node with auto-expanded P4a shared_claim citing uninspected outgroup 'c' must be audited!
    payload = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="a",
                name="a",
                forms=(LexicalForm(form_id="a:c1", variety_id="a", concept_id="c1", segments=("p", "a")),),
            ),
            LanguageLexicon(
                variety_id="b",
                name="b",
                forms=(LexicalForm(form_id="b:c1", variety_id="b", concept_id="c1", segments=("f", "a")),),
            ),
            LanguageLexicon(
                variety_id="c",
                name="c",
                forms=(LexicalForm(form_id="c:c1", variety_id="c", concept_id="c1", segments=("p", "a")),),
            ),
        ),
        newick="((a,b)ab,c)root;",
    )
    stalled_traj = _make_trajectory(
        trajectory_id="t_stall",
        run_id="r_stall",
        node_id="ab",
        completed=False,
        failure="AgentLoopLimitError",
        messages=(
            LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="c_prev1",
                        name="test_proto_assembly",
                        arguments={
                            "residue_policy": "retain_from_witness",
                            "residue_witness_child_id": "a",
                            "shared_claims": [
                                {
                                    "pattern_id": "csp-unexpanded",
                                    "proto_segment": "p",
                                    "confidence": 0.9,
                                    "rationale": "Outgroup c confirms *p.",
                                }
                            ],
                        },
                    ),
                ),
            ),
            LLMMessage(
                role=MessageRole.TOOL,
                tool_call_id="c_prev1",
                name="test_proto_assembly",
                content=json.dumps({"ok": True, "result": {"hypothesis_id": "hyp-1", "residue_policy": "retain_from_witness"}}),
            ),
            LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="c_prev2",
                        name="test_proto_assembly",
                        arguments={"base_hypothesis_id": "hyp-1", "choices": []},
                    ),
                ),
            ),
            LLMMessage(
                role=MessageRole.TOOL,
                tool_call_id="c_prev2",
                name="test_proto_assembly",
                content=json.dumps({"ok": True, "result": {"hypothesis_id": "hyp-2", "residue_policy": "retain_from_witness"}}),
            ),
        ),
    )
    run_dir = tmp_path / "stalled_run"
    run_dir.mkdir()
    (run_dir / "trajectories.jsonl").write_text(stalled_traj.model_dump_json() + "\n", encoding="utf-8")
    (run_dir / "run_summary.json").write_text(
        json.dumps({"run_id": "r_stall", "status": "interrupted"}), encoding="utf-8"
    )
    audit = audit_run_directory(run_dir, payload=payload)
    assert audit["nodes"]["ab"]["inventory_source"] == "last_preview"
    assert audit["defect_counts_by_category"]["uninspected_outgroup_citation"] == 1


def test_critic_rules_commit_skips_unit_provenance_loss_and_conditioned_claim_map(tmp_path: Path) -> None:
    payload = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="a",
                name="a",
                forms=(
                    LexicalForm(
                        form_id="a:c1",
                        variety_id="a",
                        concept_id="c1",
                        segments=("f", "a"),
                        cognate_set_id="cog1",
                        cognate_memberships=(_whole_membership("cog1"),),
                    ),
                ),
            ),
            LanguageLexicon(
                variety_id="b",
                name="b",
                forms=(
                    LexicalForm(
                        form_id="b:c1",
                        variety_id="b",
                        concept_id="c1",
                        segments=("p", "a"),
                        cognate_set_id="cog1",
                        cognate_memberships=(_whole_membership("cog1"),),
                    ),
                ),
            ),
        ),
        newick="(a,b)root;",
    )
    ds = ingest_payload(payload)
    rule_rec = RuleBasedReconstructor()
    child_beams = tuple(make_leaf_beam(lex, beam_width=5) for lex in ds.lexicons)
    parsed = (ReconstructionRule(rule=parse_rule("f > p"), source_child_ids=("a",), confidence=0.9),)
    step = rule_rec.reconstruct("root", child_beams, rules=parsed)
    committed_rules = CommittedReconstruction(
        request=CommitReconstructionArgs(
            node_id="root",
            rules=(
                CommittedSoundRule(
                    rule_id="r1",
                    dsl="f > p",
                    source_child_ids=("a",),
                    confidence=0.9,
                    rationale="Lenition.",
                ),
            ),
            anomalies=(),
            summary="Rules commit.",
        ),
        parsed_rules=parsed,
    )
    traj = _make_trajectory(
        trajectory_id="tr_rules",
        run_id="r_rules",
        node_id="root",
        completed=True,
        committed_reconstruction=committed_rules,
        reconstruction_step=step,
    )
    run_dir = tmp_path / "rules_run"
    run_dir.mkdir()
    (run_dir / "trajectories.jsonl").write_text(
        traj.model_dump_json(exclude_computed_fields=True) + "\n", encoding="utf-8"
    )
    (run_dir / "run_summary.json").write_text(
        json.dumps({"run_id": "r_rules", "status": "completed"}), encoding="utf-8"
    )
    audit = audit_run_directory(run_dir, payload=payload)
    assert audit["nodes"]["root"]["inventory_source"] == "rules_commit"
    # Rule firing strips FormAnalysis on RuleBasedReconstructor outputs; must NOT false-fire unit_provenance_loss!
    assert audit["defect_counts_by_category"]["unit_provenance_loss"] == 0


def test_critic_identity_length_bias_requires_participating_columns_and_p2_slim_claim_map(tmp_path: Path) -> None:
    payload = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="a",
                name="a",
                forms=(
                    LexicalForm(form_id="a:c1", variety_id="a", concept_id="c1", segments=("p", "a")),
                    LexicalForm(form_id="a:c2", variety_id="a", concept_id="c2", segments=("k", "u")),
                ),
            ),
            LanguageLexicon(
                variety_id="b",
                name="b",
                forms=(
                    LexicalForm(form_id="b:c1", variety_id="b", concept_id="c1", segments=("p", "a")),
                    LexicalForm(form_id="b:c2", variety_id="b", concept_id="c2", segments=("k", "u")),
                ),
            ),
        ),
        newick="(a,b)root;",
    )
    # c1 has unequal-length candidates in output_beam, ONLY using set 'csu-k' on c2 (NOT on c1!).
    step = ReconstructionStep(
        parent_node_id="root",
        child_node_ids=("a", "b"),
        input_beams=(
            make_leaf_beam(payload.lexicons[0], beam_width=5),
            make_leaf_beam(payload.lexicons[1], beam_width=5),
        ),
        output_beam=NodeBeamState(
            node_id="root",
            beam_width=5,
            distributions=(
                ConceptCandidateDistribution(
                    concept_id="c1",
                    candidates=(
                        _cand("cand1", ("p", "a"), 0.7, math.log(0.7)),
                        _cand("cand2", ("i", "+", "p", "a"), 0.3, math.log(0.3)),
                    ),
                ),
                ConceptCandidateDistribution(
                    concept_id="c2",
                    candidates=(_cand("cand3", ("k", "u"), 1.0, 0.0),),
                ),
            ),
        ),
        assembly_reports=(
            ConceptAssemblyReport(
                concept_id="c1",
                alignment_id="aln1",
                assembled_segments=("p", "a"),
                column_count=2,
                unaccounted_column_count=0,
                columns=(
                    ColumnResolution(column_index=0, reflexes=("p", "p"), set_id="csu-p", proto_segment="p", resolved_by="set"),
                    ColumnResolution(column_index=1, reflexes=("a", "a"), set_id="csu-a", proto_segment="a", resolved_by="set"),
                ),
            ),
            ConceptAssemblyReport(
                concept_id="c2",
                alignment_id="aln2",
                assembled_segments=("k", "u"),
                column_count=2,
                unaccounted_column_count=0,
                columns=(
                    ColumnResolution(column_index=0, reflexes=("k", "k"), set_id="csu-k", proto_segment="k", resolved_by="set"),
                    ColumnResolution(column_index=1, reflexes=("u", "u"), set_id="csu-u", proto_segment="u", resolved_by="set"),
                ),
            ),
        ),
        diagnostics=_make_diagnostics(assembled_column_count=4, unaccounted_column_count=0, unaccounted_column_rate=0.0),
    )
    # Unanimous identity set csu-k has conf=0.8 < 1.0, but ONLY appears in equal-length c2, NOT unequal-length c1!
    inv = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="root",
            child_node_ids=("a", "b"),
            commitments=(
                CorrespondenceCommitment(set_id="csu-p", reflexes=("p", "p"), support=1, proto_segment="p", confidence=1.0, rationale="id"),
                CorrespondenceCommitment(set_id="csu-a", reflexes=("a", "a"), support=1, proto_segment="a", confidence=1.0, rationale="id"),
                CorrespondenceCommitment(set_id="csu-k", reflexes=("k", "k"), support=1, proto_segment="k", confidence=0.8, rationale="id"),
                CorrespondenceCommitment(set_id="csu-k", reflexes=("k", "k"), support=1, proto_segment="k", confidence=0.95, conditioning="_ u", rationale="cond"),
                CorrespondenceCommitment(set_id="csu-u", reflexes=("u", "u"), support=1, proto_segment="u", confidence=1.0, rationale="id"),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="a",
            summary="Test.",
        ),
        derived_rules=(),
    )
    traj = _make_trajectory(
        trajectory_id="tr_bias",
        run_id="r_bias",
        node_id="root",
        completed=True,
        committed_reconstruction=inv,
        reconstruction_step=step,
    )
    run_dir = tmp_path / "bias_run"
    run_dir.mkdir()
    (run_dir / "trajectories.jsonl").write_text(
        traj.model_dump_json(exclude_computed_fields=True) + "\n", encoding="utf-8"
    )
    (run_dir / "run_summary.json").write_text(
        json.dumps({"run_id": "r_bias", "status": "completed"}), encoding="utf-8"
    )
    audit = audit_run_directory(run_dir, payload=payload)
    # Must NOT false-fire when csu-k does not participate in c1!
    assert audit["defect_counts_by_category"]["identity_confidence_length_bias"] == 0

    # Now make csu-p (which DOES participate in c1!) have confidence 0.8 -> MUST fire with non-empty column_indices!
    inv_biased = inv.model_copy(
        update={
            "request": inv.request.model_copy(
                update={
                    "commitments": (
                        CorrespondenceCommitment(set_id="csu-p", reflexes=("p", "p"), support=1, proto_segment="p", confidence=0.8, rationale="id"),
                        CorrespondenceCommitment(set_id="csu-a", reflexes=("a", "a"), support=1, proto_segment="a", confidence=1.0, rationale="id"),
                        CorrespondenceCommitment(set_id="csu-k", reflexes=("k", "k"), support=1, proto_segment="k", confidence=1.0, rationale="id"),
                        CorrespondenceCommitment(set_id="csu-u", reflexes=("u", "u"), support=1, proto_segment="u", confidence=1.0, rationale="id"),
                    )
                }
            )
        }
    )
    traj2 = traj.model_copy(update={"committed_reconstruction": inv_biased})
    (run_dir / "trajectories.jsonl").write_text(
        traj2.model_dump_json(exclude_computed_fields=True) + "\n", encoding="utf-8"
    )
    audit2 = audit_run_directory(run_dir, payload=payload)
    assert audit2["defect_counts_by_category"]["identity_confidence_length_bias"] == 1
    defect = audit2["defects"][0]
    assert defect["set_ids"] == ["csu-p"]
    assert defect["concept_ids"] == ["c1"]
    assert defect["column_indices"] == [0]


def test_critic_p2_slim_conditioned_commitments_do_not_overwrite_in_invariant5(tmp_path: Path) -> None:
    """Two conditioned branches on the same set_id must both be retained in claim_map."""
    payload = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="a",
                name="a",
                forms=(LexicalForm(form_id="a:c1", variety_id="a", concept_id="c1", segments=("p", "a")),),
            ),
            LanguageLexicon(
                variety_id="b",
                name="b",
                forms=(LexicalForm(form_id="b:c1", variety_id="b", concept_id="c1", segments=("b", "a")),),
            ),
            LanguageLexicon(
                variety_id="c",
                name="c",
                forms=(LexicalForm(form_id="c:c1", variety_id="c", concept_id="c1", segments=("t", "a")),),
            ),
        ),
        newick="((a,b)ab,c)root;",
    )
    ab_step = ReconstructionStep(
        parent_node_id="ab",
        child_node_ids=("a", "b"),
        input_beams=(
            make_leaf_beam(payload.lexicons[0], beam_width=5),
            make_leaf_beam(payload.lexicons[1], beam_width=5),
        ),
        output_beam=NodeBeamState(
            node_id="ab",
            beam_width=5,
            distributions=(
                ConceptCandidateDistribution(
                    concept_id="c1",
                    candidates=(_cand("ab:c1:0", ("p", "a"), 1.0, 0.0),),
                ),
            ),
        ),
        assembly_reports=(
            ConceptAssemblyReport(
                concept_id="c1",
                alignment_id="aln_ab",
                assembled_segments=("p", "a"),
                column_count=2,
                unaccounted_column_count=0,
                columns=(
                    # Resolved by unconditioned 'set' at conf=0.50, while a second conditioned branch on same set_id has conf=0.95!
                    ColumnResolution(column_index=0, reflexes=("p", "b"), set_id="csu-pb", proto_segment="p", resolved_by="set"),
                    ColumnResolution(column_index=1, reflexes=("a", "a"), set_id="csu-aa", proto_segment="a", resolved_by="set"),
                ),
            ),
        ),
        diagnostics=_make_diagnostics(assembled_column_count=2, unaccounted_column_count=0, unaccounted_column_rate=0.0),
    )
    root_step = ReconstructionStep(
        parent_node_id="root",
        child_node_ids=("ab", "c"),
        input_beams=(ab_step.output_beam, make_leaf_beam(payload.lexicons[2], beam_width=5)),
        output_beam=NodeBeamState(
            node_id="root",
            beam_width=5,
            distributions=(
                ConceptCandidateDistribution(
                    concept_id="c1",
                    candidates=(_cand("root:c1:0", ("p", "a"), 1.0, 0.0),),
                ),
            ),
        ),
        assembly_reports=(
            ConceptAssemblyReport(
                concept_id="c1",
                alignment_id="aln_root",
                assembled_segments=("p", "a"),
                column_count=2,
                unaccounted_column_count=0,
                columns=(
                    ColumnResolution(column_index=0, reflexes=("p", "t"), set_id="csu-pt", proto_segment="p", resolved_by="set"),
                    ColumnResolution(column_index=1, reflexes=("a", "a"), set_id="csu-aa-r", proto_segment="a", resolved_by="set"),
                ),
            ),
        ),
        diagnostics=_make_diagnostics(assembled_column_count=2, unaccounted_column_count=0, unaccounted_column_rate=0.0),
    )
    # Note order: conf=0.50 unconditioned comes FIRST, conf=0.95 conditioned comes SECOND.
    # Old claim_map[c.set_id] overwrote 0.50 with 0.95 and completely missed the upstream tie collapse!
    ab_inv = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="ab",
            child_node_ids=("a", "b"),
            commitments=(
                CorrespondenceCommitment(set_id="csu-pb", reflexes=("p", "b"), support=1, proto_segment="p", confidence=0.5, rationale="tie"),
                CorrespondenceCommitment(set_id="csu-pb", reflexes=("p", "b"), support=1, proto_segment="b", confidence=0.95, conditioning="_ i", rationale="cond"),
                CorrespondenceCommitment(set_id="csu-aa", reflexes=("a", "a"), support=1, proto_segment="a", confidence=1.0, rationale="id"),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="a",
            summary="ab commit",
        ),
        derived_rules=(),
    )
    root_inv = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="root",
            child_node_ids=("ab", "c"),
            commitments=(
                CorrespondenceCommitment(set_id="csu-pt", reflexes=("p", "t"), support=1, proto_segment="p", confidence=0.9, rationale="confident"),
                CorrespondenceCommitment(set_id="csu-aa-r", reflexes=("a", "a"), support=1, proto_segment="a", confidence=1.0, rationale="id"),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="ab",
            summary="root commit",
        ),
        derived_rules=(),
    )
    t_ab = _make_trajectory(
        trajectory_id="t_ab",
        run_id="r_p2",
        node_id="ab",
        completed=True,
        committed_reconstruction=ab_inv,
        reconstruction_step=ab_step,
    )
    t_root = _make_trajectory(
        trajectory_id="t_root",
        run_id="r_p2",
        node_id="root",
        completed=True,
        committed_reconstruction=root_inv,
        reconstruction_step=root_step,
        child_ids=("ab", "c"),
    )
    run_dir = tmp_path / "p2_run"
    run_dir.mkdir()
    (run_dir / "trajectories.jsonl").write_text(
        t_ab.model_dump_json() + "\n" + t_root.model_dump_json() + "\n",
        encoding="utf-8",
    )
    (run_dir / "run_summary.json").write_text(
        json.dumps({"run_id": "r_p2", "status": "completed"}), encoding="utf-8"
    )
    audit = audit_run_directory(run_dir, payload=payload)
    assert audit["defect_counts_by_category"]["upstream_tie_collapse_majority"] == 1


# ---------------------------------------------------------------------------
# 4. evaluation/run.py & evaluation/targets.py (1A #18)
# ---------------------------------------------------------------------------


def test_evaluate_run_multi_binding_node_preserves_all_bindings() -> None:
    lex_a = LanguageLexicon(
        variety_id="a",
        name="a",
        forms=(LexicalForm(form_id="a:c1", variety_id="a", concept_id="c1", segments=("p", "a")),),
    )
    lex_b = LanguageLexicon(
        variety_id="b",
        name="b",
        forms=(LexicalForm(form_id="b:c1", variety_id="b", concept_id="c1", segments=("p", "a")),),
    )
    b_val = HistoricalFormBinding(
        node_id="root",
        role=HistoricalFormRole.TARGET,
        source_variety_id="gold:proto",
        target_validity=TargetValidity.VALIDATED,
        gold_evidence_kind=GoldEvidenceKind.RECONSTRUCTED,
        forms=(LexicalForm(form_id="g:1", variety_id="root", concept_id="c1", segments=("p", "a")),),
    )
    b_proxy = HistoricalFormBinding(
        node_id="root",
        role=HistoricalFormRole.TARGET,
        source_variety_id="proxy:old",
        target_validity=TargetValidity.PROVISIONAL_PROXY,
        gold_evidence_kind=GoldEvidenceKind.ATTESTED,
        forms=(LexicalForm(form_id="g:2", variety_id="root", concept_id="c1", segments=("b", "a")),),
    )
    payload = WorkbenchPayload(
        lexicons=(lex_a, lex_b),
        newick="(a,b)root;",
        historical_form_bindings=(b_val, b_proxy),
    )
    step = ReconstructionStep(
        parent_node_id="root",
        child_node_ids=("a", "b"),
        input_beams=(make_leaf_beam(lex_a, beam_width=5), make_leaf_beam(lex_b, beam_width=5)),
        output_beam=NodeBeamState(
            node_id="root",
            beam_width=5,
            distributions=(
                ConceptCandidateDistribution(
                    concept_id="c1",
                    candidates=(_cand("r:c1", ("p", "a"), 1.0, 0.0),),
                ),
            ),
        ),
        diagnostics=_make_diagnostics(),
    )
    traj = _make_trajectory(
        trajectory_id="tr_mb",
        run_id="r_mb",
        node_id="root",
        completed=True,
        reconstruction_step=step,
    )
    result = {
        "run_id": "r_mb",
        "snapshot": {"steps": [step.model_dump(mode="json", exclude_computed_fields=True)]},
    }
    report = evaluate_run(payload, result, (traj,))
    assert report.planned_node_ids == ("root",)
    # Must NOT list bare "root" as excluded when "root" has a validated binding!
    assert report.excluded_from_validated_node_ids == ("root::proxy:old",)

    diag = evaluate_run_diagnostics(payload, result, (traj,), report=report)
    tie_by_target = diag["tie_diagnostics"]["by_target"]
    seg_by_target = diag["segment_only_diagnostics"]["by_target"]
    assert set(tie_by_target.keys()) == {"root::gold:proto", "root::proxy:old"}
    assert set(seg_by_target.keys()) == {"root::gold:proto", "root::proxy:old"}


def test_ties_v1_expected_top_exact_weights_by_probability_mass() -> None:
    a1 = FormAnalysis(claim="source", pieces=(EvidencePiece(unit_id="u1", kind="whole", segment_indices=(0, 1)),))
    a2 = FormAnalysis(claim="source", pieces=(EvidencePiece(unit_id="u2", kind="whole", segment_indices=(0, 1)),))
    # Two candidates for non-gold ("d","i") each p=1/3 (total mass 2/3), one for gold ("t","i") p=1/3 -> expected=1/3!
    dist_non_gold_heavy = ConceptCandidateDistribution(
        concept_id="c1",
        candidates=(
            _cand("c1_0", ("d", "i"), 1 / 3, -1.0, analysis=a1),
            _cand("c1_1", ("d", "i"), 1 / 3, -1.0, analysis=a2),
            _cand("c1_2", ("t", "i"), 1 / 3, -1.0),
        ),
    )
    rec = evaluate_concept_tie_diagnostics("c1", dist_non_gold_heavy, (("t", "i"),), beam_width=3)
    assert rec["expected_top_exact"] == pytest.approx(1.0 / 3.0)

    # Two candidates for gold ("t","i") each p=1/3 (total mass 2/3), one for non-gold ("d","i") p=1/3 -> expected=2/3!
    dist_gold_heavy = ConceptCandidateDistribution(
        concept_id="c2",
        candidates=(
            _cand("c2_0", ("t", "i"), 1 / 3, -1.0, analysis=a1),
            _cand("c2_1", ("t", "i"), 1 / 3, -1.0, analysis=a2),
            _cand("c2_2", ("d", "i"), 1 / 3, -1.0),
        ),
    )
    rec2 = evaluate_concept_tie_diagnostics("c2", dist_gold_heavy, (("t", "i"),), beam_width=3)
    assert rec2["expected_top_exact"] == pytest.approx(2.0 / 3.0)


# ---------------------------------------------------------------------------
# 5. tools/real_family_benchmark_probe.py (1A #16 & #19)
# ---------------------------------------------------------------------------


def test_deterministic_ceilings_tones_intact_updated_proto_burmish() -> None:
    pb = DETERMINISTIC_CEILINGS_TONES_INTACT["proto_burmish"]["oracle_assembly"]
    assert pb["top_exact"] == 49
    assert pb["beam_exact"] == 49
    assert pb["top_exact_rate"] == pytest.approx(49 / 54, abs=1e-5)
    assert pb["beam_exact_rate"] == pytest.approx(49 / 54, abs=1e-5)


def test_rebind_span_and_residue_dispositions_handles_legacy_pspan() -> None:
    lex_a = LanguageLexicon(
        variety_id="a",
        name="a",
        forms=(LexicalForm(form_id="a:c1", variety_id="a", concept_id="c1", segments=("m", "a", "+", "t", "a")),),
    )
    lex_b = LanguageLexicon(
        variety_id="b",
        name="b",
        forms=(LexicalForm(form_id="b:c1", variety_id="b", concept_id="c1", segments=("t", "a")),),
    )
    reading, _ = evidence_map((lex_a, lex_b), LingPyAligner())
    aln = reading.alignments[0]
    ev_col_ids = tuple(ecol.column_id for ecol in aln.evidence_columns)
    # Build a legacy coordinate-hashed pspan-* ID for prefix ('m', 'a', '+') at cols (0, 1, 2)
    legacy_id = _legacy_peripheral_span_id("c1", "prefix", "a", (0, 1, 2), ev_col_ids[:3])
    old_span = SpanDisposition(
        concept_id="c1",
        peripheral_span_id=legacy_id,
        action="drop",
        rationale="Clade-local prefix.",
    )
    rebound_spans, span_map = _rebind_span_dispositions(
        (old_span,),
        reading=reading,
        live_reading=reading,
        live_step=None,
        child_ids=("a", "b"),
    )
    assert len(rebound_spans) == 1
    assert rebound_spans[0].peripheral_span_id != legacy_id
    assert legacy_id in span_map

    # Residue disposition rebinding updates shifted column coordinates cleanly.
    old_res = ResidueDisposition(
        concept_id="c1",
        column_index=0,
        evidence_column_id="old-col-id",
        proto_segment=None,
        explanation="Drop prefix onset.",
    )
    fake_binding = type(
        "FakeBinding",
        (),
        {
            "concept_id": "c1",
            "column_id": "old-col-id",
            "scope_id": aln.evidence_columns[0].scope_id,
            "reflexes": tuple(m.aligned_segments[0] for m in aln.members),
            "column_index": 0,
        },
    )()
    rebound_res, res_map = _rebind_residue_dispositions(
        (old_res,),
        reading=reading,
        live_reading=None,
        committed_bindings=(fake_binding,),
    )
    assert len(rebound_res) == 1
    assert rebound_res[0].evidence_column_id == aln.evidence_columns[0].column_id
    assert res_map["old-col-id"] == aln.evidence_columns[0].column_id


def test_banked_b09_polynesian_critic_audit_eliminates_length_bias_false_positive() -> None:
    b09_dir = _locate_banked_experiment("b09-polynesian-gemini-benchmark")
    if b09_dir is None:
        pytest.skip("banked B09 Polynesian run not available in this checkout")
    payload = resolve_audit_payload(b09_dir / "inputs/polynesian.payload.json")
    # Must succeed cleanly without caller manually entering tolerant_legacy_deserialization()!
    audit = audit_run_directory(b09_dir / "runs/polynesian-gemini", payload=payload)
    assert audit["defect_counts_by_category"]["identity_confidence_length_bias"] == 0
    # Stage 2 tiered R07 accurately catches B09 proto_polynesian's committed `+` sets & orphaned spans.
    assert audit["nodes"]["proto_polynesian"]["defect_count"] == 2
    assert {
        d["category"] for d in audit["nodes"]["proto_polynesian"]["defects"]
    } == {"invalid_proto_symbol_commitment"}


def test_banked_b08_polynesian_tahitic_replay_replays_realign_overlay() -> None:
    b08_dir = _locate_banked_experiment("b08-polynesian-gemini-benchmark")
    if b08_dir is None:
        pytest.skip("banked B08 Polynesian run not available in this checkout")
    run_dir = b08_dir / "runs/polynesian-gemini"
    payload = resolve_audit_payload(b08_dir / "inputs/polynesian.payload.json")
    replay = counterfactual_assembly_replay(run_dir, payload)
    tah_rebound = replay["regimes"]["p3_cladistic_tie"]["rebound_nodes"]["tahitic"]
    assert tah_rebound["overlay_replay"]["alignment_overlay_id"] == "aln-039402c7af49"
    assert tah_rebound["overlay_replay"]["alignment_replayed"] is True
    assert tah_rebound["overlay_replay"]["override_count"] == 1

    # Verify realigned concept 1439 reproduces all 4 live beam candidates (set-equal).
    with tolerant_legacy_deserialization():
        ckpt = CheckpointStore(run_dir / "checkpoint.json").load()
        trajs = {
            t.node_id: t
            for t in TrajectoryDatasetBuilder.read_jsonl(run_dir / "trajectories.jsonl")
            if t.completed
        }
    assert ckpt is not None
    live_tah = ckpt.steps_by_node["tahitic"]
    tah_traj = trajs["tahitic"]
    tah_comm = tah_traj.committed_reconstruction
    assert isinstance(tah_comm, CommittedProtoInventory)
    ds = ingest_payload(payload)
    lex_by_id = {lex.variety_id: lex for lex in ds.lexicons}
    ch_beams = tuple(make_leaf_beam(lex_by_id[cid], beam_width=5) for cid in live_tah.child_node_ids)
    aligner = LingPyAligner()
    scored, ovs, _info = _replay_node_overlays(
        "tahitic",
        ch_beams,
        tah_traj,
        seg_overlay_id=tah_comm.request.segmentation_overlay_id,
        aln_overlay_id=tah_comm.request.alignment_overlay_id,
        aligner=aligner,
        survey_child_beam_top_k=3,
    )
    reading, _ = evidence_map(
        tuple(beam_to_lexicon(b) for b in scored),
        aligner,
        unit_orders=tah_comm.request.unit_orders,
        overrides=ovs,
        overlay_ids=(tah_comm.request.segmentation_overlay_id, tah_comm.request.alignment_overlay_id),
        survey_child_beam_top_k=3,
    )
    child_ids = tuple(live_tah.child_node_ids)
    all_scopes = (
        {col.scope_id for aln in reading.alignments for col in aln.evidence_columns}
        | {getattr(b, "scope_id", None) for b in tah_comm.column_bindings}
        | {"whole:unknown", None}
    )
    new_id_map = unit_set_id_map(reading, child_ids)
    old_to_new: dict[str, str] = {}
    for c in tah_comm.request.commitments:
        for sc in all_scopes:
            if unit_set_id(c.reflexes, sc, child_ids, tah_comm.evidence_revision) == c.set_id:
                old_to_new[c.set_id] = new_id_map.get(
                    (c.reflexes, sc),
                    unit_set_id(c.reflexes, sc, child_ids, reading.evidence_revision),
                )
                break
    assert len(old_to_new) == len(tah_comm.request.commitments)
    rebound_comms = tuple(
        c.model_copy(
            update={
                "set_id": old_to_new[c.set_id],
                "merges_with_set_id": (
                    old_to_new.get(c.merges_with_set_id) if c.merges_with_set_id else None
                ),
            }
        )
        for c in tah_comm.request.commitments
    )
    rebound_shared = tuple(
        cl.model_copy(
            update={
                "member_set_ids": tuple(old_to_new[s] for s in (cl.member_set_ids or ()) if s in old_to_new),
                "exclude_set_ids": tuple(old_to_new[s] for s in cl.exclude_set_ids if s in old_to_new),
            }
        )
        for cl in tah_comm.approved_shared_claims
    )
    from cognate_reconstruction.agent.tools.inventory_evidence import column_bindings as _col_bindings

    with tolerant_legacy_deserialization():
        rebound_inv = CommittedProtoInventory.model_validate_json(
            tah_comm.model_copy(
                update={
                    "evidence_revision": reading.evidence_revision,
                    "column_bindings": _col_bindings(reading, child_ids),
                    "approved_shared_claims": rebound_shared,
                    "request": tah_comm.request.model_copy(update={"commitments": rebound_comms}),
                }
            ).model_dump_json()
        )
    asm = ProtoInventoryAssembler(beam_width=5, aligner=aligner, beam_policy=P3_CLADISTIC_TIE_BEAM_POLICY)
    replayed = asm.reconstruct("tahitic", scored, inventory=rebound_inv, anomalies=rebound_inv.request.anomalies, overrides=ovs)
    live_1439 = {c.segments for d in live_tah.output_beam.distributions if d.concept_id == "1439" for c in d.candidates}
    rep_1439 = {c.segments for d in replayed.output_beam.distributions if d.concept_id == "1439" for c in d.candidates}
    assert rep_1439 == live_1439
