"""Stage 2 Wave 2A tests: 2-pass R06 + beam-best, suprasegmental_stripped, tiered R07 critic, and units-v2/strict-internal oracle."""

from __future__ import annotations

from datetime import UTC, datetime
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
    NodeLexiconSummary,
    NodePromptPayload,
)
from cognate_reconstruction.agent.trajectory import (
    AgentNodeMetrics,
    AgentTrajectory,
)
from cognate_reconstruction.evaluation.critic import (
    AdvisoryWarningCategory,
    DefectCategory,
    REAL_RUN_ADVISORY_CATEGORIES,
    REAL_RUN_DEFECT_CATEGORIES,
    audit_run_directory,
)
from cognate_reconstruction.evaluation.diagnostics import (
    SEGMENT_ONLY_DIAGNOSTICS_VERSION,
    SUPRASEGMENTAL_DIAGNOSTICS_VERSION,
    strip_suprasegmental_tokens,
    summarize_target_suprasegmental_stripped,
    suprasegmental_stripped_view,
    token_diagnostics,
)
from cognate_reconstruction.evaluation.forward import (
    compute_beam_best_corpus_contrast_equivalence,
    compute_corpus_contrast_equivalence,
)
from cognate_reconstruction.schemas.beam import (
    CandidateDerivation,
    ConceptCandidateDistribution,
    NodeBeamState,
    ReconstructionCandidate,
)
from cognate_reconstruction.schemas.historical import (
    HistoricalFormBinding,
    HistoricalFormRole,
    HistoricalTargetEvaluation,
    TargetConceptEvaluation,
)
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.inventory import (
    ColumnResolution,
    CommitProtoInventoryArgs,
    CommittedProtoInventory,
    ConceptAssemblyReport,
    CorrespondenceCommitment,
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
from cognate_reconstruction.traversal.assembly_provenance import (
    identify_peripheral_spans,
)
from cognate_reconstruction.traversal.beam import make_leaf_beam

REPO_ROOT = Path(__file__).resolve().parents[2]
POLY_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "polynesian_benchmark_segments.json"
)


def _oracle_module():
    tools = str(REPO_ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    spec = importlib.util.spec_from_file_location(
        "oracle_ceiling", REPO_ROOT / "tools" / "oracle_ceiling.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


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


def _cand(cid: str, segments: tuple[str, ...], prob: float = 1.0) -> ReconstructionCandidate:
    return ReconstructionCandidate(
        candidate_id=cid,
        segments=segments,
        probability=prob,
        log_score=math.log(max(1e-12, prob)),
        derivations=(
            CandidateDerivation(
                derivation_id=f"d:{cid}",
                child_candidate_ids=(),
                note="fixture",
            ),
        ),
    )


def _make_trajectory(
    *,
    trajectory_id: str,
    run_id: str,
    node_id: str,
    child_ids: tuple[str, ...],
    committed_reconstruction: Any,
    reconstruction_step: ReconstructionStep,
    messages: tuple[LLMMessage, ...] = (),
) -> AgentTrajectory:
    now = datetime.now(UTC)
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
        completed=True,
    )


def _write_run(tmp_path: Path, name: str, run_id: str, trajectories: list[AgentTrajectory]) -> Path:
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [t.model_dump_json(exclude_computed_fields=True) for t in trajectories]
    (run_dir / "trajectories.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "run_summary.json").write_text(
        json.dumps({"run_id": run_id, "status": "completed"}), encoding="utf-8"
    )
    return run_dir


# ===========================================================================
# 1. Additive 2-pass relabelling-invariant R06 & beam-best R06 (forward.py)
# ===========================================================================


def test_r06_two_pass_chain_shift_plus_indel_recovers_correspondence() -> None:
    # Chain shift *k -> *t, *t -> *p (vowels unchanged) PLUS 1 deletion on c5:
    # ref c5 = ('k', 't', 'a'), shifted = ('t', 'p', 'a'), delete 'p' -> ('t', 'a').
    # Legacy string-identity Levenshtein matches 't' == 't' on c5 -> (Ø,k), (t,t), (a,a),
    # breaking the t<->k correspondence and tanking corpus_bcubed_f1!
    ref = {
        "c1": ("k", "a", "t"),
        "c2": ("t", "i", "k"),
        "c3": ("k", "u", "t"),
        "c4": ("t", "a", "k"),
        "c5": ("k", "t", "a"),
    }
    inf = {
        "c1": ("t", "a", "p"),
        "c2": ("p", "i", "t"),
        "c3": ("t", "u", "p"),
        "c4": ("p", "a", "t"),
        "c5": ("t", "a"),  # 'p' (< *t) deleted
    }
    cids = tuple(ref.keys())
    res = compute_corpus_contrast_equivalence(inf, ref, cids)

    # Legacy string-identity Levenshtein degrades on c5 because t==t beats t<->k.
    assert res["is_bijective_relabelling"] is False
    assert "t" in res["symbol_correspondence_map"]["t"]  # Levenshtein spuriously aligned t<->t
    assert res["corpus_bcubed_f1"] < 0.90

    # 2-pass correspondence-weighted DP aligns c5 as ('t','k'), (Ø,'t'), ('a','a')!
    relabel_map = res["relabel_invariant_correspondence_map"]
    assert relabel_map["t"] == {"k": 5}
    assert relabel_map["p"] == {"t": 4}
    assert relabel_map["Ø"] == {"t": 1}
    assert res["relabel_invariant_corpus_bcubed_precision"] == pytest.approx(1.0)
    assert res["relabel_invariant_corpus_bcubed_f1"] > res["corpus_bcubed_f1"]
    # Recall < 1.0 strictly because of the real deletion (Ø <-> t), so bijective stays False
    assert res["relabel_invariant_is_bijective"] is False

    # Pure chain shift without indel -> exact 1.0 and bijective!
    inf_clean = {**inf, "c5": ("t", "p", "a")}
    res_clean = compute_corpus_contrast_equivalence(inf_clean, ref, cids)
    assert res_clean["relabel_invariant_corpus_bcubed_f1"] == pytest.approx(1.0)
    assert res_clean["relabel_invariant_is_bijective"] is True


def test_r06_two_pass_exact_bijective_relabelling_invariance_and_missing_preds() -> None:
    ref = {
        "c1": ("k", "a", "t"),
        "c2": ("t", "i", "k"),
        "c3": ("k", "t", "a"),  # deletion in inferred
        "c4": ("t", "a"),       # insertion in inferred
    }
    base_inf = {
        "c1": ("k", "a", "t"),
        "c2": ("t", "i", "k"),
        "c3": ("k", "a"),
        "c4": ("t", "m", "a"),
    }
    # Apply an arbitrary adversarial bijection (including chain shifts!) to base_inf
    relabel = {"k": "t", "t": "p", "a": "i", "i": "a", "m": "k"}
    relabelled_inf = {
        cid: tuple(relabel[s] for s in segs) for cid, segs in base_inf.items()
    }
    cids = tuple(ref.keys())
    res_base = compute_corpus_contrast_equivalence(base_inf, ref, cids)
    res_rel = compute_corpus_contrast_equivalence(relabelled_inf, ref, cids)

    # Relabelling-invariant metrics must be bit-for-bit identical under arbitrary bijection!
    assert res_rel["relabel_invariant_corpus_bcubed_precision"] == pytest.approx(
        res_base["relabel_invariant_corpus_bcubed_precision"], abs=1e-12
    )
    assert res_rel["relabel_invariant_corpus_bcubed_recall"] == pytest.approx(
        res_base["relabel_invariant_corpus_bcubed_recall"], abs=1e-12
    )
    assert res_rel["relabel_invariant_corpus_bcubed_f1"] == pytest.approx(
        res_base["relabel_invariant_corpus_bcubed_f1"], abs=1e-12
    )
    assert res_rel["relabel_invariant_is_bijective"] == res_base["relabel_invariant_is_bijective"]

    # Unequal-length-only fallback (no equal-length pairs): still relabelling-invariant!
    unequal_ref = {"c3": ("k", "t", "a"), "c4": ("t", "a")}
    unequal_base = {"c3": ("k", "a"), "c4": ("t", "m", "a")}
    unequal_rel = {cid: tuple(relabel[s] for s in segs) for cid, segs in unequal_base.items()}
    u_base = compute_corpus_contrast_equivalence(unequal_base, unequal_ref, ("c3", "c4"))
    u_rel = compute_corpus_contrast_equivalence(unequal_rel, unequal_ref, ("c3", "c4"))
    assert u_rel["relabel_invariant_corpus_bcubed_f1"] == pytest.approx(
        u_base["relabel_invariant_corpus_bcubed_f1"], abs=1e-12
    )

    # Missing predictions penalize recall and force relabel_invariant_is_bijective=False
    res_missing = compute_corpus_contrast_equivalence(
        {"c1": ("t", "a", "p"), "c2": None},
        {"c1": ("k", "a", "t"), "c2": ("t", "i", "k")},
        ("c1", "c2"),
    )
    assert res_missing["missing_prediction_count"] == 1
    assert res_missing["relabel_invariant_is_bijective"] is False
    assert res_missing["relabel_invariant_corpus_bcubed_f1"] < 1.0


def test_compute_beam_best_corpus_contrast_equivalence() -> None:
    ref = {
        "c1": ("k", "a", "t"),
        "c2": ("t", "i", "k"),
        "c3": ("k", "u", "t"),
    }
    # Top-1 has wrong forms on c2 and c3, while rank 1/2 holds exact chain-shifted matches
    beams = {
        "c1": [("k", "a", "t"), ("p", "e", "s")],
        "c2": [("x", "y", "z"), ("t", "i", "k")],
        "c3": [("q", "q"), ("k", "u", "t"), ("k", "u", "t")],
    }
    top1_res = compute_corpus_contrast_equivalence(
        {cid: cands[0] for cid, cands in beams.items()}, ref, ("c1", "c2", "c3")
    )
    beam_res = compute_beam_best_corpus_contrast_equivalence(
        beams, ref, ("c1", "c2", "c3")
    )
    assert beam_res["selection_mode"] == "beam_best"
    assert beam_res["raw_exact_count"] == 3
    assert beam_res["raw_exact_count"] > top1_res["raw_exact_count"]
    assert beam_res["non_top1_selected_count"] == 2
    assert beam_res["selected_candidate_ranks"] == {"c1": 0, "c2": 1, "c3": 1}
    assert beam_res["corpus_bcubed_f1"] == pytest.approx(1.0)
    assert beam_res["relabel_invariant_corpus_bcubed_f1"] == pytest.approx(1.0)
    assert beam_res["relabel_invariant_is_bijective"] is True


# ===========================================================================
# 2. Additive suprasegmental_stripped diagnostic (diagnostics.py)
# ===========================================================================


def test_suprasegmental_stripped_strips_chao_phonation_glottal_register_while_task01_frozen() -> None:
    # Superscript tone digits, Chao tone bars, creaky (\u0330), breathy (\u0324),
    # glottalized register marker ˀ (\u02c0), and boundaries +/-
    # Segmental diacritics (pʰ, aː, ã, t̪) and segmental glottal stop ʔ (\u0294) MUST survive!
    pred = ("ˀm", "a\u0330", "˥˥", "+", "pʰ", "a\u0324ː", "³¹", "ʔ", "ã", "t̪", "ˀ")
    gold = ("m", "a", "pʰ", "aː", "ʔ", "ã", "t̪")

    stripped = strip_suprasegmental_tokens(pred, strip_boundaries=True)
    assert stripped == ("m", "a", "pʰ", "aː", "ʔ", "ã", "t̪")

    stripped_keep_bnd = strip_suprasegmental_tokens(pred, strip_boundaries=False)
    assert "+" in stripped_keep_bnd
    assert stripped_keep_bnd == ("m", "a", "+", "pʰ", "aː", "ʔ", "ã", "t̪")

    # Additive suprasegmental_stripped_view matches cleanly
    view = suprasegmental_stripped_view(pred, (gold,))
    assert view["version"] == SUPRASEGMENTAL_DIAGNOSTICS_VERSION
    assert view["status"] == "suprasegmental_stripped"
    assert view["exact"] is True
    assert view["normalized_edit_distance"] == pytest.approx(0.0)
    assert view["bcubed_f1"] == pytest.approx(1.0)

    # Frozen task01-v1 MUST remain 100% unchanged: does NOT strip Chao bars, creaky/breathy, ˀ, or +
    t01 = token_diagnostics(pred, (gold,))
    assert t01.normalization_version == SEGMENT_ONLY_DIAGNOSTICS_VERSION == "task01-v1"
    assert t01.segment_only_exact is False
    assert t01.predicted_tone_tokens == ("³¹",)

    # Target-level summary helper rolls up top & beam cleanly
    eval_obj = HistoricalTargetEvaluation(
        node_id="proto_burmish",
        source_variety_id="hillburmish:ProtoBurmish",
        target_form_count=1,
        evaluated_concepts=1,
        missing_reconstruction_concepts=0,
        top_exact_matches=0,
        beam_exact_matches=0,
        top_exact_rate=0.0,
        beam_exact_rate=0.0,
        concepts=(
            TargetConceptEvaluation(
                concept_id="100",
                target_form_ids=("gold:100",),
                target_segment_alternatives=(gold,),
                top_candidate_id="top:100",
                top_candidate_segments=pred,
                top_exact_match=False,
                beam_exact_match=False,
                token_diagnostics=t01,
            ),
        ),
    )
    summary = summarize_target_suprasegmental_stripped(eval_obj)
    assert summary["version"] == SUPRASEGMENTAL_DIAGNOSTICS_VERSION
    assert summary["suprasegmental_stripped_top_exact_matches"] == 1
    assert summary["suprasegmental_stripped_beam_exact_matches"] == 1
    assert summary["mean_suprasegmental_stripped_top_ned"] == pytest.approx(0.0)


# ===========================================================================
# 3. Tiered R07 Critic: hard defects & non-blocking advisory_warnings (critic.py)
# ===========================================================================


def _two_child_with_outgroups_payload() -> WorkbenchPayload:
    return WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="a",
                name="a",
                forms=(
                    LexicalForm(form_id="a:c1", variety_id="a", concept_id="c1", segments=("p", "a")),
                    LexicalForm(form_id="a:c2", variety_id="a", concept_id="c2", segments=("k", "a")),
                ),
            ),
            LanguageLexicon(
                variety_id="b",
                name="b",
                forms=(
                    LexicalForm(form_id="b:c1", variety_id="b", concept_id="c1", segments=("f", "a")),
                    LexicalForm(form_id="b:c2", variety_id="b", concept_id="c2", segments=("k", "a")),
                ),
            ),
            LanguageLexicon(
                variety_id="og1",
                name="og1",
                forms=(
                    LexicalForm(form_id="og1:c1", variety_id="og1", concept_id="c1", segments=("f", "a")),
                ),
            ),
            LanguageLexicon(
                variety_id="og2",
                name="og2",
                forms=(
                    LexicalForm(form_id="og2:c1", variety_id="og2", concept_id="c1", segments=("f", "a")),
                ),
            ),
        ),
        newick="(((a,b)ab,og1)mid,og2)root;",
    )


def test_critic_hard_defect_invalid_proto_symbol_commitment_null_boundary_and_orphaned_span(
    tmp_path: Path,
) -> None:
    assert DefectCategory.INVALID_PROTO_SYMBOL_COMMITMENT.value in REAL_RUN_DEFECT_CATEGORIES
    assert DefectCategory.UNANIMOUS_OUTGROUP_CONTRADICTION.value in REAL_RUN_DEFECT_CATEGORIES

    payload = _two_child_with_outgroups_payload()
    in_beams = (
        make_leaf_beam(payload.lexicons[0], beam_width=5),
        make_leaf_beam(payload.lexicons[1], beam_width=5),
    )

    # Synthetic B09 Polynesian '*null' + B09 Burmish '*+' + orphaned span_disposition
    with tolerant_legacy_deserialization():
        inv = CommittedProtoInventory(
            request=CommitProtoInventoryArgs(
                node_id="ab",
                child_node_ids=("a", "b"),
                commitments=(
                    CorrespondenceCommitment(
                        set_id="csu-null",
                        reflexes=("p", None),
                        support=1,
                        proto_segment="null",
                        confidence=0.9,
                        rationale="Legacy literal null bug.",
                    ),
                    CorrespondenceCommitment(
                        set_id="csu-plus",
                        reflexes=("+", None),
                        support=1,
                        proto_segment="+",
                        confidence=0.9,
                        rationale="Legacy boundary commitment bug.",
                    ),
                    CorrespondenceCommitment(
                        set_id="csu-ok-del",
                        reflexes=("k", None),
                        support=1,
                        proto_segment=None,
                        confidence=0.9,
                        rationale="Legitimate JSON null deletion.",
                        directionality_rationale="Deletion in b.",
                    ),
                ),
                span_dispositions=(
                    SpanDisposition(
                        concept_id="c1",
                        peripheral_span_id="pspan-stale000000",
                        action="drop",
                        rationale="Stale span ID from shifted tuple.",
                    ),
                ),
                residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
                residue_witness_child_id="a",
                summary="Synthetic B09 corruption fixture.",
            )
        )

    step = ReconstructionStep(
        parent_node_id="ab",
        child_node_ids=("a", "b"),
        input_beams=in_beams,
        output_beam=NodeBeamState(
            node_id="ab",
            beam_width=5,
            distributions=(
                ConceptCandidateDistribution(
                    concept_id="c1",
                    candidates=(_cand("ab:c1:0", ("null", "+", "a")),),
                ),
            ),
        ),
        assembly_reports=(
            ConceptAssemblyReport(
                concept_id="c1",
                alignment_id="aln1",
                assembled_segments=("null", "+", "a"),
                column_count=3,
                unaccounted_column_count=0,
                columns=(
                    ColumnResolution(column_index=0, reflexes=("p", None), set_id="csu-null", proto_segment="null", resolved_by="set"),
                    ColumnResolution(column_index=1, reflexes=("+", None), set_id="csu-plus", proto_segment="+", resolved_by="set"),
                    ColumnResolution(column_index=2, reflexes=("a", "a"), set_id="csu-a", proto_segment="a", resolved_by="set"),
                ),
            ),
        ),
        diagnostics=_make_diagnostics(assembled_column_count=3, unaccounted_column_count=0, unaccounted_column_rate=0.0),
    )
    traj = _make_trajectory(
        trajectory_id="t1",
        run_id="r_inv",
        node_id="ab",
        child_ids=("a", "b"),
        committed_reconstruction=inv,
        reconstruction_step=step,
    )
    run_dir = _write_run(tmp_path, "invalid_sym_run", "r_inv", [traj])
    audit = audit_run_directory(run_dir, payload=payload)

    inv_defects = [
        d
        for d in audit["defects"]
        if d["category"] == DefectCategory.INVALID_PROTO_SYMBOL_COMMITMENT.value
    ]
    kinds = {d["violation_kind"] for d in inv_defects}
    assert kinds == {
        "literal_gap_spelling",
        "boundary_token_commitment",
        "orphaned_span_disposition",
    }
    assert audit["defect_counts_by_category"]["invalid_proto_symbol_commitment"] == 3
    # Legitimate None deletion csu-ok-del must NOT be flagged!
    for d in inv_defects:
        assert "csu-ok-del" not in d["set_ids"]

    # Non-orphaned SpanDisposition matching actual span columns resolved by residue_disposition must NOT fire!
    live_cols = (
        ColumnResolution(column_index=0, reflexes=("ʔ", None), proto_segment=None, resolved_by="residue_disposition"),
        ColumnResolution(column_index=1, reflexes=("+", None), proto_segment=None, resolved_by="residue_disposition"),
        ColumnResolution(column_index=2, reflexes=("p", "p"), set_id="csu-p", proto_segment="p", resolved_by="set"),
        ColumnResolution(column_index=3, reflexes=("a", "a"), set_id="csu-a", proto_segment="a", resolved_by="set"),
    )
    live_spans = identify_peripheral_spans(
        "c1", ("a", "b"), [c.reflexes for c in live_cols], resolved_by_column=None
    )
    assert len(live_spans) == 1
    clean_inv = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="ab",
            child_node_ids=("a", "b"),
            commitments=(
                CorrespondenceCommitment(set_id="csu-p", reflexes=("p", "p"), support=1, proto_segment="p", confidence=1.0, rationale="id"),
                CorrespondenceCommitment(set_id="csu-a", reflexes=("a", "a"), support=1, proto_segment="a", confidence=1.0, rationale="id"),
            ),
            span_dispositions=(
                SpanDisposition(
                    concept_id="c1",
                    peripheral_span_id=live_spans[0].peripheral_span_id,
                    action="drop",
                    rationale="Drop Tongan-only prefix.",
                ),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="a",
            summary="Clean applied span disposition.",
        )
    )
    clean_step = step.model_copy(
        update={
            "assembly_reports": (
                ConceptAssemblyReport(
                    concept_id="c1",
                    alignment_id="aln_clean",
                    assembled_segments=("p", "a"),
                    column_count=4,
                    unaccounted_column_count=0,
                    columns=live_cols,
                ),
            )
        }
    )
    clean_traj = _make_trajectory(
        trajectory_id="t_clean",
        run_id="r_clean",
        node_id="ab",
        child_ids=("a", "b"),
        committed_reconstruction=clean_inv,
        reconstruction_step=clean_step,
    )
    clean_dir = _write_run(tmp_path, "clean_span_run", "r_clean", [clean_traj])
    clean_audit = audit_run_directory(clean_dir, payload=payload)
    assert clean_audit["defect_counts_by_category"]["invalid_proto_symbol_commitment"] == 0


def test_critic_hard_defect_unanimous_outgroup_contradiction_and_zero_false_positives(
    tmp_path: Path,
) -> None:
    payload = _two_child_with_outgroups_payload()
    in_beams = (
        make_leaf_beam(payload.lexicons[0], beam_width=5),
        make_leaf_beam(payload.lexicons[1], beam_width=5),
    )
    base_step = ReconstructionStep(
        parent_node_id="ab",
        child_node_ids=("a", "b"),
        input_beams=in_beams,
        output_beam=NodeBeamState(
            node_id="ab",
            beam_width=5,
            distributions=(
                ConceptCandidateDistribution(concept_id="c1", candidates=(_cand("ab:c1:0", ("p", "a")),)),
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
                    ColumnResolution(column_index=0, reflexes=("p", "f"), set_id="csu-pf", proto_segment="p", resolved_by="set"),
                    ColumnResolution(column_index=1, reflexes=("a", "a"), set_id="csu-aa", proto_segment="a", resolved_by="set"),
                ),
            ),
        ),
        diagnostics=_make_diagnostics(assembled_column_count=2, unaccounted_column_count=0, unaccounted_column_rate=0.0),
    )

    def _survey_msg(outgroup_reflexes: list[dict[str, Any]]) -> tuple[LLMMessage, ...]:
        return (
            LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="c_surv",
                        name="summarize_correspondences",
                        arguments={"reading": "local"},
                    ),
                ),
            ),
            LLMMessage(
                role=MessageRole.TOOL,
                tool_call_id="c_surv",
                name="summarize_correspondences",
                content=json.dumps(
                    {
                        "ok": True,
                        "result": {
                            "reading": "local",
                            "sets": [
                                {
                                    "set_id": "csu-pf",
                                    "segments": ["p", "f"],
                                    "example_concept_ids": ["c1"],
                                }
                            ],
                            "outgroup_reflexes": outgroup_reflexes,
                        },
                    }
                ),
            ),
        )

    def _run_case(
        case_name: str,
        *,
        outgroup_reflexes: list[dict[str, Any]],
        dir_rationale: str | None = None,
        node_id: str = "ab",
        proto_seg: str = "p",
    ) -> dict[str, Any]:
        inv = CommittedProtoInventory(
            request=CommitProtoInventoryArgs(
                node_id=node_id,
                child_node_ids=("a", "b"),
                commitments=(
                    CorrespondenceCommitment(
                        set_id="csu-pf",
                        reflexes=("p", "f"),
                        support=1,
                        proto_segment=proto_seg,
                        confidence=0.9,
                        rationale="Stop chosen.",
                        directionality_rationale=dir_rationale,
                    ),
                    CorrespondenceCommitment(
                        set_id="csu-aa",
                        reflexes=("a", "a"),
                        support=1,
                        proto_segment="a",
                        confidence=1.0,
                        rationale="Identity.",
                    ),
                ),
                residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
                residue_witness_child_id="a",
                summary=case_name,
            )
        )
        step = base_step.model_copy(update={"parent_node_id": node_id})
        traj = _make_trajectory(
            trajectory_id=f"t_{case_name}",
            run_id=f"r_{case_name}",
            node_id=node_id,
            child_ids=("a", "b"),
            committed_reconstruction=inv,
            reconstruction_step=step,
            messages=_survey_msg(outgroup_reflexes),
        )
        run_dir = _write_run(tmp_path, case_name, f"r_{case_name}", [traj])
        return audit_run_directory(run_dir, payload=payload)

    # 1. TRUE POSITIVE: unanimous outgroups og1, og2 show 'f', model picks '*p' without override rationale -> FIRES!
    tp_audit = _run_case(
        "tp_unanimous",
        outgroup_reflexes=[
            {
                "set_id": "csu-pf",
                "reflexes": [
                    {
                        "segment": "f",
                        "node_ids": ["og1", "og2"],
                        "columns": 2,
                        "node_relations": {"og1": "outgroup", "og2": "outgroup"},
                    }
                ],
            }
        ],
        dir_rationale="Preferred stop over fricative.",
    )
    assert tp_audit["defect_counts_by_category"]["unanimous_outgroup_contradiction"] == 1
    d = tp_audit["defects"][0]
    assert d["chosen_proto_segment"] == "p"
    assert d["outgroup_unanimous_segment"] == "f"
    assert d["outgroup_node_ids"] == ["og1", "og2"]

    # 2. NEGATIVE CONTROL: explicit parallel innovation / borrowing rationale -> 0 defects!
    override_audit = _run_case(
        "ctrl_override_rationale",
        outgroup_reflexes=[
            {
                "set_id": "csu-pf",
                "reflexes": [{"segment": "f", "node_ids": ["og1", "og2"], "columns": 2}],
            }
        ],
        dir_rationale="Outgroups underwent parallel innovation (*p > f) via areal drift.",
    )
    assert override_audit["defect_counts_by_category"]["unanimous_outgroup_contradiction"] == 0

    # 3. NEGATIVE CONTROL: outgroups sound-shifted to a third unrelated segment 'b' -> 0 defects!
    shifted_audit = _run_case(
        "ctrl_shifted_outgroup",
        outgroup_reflexes=[
            {
                "set_id": "csu-pf",
                "reflexes": [{"segment": "b", "node_ids": ["og1", "og2"], "columns": 2}],
            }
        ],
    )
    assert shifted_audit["defect_counts_by_category"]["unanimous_outgroup_contradiction"] == 0

    # 4. NEGATIVE CONTROL: split outgroups (og1='f', og2='p' OR og1='f', og2='b') -> 0 defects!
    split_audit = _run_case(
        "ctrl_split_outgroup",
        outgroup_reflexes=[
            {
                "set_id": "csu-pf",
                "reflexes": [
                    {"segment": "f", "node_ids": ["og1"], "columns": 1},
                    {"segment": "b", "node_ids": ["og2"], "columns": 1},
                ],
            }
        ],
    )
    assert split_audit["defect_counts_by_category"]["unanimous_outgroup_contradiction"] == 0

    # 5. NEGATIVE CONTROL: root node (0 external outgroups!) -> 0 defects!
    root_payload = WorkbenchPayload(
        lexicons=payload.lexicons[:2],
        newick="(a,b)root;",
    )
    root_inv = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="root",
            child_node_ids=("a", "b"),
            commitments=(
                CorrespondenceCommitment(set_id="csu-pf", reflexes=("p", "f"), support=1, proto_segment="p", confidence=0.9, rationale="Root."),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="a",
            summary="Root node.",
        )
    )
    root_traj = _make_trajectory(
        trajectory_id="t_root",
        run_id="r_root",
        node_id="root",
        child_ids=("a", "b"),
        committed_reconstruction=root_inv,
        reconstruction_step=base_step.model_copy(update={"parent_node_id": "root"}),
        messages=_survey_msg(
            [
                {
                    "set_id": "csu-pf",
                    "reflexes": [{"segment": "f", "node_ids": ["a"], "columns": 1, "node_relations": {"a": "descendant"}}],
                }
            ]
        ),
    )
    root_dir = _write_run(tmp_path, "ctrl_root", "r_root", [root_traj])
    root_audit = audit_run_directory(root_dir, payload=root_payload)
    assert root_audit["defect_counts_by_category"]["unanimous_outgroup_contradiction"] == 0


def test_critic_non_blocking_advisory_warnings_never_enter_defect_count(
    tmp_path: Path,
) -> None:
    assert set(REAL_RUN_ADVISORY_CATEGORIES) == {
        AdvisoryWarningCategory.UNADDRESSED_STRONG_CONTEXT_SPLIT.value,
        AdvisoryWarningCategory.COMMITMENT_SLICED_PERIPHERAL_SPAN.value,
    }
    payload = _two_child_with_outgroups_payload()
    in_beams = (
        make_leaf_beam(payload.lexicons[0], beam_width=5),
        make_leaf_beam(payload.lexicons[1], beam_width=5),
    )
    # 1. Strong context_association_pairs (10/10 vs 0/10 -> p = 1/184756 < 0.01) with 0 conditioned commitments
    # 2. Commitment-sliced peripheral span: ('ʔ', None) committed as 'set' while ('o', None) & ('+', None) stay residue_policy!
    survey_msg = (
        LLMMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=(
                LLMToolCall(
                    call_id="c_surv_adv",
                    name="summarize_correspondences",
                    arguments={"reading": "recurrence"},
                ),
            ),
        ),
        LLMMessage(
            role=MessageRole.TOOL,
            tool_call_id="c_surv_adv",
            name="summarize_correspondences",
            content=json.dumps(
                {
                    "ok": True,
                    "result": {
                        "reading": "recurrence",
                        "sets": [],
                        "context_association_pairs": [
                            {
                                "set_ids": ["csp-1", "csp-2"],
                                "segments": [["t", "s"], ["t", "t"]],
                                "supports": [10, 10],
                                "side": "right",
                                "token": "i",
                                "with_token": [10, 0],
                                "tested_token_count": 3,
                            }
                        ],
                    },
                }
            ),
        ),
    )
    inv = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="ab",
            child_node_ids=("a", "b"),
            commitments=(
                CorrespondenceCommitment(set_id="csu-glottal", reflexes=("ʔ", None), support=1, proto_segment="ʔ", confidence=0.9, rationale="glottal"),
                CorrespondenceCommitment(set_id="csu-p", reflexes=("p", "p"), support=1, proto_segment="p", confidence=1.0, rationale="id"),
                CorrespondenceCommitment(set_id="csu-a", reflexes=("a", "a"), support=1, proto_segment="a", confidence=1.0, rationale="id"),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="a",
            summary="Advisory warning fixture.",
        )
    )
    step = ReconstructionStep(
        parent_node_id="ab",
        child_node_ids=("a", "b"),
        input_beams=in_beams,
        output_beam=NodeBeamState(
            node_id="ab",
            beam_width=5,
            distributions=(
                ConceptCandidateDistribution(
                    concept_id="c1",
                    candidates=(_cand("ab:c1:0", ("ʔ", "o", "+", "p", "a")),),
                ),
            ),
        ),
        assembly_reports=(
            ConceptAssemblyReport(
                concept_id="c1",
                alignment_id="aln_adv",
                assembled_segments=("ʔ", "o", "+", "p", "a"),
                column_count=5,
                unaccounted_column_count=2,
                columns=(
                    ColumnResolution(column_index=0, reflexes=("ʔ", None), set_id="csu-glottal", proto_segment="ʔ", resolved_by="set"),
                    ColumnResolution(column_index=1, reflexes=("o", None), proto_segment="o", resolved_by="residue_policy"),
                    ColumnResolution(column_index=2, reflexes=("+", None), proto_segment="+", resolved_by="residue_policy"),
                    ColumnResolution(column_index=3, reflexes=("p", "p"), set_id="csu-p", proto_segment="p", resolved_by="set"),
                    ColumnResolution(column_index=4, reflexes=("a", "a"), set_id="csu-a", proto_segment="a", resolved_by="set"),
                ),
            ),
        ),
        diagnostics=_make_diagnostics(assembled_column_count=5, unaccounted_column_count=2, unaccounted_column_rate=0.4),
    )
    traj = _make_trajectory(
        trajectory_id="t_adv",
        run_id="r_adv",
        node_id="ab",
        child_ids=("a", "b"),
        committed_reconstruction=inv,
        reconstruction_step=step,
        messages=survey_msg,
    )
    run_dir = _write_run(tmp_path, "advisory_run", "r_adv", [traj])
    audit = audit_run_directory(run_dir, payload=payload)

    # Hard defect count MUST be 0 — advisories NEVER inflate defect_count!
    assert audit["total_defect_count"] == 0
    assert audit["nodes"]["ab"]["defect_count"] == 0
    assert audit["total_advisory_warning_count"] == 2
    assert audit["nodes"]["ab"]["advisory_warning_count"] == 2
    adv_cats = {w["category"] for w in audit["advisory_warnings"]}
    assert adv_cats == {
        AdvisoryWarningCategory.UNADDRESSED_STRONG_CONTEXT_SPLIT.value,
        AdvisoryWarningCategory.COMMITMENT_SLICED_PERIPHERAL_SPAN.value,
    }
    assert audit["advisory_warning_counts_by_category"]["unaddressed_strong_context_split"] == 1
    assert audit["advisory_warning_counts_by_category"]["commitment_sliced_peripheral_span"] == 1


# ===========================================================================
# 4. Additive --units-v2 and --strict-internal modes on tools/oracle_ceiling.py
# ===========================================================================


def _partial_cognacy_payload(*, include_internal_binding: bool) -> WorkbenchPayload:
    """3-level tree `((a,b)ab,c)root` with partial-cognate prefixes and optional intermediate binding."""
    def _slice_mem(mid: str, cog: str, idxs: tuple[int, ...]) -> CognateMembership:
        return CognateMembership(
            membership_id=mid,
            cognate_set_id=cog,
            scope=CognateMembershipScope.SEGMENT_SLICE,
            interpretation=CognateMembershipInterpretation.PARTIAL_COGNATE,
            segment_indices=idxs,
            slice_unit="morpheme",
            provenance=CognateMembershipProvenance(
                source_table="CognateTable", source_row=1, source_cognateset_id=cog
            ),
        )

    lex_a = LanguageLexicon(
        variety_id="a",
        name="a",
        forms=(
            LexicalForm(
                form_id="a:c1",
                variety_id="a",
                concept_id="c1",
                segments=("m", "a", "+", "p", "a"),
                cognate_memberships=(
                    _slice_mem("ma1", "pref1", (0, 1)),
                    _slice_mem("ma2", "stem1", (3, 4)),
                ),
            ),
            LexicalForm(
                form_id="a:c2",
                variety_id="a",
                concept_id="c2",
                segments=("p", "i"),
                cognate_set_id="stem2",
            ),
        ),
    )
    lex_b = LanguageLexicon(
        variety_id="b",
        name="b",
        forms=(
            LexicalForm(
                form_id="b:c1",
                variety_id="b",
                concept_id="c1",
                segments=("p", "a"),
                cognate_memberships=(_slice_mem("mb1", "stem1", (0, 1)),),
            ),
            LexicalForm(
                form_id="b:c2",
                variety_id="b",
                concept_id="c2",
                segments=("p", "i"),
                cognate_set_id="stem2",
            ),
        ),
    )
    lex_c = LanguageLexicon(
        variety_id="c",
        name="c",
        forms=(
            LexicalForm(
                form_id="c:c1",
                variety_id="c",
                concept_id="c1",
                segments=("k", "a"),
                cognate_memberships=(_slice_mem("mc1", "stem1", (0, 1)),),
            ),
            LexicalForm(
                form_id="c:c2",
                variety_id="c",
                concept_id="c2",
                segments=("k", "i"),
                cognate_set_id="stem2",
            ),
        ),
    )
    bindings: list[HistoricalFormBinding] = [
        HistoricalFormBinding(
            node_id="root",
            role=HistoricalFormRole.TARGET,
            source_variety_id="gold:root",
            forms=(
                LexicalForm(form_id="root:c1", variety_id="root", concept_id="c1", segments=("k", "a")),
                LexicalForm(form_id="root:c2", variety_id="root", concept_id="c2", segments=("k", "i")),
            ),
        )
    ]
    if include_internal_binding:
        bindings.append(
            HistoricalFormBinding(
                node_id="ab",
                role=HistoricalFormRole.TARGET,
                source_variety_id="gold:ab",
                forms=(
                    LexicalForm(form_id="ab:c1", variety_id="ab", concept_id="c1", segments=("t", "a")),
                    LexicalForm(form_id="ab:c2", variety_id="ab", concept_id="c2", segments=("t", "i")),
                ),
            )
        )
    return WorkbenchPayload(
        lexicons=(lex_a, lex_b, lex_c),
        newick="((a,b)ab,c)root;",
        historical_form_bindings=tuple(bindings),
    )


def test_oracle_ceiling_units_v2_and_strict_internal_modes() -> None:
    oc = _oracle_module()

    # 1. Without internal binding at 'ab':
    #    - Legacy (strict_internal=False) leaks root gold (*k) into 'ab', writing rules at 'ab' (a: m>Ø, p>k; b: p>k -> 3 rules).
    #    - strict_internal=True forbids root gold leakage to 'ab': 'ab' is recorded as unattested and writes 0 rules!
    p_no_ab = _partial_cognacy_payload(include_internal_binding=False)
    legacy_cf = oc.measure(p_no_ab, 5, oracle="context_free")
    strict_cf = oc.measure(p_no_ab, 5, oracle="context_free", strict_internal=True)
    assert legacy_cf.strict_internal is False
    assert legacy_cf.strict_internal_unattested_nodes == ()
    assert legacy_cf.rules_written == 3  # a: m>Ø & p>k, b: p>k at 'ab' (leaked root gold!)
    assert strict_cf.strict_internal is True
    assert strict_cf.strict_internal_unattested_nodes == ("ab",)
    assert strict_cf.rules_written < legacy_cf.rules_written
    assert strict_cf.rules_written == 2  # ONLY ab->root writes m>Ø and p>k; 'ab' itself stayed gold-free!

    # 2. With intermediate binding at 'ab' (*t vs root *k):
    #    - strict_internal=True fits 'ab' against its OWN binding (*t), not root (*k)!
    p_with_ab = _partial_cognacy_payload(include_internal_binding=True)
    strict_ab = oc.measure(
        p_with_ab, 5, oracle="context_free", gold_node_id="ab", strict_internal=True
    )
    assert strict_ab.strict_internal_unattested_nodes == ()
    assert strict_ab.beam_exact == 2
    assert strict_ab.top_exact >= 1
    strict_ab_asm = oc.measure(
        p_with_ab,
        5,
        oracle="assembly",
        gold_node_id="ab",
        units_v2=True,
        strict_internal=True,
    )
    assert strict_ab_asm.strict_internal_unattested_nodes == ()
    assert strict_ab_asm.top_exact == 2
    strict_root_with_ab = oc.measure(
        p_with_ab, 5, oracle="context_free", strict_internal=True
    )
    assert strict_root_with_ab.strict_internal_unattested_nodes == ()
    assert strict_root_with_ab.beam_exact == 2

    # 3. units-v2 assembly aligns partial cognates (cog:stem1) cleanly and marks evidence_contract="units-v2"
    asm_v2 = oc.measure(p_no_ab, 5, oracle="assembly", units_v2=True)
    assert asm_v2.units_v2 is True
    assert asm_v2.evidence_contract == "units-v2"
    assert asm_v2.as_dict()["evidence_contract"] == "units-v2"
    assert asm_v2.top_exact == 2

    asm_v2_strict = oc.measure(
        p_no_ab, 5, oracle="assembly", units_v2=True, strict_internal=True
    )
    assert asm_v2_strict.units_v2 is True
    assert asm_v2_strict.strict_internal is True
    assert asm_v2_strict.strict_internal_unattested_nodes == ("ab",)
    assert asm_v2_strict.top_exact == 2


def test_oracle_ceiling_cli_units_v2_and_strict_internal_on_fixture() -> None:
    script = str(REPO_ROOT / "tools" / "oracle_ceiling.py")

    help_proc = subprocess.run(
        [sys.executable, script, "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--units-v2" in help_proc.stdout
    assert "--strict-internal" in help_proc.stdout

    proc = subprocess.run(
        [
            sys.executable,
            script,
            str(POLY_FIXTURE),
            "--oracle",
            "assembly",
            "--units-v2",
            "--strict-internal",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    blob = json.loads(proc.stdout)
    assert blob["evidence_contract"] == "units-v2"
    assert blob["units_v2"] is True
    assert blob["strict_internal"] is True
    assert len(blob["strict_internal_unattested_nodes"]) == 6
    assert "proto_polynesian" not in blob["strict_internal_unattested_nodes"]
    assert blob["evaluated_concepts"] == 46
