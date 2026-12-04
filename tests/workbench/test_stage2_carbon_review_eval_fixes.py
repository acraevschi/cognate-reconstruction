"""Regression tests for Stage 2 Carbon Review #2 evaluation/critic/oracle fixes (P1 #2, P2 #4, P2 #6, P2 #7, P2 #8)."""

from __future__ import annotations

from datetime import UTC, datetime
import importlib.util
import json
import math
from pathlib import Path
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
    DefectCategory,
    audit_run_directory,
)
from cognate_reconstruction.evaluation.forward import (
    compute_corpus_contrast_equivalence,
)
from cognate_reconstruction.rules.engine import RuleEngine
from cognate_reconstruction.schemas.beam import (
    CandidateDerivation,
    ConceptCandidateDistribution,
    NodeBeamState,
    ReconstructionCandidate,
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
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.traversal import (
    ReconstructionDiagnostics,
    ReconstructionStep,
)
from cognate_reconstruction.traversal.beam import make_leaf_beam
from tools.real_family_benchmark_probe import (
    DETERMINISTIC_CEILINGS_TONES_INTACT,
    _legacy_peripheral_span_id,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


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


def _write_run(
    tmp_path: Path, name: str, run_id: str, trajectories: list[AgentTrajectory]
) -> Path:
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [t.model_dump_json(exclude_computed_fields=True) for t in trajectories]
    (run_dir / "trajectories.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "run_summary.json").write_text(
        json.dumps({"run_id": run_id, "status": "completed"}), encoding="utf-8"
    )
    return run_dir


def _tool_pair(
    call_id: str, name: str, arguments: dict[str, Any], result: dict[str, Any]
) -> tuple[LLMMessage, LLMMessage]:
    return (
        LLMMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=(LLMToolCall(call_id=call_id, name=name, arguments=arguments),),
        ),
        LLMMessage(
            role=MessageRole.TOOL,
            tool_call_id=call_id,
            name=name,
            content=json.dumps({"ok": True, "result": result}),
        ),
    )


def _outgroup_payload() -> WorkbenchPayload:
    return WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="a",
                name="a",
                forms=(
                    LexicalForm(form_id="a:c1", variety_id="a", concept_id="c1", segments=("p", "a")),
                    LexicalForm(form_id="a:c2", variety_id="a", concept_id="c2", segments=("p", "i")),
                ),
            ),
            LanguageLexicon(
                variety_id="b",
                name="b",
                forms=(
                    LexicalForm(form_id="b:c1", variety_id="b", concept_id="c1", segments=("f", "a")),
                    LexicalForm(form_id="b:c2", variety_id="b", concept_id="c2", segments=("f", "i")),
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
                    LexicalForm(form_id="og2:c1", variety_id="og2", concept_id="c1", segments=("a",)),
                ),
            ),
        ),
        newick="(((a,b)ab,og1)mid,og2)root;",
    )


# ===========================================================================
# 1. [P1 #2] critic.py: unanimous_outgroup_contradiction fixes
# ===========================================================================


def test_p1_2a_conditioned_split_does_not_false_fire_unanimous_outgroup_contradiction(
    tmp_path: Path,
) -> None:
    payload = _outgroup_payload()
    in_beams = (
        make_leaf_beam(payload.lexicons[0], beam_width=5),
        make_leaf_beam(payload.lexicons[1], beam_width=5),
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
                    concept_id="c1", candidates=(_cand("ab:c1:0", ("f", "a")),)
                ),
                ConceptCandidateDistribution(
                    concept_id="c2", candidates=(_cand("ab:c2:0", ("p", "i")),)
                ),
            ),
        ),
        assembly_reports=(
            ConceptAssemblyReport(
                concept_id="c1",
                alignment_id="aln1",
                assembled_segments=("f", "a"),
                column_count=2,
                unaccounted_column_count=0,
                columns=(
                    ColumnResolution(column_index=0, reflexes=("p", "f"), set_id="csu-pf", proto_segment="f", resolved_by="set"),
                    ColumnResolution(column_index=1, reflexes=("a", "a"), set_id="csu-aa", proto_segment="a", resolved_by="set"),
                ),
            ),
            ConceptAssemblyReport(
                concept_id="c2",
                alignment_id="aln2",
                assembled_segments=("p", "i"),
                column_count=2,
                unaccounted_column_count=0,
                columns=(
                    ColumnResolution(column_index=0, reflexes=("p", "f"), set_id="csu-pf", proto_segment="p", resolved_by="conditioned_set"),
                    ColumnResolution(column_index=1, reflexes=("i", "i"), set_id="csu-ii", proto_segment="i", resolved_by="set"),
                ),
            ),
        ),
        diagnostics=_make_diagnostics(
            assembled_column_count=4, unaccounted_column_count=0, unaccounted_column_rate=0.0
        ),
    )

    messages = (
        *_tool_pair(
            "c_surv",
            "summarize_correspondences",
            {"reading": "local"},
            {
                "reading": "local",
                "sets": [
                    {"set_id": "csu-pf", "segments": ["p", "f"], "example_concept_ids": ["c1", "c2"]}
                ],
                "outgroup_reflexes": [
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
            },
        ),
        *_tool_pair(
            "c_pol",
            "polarize",
            {"set_id": "csu-pf", "correspondence": ["p", "f"]},
            {
                "set_id": "csu-pf",
                "correspondence": ["p", "f"],
                "nodes": [
                    {"node_id": "og1", "relation": "outgroup", "observations": [{"segment": "f", "count": 2}]},
                    {"node_id": "og2", "relation": "outgroup", "observations": [{"segment": "f", "count": 2}]},
                ],
                "witnesses": [],
            },
        ),
    )

    # Valid conditioned split: default -> *f (matches outgroups), `_ i` -> *p (no override keywords needed).
    inv = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="ab",
            child_node_ids=("a", "b"),
            commitments=(
                CorrespondenceCommitment(
                    set_id="csu-pf",
                    reflexes=("p", "f"),
                    support=1,
                    proto_segment="f",
                    confidence=0.9,
                    rationale="Matches unanimous outgroup f in default environment.",
                ),
                CorrespondenceCommitment(
                    set_id="csu-pf",
                    reflexes=("p", "f"),
                    support=1,
                    proto_segment="p",
                    conditioning="_ i",
                    confidence=0.9,
                    rationale="High-vowel split before i.",
                ),
                CorrespondenceCommitment(
                    set_id="csu-aa", reflexes=("a", "a"), support=1, proto_segment="a", confidence=1.0, rationale="id"
                ),
                CorrespondenceCommitment(
                    set_id="csu-ii", reflexes=("i", "i"), support=1, proto_segment="i", confidence=1.0, rationale="id"
                ),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="a",
            summary="Conditioned split fixture.",
        )
    )
    traj = _make_trajectory(
        trajectory_id="t_cond",
        run_id="r_cond",
        node_id="ab",
        child_ids=("a", "b"),
        committed_reconstruction=inv,
        reconstruction_step=step,
        messages=messages,
    )
    run_dir = _write_run(tmp_path, "cond_split_run", "r_cond", [traj])
    audit = audit_run_directory(run_dir, payload=payload)
    assert audit["defect_counts_by_category"]["unanimous_outgroup_contradiction"] == 0

    # Control: if the UNCONDITIONED claim itself contradicts unanimous outgroup *f -> MUST still fire!
    bad_inv = inv.model_copy(
        update={
            "request": inv.request.model_copy(
                update={
                    "commitments": (
                        CorrespondenceCommitment(
                            set_id="csu-pf",
                            reflexes=("p", "f"),
                            support=1,
                            proto_segment="p",
                            confidence=0.9,
                            rationale="Chose stop everywhere.",
                        ),
                        *inv.request.commitments[1:],
                    )
                }
            )
        }
    )
    bad_traj = traj.model_copy(
        update={"run_id": "r_cond_bad", "committed_reconstruction": bad_inv}
    )
    bad_dir = _write_run(tmp_path, "cond_split_bad_run", "r_cond_bad", [bad_traj])
    bad_audit = audit_run_directory(bad_dir, payload=payload)
    assert bad_audit["defect_counts_by_category"]["unanimous_outgroup_contradiction"] == 1


def test_p1_2b_gapped_outgroup_presence_absence_no_false_positive_and_true_positive_kept(
    tmp_path: Path,
) -> None:
    payload = _outgroup_payload()
    in_beams = (
        make_leaf_beam(payload.lexicons[0], beam_width=5),
        make_leaf_beam(payload.lexicons[1], beam_width=5),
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
                    concept_id="c1", candidates=(_cand("ab:c1:0", ("a",)),)
                ),
            ),
        ),
        assembly_reports=(
            ConceptAssemblyReport(
                concept_id="c1",
                alignment_id="aln1",
                assembled_segments=("a",),
                column_count=2,
                unaccounted_column_count=0,
                columns=(
                    ColumnResolution(column_index=0, reflexes=("p", None), set_id="csu-p-gap", proto_segment=None, resolved_by="set"),
                    ColumnResolution(column_index=1, reflexes=("a", "a"), set_id="csu-aa", proto_segment="a", resolved_by="set"),
                ),
            ),
        ),
        diagnostics=_make_diagnostics(
            assembled_column_count=2, unaccounted_column_count=0, unaccounted_column_rate=0.0
        ),
    )
    inv = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="ab",
            child_node_ids=("a", "b"),
            commitments=(
                CorrespondenceCommitment(
                    set_id="csu-p-gap",
                    reflexes=("p", None),
                    support=1,
                    proto_segment=None,
                    confidence=0.9,
                    rationale="Reconstruct zero onset (*Ø).",
                    directionality_rationale="Prosthetic p in child a.",
                ),
                CorrespondenceCommitment(
                    set_id="csu-aa", reflexes=("a", "a"), support=1, proto_segment="a", confidence=1.0, rationale="id"
                ),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="a",
            summary="Presence/absence fixture.",
        )
    )

    survey_only_msgs = _tool_pair(
        "c_surv",
        "summarize_correspondences",
        {"reading": "local"},
        {
            "reading": "local",
            "sets": [
                {"set_id": "csu-p-gap", "segments": ["p", None], "example_concept_ids": ["c1"]}
            ],
            "outgroup_reflexes": [
                {
                    "set_id": "csu-p-gap",
                    "reflexes": [
                        {
                            "segment": "p",
                            "node_ids": ["og1"],
                            "columns": 1,
                            "node_relations": {"og1": "outgroup"},
                        }
                    ],
                }
            ],
        },
    )

    # Case 1: polarize observes og1='p' (count=1) AND og2=None (count=3) -> NOT unanimous against *Ø!
    pol_with_gap_msgs = (
        *survey_only_msgs,
        *_tool_pair(
            "c_pol_gap",
            "polarize",
            {"set_id": "csu-p-gap", "correspondence": ["p", None]},
            {
                "set_id": "csu-p-gap",
                "correspondence": ["p", None],
                "nodes": [
                    {"node_id": "og1", "relation": "outgroup", "observations": [{"segment": "p", "count": 1}]},
                    {"node_id": "og2", "relation": "outgroup", "observations": [{"segment": None, "count": 3}]},
                ],
                "witnesses": [],
            },
        ),
    )
    t1 = _make_trajectory(
        trajectory_id="t1", run_id="r1", node_id="ab", child_ids=("a", "b"),
        committed_reconstruction=inv, reconstruction_step=step, messages=pol_with_gap_msgs,
    )
    a1 = audit_run_directory(_write_run(tmp_path, "og_gap_pol", "r1", [t1]), payload=payload)
    assert a1["defect_counts_by_category"]["unanimous_outgroup_contradiction"] == 0

    # Case 2: polarize reports gap via witnesses only -> NOT unanimous against *Ø!
    pol_witness_gap_msgs = _tool_pair(
        "c_pol_w",
        "polarize",
        {"correspondence": ["p", None]},
        {
            "correspondence": ["p", None],
            "nodes": [],
            "witnesses": [
                {"node_id": "og1", "segment": "p"},
                {"node_id": "og2", "segment": None},
            ],
        },
    )
    t2 = _make_trajectory(
        trajectory_id="t2", run_id="r2", node_id="ab", child_ids=("a", "b"),
        committed_reconstruction=inv, reconstruction_step=step, messages=pol_witness_gap_msgs,
    )
    a2 = audit_run_directory(_write_run(tmp_path, "og_gap_witness", "r2", [t2]), payload=payload)
    assert a2["defect_counts_by_category"]["unanimous_outgroup_contradiction"] == 0

    # Case 3: summarize_correspondences.outgroup_reflexes ONLY (no polarize) -> omits None gaps,
    # so it must NOT establish unanimity against *Ø!
    t3 = _make_trajectory(
        trajectory_id="t3", run_id="r3", node_id="ab", child_ids=("a", "b"),
        committed_reconstruction=inv, reconstruction_step=step, messages=survey_only_msgs,
    )
    a3 = audit_run_directory(_write_run(tmp_path, "og_gap_survey_only", "r3", [t3]), payload=payload)
    assert a3["defect_counts_by_category"]["unanimous_outgroup_contradiction"] == 0

    # Case 4 (TRUE POSITIVE): polarize explicitly inspected csu-p-gap and confirmed ZERO None gaps
    # (all aligned outgroups show 'p'), yet model chose *Ø without override rationale -> FIRES!
    pol_no_gap_msgs = (
        *survey_only_msgs,
        *_tool_pair(
            "c_pol_nogap",
            "polarize",
            {"set_id": "csu-p-gap", "correspondence": ["p", None]},
            {
                "set_id": "csu-p-gap",
                "correspondence": ["p", None],
                "nodes": [
                    {"node_id": "og1", "relation": "outgroup", "observations": [{"segment": "p", "count": 2}]},
                    {"node_id": "og2", "relation": "outgroup", "observations": [{"segment": "p", "count": 2}]},
                ],
                "witnesses": [],
            },
        ),
    )
    t4 = _make_trajectory(
        trajectory_id="t4", run_id="r4", node_id="ab", child_ids=("a", "b"),
        committed_reconstruction=inv, reconstruction_step=step, messages=pol_no_gap_msgs,
    )
    a4 = audit_run_directory(_write_run(tmp_path, "og_nogap_tp", "r4", [t4]), payload=payload)
    assert a4["defect_counts_by_category"]["unanimous_outgroup_contradiction"] == 1
    assert a4["defects"][0]["chosen_proto_segment"] is None
    assert a4["defects"][0]["outgroup_unanimous_segment"] == "p"


# ===========================================================================
# 2. [P2 #4] tools/oracle_ceiling.py: cooperative counterfeeding & multi-deletion
# ===========================================================================


def _apply_cascade(rules: list[Any], segments: tuple[str, ...]) -> tuple[str, ...]:
    engine = RuleEngine()
    cur = segments
    for rec_rule in rules:
        form = LexicalForm(
            form_id="child:tmp",
            variety_id="child",
            concept_id="tmp",
            segments=cur,
        )
        cur = engine.apply_rule(rec_rule.rule, [form]).results[0].output_segments
    return cur


def test_p2_4_cooperative_counterfeeding_via_neighbor_rewrite_and_deletion() -> None:
    oc = _oracle_module()

    # 1. Neighbor rewrite cooperation: ka (k > t) + kc (a > i) jointly feed kb (t > s / # _ i).
    forms_rw = {
        "c1": ("k", "a"),
        "c2": ("t", "i"),
        "c3": ("t", "u"),
        "c4": ("p", "a"),
    }
    gold_rw = {
        "c1": ("t", "i"),
        "c2": ("s", "i"),
        "c3": ("t", "u"),
        "c4": ("p", "i"),
    }
    rules_rw = oc.build_contextual_rules("child", forms_rw, gold_rw, cycle_breaking="drop")
    exact_rw = sum(
        1 for cid, segs in forms_rw.items() if _apply_cascade(rules_rw, segs) == gold_rw[cid]
    )
    assert exact_rw == 4, f"Expected 4/4 exact, got {exact_rw}/4 with rules {[r.rule.source for r in rules_rw]}"

    # 2. Neighbor deletion cooperation: ka (k > t) + kc (a > Ø) jointly feed kb (t > s / p _ #).
    forms_del = {
        "c1": ("p", "k", "a"),
        "c2": ("p", "t"),
        "c3": ("p", "t", "u"),
        "c4": ("m", "a"),
    }
    gold_del = {
        "c1": ("p", "t"),
        "c2": ("p", "s"),
        "c3": ("p", "t", "u"),
        "c4": ("m",),
    }
    rules_del = oc.build_contextual_rules("child", forms_del, gold_del, cycle_breaking="drop")
    exact_del = sum(
        1 for cid, segs in forms_del.items() if _apply_cascade(rules_del, segs) == gold_del[cid]
    )
    assert exact_del == 4, f"Expected 4/4 exact, got {exact_del}/4 with rules {[r.rule.source for r in rules_del]}"


def test_p2_4_multi_deletion_context_feeding_apocope_and_apheresis() -> None:
    oc = _oracle_module()

    # 1. 2-segment apocope (n > Ø, m > Ø) feeding p > f / # _ #.
    forms_apoc = {
        "c1": ("p",),
        "c2": ("p", "a"),
        "c3": ("p", "n", "m"),
        "c4": ("k", "n"),
        "c5": ("k", "m"),
    }
    gold_apoc = {
        "c1": ("f",),
        "c2": ("p", "a"),
        "c3": ("p",),
        "c4": ("k",),
        "c5": ("k",),
    }
    rules_apoc = oc.build_contextual_rules("child", forms_apoc, gold_apoc, cycle_breaking="drop")
    exact_apoc = sum(
        1 for cid, segs in forms_apoc.items() if _apply_cascade(rules_apoc, segs) == gold_apoc[cid]
    )
    assert exact_apoc == 5, f"Expected 5/5 exact, got {exact_apoc}/5 with rules {[r.rule.source for r in rules_apoc]}"

    # 2. 2-segment apheresis (n > Ø, m > Ø) feeding p > f / # _.
    forms_aph = {
        "c1": ("p", "a"),
        "c2": ("k", "p", "a"),
        "c3": ("n", "m", "p", "a"),
        "c4": ("n", "u"),
        "c5": ("m", "u"),
    }
    gold_aph = {
        "c1": ("f", "a"),
        "c2": ("k", "p", "a"),
        "c3": ("p", "a"),
        "c4": ("u",),
        "c5": ("u",),
    }
    rules_aph = oc.build_contextual_rules("child", forms_aph, gold_aph, cycle_breaking="drop")
    exact_aph = sum(
        1 for cid, segs in forms_aph.items() if _apply_cascade(rules_aph, segs) == gold_aph[cid]
    )
    assert exact_aph == 5, f"Expected 5/5 exact, got {exact_aph}/5 with rules {[r.rule.source for r in rules_aph]}"


# ===========================================================================
# 3. [P2 #6] tools/real_family_benchmark_probe.py: Burmish oracle_assembly sync
# ===========================================================================


def test_p2_6_deterministic_ceilings_tones_intact_burmish_oracle_assembly_synced() -> None:
    pb = DETERMINISTIC_CEILINGS_TONES_INTACT["proto_burmish"]["oracle_assembly"]
    assert pb["top_exact"] == 49
    assert pb["beam_exact"] == 49
    assert pb["top_exact_rate"] == pytest.approx(49 / 54, abs=1e-5)
    assert pb["beam_exact_rate"] == pytest.approx(49 / 54, abs=1e-5)
    assert pb["commitments_written"] == 527
    assert pb["mean_top_ned"] == pytest.approx(0.040432, abs=1e-6)
    assert pb["mean_beam_ned"] == pytest.approx(0.040432, abs=1e-6)
    assert pb["mean_top_bcubed_f1"] == pytest.approx(0.992593, abs=1e-6)
    assert pb["mean_unaccounted_column_rate"] == pytest.approx(0.0, abs=1e-9)

    bm = DETERMINISTIC_CEILINGS_TONES_INTACT["burmic_provisional_proxy"]["oracle_assembly"]
    assert bm["top_exact"] == 27
    assert bm["beam_exact"] == 27
    assert bm["top_exact_rate"] == pytest.approx(27 / 37, abs=1e-5)
    assert bm["beam_exact_rate"] == pytest.approx(27 / 37, abs=1e-5)
    assert bm["commitments_written"] == 323
    assert bm["mean_top_ned"] == pytest.approx(0.077917, abs=1e-6)
    assert bm["mean_beam_ned"] == pytest.approx(0.077917, abs=1e-6)
    assert bm["mean_top_bcubed_f1"] == pytest.approx(0.976605, abs=1e-6)
    assert bm["mean_unaccounted_column_rate"] == pytest.approx(0.167485, abs=1e-6)


# ===========================================================================
# 4. [P2 #7] critic.py: legacy pspan None hash + multi-report concepts
# ===========================================================================


def test_p2_7_legacy_pspan_none_evidence_column_id_and_multi_report_concept(
    tmp_path: Path,
) -> None:
    payload = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="a",
                name="a",
                forms=(
                    LexicalForm(
                        form_id="a:c1", variety_id="a", concept_id="c1", segments=("ʔ", "+", "p", "a")
                    ),
                ),
            ),
            LanguageLexicon(
                variety_id="b",
                name="b",
                forms=(
                    LexicalForm(
                        form_id="b:c1", variety_id="b", concept_id="c1", segments=("p", "a")
                    ),
                ),
            ),
        ),
        newick="(a,b)root;",
    )
    in_beams = (
        make_leaf_beam(payload.lexicons[0], beam_width=5),
        make_leaf_beam(payload.lexicons[1], beam_width=5),
    )

    # Legacy columns with evidence_column_id=None at cols (0, 1).
    legacy_cols = (
        ColumnResolution(column_index=0, evidence_column_id=None, reflexes=("ʔ", None), proto_segment=None, resolved_by="residue_disposition"),
        ColumnResolution(column_index=1, evidence_column_id=None, reflexes=("+", None), proto_segment=None, resolved_by="residue_disposition"),
        ColumnResolution(column_index=2, evidence_column_id=None, reflexes=("p", "p"), set_id="csu-p", proto_segment="p", resolved_by="set"),
        ColumnResolution(column_index=3, evidence_column_id=None, reflexes=("a", "a"), set_id="csu-a", proto_segment="a", resolved_by="set"),
    )
    legacy_id = _legacy_peripheral_span_id("c1", "prefix", "a", (0, 1), (None, None))

    # Second report for the same concept_id 'c1' WITHOUT the peripheral span (tests multi-report grouping!).
    second_report_same_cid = ConceptAssemblyReport(
        concept_id="c1",
        alignment_id="aln_c1_alt",
        assembled_segments=("p", "a"),
        column_count=2,
        unaccounted_column_count=0,
        columns=(
            ColumnResolution(column_index=0, reflexes=("p", "p"), set_id="csu-p", proto_segment="p", resolved_by="set"),
            ColumnResolution(column_index=1, reflexes=("a", "a"), set_id="csu-a", proto_segment="a", resolved_by="set"),
        ),
    )

    inv = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="root",
            child_node_ids=("a", "b"),
            commitments=(
                CorrespondenceCommitment(set_id="csu-p", reflexes=("p", "p"), support=1, proto_segment="p", confidence=1.0, rationale="id"),
                CorrespondenceCommitment(set_id="csu-a", reflexes=("a", "a"), support=1, proto_segment="a", confidence=1.0, rationale="id"),
            ),
            span_dispositions=(
                SpanDisposition(
                    concept_id="c1",
                    peripheral_span_id=legacy_id,
                    action="drop",
                    rationale="Legacy None-ev_id span disposition on first report.",
                ),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="a",
            summary="Legacy pspan + multi-report fixture.",
        )
    )
    step = ReconstructionStep(
        parent_node_id="root",
        child_node_ids=("a", "b"),
        input_beams=in_beams,
        output_beam=NodeBeamState(
            node_id="root",
            beam_width=5,
            distributions=(
                ConceptCandidateDistribution(concept_id="c1", candidates=(_cand("r:c1:0", ("p", "a")),)),
            ),
        ),
        assembly_reports=(
            ConceptAssemblyReport(
                concept_id="c1",
                alignment_id="aln_c1_primary",
                assembled_segments=("p", "a"),
                column_count=4,
                unaccounted_column_count=0,
                columns=legacy_cols,
            ),
            second_report_same_cid,
        ),
        diagnostics=_make_diagnostics(
            assembled_column_count=6, unaccounted_column_count=0, unaccounted_column_rate=0.0
        ),
    )
    traj = _make_trajectory(
        trajectory_id="t_pspan",
        run_id="r_pspan",
        node_id="root",
        child_ids=("a", "b"),
        committed_reconstruction=inv,
        reconstruction_step=step,
    )
    audit = audit_run_directory(_write_run(tmp_path, "legacy_pspan_run", "r_pspan", [traj]), payload=payload)
    assert audit["defect_counts_by_category"]["invalid_proto_symbol_commitment"] == 0

    # Control: genuinely stale pspan-* still fires orphaned_span_disposition across multi-report concepts!
    stale_inv = inv.model_copy(
        update={
            "request": inv.request.model_copy(
                update={
                    "span_dispositions": (
                        SpanDisposition(
                            concept_id="c1",
                            peripheral_span_id="pspan-deadbeef0000",
                            action="drop",
                            rationale="Orphaned.",
                        ),
                    )
                }
            )
        }
    )
    stale_traj = traj.model_copy(
        update={"run_id": "r_pspan_stale", "committed_reconstruction": stale_inv}
    )
    stale_audit = audit_run_directory(
        _write_run(tmp_path, "stale_pspan_run", "r_pspan_stale", [stale_traj]), payload=payload
    )
    assert stale_audit["defect_counts_by_category"]["invalid_proto_symbol_commitment"] == 1
    assert stale_audit["defects"][0]["violation_kind"] == "orphaned_span_disposition"


# ===========================================================================
# 5. [P2 #8] evaluation/forward.py: empty-pair exact/NED preservation
# ===========================================================================


def test_p2_8_compute_corpus_contrast_equivalence_preserves_empty_pair_exact_and_ned() -> None:
    # 1. Exact () vs () pair
    res = compute_corpus_contrast_equivalence({"c1": ()}, {"c1": ()}, ["c1"])
    assert res["evaluated_concept_count"] == 1
    assert res["missing_prediction_count"] == 0
    assert res["raw_exact_count"] == 1
    assert res["raw_exact_rate"] == pytest.approx(1.0)
    assert res["exact_count"] == 1
    assert res["exact_rate"] == pytest.approx(1.0)
    assert res["mean_edit_distance"] == pytest.approx(0.0)
    assert res["mean_ned"] == pytest.approx(0.0)
    assert res["corpus_bcubed_precision"] == 0.0
    assert res["corpus_bcubed_recall"] == 0.0
    assert res["corpus_bcubed_f1"] == 0.0
    assert res["is_bijective_relabelling"] is False
    assert res["relabel_invariant_corpus_bcubed_f1"] == 0.0
    assert res["relabel_invariant_is_bijective"] is False

    # 2. Mixed empty exact () vs () plus missing prediction None vs () (still 0 corpus columns)
    res_mixed = compute_corpus_contrast_equivalence(
        {"c1": (), "c2": None}, {"c1": (), "c2": ()}, ["c1", "c2"]
    )
    assert res_mixed["evaluated_concept_count"] == 2
    assert res_mixed["missing_prediction_count"] == 1
    assert res_mixed["raw_exact_count"] == 1
    assert res_mixed["raw_exact_rate"] == pytest.approx(0.5)
    assert res_mixed["exact_count"] == 1
    assert res_mixed["exact_rate"] == pytest.approx(0.5)
    assert res_mixed["mean_edit_distance"] == pytest.approx(0.0)
    assert res_mixed["mean_ned"] == pytest.approx(0.0)
    assert res_mixed["is_bijective_relabelling"] is False
    assert res_mixed["relabel_invariant_is_bijective"] is False

    # 3. Missing prediction against empty reference ()
    res_miss = compute_corpus_contrast_equivalence({"c1": None}, {"c1": ()}, ["c1"])
    assert res_miss["evaluated_concept_count"] == 1
    assert res_miss["missing_prediction_count"] == 1
    assert res_miss["raw_exact_count"] == 0
    assert res_miss["raw_exact_rate"] == pytest.approx(0.0)
    assert res_miss["mean_edit_distance"] == pytest.approx(0.0)
    assert res_miss["mean_ned"] == pytest.approx(0.0)

    # 4. Zero evaluated concepts (reference is None) still returns None means and 0 counts
    res_empty = compute_corpus_contrast_equivalence({"c1": ()}, {"c1": None}, ["c1"])
    assert res_empty["evaluated_concept_count"] == 0
    assert res_empty["missing_prediction_count"] == 0
    assert res_empty["raw_exact_count"] == 0
    assert res_empty["raw_exact_rate"] == 0.0
    assert res_empty["mean_edit_distance"] is None
    assert res_empty["mean_ned"] is None
    assert res_empty["mean_word_bcubed_f1"] is None
