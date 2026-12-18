"""Tests for P1/P2 assembly provenance, P3 BeamPolicy, and Q0 byte-identical serializers."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from cognate_reconstruction.agent.context import ALLOWED_REPORT_EXTENSIONS, AgentContext
from cognate_reconstruction.agent.orchestrator import AgentOrchestrator
from cognate_reconstruction.agent.reconstructor import AgenticNodeReconstructor
from cognate_reconstruction.agent.schemas import (
    AssemblyDetail,
    SummarizeCorrespondencesResult,
    TestProtoAssemblyArgs as ProtoAssemblyArgsModel,
    TestProtoAssemblyResult as ProtoAssemblyResultModel,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.inventory_evidence import (
    column_bindings,
    node_inventory,
)
from cognate_reconstruction.agent.tools.proto_assembly import (
    assemble_node,
    test_proto_assembly as run_proto_assembly_tool,
)
from cognate_reconstruction.agent.trajectory import (
    AgentTrajectory,
    TrajectoryDatasetBuilder,
)
from cognate_reconstruction.alignment.correspondence_sets import (
    unit_set_id,
    unit_set_id_map,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.units import evidence_map, source_analyses
from cognate_reconstruction.cli import (
    _parser,
    _provider_and_configuration,
    _with_runtime_metadata,
)
from cognate_reconstruction.evaluation.run import (
    evaluate_run,
    load_result_or_summary,
    step_from_artifact,
)
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.schemas.alignment import (
    ContextAssociationPair,
    ContextAssociationQuery,
    CorrespondenceSet,
)
from cognate_reconstruction.schemas.beam import (
    CandidateDerivation,
    ConceptCandidateDistribution,
    NodeBeamState,
    ReconstructionCandidate,
)
from cognate_reconstruction.schemas.historical import HistoricalFormRole
from cognate_reconstruction.schemas.inventory import (
    ColumnResolution,
    CommittedProtoInventory,
    CompetingChoice,
    ConceptAssemblyReport,
    CorrespondenceCommitment,
    ProtoInventorySpec,
    ResiduePolicy,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.rules import AnchorPolicy
from cognate_reconstruction.traversal.assembler import (
    RESIDUE_COLUMN_CONFIDENCE,
    RESIDUE_COLUMN_LOG_MASS,
    RESIDUE_WITNESS_SECONDARY_PENALTY,
    ColumnOutcome,
    ProtoInventoryAssembler,
    _expand_tied_outcomes,
)
from cognate_reconstruction.traversal.assembly_provenance import (
    summarize_assembly_provenance,
)
from cognate_reconstruction.traversal.beam import (
    TIE_BREAK_EPSILON,
    BeamPolicy,
    beam_to_lexicon,
    make_leaf_beam,
)
from cognate_reconstruction.tree import assign_node_ids, parse_newick, postorder_groups
from cognate_reconstruction.agent.instructions import load_agent_instructions
from tools.real_family_benchmark_probe import load_benchmark_payload

REPO_ROOT = Path(__file__).resolve().parents[2]
B06B_EXP_DIR = REPO_ROOT / "runs/experiments/b06b-polynesian-gemini-b05-benchmark"
B06B_RUN_REL = "runs/polynesian-gemini"
B04_EXP_DIR = REPO_ROOT / "runs/experiments/b04-burmish-gemini-b03-benchmark"
B04_RUN_REL = "runs/burmish-gemini"


def _sha256_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _make_lexicon(variety_id: str, forms_by_concept: dict[str, tuple[str, ...]]) -> LanguageLexicon:
    return LanguageLexicon(
        variety_id=variety_id,
        name=variety_id,
        forms=tuple(
            LexicalForm(
                form_id=f"{variety_id}:{cid}",
                variety_id=variety_id,
                concept_id=cid,
                segments=segs,
            )
            for cid, segs in sorted(forms_by_concept.items())
        ),
    )


def test_v1_v2_and_r04_digests_and_trajectory_schema_invariance() -> None:
    sh_ins = hashlib.sha256(
        load_agent_instructions(inventory_protocol="stored-hypothesis").encode("utf-8")
    ).hexdigest()
    sh_tools = _sha256_json(
        [
            d.model_dump(mode="json")
            for d in default_tool_registry(inventory_protocol="stored-hypothesis").definitions()
        ]
    )
    assert sh_ins == "79b813e15005cacdcfad92a3d7c1633f41ca1417820cd645b78e402199ac3fd0"
    assert sh_tools == "2593562fcad3b6547af064a24934ae015063f83c32fb5bacf9adc969426e8834"

    v2_ins = hashlib.sha256(
        load_agent_instructions(inventory_protocol="stored-hypothesis-v2").encode("utf-8")
    ).hexdigest()
    v2_tools = _sha256_json(
        [
            d.model_dump(mode="json")
            for d in default_tool_registry(inventory_protocol="stored-hypothesis-v2").definitions()
        ]
    )
    assert v2_ins == sh_ins
    assert v2_tools == sh_tools

    full_ins = hashlib.sha256(
        load_agent_instructions(inventory_protocol="full-payload").encode("utf-8")
    ).hexdigest()
    full_tools = _sha256_json(
        [
            d.model_dump(mode="json")
            for d in default_tool_registry(inventory_protocol="full-payload").definitions()
        ]
    )
    assert full_ins == "0911d93640cd77ce774b371c8d4795ace240dfeb7d537515ec68670fb2f8ad83"
    assert full_tools == "7029413673a1791626306b0fae7c282d7b4d1962ff0dbcc51a51850c5e28a4d6"
    assert full_tools != sh_tools

    # ConceptAssemblyReport & ColumnResolution remain unmodified in AgentTrajectory schema.
    traj_schema = AgentTrajectory.model_json_schema()
    defs = traj_schema.get("$defs", {})
    assert "assembly_provenance" not in defs.get("ConceptAssemblyReport", {}).get("properties", {})
    assert "assembly_provenance" not in defs.get("ColumnResolution", {}).get("properties", {})

    # Default CLI args preserve the pinned r04 configuration_sha256 bit-for-bit.
    parser = _parser()
    base_args = parser.parse_args(
        [
            "infer",
            "--input",
            "dummy.json",
            "--model",
            "google/gemini-3-flash-preview",
            "--preset",
            "gemini",
            "--no-preflight",
            "--reasoning-effort",
            "medium",
            "--inventory-protocol",
            "stored-hypothesis",
        ]
    )
    base_args.api_key_env = None
    # Match test_b03_protocol_scaling's r04 configuration settings check.
    _, digest_default, settings_default, _ = _provider_and_configuration(
        SimpleNamespace(
            **{
                **vars(base_args),
                "preset": None,
                "model": "qwen/qwen3.5-35b-a3b",
                "reasoning_effort": None,
                "temperature": 0.0,
                "timeout": 120.0,
                "beam_width": 5,
                "anchor_policy": "advisory",
                "anchor_match_factor": 100.0,
                "max_turns": 24,
                "max_tool_calls": 64,
                "max_total_turns": None,
                "max_total_tool_calls": None,
                "max_run_seconds": None,
                "max_total_cost_usd": None,
                "max_retries": 3,
                "retry_backoff_seconds": 10.0,
                "max_retry_seconds": 300.0,
                "retry_max_delay_seconds": 60.0,
                "allow_truncation_backoff": False,
                "truncation_max_tokens_ceiling": 16384,
                "max_repeated_tool_failures": 3,
                "stall_window_calls": None,
                "max_truncated_responses": 3,
                "reasoning_history": "drop",
                "lm_studio": False,
                "api_base": None,
                "provider_config": None,
                "price_table": None,
            }
        ),
        compatibility_policy="strict-v1",
    )
    assert "normalize_column_outcomes" not in settings_default
    assert "soft_unequal_alternatives" not in settings_default
    assert "expand_single_unit_residue_ties" not in settings_default
    assert "report_extensions" not in settings_default

    # Opt-in CLI flags enter settings and change configuration_sha256.
    opt_args = parser.parse_args(
        [
            "infer",
            "--input",
            "dummy.json",
            "--model",
            "qwen/qwen3.5-35b-a3b",
            "--no-preflight",
            "--reasoning-history",
            "drop",
            "--normalize-column-outcomes",
            "--soft-unequal-alternatives",
            "--expand-single-unit-residue-ties",
            "--report-extension",
            "assembly_provenance",
            "--report-extension",
            "context_association",
        ]
    )
    _, digest_opt, settings_opt, _ = _provider_and_configuration(opt_args)
    assert digest_opt != digest_default
    assert settings_opt["normalize_column_outcomes"] is True
    assert settings_opt["soft_unequal_alternatives"] is True
    assert settings_opt["expand_single_unit_residue_ties"] is True
    assert settings_opt["report_extensions"] == [
        "assembly_provenance",
        "context_association",
    ]


def test_q0_serializers_omit_absent_extensions_and_validate_context_association_models() -> None:
    res_asm = ProtoAssemblyResultModel(validation_call_id="call-1")
    dumped_asm = res_asm.model_dump(mode="json")
    assert "assembly_provenance" not in dumped_asm
    assert "assembly_provenance" not in json.loads(res_asm.model_dump_json())

    res_corr = SummarizeCorrespondencesResult(
        node_ids=("a", "b"),
        alignment_count=0,
        total_set_count=0,
        suppressed_below_min_support=0,
        matched_set_count=0,
        min_support=1,
        sets=(),
    )
    dumped_corr = res_corr.model_dump(mode="json")
    assert "context_association_pairs" not in dumped_corr
    assert "context_association_pair_count" not in dumped_corr

    pair = ContextAssociationPair(
        set_ids=("csp-1", "csp-2"),
        segments=(("k", "t"), ("k", "k")),
        supports=(6, 5),
        side="right",
        token="i",
        with_token=(6, 0),
        tested_token_count=4,
        query=ContextAssociationQuery(segment="k", segment_node_id="a"),
    )
    res_corr_ext = res_corr.model_copy(
        update={
            "context_association_pairs": (pair,),
            "context_association_pair_count": 1,
        }
    )
    dumped_ext = res_corr_ext.model_dump(mode="json")
    assert dumped_ext["context_association_pair_count"] == 1
    assert len(dumped_ext["context_association_pairs"]) == 1

    with pytest.raises(ValueError, match="two distinct sets"):
        ContextAssociationPair(
            set_ids=("csp-1", "csp-1"),
            segments=(("k", "t"), ("k", "t")),
            supports=(3, 3),
            side="left",
            token="#",
            with_token=(2, 1),
            tested_token_count=2,
        )


def test_assembly_provenance_module_is_pure_and_computes_all_structural_facts() -> None:
    module_path = REPO_ROOT / "cognate_reconstruction/traversal/assembly_provenance.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("cognate_reconstruction.agent")
                assert not alias.name.startswith("cognate_reconstruction.evaluation")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("cognate_reconstruction.agent")
            assert not node.module.startswith("cognate_reconstruction.evaluation")

    reports = (
        # Concept-level single-clade pass-through (no alignment columns)
        ConceptAssemblyReport(
            concept_id="c_pass",
            alignment_id="asm:p:c_pass:1",
            assembled_segments=("m", "a"),
            columns=(),
            column_count=0,
        ),
        # Multi-witness core with 2-column peripheral single-witness residue span
        ConceptAssemblyReport(
            concept_id="c_periph",
            alignment_id="asm:p:c_periph:1",
            assembled_segments=("p", "o", "u", "l"),
            columns=(
                ColumnResolution(
                    column_index=0,
                    unit_id="u1",
                    reflexes=("p", "p"),
                    proto_segment="p",
                    resolved_by="set",
                    set_id="csu-p",
                ),
                ColumnResolution(
                    column_index=1,
                    unit_id="u1",
                    reflexes=("o", "o"),
                    proto_segment="o",
                    resolved_by="set",
                    set_id="csu-o",
                ),
                ColumnResolution(
                    column_index=2,
                    unit_id="u1",
                    reflexes=(None, "u"),
                    proto_segment="u",
                    resolved_by="residue_policy",
                ),
                ColumnResolution(
                    column_index=3,
                    unit_id="u1",
                    reflexes=(None, "l"),
                    proto_segment="l",
                    resolved_by="residue_policy",
                ),
            ),
            column_count=4,
            unaccounted_column_count=2,
        ),
        # Multi-witness concept with internal uncommitted gap + disagreeing core -> mix
        ConceptAssemblyReport(
            concept_id="c_mix",
            alignment_id="asm:p:c_mix:1",
            assembled_segments=("h", "u", "v", "i"),
            columns=(
                ColumnResolution(
                    column_index=0,
                    unit_id="u2",
                    reflexes=("h", None),
                    proto_segment="h",
                    resolved_by="set",
                    set_id="csu-h",
                ),
                ColumnResolution(
                    column_index=1,
                    unit_id="u2",
                    reflexes=("u", "i"),
                    proto_segment="u",
                    resolved_by="residue_policy",
                ),
                ColumnResolution(
                    column_index=2,
                    unit_id="u2",
                    reflexes=(None, "v"),
                    proto_segment="v",
                    resolved_by="residue_policy",
                ),
                ColumnResolution(
                    column_index=3,
                    unit_id="u2",
                    reflexes=("i", "i"),
                    proto_segment="i",
                    resolved_by="set",
                    set_id="csu-i",
                ),
            ),
            column_count=4,
            unaccounted_column_count=2,
            cross_branch_assembled=True,
        ),
    )
    recurrence_sets = (
        CorrespondenceSet(
            set_id="csp-ui-test",
            segments=("u", "i"),
            support=3,
            concept_count=3,
        ),
    )

    summary = summarize_assembly_provenance(
        reports,
        ("child_a", "child_b"),
        recurrence_sets=recurrence_sets,
        max_concepts=1,
        max_patterns=2,
    )
    assert summary.total_concept_count == 3
    assert summary.concept_total == 3
    assert len(summary.concepts) == 1
    assert summary.pattern_total == 4
    assert len(summary.uncommitted_patterns) == 2
    assert summary.single_clade_passthrough_concept_count == 1
    assert summary.peripheral_single_witness_span_concept_count == 1
    assert summary.multi_witness_uncommitted_mix_concept_count == 1
    assert summary.uncommitted_multi_witness_core_concept_count == 1

    by_cid = {c.concept_id: c for c in summary.all_concepts}
    assert by_cid["c_pass"].has_single_clade_passthrough is True
    assert by_cid["c_periph"].peripheral_single_witness_columns == (2, 3)
    assert by_cid["c_periph"].has_peripheral_single_witness_span is True
    assert by_cid["c_periph"].best_witness_coverage == ("child_b", 4)
    assert by_cid["c_mix"].best_witness_coverage == ("child_a", 3)
    assert by_cid["c_mix"].has_multi_witness_uncommitted_mix is True
    assert by_cid["c_mix"].has_uncommitted_multi_witness_core is True

    full_summary = summarize_assembly_provenance(
        reports, ("child_a", "child_b"), recurrence_sets=recurrence_sets
    )
    by_reflex = {p.reflexes: p for p in full_summary.uncommitted_patterns}
    assert by_reflex[("u", "i")].set_id == "csp-ui-test"
    assert by_reflex[("u", "i")].concept_count == 1
    assert by_reflex[("u", "i")].example_concept_ids == ("c_mix",)


def test_live_preview_extension_uses_unstripped_columns_and_omits_when_disabled() -> None:
    lex_a = _make_lexicon("child_a", {"c1": ("p", "o"), "c2": ("p", "a", "k")})
    lex_b = _make_lexicon("child_b", {"c1": ("p", "o", "u", "l"), "c2": ("p", "a", "t")})

    ctx_off = AgentContext(
        node_id="proto",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
    )
    ctx_on = AgentContext(
        node_id="proto",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"assembly_provenance"}),
    )
    inv, _ = node_inventory(ctx_off, segmentation_overlay_id=None, alignment_overlay_id=None)
    p_sets = [s for s in inv.sets if s.segments == ("p", "p")]
    commitments = tuple(
        CorrespondenceCommitment(
            set_id=s.set_id,
            reflexes=s.segments,
            support=s.support,
            proto_segment="p",
            confidence=0.95,
            rationale="identical labials",
        )
        for s in p_sets
    )
    args = ProtoAssemblyArgsModel(
        commitments=commitments,
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id="child_b",
        detail=AssemblyDetail.SUMMARY,
    )

    res_off = run_proto_assembly_tool(args, ctx_off, "call-off")
    res_on = run_proto_assembly_tool(args, ctx_on, "call-on")

    dumped_off = res_off.model_dump(mode="json")
    dumped_on = res_on.model_dump(mode="json")
    assert "assembly_provenance" not in dumped_off
    assert "assembly_provenance" in dumped_on
    assert res_off.commit_ready == res_on.commit_ready
    assert res_off.missing_commit_requirements == res_on.missing_commit_requirements

    # Detail=SUMMARY stripped concept columns, yet assembly_provenance still saw them!
    assert all(len(c.columns) == 0 for c in res_on.concepts)
    prov = res_on.assembly_provenance
    assert prov is not None
    assert prov.concept_total >= 2
    assert prov.pattern_total >= 2
    assert len(prov.concepts) <= 12
    assert len(prov.uncommitted_patterns) <= 15
    # Verify neutral language (no banned words in serialized payload).
    serialized_prov = json.dumps(dumped_on["assembly_provenance"]).lower()
    for banned in ("graft", "chimera", "suspicious", "defect"):
        assert banned not in serialized_prov


def test_beam_policy_guards_and_identity_length_bias_elimination() -> None:
    # BeamPolicy validation & normalization
    assert BeamPolicy().is_default is True
    assert BeamPolicy(tied_confidence_threshold=0.0).is_default is True
    assert BeamPolicy(tied_confidence_threshold=0.0).tied_confidence_threshold is None
    assert BeamPolicy().settings_dict() == {}
    assert BeamPolicy(normalize_column_outcomes=True).settings_dict() == {
        "normalize_column_outcomes": True
    }
    with pytest.raises(ValueError):
        BeamPolicy(tied_confidence_threshold=1.5)
    with pytest.raises(ValueError):
        BeamPolicy(tied_confidence_threshold=-0.1)

    # Guard #1 + #5: normalize_column_outcomes sets single-outcome committed columns to 0.0
    # and eliminates identity_confidence_length_bias while leaving residue at log(0.25).
    committed_col = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=0,
            reflexes=("p", "p"),
            set_id="csu-p",
            proto_segment="p",
            resolved_by="set",
        ),
        log_mass=math.log(0.85),
        reading=frozenset({"p"}),
    )
    residue_col = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=1,
            reflexes=("k", "t"),
            proto_segment="k",
            resolved_by="residue_policy",
        ),
        log_mass=RESIDUE_COLUMN_LOG_MASS,
        reading=frozenset({"k"}),
    )
    norm_only = _expand_tied_outcomes(
        (committed_col, residue_col),
        None,
        policy=BeamPolicy(normalize_column_outcomes=True),
    )
    assert len(norm_only) == 1
    assert math.isclose(norm_only[0][0].log_mass, 0.0, abs_tol=1e-12)
    assert math.isclose(norm_only[0][1].log_mass, RESIDUE_COLUMN_LOG_MASS, abs_tol=1e-12)

    # Concrete identity_confidence_length_bias check: 3-seg vs 4-seg candidates at conf=0.85
    child_a_beam = NodeBeamState(
        node_id="a",
        beam_width=5,
        distributions=(
            ConceptCandidateDistribution(
                concept_id="c1",
                candidates=(
                    ReconstructionCandidate(
                        candidate_id="a:c1:short",
                        segments=("p", "a", "t"),
                        probability=0.5,
                        log_score=math.log(0.5),
                        derivations=(CandidateDerivation(derivation_id="d1", child_candidate_ids=()),),
                    ),
                    ReconstructionCandidate(
                        candidate_id="a:c1:long",
                        segments=("k", "o", "m", "e"),
                        probability=0.5,
                        log_score=math.log(0.5),
                        derivations=(CandidateDerivation(derivation_id="d2", child_candidate_ids=()),),
                    ),
                ),
            ),
        ),
    )
    child_b_beam = NodeBeamState(
        node_id="b",
        beam_width=5,
        distributions=(
            ConceptCandidateDistribution(
                concept_id="c1",
                candidates=(
                    ReconstructionCandidate(
                        candidate_id="b:c1:short",
                        segments=("p", "a", "t"),
                        probability=0.5,
                        log_score=math.log(0.5),
                        derivations=(CandidateDerivation(derivation_id="d3", child_candidate_ids=()),),
                    ),
                    ReconstructionCandidate(
                        candidate_id="b:c1:long",
                        segments=("k", "o", "m", "e"),
                        probability=0.5,
                        log_score=math.log(0.5),
                        derivations=(CandidateDerivation(derivation_id="d4", child_candidate_ids=()),),
                    ),
                ),
            ),
        ),
    )
    from cognate_reconstruction.schemas.inventory import CommitProtoInventoryArgs

    inv_85 = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="proto",
            child_node_ids=("a", "b"),
            commitments=tuple(
                CorrespondenceCommitment(
                    set_id=f"set-{seg}",
                    reflexes=(seg, seg),
                    support=2,
                    proto_segment=seg,
                    confidence=0.85,
                    rationale="identity",
                )
                for seg in ("p", "a", "t", "k", "o", "m", "e")
            ),
            residue_policy=ResiduePolicy.DROP,
            summary="length bias check",
        )
    )
    step_default = ProtoInventoryAssembler(beam_width=5).reconstruct(
        "proto", (child_a_beam, child_b_beam), inventory=inv_85
    )
    step_norm = ProtoInventoryAssembler(
        beam_width=5, beam_policy=BeamPolicy(normalize_column_outcomes=True)
    ).reconstruct("proto", (child_a_beam, child_b_beam), inventory=inv_85)
    scores_default = {
        c.segments: c.log_score for c in step_default.output_beam.distributions[0].candidates
    }
    scores_norm = {
        c.segments: c.log_score for c in step_norm.output_beam.distributions[0].candidates
    }
    assert scores_default[("p", "a", "t")] > scores_default[("k", "o", "m", "e")] + 0.1
    assert math.isclose(
        scores_norm[("p", "a", "t")], scores_norm[("k", "o", "m", "e")], abs_tol=1e-9
    )

    # Guard #2, #3, #4: soft_unequal_alternatives with committed rival + reflex rival
    # Chosen conf=0.80 ("p"), committed rival conf=0.20 ("b"), reflexes=("p", "f")
    # Reflex rival "f" must be capped <= min(committed_rival=0.20, residue=0.25, share, 0.80)
    # and unequal alternatives MUST NOT set decided_by_equal_confidence=True!
    comp_col = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=0,
            reflexes=("p", "f"),
            set_id="csu-pf",
            proto_segment="p",
            resolved_by="conditioned_set",
            competing_choices=(
                CompetingChoice(set_id="csu-pf-b", proto_segment="b", confidence=0.20),
            ),
            decided_by_equal_confidence=False,
        ),
        log_mass=math.log(0.80),
        reading=frozenset({"p"}),
    )
    soft_variants = _expand_tied_outcomes(
        (comp_col,),
        None,
        policy=BeamPolicy(
            normalize_column_outcomes=True, soft_unequal_alternatives=True
        ),
    )
    by_seg = {v[0].resolution.proto_segment: v[0] for v in soft_variants}
    assert set(by_seg) == {"p", "b", "f"}
    # Ranking: chosen ("p") > committed rival ("b") >= uncommitted reflex rival ("f")
    assert by_seg["p"].log_mass > by_seg["b"].log_mass
    assert by_seg["b"].log_mass >= by_seg["f"].log_mass
    # Normalized probabilities sum to 1.0
    assert math.isclose(
        sum(math.exp(v.log_mass) for v in by_seg.values()), 1.0, abs_tol=1e-9
    )
    # Guard #4: unequal alternatives must NOT inflate decided_by_equal_confidence!
    assert by_seg["p"].resolution.decided_by_equal_confidence is False
    assert by_seg["b"].resolution.decided_by_equal_confidence is False
    assert by_seg["f"].resolution.decided_by_equal_confidence is False

    # Guard #5: expand_single_unit_residue_ties keeps RESIDUE_COLUMN_LOG_MASS on
    # choice 0 (witness) and RESIDUE_COLUMN_LOG_MASS - RESIDUE_WITNESS_SECONDARY_PENALTY
    # (~60/40 conservative witness prior) on secondary choices, and skips multi-unit concepts!
    res_variants = _expand_tied_outcomes(
        (residue_col,),
        None,
        policy=BeamPolicy(
            normalize_column_outcomes=True, expand_single_unit_residue_ties=True
        ),
    )
    assert len(res_variants) == 2
    assert math.isclose(res_variants[0][0].log_mass, RESIDUE_COLUMN_LOG_MASS, abs_tol=1e-12)
    assert math.isclose(
        res_variants[1][0].log_mass,
        RESIDUE_COLUMN_LOG_MASS - RESIDUE_WITNESS_SECONDARY_PENALTY,
        abs_tol=1e-12,
    )
    assert res_variants[0][0].resolution.decided_by_equal_confidence is False
    assert res_variants[1][0].resolution.decided_by_equal_confidence is False

    multi_unit_cols = (
        ColumnOutcome(
            resolution=residue_col.resolution.model_copy(update={"unit_id": "u1"}),
            log_mass=RESIDUE_COLUMN_LOG_MASS,
            reading=frozenset({"k"}),
        ),
        ColumnOutcome(
            resolution=residue_col.resolution.model_copy(
                update={"column_index": 2, "unit_id": "u2"}
            ),
            log_mass=RESIDUE_COLUMN_LOG_MASS,
            reading=frozenset({"k"}),
        ),
    )
    multi_variants = _expand_tied_outcomes(
        multi_unit_cols,
        None,
        policy=BeamPolicy(expand_single_unit_residue_ties=True),
    )
    assert len(multi_variants) == 1

    # Guard #6 + [MED-2]: best-first truncation counter increments when expansion
    # hits MAX_UNIT_TUPLES and NEVER starves early columns (col 0 single-flip survives!).
    many_gapless_cols = tuple(
        ColumnOutcome(
            resolution=ColumnResolution(
                column_index=idx,
                unit_id="u1",
                reflexes=(f"a{idx}", f"b{idx}", f"c{idx}"),
                proto_segment=f"a{idx}",
                resolved_by="residue_policy",
            ),
            log_mass=RESIDUE_COLUMN_LOG_MASS,
            reading=frozenset({f"a{idx}"}),
        )
        for idx in range(10)
    )
    trunc_counter = [0]
    trunc_variants = _expand_tied_outcomes(
        many_gapless_cols,
        None,
        policy=BeamPolicy(expand_single_unit_residue_ties=True),
        truncation_counter=trunc_counter,
    )
    assert trunc_counter[0] == 1
    # Verify col 0 single-flip (b0, a1, ..., a9) survived best-first pruning!
    emitted_tuples = {
        tuple(o.resolution.proto_segment for o in variant) for variant in trunc_variants
    }
    assert ("a0", *(f"a{i}" for i in range(1, 10))) in emitted_tuples
    assert ("b0", *(f"a{i}" for i in range(1, 10))) in emitted_tuples
    assert ("c0", *(f"a{i}" for i in range(1, 10))) in emitted_tuples


def test_review_fixes_high1_high2_high3_high6_med3_med4_and_cli_metadata() -> None:
    from cognate_reconstruction.schemas.inventory import CommitProtoInventoryArgs

    # [HIGH-1] Gapless multi-column soft alternatives vary independently (all 4 combos)
    c0 = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=0,
            unit_id="u1",
            reflexes=("p", "b"),
            set_id="csu-pb",
            proto_segment="p",
            resolved_by="set",
        ),
        log_mass=math.log(0.80),
        reading=frozenset({"p"}),
    )
    c1 = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=1,
            unit_id="u1",
            reflexes=("i", "u"),
            set_id="csu-iu",
            proto_segment="u",
            resolved_by="set",
        ),
        log_mass=math.log(0.80),
        reading=frozenset({"u"}),
    )
    soft_pair = _expand_tied_outcomes(
        (c0, c1),
        None,
        policy=BeamPolicy(normalize_column_outcomes=True, soft_unequal_alternatives=True),
    )
    assert {tuple(o.resolution.proto_segment for o in v) for v in soft_pair} == {
        ("p", "u"),
        ("p", "i"),
        ("b", "u"),
        ("b", "i"),
    }

    # [HIGH-1] Gapless residue ties emit attested daughter forms (no chimera lock-step)
    r0 = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=0,
            unit_id="u1",
            reflexes=("p", "b", "p"),
            proto_segment="p",
            resolved_by="residue_policy",
        ),
        log_mass=RESIDUE_COLUMN_LOG_MASS,
        reading=frozenset({"p"}),
    )
    r1 = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=1,
            unit_id="u1",
            reflexes=("o", "o", "a"),
            proto_segment="o",
            resolved_by="residue_policy",
        ),
        log_mass=RESIDUE_COLUMN_LOG_MASS,
        reading=frozenset({"o"}),
    )
    res_pair = _expand_tied_outcomes(
        (r0, r1),
        None,
        policy=BeamPolicy(expand_single_unit_residue_ties=True),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
    )
    assert {tuple(o.resolution.proto_segment for o in v) for v in res_pair} == {
        ("p", "o"),
        ("b", "o"),
        ("p", "a"),
        ("b", "a"),
    }

    # [HIGH-1] Reversed-polarity gapped columns do NOT lock-step into chimeras,
    # while matching-polarity gapped columns DO toggle cleanly together.
    g0 = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=0,
            unit_id="u1",
            reflexes=(None, "m"),
            proto_segment="m",
            resolved_by="residue_policy",
        ),
        log_mass=RESIDUE_COLUMN_LOG_MASS,
        reading=frozenset({"m"}),
    )
    g1_rev = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=1,
            unit_id="u1",
            reflexes=(None, "a"),
            proto_segment=None,
            resolved_by="residue_policy",
        ),
        log_mass=RESIDUE_COLUMN_LOG_MASS,
        reading=frozenset(),
    )
    rev_variants = _expand_tied_outcomes(
        (g0, g1_rev),
        None,
        policy=BeamPolicy(expand_single_unit_residue_ties=True),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
    )
    assert {tuple(o.resolution.proto_segment for o in v) for v in rev_variants} == {
        ("m", None),
        ("m", "a"),
        (None, None),
        (None, "a"),
    }
    g1_same = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=1,
            unit_id="u1",
            reflexes=(None, "a"),
            proto_segment="a",
            resolved_by="residue_policy",
        ),
        log_mass=RESIDUE_COLUMN_LOG_MASS,
        reading=frozenset({"a"}),
    )
    same_variants = _expand_tied_outcomes(
        (g0, g1_same),
        None,
        policy=BeamPolicy(expand_single_unit_residue_ties=True),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
    )
    assert {tuple(o.resolution.proto_segment for o in v) for v in same_variants} == {
        ("m", "a"),
        (None, None),
    }

    # [HIGH-2] Explicit conf=0.45 commitment ('a','o')->*o stays strictly rank-1
    # over uncommitted reflex 'a' (capped <= RESIDUE_COLUMN_CONFIDENCE and < 0.45).
    low_c_col = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=0,
            unit_id="u1",
            reflexes=("a", "o"),
            set_id="csu-ao",
            proto_segment="o",
            resolved_by="set",
        ),
        log_mass=math.log(0.45),
        reading=frozenset({"o"}),
    )
    low_c_variants = _expand_tied_outcomes(
        (low_c_col,),
        None,
        policy=BeamPolicy(normalize_column_outcomes=True, soft_unequal_alternatives=True),
    )
    low_by_seg = {v[0].resolution.proto_segment: v[0] for v in low_c_variants}
    assert low_by_seg["o"].log_mass > low_by_seg["a"].log_mass + TIE_BREAK_EPSILON
    assert math.exp(low_by_seg["o"].log_mass) > 0.60
    # [MED-3] Uncommitted reflex alternative clears set_id and reports residue_policy
    assert low_by_seg["a"].resolution.set_id is None
    assert low_by_seg["a"].resolution.resolved_by == "residue_policy"
    assert low_by_seg["a"].resolution.decided_by_equal_confidence is False

    # [HIGH-2] 3 lower-confidence committed rivals at 0.75 beside a 0.80 winner
    # allocate within residual (1 - 0.80) = 0.20 so winner keeps >= 0.80 after norm.
    crowded_col = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=0,
            unit_id="u1",
            reflexes=("p", "b"),
            set_id="csu-win",
            proto_segment="p",
            resolved_by="conditioned_set",
            competing_choices=(
                CompetingChoice(set_id="csu-r1", proto_segment="b", confidence=0.75),
                CompetingChoice(set_id="csu-r2", proto_segment="f", confidence=0.75),
                CompetingChoice(set_id="csu-r3", proto_segment="v", confidence=0.75),
            ),
        ),
        log_mass=math.log(0.80),
        reading=frozenset({"p"}),
    )
    crowded_variants = _expand_tied_outcomes(
        (crowded_col,),
        None,
        policy=BeamPolicy(normalize_column_outcomes=True, soft_unequal_alternatives=True),
    )
    crowded_by_seg = {v[0].resolution.proto_segment: v[0] for v in crowded_variants}
    assert math.isclose(math.exp(crowded_by_seg["p"].log_mass), 0.80, abs_tol=1e-6)
    assert crowded_by_seg["b"].resolution.set_id == "csu-r1"
    assert crowded_by_seg["b"].resolution.resolved_by == "conditioned_set"

    # [HIGH-3] residue_policy="drop" NEVER expands residue columns or resurrects erased concepts,
    # and retain_from_witness ALWAYS keeps the witness child top-1 over lexicographic order!
    lex_a = _make_lexicon("a", {"c1": ("t", "a"), "c2": ("p", "a")})
    lex_b = _make_lexicon("b", {"c1": ("k", "a"), "c2": ("a",)})
    beams_ab = (make_leaf_beam(lex_a, beam_width=5), make_leaf_beam(lex_b, beam_width=5))

    inv_drop = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="proto",
            child_node_ids=("a", "b"),
            commitments=(
                CorrespondenceCommitment(
                    set_id="set-a",
                    reflexes=("a", "a"),
                    support=2,
                    proto_segment="a",
                    confidence=0.95,
                    rationale="identical vowel",
                ),
            ),
            residue_policy=ResiduePolicy.DROP,
            summary="drop policy check",
        )
    )
    step_drop = ProtoInventoryAssembler(
        beam_width=5,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True, expand_single_unit_residue_ties=True
        ),
    ).reconstruct("proto", beams_ab, inventory=inv_drop)
    drop_by_cid = {d.concept_id: d for d in step_drop.output_beam.distributions}
    assert [c.segments for c in drop_by_cid["c1"].candidates] == [("a",)]
    assert [c.segments for c in drop_by_cid["c2"].candidates] == [("a",)]

    inv_witness = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="proto",
            child_node_ids=("a", "b"),
            commitments=inv_drop.request.commitments,
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="a",
            summary="witness policy check",
        )
    )
    step_witness = ProtoInventoryAssembler(
        beam_width=5,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True, expand_single_unit_residue_ties=True
        ),
    ).reconstruct("proto", beams_ab, inventory=inv_witness)
    wit_by_cid = {d.concept_id: d for d in step_witness.output_beam.distributions}
    # Witness 'a' forms ('t','a') and ('p','a') stay strictly rank-1 despite 'k'<'t' and 'a'<'p'!
    assert wit_by_cid["c1"].candidates[0].segments == ("t", "a")
    assert ("k", "a") in [c.segments for c in wit_by_cid["c1"].candidates[1:]]
    assert wit_by_cid["c2"].candidates[0].segments == ("p", "a")
    assert ("a",) in [c.segments for c in wit_by_cid["c2"].candidates[1:]]

    # [HIGH-6] Summary-stripped ConceptAssemblyReport sets columns_stripped=True and
    # does NOT fabricate single_clade_passthrough!
    stripped_report = ConceptAssemblyReport(
        concept_id="c_stripped",
        alignment_id="asm:p:c_stripped:1",
        assembled_segments=("p", "a", "t"),
        columns=(),
        column_count=3,
    )
    prov_stripped = summarize_assembly_provenance((stripped_report,), ("a", "b"))
    assert prov_stripped.columns_stripped is True
    assert prov_stripped.single_clade_passthrough_concept_count == 0
    assert prov_stripped.all_concepts[0].has_single_clade_passthrough is False
    assert prov_stripped.all_concepts[0].columns_stripped is True

    # [MED-4] Edge committed boundary `(None, '+') -> Ø` does NOT suppress peripheral span detection,
    # and [LOW-3] emitting uncommitted patterns sort ahead of 0-emission witness-gap patterns.
    edge_report = ConceptAssemblyReport(
        concept_id="c_edge",
        alignment_id="asm:p:c_edge:1",
        assembled_segments=("p", "o", "u", "l"),
        columns=(
            ColumnResolution(
                column_index=0,
                unit_id="u1",
                reflexes=("p", "p"),
                proto_segment="p",
                resolved_by="set",
                set_id="csu-p",
            ),
            ColumnResolution(
                column_index=1,
                unit_id="u1",
                reflexes=("o", "o"),
                proto_segment="o",
                resolved_by="set",
                set_id="csu-o",
            ),
            ColumnResolution(
                column_index=2,
                unit_id="u1",
                reflexes=(None, "+"),
                proto_segment=None,
                resolved_by="set",
                set_id="csu-bnd-drop",
            ),
            ColumnResolution(
                column_index=3,
                unit_id="u1",
                reflexes=(None, "u"),
                proto_segment="u",
                resolved_by="residue_policy",
            ),
            ColumnResolution(
                column_index=4,
                unit_id="u1",
                reflexes=(None, "l"),
                proto_segment="l",
                resolved_by="residue_policy",
            ),
            ColumnResolution(
                column_index=5,
                unit_id="u1",
                reflexes=("z", None),
                proto_segment=None,
                resolved_by="residue_policy",
            ),
        ),
        column_count=6,
        unaccounted_column_count=3,
    )
    prov_edge = summarize_assembly_provenance((edge_report,), ("a", "b"))
    assert prov_edge.all_concepts[0].peripheral_single_witness_columns == (3, 4)
    assert prov_edge.all_concepts[0].has_peripheral_single_witness_span is True
    # 0-emission pattern ('z', None) ranks AFTER emitting patterns (None, 'l') and (None, 'u')
    assert prov_edge.uncommitted_patterns[-1].reflexes == ("z", None)
    assert prov_edge.uncommitted_patterns[-1].emitted_column_count == 0
    assert prov_edge.uncommitted_patterns[0].emitted_column_count == 1

    # [LOW-1] _with_runtime_metadata persists non-default BeamPolicy & report_extensions
    # and omits them when default.
    parser = _parser()
    def_args = parser.parse_args(["infer", "--input", "d.json", "--model", "m"])
    opt_args = parser.parse_args(
        [
            "infer",
            "--input",
            "d.json",
            "--model",
            "m",
            "--normalize-column-outcomes",
            "--soft-unequal-alternatives",
            "--report-extension",
            "assembly_provenance",
        ]
    )
    dummy_orch = SimpleNamespace(compaction_summary=lambda: {})
    meta_def = _with_runtime_metadata({}, args=def_args, decision=None, orchestrator=dummy_orch)
    assert "normalize_column_outcomes" not in meta_def
    assert "report_extensions" not in meta_def
    meta_opt = _with_runtime_metadata({}, args=opt_args, decision=None, orchestrator=dummy_orch)
    assert meta_opt["normalize_column_outcomes"] is True
    assert meta_opt["soft_unequal_alternatives"] is True
    assert "expand_single_unit_residue_ties" not in meta_opt
    assert meta_opt["report_extensions"] == ["assembly_provenance"]

    # [LOW-8], [NIT-1], [NIT-3] schema & constructor validation guards
    q_legacy = ContextAssociationQuery(reading="legacy", segment="k", segment_node_id="a")
    assert set(q_legacy.model_dump(mode="json")) == {"reading", "segment", "segment_node_id"}
    with pytest.raises(ValueError):
        ContextAssociationQuery(segment="", segment_node_id="a")
    with pytest.raises(ValueError):
        SummarizeCorrespondencesResult(
            node_ids=("a", "b"),
            alignment_count=0,
            total_set_count=0,
            suppressed_below_min_support=0,
            matched_set_count=0,
            min_support=1,
            sets=(),
            context_association_pairs=(),
            context_association_pair_count=None,
        )
    with pytest.raises(ValueError, match="tied_confidence_threshold"):
        ProtoInventoryAssembler(tied_confidence_threshold=True)
    with pytest.raises(ValueError, match="bare string"):
        AgentContext(
            node_id="proto",
            child_lexicons=(lex_a, lex_b),
            aligner=LingPyAligner(),
            report_extensions="assembly_provenance",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="bare string"):
        AgenticNodeReconstructor(
            AgentOrchestrator(SimpleNamespace(model_name="offline-test")),
            report_extensions="assembly_provenance",
        )


def test_round2_fixes_med1_med2_and_low1_to_low3() -> None:
    from cognate_reconstruction.agent.schemas import (
        LLMToolCall,
        SummarizeCorrespondencesArgs,
        SummarizeCorrespondencesV2Args,
    )
    from cognate_reconstruction.schemas.inventory import CommitProtoInventoryArgs

    # [R2-MED-1] ContextAssociationQuery carries optional node_ids (omitted when None),
    # and ToolRegistry.execute accepts reading="legacy" JSON directly for both v1 & v2
    # without altering pinned tool_schema_sha256 digests!
    q_legacy = ContextAssociationQuery(
        reading="legacy",
        segment="k",
        segment_node_id="child_a",
        node_ids=("child_b", "child_a"),
        min_support=1,
    )
    dumped_q = q_legacy.model_dump(mode="json")
    assert dumped_q["node_ids"] == ["child_b", "child_a"]
    assert "limit" not in dumped_q

    parsed_v1 = SummarizeCorrespondencesArgs.model_validate_json(json.dumps(dumped_q))
    assert parsed_v1.reading == "recurrence"
    assert parsed_v1.respect_cognate_sets is False
    assert parsed_v1.node_ids == ("child_b", "child_a")
    parsed_v2 = SummarizeCorrespondencesV2Args.model_validate_json(json.dumps(dumped_q))
    assert parsed_v2.reading == "recurrence"
    assert parsed_v2.respect_cognate_sets is False
    assert parsed_v2.node_ids == ("child_b", "child_a")

    lex_a = _make_lexicon("child_a", {"c1": ("k", "a"), "c2": ("k", "i")})
    lex_b = _make_lexicon("child_b", {"c1": ("t", "a"), "c2": ("k", "i")})
    ctx = AgentContext(
        node_id="proto",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
    )
    for proto in ("stored-hypothesis", "stored-hypothesis-v2"):
        reg = default_tool_registry(inventory_protocol=proto)
        exec_res = reg.execute(
            LLMToolCall(
                call_id=f"q-{proto}",
                name="summarize_correspondences",
                arguments=dumped_q,
            ),
            ctx,
        )
        assert exec_res.ok is True, exec_res.error
        assert exec_res.result["reading"] == "legacy"
        assert exec_res.result["node_ids"] == ["child_b", "child_a"]
        exec_rec = reg.execute(
            LLMToolCall(
                call_id=f"q-rec-{proto}",
                name="summarize_correspondences",
                arguments={
                    "reading": "recurrence",
                    "segment": "k",
                    "segment_node_id": "child_a",
                    "node_ids": ["child_b", "child_a"],
                    "min_support": 1,
                },
            ),
            ctx,
        )
        assert exec_rec.ok is True, exec_rec.error
        assert exec_rec.result["node_ids"] == ["child_b", "child_a"]

    # [R2-MED-2] Whole-concept deletion (variant 0 -> ()) is NEVER resurrected by
    # soft_unequal_alternatives or tied_confidence_threshold!
    del_lex_a = _make_lexicon("a", {"c_del": ("t",)})
    del_lex_b = _make_lexicon("b", {"c_del": ("k",)})
    del_beams = (
        make_leaf_beam(del_lex_a, beam_width=5),
        make_leaf_beam(del_lex_b, beam_width=5),
    )
    inv_del = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="proto",
            child_node_ids=("a", "b"),
            commitments=(
                CorrespondenceCommitment(
                    set_id="set-tk-del",
                    reflexes=("t", "k"),
                    support=2,
                    proto_segment=None,
                    confidence=0.80,
                    rationale="deletion",
                ),
            ),
            residue_policy=ResiduePolicy.DROP,
            summary="whole concept deletion",
        )
    )
    for pol in (
        BeamPolicy(normalize_column_outcomes=True, soft_unequal_alternatives=True),
        BeamPolicy(tied_confidence_threshold=0.90),
    ):
        step_del = ProtoInventoryAssembler(beam_width=5, beam_policy=pol).reconstruct(
            "proto", del_beams, inventory=inv_del
        )
        assert step_del.output_beam.distributions == ()

    # [R2-LOW-1] Committed gapped column does NOT lock-step with adjacent
    # residue_policy gapped column!
    g_set = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=0,
            unit_id="u1",
            reflexes=(None, "m"),
            set_id="csu-m",
            proto_segment="m",
            resolved_by="set",
        ),
        log_mass=math.log(0.80),
        reading=frozenset({"m"}),
    )
    g_res = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=1,
            unit_id="u1",
            reflexes=(None, "a"),
            proto_segment="a",
            resolved_by="residue_policy",
        ),
        log_mass=RESIDUE_COLUMN_LOG_MASS,
        reading=frozenset({"a"}),
    )
    mixed_gap_variants = _expand_tied_outcomes(
        (g_set, g_res),
        None,
        policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
            expand_single_unit_residue_ties=True,
        ),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
    )
    assert {tuple(o.resolution.proto_segment for o in v) for v in mixed_gap_variants} == {
        ("m", "a"),
        ("m", None),
        (None, "a"),
        (None, None),
    }

    # [R2-LOW-2] Uncommitted reflex rival stays strictly < committed rival (never ties).
    rival_col = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=0,
            unit_id="u1",
            reflexes=("p", "f"),
            set_id="csu-pf",
            proto_segment="p",
            resolved_by="conditioned_set",
            competing_choices=(
                CompetingChoice(set_id="csu-pf-b", proto_segment="b", confidence=0.10),
            ),
            decided_by_equal_confidence=False,
        ),
        log_mass=math.log(0.80),
        reading=frozenset({"p"}),
    )
    rival_variants = _expand_tied_outcomes(
        (rival_col,),
        None,
        policy=BeamPolicy(normalize_column_outcomes=True, soft_unequal_alternatives=True),
    )
    rival_by_seg = {v[0].resolution.proto_segment: v[0] for v in rival_variants}
    assert rival_by_seg["b"].log_mass > rival_by_seg["f"].log_mass + TIE_BREAK_EPSILON

    # [R2-LOW-3] When variant_index > 0 wins top-1 (via AnchorPolicy.SCORED) using
    # an uncommitted soft reflex, unaccounted_column_count and
    # columns_decided_by_residue_policy reflect the winning variant, and non-equal
    # variants never copy decided_by_equal_confidence=True from an equal-confidence base.
    lex_r3_a = _make_lexicon("a", {"c1": ("p", "a")})
    lex_r3_b = _make_lexicon("b", {"c1": ("f", "a")})
    beams_r3 = (
        make_leaf_beam(lex_r3_a, beam_width=5),
        make_leaf_beam(lex_r3_b, beam_width=5),
    )
    inv_r3 = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="proto",
            child_node_ids=("a", "b"),
            commitments=(
                CorrespondenceCommitment(
                    set_id="set-pf",
                    reflexes=("p", "f"),
                    support=2,
                    proto_segment="p",
                    confidence=0.80,
                    rationale="labial",
                ),
                CorrespondenceCommitment(
                    set_id="set-aa",
                    reflexes=("a", "a"),
                    support=2,
                    proto_segment="a",
                    confidence=1.0,
                    rationale="vowel",
                ),
            ),
            residue_policy=ResiduePolicy.DROP,
            summary="scored anchor promotes soft variant",
        )
    )
    anchor_fa = LexicalForm(
        form_id="anc:c1", variety_id="proto", concept_id="c1", segments=("f", "a")
    )
    step_r3 = ProtoInventoryAssembler(
        beam_width=5,
        anchor_policy=AnchorPolicy.SCORED,
        anchor_match_factor=100.0,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True, soft_unequal_alternatives=True
        ),
    ).reconstruct("proto", beams_r3, inventory=inv_r3, anchors=(anchor_fa,))
    assert step_r3.output_beam.distributions[0].candidates[0].segments == ("f", "a")
    rep_r3 = step_r3.assembly_reports[0]
    assert rep_r3.columns[0].resolved_by == "residue_policy"
    assert rep_r3.columns[0].set_id is None
    assert rep_r3.columns[0].decided_by_equal_confidence is False
    assert rep_r3.unaccounted_column_count == 1
    assert step_r3.diagnostics.columns_decided_by_residue_policy == 1

    # Equal-confidence base (0.80 tie between 'p' and 'b') with non-equal reflex 'f':
    # 'b' stays decided_by_equal_confidence=True, while lower-mass 'f' is False!
    eq_base_col = ColumnOutcome(
        resolution=ColumnResolution(
            column_index=0,
            unit_id="u1",
            reflexes=("p", "f"),
            set_id="csu-p",
            proto_segment="p",
            resolved_by="conditioned_set",
            competing_choices=(
                CompetingChoice(set_id="csu-b", proto_segment="b", confidence=0.80),
            ),
            decided_by_equal_confidence=True,
        ),
        log_mass=math.log(0.80),
        reading=frozenset({"p"}),
    )
    eq_variants = _expand_tied_outcomes(
        (eq_base_col,),
        None,
        policy=BeamPolicy(normalize_column_outcomes=True, soft_unequal_alternatives=True),
    )
    eq_by_seg = {v[0].resolution.proto_segment: v[0] for v in eq_variants}
    assert eq_by_seg["b"].resolution.decided_by_equal_confidence is True
    assert eq_by_seg["f"].resolution.decided_by_equal_confidence is False


def test_preview_and_reconstruct_parity_across_beam_policies() -> None:
    lex_a = _make_lexicon("child_a", {"c1": ("p", "a", "k"), "c2": ("t", "i", "k")})
    lex_b = _make_lexicon("child_b", {"c1": ("p", "a", "t"), "c2": ("t", "i", "t")})
    beams = (make_leaf_beam(lex_a, beam_width=5), make_leaf_beam(lex_b, beam_width=5))

    policies = (
        BeamPolicy(),
        BeamPolicy(normalize_column_outcomes=True),
        BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
            expand_single_unit_residue_ties=True,
        ),
        BeamPolicy(tied_confidence_threshold=0.75, soft_unequal_alternatives=True),
    )

    for policy in policies:
        ctx = AgentContext(
            node_id="proto",
            child_lexicons=(lex_a, lex_b),
            child_beams=beams,
            aligner=LingPyAligner(),
            beam_policy=policy,
        )
        inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
        kt_sets = [s for s in inv.sets if s.segments == ("k", "t")]
        spec = ProtoInventorySpec(
            child_node_ids=("child_a", "child_b"),
            commitments=tuple(
                CorrespondenceCommitment(
                    set_id=s.set_id,
                    reflexes=s.segments,
                    support=s.support,
                    proto_segment="k",
                    confidence=0.70,
                    rationale="test soft alternative",
                )
                for s in kt_sets
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="child_a",
        )
        preview_step, committed = assemble_node(
            ctx, spec, node_id="proto", segmentation_overlay_id=None
        )
        direct_step = ProtoInventoryAssembler(
            beam_width=5, aligner=ctx.aligner, beam_policy=policy
        ).reconstruct("proto", beams, inventory=committed)

        preview_dists = {
            d.concept_id: [(c.segments, round(c.probability, 8)) for c in d.candidates]
            for d in preview_step.output_beam.distributions
        }
        direct_dists = {
            d.concept_id: [(c.segments, round(c.probability, 8)) for c in d.candidates]
            for d in direct_step.output_beam.distributions
        }
        assert preview_dists == direct_dists

    # AgenticNodeReconstructor enforces beam_policy parity against a supplied assembler.
    orch = AgentOrchestrator(SimpleNamespace(model_name="offline-test"))
    asm_norm = ProtoInventoryAssembler(
        beam_policy=BeamPolicy(normalize_column_outcomes=True)
    )
    with pytest.raises(ValueError, match="beam_policy"):
        AgenticNodeReconstructor(
            orch,
            assembler=asm_norm,
            beam_policy=BeamPolicy(normalize_column_outcomes=False),
        )
    rec = AgenticNodeReconstructor(
        orch,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True, soft_unequal_alternatives=True
        ),
        report_extensions=("assembly_provenance",),
    )
    assert rec.assembler.beam_policy == rec.beam_policy
    assert rec.report_extensions == frozenset({"assembly_provenance"})


def _replay_banked_run(
    exp_dir: Path, run_rel: str, family: str, policy: BeamPolicy
) -> tuple[int, int, int, float, float, int]:
    payload, _, _ = load_benchmark_payload(None, experiment_dir=exp_dir, family=family)
    run_dir = exp_dir / run_rel
    dataset = ingest_payload(payload)
    root = parse_newick(dataset.tree.newick)
    ids = assign_node_ids(root)
    lex_by_id = {lex.variety_id: lex for lex in dataset.lexicons}
    active_anchors: dict[str, list[LexicalForm]] = {}
    for binding in dataset.historical_form_bindings:
        if binding.role is HistoricalFormRole.ANCHOR:
            active_anchors.setdefault(binding.node_id, []).extend(binding.forms)
    result_raw = load_result_or_summary(run_dir)
    live_steps = {
        step_from_artifact(r).parent_node_id: step_from_artifact(r)
        for r in ((result_raw or {}).get("snapshot") or {}).get("steps", ())
    }
    trajectories = list(TrajectoryDatasetBuilder.read_jsonl(run_dir / "trajectories.jsonl"))
    latest_committed = {
        t.node_id: t.committed_reconstruction
        for t in trajectories
        if t.completed and t.committed_reconstruction is not None
    }
    run_summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    cfg = run_summary.get("configuration") or {}
    aligner = LingPyAligner()
    cache: dict = {}
    source_unit_scopes = {
        p.unit_id
        for lex in dataset.lexicons
        for f in lex.forms
        for a in source_analyses(f)
        for p in a.pieces
    }
    leaf_beams = {
        ids[id(leaf)]: make_leaf_beam(lex_by_id[leaf.label], beam_width=5)
        for leaf in root.get_leaves()
    }
    asm = ProtoInventoryAssembler(
        beam_width=5,
        anchor_policy=AnchorPolicy(cfg.get("anchor_policy") or AnchorPolicy.ADVISORY),
        anchor_match_factor=float(
            cfg.get("anchor_match_factor")
            if cfg.get("anchor_match_factor") is not None
            else 100.0
        ),
        aligner=aligner,
        semantic_cache=cache,
        beam_policy=policy,
    )
    beams = dict(leaf_beams)
    steps_out = {}
    trunc_total = 0
    for children, parent in postorder_groups(root):
        nid = ids[id(parent)]
        cids = tuple(ids[id(c)] for c in children)
        child_beams = tuple(beams[cid] for cid in cids)
        committed = latest_committed[nid]
        if committed.evidence_contract_version == "units-v2":
            reading, _ = evidence_map(
                tuple(beam_to_lexicon(b) for b in child_beams),
                aligner,
                unit_orders=committed.request.unit_orders,
                overlay_ids=(
                    committed.request.segmentation_overlay_id,
                    committed.request.alignment_overlay_id,
                ),
                cache=cache,
            )
            if reading.evidence_revision != committed.evidence_revision:
                new_bindings = column_bindings(reading, cids)
                live_child_beams = tuple(
                    live_steps[cid].output_beam if cid in live_steps else leaf_beams[cid]
                    for cid in cids
                    if cid in live_steps or cid in leaf_beams
                )
                live_scopes: set[str | None] = set()
                if len(live_child_beams) == len(cids):
                    live_reading, _ = evidence_map(
                        tuple(beam_to_lexicon(b) for b in live_child_beams),
                        aligner,
                        unit_orders=committed.request.unit_orders,
                        overlay_ids=(
                            committed.request.segmentation_overlay_id,
                            committed.request.alignment_overlay_id,
                        ),
                        cache=cache,
                    )
                    live_scopes.update(
                        col.scope_id
                        for aln in live_reading.alignments
                        for col in aln.evidence_columns
                    )
                all_scopes = (
                    {
                        col.scope_id
                        for aln in reading.alignments
                        for col in aln.evidence_columns
                    }
                    | {getattr(b, "scope_id", None) for b in committed.column_bindings}
                    | live_scopes
                    | {u for uo in committed.request.unit_orders for u in uo.unit_ids}
                    | source_unit_scopes
                    | {"whole:unknown", None}
                )
                old_to_new_scope: dict[str | None, str | None] = {
                    sc: sc for sc in all_scopes
                }
                for sc in list(all_scopes):
                    if isinstance(sc, str) and sc.startswith("boundary:cog:"):
                        rest = sc[len("boundary:cog:") :]
                        if ":cog:" in rest:
                            left_cog, right_cog = rest.split(":cog:", 1)
                            left_legacy = left_cog.split("#", 1)[0]
                            right_legacy = right_cog.split("#", 1)[0]
                            for btok in ("+", "-"):
                                old_to_new_scope.setdefault(
                                    f"boundary:{left_legacy}:{right_legacy}:{btok}",
                                    sc,
                                )
                new_id_map = unit_set_id_map(reading, tuple(cids))
                old_to_new: dict[str, str] = {}
                for comm in committed.request.commitments:
                    for old_sc, new_sc in old_to_new_scope.items():
                        if (
                            unit_set_id(
                                comm.reflexes, old_sc, tuple(cids), committed.evidence_revision
                            )
                            == comm.set_id
                        ):
                            old_to_new[comm.set_id] = new_id_map.get(
                                (comm.reflexes, new_sc),
                                unit_set_id(
                                    comm.reflexes, new_sc, tuple(cids), reading.evidence_revision
                                ),
                            )
                            break
                rebound_commitments = tuple(
                    comm.model_copy(
                        update={
                            "set_id": old_to_new[comm.set_id],
                            "merges_with_set_id": (
                                old_to_new.get(
                                    comm.merges_with_set_id, comm.merges_with_set_id
                                )
                                if comm.merges_with_set_id is not None
                                else None
                            ),
                        }
                    )
                    for comm in committed.request.commitments
                    if comm.set_id in old_to_new
                )
                rebound_claims = tuple(
                    claim.model_copy(
                        update={
                            "member_set_ids": mapped_members,
                            "exclude_set_ids": tuple(
                                old_to_new[sid]
                                for sid in claim.exclude_set_ids
                                if sid in old_to_new
                            ),
                        }
                    )
                    for claim in committed.approved_shared_claims
                    if (
                        mapped_members := tuple(
                            old_to_new[sid]
                            for sid in (claim.member_set_ids or ())
                            if sid in old_to_new
                        )
                    )
                )
                committed = CommittedProtoInventory.model_validate_json(
                    committed.model_copy(
                        update={
                            "evidence_revision": reading.evidence_revision,
                            "column_bindings": new_bindings,
                            "approved_shared_claims": rebound_claims,
                            "request": committed.request.model_copy(
                                update={"commitments": rebound_commitments}
                            ),
                        }
                    ).model_dump_json(),
                    context={"legacy_tolerant": True},
                )
        step = asm.reconstruct(
            nid,
            child_beams,
            inventory=committed,
            anomalies=committed.request.anomalies,
            anchors=tuple(active_anchors.get(nid, ())),
        )
        steps_out[nid] = step
        beams[nid] = step.output_beam
        trunc_total += asm.last_variant_truncation_count

    syn = {
        "snapshot": {
            "steps": [
                s.model_dump(mode="json", exclude_computed_fields=True)
                for s in steps_out.values()
            ]
        }
    }
    rep = evaluate_run(payload, syn, trajectories=())
    root_nid = ids[id(root)]
    ev = next(t for t in rep.targets if t.node_id == root_nid).evaluation
    return (
        ev.top_exact_matches,
        ev.beam_exact_matches,
        ev.evaluated_concepts,
        float(ev.graded.top_normalized_edit_distance.mean),
        float(ev.graded.beam_best_normalized_edit_distance.mean),
        trunc_total,
    )


@pytest.mark.skipif(
    not (B06B_EXP_DIR / B06B_RUN_REL / "trajectories.jsonl").exists()
    or not (B04_EXP_DIR / B04_RUN_REL / "trajectories.jsonl").exists(),
    reason="banked B06b/B04 run directories not present",
)
def test_banked_b06b_and_b04_beam_policy_offline_replays() -> None:
    # Default BeamPolicy under Wave 1 P0 + Stage 2 boundary-free LingPy improves NED
    # on B06b Polynesian (top 0.1703 -> 0.1692, beam 0.1539 -> 0.1528) and preserves B04 Burmish.
    b06b_def = _replay_banked_run(B06B_EXP_DIR, B06B_RUN_REL, "polynesian", BeamPolicy())
    assert b06b_def[0] == 30
    assert b06b_def[1] == 30
    assert b06b_def[2] == 46
    assert math.isclose(b06b_def[3], 0.169168, abs_tol=1e-5)
    assert math.isclose(b06b_def[4], 0.152754, abs_tol=1e-5)
    assert b06b_def[5] == 0

    b04_def = _replay_banked_run(B04_EXP_DIR, B04_RUN_REL, "burmish", BeamPolicy())
    assert b04_def[0] == 0
    assert b04_def[1] == 0
    assert b04_def[2] == 54
    assert math.isclose(b04_def[3], 0.751849, abs_tol=1e-5)
    assert math.isclose(b04_def[4], 0.720825, abs_tol=1e-5)

    # Full opt-in BeamPolicy (witness_default) under Stage 2 ~60/40 conservative witness prior
    # + raw evidence_quality_m keeps B06b beam exact at 37/46 and improves B04 top NED (0.7246).
    full_policy = BeamPolicy(
        normalize_column_outcomes=True,
        soft_unequal_alternatives=True,
        expand_single_unit_residue_ties=True,
    )
    b06b_full = _replay_banked_run(B06B_EXP_DIR, B06B_RUN_REL, "polynesian", full_policy)
    assert b06b_full[0] == 32
    assert b06b_full[1] == 37
    assert b06b_full[3] < 0.14
    assert b06b_full[4] < 0.08
    assert b06b_full[5] > 0  # Guard #6 tracks MAX_UNIT_TUPLES truncations

    b04_full = _replay_banked_run(B04_EXP_DIR, B04_RUN_REL, "burmish", full_policy)
    assert b04_full[0] == 0
    assert b04_full[3] < 0.73
    assert b04_full[4] < 0.65
    assert math.isclose(b04_full[4], 0.628836, abs_tol=1e-4)
