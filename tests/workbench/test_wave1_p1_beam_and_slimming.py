"""Wave 1 P1 unit & regression tests: k=3 child-beam cap, top1_support, g<=1 pruning, slimming, & B09."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.orchestrator import (
    AgentOrchestrator,
    _MessageLog,
    _PreviewResultRecord,
    _RunState,
    _ToolResultRecord,
    _extract_read_only_summary,
)
from cognate_reconstruction.agent.reconstructor import AgenticNodeReconstructor
from cognate_reconstruction.agent.schemas import (
    GetAlignmentsArgs,
    GetAlignmentsResult,
    LLMMessage,
    LLMToolCall,
    MessageRole,
    TestRuleCascadeArgs as CascadeArgs,
    model_facing_form,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.correspondences import summarize_correspondences
from cognate_reconstruction.agent.tools.get_alignments import get_alignments
from cognate_reconstruction.agent.tools.inventory_evidence import (
    column_bindings,
    node_inventory,
)
from cognate_reconstruction.agent.tools.test_rule_cascade import (
    test_rule_cascade as run_test_rule_cascade,
)
from cognate_reconstruction.agent.trajectory import TrajectoryDatasetBuilder
from cognate_reconstruction.alignment.correspondence_sets import build_correspondence_sets
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.units import (
    align_tuple,
    evidence_map,
    filter_lexicon_by_beam_top_k,
    source_analyses,
)
from cognate_reconstruction.schemas.alignment import AlignmentMember, CorrespondenceSet
from cognate_reconstruction.schemas.beam import (
    CandidateDerivation,
    ConceptCandidateDistribution,
    NodeBeamState,
    ReconstructionCandidate,
)
from cognate_reconstruction.schemas.evidence import (
    EVIDENCE_CONTRACT_VERSION,
    EvidencePiece,
    FormAnalysis,
    PieceSource,
)
from cognate_reconstruction.schemas.inventory import (
    ColumnResolution,
    CommitProtoInventoryArgs,
    CommittedProtoInventory,
    CompetingChoice,
    CorrespondenceCommitment,
    ResiduePolicy,
)
from cognate_reconstruction.schemas.lexicon import (
    ConceptMetadata,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.traversal import CheckpointStore, FamilyCheckpoint, ProtoInventoryAssembler
from cognate_reconstruction.traversal.assembler import (
    RESIDUE_COLUMN_LOG_MASS,
    ColumnOutcome,
    _expand_tied_outcomes,
)
from cognate_reconstruction.traversal.beam import (
    DEFAULT_SURVEY_CHILD_BEAM_TOP_K,
    BeamPolicy,
    beam_to_lexicon,
    make_leaf_beam,
)
from tools import real_family_benchmark_probe as probe

REPO_ROOT = Path(__file__).resolve().parents[2]
B08_POLY_EXP = REPO_ROOT / "runs/experiments/b08-polynesian-gemini-benchmark"


def _make_analysis(form_id: str, seg_len: int, cog_id: str | None = None) -> FormAnalysis:
    unit_id = f"cog:{cog_id}" if cog_id else "whole:unknown"
    indices = tuple(range(seg_len))
    return FormAnalysis(
        claim="source",
        pieces=(
            EvidencePiece(
                unit_id=unit_id,
                kind="whole",
                cognate_set_id=cog_id,
                segment_indices=indices,
                sources=(
                    PieceSource(
                        form_id=form_id,
                        cognate_set_id=cog_id,
                        segment_indices=indices,
                    ),
                ),
            ),
        ),
    )


def _make_reconstructed_beam(
    node_id: str,
    concept_candidates: dict[str, list[tuple[tuple[str, ...], float, str | None]]],
    *,
    source_child_ids: tuple[str, ...] = ("leaf1", "leaf2"),
    beam_width: int = 5,
) -> NodeBeamState:
    distributions = []
    for concept_id, entries in sorted(concept_candidates.items()):
        max_score = max(score for _, score, _ in entries)
        z = sum(math.exp(score - max_score) for _, score, _ in entries)
        cands = []
        for idx, (segments, log_score, cog_id) in enumerate(entries, start=1):
            cid = f"{node_id}:{concept_id}:cand{idx}"
            analysis = _make_analysis(cid, len(segments), cog_id)
            cands.append(
                ReconstructionCandidate(
                    candidate_id=cid,
                    segments=segments,
                    analysis=analysis,
                    probability=math.exp(log_score - max_score) / z,
                    log_score=log_score,
                    derivations=(
                        CandidateDerivation(
                            derivation_id=f"d:{cid}",
                            child_candidate_ids=(),
                            analysis=analysis,
                        ),
                    ),
                )
            )
        distributions.append(
            ConceptCandidateDistribution(concept_id=concept_id, candidates=tuple(cands))
        )
    return NodeBeamState(
        node_id=node_id,
        distributions=tuple(distributions),
        beam_width=beam_width,
        source_child_ids=source_child_ids,
    )


class _DummyProvider:
    model = "dummy/test"

    def complete(self, messages, tools, **kwargs):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. LexicalForm beam metadata, serialization & beam_to_lexicon
# ---------------------------------------------------------------------------


def test_lexical_form_beam_metadata_serialization_and_beam_to_lexicon() -> None:
    leaf_form = LexicalForm(
        form_id="L1:c1",
        variety_id="L1",
        concept_id="c1",
        segments=("p", "a"),
        cognate_set_id="cog1",
    )
    leaf_dump = leaf_form.model_dump(mode="json")
    leaf_json = json.loads(leaf_form.model_dump_json())
    for key in ("beam_rank", "beam_log_score", "prior_probability"):
        assert key not in leaf_dump
        assert key not in leaf_json
        assert key not in model_facing_form(leaf_form)

    # Validation rejects non-finite scores/probabilities and out-of-range values.
    with pytest.raises(ValueError, match="beam_log_score must be finite"):
        LexicalForm(
            form_id="x",
            variety_id="N",
            concept_id="c1",
            segments=("p",),
            beam_log_score=float("nan"),
        )
    with pytest.raises(ValueError, match="prior_probability"):
        LexicalForm(
            form_id="x",
            variety_id="N",
            concept_id="c1",
            segments=("p",),
            prior_probability=float("inf"),
        )
    with pytest.raises(ValueError):
        LexicalForm(
            form_id="x",
            variety_id="N",
            concept_id="c1",
            segments=("p",),
            beam_rank=0,
        )

    # Leaf beam with 4 synonyms keeps beam_rank=None so synonyms are never capped.
    leaf_lex = LanguageLexicon(
        variety_id="L1",
        name="L1",
        forms=tuple(
            LexicalForm(
                form_id=f"L1:c1:{i}",
                variety_id="L1",
                concept_id="c1",
                segments=(seg, "a"),
                cognate_set_id="cog1",
            )
            for i, seg in enumerate(("p", "t", "k", "m"), start=1)
        ),
    )
    leaf_beam = make_leaf_beam(leaf_lex, beam_width=5)
    assert leaf_beam.source_child_ids is None
    roundtrip_leaf = beam_to_lexicon(leaf_beam)
    assert len(roundtrip_leaf.forms) == 4
    assert all(
        f.beam_rank is None and f.beam_log_score is None and f.prior_probability is None
        for f in roundtrip_leaf.forms
    )
    assert len(filter_lexicon_by_beam_top_k(roundtrip_leaf, 1).forms) == 4

    # Reconstructed beam populates 1-indexed beam_rank, beam_log_score, prior_probability.
    rec_beam = _make_reconstructed_beam(
        "proto_a",
        {
            "c1": [
                (("p", "a"), -0.1, "cog1"),
                (("b", "a"), -0.8, "cog1"),
                (("f", "a"), -1.5, "cog1"),
                (("v", "a"), -2.2, "cog1"),
            ]
        },
    )
    rec_lex = beam_to_lexicon(rec_beam)
    assert [f.beam_rank for f in rec_lex.forms] == [1, 2, 3, 4]
    assert all(f.beam_log_score is not None and f.prior_probability is not None for f in rec_lex.forms)

    # model_facing_form keeps beam_rank & prior_probability, omits internal beam_log_score.
    facing = model_facing_form(rec_lex.forms[0])
    assert facing["beam_rank"] == 1
    assert math.isclose(facing["prior_probability"], rec_lex.forms[0].prior_probability)
    assert "beam_log_score" not in facing
    assert "provenance" not in facing


# ---------------------------------------------------------------------------
# 2. survey_child_beam_top_k capping, canonicalization preservation & cache safety
# ---------------------------------------------------------------------------


def test_survey_child_beam_top_k_capping_preserves_metadata_and_cache_safety() -> None:
    beam_a = _make_reconstructed_beam(
        "child_a",
        {
            "c1": [
                (("p", "a"), -0.1, "cog1"),
                (("b", "a"), -0.5, "cog1"),
                (("m", "a"), -1.0, "cog1"),
                (("w", "a"), -2.0, "cog1"),
                (("v", "a"), -3.0, "cog1"),
            ]
        },
    )
    beam_b = _make_reconstructed_beam(
        "child_b",
        {
            "c1": [
                (("p", "a"), -0.1, "cog1"),
                (("f", "a"), -0.6, "cog1"),
                (("h", "a"), -1.2, "cog1"),
                (("t", "a"), -2.1, "cog1"),
                (("s", "a"), -3.1, "cog1"),
            ]
        },
    )
    lex_a = beam_to_lexicon(beam_a)
    lex_b = beam_to_lexicon(beam_b)
    aligner = LingPyAligner()

    uncapped_map, uncapped_work = evidence_map((lex_a, lex_b), aligner, survey_child_beam_top_k=None)
    capped_map, capped_work = evidence_map((lex_a, lex_b), aligner, survey_child_beam_top_k=3)
    assert uncapped_work.candidate_tuples == 25
    assert capped_work.candidate_tuples == 9
    assert len(capped_map.alignments) == 9
    assert all(
        m.beam_rank in {1, 2, 3}
        for aln in capped_map.alignments
        for m in aln.members
    )

    # Cache-hit beam_rank safety: earlier rank-2 tuple in cache must NOT overwrite later rank-1 tuple!
    shared_cache: dict = {}
    f_a_rank2 = LexicalForm(
        form_id="a:r2",
        variety_id="child_a",
        concept_id="c1",
        segments=("p", "a"),
        analysis=_make_analysis("a:r2", 2, "cog1"),
        beam_rank=2,
    )
    f_b_rank2 = LexicalForm(
        form_id="b:r2",
        variety_id="child_b",
        concept_id="c1",
        segments=("p", "a"),
        analysis=_make_analysis("b:r2", 2, "cog1"),
        beam_rank=2,
    )
    f_a_rank1 = f_a_rank2.model_copy(update={"beam_rank": 1})
    f_b_rank1 = f_b_rank2.model_copy(update={"beam_rank": 1})
    res_rank2 = align_tuple(
        (f_a_rank2, f_b_rank2), ("child_a", "child_b"), aligner, cache=shared_cache
    )
    assert [m.beam_rank for m in res_rank2.members] == [2, 2]
    counters = {"cache_hits": 0, "alignment_calls": 0}
    res_rank1 = align_tuple(
        (f_a_rank1, f_b_rank1),
        ("child_a", "child_b"),
        aligner,
        cache=shared_cache,
        counters=counters,
    )
    assert counters["cache_hits"] == 1
    assert [m.beam_rank for m in res_rank1.members] == [1, 1]


# ---------------------------------------------------------------------------
# 3. top1_support on csu-* and csp-* sets
# ---------------------------------------------------------------------------


def test_top1_support_on_leaf_and_reconstructed_csu_and_csp_sets() -> None:
    aligner = LingPyAligner()

    # Leaf-only node: top1_support == support everywhere, AlignmentMember.beam_rank omitted in JSON.
    leaf_a = LanguageLexicon(
        variety_id="A",
        name="A",
        forms=(
            LexicalForm(form_id="A:c1", variety_id="A", concept_id="c1", segments=("p", "a"), cognate_set_id="cog1"),
            LexicalForm(form_id="A:c2", variety_id="A", concept_id="c2", segments=("p", "i"), cognate_set_id="cog2"),
        ),
    )
    leaf_b = LanguageLexicon(
        variety_id="B",
        name="B",
        forms=(
            LexicalForm(form_id="B:c1", variety_id="B", concept_id="c1", segments=("f", "a"), cognate_set_id="cog1"),
            LexicalForm(form_id="B:c2", variety_id="B", concept_id="c2", segments=("f", "i"), cognate_set_id="cog2"),
        ),
    )
    leaf_map, _ = evidence_map((leaf_a, leaf_b), aligner)
    assert all(
        "beam_rank" not in m.model_dump(mode="json")
        for aln in leaf_map.alignments
        for m in aln.members
    )
    leaf_inv = build_correspondence_sets(leaf_map, node_ids=("A", "B"))
    for row in (*leaf_inv.sets, *leaf_inv.recurrence_patterns):
        assert row.top1_support == row.support

    # Internal reconstructed node: separate rank-1 (p, f) from rank-2 beam-tail noise (b, f).
    beam_a = _make_reconstructed_beam(
        "N1",
        {
            "c1": [(("p", "a"), -0.1, "cog1"), (("b", "a"), -1.0, "cog1")],
            "c2": [(("p", "i"), -0.1, "cog2"), (("b", "i"), -1.0, "cog2")],
            "c3": [(("b", "u"), -0.1, "cog3"), (("p", "u"), -1.0, "cog3")],
        },
    )
    beam_b = _make_reconstructed_beam(
        "N2",
        {
            "c1": [(("f", "a"), -0.1, "cog1")],
            "c2": [(("f", "i"), -0.1, "cog2")],
            "c3": [(("f", "u"), -0.1, "cog3")],
        },
    )
    rec_map, _ = evidence_map(
        (beam_to_lexicon(beam_a), beam_to_lexicon(beam_b)),
        aligner,
        survey_child_beam_top_k=3,
    )
    rec_inv = build_correspondence_sets(rec_map, node_ids=("N1", "N2"))

    # Pooled csp-* patterns:
    # (p, f): attested in cog1 (top1), cog2 (top1), cog3 (rank2) -> support=3, top1_support=2
    # (b, f): attested in cog1 (rank2), cog2 (rank2), cog3 (top1) -> support=3, top1_support=1
    by_seg = {p.segments: p for p in rec_inv.recurrence_patterns}
    assert by_seg[("p", "f")].support == 3
    assert by_seg[("p", "f")].top1_support == 2
    assert by_seg[("b", "f")].support == 3
    assert by_seg[("b", "f")].top1_support == 1

    # Local csu-* sets:
    csu_by_key = {(s.segments, s.scope_id): s for s in rec_inv.sets}
    assert csu_by_key[(("p", "f"), "cog:cog1")].top1_support == 1
    assert csu_by_key[(("p", "f"), "cog:cog3")].top1_support == 0
    assert csu_by_key[(("b", "f"), "cog:cog1")].top1_support == 0
    assert csu_by_key[(("b", "f"), "cog:cog3")].top1_support == 1

    # CorrespondenceSet validation & omission when None.
    legacy = CorrespondenceSet(segments=("p", "f"), support=2, concept_count=2)
    assert "top1_support" not in legacy.model_dump(mode="json")
    with pytest.raises(ValueError, match="top1_support cannot exceed support"):
        CorrespondenceSet(segments=("p", "f"), support=1, top1_support=2, concept_count=1)


# ---------------------------------------------------------------------------
# 4. ProtoInventoryAssembler parity, AgenticNodeReconstructor, CLI & B09
# ---------------------------------------------------------------------------


def test_assembler_top_k_parity_does_not_mutate_input_beams() -> None:
    beam_a = _make_reconstructed_beam(
        "N1",
        {
            "c1": [
                (("p", "a"), -0.1, "cog1"),
                (("b", "a"), -0.5, "cog1"),
                (("t", "a"), -1.0, "cog1"),
                (("k", "a"), -2.0, "cog1"),
                (("s", "a"), -3.0, "cog1"),
            ]
        },
    )
    beam_b = _make_reconstructed_beam(
        "N2",
        {
            "c1": [
                (("p", "a"), -0.1, "cog1"),
                (("f", "a"), -0.5, "cog1"),
                (("h", "a"), -1.0, "cog1"),
                (("x", "a"), -2.0, "cog1"),
                (("z", "a"), -3.0, "cog1"),
            ]
        },
    )
    policy = BeamPolicy(survey_child_beam_top_k=3)
    ctx = AgentContext(
        node_id="proto",
        child_beams=(beam_a, beam_b),
        child_lexicons=(beam_to_lexicon(beam_a), beam_to_lexicon(beam_b)),
        aligner=LingPyAligner(),
        beam_policy=policy,
    )
    inv_sets, aln_map = node_inventory(
        ctx, segmentation_overlay_id=None, alignment_overlay_id=None
    )
    # Commit all top-3 local sets so every column resolves cleanly.
    commitments = tuple(
        CorrespondenceCommitment(
            set_id=s.set_id,
            reflexes=s.segments,
            proto_segment=s.segments[0] or s.segments[1],
            support=s.support,
            confidence=0.95,
            rationale="test",
            directionality_rationale="test" if len(set(s.segments)) > 1 else None,
        )
        for s in inv_sets.sets
    )
    committed = CommittedProtoInventory(
        evidence_contract_version=EVIDENCE_CONTRACT_VERSION,
        evidence_revision=aln_map.evidence_revision,
        column_bindings=column_bindings(aln_map, ("N1", "N2")),
        request=CommitProtoInventoryArgs(
            node_id="proto",
            child_node_ids=("N1", "N2"),
            commitments=commitments,
            residue_policy=ResiduePolicy.DROP,
            summary="top-k parity test",
        ),
    )
    asm = ProtoInventoryAssembler(beam_width=5, beam_policy=policy)
    step = asm.reconstruct("proto", (beam_a, beam_b), inventory=committed)
    # Full 5-candidate input beams are preserved untouched for checkpoint equality.
    assert len(step.input_beams[0].distributions[0].candidates) == 5
    assert len(step.input_beams[1].distributions[0].candidates) == 5
    # Only 3x3 = 9 candidate tuples evaluated, never rank 4-5.
    assert step.diagnostics.assembly_work is not None
    assert step.diagnostics.assembly_work.candidate_tuples == 9


def test_reconstructor_cli_resume_and_b09_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orch = AgentOrchestrator(_DummyProvider())
    # Default AgenticNodeReconstructor sets survey_child_beam_top_k=3.
    rec_default = AgenticNodeReconstructor(orch)
    assert rec_default.survey_child_beam_top_k == DEFAULT_SURVEY_CHILD_BEAM_TOP_K == 3
    assert rec_default.beam_policy.survey_child_beam_top_k == 3
    assert rec_default.assembler.beam_policy.survey_child_beam_top_k == 3

    # Explicit BeamPolicy() keeps survey_child_beam_top_k=None unless overridden.
    rec_explicit_none = AgenticNodeReconstructor(orch, beam_policy=BeamPolicy())
    assert rec_explicit_none.survey_child_beam_top_k is None
    assert rec_explicit_none.beam_policy.survey_child_beam_top_k is None

    rec_override = AgenticNodeReconstructor(
        orch, beam_policy=BeamPolicy(normalize_column_outcomes=True), survey_child_beam_top_k=2
    )
    assert rec_override.survey_child_beam_top_k == 2
    assert rec_override.beam_policy.normalize_column_outcomes is True

    with pytest.raises(ValueError, match="survey_child_beam_top_k disagrees"):
        AgenticNodeReconstructor(
            orch,
            beam_policy=BeamPolicy(survey_child_beam_top_k=4),
            survey_child_beam_top_k=2,
        )

    # Bare BeamPolicy() stays default and omits unset keys.
    assert BeamPolicy().is_default is True
    assert BeamPolicy().settings_dict() == {}

    # CLI flags & auto max_group_deviations + --resume mismatch detection.
    parser = cli._parser()
    base_argv = [
        "infer",
        "--input",
        "dummy.json",
        "--model",
        "test-model",
        "--no-preflight",
        "--reasoning-history",
        "drop",
    ]
    args_default = parser.parse_args(base_argv)
    pol_def, _ = cli._beam_policy_and_extensions_from_args(args_default)
    assert pol_def.survey_child_beam_top_k == 3
    assert pol_def.max_group_deviations is None

    args_soft = parser.parse_args([*base_argv, "--soft-unequal-alternatives"])
    pol_soft, _ = cli._beam_policy_and_extensions_from_args(args_soft)
    assert pol_soft.max_group_deviations == 1

    args_none = parser.parse_args(
        [*base_argv, "--survey-child-beam-top-k", "none", "--soft-unequal-alternatives", "--max-group-deviations", "unlimited"]
    )
    pol_none, _ = cli._beam_policy_and_extensions_from_args(args_none)
    assert pol_none.survey_child_beam_top_k is None
    assert pol_none.max_group_deviations is None

    # --resume detects changing --survey-child-beam-top-k via "the child beam survey cap".
    _, sha3, _, comp3 = cli._provider_and_configuration(args_default)
    args_k5 = parser.parse_args([*base_argv, "--survey-child-beam-top-k", "5"])
    _, sha5, _, comp5 = cli._provider_and_configuration(args_k5)
    assert sha3 != sha5
    ckpt = FamilyCheckpoint(
        run_id="r",
        input_sha256="in",
        configuration_sha256=sha3,
        normalized_tree_sha256="tr",
        configuration_components=comp3,
        compatibility_policy="operational-retry-v1",
    )
    mismatches = cli._resume_mismatches(
        ckpt,
        input_sha256="in",
        tree_sha256="tr",
        configuration_sha256=sha5,
        components=comp5,
    )
    assert "the child beam survey cap" in mismatches

    # B09 benchmark profile & B08 invariance.
    assert "B09" in probe.SUPPORTED_STAGES
    assert probe.B09_DEFAULT_BEAM_POLICY == BeamPolicy(
        normalize_column_outcomes=True,
        soft_unequal_alternatives=True,
        expand_single_unit_residue_ties=True,
        tied_confidence_threshold=None,
        survey_child_beam_top_k=3,
        max_group_deviations=1,
        peripheral_residue_policy="cladistic_tie",
    )
    assert probe.B08_DEFAULT_BEAM_POLICY.survey_child_beam_top_k is None
    assert probe.B08_DEFAULT_BEAM_POLICY.max_group_deviations is None
    assert probe.B08_DEFAULT_BEAM_POLICY.peripheral_residue_policy == "witness_default"

    b09_dir = tmp_path / "b09-polynesian-gemini-benchmark"
    b09_prof = probe.resolve_benchmark_profile(b09_dir)
    assert b09_prof.stage == "B09"
    assert b09_prof.family == "polynesian"
    assert b09_prof.beam_policy == probe.B09_DEFAULT_BEAM_POLICY
    assert b09_prof.phoneme_class_mode == "model"
    assert b09_prof.report_extensions == ("assembly_provenance", "context_association")

    b08_prof = probe.resolve_benchmark_profile(tmp_path / "b08-polynesian-gemini-benchmark")
    assert b08_prof.beam_policy == probe.B08_DEFAULT_BEAM_POLICY
    assert b08_prof.phoneme_class_mode == "off"

    monkeypatch.setenv("GEMINI_API_KEY", "offline-b09-key")
    b09_s1 = parser.parse_args([*probe.stage1_argv(b09_dir)[3:], "--no-preflight"])
    b09_pol, _ = cli._beam_policy_and_extensions_from_args(b09_s1)
    assert b09_pol == probe.B09_DEFAULT_BEAM_POLICY
    assert b09_s1.phoneme_class_mode == "model"

    b08_dir = tmp_path / "b08-polynesian-gemini-benchmark"
    b08_s1 = parser.parse_args([*probe.stage1_argv(b08_dir)[3:], "--no-preflight"])
    b08_pol, _ = cli._beam_policy_and_extensions_from_args(b08_s1)
    assert b08_pol == probe.B08_DEFAULT_BEAM_POLICY
    assert b08_s1.phoneme_class_mode == "off"


# ---------------------------------------------------------------------------
# 5. max_group_deviations=1 combinatorial single-deviation pruning
# ---------------------------------------------------------------------------


def _committed_outcome(
    col_idx: int,
    reflexes: tuple[str | None, ...],
    proto: str | None,
    confidence: float,
    *,
    competing: tuple[tuple[str | None, float], ...] = (),
    set_id: str = "csu-1",
    unit_id: str = "cog:1",
) -> ColumnOutcome:
    return ColumnOutcome(
        resolution=ColumnResolution(
            column_index=col_idx,
            reflexes=reflexes,
            proto_segment=proto,
            set_id=set_id,
            resolved_by="set",
            unit_id=unit_id,
            competing_choices=tuple(
                CompetingChoice(
                    set_id=f"{set_id}-alt-{idx}",
                    proto_segment=seg,
                    confidence=conf,
                )
                for idx, (seg, conf) in enumerate(competing)
            ),
        ),
        log_mass=math.log(confidence),
        reading=frozenset() if proto is None else frozenset({proto}),
    )


def _residue_outcome(
    col_idx: int,
    reflexes: tuple[str | None, ...],
    proto: str | None,
    *,
    unit_id: str = "cog:1",
) -> ColumnOutcome:
    return ColumnOutcome(
        resolution=ColumnResolution(
            column_index=col_idx,
            reflexes=reflexes,
            proto_segment=proto,
            set_id=None,
            resolved_by="residue_policy",
            unit_id=unit_id,
        ),
        log_mass=RESIDUE_COLUMN_LOG_MASS,
        reading=frozenset() if proto is None else frozenset({proto}),
    )


@pytest.mark.parametrize("confidence", [0.95, 0.85])
def test_max_group_deviations_prunes_double_flips_keeps_single_flips_and_exact_ties(
    confidence: float,
) -> None:
    # Two independent subordinate-alternative columns (p vs f, t vs k).
    outcomes = (
        _committed_outcome(0, ("p", "f"), "p", confidence, set_id="csu-0"),
        _committed_outcome(1, ("t", "k"), "t", confidence, set_id="csu-1"),
    )
    uncapped = _expand_tied_outcomes(
        outcomes,
        None,
        policy=BeamPolicy(normalize_column_outcomes=True, soft_unequal_alternatives=True),
    )
    capped = _expand_tied_outcomes(
        outcomes,
        None,
        policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
            max_group_deviations=1,
        ),
    )
    uncapped_forms = {tuple(o.resolution.proto_segment for o in v) for v in uncapped}
    capped_forms = {tuple(o.resolution.proto_segment for o in v) for v in capped}
    assert uncapped_forms == {("p", "t"), ("f", "t"), ("p", "k"), ("f", "k")}
    # g<=1 keeps base (p, t) + both single flips (f, t) & (p, k), pruning chimera (f, k)!
    assert capped_forms == {("p", "t"), ("f", "t"), ("p", "k")}

    # Exact 0.50-0.50 ties have Δg = 0: BOTH ties expand to all 4 combos even with max_group_deviations=1 (and 0)!
    exact_ties = (
        _committed_outcome(
            0, ("p", "f"), "p", 0.5, competing=(("f", 0.5),), set_id="csu-t0"
        ),
        _committed_outcome(
            1, ("t", "k"), "t", 0.5, competing=(("k", 0.5),), set_id="csu-t1"
        ),
    )
    for g_cap in (0, 1):
        tie_variants = _expand_tied_outcomes(
            exact_ties,
            None,
            policy=BeamPolicy(
                normalize_column_outcomes=True,
                soft_unequal_alternatives=True,
                max_group_deviations=g_cap,
            ),
        )
        tie_forms = {tuple(o.resolution.proto_segment for o in v) for v in tie_variants}
        assert tie_forms == {("p", "t"), ("f", "t"), ("p", "k"), ("f", "k")}

    # Single-unit residue ties (RESIDUE_TIE_SECONDARY_PENALTY = 1e-6) count as Δg=1 per group.
    residue_cols = (
        _residue_outcome(0, ("p", "f"), "p"),
        _residue_outcome(1, ("t", "k"), "t"),
    )
    res_capped = _expand_tied_outcomes(
        residue_cols,
        None,
        policy=BeamPolicy(
            expand_single_unit_residue_ties=True,
            max_group_deviations=1,
        ),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
    )
    res_forms = {tuple(o.resolution.proto_segment for o in v) for v in res_capped}
    assert res_forms == {("p", "t"), ("f", "t"), ("p", "k")}

    # Contiguous gapped morpheme toggle spanning 2 columns is ONE lock-step group (Δg = 1 <= 1).
    gapped_morpheme = (
        _committed_outcome(0, ("k", None), "k", 0.85, set_id="csu-g0"),
        _committed_outcome(1, ("a", None), "a", 0.85, set_id="csu-g1"),
        _committed_outcome(2, ("p", "p"), "p", 1.0, set_id="csu-g2"),
    )
    gapped_capped = _expand_tied_outcomes(
        gapped_morpheme,
        None,
        policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
            max_group_deviations=1,
        ),
    )
    gapped_forms = {tuple(o.resolution.proto_segment for o in v) for v in gapped_capped}
    assert gapped_forms == {("k", "a", "p"), (None, None, "p")}


# ---------------------------------------------------------------------------
# 6. Creation-time payload slimming & orchestrator compaction
# ---------------------------------------------------------------------------


def test_get_alignments_candidate_mode_form_ids_bypass_and_leaf_synonyms() -> None:
    beam_a = _make_reconstructed_beam(
        "N1",
        {
            "c1": [
                (("p", "a"), -0.1, "cog1"),
                (("b", "a"), -0.6, "cog1"),
                (("m", "a"), -1.1, "cog1"),
                (("w", "a"), -2.1, "cog1"),
            ]
        },
    )
    beam_b = _make_reconstructed_beam(
        "N2",
        {
            "c1": [
                (("f", "a"), -0.1, "cog1"),
                (("h", "a"), -0.6, "cog1"),
                (("s", "a"), -1.1, "cog1"),
                (("x", "a"), -2.1, "cog1"),
            ]
        },
    )
    ctx = AgentContext(
        node_id="proto",
        child_beams=(beam_a, beam_b),
        child_lexicons=(beam_to_lexicon(beam_a), beam_to_lexicon(beam_b)),
        aligner=LingPyAligner(),
        beam_policy=BeamPolicy(survey_child_beam_top_k=3),
    )

    # Default candidate_mode="top1": 1x1=1 alignment, 6 lower-ranked forms filtered (3 per child).
    res_top1 = get_alignments(
        GetAlignmentsArgs(node_ids=("N1", "N2"), concept_ids=("c1",)),
        ctx,
        "aln-top1",
    )
    assert len(res_top1.alignment_map.alignments) == 1
    assert res_top1.filtered_candidate_count == 6
    dumped_top1 = res_top1.model_dump(mode="json")
    assert dumped_top1["filtered_candidate_count"] == 6

    # candidate_mode="beam": 3x3=9 alignments, 2 rank-4 forms filtered (1 per child).
    res_beam = get_alignments(
        GetAlignmentsArgs(node_ids=("N1", "N2"), concept_ids=("c1",), candidate_mode="beam"),
        ctx,
        "aln-beam",
    )
    assert len(res_beam.alignment_map.alignments) == 9
    assert res_beam.filtered_candidate_count == 2

    # Explicit form_ids bypasses candidate_mode even for rank-4 forms!
    rank4_a = ctx.lexicon("N1").forms[3].form_id
    rank4_b = ctx.lexicon("N2").forms[3].form_id
    res_explicit = get_alignments(
        GetAlignmentsArgs(node_ids=("N1", "N2"), form_ids=(rank4_a, rank4_b)),
        ctx,
        "aln-explicit",
    )
    assert len(res_explicit.alignment_map.alignments) == 1
    assert res_explicit.filtered_candidate_count == 0
    assert "filtered_candidate_count" not in res_explicit.model_dump(mode="json")
    assert [m.beam_rank for m in res_explicit.alignment_map.alignments[0].members] == [4, 4]

    # Observed leaf synonyms are NEVER filtered under candidate_mode="top1".
    leaf_a = LanguageLexicon(
        variety_id="LA",
        name="LA",
        forms=(
            LexicalForm(form_id="LA:c1:1", variety_id="LA", concept_id="c1", segments=("p", "a"), cognate_set_id="cog1"),
            LexicalForm(form_id="LA:c1:2", variety_id="LA", concept_id="c1", segments=("b", "a"), cognate_set_id="cog1"),
        ),
    )
    leaf_b = LanguageLexicon(
        variety_id="LB",
        name="LB",
        forms=(
            LexicalForm(form_id="LB:c1:1", variety_id="LB", concept_id="c1", segments=("f", "a"), cognate_set_id="cog1"),
        ),
    )
    leaf_ctx = AgentContext(
        node_id="leaf_proto",
        child_lexicons=(leaf_a, leaf_b),
        aligner=LingPyAligner(),
    )
    leaf_res = get_alignments(
        GetAlignmentsArgs(node_ids=("LA", "LB"), concept_ids=("c1",)),
        leaf_ctx,
        "aln-leaf",
    )
    assert len(leaf_res.alignment_map.alignments) == 2
    assert leaf_res.filtered_candidate_count == 0
    assert "filtered_candidate_count" not in leaf_res.model_dump(mode="json")

    # Orchestrator read-only summary records candidate_mode.
    rec = _ToolResultRecord(
        index=0,
        call_id="c1",
        name="get_alignments",
        arguments={"node_ids": ["N1", "N2"], "concept_ids": ["c1"], "candidate_mode": "beam"},
    )
    summary = _extract_read_only_summary(
        rec, json.dumps({"ok": True, "result": res_beam.model_dump(mode="json")})
    )
    assert summary["candidate_mode"] == "beam"


def test_orchestrator_cascade_supersedes_older_sound_law_preview() -> None:
    orch = AgentOrchestrator(_DummyProvider())
    messages = _MessageLog()
    big_sound_law = json.dumps(
        {"validation_call_id": "sl-1", "report": {"results": ["x" * 1500]}}
    )
    messages.append(
        LLMMessage(
            role=MessageRole.TOOL,
            name="test_sound_law",
            tool_call_id="sl-1",
            content=big_sound_law,
        )
    )
    messages.append(
        LLMMessage(
            role=MessageRole.TOOL,
            name="test_rule_cascade",
            tool_call_id="cas-1",
            content=json.dumps({"validation_call_id": "cas-1"}),
        )
    )
    state = _RunState(started_at="2026-01-01T00:00:00Z", started_monotonic=0.0)
    state.live_preview_results.append(
        _PreviewResultRecord(
            index=0,
            call_id="sl-1",
            name="test_sound_law",
            argument_sha256="a",
            validation_id="sl-1",
            inventory_id=None,
            executable=None,
            commit_ready=None,
            covered_set_count=None,
            unaccounted_column_rate=None,
        )
    )
    state.live_preview_results.append(
        _PreviewResultRecord(
            index=1,
            call_id="cas-1",
            name="test_rule_cascade",
            argument_sha256="b",
            validation_id="cas-1",
            inventory_id=None,
            executable=None,
            commit_ready=None,
            covered_set_count=None,
            unaccounted_column_rate=None,
        )
    )
    eligible = orch._collect_preview_compaction_candidates(state, messages)
    assert len(eligible) == 1
    assert eligible[0][0].call_id == "sl-1"
    assert eligible[0][1] == "cas-1"


@pytest.mark.skipif(
    not (B08_POLY_EXP / "runs/polynesian-gemini/checkpoint.json").exists(),
    reason="Banked B08 Polynesian artifacts not present in checkout",
)
def test_banked_b08_central_eastern_t20_and_t9_payload_slimming() -> None:
    ckpt = CheckpointStore(B08_POLY_EXP / "runs/polynesian-gemini/checkpoint.json").load()
    marq = ckpt.steps_by_node["marquesic"].output_beam
    tahi = ckpt.steps_by_node["tahitic"].output_beam
    ctx = AgentContext(
        node_id="central_eastern",
        child_beams=(marq, tahi),
        child_lexicons=(beam_to_lexicon(marq), beam_to_lexicon(tahi)),
        aligner=LingPyAligner(),
        beam_policy=BeamPolicy(survey_child_beam_top_k=3),
    )
    trajs = TrajectoryDatasetBuilder.read_jsonl(
        B08_POLY_EXP / "runs/polynesian-gemini/trajectories.jsonl"
    )
    ce_calls = [
        call
        for t in trajs
        if t.node_id == "central_eastern"
        for msg in t.messages
        for call in msg.tool_calls
    ]
    cascade_calls = [c for c in ce_calls if c.name == "test_rule_cascade"]
    assert cascade_calls
    for call in cascade_calls:
        res_sum = run_test_rule_cascade(
            CascadeArgs.model_validate_json(
                json.dumps({**call.arguments, "detail": "summary"})
            ),
            ctx,
            "b08-t20-summary",
        )
        assert res_sum.final_forms == ()
        assert res_sum.final_forms_truncated is True
        assert res_sum.convergence is not None
        assert len(res_sum.changed_form_samples) <= 15
        assert len(res_sum.unchanged_form_samples) <= 10
        assert len(res_sum.model_dump_json().encode("utf-8")) < 30_000

    big_aln_calls = [
        c
        for c in ce_calls
        if c.name == "get_alignments" and len(c.arguments.get("concept_ids", [])) >= 8
    ]
    assert big_aln_calls
    t9_args = big_aln_calls[0].arguments
    res_t9_top1 = get_alignments(
        GetAlignmentsArgs.model_validate_json(json.dumps({**t9_args, "candidate_mode": "top1"})),
        ctx,
        "b08-t9-top1",
    )
    res_t9_beam = get_alignments(
        GetAlignmentsArgs.model_validate_json(json.dumps({**t9_args, "candidate_mode": "beam"})),
        ctx,
        "b08-t9-beam",
    )
    assert len(res_t9_top1.alignment_map.alignments) == len(t9_args["concept_ids"])
    assert len(res_t9_top1.model_dump_json().encode("utf-8")) < 40_000
    assert len(res_t9_top1.model_dump_json().encode("utf-8")) < len(
        res_t9_beam.model_dump_json().encode("utf-8")
    )
