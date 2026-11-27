"""Stage 1 Wave 1B audit regression tests for CLI, AgentContext, AgenticNodeReconstructor, and prompts."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.orchestrator import (
    AgentOrchestrator,
    RunBudgetExceeded,
    failed_node_trajectory,
)
from cognate_reconstruction.agent.reconstructor import (
    AgenticNodeReconstructor,
    _apply_overlay,
)
from cognate_reconstruction.agent.request_journal import (
    USAGE_RECORDED_EVENT,
    JsonlRequestJournal,
    read_request_journal,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    LLMToolDefinition,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.inventory_evidence import node_inventory
from cognate_reconstruction.agent.trajectory import (
    JsonlTrajectorySink,
    TrajectoryDatasetBuilder,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.inventory import CommittedProtoInventory
from cognate_reconstruction.schemas.lexicon import (
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassDefinition,
    PhonemeClassFileSpec,
    load_phoneme_classes_file,
)
from cognate_reconstruction.schemas.rules import AnchorPolicy
from cognate_reconstruction.traversal import (
    CheckpointStore,
    FamilyCheckpoint,
    RuleBasedReconstructor,
)
from cognate_reconstruction.traversal.beam import make_leaf_beam
from tests.workbench.test_abrupt_interruption import AbruptExit, Scripted
from tests.workbench.test_resume_integrity import _infer, _node_id, _prepare
from tests.workbench.test_wave2_phoneme_classes import (
    _base_shared_claims,
    _stop_coda_context,
)


def _exec(
    ctx: AgentContext,
    name: str,
    cid: str,
    *,
    protocol: str = "stored-hypothesis",
    **args: Any,
):
    return default_tool_registry(inventory_protocol=protocol).execute(
        LLMToolCall(call_id=cid, name=name, arguments=args),
        ctx,
    )


def _multi_level_payload() -> WorkbenchPayload:
    def _lex(vid: str, segs: tuple[str, ...]) -> LanguageLexicon:
        return LanguageLexicon(
            variety_id=vid,
            name=vid,
            forms=(
                LexicalForm(
                    form_id=f"{vid}:water",
                    variety_id=vid,
                    concept_id="water",
                    segments=segs,
                ),
            ),
        )

    return WorkbenchPayload(
        lexicons=(
            _lex("A", ("p", "a", "t", "a")),
            _lex("B", ("p", "a", "t", "a")),
            _lex("C", ("p", "a", "t", "a")),
        ),
        newick="((A,B)X,C)ROOT;",
    )


# ---------------------------------------------------------------------------
# 1. (1A #2) `segment_morphemes` commit + `--resume`
# ---------------------------------------------------------------------------


def test_segment_morphemes_inventory_commit_survives_cli_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Committing node X with `segment_morphemes` must preserve pre-overlay input_beams so --resume succeeds."""
    (tmp_path / "input.json").write_text(
        _multi_level_payload().model_dump_json(), encoding="utf-8"
    )

    class SegmentThenInterruptProvider:
        model = "test-model"

        def __init__(self) -> None:
            self.turn_by_node: dict[str, int] = {}
            self.overlay_id: str | None = None
            self.hypothesis_id: str | None = None
            self.form_id_a: str | None = None

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            **kwargs: Any,
        ) -> LLMMessage:
            node = _node_id(messages)
            if node == "ROOT":
                raise RuntimeError("planned interruption before ROOT")
            turn = self.turn_by_node.get(node, 0) + 1
            self.turn_by_node[node] = turn
            for msg in messages:
                if msg.role is not MessageRole.TOOL or not msg.content:
                    continue
                body = json.loads(msg.content)
                if not body.get("ok"):
                    continue
                if msg.name == "search_forms":
                    for hit in body["result"]["hits"]:
                        if hit["node_id"] == "A":
                            self.form_id_a = hit["form"]["form_id"]
                elif msg.name == "segment_morphemes":
                    self.overlay_id = body["result"]["segmentation_overlay_id"]
                elif msg.name == "test_proto_assembly":
                    self.hypothesis_id = body["result"]["hypothesis_id"]
            if turn == 1:
                return LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id="sf",
                            name="search_forms",
                            arguments={"concept_ids": ["water"]},
                        ),
                    ),
                )
            if turn == 2:
                assert self.form_id_a is not None
                return LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id="seg",
                            name="segment_morphemes",
                            arguments={
                                "segmentations": [
                                    {
                                        "form_id": self.form_id_a,
                                        "segments": ["p", "a", "+", "t", "a"],
                                    }
                                ],
                                "rationale": "mark compound boundary in A",
                            },
                        ),
                    ),
                )
            if turn == 3:
                assert self.overlay_id is not None
                return LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id="pv",
                            name="test_proto_assembly",
                            arguments={
                                "segmentation_overlay_id": self.overlay_id,
                                "choices": [],
                                "residue_policy": "retain_from_witness",
                                "residue_witness_child_id": "A",
                            },
                        ),
                    ),
                )
            assert self.hypothesis_id is not None
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="cm",
                        name="commit_reconstruction",
                        arguments={
                            "node_id": node,
                            "hypothesis_id": self.hypothesis_id,
                            "anomalies": [],
                            "summary": "commit X with segmentation overlay",
                        },
                    ),
                ),
            )

    provider1 = SegmentThenInterruptProvider()
    with pytest.raises(SystemExit):
        _infer(
            tmp_path,
            monkeypatch,
            "--run-id",
            "run-seg-resume",
            "--fail-fast",
            provider=provider1,
        )
    assert provider1.overlay_id is not None

    checkpoint = CheckpointStore(tmp_path / "checkpoint.json").load()
    assert list(checkpoint.steps_by_node) == ["X"]
    # Input beams stored on checkpoint must be the pre-overlay leaf forms (without '+').
    a_beam = checkpoint.steps_by_node["X"].input_beams[0]
    assert a_beam.distributions[0].candidates[0].segments == ("p", "a", "t", "a")
    # Trajectory commit still preserves the segmentation_overlay_id for faithful replay.
    trajs = TrajectoryDatasetBuilder.read_jsonl(tmp_path / "trajectories.jsonl")
    x_traj = next(t for t in trajs if t.node_id == "X" and t.completed)
    assert x_traj.committed_reconstruction is not None
    assert x_traj.committed_reconstruction.request.segmentation_overlay_id == provider1.overlay_id

    # Resuming at ROOT must succeed without ValueError on step.input_beams != child_beams.
    resumed = Scripted()
    _infer(tmp_path, monkeypatch, "--resume", provider=resumed)
    assert resumed.nodes == ["ROOT"]
    final_ckpt = CheckpointStore(tmp_path / "checkpoint.json").load()
    assert list(final_ckpt.steps_by_node) == ["X", "ROOT"]


# ---------------------------------------------------------------------------
# 2. (1A #8) Homophonous leaf synonym overlay in `_apply_overlay`
# ---------------------------------------------------------------------------


def test_apply_overlay_homophonous_leaf_synonyms_distinct_and_merged() -> None:
    """Editing one of two homophonous leaf synonyms must never crash `_apply_overlay`."""
    # Case A: distinct cognate memberships -> 2 candidates with distinct PieceSource form_ids.
    lex_a_distinct = LanguageLexicon(
        variety_id="A",
        name="A",
        forms=(
            LexicalForm(
                form_id="A:water:1",
                variety_id="A",
                concept_id="water",
                segments=("p", "a", "t", "a"),
                cognate_set_id="1",
            ),
            LexicalForm(
                form_id="A:water:2",
                variety_id="A",
                concept_id="water",
                segments=("p", "a", "t", "a"),
                cognate_set_id="2",
            ),
        ),
    )
    lex_b = LanguageLexicon(
        variety_id="B",
        name="B",
        forms=(
            LexicalForm(
                form_id="B:water:1",
                variety_id="B",
                concept_id="water",
                segments=("p", "a", "t", "a"),
            ),
        ),
    )
    beam_a_distinct = make_leaf_beam(lex_a_distinct, beam_width=5)
    ctx_a = AgentContext(
        node_id="P",
        child_lexicons=(lex_a_distinct, lex_b),
        child_beams=(beam_a_distinct, make_leaf_beam(lex_b, beam_width=5)),
        aligner=LingPyAligner(),
    )
    seg_res = _exec(
        ctx_a,
        "segment_morphemes",
        "s1",
        segmentations=[{"form_id": "A:water:1", "segments": ["p", "a", "+", "t", "a"]}],
        rationale="segment only first homophonous synonym",
    )
    assert seg_res.ok, seg_res.error
    overlaid_distinct = _apply_overlay(
        beam_a_distinct, ctx_a, seg_res.result["segmentation_overlay_id"]
    )
    segs_distinct = sorted(c.segments for c in overlaid_distinct.distributions[0].candidates)
    assert segs_distinct == [("p", "a", "+", "t", "a"), ("p", "a", "t", "a")]

    # Case B: identical whole:unknown homophonous synonyms merged into 1 leaf candidate ->
    # editing ONLY one splits the candidate cleanly into 2 valid candidates summing to 1.0.
    lex_a_merged = LanguageLexicon(
        variety_id="A",
        name="A",
        forms=(
            LexicalForm(
                form_id="A:water:1",
                variety_id="A",
                concept_id="water",
                segments=("p", "a", "t", "a"),
            ),
            LexicalForm(
                form_id="A:water:2",
                variety_id="A",
                concept_id="water",
                segments=("p", "a", "t", "a"),
            ),
        ),
    )
    beam_a_merged = make_leaf_beam(lex_a_merged, beam_width=5)
    assert len(beam_a_merged.distributions[0].candidates) == 1
    ctx_b = AgentContext(
        node_id="P",
        child_lexicons=(lex_a_merged, lex_b),
        child_beams=(beam_a_merged, make_leaf_beam(lex_b, beam_width=5)),
        aligner=LingPyAligner(),
    )
    seg_res_b = _exec(
        ctx_b,
        "segment_morphemes",
        "s2",
        segmentations=[{"form_id": "A:water:1", "segments": ["p", "a", "+", "t", "a"]}],
        rationale="segment one of two merged homophonous synonyms",
    )
    assert seg_res_b.ok, seg_res_b.error
    overlaid_merged = _apply_overlay(
        beam_a_merged, ctx_b, seg_res_b.result["segmentation_overlay_id"]
    )
    dist = overlaid_merged.distributions[0]
    assert sorted(c.segments for c in dist.candidates) == [
        ("p", "a", "+", "t", "a"),
        ("p", "a", "t", "a"),
    ]
    assert abs(sum(c.probability for c in dist.candidates) - 1.0) < 1e-8
    assert dist.candidates[0].probability == pytest.approx(0.5)
    assert dist.candidates[1].probability == pytest.approx(0.5)

    # Case C: unifying both distinct homophonous synonyms to the same model analysis_claim merges cleanly
    # instead of raising duplicate (segments, compatibility_key).
    seg_res_c = _exec(
        ctx_a,
        "segment_morphemes",
        "s3",
        segmentations=[
            {
                "form_id": "A:water:1",
                "segments": ["p", "a", "t", "a"],
                "analysis_claim": [
                    {
                        "unit_id": "cog:1",
                        "cognate_set_id": "1",
                        "segment_indices": [0, 1, 2, 3],
                    }
                ],
            },
            {
                "form_id": "A:water:2",
                "segments": ["p", "a", "t", "a"],
                "analysis_claim": [
                    {
                        "unit_id": "cog:1",
                        "cognate_set_id": "1",
                        "segment_indices": [0, 1, 2, 3],
                    }
                ],
            },
        ],
        rationale="unify synonym cognate IDs",
    )
    assert seg_res_c.ok, seg_res_c.error
    overlaid_unified = _apply_overlay(
        beam_a_distinct, ctx_a, seg_res_c.result["segmentation_overlay_id"]
    )
    assert len(overlaid_unified.distributions[0].candidates) == 1
    assert overlaid_unified.distributions[0].candidates[0].segments == ("p", "a", "t", "a")


# ---------------------------------------------------------------------------
# 3. (1A #6) `anchor_match_factor` threading into `AgentContext`
# ---------------------------------------------------------------------------


def test_anchor_match_factor_validation_and_threading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lex_a = LanguageLexicon(
        variety_id="A",
        name="A",
        forms=(LexicalForm(form_id="A:w", variety_id="A", concept_id="w", segments=("p", "a")),),
    )
    lex_b = LanguageLexicon(
        variety_id="B",
        name="B",
        forms=(LexicalForm(form_id="B:w", variety_id="B", concept_id="w", segments=("p", "a")),),
    )
    default_ctx = AgentContext(
        node_id="P", child_lexicons=(lex_a, lex_b), aligner=LingPyAligner()
    )
    assert default_ctx.anchor_match_factor == 100.0

    for bad in (0.5, 0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="anchor_match_factor"):
            AgentContext(
                node_id="P",
                child_lexicons=(lex_a, lex_b),
                aligner=LingPyAligner(),
                anchor_match_factor=bad,  # type: ignore[arg-type]
            )

    seen_factors: list[float] = []
    original_run = AgentOrchestrator.run

    def capture_run(self: AgentOrchestrator, context: AgentContext):
        seen_factors.append(context.anchor_match_factor)
        return original_run(self, context)

    monkeypatch.setattr(AgentOrchestrator, "run", capture_run)
    _prepare(tmp_path)
    _infer(
        tmp_path,
        monkeypatch,
        "--run-id",
        "run-anchor-factor",
        "--anchor-policy",
        AnchorPolicy.SCORED.value,
        "--anchor-match-factor",
        "7.5",
        provider=Scripted(),
    )
    assert seen_factors == [7.5, 7.5]


# ---------------------------------------------------------------------------
# 4. (1A #7) `PhonemeClassReviewHook` re-desugaring & `--proposed-phoneme-classes-dir`
# ---------------------------------------------------------------------------


def test_phoneme_class_review_hook_redesugars_commitments_claims_and_output_beam(
    tmp_path: Path,
) -> None:
    """When the review hook narrows `$STOP_CODA` from {p,t,k,ʔ} to {p,t}, commitments,
    approved_shared_claims, derived_rules, and the assembled output beam must reflect {p,t}."""

    class NarrowingReviewHook:
        def review_proposed_classes(
            self,
            *,
            node_id: str,
            proposed: PhonemeClassFileSpec,
            artifact_path: Path | None = None,
        ) -> PhonemeClassFileSpec:
            assert node_id == "PROTO_P"
            assert artifact_path is not None and artifact_path.exists()
            narrowed = tuple(
                c.model_copy(
                    update={
                        "members": ("p", "t"),
                        "description": "Narrowed to labial/coronal stops by reviewer",
                    }
                )
                if c.class_id == "STOP_CODA"
                else c
                for c in proposed.classes
            )
            return PhonemeClassFileSpec(classes=narrowed)

    class ModelClassProvider:
        model = "scripted/model-pclass"

        def __init__(self) -> None:
            self.turns = 0
            self.hypothesis_id: str | None = None

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            **kwargs: Any,
        ) -> LLMMessage:
            node_id = _node_id(messages)
            self.turns += 1
            for msg in messages:
                if msg.role is MessageRole.TOOL and msg.name == "test_proto_assembly" and msg.content:
                    body = json.loads(msg.content)
                    if body["ok"]:
                        self.hypothesis_id = body["result"]["hypothesis_id"]
            if self.turns == 1:
                return LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id="sc",
                            name="summarize_correspondences",
                            arguments={"reading": "recurrence", "min_support": 1},
                        ),
                    ),
                )
            if self.turns == 2:
                ctx = _stop_coda_context(phoneme_class_mode="model")
                inv, _ = node_inventory(
                    ctx, segmentation_overlay_id=None, alignment_overlay_id=None
                )
                tone_pat = next(
                    p for p in inv.recurrence_patterns if p.segments == ("⁵⁵", "⁴")
                )
                return LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id="pv",
                            name="test_proto_assembly",
                            arguments={
                                "phoneme_classes": [
                                    {
                                        "class_id": "STOP_CODA",
                                        "features": ["consonantal", "stop", "coda"],
                                        "members": ["p", "t", "k", "ʔ"],
                                    }
                                ],
                                "shared_claims": _base_shared_claims(ctx)
                                + [
                                    {
                                        "pattern_id": tone_pat.set_id,
                                        "member_set_ids": list(tone_pat.member_set_ids),
                                        "proto_segment": "⁵⁵",
                                        "confidence": 0.9,
                                        "conditioning": "$STOP_CODA _",
                                        "rationale": "tone after stop coda",
                                        "directionality_rationale": "checked tone lowering in B",
                                    }
                                ],
                                "residue_policy": "drop",
                            },
                        ),
                    ),
                )
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="cm",
                        name="commit_reconstruction",
                        arguments={
                            "node_id": node_id,
                            "hypothesis_id": self.hypothesis_id,
                            "anomalies": [],
                            "summary": "commit with proposed STOP_CODA",
                        },
                    ),
                ),
            )

    proposed_dir = tmp_path / "proposed"
    orchestrator = AgentOrchestrator(
        ModelClassProvider(),
        instructions="Commit inventory.",
        registry=default_tool_registry(inventory_protocol="stored-hypothesis"),
        trajectory_sink=JsonlTrajectorySink(tmp_path / "trajectories.jsonl"),
        run_id="run-review-redesugar",
        configuration_sha256="cfg-review",
    )
    rec = AgenticNodeReconstructor(
        orchestrator,
        fail_fast=True,
        phoneme_class_mode="model",
        phoneme_class_review_hook=NarrowingReviewHook(),
        proposed_phoneme_classes_dir=proposed_dir,
    )
    base_ctx = _stop_coda_context(phoneme_class_mode="model")
    child_beams = tuple(
        make_leaf_beam(lexicon, beam_width=16) for lexicon in base_ctx.child_lexicons
    )
    step = rec.reconstruct("PROTO_P", child_beams)

    committed = rec.trajectories[-1].committed_reconstruction
    assert isinstance(committed, CommittedProtoInventory)
    assert committed.phoneme_classes[0].members == ("p", "t")
    tone_claims = [
        c for c in committed.approved_shared_claims if c.proto_segment == "⁵⁵"
    ]
    assert len(tone_claims) == 1
    assert tone_claims[0].conditioning == "{p, t} _"
    tone_commitments = [
        c for c in committed.request.commitments if c.proto_segment == "⁵⁵"
    ]
    assert tone_commitments
    assert all(
        c.conditioning is not None and c.conditioning.to_dsl() == "{p, t} _"
        for c in tone_commitments
    )

    # The assembled output beam must actually reflect the reviewer's narrowed `{p, t} _`:
    # c_p and c_t keep '⁵⁵'; c_k and c_q no longer match and drop '⁵⁵' under residue_policy='drop'.
    by_concept = {
        d.concept_id: d.candidates[0].segments for d in step.output_beam.distributions
    }
    assert by_concept["c_p"] == ("a", "p", "⁵⁵")
    assert by_concept["c_t"] == ("a", "t", "⁵⁵")
    assert by_concept["c_k"] == ("a", "k")
    assert by_concept["c_q"] == ("a", "ʔ")


def test_cli_proposed_phoneme_classes_dir_wiring_and_digest_invariance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--proposed-phoneme-classes-dir` wires into AgenticNodeReconstructor without altering configuration_sha256."""
    _prepare(tmp_path)
    monkeypatch.setattr(cli, "LiteLLMProvider", lambda *a, **k: Scripted())
    parser = cli._parser()
    base_argv = [
        "infer",
        "--input",
        str(tmp_path / "input.json"),
        "--model",
        "test-model",
        "--no-preflight",
        "--reasoning-history",
        "drop",
        "--phoneme-class-mode",
        "model",
    ]
    args_without = parser.parse_args(base_argv)
    args_with = parser.parse_args(
        [*base_argv, "--proposed-phoneme-classes-dir", str(tmp_path / "proposed_out")]
    )
    _, sha_without, _, comp_without = cli._provider_and_configuration(args_without)
    _, sha_with, _, comp_with = cli._provider_and_configuration(args_with)
    assert sha_without == sha_with
    assert comp_without == comp_with

    # Verify the CLI passes proposed_phoneme_classes_dir into AgenticNodeReconstructor.
    captured_dirs: list[Path | None] = []
    orig_init = cli.AgenticNodeReconstructor.__init__

    def spy_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        captured_dirs.append(self.proposed_phoneme_classes_dir)

    monkeypatch.setattr(cli.AgenticNodeReconstructor, "__init__", spy_init)
    proposed_dir = tmp_path / "proposed_out"
    _infer(
        tmp_path,
        monkeypatch,
        "--run-id",
        "run-pclass-dir",
        "--phoneme-class-mode",
        "model",
        "--proposed-phoneme-classes-dir",
        str(proposed_dir),
        provider=Scripted(),
    )
    assert captured_dirs == [proposed_dir]


# ---------------------------------------------------------------------------
# 5. (1A #14) Post-`run()` fallback guard, torn UTF-8 tail, & crash-safe summary
# ---------------------------------------------------------------------------


def test_post_run_fallback_guard_preserves_trajectory_and_reraises_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Post-`run()` failures fall back when fail_fast=False (preserving trajectories),
    and always re-raise run-level errors like RunBudgetExceeded."""
    dataset = ingest_payload(_multi_level_payload())
    lex_a, lex_b = dataset.lexicons[0], dataset.lexicons[1]
    child_beams = (
        make_leaf_beam(lex_a, beam_width=5),
        make_leaf_beam(lex_b, beam_width=5),
    )

    from cognate_reconstruction.agent import reconstructor as rec_mod

    # 1. Ordinary post-run ValueError with fail_fast=False -> fallback step + preserved trajectory.
    traj_path = tmp_path / "fallback_trajs.jsonl"
    orch = AgentOrchestrator(
        Scripted(),
        instructions="Commit.",
        trajectory_sink=JsonlTrajectorySink(traj_path),
        run_id="run-post-fallback",
        configuration_sha256="cfg",
    )
    rec = AgenticNodeReconstructor(orch, fail_fast=False)

    def boom_overlay(beam, context, overlay_id):
        raise ValueError("simulated post-run overlay crash")

    monkeypatch.setattr(rec_mod, "_apply_overlay", boom_overlay)
    step = rec.reconstruct("X", child_beams)
    assert step.diagnostics.failure_fallback is True
    assert len(rec.node_failures) == 1
    assert rec.node_failures[0].error_type == "ValueError"
    assert rec.node_failures[0].trajectory_id is not None
    assert len(rec.trajectories) == 1
    assert rec.trajectories[0].completed is False
    assert "simulated post-run overlay crash" in (rec.trajectories[0].failure or "")
    saved_trajs = TrajectoryDatasetBuilder.read_jsonl(traj_path)
    assert len(saved_trajs) == 1
    assert saved_trajs[0].trajectory_id == rec.node_failures[0].trajectory_id

    # 2. fail_fast=True -> re-raises while preserving trajectory on error + sink.
    traj_path_ff = tmp_path / "ff_trajs.jsonl"
    rec_ff = AgenticNodeReconstructor(
        AgentOrchestrator(
            Scripted(),
            instructions="Commit.",
            trajectory_sink=JsonlTrajectorySink(traj_path_ff),
            run_id="run-post-ff",
            configuration_sha256="cfg",
        ),
        fail_fast=True,
    )
    with pytest.raises(ValueError, match="simulated post-run overlay crash") as caught_ff:
        rec_ff.reconstruct("X", child_beams)
    assert failed_node_trajectory(caught_ff.value) is not None
    assert len(TrajectoryDatasetBuilder.read_jsonl(traj_path_ff)) == 1

    # 3. RunBudgetExceeded post-run -> ALWAYS re-raises even with fail_fast=False!
    def boom_budget(beam, context, overlay_id):
        raise RunBudgetExceeded("post-run budget exceeded")

    monkeypatch.setattr(rec_mod, "_apply_overlay", boom_budget)
    rec_budget = AgenticNodeReconstructor(
        AgentOrchestrator(
            Scripted(),
            instructions="Commit.",
            trajectory_sink=JsonlTrajectorySink(tmp_path / "budget_trajs.jsonl"),
            run_id="run-post-budget",
            configuration_sha256="cfg",
        ),
        fail_fast=False,
    )
    with pytest.raises(RunBudgetExceeded, match="post-run budget exceeded"):
        rec_budget.reconstruct("X", child_beams)
    assert len(rec_budget.node_failures) == 0
    assert len(rec_budget.trajectories) == 1


def test_torn_utf8_journal_tail_cleaned_before_resume_usage_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A torn multi-byte UTF-8 sequence at EOF of `.requests.jsonl` must be dropped before reading on --resume."""
    _prepare(tmp_path)
    with pytest.raises(AbruptExit):
        _infer(
            tmp_path,
            monkeypatch,
            "--run-id",
            "run-utf8-tail",
            "--max-total-turns",
            "8",
            provider=Scripted(crash_node="X"),
        )
    journal_path = tmp_path / "checkpoint.requests.jsonl"
    # Append valid prefix plus truncated 3-byte UTF-8 sequence (e.g. first 2 bytes of 'ʔ' U+0294 / '⁵' U+2075).
    with journal_path.open("ab") as handle:
        handle.write(b'{"run_id": "run-utf8-tail", "event": "turn", "note": "\xe2\x81')

    resumed = Scripted()
    _infer(
        tmp_path,
        monkeypatch,
        "--resume",
        "--max-total-turns",
        "8",
        provider=resumed,
    )
    assert resumed.nodes == ["X", "ROOT"]
    # Every line in the journal is now valid UTF-8 JSON.
    lines = journal_path.read_text(encoding="utf-8").splitlines()
    assert all(isinstance(json.loads(line), dict) for line in lines)
    summary = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["usage"]["turns"] == 4


def test_crash_between_run_summary_replace_and_usage_recorded_never_double_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the process dies right after atomically replacing run_summary.json and BEFORE
    appending USAGE_RECORDED_EVENT to the request journal, --resume must never double-count
    turns, cost, or elapsed time — even across another abrupt crash."""
    _prepare(tmp_path)

    # Intercept JsonlRequestJournal.record to crash right on USAGE_RECORDED_EVENT during Run 1!
    original_record = JsonlRequestJournal.record
    crashed_on_marker = []

    def crash_on_usage_recorded(self: JsonlRequestJournal, event: str, **fields: object) -> None:
        if event == USAGE_RECORDED_EVENT and not crashed_on_marker:
            crashed_on_marker.append(True)
            raise AbruptExit("crash between run_summary replace and usage_recorded")
        original_record(self, event, **fields)

    monkeypatch.setattr(JsonlRequestJournal, "record", crash_on_usage_recorded)
    with pytest.raises(AbruptExit):
        _infer(
            tmp_path,
            monkeypatch,
            "--run-id",
            "run-summary-window",
            "--stop-after-node",
            "X",
            provider=Scripted(cost=0.25),
        )
    assert crashed_on_marker == [True]
    # run_summary.json IS on disk with watermark, while the journal has NO usage_recorded marker!
    summary_after_crash = json.loads(
        (tmp_path / "run_summary.json").read_text(encoding="utf-8")
    )
    assert "usage_journal_watermark" in summary_after_crash
    assert summary_after_crash["usage"]["turns"] == 1
    assert summary_after_crash["usage"]["reported_cost_usd"] == pytest.approx(0.25)
    journal_lines = [
        json.loads(line)
        for line in (tmp_path / "checkpoint.requests.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert not any(r.get("event") == USAGE_RECORDED_EVENT for r in journal_lines)

    # Now restore normal journaling, simulate an abrupt crash on ROOT during Run 2,
    # and then finish on Run 3 — verify zero double-counting of Run 1's X!
    monkeypatch.setattr(JsonlRequestJournal, "record", original_record)
    with pytest.raises(AbruptExit):
        _infer(
            tmp_path,
            monkeypatch,
            "--resume",
            provider=Scripted(crash_node="ROOT", uncommitted=1, cost=0.25),
        )
    resumed = Scripted(cost=0.25)
    _infer(tmp_path, monkeypatch, "--resume", provider=resumed)
    assert resumed.nodes == ["ROOT"]

    final_summary = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    usage = final_summary["usage"]
    # Run 1 X: 1 turn ($0.25)
    # Run 2 ROOT lost: 2 turns (1 priced response $0.25 + 1 in-flight without cost)
    # Run 3 ROOT: 1 turn ($0.25)
    # Total: 4 turns (NOT 5!), $0.75 (NOT $1.00!), 2 unrecorded_requests.
    assert usage["turns"] == 4
    assert usage["reported_cost_usd"] == pytest.approx(0.75)
    assert usage["unrecorded_requests"] == 2
    assert usage["responses_without_cost"] == 1


# ---------------------------------------------------------------------------
# 6. (1A #18) `strict-v1` checkpoint resume Wave 1/2 flag refusal & metadata
# ---------------------------------------------------------------------------


def _make_strict_v1_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FamilyCheckpoint:
    _prepare(tmp_path)
    monkeypatch.setattr(cli, "LiteLLMProvider", lambda *a, **k: Scripted())
    args = cli._parser().parse_args(
        [
            "infer",
            "--input",
            str(tmp_path / "input.json"),
            "--model",
            "test-model",
            "--output",
            str(tmp_path / "result.json"),
            "--trajectories",
            str(tmp_path / "trajectories.jsonl"),
            "--checkpoint",
            str(tmp_path / "checkpoint.json"),
            "--quiet",
            "--no-events",
        ]
    )
    _, strict_sha, _, strict_components = cli._provider_and_configuration(
        args, compatibility_policy="strict-v1"
    )
    input_text = (tmp_path / "input.json").read_text(encoding="utf-8")
    dataset = ingest_payload(WorkbenchPayload.model_validate_json(input_text))
    ckpt = FamilyCheckpoint(
        run_id="run-strict-v1",
        input_sha256=cli._hash_text(input_text),
        configuration_sha256=strict_sha,
        normalized_tree_sha256=cli._hash_text(dataset.tree.newick),
        configuration_components=strict_components,
        compatibility_policy="strict-v1",
    )
    CheckpointStore(tmp_path / "checkpoint.json").save(ckpt)
    return ckpt


@pytest.mark.parametrize(
    "wave_flag_args,expected_fragment",
    [
        (["--survey-child-beam-top-k", "2"], "--survey-child-beam-top-k"),
        (["--survey-child-beam-top-k", "3"], "--survey-child-beam-top-k"),
        (["--max-group-deviations", "1"], "--max-group-deviations"),
        (["--peripheral-residue-policy", "cladistic_tie"], "--peripheral-residue-policy"),
        (["--phoneme-class-mode", "model"], "--phoneme-class-mode"),
        (["--report-extension", "assembly_provenance"], "--report-extension"),
        (["--proposed-phoneme-classes-dir", "/tmp/pclass"], "--proposed-phoneme-classes-dir"),
    ],
)
def test_strict_v1_resume_refuses_wave1_wave2_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    wave_flag_args: list[str],
    expected_fragment: str,
) -> None:
    """Resuming a `strict-v1` checkpoint with Wave 1/2 flags must fail loudly instead of silently ignoring them."""
    _make_strict_v1_checkpoint(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as caught:
        _infer(tmp_path, monkeypatch, "--resume", *wave_flag_args, provider=Scripted())
    assert caught.value.code == 2
    err = capsys.readouterr().err
    assert "strict-v1" in err
    assert expected_fragment in err


def test_strict_v1_resume_without_wave_flags_succeeds_with_accurate_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resuming a `strict-v1` checkpoint without Wave 1/2 flags succeeds and does NOT log phantom Wave 1/2 settings."""
    _make_strict_v1_checkpoint(tmp_path, monkeypatch)
    _infer(tmp_path, monkeypatch, "--resume", provider=Scripted())
    summary = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["complete"] is True
    assert "survey_child_beam_top_k" not in summary
    assert "max_group_deviations" not in summary
    assert "peripheral_residue_policy" not in summary
    assert "phoneme_class_mode" not in summary


# ---------------------------------------------------------------------------
# 7. (1B #6) Atomic `_write_json`
# ---------------------------------------------------------------------------


def test_write_json_is_atomic_with_fsync_and_cleans_up_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fsyncs: list[int] = []
    replaces: list[tuple[Path, Path]] = []
    orig_fsync = cli.os.fsync
    orig_replace = cli.os.replace

    def spy_fsync(fd: int) -> None:
        fsyncs.append(fd)
        orig_fsync(fd)

    def spy_replace(src: Any, dst: Any) -> None:
        replaces.append((Path(src), Path(dst)))
        orig_replace(src, dst)

    monkeypatch.setattr(cli.os, "fsync", spy_fsync)
    monkeypatch.setattr(cli.os, "replace", spy_replace)

    dest = tmp_path / "nested" / "result.json"
    cli._write_json(dest, '{"ok": true}')
    assert dest.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert len(fsyncs) == 1
    assert len(replaces) == 1
    assert replaces[0][0].parent == dest.parent
    assert replaces[0][0].name.startswith(".result.json.")
    assert replaces[0][1] == dest
    assert not any(p.name.endswith(".tmp") for p in dest.parent.iterdir())

    # On failure during os.replace, existing target stays intact and temp file is removed.
    def fail_replace(src: Any, dst: Any) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(cli.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        cli._write_json(dest, '{"ok": false}')
    assert dest.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert not any(p.name.endswith(".tmp") for p in dest.parent.iterdir())


# ---------------------------------------------------------------------------
# 8. Stage 1 prompt contract checks
# ---------------------------------------------------------------------------


def test_stage1_prompt_contracts_documented() -> None:
    prompts_dir = (
        Path(__file__).resolve().parents[2]
        / "cognate_reconstruction"
        / "agent"
        / "prompts"
    )
    system_text = (prompts_dir / "system_prompt.md").read_text(encoding="utf-8")
    stored_text = (prompts_dir / "stored_hypothesis.md").read_text(encoding="utf-8")

    for text in (system_text, stored_text):
        assert 'proto_segment="+"' in text
        assert "pspan-*" in text
        assert "strictly outrank" in text
        assert "include_member_set_ids=true" in text
        assert 'phoneme_class_mode: "model"' in text
    assert "drop_restoration_keys" in stored_text
