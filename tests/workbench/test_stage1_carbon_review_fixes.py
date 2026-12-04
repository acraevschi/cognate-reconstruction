"""Regression tests for Stage 1 Carbon Review #1 core fixes (P1 #1, P1 #3, P2 #4-#8)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.orchestrator import AgentOrchestrator, RunBudgetExceeded
from cognate_reconstruction.agent.providers.errors import (
    ProviderError,
    ProviderFailureMetadata,
)
from cognate_reconstruction.agent.reconstructor import (
    AgenticNodeReconstructor,
    _collect_symbolic_conditionings,
    _redesugar_committed_inventory,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.inventory_evidence import (
    apply_alignment_overrides,
    node_inventory,
)
from cognate_reconstruction.agent.tools.local_witnesses import (
    _select_outside_varieties,
    _tree_hop_distances,
)
from cognate_reconstruction.agent.tools.stored_hypothesis import _patch_restorations
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.evaluation.run import step_from_artifact
from cognate_reconstruction.rules.parser import parse_environment
from cognate_reconstruction.schemas.alignment import (
    AlignmentMember,
    AlignmentResult,
    CorrespondenceDetail,
    MultipleAlignmentMap,
)
from cognate_reconstruction.schemas.evidence import (
    EvidenceColumn,
    EvidencePiece,
    FormAnalysis,
)
from cognate_reconstruction.schemas.ingestion import (
    IngestedDataset,
    TreeArtifact,
    TreeOrigin,
)
from cognate_reconstruction.schemas.inventory import (
    AlignmentOverride,
    ColumnResolution,
    CommittedProtoInventory,
    CommitProtoInventoryArgs,
    CorrespondenceCommitment,
    ResiduePolicy,
    SegmentRestoration,
    SharedCorrespondenceClaim,
    normalize_conditioning_string,
)
from cognate_reconstruction.schemas.lexicon import (
    ConceptMetadata,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.phoneme_classes import PhonemeClassDefinition
from cognate_reconstruction.schemas.rules import AnchorPolicy
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
    NodeEvidence,
    NodeReconstructionContext,
    ReconstructionStep,
)
from cognate_reconstruction.traversal.assembler import (
    ColumnOutcome,
    ProtoInventoryAssembler,
    _assembled_analysis,
)
from cognate_reconstruction.traversal.beam import BeamPolicy, make_leaf_beam
from cognate_reconstruction.traversal.reconstructor import RuleBasedReconstructor
from cognate_reconstruction.traversal.traverser import TreeTraverser
from cognate_reconstruction.tree import parse_newick


def _lex(
    variety_id: str,
    words: dict[str, tuple[str, ...]],
) -> LanguageLexicon:
    return LanguageLexicon(
        variety_id=variety_id,
        name=variety_id,
        forms=tuple(
            LexicalForm(
                form_id=f"{variety_id}:{cid}",
                variety_id=variety_id,
                concept_id=cid,
                segments=segs,
                cognate_set_id=f"cog:{cid}",
            )
            for cid, segs in words.items()
        ),
    )


def _commitment(
    reflexes: tuple[str | None, ...],
    proto: str | None,
    *,
    set_id: str = "s1",
    confidence: float = 0.8,
    conditioning=None,
    rationale: str = "test commitment",
) -> CorrespondenceCommitment:
    return CorrespondenceCommitment(
        set_id=set_id,
        reflexes=reflexes,
        proto_segment=proto,
        support=1,
        confidence=confidence,
        conditioning=conditioning,
        rationale=rationale,
        directionality_rationale="outgroup supported" if proto is None else None,
    )


def _exec(
    ctx: AgentContext,
    tool_name: str,
    call_id: str = "c1",
    *,
    protocol: str = "stored-hypothesis",
    **arguments: Any,
):
    reg = default_tool_registry(inventory_protocol=protocol)
    return reg.execute(
        LLMToolCall(call_id=call_id, name=tool_name, arguments=arguments),
        ctx,
    )


# ---------------------------------------------------------------------------
# P1 #1: Empty variant_index == 0 must not drop non-empty alternative variants
# ---------------------------------------------------------------------------


def test_p1_1_empty_variant0_preserves_soft_unequal_threshold_and_residue_variants() -> None:
    beams_2 = (
        make_leaf_beam(_lex("A", {"c1": ("t",)}), beam_width=5),
        make_leaf_beam(_lex("B", {"c1": ("k",)}), beam_width=5),
    )

    # 1. Wave 1 soft_unequal_alternatives=True: deletion (0.7) vs retention 't' (0.6)
    #    decided_by_equal_confidence is False, yet variant 1 ('t',) must survive!
    inv_soft = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=(
                _commitment(("t", "k"), None, set_id="s-del", confidence=0.7),
                _commitment(("t", "k"), "t", set_id="s-keep", confidence=0.6),
            ),
            residue_policy=ResiduePolicy.DROP,
            summary="soft unequal deletion vs retention",
        )
    )
    step_soft = ProtoInventoryAssembler(
        beam_width=5,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
        ),
    ).reconstruct("P", beams_2, inventory=inv_soft)
    assert len(step_soft.output_beam.distributions) == 1
    assert ("t",) in {
        c.segments for c in step_soft.output_beam.distributions[0].candidates
    }

    # 2. tied_confidence_threshold=0.75 on a 0.6 deletion commitment with a competing
    #    committed retention rival (0.55): non-empty tied retention variant must survive!
    inv_thresh = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=(
                _commitment(("t", "k"), None, set_id="s-del", confidence=0.6),
                _commitment(("t", "k"), "t", set_id="s-keep", confidence=0.55),
            ),
            residue_policy=ResiduePolicy.DROP,
            summary="low-confidence deletion with rival under threshold",
        )
    )
    step_thresh = ProtoInventoryAssembler(
        beam_width=5,
        tied_confidence_threshold=0.75,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            tied_confidence_threshold=0.75,
        ),
    ).reconstruct("P", beams_2, inventory=inv_thresh)
    assert len(step_thresh.output_beam.distributions) == 1
    assert ("t",) in {
        c.segments for c in step_thresh.output_beam.distributions[0].candidates
    }

    # 3. expand_single_unit_residue_ties=True with peripheral_residue_policy="witness_default"
    #    on a pure-residue concept where witness child A does not attest c1 (no committed
    #    stem deletion): variant 0 is empty, residue tie variants ('t',) and ('k',) survive!
    beams_res = (
        make_leaf_beam(_lex("A", {"c_other": ("x",)}), beam_width=5),
        make_leaf_beam(_lex("B", {"c1": ("t",), "c_other": ("x",)}), beam_width=5),
        make_leaf_beam(_lex("C", {"c1": ("k",), "c_other": ("x",)}), beam_width=5),
    )
    inv_res = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B", "C"),
            commitments=(
                _commitment(("x", "x", "x"), "x", set_id="s-x-keep", confidence=0.9),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="A",
            summary="witness A absent on pure-residue c1 (None, t, k)",
        )
    )
    step_res = ProtoInventoryAssembler(
        beam_width=5,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            expand_single_unit_residue_ties=True,
            peripheral_residue_policy="witness_default",
        ),
    ).reconstruct("P", beams_res, inventory=inv_res)
    by_cid = {d.concept_id: d for d in step_res.output_beam.distributions}
    assert "c1" in by_cid
    c1_segs = {c.segments for c in by_cid["c1"].candidates}
    assert ("t",) in c1_segs
    assert ("k",) in c1_segs

    # 4. Control: single non-tied explicit deletion under DROP (1 variant) still deletes concept.
    inv_del = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=(
                _commitment(("t", "k"), None, set_id="s-del", confidence=0.9),
            ),
            residue_policy=ResiduePolicy.DROP,
            summary="explicit non-tied deletion",
        )
    )
    step_del = ProtoInventoryAssembler(
        beam_width=5,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
        ),
    ).reconstruct("P", beams_2, inventory=inv_del)
    assert step_del.output_beam.distributions == ()


# ---------------------------------------------------------------------------
# P1 #3: Exhausted retryable unknown ProviderError increments responses_without_cost
# ---------------------------------------------------------------------------


def _minimal_agent_context(node_id: str = "P1") -> AgentContext:
    return AgentContext(
        node_id=node_id,
        child_lexicons=(
            _lex("A", {"c1": ("p", "a")}),
            _lex("B", {"c1": ("p", "a")}),
        ),
        aligner=LingPyAligner(),
    )


def test_p1_3_exhausted_retryable_unknown_error_blocks_subsequent_budget() -> None:
    calls: list[str] = []

    class PersistentUnknownRetryableProvider:
        model = "fake/retryable-unknown"

        def complete(self, messages, tools, **kwargs):
            calls.append("call")
            raise ProviderError(
                "gateway timeout",
                metadata=ProviderFailureMetadata(
                    response_state="unknown",
                    retryable=True,
                ),
            )

    orch = AgentOrchestrator(
        PersistentUnknownRetryableProvider(),
        instructions="Test.",
        max_retries=1,
        retry_backoff_seconds=0.0,
        jitter_fn=lambda _: 0.0,
        max_total_cost_usd=5.0,
    )
    with pytest.raises(ProviderError) as exc_info:
        orch.run(_minimal_agent_context("N1"))
    assert exc_info.value.stop_reason == "attempt_limit"
    assert len(calls) == 2
    assert orch.usage_snapshot()["responses_without_cost"] == 1

    # Subsequent node under --max-total-cost-usd must immediately trip RunBudgetExceeded
    # without making another provider call!
    with pytest.raises(RunBudgetExceeded, match="provider cost unavailable"):
        orch.run(_minimal_agent_context("N2"))
    assert len(calls) == 2


def test_p1_3_retryable_unknown_elapsed_limit_and_recovery_accounting() -> None:
    # 1. Exhausting retry wall-clock time during _wait_for_retry increments responses_without_cost once.
    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds + 10.0  # jump past max_retry_seconds deadline

    class SlowRetryUnknownProvider:
        model = "fake/slow-unknown"

        def complete(self, messages, tools, **kwargs):
            raise ProviderError(
                "504 timeout",
                metadata=ProviderFailureMetadata(
                    response_state="unknown",
                    retryable=True,
                ),
            )

    orch_wait = AgentOrchestrator(
        SlowRetryUnknownProvider(),
        instructions="Test.",
        max_retries=5,
        max_retry_seconds=5.0,
        retry_backoff_seconds=1.0,
        jitter_fn=lambda _: 0.0,
        clock_fn=fake_clock,
        sleep_fn=fake_sleep,
        max_total_cost_usd=10.0,
    )
    with pytest.raises(ProviderError) as exc_wait:
        orch_wait.run(_minimal_agent_context("N_WAIT"))
    assert exc_wait.value.stop_reason == "retry_elapsed_limit"
    assert orch_wait.usage_snapshot()["responses_without_cost"] == 1

    # 2. Non-retryable unknown error is counted exactly once (not double-counted).
    class NonRetryableUnknownProvider:
        model = "fake/non-retry-unknown"

        def complete(self, messages, tools, **kwargs):
            raise ProviderError(
                "unknown non-retryable",
                metadata=ProviderFailureMetadata(
                    response_state="unknown",
                    retryable=False,
                ),
            )

    orch_nr = AgentOrchestrator(
        NonRetryableUnknownProvider(),
        instructions="Test.",
        max_retries=2,
        retry_backoff_seconds=0.0,
        jitter_fn=lambda _: 0.0,
    )
    with pytest.raises(ProviderError):
        orch_nr.run(_minimal_agent_context("N_NR"))
    assert orch_nr.usage_snapshot()["responses_without_cost"] == 1

    # 3. Retryable unknown error that RECOVERS with a priced response keeps responses_without_cost == 0.
    attempts = [0]

    class RecoveringUnknownProvider:
        model = "fake/recovering"

        def complete(self, messages, tools, **kwargs):
            attempts[0] += 1
            if attempts[0] == 1:
                raise ProviderError(
                    "transient 504",
                    metadata=ProviderFailureMetadata(
                        response_state="unknown",
                        retryable=True,
                    ),
                )
            return ProviderResponse(
                message=LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id="cm",
                            name="commit_reconstruction",
                            arguments={
                                "node_id": "N_OK",
                                "rules": [],
                                "anomalies": [],
                                "summary": "identity",
                            },
                        ),
                    ),
                ),
                metadata=ProviderResponseMetadata(
                    usage=ProviderUsage(
                        input_tokens=10,
                        output_tokens=10,
                        total_tokens=20,
                        cost_usd=0.01,
                    ),
                ),
            )

    orch_ok = AgentOrchestrator(
        RecoveringUnknownProvider(),
        instructions="Test.",
        max_retries=2,
        retry_backoff_seconds=0.0,
        jitter_fn=lambda _: 0.0,
        max_total_cost_usd=1.0,
    )
    orch_ok.run(_minimal_agent_context("N_OK"))
    assert attempts[0] == 2
    assert orch_ok.usage_snapshot()["responses_without_cost"] == 0


# ---------------------------------------------------------------------------
# P2 #4: Phylogenetic proximity ranking via TreeTraverser -> AgentContext.tree
# ---------------------------------------------------------------------------


def test_p2_4_tree_threaded_into_context_and_ranks_outgroups_by_hop_distance() -> None:
    # Tree topology:
    #   ((A,B)TARGET, CLOSE_OG)CLADE_1  is sibling to  ((FAR1,FAR2)FAR_CLADE, FAR3)OUTER
    # Hop distances from TARGET:
    #   CLOSE_OG: TARGET -> CLADE_1 -> CLOSE_OG = 2 hops
    #   FAR3:     TARGET -> CLADE_1 -> ROOT -> OUTER -> FAR3 = 4 hops
    #   FAR1:     TARGET -> CLADE_1 -> ROOT -> OUTER -> FAR_CLADE -> FAR1 = 5 hops
    newick = "(((A,B)TARGET,CLOSE_OG)CLADE_1,((FAR1,FAR2)FAR_CLADE,FAR3)OUTER)ROOT;"
    dataset = IngestedDataset(
        tree=TreeArtifact(
            newick=newick,
            origin=TreeOrigin.PROVIDED,
            leaf_variety_ids=("A", "B", "CLOSE_OG", "FAR1", "FAR2", "FAR3"),
        ),
        concepts=(
            ConceptMetadata(concept_id="c1", gloss="water"),
            ConceptMetadata(concept_id="c2", gloss="fire"),
            ConceptMetadata(concept_id="c3", gloss="stone"),
        ),
        lexicons=(
            _lex("A", {"c1": ("p", "a"), "c2": ("t", "i"), "c3": ("k", "u")}),
            _lex("B", {"c1": ("p", "a"), "c2": ("t", "i"), "c3": ("k", "u")}),
            # CLOSE_OG shares only 1 concept; FAR1 shares all 3 concepts!
            _lex("CLOSE_OG", {"c1": ("p", "a")}),
            _lex("FAR1", {"c1": ("p", "a"), "c2": ("t", "i"), "c3": ("k", "u")}),
            _lex("FAR2", {"c1": ("p", "a"), "c2": ("t", "i"), "c3": ("k", "u")}),
            _lex("FAR3", {"c1": ("p", "a"), "c2": ("t", "i"), "c3": ("k", "u")}),
        ),
    )

    captured_contexts: dict[str, NodeReconstructionContext] = {}
    base_reconstructor = RuleBasedReconstructor(beam_width=3)

    class CapturingReconstructor:
        def reconstruct(
            self,
            parent_node_id,
            children,
            *,
            rules=(),
            anomalies=(),
            anchors=(),
            evidence_context=None,
        ):
            assert evidence_context is not None
            captured_contexts[parent_node_id] = evidence_context
            return base_reconstructor.reconstruct(
                parent_node_id,
                children,
                rules=rules,
                anomalies=anomalies,
                anchors=anchors,
                evidence_context=evidence_context,
            )

    TreeTraverser(beam_width=3, reconstructor=CapturingReconstructor()).traverse(dataset)

    target_ev = captured_contexts["TARGET"]
    assert target_ev.tree is not None
    # tree MUST be excluded from JSON serialization / digests!
    dumped = target_ev.model_dump(mode="json")
    assert "tree" not in dumped
    assert '"tree"' not in target_ev.model_dump_json()

    # Threading through AgenticNodeReconstructor -> AgentContext.tree:
    seen_agent_trees: list[object] = []

    class CaptureTreeOrchestrator:
        def run(self, context: AgentContext):
            seen_agent_trees.append(context.tree)
            raise RuntimeError("stop-after-capture")

    agent_rec = AgenticNodeReconstructor(
        CaptureTreeOrchestrator(),  # type: ignore[arg-type]
        fail_fast=True,
    )
    with pytest.raises(RuntimeError, match="stop-after-capture"):
        agent_rec.reconstruct(
            "TARGET",
            (
                make_leaf_beam(_lex("A", {"c1": ("p", "a")}), beam_width=3),
                make_leaf_beam(_lex("B", {"c1": ("p", "a")}), beam_width=3),
            ),
            evidence_context=target_ev,
        )
    assert len(seen_agent_trees) == 1
    assert seen_agent_trees[0] is target_ev.tree

    # Verify _tree_hop_distances and _select_outside_varieties rank CLOSE_OG ahead of FAR1!
    agent_ctx = AgentContext(
        node_id="TARGET",
        child_lexicons=(
            _lex("A", {"c1": ("p", "a"), "c2": ("t", "i"), "c3": ("k", "u")}),
            _lex("B", {"c1": ("p", "a"), "c2": ("t", "i"), "c3": ("k", "u")}),
        ),
        aligner=LingPyAligner(),
        evidence=target_ev.available_nodes,
        tree=target_ev.tree,
    )
    hops = _tree_hop_distances(agent_ctx.tree, "TARGET")
    assert hops["CLOSE_OG"] == 2
    assert hops["FAR3"] == 4
    assert hops["FAR1"] == 5

    # Put FAR1, FAR2, FAR3 BEFORE CLOSE_OG in the outside list; CLOSE_OG must still win!
    by_id = {ev.node_id: ev for ev in target_ev.available_nodes}
    outside = (by_id["FAR1"], by_id["FAR2"], by_id["FAR3"], by_id["CLOSE_OG"])
    selected = _select_outside_varieties(
        agent_ctx,
        outside,
        {"c1", "c2", "c3"},
        max_outgroups=1,
    )
    assert [item.node_id for item in selected] == ["CLOSE_OG"]

    # Also verify passing a raw TreeNode (from parse_newick) directly to AgentContext works!
    raw_tree_ctx = AgentContext(
        node_id="TARGET",
        child_lexicons=agent_ctx.child_lexicons,
        aligner=LingPyAligner(),
        tree=parse_newick(newick),
    )
    assert _tree_hop_distances(raw_tree_ctx.tree, "TARGET")["CLOSE_OG"] == 2


# ---------------------------------------------------------------------------
# P2 #5: apply_alignment_overrides anchor preservation + polarize width overrides
# ---------------------------------------------------------------------------


def test_p2_5_get_alignments_preserves_anchors_under_override() -> None:
    anchor = LexicalForm(
        form_id="ANC:c1",
        variety_id="PROTO_ANC",
        concept_id="c1",
        segments=("p", "a", "t", "a"),
        cognate_set_id="cog:c1",
    )
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(
            _lex("A", {"c1": ("p", "a", "t")}),
            _lex("B", {"c1": ("p", "a", "k")}),
        ),
        aligner=LingPyAligner(),
        anchors=(anchor,),
        anchor_policy=AnchorPolicy.ADVISORY,
    )
    # Create a width-changing alignment override (3 -> 4 columns):
    # A: ('p', 'a', 't', None), B: ('p', 'a', None, 'k')
    ov_res = _exec(
        ctx,
        "realign",
        "ra1",
        rationale="test anchor preservation under width override",
        overrides=[
            {
                "concept_id": "c1",
                "rows": [["p", "a", "t", None], ["p", "a", None, "k"]],
                "rationale": "separate t and k into distinct columns",
            }
        ],
    )
    assert ov_res.ok, ov_res.error
    overlay_id = ov_res.result["alignment_overlay_id"]

    res = _exec(
        ctx,
        "get_alignments",
        "ga1",
        node_ids=["A", "B"],
        concept_ids=["c1"],
        include_anchors=True,
        alignment_overlay_id=overlay_id,
    )
    assert res.ok, res.error
    alns = res.result["alignment_map"]["alignments"]
    assert len(alns) == 1
    members = alns[0]["members"]
    anchors_found = [m for m in members if m["is_anchor"]]
    assert len(anchors_found) == 1
    assert anchors_found[0]["variety_id"] == "PROTO_ANC"
    # Every member (children + anchor) must share the overridden width of 4!
    assert {len(m["aligned_segments"]) for m in members} == {4}
    by_var = {m["variety_id"]: tuple(m["aligned_segments"]) for m in members}
    assert by_var["A"] == ("p", "a", "t", None)
    assert by_var["B"] == ("p", "a", None, "k")
    # Anchor ('p', 'a', 't', 'a') aligned against the 4-column profile preserves 'p','a','t'!
    assert by_var["PROTO_ANC"][:3] == ("p", "a", "t")


def test_p2_5_polarize_respect_cognate_sets_false_honors_width_changing_override() -> None:
    og_lex = _lex("OG", {"c1": ("p", "a", "t", "k")})
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(
            _lex("A", {"c1": ("p", "a", "t")}),
            _lex("B", {"c1": ("p", "a", "k")}),
        ),
        aligner=LingPyAligner(),
        evidence=(
            NodeEvidence(
                node_id="OG",
                kind=EvidenceKind.OBSERVED,
                relation=EvidenceRelation.OUTGROUP,
                lexicon=og_lex,
                descendant_leaf_ids=("OG",),
            ),
        ),
    )
    # Without override, LingPy aligns ('p','a','t') vs ('p','a','k') into width 3.
    # Override expands width 3 -> 4 so column 2 is ('t', None) and column 3 is (None, 'k').
    ov_res = _exec(
        ctx,
        "realign",
        "ra-pol",
        rationale="test width-changing override in polarize",
        overrides=[
            {
                "concept_id": "c1",
                "rows": [["p", "a", "t", None], ["p", "a", None, "k"]],
                "rationale": "split t and k into separate columns",
            }
        ],
    )
    assert ov_res.ok, ov_res.error
    overlay_id = ov_res.result["alignment_overlay_id"]

    pol_res = _exec(
        ctx,
        "polarize",
        "pol1",
        child_ids=["A", "B"],
        correspondence=["t", None],
        concept_ids=["c1"],
        respect_cognate_sets=False,
        alignment_overlay_id=overlay_id,
    )
    assert pol_res.ok, pol_res.error
    assert pol_res.result["columns_matched"] == 1
    assert pol_res.result["matched_concept_ids"] == ["c1"]
    og_report = next(n for n in pol_res.result["nodes"] if n["node_id"] == "OG")
    assert og_report["columns_covered"] == 1
    assert any(obs["segment"] == "t" for obs in og_report["observations"])

    # Also test apply_alignment_overrides directly when a single unit_id override is
    # matched against an alignment containing both children and an outgroup!
    aln_with_og = AlignmentResult(
        alignment_id="aln-og",
        concept_id="c1",
        members=(
            AlignmentMember(form_id="A:c1", variety_id="A", concept_id="c1", aligned_segments=("p", "a", "t")),
            AlignmentMember(form_id="B:c1", variety_id="B", concept_id="c1", aligned_segments=("p", "a", "k")),
            AlignmentMember(form_id="OG:c1", variety_id="OG", concept_id="c1", aligned_segments=("p", "a", "t")),
        ),
    )
    amap = MultipleAlignmentMap(
        variety_ids=("A", "B", "OG"),
        alignments=(aln_with_og,),
        pairwise_correspondences=(),
        detail=CorrespondenceDetail.SUMMARY,
    )
    ov_unit = AlignmentOverride(
        concept_id="c1",
        unit_id="u1",
        rows=(("p", "a", "t", None), ("p", "a", None, "k")),
        rationale="single unit override",
    )
    rebuilt = apply_alignment_overrides(amap, (ov_unit,), ("A", "B"))
    rebuilt_by_var = {m.variety_id: m.aligned_segments for m in rebuilt.alignments[0].members}
    assert rebuilt_by_var["A"] == ("p", "a", "t", None)
    assert rebuilt_by_var["B"] == ("p", "a", None, "k")


# ---------------------------------------------------------------------------
# P2 #6: Unspaced $CLASS_ID with internal '_' abutting '_<right>'
# ---------------------------------------------------------------------------


def test_p2_6_unspaced_class_id_with_internal_underscore_accepted_before_desugaring() -> None:
    assert normalize_conditioning_string("$STOP_CODA_i") == "$STOP_CODA_i"

    commitment = CorrespondenceCommitment(
        set_id="s-coda",
        reflexes=("p", "b"),
        proto_segment="p",
        support=2,
        confidence=0.9,
        conditioning="$STOP_CODA_i",
        rationale="unspaced class conditioning",
    )
    assert commitment._deferred_conditioning == "$STOP_CODA_i"

    claim = SharedCorrespondenceClaim(
        pattern_id="csp-1",
        proto_segment="p",
        confidence=0.9,
        conditioning="$STOP_CODA_i",
        rationale="unspaced shared claim",
    )
    assert claim.conditioning == "$STOP_CODA_i"

    env = parse_environment(
        "$STOP_CODA_i",
        phoneme_classes={"STOP_CODA": ("p", "t", "k")},
        phoneme_class_mode="model",
    )
    assert env.to_dsl() == "{k, p, t} _ i"

    # Invalid deferred strings are still rejected!
    for bad in ("$V", "{$STOP_CODA} i", "$STOP_CODA _ _", "$V _ _"):
        with pytest.raises(ValueError, match="exactly one '_'"):
            normalize_conditioning_string(bad)

    # End-to-end test_proto_assembly in model mode accepts "$STOP_CODA_i"!
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(
            _lex("A", {"c1": ("p", "a", "i"), "c2": ("t", "a", "u")}),
            _lex("B", {"c1": ("p", "e", "i"), "c2": ("t", "a", "u")}),
        ),
        aligner=LingPyAligner(),
        phoneme_class_mode="model",
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    ae_set = next(s for s in inv.sets if s.segments == ("a", "e"))
    pv = _exec(
        ctx,
        "test_proto_assembly",
        "pv-unspaced",
        phoneme_classes=[{"class_id": "STOP_CODA", "members": ["p", "t"]}],
        choices=[
            {
                "set_id": ae_set.set_id,
                "proto_segment": "a",
                "confidence": 0.9,
                "conditioning": "$STOP_CODA_i",
                "rationale": "unspaced class before i",
            }
        ],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert pv.ok, pv.error


# ---------------------------------------------------------------------------
# P2 #7: _assembled_analysis merges contiguous trailing segments of resumed unit
# ---------------------------------------------------------------------------


def test_p2_7_assembled_analysis_merges_contiguous_resumed_discontinuous_unit() -> None:
    def _col(idx: int, seg: str, unit: str) -> tuple[ColumnOutcome, EvidenceColumn]:
        return (
            ColumnOutcome(
                resolution=ColumnResolution(
                    column_index=idx,
                    reflexes=(seg, seg),
                    proto_segment=seg,
                    resolved_by="set",
                    set_id=f"s{idx}",
                    unit_id=unit,
                ),
                log_mass=0.0,
                reading=frozenset({seg}),
            ),
            EvidenceColumn(column_id=f"ev:{idx}", unit_id=unit, scope_id=unit),
        )

    pairs = [
        _col(0, "p", "cog:1"),
        _col(1, "a", "cog:2"),
        _col(2, "t", "cog:1"),
        _col(3, "i", "cog:1"),
    ]
    outcomes = tuple(p[0] for p in pairs)
    ev_cols = tuple(p[1] for p in pairs)
    form_a = LexicalForm(
        form_id="A:w",
        variety_id="A",
        concept_id="w",
        segments=("p", "a", "t", "i"),
        analysis=FormAnalysis(
            pieces=(
                EvidencePiece(unit_id="cog:1", cognate_set_id="1", kind="cognate", segment_indices=(0, 1)),
                EvidencePiece(unit_id="cog:2", cognate_set_id="2", kind="cognate", segment_indices=(2, 3)),
            ),
            claim="source",
        ),
    )

    analysis = _assembled_analysis(outcomes, ev_cols, {}, (form_a,))
    analysis.validate_segments(4)
    assert [p.unit_id for p in analysis.pieces] == ["cog:1", "cog:2", "cog:1#2"]
    assert [p.segment_indices for p in analysis.pieces] == [(0,), (1,), (2, 3)]

    # Also verify a second resumption produces cog:1#3 with merged contiguous indices!
    pairs_triple = [
        _col(0, "p", "cog:1"),
        _col(1, "a", "cog:2"),
        _col(2, "t", "cog:1"),
        _col(3, "i", "cog:1"),
        _col(4, "k", "cog:2"),
        _col(5, "m", "cog:1"),
        _col(6, "n", "cog:1"),
    ]
    analysis_triple = _assembled_analysis(
        tuple(p[0] for p in pairs_triple),
        tuple(p[1] for p in pairs_triple),
        {},
        (form_a,),
    )
    analysis_triple.validate_segments(7)
    assert [p.unit_id for p in analysis_triple.pieces] == [
        "cog:1",
        "cog:2",
        "cog:1#2",
        "cog:2#2",
        "cog:1#3",
    ]
    assert [p.segment_indices for p in analysis_triple.pieces] == [
        (0,),
        (1,),
        (2, 3),
        (4,),
        (5, 6),
    ]


# ---------------------------------------------------------------------------
# P2 #8(a): _patch_restorations keys by unit_id as well as position
# ---------------------------------------------------------------------------


def test_p2_8a_patch_restorations_distinct_unit_ids_at_same_index_do_not_overwrite() -> None:
    r_u1 = SegmentRestoration(
        concept_id="c1",
        unit_id="cog:1",
        before_column_index=0,
        before_evidence_column_id=None,
        proto_segment="h",
        restored_from_node_ids=("OG",),
        directionality_rationale="lost initial *h on unit 1",
    )
    r_u2 = SegmentRestoration(
        concept_id="c1",
        unit_id="cog:2",
        before_column_index=0,
        before_evidence_column_id=None,
        proto_segment="ʔ",
        restored_from_node_ids=("OG",),
        directionality_rationale="lost initial *ʔ on unit 2",
    )
    patched = _patch_restorations((r_u1,), (r_u2,), ())
    assert len(patched) == 2
    by_unit = {r.unit_id: r.proto_segment for r in patched}
    assert by_unit == {"cog:1": "h", "cog:2": "ʔ"}

    # Updating cog:1 at the same position replaces cog:1 while leaving cog:2 intact!
    r_u1_updated = r_u1.model_copy(update={"proto_segment": "s"})
    patched2 = _patch_restorations(patched, (r_u1_updated,), ())
    assert len(patched2) == 2
    assert {r.unit_id: r.proto_segment for r in patched2} == {"cog:1": "s", "cog:2": "ʔ"}


# ---------------------------------------------------------------------------
# P2 #8(b): _collect_symbolic_conditionings ignores abandoned previews on full-payload commit
# ---------------------------------------------------------------------------


def test_p2_8b_full_payload_literal_commit_not_overwritten_by_abandoned_symbolic_preview() -> None:
    proposed = (
        PhonemeClassDefinition(class_id="STOP_CODA", members=("p", "t", "k")),
    )
    approved = (
        PhonemeClassDefinition(class_id="STOP_CODA", members=("p", "t")),
    )
    c_literal = CorrespondenceCommitment(
        set_id="s-lit",
        reflexes=("a", "e"),
        proto_segment="a",
        support=2,
        confidence=0.9,
        conditioning=parse_environment("{p, t, k} _"),
        rationale="explicit literal set",
    )
    c_symbolic = CorrespondenceCommitment(
        set_id="s-sym",
        reflexes=("i", "e"),
        proto_segment="i",
        support=2,
        confidence=0.9,
        conditioning=parse_environment("{p, t, k} _"),
        rationale="kept symbolic class",
    )
    committed = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=(c_literal, c_symbolic),
            residue_policy=ResiduePolicy.DROP,
            phoneme_classes=proposed,
            summary="full-payload commit replacing s-lit with literal",
        )
    )
    trajectory = SimpleNamespace(
        messages=(
            # Abandoned earlier test_proto_assembly that used $STOP_CODA _ on s-lit!
            LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="pv1",
                        name="test_proto_assembly",
                        arguments={
                            "choices": [
                                {"set_id": "s-lit", "conditioning": "$STOP_CODA _"},
                                {"set_id": "s-sym", "conditioning": "$STOP_CODA _"},
                            ]
                        },
                    ),
                ),
            ),
            LLMMessage(
                role=MessageRole.TOOL,
                name="test_proto_assembly",
                tool_call_id="pv1",
                content=json.dumps({"ok": True}),
            ),
            # Final full-payload commit_reconstruction replaced s-lit with literal "{p, t, k} _",
            # while keeping s-sym symbolic "$STOP_CODA _"!
            LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="cm1",
                        name="commit_reconstruction",
                        arguments={
                            "node_id": "P",
                            "inventory": {
                                "commitments": [
                                    {"set_id": "s-lit", "conditioning": "{p, t, k} _"},
                                    {"set_id": "s-sym", "conditioning": "$STOP_CODA _"},
                                ]
                            },
                        },
                    ),
                ),
            ),
            LLMMessage(
                role=MessageRole.TOOL,
                name="commit_reconstruction",
                tool_call_id="cm1",
                content=json.dumps({"ok": True}),
            ),
        ),
    )

    _, commit_symbolic = _collect_symbolic_conditionings(
        committed,
        {"STOP_CODA": ("p", "t", "k")},
        context=None,
        trajectory=trajectory,
    )
    assert ("s-lit", "{k, p, t} _") not in commit_symbolic
    assert commit_symbolic.get(("s-sym", "{k, p, t} _")) == "$STOP_CODA _"

    redesugared = _redesugar_committed_inventory(
        node_id="P",
        committed=committed,
        proposed_classes=proposed,
        approved_classes=approved,
        context=None,
        trajectory=trajectory,
    )
    by_sid = {c.set_id: c.conditioning.to_dsl() for c in redesugared.request.commitments}
    # s-lit stayed literal {k, p, t} _, while s-sym updated to {p, t} _!
    assert by_sid["s-lit"] == "{k, p, t} _"
    assert by_sid["s-sym"] == "{p, t} _"


# ---------------------------------------------------------------------------
# P2 #8(c): step_from_artifact passes context={"legacy_tolerant": True}
# ---------------------------------------------------------------------------


def test_p2_8c_step_from_artifact_uses_legacy_tolerant_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    beams = (
        make_leaf_beam(_lex("A", {"c1": ("p", "a")}), beam_width=3),
        make_leaf_beam(_lex("B", {"c1": ("p", "a")}), beam_width=3),
    )
    inv = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=(
                _commitment(("p", "p"), "p", set_id="s-p"),
                _commitment(("a", "a"), "a", set_id="s-a"),
            ),
            residue_policy=ResiduePolicy.DROP,
            summary="legacy artifact test",
        )
    )
    step = ProtoInventoryAssembler(beam_width=3).reconstruct("P", beams, inventory=inv)
    raw = step.model_dump(mode="json", exclude_computed_fields=True)

    seen_contexts: list[object] = []
    orig_validate_json = ReconstructionStep.model_validate_json

    def spy_validate_json(json_data, *args, **kwargs):
        seen_contexts.append(kwargs.get("context"))
        return orig_validate_json(json_data, *args, **kwargs)

    monkeypatch.setattr(ReconstructionStep, "model_validate_json", spy_validate_json)
    loaded = step_from_artifact(raw)
    assert isinstance(loaded, ReconstructionStep)
    assert seen_contexts == [{"legacy_tolerant": True}]
