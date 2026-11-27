"""Regression tests for Stage 2 Carbon Review #2 core fixes (P1 #1, P1 #3, P2 #5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.orchestrator import (
    AgentOrchestrator,
    RunBudgetExceeded,
    RunCancelled,
)
from cognate_reconstruction.agent.providers.errors import (
    ProviderError,
    ProviderFailureMetadata,
)
from cognate_reconstruction.agent.request_journal import (
    JsonlRequestJournal,
    read_request_journal,
    reconcile_resume_usage,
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
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.schemas.alignment import (
    AlignmentMember,
    AlignmentResult,
    CorrespondenceDetail,
    MultipleAlignmentMap,
)
from cognate_reconstruction.schemas.evidence import EvidenceColumn
from cognate_reconstruction.schemas.inventory import (
    AlignmentOverride,
    CommitProtoInventoryArgs,
    CommittedProtoInventory,
    CorrespondenceCommitment,
    ResiduePolicy,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.rules import AnchorPolicy
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
    NodeEvidence,
)
from cognate_reconstruction.traversal.assembler import ProtoInventoryAssembler
from cognate_reconstruction.traversal.beam import BeamPolicy, make_leaf_beam


def _lex(variety_id: str, words: dict[str, tuple[str, ...]]) -> LanguageLexicon:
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
    conditioning: str | None = None,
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
# P1 #1: apply_alignment_overrides preserves outgroups/non-child members and
# keeps evidence_columns in sync with override_width
# ---------------------------------------------------------------------------


def _outgroup_override_context() -> tuple[AgentContext, str]:
    lex_a = _lex("A", {"d0": ("p", "a", "t"), "d1": ("t", "i")})
    lex_b = _lex("B", {"d0": ("p", "a", "k"), "d1": ("t", "i")})
    lex_c1 = _lex("C1", {"d0": ("p", "a", "t", "k"), "d1": ("t", "i")})
    anchor = LexicalForm(
        form_id="ANC:d0",
        variety_id="ANC",
        concept_id="d0",
        segments=("p", "a", "t", "k"),
        cognate_set_id="cog:d0",
    )
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        evidence=(
            NodeEvidence(
                node_id="A",
                relation=EvidenceRelation.ACTIVE_CHILD,
                kind=EvidenceKind.OBSERVED,
                lexicon=lex_a,
                descendant_leaf_ids=("A",),
            ),
            NodeEvidence(
                node_id="B",
                relation=EvidenceRelation.ACTIVE_CHILD,
                kind=EvidenceKind.OBSERVED,
                lexicon=lex_b,
                descendant_leaf_ids=("B",),
            ),
            NodeEvidence(
                node_id="C1",
                relation=EvidenceRelation.OUTGROUP,
                kind=EvidenceKind.OBSERVED,
                lexicon=lex_c1,
                descendant_leaf_ids=("C1",),
            ),
        ),
        anchors=(anchor,),
        anchor_policy=AnchorPolicy.ADVISORY,
        aligner=LingPyAligner(),
    )
    # Width-changing override on d0: split 3-column ("p", "a", "t")/("p", "a", "k")
    # into 4 columns ("p", "a", "t", None) / ("p", "a", None, "k").
    realign_res = _exec(
        ctx,
        "realign",
        "realign-1",
        rationale="split t and k into separate columns to test width-changing override",
        overrides=[
            {
                "concept_id": "d0",
                "rows": [
                    ["p", "a", "t", None],
                    ["p", "a", None, "k"],
                ],
                "rationale": "split t and k into separate columns to test width-changing override",
            }
        ],
    )
    assert realign_res.ok, realign_res.error
    overlay_id = realign_res.result["alignment_overlay_id"]
    return ctx, overlay_id


def test_p1_1_get_alignments_preserves_outgroup_and_anchor_on_width_override() -> None:
    ctx, overlay_id = _outgroup_override_context()
    res = _exec(
        ctx,
        "get_alignments",
        "ga-1",
        node_ids=["A", "B", "C1"],
        concept_ids=["d0"],
        respect_cognate_sets=False,
        include_anchors=True,
        alignment_overlay_id=overlay_id,
    )
    assert res.ok, res.error
    amap = res.result["alignment_map"]
    assert amap["variety_ids"] == ["A", "B", "C1"]
    assert len(amap["alignments"]) == 1
    aln = amap["alignments"][0]
    members_by_id = {m["variety_id"]: m for m in aln["members"]}
    assert set(members_by_id) == {"A", "B", "C1", "ANC"}
    assert members_by_id["A"]["aligned_segments"] == ["p", "a", "t", None]
    assert members_by_id["B"]["aligned_segments"] == ["p", "a", None, "k"]
    assert members_by_id["C1"]["aligned_segments"] == ["p", "a", "t", "k"]
    assert members_by_id["ANC"]["is_anchor"] is True
    assert members_by_id["ANC"]["aligned_segments"] == ["p", "a", "t", "k"]


def test_p1_1_summarize_correspondences_retains_outgroup_reflexes_on_override() -> None:
    ctx, overlay_id = _outgroup_override_context()
    res = _exec(
        ctx,
        "summarize_correspondences",
        "sc-1",
        node_ids=["A", "B", "C1"],
        concept_ids=["d0"],
        scope="available_tree",
        respect_cognate_sets=False,
        alignment_overlay_id=overlay_id,
        min_support=1,
    )
    assert res.ok, res.error
    rows = res.result["sets"]
    seg_tuples = {tuple(row["segments"]) for row in rows}
    # C1 must NOT be collapsed to None across the overridden concept columns!
    assert ("p", "p", "p") in seg_tuples
    assert ("a", "a", "a") in seg_tuples
    assert ("t", None, "t") in seg_tuples
    assert (None, "k", "k") in seg_tuples
    assert ("p", "p", None) not in seg_tuples
    assert ("a", "a", None) not in seg_tuples
    assert ("t", None, None) not in seg_tuples
    assert (None, "k", None) not in seg_tuples


def test_p1_1_polarize_with_width_override_preserves_outgroup_reflexes() -> None:
    ctx, overlay_id = _outgroup_override_context()
    res = _exec(
        ctx,
        "polarize",
        "pol-1",
        child_ids=["A", "B"],
        correspondence=["t", None],
        concept_ids=["d0"],
        respect_cognate_sets=False,
        alignment_overlay_id=overlay_id,
    )
    assert res.ok, res.error
    assert res.result["columns_matched"] == 1
    nodes_by_id = {n["node_id"]: n for n in res.result["nodes"]}
    assert "C1" in nodes_by_id
    obs = {r["segment"]: r["count"] for r in nodes_by_id["C1"]["observations"]}
    assert obs == {"t": 1}


def test_p1_1_apply_alignment_overrides_evidence_columns_sync_and_preserve_flag() -> None:
    ev_cols = (
        EvidenceColumn(
            column_id="col-0",
            scope_id="cog:d0",
            unit_id="cog:d0",
        ),
        EvidenceColumn(
            column_id="col-1",
            scope_id="cog:d0",
            unit_id="cog:d0",
        ),
    )
    aln = AlignmentResult(
        alignment_id="aln:d0",
        concept_id="d0",
        members=(
            AlignmentMember(
                form_id="A:d0",
                variety_id="A",
                concept_id="d0",
                aligned_segments=("p", "t"),
            ),
            AlignmentMember(
                form_id="B:d0",
                variety_id="B",
                concept_id="d0",
                aligned_segments=("p", "k"),
            ),
            AlignmentMember(
                form_id="C1:d0",
                variety_id="C1",
                concept_id="d0",
                aligned_segments=("p", "t"),
            ),
            AlignmentMember(
                form_id="ANC:d0",
                variety_id="ANC",
                concept_id="d0",
                aligned_segments=("p", "k"),
                is_anchor=True,
            ),
        ),
        evidence_columns=ev_cols,
    )
    amap = MultipleAlignmentMap(
        variety_ids=("A", "B", "C1"),
        alignments=(aln,),
        pairwise_correspondences=(),
        detail=CorrespondenceDetail.SUMMARY,
    )

    # 1. Width-changing override clears evidence_columns and preserves C1 + ANC by default.
    wide_ov = AlignmentOverride(
        concept_id="d0",
        unit_id="cog:d0",
        rows=(("p", "t", None), ("p", None, "k")),
        rationale="widen to 3 columns",
    )
    rebuilt_wide = apply_alignment_overrides(amap, (wide_ov,), ("A", "B"))
    r_aln = rebuilt_wide.alignments[0]
    assert r_aln.evidence_columns == ()
    assert [m.variety_id for m in r_aln.members] == ["A", "B", "C1", "ANC"]
    assert all(len(m.aligned_segments) == 3 for m in r_aln.members)
    by_var = {m.variety_id: m.aligned_segments for m in r_aln.members}
    assert by_var["C1"] == ("p", "t", None)
    assert by_var["ANC"] == ("p", None, "k")

    # 2. Same-width override keeps evidence_columns intact.
    same_ov = AlignmentOverride(
        concept_id="d0",
        unit_id="cog:d0",
        rows=(("p", "t"), ("p", "k")),
        rationale="same width override",
    )
    rebuilt_same = apply_alignment_overrides(amap, (same_ov,), ("A", "B"))
    assert rebuilt_same.alignments[0].evidence_columns == ev_cols

    # 3. preserve_non_child_members=False drops non-child non-anchor C1 while keeping ANC.
    rebuilt_child_only = apply_alignment_overrides(
        amap,
        (wide_ov,),
        ("A", "B"),
        preserve_non_child_members=False,
    )
    assert [m.variety_id for m in rebuilt_child_only.alignments[0].members] == [
        "A",
        "B",
        "ANC",
    ]
    assert rebuilt_child_only.alignments[0].evidence_columns == ()


# ---------------------------------------------------------------------------
# P1 #3: Empty variant_index == 0 rescue gates dangling affixes & tiny rivals
# ---------------------------------------------------------------------------


def test_p1_3_stem_deletion_does_not_promote_dangling_peripheral_affix() -> None:
    beams = (
        make_leaf_beam(_lex("A", {"c1": ("p",)}), beam_width=5),
        make_leaf_beam(_lex("B", {"c1": ("p", "a")}), beam_width=5),
    )
    inv = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=(
                _commitment(("p", "p"), None, set_id="s-p-del", confidence=1.0),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="A",
            summary="explicit stem deletion with uncommitted peripheral affix in B",
        )
    )
    for peripheral_policy in ("cladistic_tie", "witness_default"):
        step = ProtoInventoryAssembler(
            beam_width=5,
            beam_policy=BeamPolicy(
                normalize_column_outcomes=True,
                expand_single_unit_residue_ties=True,
                peripheral_residue_policy=peripheral_policy,
            ),
        ).reconstruct("P", beams, inventory=inv)
        assert step.output_beam.distributions == ()


def test_p1_3_overwhelming_deletion_vs_tiny_soft_rival_stays_deleted() -> None:
    beams_1col = (
        make_leaf_beam(_lex("A", {"c1": ("p",)}), beam_width=5),
        make_leaf_beam(_lex("B", {"c1": ("p",)}), beam_width=5),
    )
    # 0.95 deletion vs 0.10 retention (gap 0.85 > 0.25): must stay deleted!
    inv_overwhelming = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=(
                _commitment(
                    ("p", "p"),
                    None,
                    set_id="s-del",
                    confidence=0.95,
                    conditioning="# _",
                ),
                _commitment(
                    ("p", "p"),
                    "p",
                    set_id="s-keep",
                    confidence=0.10,
                    conditioning="_ #",
                ),
            ),
            residue_policy=ResiduePolicy.DROP,
            summary="overwhelming 0.95 deletion vs tiny 0.10 rival",
        )
    )
    step_over = ProtoInventoryAssembler(
        beam_width=5,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
        ),
    ).reconstruct("P", beams_1col, inventory=inv_overwhelming)
    assert step_over.output_beam.distributions == ()

    # Same 0.95 vs 0.10 stem deletion with an extra peripheral affix in B also stays deleted.
    beams_affix = (
        make_leaf_beam(_lex("A", {"c1": ("p",)}), beam_width=5),
        make_leaf_beam(_lex("B", {"c1": ("p", "a")}), beam_width=5),
    )
    inv_over_affix = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=(
                _commitment(("p", "p"), None, set_id="s-del", confidence=0.95),
                _commitment(("p", "p"), "p", set_id="s-keep", confidence=0.10),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="A",
            summary="0.95 deletion vs 0.10 rival + peripheral affix",
        )
    )
    step_over_affix = ProtoInventoryAssembler(
        beam_width=5,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
            expand_single_unit_residue_ties=True,
            peripheral_residue_policy="cladistic_tie",
        ),
    ).reconstruct("P", beams_affix, inventory=inv_over_affix)
    assert step_over_affix.output_beam.distributions == ()


def test_p1_3_near_tie_equal_threshold_and_pure_residue_still_preserved() -> None:
    beams_2 = (
        make_leaf_beam(_lex("A", {"c1": ("t",)}), beam_width=5),
        make_leaf_beam(_lex("B", {"c1": ("k",)}), beam_width=5),
    )

    # 1. Near-tie 0.7 deletion vs 0.6 retention (gap 0.1 <= 0.25): preserved!
    inv_near = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=(
                _commitment(("t", "k"), None, set_id="s-del", confidence=0.7),
                _commitment(("t", "k"), "t", set_id="s-keep", confidence=0.6),
            ),
            residue_policy=ResiduePolicy.DROP,
            summary="near-tie 0.7 vs 0.6",
        )
    )
    step_near = ProtoInventoryAssembler(
        beam_width=5,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
        ),
    ).reconstruct("P", beams_2, inventory=inv_near)
    assert len(step_near.output_beam.distributions) == 1
    assert ("t",) in {
        c.segments for c in step_near.output_beam.distributions[0].candidates
    }

    # 2. Threshold-gated 0.6 deletion vs 0.2 retention under tied_confidence_threshold=0.75: preserved!
    inv_thresh = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=(
                _commitment(("t", "k"), None, set_id="s-del", confidence=0.6),
                _commitment(("t", "k"), "t", set_id="s-keep", confidence=0.2),
            ),
            residue_policy=ResiduePolicy.DROP,
            summary="low-confidence deletion under threshold",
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

    # 3. Pure residue concept (no committed stem deletion): 3 children where witness A
    #    does not attest c1, B has ("t",), C has ("k",) -> residue tie variants survive!
    beams_3 = (
        make_leaf_beam(_lex("A", {"c_other": ("p",)}), beam_width=5),
        make_leaf_beam(_lex("B", {"c1": ("t",), "c_other": ("p",)}), beam_width=5),
        make_leaf_beam(_lex("C", {"c1": ("k",), "c_other": ("p",)}), beam_width=5),
    )
    inv_pure_res = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B", "C"),
            commitments=(
                _commitment(("p", "p", "p"), "p", set_id="s-p", confidence=0.9),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="A",
            summary="witness A absent on c1, no committed deletion on c1",
        )
    )
    step_res = ProtoInventoryAssembler(
        beam_width=5,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            expand_single_unit_residue_ties=True,
            peripheral_residue_policy="witness_default",
        ),
    ).reconstruct("P", beams_3, inventory=inv_pure_res)
    by_cid = {d.concept_id: d for d in step_res.output_beam.distributions}
    assert "c1" in by_cid
    c1_segs = {c.segments for c in by_cid["c1"].candidates}
    assert ("t",) in c1_segs
    assert ("k",) in c1_segs


    # 4. Equal-confidence 0.8 deletion vs 0.8 retention: preserved!
    inv_eq = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=(
                _commitment(
                    ("t", "k"), None, set_id="s-del", confidence=0.8, conditioning="# _"
                ),
                _commitment(
                    ("t", "k"), "t", set_id="s-keep", confidence=0.8, conditioning="_ #"
                ),
            ),
            residue_policy=ResiduePolicy.DROP,
            summary="equal-confidence 0.8 vs 0.8",
        )
    )
    step_eq = ProtoInventoryAssembler(
        beam_width=5,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
        ),
    ).reconstruct("P", beams_2, inventory=inv_eq)
    assert len(step_eq.output_beam.distributions) == 1
    assert ("t",) in {
        c.segments for c in step_eq.output_beam.distributions[0].candidates
    }


# ---------------------------------------------------------------------------
# P2 #5: _wait_for_retry RunBudgetExceeded / RunCancelled accounts unknown cost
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


def test_p2_5_wait_for_retry_run_budget_exceeded_increments_responses_without_cost(
    tmp_path: Path,
) -> None:
    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        # Advance wall clock past max_run_seconds (2.0) while still below max_retry_seconds (30.0).
        now[0] += seconds + 5.0

    class UnknownRetryableProvider:
        model = "fake/retryable-unknown"

        def complete(self, messages, tools, **kwargs):
            raise ProviderError(
                "504 gateway timeout",
                metadata=ProviderFailureMetadata(
                    response_state="unknown",
                    retryable=True,
                ),
            )

    journal_path = tmp_path / "requests.jsonl"
    journal = JsonlRequestJournal(
        journal_path,
        run_id="run-budget-wait",
        configuration_sha256="cfg-sha",
    )
    orch = AgentOrchestrator(
        UnknownRetryableProvider(),
        instructions="Test.",
        max_retries=5,
        max_retry_seconds=30.0,
        max_run_seconds=2.0,
        retry_backoff_seconds=1.0,
        jitter_fn=lambda _: 0.0,
        clock_fn=fake_clock,
        sleep_fn=fake_sleep,
        request_journal=journal,
    )
    with pytest.raises(RunBudgetExceeded, match="wall-clock time limit"):
        orch.run(_minimal_agent_context("N_BUDGET"))

    assert orch.usage_snapshot()["responses_without_cost"] == 1

    records = read_request_journal(journal_path, "run-budget-wait", "cfg-sha")
    reconciled = reconcile_resume_usage(
        saved_usage={},
        trajectories=(),
        journal=records,
        journaled=True,
        checkpointed_node_ids=(),
    )
    assert reconciled.usage["responses_without_cost"] == 1


def test_p2_5_wait_for_retry_run_cancelled_increments_responses_without_cost(
    tmp_path: Path,
) -> None:
    cancelled = [False]

    def fake_sleep(seconds: float) -> None:
        cancelled[0] = True

    class UnknownRetryableProvider:
        model = "fake/retryable-unknown"

        def complete(self, messages, tools, **kwargs):
            raise ProviderError(
                "connection reset",
                metadata=ProviderFailureMetadata(
                    response_state="unknown",
                    retryable=True,
                ),
            )

    journal_path = tmp_path / "cancel_requests.jsonl"
    journal = JsonlRequestJournal(
        journal_path,
        run_id="run-cancel-wait",
        configuration_sha256="cfg-sha",
    )
    orch = AgentOrchestrator(
        UnknownRetryableProvider(),
        instructions="Test.",
        max_retries=5,
        max_retry_seconds=30.0,
        retry_backoff_seconds=0.5,
        jitter_fn=lambda _: 0.0,
        sleep_fn=fake_sleep,
        cancelled_fn=lambda: cancelled[0],
        request_journal=journal,
    )
    with pytest.raises(RunCancelled):
        orch.run(_minimal_agent_context("N_CANCEL"))

    assert orch.usage_snapshot()["responses_without_cost"] == 1

    records = read_request_journal(journal_path, "run-cancel-wait", "cfg-sha")
    reconciled = reconcile_resume_usage(
        saved_usage={},
        trajectories=(),
        journal=records,
        journaled=True,
        checkpointed_node_ids=(),
    )
    assert reconciled.usage["responses_without_cost"] == 1


def test_p2_5_retry_loop_top_check_zero_delay_and_non_unknown_no_double_count() -> None:
    # 1. Zero backoff delay: cancellation flipped during provider error check still
    #    hits line 1276/1292 and increments responses_without_cost exactly once.
    cancelled_after_first = [False]
    calls = [0]

    class UnknownThenCancelProvider:
        model = "fake/zero-delay"

        def complete(self, messages, tools, **kwargs):
            calls[0] += 1
            cancelled_after_first[0] = True
            raise ProviderError(
                "504",
                metadata=ProviderFailureMetadata(
                    response_state="unknown",
                    retryable=True,
                ),
            )

    orch_zero = AgentOrchestrator(
        UnknownThenCancelProvider(),
        instructions="Test.",
        max_retries=3,
        retry_backoff_seconds=0.0,
        jitter_fn=lambda _: 0.0,
        cancelled_fn=lambda: cancelled_after_first[0],
    )
    with pytest.raises(RunCancelled):
        orch_zero.run(_minimal_agent_context("N_ZERO"))
    assert calls[0] == 1
    assert orch_zero.usage_snapshot()["responses_without_cost"] == 1

    # 2. Retryable REJECTED error aborted during _wait_for_retry does NOT increment responses_without_cost.
    cancelled_rej = [False]

    class RejectedRetryableProvider:
        model = "fake/rejected"

        def complete(self, messages, tools, **kwargs):
            raise ProviderError(
                "429 rate limited",
                metadata=ProviderFailureMetadata(
                    response_state="rejected",
                    retryable=True,
                ),
            )

    orch_rej = AgentOrchestrator(
        RejectedRetryableProvider(),
        instructions="Test.",
        max_retries=3,
        retry_backoff_seconds=0.5,
        jitter_fn=lambda _: 0.0,
        sleep_fn=lambda _: cancelled_rej.__setitem__(0, True),
        cancelled_fn=lambda: cancelled_rej[0],
    )
    with pytest.raises(RunCancelled):
        orch_rej.run(_minimal_agent_context("N_REJ"))
    assert orch_rej.usage_snapshot()["responses_without_cost"] == 0

    # 3. Recovery with priced response after retryable unknown keeps responses_without_cost == 0.
    rec_attempts = [0]

    class RecoveringProvider:
        model = "fake/recovering"

        def complete(self, messages, tools, **kwargs):
            rec_attempts[0] += 1
            if rec_attempts[0] == 1:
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
                                "node_id": "N_REC",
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

    orch_rec = AgentOrchestrator(
        RecoveringProvider(),
        instructions="Test.",
        max_retries=2,
        retry_backoff_seconds=0.1,
        jitter_fn=lambda _: 0.0,
        sleep_fn=lambda _: None,
    )
    orch_rec.run(_minimal_agent_context("N_REC"))
    assert rec_attempts[0] == 2
    assert orch_rec.usage_snapshot()["responses_without_cost"] == 0

    # 4. Cancellation before attempt 1 (last_error is None) stays 0.
    orch_pre = AgentOrchestrator(
        RecoveringProvider(),
        instructions="Test.",
        cancelled_fn=lambda: True,
    )
    with pytest.raises(RunCancelled):
        orch_pre.run(_minimal_agent_context("N_PRE"))
    assert orch_pre.usage_snapshot()["responses_without_cost"] == 0
