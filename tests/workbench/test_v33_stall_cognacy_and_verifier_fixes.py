"""Regression tests for v33 stall accounting, atomic batch closure, singleton promotion,
two-tier lexical-replacement calibration, and semantic-shift cognacy projection/donor scoping.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from cognate_reconstruction.agent.error_codes import (
    TOOL_ERROR_CODES,
    ToolErrorCategory,
    ToolInputError,
)
from cognate_reconstruction.agent.family_orchestrator import (
    FamilySessionOrchestrator,
    _heal_trailing_partial_tool_batch,
)
from cognate_reconstruction.agent.orchestrator import (
    AgentLoopLimitError,
    ProtocolStallError,
)
from cognate_reconstruction.agent.providers.litellm_provider import LiteLLMProvider
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    LLMToolDefinition,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
)
from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.forward.verifier import (
    _stress_aware_segmental_ned,
    verify_branch_derivation,
    verify_family_derivation,
)
from cognate_reconstruction.schemas.common import WorkbenchModel
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    CognateClusterState,
    NodeProtoLexiconState,
)
from cognate_reconstruction.workspace.cognacy import (
    edit_cognate_clusters,
    inspect_cognate_candidates,
)
from cognate_reconstruction.workspace.contact import link_semantic_shift
from cognate_reconstruction.workspace.state import FamilyWorkspace


_PAD_STEMS: tuple[tuple[str, ...], ...] = (
    ("n", "a", "l", "a"),
    ("r", "o", "m", "a"),
    ("l", "u", "n", "a"),
    ("m", "e", "r", "a"),
    ("s", "o", "l", "a"),
    ("n", "u", "r", "i"),
    ("l", "a", "m", "o"),
    ("r", "a", "n", "i"),
    ("m", "o", "n", "a"),
    ("s", "u", "l", "i"),
)


def _make_workspace(
    dataset_id: str,
    taxa: tuple[str, ...],
    concept_forms: dict[str, dict[str, tuple[str, ...]]],
    *,
    newick: str | None = None,
    pad_forms: bool = False,
) -> FamilyWorkspace:
    """Build a deterministic ``FamilyWorkspace`` from ``concept_forms[cid][taxon] = segments``."""
    forms: list[InputForm] = []
    concepts_list = list(concept_forms.keys())
    pad_idx = 0
    padded_cids: list[str] = []
    while len(concepts_list) < 10:
        pad_idx += 1
        pcid = f"PAD_{pad_idx:02d}"
        concepts_list.append(pcid)
        padded_cids.append(pcid)

    for cid in concept_forms:
        for tid in taxa:
            segs = concept_forms[cid].get(tid)
            if segs is not None:
                forms.append(
                    InputForm(
                        form_id=f"F_{tid}_{cid}_01",
                        taxon_id=tid,
                        concept_id=cid,
                        segments=segs,
                    )
                )
    if pad_forms:
        for i, pcid in enumerate(padded_cids):
            stem = _PAD_STEMS[i % len(_PAD_STEMS)]
            for tid in taxa:
                forms.append(
                    InputForm(
                        form_id=f"F_{tid}_{pcid}_01",
                        taxon_id=tid,
                        concept_id=pcid,
                        segments=stem,
                    )
                )

    priors = (
        PartialStructuredPriors(initial_tree_newick=newick)
        if newick is not None
        else None
    )
    wl = WordlistInput(
        dataset_id=dataset_id,
        taxa=tuple(TaxonSpec(taxon_id=t) for t in taxa),
        concept_ids=tuple(concepts_list),
        forms=tuple(forms),
        partial_priors=priors,
    )
    return FamilyWorkspace(wl)


def _commit_protos(
    ws: FamilyWorkspace,
    protos_by_node: dict[str, dict[str, tuple[str, ...]]],
    *,
    source_clusters_by_node: dict[str, dict[str, str]] | None = None,
) -> None:
    """Install committed ``NodeProtoLexiconState`` entries cleanly in one mutation."""
    total_c = len(ws.wordlist_input.concept_ids)
    src_map = source_clusters_by_node or {}

    def _delta(snap, _alloc):
        next_protos = dict(snap.node_proto_lexicons)
        for nid, pmap in protos_by_node.items():
            next_protos[nid] = NodeProtoLexiconState(
                node_id=nid,
                proto_forms_by_concept=dict(pmap),
                source_cluster_by_concept=dict(src_map.get(nid, {})),
                reconstructed_concept_count=len(pmap),
                total_target_concepts=total_c,
                unaccounted_column_rate=0.0,
                status="verified",
                committed_at_rev=snap.rev + 1,
            )
        return {"node_proto_lexicons": next_protos}

    ws.commit_mutation("commit_node_proto_lexicon", "Commit test proto-lexicons.", _delta)


class _ScriptedProvider:
    """Minimal deterministic ``LLMProvider`` returning scripted responses in sequence."""

    def __init__(self, responses: Sequence[ProviderResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[LLMMessage]] = []
        self._thought_signatures: dict[str, str] = {}

    def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[LLMToolDefinition],
        *,
        tool_choice: str = "auto",
    ) -> ProviderResponse:
        self.calls.append(list(messages))
        if not self._responses:
            return ProviderResponse(
                message=LLMMessage(role=MessageRole.ASSISTANT, content="Done."),
                metadata=ProviderResponseMetadata(finish_reason="stop"),
            )
        return self._responses.pop(0)

    def restore_thought_signatures(self, sigs: Mapping[str, str]) -> None:
        self._thought_signatures = dict(sigs)

    def export_thought_signatures(
        self, *, active_call_ids: set[str] | None = None
    ) -> dict[str, str]:
        if active_call_ids is None:
            return dict(self._thought_signatures)
        return {
            cid: sig
            for cid, sig in self._thought_signatures.items()
            if cid in active_call_ids
        }


def _tool_turn(calls: Sequence[LLMToolCall]) -> ProviderResponse:
    return ProviderResponse(
        message=LLMMessage(
            role=MessageRole.ASSISTANT,
            content=None,
            tool_calls=tuple(calls),
        ),
        metadata=ProviderResponseMetadata(finish_reason="tool_calls"),
    )


def _mini_workspace() -> FamilyWorkspace:
    return _make_workspace(
        "v33_mini",
        ("L1", "L2", "L3"),
        {
            "C1": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a"), "L3": ("p", "a", "t", "a")},
            "C2": {"L1": ("k", "a", "n", "a"), "L2": ("k", "a", "n", "a"), "L3": ("k", "a", "n", "a")},
            "C3": {"L1": ("m", "o", "l", "u"), "L2": ("m", "o", "l", "u"), "L3": ("m", "o", "l", "u")},
        },
        newick="((L1,L2)N1,L3)Root;",
    )


class _DummySubjectArgs(WorkbenchModel):
    item: str


class _DummyFinalizeArgs(WorkbenchModel):
    rationale: str


class _DummyResult(WorkbenchModel):
    ok_item: str = ""
    accepted: bool = True
    summary: str = ""


def _make_failing_registry(
    *,
    subject_from_item: bool = False,
) -> ToolRegistry:
    """Build a small deterministic registry for stall & batch-closure unit tests."""

    def _fail_handler(
        args: _DummySubjectArgs, _ctx: Any, _call_id: str
    ) -> _DummyResult:
        raise ToolInputError(
            f"Rejected item {args.item}",
            code="invalid-cognate-edit",
            subject=f"item:{args.item}" if subject_from_item else None,
        )

    def _ok_handler(
        args: _DummySubjectArgs, _ctx: Any, _call_id: str
    ) -> _DummyResult:
        return _DummyResult(ok_item=args.item)

    def _finalize_handler(
        args: _DummyFinalizeArgs, _ctx: Any, _call_id: str
    ) -> _DummyResult:
        return _DummyResult(accepted=True, summary=args.rationale)

    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="edit_cognate_clusters",
            description="Simulated failing edit_cognate_clusters.",
            args_model=_DummySubjectArgs,
            handler=_fail_handler,
        )
    )
    reg.register(
        ToolSpec(
            name="mark_borrowing",
            description="Simulated ok Class A2 mark_borrowing.",
            args_model=_DummySubjectArgs,
            handler=_ok_handler,
        )
    )
    reg.register(
        ToolSpec(
            name="read_working_board",
            description="Simulated ok read_working_board.",
            args_model=_DummySubjectArgs,
            handler=_ok_handler,
        )
    )
    reg.register(
        ToolSpec(
            name="finalize_reconstruction",
            description="Simulated accepting finalize_reconstruction.",
            args_model=_DummyFinalizeArgs,
            handler=_finalize_handler,
        )
    )
    return reg


# ============================================================================
# 1. Fix 1 — Turn-Level Two-Strike Stall Accounting & Subject Differentiation
# ============================================================================


def test_batch_aborted_registered_as_protocol_error_code() -> None:
    assert TOOL_ERROR_CODES.get("batch-aborted") is ToolErrorCategory.PROTOCOL


def test_fix1_parallel_12_call_failing_batch_counts_as_one_strike_and_stalls_on_next_turn() -> None:
    """12 identical parallel errors on one turn count as 1 strike; arming PROTOCOL_CORRECTION
    never raises ProtocolStallError on the same turn, while repeating on Turn T+1 stalls AFTER
    closing all tool calls in the batch."""
    ws = _mini_workspace()
    registry = _make_failing_registry(subject_from_item=False)

    # max_repeated_tool_failures=1: Turn 1's 12-call batch arms PROTOCOL_CORRECTION once (no stall),
    # and Turn 2's 4-call batch repeats the same error -> raises ProtocolStallError AFTER closing all 4 calls!
    turn1_calls = [
        LLMToolCall(
            call_id=f"t1_c{i}",
            name="edit_cognate_clusters",
            arguments={"item": f"f{i}"},
        )
        for i in range(12)
    ]
    turn2_calls = [
        LLMToolCall(
            call_id=f"t2_c{i}",
            name="edit_cognate_clusters",
            arguments={"item": f"f{i}"},
        )
        for i in range(4)
    ]
    provider = _ScriptedProvider([_tool_turn(turn1_calls), _tool_turn(turn2_calls)])
    orch = FamilySessionOrchestrator(
        provider,
        ws,
        registry=registry,
        max_repeated_tool_failures=1,
        stall_window_calls=6,
    )

    with pytest.raises(ProtocolStallError, match="edit_cognate_clusters"):
        orch.run()

    # Provider saw Turn 2 with ALL 12 Turn-1 TOOL responses + exactly ONE PROTOCOL_CORRECTION!
    assert len(provider.calls) == 2
    t2_prompt = provider.calls[1]
    t1_tool_msgs = [m for m in t2_prompt if m.role is MessageRole.TOOL]
    assert [m.tool_call_id for m in t1_tool_msgs] == [f"t1_c{i}" for i in range(12)]
    correction_msgs = [
        m
        for m in t2_prompt
        if m.role is MessageRole.USER and "PROTOCOL_CORRECTION" in (m.content or "")
    ]
    assert len(correction_msgs) == 1

    # Even after raising ProtocolStallError on Turn 2, ALL 4 Turn-2 tool calls are closed!
    for msg_list in (orch.messages.prompt, orch.messages.audit):
        tail_tools = msg_list[-4:]
        assert all(m.role is MessageRole.TOOL for m in tail_tools)
        assert [m.tool_call_id for m in tail_tools] == [f"t2_c{i}" for i in range(4)]
        assert msg_list[-5].role is MessageRole.ASSISTANT
        assert len(msg_list[-5].tool_calls) == 4


def test_fix1_default_threshold_3_parallel_batch_dedup_across_turns() -> None:
    """With max_repeated_tool_failures=3, 12 identical parallel errors on Turn 1 = 1 strike
    (no correction), Turn 2 = 2 strikes (no correction), Turn 3 = 3 strikes (1 correction, no stall),
    Turn 4 = raises ProtocolStallError after closing batch."""
    ws = _mini_workspace()
    registry = _make_failing_registry(subject_from_item=False)

    def _batch(prefix: str, n: int) -> ProviderResponse:
        return _tool_turn(
            [
                LLMToolCall(
                    call_id=f"{prefix}_{i}",
                    name="edit_cognate_clusters",
                    arguments={"item": f"x{i}"},
                )
                for i in range(n)
            ]
        )

    provider = _ScriptedProvider(
        [_batch("t1", 12), _batch("t2", 12), _batch("t3", 12), _batch("t4", 3)]
    )
    orch = FamilySessionOrchestrator(
        provider,
        ws,
        registry=registry,
        max_repeated_tool_failures=3,
    )

    with pytest.raises(ProtocolStallError, match="edit_cognate_clusters"):
        orch.run()

    # Must survive Turns 1, 2, 3 and stall ONLY on Turn 4!
    assert len(provider.calls) == 4
    # No PROTOCOL_CORRECTION before Turn 4; exactly 1 PROTOCOL_CORRECTION delivered to Turn 4!
    for turn_idx in (1, 2):
        corrs = [
            m
            for m in provider.calls[turn_idx]
            if m.role is MessageRole.USER and "PROTOCOL_CORRECTION" in (m.content or "")
        ]
        assert corrs == []
    corrs_t4 = [
        m
        for m in provider.calls[3]
        if m.role is MessageRole.USER and "PROTOCOL_CORRECTION" in (m.content or "")
    ]
    assert len(corrs_t4) == 1
    assert [m.tool_call_id for m in orch.messages.prompt[-3:]] == ["t4_0", "t4_1", "t4_2"]


def test_fix1_subject_differentiation_and_per_turn_window_saturation_cap() -> None:
    """12 distinct subjects failing in 1 parallel turn count as 1 window strike (not 12)
    and do not collide in per-signature counts."""
    ws = _mini_workspace()
    registry = _make_failing_registry(subject_from_item=True)

    # Turn 1: 8 parallel errors with 8 DISTINCT subjects; Turn 2: clean stop.
    # max_window_protocol_failures = min(2*2, 6) = 4, so without per-turn window cap this would stall!
    t1_calls = [
        LLMToolCall(
            call_id=f"s_{i}",
            name="edit_cognate_clusters",
            arguments={"item": f"unique_{i}"},
        )
        for i in range(8)
    ]
    provider = _ScriptedProvider([_tool_turn(t1_calls)])
    orch = FamilySessionOrchestrator(
        provider,
        ws,
        registry=registry,
        max_repeated_tool_failures=2,
        stall_window_calls=6,
    )
    res = orch.run()
    assert res.turn_count == 2
    assert sum(1 for flag in orch._protocol_window if flag) == 1
    corrs = [
        m
        for m in orch.messages.prompt
        if m.role is MessageRole.USER and "PROTOCOL_CORRECTION" in (m.content or "")
    ]
    assert corrs == []


# ============================================================================
# 2. Fix 2 — Atomic Batch Closure & Orphaned tool_call_id Resume Healer
# ============================================================================


def test_fix2_mid_batch_agent_loop_limit_closes_all_unanswered_calls() -> None:
    """Hitting max_tool_calls mid-batch (both Class A2 and Class C) synthesizes batch-aborted
    closures for every unanswered call in exact batch order."""
    # Case A: Class A2 calls (mark_borrowing): calls 0..1 execute & deliver ok=True; calls 2..4 get batch-aborted!
    ws_a = _mini_workspace()
    registry = _make_failing_registry()
    calls_a = [
        LLMToolCall(
            call_id=f"lim_a_{i}",
            name="mark_borrowing",
            arguments={"item": f"a{i}"},
        )
        for i in range(5)
    ]
    orch_a = FamilySessionOrchestrator(
        _ScriptedProvider([_tool_turn(calls_a)]),
        ws_a,
        registry=registry,
        max_tool_calls=2,
        max_tool_calls_explicit=True,
    )
    with pytest.raises(AgentLoopLimitError, match="max_tool_calls=2"):
        orch_a.run()

    for msg_list in (orch_a.messages.prompt, orch_a.messages.audit):
        tail_tools = msg_list[-5:]
        assert all(m.role is MessageRole.TOOL for m in tail_tools)
        assert [m.tool_call_id for m in tail_tools] == [f"lim_a_{i}" for i in range(5)]
        for m in tail_tools[:2]:
            payload = json.loads(m.content or "{}")
            assert payload["ok"] is True
        for m in tail_tools[2:]:
            payload = json.loads(m.content or "{}")
            assert payload["ok"] is False
            assert payload["result"] is None
            assert payload["error"]["error_type"] == "BatchAbortedError"
            assert payload["error"]["code"] == "batch-aborted"

    # Case B: Class C shadow-run calls (read_working_board): hitting max_tool_calls mid-shadow-run
    # closes ALL 5 undelivered calls with batch-aborted (zero orphaned tool_call_ids)!
    ws_c = _mini_workspace()
    calls_c = [
        LLMToolCall(
            call_id=f"lim_c_{i}",
            name="read_working_board",
            arguments={"item": f"c{i}"},
        )
        for i in range(5)
    ]
    orch_c = FamilySessionOrchestrator(
        _ScriptedProvider([_tool_turn(calls_c)]),
        ws_c,
        registry=registry,
        max_tool_calls=2,
        max_tool_calls_explicit=True,
    )
    with pytest.raises(AgentLoopLimitError, match="max_tool_calls=2"):
        orch_c.run()

    for msg_list in (orch_c.messages.prompt, orch_c.messages.audit):
        tail_tools = msg_list[-5:]
        assert all(m.role is MessageRole.TOOL for m in tail_tools)
        assert [m.tool_call_id for m in tail_tools] == [f"lim_c_{i}" for i in range(5)]
        for m in tail_tools:
            payload = json.loads(m.content or "{}")
            assert payload["ok"] is False
            assert payload["error"]["code"] == "batch-aborted"


def test_fix2_finalize_reconstruction_with_trailing_batch_calls_closes_atomically() -> None:
    """Accepting finalize_reconstruction mid-batch closes any trailing calls with batch-aborted."""
    ws = _mini_workspace()
    registry = _make_failing_registry()
    calls = [
        LLMToolCall(
            call_id="fin_0",
            name="finalize_reconstruction",
            arguments={"rationale": "All checks pass cleanly for test family."},
        ),
        LLMToolCall(
            call_id="trail_1",
            name="read_working_board",
            arguments={"item": "extra"},
        ),
    ]
    provider = _ScriptedProvider([_tool_turn(calls)])
    orch = FamilySessionOrchestrator(provider, ws, registry=registry)
    res = orch.run()
    assert res.finalized is True

    for msg_list in (res.prompt_messages, res.audit_messages):
        assert msg_list[-3].role is MessageRole.ASSISTANT
        assert [c.call_id for c in msg_list[-3].tool_calls] == ["fin_0", "trail_1"]
        assert msg_list[-2].tool_call_id == "fin_0"
        assert json.loads(msg_list[-2].content or "{}")["ok"] is True
        assert msg_list[-1].tool_call_id == "trail_1"
        trail_payload = json.loads(msg_list[-1].content or "{}")
        assert trail_payload["ok"] is False
        assert trail_payload["error"]["code"] == "batch-aborted"


def test_fix2_resume_healer_repairs_13_call_partial_checkpoint_preserving_kv_prefix_and_signature() -> None:
    """Resume healer independently repairs prompt & audit (13 tool_calls, 6 TOOL -> 13/13 paired),
    preserving KV-cache prefix, thought_signature, and idempotency."""
    ws = _mini_workspace()
    registry = _make_failing_registry()
    base_orch = FamilySessionOrchestrator(
        _ScriptedProvider([]), ws, registry=registry
    )
    ckpt = base_orch.export_workspace_checkpoint_state()

    calls_13 = tuple(
        LLMToolCall(
            call_id=f"call_t40_{i:02d}",
            name="edit_cognate_clusters",
            arguments={"item": f"m{i}"},
        )
        for i in range(13)
    )
    asst_msg = LLMMessage(
        role=MessageRole.ASSISTANT,
        content=None,
        tool_calls=calls_13,
    )
    existing_6_tools = tuple(
        LLMMessage(
            role=MessageRole.TOOL,
            content=json.dumps({"ok": True, "result": {"idx": i}, "error": None}),
            tool_call_id=f"call_t40_{i:02d}",
            name="edit_cognate_clusters",
        )
        for i in range(6)
    )
    # Give audit an extra earlier user/assistant pair so prompt and audit have different lengths.
    extra_audit_prefix = (
        LLMMessage(role=MessageRole.USER, content="Pre-compaction turn."),
        LLMMessage(role=MessageRole.ASSISTANT, content="Acknowledged."),
    )
    broken_prompt = (*ckpt.prompt_messages, asst_msg, *existing_6_tools)
    broken_audit = (*ckpt.audit_messages, *extra_audit_prefix, asst_msg, *existing_6_tools)
    sig_val = "Cq4BAdHtim9zaGFkb3d5IGludGVybmFsIHN0YXRl"
    broken_ckpt = ckpt.model_copy(
        update={
            "prompt_messages": broken_prompt,
            "audit_messages": broken_audit,
            "provider_thought_signatures": {"call_t40_00": sig_val},
            "finalized": False,
        }
    )

    # Use a real LiteLLMProvider (with stub completion_fn) to verify thought_signature wire replay!
    captured_payload: dict[str, Any] = {}

    def _stub_completion(**kwargs: Any) -> dict[str, Any]:
        captured_payload.update(kwargs)
        return {
            "id": "resp-resumed",
            "model": "gemini-3-flash-preview",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": "Resumed cleanly.", "tool_calls": None},
                }
            ],
        }

    litellm_prov = LiteLLMProvider(
        "gemini/gemini-3-flash-preview", completion_fn=_stub_completion
    )
    resumed = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        litellm_prov,
        broken_ckpt,
        registry=registry,
        require_explicit_finalize=False,
    )

    # Both prompt and audit are healed to 13/13 paired TOOL responses, preserving prefix verbatim.
    assert resumed.messages.prompt[: len(broken_prompt)] == list(broken_prompt)
    assert resumed.messages.audit[: len(broken_audit)] == list(broken_audit)
    healed_prompt_tools = resumed.messages.prompt[len(ckpt.prompt_messages) + 1 :]
    healed_audit_tools = resumed.messages.audit[
        len(ckpt.audit_messages) + len(extra_audit_prefix) + 1 :
    ]
    expected_ids = [c.call_id for c in calls_13]
    assert [m.tool_call_id for m in healed_prompt_tools] == expected_ids
    assert [m.tool_call_id for m in healed_audit_tools] == expected_ids
    for m in healed_prompt_tools[6:]:
        payload = json.loads(m.content or "{}")
        assert payload["ok"] is False
        assert payload["result"] is None
        assert payload["error"]["code"] == "batch-aborted"
        assert "re-issue on this turn" in payload["error"]["message"]

    # Idempotent: second call returns 0 edits.
    assert _heal_trailing_partial_tool_batch(resumed.messages.prompt) == 0
    assert _heal_trailing_partial_tool_batch(resumed.messages.audit) == 0

    # Running the resumed session replays 13/13 paired tool calls with thought_signature intact!
    res = resumed.run()
    assert res.turn_count == 1
    wire_msgs = captured_payload["messages"]
    asst_wire = next(
        m for m in wire_msgs if m["role"] == "assistant" and m.get("tool_calls")
    )
    assert len(asst_wire["tool_calls"]) == 13
    assert (
        asst_wire["tool_calls"][0]["provider_specific_fields"]["thought_signature"]
        == sig_val
    )
    asst_wire_idx = wire_msgs.index(asst_wire)
    tool_wires = wire_msgs[asst_wire_idx + 1 : asst_wire_idx + 14]
    assert len(tool_wires) == 13
    assert [m["tool_call_id"] for m in tool_wires] == expected_ids


# ============================================================================
# 3. Fix 3 — Idempotent Singleton Promotion in edit_cognate_clusters
# ============================================================================


def test_fix3_eject_false_cognate_promotes_singleton_in_place_and_handles_mixed_lists() -> None:
    """eject_false_cognate promotes 1-member bootstrap singletons in place (same cg* ID,
    idempotent on re-call) and handles mixed [singleton_fid, multi_fid] lists cleanly."""
    ws = _make_workspace(
        "fix3_singleton_promote",
        ("L1", "L2", "L3"),
        {
            "C1": {"L1": ("m", "a", "n", "a"), "L2": ("m", "a", "n", "a"), "L3": ("m", "a", "n", "a")},
            "C2": {"L1": ("s", "a", "l", "a"), "L2": ("s", "a", "l", "a"), "L3": ("n", "æ", "t", "i")},
        },
        newick="((L1,L2)N1,L3)Root;",
    )
    # Install deterministic bootstrap clusters: cg_multi={L1,L2}, cg_single={L3}.
    def _seed_clusters(snap, alloc):
        next_cgs = {
            cid: cg for cid, cg in snap.cognate_clusters.items() if cg.concept_id != "C2"
        }
        cg_m = alloc.next_cognate_cluster_id()
        cg_s = alloc.next_cognate_cluster_id()
        next_cgs[cg_m] = CognateClusterState(
            cluster_id=cg_m,
            concept_id="C2",
            form_ids=("F_L1_C2_01", "F_L2_C2_01"),
            origin="bootstrap",
            rationale="Bootstrap multi-member cluster.",
        )
        next_cgs[cg_s] = CognateClusterState(
            cluster_id=cg_s,
            concept_id="C2",
            form_ids=("F_L3_C2_01",),
            origin="bootstrap",
            rationale="Bootstrap singleton cluster.",
        )
        return {"cognate_clusters": next_cgs}

    ws.commit_mutation("edit_cognate_clusters", "Seed deterministic bootstrap clusters.", _seed_clusters)
    snap0 = ws.current_snapshot
    cg_single_id = next(
        cid for cid, cg in snap0.cognate_clusters.items() if cg.form_ids == ("F_L3_C2_01",)
    )
    cg_multi_id = next(
        cid
        for cid, cg in snap0.cognate_clusters.items()
        if set(cg.form_ids) == {"F_L1_C2_01", "F_L2_C2_01"}
    )
    assert snap0.cognate_clusters[cg_single_id].origin == "bootstrap"
    total_clusters_before = len(snap0.cognate_clusters)

    # 1. Promote singleton in place (keeps exact same cg* ID, no redundant cluster minted).
    res1 = edit_cognate_clusters(
        ws,
        rationale="Confirm L3:C2 'næti' as a genuine non-cognate lexical innovation.",
        concept_id="C2",
        action="eject_false_cognate",
        form_ids=("F_L3_C2_01",),
    )
    assert res1.affected_cluster_ids == (cg_single_id,)
    assert res1.removed_cluster_ids == ()
    snap1 = ws.current_snapshot
    assert len(snap1.cognate_clusters) == total_clusters_before
    promoted = snap1.cognate_clusters[cg_single_id]
    assert promoted.origin == "agent_edited"
    assert promoted.form_ids == ("F_L3_C2_01",)
    assert promoted.concept_id == "C2"
    assert promoted.updated_at_rev == res1.rev

    # 2. Re-calling on the already agent_edited singleton is 100% idempotent (same cg* ID).
    res2 = edit_cognate_clusters(
        ws,
        rationale="Re-confirm L3:C2 singleton non-cognate idempotently without error.",
        concept_id="C2",
        action="eject_false_cognate",
        form_ids=("F_L3_C2_01",),
    )
    assert res2.affected_cluster_ids == (cg_single_id,)
    assert ws.current_snapshot.cognate_clusters[cg_single_id].origin == "agent_edited"
    assert len(ws.current_snapshot.cognate_clusters) == total_clusters_before

    # 3. Mixed list [singleton_fid, multi_fid] promotes singleton in place AND splits multi_fid cleanly!
    res3 = edit_cognate_clusters(
        ws,
        rationale="Confirm L3 singleton and eject L1 from multi-member C2 cluster together.",
        concept_id="C2",
        action="eject_false_cognate",
        form_ids=("F_L3_C2_01", "F_L1_C2_01"),
    )
    snap3 = ws.current_snapshot
    assert cg_single_id in res3.affected_cluster_ids
    assert snap3.cognate_clusters[cg_single_id].form_ids == ("F_L3_C2_01",)
    assert snap3.cognate_clusters[cg_multi_id].form_ids == ("F_L2_C2_01",)
    l1_cg = next(
        cg for cg in snap3.cognate_clusters.values() if cg.form_ids == ("F_L1_C2_01",)
    )
    assert l1_cg.cluster_id != cg_multi_id and l1_cg.cluster_id != cg_single_id
    assert l1_cg.origin == "agent_edited"


# ============================================================================
# 4. Fix 4 — Two-Tier PanPhon + Segmental NED Calibration & Isolate-Leaf Support
# ============================================================================


def test_fix4_stress_aware_segmental_ned_handles_boundaries_stress_and_ambiguous_slots() -> None:
    # Boundaries stripped; stress stripped when target_stress_transcribed is False/None.
    assert _stress_aware_segmental_ned(
        ("p", "-", "ˈa", "t", "a"),
        ("p", "a", "t", "a"),
        target_stress_transcribed=False,
    ) == pytest.approx(0.0)
    assert _stress_aware_segmental_ned(
        ("p", "ˈa", "t", "a"),
        ("p", "a", "t", "a"),
        target_stress_transcribed=None,
    ) == pytest.approx(0.0)
    # Nucleus normalization when target_stress_transcribed is True: onset vs nucleus match!
    assert _stress_aware_segmental_ned(
        ("ˈp", "a", "t", "a"),
        ("p", "ˈa", "t", "a"),
        target_stress_transcribed=True,
    ) == pytest.approx(0.0)
    # Ambiguous merger slots score 0.0 token edit distance when pred matches an option!
    assert _stress_aware_segmental_ned(
        ("p", "o", "t", "a"),
        ("p", "a", "t", "a"),
        target_stress_transcribed=False,
        ambiguous_slots_b={1: ("a", "o")},
    ) == pytest.approx(0.0)
    # Completely unrelated CVCV scores 1.0!
    assert _stress_aware_segmental_ned(
        ("s", "i", "l", "a"),
        ("n", "æ", "t", "i"),
        target_stress_transcribed=False,
    ) == pytest.approx(1.0)


def test_fix4_two_tier_paths_a_b_c_and_branch_family_verifier_parity() -> None:
    """Verify Path A (with parent-only semantic_shift loophole closed), Path B (*pata->*hoto kept,
    *muwu->*kula excluded in BOTH branch & family verifiers), and Path C (isolate leaf *sila->næti)."""
    # Tree: ((L1, L2)N1, (L3, L4)N2, L5)Root
    # - C_ID1..C_ID3: shared exact cognates (>= 3 surviving concepts for anti-gaming guard)
    # - C_WIDI: *widi -> *widi split across bootstrap clusters -> NEVER excluded
    # - C_PATA: *pata -> *hoto (fned=0.1165, sned=0.75) bootstrap on N1 -> NOT excluded under Path B (< 0.16)
    # - C_KULA: *muwu -> *kula (fned=0.2083, sned=0.75) bootstrap on N1 -> EXCLUDED via Path B in BOTH branch & family!
    # - C_ISO:  *sila (L1..L4) -> næti (L5 1-taxon singleton, fned=0.143, sned=1.0) -> EXCLUDED via Path C!
    # - C_SLIP: *hæpa (L1..L4) -> hipa (L5 singleton, fned=0.022, sned=0.25) -> NOT excluded even after Path A edit!
    # - C_FAELI: *fæli (L1..L4) -> hæna (L5 singleton, fned=0.0995, sned=0.75) -> NOT excluded under Path C (< 0.14),
    #            EXCLUDED via Path A once promoted to agent_edited!
    # - C_SHIFT_LOAN: parent_cg is semantic_shift (*maiː), L5 shares bootstrap loan 'muu' (fned=0.114) with L4 ->
    #                 MUST NOT get Path-A 0.09 shortcut (parent-only non-bootstrap requires > 0.35)!
    taxa = ("L1", "L2", "L3", "L4", "L5")
    concept_forms = {
        "C_ID1": {t: ("m", "a", "n", "a") for t in taxa},
        "C_ID2": {t: ("s", "a", "l", "a") for t in taxa},
        "C_ID3": {t: ("r", "o", "m", "a") for t in taxa},
        "C_WIDI": {t: ("w", "i", "d", "i") for t in taxa},
        "C_PATA": {
            "L1": ("h", "o", "t", "o"),
            "L2": ("h", "o", "t", "o"),
            "L3": ("p", "a", "t", "a"),
            "L4": ("p", "a", "t", "a"),
            "L5": ("p", "a", "t", "a"),
        },
        "C_KULA": {
            "L1": ("k", "u", "l", "a"),
            "L2": ("k", "u", "l", "a"),
            "L3": ("m", "u", "w", "u"),
            "L4": ("m", "u", "w", "u"),
            "L5": ("m", "u", "w", "u"),
        },
        "C_ISO": {
            "L1": ("s", "i", "l", "a"),
            "L2": ("s", "i", "l", "a"),
            "L3": ("s", "i", "l", "a"),
            "L4": ("s", "i", "l", "a"),
            "L5": ("n", "æ", "t", "i"),
        },
        "C_SLIP": {
            "L1": ("h", "æ", "p", "a"),
            "L2": ("h", "æ", "p", "a"),
            "L3": ("h", "æ", "p", "a"),
            "L4": ("h", "æ", "p", "a"),
            "L5": ("h", "i", "p", "a"),
        },
        "C_FAELI": {
            "L1": ("f", "æ", "l", "i"),
            "L2": ("f", "æ", "l", "i"),
            "L3": ("f", "æ", "l", "i"),
            "L4": ("f", "æ", "l", "i"),
            "L5": ("h", "æ", "n", "a"),
        },
        "C_SHIFT_LOAN": {
            "L1": ("m", "a", "iː"),
            "L2": ("m", "a", "iː"),
            "L3": ("m", "a", "iː"),
            "L4": ("m", "u", "u"),
            "L5": ("m", "u", "u"),
        },
    }
    ws = _make_workspace(
        "fix4_two_tier_test",
        taxa,
        concept_forms,
        newick="((L1,L2)N1,(L3,L4)N2,L5)Root;",
    )

    cg_ids: dict[tuple[str, str], str] = {}

    def _install_clusters(snap, alloc):
        managed = {"C_WIDI", "C_PATA", "C_KULA", "C_ISO", "C_SLIP", "C_FAELI", "C_SHIFT_LOAN"}
        next_cgs = {
            cid: cg for cid, cg in snap.cognate_clusters.items() if cg.concept_id not in managed
        }

        def _add(cid: str, label: str, fids: tuple[str, ...], origin: str = "bootstrap") -> None:
            cg_id = alloc.next_cognate_cluster_id()
            next_cgs[cg_id] = CognateClusterState(
                cluster_id=cg_id,
                concept_id=cid,
                form_ids=fids,
                origin=origin,  # type: ignore[arg-type]
                rationale=f"Test cluster {cid}:{label}",
            )
            cg_ids[(cid, label)] = cg_id

        for cid in ("C_WIDI", "C_PATA", "C_KULA"):
            _add(cid, "N1", (f"F_L1_{cid}_01", f"F_L2_{cid}_01"))
            _add(cid, "Root", (f"F_L3_{cid}_01", f"F_L4_{cid}_01", f"F_L5_{cid}_01"))
        for cid in ("C_ISO", "C_SLIP", "C_FAELI"):
            _add(
                cid,
                "Root",
                (f"F_L1_{cid}_01", f"F_L2_{cid}_01", f"F_L3_{cid}_01", f"F_L4_{cid}_01"),
            )
            _add(cid, "L5", (f"F_L5_{cid}_01",))

        # C_SHIFT_LOAN: parent_cg has origin="semantic_shift", child L5 shares bootstrap loan cluster with L4!
        _add(
            "C_SHIFT_LOAN",
            "Root",
            ("F_L1_C_SHIFT_LOAN_01", "F_L2_C_SHIFT_LOAN_01", "F_L3_C_SHIFT_LOAN_01"),
            origin="semantic_shift",
        )
        _add(
            "C_SHIFT_LOAN",
            "L5",
            ("F_L4_C_SHIFT_LOAN_01", "F_L5_C_SHIFT_LOAN_01"),
            origin="bootstrap",
        )
        return {"cognate_clusters": next_cgs}

    ws.commit_mutation("edit_cognate_clusters", "Install Fix-4 test clusters.", _install_clusters)

    _commit_protos(
        ws,
        {
            "Root": {
                "C_ID1": ("m", "a", "n", "a"),
                "C_ID2": ("s", "a", "l", "a"),
                "C_ID3": ("r", "o", "m", "a"),
                "C_WIDI": ("w", "i", "d", "i"),
                "C_PATA": ("p", "a", "t", "a"),
                "C_KULA": ("m", "u", "w", "u"),
                "C_ISO": ("s", "i", "l", "a"),
                "C_SLIP": ("h", "æ", "p", "a"),
                "C_FAELI": ("f", "æ", "l", "i"),
                "C_SHIFT_LOAN": ("m", "a", "iː"),
            },
            "N1": {
                "C_ID1": ("m", "a", "n", "a"),
                "C_ID2": ("s", "a", "l", "a"),
                "C_ID3": ("r", "o", "m", "a"),
                "C_WIDI": ("w", "i", "d", "i"),
                "C_PATA": ("h", "o", "t", "o"),
                "C_KULA": ("k", "u", "l", "a"),
                "C_ISO": ("s", "i", "l", "a"),
                "C_SLIP": ("h", "æ", "p", "a"),
                "C_FAELI": ("f", "æ", "l", "i"),
                "C_SHIFT_LOAN": ("m", "a", "iː"),
            },
            "N2": {
                "C_ID1": ("m", "a", "n", "a"),
                "C_ID2": ("s", "a", "l", "a"),
                "C_ID3": ("r", "o", "m", "a"),
                "C_WIDI": ("w", "i", "d", "i"),
                "C_PATA": ("p", "a", "t", "a"),
                "C_KULA": ("m", "u", "w", "u"),
                "C_ISO": ("s", "i", "l", "a"),
                "C_SLIP": ("h", "æ", "p", "a"),
                "C_FAELI": ("f", "æ", "l", "i"),
                "C_SHIFT_LOAN": ("m", "a", "iː"),
            },
        },
        source_clusters_by_node={
            "Root": {
                cid: cg_ids[(cid, "Root")]
                for cid in ("C_WIDI", "C_PATA", "C_KULA", "C_ISO", "C_SLIP", "C_FAELI", "C_SHIFT_LOAN")
            },
            "N1": {
                "C_WIDI": cg_ids[("C_WIDI", "N1")],
                "C_PATA": cg_ids[("C_PATA", "N1")],
                "C_KULA": cg_ids[("C_KULA", "N1")],
                "C_ISO": cg_ids[("C_ISO", "Root")],
                "C_SLIP": cg_ids[("C_SLIP", "Root")],
                "C_FAELI": cg_ids[("C_FAELI", "Root")],
                "C_SHIFT_LOAN": cg_ids[("C_SHIFT_LOAN", "Root")],
            },
            "N2": {
                cid: cg_ids[(cid, "Root")]
                for cid in ("C_WIDI", "C_PATA", "C_KULA", "C_ISO", "C_SLIP", "C_FAELI", "C_SHIFT_LOAN")
            },
        },
    )

    # 1. Internal clade Root->N1: Path B excludes C_KULA (*muwu->*kula), keeps C_PATA & C_WIDI!
    br_n1 = verify_branch_derivation(ws, "Root", "N1", failures_only=False)
    n1_cids = {e.concept_id for e in br_n1.entries}
    assert br_n1.excluded_lexical_replacement_count == 1
    assert "C_KULA" not in n1_cids
    assert "C_PATA" in n1_cids
    assert "C_WIDI" in n1_cids

    # 2. Isolate leaf Root->L5 (before Path A edits):
    #    - C_ISO (*sila->næti, fned=0.143, sned=1.0, 1-taxon singleton) EXCLUDED via Path C!
    #    - C_FAELI (*fæli->hæna, fned=0.0995 < 0.14) NOT excluded yet under Path C!
    #    - C_SLIP (*hæpa->hipa, fned=0.022, sned=0.25) NOT excluded!
    #    - C_SHIFT_LOAN (parent semantic_shift, child bootstrap loan fned=0.114) NOT excluded!
    br_l5 = verify_branch_derivation(ws, "Root", "L5", failures_only=False)
    l5_cids = {e.concept_id for e in br_l5.entries}
    assert br_l5.excluded_lexical_replacement_count == 1
    assert "C_ISO" not in l5_cids
    assert "C_FAELI" in l5_cids
    assert "C_SLIP" in l5_cids
    assert "C_SHIFT_LOAN" in l5_cids

    # 3. Family verifier parity: C_KULA excluded on L1/L2, C_PATA kept on L1/L2, C_ISO excluded on L5!
    fam = verify_family_derivation(ws, failures_only=False)
    l1_fam_cids = {a.concept_id for a in fam.leaf_attributions if a.leaf_id == "L1"}
    l5_fam_cids = {a.concept_id for a in fam.leaf_attributions if a.leaf_id == "L5"}
    assert "C_KULA" not in l1_fam_cids
    assert "C_PATA" in l1_fam_cids
    assert "C_WIDI" in l1_fam_cids
    assert "C_ISO" not in l5_fam_cids
    assert "C_FAELI" in l5_fam_cids
    assert "C_SHIFT_LOAN" in l5_fam_cids

    # 4. Promote C_FAELI and C_SLIP singletons via eject_false_cognate (Fix 3 + Fix 4 Path A):
    #    - C_FAELI (fned=0.0995 >= 0.09, sned=0.75 >= 0.50) NOW EXCLUDED via Path A!
    #    - C_SLIP (fned=0.022 < 0.09, sned=0.25 < 0.50) STILL BLOCKED even with agent_edited!
    edit_cognate_clusters(
        ws,
        rationale="Confirm L5:C_FAELI 'hæna' as non-cognate lexical replacement.",
        concept_id="C_FAELI",
        action="eject_false_cognate",
        form_ids=("F_L5_C_FAELI_01",),
    )
    edit_cognate_clusters(
        ws,
        rationale="Attempt to eject near-cognate L5:C_SLIP 'hipa' to test Path-A guard.",
        concept_id="C_SLIP",
        action="eject_false_cognate",
        form_ids=("F_L5_C_SLIP_01",),
    )
    br_l5_after = verify_branch_derivation(ws, "Root", "L5", failures_only=False)
    l5_after_cids = {e.concept_id for e in br_l5_after.entries}
    assert br_l5_after.excluded_lexical_replacement_count == 2
    assert "C_ISO" not in l5_after_cids
    assert "C_FAELI" not in l5_after_cids
    assert "C_SLIP" in l5_after_cids
    assert "C_SHIFT_LOAN" in l5_after_cids

    # 5. Path-C 3-taxon guard: in a 3-taxon family (A,B,C)Root where only 2 outside taxa
    #    attest parent_cg, unedited bootstrap singletons are NOT auto-excluded by Path C
    #    (preventing small-family broken branches from masking residuals without Path A edits).
    ws_3tax = _make_workspace(
        "fix4_path_c_3tax_guard",
        ("A", "B", "C"),
        {
            "C1": {t: ("m", "a", "n", "a") for t in ("A", "B", "C")},
            "C2": {t: ("s", "a", "l", "a") for t in ("A", "B", "C")},
            "C3": {t: ("r", "o", "m", "a") for t in ("A", "B", "C")},
            "C4": {"A": ("n", "æ", "t", "i"), "B": ("s", "i", "l", "a"), "C": ("s", "i", "l", "a")},
        },
        newick="(A,B,C)Root;",
    )
    snap_3 = ws_3tax.current_snapshot
    cg_bc = next(
        cid for cid, cg in snap_3.cognate_clusters.items() if "F_B_C4_01" in cg.form_ids
    )
    _commit_protos(
        ws_3tax,
        {
            "Root": {
                "C1": ("m", "a", "n", "a"),
                "C2": ("s", "a", "l", "a"),
                "C3": ("r", "o", "m", "a"),
                "C4": ("s", "i", "l", "a"),
            }
        },
        source_clusters_by_node={"Root": {"C4": cg_bc}},
    )
    br_3tax = verify_branch_derivation(ws_3tax, "Root", "A", failures_only=False)
    assert br_3tax.excluded_lexical_replacement_count == 0
    assert any(e.concept_id == "C4" and not e.exact_match for e in br_3tax.entries)


# ============================================================================
# 5. Fix 5 — Semantic-Shift Dual-Concept Projection & Scoped Direct-Sister Skip
# ============================================================================


def test_fix5_semantic_shift_dual_projection_and_scoped_sister_donor_skip() -> None:
    """Fix 5:
    (a) Cross-concept semantic_shift members take min(proj(m.concept_id), proj(cg.concept_id))
        so neither direction produces false forward-mismatch outliers;
    (b) Direct-sister donors are skipped ONLY inside semantic_shift clusters;
    (c) Cross-clade bootstrap same-cluster loan corroboration remains 100% intact!
    """
    taxa = ("L1", "L2", "L3", "L4")
    concept_forms = {
        # Padding cognates so LexStat PMI and adaptive donor ceilings have clean baselines.
        "C_P1": {t: ("m", "a", "n", "a") for t in taxa},
        "C_P2": {t: ("s", "a", "l", "a") for t in taxa},
        "C_P3": {t: ("r", "o", "m", "a") for t in taxa},
        "C_P4": {t: ("p", "a", "k", "a") for t in taxa},
        "C_P5": {t: ("l", "u", "n", "a") for t in taxa},
        # Direction 1 (needs proj(m.concept_id)):
        # Semantic shift anchored at C_ANCHOR1 ('tahunak'): L1 & L2 shifted into C_SHIFT1 ('tahunak')
        # while N1 proto for C_ANCHOR1 is 'mola' (NED=0.487 >= 0.35!) and N1 proto for C_SHIFT1 is 'tahunak' (0.0).
        "C_ANCHOR1": {
            "L1": ("m", "o", "l", "a"),
            "L2": ("m", "o", "l", "a"),
            "L3": ("t", "a", "h", "u", "n", "a", "k"),
            "L4": ("t", "a", "h", "u", "n", "a", "k"),
        },
        "C_SHIFT1": {
            "L1": ("t", "a", "h", "u", "n", "a", "k"),
            "L2": ("t", "a", "h", "u", "n", "a", "k"),
            "L3": ("p", "i", "k", "i"),
            "L4": ("p", "i", "k", "i"),
        },
        # Direction 2 (needs proj(cg.concept_id)):
        # Semantic shift anchored at C_ANCHOR2 ('kanabak'): L3 shifted into C_SHIFT2 ('kanabak')
        # where N2 proto for C_ANCHOR2 is 'kanabak' (0.0) and N2 proto for C_SHIFT2 is 'suri' (NED=0.522 >= 0.35!).
        "C_ANCHOR2": {
            "L1": ("k", "a", "n", "a", "b", "a", "k"),
            "L2": ("k", "a", "n", "a", "b", "a", "k"),
            "L3": ("k", "a", "n", "a", "b", "a", "k"),
            "L4": ("k", "a", "n", "a", "b", "a", "k"),
        },
        "C_SHIFT2": {
            "L1": ("s", "u", "r", "i"),
            "L2": ("s", "u", "r", "i"),
            "L3": ("k", "a", "n", "a", "b", "a", "k"),
            "L4": ("s", "u", "r", "i"),
        },
        # Clause 2a: Direct-sister skip inside semantic_shift cluster!
        # L1 and L2 (direct sisters under N1) both carry 'beguran' on C_SIS_SHIFT, linked into
        # semantic_shift cluster anchored at C_SIS_ANCHOR; both N1 protos ('topo'/'zima') diverge
        # sharply (NED >= 0.49 >= 0.35) so _evaluate_donor_corroboration runs — sister L2 MUST NOT
        # corroborate L1 as a loan!
        "C_SIS_ANCHOR": {
            "L1": ("t", "o", "p", "o"),
            "L2": ("t", "o", "p", "o"),
            "L3": ("b", "e", "g", "u", "r", "a", "n"),
            "L4": ("b", "e", "g", "u", "r", "a", "n"),
        },
        "C_SIS_SHIFT": {
            "L1": ("b", "e", "g", "u", "r", "a", "n"),
            "L2": ("b", "e", "g", "u", "r", "a", "n"),
            "L3": ("n", "i", "r", "a"),
            "L4": ("n", "i", "r", "a"),
        },
        # Clause 2b: Cross-clade bootstrap same-cluster loan MUST STILL be corroborated!
        # N1 proto for C_LOAN is *pata (retained in L2), but L1 borrowed 'kumorin' (NED=0.507 >= 0.35)
        # from N2 (L3/L4) and shares the SAME bootstrap cluster with L3 & L4!
        "C_LOAN": {
            "L1": ("k", "u", "m", "o", "r", "i", "n"),
            "L2": ("p", "a", "t", "a"),
            "L3": ("k", "u", "m", "o", "r", "i", "n"),
            "L4": ("k", "u", "m", "o", "r", "i", "n"),
        },
    }
    ws = _make_workspace(
        "fix5_shift_and_loan_test",
        taxa,
        concept_forms,
        newick="((L1,L2)N1,(L3,L4)N2)Root;",
    )

    # Link the 3 semantic_shift clusters using the real workspace mutation tool.
    link_semantic_shift(
        ws,
        rationale="Link C_ANCHOR1 (L3/L4) and shifted C_SHIFT1 (L1/L2) 'tahu' cognates.",
        source_concept_id="C_ANCHOR1",
        target_concept_id="C_SHIFT1",
        linked_form_ids=(
            "F_L3_C_ANCHOR1_01",
            "F_L4_C_ANCHOR1_01",
            "F_L1_C_SHIFT1_01",
            "F_L2_C_SHIFT1_01",
        ),
        root_concept_candidates=("C_ANCHOR1", "C_SHIFT1"),
        preferred_root_concept_id="C_ANCHOR1",
    )
    link_semantic_shift(
        ws,
        rationale="Link C_ANCHOR2 (L1/L2/L4) and shifted C_SHIFT2 (L3) 'kana' cognates.",
        source_concept_id="C_ANCHOR2",
        target_concept_id="C_SHIFT2",
        linked_form_ids=(
            "F_L1_C_ANCHOR2_01",
            "F_L2_C_ANCHOR2_01",
            "F_L4_C_ANCHOR2_01",
            "F_L3_C_SHIFT2_01",
        ),
        root_concept_candidates=("C_ANCHOR2", "C_SHIFT2"),
        preferred_root_concept_id="C_ANCHOR2",
    )
    link_semantic_shift(
        ws,
        rationale="Link C_SIS_ANCHOR (L3/L4) and shifted C_SIS_SHIFT (L1/L2) 'begu' cognates.",
        source_concept_id="C_SIS_ANCHOR",
        target_concept_id="C_SIS_SHIFT",
        linked_form_ids=(
            "F_L3_C_SIS_ANCHOR_01",
            "F_L4_C_SIS_ANCHOR_01",
            "F_L1_C_SIS_SHIFT_01",
            "F_L2_C_SIS_SHIFT_01",
        ),
        root_concept_candidates=("C_SIS_ANCHOR", "C_SIS_SHIFT"),
        preferred_root_concept_id="C_SIS_ANCHOR",
    )

    # Ensure C_LOAN has L1, L3, L4 in the SAME bootstrap cluster (simulating LexStat PMI grouping
    # an intra-family loan with its cross-clade donor!).
    def _force_bootstrap_loan_cluster(snap, alloc):
        next_cgs = {
            cid: cg for cid, cg in snap.cognate_clusters.items() if cg.concept_id != "C_LOAN"
        }
        cg_loan = alloc.next_cognate_cluster_id()
        cg_nat = alloc.next_cognate_cluster_id()
        next_cgs[cg_loan] = CognateClusterState(
            cluster_id=cg_loan,
            concept_id="C_LOAN",
            form_ids=("F_L1_C_LOAN_01", "F_L3_C_LOAN_01", "F_L4_C_LOAN_01"),
            origin="bootstrap",
            rationale="Bootstrap cluster grouping cross-clade loan L1 with donors L3/L4.",
        )
        next_cgs[cg_nat] = CognateClusterState(
            cluster_id=cg_nat,
            concept_id="C_LOAN",
            form_ids=("F_L2_C_LOAN_01",),
            origin="bootstrap",
            rationale="Bootstrap native L2 cluster.",
        )
        return {"cognate_clusters": next_cgs}

    ws.commit_mutation(
        "edit_cognate_clusters",
        "Install same-cluster cross-clade bootstrap loan fixture for Fix 5.",
        _force_bootstrap_loan_cluster,
    )

    _commit_protos(
        ws,
        {
            "N1": {
                "C_P1": ("m", "a", "n", "a"),
                "C_P2": ("s", "a", "l", "a"),
                "C_P3": ("r", "o", "m", "a"),
                "C_P4": ("p", "a", "k", "a"),
                "C_P5": ("l", "u", "n", "a"),
                "C_ANCHOR1": ("m", "o", "l", "a"),
                "C_SHIFT1": ("t", "a", "h", "u", "n", "a", "k"),
                "C_ANCHOR2": ("k", "a", "n", "a", "b", "a", "k"),
                "C_SHIFT2": ("s", "u", "r", "i"),
                # Neither C_SIS_ANCHOR nor C_SIS_SHIFT matches 'beguran' at N1 -> triggers high fwd_ned (>= 0.49)!
                "C_SIS_ANCHOR": ("t", "o", "p", "o"),
                "C_SIS_SHIFT": ("z", "i", "m", "a"),
                "C_LOAN": ("p", "a", "t", "a"),
            },
            "N2": {
                "C_P1": ("m", "a", "n", "a"),
                "C_P2": ("s", "a", "l", "a"),
                "C_P3": ("r", "o", "m", "a"),
                "C_P4": ("p", "a", "k", "a"),
                "C_P5": ("l", "u", "n", "a"),
                "C_ANCHOR1": ("t", "a", "h", "u", "n", "a", "k"),
                "C_SHIFT1": ("p", "i", "k", "i"),
                "C_ANCHOR2": ("k", "a", "n", "a", "b", "a", "k"),
                "C_SHIFT2": ("s", "u", "r", "i"),
                "C_SIS_ANCHOR": ("b", "e", "g", "u", "r", "a", "n"),
                "C_SIS_SHIFT": ("n", "i", "r", "a"),
                "C_LOAN": ("k", "u", "m", "o", "r", "i", "n"),
            },
            "Root": {
                "C_P1": ("m", "a", "n", "a"),
                "C_P2": ("s", "a", "l", "a"),
                "C_P3": ("r", "o", "m", "a"),
                "C_P4": ("p", "a", "k", "a"),
                "C_P5": ("l", "u", "n", "a"),
                "C_ANCHOR1": ("t", "a", "h", "u", "n", "a", "k"),
                "C_ANCHOR2": ("k", "a", "n", "a", "b", "a", "k"),
                "C_SIS_ANCHOR": ("b", "e", "g", "u", "r", "a", "n"),
                "C_LOAN": ("p", "a", "t", "a"),
            },
        },
    )

    cands = inspect_cognate_candidates(ws)
    outliers_by_fid = {o.form_id: o for o in cands.cluster_outliers}

    # Clause 1: Both semantic-shift directions resolve to fwd_ned=0.0 -> NOT false outliers!
    assert "F_L1_C_SHIFT1_01" not in outliers_by_fid
    assert "F_L2_C_SHIFT1_01" not in outliers_by_fid
    assert "F_L3_C_SHIFT2_01" not in outliers_by_fid

    # Clause 2a: Direct sister L2 in semantic_shift cluster MUST NOT corroborate L1 as a loan!
    assert "F_L1_C_SIS_SHIFT_01" in outliers_by_fid
    sis_outlier = outliers_by_fid["F_L1_C_SIS_SHIFT_01"]
    assert sis_outlier.recommended_action == "eject_false_cognate", (
        f"Direct sister in semantic_shift cluster falsely triggered loan alert: {sis_outlier}"
    )
    assert "L2:" not in sis_outlier.reason

    # Clause 2b: Cross-clade bootstrap same-cluster loan (L1 'kumorin' sharing bootstrap cluster
    # with donors L3/L4) MUST STILL be detected as check_loan_stratum!
    assert "F_L1_C_LOAN_01" in outliers_by_fid
    loan_cand = outliers_by_fid["F_L1_C_LOAN_01"]
    assert loan_cand.recommended_action == "check_loan_stratum"
    assert ("L3" in loan_cand.reason) or ("L4" in loan_cand.reason)
