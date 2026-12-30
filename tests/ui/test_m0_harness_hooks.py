"""M0 tests: observation-only LiteLLM 3-state thinking, byte-identical payloads,
opt-in non-throwing capped ui_trace.jsonl, WorkspaceEvent(extra='forbid') compat,
InterventionQueue inbox actions, and Hierarchical routed HITL + scoped events."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction.agent.family_orchestrator import FamilySessionOrchestrator
from cognate_reconstruction.agent.hierarchical_orchestrator import (
    HierarchicalFamilyOrchestrator,
)
from cognate_reconstruction.agent.providers.litellm_provider import (
    LiteLLMProvider,
    ObservedProviderResponseMetadata,
    ReasoningHistory,
    THOUGHT_SIGNATURE_SEPARATOR,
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
from cognate_reconstruction.hitl.events import (
    WORKSPACE_EVENT_KINDS,
    WorkspaceEventBus,
    load_events_jsonl,
)
from cognate_reconstruction.hitl.intervention import (
    AskLinguistPrompt,
    InterventionQueue,
    RoutedInterventionDispatcher,
)
from cognate_reconstruction.hitl.ui_trace import (
    MAX_READONLY_RESULT_BYTES,
    UITraceWriter,
    cap_tool_result_payload,
    load_ui_trace_jsonl,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import WorkspaceEvent
from cognate_reconstruction.workspace.state import FamilyWorkspace


def _build_wordlist(
    *,
    dataset_id: str = "ui_test_fam",
    n_taxa: int = 4,
    n_concepts: int = 10,
) -> WordlistInput:
    taxa = tuple(TaxonSpec(taxon_id=f"L{i + 1:02d}", origin="attested") for i in range(n_taxa))
    concepts = tuple(f"C{c + 1:02d}" for c in range(n_concepts))
    forms: list[InputForm] = []
    stems = [
        ("p", "a", "t", "a"),
        ("k", "a", "l", "a"),
        ("m", "a", "n", "a"),
        ("t", "a", "r", "a"),
        ("s", "a", "p", "a"),
        ("b", "a", "n", "a"),
        ("d", "a", "l", "a"),
        ("g", "a", "r", "a"),
        ("l", "a", "m", "a"),
        ("n", "a", "t", "a"),
    ]
    fid = 1
    for t_idx, taxon in enumerate(taxa):
        for c_idx, cid in enumerate(concepts):
            base = list(stems[c_idx % len(stems)])
            # Introduce mild clade-structured divergence so Stage-1 UPGMA clusters cleanly
            if t_idx < n_taxa // 2 and base[0] == "p":
                base[0] = "f"
            if t_idx >= n_taxa // 2 and base[0] == "k":
                base[0] = "x"
            forms.append(
                InputForm(
                    form_id=f"f{fid}",
                    taxon_id=taxon.taxon_id,
                    concept_id=cid,
                    segments=tuple(base),
                    origin="attested",
                )
            )
            fid += 1
    return WordlistInput(
        dataset_id=dataset_id,
        taxa=taxa,
        concept_ids=concepts,
        forms=tuple(forms),
    )


# ---------------------------------------------------------------------------
# 1. LiteLLMProvider 3-state Observation & Byte-Identical Outbound Payloads
# ---------------------------------------------------------------------------


def _fake_completion_response(
    *,
    content: str | None = "Observed reflexes.",
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning_content: str | None = None,
    thinking_blocks: list[dict[str, Any]] | None = None,
    provider_specific_fields: dict[str, Any] | None = None,
    reasoning_tokens: int | None = None,
    prompt_tokens: int = 100,
    completion_tokens: int = 40,
    model: str = "test-model",
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    if reasoning_content is not None:
        msg["reasoning_content"] = reasoning_content
    if thinking_blocks is not None:
        msg["thinking_blocks"] = thinking_blocks
    if provider_specific_fields is not None:
        msg["provider_specific_fields"] = provider_specific_fields
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    return {
        "id": "resp-1",
        "model": model,
        "choices": [{"finish_reason": "stop", "message": msg}],
        "usage": usage,
    }


def test_litellm_provider_3state_observation_and_byte_identical_outbound_payloads() -> None:
    """Verify 3-state thinking metadata on EVERY turn AND byte-identical outbound payloads
    across OpenAI, Anthropic, Gemini, and local OpenAI-compatible presets."""
    tools = (
        LLMToolDefinition(
            name="read_working_board",
            description="Read board",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
        ),
    )
    base_messages = [
        LLMMessage(role=MessageRole.SYSTEM, content="You are a linguist."),
        LLMMessage(role=MessageRole.USER, content="Inspect L01 and L02."),
    ]

    # (a) Local OpenAI-compatible with reasoning_history=None (--reasoning-history drop)
    #     Text-only turn AND tool-call turn must BOTH capture visible thinking without
    #     ever leaking reasoning_content back into outbound payloads!
    captured_drop: list[dict[str, Any]] = []
    responses_drop = iter(
        [
            _fake_completion_response(
                content=None,
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_working_board", "arguments": "{}"},
                    }
                ],
                reasoning_content="Checking labial onset reflexes in L01 and L02.",
                reasoning_tokens=32,
                model="openai/google/gemma-4-26b-a4b",
            ),
            _fake_completion_response(
                content="Plain text synthesis turn.",
                tool_calls=[],
                reasoning_content="Text-only turn reasoning should still be observed.",
                reasoning_tokens=19,
                model="openai/google/gemma-4-26b-a4b",
            ),
        ]
    )

    def _cap_drop(**kwargs: Any) -> dict[str, Any]:
        captured_drop.append(kwargs)
        return next(responses_drop)

    prov_drop = LiteLLMProvider(
        "openai/google/gemma-4-26b-a4b",
        completion_kwargs={"api_base": "http://127.0.0.1:1234/v1", "temperature": 0.2},
        completion_fn=_cap_drop,
        reasoning_history=None,
    )
    r1 = prov_drop.complete(base_messages, tools)
    assert isinstance(r1.metadata, ProviderResponseMetadata)
    assert isinstance(r1.metadata, ObservedProviderResponseMetadata)
    assert r1.metadata.thinking_state == "visible"
    assert r1.metadata.thinking_text == "Checking labial onset reflexes in L01 and L02."
    assert r1.metadata.thinking_tokens == 32
    # Must NOT store into _reasoning when reasoning_history is None!
    assert prov_drop.export_reasoning_history() == {}

    # Turn 2: outbound payload MUST NOT contain reasoning_content when reasoning_history is None
    turn2_msgs = [
        *base_messages,
        r1.message,
        LLMMessage(
            role=MessageRole.TOOL,
            content='{"ok": true}',
            tool_call_id="call_1",
            name="read_working_board",
        ),
    ]
    r2 = prov_drop.complete(turn2_msgs, tools)
    assert r2.metadata.thinking_state == "visible"
    assert r2.metadata.thinking_text == "Text-only turn reasoning should still be observed."
    assert r2.metadata.thinking_tokens == 19
    assert all("reasoning_content" not in m for m in captured_drop[1]["messages"])

    # Verify JSON serialization & schema of ProviderResponseMetadata remain 100% unchanged!
    dumped_r1 = json.loads(r1.model_dump_json())
    assert "thinking_state" not in dumped_r1["metadata"]
    assert "thinking_text" not in dumped_r1["metadata"]
    assert "thinking_tokens" not in dumped_r1["metadata"]
    reloaded = ProviderResponse.model_validate_json(r1.model_dump_json())
    assert reloaded.metadata.model_id == "openai/google/gemma-4-26b-a4b"

    # (b) OpenAI GPT-5 opaque reasoning (reasoning_tokens > 0, no text) -> "opaque"
    #     AND byte-identical outbound payload comparison vs a zero-thinking turn
    captured_oai_1: list[dict[str, Any]] = []
    captured_oai_2: list[dict[str, Any]] = []
    prov_oai_opaque = LiteLLMProvider(
        "openai/gpt-5",
        completion_kwargs={"reasoning_effort": "high", "temperature": 1.0},
        completion_fn=lambda **kw: (
            captured_oai_1.append(kw)
            or _fake_completion_response(
                content="Done",
                tool_calls=[
                    {
                        "id": "call_oai_1",
                        "type": "function",
                        "function": {"name": "read_working_board", "arguments": "{}"},
                    }
                ],
                reasoning_tokens=412,
                model="gpt-5",
            )
        ),
    )
    prov_oai_none = LiteLLMProvider(
        "openai/gpt-5",
        completion_kwargs={"reasoning_effort": "high", "temperature": 1.0},
        completion_fn=lambda **kw: (
            captured_oai_2.append(kw)
            or _fake_completion_response(
                content="Done",
                tool_calls=[
                    {
                        "id": "call_oai_1",
                        "type": "function",
                        "function": {"name": "read_working_board", "arguments": "{}"},
                    }
                ],
                reasoning_tokens=0,
                model="gpt-5",
            )
        ),
    )
    ro1 = prov_oai_opaque.complete(base_messages, tools)
    rn1 = prov_oai_none.complete(base_messages, tools)
    assert ro1.metadata.thinking_state == "opaque"
    assert ro1.metadata.thinking_text is None
    assert ro1.metadata.thinking_tokens == 412
    assert rn1.metadata.thinking_state == "none"
    assert rn1.metadata.thinking_text is None
    assert rn1.metadata.thinking_tokens is None

    next_oai_msgs = [
        *base_messages,
        ro1.message,
        LLMMessage(
            role=MessageRole.TOOL,
            content='{"ok": true}',
            tool_call_id="call_oai_1",
            name="read_working_board",
        ),
    ]
    prov_oai_opaque.complete(next_oai_msgs, tools)
    prov_oai_none.complete(next_oai_msgs, tools)
    assert json.dumps(captured_oai_1[0], sort_keys=True) == json.dumps(
        captured_oai_2[0], sort_keys=True
    )
    assert json.dumps(captured_oai_1[1], sort_keys=True) == json.dumps(
        captured_oai_2[1], sort_keys=True
    )

    # (c) Anthropic thinking + redacted_thinking (visible & opaque) with exact payload parity
    captured_anth: list[dict[str, Any]] = []
    anth_responses = iter(
        [
            _fake_completion_response(
                content="Checking clade.",
                tool_calls=[
                    {
                        "id": "toolu_1",
                        "type": "function",
                        "function": {"name": "read_working_board", "arguments": "{}"},
                    }
                ],
                thinking_blocks=[
                    {"type": "thinking", "thinking": "Anthropic visible chain.", "signature": "sig_a"}
                ],
                reasoning_tokens=88,
                model="claude-sonnet-4-6",
            ),
            _fake_completion_response(
                content="Text-only redacted turn.",
                tool_calls=[],
                thinking_blocks=[{"type": "redacted_thinking", "data": "opaque_blob"}],
                reasoning_tokens=None,
                model="claude-sonnet-4-6",
            ),
        ]
    )
    prov_anth = LiteLLMProvider(
        "anthropic/claude-sonnet-4-6",
        completion_kwargs={"reasoning_effort": "medium"},
        completion_fn=lambda **kw: (captured_anth.append(kw) or next(anth_responses)),
    )
    ra1 = prov_anth.complete(base_messages, tools)
    assert ra1.metadata.thinking_state == "visible"
    assert ra1.metadata.thinking_text == "Anthropic visible chain."
    assert ra1.metadata.thinking_tokens == 88
    ra2 = prov_anth.complete(
        [
            *base_messages,
            ra1.message,
            LLMMessage(
                role=MessageRole.TOOL,
                content='{"ok": true}',
                tool_call_id="toolu_1",
                name="read_working_board",
            ),
        ],
        tools,
    )
    assert ra2.metadata.thinking_state == "opaque"
    assert ra2.metadata.thinking_text is None
    # Outbound Anthropic turn 2 replays the signed thinking block verbatim (untouched)
    assert captured_anth[1]["messages"][2]["thinking_blocks"] == [
        {"type": "thinking", "thinking": "Anthropic visible chain.", "signature": "sig_a"}
    ]

    # (d) Gemini thought_signature -> opaque (when no text) & exact thought_signature replay
    captured_gem: list[dict[str, Any]] = []
    gem_sig = "ZmFrZV9nZW1pbmlfc2ln"
    prov_gem = LiteLLMProvider(
        "gemini/gemini-2.5-pro",
        completion_fn=lambda **kw: (
            captured_gem.append(kw)
            or _fake_completion_response(
                content=None,
                tool_calls=[
                    {
                        "id": f"call_g1{THOUGHT_SIGNATURE_SEPARATOR}{gem_sig}",
                        "type": "function",
                        "function": {"name": "read_working_board", "arguments": "{}"},
                    }
                ],
                reasoning_tokens=None,
                model="gemini-2.5-pro",
            )
        ),
    )
    rg1 = prov_gem.complete(base_messages, tools)
    assert rg1.metadata.thinking_state == "opaque"
    assert rg1.metadata.thinking_text is None
    assert rg1.message.tool_calls[0].call_id == "call_g1"
    prov_gem.complete(
        [
            *base_messages,
            rg1.message,
            LLMMessage(
                role=MessageRole.TOOL,
                content='{"ok": true}',
                tool_call_id="call_g1",
                name="read_working_board",
            ),
        ],
        tools,
    )
    assert captured_gem[1]["messages"][2]["tool_calls"][0]["provider_specific_fields"] == {
        "thought_signature": gem_sig
    }

    # (e) Local with ReasoningHistory(keep) keeps exact outbound reasoning_content parity
    captured_keep: list[dict[str, Any]] = []
    prov_keep = LiteLLMProvider(
        "openai/google/gemma-4-26b-a4b",
        completion_kwargs={"api_base": "http://127.0.0.1:1234/v1"},
        completion_fn=lambda **kw: (
            captured_keep.append(kw)
            or _fake_completion_response(
                content=None,
                tool_calls=[
                    {
                        "id": "call_k1",
                        "type": "function",
                        "function": {"name": "read_working_board", "arguments": "{}"},
                    }
                ],
                reasoning_content="Keep me in history.",
                reasoning_tokens=15,
                model="openai/google/gemma-4-26b-a4b",
            )
        ),
        reasoning_history=ReasoningHistory(budget_tokens=4000, older_head_tokens=200),
    )
    rk1 = prov_keep.complete(base_messages, tools)
    assert rk1.metadata.thinking_state == "visible"
    prov_keep.complete(
        [
            *base_messages,
            rk1.message,
            LLMMessage(
                role=MessageRole.TOOL,
                content='{"ok": true}',
                tool_call_id="call_k1",
                name="read_working_board",
            ),
        ],
        tools,
    )
    assert captured_keep[1]["messages"][2]["reasoning_content"] == "Keep me in history."


# ---------------------------------------------------------------------------
# 2. UITraceWriter Safety (Non-Throwing, <= 32 KB Cap, Opt-In, rev=0 Flush)
# ---------------------------------------------------------------------------


def test_ui_trace_writer_cap_and_non_throwing(tmp_path: Path) -> None:
    huge_payload = {"rows": ["αβγ" * 100 for _ in range(300)]}
    capped, truncated, orig_bytes = cap_tool_result_payload(
        "read_lexicon_slice", huge_payload
    )
    assert truncated is True
    assert orig_bytes > MAX_READONLY_RESULT_BYTES
    assert len(json.dumps(capped, ensure_ascii=False).encode("utf-8")) <= MAX_READONLY_RESULT_BYTES
    assert capped["_truncated"] is True
    assert capped["_original_bytes"] == orig_bytes

    # Mutating tool payloads are preserved unclipped
    mut_res, mut_trunc, _ = cap_tool_result_payload("propose_clade", huge_payload)
    assert mut_trunc is False
    assert mut_res == huge_payload

    # Non-throwing when path is an existing directory (guaranteed OSError on open('a'))
    bad_path = tmp_path / "dir_as_file"
    bad_path.mkdir()
    writer = UITraceWriter(bad_path)
    # Must NEVER raise
    assert writer.write_model_turn(turn=1, rev=0, assistant_text="hello") is None
    assert (
        writer.write_tool_detail(
            turn=1,
            rev=0,
            call_id="c1",
            tool_name="read_working_board",
            ok=True,
            result={"ok": True},
        )
        is None
    )


def test_family_orchestrator_ui_trace_rev0_checkpoint_and_inbox_actions(
    tmp_path: Path,
) -> None:
    wl = _build_wordlist(n_taxa=4, n_concepts=10)
    ws = FamilyWorkspace(wl)
    inbox_path = tmp_path / "interventions_inbox.jsonl"
    trace_path = tmp_path / "ui_trace.jsonl"
    bus = WorkspaceEventBus(jsonl_path=tmp_path / "workspace_events.jsonl")
    queue = InterventionQueue(inbox_path=inbox_path, poll_interval_seconds=0.005)
    writer = UITraceWriter(trace_path)

    # Pre-queue focus_shift + 2 messages where 1 is edited and 1 is cancelled via inbox JSONL!
    inbox_records = [
        {"action": "focus_shift", "node_ids": ["L01", "L02"]},
        {
            "intervention_id": "ui_keep",
            "timestamp_utc": "2026-12-30T12:00:00Z",
            "source": "web_ui",
            "text": "Original text",
        },
        {
            "intervention_id": "ui_drop",
            "timestamp_utc": "2026-12-30T12:00:01Z",
            "source": "web_ui",
            "text": "Please ignore me",
        },
        {
            "action": "edit_pending",
            "intervention_id": "ui_keep",
            "text": "Edited linguist hint",
        },
        {"action": "cancel_pending", "intervention_id": "ui_drop"},
    ]
    inbox_path.write_text(
        "\n".join(json.dumps(r) for r in inbox_records) + "\n", encoding="utf-8"
    )

    flushed_revs: list[int] = []

    def _cp_cb(active: FamilySessionOrchestrator) -> None:
        flushed_revs.append(active.workspace.rev)

    class _TwoTurnProvider:
        def __init__(self) -> None:
            self.seen_messages: list[list[LLMMessage]] = []
            self.turn = 0

        def complete(
            self,
            messages: Any,
            tools: Any,
            *,
            tool_choice: str = "auto",
            max_tokens_override: int | None = None,
        ) -> ProviderResponse:
            self.seen_messages.append(list(messages))
            self.turn += 1
            if self.turn == 1:
                return ProviderResponse(
                    message=LLMMessage(
                        role=MessageRole.ASSISTANT,
                        content="Reading board.",
                        tool_calls=(
                            LLMToolCall(
                                call_id="c_board",
                                name="read_working_board",
                                arguments={},
                            ),
                        ),
                    ),
                    metadata=ObservedProviderResponseMetadata(
                        provider_id="fake",
                        model_id="fake-model",
                        finish_reason="tool_calls",
                        usage=ProviderUsage(
                            input_tokens=500, output_tokens=50, reasoning_output_tokens=25
                        ),
                        thinking_state="visible",
                        thinking_text="Step 1: inspect board.",
                        thinking_tokens=25,
                    ),
                )
            return ProviderResponse(
                message=LLMMessage(role=MessageRole.ASSISTANT, content="Done."),
                metadata=ObservedProviderResponseMetadata(
                    provider_id="fake",
                    model_id="fake-model",
                    finish_reason="stop",
                    usage=ProviderUsage(input_tokens=600, output_tokens=20),
                    thinking_state="none",
                ),
            )

    provider = _TwoTurnProvider()
    orch = FamilySessionOrchestrator(
        provider,
        ws,
        intervention_queue=queue,
        event_bus=bus,
        ui_trace_writer=writer,
        checkpoint_callback=_cp_cb,
        require_explicit_finalize=False,
        run_dir=tmp_path,
    )
    res = orch.run()

    # Initial rev=0 checkpoint was flushed at session start!
    assert 0 in flushed_revs
    # focus_shift applied cleanly (committed rev=1 set_board_focus without injecting USER message)
    assert ws.current_snapshot.active_focus_node_ids == ("L01", "L02")
    # Edited message delivered verbatim; cancelled message never delivered
    delivered_texts = [m.text for m in res.human_interventions_log]
    assert delivered_texts == ["Edited linguist hint"]
    assert all("Please ignore me" not in (m.content or "") for m in provider.seen_messages[0])
    # ui_trace.jsonl captured both model_turns and tool_detail
    trace_records = load_ui_trace_jsonl(trace_path)
    kinds = [r.kind for r in trace_records]
    assert kinds == ["model_turn", "tool_detail", "model_turn"]
    assert trace_records[0].thinking_state == "visible"
    assert trace_records[0].thinking_text == "Step 1: inspect board."
    assert trace_records[0].thinking_preview == "Step 1: inspect board."
    assert trace_records[1].tool_name == "read_working_board"
    assert trace_records[2].thinking_state == "none"


# ---------------------------------------------------------------------------
# 3. WorkspaceEvent(extra='forbid') & provider_retry Compat
# ---------------------------------------------------------------------------


def test_workspace_event_extra_forbid_and_provider_retry(tmp_path: Path) -> None:
    assert "provider_retry" in WORKSPACE_EVENT_KINDS
    bus = WorkspaceEventBus(jsonl_path=tmp_path / "workspace_events.jsonl")
    ev = WorkspaceEvent(
        event_id=1,
        timestamp_utc="2026-12-30T12:00:00Z",
        rev=0,
        kind="provider_retry",
        summary="Retry #1",
        payload_excerpt={"retry_index": 1},
    )
    stamped = bus.publish_scoped(ev, stage="stage2", subsession_id="s1")
    assert stamped.payload_excerpt["stage"] == "stage2"
    assert stamped.payload_excerpt["subsession_id"] == "s1"

    # Extra top-level keys remain strictly forbidden on WorkspaceEvent
    raw = json.loads(stamped.model_dump_json())
    assert "stage" not in raw
    assert "subsession_id" not in raw
    raw["stage"] = "stage2"
    with pytest.raises(Exception):
        WorkspaceEvent.model_validate(raw)

    reloaded = load_events_jsonl(tmp_path / "workspace_events.jsonl")
    assert len(reloaded) == 1
    assert reloaded[0].kind == "provider_retry"
    assert reloaded[0].payload_excerpt["subsession_id"] == "s1"


# ---------------------------------------------------------------------------
# 4. Hierarchical Scoped Events, UI Trace & Routed Parallel HITL
# ---------------------------------------------------------------------------


def test_routed_intervention_dispatcher_parallel_isolation_and_global_broadcast(
    tmp_path: Path,
) -> None:
    inbox = tmp_path / "interventions_inbox.jsonl"
    parent = InterventionQueue(inbox_path=inbox, poll_interval_seconds=0.005)
    dispatcher = RoutedInterventionDispatcher(parent)
    q1 = dispatcher.child_queue("s1")
    q2 = dispatcher.child_queue("s2")

    # Targeted steering & focus_shift must NOT leak across subsessions
    lines = [
        {"intervention_id": "m1", "text": "Steer s1 only", "subsession_id": "s1"},
        {"intervention_id": "m2", "text": "Steer s2 only", "subsession_id": "s2"},
        {"action": "focus_shift", "node_ids": ["L01", "L02"], "subsession_id": "s1"},
        {"action": "focus_shift", "node_ids": ["L05", "L06"], "subsession_id": "s2"},
        {"action": "edit_pending", "intervention_id": "m1", "text": "Steer s1 edited", "subsession_id": "s1"},
    ]
    inbox.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    d1 = q1.drain_now()
    d2 = q2.drain_now()
    assert [m.text for m in d1] == ["Steer s1 edited"]
    assert [m.text for m in d2] == ["Steer s2 only"]
    assert q1.consume_focus_shift() == ("L01", "L02")
    assert q2.consume_focus_shift() == ("L05", "L06")

    # Global pause & resume broadcast to ALL children
    with inbox.open("a", encoding="utf-8") as h:
        h.write(json.dumps({"action": "pause"}) + "\n")
    assert q1.is_paused is True
    assert q2.is_paused is True

    with inbox.open("a", encoding="utf-8") as h:
        h.write(json.dumps({"action": "resume"}) + "\n")
    assert q1.is_paused is False
    assert q2.is_paused is False

    # Concurrent ask_linguist prompts routed strictly by subsession_id
    prompt1 = AskLinguistPrompt(
        question_category="root_polarization_tie",
        rationale="Tie in s1 between *p and *f.",
        what_was_checked_already="Checked correspondences P1 and P2 in s1.",
        candidate_options=("*p", "*f"),
        question="Which onset for s1?",
    )
    prompt2 = AskLinguistPrompt(
        question_category="contact_history",
        rationale="Possible loan in s2.",
        what_was_checked_already="Checked loan stratum across s2.",
        candidate_options=("loan", "inherited"),
        question="Is s2 form a loan?",
    )
    results: dict[str, str] = {}

    def _wait(sub: str, q: InterventionQueue, p: AskLinguistPrompt) -> None:
        ans = q.wait_for_ask_linguist_answer(p, timeout_seconds=3.0)
        results[sub] = ans.text

    t1 = threading.Thread(target=_wait, args=("s1", q1, prompt1))
    t2 = threading.Thread(target=_wait, args=("s2", q2, prompt2))
    t1.start()
    t2.start()

    deadline = time.monotonic() + 2.0
    while len(dispatcher.pending_ask_subsessions()) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(dispatcher.pending_ask_subsessions()) == 2

    with inbox.open("a", encoding="utf-8") as h:
        h.write(
            json.dumps(
                {
                    "action": "ask_linguist_answer",
                    "subsession_id": "s2",
                    "text": "s2 is inherited",
                    "selected_option_index": 1,
                }
            )
            + "\n"
        )
        h.write(
            json.dumps(
                {
                    "action": "ask_linguist_answer",
                    "subsession_id": "s1",
                    "text": "s1 reconstructs *p",
                    "selected_option_index": 0,
                }
            )
            + "\n"
        )
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    assert results == {"s1": "s1 reconstructs *p", "s2": "s2 is inherited"}

    # Global stop broadcasts to ALL children
    with inbox.open("a", encoding="utf-8") as h:
        h.write(json.dumps({"action": "stop"}) + "\n")
    assert q1.stop_requested is True
    assert q2.stop_requested is True


def test_hierarchical_orchestrator_emits_scoped_events_and_ui_trace_parallel(
    tmp_path: Path,
) -> None:
    """Verify Stage 1, parallel Stage 2 (max_parallel_subsessions=2), and Stage 3
    all emit scoped WorkspaceEvents + ui_trace.jsonl records without duplicate event_ids."""
    wl = _build_wordlist(dataset_id="hier_ui_test", n_taxa=6, n_concepts=10)
    events_path = tmp_path / "workspace_events.jsonl"
    trace_path = tmp_path / "ui_trace.jsonl"
    inbox_path = tmp_path / "interventions_inbox.jsonl"

    bus = WorkspaceEventBus(jsonl_path=events_path)
    trace = UITraceWriter(trace_path)
    queue = InterventionQueue(inbox_path=inbox_path, poll_interval_seconds=0.005)

    class _QuickSubsessionProvider:
        def __init__(self, label: str) -> None:
            self.label = label
            self.calls = 0

        def complete(
            self,
            messages: Any,
            tools: Any,
            *,
            tool_choice: str = "auto",
            max_tokens_override: int | None = None,
        ) -> ProviderResponse:
            self.calls += 1
            if self.calls == 1:
                return ProviderResponse(
                    message=LLMMessage(
                        role=MessageRole.ASSISTANT,
                        content=f"Surveying {self.label}.",
                        tool_calls=(
                            LLMToolCall(
                                call_id=f"c_{self.label}_1",
                                name="read_working_board",
                                arguments={},
                            ),
                        ),
                    ),
                    metadata=ObservedProviderResponseMetadata(
                        provider_id="fake",
                        model_id="fake-hier",
                        finish_reason="tool_calls",
                        thinking_state="visible",
                        thinking_text=f"Thinking in {self.label}",
                        thinking_tokens=10,
                    ),
                )
            return ProviderResponse(
                message=LLMMessage(role=MessageRole.ASSISTANT, content=f"Done {self.label}."),
                metadata=ObservedProviderResponseMetadata(
                    provider_id="fake",
                    model_id="fake-hier",
                    finish_reason="stop",
                    thinking_state="none",
                ),
            )

    def _factory(stage: Any, sub_id: str, clade_id: str, sub_wl: Any) -> Any:
        return _QuickSubsessionProvider(f"{stage}:{sub_id}")

    orch = HierarchicalFamilyOrchestrator(
        _QuickSubsessionProvider("root"),
        wl,
        hierarchical_threshold=3,
        triage_mode="deterministic",
        provider_factory=_factory,
        max_parallel_subsessions=2,
        require_explicit_finalize=False,
        intervention_queue=queue,
        event_bus=bus,
        ui_trace_writer=trace,
        run_dir=tmp_path,
        run_id="hier-test-1",
    )
    res = orch.run()
    assert res.used_hierarchy is True

    events = load_events_jsonl(events_path)
    event_ids = [e.event_id for e in events]
    assert len(event_ids) == len(set(event_ids)), "event_ids must be strictly unique"
    assert event_ids == sorted(event_ids), "event_ids must be monotonic"

    stages_seen = {e.payload_excerpt.get("stage") for e in events}
    assert {"stage1", "stage2", "stage3"} <= stages_seen
    stage2_subs = {
        e.payload_excerpt.get("subsession_id")
        for e in events
        if e.payload_excerpt.get("stage") == "stage2"
    }
    assert len(stage2_subs) >= 1

    traces = load_ui_trace_jsonl(trace_path)
    trace_stages = {t.stage for t in traces}
    assert {"stage2", "stage3"} <= trace_stages
    assert all(t.trace_id >= 1 for t in traces)
    assert len({t.trace_id for t in traces}) == len(traces)


def test_intervention_queue_threadsafe_pending_helpers_and_cli_flags() -> None:
    from cognate_reconstruction.cli import _command_infer, _parser

    q = InterventionQueue()
    m1 = q.enqueue_text("First message", source="web_ui")
    m2 = q.enqueue_text("Second message", source="web_ui")
    assert [m.intervention_id for m in q.list_pending()] == [
        m1.intervention_id,
        m2.intervention_id,
    ]
    edited = q.edit_pending(m1.intervention_id, "Updated first", pause_after_delivery=True)
    assert edited is not None
    assert edited.text == "Updated first"
    assert edited.pause_after_delivery is True

    cancelled = q.cancel_pending(m2.intervention_id)
    assert cancelled is not None
    assert cancelled.intervention_id == m2.intervention_id
    assert [m.text for m in q.list_pending()] == ["Updated first"]

    drained = q.drain_now()
    assert [m.text for m in drained] == ["Updated first"]
    assert q.is_paused is True
    # Already drained -> edit_pending and cancel_pending return None
    assert q.edit_pending(m1.intervention_id, "Too late") is None
    assert q.cancel_pending(m1.intervention_id) is None

    parser = _parser()
    # --ui-trace defaults to False on infer
    inf_default = parser.parse_args(
        ["infer", "--input", "x.json", "--model", "openai/gpt-5", "--mode", "blind-workspace"]
    )
    assert inf_default.ui_trace is False
    inf_on = parser.parse_args(
        [
            "infer",
            "--input",
            "x.json",
            "--model",
            "openai/gpt-5",
            "--mode",
            "blind-workspace",
            "--ui-trace",
        ]
    )
    assert inf_on.ui_trace is True

    # --ui-trace under fixed-tree mode raises ValueError
    fixed_args = parser.parse_args(
        [
            "infer",
            "--input",
            "x.json",
            "--model",
            "openai/gpt-5",
            "--mode",
            "fixed-tree",
            "--ui-trace",
        ]
    )
    with pytest.raises(ValueError, match="--ui-trace"):
        _command_infer(fixed_args)

    # cognate-reconstruct ui subcommand defaults to loopback 127.0.0.1:8765
    ui_args = parser.parse_args(
        ["ui", "--runs-dir", "./r", "--run", "./r/a", "--datasets-dir", "./d", "--no-browser", "--dev"]
    )
    assert ui_args.host == "127.0.0.1"
    assert ui_args.port == 8765
    assert ui_args.run == ["./r/a"]
    assert ui_args.no_browser is True
    assert ui_args.dev is True

