"""Stage 1 Wave 1C audit regression tests for orchestrator, ReasoningHistory,
ReconstructionDiagnostics fallback taint, and AssemblyProvenanceSummary sliced spans.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.events import AgentEventKind
from cognate_reconstruction.agent.orchestrator import (
    AgentOrchestrator,
    MAX_PROMPT_CONCEPT_IDS,
    PREFIX_CACHE_GUARD_PROMPT_TOKENS,
    WATERMARK_COMPACTABLE_READ_ONLY_TOOLS,
    _MessageLog,
    _RunState,
    _ToolResultRecord,
)
from cognate_reconstruction.agent.providers import (
    LiteLLMProvider,
    ProviderError,
    ProviderTransientError,
)
from cognate_reconstruction.agent.providers.litellm_provider import ReasoningHistory
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.inventory_evidence import node_inventory
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassDefinition,
    PhonemeClassFileSpec,
)
from cognate_reconstruction.schemas.rules import AnchorPolicy
from cognate_reconstruction.schemas.traversal import (
    ReconstructionDiagnostics,
    ReconstructionStep,
)
from cognate_reconstruction.traversal import TreeTraverser
from cognate_reconstruction.traversal.reconstructor import RuleBasedReconstructor
from tests.workbench.test_evidence_contract import form, lex


def _simple_lexicon(
    variety_id: str,
    concepts: list[tuple[str, tuple[str, ...]]],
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
            )
            for cid, segs in concepts
        ),
    )


def _commit_msg(node_id: str = "PROTO", call_id: str = "cm-1") -> LLMMessage:
    return LLMMessage(
        role=MessageRole.ASSISTANT,
        tool_calls=(
            LLMToolCall(
                call_id=call_id,
                name="commit_reconstruction",
                arguments={
                    "node_id": node_id,
                    "rules": [],
                    "anomalies": [],
                    "summary": "Identity reconstruction.",
                },
            ),
        ),
    )


def _extract_turn1_payload(user_content: str) -> dict[str, Any]:
    _, _, json_part = user_content.partition("\n\n")
    return json.loads(json_part)


class _PromptCaptureProvider:
    model = "scripted/prompt-capture"

    def __init__(self, node_id: str = "PROTO") -> None:
        self.node_id = node_id
        self.prompts: list[str] = []

    def complete(self, messages, tools, **kwargs):
        self.prompts.append(messages[1].content or "")
        return ProviderResponse(message=_commit_msg(self.node_id))


class _EventCollector:
    def __init__(self) -> None:
        self.events: list = []

    def emit(self, event) -> None:
        self.events.append(event)


# ---------------------------------------------------------------------------
# 1. (1A #3) --phoneme-class-mode model visibility in Turn-1 prompt
# ---------------------------------------------------------------------------


def test_phoneme_class_mode_surfaced_in_model_and_file_modes_and_omitted_in_off() -> None:
    lex_a = _simple_lexicon("A", [("water", ("p", "a")), ("fire", ("t", "a"))])
    lex_b = _simple_lexicon("B", [("water", ("f", "a")), ("fire", ("t", "a"))])

    # mode="off": omits phoneme_class_mode and phoneme_classes
    ctx_off = AgentContext(
        node_id="PROTO",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        phoneme_class_mode="off",
    )
    prov_off = _PromptCaptureProvider()
    AgentOrchestrator(prov_off, instructions="Commit.").run(ctx_off)
    payload_off = _extract_turn1_payload(prov_off.prompts[0])
    assert "phoneme_class_mode" not in payload_off
    assert "phoneme_classes" not in payload_off

    # mode="model": explicitly surfaces "phoneme_class_mode": "model"
    ctx_model = AgentContext(
        node_id="PROTO",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        phoneme_class_mode="model",
    )
    prov_model = _PromptCaptureProvider()
    AgentOrchestrator(prov_model, instructions="Commit.").run(ctx_model)
    payload_model = _extract_turn1_payload(prov_model.prompts[0])
    assert payload_model["phoneme_class_mode"] == "model"
    assert "phoneme_classes" not in payload_model
    # Only phoneme_class_mode distinguishes Turn-1 payload between off and model
    assert {k: v for k, v in payload_model.items() if k != "phoneme_class_mode"} == payload_off

    # mode="file": surfaces both phoneme_class_mode="file" and phoneme_classes
    file_spec = PhonemeClassFileSpec(
        classes=(PhonemeClassDefinition(class_id="STOPS", members=("p", "t")),)
    )
    ctx_file = AgentContext(
        node_id="PROTO",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        phoneme_class_mode="file",
        file_phoneme_classes=file_spec,
    )
    prov_file = _PromptCaptureProvider()
    AgentOrchestrator(prov_file, instructions="Commit.").run(ctx_file)
    payload_file = _extract_turn1_payload(prov_file.prompts[0])
    assert payload_file["phoneme_class_mode"] == "file"
    assert [c["class_id"] for c in payload_file["phoneme_classes"]] == ["STOPS"]


# ---------------------------------------------------------------------------
# 2. (1A #6) AnchorPolicy.IGNORE zero-leak in Turn-1 prompt
# ---------------------------------------------------------------------------


def test_anchor_policy_ignore_leaks_zero_anchors_into_turn1_prompt() -> None:
    lex_a = _simple_lexicon("A", [("water", ("p", "a"))])
    lex_b = _simple_lexicon("B", [("water", ("f", "a"))])
    secret_anchor = LexicalForm(
        form_id="anchor:secret_water",
        variety_id="PROTO",
        concept_id="water",
        segments=("q", "x", "z"),
    )

    # Under IGNORE: zero anchors in prompt JSON and NODE_START anchor_count == 0
    ctx_ignore = AgentContext(
        node_id="PROTO",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        anchors=(secret_anchor,),
        anchor_policy=AnchorPolicy.IGNORE,
    )
    prov_ignore = _PromptCaptureProvider()
    sink_ignore = _EventCollector()
    AgentOrchestrator(
        prov_ignore, instructions="Commit.", event_sink=sink_ignore
    ).run(ctx_ignore)
    raw_prompt = prov_ignore.prompts[0]
    payload_ignore = _extract_turn1_payload(raw_prompt)
    assert payload_ignore["anchor_policy"] == "ignore"
    assert payload_ignore["anchors"] == []
    assert "secret_water" not in raw_prompt
    assert '"q"' not in raw_prompt
    node_start = next(
        e for e in sink_ignore.events if e.kind is AgentEventKind.NODE_START
    )
    assert node_start.details["anchor_count"] == 0

    # Under ADVISORY: anchor is present
    ctx_adv = AgentContext(
        node_id="PROTO",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        anchors=(secret_anchor,),
        anchor_policy=AnchorPolicy.ADVISORY,
    )
    prov_adv = _PromptCaptureProvider()
    AgentOrchestrator(prov_adv, instructions="Commit.").run(ctx_adv)
    payload_adv = _extract_turn1_payload(prov_adv.prompts[0])
    assert len(payload_adv["anchors"]) == 1
    assert payload_adv["anchors"][0]["form_id"] == "anchor:secret_water"


# ---------------------------------------------------------------------------
# 3. (1B #2) >100 concept omission & 4 previously immune read-only tools
# ---------------------------------------------------------------------------


def test_turn1_payload_omits_concept_ids_strictly_above_100() -> None:
    assert MAX_PROMPT_CONCEPT_IDS == 100

    # Exactly 100 concepts -> full lists preserved, omission flags absent
    concepts_100 = [(f"c{i:03d}", ("p", "a")) for i in range(100)]
    ctx_100 = AgentContext(
        node_id="PROTO",
        child_lexicons=(
            _simple_lexicon("A", concepts_100),
            _simple_lexicon("B", concepts_100),
        ),
        aligner=LingPyAligner(),
    )
    prov_100 = _PromptCaptureProvider()
    AgentOrchestrator(prov_100, instructions="Commit.").run(ctx_100)
    payload_100 = _extract_turn1_payload(prov_100.prompts[0])
    holdout_100 = payload_100["concept_holdout"]
    assert (
        len(holdout_100["development_concept_ids"])
        + len(holdout_100["held_out_concept_ids"])
        == 100
    )
    assert "concept_ids_omitted" not in payload_100
    assert "concept_ids_note" not in payload_100

    # 101 concepts -> omitted with note pointing to list_concepts
    concepts_101 = [(f"c{i:03d}", ("p", "a")) for i in range(101)]
    ctx_101 = AgentContext(
        node_id="PROTO",
        child_lexicons=(
            _simple_lexicon("A", concepts_101),
            _simple_lexicon("B", concepts_101),
        ),
        aligner=LingPyAligner(),
    )
    prov_101 = _PromptCaptureProvider()
    AgentOrchestrator(prov_101, instructions="Commit.").run(ctx_101)
    payload_101 = _extract_turn1_payload(prov_101.prompts[0])
    holdout_101 = payload_101["concept_holdout"]
    assert holdout_101["development_concept_ids"] == []
    assert holdout_101["held_out_concept_ids"] == []
    assert payload_101["concept_ids_omitted"] is True
    assert "list_concepts" in payload_101["concept_ids_note"]
    assert "101" in payload_101["concept_ids_note"]


@pytest.mark.parametrize(
    ("tool_name", "arguments", "payload_builder"),
    [
        (
            "polarize",
            {"child_ids": ["A", "B"], "correspondence": ["p", "f"]},
            lambda i: {
                "reading": "recurrence",
                "set_id": f"csp-{i}",
                "child_ids": ["A", "B"],
                "correspondence": ["p", "f"],
                "columns_matched": 5,
                "matched_concept_count": 5,
                "witness_count": 10,
                "nodes": [{"node_id": f"out{j}", "pad": "x" * 2000} for j in range(5)],
            },
        ),
        (
            "get_node_reconstruction",
            {"node_id": "CHILD"},
            lambda i: {
                "inventory": {
                    "node_id": f"CHILD_{i}",
                    "sets": [{"reflexes": ["p", "p"], "pad": "y" * 2000} for _ in range(5)],
                    "identity_reconstruction": False,
                },
                "provenance": "prior_node_hypothesis",
            },
        ),
        (
            "list_concepts",
            {"scope": "active_children", "offset": 0, "limit": 50},
            lambda i: {
                "concepts": [
                    {"concept": {"concept_id": f"c{i}_{j}", "gloss": "g" * 400}, "form_count": 2, "node_ids": ["A", "B"]}
                    for j in range(15)
                ],
                "next_offset": 50,
            },
        ),
        (
            "list_available_nodes",
            {"relations": ["outgroup"]},
            lambda i: {
                "nodes": [
                    {"node_id": f"out_{i}_{j}", "descendant_leaf_ids": [f"leaf_{k}" for k in range(40)]}
                    for j in range(20)
                ]
            },
        ),
    ],
)
def test_watermark_compaction_covers_all_four_previously_immune_read_only_tools(
    tool_name: str,
    arguments: dict[str, Any],
    payload_builder,
) -> None:
    assert tool_name in WATERMARK_COMPACTABLE_READ_ONLY_TOOLS

    ctx = AgentContext(
        node_id="PROTO",
        child_lexicons=(
            _simple_lexicon("A", [("water", ("p", "a"))]),
            _simple_lexicon("B", [("water", ("f", "a"))]),
        ),
        aligner=LingPyAligner(),
    )
    orch = AgentOrchestrator(
        _PromptCaptureProvider(),
        compaction_watermark_tokens=1000,
    )
    messages = _MessageLog()
    messages.append(LLMMessage(role=MessageRole.SYSTEM, content="sys"))
    messages.append(LLMMessage(role=MessageRole.USER, content="usr"))

    state = _RunState(started_at=datetime.now(UTC), started_monotonic=0.0)
    state.latest_prompt_tokens = 2000

    indices = []
    for i in range(3):
        call_id = f"{tool_name}-{i}"
        call_args = {**arguments, **({"offset": i * 50} if tool_name == "list_concepts" else {})}
        messages.append(
            LLMMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=(LLMToolCall(call_id=call_id, name=tool_name, arguments=call_args),),
            )
        )
        idx = messages.append(
            LLMMessage(
                role=MessageRole.TOOL,
                content=json.dumps({"ok": True, "result": payload_builder(i)}),
                name=tool_name,
                tool_call_id=call_id,
            )
        )
        indices.append(idx)
        state.live_tool_results.append(
            _ToolResultRecord(index=idx, call_id=call_id, name=tool_name, arguments=call_args)
        )

    compacted = orch._compact_watermark_read_only(ctx, state, messages)
    assert compacted == 1
    assert state.compacted_read_only_results == 1

    # Oldest page compacted with structured summary; 2 newest stay live; audit untouched
    stub = json.loads(messages.prompt[indices[0]].content or "")
    assert stub["compacted"] is True
    assert stub["tool"] == tool_name
    assert isinstance(stub["summary"], dict)
    assert len((messages.prompt[indices[0]].content or "").encode("utf-8")) < 1024

    for live_idx in indices[1:]:
        assert "compacted" not in json.loads(messages.prompt[live_idx].content or "")
    assert "compacted" not in json.loads(messages.audit[indices[0]].content or "")


# ---------------------------------------------------------------------------
# 4. (1A #14) HTTP-400 tool_choice="required" fallback under LiteLLMProvider
# ---------------------------------------------------------------------------


class _FakeHTTPStatusError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def _litellm_truncated_dict() -> dict[str, Any]:
    return {
        "id": "resp-trunc",
        "model": "openai/test",
        "choices": [
            {
                "finish_reason": "length",
                "message": {"role": "assistant", "content": "Thinking at length..."},
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 128, "total_tokens": 148},
        "_hidden_params": {"response_cost": 0.001},
    }


def _litellm_commit_dict() -> dict[str, Any]:
    return {
        "id": "resp-commit",
        "model": "openai/test",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "cm-1",
                            "type": "function",
                            "function": {
                                "name": "commit_reconstruction",
                                "arguments": json.dumps(
                                    {
                                        "node_id": "PROTO",
                                        "rules": [],
                                        "anomalies": [],
                                        "summary": "Identity.",
                                    }
                                ),
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
        "_hidden_params": {"response_cost": 0.001},
    }


@pytest.mark.parametrize(
    ("status_code", "code"),
    [
        (400, None),
        (400, "invalid_argument"),
        (422, None),
    ],
)
def test_litellm_http_400_required_tool_choice_falls_back_to_auto(
    status_code: int, code: str | None
) -> None:
    seen_choices: list[str] = []
    auto_turn = 0

    def fake_completion(**kwargs):
        nonlocal auto_turn
        choice = kwargs["tool_choice"]
        seen_choices.append(choice)
        if choice == "required":
            raise _FakeHTTPStatusError(
                "tool_choice=required unsupported",
                status_code=status_code,
                code=code,
            )
        auto_turn += 1
        if auto_turn <= 2:
            # First two auto responses truncate; second truncation must NOT re-ask required
            return _litellm_truncated_dict()
        return _litellm_commit_dict()

    provider = LiteLLMProvider("openai/test", completion_fn=fake_completion)
    sink = _EventCollector()
    ctx = AgentContext(
        node_id="PROTO",
        child_lexicons=(
            _simple_lexicon("A", [("water", ("p", "a"))]),
            _simple_lexicon("B", [("water", ("f", "a"))]),
        ),
        aligner=LingPyAligner(),
    )
    result = AgentOrchestrator(
        provider,
        instructions="Commit.",
        max_truncated_responses=3,
        event_sink=sink,
    ).run(ctx)

    assert result.trajectory.completed
    # Turn 1 auto (trunc) -> Turn 2 required (400 rejected!) -> fallback auto (trunc) -> Turn 3 auto (commit, never asks required again)
    assert seen_choices == ["auto", "required", "auto", "auto"]
    rejected = [
        e
        for e in sink.events
        if e.kind is AgentEventKind.TRUNCATION_RECOVERY
        and e.details.get("action") == "forced_tool_choice_rejected"
    ]
    assert len(rejected) == 1
    assert rejected[0].details["error_type"] == "ProviderError"


@pytest.mark.parametrize(
    ("exc", "expected_cls"),
    [
        (_FakeHTTPStatusError("bad key", status_code=401, code="invalid_api_key"), ProviderError),
        (_FakeHTTPStatusError("forbidden", status_code=403, code="permission_denied"), ProviderError),
        (_FakeHTTPStatusError("service unavailable", status_code=503), ProviderTransientError),
        (TimeoutError("client timeout"), ProviderError),
    ],
)
def test_auth_transient_and_timeout_errors_on_required_still_propagate(
    exc: Exception, expected_cls: type[Exception]
) -> None:
    seen_choices: list[str] = []

    def fake_completion(**kwargs):
        choice = kwargs["tool_choice"]
        seen_choices.append(choice)
        if choice == "required":
            raise exc
        return _litellm_truncated_dict()

    provider = LiteLLMProvider("openai/test", completion_fn=fake_completion)
    ctx = AgentContext(
        node_id="PROTO",
        child_lexicons=(
            _simple_lexicon("A", [("water", ("p", "a"))]),
            _simple_lexicon("B", [("water", ("f", "a"))]),
        ),
        aligner=LingPyAligner(),
    )
    with pytest.raises(expected_cls):
        AgentOrchestrator(
            provider,
            instructions="Commit.",
            max_retries=0,
            retry_backoff_seconds=0,
            sleep_fn=lambda _: None,
        ).run(ctx)
    assert seen_choices == ["auto", "required"]


# ---------------------------------------------------------------------------
# 5. (1A #14) repeat_guard restores context.latest_model_phoneme_classes
# ---------------------------------------------------------------------------


def test_repeat_guard_restores_latest_model_phoneme_classes() -> None:
    concepts = [
        ("c_p", ("a", "p", "⁵⁵")),
        ("c_t", ("a", "t", "⁵⁵")),
        ("c_k", ("a", "k", "⁵⁵")),
        ("c_m", ("a", "m", "⁵⁵")),
        ("c_n", ("a", "n", "⁵⁵")),
        ("c_s", ("a", "s", "⁵⁵")),
    ]
    lex_a = lex(
        "A",
        *(form("A", segs, (("core", (0, 1, 2)),), concept=cid) for cid, segs in concepts),
    )
    lex_b = lex(
        "B",
        *(form("B", segs, (("core", (0, 1, 2)),), concept=cid) for cid, segs in concepts),
    )
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        phoneme_class_mode="model",
    )

    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    a_pat = next(p for p in inv.recurrence_patterns if p.segments == ("a", "a"))
    base_claim = [
        {
            "pattern_id": a_pat.set_id,
            "member_set_ids": list(a_pat.member_set_ids),
            "proto_segment": "a",
            "confidence": 0.95,
            "rationale": "identity vowel",
        }
    ]
    preview1_args = {
        "phoneme_classes": [{"class_id": "CLASS_ONE", "members": ["p", "t"]}],
        "choices": [],
        "shared_claims": base_claim,
        "residue_policy": "retain_from_witness",
        "residue_witness_child_id": "A",
        "detail": "full",
    }
    preview2_args = {
        "phoneme_classes": [{"class_id": "CLASS_TWO", "members": ["a"]}],
        "choices": [],
        "shared_claims": base_claim,
        "residue_policy": "retain_from_witness",
        "residue_witness_child_id": "B",
        "detail": "full",
    }
    observed_classes_per_turn: list[tuple[str, ...]] = []

    class _RepeatGuardProvider:
        model = "scripted/repeat-guard"

        def __init__(self) -> None:
            self.step = 0

        def complete(self, messages, tools, **kwargs):
            self.step += 1
            observed_classes_per_turn.append(
                tuple(c.class_id for c in ctx.latest_model_phoneme_classes)
            )
            if self.step == 1:
                call = LLMToolCall(call_id="pv-1", name="test_proto_assembly", arguments=preview1_args)
            elif self.step == 2:
                call = LLMToolCall(call_id="pv-2", name="test_proto_assembly", arguments=preview2_args)
            elif self.step == 3:
                # Re-issue preview1_args after pv-1 was compacted above watermark -> hits repeat_guard
                call = LLMToolCall(call_id="pv-3", name="test_proto_assembly", arguments=preview1_args)
            else:
                return ProviderResponse(message=_commit_msg("P", call_id="cm-4"))
            return ProviderResponse(
                message=LLMMessage(role=MessageRole.ASSISTANT, tool_calls=(call,)),
                metadata=ProviderResponseMetadata(
                    usage=ProviderUsage(input_tokens=5000, output_tokens=50, total_tokens=5050)
                ),
            )

    orch = AgentOrchestrator(
        _RepeatGuardProvider(),
        registry=default_tool_registry(inventory_protocol="stored-hypothesis"),
        instructions="Commit.",
        compaction_watermark_tokens=100,
    )
    run_result = orch.run(ctx)

    # Before turn 1: ()
    # After turn 1 (pv-1): ("CLASS_ONE",)
    # After turn 2 (pv-2, pv-1 compacted): ("CLASS_TWO",)
    # After turn 3 (pv-3 hits repeat_guard for pv-1): restored to ("CLASS_ONE",)!
    assert observed_classes_per_turn == [
        (),
        ("CLASS_ONE",),
        ("CLASS_TWO",),
        ("CLASS_ONE",),
    ]
    assert orch.compaction_summary()["repeat_guard_hits"] == 1
    pv3_msg = next(
        m for m in run_result.trajectory.messages if m.tool_call_id == "pv-3"
    )
    assert json.loads(pv3_msg.content or "")["result"]["repeat_guard"] is True


# ---------------------------------------------------------------------------
# 6. (1A #14) ReasoningHistory budget preservation & no spurious ellipsis
# ---------------------------------------------------------------------------


def _rh_response(call_id: str, reasoning: str, reasoning_tokens: int) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                    "reasoning_content": reasoning,
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": reasoning_tokens + 5,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


def test_reasoning_history_keeps_usable_budget_for_newest_step_and_omits_ellipsis_when_untruncated() -> None:
    requests: list[list[dict[str, Any]]] = []
    # Step 1 (older, short): 3 tokens ("short text", 10 chars) — fits within older_head_tokens=5!
    # Step 2 (newest, huge): 100 tokens ("x" * 400) — exceeds budget_tokens=60!
    # Step 3: triggers payload build inspecting Steps 1 & 2.
    responses = [
        _rh_response("c1", "short text", 3),
        _rh_response("c2", "x" * 400, 100),
        _rh_response("c3", "done", 1),
    ]

    def fake(**kwargs):
        requests.append(kwargs["messages"])
        return responses.pop(0)

    provider = LiteLLMProvider(
        "openai/m",
        completion_fn=fake,
        reasoning_history=ReasoningHistory(budget_tokens=60, older_head_tokens=5),
    )
    messages = [
        LLMMessage(role=MessageRole.SYSTEM, content="s"),
        LLMMessage(role=MessageRole.USER, content="u"),
    ]
    for _ in range(3):
        reply = provider.complete(messages, ())
        messages.append(reply.message)
        for call in reply.message.tool_calls:
            messages.append(
                LLMMessage(
                    role=MessageRole.TOOL,
                    content="{}",
                    tool_call_id=call.call_id,
                    name=call.name,
                )
            )

    sent = [
        m.get("reasoning_content")
        for m in requests[-1]
        if m["role"] == "assistant"
    ]
    # c1 (older, 3 tokens <= older_head_tokens=5): UNTRUNCATED -> NO " …"!
    # c2 (newest, 100 tokens > budget_tokens=60): keeps 60 tokens' worth (240 chars), NOT 5 tokens (20 chars)!
    assert sent[0] == "short text"
    assert sent[1] == "x" * 240 + " …"


# ---------------------------------------------------------------------------
# 7. (1A #14) Micro-candidate peeling extra_invalidated off-by-one
# ---------------------------------------------------------------------------


def test_micro_candidate_peeling_does_not_count_next_candidate_bytes() -> None:
    ctx = AgentContext(
        node_id="PROTO",
        child_lexicons=(
            _simple_lexicon("A", [("water", ("p", "a"))]),
            _simple_lexicon("B", [("water", ("f", "a"))]),
        ),
        aligner=LingPyAligner(),
    )
    orch = AgentOrchestrator(
        _PromptCaptureProvider(),
        compaction_watermark_tokens=100_000,
    )
    messages = _MessageLog()
    messages.append(LLMMessage(role=MessageRole.SYSTEM, content="sys"))
    messages.append(LLMMessage(role=MessageRole.USER, content="usr"))

    # Candidate 0 (micro-candidate, ~2.5 KB saved < 4096 B)
    args0 = {"scope": "active_children", "offset": 0, "limit": 10}
    messages.append(
        LLMMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=(LLMToolCall(call_id="lc-0", name="list_concepts", arguments=args0),),
        )
    )
    idx0 = messages.append(
        LLMMessage(
            role=MessageRole.TOOL,
            content=json.dumps({"ok": True, "result": {"concepts": [{"pad": "a" * 2800}], "next_offset": 10}}),
            name="list_concepts",
            tool_call_id="lc-0",
        )
    )

    # Tiny assistant message between candidate 0 and candidate 1 (well below 16x * 2.5 KB)
    args1 = {"scope": "active_children", "offset": 10, "limit": 10}
    messages.append(
        LLMMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=(LLMToolCall(call_id="lc-1", name="list_concepts", arguments=args1),),
        )
    )
    # Candidate 1 (huge 60 KB payload that WILL be compacted anyway; old off-by-one counted this!)
    idx1 = messages.append(
        LLMMessage(
            role=MessageRole.TOOL,
            content=json.dumps({"ok": True, "result": {"concepts": [{"pad": "b" * 60_000}], "next_offset": 20}}),
            name="list_concepts",
            tool_call_id="lc-1",
        )
    )

    # Two newest pages kept live
    live_records = [
        _ToolResultRecord(index=idx0, call_id="lc-0", name="list_concepts", arguments=args0),
        _ToolResultRecord(index=idx1, call_id="lc-1", name="list_concepts", arguments=args1),
    ]
    for i in (2, 3):
        a_i = {"scope": "active_children", "offset": i * 10, "limit": 10}
        messages.append(
            LLMMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=(LLMToolCall(call_id=f"lc-{i}", name="list_concepts", arguments=a_i),),
            )
        )
        idx_i = messages.append(
            LLMMessage(
                role=MessageRole.TOOL,
                content=json.dumps({"ok": True, "result": {"concepts": [{"pad": "c" * 100}], "next_offset": None}}),
                name="list_concepts",
                tool_call_id=f"lc-{i}",
            )
        )
        live_records.append(
            _ToolResultRecord(index=idx_i, call_id=f"lc-{i}", name="list_concepts", arguments=a_i)
        )

    state = _RunState(started_at=datetime.now(UTC), started_monotonic=0.0)
    state.latest_prompt_tokens = PREFIX_CACHE_GUARD_PROMPT_TOKENS + 10_000
    state.live_tool_results.extend(live_records)

    orch._compact_above_watermark(ctx, state, messages)

    # Both candidate 0 and candidate 1 must be compacted (candidate 0 NOT wrongly peeled!)
    assert json.loads(messages.prompt[idx0].content or "")["compacted"] is True
    assert json.loads(messages.prompt[idx1].content or "")["compacted"] is True
    assert state.compacted_read_only_results == 2


# ---------------------------------------------------------------------------
# 8. (1B #6) ReconstructionDiagnostics.fallback_tainted & descendants via TreeTraverser
# ---------------------------------------------------------------------------


def test_traverser_persists_fallback_tainted_fields_and_omits_defaults_in_json() -> None:
    dataset = ingest_payload(
        WorkbenchPayload(
            lexicons=(
                _simple_lexicon("A", [("water", ("p", "a"))]),
                _simple_lexicon("B", [("water", ("p", "a"))]),
                _simple_lexicon("C", [("water", ("p", "a"))]),
            ),
            newick="((A,B)CHILD,C)ROOT;",
        )
    )
    base = RuleBasedReconstructor(beam_width=2)

    class _FailingChildReconstructor:
        def reconstruct(self, parent_node_id, child_beams, **kwargs) -> ReconstructionStep:
            step = base.reconstruct(parent_node_id, child_beams, **kwargs)
            if parent_node_id == "CHILD":
                return step.model_copy(
                    update={
                        "diagnostics": step.diagnostics.model_copy(
                            update={"failure_fallback": True}
                        )
                    }
                )
            return step

    traverser = TreeTraverser(beam_width=2, reconstructor=_FailingChildReconstructor())
    snapshot = traverser.traverse(dataset)
    steps_by_node = {step.parent_node_id: step for step in snapshot.steps}

    child_diag = steps_by_node["CHILD"].diagnostics
    assert child_diag.failure_fallback is True
    assert child_diag.fallback_tainted is True
    assert child_diag.fallback_tainted_descendants == ()

    root_diag = steps_by_node["ROOT"].diagnostics
    assert root_diag.failure_fallback is False
    assert root_diag.fallback_tainted is True
    assert root_diag.fallback_tainted_descendants == ("CHILD",)

    # JSON round-trip preserves taint fields when populated
    raw_root_json = root_diag.model_dump_json()
    dumped_root = json.loads(raw_root_json)
    assert dumped_root["fallback_tainted"] is True
    assert dumped_root["fallback_tainted_descendants"] == ["CHILD"]
    reloaded = ReconstructionDiagnostics.model_validate_json(raw_root_json)
    assert reloaded.fallback_tainted is True
    assert reloaded.fallback_tainted_descendants == ("CHILD",)

    # Clean run omits both fields from JSON to preserve legacy digests
    clean_snapshot = TreeTraverser(beam_width=2).traverse(dataset)
    for step in clean_snapshot.steps:
        assert step.diagnostics.fallback_tainted is False
        assert step.diagnostics.fallback_tainted_descendants == ()
        dumped_clean = json.loads(step.diagnostics.model_dump_json())
        assert "fallback_tainted" not in dumped_clean
        assert "fallback_tainted_descendants" not in dumped_clean


# ---------------------------------------------------------------------------
# 9. (Branch 3) sliced_peripheral_spans wired onto AssemblyProvenanceSummary
# ---------------------------------------------------------------------------


def test_sliced_peripheral_spans_exposed_on_assembly_provenance_summary() -> None:
    # Child A has peripheral prefix "ʔ o +" attached to shared core "l u ŋ a"
    lex_a = lex(
        "A",
        form(
            "A",
            ("ʔ", "o", "+", "l", "u", "ŋ", "a"),
            (("pfx", (0, 1)), ("boundary", (2,)), ("stem", (3, 4, 5, 6))),
            concept="1741",
        ),
    )
    lex_b = lex(
        "B",
        form(
            "B",
            ("l", "u", "ŋ", "a"),
            (("stem", (0, 1, 2, 3)),),
            concept="1741",
        ),
    )
    ctx = AgentContext(
        node_id="PROTO",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"assembly_provenance"}),
    )
    registry = default_tool_registry(inventory_protocol="stored-hypothesis")
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)

    # Case 1: No commitment slices the peripheral span -> sliced_peripheral_spans omitted from JSON
    res_unsliced = registry.execute(
        LLMToolCall(
            call_id="pv-unsliced",
            name="test_proto_assembly",
            arguments={
                "choices": [],
                "shared_claims": [],
                "residue_policy": "retain_from_witness",
                "residue_witness_child_id": "A",
            },
        ),
        ctx,
    )
    assert res_unsliced.ok and res_unsliced.result is not None
    prov_unsliced = res_unsliced.result["assembly_provenance"]
    assert "sliced_peripheral_spans" not in prov_unsliced

    # Case 2: Commit ("ʔ", None) -> *ʔ, slicing the peripheral span "ʔ o +"
    glottal_set = next(s for s in inv.sets if s.segments == ("ʔ", None))
    res_sliced = registry.execute(
        LLMToolCall(
            call_id="pv-sliced",
            name="test_proto_assembly",
            arguments={
                "choices": [
                    {
                        "set_id": glottal_set.set_id,
                        "proto_segment": "ʔ",
                        "confidence": 0.9,
                        "rationale": "deliberate test commitment slicing prefix",
                        "directionality_rationale": "loss in B",
                    }
                ],
                "shared_claims": [],
                "residue_policy": "retain_from_witness",
                "residue_witness_child_id": "A",
            },
        ),
        ctx,
    )
    assert res_sliced.ok and res_sliced.result is not None
    prov_sliced = res_sliced.result["assembly_provenance"]
    assert "sliced_peripheral_spans" in prov_sliced
    sliced = prov_sliced["sliced_peripheral_spans"]
    assert len(sliced) == 1
    assert sliced[0]["concept_id"] == "1741"
    assert sliced[0]["position"] == "prefix"
    assert sliced[0]["witness_child_id"] == "A"
    assert sliced[0]["committed_set_ids"] == [glottal_set.set_id]
    assert sliced[0]["committed_column_indices"] == [0]
    assert sliced[0]["segments"] == ["ʔ", "o", "+"]
