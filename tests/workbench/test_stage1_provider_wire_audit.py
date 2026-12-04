"""Stage 1 Wave 1A provider wire-schema and truncated tool-call audit tests."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.events import AgentEventKind
from cognate_reconstruction.agent.orchestrator import (
    AgentOrchestrator,
    ProtocolStallError,
)
from cognate_reconstruction.agent.providers import LiteLLMProvider
from cognate_reconstruction.agent.providers.litellm_provider import (
    convert_anyof_null_to_nullable,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolDefinition,
    MessageRole,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm


def _find_null_type_paths(node: object, path: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(node, dict):
        node_type = node.get("type")
        if isinstance(node_type, str) and node_type.lower() == "null":
            hits.append(path or "<root>")
        elif isinstance(node_type, list) and any(
            isinstance(item, str) and item.lower() == "null" for item in node_type
        ):
            hits.append(path or "<root>")
        for key, value in node.items():
            hits.extend(_find_null_type_paths(value, f"{path}.{key}" if path else str(key)))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            hits.extend(_find_null_type_paths(item, f"{path}[{idx}]"))
    return hits


def _lexicon(variety_id: str, initial: str) -> LanguageLexicon:
    return LanguageLexicon(
        variety_id=variety_id,
        name=variety_id,
        forms=(
            LexicalForm(
                form_id=f"{variety_id}:water",
                variety_id=variety_id,
                concept_id="water",
                segments=(initial, "a"),
            ),
        ),
    )


def _context() -> AgentContext:
    return AgentContext(
        node_id="PROTO",
        child_lexicons=(_lexicon("A", "p"), _lexicon("B", "f")),
        aligner=LingPyAligner(),
    )


class _CollectingSink:
    def __init__(self) -> None:
        self.events: list[Any] = []

    def emit(self, event: Any) -> None:
        self.events.append(event)


@pytest.mark.parametrize("protocol", ["stored-hypothesis", "full-payload"])
@pytest.mark.parametrize("model", ["gemini/gemini-3.7-flash", "vertex_ai/gemini-3.7-flash"])
def test_gemini_wire_schemas_have_zero_null_types_across_all_tools(
    protocol: str, model: str
) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.vertex_ai.gemini.transformation import (
        sync_transform_request_body,
    )
    from litellm.utils import get_optional_params

    definitions = default_tool_registry(inventory_protocol=protocol).definitions()
    original_snapshot = copy.deepcopy([tool.parameters for tool in definitions])

    captured: dict[str, Any] = {}

    def completion(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "id": "resp-1",
            "model": "gemini-3.7-flash",
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
        }

    provider = LiteLLMProvider(
        model,
        completion_kwargs={"api_key": "test-key"},
        completion_fn=completion,
    )
    provider.complete(
        (LLMMessage(role=MessageRole.USER, content="inspect"),),
        definitions,
    )

    # Provider must never mutate the registry's canonical tool schemas.
    assert [tool.parameters for tool in definitions] == original_snapshot
    assert _find_null_type_paths(captured["tools"]) == []

    route, _, model_name = model.partition("/")
    optional_params = get_optional_params(
        model=model_name,
        custom_llm_provider=route,
        tools=captured["tools"],
        tool_choice="auto",
    )
    body = sync_transform_request_body(
        gemini_api_key="test-key",
        messages=captured["messages"],
        api_base=None,
        model=model_name,
        client=None,
        timeout=None,
        extra_headers=None,
        optional_params=optional_params,
        logging_obj=Logging(
            model=model_name,
            messages=captured["messages"],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test",
            function_id="test",
        ),
        custom_llm_provider=route,
        litellm_params={},
        vertex_project=None,
        vertex_location=None,
        vertex_auth_header=None,
    )

    assert _find_null_type_paths(body["tools"]) == []
    declarations = {
        item["name"]: item["parameters"]
        for item in body["tools"][0]["function_declarations"]
    }
    assert set(declarations) == {tool.name for tool in definitions}

    # Verify nested nullable branches mentioned in audit item 1A #14 remain nullable.
    inventory = declarations["commit_reconstruction"]["properties"]["inventory"]["anyOf"][0]
    assert inventory["nullable"] is True
    assert inventory["properties"]["alignment_overlay_id"]["anyOf"][0]["nullable"] is True

    analysis_claim = declarations["segment_morphemes"]["properties"]["segmentations"][
        "items"
    ]["properties"]["analysis_claim"]["anyOf"][0]
    assert analysis_claim["nullable"] is True
    assert (
        analysis_claim["items"]["properties"]["cognate_set_id"]["anyOf"][0]["nullable"]
        is True
    )

    conditioning = declarations["test_proto_assembly"]["properties"]["commitments"][
        "items"
    ]["properties"]["conditioning"]["anyOf"][0]
    assert conditioning["nullable"] is True
    assert conditioning["properties"]["left"]["anyOf"][0]["nullable"] is True
    assert conditioning["properties"]["right"]["anyOf"][0]["nullable"] is True


def test_convert_anyof_null_to_nullable_recurses_all_schema_containers() -> None:
    schema = {
        "type": "object",
        "$defs": {
            "DefNode": {
                "type": "object",
                "properties": {
                    "def_field": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
            }
        },
        "definitions": {
            "LegacyDef": {
                "anyOf": [
                    {
                        "type": "object",
                        "additionalProperties": {
                            "anyOf": [{"type": "integer"}, {"type": "null"}]
                        },
                    },
                    {"type": "null"},
                ]
            }
        },
        "properties": {
            "union_prop": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "nested": {"anyOf": [{"type": "boolean"}, {"type": "null"}]}
                        },
                    },
                    {"type": "null"},
                ]
            },
            "oneof_prop": {
                "oneOf": [
                    {"anyOf": [{"type": "number"}, {"type": "null"}]},
                    {"type": "null"},
                ]
            },
            "allof_prop": {
                "allOf": [
                    {"anyOf": [{"type": "string"}, {"type": "null"}]},
                ]
            },
            "tuple_items": {
                "type": "array",
                "items": [
                    {"anyOf": [{"type": "string"}, {"type": "null"}]},
                ],
            },
            "bool_additional": {
                "type": "object",
                "additionalProperties": False,
            },
        },
    }

    converted = convert_anyof_null_to_nullable(copy.deepcopy(schema))
    assert _find_null_type_paths(converted) == []
    assert converted["$defs"]["DefNode"]["properties"]["def_field"]["anyOf"] == [
        {"type": "string", "nullable": True}
    ]
    assert converted["definitions"]["LegacyDef"]["anyOf"][0]["nullable"] is True
    assert converted["definitions"]["LegacyDef"]["anyOf"][0]["additionalProperties"][
        "anyOf"
    ] == [{"type": "integer", "nullable": True}]
    assert converted["properties"]["union_prop"]["anyOf"][0]["nullable"] is True
    assert converted["properties"]["union_prop"]["anyOf"][0]["properties"]["nested"][
        "anyOf"
    ] == [{"type": "boolean", "nullable": True}]
    assert converted["properties"]["oneof_prop"]["oneOf"] == [
        {"anyOf": [{"type": "number", "nullable": True}], "nullable": True}
    ]
    assert converted["properties"]["allof_prop"]["allOf"] == [
        {"anyOf": [{"type": "string", "nullable": True}]}
    ]
    assert converted["properties"]["tuple_items"]["items"] == [
        {"anyOf": [{"type": "string", "nullable": True}]}
    ]
    assert converted["properties"]["bool_additional"]["additionalProperties"] is False


def test_convert_anyof_null_to_nullable_rejects_null_only_union() -> None:
    with pytest.raises(ValueError, match="only null type"):
        convert_anyof_null_to_nullable({"anyOf": [{"type": "null"}]})


def test_non_gemini_routes_keep_original_json_schema() -> None:
    captured: dict[str, Any] = {}
    definitions = default_tool_registry().definitions()

    def completion(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "id": "resp-1",
            "model": "local-model",
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
        }

    provider = LiteLLMProvider("openai/local-model", completion_fn=completion)
    provider.complete(
        (LLMMessage(role=MessageRole.USER, content="inspect"),),
        definitions,
    )
    sent = {item["function"]["name"]: item["function"]["parameters"] for item in captured["tools"]}
    for definition in definitions:
        assert sent[definition.name] == definition.parameters


@pytest.mark.parametrize(
    "raw_arguments",
    [
        '{"node_id": "PROTO", "rules": [',
        "",
        "[1, 2, 3]",
        None,
    ],
)
def test_truncated_tool_call_json_with_finish_reason_length_preserves_usage_and_recovers(
    raw_arguments: Any,
) -> None:
    calls_made: list[dict[str, Any]] = []

    def completion(**kwargs: Any) -> dict[str, Any]:
        calls_made.append(kwargs)
        if len(calls_made) == 1:
            return {
                "id": "resp-cut",
                "model": "gemini-3.7-flash",
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_cut__thought__sig123",
                                    "function": {
                                        "name": "commit_reconstruction",
                                        "arguments": raw_arguments,
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 2048,
                    "total_tokens": 2548,
                },
                "_hidden_params": {
                    "custom_llm_provider": "gemini",
                    "response_cost": 0.0125,
                },
            }
        return {
            "id": "resp-ok",
            "model": "gemini-3.7-flash",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_ok",
                                "function": {
                                    "name": "commit_reconstruction",
                                    "arguments": json.dumps(
                                        {
                                            "node_id": "PROTO",
                                            "rules": [],
                                            "anomalies": [],
                                            "summary": "Identity reconstruction.",
                                        }
                                    ),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 600,
                "completion_tokens": 40,
                "total_tokens": 640,
            },
            "_hidden_params": {
                "custom_llm_provider": "gemini",
                "response_cost": 0.0025,
            },
        }

    provider = LiteLLMProvider("gemini/gemini-3.7-flash", completion_fn=completion)
    direct = provider.complete(
        (LLMMessage(role=MessageRole.USER, content="reconstruct"),),
        (
            LLMToolDefinition(
                name="commit_reconstruction",
                description="commit",
                parameters={"type": "object"},
            ),
        ),
    )
    assert direct.metadata.finish_reason == "length"
    assert direct.metadata.usage is not None
    assert direct.metadata.usage.cost_usd == pytest.approx(0.0125)
    assert direct.metadata.usage.output_tokens == 2048
    assert direct.message.content == ""
    assert direct.tool_calls == ()

    # Now verify full AgentOrchestrator recovery and cost accounting.
    calls_made.clear()
    sink = _CollectingSink()
    result = AgentOrchestrator(
        LiteLLMProvider("gemini/gemini-3.7-flash", completion_fn=completion),
        instructions="Commit.",
        allow_truncation_backoff=True,
        truncation_max_tokens_ceiling=8192,
        event_sink=sink,
    ).run(_context())

    assert result.trajectory.completed is True
    assert result.trajectory.metrics.truncated_response_count == 1
    assert result.trajectory.metrics.forced_tool_choice_count == 1
    assert result.trajectory.metrics.truncation_backoff_applied == 1
    assert result.trajectory.metrics.cost_usd == pytest.approx(0.015)
    assert calls_made[1]["tool_choice"] == "required"
    assert calls_made[1]["max_tokens"] == 4096
    assert any(
        event.kind is AgentEventKind.RESPONSE_TRUNCATED for event in sink.events
    )


def test_repeated_truncated_tool_call_json_stalls_cleanly_with_cost_accounted() -> None:
    def completion(**_: Any) -> dict[str, Any]:
        return {
            "id": "resp-cut",
            "model": "gemini-3.7-flash",
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_cut",
                                "function": {
                                    "name": "commit_reconstruction",
                                    "arguments": '{"node_id": "PROTO", "rules": [{"dsl": "*p',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 1024,
                "total_tokens": 1124,
            },
            "_hidden_params": {"response_cost": 0.004},
        }

    orchestrator = AgentOrchestrator(
        LiteLLMProvider("gemini/gemini-3.7-flash", completion_fn=completion),
        instructions="Commit.",
        max_truncated_responses=2,
        max_total_cost_usd=1.0,
    )
    with pytest.raises(ProtocolStallError, match="truncated 2 times") as caught:
        orchestrator.run(_context())

    trajectory = getattr(caught.value, "node_trajectory")
    assert trajectory.metrics.truncated_response_count == 2
    assert trajectory.metrics.cost_usd == pytest.approx(0.008)
    assert len(trajectory.provider_responses) == 2
    assert all(
        resp.usage is not None and resp.usage.cost_usd == pytest.approx(0.004)
        for resp in trajectory.provider_responses
    )
    usage = orchestrator.usage_snapshot()
    assert usage["responses_without_cost"] == 0
    assert usage["reported_cost_usd"] == pytest.approx(0.008)


def test_malformed_tool_call_json_with_finish_reason_stop_preserves_usage_and_recovers() -> None:
    calls_made: list[dict[str, Any]] = []

    def completion(**kwargs: Any) -> dict[str, Any]:
        calls_made.append(kwargs)
        if len(calls_made) == 1:
            return {
                "id": "resp-bad-stop",
                "model": "local-model",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_bad",
                                    "function": {
                                        "name": "commit_reconstruction",
                                        "arguments": '{"node_id": "PROTO", "summary": "cut',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 250,
                    "completion_tokens": 35,
                    "total_tokens": 285,
                },
                "_hidden_params": {
                    "custom_llm_provider": "openai",
                    "response_cost": 0.007,
                },
            }
        return {
            "id": "resp-ok",
            "model": "local-model",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_ok",
                                "function": {
                                    "name": "commit_reconstruction",
                                    "arguments": json.dumps(
                                        {
                                            "node_id": "PROTO",
                                            "rules": [],
                                            "anomalies": [],
                                            "summary": "Identity reconstruction.",
                                        }
                                    ),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 320,
                "completion_tokens": 45,
                "total_tokens": 365,
            },
            "_hidden_params": {
                "custom_llm_provider": "openai",
                "response_cost": 0.003,
            },
        }

    provider = LiteLLMProvider("openai/local-model", completion_fn=completion)
    direct = provider.complete(
        (LLMMessage(role=MessageRole.USER, content="reconstruct"),),
        (
            LLMToolDefinition(
                name="commit_reconstruction",
                description="commit",
                parameters={"type": "object"},
            ),
        ),
    )
    assert direct.metadata.finish_reason == "stop"
    assert direct.metadata.usage is not None
    assert direct.metadata.usage.cost_usd == pytest.approx(0.007)
    assert direct.metadata.usage.output_tokens == 35
    assert len(direct.tool_calls) == 1
    assert direct.tool_calls[0].name == "commit_reconstruction"
    assert "_parse_error" in direct.tool_calls[0].arguments
    assert "_raw_arguments" in direct.tool_calls[0].arguments

    calls_made.clear()
    result = AgentOrchestrator(
        LiteLLMProvider("openai/local-model", completion_fn=completion),
        instructions="Commit.",
    ).run(_context())
    assert result.trajectory.completed is True
    assert result.trajectory.metrics.failed_tool_call_count == 1
    assert result.trajectory.metrics.cost_usd == pytest.approx(0.010)
