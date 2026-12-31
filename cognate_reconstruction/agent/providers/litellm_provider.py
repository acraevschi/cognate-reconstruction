"""LiteLLM adapter for OpenAI, Anthropic, Gemini, and open-weight models."""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import warnings
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import PrivateAttr

from cognate_reconstruction.agent.provider_config import (
    HarnessProviderConfig,
    extract_harness_config,
)
from cognate_reconstruction.agent.providers.errors import (
    ProviderTransientError, ProviderError, ProviderFailureMetadata, ProviderFailureKind, _client_timeout, normalized_provider_error,
)
from cognate_reconstruction.agent.providers.pricing import TokenPrice, priced_cost
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    LLMToolDefinition,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)


class ObservedProviderResponseMetadata(ProviderResponseMetadata):
    """Observation-only ``ProviderResponseMetadata`` carrying 3-state thinking metadata.

    Stores ``thinking_state``, ``thinking_text``, and ``thinking_tokens`` in
    Pydantic ``PrivateAttr`` fields so ``ProviderResponseMetadata.model_json_schema()``,
    ``AgentTrajectory`` serialization, and outbound provider payloads remain 100%
    byte-identical and backwards-compatible.
    """

    _thinking_state: Literal["visible", "opaque", "none"] = PrivateAttr(default="none")
    _thinking_text: str | None = PrivateAttr(default=None)
    _thinking_tokens: int | None = PrivateAttr(default=None)

    def __init__(
        self,
        *,
        thinking_state: Literal["visible", "opaque", "none"] = "none",
        thinking_text: str | None = None,
        thinking_tokens: int | None = None,
        **data: Any,
    ) -> None:
        super().__init__(**data)
        object.__setattr__(self, "_thinking_state", thinking_state)
        object.__setattr__(self, "_thinking_text", thinking_text)
        object.__setattr__(self, "_thinking_tokens", thinking_tokens)

    @property
    def thinking_state(self) -> Literal["visible", "opaque", "none"]:
        return self._thinking_state

    @property
    def thinking_text(self) -> str | None:
        return self._thinking_text

    @property
    def thinking_tokens(self) -> int | None:
        return self._thinking_tokens


def _observe_response_thinking(
    raw_message: Any,
    *,
    reasoning_tokens: Any,
    saw_thought_signature: bool,
) -> tuple[Literal["visible", "opaque", "none"], str | None, int | None]:
    """Classify one turn's thinking strictly into ``visible`` / ``opaque`` / ``none`` (observation-only)."""
    parsed_tokens: int | None = (
        int(reasoning_tokens)
        if _is_valid_int_tokens(reasoning_tokens) and int(reasoning_tokens) >= 0
        else None
    )
    visible_parts: list[str] = []
    has_redacted = False
    has_signature = bool(saw_thought_signature)

    provider_fields = _value(raw_message, "provider_specific_fields")
    if isinstance(provider_fields, Mapping):
        msg_sig = provider_fields.get("thought_signature")
        if isinstance(msg_sig, str) and msg_sig.strip():
            has_signature = True

    raw_reasoning = _value(raw_message, "reasoning_content")
    if not isinstance(raw_reasoning, str) or not raw_reasoning.strip():
        if isinstance(provider_fields, Mapping):
            alt = provider_fields.get("reasoning_content") or provider_fields.get("thought_summary")
            if isinstance(alt, str) and alt.strip():
                raw_reasoning = alt
    if not isinstance(raw_reasoning, str) or not raw_reasoning.strip():
        alt_msg = _value(raw_message, "reasoning") or _value(raw_message, "thought_summary")
        if isinstance(alt_msg, str) and alt_msg.strip():
            raw_reasoning = alt_msg
    if isinstance(raw_reasoning, str) and raw_reasoning.strip():
        visible_parts.append(raw_reasoning.strip())

    raw_thinking_blocks = _value(raw_message, "thinking_blocks")
    if raw_thinking_blocks is None and isinstance(provider_fields, Mapping):
        raw_thinking_blocks = provider_fields.get("thinking_blocks")
    if isinstance(raw_thinking_blocks, Sequence) and not isinstance(
        raw_thinking_blocks, (str, bytes, bytearray)
    ):
        for item in raw_thinking_blocks:
            if isinstance(item, Mapping):
                btype = item.get("type")
                btext = item.get("thinking") or item.get("text")
                bsig = item.get("signature")
            else:
                btype = getattr(item, "type", None)
                btext = getattr(item, "thinking", None) or getattr(item, "text", None)
                bsig = getattr(item, "signature", None)
            if btype == "redacted_thinking":
                has_redacted = True
            elif btype == "thinking":
                if isinstance(btext, str) and btext.strip():
                    if btext.strip() not in visible_parts:
                        visible_parts.append(btext.strip())
                elif isinstance(bsig, str) and bsig.strip():
                    has_signature = True

    if visible_parts:
        combined = "\n\n".join(visible_parts)
        resolved_tokens = (
            parsed_tokens if parsed_tokens is not None else (len(combined) // 4 + 1)
        )
        return "visible", combined, resolved_tokens

    if (
        (parsed_tokens is not None and parsed_tokens > 0)
        or has_redacted
        or has_signature
    ):
        return "opaque", None, parsed_tokens

    return "none", None, None


def _value(item: object, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


# LiteLLM smuggles a Gemini 3 thought signature into the OpenAI-shaped tool-call
# ID, joined by this separator, because the OpenAI contract has nowhere else to
# put it. The signature is transport state, not reconstruction evidence: it must
# come back on the next request or Gemini rejects the turn, but the harness must
# never show it to the model. A committed hypothesis quotes the
# validation_call_id of the test that licensed it, so an ID carrying a kilobyte
# of base64 would be the model's problem to reproduce verbatim, and would land
# in trajectories as noise. The adapter therefore splits the signature off on
# arrival, keeps the short ID everywhere the harness and the model can see, and
# restores the signature on the way out through the field LiteLLM reads first.
THOUGHT_SIGNATURE_SEPARATOR = "__thought__"
# LiteLLM provider prefixes that reach Gemini (AI Studio or Vertex AI).
GEMINI_ROUTES = ("gemini", "vertex_ai")
# LiteLLM provider prefixes that reach OpenAI cloud routes.
OPENAI_ROUTES = ("openai", "azure")
# LiteLLM provider prefix for the direct Anthropic Messages API.
ANTHROPIC_ROUTES = ("anthropic",)
# Anthropic extended-thinking token budgets mapped from `--reasoning-effort`
# for budget-based Claude thinking models (every budget >= 1024, Anthropic's minimum).
ANTHROPIC_THINKING_BUDGETS: dict[str, int] = {
    "minimal": 1024,
    "low": 2048,
    "medium": 4096,
    "high": 8192,
    "xhigh": 16384,
    "max": 32768,
}
# Anthropic adaptive-thinking effort values (`output_config.effort`) for Claude 4.6.
ANTHROPIC_ADAPTIVE_EFFORT_MAP: dict[str, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}
_ANTHROPIC_MIN_OUTPUT_HEADROOM_TOKENS = 4096
_OPENAI_O_SERIES_RE = re.compile(r"^o[1345](?:$|-)")
_ANTHROPIC_ADAPTIVE_4_6_MARKERS = (
    "opus-4-6",
    "opus_4_6",
    "opus-4.6",
    "opus_4.6",
    "sonnet-4-6",
    "sonnet_4_6",
    "sonnet-4.6",
    "sonnet_4.6",
)
# Google's documented dummy thought_signature placeholder for replaying Gemini
# tool-call turns whose original signature was not recorded (e.g., resuming a
# legacy checkpoint). LiteLLM does not inject this automatically, so the adapter
# emits it on tool_calls[0] of an unsigned Gemini assistant turn.
GEMINI_SKIP_THOUGHT_SIGNATURE = "skip_thought_signature_validator"

_LOOPBACK_HOSTS: frozenset[str] = frozenset({
    "127.0.0.1",
    "localhost",
    "::1",
    "0.0.0.0",
})
_LOCAL_ZERO_COST_ROUTES: frozenset[str] = frozenset({
    "ollama",
    "ollama_chat",
    "vllm",
    "hosted_vllm",
    "lm_studio",
    "llamacpp",
    "sglang",
})
_LITELLM_QUIET_LOGGERS: tuple[str, ...] = (
    "LiteLLM",
    "LiteLLM Router",
    "LiteLLM Proxy",
)


def _configure_litellm_runtime_quiet(litellm_module: Any | None = None) -> None:
    """Idempotently quiet noisy LiteLLM banners, INFO logs, and Pydantic serializer warnings."""
    if litellm_module is None:
        import litellm as litellm_module
    litellm_module.suppress_debug_info = True
    if not os.environ.get("LITELLM_LOG"):
        for logger_name in _LITELLM_QUIET_LOGGERS:
            logging.getLogger(logger_name).setLevel(logging.WARNING)
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        module=r"^pydantic\.",
        message=r"(?s).*PydanticSerializationUnexpectedValue.*",
    )


def _model_route_and_name(model: str) -> tuple[str, str]:
    if "/" not in model:
        return "", model
    route, _, raw = model.partition("/")
    return route, raw


def is_anthropic_route(model: str) -> bool:
    """Return True if ``model`` routes to an Anthropic Claude Messages backend."""
    route, raw = _model_route_and_name(model)
    if route in ANTHROPIC_ROUTES:
        return True
    if route in ("bedrock", "vertex_ai") and "claude" in raw.lower():
        return True
    return False


def is_gemini_route(model: str) -> bool:
    """Return True if ``model`` routes to Gemini (AI Studio or Vertex AI Gemini)."""
    route, raw = _model_route_and_name(model)
    if route == "gemini":
        return True
    if route == "vertex_ai" and "claude" not in raw.lower():
        return True
    return False


def is_openai_o_series_model(model: str) -> bool:
    """Return True for OpenAI o1/o3/o4/o5 reasoning model names (with or without prefix)."""
    _, raw = _model_route_and_name(model)
    return bool(_OPENAI_O_SERIES_RE.match(raw.lower()))


def is_openai_gpt5_model(model: str) -> bool:
    """Return True for OpenAI GPT-5 reasoning family models (excluding ``gpt-5-chat*``)."""
    _, raw = _model_route_and_name(model)
    lowered = raw.lower()
    return lowered.startswith("gpt-5") and not lowered.startswith("gpt-5-chat")


def is_openai_reasoning_model(model: str) -> bool:
    """Return True for OpenAI/Azure o-series or GPT-5 reasoning models."""
    route, _ = _model_route_and_name(model)
    if route and route not in OPENAI_ROUTES:
        return False
    return is_openai_o_series_model(model) or is_openai_gpt5_model(model)


def is_openai_gpt5_xhigh_native(model: str) -> bool:
    """Return True when installed LiteLLM's ``OpenAIGPT5Config`` accepts ``xhigh`` directly."""
    _, raw = _model_route_and_name(model)
    lowered = raw.lower()
    return lowered == "gpt-5.1-codex-max" or lowered.startswith("gpt-5.2")


def openai_requires_unit_temperature(
    model: str,
    reasoning_effort: str | None = None,
) -> bool:
    """Return True when OpenAI / installed LiteLLM requires ``temperature == 1.0``.

    - All o-series models (``o1*``, ``o3*``, ``o4*``, ``o5*``) require ``temperature == 1.0``.
    - ``gpt-5*`` (excluding ``gpt-5-chat*``) requires ``temperature == 1.0`` whenever
      reasoning is active (``reasoning_effort`` set and ``!= "none"``), and also on
      base ``gpt-5`` / ``gpt-5-mini`` / ``gpt-5-nano`` / ``gpt-5-pro`` / ``gpt-5.2-pro``
      / ``gpt-5.3+`` where installed LiteLLM enforces ``temperature == 1.0``.
      Non-pro ``gpt-5.1*`` and ``gpt-5.2*`` permit non-unit temperatures when
      ``reasoning_effort`` is unset or ``"none"``.
    """
    if is_openai_o_series_model(model):
        return True
    if not is_openai_gpt5_model(model):
        return False
    if reasoning_effort is not None and reasoning_effort != "none":
        return True
    _, raw = _model_route_and_name(model)
    lowered = raw.lower()
    is_flex_temp_variant = (
        lowered.startswith("gpt-5.1")
        or (lowered.startswith("gpt-5.2") and "pro" not in lowered)
    )
    return not is_flex_temp_variant


def is_anthropic_adaptive_thinking_model(model: str) -> bool:
    """Return True for Claude 4.6 models supporting Anthropic adaptive thinking."""
    _, raw = _model_route_and_name(model)
    lowered = raw.lower()
    return any(marker in lowered for marker in _ANTHROPIC_ADAPTIVE_4_6_MARKERS)


def anthropic_thinking_enabled(
    reasoning_effort: str | None,
    options: Mapping[str, Any] | None = None,
) -> bool:
    """Return True if Anthropic extended or adaptive thinking is enabled."""
    if reasoning_effort is not None and reasoning_effort != "none":
        return True
    if options is not None:
        thinking = options.get("thinking")
        if isinstance(thinking, Mapping):
            thinking_type = thinking.get("type")
            if thinking_type in ("enabled", "adaptive"):
                return True
    return False


def _ensure_allowed_openai_param(options: dict[str, Any], param_name: str) -> None:
    existing = options.get("allowed_openai_params")
    if existing is None:
        allowed: list[str] = []
    elif isinstance(existing, (list, tuple)):
        allowed = list(existing)
    else:
        raise ValueError(
            "provider config 'allowed_openai_params' must be a list of parameter names"
        )
    if param_name not in allowed:
        allowed.append(param_name)
    options["allowed_openai_params"] = allowed


def _remove_allowed_openai_param(options: dict[str, Any], param_name: str) -> None:
    allowed = options.get("allowed_openai_params")
    if isinstance(allowed, (list, tuple)):
        remaining = [param for param in allowed if param != param_name]
        if remaining:
            options["allowed_openai_params"] = remaining
        else:
            options.pop("allowed_openai_params", None)


def _is_valid_int_tokens(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def normalize_anthropic_thinking_options(
    model: str,
    options: dict[str, Any],
    *,
    strict_max_tokens: bool = False,
) -> dict[str, Any]:
    """Translate ``reasoning_effort`` and thinking budgets safely for installed LiteLLM.

    Handles four quirks of LiteLLM 1.81.16's Anthropic adapter:
    1. ``reasoning_effort="none"`` crashes ``AnthropicConfig.is_thinking_enabled`` with
       ``AttributeError`` because ``optional_params["thinking"]`` is set to ``None``.
       We pop ``reasoning_effort`` cleanly instead.
    2. Claude 4.6 models use ``thinking={"type": "adaptive"}`` plus ``output_config={"effort": ...}``
       so every requested effort tier actually reaches Anthropic.
    3. Non-4.6 Claude models (including novel future IDs like ``claude-sonnet-4-7`` missing
       from LiteLLM's static model registry) require explicit ``thinking={"type": "enabled",
       "budget_tokens": ...}`` plus ``allowed_openai_params=["thinking"]`` — passing
       ``allowed_openai_params=["reasoning_effort"]`` would leak an illegal top-level
       ``"reasoning_effort"`` key into the Anthropic JSON body!
    4. Anthropic requires ``max_tokens > thinking.budget_tokens`` whenever
       ``thinking.type == "enabled"``.
    """
    normalized = dict(options)
    raw_effort = normalized.pop("reasoning_effort", None)
    if raw_effort is not None:
        if not isinstance(raw_effort, str):
            raise ValueError("reasoning_effort must be a string")
        if raw_effort == "none":
            existing_thinking = normalized.get("thinking")
            if isinstance(existing_thinking, Mapping) and existing_thinking.get("type") in (
                "enabled",
                "adaptive",
            ):
                raise ValueError(
                    "--reasoning-effort none conflicts with enabled 'thinking' in provider config"
                )
        elif "thinking" in normalized:
            existing_thinking = normalized.get("thinking")
            if (
                isinstance(existing_thinking, Mapping)
                and existing_thinking.get("type") == "disabled"
            ):
                raise ValueError(
                    f"--reasoning-effort {raw_effort!r} conflicts with "
                    "thinking.type='disabled' in provider config"
                )
        else:
            if is_anthropic_adaptive_thinking_model(model):
                effort_value = ANTHROPIC_ADAPTIVE_EFFORT_MAP.get(raw_effort)
                if effort_value is None:
                    raise ValueError(
                        f"Unsupported Anthropic --reasoning-effort {raw_effort!r}"
                    )
                normalized["thinking"] = {"type": "adaptive"}
                if "output_config" not in normalized:
                    normalized["output_config"] = {"effort": effort_value}
            else:
                budget = ANTHROPIC_THINKING_BUDGETS.get(raw_effort)
                if budget is None:
                    raise ValueError(
                        f"Unsupported Anthropic --reasoning-effort {raw_effort!r}"
                    )
                normalized["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": budget,
                }

    thinking = normalized.get("thinking")
    if isinstance(thinking, Mapping):
        thinking_dict = dict(thinking)
        normalized["thinking"] = thinking_dict
        thinking_type = thinking_dict.get("type")
        if thinking_type in ("enabled", "adaptive"):
            _ensure_allowed_openai_param(normalized, "thinking")
        if thinking_type == "enabled":
            budget_tokens = thinking_dict.get("budget_tokens")
            if _is_valid_int_tokens(budget_tokens):
                if budget_tokens < 1024:
                    raise ValueError(
                        f"Anthropic thinking.budget_tokens must be >= 1024 (got {budget_tokens})"
                    )
                raw_max = normalized.get("max_tokens")
                if raw_max is None:
                    raw_max = normalized.get("max_completion_tokens")
                if _is_valid_int_tokens(raw_max) and raw_max <= budget_tokens:
                    if strict_max_tokens:
                        raise ValueError(
                            f"Anthropic requires max_tokens ({raw_max}) > "
                            f"thinking.budget_tokens ({budget_tokens})"
                        )
                    normalized.pop("max_completion_tokens", None)
                    normalized["max_tokens"] = (
                        budget_tokens + _ANTHROPIC_MIN_OUTPUT_HEADROOM_TOKENS
                    )
    return normalized


def _normalize_thinking_blocks(
    raw_blocks: Any,
) -> list[dict[str, Any]]:
    """Convert provider thinking blocks into JSON-safe dicts preserving signatures verbatim."""
    if not isinstance(raw_blocks, Sequence) or isinstance(
        raw_blocks, (str, bytes, bytearray)
    ):
        return []
    normalized: list[dict[str, Any]] = []
    for item in raw_blocks:
        if isinstance(item, Mapping):
            block = dict(item)
        elif hasattr(item, "model_dump"):
            dumped = item.model_dump(exclude_none=True)
            block = dict(dumped) if isinstance(dumped, Mapping) else {}
        else:
            continue
        block_type = block.get("type")
        if not isinstance(block_type, str) or not block_type.strip():
            continue
        # Ensure pure JSON-safe deep copy so signatures/data are never mutated in place.
        normalized.append(json.loads(json.dumps(block)))
    return normalized


def _has_cache_control_in_mapping(value: Any) -> bool:
    if isinstance(value, Mapping):
        if value.get("cache_control") is not None:
            return True
        if value.get("cache_control_injection_points") is not None:
            return True
        return any(_has_cache_control_in_mapping(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_cache_control_in_mapping(item) for item in value)
    return False


def _split_thought_signature(call_id: str) -> tuple[str, str | None]:
    prefix, separator, signature = call_id.partition(THOUGHT_SIGNATURE_SEPARATOR)
    if not separator or not prefix or not signature:
        return call_id, None
    return prefix, signature


_MAX_RAW_ARGUMENTS_PREVIEW = 4096
_CONTROL_TOKEN_RE = re.compile(r"<\|[^|<>]+\|>")
_INVOKE_TOOL_MARKER = "<|content_invoke_tool_json|>"


def strip_model_control_markup(text: str) -> str:
    """Strip leaked special-token control markup (e.g. ``<|end_message|>``) and invoke blocks."""
    _, cleaned = recover_leaked_tool_calls(text)
    return cleaned


def recover_leaked_tool_calls(content: str) -> tuple[list[LLMToolCall], str]:
    """Recover tool calls leaked inside ``<|content_invoke_tool_json|>`` blocks and strip control tags."""
    recovered: list[LLMToolCall] = []
    remove_spans: list[tuple[int, int]] = []
    if _INVOKE_TOOL_MARKER in content:
        decoder = json.JSONDecoder()
        pos = 0
        while True:
            marker_idx = content.find(_INVOKE_TOOL_MARKER, pos)
            if marker_idx == -1:
                break
            after_marker = marker_idx + len(_INVOKE_TOOL_MARKER)
            scan = after_marker
            while scan < len(content) and content[scan].isspace():
                scan += 1
            parsed_obj: Any = None
            end_pos = scan
            if scan < len(content) and content[scan] == "{":
                try:
                    parsed_obj, end_pos = decoder.raw_decode(content, scan)
                except json.JSONDecodeError:
                    parsed_obj = None
            if isinstance(parsed_obj, Mapping):
                raw_name = parsed_obj.get("name")
                if isinstance(raw_name, str) and raw_name.strip():
                    if "args" in parsed_obj:
                        raw_args = parsed_obj["args"]
                    elif "arguments" in parsed_obj:
                        raw_args = parsed_obj["arguments"]
                    else:
                        raw_args = {}
                    if raw_args is None:
                        raw_args = {}
                    parsed_args, parse_error = _parse_tool_arguments(raw_args)
                    if parse_error is not None:
                        parsed_args = _malformed_arguments_payload(raw_args, parse_error)
                    assert parsed_args is not None
                    recovered.append(
                        LLMToolCall(
                            call_id=f"call_recovered_{len(recovered)}",
                            name=raw_name.strip(),
                            arguments=parsed_args,
                        )
                    )
                    span_end = end_pos
                    while span_end < len(content) and content[span_end].isspace():
                        span_end += 1
                    if content.startswith("<|end_message|>", span_end):
                        span_end += len("<|end_message|>")
                    remove_spans.append((marker_idx, span_end))
                    pos = span_end
                    continue
            pos = after_marker

    if remove_spans:
        parts: list[str] = []
        cursor = 0
        for start, end in remove_spans:
            if start > cursor:
                parts.append(content[cursor:start])
            cursor = end
        if cursor < len(content):
            parts.append(content[cursor:])
        cleaned = _CONTROL_TOKEN_RE.sub("", "".join(parts)).strip()
    else:
        cleaned = _CONTROL_TOKEN_RE.sub("", content).strip()
    return recovered, cleaned


def _unpack_schema_defs(
    schema: dict[str, Any],
    defs: Mapping[str, Any] | None = None,
    _chain: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], bool]:
    """Expand ``$ref`` entries using ``$defs``/``definitions``, returning ``(schema, has_unresolved_ref)``."""
    local_defs = dict(defs or {})
    for defs_key in ("$defs", "definitions"):
        mapping = schema.get(defs_key)
        if isinstance(mapping, Mapping):
            local_defs.update(mapping)

    if "$ref" in schema and isinstance(schema["$ref"], str):
        ref_name = schema["$ref"].rsplit("/", 1)[-1]
        if ref_name not in _chain and ref_name in local_defs and isinstance(local_defs[ref_name], Mapping):
            target = copy.deepcopy(dict(local_defs[ref_name]))
            siblings = {k: copy.deepcopy(v) for k, v in schema.items() if k != "$ref"}
            merged = {**target, **siblings}
            return _unpack_schema_defs(merged, local_defs, _chain | {ref_name})
        return copy.deepcopy(schema), True

    has_unresolved = False
    unpacked: dict[str, Any] = {}
    for key, value in schema.items():
        if key in ("$defs", "definitions"):
            continue
        if isinstance(value, dict):
            child, child_unresolved = _unpack_schema_defs(value, local_defs, _chain)
            unpacked[key] = child
            has_unresolved = has_unresolved or child_unresolved
        elif isinstance(value, list):
            items: list[Any] = []
            for item in value:
                if isinstance(item, dict):
                    child, child_unresolved = _unpack_schema_defs(item, local_defs, _chain)
                    items.append(child)
                    has_unresolved = has_unresolved or child_unresolved
                else:
                    items.append(copy.deepcopy(item))
            unpacked[key] = items
        else:
            unpacked[key] = copy.deepcopy(value)

    if has_unresolved:
        for defs_key in ("$defs", "definitions"):
            if defs_key in schema:
                unpacked[defs_key] = copy.deepcopy(schema[defs_key])
    return unpacked, has_unresolved


def convert_anyof_null_to_nullable(schema: Any) -> Any:
    """Recursively replace JSON Schema ``null`` union branches with ``nullable: True``."""
    if isinstance(schema, list):
        for item in schema:
            convert_anyof_null_to_nullable(item)
        return schema
    if not isinstance(schema, dict):
        return schema

    type_value = schema.get("type")
    if isinstance(type_value, list) and "null" in type_value:
        non_null_types = [item for item in type_value if item != "null"]
        if not non_null_types:
            raise ValueError(
                "Invalid input: type list with only null type is not supported. "
                "Please provide a non-null type."
            )
        if len(non_null_types) == 1:
            schema["type"] = non_null_types[0]
            schema["nullable"] = True
        else:
            schema.pop("type", None)
            schema["anyOf"] = [{"type": item, "nullable": True} for item in non_null_types]

    for union_key in ("anyOf", "oneOf"):
        branches = schema.get(union_key)
        if isinstance(branches, list):
            remaining: list[Any] = []
            contains_null = False
            for branch in branches:
                if isinstance(branch, dict) and branch.get("type") == "null":
                    contains_null = True
                    continue
                if isinstance(branch, dict) and not branch:
                    branch["type"] = "object"
                remaining.append(branch)
            if branches and not remaining:
                raise ValueError(
                    f"Invalid input: {union_key} schema with only null type is not supported. "
                    "Please provide a non-null type."
                )
            if contains_null:
                for branch in remaining:
                    if isinstance(branch, dict):
                        if (
                            branch.get("type") == "array"
                            and "items" in branch
                            and not branch["items"]
                        ):
                            branch.pop("items", None)
                        branch["nullable"] = True
            schema[union_key] = remaining
            for branch in remaining:
                convert_anyof_null_to_nullable(branch)

    all_of = schema.get("allOf")
    if isinstance(all_of, list):
        for branch in all_of:
            convert_anyof_null_to_nullable(branch)

    for map_key in ("$defs", "definitions", "properties"):
        mapping = schema.get(map_key)
        if isinstance(mapping, dict):
            for subschema in mapping.values():
                convert_anyof_null_to_nullable(subschema)

    if "items" in schema:
        convert_anyof_null_to_nullable(schema["items"])

    additional_properties = schema.get("additionalProperties")
    if isinstance(additional_properties, dict):
        convert_anyof_null_to_nullable(additional_properties)

    return schema


def _prepare_gemini_tool_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Expand ``$defs`` and normalize nullable unions recursively for Gemini wire schemas."""
    unpacked, _ = _unpack_schema_defs(dict(parameters))
    convert_anyof_null_to_nullable(unpacked)
    return unpacked


def _parse_tool_arguments(raw_arguments: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Parse tool-call arguments into a JSON object, returning ``(parsed, error_message)``."""
    if isinstance(raw_arguments, str):
        try:
            parsed = json.loads(raw_arguments)
        except json.JSONDecodeError as error:
            return None, f"invalid JSON in tool-call arguments: {error}"
        if not isinstance(parsed, dict):
            return None, "tool-call arguments must decode to a JSON object"
        return parsed, None
    if isinstance(raw_arguments, Mapping):
        return dict(raw_arguments), None
    return None, "tool-call arguments must decode to a JSON object"


def _malformed_arguments_payload(raw_arguments: Any, parse_error: str) -> dict[str, str]:
    raw_text = raw_arguments if isinstance(raw_arguments, str) else repr(raw_arguments)
    if len(raw_text) > _MAX_RAW_ARGUMENTS_PREVIEW:
        raw_text = raw_text[:_MAX_RAW_ARGUMENTS_PREVIEW] + "... [truncated]"
    return {
        "_raw_arguments": raw_text,
        "_parse_error": parse_error,
    }


@dataclass(frozen=True)
class ReasoningHistory:
    """Resend the model's own reasoning within the current tool loop.

    Off by default: earlier steps go back as tool calls only. Gemma 4's template
    renders a whole tool loop as one model turn and shows earlier thoughts only
    when the client sends them, so without them the model sees a run of
    thoughtless calls and continues it with an empty thought (R03 §17a). The
    most recent steps keep their reasoning in full up to `budget_tokens`; older
    ones keep their first `older_head_tokens`, so the pattern of thinking before
    a call stays visible at little cost. Reasoning before the last user message
    is never resent; both supported templates drop it there anyway.
    """

    budget_tokens: int
    older_head_tokens: int = 200

    def __post_init__(self) -> None:
        if self.budget_tokens < 0 or self.older_head_tokens < 0:
            raise ValueError("reasoning history budgets must be non-negative")

    def setting(self) -> dict[str, Any]:
        return {"mode": "keep", "budget_tokens": self.budget_tokens,
                "older_head_tokens": self.older_head_tokens}


_SYNTHETIC_COMPACTION_USER_PREFIXES: tuple[str, ...] = (
    "[COMPACTION_REQUEST",
    "Retry: do NOT emit tool calls.",
    "Retry: your previous CompactionNotebook",
    "Retry: invalid CompactionNotebook",
)


def _is_synthetic_compaction_user_message(message: LLMMessage) -> bool:
    """Return True for harness-injected synthetic compaction prompt/retry USER messages."""
    if message.role is not MessageRole.USER or not isinstance(message.content, str):
        return False
    stripped = message.content.lstrip()
    return any(stripped.startswith(prefix) for prefix in _SYNTHETIC_COMPACTION_USER_PREFIXES)


class LiteLLMProvider:
    """Normalize LiteLLM's OpenAI-shaped native tool-calling response."""

    supports_timeout_override = True

    def __init__(
        self,
        model: str,
        *,
        completion_kwargs: Mapping[str, Any] | None = None,
        completion_fn: Callable[..., object] | None = None,
        price: TokenPrice | None = None,
        reasoning_history: ReasoningHistory | None = None,
    ) -> None:
        self.model = model
        self.reasoning_history = reasoning_history
        # What `--reasoning-history` decided and why, for the run summary; set by the CLI.
        self.reasoning_decision: dict[str, Any] | None = None
        if price is not None and price.model != model:
            raise ValueError(f"price entry is for {price.model!r}, not {model!r}")
        # An explicit operator price replaces LiteLLM's model-cost map for this
        # model; see `pricing`. The adapter's own figure is still recorded.
        self.price = price
        stripped_kwargs, harness_config = extract_harness_config(completion_kwargs or {})
        self.harness_config: HarnessProviderConfig | None = harness_config
        self.completion_kwargs = stripped_kwargs
        reserved = {"model", "messages", "tools", "tool_choice"}
        if overlap := sorted(reserved & self.completion_kwargs.keys()):
            raise ValueError(f"completion_kwargs contains reserved keys: {overlap}")
        if any(self.completion_kwargs.get(key) for key in (
            "num_retries", "max_retries", "retry_policy", "fallbacks", "context_window_fallback_dict",
        )):
            raise ValueError("provider-managed retries/fallbacks are unsupported; use the harness retry controls")
        self._completion_fn = completion_fn
        # Keyed by the short call ID the harness and the model see. Kept on the
        # adapter rather than on LLMToolCall so the audit artifacts stay free of
        # opaque provider state. Checkpoints persist and restore this map via
        # `export_thought_signatures` / `restore_thought_signatures`; if a
        # Gemini assistant turn still has no recorded signature on replay (e.g.
        # resuming a legacy checkpoint), `_message_payload` attaches
        # `GEMINI_SKIP_THOUGHT_SIGNATURE` to `tool_calls[0]` explicitly because
        # LiteLLM does not inject it automatically.
        self._thought_signatures: dict[str, str] = {}
        # Same keying as `_thought_signatures`: the text of one response's
        # reasoning and its reported token count, under its first call's ID.
        # Only responses that made a call are kept; a response that spent its
        # budget thinking and called nothing is not worth its tokens again.
        # Checkpoints persist and restore this map via
        # `export_reasoning_history` / `restore_reasoning_history` so resumed
        # sessions keep their exact post-resume KV prefix.
        self._reasoning: dict[str, tuple[str, int]] = {}
        # Signed Anthropic `thinking` and `redacted_thinking` content blocks
        # keyed by `calls[0].call_id`. Replayed verbatim onto assistant
        # tool-call messages on Anthropic routes and persisted/restored across
        # checkpoints via `export_thinking_blocks` / `restore_thinking_blocks`.
        self._thinking_blocks: dict[str, list[dict[str, Any]]] = {}

    def export_thought_signatures(
        self,
        active_call_ids: AbstractSet[str] | None = None,
    ) -> dict[str, str]:
        """Export recorded thought signatures, optionally pruned to active call IDs."""
        if active_call_ids is None:
            return dict(self._thought_signatures)
        return {
            call_id: signature
            for call_id, signature in self._thought_signatures.items()
            if call_id in active_call_ids
        }

    def restore_thought_signatures(
        self,
        signatures: Mapping[str, str],
    ) -> None:
        """Restore previously exported thought signatures into this adapter."""
        for call_id, signature in signatures.items():
            if (
                isinstance(call_id, str)
                and call_id
                and isinstance(signature, str)
                and signature
            ):
                self._thought_signatures[call_id] = signature

    def export_reasoning_history(
        self,
        active_call_ids: AbstractSet[str] | None = None,
    ) -> dict[str, tuple[str, int]]:
        """Export recorded reasoning entries, optionally pruned to active call IDs."""
        if active_call_ids is None:
            return {
                call_id: (text, int(tokens))
                for call_id, (text, tokens) in self._reasoning.items()
            }
        return {
            call_id: (text, int(tokens))
            for call_id, (text, tokens) in self._reasoning.items()
            if call_id in active_call_ids
        }

    def restore_reasoning_history(
        self,
        history: Mapping[str, tuple[str, int]] | Mapping[str, Sequence[Any]],
    ) -> None:
        """Restore previously exported reasoning entries into this adapter."""
        for call_id, entry in history.items():
            if (
                not isinstance(call_id, str)
                or not call_id
                or not isinstance(entry, Sequence)
                or isinstance(entry, (str, bytes, bytearray))
                or len(entry) != 2
            ):
                continue
            text, tokens = entry[0], entry[1]
            if (
                isinstance(text, str)
                and text.strip()
                and isinstance(tokens, int)
                and not isinstance(tokens, bool)
                and tokens >= 0
            ):
                self._reasoning[call_id] = (text, tokens)

    def export_thinking_blocks(
        self,
        active_call_ids: AbstractSet[str] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Export recorded Anthropic thinking blocks, optionally pruned to active call IDs."""
        if active_call_ids is None:
            return {
                call_id: copy.deepcopy(blocks)
                for call_id, blocks in self._thinking_blocks.items()
            }
        return {
            call_id: copy.deepcopy(blocks)
            for call_id, blocks in self._thinking_blocks.items()
            if call_id in active_call_ids
        }

    def restore_thinking_blocks(
        self,
        blocks_by_call_id: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> None:
        """Restore previously exported Anthropic thinking blocks into this adapter."""
        for call_id, raw_blocks in blocks_by_call_id.items():
            if not isinstance(call_id, str) or not call_id:
                continue
            normalized = _normalize_thinking_blocks(raw_blocks)
            if normalized:
                self._thinking_blocks[call_id] = normalized

    def prune_thinking_blocks(
        self,
        active_call_ids: AbstractSet[str],
    ) -> None:
        """Drop recorded thinking blocks whose call IDs are no longer in the active prompt."""
        stale = [
            call_id
            for call_id in self._thinking_blocks
            if call_id not in active_call_ids
        ]
        for call_id in stale:
            self._thinking_blocks.pop(call_id, None)

    def _tool_call_payload(
        self,
        call: LLMToolCall,
        *,
        fallback_thought_signature: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": call.call_id,
            "type": "function",
            "function": {
                "name": call.name,
                "arguments": json.dumps(call.arguments),
            },
        }
        signature = self._thought_signatures.get(call.call_id) or fallback_thought_signature
        if signature:
            payload["provider_specific_fields"] = {"thought_signature": signature}
        return payload

    def _messages_payload(self, messages: Sequence[LLMMessage]) -> list[dict[str, Any]]:
        payload = [self._message_payload(message) for message in messages]
        if self.reasoning_history is None:
            return payload
        last_user = max(
            (
                i
                for i, m in enumerate(messages)
                if m.role is MessageRole.USER
                and not _is_synthetic_compaction_user_message(m)
            ),
            default=-1,
        )
        remaining = self.reasoning_history.budget_tokens
        saw_newest = False
        for index in range(len(messages) - 1, last_user, -1):
            message = messages[index]
            stored = self._reasoning.get(message.tool_calls[0].call_id) if message.tool_calls else None
            if stored is None:
                continue
            text, tokens = stored
            is_newest = not saw_newest
            saw_newest = True
            if tokens <= remaining:
                remaining -= tokens
            else:
                # Spent: keep up to the usable budget on the newest step (never
                # shrinking it below `budget_tokens` to `older_head_tokens`);
                # older steps keep a head cut at the same characters-per-token
                # rate, without appending " …" when nothing was truncated.
                keep_tokens = (
                    max(remaining, self.reasoning_history.older_head_tokens)
                    if is_newest
                    else self.reasoning_history.older_head_tokens
                )
                remaining = 0
                if keep_tokens <= 0:
                    continue
                head = len(text) * keep_tokens // max(tokens, 1)
                if head <= 0:
                    continue
                if head < len(text):
                    text = text[:head].rstrip() + " …"
            payload[index]["reasoning_content"] = text
        return payload

    def _is_gemini(self) -> bool:
        return is_gemini_route(self.model)

    def _is_anthropic(self) -> bool:
        return is_anthropic_route(self.model)

    def _is_openai_reasoning_model(self) -> bool:
        route, _ = _model_route_and_name(self.model)
        return route in OPENAI_ROUTES and is_openai_reasoning_model(self.model)

    def _is_openai_gpt5_model(self) -> bool:
        route, _ = _model_route_and_name(self.model)
        return route in OPENAI_ROUTES and is_openai_gpt5_model(self.model)

    def _tool_parameters(self, parameters: Mapping[str, Any]) -> dict[str, Any]:
        if self._is_gemini():
            return _prepare_gemini_tool_parameters(parameters)
        return dict(parameters)

    def _message_payload(self, message: LLMMessage) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": message.role.value}
        content = message.content
        if (content == "" and message.role is MessageRole.ASSISTANT and not message.tool_calls
                and self._is_gemini()):
            # A turn cut off with neither text nor a call goes back as Gemini
            # sent it: without content, which LiteLLM drops. An empty text
            # part has never been sent to Gemini; a user message straight
            # after tool results has, in the banked runs, and was answered.
            content = None
        if content is not None:
            payload["content"] = content
        if message.tool_calls:
            if self._is_anthropic():
                for call in message.tool_calls:
                    stored_blocks = self._thinking_blocks.get(call.call_id)
                    if stored_blocks:
                        payload["thinking_blocks"] = copy.deepcopy(stored_blocks)
                        break
            has_recorded_signature = any(
                bool(self._thought_signatures.get(call.call_id))
                for call in message.tool_calls
            )
            inject_gemini_skip = not has_recorded_signature and self._is_gemini()
            payload["tool_calls"] = [
                self._tool_call_payload(
                    call,
                    fallback_thought_signature=(
                        GEMINI_SKIP_THOUGHT_SIGNATURE
                        if (inject_gemini_skip and idx == 0)
                        else None
                    ),
                )
                for idx, call in enumerate(message.tool_calls)
            ]
        if message.tool_call_id is not None:
            payload["tool_call_id"] = message.tool_call_id
            payload["name"] = message.name
        return payload

    def _apply_anthropic_ephemeral_cache_control(
        self,
        messages_payload: list[dict[str, Any]],
        tools_payload: list[dict[str, Any]],
        options: Mapping[str, Any],
    ) -> None:
        """Inject up to 3 Anthropic ephemeral cache breakpoints (strictly <= 4).

        Breakpoints:
        (a) System prompt (last non-empty ``system`` message)
        (b) Final tool definition (caches all workspace tool schemas)
        (c) Latest non-assistant message tail (rolling prefix cache across tool
            turns without ever mutating historical assistant ``thinking_blocks``)

        Skipped completely if custom ``cache_control`` or
        ``cache_control_injection_points`` is already configured.
        """
        if (
            options.get("cache_control_injection_points") is not None
            or options.get("cache_control") is not None
            or _has_cache_control_in_mapping(options.get("extra_body"))
            or _has_cache_control_in_mapping(messages_payload)
            or _has_cache_control_in_mapping(tools_payload)
        ):
            return
        ephemeral = {"type": "ephemeral"}
        for index in range(len(messages_payload) - 1, -1, -1):
            msg = messages_payload[index]
            if msg.get("role") == "system" and isinstance(msg.get("content"), str) and msg["content"]:
                msg["cache_control"] = dict(ephemeral)
                break
        if tools_payload:
            tools_payload[-1]["cache_control"] = dict(ephemeral)
        for index in range(len(messages_payload) - 1, -1, -1):
            msg = messages_payload[index]
            role = msg.get("role")
            if role == "tool":
                msg["cache_control"] = dict(ephemeral)
                break
            if role == "user" and isinstance(msg.get("content"), str) and msg["content"]:
                msg["cache_control"] = dict(ephemeral)
                break

    def _prepare_request_options(
        self,
        options: dict[str, Any],
        messages_payload: list[dict[str, Any]],
        *,
        max_tokens_override: int | None = None,
        timeout_override: float | None = None,
    ) -> dict[str, Any]:
        options = dict(options)
        options["num_retries"] = 0
        options["max_retries"] = 0
        if max_tokens_override is not None:
            if self._is_openai_reasoning_model():
                options.pop("max_tokens", None)
                options["max_completion_tokens"] = max_tokens_override
            else:
                options["max_tokens"] = max_tokens_override
        elif self._is_openai_reasoning_model() and "max_tokens" in options:
            max_tok = options.pop("max_tokens")
            options.setdefault("max_completion_tokens", max_tok)

        route, _ = _model_route_and_name(self.model)
        if route in OPENAI_ROUTES and options.get("reasoning_effort") is not None:
            if (
                self._is_openai_gpt5_model()
                and options.get("reasoning_effort") == "xhigh"
                and not is_openai_gpt5_xhigh_native(self.model)
            ):
                # LiteLLM 1.81.16 only whitelists `xhigh` on `gpt-5.1-codex-max`
                # and `gpt-5.2*`. Forward via `extra_body` so newer GPT-5.x models
                # (e.g. `gpt-5.4`) send `"reasoning_effort": "xhigh"` cleanly.
                effort = options.pop("reasoning_effort")
                _remove_allowed_openai_param(options, "reasoning_effort")
                existing_extra = options.get("extra_body")
                merged_extra = dict(existing_extra) if isinstance(existing_extra, Mapping) else {}
                merged_extra.setdefault("reasoning_effort", effort)
                options["extra_body"] = merged_extra
            else:
                _ensure_allowed_openai_param(options, "reasoning_effort")

        if self._is_anthropic():
            options = normalize_anthropic_thinking_options(
                self.model,
                options,
                strict_max_tokens=False,
            )
            if anthropic_thinking_enabled(None, options):
                # Legacy unsigned checkpoint resume guard: Anthropic rejects
                # `thinking` when the active tool loop contains an assistant
                # `tool_use` turn without `thinking_blocks`, and rejects
                # disabling `thinking` if any assistant turn DOES carry
                # `thinking_blocks`.
                any_assistant_has_thinking = any(
                    msg.get("role") == "assistant" and bool(msg.get("thinking_blocks"))
                    for msg in messages_payload
                )
                last_user_idx = max(
                    (
                        idx
                        for idx, msg in enumerate(messages_payload)
                        if msg.get("role") == "user"
                    ),
                    default=-1,
                )
                missing_thinking_on_tool_turn = any(
                    msg.get("role") == "assistant"
                    and bool(msg.get("tool_calls"))
                    and not msg.get("thinking_blocks")
                    for msg in messages_payload[last_user_idx + 1 :]
                )
                if missing_thinking_on_tool_turn and not any_assistant_has_thinking:
                    options.pop("thinking", None)
                    options.pop("output_config", None)
                    # LiteLLM 1.81.16 injects `"thinking": None` onto the wire
                    # if `"thinking"` remains in `allowed_openai_params` without
                    # a `thinking` kwarg; strip it cleanly as well.
                    _remove_allowed_openai_param(options, "thinking")

        if timeout_override is not None:
            configured = options.get("timeout")
            options["timeout"] = (
                min(float(configured), timeout_override)
                if isinstance(configured, (int, float))
                else timeout_override
            )
        return options

    def _is_loopback_endpoint(self) -> bool:
        """Return True iff `api_base` or `base_url` parses to an explicit loopback/local host."""
        for key in ("api_base", "base_url"):
            raw_base = self.completion_kwargs.get(key)
            if not isinstance(raw_base, str) or not raw_base.strip():
                continue
            candidate = raw_base.strip()
            try:
                parsed = urlparse(
                    candidate if "://" in candidate else f"http://{candidate}"
                )
            except ValueError:
                continue
            host = (parsed.hostname or "").strip().lower().rstrip(".")
            if host in _LOOPBACK_HOSTS or (
                host.endswith(".local") and len(host) > len(".local")
            ):
                return True
        return False

    def _is_zero_cost_local_endpoint(self, hidden: object = None) -> bool:
        """Return True when the endpoint is local/self-hosted so $0.00 cost is genuine."""
        if self._is_loopback_endpoint():
            return True
        model_route = self.model.partition("/")[0].strip().lower()
        if model_route in _LOCAL_ZERO_COST_ROUTES:
            return True
        custom_provider = _value(hidden, "custom_llm_provider")
        if (
            isinstance(custom_provider, str)
            and custom_provider.strip().lower() in _LOCAL_ZERO_COST_ROUTES
        ):
            return True
        return False

    def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[LLMToolDefinition],
        *,
        tool_choice: str = "auto",
        max_tokens_override: int | None = None,
        timeout_override: float | None = None,
    ) -> ProviderResponse:
        completion = self._completion_fn
        if completion is None:
            try:
                import litellm
                from litellm import completion
                _configure_litellm_runtime_quiet(litellm)
                if litellm.num_retries:
                    raise ProviderError("global LiteLLM retries must be disabled", metadata=ProviderFailureMetadata(kind=ProviderFailureKind.AUTH))
            except ImportError as error:  # pragma: no cover - environment dependent
                raise ProviderError(
                    "LiteLLMProvider requires the optional 'agent' dependency",
                    metadata=ProviderFailureMetadata(kind=ProviderFailureKind.AUTH),
                ) from error
        # Merged into a copy: the stored options are the user's, and an
        # override applies to this one request only.
        messages_payload = self._messages_payload(messages)
        tools_payload = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": self._tool_parameters(tool.parameters),
                },
            }
            for tool in tools
        ]
        options = self._prepare_request_options(
            self.completion_kwargs,
            messages_payload,
            max_tokens_override=max_tokens_override,
            timeout_override=timeout_override,
        )
        if self._is_anthropic():
            self._apply_anthropic_ephemeral_cache_control(
                messages_payload,
                tools_payload,
                options,
            )
        try:
            response = completion(
                model=self.model,
                messages=messages_payload,
                tools=tools_payload,
                tool_choice=tool_choice,
                **options,
            )
        except Exception as error:
            if (
                not isinstance(error, ProviderError)
                and _client_timeout(error)
                and self._is_loopback_endpoint()
            ):
                raise ProviderTransientError(
                    f"provider request failed: {ProviderFailureKind.CAPACITY.value}",
                    metadata=ProviderFailureMetadata(
                        kind=ProviderFailureKind.CAPACITY,
                        retryable=True,
                        exception_type=type(error).__name__,
                        evidence_source="adapter",
                        response_state="unknown",
                    ),
                ) from error
            raise normalized_provider_error(error) from error
        choices = _value(response, "choices")
        if not choices:
            raise ValueError("LLM provider returned no choices")
        finish_reason = _value(choices[0], "finish_reason")
        raw_message = _value(choices[0], "message")
        calls: list[LLMToolCall] = []
        saw_thought_signature = False
        for raw_call in _value(raw_message, "tool_calls", ()) or ():
            function = _value(raw_call, "function")
            call_id = _value(raw_call, "id")
            name = _value(function, "name")
            if not isinstance(call_id, str) or not call_id.strip():
                if finish_reason == "length":
                    continue
                raise ValueError("tool call is missing a non-empty ID")
            call_id, thought_signature = _split_thought_signature(call_id)
            if thought_signature is None:
                thought_signature = _value(
                    _value(raw_call, "provider_specific_fields") or {},
                    "thought_signature",
                )
            if isinstance(thought_signature, str) and thought_signature:
                saw_thought_signature = True
            if not isinstance(name, str) or not name.strip():
                if finish_reason == "length":
                    continue
                raise ValueError("tool call is missing a non-empty function name")
            raw_arguments = _value(function, "arguments", "{}")
            arguments, parse_error = _parse_tool_arguments(raw_arguments)
            if parse_error is not None:
                if finish_reason == "length":
                    # Partial JSON cut off at max_tokens cannot execute; omitting
                    # the truncated call lets orchestrator truncation recovery
                    # fire while keeping billed usage/cost and finish_reason.
                    continue
                arguments = _malformed_arguments_payload(raw_arguments, parse_error)
            assert arguments is not None
            if isinstance(thought_signature, str) and thought_signature:
                self._thought_signatures[call_id] = thought_signature
            calls.append(
                LLMToolCall(
                    call_id=call_id,
                    name=name,
                    arguments=arguments,
                )
            )
        raw_usage = _value(response, "usage")
        prompt_tokens = _value(raw_usage, "prompt_tokens")
        completion_tokens = _value(raw_usage, "completion_tokens")
        total_tokens = _value(raw_usage, "total_tokens")
        # Two spellings for one number. Gemini reports it under
        # prompt_tokens_details; the Anthropic-shaped backends report
        # cache_read_input_tokens. Either way it is part of prompt_tokens
        # already, so it is recorded beside the total and never added to it.
        cached_tokens = _value(
            _value(raw_usage, "prompt_tokens_details") or {}, "cached_tokens"
        )
        if cached_tokens is None:
            cached_tokens = _value(raw_usage, "cache_read_input_tokens")
        # One spelling covers every backend that reports it — Gemini, the
        # Anthropic thinking models, the OpenAI reasoning models, xAI. Like the
        # cached count it is a subset of a total already recorded, here of the
        # completion tokens, so it is kept beside output_tokens and never added.
        reasoning_tokens = _value(
            _value(raw_usage, "completion_tokens_details") or {},
            "reasoning_tokens",
        )
        hidden = _value(response, "_hidden_params", {}) or {}
        response_cost = _value(hidden, "response_cost")
        reported_cost = float(response_cost) if response_cost is not None else None
        cost, cost_source = reported_cost, ("provider_reported" if reported_cost is not None else None)
        nonzero_tokens = (int(prompt_tokens or 0) + int(completion_tokens or 0)) > 0
        if (
            self.price is None
            and reported_cost == 0.0
            and nonzero_tokens
            and not self._is_zero_cost_local_endpoint(hidden)
        ):
            # Cloud model returned $0.00 for non-zero token usage without an explicit
            # price table (e.g. model absent from LiteLLM's cost map). Preserve
            # provider_reported_cost_usd=0.0 for provenance but treat cost as unknown.
            cost, cost_source = None, None
        if self.price is not None:
            table_cost = priced_cost(
                self.price,
                int(prompt_tokens) if prompt_tokens is not None else None,
                int(completion_tokens) if completion_tokens is not None else None,
                int(cached_tokens) if cached_tokens is not None else None,
            )
            # Without both token counts the table cannot price the response;
            # the reported figure, if any, is then the only known cost (unless
            # it is a bogus $0.00 from an unpriced cloud model).
            if table_cost is not None:
                cost, cost_source = table_cost, "price_table"
            elif (
                reported_cost == 0.0
                and nonzero_tokens
                and not self._is_zero_cost_local_endpoint(hidden)
            ):
                cost, cost_source = None, None
        usage = None
        if any(
            value is not None
            for value in (
                prompt_tokens,
                completion_tokens,
                total_tokens,
                cached_tokens,
                reasoning_tokens,
                response_cost,
            )
        ):
            usage = ProviderUsage(
                input_tokens=(
                    int(prompt_tokens) if prompt_tokens is not None else None
                ),
                output_tokens=(
                    int(completion_tokens)
                    if completion_tokens is not None
                    else None
                ),
                total_tokens=(
                    int(total_tokens) if total_tokens is not None else None
                ),
                cached_input_tokens=(
                    int(cached_tokens) if cached_tokens is not None else None
                ),
                reasoning_output_tokens=(
                    int(reasoning_tokens) if reasoning_tokens is not None else None
                ),
                cost_usd=cost,
                cost_source=cost_source,
                provider_reported_cost_usd=reported_cost,
            )
        content = _value(raw_message, "content")
        if isinstance(content, str) and "<|" in content:
            if not calls and _INVOKE_TOOL_MARKER in content:
                recovered_calls, cleaned = recover_leaked_tool_calls(content)
                if recovered_calls:
                    calls.extend(recovered_calls)
                content = (cleaned or None) if calls else cleaned
            else:
                cleaned = _CONTROL_TOKEN_RE.sub("", content).strip()
                content = (cleaned or None) if calls else cleaned
        reasoning_text = _value(raw_message, "reasoning_content")
        if self.reasoning_history is not None and calls and isinstance(reasoning_text, str) and reasoning_text.strip():
            # Without a reported count, about four characters per token.
            count = int(reasoning_tokens) if reasoning_tokens is not None else len(reasoning_text) // 4 + 1
            self._reasoning[calls[0].call_id] = (reasoning_text, count)
        if calls:
            raw_thinking_blocks = _value(raw_message, "thinking_blocks")
            if raw_thinking_blocks is None:
                raw_thinking_blocks = _value(
                    _value(raw_message, "provider_specific_fields") or {},
                    "thinking_blocks",
                )
            normalized_thinking_blocks = _normalize_thinking_blocks(raw_thinking_blocks)
            if normalized_thinking_blocks:
                self._thinking_blocks[calls[0].call_id] = normalized_thinking_blocks
        if content is None and not calls:
            # Gemini cut off at max_output_tokens while thinking returns no
            # text and no call. Kept as an empty turn, the orchestrator's
            # truncation recovery runs and the response's usage is recorded;
            # an assistant message with neither would fail validation and,
            # with it, the node, leaving a billed response unpriced.
            content = ""
        thinking_state, thinking_text, thinking_tokens = _observe_response_thinking(
            raw_message,
            reasoning_tokens=reasoning_tokens,
            saw_thought_signature=saw_thought_signature,
        )
        return ProviderResponse(
            message=LLMMessage(
                role=MessageRole.ASSISTANT,
                content=content,
                tool_calls=tuple(calls),
            ),
            metadata=ObservedProviderResponseMetadata(
                provider_id=(
                    _value(hidden, "custom_llm_provider")
                    or self.model.partition("/")[0]
                ),
                model_id=_value(response, "model") or self.model,
                response_id=_value(response, "id"),
                finish_reason=finish_reason,
                usage=usage,
                thinking_state=thinking_state,
                thinking_text=thinking_text,
                thinking_tokens=thinking_tokens,
            ),
        )
