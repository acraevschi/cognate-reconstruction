"""Comprehensive mocked wire-contract & E2E orchestrator tests for OpenAI and Anthropic providers.

All tests run strictly offline against installed LiteLLM (`litellm.completion`) with
mocked HTTP transports and synthetic credentials — zero live API calls are made.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import litellm
import openai
import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent import provider_config
from cognate_reconstruction.agent.family_orchestrator import FamilySessionOrchestrator
from cognate_reconstruction.agent.providers.litellm_provider import (
    ANTHROPIC_THINKING_BUDGETS,
    LiteLLMProvider,
    anthropic_thinking_enabled,
    is_anthropic_route,
    is_gemini_route,
    is_openai_reasoning_model,
    openai_requires_unit_temperature,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    LLMToolDefinition,
    MessageRole,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    default_workspace_tool_registry,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.traversal.checkpoint import (
    CheckpointStore,
    FamilyCheckpoint,
)
from cognate_reconstruction.workspace import FamilyWorkspace

REPO_ROOT = Path(__file__).resolve().parents[2]


def _http_json_response(payload: dict[str, Any]):
    raw = json.dumps(payload).encode("utf-8")

    class _Response:
        def __init__(self) -> None:
            self._buf = io.BytesIO(raw)

        def read(self, *args: Any, **kwargs: Any) -> bytes:
            return self._buf.read(*args, **kwargs)

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *_: Any) -> bool:
            return False

    return _Response()


def _find_cache_control_paths(value: Any, path: str = "$") -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    if isinstance(value, dict):
        if "cache_control" in value:
            found.append((path, value["cache_control"]))
        for key, item in value.items():
            found.extend(_find_cache_control_paths(item, f"{path}.{key}"))
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            found.extend(_find_cache_control_paths(item, f"{path}[{idx}]"))
    return found


def _make_mini_10concept_wordlist(dataset_id: str = "mini_provider_e2e") -> WordlistInput:
    taxa = tuple(TaxonSpec(taxon_id=t, origin="attested") for t in ("A", "B", "C", "D"))
    words = (
        ("C001", ("p", "a", "t", "a")),
        ("C002", ("k", "a", "l", "a")),
        ("C003", ("m", "a", "n", "u")),
        ("C004", ("t", "i", "n", "a")),
        ("C005", ("s", "o", "l", "o")),
        ("C006", ("p", "u", "r", "a")),
        ("C007", ("k", "e", "t", "e")),
        ("C008", ("m", "i", "l", "a")),
        ("C009", ("n", "a", "p", "a")),
        ("C010", ("l", "o", "k", "u")),
    )
    concepts = tuple(cid for cid, _ in words)
    forms = tuple(
        InputForm(
            form_id=f"F_{taxon}_{cid}_01",
            taxon_id=taxon,
            concept_id=cid,
            segments=segs,
        )
        for cid, segs in words
        for taxon in ("A", "B", "C", "D")
    )
    return WordlistInput(
        dataset_id=dataset_id,
        taxa=taxa,
        concept_ids=concepts,
        forms=forms,
    )


def _infer_args(*extra: str) -> Any:
    return cli._parser().parse_args(
        [
            "infer",
            "--input",
            "unused.json",
            *extra,
        ]
    )


# ---------------------------------------------------------------------------
# PART 1: OpenAI CLI, Preflight, .env Lookup, Temperature, Reasoning History,
#         and Installed LiteLLM Wire-Contract Tests
# ---------------------------------------------------------------------------


def test_openai_models_cli_headers_and_dotenv_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`openai-models` sends Bearer auth header (no key in URL) and resolves `.env` fallback."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("OPENAI_API_KEY=sk-test-openai-from-dotenv\n", encoding="utf-8")
    monkeypatch.setattr(provider_config, "_DEFAULT_DOTENV_PATHS", (dotenv_file,))

    captured_requests: list[Any] = []

    def fake_urlopen(request: Any, timeout: float = 30):
        captured_requests.append(request)
        return _http_json_response(
            {
                "object": "list",
                "data": [
                    {"id": "gpt-5.4", "object": "model"},
                    {"id": "o4-mini", "object": "model"},
                    {"id": "gpt-4o", "object": "model"},
                ],
            }
        )

    monkeypatch.setattr(cli, "urlopen", fake_urlopen)
    args = cli._parser().parse_args(["openai-models"])
    args.handler(args)

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.full_url == f"{cli.DEFAULT_OPENAI_BASE}/models"
    assert "sk-test-openai-from-dotenv" not in req.full_url
    headers_lower = {k.lower(): v for k, v in req.header_items()}
    assert headers_lower["authorization"] == "Bearer sk-test-openai-from-dotenv"
    assert headers_lower["accept"] == "application/json"

    out_lines = capsys.readouterr().out.strip().splitlines()
    assert out_lines == ["gpt-5.4", "o4-mini", "gpt-4o"]


def test_openai_preset_routing_preflight_api_base_and_sweep_choices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--preset openai` routes bare models, runs preflight unless `--no-preflight`, and joins sweep."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-env")
    preflight_calls: list[tuple[str, str]] = []

    def fake_openai_models(api_base: str, api_key: str) -> tuple[str, ...]:
        preflight_calls.append((api_base, api_key))
        return ("gpt-5.4", "o4-mini", "gpt-4o")

    monkeypatch.setattr(cli, "_openai_models", fake_openai_models)

    # 1. Bare model -> openai/<model>, preflight succeeds, default api_base omitted from options
    provider, _, public, _ = cli._provider_and_configuration(
        _infer_args("--preset", "openai", "--model", "gpt-5.4", "--reasoning-effort", "high")
    )
    assert provider.model == "openai/gpt-5.4"
    assert "api_base" not in provider.completion_kwargs
    assert provider.completion_kwargs["api_key"] == "sk-test-openai-env"
    assert public["preset"] == "openai"
    assert public["api_base"] == cli.DEFAULT_OPENAI_BASE
    assert preflight_calls == [(cli.DEFAULT_OPENAI_BASE, "sk-test-openai-env")]

    # 2. Missing model fails preflight cleanly
    with pytest.raises(ValueError, match="is not served by the OpenAI API"):
        cli._provider_and_configuration(
            _infer_args("--preset", "openai", "--model", "gpt-99-nonexistent")
        )

    # 3. --no-preflight bypasses _openai_models and preserves azure/ prefix + custom api_base
    preflight_calls.clear()
    azure_provider, _, _, _ = cli._provider_and_configuration(
        _infer_args(
            "--preset",
            "openai",
            "--model",
            "azure/gpt-5.4",
            "--api-base",
            "https://my-azure.openai.azure.com/v1/",
            "--no-preflight",
        )
    )
    assert preflight_calls == []
    assert azure_provider.model == "azure/gpt-5.4"
    assert azure_provider.completion_kwargs["api_base"] == "https://my-azure.openai.azure.com/v1"

    # 4. Already prefixed openai/ is not double-prefixed
    prefixed_provider, _, _, _ = cli._provider_and_configuration(
        _infer_args("--preset", "openai", "--model", "openai/o4-mini", "--no-preflight")
    )
    assert prefixed_provider.model == "openai/o4-mini"

    # 5. OpenAI rejects unsupported reasoning-effort='max' fast
    with pytest.raises(ValueError, match="OpenAI does not support --reasoning-effort 'max'"):
        cli._provider_and_configuration(
            _infer_args(
                "--preset", "openai", "--model", "gpt-5.4", "--reasoning-effort", "max", "--no-preflight"
            )
        )

    # 6. run-benchmark parser accepts --preset openai
    sweep_args = cli._parser().parse_args(
        [
            "run-benchmark",
            "--benchmark",
            "unused.json",
            "--model",
            "gpt-5.4",
            "--out-dir",
            "out",
            "--preset",
            "openai",
        ]
    )
    assert sweep_args.preset == "openai"


def test_openai_temperature_defaults_and_strict_reasoning_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenAI reasoning models default to temperature=1.0 and fail fast on invalid overrides."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-temp")

    # Unit temperature required by default for o-series and strict gpt-5 models
    for model, effort in [
        ("o1", None),
        ("o3", None),
        ("o4-mini", "high"),
        ("o4-future", "medium"),
        ("gpt-5", None),
        ("gpt-5.4", None),
        ("gpt-5.4", "high"),
        ("gpt-5.1", "high"),
        ("gpt-5.2", "xhigh"),
    ]:
        cli_flags = ["--preset", "openai", "--model", model, "--no-preflight"]
        if effort is not None:
            cli_flags += ["--reasoning-effort", effort]
        provider, _, public, _ = cli._provider_and_configuration(_infer_args(*cli_flags))
        assert provider.completion_kwargs["temperature"] == 1.0, (model, effort)
        assert public["temperature"] == 1.0

        # Explicit non-1.0 temperature fails fast with clear ValueError
        with pytest.raises(ValueError, match="requires temperature=1.0"):
            cli._provider_and_configuration(_infer_args(*cli_flags, "--temperature", "0.2"))

    # Non-reasoning / flexible OpenAI models keep default 0.1 and allow custom temperatures
    for model, effort in [
        ("gpt-4o", None),
        ("gpt-5-chat-latest", None),
        ("gpt-5.1", None),
        ("gpt-5.1", "none"),
        ("gpt-5.2", "none"),
    ]:
        cli_flags = ["--preset", "openai", "--model", model, "--no-preflight"]
        if effort is not None:
            cli_flags += ["--reasoning-effort", effort]
        provider, _, public, _ = cli._provider_and_configuration(_infer_args(*cli_flags))
        assert provider.completion_kwargs["temperature"] == cli.DEFAULT_TEMPERATURE
        assert public["temperature"] == cli.DEFAULT_TEMPERATURE

        custom_provider, _, _, _ = cli._provider_and_configuration(
            _infer_args(*cli_flags, "--temperature", "0.3")
        )
        assert custom_provider.completion_kwargs["temperature"] == 0.3

    # Backward-compatible 2-arg call signature of _resolved_temperature unchanged
    assert cli._resolved_temperature(None, "gemini") == 1.0
    assert cli._resolved_temperature(None, "lm-studio") == 0.1
    assert cli._resolved_temperature(None, "unsloth-studio") == 0.1
    assert cli._resolved_temperature(None, None) == 0.1
    assert is_openai_reasoning_model("openai/o4-future") is True
    assert is_openai_reasoning_model("openai/gpt-5.4") is True
    assert is_openai_reasoning_model("openai/gpt-4o") is False
    assert openai_requires_unit_temperature("openai/gpt-5.4", "high") is True


def test_openai_reasoning_history_auto_clean_drop_without_warning_and_local_presets_untouched(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--preset openai` drops reasoning cleanly with zero stderr warning while local presets keep template inspection."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-rh")

    # Default (auto default)
    provider_default, _, _, _ = cli._provider_and_configuration(
        _infer_args("--preset", "openai", "--model", "gpt-5.4", "--no-preflight")
    )
    err_default = capsys.readouterr().err
    assert err_default == ""
    assert provider_default.reasoning_history is None
    assert provider_default.reasoning_decision == {
        "requested": "auto (default)",
        "reason": "OpenAI cloud API manages reasoning server-side",
        "mode": "drop",
    }

    # Explicit --reasoning-history auto
    provider_auto, _, _, _ = cli._provider_and_configuration(
        _infer_args(
            "--preset", "openai", "--model", "o4-mini", "--reasoning-history", "auto", "--no-preflight"
        )
    )
    err_auto = capsys.readouterr().err
    assert err_auto == ""
    assert provider_auto.reasoning_decision == {
        "requested": "auto",
        "reason": "OpenAI cloud API manages reasoning server-side",
        "mode": "drop",
    }

    # Verify --preset lm-studio and --preset unsloth-studio STILL run template fallback/warning!
    for local_preset in ("lm-studio", "unsloth-studio"):
        local_provider, _, _, _ = cli._provider_and_configuration(
            _infer_args("--preset", local_preset, "--model", "local-qwen", "--no-preflight")
        )
        local_err = capsys.readouterr().err
        assert "no chat template to read" in local_err
        assert local_provider.reasoning_decision["reason"] == "no chat template to read (pass --chat-template)"


def test_openai_wire_transform_through_installed_litellm_for_novel_models() -> None:
    """Verify actual installed LiteLLM OpenAI wire translation for gpt-5.4 (high/xhigh), o4-mini, o4-future, and tool_choice='none'."""
    captured_requests: list[dict[str, Any]] = []

    def fake_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(
            {"url": str(request.url), "headers": dict(request.headers), "body": body}
        )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 180,
                    "total_tokens": 1380,
                    "prompt_tokens_details": {"cached_tokens": 900},
                    "completion_tokens_details": {"reasoning_tokens": 120},
                },
            },
            request=request,
        )

    fake_client = openai.OpenAI(
        api_key="sk-test-wire",
        http_client=httpx.Client(transport=httpx.MockTransport(fake_handler)),
    )
    all_35_defs = default_workspace_tool_registry().definitions()
    assert len(all_35_defs) == 35
    msgs = (
        LLMMessage(role=MessageRole.SYSTEM, content="System prompt"),
        LLMMessage(role=MessageRole.USER, content="Analyze wordlist"),
    )

    # 1. openai/gpt-5.4 with reasoning_effort='xhigh' (bypasses LiteLLM 1.81.16 narrow whitelist via extra_body)
    p_gpt54 = LiteLLMProvider(
        "openai/gpt-5.4",
        completion_kwargs={
            "api_key": "sk-test-wire",
            "temperature": 1.0,
            "max_tokens": 8192,
            "reasoning_effort": "xhigh",
            "client": fake_client,
        },
    )
    resp_gpt54 = p_gpt54.complete(msgs, all_35_defs, tool_choice="none")
    req_gpt54 = captured_requests[-1]["body"]
    assert req_gpt54["model"] == "gpt-5.4"
    assert req_gpt54["max_completion_tokens"] == 8192
    assert "max_tokens" not in req_gpt54
    assert req_gpt54["reasoning_effort"] == "xhigh"
    assert req_gpt54["temperature"] == 1.0
    assert req_gpt54["tool_choice"] == "none"
    assert len(req_gpt54["tools"]) == 35
    assert resp_gpt54.metadata.usage is not None
    assert resp_gpt54.metadata.usage.cached_input_tokens == 900
    assert resp_gpt54.metadata.usage.reasoning_output_tokens == 120

    # 2. Novel openai/o4-future NOT in LiteLLM's static open_ai_chat_completion_models!
    assert "o4-future" not in litellm.open_ai_chat_completion_models
    p_o4_future = LiteLLMProvider(
        "openai/o4-future",
        completion_kwargs={
            "api_key": "sk-test-wire",
            "temperature": 1.0,
            "max_tokens": 4096,
            "reasoning_effort": "high",
            "client": fake_client,
        },
    )
    p_o4_future.complete(msgs, all_35_defs[:2], max_tokens_override=6000)
    req_o4_future = captured_requests[-1]["body"]
    assert req_o4_future["model"] == "o4-future"
    assert req_o4_future["max_completion_tokens"] == 6000
    assert "max_tokens" not in req_o4_future
    assert req_o4_future["reasoning_effort"] == "high"
    assert req_o4_future["temperature"] == 1.0
    # Verify completion_kwargs was not mutated in place
    assert p_o4_future.completion_kwargs["max_tokens"] == 4096

    # 3. Known openai/o4-mini with reasoning_effort='high'
    p_o4_mini = LiteLLMProvider(
        "openai/o4-mini",
        completion_kwargs={
            "api_key": "sk-test-wire",
            "temperature": 1.0,
            "max_tokens": 5000,
            "reasoning_effort": "high",
            "client": fake_client,
        },
    )
    p_o4_mini.complete(msgs, all_35_defs[:2])
    req_o4_mini = captured_requests[-1]["body"]
    assert req_o4_mini["max_completion_tokens"] == 5000
    assert "max_tokens" not in req_o4_mini
    assert req_o4_mini["reasoning_effort"] == "high"

    # 4. CLI-built provider (--preset openai --model gpt-5.4 --reasoning-effort xhigh) through real LiteLLM
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OPENAI_API_KEY", "sk-test-wire")
        cli_prov, _, _, _ = cli._provider_and_configuration(
            _infer_args(
                "--preset",
                "openai",
                "--model",
                "gpt-5.4",
                "--reasoning-effort",
                "xhigh",
                "--no-preflight",
            )
        )
        cli_prov.completion_kwargs["client"] = fake_client
        cli_prov.complete(msgs, all_35_defs[:2])
    req_cli_gpt54 = captured_requests[-1]["body"]
    assert req_cli_gpt54["model"] == "gpt-5.4"
    assert req_cli_gpt54["reasoning_effort"] == "xhigh"
    assert req_cli_gpt54["temperature"] == 1.0


# ---------------------------------------------------------------------------
# PART 2: Anthropic CLI, Preflight, .env Lookup, Temperature, Thinking,
#         Prompt Caching, Signed thinking_blocks, and Compaction Wire Tests
# ---------------------------------------------------------------------------


def test_anthropic_models_cli_headers_and_dotenv_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`anthropic-models` sends x-api-key + anthropic-version headers (zero key in URL) and supports `.env`."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text("ANTHROPIC_API_KEY=sk-ant-test-from-dotenv\n", encoding="utf-8")
    monkeypatch.setattr(provider_config, "_DEFAULT_DOTENV_PATHS", (dotenv_file,))

    captured_requests: list[Any] = []

    def fake_urlopen(request: Any, timeout: float = 30):
        captured_requests.append(request)
        return _http_json_response(
            {
                "data": [
                    {"id": "claude-opus-4-6", "type": "model"},
                    {"id": "claude-sonnet-4-6", "type": "model"},
                    {"id": "claude-sonnet-4-5-20250929", "type": "model"},
                ]
            }
        )

    monkeypatch.setattr(cli, "urlopen", fake_urlopen)
    args = cli._parser().parse_args(["anthropic-models"])
    args.handler(args)

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.full_url == f"{cli.DEFAULT_ANTHROPIC_BASE}/models?limit=1000"
    assert "sk-ant-test-from-dotenv" not in req.full_url
    headers_lower = {k.lower(): v for k, v in req.header_items()}
    assert headers_lower["x-api-key"] == "sk-ant-test-from-dotenv"
    assert headers_lower["anthropic-version"] == "2023-06-01"
    assert headers_lower["accept"] == "application/json"

    out_lines = capsys.readouterr().out.strip().splitlines()
    assert out_lines == [
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "claude-sonnet-4-5-20250929",
    ]


def test_anthropic_preset_routing_preflight_api_base_and_seed_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`--preset anthropic` routes prefixes, runs preflight, strips `/v1` on custom api_base, and rejects seed."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-env")
    preflight_calls: list[tuple[str, str]] = []

    def fake_anthropic_models(api_base: str, api_key: str) -> tuple[str, ...]:
        preflight_calls.append((api_base, api_key))
        return ("claude-sonnet-4-6", "claude-opus-4-6")

    monkeypatch.setattr(cli, "_anthropic_models", fake_anthropic_models)

    # 1. Bare model -> anthropic/<model>, default api_base omitted from LiteLLM options
    provider, _, public, _ = cli._provider_and_configuration(
        _infer_args("--preset", "anthropic", "--model", "claude-sonnet-4-6")
    )
    assert provider.model == "anthropic/claude-sonnet-4-6"
    assert "api_base" not in provider.completion_kwargs
    assert provider.completion_kwargs["api_key"] == "sk-ant-test-env"
    assert public["preset"] == "anthropic"
    assert public["api_base"] == cli.DEFAULT_ANTHROPIC_BASE
    assert preflight_calls == [(cli.DEFAULT_ANTHROPIC_BASE, "sk-ant-test-env")]

    # 2. Unknown model rejected by preflight
    with pytest.raises(ValueError, match="is not served by the Anthropic API"):
        cli._provider_and_configuration(
            _infer_args("--preset", "anthropic", "--model", "claude-unknown-99")
        )

    # 3. Custom --api-base strips trailing /v1 so LiteLLM sends .../v1/messages (not /v1/v1/messages)
    preflight_calls.clear()
    custom_provider, _, custom_public, _ = cli._provider_and_configuration(
        _infer_args(
            "--preset",
            "anthropic",
            "--model",
            "claude-sonnet-4-6",
            "--api-base",
            "https://proxy.example.com/v1/",
            "--no-preflight",
        )
    )
    assert preflight_calls == []
    assert custom_provider.completion_kwargs["api_base"] == "https://proxy.example.com"
    assert custom_public["api_base"] == "https://proxy.example.com/v1"

    # 4. Explicit bedrock/ and vertex_ai/ prefixes preserved and classified cleanly
    for explicit in (
        "anthropic/claude-sonnet-4-6",
        "bedrock/anthropic.claude-sonnet-4-6-v1",
        "vertex_ai/claude-sonnet-4-6",
    ):
        p, _, _, _ = cli._provider_and_configuration(
            _infer_args("--preset", "anthropic", "--model", explicit, "--no-preflight")
        )
        assert p.model == explicit
        assert is_anthropic_route(p.model) is True
        assert is_gemini_route(p.model) is False
    assert is_gemini_route("vertex_ai/gemini-2.5-pro") is True
    assert is_anthropic_route("vertex_ai/gemini-2.5-pro") is False

    # 5. Seed rejected in provider_config and run-benchmark
    seed_cfg = tmp_path / "seed_cfg.json"
    seed_cfg.write_text(json.dumps({"seed": 42}), encoding="utf-8")
    with pytest.raises(ValueError, match="Anthropic API does not support 'seed'"):
        cli._provider_and_configuration(
            _infer_args(
                "--preset",
                "anthropic",
                "--model",
                "claude-sonnet-4-6",
                "--provider-config",
                str(seed_cfg),
                "--no-preflight",
            )
        )
    sweep_args = cli._parser().parse_args(
        [
            "run-benchmark",
            "--benchmark",
            "unused.json",
            "--model",
            "claude-sonnet-4-6",
            "--out-dir",
            str(tmp_path),
            "--preset",
            "anthropic",
            "--provider-seed-base",
            "1",
        ]
    )
    assert sweep_args.preset == "anthropic"
    with pytest.raises(ValueError, match="cannot be honoured by the Anthropic API"):
        cli._command_run_benchmark(sweep_args)


def test_anthropic_temperature_thinking_budget_and_reasoning_history_guards(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Anthropic temperature=1.0 rule, max_tokens > budget_tokens check, and reasoning-history guards."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-guards")

    # 1. Thinking active -> temperature defaults to 1.0; explicit != 1.0 raises ValueError
    p_high, _, pub_high, _ = cli._provider_and_configuration(
        _infer_args(
            "--preset",
            "anthropic",
            "--model",
            "claude-sonnet-4-6",
            "--reasoning-effort",
            "high",
            "--no-preflight",
        )
    )
    assert p_high.completion_kwargs["temperature"] == 1.0
    assert pub_high["temperature"] == 1.0
    assert p_high.completion_kwargs["thinking"] == {"type": "adaptive"}
    assert p_high.completion_kwargs["output_config"] == {"effort": "high"}
    assert "reasoning_effort" not in p_high.completion_kwargs

    with pytest.raises(ValueError, match="Anthropic requires temperature=1.0"):
        cli._provider_and_configuration(
            _infer_args(
                "--preset",
                "anthropic",
                "--model",
                "claude-sonnet-4-6",
                "--reasoning-effort",
                "high",
                "--temperature",
                "0.3",
                "--no-preflight",
            )
        )

    # 2. Thinking configured via provider_config also forces temperature=1.0 and validates max_tokens > budget
    cfg_thinking = tmp_path / "anth_thinking.json"
    cfg_thinking.write_text(
        json.dumps({"thinking": {"type": "enabled", "budget_tokens": 4096}, "max_tokens": 8192}),
        encoding="utf-8",
    )
    p_cfg, _, _, _ = cli._provider_and_configuration(
        _infer_args(
            "--preset",
            "anthropic",
            "--model",
            "claude-sonnet-4-5-20250929",
            "--provider-config",
            str(cfg_thinking),
            "--no-preflight",
        )
    )
    assert p_cfg.completion_kwargs["temperature"] == 1.0
    assert anthropic_thinking_enabled(None, p_cfg.completion_kwargs) is True

    cfg_bad_max = tmp_path / "anth_bad_max.json"
    cfg_bad_max.write_text(
        json.dumps({"thinking": {"type": "enabled", "budget_tokens": 4096}, "max_tokens": 4096}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Anthropic requires max_tokens"):
        cli._provider_and_configuration(
            _infer_args(
                "--preset",
                "anthropic",
                "--model",
                "claude-sonnet-4-5-20250929",
                "--provider-config",
                str(cfg_bad_max),
                "--no-preflight",
            )
        )

    # 3. Without thinking (or --reasoning-effort none): temperature defaults to 0.1 and custom temp allowed
    p_no_think, _, _, _ = cli._provider_and_configuration(
        _infer_args(
            "--preset",
            "anthropic",
            "--model",
            "claude-sonnet-4-6",
            "--reasoning-effort",
            "none",
            "--no-preflight",
        )
    )
    assert p_no_think.completion_kwargs["temperature"] == cli.DEFAULT_TEMPERATURE
    assert "reasoning_effort" not in p_no_think.completion_kwargs
    assert "thinking" not in p_no_think.completion_kwargs

    p_custom_temp, _, _, _ = cli._provider_and_configuration(
        _infer_args(
            "--preset",
            "anthropic",
            "--model",
            "claude-sonnet-4-6",
            "--temperature",
            "0.25",
            "--no-preflight",
        )
    )
    assert p_custom_temp.completion_kwargs["temperature"] == 0.25

    # 4. --reasoning-history auto drops cleanly with zero stderr warning; keep raises ValueError
    capsys.readouterr()
    for anth_model in ("claude-sonnet-4-6", "vertex_ai/claude-sonnet-4-6"):
        p_rh, _, _, _ = cli._provider_and_configuration(
            _infer_args(
                "--preset",
                "anthropic",
                "--model",
                anth_model,
                "--reasoning-history",
                "auto",
                "--no-preflight",
            )
        )
        assert capsys.readouterr().err == ""
        assert p_rh.reasoning_decision == {
            "requested": "auto",
            "reason": "Anthropic keeps signed thinking blocks",
            "mode": "drop",
        }
        with pytest.raises(ValueError, match="Anthropic keeps signed thinking blocks"):
            cli._provider_and_configuration(
                _infer_args(
                    "--preset",
                    "anthropic",
                    "--model",
                    anth_model,
                    "--reasoning-history",
                    "keep",
                    "--no-preflight",
                )
            )


def test_anthropic_wire_transform_cache_control_thinking_blocks_novel_model_and_35_tool_compaction() -> None:
    """Exercise installed LiteLLM's Anthropic HTTP path end-to-end with mocked httpx transport.

    Verifies:
    - <= 4 ephemeral cache_control breakpoints (system, tools[34], latest non-assistant tail)
      without ever mutating assistant thinking_blocks;
    - Custom cache_control_injection_points skips auto-injection;
    - Signed `thinking` + `redacted_thinking` blocks round-trip verbatim across tool turns;
    - Novel Claude model ID (`anthropic/claude-sonnet-4-7`) works with thinking & zero leaked keys;
    - `--reasoning-effort none` does not trigger LiteLLM 1.81.16's AttributeError crash;
    - Custom `api_base` override posts to `.../v1/messages` (not `.../v1/v1/messages`);
    - `tool_choice="none"` compaction succeeds cleanly with all 35 real workspace tools;
    - Legacy unsigned tool-call resume omits `thinking` instead of triggering Anthropic 400.
    """
    captured_wire: list[dict[str, Any]] = []
    canned_responses: list[dict[str, Any]] = []

    def fake_post(url: str, headers: dict[str, Any] | None = None, data: str | None = None, timeout: Any = None, **kwargs: Any) -> httpx.Response:
        body = json.loads(data) if isinstance(data, str) else data
        captured_wire.append({"url": url, "headers": dict(headers or {}), "body": body})
        resp_payload = canned_responses.pop(0)
        return httpx.Response(200, json=resp_payload, request=httpx.Request("POST", url))

    mock_http = MagicMock(spec=litellm.llms.custom_httpx.http_handler.HTTPHandler)
    mock_http.post.side_effect = fake_post

    all_35_defs = default_workspace_tool_registry().definitions()
    assert len(all_35_defs) == 35
    first_tool_name = all_35_defs[0].name

    with patch("litellm.llms.anthropic.chat.handler._get_httpx_client", return_value=mock_http):
        # 1. Turn 1 + Turn 2 + Compaction (tool_choice='none') on claude-sonnet-4-6
        p = LiteLLMProvider(
            "anthropic/claude-sonnet-4-6",
            completion_kwargs={
                "api_key": "sk-ant-test-wire",
                "temperature": 1.0,
                "reasoning_effort": "high",
            },
        )
        canned_responses.extend(
            [
                {
                    "id": "msg_t1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "Inspecting sound correspondences across taxa.",
                            "signature": "sig_turn1_verified_hmac",
                        },
                        {
                            "type": "redacted_thinking",
                            "data": "opaque_redacted_turn1_blob",
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_01",
                            "name": first_tool_name,
                            "input": {},
                        },
                    ],
                    "stop_reason": "tool_use",
                    "usage": {
                        "input_tokens": 120,
                        "cache_creation_input_tokens": 4500,
                        "cache_read_input_tokens": 0,
                        "output_tokens": 220,
                    },
                },
                {
                    "id": "msg_t2",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [
                        {"type": "text", "text": '{"rev": 0, "immediate_next_steps": ["continue"]}'}
                    ],
                    "stop_reason": "end_turn",
                    "usage": {
                        "input_tokens": 80,
                        "cache_creation_input_tokens": 300,
                        "cache_read_input_tokens": 4500,
                        "output_tokens": 90,
                    },
                },
            ]
        )

        msg_sys = LLMMessage(role=MessageRole.SYSTEM, content="System instructions")
        msg_user = LLMMessage(role=MessageRole.USER, content="Reconstruct family")
        r1 = p.complete((msg_sys, msg_user), all_35_defs, tool_choice="auto")

        # Verify Turn 1 wire body
        w1 = captured_wire[-1]
        assert w1["url"] == "https://api.anthropic.com/v1/messages"
        assert w1["body"]["thinking"] == {"type": "adaptive"}
        assert w1["body"]["output_config"] == {"effort": "high"}
        assert "reasoning_effort" not in w1["body"]
        cc1 = _find_cache_control_paths(w1["body"])
        assert len(cc1) == 3
        assert len(cc1) <= 4
        assert dict(cc1) == {
            "$.system[0]": {"type": "ephemeral"},
            "$.tools[34]": {"type": "ephemeral"},
            "$.messages[0].content[0]": {"type": "ephemeral"},
        }
        assert p.export_thinking_blocks() == {
            "toolu_01": [
                {
                    "type": "thinking",
                    "thinking": "Inspecting sound correspondences across taxa.",
                    "signature": "sig_turn1_verified_hmac",
                },
                {
                    "type": "redacted_thinking",
                    "data": "opaque_redacted_turn1_blob",
                },
            ]
        }

        # Turn 2: Phase-A compaction with tool_choice="none" and all 35 real tools!
        msg_tool = LLMMessage(
            role=MessageRole.TOOL,
            content='{"ok": true}',
            tool_call_id="toolu_01",
            name=first_tool_name,
        )
        msg_compact_req = LLMMessage(
            role=MessageRole.USER,
            content="[COMPACTION_REQUEST] Return JSON notebook only.",
        )
        r2 = p.complete(
            (msg_sys, msg_user, r1.message, msg_tool, msg_compact_req),
            all_35_defs,
            tool_choice="none",
        )
        assert r2.metadata.usage is not None
        assert r2.metadata.usage.cached_input_tokens == 4500

        w2 = captured_wire[-1]
        assert w2["body"]["tool_choice"] == {"type": "none"}
        assert len(w2["body"]["tools"]) == 35
        assert w2["body"]["tools"][34]["cache_control"] == {"type": "ephemeral"}
        # Historical assistant turn preserves signed thinking + redacted_thinking untouched (and has NO cache_control!)
        assistant_blocks = w2["body"]["messages"][1]["content"]
        assert assistant_blocks[0] == {
            "type": "thinking",
            "thinking": "Inspecting sound correspondences across taxa.",
            "signature": "sig_turn1_verified_hmac",
        }
        assert assistant_blocks[1] == {
            "type": "redacted_thinking",
            "data": "opaque_redacted_turn1_blob",
        }
        assert assistant_blocks[2]["type"] == "tool_use"
        assert assistant_blocks[2]["id"] == "toolu_01"
        assert all("cache_control" not in blk for blk in assistant_blocks)
        cc2 = _find_cache_control_paths(w2["body"])
        assert len(cc2) == 3
        assert len(cc2) <= 4
        assert dict(cc2)["$.system[0]"] == {"type": "ephemeral"}
        assert dict(cc2)["$.tools[34]"] == {"type": "ephemeral"}
        assert dict(cc2)["$.messages[2].content[1]"] == {"type": "ephemeral"}

        # 2. Novel Claude model ID (not in LiteLLM 1.81.16 static map!) + custom api_base override
        canned_responses.append(
            {
                "id": "msg_47",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-7",
                "content": [{"type": "text", "text": "novel ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 50, "output_tokens": 20},
            }
        )
        p_novel = LiteLLMProvider(
            "anthropic/claude-sonnet-4-7",
            completion_kwargs={
                "api_key": "sk-ant-test-wire",
                "api_base": "https://proxy.example.com",
                "temperature": 1.0,
                "reasoning_effort": "high",
            },
        )
        p_novel.complete((msg_sys, msg_user), all_35_defs[:2])
        w_novel = captured_wire[-1]
        assert w_novel["url"] == "https://proxy.example.com/v1/messages"
        assert w_novel["body"]["thinking"] == {
            "type": "enabled",
            "budget_tokens": ANTHROPIC_THINKING_BUDGETS["high"],
        }
        assert w_novel["body"]["max_tokens"] > ANTHROPIC_THINKING_BUDGETS["high"]
        assert "reasoning_effort" not in w_novel["body"]

        # 3. reasoning_effort="none" must NOT trigger LiteLLM 1.81.16 AttributeError
        canned_responses.append(
            {
                "id": "msg_none",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "no thinking ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 40, "output_tokens": 10},
            }
        )
        p_none = LiteLLMProvider(
            "anthropic/claude-sonnet-4-6",
            completion_kwargs={
                "api_key": "sk-ant-test-wire",
                "temperature": 0.1,
                "reasoning_effort": "none",
            },
        )
        p_none.complete((msg_sys, msg_user), all_35_defs[:2])
        assert "thinking" not in captured_wire[-1]["body"]
        assert "reasoning_effort" not in captured_wire[-1]["body"]

        # 4. Custom cache_control_injection_points skips automatic cache_control injection
        canned_responses.append(
            {
                "id": "msg_custom_cc",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "custom cc ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 40, "output_tokens": 10},
            }
        )
        p_custom_cc = LiteLLMProvider(
            "anthropic/claude-sonnet-4-6",
            completion_kwargs={
                "api_key": "sk-ant-test-wire",
                "temperature": 0.1,
                "cache_control_injection_points": [{"location": "message", "role": "system"}],
            },
        )
        p_custom_cc.complete((msg_sys, msg_user), all_35_defs[:2])
        # LiteLLM itself applies the user's single `role=system` injection point,
        # while our auto-injector skips adding `tools[-1]` and `messages[-1]`!
        assert _find_cache_control_paths(captured_wire[-1]["body"]) == [
            ("$.system[0]", {"type": "ephemeral"})
        ]

        # 5. Legacy unsigned checkpoint replay omits `thinking` instead of failing 400
        canned_responses.append(
            {
                "id": "msg_legacy",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "legacy resumed ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 40, "output_tokens": 10},
            }
        )
        p_legacy = LiteLLMProvider(
            "anthropic/claude-sonnet-4-6",
            completion_kwargs={
                "api_key": "sk-ant-test-wire",
                "temperature": 1.0,
                "reasoning_effort": "high",
            },
        )
        unsigned_assistant = LLMMessage(
            role=MessageRole.ASSISTANT,
            content=None,
            tool_calls=(
                LLMToolCall(call_id="legacy_call_1", name=first_tool_name, arguments={}),
            ),
        )
        legacy_tool = LLMMessage(
            role=MessageRole.TOOL,
            content='{"ok": true}',
            tool_call_id="legacy_call_1",
            name=first_tool_name,
        )
        p_legacy.complete((msg_sys, msg_user, unsigned_assistant, legacy_tool), all_35_defs[:2])
        assert "thinking" not in captured_wire[-1]["body"]
        assert "output_config" not in captured_wire[-1]["body"]


# ---------------------------------------------------------------------------
# PART 3: Strict Checkpoint Round-Trip, E2E Mocked FamilySessionOrchestrator
#         (Anthropic + OpenAI), and Zero configuration_sha256 Drift Gate
# ---------------------------------------------------------------------------


def test_checkpoint_provider_thinking_blocks_strict_roundtrip_and_legacy_compat(
    tmp_path: Path,
) -> None:
    """Verify strict-mode Pydantic round-trip (JSON + model_dump + json-mode dump) & legacy loading."""
    wl = _make_mini_10concept_wordlist("ckpt_thinking_blocks")
    ws = FamilyWorkspace(wl)
    provider = LiteLLMProvider("anthropic/claude-sonnet-4-6")
    sample_blocks = {
        "toolu_keep": [
            {"type": "thinking", "thinking": "Chain of thought", "signature": "sig_1"},
            {"type": "redacted_thinking", "data": "enc_data_1"},
        ],
        "toolu_stale": [
            {"type": "thinking", "thinking": "Old turn", "signature": "sig_old"},
        ],
    }
    provider.restore_thinking_blocks(sample_blocks)

    orch = FamilySessionOrchestrator(provider, ws, run_id="run-tb")
    orch._messages.append(
        LLMMessage(
            role=MessageRole.ASSISTANT,
            content=None,
            tool_calls=(
                LLMToolCall(call_id="toolu_keep", name="survey_node_dossier", arguments={"node_id": "Root"}),
            ),
        )
    )
    orch._messages.append(
        LLMMessage(
            role=MessageRole.TOOL,
            content='{"ok": true}',
            tool_call_id="toolu_keep",
            name="survey_node_dossier",
        )
    )
    ws_ckpt = orch.export_workspace_checkpoint_state()
    # Export prunes stale call IDs not in active prompt!
    assert list(ws_ckpt.provider_thinking_blocks.keys()) == ["toolu_keep"]
    assert ws_ckpt.provider_thinking_blocks["toolu_keep"] == sample_blocks["toolu_keep"]

    cp = FamilyCheckpoint(
        run_id="run-tb",
        input_sha256="a" * 64,
        configuration_sha256="b" * 64,
        normalized_tree_sha256="c" * 64,
    ).with_workspace_session(ws_ckpt)

    # All 3 Pydantic strict=True round-trip modes must pass!
    from_json = FamilyCheckpoint.model_validate_json(cp.model_dump_json())
    from_dump = FamilyCheckpoint.model_validate(cp.model_dump())
    assert from_json.workspace_session is not None
    assert from_dump.workspace_session is not None
    assert from_json.workspace_session.provider_thinking_blocks == {
        "toolu_keep": sample_blocks["toolu_keep"]
    }
    assert from_dump.workspace_session.provider_thinking_blocks == {
        "toolu_keep": sample_blocks["toolu_keep"]
    }

    # CheckpointStore disk save + load + legacy JSON lacking provider_thinking_blocks
    ckpt_path = tmp_path / "checkpoint.json"
    store = CheckpointStore(ckpt_path)
    store.save(cp)
    loaded = store.load()
    assert loaded.workspace_session is not None
    assert loaded.workspace_session.provider_thinking_blocks == {
        "toolu_keep": sample_blocks["toolu_keep"]
    }

    raw_legacy = json.loads(ckpt_path.read_text(encoding="utf-8"))
    del raw_legacy["workspace_session"]["provider_thinking_blocks"]
    ckpt_path.write_text(json.dumps(raw_legacy), encoding="utf-8")
    loaded_legacy = store.load()
    assert loaded_legacy.workspace_session is not None
    assert loaded_legacy.workspace_session.provider_thinking_blocks == {}


def test_e2e_family_orchestrator_anthropic_multiturn_resume_compaction_finalize(
    tmp_path: Path,
) -> None:
    """Full mocked E2E Anthropic orchestrator run: parallel calls -> thinking replay -> checkpoint --resume -> compaction -> finalize."""
    wl = _make_mini_10concept_wordlist("e2e_anthropic_family")
    ws = FamilyWorkspace(wl)
    ckpt_store = CheckpointStore(tmp_path / "anthropic_checkpoint.json")

    wire_log: list[dict[str, Any]] = []
    phase_state: dict[str, Any] = {"step": 0, "h_ab": None, "h_root": None}

    def _anth_json_resp(
        msg_id: str,
        content_blocks: list[dict[str, Any]],
        *,
        stop_reason: str,
        input_tokens: int,
        cache_read: int,
        cache_create: int,
        output_tokens: int,
    ) -> dict[str, Any]:
        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": content_blocks,
            "stop_reason": stop_reason,
            "usage": {
                "input_tokens": input_tokens,
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": cache_create,
                "output_tokens": output_tokens,
            },
        }

    def _extract_tool_results(body: dict[str, Any]) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        for msg in body.get("messages", []):
            if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                for blk in msg["content"]:
                    if isinstance(blk, dict) and blk.get("type") == "tool_result":
                        try:
                            results[blk["tool_use_id"]] = json.loads(blk["content"])
                        except Exception:
                            pass
        return results

    def fake_anth_post(url: str, headers: dict[str, Any] | None = None, data: str | None = None, timeout: Any = None, **kwargs: Any) -> httpx.Response:
        body = json.loads(data) if isinstance(data, str) else data
        wire_log.append({"url": url, "body": body})
        # Every single Anthropic request stays strictly <= 4 cache_control breakpoints!
        cc = _find_cache_control_paths(body)
        assert len(cc) <= 4, f"Too many cache_control breakpoints: {cc}"
        assert body["tools"][-1]["cache_control"] == {"type": "ephemeral"}
        assert len(body["tools"]) == 35

        tool_results = _extract_tool_results(body)
        phase_state["step"] += 1
        step = phase_state["step"]

        if step == 1:
            # Turn 1: Parallel tool calls (survey_node_dossier + propose_clade) with signed thinking + redacted_thinking
            payload = _anth_json_resp(
                "msg_step1",
                [
                    {
                        "type": "thinking",
                        "thinking": "Turn 1: surveying Root and proposing Proto_AB clade.",
                        "signature": "sig_e2e_turn1",
                    },
                    {"type": "redacted_thinking", "data": "redacted_e2e_turn1"},
                    {
                        "type": "tool_use",
                        "id": "toolu_t1_survey",
                        "name": "survey_node_dossier",
                        "input": {"node_id": "Root"},
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_t1_clade",
                        "name": "propose_clade",
                        "input": {
                            "rationale": "Group A and B into Proto_AB clade.",
                            "parent_id": "Root",
                            "children": ["A", "B"],
                            "proposed_node_id": "Proto_AB",
                        },
                    },
                ],
                stop_reason="tool_use",
                input_tokens=400,
                cache_read=0,
                cache_create=3500,
                output_tokens=260,
            )
        elif step == 2:
            # Turn 2: Verify Turn 1 signed thinking_blocks replayed verbatim!
            asst_t1 = body["messages"][1]["content"]
            assert asst_t1[0]["signature"] == "sig_e2e_turn1"
            assert asst_t1[1] == {"type": "redacted_thinking", "data": "redacted_e2e_turn1"}
            payload = _anth_json_resp(
                "msg_step2",
                [
                    {
                        "type": "thinking",
                        "thinking": "Turn 2: assembling Proto_AB proto-lexicon.",
                        "signature": "sig_e2e_turn2",
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_t2_asm_ab",
                        "name": "test_proto_assembly",
                        "input": {
                            "node_id": "Proto_AB",
                            "residue_policy": "retain_from_witness",
                            "residue_witness_child_id": "A",
                        },
                    },
                ],
                stop_reason="tool_use",
                input_tokens=200,
                cache_read=3500,
                cache_create=500,
                output_tokens=180,
            )
        elif step == 3:
            # Turn 3 (AFTER checkpoint --resume on fresh LiteLLMProvider!):
            # Verify BOTH Turn 1 & Turn 2 signed thinking blocks survived disk checkpoint --resume!
            assert body["messages"][1]["content"][0]["signature"] == "sig_e2e_turn1"
            assert body["messages"][1]["content"][1]["data"] == "redacted_e2e_turn1"
            assert body["messages"][3]["content"][0]["signature"] == "sig_e2e_turn2"
            h_ab = tool_results["toolu_t2_asm_ab"]["result"]["hypothesis_id"]
            phase_state["h_ab"] = h_ab
            payload = _anth_json_resp(
                "msg_step3",
                [
                    {
                        "type": "thinking",
                        "thinking": "Turn 3 (post-resume): commit Proto_AB and assemble Root.",
                        "signature": "sig_e2e_turn3",
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_t3_commit_ab",
                        "name": "commit_node_proto_lexicon",
                        "input": {
                            "rationale": "Commit Proto_AB proto-lexicon with exact reflexes.",
                            "node_id": "Proto_AB",
                            "hypothesis_id": h_ab,
                        },
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_t3_asm_root",
                        "name": "test_proto_assembly",
                        "input": {
                            "node_id": "Root",
                            "residue_policy": "retain_from_witness",
                            "residue_witness_child_id": "C",
                        },
                    },
                ],
                stop_reason="tool_use",
                input_tokens=150,
                cache_read=4000,
                cache_create=400,
                output_tokens=210,
            )
        elif step == 4:
            # Turn 4: Commit Root AND request voluntary milestone compaction!
            h_root = tool_results["toolu_t3_asm_root"]["result"]["hypothesis_id"]
            phase_state["h_root"] = h_root
            payload = _anth_json_resp(
                "msg_step4",
                [
                    {
                        "type": "thinking",
                        "thinking": "Turn 4: commit Root and compact before finalization.",
                        "signature": "sig_e2e_turn4",
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_t4_commit_root",
                        "name": "commit_node_proto_lexicon",
                        "input": {
                            "rationale": "Commit Root proto-lexicon with exact reflexes.",
                            "node_id": "Root",
                            "hypothesis_id": h_root,
                        },
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_t4_compact",
                        "name": "compact_context",
                        "input": {
                            "rationale": "Proto_AB and Root committed; compact before finalization.",
                            "phase_completed": "all_nodes_committed",
                        },
                    },
                ],
                stop_reason="tool_use",
                input_tokens=150,
                cache_read=4400,
                cache_create=350,
                output_tokens=200,
            )
        elif step == 5:
            # Phase A compaction request: attempt 0 uses KV-cache-safe tool_choice={"type": "auto"} with all 35 tools!
            assert body["tool_choice"] == {"type": "auto"}
            assert len(body["tools"]) == 35
            # Current workspace rev after propose_clade(1), commit Proto_AB(2), commit Root(3) = 3
            notebook_json = json.dumps(
                {
                    "rev": 3,
                    "active_hypotheses_in_flight": [
                        "Proto_AB and Root proto-lexicons committed with exact reflexes"
                    ],
                    "ruled_out_ideas": [],
                    "open_concept_puzzles": [],
                    "immediate_next_steps": [
                        "Invoke finalize_reconstruction to complete the family session"
                    ],
                }
            )
            payload = _anth_json_resp(
                "msg_step5_compact",
                [{"type": "text", "text": notebook_json}],
                stop_reason="end_turn",
                input_tokens=120,
                cache_read=4750,
                cache_create=200,
                output_tokens=110,
            )
        elif step == 6:
            # Post-compaction Turn 5: Prompt was reset to 4 messages (system + 3 non-system messages)!
            assert len(body["messages"]) == 3
            assert body["tool_choice"] == {"type": "auto"}
            payload = _anth_json_resp(
                "msg_step6_finalize",
                [
                    {
                        "type": "thinking",
                        "thinking": "All nodes committed and verified; finalizing.",
                        "signature": "sig_e2e_turn5_final",
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_t5_finalize",
                        "name": "finalize_reconstruction",
                        "input": {
                            "rationale": "All clades and proto-lexicons committed and verified with zero defects.",
                            "summary_notes": "Mocked E2E Anthropic run converged.",
                        },
                    },
                ],
                stop_reason="tool_use",
                input_tokens=300,
                cache_read=3500,
                cache_create=600,
                output_tokens=160,
            )
        else:
            payload = _anth_json_resp(
                "msg_done",
                [{"type": "text", "text": "Reconstruction finalized."}],
                stop_reason="end_turn",
                input_tokens=100,
                cache_read=4100,
                cache_create=50,
                output_tokens=40,
            )
        return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

    mock_http = MagicMock(spec=litellm.llms.custom_httpx.http_handler.HTTPHandler)
    mock_http.post.side_effect = fake_anth_post

    with patch("litellm.llms.anthropic.chat.handler._get_httpx_client", return_value=mock_http):
        # Phase 1: Run 2 turns, then save checkpoint to disk
        provider1 = LiteLLMProvider(
            "anthropic/claude-sonnet-4-6",
            completion_kwargs={
                "api_key": "sk-ant-test-e2e",
                "temperature": 1.0,
                "reasoning_effort": "high",
            },
        )
        orch1 = FamilySessionOrchestrator(
            provider1,
            ws,
            max_turns=2,
            max_turns_explicit=True,
            run_id="e2e-anthropic",
            run_dir=tmp_path,
        )
        from cognate_reconstruction.agent.orchestrator import AgentLoopLimitError

        with pytest.raises(AgentLoopLimitError):
            orch1.run()
        assert orch1._turn_count == 2
        assert set(provider1.export_thinking_blocks().keys()) == {
            "toolu_t1_survey",
            "toolu_t2_asm_ab",
        }

        cp1 = FamilyCheckpoint(
            run_id="e2e-anthropic",
            input_sha256="a" * 64,
            configuration_sha256="b" * 64,
            normalized_tree_sha256="c" * 64,
        ).with_workspace_session(orch1.export_workspace_checkpoint_state())
        ckpt_store.save(cp1)

        # Phase 2: Resume from disk on a brand-new LiteLLMProvider, run through compaction & finalize!
        loaded_cp = ckpt_store.load()
        assert loaded_cp.workspace_session is not None
        assert set(loaded_cp.workspace_session.provider_thinking_blocks.keys()) == {
            "toolu_t1_survey",
            "toolu_t2_asm_ab",
        }

        provider2 = LiteLLMProvider(
            "anthropic/claude-sonnet-4-6",
            completion_kwargs={
                "api_key": "sk-ant-test-e2e",
                "temperature": 1.0,
                "reasoning_effort": "high",
            },
        )
        post_compaction_exported_blocks: list[dict[str, Any]] = []

        def _on_checkpoint(active_orch: FamilySessionOrchestrator) -> None:
            if active_orch.telemetry.voluntary_compaction_count >= 1:
                post_compaction_exported_blocks.append(
                    active_orch.export_workspace_checkpoint_state().provider_thinking_blocks
                )

        orch2 = FamilySessionOrchestrator.from_workspace_checkpoint_state(
            provider2,
            loaded_cp.workspace_session,
            max_turns=12,
            max_turns_explicit=True,
            checkpoint_callback=_on_checkpoint,
            run_id="e2e-anthropic",
            run_dir=tmp_path,
        )
        res2 = orch2.run()

    assert res2.finalized is True
    assert res2.compaction_telemetry.voluntary_compaction_count == 1
    assert res2.usage_totals.cached_input_tokens > 0
    assert res2.usage_totals.reasoning_output_tokens > 0
    # Immediately after compaction, stale pre-compaction thinking blocks were pruned!
    assert post_compaction_exported_blocks
    assert post_compaction_exported_blocks[0] == {}
    # Only the post-compaction finalization turn's thinking block remains
    assert "toolu_t1_survey" not in provider2.export_thinking_blocks()
    assert "toolu_t2_asm_ab" not in provider2.export_thinking_blocks()
    assert "toolu_t5_finalize" in provider2.export_thinking_blocks()


def test_e2e_family_orchestrator_openai_multiturn_resume_compaction_finalize(
    tmp_path: Path,
) -> None:
    """Full mocked E2E OpenAI (`openai/gpt-5.4`, `xhigh`) orchestrator run: parallel calls -> resume -> compaction -> finalize."""
    wl = _make_mini_10concept_wordlist("e2e_openai_family")
    ws = FamilyWorkspace(wl)
    ckpt_store = CheckpointStore(tmp_path / "openai_checkpoint.json")

    wire_log: list[dict[str, Any]] = []
    phase_state: dict[str, Any] = {"step": 0}

    def _oai_resp(
        resp_id: str,
        *,
        content: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        finish_reason: str = "stop",
        prompt_tokens: int = 3000,
        cached_tokens: int = 2400,
        completion_tokens: int = 220,
        reasoning_tokens: int = 160,
    ) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {
            "id": resp_id,
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gpt-5.4",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        }

    def _tool_results_from_oai(body: dict[str, Any]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for msg in body.get("messages", []):
            if msg.get("role") == "tool" and msg.get("tool_call_id"):
                try:
                    out[msg["tool_call_id"]] = json.loads(msg["content"])
                except Exception:
                    pass
        return out

    def fake_oai_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        wire_log.append(body)
        # Every OpenAI gpt-5.4 request must use max_completion_tokens (not max_tokens), xhigh, temperature=1.0
        assert body["model"] == "gpt-5.4"
        assert body["max_completion_tokens"] == 8192
        assert "max_tokens" not in body
        assert body["reasoning_effort"] == "xhigh"
        assert body["temperature"] == 1.0
        assert len(body["tools"]) == 35

        tool_results = _tool_results_from_oai(body)
        phase_state["step"] += 1
        step = phase_state["step"]

        if step == 1:
            payload = _oai_resp(
                "chatcmpl-1",
                tool_calls=[
                    {
                        "id": "call_oai_survey",
                        "type": "function",
                        "function": {
                            "name": "survey_node_dossier",
                            "arguments": json.dumps({"node_id": "Root"}),
                        },
                    },
                    {
                        "id": "call_oai_clade",
                        "type": "function",
                        "function": {
                            "name": "propose_clade",
                            "arguments": json.dumps(
                                {
                                    "rationale": "Group A and B into Proto_AB clade.",
                                    "parent_id": "Root",
                                    "children": ["A", "B"],
                                    "proposed_node_id": "Proto_AB",
                                }
                            ),
                        },
                    },
                ],
                finish_reason="tool_calls",
                cached_tokens=0,
            )
        elif step == 2:
            payload = _oai_resp(
                "chatcmpl-2",
                tool_calls=[
                    {
                        "id": "call_oai_asm_ab",
                        "type": "function",
                        "function": {
                            "name": "test_proto_assembly",
                            "arguments": json.dumps(
                                {
                                    "node_id": "Proto_AB",
                                    "residue_policy": "retain_from_witness",
                                    "residue_witness_child_id": "A",
                                }
                            ),
                        },
                    }
                ],
                finish_reason="tool_calls",
            )
        elif step == 3:
            h_ab = tool_results["call_oai_asm_ab"]["result"]["hypothesis_id"]
            payload = _oai_resp(
                "chatcmpl-3",
                tool_calls=[
                    {
                        "id": "call_oai_commit_ab",
                        "type": "function",
                        "function": {
                            "name": "commit_node_proto_lexicon",
                            "arguments": json.dumps(
                                {
                                    "rationale": "Commit Proto_AB proto-lexicon.",
                                    "node_id": "Proto_AB",
                                    "hypothesis_id": h_ab,
                                }
                            ),
                        },
                    },
                    {
                        "id": "call_oai_asm_root",
                        "type": "function",
                        "function": {
                            "name": "test_proto_assembly",
                            "arguments": json.dumps(
                                {
                                    "node_id": "Root",
                                    "residue_policy": "retain_from_witness",
                                    "residue_witness_child_id": "C",
                                }
                            ),
                        },
                    },
                ],
                finish_reason="tool_calls",
            )
        elif step == 4:
            h_root = tool_results["call_oai_asm_root"]["result"]["hypothesis_id"]
            payload = _oai_resp(
                "chatcmpl-4",
                tool_calls=[
                    {
                        "id": "call_oai_commit_root",
                        "type": "function",
                        "function": {
                            "name": "commit_node_proto_lexicon",
                            "arguments": json.dumps(
                                {
                                    "rationale": "Commit Root proto-lexicon.",
                                    "node_id": "Root",
                                    "hypothesis_id": h_root,
                                }
                            ),
                        },
                    },
                    {
                        "id": "call_oai_compact",
                        "type": "function",
                        "function": {
                            "name": "compact_context",
                            "arguments": json.dumps(
                                {
                                    "rationale": "Compact after committing Proto_AB and Root.",
                                    "phase_completed": "all_nodes_committed",
                                }
                            ),
                        },
                    },
                ],
                finish_reason="tool_calls",
            )
        elif step == 5:
            assert body["tool_choice"] == "auto"
            assert len(body["tools"]) == 35
            notebook_json = json.dumps(
                {
                    "rev": 3,
                    "active_hypotheses_in_flight": ["Proto_AB and Root committed"],
                    "ruled_out_ideas": [],
                    "open_concept_puzzles": [],
                    "immediate_next_steps": ["Call finalize_reconstruction"],
                }
            )
            payload = _oai_resp("chatcmpl-5-compact", content=notebook_json, finish_reason="stop")
        elif step == 6:
            assert len(body["messages"]) == 4  # system + user + assistant + user
            assert body["tool_choice"] == "auto"
            payload = _oai_resp(
                "chatcmpl-6-final",
                tool_calls=[
                    {
                        "id": "call_oai_finalize",
                        "type": "function",
                        "function": {
                            "name": "finalize_reconstruction",
                            "arguments": json.dumps(
                                {
                                    "rationale": "All nodes committed and verified cleanly.",
                                    "summary_notes": "Mocked E2E OpenAI gpt-5.4 run converged.",
                                }
                            ),
                        },
                    }
                ],
                finish_reason="tool_calls",
            )
        else:
            payload = _oai_resp("chatcmpl-done", content="Finalized.", finish_reason="stop")
        return httpx.Response(200, json=payload, request=request)

    fake_client = openai.OpenAI(
        api_key="sk-test-oai-e2e",
        http_client=httpx.Client(transport=httpx.MockTransport(fake_oai_handler)),
    )

    provider1 = LiteLLMProvider(
        "openai/gpt-5.4",
        completion_kwargs={
            "api_key": "sk-test-oai-e2e",
            "temperature": 1.0,
            "max_tokens": 8192,
            "reasoning_effort": "xhigh",
            "client": fake_client,
        },
    )
    orch1 = FamilySessionOrchestrator(
        provider1,
        ws,
        max_turns=2,
        max_turns_explicit=True,
        run_id="e2e-openai",
        run_dir=tmp_path,
    )
    from cognate_reconstruction.agent.orchestrator import AgentLoopLimitError

    with pytest.raises(AgentLoopLimitError):
        orch1.run()
    assert orch1._turn_count == 2

    cp1 = FamilyCheckpoint(
        run_id="e2e-openai",
        input_sha256="a" * 64,
        configuration_sha256="b" * 64,
        normalized_tree_sha256="c" * 64,
    ).with_workspace_session(orch1.export_workspace_checkpoint_state())
    ckpt_store.save(cp1)

    loaded_cp = ckpt_store.load()
    assert loaded_cp.workspace_session is not None
    provider2 = LiteLLMProvider(
        "openai/gpt-5.4",
        completion_kwargs={
            "api_key": "sk-test-oai-e2e",
            "temperature": 1.0,
            "max_tokens": 8192,
            "reasoning_effort": "xhigh",
            "client": fake_client,
        },
    )
    orch2 = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        provider2,
        loaded_cp.workspace_session,
        max_turns=12,
        max_turns_explicit=True,
        run_id="e2e-openai",
        run_dir=tmp_path,
    )
    res2 = orch2.run()

    assert res2.finalized is True
    assert res2.compaction_telemetry.voluntary_compaction_count == 1
    assert res2.usage_totals.cached_input_tokens > 0
    assert res2.usage_totals.reasoning_output_tokens > 0
    assert any(
        req["tool_choice"] == "auto"
        and any(
            "[COMPACTION_REQUEST" in str(m.get("content", ""))
            for m in req.get("messages", ())
        )
        for req in wire_log
    )


def test_zero_configuration_sha256_drift_runs_6_7_and_8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adding OpenAI and Anthropic presets introduces zero configuration_sha256 drift on Runs 6, 7, 8."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-for-sha-gate")

    args6 = cli._parser().parse_args(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            "unused.json",
            "--preset",
            "gemini",
            "--model",
            "gemini-4-helium",
            "--reasoning-effort",
            "high",
            "--price-table",
            str(REPO_ROOT / "examples" / "pricing" / "gemini-helium.price-table.json"),
            "--compaction-watermark-tokens",
            "500000",
            "--max-total-cost-usd",
            "10.0",
            "--max-tool-calls",
            "500",
            "--timeout",
            "600",
            "--no-preflight",
        ]
    )
    _, digest6, _, comps6 = cli._provider_and_configuration(args6)
    assert digest6.startswith("0e40f901cb28a774")

    args7 = cli._parser().parse_args(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            "unused.json",
            "--preset",
            "gemini",
            "--model",
            "gemini-4-neon",
            "--reasoning-effort",
            "high",
            "--price-table",
            str(REPO_ROOT / "examples" / "pricing" / "gemini-neon.price-table.json"),
            "--compaction-watermark-tokens",
            "500000",
            "--max-total-cost-usd",
            "10.0",
            "--max-tool-calls",
            "500",
            "--timeout",
            "600",
            "--no-preflight",
        ]
    )
    _, digest7, _, comps7 = cli._provider_and_configuration(args7)
    assert digest7.startswith("f7cfd5a67ea8c78a")

    # Verify real on-disk Run 6, Run 7, and Run 8 checkpoints (if present) load cleanly
    # with empty provider_thinking_blocks and bit-for-bit SHA parity!
    def _find_bench_ckpt(run_dir_name: str) -> Path | None:
        for base in (
            REPO_ROOT / "runs" / "bench_10lang_open",
            Path("/Users/acraev/Work/cognate-reconstruction/runs/bench_10lang_open"),
        ):
            cand = base / run_dir_name / "checkpoint.json"
            if cand.is_file():
                return cand
        return None

    run6_path = _find_bench_ckpt("run6_gemini_helium_high_500k_v3")
    run7_path = _find_bench_ckpt("run7_gemini_neon_high_500k_v34")
    run8_path = _find_bench_ckpt("run8_muse_glimmer_1_5_30b_xhigh_500k_v35")
    if run6_path is not None:
        cp6 = CheckpointStore(run6_path).load()
        assert cp6.configuration_sha256 == digest6
        assert cp6.workspace_session is not None
        assert cp6.workspace_session.provider_thinking_blocks == {}
    if run7_path is not None:
        cp7 = CheckpointStore(run7_path).load()
        assert cp7.configuration_sha256 == digest7
        assert cp7.workspace_session is not None
        assert cp7.workspace_session.provider_thinking_blocks == {}
    if run8_path is not None:
        cp8 = CheckpointStore(run8_path).load()
        assert cp8.configuration_sha256.startswith("66e2300fca5f5495")
        assert cp8.workspace_session is not None
        assert cp8.workspace_session.provider_thinking_blocks == {}
        for key, val in cp8.configuration_components.items():
            if key in ("the provider and limit settings", cli.RETRY_COMPONENT):
                continue
            assert comps6.get(key) == val, f"Drift in {key!r} against Run 8"
            assert comps7.get(key) == val, f"Drift in {key!r} against Run 8"
        assert comps6.get(cli.RETRY_COMPONENT) == comps7.get(cli.RETRY_COMPONENT)
