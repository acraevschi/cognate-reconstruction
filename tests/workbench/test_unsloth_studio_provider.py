"""Tests for Unsloth Studio local provider support, Inkling-2-Mini template/config, and reasoning_effort passthrough."""

from __future__ import annotations

import io
import json
import runpy
import sqlite3
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent.provider_config import load_provider_options
from cognate_reconstruction.agent.providers.chat_template import (
    TemplateAnalysisError,
    analyze_template,
    locate_unsloth_studio_template,
    probe_reasoning_consumption,
)
from cognate_reconstruction.agent.providers.litellm_provider import ReasoningHistory

# Minimal Inkling-2-Mini-style template using HF's `{%- generation -%}...{%- endgeneration -%}` tag:
# renders `reasoning_content` inside assistant turns and does not open a new turn after tool results.
INKLING_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- set rendered -%}"
    "{%- if message.role == 'assistant' and message.reasoning_content is defined and message.reasoning_content -%}"
    "<|message_model|><|content_thinking|>{{ message.reasoning_content }}<|end_message|>"
    "{%- endif -%}"
    "{%- if message.content -%}"
    "<|message_{{ message.role }}|><|content_text|>{{ message.content }}<|end_message|>"
    "{%- endif -%}"
    "{%- if message.role == 'assistant' and message.tool_calls -%}"
    "{%- for tc in message.tool_calls -%}"
    "<|message_model|>{{ tc.function.name }}<|content_invoke_tool_json|>"
    "{{ tc.function.arguments | tojson(sort_keys=true, separators=(',', ':')) }}<|end_message|>"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- if message.role == 'assistant' -%}<|content_model_end_sampling|>{%- endif -%}"
    "{%- endset -%}"
    "{%- if message.role == 'assistant' -%}"
    "{%- generation -%}{{- rendered -}}{%- endgeneration -%}"
    "{%- else -%}"
    "{{- rendered -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
)

NEW_TURN_GENERATION_TEMPLATE = (
    INKLING_TEMPLATE
    + "{%- if add_generation_prompt -%}<|message_model|><|content_thinking|>{%- endif -%}"
)


def _http_json_response(payload: dict):
    raw = json.dumps(payload).encode("utf-8")

    class _Response:
        def __init__(self) -> None:
            self._buf = io.BytesIO(raw)

        def read(self, *args, **kwargs):
            return self._buf.read(*args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    return _Response()


def test_analyze_template_supports_hf_generation_tag_for_inkling_style_loop() -> None:
    analysis = analyze_template(INKLING_TEMPLATE)
    assert analysis.consumes_reasoning is True
    assert analysis.new_turn_after_tool is False
    assert analysis.mode == "keep"

    new_turn = analyze_template(NEW_TURN_GENERATION_TEMPLATE)
    assert new_turn.consumes_reasoning is True
    assert new_turn.new_turn_after_tool is True
    assert new_turn.mode == "drop"


def test_locate_unsloth_studio_template_resolves_lmstudio_bare_name_and_hf_hub(tmp_path: Path) -> None:
    # 1. Bare repo name backed by ~/.lmstudio/models/mlx-community/Inkling-2-Mini-oQ4e-mtp
    lm_model = tmp_path / ".lmstudio" / "models" / "mlx-community" / "Inkling-2-Mini-oQ4e-mtp"
    lm_model.mkdir(parents=True)
    (lm_model / "chat_template.jinja").write_text(INKLING_TEMPLATE, encoding="utf-8")

    located_bare = locate_unsloth_studio_template("Inkling-2-Mini-oQ4e-mtp", home=tmp_path)
    assert located_bare.text == INKLING_TEMPLATE
    assert located_bare.source == "mlx-community/Inkling-2-Mini-oQ4e-mtp/chat_template.jinja"
    assert str(tmp_path) not in located_bare.source
    assert located_bare.variables == {}

    located_qualified = locate_unsloth_studio_template(
        "mlx-community/Inkling-2-Mini-oQ4e-mtp", home=tmp_path
    )
    assert located_qualified.source == "mlx-community/Inkling-2-Mini-oQ4e-mtp/chat_template.jinja"

    # 2. Hugging Face hub snapshot layout with refs/main
    hf_repo = tmp_path / ".cache" / "huggingface" / "hub" / "models--ddalcu--Inkling-2-Mini-MLX-8bit"
    snap_old = hf_repo / "snapshots" / "0000old"
    snap_main = hf_repo / "snapshots" / "1111main"
    snap_old.mkdir(parents=True)
    snap_main.mkdir(parents=True)
    (snap_old / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": NEW_TURN_GENERATION_TEMPLATE}), encoding="utf-8"
    )
    (snap_main / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": INKLING_TEMPLATE}), encoding="utf-8"
    )
    refs_dir = hf_repo / "refs"
    refs_dir.mkdir(parents=True)
    (refs_dir / "main").write_text("1111main\n", encoding="utf-8")

    located_hf = locate_unsloth_studio_template("ddalcu/Inkling-2-Mini-MLX-8bit", home=tmp_path)
    assert located_hf.text == INKLING_TEMPLATE
    assert (
        located_hf.source
        == "models--ddalcu--Inkling-2-Mini-MLX-8bit/snapshots/1111main/tokenizer_config.json"
    )
    assert str(tmp_path) not in located_hf.source

    located_hf_bare = locate_unsloth_studio_template("Inkling-2-Mini-MLX-8bit", home=tmp_path)
    assert located_hf_bare.text == INKLING_TEMPLATE
    assert located_hf_bare.source == located_hf.source


def test_locate_unsloth_studio_template_reads_scan_folders_db_readonly(tmp_path: Path) -> None:
    custom_root = tmp_path / "custom_models"
    model_dir = custom_root / "Custom-Repo"
    model_dir.mkdir(parents=True)
    (model_dir / "chat_template.jinja").write_text(INKLING_TEMPLATE, encoding="utf-8")

    db_path = tmp_path / ".unsloth" / "studio" / "studio.db"
    db_path.parent.mkdir(parents=True)
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE scan_folders ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "path TEXT NOT NULL UNIQUE, "
        "created_at TEXT NOT NULL, "
        "recursive INTEGER NOT NULL DEFAULT 0)"
    )
    con.execute(
        "INSERT INTO scan_folders (path, created_at, recursive) VALUES (?, '2026-01-01', 0)",
        (str(custom_root),),
    )
    con.commit()
    con.close()

    located = locate_unsloth_studio_template("Custom-Repo", home=tmp_path)
    assert located.text == INKLING_TEMPLATE
    assert located.source == "Custom-Repo/chat_template.jinja"
    assert str(tmp_path) not in located.source


def test_locate_unsloth_studio_template_errors_on_missing_or_ambiguous_templates(tmp_path: Path) -> None:
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    (root_a / "org1" / "Shared-Name").mkdir(parents=True)
    (root_b / "org2" / "Shared-Name").mkdir(parents=True)
    (root_a / "org1" / "Shared-Name" / "chat_template.jinja").write_text(
        INKLING_TEMPLATE, encoding="utf-8"
    )
    # Identical templates across two roots are NOT ambiguous
    (root_b / "org2" / "Shared-Name" / "chat_template.jinja").write_text(
        INKLING_TEMPLATE, encoding="utf-8"
    )
    same = locate_unsloth_studio_template("Shared-Name", search_roots=[root_a, root_b])
    assert same.source == "org1/Shared-Name/chat_template.jinja"

    # Distinct templates across two roots ARE ambiguous
    (root_b / "org2" / "Shared-Name" / "chat_template.jinja").write_text(
        NEW_TURN_GENERATION_TEMPLATE, encoding="utf-8"
    )
    with pytest.raises(TemplateAnalysisError, match="multiple distinct chat templates"):
        locate_unsloth_studio_template("Shared-Name", search_roots=[root_a, root_b])

    # Missing model raises TemplateAnalysisError
    with pytest.raises(TemplateAnalysisError, match="no chat template found"):
        locate_unsloth_studio_template("Does-Not-Exist", search_roots=[root_a, root_b])


def test_probe_reasoning_consumption_forwards_extra_body() -> None:
    bodies: list[dict] = []

    def fake_post(body: dict) -> dict:
        bodies.append(body)
        has_reasoning = any(m.get("reasoning_content") for m in body["messages"])
        return {"usage": {"prompt_tokens": 100 + (200 if has_reasoning else 0)}}

    result = probe_reasoning_consumption(
        "http://127.0.0.1:8888/v1",
        None,
        "Inkling-2-Mini-oQ4e-mtp",
        extra_body={"enable_tools": False},
        post=fake_post,
    )
    assert result == {
        "prompt_tokens_without": 100,
        "prompt_tokens_with": 300,
        "consumed": True,
    }
    assert len(bodies) == 2
    assert all(body["enable_tools"] is False for body in bodies)


def test_provider_config_allows_disabled_enable_tools_and_refuses_side_channels(tmp_path: Path) -> None:
    safe_cfg = tmp_path / "safe.json"
    safe_cfg.write_text(
        json.dumps(
            {
                "max_tokens": 16384,
                "extra_body": {
                    "enable_tools": False,
                    "enabled_tools": [],
                    "enable_thinking": True,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_provider_options(safe_cfg)
    assert loaded["extra_body"]["enable_tools"] is False
    assert loaded["extra_body"]["enabled_tools"] == []

    for bad_payload, expected_key in (
        ({"extra_body": {"enable_tools": True}}, "extra_body.enable_tools"),
        ({"enable_tools": True}, "enable_tools"),
        ({"extra_body": {"enable_tools": "true"}}, "extra_body.enable_tools"),
        ({"extra_body": {"enable_tools": None}}, "extra_body.enable_tools"),
        (
            {"extra_body": {"enable_tools": False, "enabled_tools": ["web_search"]}},
            "extra_body.enabled_tools",
        ),
        (
            {"extra_body": {"enabled_tools": ["python", "terminal"]}},
            "extra_body.enabled_tools",
        ),
    ):
        bad_cfg = tmp_path / "bad.json"
        bad_cfg.write_text(json.dumps(bad_payload), encoding="utf-8")
        with pytest.raises(ValueError, match="source outside the") as exc_info:
            load_provider_options(bad_cfg)
        assert expected_key in str(exc_info.value)


def test_checked_in_inkling_2_mini_sampling_config_loads() -> None:
    loaded = load_provider_options(Path("examples/sampling/inkling-2-mini.json"))
    assert loaded == {
        "max_tokens": 16384,
        "top_p": 1.0,
        "extra_body": {
            "top_k": 0,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "enable_thinking": True,
            "enable_tools": False,
            "permission_mode": "off",
        },
    }


def _unsloth_infer_args(*extra: str, preflight: bool = False):
    argv = [
        "infer",
        "--input",
        "unused.json",
        "--model",
        "Inkling-2-Mini-oQ4e-mtp",
        "--preset",
        "unsloth-studio",
    ]
    if not preflight:
        argv.append("--no-preflight")
    return cli._parser().parse_args(argv + list(extra))


def test_unsloth_studio_preset_preflight_checks_loaded_status(monkeypatch) -> None:
    monkeypatch.delenv("UNSLOTH_STUDIO_API_KEY", raising=False)
    monkeypatch.delenv("UNSLOTH_STUDIO_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(
        cli,
        "_unsloth_studio_models_payload",
        lambda base, key: (
            {"id": "Inkling-2-Mini-oQ4e-mtp", "loaded": True},
            {"id": "Other-Model-Unloaded", "loaded": False},
        ),
    )
    monkeypatch.setattr(
        cli,
        "locate_unsloth_studio_template",
        lambda model: SimpleNamespace(
            text=INKLING_TEMPLATE,
            source="mlx-community/Inkling-2-Mini-oQ4e-mtp/chat_template.jinja",
            variables={},
        ),
    )
    probed: list[dict] = []

    def fake_probe(base, key, model, *, extra_body=None):
        probed.append({"base": base, "key": key, "model": model, "extra_body": extra_body})
        return {"prompt_tokens_without": 80, "prompt_tokens_with": 320, "consumed": True}

    monkeypatch.setattr(cli, "probe_reasoning_consumption", fake_probe)

    provider, _, public, _ = cli._provider_and_configuration(
        _unsloth_infer_args(preflight=True)
    )
    assert provider.model == "openai/Inkling-2-Mini-oQ4e-mtp"
    assert provider.completion_kwargs["api_base"] == cli.DEFAULT_UNSLOTH_STUDIO_BASE
    assert provider.completion_kwargs["api_key"] == "unsloth-studio"
    assert provider.completion_kwargs["extra_body"] == {"enable_tools": False}
    assert provider.reasoning_history == ReasoningHistory(16000, 200)
    assert public["preset"] == "unsloth-studio"
    assert probed == [
        {
            "base": cli.DEFAULT_UNSLOTH_STUDIO_BASE,
            "key": "unsloth-studio",
            "model": "Inkling-2-Mini-oQ4e-mtp",
            "extra_body": {"enable_tools": False},
        }
    ]

    # Requesting an unloaded model raises a helpful error naming the loaded model(s)
    unloaded_args = cli._parser().parse_args(
        [
            "infer",
            "--input",
            "unused.json",
            "--model",
            "Other-Model-Unloaded",
            "--preset",
            "unsloth-studio",
        ]
    )
    with pytest.raises(ValueError, match="not loaded in Unsloth Studio") as exc_info:
        cli._provider_and_configuration(unloaded_args)
    assert "Inkling-2-Mini-oQ4e-mtp" in str(exc_info.value)

    # Requesting an unknown model lists available models
    missing_args = cli._parser().parse_args(
        [
            "infer",
            "--input",
            "unused.json",
            "--model",
            "Unknown-Model",
            "--preset",
            "unsloth-studio",
        ]
    )
    with pytest.raises(ValueError, match="not reported by Unsloth Studio"):
        cli._provider_and_configuration(missing_args)


def test_unsloth_studio_env_key_resolution_and_convenience_flag(monkeypatch) -> None:
    monkeypatch.delenv("UNSLOTH_STUDIO_API_KEY", raising=False)
    monkeypatch.delenv("UNSLOTH_STUDIO_AUTH_TOKEN", raising=False)

    # Fallback non-secret literal when neither env var is set
    provider, _, _, _ = cli._provider_and_configuration(_unsloth_infer_args())
    assert provider.completion_kwargs["api_key"] == "unsloth-studio"

    # Secondary env var fallback
    monkeypatch.setenv("UNSLOTH_STUDIO_AUTH_TOKEN", "fake-auth-token")
    provider, _, _, _ = cli._provider_and_configuration(_unsloth_infer_args())
    assert provider.completion_kwargs["api_key"] == "fake-auth-token"

    # Primary env var takes precedence over secondary
    monkeypatch.setenv("UNSLOTH_STUDIO_API_KEY", "fake-api-key")
    provider, _, _, _ = cli._provider_and_configuration(_unsloth_infer_args())
    assert provider.completion_kwargs["api_key"] == "fake-api-key"

    # Explicit --api-key-env takes precedence over both
    monkeypatch.setenv("CUSTOM_UNSLOTH_KEY", "fake-custom-key")
    provider, _, _, _ = cli._provider_and_configuration(
        _unsloth_infer_args("--api-key-env", "CUSTOM_UNSLOTH_KEY")
    )
    assert provider.completion_kwargs["api_key"] == "fake-custom-key"

    # Hidden --unsloth-studio convenience flag mirrors --lm-studio
    flag_args = cli._parser().parse_args(
        [
            "infer",
            "--input",
            "unused.json",
            "--model",
            "Inkling-2-Mini-oQ4e-mtp",
            "--unsloth-studio",
            "--no-preflight",
        ]
    )
    provider, _, public, _ = cli._provider_and_configuration(flag_args)
    assert public["preset"] == "unsloth-studio"
    assert provider.completion_kwargs["extra_body"]["enable_tools"] is False

    # --lm-studio and --unsloth-studio are mutually exclusive
    both_args = cli._parser().parse_args(
        [
            "infer",
            "--input",
            "unused.json",
            "--model",
            "m",
            "--lm-studio",
            "--unsloth-studio",
            "--no-preflight",
        ]
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        cli._provider_and_configuration(both_args)

    # `infer --help` formats cleanly (guards against Python 3.11 argparse SUPPRESS group bug)
    with pytest.raises(SystemExit) as help_exit:
        cli._parser().parse_args(["infer", "--help"])
    assert help_exit.value.code == 0


def test_reasoning_effort_sets_allowed_openai_params_and_survives_litellm(monkeypatch) -> None:
    from litellm.utils import get_optional_params

    monkeypatch.delenv("UNSLOTH_STUDIO_API_KEY", raising=False)
    monkeypatch.delenv("UNSLOTH_STUDIO_AUTH_TOKEN", raising=False)

    provider, _, public, _ = cli._provider_and_configuration(
        _unsloth_infer_args(
            "--provider-config",
            "examples/sampling/inkling-2-mini.json",
            "--temperature",
            "1.0",
            "--reasoning-effort",
            "xhigh",
        )
    )
    assert provider.completion_kwargs["reasoning_effort"] == "xhigh"
    assert provider.completion_kwargs["allowed_openai_params"] == ["reasoning_effort"]
    assert provider.completion_kwargs["extra_body"]["enable_tools"] is False
    assert provider.completion_kwargs["extra_body"]["top_k"] == 0
    assert public["reasoning_effort"] == "xhigh"
    assert "allowed_openai_params" not in public

    # Verify LiteLLM accepts the assembled kwargs without UnsupportedParamsError
    litellm_opts = {
        k: v
        for k, v in provider.completion_kwargs.items()
        if k not in ("api_base", "api_key", "timeout")
    }
    optional = get_optional_params(
        model="Inkling-2-Mini-oQ4e-mtp",
        custom_llm_provider="openai",
        **litellm_opts,
    )
    assert optional["reasoning_effort"] == "xhigh"
    assert optional["extra_body"]["enable_tools"] is False

    # Without --reasoning-effort, allowed_openai_params is not added
    plain_args = cli._parser().parse_args(
        [
            "infer",
            "--input",
            "unused.json",
            "--model",
            "local-model",
            "--preset",
            "lm-studio",
            "--no-preflight",
        ]
    )
    plain_provider, _, _, _ = cli._provider_and_configuration(plain_args)
    assert "allowed_openai_params" not in plain_provider.completion_kwargs

    # All 7 Inkling reasoning effort levels parse on infer and run-benchmark
    for level in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        parsed_infer = cli._parser().parse_args(
            ["infer", "--input", "x.json", "--model", "m", "--reasoning-effort", level]
        )
        assert parsed_infer.reasoning_effort == level
        parsed_sweep = cli._parser().parse_args(
            [
                "run-benchmark",
                "--benchmark",
                "b.json",
                "--model",
                "m",
                "--out-dir",
                "/tmp/out",
                "--preset",
                "unsloth-studio",
                "--reasoning-effort",
                level,
            ]
        )
        assert parsed_sweep.preset == "unsloth-studio"
        assert parsed_sweep.reasoning_effort == level


def test_unsloth_studio_models_subcommand(monkeypatch, capsys) -> None:
    captured: dict = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["auth"] = request.get_header("Authorization")
        return _http_json_response(
            {
                "data": [
                    {"id": "Inkling-2-Mini-oQ4e-mtp", "loaded": True},
                    {"id": "Other-Model", "loaded": False},
                ]
            }
        )

    monkeypatch.setenv("UNSLOTH_STUDIO_API_KEY", "fake-list-key")
    monkeypatch.setattr(cli, "urlopen", fake_urlopen)

    args_all = cli._parser().parse_args(["unsloth-studio-models"])
    args_all.handler(args_all)
    assert captured["url"] == "http://127.0.0.1:8888/v1/models"
    assert captured["auth"] == "Bearer fake-list-key"
    assert capsys.readouterr().out.splitlines() == [
        "Inkling-2-Mini-oQ4e-mtp",
        "Other-Model",
    ]

    args_loaded = cli._parser().parse_args(["unsloth-studio-models", "--loaded-only"])
    args_loaded.handler(args_loaded)
    assert capsys.readouterr().out.splitlines() == ["Inkling-2-Mini-oQ4e-mtp"]

    args_verbose = cli._parser().parse_args(["unsloth-studio-models", "--verbose"])
    args_verbose.handler(args_verbose)
    assert capsys.readouterr().out.splitlines() == [
        "Inkling-2-Mini-oQ4e-mtp\tloaded",
        "Other-Model\tunloaded",
    ]


def test_operator_driver_supports_unsloth_studio_preset(tmp_path: Path, monkeypatch, capsys) -> None:
    driver = runpy.run_path("skills/run-cognate-reconstruction/driver.py")
    cmd_run = driver["cmd_run"]
    captured_cmd: list[list[str]] = []
    captured_api: dict = {}

    def fake_models(api_base: str, api_key: str | None = None):
        captured_api["api_base"] = api_base
        captured_api["api_key"] = api_key
        return [
            {"id": "Inkling-2-Mini-oQ4e-mtp", "loaded": True},
            {"id": "Unloaded-Model", "loaded": False},
        ]

    def fake_popen(command, **kwargs):
        captured_cmd.append(command)
        return SimpleNamespace(stdout=iter(()), wait=lambda: 0)

    monkeypatch.setenv("UNSLOTH_STUDIO_API_KEY", "fake-driver-key")
    monkeypatch.setitem(cmd_run.__globals__, "find_python", lambda: "fake-python")
    monkeypatch.setitem(cmd_run.__globals__, "triage", lambda _: None)
    monkeypatch.setitem(cmd_run.__globals__, "unsloth_studio_models", fake_models)
    monkeypatch.setattr(cmd_run.__globals__["subprocess"], "Popen", fake_popen)

    base_kwargs = dict(
        preset="unsloth-studio",
        api_base=None,
        no_autostart=True,
        input="examples/reconstruction_input.json",
        run_dir=str(tmp_path),
        max_turns=8,
        max_tool_calls=16,
        max_run_seconds=120,
        timeout=60,
        max_retries=0,
        retry_backoff_seconds=10.0,
        max_retry_seconds=300.0,
        retry_max_delay_seconds=60.0,
        inventory_protocol="stored-hypothesis",
        provider_config="examples/sampling/inkling-2-mini.json",
        agent_instructions=None,
        max_total_cost_usd=None,
        api_key_env=None,
        reasoning_effort="xhigh",
        temperature=1.0,
        quiet=True,
    )

    # Unloaded model is refused before launching infer
    assert cmd_run(Namespace(model="Unloaded-Model", **base_kwargs)) == 1
    assert not captured_cmd
    assert "not loaded in Unsloth Studio" in capsys.readouterr().err

    # Loaded model launches infer cleanly with --preset unsloth-studio
    assert cmd_run(Namespace(model="Inkling-2-Mini-oQ4e-mtp", **base_kwargs)) == 0
    assert captured_api == {
        "api_base": "http://127.0.0.1:8888/v1",
        "api_key": "fake-driver-key",
    }
    parsed = cli._parser().parse_args(captured_cmd[0][3:])
    assert parsed.preset == "unsloth-studio"
    assert parsed.model == "Inkling-2-Mini-oQ4e-mtp"
    assert parsed.reasoning_effort == "xhigh"
    assert parsed.temperature == 1.0


def test_unsloth_studio_per_slot_watermark_helper(monkeypatch) -> None:
    entries_ref: list[tuple[dict, ...]] = [()]

    monkeypatch.setattr(
        cli,
        "_unsloth_studio_models_payload",
        lambda base, key: entries_ref[0],
    )

    # parallel_slots=4 on 500096 context -> 125024 per slot -> int(125024 * 0.92) = 115022
    entries_ref[0] = (
        {
            "id": "Inkling-2-Mini-oQ4e-mtp",
            "context_length": 500096,
            "parallel_slots": 4,
            "loaded": True,
        },
    )
    assert (
        cli._unsloth_studio_per_slot_watermark(
            cli.DEFAULT_UNSLOTH_STUDIO_BASE,
            None,
            "Inkling-2-Mini-oQ4e-mtp",
        )
        == 115022
    )

    # parallel_slots=1 on 500096 context -> None (standard 400,000 ceiling applies)
    entries_ref[0] = (
        {
            "id": "Inkling-2-Mini-oQ4e-mtp",
            "context_length": 500096,
            "parallel_slots": 1,
            "loaded": True,
        },
    )
    assert (
        cli._unsloth_studio_per_slot_watermark(
            cli.DEFAULT_UNSLOTH_STUDIO_BASE,
            None,
            "Inkling-2-Mini-oQ4e-mtp",
        )
        is None
    )

    # Missing parallel_slots defaults to 1 -> None
    entries_ref[0] = (
        {
            "id": "Inkling-2-Mini-oQ4e-mtp",
            "context_length": 500096,
            "loaded": True,
        },
    )
    assert (
        cli._unsloth_studio_per_slot_watermark(
            cli.DEFAULT_UNSLOTH_STUDIO_BASE,
            None,
            "Inkling-2-Mini-oQ4e-mtp",
        )
        is None
    )

    # Missing context_length -> None
    entries_ref[0] = (
        {
            "id": "Inkling-2-Mini-oQ4e-mtp",
            "parallel_slots": 4,
            "loaded": True,
        },
    )
    assert (
        cli._unsloth_studio_per_slot_watermark(
            cli.DEFAULT_UNSLOTH_STUDIO_BASE,
            None,
            "Inkling-2-Mini-oQ4e-mtp",
        )
        is None
    )

    # Very small per-slot budget clamps to 32,768 floor
    entries_ref[0] = (
        {
            "id": "Inkling-2-Mini-oQ4e-mtp",
            "context_length": 65536,
            "parallel_slots": 4,
            "loaded": True,
        },
    )
    assert (
        cli._unsloth_studio_per_slot_watermark(
            cli.DEFAULT_UNSLOTH_STUDIO_BASE,
            None,
            "Inkling-2-Mini-oQ4e-mtp",
        )
        == 32_768
    )

    # Per-slot budget >= default_ceiling (500,000 >= 400,000) -> None
    entries_ref[0] = (
        {
            "id": "Inkling-2-Mini-oQ4e-mtp",
            "context_length": 1_000_000,
            "parallel_slots": 2,
            "loaded": True,
        },
    )
    assert (
        cli._unsloth_studio_per_slot_watermark(
            cli.DEFAULT_UNSLOTH_STUDIO_BASE,
            None,
            "Inkling-2-Mini-oQ4e-mtp",
        )
        is None
    )


def test_unsloth_studio_dynamic_watermark_and_override_precedence(
    tmp_path: Path, monkeypatch
) -> None:
    from cognate_reconstruction.agent.compaction import (
        DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
        CompactionTelemetry,
        ToolBptState,
    )
    from cognate_reconstruction.schemas.wordlist_input import (
        InputForm,
        TaxonSpec,
        WordlistInput,
    )

    monkeypatch.delenv("UNSLOTH_STUDIO_API_KEY", raising=False)
    monkeypatch.delenv("UNSLOTH_STUDIO_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(
        cli,
        "locate_unsloth_studio_template",
        lambda model: SimpleNamespace(
            text=INKLING_TEMPLATE,
            source="mlx-community/Inkling-2-Mini-oQ4e-mtp/chat_template.jinja",
            variables={},
        ),
    )
    monkeypatch.setattr(
        cli,
        "probe_reasoning_consumption",
        lambda base, key, model, *, extra_body=None: {
            "prompt_tokens_without": 80,
            "prompt_tokens_with": 320,
            "consumed": True,
        },
    )

    # Write a minimal valid blind-workspace WordlistInput
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    forms = tuple(
        InputForm(
            form_id=f"{taxon}:{cid}:1",
            taxon_id=taxon,
            concept_id=cid,
            segments=("p", "a", "t", "a"),
        )
        for cid in concepts
        for taxon in ("A", "B")
    )
    wl = WordlistInput(
        dataset_id="unsloth_wm_test",
        taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B")),
        concept_ids=concepts,
        forms=forms,
    )
    input_path = tmp_path / "wordlist.json"
    input_path.write_text(wl.model_dump_json(indent=2), encoding="utf-8")

    # Provider config with explicit _harness.default_compaction_watermark_tokens
    explicit_harness_cfg = tmp_path / "explicit_harness.json"
    explicit_harness_cfg.write_text(
        json.dumps(
            {
                "max_tokens": 16384,
                "extra_body": {"enable_tools": False},
                "_harness": {
                    "context_window_tokens": 500096,
                    "default_compaction_watermark_tokens": 96000,
                },
            }
        ),
        encoding="utf-8",
    )

    model_entry_ref: list[dict] = [{}]
    monkeypatch.setattr(
        cli,
        "_unsloth_studio_models_payload",
        lambda base, key: (model_entry_ref[0],),
    )

    captured_watermarks: list[int] = []

    class _StubOrchestrator:
        def __init__(self, provider, workspace, *, compaction_watermark_tokens, **kwargs):
            captured_watermarks.append(compaction_watermark_tokens)
            self.workspace = workspace

        def run(self):
            return SimpleNamespace(
                final_rev=0,
                turn_count=0,
                tool_call_count=0,
                finalized=False,
                compaction_telemetry=CompactionTelemetry(),
                tool_bpt_state=ToolBptState(),
                model_dump_json=lambda indent=2: json.dumps({"ok": True}, indent=indent),
            )

    monkeypatch.setattr(cli, "FamilySessionOrchestrator", _StubOrchestrator)

    def _run_blind(tag: str, *extra: str) -> tuple[int, int]:
        out_path = tmp_path / tag / "result.json"
        argv = [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            str(input_path),
            "--output",
            str(out_path),
            "--model",
            "Inkling-2-Mini-oQ4e-mtp",
            "--preset",
            "unsloth-studio",
            *extra,
        ]
        args = cli._parser().parse_args(argv)
        captured_watermarks.clear()
        cli._command_infer_blind_workspace(args)
        summary = json.loads((out_path.parent / "run_summary.json").read_text(encoding="utf-8"))
        assert len(captured_watermarks) == 1
        return captured_watermarks[0], summary["compaction_watermark_tokens"]

    # 1. parallel_slots=4 on 500096 context -> auto per-slot watermark 115022
    model_entry_ref[0] = {
        "id": "Inkling-2-Mini-oQ4e-mtp",
        "context_length": 500096,
        "parallel_slots": 4,
        "loaded": True,
    }
    provider_4, _, _, components_4 = cli._provider_and_configuration(
        _unsloth_infer_args(
            "--provider-config",
            "examples/sampling/inkling-2-mini.json",
            preflight=True,
        )
    )
    assert provider_4.auto_compaction_watermark_tokens == 115022
    assert components_4[cli.COMPACTION_COMPONENT] == cli._hash_json(
        {"compaction_watermark_tokens": 115022}
    )
    assert _run_blind("slots4", "--provider-config", "examples/sampling/inkling-2-mini.json") == (
        115022,
        115022,
    )

    # 2. parallel_slots=1 on 500096 context -> None / standard 400,000 ceiling untouched
    model_entry_ref[0] = {
        "id": "Inkling-2-Mini-oQ4e-mtp",
        "context_length": 500096,
        "parallel_slots": 1,
        "loaded": True,
    }
    provider_1, _, _, components_1 = cli._provider_and_configuration(
        _unsloth_infer_args(
            "--provider-config",
            "examples/sampling/inkling-2-mini.json",
            preflight=True,
        )
    )
    assert provider_1.auto_compaction_watermark_tokens is None
    assert components_1[cli.COMPACTION_COMPONENT] == cli._hash_json(
        {"compaction_watermark_tokens": None}
    )
    assert _run_blind("slots1", "--provider-config", "examples/sampling/inkling-2-mini.json") == (
        DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
        DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
    )

    # 3. Explicit --compaction-watermark-tokens overrides dynamic per-slot sizing even when parallel_slots=4
    model_entry_ref[0] = {
        "id": "Inkling-2-Mini-oQ4e-mtp",
        "context_length": 500096,
        "parallel_slots": 4,
        "loaded": True,
    }
    provider_override, _, _, _ = cli._provider_and_configuration(
        _unsloth_infer_args(
            "--provider-config",
            "examples/sampling/inkling-2-mini.json",
            "--compaction-watermark-tokens",
            "250000",
            preflight=True,
        )
    )
    assert provider_override.auto_compaction_watermark_tokens is None
    assert _run_blind(
        "explicit_cli",
        "--provider-config",
        "examples/sampling/inkling-2-mini.json",
        "--compaction-watermark-tokens",
        "250000",
    ) == (250000, 250000)

    # 4. Explicit _harness.default_compaction_watermark_tokens takes precedence over dynamic per-slot sizing
    provider_harness, _, _, _ = cli._provider_and_configuration(
        _unsloth_infer_args(
            "--provider-config",
            str(explicit_harness_cfg),
            preflight=True,
        )
    )
    assert provider_harness.auto_compaction_watermark_tokens is None
    assert _run_blind("explicit_harness", "--provider-config", str(explicit_harness_cfg)) == (
        96000,
        96000,
    )

    # 5. --no-preflight skips dynamic per-slot lookup and leaves the standard 400,000 ceiling
    provider_nopreflight, _, _, _ = cli._provider_and_configuration(
        _unsloth_infer_args(
            "--provider-config",
            "examples/sampling/inkling-2-mini.json",
            preflight=False,
        )
    )
    assert provider_nopreflight.auto_compaction_watermark_tokens is None
    assert _run_blind(
        "no_preflight",
        "--provider-config",
        "examples/sampling/inkling-2-mini.json",
        "--no-preflight",
    ) == (
        DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
        DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
    )
