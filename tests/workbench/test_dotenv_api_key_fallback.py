"""Tests for safe `.env` auto-loading fallback in provider_config and CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent import provider_config
from cognate_reconstruction.agent.provider_config import (
    api_key_from_environment,
    lookup_env_or_dotenv,
    parse_dotenv_text,
)


def test_parse_dotenv_text_handles_quotes_export_comments_and_edge_cases() -> None:
    text = (
        "\ufeff"
        "# leading comment\n"
        "   # indented comment\n"
        "\n"
        "PLAIN_KEY=synthetic-plain-123\n"
        "WITH_EQUALS=abc=def==\n"
        "INLINE_HASH_NO_SPACE=token#with#hashes\n"
        "INLINE_COMMENT=token-before-comment   # trailing comment\n"
        "COMMENT_ONLY=# just a comment\n"
        "export EXPORTED_KEY=synthetic-exported\n"
        'export   DOUBLE_QUOTED="synthetic # double \\"quoted\\" \\\\ path" # comment\n'
        "export\tSINGLE_QUOTED='synthetic # single \\n literal'  # comment\n"
        "exported_variable=kept-intact\n"
        'EMPTY_DOUBLE=""\n'
        "EMPTY_SINGLE=''\n"
        "DUPLICATE=first-value\n"
        "DUPLICATE=second-value\n"
        "NOT_A_PAIR_LINE\n"
        "123INVALID=ignored\n"
        "BAD KEY=ignored\n"
    )
    parsed = parse_dotenv_text(text)
    assert parsed == {
        "PLAIN_KEY": "synthetic-plain-123",
        "WITH_EQUALS": "abc=def==",
        "INLINE_HASH_NO_SPACE": "token#with#hashes",
        "INLINE_COMMENT": "token-before-comment",
        "COMMENT_ONLY": "",
        "EXPORTED_KEY": "synthetic-exported",
        "DOUBLE_QUOTED": 'synthetic # double "quoted" \\ path',
        "SINGLE_QUOTED": "synthetic # single \\n literal",
        "exported_variable": "kept-intact",
        "EMPTY_DOUBLE": "",
        "EMPTY_SINGLE": "",
        "DUPLICATE": "second-value",
    }


def test_dotenv_skips_missing_directory_invalid_utf8_and_unreadable_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SYNTHETIC_API_KEY", raising=False)
    missing = tmp_path / "missing.env"
    directory = tmp_path / "dir.env"
    directory.mkdir()
    binary_file = tmp_path / "binary.env"
    binary_file.write_bytes(b"\xff\xfe\x00\x80")
    unreadable = tmp_path / "unreadable.env"
    unreadable.write_text("SYNTHETIC_API_KEY=should-not-read\n", encoding="utf-8")
    valid = tmp_path / "valid.env"
    valid.write_text("SYNTHETIC_API_KEY=synthetic-valid-key\n", encoding="utf-8")

    os.chmod(unreadable, 0o000)
    try:
        search_order = (missing, directory, binary_file, valid)
        assert (
            api_key_from_environment("SYNTHETIC_API_KEY", dotenv_paths=search_order)
            == "synthetic-valid-key"
        )
        # When unreadable is present and process is non-root, it is skipped silently.
        if os.geteuid() != 0:
            assert (
                api_key_from_environment(
                    "SYNTHETIC_API_KEY",
                    dotenv_paths=(missing, unreadable, valid),
                )
                == "synthetic-valid-key"
            )
    finally:
        os.chmod(unreadable, 0o600)


def test_precedence_env_over_cwd_over_project_root_over_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_cwd = tmp_path / "cwd"
    fake_repo = tmp_path / "repo"
    fake_home = tmp_path / "home"
    fake_cwd.mkdir()
    fake_repo.mkdir()
    fake_home.mkdir()
    fake_module = fake_repo / "cognate_reconstruction" / "agent" / "provider_config.py"
    fake_module.parent.mkdir(parents=True)
    fake_module.write_text("", encoding="utf-8")

    (fake_cwd / ".env").write_text(
        "SYNTHETIC_KEY=from-cwd\nBLANK_IN_CWD=   \n",
        encoding="utf-8",
    )
    (fake_repo / ".env").write_text(
        "SYNTHETIC_KEY=from-repo\nBLANK_IN_CWD=from-repo-fallback\nREPO_ONLY=repo-val\n",
        encoding="utf-8",
    )
    (fake_home / ".env").write_text(
        "SYNTHETIC_KEY=from-home\nREPO_ONLY=home-val\nHOME_ONLY=home-val\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("SYNTHETIC_KEY", raising=False)
    monkeypatch.delenv("BLANK_IN_CWD", raising=False)
    monkeypatch.delenv("REPO_ONLY", raising=False)
    monkeypatch.delenv("HOME_ONLY", raising=False)
    monkeypatch.chdir(fake_cwd)
    monkeypatch.setattr(provider_config, "__file__", str(fake_module))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    assert provider_config._default_dotenv_paths() == (
        fake_cwd / ".env",
        fake_repo / ".env",
        fake_home / ".env",
    )
    # CWD beats repo and home
    assert api_key_from_environment("SYNTHETIC_KEY") == "from-cwd"
    # Empty/whitespace in CWD falls through to repo
    assert api_key_from_environment("BLANK_IN_CWD") == "from-repo-fallback"
    # Repo beats home
    assert api_key_from_environment("REPO_ONLY") == "repo-val"
    # Home is used when absent from CWD and repo
    assert api_key_from_environment("HOME_ONLY") == "home-val"

    # Empty/whitespace os.environ falls back to .env
    monkeypatch.setenv("SYNTHETIC_KEY", "   ")
    assert api_key_from_environment("SYNTHETIC_KEY") == "from-cwd"

    # Non-empty os.environ beats all .env files
    monkeypatch.setenv("SYNTHETIC_KEY", "from-os-environ")
    assert api_key_from_environment("SYNTHETIC_KEY") == "from-os-environ"

    # Deduplication when CWD == repo root
    monkeypatch.chdir(fake_repo)
    assert provider_config._default_dotenv_paths() == (
        fake_repo / ".env",
        fake_home / ".env",
    )


def test_pytest_isolation_blocks_default_dotenv_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_cwd = tmp_path / "cwd"
    fake_repo = tmp_path / "repo"
    fake_home = tmp_path / "home"
    for directory in (fake_cwd, fake_repo, fake_home):
        directory.mkdir()
        (directory / ".env").write_text(
            "GEMINI_API_KEY=leaked-dummy-key\nUNSLOTH_STUDIO_API_KEY=leaked-unsloth-key\n",
            encoding="utf-8",
        )
    fake_module = fake_repo / "cognate_reconstruction" / "agent" / "provider_config.py"
    fake_module.parent.mkdir(parents=True)
    fake_module.write_text("", encoding="utf-8")

    monkeypatch.setenv("PYTEST_CURRENT_TEST", "test_isolation_case")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("UNSLOTH_STUDIO_API_KEY", raising=False)
    monkeypatch.delenv("UNSLOTH_STUDIO_AUTH_TOKEN", raising=False)
    monkeypatch.chdir(fake_cwd)
    monkeypatch.setattr(provider_config, "__file__", str(fake_module))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    assert provider_config._default_dotenv_paths() == ()
    with pytest.raises(ValueError, match="GEMINI_API_KEY") as exc_info:
        api_key_from_environment("GEMINI_API_KEY")
    assert "leaked-dummy-key" not in str(exc_info.value)
    assert cli._resolve_unsloth_studio_api_key(None) is None

    # Explicit dotenv_paths still works under PYTEST_CURRENT_TEST
    assert (
        api_key_from_environment("GEMINI_API_KEY", dotenv_paths=(fake_cwd / ".env",))
        == "leaked-dummy-key"
    )
    assert (
        cli._resolve_unsloth_studio_api_key(None, dotenv_paths=(fake_cwd / ".env",))
        == "leaked-unsloth-key"
    )


def test_unsloth_studio_key_resolution_precedence_with_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("UNSLOTH_STUDIO_API_KEY", raising=False)
    monkeypatch.delenv("UNSLOTH_STUDIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("CUSTOM_UNSLOTH_ENV", raising=False)

    cwd_env = tmp_path / "cwd.env"
    home_env = tmp_path / "home.env"
    home_env.write_text(
        "UNSLOTH_STUDIO_API_KEY=home-api-key\nCUSTOM_UNSLOTH_ENV=custom-from-dotenv\n",
        encoding="utf-8",
    )
    cwd_env.write_text(
        "UNSLOTH_STUDIO_AUTH_TOKEN=cwd-auth-token\n",
        encoding="utf-8",
    )

    # Higher-precedence dotenv file (cwd) beats lower-precedence dotenv file (home)
    assert (
        cli._resolve_unsloth_studio_api_key(None, dotenv_paths=(cwd_env, home_env))
        == "cwd-auth-token"
    )

    # Within the same dotenv file, UNSLOTH_STUDIO_API_KEY beats UNSLOTH_STUDIO_AUTH_TOKEN
    cwd_env.write_text(
        "UNSLOTH_STUDIO_AUTH_TOKEN=cwd-auth-token\n"
        'export UNSLOTH_STUDIO_API_KEY="cwd-api-key"\n',
        encoding="utf-8",
    )
    assert (
        cli._resolve_unsloth_studio_api_key(None, dotenv_paths=(cwd_env, home_env))
        == "cwd-api-key"
    )

    # os.environ (even secondary candidate) beats dotenv files
    monkeypatch.setenv("UNSLOTH_STUDIO_AUTH_TOKEN", "env-auth-token")
    assert (
        cli._resolve_unsloth_studio_api_key(None, dotenv_paths=(cwd_env, home_env))
        == "env-auth-token"
    )

    # Explicit api_key_env resolves via dotenv fallback
    assert (
        cli._resolve_unsloth_studio_api_key(
            "CUSTOM_UNSLOTH_ENV", dotenv_paths=(cwd_env, home_env)
        )
        == "custom-from-dotenv"
    )

    # Missing explicit api_key_env raises without leaking other keys
    with pytest.raises(ValueError, match="MISSING_CUSTOM_ENV") as exc_info:
        cli._resolve_unsloth_studio_api_key(
            "MISSING_CUSTOM_ENV", dotenv_paths=(cwd_env, home_env)
        )
    assert "home-api-key" not in str(exc_info.value)
    assert "cwd-api-key" not in str(exc_info.value)


def test_cli_model_list_commands_resolve_keys_from_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        'export GEMINI_API_KEY="synthetic-gemini-dotenv-key"\n'
        "UNSLOTH_STUDIO_API_KEY='synthetic-unsloth-dotenv-key'\n"
        "LM_STUDIO_API_KEY=synthetic-lm-dotenv-key\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("UNSLOTH_STUDIO_API_KEY", raising=False)
    monkeypatch.delenv("UNSLOTH_STUDIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("LM_STUDIO_API_KEY", raising=False)
    monkeypatch.setattr(provider_config, "_DEFAULT_DOTENV_PATHS", (dotenv_file,))

    captured_requests: list[tuple[str, dict[str, str]]] = []

    class _FakeResponse:
        def __init__(self, payload: dict[str, object]) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *_: object) -> bool:
            return False

    def _fake_urlopen(request, timeout=None):  # noqa: ANN001, ARG001
        captured_requests.append((request.full_url, dict(request.headers)))
        if "generativelanguage.googleapis.com" in request.full_url:
            return _FakeResponse(
                {
                    "models": [
                        {
                            "name": "models/gemini-demo",
                            "supportedGenerationMethods": ["generateContent"],
                        }
                    ]
                }
            )
        return _FakeResponse({"data": [{"id": "demo-local-model", "loaded": True}]})

    monkeypatch.setattr(cli, "urlopen", _fake_urlopen)

    # 1. unsloth-studio-models
    unsloth_args = cli._parser().parse_args(["unsloth-studio-models"])
    cli._command_unsloth_studio_models(unsloth_args)
    assert capsys.readouterr().out.strip() == "demo-local-model"
    assert captured_requests[-1][1]["Authorization"] == "Bearer synthetic-unsloth-dotenv-key"

    # 2. gemini-models
    gemini_args = cli._parser().parse_args(["gemini-models"])
    cli._command_gemini_models(gemini_args)
    assert capsys.readouterr().out.strip() == "gemini-demo"
    assert captured_requests[-1][1]["X-goog-api-key"] == "synthetic-gemini-dotenv-key"

    # 3. lm-studio-models with --api-key-env
    lm_args = cli._parser().parse_args(
        ["lm-studio-models", "--api-key-env", "LM_STUDIO_API_KEY"]
    )
    cli._command_models(lm_args)
    assert capsys.readouterr().out.strip() == "demo-local-model"
    assert captured_requests[-1][1]["Authorization"] == "Bearer synthetic-lm-dotenv-key"


def test_cli_infer_presets_resolve_keys_from_dotenv_without_digest_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "GEMINI_API_KEY=synthetic-gemini-infer-key\n"
        "UNSLOTH_STUDIO_API_KEY=synthetic-unsloth-infer-key\n"
        "LM_STUDIO_API_KEY=synthetic-lm-infer-key\n"
        "OPENAI_API_KEY=synthetic-openai-infer-key\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("UNSLOTH_STUDIO_API_KEY", raising=False)
    monkeypatch.delenv("UNSLOTH_STUDIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("LM_STUDIO_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # Baseline digest from os.environ for Gemini preset
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-env-key")
    gemini_args = cli._parser().parse_args(
        [
            "infer",
            "--input",
            "unused.json",
            "--model",
            "gemini-2.5-pro",
            "--preset",
            "gemini",
            "--no-preflight",
        ]
    )
    _, env_gemini_sha, _, _ = cli._provider_and_configuration(gemini_args)

    # Now resolve Gemini preset purely from .env
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(provider_config, "_DEFAULT_DOTENV_PATHS", (dotenv_file,))
    gemini_provider, dotenv_gemini_sha, gemini_public, _ = (
        cli._provider_and_configuration(gemini_args)
    )
    assert gemini_provider.completion_kwargs["api_key"] == "synthetic-gemini-infer-key"
    assert dotenv_gemini_sha == env_gemini_sha
    assert "synthetic-gemini-infer-key" not in json.dumps(gemini_public)

    # Unsloth Studio preset from .env
    unsloth_args = cli._parser().parse_args(
        [
            "infer",
            "--input",
            "unused.json",
            "--model",
            "Demo-Model",
            "--preset",
            "unsloth-studio",
            "--no-preflight",
        ]
    )
    unsloth_provider, _, unsloth_public, _ = cli._provider_and_configuration(unsloth_args)
    assert unsloth_provider.completion_kwargs["api_key"] == "synthetic-unsloth-infer-key"
    assert "synthetic-unsloth-infer-key" not in json.dumps(unsloth_public)

    # LM Studio preset with explicit --api-key-env from .env
    lm_args = cli._parser().parse_args(
        [
            "infer",
            "--input",
            "unused.json",
            "--model",
            "Demo-Model",
            "--preset",
            "lm-studio",
            "--api-key-env",
            "LM_STUDIO_API_KEY",
            "--no-preflight",
        ]
    )
    lm_provider, _, _, _ = cli._provider_and_configuration(lm_args)
    assert lm_provider.completion_kwargs["api_key"] == "synthetic-lm-infer-key"

    # Generic model with explicit --api-key-env from .env
    generic_args = cli._parser().parse_args(
        [
            "infer",
            "--input",
            "unused.json",
            "--model",
            "openai/demo-model",
            "--api-key-env",
            "OPENAI_API_KEY",
            "--no-preflight",
        ]
    )
    generic_provider, _, _, _ = cli._provider_and_configuration(generic_args)
    assert generic_provider.completion_kwargs["api_key"] == "synthetic-openai-infer-key"


def test_lookup_env_or_dotenv_handles_empty_variable_list() -> None:
    assert lookup_env_or_dotenv(()) is None
    assert api_key_from_environment(None) is None
