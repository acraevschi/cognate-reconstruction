"""Safe loading of non-secret, provider-specific LiteLLM options."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from cognate_reconstruction.schemas.common import WorkbenchModel

HARNESS_CONFIG_KEY = "_harness"

_RESERVED = {"model", "messages", "tools", "tool_choice", "api_key"}
_SECRET_MARKERS = {
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "password",
    "secret",
    "token",
}
# Options that hand the model an information source outside the harness. The
# whole design rests on the model reaching the evidence only through the typed
# tools, so that what a trajectory shows is what the reconstruction rested on.
# A grounded model can retrieve a published proto-form instead of deriving one,
# and nothing in the trajectory would look different: the tool calls would read
# as ordinary inspection, and the commit as ordinary work. This repo exists to
# measure models on exactly that task, so the option is refused rather than
# recorded. Provider-agnostic by name because the shape recurs — OpenAI and
# Anthropic spell it `web_search_options`, LiteLLM turns that into Gemini's
# `googleSearch`, xAI uses `search_parameters`, and a later provider will bring
# another spelling to add here.
_GROUNDING_OPTIONS = {
    "web_search_options",
    "search_parameters",
    "google_search",
    "google_search_retrieval",
    "grounding",
    "enable_search",
    "url_context",
    "retrieval",
}


def _find_secret_keys(value: object, path: str = "") -> list[str]:
    found = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key)
            location = f"{path}.{key_text}" if path else key_text
            normalized = key_text.lower().replace("-", "_")
            if normalized in _SECRET_MARKERS or any(
                normalized.endswith(f"_{marker}") for marker in _SECRET_MARKERS
            ):
                found.append(location)
            found.extend(_find_secret_keys(item, location))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_find_secret_keys(item, f"{path}[{index}]"))
    return found


def _find_grounding_keys(value: object, path: str = "") -> list[str]:
    found = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key)
            location = f"{path}.{key_text}" if path else key_text
            normalized = key_text.lower().replace("-", "_")
            if normalized in _GROUNDING_OPTIONS:
                found.append(location)
            elif normalized == "enable_tools" and item is not False:
                # Local servers such as Unsloth Studio expose built-in side-channel
                # tools (`web_search`, `python`, `terminal`) behind `enable_tools`.
                # Only an explicit boolean `false` is permitted.
                found.append(location)
            elif normalized == "enabled_tools" and bool(item):
                found.append(location)
            found.extend(_find_grounding_keys(item, location))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_find_grounding_keys(item, f"{path}[{index}]"))
    return found


class HarnessProviderConfig(WorkbenchModel):
    """Harness-only provider metadata stripped before LiteLLM API calls."""

    context_window_tokens: int | None = Field(default=None, ge=16_384)
    default_compaction_watermark_tokens: int | None = Field(default=None, ge=8_192)

    def validate_watermark(
        self,
        watermark_tokens: int,
        *,
        max_tokens: int | None = None,
    ) -> None:
        """Enforce ``C <= 0.80 * context_window_tokens`` and ``C + max_tokens <= 0.90 * context_window_tokens``."""
        if self.context_window_tokens is None:
            return
        max_allowed = int(0.80 * self.context_window_tokens)
        if watermark_tokens > max_allowed:
            raise ValueError(
                f"compaction watermark {watermark_tokens} exceeds 80% of "
                f"_harness.context_window_tokens ({self.context_window_tokens}; max {max_allowed})"
            )
        if max_tokens is not None:
            combined_limit = int(0.90 * self.context_window_tokens)
            if watermark_tokens + max_tokens > combined_limit:
                raise ValueError(
                    f"compaction watermark ({watermark_tokens}) + max_tokens ({max_tokens}) = "
                    f"{watermark_tokens + max_tokens} exceeds 90% of "
                    f"_harness.context_window_tokens ({self.context_window_tokens}; max {combined_limit})"
                )


def extract_harness_config(
    raw_options: Mapping[str, Any],
) -> tuple[dict[str, Any], HarnessProviderConfig | None]:
    """Validate and strip ``_harness`` metadata from provider options before LiteLLM calls."""
    options = dict(raw_options)
    raw_harness = options.pop(HARNESS_CONFIG_KEY, None)
    if raw_harness is None:
        return options, None
    if not isinstance(raw_harness, Mapping):
        raise ValueError(f"provider config {HARNESS_CONFIG_KEY!r} must be a JSON object")
    harness = HarnessProviderConfig.model_validate(dict(raw_harness))
    max_tokens_raw = options.get("max_tokens")
    max_tokens = (
        int(max_tokens_raw)
        if isinstance(max_tokens_raw, int) and not isinstance(max_tokens_raw, bool)
        else None
    )
    if harness.default_compaction_watermark_tokens is not None:
        harness.validate_watermark(
            harness.default_compaction_watermark_tokens,
            max_tokens=max_tokens,
        )
    return options, harness


def load_provider_options_and_harness(
    path: str | Path | None,
) -> tuple[dict[str, Any], HarnessProviderConfig | None]:
    """Load validated LiteLLM provider options plus optional stripped ``_harness`` config."""
    if path is None:
        return {}, None
    source = Path(path).expanduser()
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read provider config {source}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError("provider config must be one JSON object")
    if overlap := sorted(_RESERVED & value.keys()):
        raise ValueError(
            f"provider config contains reserved option(s): {overlap}"
        )
    if secret_keys := _find_secret_keys(value):
        raise ValueError(
            "provider config must not persist secrets; use --api-key-env. "
            f"Secret-like keys: {sorted(secret_keys)}"
        )
    if grounding_keys := _find_grounding_keys(value):
        raise ValueError(
            "provider config must not give the model a source outside the "
            "harness: a grounded model can retrieve a published "
            "reconstruction instead of deriving one, and the trajectory would "
            "not show the difference. Remove "
            f"{sorted(grounding_keys)}. Every source the model may consult is "
            "a tool, so add one rather than opening a side channel."
        )
    return extract_harness_config(value)


def load_provider_options(path: str | Path | None) -> dict[str, Any]:
    options, _ = load_provider_options_and_harness(path)
    return options


_DOTENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Optional monkeypatchable override for tests; when None, default discovery
# searches CWD/.env, project-root/.env, and ~/.env (disabled automatically
# under PYTEST_CURRENT_TEST so real host .env files never leak into unit tests).
_DEFAULT_DOTENV_PATHS: Sequence[Path] | None = None


def _parse_double_quoted_dotenv_value(raw_value: str) -> str | None:
    chars: list[str] = []
    index = 1
    length = len(raw_value)
    while index < length:
        char = raw_value[index]
        if char == "\\" and index + 1 < length:
            nxt = raw_value[index + 1]
            if nxt == '"':
                chars.append('"')
            elif nxt == "\\":
                chars.append("\\")
            elif nxt == "n":
                chars.append("\n")
            elif nxt == "r":
                chars.append("\r")
            elif nxt == "t":
                chars.append("\t")
            else:
                chars.append("\\")
                chars.append(nxt)
            index += 2
            continue
        if char == '"':
            trailing = raw_value[index + 1 :].lstrip()
            if not trailing or trailing.startswith("#"):
                return "".join(chars)
            return None
        chars.append(char)
        index += 1
    return None


def _parse_dotenv_value(raw_value: str) -> str:
    value = raw_value.lstrip()
    if not value:
        return ""
    if value.startswith('"'):
        parsed = _parse_double_quoted_dotenv_value(value)
        if parsed is not None:
            return parsed
    elif value.startswith("'"):
        closing = value.find("'", 1)
        if closing != -1:
            trailing = value[closing + 1 :].lstrip()
            if not trailing or trailing.startswith("#"):
                return value[1:closing]
    if value.startswith("#"):
        return ""
    return re.split(r"\s+#", value, maxsplit=1)[0].strip()


def parse_dotenv_text(text: str) -> dict[str, str]:
    """Parse ``KEY=VALUE`` entries from dotenv text without logging secrets."""
    entries: dict[str, str] = {}
    for raw_line in text.lstrip("\ufeff").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export") and len(line) > 6 and line[6].isspace():
            line = line[6:].lstrip()
        if "=" not in line:
            continue
        raw_key, raw_value = line.split("=", 1)
        key = raw_key.strip()
        if not _DOTENV_KEY_RE.fullmatch(key):
            continue
        entries[key] = _parse_dotenv_value(raw_value)
    return entries


def _read_dotenv_file(path: Path) -> dict[str, str]:
    """Safely read and parse one ``.env`` file, skipping missing/unreadable files."""
    try:
        resolved = Path(path).expanduser()
        if not resolved.is_file():
            return {}
        text = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return {}
    return parse_dotenv_text(text)


def _default_dotenv_paths() -> tuple[Path, ...]:
    """Return default ``.env`` search paths in precedence order.

    Precedence:
      1. ``Path.cwd() / ".env"``
      2. Project root (``Path(__file__).resolve().parents[2] / ".env"``)
      3. ``Path.home() / ".env"``

    When running under pytest (``PYTEST_CURRENT_TEST`` set) and no explicit
    override is configured via ``_DEFAULT_DOTENV_PATHS``, returns an empty
    tuple so real host ``.env`` files never leak into tests.
    """
    if _DEFAULT_DOTENV_PATHS is not None:
        return tuple(Path(path) for path in _DEFAULT_DOTENV_PATHS)
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return ()
    candidates: list[Path] = []
    try:
        candidates.append(Path.cwd() / ".env")
    except OSError:
        pass
    try:
        candidates.append(Path(__file__).resolve().parents[2] / ".env")
    except (OSError, IndexError):
        pass
    try:
        candidates.append(Path.home() / ".env")
    except (OSError, RuntimeError):
        pass
    deduped: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            key = candidate.resolve()
        except OSError:
            key = candidate
        if key not in seen:
            seen.add(key)
            deduped.append(candidate)
    return tuple(deduped)


def lookup_env_or_dotenv(
    variable_names: str | Sequence[str],
    *,
    dotenv_paths: Sequence[Path] | None = None,
) -> str | None:
    """Resolve the first non-empty value from ``os.environ`` or fallback ``.env`` files."""
    names: tuple[str, ...] = (
        (variable_names,)
        if isinstance(variable_names, str)
        else tuple(variable_names)
    )
    if not names:
        return None
    for name in names:
        value = os.environ.get(name)
        if value is not None and value.strip():
            return value
    paths = (
        tuple(Path(path) for path in dotenv_paths)
        if dotenv_paths is not None
        else _default_dotenv_paths()
    )
    for path in paths:
        entries = _read_dotenv_file(path)
        for name in names:
            value = entries.get(name)
            if value is not None and value.strip():
                return value
    return None


def api_key_from_environment(
    variable_name: str | None,
    *,
    dotenv_paths: Sequence[Path] | None = None,
) -> str | None:
    if variable_name is None:
        return None
    value = lookup_env_or_dotenv(variable_name, dotenv_paths=dotenv_paths)
    if value is None or not value.strip():
        raise ValueError(
            f"API-key environment variable {variable_name!r} is unset or empty"
        )
    return value
