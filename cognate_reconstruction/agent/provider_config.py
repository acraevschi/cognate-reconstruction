"""Safe loading of non-secret, provider-specific LiteLLM options."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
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


def api_key_from_environment(variable_name: str | None) -> str | None:
    if variable_name is None:
        return None
    value = os.environ.get(variable_name)
    if value is None or not value.strip():
        raise ValueError(
            f"API-key environment variable {variable_name!r} is unset or empty"
        )
    return value
