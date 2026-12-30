"""Live provider status, offline auto-detection, and model discovery for the UI backend.

Reuses constants and dotenv/key-resolution helpers from ``cognate_reconstruction.cli``
and ``cognate_reconstruction.agent.provider_config`` while enforcing:
- Fast parallel TCP reachability checks (<= 0.8s hard budget, 20s TTL cache) so the UI
  never hangs when offline.
- Strict loopback SSRF guard (with ``follow_redirects=False``) for local providers
  (``unsloth-studio`` at ``http://127.0.0.1:8888/v1`` and ``lm-studio`` at
  ``http://localhost:1234/v1``).
- Ephemeral API key handling via POST body (never URLs, never logged, never persisted).
- Non-chat model filtering and flagship/newest/loaded sorting.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from cognate_reconstruction.agent import provider_config
from cognate_reconstruction.agent.provider_config import lookup_env_or_dotenv
from cognate_reconstruction.cli import (
    ANTHROPIC_API_VERSION,
    DEFAULT_ANTHROPIC_BASE,
    DEFAULT_ANTHROPIC_KEY_ENV,
    DEFAULT_GEMINI_BASE,
    DEFAULT_GEMINI_KEY_ENV,
    DEFAULT_LM_STUDIO_BASE,
    DEFAULT_OPENAI_BASE,
    DEFAULT_OPENAI_KEY_ENV,
    DEFAULT_UNSLOTH_STUDIO_BASE,
    LOCAL_PROVIDER_PRESETS,
    UNSLOTH_STUDIO_KEY_ENV_CANDIDATES,
    _resolve_unsloth_studio_api_key,
)
from cognate_reconstruction.ui.schemas import (
    LocalModelsResponse,
    ProviderModelOption,
    ProviderModelsRequest,
    ProviderModelsResponse,
    ProviderPreset,
    ProvidersStatusResponse,
    ProviderStatusItem,
)

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_LM_STUDIO_KEY_ENV = "LM_STUDIO_API_KEY"

PROVIDER_ORDER: tuple[ProviderPreset, ...] = (
    "anthropic",
    "openai",
    "gemini",
    "unsloth-studio",
    "lm-studio",
)

_STATUS_CACHE_TTL_SECONDS = 20.0
_CLOUD_PROBE_TIMEOUT_SECONDS = 0.75
_LOCAL_PROBE_TIMEOUT_SECONDS = 0.35
_OVERALL_PROBE_BUDGET_SECONDS = 0.80


class SSRFGuardError(PermissionError):
    """Raised (HTTP 403) when a supplied api_base URL violates SSRF protections."""


class InvalidApiBaseError(ValueError):
    """Raised (HTTP 400) when a supplied api_base URL is syntactically invalid."""


@dataclass(frozen=True)
class ProviderSpec:
    id: ProviderPreset
    label: str
    is_local: bool
    default_api_base: str
    key_env_hint: str
    primary_key_env: str
    key_env_candidates: tuple[str, ...]
    probe_hosts: tuple[tuple[str, int], ...]


PROVIDER_SPECS: dict[ProviderPreset, ProviderSpec] = {
    "anthropic": ProviderSpec(
        id="anthropic",
        label="Anthropic",
        is_local=False,
        default_api_base=DEFAULT_ANTHROPIC_BASE,
        key_env_hint=DEFAULT_ANTHROPIC_KEY_ENV,
        primary_key_env=DEFAULT_ANTHROPIC_KEY_ENV,
        key_env_candidates=(DEFAULT_ANTHROPIC_KEY_ENV,),
        probe_hosts=(("api.anthropic.com", 443),),
    ),
    "openai": ProviderSpec(
        id="openai",
        label="OpenAI",
        is_local=False,
        default_api_base=DEFAULT_OPENAI_BASE,
        key_env_hint=DEFAULT_OPENAI_KEY_ENV,
        primary_key_env=DEFAULT_OPENAI_KEY_ENV,
        key_env_candidates=(DEFAULT_OPENAI_KEY_ENV,),
        probe_hosts=(("api.openai.com", 443),),
    ),
    "gemini": ProviderSpec(
        id="gemini",
        label="Gemini",
        is_local=False,
        default_api_base=DEFAULT_GEMINI_BASE,
        key_env_hint=DEFAULT_GEMINI_KEY_ENV,
        primary_key_env=DEFAULT_GEMINI_KEY_ENV,
        key_env_candidates=(DEFAULT_GEMINI_KEY_ENV,),
        probe_hosts=(("generativelanguage.googleapis.com", 443),),
    ),
    "unsloth-studio": ProviderSpec(
        id="unsloth-studio",
        label="Unsloth Studio (local)",
        is_local=True,
        default_api_base=DEFAULT_UNSLOTH_STUDIO_BASE,
        key_env_hint="UNSLOTH_STUDIO_API_KEY / UNSLOTH_STUDIO_AUTH_TOKEN",
        primary_key_env="UNSLOTH_STUDIO_API_KEY",
        key_env_candidates=UNSLOTH_STUDIO_KEY_ENV_CANDIDATES,
        probe_hosts=(("127.0.0.1", 8888),),
    ),
    "lm-studio": ProviderSpec(
        id="lm-studio",
        label="LM Studio (local)",
        is_local=True,
        default_api_base=DEFAULT_LM_STUDIO_BASE,
        key_env_hint=DEFAULT_LM_STUDIO_KEY_ENV,
        primary_key_env=DEFAULT_LM_STUDIO_KEY_ENV,
        key_env_candidates=(DEFAULT_LM_STUDIO_KEY_ENV,),
        probe_hosts=(("127.0.0.1", 1234), ("::1", 1234)),
    ),
}

# Module-level reachability cache: (monotonic_ts, internet_available, reachability, checked_utc)
_status_cache_lock = threading.Lock()
_status_cache: tuple[float, bool, dict[ProviderPreset, bool], str] | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def clear_provider_status_cache() -> None:
    """Clear the 20s reachability cache (useful in tests and explicit refreshes)."""
    global _status_cache
    with _status_cache_lock:
        _status_cache = None


def build_dotenv_search_paths(runs_dir: Path | None = None) -> tuple[Path, ...]:
    """Return deduplicated ``.env`` search paths covering ``runs_dir.parent`` and repo root.

    Under pytest (``PYTEST_CURRENT_TEST`` set) with no explicit
    ``provider_config._DEFAULT_DOTENV_PATHS`` override, skips host CWD/repo/home
    ``.env`` files so developer credentials never leak into unit tests, while
    still inspecting ``runs_dir.parent / '.env'`` when provided.
    """
    candidates: list[Path] = []
    if runs_dir is not None:
        try:
            candidates.append(Path(runs_dir).expanduser().resolve().parent / ".env")
        except OSError:
            pass

    if provider_config._DEFAULT_DOTENV_PATHS is not None:
        candidates.extend(Path(p) for p in provider_config._DEFAULT_DOTENV_PATHS)
    elif not os.environ.get("PYTEST_CURRENT_TEST"):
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


def resolve_provider_api_key(
    provider: ProviderPreset,
    *,
    explicit_api_key: str | None = None,
    runs_dir: Path | None = None,
) -> str | None:
    """Resolve an API key from explicit input, environment, or ``.env`` files."""
    if isinstance(explicit_api_key, str) and explicit_api_key.strip():
        return explicit_api_key.strip()
    dotenv_paths = build_dotenv_search_paths(runs_dir=runs_dir)
    if provider == "unsloth-studio":
        return _resolve_unsloth_studio_api_key(None, dotenv_paths=dotenv_paths)
    spec = PROVIDER_SPECS[provider]
    value = lookup_env_or_dotenv(spec.key_env_candidates, dotenv_paths=dotenv_paths)
    if value is not None and value.strip():
        return value.strip()
    return None


def provider_key_env_name(
    preset: ProviderPreset | None,
    model: str = "",
) -> str:
    """Return the environment variable name to inject an ephemeral ``api_key`` under."""
    if preset is not None and preset in PROVIDER_SPECS:
        return PROVIDER_SPECS[preset].primary_key_env
    lowered = model.strip().lower()
    if lowered.startswith(("anthropic/", "claude-")):
        return DEFAULT_ANTHROPIC_KEY_ENV
    if lowered.startswith(("gemini/", "vertex_ai/", "gemini-")):
        return DEFAULT_GEMINI_KEY_ENV
    return DEFAULT_OPENAI_KEY_ENV


# ---------------------------------------------------------------------------
# Fast Parallel TCP Reachability & Offline Auto-Detection
# ---------------------------------------------------------------------------


def _tcp_probe_host(host: str, port: int, timeout: float) -> bool:
    """Fast single TCP connect check; returns False on any socket/DNS error."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _probe_all_providers_parallel(
    *,
    overall_budget: float | None = None,
) -> tuple[bool, dict[ProviderPreset, bool], str]:
    """Run all cloud + local TCP reachability probes in parallel with a hard wall-clock cap."""
    effective_budget = (
        _OVERALL_PROBE_BUDGET_SECONDS if overall_budget is None else overall_budget
    )
    results: dict[ProviderPreset, bool] = {}
    remaining = len(PROVIDER_ORDER)
    cond = threading.Condition()

    def _worker(spec: ProviderSpec) -> None:
        timeout = (
            _LOCAL_PROBE_TIMEOUT_SECONDS
            if spec.is_local
            else _CLOUD_PROBE_TIMEOUT_SECONDS
        )
        ok = False
        for host, port in spec.probe_hosts:
            if _tcp_probe_host(host, port, timeout):
                ok = True
                break
        with cond:
            nonlocal remaining
            results[spec.id] = ok
            remaining -= 1
            if remaining <= 0:
                cond.notify_all()

    for pid in PROVIDER_ORDER:
        spec = PROVIDER_SPECS[pid]
        threading.Thread(
            target=_worker,
            args=(spec,),
            name=f"probe-{pid}",
            daemon=True,
        ).start()

    deadline = time.monotonic() + max(0.05, effective_budget)
    with cond:
        while remaining > 0:
            wait_left = deadline - time.monotonic()
            if wait_left <= 0:
                break
            cond.wait(timeout=wait_left)
        reachability: dict[ProviderPreset, bool] = {
            pid: bool(results.get(pid, False)) for pid in PROVIDER_ORDER
        }

    internet_available = any(
        reachability[pid]
        for pid in PROVIDER_ORDER
        if not PROVIDER_SPECS[pid].is_local
    )
    return internet_available, reachability, _utc_now_iso()


def get_providers_status(
    *,
    refresh: bool = False,
    runs_dir: Path | None = None,
) -> ProvidersStatusResponse:
    """Return offline/online reachability (cached 20s) + live key-configuration status."""
    global _status_cache
    now_mono = time.monotonic()
    cached_snapshot: tuple[bool, dict[ProviderPreset, bool], str] | None = None
    if not refresh:
        with _status_cache_lock:
            if (
                _status_cache is not None
                and (now_mono - _status_cache[0]) < _STATUS_CACHE_TTL_SECONDS
            ):
                cached_snapshot = (
                    _status_cache[1],
                    dict(_status_cache[2]),
                    _status_cache[3],
                )

    if cached_snapshot is None:
        internet_available, reachability, checked_utc = _probe_all_providers_parallel()
        with _status_cache_lock:
            _status_cache = (
                time.monotonic(),
                internet_available,
                dict(reachability),
                checked_utc,
            )
    else:
        internet_available, reachability, checked_utc = cached_snapshot

    items: list[ProviderStatusItem] = []
    for pid in PROVIDER_ORDER:
        spec = PROVIDER_SPECS[pid]
        key_configured = bool(resolve_provider_api_key(pid, runs_dir=runs_dir))
        items.append(
            ProviderStatusItem(
                id=spec.id,
                label=spec.label,
                is_local=spec.is_local,
                default_api_base=spec.default_api_base,
                key_configured=key_configured,
                key_env_hint=spec.key_env_hint,
                reachable=reachability.get(pid),
            )
        )
    return ProvidersStatusResponse(
        internet_available=internet_available,
        checked_utc=checked_utc,
        providers=items,
    )


# ---------------------------------------------------------------------------
# Strict URL / SSRF Validation
# ---------------------------------------------------------------------------


def validate_loopback_base_url(raw_url: str) -> str:
    """Strict SSRF guard allowing ONLY loopback ``127.0.0.1`` / ``localhost`` / ``::1`` URLs."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise InvalidApiBaseError("api_base URL must not be empty.")
    try:
        parsed = urlparse(cleaned)
    except ValueError as exc:
        raise InvalidApiBaseError(f"Invalid api_base URL: {raw_url!r}") from exc
    if parsed.scheme not in ("http", "https"):
        raise SSRFGuardError(
            f"SSRF guard: unsupported URL scheme {parsed.scheme!r}; "
            "only http/https loopback URLs are allowed."
        )
    if parsed.username or parsed.password:
        raise SSRFGuardError(
            "SSRF guard: credentials in api_base URL are not allowed."
        )
    host = (parsed.hostname or "").strip().lower()
    if host not in LOOPBACK_HOSTS:
        raise SSRFGuardError(
            f"SSRF guard: host {host!r} is not allowed. "
            "Local model discovery only permits 127.0.0.1, localhost, or ::1."
        )
    return cleaned.rstrip("/")


def validate_cloud_base_url(raw_url: str) -> str:
    """Validate a cloud provider api_base (HTTPS public host or loopback; blocks metadata/private IPs)."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise InvalidApiBaseError("api_base URL must not be empty.")
    try:
        parsed = urlparse(cleaned)
    except ValueError as exc:
        raise InvalidApiBaseError(f"Invalid api_base URL: {raw_url!r}") from exc
    if parsed.scheme not in ("http", "https"):
        raise SSRFGuardError(
            f"SSRF guard: unsupported URL scheme {parsed.scheme!r}."
        )
    if parsed.username or parsed.password:
        raise SSRFGuardError(
            "SSRF guard: credentials in api_base URL are not allowed."
        )
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise InvalidApiBaseError(f"Invalid api_base URL (missing host): {raw_url!r}")
    if host in LOOPBACK_HOSTS:
        return cleaned.rstrip("/")
    if parsed.scheme != "https":
        raise SSRFGuardError(
            "SSRF guard: remote provider api_base must use https://."
        )
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and (
        ip.is_private
        or ip.is_link_local
        or ip.is_unspecified
        or ip.is_reserved
        or ip.is_multicast
    ):
        raise SSRFGuardError(
            f"SSRF guard: private/link-local IP host {host!r} is not allowed."
        )
    return cleaned.rstrip("/")


# ---------------------------------------------------------------------------
# Non-Chat Model Filtering & Flagship/Newest/Loaded Sorting
# ---------------------------------------------------------------------------

_CLOUD_NON_CHAT_RE = re.compile(
    r"(?:"
    r"embedding|(?:^|[-_/])embed(?:[-_/]|$)"
    r"|whisper|(?:^|[-_/])tts(?:[-_/]|$)|transcribe|diarize|speech|lyria|chirp"
    r"|native-audio|(?:^|[-_/])audio(?:[-_/]|$)"
    r"|dall-e|gpt-image|chatgpt-image|imagen|(?:^|[-_/])veo(?:[-_/]|$)|sora"
    r"|image-generation|image-preview|-image(?:$|-)"
    r"|moderation|realtime"
    r"|(?:^|[-_/])(?:babbage|davinci|curie|ada|aqa)(?:[-_/]|$)"
    r"|gpt-3\.5-turbo-instruct|text-similarity|text-search|code-search"
    r"|attribution|robotics|computer-use|shieldgemma"
    r")",
    re.IGNORECASE,
)

_LOCAL_NON_CHAT_RE = re.compile(
    r"(?:"
    r"embedding|(?:^|[-_/])embed(?:[-_/]|$)|rerank|bge-reranker"
    r"|whisper|(?:^|[-_/])tts(?:[-_/]|$)|dall-e|moderation|(?:^|[-_/])clip(?:[-_/]|$)"
    r")",
    re.IGNORECASE,
)

_DATED_SUFFIX_RE = re.compile(r"(?:-20\d{2}-?\d{2}-?\d{2}|-\d{3})$")
_VERSION_PAIR_RE = re.compile(r"(\d+)(?:[.\-](\d+))?")


def is_non_chat_model(model_id: str, *, is_local: bool) -> bool:
    """Return True when ``model_id`` is clearly a non-chat / non-text model."""
    pattern = _LOCAL_NON_CHAT_RE if is_local else _CLOUD_NON_CHAT_RE
    return bool(pattern.search(model_id.strip()))


@dataclass
class _RawModelEntry:
    id: str
    label: str
    loaded: bool | None = None
    created_sort: float = 0.0


def _iso_to_epoch(raw: Any) -> float:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            return datetime.fromisoformat(raw.strip().replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0
    return 0.0


_ANTHROPIC_DATE_SUFFIX_RE = re.compile(r"-(?:20\d{2}-?\d{2}-?\d{2}|\d{8})$")


def _anthropic_sort_key(entry: _RawModelEntry) -> tuple[Any, ...]:
    mid = entry.id.lower()
    is_dated = 1 if _DATED_SUFFIX_RE.search(mid) else 0
    base = _ANTHROPIC_DATE_SUFFIX_RE.sub("", mid)
    # Tier: opus (0) > sonnet (1) > haiku (2) > other (3)
    if "opus" in base:
        tier = 0
    elif "sonnet" in base:
        tier = 1
    elif "haiku" in base:
        tier = 2
    else:
        tier = 3

    major, minor = 0, 0
    # Match "claude-opus-4-6" / "claude-sonnet-4-5" OR "claude-3-7-sonnet"
    m_after_tier = re.search(r"(?:opus|sonnet|haiku)-(\d{1,2})(?:[.\-](\d{1,2}))?(?:$|[-])", base)
    m_before_tier = re.search(r"claude-(\d{1,2})(?:[.\-](\d{1,2}))?-(?:opus|sonnet|haiku)", base)
    if m_after_tier:
        major = int(m_after_tier.group(1))
        minor = int(m_after_tier.group(2) or 0)
    elif m_before_tier:
        major = int(m_before_tier.group(1))
        minor = int(m_before_tier.group(2) or 0)
    else:
        m_any = _VERSION_PAIR_RE.search(base)
        if m_any:
            major = int(m_any.group(1))
            minor = int(m_any.group(2) or 0)

    return (-major, -minor, tier, is_dated, -entry.created_sort, mid)


def _anthropic_is_recommended(entry: _RawModelEntry) -> bool:
    mid = entry.id.lower()
    if "haiku" in mid:
        return False
    m_after = re.search(r"(?:opus|sonnet)-(\d+)", mid)
    if m_after and int(m_after.group(1)) >= 4:
        return True
    return False


def _openai_sort_key(entry: _RawModelEntry) -> tuple[Any, ...]:
    mid = entry.id.lower()
    is_dated = 1 if _DATED_SUFFIX_RE.search(mid) else 0
    is_preview = 1 if ("preview" in mid or "search" in mid) else 0

    # Family rank: gpt-5+ (0), o-series (1), gpt-4.1/4.5 (2), gpt-4o (3), gpt-4 (4), gpt-3.5 (5), other (6)
    major, minor = 0, 0
    sub_rank = 1  # flagship=0, standard=1, mini=2, nano=3
    if "nano" in mid:
        sub_rank = 3
    elif "mini" in mid:
        sub_rank = 2
    elif "pro" in mid:
        sub_rank = 0

    m_gpt = re.match(r"^gpt-(\d+)(?:\.(\d+))?", mid)
    m_o = re.match(r"^o(\d+)(?:\.(\d+))?", mid)
    if m_gpt:
        major = int(m_gpt.group(1))
        minor = int(m_gpt.group(2) or 0)
        if major >= 5:
            family_rank = 0
        elif major == 4 and minor >= 1:
            family_rank = 2
        elif mid.startswith("gpt-4o"):
            family_rank = 3
        elif major == 4:
            family_rank = 4
        else:
            family_rank = 5
    elif m_o:
        family_rank = 1
        major = int(m_o.group(1))
        minor = int(m_o.group(2) or 0)
    elif mid.startswith("chatgpt-"):
        family_rank = 3
        major = 4
    else:
        family_rank = 6

    return (
        family_rank,
        -major,
        -minor,
        is_dated,
        is_preview,
        sub_rank,
        -entry.created_sort,
        mid,
    )


def _openai_is_recommended(entry: _RawModelEntry) -> bool:
    mid = entry.id.lower()
    if _DATED_SUFFIX_RE.search(mid) or "preview" in mid or "search" in mid:
        return False
    if re.match(r"^gpt-5(?:\.\d+)?(?:-(?:mini|pro))?$", mid):
        return True
    if mid in ("o3", "o4-mini", "gpt-4.1", "gpt-4o"):
        return True
    return False


def _gemini_sort_key(entry: _RawModelEntry) -> tuple[Any, ...]:
    mid = entry.id.lower()
    is_dated = 1 if _DATED_SUFFIX_RE.search(mid) else 0
    is_exp = 1 if ("-exp" in mid or "experimental" in mid) else 0

    if mid.startswith("gemini-"):
        family_rank = 0
    elif mid.startswith("gemma-"):
        family_rank = 1
    else:
        family_rank = 2

    major, minor = 0, 0
    m_ver = re.match(r"^(?:gemini|gemma)-(\d+)(?:\.(\d+))?", mid)
    if m_ver:
        major = int(m_ver.group(1))
        minor = int(m_ver.group(2) or 0)

    if "pro" in mid or "ultra" in mid:
        variant = 0
    elif "flash" in mid and "lite" not in mid:
        variant = 1
    elif "flash-lite" in mid or "lite" in mid:
        variant = 2
    else:
        variant = 3

    return (family_rank, -major, -minor, variant, is_exp, is_dated, mid)


def _gemini_is_recommended(entry: _RawModelEntry) -> bool:
    mid = entry.id.lower()
    if _DATED_SUFFIX_RE.search(mid) or "lite" in mid or "-exp" in mid:
        return False
    m_ver = re.match(r"^gemini-(\d+)(?:\.(\d+))?", mid)
    if not m_ver:
        return False
    major = int(m_ver.group(1))
    minor = int(m_ver.group(2) or 0)
    if major >= 3:
        return True
    if major == 2 and minor >= 5 and ("pro" in mid or "flash" in mid):
        return True
    return False


def _local_sort_key(entry: _RawModelEntry) -> tuple[Any, ...]:
    if entry.loaded is True:
        loaded_rank = 0
    elif entry.loaded is None:
        loaded_rank = 1
    else:
        loaded_rank = 2
    return (loaded_rank, entry.id.lower())


def _sort_and_build_options(
    provider: ProviderPreset,
    entries: Sequence[_RawModelEntry],
    *,
    include_all: bool,
) -> list[ProviderModelOption]:
    is_local = provider in LOCAL_PROVIDER_PRESETS
    filtered: list[_RawModelEntry] = []
    seen: set[str] = set()
    for entry in entries:
        mid = entry.id.strip()
        if not mid or mid in seen:
            continue
        if not include_all and is_non_chat_model(mid, is_local=is_local):
            continue
        seen.add(mid)
        filtered.append(entry)

    if is_local:
        filtered.sort(key=_local_sort_key)
        return [
            ProviderModelOption(
                id=e.id,
                label=e.label or e.id,
                loaded=e.loaded,
                recommended=(e.loaded is True),
            )
            for e in filtered
        ]

    if provider == "anthropic":
        filtered.sort(key=_anthropic_sort_key)
        rec_fn = _anthropic_is_recommended
    elif provider == "openai":
        filtered.sort(key=_openai_sort_key)
        rec_fn = _openai_is_recommended
    else:
        filtered.sort(key=_gemini_sort_key)
        rec_fn = _gemini_is_recommended

    options = [
        ProviderModelOption(
            id=e.id,
            label=e.label or e.id,
            loaded=None,
            recommended=rec_fn(e),
        )
        for e in filtered
    ]
    # If none matched strict flagship heuristics, mark up to top 2 as recommended.
    if options and not any(opt.recommended for opt in options):
        for idx in range(min(2, len(options))):
            options[idx] = options[idx].model_copy(update={"recommended": True})
    return options


# ---------------------------------------------------------------------------
# HTTP Model Discovery Across All 5 Providers
# ---------------------------------------------------------------------------


def _http_get_json(
    url: str,
    *,
    headers: Mapping[str, str],
    timeout: float,
    provider_label: str,
) -> tuple[Any | None, str | None]:
    """Issue a no-redirect GET expecting JSON; never echoes secrets in errors."""
    try:
        resp = httpx.get(
            url,
            headers=dict(headers),
            timeout=timeout,
            follow_redirects=False,
        )
    except Exception as exc:
        return None, f"Could not reach {provider_label}: {exc}"

    if 300 <= resp.status_code < 400:
        return (
            None,
            f"{provider_label} returned HTTP {resp.status_code} redirect; "
            "redirects are blocked for security.",
        )
    if resp.status_code in (401, 403):
        return (
            None,
            f"{provider_label} rejected authentication (HTTP {resp.status_code}). "
            "Check your API key or auth token.",
        )
    if resp.status_code < 200 or resp.status_code >= 300:
        return None, f"{provider_label} returned HTTP {resp.status_code}."

    try:
        return resp.json(), None
    except Exception as exc:
        return None, f"Invalid JSON from {provider_label}: {exc}"


def _parse_local_entries(payload: Any) -> list[_RawModelEntry]:
    raw_entries: list[Any] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("data"), list):
            raw_entries = payload["data"]
        elif isinstance(payload.get("models"), list):
            raw_entries = payload["models"]
    elif isinstance(payload, list):
        raw_entries = payload

    out: list[_RawModelEntry] = []
    for item in raw_entries:
        if isinstance(item, str) and item.strip():
            mid = item.strip()
            out.append(_RawModelEntry(id=mid, label=mid, loaded=None))
        elif isinstance(item, dict):
            raw_id = item.get("id") or item.get("name")
            if not raw_id:
                continue
            mid = str(raw_id).strip()
            if not mid:
                continue
            loaded: bool | None = None
            if isinstance(item.get("loaded"), bool):
                loaded = item["loaded"]
            elif isinstance(item.get("state"), str):
                st = item["state"].strip().lower()
                if st == "loaded":
                    loaded = True
                elif st in ("not-loaded", "unloaded"):
                    loaded = False
            display = str(item.get("display_name") or item.get("name") or mid).strip()
            out.append(
                _RawModelEntry(
                    id=mid,
                    label=display or mid,
                    loaded=loaded,
                    created_sort=_iso_to_epoch(item.get("created")),
                )
            )
    return out


def fetch_provider_models(
    req: ProviderModelsRequest,
    *,
    runs_dir: Path | None = None,
) -> ProviderModelsResponse:
    """Fetch, filter, and rank live models for any of the 5 supported providers."""
    spec = PROVIDER_SPECS[req.provider]
    raw_base = (
        req.api_base.strip()
        if isinstance(req.api_base, str) and req.api_base.strip()
        else spec.default_api_base
    )

    if spec.is_local:
        base_url = validate_loopback_base_url(raw_base)
    else:
        base_url = validate_cloud_base_url(raw_base)

    api_key = resolve_provider_api_key(
        req.provider,
        explicit_api_key=req.api_key,
        runs_dir=runs_dir,
    )

    if not spec.is_local and not api_key:
        return ProviderModelsResponse(
            ok=False,
            provider=req.provider,
            api_base=base_url,
            models=[],
            error=(
                f"No {spec.key_env_hint} configured in environment or .env. "
                f"Enter a session API key or set {spec.key_env_hint}."
            ),
        )

    if req.provider in LOCAL_PROVIDER_PRESETS:
        headers: dict[str, str] = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload, err = _http_get_json(
            f"{base_url}/models",
            headers=headers,
            timeout=3.0,
            provider_label=f"{spec.label} ({base_url})",
        )
        if err is not None:
            return ProviderModelsResponse(
                ok=False,
                provider=req.provider,
                api_base=base_url,
                models=[],
                error=err,
            )
        entries = _parse_local_entries(payload)
        options = _sort_and_build_options(
            req.provider, entries, include_all=req.include_all
        )
        return ProviderModelsResponse(
            ok=True,
            provider=req.provider,
            api_base=base_url,
            models=options,
            error=None,
        )

    if req.provider == "openai":
        assert api_key is not None
        payload, err = _http_get_json(
            f"{base_url}/models",
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            timeout=8.0,
            provider_label="OpenAI API",
        )
        if err is not None:
            return ProviderModelsResponse(
                ok=False,
                provider=req.provider,
                api_base=base_url,
                models=[],
                error=err,
            )
        raw_list = payload.get("data", []) if isinstance(payload, dict) else []
        entries = [
            _RawModelEntry(
                id=str(item["id"]).strip(),
                label=str(item["id"]).strip(),
                created_sort=_iso_to_epoch(item.get("created")),
            )
            for item in raw_list
            if isinstance(item, dict) and item.get("id")
        ]
        options = _sort_and_build_options(
            "openai", entries, include_all=req.include_all
        )
        return ProviderModelsResponse(
            ok=True,
            provider="openai",
            api_base=base_url,
            models=options,
            error=None,
        )

    if req.provider == "anthropic":
        assert api_key is not None
        payload, err = _http_get_json(
            f"{base_url}/models?limit=1000",
            headers={
                "Accept": "application/json",
                "x-api-key": api_key,
                "anthropic-version": ANTHROPIC_API_VERSION,
            },
            timeout=8.0,
            provider_label="Anthropic API",
        )
        if err is not None:
            return ProviderModelsResponse(
                ok=False,
                provider=req.provider,
                api_base=base_url,
                models=[],
                error=err,
            )
        raw_list = payload.get("data", []) if isinstance(payload, dict) else []
        entries = [
            _RawModelEntry(
                id=str(item["id"]).strip(),
                label=str(item.get("display_name") or item["id"]).strip(),
                created_sort=_iso_to_epoch(item.get("created_at")),
            )
            for item in raw_list
            if isinstance(item, dict) and item.get("id")
        ]
        options = _sort_and_build_options(
            "anthropic", entries, include_all=req.include_all
        )
        return ProviderModelsResponse(
            ok=True,
            provider="anthropic",
            api_base=base_url,
            models=options,
            error=None,
        )

    # Gemini (matches cli.py: x-goog-api-key header, models/ prefix stripped, generateContent filter)
    assert api_key is not None
    payload, err = _http_get_json(
        f"{base_url}/models?pageSize=1000",
        headers={
            "Accept": "application/json",
            "x-goog-api-key": api_key,
        },
        timeout=8.0,
        provider_label="Gemini API",
    )
    if err is not None:
        return ProviderModelsResponse(
            ok=False,
            provider=req.provider,
            api_base=base_url,
            models=[],
            error=err,
        )
    raw_list = payload.get("models", []) if isinstance(payload, dict) else []
    entries = []
    for item in raw_list:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        methods = item.get("supportedGenerationMethods") or ()
        if not req.include_all and "generateContent" not in methods:
            continue
        mid = str(item["name"]).removeprefix("models/").strip()
        if not mid:
            continue
        display = str(item.get("displayName") or mid).strip()
        entries.append(_RawModelEntry(id=mid, label=display or mid))
    options = _sort_and_build_options(
        "gemini", entries, include_all=req.include_all
    )
    return ProviderModelsResponse(
        ok=True,
        provider="gemini",
        api_base=base_url,
        models=options,
        error=None,
    )


def fetch_local_models(
    *,
    preset: ProviderPreset = "unsloth-studio",
    api_base: str | None = None,
    runs_dir: Path | None = None,
) -> LocalModelsResponse:
    """Backwards-compatible helper for ``GET /api/providers/local-models``."""
    spec = PROVIDER_SPECS[preset]
    raw_base = (
        api_base.strip()
        if isinstance(api_base, str) and api_base.strip()
        else (spec.default_api_base if spec.is_local else None)
    )
    if not raw_base:
        raise InvalidApiBaseError(
            f"Preset {preset!r} has no default local api_base; "
            "pass a loopback api_base or use preset=unsloth-studio / lm-studio."
        )
    base_url = validate_loopback_base_url(raw_base)
    # Automatically read UNSLOTH_STUDIO_API_KEY / UNSLOTH_STUDIO_AUTH_TOKEN or LM_STUDIO_API_KEY
    api_key = resolve_provider_api_key(preset, runs_dir=runs_dir)
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload, err = _http_get_json(
        f"{base_url}/models",
        headers=headers,
        timeout=2.5,
        provider_label=f"local model server at {base_url}",
    )
    if err is not None:
        return LocalModelsResponse(
            ok=False,
            api_base=base_url,
            models=[],
            loaded_models=[],
            error=err,
        )

    entries = _parse_local_entries(payload)
    loaded: list[str] = []
    others: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        if entry.id in seen:
            continue
        seen.add(entry.id)
        if entry.loaded is True:
            loaded.append(entry.id)
        else:
            others.append(entry.id)

    return LocalModelsResponse(
        ok=True,
        api_base=base_url,
        models=[*loaded, *others],
        loaded_models=loaded,
        error=None,
    )


__all__ = [
    "DEFAULT_LM_STUDIO_KEY_ENV",
    "InvalidApiBaseError",
    "LOOPBACK_HOSTS",
    "PROVIDER_ORDER",
    "PROVIDER_SPECS",
    "ProviderSpec",
    "SSRFGuardError",
    "build_dotenv_search_paths",
    "clear_provider_status_cache",
    "fetch_local_models",
    "fetch_provider_models",
    "get_providers_status",
    "is_non_chat_model",
    "provider_key_env_name",
    "resolve_provider_api_key",
    "validate_cloud_base_url",
    "validate_loopback_base_url",
]
