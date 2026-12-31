"""Command-line interface for auditable family reconstruction."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from cognate_reconstruction.agent import (
    DEFAULT_MAX_FAILED_NODES,
    MAX_PROTOCOL_FAILURE_RATE,
    AgenticNodeReconstructor,
    AgentOrchestrator,
    AgentTrajectory,
    CompositeEventSink,
    ConsoleEventSink,
    JsonlEventSink,
    JsonlTrajectorySink,
    LiteLLMProvider,
    ReconstructionService,
    TrajectoryDatasetBuilder,
    default_tool_registry,
)
from cognate_reconstruction.agent.context import ALLOWED_REPORT_EXTENSIONS
from cognate_reconstruction.agent.events import AgentEventKind
from cognate_reconstruction.agent.orchestrator import (
    DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
    validate_unknown_cost_reserve_usd,
)
from cognate_reconstruction.agent.family_orchestrator import (
    DEFAULT_FAMILY_MAX_TOOL_CALLS,
    DEFAULT_FAMILY_MAX_TURNS,
    FamilySessionOrchestrator,
    resolve_family_session_budgets,
)
from cognate_reconstruction.agent.hierarchical_orchestrator import (
    DEFAULT_HIERARCHICAL_THRESHOLD,
    HierarchicalFamilyOrchestrator,
    _save_workspace_v4_checkpoint,
)
from cognate_reconstruction.agent.providers.chat_template import (
    analyze_template,
    locate_lm_studio_template,
    locate_unsloth_studio_template,
    probe_reasoning_consumption,
)
from cognate_reconstruction.agent.providers.litellm_provider import (
    ReasoningHistory,
    anthropic_thinking_enabled,
    is_anthropic_route,
    normalize_anthropic_thinking_options,
    openai_requires_unit_temperature,
)
from cognate_reconstruction.agent.instructions import (
    INVENTORY_PROTOCOLS,
    load_agent_instructions,
    normalize_inventory_protocol,
)
from cognate_reconstruction.agent.request_journal import (
    REQUEST_JOURNAL_VERSION,
    USAGE_RECORDED_EVENT,
    JsonlRequestJournal,
    ResumeUsage,
    read_request_journal,
    reconcile_resume_usage,
    request_journal_path,
)
from cognate_reconstruction.agent.providers.pricing import load_price_table, price_for, price_setting
from cognate_reconstruction.agent.schemas import (
    COMMIT_REQUIREMENT_NOTES,
    SessionUsageTotals,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.units import alignment_identity
from cognate_reconstruction.benchmarks import (
    answer_key_path,
    available_definitions,
    available_synthetic_families,
    build_benchmark,
    definition_path,
    load_definition,
    payload_path,
    synthetic_definition_path,
)
from cognate_reconstruction.benchmarks.sweep import (
    aggregate as aggregate_seeds,
    oracle_ceiling as measure_oracle_ceiling,
    read_seed,
    render_text as render_sweep,
)
from cognate_reconstruction.benchmarks.registry import resolve_payload
from cognate_reconstruction.schemas.synthetic import (
    SyntheticAnswerKey,
    SyntheticFamilyDefinition,
)
from cognate_reconstruction.traversal.beam import (
    DEFAULT_SURVEY_CHILD_BEAM_TOP_K,
    BeamPolicy,
)
from cognate_reconstruction.synthesis import generate_family, score_run
from cognate_reconstruction.agent.provider_config import (
    api_key_from_environment,
    load_provider_options,
    load_provider_options_and_harness,
    lookup_env_or_dotenv,
)
from cognate_reconstruction.ingestion import (
    DEFAULT_SYNTHPHYLO_REGIME,
    DEFAULT_SYNTHPHYLO_VIEW,
    ingest_payload,
    load_cldf_dataset,
    load_cldf_wordlist_input,
    load_synthphylo_bundle,
    load_synthphylo_solver_input,
)
from cognate_reconstruction.inspect_run import DEFAULT_FORM_LIMIT, inspect_run
from cognate_reconstruction.ingestion.historical import (
    load_historical_lineage_bindings,
)
from cognate_reconstruction.ingestion.preparation import prepare_payload
from cognate_reconstruction.visualize_run import (
    DEFAULT_OUTPUT_NAME,
    DEFAULT_PAYLOAD_CHARS,
    DEFAULT_PORT,
    serve,
    visualize_run,
)
from cognate_reconstruction.schemas.anchors import AnchorFile
from cognate_reconstruction.schemas.historical import (
    HistoricalBindingFile,
    HistoricalFormRole,
    HistoricalTargetEvaluation,
)
from cognate_reconstruction.schemas.metrics import MetricDistribution
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.phoneme_classes import (
    PHONEME_CLASS_MODES,
    PhonemeClassFileSpec,
    load_phoneme_classes_file,
)
from cognate_reconstruction.schemas.rules import AnchorPolicy
from cognate_reconstruction.evaluation.synthphylo_eval import (
    workspace_to_synthphylo_submission,
)
from cognate_reconstruction.hitl import (
    CliLiveDashboard,
    InterventionQueue,
    WorkspaceEventBus,
)
from cognate_reconstruction.hitl.ui_trace import UITraceWriter
from cognate_reconstruction.schemas.wordlist_input import (
    InitialPromptPriors,
    WordlistInput,
    lexicons_to_wordlist_input,
)
from cognate_reconstruction.traversal import (
    CheckpointStore,
    FamilyCheckpoint,
    PlannedStop,
    RuleBasedReconstructor,
)
from cognate_reconstruction.traversal.checkpoint import CHECKPOINT_SCHEMA_VERSION_V4
from cognate_reconstruction.workspace import FamilyWorkspace

DEFAULT_LM_STUDIO_BASE = "http://localhost:1234/v1"
DEFAULT_UNSLOTH_STUDIO_BASE = "http://127.0.0.1:8888/v1"
DEFAULT_LOCAL_PROVIDER_TIMEOUT_SECONDS = 900.0
LOCAL_PROVIDER_PRESETS = frozenset({"unsloth-studio", "lm-studio"})
UNSLOTH_STUDIO_KEY_ENV_CANDIDATES = (
    "UNSLOTH_STUDIO_API_KEY",
    "UNSLOTH_STUDIO_AUTH_TOKEN",
)
DEFAULT_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_KEY_ENV = "GEMINI_API_KEY"
DEFAULT_OPENAI_BASE = "https://api.openai.com/v1"
DEFAULT_OPENAI_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_ANTHROPIC_BASE = "https://api.anthropic.com/v1"
DEFAULT_ANTHROPIC_KEY_ENV = "ANTHROPIC_API_KEY"
ANTHROPIC_API_VERSION = "2023-06-01"
REASONING_EFFORT_CHOICES = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)
# LiteLLM routes the Google AI Studio Gemini API under this prefix. Vertex AI is
# a different backend with its own credentials, so a model already named for one
# of them is left exactly as the user wrote it.
GEMINI_MODEL_PREFIX = "gemini/"
_EXPLICIT_GEMINI_PREFIXES = (GEMINI_MODEL_PREFIX, "vertex_ai/")
OPENAI_MODEL_PREFIX = "openai/"
_EXPLICIT_OPENAI_PREFIXES = (OPENAI_MODEL_PREFIX, "azure/")
ANTHROPIC_MODEL_PREFIX = "anthropic/"
_EXPLICIT_ANTHROPIC_PREFIXES = (ANTHROPIC_MODEL_PREFIX, "bedrock/", "vertex_ai/")


def _resolved_preset(args: argparse.Namespace) -> str | None:
    if bool(getattr(args, "lm_studio", False)):
        return "lm-studio"
    if bool(getattr(args, "unsloth_studio", False)):
        return "unsloth-studio"
    return getattr(args, "preset", None)


def _resolve_timeout_and_retry_window(
    args: argparse.Namespace,
    *,
    preset: str | None = None,
) -> tuple[float, float]:
    """Resolve effective provider timeout and per-request retry window.

    Local presets (`unsloth-studio`, `lm-studio`) default to a 900s single-request
    timeout when `--timeout` is not explicitly supplied, and a retry window of
    `max(1800.0, 2.0 * resolved_timeout)` when `--max-retry-seconds` is omitted so
    a single local timeout still leaves room for at least one retry attempt.
    Cloud presets keep the 300s timeout default and scale omitted
    `--max-retry-seconds` to `max(300.0, resolved_timeout)` so explicit longer
    timeouts (e.g. `--timeout 600`) are never silently truncated on Attempt 1.
    """
    resolved_preset = preset if preset is not None else _resolved_preset(args)
    explicit: set[str] = set(getattr(args, "_explicit_cli_flags", ()))
    is_local = resolved_preset in LOCAL_PROVIDER_PRESETS

    raw_timeout = float(args.timeout)
    if is_local and "timeout" not in explicit and raw_timeout == 300.0:
        resolved_timeout = DEFAULT_LOCAL_PROVIDER_TIMEOUT_SECONDS
    else:
        resolved_timeout = raw_timeout

    raw_max_retry = float(args.max_retry_seconds)
    if "max_retry_seconds" in explicit:
        resolved_max_retry = raw_max_retry
    elif is_local and raw_max_retry == 300.0:
        resolved_max_retry = max(1800.0, 2.0 * resolved_timeout)
    elif raw_max_retry == 300.0:
        resolved_max_retry = max(300.0, resolved_timeout)
    else:
        resolved_max_retry = raw_max_retry
    return resolved_timeout, resolved_max_retry


def _api_base(value: str) -> str:
    return value.rstrip("/")


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _auto_reasoning_history(args, preset, model, api_base, api_key, *, strict: bool) -> tuple[str, dict[str, Any]]:
    """Resolve `--reasoning-history auto` from the chat template (R03 §17a, §18, §20).

    Keep when the template renders resent reasoning and continues one model turn
    through tool results (Gemma 4); drop otherwise (Qwen3.6 opens a new turn
    that thinks by itself). Unless preflight is off, the server is also asked
    whether it renders the field. `auto` is the default: when nothing can be
    inferred it falls back to drop and says so; asked for explicitly
    (`strict`), it refuses instead.
    """
    requested = "auto" if strict else "auto (default)"
    if is_anthropic_route(model):
        return "drop", {"requested": requested, "reason": "Anthropic keeps signed thinking blocks"}
    if model.startswith(_EXPLICIT_GEMINI_PREFIXES):
        return "drop", {"requested": requested, "reason": "Gemini keeps thought signatures"}
    if preset == "openai":
        return "drop", {"requested": requested, "reason": "OpenAI cloud API manages reasoning server-side"}
    raw_model = model.removeprefix("openai/")

    def fallback(reason: str) -> tuple[str, dict[str, Any]]:
        if strict:
            raise ValueError(f"--reasoning-history auto: {reason}; choose keep or drop explicitly")
        print(f"reasoning history: {reason}; dropping earlier reasoning (pass --reasoning-history "
              "keep or drop to decide explicitly)", file=sys.stderr)
        return "drop", {"requested": requested, "reason": reason}

    try:
        if getattr(args, "chat_template", None):
            path = Path(args.chat_template)
            text, source, variables = path.read_text(), f"file:{path.name}", {}
        elif preset == "lm-studio" and (strict or not getattr(args, "no_preflight", False)):
            located = locate_lm_studio_template(raw_model)
            text, source, variables = located.text, f"lm-studio:{located.source}", located.variables
        elif preset == "unsloth-studio" and (strict or not getattr(args, "no_preflight", False)):
            located = locate_unsloth_studio_template(raw_model)
            text, source, variables = located.text, f"unsloth-studio:{located.source}", located.variables
        else:
            return fallback("no chat template to read (pass --chat-template)")
        analysis = analyze_template(text, variables)
    except (OSError, ValueError) as error:  # TemplateAnalysisError is a ValueError
        return fallback(str(error))
    record: dict[str, Any] = {
        "requested": requested, "template_source": source, "template_sha256": _hash_text(text),
        "template_variables": variables, "consumes_reasoning": analysis.consumes_reasoning,
        "new_turn_after_tool": analysis.new_turn_after_tool, "reason": analysis.reason, "probe": None,
    }
    if not getattr(args, "no_preflight", False) and api_base:
        try:
            if preset == "unsloth-studio":
                probe = probe_reasoning_consumption(
                    _api_base(api_base),
                    api_key,
                    raw_model,
                    extra_body={"enable_tools": False},
                )
            else:
                probe = probe_reasoning_consumption(_api_base(api_base), api_key, raw_model)
        except (OSError, KeyError, ValueError) as error:
            return fallback(f"the server probe failed: {error}")
        record["probe"] = probe
        if probe["consumed"] != analysis.consumes_reasoning:
            return fallback(
                f"the template says resent reasoning is {'rendered' if analysis.consumes_reasoning else 'ignored'}, "
                f"but the server {'rendered' if probe['consumed'] else 'ignored'} it")
    return analysis.mode, record


def _hash_json(value: object) -> str:
    return _hash_text(
        json.dumps(value, sort_keys=True, separators=(",", ":"))
    )


def _lm_studio_models(
    api_base: str,
    api_key: str | None,
) -> tuple[str, ...]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(f"{_api_base(api_base)}/models", headers=headers)
    try:
        with urlopen(request, timeout=10) as response:  # noqa: S310
            payload = json.load(response)
    except (OSError, URLError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"could not query LM Studio at {_api_base(api_base)!r}: {error}"
        ) from error
    models = payload.get("data", []) if isinstance(payload, dict) else []
    return tuple(
        str(model["id"])
        for model in models
        if isinstance(model, dict) and model.get("id")
    )


def _gemini_models(api_base: str, api_key: str) -> tuple[str, ...]:
    """List the Gemini models this key may call with generateContent.

    The key travels in ``x-goog-api-key`` rather than the ``?key=`` query
    parameter Google's examples show. Both authenticate; only the header keeps
    the secret out of URLs, which is where proxies and logs read them.
    """
    request = Request(
        f"{_api_base(api_base)}/models?pageSize=1000",
        headers={"Accept": "application/json", "x-goog-api-key": api_key},
    )
    try:
        with urlopen(request, timeout=30) as response:  # noqa: S310
            payload = json.load(response)
    except (OSError, URLError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"could not query the Gemini API at {_api_base(api_base)!r}: {error}"
        ) from error
    models = payload.get("models", []) if isinstance(payload, dict) else []
    return tuple(
        str(model["name"]).removeprefix("models/")
        for model in models
        if isinstance(model, dict)
        and model.get("name")
        and "generateContent" in (model.get("supportedGenerationMethods") or ())
    )


def _command_gemini_models(args: argparse.Namespace) -> None:
    api_key = api_key_from_environment(args.api_key_env)
    if api_key is None:
        raise ValueError("--api-key-env is required to query the Gemini API")
    for model_id in _gemini_models(args.api_base, api_key):
        print(model_id)


def _openai_models(api_base: str, api_key: str) -> tuple[str, ...]:
    """List model IDs exposed by the OpenAI API."""
    request = Request(
        f"{_api_base(api_base)}/models",
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urlopen(request, timeout=30) as response:  # noqa: S310
            payload = json.load(response)
    except (OSError, URLError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"could not query the OpenAI API at {_api_base(api_base)!r}: {error}"
        ) from error
    models = payload.get("data", []) if isinstance(payload, dict) else []
    return tuple(
        str(model["id"])
        for model in models
        if isinstance(model, dict) and model.get("id")
    )


def _command_openai_models(args: argparse.Namespace) -> None:
    api_key = api_key_from_environment(args.api_key_env)
    if api_key is None:
        raise ValueError("--api-key-env is required to query the OpenAI API")
    for model_id in _openai_models(args.api_base, api_key):
        print(model_id)


def _anthropic_models(api_base: str, api_key: str) -> tuple[str, ...]:
    """List model IDs exposed by the Anthropic Messages API.

    Authenticates via the ``x-api-key`` and ``anthropic-version`` headers so
    credentials never appear in URLs.
    """
    request = Request(
        f"{_api_base(api_base)}/models?limit=1000",
        headers={
            "Accept": "application/json",
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
        },
    )
    try:
        with urlopen(request, timeout=30) as response:  # noqa: S310
            payload = json.load(response)
    except (OSError, URLError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"could not query the Anthropic API at {_api_base(api_base)!r}: {error}"
        ) from error
    models = payload.get("data", []) if isinstance(payload, dict) else []
    return tuple(
        str(model["id"])
        for model in models
        if isinstance(model, dict) and model.get("id")
    )


def _command_anthropic_models(args: argparse.Namespace) -> None:
    api_key = api_key_from_environment(args.api_key_env)
    if api_key is None:
        raise ValueError("--api-key-env is required to query the Anthropic API")
    for model_id in _anthropic_models(args.api_base, api_key):
        print(model_id)


def _write_json(path: str | Path, content: str) -> None:
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(content + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _resolve_unsloth_studio_api_key(
    api_key_env: str | None,
    *,
    dotenv_paths: Sequence[Path] | None = None,
) -> str | None:
    if api_key_env is not None:
        return api_key_from_environment(api_key_env, dotenv_paths=dotenv_paths)
    value = lookup_env_or_dotenv(
        UNSLOTH_STUDIO_KEY_ENV_CANDIDATES,
        dotenv_paths=dotenv_paths,
    )
    if value is not None and value.strip():
        return value.strip()
    return None


def _unsloth_studio_models_payload(
    api_base: str,
    api_key: str | None,
) -> tuple[dict[str, Any], ...]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(f"{_api_base(api_base)}/models", headers=headers)
    try:
        with urlopen(request, timeout=10) as response:  # noqa: S310
            payload = json.load(response)
    except (OSError, URLError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"could not query Unsloth Studio at {_api_base(api_base)!r}: {error}"
        ) from error
    models = payload.get("data", []) if isinstance(payload, dict) else []
    return tuple(
        model
        for model in models
        if isinstance(model, dict) and model.get("id")
    )


def _unsloth_studio_models(
    api_base: str,
    api_key: str | None,
    *,
    loaded_only: bool = False,
) -> tuple[str, ...]:
    entries = _unsloth_studio_models_payload(api_base, api_key)
    return tuple(
        str(model["id"])
        for model in entries
        if not loaded_only or model.get("loaded") is True
    )


def _unsloth_studio_per_slot_watermark(
    api_base: str,
    api_key: str | None,
    raw_model: str,
    default_ceiling: int = DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
    *,
    model_entry: Mapping[str, Any] | None = None,
) -> int | None:
    """Derive a per-slot compaction watermark from Unsloth Studio's ``/v1/models`` metadata.

    When Unsloth Studio loads a model with ``parallel_slots > 1`` and the per-slot
    KV budget (``context_length // parallel_slots``) is below ``default_ceiling``,
    returns ``max(32_768, int(per_slot_tokens * 0.92))`` so compaction triggers
    before per-slot KV eviction. Otherwise returns ``None`` so the standard ceiling
    applies untouched.
    """
    entry = model_entry
    if entry is None:
        entries = _unsloth_studio_models_payload(api_base, api_key)
        entry = next(
            (item for item in entries if str(item.get("id")) == raw_model),
            None,
        )
    if not isinstance(entry, Mapping):
        return None
    raw_context = entry.get("context_length")
    if (
        isinstance(raw_context, bool)
        or not isinstance(raw_context, int)
        or raw_context <= 0
    ):
        return None
    raw_slots = entry.get("parallel_slots")
    if raw_slots is None:
        parallel_slots = 1
    elif (
        isinstance(raw_slots, bool)
        or not isinstance(raw_slots, int)
        or raw_slots < 1
    ):
        return None
    else:
        parallel_slots = raw_slots
    per_slot_tokens = raw_context // max(1, parallel_slots)
    if parallel_slots > 1 and per_slot_tokens < default_ceiling:
        return max(32_768, int(per_slot_tokens * 0.92))
    return None


def _command_unsloth_studio_models(args: argparse.Namespace) -> None:
    api_key = _resolve_unsloth_studio_api_key(args.api_key_env)
    entries = _unsloth_studio_models_payload(args.api_base, api_key)
    for entry in entries:
        if getattr(args, "loaded_only", False) and entry.get("loaded") is not True:
            continue
        model_id = str(entry["id"])
        if getattr(args, "verbose", False):
            loaded = entry.get("loaded")
            status = (
                "loaded"
                if loaded is True
                else ("unloaded" if loaded is False else "unknown")
            )
            print(f"{model_id}\t{status}")
        else:
            print(model_id)


def _command_models(args: argparse.Namespace) -> None:
    api_key = api_key_from_environment(args.api_key_env)
    for model_id in _lm_studio_models(args.api_base, api_key):
        print(model_id)


def _command_list_lexibank(args: argparse.Namespace) -> None:
    dataset = load_cldf_dataset(args.dataset)
    for lexicon in dataset.lexicons:
        print(
            "\t".join(
                (
                    lexicon.variety_id,
                    lexicon.name,
                    str(len(lexicon.forms)),
                    lexicon.source_glottocode or "",
                    lexicon.tree_glottocode or "",
                )
            )
        )


def _command_prepare_lexibank(args: argparse.Namespace) -> None:
    dataset = load_cldf_dataset(args.dataset)
    if args.historical_role and not args.historical_lineages:
        raise ValueError(
            "--historical-role is valid only with --historical-lineages; "
            "JSON binding files declare each role themselves"
        )
    if args.historical_bindings:
        binding_requests = HistoricalBindingFile.model_validate_json(
            Path(args.historical_bindings)
            .expanduser()
            .read_text(encoding="utf-8")
        )
    elif args.historical_lineages:
        if args.historical_role is None:
            raise ValueError(
                "--historical-lineages requires --historical-role target or anchor"
            )
        binding_requests = load_historical_lineage_bindings(
            args.historical_lineages,
            dataset_id=dataset.dataset_id,
            role=args.historical_role,
        )
    else:
        binding_requests = None
    newick = (
        Path(args.newick_file).expanduser().read_text(encoding="utf-8").strip()
        if args.newick_file
        else None
    )
    payload = prepare_payload(
        dataset,
        variety_ids=args.variety_id,
        concept_ids=args.concept_id,
        binding_requests=binding_requests,
        newick=newick,
        tree_method=args.tree_method,
    )
    _write_json(args.output, payload.model_dump_json(indent=2))
    tree_message = (
        f"validated and normalized supplied classification {args.newick_file}"
        if args.newick_file
        else (
            "no classification supplied; inference will use exploratory "
            f"lexical {args.tree_method} induction"
        )
    )
    lexicons = payload.lexicons
    print(
        f"wrote {args.output}: {len(lexicons)} dataset-scoped varieties, "
        f"{sum(len(item.forms) for item in lexicons)} tokenized evidence forms, "
        f"{len({form.concept_id for item in lexicons for form in item.forms})} concepts, "
        f"{len(payload.historical_form_bindings)} historical node binding(s); "
        f"{tree_message}",
        file=sys.stderr,
    )


def _command_prepare_synthphylo(args: argparse.Namespace) -> None:
    loaded = load_synthphylo_bundle(
        args.bundle,
        include_targets=not args.blind_only,
        regime=args.regime,
        view=args.view,
        k_max_alternatives=args.k_max_alternatives,
        verify_dataset_sha256=not args.no_verify_sha256,
        exclude_flagged_loans=args.exclude_flagged_loans,
        tree_source=args.tree_source,
        tree_method=args.tree_method,
    )
    _write_json(args.output, loaded.payload.model_dump_json(indent=2))
    lexicons = loaded.payload.lexicons
    num_forms = sum(len(item.forms) for item in lexicons)
    num_concepts = len({form.concept_id for item in lexicons for form in item.forms})
    if args.summary_json:
        summary: dict[str, Any] = {
            "family_id": loaded.family_id,
            "bundle_root": loaded.bundle_root,
            "output_path": str(Path(args.output).expanduser()),
            "regime": args.regime,
            "view": args.view,
            "include_targets": not args.blind_only,
            "tree_source": args.tree_source,
            "tree_origin": loaded.ingested.tree.origin.value,
            "num_varieties": len(lexicons),
            "num_forms": num_forms,
            "num_concepts": num_concepts,
            "num_historical_bindings": len(loaded.payload.historical_form_bindings),
            "validated_target_form_count": loaded.validated_target_form_count,
            "underdetermined_target_form_count": loaded.underdetermined_target_form_count,
            "provisional_proxy_target_form_count": loaded.provisional_proxy_target_form_count,
            "flagged_loan_form_ids": list(loaded.flagged_loan_form_ids),
            "excluded_loan_form_ids": list(loaded.excluded_loan_form_ids),
            "phoneme_classes_path": loaded.phoneme_classes_path,
            "manifest_dataset_sha256": (
                loaded.manifest.dataset_sha256 if loaded.manifest is not None else None
            ),
            "oracle_summary": (
                loaded.oracle_summary.model_dump(mode="json")
                if loaded.oracle_summary is not None
                else None
            ),
        }
        _write_json(
            args.summary_json,
            json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False),
        )
    print(
        f"wrote {args.output} ({loaded.family_id}): {len(lexicons)} varieties, "
        f"{num_forms} leaf forms, {num_concepts} concepts, "
        f"{len(loaded.payload.historical_form_bindings)} historical binding(s) "
        f"(validated={loaded.validated_target_form_count}, "
        f"underdetermined={loaded.underdetermined_target_form_count}, "
        f"provisional_proxy={loaded.provisional_proxy_target_form_count}); "
        f"flagged_loans={len(loaded.flagged_loan_form_ids)} "
        f"(excluded={len(loaded.excluded_loan_form_ids)}); "
        f"tree={loaded.ingested.tree.origin.value}",
        file=sys.stderr,
    )


def _command_build_benchmark(args: argparse.Namespace) -> None:
    if (args.name is None) == (args.definition is None):
        raise ValueError(
            "build-benchmark takes exactly one of --name or --definition; "
            f"defined benchmarks: {', '.join(available_definitions()) or 'none'}"
        )
    if args.name is not None:
        source = definition_path(args.name)
        if not source.exists():
            raise ValueError(
                f"no benchmark definition named {args.name!r}. Defined: "
                f"{', '.join(available_definitions()) or 'none'}"
            )
        default_output = payload_path(args.name)
    else:
        source = Path(args.definition).expanduser()
        default_output = None
    definition = load_definition(source)
    payload, report = build_benchmark(definition, base_path=source.parent)
    output = Path(args.output) if args.output else default_output
    if output is None:
        raise ValueError(
            "--output is required when a definition is given by path"
        )
    _write_json(output, payload.model_dump_json(indent=2))
    print(f"wrote {output}: {report.summary()}", file=sys.stderr)
    print(
        f"  dataset {report.dataset_path}",
        file=sys.stderr,
    )
    # The gold's nature is printed at build time, not only at scoring time. A
    # reconstruction benchmark whose answer key is itself a reconstruction
    # measures agreement with an analysis; saying so once the number exists is
    # already too late.
    for node_id, kind in zip(
        report.target_node_ids, report.gold_evidence_kinds, strict=True
    ):
        if kind == "reconstructed":
            print(
                f"  NOTE: gold at {node_id} is a published reconstruction, "
                "not an observation. Scores against it measure agreement with "
                "that analysis.",
                file=sys.stderr,
            )
    if definition.provenance.leakage_note:
        print(f"  leakage: {definition.provenance.leakage_note}", file=sys.stderr)


def _command_build_synthetic(args: argparse.Namespace) -> None:
    if (args.name is None) == (args.definition is None):
        raise ValueError(
            "build-synthetic takes exactly one of --name or --definition; "
            "defined families: "
            f"{', '.join(available_synthetic_families()) or 'none'}"
        )
    if args.name is not None:
        source = synthetic_definition_path(args.name)
        if not source.exists():
            raise ValueError(
                f"no synthetic family named {args.name!r}. Defined: "
                f"{', '.join(available_synthetic_families()) or 'none'}"
            )
        default_output = payload_path(args.name)
        default_key = answer_key_path(args.name)
    else:
        source = Path(args.definition).expanduser()
        default_output = default_key = None
    definition = SyntheticFamilyDefinition.model_validate_json(
        source.read_text(encoding="utf-8")
    )
    result = generate_family(definition)
    output = Path(args.output) if args.output else default_output
    key_output = Path(args.answer_key) if args.answer_key else default_key
    if output is None or key_output is None:
        raise ValueError(
            "--output and --answer-key are both required when a definition is "
            "given by path"
        )
    if output.resolve() == key_output.resolve():
        raise ValueError(
            "the answer key must not be written over the payload: it is the "
            "one artifact the model must never see"
        )
    _write_json(output, result.payload.model_dump_json(indent=2))
    _write_json(key_output, result.answer_key.model_dump_json(indent=2))
    print(f"wrote {output}: {result.summary()}", file=sys.stderr)
    print(
        f"wrote {key_output}: the answer key, which is NOT part of the "
        "benchmark input and must not be given to a model",
        file=sys.stderr,
    )


def _command_score_synthetic(args: argparse.Namespace) -> None:
    answer_key = SyntheticAnswerKey.model_validate_json(
        Path(args.answer_key).expanduser().read_text(encoding="utf-8")
    )
    trajectories = TrajectoryDatasetBuilder.read_jsonl(
        Path(args.run_dir).expanduser() / "trajectories.jsonl"
    )
    score = score_run(answer_key, trajectories)
    print(json.dumps(score.as_dict(), indent=2, sort_keys=True))


def _seed_provider_config(
    base: str | None,
    seed_value: int,
    destination: Path,
) -> str | None:
    """Write a per-repetition provider config carrying an explicit `seed`.

    Only used when `--provider-seed-base` is given. Without it, repetitions
    differ by whatever nondeterminism the provider has, which is the honest
    default: a "seed" here is a repetition index and the runner never pretends
    it controls the sampler unless the provider is told a seed.
    """
    options = load_provider_options(base) if base else {}
    options["seed"] = seed_value
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(options, indent=2) + "\n", encoding="utf-8")
    return str(destination)


def _command_run_benchmark(args: argparse.Namespace) -> None:
    if args.seeds < 1:
        raise ValueError("--seeds must be at least 1")
    if args.preset == "gemini" and args.provider_seed_base is not None:
        raise ValueError(
            "--provider-seed-base cannot be honoured by the Gemini API, which "
            "has no seed; run the sweep without it and read the spread as the "
            "provider nondeterminism it is"
        )
    if args.preset == "anthropic" and args.provider_seed_base is not None:
        raise ValueError(
            "--provider-seed-base cannot be honoured by the Anthropic API, which "
            "has no seed; run the sweep without it and read the spread as the "
            "provider nondeterminism it is"
        )
    _parse_phoneme_class_config(args)
    payload_path = resolve_payload(args.benchmark)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    outcomes = []
    for index in range(args.seeds):
        run_dir = out_dir / f"seed-{index:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = f"{args.run_id_prefix}-seed{index:02d}"
        provider_config = args.provider_config
        if args.provider_seed_base is not None:
            provider_config = _seed_provider_config(
                args.provider_config,
                args.provider_seed_base + index,
                run_dir / "provider-config.json",
            )
        command = [
            sys.executable,
            "-m",
            "cognate_reconstruction.cli",
            "infer",
            "--input",
            str(payload_path),
            "--model",
            args.model,
            "--output",
            str(run_dir / "result.json"),
            "--trajectories",
            str(run_dir / "trajectories.jsonl"),
            "--events",
            str(run_dir / "events.jsonl"),
            "--checkpoint",
            str(run_dir / "checkpoint.json"),
            "--run-id",
            run_id,
            "--beam-width",
            str(args.beam_width),
            "--max-turns",
            str(args.max_turns),
            "--max-tool-calls",
            str(args.max_tool_calls),
            "--max-failed-nodes",
            str(args.max_failed_nodes),
        ]
        if args.preset:
            command += ["--preset", args.preset]
        if args.reasoning_effort:
            command += ["--reasoning-effort", args.reasoning_effort]
        if args.temperature is not None:
            command += ["--temperature", str(args.temperature)]
        if args.api_base:
            command += ["--api-base", args.api_base]
        if provider_config:
            command += ["--provider-config", provider_config]
        if args.quiet:
            command.append("--quiet")
        if getattr(args, "normalize_column_outcomes", False):
            command.append("--normalize-column-outcomes")
        if getattr(args, "soft_unequal_alternatives", False):
            command.append("--soft-unequal-alternatives")
        if getattr(args, "expand_single_unit_residue_ties", False):
            command.append("--expand-single-unit-residue-ties")
        if getattr(args, "survey_child_beam_top_k", None) is not None:
            command += ["--survey-child-beam-top-k", str(args.survey_child_beam_top_k)]
        if getattr(args, "max_group_deviations", None) is not None:
            command += ["--max-group-deviations", str(args.max_group_deviations)]
        if getattr(args, "peripheral_residue_policy", None) not in (
            None,
            "witness_default",
        ):
            command += [
                "--peripheral-residue-policy",
                str(args.peripheral_residue_policy),
            ]
        phoneme_class_mode = getattr(args, "phoneme_class_mode", "off") or "off"
        if phoneme_class_mode != "off":
            command += ["--phoneme-class-mode", str(phoneme_class_mode)]
        if getattr(args, "phoneme_classes_file", None):
            command += ["--phoneme-classes-file", str(args.phoneme_classes_file)]
        for extension in getattr(args, "report_extensions", None) or ():
            command += ["--report-extension", extension]
        command += list(args.infer_arg or ())
        print(
            f"seed {index}: {' '.join(command[3:])}",
            file=sys.stderr,
        )
        # One subprocess per repetition, so a seed that crashes the interpreter
        # costs one seed rather than the sweep. That is the whole reason this
        # is not an in-process loop.
        #
        # Both streams go straight to files rather than through a pipe: a node
        # session can take minutes, and a sweep that buffers its child's output
        # shows a human nothing until the seed is over. `tail -f` on
        # stderr.log is the live view.
        stderr_path = run_dir / "stderr.log"
        with (run_dir / "console.log").open(
            "w", encoding="utf-8"
        ) as console, stderr_path.open("w", encoding="utf-8") as errors:
            completed = subprocess.run(
                command,
                stdout=console,
                stderr=errors,
                text=True,
                check=False,
            )
        stderr_tail = stderr_path.read_text(encoding="utf-8").strip()[-800:]
        outcomes.append(
            read_seed(
                index,
                run_id,
                run_dir,
                completed.returncode,
                stderr_tail=stderr_tail,
                payload=WorkbenchPayload.model_validate_json(payload_path.read_text(encoding="utf-8")),
            )
        )
        status = "wrote result.json" if outcomes[-1].result_written else (
            "ABANDONED, no result.json"
        )
        print(
            f"seed {index}: exit {completed.returncode}, {status}, "
            f"{outcomes[-1].nodes_committed} of "
            f"{outcomes[-1].nodes_attempted} nodes committed",
            file=sys.stderr,
        )
    summary = aggregate_seeds(
        outcomes,
        benchmark=str(payload_path),
        model=args.model,
        oracle=(
            None
            if args.no_oracle
            else measure_oracle_ceiling(payload_path, args.beam_width)
        ),
    )
    _write_json(out_dir / "aggregate.json", json.dumps(summary, indent=2))
    report = render_sweep(summary)
    (out_dir / "aggregate.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    print(
        f"wrote {out_dir / 'aggregate.json'} and {out_dir / 'aggregate.txt'}",
        file=sys.stderr,
    )


ABSENT_COMPONENT_DIGEST = "absent"
"""Recorded for an optional input that was not supplied at all.

Distinguishing "no anchors" from "these anchors" is the point: supplying an
anchor file to a resume that had none is exactly as much of a change as editing
one.
"""


def _parse_survey_child_beam_top_k(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(
            "--survey-child-beam-top-k must be a positive integer or none/all/0"
        )
    if isinstance(raw, int):
        if raw == 0:
            return None
        if raw < 0:
            raise ValueError(
                "--survey-child-beam-top-k must be a positive integer or none/all/0"
            )
        return raw
    text = str(raw).strip().lower()
    if text in {"none", "all", "0", "unlimited"}:
        return None
    try:
        value = int(text)
    except ValueError as error:
        raise ValueError(
            "--survey-child-beam-top-k must be a positive integer or none/all/0"
        ) from error
    if value <= 0:
        raise ValueError(
            "--survey-child-beam-top-k must be a positive integer or none/all/0"
        )
    return value


def _parse_max_group_deviations(
    raw: Any,
    *,
    soft_unequal_alternatives: bool,
    expand_single_unit_residue_ties: bool,
) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(
            "--max-group-deviations must be a non-negative integer, auto, or none/unlimited"
        )
    if isinstance(raw, int):
        if raw < 0:
            raise ValueError(
                "--max-group-deviations must be a non-negative integer, auto, or none/unlimited"
            )
        return raw
    text = str(raw).strip().lower()
    if text == "auto":
        return (
            1
            if (soft_unequal_alternatives or expand_single_unit_residue_ties)
            else None
        )
    if text in {"none", "unlimited"}:
        return None
    try:
        value = int(text)
    except ValueError as error:
        raise ValueError(
            "--max-group-deviations must be a non-negative integer, auto, or none/unlimited"
        ) from error
    if value < 0:
        raise ValueError(
            "--max-group-deviations must be a non-negative integer, auto, or none/unlimited"
        )
    return value


def _parse_phoneme_class_config(
    args: argparse.Namespace,
    *,
    compatibility_policy: str = "operational-retry-v1",
) -> tuple[str, Path | None, PhonemeClassFileSpec | None, str | None]:
    """Validate `--phoneme-class-mode` / `--phoneme-classes-file` and load file spec if set."""
    if compatibility_policy == "strict-v1":
        return "off", None, None, None
    mode = getattr(args, "phoneme_class_mode", "off") or "off"
    if mode not in PHONEME_CLASS_MODES:
        raise ValueError(
            f"--phoneme-class-mode must be one of {PHONEME_CLASS_MODES}, got {mode!r}"
        )
    raw_file = getattr(args, "phoneme_classes_file", None)
    if mode == "file" and not raw_file:
        raise ValueError(
            "--phoneme-classes-file PATH is required when --phoneme-class-mode=file"
        )
    if mode != "file" and raw_file:
        raise ValueError(
            "--phoneme-classes-file is only valid with --phoneme-class-mode=file"
        )
    if mode == "file":
        path = Path(raw_file).expanduser()
        raw_text = path.read_text(encoding="utf-8")
        file_sha256 = _hash_text(raw_text)
        spec = load_phoneme_classes_file(path)
        return mode, path, spec, file_sha256
    return mode, None, None, None


def _behavioural_input_digests(
    args: argparse.Namespace,
    *,
    compatibility_policy: str = "operational-retry-v1",
) -> dict[str, str]:
    """Digest the model-visible inputs that are not plain CLI scalars.

    These are the inputs a checkpoint hash kept missing: the instruction text
    the model is given, the tool schemas it is given, and any external anchor
    file. The first two use the same derivation as
    `AgentOrchestrator._trajectory`, so a checkpoint and a trajectory written by
    the same run report identical digests.

    Keys are the human-readable phrases used in the refused-resume message.
    """
    protocol = normalize_inventory_protocol(
        getattr(args, "inventory_protocol", "stored-hypothesis")
    )
    definitions = default_tool_registry(inventory_protocol=protocol).definitions()
    digests = {
        "the evidence/assembly contract": _hash_json(alignment_identity(LingPyAligner())),
        "the agent instructions": _hash_text(_selected_instructions(args)),
        "the node commit requirements": _hash_json(COMMIT_REQUIREMENT_NOTES),
        "the tool schemas": _hash_json(
            [definition.model_dump(mode="json") for definition in definitions]
        ),
        "the anchor file": (
            _hash_text(
                Path(args.anchors).expanduser().read_text(encoding="utf-8")
            )
            if args.anchors
            else ABSENT_COMPONENT_DIGEST
        ),
    }
    if compatibility_policy != "strict-v1":
        top_k = _parse_survey_child_beam_top_k(
            getattr(args, "survey_child_beam_top_k", DEFAULT_SURVEY_CHILD_BEAM_TOP_K)
        )
        digests["the child beam survey cap"] = (
            _hash_json({"survey_child_beam_top_k": top_k})
            if top_k is not None
            else ABSENT_COMPONENT_DIGEST
        )
        peripheral_policy = (
            getattr(args, "peripheral_residue_policy", "witness_default")
            or "witness_default"
        )
        digests["the peripheral residue policy"] = (
            _hash_json({"peripheral_residue_policy": peripheral_policy})
            if peripheral_policy != "witness_default"
            else ABSENT_COMPONENT_DIGEST
        )
        phoneme_class_mode, _, _, phoneme_classes_file_sha256 = (
            _parse_phoneme_class_config(
                args, compatibility_policy=compatibility_policy
            )
        )
        digests["the phoneme class configuration"] = (
            ABSENT_COMPONENT_DIGEST
            if phoneme_class_mode == "off"
            else _hash_json(
                {
                    "phoneme_class_mode": phoneme_class_mode,
                    "phoneme_classes_file_sha256": phoneme_classes_file_sha256,
                }
            )
        )
    return digests


def _selected_instructions(args: argparse.Namespace) -> str:
    path = getattr(args, "agent_instructions", None)
    if path:
        return Path(path).expanduser().read_text(encoding="utf-8")
    protocol = normalize_inventory_protocol(
        getattr(args, "inventory_protocol", "stored-hypothesis")
    )
    try:
        return load_agent_instructions(inventory_protocol=protocol)
    except TypeError:
        return load_agent_instructions()


GIVE_UP_COMPONENT = "the give-up thresholds"
"""Name under which the give-up thresholds are recorded in a checkpoint."""

RETRY_COMPONENT = "the operational retry settings"
COMPACTION_COMPONENT = "the context compaction thresholds"
ADVISORY_CONFIGURATION_COMPONENTS = frozenset(
    {GIVE_UP_COMPONENT, RETRY_COMPONENT, COMPACTION_COMPONENT}
)
"""Configuration components recorded in a checkpoint but *not* hashed into it.

These decide when the harness stops trying, and nothing else: they cannot
change a committed rule, a validated cascade, or a beam. Hashing them meant
that the one configuration change a stall invites — loosen the thresholds and
resume — was the change that invalidated the checkpoint, so recovering from a
protocol stall required re-running the whole family. They stay recorded so a
resume can *report* that they moved; they are simply not grounds to refuse one.
"""


def _give_up_thresholds(args: argparse.Namespace) -> dict[str, Any]:
    """The settings that decide when the harness gives up on a call or a node."""
    return {
        "max_repeated_tool_failures": args.max_repeated_tool_failures,
        "stall_window_calls": args.stall_window_calls,
        "max_truncated_responses": args.max_truncated_responses,
        "allow_truncation_backoff": args.allow_truncation_backoff,
        "truncation_max_tokens_ceiling": args.truncation_max_tokens_ceiling,
        "fail_fast": args.fail_fast,
        "max_failed_nodes": args.max_failed_nodes,
    }


DEFAULT_TEMPERATURE = 0.1
# Google's own guidance, and LiteLLM warns on every call below it: a Gemini 3
# model sampled under 1.0 can loop, reason worse, and fail outright on hard
# tasks. The harness default of 0.1 is right for a local server and wrong here,
# so the preset carries its own. An explicit --temperature still wins; this only
# decides what "unset" means.
GEMINI_DEFAULT_TEMPERATURE = 1.0


GEMINI_THINKING_TRANSPORT = "gemini-thinking-level-v1"


_GEMINI_4_UNNUMBERED_ALIAS_RE = re.compile(
    r"^gemini-(?:helium|neon|hydrogen|carbon|argon)(?:$|-)"
)


def _gemini_thinking_level_model(model: str) -> bool:
    """Is this a Gemini 3+ model routed through LiteLLM's Gemini adapters?"""
    route, _, raw = model.partition("/")
    if f"{route}/" not in _EXPLICIT_GEMINI_PREFIXES:
        return False
    if _GEMINI_4_UNNUMBERED_ALIAS_RE.match(raw):
        return True
    match = re.match(r"gemini-(\d+)", raw)
    return match is not None and int(match.group(1)) >= 3


def _resolved_temperature(
    requested: float | None,
    preset: str | None,
    *,
    model: str = "",
    reasoning_effort: str | None = None,
    provider_options: Mapping[str, Any] | None = None,
) -> float:
    if preset == "openai":
        requires_unit = openai_requires_unit_temperature(model, reasoning_effort)
        if requested is not None:
            if requires_unit and requested != 1.0:
                raise ValueError(
                    f"OpenAI reasoning model {model!r} requires temperature=1.0 "
                    f"(got --temperature {requested})"
                )
            return requested
        return 1.0 if requires_unit else DEFAULT_TEMPERATURE
    if preset == "anthropic" or (model and is_anthropic_route(model)):
        thinking_active = anthropic_thinking_enabled(reasoning_effort, provider_options)
        if requested is not None:
            if thinking_active and requested != 1.0:
                raise ValueError(
                    "Anthropic requires temperature=1.0 when extended/adaptive "
                    f"thinking is enabled (got --temperature {requested})"
                )
            return requested
        return 1.0 if thinking_active else DEFAULT_TEMPERATURE
    if requested is not None:
        return requested
    return (
        GEMINI_DEFAULT_TEMPERATURE
        if preset == "gemini"
        else DEFAULT_TEMPERATURE
    )


def _beam_policy_and_extensions_from_args(
    args: argparse.Namespace,
    *,
    compatibility_policy: str = "operational-retry-v1",
) -> tuple[BeamPolicy, tuple[str, ...]]:
    tied_confidence_threshold = getattr(args, "tied_confidence_threshold", None)
    if tied_confidence_threshold is not None:
        if (
            isinstance(tied_confidence_threshold, bool)
            or not isinstance(tied_confidence_threshold, (int, float))
            or not math.isfinite(tied_confidence_threshold)
            or not (0.0 <= tied_confidence_threshold < 1.0)
        ):
            raise ValueError(
                "--tied-confidence-threshold must be finite and in [0.0, 1.0)"
            )
        tied_confidence_threshold = float(tied_confidence_threshold)
    normalize_column_outcomes = bool(getattr(args, "normalize_column_outcomes", False))
    soft_unequal_alternatives = bool(getattr(args, "soft_unequal_alternatives", False))
    expand_single_unit_residue_ties = bool(
        getattr(args, "expand_single_unit_residue_ties", False)
    )
    if compatibility_policy == "strict-v1":
        survey_child_beam_top_k = None
        max_group_deviations = None
        peripheral_residue_policy = "witness_default"
    else:
        survey_child_beam_top_k = _parse_survey_child_beam_top_k(
            getattr(args, "survey_child_beam_top_k", DEFAULT_SURVEY_CHILD_BEAM_TOP_K)
        )
        max_group_deviations = _parse_max_group_deviations(
            getattr(args, "max_group_deviations", "auto"),
            soft_unequal_alternatives=soft_unequal_alternatives,
            expand_single_unit_residue_ties=expand_single_unit_residue_ties,
        )
        peripheral_residue_policy = (
            getattr(args, "peripheral_residue_policy", "witness_default")
            or "witness_default"
        )
        if peripheral_residue_policy not in ("witness_default", "cladistic_tie"):
            raise ValueError(
                "--peripheral-residue-policy must be 'witness_default' or 'cladistic_tie'"
            )
    raw_extensions = getattr(args, "report_extensions", None) or ()
    unknown = sorted(set(raw_extensions) - ALLOWED_REPORT_EXTENSIONS)
    if unknown:
        raise ValueError(
            f"unknown --report-extension values: {unknown}; "
            f"allowed: {sorted(ALLOWED_REPORT_EXTENSIONS)}"
        )
    report_extensions = tuple(sorted(set(raw_extensions)))
    policy = BeamPolicy(
        normalize_column_outcomes=normalize_column_outcomes,
        soft_unequal_alternatives=soft_unequal_alternatives,
        expand_single_unit_residue_ties=expand_single_unit_residue_ties,
        tied_confidence_threshold=tied_confidence_threshold,
        survey_child_beam_top_k=survey_child_beam_top_k,
        max_group_deviations=max_group_deviations,
        peripheral_residue_policy=peripheral_residue_policy,
    )
    return policy, report_extensions


def _parse_cli_loop_limit(raw: str) -> int | None:
    """Parse ``--max-turns`` / ``--max-tool-calls`` accepting positive ints, ``0``, or ``none``."""
    stripped = str(raw).strip().lower()
    if stripped in {"none", "unlimited"}:
        return None
    try:
        value = int(stripped)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"expected an integer or 'none', got {raw!r}"
        ) from error
    return value


def _validate_compaction_watermark_tokens(
    value: int | None,
    *,
    flag_name: str = "--compaction-watermark-tokens",
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 8192:
        raise ValueError(f"{flag_name} must be an integer >= 8192")
    return value


def _provider_and_configuration(
    args: argparse.Namespace,
    *, compatibility_policy: str = "operational-retry-v1",
) -> tuple[LiteLLMProvider, str, dict[str, Any], dict[str, str]]:
    beam_policy, report_extensions = _beam_policy_and_extensions_from_args(
        args, compatibility_policy=compatibility_policy
    )
    phoneme_class_mode, _, _, phoneme_classes_file_sha256 = (
        _parse_phoneme_class_config(
            args, compatibility_policy=compatibility_policy
        )
    )
    tied_confidence_threshold = getattr(args, "tied_confidence_threshold", None)
    if tied_confidence_threshold is not None:
        tied_confidence_threshold = float(tied_confidence_threshold)
    compaction_watermark_tokens = _validate_compaction_watermark_tokens(
        getattr(args, "compaction_watermark_tokens", None),
        flag_name="--compaction-watermark-tokens",
    )
    resume_compaction_watermark_tokens = _validate_compaction_watermark_tokens(
        getattr(args, "resume_compaction_watermark_tokens", None),
        flag_name="--resume-compaction-watermark-tokens",
    )
    options, harness_config = load_provider_options_and_harness(args.provider_config)
    effective_compaction_watermark_tokens = (
        resume_compaction_watermark_tokens
        if resume_compaction_watermark_tokens is not None
        else compaction_watermark_tokens
    )
    if (
        effective_compaction_watermark_tokens is None
        and harness_config is not None
        and harness_config.default_compaction_watermark_tokens is not None
    ):
        effective_compaction_watermark_tokens = (
            harness_config.default_compaction_watermark_tokens
        )
    if harness_config is not None and effective_compaction_watermark_tokens is not None:
        raw_max_tok = options.get("max_tokens")
        max_tok = (
            int(raw_max_tok)
            if isinstance(raw_max_tok, int) and not isinstance(raw_max_tok, bool)
            else None
        )
        harness_config.validate_watermark(
            effective_compaction_watermark_tokens,
            max_tokens=max_tok,
        )
    auto_compaction_watermark_tokens: int | None = None
    lm_studio_flag = bool(getattr(args, "lm_studio", False))
    unsloth_studio_flag = bool(getattr(args, "unsloth_studio", False))
    if lm_studio_flag and unsloth_studio_flag:
        raise ValueError("--lm-studio and --unsloth-studio are mutually exclusive")
    if lm_studio_flag:
        preset = "lm-studio"
    elif unsloth_studio_flag:
        preset = "unsloth-studio"
    else:
        preset = args.preset
    api_key_env = args.api_key_env
    if preset == "gemini" and api_key_env is None:
        api_key_env = DEFAULT_GEMINI_KEY_ENV
    elif preset == "openai" and api_key_env is None:
        api_key_env = DEFAULT_OPENAI_KEY_ENV
    elif preset == "anthropic" and api_key_env is None:
        api_key_env = DEFAULT_ANTHROPIC_KEY_ENV
    if preset == "unsloth-studio":
        api_key = _resolve_unsloth_studio_api_key(api_key_env)
    else:
        api_key = api_key_from_environment(api_key_env)
    model = args.model
    api_base = _api_base(args.api_base) if args.api_base else None
    reasoning_transport = None
    if args.reasoning_effort is not None:
        # Gemini 3 thinks at "low" unless told otherwise, and the comparative
        # method is not a low-thinking task. Passed as the OpenAI-shaped name so
        # every backend that has a reasoning control gets it, except for the
        # Gemini 3+ and Anthropic models handled after routing below.
        options["reasoning_effort"] = args.reasoning_effort
    if preset == "gemini":
        assert api_key is not None  # the preset always names a key variable
        api_base = api_base or DEFAULT_GEMINI_BASE
        if not model.startswith(_EXPLICIT_GEMINI_PREFIXES):
            model = f"{GEMINI_MODEL_PREFIX}{model}"
        raw_model = model.partition("/")[2]
        if "seed" in options:
            # The sweep's --provider-seed-base writes this. Gemini has no seed,
            # so repetitions that look seeded would not be; say so here rather
            # than let LiteLLM reject every call, or silently drop the option
            # and record a seed the provider never saw.
            raise ValueError(
                "the Gemini API does not support 'seed'; drop the option (and "
                "--provider-seed-base) and let the sweep report the spread it "
                "actually measured"
            )
        if not args.no_preflight:
            available = _gemini_models(api_base, api_key)
            if raw_model not in available:
                rendered = ", ".join(available) if available else "no models reported"
                raise ValueError(
                    f"model {raw_model!r} is not served by the Gemini API; "
                    f"available: {rendered}"
                )
        # LiteLLM addresses google_ai_studio by its own default host, and only
        # honours an override given as api_base. Passing the default back would
        # be a no-op that still had to be right, so it is only sent when the
        # user asked for something else.
        if api_base != DEFAULT_GEMINI_BASE:
            options["api_base"] = api_base
        options["api_key"] = api_key
    elif preset == "openai":
        assert api_key is not None  # the preset always names a key variable
        api_base = api_base or DEFAULT_OPENAI_BASE
        if not model.startswith(_EXPLICIT_OPENAI_PREFIXES):
            model = f"{OPENAI_MODEL_PREFIX}{model}"
        raw_model = model.partition("/")[2]
        if args.reasoning_effort == "max":
            raise ValueError(
                "OpenAI does not support --reasoning-effort 'max'; use one of "
                "'none', 'minimal', 'low', 'medium', 'high', or 'xhigh'"
            )
        if not args.no_preflight:
            available = _openai_models(api_base, api_key)
            if raw_model not in available:
                rendered = ", ".join(available) if available else "no models reported"
                raise ValueError(
                    f"model {raw_model!r} is not served by the OpenAI API; "
                    f"available: {rendered}"
                )
        if api_base != DEFAULT_OPENAI_BASE:
            options["api_base"] = api_base
        options["api_key"] = api_key
    elif preset == "anthropic":
        assert api_key is not None  # the preset always names a key variable
        api_base = api_base or DEFAULT_ANTHROPIC_BASE
        if not model.startswith(_EXPLICIT_ANTHROPIC_PREFIXES):
            model = f"{ANTHROPIC_MODEL_PREFIX}{model}"
        raw_model = model.partition("/")[2]
        if "seed" in options:
            raise ValueError(
                "the Anthropic API does not support 'seed'; drop the option (and "
                "--provider-seed-base) and let the sweep report the spread it "
                "actually measured"
            )
        if not args.no_preflight:
            available = _anthropic_models(api_base, api_key)
            if raw_model not in available:
                rendered = ", ".join(available) if available else "no models reported"
                raise ValueError(
                    f"model {raw_model!r} is not served by the Anthropic API; "
                    f"available: {rendered}"
                )
        # LiteLLM defaults to https://api.anthropic.com/v1/messages when
        # api_base is omitted, and appends "/v1/messages" to any custom
        # api_base not already ending in "/v1/messages". Stripping a trailing
        # "/v1" on overrides prevents "/v1/v1/messages".
        if api_base != DEFAULT_ANTHROPIC_BASE:
            options["api_base"] = (
                api_base.removesuffix("/v1")
                if api_base.endswith("/v1")
                else api_base
            )
        options["api_key"] = api_key
    elif preset == "lm-studio":
        api_base = api_base or DEFAULT_LM_STUDIO_BASE
        raw_model = model.removeprefix("openai/")
        if not args.no_preflight:
            available = _lm_studio_models(api_base, api_key)
            if raw_model not in available:
                rendered = ", ".join(available) if available else "no models reported"
                raise ValueError(
                    f"model {raw_model!r} is not reported by LM Studio; "
                    f"available: {rendered}"
                )
        model = f"openai/{raw_model}"
        options.update(
            {
                "api_base": api_base,
                # OpenAI-compatible clients require a value even when local
                # authentication is disabled. This literal is not a secret.
                "api_key": api_key or "lm-studio",
            }
        )
    elif preset == "unsloth-studio":
        api_base = api_base or DEFAULT_UNSLOTH_STUDIO_BASE
        raw_model = model.removeprefix("openai/")
        if not args.no_preflight:
            entries = _unsloth_studio_models_payload(api_base, api_key)
            by_id = {str(entry["id"]): entry for entry in entries}
            if raw_model not in by_id:
                rendered = ", ".join(by_id) if by_id else "no models reported"
                raise ValueError(
                    f"model {raw_model!r} is not reported by Unsloth Studio; "
                    f"available: {rendered}"
                )
            if by_id[raw_model].get("loaded") is False:
                loaded_models = [
                    str(entry["id"])
                    for entry in entries
                    if entry.get("loaded") is True
                ]
                loaded_rendered = ", ".join(loaded_models) if loaded_models else "none"
                raise ValueError(
                    f"model {raw_model!r} is not loaded in Unsloth Studio; "
                    f"loaded: {loaded_rendered}"
                )
            if effective_compaction_watermark_tokens is None:
                auto_compaction_watermark_tokens = _unsloth_studio_per_slot_watermark(
                    api_base,
                    api_key,
                    raw_model,
                    model_entry=by_id[raw_model],
                )
                if auto_compaction_watermark_tokens is not None:
                    effective_compaction_watermark_tokens = (
                        auto_compaction_watermark_tokens
                    )
                    if harness_config is not None:
                        raw_max_tok = options.get("max_tokens")
                        max_tok = (
                            int(raw_max_tok)
                            if isinstance(raw_max_tok, int)
                            and not isinstance(raw_max_tok, bool)
                            else None
                        )
                        harness_config.validate_watermark(
                            effective_compaction_watermark_tokens,
                            max_tokens=max_tok,
                        )
        model = f"openai/{raw_model}"
        existing_extra_body = options.get("extra_body")
        if existing_extra_body is None:
            merged_extra_body: dict[str, Any] = {}
        elif isinstance(existing_extra_body, Mapping):
            merged_extra_body = dict(existing_extra_body)
        else:
            raise ValueError("provider config 'extra_body' must be a JSON object")
        if (
            "enable_tools" in merged_extra_body
            and merged_extra_body["enable_tools"] is not False
        ):
            raise ValueError(
                "provider config must not enable Unsloth Studio built-in tools "
                "(extra_body.enable_tools must be false)"
            )
        merged_extra_body["enable_tools"] = False
        options.update(
            {
                "api_base": api_base,
                # OpenAI-compatible clients require a value even when local
                # authentication is disabled. This literal is not a secret.
                "api_key": api_key or "unsloth-studio",
                "extra_body": merged_extra_body,
            }
        )
    else:
        if api_base:
            options["api_base"] = api_base
        if api_key:
            options["api_key"] = api_key
    if args.reasoning_effort is not None and _gemini_thinking_level_model(model):
        # LiteLLM 1.81.16 sends `medium` as thinkingLevel "high" for every
        # Gemini 3 name it does not special-case (only `gemini-3-flash*` and
        # `gemini-3.1-pro-preview`), and refuses `reasoning_effort` outright for
        # a model missing from its cost map. The level is therefore sent as the
        # explicit Gemini field, which LiteLLM passes through unchanged.
        del options["reasoning_effort"]
        options["thinkingConfig"] = {"thinkingLevel": args.reasoning_effort, "includeThoughts": True}
        reasoning_transport = GEMINI_THINKING_TRANSPORT
    if is_anthropic_route(model):
        options = normalize_anthropic_thinking_options(
            model,
            options,
            strict_max_tokens=True,
        )
    if options.get("reasoning_effort") is not None and model.startswith(_EXPLICIT_OPENAI_PREFIXES):
        # LiteLLM rejects `reasoning_effort` for unknown `openai/<model>`
        # names unless explicitly listed in `allowed_openai_params`.
        existing_allowed = options.get("allowed_openai_params")
        if existing_allowed is None:
            allowed_params: list[str] = []
        elif isinstance(existing_allowed, (list, tuple)):
            allowed_params = list(existing_allowed)
        else:
            raise ValueError(
                "provider config 'allowed_openai_params' must be a list of parameter names"
            )
        if "reasoning_effort" not in allowed_params:
            allowed_params.append("reasoning_effort")
        options["allowed_openai_params"] = allowed_params
    temperature = _resolved_temperature(
        args.temperature,
        preset,
        model=model,
        reasoning_effort=args.reasoning_effort,
        provider_options=options,
    )
    resolved_timeout, resolved_max_retry_seconds = _resolve_timeout_and_retry_window(
        args, preset=preset
    )
    options["temperature"] = temperature
    options["timeout"] = resolved_timeout
    price_entry = None
    reasoning_history = None
    requested_history = getattr(args, "reasoning_history", None)
    history_record: dict[str, Any] = {}
    if requested_history in (None, "auto"):
        requested_history, history_record = _auto_reasoning_history(
            args, preset, model, api_base, options.get("api_key"), strict=requested_history == "auto")
    if requested_history == "keep":
        if is_anthropic_route(model):
            raise ValueError(
                "--reasoning-history keep is for OpenAI-shaped routes; "
                "Anthropic keeps signed thinking blocks"
            )
        if model.startswith(_EXPLICIT_GEMINI_PREFIXES):
            # Gemini carries its reasoning as thought signatures, which the
            # adapter already returns; resent text would be a second channel.
            raise ValueError("--reasoning-history keep is for OpenAI-shaped routes; Gemini keeps thought signatures")
        reasoning_history = ReasoningHistory(budget_tokens=args.reasoning_history_budget,
                                             older_head_tokens=args.reasoning_history_head)
    if getattr(args, "price_table", None):
        table, table_sha256 = load_price_table(args.price_table)
        price = price_for(table, model, date.today())
        price_entry = price_setting(price, table_sha256)
        provider = LiteLLMProvider(model, completion_kwargs=options, price=price,
                                   reasoning_history=reasoning_history)
    else:
        provider = LiteLLMProvider(model, completion_kwargs=options, reasoning_history=reasoning_history)
    settings = {
        "inventory_protocol": normalize_inventory_protocol(
            getattr(args, "inventory_protocol", "stored-hypothesis")
        ),
        "model": model,
        "preset": preset,
        "api_base": api_base,
        "provider_options": load_provider_options(args.provider_config),
        "reasoning_effort": args.reasoning_effort,
        # The resolved value, not the flag: the digest must record what was
        # sent, so two runs that sent the same temperature hash the same
        # however each of them spelled it.
        "temperature": temperature,
        "timeout": resolved_timeout,
        "beam_width": args.beam_width,
        "anchor_policy": args.anchor_policy,
        "anchor_match_factor": args.anchor_match_factor,
        "max_turns": args.max_turns,
        "max_tool_calls": args.max_tool_calls,
        "max_total_turns": args.max_total_turns,
        "max_total_tool_calls": args.max_total_tool_calls,
        "max_run_seconds": args.max_run_seconds,
        "max_total_cost_usd": args.max_total_cost_usd,
    }
    if price_entry is not None:
        # Added only when used, so every earlier configuration keeps its digest.
        settings["price_table"] = price_entry
    if reasoning_transport is not None:
        # The wire request changed for these configurations, so their digest does too.
        settings["reasoning_transport"] = reasoning_transport
    if reasoning_history is not None:
        # What the model sees changed; recorded only then, like the above. A run
        # that drops reasoning, by default or decision, hashes as it always did:
        # the digest records what was sent. Why it was decided goes to the
        # run summary (`_with_reasoning_history`).
        settings["reasoning_history"] = reasoning_history.setting()
    if tied_confidence_threshold is not None:
        settings["tied_confidence_threshold"] = tied_confidence_threshold
    for key, value in beam_policy.settings_dict().items():
        if key != "tied_confidence_threshold":
            settings[key] = value
    if report_extensions:
        settings["report_extensions"] = list(report_extensions)
    if compaction_watermark_tokens is not None:
        settings["compaction_watermark_tokens"] = compaction_watermark_tokens
    mode = getattr(args, "mode", "fixed-tree") or "fixed-tree"
    if mode != "fixed-tree":
        settings["mode"] = mode
    if phoneme_class_mode != "off":
        settings["phoneme_class_mode"] = phoneme_class_mode
        if phoneme_classes_file_sha256 is not None:
            settings["phoneme_classes_file_sha256"] = phoneme_classes_file_sha256
    provider.reasoning_decision = {**history_record, **(
        reasoning_history.setting() if reasoning_history is not None else {"mode": "drop"})}
    provider.auto_compaction_watermark_tokens = auto_compaction_watermark_tokens
    retry_settings = {
        "max_retries": args.max_retries,
        "retry_backoff_seconds": args.retry_backoff_seconds,
        "max_retry_seconds": resolved_max_retry_seconds,
        "retry_max_delay_seconds": args.retry_max_delay_seconds,
    }
    give_up_settings = _give_up_thresholds(args)
    if compatibility_policy == "strict-v1":
        # Reproduce the old digest exactly; no unverifiable migration.
        settings.update({k: retry_settings[k] for k in ("max_retries", "retry_backoff_seconds")})
    else:
        # Token overrides are model-visible budgets, not recovery patience.
        for key in ("allow_truncation_backoff", "truncation_max_tokens_ceiling"):
            settings[key] = give_up_settings.pop(key)
    digests = _behavioural_input_digests(
        args, compatibility_policy=compatibility_policy
    )
    public = {
        **settings,
        "instruction_sha256": digests["the agent instructions"],
        "tool_schema_sha256": digests["the tool schemas"],
        "commit_requirements_sha256": digests["the node commit requirements"],
        "anchors_sha256": digests["the anchor file"],
    }
    if compatibility_policy != "strict-v1":
        public["behavioural_inputs"] = digests
        public["compatibility_policy"] = compatibility_policy
    components = {
        **digests,
        "the provider and limit settings": _hash_json(settings),
        GIVE_UP_COMPONENT: _hash_json(give_up_settings),
    }
    if compatibility_policy != "strict-v1":
        components[RETRY_COMPONENT] = _hash_json(retry_settings)
        components[COMPACTION_COMPONENT] = _hash_json(
            {"compaction_watermark_tokens": effective_compaction_watermark_tokens}
        )
    return provider, _hash_json(public), public, components


def _event_sink(args: argparse.Namespace):
    sinks = []
    if not args.quiet:
        sinks.append(ConsoleEventSink(max_json_chars=args.max_event_chars))
    if not args.no_events:
        sinks.append(JsonlEventSink(args.events))
    if not sinks:
        return None
    if len(sinks) == 1:
        return sinks[0]
    return CompositeEventSink(sinks)


def _load_anchors(
    path: str | None,
    dataset,
) -> dict[str, tuple]:
    if path is None:
        return {}
    anchor_path = Path(path).expanduser()
    anchors = AnchorFile.model_validate_json(
        anchor_path.read_text(encoding="utf-8")
    )
    return anchors.validate_for_dataset(dataset)


def _resume_mismatches(
    checkpoint: FamilyCheckpoint,
    *,
    input_sha256: str,
    tree_sha256: str,
    configuration_sha256: str,
    components: dict[str, str],
) -> list[str]:
    """Name what changed in terms an operator can act on.

    `configuration_sha256` stays the decision — it is the value every existing
    checkpoint carries — but a bare "configuration" sends the reader to compare
    a dozen unrelated settings. When the checkpoint recorded component digests,
    the message names the ones that actually moved instead.
    """
    mismatches = []
    if checkpoint.schema_version == "1.0":
        mismatches.append("legacy checkpoint 1.0 lacks units-v1 evidence/analysis provenance; start a new run/checkpoint, or replay with the original checkout")
    if checkpoint.schema_version == "2.0":
        mismatches.append("checkpoint 2.0 uses units-v1 count/scope semantics; start a new units-v2 run or resume with the original checkout")
    if checkpoint.input_sha256 != input_sha256:
        mismatches.append("the input dataset")
    if checkpoint.normalized_tree_sha256 != tree_sha256:
        mismatches.append("the normalized tree")
    for name, digest in components.items():
        if name not in ADVISORY_CONFIGURATION_COMPONENTS and name in checkpoint.configuration_components and checkpoint.configuration_components[name] != digest:
            mismatches.append(name)
    if checkpoint.compatibility_policy == "strict-v1" and checkpoint.configuration_components.get(GIVE_UP_COMPONENT, components.get(GIVE_UP_COMPONENT)) != components.get(GIVE_UP_COMPONENT):
        mismatches.append("legacy give-up controls cannot be verified as non-semantic")
    if checkpoint.configuration_sha256 != configuration_sha256:
        # An older checkpoint recorded no components; `.get` then compares a
        # digest with itself and the message stays honestly generic.
        changed = [
            name
            for name, digest in components.items()
            if name not in ADVISORY_CONFIGURATION_COMPONENTS
            and checkpoint.configuration_components.get(name, digest) != digest
        ]
        mismatches.extend(changed or ["the configuration"])
    return list(dict.fromkeys(mismatches))


def _changed_advisory_components(
    checkpoint: FamilyCheckpoint,
    components: dict[str, str],
) -> list[str]:
    """Components that moved since the checkpoint but do not refuse a resume.

    Reported rather than enforced. A resumed run that gives up sooner or later
    than the one that wrote the checkpoint is still reconstructing the same
    thing from the same evidence, but an operator should not have to remember
    that they changed a flag.
    """
    return [
        name
        for name in sorted(ADVISORY_CONFIGURATION_COMPONENTS)
        if name in components
        and checkpoint.configuration_components.get(name, components[name])
        != components[name]
    ]


def _seed_trajectories(
    path: str,
    checkpoint: FamilyCheckpoint,
    configuration_sha256: str,
) -> tuple[AgentTrajectory, ...]:
    """Load committed hypotheses for nodes this run will not re-execute.

    A record qualifies only if it is a completed commit, for a node the
    checkpoint already holds, under this run's configuration hash, and from
    this run. See the filter below for why the last two are not the same test.

    A resumed run without them is degraded, not broken — the reconstructed
    lexicons are in the checkpoint either way — so an absent or unreadable file
    warns and continues. A file that is present but fails schema validation is
    a different matter and is raised: silently seeding nothing from a corrupt
    audit artifact would hide the corruption.

    `read_jsonl` materializes the whole file, as it does for its three other
    callers. That is fine at the scale this harness runs at and is left alone
    on purpose; README "Trajectory and training boundary" records the
    measurements and what should trigger a streaming reader.
    """
    source = Path(path).expanduser()
    if not source.exists():
        print(
            f"warning: {source} does not exist; resuming without the "
            "hypotheses committed at already-completed nodes",
            file=sys.stderr,
        )
        return ()
    try:
        loaded = TrajectoryDatasetBuilder.read_jsonl(source)
    except OSError as error:
        print(
            f"warning: could not read {source} ({error}); resuming without "
            "the hypotheses committed at already-completed nodes",
            file=sys.stderr,
        )
        return ()
    except ValueError as error:
        raise ValueError(
            f"could not load prior hypotheses from {source}: {error}"
        ) from error
    completed_nodes = {
        step.parent_node_id for step in checkpoint.completed_steps
    }
    return tuple(
        trajectory
        for trajectory in loaded
        if trajectory.completed
        and trajectory.committed_reconstruction is not None
        and trajectory.node_id in completed_nodes
        and (trajectory.reconstruction_step is None or
             trajectory.reconstruction_step == checkpoint.steps_by_node[trajectory.node_id])
        # The same compatibility notion the checkpoint itself uses: a
        # hypothesis produced under a different model or a different
        # instruction set must not leak into this run.
        and trajectory.configuration_sha256 == configuration_sha256
        # And it must be *this* run. The configuration hash cannot tell two
        # invocations apart — same model, same input, same settings produce the
        # same hash — and `--trajectories` defaults to one file in the working
        # directory, so two runs append to it. Without this, a node's lexicon
        # could come from the checkpoint's own step while its rules came from a
        # different invocation that happened to be written last: the model
        # would read rules that did not produce the forms it can see.
        # `--run-id` cannot change during `--resume`, so every legitimate
        # record already carries the checkpoint's run ID.
        and trajectory.run_id == checkpoint.run_id
    )


def _with_reasoning_history(summary: dict, decision: dict | None) -> dict:
    """The digest alone cannot say what `--reasoning-history` decided, or why."""
    if not decision:
        return summary
    return {**summary, "reasoning_history": decision}


class _TrackExplicitStoreAction(argparse.Action):
    """Store an option value while recording that it was explicitly supplied on the CLI."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        explicit = getattr(namespace, "_explicit_cli_flags", None)
        if explicit is None:
            explicit = set()
            setattr(namespace, "_explicit_cli_flags", explicit)
        explicit.add(self.dest)


class _TrackExplicitAppendAction(argparse.Action):
    """Append an option value while recording that it was explicitly supplied on the CLI."""

    def __call__(self, parser, namespace, values, option_string=None):
        current = getattr(namespace, self.dest, None)
        updated = list(current) if current is not None else []
        updated.append(values)
        setattr(namespace, self.dest, updated)
        explicit = getattr(namespace, "_explicit_cli_flags", None)
        if explicit is None:
            explicit = set()
            setattr(namespace, "_explicit_cli_flags", explicit)
        explicit.add(self.dest)


def _validate_strict_v1_resume_flags(args: argparse.Namespace) -> None:
    """Refuse Wave 1/2 flags when resuming a legacy `strict-v1` checkpoint."""
    explicit: set[str] = set(getattr(args, "_explicit_cli_flags", ()))
    unsupported: list[str] = []

    raw_top_k = getattr(args, "survey_child_beam_top_k", str(DEFAULT_SURVEY_CHILD_BEAM_TOP_K))
    top_k_requested = (
        "survey_child_beam_top_k" in explicit
        or (
            not explicit
            and raw_top_k not in (None, str(DEFAULT_SURVEY_CHILD_BEAM_TOP_K), DEFAULT_SURVEY_CHILD_BEAM_TOP_K)
        )
    )
    if top_k_requested:
        parsed_top_k = _parse_survey_child_beam_top_k(raw_top_k)
        if parsed_top_k is not None:
            unsupported.append(f"--survey-child-beam-top-k={raw_top_k}")

    raw_max_dev = getattr(args, "max_group_deviations", "auto")
    max_dev_requested = (
        "max_group_deviations" in explicit
        or (not explicit and raw_max_dev not in (None, "auto"))
    )
    if max_dev_requested:
        parsed_max_dev = _parse_max_group_deviations(
            raw_max_dev,
            soft_unequal_alternatives=bool(getattr(args, "soft_unequal_alternatives", False)),
            expand_single_unit_residue_ties=bool(
                getattr(args, "expand_single_unit_residue_ties", False)
            ),
        )
        if parsed_max_dev is not None or str(raw_max_dev).strip().lower() not in {"none", "unlimited"}:
            unsupported.append(f"--max-group-deviations={raw_max_dev}")

    peripheral_policy = (
        getattr(args, "peripheral_residue_policy", "witness_default")
        or "witness_default"
    )
    if peripheral_policy != "witness_default":
        unsupported.append(f"--peripheral-residue-policy={peripheral_policy}")

    phoneme_class_mode = getattr(args, "phoneme_class_mode", "off") or "off"
    if phoneme_class_mode != "off":
        unsupported.append(f"--phoneme-class-mode={phoneme_class_mode}")

    if getattr(args, "phoneme_classes_file", None):
        unsupported.append("--phoneme-classes-file")

    if getattr(args, "proposed_phoneme_classes_dir", None):
        unsupported.append("--proposed-phoneme-classes-dir")

    report_extensions = getattr(args, "report_extensions", None) or ()
    if report_extensions:
        unsupported.append(
            "--report-extension=" + ",".join(sorted(set(report_extensions)))
        )

    if unsupported:
        raise ValueError(
            "cannot resume strict-v1 checkpoint with Wave 1/2 flags that strict-v1 "
            f"does not execute: {', '.join(unsupported)}; omit these flags to resume "
            "under strict-v1 semantics or start a fresh run"
        )


def _with_runtime_metadata(
    summary: dict,
    *,
    args: argparse.Namespace,
    decision: dict | None,
    orchestrator: AgentOrchestrator,
    compatibility_policy: str = "operational-retry-v1",
) -> dict:
    enriched = _with_reasoning_history(summary, decision)
    beam_policy, report_extensions = _beam_policy_and_extensions_from_args(
        args, compatibility_policy=compatibility_policy
    )
    effective_compaction_wm = getattr(
        orchestrator, "compaction_watermark_tokens", None
    )
    if effective_compaction_wm is None:
        effective_compaction_wm = getattr(args, "compaction_watermark_tokens", None)
    metadata = {
        **enriched,
        "tied_confidence_threshold": getattr(args, "tied_confidence_threshold", None),
        "compaction_watermark_tokens": effective_compaction_wm,
        "compaction": orchestrator.compaction_summary(),
        "effective_run_caps": {
            "max_run_seconds": args.max_run_seconds,
            "max_total_cost_usd": args.max_total_cost_usd,
        },
    }
    for key, value in beam_policy.settings_dict().items():
        if key != "tied_confidence_threshold":
            metadata[key] = value
    if report_extensions:
        metadata["report_extensions"] = list(report_extensions)
    phoneme_class_mode, _, _, phoneme_classes_file_sha256 = (
        _parse_phoneme_class_config(args, compatibility_policy=compatibility_policy)
    )
    if phoneme_class_mode != "off":
        metadata["phoneme_class_mode"] = phoneme_class_mode
        if phoneme_classes_file_sha256 is not None:
            metadata["phoneme_classes_file_sha256"] = phoneme_classes_file_sha256
    return metadata


def _write_run_summary(path: Path, summary: dict, request_journal: JsonlRequestJournal | None = None) -> None:
    """Replace the run summary atomically, then mark it in the journal.

    The summary records a `usage_journal_watermark` naming the exact number of
    matching journal records it already covers plus a unique `marker_id`, and
    the same `marker_id` is then appended as `USAGE_RECORDED_EVENT`. If a crash
    occurs right between replacing `run_summary.json` and appending the journal
    marker, `_resume_usage` recognizes the watermark and reconciles from index
    `covered_records` instead of double-counting earlier effort.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    summary_to_write = summary
    marker_id: str | None = None
    covered_records: int | None = None
    if request_journal is not None:
        existing = read_request_journal(
            request_journal.path,
            request_journal.run_id,
            request_journal.configuration_sha256,
        )
        covered_records = len(existing) if existing is not None else 0
        marker_id = uuid.uuid4().hex
        summary_to_write = {
            **summary,
            "usage_journal_watermark": {
                "marker_id": marker_id,
                "covered_records": covered_records,
            },
        }
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(summary_to_write, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    if request_journal is not None:
        request_journal.record(
            USAGE_RECORDED_EVENT,
            marker_id=marker_id,
            covered_records=covered_records,
            usage=summary.get("usage"),
        )


REQUEST_JOURNAL_SETTING = "request_journal"
"""Checkpoint `operational_settings` key marking a run that journals requests.

A checkpoint with this marker whose journal is missing has lost its record of
in-flight effort and is treated as missing history, never as zero effort.
"""


def _apply_summary_watermark(
    journal: list[dict] | None,
    saved_usage: dict,
    watermark: object,
) -> list[dict] | None:
    """Close the crash window between replacing `run_summary.json` and writing `USAGE_RECORDED_EVENT`."""
    if journal is None or not isinstance(watermark, dict):
        return journal
    marker_id = watermark.get("marker_id")
    covered_records = watermark.get("covered_records")
    if (
        not isinstance(covered_records, int)
        or isinstance(covered_records, bool)
        or covered_records < 0
        or covered_records > len(journal)
    ):
        return journal
    if isinstance(marker_id, str) and any(
        record.get("event") == USAGE_RECORDED_EVENT
        and record.get("marker_id") == marker_id
        for record in journal
    ):
        return journal
    last_marker_index = max(
        (
            index
            for index, record in enumerate(journal)
            if record.get("event") == USAGE_RECORDED_EVENT
        ),
        default=-1,
    )
    if last_marker_index >= covered_records:
        return journal
    return [
        *journal[:covered_records],
        {
            "event": USAGE_RECORDED_EVENT,
            "marker_id": marker_id,
            "covered_records": covered_records,
            "usage": saved_usage,
            "synthesized_from_summary": True,
        },
        *journal[covered_records:],
    ]


def _resume_usage(trajectories_path, checkpoint, checkpoint_path, summary_path,
                  run_id: str, configuration_sha256: str) -> ResumeUsage:
    """The cumulative usage a resume restores before it makes any request."""
    saved_usage = {}
    watermark = None
    if summary_path.exists():
        saved_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (saved_summary.get("run_id"), saved_summary.get("configuration_sha256")) != (run_id, configuration_sha256):
            raise ValueError("resume summary belongs to another run/configuration")
        saved_usage = saved_summary.get("usage", {})
        watermark = saved_summary.get("usage_journal_watermark")
    # Every distinct attempt's effort counts, while outcomes count each node once.
    try:
        previous = tuple({
            t.trajectory_id: t for t in TrajectoryDatasetBuilder.read_jsonl(trajectories_path)
            if t.run_id == run_id and t.configuration_sha256 == configuration_sha256
        }.values()) if Path(trajectories_path).exists() else ()
    except OSError:
        previous = ()
    journal = read_request_journal(request_journal_path(checkpoint_path), run_id, configuration_sha256)
    journal = _apply_summary_watermark(journal, saved_usage, watermark)
    return reconcile_resume_usage(
        saved_usage=saved_usage, trajectories=previous,
        journal=journal,
        journaled=checkpoint.operational_settings.get(REQUEST_JOURNAL_SETTING) == REQUEST_JOURNAL_VERSION,
        checkpointed_node_ids=checkpoint.steps_by_node,
    )


def _warn_incomplete_history(resumed: ResumeUsage) -> None:
    if resumed.usage["history_complete"]:
        return
    lost = resumed.unrecorded
    detail = (
        f"{lost.requests} provider request(s) and {lost.turns} turn(s) were journaled by a "
        "process that exited before recording them; their turns count against caps, their "
        "cost and time stay unknown"
        if not lost.empty else "an earlier resume already found effort lost to an abrupt exit"
    ) if resumed.usage["effort_counts_known"] else "no trustworthy record of earlier effort"
    print(f"warning: run usage history is incomplete ({detail})", file=sys.stderr)


def _recover_finalized_steps(path, checkpoint, dataset, beam_width):
    """Close the JSONL-before-checkpoint crash window with verified receipts.

    Only the new operational policy permits this recovery. No commit/partial
    session is executed. Exact child beams and a complete internal subtree must
    match, besides the run/configuration/schema identity.
    """
    if checkpoint.compatibility_policy != "operational-retry-v1" or not Path(path).exists():
        return checkpoint
    from cognate_reconstruction.tree import parse_newick, assign_node_ids, postorder_groups
    from cognate_reconstruction.traversal.beam import make_leaf_beam
    try:
        trajectories = TrajectoryDatasetBuilder.read_jsonl(path)
    except OSError:
        return checkpoint  # seeding emits the supported missing/unreadable warning
    except ValueError as error:
        raise ValueError(f"could not load prior hypotheses from {path}: {error}") from error
    latest = {t.node_id: t for t in trajectories
              if t.run_id == checkpoint.run_id and t.configuration_sha256 == checkpoint.configuration_sha256}
    receipt_positions = {t.trajectory_id: index for index, t in enumerate(trajectories)}
    root = parse_newick(dataset.tree.newick)
    ids = assign_node_ids(root)
    lexicons = {l.variety_id: l for l in dataset.lexicons}
    beams = {ids[id(leaf)]: make_leaf_beam(lexicons[leaf.label], beam_width=beam_width)
             for leaf in root.get_leaves()}
    safe = set()
    for children, parent in postorder_groups(root):
        node = ids[id(parent)]
        child_ids = tuple(ids[id(c)] for c in children)
        if any(c not in beams for c in child_ids):
            continue
        existing = checkpoint.steps_by_node.get(node)
        receipt = latest.get(node)
        candidate = existing or (receipt.reconstruction_step if receipt and receipt.completed and receipt.committed_reconstruction is not None and receipt.schema_version == "5.0" else None)
        if candidate is None or candidate.parent_node_id != node or candidate.diagnostics.failure_fallback:
            continue
        if any(not child.is_leaf and child_id not in safe for child, child_id in zip(children, child_ids)):
            continue
        if candidate.child_node_ids != child_ids or candidate.input_beams != tuple(beams[c] for c in child_ids):
            if existing is not None:
                raise ValueError(f"checkpoint inputs for {node!r} do not match the completed tree")
            continue
        if existing is None:
            # A prior ancestor built on fallback must not be laundered merely
            # because a later identity commit has an equal child beam.
            if any(not child.is_leaf and (latest.get(child_id) is None or
                   not latest[child_id].completed or
                   latest[child_id].reconstruction_step != checkpoint.steps_by_node.get(child_id) or
                   receipt_positions[latest[child_id].trajectory_id] >= receipt_positions[receipt.trajectory_id])
                   for child, child_id in zip(children, child_ids)):
                continue
            checkpoint = checkpoint.with_step(candidate)
            print(f"restored finalized node {node} from matching JSONL; no provider request replayed", file=sys.stderr)
        safe.add(node)
        beams[node] = candidate.output_beam
    return checkpoint


def _validate_resume_loop_limit(
    value: int | None,
    *,
    flag_name: str,
    limit_label: str,
) -> int | None:
    """Validate an optional resume-only per-node limit (`>= 0`; `0` removes the cap)."""
    if value is None:
        return None
    if isinstance(value, bool) or value < 0:
        raise ValueError(f"{flag_name} must be >= 0 (0 removes the {limit_label})")
    return value


def _resolve_resume_loop_limit(
    base_limit: int,
    resume_override: int | None,
) -> int | None:
    """Apply a validated resume-only per-node override (`0` -> unlimited/`None`)."""
    if resume_override is None:
        return base_limit
    return None if resume_override == 0 else resume_override


def _load_wordlist_input_for_cli(
    input_path: Path,
    *,
    include_paradigms: bool | None = None,
) -> tuple[WordlistInput, str]:
    if input_path.is_dir():
        manifest_path = input_path / "solver_input" / "blind_manifest.json"
        if not manifest_path.exists():
            manifest_path = input_path / "blind_manifest.json"
        if manifest_path.exists():
            if include_paradigms is None:
                manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
                resolved_include = bool(manifest_data.get("include_paradigms", False))
            else:
                resolved_include = bool(include_paradigms)
            wl = load_synthphylo_solver_input(
                input_path, include_paradigms=resolved_include
            )
            return wl, wl.model_dump_json(indent=2)
        resolved_include = False if include_paradigms is None else bool(include_paradigms)
        wl = load_cldf_wordlist_input(input_path, include_paradigms=resolved_include)
        return wl, wl.model_dump_json(indent=2)
    raw_text = input_path.read_text(encoding="utf-8")
    try:
        wl = WordlistInput.model_validate_json(raw_text)
    except Exception:
        if include_paradigms is True:
            raise ValueError(
                "--include-paradigms cannot be enabled for legacy WorkbenchPayload JSON inputs lacking paradigms"
            )
        payload = WorkbenchPayload.model_validate_json(raw_text)
        dataset = ingest_payload(payload)
        dataset_id = (
            next((lex.dataset_id for lex in dataset.lexicons if lex.dataset_id), None)
            or input_path.stem
        )
        wl = lexicons_to_wordlist_input(dataset_id, dataset.lexicons)
        return wl, raw_text
    if include_paradigms is False and (wl.include_paradigms or wl.paradigms):
        wl = wl.model_copy(update={"include_paradigms": False, "paradigms": ()})
        return wl, wl.model_dump_json(indent=2)
    if include_paradigms is True and (not wl.include_paradigms or not wl.paradigms):
        raise ValueError(
            "--include-paradigms was requested, but the input WordlistInput JSON has no paradigms"
        )
    return wl, raw_text


def _resolve_initial_prompt_priors(
    args: argparse.Namespace,
) -> InitialPromptPriors | None:
    """Resolve optional ``--initial-prior`` / ``--initial-prior-file`` flags into ``InitialPromptPriors``."""
    raw_text = getattr(args, "initial_prior", None)
    raw_file = getattr(args, "initial_prior_file", None)
    if raw_text is not None and raw_file is not None:
        raise ValueError("Pass at most one of --initial-prior or --initial-prior-file")
    if raw_text is not None:
        cleaned = str(raw_text).strip()
        if not cleaned:
            raise ValueError("--initial-prior must be non-empty text")
        return InitialPromptPriors(free_text=cleaned, source_label="cli_initial_prior")
    if raw_file is not None:
        path = Path(raw_file).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"--initial-prior-file not found: {path}")
        cleaned = path.read_text(encoding="utf-8").strip()
        if not cleaned:
            raise ValueError(f"--initial-prior-file is empty: {path}")
        return InitialPromptPriors(free_text=cleaned, source_label=f"file:{path.name}")
    return None


def _resolve_blind_workspace_cli_budgets(
    args: argparse.Namespace,
) -> tuple[int | None, int | None]:
    """Resolve effective ``(max_turns, max_tool_calls)`` for ``--mode blind-workspace`` CLI runs."""
    explicit: set[str] = set(getattr(args, "_explicit_cli_flags", ()))
    turns_explicit = "max_turns" in explicit
    calls_explicit = "max_tool_calls" in explicit
    return resolve_family_session_budgets(
        max_turns=args.max_turns if turns_explicit else None,
        max_turns_explicit=turns_explicit,
        max_tool_calls=args.max_tool_calls if calls_explicit else None,
        max_tool_calls_explicit=calls_explicit,
        max_total_cost_usd=getattr(args, "max_total_cost_usd", None),
        max_run_seconds=getattr(args, "max_run_seconds", None),
    )


def _command_infer_blind_workspace(args: argparse.Namespace) -> None:
    """Execute or resume a unified FamilyWorkspace session under ``--mode blind-workspace``."""
    explicit: set[str] = set(getattr(args, "_explicit_cli_flags", ()))
    unknown_cost_reserve_usd = validate_unknown_cost_reserve_usd(
        getattr(args, "unknown_cost_reserve_usd", None),
        name="--unknown-cost-reserve-usd",
    )
    resume_compaction_wm = _validate_compaction_watermark_tokens(
        getattr(args, "resume_compaction_watermark_tokens", None),
        flag_name="--resume-compaction-watermark-tokens",
    )
    if resume_compaction_wm is not None and not args.resume:
        raise ValueError("--resume-compaction-watermark-tokens requires --resume")
    resume_max_turns = _validate_resume_loop_limit(
        getattr(args, "resume_max_turns", None),
        flag_name="--resume-max-turns",
        limit_label="family session turn limit",
    )
    resume_max_tool_calls = _validate_resume_loop_limit(
        getattr(args, "resume_max_tool_calls", None),
        flag_name="--resume-max-tool-calls",
        limit_label="family session tool-call limit",
    )
    if (resume_max_turns is not None or resume_max_tool_calls is not None) and not args.resume:
        raise ValueError("--resume-max-turns and --resume-max-tool-calls require --resume")

    wordlist_input, input_text = _load_wordlist_input_for_cli(
        Path(args.input).expanduser(),
        include_paradigms=getattr(args, "include_paradigms", None),
    )
    prompt_priors = _resolve_initial_prompt_priors(args)
    if prompt_priors is not None:
        wordlist_input = wordlist_input.model_copy(update={"prompt_priors": prompt_priors})
        input_text = wordlist_input.model_dump_json(indent=2)
    input_sha256 = _hash_text(input_text)
    tree_sha256 = _hash_text("blind-polytomy-v1")

    output_path = Path(args.output).expanduser()
    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    event_bus = WorkspaceEventBus(jsonl_path=output_dir / "workspace_events.jsonl")
    ui_trace_writer = (
        UITraceWriter(output_dir / "ui_trace.jsonl")
        if bool(getattr(args, "ui_trace", False))
        else None
    )
    enable_ask_linguist = bool(getattr(args, "enable_ask_linguist", False))
    max_ask_linguist_calls = int(getattr(args, "max_ask_linguist_calls", 3))
    min_turns_between_asks = int(getattr(args, "min_turns_between_asks", 5))
    if max_ask_linguist_calls < 1:
        raise ValueError(
            f"--max-ask-linguist-calls must be >= 1, got {max_ask_linguist_calls}"
        )
    if min_turns_between_asks < 0:
        raise ValueError(
            f"--min-turns-between-asks must be >= 0, got {min_turns_between_asks}"
        )
    live_board_enabled = bool(getattr(args, "live_board", False))
    hierarchical_threshold = int(
        getattr(args, "hierarchical_threshold", DEFAULT_HIERARCHICAL_THRESHOLD)
    )
    if hierarchical_threshold < 3:
        raise ValueError(
            f"--hierarchical-threshold must be >= 3, got {hierarchical_threshold}"
        )

    checkpoint_store = CheckpointStore(args.checkpoint) if args.checkpoint else None
    checkpoint: FamilyCheckpoint | None = None
    if args.resume:
        if args.run_id is not None:
            raise ValueError("--run-id cannot be changed during --resume")
        if checkpoint_store is None:
            raise ValueError("--resume requires --checkpoint")
        checkpoint = checkpoint_store.load()

    resumed_inbox_offset = (
        int(getattr(checkpoint.workspace_session, "inbox_offset", 0))
        if (args.resume and checkpoint is not None and checkpoint.workspace_session is not None)
        else 0
    )
    intervention_queue = InterventionQueue(
        inbox_path=output_dir / "interventions_inbox.jsonl",
        initial_inbox_offset=resumed_inbox_offset,
    )

    config_args = args
    if args.resume and checkpoint is not None:
        op = checkpoint.operational_settings
        overrides: dict[str, Any] = {}
        for cap_key in ("max_run_seconds", "max_total_cost_usd", "compaction_watermark_tokens"):
            if cap_key in op and getattr(args, cap_key, None) != op[cap_key]:
                if cap_key != "compaction_watermark_tokens" and op[cap_key] is not None and getattr(args, cap_key, None) is None:
                    continue
                overrides[cap_key] = op[cap_key]
        if overrides:
            config_args = copy.copy(args)
            for k, v in overrides.items():
                setattr(config_args, k, v)

    provider, configuration_sha256, _, components = _provider_and_configuration(
        config_args,
        compatibility_policy=(checkpoint.compatibility_policy if checkpoint else "operational-retry-v1"),
    )
    _, harness_cfg = load_provider_options_and_harness(args.provider_config)

    resumed_ws_watermark = (
        checkpoint.workspace_session.compaction_watermark_tokens
        if (args.resume and checkpoint is not None and checkpoint.workspace_session is not None)
        else None
    )
    auto_provider_watermark = getattr(provider, "auto_compaction_watermark_tokens", None)
    effective_watermark = (
        resume_compaction_wm
        if resume_compaction_wm is not None
        else (
            args.compaction_watermark_tokens
            if args.compaction_watermark_tokens is not None
            else (
                resumed_ws_watermark
                if resumed_ws_watermark is not None
                else (
                    harness_cfg.default_compaction_watermark_tokens
                    if harness_cfg is not None
                    and harness_cfg.default_compaction_watermark_tokens is not None
                    else (
                        auto_provider_watermark
                        if auto_provider_watermark is not None
                        else DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS
                    )
                )
            )
        )
    )
    if harness_cfg is not None:
        max_tok = provider.completion_kwargs.get("max_tokens")
        harness_cfg.validate_watermark(
            effective_watermark,
            max_tokens=int(max_tok) if isinstance(max_tok, int) and not isinstance(max_tok, bool) else None,
        )

    eff_max_turns, eff_max_tool_calls = _resolve_blind_workspace_cli_budgets(args)
    if resume_max_turns is not None:
        eff_max_turns = None if resume_max_turns == 0 else resume_max_turns
    if resume_max_tool_calls is not None:
        eff_max_tool_calls = None if resume_max_tool_calls == 0 else resume_max_tool_calls

    _, resolved_max_retry_seconds = _resolve_timeout_and_retry_window(args)
    if not args.resume and len(wordlist_input.taxa) > hierarchical_threshold:
        if checkpoint_store is not None and checkpoint_store.path.exists():
            raise ValueError(
                f"checkpoint already exists: {checkpoint_store.path}; use "
                "--resume or choose a new checkpoint path"
            )
        run_id = args.run_id or f"run-{uuid.uuid4()}"
        op_settings = {
            "max_retries": args.max_retries,
            "retry_backoff_seconds": args.retry_backoff_seconds,
            "max_retry_seconds": resolved_max_retry_seconds,
            "retry_max_delay_seconds": args.retry_max_delay_seconds,
            "max_run_seconds": args.max_run_seconds,
            "max_total_cost_usd": args.max_total_cost_usd,
            "compaction_watermark_tokens": args.compaction_watermark_tokens,
        }
        hier_orch = HierarchicalFamilyOrchestrator(
            provider,
            wordlist_input,
            hierarchical_threshold=hierarchical_threshold,
            compaction_watermark_tokens=effective_watermark,
            max_turns=eff_max_turns,
            max_turns_explicit=True,
            max_tool_calls=eff_max_tool_calls,
            max_tool_calls_explicit=True,
            max_total_cost_usd=args.max_total_cost_usd,
            unknown_cost_reserve_usd=unknown_cost_reserve_usd,
            max_run_seconds=args.max_run_seconds,
            max_retries=args.max_retries,
            retry_backoff_seconds=args.retry_backoff_seconds,
            max_retry_seconds=resolved_max_retry_seconds,
            retry_max_delay_seconds=args.retry_max_delay_seconds,
            require_explicit_finalize=True,
            intervention_queue=intervention_queue,
            event_bus=event_bus,
            ui_trace_writer=ui_trace_writer,
            enable_ask_linguist=enable_ask_linguist,
            max_ask_linguist_calls=max_ask_linguist_calls,
            min_turns_between_asks=min_turns_between_asks,
            run_dir=output_dir,
            run_id=run_id,
            input_sha256=input_sha256,
            configuration_sha256=configuration_sha256,
            configuration_components=components,
            operational_settings=op_settings,
        )
        dashboard: CliLiveDashboard | None = None
        if live_board_enabled:
            dashboard = CliLiveDashboard(event_bus, intervention_queue)
            dashboard.start()
        try:
            hier_result = hier_orch.run()
        finally:
            if dashboard is not None:
                dashboard.stop()

        hier_usage_totals = getattr(hier_result, "usage_totals", None)
        if hier_usage_totals is None:
            hier_usage_totals = SessionUsageTotals()
        hier_total_cost = float(getattr(hier_result, "total_cost_usd", 0.0) or 0.0)
        hier_elapsed = float(getattr(hier_result, "elapsed_seconds", 0.0) or 0.0)
        hier_responses_without_cost = int(
            getattr(hier_result, "responses_without_cost", 0) or 0
        )
        hier_cost_known = hier_responses_without_cost == 0
        hier_usage_block: dict[str, Any] = {
            "turns": hier_result.total_turn_count,
            "tool_calls": hier_result.total_tool_call_count,
            "reported_cost_usd": hier_total_cost,
            "responses_without_cost": hier_responses_without_cost,
            "cost_known": hier_cost_known,
            "elapsed_seconds": hier_elapsed,
        }
        if unknown_cost_reserve_usd is not None:
            hier_usage_block["unknown_cost_reserve_usd"] = unknown_cost_reserve_usd
        if checkpoint_store is not None and hier_orch.stitched_workspace is not None:
            _save_workspace_v4_checkpoint(
                checkpoint_store.path,
                hier_orch.stitched_workspace,
                run_id=run_id,
                finalized=hier_result.finalized,
                input_sha256=input_sha256,
                configuration_sha256=configuration_sha256,
                configuration_components=components,
                operational_settings=op_settings,
                cumulative_cost_usd=hier_total_cost,
                cumulative_elapsed_seconds=hier_elapsed,
                responses_without_cost=hier_responses_without_cost,
                usage_totals=hier_usage_totals,
            )

        _write_json(args.output, hier_result.model_dump_json(indent=2))
        summary_path = Path(args.output).expanduser().with_name("run_summary.json")
        summary_payload = _with_reasoning_history(
            {
                "mode": "blind-workspace",
                "hierarchical": True,
                "hierarchical_threshold": hierarchical_threshold,
                "run_id": run_id,
                "dataset_id": wordlist_input.dataset_id,
                "configuration_sha256": configuration_sha256,
                "final_rev": hier_result.final_rev,
                "turn_count": hier_result.total_turn_count,
                "tool_call_count": hier_result.total_tool_call_count,
                "finalized": hier_result.finalized,
                "total_cost_usd": hier_total_cost,
                "elapsed_seconds": hier_elapsed,
                "responses_without_cost": hier_responses_without_cost,
                "cost_known": hier_cost_known,
                "usage": hier_usage_block,
                "usage_totals": hier_usage_totals.model_dump(mode="json"),
                "subsession_count": len(hier_result.subsession_records),
                "untouched_isolate_count": (
                    len(hier_result.triage_partition.untouched_isolates)
                    if hier_result.triage_partition is not None
                    else 0
                ),
                "promoted_proto_revision_count": (
                    len(hier_orch.stitched_workspace.current_snapshot.promoted_proto_revisions)
                    if hier_orch.stitched_workspace is not None
                    else 0
                ),
                "final_r07_passed": (
                    hier_result.substance_v2_report.passed
                    if hier_result.substance_v2_report is not None
                    else False
                ),
                "manifest_path": hier_result.manifest_path,
                "submission_path": hier_result.submission_path,
                "audit_report_path": hier_result.audit_report_path,
            },
            getattr(provider, "reasoning_decision", None),
        )
        _write_json(str(summary_path), json.dumps(summary_payload, indent=2))
        return

    ws_request_journal: JsonlRequestJournal | None = None

    def _record_checkpoint_usage_marker(saved_cp: FamilyCheckpoint) -> None:
        if ws_request_journal is None or saved_cp.workspace_session is None:
            return
        ws_sess = saved_cp.workspace_session
        ws_request_journal.record(
            USAGE_RECORDED_EVENT,
            usage={
                "turns": ws_sess.turn_count,
                "tool_calls": ws_sess.tool_call_count,
                "reported_cost_usd": ws_sess.cumulative_cost_usd,
                "responses_without_cost": ws_sess.responses_without_cost,
                "elapsed_seconds": ws_sess.cumulative_elapsed_seconds,
                "provider_turn_count": ws_sess.usage_totals.provider_turn_count,
            },
        )

    def _save_pause_checkpoint(active_orch: FamilySessionOrchestrator) -> None:
        nonlocal checkpoint
        if checkpoint_store is not None and checkpoint is not None:
            checkpoint = checkpoint.with_workspace_session(
                active_orch.export_workspace_checkpoint_state()
            )
            checkpoint_store.save(checkpoint)
            _record_checkpoint_usage_marker(checkpoint)

    if args.resume and checkpoint is not None:
        mismatches = _resume_mismatches(
            checkpoint,
            input_sha256=input_sha256,
            tree_sha256=tree_sha256,
            configuration_sha256=configuration_sha256,
            components=components,
        )
        if mismatches:
            raise ValueError(
                "checkpoint cannot be resumed because these changed: "
                + ", ".join(mismatches)
            )
        if checkpoint.workspace_session is None:
            raise ValueError(
                "cannot resume fixed-tree checkpoint under --mode blind-workspace; "
                "use --mode fixed-tree for v3 fixed-tree checkpoints"
            )
        run_id = checkpoint.run_id
        resumed_journal_records: list[dict[str, Any]] | None = None
        if checkpoint_store is not None:
            journal_path = request_journal_path(checkpoint_store.path)
            resumed_journal_records = read_request_journal(
                journal_path,
                run_id,
                checkpoint.configuration_sha256,
            )
            ws_request_journal = JsonlRequestJournal(
                journal_path,
                run_id=run_id,
                configuration_sha256=checkpoint.configuration_sha256,
            )
            ws_request_journal.record("journal_opened", resumed=True)
        orch = FamilySessionOrchestrator.from_workspace_checkpoint_state(
            provider,
            checkpoint.workspace_session,
            compaction_watermark_tokens=effective_watermark,
            max_turns=eff_max_turns,
            max_turns_explicit=True,
            max_tool_calls=eff_max_tool_calls,
            max_tool_calls_explicit=True,
            max_total_cost_usd=args.max_total_cost_usd,
            unknown_cost_reserve_usd=unknown_cost_reserve_usd,
            max_run_seconds=args.max_run_seconds,
            max_retries=args.max_retries,
            retry_backoff_seconds=args.retry_backoff_seconds,
            max_retry_seconds=resolved_max_retry_seconds,
            retry_max_delay_seconds=args.retry_max_delay_seconds,
            require_explicit_finalize=True,
            intervention_queue=intervention_queue,
            event_bus=event_bus,
            ui_trace_writer=ui_trace_writer,
            checkpoint_callback=_save_pause_checkpoint,
            enable_ask_linguist=enable_ask_linguist,
            max_ask_linguist_calls=max_ask_linguist_calls,
            min_turns_between_asks=min_turns_between_asks,
            request_journal=ws_request_journal,
            resumed_journal_records=resumed_journal_records,
            run_dir=output_dir,
            run_id=run_id,
        )
    else:
        if checkpoint_store is not None and checkpoint_store.path.exists():
            raise ValueError(
                f"checkpoint already exists: {checkpoint_store.path}; use "
                "--resume or choose a new checkpoint path"
            )
        run_id = args.run_id or f"run-{uuid.uuid4()}"
        if checkpoint_store is not None:
            ws_request_journal = JsonlRequestJournal(
                request_journal_path(checkpoint_store.path),
                run_id=run_id,
                configuration_sha256=configuration_sha256,
            )
            ws_request_journal.record("journal_opened", resumed=False)
        workspace = FamilyWorkspace(wordlist_input)
        orch = FamilySessionOrchestrator(
            provider,
            workspace,
            compaction_watermark_tokens=effective_watermark,
            max_turns=eff_max_turns,
            max_turns_explicit=True,
            max_tool_calls=eff_max_tool_calls,
            max_tool_calls_explicit=True,
            max_total_cost_usd=args.max_total_cost_usd,
            unknown_cost_reserve_usd=unknown_cost_reserve_usd,
            max_run_seconds=args.max_run_seconds,
            max_retries=args.max_retries,
            retry_backoff_seconds=args.retry_backoff_seconds,
            max_retry_seconds=resolved_max_retry_seconds,
            retry_max_delay_seconds=args.retry_max_delay_seconds,
            require_explicit_finalize=True,
            intervention_queue=intervention_queue,
            event_bus=event_bus,
            ui_trace_writer=ui_trace_writer,
            checkpoint_callback=_save_pause_checkpoint,
            enable_ask_linguist=enable_ask_linguist,
            max_ask_linguist_calls=max_ask_linguist_calls,
            min_turns_between_asks=min_turns_between_asks,
            request_journal=ws_request_journal,
            run_dir=output_dir,
            run_id=run_id,
        )
        if checkpoint_store is not None:
            checkpoint = FamilyCheckpoint(
                schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
                compatibility_policy="operational-retry-v1",
                run_id=run_id,
                input_sha256=input_sha256,
                configuration_sha256=configuration_sha256,
                normalized_tree_sha256=tree_sha256,
                configuration_components=components,
                operational_settings={
                    "max_retries": args.max_retries,
                    "retry_backoff_seconds": args.retry_backoff_seconds,
                    "max_retry_seconds": resolved_max_retry_seconds,
                    "retry_max_delay_seconds": args.retry_max_delay_seconds,
                    "max_run_seconds": args.max_run_seconds,
                    "max_total_cost_usd": args.max_total_cost_usd,
                    "compaction_watermark_tokens": args.compaction_watermark_tokens,
                },
                workspace_session=orch.export_workspace_checkpoint_state(),
            )
            checkpoint_store.save(checkpoint)
            _record_checkpoint_usage_marker(checkpoint)

    dashboard: CliLiveDashboard | None = None
    if live_board_enabled:
        dashboard = CliLiveDashboard(event_bus, intervention_queue)
        dashboard.start()

    summary_path = Path(args.output).expanduser().with_name("run_summary.json")
    try:
        session_result = orch.run()
    except (Exception, KeyboardInterrupt) as error:
        interrupted_unknown = int(getattr(orch, "responses_without_cost", 0) or 0)
        interrupted_cost = round(float(getattr(orch, "_total_cost_usd", 0.0) or 0.0), 6)
        interrupted_elapsed = round(float(orch._elapsed_seconds()), 4)
        interrupted_usage_block: dict[str, Any] = {
            "turns": orch._turn_count,
            "tool_calls": orch._tool_call_count,
            "reported_cost_usd": interrupted_cost,
            "responses_without_cost": interrupted_unknown,
            "cost_known": interrupted_unknown == 0,
            "elapsed_seconds": interrupted_elapsed,
        }
        if unknown_cost_reserve_usd is not None:
            interrupted_usage_block["unknown_cost_reserve_usd"] = (
                unknown_cost_reserve_usd
            )
        interrupted_summary = _with_reasoning_history(
            {
                "mode": "blind-workspace",
                "status": "interrupted",
                "failure": f"{type(error).__name__}: {error}",
                "run_id": run_id,
                "dataset_id": wordlist_input.dataset_id,
                "configuration_sha256": configuration_sha256,
                "final_rev": orch.workspace.rev,
                "turn_count": orch._turn_count,
                "tool_call_count": orch._tool_call_count,
                "finalized": orch.session_context.finalized,
                "total_cost_usd": interrupted_cost,
                "elapsed_seconds": interrupted_elapsed,
                "responses_without_cost": interrupted_unknown,
                "cost_known": interrupted_unknown == 0,
                "usage": interrupted_usage_block,
                "usage_totals": orch.usage_totals.model_dump(mode="json"),
                "compaction_watermark_tokens": effective_watermark,
                "compaction": orch.telemetry.model_dump(mode="json"),
                "tool_bpt_state": orch.tool_bpt_tracker.state().model_dump(mode="json"),
                "effective_limits": {
                    "max_turns": eff_max_turns,
                    "max_tool_calls": eff_max_tool_calls,
                    "max_run_seconds": args.max_run_seconds,
                    "max_total_cost_usd": args.max_total_cost_usd,
                    "unknown_cost_reserve_usd": unknown_cost_reserve_usd,
                },
            },
            getattr(provider, "reasoning_decision", None),
        )
        _write_json(str(summary_path), json.dumps(interrupted_summary, indent=2))
        raise
    finally:
        if dashboard is not None:
            dashboard.stop()
        if checkpoint_store is not None and checkpoint is not None:
            checkpoint = checkpoint.with_workspace_session(
                orch.export_workspace_checkpoint_state()
            )
            checkpoint_store.save(checkpoint)
            _record_checkpoint_usage_marker(checkpoint)

    if session_result.finalized:
        sub_path = output_dir / "synthphylo_submission.json"
        if not sub_path.exists():
            submission = workspace_to_synthphylo_submission(orch.workspace)
            _write_json(str(sub_path), submission.model_dump_json(indent=2))

    _write_json(args.output, session_result.model_dump_json(indent=2))
    session_usage_totals = getattr(session_result, "usage_totals", None)
    if session_usage_totals is None:
        session_usage_totals = SessionUsageTotals()
    session_total_cost = float(getattr(session_result, "total_cost_usd", 0.0) or 0.0)
    session_elapsed = float(getattr(session_result, "elapsed_seconds", 0.0) or 0.0)
    session_responses_without_cost = int(
        getattr(session_result, "responses_without_cost", 0) or 0
    )
    session_cost_known = session_responses_without_cost == 0
    session_usage_block: dict[str, Any] = {
        "turns": session_result.turn_count,
        "tool_calls": session_result.tool_call_count,
        "reported_cost_usd": session_total_cost,
        "responses_without_cost": session_responses_without_cost,
        "cost_known": session_cost_known,
        "elapsed_seconds": session_elapsed,
    }
    if unknown_cost_reserve_usd is not None:
        session_usage_block["unknown_cost_reserve_usd"] = unknown_cost_reserve_usd
    summary_payload = _with_reasoning_history(
        {
            "mode": "blind-workspace",
            "run_id": run_id,
            "dataset_id": wordlist_input.dataset_id,
            "configuration_sha256": configuration_sha256,
            "final_rev": session_result.final_rev,
            "turn_count": session_result.turn_count,
            "tool_call_count": session_result.tool_call_count,
            "finalized": session_result.finalized,
            "total_cost_usd": session_total_cost,
            "elapsed_seconds": session_elapsed,
            "responses_without_cost": session_responses_without_cost,
            "cost_known": session_cost_known,
            "usage": session_usage_block,
            "usage_totals": session_usage_totals.model_dump(mode="json"),
            "compaction_watermark_tokens": effective_watermark,
            "compaction": session_result.compaction_telemetry.model_dump(mode="json"),
            "tool_bpt_state": session_result.tool_bpt_state.model_dump(mode="json"),
            "effective_limits": {
                "max_turns": eff_max_turns,
                "max_tool_calls": eff_max_tool_calls,
                "max_run_seconds": args.max_run_seconds,
                "max_total_cost_usd": args.max_total_cost_usd,
                "unknown_cost_reserve_usd": unknown_cost_reserve_usd,
            },
        },
        getattr(provider, "reasoning_decision", None),
    )
    _write_json(str(summary_path), json.dumps(summary_payload, indent=2))


def _command_infer(args: argparse.Namespace) -> None:
    mode = getattr(args, "mode", "fixed-tree") or "fixed-tree"
    if mode == "blind-workspace":
        _command_infer_blind_workspace(args)
        return
    explicit_flags: set[str] = set(getattr(args, "_explicit_cli_flags", ()))
    blind_only_flags = [
        flag
        for flag, active in (
            ("--initial-prior", getattr(args, "initial_prior", None) is not None),
            ("--initial-prior-file", getattr(args, "initial_prior_file", None) is not None),
            ("--live-board", bool(getattr(args, "live_board", False))),
            ("--ui-trace", bool(getattr(args, "ui_trace", False))),
            ("--enable-ask-linguist", bool(getattr(args, "enable_ask_linguist", False))),
            ("--hierarchical-threshold", "hierarchical_threshold" in explicit_flags),
        )
        if active
    ]
    if blind_only_flags:
        raise ValueError(
            f"{', '.join(blind_only_flags)} require --mode blind-workspace "
            "(not supported under legacy --mode fixed-tree)"
        )
    if args.allow_truncation_backoff and args.truncation_max_tokens_ceiling is None:
        raise ValueError(
            "--allow-truncation-backoff requires "
            "--truncation-max-tokens-ceiling; the harness will not override a "
            "user-supplied provider option without an explicit bound"
        )
    # Validate resume/recovery flags up front so invalid values fail fast before
    # provider preflight or checkpoint/journal file creation.
    unknown_cost_reserve_usd = validate_unknown_cost_reserve_usd(
        getattr(args, "unknown_cost_reserve_usd", None),
        name="--unknown-cost-reserve-usd",
    )
    resume_compaction_watermark_tokens = _validate_compaction_watermark_tokens(
        getattr(args, "resume_compaction_watermark_tokens", None),
        flag_name="--resume-compaction-watermark-tokens",
    )
    if resume_compaction_watermark_tokens is not None and not args.resume:
        raise ValueError("--resume-compaction-watermark-tokens requires --resume")
    resume_max_turns = getattr(args, "resume_max_turns", None)
    resume_max_tool_calls = getattr(args, "resume_max_tool_calls", None)
    if (
        resume_max_turns is not None or resume_max_tool_calls is not None
    ) and not args.resume:
        raise ValueError("--resume-max-turns and --resume-max-tool-calls require --resume")
    resume_max_turns = _validate_resume_loop_limit(
        resume_max_turns,
        flag_name="--resume-max-turns",
        limit_label="per-node turn limit",
    )
    resume_max_tool_calls = _validate_resume_loop_limit(
        resume_max_tool_calls,
        flag_name="--resume-max-tool-calls",
        limit_label="per-node tool-call limit",
    )
    effective_max_turns = _resolve_resume_loop_limit(args.max_turns, resume_max_turns)
    effective_max_tool_calls = _resolve_resume_loop_limit(
        args.max_tool_calls, resume_max_tool_calls
    )
    effective_compaction_watermark_tokens = (
        resume_compaction_watermark_tokens
        if resume_compaction_watermark_tokens is not None
        else getattr(args, "compaction_watermark_tokens", None)
    )
    input_path = Path(args.input).expanduser()
    if input_path.is_dir():
        payload = load_synthphylo_bundle(input_path).payload
        input_text = payload.model_dump_json(indent=2)
    else:
        input_text = input_path.read_text(encoding="utf-8")
        payload = WorkbenchPayload.model_validate_json(input_text)
    dataset = ingest_payload(payload)
    anchors_by_node = _load_anchors(args.anchors, dataset)
    checkpoint_store = (
        CheckpointStore(args.checkpoint) if args.checkpoint else None
    )
    checkpoint: FamilyCheckpoint | None = None
    if args.resume and checkpoint_store is not None:
        checkpoint = checkpoint_store.load()
    config_args = args
    changed_run_caps = False
    orig_run_caps: dict[str, Any] = {}
    curr_run_caps: dict[str, Any] = {}
    if (
        args.resume
        and checkpoint is not None
        and checkpoint.compatibility_policy == "strict-v1"
    ):
        _validate_strict_v1_resume_flags(args)
    if (
        args.resume
        and checkpoint is not None
        and checkpoint.compatibility_policy == "operational-retry-v1"
    ):
        op = checkpoint.operational_settings
        cap_overrides: dict[str, Any] = {}
        for cap_key in ("max_run_seconds", "max_total_cost_usd"):
            if cap_key in op:
                orig_val = op[cap_key]
                curr_val = getattr(args, cap_key, None)
                if curr_val is not None and (
                    not math.isfinite(curr_val) or curr_val <= 0
                ):
                    raise ValueError(f"{cap_key} must be positive")
                # Never silently drop an originally enforced cap to None on resume.
                if orig_val is not None and curr_val is None:
                    continue
                orig_run_caps[cap_key] = orig_val
                curr_run_caps[cap_key] = curr_val
                if curr_val != orig_val:
                    cap_overrides[cap_key] = orig_val
                    changed_run_caps = True
        if "compaction_watermark_tokens" in op:
            orig_wm = op["compaction_watermark_tokens"]
            curr_wm = getattr(args, "compaction_watermark_tokens", None)
            if curr_wm != orig_wm:
                cap_overrides["compaction_watermark_tokens"] = orig_wm
        if cap_overrides:
            config_args = copy.copy(args)
            for cap_key, orig_val in cap_overrides.items():
                setattr(config_args, cap_key, orig_val)
    provider, configuration_sha256, _, components = _provider_and_configuration(
        config_args, compatibility_policy=checkpoint.compatibility_policy if checkpoint else "operational-retry-v1",
    )
    if (
        checkpoint is not None
        and checkpoint.compatibility_policy != "strict-v1"
        and effective_compaction_watermark_tokens != getattr(config_args, "compaction_watermark_tokens", None)
    ):
        components[COMPACTION_COMPONENT] = _hash_json(
            {"compaction_watermark_tokens": effective_compaction_watermark_tokens}
        )
    decision = getattr(provider, "reasoning_decision", None)
    seed_trajectories: tuple[AgentTrajectory, ...] = ()
    input_sha256 = _hash_text(input_text)
    tree_sha256 = _hash_text(dataset.tree.newick)
    request_journal: JsonlRequestJournal | None = None
    if args.resume:
        if args.run_id is not None:
            raise ValueError("--run-id cannot be changed during --resume")
        if checkpoint_store is None:
            raise ValueError("--resume requires --checkpoint")
        checkpoint = checkpoint_store.load()
        mismatches = _resume_mismatches(
            checkpoint,
            input_sha256=input_sha256,
            tree_sha256=tree_sha256,
            configuration_sha256=configuration_sha256,
            components=components,
        )
        if mismatches:
            raise ValueError(
                "checkpoint cannot be resumed because these changed: "
                + ", ".join(mismatches)
            )
        for name in _changed_advisory_components(checkpoint, components):
            print(
                f"note: {name} changed since this checkpoint was written. They "
                "decide when the harness gives up, not what it reconstructs, "
                "so the resume proceeds; the checkpoint keeps the values the "
                "original run used.",
                file=sys.stderr,
            )
        if changed_run_caps:
            print(
                "note: the cumulative run caps changed since this checkpoint "
                f"was written ({orig_run_caps} -> {curr_run_caps}); resuming "
                "under the updated cumulative envelope while keeping the "
                "original semantic configuration digest.",
                file=sys.stderr,
            )
        recovered = _recover_finalized_steps(args.trajectories, checkpoint, dataset, args.beam_width)
        if recovered != checkpoint:
            checkpoint_store.save(recovered)
            checkpoint = recovered
        run_id = checkpoint.run_id
        seed_trajectories = _seed_trajectories(
            args.trajectories, checkpoint, configuration_sha256
        )
    else:
        if checkpoint_store is not None and checkpoint_store.path.exists():
            raise ValueError(
                f"checkpoint already exists: {checkpoint_store.path}; use "
                "--resume or choose a new checkpoint path"
            )
        run_id = args.run_id or f"run-{uuid.uuid4()}"
        if checkpoint_store is not None:
            journal_path = request_journal_path(checkpoint_store.path)
            if journal_path.exists():
                # Its sessions would be read as this run's lost effort.
                raise ValueError(
                    f"request journal already exists: {journal_path}; it belongs to an "
                    "earlier run at this checkpoint path. Remove it or choose a new "
                    "checkpoint path"
                )
            request_journal = JsonlRequestJournal(
                journal_path, run_id=run_id, configuration_sha256=configuration_sha256,
            )
            # The journal exists before the checkpoint does, so a checkpoint
            # carrying the marker without a journal means the journal was lost.
            request_journal.record("journal_opened", resumed=False)
            _, resolved_max_retry_seconds = _resolve_timeout_and_retry_window(args)
            checkpoint = FamilyCheckpoint(
                run_id=run_id,
                input_sha256=input_sha256,
                configuration_sha256=configuration_sha256,
                normalized_tree_sha256=tree_sha256,
                configuration_components=components,
                compatibility_policy="operational-retry-v1",
                operational_settings={
                    "max_retries": args.max_retries,
                    "retry_backoff_seconds": args.retry_backoff_seconds,
                    "max_retry_seconds": resolved_max_retry_seconds,
                    "retry_max_delay_seconds": args.retry_max_delay_seconds,
                    "max_run_seconds": args.max_run_seconds,
                    "max_total_cost_usd": args.max_total_cost_usd,
                    "compaction_watermark_tokens": args.compaction_watermark_tokens,
                    REQUEST_JOURNAL_SETTING: REQUEST_JOURNAL_VERSION,
                },
            )
            checkpoint_store.save(checkpoint)

    _, resolved_max_retry_seconds = _resolve_timeout_and_retry_window(args)
    if request_journal is None and checkpoint_store is not None:
        request_journal = JsonlRequestJournal(
            request_journal_path(checkpoint_store.path), run_id=run_id,
            configuration_sha256=configuration_sha256,
        )
    orchestrator = AgentOrchestrator(
        provider,
        instructions=_selected_instructions(args),
        registry=default_tool_registry(
            inventory_protocol=normalize_inventory_protocol(
                getattr(args, "inventory_protocol", "stored-hypothesis")
            )
        ),
        max_turns=effective_max_turns,
        max_tool_calls=effective_max_tool_calls,
        max_retries=args.max_retries,
        retry_backoff_seconds=args.retry_backoff_seconds,
        max_retry_seconds=resolved_max_retry_seconds,
        retry_max_delay_seconds=args.retry_max_delay_seconds,
        max_total_turns=args.max_total_turns,
        max_total_tool_calls=args.max_total_tool_calls,
        max_run_seconds=args.max_run_seconds,
        max_total_cost_usd=args.max_total_cost_usd,
        unknown_cost_reserve_usd=unknown_cost_reserve_usd,
        max_repeated_tool_failures=args.max_repeated_tool_failures,
        stall_window_calls=args.stall_window_calls,
        max_truncated_responses=args.max_truncated_responses,
        allow_truncation_backoff=args.allow_truncation_backoff,
        truncation_max_tokens_ceiling=args.truncation_max_tokens_ceiling,
        compaction_watermark_tokens=effective_compaction_watermark_tokens,
        trajectory_sink=JsonlTrajectorySink(args.trajectories),
        event_sink=_event_sink(args),
        run_id=run_id,
        configuration_sha256=configuration_sha256,
        request_journal=request_journal,
    )
    deterministic = RuleBasedReconstructor(
        beam_width=args.beam_width,
        anchor_policy=AnchorPolicy(args.anchor_policy),
        anchor_match_factor=args.anchor_match_factor,
    )
    compat_policy = (
        checkpoint.compatibility_policy
        if checkpoint is not None
        else "operational-retry-v1"
    )
    beam_policy, report_extensions = _beam_policy_and_extensions_from_args(
        args, compatibility_policy=compat_policy
    )
    phoneme_class_mode, _, phoneme_classes_spec, _ = _parse_phoneme_class_config(
        args, compatibility_policy=compat_policy
    )
    service = ReconstructionService(
        AgenticNodeReconstructor(
            orchestrator,
            deterministic=deterministic,
            fail_fast=args.fail_fast,
            max_failed_nodes=args.max_failed_nodes,
            tied_confidence_threshold=args.tied_confidence_threshold,
            beam_policy=beam_policy,
            report_extensions=report_extensions,
            phoneme_class_mode=phoneme_class_mode,
            phoneme_classes_spec=phoneme_classes_spec,
            proposed_phoneme_classes_dir=getattr(
                args, "proposed_phoneme_classes_dir", None
            ),
        )
    )

    def save_step(step) -> None:
        nonlocal checkpoint
        if checkpoint_store is None or checkpoint is None:
            return
        checkpoint = checkpoint.with_step(step)
        checkpoint_store.save(checkpoint)

    if args.resume:
        seeded_nodes = {item.node_id for item in seed_trajectories}
        print(
            f"seeded {len(seeded_nodes)} prior committed hypothes"
            f"{'is' if len(seeded_nodes) == 1 else 'es'} from "
            f"{args.trajectories} for nodes restored from the checkpoint",
            file=sys.stderr,
        )

    summary_path = Path(args.output).expanduser().with_name("run_summary.json")
    if args.resume:
        retry_keys = (
            "max_retries",
            "retry_backoff_seconds",
            "max_retry_seconds",
            "retry_max_delay_seconds",
        )
        for name in _changed_advisory_components(checkpoint, components):
            orchestrator._emit(
                AgentEventKind.RESUME_SETTINGS_CHANGED, "run", f"{name} changed on resume",
                component=name, original_digest=checkpoint.configuration_components.get(name),
                current_digest=components[name],
                original_retry_settings={
                    k: checkpoint.operational_settings[k]
                    for k in retry_keys
                    if k in checkpoint.operational_settings
                },
                current_retry_settings={
                    "max_retries": args.max_retries, "retry_backoff_seconds": args.retry_backoff_seconds,
                    "max_retry_seconds": resolved_max_retry_seconds,
                    "retry_max_delay_seconds": args.retry_max_delay_seconds,
                },
            )
        if changed_run_caps:
            orchestrator._emit(
                AgentEventKind.RESUME_SETTINGS_CHANGED,
                "run",
                "the cumulative run caps changed on resume",
                component="the cumulative run caps",
                original_run_caps=orig_run_caps,
                current_run_caps=curr_run_caps,
            )
        if unknown_cost_reserve_usd is not None:
            print(
                f"note: resuming with --unknown-cost-reserve-usd={unknown_cost_reserve_usd:.4f} "
                "charged per unknown-cost provider request against --max-total-cost-usd.",
                file=sys.stderr,
            )
            orchestrator._emit(
                AgentEventKind.RESUME_SETTINGS_CHANGED,
                "run",
                "unknown-cost reserve enabled on resume",
                component="unknown-cost reserve",
                unknown_cost_reserve_usd=unknown_cost_reserve_usd,
            )
        if resume_compaction_watermark_tokens is not None:
            print(
                "note: resuming with overridden compaction watermark "
                f"({getattr(args, 'compaction_watermark_tokens', None)} -> "
                f"{effective_compaction_watermark_tokens}) while keeping the original "
                "checkpoint configuration digest.",
                file=sys.stderr,
            )
            orchestrator._emit(
                AgentEventKind.RESUME_SETTINGS_CHANGED,
                "run",
                "compaction watermark overridden on resume",
                component=COMPACTION_COMPONENT,
                original_compaction_watermark_tokens=getattr(
                    args, "compaction_watermark_tokens", None
                ),
                current_compaction_watermark_tokens=effective_compaction_watermark_tokens,
            )
        if resume_max_turns is not None or resume_max_tool_calls is not None:
            turns_label = (
                "unlimited" if effective_max_turns is None else str(effective_max_turns)
            )
            tool_calls_label = (
                "unlimited"
                if effective_max_tool_calls is None
                else str(effective_max_tool_calls)
            )
            print(
                "note: resuming with overridden per-node loop limits "
                f"(max_turns={turns_label}, max_tool_calls={tool_calls_label}) "
                "while keeping the original checkpoint configuration digest.",
                file=sys.stderr,
            )
            orchestrator._emit(
                AgentEventKind.RESUME_SETTINGS_CHANGED,
                "run",
                "per-node loop limits overridden on resume",
                component="per-node loop limits",
                original_max_turns=args.max_turns,
                current_max_turns=effective_max_turns,
                original_max_tool_calls=args.max_tool_calls,
                current_max_tool_calls=effective_max_tool_calls,
            )
        if summary_path.exists():
            saved_summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
            if (
                saved_summary_data.get("run_id"),
                saved_summary_data.get("configuration_sha256"),
            ) == (run_id, configuration_sha256):
                orchestrator.restore_compaction_summary(
                    saved_summary_data.get("compaction"),
                    keep_node_ids=checkpoint.steps_by_node,
                )
        if request_journal is not None:
            request_journal._drop_torn_tail()
            request_journal._tail_checked = True
        resumed = _resume_usage(args.trajectories, checkpoint, checkpoint_store.path,
                                summary_path, run_id, configuration_sha256)
        _warn_incomplete_history(resumed)
        orchestrator.restore_usage(resumed.usage)
        request_journal.record("journal_opened", resumed=True,
                               restored_usage=orchestrator.usage_snapshot())
    try:
        result = service.reconstruct_family(
            dataset, anchors_by_node=anchors_by_node,
            resume_steps=checkpoint.steps_by_node if checkpoint else None,
            seed_trajectories=seed_trajectories, on_step_complete=save_step,
            stop_after_node=args.stop_after_node,
        )
    except PlannedStop as stop:
        _write_run_summary(
            summary_path,
            _with_runtime_metadata(
                {**service.last_run_summary, "stop_after_node": args.stop_after_node},
                args=args,
                decision=decision,
                orchestrator=orchestrator,
                compatibility_policy=compat_policy,
            ),
            request_journal,
        )
        print(f"PLANNED STOP: {stop}. Completed nodes are in {summary_path}"
              f"{' and the checkpoint' if checkpoint_store else ''}; no result.json is written.",
              file=sys.stderr)
        return
    except (Exception, KeyboardInterrupt):
        if service.last_run_summary is not None:
            _write_run_summary(
                summary_path,
                _with_runtime_metadata(
                    service.last_run_summary,
                    args=args,
                    decision=decision,
                    orchestrator=orchestrator,
                    compatibility_policy=compat_policy,
                ),
                request_journal,
            )
            print(f"INCOMPLETE RUN: progress and missing evaluations saved to {summary_path}", file=sys.stderr)
        raise
    _write_json(args.output, result.model_dump_json(indent=2))
    _write_run_summary(
        summary_path,
        _with_runtime_metadata(
            service.last_run_summary,
            args=args,
            decision=decision,
            orchestrator=orchestrator,
            compatibility_policy=compat_policy,
        ),
        request_journal,
    )
    reconstructed = len(result.internal_nodes) - len(result.node_failures)
    print(
        f"wrote {args.output}: {reconstructed} reconstructed "
        f"internal nodes (run {run_id})",
        file=sys.stderr,
    )
    # A run with fallback nodes is not a run with that many reconstructions,
    # and the count above is the number people quote.
    for failure in result.node_failures:
        print(
            f"FAILED NODE {failure.node_id}: {failure.error_type}. Its parent "
            "is an identity fallback, not a reconstruction, and it is not in "
            "the checkpoint; --resume re-runs it.",
            file=sys.stderr,
        )
    print(
        f"appended {len(service.reconstructor.trajectories)} new trajectories to "
        f"{args.trajectories}",
        file=sys.stderr,
    )
    if checkpoint_store is not None:
        print(
            f"checkpoint contains {len(checkpoint.completed_steps if checkpoint else ())} "
            f"completed nodes at {checkpoint_store.path}",
            file=sys.stderr,
        )


def _current_trajectory_schema_sha256() -> str:
    """The digest every record written by this build carries.

    Derived exactly as `AgentOrchestrator._trajectory` derives it, so the two
    agree without either importing the other's helper.
    """
    return _hash_json(AgentTrajectory.model_json_schema())


def _schema_variants(trajectories) -> list[dict[str, Any]]:
    """Group records by the exact trajectory schema they were written against.

    `schema_version` stays `2.0` while fields are added with defaults, because a
    reader does not have to behave differently — see the README on when the
    literal is bumped. That leaves a real question a curator cannot otherwise
    answer without hashing things themselves: which 2.0 records carry the new
    counters and which predate them. Every record already records the answer in
    `trajectory_schema_sha256`; this only counts them.
    """
    current = _current_trajectory_schema_sha256()
    counts = Counter(item.trajectory_schema_sha256 for item in trajectories)
    return [
        {
            "trajectory_schema_sha256": digest,
            "records": count,
            "current": digest == current,
        }
        for digest, count in sorted(
            counts.items(), key=lambda item: (item[0] != current, item[0])
        )
    ]


def reduce_units(pairs) -> dict[str, int]:
    """Sum committed units per commit shape.

    `committed_rule_count` means correspondence sets under an inventory and
    rewrite rules under a cascade — §12.2 fixed the meaning and deliberately
    kept the field name. While one shape was scheduled to replace the other,
    pooling the two was a transitional inaccuracy. §7.22 item 2 records that
    both shapes are permanent, so the pooled total is now permanently a sum
    over two units, and the split is what a reader can actually quote.
    """
    totals: dict[str, int] = {}
    for shape, count in pairs:
        totals[shape] = totals.get(shape, 0) + count
    return totals


def _trajectory_summary(trajectories) -> dict[str, Any]:
    completed = [item for item in trajectories if item.completed]
    models = Counter(item.model_id or "unknown" for item in trajectories)
    failures = Counter(
        item.failure.split(":", 1)[0]
        for item in trajectories
        if item.failure is not None
    )
    tool_failures: Counter[str] = Counter()
    for item in trajectories:
        tool_failures.update(item.metrics.tool_failures_by_type)
    total_tool_calls = sum(item.metrics.tool_call_count for item in trajectories)
    total_failed_tool_calls = sum(
        item.metrics.failed_tool_call_count for item in trajectories
    )
    # Exploratory rejections are counted in the total but not in the gate: only
    # protocol friction says the session was a poor tool-use example.
    total_protocol_failures = sum(item.metrics.protocol_failures for item in trajectories)
    return {
        "schema_version": "5.0",
        "readable_trajectory_versions": ["2.0", "3.0", "4.0", "5.0"],
        "current_trajectory_schema_sha256": _current_trajectory_schema_sha256(),
        "schema_variants": _schema_variants(trajectories),
        "trajectory_count": len(trajectories),
        "completed": len(completed),
        "failed": len(trajectories) - len(completed),
        "high_quality": sum(item.high_quality for item in trajectories),
        "runs": len({item.run_id for item in trajectories}),
        "models": dict(sorted(models.items())),
        "failure_types": dict(sorted(failures.items())),
        "total_turns": sum(item.metrics.turn_count for item in trajectories),
        "total_tool_calls": total_tool_calls,
        "total_failed_tool_calls": total_failed_tool_calls,
        "total_protocol_failures": total_protocol_failures,
        "total_exploratory_failures": total_failed_tool_calls - total_protocol_failures,
        "protocol_failure_rate": (
            total_protocol_failures / total_tool_calls if total_tool_calls else 0.0
        ),
        "max_protocol_failure_rate": MAX_PROTOCOL_FAILURE_RATE,
        "trajectories_above_protocol_failure_rate": sum(
            item.metrics.protocol_failure_rate > MAX_PROTOCOL_FAILURE_RATE
            for item in trajectories
        ),
        "tool_failures_by_type": dict(sorted(tool_failures.items())),
        "truncated_responses": sum(
            item.metrics.truncated_response_count for item in trajectories
        ),
        "forced_tool_choices": sum(
            item.metrics.forced_tool_choice_count for item in trajectories
        ),
        "truncation_backoffs": sum(
            item.metrics.truncation_backoff_applied for item in trajectories
        ),
        "compacted_tool_results": sum(
            item.metrics.compacted_tool_results for item in trajectories
        ),
        "total_retries": sum(item.metrics.retry_count for item in trajectories),
        # Kept, because records and readers predate the split below, and
        # removing a key from a summary breaks a consumer silently. Read it as
        # a node count's worth of units and nothing finer: §12.2 fixed
        # `committed_rule_count` to mean `len(commitments)` under an inventory
        # and rules under a cascade, so with both shapes permanent (§7.22 item
        # 2) this sum adds correspondence sets to rewrite rules.
        "committed_rules": sum(
            item.metrics.committed_rule_count for item in completed
        ),
        # The same total, split by the shape that gives it its unit. This is
        # the one to quote: "247 committed rules" over a mixed corpus is not a
        # quantity, and until 2026-08-31 it was the only number offered.
        "committed_units_by_shape": dict(
            sorted(
                reduce_units(
                    (item.commit_shape or "none", item.metrics.committed_rule_count)
                    for item in completed
                ).items()
            )
        ),
        # How many nodes this build has committed under each protocol. The
        # migration's daily progress signal, out of data every record already
        # carries — which is exactly what a progress-tracking archive is for.
        "commit_shapes": dict(
            sorted(
                Counter(
                    item.commit_shape or "none" for item in completed
                ).items()
            )
        ),
        # 0 under an inventory by decision rather than by absence (§12.2), so
        # the denominator is stated: a pooled count of 0 over a mixed corpus
        # cannot be read as "no no-op rules were committed".
        "committed_no_op_rules": sum(
            item.committed_no_op_rule_count for item in completed
        ),
        "trajectories_the_no_op_check_applies_to": sum(
            item.commit_shape == "rules" for item in completed
        ),
        "trajectories_with_no_op_rules": sum(
            item.committed_no_op_rule_count > 0 for item in completed
        ),
        "committed_anomalies": sum(
            item.metrics.committed_anomaly_count for item in completed
        ),
        "identity_without_testing": sum(
            item.metrics.identity_without_testing for item in completed
        ),
        "committed_without_inspection": sum(
            item.metrics.committed_without_inspection for item in completed
        ),
        "reported_cost_usd": sum(
            item.metrics.cost_usd or 0.0 for item in trajectories
        ),
        # Reported, not gated. `high_quality` stays a protocol-hygiene filter;
        # whether the branches agreed is closer to a linguistic claim, so it is
        # printed for a reader and changes nothing downstream. See
        # docs/report_reject_or_score.md.
        **_convergence_summary(completed),
        # Distributions, not only pooled means. A corpus whose root nodes are
        # good and whose leaf-adjacent nodes are bad averages to the same
        # numbers as a uniformly mediocre one, and a threshold cannot be
        # calibrated against a number that has already been averaged.
        **_distribution_summary(trajectories, completed),
        "per_node": _per_node_rows(trajectories),
    }


def _distribution(values: Sequence[float]) -> dict[str, Any] | None:
    summary = MetricDistribution.of(values)
    return summary.model_dump(mode="json") if summary is not None else None


def _distribution_summary(trajectories, completed) -> dict[str, Any]:
    steps = [
        item.reconstruction_step
        for item in completed
        if item.reconstruction_step is not None
    ]
    return {
        "protocol_failure_rate_distribution": _distribution(
            [item.metrics.protocol_failure_rate for item in trajectories]
        ),
        "child_convergence_rate_distribution": _distribution(
            [
                step.diagnostics.child_convergence_rate
                for step in steps
                if step.diagnostics.child_convergence_rate is not None
            ]
        ),
        # The concepts a *session* did not select. Nothing to do with the gold
        # proto-forms below, which are the answer key.
        "held_out_convergence_rate_distribution": _distribution(
            [
                item.metrics.held_out_convergence_rate
                for item in completed
                if item.metrics.held_out_convergence_rate is not None
            ]
        ),
        "contrast_reducing_rule_count_distribution": _distribution(
            [
                float(step.diagnostics.contrast_reducing_rule_count)
                for step in steps
                if step.diagnostics.contrast_reducing_rule_count is not None
            ]
        ),
        "rule_coverage_distribution": _distribution(
            [step.diagnostics.rule_coverage for step in steps]
        ),
        # What replaces rule coverage on an inventory node: coverage over
        # alignment columns rather than over (rule x in-scope child) pairs.
        # Reported beside it rather than in place of it, because during the
        # migration both kinds of node exist in one archive.
        "unaccounted_column_rate_distribution": _distribution(
            [
                step.diagnostics.unaccounted_column_rate
                for step in steps
                if step.diagnostics.unaccounted_column_rate is not None
            ]
        ),
        "cross_branch_assembly_rate_distribution": _distribution(
            [
                step.diagnostics.cross_branch_assembly_rate
                for step in steps
                if step.diagnostics.cross_branch_assembly_rate is not None
            ]
        ),
        "alignment_override_distribution": _distribution(
            [
                float(step.diagnostics.alignment_overrides)
                for step in steps
                if step.diagnostics.alignment_overrides is not None
            ]
        ),
    }


def _per_node_rows(trajectories) -> list[dict[str, Any]]:
    """One row per node session, so a reader can see the shape, not the mean."""
    rows = []
    for item in trajectories:
        step = item.reconstruction_step
        diagnostics = step.diagnostics if step is not None else None
        rows.append(
            {
                "run_id": item.run_id,
                "node_id": item.node_id,
                "completed": item.completed,
                "high_quality": item.high_quality,
                "tool_calls": item.metrics.tool_call_count,
                "protocol_failures": item.metrics.protocol_failures,
                "protocol_failure_rate": item.metrics.protocol_failure_rate,
                "committed_rules": item.metrics.committed_rule_count,
                "rule_coverage": (
                    diagnostics.rule_coverage if diagnostics else None
                ),
                "contrast_reducing_rule_count": (
                    diagnostics.contrast_reducing_rule_count
                    if diagnostics
                    else None
                ),
                "child_convergence_rate": (
                    diagnostics.child_convergence_rate if diagnostics else None
                ),
                "held_out_convergence_rate": (
                    item.metrics.held_out_convergence_rate
                ),
                "tie_broken_concept_count": (
                    diagnostics.tie_broken_concept_count if diagnostics else None
                ),
                "commit_shape": item.commit_shape,
                "committed_set_count": (
                    diagnostics.committed_set_count if diagnostics else None
                ),
                "proto_phoneme_count": (
                    diagnostics.proto_phoneme_count if diagnostics else None
                ),
                "unaccounted_column_rate": (
                    diagnostics.unaccounted_column_rate if diagnostics else None
                ),
                "cross_branch_assembly_rate": (
                    diagnostics.cross_branch_assembly_rate
                    if diagnostics
                    else None
                ),
                "alignment_overrides": (
                    diagnostics.alignment_overrides if diagnostics else None
                ),
                "override_singleton_sets_created": (
                    diagnostics.override_singleton_sets_created
                    if diagnostics
                    else None
                ),
                "restored_segment_count": (
                    diagnostics.restored_segment_count if diagnostics else None
                ),
                "held_out_unaccounted_column_rate": (
                    diagnostics.held_out_unaccounted_column_rate
                    if diagnostics
                    else None
                ),
            }
        )
    return rows


def _gold_target_summary(paths: Sequence[str]) -> dict[str, Any]:
    """Graded held-out gold accuracy, folded in from one or more `result.json`.

    **These are gold proto-forms — the answer key — and not the same thing as
    `held_out_convergence_rate` above**, which measures agreement among a
    node's children on concepts the session did not select and never leaves the
    node. The two are named apart on purpose; conflating them would report a
    convergence measure as an accuracy.
    """
    evaluations: list[HistoricalTargetEvaluation] = []
    fallback = 0
    for path in paths:
        result = json.loads(
            Path(path).expanduser().read_text(encoding="utf-8")
        )
        for raw in result.get("historical_target_evaluations", ()):
            evaluation = HistoricalTargetEvaluation.model_validate_json(
                json.dumps(raw)
            )
            # A fallback node's beam is the harness's identity commit. Scoring
            # it measures the fallback, so it is counted and excluded.
            if evaluation.failure_fallback:
                fallback += 1
                continue
            evaluations.append(evaluation)

    def graded(field_name: str) -> list[float]:
        values = []
        for evaluation in evaluations:
            if evaluation.graded is None:
                continue
            distribution = getattr(evaluation.graded, field_name)
            if distribution is not None:
                values.append(distribution.mean)
        return values

    return {
        "results_read": len(paths),
        "scored_node_evaluations": len(evaluations),
        "excluded_failure_fallback_evaluations": fallback,
        "gold_evidence_kinds": sorted(
            {
                evaluation.gold_evidence_kind.value
                for evaluation in evaluations
                if evaluation.gold_evidence_kind is not None
            }
        ),
        "top_exact_rate_distribution": _distribution(
            [evaluation.top_exact_rate for evaluation in evaluations]
        ),
        "beam_exact_rate_distribution": _distribution(
            [evaluation.beam_exact_rate for evaluation in evaluations]
        ),
        "top_normalized_edit_distance_distribution": _distribution(
            graded("top_normalized_edit_distance")
        ),
        "beam_best_normalized_edit_distance_distribution": _distribution(
            graded("beam_best_normalized_edit_distance")
        ),
        "top_bcubed_f1_distribution": _distribution(graded("top_bcubed_f1")),
        "by_node": {
            evaluation.node_id: {
                "source_variety_id": evaluation.source_variety_id,
                "gold_evidence_kind": (
                    evaluation.gold_evidence_kind.value
                    if evaluation.gold_evidence_kind is not None
                    else None
                ),
                "evaluated_concepts": evaluation.evaluated_concepts,
                "top_exact_rate": evaluation.top_exact_rate,
                "beam_exact_rate": evaluation.beam_exact_rate,
                "graded": (
                    evaluation.graded.model_dump(mode="json")
                    if evaluation.graded is not None
                    else None
                ),
            }
            for evaluation in evaluations
        },
        "note": (
            "Gold proto-forms withheld from the model. Distinct from "
            "held_out_convergence_rate, which is a per-node split of the "
            "session's own concepts and makes no claim about correctness. "
            "Normalized edit distance is better when lower; B-Cubed F1 is "
            "better when higher."
        ),
    }


def _convergence_summary(
    completed: Sequence[AgentTrajectory],
) -> dict[str, object]:
    """Aggregate what the deterministic steps recorded about child agreement.

    Only steps that actually carry the measure are averaged. Steps written before
    it existed are counted separately rather than folded in as zeroes, which
    would report a corpus of old records as maximally divergent.
    """
    rates = [
        step.diagnostics.child_convergence_rate
        for step in (item.reconstruction_step for item in completed)
        if step is not None and step.diagnostics.child_convergence_rate is not None
    ]
    supports = [
        step.diagnostics.mean_branch_support
        for step in (item.reconstruction_step for item in completed)
        if step is not None and step.diagnostics.mean_branch_support is not None
    ]
    divergent = sum(
        step.diagnostics.divergent_concept_count or 0
        for step in (item.reconstruction_step for item in completed)
        if step is not None
    )
    inspected = [
        (
            step.diagnostics.concepts_inspected,
            step.diagnostics.concepts_available,
        )
        for step in (item.reconstruction_step for item in completed)
        if step is not None
        and step.diagnostics.concepts_inspected is not None
        and step.diagnostics.concepts_available is not None
    ]
    tie_broken = sum(
        step.diagnostics.tie_broken_concept_count or 0
        for step in (item.reconstruction_step for item in completed)
        if step is not None
    )
    return {
        "nodes_with_convergence_recorded": len(rates),
        "tie_broken_concepts": tie_broken,
        "mean_child_convergence_rate": (
            sum(rates) / len(rates) if rates else None
        ),
        "divergent_concepts": divergent,
        "mean_branch_support": (
            sum(supports) / len(supports) if supports else None
        ),
        "concepts_inspected": sum(count for count, _ in inspected),
        "concepts_available": sum(total for _, total in inspected),
    }


def _command_validate_trajectories(args: argparse.Namespace) -> None:
    trajectories = TrajectoryDatasetBuilder.read_jsonl(args.input)
    print(
        json.dumps(
            {
                "valid": True,
                **_trajectory_summary(trajectories),
            },
            indent=2,
            sort_keys=True,
        )
    )


def _command_summarize_trajectories(args: argparse.Namespace) -> None:
    trajectories = TrajectoryDatasetBuilder.read_jsonl(args.input)
    summary = _trajectory_summary(trajectories)
    if args.result:
        summary["gold_target_evaluation"] = _gold_target_summary(args.result)
    print(json.dumps(summary, indent=2, sort_keys=True))


def _command_inspect_run(args: argparse.Namespace) -> None:
    text, _ = inspect_run(
        args.run_dir,
        html_path=args.html,
        form_limit=None if args.all_forms else DEFAULT_FORM_LIMIT,
    )
    print(text, end="")
    if args.html:
        print(f"wrote {args.html}", file=sys.stderr)


def _command_visualize_run(args: argparse.Namespace) -> None:
    if args.serve:
        serve(
            args.run_dir,
            port=args.port,
            payload_chars=args.max_payload_chars,
        )
        return
    destination = visualize_run(
        args.run_dir,
        html_path=args.html,
        form_limit=None if args.all_forms else DEFAULT_FORM_LIMIT,
        payload_chars=args.max_payload_chars,
    )
    print(f"wrote {destination}")


def _command_ui(args: argparse.Namespace) -> None:
    """Launch the local FastAPI + SSE Cognate Reconstruction Agent UI workbench."""
    try:
        from cognate_reconstruction.ui.server import run_ui_server
    except ImportError as error:
        raise RuntimeError(
            "cognate-reconstruct ui requires optional UI dependencies; install with "
            "`pip install -e '.[ui]'`."
        ) from error
    run_ui_server(
        runs_dir=args.runs_dir,
        explicit_runs=tuple(args.run or ()),
        datasets_dir=args.datasets_dir,
        host=args.host,
        port=args.port,
        open_browser=(not args.no_browser),
        dev_mode=bool(args.dev),
    )


def _command_export_trajectories(args: argparse.Namespace) -> None:
    trajectories = TrajectoryDatasetBuilder.read_jsonl(args.input)
    examples = TrajectoryDatasetBuilder().build(
        trajectories,
        include_incomplete=args.include_incomplete,
        high_quality_only=args.high_quality_only,
        max_anomaly_rate=args.max_anomaly_rate,
    )
    TrajectoryDatasetBuilder.write_jsonl(examples, args.output)
    print(
        f"wrote {len(examples)} generic tool-use examples to {args.output}",
        file=sys.stderr,
    )
    if args.high_quality_only:
        # §7.22 item 3. The gate applies two workflow conditions to a cascade
        # and one to an inventory, and both branches are correct: correspondence
        # sets have no order, so `test_rule_cascade`'s condition has no subject
        # there. What was missing is that a corpus selected under it mixes
        # sessions filtered at two strictnesses with nothing saying so, and a
        # selection cannot be un-made later. So the mix is printed with the
        # selection rather than the asymmetry being argued away.
        passed = Counter(
            item.commit_shape or "none"
            for item in trajectories
            if item.completed and item.high_quality
        )
        offered = Counter(
            item.commit_shape or "none" for item in trajectories if item.completed
        )
        print(
            "  --high-quality-only applies a different number of workflow "
            "conditions per commit shape (2 to 'rules', 1 to 'inventory'), so "
            "this corpus is filtered at two strictnesses:",
            file=sys.stderr,
        )
        for shape in sorted(offered):
            print(
                f"    {shape:<12} {passed.get(shape, 0)} of {offered[shape]} "
                "completed trajectories passed",
                file=sys.stderr,
            )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cognate-reconstruct",
        description="Run the deterministic cognate-reconstruction harness.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    models = subparsers.add_parser(
        "lm-studio-models",
        help="List model IDs exposed by an LM Studio local server.",
    )
    models.add_argument("--api-base", default=DEFAULT_LM_STUDIO_BASE)
    models.add_argument(
        "--api-key-env",
        help="Read an optional API key from this environment variable.",
    )
    models.set_defaults(handler=_command_models)

    unsloth_models = subparsers.add_parser(
        "unsloth-studio-models",
        help="List model IDs exposed by an Unsloth Studio local server.",
    )
    unsloth_models.add_argument("--api-base", default=DEFAULT_UNSLOTH_STUDIO_BASE)
    unsloth_models.add_argument(
        "--api-key-env",
        help=(
            "Read an optional API key from this environment variable "
            "(defaults to UNSLOTH_STUDIO_API_KEY / UNSLOTH_STUDIO_AUTH_TOKEN when set)."
        ),
    )
    unsloth_models.add_argument(
        "--loaded-only",
        action="store_true",
        help="List only models currently marked loaded by Unsloth Studio.",
    )
    unsloth_models.add_argument(
        "--verbose",
        action="store_true",
        help="Include loaded/unloaded status beside each model ID.",
    )
    unsloth_models.set_defaults(handler=_command_unsloth_studio_models)

    gemini_models = subparsers.add_parser(
        "gemini-models",
        help="List Gemini model IDs this API key may call with generateContent.",
    )
    gemini_models.add_argument("--api-base", default=DEFAULT_GEMINI_BASE)
    gemini_models.add_argument(
        "--api-key-env",
        default=DEFAULT_GEMINI_KEY_ENV,
        help="Read the Gemini API key from this environment variable.",
    )
    gemini_models.set_defaults(handler=_command_gemini_models)

    openai_models = subparsers.add_parser(
        "openai-models",
        help="List OpenAI model IDs accessible to this API key.",
    )
    openai_models.add_argument("--api-base", default=DEFAULT_OPENAI_BASE)
    openai_models.add_argument(
        "--api-key-env",
        default=DEFAULT_OPENAI_KEY_ENV,
        help="Read the OpenAI API key from this environment variable.",
    )
    openai_models.set_defaults(handler=_command_openai_models)

    anthropic_models = subparsers.add_parser(
        "anthropic-models",
        help="List Anthropic model IDs accessible to this API key.",
    )
    anthropic_models.add_argument("--api-base", default=DEFAULT_ANTHROPIC_BASE)
    anthropic_models.add_argument(
        "--api-key-env",
        default=DEFAULT_ANTHROPIC_KEY_ENV,
        help="Read the Anthropic API key from this environment variable.",
    )
    anthropic_models.set_defaults(handler=_command_anthropic_models)

    varieties = subparsers.add_parser(
        "list-lexibank-varieties",
        help="List dataset-scoped variety IDs in local Lexibank CLDF.",
    )
    varieties.add_argument("--dataset", required=True)
    varieties.set_defaults(handler=_command_list_lexibank)

    prepare = subparsers.add_parser(
        "prepare-lexibank",
        help="Convert local Lexibank CLDF to strict workbench JSON.",
    )
    prepare.add_argument("--dataset", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument(
        "--variety-id",
        action="append",
        help="Exact dataset-scoped variety ID; repeat to select a subset.",
    )
    prepare.add_argument(
        "--concept-id",
        action="append",
        help=(
            "Exact Concepticon or dataset-scoped fallback concept ID; repeat "
            "to make a bounded experiment subset."
        ),
    )
    prepare.add_argument(
        "--newick-file",
        help=(
            "Recommended: classification Newick whose leaves use exact "
            "dataset-scoped variety IDs."
        ),
    )
    prepare.add_argument(
        "--tree-method",
        choices=["neighbor", "upgma"],
        default="neighbor",
        help="Exploratory lexical-tree fallback when --newick-file is absent.",
    )
    historical_source = prepare.add_mutually_exclusive_group()
    historical_source.add_argument(
        "--historical-bindings",
        help=(
            "Strict JSON mapping source varieties to explicit internal nodes "
            "with target or anchor roles."
        ),
    )
    historical_source.add_argument(
        "--historical-lineages",
        help=(
            "Curated lineage CSV; target variety IDs must also be exact "
            "internal node IDs in --newick-file."
        ),
    )
    prepare.add_argument(
        "--historical-role",
        choices=[role.value for role in HistoricalFormRole],
        help="Role assigned to targets loaded through --historical-lineages.",
    )
    prepare.set_defaults(handler=_command_prepare_lexibank)

    prepare_sp = subparsers.add_parser(
        "prepare-synthphylo",
        help="Convert a local SynthPhylo v1 bundle directory into strict workbench JSON.",
    )
    prepare_sp.add_argument(
        "--bundle",
        required=True,
        help=(
            "Path to a SynthPhylo bundle directory, generation_manifest.json, "
            "or cldf/Wordlist-metadata.json."
        ),
    )
    prepare_sp.add_argument("--output", required=True)
    prepare_sp.add_argument(
        "--regime",
        default=DEFAULT_SYNTHPHYLO_REGIME,
        help=(
            "SynthPhylo evaluation regime used for target validity and oracle "
            f"ceilings (default: {DEFAULT_SYNTHPHYLO_REGIME})."
        ),
    )
    prepare_sp.add_argument(
        "--view",
        default=DEFAULT_SYNTHPHYLO_VIEW,
        help=(
            "SynthPhylo representation view used for target validity and oracle "
            f"ceilings (default: {DEFAULT_SYNTHPHYLO_VIEW})."
        ),
    )
    prepare_sp.add_argument(
        "--k-max-alternatives",
        type=int,
        default=None,
        help=(
            "Optional cap on tie alternatives emitted per underdetermined "
            "proto-form (defaults to identifiability_oracle.json k_max_alternatives or 8)."
        ),
    )
    prepare_sp.add_argument(
        "--blind-only",
        action="store_true",
        default=False,
        help="Omit truth/proto_lexicons.json historical_form_bindings from the payload.",
    )
    prepare_sp.add_argument(
        "--exclude-flagged-loans",
        action="store_true",
        default=False,
        help="Filter out leaf forms whose CLDF FormTable.Loan flag is true.",
    )
    prepare_sp.add_argument(
        "--no-verify-sha256",
        action="store_true",
        default=False,
        help="Skip CLDF directory SHA-256 verification against generation_manifest.json.",
    )
    prepare_sp.add_argument(
        "--tree-source",
        choices=("provided", "induced"),
        default="provided",
        help=(
            "Use the bundle's Newick tree ('provided', default) or induce one "
            "from lexical distances ('induced', requires --blind-only)."
        ),
    )
    prepare_sp.add_argument(
        "--tree-method",
        choices=("neighbor", "upgma"),
        default="neighbor",
        help="Exploratory lexical-tree induction method when --tree-source=induced.",
    )
    prepare_sp.add_argument(
        "--summary-json",
        default=None,
        help="Optional path to write a structured JSON ingestion & oracle summary.",
    )
    prepare_sp.set_defaults(handler=_command_prepare_synthphylo)

    infer = subparsers.add_parser(
        "infer",
        help="Reconstruct every internal node from strict workbench JSON.",
    )
    infer.add_argument("--input", required=True)
    infer.add_argument("--model", required=True)
    infer.add_argument("--output", default="reconstruction_result.json")
    infer.add_argument("--trajectories", default="trajectories.jsonl")
    infer.add_argument(
        "--events",
        default="reconstruction_events.jsonl",
        help="Append structured operational events to this JSONL file.",
    )
    infer.add_argument("--no-events", action="store_true")
    infer.add_argument("--anchors", help="Strict versioned anchor JSON file.")
    infer.add_argument(
        "--preset",
        choices=["lm-studio", "unsloth-studio", "gemini", "openai", "anthropic"],
        help="Optional provider preset; generic LiteLLM identifiers need none.",
    )
    infer.add_argument(
        "--lm-studio",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    infer.add_argument(
        "--unsloth-studio",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    infer.add_argument("--api-base")
    infer.add_argument(
        "--api-key-env",
        help=(
            "Read the API key from this environment variable. Secrets are "
            "never written to configs, events, trajectories, or checkpoints."
        ),
    )
    infer.add_argument(
        "--provider-config",
        help=(
            "JSON object of provider-specific non-secret LiteLLM options; "
            "secret-like keys are rejected."
        ),
    )
    infer.add_argument("--no-preflight", action="store_true")
    infer.add_argument(
        "--reasoning-effort",
        choices=list(REASONING_EFFORT_CHOICES),
        help=(
            "Reasoning budget for backends that expose one; recorded in the "
            "configuration digest. Gemini 3 thinks at 'low' when this is unset."
        ),
    )
    infer.add_argument(
        "--reasoning-history",
        choices=("drop", "keep", "auto"),
        default=None,
        help=(
            "Whether earlier steps of the current tool loop go back with the "
            "model's own reasoning (OpenAI-shaped routes). 'keep' resends it "
            "within --reasoning-history-budget. 'auto', the default, decides from "
            "the chat template (keep only where the template needs it) and falls "
            "back to drop with a warning when it cannot; given explicitly, it "
            "refuses instead. 'keep' enters the digest; every decision is in "
            "run_summary.json."
        ),
    )
    infer.add_argument(
        "--chat-template",
        help="Chat template file for --reasoning-history auto, instead of LM Studio's loaded one.",
    )
    infer.add_argument(
        "--reasoning-history-budget",
        type=int,
        default=16000,
        help="Tokens of the most recent steps' reasoning resent in full under 'keep'.",
    )
    infer.add_argument(
        "--reasoning-history-head",
        type=int,
        default=200,
        help="Tokens kept from each older step's reasoning once the budget is spent.",
    )
    infer.add_argument("--beam-width", type=int, default=5)
    infer.add_argument(
        "--anchor-policy",
        choices=[policy.value for policy in AnchorPolicy],
        default=AnchorPolicy.ADVISORY.value,
    )
    infer.add_argument("--anchor-match-factor", type=float, default=100.0)
    infer.add_argument(
        "--temperature",
        type=float,
        help=(
            "Sampling temperature. Unset means 0.1, except under --preset "
            "gemini, OpenAI reasoning models (o1/o3/o4/gpt-5), and Anthropic "
            "with thinking enabled, where the default is 1.0."
        ),
    )
    infer.add_argument(
        "--mode",
        action=_TrackExplicitStoreAction,
        choices=("fixed-tree", "blind-workspace"),
        default="fixed-tree",
        help=(
            "Execution mode: 'fixed-tree' (default for legacy per-node TreeTraverser "
            "replay) or 'blind-workspace' (unified continuous FamilyWorkspace session "
            "with Two-Tier WorkingBoard and pre-spill structured compaction)."
        ),
    )
    infer.add_argument(
        "--include-paradigms",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Include inflectional paradigms for internal reconstruction in blind-workspace "
            "mode. When omitted (default), SynthPhylo bundles auto-honor blind_manifest.json "
            "include_paradigms and plain CLDF/JSON inputs keep their default."
        ),
    )
    infer.add_argument(
        "--initial-prior",
        type=str,
        default=None,
        help=(
            "Optional unstructured free-text initial linguist priors (blind-workspace mode; "
            "injected on Turn 1 as [INITIAL_LINGUIST_PRIORS] so explicit groupings become "
            "origin='human_steered' clades)."
        ),
    )
    infer.add_argument(
        "--initial-prior-file",
        type=str,
        default=None,
        help=(
            "Path to a UTF-8 text file of unstructured initial linguist priors "
            "(blind-workspace mode; mutually exclusive with --initial-prior)."
        ),
    )
    infer.add_argument(
        "--live-board",
        action="store_true",
        default=False,
        help=(
            "Render live split-pane Two-Tier WorkingBoard & HITL steering dashboard "
            "(blind-workspace mode; zero extra terminal dependencies required)."
        ),
    )
    infer.add_argument(
        "--ui-trace",
        action="store_true",
        default=False,
        help=(
            "Opt-in rich telemetry sidecar writing ui_trace.jsonl (assistant prose, "
            "3-state thinking metadata, capped read-only tool details) in blind-workspace "
            "mode. OFF by default for CLI and benchmark sweeps."
        ),
    )
    infer.add_argument(
        "--enable-ask-linguist",
        action="store_true",
        default=False,
        help=(
            "Opt-in interactive mode registering the ask_linguist tool in blind-workspace "
            "mode (default False: strictly unregistered with 0 schema tokens on autonomous "
            "and blind benchmark runs)."
        ),
    )
    infer.add_argument(
        "--max-ask-linguist-calls",
        type=int,
        default=3,
        help="Hard per-session cap for ask_linguist when --enable-ask-linguist is set (default 3).",
    )
    infer.add_argument(
        "--min-turns-between-asks",
        type=int,
        default=5,
        help="Minimum turns cooldown between ask_linguist calls when --enable-ask-linguist is set (default 5).",
    )
    infer.add_argument(
        "--hierarchical-threshold",
        action=_TrackExplicitStoreAction,
        type=int,
        default=DEFAULT_HIERARCHICAL_THRESHOLD,
        help=(
            "Taxon-count threshold triggering 3-stage HierarchicalFamilyOrchestrator "
            "macro-family decomposition under --mode blind-workspace (default 15; "
            "<= threshold runs directly in one continuous FamilySessionOrchestrator)."
        ),
    )
    infer.add_argument(
        "--timeout",
        action=_TrackExplicitStoreAction,
        type=float,
        default=300.0,
        help="Single provider request timeout in seconds (default 300s cloud; 900s for local presets unsloth-studio/lm-studio).",
    )
    infer.add_argument(
        "--max-turns",
        action=_TrackExplicitStoreAction,
        type=_parse_cli_loop_limit,
        default=24,
        help=(
            "Maximum model turns (default 24 in fixed-tree mode; default 120 in "
            "blind-workspace mode, or unlimited when --max-total-cost-usd / "
            "--max-run-seconds is set; 0 or 'none' removes the cap in blind-workspace mode)."
        ),
    )
    infer.add_argument("--agent-instructions", help="Explicit system-text arm; content is hashed. Default: packaged corrected instructions.")
    infer.add_argument(
        "--inventory-protocol",
        choices=(*INVENTORY_PROTOCOLS, "stored-hypothesis-v2"),
        default="stored-hypothesis",
        help="Select compact choices/immutable handles with incremental patching (stored-hypothesis, default; stored-hypothesis-v2 accepted as a backwards-compatible alias) or full inventory payloads (full-payload); both commit shapes remain supported.",
    )
    infer.add_argument(
        "--max-tool-calls",
        action=_TrackExplicitStoreAction,
        type=_parse_cli_loop_limit,
        default=64,
        help=(
            "Maximum tool calls (default 64 per node in fixed-tree mode; default 320 "
            "in blind-workspace mode; 0 or 'none' removes the cap in blind-workspace mode)."
        ),
    )
    infer.add_argument("--max-retries", type=int, default=6)
    infer.add_argument("--retry-backoff-seconds", type=float, default=10.0)
    infer.add_argument(
        "--max-retry-seconds",
        action=_TrackExplicitStoreAction,
        type=float,
        default=300.0,
        help="Elapsed cap per rejected request, including attempts/backoff (auto-scales to >= timeout on cloud and >= max(1800, 2*timeout) on local presets when omitted).",
    )
    infer.add_argument("--retry-max-delay-seconds", type=float, default=60.0, help="Exponential backoff ceiling; a longer Retry-After is honored only within remaining caps.")
    infer.add_argument("--max-total-turns", type=int)
    infer.add_argument("--max-total-tool-calls", type=int)
    infer.add_argument("--max-run-seconds", type=float)
    infer.add_argument("--max-total-cost-usd", type=float)
    infer.add_argument(
        "--unknown-cost-reserve-usd",
        type=float,
        default=None,
        help=(
            "Optional positive worst-case USD reserve charged per unknown-cost "
            "provider request against --max-total-cost-usd (for example when "
            "resuming after an HTTP timeout with unknown response state). When "
            "omitted, any unknown-cost request stops a cost-capped run. Does "
            "not affect configuration_sha256."
        ),
    )
    infer.add_argument(
        "--resume-max-turns",
        type=int,
        default=None,
        help=(
            "Resume-only override for per-node model turn cap (0 removes the "
            "per-node turn limit, relying on cost/time/stall caps instead). "
            "Requires --resume and keeps the checkpoint's configuration_sha256."
        ),
    )
    infer.add_argument(
        "--resume-max-tool-calls",
        type=int,
        default=None,
        help=(
            "Resume-only override for per-node tool-call cap (0 removes the "
            "per-node tool-call limit). Requires --resume and keeps the "
            "checkpoint's configuration_sha256."
        ),
    )
    infer.add_argument(
        "--tied-confidence-threshold",
        type=float,
        default=None,
        help=(
            "Optional confidence threshold in [0.0, 1.0) (e.g. 0.5) for "
            "retaining tied proto-segments in assembled intermediate beams "
            "(R05). Passed to both preview and committed ProtoInventoryAssembler "
            "call sites; joins configuration_sha256 only when set."
        ),
    )
    infer.add_argument(
        "--normalize-column-outcomes",
        action="store_true",
        default=False,
        help=(
            "Opt-in BeamPolicy flag: normalize committed column outcome masses "
            "per column so single-outcome committed columns carry log(1.0)=0.0 "
            "(eliminating identity confidence length bias) while keeping "
            "residue columns at log(0.25). Joins configuration_sha256 only when set."
        ),
    )
    infer.add_argument(
        "--soft-unequal-alternatives",
        action="store_true",
        default=False,
        help=(
            "Opt-in BeamPolicy flag (Option 5B): expand committed columns with "
            "confidence c < 1.0 (and <= --tied-confidence-threshold when set), "
            "assigning chosen mass c and splitting (1-c)/(K-1) across competing "
            "alternatives with uncommitted reflex rivals capped below committed "
            "rivals and residue mass. Joins configuration_sha256 only when set."
        ),
    )
    infer.add_argument(
        "--expand-single-unit-residue-ties",
        action="store_true",
        default=False,
        help=(
            "Opt-in BeamPolicy flag: on single-unit concepts, expand uncommitted "
            "residue_policy columns with >= 2 distinct non-gap daughter reflexes "
            "at equal log(0.25) mass. Joins configuration_sha256 only when set."
        ),
    )
    infer.add_argument(
        "--survey-child-beam-top-k",
        action=_TrackExplicitStoreAction,
        default=str(DEFAULT_SURVEY_CHILD_BEAM_TOP_K),
        help=(
            "Cap reconstructed internal child beam candidates during survey and "
            "proto-assembly to the top K ranks (positive integer, or 'none'/'all'/'0' "
            f"for uncapped; default {DEFAULT_SURVEY_CHILD_BEAM_TOP_K}). Observed leaf "
            "forms are never capped. Joins configuration_sha256 when set."
        ),
    )
    infer.add_argument(
        "--max-group-deviations",
        action=_TrackExplicitStoreAction,
        default="auto",
        help=(
            "Maximum simultaneous subordinate outcome-group deviations during "
            "tied/soft beam expansion (non-negative integer, 'auto', or "
            "'none'/'unlimited'; default 'auto' -> 1 when --soft-unequal-alternatives "
            "or --expand-single-unit-residue-ties is enabled, else none). Exact "
            "equal-mass ties have zero deviation cost and are never suppressed."
        ),
    )
    infer.add_argument(
        "--peripheral-residue-policy",
        action=_TrackExplicitStoreAction,
        choices=("witness_default", "cladistic_tie"),
        default="witness_default",
        help=(
            "How outer peripheral single-witness residue spans are scored when "
            "--expand-single-unit-residue-ties is active ('witness_default' "
            "preserves witness orientation; 'cladistic_tie' scores atomic span "
            "retention vs deletion at 1/d vs (d-1)/d across d stem-attested children)."
        ),
    )
    infer.add_argument(
        "--phoneme-class-mode",
        action=_TrackExplicitStoreAction,
        choices=PHONEME_CLASS_MODES,
        default="off",
        help=(
            "Phoneme class conditioning mode: 'off' (default, literal segments "
            "and explicit disjunctions only), 'model' (agent may declare and "
            "reference $CLASS_ID classes), or 'file' (read-only classes from "
            "--phoneme-classes-file)."
        ),
    )
    infer.add_argument(
        "--phoneme-classes-file",
        action=_TrackExplicitStoreAction,
        type=str,
        default=None,
        help=(
            "Path to a JSON or YAML phoneme class specification file. Required "
            "when --phoneme-class-mode=file and disallowed otherwise."
        ),
    )
    infer.add_argument(
        "--proposed-phoneme-classes-dir",
        action=_TrackExplicitStoreAction,
        type=str,
        default=None,
        help=(
            "Optional directory where per-node proposed phoneme-class JSON "
            "artifacts are written in --phoneme-class-mode=model. Does not "
            "affect configuration_sha256."
        ),
    )
    infer.add_argument(
        "--report-extension",
        dest="report_extensions",
        action=_TrackExplicitAppendAction,
        choices=("assembly_provenance", "context_association"),
        default=None,
        help=(
            "Opt-in live tool-report extension (repeatable). When omitted, tool "
            "outputs omit extension keys and stay byte-identical; joins "
            "configuration_sha256 only when set."
        ),
    )
    infer.add_argument(
        "--compaction-watermark-tokens",
        type=int,
        default=None,
        help=(
            "Optional prompt-token watermark (>= 8192; e.g. 400000 default for cloud "
            "blind-workspace sessions, 256000 for legacy fixed-tree replay, 96000 for "
            "local Qwen). Preserves prefix caches below the watermark."
        ),
    )
    infer.add_argument(
        "--resume-compaction-watermark-tokens",
        type=int,
        default=None,
        help=(
            "Resume-only advisory override for prompt-token compaction watermark "
            "(>= 8192, e.g. 400000 to resume a legacy v3 256000 checkpoint at 400k). "
            "Requires --resume and keeps the checkpoint's configuration_sha256."
        ),
    )
    infer.add_argument(
        "--stop-after-node",
        help=(
            "End the traversal once this internal node's step is recorded; later "
            "nodes are not attempted. The run summary is written as a planned "
            "stop (status interrupted, failure_kind planned_stop) with the "
            "completed steps, the checkpoint keeps them, and no result.json is "
            "written. For diagnostics that score one node."
        ),
    )
    infer.add_argument(
        "--price-table",
        help=(
            "Versioned JSON price table (price-table-v1) for a model LiteLLM "
            "cannot price. Its entry for --model replaces LiteLLM's reported "
            "cost with an upper bound from token counts; the table digest joins "
            "the configuration digest. Refused outside the entry's dates."
        ),
    )
    infer.add_argument(
        "--max-repeated-tool-failures",
        type=int,
        default=3,
        help=(
            "Rejections sharing one (tool, error code) signature inside the "
            "stall window before the node is corrected once and then stopped."
        ),
    )
    infer.add_argument(
        "--stall-window-calls",
        type=int,
        help=(
            "Trailing tool calls the stall detector remembers, successes "
            "included. Defaults to 3x --max-repeated-tool-failures."
        ),
    )
    infer.add_argument(
        "--max-truncated-responses",
        type=int,
        default=3,
        help=(
            "Truncated responses carrying no tool call before the node ends "
            "in ProtocolStallError."
        ),
    )
    infer.add_argument(
        "--fail-fast",
        action="store_true",
        help=(
            "End the whole run at the first node whose session fails, instead "
            "of recording the failure, committing an identity fallback for "
            "that node, and continuing the traversal."
        ),
    )
    infer.add_argument(
        "--max-failed-nodes",
        type=int,
        default=DEFAULT_MAX_FAILED_NODES,
        help=(
            "Node failures to fall back over before the run stops. 0 is "
            f"equivalent to --fail-fast. Default {DEFAULT_MAX_FAILED_NODES}."
        ),
    )
    infer.add_argument(
        "--allow-truncation-backoff",
        action="store_true",
        help=(
            "Permit the harness to raise max_tokens above the value in "
            "--provider-config after a truncated response with no tool call. "
            "Off by default: max_tokens is your option, not the harness's."
        ),
    )
    infer.add_argument(
        "--truncation-max-tokens-ceiling",
        type=int,
        help=(
            "Hard upper bound for --allow-truncation-backoff, which is "
            "required whenever that flag is set."
        ),
    )
    infer.add_argument(
        "--checkpoint",
        help="Atomically save completed internal-node boundaries here.",
    )
    infer.add_argument(
        "--resume",
        action="store_true",
        help="Resume a matching --checkpoint without rerunning completed nodes.",
    )
    infer.add_argument("--run-id")
    infer.add_argument("--max-event-chars", type=int, default=4000)
    infer.add_argument(
        "--quiet",
        action="store_true",
        help="Disable the readable trace; structured events remain enabled.",
    )
    infer.set_defaults(handler=_command_infer)

    build = subparsers.add_parser(
        "build-benchmark",
        help=(
            "Build a runnable benchmark payload from a declarative definition "
            "and local CLDF."
        ),
    )
    build.add_argument(
        "--name",
        help=(
            "A checked-in definition under benchmarks/. Available: "
            f"{', '.join(available_definitions()) or 'none'}."
        ),
    )
    build.add_argument(
        "--definition",
        help="Path to a benchmark definition JSON file.",
    )
    build.add_argument(
        "--output",
        help=(
            "Where to write the payload. Defaults to "
            "runs/benchmarks/<name>.json for --name."
        ),
    )
    build.set_defaults(handler=_command_build_benchmark)

    sweep = subparsers.add_parser(
        "run-benchmark",
        help=(
            "Run one benchmark N times, tolerate failures, and aggregate the "
            "seeds with spread."
        ),
    )
    sweep.add_argument(
        "--benchmark",
        required=True,
        help="A built payload path, or the name of a defined benchmark.",
    )
    sweep.add_argument("--model", required=True)
    sweep.add_argument("--seeds", type=int, default=3)
    sweep.add_argument("--out-dir", required=True)
    sweep.add_argument("--run-id-prefix", default="sweep")
    sweep.add_argument(
        "--preset",
        choices=("lm-studio", "unsloth-studio", "gemini", "openai", "anthropic"),
    )
    sweep.add_argument(
        "--reasoning-effort",
        choices=REASONING_EFFORT_CHOICES,
        help="Passed to every repetition; see 'infer --reasoning-effort'.",
    )
    sweep.add_argument("--api-base")
    sweep.add_argument("--provider-config")
    sweep.add_argument(
        "--provider-seed-base",
        type=int,
        help=(
            "Write a per-repetition provider config setting 'seed' to this "
            "value plus the repetition index. Without it, repetitions differ "
            "only by provider nondeterminism, which the aggregate says."
        ),
    )
    sweep.add_argument("--beam-width", type=int, default=5)
    sweep.add_argument(
        "--temperature",
        type=float,
        help="Passed to every repetition; see 'infer --temperature'.",
    )
    sweep.add_argument("--max-turns", type=int, default=24)
    sweep.add_argument("--max-tool-calls", type=int, default=64)
    sweep.add_argument(
        "--max-failed-nodes",
        type=int,
        default=DEFAULT_MAX_FAILED_NODES,
        help=(
            "Passed to each run. A seed that exhausts this writes no "
            "result.json and is aggregated as abandoned, never as a "
            "completion."
        ),
    )
    sweep.add_argument("--quiet", action="store_true")
    sweep.add_argument(
        "--no-oracle",
        action="store_true",
        help="Skip the oracle-ceiling measurement of the same payload.",
    )
    sweep.add_argument(
        "--normalize-column-outcomes",
        action="store_true",
        default=False,
        help="Forwarded to every `infer` invocation; see `infer --normalize-column-outcomes`.",
    )
    sweep.add_argument(
        "--soft-unequal-alternatives",
        action="store_true",
        default=False,
        help="Forwarded to every `infer` invocation; see `infer --soft-unequal-alternatives`.",
    )
    sweep.add_argument(
        "--expand-single-unit-residue-ties",
        action="store_true",
        default=False,
        help="Forwarded to every `infer` invocation; see `infer --expand-single-unit-residue-ties`.",
    )
    sweep.add_argument(
        "--survey-child-beam-top-k",
        default=str(DEFAULT_SURVEY_CHILD_BEAM_TOP_K),
        help="Forwarded to every `infer` invocation; see `infer --survey-child-beam-top-k`.",
    )
    sweep.add_argument(
        "--max-group-deviations",
        default="auto",
        help="Forwarded to every `infer` invocation; see `infer --max-group-deviations`.",
    )
    sweep.add_argument(
        "--peripheral-residue-policy",
        choices=("witness_default", "cladistic_tie"),
        default="witness_default",
        help="Forwarded to every `infer` invocation; see `infer --peripheral-residue-policy`.",
    )
    sweep.add_argument(
        "--phoneme-class-mode",
        choices=PHONEME_CLASS_MODES,
        default="off",
        help="Forwarded to every `infer` invocation; see `infer --phoneme-class-mode`.",
    )
    sweep.add_argument(
        "--phoneme-classes-file",
        type=str,
        default=None,
        help="Forwarded to every `infer` invocation; see `infer --phoneme-classes-file`.",
    )
    sweep.add_argument(
        "--report-extension",
        dest="report_extensions",
        action="append",
        choices=("assembly_provenance", "context_association"),
        default=None,
        help="Forwarded to every `infer` invocation; see `infer --report-extension`.",
    )
    sweep.add_argument(
        "--infer-arg",
        action="append",
        help=(
            "Extra argument passed through to every `infer` invocation. "
            "Repeatable."
        ),
    )
    sweep.set_defaults(handler=_command_run_benchmark)

    synthetic = subparsers.add_parser(
        "build-synthetic",
        help=(
            "Generate a family from a proto-lexicon and a known cascade, with "
            "a separate answer key."
        ),
    )
    synthetic.add_argument(
        "--name",
        help=(
            "A checked-in family under benchmarks/synthetic/. Available: "
            f"{', '.join(available_synthetic_families()) or 'none'}."
        ),
    )
    synthetic.add_argument(
        "--definition", help="Path to a synthetic family definition JSON file."
    )
    synthetic.add_argument("--output", help="Where to write the benchmark payload.")
    synthetic.add_argument(
        "--answer-key",
        help=(
            "Where to write the true cascade per branch. Never written into "
            "the payload."
        ),
    )
    synthetic.set_defaults(handler=_command_build_synthetic)

    score = subparsers.add_parser(
        "score-synthetic",
        help=(
            "Score a run's committed changes and their direction against a "
            "synthetic answer key."
        ),
    )
    score.add_argument("--answer-key", required=True)
    score.add_argument(
        "--run-dir",
        required=True,
        help="A run directory holding trajectories.jsonl.",
    )
    score.set_defaults(handler=_command_score_synthetic)

    validate = subparsers.add_parser(
        "validate-trajectories",
        help="Strictly validate every line of a trajectory JSONL file.",
    )
    validate.add_argument("--input", required=True)
    validate.set_defaults(handler=_command_validate_trajectories)

    summary = subparsers.add_parser(
        "summarize-trajectories",
        help="Summarize completion, quality, usage, and failure metadata.",
    )
    summary.add_argument("--input", required=True)
    summary.add_argument(
        "--result",
        action="append",
        help=(
            "A run's result.json, folded in as graded held-out gold accuracy "
            "with distributions. Repeatable."
        ),
    )
    summary.set_defaults(handler=_command_summarize_trajectories)

    inspect = subparsers.add_parser(
        "inspect-run",
        help="Report one run directory's artifacts in readable form.",
    )
    inspect.add_argument(
        "--run-dir",
        required=True,
        help=(
            "Directory holding result.json and trajectories.jsonl; "
            "events.jsonl is used when present."
        ),
    )
    inspect.add_argument(
        "--html",
        help="Also write a single self-contained HTML file to this path.",
    )
    inspect.add_argument(
        "--all-forms",
        action="store_true",
        help=(
            f"List every reconstructed form instead of the first "
            f"{DEFAULT_FORM_LIMIT} per node."
        ),
    )
    inspect.set_defaults(handler=_command_inspect_run)

    visualize = subparsers.add_parser(
        "visualize-run",
        help="Browse a run's sessions turn by turn, live or after the fact.",
    )
    visualize.add_argument(
        "--run-dir",
        required=True,
        help=(
            "Directory holding trajectories.jsonl, result.json, and "
            "events.jsonl. With --serve, a directory a run is still writing."
        ),
    )
    visualize.add_argument(
        "--html",
        help=(
            "Where to write the standalone page. Defaults to "
            f"<run-dir>/{DEFAULT_OUTPUT_NAME}."
        ),
    )
    visualize.add_argument(
        "--serve",
        action="store_true",
        help=(
            "Serve the page on the loopback interface instead of writing it, "
            "rebuilding on each request so a run in progress can be watched."
        ),
    )
    visualize.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port for --serve (default {DEFAULT_PORT}).",
    )
    visualize.add_argument(
        "--max-payload-chars",
        type=int,
        default=DEFAULT_PAYLOAD_CHARS,
        help=(
            "Characters of each tool argument and result embedded in the page "
            f"(default {DEFAULT_PAYLOAD_CHARS}). The full text stays in "
            "trajectories.jsonl."
        ),
    )
    visualize.add_argument(
        "--all-forms",
        action="store_true",
        help="Embed every reconstructed form instead of the first "
        f"{DEFAULT_FORM_LIMIT} per node.",
    )
    visualize.set_defaults(handler=_command_visualize_run)

    export = subparsers.add_parser(
        "export-trajectories",
        help="Export generic future tool-use training examples.",
    )
    export.add_argument("--input", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--include-incomplete", action="store_true")
    export.add_argument("--high-quality-only", action="store_true")
    export.add_argument("--max-anomaly-rate", type=float)
    export.set_defaults(handler=_command_export_trajectories)

    ui_cmd = subparsers.add_parser(
        "ui",
        help="Launch the local browser-based Cognate Reconstruction Agent UI workbench.",
    )
    ui_cmd.add_argument(
        "--runs-dir",
        type=str,
        default="./runs",
        help="Root directory scanned for reconstruction runs (default ./runs).",
    )
    ui_cmd.add_argument(
        "--run",
        action="append",
        default=[],
        help="Optional explicit run directory to attach and open (may be repeated).",
    )
    ui_cmd.add_argument(
        "--datasets-dir",
        type=str,
        default="./data/lexibank",
        help="Lazy-indexed local datasets directory (default ./data/lexibank).",
    )
    ui_cmd.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind host (default 127.0.0.1 loopback-only).",
    )
    ui_cmd.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Bind port (default 8765).",
    )
    ui_cmd.add_argument(
        "--no-browser",
        action="store_true",
        default=False,
        help="Do not automatically open the launch URL in a browser.",
    )
    ui_cmd.add_argument(
        "--dev",
        action="store_true",
        default=False,
        help="Enable development mode (OpenAPI docs at /api/docs).",
    )
    ui_cmd.set_defaults(handler=_command_ui)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
