"""Targeted regression tests for Aztecan harness fixes (Packages 3, 4 & 5):

- Package 3a: Unpriced cloud $0.00 detection vs genuine local/loopback $0.00 (`litellm_provider.py`).
- Package 3b: Cost-cap enforcement with unknown-cost reserve, checkpoint & journal reconciliation,
  Attempt #1 finalize baseline persistence, and CLI/Hierarchical `run_summary.json` usage telemetry.
- Package 4: Idempotent LiteLLM runtime quiet helper, narrowly scoped Pydantic warning filter,
  and HTTP status + structured_code enrichment in `provider_retry` summaries.
- Package 5: Resume telemetry hygiene (synthetic `tool_called` events for healed trailing calls
  without inflating `_tool_call_count`, no duplicate `session_started`, and strict missing-call
  semantics on `_heal_trailing_partial_tool_batch_calls`).
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any

import httpx
import litellm
import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent.events import JsonlEventSink
from cognate_reconstruction.agent.family_orchestrator import (
    FamilySessionOrchestrator,
    _heal_trailing_partial_tool_batch,
    _heal_trailing_partial_tool_batch_calls,
)
from cognate_reconstruction.agent.hierarchical_orchestrator import (
    HierarchicalFamilyOrchestrator,
)
from cognate_reconstruction.agent.orchestrator import (
    AgentOrchestrator,
    RunBudgetExceeded,
)
from cognate_reconstruction.agent.providers.errors import (
    ProviderError,
    ProviderFailureKind,
    ProviderFailureMetadata,
    normalized_provider_error,
)
from cognate_reconstruction.agent.providers.litellm_provider import (
    LiteLLMProvider,
    _configure_litellm_runtime_quiet,
)
from cognate_reconstruction.agent.providers.pricing import TokenPrice
from cognate_reconstruction.agent.reconstructor import AgenticNodeReconstructor
from cognate_reconstruction.agent.request_journal import (
    USAGE_RECORDED_EVENT,
    JsonlRequestJournal,
    read_request_journal,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)
from cognate_reconstruction.agent.service import ReconstructionService
from cognate_reconstruction.agent.trajectory import JsonlTrajectorySink
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import WorkspaceEvent
from cognate_reconstruction.traversal.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION_V4,
    CheckpointStore,
    FamilyCheckpoint,
)
from cognate_reconstruction.workspace import FamilyWorkspace
from tests.workbench.test_evaluation_contract import plan as eval_plan
from tests.workbench.test_recovery_and_provider import _commit_message, _node_id


def _make_wordlist(n_taxa: int = 4, n_concepts: int = 12) -> WordlistInput:
    taxa = tuple(
        TaxonSpec(taxon_id=f"L{i:02d}", origin="attested")
        for i in range(1, n_taxa + 1)
    )
    concepts = tuple(f"C{i:03d}" for i in range(1, n_concepts + 1))
    forms: list[InputForm] = []
    for cid in concepts:
        for idx, taxon in enumerate(taxa):
            segs = ("k", "a", "w", "i") if idx % 2 == 0 else ("g", "a", "w", "i")
            forms.append(
                InputForm(
                    form_id=f"F_{taxon.taxon_id}_{cid}_01",
                    taxon_id=taxon.taxon_id,
                    concept_id=cid,
                    segments=segs,
                )
            )
    return WordlistInput(
        dataset_id=f"azt_prov_test_{n_taxa}l",
        taxa=taxa,
        concept_ids=concepts,
        forms=tuple(forms),
    )


def _raw_litellm_response(
    *,
    content: str | None = "Done.",
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int | None = 1200,
    completion_tokens: int | None = 250,
    response_cost: float | None = 0.0,
    custom_llm_provider: str | None = "gemini",
    model: str = "gemini/gemini-4-helium",
) -> dict[str, Any]:
    hidden: dict[str, Any] = {}
    if response_cost is not None:
        hidden["response_cost"] = response_cost
    if custom_llm_provider is not None:
        hidden["custom_llm_provider"] = custom_llm_provider
    usage: dict[str, Any] = {}
    if prompt_tokens is not None:
        usage["prompt_tokens"] = prompt_tokens
    if completion_tokens is not None:
        usage["completion_tokens"] = completion_tokens
    if prompt_tokens is not None and completion_tokens is not None:
        usage["total_tokens"] = prompt_tokens + completion_tokens
    payload: dict[str, Any] = {
        "id": "resp-1",
        "model": model,
        "choices": [
            {
                "finish_reason": "tool_calls" if tool_calls else "stop",
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls,
                },
            }
        ],
        "_hidden_params": hidden,
    }
    if usage:
        payload["usage"] = usage
    return payload


def _litellm_gemini_429(retry_delay: str = "5s") -> litellm.RateLimitError:
    body = {
        "error": {
            "code": 429,
            "message": "quota/rate transient",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": retry_delay,
                }
            ],
        }
    }
    return litellm.RateLimitError(
        message="litellm.RateLimitError: GeminiException - " + json.dumps(body),
        model="gemini/gemini-4-helium",
        llm_provider="gemini",
        response=httpx.Response(
            status_code=429,
            request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta"),
        ),
    )


class _DeterministicClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def read(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


# ============================================================================
# Package 3a: Unpriced Cloud $0.00 Detection vs Local/Loopback $0.00
# ============================================================================


def test_cloud_zero_cost_with_nonzero_tokens_marked_unknown_with_provenance() -> None:
    """Unpriced cloud model reporting $0.00 on non-zero tokens sets cost_usd=None, keeping raw 0.0 provenance."""
    messages = [
        LLMMessage(role=MessageRole.SYSTEM, content="s"),
        LLMMessage(role=MessageRole.USER, content="u"),
    ]
    cloud_provider = LiteLLMProvider(
        "gemini/gemini-4-helium",
        completion_fn=lambda **_: _raw_litellm_response(
            prompt_tokens=1500,
            completion_tokens=300,
            response_cost=0.0,
            custom_llm_provider="gemini",
            model="gemini/gemini-4-helium",
        ),
    )
    resp = cloud_provider.complete(messages, ())
    usage = resp.metadata.usage
    assert usage is not None
    assert usage.input_tokens == 1500
    assert usage.output_tokens == 300
    assert usage.cost_usd is None
    assert usage.cost_source is None
    assert usage.provider_reported_cost_usd == 0.0

    # Explicit price table overrides the unpriced $0.00 cleanly while keeping raw provenance
    helium_price = TokenPrice.model_validate_json(
        json.dumps(
            {
                "model": "gemini/gemini-4-helium",
                "input_usd_per_million": 1.50,
                "output_usd_per_million": 7.50,
                "cached_input_usd_per_million": 0.075,
                "valid_through": "2099-12-31",
                "tier": "test",
                "source_url": "https://example.invalid/pricing",
                "read_on": "2026-12-19",
            }
        )
    )
    priced_provider = LiteLLMProvider(
        "gemini/gemini-4-helium",
        price=helium_price,
        completion_fn=lambda **_: _raw_litellm_response(
            prompt_tokens=1000,
            completion_tokens=200,
            response_cost=0.0,
            custom_llm_provider="gemini",
            model="gemini/gemini-4-helium",
        ),
    )
    priced_usage = priced_provider.complete(messages, ()).metadata.usage
    assert priced_usage is not None
    assert priced_usage.cost_source == "price_table"
    assert priced_usage.cost_usd == pytest.approx((1000 * 1.50 + 200 * 7.50) / 1e6)
    assert priced_usage.provider_reported_cost_usd == 0.0

    # Zero-token response reporting $0.00 remains genuinely $0.00
    zero_tok_provider = LiteLLMProvider(
        "gemini/gemini-4-helium",
        completion_fn=lambda **_: _raw_litellm_response(
            prompt_tokens=0,
            completion_tokens=0,
            response_cost=0.0,
            custom_llm_provider="gemini",
            model="gemini/gemini-4-helium",
        ),
    )
    zero_tok_usage = zero_tok_provider.complete(messages, ()).metadata.usage
    assert zero_tok_usage is not None
    assert zero_tok_usage.cost_usd == 0.0
    assert zero_tok_usage.cost_source == "provider_reported"


@pytest.mark.parametrize(
    "model,completion_kwargs,hidden_provider",
    [
        ("openai/gemma-4", {"api_base": "http://127.0.0.1:8888/v1"}, "openai"),
        ("openai/qwen3", {"api_base": "http://localhost:1234/v1"}, "openai"),
        ("openai/qwen3", {"api_base": "http://[::1]:8000/v1"}, "openai"),
        ("openai/qwen3", {"api_base": "http://0.0.0.0:8000/v1"}, "openai"),
        ("openai/qwen3", {"api_base": "http://mac-studio.local:1234/v1"}, "openai"),
        ("openai/qwen3", {"base_url": "http://127.0.0.1:8888/v1"}, "openai"),
        ("ollama/qwen3:32b", {}, "ollama"),
        ("ollama_chat/gemma4", {}, None),
        ("vllm/llama3", {}, None),
        ("hosted_vllm/qwen3", {}, None),
        ("lm_studio/qwen3", {}, None),
        ("llamacpp/gemma4", {}, None),
        ("sglang/qwen3", {}, None),
        ("openai/custom-local", {}, "hosted_vllm"),
        ("openai/custom-local", {}, "ollama"),
    ],
)
def test_local_loopback_and_self_hosted_routes_keep_genuine_zero_cost(
    model: str,
    completion_kwargs: dict[str, Any],
    hidden_provider: str | None,
) -> None:
    messages = [
        LLMMessage(role=MessageRole.SYSTEM, content="s"),
        LLMMessage(role=MessageRole.USER, content="u"),
    ]
    provider = LiteLLMProvider(
        model,
        completion_kwargs=completion_kwargs,
        completion_fn=lambda **_: _raw_litellm_response(
            prompt_tokens=900,
            completion_tokens=150,
            response_cost=0.0,
            custom_llm_provider=hidden_provider,
            model=model,
        ),
    )
    usage = provider.complete(messages, ()).metadata.usage
    assert usage is not None
    assert usage.cost_usd == 0.0
    assert usage.cost_source == "provider_reported"
    assert usage.provider_reported_cost_usd == 0.0


@pytest.mark.parametrize(
    "remote_base",
    [
        "https://generativelanguage.googleapis.com/v1beta",
        "http://127.0.0.1.evil.com/v1",
        "https://localhost.example.org/v1",
    ],
)
def test_remote_lookalike_hosts_do_not_bypass_cloud_zero_cost_guard(
    remote_base: str,
) -> None:
    messages = [
        LLMMessage(role=MessageRole.SYSTEM, content="s"),
        LLMMessage(role=MessageRole.USER, content="u"),
    ]
    provider = LiteLLMProvider(
        "openai/gpt-custom",
        completion_kwargs={"api_base": remote_base},
        completion_fn=lambda **_: _raw_litellm_response(
            prompt_tokens=500,
            completion_tokens=100,
            response_cost=0.0,
            custom_llm_provider="openai",
            model="openai/gpt-custom",
        ),
    )
    assert provider._is_loopback_endpoint() is False
    assert provider._is_zero_cost_local_endpoint({"custom_llm_provider": "openai"}) is False
    usage = provider.complete(messages, ()).metadata.usage
    assert usage is not None
    assert usage.cost_usd is None
    assert usage.cost_source is None
    assert usage.provider_reported_cost_usd == 0.0


# ============================================================================
# Package 3b: FamilySessionOrchestrator / Hierarchical / CLI Cost-Cap & Resume
# ============================================================================


def test_family_orchestrator_refuses_unpriced_cloud_zero_cost_and_honors_reserve() -> None:
    """Cost cap refuses after Turn 1 on unpriced cloud $0.00, and honors unknown_cost_reserve_usd."""
    wl = _make_wordlist()

    # 1. Without --unknown-cost-reserve-usd: refuses immediately after Turn 1
    calls_refused = 0

    def _cloud_zero_turn(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls_refused
        calls_refused += 1
        return _raw_litellm_response(
            content=None if calls_refused == 1 else "Done.",
            tool_calls=(
                [
                    {
                        "id": "call_t1",
                        "type": "function",
                        "function": {
                            "name": "set_board_focus",
                            "arguments": json.dumps(
                                {"rationale": "Focus on L01.", "node_ids": ["L01"]}
                            ),
                        },
                    }
                ]
                if calls_refused == 1
                else None
            ),
            prompt_tokens=1000,
            completion_tokens=200,
            response_cost=0.0,
            custom_llm_provider="gemini",
            model="gemini/gemini-4-helium",
        )

    prov_refuse = LiteLLMProvider("gemini/gemini-4-helium", completion_fn=_cloud_zero_turn)
    orch_refuse = FamilySessionOrchestrator(
        prov_refuse,
        FamilyWorkspace(wl),
        max_total_cost_usd=4.41,
        require_explicit_finalize=False,
    )
    with pytest.raises(RunBudgetExceeded, match="max_total_cost_usd") as exc_info:
        orch_refuse.run()
    assert "--price-table" in str(exc_info.value)
    assert "--unknown-cost-reserve-usd" in str(exc_info.value)
    assert calls_refused == 1
    assert orch_refuse.responses_without_cost == 1
    assert orch_refuse._turn_count == 1

    # 2. With unknown_cost_reserve_usd=0.50: 2 turns reserve $1.00 < $4.41 -> succeeds cleanly!
    calls_ok = 0

    def _cloud_zero_two_turns(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls_ok
        calls_ok += 1
        if calls_ok == 1:
            return _raw_litellm_response(
                content=None,
                tool_calls=[
                    {
                        "id": "call_r1",
                        "type": "function",
                        "function": {
                            "name": "set_board_focus",
                            "arguments": json.dumps(
                                {"rationale": "Focus on L01.", "node_ids": ["L01"]}
                            ),
                        },
                    }
                ],
                prompt_tokens=1000,
                completion_tokens=200,
                response_cost=0.0,
            )
        return _raw_litellm_response(
            content="Finished within reserve.",
            prompt_tokens=1200,
            completion_tokens=150,
            response_cost=0.0,
        )

    prov_ok = LiteLLMProvider("gemini/gemini-4-helium", completion_fn=_cloud_zero_two_turns)
    orch_ok = FamilySessionOrchestrator(
        prov_ok,
        FamilyWorkspace(wl),
        max_total_cost_usd=4.41,
        unknown_cost_reserve_usd=0.50,
        require_explicit_finalize=False,
    )
    res_ok = orch_ok.run()
    assert calls_ok == 2
    assert res_ok.total_cost_usd == 0.0
    assert res_ok.responses_without_cost == 2

    # 3. Exceeding cap via unknown_cost_reserve_usd raises RunBudgetExceeded with "max_total_cost_usd"
    calls_cap = 0

    def _cloud_zero_cap(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls_cap
        calls_cap += 1
        return _raw_litellm_response(
            content=None,
            tool_calls=[
                {
                    "id": f"call_c{calls_cap}",
                    "type": "function",
                    "function": {
                        "name": "set_board_focus",
                        "arguments": json.dumps(
                            {"rationale": "Focus on L01.", "node_ids": ["L01"]}
                        ),
                    },
                }
            ],
            prompt_tokens=800,
            completion_tokens=100,
            response_cost=0.0,
        )

    orch_cap = FamilySessionOrchestrator(
        LiteLLMProvider("gemini/gemini-4-helium", completion_fn=_cloud_zero_cap),
        FamilyWorkspace(wl),
        max_total_cost_usd=4.41,
        unknown_cost_reserve_usd=2.50,
        require_explicit_finalize=False,
    )
    with pytest.raises(RunBudgetExceeded, match="max_total_cost_usd"):
        orch_cap.run()
    # Turn 1 reserves $2.50 (< 4.41), Turn 2 reserves $5.00 (>= 4.41) -> stops after Turn 2
    assert calls_cap == 2
    assert orch_cap.responses_without_cost == 2

    # 4. Invalid unknown_cost_reserve_usd values are rejected on both orchestrators
    for bad in (0.0, -0.25, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="unknown_cost_reserve_usd"):
            FamilySessionOrchestrator(
                prov_ok, FamilyWorkspace(wl), unknown_cost_reserve_usd=bad  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="unknown_cost_reserve_usd"):
            HierarchicalFamilyOrchestrator(
                prov_ok, wl, unknown_cost_reserve_usd=bad  # type: ignore[arg-type]
            )


def test_family_orchestrator_unknown_cost_tracks_unknown_errors_and_abandoned_calls() -> None:
    """Unknown-state provider errors and abandoned exceptions increment responses_without_cost."""
    wl = _make_wordlist()
    clock = _DeterministicClock()

    # 1. Non-retryable unknown ProviderError (e.g. TimeoutError)
    class _TimeoutProv:
        model = "gemini/gemini-4-helium"

        def complete(self, messages, tools, **kwargs):
            raise TimeoutError("timed out")

    orch1 = FamilySessionOrchestrator(_TimeoutProv(), FamilyWorkspace(wl))
    with pytest.raises(ProviderError):
        orch1.run()
    assert orch1.responses_without_cost == 1

    # 2. Exhausted retryable unknown ProviderError (e.g. loopback timeout converted to CAPACITY/unknown)
    class _RetryableUnknownProv:
        model = "openai/local"

        def complete(self, messages, tools, **kwargs):
            raise ProviderError(
                "local timeout",
                metadata=ProviderFailureMetadata(
                    kind=ProviderFailureKind.CAPACITY,
                    retryable=True,
                    response_state="unknown",
                ),
            )

    orch2 = FamilySessionOrchestrator(
        _RetryableUnknownProv(),
        FamilyWorkspace(wl),
        max_retries=1,
        retry_backoff_seconds=1.0,
        sleep_fn=clock.sleep,
        clock_fn=clock.read,
    )
    with pytest.raises(ProviderError):
        orch2.run()
    assert orch2.responses_without_cost == 1

    # 3. Unexpected non-provider exception
    class _CrashProv:
        model = "gemini/gemini-4-helium"

        def complete(self, messages, tools, **kwargs):
            raise RuntimeError("boom")

    orch3 = FamilySessionOrchestrator(_CrashProv(), FamilyWorkspace(wl))
    with pytest.raises(RuntimeError, match="boom"):
        orch3.run()
    assert orch3.responses_without_cost == 1


def test_checkpoint_reconciles_responses_without_cost_and_first_finalize_baselines(
    tmp_path: Path,
) -> None:
    """Checkpoint persists & reconciles responses_without_cost and first_finalize baselines across resume."""
    wl = _make_wordlist()
    journal_path = tmp_path / "run.requests.jsonl"
    journal = JsonlRequestJournal(
        journal_path, run_id="run-azt-rec", configuration_sha256="cfg-azt"
    )
    journal.record("journal_opened", resumed=False)

    # Turn 1 completes with unknown cost (cloud $0.00 -> cost_usd=None)
    prov1 = LiteLLMProvider(
        "gemini/gemini-4-helium",
        completion_fn=lambda **_: _raw_litellm_response(
            content="Paused after turn 1.",
            prompt_tokens=600,
            completion_tokens=100,
            response_cost=0.0,
        ),
    )
    orch1 = FamilySessionOrchestrator(
        prov1,
        FamilyWorkspace(wl),
        request_journal=journal,
        require_explicit_finalize=False,
        run_id="run-azt-rec",
    )
    res1 = orch1.run()
    assert res1.responses_without_cost == 1
    orch1.session_context.first_finalize_branch_exact_rates = {"Root->L01": 0.42}
    orch1.session_context.first_finalize_branch_residual_counts = {"Root->L01": 5}

    ckpt_state = orch1.export_workspace_checkpoint_state()
    assert ckpt_state.responses_without_cost == 1
    assert ckpt_state.first_finalize_branch_exact_rates == {"Root->L01": 0.42}
    assert ckpt_state.first_finalize_branch_residual_counts == {"Root->L01": 5}

    # Persist via CheckpointStore and verify round-trip + backward-compatible legacy loading
    cp_path = tmp_path / "checkpoint.json"
    store = CheckpointStore(cp_path)
    cp = FamilyCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
        compatibility_policy="operational-retry-v1",
        run_id="run-azt-rec",
        input_sha256="in-sha",
        configuration_sha256="cfg-azt",
        normalized_tree_sha256="tree-sha",
        workspace_session=ckpt_state,
    )
    store.save(cp)
    loaded_cp = store.load()
    assert loaded_cp.workspace_session is not None
    assert loaded_cp.workspace_session.responses_without_cost == 1
    assert loaded_cp.workspace_session.first_finalize_branch_exact_rates == {"Root->L01": 0.42}
    assert loaded_cp.workspace_session.first_finalize_branch_residual_counts == {"Root->L01": 5}

    # Legacy checkpoint JSON omitting the 3 new fields still loads cleanly with defaults
    raw_cp = json.loads(cp_path.read_text(encoding="utf-8"))
    for field_name in (
        "responses_without_cost",
        "first_finalize_branch_exact_rates",
        "first_finalize_branch_residual_counts",
    ):
        raw_cp["workspace_session"].pop(field_name, None)
    legacy_path = tmp_path / "legacy_checkpoint.json"
    legacy_path.write_text(json.dumps(raw_cp), encoding="utf-8")
    legacy_loaded = CheckpointStore(legacy_path).load()
    assert legacy_loaded.workspace_session is not None
    assert legacy_loaded.workspace_session.responses_without_cost == 0
    assert legacy_loaded.workspace_session.first_finalize_branch_exact_rates == {}
    assert legacy_loaded.workspace_session.first_finalize_branch_residual_counts == {}

    # Case A: Resume before USAGE_RECORDED_EVENT marker -> Turn 1 is NOT double-counted!
    recs_pre_marker = read_request_journal(journal_path, "run-azt-rec", "cfg-azt")
    resumed_a = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        prov1,
        loaded_cp.workspace_session,
        resumed_journal_records=recs_pre_marker,
        run_id="run-azt-rec",
    )
    assert resumed_a.responses_without_cost == 1
    assert resumed_a.session_context.first_finalize_branch_exact_rates == {"Root->L01": 0.42}
    assert resumed_a.session_context.first_finalize_branch_residual_counts == {"Root->L01": 5}

    # Case B: Append USAGE_RECORDED_EVENT, then simulate crash after Turn 2 (cost_usd=None)
    # and Turn 3 (abandoned in-flight request_start without request_end)!
    journal.record(
        USAGE_RECORDED_EVENT,
        usage={"reported_cost_usd": 0.0, "responses_without_cost": 1},
    )
    journal.record("request_start", node_id="Root", trajectory_id="run-azt-rec", attempt=2)
    journal.record(
        "request_end",
        node_id="Root",
        trajectory_id="run-azt-rec",
        attempt=2,
        outcome="response",
        duration_seconds=2.5,
        cost_usd=None,
        provider_turn_index=2,
        input_tokens=700,
        output_tokens=120,
        total_tokens=820,
    )
    journal.record("request_start", node_id="Root", trajectory_id="run-azt-rec", attempt=3)

    recs_post_crash = read_request_journal(journal_path, "run-azt-rec", "cfg-azt")
    guard_calls = 0

    def _never_called(**kwargs: Any) -> dict[str, Any]:
        nonlocal guard_calls
        guard_calls += 1
        return _raw_litellm_response()

    resumed_b = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        LiteLLMProvider("gemini/gemini-4-helium", completion_fn=_never_called),
        loaded_cp.workspace_session,
        max_total_cost_usd=1.50,
        unknown_cost_reserve_usd=0.50,
        resumed_journal_records=recs_post_crash,
        run_id="run-azt-rec",
    )
    # 1 saved + 2 unrecorded unknown-cost journal requests = 3 -> 3 * $0.50 = $1.50 >= $1.50!
    assert resumed_b.responses_without_cost == 3
    with pytest.raises(RunBudgetExceeded, match="max_total_cost_usd"):
        resumed_b.run()
    assert guard_calls == 0


def test_cli_blind_workspace_and_hierarchical_usage_telemetry_and_unknown_cost_reserve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI wires --unknown-cost-reserve-usd and surfaces usage.responses_without_cost & cost_known."""
    wl = _make_wordlist(n_taxa=4, n_concepts=12)
    wl_path = tmp_path / "wl.json"
    wl_path.write_text(wl.model_dump_json(indent=2), encoding="utf-8")
    ckpt_path = tmp_path / "ckpt.json"
    out_path = tmp_path / "result.json"

    def _unpriced_cloud_complete(
        self: Any, messages: Any, tools: Any, *, tool_choice: str = "auto", **kwargs: Any
    ) -> ProviderResponse:
        return ProviderResponse(
            message=LLMMessage(role=MessageRole.ASSISTANT, content="Done."),
            metadata=ProviderResponseMetadata(
                provider_id="gemini",
                model_id="gemini/gemini-4-helium",
                finish_reason="stop",
                usage=ProviderUsage(
                    input_tokens=500,
                    output_tokens=100,
                    total_tokens=600,
                    cost_usd=None,
                    cost_source=None,
                    provider_reported_cost_usd=0.0,
                ),
            ),
        )

    monkeypatch.setattr(LiteLLMProvider, "complete", _unpriced_cloud_complete)

    # 1. Flat blind-workspace refuses on unpriced cloud response under --max-total-cost-usd
    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "infer",
                "--mode", "blind-workspace",
                "--input", str(wl_path),
                "--model", "gemini/gemini-4-helium",
                "--no-preflight",
                "--max-total-cost-usd", "4.41",
                "--checkpoint", str(ckpt_path),
                "--output", str(out_path),
                "--quiet",
            ]
        )
    assert exc_info.value.code == 2
    interrupted_summary = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert interrupted_summary["usage"]["responses_without_cost"] == 1
    assert interrupted_summary["usage"]["cost_known"] is False
    saved_cp = CheckpointStore(ckpt_path).load()
    assert saved_cp.workspace_session is not None
    assert saved_cp.workspace_session.responses_without_cost == 1

    # 2. Resuming with --unknown-cost-reserve-usd 0.50 succeeds cleanly (same configuration_sha256)
    cli.main(
        [
            "infer",
            "--mode", "blind-workspace",
            "--input", str(wl_path),
            "--model", "gemini/gemini-4-helium",
            "--no-preflight",
            "--max-total-cost-usd", "4.41",
            "--unknown-cost-reserve-usd", "0.50",
            "--resume",
            "--checkpoint", str(ckpt_path),
            "--output", str(out_path),
            "--quiet",
        ]
    )
    resumed_summary = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert resumed_summary["usage"]["responses_without_cost"] >= 2
    assert resumed_summary["usage"]["cost_known"] is False
    assert resumed_summary["usage"]["unknown_cost_reserve_usd"] == pytest.approx(0.50)

    # 3. Hierarchical CLI path forwards --unknown-cost-reserve-usd and emits usage block
    hier_dir = tmp_path / "hier"
    hier_dir.mkdir()
    wl_hier = _make_wordlist(n_taxa=6, n_concepts=12)
    wl_hier_path = hier_dir / "hier_wl.json"
    wl_hier_path.write_text(wl_hier.model_dump_json(indent=2), encoding="utf-8")
    hier_out = hier_dir / "hier_result.json"

    cli.main(
        [
            "infer",
            "--mode", "blind-workspace",
            "--input", str(wl_hier_path),
            "--model", "gemini/gemini-4-helium",
            "--no-preflight",
            "--hierarchical-threshold", "3",
            "--max-turns", "1",
            "--max-total-cost-usd", "20.0",
            "--unknown-cost-reserve-usd", "0.50",
            "--output", str(hier_out),
            "--quiet",
        ]
    )
    hier_summary = json.loads((hier_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert hier_summary["hierarchical"] is True
    assert hier_summary["usage"]["responses_without_cost"] >= 2
    assert hier_summary["usage"]["cost_known"] is False
    assert hier_summary["usage"]["unknown_cost_reserve_usd"] == pytest.approx(0.50)

    # 4. Priced run surfaces responses_without_cost == 0 and cost_known is True
    priced_dir = tmp_path / "priced"
    priced_dir.mkdir()
    priced_out = priced_dir / "result.json"

    def _priced_complete(
        self: Any, messages: Any, tools: Any, *, tool_choice: str = "auto", **kwargs: Any
    ) -> ProviderResponse:
        return ProviderResponse(
            message=LLMMessage(role=MessageRole.ASSISTANT, content="Done."),
            metadata=ProviderResponseMetadata(
                provider_id="gemini",
                model_id="gemini/gemini-4-helium",
                finish_reason="stop",
                usage=ProviderUsage(
                    input_tokens=500,
                    output_tokens=100,
                    total_tokens=600,
                    cost_usd=0.02,
                    cost_source="price_table",
                ),
            ),
        )

    monkeypatch.setattr(LiteLLMProvider, "complete", _priced_complete)
    cli.main(
        [
            "infer",
            "--mode", "blind-workspace",
            "--input", str(wl_path),
            "--model", "gemini/gemini-4-helium",
            "--no-preflight",
            "--max-turns", "4",
            "--output", str(priced_out),
            "--quiet",
        ]
    )
    priced_summary = json.loads((priced_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert priced_summary["usage"]["responses_without_cost"] == 0
    assert priced_summary["usage"]["cost_known"] is True

    # 5. Priced hierarchical CLI path surfaces responses_without_cost == 0 and cost_known is True
    priced_hier_dir = tmp_path / "priced_hier"
    priced_hier_dir.mkdir()
    priced_hier_out = priced_hier_dir / "result.json"
    cli.main(
        [
            "infer",
            "--mode", "blind-workspace",
            "--input", str(wl_hier_path),
            "--model", "gemini/gemini-4-helium",
            "--no-preflight",
            "--hierarchical-threshold", "3",
            "--max-turns", "1",
            "--output", str(priced_hier_out),
            "--quiet",
        ]
    )
    priced_hier_summary = json.loads(
        (priced_hier_dir / "run_summary.json").read_text(encoding="utf-8")
    )
    assert priced_hier_summary["hierarchical"] is True
    assert priced_hier_summary["usage"]["responses_without_cost"] == 0
    assert priced_hier_summary["usage"]["cost_known"] is True


# ============================================================================
# Package 4: LiteLLM Runtime Quiet Helper & Enriched provider_retry Summaries
# ============================================================================


def test_litellm_runtime_quiet_helper_and_scoped_warning_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_configure_litellm_runtime_quiet sets suppress_debug_info, quiets loggers, and filters narrowly."""
    monkeypatch.delenv("LITELLM_LOG", raising=False)
    orig_suppress = getattr(litellm, "suppress_debug_info", False)
    logger_names = ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy")
    orig_levels = {name: logging.getLogger(name).level for name in logger_names}

    try:
        litellm.suppress_debug_info = False
        for name in logger_names:
            logging.getLogger(name).setLevel(logging.INFO)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _configure_litellm_runtime_quiet(litellm)
            # Idempotent second invocation does not break or duplicate behavior
            _configure_litellm_runtime_quiet(litellm)

            assert litellm.suppress_debug_info is True
            for name in logger_names:
                assert logging.getLogger(name).level == logging.WARNING

            # Narrowly scoped filter: suppresses both single-line and real multi-line
            # Pydantic serializer warnings from pydantic.*
            warnings.warn_explicit(
                "PydanticSerializationUnexpectedValue(Expected `Message` - serialized value may not be as expected)",
                UserWarning,
                filename="pydantic/main.py",
                lineno=1,
                module="pydantic.main",
            )
            warnings.warn_explicit(
                "Pydantic serializer warnings:\n  PydanticSerializationUnexpectedValue(Expected 10 fields but got 7)",
                UserWarning,
                filename="pydantic/main.py",
                lineno=475,
                module="pydantic.main",
            )
            # Does NOT suppress unrelated UserWarning from pydantic.*
            warnings.warn_explicit(
                "unrelated pydantic advisory",
                UserWarning,
                filename="pydantic/main.py",
                lineno=2,
                module="pydantic.main",
            )
            # Does NOT suppress same message from non-pydantic module
            warnings.warn_explicit(
                "PydanticSerializationUnexpectedValue outside pydantic",
                UserWarning,
                filename="cognate_reconstruction/cli.py",
                lineno=3,
                module="cognate_reconstruction.cli",
            )
            # Does NOT suppress ordinary UserWarning
            warnings.warn("ordinary harness warning", UserWarning)

        messages = [str(w.message) for w in caught]
        assert not any("Expected `Message`" in m for m in messages)
        assert not any("Expected 10 fields" in m for m in messages)
        assert "unrelated pydantic advisory" in messages
        assert "PydanticSerializationUnexpectedValue outside pydantic" in messages
        assert "ordinary harness warning" in messages

        # Respect explicit LITELLM_LOG environment variable
        monkeypatch.setenv("LITELLM_LOG", "DEBUG")
        logging.getLogger("LiteLLM").setLevel(logging.DEBUG)
        _configure_litellm_runtime_quiet(litellm)
        assert logging.getLogger("LiteLLM").level == logging.DEBUG
    finally:
        litellm.suppress_debug_info = orig_suppress
        for name, level in orig_levels.items():
            logging.getLogger(name).setLevel(level)


def test_provider_retry_summary_formats_http_429_resource_exhausted_in_both_orchestrators(
    tmp_path: Path,
) -> None:
    """Both FamilySessionOrchestrator and AgentOrchestrator format HTTP 429 resource_exhausted in retry summaries."""
    err_429 = normalized_provider_error(_litellm_gemini_429(retry_delay="5s"))
    assert err_429.metadata.kind is ProviderFailureKind.UNKNOWN
    assert err_429.metadata.retryable is True
    assert err_429.metadata.http_status == 429
    assert err_429.metadata.structured_code == "resource_exhausted"

    # 1. FamilySessionOrchestrator
    clock_fam = _DeterministicClock()
    fam_events: list[WorkspaceEvent] = []
    fam_attempts = 0

    class _FamFlaky:
        model = "gemini/gemini-4-helium"

        def complete(self, messages, tools, **kwargs):
            nonlocal fam_attempts
            fam_attempts += 1
            if fam_attempts == 1:
                raise err_429
            return ProviderResponse(
                message=LLMMessage(role=MessageRole.ASSISTANT, content="Recovered."),
                metadata=ProviderResponseMetadata(
                    finish_reason="stop",
                    usage=ProviderUsage(input_tokens=100, output_tokens=20, cost_usd=0.01),
                ),
            )

    fam_orch = FamilySessionOrchestrator(
        _FamFlaky(),
        FamilyWorkspace(_make_wordlist()),
        max_retries=2,
        retry_backoff_seconds=1.0,
        sleep_fn=clock_fam.sleep,
        clock_fn=clock_fam.read,
        event_listener=fam_events.append,
        require_explicit_finalize=False,
    )
    fam_orch.run()
    fam_retry = next(ev for ev in fam_events if ev.kind == "provider_retry")
    assert "HTTP 429 resource_exhausted" in fam_retry.summary
    assert "unknown_provider_failure" in fam_retry.summary
    assert fam_retry.payload_excerpt["provider_failure"]["http_status"] == 429
    assert fam_retry.payload_excerpt["provider_failure"]["structured_code"] == "resource_exhausted"

    # 2. AgentOrchestrator (fixed-tree)
    clock_ag = _DeterministicClock()
    ag_attempts = 0

    class _AgFlaky:
        model = "gemini/gemini-4-helium"

        def complete(self, messages, tools, **kwargs):
            nonlocal ag_attempts
            node = _node_id(messages)
            ag_attempts += 1
            if ag_attempts == 1:
                raise err_429
            return ProviderResponse(
                message=_commit_message(node),
                metadata=ProviderResponseMetadata(
                    usage=ProviderUsage(input_tokens=100, output_tokens=20, cost_usd=0.01)
                ),
            )

    events_path = tmp_path / "ag_events.jsonl"
    svc = ReconstructionService(
        AgenticNodeReconstructor(
            AgentOrchestrator(
                _AgFlaky(),
                instructions="Commit.",
                max_retries=2,
                retry_backoff_seconds=1.0,
                sleep_fn=clock_ag.sleep,
                clock_fn=clock_ag.read,
                trajectory_sink=JsonlTrajectorySink(tmp_path / "traj.jsonl"),
                event_sink=JsonlEventSink(events_path),
                run_id="retry-summary-test",
                configuration_sha256="cfg",
            )
        )
    )
    svc.reconstruct_family(ingest_payload(eval_plan()))
    ag_events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ag_retry = next(ev for ev in ag_events if ev["kind"] == "provider_retry")
    assert "HTTP 429 resource_exhausted" in ag_retry["message"]
    assert "unknown_provider_failure" in ag_retry["message"]
    assert ag_retry["details"]["provider_failure"]["http_status"] == 429
    assert ag_retry["details"]["provider_failure"]["structured_code"] == "resource_exhausted"


# ============================================================================
# Package 5: Resume Telemetry Hygiene
# ============================================================================


def test_resume_crashed_tool_batch_emits_synthetic_tool_called_no_dup_start_no_count_inflation() -> None:
    """Resuming crashed trailing tool calls emits healed tool_called events, skips duplicate session_started, and preserves tool_call_count."""
    wl = _make_wordlist()
    ws = FamilyWorkspace(wl)
    base_prov = LiteLLMProvider(
        "openai/local",
        completion_kwargs={"api_base": "http://127.0.0.1:8888/v1"},
        completion_fn=lambda **_: _raw_litellm_response(content="Done.", response_cost=0.0),
    )
    base_orch = FamilySessionOrchestrator(base_prov, ws, require_explicit_finalize=False)
    base_ckpt = base_orch.export_workspace_checkpoint_state()

    calls = (
        LLMToolCall(
            call_id="call_ok_1",
            name="set_board_focus",
            arguments={"rationale": "Focus L01.", "node_ids": ["L01"]},
        ),
        LLMToolCall(
            call_id="call_crash_2",
            name="read_working_board",
            arguments={},
        ),
        LLMToolCall(
            call_id="call_crash_3",
            name="query_workspace_ledger",
            arguments={"section": "borrowings"},
        ),
    )
    asst_msg = LLMMessage(role=MessageRole.ASSISTANT, content=None, tool_calls=calls)
    tool_1 = LLMMessage(
        role=MessageRole.TOOL,
        content=json.dumps({"ok": True, "result": {"focused": ["L01"]}, "error": None}),
        tool_call_id="call_ok_1",
        name="set_board_focus",
    )
    crashed_ckpt = base_ckpt.model_copy(
        update={
            "prompt_messages": (*base_ckpt.prompt_messages, asst_msg, tool_1),
            "audit_messages": (*base_ckpt.audit_messages, asst_msg, tool_1),
            "tool_call_count": 5,
            "turn_count": 3,
            "finalized": False,
        }
    )

    events: list[WorkspaceEvent] = []
    resumed = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        base_prov,
        crashed_ckpt,
        event_listener=events.append,
        require_explicit_finalize=False,
    )

    assert resumed._resumed_from_checkpoint is True
    assert resumed._tool_call_count == 5

    # Synthetic healed tool_called events emitted strictly for the 2 missing calls
    healed_events = [ev for ev in events if ev.kind == "tool_called"]
    assert len(healed_events) == 2
    assert [ev.tool_name for ev in healed_events] == [
        "read_working_board",
        "query_workspace_ledger",
    ]
    assert healed_events[0].summary == (
        "read_working_board(call_crash_2) -> error [batch-aborted] (healed on resume)"
    )
    assert healed_events[0].payload_excerpt == {
        "tool_name": "read_working_board",
        "call_id": "call_crash_2",
        "ok": False,
        "error_code": "batch-aborted",
        "healed_on_resume": True,
    }
    assert healed_events[1].summary == (
        "query_workspace_ledger(call_crash_3) -> error [batch-aborted] (healed on resume)"
    )
    assert healed_events[1].payload_excerpt == {
        "tool_name": "query_workspace_ledger",
        "call_id": "call_crash_3",
        "ok": False,
        "error_code": "batch-aborted",
        "healed_on_resume": True,
    }

    # Running resumed session emits NO duplicate session_started and does NOT inflate tool_call_count
    res = resumed.run()
    assert resumed._resumed_from_checkpoint is False
    assert res.tool_call_count == 5
    event_kinds = [ev.kind for ev in events]
    assert event_kinds.count("session_resumed") == 1
    assert event_kinds.count("session_started") == 0


def test_heal_trailing_partial_tool_batch_calls_strictly_missing_vs_out_of_order_int() -> None:
    """Out-of-order already-answered tail returns [] from *_calls and 1 from int helper."""
    calls = (
        LLMToolCall(call_id="c1", name="read_working_board", arguments={}),
        LLMToolCall(call_id="c2", name="query_workspace_ledger", arguments={}),
    )
    asst = LLMMessage(role=MessageRole.ASSISTANT, content=None, tool_calls=calls)
    t1 = LLMMessage(role=MessageRole.TOOL, content='{"ok": true}', tool_call_id="c1", name="read_working_board")
    t2 = LLMMessage(role=MessageRole.TOOL, content='{"ok": true}', tool_call_id="c2", name="query_workspace_ledger")

    msgs_calls = [asst, t2, t1]
    healed_missing = _heal_trailing_partial_tool_batch_calls(msgs_calls)
    assert healed_missing == []
    assert [m.tool_call_id for m in msgs_calls[1:]] == ["c1", "c2"]

    msgs_int = [asst, t2, t1]
    assert _heal_trailing_partial_tool_batch(msgs_int) == 1
    assert [m.tool_call_id for m in msgs_int[1:]] == ["c1", "c2"]
    assert _heal_trailing_partial_tool_batch(msgs_int) == 0
