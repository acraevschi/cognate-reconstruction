"""Tests for Bug 1: LiteLLM Gemini JSON/RetryInfo extraction, FamilySessionOrchestrator retry/backoff,
journal accounting, compaction error propagation, and CLI / HierarchicalFamilyOrchestrator wiring.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx
import litellm
import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent.family_orchestrator import FamilySessionOrchestrator
from cognate_reconstruction.agent.hierarchical_orchestrator import (
    HierarchicalFamilyOrchestrator,
)
from cognate_reconstruction.agent.orchestrator import RunBudgetExceeded, RunCancelled
from cognate_reconstruction.agent.providers.errors import (
    ProviderError,
    ProviderFailureKind,
    ProviderFailureMetadata,
    classify_provider_error,
    normalized_provider_error,
)
from cognate_reconstruction.agent.request_journal import (
    JsonlRequestJournal,
    read_request_journal,
    reconcile_resume_usage,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    default_workspace_tool_registry,
)
from cognate_reconstruction.hitl.intervention import InterventionQueue
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import WorkspaceEvent
from cognate_reconstruction.workspace import FamilyWorkspace


class _DeterministicClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def read(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _make_wordlist(n_taxa: int = 4, n_concepts: int = 12) -> WordlistInput:
    taxa = tuple(TaxonSpec(taxon_id=f"L{i:02d}", origin="attested") for i in range(1, n_taxa + 1))
    concepts = tuple(f"C{i:03d}" for i in range(1, n_concepts + 1))
    forms: list[InputForm] = []
    for cid in concepts:
        for idx, t in enumerate(taxa):
            segs = ("p", "a", "t", "a") if idx % 2 == 0 else ("f", "a", "s", "a")
            forms.append(
                InputForm(
                    form_id=f"{t.taxon_id}:{cid}:1",
                    taxon_id=t.taxon_id,
                    concept_id=cid,
                    segments=segs,
                )
            )
    return WordlistInput(
        dataset_id=f"retry_test_{n_taxa}l",
        taxa=taxa,
        concept_ids=concepts,
        forms=tuple(forms),
    )


def _ok_response(
    content: str = "Done.",
    *,
    tool_calls: tuple[LLMToolCall, ...] = (),
    input_tokens: int = 1200,
    output_tokens: int = 120,
    cost_usd: float = 0.01,
) -> ProviderResponse:
    return ProviderResponse(
        message=LLMMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            tool_calls=tool_calls,
        ),
        metadata=ProviderResponseMetadata(
            finish_reason="stop",
            usage=ProviderUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                cost_usd=cost_usd,
            ),
        ),
    )


def _litellm_gemini_429(
    *,
    retry_delay: Any = "35s",
    as_list: bool = False,
    secret_prose: str = "SECRET_PROSE https://internal.example/key=xyz123",
    prefix: str = "litellm.RateLimitError: GeminiException - ",
) -> litellm.RateLimitError:
    payload: Any = {
        "error": {
            "code": 429,
            "message": secret_prose,
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": retry_delay,
                }
            ],
        }
    }
    if as_list:
        payload = [payload]
    msg = prefix + json.dumps(payload) + "\n"
    return litellm.RateLimitError(
        message=msg,
        model="gemini/gemini-2.5-flash",
        llm_provider="gemini",
        response=httpx.Response(
            status_code=429,
            request=httpx.Request("POST", "https://cloud.google.com/vertex-ai/"),
        ),
    )


# ---------------------------------------------------------------------------
# 1. LiteLLM Gemini JSON / RetryInfo extraction & zero-prose / timeout invariants
# ---------------------------------------------------------------------------


def test_litellm_gemini_429_extracts_resource_exhausted_and_string_retry_delay() -> None:
    err = _litellm_gemini_429(retry_delay="35s")
    assert getattr(err, "body", None) is None
    meta = classify_provider_error(err)
    assert meta.kind is ProviderFailureKind.UNKNOWN
    assert meta.retryable is True
    assert meta.http_status == 429
    assert meta.structured_code == "resource_exhausted"
    assert meta.response_state == "rejected"
    assert meta.retry_after_seconds == 35.0
    assert meta.evidence_source == "http_status"
    assert meta.exception_type == "RateLimitError"

    # Zero-prose leak invariant in both metadata and normalized ProviderError.__str__
    serialized = meta.model_dump_json()
    norm = normalized_provider_error(err)
    assert "SECRET_PROSE" not in serialized
    assert "internal.example" not in serialized
    assert "SECRET_PROSE" not in str(norm)
    assert "internal.example" not in str(norm)


def test_litellm_gemini_429_streaming_list_and_object_retry_delay() -> None:
    err = _litellm_gemini_429(
        retry_delay={"seconds": 12, "nanos": 500_000_000},
        as_list=True,
        prefix="litellm.RateLimitError: GeminiException {meta} - ",
    )
    meta = classify_provider_error(err)
    assert meta.kind is ProviderFailureKind.UNKNOWN
    assert meta.retryable is True
    assert meta.http_status == 429
    assert meta.structured_code == "resource_exhausted"
    assert meta.response_state == "rejected"
    assert meta.retry_after_seconds == pytest.approx(12.5)
    assert "SECRET_PROSE" not in meta.model_dump_json()


def test_litellm_gemini_503_and_400_embedded_json() -> None:
    err_503 = litellm.ServiceUnavailableError(
        message='litellm.ServiceUnavailableError: GeminiException - {"error": {"code": 503, "message": "secret overload prose", "status": "UNAVAILABLE"}}',
        model="gemini/gemini-2.5-flash",
        llm_provider="gemini",
        response=httpx.Response(
            status_code=503,
            request=httpx.Request("POST", "https://cloud.google.com/vertex-ai/"),
        ),
    )
    meta_503 = classify_provider_error(err_503)
    assert meta_503.kind is ProviderFailureKind.CAPACITY
    assert meta_503.structured_code == "unavailable"
    assert meta_503.retryable is True
    assert meta_503.response_state == "rejected"
    assert meta_503.evidence_source == "structured_code"
    assert "secret overload prose" not in meta_503.model_dump_json()

    err_400 = litellm.BadRequestError(
        message='litellm.BadRequestError: GeminiException - {"error": {"code": 400, "message": "secret bad req prose", "status": "INVALID_ARGUMENT"}}',
        model="gemini/gemini-2.5-flash",
        llm_provider="gemini",
        response=httpx.Response(
            status_code=400,
            request=httpx.Request("POST", "https://cloud.google.com/vertex-ai/"),
        ),
    )
    meta_400 = classify_provider_error(err_400)
    assert meta_400.kind is ProviderFailureKind.AUTH
    assert meta_400.structured_code == "invalid_argument"
    assert meta_400.retryable is False
    assert meta_400.response_state == "rejected"
    assert "secret bad req prose" not in meta_400.model_dump_json()


def test_zero_prose_invariant_on_http_and_non_http_and_litellm_timeout() -> None:
    # 1. Plain prose on HTTP 500 is never matched for structured codes or retry hints
    class _Prose500(Exception):
        status_code = 500
        message = "500 internal error: insufficient_quota rate_limit_exceeded Retry-After: 35s"

    meta_prose = classify_provider_error(_Prose500())
    assert meta_prose.kind is ProviderFailureKind.CAPACITY
    assert meta_prose.structured_code is None
    assert meta_prose.retry_after_seconds is None
    assert "insufficient_quota" not in meta_prose.model_dump_json()

    # 2. litellm.Timeout with synthetic status_code=408 AND JSON in message MUST stay non-retryable lost response
    timeout_err = litellm.Timeout(
        message='litellm.Timeout: {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "5s"}]}}',
        model="gemini/gemini-2.5-flash",
        llm_provider="gemini",
    )
    assert timeout_err.status_code == 408
    meta_timeout = classify_provider_error(timeout_err)
    assert meta_timeout.kind is ProviderFailureKind.UNKNOWN
    assert meta_timeout.retryable is False
    assert meta_timeout.response_state == "unknown"
    assert meta_timeout.http_status is None
    assert meta_timeout.structured_code is None
    assert meta_timeout.retry_after_seconds is None

    # 3. Non-HTTP errors (status is None) never invoke embedded JSON extraction
    json_str = '{"error": {"code": "rate_limit_exceeded", "status": "UNAVAILABLE"}}'
    for err in (TimeoutError(json_str), ConnectionError(json_str), RuntimeError(json_str)):
        err.message = json_str  # type: ignore[attr-defined]
        meta = classify_provider_error(err)
        assert meta.kind is ProviderFailureKind.UNKNOWN
        assert meta.retryable is False
        assert meta.response_state == "unknown"
        assert meta.structured_code is None


# ---------------------------------------------------------------------------
# 2. FamilySessionOrchestrator retry/backoff, journal metadata & reconciliation
# ---------------------------------------------------------------------------


def test_family_orchestrator_recovers_from_429_and_503_with_journal_and_events(
    tmp_path: Path,
) -> None:
    ws = FamilyWorkspace(_make_wordlist())
    clock = _DeterministicClock(start=100.0)
    events: list[WorkspaceEvent] = []
    journal_path = tmp_path / "checkpoint.requests.jsonl"
    journal = JsonlRequestJournal(
        journal_path, run_id="run-retry-ok", configuration_sha256="cfg-hash"
    )
    journal.record("journal_opened", resumed=False)

    err_429 = normalized_provider_error(_litellm_gemini_429(retry_delay="15s"))
    err_503 = normalized_provider_error(
        litellm.ServiceUnavailableError(
            message='litellm.ServiceUnavailableError: GeminiException - {"error": {"code": 503, "status": "UNAVAILABLE"}}',
            model="gemini/gemini-2.5-flash",
            llm_provider="gemini",
            response=httpx.Response(
                status_code=503,
                request=httpx.Request("POST", "https://cloud.google.com/vertex-ai/"),
            ),
        )
    )

    timeouts_seen: list[float | None] = []
    attempts = 0

    class _FlakyProvider:
        model = "gemini/gemini-2.5-flash"
        supports_timeout_override = True

        def complete(self, messages, tools, *, tool_choice="auto", timeout_override=None, **kwargs):
            nonlocal attempts
            attempts += 1
            timeouts_seen.append(timeout_override)
            clock.now += 0.5
            if attempts == 1:
                raise err_429
            if attempts == 2:
                raise err_503
            return _ok_response("Recovered cleanly.", cost_usd=0.042)

    orch = FamilySessionOrchestrator(
        _FlakyProvider(),
        ws,
        max_retries=4,
        retry_backoff_seconds=10.0,
        max_retry_seconds=300.0,
        retry_max_delay_seconds=60.0,
        sleep_fn=clock.sleep,
        clock_fn=clock.read,
        jitter_fn=lambda b: 2.0,
        event_listener=events.append,
        request_journal=journal,
        run_id="run-retry-ok",
    )
    result = orch.run()

    assert attempts == 3
    # Attempt 1: 429 with retry_after=15s vs min(60, 10+2)=12s -> delay=15s
    # Attempt 2: 503 with retry_after=None, base=20s, jitter=2s -> delay=22s
    assert sum(clock.sleeps) == pytest.approx(37.0)
    assert all(0 < s <= 0.25 for s in clock.sleeps)
    # 3 attempts * 0.5s + 37.0s backoff = 38.5s
    assert result.elapsed_seconds == pytest.approx(38.5)
    assert result.total_cost_usd == pytest.approx(0.042)
    assert len(timeouts_seen) == 3
    assert all(t is not None and t > 0 for t in timeouts_seen)
    assert timeouts_seen[0] == pytest.approx(300.0)
    assert timeouts_seen[1] == pytest.approx(300.0 - 15.5)

    retry_events = [e for e in events if e.kind == "provider_retry"]
    assert len(retry_events) == 2
    assert retry_events[0].payload_excerpt["retry_index"] == 1
    assert retry_events[0].payload_excerpt["delay_seconds"] == pytest.approx(15.0)
    assert retry_events[0].payload_excerpt["provider_failure"]["structured_code"] == "resource_exhausted"
    assert retry_events[1].payload_excerpt["retry_index"] == 2
    assert retry_events[1].payload_excerpt["delay_seconds"] == pytest.approx(22.0)
    assert retry_events[1].payload_excerpt["provider_failure"]["kind"] == "capacity_unavailability"

    # Journal records: rejected errors carry response_state="rejected", retryable=True
    records = read_request_journal(journal_path, "run-retry-ok", "cfg-hash")
    assert records is not None
    ends = [r for r in records if r["event"] == "request_end"]
    assert [e["attempt"] for e in ends] == [1, 2, 3]
    assert ends[0]["outcome"] == "error"
    assert ends[0]["response_state"] == "rejected"
    assert ends[0]["retryable"] is True
    assert ends[1]["outcome"] == "error"
    assert ends[1]["response_state"] == "rejected"
    assert ends[1]["retryable"] is True
    assert ends[2]["outcome"] == "response"
    assert ends[2]["cost_usd"] == pytest.approx(0.042)

    reconciled = reconcile_resume_usage(
        saved_usage={
            "turns": 0,
            "tool_calls": 0,
            "reported_cost_usd": 0.0,
            "responses_without_cost": 0,
            "elapsed_seconds": 0.0,
            "unrecorded_requests": 0,
        },
        trajectories=(),
        journal=records,
        journaled=True,
        checkpointed_node_ids=(),
    )
    assert reconciled.usage["responses_without_cost"] == 0
    assert reconciled.usage["reported_cost_usd"] == pytest.approx(0.042)


def test_family_orchestrator_non_retryable_400_auth_stops_immediately(
    tmp_path: Path,
) -> None:
    ws = FamilyWorkspace(_make_wordlist())
    clock = _DeterministicClock()
    journal_path = tmp_path / "checkpoint.requests.jsonl"
    journal = JsonlRequestJournal(
        journal_path, run_id="run-auth-stop", configuration_sha256="cfg-hash"
    )
    calls = 0

    class _AuthFailProvider:
        model = "gemini/gemini-2.5-flash"

        def complete(self, messages, tools, **kwargs):
            nonlocal calls
            calls += 1
            raise ProviderError(
                "bad request",
                metadata=ProviderFailureMetadata(
                    kind=ProviderFailureKind.AUTH,
                    http_status=400,
                    structured_code="invalid_argument",
                    retryable=False,
                    response_state="rejected",
                ),
            )

    orch = FamilySessionOrchestrator(
        _AuthFailProvider(),
        ws,
        max_retries=5,
        retry_backoff_seconds=5.0,
        sleep_fn=clock.sleep,
        clock_fn=clock.read,
        request_journal=journal,
        run_id="run-auth-stop",
    )
    with pytest.raises(ProviderError) as exc_info:
        orch.run()

    assert calls == 1
    assert clock.sleeps == []
    assert exc_info.value.stop_reason == "not_retryable"

    records = read_request_journal(journal_path, "run-auth-stop", "cfg-hash")
    assert records is not None
    ends = [r for r in records if r["event"] == "request_end"]
    assert len(ends) == 1
    assert ends[0]["outcome"] == "error"
    assert ends[0]["response_state"] == "rejected"
    assert ends[0]["retryable"] is False

    reconciled = reconcile_resume_usage(
        saved_usage={
            "turns": 0,
            "tool_calls": 0,
            "reported_cost_usd": 0.0,
            "responses_without_cost": 0,
            "elapsed_seconds": 0.0,
            "unrecorded_requests": 0,
        },
        trajectories=(),
        journal=records,
        journaled=True,
        checkpointed_node_ids=(),
    )
    assert reconciled.usage["responses_without_cost"] == 0


def test_family_orchestrator_retry_bounds_stop_reasons_and_cancellation(
    tmp_path: Path,
) -> None:
    # 1. Retry-After longer than remaining retry budget suspends immediately without sleeping
    ws1 = FamilyWorkspace(_make_wordlist())
    clock1 = _DeterministicClock()
    calls1 = 0

    class _LongRetryAfterProvider:
        model = "gemini/gemini-2.5-flash"

        def complete(self, messages, tools, **kwargs):
            nonlocal calls1
            calls1 += 1
            raise normalized_provider_error(_litellm_gemini_429(retry_delay="120s"))

    orch1 = FamilySessionOrchestrator(
        _LongRetryAfterProvider(),
        ws1,
        max_retries=5,
        max_retry_seconds=30.0,
        sleep_fn=clock1.sleep,
        clock_fn=clock1.read,
    )
    with pytest.raises(ProviderError) as exc1:
        orch1.run()
    assert calls1 == 1
    assert clock1.sleeps == []
    assert exc1.value.stop_reason == "retry_after_exceeds_budget"

    # 2. Stop requested mid-backoff raises RunCancelled without issuing another call
    ws2 = FamilyWorkspace(_make_wordlist())
    iq = InterventionQueue()
    clock2 = _DeterministicClock()
    calls2 = 0

    def _sleep_and_stop(sec: float) -> None:
        clock2.sleep(sec)
        if clock2.now >= 1.0:
            iq.request_stop()

    class _Always503Provider:
        model = "gemini/gemini-2.5-flash"

        def complete(self, messages, tools, **kwargs):
            nonlocal calls2
            calls2 += 1
            raise ProviderError(
                "unavailable",
                metadata=ProviderFailureMetadata(
                    kind=ProviderFailureKind.CAPACITY,
                    http_status=503,
                    retryable=True,
                    response_state="rejected",
                ),
            )

    orch2 = FamilySessionOrchestrator(
        _Always503Provider(),
        ws2,
        max_retries=4,
        retry_backoff_seconds=10.0,
        sleep_fn=_sleep_and_stop,
        clock_fn=clock2.read,
        intervention_queue=iq,
    )
    with pytest.raises(RunCancelled):
        orch2.run()
    assert calls2 == 1
    assert clock2.now == pytest.approx(1.0)

    # 3. Unexpected non-ProviderError journals outcome="abandoned" (counts as unknown cost)
    ws3 = FamilyWorkspace(_make_wordlist())
    journal_path = tmp_path / "abandoned.requests.jsonl"
    journal = JsonlRequestJournal(
        journal_path, run_id="run-abandoned", configuration_sha256="cfg-hash"
    )

    class _BoomProvider:
        model = "gemini/gemini-2.5-flash"

        def complete(self, messages, tools, **kwargs):
            raise RuntimeError("unexpected crash")

    orch3 = FamilySessionOrchestrator(
        _BoomProvider(),
        ws3,
        request_journal=journal,
        run_id="run-abandoned",
    )
    with pytest.raises(RuntimeError, match="unexpected crash"):
        orch3.run()
    records = read_request_journal(journal_path, "run-abandoned", "cfg-hash")
    assert records is not None
    ends = [r for r in records if r["event"] == "request_end"]
    assert len(ends) == 1
    assert ends[0]["outcome"] == "abandoned"
    reconciled = reconcile_resume_usage(
        saved_usage={
            "turns": 0,
            "tool_calls": 0,
            "reported_cost_usd": 0.0,
            "responses_without_cost": 0,
            "elapsed_seconds": 0.0,
            "unrecorded_requests": 0,
        },
        trajectories=(),
        journal=records,
        journaled=True,
        checkpointed_node_ids=(),
    )
    assert reconciled.usage["responses_without_cost"] == 1


def test_family_orchestrator_retry_validation_and_checkpoint_resume_forwarding() -> None:
    ws = FamilyWorkspace(_make_wordlist())

    class _DummyProvider:
        model = "test/model"

        def complete(self, messages, tools, **kwargs):
            return _ok_response()

    with pytest.raises(ValueError, match="retry controls"):
        FamilySessionOrchestrator(_DummyProvider(), ws, max_retries=-1)
    with pytest.raises(ValueError, match="retry controls"):
        FamilySessionOrchestrator(_DummyProvider(), ws, retry_backoff_seconds=math.nan)
    with pytest.raises(ValueError, match="retry controls"):
        FamilySessionOrchestrator(_DummyProvider(), ws, max_retries=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="retry time bounds"):
        FamilySessionOrchestrator(_DummyProvider(), ws, max_retry_seconds=0.0)
    with pytest.raises(ValueError, match="retry time bounds"):
        FamilySessionOrchestrator(_DummyProvider(), ws, retry_max_delay_seconds=-5.0)

    clock = _DeterministicClock(start=50.0)
    base_orch = FamilySessionOrchestrator(_DummyProvider(), ws, clock_fn=clock.read)
    cp_state = base_orch.export_workspace_checkpoint_state()

    resumed = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        _DummyProvider(),
        cp_state,
        max_retries=9,
        retry_backoff_seconds=2.5,
        max_retry_seconds=450.0,
        retry_max_delay_seconds=45.0,
        sleep_fn=clock.sleep,
        clock_fn=clock.read,
        jitter_fn=lambda _: 0.5,
    )
    assert resumed.max_retries == 9
    assert resumed.retry_backoff_seconds == 2.5
    assert resumed.max_retry_seconds == 450.0
    assert resumed.retry_max_delay_seconds == 45.0
    assert resumed.sleep_fn == clock.sleep
    assert resumed.clock_fn == clock.read


# ---------------------------------------------------------------------------
# 3. tool_choice="none" transient 429 vs refusal fallback & _run_compaction
# ---------------------------------------------------------------------------


def test_tool_choice_none_transient_429_retries_none_without_refusal_flag(
    tmp_path: Path,
) -> None:
    ws = FamilyWorkspace(_make_wordlist())
    reg = default_workspace_tool_registry()
    clock = _DeterministicClock()
    seen_choices: list[str] = []

    class _TransientPhaseAProvider:
        model = "gemini/gemini-2.5-flash"
        phase_a_none_calls = 0
        phase_a_auto_calls = 0

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            seen_choices.append(tool_choice)
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                if tool_choice == "auto":
                    self.phase_a_auto_calls += 1
                    # Stray tool call on attempt 0 escalates attempt 1 to tool_choice="none".
                    return _ok_response(
                        tool_calls=(
                            LLMToolCall(
                                call_id="stray-escalate",
                                name="read_working_board",
                                arguments={},
                            ),
                        ),
                        input_tokens=5000,
                    )
                self.phase_a_none_calls += 1
                if self.phase_a_none_calls == 1:
                    raise normalized_provider_error(_litellm_gemini_429(retry_delay="2s"))
                return _ok_response(
                    content=json.dumps(
                        {
                            "rev": ws.rev,
                            "active_hypotheses_in_flight": ["Testing hypothesis"],
                            "ruled_out_ideas": [],
                            "open_concept_puzzles": [],
                            "immediate_next_steps": ["Continue"],
                        }
                    ),
                    input_tokens=5000,
                )
            return _ok_response()

    orch = FamilySessionOrchestrator(
        _TransientPhaseAProvider(),
        ws,
        registry=reg,
        max_retries=2,
        retry_backoff_seconds=1.0,
        sleep_fn=clock.sleep,
        clock_fn=clock.read,
    )
    orch._run_compaction(reason="voluntary", definitions=reg.definitions())

    assert seen_choices == ["auto", "none", "none"]
    assert orch._tool_choice_none_refused is False
    assert sum(clock.sleeps) == pytest.approx(2.0)


def test_tool_choice_none_400_refusal_falls_back_to_auto_with_fresh_attempt(
    tmp_path: Path,
) -> None:
    ws = FamilyWorkspace(_make_wordlist())
    reg = default_workspace_tool_registry()
    journal_path = tmp_path / "refusal.requests.jsonl"
    journal = JsonlRequestJournal(
        journal_path, run_id="run-refusal", configuration_sha256="cfg-hash"
    )
    seen_choices: list[str] = []

    class _RefusalPhaseAProvider:
        model = "test/refuses-none"

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            seen_choices.append(tool_choice)
            if tool_choice == "none":
                raise ProviderError(
                    "tool_choice=none rejected",
                    metadata=ProviderFailureMetadata(
                        kind=ProviderFailureKind.AUTH,
                        http_status=400,
                        structured_code="invalid_argument",
                        retryable=False,
                        response_state="rejected",
                    ),
                )
            return _ok_response(
                content=json.dumps(
                    {
                        "rev": ws.rev,
                        "active_hypotheses_in_flight": ["Fallback ok"],
                        "ruled_out_ideas": [],
                        "open_concept_puzzles": [],
                        "immediate_next_steps": ["Proceed"],
                    }
                ),
                input_tokens=5000,
            )

    orch = FamilySessionOrchestrator(
        _RefusalPhaseAProvider(),
        ws,
        registry=reg,
        request_journal=journal,
        run_id="run-refusal",
    )
    orch._complete_provider_turn(reg.definitions(), tool_choice="none")

    assert seen_choices == ["none", "auto"]
    assert orch._tool_choice_none_refused is True
    records = read_request_journal(journal_path, "run-refusal", "cfg-hash")
    assert records is not None
    starts = [r for r in records if r["event"] == "request_start"]
    ends = [r for r in records if r["event"] == "request_end"]
    assert [s["attempt"] for s in starts] == [1, 2]
    assert [e["attempt"] for e in ends] == [1, 2]
    assert ends[0]["outcome"] == "error"
    assert ends[0]["response_state"] == "rejected"
    assert ends[1]["outcome"] == "response"


def test_run_compaction_propagates_terminal_provider_error_instead_of_swallowing() -> None:
    ws = FamilyWorkspace(_make_wordlist())
    reg = default_workspace_tool_registry()
    calls = 0

    class _Auth401Provider:
        model = "gemini/gemini-2.5-flash"

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            nonlocal calls
            calls += 1
            raise ProviderError(
                "invalid api key",
                metadata=ProviderFailureMetadata(
                    kind=ProviderFailureKind.AUTH,
                    http_status=401,
                    structured_code="invalid_api_key",
                    retryable=False,
                    response_state="rejected",
                ),
            )

    orch = FamilySessionOrchestrator(_Auth401Provider(), ws, registry=reg)
    with pytest.raises(ProviderError) as exc_info:
        orch._run_compaction(reason="voluntary", definitions=reg.definitions())

    # Must NOT fall back to "auto" and must NOT loop attempt=0 -> attempt=1 in _run_compaction!
    assert calls == 1
    assert orch._tool_choice_none_refused is False
    assert exc_info.value.metadata.http_status == 401
    assert not any(
        "Retry: invalid CompactionNotebook" in (m.content or "")
        for m in orch.messages.prompt
    )


# ---------------------------------------------------------------------------
# 4. HierarchicalFamilyOrchestrator & CLI parameter forwarding
# ---------------------------------------------------------------------------


def test_hierarchical_orchestrator_forwards_retry_controls_and_retries_stage1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A. Stage-1 LLM triage recovers from transient 429 using HierarchicalFamilyOrchestrator retry controls
    wl = _make_wordlist(n_taxa=6, n_concepts=12)
    clock = _DeterministicClock()
    stage1_calls = 0
    captured_family_inits: list[dict[str, Any]] = []
    orig_init = FamilySessionOrchestrator.__init__

    def _spy_init(self, *args, **kwargs):
        captured_family_inits.append(
            {
                "max_retries": kwargs.get("max_retries"),
                "retry_backoff_seconds": kwargs.get("retry_backoff_seconds"),
                "max_retry_seconds": kwargs.get("max_retry_seconds"),
                "retry_max_delay_seconds": kwargs.get("retry_max_delay_seconds"),
            }
        )
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(FamilySessionOrchestrator, "__init__", _spy_init)

    class _Stage1FlakyProvider:
        model = "gemini/gemini-2.5-flash"

        def complete(self, messages, tools, **kwargs):
            nonlocal stage1_calls
            tool_names = {t.name for t in tools}
            if "commit_macro_triage" in tool_names:
                stage1_calls += 1
                if stage1_calls == 1:
                    raise normalized_provider_error(_litellm_gemini_429(retry_delay="3s"))
                # Plain text lets triage_mode="auto" fall back cleanly to deterministic partition
                return _ok_response("Use deterministic partition.")
            return _ok_response("Done.")

    hier = HierarchicalFamilyOrchestrator(
        _Stage1FlakyProvider(),
        wl,
        hierarchical_threshold=3,
        triage_mode="auto",
        max_turns=2,
        max_turns_explicit=True,
        require_explicit_finalize=False,
        max_retries=5,
        retry_backoff_seconds=2.0,
        max_retry_seconds=180.0,
        retry_max_delay_seconds=30.0,
        sleep_fn=clock.sleep,
        clock_fn=clock.read,
        run_dir=tmp_path / "hier_run",
    )
    res = hier.run()

    assert res.used_hierarchy is True
    assert stage1_calls == 2
    assert sum(clock.sleeps) == pytest.approx(3.0)
    assert len(captured_family_inits) >= 2  # Stage 2 + Stage 3
    for init_kwargs in captured_family_inits:
        assert init_kwargs == {
            "max_retries": 5,
            "retry_backoff_seconds": 2.0,
            "max_retry_seconds": 180.0,
            "retry_max_delay_seconds": 30.0,
        }


def test_cli_blind_workspace_forwards_retry_flags_fresh_resume_and_hierarchical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wl = _make_wordlist(n_taxa=4, n_concepts=12)
    input_path = tmp_path / "wordlist.json"
    input_path.write_text(wl.model_dump_json(indent=2), encoding="utf-8")

    captured: list[tuple[str, dict[str, Any]]] = []
    orig_fso_init = FamilySessionOrchestrator.__init__
    orig_fso_resume = FamilySessionOrchestrator.from_workspace_checkpoint_state.__func__
    orig_hier_init = HierarchicalFamilyOrchestrator.__init__

    def _spy_fso_init(self, *args, **kwargs):
        captured.append(
            (
                "fso_init",
                {
                    "max_retries": kwargs.get("max_retries"),
                    "retry_backoff_seconds": kwargs.get("retry_backoff_seconds"),
                    "max_retry_seconds": kwargs.get("max_retry_seconds"),
                    "retry_max_delay_seconds": kwargs.get("retry_max_delay_seconds"),
                },
            )
        )
        return orig_fso_init(self, *args, **kwargs)

    @classmethod  # type: ignore[misc]
    def _spy_fso_resume(cls, *args, **kwargs):
        captured.append(
            (
                "fso_resume",
                {
                    "max_retries": kwargs.get("max_retries"),
                    "retry_backoff_seconds": kwargs.get("retry_backoff_seconds"),
                    "max_retry_seconds": kwargs.get("max_retry_seconds"),
                    "retry_max_delay_seconds": kwargs.get("retry_max_delay_seconds"),
                },
            )
        )
        return orig_fso_resume(cls, *args, **kwargs)

    def _spy_hier_init(self, *args, **kwargs):
        captured.append(
            (
                "hier_init",
                {
                    "max_retries": kwargs.get("max_retries"),
                    "retry_backoff_seconds": kwargs.get("retry_backoff_seconds"),
                    "max_retry_seconds": kwargs.get("max_retry_seconds"),
                    "retry_max_delay_seconds": kwargs.get("retry_max_delay_seconds"),
                },
            )
        )
        return orig_hier_init(self, *args, **kwargs)

    class _FastProvider:
        model = "test/cli-model"
        completion_kwargs: dict[str, Any] = {}

        def complete(self, messages, tools, **kwargs):
            return _ok_response("Done.")

    monkeypatch.setattr(FamilySessionOrchestrator, "__init__", _spy_fso_init)
    monkeypatch.setattr(
        FamilySessionOrchestrator, "from_workspace_checkpoint_state", _spy_fso_resume
    )
    monkeypatch.setattr(HierarchicalFamilyOrchestrator, "__init__", _spy_hier_init)
    monkeypatch.setattr(cli, "LiteLLMProvider", lambda *a, **k: _FastProvider())

    # 1. Fresh blind-workspace run
    out_fresh = tmp_path / "fresh" / "result.json"
    cp_path = tmp_path / "fresh" / "checkpoint.json"
    cli.main(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            str(input_path),
            "--model",
            "test/cli-model",
            "--output",
            str(out_fresh),
            "--checkpoint",
            str(cp_path),
            "--max-turns",
            "6",
            "--max-retries",
            "7",
            "--retry-backoff-seconds",
            "3.5",
            "--max-retry-seconds",
            "240",
            "--retry-max-delay-seconds",
            "45",
        ]
    )
    assert captured[-1] == (
        "fso_init",
        {
            "max_retries": 7,
            "retry_backoff_seconds": 3.5,
            "max_retry_seconds": 240.0,
            "retry_max_delay_seconds": 45.0,
        },
    )

    # 2. Resume blind-workspace run with updated operational retry settings
    captured.clear()
    cli.main(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            str(input_path),
            "--model",
            "test/cli-model",
            "--output",
            str(out_fresh),
            "--checkpoint",
            str(cp_path),
            "--resume",
            "--max-turns",
            "6",
            "--max-retries",
            "9",
            "--retry-backoff-seconds",
            "4.0",
            "--max-retry-seconds",
            "360",
            "--retry-max-delay-seconds",
            "50",
        ]
    )
    assert captured[0] == (
        "fso_resume",
        {
            "max_retries": 9,
            "retry_backoff_seconds": 4.0,
            "max_retry_seconds": 360.0,
            "retry_max_delay_seconds": 50.0,
        },
    )
    assert captured[1] == (
        "fso_init",
        {
            "max_retries": 9,
            "retry_backoff_seconds": 4.0,
            "max_retry_seconds": 360.0,
            "retry_max_delay_seconds": 50.0,
        },
    )

    # 3. Hierarchical blind-workspace run (> hierarchical_threshold)
    captured.clear()
    out_hier = tmp_path / "hier" / "result.json"
    cli.main(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            str(input_path),
            "--model",
            "test/cli-model",
            "--output",
            str(out_hier),
            "--hierarchical-threshold",
            "3",
            "--max-turns",
            "6",
            "--max-retries",
            "8",
            "--retry-backoff-seconds",
            "2.0",
            "--max-retry-seconds",
            "180",
            "--retry-max-delay-seconds",
            "25",
        ]
    )
    assert captured[0] == (
        "hier_init",
        {
            "max_retries": 8,
            "retry_backoff_seconds": 2.0,
            "max_retry_seconds": 180.0,
            "retry_max_delay_seconds": 25.0,
        },
    )
    assert all(
        kwargs
        == {
            "max_retries": 8,
            "retry_backoff_seconds": 2.0,
            "max_retry_seconds": 180.0,
            "retry_max_delay_seconds": 25.0,
        }
        for _, kwargs in captured
    )
