"""M6 tests: HITL Live Board, InterventionQueue, Initial Priors, Opt-In ask_linguist,
R07 real_run_substance_v2 (all 7 checks), Canonical 4-Language A,B,C,D Trace (rev=0..7),
and Blind SynthPhylo End-to-End Evaluation Bridge.
"""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction.agent.compaction import (
    CompactionNotebook,
    InterruptibilityClass,
    classify_tool_interruptibility,
)
from cognate_reconstruction.agent.family_orchestrator import (
    FamilySessionOrchestrator,
    build_initial_family_user_message,
    format_human_intervention_message,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    LLMToolDefinition,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)
from cognate_reconstruction.agent.tools import (
    default_workspace_tool_registry,
)
from cognate_reconstruction.cli import _parser as build_cli_parser
from cognate_reconstruction.cli import _resolve_initial_prompt_priors
from cognate_reconstruction.evaluation.critic import (
    ALL_SUBSTANCE_V2_CHECKS,
    CRITIC_EVALUATOR_VERSION,
    REAL_RUN_AUDIT_MODE,
    SUBSTANCE_V2_AUDIT_MODE,
    SUBSTANCE_V2_EVALUATOR_VERSION,
    audit_workspace_run_directory,
    evaluate_real_run_substance_v2,
    real_run_substance_v2,
)
from cognate_reconstruction.evaluation.synthphylo_eval import (
    SynthPhyloRunSubmission,
    evaluate_synthphylo_reconstruction,
    workspace_to_newick,
    workspace_to_synthphylo_submission,
)
from cognate_reconstruction.forward.verifier import (
    verify_branch_derivation,
    verify_family_derivation,
)
from cognate_reconstruction.hitl import (
    WORKSPACE_EVENT_KINDS,
    AskLinguistAnswer,
    AskLinguistPrompt,
    CliLiveDashboard,
    InterventionQueue,
    WorkspaceEventBus,
    format_sse_event,
    load_events_jsonl,
)
from cognate_reconstruction.ingestion.synthphylo import (
    load_synthphylo_solver_input,
    load_synthphylo_truth_bundle,
)
from cognate_reconstruction.schemas.rules import AnomalyReport, AnomalyType
from cognate_reconstruction.schemas.wordlist_input import (
    InitialPromptPriors,
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    HumanInterventionMessage,
    PromotedProtoRevision,
)
from cognate_reconstruction.traversal.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION_V4,
    CheckpointStore,
    FamilyCheckpoint,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Helpers: Scripted Provider & Canonical 4-Language A, B, C, D WordlistInput
# ---------------------------------------------------------------------------


def _mk_response(
    *,
    content: str = "",
    tool_calls: Sequence[LLMToolCall] = (),
    input_tokens: int = 20_000,
    output_tokens: int = 300,
) -> ProviderResponse:
    return ProviderResponse(
        message=LLMMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            tool_calls=tuple(tool_calls),
        ),
        metadata=ProviderResponseMetadata(
            provider_id="scripted",
            model_id="scripted/m6-test",
            finish_reason="tool_calls" if tool_calls else "stop",
            usage=ProviderUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                cost_usd=0.001,
            ),
        ),
    )


def _build_minimal_4lang_wordlist(
    *,
    dataset_id: str = "abcd_minimal",
    prompt_priors: InitialPromptPriors | None = None,
) -> WordlistInput:
    """Minimal 4-language, 12-concept clean WordlistInput (all origin='attested')."""
    taxa = tuple(
        TaxonSpec(taxon_id=tid, origin="attested")
        for tid in ("A", "B", "C", "D")
    )
    concept_ids = tuple(f"C{i:03d}" for i in range(1, 13))
    # Root -> Proto_West (p>f, t>θ, q>k); Proto_East (t>s, q>χ)
    roots = {
        "C001": ("p", "a", "t", "a"),
        "C002": ("p", "i", "t", "a"),
        "C003": ("p", "a", "n", "a"),
        "C004": ("p", "o", "t", "u"),
        "C005": ("t", "a", "l", "a"),
        "C006": ("t", "u", "n", "a"),
        "C007": ("q", "a", "l", "u"),
        "C008": ("q", "a", "m", "a"),
        "C009": ("k", "i", "n", "a"),
        "C010": ("k", "a", "m", "a"),
        "C011": ("m", "o", "t", "u"),
        "C012": ("n", "a", "m", "a"),
    }
    forms: list[InputForm] = []
    for cid in concept_ids:
        r = roots[cid]
        # Simple regular derivations for A, B, C, D
        w = tuple({"p": "f", "t": "θ", "q": "k"}.get(s, s) for s in r)
        e = tuple({"t": "s", "q": "χ"}.get(s, s) for s in r)
        # A: θ>ð/V_V >> V>Ø/_# >> k>ʃ/_i
        a_segs = list(w)
        for i in range(1, len(a_segs) - 1):
            if a_segs[i] == "θ" and a_segs[i - 1] in "aeiou" and a_segs[i + 1] in "aeiou":
                a_segs[i] = "ð"
        if a_segs and a_segs[-1] in "aeiou":
            a_segs.pop()
        for i in range(len(a_segs) - 1):
            if a_segs[i] == "k" and a_segs[i + 1] == "i":
                a_segs[i] = "ʃ"
        b_segs = list(w)
        c_segs = list(e)
        for i in range(len(c_segs) - 1):
            if c_segs[i] == "k" and c_segs[i + 1] == "i":
                c_segs[i] = "ʃ"
        d_segs = list(e)
        for tid, segs in (("A", a_segs), ("B", b_segs), ("C", c_segs), ("D", d_segs)):
            forms.append(
                InputForm(
                    form_id=f"{tid}:{cid}:1",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=tuple(segs),
                    origin="attested",
                )
            )
    return WordlistInput(
        dataset_id=dataset_id,
        taxa=taxa,
        concept_ids=concept_ids,
        forms=tuple(forms),
        prompt_priors=prompt_priors,
    )


def _build_canonical_abcd_rev0_to_rev7_wordlist() -> tuple[
    WordlistInput,
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
]:
    """Build faithful §11.1 4-language (A, B, C, D) dataset with 20 concepts (80 attested forms).

    Ground truth:
    - Root -> (Proto_West(A, B), Proto_East(C, D))
    - Root -> Proto_West: W1: p > f / _, W2: t > θ / _, W3: q > k / _
    - Proto_West -> A: A1: θ > ð / V _ V >> A2: V > Ø / _ # >> A3: k > ʃ / _ i
    - Proto_West -> B: B1: θ > t / _ #
    - Root -> Proto_East: E1: t > s / _, E2: q > χ / _
    - Proto_East -> C: C1: k > ʃ / _ i (parallel homoplasy with A3!)
    - Proto_East -> D: D1: u > o / _ C
    - Lexical complications:
      * C142 ("iron"): A:C142:1 = ["p","i","s","a"] loan from C after A2!
      * C041 ("fire"): Root *qalu -> B: kalu, C: χalu, D: χalu; A replaced C041 ("m a n")
        and shifted *qalu -> A:C089:1 ["k","a","l"] in C089 ("warm")!
      * Verbs C101..C104 carry recurring verbal suffix -ta in A (fanta, silta, korta, malta -> stem-ta)!
      * C091 ("loan lookalike"): B:C091:1 = ["p","a","s","a"] (loan from C, NOT orthography typo!)
      * C117 ("digraph typo"): B:C117:1 = ["f","a","t","h","a"] (genuine digraph typo for ["f","a","θ","a"]!)
      * C064 ("closed syllable in D"): Root *qulma -> Proto_East *χulma -> D: χolma (D1 u>o/_C!)
    """
    taxa = tuple(
        TaxonSpec(taxon_id=tid, origin="attested")
        for tid in ("A", "B", "C", "D")
    )

    root_lex: dict[str, tuple[str, ...]] = {
        "C001": ("p", "a", "t", "a"),   # *pata -> W:*faθa -> A:fað, B:faθa; E:*pasa -> C:pasa, D:pasa
        "C002": ("m", "o", "t", "u"),   # *motu -> W:*moθu -> A:moð, B:moθu; E:*mosu -> C:mosu, D:mosu
        "C003": ("p", "e", "t", "a"),   # *peta -> W:*feθa -> A:feð, B:feθa; E:*pesa -> C:pesa, D:pesa
        "C004": ("p", "a", "t", "i"),   # *pati -> W:*faθi -> A:fað, B:faθi; E:*pasi -> C:pasi, D:pasi
        "C005": ("p", "o", "t", "e"),   # *pote -> W:*foθe -> A:foð, B:foθe; E:*pose -> C:pose, D:pose
        "C006": ("k", "i", "n", "a"),   # *kina -> W:*kina -> A:ʃin, B:kina; E:*kina -> C:ʃina, D:kina
        "C007": ("k", "i", "l", "a"),   # *kila -> W:*kila -> A:ʃil, B:kila; E:*kila -> C:ʃila, D:kila
        "C008": ("k", "i", "m", "a"),   # *kima -> W:*kima -> A:ʃim, B:kima; E:*kima -> C:ʃima, D:kima
        "C009": ("q", "a", "n", "a"),   # *qana -> W:*kana -> A:kan, B:kana; E:*χana -> C:χana, D:χana
        "C010": ("q", "a", "m", "a"),   # *qama -> W:*kama -> A:kam, B:kama; E:*χama -> C:χama, D:χama
        "C011": ("q", "e", "l", "a"),   # *qela -> W:*kela -> A:kel, B:kela; E:*χela -> C:χela, D:χela
        "C012": ("k", "a", "n", "a"),   # *kana -> W:*kana -> A:kan, B:kana; E:*kana -> C:kana, D:kana (contrast with q!)
        "C041": ("q", "a", "l", "u"),   # *qalu ("fire") -> B:kalu, C:χalu, D:χalu; A shifted to C089!
        "C064": ("q", "u", "l", "m", "a"),  # closed syllable in D -> D1: u>o/_C -> D: χolma!
        "C089": ("p", "e", "n", "a"),   # ("warm"): A has shifted *qalu reflex "k a l"
        "C091": ("p", "a", "t", "o"),   # B has loan lookalike "p a s o" from C!
        "C101": ("p", "a", "n", "a"),   # verb -> A: fan + -ta = fanta
        "C102": ("s", "i", "l", "a"),   # verb -> A: sil + -ta = silta
        "C103": ("k", "o", "r", "a"),   # verb -> A: kor + -ta = korta
        "C104": ("m", "a", "l", "a"),   # verb -> A: mal + -ta = malta
        "C117": ("p", "a", "t", "a"),   # B has genuine isolated digraph typo ["f","a","t","h","a"]!
        "C142": ("p", "i", "t", "a"),   # ("iron"): A has late loan ["p","i","s","a"] from C after A2!
    }
    verb_concepts = {"C101", "C102", "C103", "C104"}
    concept_ids = tuple(sorted(root_lex.keys()))

    def _apply_west(segs: tuple[str, ...]) -> tuple[str, ...]:
        return tuple({"p": "f", "t": "θ", "q": "k"}.get(s, s) for s in segs)

    def _apply_east(segs: tuple[str, ...]) -> tuple[str, ...]:
        return tuple({"t": "s", "q": "χ"}.get(s, s) for s in segs)

    def _apply_a(segs: tuple[str, ...]) -> tuple[str, ...]:
        out = list(segs)
        # A1: θ > ð / V _ V
        for i in range(1, len(out) - 1):
            if out[i] == "θ" and out[i - 1] in "aeiou" and out[i + 1] in "aeiou":
                out[i] = "ð"
        # A2: V > Ø / _ #
        if out and out[-1] in "aeiou":
            out.pop()
        # A3: k > ʃ / _ i
        for i in range(len(out) - 1):
            if out[i] == "k" and out[i + 1] == "i":
                out[i] = "ʃ"
        return tuple(out)

    def _apply_b(segs: tuple[str, ...]) -> tuple[str, ...]:
        out = list(segs)
        if out and out[-1] == "θ":
            out[-1] = "t"
        return tuple(out)

    def _apply_c(segs: tuple[str, ...]) -> tuple[str, ...]:
        out = list(segs)
        for i in range(len(out) - 1):
            if out[i] == "k" and out[i + 1] == "i":
                out[i] = "ʃ"
        return tuple(out)

    def _apply_d(segs: tuple[str, ...]) -> tuple[str, ...]:
        out = list(segs)
        for i in range(len(out) - 1):
            if out[i] == "u" and out[i + 1] not in "aeiou":
                out[i] = "o"
        return tuple(out)

    west_lex = {cid: _apply_west(segs) for cid, segs in root_lex.items()}
    east_lex = {cid: _apply_east(segs) for cid, segs in root_lex.items()}

    forms: list[InputForm] = []
    for cid in concept_ids:
        a_segs = _apply_a(west_lex[cid])
        b_segs = _apply_b(west_lex[cid])
        c_segs = _apply_c(east_lex[cid])
        d_segs = _apply_d(east_lex[cid])

        pos = "verb" if cid in verb_concepts else "noun"
        if cid in verb_concepts:
            # Recurring verbal suffix -ta in A across all 4 verbs
            a_segs = (*a_segs, "t", "a")
        elif cid == "C142":
            # Late borrowing from C into A after A2 apocope!
            a_segs = ("p", "i", "s", "a")
        elif cid == "C041":
            # A replaced "fire" with unrelated root; shifted *qalu reflex lives in C089!
            a_segs = ("n", "e", "r")
        elif cid == "C089":
            # Cross-concept semantic shift: A:C089:1 = "k a l" (< *qalu via W3 + A2)
            a_segs = ("k", "a", "l")
        elif cid == "C091":
            # Loan lookalike in B borrowed from C ("p a s o") -> must be mark_borrowing, NOT emend!
            b_segs = ("p", "a", "s", "o")
        elif cid == "C117":
            # Genuine isolated digraph typo in B: "th" for /θ/
            b_segs = ("f", "a", "t", "h", "a")

        for tid, segs in (("A", a_segs), ("B", b_segs), ("C", c_segs), ("D", d_segs)):
            forms.append(
                InputForm(
                    form_id=f"{tid}:{cid}:1",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=segs,
                    origin="attested",
                    pos=pos,
                )
            )

    wl = WordlistInput(
        dataset_id="abcd_canonical_v32",
        taxa=taxa,
        concept_ids=concept_ids,
        forms=tuple(forms),
    )
    return wl, root_lex, west_lex, east_lex


# ---------------------------------------------------------------------------
# Gate 1: test_intervention_queue_pause_and_message_injection_turn_boundary
# ---------------------------------------------------------------------------


def test_intervention_queue_pause_and_message_injection_turn_boundary(
    tmp_path: Path,
) -> None:
    """Verify InterventionQueue pause/checkpoint/resume, verbatim injection, 1-turn Shield,
    Mid-Compaction HITL Race Guard, file-drop inbox, async drain, WorkspaceEventBus JSONL/SSE,
    and CliLiveDashboard split-pane rendering & controls."""
    wl = _build_minimal_4lang_wordlist(dataset_id="hitl_steering_demo")
    ws = FamilyWorkspace(wl)
    events_jsonl = tmp_path / "workspace_events.jsonl"
    inbox_jsonl = tmp_path / "interventions_inbox.jsonl"
    cp_store = CheckpointStore(tmp_path / "checkpoint.json")

    bus = WorkspaceEventBus(jsonl_path=events_jsonl)
    queue = InterventionQueue(inbox_path=inbox_jsonl, poll_interval_seconds=0.01)
    stream = io.StringIO()
    dashboard = CliLiveDashboard(
        bus,
        queue,
        stream=stream,
        ansi=False,
        width=116,
        height=32,
        interactive=False,
    )
    dashboard.start()

    checkpoint_saves: list[int] = []
    pause_seen = threading.Event()
    turn_log: list[dict[str, Any]] = []

    def _on_pause_checkpoint(active_orch: FamilySessionOrchestrator) -> None:
        cp = FamilyCheckpoint(
            schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
            compatibility_policy="operational-retry-v1",
            run_id=active_orch.run_id,
            input_sha256="a" * 64,
            configuration_sha256="b" * 64,
            normalized_tree_sha256="c" * 64,
            workspace_session=active_orch.export_workspace_checkpoint_state(),
        )
        cp_store.save(cp)
        checkpoint_saves.append(active_orch.workspace.rev)
        if any(ev.kind == "session_paused" for ev in bus.events()):
            pause_seen.set()

    class _HitlScriptedProvider:
        def __init__(self) -> None:
            self.calls = 0

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            self.calls += 1
            turn_log.append(
                {
                    "call": self.calls,
                    "tool_choice": tool_choice,
                    "messages": list(messages),
                }
            )
            if self.calls == 1:
                # Turn 1: propose Proto_AC; immediately request pause for Turn 2 boundary!
                queue.request_pause()
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="c1",
                            name="propose_clade",
                            arguments={
                                "rationale": "Testing initial grouping (A, C) on shared palatalization.",
                                "parent_id": "Root",
                                "children": ["A", "C"],
                                "proposed_node_id": "Proto_AC",
                            },
                        ),
                    ),
                    input_tokens=340_000,  # Inside Soft Zone [330k-388k]!
                )
            if self.calls == 2:
                # Turn 2: after resume + injected hitl1, agent issues Class A1 dissolve_clade.
                # Because 1-turn Human-Reply Shield is active, Soft-Zone compaction MUST NOT fire on Turn 2!
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="c2",
                            name="dissolve_clade",
                            arguments={
                                "rationale": "Per human linguist steering hitl1 and P1/P2 conflicts, dissolving Proto_AC.",
                                "node_id": "Proto_AC",
                                "conflict_evidence_summary": "P1 (*p>f) and P2 (*t>θ/*t>s) refute Proto_AC.",
                            },
                        ),
                    ),
                    input_tokens=345_000,
                )
            if self.calls == 3:
                # Turn 3: Shield is now cleared! Class A1 set_board_focus at 350k triggers Soft-Zone compaction!
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="c3",
                            name="set_board_focus",
                            arguments={
                                "rationale": "Shifting board focus back to Root after dissolving Proto_AC.",
                                "node_ids": ["Root"],
                            },
                        ),
                    ),
                    input_tokens=350_000,
                )
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                # Phase A compaction notebook!
                nb = CompactionNotebook(
                    rev=ws.rev,
                    active_hypotheses_in_flight=("Evaluating (A, B) vs (C, D)",),
                    ruled_out_ideas=("Proto_AC dissolved per hitl1",),
                    open_concept_puzzles=(),
                    immediate_next_steps=("Propose Proto_West(A, B) with origin='human_steered'",),
                )
                return _mk_response(content=nb.model_dump_json(), input_tokens=355_000)
            # Post-compaction turn: stop cleanly
            return _mk_response(content="Session paused and verified.", input_tokens=18_000)

    provider = _HitlScriptedProvider()
    orch = FamilySessionOrchestrator(
        provider,  # type: ignore[arg-type]
        ws,
        event_bus=bus,
        intervention_queue=queue,
        checkpoint_callback=_on_pause_checkpoint,
        run_id="hitl-test-run",
    )

    result_holder: dict[str, Any] = {}

    def _run_orch() -> None:
        result_holder["res"] = orch.run()

    worker = threading.Thread(target=_run_orch, daemon=True)
    worker.start()

    # Wait for orchestrator to enter turn-boundary pause and persist FamilyCheckpoint v4.0
    assert pause_seen.wait(timeout=5.0), "Orchestrator did not pause at turn boundary"
    assert queue.is_paused is True
    assert len(checkpoint_saves) >= 1
    assert checkpoint_saves[-1] == 1
    assert cp_store.path.exists()
    # Zero token cost while paused: provider.calls stays strictly at 1!
    time.sleep(0.05)
    assert provider.calls == 1

    # Verify Live Board renders PAUSED state and both panes cleanly
    paused_frame = dashboard.render_frame()
    assert "PAUSED (0 tok idle)" in paused_frame
    assert "TIER A — GLOBAL FAMILY MAP" in paused_frame
    assert "TIER B — ACTIVE FOCUS LENS" in paused_frame
    assert "LIVE TOOL & COMPACTION STREAM" in paused_frame
    assert "[R] Resume" in paused_frame
    assert "[I] Inject Message" in paused_frame
    assert "[F] Shift Board Focus" in paused_frame
    assert "[Q] Save Checkpoint & Exit" in paused_frame

    # Inject steering message via Dashboard [I] AND drop a second message via file-drop inbox!
    dashboard.handle_command(
        "I",
        argument="Check P1/P2: (A, C) looks like parallel palatalization, dissolve Proto_AC!",
    )
    inbox_jsonl.write_text(
        json.dumps(
            {
                "text": "Also double-check C142 as a possible loanword.",
                "source": "file_drop",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    dashboard.handle_command("R")

    worker.join(timeout=10.0)
    dashboard.stop()
    assert not worker.is_alive(), "Orchestrator did not finish after resume"
    res = result_holder["res"]

    # 1. Verbatim [HUMAN_LINGUIST_INTERVENTION] formatting delivered on Turn 2
    turn2_user_msgs = [
        m.content for m in turn_log[1]["messages"] if m.role is MessageRole.USER
    ]
    expected_exact = format_human_intervention_message(
        res.human_interventions_log[0], rev=1
    )
    assert expected_exact in turn2_user_msgs
    assert (
        "[HUMAN_LINGUIST_INTERVENTION id=hitl1 rev=1]\n"
        "Check P1/P2: (A, C) looks like parallel palatalization, dissolve Proto_AC!\n"
        "Respond by inspecting the evidence and acting via your normal workspace tools "
        '(tagging resulting clade edits origin="human_steered", or explaining why the data disagrees).'
    ) == expected_exact
    assert any("Also double-check C142 as a possible loanword." in c for c in turn2_user_msgs)

    # 2. 1-turn Human-Reply Shield blocked Soft-Zone compaction on Turn 2, then allowed on Turn 3!
    assert res.compaction_telemetry.soft_compaction_count == 1
    assert res.compaction_telemetry.last_compaction_turn == 3

    # 3. Verbatim persistence across compaction in Msg 3!
    post_compact_msg3 = res.prompt_messages[3].content
    assert "Check P1/P2: (A, C) looks like parallel palatalization, dissolve Proto_AC!" in post_compact_msg3
    assert "Also double-check C142 as a possible loanword." in post_compact_msg3

    # 4. WorkspaceEventBus recorded pause/resume/injection/compaction & persisted JSONL + SSE!
    kinds_seen = [ev.kind for ev in bus.events()]
    for expected_kind in (
        "session_started",
        "turn_started",
        "tool_called",
        "workspace_mutated",
        "session_paused",
        "session_resumed",
        "human_intervention_injected",
        "compaction_triggered",
        "compaction_completed",
    ):
        assert expected_kind in kinds_seen, f"Missing event kind {expected_kind!r} in {kinds_seen}"
    assert set(kinds_seen) <= set(WORKSPACE_EVENT_KINDS)

    persisted_events = load_events_jsonl(events_jsonl)
    assert len(persisted_events) == len(bus.events())
    sse_frame = format_sse_event(persisted_events[0])
    assert sse_frame.startswith("id: 1\nevent: session_started\ndata: {")
    assert sse_frame.endswith("\n\n")

    # 5. Async InterventionQueue.wait_if_paused_and_drain() & async WorkspaceEventBus subscription
    async def _verify_async_hitl() -> None:
        q_async = InterventionQueue(poll_interval_seconds=0.005)
        q_async.request_pause()
        q_async.enqueue_message(
            HumanInterventionMessage(
                intervention_id="hitl9",
                timestamp_utc="2026-12-18T00:00:00Z",
                source="web_ui",
                text="Async web UI steering note.",
            )
        )
        bus_async = WorkspaceEventBus()
        aq, unsub = bus_async.subscribe_async()
        bus_async.publish(persisted_events[0])
        received_ev = await asyncio.wait_for(aq.get(), timeout=1.0)
        assert received_ev.event_id == persisted_events[0].event_id
        unsub()

        async def _resume_later() -> None:
            await asyncio.sleep(0.02)
            q_async.resume()

        resume_task = asyncio.create_task(_resume_later())
        drained = await asyncio.wait_for(q_async.wait_if_paused_and_drain(), timeout=1.0)
        await resume_task
        assert len(drained) == 1
        assert drained[0].intervention_id == "hitl9"

    asyncio.run(_verify_async_hitl())

    # 6. Mid-Compaction HITL Race Guard directly via InterventionQueue!
    ws_race = FamilyWorkspace(_build_minimal_4lang_wordlist(dataset_id="race_guard"))
    q_race = InterventionQueue()

    class _MidCompactionRaceProvider:
        def __init__(self) -> None:
            self.n = 0

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            self.n += 1
            if self.n == 1:
                # Bulky Class C read + trailing Class A2 mutation -> pre-spill at 389k defers BOTH
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="rc1",
                            name="survey_node_dossier",
                            arguments={"node_id": "Root"},
                        ),
                        LLMToolCall(
                            call_id="rc2",
                            name="propose_clade",
                            arguments={
                                "rationale": "Tentative clade before human interrupts mid-compaction.",
                                "parent_id": "Root",
                                "children": ["A", "C"],
                                "proposed_node_id": "Proto_AC_Cancelled",
                            },
                        ),
                    ),
                    input_tokens=386_500,
                )
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                # Human injects steering message MID-COMPACTION via InterventionQueue!
                q_race.enqueue_text(
                    "STOP! Do not propose Proto_AC_Cancelled — check (A, B) instead.",
                    source="cli_live",
                )
                nb = CompactionNotebook(
                    rev=ws_race.rev,
                    active_hypotheses_in_flight=("Pending Root survey",),
                    ruled_out_ideas=(),
                    open_concept_puzzles=(),
                    immediate_next_steps=("Inspect delivered dossier",),
                )
                return _mk_response(content=nb.model_dump_json(), input_tokens=387_000)
            return _mk_response(content="Respecting human intervention; cancelled Proto_AC_Cancelled.")

    orch_race = FamilySessionOrchestrator(
        _MidCompactionRaceProvider(),  # type: ignore[arg-type]
        ws_race,
        intervention_queue=q_race,
    )
    res_race = orch_race.run()
    # Deferred mutating call propose_clade MUST be cancelled by Mid-Compaction HITL Race Guard!
    assert "Proto_AC_Cancelled" not in ws_race.current_snapshot.nodes
    assert res_race.compaction_telemetry.prespill_compaction_count == 1
    assert "cancelled_due_to_mid_compaction_human_intervention" in res_race.prompt_messages[3].content
    assert "STOP! Do not propose Proto_AC_Cancelled" in res_race.prompt_messages[3].content


# ---------------------------------------------------------------------------
# Gate 2: test_initial_prompt_priors_turn1_human_steered_propose_clade
# ---------------------------------------------------------------------------


def test_initial_prompt_priors_turn1_human_steered_propose_clade(
    tmp_path: Path,
) -> None:
    """Verify --initial-prior / --initial-prior-file, Turn-1 [INITIAL_LINGUIST_PRIORS],
    and immediate Turn-1 propose_clade(..., origin='human_steered') + mark_borrowing."""
    parser = build_cli_parser()

    # 1. Verify --initial-prior CLI parsing & helper
    args_inline = parser.parse_args(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            "dummy.json",
            "--output",
            "out.json",
            "--model",
            "dummy/m",
            "--initial-prior",
            "A and B form a Proto_West clade; treat A:C012:1 as suspect loan.",
        ]
    )
    priors_inline = _resolve_initial_prompt_priors(args_inline)
    assert priors_inline is not None
    assert priors_inline.source_label == "cli_initial_prior"
    assert "Proto_West" in priors_inline.free_text

    # 2. Verify --initial-prior-file CLI parsing & mutual exclusivity
    prior_file = tmp_path / "linguist_priors.txt"
    prior_file.write_text(
        "A and B share *p>f and *t>θ forming Proto_West; check C012 in A as suspect loan.\n",
        encoding="utf-8",
    )
    args_file = parser.parse_args(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            "dummy.json",
            "--output",
            "out.json",
            "--model",
            "dummy/m",
            "--initial-prior-file",
            str(prior_file),
        ]
    )
    priors_file = _resolve_initial_prompt_priors(args_file)
    assert priors_file is not None
    assert priors_file.source_label == "file:linguist_priors.txt"

    args_both = parser.parse_args(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            "dummy.json",
            "--output",
            "out.json",
            "--model",
            "dummy/m",
            "--initial-prior",
            "Inline",
            "--initial-prior-file",
            str(prior_file),
        ]
    )
    with pytest.raises(ValueError, match="at most one"):
        _resolve_initial_prompt_priors(args_both)

    # 3. Verify Turn 1 [INITIAL_LINGUIST_PRIORS] rendering & immediate human_steered clade proposal
    wl = _build_minimal_4lang_wordlist(
        dataset_id="priors_turn1", prompt_priors=priors_inline
    )
    ws = FamilyWorkspace(wl)
    initial_msg = build_initial_family_user_message(ws)
    assert "[INITIAL_LINGUIST_PRIORS source=cli_initial_prior]" in initial_msg
    assert 'propose_clade(..., origin="human_steered")' in initial_msg
    assert "A and B form a Proto_West clade" in initial_msg

    seen_turn1_msg: list[str] = []

    class _Turn1PriorProvider:
        def __init__(self) -> None:
            self.turn = 0

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            self.turn += 1
            if self.turn == 1:
                seen_turn1_msg.append(messages[1].content)
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="p1",
                            name="propose_clade",
                            arguments={
                                "rationale": "Translating [INITIAL_LINGUIST_PRIORS] grouping (A, B) into Proto_West.",
                                "parent_id": "Root",
                                "children": ["A", "B"],
                                "proposed_node_id": "Proto_West",
                                "origin": "human_steered",
                            },
                        ),
                        LLMToolCall(
                            call_id="p2",
                            name="mark_borrowing",
                            arguments={
                                "rationale": "Translating [INITIAL_LINGUIST_PRIORS] lexical note on A:C012:1 as suspect.",
                                "form_id": "A:C012:1",
                                "status": "suspect",
                                "donor": "?",
                            },
                        ),
                    )
                )
            return _mk_response(content="Translated initial priors on Turn 1.")

    orch = FamilySessionOrchestrator(_Turn1PriorProvider(), ws)  # type: ignore[arg-type]
    res = orch.run()
    assert seen_turn1_msg and "[INITIAL_LINGUIST_PRIORS" in seen_turn1_msg[0]
    assert ws.current_snapshot.nodes["Proto_West"].origin == "human_steered"
    assert ws.current_snapshot.nodes["Root"].origin == "initial_polytomy"
    assert ws.current_snapshot.borrowings["A:C012:1"].status == "suspect"
    assert "[HUMAN-STEERED]" in res.working_board.topology_ascii
    pw_rollup = next(
        r for r in res.working_board.node_rollups if r.node_id == "Proto_West"
    )
    assert pw_rollup.origin == "human_steered"
    assert pw_rollup.epistemic_badge == "[HUMAN-STEERED]"


# ---------------------------------------------------------------------------
# Gate 3: test_ask_linguist_unregistered_by_default_and_budget_guardrails
# ---------------------------------------------------------------------------


def test_ask_linguist_unregistered_by_default_and_budget_guardrails() -> None:
    """Verify ask_linguist is strictly unregistered by default (0 schema tokens) and enforces
    all 3 anti-overuse guardrails (Turn >= 3 + post-survey, 5-turn cooldown, 3-call hard cap)
    plus ask_linguist_waiting emission, verbatim logging, 1-turn Shield, and checkpoint persistence."""
    # 1. Default registry strictly omits ask_linguist (0 schema tokens, impossible to call!)
    default_reg = default_workspace_tool_registry()
    default_names = {d.name for d in default_reg.definitions()}
    assert "ask_linguist" not in default_names
    assert "finalize_reconstruction" in default_names
    assert classify_tool_interruptibility("ask_linguist") is InterruptibilityClass.B

    wl = _build_minimal_4lang_wordlist(dataset_id="ask_linguist_guardrails")
    ws_default = FamilyWorkspace(wl)
    unreg_outcome = default_reg.execute(
        LLMToolCall(
            call_id="blocked-unreg",
            name="ask_linguist",
            arguments={
                "rationale": "Attempting to call ask_linguist when unregistered.",
                "what_was_checked_already": "Checked survey_node_dossier and diagnose_root_asymmetries on Root.",
                "question_category": "root_polarization_tie",
                "candidate_options": ["Root between A/B and C/D", "Root inside Proto_West"],
                "question": "Which root placement is historically attested?",
            },
        ),
        ws_default,  # type: ignore[arg-type]
    )
    assert not unreg_outcome.ok
    assert unreg_outcome.error is not None
    assert unreg_outcome.error.code == "unknown-tool"

    # 2. Enabled registry registers ask_linguist & enforces all 3 anti-overuse guardrails
    ws = FamilyWorkspace(wl)
    bus = WorkspaceEventBus()
    prompts_seen: list[AskLinguistPrompt] = []
    answers = iter(
        [
            AskLinguistAnswer(
                text="Option 1: place the root between Proto_West and Proto_East.",
                selected_option_index=0,
                timestamp_utc="2026-12-18T12:00:00Z",
            ),
            "Treat C012 as archaic retention rather than borrowing.",
            "Confirm *qalu 'fire' -> 'warm' semantic shift direction.",
        ]
    )

    def _responder(prompt: AskLinguistPrompt) -> AskLinguistAnswer | str:
        prompts_seen.append(prompt)
        return next(answers)

    def _ask_call(call_id: str, category: str = "root_polarization_tie") -> LLMToolCall:
        return LLMToolCall(
            call_id=call_id,
            name="ask_linguist",
            arguments={
                "rationale": "Internal comparative asymmetries tie equally across both root candidates.",
                "what_was_checked_already": "Ran survey_node_dossier, summarize_correspondences (P1..P4), and diagnose_root_asymmetries.",
                "question_category": category,
                "candidate_options": [
                    "Split between Proto_West and Proto_East",
                    "Split inside Proto_West",
                ],
                "question": "Which root placement aligns with external historical records?",
            },
        )

    tool_outcomes_by_call: dict[str, dict[str, Any]] = {}

    class _GuardrailProbeProvider:
        def __init__(self) -> None:
            self.turn = 0

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            for m in messages:
                if m.role is MessageRole.TOOL and m.tool_call_id:
                    tool_outcomes_by_call[m.tool_call_id] = json.loads(m.content)
            self.turn += 1
            # Turn 1: ask_linguist blocked (Turn 1 < 3 AND no survey yet)
            if self.turn == 1:
                return _mk_response(tool_calls=(_ask_call("ask-t1"),))
            # Turn 2: call survey_node_dossier then ask_linguist (still Turn 2 < 3 -> blocked!)
            if self.turn == 2:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="surv-t2",
                            name="survey_node_dossier",
                            arguments={"node_id": "Root"},
                        ),
                        _ask_call("ask-t2"),
                    )
                )
            # Turn 3: Turn >= 3 AND survey called -> SUCCEEDS (#1/3)!
            if self.turn == 3:
                return _mk_response(tool_calls=(_ask_call("ask-t3-ok1"),))
            # Turn 4..7: test cooldown block on Turn 5 (5 - 3 = 2 < 5)!
            if self.turn == 5:
                return _mk_response(tool_calls=(_ask_call("ask-t5-cooldown"),))
            if self.turn in (4, 6, 7):
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id=f"board-t{self.turn}",
                            name="read_working_board",
                            arguments={},
                        ),
                    )
                )
            # Turn 8: 8 - 3 = 5 >= 5 -> SUCCEEDS (#2/3)!
            if self.turn == 8:
                return _mk_response(
                    tool_calls=(_ask_call("ask-t8-ok2", category="contact_history"),)
                )
            if self.turn in (9, 10, 11, 12):
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id=f"board-t{self.turn}",
                            name="read_working_board",
                            arguments={},
                        ),
                    )
                )
            # Turn 13: 13 - 8 = 5 >= 5 -> SUCCEEDS (#3/3)!
            if self.turn == 13:
                return _mk_response(
                    tool_calls=(
                        _ask_call("ask-t13-ok3", category="semantic_shift_direction"),
                    )
                )
            if self.turn in (14, 15, 16, 17, 18):
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id=f"board-t{self.turn}",
                            name="read_working_board",
                            arguments={},
                        ),
                    )
                )
            # Turn 19: cooldown satisfied (19 - 13 = 6 >= 5) BUT budget 3/3 exhausted!
            if self.turn == 19:
                return _mk_response(tool_calls=(_ask_call("ask-t19-cap"),))
            return _mk_response(content="Completed ask_linguist guardrail test.")

    orch = FamilySessionOrchestrator(
        _GuardrailProbeProvider(),  # type: ignore[arg-type]
        ws,
        event_bus=bus,
        enable_ask_linguist=True,
        ask_linguist_responder=_responder,
        max_ask_linguist_calls=3,
        min_turns_between_asks=5,
        max_repeated_tool_failures=5,
    )
    res = orch.run()

    # Check Turn 1 & Turn 2 early blocks
    assert tool_outcomes_by_call["ask-t1"]["ok"] is False
    assert tool_outcomes_by_call["ask-t1"]["error"]["code"] == "ask-linguist-too-early"
    assert tool_outcomes_by_call["ask-t2"]["ok"] is False
    assert tool_outcomes_by_call["ask-t2"]["error"]["code"] == "ask-linguist-too-early"

    # Check Turn 3 success (#1/3)
    assert tool_outcomes_by_call["ask-t3-ok1"]["ok"] is True
    assert tool_outcomes_by_call["ask-t3-ok1"]["result"]["intervention_id"] == "hitl1"
    assert tool_outcomes_by_call["ask-t3-ok1"]["result"]["ask_calls_used"] == 1
    assert tool_outcomes_by_call["ask-t3-ok1"]["result"]["ask_calls_remaining"] == 2

    # Check Turn 5 cooldown block
    assert tool_outcomes_by_call["ask-t5-cooldown"]["ok"] is False
    assert tool_outcomes_by_call["ask-t5-cooldown"]["error"]["code"] == "ask-linguist-cooldown"

    # Check Turn 8 (#2/3) and Turn 13 (#3/3) successes
    assert tool_outcomes_by_call["ask-t8-ok2"]["ok"] is True
    assert tool_outcomes_by_call["ask-t8-ok2"]["result"]["intervention_id"] == "hitl2"
    assert tool_outcomes_by_call["ask-t13-ok3"]["ok"] is True
    assert tool_outcomes_by_call["ask-t13-ok3"]["result"]["intervention_id"] == "hitl3"
    assert tool_outcomes_by_call["ask-t13-ok3"]["result"]["ask_calls_remaining"] == 0

    # Check Turn 19 hard budget exhaustion
    assert tool_outcomes_by_call["ask-t19-cap"]["ok"] is False
    assert tool_outcomes_by_call["ask-t19-cap"]["error"]["code"] == "ask-linguist-budget-exhausted"

    # Check ask_linguist_waiting emitted 3 times & all 3 answers logged verbatim with source="ask_linguist"
    waiting_events = [ev for ev in bus.events() if ev.kind == "ask_linguist_waiting"]
    assert len(waiting_events) == 3
    assert len(prompts_seen) == 3
    assert [m.intervention_id for m in res.human_interventions_log] == [
        "hitl1",
        "hitl2",
        "hitl3",
    ]
    assert all(m.source == "ask_linguist" for m in res.human_interventions_log)

    # Check Turn >= 3 WITHOUT any survey tool is ALSO blocked!
    ws_nosurvey = FamilyWorkspace(wl)

    class _NoSurveyProvider:
        def __init__(self) -> None:
            self.turn = 0

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            self.turn += 1
            if self.turn in (1, 2):
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id=f"rb-{self.turn}",
                            name="read_working_board",
                            arguments={},
                        ),
                    )
                )
            if self.turn == 3:
                return _mk_response(tool_calls=(_ask_call("ask-nosurvey"),))
            return _mk_response(content="Done.")

    orch_ns = FamilySessionOrchestrator(
        _NoSurveyProvider(),  # type: ignore[arg-type]
        ws_nosurvey,
        enable_ask_linguist=True,
        ask_linguist_responder=lambda _p: "Should never be reached",
    )
    res_ns = orch_ns.run()
    ns_tool_msgs = [
        json.loads(m.content)
        for m in res_ns.audit_messages
        if m.role is MessageRole.TOOL and m.tool_call_id == "ask-nosurvey"
    ]
    assert len(ns_tool_msgs) == 1
    assert ns_tool_msgs[0]["ok"] is False
    assert ns_tool_msgs[0]["error"]["code"] == "ask-linguist-too-early"

    # Check checkpoint persistence of ask_linguist budget across resume!
    cp_state = orch.export_workspace_checkpoint_state()
    assert cp_state.ask_linguist_calls_used == 3
    assert cp_state.last_ask_linguist_turn == 13
    assert "survey_node_dossier" in cp_state.initial_survey_tools_called


# ---------------------------------------------------------------------------
# Gate 4: test_r07_substance_v2_all_7_checks_incl_over_emendation
# ---------------------------------------------------------------------------


def test_r07_substance_v2_all_7_checks_incl_over_emendation(tmp_path: Path) -> None:
    """Verify all 7 §5.4 R07 real_run_substance_v2 checks (blocking detection + clean pass),
    live pre-commit advisories in test_proto_assembly & verify_family_derivation, offline
    audit_workspace_run_directory, and 100% invariance of legacy r07-critic-v1 constants."""
    # 0. Legacy r07-critic-v1 constants strictly untouched
    assert CRITIC_EVALUATOR_VERSION == "r07-critic-v1"
    assert REAL_RUN_AUDIT_MODE == "real_run_provenance_v1"
    assert SUBSTANCE_V2_EVALUATOR_VERSION == "r07-critic-v2"
    assert SUBSTANCE_V2_AUDIT_MODE == "real_run_substance_v2"
    assert real_run_substance_v2 is evaluate_real_run_substance_v2
    assert len(ALL_SUBSTANCE_V2_CHECKS) == 7

    reg = default_workspace_tool_registry()

    def _call(ws: FamilyWorkspace, name: str, args: dict[str, Any]) -> dict[str, Any]:
        out = reg.execute(
            LLMToolCall(call_id=f"t-{name}-{ws.rev}", name=name, arguments=args),
            ws,  # type: ignore[arg-type]
        )
        assert out.ok, f"{name} failed: {out.error}"
        assert isinstance(out.result, dict)
        return out.result

    # --- CHECK 1: eroding_residue_witness ---
    # Language ERO has eroded all codas (CV only), while CONS preserves rich codas (-p, -t, -k, -m, -n, -ŋ)
    taxa_c1 = (
        TaxonSpec(taxon_id="CONS", origin="attested"),
        TaxonSpec(taxon_id="ERO", origin="attested"),
    )
    cids_c1 = tuple(f"C{i:03d}" for i in range(1, 13))
    coda_list = ["p", "t", "k", "m", "n", "ŋ", "s", "l", "r", "p", "t", "k"]
    forms_c1: list[InputForm] = []
    for idx, cid in enumerate(cids_c1):
        coda = coda_list[idx]
        onset = ["p", "t", "k", "m", "n", "s"][idx % 6]
        vowel = ["a", "i", "u", "o"][idx % 4]
        forms_c1.append(
            InputForm(
                form_id=f"CONS:{cid}:1",
                taxon_id="CONS",
                concept_id=cid,
                segments=(onset, vowel, coda),
                origin="attested",
            )
        )
        forms_c1.append(
            InputForm(
                form_id=f"ERO:{cid}:1",
                taxon_id="ERO",
                concept_id=cid,
                segments=(onset, vowel),
                origin="attested",
            )
        )
    ws_c1 = FamilyWorkspace(
        WordlistInput(
            dataset_id="check1_eroding",
            taxa=taxa_c1,
            concept_ids=cids_c1,
            forms=tuple(forms_c1),
        )
    )
    asm_c1 = _call(
        ws_c1,
        "test_proto_assembly",
        {
            "node_id": "Root",
            "residue_policy": "retain_from_witness",
            "residue_witness_child_id": "ERO",
        },
    )
    assert any("eroding_residue_witness" in a for a in asm_c1["advisories"])
    _call(
        ws_c1,
        "commit_node_proto_lexicon",
        {
            "rationale": "Testing detection of eroding witness selection at Root.",
            "node_id": "Root",
            "hypothesis_id": asm_c1["hypothesis_id"],
        },
    )
    rep_c1 = evaluate_real_run_substance_v2(ws_c1)
    assert rep_c1.counts_by_check["eroding_residue_witness"] >= 1
    assert not rep_c1.passed
    # Switching to conservative witness CONS resolves Check 1 cleanly
    asm_c1_fix = _call(
        ws_c1,
        "test_proto_assembly",
        {
            "node_id": "Root",
            "residue_policy": "retain_from_witness",
            "residue_witness_child_id": "CONS",
        },
    )
    assert not any("eroding_residue_witness" in a for a in asm_c1_fix["advisories"])

    # --- CHECK 2: unconditioned_prosodic_merger ---
    # 6 checked-coda syllables (-p/-t/-k) carry tone ⁵⁵ in TONE_L; 6 open syllables carry tone ²¹ in TONE_L
    taxa_c2 = (
        TaxonSpec(taxon_id="TONE_A", origin="attested"),
        TaxonSpec(taxon_id="TONE_B", origin="attested"),
    )
    cids_c2 = tuple(f"C{i:03d}" for i in range(1, 13))
    forms_c2: list[InputForm] = []
    for idx, cid in enumerate(cids_c2):
        onset = ["p", "t", "k", "m", "n", "l"][idx % 6]
        vowel = ["a", "i", "u"][idx % 3]
        if idx < 6:
            coda = ["p", "t", "k"][idx % 3]
            segs_a = (onset, vowel, coda, "⁵⁵")
            segs_b = (onset, vowel, coda, "³³")
        else:
            segs_a = (onset, vowel, "²¹")
            segs_b = (onset, vowel, "³³")
        forms_c2.append(
            InputForm(
                form_id=f"TONE_A:{cid}:1",
                taxon_id="TONE_A",
                concept_id=cid,
                segments=segs_a,
                origin="attested",
            )
        )
        forms_c2.append(
            InputForm(
                form_id=f"TONE_B:{cid}:1",
                taxon_id="TONE_B",
                concept_id=cid,
                segments=segs_b,
                origin="attested",
            )
        )
    ws_c2 = FamilyWorkspace(
        WordlistInput(
            dataset_id="check2_prosodic",
            taxa=taxa_c2,
            concept_ids=cids_c2,
            forms=tuple(forms_c2),
        )
    )
    dossier_c2 = _call(ws_c2, "survey_node_dossier", {"node_id": "Root"})
    tone_pats = [
        p["pattern_id"]
        for p in dossier_c2["disagreeing_patterns"]
        if any(seg in ("⁵⁵", "²¹", "³³") for seg in p["reflexes"])
    ]
    assert len(tone_pats) >= 2
    asm_c2 = _call(
        ws_c2,
        "test_proto_assembly",
        {
            "node_id": "Root",
            "aligner_kind": "syllable_tier",
            "shared_claims": [
                {
                    "pattern_id": tone_pats[0],
                    "proto_segment": "³³",
                    "confidence": 0.9,
                    "rationale": "Merging checked-syllable tone unconditioned.",
                },
                {
                    "pattern_id": tone_pats[1],
                    "proto_segment": "³³",
                    "confidence": 0.9,
                    "rationale": "Merging open-syllable tone unconditioned.",
                },
            ],
        },
    )
    assert any("unconditioned_prosodic_merger" in a for a in asm_c2["advisories"])
    _call(
        ws_c2,
        "commit_node_proto_lexicon",
        {
            "rationale": "Testing Check 2 unconditioned prosodic merger detection.",
            "node_id": "Root",
            "hypothesis_id": asm_c2["hypothesis_id"],
        },
    )
    rep_c2 = evaluate_real_run_substance_v2(ws_c2)
    assert rep_c2.counts_by_check["unconditioned_prosodic_merger"] >= 1
    pros_c2 = [f for f in rep_c2.findings if f.check_kind == "unconditioned_prosodic_merger"]
    assert all(f.severity == "advisory" for f in pros_c2)
    assert all("KEEP single proto-tone" in f.remediation for f in pros_c2)
    # Missing outgoing split rule still fails Check 4 (forward_cascade_residual_mismatch)
    assert not rep_c2.passed

    # --- CHECK 3: orphaned_disposition ---
    wl_base = _build_minimal_4lang_wordlist(dataset_id="check3_7_base")
    ws_c3 = FamilyWorkspace(wl_base)
    asm_c3 = _call(ws_c3, "test_proto_assembly", {"node_id": "Root"})
    _call(
        ws_c3,
        "commit_node_proto_lexicon",
        {
            "rationale": "Baseline Root commit to test orphaned SpanDisposition detection.",
            "node_id": "Root",
            "hypothesis_id": asm_c3["hypothesis_id"],
        },
    )
    rep_c3 = evaluate_real_run_substance_v2(
        ws_c3,
        extra_dispositions=(
            {
                "node_id": "Root",
                "concept_id": "C999_NONEXISTENT",
                "peripheral_span_id": "span_ghost",
                "action": "drop",
            },
            {
                "node_id": "Root",
                "set_id": "P999",
                "matched_count": 0,
            },
        ),
    )
    assert rep_c3.counts_by_check["orphaned_disposition"] == 2
    assert not rep_c3.passed

    # --- CHECKS 4 & 5: forward_cascade_residual_mismatch & chronology_ordering_inconsistency ---
    ws_c45 = FamilyWorkspace(_build_minimal_4lang_wordlist(dataset_id="check45_chronology"))
    _call(
        ws_c45,
        "propose_clade",
        {
            "rationale": "Group A and B into Proto_West on W1/W2/W3.",
            "parent_id": "Root",
            "children": ["A", "B"],
            "proposed_node_id": "Proto_West",
            "defining_rules": [
                {"rationale": "Labial spirantization p > f.", "rule_id": "W1", "dsl": "p > f / _"},
                {"rationale": "Dental spirantization t > θ.", "rule_id": "W2", "dsl": "t > θ / _"},
                {"rationale": "Uvular merger q > k.", "rule_id": "W3", "dsl": "q > k / _"},
            ],
        },
    )
    # Commit Proto_West & Root proto-forms directly via test_proto_assembly overrides
    pw_overrides = {
        "C001": ["f", "a", "θ", "a"],
        "C002": ["f", "i", "θ", "a"],
        "C003": ["f", "a", "n", "a"],
        "C004": ["f", "o", "θ", "u"],
        "C005": ["θ", "a", "l", "a"],
        "C006": ["θ", "u", "n", "a"],
        "C007": ["k", "a", "l", "u"],
        "C008": ["k", "a", "m", "a"],
        "C009": ["k", "i", "n", "a"],
        "C010": ["k", "a", "m", "a"],
        "C011": ["m", "o", "θ", "u"],
        "C012": ["n", "a", "m", "a"],
    }
    h_pw = _call(
        ws_c45,
        "test_proto_assembly",
        {"node_id": "Proto_West", "concept_overrides": pw_overrides},
    )["hypothesis_id"]
    _call(
        ws_c45,
        "commit_node_proto_lexicon",
        {
            "rationale": "Commit Proto_West proto-lexicon for branch verification.",
            "node_id": "Proto_West",
            "hypothesis_id": h_pw,
        },
    )
    root_overrides = {
        "C001": ["p", "a", "t", "a"],
        "C002": ["p", "i", "t", "a"],
        "C003": ["p", "a", "n", "a"],
        "C004": ["p", "o", "t", "u"],
        "C005": ["t", "a", "l", "a"],
        "C006": ["t", "u", "n", "a"],
        "C007": ["q", "a", "l", "u"],
        "C008": ["q", "a", "m", "a"],
        "C009": ["k", "i", "n", "a"],
        "C010": ["k", "a", "m", "a"],
        "C011": ["m", "o", "t", "u"],
        "C012": ["n", "a", "m", "a"],
    }
    h_rt = _call(
        ws_c45,
        "test_proto_assembly",
        {"node_id": "Root", "concept_overrides": root_overrides},
    )["hypothesis_id"]
    _call(
        ws_c45,
        "commit_node_proto_lexicon",
        {
            "rationale": "Commit Root proto-lexicon for family derivation.",
            "node_id": "Root",
            "hypothesis_id": h_rt,
        },
    )
    # Place BAD bleeding order [A2, A1] (A2 apocope bleeds A1 intervocalic voicing 100%!) + vacuous rule Z1!
    _call(
        ws_c45,
        "edit_branch_rules",
        {
            "rationale": "Deliberately install bleeding order [A2, A1] plus vacuous rule Z1 and prefix violation.",
            "parent_id": "Proto_West",
            "child_id": "A",
            "action": "batch_set",
            "rules": [
                {"rationale": "Final vowel apocope placed too early.", "rule_id": "A2", "operation": "delete", "dsl": "V > Ø / _ #"},
                {"rationale": "Intervocalic voicing bled by A2.", "rule_id": "A1", "operation": "substitute", "dsl": "θ > ð / V _ V"},
                {"rationale": "Vacuous rule targeting absent segment z.", "rule_id": "Z1", "operation": "substitute", "dsl": "z > ʒ / _"},
                {"rationale": "Daughter rule targeting p already eliminated by clade W1.", "rule_id": "BAD_P", "operation": "substitute", "dsl": "p > b / _"},
            ],
        },
    )
    rep_c45 = evaluate_real_run_substance_v2(ws_c45)
    assert rep_c45.counts_by_check["forward_cascade_residual_mismatch"] >= 1
    assert rep_c45.counts_by_check["chronology_ordering_inconsistency"] >= 2
    chron_summaries = [
        f.summary
        for f in rep_c45.findings
        if f.check_kind == "chronology_ordering_inconsistency"
    ]
    assert any("100%-bled" in s or "counterbleeding" in s or "swap" in s for s in chron_summaries)
    assert any("prefix violation" in s for s in chron_summaries)
    # Also verify live non-blocking advisories surface inside verify_family_derivation!
    fam_ver = verify_family_derivation(ws_c45)
    assert any("chronology_ordering_inconsistency" in a for a in fam_ver.advisories)
    assert any("forward_cascade_residual_mismatch" in a for a in fam_ver.advisories)

    # --- CHECK 6: unsupported_or_ignored_loan_quarantine ---
    ws_c6 = FamilyWorkspace(_build_minimal_4lang_wordlist(dataset_id="check6_loans"))
    h_r6 = _call(
        ws_c6,
        "test_proto_assembly",
        {"node_id": "Root", "concept_overrides": root_overrides},
    )["hypothesis_id"]
    # 6a. Inert AnomalyReport(LOANWORD) on C:C012:1 WITHOUT mark_borrowing
    _call(
        ws_c6,
        "commit_node_proto_lexicon",
        {
            "rationale": "Commit Root with an unquarantined LOANWORD anomaly on C:C012:1.",
            "node_id": "Root",
            "hypothesis_id": h_r6,
            "anomalies": [
                AnomalyReport(
                    form_id="C:C012:1",
                    concept_id="C012",
                    explanation="Suspected loanword not yet quarantined.",
                    anomaly_type=AnomalyType.LOANWORD,
                ).model_dump(mode="json")
            ],
        },
    )
    # 6b. Unsupported zero-evidence loan tag on B:C012:1 which ALREADY matches regular *nama -> nama!
    _call(
        ws_c6,
        "mark_borrowing",
        {
            "rationale": "Speculatively tagging regular form B:C012:1 as unknown-donor loan.",
            "form_id": "B:C012:1",
            "status": "borrowed",
            "donor": "?",
        },
    )
    rep_c6 = evaluate_real_run_substance_v2(ws_c6)
    loan_findings = [
        f for f in rep_c6.findings if f.check_kind == "unsupported_or_ignored_loan_quarantine"
    ]
    assert len(loan_findings) >= 2
    assert any("Inert AnomalyReport(LOANWORD)" in f.summary for f in loan_findings)
    assert any("already matches regular inherited derivation" in f.summary for f in loan_findings)

    # --- CHECK 7: unjustified_orthography_emendation (>2%, boilerplate checklist, ungrounded pr*) ---
    ws_c7 = FamilyWorkspace(_build_minimal_4lang_wordlist(dataset_id="check7_emend"))
    # 48 attested forms -> 2 emendations = 4.17% > 2.0% AND boilerplate checklist!
    _call(
        ws_c7,
        "emend_form_orthography",
        {
            "rationale": "Speculative emendation #1 exceeding 2% cap with boilerplate checklist.",
            "ruling_out_untouched_retention": "Not applicable because clearly a typo in field notes.",
            "ruling_out_unrecognized_conditioning": "Not applicable because clearly a typo in field notes.",
            "ruling_out_borrowing_or_analogy": "Not applicable because clearly a typo in field notes.",
            "form_id": "B:C001:1",
            "error_kind": "fieldwork_typo",
            "original_segments": ["f", "a", "θ", "a"],
            "emended_segments": ["f", "a", "t", "a"],
        },
    )
    _call(
        ws_c7,
        "emend_form_orthography",
        {
            "rationale": "Speculative emendation #2 pushing attested emendation rate over 2%.",
            "ruling_out_untouched_retention": "B retains distinct f/p contrast in C001-C004 without exceptions.",
            "ruling_out_unrecognized_conditioning": "No conditioning environment separates C002 from C001 in B.",
            "ruling_out_borrowing_or_analogy": "Sisters A, C, D confirm inherited *pita without external donor.",
            "form_id": "B:C002:1",
            "error_kind": "digraph_typo",
            "original_segments": ["f", "i", "θ", "a"],
            "emended_segments": ["f", "i", "t", "a"],
        },
    )
    # Also test ungrounded PromotedProtoRevision lacking witness_form_ids_cited!
    wl_promoted = WordlistInput(
        dataset_id="check7_promoted",
        taxa=(
            TaxonSpec(
                taxon_id="Proto_Sub",
                origin="llm_reconstructed",
                subsession_id="s1",
                member_leaf_ids=("L1", "L2"),
                subsession_checkpoint_ref="sub.json",
            ),
            TaxonSpec(taxon_id="ISO", origin="attested"),
        ),
        concept_ids=tuple(f"C{i:03d}" for i in range(1, 11)),
        forms=tuple(
            f
            for cid in tuple(f"C{i:03d}" for i in range(1, 11))
            for f in (
                InputForm(
                    form_id=f"Proto_Sub:{cid}:k1",
                    taxon_id="Proto_Sub",
                    concept_id=cid,
                    segments=("p", "a", "t", "a"),
                    origin="llm_reconstructed",
                    candidate_rank=1,
                    confidence=0.85,
                    witness_role="primary_proto",
                    witness_support_count=2,
                ),
                InputForm(
                    form_id=f"ISO:{cid}:1",
                    taxon_id="ISO",
                    concept_id=cid,
                    segments=("p", "a", "t", "a"),
                    origin="attested",
                ),
            )
        ),
    )
    ws_pr = FamilyWorkspace(wl_promoted)
    ws_pr.commit_mutation(
        "revise_promoted_proto_form",
        "Testing ungrounded promoted proto revision lacking witness citations.",
        lambda snap, alloc: {
            "promoted_proto_revisions": {
                "Proto_Sub:C001": PromotedProtoRevision(
                    revision_id=alloc.next_promoted_revision_id(),
                    taxon_id="Proto_Sub",
                    concept_id="C001",
                    original_segments=("p", "a", "t", "a"),
                    revised_segments=("b", "a", "t", "a"),
                    witness_form_ids_cited=(),  # UNGROUNDED!
                    rationale="Short guess.",
                    revised_at_rev=snap.rev + 1,
                )
            }
        },
    )
    rep_c7 = evaluate_real_run_substance_v2(ws_c7)
    em_findings = [
        f for f in rep_c7.findings if f.check_kind == "unjustified_orthography_emendation"
    ]
    assert len(em_findings) >= 2
    assert any("Excessive orthography emendations" in f.summary for f in em_findings)
    assert any("boilerplate" in f.summary for f in em_findings)

    rep_pr = evaluate_real_run_substance_v2(ws_pr)
    assert rep_pr.counts_by_check["unjustified_orthography_emendation"] == 1
    assert any("ungrounded" in f.summary for f in rep_pr.findings)

    # Verify finalize_reconstruction REJECTS ws_c7 with actionable Tier-1 defects!
    fin_rej = _call(
        ws_c7,
        "finalize_reconstruction",
        {"rationale": "Attempting to finalize with unjustified emendations and missing Root."},
    )
    assert fin_rej["accepted"] is False
    assert fin_rej["status"] == "rejected"
    assert "Root" in fin_rej["missing_proto_node_ids"]
    assert len(fin_rej["blocking_defects"]) >= 2

    # Verify offline audit_workspace_run_directory(run_dir) works on a saved v4.0 checkpoint!
    run_dir = tmp_path / "offline_audit_run"
    run_dir.mkdir()
    orch_c7 = FamilySessionOrchestrator(
        provider=None,  # type: ignore[arg-type]
        workspace=ws_c7,
        run_id="offline-audit-c7",
    )
    cp_c7 = FamilyCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
        compatibility_policy="operational-retry-v1",
        run_id="offline-audit-c7",
        input_sha256="1" * 64,
        configuration_sha256="2" * 64,
        normalized_tree_sha256="3" * 64,
        workspace_session=orch_c7.export_workspace_checkpoint_state(),
    )
    CheckpointStore(run_dir / "checkpoint.json").save(cp_c7)
    offline_rep = audit_workspace_run_directory(run_dir)
    assert offline_rep.audit_mode == "real_run_substance_v2"
    assert offline_rep.counts_by_check["unjustified_orthography_emendation"] >= 2
    assert not offline_rep.passed


# ---------------------------------------------------------------------------
# Gate 5: test_e2e_4lang_abcd_trace_rev0_to_rev7
# ---------------------------------------------------------------------------


def test_e2e_4lang_abcd_trace_rev0_to_rev7(tmp_path: Path) -> None:
    """Drive the full §11.1 4-language (A, B, C, D) walkthrough rev=0 -> rev=7 through
    FamilySessionOrchestrator end-to-end with 0 R07 v2 Tier-1 blocking defects."""
    wl, root_lex, west_lex, east_lex = _build_canonical_abcd_rev0_to_rev7_wordlist()
    ws = FamilyWorkspace(wl)
    bus = WorkspaceEventBus(jsonl_path=tmp_path / "workspace_events.jsonl")
    queue = InterventionQueue(poll_interval_seconds=0.01)
    dash_buf = io.StringIO()
    dash = CliLiveDashboard(bus, queue, stream=dash_buf, ansi=False, interactive=False)
    dash.start()

    # Track milestones across the scripted rev=0..7 session
    recorded: dict[str, Any] = {}
    pause_hit = threading.Event()
    cp_store = CheckpointStore(tmp_path / "abcd_checkpoint.json")

    def _pause_cp(active_orch: FamilySessionOrchestrator) -> None:
        cp = FamilyCheckpoint(
            schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
            compatibility_policy="operational-retry-v1",
            run_id=active_orch.run_id,
            input_sha256="a" * 64,
            configuration_sha256="b" * 64,
            normalized_tree_sha256="c" * 64,
            workspace_session=active_orch.export_workspace_checkpoint_state(),
        )
        cp_store.save(cp)
        if any(ev.kind == "session_paused" for ev in bus.events()):
            pause_hit.set()

    # Deliberately seed 1 slightly wrong concept in Proto_West Pass 1 (C002 -> *m o ð u)
    # so Pass 2 downward verification + delta_and_residuals patches it in-place to *m o θ u!
    west_pass1 = {cid: list(segs) for cid, segs in west_lex.items()}
    west_pass1["C002"] = ["m", "o", "ð", "u"]

    class _CanonicalABCDProvider:
        def __init__(self) -> None:
            self.turn = 0
            self.tool_results: dict[str, dict[str, Any]] = {}

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            for m in messages:
                if m.role is MessageRole.TOOL and m.tool_call_id:
                    self.tool_results[m.tool_call_id] = json.loads(m.content)
            self.turn += 1

            # --- rev=0: Flat Root polytomy survey ---
            if self.turn == 1:
                assert ws.rev == 0
                assert ws.current_snapshot.nodes["Root"].origin == "initial_polytomy"
                assert set(ws.current_snapshot.nodes["Root"].children) == {"A", "B", "C", "D"}
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t1-dossier",
                            name="survey_node_dossier",
                            arguments={"node_id": "Root"},
                        ),
                        LLMToolCall(
                            call_id="t1-corr",
                            name="summarize_correspondences",
                            arguments={"node_id": "Root", "limit": 40},
                        ),
                    )
                )

            # --- rev=1: Mistaken Proto_AC(A, C) & homoplasy detection ---
            if self.turn == 2:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t2-propose-ac",
                            name="propose_clade",
                            arguments={
                                "rationale": "Salient velar palatalization k > ʃ / _ i appears in both A and C.",
                                "parent_id": "Root",
                                "children": ["A", "C"],
                                "proposed_node_id": "Proto_AC",
                                "defining_rules": [
                                    {
                                        "rationale": "Shared velar palatalization before high front vowel i.",
                                        "rule_id": "AC1",
                                        "operation": "substitute",
                                        "dsl": "k > ʃ / _ i",
                                    }
                                ],
                            },
                        ),
                        LLMToolCall(
                            call_id="t2-test-ac",
                            name="test_clade_consistency",
                            arguments={"node_id": "Proto_AC"},
                        ),
                    )
                )

            # --- rev=2: Surgical undo dissolve_clade(Proto_AC) + duplicate-guard probe ---
            if self.turn == 3:
                ac_res = self.tool_results["t2-test-ac"]["result"]
                recorded["proto_ac_conflicts"] = ac_res["total_cross_branch_conflict_patterns"]
                assert ac_res["total_cross_branch_conflict_patterns"] >= 2
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t3-dissolve-ac",
                            name="dissolve_clade",
                            arguments={
                                "rationale": "Velar palatalization k > ʃ / _ i is cheap parallel drift; Proto_AC conflicts with *p>f, *t>θ/*t>s, and *q/*k merger.",
                                "node_id": "Proto_AC",
                                "conflict_evidence_summary": "Cross-branch homoplasy across *p>f, *t>θ/s, and *q/*k>k refutes Proto_AC.",
                                "keep_daughter_rules": False,
                            },
                        ),
                        LLMToolCall(
                            call_id="t3-dup-guard",
                            name="propose_clade",
                            arguments={
                                "rationale": "Probing duplicate guard by retrying (A, C) without reopen_archived_id.",
                                "parent_id": "Root",
                                "children": ["A", "C"],
                                "proposed_node_id": "Proto_AC_Retry",
                            },
                        ),
                    )
                )

            # --- rev=3a: True subgrouping Proto_West(A, B) preserving 3-way polytomy! ---
            if self.turn == 4:
                assert self.tool_results["t3-dup-guard"]["ok"] is False
                assert (
                    self.tool_results["t3-dup-guard"]["error"]["code"]
                    == "duplicate-archived-clade"
                )
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t4-propose-west",
                            name="propose_clade",
                            arguments={
                                "rationale": "Shared W1 (*p>f), W2 (*t>θ), and irreversible merger W3 (*q,*k>k) unite A and B.",
                                "parent_id": "Root",
                                "children": ["A", "B"],
                                "proposed_node_id": "Proto_West",
                                "defining_rules": [
                                    {"rationale": "Shared labial spirantization *p > f.", "rule_id": "W1", "dsl": "p > f / _"},
                                    {"rationale": "Shared dental spirantization *t > θ.", "rule_id": "W2", "dsl": "t > θ / _"},
                                    {"rationale": "Irreversible uvular-velar merger *q > k.", "rule_id": "W3", "dsl": "q > k / _"},
                                ],
                            },
                        ),
                        LLMToolCall(
                            call_id="t4-test-west",
                            name="test_clade_consistency",
                            arguments={"node_id": "Proto_West"},
                        ),
                    )
                )

            # --- rev=3b: Verify intermediate polytomy Root->(Proto_West, C, D), propose Proto_East + root asymmetries ---
            if self.turn == 5:
                assert ws.current_snapshot.nodes["Root"].children == (
                    "Proto_West",
                    "C",
                    "D",
                )
                recorded["intermediate_polytomy_preserved"] = True
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t5-propose-east",
                            name="propose_clade",
                            arguments={
                                "rationale": "Shared E1 (*t>s) and E2 (*q>χ) unite C and D cleanly.",
                                "parent_id": "Root",
                                "children": ["C", "D"],
                                "proposed_node_id": "Proto_East",
                                "defining_rules": [
                                    {"rationale": "Shared dental assibilation *t > s.", "rule_id": "E1", "dsl": "t > s / _"},
                                    {"rationale": "Shared uvular spirantization *q > χ.", "rule_id": "E2", "dsl": "q > χ / _"},
                                ],
                            },
                        ),
                        LLMToolCall(
                            call_id="t5-root-asym",
                            name="diagnose_root_asymmetries",
                            arguments={},
                        ),
                    )
                )

            # --- rev=4a: Draft Proto_West (Pass 1) & install bleeding order [A2, A1, A3] ---
            if self.turn == 6:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t6-asm-west",
                            name="test_proto_assembly",
                            arguments={
                                "node_id": "Proto_West",
                                "residue_witness_child_id": "B",
                                "concept_overrides": west_pass1,
                            },
                        ),
                        LLMToolCall(
                            call_id="t6-rules-a-bad",
                            name="edit_branch_rules",
                            arguments={
                                "rationale": "Initial Proto_West -> A rules placing A2 before A1 to test counterbleeding diagnostic.",
                                "parent_id": "Proto_West",
                                "child_id": "A",
                                "action": "batch_set",
                                "rules": [
                                    {"rationale": "Final vowel apocope.", "rule_id": "A2", "operation": "delete", "dsl": "V > Ø / _ #"},
                                    {"rationale": "Intervocalic dental voicing.", "rule_id": "A1", "operation": "substitute", "dsl": "θ > ð / V _ V"},
                                    {"rationale": "Independent velar palatalization before i.", "rule_id": "A3", "operation": "substitute", "dsl": "k > ʃ / _ i"},
                                ],
                            },
                        ),
                    )
                )

            # --- rev=4b: Commit Proto_West Pass 1 & run verify_branch_derivation -> detects counterbleeding swap! ---
            if self.turn == 7:
                h_west1 = self.tool_results["t6-asm-west"]["result"]["hypothesis_id"]
                recorded["h_west1"] = h_west1
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t7-commit-west1",
                            name="commit_node_proto_lexicon",
                            arguments={
                                "rationale": "Commit Pass 1 Proto_West proto-lexicon draft.",
                                "node_id": "Proto_West",
                                "hypothesis_id": h_west1,
                            },
                        ),
                        LLMToolCall(
                            call_id="t7-ver-a-bad",
                            name="verify_branch_derivation",
                            arguments={"parent_id": "Proto_West", "child_id": "A"},
                        ),
                    )
                )

            # --- rev=4c: Reorder [A2, A1, A3] -> [A1, A2, A3] counterbleeding fix + set B/C/D rules ---
            if self.turn == 8:
                ver_bad = self.tool_results["t7-ver-a-bad"]["result"]
                assert any(
                    d["exact_match_delta"] > 0 for d in ver_bad["ordering_diagnostics"]
                )
                recorded["counterbleeding_detected"] = True
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t8-reorder-a",
                            name="edit_branch_rules",
                            arguments={
                                "rationale": "verify_branch_derivation proved A2 bleeds A1; reorder to counterbleeding [A1, A2, A3].",
                                "parent_id": "Proto_West",
                                "child_id": "A",
                                "action": "reorder",
                                "new_rule_order": ["A1", "A2", "A3"],
                            },
                        ),
                        LLMToolCall(
                            call_id="t8-rules-c",
                            name="edit_branch_rules",
                            arguments={
                                "rationale": "Install independent palatalization C1 on Proto_East -> C.",
                                "parent_id": "Proto_East",
                                "child_id": "C",
                                "action": "batch_set",
                                "rules": [
                                    {"rationale": "Velar palatalization before i in C.", "rule_id": "C1", "dsl": "k > ʃ / _ i"},
                                ],
                            },
                        ),
                        LLMToolCall(
                            call_id="t8-rules-d",
                            name="edit_branch_rules",
                            arguments={
                                "rationale": "Install closed-syllable lowering D1: u > o / _ C on Proto_East -> D.",
                                "parent_id": "Proto_East",
                                "child_id": "D",
                                "action": "batch_set",
                                "rules": [
                                    {"rationale": "High back vowel lowering before consonant in D.", "rule_id": "D1", "dsl": "u > o / _ C"},
                                ],
                            },
                        ),
                    )
                )

            # --- rev=5a: Quarantine A:C142:1 with donor='?' + check_loan_stratum + quarantine B:C091:1 lookalike ---
            if self.turn == 9:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t9-quar-iron",
                            name="mark_borrowing",
                            arguments={
                                "rationale": "A:C142:1 (p i s a) violates W1 (*p>f), W2 (*t>θ), and A2 apocope; quarantining immediately.",
                                "form_id": "A:C142:1",
                                "status": "borrowed",
                                "donor": "?",
                            },
                        ),
                        LLMToolCall(
                            call_id="t9-stratum-iron",
                            name="check_loan_stratum",
                            arguments={"form_id": "A:C142:1"},
                        ),
                        LLMToolCall(
                            call_id="t9-quar-lookalike",
                            name="mark_borrowing",
                            arguments={
                                "rationale": "B:C091:1 (p a s o) matches C:C091:1 via Proto_East E1 (*t>s) — loanword, NOT an orthography typo.",
                                "form_id": "B:C091:1",
                                "status": "borrowed",
                                "donor": "C",
                                "stratum_label": "late_C_to_B",
                            },
                        ),
                    )
                )

            # --- rev=5b: In-place b1 stratum update (donor='C', after_rule='A2') & link_semantic_shift (C041->C089) ---
            if self.turn == 10:
                c041_cluster = next(
                    cid
                    for cid, cg in ws.current_snapshot.cognate_clusters.items()
                    if "B:C041:1" in cg.form_ids
                )
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t10-update-iron",
                            name="mark_borrowing",
                            arguments={
                                "rationale": "check_loan_stratum matches C:C142:1 (p i s a) with E1 baked in and A2 apocope skipped.",
                                "form_id": "A:C142:1",
                                "status": "borrowed",
                                "donor": "C",
                                "after_rule": "A2",
                                "stratum_label": "late_C_to_A",
                            },
                        ),
                        LLMToolCall(
                            call_id="t10-shift-qalu",
                            name="link_semantic_shift",
                            arguments={
                                "rationale": "A:C089:1 kal ('warm') reflects Root *qalu ('fire': B kalu, C χalu, D χalu) via W3 + A2.",
                                "source_concept_id": "C041",
                                "target_concept_id": "C089",
                                "linked_form_ids": ["A:C089:1", "B:C041:1", "C:C041:1", "D:C041:1"],
                                "target_cognate_cluster_id": c041_cluster,
                                "proposed_root_proto_form": ["q", "a", "l", "u"],
                                "root_concept_candidates": ["C041", "C089"],
                                "preferred_root_concept_id": "C041",
                            },
                        ),
                    )
                )

            # --- rev=6: Lexicon-wide morpheme pattern -ta (dry_run=True -> False) & attested-only orthography e1 ---
            if self.turn == 11:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t11-mp-dry",
                            name="apply_morpheme_pattern",
                            arguments={
                                "rationale": "All 4 verb stems in A carry invariant final verbal suffix -ta absent in B, C, D.",
                                "language_id": "A",
                                "pattern_kind": "suffix",
                                "affix_segments": ["t", "a"],
                                "pos_filter": "verb",
                                "dry_run": True,
                            },
                        ),
                    )
                )

            if self.turn == 12:
                dry = self.tool_results["t11-mp-dry"]["result"]
                assert dry["matched_count"] == 4
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t12-mp-commit",
                            name="apply_morpheme_pattern",
                            arguments={
                                "rationale": "Committing lexicon-wide verbal suffix -ta across all 4 verbs in A.",
                                "language_id": "A",
                                "pattern_kind": "suffix",
                                "affix_segments": ["t", "a"],
                                "pos_filter": "verb",
                                "dry_run": False,
                            },
                        ),
                        LLMToolCall(
                            call_id="t12-emend-b117",
                            name="emend_form_orthography",
                            arguments={
                                "rationale": "Isolated ASCII 'th' digraph transcription of /θ/ in attested form B:C117:1.",
                                "ruling_out_untouched_retention": "Language B has no /t h/ consonant cluster phonotactically and reflects *t uniformly as /θ/ in C001-C005.",
                                "ruling_out_unrecognized_conditioning": "Single-form orthographic spelling in C117 where identical phonological context *pata yields faθa in C001.",
                                "ruling_out_borrowing_or_analogy": "Initial f- already underwent Proto_West W1 (*p>f) ruling out Proto_East borrowing, and A fað / C,D pasa match *pata.",
                                "form_id": "B:C117:1",
                                "error_kind": "digraph_typo",
                                "original_segments": ["f", "a", "t", "h", "a"],
                                "emended_segments": ["f", "a", "θ", "a"],
                            },
                        ),
                    )
                )

            # --- rev=7a: Upward Proto_East commit first, then Root assembly & commit ---
            if self.turn == 13:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t13-asm-east",
                            name="test_proto_assembly",
                            arguments={
                                "node_id": "Proto_East",
                                "residue_witness_child_id": "D",
                                "concept_overrides": {
                                    cid: list(segs) for cid, segs in east_lex.items()
                                },
                            },
                        ),
                    )
                )

            if self.turn == 14:
                h_east = self.tool_results["t13-asm-east"]["result"]["hypothesis_id"]
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t14-commit-east",
                            name="commit_node_proto_lexicon",
                            arguments={
                                "rationale": "Commit converged Proto_East proto-lexicon.",
                                "node_id": "Proto_East",
                                "hypothesis_id": h_east,
                            },
                        ),
                        LLMToolCall(
                            call_id="t14-asm-root",
                            name="test_proto_assembly",
                            arguments={
                                "node_id": "Root",
                                "residue_witness_child_id": "Proto_East",
                                "concept_overrides": {
                                    cid: list(segs) for cid, segs in root_lex.items()
                                },
                            },
                        ),
                    )
                )

            if self.turn == 15:
                h_root = self.tool_results["t14-asm-root"]["result"]["hypothesis_id"]
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t15-commit-root",
                            name="commit_node_proto_lexicon",
                            arguments={
                                "rationale": "Commit converged Root proto-lexicon preserving *q vs *k and *p, *t.",
                                "node_id": "Root",
                                "hypothesis_id": h_root,
                            },
                        ),
                        LLMToolCall(
                            call_id="t15-verify-fam",
                            name="verify_family_derivation",
                            arguments={},
                        ),
                    )
                )

            # --- rev=7b: Multi-pass in-place revision of Proto_West (delta_and_residuals!) ---
            if self.turn == 16:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t16-patch-west",
                            name="test_proto_assembly",
                            arguments={
                                "node_id": "Proto_West",
                                "base_hypothesis_id": recorded["h_west1"],
                                "concept_overrides": {"C002": ["m", "o", "θ", "u"]},
                            },
                        ),
                    )
                )

            if self.turn == 17:
                patch_res = self.tool_results["t16-patch-west"]["result"]
                assert patch_res["detail_mode"] == "delta_and_residuals"
                assert patch_res["changed_concept_count"] == 1
                h_west2 = patch_res["hypothesis_id"]
                # Trigger HITL pause right before Turn 18 finalization!
                queue.request_pause()
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t17-recommit-west",
                            name="commit_node_proto_lexicon",
                            arguments={
                                "rationale": "Downward Root *motu + W2 proves Proto_West *moθu (not *moðu); revising Proto_West in-place.",
                                "node_id": "Proto_West",
                                "hypothesis_id": h_west2,
                            },
                        ),
                    )
                )

            # --- rev=7c: Respond to live HITL message on C064 & finalize_reconstruction! ---
            if self.turn == 18:
                assert any(
                    "C064" in m.content
                    for m in messages
                    if m.role is MessageRole.USER
                )
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t18-aln-c064",
                            name="get_alignments",
                            arguments={"node_id": "Proto_East", "concept_ids": ["C064"]},
                        ),
                        LLMToolCall(
                            call_id="t18-ver-d",
                            name="verify_branch_derivation",
                            arguments={"parent_id": "Proto_East", "child_id": "D"},
                        ),
                    )
                )

            if self.turn == 19:
                ver_d = self.tool_results["t18-ver-d"]["result"]
                assert ver_d["exact_match_rate"] == 1.0
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="t19-finalize",
                            name="finalize_reconstruction",
                            arguments={
                                "rationale": "Topology Root->(Proto_West(A,B),Proto_East(C,D)), counterbleeding [A1,A2,A3], borrowings, *qalu shift, -ta morpheme pattern, and B:C117:1 digraph overlay all verified with 0 R07 v2 defects.",
                                "summary_notes": "Canonical 4-language A,B,C,D walkthrough converged.",
                            },
                        ),
                    )
                )
            return _mk_response(content="Unexpected extra turn.")

    orch = FamilySessionOrchestrator(
        _CanonicalABCDProvider(),  # type: ignore[arg-type]
        ws,
        event_bus=bus,
        intervention_queue=queue,
        checkpoint_callback=_pause_cp,
        run_dir=tmp_path,
        run_id="abcd-e2e-run",
    )

    out_holder: dict[str, Any] = {}

    def _runner() -> None:
        out_holder["res"] = orch.run()

    t = threading.Thread(target=_runner, daemon=True)
    t.start()

    assert pause_hit.wait(timeout=15.0), "Did not reach HITL pause before finalization"
    queue.enqueue_text(
        "Double-check whether D1: u > o / _ C triggers before coda sonorants in D — C064 looks like a closed syllable.",
        source="cli_live",
    )
    queue.resume()
    t.join(timeout=15.0)
    dash.stop()
    assert not t.is_alive()

    res = out_holder["res"]
    assert res.finalized is True
    assert recorded["intermediate_polytomy_preserved"] is True
    assert recorded["counterbleeding_detected"] is True
    assert ws.rev >= 7

    # Verify final workspace state matches §11.1 ground truth
    snap = ws.current_snapshot
    assert snap.nodes["Proto_West"].children == ("A", "B")
    assert snap.nodes["Proto_East"].children == ("C", "D")
    assert [r.rule_id for r in snap.branch_rules["Proto_West->A"]] == ["A1", "A2", "A3"]
    assert snap.borrowings["A:C142:1"].donor == "C"
    assert snap.borrowings["A:C142:1"].after_rule == "A2"
    assert snap.borrowings["B:C091:1"].status == "borrowed"
    assert len(snap.semantic_shifts) == 1
    assert snap.semantic_shifts[0].source_concept_id == "C041"
    assert snap.semantic_shifts[0].target_concept_id == "C089"
    assert len(snap.morpheme_patterns) == 1
    assert snap.morpheme_patterns[0].pattern_id == "mp1"
    assert snap.active_segmentation_overlay_id == "m1"
    assert "B:C117:1" in snap.orthography_emendations
    assert len(snap.orthography_emendations) == 1  # 1/88 = 1.14% <= 2%
    assert len(snap.archived_clades) == 1
    assert snap.archived_clades[0].dissolved_node_id == "Proto_AC"

    # All internal nodes transitioned to "finalized" with 0 R07 v2 Tier-1 blocking defects!
    for nid in ("Root", "Proto_West", "Proto_East"):
        assert snap.node_proto_lexicons[nid].status == "finalized"
    final_audit = evaluate_real_run_substance_v2(ws)
    assert final_audit.passed is True
    assert final_audit.blocking_count == 0

    # Artifacts exported cleanly by finalize_reconstruction
    sub_file = tmp_path / "synthphylo_submission.json"
    audit_file = tmp_path / "substance_v2_audit.json"
    assert sub_file.exists()
    assert audit_file.exists()
    sub = SynthPhyloRunSubmission.model_validate_json(sub_file.read_text(encoding="utf-8"))
    assert sub.inferred_newick == "((A,B)Proto_West,(C,D)Proto_East)Root;"
    assert "A:C101:1" in sub.morpheme_boundaries
    assert any(ev.kind == "session_finalized" for ev in bus.events())
    assert "FINALIZED" in dash.last_frame


# ---------------------------------------------------------------------------
# Integration: Blind SynthPhylo Bundle -> Orchestrator -> workspace_to_synthphylo_submission
#              -> evaluate_synthphylo_reconstruction & tools/evaluate_synthphylo_run.py
# ---------------------------------------------------------------------------


def test_e2e_blind_synthphylo_bundle_to_synthphylo_eval_v2(tmp_path: Path) -> None:
    """Full blind SynthPhylo bundle (opaque L01..L04) -> FamilySessionOrchestrator ->
    workspace_to_synthphylo_submission -> evaluate_synthphylo_reconstruction (synthphylo-eval-v2)
    and CLI tools/evaluate_synthphylo_run.py over both run_dir and checkpoint.json."""
    from tests.workbench.test_wordlist_input_and_synthphylo_eval import (
        _build_synthetic_blind_bundle_for_eval,
    )

    bundle_root = _build_synthetic_blind_bundle_for_eval(tmp_path / "blind_bundle")
    wl = load_synthphylo_solver_input(bundle_root)
    truth = load_synthphylo_truth_bundle(bundle_root)

    # Note: solver only sees opaque shuffled IDs L01..L04!
    # In this fixture: L01=T_B, L02=T_D, L03=T_A, L04=T_C
    # So true West=(L03, L01), East=(L04, L02).
    assert set(wl.taxon_ids) == {"L01", "L02", "L03", "L04"}

    root_forms = {
        "CONCEPT_001": ["p", "a", "t", "a"],
        "CONCEPT_002": ["m", "o", "t", "u"],
        "CONCEPT_003": ["k", "i", "n", "a"],
        "CONCEPT_004": ["q", "a", "l", "u"],
        "CONCEPT_005": ["p", "u", "n", "a"],
        "CONCEPT_006": ["p", "i", "s", "a"],
        "CONCEPT_007": ["p", "a", "t", "i"],
        "CONCEPT_008": ["t", "a", "n", "a"],
        "CONCEPT_009": ["k", "a", "m", "a"],
        "CONCEPT_010": ["f", "a", "n", "-", "t", "a"],
        "CONCEPT_011": ["m", "a", "l", "n", "i"],
        "CONCEPT_012": ["p", "a", "k", "a", "⁵⁵"],
    }
    west_forms = {
        "CONCEPT_001": ["f", "a", "θ", "a"],
        "CONCEPT_002": ["m", "o", "θ", "u"],
        "CONCEPT_003": ["k", "i", "n", "a"],
        "CONCEPT_004": ["k", "a", "l", "u"],
        "CONCEPT_005": ["f", "u", "n", "a"],
        "CONCEPT_006": ["f", "i", "s", "a"],
        "CONCEPT_007": ["f", "a", "θ", "i"],
        "CONCEPT_008": ["θ", "a", "n", "a"],
        "CONCEPT_009": ["k", "a", "m", "a"],
        "CONCEPT_010": ["f", "a", "n", "-", "θ", "a"],
        "CONCEPT_011": ["m", "a", "l", "n", "i"],
        "CONCEPT_012": ["f", "a", "k", "a", "⁵⁵"],
    }
    east_forms = {
        "CONCEPT_001": ["p", "a", "s", "a"],
        "CONCEPT_002": ["m", "o", "s", "u"],
        "CONCEPT_003": ["k", "i", "n", "a"],
        "CONCEPT_004": ["χ", "a", "l", "u"],
        "CONCEPT_005": ["p", "u", "n", "a"],
        "CONCEPT_006": ["p", "i", "s", "a"],
        "CONCEPT_007": ["p", "a", "s", "i"],
        "CONCEPT_008": ["s", "a", "n", "a"],
        "CONCEPT_009": ["k", "a", "m", "a"],
        "CONCEPT_010": ["p", "a", "n", "-", "s", "a"],
        "CONCEPT_011": ["m", "a", "l", "n", "i"],
        "CONCEPT_012": ["p", "a", "k", "a", "⁵⁵"],
    }

    # Resolve blind form IDs from solver_input directly (no truth access!)
    form_by_tc = {(f.taxon_id, f.concept_id): f.form_id for f in wl.forms}

    ws = FamilyWorkspace(wl)
    run_dir = tmp_path / "blind_run_out"
    run_dir.mkdir()

    class _BlindBundleProvider:
        def __init__(self) -> None:
            self.turn = 0
            self.results: dict[str, dict[str, Any]] = {}

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            for m in messages:
                if m.role is MessageRole.TOOL and m.tool_call_id:
                    raw_tool_json = (m.content or "").partition("\n\n[COMPACTION_REQUEST")[0]
                    self.results[m.tool_call_id] = json.loads(raw_tool_json)
            self.turn += 1
            if self.turn == 1:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="b1-west",
                            name="propose_clade",
                            arguments={
                                "rationale": "Shared *p>f, *t>θ, and *q>k unite L01 and L03 into Clade_West.",
                                "parent_id": "Root",
                                "children": ["L03", "L01"],
                                "proposed_node_id": "Clade_West",
                                "defining_rules": [
                                    {"rationale": "Labial spirantization.", "rule_id": "W1", "dsl": "p > f / _"},
                                    {"rationale": "Dental spirantization.", "rule_id": "W2", "dsl": "t > θ / _"},
                                    {"rationale": "Uvular merger.", "rule_id": "W3", "dsl": "q > k / _"},
                                ],
                            },
                        ),
                        LLMToolCall(
                            call_id="b1-east",
                            name="propose_clade",
                            arguments={
                                "rationale": "Shared *t>s and *q>χ unite L04 and L02 into Clade_East.",
                                "parent_id": "Root",
                                "children": ["L04", "L02"],
                                "proposed_node_id": "Clade_East",
                                "defining_rules": [
                                    {"rationale": "Dental assibilation.", "rule_id": "E1", "dsl": "t > s / _"},
                                    {"rationale": "Uvular spirantization.", "rule_id": "E2", "dsl": "q > χ / _"},
                                ],
                            },
                        ),
                    )
                )
            if self.turn == 2:
                c4_cg = next(
                    cid
                    for cid, cg in ws.current_snapshot.cognate_clusters.items()
                    if form_by_tc[("L01", "CONCEPT_004")] in cg.form_ids
                )
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="b2-rules-l03",
                            name="edit_branch_rules",
                            arguments={
                                "rationale": "Install ordered counterbleeding rules on Clade_West -> L03.",
                                "parent_id": "Clade_West",
                                "child_id": "L03",
                                "action": "batch_set",
                                "rules": [
                                    {"rationale": "Intervocalic voicing.", "rule_id": "A1", "dsl": "θ > ð / V _ V"},
                                    {"rationale": "Final vowel apocope after dental/liquid/nasal.", "rule_id": "A2", "operation": "delete", "dsl": "V > Ø / {ð, l, n} _ #"},
                                    {"rationale": "Velar palatalization.", "rule_id": "A3", "dsl": "k > ʃ / _ i"},
                                ],
                            },
                        ),
                        LLMToolCall(
                            call_id="b2-rules-l04",
                            name="edit_branch_rules",
                            arguments={
                                "rationale": "Install palatalization on Clade_East -> L04.",
                                "parent_id": "Clade_East",
                                "child_id": "L04",
                                "action": "batch_set",
                                "rules": [
                                    {"rationale": "Velar palatalization.", "rule_id": "C1", "dsl": "k > ʃ / _ i"},
                                ],
                            },
                        ),
                        LLMToolCall(
                            call_id="b2-loan-late",
                            name="mark_borrowing",
                            arguments={
                                "rationale": "L03 CONCEPT_006 (p i s a) borrowed from L04 after A2 apocope.",
                                "form_id": form_by_tc[("L03", "CONCEPT_006")],
                                "status": "borrowed",
                                "donor": "L04",
                                "after_rule": "A2",
                                "stratum_label": "late_internal",
                            },
                        ),
                        LLMToolCall(
                            call_id="b2-loan-early",
                            name="mark_borrowing",
                            arguments={
                                "rationale": "L03 CONCEPT_007 (p a s) borrowed from L04 after A1 and before A2.",
                                "form_id": form_by_tc[("L03", "CONCEPT_007")],
                                "status": "borrowed",
                                "donor": "L04",
                                "after_rule": "A1",
                                "before_rule": "A2",
                                "stratum_label": "early_cryptic",
                            },
                        ),
                        LLMToolCall(
                            call_id="b2-loan-sub",
                            name="mark_borrowing",
                            arguments={
                                "rationale": "L01 CONCEPT_008 (z u r a) is an external substrate loan.",
                                "form_id": form_by_tc[("L01", "CONCEPT_008")],
                                "status": "borrowed",
                                "donor": "EXT_SUBSTRATE",
                            },
                        ),
                        LLMToolCall(
                            call_id="b2-shift",
                            name="link_semantic_shift",
                            arguments={
                                "rationale": "L03 CONCEPT_005 (k a l) is the shifted reflex of *qalu (CONCEPT_004).",
                                "source_concept_id": "CONCEPT_004",
                                "target_concept_id": "CONCEPT_005",
                                "linked_form_ids": [
                                    form_by_tc[("L03", "CONCEPT_005")],
                                    form_by_tc[("L01", "CONCEPT_004")],
                                    form_by_tc[("L04", "CONCEPT_004")],
                                    form_by_tc[("L02", "CONCEPT_004")],
                                ],
                                "target_cognate_cluster_id": c4_cg,
                                "proposed_root_proto_form": ["q", "a", "l", "u"],
                                "root_concept_candidates": ["CONCEPT_004", "CONCEPT_005"],
                                "preferred_root_concept_id": "CONCEPT_004",
                            },
                        ),
                    )
                )
            if self.turn == 3:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="b3-asm-w",
                            name="test_proto_assembly",
                            arguments={
                                "node_id": "Clade_West",
                                "residue_witness_child_id": "L01",
                                "concept_overrides": west_forms,
                            },
                        ),
                        LLMToolCall(
                            call_id="b3-asm-e",
                            name="test_proto_assembly",
                            arguments={
                                "node_id": "Clade_East",
                                "residue_witness_child_id": "L02",
                                "concept_overrides": east_forms,
                            },
                        ),
                    )
                )
            if self.turn == 4:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="b4-cm-w",
                            name="commit_node_proto_lexicon",
                            arguments={
                                "rationale": "Commit Clade_West proto-lexicon.",
                                "node_id": "Clade_West",
                                "hypothesis_id": self.results["b3-asm-w"]["result"]["hypothesis_id"],
                            },
                        ),
                        LLMToolCall(
                            call_id="b4-cm-e",
                            name="commit_node_proto_lexicon",
                            arguments={
                                "rationale": "Commit Clade_East proto-lexicon.",
                                "node_id": "Clade_East",
                                "hypothesis_id": self.results["b3-asm-e"]["result"]["hypothesis_id"],
                            },
                        ),
                    )
                )
            if self.turn == 5:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="b5-asm-r",
                            name="test_proto_assembly",
                            arguments={
                                "node_id": "Root",
                                "residue_witness_child_id": "Clade_East",
                                "concept_overrides": root_forms,
                            },
                        ),
                    )
                )
            if self.turn == 6:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="b6-cm-r",
                            name="commit_node_proto_lexicon",
                            arguments={
                                "rationale": "Commit Root proto-lexicon after Clade_West and Clade_East.",
                                "node_id": "Root",
                                "hypothesis_id": self.results["b5-asm-r"]["result"]["hypothesis_id"],
                            },
                        ),
                        LLMToolCall(
                            call_id="b6-finalize",
                            name="finalize_reconstruction",
                            arguments={
                                "rationale": "All blind clades, counterbleeding rules, borrowings, and proto-lexicons converged cleanly.",
                            },
                        ),
                    )
                )
            return _mk_response(content="Done.")

    orch = FamilySessionOrchestrator(
        _BlindBundleProvider(),  # type: ignore[arg-type]
        ws,
        run_dir=run_dir,
        run_id="blind-synthphylo-e2e",
    )
    res = orch.run()
    assert res.finalized is True

    # Save v4.0 checkpoint as well so we can verify CLI loader over checkpoint.json too!
    cp_path = run_dir / "checkpoint.json"
    cp = FamilyCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
        compatibility_policy="operational-retry-v1",
        run_id=orch.run_id,
        input_sha256="a" * 64,
        configuration_sha256="b" * 64,
        normalized_tree_sha256="c" * 64,
        workspace_session=orch.export_workspace_checkpoint_state(),
    )
    CheckpointStore(cp_path).save(cp)

    # 1. Direct workspace_to_synthphylo_submission -> evaluate_synthphylo_reconstruction
    submission = workspace_to_synthphylo_submission(ws)
    assert workspace_to_newick(ws) == "((L03,L01)Clade_West,(L04,L02)Clade_East)Root;"
    assert ":" not in submission.inferred_newick  # zero branch lengths!
    eval_report = evaluate_synthphylo_reconstruction(truth, submission)

    assert eval_report.phylogeny.root_exact is True
    assert eval_report.phylogeny.root_distance_edges == 0
    assert eval_report.phylogeny.unrooted_splits.f1 == pytest.approx(1.0)
    assert eval_report.phylogeny.rooted_splits.f1 == pytest.approx(1.0)
    assert eval_report.phylogeny.generalized_rf_cid == pytest.approx(0.0)
    assert eval_report.rules_chronology.rule_extension_overall.f1 >= 0.70
    assert eval_report.rules_chronology.relative_order_precedence_accuracy == pytest.approx(1.0)
    assert eval_report.borrowing.loan_detection.f1 >= 0.75
    assert eval_report.borrowing.relative_stratum_containment_rate == pytest.approx(1.0)
    assert eval_report.cognacy_morphology_orthography.orthography_false_emendation_rate == 0.0
    assert eval_report.proto_reconstruction.overall.raw_exact_rate >= 0.75
    assert eval_report.proto_reconstruction.by_node["N_East"].raw_exact_rate == pytest.approx(1.0)

    # 2. CLI tools/evaluate_synthphylo_run.py accepts BOTH run_dir AND checkpoint.json!
    for sub_target in (run_dir, cp_path):
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "tools" / "evaluate_synthphylo_run.py"),
                "--bundle",
                str(bundle_root),
                "--submission",
                str(sub_target),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        cli_out = json.loads(proc.stdout)
        assert cli_out["report"]["schema_version"] == "synthphylo-eval-v2.1"
        assert cli_out["report"]["phylogeny"]["root_exact"] is True
        assert cli_out["report"]["phylogeny"]["rooted_splits"]["f1"] == pytest.approx(1.0)


def test_live_dashboard_focus_quit_ask_via_queue_and_real_finalize_prespill(
    tmp_path: Path,
) -> None:
    """Verify CliLiveDashboard [F]/[Q] controls, ask_linguist answered through InterventionQueue,
    and real finalize_reconstruction bulky Cutpoint-2 pre-spill rejection + 395k 0-compaction accept."""
    wl = _build_minimal_4lang_wordlist(dataset_id="hitl_controls_and_prespill")

    # 1. [F] Focus shift + [Q] Clean Save-Checkpoint-and-Exit while paused (0 phantom turns)
    ws_q = FamilyWorkspace(wl)
    bus_q = WorkspaceEventBus()
    q_ctrl = InterventionQueue(poll_interval_seconds=0.01)
    dash_q = CliLiveDashboard(
        bus_q, q_ctrl, stream=io.StringIO(), ansi=False, interactive=False
    )
    dash_q.start()
    paused_evt = threading.Event()

    class _TwoTurnProvider:
        def __init__(self) -> None:
            self.n = 0

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            self.n += 1
            if self.n == 1:
                q_ctrl.request_pause()
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="fq1",
                            name="read_working_board",
                            arguments={},
                        ),
                    )
                )
            return _mk_response(content="Should not reach turn 2 after [Q] stop!")

    orch_q = FamilySessionOrchestrator(
        _TwoTurnProvider(),  # type: ignore[arg-type]
        ws_q,
        event_bus=bus_q,
        intervention_queue=q_ctrl,
        checkpoint_callback=lambda _o: paused_evt.set(),
    )
    res_box: dict[str, Any] = {}
    th = threading.Thread(target=lambda: res_box.__setitem__("r", orch_q.run()), daemon=True)
    th.start()
    assert paused_evt.wait(timeout=5.0)
    dash_q.handle_command("F", argument="A, B")
    dash_q.handle_command("Q")
    th.join(timeout=5.0)
    dash_q.stop()
    assert not th.is_alive()
    assert res_box["r"].turn_count == 1
    assert ws_q.current_snapshot.active_focus_node_ids == ("A", "B")
    assert any(ev.kind == "board_snapshot" for ev in bus_q.events())

    # 2. ask_linguist answered via InterventionQueue.submit_ask_linguist_answer from background thread
    ws_ask = FamilyWorkspace(wl)
    bus_ask = WorkspaceEventBus()
    q_ask = InterventionQueue(poll_interval_seconds=0.01)
    ask_waiting_evt = threading.Event()

    def _watch_waiting(ev: Any) -> None:
        if ev.kind == "ask_linguist_waiting":
            ask_waiting_evt.set()

    bus_ask.subscribe(_watch_waiting)

    class _AskViaQueueProvider:
        def __init__(self) -> None:
            self.n = 0

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            self.n += 1
            if self.n == 1:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="q-s1",
                            name="survey_node_dossier",
                            arguments={"node_id": "Root"},
                        ),
                    )
                )
            if self.n == 2:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="q-b2",
                            name="read_working_board",
                            arguments={},
                        ),
                    )
                )
            if self.n == 3:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="q-ask3",
                            name="ask_linguist",
                            arguments={
                                "rationale": "Checking live InterventionQueue delivery for root polarity tie.",
                                "what_was_checked_already": "Ran survey_node_dossier and read_working_board on Root.",
                                "question_category": "root_polarization_tie",
                                "candidate_options": ["West-East split", "Flat polytomy"],
                                "question": "Confirm whether external records favor West-East split?",
                            },
                        ),
                    )
                )
            return _mk_response(content="Received answer via InterventionQueue.")

    orch_ask = FamilySessionOrchestrator(
        _AskViaQueueProvider(),  # type: ignore[arg-type]
        ws_ask,
        event_bus=bus_ask,
        intervention_queue=q_ask,
        enable_ask_linguist=True,
    )
    ask_box: dict[str, Any] = {}
    th_ask = threading.Thread(
        target=lambda: ask_box.__setitem__("r", orch_ask.run()), daemon=True
    )
    th_ask.start()
    assert ask_waiting_evt.wait(timeout=5.0)
    assert q_ask.pending_ask_prompt is not None
    q_ask.submit_ask_linguist_answer(
        "Yes, favor West-East split.", selected_option_index=0
    )
    th_ask.join(timeout=5.0)
    assert not th_ask.is_alive()
    assert len(ask_box["r"].human_interventions_log) == 1
    assert ask_box["r"].human_interventions_log[0].text == "Yes, favor West-East split."

    # 3. Real finalize_reconstruction: bulky Cutpoint-2 rejection spill (> 388k) followed by
    #    clean 395k acceptance at 0 extra compaction cost!
    ws_fin = FamilyWorkspace(wl)
    root_overrides = {
        "C001": ["p", "a", "t", "a"],
        "C002": ["p", "i", "t", "a"],
        "C003": ["p", "a", "n", "a"],
        "C004": ["p", "o", "t", "u"],
        "C005": ["t", "a", "l", "a"],
        "C006": ["t", "u", "n", "a"],
        "C007": ["q", "a", "l", "u"],
        "C008": ["q", "a", "m", "a"],
        "C009": ["k", "i", "n", "a"],
        "C010": ["k", "a", "m", "a"],
        "C011": ["m", "o", "t", "u"],
        "C012": ["n", "a", "m", "a"],
    }

    class _RealFinalizePrespillProvider:
        def __init__(self) -> None:
            self.n = 0
            self.results: dict[str, dict[str, Any]] = {}

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            for m in messages:
                if m.role is MessageRole.TOOL and m.tool_call_id:
                    raw_tool_json = (m.content or "").partition("\n\n[COMPACTION_REQUEST")[0]
                    self.results[m.tool_call_id] = json.loads(raw_tool_json)
            self.n += 1
            if self.n == 1:
                # Call finalize_reconstruction BEFORE Root is committed, near 388k -> rejection spills via Cutpoint 2!
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="fin-rej-spill",
                            name="finalize_reconstruction",
                            arguments={
                                "rationale": "Premature finalize attempt testing Cutpoint-2 bulky rejection handling.",
                            },
                        ),
                    ),
                    input_tokens=387_800,
                )
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                nb = CompactionNotebook(
                    rev=ws_fin.rev,
                    active_hypotheses_in_flight=("Need to commit Root proto-lexicon",),
                    ruled_out_ideas=(),
                    open_concept_puzzles=(),
                    immediate_next_steps=("Assemble and commit Root, then finalize",),
                )
                return _mk_response(content=nb.model_dump_json(), input_tokens=388_000)
            if self.n == 3:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="fin-asm-r",
                            name="test_proto_assembly",
                            arguments={"node_id": "Root", "concept_overrides": root_overrides},
                        ),
                    ),
                    input_tokens=20_000,
                )
            if self.n == 4:
                h_r = self.results["fin-asm-r"]["result"]["hypothesis_id"]
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="fin-cm-r",
                            name="commit_node_proto_lexicon",
                            arguments={
                                "rationale": "Commit clean Root proto-lexicon with matching branch rules.",
                                "node_id": "Root",
                                "hypothesis_id": h_r,
                            },
                        ),
                        LLMToolCall(
                            call_id="fin-r-a",
                            name="edit_branch_rules",
                            arguments={
                                "rationale": "Install complete ordered sound-change cascade on Root -> A.",
                                "parent_id": "Root",
                                "child_id": "A",
                                "action": "batch_set",
                                "rules": [
                                    {"rationale": "Labial spirantization p > f.", "rule_id": "R1", "dsl": "p > f / _"},
                                    {"rationale": "Dental spirantization t > θ.", "rule_id": "R2", "dsl": "t > θ / _"},
                                    {"rationale": "Uvular merger q > k.", "rule_id": "R3", "dsl": "q > k / _"},
                                    {"rationale": "Intervocalic voicing θ > ð.", "rule_id": "R4", "dsl": "θ > ð / V _ V"},
                                    {"rationale": "Final vowel apocope V > Ø.", "rule_id": "R5", "operation": "delete", "dsl": "V > Ø / _ #"},
                                    {"rationale": "Velar palatalization k > ʃ.", "rule_id": "R6", "dsl": "k > ʃ / _ i"},
                                ],
                            },
                        ),
                        LLMToolCall(
                            call_id="fin-r-b",
                            name="edit_branch_rules",
                            arguments={
                                "rationale": "Install complete ordered sound-change cascade on Root -> B.",
                                "parent_id": "Root",
                                "child_id": "B",
                                "action": "batch_set",
                                "rules": [
                                    {"rationale": "Labial spirantization p > f.", "rule_id": "B1", "dsl": "p > f / _"},
                                    {"rationale": "Dental spirantization t > θ.", "rule_id": "B2", "dsl": "t > θ / _"},
                                    {"rationale": "Uvular merger q > k.", "rule_id": "B3", "dsl": "q > k / _"},
                                ],
                            },
                        ),
                        LLMToolCall(
                            call_id="fin-r-c",
                            name="edit_branch_rules",
                            arguments={
                                "rationale": "Install complete ordered sound-change cascade on Root -> C.",
                                "parent_id": "Root",
                                "child_id": "C",
                                "action": "batch_set",
                                "rules": [
                                    {"rationale": "Dental assibilation t > s.", "rule_id": "C1", "dsl": "t > s / _"},
                                    {"rationale": "Uvular spirantization q > χ.", "rule_id": "C2", "dsl": "q > χ / _"},
                                    {"rationale": "Velar palatalization k > ʃ.", "rule_id": "C3", "dsl": "k > ʃ / _ i"},
                                ],
                            },
                        ),
                        LLMToolCall(
                            call_id="fin-r-d",
                            name="edit_branch_rules",
                            arguments={
                                "rationale": "Install complete ordered sound-change cascade on Root -> D.",
                                "parent_id": "Root",
                                "child_id": "D",
                                "action": "batch_set",
                                "rules": [
                                    {"rationale": "Dental assibilation t > s.", "rule_id": "D1", "dsl": "t > s / _"},
                                    {"rationale": "Uvular spirantization q > χ.", "rule_id": "D2", "dsl": "q > χ / _"},
                                ],
                            },
                        ),
                    ),
                    input_tokens=22_000,
                )
            # Accept finalize_reconstruction even at 395,000 tokens with ZERO extra compactions!
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="fin-accept-395k",
                        name="finalize_reconstruction",
                        arguments={
                            "rationale": "Root proto-lexicon and all 4 branch cascades verified with 100% exact fit.",
                        },
                    ),
                ),
                input_tokens=395_000,
            )

    orch_fin = FamilySessionOrchestrator(
        _RealFinalizePrespillProvider(),  # type: ignore[arg-type]
        ws_fin,
        run_dir=tmp_path / "fin_prespill",
    )
    res_fin = orch_fin.run()
    assert res_fin.finalized is True
    assert res_fin.compaction_telemetry.prespill_compaction_count == 1
    assert res_fin.compaction_telemetry.emergency_compaction_count == 0
    assert (tmp_path / "fin_prespill" / "synthphylo_submission.json").exists()


# ---------------------------------------------------------------------------
# Gate 6 Regressions: Defects 1-5 & Polish Items 1-3
# ---------------------------------------------------------------------------


def test_hitl_ids_inbox_offset_and_event_ids_monotonic_across_resume(
    tmp_path: Path,
) -> None:
    """Regressions for Defects 1, 2, 3:
    1. Zero duplicate hitl* IDs across ask_linguist + InterventionQueue.enqueue_text + v4.0 --resume.
    2. interventions_inbox.jsonl persists inbox_offset and deduplicates explicit IDs on --resume
       (never replaying Run-1 messages or Run-1 {"action": "stop"}).
    3. WorkspaceEvent.event_id stays strictly monotonic across --resume in workspace_events.jsonl,
       and pre-compaction & checkpoint-resume events always carry WorkingBoard."""
    wl = _build_minimal_4lang_wordlist(dataset_id="resume_monotonic_hitl")
    events_jsonl = tmp_path / "workspace_events.jsonl"
    inbox_jsonl = tmp_path / "interventions_inbox.jsonl"
    cp_path = tmp_path / "checkpoint.json"

    # --- RUN 1: ask_linguist (hitl1) + live enqueue_text (hitl2) + inbox file-drop (hitl3) + inbox stop ---
    ws1 = FamilyWorkspace(wl)
    bus1 = WorkspaceEventBus(jsonl_path=events_jsonl)
    q1 = InterventionQueue(inbox_path=inbox_jsonl, poll_interval_seconds=0.01)

    class _Run1Provider:
        def __init__(self) -> None:
            self.n = 0

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            self.n += 1
            if self.n == 1:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="r1-surv",
                            name="survey_node_dossier",
                            arguments={"node_id": "Root"},
                        ),
                    )
                )
            if self.n == 2:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="r1-board",
                            name="read_working_board",
                            arguments={},
                        ),
                    )
                )
            if self.n == 3:
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="r1-ask",
                            name="ask_linguist",
                            arguments={
                                "rationale": "Checking tie between West-East and flat root.",
                                "what_was_checked_already": "Ran survey_node_dossier and read_working_board on Root.",
                                "question_category": "root_polarization_tie",
                                "candidate_options": ["West-East", "Flat"],
                                "question": "Which root split is historically attested?",
                            },
                        ),
                    )
                )
            if self.n == 4:
                # Enqueue live message right after ask_linguist allocated hitl1 -> MUST mint hitl2!
                live_msg = q1.enqueue_text("Live steering message after ask_linguist.")
                assert live_msg.intervention_id == "hitl2"
                # Drop file message in Run 1 (gets hitl3) — shield protects Turn 4
                with inbox_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps({"text": "File-drop message in Run 1.", "source": "file_drop"})
                        + "\n"
                    )
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="r1-focus-shield",
                            name="set_board_focus",
                            arguments={
                                "rationale": "Responding to ask_linguist under 1-turn Human-Reply Shield.",
                                "node_ids": ["A", "B"],
                            },
                        ),
                    ),
                    input_tokens=25_000,
                )
            if self.n == 5:
                # Turn 5: respond to hitl2/hitl3 so shield clears at end of Turn 5!
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="r1-read-clear",
                            name="read_working_board",
                            arguments={},
                        ),
                    ),
                    input_tokens=26_000,
                )
            if self.n == 6:
                # Turn 6: Shield cleared -> Class A1 at 340k triggers Soft-Zone compaction (board attached!),
                # and drop {"action": "stop"} right before Turn 7 boundary!
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="r1-focus-compact",
                            name="set_board_focus",
                            arguments={
                                "rationale": "Shift focus back to Root to trigger Soft-Zone compaction.",
                                "node_ids": ["Root"],
                            },
                        ),
                    ),
                    input_tokens=340_000,
                )
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                with inbox_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"action": "stop"}) + "\n")
                nb = CompactionNotebook(
                    rev=ws1.rev,
                    active_hypotheses_in_flight=("Checking West-East split",),
                    ruled_out_ideas=(),
                    open_concept_puzzles=(),
                    immediate_next_steps=("Resume after stop",),
                )
                return _mk_response(content=nb.model_dump_json(), input_tokens=341_000)
            return _mk_response(content="Done Run 1.")

    orch1 = FamilySessionOrchestrator(
        _Run1Provider(),  # type: ignore[arg-type]
        ws1,
        event_bus=bus1,
        intervention_queue=q1,
        enable_ask_linguist=True,
        ask_linguist_responder=lambda _p: "Prefer West-East split.",
        run_id="resume-hitl-run",
    )
    res1 = orch1.run()
    # All Run-1 hitl IDs MUST be unique and strictly sequential!
    run1_ids = [m.intervention_id for m in res1.human_interventions_log]
    assert len(run1_ids) == len(set(run1_ids))
    assert run1_ids[:2] == ["hitl1", "hitl2"]
    assert q1.inbox_offset == inbox_jsonl.stat().st_size

    # Verify pre-compaction event carried WorkingBoard!
    comp_start_events = [
        ev for ev in bus1.events() if ev.kind in ("compaction_triggered", "compaction_prespill_paused")
    ]
    assert comp_start_events
    assert all(ev.board is not None for ev in comp_start_events)

    # Save v4.0 checkpoint
    cp_state = orch1.export_workspace_checkpoint_state()
    assert cp_state.last_event_id == ws1.last_event_id
    assert cp_state.inbox_offset == inbox_jsonl.stat().st_size
    cp = FamilyCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
        compatibility_policy="operational-retry-v1",
        run_id="resume-hitl-run",
        input_sha256="a" * 64,
        configuration_sha256="b" * 64,
        normalized_tree_sha256="c" * 64,
        workspace_session=cp_state,
    )
    CheckpointStore(cp_path).save(cp)
    run1_last_event_id = load_events_jsonl(events_jsonl)[-1].event_id

    # --- RUN 2 (--resume): MUST NOT replay Run-1 stop or Run-1 messages, and MUST keep monotonic IDs! ---
    loaded_cp = CheckpointStore(cp_path).load()
    assert loaded_cp.workspace_session is not None
    bus2 = WorkspaceEventBus(jsonl_path=events_jsonl)
    assert bus2.max_event_id == run1_last_event_id
    q2 = InterventionQueue(
        inbox_path=inbox_jsonl,
        initial_inbox_offset=loaded_cp.workspace_session.inbox_offset,
        poll_interval_seconds=0.01,
    )

    class _Run2Provider:
        def __init__(self) -> None:
            self.n = 0

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
        ) -> ProviderResponse:
            self.n += 1
            if self.n == 1:
                # Appending a duplicate explicit ID ("hitl1") MUST be ignored, while a fresh text gets next monotonic ID!
                with inbox_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "intervention_id": "hitl1",
                                "timestamp_utc": "2026-12-18T00:00:00Z",
                                "source": "file_drop",
                                "text": "Duplicate explicit hitl1 that must be deduplicated.",
                            }
                        )
                        + "\n"
                    )
                    fh.write(
                        json.dumps({"text": "Fresh Run-2 file-drop message."}) + "\n"
                    )
                msg_live_2 = q2.enqueue_text("Fresh Run-2 live message.")
                assert msg_live_2.intervention_id not in set(run1_ids)
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="r2-b1",
                            name="read_working_board",
                            arguments={},
                        ),
                    )
                )
            return _mk_response(content="Run 2 completed cleanly.")

    orch2 = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        _Run2Provider(),  # type: ignore[arg-type]
        loaded_cp.workspace_session,
        event_bus=bus2,
        intervention_queue=q2,
        enable_ask_linguist=True,
        run_id="resume-hitl-run",
    )
    res2 = orch2.run()

    # Run 2 MUST have executed (not aborted by Run 1's {"action": "stop"})!
    assert res2.turn_count > res1.turn_count
    all_hitl_ids = [m.intervention_id for m in res2.human_interventions_log]
    assert len(all_hitl_ids) == len(set(all_hitl_ids)), f"Duplicate hitl IDs found: {all_hitl_ids}"
    all_texts = [m.text for m in res2.human_interventions_log]
    assert all_texts.count("File-drop message in Run 1.") <= 1
    assert "Duplicate explicit hitl1 that must be deduplicated." not in all_texts
    assert "Fresh Run-2 live message." in all_texts
    assert "Fresh Run-2 file-drop message." in all_texts

    # Checkpoint-resume session_resumed event carried WorkingBoard, and workspace_events.jsonl IDs are strictly monotonic!
    all_persisted_events = load_events_jsonl(events_jsonl)
    event_ids = [ev.event_id for ev in all_persisted_events]
    assert event_ids == list(range(1, len(all_persisted_events) + 1))
    resumed_events = [ev for ev in bus2.events() if ev.kind == "session_resumed"]
    assert resumed_events
    assert all(ev.board is not None for ev in resumed_events)


def test_reused_rule_ids_across_branches_preserve_axis3_stratum_and_polish_guards(
    tmp_path: Path,
) -> None:
    """Regressions for Defects 4 & 5 plus Polish items 1-3:
    - Defect 4: Reused per-branch rule_ids ('R1', 'R2') on different edges preserve Axis 3
      relative_stratum_containment_rate == 1.0 via recipient-lineage qualification.
    - Defect 5: workspace_test_proto_assembly emits zero false-positive eroding/prosodic
      advisories when unaccounted_column_rate == 0.0 or outgoing tonogenesis_coda rule exists.
    - Polish 1: _infer_rule_change_segments slices exact MatchLocation tokens & normalizes 'Ø'.
    - Polish 2: Word-boundary boilerplate check allows 'nonetheless' without matching 'none'.
    - Polish 3: CLI rejects --initial-prior*/--live-board/--enable-ask-linguist under --mode fixed-tree."""
    from cognate_reconstruction.cli import _command_infer
    from cognate_reconstruction.evaluation.substance_critic import _check_checklist_quality
    from cognate_reconstruction.evaluation.synthphylo_eval import _infer_rule_change_segments
    from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
    from tests.workbench.test_wordlist_input_and_synthphylo_eval import (
        _build_synthetic_blind_bundle_for_eval,
    )

    # --- Defect 4: Reused rule_ids ('R1', 'R2') on Clade_West->L03 and Clade_East->L04 ---
    bundle_root = _build_synthetic_blind_bundle_for_eval(tmp_path / "reused_rid_bundle")
    wl = load_synthphylo_solver_input(bundle_root)
    truth = load_synthphylo_truth_bundle(bundle_root)
    form_by_tc = {(f.taxon_id, f.concept_id): f.form_id for f in wl.forms}
    ws = FamilyWorkspace(wl)
    reg = default_workspace_tool_registry()

    def _exec(name: str, args: dict[str, Any]) -> dict[str, Any]:
        out = reg.execute(
            LLMToolCall(call_id=f"d4-{name}-{ws.rev}", name=name, arguments=args),
            ws,  # type: ignore[arg-type]
        )
        assert out.ok, f"{name} failed: {out.error}"
        assert isinstance(out.result, dict)
        return out.result

    _exec(
        "propose_clade",
        {
            "rationale": "Group L03 and L01 into Clade_West.",
            "parent_id": "Root",
            "children": ["L03", "L01"],
            "proposed_node_id": "Clade_West",
            "defining_rules": [
                {"rationale": "p > f on West.", "rule_id": "R1", "dsl": "p > f / _"},
                {"rationale": "t > θ on West.", "rule_id": "R2", "dsl": "t > θ / _"},
                {"rationale": "q > k on West.", "rule_id": "R3", "dsl": "q > k / _"},
            ],
        },
    )
    _exec(
        "propose_clade",
        {
            "rationale": "Group L04 and L02 into Clade_East.",
            "parent_id": "Root",
            "children": ["L04", "L02"],
            "proposed_node_id": "Clade_East",
            "defining_rules": [
                {"rationale": "t > s on East.", "rule_id": "R1", "dsl": "t > s / _"},
                {"rationale": "q > χ on East.", "rule_id": "R2", "dsl": "q > χ / _"},
            ],
        },
    )
    # Install daughter rules on Clade_West->L03 and Clade_East->L04 (note Root->Clade_West and Root->Clade_East
    # ALREADY share colliding rule_ids R1/R2 from propose_clade!)
    _exec(
        "edit_branch_rules",
        {
            "rationale": "Install A1/A2/A3 on Clade_West -> L03.",
            "parent_id": "Clade_West",
            "child_id": "L03",
            "action": "batch_set",
            "rules": [
                {"rationale": "Intervocalic voicing on L03.", "rule_id": "A1", "dsl": "θ > ð / V _ V"},
                {"rationale": "Final vowel apocope on L03.", "rule_id": "A2", "operation": "delete", "dsl": "V > Ø / {ð, l, n} _ #"},
                {"rationale": "Palatalization on L03.", "rule_id": "A3", "dsl": "k > ʃ / _ i"},
            ],
        },
    )
    _exec(
        "edit_branch_rules",
        {
            "rationale": "Install C1 on Clade_East -> L04.",
            "parent_id": "Clade_East",
            "child_id": "L04",
            "action": "batch_set",
            "rules": [
                {"rationale": "Palatalization on L04.", "rule_id": "C1", "dsl": "k > ʃ / _ i"},
            ],
        },
    )
    c4_cg = next(
        cid
        for cid, cg in ws.current_snapshot.cognate_clusters.items()
        if form_by_tc[("L01", "CONCEPT_004")] in cg.form_ids
    )
    _exec(
        "link_semantic_shift",
        {
            "rationale": "Link CONCEPT_004 *qalu -> CONCEPT_005 L03 kal.",
            "source_concept_id": "CONCEPT_004",
            "target_concept_id": "CONCEPT_005",
            "linked_form_ids": [
                form_by_tc[("L03", "CONCEPT_005")],
                form_by_tc[("L01", "CONCEPT_004")],
                form_by_tc[("L04", "CONCEPT_004")],
                form_by_tc[("L02", "CONCEPT_004")],
            ],
            "target_cognate_cluster_id": c4_cg,
            "proposed_root_proto_form": ["q", "a", "l", "u"],
            "root_concept_candidates": ["CONCEPT_004", "CONCEPT_005"],
            "preferred_root_concept_id": "CONCEPT_004",
        },
    )
    _exec(
        "mark_borrowing",
        {
            "rationale": "Late loan after L03's A2 apocope.",
            "form_id": form_by_tc[("L03", "CONCEPT_006")],
            "status": "borrowed",
            "donor": "L04",
            "after_rule": "A2",
            "stratum_label": "late_internal",
        },
    )
    _exec(
        "mark_borrowing",
        {
            "rationale": "Early cryptic loan between L03's A1 and A2.",
            "form_id": form_by_tc[("L03", "CONCEPT_007")],
            "status": "borrowed",
            "donor": "L04",
            "after_rule": "A1",
            "before_rule": "A2",
            "stratum_label": "early_cryptic",
        },
    )
    west_ov = {
        "CONCEPT_001": ["f", "a", "θ", "a"],
        "CONCEPT_002": ["m", "o", "θ", "u"],
        "CONCEPT_003": ["k", "i", "n", "a"],
        "CONCEPT_004": ["k", "a", "l", "u"],
        "CONCEPT_005": ["f", "u", "n", "a"],
        "CONCEPT_009": ["k", "a", "m", "a"],
        "CONCEPT_010": ["f", "a", "n", "-", "θ", "a"],
        "CONCEPT_011": ["m", "a", "l", "n", "i"],
        "CONCEPT_012": ["f", "a", "k", "a", "⁵⁵"],
    }
    east_ov = {
        "CONCEPT_001": ["p", "a", "s", "a"],
        "CONCEPT_002": ["m", "o", "s", "u"],
        "CONCEPT_003": ["k", "i", "n", "a"],
        "CONCEPT_004": ["χ", "a", "l", "u"],
        "CONCEPT_005": ["p", "u", "n", "a"],
        "CONCEPT_006": ["p", "i", "s", "a"],
        "CONCEPT_007": ["p", "a", "s", "i"],
        "CONCEPT_008": ["s", "a", "n", "a"],
        "CONCEPT_009": ["k", "a", "m", "a"],
        "CONCEPT_010": ["p", "a", "n", "-", "s", "a"],
        "CONCEPT_011": ["m", "a", "l", "n", "i"],
        "CONCEPT_012": ["p", "a", "k", "a", "⁵⁵"],
    }
    root_ov = {
        "CONCEPT_001": ["p", "a", "t", "a"],
        "CONCEPT_002": ["m", "o", "t", "u"],
        "CONCEPT_003": ["k", "i", "n", "a"],
        "CONCEPT_004": ["q", "a", "l", "u"],
        "CONCEPT_005": ["p", "u", "n", "a"],
        "CONCEPT_009": ["k", "a", "m", "a"],
        "CONCEPT_010": ["f", "a", "n", "-", "t", "a"],
        "CONCEPT_011": ["m", "a", "l", "n", "i"],
        "CONCEPT_012": ["p", "a", "k", "a", "⁵⁵"],
    }
    asm_w = _exec(
        "test_proto_assembly",
        {"node_id": "Clade_West", "residue_witness_child_id": "L01", "concept_overrides": west_ov},
    )
    _exec(
        "commit_node_proto_lexicon",
        {"rationale": "Commit Clade_West proto-lexicon.", "node_id": "Clade_West", "hypothesis_id": asm_w["hypothesis_id"]},
    )
    asm_e = _exec(
        "test_proto_assembly",
        {"node_id": "Clade_East", "residue_witness_child_id": "L02", "concept_overrides": east_ov},
    )
    _exec(
        "commit_node_proto_lexicon",
        {"rationale": "Commit Clade_East proto-lexicon.", "node_id": "Clade_East", "hypothesis_id": asm_e["hypothesis_id"]},
    )
    asm_r = _exec(
        "test_proto_assembly",
        {"node_id": "Root", "residue_witness_child_id": "Clade_East", "concept_overrides": root_ov},
    )
    _exec(
        "commit_node_proto_lexicon",
        {"rationale": "Commit Root proto-lexicon.", "node_id": "Root", "hypothesis_id": asm_r["hypothesis_id"]},
    )

    sub = workspace_to_synthphylo_submission(ws)
    # Rename L03's A1/A2/A3 -> R1/R2/R3 and L04's C1 -> R1 so EVERY branch collides on bare R1/R2!
    colliding_rules = tuple(
        ir.model_copy(
            update={
                "rule_id": {"A1": "R1", "A2": "R2", "A3": "R3", "C1": "R1"}.get(
                    ir.rule_id, ir.rule_id
                )
            }
        )
        for ir in sub.branch_rules
    )
    colliding_borrowings = tuple(
        b.model_copy(
            update={
                "after_rule": {"A1": "R1", "A2": "R2"}.get(b.after_rule or "", b.after_rule),
                "before_rule": {"A1": "R1", "A2": "R2"}.get(b.before_rule or "", b.before_rule),
            }
        )
        for b in sub.borrowings
    )
    sub_colliding = sub.model_copy(
        update={"branch_rules": colliding_rules, "borrowings": colliding_borrowings}
    )
    eval_rep = evaluate_synthphylo_reconstruction(truth, sub_colliding)
    assert eval_rep.borrowing.relative_stratum_containment_rate == pytest.approx(1.0)

    # --- Defect 5 (part 1): single source of truth for eroding_residue_witness in test_proto_assembly ---
    # Eroding child EROD (drops all final codas) vs conservative CONS (retains CVC codas):
    # - With unaccounted_column_rate > 0.0 -> emits EXACTLY 1 eroding_residue_witness advisory (no duplicate!)
    # - With 100% shared_claims (unaccounted_column_rate == 0.0) -> emits 0 eroding_residue_witness advisories!
    taxa_erod = (
        TaxonSpec(taxon_id="CONS", origin="attested"),
        TaxonSpec(taxon_id="EROD", origin="attested"),
    )
    cids_erod = tuple(f"E{i:02d}" for i in range(1, 13))
    forms_erod: list[InputForm] = []
    for idx, cid in enumerate(cids_erod):
        onset = ["p", "t", "k", "m"][idx % 4]
        vowel = ["a", "i", "u", "o"][idx % 4]
        coda = ["p", "t", "k", "n"][idx % 4]
        forms_erod.append(InputForm(form_id=f"CONS:{cid}:1", taxon_id="CONS", concept_id=cid, segments=(onset, vowel, coda), origin="attested"))
        forms_erod.append(InputForm(form_id=f"EROD:{cid}:1", taxon_id="EROD", concept_id=cid, segments=(onset, vowel), origin="attested"))
    ws_erod = FamilyWorkspace(
        WordlistInput(dataset_id="erod_defect5", taxa=taxa_erod, concept_ids=cids_erod, forms=tuple(forms_erod))
    )
    r_erod_dos = reg.execute(LLMToolCall(call_id="ed", name="survey_node_dossier", arguments={"node_id": "Root"}), ws_erod)  # type: ignore[arg-type]
    assert r_erod_dos.ok and isinstance(r_erod_dos.result, dict)
    erod_full_claims = [
        {
            "pattern_id": p["pattern_id"],
            "proto_segment": next((seg for seg in p["reflexes"] if seg), "p"),
        }
        for p in r_erod_dos.result["disagreeing_patterns"]
    ]
    assert erod_full_claims
    r_erod_unacc = reg.execute(
        LLMToolCall(call_id="eu", name="test_proto_assembly", arguments={"node_id": "Root", "residue_witness_child_id": "EROD"}),
        ws_erod,  # type: ignore[arg-type]
    )
    assert r_erod_unacc.ok and isinstance(r_erod_unacc.result, dict)
    assert r_erod_unacc.result["unaccounted_column_rate"] > 0.0
    eroding_hits = [a for a in r_erod_unacc.result["advisories"] if "eroding_residue_witness" in a]
    assert len(eroding_hits) == 1
    r_erod_zero = reg.execute(
        LLMToolCall(
            call_id="ez",
            name="test_proto_assembly",
            arguments={"node_id": "Root", "residue_witness_child_id": "EROD", "shared_claims": erod_full_claims},
        ),
        ws_erod,  # type: ignore[arg-type]
    )
    assert r_erod_zero.ok and isinstance(r_erod_zero.result, dict)
    assert r_erod_zero.result["unaccounted_column_rate"] == 0.0
    assert not any("eroding_residue_witness" in a for a in r_erod_zero.result["advisories"])

    # --- Defect 5 (part 2): outgoing tonogenesis_coda rule silences unconditioned_prosodic_merger advisory in test_proto_assembly! ---
    taxa_tone = (
        TaxonSpec(taxon_id="TA", origin="attested"),
        TaxonSpec(taxon_id="TB", origin="attested"),
    )
    cids_tone = tuple(f"C{i:03d}" for i in range(1, 13))
    forms_tone: list[InputForm] = []
    for idx, cid in enumerate(cids_tone):
        onset = ["p", "t", "k", "m", "n", "l"][idx % 6]
        vowel = ["a", "i", "u"][idx % 3]
        if idx < 6:
            coda = ["p", "t", "k"][idx % 3]
            sa, sb = (onset, vowel, coda, "⁵⁵"), (onset, vowel, coda, "³³")
        else:
            sa, sb = (onset, vowel, "²¹"), (onset, vowel, "³³")
        forms_tone.append(InputForm(form_id=f"TA:{cid}:1", taxon_id="TA", concept_id=cid, segments=sa, origin="attested"))
        forms_tone.append(InputForm(form_id=f"TB:{cid}:1", taxon_id="TB", concept_id=cid, segments=sb, origin="attested"))
    ws_tone = FamilyWorkspace(
        WordlistInput(dataset_id="tone_defect5", taxa=taxa_tone, concept_ids=cids_tone, forms=tuple(forms_tone))
    )
    r_dos = reg.execute(LLMToolCall(call_id="td", name="survey_node_dossier", arguments={"node_id": "Root", "aligner_kind": "syllable_tier"}), ws_tone)  # type: ignore[arg-type]
    assert r_dos.ok and isinstance(r_dos.result, dict)
    tpats = [p["pattern_id"] for p in r_dos.result["disagreeing_patterns"] if any(s in ("⁵⁵", "²¹", "³³") for s in p["reflexes"])]
    assert len(tpats) >= 2
    tone_claims = [
        {"pattern_id": tpats[0], "proto_segment": "³³", "confidence": 0.9, "rationale": "Checked tone reflex."},
        {"pattern_id": tpats[1], "proto_segment": "³³", "confidence": 0.9, "rationale": "Open tone reflex."},
    ]
    # Before adding outgoing tonogenesis_coda rule: emits EXACTLY 1 unconditioned_prosodic_merger advisory (no duplicate!)
    r_asm_before = reg.execute(
        LLMToolCall(
            call_id="tb",
            name="test_proto_assembly",
            arguments={"node_id": "Root", "aligner_kind": "syllable_tier", "shared_claims": tone_claims},
        ),
        ws_tone,  # type: ignore[arg-type]
    )
    assert r_asm_before.ok and isinstance(r_asm_before.result, dict)
    prosodic_before = [a for a in r_asm_before.result["advisories"] if "unconditioned_prosodic_merger" in a]
    assert len(prosodic_before) == 1

    # After adding outgoing tonogenesis_coda rule: advisory is silenced (0 hits)!
    r_rule = reg.execute(
        LLMToolCall(
            call_id="tr",
            name="edit_branch_rules",
            arguments={
                "rationale": "Register tonogenesis_coda rule explaining checked-coda high tone split.",
                "parent_id": "Root",
                "child_id": "TA",
                "action": "batch_set",
                "rules": [
                    {
                        "rationale": "Checked stop coda conditions high tone ⁵⁵.",
                        "rule_id": "T1",
                        "operation": "tonogenesis_coda",
                        "tier": "tone",
                        "dsl": "{p, t, k} > Ø & TONE:=⁵⁵ / _ #",
                    }
                ],
            },
        ),
        ws_tone,  # type: ignore[arg-type]
    )
    assert r_rule.ok, f"edit_branch_rules failed: {r_rule.error}"
    r_asm_tone = reg.execute(
        LLMToolCall(
            call_id="ta",
            name="test_proto_assembly",
            arguments={
                "node_id": "Root",
                "aligner_kind": "syllable_tier",
                "shared_claims": tone_claims,
            },
        ),
        ws_tone,  # type: ignore[arg-type]
    )
    assert r_asm_tone.ok and isinstance(r_asm_tone.result, dict)
    assert not any("unconditioned_prosodic_merger" in a for a in r_asm_tone.result["advisories"])

    # --- Polish 1: _infer_rule_change_segments slices exact MatchLocation tokens & normalizes 'Ø' ---
    eng = ForwardRuleEngine(candidate_inventory=("p", "b", "a", "ə", "f", "ð"))
    step_multi = eng.apply_rule(eng.parse("p > b / _"), ("p", "a", "p"))
    assert _infer_rule_change_segments(("p", "a", "p"), step_multi.output_segments, step_multi) == ("p", "b")
    step_del = eng.apply_rule(eng.parse("V > Ø / _ #", operation="delete"), ("f", "a", "ð", "a"))
    assert _infer_rule_change_segments(("f", "a", "ð", "a"), step_del.output_segments, step_del) == ("a", "Ø")
    step_epen = eng.apply_rule(eng.parse("Ø > ə / p _ p", operation="epenthesis"), ("p", "p"))
    assert _infer_rule_change_segments(("p", "p"), step_epen.output_segments, step_epen) == ("Ø", "ə")

    # --- Polish 2: Word-boundary boilerplate check allows 'nonetheless' without matching 'none' ---
    is_thin, reason = _check_checklist_quality(
        {
            "ruling_out_untouched_retention": "Language B reflects *t as θ across 12 cognates; nonetheless C117 writes digraph th.",
            "ruling_out_unrecognized_conditioning": "Single isolated spelling in C117 where identical phonological context yields faθa in C001.",
            "ruling_out_borrowing_or_analogy": "Initial f- already reflects Proto_West W1 (*p>f), ruling out borrowing from Proto_East.",
        }
    )
    assert is_thin is False, f"Unexpected boilerplate rejection: {reason}"

    # --- Polish 3: Fast CLI guard rejects blind-workspace-only flags under --mode fixed-tree ---
    parser = build_cli_parser()
    for bad_flag in (
        ["--initial-prior", "A and B form West"],
        ["--live-board"],
        ["--enable-ask-linguist"],
    ):
        parsed_args = parser.parse_args(
            [
                "infer",
                "--mode",
                "fixed-tree",
                "--input",
                "unused.json",
                "--output",
                "unused_out.json",
                "--model",
                "dummy/m",
                *bad_flag,
            ]
        )
        with pytest.raises(ValueError, match="require --mode blind-workspace"):
            _command_infer(parsed_args)


