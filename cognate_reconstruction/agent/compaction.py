"""Smart pre-spill model-written structured compaction, 4-class tool interruptibility, and Shadow-Measure sizing."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, model_validator

from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
)
from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel
from cognate_reconstruction.schemas.workspace import (
    HumanInterventionMessage,
    WorkingBoard,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace

DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS = 400_000
LOCAL_QWEN_WATERMARK_TOKENS = 96_000

DEFAULT_TOOL_BPT = 2.5
MIN_TOOL_BPT = 1.8
MAX_TOOL_BPT = 2.8
TOOL_BPT_EMA_ALPHA = 0.35

MAX_COMPACTION_NOTEBOOK_TOKENS = 3_000

_FORBIDDEN_BOARD_COPY_MARKERS = (
    '"node_rollups"',
    '"topology_ascii"',
    '"focused_branch_rules"',
    "WorkingBoard [rev=",
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class InterruptibilityClass(StrEnum):
    """4-Class tool interruptibility taxonomy governing compaction boundaries (§3.5 & §8.5)."""

    A1 = "A1"  # Milestone mutations: never pre-interrupt < 390.5k; YES post-exec Soft-Zone trigger
    A2 = "A2"  # Incremental mutations: never pre-interrupt < 390.5k; NO Soft-Zone trigger
    B = "B"    # Terminal & HITL: never pre-interrupt; protected by Human-Reply Shield
    C = "C"    # Bulky read-only surveys, verifiers & previews: prime Shadow-Measure pre-spill targets


CLASS_A1_TOOLS: frozenset[str] = frozenset(
    {
        "commit_node_proto_lexicon",
        "set_board_focus",
        "segment_morphemes",
        "realign",
        "dissolve_clade",
        "revert_workspace",
        "compact_context",
    }
)

CLASS_A2_TOOLS: frozenset[str] = frozenset(
    {
        "propose_clade",
        "move_subclade",
        "reroot_tree",
        "edit_branch_rules",
        "mark_borrowing",
        "link_semantic_shift",
        "edit_cognate_clusters",
        "emend_form_orthography",
        "revise_promoted_proto_form",
        "remove_morpheme_pattern",
        "revert_orthography_emendation",
    }
)

CLASS_B_TOOLS: frozenset[str] = frozenset(
    {
        "finalize_reconstruction",
        "ask_linguist",
        "commit_macro_triage",
    }
)

CLASS_C_TOOLS: frozenset[str] = frozenset(
    {
        "read_working_board",
        "read_lexicon_slice",
        "query_workspace_ledger",
        "test_clade_consistency",
        "diagnose_root_asymmetries",
        "verify_branch_derivation",
        "verify_family_derivation",
        "test_rule_cascade",
        "test_sound_law",
        "survey_node_dossier",
        "summarize_correspondences",
        "get_alignments",
        "polarize",
        "test_proto_assembly",
        "check_loan_stratum",
        "inspect_cognate_candidates",
        "inspect_paradigms",
        "inspect_clade_witnesses",
        # Legacy read-only tools also behave as Class C if registered
        "list_concepts",
        "search_forms",
        "list_available_nodes",
        "get_node_reconstruction",
    }
)

STAGED_PREVIEW_CLASS_C_TOOLS: frozenset[str] = frozenset(
    {
        "test_proto_assembly",
        "test_rule_cascade",
        "test_sound_law",
    }
)


def classify_tool_interruptibility(
    tool_name: str,
    arguments: Mapping[str, Any] | None = None,
) -> InterruptibilityClass:
    """Classify any workspace/reconstruction tool call into ``A1``, ``A2``, ``B``, or ``C``."""
    if tool_name == "apply_morpheme_pattern":
        dry_run = True if arguments is None else arguments.get("dry_run", True)
        return InterruptibilityClass.A1 if dry_run is False else InterruptibilityClass.C
    if tool_name in CLASS_A1_TOOLS:
        return InterruptibilityClass.A1
    if tool_name in CLASS_A2_TOOLS:
        return InterruptibilityClass.A2
    if tool_name in CLASS_B_TOOLS:
        return InterruptibilityClass.B
    if tool_name in CLASS_C_TOOLS:
        return InterruptibilityClass.C
    # Default conservatively to C so small unknown/read tools shadow-measure cleanly
    return InterruptibilityClass.C


def is_mutating_tool(
    tool_name: str,
    arguments: Mapping[str, Any] | None = None,
) -> bool:
    """Return True if executing ``(tool_name, arguments)`` mutates workspace state."""
    if tool_name == "compact_context":
        return False
    cls = classify_tool_interruptibility(tool_name, arguments)
    if cls in (InterruptibilityClass.A1, InterruptibilityClass.A2):
        return True
    return tool_name == "finalize_reconstruction"


class CompactionThresholds(WorkbenchModel):
    """Parameterized compaction cutpoints derived from ceiling ``C`` (§3.5)."""

    ceiling_tokens: int = Field(default=DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS, ge=16_384)
    min_compaction_floor: int = Field(ge=1)
    opportunistic_soft_watermark: int = Field(ge=1)
    hard_reserve_watermark: int = Field(ge=1)
    emergency_stop_watermark: int = Field(ge=1)
    deterministic_emergency_trim_guard: int = Field(ge=1)
    deterministic_emergency_trim_target: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_monotonic_order(self) -> CompactionThresholds:
        if not (
            self.min_compaction_floor
            < self.opportunistic_soft_watermark
            < self.hard_reserve_watermark
            < self.emergency_stop_watermark
            < self.deterministic_emergency_trim_guard
            < self.ceiling_tokens
        ):
            raise ValueError(
                "CompactionThresholds must satisfy min_floor < soft < hard < emergency < trim_guard < ceiling; "
                f"got {self.model_dump()}"
            )
        if not (self.deterministic_emergency_trim_target < self.deterministic_emergency_trim_guard):
            raise ValueError(
                "deterministic_emergency_trim_target must be strictly below deterministic_emergency_trim_guard"
            )
        return self


def compute_compaction_thresholds(
    ceiling_tokens: int = DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
) -> CompactionThresholds:
    """Compute all parameterized compaction watermarks from ceiling ``C``.

    At ``C = 400_000`` (default cloud ceiling):
    - ``min_compaction_floor`` = ``120_000`` (``0.30 * C``)
    - ``opportunistic_soft_watermark`` = ``330_000`` (``0.825 * C``)
    - ``hard_reserve_watermark`` = ``388_000`` (``C - max(12_000, int(0.03 * C))``)
    - ``emergency_stop_watermark`` = ``390_500`` (``hard_reserve + 2_500``)
    - ``deterministic_emergency_trim_guard`` = ``394_000`` (``C - 6_000``)
    - ``deterministic_emergency_trim_target`` = ``392_000`` (``C - 8_000``)
    """
    if isinstance(ceiling_tokens, bool) or not isinstance(ceiling_tokens, int) or ceiling_tokens < 16_384:
        raise ValueError(
            f"ceiling_tokens must be an integer >= 16384, got {ceiling_tokens!r}"
        )
    min_floor = int(0.30 * ceiling_tokens)
    soft_wm = int(0.825 * ceiling_tokens)
    if ceiling_tokens >= 80_000:
        reserve = max(12_000, int(0.03 * ceiling_tokens))
        hard_wm = ceiling_tokens - reserve
        emergency_wm = hard_wm + 2_500
        trim_guard = ceiling_tokens - 6_000
        trim_target = ceiling_tokens - 8_000
    else:
        # Proportional scaling for small synthetic test ceilings (16_384..79_999)
        reserve = max(2_048, int(0.10 * ceiling_tokens))
        hard_wm = ceiling_tokens - reserve
        if hard_wm <= soft_wm:
            soft_wm = max(min_floor + 512, int(0.75 * ceiling_tokens))
        grace = max(256, int(reserve * 0.20))
        emergency_wm = hard_wm + grace
        trim_guard = ceiling_tokens - max(512, int(reserve * 0.50))
        if trim_guard <= emergency_wm:
            trim_guard = min(ceiling_tokens - 256, emergency_wm + 256)
        trim_target = max(hard_wm, trim_guard - max(256, int(reserve * 0.25)))
    return CompactionThresholds(
        ceiling_tokens=ceiling_tokens,
        min_compaction_floor=min_floor,
        opportunistic_soft_watermark=soft_wm,
        hard_reserve_watermark=hard_wm,
        emergency_stop_watermark=emergency_wm,
        deterministic_emergency_trim_guard=trim_guard,
        deterministic_emergency_trim_target=trim_target,
    )


class ToolBptState(WorkbenchModel):
    """Checkpoint-serializable online EMA state for conservative tool bytes-per-token estimation."""

    tool_bpt: float = Field(default=DEFAULT_TOOL_BPT, ge=MIN_TOOL_BPT, le=MAX_TOOL_BPT)
    observation_count: int = Field(default=0, ge=0)
    last_delta_tool_bytes: int = Field(default=0, ge=0)
    last_delta_input_tokens: int = Field(default=0, ge=0)


class ToolBptTracker:
    """Online-calibrated conservative ``tool_bpt`` EMA tracker clamped to ``[1.8, 2.8]``."""

    def __init__(
        self,
        state: ToolBptState | None = None,
        *,
        alpha: float = TOOL_BPT_EMA_ALPHA,
    ) -> None:
        initial = state or ToolBptState()
        self._tool_bpt: float = initial.tool_bpt
        self._observation_count: int = initial.observation_count
        self._last_delta_tool_bytes: int = initial.last_delta_tool_bytes
        self._last_delta_input_tokens: int = initial.last_delta_input_tokens
        self._alpha: float = alpha

    @property
    def tool_bpt(self) -> float:
        return self._tool_bpt

    def update(self, delta_tool_bytes: int, delta_input_tokens: int) -> float:
        """Update conservative ``tool_bpt`` EMA from observed turn-over-turn deltas."""
        if delta_tool_bytes <= 0 or delta_input_tokens <= 0:
            return self._tool_bpt
        observed = delta_tool_bytes / float(delta_input_tokens)
        clamped = max(MIN_TOOL_BPT, min(MAX_TOOL_BPT, observed))
        updated = self._alpha * clamped + (1.0 - self._alpha) * self._tool_bpt
        self._tool_bpt = max(MIN_TOOL_BPT, min(MAX_TOOL_BPT, updated))
        self._observation_count += 1
        self._last_delta_tool_bytes = delta_tool_bytes
        self._last_delta_input_tokens = delta_input_tokens
        return self._tool_bpt

    def estimate_tokens(self, payload_bytes: int) -> int:
        if payload_bytes <= 0:
            return 0
        return math.ceil(payload_bytes / self._tool_bpt)

    def estimate_text_tokens(self, text: str) -> int:
        if not text:
            return 0
        return self.estimate_tokens(len(text.encode("utf-8")))

    def state(self) -> ToolBptState:
        return ToolBptState(
            tool_bpt=round(self._tool_bpt, 6),
            observation_count=self._observation_count,
            last_delta_tool_bytes=self._last_delta_tool_bytes,
            last_delta_input_tokens=self._last_delta_input_tokens,
        )


def estimate_notebook_tokens(notebook: CompactionNotebook | Mapping[str, Any] | str) -> int:
    """Conservative ~3 UTF-8 bytes/token estimate enforcing CompactionNotebook <= 3,000 tokens."""
    if isinstance(notebook, CompactionNotebook):
        raw = notebook.model_dump_json().encode("utf-8")
    elif isinstance(notebook, Mapping):
        raw = json.dumps(notebook, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    else:
        raw = notebook.encode("utf-8")
    if not raw:
        return 0
    return math.ceil(len(raw) / 3.0)


class CompactionNotebook(WorkbenchModel):
    """Model-written ephemeral analytical handoff (<= 3,000 tokens; NEVER copies WorkingBoard tables)."""

    rev: int = Field(ge=0)
    active_hypotheses_in_flight: tuple[NonEmptyStr, ...] = ()
    ruled_out_ideas: tuple[NonEmptyStr, ...] = ()
    open_concept_puzzles: tuple[NonEmptyStr, ...] = ()
    immediate_next_steps: tuple[NonEmptyStr, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_notebook_budget_and_non_copying(self) -> CompactionNotebook:
        raw_entries = (
            *self.active_hypotheses_in_flight,
            *self.ruled_out_ideas,
            *self.open_concept_puzzles,
            *self.immediate_next_steps,
        )
        for entry in raw_entries:
            for marker in _FORBIDDEN_BOARD_COPY_MARKERS:
                if marker in entry:
                    raise ValueError(
                        f"CompactionNotebook must not copy WorkingBoard tables verbatim (found {marker!r})"
                    )
        serialized = json.dumps(
            {
                "rev": self.rev,
                "active_hypotheses_in_flight": list(self.active_hypotheses_in_flight),
                "ruled_out_ideas": list(self.ruled_out_ideas),
                "open_concept_puzzles": list(self.open_concept_puzzles),
                "immediate_next_steps": list(self.immediate_next_steps),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        tok = math.ceil(len(serialized.encode("utf-8")) / 3.0)
        if tok > MAX_COMPACTION_NOTEBOOK_TOKENS:
            raise ValueError(
                f"CompactionNotebook exceeds {MAX_COMPACTION_NOTEBOOK_TOKENS} tokens (estimated {tok})"
            )
        return self


def parse_compaction_notebook(
    raw_text: str | None,
    *,
    expected_rev: int,
) -> CompactionNotebook:
    """Parse and strictly validate a model-authored JSON CompactionNotebook."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Compaction response content is empty")
    text = raw_text.strip()
    candidate_json = text
    if not text.startswith("{"):
        fence_match = _JSON_FENCE_RE.search(text)
        if fence_match is not None:
            candidate_json = fence_match.group(1)
        else:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end > start:
                candidate_json = text[start : end + 1]
    data = json.loads(candidate_json)
    if not isinstance(data, dict):
        raise ValueError("CompactionNotebook JSON must be an object")
    if "rev" not in data:
        data["rev"] = expected_rev
    notebook = CompactionNotebook.model_validate_json(json.dumps(data))
    if notebook.rev != expected_rev:
        notebook = notebook.model_copy(update={"rev": expected_rev})
    return notebook


def build_deterministic_fallback_notebook(
    workspace: FamilyWorkspace,
    *,
    handles: ActiveRuntimeHandles,
    recent_assistant_texts: Sequence[str] = (),
    reason: str = "fallback",
) -> CompactionNotebook:
    """Deterministic Python fallback handoff when Phase-A LLM compaction fails or truncates."""
    snap = workspace.current_snapshot
    active_hyps: list[str] = []
    if handles.live_hypothesis_ids:
        active_hyps.append(
            f"Live stored hypothesis handles: {', '.join(handles.live_hypothesis_ids[:8])}."
        )
    if snap.active_focus_node_ids:
        active_hyps.append(
            f"Active focus nodes at rev={snap.rev}: {', '.join(snap.active_focus_node_ids)}."
        )
    for snippet in recent_assistant_texts[-2:]:
        cleaned = " ".join(snippet.split())
        if cleaned:
            truncated = cleaned[:220] + ("…" if len(cleaned) > 220 else "")
            if not any(m in truncated for m in _FORBIDDEN_BOARD_COPY_MARKERS):
                active_hyps.append(f"Recent reasoning excerpt: {truncated}")

    ruled_out = tuple(
        f"{rec.archive_id} {rec.dissolved_node_id}({','.join(rec.member_children)}): "
        f"{rec.conflict_evidence_summary[:120]}"
        for rec in snap.archived_clades[-5:]
    )
    open_puzzles: list[str] = []
    if handles.open_residual_concept_ids:
        open_puzzles.append(
            f"Open residual concepts ({len(handles.open_residual_concept_ids)}): "
            f"{', '.join(handles.open_residual_concept_ids[:12])}."
        )
    unresolved_loans = [
        b.form_id
        for b in snap.borrowings.values()
        if b.status == "borrowed" and b.donor == "?"
    ]
    if unresolved_loans:
        open_puzzles.append(
            f"Unresolved donor='?' quarantined loans: {', '.join(sorted(unresolved_loans)[:10])}."
        )

    next_steps = (
        f"Resume comparative reconstruction from rev={snap.rev} using the Python-appended "
        f"WorkingBoard and ActiveRuntimeHandles (deterministic fallback due to {reason}).",
    )
    return CompactionNotebook(
        rev=snap.rev,
        active_hypotheses_in_flight=tuple(active_hyps[:6]),
        ruled_out_ideas=ruled_out,
        open_concept_puzzles=tuple(open_puzzles[:6]),
        immediate_next_steps=next_steps,
    )


class ActiveRuntimeHandles(WorkbenchModel):
    """Deterministic Python-persisted live handles injected into Msg 3 post-compaction."""

    live_hypothesis_ids: tuple[NonEmptyStr, ...] = ()
    active_segmentation_overlay_id: NonEmptyStr | None = None
    active_alignment_overlay_id: NonEmptyStr | None = None
    validation_call_ids: dict[str, NonEmptyStr] = Field(default_factory=dict)
    open_residual_concept_ids: tuple[NonEmptyStr, ...] = ()


class CompactionTelemetry(WorkbenchModel):
    """Compaction counters persisted in FamilyCheckpoint v4.0 and session telemetry."""

    soft_compaction_count: int = Field(default=0, ge=0)
    prespill_compaction_count: int = Field(default=0, ge=0)
    emergency_compaction_count: int = Field(default=0, ge=0)
    voluntary_compaction_count: int = Field(default=0, ge=0)
    deterministic_emergency_trim_count: int = Field(default=0, ge=0)
    last_compaction_turn: int | None = Field(default=None, ge=1)
    tokens_reclaimed_total: int = Field(default=0, ge=0)

    @property
    def total_compactions(self) -> int:
        return (
            self.soft_compaction_count
            + self.prespill_compaction_count
            + self.emergency_compaction_count
            + self.voluntary_compaction_count
        )


class DeferredToolOutcome(WorkbenchModel):
    """Single deferred tool outcome attached to Section (4) of post-compaction Msg 3."""

    call_id: NonEmptyStr
    tool_name: NonEmptyStr
    status: Literal["delivered", "pointer_to_board", "cancelled_hitl", "error"]
    payload: Any = None
    note: str | None = None


def build_deferred_tool_stub(call: LLMToolCall) -> str:
    """Build the ~35-token provider-safe TOOL stub closing a deferred call_id in Phase A."""
    return json.dumps(
        {
            "deferred_for_compaction": True,
            "tool": call.name,
            "call_id": call.call_id,
            "note": (
                "Output deferred until immediately after compaction; summarize "
                "state up to this call and do not re-call."
            ),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def build_compaction_request_prompt(
    workspace: FamilyWorkspace,
    *,
    reason: str,
    deferred_calls: Sequence[LLMToolCall],
    thresholds: CompactionThresholds,
) -> str:
    """Build the Phase-A [COMPACTION_REQUEST] USER prompt (attempt 0 uses KV-cache-safe tool_choice='auto')."""
    deferred_summary = (
        ", ".join(f"{c.name}({c.call_id})" for c in deferred_calls)
        if deferred_calls
        else "none"
    )
    return (
        f"[COMPACTION_REQUEST rev={workspace.rev} reason={reason} "
        f"ceiling={thresholds.ceiling_tokens}]\n"
        "CRITICAL: Context compaction is running now. DO NOT CALL ANY TOOLS on this turn — "
        "emit plain JSON text ONLY (zero tool calls). Respond with a single "
        f"JSON object matching CompactionNotebook (<= {MAX_COMPACTION_NOTEBOOK_TOKENS} tokens) "
        "containing ONLY your ephemeral analytical state not already persisted on WorkingBoard:\n"
        "{\n"
        f'  "rev": {workspace.rev},\n'
        '  "active_hypotheses_in_flight": ["..."],\n'
        '  "ruled_out_ideas": ["..."],\n'
        '  "open_concept_puzzles": ["..."],\n'
        '  "immediate_next_steps": ["..."]\n'
        "}\n"
        "STRICT RULES:\n"
        "1. Do NOT copy WorkingBoard tables (node_rollups, topology_ascii, focused_branch_rules) "
        "— Python deterministically appends WorkingBoard [rev=R], ActiveRuntimeHandles, and "
        "verbatim HumanInterventionsLog immediately after this turn.\n"
        f"2. Deferred tool calls ({deferred_summary}) will be auto-delivered immediately in the "
        "next message; do NOT re-issue them.\n"
        "3. Keep internal thinking brief (<= 400 tokens) — do not re-derive forms during "
        "compaction; emit the CompactionNotebook JSON immediately.\n"
        "4. FINAL REMINDER: Do NOT invoke any tools on this compaction turn; return ONLY the "
        "CompactionNotebook JSON object as text."
    )


def build_post_compaction_messages(
    *,
    system_message: LLMMessage,
    initial_user_message: LLMMessage,
    notebook: CompactionNotebook,
    working_board: WorkingBoard,
    handles: ActiveRuntimeHandles,
    human_interventions_log: Sequence[HumanInterventionMessage],
    auto_delivered_results: Sequence[DeferredToolOutcome] = (),
) -> list[LLMMessage]:
    """Build the atomic 4-message post-compaction prompt: SYSTEM -> USER -> ASSISTANT -> USER.

    Guarantees strict role alternation and zero synthetic ASSISTANT(tool_calls) replay so
    Gemini 3 thought_signature, Gemma 4 ReasoningHistory, Anthropic thinking, and OpenAI
    wire protocols stay 100% compliant.
    """
    if system_message.role is not MessageRole.SYSTEM:
        raise ValueError("Msg 0 must have role SYSTEM")
    if initial_user_message.role is not MessageRole.USER:
        raise ValueError("Msg 1 must have role USER")

    msg2_assistant = LLMMessage(
        role=MessageRole.ASSISTANT,
        content=notebook.model_dump_json(),
        tool_calls=(),
    )

    sections: list[str] = [
        f"### (1) WorkingBoard [rev={working_board.rev}]\n"
        + working_board.model_dump_json(),
        "### (2) ActiveRuntimeHandles\n" + handles.model_dump_json(),
    ]

    if human_interventions_log:
        hitl_blocks = [
            f"[HUMAN_LINGUIST_INTERVENTION id={msg.intervention_id} "
            f"source={msg.source}"
            + (
                f" rev={msg.delivered_at_rev}"
                if msg.delivered_at_rev is not None
                else ""
            )
            + f"]\n{msg.text}"
            for msg in human_interventions_log
        ]
        sections.append(
            "### (3) Verbatim HumanInterventionsLog\n" + "\n\n".join(hitl_blocks)
        )
    else:
        sections.append("### (3) Verbatim HumanInterventionsLog\n[]")

    if auto_delivered_results:
        rendered_items: list[str] = []
        for outcome in auto_delivered_results:
            if outcome.status == "pointer_to_board":
                rendered_items.append(
                    json.dumps(
                        {
                            "call_id": outcome.call_id,
                            "tool": outcome.tool_name,
                            "status": "pointer_to_board",
                            "note": outcome.note
                            or f"Satisfied directly by Section (1) WorkingBoard [rev={working_board.rev}] above.",
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
            elif outcome.status == "cancelled_hitl":
                rendered_items.append(
                    json.dumps(
                        {
                            "call_id": outcome.call_id,
                            "tool": outcome.tool_name,
                            "status": "cancelled_due_to_mid_compaction_human_intervention",
                            "note": outcome.note
                            or (
                                "Deferred mutating call was cancelled because a human linguist "
                                "intervened during compaction; review Section (3) and re-decide."
                            ),
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
            else:
                rendered_items.append(
                    json.dumps(
                        {
                            "call_id": outcome.call_id,
                            "tool": outcome.tool_name,
                            "status": outcome.status,
                            "result": outcome.payload,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
        sections.append(
            "### (4) [AUTO_DELIVERED_QUEUED_TOOL_RESULTS]\n"
            + "\n".join(rendered_items)
        )

    msg3_user = LLMMessage(
        role=MessageRole.USER,
        content="\n\n".join(sections),
    )
    return [system_message, initial_user_message, msg2_assistant, msg3_user]


def apply_deterministic_emergency_trim(
    prompt_messages: list[LLMMessage],
    *,
    current_tokens: int,
    thresholds: CompactionThresholds,
    tool_bpt: float = DEFAULT_TOOL_BPT,
    tool_call_args_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[int, int]:
    """Last-resort safety net at >= 394,000 tokens: stub 1-2 oldest heavy TOOL messages.

    Reuses ``_build_read_only_compaction_stub`` from ``agent/orchestrator.py`` so compaction
    input strictly stays below ``deterministic_emergency_trim_target`` (``392,000`` at ``400k``).
    Returns ``(stubbed_count, estimated_tokens_saved)``.
    """
    if current_tokens < thresholds.deterministic_emergency_trim_guard:
        return 0, 0

    from cognate_reconstruction.agent.orchestrator import (
        _ToolResultRecord,
        _build_read_only_compaction_stub,
    )

    args_map = tool_call_args_by_id or {}
    # Find oldest heavy live TOOL messages (preserving newest 2 messages untouched)
    candidates: list[tuple[int, int, LLMMessage]] = []
    limit_idx = max(0, len(prompt_messages) - 2)
    for idx in range(limit_idx):
        msg = prompt_messages[idx]
        if msg.role is not MessageRole.TOOL or not msg.content:
            continue
        if '"compacted":true' in msg.content or '"deferred_for_compaction":true' in msg.content:
            continue
        byte_len = len(msg.content.encode("utf-8"))
        if byte_len >= 1024:
            candidates.append((idx, byte_len, msg))

    # Oldest first among heavy TOOL messages (stub 1-2 heavy messages until < trim_target)
    stubbed = 0
    saved_tokens = 0
    estimated_now = current_tokens
    for idx, old_bytes, msg in candidates:
        if estimated_now < thresholds.deterministic_emergency_trim_target:
            break
        call_id = msg.tool_call_id or f"tool-{idx}"
        tool_name = msg.name or "tool"
        call_args = dict(args_map.get(call_id, {}))
        arg_sha = hashlib.sha256(
            json.dumps(call_args, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        record = _ToolResultRecord(
            index=idx,
            call_id=call_id,
            name=tool_name,
            arguments=call_args,
        )
        stub_dict = _build_read_only_compaction_stub(record, msg.content or "", arg_sha)
        stub_dict["compaction_kind"] = "deterministic_emergency_trim"
        stub_json = json.dumps(stub_dict, ensure_ascii=False, separators=(",", ":"))
        new_bytes = len(stub_json.encode("utf-8"))
        if new_bytes >= old_bytes:
            continue
        prompt_messages[idx] = msg.model_copy(update={"content": stub_json})
        delta_tok = math.ceil((old_bytes - new_bytes) / max(MIN_TOOL_BPT, tool_bpt))
        saved_tokens += delta_tok
        estimated_now = max(0, estimated_now - delta_tok)
        stubbed += 1

    return stubbed, saved_tokens


__all__ = [
    "ActiveRuntimeHandles",
    "CLASS_A1_TOOLS",
    "CLASS_A2_TOOLS",
    "CLASS_B_TOOLS",
    "CLASS_C_TOOLS",
    "CompactionNotebook",
    "CompactionTelemetry",
    "CompactionThresholds",
    "DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS",
    "DEFAULT_TOOL_BPT",
    "DeferredToolOutcome",
    "InterruptibilityClass",
    "LOCAL_QWEN_WATERMARK_TOKENS",
    "MAX_COMPACTION_NOTEBOOK_TOKENS",
    "MAX_TOOL_BPT",
    "MIN_TOOL_BPT",
    "STAGED_PREVIEW_CLASS_C_TOOLS",
    "TOOL_BPT_EMA_ALPHA",
    "ToolBptState",
    "ToolBptTracker",
    "apply_deterministic_emergency_trim",
    "build_compaction_request_prompt",
    "build_deferred_tool_stub",
    "build_deterministic_fallback_notebook",
    "build_post_compaction_messages",
    "classify_tool_interruptibility",
    "compute_compaction_thresholds",
    "estimate_notebook_tokens",
    "is_mutating_tool",
    "parse_compaction_notebook",
]
