"""Opt-in ``ask_linguist`` HITL tool (strictly unregistered when ``enable_ask_linguist=False``).

Follows §8.4 strictly:
- Default ``enable_ask_linguist=False``: unregistered from ``default_workspace_tool_registry``
  (0 schema tokens; impossible to invoke on blind autonomous benchmarks).
- When ``enable_ask_linguist=True``: registered as Class B (rationale-first key #1) with
  three hard anti-overuse guardrails:
  1. Hard session cap (``max_ask_linguist_calls: int = 3``),
  2. Cooldown between calls (``min_turns_between_asks: int = 5``),
  3. Blocked on Turn 1-2 or before initial survey/correspondence inspection tools have run.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.hitl.intervention import (
    AskLinguistAnswer,
    AskLinguistPrompt,
    InterventionQueue,
)
from cognate_reconstruction.schemas.common import (
    MinLen12Str,
    MinLen16Str,
    MinLen24Str,
    NonEmptyStr,
    WorkbenchModel,
    order_json_schema_properties,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace

AskLinguistQuestionCategory = Literal[
    "root_polarization_tie",
    "crossing_dialect_continuum",
    "ambiguous_orthography",
    "semantic_shift_direction",
    "contact_history",
]

DEFAULT_MAX_ASK_LINGUIST_CALLS = 3
DEFAULT_MIN_TURNS_BETWEEN_ASKS = 5
MIN_TURN_FOR_ASK_LINGUIST = 3

INITIAL_SURVEY_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "survey_node_dossier",
        "summarize_correspondences",
        "get_alignments",
        "polarize",
        "test_clade_consistency",
        "diagnose_root_asymmetries",
        "inspect_cognate_candidates",
        "check_loan_stratum",
        "inspect_paradigms",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class AskLinguistArgs(WorkbenchModel):
    """Opt-in tool (ONLY registered when ``enable_ask_linguist=True``) for genuinely underdetermined choices."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "what_was_checked_already",
                "question_category",
                "candidate_options",
                "question",
            )
        )
    )

    rationale: MinLen16Str = Field(
        description="Strictly key #1: why internal comparative data cannot resolve this tie on its own.",
    )
    what_was_checked_already: MinLen24Str = Field(
        description="Concrete tools, correspondence patterns (P*/U*), and diagnostics already exhausted first.",
    )
    question_category: AskLinguistQuestionCategory = Field(
        description="Narrow category of genuine historical underdetermination.",
    )
    candidate_options: tuple[NonEmptyStr, ...] = Field(
        min_length=2,
        max_length=5,
        description="2 to 5 distinct candidate hypotheses for the human linguist to choose or comment on.",
    )
    question: MinLen12Str = Field(
        description="Targeted, concise question for the human historical linguist.",
    )

    @model_validator(mode="after")
    def _validate_distinct_options(self) -> AskLinguistArgs:
        if len(set(self.candidate_options)) != len(self.candidate_options):
            raise ValueError(
                f"candidate_options must contain distinct entries, got {self.candidate_options!r}"
            )
        return self


class AskLinguistResult(WorkbenchModel):
    """Structured human linguist response returned by ``ask_linguist``."""

    rev: int = Field(ge=0)
    intervention_id: NonEmptyStr
    timestamp_utc: NonEmptyStr
    question_category: AskLinguistQuestionCategory
    question: NonEmptyStr
    candidate_options: tuple[NonEmptyStr, ...]
    human_reply: NonEmptyStr
    selected_option_index: int | None = None
    ask_calls_used: int = Field(ge=1)
    ask_calls_remaining: int = Field(ge=0)
    summary: NonEmptyStr


def _resolve_workspace(context: Any) -> FamilyWorkspace:
    if isinstance(context, FamilyWorkspace):
        return context
    workspace = getattr(context, "workspace", None)
    if isinstance(workspace, FamilyWorkspace):
        return workspace
    raise TypeError(
        "ask_linguist requires a FamilyWorkspace or session context exposing .workspace"
    )


def ask_linguist(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> AskLinguistResult:
    """Ask the human linguist one focused question under strict anti-overuse guardrails."""
    del call_id
    args = AskLinguistArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)

    current_turn = int(getattr(context, "current_turn", 0))
    max_calls = int(getattr(context, "max_ask_linguist_calls", DEFAULT_MAX_ASK_LINGUIST_CALLS))
    min_cooldown = int(
        getattr(context, "min_turns_between_asks", DEFAULT_MIN_TURNS_BETWEEN_ASKS)
    )
    calls_used = int(getattr(context, "ask_linguist_calls_used", 0))
    last_ask_turn = getattr(context, "last_ask_linguist_turn", None)
    survey_called = set(getattr(context, "initial_survey_tools_called", ()))

    # Guardrail 3: Blocked on Turn 1-2 or before any initial survey/correspondence inspection!
    if current_turn < MIN_TURN_FOR_ASK_LINGUIST or not survey_called:
        raise ToolInputError(
            "ask_linguist is blocked on Turns 1-2 and before initial correspondence/survey inspection "
            f"(current_turn={current_turn}, initial_survey_tools_called={sorted(survey_called)}).",
            code="ask-linguist-too-early",
            remediation=(
                "Run initial survey/correspondence tools (survey_node_dossier, "
                "summarize_correspondences, get_alignments, diagnose_root_asymmetries) and "
                f"wait until turn >= {MIN_TURN_FOR_ASK_LINGUIST} before calling ask_linguist."
            ),
        )

    # Guardrail 1: Hard session budget cap (default 3 calls per session)
    if calls_used >= max_calls:
        raise ToolInputError(
            f"ask_linguist session budget exhausted ({calls_used}/{max_calls} calls used).",
            code="ask-linguist-budget-exhausted",
            remediation=(
                "Proceed autonomously using comparative evidence or honestly declare residual "
                "underdetermination (e.g. declare_root_ambiguous=True)."
            ),
        )

    # Guardrail 2: Cooldown between calls (default 5 turns)
    if last_ask_turn is not None and (current_turn - int(last_ask_turn)) < min_cooldown:
        remaining = min_cooldown - (current_turn - int(last_ask_turn))
        raise ToolInputError(
            f"ask_linguist cooldown active: last asked on turn {last_ask_turn}, current turn "
            f"{current_turn} (min_turns_between_asks={min_cooldown}; wait {remaining} more turn(s)).",
            code="ask-linguist-cooldown",
            remediation=(
                f"Continue comparative analysis for at least {remaining} more turn(s) before "
                "asking another question."
            ),
        )

    prompt = AskLinguistPrompt(
        question_category=args.question_category,
        rationale=args.rationale,
        what_was_checked_already=args.what_was_checked_already,
        candidate_options=args.candidate_options,
        question=args.question,
    )

    # Emit typed ask_linguist_waiting event with current WorkingBoard before awaiting reply
    workspace.emit_event(
        "ask_linguist_waiting",
        tool_name="ask_linguist",
        summary=f"Waiting for human linguist on {args.question_category}: {args.question}",
        board=workspace._live_board_for_event(),
        payload_excerpt={
            "question_category": args.question_category,
            "question": args.question,
            "candidate_options": list(args.candidate_options),
            "what_was_checked_already": args.what_was_checked_already,
            "rationale": args.rationale,
        },
    )

    responder = getattr(context, "ask_linguist_responder", None)
    queue: InterventionQueue | None = getattr(context, "intervention_queue", None)
    raw_answer: AskLinguistAnswer | str | None = None
    if responder is not None:
        raw_answer = responder(prompt)
    elif queue is not None:
        raw_answer = queue.wait_for_ask_linguist_answer(prompt)
    else:
        raise ToolInputError(
            "ask_linguist is enabled but neither ask_linguist_responder nor InterventionQueue is configured.",
            code="ask-linguist-unavailable",
            remediation="Configure ask_linguist_responder or InterventionQueue in interactive mode.",
        )

    if isinstance(raw_answer, AskLinguistAnswer):
        answer_obj = raw_answer
    elif isinstance(raw_answer, str) and raw_answer.strip():
        answer_obj = AskLinguistAnswer(
            text=raw_answer.strip(),
            selected_option_index=None,
            timestamp_utc=_utc_now_iso(),
        )
    else:
        raise ToolInputError(
            "Human linguist responder returned an empty answer.",
            code="ask-linguist-unavailable",
            remediation="Provide a non-empty answer string or AskLinguistAnswer.",
        )

    new_calls_used = calls_used + 1
    if hasattr(context, "ask_linguist_calls_used"):
        context.ask_linguist_calls_used = new_calls_used
    if hasattr(context, "last_ask_linguist_turn"):
        context.last_ask_linguist_turn = current_turn

    intervention_id = workspace.id_allocator.next_intervention_id()
    if queue is not None:
        queue.observe_id(intervention_id)
    return AskLinguistResult(
        rev=workspace.rev,
        intervention_id=intervention_id,
        timestamp_utc=answer_obj.timestamp_utc,
        question_category=args.question_category,
        question=args.question,
        candidate_options=args.candidate_options,
        human_reply=answer_obj.text,
        selected_option_index=answer_obj.selected_option_index,
        ask_calls_used=new_calls_used,
        ask_calls_remaining=max(0, max_calls - new_calls_used),
        summary=(
            f"Human linguist replied ({intervention_id}; {new_calls_used}/{max_calls} asks used): "
            f"{answer_obj.text}"
        ),
    )


def ask_linguist_tool_spec() -> ToolSpec:
    """Return the opt-in ``ToolSpec`` for ``ask_linguist`` (Class B, rationale key #1)."""
    return ToolSpec(
        name="ask_linguist",
        description=(
            "Opt-in interactive tool (ONLY available when --enable-ask-linguist is set) for "
            "genuinely underdetermined ties after exhausting comparative tools. Strictly guarded "
            "by a session cap (default 3), 5-turn cooldown, and Turn >= 3 post-survey gate."
        ),
        args_model=AskLinguistArgs,
        handler=ask_linguist,
    )


def register_ask_linguist_tool(registry: ToolRegistry) -> ToolRegistry:
    """Register opt-in ``ask_linguist`` into ``registry``."""
    registry.register(ask_linguist_tool_spec())
    return registry


__all__ = [
    "AskLinguistArgs",
    "AskLinguistQuestionCategory",
    "AskLinguistResult",
    "DEFAULT_MAX_ASK_LINGUIST_CALLS",
    "DEFAULT_MIN_TURNS_BETWEEN_ASKS",
    "INITIAL_SURVEY_TOOL_NAMES",
    "MIN_TURN_FOR_ASK_LINGUIST",
    "ask_linguist",
    "ask_linguist_tool_spec",
    "register_ask_linguist_tool",
]
