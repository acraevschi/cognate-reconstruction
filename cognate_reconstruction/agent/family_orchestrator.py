"""Continuous family-wide session orchestrator over FamilyWorkspace with pre-spill structured compaction."""

from __future__ import annotations

import copy
import json
import math
import statistics
import time
import uuid
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from cognate_reconstruction.agent.compaction import (
    DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
    STAGED_PREVIEW_CLASS_C_TOOLS,
    ActiveRuntimeHandles,
    CompactionNotebook,
    CompactionTelemetry,
    CompactionThresholds,
    DeferredToolOutcome,
    InterruptibilityClass,
    ToolBptState,
    ToolBptTracker,
    apply_deterministic_emergency_trim,
    build_compaction_request_prompt,
    build_deferred_tool_stub,
    build_deterministic_fallback_notebook,
    build_post_compaction_messages,
    classify_tool_interruptibility,
    compute_compaction_thresholds,
    is_mutating_tool,
    parse_compaction_notebook,
)
from cognate_reconstruction.agent.error_codes import (
    ToolErrorCategory,
    classify_tool_error_code,
)
from cognate_reconstruction.agent.instructions import (
    load_family_workspace_instructions,
)
from cognate_reconstruction.agent.orchestrator import (
    AgentLoopLimitError,
    AgentOrchestrator,
    ProtocolStallError,
    RunBudgetExceeded,
    RunCancelled,
    _MessageLog,
    _estimate_prompt_tokens,
    _format_provider_retry_reason,
    _message_utf8_bytes,
    validate_unknown_cost_reserve_usd,
)
from cognate_reconstruction.agent.providers.protocol import LLMProvider
from cognate_reconstruction.agent.providers.errors import (
    ProviderError,
    normalized_provider_error,
)
from cognate_reconstruction.agent.providers.litellm_provider import (
    strip_model_control_markup,
)
from cognate_reconstruction.agent.request_journal import (
    USAGE_RECORDED_EVENT,
    RequestJournal,
    reconcile_resume_usage,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    LLMToolDefinition,
    MessageRole,
    ProviderResponse,
    ProviderUsage,
    SessionUsageTotals,
    ToolError,
    ToolExecutionResult,
)
from cognate_reconstruction.agent.tools.ask_linguist import (
    DEFAULT_MAX_ASK_LINGUIST_CALLS,
    DEFAULT_MIN_TURNS_BETWEEN_ASKS,
    INITIAL_SURVEY_TOOL_NAMES,
)
from cognate_reconstruction.agent.tools.registry import ToolRegistry
from cognate_reconstruction.agent.tools.workspace_tools import (
    CompactContextArgs,
    default_workspace_tool_registry,
    format_forms_grid_row,
)
from cognate_reconstruction.hitl.events import WorkspaceEventBus
from cognate_reconstruction.hitl.intervention import (
    AskLinguistResponder,
    InterventionQueue,
)
from cognate_reconstruction.hitl.ui_trace import UITraceWriter
from cognate_reconstruction.phonology.features import (
    STRESS_MARKS,
    is_tone_token,
    strip_stress_from_segments,
)
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    NonEmptyStr,
    WorkbenchModel,
)
from cognate_reconstruction.schemas.workspace import (
    HumanInterventionMessage,
    WorkingBoard,
)
from cognate_reconstruction.workspace.state import EventListener, FamilyWorkspace

DEFAULT_FAMILY_MAX_TURNS = 120
DEFAULT_FAMILY_MAX_TOOL_CALLS = 320
DEFAULT_MAX_INLINE_LEXICON_TOKENS = 45_000
DEFAULT_FAMILY_SYSTEM_INSTRUCTIONS: str = load_family_workspace_instructions()

HitlDrainFn = Callable[[], Sequence[HumanInterventionMessage]]


def parse_optional_session_limit(
    value: int | str | None,
    *,
    name: str,
) -> int | None:
    """Parse unified session limits accepting positive ints or ``0`` / ``'none'`` -> ``None``."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative integer or 'none'")
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped in {"none", "unlimited", "0"}:
            return None
        try:
            parsed = int(stripped)
        except ValueError as error:
            raise ValueError(
                f"{name} must be a non-negative integer or 'none', got {value!r}"
            ) from error
    else:
        parsed = int(value)
    if parsed < 0:
        raise ValueError(f"{name} must be >= 0 (0 or 'none' removes the cap)")
    return None if parsed == 0 else parsed


def _default_max_retry_seconds_for_provider(provider: Any) -> float:
    raw_kwargs = getattr(provider, "completion_kwargs", None)
    raw_timeout = raw_kwargs.get("timeout") if isinstance(raw_kwargs, Mapping) else None
    try:
        provider_timeout = (
            float(raw_timeout)
            if raw_timeout is not None and not isinstance(raw_timeout, bool)
            else 0.0
        )
    except (TypeError, ValueError):
        provider_timeout = 0.0
    if not math.isfinite(provider_timeout) or provider_timeout < 0.0:
        provider_timeout = 0.0
    return max(300.0, provider_timeout)


def resolve_family_session_budgets(
    *,
    max_turns: int | str | None = None,
    max_turns_explicit: bool = False,
    max_tool_calls: int | str | None = None,
    max_tool_calls_explicit: bool = False,
    max_total_cost_usd: float | None = None,
    max_run_seconds: float | None = None,
) -> tuple[int | None, int | None]:
    """Resolve unified family-session defaults (`max_turns=120`, `max_tool_calls=320`).

    When ``max_total_cost_usd`` or ``max_run_seconds`` is supplied and ``max_turns`` was
    not explicitly pinned by the operator, ``max_turns`` defaults to ``None`` so cost/wall
    budgets govern long sessions without artificial turn cutoffs.
    """
    if max_turns_explicit:
        resolved_turns = parse_optional_session_limit(max_turns, name="--max-turns")
    elif max_total_cost_usd is not None or max_run_seconds is not None:
        resolved_turns = None
    elif max_turns is not None:
        resolved_turns = parse_optional_session_limit(max_turns, name="--max-turns")
    else:
        resolved_turns = DEFAULT_FAMILY_MAX_TURNS

    if max_tool_calls_explicit:
        resolved_calls = parse_optional_session_limit(
            max_tool_calls, name="--max-tool-calls"
        )
    elif max_tool_calls is not None:
        resolved_calls = parse_optional_session_limit(
            max_tool_calls, name="--max-tool-calls"
        )
    else:
        resolved_calls = DEFAULT_FAMILY_MAX_TOOL_CALLS

    return resolved_turns, resolved_calls


def _build_batch_aborted_payload(message: str) -> str:
    """Serialize a standard synthetic ``BatchAbortedError`` tool response payload."""
    return ToolExecutionResult(
        ok=False,
        result=None,
        error=ToolError(
            error_type="BatchAbortedError",
            code="batch-aborted",
            message=message,
        ),
    ).model_dump_json()


def _heal_trailing_partial_tool_batch_detail(
    msg_list: list[LLMMessage],
) -> tuple[list[LLMToolCall], int]:
    """Internal helper returning ``(missing_calls, repaired_count)`` for trailing partial batches."""
    if not msg_list:
        return [], 0
    k = len(msg_list) - 1
    while k >= 0 and msg_list[k].role is MessageRole.TOOL:
        k -= 1
    if k < 0:
        return [], 0
    assistant_msg = msg_list[k]
    if assistant_msg.role is not MessageRole.ASSISTANT or not assistant_msg.tool_calls:
        return [], 0

    expected_calls = assistant_msg.tool_calls
    expected_ids = [c.call_id for c in expected_calls]
    tail_tools = msg_list[k + 1 :]
    existing_by_id: dict[str, LLMMessage] = {}
    for msg in tail_tools:
        if msg.tool_call_id and msg.tool_call_id not in existing_by_id:
            existing_by_id[msg.tool_call_id] = msg

    tail_ids = [m.tool_call_id for m in tail_tools]
    missing_calls = [c for c in expected_calls if c.call_id not in existing_by_id]
    if not missing_calls and tail_ids == expected_ids:
        return [], 0

    heal_payload = _build_batch_aborted_payload(
        "Tool call was not executed before session interruption; re-issue on this turn if still needed."
    )
    if tail_ids == expected_ids[: len(tail_ids)]:
        for rem_call in missing_calls:
            msg_list.append(
                LLMMessage(
                    role=MessageRole.TOOL,
                    content=heal_payload,
                    tool_call_id=rem_call.call_id,
                    name=rem_call.name,
                )
            )
        return list(missing_calls), len(missing_calls)

    # Non-prefix partial/out-of-order tail: rebuild exact tool_calls order preserving existing responses.
    rebuilt_tail: list[LLMMessage] = []
    for call in expected_calls:
        existing = existing_by_id.get(call.call_id)
        if existing is not None:
            rebuilt_tail.append(existing)
        else:
            rebuilt_tail.append(
                LLMMessage(
                    role=MessageRole.TOOL,
                    content=heal_payload,
                    tool_call_id=call.call_id,
                    name=call.name,
                )
            )
    msg_list[k + 1 :] = rebuilt_tail
    return list(missing_calls), max(len(missing_calls), 1)


def _heal_trailing_partial_tool_batch_calls(
    msg_list: list[LLMMessage],
) -> list[LLMToolCall]:
    """Repair an incomplete trailing tool batch in place and return strictly the missing calls."""
    missing_calls, _ = _heal_trailing_partial_tool_batch_detail(msg_list)
    return missing_calls


def _heal_trailing_partial_tool_batch(msg_list: list[LLMMessage]) -> int:
    """Repair an incomplete trailing ``ASSISTANT(tool_calls) + TOOL*`` turn in place.

    Preserves any existing trailing ``TOOL`` messages that already form a prefix of
    ``assistant.tool_calls`` (keeping KV-cache prefixes intact) and appends synthetic
    ``batch-aborted`` ``TOOL`` closures for all missing ``call_id``s.
    Returns the number of synthetic closures appended (or repaired).
    """
    _, repaired_count = _heal_trailing_partial_tool_batch_detail(msg_list)
    return repaired_count


def _estimate_inline_lexicon_tokens(text: str) -> int:
    """Conservative UTF-8 byte estimate (utf8_bytes / 2.6) for inline ``[FORMS_GRID]`` budgeting."""
    if not text:
        return 0
    return math.ceil(len(text.encode("utf-8")) / 2.6)


def _extract_non_default_form_meta(form: Any) -> dict[str, Any]:
    """Return sparse non-default metadata dict for one ``InputForm`` (empty on default attested forms)."""
    meta: dict[str, Any] = {}
    if form.origin != "attested":
        meta["origin"] = form.origin
    if form.pos is not None:
        meta["pos"] = form.pos
    if form.candidate_rank is not None:
        meta["candidate_rank"] = form.candidate_rank
    if form.confidence is not None:
        meta["confidence"] = form.confidence
    if form.ambiguous_slots:
        meta["ambiguous_slots"] = {
            str(slot): list(opts)
            for slot, opts in sorted(form.ambiguous_slots.items())
        }
    if form.witness_role is not None:
        meta["witness_role"] = form.witness_role
    if form.witness_support_count is not None:
        meta["witness_support_count"] = form.witness_support_count
    if form.morphological_boundary_tokens != MORPHOLOGICAL_BOUNDARY_TOKENS:
        meta["morphological_boundary_tokens"] = sorted(
            form.morphological_boundary_tokens
        )
    return meta


def _build_lexicon_profile_section(wl: Any) -> str:
    """Build compact 1-line-per-taxon ``[LEXICON_PROFILE]`` summary right before ``[FORMS_GRID]``."""
    taxa_order = [taxon.taxon_id for taxon in wl.taxa]
    total_concepts = len(wl.concept_ids)

    forms_by_taxon: dict[str, list[Any]] = {tid: [] for tid in taxa_order}
    cell_counts_by_taxon: dict[str, dict[str, int]] = {
        tid: defaultdict(int) for tid in taxa_order
    }
    prefix_counts: dict[str, Counter[tuple[str, ...]]] = {tid: Counter() for tid in taxa_order}
    suffix_counts: dict[str, Counter[tuple[str, ...]]] = {tid: Counter() for tid in taxa_order}
    phon_form_counts: dict[str, int] = {tid: 0 for tid in taxa_order}
    seg_counts_by_taxon: dict[str, Counter[str]] = {tid: Counter() for tid in taxa_order}
    tone_counts_by_taxon: dict[str, Counter[str]] = {tid: Counter() for tid in taxa_order}
    stressed_form_counts: dict[str, int] = {tid: 0 for tid in taxa_order}
    dash_form_counts: dict[str, int] = {tid: 0 for tid in taxa_order}
    plus_form_counts: dict[str, int] = {tid: 0 for tid in taxa_order}
    explicit_affix_counts: dict[str, Counter[tuple[str, tuple[str, ...]]]] = {
        tid: Counter() for tid in taxa_order
    }

    for form in wl.forms:
        tid = form.taxon_id
        forms_by_taxon[tid].append(form)
        cell_counts_by_taxon[tid][form.concept_id] += 1

        raw_segs = form.segments
        if "-" in raw_segs:
            dash_form_counts[tid] += 1
            # Extract explicit prefix/suffix pieces separated by '-' (stress & tone stripped)
            parts_by_dash: list[tuple[str, ...]] = []
            cur_part: list[str] = []
            for tok in raw_segs:
                if tok == "-":
                    parts_by_dash.append(tuple(cur_part))
                    cur_part = []
                elif tok not in MORPHOLOGICAL_BOUNDARY_TOKENS:
                    cleaned_list = strip_stress_from_segments((tok,))
                    for ctok in cleaned_list:
                        if not is_tone_token(ctok):
                            cur_part.append(ctok)
            parts_by_dash.append(tuple(cur_part))
            if len(parts_by_dash) >= 2:
                first_part = parts_by_dash[0]
                last_part = parts_by_dash[-1]
                rest_after_first = sum(len(p) for p in parts_by_dash[1:])
                rest_before_last = sum(len(p) for p in parts_by_dash[:-1])
                if 1 <= len(last_part) <= 3 and rest_before_last >= 2:
                    explicit_affix_counts[tid][("suffix", last_part)] += 1
                if 1 <= len(first_part) <= 3 and rest_after_first >= 2:
                    explicit_affix_counts[tid][("prefix", first_part)] += 1
        if "+" in raw_segs:
            plus_form_counts[tid] += 1

        raw_phon = form.phonetic_segments
        if any(ch in tok for tok in raw_phon for ch in STRESS_MARKS):
            stressed_form_counts[tid] += 1

        phon_nostress = strip_stress_from_segments(raw_phon)
        if not phon_nostress:
            continue
        non_tone_phon: list[str] = []
        for tok in phon_nostress:
            if is_tone_token(tok):
                tone_counts_by_taxon[tid][tok] += 1
            else:
                non_tone_phon.append(tok)
        seg_counts_by_taxon[tid].update(non_tone_phon)

        edge_phon = tuple(non_tone_phon)
        if not edge_phon:
            continue
        phon_form_counts[tid] += 1
        n_phon = len(edge_phon)
        for k in (1, 2):
            if n_phon >= k + 2:
                prefix_counts[tid][edge_phon[:k]] += 1
                suffix_counts[tid][edge_phon[-k:]] += 1

    # Count how many taxa attest each non-tone segment so rare_segs prioritizes taxon-unique segments
    seg_taxon_prevalence: Counter[str] = Counter()
    for tid in taxa_order:
        seg_taxon_prevalence.update(seg_counts_by_taxon[tid].keys())

    profile_lines = ["[LEXICON_PROFILE]"]
    for tid in taxa_order:
        t_forms = forms_by_taxon[tid]
        n_forms = len(t_forms)
        n_phon_forms = phon_form_counts[tid]
        doublets = sum(1 for cnt in cell_counts_by_taxon[tid].values() if cnt > 1)

        seg_counts = seg_counts_by_taxon[tid]
        rare_segs = sorted(
            ((cnt, seg) for seg, cnt in seg_counts.items() if cnt <= 2),
            key=lambda item: (
                0 if seg_taxon_prevalence[item[1]] == 1 else 1,
                seg_taxon_prevalence[item[1]],
                item[0],
                item[1],
            ),
        )[:5]

        # Exact integer ceil(0.20 * n_taxon_forms) = (n + 4) // 5
        min_edge_count = max(5, (n_phon_forms + 4) // 5)
        qualifying_edges: list[tuple[str, tuple[str, ...], int, float, float]] = []
        if n_phon_forms > 0:
            for kind, counts_map in (("prefix", prefix_counts), ("suffix", suffix_counts)):
                for gram, cnt in counts_map[tid].items():
                    if cnt < min_edge_count:
                        continue
                    rate = cnt / float(n_phon_forms)
                    other_rates = [
                        counts_map[other_tid].get(gram, 0) / float(phon_form_counts[other_tid])
                        for other_tid in taxa_order
                        if other_tid != tid and phon_form_counts[other_tid] > 0
                    ]
                    med_other = statistics.median(other_rates) if other_rates else 0.0
                    if rate + 1e-12 >= 2.0 * med_other:
                        qualifying_edges.append((kind, gram, cnt, rate, med_other))

        two_seg_prefix = {
            gram: cnt
            for kind, gram, cnt, _, _ in qualifying_edges
            if kind == "prefix" and len(gram) == 2
        }
        two_seg_suffix = {
            gram: cnt
            for kind, gram, cnt, _, _ in qualifying_edges
            if kind == "suffix" and len(gram) == 2
        }
        filtered_edges: list[tuple[str, tuple[str, ...], int, float, float]] = []
        for item in qualifying_edges:
            kind, gram, cnt, _rate, _med_other = item
            if len(gram) == 1:
                if kind == "prefix" and any(
                    g2[0] == gram[0] and c2 == cnt for g2, c2 in two_seg_prefix.items()
                ):
                    continue
                if kind == "suffix" and any(
                    g2[-1] == gram[0] and c2 == cnt for g2, c2 in two_seg_suffix.items()
                ):
                    continue
            filtered_edges.append(item)

        filtered_edges.sort(
            key=lambda it: (-(it[3] - it[4]), -len(it[1]), -it[2], it[0], it[1])
        )
        top_edges = filtered_edges[:5]

        parts = [f"forms={n_forms}/{total_concepts}"]
        if doublets > 0:
            parts.append(f"doublets={doublets}")
        if stressed_form_counts[tid] > 0 and n_forms > 0:
            stress_pct = max(
                1, int(round(100.0 * stressed_form_counts[tid] / float(n_forms)))
            )
            parts.append(f"stress={stress_pct}%")
        t_tones = tone_counts_by_taxon[tid]
        if t_tones:
            sorted_tones = sorted(t_tones.items(), key=lambda it: (-it[1], it[0]))
            tone_list = ", ".join(t for t, _ in sorted_tones[:8])
            parts.append(f"tones={len(t_tones)} [{tone_list}]")
        n_dash = dash_form_counts[tid]
        n_plus = plus_form_counts[tid]
        if n_dash > 0 or n_plus > 0:
            parts.append(f"bounds='-':{n_dash},'+':{n_plus}")
            min_expl = 2 if n_forms < 15 else 3
            expl_sorted = sorted(
                (
                    (kind, gram, cnt)
                    for (kind, gram), cnt in explicit_affix_counts[tid].items()
                    if cnt >= min_expl
                ),
                key=lambda it: (-it[2], -len(it[1]), it[0], it[1]),
            )[:5]
            if expl_sorted:
                expl_strs = [
                    (
                        f"{' '.join(gram)}- ({cnt})"
                        if kind == "prefix"
                        else f"-{' '.join(gram)} ({cnt})"
                    )
                    for kind, gram, cnt in expl_sorted
                ]
                parts.append(f"explicit_affixes=[{', '.join(expl_strs)}]")
        if rare_segs:
            rare_str = ", ".join(f"{seg} ({cnt})" for cnt, seg in rare_segs)
            parts.append(f"rare_segs=[{rare_str}]")
        if top_edges:
            edge_strs = [
                (
                    f"{' '.join(gram)}- ({cnt}/{n_phon_forms})"
                    if kind == "prefix"
                    else f"-{' '.join(gram)} ({cnt}/{n_phon_forms})"
                )
                for kind, gram, cnt, _, _ in top_edges
            ]
            parts.append(f"frequent_edges=[{', '.join(edge_strs)}]")
        profile_lines.append(f"{tid}: {'; '.join(parts)}")
    return "\n".join(profile_lines)


def build_initial_family_user_message(
    workspace: FamilyWorkspace,
    *,
    max_inline_lexicon_tokens: int = DEFAULT_MAX_INLINE_LEXICON_TOKENS,
) -> str:
    """Build immutable Msg 1 [USER] containing compact zero-loss WordlistInput and optional priors."""
    wl = workspace.wordlist_input

    taxon_lines: list[str] = []
    for taxon in wl.taxa:
        details: list[str] = [f"origin={taxon.origin}"]
        if taxon.subsession_id is not None:
            details.append(f"subsession_id={taxon.subsession_id}")
        if taxon.member_leaf_ids:
            details.append(f"member_leaf_ids=[{', '.join(taxon.member_leaf_ids)}]")
        if taxon.promoted_inventory:
            details.append(f"promoted_inventory=[{' '.join(taxon.promoted_inventory)}]")
        if taxon.subsession_checkpoint_ref is not None:
            details.append(
                f"subsession_checkpoint_ref={taxon.subsession_checkpoint_ref}"
            )
        taxon_lines.append(f"- {taxon.taxon_id} [{'; '.join(details)}]")

    header = (
        f"Reconstruct the language family `{wl.dataset_id}` from the WordlistInput below.\n"
        f"Taxa ({len(wl.taxa)}):\n"
        + "\n".join(taxon_lines)
        + "\n"
        f"Concepts ({len(wl.concept_ids)}): {', '.join(wl.concept_ids)}\n"
        f"include_paradigms: {wl.include_paradigms}"
    )
    sections: list[str] = [header]

    if wl.leaf_phoneme_classes is not None:
        resolved_cls = wl.leaf_phoneme_classes.resolved_classes()
        if resolved_cls:
            cls_lines = ["[LEAF_PHONEME_CLASSES]"]
            for cls_def in resolved_cls:
                scope_suffix = (
                    f" [scope={','.join(cls_def.scope_node_ids)}]"
                    if cls_def.scope_node_ids
                    else ""
                )
                cls_lines.append(
                    f"${cls_def.class_id}{scope_suffix}: {' '.join(cls_def.members)}"
                )
            sections.append("\n".join(cls_lines))

    sections.append(_build_lexicon_profile_section(wl))

    taxa_order = [taxon.taxon_id for taxon in wl.taxa]
    cells_by_concept: dict[str, dict[str, list[tuple[str, tuple[str, ...], str]]]] = {}
    for form in wl.forms:
        cells_by_concept.setdefault(form.concept_id, {}).setdefault(
            form.taxon_id, []
        ).append((form.form_id, form.segments, ""))

    concept_entries: list[tuple[int, str, int, str]] = []
    for idx, cid in enumerate(wl.concept_ids):
        c_cells = cells_by_concept.get(cid)
        if not c_cells:
            continue
        row = format_forms_grid_row(cid, taxa_order, c_cells)
        if row is not None:
            concept_entries.append((idx, cid, len(c_cells), row))

    grid_header_lines = [
        "[FORMS_GRID]",
        "# Format: <concept_id>: <taxon_id> = <space-separated segments> | ... (multiple forms in one cell separated by ' / ') (stress marks ˈ and ˌ precede their vowel with a space in this grid, e.g. 'ˈ u'; JSON slot arrays use single-slot 'ˈu', and tools accept either form)",
        "# form_id rule: F_<taxon_id>_<concept_id>_<k:02d> (1-based index k in cell, e.g. F_L01_CONCEPT_044_01; tools also accept '<taxon_id>:<concept_id>' or '<taxon_id>:<concept_id>#<k>').",
    ]
    full_grid_text = "\n".join(
        [*grid_header_lines, *(entry[3] for entry in concept_entries)]
    )
    if _estimate_inline_lexicon_tokens(full_grid_text) <= max_inline_lexicon_tokens:
        shown_entries = concept_entries
        remaining_cids: list[str] = []
    else:
        prioritized = sorted(concept_entries, key=lambda entry: (-entry[2], entry[0]))
        used_tokens = _estimate_inline_lexicon_tokens("\n".join(grid_header_lines))
        selected_indices: set[int] = set()
        for idx, _cid, _cov, row in prioritized:
            row_tokens = _estimate_inline_lexicon_tokens("\n" + row)
            if used_tokens + row_tokens <= max_inline_lexicon_tokens:
                selected_indices.add(idx)
                used_tokens += row_tokens
            else:
                break
        shown_entries = [entry for entry in concept_entries if entry[0] in selected_indices]
        remaining_cids = [entry[1] for entry in concept_entries if entry[0] not in selected_indices]

    grid_lines = [*grid_header_lines, *(entry[3] for entry in shown_entries)]
    if remaining_cids:
        grid_lines.append(
            f"[FORMS_GRID_OVERFLOW: showed {len(shown_entries)}/{len(concept_entries)} concepts; "
            f"remaining concept_ids=[{', '.join(remaining_cids)}] -> inspect via read_lexicon_slice]"
        )
    sections.append("\n".join(grid_lines))

    shown_cid_set = {entry[1] for entry in shown_entries}
    meta_lines: list[str] = []
    for form in wl.forms:
        if remaining_cids and form.concept_id not in shown_cid_set:
            continue
        meta = _extract_non_default_form_meta(form)
        if meta:
            meta_json = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
            meta_lines.append(f"{form.form_id}\t{meta_json}")
    if meta_lines:
        sections.append("\n".join(["[FORM_META]", *meta_lines]))

    if wl.include_paradigms and wl.paradigms:
        paradigm_taxa = sorted({p.variety_id for p in wl.paradigms})
        paradigm_concepts = sorted({p.concept_id for p in wl.paradigms})
        total_cells = sum(len(p.cells) for p in wl.paradigms)
        sections.append(
            "[PARADIGMS]\n"
            f"Inflectional paradigms supplied: {len(wl.paradigms)} lexeme paradigm(s) "
            f"({total_cells} cells) across {len(paradigm_taxa)} taxa "
            f"({', '.join(paradigm_taxa)}) and {len(paradigm_concepts)} concepts. "
            "Inspect them via `inspect_paradigms`."
        )

    if wl.partial_priors is not None:
        priors_json = wl.partial_priors.model_dump_json(
            exclude_defaults=True, exclude_none=True
        )
        sections.append(f"[PARTIAL_STRUCTURED_PRIORS]\n{priors_json}")

    if wl.prompt_priors is not None:
        sections.append(
            f"[INITIAL_LINGUIST_PRIORS source={wl.prompt_priors.source_label}]\n"
            f"{wl.prompt_priors.free_text}\n"
            "Translate explicit groupings or lexical notes immediately on Turn 1 into "
            "workspace tool calls (`propose_clade(..., origin=\"human_steered\")`, "
            "`mark_borrowing(..., status=\"suspect\")`) before proceeding with correspondence "
            "discovery, and test every prior empirically against the data."
        )
    return "\n\n".join(sections)


def format_human_intervention_message(
    message: HumanInterventionMessage,
    *,
    rev: int,
) -> str:
    """Format a live steering message as verbatim ``[HUMAN_LINGUIST_INTERVENTION]`` text."""
    return (
        f"[HUMAN_LINGUIST_INTERVENTION id={message.intervention_id} rev={rev}]\n"
        f"{message.text}\n"
        "Respond by inspecting the evidence and acting via your normal workspace tools "
        '(tagging resulting clade edits origin="human_steered", or explaining why the data disagrees).'
    )


class FamilySessionContext:
    """Runtime execution context bound to one ``FamilySessionOrchestrator`` session."""

    def __init__(
        self,
        workspace: FamilyWorkspace,
        *,
        thresholds: CompactionThresholds,
        handles: ActiveRuntimeHandles | None = None,
        enable_ask_linguist: bool = False,
        max_ask_linguist_calls: int = DEFAULT_MAX_ASK_LINGUIST_CALLS,
        min_turns_between_asks: int = DEFAULT_MIN_TURNS_BETWEEN_ASKS,
        ask_linguist_responder: AskLinguistResponder | None = None,
        intervention_queue: InterventionQueue | None = None,
        run_dir: str | Path | None = None,
    ) -> None:
        self.workspace = workspace
        self.thresholds = thresholds
        self.context_tokens_used: int = 0
        self.compaction_count: int = 0
        self.current_turn: int = 0
        self.last_compaction_turn: int | None = None
        self.pending_voluntary_compaction: CompactContextArgs | None = None
        self.human_interventions_log: list[HumanInterventionMessage] = []
        self.finalized: bool = False
        self.finalize_payload: dict[str, Any] | None = None
        self.finalize_rejection_count: int = 0
        self.first_finalize_branch_exact_rates: dict[str, float] = {}
        self.first_finalize_branch_residual_counts: dict[str, int] = {}
        self.first_finalize_rev: int | None = None
        self.last_finalize_branch_exact_rates: dict[str, float] = {}
        self.last_finalize_branch_residual_counts: dict[str, int] = {}
        self.last_finalize_e2e_bled_rule_apps: dict[str, dict[str, int]] = {}
        self.last_finalize_rev: int | None = None
        self.enable_ask_linguist: bool = bool(enable_ask_linguist)
        self.max_ask_linguist_calls: int = int(max_ask_linguist_calls)
        self.min_turns_between_asks: int = int(min_turns_between_asks)
        self.ask_linguist_calls_used: int = 0
        self.last_ask_linguist_turn: int | None = None
        self.initial_survey_tools_called: set[str] = set()
        self.ask_linguist_responder: AskLinguistResponder | None = ask_linguist_responder
        self.intervention_queue: InterventionQueue | None = intervention_queue
        self.run_dir: Path | None = (
            Path(run_dir).expanduser() if run_dir is not None else None
        )
        self._orchestrator_emits_finalized: bool = True

        initial_handles = handles or ActiveRuntimeHandles()
        self._live_hypothesis_ids: list[str] = list(initial_handles.live_hypothesis_ids)
        self._validation_call_ids: dict[str, str] = dict(
            initial_handles.validation_call_ids
        )
        self._open_residual_concept_ids: list[str] = list(
            initial_handles.open_residual_concept_ids
        )
        self._staged_preview_updates: list[dict[str, Any]] = []
        self._in_staged_preview: bool = False

    @property
    def context_ceiling_tokens(self) -> int:
        return self.thresholds.ceiling_tokens

    @property
    def soft_compaction_watermark_tokens(self) -> int:
        return self.thresholds.opportunistic_soft_watermark

    @property
    def hard_reserve_watermark_tokens(self) -> int:
        return self.thresholds.hard_reserve_watermark

    @property
    def min_compaction_floor(self) -> int:
        return self.thresholds.min_compaction_floor

    def request_voluntary_compaction(self, args: CompactContextArgs) -> None:
        self.pending_voluntary_compaction = args

    def begin_staged_preview(self) -> None:
        self._in_staged_preview = True

    def end_staged_preview(self) -> None:
        self._in_staged_preview = False

    def record_tool_handles(
        self,
        tool_name: str,
        call_id: str,
        result_payload: Mapping[str, Any],
        *,
        staged: bool = False,
    ) -> None:
        update = {
            "tool_name": tool_name,
            "call_id": call_id,
            "hypothesis_id": result_payload.get("hypothesis_id"),
            "validation_call_id": result_payload.get("validation_call_id"),
            "open_residual_concept_ids": result_payload.get("open_residual_concept_ids"),
        }
        if staged or self._in_staged_preview:
            self._staged_preview_updates.append(update)
        else:
            self._apply_handle_update(update)

    def _apply_handle_update(self, update: Mapping[str, Any]) -> None:
        hyp_id = update.get("hypothesis_id")
        if isinstance(hyp_id, str) and hyp_id and hyp_id not in self._live_hypothesis_ids:
            self._live_hypothesis_ids.append(hyp_id)
        val_id = update.get("validation_call_id")
        if isinstance(val_id, str) and val_id:
            self._validation_call_ids[str(update["tool_name"])] = val_id
        residuals = update.get("open_residual_concept_ids")
        if isinstance(residuals, (list, tuple)):
            self._open_residual_concept_ids = [
                str(cid) for cid in residuals if isinstance(cid, str) and cid
            ]

    def commit_staged_previews(self) -> None:
        for update in self._staged_preview_updates:
            self._apply_handle_update(update)
        self._staged_preview_updates.clear()

    def discard_staged_previews(self) -> None:
        self._staged_preview_updates.clear()

    def active_runtime_handles(self) -> ActiveRuntimeHandles:
        snap = self.workspace.current_snapshot
        return ActiveRuntimeHandles(
            live_hypothesis_ids=tuple(self._live_hypothesis_ids),
            active_segmentation_overlay_id=snap.active_segmentation_overlay_id,
            active_alignment_overlay_id=snap.active_alignment_overlay_id,
            validation_call_ids=dict(self._validation_call_ids),
            open_residual_concept_ids=tuple(self._open_residual_concept_ids),
        )


def _reconcile_workspace_resume_usage(
    *,
    base_cost_usd: float,
    base_elapsed_seconds: float,
    base_usage_totals: SessionUsageTotals,
    turn_count: int,
    tool_call_count: int,
    journal_records: Sequence[Mapping[str, Any]] | None,
    base_responses_without_cost: int = 0,
) -> tuple[float, float, SessionUsageTotals, int, int]:
    """Reconcile checkpointed totals with any unrecorded request-journal tail.

    Delegates cost, unknown-cost response count, and wall-time recovery to
    ``request_journal.reconcile_resume_usage`` while filtering out any tail
    attempts whose ``provider_turn_index`` is already persisted in
    ``base_usage_totals.provider_turn_count`` so tokens, cost, unknown-cost
    counts, and time are neither lost nor double-counted across crashes or resumes.
    """
    base_unknown = max(0, int(base_responses_without_cost))
    max_seen_attempt = base_usage_totals.provider_turn_count
    if not journal_records:
        return (
            base_cost_usd,
            base_elapsed_seconds,
            base_usage_totals,
            max_seen_attempt,
            base_unknown,
        )

    for rec in journal_records:
        att = rec.get("attempt")
        if isinstance(att, int) and not isinstance(att, bool) and att > max_seen_attempt:
            max_seen_attempt = att

    marker_indices = [
        idx
        for idx, rec in enumerate(journal_records)
        if rec.get("event") == USAGE_RECORDED_EVENT
    ]
    raw_tail = (
        journal_records[marker_indices[-1] + 1 :]
        if marker_indices
        else journal_records
    )
    covered_turns = base_usage_totals.provider_turn_count
    covered_attempts: set[tuple[Any, Any]] = set()
    for rec in raw_tail:
        if rec.get("event") == "request_end":
            pt_idx = rec.get("provider_turn_index")
            if (
                isinstance(pt_idx, int)
                and not isinstance(pt_idx, bool)
                and pt_idx <= covered_turns
            ):
                covered_attempts.add((rec.get("trajectory_id"), rec.get("attempt")))

    unrecorded_tail = [
        rec
        for rec in raw_tail
        if not (
            rec.get("event") in {"request_start", "request_end"}
            and (rec.get("trajectory_id"), rec.get("attempt")) in covered_attempts
        )
    ]
    if not unrecorded_tail:
        return (
            base_cost_usd,
            base_elapsed_seconds,
            base_usage_totals,
            max_seen_attempt,
            base_unknown,
        )

    saved_usage = {
        "turns": turn_count,
        "tool_calls": tool_call_count,
        "reported_cost_usd": base_cost_usd,
        "responses_without_cost": base_unknown,
        "elapsed_seconds": base_elapsed_seconds,
        "unrecorded_requests": 0,
        "effort_counts_known": True,
        "history_complete": True,
    }
    reconciled = reconcile_resume_usage(
        saved_usage=saved_usage,
        trajectories=(),
        journal=[{"event": USAGE_RECORDED_EVENT}, *unrecorded_tail],
        journaled=True,
        checkpointed_node_ids=(),
    )
    reconciled_cost = float(reconciled.usage["reported_cost_usd"])
    reconciled_elapsed = float(reconciled.usage["elapsed_seconds"])
    reconciled_unknown = int(reconciled.usage["responses_without_cost"])

    seen_response_attempts: dict[tuple[Any, Any], Mapping[str, Any]] = {}
    for rec in unrecorded_tail:
        if rec.get("event") == "request_end" and rec.get("outcome") == "response":
            seen_response_attempts[(rec.get("trajectory_id"), rec.get("attempt"))] = rec

    def _opt_nonneg_int(val: Any) -> int | None:
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return val
        return None

    reconciled_usage = base_usage_totals
    for rec in seen_response_attempts.values():
        reconciled_usage = reconciled_usage.record_turn(
            ProviderUsage(
                input_tokens=_opt_nonneg_int(rec.get("input_tokens")),
                cached_input_tokens=_opt_nonneg_int(rec.get("cached_input_tokens")),
                output_tokens=_opt_nonneg_int(rec.get("output_tokens")),
                reasoning_output_tokens=_opt_nonneg_int(
                    rec.get("reasoning_output_tokens")
                ),
                total_tokens=_opt_nonneg_int(rec.get("total_tokens")),
            )
        )
    return (
        reconciled_cost,
        reconciled_elapsed,
        reconciled_usage,
        max(max_seen_attempt, reconciled_usage.provider_turn_count),
        reconciled_unknown,
    )


class FamilySessionResult(WorkbenchModel):
    """Structured summary returned when a continuous family session finishes."""

    run_id: NonEmptyStr
    dataset_id: NonEmptyStr
    final_rev: int = Field(ge=0)
    turn_count: int = Field(ge=0)
    tool_call_count: int = Field(ge=0)
    finalized: bool = False
    working_board: WorkingBoard
    compaction_telemetry: CompactionTelemetry
    tool_bpt_state: ToolBptState
    compaction_notebooks: tuple[CompactionNotebook, ...] = ()
    human_interventions_log: tuple[HumanInterventionMessage, ...] = ()
    prompt_messages: tuple[LLMMessage, ...] = ()
    audit_messages: tuple[LLMMessage, ...] = ()
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    responses_without_cost: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    usage_totals: SessionUsageTotals = Field(default_factory=SessionUsageTotals)


class FamilySessionOrchestrator:
    """One continuous LLM conversation bound to a mutable ``FamilyWorkspace``.

    Implements:
    - 4-Class ``InterruptibilityClass`` (``A1``, ``A2``, ``B``, ``C``) + Mixed-Batch
      prefix-drain / whole-suffix deferral rule,
    - Exact Shadow-Measure spill detection with online ``tool_bpt`` EMA (``[1.8, 2.8]``),
    - Parameterized cutpoints (`120k` floor / `330k` Soft / `388k` Hard Reserve /
      `390.5k` Emergency Stop / `394k` Deterministic Trim Guard at `C = 400k`),
    - KV-cache-safe Phase A (`tools=definitions`, `tool_choice="none"`) & atomic
      4-message Phase B reset (`SYSTEM -> USER -> ASSISTANT(Notebook) -> USER(Bundle)`),
    - 1-turn Human-Reply Shield, verbatim ``HumanInterventionsLog``, and
      Mid-Compaction HITL Race Guard,
    - Zero turn-countdown or wrap-up pressure nudges.
    """

    def __init__(
        self,
        provider: LLMProvider,
        workspace: FamilyWorkspace,
        *,
        registry: ToolRegistry | None = None,
        instructions: str = DEFAULT_FAMILY_SYSTEM_INSTRUCTIONS,
        compaction_watermark_tokens: int = DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
        max_turns: int | str | None = None,
        max_turns_explicit: bool = False,
        max_tool_calls: int | str | None = None,
        max_tool_calls_explicit: bool = False,
        max_total_cost_usd: float | None = None,
        unknown_cost_reserve_usd: float | None = None,
        max_run_seconds: float | None = None,
        max_retries: int = 6,
        retry_backoff_seconds: float = 10.0,
        max_retry_seconds: float | None = None,
        retry_max_delay_seconds: float = 60.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        jitter_fn: Callable[[float], float] = lambda _: 0.0,
        max_repeated_tool_failures: int = 3,
        stall_window_calls: int | None = None,
        max_truncated_responses: int = 3,
        require_explicit_finalize: bool = False,
        max_no_tool_turns: int = 3,
        hitl_drain_fn: HitlDrainFn | None = None,
        intervention_queue: InterventionQueue | None = None,
        event_listener: EventListener | None = None,
        event_bus: WorkspaceEventBus | None = None,
        ui_trace_writer: UITraceWriter | None = None,
        checkpoint_callback: Callable[[FamilySessionOrchestrator], None] | None = None,
        enable_ask_linguist: bool = False,
        ask_linguist_responder: AskLinguistResponder | None = None,
        max_ask_linguist_calls: int = DEFAULT_MAX_ASK_LINGUIST_CALLS,
        min_turns_between_asks: int = DEFAULT_MIN_TURNS_BETWEEN_ASKS,
        request_journal: RequestJournal | None = None,
        run_dir: str | Path | None = None,
        run_id: str | None = None,
    ) -> None:
        self.provider = provider
        self.workspace = workspace
        self.enable_ask_linguist = bool(enable_ask_linguist)
        self.has_promoted_taxa = any(
            t.origin == "llm_reconstructed" for t in workspace.wordlist_input.taxa
        )
        self.registry = registry or default_workspace_tool_registry(
            include_paradigms=workspace.wordlist_input.include_paradigms,
            enable_ask_linguist=self.enable_ask_linguist,
            enable_promotion_tools=self.has_promoted_taxa,
        )
        self.instructions = instructions
        self.thresholds = compute_compaction_thresholds(compaction_watermark_tokens)
        self.max_turns, self.max_tool_calls = resolve_family_session_budgets(
            max_turns=max_turns,
            max_turns_explicit=max_turns_explicit,
            max_tool_calls=max_tool_calls,
            max_tool_calls_explicit=max_tool_calls_explicit,
            max_total_cost_usd=max_total_cost_usd,
            max_run_seconds=max_run_seconds,
        )
        self.max_total_cost_usd = max_total_cost_usd
        self.unknown_cost_reserve_usd = validate_unknown_cost_reserve_usd(
            unknown_cost_reserve_usd
        )
        self.max_run_seconds = max_run_seconds
        if (
            isinstance(max_retries, bool)
            or max_retries < 0
            or isinstance(retry_backoff_seconds, bool)
            or not math.isfinite(retry_backoff_seconds)
            or retry_backoff_seconds < 0
        ):
            raise ValueError("retry controls must be finite and non-negative")
        if max_retry_seconds is None:
            max_retry_seconds = _default_max_retry_seconds_for_provider(provider)
        if any(
            isinstance(v, bool) or not math.isfinite(v) or v <= 0
            for v in (max_retry_seconds, retry_max_delay_seconds)
        ):
            raise ValueError("retry time bounds must be finite and positive")
        self.max_retries = int(max_retries)
        self.retry_backoff_seconds = float(retry_backoff_seconds)
        self.max_retry_seconds = float(max_retry_seconds)
        self.retry_max_delay_seconds = float(retry_max_delay_seconds)
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn
        self.jitter_fn = jitter_fn
        self.max_repeated_tool_failures = max_repeated_tool_failures
        self.stall_window_calls = (
            stall_window_calls
            if stall_window_calls is not None
            else 3 * max_repeated_tool_failures
        )
        self.max_window_protocol_failures = min(
            2 * max_repeated_tool_failures, self.stall_window_calls
        )
        self.max_truncated_responses = max_truncated_responses
        self.require_explicit_finalize = bool(require_explicit_finalize)
        self.max_no_tool_turns = max(1, int(max_no_tool_turns))
        self.hitl_drain_fn = hitl_drain_fn
        self.intervention_queue = intervention_queue
        self.event_bus = event_bus
        self.ui_trace_writer = ui_trace_writer
        self.checkpoint_callback = checkpoint_callback
        self.request_journal = request_journal
        self.run_dir: Path | None = (
            Path(run_dir).expanduser() if run_dir is not None else None
        )
        self.run_id = run_id or f"family-{uuid.uuid4()}"

        if event_listener is not None:
            self.workspace.add_event_listener(event_listener)
        if event_bus is not None:
            self.workspace.advance_event_counter(event_bus.max_event_id)
            self.workspace.add_event_listener(event_bus)

        if self.intervention_queue is not None:
            self.intervention_queue.bind_id_allocator(
                self.workspace.id_allocator.next_intervention_id,
                on_observe_id=lambda eid: self.workspace.id_allocator.observe(
                    "intervention", eid
                ),
            )

        self.session_context = FamilySessionContext(
            self.workspace,
            thresholds=self.thresholds,
            enable_ask_linguist=self.enable_ask_linguist,
            max_ask_linguist_calls=max_ask_linguist_calls,
            min_turns_between_asks=min_turns_between_asks,
            ask_linguist_responder=ask_linguist_responder,
            intervention_queue=intervention_queue,
            run_dir=self.run_dir,
        )
        self.tool_bpt_tracker = ToolBptTracker()
        self.telemetry = CompactionTelemetry()
        self.compaction_notebooks: list[CompactionNotebook] = []
        self.workspace.set_board_telemetry_provider(self._current_board_telemetry)

        self._messages = _MessageLog()
        self._system_message = LLMMessage(
            role=MessageRole.SYSTEM, content=self.instructions
        )
        self._initial_user_message = LLMMessage(
            role=MessageRole.USER,
            content=build_initial_family_user_message(self.workspace),
        )
        self._messages.append(self._system_message)
        self._messages.append(self._initial_user_message)

        self._turn_count: int = 0
        self._tool_call_count: int = 0
        self._total_cost_usd: float = 0.0
        self._responses_without_cost: int = 0
        self._resumed_from_checkpoint: bool = False
        self._prior_elapsed_seconds: float = 0.0
        self._started_monotonic: float = self.clock_fn()
        self._usage_totals: SessionUsageTotals = SessionUsageTotals()
        self._journal_attempt: int = 0
        self._latest_prompt_tokens: int = _estimate_prompt_tokens(self._messages.prompt)
        self._last_observed_input_tokens: int | None = None
        self._pending_tool_bytes_since_last_request: int = 0
        self._tool_call_args_by_id: dict[str, dict[str, Any]] = {}
        self._human_reply_shield_active: bool = False
        self._human_shield_min_clear_turn: int | None = None
        self._truncated_count: int = 0
        self._consecutive_no_tool_turns: int = 0
        self._failure_window: deque[tuple[str, str, str] | None] = deque(
            maxlen=self.stall_window_calls
        )
        self._protocol_window: deque[bool] = deque(maxlen=self.stall_window_calls)
        self._corrected_at_turn: dict[tuple[str, str, str], int] = {}
        self._window_corrected_at_turn: int | None = None
        self._turn_seen_failure_sigs: set[tuple[str, str, str]] = set()
        self._turn_counted_window_failure: bool = False
        self._tool_choice_none_refused: bool = False

    @property
    def messages(self) -> _MessageLog:
        return self._messages

    @property
    def latest_prompt_tokens(self) -> int:
        return self._latest_prompt_tokens

    @property
    def human_reply_shield_active(self) -> bool:
        return self._human_reply_shield_active

    @property
    def usage_totals(self) -> SessionUsageTotals:
        return self._usage_totals

    @property
    def responses_without_cost(self) -> int:
        return self._responses_without_cost

    def _elapsed_seconds(self) -> float:
        return self._prior_elapsed_seconds + max(
            0.0, self.clock_fn() - self._started_monotonic
        )

    def _sync_context_telemetry(self) -> None:
        self.session_context.context_tokens_used = self._latest_prompt_tokens
        self.session_context.compaction_count = self.telemetry.total_compactions
        self.session_context.current_turn = self._turn_count
        self.session_context.last_compaction_turn = self.telemetry.last_compaction_turn

    def _check_run_budget(self) -> None:
        if self.max_run_seconds is not None:
            elapsed = self._elapsed_seconds()
            if elapsed >= self.max_run_seconds:
                raise RunBudgetExceeded(
                    f"Family session exceeded max_run_seconds ({elapsed:.1f}s >= {self.max_run_seconds}s)"
                )
        if self.max_total_cost_usd is not None and self._responses_without_cost > 0:
            if self.unknown_cost_reserve_usd is None:
                raise RunBudgetExceeded(
                    "Family session cannot enforce max_total_cost_usd "
                    f"(${self.max_total_cost_usd:.4f}): {self._responses_without_cost} "
                    "provider request(s) have unavailable cost. Supply --price-table "
                    "for this model or pass --unknown-cost-reserve-usd with a worst-case "
                    "per-request reserve."
                )
            reserved_cost = (
                self._responses_without_cost * self.unknown_cost_reserve_usd
            )
            if self._total_cost_usd + reserved_cost >= self.max_total_cost_usd:
                raise RunBudgetExceeded(
                    "Family session exceeded max_total_cost_usd including unknown-cost reserve "
                    f"(${self._total_cost_usd:.4f} reported + "
                    f"{self._responses_without_cost} * ${self.unknown_cost_reserve_usd:.4f} reserve "
                    f">= ${self.max_total_cost_usd:.4f})"
                )
        if (
            self.max_total_cost_usd is not None
            and self._total_cost_usd >= self.max_total_cost_usd
        ):
            raise RunBudgetExceeded(
                f"Family session exceeded max_total_cost_usd (${self._total_cost_usd:.4f} >= ${self.max_total_cost_usd:.4f})"
            )

    def _current_board_telemetry(self) -> dict[str, int]:
        return {
            "context_tokens_used": self._latest_prompt_tokens,
            "context_ceiling_tokens": self.thresholds.ceiling_tokens,
            "soft_compaction_watermark_tokens": self.thresholds.opportunistic_soft_watermark,
            "hard_reserve_watermark_tokens": self.thresholds.hard_reserve_watermark,
            "compaction_count": self.telemetry.total_compactions,
        }

    def _apply_pending_ui_focus_shift(self) -> None:
        if self.intervention_queue is None:
            return
        requested = self.intervention_queue.consume_focus_shift()
        if not requested:
            return
        valid = tuple(
            nid for nid in requested if nid in self.workspace.current_snapshot.nodes
        )
        if valid and valid != self.workspace.current_snapshot.active_focus_node_ids:
            self.workspace.set_board_focus(
                "Human linguist shifted Live Board Tier-B focus.",
                valid,
            )
            if self.checkpoint_callback is not None:
                self._sync_context_telemetry()
                self.checkpoint_callback(self)

    def _wait_if_paused_at_turn_boundary(self) -> bool:
        """Pause cleanly at turn boundary (emit session_paused + checkpoint + 0-tok idle)."""
        if self.intervention_queue is None:
            return False
        self._apply_pending_ui_focus_shift()

        def _on_pause() -> None:
            self._sync_context_telemetry()
            self.workspace.emit_event(
                "session_paused",
                summary=f"Session paused at rev={self.workspace.rev}, turn={self._turn_count} (0-token idle)",
                board=self.workspace._live_board_for_event(),
                payload_excerpt={"turn_count": self._turn_count},
            )
            if self.checkpoint_callback is not None:
                self.checkpoint_callback(self)

        def _on_resume() -> None:
            self._apply_pending_ui_focus_shift()
            if not self.intervention_queue.stop_requested:
                self.workspace.emit_event(
                    "session_resumed",
                    summary=f"Session resumed at rev={self.workspace.rev}, turn={self._turn_count}",
                    board=self.workspace._live_board_for_event(),
                    payload_excerpt={"turn_count": self._turn_count},
                )

        paused = self.intervention_queue.wait_if_paused_sync(
            on_pause=_on_pause,
            on_resume=_on_resume,
        )
        self._apply_pending_ui_focus_shift()
        return paused

    def _drain_human_interventions(
        self,
        *,
        inject_into_prompt: bool,
        require_next_turn: bool = False,
    ) -> list[HumanInterventionMessage]:
        incoming: list[HumanInterventionMessage] = []
        if self.intervention_queue is not None:
            incoming.extend(self.intervention_queue.drain_now())
        if self.hitl_drain_fn is not None:
            incoming.extend(list(self.hitl_drain_fn() or ()))
        if not incoming:
            return []
        recorded: list[HumanInterventionMessage] = []
        existing_ids = {
            m.intervention_id for m in self.session_context.human_interventions_log
        }
        for raw_msg in incoming:
            if raw_msg.intervention_id and raw_msg.intervention_id in existing_ids:
                continue
            if raw_msg.intervention_id:
                self.workspace.id_allocator.observe("intervention", raw_msg.intervention_id)
                if self.intervention_queue is not None:
                    self.intervention_queue.observe_id(raw_msg.intervention_id)
                existing_ids.add(raw_msg.intervention_id)
            msg = (
                raw_msg
                if raw_msg.delivered_at_rev is not None
                else raw_msg.model_copy(update={"delivered_at_rev": self.workspace.rev})
            )
            self.session_context.human_interventions_log.append(msg)
            recorded.append(msg)
            if inject_into_prompt:
                formatted = format_human_intervention_message(msg, rev=self.workspace.rev)
                self._messages.append(
                    LLMMessage(role=MessageRole.USER, content=formatted)
                )
            self.workspace.emit_event(
                "human_intervention_injected",
                summary=f"Human intervention {msg.intervention_id} received at rev={self.workspace.rev}",
                board=self.workspace._live_board_for_event(),
                payload_excerpt={
                    "intervention_id": msg.intervention_id,
                    "source": msg.source,
                    "text": msg.text,
                    "text_preview": msg.text[:160],
                    "turn_count": self._turn_count,
                },
            )
        if not recorded:
            return []
        self._human_reply_shield_active = True
        min_turn = self._turn_count + (1 if require_next_turn else 0)
        if self._human_shield_min_clear_turn is None or min_turn > self._human_shield_min_clear_turn:
            self._human_shield_min_clear_turn = min_turn
        return recorded

    def _check_retry_not_stopped(self) -> None:
        if (
            self.intervention_queue is not None
            and self.intervention_queue.stop_requested
        ):
            raise RunCancelled("Family session stopped during provider retry backoff")

    def _check_run_budget_with_pending_error(
        self, error: ProviderError | None
    ) -> None:
        try:
            self._check_retry_not_stopped()
            self._check_run_budget()
        except (RunBudgetExceeded, RunCancelled):
            if (
                error is not None
                and error.metadata.response_state == "unknown"
                and error.metadata.retryable
            ):
                self._responses_without_cost += 1
            raise

    def _wait_for_retry(
        self, delay: float, *, deadline: float, error: ProviderError
    ) -> None:
        remaining = delay
        while remaining > 0:
            self._check_run_budget_with_pending_error(error)
            if self.clock_fn() >= deadline:
                error.stop_reason = "retry_elapsed_limit"
                if (
                    error.metadata.response_state == "unknown"
                    and error.metadata.retryable
                ):
                    self._responses_without_cost += 1
                raise error
            interval = min(remaining, 0.25)
            self.sleep_fn(interval)
            remaining -= interval
        self._check_run_budget_with_pending_error(error)

    def _complete_with_retry(
        self,
        definitions: tuple[LLMToolDefinition, ...],
        *,
        tool_choice: str = "auto",
    ) -> ProviderResponse:
        request_started = self.clock_fn()
        last_error: ProviderError | None = None
        for retry_index in range(self.max_retries + 1):
            self._check_run_budget_with_pending_error(last_error)
            if (
                last_error is not None
                and self.clock_fn() - request_started >= self.max_retry_seconds
            ):
                last_error.stop_reason = "retry_elapsed_limit"
                if (
                    last_error.metadata.response_state == "unknown"
                    and last_error.metadata.retryable
                ):
                    self._responses_without_cost += 1
                raise last_error
            self._journal_attempt += 1
            attempt_num = self._journal_attempt
            if self.request_journal is not None:
                self.request_journal.record(
                    "request_start",
                    node_id="Root",
                    trajectory_id=self.run_id,
                    attempt=attempt_num,
                )
            attempt_started = self.clock_fn()
            try:
                try:
                    request_options: dict[str, Any] = {"tool_choice": tool_choice}
                    if getattr(self.provider, "supports_timeout_override", False):
                        remaining_timeout = self.max_retry_seconds - (
                            self.clock_fn() - request_started
                        )
                        if self.max_run_seconds is not None:
                            remaining_timeout = min(
                                remaining_timeout,
                                self.max_run_seconds - self._elapsed_seconds(),
                            )
                        request_options["timeout_override"] = max(
                            0.001, remaining_timeout
                        )
                    raw_response = self.provider.complete(
                        list(self._messages.prompt),
                        definitions,
                        **request_options,
                    )
                except (TimeoutError, ConnectionError) as error:
                    raise normalized_provider_error(error) from error
                except ProviderError:
                    raise
                except (Exception, KeyboardInterrupt):
                    self._responses_without_cost += 1
                    if self.request_journal is not None:
                        self.request_journal.record(
                            "request_end",
                            node_id="Root",
                            trajectory_id=self.run_id,
                            attempt=attempt_num,
                            outcome="abandoned",
                            duration_seconds=max(
                                0.0, self.clock_fn() - attempt_started
                            ),
                        )
                    raise
                response = (
                    raw_response
                    if isinstance(raw_response, ProviderResponse)
                    else ProviderResponse(message=raw_response)
                )
                req_duration = max(0.0, self.clock_fn() - attempt_started)
                usage = response.metadata.usage
                self._usage_totals = self._usage_totals.record_turn(usage)
                if usage is not None and usage.cost_usd is not None:
                    self._total_cost_usd += float(usage.cost_usd)
                else:
                    self._responses_without_cost += 1
                if usage is not None and usage.input_tokens is not None:
                    observed_in = int(usage.input_tokens)
                    if (
                        self._last_observed_input_tokens is not None
                        and self._pending_tool_bytes_since_last_request > 0
                    ):
                        delta_in = observed_in - self._last_observed_input_tokens
                        if delta_in > 0:
                            self.tool_bpt_tracker.update(
                                self._pending_tool_bytes_since_last_request,
                                delta_in,
                            )
                    self._last_observed_input_tokens = observed_in
                    self._latest_prompt_tokens = observed_in
                    self._pending_tool_bytes_since_last_request = 0
                else:
                    self._latest_prompt_tokens = _estimate_prompt_tokens(
                        self._messages.prompt
                    )
                if self.request_journal is not None:
                    self.request_journal.record(
                        "request_end",
                        node_id="Root",
                        trajectory_id=self.run_id,
                        attempt=attempt_num,
                        outcome="response",
                        duration_seconds=req_duration,
                        cost_usd=(
                            float(usage.cost_usd)
                            if (usage is not None and usage.cost_usd is not None)
                            else None
                        ),
                        provider_turn_index=self._usage_totals.provider_turn_count,
                        input_tokens=(
                            usage.input_tokens if usage is not None else None
                        ),
                        cached_input_tokens=(
                            usage.cached_input_tokens if usage is not None else None
                        ),
                        output_tokens=(
                            usage.output_tokens if usage is not None else None
                        ),
                        reasoning_output_tokens=(
                            usage.reasoning_output_tokens
                            if usage is not None
                            else None
                        ),
                        total_tokens=(
                            usage.total_tokens if usage is not None else None
                        ),
                    )
                self._sync_context_telemetry()
                self._check_run_budget()
                return response
            except ProviderError as error:
                last_error = error
                metadata = error.metadata
                if self.request_journal is not None:
                    self.request_journal.record(
                        "request_end",
                        node_id="Root",
                        trajectory_id=self.run_id,
                        attempt=attempt_num,
                        outcome="error",
                        duration_seconds=max(0.0, self.clock_fn() - attempt_started),
                        response_state=metadata.response_state,
                        retryable=metadata.retryable,
                    )
                if metadata.response_state == "unknown" and not metadata.retryable:
                    self._responses_without_cost += 1
                elapsed = max(0.0, self.clock_fn() - request_started)
                remaining = self.max_retry_seconds - elapsed
                if self.max_run_seconds is not None:
                    remaining = min(
                        remaining, self.max_run_seconds - self._elapsed_seconds()
                    )
                base = min(
                    self.retry_max_delay_seconds,
                    self.retry_backoff_seconds * (2 ** min(retry_index, 32)),
                )
                jitter = self.jitter_fn(base)
                if (
                    isinstance(jitter, bool)
                    or not math.isfinite(jitter)
                    or jitter < 0
                ):
                    raise ValueError("retry jitter must be finite and non-negative")
                delay = max(
                    min(self.retry_max_delay_seconds, base + jitter),
                    metadata.retry_after_seconds or 0.0,
                )
                reason = (
                    "not_retryable"
                    if not metadata.retryable
                    else "attempt_limit"
                    if retry_index >= self.max_retries
                    else "retry_elapsed_limit"
                    if remaining <= 0
                    else (
                        "retry_after_exceeds_budget"
                        if metadata.retry_after_seconds is not None
                        else "backoff_exceeds_budget"
                    )
                    if delay >= remaining
                    else None
                )
                if reason is not None:
                    error.stop_reason = reason
                    if metadata.response_state == "unknown" and metadata.retryable:
                        self._responses_without_cost += 1
                    raise
                self.workspace.emit_event(
                    "provider_retry",
                    summary=(
                        f"Provider request rejected ({_format_provider_retry_reason(metadata)}); "
                        f"retrying {retry_index + 1}/{self.max_retries} in {delay:g}s"
                    ),
                    payload_excerpt={
                        "retry_index": retry_index + 1,
                        "max_retries": self.max_retries,
                        "delay_seconds": delay,
                        "elapsed_seconds": elapsed,
                        "remaining_seconds": remaining,
                        "provider_failure": metadata.model_dump(mode="json"),
                    },
                )
                self._wait_for_retry(
                    delay,
                    deadline=request_started + self.max_retry_seconds,
                    error=error,
                )
        raise AssertionError("unreachable provider retry loop")

    def _complete_provider_turn(
        self,
        definitions: tuple[LLMToolDefinition, ...],
        *,
        tool_choice: str = "auto",
    ) -> ProviderResponse:
        effective_choice = (
            "auto"
            if (tool_choice == "none" and self._tool_choice_none_refused)
            else tool_choice
        )
        try:
            return self._complete_with_retry(
                definitions, tool_choice=effective_choice
            )
        except Exception as error:
            if effective_choice == "none" and (
                (
                    isinstance(error, ProviderError)
                    and AgentOrchestrator._is_forced_tool_choice_rejection(error)
                )
                or not isinstance(
                    error, (RunBudgetExceeded, RunCancelled, ProviderError)
                )
            ):
                self._tool_choice_none_refused = True
                return self._complete_with_retry(definitions, tool_choice="auto")
            raise

    def _emit_ui_trace_model_turn(
        self,
        response: ProviderResponse,
        *,
        duration_seconds: float,
    ) -> None:
        if self.ui_trace_writer is None:
            return
        meta = response.metadata
        raw_state = getattr(meta, "thinking_state", None)
        thinking_text = getattr(meta, "thinking_text", None)
        thinking_tokens = getattr(meta, "thinking_tokens", None)
        if raw_state in ("visible", "opaque", "none"):
            thinking_state = raw_state
        elif isinstance(thinking_text, str) and thinking_text.strip():
            thinking_state = "visible"
        elif (
            meta.usage is not None
            and meta.usage.reasoning_output_tokens is not None
            and meta.usage.reasoning_output_tokens > 0
        ):
            thinking_state = "opaque"
            thinking_tokens = int(meta.usage.reasoning_output_tokens)
        else:
            thinking_state = "none"
        tool_calls_payload = [
            {
                "call_id": call.call_id,
                "name": call.name,
                "arguments": dict(call.arguments),
            }
            for call in response.message.tool_calls
        ]
        usage_payload = (
            meta.usage.model_dump(mode="json") if meta.usage is not None else None
        )
        self.ui_trace_writer.write_model_turn(
            turn=self._turn_count,
            rev=self.workspace.rev,
            model_id=meta.model_id,
            provider_id=meta.provider_id,
            finish_reason=meta.finish_reason,
            duration_seconds=duration_seconds,
            assistant_text=response.message.content,
            thinking_state=thinking_state,
            thinking_text=thinking_text,
            thinking_tokens=thinking_tokens,
            tool_calls=tool_calls_payload,
            usage=usage_payload,
        )

    def _execute_single_tool(
        self,
        call: LLMToolCall,
        *,
        staged: bool = False,
    ) -> tuple[ToolExecutionResult, str]:
        self._tool_call_args_by_id[call.call_id] = dict(call.arguments)
        tool_started = self.clock_fn()
        if staged:
            self.session_context.begin_staged_preview()
        try:
            outcome = self.registry.execute(call, self.session_context)  # type: ignore[arg-type]
        finally:
            if staged:
                self.session_context.end_staged_preview()
        tool_duration = max(0.0, self.clock_fn() - tool_started)
        if outcome.ok and call.name in INITIAL_SURVEY_TOOL_NAMES:
            self.session_context.initial_survey_tools_called.add(call.name)
        if outcome.ok and isinstance(outcome.result, Mapping):
            self.session_context.record_tool_handles(
                call.name, call.call_id, outcome.result, staged=staged
            )
        rationale_val = call.arguments.get("rationale")
        excerpt: dict[str, Any] = {
            "call_id": call.call_id,
            "ok": outcome.ok,
            "staged": staged,
        }
        if isinstance(rationale_val, str) and rationale_val.strip():
            excerpt["rationale"] = rationale_val.strip()
        if not outcome.ok and outcome.error is not None:
            excerpt["error_code"] = outcome.error.code
        self.workspace.emit_event(
            "tool_called",
            tool_name=call.name,
            summary=(
                f"{call.name}({call.call_id}) -> {'ok' if outcome.ok else 'error'}"
                + (
                    f" [{outcome.error.code}]"
                    if (not outcome.ok and outcome.error is not None)
                    else ""
                )
            ),
            payload_excerpt=excerpt,
        )
        if self.ui_trace_writer is not None:
            self.ui_trace_writer.write_tool_detail(
                turn=self._turn_count,
                rev=self.workspace.rev,
                call_id=call.call_id,
                tool_name=call.name,
                ok=outcome.ok,
                arguments=call.arguments,
                result=outcome.result,
                error=(
                    outcome.error.model_dump(mode="json")
                    if outcome.error is not None
                    else None
                ),
                duration_seconds=tool_duration,
            )
        result_json = outcome.model_dump_json()
        return outcome, result_json

    def _record_tool_outcome_for_stall(
        self,
        call: LLMToolCall,
        outcome: ToolExecutionResult,
    ) -> tuple[str | None, ProtocolStallError | None]:
        if outcome.ok:
            self._failure_window.append(None)
            self._protocol_window.append(False)
            return None, None
        code = (
            (outcome.error.code or "unclassified")
            if outcome.error is not None
            else "unclassified"
        )
        category = classify_tool_error_code(code)
        if category is ToolErrorCategory.EXPLORATORY:
            self._failure_window.append(None)
            self._protocol_window.append(False)
            return None, None

        subject_key = (
            (outcome.error.subject or "") if outcome.error is not None else ""
        )
        sig = (call.name, code, subject_key)
        # Deduplicate identical protocol failures within a single parallel turn so
        # N identical parallel errors count as at most 1 strike in the failure window.
        if sig in self._turn_seen_failure_sigs:
            return None, None
        self._turn_seen_failure_sigs.add(sig)
        self._failure_window.append(sig)
        if not self._turn_counted_window_failure:
            self._turn_counted_window_failure = True
            self._protocol_window.append(True)

        same_count = sum(1 for item in self._failure_window if item == sig)
        if same_count >= self.max_repeated_tool_failures:
            armed_turn = self._corrected_at_turn.get(sig)
            if armed_turn is not None:
                if self._turn_count > armed_turn:
                    return (
                        None,
                        ProtocolStallError(
                            f"Repeated tool failure stalled on {call.name} ({code})"
                        ),
                    )
                return None, None
            self._corrected_at_turn[sig] = self._turn_count
            return (
                f"PROTOCOL_CORRECTION: Repeated rejection on `{call.name}` ({code}). "
                "Inspect the error message and adjust arguments before retrying.",
                None,
            )

        proto_failures = sum(1 for item in self._protocol_window if item)
        if proto_failures >= self.max_window_protocol_failures:
            if self._window_corrected_at_turn is not None:
                if self._turn_count > self._window_corrected_at_turn:
                    return (
                        None,
                        ProtocolStallError(
                            f"Tool failure window saturated ({proto_failures}/{self.stall_window_calls})"
                        ),
                    )
                return None, None
            self._window_corrected_at_turn = self._turn_count
            return (
                "PROTOCOL_CORRECTION: Multiple consecutive protocol rejections detected. "
                "Re-read tool schemas and verify valid workspace IDs before continuing.",
                None,
            )
        return None, None

    def _append_phase_a_directive(self, directive: str) -> None:
        """Attach a Phase-A compaction directive onto a trailing TOOL message when possible.

        Appending onto ``prompt[-1]`` when its role is ``TOOL`` keeps
        ``prompt[0 .. len-2]`` 100% byte-identical and avoids introducing a new
        ``role='user'`` boundary that would strip prior ``reasoning_content`` in
        both ``LiteLLMProvider`` and server-side Jinja chat templates. The raw
        tool output in ``audit`` stays unmutated, with the directive recorded as
        a separate ``USER`` audit entry. Falls back to appending ``USER`` when
        the prompt does not end with a ``TOOL`` message.
        """
        if self._messages.prompt and self._messages.prompt[-1].role is MessageRole.TOOL:
            tail = self._messages.prompt[-1]
            combined = f"{tail.content}\n\n{directive}" if tail.content else directive
            self._messages.replace_prompt_content(
                len(self._messages.prompt) - 1, combined
            )
            self._messages.audit.append(
                LLMMessage(role=MessageRole.USER, content=directive)
            )
            return
        self._messages.append(LLMMessage(role=MessageRole.USER, content=directive))

    def _run_compaction(
        self,
        *,
        reason: Literal["soft_milestone", "prespill", "emergency", "voluntary"],
        definitions: tuple[LLMToolDefinition, ...],
        deferred_calls: Sequence[LLMToolCall] = (),
        precomputed_class_c: Mapping[str, tuple[ToolExecutionResult, str]] | None = None,
    ) -> CompactionNotebook:
        """Execute Phase A (KV-cache-safe tool_choice='auto') and Phase B (atomic 4-message reset)."""
        precomputed = precomputed_class_c or {}
        tokens_before = self._latest_prompt_tokens
        self.workspace.emit_event(
            "compaction_prespill_paused" if reason == "prespill" else "compaction_triggered",
            summary=f"Compaction started (reason={reason}, tokens={tokens_before}, deferred={len(deferred_calls)})",
            board=self.workspace._live_board_for_event(),
            payload_excerpt={
                "reason": reason,
                "tokens_before": tokens_before,
                "deferred_call_ids": [c.call_id for c in deferred_calls],
            },
        )

        # Deterministic emergency trim guard (>= 394k at C=400k) before Phase A call
        if self._latest_prompt_tokens >= self.thresholds.deterministic_emergency_trim_guard:
            stubbed, saved = apply_deterministic_emergency_trim(
                self._messages.prompt,
                current_tokens=self._latest_prompt_tokens,
                thresholds=self.thresholds,
                tool_bpt=self.tool_bpt_tracker.tool_bpt,
                tool_call_args_by_id=self._tool_call_args_by_id,
            )
            if stubbed > 0:
                self._latest_prompt_tokens = max(0, self._latest_prompt_tokens - saved)
                self.telemetry = self.telemetry.model_copy(
                    update={
                        "deterministic_emergency_trim_count": (
                            self.telemetry.deterministic_emergency_trim_count + stubbed
                        )
                    }
                )
                self._sync_context_telemetry()

        # Phase A.1: Leave Msg 0..2k untouched; close deferred call_k..call_n with ~35-tok stubs
        for call in deferred_calls:
            stub_content = build_deferred_tool_stub(call)
            self._messages.append(
                LLMMessage(
                    role=MessageRole.TOOL,
                    content=stub_content,
                    tool_call_id=call.call_id,
                    name=call.name,
                )
            )

        # Phase A.2: Attach [COMPACTION_REQUEST] onto trailing TOOL message when present
        # so zero new USER turns are introduced (preserving last_user == 1 and KV cache
        # across both LiteLLMProvider and server-side Jinja chat templates).
        req_prompt = build_compaction_request_prompt(
            self.workspace,
            reason=reason,
            deferred_calls=deferred_calls,
            thresholds=self.thresholds,
        )
        self._append_phase_a_directive(req_prompt)

        # Phase A.3: Call LLM with IDENTICAL tools=definitions and KV-cache-safe
        # tool_choice="auto" on attempt 0; escalate to tool_choice="none" on attempt 1
        # only if attempt 0 emitted stray tool calls without a parseable notebook.
        notebook: CompactionNotebook | None = None
        fallback_reason = "compaction_parse_failure"
        phase_a_tool_choice = "auto"
        for attempt in range(2):
            try:
                comp_resp = self._complete_provider_turn(
                    definitions, tool_choice=phase_a_tool_choice
                )
                self._messages.append(comp_resp.message)
                if comp_resp.message.tool_calls:
                    # Close stray tool calls cleanly in audit/message log (schema-clean audit trail)
                    for stray in comp_resp.message.tool_calls:
                        self._messages.append(
                            LLMMessage(
                                role=MessageRole.TOOL,
                                content=json.dumps(
                                    {
                                        "ok": False,
                                        "error": "Tool calls are forbidden during compaction; emit JSON CompactionNotebook only.",
                                    }
                                ),
                                tool_call_id=stray.call_id,
                                name=stray.name,
                            )
                        )
                    if (
                        attempt == 0
                        and comp_resp.metadata.finish_reason != "length"
                        and (comp_resp.message.content or "").strip()
                    ):
                        try:
                            notebook = parse_compaction_notebook(
                                comp_resp.message.content,
                                expected_rev=self.workspace.rev,
                            )
                            break
                        except Exception:
                            pass
                    fallback_reason = "stray_tool_call_during_compaction"
                    if attempt == 0:
                        phase_a_tool_choice = "none"
                        self._append_phase_a_directive(
                            "Retry: do NOT emit tool calls. Return ONLY the valid JSON "
                            f"CompactionNotebook for rev={self.workspace.rev}."
                        )
                    continue
                if comp_resp.metadata.finish_reason == "length":
                    fallback_reason = "compaction_truncated"
                    if attempt == 0:
                        self._append_phase_a_directive(
                            "Retry: your previous CompactionNotebook was truncated. "
                            f"Emit a concise valid JSON CompactionNotebook (<={3000} tokens) for rev={self.workspace.rev}."
                        )
                    continue
                notebook = parse_compaction_notebook(
                    comp_resp.message.content, expected_rev=self.workspace.rev
                )
                break
            except (RunBudgetExceeded, RunCancelled, ProviderError):
                raise
            except Exception as error:
                fallback_reason = f"{type(error).__name__}: {error}"
                if attempt == 0:
                    self._append_phase_a_directive(
                        f"Retry: invalid CompactionNotebook ({error}). "
                        f"Return ONLY valid JSON with rev={self.workspace.rev}, "
                        "non-empty immediate_next_steps, and no copied WorkingBoard tables."
                    )

        if notebook is None:
            recent_texts = [
                m.content
                for m in self._messages.audit[-12:]
                if m.role is MessageRole.ASSISTANT and m.content
            ]
            notebook = build_deterministic_fallback_notebook(
                self.workspace,
                handles=self.session_context.active_runtime_handles(),
                recent_assistant_texts=recent_texts,
                reason=fallback_reason,
            )

        # Phase B.0: Mid-Compaction HITL Race Guard!
        # Drain InterventionQueue AFTER Phase A returns and BEFORE executing deferred calls!
        mid_compaction_hitl = self._drain_human_interventions(
            inject_into_prompt=False,
            require_next_turn=True,
        )
        human_intervened_mid_compaction = bool(mid_compaction_hitl)

        # Phase B.1: Execute / deliver deferred calls in original order with both surgical guards
        auto_delivered: list[DeferredToolOutcome] = []
        for call in deferred_calls:
            if call.name == "read_working_board":
                # Guard 1: Deduplicate read_working_board against Section (1) WorkingBoard [rev=R]
                auto_delivered.append(
                    DeferredToolOutcome(
                        call_id=call.call_id,
                        tool_name=call.name,
                        status="pointer_to_board",
                        note=(
                            f"Satisfied directly by Section (1) WorkingBoard [rev={self.workspace.rev}] "
                            "above (deduplicated to avoid duplicating <=3.5k tokens)."
                        ),
                    )
                )
                continue

            if human_intervened_mid_compaction and is_mutating_tool(call.name, call.arguments):
                # Guard 2: Cancel deferred mutating calls when a human intervened during compaction
                auto_delivered.append(
                    DeferredToolOutcome(
                        call_id=call.call_id,
                        tool_name=call.name,
                        status="cancelled_hitl",
                        note=(
                            f"Cancelled deferred mutating call `{call.name}` ({call.call_id}) "
                            "because a human linguist intervened during compaction; inspect "
                            "Section (3) Verbatim HumanInterventionsLog and re-decide."
                        ),
                    )
                )
                continue

            if call.call_id in precomputed:
                outcome, result_json = precomputed[call.call_id]
                # Commit handles now that the deferred Class C call is being delivered!
                if outcome.ok and isinstance(outcome.result, Mapping):
                    self.session_context.record_tool_handles(
                        call.name, call.call_id, outcome.result, staged=False
                    )
                self._messages.audit.append(
                    LLMMessage(
                        role=MessageRole.TOOL,
                        content=result_json,
                        tool_call_id=call.call_id,
                        name=call.name,
                    )
                )
            else:
                self._tool_call_count += 1
                outcome, result_json = self._execute_single_tool(call, staged=False)
                # Also record raw tool execution into audit log for lossless persistence
                self._messages.audit.append(
                    LLMMessage(
                        role=MessageRole.TOOL,
                        content=result_json,
                        tool_call_id=call.call_id,
                        name=call.name,
                    )
                )

            auto_delivered.append(
                DeferredToolOutcome(
                    call_id=call.call_id,
                    tool_name=call.name,
                    status="delivered" if outcome.ok else "error",
                    payload=(
                        outcome.result
                        if outcome.ok
                        else (outcome.error.model_dump(mode="json") if outcome.error else {})
                    ),
                )
            )

        # Update compaction counters BEFORE rendering WorkingBoard so compaction_count reflects this reset
        counter_field = {
            "soft_milestone": "soft_compaction_count",
            "prespill": "prespill_compaction_count",
            "emergency": "emergency_compaction_count",
            "voluntary": "voluntary_compaction_count",
        }[reason]
        next_telemetry = self.telemetry.model_copy(
            update={
                counter_field: getattr(self.telemetry, counter_field) + 1,
                "last_compaction_turn": max(1, self._turn_count),
            }
        )

        # Phase B.2: Build fresh deterministic WorkingBoard + ActiveRuntimeHandles + 4-message reset
        handles = self.session_context.active_runtime_handles()
        fresh_board = self.workspace.render_working_board(
            context_tokens_used=0,
            context_ceiling_tokens=self.thresholds.ceiling_tokens,
            soft_compaction_watermark_tokens=self.thresholds.opportunistic_soft_watermark,
            hard_reserve_watermark_tokens=self.thresholds.hard_reserve_watermark,
            compaction_count=next_telemetry.total_compactions,
        )
        new_prompt = build_post_compaction_messages(
            system_message=self._system_message,
            initial_user_message=self._initial_user_message,
            notebook=notebook,
            working_board=fresh_board,
            handles=handles,
            human_interventions_log=self.session_context.human_interventions_log,
            auto_delivered_results=auto_delivered,
        )

        new_est_tokens = _estimate_prompt_tokens(new_prompt)
        # Re-stamp WorkingBoard context_tokens_used with the compact post-reset estimate
        fresh_board = fresh_board.model_copy(
            update={"context_tokens_used": new_est_tokens}
        )
        new_prompt = build_post_compaction_messages(
            system_message=self._system_message,
            initial_user_message=self._initial_user_message,
            notebook=notebook,
            working_board=fresh_board,
            handles=handles,
            human_interventions_log=self.session_context.human_interventions_log,
            auto_delivered_results=auto_delivered,
        )

        # Phase B.3: Atomically swap messages.prompt while keeping 100% raw history in messages.audit!
        self._messages.prompt = new_prompt
        self._messages.audit.append(new_prompt[3])
        prune_thinking = getattr(self.provider, "prune_thinking_blocks", None)
        if callable(prune_thinking):
            active_prompt_call_ids = {
                call.call_id
                for message in self._messages.prompt
                for call in message.tool_calls
            }
            prune_thinking(active_prompt_call_ids)

        reclaimed = max(0, tokens_before - new_est_tokens)
        self.telemetry = next_telemetry.model_copy(
            update={
                "tokens_reclaimed_total": next_telemetry.tokens_reclaimed_total + reclaimed,
            }
        )
        self.compaction_notebooks.append(notebook)
        self._latest_prompt_tokens = new_est_tokens
        self._last_observed_input_tokens = None
        self._pending_tool_bytes_since_last_request = 0
        self._sync_context_telemetry()

        self.workspace.emit_event(
            "compaction_completed",
            summary=(
                f"Compaction complete ({reason}): {tokens_before} -> {new_est_tokens} tok "
                f"(reclaimed {reclaimed} tok, rev={self.workspace.rev})"
            ),
            board=fresh_board,
            payload_excerpt={
                "reason": reason,
                "tokens_before": tokens_before,
                "tokens_after": new_est_tokens,
                "reclaimed_tokens": reclaimed,
                "auto_delivered_count": len(auto_delivered),
            },
        )
        if self.checkpoint_callback is not None:
            self.checkpoint_callback(self)
        return notebook

    def run(self) -> FamilySessionResult:
        """Execute the continuous family-wide session until finalization or budget limit."""
        definitions = self.registry.definitions()
        resumed_from_checkpoint = bool(
            getattr(self, "_resumed_from_checkpoint", False)
        )
        self._resumed_from_checkpoint = False
        if not resumed_from_checkpoint:
            self.workspace.emit_event(
                "session_started",
                summary=f"Started FamilySessionOrchestrator run {self.run_id} for {self.workspace.dataset_id}",
                board=self.workspace.render_working_board(
                    context_tokens_used=self._latest_prompt_tokens,
                    context_ceiling_tokens=self.thresholds.ceiling_tokens,
                    soft_compaction_watermark_tokens=self.thresholds.opportunistic_soft_watermark,
                    hard_reserve_watermark_tokens=self.thresholds.hard_reserve_watermark,
                    compaction_count=self.telemetry.total_compactions,
                ),
            )
            if (
                self.ui_trace_writer is not None
                and self.checkpoint_callback is not None
                and self.workspace.rev == 0
            ):
                self._sync_context_telemetry()
                self.checkpoint_callback(self)

        # Resume guard 1: heal any trailing ASSISTANT(tool_calls) with missing TOOL responses
        # independently on prompt and audit (preserving KV-cache prefix on already-answered calls).
        if not self.session_context.finalized:
            healed_prompt = _heal_trailing_partial_tool_batch(self._messages.prompt)
            _heal_trailing_partial_tool_batch(self._messages.audit)
            if healed_prompt > 0:
                self._latest_prompt_tokens = _estimate_prompt_tokens(
                    self._messages.prompt
                )
                self._sync_context_telemetry()

        # Resume guard 2: if resuming an unfinalized session whose prompt ends with an ASSISTANT
        # message lacking tool_calls (e.g. a leaked-markup or plain-text stop), sanitize raw
        # <|...|> control markup and append a USER continuation message.
        if (
            not self.session_context.finalized
            and self._messages.prompt
            and self._messages.prompt[-1].role is MessageRole.ASSISTANT
            and not self._messages.prompt[-1].tool_calls
        ):
            trailing = self._messages.prompt[-1]
            raw_trailing = trailing.content or ""
            cleaned_trailing = strip_model_control_markup(raw_trailing)
            if not cleaned_trailing:
                cleaned_trailing = "[unregistered tool attempt omitted]"
            if cleaned_trailing != raw_trailing:
                self._messages.prompt[-1] = trailing.model_copy(
                    update={"content": cleaned_trailing}
                )
            self._messages.append(
                LLMMessage(
                    role=MessageRole.USER,
                    content=(
                        "Session resumed before finalization (the previous turn emitted no "
                        "registered workspace tool call). Continue using only registered "
                        "workspace tools (e.g., link_semantic_shift, edit_cognate_clusters, "
                        "mark_borrowing, test_proto_assembly, commit_node_proto_lexicon) "
                        "and call finalize_reconstruction when complete."
                    ),
                )
            )
            self._latest_prompt_tokens = _estimate_prompt_tokens(self._messages.prompt)
            self._sync_context_telemetry()

        self._resumed_from_checkpoint = False
        while True:
            # Turn-boundary pause (checkpoint + 0-token idle until resumed) and stop check
            self._wait_if_paused_at_turn_boundary()
            if self.intervention_queue is not None and self.intervention_queue.stop_requested:
                break

            if self.max_turns is not None and self._turn_count >= self.max_turns:
                raise AgentLoopLimitError(
                    f"Family session reached max_turns={self.max_turns}"
                )
            self._check_run_budget()
            self._turn_count += 1
            self._turn_seen_failure_sigs.clear()
            self._turn_counted_window_failure = False
            prev_rev = self.workspace.rev
            self._sync_context_telemetry()

            # Turn-boundary HITL drain (verbatim injection + 1-turn Human-Reply Shield)
            self._drain_human_interventions(inject_into_prompt=True)

            self.workspace.emit_event(
                "turn_started",
                summary=f"Turn {self._turn_count} started (rev={self.workspace.rev}, tokens={self._latest_prompt_tokens})",
                payload_excerpt={"turn_count": self._turn_count},
            )

            turn_started_mono = self.clock_fn()
            response = self._complete_provider_turn(definitions, tool_choice="auto")
            turn_duration = max(0.0, self.clock_fn() - turn_started_mono)
            self._emit_ui_trace_model_turn(response, duration_seconds=turn_duration)
            reply = response.message
            self._messages.append(reply)

            # Truncation recovery without any turn-countdown pressure prompt
            if response.metadata.finish_reason == "length" and not reply.tool_calls:
                self._truncated_count += 1
                if self._truncated_count >= self.max_truncated_responses:
                    raise ProtocolStallError(
                        f"Exceeded max_truncated_responses={self.max_truncated_responses} without tool calls"
                    )
                self._messages.append(
                    LLMMessage(
                        role=MessageRole.USER,
                        content=(
                            "Your previous response was truncated before emitting a tool call. "
                            "Emit a concise tool call directly."
                        ),
                    )
                )
                continue

            if not reply.tool_calls:
                # Model responded with plain text (no tool calls); wait/finish only if finalized
                if self.session_context.finalized or not self.require_explicit_finalize:
                    break
                self._consecutive_no_tool_turns += 1
                if self._consecutive_no_tool_turns >= self.max_no_tool_turns:
                    break
                self._messages.append(
                    LLMMessage(
                        role=MessageRole.USER,
                        content=(
                            "No registered workspace tool call was emitted, and the session is "
                            "not yet finalized. Call a registered workspace tool (e.g., "
                            "link_semantic_shift, edit_cognate_clusters, mark_borrowing, "
                            "test_proto_assembly, commit_node_proto_lexicon, edit_branch_rules) "
                            "to continue, or call finalize_reconstruction when complete."
                        ),
                    )
                )
                continue

            self._truncated_count = 0
            self._consecutive_no_tool_turns = 0
            turn_delta_tokens = self.tool_bpt_tracker.estimate_tokens(
                _message_utf8_bytes(reply)
            )
            if (
                response.metadata.usage is not None
                and response.metadata.usage.output_tokens is not None
            ):
                turn_delta_tokens = max(
                    turn_delta_tokens, int(response.metadata.usage.output_tokens)
                )

            batch = list(reply.tool_calls)
            saw_a1_milestone = False
            pending_correction: str | None = None
            pending_stall: ProtocolStallError | None = None
            compacted_this_turn = False
            turn_executed_any_tool = False
            answered_call_ids: set[str] = set()
            self.session_context.pending_voluntary_compaction = None

            idx = 0
            try:
                while idx < len(batch):
                    call = batch[idx]
                    if (
                        self.max_tool_calls is not None
                        and self._tool_call_count >= self.max_tool_calls
                    ):
                        raise AgentLoopLimitError(
                            f"Family session reached max_tool_calls={self.max_tool_calls}"
                        )

                    cls = classify_tool_interruptibility(call.name, call.arguments)
                    projected_before = self._latest_prompt_tokens + turn_delta_tokens

                    # Cutpoint 3: Emergency Stop (>= 390,500 at C=400k) pre-empts any non-terminal call
                    if (
                        cls is not InterruptibilityClass.B
                        and self._latest_prompt_tokens >= self.thresholds.min_compaction_floor
                        and projected_before >= self.thresholds.emergency_stop_watermark
                    ):
                        self._run_compaction(
                            reason="emergency",
                            definitions=definitions,
                            deferred_calls=batch[idx:],
                        )
                        compacted_this_turn = True
                        break

                    # Class A1 / A2: Never pre-interrupt below 390.5k (includes [388k, 390.5k) grace band!)
                    if cls in (InterruptibilityClass.A1, InterruptibilityClass.A2):
                        self._tool_call_count += 1
                        turn_executed_any_tool = True
                        outcome, result_json = self._execute_single_tool(call, staged=False)
                        self._messages.append(
                            LLMMessage(
                                role=MessageRole.TOOL,
                                content=result_json,
                                tool_call_id=call.call_id,
                                name=call.name,
                            )
                        )
                        answered_call_ids.add(call.call_id)
                        payload_bytes = len(result_json.encode("utf-8"))
                        self._pending_tool_bytes_since_last_request += payload_bytes
                        turn_delta_tokens += self.tool_bpt_tracker.estimate_tokens(payload_bytes)
                        if cls is InterruptibilityClass.A1 and outcome.ok:
                            saw_a1_milestone = True
                        corr, stall_err = self._record_tool_outcome_for_stall(call, outcome)
                        if corr is not None:
                            pending_correction = corr
                        if stall_err is not None and pending_stall is None:
                            pending_stall = stall_err
                        idx += 1
                        continue

                    # Class B: Terminal (finalize_reconstruction) & HITL (ask_linguist)
                    if cls is InterruptibilityClass.B:
                        self._tool_call_count += 1
                        turn_executed_any_tool = True
                        outcome, result_json = self._execute_single_tool(call, staged=False)
                        payload_bytes = len(result_json.encode("utf-8"))
                        est_result_tokens = self.tool_bpt_tracker.estimate_tokens(payload_bytes)

                        if call.name == "finalize_reconstruction":
                            accepted = bool(
                                outcome.ok
                                and isinstance(outcome.result, Mapping)
                                and outcome.result.get("accepted", True)
                            )
                            if accepted:
                                self.session_context.finalized = True
                                self.session_context.finalize_payload = (
                                    dict(outcome.result) if isinstance(outcome.result, Mapping) else {}
                                )
                                self._messages.append(
                                    LLMMessage(
                                        role=MessageRole.TOOL,
                                        content=result_json,
                                        tool_call_id=call.call_id,
                                        name=call.name,
                                    )
                                )
                                answered_call_ids.add(call.call_id)
                                self.workspace.emit_event(
                                    "session_finalized",
                                    tool_name=call.name,
                                    summary=f"Reconstruction finalized at rev={self.workspace.rev}",
                                    board=self.workspace.render_working_board(
                                        context_tokens_used=self._latest_prompt_tokens,
                                        context_ceiling_tokens=self.thresholds.ceiling_tokens,
                                        soft_compaction_watermark_tokens=self.thresholds.opportunistic_soft_watermark,
                                        hard_reserve_watermark_tokens=self.thresholds.hard_reserve_watermark,
                                        compaction_count=self.telemetry.total_compactions,
                                    ),
                                    payload_excerpt={
                                        "declared_ambiguities": list(
                                            self.workspace.declared_ambiguities
                                        ),
                                        "final_summary_notes": self.workspace.final_summary_notes,
                                        "root_ambiguity_declared": (
                                            self.workspace.root_ambiguity_declared
                                        ),
                                    },
                                )
                                break
                            # Bulky R07 rejection that would spill breaches Cutpoint 2!
                            if (
                                self._latest_prompt_tokens >= self.thresholds.min_compaction_floor
                                and projected_before + est_result_tokens
                                > self.thresholds.hard_reserve_watermark
                            ):
                                self._run_compaction(
                                    reason="prespill",
                                    definitions=definitions,
                                    deferred_calls=batch[idx:],
                                    precomputed_class_c={call.call_id: (outcome, result_json)},
                                )
                                compacted_this_turn = True
                                break

                        self._messages.append(
                            LLMMessage(
                                role=MessageRole.TOOL,
                                content=result_json,
                                tool_call_id=call.call_id,
                                name=call.name,
                            )
                        )
                        answered_call_ids.add(call.call_id)
                        self._pending_tool_bytes_since_last_request += payload_bytes
                        turn_delta_tokens += est_result_tokens
                        if call.name == "ask_linguist" and outcome.ok and isinstance(outcome.result, Mapping):
                            reply_text = str(
                                outcome.result.get("human_reply")
                                or outcome.result.get("answer")
                                or outcome.result.get("response")
                                or ""
                            ).strip()
                            if reply_text:
                                raw_hitl_id = outcome.result.get("intervention_id")
                                hitl_id = (
                                    str(raw_hitl_id)
                                    if isinstance(raw_hitl_id, str) and raw_hitl_id.strip()
                                    else self.workspace.id_allocator.next_intervention_id()
                                )
                                self.workspace.id_allocator.observe("intervention", hitl_id)
                                if self.intervention_queue is not None:
                                    self.intervention_queue.observe_id(hitl_id)
                                hitl_msg = HumanInterventionMessage(
                                    intervention_id=hitl_id,
                                    timestamp_utc=str(
                                        outcome.result.get("timestamp_utc") or "1970-01-01T00:00:00Z"
                                    ),
                                    source="ask_linguist",
                                    text=reply_text,
                                    delivered_at_rev=self.workspace.rev,
                                )
                                self.session_context.human_interventions_log.append(hitl_msg)
                            self._human_reply_shield_active = True
                            self._human_shield_min_clear_turn = self._turn_count + 1
                        corr, stall_err = self._record_tool_outcome_for_stall(call, outcome)
                        if corr is not None:
                            pending_correction = corr
                        if stall_err is not None and pending_stall is None:
                            pending_stall = stall_err
                        idx += 1
                        continue

                    # Class C: Whole-Suffix Shadow-Measure Spill Check starting at first Class C call_k!
                    c_run_end = idx
                    while (
                        c_run_end < len(batch)
                        and classify_tool_interruptibility(
                            batch[c_run_end].name, batch[c_run_end].arguments
                        )
                        is InterruptibilityClass.C
                    ):
                        c_run_end += 1

                    shadow_results: dict[str, tuple[ToolExecutionResult, str]] = {}
                    cumulative_c_tokens = 0
                    spilled = False

                    for j in range(idx, c_run_end):
                        c_call = batch[j]
                        if (
                            self.max_tool_calls is not None
                            and self._tool_call_count >= self.max_tool_calls
                        ):
                            raise AgentLoopLimitError(
                                f"Family session reached max_tool_calls={self.max_tool_calls}"
                            )
                        self._tool_call_count += 1
                        is_staged = c_call.name in STAGED_PREVIEW_CLASS_C_TOOLS
                        c_outcome, c_json = self._execute_single_tool(
                            c_call, staged=is_staged
                        )
                        c_bytes = len(c_json.encode("utf-8"))
                        c_est_tokens = self.tool_bpt_tracker.estimate_tokens(c_bytes)
                        shadow_results[c_call.call_id] = (c_outcome, c_json)
                        cumulative_c_tokens += c_est_tokens

                        if (
                            self._latest_prompt_tokens >= self.thresholds.min_compaction_floor
                            and self._latest_prompt_tokens + turn_delta_tokens + cumulative_c_tokens
                            > self.thresholds.hard_reserve_watermark
                        ):
                            # Cutpoint 2 Pre-Spill! Stop executing call_{j+1..n} pre-compaction
                            # and defer the ENTIRE suffix batch[idx:] together in original order!
                            self.session_context.discard_staged_previews()
                            self._run_compaction(
                                reason="prespill",
                                definitions=definitions,
                                deferred_calls=batch[idx:],
                                precomputed_class_c=shadow_results,
                            )
                            spilled = True
                            compacted_this_turn = True
                            break

                    if spilled:
                        break

                    # Whole Class C run fits cleanly <= hard_reserve_watermark: deliver immediately (zero wasted CPU!)
                    self.session_context.commit_staged_previews()
                    for j in range(idx, c_run_end):
                        c_call = batch[j]
                        c_outcome, c_json = shadow_results[c_call.call_id]
                        turn_executed_any_tool = True
                        self._messages.append(
                            LLMMessage(
                                role=MessageRole.TOOL,
                                content=c_json,
                                tool_call_id=c_call.call_id,
                                name=c_call.name,
                            )
                        )
                        answered_call_ids.add(c_call.call_id)
                        c_bytes = len(c_json.encode("utf-8"))
                        self._pending_tool_bytes_since_last_request += c_bytes
                        turn_delta_tokens += self.tool_bpt_tracker.estimate_tokens(c_bytes)
                        corr, stall_err = self._record_tool_outcome_for_stall(c_call, c_outcome)
                        if corr is not None:
                            pending_correction = corr
                        if stall_err is not None and pending_stall is None:
                            pending_stall = stall_err
                    idx = c_run_end
            finally:
                if not compacted_this_turn:
                    # Only synthesize closures if this turn's reply+TOOL tail is still at the end
                    # of prompt (e.g., Phase A.1 of an aborted compaction has not appended
                    # deferred stubs + COMPACTION_REQUEST).
                    tail_idx = len(self._messages.prompt) - 1
                    while (
                        tail_idx >= 0
                        and self._messages.prompt[tail_idx].role is MessageRole.TOOL
                    ):
                        tail_idx -= 1
                    if tail_idx >= 0 and self._messages.prompt[tail_idx] is reply:
                        existing_tail_ids = {
                            m.tool_call_id
                            for m in self._messages.prompt[tail_idx + 1 :]
                            if m.role is MessageRole.TOOL and m.tool_call_id
                        }
                        aborted_payload: str | None = None
                        appended_closures = 0
                        for rem_call in batch:
                            if (
                                rem_call.call_id in answered_call_ids
                                or rem_call.call_id in existing_tail_ids
                            ):
                                continue
                            if aborted_payload is None:
                                aborted_payload = _build_batch_aborted_payload(
                                    "Skipped due to earlier turn interruption."
                                )
                            self._messages.append(
                                LLMMessage(
                                    role=MessageRole.TOOL,
                                    content=aborted_payload,
                                    tool_call_id=rem_call.call_id,
                                    name=rem_call.name,
                                )
                            )
                            answered_call_ids.add(rem_call.call_id)
                            appended_closures += 1
                        if appended_closures > 0:
                            self.session_context.discard_staged_previews()
                            self._latest_prompt_tokens = _estimate_prompt_tokens(
                                self._messages.prompt
                            )
                            self._sync_context_telemetry()

            if self.session_context.finalized:
                if (
                    self.workspace.rev != prev_rev
                    and self.checkpoint_callback is not None
                ):
                    self._sync_context_telemetry()
                    self.checkpoint_callback(self)
                break

            if pending_stall is not None:
                if not compacted_this_turn:
                    self._latest_prompt_tokens += turn_delta_tokens
                    self._sync_context_telemetry()
                raise pending_stall

            # Advance projected prompt tokens if we did not compact this turn
            if not compacted_this_turn:
                self._latest_prompt_tokens += turn_delta_tokens
                self._sync_context_telemetry()

                # Check post-tool HITL drain before Soft-Zone decision
                self._drain_human_interventions(
                    inject_into_prompt=True,
                    require_next_turn=True,
                )

                # Voluntary compact_context (Class A1) takes priority if requested cleanly
                if (
                    self.session_context.pending_voluntary_compaction is not None
                    and pending_correction is None
                    and self.telemetry.last_compaction_turn != self._turn_count
                ):
                    self.session_context.pending_voluntary_compaction = None
                    self._run_compaction(
                        reason="voluntary",
                        definitions=definitions,
                    )
                    compacted_this_turn = True
                # Cutpoint 1: Post-A1 Soft-Zone opportunistic compaction ([330k-388k])
                elif (
                    saw_a1_milestone
                    and self._latest_prompt_tokens
                    >= self.thresholds.opportunistic_soft_watermark
                    and pending_correction is None
                    and not self._human_reply_shield_active
                    and self.telemetry.last_compaction_turn != self._turn_count
                ):
                    self._run_compaction(
                        reason="soft_milestone",
                        definitions=definitions,
                    )
                    compacted_this_turn = True

            if pending_correction is not None:
                self._messages.append(
                    LLMMessage(role=MessageRole.USER, content=pending_correction)
                )

            # Clear 1-turn Human-Reply Shield once the agent has completed a responsive tool turn
            # at or after ``_human_shield_min_clear_turn``.
            if (
                self._human_reply_shield_active
                and turn_executed_any_tool
                and (
                    self._human_shield_min_clear_turn is None
                    or self._turn_count >= self._human_shield_min_clear_turn
                )
            ):
                self._human_reply_shield_active = False
                self._human_shield_min_clear_turn = None

            if (
                not compacted_this_turn
                and self.workspace.rev != prev_rev
                and self.checkpoint_callback is not None
            ):
                self._sync_context_telemetry()
                self.checkpoint_callback(self)

        final_board = self.workspace.render_working_board(
            context_tokens_used=self._latest_prompt_tokens,
            context_ceiling_tokens=self.thresholds.ceiling_tokens,
            soft_compaction_watermark_tokens=self.thresholds.opportunistic_soft_watermark,
            hard_reserve_watermark_tokens=self.thresholds.hard_reserve_watermark,
            compaction_count=self.telemetry.total_compactions,
        )
        return FamilySessionResult(
            run_id=self.run_id,
            dataset_id=self.workspace.dataset_id,
            final_rev=self.workspace.rev,
            turn_count=self._turn_count,
            tool_call_count=self._tool_call_count,
            finalized=self.session_context.finalized,
            working_board=final_board,
            compaction_telemetry=self.telemetry,
            tool_bpt_state=self.tool_bpt_tracker.state(),
            compaction_notebooks=tuple(self.compaction_notebooks),
            human_interventions_log=tuple(self.session_context.human_interventions_log),
            prompt_messages=tuple(self._messages.prompt),
            audit_messages=tuple(self._messages.audit),
            total_cost_usd=round(self._total_cost_usd, 6),
            responses_without_cost=self._responses_without_cost,
            elapsed_seconds=round(self._elapsed_seconds(), 4),
            usage_totals=self._usage_totals,
        )

    def export_workspace_checkpoint_state(self) -> Any:
        """Export full v4.0 ``WorkspaceSessionCheckpoint`` payload for atomic persistence."""
        from cognate_reconstruction.traversal.checkpoint import WorkspaceSessionCheckpoint

        latest_snap, delta_journal, id_counters = self.workspace.export_checkpoint_state()
        stored_hyps, units_v3_maps = self.workspace.export_runtime_state()
        active_call_ids = {
            call.call_id
            for message in self._messages.prompt
            for call in message.tool_calls
        }
        provider_thought_signatures: dict[str, str] = {}
        export_signatures = getattr(self.provider, "export_thought_signatures", None)
        if callable(export_signatures):
            provider_thought_signatures = dict(
                export_signatures(active_call_ids=active_call_ids)
            )
        provider_reasoning_history: dict[str, tuple[str, int]] = {}
        export_reasoning = getattr(self.provider, "export_reasoning_history", None)
        if callable(export_reasoning):
            provider_reasoning_history = dict(
                export_reasoning(active_call_ids=active_call_ids)
            )
        provider_thinking_blocks: dict[str, list[dict[str, Any]]] = {}
        export_thinking = getattr(self.provider, "export_thinking_blocks", None)
        if callable(export_thinking):
            provider_thinking_blocks = dict(
                export_thinking(active_call_ids=active_call_ids)
            )
        return WorkspaceSessionCheckpoint(
            dataset_id=self.workspace.dataset_id,
            wordlist_input=self.workspace.wordlist_input,
            latest_snapshot=latest_snap,
            delta_journal=delta_journal,
            id_counters=id_counters,
            active_focus_node_ids=latest_snap.active_focus_node_ids,
            prompt_messages=tuple(self._messages.prompt),
            audit_messages=tuple(self._messages.audit),
            human_interventions_log=tuple(self.session_context.human_interventions_log),
            compaction_notebooks=tuple(self.compaction_notebooks),
            tool_bpt_state=self.tool_bpt_tracker.state(),
            compaction_telemetry=self.telemetry,
            active_runtime_handles=self.session_context.active_runtime_handles(),
            turn_count=self._turn_count,
            tool_call_count=self._tool_call_count,
            compaction_watermark_tokens=self.thresholds.ceiling_tokens,
            human_reply_shield_active=self._human_reply_shield_active,
            finalized=self.session_context.finalized,
            finalize_rejection_count=self.session_context.finalize_rejection_count,
            ask_linguist_calls_used=self.session_context.ask_linguist_calls_used,
            last_ask_linguist_turn=self.session_context.last_ask_linguist_turn,
            initial_survey_tools_called=tuple(
                sorted(self.session_context.initial_survey_tools_called)
            ),
            last_event_id=self.workspace.last_event_id,
            inbox_offset=(
                self.intervention_queue.inbox_offset
                if self.intervention_queue is not None
                else 0
            ),
            stored_node_hypotheses=stored_hyps,
            units_v3_id_maps=units_v3_maps,
            provider_thought_signatures=provider_thought_signatures,
            provider_reasoning_history=provider_reasoning_history,
            provider_thinking_blocks=provider_thinking_blocks,
            cumulative_cost_usd=round(self._total_cost_usd, 6),
            cumulative_elapsed_seconds=round(self._elapsed_seconds(), 4),
            responses_without_cost=self._responses_without_cost,
            first_finalize_branch_exact_rates={
                str(k): float(v)
                for k, v in (
                    getattr(
                        self.session_context,
                        "first_finalize_branch_exact_rates",
                        None,
                    )
                    or {}
                ).items()
            },
            first_finalize_branch_residual_counts={
                str(k): int(v)
                for k, v in (
                    getattr(
                        self.session_context,
                        "first_finalize_branch_residual_counts",
                        None,
                    )
                    or {}
                ).items()
            },
            first_finalize_rev=getattr(
                self.session_context, "first_finalize_rev", None
            ),
            last_finalize_branch_exact_rates={
                str(k): float(v)
                for k, v in (
                    getattr(
                        self.session_context,
                        "last_finalize_branch_exact_rates",
                        None,
                    )
                    or {}
                ).items()
            },
            last_finalize_branch_residual_counts={
                str(k): int(v)
                for k, v in (
                    getattr(
                        self.session_context,
                        "last_finalize_branch_residual_counts",
                        None,
                    )
                    or {}
                ).items()
            },
            last_finalize_e2e_bled_rule_apps={
                str(ek): {
                    str(rid): int(cnt)
                    for rid, cnt in rmap.items()
                }
                for ek, rmap in (
                    getattr(
                        self.session_context,
                        "last_finalize_e2e_bled_rule_apps",
                        None,
                    )
                    or {}
                ).items()
                if isinstance(rmap, Mapping)
            },
            last_finalize_rev=getattr(
                self.session_context, "last_finalize_rev", None
            ),
            usage_totals=self._usage_totals,
        )

    @classmethod
    def from_workspace_checkpoint_state(
        cls,
        provider: LLMProvider,
        session_state: Any,
        *,
        registry: ToolRegistry | None = None,
        instructions: str = DEFAULT_FAMILY_SYSTEM_INSTRUCTIONS,
        compaction_watermark_tokens: int | None = None,
        max_turns: int | str | None = None,
        max_turns_explicit: bool = False,
        max_tool_calls: int | str | None = None,
        max_tool_calls_explicit: bool = False,
        max_total_cost_usd: float | None = None,
        unknown_cost_reserve_usd: float | None = None,
        max_run_seconds: float | None = None,
        max_retries: int = 6,
        retry_backoff_seconds: float = 10.0,
        max_retry_seconds: float | None = None,
        retry_max_delay_seconds: float = 60.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        jitter_fn: Callable[[float], float] = lambda _: 0.0,
        require_explicit_finalize: bool = False,
        max_no_tool_turns: int = 3,
        hitl_drain_fn: HitlDrainFn | None = None,
        intervention_queue: InterventionQueue | None = None,
        event_listener: EventListener | None = None,
        event_bus: WorkspaceEventBus | None = None,
        ui_trace_writer: UITraceWriter | None = None,
        checkpoint_callback: Callable[[FamilySessionOrchestrator], None] | None = None,
        enable_ask_linguist: bool = False,
        ask_linguist_responder: AskLinguistResponder | None = None,
        max_ask_linguist_calls: int = DEFAULT_MAX_ASK_LINGUIST_CALLS,
        min_turns_between_asks: int = DEFAULT_MIN_TURNS_BETWEEN_ASKS,
        request_journal: RequestJournal | None = None,
        resumed_journal_records: Sequence[Mapping[str, Any]] | None = None,
        run_dir: str | Path | None = None,
        run_id: str | None = None,
    ) -> FamilySessionOrchestrator:
        """Resume a continuous family session seamlessly from a v4.0 checkpoint."""
        workspace = FamilyWorkspace.from_checkpoint_state(
            session_state.wordlist_input,
            latest_snapshot=session_state.latest_snapshot,
            delta_journal=session_state.delta_journal,
            id_counters=session_state.id_counters,
            stored_node_hypotheses=getattr(
                session_state, "stored_node_hypotheses", None
            ),
            units_v3_id_maps=getattr(session_state, "units_v3_id_maps", None),
            last_event_id=int(getattr(session_state, "last_event_id", 0)),
        )
        effective_wm = (
            compaction_watermark_tokens
            if compaction_watermark_tokens is not None
            else session_state.compaction_watermark_tokens
        )
        orch = cls(
            provider,
            workspace,
            registry=registry,
            instructions=instructions,
            compaction_watermark_tokens=effective_wm,
            max_turns=max_turns,
            max_turns_explicit=max_turns_explicit,
            max_tool_calls=max_tool_calls,
            max_tool_calls_explicit=max_tool_calls_explicit,
            max_total_cost_usd=max_total_cost_usd,
            unknown_cost_reserve_usd=unknown_cost_reserve_usd,
            max_run_seconds=max_run_seconds,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
            max_retry_seconds=max_retry_seconds,
            retry_max_delay_seconds=retry_max_delay_seconds,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
            jitter_fn=jitter_fn,
            require_explicit_finalize=require_explicit_finalize,
            max_no_tool_turns=max_no_tool_turns,
            hitl_drain_fn=hitl_drain_fn,
            intervention_queue=intervention_queue,
            event_listener=event_listener,
            event_bus=event_bus,
            ui_trace_writer=ui_trace_writer,
            checkpoint_callback=checkpoint_callback,
            enable_ask_linguist=enable_ask_linguist,
            ask_linguist_responder=ask_linguist_responder,
            max_ask_linguist_calls=max_ask_linguist_calls,
            min_turns_between_asks=min_turns_between_asks,
            request_journal=request_journal,
            run_dir=run_dir,
            run_id=run_id,
        )
        orch.session_context = FamilySessionContext(
            workspace,
            thresholds=orch.thresholds,
            handles=session_state.active_runtime_handles,
            enable_ask_linguist=enable_ask_linguist,
            max_ask_linguist_calls=max_ask_linguist_calls,
            min_turns_between_asks=min_turns_between_asks,
            ask_linguist_responder=ask_linguist_responder,
            intervention_queue=intervention_queue,
            run_dir=run_dir,
        )
        orch.session_context.human_interventions_log = list(
            session_state.human_interventions_log
        )
        for prior_hitl in orch.session_context.human_interventions_log:
            orch.workspace.id_allocator.observe("intervention", prior_hitl.intervention_id)
        if intervention_queue is not None:
            saved_offset = int(getattr(session_state, "inbox_offset", 0))
            if saved_offset > intervention_queue.inbox_offset:
                intervention_queue.set_inbox_offset(saved_offset)
            intervention_queue.bind_id_allocator(
                orch.workspace.id_allocator.next_intervention_id,
                on_observe_id=lambda eid: orch.workspace.id_allocator.observe(
                    "intervention", eid
                ),
                existing_ids=[
                    m.intervention_id
                    for m in orch.session_context.human_interventions_log
                ],
            )
        orch.session_context.finalized = bool(session_state.finalized)
        orch.session_context.finalize_rejection_count = int(
            getattr(session_state, "finalize_rejection_count", 0)
        )
        orch.session_context.first_finalize_branch_exact_rates = {
            str(k): float(v)
            for k, v in (
                getattr(session_state, "first_finalize_branch_exact_rates", None) or {}
            ).items()
        }
        orch.session_context.first_finalize_branch_residual_counts = {
            str(k): int(v)
            for k, v in (
                getattr(session_state, "first_finalize_branch_residual_counts", None)
                or {}
            ).items()
        }
        raw_first_finalize_rev = getattr(session_state, "first_finalize_rev", None)
        orch.session_context.first_finalize_rev = (
            int(raw_first_finalize_rev)
            if isinstance(raw_first_finalize_rev, int)
            and not isinstance(raw_first_finalize_rev, bool)
            else None
        )
        orch.session_context.last_finalize_branch_exact_rates = {
            str(k): float(v)
            for k, v in (
                getattr(session_state, "last_finalize_branch_exact_rates", None) or {}
            ).items()
        }
        orch.session_context.last_finalize_branch_residual_counts = {
            str(k): int(v)
            for k, v in (
                getattr(session_state, "last_finalize_branch_residual_counts", None)
                or {}
            ).items()
        }
        orch.session_context.last_finalize_e2e_bled_rule_apps = {
            str(ek): {str(rid): int(cnt) for rid, cnt in rmap.items()}
            for ek, rmap in (
                getattr(session_state, "last_finalize_e2e_bled_rule_apps", None) or {}
            ).items()
            if isinstance(rmap, Mapping)
        }
        raw_last_finalize_rev = getattr(session_state, "last_finalize_rev", None)
        orch.session_context.last_finalize_rev = (
            int(raw_last_finalize_rev)
            if isinstance(raw_last_finalize_rev, int)
            and not isinstance(raw_last_finalize_rev, bool)
            else None
        )
        orch.session_context.ask_linguist_calls_used = int(
            getattr(session_state, "ask_linguist_calls_used", 0)
        )
        orch.session_context.last_ask_linguist_turn = getattr(
            session_state, "last_ask_linguist_turn", None
        )
        orch.session_context.initial_survey_tools_called = set(
            getattr(session_state, "initial_survey_tools_called", ())
        )
        orch.tool_bpt_tracker = ToolBptTracker(session_state.tool_bpt_state)
        orch.telemetry = copy.deepcopy(session_state.compaction_telemetry)
        orch.compaction_notebooks = list(session_state.compaction_notebooks)
        if session_state.prompt_messages:
            orch._messages = _MessageLog(
                audit=list(session_state.audit_messages),
                prompt=list(session_state.prompt_messages),
            )
            orch._system_message = orch._messages.prompt[0]
            if len(orch._messages.prompt) > 1:
                orch._initial_user_message = orch._messages.prompt[1]
        else:
            # Stitched hierarchical v4.0 checkpoints persist prompt_messages=():
            # seed a crisp [SYSTEM, USER] prompt over the stitched WorkingBoard!
            seed_prompt = [orch._system_message, orch._initial_user_message]
            audit_msgs = list(session_state.audit_messages) or list(seed_prompt)
            orch._messages = _MessageLog(audit=audit_msgs, prompt=seed_prompt)
        persisted_signatures = getattr(
            session_state, "provider_thought_signatures", None
        )
        restore_signatures = getattr(
            orch.provider, "restore_thought_signatures", None
        )
        if persisted_signatures and callable(restore_signatures):
            restore_signatures(persisted_signatures)
        persisted_reasoning = getattr(
            session_state, "provider_reasoning_history", None
        )
        restore_reasoning = getattr(
            orch.provider, "restore_reasoning_history", None
        )
        if persisted_reasoning and callable(restore_reasoning):
            restore_reasoning(persisted_reasoning)
        persisted_thinking_blocks = getattr(
            session_state, "provider_thinking_blocks", None
        )
        restore_thinking_blocks = getattr(
            orch.provider, "restore_thinking_blocks", None
        )
        if persisted_thinking_blocks and callable(restore_thinking_blocks):
            restore_thinking_blocks(persisted_thinking_blocks)
        orch._turn_count = int(session_state.turn_count)
        orch._tool_call_count = int(session_state.tool_call_count)
        base_cost = float(getattr(session_state, "cumulative_cost_usd", 0.0) or 0.0)
        base_elapsed = float(
            getattr(session_state, "cumulative_elapsed_seconds", 0.0) or 0.0
        )
        base_responses_without_cost = int(
            getattr(session_state, "responses_without_cost", 0) or 0
        )
        raw_usage = getattr(session_state, "usage_totals", None)
        base_usage = (
            raw_usage
            if isinstance(raw_usage, SessionUsageTotals)
            else SessionUsageTotals()
        )
        (
            reconciled_cost,
            reconciled_elapsed,
            reconciled_usage,
            max_attempt,
            reconciled_responses_without_cost,
        ) = _reconcile_workspace_resume_usage(
            base_cost_usd=base_cost,
            base_elapsed_seconds=base_elapsed,
            base_usage_totals=base_usage,
            turn_count=orch._turn_count,
            tool_call_count=orch._tool_call_count,
            journal_records=resumed_journal_records,
            base_responses_without_cost=base_responses_without_cost,
        )
        orch._total_cost_usd = reconciled_cost
        orch._prior_elapsed_seconds = reconciled_elapsed
        orch._responses_without_cost = reconciled_responses_without_cost
        orch._usage_totals = reconciled_usage
        orch._journal_attempt = max_attempt
        orch._human_reply_shield_active = bool(session_state.human_reply_shield_active)
        healed_prompt_calls: list[LLMToolCall] = []
        if not orch.session_context.finalized:
            healed_prompt_calls = _heal_trailing_partial_tool_batch_calls(
                orch._messages.prompt
            )
            _heal_trailing_partial_tool_batch_calls(orch._messages.audit)
        orch._latest_prompt_tokens = _estimate_prompt_tokens(orch._messages.prompt)
        orch._sync_context_telemetry()
        orch._resumed_from_checkpoint = True
        orch.workspace.emit_event(
            "session_resumed",
            summary=f"Resumed family session {orch.run_id} at rev={workspace.rev}, turn={orch._turn_count}",
            board=orch.workspace._live_board_for_event(),
            payload_excerpt={"turn_count": orch._turn_count},
        )
        for call in healed_prompt_calls:
            orch.workspace.emit_event(
                "tool_called",
                tool_name=call.name,
                summary=f"{call.name}({call.call_id}) -> error [batch-aborted] (healed on resume)",
                payload_excerpt={
                    "tool_name": call.name,
                    "call_id": call.call_id,
                    "ok": False,
                    "error_code": "batch-aborted",
                    "healed_on_resume": True,
                },
            )
            if orch.ui_trace_writer is not None:
                orch.ui_trace_writer.write_tool_detail(
                    turn=orch._turn_count,
                    rev=workspace.rev,
                    call_id=call.call_id,
                    tool_name=call.name,
                    ok=False,
                    arguments=call.arguments,
                    result=None,
                    error={
                        "error_type": "BatchAbortedError",
                        "code": "batch-aborted",
                        "message": (
                            "Tool call was not executed before session interruption; "
                            "re-issue on this turn if still needed."
                        ),
                        "healed_on_resume": True,
                    },
                    duration_seconds=0.0,
                )
        return orch


__all__ = [
    "DEFAULT_FAMILY_MAX_TOOL_CALLS",
    "DEFAULT_FAMILY_MAX_TURNS",
    "DEFAULT_FAMILY_SYSTEM_INSTRUCTIONS",
    "DEFAULT_MAX_INLINE_LEXICON_TOKENS",
    "FamilySessionContext",
    "FamilySessionOrchestrator",
    "FamilySessionResult",
    "HitlDrainFn",
    "build_initial_family_user_message",
    "format_human_intervention_message",
    "parse_optional_session_limit",
    "resolve_family_session_budgets",
]
