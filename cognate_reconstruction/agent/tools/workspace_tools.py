"""Workspace board, ledger query, lexicon slice, and voluntary compaction tools.

Follows strict rationale-first Pydantic field ordering:
- Mutating / milestone tools (``set_board_focus``, ``compact_context``) declare
  ``rationale`` strictly as key #1.
- Pure read-only tools (``read_working_board``, ``read_lexicon_slice``,
  ``query_workspace_ledger``) strictly omit ``rationale``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.evaluation.substance_critic import (
    RealRunSubstanceV2Report,
    SubstanceV2Finding,
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.forward.synthesizer import resolve_leaf_active_forms
from cognate_reconstruction.phonology.features import (
    STRESS_MARKS,
    expand_stress_for_display,
    reattach_standalone_stress_tokens,
    strip_stress_marks,
)
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    MinLen10Str,
    MinLen12Str,
    MinLen16Str,
    NonEmptyStr,
    WorkbenchModel,
    order_json_schema_properties,
)
from cognate_reconstruction.schemas.workspace import (
    BoardDelta,
    LedgerKind,
    WorkingBoard,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace


class ReadWorkingBoardArgs(WorkbenchModel):
    """Pure read-only inspection of the deterministic Two-Tier WorkingBoard (no rationale)."""

    include_overflow_hints: bool = Field(
        default=True,
        description="Whether to include deterministic overflow_hints pointing to query_workspace_ledger.",
    )


class SetBoardFocusArgs(WorkbenchModel):
    """Shift the WorkingBoard Tier-B Active Focus Lens (rationale strictly key #1)."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(("rationale", "node_ids"))
    )

    rationale: MinLen10Str = Field(
        description="Why shifting the Tier-B Active Focus Lens to node_ids advances the current analysis.",
    )
    node_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        max_length=4,
        description="1 to 4 existing workspace node IDs to expand in Tier B.",
    )

    @model_validator(mode="after")
    def _validate_unique_node_ids(self) -> SetBoardFocusArgs:
        if len(set(self.node_ids)) != len(self.node_ids):
            raise ValueError(f"Duplicate node_ids in set_board_focus: {self.node_ids}")
        return self


class SetBoardFocusResult(WorkbenchModel):
    """Compact cache-safe result for set_board_focus (returns board_delta, never full WorkingBoard)."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    active_focus_node_ids: tuple[NonEmptyStr, ...] = Field(min_length=1, max_length=4)
    summary: NonEmptyStr
    board_delta: BoardDelta


class QueryWorkspaceLedgerArgs(WorkbenchModel):
    """Pure read-only paginated inspection of full 0-token FamilyWorkspace ledgers (no rationale)."""

    kind: LedgerKind = Field(
        description="Target FamilyWorkspace ledger to query.",
    )
    scope: NonEmptyStr | None = Field(
        default=None,
        description="Optional node_id, taxon_id, concept_id, form_id, or 'Parent->Child' edge filter.",
    )
    unresolved_only: bool = Field(
        default=False,
        description="Filter to unresolved items (e.g., donor=='?' loans or unpolarized semantic shifts).",
    )
    limit: int = Field(
        default=50,
        ge=1,
        le=200,
        description="Maximum ledger entries returned on this page (1..200).",
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="0-based offset for pagination.",
    )


class QueryWorkspaceLedgerResult(WorkbenchModel):
    """Paginated read-only slice of one FamilyWorkspace ledger."""

    rev: int = Field(ge=0)
    kind: LedgerKind
    scope: NonEmptyStr | None = None
    unresolved_only: bool = False
    total_count: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1, le=200)
    next_offset: int | None = Field(default=None, ge=0)
    items: tuple[dict[str, Any], ...] = ()


class ReadLexiconSliceArgs(WorkbenchModel):
    """Pure read-only paginated filter & inspection of active wordlist forms (no rationale)."""

    concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Optional concept_id filter; empty inspects all concepts in wordlist order.",
    )
    taxon_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Optional taxon_id filter; empty inspects all taxa in wordlist order.",
    )
    starts_with: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Optional leading segment sequence filter matched against active phonetic forms.",
    )
    ends_with: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Optional trailing segment sequence filter matched against active phonetic forms.",
    )
    contains_segment: NonEmptyStr | None = Field(
        default=None,
        description="Optional single segment token filter matched against active forms.",
    )
    limit: int = Field(
        default=50,
        ge=1,
        le=150,
        description="Maximum matching concept rows returned on this page (1..150).",
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="0-based offset across matching concepts for pagination.",
    )


class ReadLexiconSliceResult(WorkbenchModel):
    """Compact read-only slice of active forms in tokenizer-safe ``[FORMS_GRID]`` format."""

    rev: int = Field(ge=0)
    total_matching_concepts: int = Field(ge=0)
    returned_concept_count: int = Field(ge=0)
    next_offset: int | None = Field(default=None, ge=0)
    rendered_grid: str = ""


def format_forms_grid_row(
    concept_id: str,
    taxa_order: Sequence[str],
    cells_by_taxon: Mapping[str, Sequence[tuple[str, Sequence[str], str]]],
) -> str | None:
    """Render one tokenizer-safe ``[FORMS_GRID]`` row with mandatory spaces around ``=``.

    Each item in ``cells_by_taxon[taxon_id]`` is ``(form_id, segments, status_suffix)``.
    Cells whose forms all match canonical ``F_<taxon_id>_<concept_id>_<k:02d>`` emit
    zero per-form ID tags (joining doublets with ``' / '``); any cell containing a
    non-canonical ``form_id`` renders explicit ``<taxon_id>[<form_id>] = <segments>``
    entries separated by ``' | '`` so every phoneme stays space-separated on both sides.
    """
    cell_parts: list[str] = []
    for taxon_id in taxa_order:
        cell_forms = cells_by_taxon.get(taxon_id)
        if not cell_forms:
            continue
        all_canonical = all(
            fid == f"F_{taxon_id}_{concept_id}_{k:02d}"
            for k, (fid, _segs, _suffix) in enumerate(cell_forms, start=1)
        )
        if all_canonical:
            rendered_forms = " / ".join(
                f"{' '.join(expand_stress_for_display(segs))}{suffix}"
                for _fid, segs, suffix in cell_forms
            )
            cell_parts.append(f"{taxon_id} = {rendered_forms}")
        else:
            for fid, segs, suffix in cell_forms:
                cell_parts.append(
                    f"{taxon_id}[{fid}] = {' '.join(expand_stress_for_display(segs))}{suffix}"
                )
    if not cell_parts:
        return None
    return f"{concept_id}: {' | '.join(cell_parts)}"


class CompactContextArgs(WorkbenchModel):
    """Optional voluntary Class-A1 milestone tool to self-compact context at major phase boundaries."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            ("rationale", "phase_completed", "next_phase_focus")
        )
    )

    rationale: MinLen12Str = Field(
        description="Why this phase boundary is a clean point to distill CompactionNotebook and reset prompt context.",
    )
    phase_completed: NonEmptyStr | None = Field(
        default=None,
        description="Optional short description of the completed linguistic milestone (e.g., 'Proto_West converged').",
    )
    next_phase_focus: tuple[NonEmptyStr, ...] = Field(
        default=(),
        max_length=4,
        description="Optional 1..4 node IDs to become active_focus_node_ids immediately after compaction.",
    )

    @model_validator(mode="after")
    def _validate_unique_next_focus(self) -> CompactContextArgs:
        if len(set(self.next_phase_focus)) != len(self.next_phase_focus):
            raise ValueError(
                f"Duplicate node IDs in next_phase_focus: {self.next_phase_focus}"
            )
        return self


class CompactContextResult(WorkbenchModel):
    """Acknowledgement returned by voluntary compact_context prior to Phase A/B compaction."""

    rev: int = Field(ge=0)
    status: Literal["compaction_scheduled"] = "compaction_scheduled"
    phase_completed: str | None = None
    next_phase_focus: tuple[NonEmptyStr, ...] = ()
    summary: NonEmptyStr


class FinalizeReconstructionArgs(WorkbenchModel):
    """Terminal Class-B tool auditing workspace substance (R07 v2) and finalizing reconstruction."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "summary_notes",
                "declared_ambiguities",
                "declare_root_ambiguous",
            )
        )
    )

    rationale: MinLen16Str = Field(
        description=(
            "Strictly key #1: comparative justification that topology, rooting, ordered branch "
            "chronologies, lexical annotations, and proto-lexicons have converged."
        ),
    )
    summary_notes: str = Field(
        default="",
        description="Optional concise narrative summary of the finalized family reconstruction.",
    )
    declared_ambiguities: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Optional list of genuinely underdetermined splits, root ties, or shift directions.",
    )
    declare_root_ambiguous: bool = Field(
        default=False,
        description=(
            "Set True when root placement is genuinely underdetermined/tied (e.g. when retaining "
            "an honest root polytomy without calling reroot_tree)."
        ),
    )


_ROOT_PLACEMENT_NEGATION_RE = re.compile(
    r"\b(?:"
    r"not\s+(?:genuinely\s+|truly\s+)?(?:ambigu(?:ous|ity)|uncertain(?:ty)?|underdetermined|unresolved|tied)"
    r"|unambiguous(?:ly)?"
    r"|no\s+(?:root(?:\s+(?:placement|position|location|polarity))?\s+)?(?:ambiguity|uncertainty|ties?)"
    r"|root(?:\s+(?:placement|position|location|polarity))?\s+(?:is|was|remains?)\s+(?:clear(?:ly)?|decisive(?:ly)?|resolved|certain|well-rooted)"
    r")\b",
    re.IGNORECASE,
)

_ROOT_PLACEMENT_SUBJECT_RE = re.compile(
    r"\b(?:"
    r"root\s+(?:placement|position|location|polarity|tie|ties|polytomy|ambiguity|asymmetry|orientation|direction)"
    r"|rooting"
    r"|basal\s+root(?:\s+(?:placement|position|location|polarity|split|polytomy|tie|ties|ambiguity|asymmetry))?"
    r"|honest\s+(?:\d+-way\s+|k-way\s+|multi-way\s+)?root\s+polytomy"
    r"|root\s+(?:is|was|remains?|appears?)\s+(?:genuinely\s+|truly\s+)?(?:ambigu(?:ous|ity)|underdetermined|uncertain|unresolved|tied|a\s+polytomy)"
    r")\b",
    re.IGNORECASE,
)

_ROOT_AMBIGUITY_CUE_RE = re.compile(
    r"\b(?:"
    r"ambigu(?:ous|ity)"
    r"|tie|ties|tied"
    r"|underdetermined"
    r"|uncertain(?:ty)?"
    r"|unresolved"
    r"|equally\s+parsimonious"
    r"|polytomy"
    r"|no\s+decisive\s+merger"
    r")\b",
    re.IGNORECASE,
)


def _declares_root_placement_ambiguity(text: str) -> bool:
    """Return True iff ``text`` positively declares root-placement ambiguity, tie, or honest root polytomy."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return False
    if _ROOT_PLACEMENT_NEGATION_RE.search(cleaned):
        return False
    return bool(
        _ROOT_PLACEMENT_SUBJECT_RE.search(cleaned)
        and _ROOT_AMBIGUITY_CUE_RE.search(cleaned)
    )


class FinalizeReconstructionResult(WorkbenchModel):
    """Audit-backed outcome returned by terminal ``finalize_reconstruction``."""

    rev: int = Field(ge=0)
    accepted: bool
    status: Literal["finalized", "rejected"]
    finalized_node_ids: tuple[NonEmptyStr, ...] = ()
    missing_proto_node_ids: tuple[NonEmptyStr, ...] = ()
    backfilled_proto_slot_count: int = Field(default=0, ge=0)
    backfilled_proto_slots_by_node: dict[NonEmptyStr, int] = Field(default_factory=dict)
    blocking_defects: tuple[SubstanceV2Finding, ...] = ()
    advisory_warnings: tuple[SubstanceV2Finding, ...] = ()
    substance_v2_report: RealRunSubstanceV2Report
    submission_path: str | None = None
    audit_report_path: str | None = None
    summary: NonEmptyStr
    board_delta: BoardDelta | None = None


def _resolve_workspace(context: Any) -> FamilyWorkspace:
    if isinstance(context, FamilyWorkspace):
        return context
    workspace = getattr(context, "workspace", None)
    if isinstance(workspace, FamilyWorkspace):
        return workspace
    raise TypeError(
        "Workspace tool requires a FamilyWorkspace or session context exposing .workspace"
    )


def read_working_board(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> WorkingBoard:
    """Return a fresh deterministic Two-Tier WorkingBoard (<= 3,500 tokens)."""
    del call_id
    arguments = ReadWorkingBoardArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    board = workspace.render_working_board(
        context_tokens_used=int(getattr(context, "context_tokens_used", 0)),
        context_ceiling_tokens=int(getattr(context, "context_ceiling_tokens", 400_000)),
        soft_compaction_watermark_tokens=int(
            getattr(context, "soft_compaction_watermark_tokens", 330_000)
        ),
        hard_reserve_watermark_tokens=int(
            getattr(context, "hard_reserve_watermark_tokens", 388_000)
        ),
        compaction_count=int(getattr(context, "compaction_count", 0)),
    )
    if not arguments.include_overflow_hints and board.overflow_hints:
        board = board.model_copy(update={"overflow_hints": ()})
    if workspace._event_listeners:
        workspace.emit_board_snapshot(
            tool_name="read_working_board",
            summary=f"WorkingBoard inspected at rev={workspace.rev}",
            board=board,
        )
    return board


def set_board_focus(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> SetBoardFocusResult:
    """Shift Tier-B active_focus_node_ids atomically and return compact board_delta."""
    del call_id
    arguments = SetBoardFocusArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    unknown = [
        nid for nid in arguments.node_ids if nid not in workspace.current_snapshot.nodes
    ]
    if unknown:
        valid = sorted(workspace.current_snapshot.nodes.keys())
        raise ToolInputError(
            f"set_board_focus references unknown node_ids: {unknown}. Valid nodes: {valid}",
            code="unknown-node",
            remediation=f"Choose 1..4 node_ids from {valid}.",
        )
    commit = workspace.set_board_focus(arguments.rationale, arguments.node_ids)
    return SetBoardFocusResult(
        rev=commit.rev,
        active_focus_node_ids=workspace.current_snapshot.active_focus_node_ids,
        summary=commit.summary,
        board_delta=commit.board_delta,
    )


def query_workspace_ledger(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> QueryWorkspaceLedgerResult:
    """Return a read-only paginated page from any of the 9 FamilyWorkspace ledgers."""
    del call_id
    arguments = QueryWorkspaceLedgerArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    data = workspace.query_ledger(
        arguments.kind,
        scope=arguments.scope,
        unresolved_only=arguments.unresolved_only,
        limit=arguments.limit,
        offset=arguments.offset,
    )
    return QueryWorkspaceLedgerResult(
        rev=data["rev"],
        kind=data["kind"],
        scope=data["scope"],
        unresolved_only=data["unresolved_only"],
        total_count=data["total_count"],
        offset=data["offset"],
        limit=data["limit"],
        next_offset=data["next_offset"],
        items=tuple(data["items"]),
    )


def read_lexicon_slice(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> ReadLexiconSliceResult:
    """Return a compact read-only paginated slice of active wordlist forms in ``[FORMS_GRID]`` format."""
    del call_id
    arguments = ReadLexiconSliceArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    wl = workspace.wordlist_input
    snap = workspace.current_snapshot

    if arguments.taxon_ids:
        unknown_taxa = [t for t in arguments.taxon_ids if t not in workspace.taxa_by_id]
        if unknown_taxa:
            raise ToolInputError(
                f"read_lexicon_slice references unknown taxon_ids: {unknown_taxa}.",
                code="unknown-node",
                remediation=f"Choose taxon_ids from {list(wl.taxon_ids)}.",
            )
        target_taxa = tuple(dict.fromkeys(arguments.taxon_ids))
    else:
        target_taxa = wl.taxon_ids

    valid_concepts = set(wl.concept_ids)
    if arguments.concept_ids:
        unknown_concepts = [c for c in arguments.concept_ids if c not in valid_concepts]
        if unknown_concepts:
            raise ToolInputError(
                f"read_lexicon_slice references unknown concept_ids: {unknown_concepts}.",
                code="empty-scope",
                remediation="Supply concept_ids present in WordlistInput.concept_ids.",
            )
        target_concepts = tuple(dict.fromkeys(arguments.concept_ids))
    else:
        target_concepts = wl.concept_ids

    starts_with_norm = reattach_standalone_stress_tokens(arguments.starts_with)
    ends_with_norm = reattach_standalone_stress_tokens(arguments.ends_with)
    contains_norm = (
        reattach_standalone_stress_tokens((arguments.contains_segment,))[0]
        if arguments.contains_segment is not None
        else None
    )
    has_seg_filter = bool(starts_with_norm or ends_with_norm or contains_norm is not None)

    active_by_fid: dict[str, tuple[str, ...]] = {}
    for tid in target_taxa:
        resolved_map, _ = resolve_leaf_active_forms(
            workspace,
            tid,
            concept_ids=target_concepts,
            exclude_borrowed=False,
            apply_morpheme_patterns=True,
            include_relic_archaisms=True,
            apply_semantic_shifts=False,
        )
        for flist in resolved_map.values():
            for rf in flist:
                active_by_fid[rf.form_id] = rf.segments

    # Pre-group forms in deterministic WordlistInput.forms order by (concept_id, taxon_id)
    target_taxon_set = set(target_taxa)
    target_concept_set = set(target_concepts)
    raw_cells: dict[str, dict[str, list[Any]]] = {}
    for form in wl.forms:
        if form.taxon_id not in target_taxon_set or form.concept_id not in target_concept_set:
            continue
        raw_cells.setdefault(form.concept_id, {}).setdefault(form.taxon_id, []).append(form)

    def _matches_filters(segs: tuple[str, ...]) -> bool:
        phon = tuple(t for t in segs if t not in MORPHOLOGICAL_BOUNDARY_TOKENS)
        phon_nostress = tuple(s for t in phon if (s := strip_stress_marks(t)))
        if starts_with_norm:
            sw_has_stress = any(ch in tok for tok in starts_with_norm for ch in STRESS_MARKS)
            target_phon = phon if sw_has_stress else phon_nostress
            if (
                len(target_phon) < len(starts_with_norm)
                or target_phon[: len(starts_with_norm)] != starts_with_norm
            ):
                return False
        if ends_with_norm:
            ew_has_stress = any(ch in tok for tok in ends_with_norm for ch in STRESS_MARKS)
            target_phon = phon if ew_has_stress else phon_nostress
            if (
                len(target_phon) < len(ends_with_norm)
                or target_phon[-len(ends_with_norm) :] != ends_with_norm
            ):
                return False
        if contains_norm is not None:
            if contains_norm in MORPHOLOGICAL_BOUNDARY_TOKENS:
                if contains_norm not in segs:
                    return False
            elif contains_norm in STRESS_MARKS:
                if not any(contains_norm in tok for tok in phon):
                    return False
            else:
                cn_has_stress = any(ch in contains_norm for ch in STRESS_MARKS)
                target_phon = phon if cn_has_stress else phon_nostress
                if contains_norm not in target_phon:
                    return False
        return True

    matching_rows: list[str] = []
    for cid in target_concepts:
        by_tid = raw_cells.get(cid)
        if not by_tid:
            continue
        rendered_cells: dict[str, list[tuple[str, tuple[str, ...], str]]] = {}
        concept_matched = not has_seg_filter
        for tid in target_taxa:
            c_forms = by_tid.get(tid)
            if not c_forms:
                continue
            entries: list[tuple[str, tuple[str, ...], str]] = []
            for form in c_forms:
                raw_segs = tuple(unicodedata.normalize("NFC", t) for t in form.segments)
                b_ann = snap.borrowings.get(form.form_id)
                is_borrowed = b_ann is not None and b_ann.status == "borrowed"
                if is_borrowed:
                    # Borrowed forms are excluded from morpheme stripping; honor only explicit e*/pr* edits.
                    active_segs = raw_segs
                    pr_key = f"{form.taxon_id}:{form.concept_id}"
                    if (
                        form.origin == "llm_reconstructed"
                        and form.witness_role != "relic_archaism"
                        and pr_key in snap.promoted_proto_revisions
                    ):
                        active_segs = tuple(
                            unicodedata.normalize("NFC", t)
                            for t in snap.promoted_proto_revisions[pr_key].revised_segments
                        )
                    elif (
                        form.origin == "attested"
                        and form.form_id in snap.orthography_emendations
                    ):
                        active_segs = tuple(
                            unicodedata.normalize("NFC", t)
                            for t in snap.orthography_emendations[form.form_id].emended_segments
                        )
                else:
                    active_segs = active_by_fid.get(form.form_id, raw_segs)

                if has_seg_filter and _matches_filters(active_segs):
                    concept_matched = True

                status_suffix = ""
                if is_borrowed:
                    status_suffix += " [borrowed]"
                if active_segs != raw_segs:
                    status_suffix += " [emended/stripped]"
                entries.append((form.form_id, active_segs, status_suffix))
            if entries:
                rendered_cells[tid] = entries

        if not concept_matched:
            continue
        row = format_forms_grid_row(cid, target_taxa, rendered_cells)
        if row is not None:
            matching_rows.append(row)

    total_matching = len(matching_rows)
    page_rows = matching_rows[arguments.offset : arguments.offset + arguments.limit]
    next_offset = (
        arguments.offset + len(page_rows)
        if arguments.offset + len(page_rows) < total_matching
        else None
    )
    return ReadLexiconSliceResult(
        rev=snap.rev,
        total_matching_concepts=total_matching,
        returned_concept_count=len(page_rows),
        next_offset=next_offset,
        rendered_grid="\n".join(page_rows),
    )


def compact_context(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> CompactContextResult:
    """Schedule voluntary Class-A1 milestone compaction with anti-thrash guardrails."""
    del call_id
    arguments = CompactContextArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)

    if arguments.next_phase_focus:
        unknown = [
            nid
            for nid in arguments.next_phase_focus
            if nid not in workspace.current_snapshot.nodes
        ]
        if unknown:
            valid = sorted(workspace.current_snapshot.nodes.keys())
            raise ToolInputError(
                f"compact_context next_phase_focus references unknown node_ids: {unknown}",
                code="unknown-node",
                remediation=f"Choose valid node_ids from {valid}.",
            )

    current_turn = getattr(context, "current_turn", None)
    last_compaction_turn = getattr(context, "last_compaction_turn", None)
    if (
        current_turn is not None
        and last_compaction_turn is not None
        and last_compaction_turn >= current_turn
    ):
        raise ToolInputError(
            f"Cannot compact twice in the same turn (current_turn={current_turn}, "
            f"last_compaction_turn={last_compaction_turn}).",
            code="compaction-anti-thrash",
            remediation="Continue analysis for at least one turn before compacting again.",
        )

    current_tokens = getattr(context, "context_tokens_used", None)
    min_floor = getattr(context, "min_compaction_floor", 120_000)
    if (
        current_tokens is not None
        and current_tokens < min_floor
        and arguments.phase_completed is None
    ):
        raise ToolInputError(
            f"Context usage ({current_tokens} tokens) is below min_compaction_floor "
            f"({min_floor} tokens) and no major phase_completed milestone was declared.",
            code="compaction-anti-thrash",
            remediation=(
                "Continue working without compacting, or declare phase_completed at a "
                "genuine major phase boundary."
            ),
        )

    if arguments.next_phase_focus and (
        tuple(arguments.next_phase_focus)
        != workspace.current_snapshot.active_focus_node_ids
    ):
        workspace.set_board_focus(
            f"Compaction focus transition: {arguments.rationale}",
            arguments.next_phase_focus,
        )

    if hasattr(context, "request_voluntary_compaction"):
        context.request_voluntary_compaction(arguments)

    summary = (
        f"Voluntary compaction scheduled at rev={workspace.rev}"
        + (f" ({arguments.phase_completed})" if arguments.phase_completed else "")
    )
    return CompactContextResult(
        rev=workspace.rev,
        phase_completed=arguments.phase_completed,
        next_phase_focus=arguments.next_phase_focus,
        summary=summary,
    )


def _is_empirical_branch_residual_shortfall(finding: SubstanceV2Finding) -> bool:
    """Return True strictly for pure empirical branch exact-match shortfall (never vacuous rules)."""
    return (
        finding.severity == "blocking"
        and finding.check_kind == "forward_cascade_residual_mismatch"
        and finding.edge_key is not None
        and finding.subject_id == finding.edge_key
    )


def finalize_reconstruction(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> FinalizeReconstructionResult:
    """Audit workspace via ``R07 real_run_substance_v2`` and finalize all internal proto-lexicons."""
    del call_id
    args = FinalizeReconstructionArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    snap = workspace.current_snapshot

    internal_nodes = sorted(
        nid for nid, node in snap.nodes.items() if not node.is_leaf
    )
    missing_nodes = tuple(
        nid
        for nid in internal_nodes
        if nid not in snap.node_proto_lexicons
        or not snap.node_proto_lexicons[nid].proto_forms_by_concept
    )

    # Refresh ancestor-descendant pass-through backfill BEFORE running R07 so that
    # every projected proto slot is provenance-tagged and audited by R07!
    if len(snap.node_proto_lexicons) >= 2:
        from cognate_reconstruction.agent.tools.node_assembly_tools import (
            backfill_ancestor_descendant_proto_gaps,
        )

        refreshed_lex, filled_gaps = backfill_ancestor_descendant_proto_gaps(
            workspace, snap.node_proto_lexicons
        )
        if refreshed_lex != snap.node_proto_lexicons:
            def _sync_pre_r07_backfill(_cur_snap: Any, _alloc: Any) -> dict[str, Any]:
                return {"node_proto_lexicons": refreshed_lex}

            workspace.commit_mutation(
                "backfill_ancestor_descendant_proto_gaps",
                args.rationale,
                _sync_pre_r07_backfill,
                summary=(
                    f"Pre-R07 ancestor-descendant pass-through backfill refresh "
                    f"({len(filled_gaps)} projected slot(s) refreshed)"
                ),
            )
            snap = workspace.current_snapshot
            missing_nodes = tuple(
                nid
                for nid in internal_nodes
                if nid not in snap.node_proto_lexicons
                or not snap.node_proto_lexicons[nid].proto_forms_by_concept
            )

    backfilled_by_node: dict[str, int] = {
        nid: len(lex.backfilled_concepts)
        for nid, lex in sorted(snap.node_proto_lexicons.items())
        if lex.backfilled_concepts
    }
    total_backfilled_slots = sum(backfilled_by_node.values())

    report = evaluate_real_run_substance_v2(workspace)
    prior_rejections = int(getattr(context, "finalize_rejection_count", 0) or 0)

    current_blocking_rates: dict[str, float] = {}
    current_blocking_residuals: dict[str, int] = {}
    current_blocking_eval_counts: dict[str, int] = {}
    current_all_edge_rates: dict[str, float] = {}
    current_all_edge_residuals: dict[str, int] = {}
    current_all_edge_eval_counts: dict[str, int] = {}
    current_e2e_bled_rule_apps: dict[str, dict[str, int]] = {}
    for f in report.findings:
        if (
            f.check_kind == "forward_cascade_residual_mismatch"
            and f.edge_key is not None
            and f.subject_id == f.edge_key
        ):
            raw_rate = f.evidence.get("exact_match_rate")
            if isinstance(raw_rate, (int, float)):
                current_all_edge_rates[f.edge_key] = float(raw_rate)
            raw_res = f.evidence.get("residual_count")
            if isinstance(raw_res, int):
                current_all_edge_residuals[f.edge_key] = raw_res
            raw_eval = f.evidence.get("evaluated_concept_count")
            if isinstance(raw_eval, int):
                current_all_edge_eval_counts[f.edge_key] = raw_eval
        if _is_empirical_branch_residual_shortfall(f) and f.edge_key is not None:
            raw_rate = f.evidence.get("exact_match_rate")
            if isinstance(raw_rate, (int, float)):
                current_blocking_rates[f.edge_key] = float(raw_rate)
            raw_res = f.evidence.get("residual_count")
            if isinstance(raw_res, int):
                current_blocking_residuals[f.edge_key] = raw_res
            raw_eval = f.evidence.get("evaluated_concept_count")
            if isinstance(raw_eval, int):
                current_blocking_eval_counts[f.edge_key] = raw_eval
        if (
            f.check_kind == "chronology_ordering_inconsistency"
            and f.edge_key is not None
            and isinstance(f.subject_id, str)
            and f.subject_id.startswith("e2e_bled:")
        ):
            raw_local_apps = f.evidence.get("local_application_count")
            rid = str(f.evidence.get("rule_id") or f.subject_id.split(":", 1)[1]).strip()
            if isinstance(raw_local_apps, int) and raw_local_apps > 0 and rid:
                current_e2e_bled_rule_apps.setdefault(f.edge_key, {})[rid] = raw_local_apps

    first_rates_raw = getattr(context, "first_finalize_branch_exact_rates", None)
    first_residuals_raw = getattr(context, "first_finalize_branch_residual_counts", None)
    raw_first_finalize_rev = getattr(context, "first_finalize_rev", None)
    first_finalize_rev: int | None = (
        int(raw_first_finalize_rev)
        if isinstance(raw_first_finalize_rev, int)
        and not isinstance(raw_first_finalize_rev, bool)
        else None
    )
    has_first_empirical_shortfalls = (
        isinstance(first_rates_raw, Mapping) and len(first_rates_raw) > 0
    )
    first_rates: Mapping[str, float] | None = (
        first_rates_raw if has_first_empirical_shortfalls else None
    )
    first_residuals: Mapping[str, int] = (
        first_residuals_raw if isinstance(first_residuals_raw, Mapping) else {}
    )

    prev_rates_raw = getattr(context, "last_finalize_branch_exact_rates", None)
    prev_residuals_raw = getattr(context, "last_finalize_branch_residual_counts", None)
    prev_bled_rules_raw = getattr(context, "last_finalize_e2e_bled_rule_apps", None)
    raw_last_finalize_rev = getattr(context, "last_finalize_rev", None)
    last_finalize_rev: int | None = (
        int(raw_last_finalize_rev)
        if isinstance(raw_last_finalize_rev, int)
        and not isinstance(raw_last_finalize_rev, bool)
        else None
    )
    has_prior_empirical_shortfalls = (
        isinstance(prev_rates_raw, Mapping) and len(prev_rates_raw) > 0
    )
    prev_rates: Mapping[str, float] | None = (
        prev_rates_raw if has_prior_empirical_shortfalls else None
    )
    prev_residuals: Mapping[str, int] = (
        prev_residuals_raw if isinstance(prev_residuals_raw, Mapping) else {}
    )
    prev_bled_rule_apps: dict[str, dict[str, int]] = (
        {
            str(ek): {str(rid): int(cnt) for rid, cnt in rmap.items()}
            for ek, rmap in prev_bled_rules_raw.items()
            if isinstance(rmap, Mapping)
        }
        if isinstance(prev_bled_rules_raw, Mapping)
        else {}
    )

    base_rates: Mapping[str, float] | None = first_rates or prev_rates
    base_residuals: Mapping[str, int] = first_residuals or prev_residuals
    base_rev: int | None = (
        first_finalize_rev if first_rates is not None else last_finalize_rev
    )

    def _is_e2e_bled_rule_post_rev(
        ek: str, rid: str, ref_rev: int | None
    ) -> bool:
        """Return True iff ``rid`` on ``ek`` was created/replaced or parent proto re-committed after ``ref_rev``.

        When ``ref_rev`` is None (legacy checkpoints without persisted finalize rev),
        preserves previous behavior by returning True.
        """
        if ref_rev is None:
            return True
        if "->" in ek:
            p_id, _ = ek.split("->", 1)
            parent_lex = snap.node_proto_lexicons.get(p_id)
            if parent_lex is not None and parent_lex.committed_at_rev > ref_rev:
                return True
        edge_rules = snap.branch_rules.get(ek, ())
        rule_obj = next((r for r in edge_rules if r.rule_id == rid), None)
        if rule_obj is None:
            return True
        return rule_obj.created_at_rev > ref_rev

    def _new_e2e_bled_rule_apps(ek: str) -> dict[str, int]:
        """Return e2e_bled rules on ``ek`` added/re-committed after the prior finalize attempt."""
        prior_map = prev_bled_rule_apps.get(ek, {})
        return {
            rid: cnt
            for rid, cnt in current_e2e_bled_rule_apps.get(ek, {}).items()
            if rid not in prior_map
            and _is_e2e_bled_rule_post_rev(ek, rid, last_finalize_rev)
        }

    def _added_e2e_bled_apps(ek: str) -> int:
        return sum(_new_e2e_bled_rule_apps(ek).values())

    def _gain_explained_only_by_e2e_bled(
        ek: str,
        cur_rate: float,
        prev_rate: float,
        cur_res: int | None,
        prev_res: int | None,
        eval_n: int,
        *,
        bled_apps: int | None = None,
    ) -> bool:
        added_bled = _added_e2e_bled_apps(ek) if bled_apps is None else bled_apps
        if added_bled <= 0:
            return False
        if prev_res is not None and cur_res is not None and (prev_res - cur_res) > added_bled:
            return False
        rate_gain = cur_rate - prev_rate
        bled_rate_cap = (added_bled / float(eval_n)) if eval_n > 0 else 1.0
        return rate_gain <= bled_rate_cap + 1e-6

    def _resolve_nonblocking_edge_metrics(
        ek: str,
    ) -> tuple[float | None, int | None, int]:
        """Resolve (exact_match_rate, residual_count, evaluated_concept_count) even when >= 0.75."""
        cur_r = current_all_edge_rates.get(ek)
        cur_res_cnt = current_all_edge_residuals.get(ek)
        eval_cnt = current_all_edge_eval_counts.get(ek, 0)
        if cur_r is not None and eval_cnt > 0:
            return cur_r, cur_res_cnt, eval_cnt
        if "->" not in ek:
            return None, None, 0
        p_id, c_id = ek.split("->", 1)
        if p_id not in snap.nodes or c_id not in snap.nodes:
            return None, None, 0
        from cognate_reconstruction.forward.verifier import verify_branch_derivation

        br = verify_branch_derivation(workspace, p_id, c_id, failures_only=False)
        if br.evaluated_concept_count <= 0:
            return None, None, 0
        return float(br.exact_match_rate), int(br.residual_count), int(br.evaluated_concept_count)

    # Edges that were blocking at Attempt #1 and only cleared the 0.50 threshold via e2e_bled
    # zero-fire rule(s) (blocking on Attempt #2 for newly bled rule_ids; recorded as audit
    # provenance on Attempt #3+ so convergence never deadlocks silently).
    e2e_bled_crossed_edges: set[str] = set()
    e2e_bled_crossed_new_rule_ids: dict[str, set[str]] = {}
    if not missing_nodes:
        if prior_rejections == 1 and prev_rates is not None:
            for prev_ek, prev_r in prev_rates.items():
                if prev_ek in current_blocking_rates:
                    continue
                new_bled_map = _new_e2e_bled_rule_apps(prev_ek)
                added_bled = sum(new_bled_map.values())
                if added_bled <= 0:
                    continue
                cur_r, cur_res_cnt, eval_cnt = _resolve_nonblocking_edge_metrics(prev_ek)
                prev_res_cnt = prev_residuals.get(prev_ek)
                if cur_r is None or eval_cnt <= 0:
                    continue
                if _gain_explained_only_by_e2e_bled(
                    prev_ek,
                    cur_r,
                    float(prev_r),
                    cur_res_cnt,
                    prev_res_cnt,
                    eval_cnt,
                    bled_apps=added_bled,
                ):
                    adj_exact = max(0, (eval_cnt - (cur_res_cnt or 0)) - added_bled)
                    if (adj_exact / float(eval_cnt)) < 0.50:
                        e2e_bled_crossed_edges.add(prev_ek)
                        e2e_bled_crossed_new_rule_ids[prev_ek] = set(new_bled_map.keys())
        elif prior_rejections >= 2 and base_rates is not None:
            for base_ek, base_r in base_rates.items():
                if base_ek in current_blocking_rates:
                    continue
                total_bled = sum(
                    cnt
                    for rid, cnt in current_e2e_bled_rule_apps.get(base_ek, {}).items()
                    if _is_e2e_bled_rule_post_rev(base_ek, rid, base_rev)
                )
                if total_bled <= 0:
                    continue
                cur_r, cur_res_cnt, eval_cnt = _resolve_nonblocking_edge_metrics(base_ek)
                base_res_cnt = base_residuals.get(base_ek)
                if cur_r is None or eval_cnt <= 0:
                    continue
                if _gain_explained_only_by_e2e_bled(
                    base_ek,
                    cur_r,
                    float(base_r),
                    cur_res_cnt,
                    base_res_cnt,
                    eval_cnt,
                    bled_apps=total_bled,
                ):
                    adj_exact = max(0, (eval_cnt - (cur_res_cnt or 0)) - total_bled)
                    if (adj_exact / float(eval_cnt)) < 0.50:
                        e2e_bled_crossed_edges.add(base_ek)

    any_failing_branch_genuinely_improved = False
    if prev_rates is not None:
        for prev_ek, prev_r in prev_rates.items():
            if prev_ek not in current_blocking_rates:
                if prev_ek not in e2e_bled_crossed_edges:
                    any_failing_branch_genuinely_improved = True
                    break
                continue
            cur_r = current_blocking_rates.get(prev_ek, 0.0)
            prev_res_cnt = prev_residuals.get(prev_ek)
            cur_res_cnt = current_blocking_residuals.get(prev_ek)
            eval_cnt = current_blocking_eval_counts.get(prev_ek, 0)
            if (
                (cur_r > float(prev_r) + 1e-6)
                or (
                    prev_res_cnt is not None
                    and cur_res_cnt is not None
                    and cur_res_cnt < prev_res_cnt
                )
            ) and not _gain_explained_only_by_e2e_bled(
                prev_ek, cur_r, float(prev_r), cur_res_cnt, prev_res_cnt, eval_cnt
            ):
                any_failing_branch_genuinely_improved = True
                break

    def _is_strictly_regressed_vs_baseline(ek: str) -> bool:
        if not base_rates:
            return False
        if ek not in base_rates:
            return True
        cur_rate = current_blocking_rates.get(ek, 0.0)
        base_rate = float(base_rates[ek])
        cur_res = current_blocking_residuals.get(ek)
        base_res = base_residuals.get(ek)
        return cur_rate < base_rate - 0.02 and (
            base_res is None or cur_res is None or cur_res > base_res
        )

    def _is_zero_improvement_vs_baseline(ek: str) -> bool:
        if not base_rates or ek not in base_rates:
            return False
        cur_rate = current_blocking_rates.get(ek, 0.0)
        base_rate = float(base_rates[ek])
        cur_res = current_blocking_residuals.get(ek)
        base_res = base_residuals.get(ek)
        return cur_rate <= base_rate + 1e-6 and (
            cur_res is None or base_res is None or cur_res >= base_res
        )

    effective_findings: list[SubstanceV2Finding] = []
    downgraded_count = 0
    promoted_e2e_bled_count = 0
    unimproved_attempt2_edges: list[str] = []
    e2e_bled_attempt2_edges: list[str] = []
    regressed_attempt3_edges: list[str] = []
    zero_improvement_downgraded_edges: list[str] = []
    regressed_downgraded_edges: list[str] = []
    for f in report.findings:
        if (
            not missing_nodes
            and prior_rejections == 1
            and f.check_kind == "chronology_ordering_inconsistency"
            and f.edge_key in e2e_bled_crossed_edges
            and isinstance(f.subject_id, str)
            and f.subject_id.startswith("e2e_bled:")
            and (
                str(f.evidence.get("rule_id") or f.subject_id.split(":", 1)[1]).strip()
                in e2e_bled_crossed_new_rule_ids.get(f.edge_key, set())
            )
        ):
            promoted_e2e_bled_count += 1
            if f.edge_key is not None and f.edge_key not in e2e_bled_attempt2_edges:
                e2e_bled_attempt2_edges.append(f.edge_key)
            effective_findings.append(
                f.model_copy(
                    update={
                        "severity": "blocking",
                        "evidence": {
                            **f.evidence,
                            "blocked_e2e_bled_attempt2_repair": True,
                        },
                    }
                )
            )
            continue
        if not missing_nodes and _is_empirical_branch_residual_shortfall(f):
            edge_regressed_on_downgrade = False
            if prior_rejections >= 3:
                # Attempt #4+: deadlock-escape downgrade even on regressed edges,
                # preserving full audit provenance for regressed / zero-improvement edges.
                allow_downgrade = True
                if f.edge_key is not None:
                    if _is_strictly_regressed_vs_baseline(f.edge_key):
                        edge_regressed_on_downgrade = True
                        regressed_downgraded_edges.append(f.edge_key)
                    elif _is_zero_improvement_vs_baseline(f.edge_key):
                        zero_improvement_downgraded_edges.append(f.edge_key)
            elif prior_rejections == 2:
                # Attempt #3: block downgrade on any empirical shortfall edge that strictly
                # regressed relative to Attempt #1 immutable baseline; allow non-regressed edges.
                if f.edge_key is not None and _is_strictly_regressed_vs_baseline(f.edge_key):
                    allow_downgrade = False
                    regressed_attempt3_edges.append(f.edge_key)
                else:
                    allow_downgrade = True
                    if f.edge_key is not None and _is_zero_improvement_vs_baseline(f.edge_key):
                        zero_improvement_downgraded_edges.append(f.edge_key)
            elif prior_rejections == 1:
                if prev_rates is None:
                    # Attempt #1 failed purely on structural defects with 0 empirical shortfalls:
                    # never downgrade brand-new empirical shortfalls on Attempt #2!
                    allow_downgrade = False
                    if f.edge_key is not None:
                        unimproved_attempt2_edges.append(f.edge_key)
                elif f.edge_key is None:
                    allow_downgrade = any_failing_branch_genuinely_improved
                elif f.edge_key not in prev_rates:
                    # Brand-new empirical shortfall introduced after Attempt #1 (regressed < 0.50).
                    allow_downgrade = False
                    unimproved_attempt2_edges.append(f.edge_key)
                else:
                    cur_rate = current_blocking_rates.get(f.edge_key, 0.0)
                    prev_rate = float(prev_rates[f.edge_key])
                    cur_res = current_blocking_residuals.get(f.edge_key)
                    prev_res = prev_residuals.get(f.edge_key)
                    eval_n = current_blocking_eval_counts.get(f.edge_key, 0)
                    branch_regressed = cur_rate < prev_rate - 1e-6 and (
                        prev_res is None
                        or cur_res is None
                        or cur_res > prev_res
                    )
                    if branch_regressed:
                        allow_downgrade = False
                    else:
                        # Attempt #2 requires PER-EDGE genuine improvement (rate increase or
                        # residual reduction on THIS specific edge), closing the cross-edge
                        # loophole where fixing one edge waived untouched low-fit edges.
                        branch_rate_improved = cur_rate > prev_rate + 1e-6
                        branch_residuals_improved = (
                            prev_res is not None
                            and cur_res is not None
                            and cur_res < prev_res
                        )
                        edge_improved = branch_rate_improved or branch_residuals_improved
                        if edge_improved and _gain_explained_only_by_e2e_bled(
                            f.edge_key,
                            cur_rate,
                            prev_rate,
                            cur_res,
                            prev_res,
                            eval_n,
                        ):
                            edge_improved = False
                            if f.edge_key not in e2e_bled_attempt2_edges:
                                e2e_bled_attempt2_edges.append(f.edge_key)
                        allow_downgrade = edge_improved
                    if not allow_downgrade:
                        unimproved_attempt2_edges.append(f.edge_key)
                    elif _is_zero_improvement_vs_baseline(f.edge_key):
                        zero_improvement_downgraded_edges.append(f.edge_key)
            else:
                allow_downgrade = False
            if allow_downgrade:
                extra_ev: dict[str, Any] = {"downgraded_post_repair": True}
                if edge_regressed_on_downgrade:
                    extra_ev["regressed_vs_baseline"] = True
                effective_findings.append(
                    f.model_copy(
                        update={
                            "severity": "advisory",
                            "evidence": {**f.evidence, **extra_ev},
                        }
                    )
                )
                downgraded_count += 1
            else:
                effective_findings.append(f)
        else:
            effective_findings.append(f)

    effective_report = report
    root_lex = snap.node_proto_lexicons.get("Root")
    missing_root_concepts: tuple[str, ...] = ()
    if root_lex is not None:
        missing_root_concepts = tuple(
            cid
            for cid in workspace.wordlist_input.concept_ids
            if cid not in root_lex.proto_forms_by_concept
        )
        if missing_root_concepts:
            effective_findings.append(
                SubstanceV2Finding(
                    check_kind="forward_cascade_residual_mismatch",
                    severity="advisory",
                    node_id="Root",
                    subject_id="missing_root_concepts",
                    summary=(
                        f"Root proto-lexicon is missing {len(missing_root_concepts)}/"
                        f"{len(workspace.wordlist_input.concept_ids)} target concept(s): "
                        f"{list(missing_root_concepts[:20])}"
                    ),
                    evidence={
                        "missing_concept_ids": list(missing_root_concepts),
                        "missing_count": len(missing_root_concepts),
                        "target_concept_count": len(workspace.wordlist_input.concept_ids),
                    },
                    remediation=(
                        "Inspect missing_concept_ids via get_alignments/inspect_cognate_candidates "
                        "to verify whether they reflect true unrecoverable suppletion or missed cognates."
                    ),
                )
            )
    if (
        downgraded_count > 0
        or promoted_e2e_bled_count > 0
        or e2e_bled_crossed_edges
        or missing_root_concepts
    ):
        new_blocking_count = sum(
            1 for f in effective_findings if f.severity == "blocking"
        )
        new_advisory_count = sum(
            1 for f in effective_findings if f.severity == "advisory"
        )
        new_counts = dict(report.counts_by_check)
        if missing_root_concepts:
            new_counts["forward_cascade_residual_mismatch"] = (
                new_counts.get("forward_cascade_residual_mismatch", 0) + 1
            )
        effective_report = report.model_copy(
            update={
                "findings": tuple(effective_findings),
                "blocking_count": new_blocking_count,
                "advisory_count": new_advisory_count,
                "counts_by_check": new_counts,
                "downgraded_post_repair_count": downgraded_count,
                "zero_improvement_downgraded_edges": tuple(
                    sorted(dict.fromkeys(zero_improvement_downgraded_edges))
                ),
                "regressed_downgraded_edges": tuple(
                    sorted(dict.fromkeys(regressed_downgraded_edges))
                ),
                "e2e_bled_crossed_edges": tuple(sorted(e2e_bled_crossed_edges)),
                "passed": (new_blocking_count == 0),
            }
        )

    blocking = tuple(f for f in effective_findings if f.severity == "blocking")
    advisories = tuple(f for f in effective_findings if f.severity == "advisory")

    if missing_nodes or blocking:
        if not missing_nodes and hasattr(context, "finalize_rejection_count"):
            context.finalize_rejection_count = prior_rejections + 1
            try:
                if not has_first_empirical_shortfalls and current_blocking_rates:
                    setattr(
                        context,
                        "first_finalize_branch_exact_rates",
                        dict(current_blocking_rates),
                    )
                    setattr(
                        context,
                        "first_finalize_branch_residual_counts",
                        dict(current_blocking_residuals),
                    )
                    setattr(
                        context,
                        "first_finalize_rev",
                        int(workspace.rev),
                    )
                setattr(
                    context,
                    "last_finalize_branch_exact_rates",
                    dict(current_blocking_rates),
                )
                setattr(
                    context,
                    "last_finalize_branch_residual_counts",
                    dict(current_blocking_residuals),
                )
                setattr(
                    context,
                    "last_finalize_e2e_bled_rule_apps",
                    {
                        ek: dict(rmap)
                        for ek, rmap in current_e2e_bled_rule_apps.items()
                    },
                )
                setattr(
                    context,
                    "last_finalize_rev",
                    int(workspace.rev),
                )
            except AttributeError:
                pass
        parts: list[str] = []
        if missing_nodes:
            parts.append(
                f"missing committed proto-lexicons for internal node(s): {list(missing_nodes)}"
            )
        if blocking:
            parts.append(
                f"{len(blocking)} R07 real_run_substance_v2 Tier-1 blocking defect(s): "
                + "; ".join(
                    f"{f.check_kind}({f.subject_id or f.node_id or 'ws'})"
                    for f in blocking[:6]
                )
            )
        summary_text = "Finalization rejected: " + "; ".join(parts)
        if (
            prior_rejections == 0
            and not missing_nodes
            and any(_is_empirical_branch_residual_shortfall(f) for f in blocking)
        ):
            summary_text += (
                ". Perform one concise repair pass (1-3 turns: check missing rules, loans, "
                "semantic shifts, or needs_revision ancestor nodes), then call "
                "finalize_reconstruction again — on your post-repair finalization call, "
                "remaining empirical branch exact_match_rate < 0.50 shortfalls are "
                "downgraded to non-blocking advisories only for edges where each failing "
                "branch independently improves its exact_match_rate or residual_count since "
                "Attempt #1 (e2e_bled zero-fire gains don't count; regressed edges stay "
                "blocking), or on a subsequent finalization call."
            )
        elif unimproved_attempt2_edges or e2e_bled_attempt2_edges:
            kept_edges = list(
                dict.fromkeys(unimproved_attempt2_edges + e2e_bled_attempt2_edges)
            )
            e2e_note = (
                f" (edges {e2e_bled_attempt2_edges} only gained via e2e_bled zero-fire rules)"
                if e2e_bled_attempt2_edges
                else ""
            )
            summary_text += (
                f". Attempt #2 kept {kept_edges} blocking because each failing branch must "
                f"independently improve its exact_match_rate or residual_count since Attempt #1"
                f"{e2e_note}; perform a genuine per-edge rule/lexicon repair pass (or call "
                "finalize_reconstruction a 3rd time to finalize with advisories if residuals "
                "are irreducible)."
            )
        elif regressed_attempt3_edges:
            summary_text += (
                f". Attempt #3 kept {regressed_attempt3_edges} blocking because they strictly "
                "regressed relative to your Attempt #1 baseline; revert or repair the regressing "
                "rule(s) (or call finalize_reconstruction a 4th time for deadlock escape with "
                "regression audit provenance)."
            )
        return FinalizeReconstructionResult(
            rev=workspace.rev,
            accepted=False,
            status="rejected",
            finalized_node_ids=(),
            missing_proto_node_ids=missing_nodes,
            backfilled_proto_slot_count=total_backfilled_slots,
            backfilled_proto_slots_by_node=backfilled_by_node,
            blocking_defects=blocking,
            advisory_warnings=advisories,
            substance_v2_report=effective_report,
            summary=summary_text,
        )

    def _mark_finalized(cur_snap: Any, _alloc: Any) -> dict[str, Any]:
        updated_lex = {
            nid: lex.model_copy(update={"status": "finalized"})
            for nid, lex in cur_snap.node_proto_lexicons.items()
        }
        inferred_root_ambig = any(
            _declares_root_placement_ambiguity(s) for s in args.declared_ambiguities
        )
        return {
            "node_proto_lexicons": updated_lex,
            "declared_ambiguities": tuple(args.declared_ambiguities),
            "final_summary_notes": args.summary_notes,
            "root_ambiguity_declared": bool(
                cur_snap.root_ambiguity_declared
                or args.declare_root_ambiguous
                or inferred_root_ambig
            ),
        }

    downgraded_note = (
        f"; {downgraded_count} empirical branch-residual shortfall(s) downgraded to advisory post-repair"
        if downgraded_count > 0
        else ""
    )
    backfill_note = (
        f"; backfilled_proto_slots={total_backfilled_slots}"
        if total_backfilled_slots > 0
        else ""
    )
    commit = workspace.commit_mutation(
        "finalize_reconstruction",
        args.rationale,
        _mark_finalized,
        summary=(
            f"Finalized reconstruction for {workspace.dataset_id} "
            f"({len(internal_nodes)} internal nodes, 0 R07 v2 blocking defects"
            f"{downgraded_note}{backfill_note})"
            + (f" — {args.summary_notes.strip()}" if args.summary_notes.strip() else "")
        ),
    )
    final_report = effective_report.model_copy(update={"rev": workspace.rev})

    submission_path_str: str | None = None
    audit_path_str: str | None = None
    run_dir = getattr(context, "run_dir", None)
    if run_dir is not None:
        from cognate_reconstruction.evaluation.synthphylo_eval import (
            workspace_to_synthphylo_submission,
        )

        out_dir = Path(run_dir).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        submission = workspace_to_synthphylo_submission(workspace)
        sub_path = out_dir / "synthphylo_submission.json"
        sub_path.write_text(
            submission.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        audit_path = out_dir / "substance_v2_audit.json"
        audit_path.write_text(
            final_report.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        submission_path_str = str(sub_path)
        audit_path_str = str(audit_path)

    if not getattr(context, "_orchestrator_emits_finalized", False):
        workspace.emit_event(
            "session_finalized",
            tool_name="finalize_reconstruction",
            summary=commit.summary,
            board=workspace._live_board_for_event(),
            payload_excerpt={
                "finalized_node_ids": internal_nodes,
                "advisory_count": len(advisories),
                "backfilled_proto_slot_count": total_backfilled_slots,
                "backfilled_proto_slots_by_node": backfilled_by_node,
                "submission_path": submission_path_str,
                "declared_ambiguities": list(workspace.declared_ambiguities),
                "final_summary_notes": workspace.final_summary_notes,
                "root_ambiguity_declared": workspace.root_ambiguity_declared,
            },
        )

    return FinalizeReconstructionResult(
        rev=commit.rev,
        accepted=True,
        status="finalized",
        finalized_node_ids=tuple(internal_nodes),
        missing_proto_node_ids=(),
        backfilled_proto_slot_count=total_backfilled_slots,
        backfilled_proto_slots_by_node=backfilled_by_node,
        blocking_defects=(),
        advisory_warnings=advisories,
        substance_v2_report=final_report,
        submission_path=submission_path_str,
        audit_report_path=audit_path_str,
        summary=commit.summary,
        board_delta=commit.board_delta,
    )


def finalize_reconstruction_tool_spec() -> ToolSpec:
    """Return the terminal Class-B ``ToolSpec`` for ``finalize_reconstruction``."""
    return ToolSpec(
        name="finalize_reconstruction",
        description=(
            "Terminal Class-B tool auditing the converged workspace with R07 real_run_substance_v2, "
            "verifying all internal clades and Root have committed proto-lexicons, transitioning "
            "statuses to finalized, and ending the session cleanly (rationale strictly first)."
        ),
        args_model=FinalizeReconstructionArgs,
        handler=finalize_reconstruction,
    )


def register_finalize_tool(registry: ToolRegistry) -> ToolRegistry:
    """Register ``finalize_reconstruction`` into ``registry``."""
    registry.register(finalize_reconstruction_tool_spec())
    return registry


def workspace_tool_specs() -> tuple[ToolSpec, ...]:
    """Return ToolSpecs for the 5 M2 workspace board, lexicon slice, ledger, and compaction tools."""
    return (
        ToolSpec(
            name="read_working_board",
            description=(
                "Read the deterministic Two-Tier WorkingBoard (<= 3,500 tokens): Tier A Global "
                "Family Map (topology + per-node rollups) and Tier B Active Focus Lens."
            ),
            args_model=ReadWorkingBoardArgs,
            handler=read_working_board,
        ),
        ToolSpec(
            name="read_lexicon_slice",
            description=(
                "Pure read-only paginated filter over active wordlist forms rendered in compact "
                "tokenizer-safe [FORMS_GRID] format (filterable by concept_ids, taxon_ids, "
                "starts_with, ends_with, and contains_segment; flags [borrowed] and [emended/stripped])."
            ),
            args_model=ReadLexiconSliceArgs,
            handler=read_lexicon_slice,
        ),
        ToolSpec(
            name="set_board_focus",
            description=(
                "Shift the WorkingBoard Tier-B Active Focus Lens to 1..4 workspace node IDs "
                "and return a compact board_delta (rationale strictly first)."
            ),
            args_model=SetBoardFocusArgs,
            handler=set_board_focus,
        ),
        ToolSpec(
            name="query_workspace_ledger",
            description=(
                "Read-only paginated inspection of any full 0-token FamilyWorkspace ledger "
                "(branch_rules, borrowings, semantic_shifts, morpheme_patterns, "
                "orthography_emendations, promoted_proto_revisions, archived_clades, "
                "cognate_clusters, reverted_history_notes)."
            ),
            args_model=QueryWorkspaceLedgerArgs,
            handler=query_workspace_ledger,
        ),
        ToolSpec(
            name="compact_context",
            description=(
                "Optional Class-A1 milestone tool to voluntarily distill a CompactionNotebook "
                "and reset prompt context at a major linguistic phase boundary (anti-thrash guarded)."
            ),
            args_model=CompactContextArgs,
            handler=compact_context,
        ),
    )


def register_workspace_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register all 5 workspace board/lexicon/ledger/compaction tools into ``registry``."""
    for spec in workspace_tool_specs():
        registry.register(spec)
    return registry


def default_workspace_tool_registry(
    *,
    include_paradigms: bool = False,
    enable_ask_linguist: bool = False,
    enable_promotion_tools: bool = False,
) -> ToolRegistry:
    """Create a fresh ``ToolRegistry`` pre-populated with all workspace tools.

    Always registers:
    - 5 workspace board/lexicon/ledger/compaction tools
    - 7 polytomy topology & rooting tools
    - 5 branch chronology & forward verification tools
    - 8 multi-pass node synthesis & localized ``units-v3`` overlay tools
    - 3 incremental borrowing, loan stratum & semantic shift tools
    - 2 blind cognacy discovery & cluster revision tools
    - 4 lexicon-wide morpheme pattern & ``attested``-only orthography repair tools
    - 1 terminal ``finalize_reconstruction`` audit & commit tool

    Opt-in / conditional strictly gated registrations (0 schema tokens when False):
    - ``inspect_paradigms`` ONLY when ``include_paradigms=True``
    - ``ask_linguist`` ONLY when ``enable_ask_linguist=True``
    - ``inspect_clade_witnesses`` & ``revise_promoted_proto_form`` ONLY when
      ``enable_promotion_tools=True`` (auto-enabled whenever ``llm_reconstructed`` taxa exist)
    """
    from cognate_reconstruction.agent.tools.ask_linguist import (
        register_ask_linguist_tool,
    )
    from cognate_reconstruction.agent.tools.chronology_tools import register_chronology_tools
    from cognate_reconstruction.agent.tools.cognacy_tools import register_cognacy_tools
    from cognate_reconstruction.agent.tools.contact_tools import register_contact_tools
    from cognate_reconstruction.agent.tools.inspect_paradigms import register_paradigm_tools
    from cognate_reconstruction.agent.tools.lexical_repair_tools import (
        register_lexical_repair_tools,
    )
    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        register_node_assembly_tools,
    )
    from cognate_reconstruction.agent.tools.promotion_tools import (
        register_promotion_tools,
    )
    from cognate_reconstruction.agent.tools.topology_tools import register_topology_tools

    registry = ToolRegistry()
    register_workspace_tools(registry)
    register_topology_tools(registry)
    register_chronology_tools(registry)
    register_node_assembly_tools(registry)
    register_contact_tools(registry)
    register_cognacy_tools(registry)
    register_lexical_repair_tools(registry)
    register_finalize_tool(registry)
    if include_paradigms:
        register_paradigm_tools(registry)
    if enable_ask_linguist:
        register_ask_linguist_tool(registry)
    if enable_promotion_tools:
        register_promotion_tools(registry)
    return registry


__all__ = [
    "CompactContextArgs",
    "CompactContextResult",
    "FinalizeReconstructionArgs",
    "FinalizeReconstructionResult",
    "QueryWorkspaceLedgerArgs",
    "QueryWorkspaceLedgerResult",
    "ReadLexiconSliceArgs",
    "ReadLexiconSliceResult",
    "ReadWorkingBoardArgs",
    "SetBoardFocusArgs",
    "SetBoardFocusResult",
    "compact_context",
    "default_workspace_tool_registry",
    "finalize_reconstruction",
    "finalize_reconstruction_tool_spec",
    "format_forms_grid_row",
    "query_workspace_ledger",
    "read_lexicon_slice",
    "read_working_board",
    "register_finalize_tool",
    "register_workspace_tools",
    "set_board_focus",
    "workspace_tool_specs",
]
