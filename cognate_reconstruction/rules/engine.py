"""Deterministic token-level sound-rule application with explicit diffs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias

from cognate_reconstruction.phonology.prosody import (
    opaque_compound_boundary_indices,
)
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.evidence import FormAnalysis
from cognate_reconstruction.schemas.lexicon import LexicalForm
from cognate_reconstruction.schemas.rules import (
    ApplicationStatus,
    FormRuleResult,
    MatchLocation,
    ParsedSoundRule,
    RuleApplicationReport,
)


def _slot_mentions_boundary(slot: Sequence[str]) -> bool:
    return any(token in MORPHOLOGICAL_BOUNDARY_TOKENS for token in slot)


def _occurrences(sequence: tuple[str, ...], target: tuple[str, ...]) -> tuple[int, ...]:
    width = len(target)
    return tuple(
        index
        for index in range(len(sequence) - width + 1)
        if sequence[index : index + width] == target
    )


def _context_matches(
    rule: ParsedSoundRule,
    sequence: tuple[str, ...],
    start: int,
    *,
    compound_boundary_opaque: bool = False,
    require_syllabic_compound_members: bool = True,
) -> bool:
    environment = rule.environment
    end = start + len(rule.target.tokens)
    left_slots = environment.left.slots if environment.left is not None else ()
    right_slots = environment.right.slots if environment.right is not None else ()

    if compound_boundary_opaque:
        opaque_plus = opaque_compound_boundary_indices(
            sequence,
            require_syllabic_members=require_syllabic_compound_members,
        )
        dom_start = start
        while dom_start > 0 and (dom_start - 1) not in opaque_plus:
            dom_start -= 1
        dom_end = end
        while dom_end < len(sequence) and dom_end not in opaque_plus:
            dom_end += 1
    else:
        opaque_plus = frozenset()
        dom_start = 0
        dom_end = len(sequence)

    def _is_skippable_boundary(idx: int) -> bool:
        return sequence[idx] in MORPHOLOGICAL_BOUNDARY_TOKENS and idx not in opaque_plus

    # Match left slots walking leftward from `start - 1`.
    # Morphological boundary tokens (`+`, `-`) are skipped by default unless
    # the environment slot explicitly names a boundary token (or `+` is opaque).
    cursor = start - 1
    for slot in reversed(left_slots):
        if not _slot_mentions_boundary(slot):
            while cursor >= dom_start and _is_skippable_boundary(cursor):
                cursor -= 1
        if cursor < dom_start or sequence[cursor] not in slot:
            return False
        cursor -= 1
    if environment.word_initial:
        while cursor >= dom_start and _is_skippable_boundary(cursor):
            cursor -= 1
        if cursor >= dom_start:
            return False

    # Match right slots walking rightward from `end`.
    cursor = end
    for slot in right_slots:
        if not _slot_mentions_boundary(slot):
            while cursor < dom_end and _is_skippable_boundary(cursor):
                cursor += 1
        if cursor >= dom_end or sequence[cursor] not in slot:
            return False
        cursor += 1
    if environment.word_final:
        while cursor < dom_end and _is_skippable_boundary(cursor):
            cursor += 1
        if cursor < dom_end:
            return False
    return True


def remap_form_analysis_for_rule(
    analysis: FormAnalysis,
    rule: ParsedSoundRule | object | None,
    result: FormRuleResult,
    *,
    lossless: bool | None = None,
    rule_id: str | None = None,
) -> FormAnalysis | None:
    """Remap ``FormAnalysis`` piece segment indices across one applied rule.

    Handles:
    1. Monotonic offset shifts (substitutions, splits, partial deletions),
    2. Zero-width epenthesis (``loc.start_token == loc.end_token``) anchored via
       ``loc.insertion_anchor`` (``left_piece`` / ``right_piece`` / ``boundary_piece``),
    3. Cross-piece coalescence (``fused:<u1>+<u2>``) in lossless mode, and
    4. Complete piece deletion (``deleted_piece:<unit_id>@<rule_id>`` in notes)
       in lossless mode without wiping surviving pieces to ``whole:unknown``.

    Backward compatibility: when called from legacy ``RuleBasedReconstructor``
    with a ``ParsedSoundRule`` whose locations carry ``replacement_length=None``
    and ``lossless is None``, cross-piece matches and piece-emptying deletions
    preserve the historical ``None`` return.
    """
    if not result.locations:
        return analysis
    input_len = len(result.input_segments)
    positions = tuple(
        idx for piece in analysis.pieces for idx in piece.segment_indices
    )
    if positions != tuple(range(input_len)):
        return None

    has_extended_loc = any(
        loc.replacement_length is not None or loc.start_token == loc.end_token
        for loc in result.locations
    )
    effective_lossless = (
        lossless
        if lossless is not None
        else (has_extended_loc or not isinstance(rule, ParsedSoundRule))
    )
    effective_rule_id = (
        rule_id
        or getattr(rule, "rule_id", None)
        or "rule"
    )
    default_rep_len = (
        len(rule.replacement.tokens)
        if isinstance(rule, ParsedSoundRule)
        else 0
    )

    owner = [0] * input_len
    for piece_idx, piece in enumerate(analysis.pieces):
        for seg_idx in piece.segment_indices:
            owner[seg_idx] = piece_idx

    # Union-find / merge groups for cross-piece coalescence in lossless mode.
    group_parent = list(range(len(analysis.pieces)))

    def _find(p_idx: int) -> int:
        while group_parent[p_idx] != p_idx:
            group_parent[p_idx] = group_parent[group_parent[p_idx]]
            p_idx = group_parent[p_idx]
        return p_idx

    def _union_in_order(piece_indices: Sequence[int]) -> int:
        ordered = sorted({_find(p) for p in piece_indices})
        head = ordered[0]
        for other in ordered[1:]:
            group_parent[other] = head
        return head

    def _choose_epenthesis_piece(loc: MatchLocation) -> int:
        pos = loc.start_token
        left_p = owner[pos - 1] if pos > 0 else None
        right_p = owner[pos] if pos < input_len else None
        if loc.insertion_anchor == "boundary_piece":
            if left_p is not None and analysis.pieces[left_p].kind == "boundary":
                return _find(left_p)
            if right_p is not None and analysis.pieces[right_p].kind == "boundary":
                return _find(right_p)
            if left_p is not None:
                return _find(left_p)
            return _find(right_p if right_p is not None else 0)
        if loc.insertion_anchor == "right_piece":
            if right_p is not None:
                return _find(right_p)
            return _find(left_p if left_p is not None else 0)
        # Default: "left_piece"
        if left_p is not None:
            return _find(left_p)
        return _find(right_p if right_p is not None else 0)

    new_indices_by_group: list[list[int]] = [[] for _ in analysis.pieces]
    in_cursor = 0
    out_cursor = 0

    for loc in result.locations:
        if loc.start_token < in_cursor or loc.end_token > input_len:
            return None
        for i in range(in_cursor, loc.start_token):
            new_indices_by_group[_find(owner[i])].append(out_cursor)
            out_cursor += 1

        rep_len = (
            loc.replacement_length
            if loc.replacement_length is not None
            else default_rep_len
        )
        if loc.start_token == loc.end_token:
            # Zero-width epenthesis.
            target_group = _choose_epenthesis_piece(loc)
        else:
            touched = sorted({owner[i] for i in range(loc.start_token, loc.end_token)})
            if len(touched) > 1:
                if not effective_lossless:
                    return None
                # Fuse all spanned pieces into one canonical group (moving any already-assigned indices).
                head = _union_in_order(touched)
                for p_idx in touched:
                    if p_idx != head and new_indices_by_group[p_idx]:
                        new_indices_by_group[head].extend(new_indices_by_group[p_idx])
                        new_indices_by_group[p_idx].clear()
                target_group = head
            else:
                target_group = _find(touched[0])

        for _ in range(rep_len):
            new_indices_by_group[target_group].append(out_cursor)
            out_cursor += 1
        in_cursor = loc.end_token

    for i in range(in_cursor, input_len):
        new_indices_by_group[_find(owner[i])].append(out_cursor)
        out_cursor += 1

    if out_cursor != len(result.output_segments):
        return None

    # Consolidate merged piece groups.
    members_by_head: dict[int, list[int]] = {}
    for p_idx in range(len(analysis.pieces)):
        head = _find(p_idx)
        members_by_head.setdefault(head, []).append(p_idx)
        if p_idx != head and new_indices_by_group[p_idx]:
            new_indices_by_group[head].extend(new_indices_by_group[p_idx])
            new_indices_by_group[p_idx].clear()

    remapped_pieces = []
    extra_notes: list[str] = []
    for head in sorted(members_by_head):
        member_indices = members_by_head[head]
        idxs = tuple(sorted(set(new_indices_by_group[head])))
        member_pieces = [analysis.pieces[i] for i in member_indices]
        if not idxs:
            if not effective_lossless:
                return None
            for deleted in member_pieces:
                extra_notes.append(f"deleted_piece:{deleted.unit_id}@{effective_rule_id}")
            continue
        if len(member_pieces) == 1:
            remapped_pieces.append(
                member_pieces[0].model_copy(update={"segment_indices": idxs})
            )
        else:
            # Cross-piece coalescence: lossless fused:<u1>+<u2> provenance!
            non_boundary = [p for p in member_pieces if p.kind != "boundary"]
            label_pieces = non_boundary if non_boundary else member_pieces
            fused_unit_id = "fused:" + "+".join(p.unit_id for p in label_pieces)
            fused_kind = next(
                (p.kind for p in label_pieces if p.kind in ("cognate", "whole")),
                label_pieces[0].kind,
            )
            fused_cog = next(
                (p.cognate_set_id for p in label_pieces if p.cognate_set_id is not None),
                None,
            )
            fused_sources = tuple(
                dict.fromkeys(src for p in member_pieces for src in p.sources)
            )
            fused_columns = tuple(
                dict.fromkeys(col for p in member_pieces for col in p.column_ids)
            )
            remapped_pieces.append(
                member_pieces[0].model_copy(
                    update={
                        "unit_id": fused_unit_id,
                        "cognate_set_id": fused_cog,
                        "kind": fused_kind,
                        "segment_indices": idxs,
                        "sources": fused_sources,
                        "column_ids": fused_columns,
                    }
                )
            )

    if not remapped_pieces:
        return None

    # Sort pieces by first segment index and verify exact surface-order partition.
    remapped_pieces.sort(key=lambda piece: piece.segment_indices[0])
    flat = tuple(idx for piece in remapped_pieces for idx in piece.segment_indices)
    if flat != tuple(range(len(result.output_segments))):
        return None

    updated_notes = tuple(dict.fromkeys((*analysis.notes, *extra_notes)))
    return analysis.model_copy(
        update={
            "pieces": tuple(remapped_pieces),
            "notes": updated_notes,
        }
    )


def _select_non_overlapping(
    starts: tuple[int, ...],
    width: int,
) -> tuple[int, ...]:
    selected: list[int] = []
    next_available = 0
    for start in starts:
        if start >= next_available:
            selected.append(start)
            next_available = start + width
    return tuple(selected)


def _replace(
    sequence: tuple[str, ...],
    target: tuple[str, ...],
    replacement: tuple[str, ...],
    starts: tuple[int, ...],
) -> tuple[str, ...]:
    selected = _select_non_overlapping(starts, len(target))
    output: list[str] = []
    cursor = 0
    for start in selected:
        output.extend(sequence[cursor:start])
        output.extend(replacement)
        cursor = start + len(target)
    output.extend(sequence[cursor:])
    return tuple(output)


AnchorExpectation: TypeAlias = Mapping[
    str,
    tuple[str, ...] | Mapping[str, tuple[str, ...]],
]


def _anchors_for_form(
    anchors: AnchorExpectation,
    form_id: str,
) -> Mapping[str, tuple[str, ...]]:
    expected = anchors.get(form_id)
    if expected is None:
        return {}
    if isinstance(expected, tuple):
        # Backward-compatible form: the transformed form doubles as anchor ID.
        return {form_id: expected}
    return expected


class RuleEngine:
    """Apply parsed rules without any dependency on tree traversal."""

    def __init__(
        self,
        *,
        compound_boundary_opaque: bool = False,
        require_syllabic_compound_members: bool = True,
    ) -> None:
        self.compound_boundary_opaque = bool(compound_boundary_opaque)
        self.require_syllabic_compound_members = bool(require_syllabic_compound_members)

    def apply_rule(
        self,
        rule: ParsedSoundRule,
        forms: Sequence[LexicalForm],
        *,
        anchor_expected: AnchorExpectation | None = None,
        source_candidate_ids: Mapping[str, str] | None = None,
        compound_boundary_opaque: bool | None = None,
        require_syllabic_compound_members: bool | None = None,
    ) -> RuleApplicationReport:
        anchors = anchor_expected or {}
        candidate_ids = source_candidate_ids or {}
        eff_opaque = (
            self.compound_boundary_opaque
            if compound_boundary_opaque is None
            else bool(compound_boundary_opaque)
        )
        eff_req_syl = (
            self.require_syllabic_compound_members
            if require_syllabic_compound_members is None
            else bool(require_syllabic_compound_members)
        )
        results: list[FormRuleResult] = []
        for form in forms:
            occurrences = _occurrences(form.segments, rule.target.tokens)
            matching = tuple(
                start
                for start in occurrences
                if _context_matches(
                    rule,
                    form.segments,
                    start,
                    compound_boundary_opaque=eff_opaque,
                    require_syllabic_compound_members=eff_req_syl,
                )
            )
            applied = _select_non_overlapping(matching, len(rule.target.tokens))
            output = _replace(form.segments, rule.target.tokens, rule.replacement.tokens, applied)
            # A rule may delete material; a cascade may not delete a word or
            # reduce it to boundary-only tokens. The refusal is per (rule, form)
            # and leaves the form untouched, so the rest of the cascade still
            # runs and the report still says what happened. See
            # `ApplicationStatus.WOULD_EMPTY_FORM`.
            has_phonetic_output = any(
                token not in form.morphological_boundary_tokens for token in output
            )
            would_empty = bool(applied) and not has_phonetic_output and bool(form.segments)
            if would_empty:
                output = form.segments
                applied = ()
            form_anchors = _anchors_for_form(anchors, form.form_id)
            anchor_ids = tuple(sorted(form_anchors))
            # Match anchors against the resulting form for both mutated forms
            # and conservative retentions so AnchorPolicy.SCORED treats
            # unchanged retentions symmetrically with innovated rules.
            matched_anchor_ids = tuple(
                anchor_id
                for anchor_id, expected in sorted(form_anchors.items())
                if output == expected
            )
            if not occurrences:
                status = ApplicationStatus.TARGET_ABSENT
                explanation = "target sequence is absent"
            elif would_empty:
                status = ApplicationStatus.WOULD_EMPTY_FORM
                explanation = (
                    "rule matched, but applying it would leave the form with no "
                    "segments; the form is carried through unchanged"
                )
            elif not applied:
                status = ApplicationStatus.CONTEXT_MISMATCH
                explanation = "target occurs, but never in the specified environment"
            elif anchor_ids and not matched_anchor_ids:
                status = ApplicationStatus.ANCHOR_MISMATCH
                explanation = "rule applied mechanically, but did not produce the anchor form"
            else:
                status = ApplicationStatus.APPLIED
                explanation = f"rule applied at {len(applied)} location(s)"
            results.append(
                FormRuleResult(
                    form_id=form.form_id,
                    source_candidate_id=candidate_ids.get(form.form_id),
                    input_segments=form.segments,
                    output_segments=output,
                    status=status,
                    locations=tuple(
                        MatchLocation(
                            start_token=start,
                            end_token=start + len(rule.target.tokens),
                        )
                        for start in applied
                    ),
                    target_occurrences=len(occurrences),
                    anchor_ids=anchor_ids,
                    matched_anchor_ids=matched_anchor_ids,
                    explanation=explanation,
                )
            )
        return RuleApplicationReport(rule=rule, results=tuple(results))

    def apply_rules(
        self,
        rules: Sequence[ParsedSoundRule],
        forms: Sequence[LexicalForm],
        *,
        anchor_expected: AnchorExpectation | None = None,
        source_candidate_ids: Mapping[str, str] | None = None,
        compound_boundary_opaque: bool | None = None,
        require_syllabic_compound_members: bool | None = None,
    ) -> tuple[tuple[LexicalForm, ...], tuple[RuleApplicationReport, ...]]:
        """Apply an ordered rule cascade, returning final forms and every diff."""
        current = tuple(forms)
        reports: list[RuleApplicationReport] = []
        for rule in rules:
            report = self.apply_rule(
                rule,
                current,
                anchor_expected=anchor_expected,
                source_candidate_ids=source_candidate_ids,
                compound_boundary_opaque=compound_boundary_opaque,
                require_syllabic_compound_members=require_syllabic_compound_members,
            )
            reports.append(report)
            current = tuple(
                form
                if not result.locations
                else LexicalForm(
                    form_id=form.form_id,
                    variety_id=form.variety_id,
                    concept_id=form.concept_id,
                    segments=result.output_segments,
                    cognate_set_id=form.cognate_set_id,
                    # Membership slices and segment-indexed analyses describe
                    # the pre-rule form and cannot be projected through
                    # arbitrary insertions or deletions without guessing.
                    # Original evidence remains intact in the context and
                    # trajectory.
                    cognate_memberships=(),
                    morphological_boundary_tokens=form.morphological_boundary_tokens,
                    provenance=form.provenance,
                )
                for form, result in zip(current, report.results, strict=True)
            )
        return current, tuple(reports)
