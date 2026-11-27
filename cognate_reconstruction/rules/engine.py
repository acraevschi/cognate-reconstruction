"""Deterministic token-level sound-rule application with explicit diffs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias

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


def _context_matches(rule: ParsedSoundRule, sequence: tuple[str, ...], start: int) -> bool:
    environment = rule.environment
    end = start + len(rule.target.tokens)
    left_slots = environment.left.slots if environment.left is not None else ()
    right_slots = environment.right.slots if environment.right is not None else ()

    # Match left slots walking leftward from `start - 1`.
    # Morphological boundary tokens (`+`, `-`) are skipped by default unless
    # the environment slot explicitly names a boundary token.
    cursor = start - 1
    for slot in reversed(left_slots):
        if not _slot_mentions_boundary(slot):
            while cursor >= 0 and sequence[cursor] in MORPHOLOGICAL_BOUNDARY_TOKENS:
                cursor -= 1
        if cursor < 0 or sequence[cursor] not in slot:
            return False
        cursor -= 1
    if environment.word_initial:
        while cursor >= 0 and sequence[cursor] in MORPHOLOGICAL_BOUNDARY_TOKENS:
            cursor -= 1
        if cursor >= 0:
            return False

    # Match right slots walking rightward from `end`.
    cursor = end
    for slot in right_slots:
        if not _slot_mentions_boundary(slot):
            while (
                cursor < len(sequence)
                and sequence[cursor] in MORPHOLOGICAL_BOUNDARY_TOKENS
            ):
                cursor += 1
        if cursor >= len(sequence) or sequence[cursor] not in slot:
            return False
        cursor += 1
    if environment.word_final:
        while (
            cursor < len(sequence)
            and sequence[cursor] in MORPHOLOGICAL_BOUNDARY_TOKENS
        ):
            cursor += 1
        if cursor < len(sequence):
            return False
    return True


def remap_form_analysis_for_rule(
    analysis: FormAnalysis,
    rule: ParsedSoundRule,
    result: FormRuleResult,
) -> FormAnalysis | None:
    """Remap `FormAnalysis` piece segment indices across one applied rule.

    Returns the preserved `FormAnalysis` with updated `segment_indices` whenever
    every match lies strictly inside a single piece and every piece retains at
    least one segment in the output. Returns `None` when a multi-token rule
    spans two or more distinct pieces (ambiguous piece assignment) or when a
    deletion empties a piece cleanly.
    """
    if not result.locations:
        return analysis
    input_len = len(result.input_segments)
    positions = tuple(
        idx for piece in analysis.pieces for idx in piece.segment_indices
    )
    if positions != tuple(range(input_len)):
        return None
    owner = [0] * input_len
    for piece_idx, piece in enumerate(analysis.pieces):
        for seg_idx in piece.segment_indices:
            owner[seg_idx] = piece_idx

    rep_len = len(rule.replacement.tokens)
    new_indices_by_piece: list[list[int]] = [[] for _ in analysis.pieces]
    in_cursor = 0
    out_cursor = 0
    for loc in result.locations:
        touched_pieces = {
            owner[i] for i in range(loc.start_token, loc.end_token)
        }
        if len(touched_pieces) != 1:
            return None
        for i in range(in_cursor, loc.start_token):
            new_indices_by_piece[owner[i]].append(out_cursor)
            out_cursor += 1
        target_piece = owner[loc.start_token]
        for _ in range(rep_len):
            new_indices_by_piece[target_piece].append(out_cursor)
            out_cursor += 1
        in_cursor = loc.end_token
    for i in range(in_cursor, input_len):
        new_indices_by_piece[owner[i]].append(out_cursor)
        out_cursor += 1

    if out_cursor != len(result.output_segments):
        return None
    if any(not idxs for idxs in new_indices_by_piece):
        return None

    remapped_pieces = tuple(
        piece.model_copy(update={"segment_indices": tuple(new_idxs)})
        for piece, new_idxs in zip(
            analysis.pieces, new_indices_by_piece, strict=True
        )
    )
    return analysis.model_copy(update={"pieces": remapped_pieces})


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

    def apply_rule(
        self,
        rule: ParsedSoundRule,
        forms: Sequence[LexicalForm],
        *,
        anchor_expected: AnchorExpectation | None = None,
        source_candidate_ids: Mapping[str, str] | None = None,
    ) -> RuleApplicationReport:
        anchors = anchor_expected or {}
        candidate_ids = source_candidate_ids or {}
        results: list[FormRuleResult] = []
        for form in forms:
            occurrences = _occurrences(form.segments, rule.target.tokens)
            matching = tuple(
                start for start in occurrences if _context_matches(rule, form.segments, start)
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
