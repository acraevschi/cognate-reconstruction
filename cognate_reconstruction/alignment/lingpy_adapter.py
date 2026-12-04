"""Typed wrapper around LingPy pairwise and multiple sequence alignment."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations, product
from typing import Any, Literal

from pydantic import PrivateAttr

from cognate_reconstruction.alignment.protocol import AlignmentFailure
from cognate_reconstruction.schemas.alignment import (
    MAX_CORRESPONDENCE_EXAMPLES,
    AlignmentMember,
    AlignmentResult,
    CorrespondenceDetail,
    CorrespondenceExample,
    CorrespondenceMap,
    CorrespondenceObservation,
    CorrespondenceSummary,
    MultipleAlignmentMap,
)
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.lexicon import (
    CognateMembershipInterpretation,
    CognateMembershipScope,
    LanguageLexicon,
    LexicalForm,
)


@dataclass(frozen=True)
class _AlignmentInput:
    form: LexicalForm
    segments: tuple[str, ...]
    cognate_set_id: str | None
    membership_id: str | None
    membership_scope: CognateMembershipScope | None
    membership_interpretation: CognateMembershipInterpretation | None
    source_segment_indices: tuple[int, ...]
    source_slice_unit: Literal["segment", "morpheme"] | None
    is_anchor: bool


INCLUDE_BOUNDARIES_BY_DEFAULT = True
"""Whether an alignment sees `+` and `-`, absent a caller saying otherwise.

**One default, because the columns have to be one object.** Every consumer of an
alignment in this repository — `summarize_correspondences`, `get_alignments`,
`polarize`, `test_proto_assembly`, the commit-time re-derivation, and
`traversal/assembler.py` — reads the same columns, and a set a model is handed
must be a set the assembler can reproduce. A per-caller default would let two of
them disagree about how many columns a form has, which is the defect
`one_reading_per_node` exists to close, one level down.

It is `True` rather than `False` because assembly builds a parent form out of
alignment columns, so a token the aligner never sees is a token the parent can
never carry. Stripping was free while a parent form was a child's whole string
rewritten by rules — `make_leaf_beam` carries `form.segments` and `RuleEngine`
passes a boundary through untouched — and stopped being free the moment a form
was assembled column by column. `docs/proto_inventory_design.md` §12.5 measures
what it cost: 8 of 46 Polynesian gold concepts unreachable by construction.

A caller that genuinely wants the phonetic string alone — a similarity measure,
a phonotactic count — passes `include_boundaries=False` and gets exactly the old
behaviour.
"""

_LINGPY_GAP = "-"
"""The token LingPy writes into `alm_matrix` for a gap.

It is also one of this repository's two morphological boundaries (`+` and `-`),
and LingPy's SCA table maps `+` to the prosodic block-boundary class `_`, which
splits unsegmented vs. segmented forms into misaligned blocks. Morphological
boundaries are therefore stripped before calling LingPy SCA and deterministically
re-inserted into the aligned phonetic grid afterward when `include_boundaries=True`.
"""

_LINGPY_LEGACY_BOUNDARY = "+"
"""Legacy-only re-spelling of `-` when `legacy_boundary_blocks=True` replays
frozen `contract_version == "legacy"` artifacts with LingPy's historical `+`
block-splitting behavior.
"""


def _strip_boundaries(
    segments: tuple[str, ...],
    boundary_tokens: frozenset[str] = MORPHOLOGICAL_BOUNDARY_TOKENS,
) -> tuple[tuple[str, ...], dict[int, list[str]]]:
    """Split `segments` into pure phonetic tokens and boundary tokens by phonetic seam.

    Seam `j` (`0 <= j < len(phonetic)`) holds boundary tokens immediately
    preceding `phonetic[j]`; seam `len(phonetic)` holds trailing boundaries
    after the last phonetic segment (or all boundaries for a boundary-only row).
    """
    phonetic: list[str] = []
    boundaries_by_phonetic_idx: dict[int, list[str]] = defaultdict(list)
    for token in segments:
        if token in boundary_tokens:
            boundaries_by_phonetic_idx[len(phonetic)].append(token)
        else:
            phonetic.append(token)
    return tuple(phonetic), dict(boundaries_by_phonetic_idx)


def _decode_phonetic_row(
    aligned: Sequence[object],
    phonetic: tuple[str, ...],
) -> tuple[str | None, ...]:
    """Read one LingPy row back, restoring each non-gap token positionally."""
    row: list[str | None] = []
    index = 0
    for token in aligned:
        if token == _LINGPY_GAP:
            row.append(None)
            continue
        if index >= len(phonetic):
            raise RuntimeError(
                "the aligner returned more segments than it was given for "
                f"{phonetic!r}"
            )
        row.append(phonetic[index])
        index += 1
    if index != len(phonetic):
        raise RuntimeError(
            f"the aligner returned {index} of {len(phonetic)} segments for "
            f"{phonetic!r}"
        )
    return tuple(row)


def _reinsert_boundaries(
    aligned_phonetic: Sequence[tuple[str | None, ...]],
    boundaries_by_row: Sequence[dict[int, list[str]]],
    originals: Sequence[tuple[str, ...]],
) -> tuple[tuple[str | None, ...], ...]:
    """Re-insert each row's stripped boundary tokens into the aligned phonetic grid.

    Each boundary sequence is inserted at the seam immediately before its
    following phonetic segment's aligned column (or at the trailing seam after
    all phonetic columns when no phonetic segment follows). Boundaries from
    multiple rows landing at the same seam share a single aligned boundary column.
    """
    if not any(boundaries_by_row):
        return tuple(aligned_phonetic)
    num_rows = len(aligned_phonetic)
    width = len(aligned_phonetic[0]) if aligned_phonetic else 0
    seam_tokens: list[dict[int, list[str]]] = [
        defaultdict(list) for _ in range(num_rows)
    ]
    for row_idx, (phon_row, bmap) in enumerate(
        zip(aligned_phonetic, boundaries_by_row, strict=True)
    ):
        if not bmap:
            continue
        phonetic_cols = [col for col, tok in enumerate(phon_row) if tok is not None]
        phonetic_len = len(phonetic_cols)
        for phon_pos, b_list in sorted(bmap.items()):
            if phon_pos < phonetic_len:
                seam = phonetic_cols[phon_pos]
            elif phonetic_len == 0:
                seam = 0
            else:
                seam = width
            seam_tokens[row_idx][seam].extend(b_list)

    out_rows: list[list[str | None]] = [[] for _ in range(num_rows)]
    for seam in range(width + 1):
        max_b = max(
            (len(seam_tokens[r].get(seam, ())) for r in range(num_rows)),
            default=0,
        )
        for b_idx in range(max_b):
            for r in range(num_rows):
                blist = seam_tokens[r].get(seam, ())
                out_rows[r].append(blist[b_idx] if b_idx < len(blist) else None)
        if seam < width:
            for r in range(num_rows):
                out_rows[r].append(aligned_phonetic[r][seam])

    result = tuple(tuple(row) for row in out_rows)
    for row, orig in zip(result, originals, strict=True):
        recovered = tuple(tok for tok in row if tok is not None)
        if recovered != orig:
            raise RuntimeError(
                "boundary re-insertion altered segment sequence: "
                f"expected {orig!r}, got {recovered!r}"
            )
    return result


def _alignment_inputs(
    form: LexicalForm,
    *,
    is_anchor: bool,
    respect_cognate_sets: bool,
    include_boundaries: bool = INCLUDE_BOUNDARIES_BY_DEFAULT,
) -> tuple[_AlignmentInput, ...]:
    if respect_cognate_sets and form.analysis is not None:
        return tuple(_AlignmentInput(
            form=form,
            segments=tuple(form.segments[index] for index in piece.segment_indices
                if include_boundaries or form.segments[index] not in form.morphological_boundary_tokens),
            cognate_set_id=piece.cognate_set_id,
            membership_id=None, membership_scope=None, membership_interpretation=None,
            source_segment_indices=(), source_slice_unit=None, is_anchor=is_anchor,
        ) for piece in form.analysis.pieces if any(form.segments[index]
             not in form.morphological_boundary_tokens for index in piece.segment_indices))
    if respect_cognate_sets and form.cognate_memberships:
        return tuple(
            _AlignmentInput(
                form=form,
                segments=form.segments_for_membership(
                    membership, include_boundaries=include_boundaries
                ),
                cognate_set_id=membership.cognate_set_id,
                membership_id=membership.membership_id,
                membership_scope=membership.scope,
                membership_interpretation=membership.interpretation,
                source_segment_indices=membership.segment_indices,
                source_slice_unit=membership.slice_unit,
                is_anchor=is_anchor,
            )
            for membership in form.cognate_memberships
        )
    return (
        _AlignmentInput(
            form=form,
            segments=form.segments if include_boundaries else form.phonetic_segments,
            cognate_set_id=(
                form.cognate_set_id if respect_cognate_sets else None
            ),
            membership_id=None,
            membership_scope=None,
            membership_interpretation=None,
            source_segment_indices=(),
            source_slice_unit=None,
            is_anchor=is_anchor,
        ),
    )


def _selection_tag(variety_ids: Sequence[str]) -> str:
    """A short stable tag for one alignment selection.

    An alignment ID used to spell out every participating variety. Inside a
    payload that already lists `variety_ids` once, that is duplication charged
    once per reference — and references are quadratic in the node count, so a
    ten-node selection spent 700 KB of a single call restating who was aligned.

    The selection still has to be *in* the ID: the same cognate set aligned
    against a different set of daughters is a different alignment, and an ID that
    ignored the participants would let two calls collide on one name while
    holding different aligned material.
    """
    material = "\0".join(variety_ids)
    return "msa-" + hashlib.sha256(material.encode()).hexdigest()[:12]


def _context(sequence: tuple[str | None, ...], index: int) -> tuple[str | None, str | None]:
    before = sequence[index - 1] if index > 0 else None
    after = sequence[index + 1] if index + 1 < len(sequence) else None
    return before, after


@dataclass
class _PairAccumulator:
    """Occurrences of one segment pair, with as much trace as was asked for."""

    count: int = 0
    anchor_count: int = 0
    examples: list[CorrespondenceExample] = field(default_factory=list)
    observations: list[CorrespondenceObservation] = field(default_factory=list)


def _pairwise_map(
    left_id: str,
    right_id: str,
    alignments: Sequence[AlignmentResult],
    detail: CorrespondenceDetail,
) -> CorrespondenceMap:
    relevant = tuple(
        alignment
        for alignment in alignments
        if {left_id, right_id}
        <= {member.variety_id for member in alignment.members if not member.is_anchor}
    )
    accumulators: dict[tuple[str | None, str | None], _PairAccumulator] = defaultdict(
        _PairAccumulator
    )
    for alignment in relevant:
        left_members = [m for m in alignment.members if m.variety_id == left_id]
        right_members = [m for m in alignment.members if m.variety_id == right_id]
        anchor_present = any(m.is_anchor for m in alignment.members)
        for left_member, right_member in product(left_members, right_members):
            for index, (left_segment, right_segment) in enumerate(
                zip(left_member.aligned_segments, right_member.aligned_segments, strict=True)
            ):
                accumulator = accumulators[(left_segment, right_segment)]
                accumulator.count += 1
                accumulator.anchor_count += anchor_present
                if detail is CorrespondenceDetail.FULL:
                    accumulator.observations.append(
                        CorrespondenceObservation(
                            alignment_id=alignment.alignment_id,
                            column_index=index,
                            left_segment=left_segment,
                            right_segment=right_segment,
                            left_context=_context(left_member.aligned_segments, index),
                            right_context=_context(right_member.aligned_segments, index),
                            anchor_supported=anchor_present,
                        )
                    )
                elif len(accumulator.examples) < MAX_CORRESPONDENCE_EXAMPLES:
                    example = CorrespondenceExample(
                        alignment_id=alignment.alignment_id,
                        column_index=index,
                    )
                    # One node can contribute several members to a cognate set,
                    # so the same column is visited once per member pair. Those
                    # repeats are real occurrences and stay in `count`, but a
                    # sample of three pointers should be three *different*
                    # pointers.
                    if example not in accumulator.examples:
                        accumulator.examples.append(example)
    summaries = tuple(
        CorrespondenceSummary(
            left_segment=pair[0],
            right_segment=pair[1],
            count=accumulator.count,
            anchor_count=accumulator.anchor_count,
            example_observations=tuple(accumulator.observations),
            example_columns=tuple(accumulator.examples),
        )
        for pair, accumulator in sorted(
            accumulators.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))
        )
    )
    return CorrespondenceMap(
        left_variety_id=left_id,
        right_variety_id=right_id,
        alignment_ids=tuple(alignment.alignment_id for alignment in relevant),
        correspondences=summaries,
    )


_SUPPORTED_MODES = frozenset({"global", "overlap", "dialign"})


class _LazyMultipleAlignmentMap(MultipleAlignmentMap):
    """`MultipleAlignmentMap` that defers `O(k^2)` `_pairwise_map` work on SUMMARY calls.

    Callers such as `align_tuple`, `local_witnesses`, `summarize_correspondences`,
    and `ProtoInventoryAssembler` only read `alignments` and never inspect
    `pairwise_correspondences`. Computing pairwise summaries lazily avoids the
    quadratic overhead while preserving full compatibility for callers that do
    read `pairwise_correspondences`.
    """

    _pairwise_pending: bool = PrivateAttr(default=False)

    def _materialize_pairwise(self) -> None:
        priv = object.__getattribute__(self, "__pydantic_private__")
        if priv is not None and priv.get("_pairwise_pending"):
            priv["_pairwise_pending"] = False
            variety_ids = object.__getattribute__(self, "__dict__")["variety_ids"]
            alignments = object.__getattribute__(self, "__dict__")["alignments"]
            detail = object.__getattribute__(self, "__dict__")["detail"]
            computed = tuple(
                _pairwise_map(left_id, right_id, alignments, detail)
                for left_id, right_id in combinations(variety_ids, 2)
            )
            object.__getattribute__(self, "__dict__")["pairwise_correspondences"] = computed

    def __getattribute__(self, name: str) -> Any:
        if name == "pairwise_correspondences":
            priv = object.__getattribute__(self, "__pydantic_private__")
            if priv is not None and priv.get("_pairwise_pending"):
                object.__getattribute__(self, "_materialize_pairwise")()
        return super().__getattribute__(name)

    def model_copy(
        self,
        *,
        update: dict[str, Any] | None = None,
        deep: bool = False,
    ) -> MultipleAlignmentMap:
        if update is not None and "pairwise_correspondences" in update:
            d = object.__getattribute__(self, "__dict__")
            return MultipleAlignmentMap.model_validate(
                {
                    "evidence_revision": update.get("evidence_revision", d["evidence_revision"]),
                    "variety_ids": update.get("variety_ids", d["variety_ids"]),
                    "alignments": update.get("alignments", d["alignments"]),
                    "pairwise_correspondences": update["pairwise_correspondences"],
                    "detail": update.get("detail", d["detail"]),
                }
            )
        self._materialize_pairwise()
        return super().model_copy(update=update, deep=deep)

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._materialize_pairwise()
        return super().model_dump(*args, **kwargs)

    def model_dump_json(self, *args: Any, **kwargs: Any) -> str:
        self._materialize_pairwise()
        return super().model_dump_json(*args, **kwargs)

    def __eq__(self, other: object) -> bool:
        self._materialize_pairwise()
        if isinstance(other, _LazyMultipleAlignmentMap):
            other._materialize_pairwise()
        if isinstance(other, MultipleAlignmentMap):
            return (
                self.evidence_revision == other.evidence_revision
                and self.variety_ids == other.variety_ids
                and self.alignments == other.alignments
                and self.pairwise_correspondences == other.pairwise_correspondences
                and self.detail == other.detail
            )
        return NotImplemented


class LingPyAligner:
    """Align cognate-aware concept groups across two or more lexicons."""

    def __init__(
        self,
        *,
        method: Literal["sca"] = "sca",
        mode: Literal["global", "overlap", "dialign"] = "global",
    ) -> None:
        if method != "sca":
            raise ValueError("LingPyAligner currently supports only the SCA model")
        if mode == "local":
            raise ValueError(
                "unsupported LingPy alignment mode 'local': LingPy Multiple.prog_align "
                "does not support local multiple alignment (use 'global', 'overlap', or 'dialign')"
            )
        if mode not in _SUPPORTED_MODES:
            raise ValueError(f"unsupported LingPy alignment mode {mode!r}")
        self.method = method
        self.mode = mode

    def align(
        self,
        left: LanguageLexicon,
        right: LanguageLexicon,
        anchors: tuple[LexicalForm, ...] = (),
        *,
        include_boundaries: bool = INCLUDE_BOUNDARIES_BY_DEFAULT,
    ) -> CorrespondenceMap:
        """Compatibility pairwise view derived from the same n-way engine.

        The returned map references its alignments by ID. A caller that needs
        the aligned material itself calls `align_multiple` and reads
        `alignments` there, where it is held once.
        """
        result = self.align_multiple(
            (left, right), anchors, include_boundaries=include_boundaries
        )
        return result.pairwise_correspondences[0]

    def align_multiple(
        self,
        lexicons: Sequence[LanguageLexicon],
        anchors: tuple[LexicalForm, ...] = (),
        *,
        respect_cognate_sets: bool = True,
        correspondence_detail: CorrespondenceDetail = CorrespondenceDetail.FULL,
        include_boundaries: bool = INCLUDE_BOUNDARIES_BY_DEFAULT,
        legacy_boundary_blocks: bool = False,
    ) -> MultipleAlignmentMap:
        """Align every concept's cognate set across `lexicons`.

        `include_boundaries` decides whether `+` and `-` are aligned material or
        are stripped before the aligner sees them. It defaults to including
        them; :data:`INCLUDE_BOUNDARIES_BY_DEFAULT` records why, and why the
        default is shared rather than chosen per caller.
        """
        from lingpy import Multiple  # type: ignore[import-untyped]

        selected = tuple(lexicons)
        variety_ids = tuple(lexicon.variety_id for lexicon in selected)
        if len(variety_ids) < 2 or len(set(variety_ids)) != len(variety_ids):
            raise ValueError("alignment requires at least two distinct lexicons")
        selection_tag = _selection_tag(variety_ids)

        grouped: dict[tuple[str, str | None], list[_AlignmentInput]] = defaultdict(list)
        for lexicon in selected:
            for form in lexicon.forms:
                for item in _alignment_inputs(
                    form,
                    is_anchor=False,
                    respect_cognate_sets=respect_cognate_sets,
                    include_boundaries=include_boundaries,
                ):
                    grouped[(form.concept_id, item.cognate_set_id)].append(item)
        anchor_inputs = tuple(
            item
            for anchor in anchors
            for item in _alignment_inputs(
                anchor,
                is_anchor=True,
                respect_cognate_sets=respect_cognate_sets,
                include_boundaries=include_boundaries,
            )
        )

        alignments: list[AlignmentResult] = []
        for (concept_id, cognate_set_id), form_inputs in sorted(
            grouped.items(), key=lambda item: (item[0][0], item[0][1] or "")
        ):
            present = {item.form.variety_id for item in form_inputs}
            if len(present) < 2:
                continue
            compatible_anchors = [
                item
                for item in anchor_inputs
                if item.form.concept_id == concept_id
                and (
                    not respect_cognate_sets
                    or item.cognate_set_id is None
                    or cognate_set_id is None
                    or item.cognate_set_id == cognate_set_id
                )
            ]
            material = form_inputs + compatible_anchors
            if self.mode not in _SUPPORTED_MODES:
                raise ValueError(f"unsupported LingPy alignment mode {self.mode!r}")
            if legacy_boundary_blocks and include_boundaries:
                encoded = tuple(
                    tuple(
                        _LINGPY_LEGACY_BOUNDARY if seg == _LINGPY_GAP else seg
                        for seg in item.segments
                    )
                    for item in material
                )
                try:
                    multiple = Multiple([list(row) for row in encoded])
                    multiple.prog_align(model="sca", mode=self.mode)
                except (ArithmeticError, ValueError) as error:
                    group = cognate_set_id or "unassigned"
                    raise AlignmentFailure(
                        f"the aligner refused concept {concept_id!r} in cognate "
                        f"set {group!r}: {type(error).__name__}: {error}"
                    ) from error
                aligned_rows = tuple(
                    _decode_phonetic_row(aligned, item.segments)
                    for item, aligned in zip(material, multiple.alm_matrix, strict=True)
                )
            else:
                stripped = [_strip_boundaries(item.segments) for item in material]
                phonetic_rows = [phon for phon, _ in stripped]
                boundaries_by_row = [bmap for _, bmap in stripped]
                if not include_boundaries and any(not row for row in phonetic_rows):
                    group = cognate_set_id or "unassigned"
                    raise AlignmentFailure(
                        f"the aligner refused concept {concept_id!r} in cognate "
                        f"set {group!r}: ValueError: empty phonetic sequence"
                    )
                non_empty_indices = [
                    idx for idx, row in enumerate(phonetic_rows) if row
                ]
                if len(non_empty_indices) >= 2:
                    try:
                        multiple = Multiple(
                            [list(phonetic_rows[idx]) for idx in non_empty_indices]
                        )
                        multiple.prog_align(model="sca", mode=self.mode)
                    except (ArithmeticError, ValueError) as error:
                        # LingPy raises `ZeroDivisionError` on zero self-similarity rows
                        # and bare `ValueError` on rows containing only SCA-unknown or
                        # empty tokens (e.g. tone `˩`, `?`, `Ø`, `0`, `*`, or
                        # boundary-only forms when `include_boundaries=False`).
                        # Converting both to `AlignmentFailure` names the refused group
                        # cleanly instead of crashing `_correspondence_maps`.
                        group = cognate_set_id or "unassigned"
                        raise AlignmentFailure(
                            f"the aligner refused concept {concept_id!r} in cognate "
                            f"set {group!r}: {type(error).__name__}: {error}"
                        ) from error
                    decoded_non_empty = {
                        idx: _decode_phonetic_row(aligned, phonetic_rows[idx])
                        for idx, aligned in zip(
                            non_empty_indices, multiple.alm_matrix, strict=True
                        )
                    }
                    width = len(next(iter(decoded_non_empty.values())))
                    aligned_phonetic = [
                        decoded_non_empty.get(idx, (None,) * width)
                        for idx in range(len(material))
                    ]
                elif len(non_empty_indices) == 1:
                    only_idx = non_empty_indices[0]
                    width = len(phonetic_rows[only_idx])
                    aligned_phonetic = [
                        phonetic_rows[only_idx] if idx == only_idx else (None,) * width
                        for idx in range(len(material))
                    ]
                else:
                    aligned_phonetic = [() for _ in material]
                if include_boundaries:
                    aligned_rows = _reinsert_boundaries(
                        aligned_phonetic,
                        boundaries_by_row,
                        [item.segments for item in material],
                    )
                else:
                    aligned_rows = tuple(aligned_phonetic)
            members = tuple(
                AlignmentMember(
                    form_id=item.form.form_id,
                    variety_id=item.form.variety_id,
                    concept_id=concept_id,
                    cognate_set_id=item.cognate_set_id,
                    membership_id=item.membership_id,
                    membership_scope=item.membership_scope,
                    membership_interpretation=item.membership_interpretation,
                    source_segment_indices=item.source_segment_indices,
                    source_slice_unit=item.source_slice_unit,
                    aligned_segments=aligned_row,
                    is_anchor=item.is_anchor,
                )
                for item, aligned_row in zip(material, aligned_rows, strict=True)
            )
            group_suffix = cognate_set_id or "unassigned"
            alignments.append(
                AlignmentResult(
                    alignment_id=f"{selection_tag}:{concept_id}:{group_suffix}",
                    concept_id=concept_id,
                    cognate_set_id=cognate_set_id,
                    members=members,
                    method=self.method,
                    mode=self.mode,
                )
            )

        if correspondence_detail is CorrespondenceDetail.FULL:
            pairwise = tuple(
                _pairwise_map(left_id, right_id, alignments, correspondence_detail)
                for left_id, right_id in combinations(variety_ids, 2)
            )
            return MultipleAlignmentMap(
                variety_ids=variety_ids,
                alignments=tuple(alignments),
                pairwise_correspondences=pairwise,
                detail=correspondence_detail,
            )
        lazy_result = _LazyMultipleAlignmentMap(
            variety_ids=variety_ids,
            alignments=tuple(alignments),
            pairwise_correspondences=(),
            detail=correspondence_detail,
        )
        lazy_result._pairwise_pending = True
        return lazy_result
