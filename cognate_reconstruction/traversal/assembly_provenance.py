"""Pure, model-neutral structural assembly provenance summaries.

Computed strictly from unstripped `ConceptAssemblyReport.columns` and `child_ids`
(with optional recurrence `P*` / legacy `csp-*` correspondence sets for pattern ID lookup).
Shared by both the live assembly preview extension and offline critics/auditors
so both surfaces read identical deterministic facts without importing `agent/`
or `evaluation/`.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from cognate_reconstruction.alignment.short_ids import is_pattern_id
from cognate_reconstruction.schemas.alignment import CorrespondenceSet
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.inventory import (
    ColumnResolution,
    ConceptAssemblyReport,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm


@dataclass(frozen=True)
class PeripheralSpanCandidate:
    """One deterministic outer single-witness peripheral span over aligned columns."""

    peripheral_span_id: str
    concept_id: str
    position: Literal["prefix", "suffix"]
    witness_child_index: int
    witness_child_id: str
    column_indices: tuple[int, ...]
    evidence_column_ids: tuple[str | None, ...]
    segments: tuple[str, ...]
    material_segments: tuple[str, ...]
    unit_ids: tuple[str | None, ...]
    has_enclosing_boundary: bool
    stem_attested_child_count: int
    material_unit_ids: tuple[str | None, ...] = ()


@dataclass(frozen=True)
class SlicedPeripheralSpan:
    """An attestation-geometric peripheral span with >=1 column claimed by a commitment."""

    concept_id: str
    peripheral_span_id: str
    position: Literal["prefix", "suffix"]
    witness_child_id: str
    span_column_indices: tuple[int, ...]
    committed_column_indices: tuple[int, ...]
    uncommitted_column_indices: tuple[int, ...]
    committed_set_ids: tuple[str, ...]
    segments: tuple[str, ...]


@dataclass(frozen=True)
class PeripheralSpanProvenance:
    """Factual provenance summary for one peripheral single-witness span."""

    peripheral_span_id: str
    position: Literal["prefix", "suffix"]
    witness_child_id: str
    column_indices: tuple[int, ...]
    segments: tuple[str, ...]
    currently_emitted: bool
    outgroup_available: bool = False
    outgroup_attested: bool | None = None
    outgroup_matching_node_ids: tuple[str, ...] = ()
    outgroup_matching_forms: tuple[str, ...] = ()


@dataclass(frozen=True)
class ConceptAssemblyProvenance:
    """Per-concept structural facts derived from unstripped column resolutions."""

    concept_id: str
    emitted_column_count: int
    active_child_count: int
    uncommitted_emitted_columns: tuple[int, ...] = ()
    single_witness_columns: tuple[int, ...] = ()
    peripheral_single_witness_columns: tuple[int, ...] = ()
    internal_uncommitted_single_witness_columns: tuple[int, ...] = ()
    uncommitted_disagreeing_core_columns: tuple[int, ...] = ()
    best_witness_coverage: tuple[str, int] | None = None
    has_single_clade_passthrough: bool = False
    has_peripheral_single_witness_span: bool = False
    has_multi_witness_uncommitted_mix: bool = False
    has_uncommitted_multi_witness_core: bool = False
    columns_stripped: bool = False
    peripheral_spans: tuple[PeripheralSpanProvenance, ...] = ()
    sliced_peripheral_spans: tuple[SlicedPeripheralSpan, ...] = ()


@dataclass(frozen=True)
class UncommittedPatternImpact:
    """Impact summary for one uncommitted (`residue_policy`) child reflex tuple."""

    reflexes: tuple[str | None, ...]
    set_id: str | None
    concept_count: int
    column_count: int
    emitted_column_count: int
    example_concept_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class AssemblyProvenanceReport:
    """Node-level structural provenance over assembled concepts and uncommitted patterns."""

    child_ids: tuple[str, ...]
    total_concept_count: int
    concepts: tuple[ConceptAssemblyProvenance, ...]
    concept_total: int
    uncommitted_patterns: tuple[UncommittedPatternImpact, ...]
    pattern_total: int
    all_concepts: tuple[ConceptAssemblyProvenance, ...] = ()
    single_clade_passthrough_concept_count: int = 0
    peripheral_single_witness_span_concept_count: int = 0
    multi_witness_uncommitted_mix_concept_count: int = 0
    uncommitted_multi_witness_core_concept_count: int = 0
    columns_stripped: bool = False
    sliced_peripheral_spans: tuple[SlicedPeripheralSpan, ...] = ()


def _is_boundary_only_reflexes(reflexes: Sequence[str | None]) -> bool:
    non_null = [seg for seg in reflexes if seg is not None]
    return bool(non_null) and all(
        seg in MORPHOLOGICAL_BOUNDARY_TOKENS for seg in non_null
    )


def compute_peripheral_span_id(
    concept_id: str,
    position: Literal["prefix", "suffix"],
    witness_child_id: str,
    material_segments: Sequence[str],
    material_unit_ids: Sequence[str | None] = (),
) -> str:
    """Compute a semantic, tuple-invariant ``pspan-*`` identifier for one peripheral span."""
    span_digest = hashlib.sha256(
        json.dumps(
            [
                concept_id,
                position,
                witness_child_id,
                list(material_segments),
                list(material_unit_ids),
            ],
            ensure_ascii=True,
        ).encode()
    ).hexdigest()[:12]
    return f"pspan-{span_digest}"


def _attested_child_indices(column: ColumnResolution) -> set[int]:
    return {idx for idx, reflex in enumerate(column.reflexes) if reflex is not None}


def _pattern_category(reflexes: Sequence[str | None], unit_id: str | None = None) -> str:
    if unit_id is not None and unit_id.startswith("boundary:"):
        return "boundary"
    non_null = [seg for seg in reflexes if seg is not None]
    if non_null and all(seg in MORPHOLOGICAL_BOUNDARY_TOKENS for seg in non_null):
        return "boundary"
    return "material"


def _partition_units(
    columns: Sequence[ColumnResolution],
) -> list[tuple[str | None, list[ColumnResolution]]]:
    """Group columns by `unit_id` preserving first-seen unit order."""
    by_unit: dict[str | None, list[ColumnResolution]] = {}
    order: list[str | None] = []
    for column in columns:
        unit_id = column.unit_id
        if unit_id not in by_unit:
            by_unit[unit_id] = []
            order.append(unit_id)
        by_unit[unit_id].append(column)
    return [(unit_id, by_unit[unit_id]) for unit_id in order]


def _any_child_reproduces_unit(
    unit_columns: Sequence[ColumnResolution],
    child_count: int,
) -> bool:
    emitted = tuple(
        col.proto_segment for col in unit_columns if col.proto_segment is not None
    )
    for child_idx in range(child_count):
        child_segments = tuple(
            col.reflexes[child_idx]
            for col in unit_columns
            if child_idx < len(col.reflexes) and col.reflexes[child_idx] is not None
        )
        if emitted == child_segments:
            return True
    return False


def identify_peripheral_spans(
    concept_id: str,
    child_ids: Sequence[str],
    reflexes_by_column: Sequence[Sequence[str | None]],
    *,
    evidence_column_ids: Sequence[str | None] | None = None,
    unit_ids: Sequence[str | None] | None = None,
    resolved_by_column: Sequence[str | None] | None = None,
    require_boundary_if_multi_unit: bool = False,
) -> tuple[PeripheralSpanCandidate, ...]:
    """Identify outer single-witness peripheral spans across an aligned column sequence.

    Shared deterministically across assembly, provenance reporting, and position
    verification. All-gap columns are skipped uniformly while mapping returned
    ``column_indices`` back to caller coordinates so all-gap columns never shift
    or split spans. Span IDs are hashed semantically on
    ``(concept_id, position, witness_child_id, material_segments, material_unit_ids)``
    so the same physical affix keeps one stable ``pspan-*`` ID across candidate tuples.
    """
    if len(child_ids) < 2 or not reflexes_by_column:
        return ()

    # Skip all-gap columns uniformly across ConceptAssemblyReport.columns,
    # assembly_provenance, verify_positions, and assembler.resolve_columns.
    non_gap_indices = [
        idx
        for idx, refs in enumerate(reflexes_by_column)
        if any(r is not None for r in refs)
    ]
    n_cols = len(non_gap_indices)
    if n_cols == 0:
        return ()

    compact_reflexes = [reflexes_by_column[idx] for idx in non_gap_indices]
    compact_resolved_by = (
        [
            resolved_by_column[idx] if idx < len(resolved_by_column) else None
            for idx in non_gap_indices
        ]
        if resolved_by_column is not None
        else None
    )
    compact_unit_ids = (
        [
            unit_ids[idx] if idx < len(unit_ids) else None
            for idx in non_gap_indices
        ]
        if unit_ids is not None
        else None
    )

    core_indices = [
        i
        for i, refs in enumerate(compact_reflexes)
        if sum(r is not None for r in refs) >= 2
    ]
    if not core_indices:
        return ()

    first_core, last_core = core_indices[0], core_indices[-1]
    stem_attested_child_count = len(
        {
            c
            for i in core_indices
            for c, r in enumerate(compact_reflexes[i])
            if r is not None
        }
    )
    distinct_units = {u for u in (compact_unit_ids or ()) if u is not None}
    is_multi_unit = len(distinct_units) > 1

    def _eligible_witness(col_idx: int) -> int | None:
        if (
            compact_resolved_by is not None
            and compact_resolved_by[col_idx] != "residue_policy"
        ):
            return None
        attested = [
            c for c, r in enumerate(compact_reflexes[col_idx]) if r is not None
        ]
        if len(attested) != 1:
            return None
        w = attested[0]
        if w >= len(child_ids):
            return None
        return w

    claimed: set[int] = set()
    raw_spans: list[tuple[Literal["prefix", "suffix"], int, tuple[int, ...], bool]] = []

    # Left periphery (0 .. first_core - 1): '+'/'-'-bounded spans [a .. b]
    i = 0
    while i < first_core:
        w = _eligible_witness(i)
        if w is None or compact_reflexes[i][w] in MORPHOLOGICAL_BOUNDARY_TOKENS:
            i += 1
            continue
        j = i
        while (
            j < first_core
            and _eligible_witness(j) == w
            and compact_reflexes[j][w] not in MORPHOLOGICAL_BOUNDARY_TOKENS
        ):
            j += 1
        if (
            j < first_core
            and _eligible_witness(j) == w
            and compact_reflexes[j][w] in MORPHOLOGICAL_BOUNDARY_TOKENS
        ):
            indices = tuple(range(i, j + 1))
            raw_spans.append(("prefix", w, indices, True))
            claimed.update(indices)
            i = j + 1
        else:
            i = j

    # Left periphery: remaining contiguous >= 2-column non-boundary runs
    if not (require_boundary_if_multi_unit and is_multi_unit):
        i = 0
        while i < first_core:
            if i in claimed:
                i += 1
                continue
            w = _eligible_witness(i)
            if w is None or compact_reflexes[i][w] in MORPHOLOGICAL_BOUNDARY_TOKENS:
                i += 1
                continue
            j = i
            while (
                j < first_core
                and j not in claimed
                and _eligible_witness(j) == w
                and compact_reflexes[j][w] not in MORPHOLOGICAL_BOUNDARY_TOKENS
            ):
                j += 1
            if j - i >= 2:
                indices = tuple(range(i, j))
                raw_spans.append(("prefix", w, indices, False))
                claimed.update(indices)
            i = j

    # Right periphery (last_core + 1 .. n_cols - 1): '+'/'-'-bounded spans [a .. b]
    i = last_core + 1
    while i < n_cols:
        w = _eligible_witness(i)
        if w is None or compact_reflexes[i][w] not in MORPHOLOGICAL_BOUNDARY_TOKENS:
            i += 1
            continue
        j = i + 1
        while (
            j < n_cols
            and _eligible_witness(j) == w
            and compact_reflexes[j][w] not in MORPHOLOGICAL_BOUNDARY_TOKENS
        ):
            j += 1
        if j > i + 1:
            indices = tuple(range(i, j))
            raw_spans.append(("suffix", w, indices, True))
            claimed.update(indices)
            i = j
        else:
            i += 1

    # Right periphery: remaining contiguous >= 2-column non-boundary runs
    if not (require_boundary_if_multi_unit and is_multi_unit):
        i = last_core + 1
        while i < n_cols:
            if i in claimed:
                i += 1
                continue
            w = _eligible_witness(i)
            if w is None or compact_reflexes[i][w] in MORPHOLOGICAL_BOUNDARY_TOKENS:
                i += 1
                continue
            j = i
            while (
                j < n_cols
                and j not in claimed
                and _eligible_witness(j) == w
                and compact_reflexes[j][w] not in MORPHOLOGICAL_BOUNDARY_TOKENS
            ):
                j += 1
            if j - i >= 2:
                indices = tuple(range(i, j))
                raw_spans.append(("suffix", w, indices, False))
                claimed.update(indices)
            i = j

    raw_spans.sort(key=lambda item: (item[2][0], item[2][-1]))

    candidates: list[PeripheralSpanCandidate] = []
    for position, w, compact_indices, has_enclosing_boundary in raw_spans:
        col_indices = tuple(non_gap_indices[k] for k in compact_indices)
        witness_child_id = child_ids[w]
        span_ev_col_ids = tuple(
            evidence_column_ids[k]
            if (evidence_column_ids is not None and k < len(evidence_column_ids))
            else None
            for k in col_indices
        )
        span_unit_ids = tuple(
            unit_ids[k]
            if (unit_ids is not None and k < len(unit_ids))
            else None
            for k in col_indices
        )
        segments = tuple(
            str(reflexes_by_column[k][w]) for k in col_indices
        )
        material_pairs = [
            (seg, uid)
            for seg, uid in zip(segments, span_unit_ids, strict=True)
            if seg not in MORPHOLOGICAL_BOUNDARY_TOKENS
        ]
        material_segments = tuple(seg for seg, _ in material_pairs)
        material_unit_ids = tuple(uid for _, uid in material_pairs)
        span_id = compute_peripheral_span_id(
            concept_id,
            position,
            witness_child_id,
            material_segments,
            material_unit_ids,
        )
        candidates.append(
            PeripheralSpanCandidate(
                peripheral_span_id=span_id,
                concept_id=concept_id,
                position=position,
                witness_child_index=w,
                witness_child_id=witness_child_id,
                column_indices=col_indices,
                evidence_column_ids=span_ev_col_ids,
                segments=segments,
                material_segments=material_segments,
                unit_ids=span_unit_ids,
                has_enclosing_boundary=has_enclosing_boundary,
                stem_attested_child_count=stem_attested_child_count,
                material_unit_ids=material_unit_ids,
            )
        )
    return tuple(candidates)


def detect_sliced_peripheral_spans(
    report: ConceptAssemblyReport,
    child_ids: Sequence[str],
) -> tuple[SlicedPeripheralSpan, ...]:
    """Detect attestation-geometric peripheral spans with >=1 column claimed by a commitment."""
    columns = report.columns
    if not columns or len(child_ids) < 2:
        return ()
    span_candidates = identify_peripheral_spans(
        report.concept_id,
        child_ids,
        [col.reflexes for col in columns],
        evidence_column_ids=[col.evidence_column_id for col in columns],
        unit_ids=[col.unit_id for col in columns],
        resolved_by_column=None,
        require_boundary_if_multi_unit=False,
    )
    sliced: list[SlicedPeripheralSpan] = []
    for span in span_candidates:
        committed_indices = tuple(
            columns[idx].column_index
            for idx in span.column_indices
            if columns[idx].resolved_by in {"set", "conditioned_set"}
        )
        if not committed_indices:
            continue
        uncommitted_indices = tuple(
            columns[idx].column_index
            for idx in span.column_indices
            if columns[idx].resolved_by not in {"set", "conditioned_set"}
        )
        committed_set_ids = tuple(
            dict.fromkeys(
                columns[idx].set_id
                for idx in span.column_indices
                if columns[idx].resolved_by in {"set", "conditioned_set"}
                and columns[idx].set_id is not None
            )
        )
        sliced.append(
            SlicedPeripheralSpan(
                concept_id=report.concept_id,
                peripheral_span_id=span.peripheral_span_id,
                position=span.position,
                witness_child_id=span.witness_child_id,
                span_column_indices=tuple(
                    columns[idx].column_index for idx in span.column_indices
                ),
                committed_column_indices=committed_indices,
                uncommitted_column_indices=uncommitted_indices,
                committed_set_ids=committed_set_ids,
                segments=span.segments,
            )
        )
    return tuple(sliced)


def _outgroup_form_cog_unit_ids(form: LexicalForm) -> set[str]:
    units: set[str] = {f"cog:{cid}" for cid in form.cognate_set_ids}
    if form.analysis is not None:
        for piece in form.analysis.pieces:
            if piece.unit_id.startswith("cog:"):
                units.add(piece.unit_id)
    return units


def _split_boundary_pieces(segments: Sequence[str]) -> list[tuple[str, ...]]:
    pieces: list[tuple[str, ...]] = []
    current: list[str] = []
    for seg in segments:
        if seg in MORPHOLOGICAL_BOUNDARY_TOKENS:
            pieces.append(tuple(current))
            current = []
        else:
            current.append(seg)
    pieces.append(tuple(current))
    return pieces


def _outgroup_form_matches_span(
    form: LexicalForm,
    span: PeripheralSpanCandidate,
    span_cog_unit_ids: set[str],
) -> bool:
    if span_cog_unit_ids and (span_cog_unit_ids & _outgroup_form_cog_unit_ids(form)):
        return True
    mat = span.material_segments
    if not mat:
        return False
    segs = form.segments
    m = len(mat)
    if span.position == "prefix":
        if (
            len(segs) > m
            and segs[:m] == mat
            and segs[m] in MORPHOLOGICAL_BOUNDARY_TOKENS
        ):
            return True
        pieces = _split_boundary_pieces(segs)
        if len(pieces) >= 2 and any(piece == mat for piece in pieces[:-1]):
            return True
    else:
        if (
            len(segs) > m
            and segs[-m:] == mat
            and segs[-(m + 1)] in MORPHOLOGICAL_BOUNDARY_TOKENS
        ):
            return True
        pieces = _split_boundary_pieces(segs)
        if len(pieces) >= 2 and any(piece == mat for piece in pieces[1:]):
            return True
    return False


def _contiguous_single_witness_residue_runs(
    edge_slice: Sequence[ColumnResolution],
) -> list[int]:
    """Scan an outer edge slice for contiguous >= 2-column same-witness residue runs.

    Ignores committed boundary/drop columns or other-child dropped gaps at the edge
    so a committed `(None, '+') -> Ø` or third-child drop never masks a peripheral
    single-witness span.
    """
    matched: list[int] = []
    run_child: int | None = None
    run_indices: list[int] = []

    def _flush() -> None:
        if len(run_indices) >= 2:
            matched.extend(run_indices)

    for col in edge_slice:
        attested = _attested_child_indices(col)
        if (
            col.resolved_by == "residue_policy"
            and col.proto_segment is not None
            and len(attested) == 1
        ):
            child_idx = next(iter(attested))
            if run_child == child_idx:
                run_indices.append(col.column_index)
            else:
                _flush()
                run_child = child_idx
                run_indices = [col.column_index]
        else:
            _flush()
            run_child = None
            run_indices = []
    _flush()
    return matched


def _analyze_concept(
    report: ConceptAssemblyReport,
    child_ids: tuple[str, ...],
    *,
    outgroup_available: bool = False,
    outgroup_forms: Sequence[tuple[str, LexicalForm]] = (),
) -> ConceptAssemblyProvenance:
    columns = report.columns
    if not columns:
        # Summary-stripped reports carry `columns=()` with `column_count > 0`;
        # never fabricate single-clade passthrough when columns were stripped.
        if report.column_count > 0:
            return ConceptAssemblyProvenance(
                concept_id=report.concept_id,
                emitted_column_count=0,
                active_child_count=0,
                has_single_clade_passthrough=False,
                columns_stripped=True,
            )
        has_restorations = bool(getattr(report, "restorations", ()))
        has_passthrough = bool(report.assembled_segments) and not has_restorations
        return ConceptAssemblyProvenance(
            concept_id=report.concept_id,
            emitted_column_count=0,
            active_child_count=1 if has_passthrough else 0,
            has_single_clade_passthrough=has_passthrough,
            columns_stripped=False,
        )

    active_children: set[int] = set()
    emitted_columns: list[ColumnResolution] = []
    uncommitted_emitted: list[int] = []
    single_witness: list[int] = []

    for col in columns:
        attested = _attested_child_indices(col)
        active_children.update(attested)
        if col.proto_segment is not None:
            emitted_columns.append(col)
            if col.resolved_by == "residue_policy" and not _is_boundary_only_reflexes(
                col.reflexes
            ):
                uncommitted_emitted.append(col.column_index)
            if len(attested) == 1:
                single_witness.append(col.column_index)

    active_child_count = len(active_children)
    emitted_count = len(emitted_columns)

    best_witness_coverage: tuple[str, int] | None = None
    if emitted_count > 0 and child_ids:
        best_child = child_ids[0]
        best_k = -1
        for child_idx, child_id in enumerate(child_ids):
            covered = sum(
                1
                for col in emitted_columns
                if child_idx < len(col.reflexes) and col.reflexes[child_idx] is not None
            )
            if covered > best_k:
                best_k = covered
                best_child = child_id
        best_witness_coverage = (best_child, best_k)

    peripheral_single_witness: list[int] = []
    internal_uncommitted_single_witness: list[int] = []
    uncommitted_disagreeing_core: list[int] = []
    has_single_clade_passthrough = False
    has_unit_uncommitted_cross_blend = False
    child_count = len(child_ids)

    span_candidates = identify_peripheral_spans(
        report.concept_id,
        child_ids,
        [col.reflexes for col in columns],
        evidence_column_ids=[col.evidence_column_id for col in columns],
        unit_ids=[col.unit_id for col in columns],
        resolved_by_column=None,
        require_boundary_if_multi_unit=False,
    )
    core_unit_ids = {
        col.unit_id
        for col in columns
        if col.unit_id is not None and len(_attested_child_indices(col)) >= 2
    }
    peripheral_spans: list[PeripheralSpanProvenance] = []
    sliced_peripheral_spans: list[SlicedPeripheralSpan] = []
    for span in span_candidates:
        committed_indices = tuple(
            columns[idx].column_index
            for idx in span.column_indices
            if columns[idx].resolved_by in {"set", "conditioned_set"}
        )
        if committed_indices:
            uncommitted_indices = tuple(
                columns[idx].column_index
                for idx in span.column_indices
                if columns[idx].resolved_by not in {"set", "conditioned_set"}
            )
            committed_set_ids = tuple(
                dict.fromkeys(
                    columns[idx].set_id
                    for idx in span.column_indices
                    if columns[idx].resolved_by in {"set", "conditioned_set"}
                    and columns[idx].set_id is not None
                )
            )
            sliced_peripheral_spans.append(
                SlicedPeripheralSpan(
                    concept_id=report.concept_id,
                    peripheral_span_id=span.peripheral_span_id,
                    position=span.position,
                    witness_child_id=span.witness_child_id,
                    span_column_indices=tuple(
                        columns[idx].column_index for idx in span.column_indices
                    ),
                    committed_column_indices=committed_indices,
                    uncommitted_column_indices=uncommitted_indices,
                    committed_set_ids=committed_set_ids,
                    segments=span.segments,
                )
            )

        emitted_residue_cols = [
            columns[idx].column_index
            for idx in span.column_indices
            if columns[idx].proto_segment is not None
            and columns[idx].resolved_by == "residue_policy"
        ]
        if span.has_enclosing_boundary:
            if any(
                columns[idx].proto_segment not in MORPHOLOGICAL_BOUNDARY_TOKENS
                for idx in span.column_indices
                if columns[idx].proto_segment is not None
                and columns[idx].resolved_by == "residue_policy"
            ):
                peripheral_single_witness.extend(emitted_residue_cols)
        elif len(emitted_residue_cols) >= 2:
            peripheral_single_witness.extend(emitted_residue_cols)

        if not any(
            columns[idx].resolved_by in ("residue_policy", "residue_disposition")
            for idx in span.column_indices
        ):
            continue

        material_indices = [
            idx
            for idx in span.column_indices
            if columns[idx].reflexes[span.witness_child_index]
            not in MORPHOLOGICAL_BOUNDARY_TOKENS
        ]
        currently_emitted = any(
            columns[idx].proto_segment is not None for idx in material_indices
        )

        outgroup_attested: bool | None = None
        outgroup_matching_node_ids: tuple[str, ...] = ()
        outgroup_matching_forms: tuple[str, ...] = ()
        if outgroup_available:
            span_cog_unit_ids = {
                u
                for u in span.unit_ids
                if u is not None and u.startswith("cog:") and u not in core_unit_ids
            }
            matched_nodes: set[str] = set()
            matched_forms: set[tuple[str, str]] = set()
            for variety_id, form in outgroup_forms:
                if _outgroup_form_matches_span(form, span, span_cog_unit_ids):
                    matched_nodes.add(variety_id)
                    matched_forms.add(
                        (variety_id, f"{variety_id}:{' '.join(form.segments)}")
                    )
            outgroup_attested = bool(matched_nodes)
            outgroup_matching_node_ids = tuple(sorted(matched_nodes))
            outgroup_matching_forms = tuple(
                rendered for _vid, rendered in sorted(matched_forms)[:4]
            )

        peripheral_spans.append(
            PeripheralSpanProvenance(
                peripheral_span_id=span.peripheral_span_id,
                position=span.position,
                witness_child_id=span.witness_child_id,
                column_indices=tuple(
                    columns[idx].column_index for idx in span.column_indices
                ),
                segments=span.segments,
                currently_emitted=currently_emitted,
                outgroup_available=outgroup_available,
                outgroup_attested=outgroup_attested,
                outgroup_matching_node_ids=outgroup_matching_node_ids,
                outgroup_matching_forms=outgroup_matching_forms,
            )
        )

    for _unit_id, unit_cols in _partition_units(columns):
        unit_active: set[int] = set()
        for col in unit_cols:
            unit_active.update(_attested_child_indices(col))
        unit_emitted = [col for col in unit_cols if col.proto_segment is not None]

        if (
            len(unit_active) == 1
            and all(col.resolved_by == "residue_policy" for col in unit_cols)
            and bool(unit_emitted)
        ):
            has_single_clade_passthrough = True

        core_indices = [
            idx
            for idx, col in enumerate(unit_cols)
            if len(_attested_child_indices(col)) >= 2
        ]
        if not core_indices:
            continue

        first_core, last_core = core_indices[0], core_indices[-1]

        if active_child_count >= 2:
            for edge_slice in (unit_cols[:first_core], unit_cols[last_core + 1 :]):
                if len(edge_slice) < 2:
                    continue
                peripheral_single_witness.extend(
                    _contiguous_single_witness_residue_runs(edge_slice)
                )

        unit_internal_gaps = 0
        unit_disagreeing_core = 0
        unit_core_uncommitted_emitted = False
        unit_internal_committed_gap = False
        for pos in range(first_core, last_core + 1):
            col = unit_cols[pos]
            if _is_boundary_only_reflexes(col.reflexes):
                continue
            attested = _attested_child_indices(col)
            if col.proto_segment is not None and col.resolved_by == "residue_policy":
                unit_core_uncommitted_emitted = True
            if first_core < pos < last_core and len(attested) == 1:
                if col.resolved_by == "residue_policy" and col.proto_segment is not None:
                    internal_uncommitted_single_witness.append(col.column_index)
                    unit_internal_gaps += 1
                elif col.proto_segment is not None:
                    unit_internal_committed_gap = True
            elif (
                len(attested) >= 2
                and col.resolved_by == "residue_policy"
                and col.proto_segment is not None
                and len({col.reflexes[idx] for idx in attested}) > 1
            ):
                uncommitted_disagreeing_core.append(col.column_index)
                unit_disagreeing_core += 1

        if (
            unit_core_uncommitted_emitted
            and unit_emitted
            and not _any_child_reproduces_unit(unit_cols, child_count)
            and (
                unit_internal_gaps > 0
                or unit_internal_committed_gap
                or unit_disagreeing_core > 0
            )
        ):
            has_unit_uncommitted_cross_blend = True

    has_multi_witness_uncommitted_mix = bool(
        active_child_count >= 2
        and uncommitted_emitted
        and (
            (
                best_witness_coverage is not None
                and best_witness_coverage[1] < emitted_count
            )
            or bool(internal_uncommitted_single_witness)
            or has_unit_uncommitted_cross_blend
        )
    )

    return ConceptAssemblyProvenance(
        concept_id=report.concept_id,
        emitted_column_count=emitted_count,
        active_child_count=active_child_count,
        uncommitted_emitted_columns=tuple(uncommitted_emitted),
        single_witness_columns=tuple(single_witness),
        peripheral_single_witness_columns=tuple(sorted(set(peripheral_single_witness))),
        internal_uncommitted_single_witness_columns=tuple(
            sorted(set(internal_uncommitted_single_witness))
        ),
        uncommitted_disagreeing_core_columns=tuple(
            sorted(set(uncommitted_disagreeing_core))
        ),
        best_witness_coverage=best_witness_coverage,
        has_single_clade_passthrough=has_single_clade_passthrough,
        has_peripheral_single_witness_span=bool(peripheral_single_witness),
        has_multi_witness_uncommitted_mix=has_multi_witness_uncommitted_mix,
        has_uncommitted_multi_witness_core=bool(uncommitted_disagreeing_core),
        columns_stripped=False,
        peripheral_spans=tuple(peripheral_spans),
        sliced_peripheral_spans=tuple(sliced_peripheral_spans),
    )


def _recurrence_set_id_index(
    recurrence_sets: Sequence[CorrespondenceSet],
) -> dict[tuple[tuple[str | None, ...], str], str]:
    index: dict[tuple[tuple[str | None, ...], str], str] = {}
    for item in recurrence_sets:
        if not item.set_id:
            continue
        segs = tuple(item.segments)
        key = (segs, _pattern_category(segs, item.scope_id))
        existing = index.get(key)
        if existing is None or (
            is_pattern_id(item.set_id) and not is_pattern_id(existing)
        ):
            index[key] = item.set_id
    return index


def summarize_assembly_provenance(
    reports: Sequence[ConceptAssemblyReport],
    child_ids: Sequence[str],
    *,
    recurrence_sets: Sequence[CorrespondenceSet] = (),
    outgroup_lexicons: Sequence[LanguageLexicon] = (),
    max_concepts: int | None = None,
    max_patterns: int | None = None,
) -> AssemblyProvenanceReport:
    """Summarize uncommitted column impact and witness coverage over unstripped reports."""
    ordered_children = tuple(child_ids)
    recurrence_by_key = _recurrence_set_id_index(recurrence_sets)
    outgroup_available = bool(outgroup_lexicons)
    outgroup_forms_by_concept: dict[str, list[tuple[str, LexicalForm]]] = defaultdict(
        list
    )
    if outgroup_available:
        for lex in outgroup_lexicons:
            for form in lex.forms:
                outgroup_forms_by_concept[form.concept_id].append(
                    (lex.variety_id, form)
                )

    all_concepts: list[ConceptAssemblyProvenance] = []
    flagged_concepts: list[ConceptAssemblyProvenance] = []

    pattern_concepts: dict[tuple[tuple[str | None, ...], str], set[str]] = defaultdict(set)
    pattern_columns: dict[tuple[tuple[str | None, ...], str], int] = defaultdict(int)
    pattern_emitted: dict[tuple[tuple[str | None, ...], str], int] = defaultdict(int)

    for report in reports:
        summary = _analyze_concept(
            report,
            ordered_children,
            outgroup_available=outgroup_available,
            outgroup_forms=outgroup_forms_by_concept.get(report.concept_id, ()),
        )
        all_concepts.append(summary)

        include_in_live = bool(
            summary.has_single_clade_passthrough
            or summary.uncommitted_emitted_columns
            or summary.single_witness_columns
            or summary.peripheral_spans
            or summary.sliced_peripheral_spans
            or (
                summary.best_witness_coverage is not None
                and summary.best_witness_coverage[1] < summary.emitted_column_count
            )
        )
        if include_in_live:
            flagged_concepts.append(summary)

        for col in report.columns:
            if col.resolved_by != "residue_policy":
                continue
            reflexes = tuple(col.reflexes)
            if _is_boundary_only_reflexes(reflexes):
                continue
            cat_key = (reflexes, _pattern_category(reflexes, col.unit_id))
            pattern_concepts[cat_key].add(report.concept_id)
            pattern_columns[cat_key] += 1
            if col.proto_segment is not None:
                pattern_emitted[cat_key] += 1

    flagged_concepts.sort(
        key=lambda item: (
            -len(set(item.uncommitted_emitted_columns) | set(item.single_witness_columns)),
            not item.has_single_clade_passthrough,
            not bool(item.peripheral_spans),
            item.concept_id,
        )
    )
    concept_total = len(flagged_concepts)
    sliced_concepts = (
        tuple(flagged_concepts[:max_concepts])
        if max_concepts is not None
        else tuple(flagged_concepts)
    )

    patterns = [
        UncommittedPatternImpact(
            reflexes=cat_key[0],
            set_id=recurrence_by_key.get(cat_key),
            concept_count=len(cids),
            column_count=pattern_columns[cat_key],
            emitted_column_count=pattern_emitted[cat_key],
            example_concept_ids=tuple(sorted(cids)[:3]),
        )
        for cat_key, cids in pattern_concepts.items()
    ]
    # Rank emitting patterns ahead of 0-emission witness-gap patterns so
    # MAX_PROVENANCE_PATTERNS never lets dropped witness gaps crowd out emissions.
    patterns.sort(
        key=lambda item: (
            item.emitted_column_count == 0,
            -item.concept_count,
            -item.column_count,
            tuple(segment or "" for segment in item.reflexes),
        )
    )
    pattern_total = len(patterns)
    sliced_patterns = (
        tuple(patterns[:max_patterns]) if max_patterns is not None else tuple(patterns)
    )

    return AssemblyProvenanceReport(
        child_ids=ordered_children,
        total_concept_count=len(all_concepts),
        concepts=sliced_concepts,
        concept_total=concept_total,
        uncommitted_patterns=sliced_patterns,
        pattern_total=pattern_total,
        all_concepts=tuple(all_concepts),
        single_clade_passthrough_concept_count=sum(
            1 for item in all_concepts if item.has_single_clade_passthrough
        ),
        peripheral_single_witness_span_concept_count=sum(
            1 for item in all_concepts if item.has_peripheral_single_witness_span
        ),
        multi_witness_uncommitted_mix_concept_count=sum(
            1 for item in all_concepts if item.has_multi_witness_uncommitted_mix
        ),
        uncommitted_multi_witness_core_concept_count=sum(
            1 for item in all_concepts if item.has_uncommitted_multi_witness_core
        ),
        columns_stripped=any(item.columns_stripped for item in all_concepts),
        sliced_peripheral_spans=tuple(
            sliced
            for item in all_concepts
            for sliced in item.sliced_peripheral_spans
        ),
    )


summarize = summarize_assembly_provenance

__all__ = [
    "AssemblyProvenanceReport",
    "ConceptAssemblyProvenance",
    "PeripheralSpanCandidate",
    "PeripheralSpanProvenance",
    "SlicedPeripheralSpan",
    "UncommittedPatternImpact",
    "compute_peripheral_span_id",
    "detect_sliced_peripheral_spans",
    "identify_peripheral_spans",
    "summarize",
    "summarize_assembly_provenance",
]
