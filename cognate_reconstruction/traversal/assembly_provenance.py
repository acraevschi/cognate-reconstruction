"""Pure, model-neutral structural assembly provenance summaries.

Computed strictly from unstripped `ConceptAssemblyReport.columns` and `child_ids`
(with optional recurrence `csp-*` correspondence sets for pattern ID lookup).
Shared by both the live assembly preview extension and offline critics/auditors
so both surfaces read identical deterministic facts without importing `agent/`
or `evaluation/`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from cognate_reconstruction.schemas.alignment import CorrespondenceSet
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.inventory import (
    ColumnResolution,
    ConceptAssemblyReport,
)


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
            if col.resolved_by == "residue_policy":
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
            item.set_id.startswith("csp-") and not existing.startswith("csp-")
        ):
            index[key] = item.set_id
    return index


def summarize_assembly_provenance(
    reports: Sequence[ConceptAssemblyReport],
    child_ids: Sequence[str],
    *,
    recurrence_sets: Sequence[CorrespondenceSet] = (),
    max_concepts: int | None = None,
    max_patterns: int | None = None,
) -> AssemblyProvenanceReport:
    """Summarize uncommitted column impact and witness coverage over unstripped reports."""
    ordered_children = tuple(child_ids)
    recurrence_by_key = _recurrence_set_id_index(recurrence_sets)

    all_concepts: list[ConceptAssemblyProvenance] = []
    flagged_concepts: list[ConceptAssemblyProvenance] = []

    pattern_concepts: dict[tuple[tuple[str | None, ...], str], set[str]] = defaultdict(set)
    pattern_columns: dict[tuple[tuple[str | None, ...], str], int] = defaultdict(int)
    pattern_emitted: dict[tuple[tuple[str | None, ...], str], int] = defaultdict(int)

    for report in reports:
        summary = _analyze_concept(report, ordered_children)
        all_concepts.append(summary)

        include_in_live = bool(
            summary.has_single_clade_passthrough
            or summary.uncommitted_emitted_columns
            or summary.single_witness_columns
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
            cat_key = (reflexes, _pattern_category(reflexes, col.unit_id))
            pattern_concepts[cat_key].add(report.concept_id)
            pattern_columns[cat_key] += 1
            if col.proto_segment is not None:
                pattern_emitted[cat_key] += 1

    flagged_concepts.sort(
        key=lambda item: (
            -len(set(item.uncommitted_emitted_columns) | set(item.single_witness_columns)),
            not item.has_single_clade_passthrough,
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
    )


summarize = summarize_assembly_provenance

__all__ = [
    "AssemblyProvenanceReport",
    "ConceptAssemblyProvenance",
    "UncommittedPatternImpact",
    "summarize",
    "summarize_assembly_provenance",
]
