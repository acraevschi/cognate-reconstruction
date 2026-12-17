"""Retrieve the evidence that settles which branch innovated.

Rules in this interface are child-to-parent, so "make the children agree" is
satisfiable by rewriting either child toward the other. Nothing in the tool
surface ever asked which one changed, and live runs answered it backwards:
`ʔ > Ø / #_` scoped to the one Tongic branch that *keeps* the glottal stop,
`f > h` and `t > k` scoped to North Marquesan when Hawaiian is the innovator.

The evidence that decides it was already in the harness. `list_available_nodes`
and `search_forms(scope="available_tree")` expose every observed node outside
the active children and every node already reconstructed in this run, tagged
`OUTGROUP` or `DESCENDANT`, and across a whole ten-language benchmark run the
model reached for that scope once. Advice in a document is not a mechanism.

This is data retrieval, not a prior. Given one correspondence over the active
children, it aligns those children with each node outside them and reports what
each of those nodes shows in the same columns. It deliberately does not say
which value is original — see `PolarizeResult` — because that judgement is the
model's and its record is the committed rule's `directionality_rationale`.

Three properties of the technique, each measured by `tools/outgroup_probe.py`
against the withheld gold on the Polynesian benchmark:

- **Support is a property of clades, not of daughters.** Averaging over
  daughters scores exactly what alphabetical tie-breaking scores, because most
  Polynesian daughters lost `*ʔ` and similarity to the out-group degenerates
  into a majority vote over shared innovations. Every node report carries its
  `descendant_leaf_ids` so nodes belonging to one clade can be read as one
  witness.
- **Presence is evidence; absence is not.** A node showing a segment puts that
  segment outside the group under study. A node lacking it has no distinctive
  segment to attest, and scoring the empty set as trivially supported drops the
  measured result *below* alphabetical order. Only presence is summarised in
  `candidates`.
- **Morphology comes first.** Material added at a morph boundary is innovation
  however well its segments are attested elsewhere — `m a n u` against
  `m a n u + l e l e` — so a boundary in a form outranks any count here.
"""

from __future__ import annotations

from collections import defaultdict

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.schemas import (
    MAX_POLARIZE_EXAMPLE_CONCEPTS,
    ColumnPosition,
    PolarizeArgs,
    PolarizeCandidateSummary,
    PolarizeNodeReport,
    PolarizeResult,
    PolarizeSegmentObservation,
)
from cognate_reconstruction.agent.tools.errors import ToolInputError
from cognate_reconstruction.schemas.alignment import (
    MAX_CORRESPONDENCE_EXAMPLES,
    AlignmentMember,
    CorrespondenceDetail,
)
from cognate_reconstruction.schemas.common import WorkbenchModel
from cognate_reconstruction.schemas.lexicon import LanguageLexicon
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
    NodeEvidence,
)


def _edge_ok(
    member: AlignmentMember,
    column: int,
    position: ColumnPosition,
) -> bool:
    """Is this column at the word edge the caller asked for, for this member?

    An alignment pads with gaps, so "word-initial" is "no non-gap segment in an
    earlier column of this member" rather than "column zero".
    """
    if position is ColumnPosition.ANY:
        return True
    segments = member.aligned_segments
    if position is ColumnPosition.INITIAL:
        return all(segment is None for segment in segments[:column])
    return all(segment is None for segment in segments[column + 1 :])


def matching_column(
    members_by_node: dict[str, tuple[AlignmentMember, ...]],
    column: int,
    child_ids: tuple[str, ...],
    wanted: tuple[str | None, ...],
    position: ColumnPosition,
) -> bool:
    for child_id, value in zip(child_ids, wanted, strict=True):
        members = members_by_node.get(child_id, ())
        if not any(
            member.aligned_segments[column] == value
            and _edge_ok(member, column, position)
            for member in members
        ):
            return False
    return True


def outside_nodes(
    context: AgentContext,
    selected: tuple[str, ...],
) -> tuple[NodeEvidence, ...]:
    active = set(context.child_ids)
    available = tuple(
        item for item in context.evidence if item.node_id not in active
    )
    if not selected:
        return available
    known = {item.node_id for item in available}
    unknown = sorted(set(selected) - known)
    if unknown:
        raise ToolInputError(
            "polarize compares nodes outside the active children; these are "
            f"not available for that: {unknown}",
            code="unknown-node",
        )
    return tuple(item for item in available if item.node_id in selected)


def restrict(
    lexicon: LanguageLexicon,
    concept_ids: set[str],
) -> LanguageLexicon:
    if not concept_ids:
        return lexicon
    return lexicon.model_copy(
        update={
            "forms": tuple(
                form for form in lexicon.forms if form.concept_id in concept_ids
            )
        }
    )


def _witnesses(outside: tuple[NodeEvidence, ...]) -> str:
    """Say how many of the inspected nodes can actually polarize anything.

    Only an out-group can: it lies outside this node's subtree, so a segment it
    shows was present before the node split. A descendant lies *inside* the
    subtree and shows what this node's own children became, which is the
    proposition under test rather than evidence about it.

    Counting them together would be the cladistic error the tool exists to
    prevent, and it is not hypothetical: at the root every available node is a
    descendant, so a note reading "14 nodes outside the active children were
    inspected" is true and reads exactly like out-group support.
    """
    outgroups = sum(
        item.relation is EvidenceRelation.OUTGROUP for item in outside
    )
    descendants = len(outside) - outgroups
    if not outgroups:
        return (
            f"{descendants} node(s) were inspected and every one of them is a "
            "descendant of this node, so none can polarize this correspondence: "
            "a descendant lies inside the subtree and shows what these children "
            "became. This node has no out-group, which at the root is not a gap "
            "in the data — nothing lies outside it"
        )
    if not descendants:
        return f"{outgroups} out-group node(s) were inspected"
    return (
        f"{outgroups} out-group node(s) were inspected, plus {descendants} "
        "descendant(s), which lie inside this node's subtree and polarize nothing"
    )


def _note(
    columns: int,
    child_ids: tuple[str, ...],
    outside: tuple[NodeEvidence, ...],
) -> str:
    scope = ", ".join(child_ids)
    if not outside:
        return (
            "No node outside the active children is available at all, so "
            "nothing here can polarize this correspondence."
        )
    if not columns:
        return (
            f"No aligned column shows this correspondence across [{scope}]; "
            f"{_witnesses(outside)}."
        )
    return (
        f"{columns} aligned column(s) show this correspondence across [{scope}]; "
        f"{_witnesses(outside)}. Counts only — which value is original is your "
        "judgement."
    )


def polarize(
    raw_arguments: WorkbenchModel,
    context: AgentContext,
    call_id: str,  # noqa: ARG001 - uniform tool signature
) -> PolarizeResult:
    arguments = PolarizeArgs.model_validate(raw_arguments)
    # Raises unknown-node for anything that is not an active child.
    child_lexicons = tuple(
        context.lexicon(child_id, arguments.segmentation_overlay_id)
        for child_id in arguments.child_ids
    )
    # Always validate alignment_overlay_id and unit_orders regardless of
    # len(child_ids) or respect_cognate_sets.
    overrides = context.alignment_overrides(arguments.alignment_overlay_id)
    if arguments.unit_orders:
        order_concepts = [claim.concept_id for claim in arguments.unit_orders]
        if len(order_concepts) != len(set(order_concepts)):
            raise ToolInputError(
                "unit_orders may name each concept only once",
                code="alignment-failed",
            )
        available_concepts = {
            form.concept_id
            for lex in child_lexicons
            for form in lex.forms
        }
        unknown_order_concepts = sorted(set(order_concepts) - available_concepts)
        if unknown_order_concepts:
            raise ToolInputError(
                f"unit_orders names {unknown_order_concepts}, which have no form here",
                code="alignment-failed",
            )
    if arguments.set_id is not None and len(arguments.child_ids) < 2:
        raise ToolInputError(
            "polarize set_id requires at least two child_ids matching the surveyed correspondence set",
            code="unknown-correspondence-set",
            remediation="Pass all compared child_ids for set_id, or omit set_id when polarizing a single child.",
        )
    outside = outside_nodes(context, arguments.node_ids)
    # Already normalized: `PolarizeArgs` maps every written spelling of a gap
    # to None at the boundary, so a gap is None here exactly as it is in an
    # `AlignmentMember`, which is what `matching_column` compares against.
    wanted = arguments.correspondence
    if not outside:
        return PolarizeResult(
            child_ids=arguments.child_ids,
            correspondence=arguments.correspondence,
            columns_matched=0,
            matched_concept_count=0,
            segmentation_overlay_id=arguments.segmentation_overlay_id,
            note=_note(0, arguments.child_ids, outside),
        )

    selected_concepts = set(arguments.concept_ids)
    if arguments.respect_cognate_sets and len(arguments.child_ids) >= 2:
        return _polarize_local(arguments, context, outside)
    lexicons = [
        restrict(lexicon, selected_concepts) for lexicon in child_lexicons
    ]
    lexicons.extend(
        restrict(
            context.evidence_lexicon(
                item.node_id, arguments.segmentation_overlay_id
            ),
            selected_concepts,
        )
        for item in outside
    )
    if not any(lexicon.forms for lexicon in lexicons):
        raise ToolInputError(
            "no forms matched the requested node and concept scope",
            code="empty-scope",
        )
    # As in the other alignment adapters, the aligner is deterministic core and
    # knows nothing about tool codes, so a refused selection is coded here.
    try:
        alignment_map = context.aligner.align_multiple(
            lexicons,
            respect_cognate_sets=arguments.respect_cognate_sets,
            correspondence_detail=CorrespondenceDetail.SUMMARY,
        )
    except ToolInputError:
        raise
    except ValueError as error:
        raise ToolInputError(str(error), code="alignment-failed") from error
    if overrides:
        from cognate_reconstruction.agent.tools.inventory_evidence import (
            apply_alignment_overrides,
        )
        from cognate_reconstruction.agent.tools.local_witnesses import (
            align_sequence_to_profile,
        )

        # Apply child overrides while retaining outgroup members in each alignment.
        # For any alignment whose child rows changed (including width-changing
        # overrides), align outgroup sequences against the overridden child profile.
        child_only_map = apply_alignment_overrides(
            alignment_map,
            overrides,
            context.child_ids,
            preserve_non_child_members=False,
        )
        child_rows_by_aln = {
            aln.alignment_id: {
                m.variety_id: m.aligned_segments for m in aln.members if not m.is_anchor
            }
            for aln in child_only_map.alignments
        }
        updated_alns = []
        for aln in alignment_map.alignments:
            overridden = child_rows_by_aln.get(aln.alignment_id, {})
            child_changed = bool(overridden) and any(
                m.variety_id in overridden
                and m.aligned_segments != overridden[m.variety_id]
                for m in aln.members
            )
            if child_changed:
                child_rows = tuple(
                    overridden[m.variety_id]
                    for m in aln.members
                    if m.variety_id in overridden
                )
                override_width = len(child_rows[0])
                profile = tuple(
                    tuple(row[col_idx] for row in child_rows)
                    for col_idx in range(override_width)
                )
                new_members = []
                for m in aln.members:
                    if m.variety_id in overridden:
                        new_members.append(
                            m.model_copy(
                                update={"aligned_segments": overridden[m.variety_id]}
                            )
                        )
                    else:
                        out_tokens = tuple(
                            s for s in m.aligned_segments if s is not None
                        )
                        mapping = align_sequence_to_profile(profile, out_tokens)
                        aligned_out = tuple(
                            out_tokens[tok_idx] if tok_idx is not None else None
                            for tok_idx in mapping
                        )
                        new_members.append(
                            m.model_copy(
                                update={"aligned_segments": aligned_out}
                            )
                        )
                updated_alns.append(
                    aln.model_copy(update={"members": tuple(new_members)})
                )
            else:
                updated_alns.append(aln)
        alignment_map = alignment_map.model_copy(
            update={"alignments": tuple(updated_alns)}
        )
    if arguments.set_id is not None:
        from cognate_reconstruction.alignment.correspondence_sets import (
            build_correspondence_sets,
            one_reading_per_node,
        )
        from cognate_reconstruction.agent.tools.inventory_evidence import (
            apply_alignment_overrides,
        )

        child_whole_map = context.aligner.align_multiple(
            one_reading_per_node(
                [restrict(lexicon, selected_concepts) for lexicon in child_lexicons]
            ),
            respect_cognate_sets=False,
            correspondence_detail=CorrespondenceDetail.SUMMARY,
        )
        if overrides:
            child_whole_map = apply_alignment_overrides(
                child_whole_map, overrides, context.child_ids
            )
        inv = build_correspondence_sets(
            child_whole_map,
            node_ids=arguments.child_ids,
            segmentation_overlay_id=arguments.segmentation_overlay_id,
            alignment_overlay_id=arguments.alignment_overlay_id,
        )
        known = next(
            (
                s
                for s in (*inv.sets, *inv.recurrence_patterns)
                if s.set_id == arguments.set_id
            ),
            None,
        )
        if known is None or known.segments != arguments.correspondence:
            raise ToolInputError(
                "polarize set_id is stale or disagrees with correspondence",
                code="unknown-correspondence-set",
            )

    columns_matched = 0
    matched_concepts: list[str] = []
    counts: dict[str, dict[str | None, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    examples: dict[tuple[str, str | None], list[str]] = defaultdict(list)
    covered: dict[str, int] = defaultdict(int)
    outside_ids = tuple(item.node_id for item in outside)
    for alignment in alignment_map.alignments:
        members_by_node: dict[str, tuple[AlignmentMember, ...]] = {}
        for member in alignment.members:
            members_by_node[member.variety_id] = (
                *members_by_node.get(member.variety_id, ()),
                member,
            )
        width = len(alignment.members[0].aligned_segments)
        for column in range(width):
            if not matching_column(
                members_by_node,
                column,
                arguments.child_ids,
                wanted,
                arguments.position,
            ):
                continue
            columns_matched += 1
            if alignment.concept_id not in matched_concepts:
                matched_concepts.append(alignment.concept_id)
            for node_id in outside_ids:
                members = members_by_node.get(node_id, ())
                if not members:
                    continue
                covered[node_id] += 1
                for segment in dict.fromkeys(
                    member.aligned_segments[column] for member in members
                ):
                    counts[node_id][segment] += 1
                    seen = examples[(node_id, segment)]
                    if (
                        alignment.concept_id not in seen
                        and len(seen) < MAX_CORRESPONDENCE_EXAMPLES
                    ):
                        seen.append(alignment.concept_id)

    nodes = tuple(
        PolarizeNodeReport(
            node_id=item.node_id,
            relation=item.relation,
            kind=item.kind,
            is_attestation=item.kind is EvidenceKind.OBSERVED,
            descendant_leaf_ids=item.descendant_leaf_ids,
            columns_covered=covered.get(item.node_id, 0),
            observations=tuple(
                PolarizeSegmentObservation(
                    segment=segment,
                    count=count,
                    example_concept_ids=tuple(examples[(item.node_id, segment)]),
                )
                for segment, count in sorted(
                    counts.get(item.node_id, {}).items(),
                    key=lambda entry: (-entry[1], entry[0] or ""),
                )
            ),
        )
        for item in outside
    )
    # Presence only, and one entry per distinct competing value. A node that
    # lacks a segment is never listed as evidence against it.
    candidates = tuple(
        PolarizeCandidateSummary(
            segment=segment,
            observed_node_ids=tuple(
                report.node_id
                for report in nodes
                if report.kind is EvidenceKind.OBSERVED
                and any(item.segment == segment for item in report.observations)
            ),
            reconstructed_node_ids=tuple(
                report.node_id
                for report in nodes
                if report.kind is EvidenceKind.RECONSTRUCTED
                and any(item.segment == segment for item in report.observations)
            ),
        )
        for segment in dict.fromkeys(
            value for value in wanted if value is not None
        )
    )
    return PolarizeResult(
        child_ids=arguments.child_ids,
        correspondence=arguments.correspondence,
        columns_matched=columns_matched,
        matched_concept_count=len(matched_concepts),
        matched_concept_ids=tuple(
            matched_concepts[:MAX_POLARIZE_EXAMPLE_CONCEPTS]
        ),
        nodes=nodes,
        candidates=candidates,
        segmentation_overlay_id=arguments.segmentation_overlay_id,
        note=_note(columns_matched, arguments.child_ids, outside),
    )


__all__ = ["polarize"]



def _polarize_local(arguments, context, outside):
    from cognate_reconstruction.alignment.units import evidence_map
    from cognate_reconstruction.alignment.correspondence_sets import build_correspondence_sets
    from cognate_reconstruction.agent.tools.inventory_evidence import (
        column_bindings,
        reindex_alignment_overrides,
    )
    from cognate_reconstruction.agent.tools.local_witnesses import local_witnesses

    overrides = context.alignment_overrides(arguments.alignment_overlay_id)
    resolved_seg = context.resolve_overlay_id(arguments.segmentation_overlay_id)
    resolved_aln = context.resolve_alignment_overlay_id(arguments.alignment_overlay_id)
    arg_child_ids = tuple(arguments.child_ids)
    ctx_child_ids = tuple(context.child_ids)

    def _build_reading_and_inv(target_ids: tuple[str, ...]):
        lexicons = tuple(
            context.evidence_lexicon(n, arguments.segmentation_overlay_id)
            for n in target_ids
        )
        reindexed = reindex_alignment_overrides(overrides, ctx_child_ids, target_ids)
        reading_obj, _ = evidence_map(
            lexicons,
            context.aligner,
            unit_orders=arguments.unit_orders,
            overrides=reindexed,
            overlay_ids=(
                resolved_seg,
                resolved_aln,
            ),
            cache=context.unit_alignment_cache,
            survey_child_beam_top_k=context.survey_child_beam_top_k,
            canonical_child_ids=ctx_child_ids,
        )
        inv_obj = build_correspondence_sets(
            reading_obj,
            node_ids=target_ids,
            segmentation_overlay_id=resolved_seg,
            alignment_overlay_id=resolved_aln,
        )
        return reading_obj, inv_obj

    try:
        if arguments.set_id is None and set(arg_child_ids) <= set(ctx_child_ids):
            # Align under canonical context.child_ids so full-node overrides
            # apply cleanly even when arguments.child_ids is a subset or
            # permutation, then match columns on arguments.child_ids.
            reading_node_ids = ctx_child_ids
            reading, inventory = _build_reading_and_inv(ctx_child_ids)
        else:
            reading_node_ids = arg_child_ids
            reading, inventory = _build_reading_and_inv(arg_child_ids)
    except ValueError as error:
        raise ToolInputError(str(error), code='alignment-failed') from error

    kind = 'recurrence'
    selected_sets = None
    if arguments.set_id:
        local = next((s for s in inventory.sets if s.set_id == arguments.set_id), None)
        pattern = next(
            (s for s in inventory.recurrence_patterns if s.set_id == arguments.set_id),
            None,
        )
        known = local or pattern
        matched_corr = arguments.correspondence
        if (
            (known is None or known.segments != matched_corr)
            and set(arg_child_ids) == set(ctx_child_ids)
            and arg_child_ids != ctx_child_ids
        ):
            # Fall back to canonical context.child_ids order when caller passed
            # a full-node set_id with reordered child_ids.
            try:
                ctx_reading, ctx_inv = _build_reading_and_inv(ctx_child_ids)
            except ValueError as error:
                raise ToolInputError(str(error), code='alignment-failed') from error
            idx_by_arg = {cid: idx for idx, cid in enumerate(arg_child_ids)}
            ctx_corr = tuple(
                arguments.correspondence[idx_by_arg[cid]] for cid in ctx_child_ids
            )
            ctx_local = next(
                (s for s in ctx_inv.sets if s.set_id == arguments.set_id), None
            )
            ctx_pattern = next(
                (
                    s
                    for s in ctx_inv.recurrence_patterns
                    if s.set_id == arguments.set_id
                ),
                None,
            )
            ctx_known = ctx_local or ctx_pattern
            if ctx_known is not None and ctx_known.segments == ctx_corr:
                reading = ctx_reading
                inventory = ctx_inv
                reading_node_ids = ctx_child_ids
                local = ctx_local
                known = ctx_known
                matched_corr = ctx_corr
        if known is None or known.segments != matched_corr:
            raise ToolInputError(
                'polarize set_id is stale or disagrees with correspondence',
                code='unknown-correspondence-set',
            )
        kind = 'local' if local else 'recurrence'
        selected_sets = set(known.member_set_ids or (known.set_id,))
    bindings = {b.column_id: b for b in column_bindings(reading, reading_node_ids)}
    ids = set()
    concepts = set()
    for alignment in reading.alignments:
        if arguments.concept_ids and alignment.concept_id not in arguments.concept_ids:
            continue
        by_node = {m.variety_id: (m,) for m in alignment.members}
        for index, col in enumerate(alignment.evidence_columns):
            if selected_sets is not None and bindings[col.column_id].set_id not in selected_sets:
                continue
            if matching_column(by_node, index, arguments.child_ids, arguments.correspondence, arguments.position):
                ids.add(col.column_id)
                concepts.add(alignment.concept_id)
    absences = {}
    witnesses, _ = local_witnesses(context, reading, outside,
        segmentation_overlay_id=arguments.segmentation_overlay_id, column_ids=ids, absence_observations=absences)
    reports = []
    for item in outside:
        local = [w for w in witnesses if w.node_id == item.node_id]
        segments = sorted({w.segment for w in local})
        missing = [(key, value) for key, value in absences.items() if value[1] == item.node_id]
        reports.append(PolarizeNodeReport(node_id=item.node_id, relation=item.relation, kind=item.kind,
            is_attestation=item.kind is EvidenceKind.OBSERVED, descendant_leaf_ids=item.descendant_leaf_ids,
            columns_covered=len({w.evidence_column_id for w in local} | {key[0] for key, _ in missing}), observations=tuple(
                PolarizeSegmentObservation(segment=t, count=sum(w.segment == t for w in local),
                    example_concept_ids=tuple(sorted({w.concept_id for w in local if w.segment == t}))[:MAX_CORRESPONDENCE_EXAMPLES]) for t in segments) + ((PolarizeSegmentObservation(segment=None, count=len(missing),
                    example_concept_ids=tuple(sorted({value[0] for _, value in missing}))[:MAX_CORRESPONDENCE_EXAMPLES]),) if missing else ())))
    nodes = tuple(reports)
    candidates = tuple(PolarizeCandidateSummary(segment=t,
        observed_node_ids=tuple(n.node_id for n in nodes if n.kind is EvidenceKind.OBSERVED and any(o.segment == t for o in n.observations)),
        reconstructed_node_ids=tuple(n.node_id for n in nodes if n.kind is EvidenceKind.RECONSTRUCTED and any(o.segment == t for o in n.observations)))
        for t in dict.fromkeys(t for t in arguments.correspondence if t is not None))
    return PolarizeResult(reading=kind, set_id=arguments.set_id, witnesses=witnesses[:24], witness_count=len(witnesses), witnesses_truncated=len(witnesses)>24,
        child_ids=arguments.child_ids, correspondence=arguments.correspondence, columns_matched=len(ids),
        matched_concept_count=len(concepts), matched_concept_ids=tuple(sorted(concepts))[:MAX_POLARIZE_EXAMPLE_CONCEPTS],
        nodes=nodes, candidates=candidates, segmentation_overlay_id=arguments.segmentation_overlay_id,
        note=_note(len(ids), arguments.child_ids, outside))
