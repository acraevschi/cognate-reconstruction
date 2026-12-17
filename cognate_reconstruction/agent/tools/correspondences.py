"""Adapter exposing the correspondence-set inventory to the agent.

`get_alignments` answers "how do these few words line up?". This answers "which
segment correspondences recur across the whole evidence set, and how often?",
which is the question the comparative method actually starts from and the one no
batch of alignments can answer.
"""

from __future__ import annotations

from collections.abc import Mapping

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.schemas import (
    DEFAULT_MIN_CORRESPONDENCE_SUPPORT,
    MAX_INLINE_PATTERN_MEMBER_SET_IDS,
    MAX_SPLIT_COGNATE_CONCEPTS,
    ChildSegmentInventory,
    ColumnPosition,
    DisjointUnitComponent,
    EvidenceScope,
    OutgroupReflex,
    SetOutgroupProfile,
    SplitCognateConceptSummary,
    SummarizeCorrespondencesArgs,
    SummarizeCorrespondencesResult,
    SurveyCorrespondenceSet,
)
from cognate_reconstruction.agent.tools.errors import ToolInputError
# The same definitions polarize uses, imported rather than reimplemented: a
# survey that disagreed with polarize about which columns show a correspondence
# would put two different answers to one question in front of the model.
from cognate_reconstruction.agent.tools.polarize import (
    matching_column,
    outside_nodes,
    restrict,
)
from cognate_reconstruction.agent.tools.evidence import selected_evidence
from cognate_reconstruction.agent.tools.inventory_evidence import (
    apply_alignment_overrides,
    reindex_alignment_overrides,
)
from cognate_reconstruction.alignment.correspondence_sets import (
    build_correspondence_sets,
    complementary_candidates,
    context_association_pairs,
    one_reading_per_node,
)
from cognate_reconstruction.schemas.alignment import (
    GAP_SEGMENT_TOKENS,
    ContextAssociationQuery,
    CorrespondenceDetail,
    CorrespondenceSet,
)
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    WorkbenchModel,
)
from cognate_reconstruction.schemas.traversal import EvidenceRelation
from cognate_reconstruction.alignment.units import (
    describe_split_cognate_concepts,
    evidence_map,
    filter_lexicon_by_beam_top_k,
)


def _is_singleton_boundary(item: CorrespondenceSet) -> bool:
    non_null = [seg for seg in item.segments if seg is not None]
    return len(non_null) == 1 and non_null[0] in MORPHOLOGICAL_BOUNDARY_TOKENS


def _matches_segment(
    item: CorrespondenceSet,
    node_ids: tuple[str, ...],
    segment: str | None,
    segment_node_id: str | None,
) -> bool:
    if segment is None:
        return True
    wanted = None if segment in GAP_SEGMENT_TOKENS else segment
    if segment_node_id is not None:
        return item.segments[node_ids.index(segment_node_id)] == wanted
    return any(candidate == wanted for candidate in item.segments)


def _outgroup_profiles(
    context,
    page,
    node_ids,
    *,
    segmentation_overlay_id,
    respect_cognate_sets,
    selected_concepts,
    local_reading=None,
    reading_kind="local",
    work_summary=None,
    include_witnesses: bool = True,
):
    """What every node outside the active children shows in each set's columns.

    This is `polarize`'s answer, computed once for the survey rather than once
    per call. The reason it is worth computing that way is measured:
    `tools/outgroup_coverage.py` reports that across the banked sweeps a node
    calls `polarize` and commits many times more sets than it polarizes — 11%
    coverage on Gemma's Polynesian sweep, 24.8% on Qwen's. Every node reached
    for out-group evidence; almost no committed set had any.

    One alignment over the children *and* the outside nodes, then one scan per
    returned set. Cost is bounded by the page rather than by the inventory, the
    same way `complementary_candidates` is bounded.

    Returns `(profiles, note)`. The note is not decoration: at the root nothing
    lies outside the node, so every available node is a descendant and none can
    polarize anything, and a reader who does not know that will read an empty
    profile as missing data.
    """
    outside = tuple(item for item in outside_nodes(context, ()) if item.node_id not in node_ids)
    if not outside:
        return (), (
            "No node outside the active children is available, so nothing here "
            "can polarize these correspondences."
        )
    relation_by_node = {item.node_id: item.relation for item in outside}
    if local_reading is not None:
        from cognate_reconstruction.agent.tools.inventory_evidence import column_bindings
        from cognate_reconstruction.agent.tools.local_witnesses import local_witnesses
        bindings = {b.column_id: b.set_id for b in column_bindings(local_reading, node_ids)}
        profiles = []
        wanted = {s.set_id: set(s.member_set_ids or (s.set_id,)) for s in page if len(set(s.segments)) > 1}
        ids = {cid for cid, sid in bindings.items() if any(sid in selected for selected in wanted.values())}
        try:
            witnesses, _work = local_witnesses(context, local_reading, outside,
                segmentation_overlay_id=segmentation_overlay_id, column_ids=ids)
        except ValueError as error:
            return (), f"Local outgroup reading refused: {error}; no alternative was silently selected."
        if work_summary is not None:
            work_summary.update(_work)
        for item in page:
            selected = wanted.get(item.set_id, set())
            local = tuple(w for w in witnesses if bindings[w.evidence_column_id] in selected)
            if not local:
                continue
            by_segment = {}
            for w in local:
                by_segment.setdefault(w.segment, []).append(w)
            reflex_rows = []
            for segment, rows in sorted(by_segment.items()):
                reflex_node_ids = tuple(sorted({w.node_id for w in rows}))
                reflex_rows.append(
                    OutgroupReflex(
                        segment=segment,
                        node_ids=reflex_node_ids,
                        columns=len(rows),
                        node_relations={
                            nid: relation_by_node[nid]
                            for nid in reflex_node_ids
                            if nid in relation_by_node
                        },
                    )
                )
            profiles.append(
                SetOutgroupProfile(
                    set_id=item.set_id,
                    reading=reading_kind,
                    scope_id=item.scope_id,
                    witnesses=local[:8] if include_witnesses else (),
                    witness_count=len(local),
                    witnesses_truncated=(
                        len(local) > 8 if include_witnesses else bool(local)
                    ),
                    reflexes=tuple(reflex_rows),
                )
            )
        return tuple(profiles), _outgroup_note(outside)
    lexicons = [
        restrict(
            context.evidence_lexicon(node_id, segmentation_overlay_id),
            selected_concepts,
        )
        for node_id in node_ids
    ]
    lexicons.extend(
        restrict(
            context.evidence_lexicon(item.node_id, segmentation_overlay_id),
            selected_concepts,
        )
        for item in outside
    )
    try:
        alignment_map = context.aligner.align_multiple(
            one_reading_per_node(lexicons),
            respect_cognate_sets=respect_cognate_sets,
            correspondence_detail=CorrespondenceDetail.SUMMARY,
        )
    except ValueError:
        # A survey that could align the children can still fail to align them
        # against the outside nodes. That costs the extra evidence and must not
        # cost the survey, which is the thing the caller asked for.
        return (), (
            "The nodes outside the active children could not be aligned with "
            "them, so no out-group reading is available for these sets."
        )

    outside_ids = tuple(item.node_id for item in outside)
    # Only sets whose children *disagree*. A set where every active child shows
    # the same segment has nothing to polarize: there is no competing value to
    # choose between, so an out-group reading of it is evidence about a question
    # nobody asked. This is the whole cost control — measured on Polynesian's
    # `tongic`, it takes the addition from 3.9x the result to a fraction of it —
    # and it is a property of the question rather than a truncation, so nothing
    # informative is dropped to hit a size.
    wanted = {
        item.set_id: item.segments
        for item in page
        if item.set_id and len(set(item.segments)) > 1
    }
    # {set_id: {segment: {node_id: columns}}}
    tally: dict[str, dict[str | None, dict[str, int]]] = {
        set_id: {} for set_id in wanted
    }
    if not wanted:
        return (), _outgroup_note(outside)

    for alignment in alignment_map.alignments:
        members_by_node: dict[str, tuple] = {}
        for member in alignment.members:
            members_by_node[member.variety_id] = (
                *members_by_node.get(member.variety_id, ()),
                member,
            )
        width = len(alignment.members[0].aligned_segments)
        for column in range(width):
            for set_id, segments in wanted.items():
                if not matching_column(
                    members_by_node,
                    column,
                    tuple(node_ids),
                    segments,
                    ColumnPosition.ANY,
                ):
                    continue
                for node_id in outside_ids:
                    for member in members_by_node.get(node_id, ()):
                        segment = member.aligned_segments[column]
                        if segment is None:
                            # A gap outside the group is the node showing
                            # nothing, and absence is not evidence: it is
                            # equally consistent with independent loss. Only
                            # presence is reported, exactly as `polarize`
                            # summarises only presence in its candidates, and
                            # `tools/outgroup_probe.py` measured that scoring
                            # absence lands *below* alphabetical tie-breaking.
                            # It is also the single widest row when it is kept,
                            # since a gap is usually shown by every node at once.
                            continue
                        by_node = tally[set_id].setdefault(segment, {})
                        by_node[node_id] = by_node.get(node_id, 0) + 1

    # Grouped by segment rather than by node. The question is "which values
    # exist outside this group, and who attests each", and a row per (node,
    # segment) pair repeats the node IDs — the widest single cost here, since a
    # Polynesian variety ID is over thirty characters.
    profiles = []
    for set_id in tally:
        if not tally[set_id]:
            continue
        reflex_rows = []
        for segment, by_node in sorted(
            tally[set_id].items(),
            # A gap sorts as "" rather than None: None is not orderable
            # against a string.
            key=lambda item: (-sum(item[1].values()), item[0] or ""),
        ):
            reflex_node_ids = tuple(
                node_id
                for node_id, _ in sorted(
                    by_node.items(), key=lambda item: (-item[1], item[0])
                )
            )
            reflex_rows.append(
                OutgroupReflex(
                    segment=segment,
                    node_ids=reflex_node_ids,
                    columns=sum(by_node.values()),
                    node_relations={
                        nid: relation_by_node[nid]
                        for nid in reflex_node_ids
                        if nid in relation_by_node
                    },
                )
            )
        profiles.append(
            SetOutgroupProfile(
                set_id=set_id,
                reflexes=tuple(reflex_rows),
            )
        )
    return tuple(profiles), _outgroup_note(outside)


def _outgroup_note(outside) -> str:
    """Say how many of the inspected nodes can actually polarize anything.

    Deliberately the same distinction `polarize._witnesses` draws, in the same
    words, because it is the one a reader gets wrong: only an out-group lies
    outside this node's subtree, so only an out-group can show that a segment
    predates the split. A descendant shows what these children became.
    """
    outgroups = sum(
        item.relation is EvidenceRelation.OUTGROUP for item in outside
    )
    descendants = len(outside) - outgroups
    if not outgroups:
        return (
            f"{descendants} node(s) outside the active children were read and "
            "every one is a descendant of this node, so none can polarize "
            "these correspondences: a descendant lies inside the subtree and "
            "shows what these children became. This node has no out-group, "
            "which at the root is not a gap in the data - nothing lies outside "
            "it."
        )
    if not descendants:
        return (
            f"{outgroups} out-group node(s) were read. A segment one of them "
            "shows was present before this node split; a node showing nothing "
            "is absent above, because absence is not evidence."
        )
    return (
        f"{outgroups} out-group node(s) were read, plus {descendants} "
        "descendant(s), which lie inside this node's subtree and polarize "
        "nothing."
    )


def summarize_correspondences(
    raw_arguments: WorkbenchModel | Mapping[str, object],
    context: AgentContext,
    call_id: str,  # noqa: ARG001 - uniform tool signature
) -> SummarizeCorrespondencesResult:
    if isinstance(raw_arguments, ContextAssociationQuery):
        raw_arguments = raw_arguments.model_dump()
    if isinstance(raw_arguments, SummarizeCorrespondencesArgs):
        arguments = type(raw_arguments).model_validate(raw_arguments)
    elif isinstance(raw_arguments, Mapping):
        normalized = dict(raw_arguments)
        if normalized.get("reading") == "legacy":
            normalized["reading"] = "recurrence"
            normalized["respect_cognate_sets"] = False
        arguments = SummarizeCorrespondencesArgs.model_validate(normalized)
    else:
        arguments = SummarizeCorrespondencesArgs.model_validate(raw_arguments)
    min_attested = arguments.min_attested_children
    exclude_singleton_boundaries = (
        arguments.exclude_singleton_boundaries
        and arguments.segment not in MORPHOLOGICAL_BOUNDARY_TOKENS
        and arguments.segment not in GAP_SEGMENT_TOKENS
    )
    evidence = selected_evidence(context, arguments.scope, arguments.node_ids)
    # The requested order is the column order of every returned set, so an
    # explicit selection keeps its own order rather than the tree's.
    node_ids = arguments.node_ids or tuple(item.node_id for item in evidence)
    if min_attested > len(node_ids):
        raise ToolInputError(
            f"min_attested_children={min_attested} exceeds selected node count ({len(node_ids)})",
            code="invalid-correspondence-filter",
            remediation=(
                f"Set min_attested_children between 1 and {len(node_ids)} "
                f"for compared nodes {list(node_ids)}."
            ),
        )
    if arguments.segment_node_id is not None and (
        arguments.segment_node_id not in node_ids
    ):
        raise ToolInputError(
            f"segment_node_id {arguments.segment_node_id!r} is not one of the "
            f"compared nodes: {sorted(node_ids)}",
            code="unknown-node",
        )

    selected_concepts = set(arguments.concept_ids)
    lexicons = []
    for node_id in node_ids:
        lexicon = context.evidence_lexicon(node_id, arguments.segmentation_overlay_id)
        if selected_concepts:
            lexicon = lexicon.model_copy(
                update={
                    "forms": tuple(
                        form
                        for form in lexicon.forms
                        if form.concept_id in selected_concepts
                    )
                }
            )
        lexicons.append(lexicon)
    # As in get_alignments, the aligner is deterministic core and knows nothing
    # about tool codes, so a refused selection is coded at this boundary. No
    # anchors are passed: they are not columns of a correspondence set, and an
    # anchor that changed the support counts would make recurrence depend on
    # whether one happened to be supplied.
    work = None
    split_cognate_concepts: tuple[SplitCognateConceptSummary, ...] | None = None
    split_cognate_concept_count: int | None = None
    scoped_support_by_id: dict[str, int] = {}
    try:
        overrides = context.alignment_overrides(arguments.alignment_overlay_id)
        resolved_seg = context.resolve_overlay_id(arguments.segmentation_overlay_id)
        resolved_aln = context.resolve_alignment_overlay_id(arguments.alignment_overlay_id)
        if arguments.respect_cognate_sets:
            full = tuple(
                context.evidence_lexicon(node, arguments.segmentation_overlay_id)
                for node in node_ids
            )
            reindexed_overrides = reindex_alignment_overrides(
                overrides, context.child_ids, node_ids
            )
            full_alignment_map, work = evidence_map(
                full,
                context.aligner,
                unit_orders=arguments.unit_orders,
                overrides=reindexed_overrides,
                overlay_ids=(
                    resolved_seg,
                    resolved_aln,
                ),
                cache=context.unit_alignment_cache,
                survey_child_beam_top_k=context.survey_child_beam_top_k,
                canonical_child_ids=context.child_ids,
            )
            if selected_concepts:
                full_inventory = build_correspondence_sets(
                    full_alignment_map,
                    node_ids=node_ids,
                    segmentation_overlay_id=resolved_seg,
                    alignment_overlay_id=resolved_aln,
                )
                alignment_map = full_alignment_map.model_copy(
                    update={
                        "alignments": tuple(
                            a
                            for a in full_alignment_map.alignments
                            if a.concept_id in selected_concepts
                        )
                    }
                )
                # Decouple PrivateAttr cache dicts from full_alignment_map while
                # preserving full-node canonical U*/P* IDs for the concept subset.
                object.__setattr__(
                    alignment_map,
                    "_canonical_unit_set_ids",
                    dict(full_alignment_map._canonical_unit_set_ids),
                )
                object.__setattr__(
                    alignment_map,
                    "_canonical_pattern_ids",
                    dict(full_alignment_map._canonical_pattern_ids),
                )
                scoped_inventory = build_correspondence_sets(
                    alignment_map,
                    node_ids=node_ids,
                    segmentation_overlay_id=resolved_seg,
                    alignment_overlay_id=resolved_aln,
                )
                full_sets_by_id = {s.set_id: s for s in full_inventory.sets}
                full_patterns_by_id = {
                    p.set_id: p for p in full_inventory.recurrence_patterns
                }

                def _restore_full_node_counts(
                    items: tuple[CorrespondenceSet, ...],
                    full_by_id: dict[str, CorrespondenceSet],
                ) -> tuple[CorrespondenceSet, ...]:
                    restored: list[CorrespondenceSet] = []
                    for item in items:
                        scoped_support_by_id[item.set_id] = item.support
                        full_item = full_by_id.get(item.set_id)
                        if full_item is None:
                            restored.append(item)
                        else:
                            restored.append(
                                full_item.model_copy(
                                    update={
                                        "example_concept_ids": item.example_concept_ids,
                                        "example_column_ids": item.example_column_ids,
                                    }
                                )
                            )
                    return tuple(restored)

                inventory = scoped_inventory.model_copy(
                    update={
                        "sets": _restore_full_node_counts(
                            scoped_inventory.sets, full_sets_by_id
                        ),
                        "recurrence_patterns": _restore_full_node_counts(
                            scoped_inventory.recurrence_patterns, full_patterns_by_id
                        ),
                    }
                )
            else:
                alignment_map = full_alignment_map
                inventory = build_correspondence_sets(
                    alignment_map,
                    node_ids=node_ids,
                    segmentation_overlay_id=resolved_seg,
                    alignment_overlay_id=resolved_aln,
                )
            split_infos, split_total = describe_split_cognate_concepts(
                full,
                node_ids,
                concept_ids=selected_concepts or None,
                max_concepts=MAX_SPLIT_COGNATE_CONCEPTS,
                survey_child_beam_top_k=context.survey_child_beam_top_k,
            )
            if split_total > 0:
                split_cognate_concepts = tuple(
                    SplitCognateConceptSummary(
                        concept_id=item.concept_id,
                        component_count=item.component_count,
                        components=tuple(
                            DisjointUnitComponent(
                                unit_ids=comp.unit_ids,
                                cognate_set_ids=comp.cognate_set_ids,
                                node_ids=comp.node_ids,
                                form_count=comp.form_count,
                            )
                            for comp in item.components
                        ),
                    )
                    for item in split_infos
                )
                split_cognate_concept_count = split_total
        else:
            alignment_map = context.aligner.align_multiple(
                one_reading_per_node(lexicons), respect_cognate_sets=False,
                correspondence_detail=CorrespondenceDetail.SUMMARY)
            alignment_map = apply_alignment_overrides(
                alignment_map, overrides, context.child_ids
            )
            inventory = build_correspondence_sets(
                alignment_map,
                node_ids=node_ids,
                segmentation_overlay_id=resolved_seg,
                alignment_overlay_id=resolved_aln,
            )
    except ToolInputError:
        raise
    except ValueError as error:
        raise ToolInputError(str(error), code="alignment-failed") from error

    rows = (
        inventory.recurrence_patterns
        if arguments.reading == "recurrence" and alignment_map.evidence_revision
        else inventory.sets
    )
    if arguments.pattern_id is not None:
        direct_row = next(
            (item for item in inventory.recurrence_patterns if item.set_id == arguments.pattern_id),
            None,
        ) or next(
            (item for item in inventory.sets if item.set_id == arguments.pattern_id),
            None,
        )
        if direct_row is None:
            raise ToolInputError(
                f"unknown pattern_id {arguments.pattern_id!r} under the current overlays and scope",
                code="unknown-correspondence-set",
                remediation=(
                    "Re-run summarize_correspondences without pattern_id to list "
                    "active P* recurrence patterns under these exact overlays and unit_orders."
                ),
            )
        filtered = (direct_row,)
        matched = (direct_row,)
    else:
        filtered = tuple(
            item
            for item in rows
            if _matches_segment(
                item, node_ids, arguments.segment, arguments.segment_node_id
            )
            and sum(1 for seg in item.segments if seg is not None) >= min_attested
            and not (exclude_singleton_boundaries and _is_singleton_boundary(item))
        )
        matched = tuple(item for item in filtered if item.support >= arguments.min_support)
    page = matched[arguments.offset : arguments.offset + arguments.limit]
    next_offset = arguments.offset + len(page)
    # Computed over the page, not over the whole inventory: the pairs a reader
    # can act on are the ones whose set IDs are in front of them.
    candidates, candidate_count = complementary_candidates(
        alignment_map, page, node_ids=node_ids
    )
    assoc_pairs = None
    assoc_pair_count = None
    active_phoneme_class_defs = (
        context.active_phoneme_class_registry().definitions
        if context.phoneme_class_mode in ("file", "model")
        else ()
    )
    if arguments.offset == 0 and "context_association" in context.report_extensions:
        assoc_source = (
            filtered
            if arguments.reading == "local" and alignment_map.evidence_revision
            else matched
        )
        assoc_pairs, assoc_pair_count = context_association_pairs(
            alignment_map,
            assoc_source,
            node_ids=node_ids,
            recurrence_sets=inventory.recurrence_patterns,
            min_support=arguments.min_support,
            segmentation_overlay_id=resolved_seg,
            alignment_overlay_id=resolved_aln,
            query_min_support=(
                arguments.min_support
                if arguments.min_support != DEFAULT_MIN_CORRESPONDENCE_SUPPORT
                else None
            ),
            query_node_ids=(
                node_ids
                if arguments.node_ids or arguments.scope is not EvidenceScope.ACTIVE_CHILDREN
                else None
            ),
            context_test_mode=arguments.context_test_mode,
            context_classes=arguments.context_classes,
            active_phoneme_classes=active_phoneme_class_defs,
        )
    profiles: tuple = ()
    note = ""
    outgroup_work = {}
    if arguments.include_outgroup:
        profiles, note = _outgroup_profiles(
            context,
            page,
            node_ids,
            segmentation_overlay_id=arguments.segmentation_overlay_id,
            respect_cognate_sets=arguments.respect_cognate_sets,
            selected_concepts=selected_concepts,
            local_reading=alignment_map if alignment_map.evidence_revision else None,
            reading_kind=arguments.reading,
            work_summary=outgroup_work,
            include_witnesses=False,
        )
    expand_members = (
        arguments.include_member_set_ids
        if "include_member_set_ids" in arguments.model_fields_set
        else arguments.pattern_id is not None
    )
    survey_page_rows: list[SurveyCorrespondenceSet] = []
    for item in page:
        base_data = {
            field_name: getattr(item, field_name)
            for field_name in CorrespondenceSet.model_fields
        }
        full_members = item.member_set_ids
        if full_members:
            member_set_count: int | None = len(full_members)
            if not expand_members and len(full_members) > MAX_INLINE_PATTERN_MEMBER_SET_IDS:
                base_data["member_set_ids"] = full_members[:MAX_INLINE_PATTERN_MEMBER_SET_IDS]
                truncated_members = True
            else:
                truncated_members = False
        else:
            member_set_count = None
            truncated_members = False
        survey_page_rows.append(
            SurveyCorrespondenceSet(
                **base_data,
                scoped_support=scoped_support_by_id.get(item.set_id),
                member_set_count=member_set_count,
                member_set_ids_truncated=truncated_members,
            )
        )
    survey_page = tuple(survey_page_rows)
    suppressed = len(filtered) - len(matched)
    filter_note: str | None = None
    if len(matched) == 0 and suppressed > 0:
        has_multi_daughter = any(
            sum(1 for seg in item.segments if seg is not None) >= 2
            for item in filtered
        )
        if arguments.min_attested_children < 2 and has_multi_daughter:
            min_support_hint = (
                "min_support=1 (add min_attested_children=2 to skip 1-daughter "
                "boundary/compound slices)"
            )
        else:
            min_support_hint = "min_support=1"
        recurrence_hint = (
            ", or use reading='recurrence', which pools exact local "
            "U* etymon scopes into recurring P* patterns"
            if arguments.reading == "local"
            and alignment_map.evidence_revision is not None
            else ""
        )
        filter_note = (
            f"All {suppressed} rows matching the filters have "
            f"support < min_support={arguments.min_support}: hidden by the support "
            f"threshold, not absent from the data. Re-call with {min_support_hint}"
            f"{recurrence_hint}."
        )
    attested_inventories: tuple[ChildSegmentInventory, ...] | None = None
    union_attested_segments: tuple[str, ...] | None = None
    if arguments.offset == 0:
        union_segments: set[str] = set()
        child_inventories: list[ChildSegmentInventory] = []
        for node_id, lexicon in zip(node_ids, lexicons, strict=True):
            capped_lexicon = filter_lexicon_by_beam_top_k(
                lexicon, context.survey_child_beam_top_k
            )
            child_segments = tuple(
                sorted(
                    {
                        segment
                        for form in capped_lexicon.forms
                        for segment in form.phonetic_segments
                        if segment
                    }
                )
            )
            union_segments.update(child_segments)
            child_inventories.append(
                ChildSegmentInventory(
                    node_id=node_id,
                    segments=child_segments,
                )
            )
        attested_inventories = tuple(child_inventories)
        union_attested_segments = tuple(sorted(union_segments))

    phoneme_class_mode = None
    active_phoneme_classes = None
    if arguments.offset == 0 and context.phoneme_class_mode in ("file", "model"):
        phoneme_class_mode = context.phoneme_class_mode
        if active_phoneme_class_defs:
            active_phoneme_classes = active_phoneme_class_defs

    return SummarizeCorrespondencesResult(
        evidence_revision=alignment_map.evidence_revision,
        work=work,
        node_ids=node_ids,
        outgroup_reflexes=profiles,
        outgroup_note=note,
        outgroup_work=outgroup_work or None,
        alignment_count=inventory.alignment_count,
        total_set_count=len(rows),
        local_set_count=len(inventory.sets),
        recurrence_pattern_count=len(inventory.recurrence_patterns),
        reading=arguments.reading if alignment_map.evidence_revision else "legacy",
        count_semantics="independent-etyma-v1" if alignment_map.evidence_revision else None,
        suppressed_below_min_support=suppressed,
        matched_set_count=len(matched),
        min_support=arguments.min_support,
        sets=survey_page,
        next_offset=next_offset if next_offset < len(matched) else None,
        segmentation_overlay_id=arguments.segmentation_overlay_id,
        alignment_overlay_id=arguments.alignment_overlay_id,
        complementary_candidates=candidates,
        complementary_candidate_count=candidate_count,
        context_association_pairs=assoc_pairs,
        context_association_pair_count=assoc_pair_count,
        filter_note=filter_note,
        split_cognate_concepts=split_cognate_concepts,
        split_cognate_concept_count=split_cognate_concept_count,
        attested_inventories=attested_inventories,
        union_attested_segments=union_attested_segments,
        phoneme_class_mode=phoneme_class_mode,
        active_phoneme_classes=active_phoneme_classes,
    )
