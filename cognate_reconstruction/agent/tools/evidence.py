"""Read-only concept, form, and tree-evidence discovery tools."""

from __future__ import annotations

from collections import defaultdict
import unicodedata

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.schemas import (
    AvailableNodeSummary,
    ConceptListing,
    EvidenceScope,
    FormSearchHit,
    ListAvailableNodesArgs,
    ListAvailableNodesResult,
    ListConceptsArgs,
    ListConceptsResult,
    MAX_ALIGNMENT_CONCEPTS,
    SearchFormsArgs,
    SearchFormsResult,
    SegmentPosition,
)
from cognate_reconstruction.agent.tools.errors import ToolInputError
from cognate_reconstruction.alignment.units import matches_cognate_set_filter
from cognate_reconstruction.phonology.features import reattach_standalone_stress_tokens
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    WorkbenchModel,
)
from cognate_reconstruction.schemas.lexicon import ConceptMetadata
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
    NodeEvidence,
)


def _concept_catalog(context: AgentContext) -> dict[str, ConceptMetadata]:
    return {concept.concept_id: concept for concept in context.concepts}


def _fallback_concept(concept_id: str) -> ConceptMetadata:
    return ConceptMetadata(concept_id=concept_id, gloss=concept_id)


def _concept_text(concept: ConceptMetadata) -> str:
    return " ".join(
        item
        for item in (
            concept.concept_id,
            concept.gloss,
            concept.concepticon_id,
            concept.semantic_field,
            *concept.aliases,
        )
        if item is not None
    ).casefold()


def selected_evidence(
    context: AgentContext,
    scope: EvidenceScope,
    node_ids: tuple[str, ...],
    *,
    segmentation_overlay_id: str | None = None,
) -> tuple[NodeEvidence, ...]:
    """Resolve one scope-and-node selection, rejecting nodes it cannot see.

    Shared by every tool that takes an `EvidenceScope`, so that "active
    children" and "available tree" mean exactly one thing across the tool
    surface and an out-of-scope node is refused the same way everywhere.
    """
    if segmentation_overlay_id is not None:
        # Validate unknown-overlay upfront even if only non-child nodes are queried.
        context.forms_for_overlay(segmentation_overlay_id)
    selected_ids = set(node_ids)
    evidence_by_id = {item.node_id: item for item in context.evidence}
    if scope is EvidenceScope.AVAILABLE_TREE:
        items = tuple(
            item.model_copy(
                update={
                    "lexicon": context.lexicon(
                        item.node_id, segmentation_overlay_id
                    )
                }
            )
            if item.node_id in context.child_ids
            else item
            for item in context.evidence
        )
    else:
        items = tuple(
            NodeEvidence(
                node_id=lexicon.variety_id,
                kind=(
                    evidence_by_id[lexicon.variety_id].kind
                    if lexicon.variety_id in evidence_by_id
                    else EvidenceKind.RECONSTRUCTED
                ),
                relation=EvidenceRelation.ACTIVE_CHILD,
                lexicon=context.lexicon(
                    lexicon.variety_id, segmentation_overlay_id
                ),
                descendant_leaf_ids=(
                    evidence_by_id[lexicon.variety_id].descendant_leaf_ids
                    if lexicon.variety_id in evidence_by_id
                    else ()
                ),
            )
            for lexicon in context.child_lexicons
        )
    if selected_ids:
        unknown = selected_ids - {item.node_id for item in items}
        if unknown:
            raise ToolInputError(
                f"nodes are unavailable in the selected scope: {sorted(unknown)}",
                code="unknown-node",
            )
        items = tuple(item for item in items if item.node_id in selected_ids)
    return items


def list_concepts(
    raw_arguments: WorkbenchModel,
    context: AgentContext,
    call_id: str,  # noqa: ARG001
) -> ListConceptsResult:
    arguments = ListConceptsArgs.model_validate(raw_arguments)
    evidence = selected_evidence(context, arguments.scope, arguments.node_ids)
    catalog = _concept_catalog(context)
    occurrences: dict[str, list[str]] = defaultdict(list)
    for item in evidence:
        for form in item.lexicon.forms:
            occurrences[form.concept_id].append(item.node_id)
    query = arguments.query.casefold() if arguments.query else None
    listings = []
    for concept_id, node_ids in sorted(occurrences.items()):
        concept = catalog.get(concept_id, _fallback_concept(concept_id))
        if query and query not in _concept_text(concept):
            continue
        listings.append(
            ConceptListing(
                concept=concept,
                form_count=len(node_ids),
                node_ids=tuple(sorted(set(node_ids))),
            )
        )
    page = listings[arguments.offset : arguments.offset + arguments.limit]
    next_offset = arguments.offset + len(page)
    return ListConceptsResult(
        concepts=tuple(page),
        next_offset=next_offset if next_offset < len(listings) else None,
    )


def _nfd_clusters(text: str) -> list[tuple[str, list[str]]]:
    """Split an NFD string into (base_char, combining_marks) clusters.

    Leading standalone combining marks (e.g. a bare diacritic query like '\\u0331')
    get base_char='' so they match any cluster carrying those marks.
    """
    clusters: list[tuple[str, list[str]]] = []
    for ch in text:
        if unicodedata.combining(ch) > 0:
            if not clusters:
                clusters.append(("", [ch]))
            else:
                clusters[-1][1].append(ch)
        else:
            clusters.append((ch, []))
    return clusters


def _cluster_matches(
    q_cluster: tuple[str, list[str]],
    f_cluster: tuple[str, list[str]],
) -> bool:
    q_base, q_marks = q_cluster
    f_base, f_marks = f_cluster
    if q_base and q_base != f_base:
        return False
    if not q_marks:
        return True
    return all(f_marks.count(mark) >= q_marks.count(mark) for mark in set(q_marks))


def _token_matches(
    query_token: str,
    form_token: str,
    *,
    token_match: str,
) -> bool:
    if query_token == "*":
        return True
    if token_match == "contains":
        q_nfd = unicodedata.normalize("NFD", query_token)
        f_nfd = unicodedata.normalize("NFD", form_token)
        if q_nfd in f_nfd:
            return True
        if any(unicodedata.combining(ch) > 0 for ch in q_nfd):
            q_clusters = _nfd_clusters(q_nfd)
            f_clusters = _nfd_clusters(f_nfd)
            width = len(q_clusters)
            if width <= len(f_clusters):
                return any(
                    all(
                        _cluster_matches(qc, fc)
                        for qc, fc in zip(
                            q_clusters,
                            f_clusters[idx : idx + width],
                            strict=True,
                        )
                    )
                    for idx in range(len(f_clusters) - width + 1)
                )
        return False
    return unicodedata.normalize("NFC", query_token) == unicodedata.normalize(
        "NFC", form_token
    )


def _window_matches(
    window: tuple[str, ...],
    pattern: tuple[str, ...],
    *,
    token_match: str,
) -> bool:
    return len(window) == len(pattern) and all(
        _token_matches(q_tok, f_tok, token_match=token_match)
        for q_tok, f_tok in zip(pattern, window, strict=True)
    )


def _segments_match(
    sequence: tuple[str, ...],
    pattern: tuple[str, ...],
    position: SegmentPosition,
    *,
    token_match: str = "exact",
) -> bool:
    if not pattern:
        return True
    width = len(pattern)
    if len(sequence) < width:
        return False
    if position is SegmentPosition.INITIAL:
        return _window_matches(sequence[:width], pattern, token_match=token_match)
    if position is SegmentPosition.FINAL:
        return _window_matches(sequence[-width:], pattern, token_match=token_match)
    if position is SegmentPosition.EXACT:
        return _window_matches(sequence, pattern, token_match=token_match)
    return any(
        _window_matches(
            sequence[index : index + width], pattern, token_match=token_match
        )
        for index in range(len(sequence) - width + 1)
    )


def _resolve_search_scope(
    context: AgentContext,
    scope: EvidenceScope | None,
    node_ids: tuple[str, ...],
) -> EvidenceScope:
    if scope is not None:
        return scope
    if node_ids:
        active_ids = set(context.child_ids)
        available_ids = {item.node_id for item in context.evidence}
        non_active_available = available_ids - active_ids
        if active_ids <= available_ids and any(
            node_id in non_active_available for node_id in node_ids
        ):
            return EvidenceScope.AVAILABLE_TREE
    return EvidenceScope.ACTIVE_CHILDREN


def _resolve_include_boundaries(
    segment_pattern: tuple[str, ...],
    include_boundaries: bool | None,
) -> bool:
    has_boundary = any(
        token in MORPHOLOGICAL_BOUNDARY_TOKENS for token in segment_pattern
    )
    if include_boundaries is False and has_boundary:
        boundary_list = sorted(
            {tok for tok in segment_pattern if tok in MORPHOLOGICAL_BOUNDARY_TOKENS}
        )
        raise ToolInputError(
            f"segment_pattern containing boundary token(s) {boundary_list} "
            "cannot match when include_boundaries=false",
            code="invalid-form-search",
            remediation=(
                "Omit include_boundaries (auto-enables for '+'/'-' patterns) "
                "or set include_boundaries=true."
            ),
        )
    if include_boundaries is None:
        return has_boundary
    return include_boundaries


def search_forms(
    raw_arguments: WorkbenchModel,
    context: AgentContext,
    call_id: str,  # noqa: ARG001
) -> SearchFormsResult:
    arguments = SearchFormsArgs.model_validate(raw_arguments)
    if arguments.segment_pattern and all(
        token == "*" for token in arguments.segment_pattern
    ):
        raise ToolInputError(
            "segment_pattern cannot consist exclusively of '*' wildcard tokens",
            code="invalid-form-search",
            remediation=(
                "Omit segment_pattern for an unfiltered browse, or include at "
                "least one concrete segment or diacritic token alongside '*'."
            ),
        )
    if "#" in arguments.segment_pattern:
        raise ToolInputError(
            "word-edge marker '#' is not a segment token in lexical forms",
            code="invalid-form-search",
            remediation=(
                "Remove '#' from segment_pattern and use position='initial' "
                "(prefix), position='final' (suffix), or position='exact' "
                "(whole form) instead."
            ),
        )
    norm_segment_pattern = reattach_standalone_stress_tokens(arguments.segment_pattern)
    effective_include_boundaries = _resolve_include_boundaries(
        norm_segment_pattern, arguments.include_boundaries
    )
    effective_scope = _resolve_search_scope(
        context, arguments.scope, arguments.node_ids
    )
    evidence = selected_evidence(
        context,
        effective_scope,
        arguments.node_ids,
        segmentation_overlay_id=arguments.segmentation_overlay_id,
    )
    catalog = _concept_catalog(context)
    selected_concepts = set(arguments.concept_ids)
    selected_cognates = set(arguments.cognate_set_ids)
    query = arguments.concept_query.casefold() if arguments.concept_query else None
    hits = []
    counts_by_node: dict[str, int] = defaultdict(int)
    for item in evidence:
        for form in item.lexicon.forms:
            concept = catalog.get(form.concept_id, _fallback_concept(form.concept_id))
            if selected_concepts and form.concept_id not in selected_concepts:
                continue
            if query and query not in _concept_text(concept):
                continue
            if selected_cognates and not matches_cognate_set_filter(
                form, selected_cognates
            ):
                continue
            sequence = (
                form.segments
                if effective_include_boundaries
                else form.phonetic_segments
            )
            if not _segments_match(
                sequence,
                norm_segment_pattern,
                arguments.position,
                token_match=arguments.token_match,
            ):
                continue
            counts_by_node[item.node_id] += 1
            hits.append(
                FormSearchHit(
                    node_id=item.node_id,
                    evidence_kind=item.kind,
                    relation=item.relation,
                    concept=concept,
                    form=form,
                )
            )
    hits.sort(key=lambda hit: (hit.concept.concept_id, hit.node_id, hit.form.form_id))
    all_matched_concepts = sorted({hit.concept.concept_id for hit in hits})
    match_counts_by_node = {
        item.node_id: counts_by_node[item.node_id]
        for item in evidence
        if counts_by_node[item.node_id] > 0
    }
    page = hits[arguments.offset : arguments.offset + arguments.limit]
    next_offset = arguments.offset + len(page)
    return SearchFormsResult(
        hits=tuple(page),
        next_offset=next_offset if next_offset < len(hits) else None,
        total_match_count=len(hits),
        match_counts_by_node=match_counts_by_node,
        matched_concept_ids=tuple(all_matched_concepts[:MAX_ALIGNMENT_CONCEPTS]),
        matched_concept_ids_truncated=len(all_matched_concepts) > MAX_ALIGNMENT_CONCEPTS,
        segmentation_overlay_id=arguments.segmentation_overlay_id,
    )


def list_available_nodes(
    raw_arguments: WorkbenchModel,
    context: AgentContext,
    call_id: str,  # noqa: ARG001
) -> ListAvailableNodesResult:
    arguments = ListAvailableNodesArgs.model_validate(raw_arguments)
    kinds = set(arguments.kinds)
    relations = set(arguments.relations)
    with_hypothesis = {
        prior.node_id for prior in context.prior_reconstructions
    } | {
        prior.node_id for prior in context.prior_inventories
    }
    nodes = tuple(
        AvailableNodeSummary(
            node_id=item.node_id,
            kind=item.kind,
            relation=item.relation,
            descendant_leaf_ids=item.descendant_leaf_ids,
            form_count=len(item.lexicon.forms),
            concept_count=len({form.concept_id for form in item.lexicon.forms}),
            has_committed_hypothesis=item.node_id in with_hypothesis,
        )
        for item in context.evidence
        if (not kinds or item.kind in kinds)
        and (not relations or item.relation in relations)
    )
    return ListAvailableNodesResult(nodes=nodes)
