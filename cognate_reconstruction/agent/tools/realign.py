"""Re-lay the aligner's columns for concepts it got wrong.

Alignment is load-bearing under the per-set protocol in a way it is not under
branch cascades. A bad alignment used to cost the model a confusing evidence
view; under assembly it costs the model the answer, because the columns *are*
the reconstruction. Concept `1217` FATHER is the measured case: SCA aligns
`m a t u a` against `t a m a` into non-overlapping columns and no assembly over
those columns can reach `t a m a + n a`.

So the columns are correctable, under four constraints in increasing order of how
much they do.

1. **The rows must be the children's own forms.** Dropping the gaps from each row
   must reproduce that child's form under the current segmentation overlay, token
   for token — morphological boundaries included, since those are aligned
   material. Material may be moved between columns; it may not be invented,
   deleted, or reordered. The same discipline `segment_morphemes` imposes, one
   level up, and checkable arithmetic rather than judgement.
2. **An override is per concept, never a rule about the evidence.** There is no
   way to say "always align `ʔ` against a gap". Overrides are session-local,
   never cross a node boundary, never enter the checkpoint, and never persist
   into another run.
3. **A realignment must say which set it joins, and the claim is verified.** This
   is the constraint that does the real work, and the reason it is the right
   lever where a bare count is not: *forcing a convenient answer and repairing a
   misalignment look different to this check.* A genuine repair moves a column
   into an already-recurrent correspondence — that is what noticing a
   correspondence *is*. Fitting the alignment to a desired proto-form almost
   always produces a column pattern nothing else in the lexicon shows. So the
   check lets a model realign *toward* established evidence and makes realigning
   *away* from it expensive, which is the asymmetry the comparative method itself
   runs on.
4. **No cap. A soft advisory, and an instruction.** A hard budget was drafted and
   dropped, because how many repairs a node legitimately needs is a property of
   how well SCA handles that family's phonology, which no quantity the harness
   can see predicts — a fixed cap would be tight exactly where repairs are most
   needed. What stands in for it is constraint 3, which scales with the evidence
   rather than with a constant, plus the advisory this tool always returns and
   prominent counters in the diagnostics.

The residual risk is stated rather than engineered away: constraint 3 makes it
hard to fit an alignment to a preferred answer, and nothing makes it impossible.
One hand-aligned concept with a stated rationale is what a linguist does; forty
of them is a different object, and the advisory and the counters are what make
the difference legible to a reader.
"""

from __future__ import annotations

from collections.abc import Sequence

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.schemas import RealignArgs, RealignResult
from cognate_reconstruction.agent.tools.errors import ToolInputError
from cognate_reconstruction.agent.tools.inventory_evidence import node_inventory
from cognate_reconstruction.schemas.common import WorkbenchModel
from cognate_reconstruction.schemas.inventory import AlignmentOverride
from cognate_reconstruction.alignment.short_ids import format_analysis_id
from cognate_reconstruction.alignment.units import (
    expanded_lexicons,
    filter_lexicon_by_beam_top_k,
    source_analyses,
)
from cognate_reconstruction.schemas.evidence import digest
from cognate_reconstruction.traversal.beam import beam_to_lexicon, make_leaf_beam


def _canonical_child_forms(
    context: AgentContext,
    child_id: str,
    concept_id: str,
    segmentation_overlay_id: str | None,
) -> tuple[list, list]:
    """Return `(raw_forms, canonical_forms)` matching `evidence_map`'s post-merge analyses."""
    raw_lexicon = filter_lexicon_by_beam_top_k(
        context.lexicon(child_id, segmentation_overlay_id),
        context.survey_child_beam_top_k,
    )
    raw_forms = [form for form in raw_lexicon.forms if form.concept_id == concept_id]
    if not raw_forms:
        return [], []
    concept_lexicon = raw_lexicon.model_copy(update={"forms": tuple(raw_forms)})
    canonical_lexicon = expanded_lexicons(
        (
            beam_to_lexicon(
                make_leaf_beam(
                    concept_lexicon,
                    beam_width=max(
                        1,
                        sum(len(source_analyses(f)) for f in concept_lexicon.forms),
                    ),
                )
            ),
        )
    )[0]
    return raw_forms, list(canonical_lexicon.forms)


def _check_rows_are_the_childrens_forms(
    context: AgentContext,
    override: AlignmentOverride,
    segmentation_overlay_id: str | None,
) -> AlignmentOverride:
    """Constraint 1: gapless rows must reproduce each child's form exactly."""
    if len(override.rows) != len(context.child_ids):
        raise ToolInputError(
            f"the override for concept {override.concept_id!r} has "
            f"{len(override.rows)} rows; this node has "
            f"{len(context.child_ids)} active children",
            code="overlay-invalid-edit",
            remediation=(
                "Rows are positional against the active children, in this "
                "order: " + ", ".join(context.child_ids) + ". A child that does "
                "not attest the concept gets a row of nulls."
            ),
        )
    analysis_ids = []
    for child_index, (child_id, row) in enumerate(
        zip(context.child_ids, override.rows, strict=True)
    ):
        gapless = tuple(segment for segment in row if segment is not None)
        raw_forms, canonical_forms = _canonical_child_forms(
            context, child_id, override.concept_id, segmentation_overlay_id
        )
        # `form.segments`, boundaries included, because that is what the
        # aligner now sees and what the assembler compares an override
        # against. Against `phonetic_segments` an override on a
        # boundary-bearing concept could satisfy this check and then match no
        # candidate tuple in `ProtoInventoryAssembler._matching_override`,
        # which compares the gapless rows to the children's own beam segments.
        if override.unit_id is not None:
            attested = {
                tuple(form.segments[i] for i in piece.segment_indices)
                for form in canonical_forms
                if form.analysis is not None
                for piece in form.analysis.pieces
                if piece.unit_id == override.unit_id
            }
        else:
            if any(
                form.analysis is not None and len(form.analysis.pieces) > 1
                for form in canonical_forms
            ):
                raise ToolInputError(
                    "partial evidence requires an exact unit_id for realign",
                    code="overlay-invalid-edit",
                    remediation=(
                        "Use the unit_id printed in get_alignments or a full "
                        "assembly preview, and provide only that unit's tokens "
                        "in the rows."
                    ),
                )
            attested = {form.segments for form in canonical_forms}
        if not gapless:
            if attested:
                raise ToolInputError(
                    f"the override for concept {override.concept_id!r} gives "
                    f"{child_id!r} an all-gap row, but it attests "
                    f"{sorted(attested)}",
                    code="overlay-invalid-edit",
                    remediation=(
                        "An all-gap row deletes a child's whole form from the "
                        "alignment, which is not a realignment. Place the "
                        "child's segments in whichever columns you mean."
                    ),
                )
            analysis_ids.append(None)
            continue
        if gapless not in attested:
            raise ToolInputError(
                f"the override for concept {override.concept_id!r} gives "
                f"{child_id!r} the segments {list(gapless)}, which is not a "
                f"form it attests: {sorted(attested)}",
                code="overlay-invalid-edit",
                remediation=(
                    "Dropping the nulls from a row must reproduce that child's "
                    "own form, token for token. You may move material between "
                    "columns; you may not invent, delete, or reorder a segment. "
                    "Morphological boundaries are aligned material and belong "
                    "in a row, in the position the child's form puts them."
                ),
            )
        canonical_by_compat: dict[str, set[str]] = {}
        canon_by_legacy: dict[str, str] = {}
        matching: set[str] = set()
        for form in canonical_forms:
            if form.analysis is None:
                continue
            if any(
                (override.unit_id is None or piece.unit_id == override.unit_id)
                and tuple(form.segments[i] for i in piece.segment_indices) == gapless
                for piece in form.analysis.pieces
            ):
                canon_digest = digest(form.analysis.model_dump(mode="json"))
                canon_short = format_analysis_id(canon_digest)
                matching.add(canon_short)
                canon_by_legacy[canon_digest] = canon_short
                canonical_by_compat.setdefault(
                    form.analysis.compatibility_key(), set()
                ).add(canon_short)
        supplied = (
            override.analysis_ids[child_index]
            if override.analysis_ids
            else None
        )
        if supplied is not None:
            if supplied in matching:
                matching = {supplied}
            elif supplied in canon_by_legacy:
                matching = {canon_by_legacy[supplied]}
            else:
                # Also map raw pre-merge analysis ID/digest to its post-merge
                # canonical ID when unambiguous.
                raw_mapped: set[str] = set()
                for form in raw_forms:
                    for analysis in source_analyses(form):
                        raw_digest = digest(analysis.model_dump(mode="json"))
                        if supplied in (format_analysis_id(raw_digest), raw_digest):
                            raw_mapped.update(
                                canonical_by_compat.get(
                                    analysis.compatibility_key(), ()
                                )
                            )
                matching = raw_mapped
        if len(matching) != 1:
            raise ToolInputError(
                "realignment has ambiguous or stale candidate analysis",
                code="overlay-invalid-edit",
                remediation=(
                    "Supply analysis_ids in child order from get_alignments, "
                    "for the exact candidate analysis; equal tokens do not "
                    "select an analysis."
                ),
            )
        analysis_ids.append(next(iter(matching)))
    return override.model_copy(update={"analysis_ids": tuple(analysis_ids)})


def realign(
    raw_arguments: WorkbenchModel,
    context: AgentContext,
    call_id: str,  # noqa: ARG001 - uniform tool signature
) -> RealignResult:
    arguments = RealignArgs.model_validate(raw_arguments)
    concepts = [override.concept_id for override in arguments.overrides]
    units = [(override.concept_id, override.unit_id) for override in arguments.overrides]
    if len(units) != len(set(units)):
        raise ToolInputError(
            "a realign request may re-lay each concept only once",
            code="overlay-invalid-edit",
            remediation=(
                "Put every column of one concept into a single override. Two "
                "overrides for one concept cannot both be applied."
            ),
        )
    available = {form.concept_id for form in context.all_forms}
    unknown = sorted(set(concepts) - available)
    if unknown:
        raise ToolInputError(
            f"no form at this node carries concepts: {unknown}",
            code="empty-scope",
        )
    verified = tuple(_check_rows_are_the_childrens_forms(
        context, override, arguments.segmentation_overlay_id) for override in arguments.overrides)

    before, _map = node_inventory(
        context,
        segmentation_overlay_id=arguments.segmentation_overlay_id,
        alignment_overlay_id=arguments.base_alignment_overlay_id,
        unit_orders=arguments.unit_orders,
    )
    prior_overlay_ids = set(context.alignment_overlays)
    overlay_id = context.store_alignment_overlay(
        verified,
        base_overlay_id=arguments.base_alignment_overlay_id,
    )
    try:
        after, _map = node_inventory(
            context,
            segmentation_overlay_id=arguments.segmentation_overlay_id,
            alignment_overlay_id=overlay_id,
            unit_orders=arguments.unit_orders,
        )
        delta, source_delta = _verify_joins(
            arguments.overrides, before, after, context, overlay_id
        )
    except Exception:
        if overlay_id not in prior_overlay_ids:
            context.discard_alignment_overlay(overlay_id)
        raise

    invalidated = tuple(
        item.set_id
        for item in before.sets
        if item.set_id not in {other.set_id for other in after.sets}
    )
    overrides = context.alignment_overrides(overlay_id)
    node_concepts = len(available)
    return RealignResult(
        alignment_overlay_id=overlay_id,
        joined_set_support_delta=delta,
        joined_source_column_delta=source_delta,
        count_semantics="independent-etyma-v1",
        invalidated_set_ids=invalidated,
        override_concept_count=len(overrides),
        node_concept_count=node_concepts,
        new_set_override_count=sum(
            override.joins_set_id is None for override in overrides
        ),
        advisory=_advisory(len(overrides), node_concepts, len(invalidated)),
    )


def _verify_joins(
    overrides: Sequence[AlignmentOverride],
    before,
    after,
    context: AgentContext,
    overlay_id: str,
) -> tuple[dict[str, int], dict[str, int]]:
    """Constraint 3: a named set must actually gain support.

    Refused rather than reported, because this is the check that separates a
    repair from a fit. The overlay is discarded on refusal — an overlay a commit
    could cite while its own claim was refuted would be worse than no overlay.
    """
    before_rows = (*before.sets, *before.recurrence_patterns)
    after_rows = (*after.sets, *after.recurrence_patterns)
    support_before = {item.set_id: item.support for item in before_rows}
    support_after = {item.set_id: item.support for item in after_rows}
    old_sets = {item.set_id: item for item in before_rows}
    delta: dict[str, int] = {}
    source_delta: dict[str, int] = {}
    for override in overrides:
        named = override.joins_set_id
        if named is None:
            continue
        known = old_sets.get(named)
        equivalent = next((item for item in after_rows if known is not None
            and item.segments == known.segments and item.scope_id == known.scope_id), None)
        gained = (equivalent.support if equivalent else 0) - support_before.get(named, 0)
        delta[named] = gained
        source_gained = ((equivalent.source_column_count or equivalent.support) if equivalent else 0) - ((known.source_column_count or known.support) if known else 0)
        source_delta[named] = source_gained
        if source_gained > 0:
            continue
        # Rollback of newly stored overlays is handled by realign()'s except block
        # (which checks `overlay_id not in prior_overlay_ids` so pre-existing
        # deduplicated overlays are never deleted on a rejected duplicate call).
        after_support = (
            equivalent.support
            if equivalent is not None
            else support_after.get(named, 0)
        )
        raise ToolInputError(
            f"the realignment of concept {override.concept_id!r} claims to join "
            f"set {named!r}, which gained {source_gained} source column(s) and {gained} independent support",
            code="realignment-does-not-join-set",
            remediation=(
                "A realignment that joins a set moves a column into a "
                "correspondence the lexicon already shows elsewhere — which is "
                "what noticing a correspondence is. If the column you moved "
                "belongs to a pattern nothing else attests, that is a legitimate "
                "first attestation: set joins_set_id to null, which is counted "
                "separately as a new-set override. If the set ID is stale, "
                "re-run summarize_correspondences under the overlay you are "
                "building on."
                + (
                    f" Set {named!r} is not in this node's data at all."
                    if named not in support_before and named not in support_after
                    else f" Its support went "
                    f"{support_before.get(named, 0)} → "
                    f"{after_support}."
                )
            ),
        )
    return delta, source_delta


def _advisory(overrides: int, node_concepts: int, invalidated: int) -> str:
    """The soft line this tool always returns, modelled on `contrast_reduction`.

    It refuses nothing. It is the repo's existing pattern for "this is
    legitimate, common, and worth your attention before you commit":
    `test_sound_law` already reports that a rule discards `ʔ` attested in 3 of 10
    nodes and refuses nothing.
    """
    line = (
        f"{overrides} of {node_concepts} concept(s) at this node now carry an "
        "alignment override."
    )
    if invalidated:
        line += (
            f" {invalidated} correspondence set ID(s) derived under the previous "
            "alignment no longer exist; cite IDs from a survey taken under this "
            "overlay."
        )
    line += (
        " Realigning is for the case where the aligner has misaligned a form — "
        "a compound against a simplex, two lexemes in one concept — and not a "
        "routine step. A session realigning a large share of its concepts is "
        "fitting the evidence rather than reading it, and the count is recorded "
        "where a reviewer sees it."
    )
    return line


__all__ = ["realign"]
