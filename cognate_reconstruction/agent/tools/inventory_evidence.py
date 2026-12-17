"""Re-derive a node's correspondence sets, and check what a commit claims of them.

`test_proto_assembly` and `commit_reconstruction` both need the same four
things, so they live here rather than in whichever tool happened to need them
first:

- the node's own alignment under the committed segmentation and alignment
  overlays, which is what every set ID is derived from;
- the check that each commitment cites a set the data actually contains, and
  carries the support the harness itself counted;
- the check that a claimed conditioned split really is complementary over those
  columns;
- the check that a restoration's cited out-group genuinely attests the segment.

The validation invariant these implement is *stronger* than the per-rule one it
replaces, not weaker: a committed rule had to have been *tested*, while a
committed set has to be *re-derived* from the node's forms. A commitment citing
a set the data does not contain is refused; one whose support the model altered
is refused. Neither is a judgement about the linguistics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.tools.errors import (
    ToolInputError,
    offender_digest,
)
from cognate_reconstruction.alignment.correspondence_sets import (
    build_correspondence_sets,
    one_reading_per_node,
)
from cognate_reconstruction.alignment.environments import (
    environment_matches,
    readings_from,
)
from cognate_reconstruction.schemas.alignment import (
    AlignmentMember,
    AlignmentResult,
    CorrespondenceDetail,
    CorrespondenceInventory,
    MultipleAlignmentMap,
)
from cognate_reconstruction.schemas.inventory import (
    AlignmentOverride,
    CorrespondenceCommitment,
    ProtoInventorySpec,
    ResiduePolicy,
    SegmentRestoration,
    conditioning_to_env,
)
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassDefinition,
    PhonemeClassRegistry,
)
from cognate_reconstruction.schemas.rules import RuleEnvironment
from cognate_reconstruction.schemas.traversal import EvidenceRelation
from cognate_reconstruction.traversal.assembler import build_plan, resolve_columns
from cognate_reconstruction.alignment.units import evidence_map
from cognate_reconstruction.schemas.evidence import ColumnBinding
from cognate_reconstruction.alignment.correspondence_sets import (
    unit_set_id,
    unit_set_id_map,
)

MAX_REPORTED_UNKNOWN_SETS = 8
"""Near-miss sets listed in an `unknown-correspondence-set` remediation."""


def node_alignments(
    context: AgentContext,
    *,
    segmentation_overlay_id: str | None,
    alignment_overlay_id: str | None,
    concept_ids: Sequence[str] = (),
    unit_orders: tuple = (),
) -> MultipleAlignmentMap:
    """The node's own n-way alignment, with any committed overrides applied.

    Overrides replace the aligner's columns for the concepts they name and
    nothing else, so a session that repaired one compound is reasoning about
    SCA's output everywhere else.
    """
    lexicons = tuple(context.lexicon(child_id, segmentation_overlay_id)
                     for child_id in context.child_ids)
    overrides = context.alignment_overrides(alignment_overlay_id)
    resolved_seg = context.resolve_overlay_id(segmentation_overlay_id)
    resolved_aln = context.resolve_alignment_overlay_id(alignment_overlay_id)
    try:
        alignment_map, _work = evidence_map(lexicons, context.aligner,
            unit_orders=unit_orders,
            overrides=overrides,
            overlay_ids=(resolved_seg, resolved_aln),
            cache=context.unit_alignment_cache,
            survey_child_beam_top_k=context.survey_child_beam_top_k,
            canonical_child_ids=context.child_ids)
    except ValueError as error:
        raise ToolInputError(str(error), code="alignment-failed",
            remediation="Re-survey with unit_orders for conflicting morphology, or realign the named unit; no analysis was inferred or discarded.") from error
    if concept_ids:
        # Warm full-node canonical U*/P* IDs before concept slicing so
        # concept-filtered node_alignments / node_inventory stay ID-invariant.
        if alignment_map.evidence_revision is not None:
            unit_set_id_map(
                alignment_map,
                context.child_ids,
                segmentation_overlay_id=resolved_seg,
                alignment_overlay_id=resolved_aln,
            )
        selected = set(concept_ids)
        sliced = alignment_map.model_copy(update={"alignments": tuple(
            a for a in alignment_map.alignments if a.concept_id in selected)})
        object.__setattr__(
            sliced,
            "_canonical_unit_set_ids",
            dict(alignment_map._canonical_unit_set_ids),
        )
        object.__setattr__(
            sliced,
            "_canonical_pattern_ids",
            dict(alignment_map._canonical_pattern_ids),
        )
        alignment_map = sliced
    return alignment_map


def reindex_alignment_overrides(
    overrides: Sequence[AlignmentOverride],
    source_child_ids: Sequence[str],
    target_node_ids: Sequence[str],
) -> tuple[AlignmentOverride, ...]:
    """Reindex override rows and analysis_ids from `source_child_ids` to `target_node_ids`.

    Returns `overrides` unchanged when orders already match, or an empty tuple
    when `target_node_ids` includes any node absent from `source_child_ids`.
    """
    if not overrides or tuple(source_child_ids) == tuple(target_node_ids):
        return tuple(overrides)
    source_index = {cid: idx for idx, cid in enumerate(source_child_ids)}
    if any(nid not in source_index for nid in target_node_ids):
        return ()
    indices = tuple(source_index[nid] for nid in target_node_ids)
    if len(indices) < 2:
        return ()
    reindexed: list[AlignmentOverride] = []
    for override in overrides:
        if any(idx >= len(override.rows) for idx in indices):
            continue
        new_rows = tuple(override.rows[idx] for idx in indices)
        new_analysis_ids = (
            tuple(override.analysis_ids[idx] for idx in indices)
            if override.analysis_ids and len(override.analysis_ids) == len(override.rows)
            else ()
        )
        reindexed.append(
            override.model_copy(
                update={
                    "rows": new_rows,
                    "analysis_ids": new_analysis_ids,
                }
            )
        )
    return tuple(reindexed)


def apply_alignment_overrides(
    alignment_map: MultipleAlignmentMap,
    overrides: Sequence[AlignmentOverride],
    child_ids: Sequence[str],
    preserve_non_child_members: bool = True,
) -> MultipleAlignmentMap:
    """Substitute the model's columns for the aligner's, concept/unit by concept/unit.

    Maps rows by `variety_id` against `child_ids` (the override's canonical
    child order) and keys multi-unit overrides by `(concept_id, unit_id)` so
    reordered `node_ids` or multi-unit overrides never corrupt or overwrite
    each other.

    The pairwise correspondence views are dropped rather than recomputed: they
    are the quadratic term, nothing in this path reads them, and leaving stale
    ones behind would be worse than returning none.
    """
    if not overrides:
        return alignment_map
    by_concept_unit: dict[tuple[str, str | None], AlignmentOverride] = {
        (override.concept_id, override.unit_id): override for override in overrides
    }
    by_concept_all: dict[str, list[AlignmentOverride]] = {}
    for override in overrides:
        by_concept_all.setdefault(override.concept_id, []).append(override)
    order = {child_id: index for index, child_id in enumerate(child_ids)}
    rebuilt = []
    for alignment in alignment_map.alignments:
        concept_overrides = by_concept_all.get(alignment.concept_id)
        if not concept_overrides:
            rebuilt.append(alignment)
            continue
        override: AlignmentOverride | None = None
        if alignment.evidence_columns:
            aln_units = {col.unit_id for col in alignment.evidence_columns}
            if len(aln_units) == 1:
                unit = next(iter(aln_units))
                override = by_concept_unit.get((alignment.concept_id, unit))
            if override is None:
                override = by_concept_unit.get((alignment.concept_id, None))
        else:
            override = by_concept_unit.get((alignment.concept_id, None))
            if override is None and len(concept_overrides) == 1:
                candidate = concept_overrides[0]
                child_members = [
                    m
                    for m in alignment.members
                    if not m.is_anchor and m.variety_id in order
                ]
                if len(child_members) >= 2 and all(
                    order[m.variety_id] < len(candidate.rows)
                    and tuple(s for s in candidate.rows[order[m.variety_id]] if s is not None)
                    == tuple(s for s in m.aligned_segments if s is not None)
                    for m in child_members
                ):
                    override = candidate
        if override is None:
            rebuilt.append(alignment)
            continue
        overridden_by_member_idx: dict[int, tuple[str | None, ...]] = {}
        matched_non_anchor = 0
        valid_match = True
        for member_idx, member in enumerate(alignment.members):
            if member.is_anchor:
                continue
            index = order.get(member.variety_id)
            if index is None or index >= len(override.rows):
                continue
            new_row = override.rows[index]
            old_gapless = tuple(s for s in member.aligned_segments if s is not None)
            new_gapless = tuple(s for s in new_row if s is not None)
            if old_gapless != new_gapless:
                valid_match = False
                break
            matched_non_anchor += 1
            overridden_by_member_idx[member_idx] = new_row
        if not valid_match or matched_non_anchor < 2:
            rebuilt.append(alignment)
            continue
        child_rows = tuple(overridden_by_member_idx.values())
        override_width = len(child_rows[0])
        profile = tuple(
            tuple(row[col_idx] for row in child_rows)
            for col_idx in range(override_width)
        )
        has_profile_aligned_members = any(
            member_idx not in overridden_by_member_idx
            and (preserve_non_child_members or member.is_anchor)
            for member_idx, member in enumerate(alignment.members)
        )
        if has_profile_aligned_members:
            from cognate_reconstruction.agent.tools.local_witnesses import (
                align_sequence_to_profile,
            )
        members = []
        for member_idx, member in enumerate(alignment.members):
            if member_idx in overridden_by_member_idx:
                members.append(
                    member.model_copy(
                        update={"aligned_segments": overridden_by_member_idx[member_idx]}
                    )
                )
            elif preserve_non_child_members or member.is_anchor:
                member_tokens = tuple(
                    s for s in member.aligned_segments if s is not None
                )
                mapping = align_sequence_to_profile(profile, member_tokens)
                aligned_member = tuple(
                    member_tokens[tok_idx] if tok_idx is not None else None
                    for tok_idx in mapping
                )
                members.append(
                    member.model_copy(
                        update={"aligned_segments": aligned_member}
                    )
                )
        update_fields: dict[str, object] = {"members": tuple(members)}
        if (
            alignment.evidence_columns
            and override_width != len(alignment.evidence_columns)
        ):
            update_fields["evidence_columns"] = ()
        rebuilt.append(alignment.model_copy(update=update_fields))
    updated_map = alignment_map.model_copy(
        update={
            "alignments": tuple(rebuilt),
            "pairwise_correspondences": (),
        }
    )
    # Alignment rows changed: invalidate any shallow-copied canonical ID caches.
    object.__setattr__(updated_map, "_canonical_unit_set_ids", {})
    object.__setattr__(updated_map, "_canonical_pattern_ids", {})
    return updated_map


def node_inventory(
    context: AgentContext,
    *,
    segmentation_overlay_id: str | None,
    alignment_overlay_id: str | None,
    concept_ids: Sequence[str] = (),
    unit_orders: tuple = (),
) -> tuple[CorrespondenceInventory, MultipleAlignmentMap]:
    """The node's correspondence sets, with the alignment they came from."""
    alignment_map = node_alignments(
        context,
        segmentation_overlay_id=segmentation_overlay_id,
        alignment_overlay_id=alignment_overlay_id,
        concept_ids=concept_ids,
        unit_orders=unit_orders,
    )
    inventory = build_correspondence_sets(
        alignment_map,
        node_ids=context.child_ids,
        segmentation_overlay_id=context.resolve_overlay_id(segmentation_overlay_id),
        alignment_overlay_id=context.resolve_alignment_overlay_id(alignment_overlay_id),
    )
    return inventory, alignment_map


def column_bindings(alignment_map, child_ids):
    col_tuple = tuple(child_ids)
    id_map = (
        unit_set_id_map(alignment_map, col_tuple)
        if alignment_map.evidence_revision is not None
        else {}
    )
    bindings = {}
    for alignment in alignment_map.alignments:
        rows = _rows_for(alignment, {child: i for i, child in enumerate(col_tuple)}, len(col_tuple))
        for index, column in enumerate(alignment.evidence_columns):
            reflexes = tuple(row[index] for row in rows)
            sid = id_map.get((reflexes, column.scope_id))
            if sid is None:
                sid = unit_set_id(reflexes, column.scope_id, col_tuple, alignment_map.evidence_revision)
            bindings[column.column_id] = ColumnBinding(
                column_id=column.column_id,
                set_id=sid,
                reflexes=reflexes,
            )
    return tuple(bindings.values())


def verify_commitments(
    context: AgentContext,
    commitments: Sequence[CorrespondenceCommitment],
    inventory: CorrespondenceInventory,
) -> None:
    """Re-derive every cited set from the node's own forms, and refuse a miss.

    Three refusals, all arithmetic. `unknown-correspondence-set` means the cited
    ID is not in this node's data at all — most often stale, because a realign
    invalidates every ID derived under the previous overlay.
    `correspondence-reflex-mismatch` means the cited ID and the written reflex
    row disagree, which cannot happen if the row was copied rather than retyped:
    the ID is derived from the row. `correspondence-support-mismatch` means the
    reflexes are right and the count is not, which is a transcription error:
    support is copied from the harness's own inventory and is the one number
    that separates a correspondence from residue, so it must never be a model
    claim.

    **Every failure of a class is reported at once, not just the first.** This
    is the whole of the fix recorded in §7.10, and it changes no threshold: each
    check keeps exactly the strictness it had. Reporting serially was losing
    nodes. A commit carries tens of commitments, so one mistake repeated across
    the row — a leading gap dropped from every three-child set, say — used to
    take one round trip per commitment to clear, and the stall detector's
    signature is `(tool name, error code)`, which cannot tell "the same mistake
    on a new set" from "the same mistake again". On `polynesian-after` seed-00
    the model fixed six of eight rows, then seven, then eight, and was killed by
    `ProtocolStallError` on the turn it finally had them all right.

    The harness already holds the whole inventory when it checks the first
    commitment, so nothing is bought by withholding the rest. Pydantic reports
    all of its errors at once on the same call, and on that same node the model
    cleared all nineteen `confidence=missing` errors in a single turn — the
    contrast is inside one session and is why this is batched rather than
    softened.
    """
    by_id = {item.set_id: item for item in inventory.sets}

    unknown: list[CorrespondenceCommitment] = []
    reflex_misses: list[tuple[CorrespondenceCommitment, CorrespondenceDetail]] = []
    support_misses: list[tuple[CorrespondenceCommitment, CorrespondenceDetail]] = []
    for commitment in commitments:
        known = by_id.get(commitment.set_id)
        if known is None:
            unknown.append(commitment)
        elif tuple(commitment.reflexes) != tuple(known.segments):
            reflex_misses.append((commitment, known))
        elif commitment.support != known.support:
            support_misses.append((commitment, known))

    # Ordered by how fundamental the repair is: a stale ID makes the reflex row
    # and the support meaningless, so it is answered first and alone.
    if unknown:
        raise ToolInputError(
            _plural_reject(
                [
                    f"commitment cites correspondence set {item.set_id!r}, "
                    "which this node's forms do not produce under the committed "
                    "overlays"
                    for item in unknown
                ],
                len(commitments),
            ),
            code="unknown-correspondence-set",
            remediation=_describe_unknown_set(unknown[0], inventory),
            subject=offender_digest(item.set_id for item in unknown),
            offender_count=len(unknown),
        )
    if reflex_misses:
        raise ToolInputError(
            _plural_reject(
                [
                    f"commitment {item.set_id!r} carries reflexes "
                    f"{list(item.reflexes)} but that set is "
                    f"{list(known.segments)}"
                    for item, known in reflex_misses
                ],
                len(commitments),
            ),
            code="correspondence-reflex-mismatch",
            subject=offender_digest(item.set_id for item, _ in reflex_misses),
            offender_count=len(reflex_misses),
            remediation=(
                "The set_id is derived from the reflex tuple, so the two "
                "cannot disagree. Copy the row back from "
                "summarize_correspondences rather than retyping it — including "
                "every child that shows nothing, which is a null in its own "
                "position and never an omitted entry. Write a gap as null; "
                "'', 'null', 'Ø' and '∅' are all accepted and mean the same."
                + (
                    ""
                    if len(reflex_misses) == 1
                    else " Fix every row listed above in one edit; they are "
                    "all of them."
                )
            ),
        )
    if support_misses:
        raise ToolInputError(
            _plural_reject(
                [
                    f"commitment {item.set_id!r} claims support "
                    f"{item.support}; this node's forms show {known.support}"
                    for item, known in support_misses
                ],
                len(commitments),
            ),
            code="correspondence-support-mismatch",
            subject=offender_digest(item.set_id for item, _ in support_misses),
            offender_count=len(support_misses),
            remediation=(
                (
                    f"Set 'support' to {support_misses[0][1].support}."
                    if len(support_misses) == 1
                    else "Set each 'support' to the number named beside it "
                    "above, and fix every row listed in one edit; they are all "
                    "of them."
                )
                + " It is the harness's own count of aligned columns showing "
                "this set and is re-derived on every commit, so it is never "
                "worth estimating."
            ),
        )


def _plural_reject(problems: Sequence[str], commitment_count: int) -> str:
    """One rejection naming every commitment that failed the same check.

    The count is stated so the model can tell a row it must fix from a row it
    must leave alone, which a bare list of failures does not say.
    """
    if len(problems) == 1:
        return problems[0]
    head = (
        f"{len(problems)} of {commitment_count} commitments fail this check, "
        "and every one of them is listed:"
    )
    return "\n".join([head, *(f"  - {problem}" for problem in problems)])


def _describe_unknown_set(
    commitment: CorrespondenceCommitment,
    inventory: CorrespondenceInventory,
) -> str:
    """Point at the set the model probably meant, when there is one."""
    lines = [
        "Correspondence sets are named by their content, so a set_id is only "
        "valid for the exact reflex tuple, child order, and overlays it was "
        "derived under. A realign call invalidates every earlier set_id.",
        "Re-run summarize_correspondences under the current overlays and "
        "unit_orders, select the intended scope and column provenance, then "
        "preview the exact hypothesis again. Equal tokens alone cannot select a set.",
    ]
    exact = [
        item
        for item in inventory.sets
        if tuple(item.segments) == tuple(commitment.reflexes)
    ]
    if exact:
        lines.append(
            "This node does contain a set with exactly these reflexes, under a "
            "different ID. Re-run summarize_correspondences under the committed overlays "
            "and unit_orders, copy all relevant scoped rows, then preview the exact hypothesis again."
        )
    else:
        near = [
            item
            for item in inventory.sets
            if sum(
                left != right
                for left, right in zip(
                    item.segments, commitment.reflexes, strict=False
                )
            )
            == 1
        ][:MAX_REPORTED_UNKNOWN_SETS]
        if near:
            lines.append(
                "Sets differing from the cited reflexes in one node: "
                + ", ".join(
                    f"{item.set_id!r} {list(item.segments)} (support "
                    f"{item.support})"
                    for item in near
                )
            )
        else:
            lines.append(
                "No set in this node's data is within one node of these "
                "reflexes. Re-run summarize_correspondences and cite a row it "
                "returned."
            )
    return "\n".join(lines)


def check_complementary_splits(
    context: AgentContext,
    commitments: Sequence[CorrespondenceCommitment],
    alignment_map: MultipleAlignmentMap,
    *,
    residue_policy: ResiduePolicy,
    residue_witness_child_id: str | None,
) -> None:
    """Check every `merges_with_set_id` claim against the node's own columns.

    Four conditions, all arithmetic over the forms: both commitments name the
    same non-null `proto_segment`; every occurrence of each set's reflex tuple
    satisfies that set's own conditioning; and no occurrence satisfies both. The
    harness is not deciding whether the collapse is *correct*, only whether the
    distributional claim the model made is true of the data in front of it — the
    same asymmetry that governs `polarize`.

    Environments are read through `alignment/environments.py`, the one
    definition the `complementary_candidates` report and the assembler also use.
    Columns are resolved under this very inventory first, so "the neighbouring
    proto-phoneme" means the same thing here as it does during assembly.
    """
    claims = [
        item for item in commitments if item.merges_with_set_id is not None
    ]
    if not claims:
        return
    by_id: dict[str, list[CorrespondenceCommitment]] = {}
    for item in commitments:
        by_id.setdefault(item.set_id, []).append(item)
    unconditioned_set_ids = frozenset(
        item.set_id for item in commitments if item.conditioning is None
    )
    plan = build_plan(
        context.child_ids,
        commitments,
        residue_policy=residue_policy,
        residue_witness_child_id=residue_witness_child_id,
    )
    if alignment_map.evidence_revision is not None:
        plan = replace(plan, contract_version="units-v2",
            column_bindings={b.column_id: b for b in column_bindings(alignment_map, context.child_ids)})
    for claim in claims:
        partners = by_id.get(claim.merges_with_set_id or "")
        if not partners:
            raise ToolInputError(
                f"commitment {claim.set_id!r} claims a conditioned split with "
                f"{claim.merges_with_set_id!r}, which this inventory does not "
                "commit",
                code="non-complementary-split",
                remediation=(
                    "Both halves of a split have to be committed together: the "
                    "claim is about two sets being one phoneme, so the harness "
                    "needs both values and both conditionings to check it."
                ),
            )
        conditioned_partners = [p for p in partners if p.conditioning is not None]
        if not conditioned_partners:
            partner = partners[0]
            raise ToolInputError(
                f"the partner set {partner.set_id!r} of a claimed conditioned "
                "split carries no 'conditioning'",
                code="non-complementary-split",
                remediation=(
                    "A split says each set occurs where the other does not, so "
                    "each half needs the environment it is confined to and must "
                    "symmetrically name its partner in merges_with_set_id."
                ),
            )
        partner = next(
            (
                p
                for p in conditioned_partners
                if p.merges_with_set_id == claim.set_id
            ),
            None,
        )
        if partner is None:
            raise ToolInputError(
                f"commitment {claim.set_id!r} claims a conditioned split with "
                f"{claim.merges_with_set_id!r}, but {claim.merges_with_set_id!r} "
                f"does not symmetrically set merges_with_set_id={claim.set_id!r}",
                code="non-complementary-split",
                remediation=(
                    "Conditioned split claims must be symmetric: both halves "
                    "must carry conditioning and point to each other via "
                    "merges_with_set_id, or drop merges_with_set_id from both."
                ),
            )
        if (
            claim.proto_segment is None
            or partner.proto_segment is None
            or claim.proto_segment != partner.proto_segment
        ):
            raise ToolInputError(
                f"commitment {claim.set_id!r} claims a conditioned split with "
                f"{partner.set_id!r} but they reconstruct "
                f"{claim.proto_segment!r} and {partner.proto_segment!r}",
                code="non-complementary-split",
                remediation=(
                    "Two sets in complementary distribution are one phoneme, so "
                    "both commitments must name the same non-null "
                    "proto_segment. If they reconstruct different phonemes they "
                    "are not a split; drop merges_with_set_id."
                ),
            )
        _check_one_split(
            claim,
            partner,
            alignment_map,
            plan,
            context,
            unconditioned_set_ids=unconditioned_set_ids,
        )


def _check_one_split(
    left: CorrespondenceCommitment,
    right: CorrespondenceCommitment,
    alignment_map: MultipleAlignmentMap,
    plan,
    context: AgentContext,
    *,
    unconditioned_set_ids: frozenset[str] = frozenset(),
) -> None:
    order = {child_id: index for index, child_id in enumerate(context.child_ids)}
    matched_counts: dict[str, int] = {left.set_id: 0, right.set_id: 0}
    for alignment in alignment_map.alignments:
        rows = _rows_for(alignment, order, len(context.child_ids))
        if rows is None:
            continue
        outcomes, stats = resolve_columns(
            rows,
            alignment.concept_id,
            plan,
            evidence_columns=alignment.evidence_columns,
        )
        outcome_by_column = {
            outcome.resolution.column_index: outcome
            for outcome in outcomes
        }
        cyclic_cols = set(stats.cyclic_columns)
        decided = {
            outcome.resolution.column_index: outcome.reading
            for outcome in outcomes
        }
        readings = readings_from(rows, decided)
        for column in range(len(rows[0])):
            reflexes = tuple(row[column] for row in rows)
            for item, other in ((left, right), (right, left)):
                if alignment.evidence_columns and plan.column_bindings[alignment.evidence_columns[column].column_id].set_id != item.set_id:
                    continue
                if reflexes != tuple(item.reflexes):
                    continue
                if item.conditioning is None:
                    continue
                col_outcome = outcome_by_column.get(column)
                resolved_by = (
                    col_outcome.resolution.resolved_by
                    if col_outcome is not None
                    else None
                )
                is_cyclic = (alignment.concept_id, column) in cyclic_cols
                own = environment_matches(item.conditioning, readings, column)
                theirs = (
                    environment_matches(other.conditioning, readings, column)
                    if other.conditioning is not None
                    else None
                )
                if theirs is True:
                    raise ToolInputError(
                        f"sets {left.set_id!r} and {right.set_id!r} both match "
                        f"the environment of concept {alignment.concept_id!r} "
                        f"column {column}, so they are not in complementary "
                        "distribution",
                        code="non-complementary-split",
                        remediation=(
                            "Complementary distribution means no environment "
                            "admits both. Narrow one of the two conditionings, "
                            "or drop merges_with_set_id."
                        ),
                    )
                if (
                    not is_cyclic
                    and resolved_by == "set"
                    and item.set_id in unconditioned_set_ids
                ):
                    if own is True:
                        raise ToolInputError(
                            f"set {item.set_id!r} in concept {alignment.concept_id!r} "
                            f"column {column} satisfies its split conditioning but "
                            "resolved via an unconditioned elsewhere claim instead",
                            code="non-complementary-split",
                            remediation=(
                                "Ensure the conditioned split claim fires in its "
                                "claimed environment rather than being shadowed by "
                                "an unconditioned elsewhere claim."
                            ),
                        )
                    # Explicit unconditioned elsewhere commitment on the same set
                    # covers non-conditioned outlier occurrences outside both split
                    # environments without falling through to residue_policy.
                    continue
                if is_cyclic or resolved_by != "conditioned_set" or own is not True:
                    raise ToolInputError(
                        f"set {item.set_id!r} occurs in concept "
                        f"{alignment.concept_id!r} at column {column}, where its "
                        "own conditioning does not hold, so it is not confined "
                        "to the environment the split claims",
                        code="non-complementary-split",
                        remediation=(
                            "A conditioned split says every occurrence of this "
                            "set is in that environment. Widen or drop the "
                            "conditioning, or drop merges_with_set_id and "
                            "commit the two sets as two phonemes."
                        ),
                    )
                matched_counts[item.set_id] += 1
    for item in (left, right):
        if matched_counts[item.set_id] == 0:
            raise ToolInputError(
                f"conditioned split set {item.set_id!r} matched 0 occurrences "
                "in its claimed conditioning environment",
                code="non-complementary-split",
                remediation=(
                    "Each half of a conditioned split must fire on at least one "
                    "column in its claimed environment. Widen the conditioning "
                    "or drop merges_with_set_id."
                ),
            )


def _rows_for(
    alignment: AlignmentResult,
    order: dict[str, int],
    width: int,
) -> tuple[tuple[str | None, ...], ...] | None:
    """One row per child, positional, or `None` when fewer than two are present."""
    by_node: dict[int, tuple[str | None, ...]] = {}
    for member in alignment.members:
        if member.is_anchor or member.variety_id not in order:
            continue
        by_node[order[member.variety_id]] = member.aligned_segments
    if len(by_node) < 2:
        return None
    columns = len(next(iter(by_node.values())))
    return tuple(
        by_node.get(index, (None,) * columns) for index in range(width)
    )


def verify_restorations(
    context: AgentContext,
    restorations: Sequence[SegmentRestoration],
    alignment_map: MultipleAlignmentMap,
    segmentation_overlay_id: str | None = None,
) -> None:
    """Check that every cited out-group really attests the restored segment.

    Three refusals, all arithmetic. The second is the same cladistic error
    `polarize` was built to prevent: a descendant lies *inside* the subtree and
    shows what these children became, which is the proposition under test rather
    than evidence about it. The third is a limit rather than a check, and it
    bites exactly where restoration is most tempting — the root has no
    out-group, so nothing licenses a restoration there.

    What is checked is that the evidence cited exists. Whether the restoration
    is *right* — whether the segment was lost independently in both branches, or
    the position is correct, or the out-group is the relevant one — is a
    linguistic judgement, and `restored_segment_count` is reported and gated on
    nothing.
    """
    if not restorations:
        return
    relations = {item.node_id: item.relation for item in context.evidence}
    outgroups = {
        node_id
        for node_id, relation in relations.items()
        if relation is EvidenceRelation.OUTGROUP
    }
    if not outgroups:
        raise ToolInputError(
            f"{len(restorations)} restoration(s) were requested at a node with "
            "no out-group, so nothing can license one",
            code="restoration-without-outgroup",
            remediation=(
                "A restoration is the claim that every active branch lost a "
                "segment some branch outside them still shows. At the root "
                "nothing lies outside, which is a property of the tree rather "
                "than a gap in the data — the same limit polarize carries. "
                "Reconstruct the segment at a node that does have an out-group, "
                "or drop the restoration."
            ),
        )
    order = {child_id: index for index, child_id in enumerate(context.child_ids)}
    for restoration in restorations:
        descendants = [
            node_id
            for node_id in restoration.restored_from_node_ids
            if relations.get(node_id) is EvidenceRelation.DESCENDANT
        ]
        if descendants:
            raise ToolInputError(
                f"restoration of {restoration.proto_segment!r} in concept "
                f"{restoration.concept_id!r} cites {descendants}, which lie "
                "inside this node's subtree",
                code="restoration-cites-descendant",
                remediation=(
                    "A descendant shows what these children became, which is "
                    "the proposition under test rather than evidence about it. "
                    "Cite a node polarize reports with relation 'outgroup'."
                ),
            )
        unknown = [
            node_id
            for node_id in restoration.restored_from_node_ids
            if node_id not in relations
        ]
        if unknown:
            raise ToolInputError(
                f"restoration in concept {restoration.concept_id!r} cites "
                f"unavailable nodes: {unknown}",
                code="unknown-node",
                remediation=(
                    "list_available_nodes reports every node this session may "
                    "cite, with its relation to this one."
                ),
            )
        candidates = [
            a
            for a in alignment_map.alignments
            if a.concept_id == restoration.concept_id
            and (
                restoration.unit_id is None
                or any(c.unit_id == restoration.unit_id for c in a.evidence_columns)
            )
            and (
                restoration.before_evidence_column_id is None
                or any(
                    c.column_id == restoration.before_evidence_column_id
                    for c in a.evidence_columns
                )
            )
        ]
        alignment = max(candidates, key=lambda a: len(a.evidence_columns), default=None)
        if alignment is None:
            raise ToolInputError(
                f"restoration cites concept {restoration.concept_id!r}, which "
                "no alignment at this node covers",
                code="restoration-unattested",
                remediation=(
                    "A restoration names a position in this node's own "
                    "alignment. Only concepts at least two active children "
                    "attest have one."
                ),
            )
        rows = _rows_for(alignment, order, len(context.child_ids))
        width = len(rows[0]) if rows else 0
        if restoration.before_column_index > width:
            raise ToolInputError(
                f"restoration in concept {restoration.concept_id!r} names "
                f"column {restoration.before_column_index}, past the "
                f"{width}-column alignment it would insert into",
                code="restoration-unattested",
                remediation=(
                    "before_column_index is an index into this concept's "
                    f"alignment, so it must be between 0 and {width}. "
                    "test_proto_assembly with detail='full' prints the columns."
                ),
            )
        relevant = [a for a in alignment_map.alignments if a.concept_id == restoration.concept_id]
        units = {c.unit_id for a in relevant for c in a.evidence_columns}
        if restoration.unit_id is None and len(units) > 1:
            raise ToolInputError("restoration on partial evidence must name unit_id for its witness",
                code="restoration-unattested", remediation="Name the intended unit and an outgroup attesting this segment in that unit; another piece of the same word is not a witness.")
        attested = _restoration_is_attested(context, restoration, segmentation_overlay_id)
        if not attested:
            raise ToolInputError(
                f"none of {list(restoration.restored_from_node_ids)} shows "
                f"{restoration.proto_segment!r} in concept "
                f"{restoration.concept_id!r}",
                code="restoration-unattested",
                remediation=(
                    "A restoration needs a real out-group node showing the real "
                    "segment. polarize reports what each node outside the "
                    "active children shows in the columns of a correspondence; "
                    "cite one that shows this segment in this concept."
                ),
            )


def _restoration_is_attested(
    context: AgentContext,
    restoration: SegmentRestoration,
    segmentation_overlay_id: str | None = None,
) -> bool:
    """Does some cited node show the segment anywhere in this concept's form?

    Position is checked as membership in the cited node's form rather than as an
    aligned column index, and that is deliberate: the whole situation is that
    the active children have *no* column there, so there is no column to align
    the out-group against. Requiring the segment to be in the cited node's form
    for this concept is what the evidence can actually support, and it is a
    narrower power than `proto_segment` already has for an ordinary set.
    """
    for node_id in restoration.restored_from_node_ids:
        lexicon = context.evidence_lexicon(node_id, segmentation_overlay_id)
        for form in lexicon.forms:
            if form.concept_id != restoration.concept_id:
                continue
            # `form.segments`, so a restoration may cite a morphological
            # boundary an out-group node still shows. A boundary is aligned
            # material now, so it is restorable material too, and reading the
            # phonetic string here would silently exempt the one segment class
            # every child is most likely to have lost.
            if restoration.unit_id is None:
                from cognate_reconstruction.alignment.units import source_analyses
                # Unassociated whole-word claims cannot use a compound's other
                # morpheme as witness for an unidentified lost segment.
                if any(len(a.pieces) == 1 and a.pieces[0].kind == "whole" for a in source_analyses(form)) and restoration.proto_segment in form.segments:
                    return True
            else:
                from cognate_reconstruction.alignment.units import source_analyses
                for analysis in source_analyses(form):
                    if any(p.unit_id == restoration.unit_id and restoration.proto_segment in
                           tuple(form.segments[i] for i in p.segment_indices) for p in analysis.pieces):
                        return True
    return False


__all__ = [
    "apply_alignment_overrides",
    "check_complementary_splits",
    "desugar_conditioning_or_reject",
    "expand_shared_claims",
    "materialize_shared_claims",
    "node_alignments",
    "node_inventory",
    "reindex_alignment_overrides",
    "resolve_and_desugar_spec",
    "resolve_shared_claim_members",
    "verify_commitments",
    "verify_restorations",
]


def desugar_conditioning_or_reject(
    raw_conditioning: RuleEnvironment | str | None,
    *,
    registry: PhonemeClassRegistry,
    mode: str,
    fallback_code: str = "dsl-parse-error",
) -> RuleEnvironment | None:
    """Desugar a conditioning string or `RuleEnvironment` under the active mode/registry."""
    if raw_conditioning is None:
        return None
    if isinstance(raw_conditioning, RuleEnvironment):
        return None if raw_conditioning == RuleEnvironment() else raw_conditioning
    parser_map = None if mode == "off" else registry.as_parser_map()
    try:
        return conditioning_to_env(
            raw_conditioning,
            phoneme_classes=parser_map,
            phoneme_class_mode=mode,
        )
    except ValueError as error:
        msg = str(error)
        if mode == "off" and (
            "phoneme classes are disabled" in msg
            or ("phoneme class" in msg and "$" in raw_conditioning)
        ):
            raise ToolInputError(
                msg,
                code="phoneme-classes-disabled",
                remediation=(
                    "Phoneme classes are disabled (--phoneme-class-mode off). "
                    "Write explicit segment disjunctions like '{p, t, k, ʔ} _' "
                    "instead of '$CLASS_ID', or enable --phoneme-class-mode model|file."
                ),
            ) from error
        if (
            "unknown phoneme class" in msg
            or "invalid phoneme class" in msg
            or "phoneme class reference" in msg
        ):
            known = [f"${defn.class_id}" for defn in registry.definitions]
            hint = (
                f"Active phoneme classes: {known}."
                if known
                else "No phoneme classes are currently active."
            )
            raise ToolInputError(
                msg,
                code="invalid-phoneme-class",
                remediation=(
                    f"{hint} Define classes in phoneme_classes (in model mode) "
                    "or write explicit '{a, b}' disjunctions."
                ),
            ) from error
        raise ToolInputError(
            msg,
            code=fallback_code,
            remediation=(
                "Supply a valid compact conditioning environment string "
                "(e.g. 'ʔ _', '_ {i, e}', '{p, t, k, ʔ} _', '# _', '_ #') or null."
            ),
        ) from error


def resolve_and_desugar_spec(
    context: AgentContext,
    spec: ProtoInventorySpec,
    *,
    segmentation_overlay_id: str | None = None,
    allow_locked_file_match: bool = False,
) -> tuple[ProtoInventorySpec, PhonemeClassRegistry, tuple[str, ...]]:
    """Enforce `phoneme_class_mode`, validate collisions, and desugar all `$CLASS_ID` refs."""
    mode = context.phoneme_class_mode
    if mode == "off":
        if spec.phoneme_classes:
            raise ToolInputError(
                "phoneme_classes cannot be supplied when phoneme classes are "
                "disabled (--phoneme-class-mode off)",
                code="phoneme-classes-disabled",
                remediation=(
                    "Remove phoneme_classes and write explicit segment "
                    "disjunctions like '{p, t, k, ʔ} _', or enable "
                    "--phoneme-class-mode model."
                ),
            )
        registry = PhonemeClassRegistry(
            (),
            node_id=context.node_id,
            child_ids=context.child_ids,
        )
        resolved_classes: tuple[PhonemeClassDefinition, ...] = ()
    elif mode == "file":
        registry = context.active_phoneme_class_registry()
        file_defs = registry.definitions
        if spec.phoneme_classes:
            canonical_incoming = tuple(
                sorted(spec.phoneme_classes, key=lambda c: c.class_id)
            )
            if not (allow_locked_file_match and canonical_incoming == file_defs):
                raise ToolInputError(
                    "phoneme_classes are locked by --phoneme-class-mode=file "
                    "and cannot be redefined or overwritten by the model",
                    code="phoneme-class-locked",
                    remediation=(
                        "Omit phoneme_classes and drop_phoneme_class_ids; "
                        "reference the read-only active phoneme classes supplied "
                        "by --phoneme-classes-file via $CLASS_ID."
                    ),
                )
        resolved_classes = file_defs
    else:
        resolved_classes = tuple(
            sorted(spec.phoneme_classes, key=lambda c: c.class_id)
        )
        registry = PhonemeClassRegistry(
            resolved_classes,
            node_id=context.node_id,
            child_ids=context.child_ids,
        )

    attested = context.attested_glyphs(segmentation_overlay_id)
    if registry.definitions:
        try:
            registry.validate_against_glyphs(attested)
        except ValueError as error:
            raise ToolInputError(
                str(error),
                code="invalid-phoneme-class",
                remediation=(
                    "Rename the colliding phoneme class_id so '$CLASS_ID' does "
                    "not match any literal attested glyph."
                ),
            ) from error

    desugared_commitments: list[CorrespondenceCommitment] = []
    for item in spec.commitments:
        raw_deferred = getattr(item, "_deferred_conditioning", None)
        if raw_deferred is not None:
            env = desugar_conditioning_or_reject(
                raw_deferred,
                registry=registry,
                mode=mode,
                fallback_code="dsl-parse-error",
            )
            updated = item.model_copy(update={"conditioning": env})
            object.__setattr__(updated, "_deferred_conditioning", None)
            desugared_commitments.append(updated)
        else:
            desugared_commitments.append(item)

    desugared_shared = []
    for claim in spec.shared_claims:
        if isinstance(claim.conditioning, str) and "$" in claim.conditioning:
            env = desugar_conditioning_or_reject(
                claim.conditioning,
                registry=registry,
                mode=mode,
                fallback_code="invalid-shared-claim",
            )
            canon_dsl = env.to_dsl() if env is not None else None
            desugared_shared.append(
                claim.model_copy(update={"conditioning": canon_dsl})
            )
        else:
            desugared_shared.append(claim)

    try:
        desugared_spec = ProtoInventorySpec.model_validate(
            {
                **dict(spec),
                "commitments": tuple(desugared_commitments),
                "shared_claims": tuple(desugared_shared),
                "phoneme_classes": resolved_classes,
            }
        )
    except ValueError as error:
        raise ToolInputError(
            str(error),
            code="invalid-shared-claim",
            remediation=(
                "After desugaring $CLASS_ID references, each correspondence set "
                "may be committed at most once per conditioning environment."
            ),
        ) from error

    warnings: tuple[str, ...] = ()
    if registry.definitions:
        proto_glyphs = (
            {
                item.proto_segment
                for item in desugared_spec.commitments
                if item.proto_segment is not None
            }
            | {
                claim.proto_segment
                for claim in desugared_spec.shared_claims
                if claim.proto_segment is not None
            }
            | {rest.proto_segment for rest in desugared_spec.restorations}
        )
        warnings = registry.unattested_member_warnings(attested, proto_glyphs)
    return desugared_spec, registry, warnings


def resolve_shared_claim_members(claim, inventory) -> tuple[str, ...]:
    """Resolve and validate the concrete local `U*` member IDs for one shared claim.

    - Explicit `member_set_ids`: validates every ID belongs to `claim.pattern_id`
      and returns them in deterministic sorted order.
    - `member_set_ids=None`: validates every `exclude_set_ids` entry belongs to
      `claim.pattern_id`, auto-expands to `sorted(pattern.member_set_ids - exclude_set_ids)`,
      and rejects empty results.
    """
    patterns = {p.set_id: p for p in inventory.recurrence_patterns}
    locals_by_id = {s.set_id: s for s in inventory.sets}
    pattern = patterns.get(claim.pattern_id)
    if pattern is None:
        if claim.pattern_id in locals_by_id:
            raise ToolInputError(
                f"shared claim names {claim.pattern_id!r}, which is a local U* "
                "correspondence set rather than an active P* recurrence pattern",
                code="unknown-correspondence-set",
                remediation=(
                    "Use choices (or commitments) for local U* set IDs, or "
                    "re-survey summarize_correspondences(reading='recurrence') under "
                    "these overlays/unit_orders to select an active P* pattern_id."
                ),
            )
        raise ToolInputError(
            f"shared claim names unknown or stale recurrence pattern {claim.pattern_id!r}, "
            "which this node's evidence does not produce under the current overlays and unit_orders",
            code="unknown-correspondence-set",
            remediation=(
                "Re-survey summarize_correspondences(reading='recurrence') under these "
                "overlays/unit_orders and cite an active P* pattern_id."
            ),
        )

    valid_members = set(pattern.member_set_ids)
    sorted_valid = sorted(valid_members)
    if claim.member_set_ids is not None:
        invalid_ids = sorted(set(claim.member_set_ids) - valid_members)
        if invalid_ids:
            raise ToolInputError(
                f"shared claim for pattern {claim.pattern_id!r} names invalid or stale "
                f"member_set_ids={invalid_ids} not belonging to {claim.pattern_id!r} "
                f"(valid_member_set_ids={sorted_valid})",
                code="unknown-correspondence-set",
                remediation=(
                    f"Use only valid_member_set_ids={sorted_valid} for {claim.pattern_id!r}, "
                    "or omit member_set_ids to auto-expand all current members of "
                    f"{claim.pattern_id!r} (optionally passing exclude_set_ids)."
                ),
            )
        return tuple(sorted(claim.member_set_ids))

    invalid_excludes = sorted(set(claim.exclude_set_ids) - valid_members)
    if invalid_excludes:
        raise ToolInputError(
            f"shared claim for pattern {claim.pattern_id!r} names invalid or stale "
            f"exclude_set_ids={invalid_excludes} not belonging to {claim.pattern_id!r} "
            f"(valid_member_set_ids={sorted_valid})",
            code="unknown-correspondence-set",
            remediation=(
                f"Every entry in exclude_set_ids for {claim.pattern_id!r} must be one of "
                f"its valid_member_set_ids={sorted_valid}."
            ),
        )
    resolved = tuple(sorted(valid_members - set(claim.exclude_set_ids)))
    if not resolved:
        raise ToolInputError(
            f"shared claim for pattern {claim.pattern_id!r} excludes all "
            f"{len(valid_members)} member set(s) ({sorted_valid}), leaving no members to claim",
            code="invalid-shared-claim",
            remediation=(
                f"Remove at least one set from exclude_set_ids for {claim.pattern_id!r}, "
                "or omit this shared claim altogether."
            ),
        )
    return resolved


def materialize_shared_claims(shared_claims, inventory):
    """Materialize concrete `member_set_ids` onto auto-expanded shared claims for persistence.

    Explicit `member_set_ids` claims are preserved unchanged; auto-expanded
    (`member_set_ids=None`) claims receive their resolved sorted `member_set_ids`
    tuple while preserving `exclude_set_ids` for provenance.
    """
    from cognate_reconstruction.schemas.inventory import SharedCorrespondenceClaim

    materialized = []
    for claim in shared_claims:
        if claim.member_set_ids is not None:
            resolve_shared_claim_members(claim, inventory)
            materialized.append(claim)
            continue
        resolved = resolve_shared_claim_members(claim, inventory)
        fields = {
            name: getattr(claim, name)
            for name in SharedCorrespondenceClaim.model_fields
        }
        fields["member_set_ids"] = resolved
        materialized.append(
            SharedCorrespondenceClaim.model_validate(
                fields,
                context={"allow_materialized_shared_claim": True},
            )
        )
    return tuple(materialized)


def expand_shared_claims(
    spec,
    inventory,
    *,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
    phoneme_class_mode: str = "off",
):
    """Expand shared claims into local commitments using their measured counts.

    Patterns never grant execution by tuple equality. Changed selections or
    exclusions remain part of the submitted hypothesis digest and require preview.
    """
    from cognate_reconstruction.schemas.inventory import ProtoInventorySpec

    locals_by_id = {s.set_id: s for s in inventory.sets}
    expanded = list(spec.commitments)
    effective_classes = None if phoneme_class_mode == "off" else phoneme_classes
    for claim in spec.shared_claims:
        resolved_members = resolve_shared_claim_members(claim, inventory)
        try:
            claim_env = conditioning_to_env(
                claim.conditioning,
                phoneme_classes=effective_classes,
                phoneme_class_mode=phoneme_class_mode,
            )
        except ValueError as error:
            msg = str(error)
            if phoneme_class_mode == "off" and "phoneme classes are disabled" in msg:
                raise ToolInputError(
                    msg,
                    code="phoneme-classes-disabled",
                    remediation=(
                        "Phoneme classes are disabled (--phoneme-class-mode off). "
                        "Write explicit segment disjunctions like '{p, t, k, ʔ} _' "
                        "instead of '$CLASS_ID', or enable --phoneme-class-mode model|file."
                    ),
                ) from error
            if (
                "unknown phoneme class" in msg
                or "invalid phoneme class" in msg
                or "phoneme class reference" in msg
            ):
                raise ToolInputError(
                    msg,
                    code="invalid-phoneme-class",
                    remediation=(
                        "Define the referenced class in phoneme_classes (in model mode) "
                        "or write explicit '{a, b}' disjunctions."
                    ),
                ) from error
            raise ToolInputError(
                msg,
                code="invalid-shared-claim",
                remediation=(
                    "Supply a valid compact conditioning environment string "
                    "(e.g. 'ʔ _', '_ {i, e}', '{p, t, k, ʔ} _', '# _', '_ #') or null."
                ),
            ) from error
        for set_id in resolved_members:
            local = locals_by_id[set_id]
            expanded.append(CorrespondenceCommitment(set_id=set_id, reflexes=local.segments,
                support=local.support, proto_segment=claim.proto_segment,
                confidence=claim.confidence, conditioning=claim_env,
                rationale=claim.rationale, directionality_rationale=claim.directionality_rationale))
    # Existing uniqueness/environment validation covers local+shared overlaps.
    try:
        return ProtoInventorySpec.model_validate({**dict(spec), 'commitments': tuple(expanded), 'shared_claims': ()})
    except ValueError as error:
        raise ToolInputError(str(error), code="invalid-shared-claim",
            remediation="Exclude exceptions from the shared member collection (via exclude_set_ids or an explicit member_set_ids subset). A local set may carry one value per conditioning; competing environments remain expressible.") from error
