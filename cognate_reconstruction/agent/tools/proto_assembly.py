"""Preview what a proposed proto-inventory assembles, before committing it.

The successor to both `test_sound_law`'s validation role and
`test_rule_cascade`'s: it is the one call a commit is checked against, and it is
the call the refinement loop closes on. A session assigns values to sets, previews
the whole proposed inventory, reads the unaccounted columns and the assembled
forms, refines — conditions a set, splits one, changes a value — and previews
again. The refined inventory is validated by the same call that is the commit's
evidence, so there is no object that first exists inside a preview and then needs
a separate standalone test to be committable.

**Coverage is over sets, not over concepts**, and that is what makes the
invariant satisfiable on a large family. On Polynesian a preview covers all 46
concepts for 27.8 KB; on a 900-concept family it must be batched, and requiring
every *concept* to have been previewed would make a commit need dozens of calls.
It is the sets that are the claims.

**What this must not become.** `test_rule_cascade` is the cautionary tale: 399 KB
across three calls at one live node, against 22 KB for all the evidence that node
inspected, and never compactable because it carries the IDs a commit is checked
against. Three constraints hold the line, and all three are design-time:

- no pairwise correspondence views — they are the quadratic term in the node
  count, and an assembly preview has no use for them;
- `detail` defaults to `"summary"`, so the per-column resolutions come back only
  when asked for;
- the result is *split* so its bulky half can be dropped from the live prompt
  while the validation ID, the covered set IDs, and the verdict stay. That split
  had to be right in the first version, because a result schema is recorded in
  trajectories the moment the tool ships.
"""

from __future__ import annotations

from collections.abc import Sequence

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.schemas import (
    MAX_SPLIT_COGNATE_CONCEPTS,
    AssemblyDetail,
    AssemblyProvenanceConceptSummary,
    AssemblyProvenanceSummary,
    ConditionedClaimDiagnostic,
    CyclicColumnCoordinate,
    DisjointUnitComponent,
    MissedProtoNeighborCount,
    PeripheralSpanSummary,
    SlicedPeripheralSpanSummary,
    SplitCognateConceptSummary,
    TestProtoAssemblyArgs,
    TestProtoAssemblyResult,
    UncommittedPatternSummary,
)
from cognate_reconstruction.agent.tools.errors import ToolInputError
from cognate_reconstruction.alignment.correspondence_sets import (
    one_reading_per_node,
)
from cognate_reconstruction.alignment.units import (
    describe_split_cognate_concepts,
    filter_lexicon_by_beam_top_k,
)
from cognate_reconstruction.agent.tools.inventory_evidence import (
    check_complementary_splits,
    column_bindings,
    expand_shared_claims,
    materialize_shared_claims,
    node_inventory,
    resolve_and_desugar_spec,
    verify_commitments,
    verify_restorations,
)
from cognate_reconstruction.schemas.alignment import CorrespondenceSet
from cognate_reconstruction.schemas.common import WorkbenchModel
from cognate_reconstruction.schemas.inventory import (
    CommitProtoInventoryArgs,
    CommittedProtoInventory,
    ProtoInventorySpec,
    ResiduePolicy,
)
from cognate_reconstruction.schemas.phoneme_classes import PhonemeClassDefinition
from cognate_reconstruction.schemas.traversal import EvidenceRelation, ReconstructionStep
from cognate_reconstruction.traversal.assembler import (
    ProtoInventoryAssembler,
    derive_branch_rules,
)
from cognate_reconstruction.traversal.assembly_provenance import (
    summarize_assembly_provenance,
)
from cognate_reconstruction.traversal.beam import make_leaf_beam
from cognate_reconstruction.schemas.evidence import digest, EVIDENCE_CONTRACT_VERSION

MAX_PROVENANCE_CONCEPTS = 12
MAX_PROVENANCE_PATTERNS = 15


def _validate_residue_policy(
    context: AgentContext,
    residue_policy: ResiduePolicy,
    residue_witness_child_id: str | None,
) -> None:
    if residue_policy is ResiduePolicy.RETAIN_FROM_WITNESS:
        if residue_witness_child_id is None:
            raise ToolInputError(
                "residue_policy 'retain_from_witness' needs a "
                "residue_witness_child_id",
                code="inactive-children",
                remediation=(
                    "Name the active child whose material is carried through "
                    "where no committed set explains a column. That is a "
                    "qualified witness choice, not proof of conservatism. "
                    "A witness gap emits nothing. Active children: "
                    + ", ".join(context.child_ids)
                ),
            )
        if residue_witness_child_id not in context.child_ids:
            raise ToolInputError(
                f"residue witness {residue_witness_child_id!r} is not an active "
                "child of this node",
                code="inactive-children",
                remediation="Active children: " + ", ".join(context.child_ids),
            )
    elif residue_witness_child_id is not None:
        raise ToolInputError(
            "residue_witness_child_id is only meaningful with residue_policy "
            "'retain_from_witness'",
            code="inactive-children",
            remediation=(
                "Under 'drop' an unexplained column contributes nothing, so "
                "there is no witness to name. Omit the field, or switch the "
                "policy."
            ),
        )


def _assemble_node_with_inventory(
    context: AgentContext,
    spec: ProtoInventorySpec,
    *,
    node_id: str,
    segmentation_overlay_id: str | None,
    concept_ids: tuple[str, ...] = (),
    summary: str = "assembly preview",
    anomalies: tuple = (),
) -> tuple[ReconstructionStep, CommittedProtoInventory, tuple[CorrespondenceSet, ...]]:
    inventory_sets, alignment_map = node_inventory(
        context,
        segmentation_overlay_id=segmentation_overlay_id,
        alignment_overlay_id=spec.alignment_overlay_id,
        unit_orders=spec.unit_orders,
    )
    recurrence_sets = tuple(inventory_sets.recurrence_patterns or inventory_sets.sets)
    submitted_shared = materialize_shared_claims(spec.shared_claims, inventory_sets)
    spec = expand_shared_claims(spec, inventory_sets)
    verify_commitments(context, spec.commitments, inventory_sets)
    check_complementary_splits(
        context,
        spec.commitments,
        alignment_map,
        residue_policy=spec.residue_policy,
        residue_witness_child_id=spec.residue_witness_child_id,
    )
    verify_restorations(context, spec.restorations, alignment_map, segmentation_overlay_id)
    verify_positions(spec, alignment_map)

    derived = derive_branch_rules(spec.commitments, context.child_ids)
    committed = CommittedProtoInventory(
        evidence_contract_version=EVIDENCE_CONTRACT_VERSION,
        approved_shared_claims=submitted_shared,
        derived_rules_scope="unscoped_view",
        evidence_revision=alignment_map.evidence_revision,
        column_bindings=column_bindings(alignment_map, context.child_ids),
        request=CommitProtoInventoryArgs(
            node_id=node_id,
            segmentation_overlay_id=segmentation_overlay_id,
            summary=summary,
            anomalies=anomalies,
            **dict(spec),
        ),
        proto_phonemes=tuple(
            sorted(
                {
                    item.proto_segment
                    for item in spec.commitments
                    if item.proto_segment is not None
                }
            )
        ),
        derived_rules=derived.rules,
        non_invertible_child_ids=derived.non_invertible_child_ids,
        phoneme_classes=spec.phoneme_classes,
    )
    selected = set(concept_ids)
    lexicons = []
    for child_id in context.child_ids:
        lexicon = context.lexicon(child_id, segmentation_overlay_id)
        lexicons.append(
            filter_lexicon_by_beam_top_k(lexicon, context.survey_child_beam_top_k)
        )
    beams = [make_leaf_beam(lexicon, beam_width=max(1, len(lexicon.forms) * 16))
             for lexicon in lexicons]
    if context.child_beams:
        from cognate_reconstruction.agent.reconstructor import _apply_overlay
        beams = [_apply_overlay(beam, context, segmentation_overlay_id)
                 for beam in context.child_beams]
    assembler = ProtoInventoryAssembler(
        beam_width=max((beam.beam_width for beam in beams), default=1),
        anchor_policy=context.anchor_policy,
        anchor_match_factor=getattr(context, "anchor_match_factor", 100.0),
        aligner=context.aligner,
        engine=context.rule_engine,
        semantic_cache=context.unit_alignment_cache,
        beam_policy=context.beam_policy,
    )
    step = assembler.reconstruct(
        node_id,
        tuple(beams),
        inventory=committed,
        anchors=context.active_anchors,
        overrides=context.alignment_overrides(spec.alignment_overlay_id),
    )
    _verify_active_span_dispositions(spec, step, selected_concepts=selected)
    firing_records = tuple(getattr(assembler, "last_conditioned_firing_records", ()))
    cyclic_columns = tuple(getattr(assembler, "last_cyclic_columns", ()))
    if selected:
        if firing_records:
            firing_records = _scoped_firing_records(
                context,
                committed,
                alignment_map,
                step,
                assembler,
                selected,
            )
        cyclic_columns = tuple(
            (cid, col_idx)
            for cid, col_idx in cyclic_columns
            if cid in selected
        )
        reports = tuple(r for r in step.assembly_reports if r.concept_id in selected)
        columns = sum(r.column_count for r in reports)
        unaccounted = sum(r.unaccounted_column_count for r in reports)
        step = step.model_copy(update={
            "output_beam": step.output_beam.model_copy(update={"distributions": tuple(
                d for d in step.output_beam.distributions if d.concept_id in selected)}),
            "assembly_reports": reports,
            "diagnostics": step.diagnostics.model_copy(update={
                "assembled_column_count": columns, "unaccounted_column_count": unaccounted,
                "unaccounted_column_rate": unaccounted / columns if columns else 0.0,
                "concepts_available": len(selected),
                "cross_branch_assembly_rate": sum(r.cross_branch_assembled for r in reports) / len(reports) if reports else 0.0}),
        })
    return step, committed, recurrence_sets, firing_records, cyclic_columns


def _scoped_firing_records(
    context: AgentContext,
    committed: CommittedProtoInventory,
    alignment_map,
    step: ReconstructionStep,
    assembler: ProtoInventoryAssembler,
    selected: set[str],
) -> tuple:
    """Recompute conditioned firing records restricted strictly to `selected` concepts."""
    from cognate_reconstruction.traversal.assembler import (
        _aggregate_firing_records,
        build_plan,
        resolve_columns,
    )

    plan = build_plan(
        context.child_ids,
        committed.request.commitments,
        residue_policy=committed.request.residue_policy,
        residue_witness_child_id=committed.request.residue_witness_child_id,
        residue_dispositions=committed.request.residue_dispositions,
        span_dispositions=getattr(committed.request, "span_dispositions", ()),
        restorations=committed.request.restorations,
        overrides=context.alignment_overrides(committed.request.alignment_overlay_id),
        inventory=committed,
    )
    aln_by_id = {aln.alignment_id: aln for aln in alignment_map.alignments}
    ev_col_by_id = {
        col.column_id: col
        for aln in alignment_map.alignments
        for col in aln.evidence_columns
    }
    fallback_map = getattr(assembler, "_fallback_concept_firing", {}) or {}
    scoped_records: list = []
    seen_concepts: set[str] = set()
    for report in step.assembly_reports:
        if report.concept_id not in selected:
            continue
        seen_concepts.add(report.concept_id)
        aln = aln_by_id.get(report.alignment_id)
        if aln is not None:
            by_var = {
                m.variety_id: m.aligned_segments for m in aln.members if not m.is_anchor
            }
            width = max((len(seg) for seg in by_var.values()), default=0)
            if width == 0:
                continue
            rows = tuple(
                by_var.get(child_id, (None,) * width) for child_id in context.child_ids
            )
            ev_cols = aln.evidence_columns
        elif report.columns:
            rows = tuple(
                tuple(
                    col.reflexes[idx] if idx < len(col.reflexes) else None
                    for col in report.columns
                )
                for idx in range(len(context.child_ids))
            )
            ev_cols = tuple(
                ev_col_by_id[col.evidence_column_id]
                for col in report.columns
                if col.evidence_column_id is not None
                and col.evidence_column_id in ev_col_by_id
            )
            if len(ev_cols) != len(report.columns):
                ev_cols = ()
        else:
            continue
        _, stats = resolve_columns(
            rows,
            report.concept_id,
            plan,
            evidence_columns=ev_cols,
        )
        scoped_records.extend(stats.firing_records)
    for cid in sorted(selected - seen_concepts):
        fb = fallback_map.get(cid)
        if fb is not None:
            scoped_records.extend(fb[0])
    return _aggregate_firing_records(scoped_records)


def assemble_node(
    context: AgentContext,
    spec: ProtoInventorySpec,
    *,
    node_id: str,
    segmentation_overlay_id: str | None,
    concept_ids: tuple[str, ...] = (),
    summary: str = "assembly preview",
    anomalies: tuple = (),
) -> tuple[ReconstructionStep, CommittedProtoInventory]:
    """Run the assembler over this node's own forms under a proposed inventory.

    Shared by the preview and the commit so the number a session reads before it
    commits and the number the artifact records cannot disagree — the same
    argument `traversal/convergence.py` makes for the measure it replaced.

    The child beams here are the children's *reported* forms, one candidate each,
    rather than their full reconstructed beams. That is the right evidence for a
    preview — it answers "what does this inventory say about the lexicon in front
    of me", which is the question a session is asking — and it has to be the same
    reduction the survey applies, or the preview would align columns the set IDs
    were not derived from and report residue that the real step will not see. The
    real parent beam is built later by `agent/reconstructor.py` from the actual
    child beams, where every retained candidate is a tuple to assemble.
    """
    step, committed, _recurrence_sets, _firing_records, _cyclic_columns = (
        _assemble_node_with_inventory(
            context,
            spec,
            node_id=node_id,
            segmentation_overlay_id=segmentation_overlay_id,
            concept_ids=concept_ids,
            summary=summary,
            anomalies=anomalies,
        )
    )
    return step, committed


def held_out_unaccounted_column_rate(
    context: AgentContext,
    spec: ProtoInventorySpec,
    *,
    node_id: str,
    segmentation_overlay_id: str | None,
) -> float | None:
    """The committed inventory, on the concepts this node never reasoned about.

    The direct analogue of `held_out_convergence_rate`, and it catches what that
    was added for: an inventory fitted to five concepts explains nothing on the
    concepts it never saw. Reported, never enforced — a narrowly evidenced
    inventory is meant to *look* poor here, not to be forbidden.
    """
    held_out = context.concept_split.held_out_concept_ids
    if not held_out or not (spec.commitments or spec.shared_claims):
        return None
    step, _committed = assemble_node(
        context,
        spec,
        node_id=node_id,
        segmentation_overlay_id=segmentation_overlay_id,
        concept_ids=tuple(held_out),
        summary="held-out evaluation",
    )
    return step.diagnostics.unaccounted_column_rate


def _conditioning_dsl(conditioning: object) -> str | None:
    if conditioning is None:
        return None
    if isinstance(conditioning, str):
        text = conditioning.strip()
        return text or None
    to_dsl = getattr(conditioning, "to_dsl", None)
    if callable(to_dsl):
        return str(to_dsl())
    left = getattr(conditioning, "left", None)
    right = getattr(conditioning, "right", None)
    word_initial = bool(getattr(conditioning, "word_initial", False))
    word_final = bool(getattr(conditioning, "word_final", False))
    left_parts = ["#"] if word_initial else []
    if left is not None:
        left_parts.extend(getattr(left, "tokens", ()))
    right_parts = list(getattr(right, "tokens", ())) if right is not None else []
    if word_final:
        right_parts.append("#")
    left_str = " ".join(left_parts)
    right_str = " ".join(right_parts)
    if left_str and right_str:
        return f"{left_str} _ {right_str}"
    if left_str:
        return f"{left_str} _"
    if right_str:
        return f"_ {right_str}"
    return None


def _build_conditioned_claim_diagnostics(
    committed: CommittedProtoInventory,
    spec: ProtoInventorySpec,
    step: ReconstructionStep,
    firing_records: Sequence[object],
    cyclic_columns: Sequence[tuple[str, int]],
    *,
    context: AgentContext | None = None,
    segmentation_overlay_id: str | None = None,
) -> tuple[ConditionedClaimDiagnostic, ...] | None:
    conditioned_shared = [
        claim
        for claim in committed.approved_shared_claims
        if claim.conditioning is not None
    ]
    conditioned_local = [
        item
        for item in spec.commitments
        if item.conditioning is not None
    ]
    unique_cyclic_pairs = sorted(set(cyclic_columns))
    if not conditioned_shared and not conditioned_local and not unique_cyclic_pairs:
        return None

    cyclic_reflexes_by_coord: dict[tuple[str, int], tuple[str | None, ...]] = {}
    if unique_cyclic_pairs:
        cyclic_pair_set = set(unique_cyclic_pairs)
        for report in step.assembly_reports:
            for col in (*report.columns, *report.unmatched_columns):
                coord = (report.concept_id, col.column_index)
                if coord in cyclic_pair_set:
                    cyclic_reflexes_by_coord[coord] = tuple(col.reflexes)

    records_by_exact_key: dict[tuple[str, str, str | None], list[object]] = {}
    records_by_set_seg: dict[tuple[str, str | None], list[object]] = {}
    for rec in firing_records:
        set_id = getattr(rec, "set_id")
        cond_dsl = getattr(rec, "conditioning_dsl")
        proto_seg = getattr(rec, "proto_segment")
        records_by_exact_key.setdefault((set_id, cond_dsl, proto_seg), []).append(rec)
        records_by_set_seg.setdefault((set_id, proto_seg), []).append(rec)

    reflexes_by_set_id: dict[str, tuple[str | None, ...]] = {
        item.set_id: tuple(item.reflexes) for item in committed.request.commitments
    }

    entries: list[
        tuple[
            str,
            str,
            str | None,
            int,
            int,
            dict[tuple[str, str], int],
            set[tuple[str | None, ...]],
        ]
    ] = []
    shared_member_keys: set[tuple[str, str, str | None]] = set()

    for claim in conditioned_shared:
        cond_dsl = _conditioning_dsl(claim.conditioning)
        if cond_dsl is None:
            continue
        matched_total = 0
        pattern_total = 0
        missed_counts: dict[tuple[str, str], int] = {}
        member_reflexes: set[tuple[str | None, ...]] = set()
        for set_id in claim.member_set_ids or ():
            if set_id in reflexes_by_set_id:
                member_reflexes.add(reflexes_by_set_id[set_id])
            shared_member_keys.add((set_id, cond_dsl, claim.proto_segment))
            matched_recs = records_by_exact_key.get(
                (set_id, cond_dsl, claim.proto_segment), []
            )
            if not matched_recs and "$" in cond_dsl:
                matched_recs = records_by_set_seg.get(
                    (set_id, claim.proto_segment), []
                )
            for rec in matched_recs:
                shared_member_keys.add(
                    (set_id, getattr(rec, "conditioning_dsl"), claim.proto_segment)
                )
                matched_total += int(getattr(rec, "matched_columns", 0))
                pattern_total += int(getattr(rec, "total_columns", 0))
                for side, proto_tok, cnt in getattr(rec, "missed_neighbors", ()):
                    key = (str(side), str(proto_tok))
                    missed_counts[key] = missed_counts.get(key, 0) + int(cnt)
        entries.append(
            (
                claim.pattern_id,
                cond_dsl,
                claim.proto_segment,
                matched_total,
                pattern_total,
                missed_counts,
                member_reflexes,
            )
        )

    for item in conditioned_local:
        cond_dsl = _conditioning_dsl(item.conditioning)
        if cond_dsl is None:
            continue
        if (item.set_id, cond_dsl, item.proto_segment) in shared_member_keys:
            continue
        matched_total = 0
        pattern_total = 0
        missed_counts = {}
        member_reflexes = {tuple(item.reflexes)}
        for rec in records_by_exact_key.get(
            (item.set_id, cond_dsl, item.proto_segment), []
        ):
            matched_total += int(getattr(rec, "matched_columns", 0))
            pattern_total += int(getattr(rec, "total_columns", 0))
            for side, proto_tok, cnt in getattr(rec, "missed_neighbors", ()):
                key = (str(side), str(proto_tok))
                missed_counts[key] = missed_counts.get(key, 0) + int(cnt)
        entries.append(
            (
                item.set_id,
                cond_dsl,
                item.proto_segment,
                matched_total,
                pattern_total,
                missed_counts,
                member_reflexes,
            )
        )

    if not entries:
        return None

    matched_cyclic: set[tuple[str, int]] = set()
    per_entry_cyclic: list[list[tuple[str, int]]] = [[] for _ in entries]
    for idx, entry in enumerate(entries):
        member_reflexes = entry[6]
        for coord in unique_cyclic_pairs:
            col_reflexes = cyclic_reflexes_by_coord.get(coord)
            if col_reflexes is not None and col_reflexes in member_reflexes:
                per_entry_cyclic[idx].append(coord)
                matched_cyclic.add(coord)
    unmatched_cyclic = [c for c in unique_cyclic_pairs if c not in matched_cyclic]
    if unmatched_cyclic:
        # Scope deleted-concept cyclic coordinates strictly to conditioned claims
        # whose member reflexes actually participate in that cyclic concept,
        # instead of broadcasting onto unrelated conditioned claims.
        concept_reflexes: dict[str, set[tuple[str | None, ...]]] = {}
        if context is not None:
            try:
                _inv, aln_map = node_inventory(
                    context,
                    segmentation_overlay_id=segmentation_overlay_id,
                    alignment_overlay_id=spec.alignment_overlay_id,
                    unit_orders=spec.unit_orders,
                )
                unmatched_concepts = {cid for cid, _ in unmatched_cyclic}
                for aln in aln_map.alignments:
                    if aln.concept_id not in unmatched_concepts:
                        continue
                    by_var = {
                        m.variety_id: m.aligned_segments
                        for m in aln.members
                        if not m.is_anchor
                    }
                    width = max((len(seg) for seg in by_var.values()), default=0)
                    c_refs = concept_reflexes.setdefault(aln.concept_id, set())
                    for col_idx in range(width):
                        c_refs.add(
                            tuple(
                                by_var[cid][col_idx]
                                if cid in by_var and col_idx < len(by_var[cid])
                                else None
                                for cid in spec.child_node_ids
                            )
                        )
            except Exception:
                concept_reflexes = {}
        for idx, entry in enumerate(entries):
            member_reflexes = entry[6]
            relevant = [
                coord
                for coord in unmatched_cyclic
                if (
                    coord[0] not in concept_reflexes
                    or bool(concept_reflexes[coord[0]] & member_reflexes)
                )
            ]
            if relevant:
                per_entry_cyclic[idx] = sorted(
                    set(per_entry_cyclic[idx]) | set(relevant)
                )

    diagnostics: list[ConditionedClaimDiagnostic] = []
    for idx, (
        target_id,
        cond_dsl,
        proto_segment,
        matched_total,
        pattern_total,
        missed_counts,
        _member_reflexes,
    ) in enumerate(entries):
        top_missed = tuple(
            MissedProtoNeighborCount(side=side, proto_token=proto_tok, count=cnt)
            for (side, proto_tok), cnt in sorted(
                missed_counts.items(),
                key=lambda kv: (-kv[1], kv[0][0], kv[0][1]),
            )[:8]
        )
        cyclic_coords = tuple(
            CyclicColumnCoordinate(concept_id=cid, column_index=col_idx)
            for cid, col_idx in per_entry_cyclic[idx]
        )
        diagnostics.append(
            ConditionedClaimDiagnostic(
                target_id=target_id,
                conditioning=cond_dsl,
                proto_segment=proto_segment,
                matched_columns=matched_total,
                total_pattern_columns=pattern_total,
                missed_proto_neighbors=top_missed,
                cyclic_columns=cyclic_coords,
            )
        )
    return tuple(diagnostics) if diagnostics else None


def assembly_result(
    call_id: str,
    step: ReconstructionStep,
    committed: CommittedProtoInventory,
    spec: ProtoInventorySpec,
    *,
    segmentation_overlay_id: str | None,
    detail: AssemblyDetail,
    context: AgentContext | None = None,
    recurrence_sets: Sequence[CorrespondenceSet] = (),
    concept_ids: Sequence[str] = (),
    conditioned_firing_records: Sequence[object] = (),
    cyclic_columns: Sequence[tuple[str, int]] = (),
    active_phoneme_classes: tuple[PhonemeClassDefinition, ...] | None = None,
    phoneme_class_warnings: tuple[str, ...] | None = None,
) -> TestProtoAssemblyResult:
    from cognate_reconstruction.agent.tools.commit_reconstruction import inventory_commit_requirements
    missing = inventory_commit_requirements(committed.request.commitments)
    derived = derive_branch_rules(committed.request.commitments, tuple(spec.child_node_ids))

    assembly_provenance: AssemblyProvenanceSummary | None = None
    if context is not None and "assembly_provenance" in context.report_extensions:
        resolved_recurrence = recurrence_sets
        if not resolved_recurrence:
            inventory_sets, _alignment_map = node_inventory(
                context,
                segmentation_overlay_id=segmentation_overlay_id,
                alignment_overlay_id=spec.alignment_overlay_id,
                unit_orders=spec.unit_orders,
            )
            resolved_recurrence = (
                inventory_sets.recurrence_patterns or inventory_sets.sets
            )
        outgroup_lexicons = tuple(
            context.evidence_lexicon(item.node_id, None)
            for item in context.evidence
            if item.relation == EvidenceRelation.OUTGROUP
        )
        provenance = summarize_assembly_provenance(
            step.assembly_reports,
            tuple(spec.child_node_ids),
            recurrence_sets=resolved_recurrence,
            max_concepts=MAX_PROVENANCE_CONCEPTS,
            max_patterns=MAX_PROVENANCE_PATTERNS,
            outgroup_lexicons=outgroup_lexicons,
        )
        selected_provenance = list(provenance.concepts)
        concept_total = provenance.concept_total
        seen_concept_ids = {item.concept_id for item in selected_provenance}
        extra_peripheral = [
            item
            for item in provenance.all_concepts
            if item.concept_id not in seen_concept_ids
            and getattr(item, "peripheral_spans", ())
        ]
        if extra_peripheral:
            selected_provenance.extend(extra_peripheral)
            selected_provenance.sort(
                key=lambda item: (
                    -len(getattr(item, "peripheral_spans", ())),
                    -len(
                        set(item.uncommitted_emitted_columns)
                        | set(item.single_witness_columns)
                    ),
                    not item.has_single_clade_passthrough,
                    item.concept_id,
                )
            )
            selected_provenance = selected_provenance[:MAX_PROVENANCE_CONCEPTS]
        assembly_provenance = AssemblyProvenanceSummary(
            concepts=tuple(
                AssemblyProvenanceConceptSummary(
                    concept_id=item.concept_id,
                    emitted_column_count=item.emitted_column_count,
                    active_child_count=item.active_child_count,
                    uncommitted_emitted_columns=item.uncommitted_emitted_columns,
                    single_witness_columns=item.single_witness_columns,
                    peripheral_single_witness_columns=item.peripheral_single_witness_columns,
                    peripheral_spans=tuple(
                        PeripheralSpanSummary(
                            peripheral_span_id=span.peripheral_span_id,
                            position=span.position,
                            witness_child_id=span.witness_child_id,
                            column_indices=span.column_indices,
                            segments=span.segments,
                            currently_emitted=span.currently_emitted,
                            outgroup_available=span.outgroup_available,
                            outgroup_attested=span.outgroup_attested,
                            outgroup_matching_node_ids=span.outgroup_matching_node_ids,
                            outgroup_matching_forms=span.outgroup_matching_forms,
                        )
                        for span in getattr(item, "peripheral_spans", ())
                    ),
                    best_witness_coverage=item.best_witness_coverage,
                )
                for item in selected_provenance
            ),
            concept_total=concept_total,
            uncommitted_patterns=tuple(
                UncommittedPatternSummary(
                    reflexes=item.reflexes,
                    set_id=item.set_id,
                    concept_count=item.concept_count,
                    column_count=item.column_count,
                    emitted_column_count=item.emitted_column_count,
                    example_concept_ids=item.example_concept_ids,
                )
                for item in provenance.uncommitted_patterns
            ),
            pattern_total=provenance.pattern_total,
            sliced_peripheral_spans=tuple(
                SlicedPeripheralSpanSummary(
                    concept_id=span.concept_id,
                    peripheral_span_id=span.peripheral_span_id,
                    position=span.position,
                    witness_child_id=span.witness_child_id,
                    span_column_indices=span.span_column_indices,
                    committed_column_indices=span.committed_column_indices,
                    uncommitted_column_indices=span.uncommitted_column_indices,
                    committed_set_ids=span.committed_set_ids,
                    segments=span.segments,
                )
                for span in getattr(provenance, "sliced_peripheral_spans", ())
            ),
        )

    split_cognate_concepts: tuple[SplitCognateConceptSummary, ...] | None = None
    split_cognate_concept_count: int | None = None
    if context is not None:
        active_lexicons = tuple(
            context.evidence_lexicon(node_id, segmentation_overlay_id)
            for node_id in spec.child_node_ids
        )
        split_infos, split_total = describe_split_cognate_concepts(
            active_lexicons,
            spec.child_node_ids,
            concept_ids=concept_ids or None,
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

    reports = step.assembly_reports
    if detail in (AssemblyDetail.SUMMARY, AssemblyDetail.DELTA_AND_RESIDUALS):
        reports = tuple(
            report.model_copy(
                update={
                    "columns": (),
                    "unmatched_columns": tuple(
                        column.model_copy(update={"source_positions": ()})
                        for column in report.unmatched_columns
                    ),
                }
            )
            for report in reports
        )
    diagnostics = step.diagnostics
    return TestProtoAssemblyResult(
        executable=True,
        commit_ready=not missing,
        missing_commit_requirements=missing,
        witness_evidence_digest=context_evidence_digest(context) if context is not None else None,
        derived_rules_scope=committed.derived_rules_scope,
        evidence_revision=committed.evidence_revision,
        hypothesis_digest=hypothesis_digest(spec, segmentation_overlay_id),
        work=step.diagnostics.assembly_work,
        validation_call_id=call_id,
        covered_set_ids=tuple(
            dict.fromkeys(item.set_id for item in committed.request.commitments)
        ),
        unaccounted_column_rate=diagnostics.unaccounted_column_rate or 0.0,
        cross_branch_assembly_rate=diagnostics.cross_branch_assembly_rate or 0.0,
        ambiguous_columns=tuple(
            column
            for report in step.assembly_reports
            for column in report.columns
            if column.competing_choices or column.competing_set_ids
        ),
        assembled_concept_count=len(step.assembly_reports),
        segmentation_overlay_id=segmentation_overlay_id,
        alignment_overlay_id=spec.alignment_overlay_id,
        residue_policy=spec.residue_policy,
        concepts=reports,
        derived_rules=committed.derived_rules,
        non_invertible_child_ids=committed.non_invertible_child_ids,
        unconditioned_context_child_ids=derived.unconditioned_context_child_ids,
        boundary_change_child_ids=derived.boundary_change_child_ids,
        unspellable_reflex_child_ids=derived.unspellable_reflex_child_ids,
        assembly_provenance=assembly_provenance,
        split_cognate_concepts=split_cognate_concepts,
        split_cognate_concept_count=split_cognate_concept_count,
        conditioned_claim_diagnostics=_build_conditioned_claim_diagnostics(
            committed,
            spec,
            step,
            conditioned_firing_records,
            cyclic_columns,
            context=context,
            segmentation_overlay_id=segmentation_overlay_id,
        ),
        active_phoneme_classes=(
            active_phoneme_classes if active_phoneme_classes else None
        ),
        phoneme_class_warnings=(
            phoneme_class_warnings if phoneme_class_warnings else None
        ),
    )


def test_proto_assembly(
    raw_arguments: WorkbenchModel,
    context: AgentContext,
    call_id: str,
) -> TestProtoAssemblyResult:
    arguments = TestProtoAssemblyArgs.model_validate(raw_arguments)
    resolved_seg = context.resolve_overlay_id(arguments.segmentation_overlay_id)
    resolved_aln = context.resolve_alignment_overlay_id(arguments.alignment_overlay_id)
    if (
        resolved_seg != arguments.segmentation_overlay_id
        or resolved_aln != arguments.alignment_overlay_id
    ):
        arguments = arguments.model_copy(
            update={
                "segmentation_overlay_id": resolved_seg,
                "alignment_overlay_id": resolved_aln,
            }
        )
    _validate_residue_policy(
        context, arguments.residue_policy, arguments.residue_witness_child_id
    )
    available = {form.concept_id for form in context.all_forms}
    unknown = sorted(set(arguments.concept_ids) - available)
    if unknown:
        raise ToolInputError(
            f"no form at this node carries concepts: {unknown}",
            code="empty-scope",
            remediation=(
                "list_concepts reports every concept the active children "
                "attest. Omit concept_ids to assemble all of them."
            ),
        )
    raw_spec = ProtoInventorySpec(
        child_node_ids=context.child_ids,
        alignment_overlay_id=arguments.alignment_overlay_id,
        commitments=arguments.commitments,
        shared_claims=arguments.shared_claims,
        residue_policy=arguments.residue_policy,
        residue_witness_child_id=arguments.residue_witness_child_id,
        residue_dispositions=arguments.residue_dispositions,
        span_dispositions=arguments.span_dispositions,
        restorations=arguments.restorations,
        unit_orders=arguments.unit_orders,
        phoneme_classes=arguments.phoneme_classes,
    )
    spec, registry, pc_warnings = resolve_and_desugar_spec(
        context,
        raw_spec,
        segmentation_overlay_id=arguments.segmentation_overlay_id,
    )
    step, committed, recurrence_sets, firing_records, cyclic_columns = (
        _assemble_node_with_inventory(
            context,
            spec,
            node_id=context.node_id,
            segmentation_overlay_id=arguments.segmentation_overlay_id,
            concept_ids=arguments.concept_ids,
        )
    )
    if context.phoneme_class_mode == "model":
        context.latest_model_phoneme_classes = spec.phoneme_classes
    result = assembly_result(
        call_id,
        step,
        committed,
        spec,
        segmentation_overlay_id=arguments.segmentation_overlay_id,
        detail=arguments.detail,
        context=context,
        recurrence_sets=recurrence_sets,
        concept_ids=arguments.concept_ids,
        conditioned_firing_records=firing_records,
        cyclic_columns=cyclic_columns,
        active_phoneme_classes=registry.definitions or None,
        phoneme_class_warnings=pc_warnings or None,
    )
    from cognate_reconstruction.agent.tools.stored_hypothesis import (
        _drop_residue_commit_issue,
        _prior_witness_hypothesis,
    )

    drop_issue = _drop_residue_commit_issue(
        context,
        spec,
        segmentation_overlay_id=arguments.segmentation_overlay_id,
        scoped_result=(result if not arguments.concept_ids else None),
        allow_high_drop_residue=arguments.allow_high_drop_residue,
        prior_witness=_prior_witness_hypothesis(context),
    )
    if drop_issue is not None:
        result = result.model_copy(
            update={
                "commit_ready": False,
                "missing_commit_requirements": (
                    *result.missing_commit_requirements,
                    drop_issue,
                ),
            }
        )
    context.assembly_validations[call_id] = result
    if arguments.detail is AssemblyDetail.DELTA_AND_RESIDUALS:
        from cognate_reconstruction.agent.schemas import TestProtoAssemblyDeltaPreview

        preview = TestProtoAssemblyDeltaPreview.model_construct(
            **{
                field_name: getattr(result, field_name)
                for field_name in TestProtoAssemblyResult.model_fields
            }
        )
        preview._delta_base_data = None
        preview._delta_base_hypothesis_id = None
        return preview
    return result


def hypothesis_digest(spec, segmentation_overlay_id):
    fields = ("shared_claims", "commitments", "residue_policy", "residue_witness_child_id",
              "residue_dispositions", "restorations", "unit_orders", "alignment_overlay_id")
    value = spec.model_dump(mode="json", include=set(fields))
    if getattr(spec, "span_dispositions", ()):
        value["span_dispositions"] = sorted(
            (item.model_dump(mode="json") for item in spec.span_dispositions),
            key=lambda item: (item["concept_id"], item["peripheral_span_id"]),
        )
    if getattr(spec, "phoneme_classes", ()):
        value["phoneme_classes"] = sorted(
            (item.model_dump(mode="json") for item in spec.phoneme_classes),
            key=lambda item: item["class_id"],
        )
    # Commitment order has no linguistic meaning; freeze the actual claims.
    value["commitments"] = sorted(value["commitments"], key=digest)
    for claim in value["shared_claims"]:
        if claim.get("member_set_ids") is not None:
            claim["member_set_ids"] = sorted(claim["member_set_ids"])
        excludes = sorted(claim.get("exclude_set_ids") or ())
        if excludes:
            claim["exclude_set_ids"] = excludes
        else:
            claim.pop("exclude_set_ids", None)
    value["shared_claims"] = sorted(value["shared_claims"], key=digest)
    return digest([value, segmentation_overlay_id])


def context_evidence_digest(context):
    """Freeze supplementary witnesses/anchors as well as the active-column revision."""
    return digest([context.anchor_policy.value,
        [item.model_dump(mode="json") for item in context.evidence],
        [item.model_dump(mode="json") for item in context.active_anchors]])


def verify_positions(spec, alignment_map):
    for item, index, named in [
        *((d, d.column_index, d.evidence_column_id) for d in spec.residue_dispositions),
        *((r, r.before_column_index, r.before_evidence_column_id) for r in spec.restorations),
    ]:
        unit_id = getattr(item, "unit_id", None)
        relevant = [
            a
            for a in alignment_map.alignments
            if a.concept_id == item.concept_id
            and (
                unit_id is None
                or any(c.unit_id == unit_id for c in a.evidence_columns)
            )
        ]
        ids = {a.evidence_columns[index].column_id for a in relevant if index < len(a.evidence_columns)}
        append_alignments = [a for a in relevant if index == len(a.evidence_columns)]
        append = bool(append_alignments)
        append_end_ids = {
            a.evidence_columns[-1].column_id
            for a in append_alignments
            if a.evidence_columns
        }
        if named is not None and named not in ids:
            raise ToolInputError("position names a stale or unrelated evidence column", code="alignment-failed",
                remediation="Use evidence_column_id/before_evidence_column_id from a full preview under these exact overlays and analysis.")
        if named is None and (
            len(ids) > 1
            or (append and ids)
            or (append and unit_id is None and len(append_end_ids) > 1)
        ):
            raise ToolInputError("position index is ambiguous across candidate analyses", code="alignment-failed",
                remediation="Name evidence_column_id for a disposition or before_evidence_column_id/unit_id for a restoration from the full preview; token equality and column numbers do not select provenance.")
        if not ids and not (append and hasattr(item, "before_column_index")):
            raise ToolInputError("position is outside the current evidence", code="alignment-failed",
                remediation="Inspect this concept with a full preview and use its exact column IDs/indices.")
    if getattr(spec, "span_dispositions", ()):
        from cognate_reconstruction.traversal.assembly_provenance import (
            identify_peripheral_spans,
        )

        alignments_by_concept: dict[str, list] = {}
        for alignment in alignment_map.alignments:
            alignments_by_concept.setdefault(alignment.concept_id, []).append(alignment)

        for disposition in spec.span_dispositions:
            concept_alignments = alignments_by_concept.get(disposition.concept_id)
            if not concept_alignments:
                raise ToolInputError(
                    f"span_disposition references concept {disposition.concept_id!r} "
                    "which is absent from the active alignments",
                    code="unknown-peripheral-span",
                    remediation=(
                        "Target peripheral_span_id values surfaced in "
                        "assembly_provenance.peripheral_spans for concepts in the active alignment."
                    ),
                )
            matched_spans = []
            candidate_ids: set[str] = set()
            for aln in concept_alignments:
                by_var = {
                    m.variety_id: m.aligned_segments
                    for m in aln.members
                    if not m.is_anchor
                }
                width = len(aln.members[0].aligned_segments) if aln.members else 0
                raw_reflexes = tuple(
                    tuple(
                        by_var[cid][col_idx]
                        if cid in by_var and col_idx < len(by_var[cid])
                        else None
                        for cid in spec.child_node_ids
                    )
                    for col_idx in range(width)
                )
                non_gap_indices = tuple(
                    col_idx
                    for col_idx, refs in enumerate(raw_reflexes)
                    if any(seg is not None for seg in refs)
                )
                reflexes_by_col = tuple(raw_reflexes[i] for i in non_gap_indices)
                ev_col_ids = (
                    tuple(
                        aln.evidence_columns[i].column_id
                        for i in non_gap_indices
                        if i < len(aln.evidence_columns)
                    )
                    if aln.evidence_columns
                    else None
                )
                unit_ids = (
                    tuple(
                        aln.evidence_columns[i].unit_id
                        for i in non_gap_indices
                        if i < len(aln.evidence_columns)
                    )
                    if aln.evidence_columns
                    else None
                )
                spans = identify_peripheral_spans(
                    disposition.concept_id,
                    spec.child_node_ids,
                    reflexes_by_col,
                    evidence_column_ids=ev_col_ids,
                    unit_ids=unit_ids,
                    resolved_by_column=None,
                )
                for span in spans:
                    candidate_ids.add(span.peripheral_span_id)
                    if span.peripheral_span_id == disposition.peripheral_span_id:
                        matched_spans.append((span, non_gap_indices))

            if not matched_spans:
                valid_list = sorted(candidate_ids)
                raise ToolInputError(
                    f"unknown peripheral_span_id {disposition.peripheral_span_id!r} "
                    f"for concept {disposition.concept_id!r}",
                    code="unknown-peripheral-span",
                    remediation=(
                        f"Valid peripheral_span_id(s) for {disposition.concept_id!r}: {valid_list}"
                        if valid_list
                        else f"Concept {disposition.concept_id!r} has no peripheral single-witness spans."
                    ),
                )

            for span, non_gap_indices in matched_spans:
                span_indices = set(span.column_indices) | {
                    non_gap_indices[idx]
                    for idx in span.column_indices
                    if idx < len(non_gap_indices)
                }
                span_ev_ids = {
                    cid for cid in span.evidence_column_ids if cid is not None
                }
                for rd in spec.residue_dispositions:
                    if rd.concept_id != disposition.concept_id:
                        continue
                    conflicts = (
                        rd.evidence_column_id in span_ev_ids
                        if (rd.evidence_column_id is not None and span_ev_ids)
                        else rd.column_index in span_indices
                    )
                    if conflicts:
                        raise ToolInputError(
                            f"concept {disposition.concept_id!r} has both a SpanDisposition "
                            f"({disposition.peripheral_span_id}) and an overlapping ResidueDisposition "
                            f"(column {rd.evidence_column_id or rd.column_index})",
                            code="conflicting-disposition",
                            remediation=(
                                "Remove the overlapping ResidueDisposition or drop the SpanDisposition "
                                "so each peripheral span column has at most one disposition."
                            ),
                        )


def _verify_active_span_dispositions(
    spec: ProtoInventorySpec,
    step: ReconstructionStep,
    *,
    selected_concepts: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Reject any SpanDisposition that matched 0 columns on the winning assembly tuple."""
    span_dispositions = getattr(spec, "span_dispositions", ())
    if not span_dispositions:
        return
    from cognate_reconstruction.traversal.assembly_provenance import (
        identify_peripheral_spans,
    )

    reports_by_concept = {report.concept_id: report for report in step.assembly_reports}
    for disposition in span_dispositions:
        if selected_concepts and disposition.concept_id not in selected_concepts:
            continue
        report = reports_by_concept.get(disposition.concept_id)
        if report is None:
            raise ToolInputError(
                f"span_disposition {disposition.peripheral_span_id!r} for concept "
                f"{disposition.concept_id!r} matched 0 columns because the concept "
                "was not assembled on the winning tuple",
                code="unknown-peripheral-span",
                remediation=(
                    f"Drop span_disposition {disposition.peripheral_span_id!r} for "
                    f"{disposition.concept_id!r} or adjust commitments/residue policy."
                ),
            )
        cols = report.columns
        spans = identify_peripheral_spans(
            disposition.concept_id,
            spec.child_node_ids,
            tuple(col.reflexes for col in cols),
            evidence_column_ids=tuple(col.evidence_column_id for col in cols),
            unit_ids=tuple(col.unit_id for col in cols),
            resolved_by_column=None,
        )
        matched_active = False
        active_ids: list[str] = []
        for span in spans:
            has_residue_col = any(
                idx < len(cols)
                and cols[idx].resolved_by in ("residue_policy", "residue_disposition")
                for idx in span.column_indices
            )
            if has_residue_col:
                active_ids.append(span.peripheral_span_id)
            if span.peripheral_span_id == disposition.peripheral_span_id and any(
                idx < len(cols) and cols[idx].resolved_by == "residue_disposition"
                for idx in span.column_indices
            ):
                matched_active = True
        if not matched_active:
            valid_list = sorted(set(active_ids))
            raise ToolInputError(
                f"span_disposition {disposition.peripheral_span_id!r} for concept "
                f"{disposition.concept_id!r} is orphaned (matched 0 columns on the "
                "winning assembly tuple)",
                code="unknown-peripheral-span",
                remediation=(
                    f"Valid active peripheral_span_id(s) for {disposition.concept_id!r}: {valid_list}"
                    if valid_list
                    else f"Concept {disposition.concept_id!r} has no active uncommitted "
                    "peripheral spans on the winning tuple; drop this span_disposition."
                ),
            )


__all__ = [
    "assemble_node",
    "assembly_result",
    "held_out_unaccounted_column_rate",
    "test_proto_assembly",
]
