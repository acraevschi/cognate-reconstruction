"""Workspace contact engines: incremental borrowing quarantine, loan stratum & semantic shifts.

Provides:
- ``mark_borrowing``: immediate ``donor="?"`` quarantine, non-exclusive ``suspect`` watchlist,
  reversible ``inherited`` rollback, and in-place ``b*`` stratum refinement with localized
  ``units-v3`` Merkle re-binding touching only ``form.concept_id``.
- ``check_loan_stratum``: read-only forward-engine diagnostic sweeping donor rule stages and
  recipient rule entry points ``(p, q)`` plus ``MarginalSegmentProfile`` exotic-segment signals.
- ``link_semantic_shift``: cross-concept cognate cluster unification (``s*`` -> ``cg*``) tracking
  ``root_concept_candidates`` + ``preferred_root_concept_id`` with localized ``units-v3`` re-binding.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, NoReturn

from cognate_reconstruction.alignment.short_ids import (
    WorkspaceIdAllocator,
    is_cognate_cluster_id,
)
from cognate_reconstruction.forward.synthesizer import (
    ResolvedNodeForm,
    resolve_leaf_active_forms,
    resolve_node_forms,
)
from cognate_reconstruction.phonology.conservatism import (
    MarginalSegmentProfile,
    compute_child_conservatism_reports,
    compute_marginal_segment_profiles,
)
from cognate_reconstruction.evaluation.metrics import normalized_edit_distance
from cognate_reconstruction.phonology.features import (
    reattach_standalone_stress_tokens,
    sequence_feature_ned,
)
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.contact import (
    BorrowingStatus,
    CheckLoanStratumResult,
    LinkSemanticShiftResult,
    LoanStratumCandidate,
    MarkBorrowingResult,
)
from cognate_reconstruction.schemas.workspace import (
    BorrowingAnnotation,
    CognateClusterState,
    OrderedSoundRule,
    SemanticShiftLink,
    WorkspaceSnapshot,
)

if TYPE_CHECKING:
    from cognate_reconstruction.workspace.state import FamilyWorkspace


def _raise_tool_error(
    message: str,
    *,
    code: str,
    remediation: str | None = None,
) -> NoReturn:
    from cognate_reconstruction.agent.error_codes import ToolInputError

    raise ToolInputError(message, code=code, remediation=remediation)


def _lineage_path_from_root(snap: WorkspaceSnapshot, node_id: str) -> list[str]:
    """Return ordered node path ``['Root', ..., node_id]``."""
    rev: list[str] = []
    cur: str | None = node_id
    seen: set[str] = set()
    while cur is not None and cur not in seen:
        seen.add(cur)
        rev.append(cur)
        node = snap.nodes.get(cur)
        if node is None:
            break
        cur = node.parent_id
    rev.reverse()
    return rev


def _lineage_rules(
    snap: WorkspaceSnapshot,
    node_id: str,
) -> tuple[tuple[str, OrderedSoundRule], ...]:
    """Return ordered ``((edge_key, rule), ...)`` from ``Root`` down to ``node_id``."""
    path = _lineage_path_from_root(snap, node_id)
    out: list[tuple[str, OrderedSoundRule]] = []
    for idx in range(len(path) - 1):
        edge_key = f"{path[idx]}->{path[idx + 1]}"
        for rule in snap.branch_rules.get(edge_key, ()):
            out.append((edge_key, rule))
    return tuple(out)


def _compile_rules(
    engine: ForwardRuleEngine,
    rules: Sequence[OrderedSoundRule],
) -> tuple[Any, ...]:
    compiled: list[Any] = []
    for r in rules:
        try:
            compiled.append(
                engine.parse(
                    r.dsl,
                    operation=r.operation,
                    rule_id=r.rule_id,
                    tier=r.tier,
                    notes=r.notes,
                )
            )
        except ValueError:
            continue
    return tuple(compiled)


def _phonetic(segments: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        unicodedata.normalize("NFC", t)
        for t in segments
        if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
    )


def _is_close_colexified_cognate(a: Sequence[str], b: Sequence[str]) -> bool:
    """Return True when two same-taxon forms are phonetically close colexifications."""
    pa = _phonetic(a)
    pb = _phonetic(b)
    if not pa or not pb:
        return False
    if pa == pb:
        return True
    if len(pa) < 2 or len(pb) < 2:
        return False
    feat_ned = sequence_feature_ned(pa, pb)
    if feat_ned > 0.18:
        return False
    if feat_ned <= 0.10:
        return True
    return normalized_edit_distance(pa, pb) <= 0.60


# ---------------------------------------------------------------------------
# 1. mark_borrowing (Class A2; rationale key #1; in-place stratum updates)
# ---------------------------------------------------------------------------


def mark_borrowing(
    workspace: FamilyWorkspace,
    *,
    rationale: str,
    form_id: str,
    status: BorrowingStatus = "borrowed",
    donor: str = "?",
    after_rule: str | None = None,
    before_rule: str | None = None,
    stratum_label: str | None = None,
) -> MarkBorrowingResult:
    """Quarantine, watchlist, update in-place, or clear borrowing metadata on ``form_id``."""
    snap = workspace.current_snapshot
    form_id = workspace.resolve_form_ref(form_id)
    form = workspace.forms_by_id[form_id]

    recipient_taxon = form.taxon_id
    concept_id = form.concept_id

    # Validate donor lineage
    if donor not in {"?", "EXT_SUBSTRATE"}:
        if donor not in snap.nodes:
            valid_donors = sorted(
                nid
                for nid in snap.nodes
                if nid != recipient_taxon and nid != "Root"
            )
            _raise_tool_error(
                f"Unknown donor {donor!r} in mark_borrowing; must be '?', 'EXT_SUBSTRATE', "
                f"or a valid workspace node_id (e.g. {valid_donors[:8]}).",
                code="invalid-borrowing-argument",
                remediation="Use '?', 'EXT_SUBSTRATE', or an active leaf/clade node_id != recipient.",
            )
        if donor == recipient_taxon:
            _raise_tool_error(
                f"Form {form_id!r} in taxon {recipient_taxon!r} cannot have donor={donor!r} (self-borrowing).",
                code="invalid-borrowing-argument",
                remediation="Specify a distinct donor node_id, 'EXT_SUBSTRATE', or '?'.",
            )
        donor_node = snap.nodes[donor]
        if not donor_node.is_leaf and recipient_taxon in workspace.descendant_leaves(donor):
            _raise_tool_error(
                f"Taxon {recipient_taxon!r} descends from {donor!r}; cannot mark an ancestor as a borrowing donor.",
                code="invalid-borrowing-argument",
                remediation="Specify a non-ancestor donor node_id, 'EXT_SUBSTRATE', or '?'.",
            )

    # Validate after_rule / before_rule against recipient (and donor) rule lineages.
    rec_lineage = _lineage_rules(snap, recipient_taxon)
    rec_rule_ids = [r.rule_id for _, r in rec_lineage]
    rec_rule_index = {rid: idx for idx, rid in enumerate(rec_rule_ids)}
    donor_rule_ids: set[str] = set()
    if donor in snap.nodes:
        donor_rule_ids = {r.rule_id for _, r in _lineage_rules(snap, donor)}

    if after_rule is not None:
        allowed_after = set(rec_rule_ids) | donor_rule_ids
        if after_rule not in allowed_after:
            _raise_tool_error(
                f"Unknown after_rule {after_rule!r} on recipient ({recipient_taxon}) / donor ({donor}) lineage; "
                f"available rules: {sorted(allowed_after)}.",
                code="invalid-borrowing-argument",
                remediation="Pass an active rule_id on the recipient or donor lineage, or null.",
            )
    if before_rule is not None:
        if before_rule not in rec_rule_index:
            _raise_tool_error(
                f"Unknown before_rule {before_rule!r} on recipient lineage {recipient_taxon}; "
                f"available recipient rules: {rec_rule_ids}.",
                code="invalid-borrowing-argument",
                remediation="Pass an active rule_id on the recipient lineage that the loan underwent, or null.",
            )
    if (
        after_rule is not None
        and before_rule is not None
        and after_rule in rec_rule_index
        and before_rule in rec_rule_index
        and rec_rule_index[after_rule] >= rec_rule_index[before_rule]
    ):
        _raise_tool_error(
            f"Chronological bracket invalid on {recipient_taxon}: after_rule={after_rule!r} "
            f"(index {rec_rule_index[after_rule]}) must precede before_rule={before_rule!r} "
            f"(index {rec_rule_index[before_rule]}).",
            code="invalid-borrowing-argument",
            remediation="Ensure after_rule precedes before_rule in recipient branch chronology.",
        )

    existing = snap.borrowings.get(form_id)
    prev_status: BorrowingStatus | None = existing.status if existing is not None else None
    prev_donor: str | None = existing.donor if existing is not None else None

    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        rebind_affected_units_v3_maps,
        snapshot_affected_units_v3_maps,
    )

    pre_maps = snapshot_affected_units_v3_maps(workspace, {recipient_taxon})

    action_holder: list[Literal["created", "updated_in_place", "reverted_to_inherited"]] = []
    borrowing_id_holder: list[str | None] = []
    annotation_holder: list[BorrowingAnnotation | None] = []

    def _delta(prev_snap: WorkspaceSnapshot, alloc: WorkspaceIdAllocator) -> dict[str, Any]:
        next_borrowings = dict(prev_snap.borrowings)
        prev_ann = next_borrowings.get(form_id)
        next_rev = prev_snap.rev + 1

        if status == "inherited":
            if prev_ann is not None:
                del next_borrowings[form_id]
                borrowing_id_holder.clear()
                borrowing_id_holder.append(prev_ann.borrowing_id)
            else:
                borrowing_id_holder.clear()
                borrowing_id_holder.append(None)
            action_holder.clear()
            action_holder.append("reverted_to_inherited")
            annotation_holder.clear()
            annotation_holder.append(None)
        elif prev_ann is not None:
            # In-place update preserving compact b* ID and original created_at_rev!
            updated = BorrowingAnnotation(
                borrowing_id=prev_ann.borrowing_id,
                form_id=form_id,
                taxon_id=recipient_taxon,
                concept_id=concept_id,
                status=status,
                donor=donor,
                after_rule=after_rule,
                before_rule=before_rule,
                stratum_label=stratum_label,
                rationale=rationale,
                created_at_rev=prev_ann.created_at_rev,
                updated_at_rev=next_rev,
            )
            next_borrowings[form_id] = updated
            action_holder.clear()
            action_holder.append("updated_in_place")
            borrowing_id_holder.clear()
            borrowing_id_holder.append(updated.borrowing_id)
            annotation_holder.clear()
            annotation_holder.append(updated)
        else:
            b_id = alloc.next_borrowing_id()
            created = BorrowingAnnotation(
                borrowing_id=b_id,
                form_id=form_id,
                taxon_id=recipient_taxon,
                concept_id=concept_id,
                status=status,
                donor=donor,
                after_rule=after_rule,
                before_rule=before_rule,
                stratum_label=stratum_label,
                rationale=rationale,
                created_at_rev=next_rev,
                updated_at_rev=next_rev,
            )
            next_borrowings[form_id] = created
            action_holder.clear()
            action_holder.append("created")
            borrowing_id_holder.clear()
            borrowing_id_holder.append(b_id)
            annotation_holder.clear()
            annotation_holder.append(created)

        updates: dict[str, Any] = {"borrowings": next_borrowings}
        prev_was_borrowed = prev_ann is not None and prev_ann.status == "borrowed"
        now_is_borrowed = status == "borrowed"
        if prev_was_borrowed != now_is_borrowed and any(
            mp.language_id == recipient_taxon for mp in prev_snap.morpheme_patterns
        ):
            from cognate_reconstruction.workspace.lexical_repairs import (
                synchronize_morpheme_patterns_and_overlays,
            )

            synced_mps, synced_ov_id, synced_ovs = synchronize_morpheme_patterns_and_overlays(
                workspace,
                prev_snap=prev_snap,
                alloc=alloc,
                morpheme_patterns=prev_snap.morpheme_patterns,
                orthography_emendations=prev_snap.orthography_emendations,
                borrowings=next_borrowings,
                base_active_overlay_id=prev_snap.active_segmentation_overlay_id,
                base_segmentation_overlays=prev_snap.segmentation_overlays,
            )
            updates["morpheme_patterns"] = synced_mps
            updates["active_segmentation_overlay_id"] = synced_ov_id
            updates["segmentation_overlays"] = synced_ovs
        return updates

    stratum_parts: list[str] = []
    if after_rule:
        stratum_parts.append(f"after={after_rule}")
    if before_rule:
        stratum_parts.append(f"before={before_rule}")
    if stratum_label:
        stratum_parts.append(stratum_label)
    stratum_desc = ",".join(stratum_parts) if stratum_parts else "unspecified"

    summary_text = (
        f"mark_borrowing {form_id} ({recipient_taxon}, {concept_id}): "
        f"status={status}, donor={donor}, stratum={stratum_desc}."
    )
    commit = workspace.commit_mutation(
        "mark_borrowing",
        rationale,
        _delta,
        summary=summary_text,
    )

    rebind_summary = rebind_affected_units_v3_maps(workspace, pre_maps)

    after_snap = workspace.current_snapshot
    taxon_q = sum(
        1
        for b in after_snap.borrowings.values()
        if b.taxon_id == recipient_taxon and b.status == "borrowed"
    )
    taxon_u = sum(
        1
        for b in after_snap.borrowings.values()
        if b.taxon_id == recipient_taxon and b.status == "borrowed" and b.donor == "?"
    )
    total_u = sum(
        1
        for b in after_snap.borrowings.values()
        if b.status == "borrowed" and b.donor == "?"
    )

    b_id_out = borrowing_id_holder[0] if borrowing_id_holder else None
    act_out = action_holder[0] if action_holder else "created"
    ann_out = annotation_holder[0] if annotation_holder else None

    return MarkBorrowingResult(
        rev=commit.rev,
        action=act_out,
        borrowing_id=b_id_out,
        form_id=form_id,
        taxon_id=recipient_taxon,
        concept_id=concept_id,
        borrowing_status=status,
        previous_status=prev_status,
        donor=donor,
        previous_donor=prev_donor,
        after_rule=after_rule,
        before_rule=before_rule,
        stratum_label=stratum_label,
        annotation=ann_out,
        taxon_quarantined_loan_count=taxon_q,
        taxon_unresolved_donor_count=taxon_u,
        total_unresolved_donors=total_u,
        rebind_summary=rebind_summary,
        summary=(
            f"{b_id_out or form_id} ({act_out}): {form_id} status={status}, "
            f"donor={donor}, stratum={stratum_desc}; "
            f"taxon_quarantined={taxon_q}, unresolved_donors={total_u}."
        ),
        board_delta=commit.board_delta,
    )


# ---------------------------------------------------------------------------
# 2. check_loan_stratum (read-only Class C; NO rationale)
# ---------------------------------------------------------------------------


def check_loan_stratum(
    workspace: FamilyWorkspace,
    *,
    form_id: str,
    candidate_donor_ids: Sequence[str] = (),
) -> CheckLoanStratumResult:
    """Run ``ForwardRuleEngine`` across donor stages & recipient rule prefixes ``(p, q)`` + exotic segments."""
    snap = workspace.current_snapshot
    form_id = workspace.resolve_form_ref(form_id)
    form = workspace.forms_by_id[form_id]

    recipient_taxon = form.taxon_id
    concept_id = form.concept_id

    # Resolve target form active segments WITH exclude_borrowed=False so diagnostic works
    # both before and after mark_borrowing(status="borrowed", donor="?").
    rec_forms_map, _ = resolve_leaf_active_forms(
        workspace,
        recipient_taxon,
        concept_ids=(concept_id,),
        exclude_borrowed=False,
        apply_morpheme_patterns=True,
    )
    resolved_target = next(
        (rf for rf in rec_forms_map.get(concept_id, []) if rf.form_id == form_id),
        None,
    )
    observed_phon = (
        resolved_target.phonetic_segments
        if resolved_target is not None
        else _phonetic(form.segments)
    )

    # Resolve candidate donor node IDs
    if candidate_donor_ids:
        donors: list[str] = []
        for did in candidate_donor_ids:
            if did not in snap.nodes:
                _raise_tool_error(
                    f"Unknown candidate_donor_id {did!r} in check_loan_stratum.",
                    code="unknown-node",
                    remediation=f"Choose valid node_ids from {sorted(snap.nodes)}.",
                )
            if did == recipient_taxon:
                _raise_tool_error(
                    f"candidate_donor_ids cannot include recipient taxon {recipient_taxon!r}.",
                    code="invalid-borrowing-argument",
                    remediation="Omit recipient taxon from candidate_donor_ids.",
                )
            dnode = snap.nodes[did]
            if not dnode.is_leaf and recipient_taxon in workspace.descendant_leaves(did):
                _raise_tool_error(
                    f"candidate_donor_ids cannot include ancestor {did!r} of recipient {recipient_taxon!r}.",
                    code="invalid-borrowing-argument",
                    remediation="Supply non-ancestor leaf or sister-clade node_ids.",
                )
            if did not in donors:
                donors.append(did)
    else:
        donors = [
            nid
            for nid in sorted(snap.nodes)
            if nid != recipient_taxon
            and nid != "Root"
            and (
                snap.nodes[nid].is_leaf
                or (
                    recipient_taxon not in workspace.descendant_leaves(nid)
                    and nid in snap.node_proto_lexicons
                )
            )
        ]

    # Collect recipient lineage rules & compile
    rec_lineage = _lineage_rules(snap, recipient_taxon)
    rec_rule_objs = tuple(r for _, r in rec_lineage)
    rec_rule_ids = tuple(r.rule_id for r in rec_rule_objs)

    # Gather all visible tokens across active leaf forms for ForwardRuleEngine inventory
    forms_by_taxon_for_marginal: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    inv_tokens: set[str] = set(observed_phon)
    for tid in sorted(workspace.taxa_by_id):
        lf_map, _ = resolve_leaf_active_forms(
            workspace, tid, exclude_borrowed=False, apply_morpheme_patterns=True
        )
        entries: list[tuple[str, tuple[str, ...]]] = []
        for cid, flist in sorted(lf_map.items()):
            for rf in flist:
                phon = rf.phonetic_segments
                entries.append((cid, phon))
                inv_tokens.update(phon)
        forms_by_taxon_for_marginal[tid] = entries

    phoneme_classes = (
        {
            cls_spec.class_id: cls_spec.members
            for cls_spec in workspace.wordlist_input.leaf_phoneme_classes.resolved_classes()
        }
        if workspace.wordlist_input.leaf_phoneme_classes is not None
        else None
    )
    engine = ForwardRuleEngine(
        phoneme_classes=phoneme_classes,
        candidate_inventory=sorted(inv_tokens),
    )
    compiled_rec = _compile_rules(engine, rec_rule_objs)
    m = len(compiled_rec)

    # Inherited baseline: cascade nearest committed ancestor proto-form (Root or parent) down recipient rules
    inherited_expected: tuple[str, ...] | None = None
    inherited_ned: float | None = None
    rec_path = _lineage_path_from_root(snap, recipient_taxon)
    for idx in range(len(rec_path) - 2, -1, -1):
        anc_id = rec_path[idx]
        proto_state = snap.node_proto_lexicons.get(anc_id)
        if proto_state is not None and concept_id in proto_state.proto_forms_by_concept:
            anc_segs = _phonetic(proto_state.proto_forms_by_concept[concept_id])
            sub_rules: list[OrderedSoundRule] = []
            for s_idx in range(idx, len(rec_path) - 1):
                sub_rules.extend(snap.branch_rules.get(f"{rec_path[s_idx]}->{rec_path[s_idx + 1]}", ()))
            sub_compiled = _compile_rules(engine, sub_rules)
            trace = engine.apply_cascade(sub_compiled, anc_segs, concept_id=concept_id)
            inherited_expected = _phonetic(trace.predicted_segments)
            inherited_ned = round(sequence_feature_ned(inherited_expected, observed_phon), 6)
            break

    # Exotic segment signals via MarginalSegmentProfile
    cons_reports = compute_child_conservatism_reports(
        {tid: [segs for _cid, segs in entries] for tid, entries in forms_by_taxon_for_marginal.items()}
    )
    all_marginals = compute_marginal_segment_profiles(
        forms_by_taxon_for_marginal,
        conservatism_reports=cons_reports,
    )
    obs_seg_set = set(observed_phon)
    exotic_signals = tuple(
        mp for mp in all_marginals if mp.segment in obs_seg_set
    )

    # Evaluate every candidate donor across donor stages (p) and recipient entry points (q)
    candidates_scored: list[tuple[tuple[float, int, int, str], LoanStratumCandidate]] = []

    for did in donors:
        donor_lineage = _lineage_rules(snap, did)
        donor_rule_objs = tuple(r for _, r in donor_lineage)
        compiled_donor = _compile_rules(engine, donor_rule_objs)
        donor_path = _lineage_path_from_root(snap, did)

        # Build donor stages: (stage_segments, donor_form_id, baked_in_donor_rule_ids, is_cascade_verified)
        stages: list[tuple[tuple[str, ...], str | None, tuple[str, ...], bool]] = []

        # Compute cascade-verified donor rules from Root (or nearest committed ancestor) when available
        # so vacuous donor rules (e.g. E2 q>χ on *pita) are NOT blindly reported as baked in.
        verified_full_donor_applied: tuple[str, ...] | None = None
        root_proto = snap.node_proto_lexicons.get("Root")
        if compiled_donor and root_proto is not None and concept_id in root_proto.proto_forms_by_concept:
            r_segs = _phonetic(root_proto.proto_forms_by_concept[concept_id])
            dt_full = engine.apply_cascade(compiled_donor, r_segs, concept_id=concept_id)
            verified_full_donor_applied = tuple(st.rule_id for st in dt_full.steps if st.applied)

        # 1. Surface / committed forms of donor node itself
        d_forms_map, _ = resolve_node_forms(
            workspace,
            did,
            concept_ids=(concept_id,),
            exclude_borrowed=True,
            apply_morpheme_patterns=True,
        )
        d_forms: list[ResolvedNodeForm] = list(d_forms_map.get(concept_id, []))
        if not d_forms and snap.nodes[did].is_leaf:
            d_forms_all, _ = resolve_leaf_active_forms(
                workspace, did, concept_ids=(concept_id,), exclude_borrowed=False, apply_morpheme_patterns=True
            )
            d_forms = list(d_forms_all.get(concept_id, []))

        baked_all = tuple(r.rule_id for r in donor_rule_objs)
        for df in d_forms:
            phon = df.phonetic_segments
            if phon:
                if verified_full_donor_applied is not None:
                    stages.append((phon, df.form_id, verified_full_donor_applied, True))
                else:
                    stages.append((phon, df.form_id, baked_all, False))

        # 2. Intermediate donor rule prefixes p = 0..k from Root/ancestor proto-form if committed
        for anc_idx in range(len(donor_path) - 2, -1, -1):
            anc_id = donor_path[anc_idx]
            proto_state = snap.node_proto_lexicons.get(anc_id)
            if proto_state is None or concept_id not in proto_state.proto_forms_by_concept:
                continue
            anc_segs = _phonetic(proto_state.proto_forms_by_concept[concept_id])
            # Rules from anc_id down to did
            sub_d_rules: list[OrderedSoundRule] = []
            for s_idx in range(anc_idx, len(donor_path) - 1):
                sub_d_rules.extend(
                    snap.branch_rules.get(f"{donor_path[s_idx]}->{donor_path[s_idx + 1]}", ())
                )
            sub_compiled_d = _compile_rules(engine, sub_d_rules)
            # Evaluate every prefix p = 0..len(sub_compiled_d)
            for p in range(len(sub_compiled_d) + 1):
                d_trace = engine.apply_cascade(
                    sub_compiled_d[:p], anc_segs, concept_id=concept_id
                )
                stage_phon = _phonetic(d_trace.predicted_segments)
                baked = tuple(st.rule_id for st in d_trace.steps if st.applied)
                stages.append((stage_phon, f"{anc_id}:{concept_id}:p{p}", baked, True))
            break

        if not stages:
            continue

        # Deduplicate identical donor stages: strictly prefer cascade-verified applied rules
        # over blind baked_all, and prefer observed donor form IDs when equally verified!
        dedup_stages: dict[tuple[str, ...], tuple[str | None, tuple[str, ...], bool]] = {}
        for s_phon, s_fid, s_baked, s_verified in stages:
            prev = dedup_stages.get(s_phon)
            if prev is None:
                dedup_stages[s_phon] = (s_fid, s_baked, s_verified)
                continue
            prev_fid, prev_baked, prev_verified = prev
            cand_rank = (
                1 if s_verified else 0,
                1 if (s_fid in workspace.forms_by_id or (s_fid is not None and not s_fid.endswith(":p0"))) else 0,
                1 if s_fid in workspace.forms_by_id else 0,
                len(s_baked),
            )
            prev_rank = (
                1 if prev_verified else 0,
                1 if (prev_fid in workspace.forms_by_id or (prev_fid is not None and not prev_fid.endswith(":p0"))) else 0,
                1 if prev_fid in workspace.forms_by_id else 0,
                len(prev_baked),
            )
            if cand_rank > prev_rank:
                dedup_stages[s_phon] = (s_fid, s_baked, s_verified)

        # For each donor stage, sweep ALL recipient entry points q = 0..m
        best_for_donor: tuple[tuple[float, int, int], LoanStratumCandidate] | None = None
        for stage_phon, (stage_fid, stage_baked, _stage_verified) in dedup_stages.items():
            q_results: list[tuple[int, float, bool, tuple[str, ...], tuple[str, ...]]] = []
            for q in range(m + 1):
                # Loan enters recipient AFTER compiled_rec[:q] and BEFORE compiled_rec[q:]
                r_trace = engine.apply_cascade(
                    compiled_rec[q:], stage_phon, concept_id=concept_id
                )
                pred_phon = _phonetic(r_trace.predicted_segments)
                ned = round(sequence_feature_ned(pred_phon, observed_phon), 6)
                exact = pred_phon == observed_phon
                undergone = tuple(st.rule_id for st in r_trace.steps if st.applied)
                q_results.append((q, ned, exact, pred_phon, undergone))

            best_ned = min(item[1] for item in q_results)
            optimal = [item for item in q_results if item[1] <= best_ned + 1e-9]
            q_earliest = min(item[0] for item in optimal)
            q_latest = max(item[0] for item in optimal)

            # Tightest proven bracket:
            # - after_rule: last rule before q_earliest (entering before it worsens fit -> PROVEN skipped)
            # - before_rule: first rule at q_latest (entering after it worsens fit -> PROVEN undergone)
            suggested_after = rec_rule_ids[q_earliest - 1] if q_earliest > 0 else None
            suggested_before = rec_rule_ids[q_latest] if q_latest < m else None

            # Also list every recipient rule before q_earliest that would have mutated stage_phon
            skipped_proven: list[str] = []
            for r_idx in range(q_earliest):
                step = engine.apply_rule(compiled_rec[r_idx], stage_phon, form_id=form_id)
                if step.applied:
                    skipped_proven.append(compiled_rec[r_idx].rule_id)
            if suggested_after and suggested_after not in skipped_proven:
                skipped_proven.append(suggested_after)

            # Representative optimal entry point (q_earliest gives undergone rules)
            rep = next(item for item in optimal if item[0] == q_earliest)
            _, rep_ned, rep_exact, rep_pred, rep_undergone = rep

            baked_report = stage_baked

            expl = (
                f"Donor {did} stage '{''.join(stage_phon)}' -> predicted '{''.join(rep_pred)}' "
                f"vs observed '{''.join(observed_phon)}' (BIPA NED={rep_ned:.3f}"
                + (", EXACT" if rep_exact else "")
                + ")"
                + (f"; donor rules baked in={list(baked_report)}" if baked_report else "")
                + (f"; skipped recipient rules={skipped_proven}" if skipped_proven else "")
                + (f"; undergone recipient rules={list(rep_undergone)}" if rep_undergone else "")
                + f"; stratum bracket=({suggested_after or 'start'}, {suggested_before or 'end'})."
            )
            cand_obj = LoanStratumCandidate(
                donor_id=did,
                donor_form_id=stage_fid,
                donor_stage_segments=stage_phon,
                predicted_recipient_segments=rep_pred,
                feature_ned=rep_ned,
                exact_match=rep_exact,
                donor_rules_baked_in=baked_report,
                recipient_rules_skipped=tuple(skipped_proven),
                recipient_rules_undergone=rep_undergone,
                suggested_after_rule=suggested_after,
                suggested_before_rule=suggested_before,
                explanation=expl,
            )
            # Prefer lowest NED, then observed donor leaf form, then more skipped/baked evidence
            score_key = (
                rep_ned,
                0 if (stage_fid in workspace.forms_by_id) else 1,
                -len(baked_report),
            )
            if best_for_donor is None or score_key < best_for_donor[0]:
                best_for_donor = (score_key, cand_obj)

        if best_for_donor is not None:
            sc_key, cand_obj = best_for_donor
            candidates_scored.append(((sc_key[0], sc_key[1], sc_key[2], did), cand_obj))

    candidates_scored.sort(key=lambda item: item[0])
    ranked_candidates = tuple(item[1] for item in candidates_scored[:10])

    # Determine top suggestion (checking substrate hints when no internal donor fits well)
    has_substrate_hint = any(
        mp.classification == "loan_or_substrate_hint" for mp in exotic_signals
    )
    suggested_donor = "?"
    suggested_after: str | None = None
    suggested_before: str | None = None
    if ranked_candidates:
        top = ranked_candidates[0]
        if top.feature_ned <= 0.20 or (
            inherited_ned is not None and top.feature_ned + 0.05 < inherited_ned
        ):
            suggested_donor = top.donor_id
            suggested_after = top.suggested_after_rule
            suggested_before = top.suggested_before_rule
        elif has_substrate_hint:
            suggested_donor = "EXT_SUBSTRATE"
    elif has_substrate_hint:
        suggested_donor = "EXT_SUBSTRATE"

    summary = (
        f"check_loan_stratum({form_id}='{''.join(observed_phon)}'): "
        f"suggested_donor={suggested_donor}, "
        f"after_rule={suggested_after}, before_rule={suggested_before}, "
        f"candidates={len(ranked_candidates)}, exotic_signals={len(exotic_signals)}."
    )
    return CheckLoanStratumResult(
        rev=workspace.rev,
        form_id=form_id,
        recipient_taxon_id=recipient_taxon,
        concept_id=concept_id,
        observed_segments=observed_phon,
        recipient_lineage_rules=rec_rule_ids,
        inherited_expected_segments=inherited_expected,
        inherited_feature_ned=inherited_ned,
        candidates=ranked_candidates,
        exotic_segment_signals=exotic_signals,
        suggested_donor=suggested_donor,
        suggested_after_rule=suggested_after,
        suggested_before_rule=suggested_before,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# 3. link_semantic_shift (Class A2; rationale key #1; cross-concept cg* merge)
# ---------------------------------------------------------------------------


def link_semantic_shift(
    workspace: FamilyWorkspace,
    *,
    rationale: str,
    source_concept_id: str,
    target_concept_id: str,
    linked_form_ids: Sequence[str],
    target_cognate_cluster_id: str | None = None,
    proposed_root_proto_form: Sequence[str] | None = None,
    root_concept_candidates: Sequence[str],
    preferred_root_concept_id: str | None = None,
    shift_direction_rationale: str = "",
) -> LinkSemanticShiftResult:
    """Link cognate forms across two distinct concepts into a unified cross-concept ``cg*`` unit."""
    snap = workspace.current_snapshot
    valid_concepts = set(workspace.wordlist_input.concept_ids)

    if source_concept_id == target_concept_id:
        _raise_tool_error(
            f"link_semantic_shift requires distinct concepts, got {source_concept_id!r} for both.",
            code="invalid-semantic-shift",
            remediation="Pass two distinct concept_ids; for within-concept cognates use edit_cognate_clusters.",
        )
    for cname, cid in (("source_concept_id", source_concept_id), ("target_concept_id", target_concept_id)):
        if cid not in valid_concepts:
            _raise_tool_error(
                f"Unknown {cname} {cid!r} in link_semantic_shift.",
                code="invalid-semantic-shift",
                remediation="Supply valid concept_ids from WordlistInput.concept_ids.",
            )

    root_cands = tuple(dict.fromkeys(root_concept_candidates))
    if not root_cands:
        _raise_tool_error(
            "root_concept_candidates must contain at least 1 candidate concept_id.",
            code="invalid-semantic-shift",
            remediation="Include source_concept_id and/or target_concept_id in root_concept_candidates.",
        )
    unknown_roots = [c for c in root_cands if c not in valid_concepts]
    if unknown_roots:
        _raise_tool_error(
            f"Unknown concept_ids in root_concept_candidates: {unknown_roots}.",
            code="invalid-semantic-shift",
            remediation="Specify valid concept_ids from WordlistInput.concept_ids.",
        )
    if preferred_root_concept_id is not None and preferred_root_concept_id not in root_cands:
        _raise_tool_error(
            f"preferred_root_concept_id {preferred_root_concept_id!r} is not in "
            f"root_concept_candidates {list(root_cands)}.",
            code="invalid-semantic-shift",
            remediation="Choose preferred_root_concept_id from root_concept_candidates, or pass null.",
        )

    if len(linked_form_ids) < 2:
        _raise_tool_error(
            "link_semantic_shift requires at least 2 linked_form_ids.",
            code="invalid-semantic-shift",
            remediation="Provide >= 2 cognate form_ids spanning >= 2 taxa across both concepts.",
        )
    ordered_fids = tuple(workspace.resolve_form_ref(fid) for fid in linked_form_ids)
    if len(set(ordered_fids)) != len(ordered_fids):
        _raise_tool_error(
            f"Duplicate form_ids in linked_form_ids: {list(ordered_fids)}.",
            code="invalid-semantic-shift",
            remediation="List each form_id at most once.",
        )

    allowed_concepts = {source_concept_id, target_concept_id}
    touched_taxa: set[str] = set()
    seen_concepts: set[str] = set()
    for fid in ordered_fids:
        form = workspace.forms_by_id[fid]
        if form.concept_id not in allowed_concepts:
            _raise_tool_error(
                f"Form {fid!r} belongs to concept {form.concept_id!r}, outside "
                f"({source_concept_id!r}, {target_concept_id!r}).",
                code="invalid-semantic-shift",
                remediation="Every linked_form_id must belong to source_concept_id or target_concept_id.",
            )
        b_ann = snap.borrowings.get(fid)
        if b_ann is not None and b_ann.status == "borrowed":
            _raise_tool_error(
                f"Form {fid!r} is currently quarantined as borrowed ({b_ann.borrowing_id}); "
                "cannot include a quarantined loan in an inherited semantic shift.",
                code="invalid-semantic-shift",
                remediation="Revert borrowing status to 'inherited' first if this form is genuinely inherited.",
            )
        touched_taxa.add(form.taxon_id)
        seen_concepts.add(form.concept_id)

    if len(touched_taxa) < 2:
        _raise_tool_error(
            f"link_semantic_shift linked_form_ids must span >= 2 taxa, got {sorted(touched_taxa)}.",
            code="invalid-semantic-shift",
            remediation="Link cognate witnesses from at least 2 distinct taxa across the two concepts.",
        )
    if seen_concepts != allowed_concepts:
        _raise_tool_error(
            f"linked_form_ids must include at least one form from {source_concept_id!r} AND "
            f"at least one form from {target_concept_id!r}; got concepts {sorted(seen_concepts)}.",
            code="invalid-semantic-shift",
            remediation="Include witnesses from both concepts being linked.",
        )

    if target_cognate_cluster_id is not None:
        if (
            not is_cognate_cluster_id(target_cognate_cluster_id)
            or target_cognate_cluster_id not in snap.cognate_clusters
        ):
            _raise_tool_error(
                f"Unknown target_cognate_cluster_id {target_cognate_cluster_id!r} in link_semantic_shift.",
                code="unknown-cognate-cluster",
                remediation=(
                    "Pass an existing cluster ID from query_workspace_ledger(kind='cognate_clusters') "
                    "or omit target_cognate_cluster_id to mint/reuse one automatically."
                ),
            )

    norm_proto: tuple[str, ...] | None = (
        reattach_standalone_stress_tokens(proposed_root_proto_form)
        if proposed_root_proto_form is not None
        else None
    )
    if norm_proto is not None and len(norm_proto) == 0:
        _raise_tool_error(
            "proposed_root_proto_form must be non-empty when provided.",
            code="invalid-semantic-shift",
            remediation="Supply >= 1 proto-segments or pass null.",
        )

    # Also include all taxa holding forms in source_concept_id or target_concept_id for rebinding
    rebind_taxa = set(touched_taxa)
    for f in workspace.wordlist_input.forms:
        if f.concept_id in allowed_concepts:
            rebind_taxa.add(f.taxon_id)

    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        rebind_affected_units_v3_maps,
        snapshot_affected_units_v3_maps,
    )

    pre_maps = snapshot_affected_units_v3_maps(workspace, rebind_taxa)

    shift_holder: list[SemanticShiftLink] = []
    cluster_holder: list[CognateClusterState] = []

    def _delta(prev_snap: WorkspaceSnapshot, alloc: WorkspaceIdAllocator) -> dict[str, Any]:
        next_rev = prev_snap.rev + 1
        next_clusters = dict(prev_snap.cognate_clusters)

        # Choose destination cluster ID
        dest_cg_id = target_cognate_cluster_id
        if dest_cg_id is None:
            # Prefer an existing cluster that already contains a source_concept_id linked form
            src_fids = [
                fid for fid in ordered_fids if workspace.forms_by_id[fid].concept_id == source_concept_id
            ]
            for cg_k, cg_v in sorted(next_clusters.items()):
                if cg_v.concept_id == source_concept_id and any(f in cg_v.form_ids for f in src_fids):
                    dest_cg_id = cg_k
                    break
        if dest_cg_id is None:
            dest_cg_id = alloc.next_cognate_cluster_id()

        existing_dest = next_clusters.get(dest_cg_id)
        linked_set = set(ordered_fids)
        linked_fids_by_taxon: dict[str, list[str]] = {}
        for fid in ordered_fids:
            linked_fids_by_taxon.setdefault(workspace.forms_by_id[fid].taxon_id, []).append(fid)

        # Pull linked forms out of ALL other clusters (leaving unshifted lexical replacements separate!)
        for cg_k in list(next_clusters.keys()):
            if cg_k == dest_cg_id:
                continue
            cg_v = next_clusters[cg_k]
            rem = tuple(f for f in cg_v.form_ids if f not in linked_set)
            if len(rem) == len(cg_v.form_ids):
                continue
            if not rem:
                del next_clusters[cg_k]
            else:
                next_clusters[cg_k] = cg_v.model_copy(
                    update={"form_ids": rem, "updated_at_rev": next_rev}
                )

        # Merge linked_form_ids with any compatible non-overlapping existing members of dest_cg_id.
        # If dest_cg_id previously contained another form for a taxon already present in linked_form_ids:
        # - Keep it inside dest_cg_id when it is a phonetically close colexification of the same
        #   etymon in the other concept (calibrated BIPA feature NED <= 0.18);
        # - Otherwise split out the unshifted lexical replacement into its own separate cluster.
        merged_fids: list[str] = list(ordered_fids)
        if existing_dest is not None:
            for old_fid in existing_dest.form_ids:
                if old_fid in linked_set:
                    continue
                old_form = workspace.forms_by_id.get(old_fid)
                if old_form is None:
                    continue
                taxon_linked_fids = linked_fids_by_taxon.get(old_form.taxon_id)
                if taxon_linked_fids:
                    is_colexified = any(
                        workspace.forms_by_id[lfid].concept_id != old_form.concept_id
                        and _is_close_colexified_cognate(
                            old_form.segments,
                            workspace.forms_by_id[lfid].segments,
                        )
                        for lfid in taxon_linked_fids
                    )
                    if is_colexified:
                        merged_fids.append(old_fid)
                        continue
                    # Keep unshifted lexical replacement in its own separate cluster!
                    sep_cg_id = alloc.next_cognate_cluster_id()
                    next_clusters[sep_cg_id] = CognateClusterState(
                        cluster_id=sep_cg_id,
                        concept_id=old_form.concept_id,
                        form_ids=(old_fid,),
                        origin="agent_edited",
                        rationale=(
                            f"Separated unshifted lexical replacement {old_fid} when linking "
                            f"semantic shift {source_concept_id}<->{target_concept_id}."
                        ),
                        updated_at_rev=next_rev,
                    )
                else:
                    merged_fids.append(old_fid)

        # Anchor cross-concept alignment unit at preferred_root_concept_id if in {source, target}, else source_concept_id
        anchor_concept = (
            preferred_root_concept_id
            if preferred_root_concept_id in allowed_concepts
            else source_concept_id
        )
        merged_cluster = CognateClusterState(
            cluster_id=dest_cg_id,
            concept_id=anchor_concept,
            form_ids=tuple(dict.fromkeys(merged_fids)),
            origin="semantic_shift",
            rationale=rationale,
            updated_at_rev=next_rev,
        )
        next_clusters[dest_cg_id] = merged_cluster

        shift_id = alloc.next_semantic_shift_id()
        shift_link = SemanticShiftLink(
            shift_id=shift_id,
            source_concept_id=source_concept_id,
            target_concept_id=target_concept_id,
            linked_form_ids=ordered_fids,
            target_cognate_cluster_id=dest_cg_id,
            proposed_root_proto_form=norm_proto,
            root_concept_candidates=root_cands,
            preferred_root_concept_id=preferred_root_concept_id,
            shift_direction_rationale=shift_direction_rationale,
            rationale=rationale,
            created_at_rev=next_rev,
        )
        shift_holder.clear()
        shift_holder.append(shift_link)
        cluster_holder.clear()
        cluster_holder.append(merged_cluster)
        return {
            "cognate_clusters": next_clusters,
            "semantic_shifts": (*prev_snap.semantic_shifts, shift_link),
        }

    pref_txt = preferred_root_concept_id or "?"
    summary_text = (
        f"Linked semantic shift {source_concept_id}<->{target_concept_id} "
        f"({len(ordered_fids)} forms, root_candidates={list(root_cands)}, preferred={pref_txt})."
    )
    commit = workspace.commit_mutation(
        "link_semantic_shift",
        rationale,
        _delta,
        summary=summary_text,
    )
    rebind_summary = rebind_affected_units_v3_maps(workspace, pre_maps)
    shift_obj = shift_holder[0]
    cluster_obj = cluster_holder[0]

    return LinkSemanticShiftResult(
        rev=commit.rev,
        shift_id=shift_obj.shift_id,
        source_concept_id=source_concept_id,
        target_concept_id=target_concept_id,
        cognate_cluster_id=cluster_obj.cluster_id,
        linked_form_ids=ordered_fids,
        root_concept_candidates=root_cands,
        preferred_root_concept_id=preferred_root_concept_id,
        shift_link=shift_obj,
        merged_cluster=cluster_obj,
        rebind_summary=rebind_summary,
        summary=(
            f"{shift_obj.shift_id} -> {cluster_obj.cluster_id}: "
            f"{source_concept_id}<->{target_concept_id} ({len(ordered_fids)} forms, "
            f"root_candidates={list(root_cands)}, preferred={pref_txt})."
        ),
        board_delta=commit.board_delta,
    )


__all__ = [
    "check_loan_stratum",
    "link_semantic_shift",
    "mark_borrowing",
]
