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
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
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
    strip_stress_marks,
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
    recipient_node_id: str | None = None,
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

    # Normalize & validate optional clade-level recipient_node_id
    effective_recipient_node_id: str | None = None
    if recipient_node_id is not None:
        if recipient_node_id == recipient_taxon:
            effective_recipient_node_id = None
        else:
            if recipient_node_id not in snap.nodes:
                _raise_tool_error(
                    f"Unknown recipient_node_id {recipient_node_id!r} in mark_borrowing.",
                    code="unknown-node",
                    remediation=(
                        f"Specify an internal ancestor clade of {recipient_taxon!r} "
                        f"from {sorted(snap.nodes)} or omit recipient_node_id."
                    ),
                )
            if recipient_node_id == "Root":
                _raise_tool_error(
                    "recipient_node_id cannot be 'Root'; a borrowing must enter a non-Root clade or leaf.",
                    code="invalid-borrowing-argument",
                    remediation=(
                        f"Specify a non-Root internal ancestor clade of {recipient_taxon!r} "
                        "or omit recipient_node_id for a leaf-level borrowing."
                    ),
                )
            rec_clade_node = snap.nodes[recipient_node_id]
            if rec_clade_node.is_leaf or recipient_taxon not in workspace.descendant_leaves(
                recipient_node_id
            ):
                _raise_tool_error(
                    f"Form {form_id!r} (taxon {recipient_taxon!r}) does not descend from "
                    f"recipient_node_id={recipient_node_id!r}.",
                    code="invalid-borrowing-argument",
                    remediation=(
                        f"Specify an internal clade ancestor of {recipient_taxon!r} "
                        "or omit recipient_node_id."
                    ),
                )
            effective_recipient_node_id = recipient_node_id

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
        if effective_recipient_node_id is not None:
            clade_leaves = workspace.descendant_leaves(effective_recipient_node_id)
            donor_leaves = workspace.descendant_leaves(donor)
            if donor == effective_recipient_node_id:
                _raise_tool_error(
                    f"recipient_node_id={effective_recipient_node_id!r} cannot equal donor={donor!r}.",
                    code="invalid-borrowing-argument",
                    remediation="Specify a donor outside recipient_node_id, 'EXT_SUBSTRATE', or '?'.",
                )
            if clade_leaves <= donor_leaves:
                _raise_tool_error(
                    f"Donor {donor!r} is an ancestor of recipient_node_id={effective_recipient_node_id!r}.",
                    code="invalid-borrowing-argument",
                    remediation="Specify a non-ancestor donor outside recipient_node_id.",
                )
            if donor_leaves <= clade_leaves:
                _raise_tool_error(
                    f"Donor {donor!r} is a descendant of recipient_node_id={effective_recipient_node_id!r}.",
                    code="invalid-borrowing-argument",
                    remediation="Specify a donor outside recipient_node_id.",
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

    # Identify co-inherited clade sister forms in the same cognate cluster for auto-propagation
    sister_fids: list[str] = []
    if status == "borrowed" and effective_recipient_node_id is not None:
        clade_leaves_prop = workspace.descendant_leaves(effective_recipient_node_id)
        same_cluster_fids: set[str] = set()
        for cg in snap.cognate_clusters.values():
            if form_id in cg.form_ids:
                same_cluster_fids.update(cg.form_ids)
        for other_fid in sorted(same_cluster_fids):
            if other_fid == form_id:
                continue
            other_form = workspace.forms_by_id.get(other_fid)
            if other_form is None:
                continue
            if (
                other_form.concept_id == concept_id
                and other_form.taxon_id in clade_leaves_prop
                and other_form.witness_role != "relic_archaism"
            ):
                sister_fids.append(other_fid)

    # Identify co-propagated clade sister forms to revert when clearing an internal-clade loan.
    reverted_sister_fids: list[str] = []
    old_clade_recipient_id: str | None = None
    if (
        status == "inherited"
        and existing is not None
        and existing.recipient_node_id is not None
    ):
        old_rec_node = snap.nodes.get(existing.recipient_node_id)
        if old_rec_node is not None and not old_rec_node.is_leaf:
            old_clade_recipient_id = existing.recipient_node_id
            clade_leaves_revert = workspace.descendant_leaves(old_clade_recipient_id)
            for other_fid, other_ann in sorted(snap.borrowings.items()):
                if other_fid == form_id:
                    continue
                if other_ann.recipient_node_id != old_clade_recipient_id:
                    continue
                other_form = workspace.forms_by_id.get(other_fid)
                if (
                    other_form is not None
                    and other_form.concept_id == concept_id
                    and other_form.taxon_id in clade_leaves_revert
                ):
                    reverted_sister_fids.append(other_fid)

    rebind_taxa: set[str] = {recipient_taxon}
    if effective_recipient_node_id is not None:
        rebind_taxa.update(workspace.descendant_leaves(effective_recipient_node_id))
    if old_clade_recipient_id is not None:
        rebind_taxa.update(workspace.descendant_leaves(old_clade_recipient_id))
    for sfid in sister_fids:
        rebind_taxa.add(workspace.forms_by_id[sfid].taxon_id)
    for rfid in reverted_sister_fids:
        rebind_taxa.add(workspace.forms_by_id[rfid].taxon_id)

    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        rebind_affected_units_v3_maps,
        snapshot_affected_units_v3_maps,
    )

    pre_maps = snapshot_affected_units_v3_maps(workspace, rebind_taxa)

    action_holder: list[Literal["created", "updated_in_place", "reverted_to_inherited"]] = []
    borrowing_id_holder: list[str | None] = []
    annotation_holder: list[BorrowingAnnotation | None] = []

    def _delta(prev_snap: WorkspaceSnapshot, alloc: WorkspaceIdAllocator) -> dict[str, Any]:
        next_borrowings = dict(prev_snap.borrowings)
        prev_ann = next_borrowings.get(form_id)
        next_rev = prev_snap.rev + 1
        any_borrowed_status_changed = False

        if status == "inherited":
            if prev_ann is not None:
                if prev_ann.status == "borrowed":
                    any_borrowed_status_changed = True
                del next_borrowings[form_id]
                borrowing_id_holder.clear()
                borrowing_id_holder.append(prev_ann.borrowing_id)
            else:
                borrowing_id_holder.clear()
                borrowing_id_holder.append(None)
            for other_fid in reverted_sister_fids:
                prev_other = next_borrowings.pop(other_fid, None)
                if prev_other is not None and prev_other.status == "borrowed":
                    any_borrowed_status_changed = True
            action_holder.clear()
            action_holder.append("reverted_to_inherited")
            annotation_holder.clear()
            annotation_holder.append(None)
        elif prev_ann is not None:
            if (prev_ann.status == "borrowed") != (status == "borrowed"):
                any_borrowed_status_changed = True
            # In-place update preserving compact b* ID and original created_at_rev!
            updated = BorrowingAnnotation(
                borrowing_id=prev_ann.borrowing_id,
                form_id=form_id,
                taxon_id=recipient_taxon,
                concept_id=concept_id,
                status=status,
                donor=donor,
                recipient_node_id=effective_recipient_node_id,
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
            if status == "borrowed":
                any_borrowed_status_changed = True
            b_id = alloc.next_borrowing_id()
            created = BorrowingAnnotation(
                borrowing_id=b_id,
                form_id=form_id,
                taxon_id=recipient_taxon,
                concept_id=concept_id,
                status=status,
                donor=donor,
                recipient_node_id=effective_recipient_node_id,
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

        # Auto-propagate clade-level loan annotation to co-inherited sister forms under C
        for other_fid in sister_fids:
            other_form = workspace.forms_by_id[other_fid]
            prev_other = next_borrowings.get(other_fid)
            if prev_other is None or prev_other.status != "borrowed":
                any_borrowed_status_changed = True
            other_bid = prev_other.borrowing_id if prev_other is not None else alloc.next_borrowing_id()
            other_created_rev = prev_other.created_at_rev if prev_other is not None else next_rev
            next_borrowings[other_fid] = BorrowingAnnotation(
                borrowing_id=other_bid,
                form_id=other_fid,
                taxon_id=other_form.taxon_id,
                concept_id=concept_id,
                status="borrowed",
                donor=donor,
                recipient_node_id=effective_recipient_node_id,
                after_rule=after_rule,
                before_rule=before_rule,
                stratum_label=stratum_label,
                rationale=rationale,
                created_at_rev=other_created_rev,
                updated_at_rev=next_rev,
            )

        updates: dict[str, Any] = {"borrowings": next_borrowings}
        if any_borrowed_status_changed and any(
            mp.language_id in rebind_taxa for mp in prev_snap.morpheme_patterns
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
        recipient_node_id=effective_recipient_node_id,
        propagated_sister_form_ids=tuple(sister_fids),
        reverted_sister_form_ids=tuple(reverted_sister_fids),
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
            f"donor={donor}"
            + (
                f", recipient_node_id={effective_recipient_node_id}"
                if effective_recipient_node_id is not None
                else ""
            )
            + (
                f", propagated_sisters={sister_fids}"
                if sister_fids
                else ""
            )
            + (
                f", reverted_sisters={reverted_sister_fids}"
                if reverted_sister_fids
                else ""
            )
            + f", stratum={stratum_desc}; "
            f"taxon_quarantined={taxon_q}, unresolved_donors={total_u}."
        ),
        board_delta=commit.board_delta,
    )


# ---------------------------------------------------------------------------
# 2. check_loan_stratum (read-only Class C; NO rationale)
# ---------------------------------------------------------------------------


_LOAN_STRATUM_CACHE_MAXSIZE = 8


@dataclass
class _LoanStratumWorkspaceContext:
    """Revision-scoped cached data for ``check_loan_stratum``."""

    leaf_forms_all: dict[str, dict[str, list[ResolvedNodeForm]]]
    inv_tokens: frozenset[str]
    phoneme_classes: dict[str, tuple[str, ...]] | None
    engine: ForwardRuleEngine
    compiled_by_edge: dict[str, tuple[Any, ...]]
    all_marginals: tuple[MarginalSegmentProfile, ...]
    leaf_forms_excl: dict[str, dict[str, list[ResolvedNodeForm]]] = field(
        default_factory=dict
    )
    internal_node_forms_excl: dict[tuple[str, str], list[ResolvedNodeForm]] = field(
        default_factory=dict
    )
    donor_stages_cache: dict[
        tuple[str, str],
        dict[tuple[str, ...], tuple[str | None, tuple[str, ...], bool]],
    ] = field(default_factory=dict)


_LOAN_STRATUM_CACHE: OrderedDict[
    tuple[int, int],
    tuple[
        weakref.ReferenceType[Any],
        weakref.ReferenceType[Any],
        _LoanStratumWorkspaceContext,
    ],
] = OrderedDict()


def _get_loan_stratum_context(
    workspace: FamilyWorkspace,
    snap: WorkspaceSnapshot,
) -> _LoanStratumWorkspaceContext:
    """Return bounded weakref-safe per-``(id(workspace), snap.rev)`` loan-stratum context."""
    key = (id(workspace), snap.rev)
    entry = _LOAN_STRATUM_CACHE.get(key)
    if entry is not None:
        ws_ref, snap_ref, ctx = entry
        if ws_ref() is workspace and snap_ref() is snap:
            _LOAN_STRATUM_CACHE.move_to_end(key)
            return ctx
        _LOAN_STRATUM_CACHE.pop(key, None)

    leaf_forms_all: dict[str, dict[str, list[ResolvedNodeForm]]] = {}
    forms_by_taxon_for_marginal: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    concept_forms_by_taxon: dict[str, dict[str, tuple[str, ...]]] = {}
    inv_tokens: set[str] = set()

    for tid in sorted(workspace.taxa_by_id):
        lf_map, _ = resolve_leaf_active_forms(
            workspace, tid, exclude_borrowed=False, apply_morpheme_patterns=True
        )
        leaf_forms_all[tid] = lf_map
        entries: list[tuple[str, tuple[str, ...]]] = []
        cmap: dict[str, tuple[str, ...]] = {}
        for cid, flist in sorted(lf_map.items()):
            for rf in flist:
                phon = rf.phonetic_segments
                entries.append((cid, phon))
                cmap.setdefault(cid, phon)
                inv_tokens.update(phon)
        forms_by_taxon_for_marginal[tid] = entries
        concept_forms_by_taxon[tid] = cmap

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
    compiled_by_edge: dict[str, tuple[Any, ...]] = {
        edge_key: _compile_rules(engine, edge_rules)
        for edge_key, edge_rules in snap.branch_rules.items()
    }
    cons_reports = compute_child_conservatism_reports(
        {
            tid: [segs for _cid, segs in entries]
            for tid, entries in forms_by_taxon_for_marginal.items()
        },
        concept_forms_by_taxon=concept_forms_by_taxon,
    )
    all_marginals = compute_marginal_segment_profiles(
        forms_by_taxon_for_marginal,
        conservatism_reports=cons_reports,
    )

    ctx = _LoanStratumWorkspaceContext(
        leaf_forms_all=leaf_forms_all,
        inv_tokens=frozenset(inv_tokens),
        phoneme_classes=phoneme_classes,
        engine=engine,
        compiled_by_edge=compiled_by_edge,
        all_marginals=all_marginals,
    )
    _LOAN_STRATUM_CACHE[key] = (
        weakref.ref(workspace),
        weakref.ref(snap),
        ctx,
    )
    while len(_LOAN_STRATUM_CACHE) > _LOAN_STRATUM_CACHE_MAXSIZE:
        _LOAN_STRATUM_CACHE.popitem(last=False)
    return ctx


def _compiled_path_rules(
    path: Sequence[str],
    compiled_by_edge: dict[str, tuple[Any, ...]],
) -> tuple[Any, ...]:
    out: list[Any] = []
    for idx in range(len(path) - 1):
        out.extend(compiled_by_edge.get(f"{path[idx]}->{path[idx + 1]}", ()))
    return tuple(out)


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

    ctx = _get_loan_stratum_context(workspace, snap)

    # Resolve target form active segments WITH exclude_borrowed=False so diagnostic works
    # both before and after mark_borrowing(status="borrowed", donor="?").
    resolved_target = next(
        (
            rf
            for rf in ctx.leaf_forms_all.get(recipient_taxon, {}).get(concept_id, ())
            if rf.form_id == form_id
        ),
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

    # Collect recipient lineage rules & reuse cached compiled rules (falling back to a
    # one-off engine only if observed_phon carries a relic-archaism token outside inv_tokens).
    rec_path = _lineage_path_from_root(snap, recipient_taxon)
    rec_lineage = _lineage_rules(snap, recipient_taxon)
    rec_rule_objs = tuple(r for _, r in rec_lineage)
    rec_rule_ids = tuple(r.rule_id for r in rec_rule_objs)

    use_ctx_engine = all(tok in ctx.inv_tokens for tok in observed_phon)
    if use_ctx_engine:
        engine = ctx.engine
        compiled_by_edge = ctx.compiled_by_edge
    else:
        engine = ForwardRuleEngine(
            phoneme_classes=ctx.phoneme_classes,
            candidate_inventory=sorted(ctx.inv_tokens | set(observed_phon)),
        )
        compiled_by_edge = {
            edge_key: _compile_rules(engine, edge_rules)
            for edge_key, edge_rules in snap.branch_rules.items()
        }

    compiled_rec = _compiled_path_rules(rec_path, compiled_by_edge)
    m = len(compiled_rec)

    # Inherited baseline: cascade every committed ancestor along rec_path down to recipient_taxon,
    # walking past intermediate ancestors that are quarantined, cluster-exclusive without outgroup
    # witness, or discontinuous with a higher committed ancestor (so inherited_ned reflects true
    # inheritance from above a suspect recipient subclade).
    form_cg_ids: set[str] = {
        cg_id for cg_id, cg in snap.cognate_clusters.items() if form_id in cg.form_ids
    }
    anc_cascades: dict[int, tuple[tuple[str, ...], float]] = {}
    for idx in range(len(rec_path) - 2, -1, -1):
        anc_id = rec_path[idx]
        proto_state = snap.node_proto_lexicons.get(anc_id)
        if proto_state is not None and concept_id in proto_state.proto_forms_by_concept:
            anc_segs = _phonetic(proto_state.proto_forms_by_concept[concept_id])
            sub_compiled = _compiled_path_rules(rec_path[idx:], compiled_by_edge)
            trace = engine.apply_cascade(sub_compiled, anc_segs, concept_id=concept_id)
            exp_phon = _phonetic(trace.predicted_segments)
            anc_cascades[idx] = (
                exp_phon,
                round(sequence_feature_ned(exp_phon, observed_phon), 6),
            )

    def _is_suspect_recipient_ancestor(idx: int) -> bool:
        anc_id = rec_path[idx]
        if anc_id == "Root":
            return False
        desc_leaves = workspace.descendant_leaves(anc_id)
        desc_forms = [
            f
            for f in workspace.wordlist_input.forms
            if f.concept_id == concept_id
            and f.taxon_id in desc_leaves
            and f.witness_role != "relic_archaism"
        ]
        # 1. All attested descendant leaf forms under anc_id are quarantined in snap.borrowings.
        if desc_forms and all(f.form_id in snap.borrowings for f in desc_forms):
            return True
        # 2. All attested descendant leaves under anc_id share form_id's cluster with no outgroup witness.
        if form_cg_ids and desc_forms:
            for cg_id in form_cg_ids:
                cg = snap.cognate_clusters[cg_id]
                cg_fset = set(cg.form_ids)
                if all(f.form_id in cg_fset for f in desc_forms):
                    has_outgroup = any(
                        workspace.forms_by_id[fid].taxon_id not in desc_leaves
                        for fid in cg.form_ids
                        if fid in workspace.forms_by_id
                        and workspace.forms_by_id[fid].concept_id == concept_id
                    )
                    if not has_outgroup:
                        return True
        # 3. Intermediate anc_id derives form cleanly (<= 0.12) while a higher committed ancestor fails (>= 0.25).
        anc_fit = anc_cascades.get(idx)
        if anc_fit is not None and anc_fit[1] <= 0.12:
            for h_idx in range(idx - 1, -1, -1):
                h_fit = anc_cascades.get(h_idx)
                if h_fit is not None and h_fit[1] >= 0.25:
                    return True
        return False

    inherited_expected: tuple[str, ...] | None = None
    inherited_ned: float | None = None
    inherited_anc_idx: int | None = None
    for idx in range(len(rec_path) - 2, -1, -1):
        if idx not in anc_cascades:
            continue
        if _is_suspect_recipient_ancestor(idx):
            continue
        inherited_expected, inherited_ned = anc_cascades[idx]
        inherited_anc_idx = idx
        break

    # Exotic segment signals via revision-cached MarginalSegmentProfile
    obs_seg_set = {
        cleaned
        for tok in observed_phon
        if (cleaned := strip_stress_marks(tok))
    }
    exotic_signals = tuple(
        mp for mp in ctx.all_marginals if mp.segment in obs_seg_set
    )

    def _get_donor_dedup_stages(
        did: str,
    ) -> dict[tuple[str, ...], tuple[str | None, tuple[str, ...], bool]]:
        cache_slot = (did, concept_id)
        if use_ctx_engine and cache_slot in ctx.donor_stages_cache:
            return ctx.donor_stages_cache[cache_slot]

        donor_lineage = _lineage_rules(snap, did)
        donor_rule_objs = tuple(r for _, r in donor_lineage)
        donor_path = _lineage_path_from_root(snap, did)
        compiled_donor = _compiled_path_rules(donor_path, compiled_by_edge)

        # Build donor stages: (stage_segments, donor_form_id, baked_in_donor_rule_ids, is_cascade_verified)
        stages: list[tuple[tuple[str, ...], str | None, tuple[str, ...], bool]] = []

        # Compute cascade-verified donor rules from Root (or nearest committed ancestor) when available
        # so vacuous donor rules (e.g. E2 q>χ on *pita) are NOT blindly reported as baked in.
        verified_full_donor_applied: tuple[str, ...] | None = None
        root_proto = snap.node_proto_lexicons.get("Root")
        if (
            compiled_donor
            and root_proto is not None
            and concept_id in root_proto.proto_forms_by_concept
        ):
            r_segs = _phonetic(root_proto.proto_forms_by_concept[concept_id])
            dt_full = engine.apply_cascade(compiled_donor, r_segs, concept_id=concept_id)
            verified_full_donor_applied = tuple(
                st.rule_id for st in dt_full.steps if st.applied
            )

        # 1. Surface / committed forms of donor node itself
        if snap.nodes[did].is_leaf:
            if did not in ctx.leaf_forms_excl:
                excl_map, _ = resolve_leaf_active_forms(
                    workspace, did, exclude_borrowed=True, apply_morpheme_patterns=True
                )
                ctx.leaf_forms_excl[did] = excl_map
            d_forms: list[ResolvedNodeForm] = list(
                ctx.leaf_forms_excl[did].get(concept_id, ())
            )
            if not d_forms:
                d_forms = list(ctx.leaf_forms_all.get(did, {}).get(concept_id, ()))
        else:
            if cache_slot not in ctx.internal_node_forms_excl:
                d_forms_map, _ = resolve_node_forms(
                    workspace,
                    did,
                    concept_ids=(concept_id,),
                    exclude_borrowed=True,
                    apply_morpheme_patterns=True,
                )
                ctx.internal_node_forms_excl[cache_slot] = list(
                    d_forms_map.get(concept_id, ())
                )
            d_forms = ctx.internal_node_forms_excl[cache_slot]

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
            sub_compiled_d = _compiled_path_rules(donor_path[anc_idx:], compiled_by_edge)
            # Evaluate every prefix p = 0..len(sub_compiled_d)
            for p in range(len(sub_compiled_d) + 1):
                d_trace = engine.apply_cascade(
                    sub_compiled_d[:p], anc_segs, concept_id=concept_id
                )
                stage_phon = _phonetic(d_trace.predicted_segments)
                baked = tuple(st.rule_id for st in d_trace.steps if st.applied)
                stages.append((stage_phon, f"{anc_id}:{concept_id}:p{p}", baked, True))
            break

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
                1
                if (
                    s_fid in workspace.forms_by_id
                    or (s_fid is not None and not s_fid.endswith(":p0"))
                )
                else 0,
                1 if s_fid in workspace.forms_by_id else 0,
                len(s_baked),
            )
            prev_rank = (
                1 if prev_verified else 0,
                1
                if (
                    prev_fid in workspace.forms_by_id
                    or (prev_fid is not None and not prev_fid.endswith(":p0"))
                )
                else 0,
                1 if prev_fid in workspace.forms_by_id else 0,
                len(prev_baked),
            )
            if cand_rank > prev_rank:
                dedup_stages[s_phon] = (s_fid, s_baked, s_verified)

        if use_ctx_engine:
            ctx.donor_stages_cache[cache_slot] = dedup_stages
        return dedup_stages

    # Evaluate every candidate donor across donor stages (p) and recipient entry points (q),
    # memoizing the recipient q=0..m sweep per unique stage_phon across donors.
    candidates_scored: list[tuple[tuple[float, int, int, str], LoanStratumCandidate]] = []
    stage_sweep_cache: dict[
        tuple[str, ...],
        tuple[
            float,
            bool,
            tuple[str, ...],
            tuple[str, ...],
            str | None,
            str | None,
            tuple[str, ...],
        ],
    ] = {}

    for did in donors:
        dedup_stages = _get_donor_dedup_stages(did)
        if not dedup_stages:
            continue

        # For each donor stage, sweep ALL recipient entry points q = 0..m
        best_for_donor: tuple[tuple[float, int, int], LoanStratumCandidate] | None = None
        for stage_phon, (stage_fid, stage_baked, _stage_verified) in dedup_stages.items():
            cached_sweep = stage_sweep_cache.get(stage_phon)
            if cached_sweep is None:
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
                skipped_proven_list: list[str] = []
                for r_idx in range(q_earliest):
                    step = engine.apply_rule(compiled_rec[r_idx], stage_phon, form_id=form_id)
                    if step.applied:
                        skipped_proven_list.append(compiled_rec[r_idx].rule_id)
                if suggested_after and suggested_after not in skipped_proven_list:
                    skipped_proven_list.append(suggested_after)

                # Representative optimal entry point (q_earliest gives undergone rules)
                rep = next(item for item in optimal if item[0] == q_earliest)
                _, rep_ned, rep_exact, rep_pred, rep_undergone = rep
                cached_sweep = (
                    rep_ned,
                    rep_exact,
                    rep_pred,
                    rep_undergone,
                    suggested_after,
                    suggested_before,
                    tuple(skipped_proven_list),
                )
                stage_sweep_cache[stage_phon] = cached_sweep

            (
                rep_ned,
                rep_exact,
                rep_pred,
                rep_undergone,
                suggested_after,
                suggested_before,
                skipped_proven,
            ) = cached_sweep

            baked_report = stage_baked

            expl = (
                f"Donor {did} stage '{''.join(stage_phon)}' -> predicted '{''.join(rep_pred)}' "
                f"vs observed '{''.join(observed_phon)}' (BIPA NED={rep_ned:.3f}"
                + (", EXACT" if rep_exact else "")
                + ")"
                + (f"; donor rules baked in={list(baked_report)}" if baked_report else "")
                + (f"; skipped recipient rules={list(skipped_proven)}" if skipped_proven else "")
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
                recipient_rules_skipped=skipped_proven,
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

    # Infer clade-level recipient ONLY when:
    # (1) an intermediate subclade sub_anc != "Root" derives form cleanly (sub_ned <= 0.12) while
    #     inheritance from strictly above sub_anc fails (inherited_ned >= 0.25), AND
    # (2) the best external donor strictly outside sub_anc scores strictly better than above-sub_anc
    #     inheritance (best_donor_ned + 0.08 < inherited_ned and best_donor_ned <= 0.25),
    # preventing native subclade lexical replacements from ever being mislabelled as loans!
    inferred_recipient_clade: str | None = None
    co_recipient_form_ids: tuple[str, ...] = ()
    best_external_for_clade: LoanStratumCandidate | None = None

    if inherited_ned is not None and inherited_ned >= 0.25 and inherited_anc_idx is not None:
        # Walk top-down strictly below inherited_anc_idx so we identify the entry clade C.
        for sub_idx in range(inherited_anc_idx + 1, len(rec_path) - 1):
            sub_anc = rec_path[sub_idx]
            if sub_anc == "Root":
                continue
            sub_fit = anc_cascades.get(sub_idx)
            if sub_fit is None or sub_fit[1] > 0.12:
                continue
            sub_leaves = workspace.descendant_leaves(sub_anc)
            ext_cands = [
                cand
                for _sk, cand in candidates_scored
                if cand.donor_id != sub_anc
                and not (workspace.descendant_leaves(cand.donor_id) & sub_leaves)
            ]
            if not ext_cands:
                continue
            best_ext = ext_cands[0]
            if not (best_ext.feature_ned <= 0.25 and best_ext.feature_ned + 0.08 < inherited_ned):
                continue

            # Collect co-recipient descendant leaf forms under sub_anc matching the clade proto / cluster.
            sub_proto = snap.node_proto_lexicons[sub_anc].proto_forms_by_concept[concept_id]
            sub_proto_phon = _phonetic(sub_proto)
            co_fids: list[str] = []
            for lid in sorted(sub_leaves):
                l_path = _lineage_path_from_root(snap, lid)
                if sub_anc in l_path:
                    s_pos = l_path.index(sub_anc)
                    l_pred = _phonetic(
                        engine.apply_cascade(
                            _compiled_path_rules(l_path[s_pos:], compiled_by_edge),
                            sub_proto_phon,
                            concept_id=concept_id,
                        ).predicted_segments
                    )
                else:
                    l_pred = sub_proto_phon
                for rf in ctx.leaf_forms_all.get(lid, {}).get(concept_id, ()):
                    if rf.form_id == form_id:
                        co_fids.append(rf.form_id)
                        continue
                    same_cg = any(
                        rf.form_id in snap.cognate_clusters[cg_id].form_ids
                        for cg_id in form_cg_ids
                    )
                    fits_sub = sequence_feature_ned(l_pred, rf.phonetic_segments) <= 0.15
                    if same_cg or fits_sub:
                        co_fids.append(rf.form_id)

            co_fids_sorted = tuple(sorted(dict.fromkeys(co_fids)))
            if len(co_fids_sorted) >= 2:
                inferred_recipient_clade = sub_anc
                co_recipient_form_ids = co_fids_sorted
                best_external_for_clade = best_ext
                break

    # Determine top suggestion (checking substrate hints when no internal donor fits well)
    has_substrate_hint = any(
        mp.classification == "loan_or_substrate_hint" for mp in exotic_signals
    )
    suggested_donor = "?"
    suggested_after: str | None = None
    suggested_before: str | None = None
    if best_external_for_clade is not None:
        suggested_donor = best_external_for_clade.donor_id
        suggested_after = best_external_for_clade.suggested_after_rule
        suggested_before = best_external_for_clade.suggested_before_rule
    elif ranked_candidates:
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
        + (
            f"inferred_recipient_clade={inferred_recipient_clade} "
            f"(co_recipients={list(co_recipient_form_ids)}), "
            if inferred_recipient_clade is not None
            else ""
        )
        + f"candidates={len(ranked_candidates)}, exotic_signals={len(exotic_signals)}."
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
        inferred_recipient_clade=inferred_recipient_clade,
        co_recipient_form_ids=co_recipient_form_ids,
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
