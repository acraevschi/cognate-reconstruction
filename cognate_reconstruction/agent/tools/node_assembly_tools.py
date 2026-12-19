"""Multi-pass node-scoped correspondence, alignment, polarization, assembly & overlay tools for ``FamilyWorkspace``.

Implements §5.3–5.4 and §8.5 workspace tools (keeping legacy fixed-tree
``default_tool_registry()`` 100% separate and digest-invariant):
- ``survey_node_dossier`` (read-only Class C; no ``rationale``)
- ``summarize_correspondences`` (node-scoped read-only Class C; no ``rationale``)
- ``get_alignments`` (node-scoped read-only Class C; no ``rationale``)
- ``polarize`` (node-scoped read-only Class C; no ``rationale``; integrates opt-in paradigm IR)
- ``test_proto_assembly`` (node-scoped Class C preview storing compact ``h*``; no top-level ``rationale``;
  auto-defaults ``detail="delta_and_residuals"`` whenever ``base_hypothesis_id`` is passed)
- ``commit_node_proto_lexicon`` (Class A1 Milestone Mutation; ``rationale: MinLen12Str`` strictly key #1;
  supports in-place draft -> revised -> finalized clade revision)
- ``realign`` (Class A1 Mutation; ``rationale: MinLen12Str`` strictly key #1; localized ``units-v3`` Merkle re-binding)
- ``segment_morphemes`` (Class A1 Mutation; ``rationale: MinLen12Str`` strictly key #1; localized ``units-v3`` Merkle re-binding)
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.tools.rebind import (
    OverlayRebindSummary,
    rebind_hypothesis_claims,
    rebind_units_v3_correspondences,
)
from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.alignment.correspondence_sets import (
    ProsodicContextAssociation,
    _collect_all_unit_occurrences,
    build_correspondence_sets,
    install_stable_units_v3_id_maps,
    is_boundary_only_column,
    prosodic_context_association_pairs,
)
from cognate_reconstruction.alignment.feature_aligner import (
    FeatureMSAAligner,
    align_sequences_feature_msa,
)
from cognate_reconstruction.alignment.short_ids import (
    format_local_set_id,
    format_pattern_id,
)
from cognate_reconstruction.alignment.units import evidence_map
from cognate_reconstruction.forward.synthesizer import (
    ResolvedNodeForm,
    format_taxon_badge,
    render_form_with_ambiguous_slots,
    resolve_node_forms,
)
from cognate_reconstruction.morphology.internal_reconstruction import (
    InternalReconstructionSignal,
    analyze_family_paradigms,
)
from cognate_reconstruction.morphology.reduplication import detect_reduplication
from cognate_reconstruction.phonology.conservatism import (
    ChildConservatismReport,
    MarginalSegmentProfile,
    compute_child_conservatism_reports,
    compute_marginal_segment_profiles,
)
from cognate_reconstruction.phonology.features import feature_distance
from cognate_reconstruction.phonology.naturalness import (
    candidate_naturalness_score,
    log_naturalness_prior,
)
from cognate_reconstruction.phonology.prosody import (
    SyllableTierAligner,
    align_sequences_syllable_tier,
)
from cognate_reconstruction.agent.schemas import AlignmentOverride
from cognate_reconstruction.schemas.alignment import MultipleAlignmentMap
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    MinLen12Str,
    NonEmptyStr,
    WorkbenchModel,
    order_json_schema_properties,
)
from cognate_reconstruction.schemas.evidence import UNITS_V3_CONTRACT_VERSION
from cognate_reconstruction.schemas.inventory import AssemblyDetail
from cognate_reconstruction.schemas.lexicon import (
    FormProvenance,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.rules import AnomalyReport
from cognate_reconstruction.schemas.workspace import (
    BoardDelta,
    NodeProtoLexiconState,
    WorkspaceAlignmentOverlayRecord,
)
from cognate_reconstruction.traversal.beam import (
    FEATURE_NATURALNESS_TIE_BREAK_POLICY,
    TIE_BREAK_POLICY,
    AdaptiveBeamRetentionPolicy,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace


# ---------------------------------------------------------------------------
# Helpers: build child LanguageLexicons & units-v3 MultipleAlignmentMap
# ---------------------------------------------------------------------------


def _resolve_workspace(context: Any) -> FamilyWorkspace:
    if isinstance(context, FamilyWorkspace):
        return context
    workspace = getattr(context, "workspace", None)
    if isinstance(workspace, FamilyWorkspace):
        return workspace
    raise TypeError(
        "Node assembly tool requires a FamilyWorkspace or session context exposing .workspace"
    )


def _require_internal_node(workspace: FamilyWorkspace, node_id: str) -> tuple[str, ...]:
    snap = workspace.current_snapshot
    node = snap.nodes.get(node_id)
    if node is None:
        raise ToolInputError(
            f"Unknown workspace node_id {node_id!r}.",
            code="unknown-node",
            remediation=f"Choose an internal node from {sorted(k for k, v in snap.nodes.items() if not v.is_leaf)}.",
        )
    if node.is_leaf:
        raise ToolInputError(
            f"Node {node_id!r} is a leaf taxon; node synthesis tools operate on internal nodes.",
            code="invalid-topology-operation",
            remediation=f"Pass an internal node such as {node.parent_id!r} or 'Root'.",
        )
    return node.children


def _dominant_cluster_for_internal_child(
    workspace: FamilyWorkspace,
    child_node_id: str,
    concept_id: str,
) -> str | None:
    """Resolve the dominant descendant ``cg*`` cluster ID for a committed internal-node proto-form."""
    snap = workspace.current_snapshot
    if not snap.cognate_clusters:
        return None
    desc_leaves = workspace.descendant_leaves(child_node_id)
    best: tuple[int, int, str] | None = None
    for cg_id, cg in sorted(snap.cognate_clusters.items()):
        if cg.concept_id != concept_id:
            continue
        desc_overlap = sum(
            1
            for fid in cg.form_ids
            if fid in workspace.forms_by_id and workspace.forms_by_id[fid].taxon_id in desc_leaves
        )
        if desc_overlap == 0:
            continue
        key = (desc_overlap, len(cg.form_ids), cg_id)
        if best is None or (key[0], key[1]) > (best[0], best[1]) or (
            (key[0], key[1]) == (best[0], best[1]) and key[2] < best[2]
        ):
            best = key
    return best[2] if best is not None else None


def _resolve_child_lexicons_for_node(
    workspace: FamilyWorkspace,
    node_id: str,
    *,
    concept_ids: Sequence[str] = (),
) -> tuple[tuple[str, ...], tuple[LanguageLexicon, ...], dict[str, dict[str, list[ResolvedNodeForm]]]]:
    """Build deterministic ``LanguageLexicon``s for every direct child of ``node_id``.

    Respects active ``cognate_clusters`` (``cg*``) and cross-concept ``semantic_shift``
    alignment units so shifted cognates reinforce ``P*``/``U*`` correspondences while
    non-cognate lexical replacements remain cleanly partitioned.

    If a direct child is an internal clade that has NOT yet had a proto-lexicon
    committed, gracefully falls back to its descendant leaf witnesses so early
    ``survey_node_dossier`` / ``summarize_correspondences`` never crash.
    """
    child_ids = _require_internal_node(workspace, node_id)
    snap = workspace.current_snapshot
    form_to_cluster: dict[str, Any] = {}
    for cg in sorted(snap.cognate_clusters.values(), key=lambda x: x.cluster_id):
        for fid in cg.form_ids:
            form_to_cluster[fid] = cg

    concept_filter = set(concept_ids)
    fetch_concepts = set(concept_filter)
    if concept_filter:
        for cg in snap.cognate_clusters.values():
            if cg.origin == "semantic_shift" and cg.concept_id in concept_filter:
                for fid in cg.form_ids:
                    f_obj = workspace.forms_by_id.get(fid)
                    if f_obj is not None:
                        fetch_concepts.add(f_obj.concept_id)
    fetch_tuple = tuple(sorted(fetch_concepts)) if concept_filter else ()

    lexicons: list[LanguageLexicon] = []
    resolved_by_child: dict[str, dict[str, list[ResolvedNodeForm]]] = {}

    for cid in child_ids:
        is_leaf_child = snap.nodes[cid].is_leaf
        forms_map, _ = resolve_node_forms(
            workspace,
            cid,
            concept_ids=fetch_tuple if is_leaf_child else concept_ids,
            exclude_borrowed=True,
            apply_morpheme_patterns=True,
        )
        proto_concepts: set[str] = set(forms_map) if not is_leaf_child else set()
        if not is_leaf_child:
            # Meillet per-missing-concept fallback: committed proto-forms always take precedence,
            # while any concept absent from proto_concepts falls back to cid's best descendant
            # leaf witness so parent nodes (e.g. Root) retain visibility into outgroup +
            # single-daughter cognates.
            desc_leaves = sorted(workspace.descendant_leaves(cid))
            merged_desc: dict[str, list[ResolvedNodeForm]] = defaultdict(list)
            for lid in desc_leaves:
                l_map, _ = resolve_node_forms(
                    workspace,
                    lid,
                    concept_ids=fetch_tuple,
                    exclude_borrowed=True,
                    apply_morpheme_patterns=True,
                )
                for _c_orig, flist in l_map.items():
                    for rf in flist:
                        cg = form_to_cluster.get(rf.form_id)
                        eff_c = (
                            cg.concept_id
                            if (cg is not None and cg.origin == "semantic_shift")
                            else rf.concept_id
                        )
                        if eff_c in proto_concepts:
                            continue
                        if concept_filter and eff_c not in concept_filter:
                            continue
                        cur_list = merged_desc[eff_c]
                        if not cur_list:
                            cur_list.append(rf)
                        else:
                            # Prefer a witness belonging to a larger multi-taxon cognate cluster.
                            prev_cg = form_to_cluster.get(cur_list[0].form_id)
                            prev_sz = len(prev_cg.form_ids) if prev_cg is not None else 0
                            new_sz = len(cg.form_ids) if cg is not None else 0
                            if new_sz > prev_sz:
                                cur_list[0] = rf
            if merged_desc:
                forms_map = {**merged_desc, **forms_map}

        indexed_resolved: dict[str, list[ResolvedNodeForm]] = defaultdict(list)
        lex_forms: list[LexicalForm] = []
        for concept, flist in sorted(forms_map.items()):
            is_proto_concept = concept in proto_concepts
            for f in flist:
                if is_proto_concept:
                    lex_concept = concept
                    dom_cg = _dominant_cluster_for_internal_child(workspace, cid, concept)
                    lex_cog_id = dom_cg if dom_cg is not None else concept
                else:
                    cg = form_to_cluster.get(f.form_id)
                    lex_concept = (
                        cg.concept_id
                        if (cg is not None and cg.origin == "semantic_shift")
                        else f.concept_id
                    )
                    if concept_filter and lex_concept not in concept_filter:
                        continue
                    lex_cog_id = cg.cluster_id if cg is not None else lex_concept
                indexed_resolved[lex_concept].append(f)
                lex_forms.append(
                    LexicalForm(
                        form_id=f.form_id,
                        variety_id=cid,
                        concept_id=lex_concept,
                        segments=f.segments,
                        cognate_set_id=lex_cog_id,
                        provenance=FormProvenance(
                            dataset_id=workspace.dataset_id,
                            source_form_id=f.form_id,
                        ),
                    )
                )
        resolved_by_child[cid] = dict(indexed_resolved)
        lexicons.append(
            LanguageLexicon(
                variety_id=cid,
                name=cid,
                forms=tuple(lex_forms),
            )
        )
    return child_ids, tuple(lexicons), resolved_by_child


def _get_aligner(aligner_kind: Literal["feature_msa", "syllable_tier"]) -> Any:
    if aligner_kind == "syllable_tier":
        return SyllableTierAligner()
    return FeatureMSAAligner()


def _active_alignment_overrides_for_node(
    workspace: FamilyWorkspace,
    node_id: str,
) -> tuple[AlignmentOverride, ...]:
    snap = workspace.current_snapshot
    ov_id = snap.active_alignment_overlay_id
    if not ov_id:
        return ()
    raw_entries = (
        snap.alignment_overlays.get(ov_id, ())
        if snap.alignment_overlays
        else workspace._alignment_overlays.get(ov_id, ())
    )
    overrides: list[AlignmentOverride] = []
    for item in raw_entries:
        if isinstance(item, WorkspaceAlignmentOverlayRecord):
            if item.node_id == node_id:
                overrides.append(
                    AlignmentOverride(
                        concept_id=item.concept_id,
                        unit_id=item.unit_id,
                        rows=item.rows,
                        rationale=item.rationale,
                    )
                )
        elif (
            isinstance(item, Mapping)
            and item.get("node_id") == node_id
            and isinstance(item.get("override"), AlignmentOverride)
        ):
            overrides.append(item["override"])
    return tuple(overrides)


def _install_or_rebind_restored_units_v3_ids(
    restored: Any,
    new_map: MultipleAlignmentMap,
    child_ids: tuple[str, ...],
) -> None:
    """Install checkpoint-persisted ``units-v3`` ``P*``/``U*`` IDs onto ``new_map``."""
    old_local_ids = {
        (tuple(e.reflexes), e.scope_id): e.set_id for e in restored.local_id_entries
    }
    old_pattern_ids = {
        (tuple(e.reflexes), e.category): e.pattern_id for e in restored.pattern_id_entries
    }
    if restored.evidence_revision == new_map.evidence_revision:
        install_stable_units_v3_id_maps(
            new_map, child_ids, old_local_ids, old_pattern_ids, tag=""
        )
        return

    # Evidence changed since checkpoint: preserve all surviving keys and mint fresh IDs monotonically.
    new_occ = _collect_all_unit_occurrences(new_map, child_ids)
    affected_set = {
        c
        for c in set(restored.concept_revisions) | set(new_map.concept_revisions)
        if restored.concept_revisions.get(c) != new_map.concept_revisions.get(c)
    }

    def _idx_of(cid: str) -> int:
        digits = "".join(ch for ch in cid[1:] if ch.isdigit())
        return int(digits) if digits else 0

    max_local = max((_idx_of(uid) for uid in old_local_ids.values()), default=0)
    new_local_ids: dict[tuple[tuple[str | None, ...], str | None], str] = {}
    for key in sorted(
        new_occ.keys(),
        key=lambda k: (
            is_boundary_only_column(k[0]),
            tuple("" if x is None else x for x in k[0]),
            k[1] or "",
        ),
    ):
        key_concepts = {c for c, _, _, _, _ in new_occ[key].values()}
        if key in old_local_ids and not (key_concepts <= affected_set):
            new_local_ids[key] = old_local_ids[key]
        else:
            max_local += 1
            new_local_ids[key] = format_local_set_id(max_local, "")

    new_pats: dict[tuple[tuple[str | None, ...], str], set[str]] = {}
    for (reflexes, _scope), records in new_occ.items():
        cat = (
            "boundary"
            if all(e.kind == "boundary" for _, e, _, _, _ in records.values())
            else "material"
        )
        new_pats.setdefault((reflexes, cat), set()).update(
            c for c, _, _, _, _ in records.values()
        )
    max_pat = max((_idx_of(pid) for pid in old_pattern_ids.values()), default=0)
    new_pattern_ids: dict[tuple[tuple[str | None, ...], str], str] = {}
    for pk in sorted(
        new_pats.keys(),
        key=lambda k: (
            k[1] == "boundary",
            tuple("" if x is None else x for x in k[0]),
            k[1],
        ),
    ):
        if pk in old_pattern_ids:
            new_pattern_ids[pk] = old_pattern_ids[pk]
        else:
            max_pat += 1
            new_pattern_ids[pk] = format_pattern_id(max_pat, "")

    install_stable_units_v3_id_maps(
        new_map, child_ids, new_local_ids, new_pattern_ids, tag=""
    )


def _build_node_units_v3_map(
    workspace: FamilyWorkspace,
    node_id: str,
    *,
    aligner_kind: Literal["feature_msa", "syllable_tier"] = "feature_msa",
    concept_ids: Sequence[str] = (),
    use_rebind_cache: bool = True,
) -> tuple[
    tuple[str, ...],
    MultipleAlignmentMap,
    dict[str, dict[str, list[ResolvedNodeForm]]],
    OverlayRebindSummary | None,
]:
    child_ids, lexicons, resolved_by_child = _resolve_child_lexicons_for_node(
        workspace, node_id, concept_ids=concept_ids
    )
    aligner = _get_aligner(aligner_kind)
    overrides = _active_alignment_overrides_for_node(workspace, node_id)
    new_map, _work = evidence_map(
        lexicons,
        aligner,
        overrides=overrides,
        overlay_ids=(
            workspace.current_snapshot.active_segmentation_overlay_id,
            workspace.current_snapshot.active_alignment_overlay_id,
        ),
        evidence_contract_version=UNITS_V3_CONTRACT_VERSION,
    )

    rebind_summary: OverlayRebindSummary | None = None
    cache_key = f"{node_id}:{aligner_kind}"
    if use_rebind_cache and not concept_ids:
        prev = workspace._node_alignment_maps.get(cache_key)
        if prev is None:
            restored = getattr(workspace, "_restored_units_v3_id_maps", {}).pop(
                cache_key, None
            )
            if restored is not None and tuple(restored.variety_ids) == tuple(
                new_map.variety_ids
            ):
                _install_or_rebind_restored_units_v3_ids(restored, new_map, child_ids)
        elif prev.variety_ids == new_map.variety_ids:
            if prev.evidence_revision == new_map.evidence_revision:
                # Reuse cached map with exact stable P*/U* IDs.
                return child_ids, prev, resolved_by_child, None
            _, _, rebind_summary = rebind_units_v3_correspondences(
                prev, new_map, columns=child_ids
            )
        workspace._node_alignment_maps[cache_key] = new_map
    return child_ids, new_map, resolved_by_child, rebind_summary


def snapshot_affected_units_v3_maps(
    workspace: FamilyWorkspace,
    affected_taxa: Sequence[str] | set[str],
) -> dict[tuple[str, Literal["feature_msa", "syllable_tier"]], MultipleAlignmentMap]:
    """Capture pre-mutation ``units-v3`` maps for every internal node impacted by ``affected_taxa``.

    NEVER pops ``workspace._node_alignment_maps``: always preserves prior cached maps
    (and warms immediate parent maps when uncached) so post-mutation re-binding pins
    all unaffected ``P*``/``U*`` correspondence IDs monotonically.
    """
    snap = workspace.current_snapshot
    taxa_set = set(affected_taxa)
    if not taxa_set:
        return {}

    immediate_parents: set[str] = set()
    for tid in taxa_set:
        node = snap.nodes.get(tid)
        if node is not None and node.parent_id is not None:
            immediate_parents.add(node.parent_id)

    captured: dict[tuple[str, Literal["feature_msa", "syllable_tier"]], MultipleAlignmentMap] = {}
    restored_store = getattr(workspace, "_restored_units_v3_id_maps", {})

    for nid in sorted(snap.nodes):
        node = snap.nodes[nid]
        if node.is_leaf:
            continue
        desc = workspace.descendant_leaves(nid)
        if not (desc & taxa_set):
            continue
        for ak in ("feature_msa", "syllable_tier"):
            ck = f"{nid}:{ak}"
            if ck in workspace._node_alignment_maps:
                captured[(nid, ak)] = workspace._node_alignment_maps[ck]
            elif ck in restored_store or (nid in immediate_parents and ak == "feature_msa"):
                _, loaded_map, _, _ = _build_node_units_v3_map(
                    workspace, nid, aligner_kind=ak, use_rebind_cache=True
                )
                captured[(nid, ak)] = loaded_map

    return captured


def rebind_affected_units_v3_maps(
    workspace: FamilyWorkspace,
    pre_maps: Mapping[tuple[str, Literal["feature_msa", "syllable_tier"]], MultipleAlignmentMap],
) -> OverlayRebindSummary | None:
    """Re-bind all snapshotted ``units-v3`` maps & stored hypotheses in-place after a localized edit."""
    if not pre_maps:
        return None
    primary_summary: OverlayRebindSummary | None = None
    fallback_summary: OverlayRebindSummary | None = None

    for (nid, ak), old_map in sorted(pre_maps.items()):
        if nid not in workspace.current_snapshot.nodes or workspace.current_snapshot.nodes[nid].is_leaf:
            continue
        child_ids, new_map, _, rebind_summary = _build_node_units_v3_map(
            workspace, nid, aligner_kind=ak, use_rebind_cache=True
        )
        if old_map.evidence_revision != new_map.evidence_revision:
            if rebind_summary is None:
                _, _, rebind_summary = rebind_units_v3_correspondences(
                    old_map, new_map, columns=child_ids
                )
            updated = _rebind_stored_hypotheses_for_node(
                workspace,
                nid,
                old_map,
                new_map,
                child_ids,
                advance_evidence_revision=True,
                base_rebind_summary=rebind_summary,
            )
            if updated is not None:
                rebind_summary = updated
            if primary_summary is None:
                primary_summary = rebind_summary
        elif fallback_summary is None:
            total_c = len(old_map.concept_revisions)
            fallback_summary = OverlayRebindSummary(
                old_evidence_revision=old_map.evidence_revision,
                new_evidence_revision=new_map.evidence_revision,
                affected_concept_ids=(),
                unaffected_concept_count=total_c,
                total_concept_count=total_c,
                preserved_pattern_ratio=1.0,
                preserved_local_set_ratio=1.0,
            )

    return primary_summary or fallback_summary


def _align_joint_child_and_outgroup_rows(
    child_ids: tuple[str, ...],
    child_forms_for_concept: Mapping[str, ResolvedNodeForm],
    outgroup_forms_for_concept: Sequence[tuple[str, tuple[str, ...]]],
    *,
    aligner_kind: Literal["feature_msa", "syllable_tier"] = "feature_msa",
) -> dict[str, tuple[str | None, ...]] | None:
    """Align clade child forms together with outgroup witnesses for one concept."""
    if not all(cid in child_forms_for_concept for cid in child_ids):
        return None
    if not outgroup_forms_for_concept:
        return None
    ordered_keys: list[str] = list(child_ids)
    seqs: list[tuple[str, ...]] = [
        child_forms_for_concept[cid].phonetic_segments for cid in child_ids
    ]
    for og_id, og_segs in outgroup_forms_for_concept:
        if og_segs:
            ordered_keys.append(f"__og__:{og_id}")
            seqs.append(tuple(og_segs))
    if len(seqs) <= len(child_ids):
        return None
    if aligner_kind == "syllable_tier":
        aligned_rows, _roles, _score = align_sequences_syllable_tier(seqs)
    else:
        aligned_rows, _score = align_sequences_feature_msa(seqs)
    return {k: tuple(row) for k, row in zip(ordered_keys, aligned_rows, strict=True)}


def _collect_homologous_outgroup_tokens(
    joint_rows_by_concept: Mapping[str, dict[str, tuple[str | None, ...]]],
    child_ids: tuple[str, ...],
    target_reflexes: tuple[str | None, ...],
    concepts: Sequence[str],
    *,
    observed_segs: Sequence[str],
) -> Counter[str]:
    """Count outgroup tokens strictly at aligned columns homologous to ``target_reflexes``."""
    counts: Counter[str] = Counter()
    obs_set = set(observed_segs)
    for cid in concepts:
        joint = joint_rows_by_concept.get(cid)
        if not joint or not all(ch in joint for ch in child_ids):
            continue
        width = len(joint[child_ids[0]])
        og_keys = [k for k in joint if k.startswith("__og__:")]
        if not og_keys:
            continue
        for c_idx in range(width):
            child_col = tuple(joint[ch][c_idx] for ch in child_ids)
            if child_col != target_reflexes:
                continue
            for ok in og_keys:
                tok = joint[ok][c_idx]
                if tok is None or tok in MORPHOLOGICAL_BOUNDARY_TOKENS:
                    continue
                # Guard against non-cognate vowel/consonant mismatches while admitting
                # all phonologically plausible homologous reflexes (e.g. θ/ð/t/d, p/f/h).
                if (
                    not obs_set
                    or tok in obs_set
                    or any(feature_distance(tok, s) <= 0.55 for s in obs_set)
                ):
                    counts[tok] += 1
    return counts


def _outgroup_witnesses_for_node(
    workspace: FamilyWorkspace,
    node_id: str,
) -> tuple[str, ...]:
    """Return all leaf/sister taxon IDs outside ``node_id``'s subtree."""
    snap = workspace.current_snapshot
    if node_id == "Root":
        return ()
    inside = workspace.descendant_leaves(node_id)
    outgroups: list[str] = []
    # Prefer direct sisters of node_id (if they have committed proto-lexicons) plus external leaves.
    parent_id = snap.nodes[node_id].parent_id
    if parent_id is not None:
        for sib in snap.nodes[parent_id].children:
            if sib != node_id:
                if snap.nodes[sib].is_leaf or sib in snap.node_proto_lexicons:
                    outgroups.append(sib)
    for tid in sorted(workspace.taxa_by_id):
        if tid not in inside and tid not in outgroups:
            outgroups.append(tid)
    return tuple(outgroups)


# ---------------------------------------------------------------------------
# Tool 1: survey_node_dossier (read-only, NO rationale, Class C)
# ---------------------------------------------------------------------------


class SurveyNodeDossierArgs(WorkbenchModel):
    """Pure read-only 1-call high-density node dossier (no rationale)."""

    node_id: NonEmptyStr = Field(
        description="Internal workspace node_id to survey (e.g. 'Root', 'Proto_West').",
    )
    max_patterns: int = Field(
        default=40,
        ge=1,
        le=100,
        description="Maximum number of disagreeing P* correspondence patterns to include.",
    )
    include_conservatism: bool = Field(
        default=True,
        description="Include blind ChildConservatismReports & MarginalSegmentProfiles.",
    )
    include_prosodic_associations: bool = Field(
        default=True,
        description="Include coupled syllable/tone & vowel-tier Fisher context associations.",
    )
    aligner_kind: Literal["feature_msa", "syllable_tier"] = Field(
        default="feature_msa",
        description="Alignment backend ('feature_msa' or 'syllable_tier' for tonal/checked-coda families).",
    )


class DossierPatternEntry(WorkbenchModel):
    pattern_id: NonEmptyStr
    reflexes: tuple[str | None, ...]
    support: int = Field(ge=1)
    sample_concepts: tuple[NonEmptyStr, ...] = ()
    outgroup_hint: str | None = None


class SurveyNodeDossierResult(WorkbenchModel):
    """High-density 1-call dossier for ``node_id``."""

    rev: int = Field(ge=0)
    node_id: NonEmptyStr
    evidence_contract_version: Literal["units-v3"] = "units-v3"
    evidence_revision: NonEmptyStr | None = None
    child_node_ids: tuple[NonEmptyStr, ...]
    child_badges: dict[str, str]
    total_concepts_aligned: int = Field(ge=0)
    unanimous_identities: tuple[DossierPatternEntry, ...] = ()
    disagreeing_patterns: tuple[DossierPatternEntry, ...] = ()
    total_disagreeing_pattern_count: int = Field(default=0, ge=0)
    ambiguous_slot_forms: tuple[str, ...] = ()
    relic_archaism_forms: tuple[str, ...] = ()
    conservatism_reports: tuple[ChildConservatismReport, ...] = ()
    marginal_segment_profiles: tuple[MarginalSegmentProfile, ...] = ()
    prosodic_associations: tuple[ProsodicContextAssociation, ...] = ()
    reduplicated_concept_ids: tuple[NonEmptyStr, ...] = ()
    structural_alerts: tuple[str, ...] = ()


def survey_node_dossier(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> SurveyNodeDossierResult:
    """Return a 1-call high-density node dossier with badges, patterns, conservatism & prosody."""
    del call_id
    args = SurveyNodeDossierArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    child_ids, aln_map, resolved_by_child, _ = _build_node_units_v3_map(
        workspace,
        args.node_id,
        aligner_kind=args.aligner_kind,
    )
    inv = build_correspondence_sets(
        aln_map,
        node_ids=child_ids,
    )
    pattern_sets = inv.recurrence_patterns if inv.recurrence_patterns else inv.sets

    # Sample concepts per pattern reflexes.
    concepts_by_reflexes: dict[tuple[str | None, ...], list[str]] = defaultdict(list)
    for aln in aln_map.alignments:
        by_v = {m.variety_id: m.aligned_segments for m in aln.members if not m.is_anchor}
        if not all(cid in by_v for cid in child_ids):
            continue
        width = len(by_v[child_ids[0]])
        for c_idx in range(width):
            tup = tuple(by_v[cid][c_idx] for cid in child_ids)
            if len(concepts_by_reflexes[tup]) < 5 and aln.concept_id not in concepts_by_reflexes[tup]:
                concepts_by_reflexes[tup].append(aln.concept_id)

    # Outgroup reflex hints via homologous aligned columns (never whole-word token scans!).
    outgroup_ids = _outgroup_witnesses_for_node(workspace, args.node_id)
    outgroup_forms_by_c: dict[str, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
    for og_id in outgroup_ids[:6]:
        og_map, _ = resolve_node_forms(workspace, og_id)
        for concept, flist in og_map.items():
            if flist:
                outgroup_forms_by_c[concept].append((og_id, flist[0].phonetic_segments))

    joint_rows_cache: dict[str, dict[str, tuple[str | None, ...]]] = {}

    def _ensure_joint_aligned(concept_id: str) -> None:
        if concept_id in joint_rows_cache:
            return
        child_map = {
            cid: resolved_by_child[cid][concept_id][0]
            for cid in child_ids
            if resolved_by_child[cid].get(concept_id)
        }
        aligned = _align_joint_child_and_outgroup_rows(
            child_ids,
            child_map,
            outgroup_forms_by_c.get(concept_id, ()),
            aligner_kind=args.aligner_kind,
        )
        if aligned is not None:
            joint_rows_cache[concept_id] = aligned

    unanimous: list[DossierPatternEntry] = []
    disagreeing: list[DossierPatternEntry] = []
    for cset in pattern_sets:
        non_null = {seg for seg in cset.segments if seg is not None}
        samples = tuple(concepts_by_reflexes.get(cset.segments, ())[:4])
        if len(non_null) <= 1 and all(seg is not None for seg in cset.segments):
            unanimous.append(
                DossierPatternEntry(
                    pattern_id=cset.set_id,
                    reflexes=cset.segments,
                    support=cset.support,
                    sample_concepts=samples,
                )
            )
        else:
            og_hint: str | None = None
            if outgroup_ids and samples:
                for sc in samples:
                    _ensure_joint_aligned(sc)
                og_counts = _collect_homologous_outgroup_tokens(
                    joint_rows_cache,
                    child_ids,
                    cset.segments,
                    samples,
                    observed_segs=sorted(non_null),
                )
                if og_counts:
                    top_s, top_n = og_counts.most_common(1)[0]
                    og_hint = f"outgroups attest '{top_s}' ({top_n} homologous hits)"
            disagreeing.append(
                DossierPatternEntry(
                    pattern_id=cset.set_id,
                    reflexes=cset.segments,
                    support=cset.support,
                    sample_concepts=samples,
                    outgroup_hint=og_hint,
                )
            )

    # Visible taxon provenance badges, ambiguous slots & relic archaisms.
    child_badges = {cid: format_taxon_badge(workspace, cid) for cid in child_ids}
    ambig_lines: list[str] = []
    relic_lines: list[str] = []
    redup_concepts: set[str] = set()

    for cid in child_ids:
        for concept, flist in sorted(resolved_by_child[cid].items()):
            for f in flist:
                if f.ambiguous_slots and len(ambig_lines) < 20:
                    ambig_lines.append(
                        f"{cid}:{concept} {render_form_with_ambiguous_slots(f)}"
                    )
                if detect_reduplication(f.segments).is_reduplicated:
                    redup_concepts.add(concept)
        # Also surface relic_archaism forms on promoted clades.
        if cid in workspace.taxa_by_id and workspace.taxa_by_id[cid].origin == "llm_reconstructed":
            all_child_forms, _ = resolve_node_forms(
                workspace, cid, include_relic_archaisms=True
            )
            for concept, flist in sorted(all_child_forms.items()):
                for f in flist:
                    if f.witness_role == "relic_archaism" and len(relic_lines) < 20:
                        relic_lines.append(
                            f"{cid}:{concept} {render_form_with_ambiguous_slots(f)}"
                        )

    conservatism_reports: tuple[ChildConservatismReport, ...] = ()
    marginal_profiles: tuple[MarginalSegmentProfile, ...] = ()
    if args.include_conservatism:
        forms_for_cons = {
            cid: [f.segments for flist in resolved_by_child[cid].values() for f in flist]
            for cid in child_ids
        }
        corr_tuples = [cset.segments for cset in pattern_sets for _ in range(min(cset.support, 5))]
        conservatism_reports = compute_child_conservatism_reports(
            forms_for_cons,
            correspondence_tuples=corr_tuples,
            taxon_order=child_ids,
        )
        forms_for_marg = {
            cid: [
                (concept, f.segments)
                for concept, flist in resolved_by_child[cid].items()
                for f in flist
            ]
            for cid in child_ids
        }
        marginal_profiles = compute_marginal_segment_profiles(
            forms_for_marg,
            conservatism_reports=conservatism_reports,
        )

    prosodic_assocs: tuple[ProsodicContextAssociation, ...] = ()
    if args.include_prosodic_associations:
        prosodic_assocs = prosodic_context_association_pairs(
            aln_map, columns=child_ids, min_support=2
        )

    alerts: list[str] = []
    for rep in conservatism_reports:
        if rep.erosion_flags:
            alerts.append(
                f"eroding_child:{rep.taxon_id} flags={list(rep.erosion_flags)} "
                f"(conservatism={rep.conservatism_score:.2f})"
            )
    for assoc in prosodic_assocs[:3]:
        alerts.append(f"prosodic_conditioning:{assoc.explanation}")
    snap = workspace.current_snapshot
    proto_state = snap.node_proto_lexicons.get(args.node_id)
    if proto_state is not None and proto_state.status == "needs_revision":
        alerts.append(
            f"node_needs_revision:{args.node_id} committed proto-lexicon predates child/topology updates."
        )
    for cid in child_ids:
        edge_key = f"{args.node_id}->{cid}"
        reorient = [
            r.rule_id
            for r in snap.branch_rules.get(edge_key, ())
            if r.status == "needs_reorientation"
        ]
        if reorient:
            alerts.append(f"rules_need_reorientation:{edge_key} rules={reorient}")

    return SurveyNodeDossierResult(
        rev=workspace.rev,
        node_id=args.node_id,
        evidence_revision=aln_map.evidence_revision,
        child_node_ids=child_ids,
        child_badges=child_badges,
        total_concepts_aligned=len(aln_map.alignments),
        unanimous_identities=tuple(unanimous[:40]),
        disagreeing_patterns=tuple(disagreeing[: args.max_patterns]),
        total_disagreeing_pattern_count=len(disagreeing),
        ambiguous_slot_forms=tuple(ambig_lines),
        relic_archaism_forms=tuple(relic_lines),
        conservatism_reports=conservatism_reports,
        marginal_segment_profiles=marginal_profiles,
        prosodic_associations=prosodic_assocs,
        reduplicated_concept_ids=tuple(sorted(redup_concepts)[:20]),
        structural_alerts=tuple(alerts),
    )


# ---------------------------------------------------------------------------
# Tool 2: workspace summarize_correspondences (read-only, NO rationale, Class C)
# ---------------------------------------------------------------------------


class WorkspaceSummarizeCorrespondencesArgs(WorkbenchModel):
    """Node-scoped correspondence summary under ``units-v3`` (no rationale)."""

    node_id: NonEmptyStr = Field(
        description="Internal workspace node_id to inspect.",
    )
    reading: Literal["recurrence", "local"] = "recurrence"
    concept_ids: tuple[NonEmptyStr, ...] = ()
    min_support: int = Field(default=1, ge=1)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=40, ge=1, le=100)
    include_prosodic_associations: bool = True
    aligner_kind: Literal["feature_msa", "syllable_tier"] = "feature_msa"


class WorkspaceCorrespondenceEntry(WorkbenchModel):
    set_id: NonEmptyStr
    segments: tuple[str | None, ...]
    support: int = Field(ge=1)
    member_set_count: int = Field(default=0, ge=0)


class WorkspaceSummarizeCorrespondencesResult(WorkbenchModel):
    rev: int = Field(ge=0)
    node_id: NonEmptyStr
    evidence_contract_version: Literal["units-v3"] = "units-v3"
    evidence_revision: NonEmptyStr | None = None
    reading: Literal["recurrence", "local"]
    child_node_ids: tuple[NonEmptyStr, ...]
    child_badges: dict[str, str]
    total_set_count: int = Field(ge=0)
    sets: tuple[WorkspaceCorrespondenceEntry, ...] = ()
    next_offset: int | None = None
    prosodic_associations: tuple[ProsodicContextAssociation, ...] = ()
    ambiguous_slot_forms: tuple[str, ...] = ()
    relic_archaism_forms: tuple[str, ...] = ()


def workspace_summarize_correspondences(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> WorkspaceSummarizeCorrespondencesResult:
    del call_id
    args = WorkspaceSummarizeCorrespondencesArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    child_ids, aln_map, resolved_by_child, _ = _build_node_units_v3_map(
        workspace,
        args.node_id,
        aligner_kind=args.aligner_kind,
        concept_ids=args.concept_ids,
    )
    inv = build_correspondence_sets(
        aln_map,
        node_ids=child_ids,
    )
    source_sets = (
        inv.recurrence_patterns
        if args.reading == "recurrence" and inv.recurrence_patterns
        else inv.sets
    )
    filtered = [s for s in source_sets if s.support >= args.min_support]
    page = filtered[args.offset : args.offset + args.limit]
    next_off = (
        args.offset + args.limit
        if args.offset + args.limit < len(filtered)
        else None
    )
    prosodic = (
        prosodic_context_association_pairs(aln_map, columns=child_ids, min_support=2)
        if args.include_prosodic_associations and args.offset == 0
        else ()
    )
    ambig_notes: list[str] = []
    relic_notes: list[str] = []
    if args.offset == 0:
        for ch_id in child_ids:
            for cid, flist in sorted(resolved_by_child.get(ch_id, {}).items()):
                for rf in flist:
                    if rf.ambiguous_slots:
                        ambig_notes.append(
                            f"{ch_id}:{cid} {render_form_with_ambiguous_slots(rf)}"
                        )
            ch_taxon = workspace.taxa_by_id.get(ch_id)
            if ch_taxon is not None and ch_taxon.origin == "llm_reconstructed":
                rel_map, _ = resolve_node_forms(
                    workspace,
                    ch_id,
                    concept_ids=args.concept_ids,
                    include_relic_archaisms=True,
                )
                for cid, flist in sorted(rel_map.items()):
                    for rf in flist:
                        if rf.witness_role == "relic_archaism":
                            relic_notes.append(
                                f"{ch_id}:{cid} {render_form_with_ambiguous_slots(rf)}"
                            )
    return WorkspaceSummarizeCorrespondencesResult(
        rev=workspace.rev,
        node_id=args.node_id,
        evidence_revision=aln_map.evidence_revision,
        reading=args.reading,
        child_node_ids=child_ids,
        child_badges={cid: format_taxon_badge(workspace, cid) for cid in child_ids},
        total_set_count=len(filtered),
        sets=tuple(
            WorkspaceCorrespondenceEntry(
                set_id=s.set_id,
                segments=s.segments,
                support=s.support,
                member_set_count=len(s.member_set_ids),
            )
            for s in page
        ),
        next_offset=next_off,
        prosodic_associations=prosodic,
        ambiguous_slot_forms=tuple(ambig_notes[:20]),
        relic_archaism_forms=tuple(relic_notes[:20]),
    )


# ---------------------------------------------------------------------------
# Tool 3: workspace get_alignments (read-only, NO rationale, Class C)
# ---------------------------------------------------------------------------


class WorkspaceGetAlignmentsArgs(WorkbenchModel):
    """Node-scoped alignment inspection with provenance badges (no rationale)."""

    node_id: NonEmptyStr = Field(description="Internal workspace node_id.")
    concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        max_length=24,
        description="Up to 24 concept_ids to inspect (defaults to first 12 if omitted).",
    )
    aligner_kind: Literal["feature_msa", "syllable_tier"] = "feature_msa"


class WorkspaceAlignmentRow(WorkbenchModel):
    taxon_id: NonEmptyStr
    badge: NonEmptyStr
    form_id: NonEmptyStr
    aligned_segments: tuple[str | None, ...]
    rendered_with_slots: str | None = None
    suspect_loan: bool = False


class WorkspaceConceptAlignment(WorkbenchModel):
    alignment_id: NonEmptyStr
    concept_id: NonEmptyStr
    rows: tuple[WorkspaceAlignmentRow, ...]


class WorkspaceUnalignedChildForm(WorkbenchModel):
    taxon_id: NonEmptyStr
    badge: NonEmptyStr
    form_id: NonEmptyStr
    segments: tuple[str, ...]
    cluster_id: str | None = None
    borrowing_status: str | None = None


class WorkspaceUnalignedConcept(WorkbenchModel):
    concept_id: NonEmptyStr
    reason: NonEmptyStr
    child_forms: tuple[WorkspaceUnalignedChildForm, ...] = ()


class WorkspaceGetAlignmentsResult(WorkbenchModel):
    rev: int = Field(ge=0)
    node_id: NonEmptyStr
    evidence_revision: NonEmptyStr | None = None
    child_node_ids: tuple[NonEmptyStr, ...]
    alignments: tuple[WorkspaceConceptAlignment, ...] = ()
    unaligned_concepts: tuple[WorkspaceUnalignedConcept, ...] = ()


def workspace_get_alignments(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> WorkspaceGetAlignmentsResult:
    del call_id
    args = WorkspaceGetAlignmentsArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    target_concepts = args.concept_ids or workspace.wordlist_input.concept_ids[:12]
    child_ids, aln_map, resolved_by_child, _ = _build_node_units_v3_map(
        workspace,
        args.node_id,
        aligner_kind=args.aligner_kind,
        concept_ids=target_concepts,
        use_rebind_cache=False,
    )
    badges = {cid: format_taxon_badge(workspace, cid) for cid in child_ids}
    # Pre-fetch relic_archaism witnesses for promoted llm_reconstructed children (M7 readiness).
    relic_by_child_concept: dict[tuple[str, str], list[ResolvedNodeForm]] = defaultdict(list)
    for cid in child_ids:
        if cid in workspace.taxa_by_id and workspace.taxa_by_id[cid].origin == "llm_reconstructed":
            all_child_forms, _ = resolve_node_forms(
                workspace,
                cid,
                concept_ids=target_concepts,
                include_relic_archaisms=True,
            )
            for c_id, flist in all_child_forms.items():
                for rf in flist:
                    if rf.witness_role == "relic_archaism":
                        relic_by_child_concept[(cid, c_id)].append(rf)

    out_alns: list[WorkspaceConceptAlignment] = []
    for aln in aln_map.alignments:
        rows: list[WorkspaceAlignmentRow] = []
        seen_relic_fids: set[str] = set()
        for m in aln.members:
            if m.is_anchor:
                continue
            r_forms = resolved_by_child.get(m.variety_id, {}).get(aln.concept_id, [])
            matched_rf = next((rf for rf in r_forms if rf.form_id == m.form_id), r_forms[0] if r_forms else None)
            rendered = (
                render_form_with_ambiguous_slots(matched_rf)
                if matched_rf is not None and (matched_rf.ambiguous_slots or matched_rf.witness_role == "relic_archaism")
                else None
            )
            b_ann = workspace.current_snapshot.borrowings.get(m.form_id)
            is_suspect = b_ann is not None and b_ann.status == "suspect"
            base_badge = badges.get(m.variety_id, m.variety_id)
            row_badge = f"{base_badge} [suspect-loan]" if is_suspect else base_badge
            rows.append(
                WorkspaceAlignmentRow(
                    taxon_id=m.variety_id,
                    badge=row_badge,
                    form_id=m.form_id,
                    aligned_segments=m.aligned_segments,
                    rendered_with_slots=rendered,
                    suspect_loan=is_suspect,
                )
            )
            seen_relic_fids.add(m.form_id)
        # Append any relic_archaism witness rows on llm_reconstructed children.
        for cid in child_ids:
            for relic_rf in relic_by_child_concept.get((cid, aln.concept_id), ()):
                if relic_rf.form_id in seen_relic_fids:
                    continue
                rows.append(
                    WorkspaceAlignmentRow(
                        taxon_id=cid,
                        badge=f"{badges.get(cid, cid)} [relic_archaism]",
                        form_id=relic_rf.form_id,
                        aligned_segments=tuple(relic_rf.segments),
                        rendered_with_slots=render_form_with_ambiguous_slots(relic_rf),
                    )
                )
        out_alns.append(
            WorkspaceConceptAlignment(
                alignment_id=aln.alignment_id,
                concept_id=aln.concept_id,
                rows=tuple(rows),
            )
        )

    aligned_concepts = {aln.concept_id for aln in out_alns}
    missing_concepts = tuple(
        cid for cid in dict.fromkeys(target_concepts) if cid not in aligned_concepts
    )
    unaligned_out: list[WorkspaceUnalignedConcept] = []
    if missing_concepts:
        snap = workspace.current_snapshot
        known_concepts = set(workspace.wordlist_input.concept_ids)
        form_to_cluster: dict[str, Any] = {}
        for cg in sorted(snap.cognate_clusters.values(), key=lambda x: x.cluster_id):
            for fid in cg.form_ids:
                form_to_cluster[fid] = cg

        # Collect all direct-child forms (including quarantined loans) for unaligned concepts.
        unaligned_forms_by_concept: dict[str, list[WorkspaceUnalignedChildForm]] = defaultdict(list)
        for cid in child_ids:
            base_badge = badges.get(cid, cid)
            is_leaf_child = snap.nodes[cid].is_leaf
            if is_leaf_child:
                all_c_forms, _ = resolve_node_forms(
                    workspace,
                    cid,
                    concept_ids=missing_concepts,
                    exclude_borrowed=False,
                    apply_morpheme_patterns=True,
                )
                for c_id in missing_concepts:
                    for rf in all_c_forms.get(c_id, ()):
                        b_ann = snap.borrowings.get(rf.form_id)
                        b_status = b_ann.status if b_ann is not None else None
                        if b_status == "borrowed":
                            row_badge = f"{base_badge} [borrowed-loan]"
                        elif b_status == "suspect":
                            row_badge = f"{base_badge} [suspect-loan]"
                        else:
                            row_badge = base_badge
                        cg = form_to_cluster.get(rf.form_id)
                        unaligned_forms_by_concept[c_id].append(
                            WorkspaceUnalignedChildForm(
                                taxon_id=cid,
                                badge=row_badge,
                                form_id=rf.form_id,
                                segments=rf.segments,
                                cluster_id=cg.cluster_id if cg is not None else None,
                                borrowing_status=b_status,
                            )
                        )
            else:
                proto_forms_map, _ = resolve_node_forms(
                    workspace,
                    cid,
                    concept_ids=missing_concepts,
                    exclude_borrowed=False,
                    apply_morpheme_patterns=True,
                )
                concepts_needing_desc: list[str] = []
                for c_id in missing_concepts:
                    if proto_forms_map.get(c_id):
                        dom_cg = _dominant_cluster_for_internal_child(workspace, cid, c_id)
                        for rf in proto_forms_map[c_id]:
                            unaligned_forms_by_concept[c_id].append(
                                WorkspaceUnalignedChildForm(
                                    taxon_id=cid,
                                    badge=base_badge,
                                    form_id=rf.form_id,
                                    segments=rf.segments,
                                    cluster_id=dom_cg,
                                    borrowing_status=None,
                                )
                            )
                    else:
                        concepts_needing_desc.append(c_id)
                if concepts_needing_desc:
                    desc_cids = tuple(concepts_needing_desc)
                    for lid in sorted(workspace.descendant_leaves(cid)):
                        leaf_map, _ = resolve_node_forms(
                            workspace,
                            lid,
                            concept_ids=desc_cids,
                            exclude_borrowed=False,
                            apply_morpheme_patterns=True,
                        )
                        for c_id in desc_cids:
                            for rf in leaf_map.get(c_id, ()):
                                b_ann = snap.borrowings.get(rf.form_id)
                                b_status = b_ann.status if b_ann is not None else None
                                tag = (
                                    f" [{b_status}-loan]"
                                    if b_status in ("borrowed", "suspect")
                                    else ""
                                )
                                cg = form_to_cluster.get(rf.form_id)
                                unaligned_forms_by_concept[c_id].append(
                                    WorkspaceUnalignedChildForm(
                                        taxon_id=cid,
                                        badge=f"{base_badge} (via {lid}){tag}",
                                        form_id=rf.form_id,
                                        segments=rf.segments,
                                        cluster_id=cg.cluster_id if cg is not None else None,
                                        borrowing_status=b_status,
                                    )
                                )

        for c_id in missing_concepts:
            c_forms = tuple(unaligned_forms_by_concept.get(c_id, ()))
            non_borrowed = [cf for cf in c_forms if cf.borrowing_status != "borrowed"]
            non_borrowed_children = {cf.taxon_id for cf in non_borrowed}
            borrowed_children = {
                cf.taxon_id for cf in c_forms if cf.borrowing_status == "borrowed"
            }
            all_children_present = {cf.taxon_id for cf in c_forms}
            shifted_anchors = sorted(
                {
                    snap.cognate_clusters[cf.cluster_id].concept_id
                    for cf in non_borrowed
                    if cf.cluster_id is not None
                    and cf.cluster_id in snap.cognate_clusters
                    and snap.cognate_clusters[cf.cluster_id].origin == "semantic_shift"
                    and snap.cognate_clusters[cf.cluster_id].concept_id != c_id
                }
            )
            if not c_forms:
                reason = (
                    "unknown_concept_id (not present in WordlistInput.concept_ids)"
                    if c_id not in known_concepts
                    else "unattested_in_children (no forms attested under direct children of this node)"
                )
            elif (
                len(non_borrowed_children) < 2
                and bool(borrowed_children)
                and (len(all_children_present) >= 2 or len(non_borrowed_children) == 0)
            ):
                reason = (
                    "excluded_by_borrowing_quarantine "
                    "(quarantined status='borrowed' form(s) leave fewer than 2 inherited child witnesses)"
                )
            elif shifted_anchors:
                reason = (
                    f"linked_to_semantic_shift_anchor ({', '.join(shifted_anchors)}; "
                    "inspect alignment under the anchor concept)"
                )
            elif len(non_borrowed_children) == 1:
                reason = (
                    "single_child_attested "
                    "(only 1 direct child attests a non-borrowed form; cannot form multi-child alignment)"
                )
            else:
                reason = (
                    "split_across_singleton_cognate_clusters "
                    "(inspect for mark_borrowing, link_semantic_shift, or edit_cognate_clusters action='merge_forms')"
                )
            unaligned_out.append(
                WorkspaceUnalignedConcept(
                    concept_id=c_id,
                    reason=reason,
                    child_forms=c_forms,
                )
            )

    return WorkspaceGetAlignmentsResult(
        rev=workspace.rev,
        node_id=args.node_id,
        evidence_revision=aln_map.evidence_revision,
        child_node_ids=child_ids,
        alignments=tuple(out_alns),
        unaligned_concepts=tuple(unaligned_out),
    )


# ---------------------------------------------------------------------------
# Tool 4: workspace polarize (read-only, NO rationale, Class C; feeds paradigm IR!)
# ---------------------------------------------------------------------------


class WorkspacePolarizeArgs(WorkbenchModel):
    """Node-scoped outgroup & naturalness polarization with optional paradigm IR (no rationale)."""

    node_id: NonEmptyStr = Field(description="Internal workspace node_id to polarize.")
    pattern_id: NonEmptyStr | None = Field(
        default=None,
        description="Compact pattern ID (e.g., 'P1') from survey_node_dossier or summarize_correspondences.",
    )
    correspondence: tuple[str | None, ...] | None = Field(
        default=None,
        description="Optional explicit reflex tuple in child order if pattern_id is omitted.",
    )
    concept_ids: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _require_target(self) -> WorkspacePolarizeArgs:
        if self.pattern_id is None and self.correspondence is None:
            raise ValueError("polarize requires either pattern_id or correspondence")
        return self


class PolarizeCandidateScore(WorkbenchModel):
    candidate_segment: NonEmptyStr
    outgroup_attestation_count: int = Field(ge=0)
    naturalness_log_prior: float
    paradigm_ir_supported: bool = False
    combined_score: float


class WorkspacePolarizeResult(WorkbenchModel):
    rev: int = Field(ge=0)
    node_id: NonEmptyStr
    pattern_id: NonEmptyStr | None = None
    reflexes: tuple[str | None, ...]
    outgroup_node_ids: tuple[NonEmptyStr, ...] = ()
    matched_concept_ids: tuple[NonEmptyStr, ...] = ()
    candidates: tuple[PolarizeCandidateScore, ...] = ()
    internal_reconstruction_signals: tuple[InternalReconstructionSignal, ...] = ()
    note: NonEmptyStr


def workspace_polarize(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> WorkspacePolarizeResult:
    del call_id
    args = WorkspacePolarizeArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    child_ids, aln_map, resolved_by_child, _ = _build_node_units_v3_map(
        workspace, args.node_id, concept_ids=args.concept_ids
    )
    inv = build_correspondence_sets(aln_map, node_ids=child_ids)
    pat_sets = inv.recurrence_patterns if inv.recurrence_patterns else inv.sets

    target_reflexes: tuple[str | None, ...] | None = args.correspondence
    resolved_pid: str | None = args.pattern_id
    if args.pattern_id is not None:
        matched_set = next((s for s in pat_sets if s.set_id == args.pattern_id), None)
        if matched_set is None:
            raise ToolInputError(
                f"Unknown pattern_id {args.pattern_id!r} on node {args.node_id!r}.",
                code="unknown-correspondence-set",
                remediation="Inspect active pattern IDs via survey_node_dossier or summarize_correspondences.",
            )
        target_reflexes = matched_set.segments

    assert target_reflexes is not None
    matched_concepts: list[str] = []
    for aln in aln_map.alignments:
        by_v = {m.variety_id: m.aligned_segments for m in aln.members if not m.is_anchor}
        if not all(cid in by_v for cid in child_ids):
            continue
        width = len(by_v[child_ids[0]])
        for c_idx in range(width):
            if tuple(by_v[cid][c_idx] for cid in child_ids) == target_reflexes:
                if aln.concept_id not in matched_concepts:
                    matched_concepts.append(aln.concept_id)
                break

    outgroup_ids = _outgroup_witnesses_for_node(workspace, args.node_id)
    observed_segs = sorted({s for s in target_reflexes if s is not None})
    # Align outgroup witnesses jointly with clade children per matched concept and count
    # ONLY tokens at the homologous aligned column (never unrelated word positions!).
    og_forms_by_c: dict[str, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
    for og_id in outgroup_ids:
        og_map, _ = resolve_node_forms(workspace, og_id, concept_ids=matched_concepts)
        for cid in matched_concepts:
            flist = og_map.get(cid, ())
            if flist:
                og_forms_by_c[cid].append((og_id, flist[0].phonetic_segments))

    joint_rows_by_concept: dict[str, dict[str, tuple[str | None, ...]]] = {}
    for cid in matched_concepts:
        if not og_forms_by_c.get(cid):
            continue
        child_map = {
            ch: resolved_by_child[ch][cid][0]
            for ch in child_ids
            if resolved_by_child[ch].get(cid)
        }
        aligned = _align_joint_child_and_outgroup_rows(
            child_ids,
            child_map,
            og_forms_by_c[cid],
        )
        if aligned is not None:
            joint_rows_by_concept[cid] = aligned

    outgroup_counts = _collect_homologous_outgroup_tokens(
        joint_rows_by_concept,
        child_ids,
        target_reflexes,
        matched_concepts,
        observed_segs=observed_segs,
    )

    # Opt-in paradigm internal reconstruction signals (0 CPU when include_paradigms=False!).
    ir_signals: tuple[InternalReconstructionSignal, ...] = ()
    ir_underlying: set[str] = set()
    if workspace.wordlist_input.include_paradigms and workspace.wordlist_input.paradigms:
        desc_leaves = sorted(workspace.descendant_leaves(args.node_id))
        report = analyze_family_paradigms(
            workspace.wordlist_input.paradigms,
            variety_ids=desc_leaves,
        )
        relevant_sigs = [
            sig
            for sig in report.signals
            if sig.neutralized_segment in observed_segs
            or sig.alternating_segment in observed_segs
        ]
        ir_signals = tuple(relevant_sigs)
        ir_underlying = {sig.proposed_underlying_segment for sig in relevant_sigs}

    # Also collect ambiguous_slots options & relic_archaism witnesses on llm_reconstructed children
    # at matched concepts so Stage-3 polarization treats ambiguous_slots as compatible with all options!
    ambig_options_by_child_idx: dict[int, set[str]] = defaultdict(set)
    relic_witness_segs: set[str] = set()
    for aln in aln_map.alignments:
        if aln.concept_id not in matched_concepts:
            continue
        by_v = {m.variety_id: m.aligned_segments for m in aln.members if not m.is_anchor}
        if not all(ch in by_v for ch in child_ids):
            continue
        width = len(by_v[child_ids[0]])
        for c_idx in range(width):
            if tuple(by_v[ch][c_idx] for ch in child_ids) != target_reflexes:
                continue
            for ch_pos, ch_id in enumerate(child_ids):
                flist = resolved_by_child.get(ch_id, {}).get(aln.concept_id, ())
                if not flist or not flist[0].ambiguous_slots:
                    continue
                seg_idx = sum(1 for k in range(c_idx) if by_v[ch_id][k] is not None)
                if seg_idx in flist[0].ambiguous_slots:
                    ambig_options_by_child_idx[ch_pos].update(flist[0].ambiguous_slots[seg_idx])
            break
    for ch_id in child_ids:
        ch_taxon = workspace.taxa_by_id.get(ch_id)
        if ch_taxon is not None and ch_taxon.origin == "llm_reconstructed" and matched_concepts:
            rel_map, _ = resolve_node_forms(
                workspace, ch_id, concept_ids=matched_concepts, include_relic_archaisms=True
            )
            for cid in matched_concepts:
                for rf in rel_map.get(cid, ()):
                    if rf.witness_role == "relic_archaism":
                        relic_witness_segs.update(rf.phonetic_segments)

    extra_ambig_pool = {opt for opts in ambig_options_by_child_idx.values() for opt in opts}
    candidate_pool = sorted(
        set(observed_segs)
        | extra_ambig_pool
        | {s for s, _ in outgroup_counts.most_common(4)}
        | ir_underlying
    )
    scored_cands: list[PolarizeCandidateScore] = []
    for cand in candidate_pool:
        nat_log_p = 0.0
        for ch_pos, ref in enumerate(target_reflexes):
            if ref is None:
                continue
            amb_opts = ambig_options_by_child_idx.get(ch_pos)
            if amb_opts and cand in amb_opts:
                nat_log_p += log_naturalness_prior(cand, cand)
            else:
                nat_log_p += log_naturalness_prior(cand, ref)
        og_cnt = outgroup_counts.get(cand, 0)
        ir_hit = cand in ir_underlying
        combined = round(nat_log_p + 1.5 * og_cnt + (2.5 if ir_hit else 0.0), 4)
        scored_cands.append(
            PolarizeCandidateScore(
                candidate_segment=cand,
                outgroup_attestation_count=og_cnt,
                naturalness_log_prior=round(nat_log_p, 4),
                paradigm_ir_supported=ir_hit,
                combined_score=combined,
            )
        )
    scored_cands.sort(key=lambda c: (-c.combined_score, c.candidate_segment))

    note = (
        f"Polarized {resolved_pid or target_reflexes} across {len(matched_concepts)} concept(s) "
        f"with {len(outgroup_ids)} outgroup(s)"
        + (f" and {len(ir_signals)} paradigm IR signal(s)" if ir_signals else "")
        + (f"; ambiguous_slot options={sorted(extra_ambig_pool)}" if extra_ambig_pool else "")
        + (
            f"; relic_archaism segments={sorted(relic_witness_segs & set(candidate_pool))}"
            if relic_witness_segs & set(candidate_pool)
            else ""
        )
        + "."
    )
    return WorkspacePolarizeResult(
        rev=workspace.rev,
        node_id=args.node_id,
        pattern_id=resolved_pid,
        reflexes=target_reflexes,
        outgroup_node_ids=outgroup_ids,
        matched_concept_ids=tuple(matched_concepts[:24]),
        candidates=tuple(scored_cands),
        internal_reconstruction_signals=ir_signals,
        note=note,
    )


# ---------------------------------------------------------------------------
# Tool 5: workspace test_proto_assembly (Class C preview storing h*; NO top-level rationale)
# ---------------------------------------------------------------------------


class WorkspaceSharedClaimSpec(WorkbenchModel):
    """Pattern-level correspondence commitment for workspace ``test_proto_assembly``."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            ("pattern_id", "rationale", "proto_segment", "confidence", "conditioning")
        )
    )

    pattern_id: NonEmptyStr
    rationale: NonEmptyStr | None = None
    proto_segment: NonEmptyStr | None = None
    confidence: float = Field(default=0.9, gt=0.0, le=1.0)
    conditioning: NonEmptyStr | None = None


class WorkspaceTestProtoAssemblyArgs(WorkbenchModel):
    """Node-scoped proto-assembly preview storing compact ``h*`` (no top-level rationale).

    Defaults ``detail="delta_and_residuals"`` automatically whenever
    ``base_hypothesis_id`` is provided!
    """

    node_id: NonEmptyStr = Field(description="Internal workspace node_id to assemble.")
    base_hypothesis_id: NonEmptyStr | None = Field(
        default=None,
        description="Optional prior hypothesis handle (h*) to patch incrementally.",
    )
    shared_claims: tuple[WorkspaceSharedClaimSpec, ...] = ()
    drop_pattern_ids: tuple[NonEmptyStr, ...] = ()
    concept_overrides: dict[NonEmptyStr, tuple[NonEmptyStr, ...]] = Field(
        default_factory=dict,
        description="Targeted per-concept proto-form overrides (e.g., cross-clade disambiguation).",
    )
    residue_policy: Literal["retain_from_witness", "drop"] | None = None
    residue_witness_child_id: NonEmptyStr | None = None
    tie_break_policy: Literal["feature-naturalness-v1", "segment-lexicographic"] = (
        FEATURE_NATURALNESS_TIE_BREAK_POLICY
    )
    detail: AssemblyDetail | None = Field(
        default=None,
        description=(
            "Output verbosity: defaults to 'delta_and_residuals' when base_hypothesis_id "
            "is supplied, otherwise 'summary'."
        ),
    )
    aligner_kind: Literal["feature_msa", "syllable_tier"] = "feature_msa"


class AssembledConceptPreview(WorkbenchModel):
    concept_id: NonEmptyStr
    top1_segments: tuple[str, ...]
    candidate_count: int = Field(ge=1)
    top_candidates: tuple[tuple[str, ...], ...] = ()
    unaccounted_columns: int = Field(default=0, ge=0)
    changed_from_base: bool = False


class WorkspaceTestProtoAssemblyResult(WorkbenchModel):
    """Compact preview returned by workspace ``test_proto_assembly``."""

    rev: int = Field(ge=0)
    node_id: NonEmptyStr
    hypothesis_id: NonEmptyStr
    base_hypothesis_id: NonEmptyStr | None = None
    detail_mode: Literal["summary", "full", "delta_and_residuals"]
    evidence_revision: NonEmptyStr | None = None
    commit_ready: bool = True
    assembled_concept_count: int = Field(ge=0)
    changed_concept_count: int = Field(default=0, ge=0)
    unaccounted_column_rate: float = Field(ge=0.0, le=1.0)
    tie_break_policy: str
    concepts: tuple[AssembledConceptPreview, ...] = ()
    advisories: tuple[str, ...] = ()


def _assemble_node_proto_candidates(
    workspace: FamilyWorkspace,
    node_id: str,
    child_ids: tuple[str, ...],
    aln_map: MultipleAlignmentMap,
    claims_by_pattern: Mapping[str, WorkspaceSharedClaimSpec],
    *,
    concept_overrides: Mapping[str, tuple[str, ...]],
    residue_policy: Literal["retain_from_witness", "drop"],
    residue_witness_child_id: str | None,
    tie_break_policy: str,
    adaptive_policy: AdaptiveBeamRetentionPolicy,
) -> tuple[
    dict[str, tuple[str, ...]],
    dict[str, list[tuple[tuple[str, ...], float]]],
    dict[str, int],
    float,
]:
    """Deterministically assemble proto-forms and adaptive top-K beam per concept."""
    inv = build_correspondence_sets(aln_map, node_ids=child_ids)
    pat_sets = inv.recurrence_patterns if inv.recurrence_patterns else inv.sets
    claim_by_reflexes: dict[tuple[str | None, ...], WorkspaceSharedClaimSpec] = {}
    for cset in pat_sets:
        if cset.set_id in claims_by_pattern:
            claim_by_reflexes[cset.segments] = claims_by_pattern[cset.set_id]

    witness_idx = (
        child_ids.index(residue_witness_child_id)
        if residue_witness_child_id in child_ids
        else 0
    )

    proto_by_concept: dict[str, tuple[str, ...]] = {}
    beam_by_concept: dict[str, list[tuple[tuple[str, ...], float]]] = {}
    unaccounted_by_concept: dict[str, int] = {}
    total_cols = 0
    total_unaccounted = 0

    for aln in aln_map.alignments:
        cid = aln.concept_id
        by_v = {m.variety_id: m.aligned_segments for m in aln.members if not m.is_anchor}
        if not all(ch in by_v for ch in child_ids):
            continue
        daughter_forms = [
            tuple(t for t in by_v[ch] if t is not None) for ch in child_ids
        ]

        if cid in concept_overrides:
            override_segs = tuple(unicodedata.normalize("NFC", t) for t in concept_overrides[cid])
            proto_by_concept[cid] = override_segs
            beam_by_concept[cid] = [(override_segs, 1.0)]
            unaccounted_by_concept[cid] = 0
            continue

        width = len(by_v[child_ids[0]])
        # Build column options: list of (segment_or_None, log_mass) per column.
        col_options: list[list[tuple[str | None, float]]] = []
        concept_unacc = 0

        for col_idx in range(width):
            total_cols += 1
            reflexes = tuple(by_v[ch][col_idx] for ch in child_ids)
            non_null = [s for s in reflexes if s is not None]
            if not non_null:
                col_options.append([(None, 0.0)])
                continue

            claim = claim_by_reflexes.get(reflexes)
            if claim is not None:
                opts: list[tuple[str | None, float]] = [
                    (claim.proto_segment, math.log(max(1e-6, claim.confidence)))
                ]
                if claim.confidence < 0.99:
                    rem = max(1e-6, 1.0 - claim.confidence)
                    alt_segs = [s for s in dict.fromkeys(non_null) if s != claim.proto_segment]
                    if alt_segs:
                        share = rem / float(len(alt_segs))
                        for alt in alt_segs[:2]:
                            opts.append((alt, math.log(share)))
                col_options.append(opts)
                continue

            # Unanimous non-null column automatically resolves as identity.
            if len(set(non_null)) == 1 and all(s is not None for s in reflexes):
                col_options.append([(non_null[0], 0.0)])
                continue

            # Unaccounted / residue column.
            total_unaccounted += 1
            concept_unacc += 1
            if residue_policy == "drop":
                col_options.append([(None, math.log(0.25))])
            else:
                # Retain from witness, keeping distinct sister reflexes as runner-up beam options!
                w_seg = reflexes[witness_idx]
                ranked_segs = list(dict.fromkeys([w_seg, *reflexes]))
                opts = []
                for r_i, seg in enumerate(ranked_segs[:3]):
                    penalty = 0.0 if r_i == 0 else -0.45 * r_i
                    opts.append((seg, math.log(0.25) + penalty))
                col_options.append(opts)

        # Expand top candidate beam paths (bounded beam product).
        paths: list[tuple[tuple[str, ...], float]] = [((), 0.0)]
        for opts in col_options:
            next_paths: dict[tuple[str, ...], float] = {}
            for prefix, sc in paths:
                for seg, log_m in opts:
                    nxt = prefix if seg is None else (*prefix, seg)
                    cand_sc = sc + log_m
                    prev_sc = next_paths.get(nxt)
                    if prev_sc is None:
                        next_paths[nxt] = cand_sc
                    else:
                        hi = max(prev_sc, cand_sc)
                        next_paths[nxt] = hi + math.log(math.exp(prev_sc - hi) + math.exp(cand_sc - hi))
            # Prune intermediate prefix beam cleanly.
            paths = sorted(next_paths.items(), key=lambda kv: (-kv[1], kv[0]))[:32]

        # Drop empty reconstructions if non-empty exist.
        non_empty = [(segs, sc) for segs, sc in paths if segs]
        if not non_empty:
            fallback = tuple(t for t in by_v[child_ids[witness_idx]] if t is not None)
            non_empty = [(fallback, -2.0)]

        # Tie-break equal-score candidates using requested policy.
        if tie_break_policy == FEATURE_NATURALNESS_TIE_BREAK_POLICY:
            non_empty.sort(
                key=lambda item: (
                    -round(item[1], 8),
                    -round(candidate_naturalness_score(item[0], daughter_forms), 8),
                    item[0],
                )
            )
        else:
            non_empty.sort(key=lambda item: (-round(item[1], 8), item[0]))

        # Apply AdaptiveBeamRetentionPolicy (0.98 mass in [3, 12] + reserved simplex-stem slot!).
        bucketed = [((segs, ""), sc) for segs, sc in non_empty]
        retained = adaptive_policy.select(bucketed)
        max_sc = max(sc for _, sc in retained)
        lse = max_sc + math.log(sum(math.exp(sc - max_sc) for _, sc in retained))
        normalized = [
            (key[0], round(math.exp(min(0.0, sc - lse)), 6))
            for key, sc in retained
        ]
        proto_by_concept[cid] = normalized[0][0]
        beam_by_concept[cid] = normalized
        unaccounted_by_concept[cid] = concept_unacc

    # Honor explicit concept_overrides even for concepts without a multi-witness alignment at node_id.
    for cid, raw_override in sorted(concept_overrides.items()):
        if cid in proto_by_concept:
            continue
        override_segs = tuple(unicodedata.normalize("NFC", t) for t in raw_override)
        proto_by_concept[cid] = override_segs
        beam_by_concept[cid] = [(override_segs, 1.0)]
        unaccounted_by_concept[cid] = 0

    unacc_rate = round(total_unaccounted / float(max(1, total_cols)), 6)
    return proto_by_concept, beam_by_concept, unaccounted_by_concept, unacc_rate


def _coerce_claim_spec(
    raw: WorkspaceSharedClaimSpec | Mapping[str, Any],
) -> WorkspaceSharedClaimSpec:
    if isinstance(raw, WorkspaceSharedClaimSpec):
        return raw
    cleaned = {k: v for k, v in raw.items() if k != "reflexes"}
    return WorkspaceSharedClaimSpec.model_validate(cleaned)


def _rebind_stored_hypotheses_for_node(
    workspace: FamilyWorkspace,
    node_id: str,
    old_map: MultipleAlignmentMap,
    new_map: MultipleAlignmentMap,
    child_ids: tuple[str, ...],
    *,
    advance_evidence_revision: bool,
    base_rebind_summary: OverlayRebindSummary | None = None,
) -> OverlayRebindSummary | None:
    """Re-bind all stored ``h*`` hypotheses on ``node_id`` onto ``new_map``'s pinned ``P*``/``U*`` IDs."""
    node_hyps = [
        h for h in workspace._node_hypotheses.values() if h.get("node_id") == node_id
    ]
    if not node_hyps:
        return base_rebind_summary

    inv_new = build_correspondence_sets(new_map, node_ids=child_ids)
    pat_sets_new = inv_new.recurrence_patterns if inv_new.recurrence_patterns else inv_new.sets
    new_pat_to_reflexes = {cset.set_id: cset.segments for cset in pat_sets_new}

    # Build precomputed rebind tuple from the already-installed maps on new_map so we don't
    # redundantly re-run rebind_units_v3_correspondences for every stored hypothesis.
    col_tuple = tuple(child_ids)
    pre_local = new_map._canonical_unit_set_ids.get((col_tuple, ""))
    pre_pat = new_map._canonical_pattern_ids.get((col_tuple, ""))
    precomputed: tuple[Any, Any, OverlayRebindSummary] | None = (
        (pre_local, pre_pat, base_rebind_summary)
        if pre_local is not None and pre_pat is not None and base_rebind_summary is not None
        else None
    )

    adaptive_policy = AdaptiveBeamRetentionPolicy(
        target_cumulative_mass=0.98,
        min_candidates=3,
        max_candidates=12,
        reserve_simplex_stem_slot=True,
    )
    last_summary: OverlayRebindSummary | None = base_rebind_summary

    for hyp in node_hyps:
        raw_claims = hyp.get("claims_by_pattern", {})
        stored_reflexes = hyp.get("claim_reflexes_by_pattern", {})
        shared_payload: list[dict[str, Any]] = []
        for pid, raw_spec in raw_claims.items():
            spec = _coerce_claim_spec(raw_spec)
            dumped = spec.model_dump(mode="json")
            if pid in stored_reflexes:
                dumped["reflexes"] = list(stored_reflexes[pid])
            shared_payload.append(dumped)

        _, kept_shared, hyp_summary = rebind_hypothesis_claims(
            commitments=(),
            shared_claims=shared_payload,
            old_map=old_map,
            new_map=new_map,
            columns=child_ids,
            rebound_hypothesis_id=hyp["hypothesis_id"],
            precomputed_rebind=precomputed,
        )
        new_claims_map: dict[str, WorkspaceSharedClaimSpec] = {}
        new_claim_reflexes: dict[str, tuple[str | None, ...]] = {}
        for item in kept_shared:
            spec_obj = _coerce_claim_spec(item)
            new_claims_map[spec_obj.pattern_id] = spec_obj
            if spec_obj.pattern_id in new_pat_to_reflexes:
                new_claim_reflexes[spec_obj.pattern_id] = new_pat_to_reflexes[
                    spec_obj.pattern_id
                ]

        hyp["claims_by_pattern"] = new_claims_map
        hyp["claim_reflexes_by_pattern"] = new_claim_reflexes
        if advance_evidence_revision:
            hyp["evidence_revision"] = new_map.evidence_revision
            hyp["child_ids"] = child_ids
            res_witness = hyp.get("residue_witness_child_id")
            if res_witness not in child_ids:
                res_witness = child_ids[0]
            proto_by_c, beam_by_c, _, unacc_rate = _assemble_node_proto_candidates(
                workspace,
                node_id,
                child_ids,
                new_map,
                new_claims_map,
                concept_overrides=hyp.get("concept_overrides", {}),
                residue_policy=hyp.get("residue_policy", "retain_from_witness"),
                residue_witness_child_id=res_witness,
                tie_break_policy=hyp.get(
                    "tie_break_policy", FEATURE_NATURALNESS_TIE_BREAK_POLICY
                ),
                adaptive_policy=adaptive_policy,
            )
            hyp["proto_forms_by_concept"] = dict(proto_by_c)
            hyp["beam_by_concept"] = dict(beam_by_c)
            hyp["unaccounted_column_rate"] = unacc_rate
        last_summary = hyp_summary

    return last_summary


def _select_default_residue_witness(
    child_ids: tuple[str, ...],
    resolved_by_child: Mapping[str, Mapping[str, Sequence[ResolvedNodeForm]]],
    pat_sets: Sequence[Any],
) -> str:
    """Pick the conservative ``recommended_witness`` across ``child_ids`` (fallback ``child_ids[0]``)."""
    forms_for_cons = {
        cid: [
            f.segments
            for flist in resolved_by_child.get(cid, {}).values()
            for f in flist
        ]
        for cid in child_ids
    }
    corresp_tuples = [
        cset.segments
        for cset in pat_sets
        for _ in range(max(1, cset.support))
    ]
    cons_reports = compute_child_conservatism_reports(
        forms_for_cons,
        correspondence_tuples=corresp_tuples,
        taxon_order=child_ids,
    )
    recommended = next(
        (rep.taxon_id for rep in cons_reports if rep.recommended_witness),
        None,
    )
    return recommended if recommended in child_ids else child_ids[0]


def workspace_test_proto_assembly(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> WorkspaceTestProtoAssemblyResult:
    """Node-scoped proto-assembly preview storing compact ``h*`` handle with delta-first diet."""
    del call_id
    args = WorkspaceTestProtoAssemblyArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    child_ids, aln_map, resolved_by_child, _ = _build_node_units_v3_map(
        workspace, args.node_id, aligner_kind=args.aligner_kind
    )
    inv_cur = build_correspondence_sets(aln_map, node_ids=child_ids)
    pat_sets_cur = inv_cur.recurrence_patterns if inv_cur.recurrence_patterns else inv_cur.sets
    pat_reflexes_by_id: dict[str, tuple[str | None, ...]] = {
        cset.set_id: cset.segments for cset in pat_sets_cur
    }
    local_set_ids_cur: set[str] = {cset.set_id for cset in inv_cur.sets}
    reflexes_to_pat_id: dict[tuple[str | None, ...], str] = {
        cset.segments: cset.set_id for cset in pat_sets_cur
    }

    if args.concept_overrides:
        valid_concepts = set(workspace.wordlist_input.concept_ids)
        unknown_concepts = sorted(
            cid for cid in args.concept_overrides if cid not in valid_concepts
        )
        if unknown_concepts:
            raise ToolInputError(
                f"Unknown concept_ids in concept_overrides for {args.node_id!r}: {unknown_concepts}.",
                code="empty-scope",
                remediation="Supply only concept_ids present in WordlistInput.concept_ids.",
            )

    # Load base hypothesis if patching incrementally.
    base_record: dict[str, Any] | None = None
    claims_map: dict[str, WorkspaceSharedClaimSpec] = {}
    concept_overrides: dict[str, tuple[str, ...]] = {}
    res_policy: Literal["retain_from_witness", "drop"] = "retain_from_witness"
    res_witness: str | None = (
        _select_default_residue_witness(child_ids, resolved_by_child, pat_sets_cur)
        if args.base_hypothesis_id is None and args.residue_witness_child_id is None
        else child_ids[0]
    )

    if args.base_hypothesis_id is not None:
        base_record = workspace._node_hypotheses.get(args.base_hypothesis_id)
        if base_record is None:
            raise ToolInputError(
                f"Unknown base_hypothesis_id {args.base_hypothesis_id!r}.",
                code="hypothesis-unknown",
                remediation="Run test_proto_assembly without base_hypothesis_id or supply a live h* handle.",
            )
        if base_record["node_id"] != args.node_id:
            raise ToolInputError(
                f"base_hypothesis_id {args.base_hypothesis_id!r} belongs to node "
                f"{base_record['node_id']!r}, not {args.node_id!r}.",
                code="hypothesis-stale",
                remediation=f"Supply a hypothesis generated for {args.node_id!r}.",
            )
        base_reflexes = base_record.get("claim_reflexes_by_pattern", {})
        for pid, raw_sc in base_record["claims_by_pattern"].items():
            sc_obj = _coerce_claim_spec(raw_sc)
            expected_ref = (
                tuple(base_reflexes[pid]) if pid in base_reflexes else None
            )
            if expected_ref is not None:
                if pat_reflexes_by_id.get(pid) == expected_ref:
                    claims_map[pid] = sc_obj
                elif expected_ref in reflexes_to_pat_id:
                    new_pid = reflexes_to_pat_id[expected_ref]
                    claims_map[new_pid] = sc_obj.model_copy(
                        update={"pattern_id": new_pid}
                    )
            elif pid in pat_reflexes_by_id or base_record.get("evidence_revision") == aln_map.evidence_revision:
                claims_map[pid] = sc_obj
        concept_overrides = dict(base_record["concept_overrides"])
        res_policy = base_record["residue_policy"]
        res_witness = base_record["residue_witness_child_id"]
        if res_witness not in child_ids:
            res_witness = (
                _select_default_residue_witness(child_ids, resolved_by_child, pat_sets_cur)
                if args.residue_witness_child_id is None
                else child_ids[0]
            )

    # Apply incremental patches.
    for drop_pid in args.drop_pattern_ids:
        claims_map.pop(drop_pid, None)
    for sc in args.shared_claims:
        claims_map[sc.pattern_id] = sc
    pruned_pattern_ids: list[str] = []
    for pid in sorted(list(claims_map.keys())):
        if pid not in pat_reflexes_by_id and pid not in local_set_ids_cur:
            claims_map.pop(pid, None)
            pruned_pattern_ids.append(pid)
    for cid, segs in args.concept_overrides.items():
        concept_overrides[cid] = tuple(segs)
    if args.residue_policy is not None:
        res_policy = args.residue_policy
    if args.residue_witness_child_id is not None:
        if args.residue_witness_child_id not in child_ids:
            raise ToolInputError(
                f"residue_witness_child_id {args.residue_witness_child_id!r} is not a child of {args.node_id!r} ({list(child_ids)}).",
                code="inactive-children",
                remediation=f"Choose residue_witness_child_id from {list(child_ids)}.",
            )
        res_witness = args.residue_witness_child_id

    adaptive_policy = AdaptiveBeamRetentionPolicy(
        target_cumulative_mass=0.98,
        min_candidates=3,
        max_candidates=12,
        reserve_simplex_stem_slot=True,
    )
    proto_by_concept, beam_by_concept, unacc_by_concept, unacc_rate = (
        _assemble_node_proto_candidates(
            workspace,
            args.node_id,
            child_ids,
            aln_map,
            claims_map,
            concept_overrides=concept_overrides,
            residue_policy=res_policy,
            residue_witness_child_id=res_witness,
            tie_break_policy=args.tie_break_policy,
            adaptive_policy=adaptive_policy,
        )
    )

    h_id = workspace.id_allocator.next_hypothesis_id()
    hyp_record: dict[str, Any] = {
        "hypothesis_id": h_id,
        "node_id": args.node_id,
        "child_ids": child_ids,
        "evidence_revision": aln_map.evidence_revision,
        "claims_by_pattern": dict(claims_map),
        "claim_reflexes_by_pattern": {
            pid: pat_reflexes_by_id[pid]
            for pid in claims_map
            if pid in pat_reflexes_by_id
        },
        "concept_overrides": dict(concept_overrides),
        "residue_policy": res_policy,
        "residue_witness_child_id": res_witness,
        "proto_forms_by_concept": dict(proto_by_concept),
        "beam_by_concept": dict(beam_by_concept),
        "unaccounted_column_rate": unacc_rate,
        "tie_break_policy": args.tie_break_policy,
        "aligner_kind": args.aligner_kind,
    }
    workspace._node_hypotheses[h_id] = hyp_record

    # Lightweight non-blocking R07 real_run_substance_v2 pre-commit advisories.
    from cognate_reconstruction.evaluation.substance_critic import (
        evaluate_node_substance_v2_advisories,
    )

    advisories: list[str] = []
    if pruned_pattern_ids:
        advisories.append(
            f"Pruned unmatched pattern_id(s) {pruned_pattern_ids} not present at "
            f"current evidence_revision={aln_map.evidence_revision}."
        )
    advisories.extend(
        evaluate_node_substance_v2_advisories(
            workspace,
            args.node_id,
            hyp_record=hyp_record,
            unaccounted_column_rate=unacc_rate,
        )
    )

    # Resolve detail mode: DELTA_AND_RESIDUALS automatically when base_hypothesis_id is supplied!
    effective_detail = (
        args.detail
        if args.detail is not None
        else (
            AssemblyDetail.DELTA_AND_RESIDUALS
            if args.base_hypothesis_id is not None
            else AssemblyDetail.SUMMARY
        )
    )
    base_protos: Mapping[str, tuple[str, ...]] = (
        base_record["proto_forms_by_concept"] if base_record is not None else {}
    )

    previews: list[AssembledConceptPreview] = []
    changed_count = 0
    for cid in sorted(proto_by_concept):
        top1 = proto_by_concept[cid]
        changed = base_record is not None and base_protos.get(cid) != top1
        if changed:
            changed_count += 1
        unacc_c = unacc_by_concept.get(cid, 0)
        include_row = (
            effective_detail == AssemblyDetail.FULL
            or (effective_detail == AssemblyDetail.SUMMARY and len(previews) < 40)
            or (effective_detail == AssemblyDetail.DELTA_AND_RESIDUALS and (changed or unacc_c > 0))
        )
        if include_row:
            cands = beam_by_concept[cid]
            previews.append(
                AssembledConceptPreview(
                    concept_id=cid,
                    top1_segments=top1,
                    candidate_count=len(cands),
                    top_candidates=tuple(seg for seg, _ in cands[:4]),
                    unaccounted_columns=unacc_c,
                    changed_from_base=changed,
                )
            )

    return WorkspaceTestProtoAssemblyResult(
        rev=workspace.rev,
        node_id=args.node_id,
        hypothesis_id=h_id,
        base_hypothesis_id=args.base_hypothesis_id,
        detail_mode=effective_detail.value,  # type: ignore[arg-type]
        evidence_revision=aln_map.evidence_revision,
        commit_ready=bool(proto_by_concept),
        assembled_concept_count=len(proto_by_concept),
        changed_concept_count=changed_count,
        unaccounted_column_rate=unacc_rate,
        tie_break_policy=args.tie_break_policy,
        concepts=tuple(previews),
        advisories=tuple(dict.fromkeys(advisories)),
    )


# ---------------------------------------------------------------------------
# Tool 6: commit_node_proto_lexicon (Class A1 Milestone Mutation; rationale key #1)
# ---------------------------------------------------------------------------


class CommitNodeProtoLexiconArgs(WorkbenchModel):
    """Commit or update a clade/Root proto-lexicon in-place inside ``FamilyWorkspace``."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            ("rationale", "node_id", "hypothesis_id", "anomalies")
        )
    )

    rationale: MinLen12Str = Field(
        description=(
            "Why this proto-lexicon draft or in-place revision is supported by correspondence, "
            "outgroup, or downward verification evidence."
        ),
    )
    node_id: NonEmptyStr = Field(
        description="Internal node_id (e.g., 'Proto_West', 'Proto_East', 'Root').",
    )
    hypothesis_id: NonEmptyStr = Field(
        description="Compact hypothesis handle ('h1', 'h2', ...) returned by test_proto_assembly.",
    )
    anomalies: tuple[AnomalyReport, ...] = Field(
        default=(),
        description=(
            "Optional AnomalyReports (MORPHOLOGICAL_LEVELING anomalies execute as sound-law masks)."
        ),
    )


class CommitNodeProtoLexiconResult(WorkbenchModel):
    """Compact cache-safe result returned by ``commit_node_proto_lexicon``."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    node_id: NonEmptyStr
    hypothesis_id: NonEmptyStr
    previous_hypothesis_id: NonEmptyStr | None = None
    is_in_place_revision: bool = False
    reconstructed_concept_count: int = Field(ge=0)
    unaccounted_column_rate: float = Field(ge=0.0, le=1.0)
    parent_marked_needs_revision: NonEmptyStr | None = None
    summary: NonEmptyStr
    board_delta: BoardDelta


def commit_node_proto_lexicon(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> CommitNodeProtoLexiconResult:
    """Commit or update ``workspace.node_proto_lexicons[node_id]`` in-place and refresh parent witnesses."""
    del call_id
    args = CommitNodeProtoLexiconArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    _require_internal_node(workspace, args.node_id)

    hyp = workspace._node_hypotheses.get(args.hypothesis_id)
    if hyp is None:
        raise ToolInputError(
            f"Unknown hypothesis_id {args.hypothesis_id!r} in commit_node_proto_lexicon.",
            code="hypothesis-unknown",
            remediation="Run test_proto_assembly for this node first and pass its returned hypothesis_id.",
        )
    if hyp["node_id"] != args.node_id:
        raise ToolInputError(
            f"hypothesis_id {args.hypothesis_id!r} belongs to node {hyp['node_id']!r}, not {args.node_id!r}.",
            code="hypothesis-stale",
            remediation=f"Generate a hypothesis specifically for {args.node_id!r}.",
        )

    hyp_aligner: Literal["feature_msa", "syllable_tier"] = (
        "syllable_tier" if hyp.get("aligner_kind") == "syllable_tier" else "feature_msa"
    )
    current_children, current_map, _, _ = _build_node_units_v3_map(
        workspace, args.node_id, aligner_kind=hyp_aligner
    )
    if (
        hyp.get("evidence_revision") != current_map.evidence_revision
        or tuple(hyp.get("child_ids", ())) != current_children
    ):
        raise ToolInputError(
            f"hypothesis_id {args.hypothesis_id!r} for node {args.node_id!r} is stale "
            f"(built at evidence_revision={hyp.get('evidence_revision')!r}, "
            f"current={current_map.evidence_revision!r}).",
            code="hypothesis-stale",
            remediation=(
                f"Re-run test_proto_assembly(node_id={args.node_id!r}, "
                f"base_hypothesis_id={args.hypothesis_id!r}) against the updated evidence before committing."
            ),
        )

    snap = workspace.current_snapshot
    prev_state = snap.node_proto_lexicons.get(args.node_id)
    is_revision = prev_state is not None
    prev_hyp_id = prev_state.hypothesis_id if prev_state is not None else None
    parent_id = snap.nodes[args.node_id].parent_id
    parent_marked: str | None = None

    # Capture parent's prior cached units-v3 maps BEFORE committing child updates so we can
    # re-bind surviving P*/U* IDs on parent rather than popping & renumbering from scratch!
    parent_prev_maps: dict[Literal["feature_msa", "syllable_tier"], MultipleAlignmentMap] = {}
    if parent_id is not None:
        for ak in ("feature_msa", "syllable_tier"):
            ck = f"{parent_id}:{ak}"
            if ck in workspace._node_alignment_maps:
                parent_prev_maps[ak] = workspace._node_alignment_maps[ck]
            elif ck in getattr(workspace, "_restored_units_v3_id_maps", {}):
                _, loaded_map, _, _ = _build_node_units_v3_map(
                    workspace, parent_id, aligner_kind=ak, use_rebind_cache=True
                )
                parent_prev_maps[ak] = loaded_map

    proto_forms: dict[str, tuple[str, ...]] = dict(hyp["proto_forms_by_concept"])
    beam_payload: dict[str, tuple[tuple[tuple[str, ...], float], ...]] = {
        cid: tuple((tuple(segs), float(prob)) for segs, prob in cands)
        for cid, cands in hyp.get("beam_by_concept", {}).items()
    }
    unacc_rate: float = float(hyp["unaccounted_column_rate"])
    total_targets = len(workspace.wordlist_input.concept_ids)

    def _delta(cur_snap: Any, alloc: Any) -> dict[str, Any]:
        nonlocal parent_marked
        alloc.observe("hypothesis", args.hypothesis_id)
        new_lexicons = dict(cur_snap.node_proto_lexicons)
        new_status: Literal["draft", "verified", "needs_revision", "finalized"] = (
            "verified" if is_revision else "draft"
        )
        new_lexicons[args.node_id] = NodeProtoLexiconState(
            node_id=args.node_id,
            hypothesis_id=args.hypothesis_id,
            committed_at_rev=cur_snap.rev + 1,
            proto_forms_by_concept=proto_forms,
            beam_candidates_by_concept=beam_payload,
            anomalies=tuple(args.anomalies),
            reconstructed_concept_count=len(proto_forms),
            total_target_concepts=total_targets,
            unaccounted_column_rate=unacc_rate,
            status=new_status,
        )
        # Immediately refresh node_id as child witness for parent(node_id):
        # if parent already had a committed proto-lexicon and child forms changed, flag parent needs_revision.
        if (
            parent_id is not None
            and parent_id in new_lexicons
            and (prev_state is None or prev_state.proto_forms_by_concept != proto_forms)
        ):
            parent_marked = parent_id
            new_lexicons[parent_id] = new_lexicons[parent_id].model_copy(
                update={"status": "needs_revision"}
            )
        return {"node_proto_lexicons": new_lexicons}

    summary = (
        f"{'Revised' if is_revision else 'Committed'} proto-lexicon for {args.node_id} "
        f"({args.hypothesis_id}, {len(proto_forms)} concepts, unaccounted={unacc_rate:.1%})"
    )
    commit = workspace.commit_mutation(
        "commit_node_proto_lexicon",
        args.rationale,
        _delta,
        auto_focus_node_ids=(args.node_id,),
        summary=summary,
    )

    # Re-bind parent's cached units-v3 alignment map(s) & stored parent hypotheses in-place
    # (preserving surviving P*/U* IDs without swaps while leaving old parent h* stale for direct commit).
    if parent_id is not None:
        for ak, old_parent_map in parent_prev_maps.items():
            p_children, new_parent_map, _, p_rebind_summary = _build_node_units_v3_map(
                workspace, parent_id, aligner_kind=ak, use_rebind_cache=True
            )
            if old_parent_map.evidence_revision != new_parent_map.evidence_revision:
                _rebind_stored_hypotheses_for_node(
                    workspace,
                    parent_id,
                    old_parent_map,
                    new_parent_map,
                    p_children,
                    advance_evidence_revision=False,
                    base_rebind_summary=p_rebind_summary,
                )

    return CommitNodeProtoLexiconResult(
        rev=commit.rev,
        node_id=args.node_id,
        hypothesis_id=args.hypothesis_id,
        previous_hypothesis_id=prev_hyp_id,
        is_in_place_revision=is_revision,
        reconstructed_concept_count=len(proto_forms),
        unaccounted_column_rate=unacc_rate,
        parent_marked_needs_revision=parent_marked,
        summary=summary,
        board_delta=commit.board_delta,
    )


# ---------------------------------------------------------------------------
# Tool 7: workspace realign (Class A1; rationale key #1; units-v3 Merkle rebind)
# ---------------------------------------------------------------------------


class WorkspaceAlignmentOverrideSpec(WorkbenchModel):
    """Per-concept manual alignment override for workspace ``realign``."""

    concept_id: NonEmptyStr
    unit_id: NonEmptyStr | None = None
    rows: tuple[tuple[str | None, ...], ...] = Field(min_length=2)


class WorkspaceRealignArgs(WorkbenchModel):
    """Apply localized alignment override(s) with automatic ``units-v3`` Merkle re-binding."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            ("rationale", "node_id", "overrides", "base_alignment_overlay_id")
        )
    )

    rationale: MinLen12Str = Field(
        description="Why these alignment overrides fix genuine column misalignment on node_id.",
    )
    node_id: NonEmptyStr = Field(description="Internal workspace node_id.")
    overrides: tuple[WorkspaceAlignmentOverrideSpec, ...] = Field(min_length=1)
    base_alignment_overlay_id: NonEmptyStr | None = None


class WorkspaceRealignResult(WorkbenchModel):
    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    node_id: NonEmptyStr
    alignment_overlay_id: NonEmptyStr
    rebind_summary: OverlayRebindSummary
    summary: NonEmptyStr
    board_delta: BoardDelta


def workspace_realign(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> WorkspaceRealignResult:
    del call_id
    args = WorkspaceRealignArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    child_ids, old_map, resolved_by_child, _ = _build_node_units_v3_map(
        workspace, args.node_id
    )

    # Validate each override row count & phonetic preservation against active child forms.
    built_overrides: list[WorkspaceAlignmentOverlayRecord] = []
    for ov in args.overrides:
        if len(ov.rows) != len(child_ids):
            raise ToolInputError(
                f"Override for {ov.concept_id!r} has {len(ov.rows)} rows; expected {len(child_ids)} ({list(child_ids)}).",
                code="overlay-invalid-edit",
                remediation=f"Supply exactly {len(child_ids)} equal-width rows matching {list(child_ids)}.",
            )
        widths = {len(r) for r in ov.rows}
        if len(widths) != 1 or next(iter(widths)) == 0:
            raise ToolInputError(
                f"Override rows for {ov.concept_id!r} must have identical non-zero width.",
                code="overlay-invalid-edit",
                remediation="Pad rows with null gaps so every row has equal width.",
            )
        for row, cid in zip(ov.rows, child_ids, strict=True):
            gapless = tuple(t for t in row if t is not None)
            child_forms = resolved_by_child[cid].get(ov.concept_id, [])
            if child_forms and not any(gapless == rf.segments for rf in child_forms):
                raise ToolInputError(
                    f"Override row for ({cid}, {ov.concept_id}) gapless segments {list(gapless)} "
                    f"do not match active form {list(child_forms[0].segments)}.",
                    code="overlay-invalid-edit",
                    remediation="Preserve exact segment tokens for every child; insert only null gaps.",
                )
        built_overrides.append(
            WorkspaceAlignmentOverlayRecord(
                node_id=args.node_id,
                concept_id=ov.concept_id,
                unit_id=ov.unit_id,
                rows=ov.rows,
                rationale=args.rationale,
            )
        )

    cur_snap = workspace.current_snapshot
    base_ov_id = args.base_alignment_overlay_id or cur_snap.active_alignment_overlay_id
    prior_raw = (
        cur_snap.alignment_overlays.get(
            base_ov_id,
            workspace._alignment_overlays.get(base_ov_id, ()),
        )
        if base_ov_id
        else ()
    )
    prior_entries = [
        item
        for item in prior_raw
        if isinstance(item, WorkspaceAlignmentOverlayRecord)
    ]
    merged_entries = tuple(prior_entries + built_overrides)

    new_ov_id = ""

    def _delta(prev_snap: Any, alloc: Any) -> dict[str, Any]:
        nonlocal new_ov_id
        new_ov_id = alloc.next_aln_overlay_id()
        new_overlays = dict(prev_snap.alignment_overlays)
        new_overlays[new_ov_id] = merged_entries
        return {
            "active_alignment_overlay_id": new_ov_id,
            "alignment_overlays": new_overlays,
        }

    commit = workspace.commit_mutation(
        "realign",
        args.rationale,
        _delta,
        auto_focus_node_ids=(args.node_id,),
        summary=f"realign on {args.node_id}: {len(args.overrides)} concept override(s)",
    )

    # Rebuild units-v3 alignment map and rebind unaffected P*/U* IDs deterministically!
    _, new_map, _, rebind_summary = _build_node_units_v3_map(
        workspace, args.node_id, use_rebind_cache=True
    )
    if rebind_summary is None:
        _, _, rebind_summary = rebind_units_v3_correspondences(old_map, new_map, columns=child_ids)

    # Re-bind ALL stored hypotheses on node_id cleanly.
    updated_summary = _rebind_stored_hypotheses_for_node(
        workspace,
        args.node_id,
        old_map,
        new_map,
        child_ids,
        advance_evidence_revision=True,
        base_rebind_summary=rebind_summary,
    )
    if updated_summary is not None:
        rebind_summary = updated_summary

    return WorkspaceRealignResult(
        rev=commit.rev,
        node_id=args.node_id,
        alignment_overlay_id=new_ov_id,
        rebind_summary=rebind_summary,
        summary=(
            f"realign {new_ov_id} on {args.node_id}: preserved "
            f"{rebind_summary.preserved_pattern_ratio:.1%} patterns and "
            f"{rebind_summary.preserved_local_set_ratio:.1%} local sets."
        ),
        board_delta=commit.board_delta,
    )


# ---------------------------------------------------------------------------
# Tool 8: workspace segment_morphemes (Class A1; rationale key #1; units-v3 Merkle rebind)
# ---------------------------------------------------------------------------


class WorkspaceMorphemeSegmentationSpec(WorkbenchModel):
    """One boundary-only morpheme segmentation edit for workspace ``segment_morphemes``."""

    form_id: NonEmptyStr
    segments: tuple[NonEmptyStr, ...] = Field(min_length=1)


class WorkspaceSegmentMorphemesArgs(WorkbenchModel):
    """Apply localized morpheme boundary segmentation(s) with ``units-v3`` Merkle re-binding."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            ("rationale", "node_id", "segmentations", "base_overlay_id")
        )
    )

    rationale: MinLen12Str = Field(
        description="Why these morpheme boundary edits reflect genuine morphological structure.",
    )
    node_id: NonEmptyStr = Field(description="Internal workspace node_id being surveyed.")
    segmentations: tuple[WorkspaceMorphemeSegmentationSpec, ...] = Field(min_length=1)
    base_overlay_id: NonEmptyStr | None = None


class WorkspaceSegmentMorphemesResult(WorkbenchModel):
    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    node_id: NonEmptyStr
    segmentation_overlay_id: NonEmptyStr
    edited_form_count: int = Field(ge=1)
    rebind_summary: OverlayRebindSummary
    summary: NonEmptyStr
    board_delta: BoardDelta


def workspace_segment_morphemes(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> WorkspaceSegmentMorphemesResult:
    del call_id
    args = WorkspaceSegmentMorphemesArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    child_ids, old_map, _, _ = _build_node_units_v3_map(workspace, args.node_id)

    seen_fids: set[str] = set()
    updates: dict[str, tuple[str, ...]] = {}
    for item in args.segmentations:
        if item.form_id in seen_fids:
            raise ToolInputError(
                f"Duplicate form_id {item.form_id!r} in segment_morphemes.",
                code="overlay-invalid-edit",
                remediation="Edit each form_id at most once per segment_morphemes call.",
            )
        seen_fids.add(item.form_id)
        orig = workspace.forms_by_id.get(item.form_id)
        if orig is None:
            raise ToolInputError(
                f"Unknown form_id {item.form_id!r} in segment_morphemes.",
                code="unknown-form",
                remediation="Supply valid form_ids from WordlistInput.",
            )
        if orig.origin != "attested":
            raise ToolInputError(
                f"segment_morphemes is restricted strictly to origin='attested' forms; "
                f"{orig.form_id!r} has origin={orig.origin!r} (a promoted clade hypothesis). "
                f"Inspect daughter witnesses with inspect_clade_witnesses("
                f"taxon_id={orig.taxon_id!r}, concept_id={orig.concept_id!r}) and update "
                "via revise_promoted_proto_form.",
                code="invalid-morpheme-pattern",
                remediation=(
                    f"Call inspect_clade_witnesses(taxon_id={orig.taxon_id!r}, "
                    f"concept_id={orig.concept_id!r}) and update via revise_promoted_proto_form."
                ),
            )
        em = workspace.current_snapshot.orthography_emendations.get(item.form_id)
        base_raw_segs = em.emended_segments if em is not None else orig.segments
        orig_phon = tuple(t for t in base_raw_segs if t not in MORPHOLOGICAL_BOUNDARY_TOKENS)
        new_segs = tuple(unicodedata.normalize("NFC", t) for t in item.segments)
        new_phon = tuple(t for t in new_segs if t not in MORPHOLOGICAL_BOUNDARY_TOKENS)
        if orig_phon != new_phon:
            raise ToolInputError(
                f"segment_morphemes must preserve exact phonetic segments on {item.form_id!r}: "
                f"expected {list(orig_phon)}, got {list(new_phon)}.",
                code="overlay-invalid-edit",
                remediation="Insert or remove only '+' or '-' boundary tokens.",
            )
        updates[item.form_id] = new_segs

    cur_snap = workspace.current_snapshot
    base_id = args.base_overlay_id or cur_snap.active_segmentation_overlay_id
    base_seg = (
        cur_snap.segmentation_overlays.get(
            base_id,
            workspace._segmentation_overlays.get(base_id, {}),
        )
        if base_id
        else {}
    )
    merged_overlay = dict(base_seg)
    merged_overlay.update(updates)

    new_seg_id = ""

    def _delta(prev_snap: Any, alloc: Any) -> dict[str, Any]:
        nonlocal new_seg_id
        new_seg_id = alloc.next_seg_overlay_id()
        new_overlays = dict(prev_snap.segmentation_overlays)
        new_overlays[new_seg_id] = merged_overlay
        return {
            "active_segmentation_overlay_id": new_seg_id,
            "segmentation_overlays": new_overlays,
        }

    commit = workspace.commit_mutation(
        "segment_morphemes",
        args.rationale,
        _delta,
        auto_focus_node_ids=(args.node_id,),
        summary=f"segment_morphemes {new_seg_id} on {args.node_id}: {len(updates)} form(s) updated",
    )

    _, new_map, _, rebind_summary = _build_node_units_v3_map(
        workspace, args.node_id, use_rebind_cache=True
    )
    if rebind_summary is None:
        _, _, rebind_summary = rebind_units_v3_correspondences(old_map, new_map, columns=child_ids)

    # Re-bind ALL stored hypotheses on node_id cleanly (mirroring realign).
    updated_summary = _rebind_stored_hypotheses_for_node(
        workspace,
        args.node_id,
        old_map,
        new_map,
        child_ids,
        advance_evidence_revision=True,
        base_rebind_summary=rebind_summary,
    )
    if updated_summary is not None:
        rebind_summary = updated_summary

    return WorkspaceSegmentMorphemesResult(
        rev=commit.rev,
        node_id=args.node_id,
        segmentation_overlay_id=new_seg_id,
        edited_form_count=len(updates),
        rebind_summary=rebind_summary,
        summary=(
            f"segment_morphemes {new_seg_id}: edited {len(updates)} form(s), preserved "
            f"{rebind_summary.preserved_pattern_ratio:.1%} patterns."
        ),
        board_delta=commit.board_delta,
    )


# ---------------------------------------------------------------------------
# Registration helpers
# ---------------------------------------------------------------------------


def node_assembly_tool_specs() -> tuple[ToolSpec, ...]:
    """Return ``ToolSpec``s for all 8 M4 multi-pass node synthesis & overlay tools."""
    return (
        ToolSpec(
            name="survey_node_dossier",
            description=(
                "1-call high-density node dossier: unanimous identities, top-40 disagreeing P* patterns, "
                "visible provenance badges ([ATTESTED] vs [LLM-RECON]), blind ChildConservatismReports, "
                "coupled prosodic/vowel-tier Fisher associations, and structural alerts."
            ),
            args_model=SurveyNodeDossierArgs,
            handler=survey_node_dossier,
        ),
        ToolSpec(
            name="summarize_correspondences",
            description=(
                "Node-scoped units-v3 correspondence table returning compact P*/U* sets, "
                "provenance badges, and coupled prosodic/vowel-tier context associations."
            ),
            args_model=WorkspaceSummarizeCorrespondencesArgs,
            handler=workspace_summarize_correspondences,
        ),
        ToolSpec(
            name="get_alignments",
            description=(
                "Node-scoped n-way alignment inspection (feature_msa or syllable_tier) "
                "with visible taxon badges and inline *A[a|o] ambiguous slots."
            ),
            args_model=WorkspaceGetAlignmentsArgs,
            handler=workspace_get_alignments,
        ),
        ToolSpec(
            name="polarize",
            description=(
                "Node-scoped outgroup, directional naturalness, and optional opt-in paradigm "
                "internal-reconstruction polarization for a correspondence pattern."
            ),
            args_model=WorkspacePolarizeArgs,
            handler=workspace_polarize,
        ),
        ToolSpec(
            name="test_proto_assembly",
            description=(
                "Node-scoped proto-assembly preview storing a compact hypothesis handle h* "
                "(AdaptiveBeamRetentionPolicy + feature-naturalness-v1 tie-break + live R07 advisories; "
                "auto-defaults detail='delta_and_residuals' when base_hypothesis_id is supplied)."
            ),
            args_model=WorkspaceTestProtoAssemblyArgs,
            handler=workspace_test_proto_assembly,
        ),
        ToolSpec(
            name="commit_node_proto_lexicon",
            description=(
                "Class-A1 Milestone Mutation committing or revising workspace.node_proto_lexicons[node_id] "
                "in-place across multi-pass upward/downward passes and refreshing parent witnesses "
                "(rationale strictly first)."
            ),
            args_model=CommitNodeProtoLexiconArgs,
            handler=commit_node_proto_lexicon,
        ),
        ToolSpec(
            name="realign",
            description=(
                "Class-A1 localized alignment override creating compact a* overlay with automatic "
                "units-v3 Merkle re-binding preserving unaffected P*/U* IDs (rationale strictly first)."
            ),
            args_model=WorkspaceRealignArgs,
            handler=workspace_realign,
        ),
        ToolSpec(
            name="segment_morphemes",
            description=(
                "Class-A1 localized morpheme boundary segmentation creating compact m* overlay with "
                "automatic units-v3 Merkle re-binding (rationale strictly first)."
            ),
            args_model=WorkspaceSegmentMorphemesArgs,
            handler=workspace_segment_morphemes,
        ),
    )


def register_node_assembly_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register all 8 multi-pass node synthesis & overlay tools into ``registry``."""
    for spec in node_assembly_tool_specs():
        registry.register(spec)
    return registry


__all__ = [
    "AssembledConceptPreview",
    "CommitNodeProtoLexiconArgs",
    "CommitNodeProtoLexiconResult",
    "DossierPatternEntry",
    "PolarizeCandidateScore",
    "SurveyNodeDossierArgs",
    "SurveyNodeDossierResult",
    "WorkspaceAlignmentOverrideSpec",
    "WorkspaceAlignmentRow",
    "WorkspaceConceptAlignment",
    "WorkspaceCorrespondenceEntry",
    "WorkspaceGetAlignmentsArgs",
    "WorkspaceGetAlignmentsResult",
    "WorkspaceMorphemeSegmentationSpec",
    "WorkspacePolarizeArgs",
    "WorkspacePolarizeResult",
    "WorkspaceRealignArgs",
    "WorkspaceRealignResult",
    "WorkspaceSegmentMorphemesArgs",
    "WorkspaceSegmentMorphemesResult",
    "WorkspaceSharedClaimSpec",
    "WorkspaceSummarizeCorrespondencesArgs",
    "WorkspaceSummarizeCorrespondencesResult",
    "WorkspaceTestProtoAssemblyArgs",
    "WorkspaceTestProtoAssemblyResult",
    "WorkspaceUnalignedChildForm",
    "WorkspaceUnalignedConcept",
    "commit_node_proto_lexicon",
    "node_assembly_tool_specs",
    "register_node_assembly_tools",
    "survey_node_dossier",
    "workspace_get_alignments",
    "workspace_polarize",
    "workspace_realign",
    "workspace_segment_morphemes",
    "workspace_summarize_correspondences",
    "workspace_test_proto_assembly",
]
