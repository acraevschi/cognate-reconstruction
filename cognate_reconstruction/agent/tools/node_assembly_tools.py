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
import statistics
import unicodedata
import weakref
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import ConfigDict, Field, ValidationInfo, field_validator, model_validator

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
from cognate_reconstruction.evaluation.metrics import normalized_edit_distance
from cognate_reconstruction.forward.synthesizer import (
    ResolvedNodeForm,
    format_taxon_badge,
    is_borrowing_excluded_for_observer,
    node_supports_proto_stress,
    render_form_with_ambiguous_slots,
    resolve_leaf_active_forms,
    resolve_node_forms,
    segments_match_target,
    stress_aware_feature_ned,
    taxon_has_explicit_stress,
)
from cognate_reconstruction.morphology.internal_reconstruction import (
    InternalReconstructionSignal,
    analyze_family_paradigms,
)
from cognate_reconstruction.morphology.reduplication import detect_reduplication
from cognate_reconstruction.phonology.conservatism import (
    ChildConservatismReport,
    MarginalSegmentProfile,
    _clean_non_tone,
    _is_predictable_paragoge_peer,
    compute_child_conservatism_reports,
    compute_marginal_segment_profiles,
)
from cognate_reconstruction.phonology.features import (
    STRESS_MARKS,
    feature_distance,
    has_stress_mark,
    is_consonant_segment,
    reattach_standalone_stress_tokens,
    segment_matches_builtin_class,
    sequence_feature_ned,
    strip_stress_from_segments,
    strip_stress_marks,
)
from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    is_stress_shift_rule,
    is_syllable_grammar_rule,
)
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
from cognate_reconstruction.schemas.forward import ForwardRuleOperation
from cognate_reconstruction.schemas.inventory import (
    AssemblyDetail,
    validate_live_proto_segment,
)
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


def _phonetic_tokens(segments: Sequence[str]) -> tuple[str, ...]:
    """Return NFC-normalized non-boundary phonetic tokens."""
    return tuple(
        unicodedata.normalize("NFC", t)
        for t in segments
        if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
    )


def sanitize_assembled_boundaries(segs: Sequence[str]) -> tuple[str, ...]:
    """Strip leading/trailing morphological boundaries and collapse adjacent runs.

    Within any consecutive run of tokens in ``MORPHOLOGICAL_BOUNDARY_TOKENS``
    (``'-'`` / ``'+'``), emits a single ``'+'`` if ``'+'`` appears anywhere in
    the run, otherwise a single ``'-'``. Leading and trailing boundary runs are
    stripped completely.
    """
    out: list[str] = []
    pending_boundary: str | None = None
    for tok in segs:
        if tok in MORPHOLOGICAL_BOUNDARY_TOKENS:
            if out:
                if pending_boundary is None:
                    pending_boundary = tok
                elif tok == "+" and pending_boundary != "+":
                    pending_boundary = "+"
        else:
            if pending_boundary is not None:
                out.append(pending_boundary)
                pending_boundary = None
            out.append(tok)
    return tuple(out)


def _append_boundary_safe(
    prefix: tuple[str, ...],
    toks: tuple[str, ...],
) -> tuple[str, ...]:
    """Append ``toks`` to ``prefix`` during DP without leading or adjacent boundaries.

    Drops boundary tokens while ``out`` is empty and collapses consecutive
    boundary tokens in ``MORPHOLOGICAL_BOUNDARY_TOKENS`` (preferring ``'+'``
    over ``'-'``), while retaining a single pending trailing boundary during
    intermediate DP steps so valid interior ``stem + '-' + suffix`` and
    ``stem + '+' + stem`` forms assemble normally.
    """
    if not toks:
        return prefix
    out = list(prefix)
    for tok in toks:
        if tok in MORPHOLOGICAL_BOUNDARY_TOKENS:
            if not out:
                continue
            if out[-1] in MORPHOLOGICAL_BOUNDARY_TOKENS:
                if tok == "+" and out[-1] != "+":
                    out[-1] = "+"
                continue
            out.append(tok)
        else:
            out.append(tok)
    return tuple(out)


_EXCLUDED_BORROWING_STATUSES: frozenset[str] = frozenset(
    {"borrowed", "suspect", "uncertain_borrowing"}
)


def _is_borrowed_or_uncertain_form(
    snap: Any,
    form_id: str | None,
    *,
    workspace: FamilyWorkspace | None = None,
    observer_node_id: str | None = None,
) -> bool:
    """Return True when ``form_id`` is flagged borrowed (for ``observer_node_id``) or suspect/uncertain."""
    if not form_id:
        return False
    b_ann = snap.borrowings.get(form_id)
    if b_ann is None or b_ann.status not in _EXCLUDED_BORROWING_STATUSES:
        return False
    if b_ann.status == "borrowed" and workspace is not None and observer_node_id is not None:
        return is_borrowing_excluded_for_observer(
            workspace, b_ann, observer_node_id=observer_node_id
        )
    return True


def _is_close_phonetic_cognate(
    a: Sequence[str],
    b: Sequence[str],
    *,
    max_feature_ned: float = 0.18,
    max_token_ned_moderate: float = 0.60,
) -> bool:
    """Return True when two forms are phonetically close cognates in 28-feature BIPA space.

    Calibrated to accept shifted cognates (low BIPA feature NED ``<= 0.10`` even when
    multiple segments shifted, e.g. ``tud ~ tʰun`` or ``ketʃ ~ kʰetsʰ``) and mild
    truncation cognates (``<= max_feature_ned`` with ``token_ned <= max_token_ned_moderate``),
    while requiring exact equality on 1-segment forms and rejecting unrelated CVCV words
    whose shared C/V skeleton yields ``feature_ned ~ 0.13-0.22`` with ``token_ned >= 0.75``.
    """
    pa = _phonetic_tokens(a)
    pb = _phonetic_tokens(b)
    if not pa or not pb:
        return False
    if pa == pb:
        return True
    if len(pa) < 2 or len(pb) < 2:
        return False
    feat_ned = sequence_feature_ned(pa, pb)
    if feat_ned > max_feature_ned:
        return False
    if feat_ned <= 0.10:
        return True
    return normalized_edit_distance(pa, pb) <= max_token_ned_moderate


_WORKSPACE_CACHE_MAXSIZE = 8
_WORKSPACE_ENGINE_CACHE: OrderedDict[
    tuple[int, int],
    tuple[
        weakref.ReferenceType[Any],
        weakref.ReferenceType[Any],
        tuple[ForwardRuleEngine, dict[str, tuple[Any, ...]]],
    ],
] = OrderedDict()
_DOMINANT_CLUSTER_CACHE: OrderedDict[
    tuple[int, int],
    tuple[
        weakref.ReferenceType[Any],
        weakref.ReferenceType[Any],
        dict[str, tuple[tuple[str, Any], ...]],
        dict[tuple[str, str], str | None],
    ],
] = OrderedDict()


def _get_dominant_cluster_cache_bucket(
    workspace: FamilyWorkspace,
    snap: Any,
) -> tuple[dict[str, tuple[tuple[str, Any], ...]], dict[tuple[str, str], str | None]]:
    """Return bounded per-(workspace, rev) pre-indexed clusters-by-concept and fallback cache."""
    key = (id(workspace), snap.rev)
    entry = _DOMINANT_CLUSTER_CACHE.get(key)
    if entry is not None:
        ws_ref, snap_ref, by_concept, results = entry
        if ws_ref() is workspace and snap_ref() is snap:
            _DOMINANT_CLUSTER_CACHE.move_to_end(key)
            return by_concept, results
        _DOMINANT_CLUSTER_CACHE.pop(key, None)

    raw_by_concept: dict[str, list[tuple[str, Any]]] = defaultdict(list)
    for cg_id, cg in sorted(snap.cognate_clusters.items()):
        cids_seen: set[str] = set()
        for fid in cg.form_ids:
            form = workspace.forms_by_id.get(fid)
            if form is not None:
                cids_seen.add(form.concept_id)
        if cg.origin == "semantic_shift" and cg.concept_id:
            cids_seen.add(cg.concept_id)
        for c_id in cids_seen:
            raw_by_concept[c_id].append((cg_id, cg))
    by_concept: dict[str, tuple[tuple[str, Any], ...]] = {
        c_id: tuple(items) for c_id, items in raw_by_concept.items()
    }
    results: dict[tuple[str, str], str | None] = {}
    _DOMINANT_CLUSTER_CACHE[key] = (
        weakref.ref(workspace),
        weakref.ref(snap),
        by_concept,
        results,
    )
    while len(_DOMINANT_CLUSTER_CACHE) > _WORKSPACE_CACHE_MAXSIZE:
        _DOMINANT_CLUSTER_CACHE.popitem(last=False)
    return by_concept, results


def _cluster_has_descendant_member(
    workspace: FamilyWorkspace,
    node_id: str,
    cg_id: str,
) -> bool:
    """Return True iff active cluster ``cg_id`` still contains >= 1 form from a descendant leaf of ``node_id``."""
    cg = workspace.current_snapshot.cognate_clusters.get(cg_id)
    if cg is None:
        return False
    leaves = set(workspace.descendant_leaves(node_id))
    return any(
        (f := workspace.forms_by_id.get(fid)) is not None and f.taxon_id in leaves
        for fid in cg.form_ids
    )


def _dominant_cluster_for_internal_child(
    workspace: FamilyWorkspace,
    child_node_id: str,
    concept_id: str,
) -> str | None:
    """Resolve the dominant descendant ``cg*`` cluster ID for an internal-node proto-form.

    1. Provenance-first: if ``child_node_id`` has a committed ``NodeProtoLexiconState``
       (or stored draft hypothesis) with a valid active ``source_cluster_by_concept[concept_id]``
       that still contains at least one descendant leaf member of ``child_node_id``,
       return it directly!
    2. Fallback heuristic (cached per ``(id(workspace), snap.rev)``): compute
       ``best_ned = min(proj_ned, raw_ned)`` across active descendant leaves (cascading
       ``child_node_id -> ... -> leaf`` branch rules via the per-revision cached forward engine)
       and rank by ``(affinity_tier, has_native, -round(best_ned, 2), len(active_fids), len(cg.form_ids))``
       so low-NED minority retentions are never hijacked by divergent majority innovations.
    """
    snap = workspace.current_snapshot
    if not snap.cognate_clusters:
        return None

    # 1. Direct provenance lookup from committed lexicon or draft hypothesis (always live, O(1)).
    proto_state = snap.node_proto_lexicons.get(child_node_id)
    if proto_state is not None:
        prov_cg = proto_state.source_cluster_by_concept.get(concept_id)
        if prov_cg is not None and _cluster_has_descendant_member(
            workspace, child_node_id, prov_cg
        ):
            return prov_cg
        if proto_state.hypothesis_id:
            hyp = workspace._node_hypotheses.get(proto_state.hypothesis_id)
            if hyp is not None:
                hyp_cg = hyp.get("source_cluster_by_concept", {}).get(concept_id)
                if hyp_cg is not None and _cluster_has_descendant_member(
                    workspace, child_node_id, hyp_cg
                ):
                    return hyp_cg
    else:
        draft_hyps = [
            h
            for h in workspace._node_hypotheses.values()
            if h.get("node_id") == child_node_id
            and concept_id in h.get("source_cluster_by_concept", {})
        ]
        if draft_hyps:
            latest_hyp = max(
                draft_hyps,
                key=lambda h: (
                    int("".join(ch for ch in str(h.get("hypothesis_id", "0")) if ch.isdigit()) or 0),
                    str(h.get("hypothesis_id", "")),
                ),
            )
            draft_cg = latest_hyp["source_cluster_by_concept"].get(concept_id)
            if draft_cg is not None and _cluster_has_descendant_member(
                workspace, child_node_id, draft_cg
            ):
                return draft_cg

    clusters_by_concept, fallback_cache = _get_dominant_cluster_cache_bucket(workspace, snap)
    cache_slot = (child_node_id, concept_id)
    if cache_slot in fallback_cache:
        return fallback_cache[cache_slot]

    candidate_clusters = clusters_by_concept.get(concept_id, ())
    if not candidate_clusters:
        fallback_cache[cache_slot] = None
        return None

    desc_leaves = workspace.descendant_leaves(child_node_id)
    proto_phon: tuple[str, ...] | None = (
        _phonetic_tokens(proto_state.proto_forms_by_concept[concept_id])
        if (proto_state is not None and concept_id in proto_state.proto_forms_by_concept)
        else None
    )

    # Lazily fetch per-revision cached forward engine if cascading child_node_id -> ... -> leaf is possible.
    engine: ForwardRuleEngine | None = None
    compiled_by_edge: dict[str, tuple[Any, ...]] = {}
    proj_by_leaf: dict[str, tuple[str, ...]] = {}
    if proto_phon and any(bool(rlist) for rlist in snap.branch_rules.values()):
        engine, compiled_by_edge = _compile_workspace_forward_engine(workspace)

    best_key: tuple[int, int, float, int, int] | None = None
    best_id: str | None = None
    for cg_id, cg in candidate_clusters:
        native_fids: list[str] = []
        shifted_anchor_fids: list[str] = []
        for fid in cg.form_ids:
            form = workspace.forms_by_id.get(fid)
            if form is None or form.taxon_id not in desc_leaves:
                continue
            if form.concept_id == concept_id:
                native_fids.append(fid)
            elif cg.origin == "semantic_shift" and cg.concept_id == concept_id:
                shifted_anchor_fids.append(fid)
        matching_fids = native_fids + shifted_anchor_fids
        if not matching_fids:
            continue
        non_borrowed_fids = [
            fid
            for fid in matching_fids
            if not is_borrowing_excluded_for_observer(
                workspace, snap.borrowings.get(fid), observer_node_id=child_node_id
            )
        ]
        active_fids = non_borrowed_fids or matching_fids
        best_ned = 0.0
        if proto_phon:
            neds: list[float] = []
            for fid in active_fids:
                form = workspace.forms_by_id[fid]
                em = snap.orthography_emendations.get(fid)
                raw_segs = em.emended_segments if em is not None else form.segments
                leaf_phon = _phonetic_tokens(raw_segs)
                raw_ned = stress_aware_feature_ned(
                    proto_phon, leaf_phon, target_stress_transcribed=False
                )
                proj_ned = raw_ned
                if engine is not None:
                    lid = form.taxon_id
                    if lid not in proj_by_leaf:
                        epath = _edge_path_between(snap, child_node_id, lid)
                        if epath and any(compiled_by_edge.get(ek) for ek in epath):
                            proj_by_leaf[lid] = _phonetic_tokens(
                                _cascade_edge_path(
                                    engine,
                                    compiled_by_edge,
                                    epath,
                                    proto_phon,
                                    concept_id=concept_id,
                                )
                            )
                        else:
                            proj_by_leaf[lid] = ()
                    if proj_by_leaf[lid]:
                        proj_ned = stress_aware_feature_ned(
                            proj_by_leaf[lid], leaf_phon, target_stress_transcribed=False
                        )
                neds.append(min(proj_ned, raw_ned))
            best_ned = min(neds) if neds else 1.0
        affinity_tier = 2 if best_ned <= 0.22 else (1 if best_ned <= 0.38 else 0)
        has_native = 1 if native_fids else 0
        key = (
            affinity_tier,
            has_native,
            -round(best_ned, 2),
            len(active_fids),
            len(cg.form_ids),
        )
        if best_key is None or key > best_key or (key == best_key and (best_id is None or cg_id < best_id)):
            best_key = key
            best_id = cg_id
    fallback_cache[cache_slot] = best_id
    return best_id


def _resolve_child_lexicons_for_node(
    workspace: FamilyWorkspace,
    node_id: str,
    *,
    concept_ids: Sequence[str] = (),
) -> tuple[tuple[str, ...], tuple[LanguageLexicon, ...], dict[str, dict[str, list[ResolvedNodeForm]]]]:
    """Build deterministic ``LanguageLexicon``s for every direct child of ``node_id``.

    Respects active ``cognate_clusters`` (``cg*``) and cross-concept ``semantic_shift``
    alignment units with dual fidelity:
    1. Every child preserves its forms under their **native** ``concept_id`` (keeping
       ``cognate_set_id = cg.cluster_id`` even when ``cg.origin == 'semantic_shift'``
       is anchored on another concept), so target-concept proto-forms remain
       reconstructible at any clade where ``>= 2`` daughters attest the shifted etymon
       inside that target concept — while deeper ancestors where only 1 child clade
       shifted into the target concept are NOT polluted.
    2. For each ``semantic_shift`` cluster anchored on ``C_anchor``, whenever at least
       one direct child of ``node_id`` attests ``cg`` natively in ``C_anchor``, any
       sibling child lacking a native ``cg`` witness in ``C_anchor`` projects its
       ``cg`` witness from ``C_other != C_anchor`` into ``C_anchor`` so ancestral
       ``C_anchor`` forms remain recoverable across both leaf-level and clade-level
       total replacement shifts.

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

    # Pass 1: Collect native forms per direct child keyed by native concept_id.
    # Each entry is (ResolvedNodeForm, cognate_set_id, is_proto_concept).
    native_entries: dict[str, dict[str, list[tuple[ResolvedNodeForm, str, bool]]]] = {
        cid: defaultdict(list) for cid in child_ids
    }
    for cid in child_ids:
        is_leaf_child = snap.nodes[cid].is_leaf
        forms_map, _ = resolve_node_forms(
            workspace,
            cid,
            concept_ids=fetch_tuple,
            exclude_borrowed=True,
            apply_morpheme_patterns=True,
            observer_node_id=node_id,
        )
        proto_concepts: set[str] = set(forms_map) if not is_leaf_child else set()
        if not is_leaf_child:
            # Meillet per-missing-concept fallback: committed proto-forms always take precedence,
            # while any concept absent from proto_concepts falls back to cid's best descendant
            # leaf witness keyed by its native concept_id — preferring non-paragogic descendant
            # leaves over predictable-paragoge leaves (e.g. uncommitted clade proxies above a
            # paragogic subclade + clean subclade) so proxy forms don't stamp false apocope.
            desc_leaves = sorted(workspace.descendant_leaves(cid))
            leaf_is_paragogic: dict[str, bool] = {}
            for lid in desc_leaves:
                full_cleaned = [
                    cleaned
                    for wf in workspace.wordlist_input.forms
                    if wf.taxon_id == lid
                    and wf.witness_role != "relic_archaism"
                    and (cleaned := _clean_non_tone(wf.segments))
                ]
                leaf_is_paragogic[lid] = _is_predictable_paragoge_peer(full_cleaned)
            merged_desc: dict[str, list[ResolvedNodeForm]] = defaultdict(list)
            merged_rank: dict[str, tuple[int, int, str]] = {}
            for lid in desc_leaves:
                l_map, _ = resolve_node_forms(
                    workspace,
                    lid,
                    concept_ids=fetch_tuple,
                    exclude_borrowed=True,
                    apply_morpheme_patterns=True,
                    observer_node_id=node_id,
                )
                l_para_pen = 1 if leaf_is_paragogic.get(lid, False) else 0
                for _c_orig, flist in l_map.items():
                    for rf in flist:
                        native_c = rf.concept_id
                        if native_c in proto_concepts:
                            continue
                        if fetch_concepts and native_c not in fetch_concepts:
                            continue
                        cg = form_to_cluster.get(rf.form_id)
                        new_sz = len(cg.form_ids) if cg is not None else 0
                        cand_rank = (l_para_pen, -new_sz, lid)
                        cur_list = merged_desc[native_c]
                        if not cur_list:
                            cur_list.append(rf)
                            merged_rank[native_c] = cand_rank
                        elif cand_rank < merged_rank[native_c]:
                            cur_list[0] = rf
                            merged_rank[native_c] = cand_rank
            if merged_desc:
                forms_map = {**merged_desc, **forms_map}

        for concept, flist in sorted(forms_map.items()):
            is_proto_concept = concept in proto_concepts
            for f in flist:
                if is_proto_concept:
                    native_c = concept
                    dom_cg = _dominant_cluster_for_internal_child(workspace, cid, concept)
                    lex_cog_id = dom_cg if dom_cg is not None else concept
                else:
                    native_c = f.concept_id
                    cg = form_to_cluster.get(f.form_id)
                    lex_cog_id = cg.cluster_id if cg is not None else native_c
                native_entries[cid][native_c].append((f, lex_cog_id, is_proto_concept))

    # Pass 2: Cross-concept semantic-shift projection onto anchor concept C_anchor.
    # Only project when >= 1 direct child of node_id attests cg natively in C_anchor
    # (confirming the shift occurred BELOW node_id rather than above node_id).
    # LanguageLexicon requires unique form_id per child across all concepts:
    # - When < 2 children attest cg natively in other_c (e.g. a single shifted child),
    #   keep the canonical form_id on the projected C_anchor LexicalForm and omit the
    #   unalignable singleton native LexicalForm (while preserving indexed_resolved[other_c]).
    # - When >= 2 children attest cg natively in other_c, emit BOTH using the canonical
    #   form_id on native other_c and a disambiguated '@shift:<anchor>' ID on C_anchor.
    projected_entries: dict[str, dict[str, list[tuple[ResolvedNodeForm, str, bool, str]]]] = {
        cid: defaultdict(list) for cid in child_ids
    }
    suppressed_native_lex_fids: dict[str, set[tuple[str, str]]] = {
        cid: set() for cid in child_ids
    }
    for cg in sorted(snap.cognate_clusters.values(), key=lambda x: x.cluster_id):
        if cg.origin != "semantic_shift":
            continue
        anchor_c = cg.concept_id
        if concept_filter and anchor_c not in concept_filter:
            continue
        native_anchor_children = {
            cid
            for cid in child_ids
            if any(
                cog_id == cg.cluster_id
                for _rf, cog_id, _is_proto in native_entries[cid].get(anchor_c, ())
            )
        }
        if not native_anchor_children:
            continue
        for cid in child_ids:
            if cid in native_anchor_children:
                continue
            # Prefer committed proto-form over descendant leaf fallback when selecting C_other witness.
            candidate_groups: list[tuple[int, str, list[tuple[ResolvedNodeForm, str, bool]]]] = []
            for other_c, entries in sorted(native_entries[cid].items()):
                if other_c == anchor_c:
                    continue
                matched = [e for e in entries if e[1] == cg.cluster_id]
                if matched:
                    has_proto = 0 if any(e[2] for e in matched) else 1
                    candidate_groups.append((has_proto, other_c, matched))
            if not candidate_groups:
                continue
            candidate_groups.sort(key=lambda item: (item[0], item[1]))
            chosen_other_c = candidate_groups[0][1]
            other_c_child_support = sum(
                1
                for ch_id in child_ids
                if any(
                    cog_id == cg.cluster_id
                    for _rf, cog_id, _ip in native_entries[ch_id].get(chosen_other_c, ())
                )
            )
            seen_proj_fids = {
                rf.form_id for rf, _cg, _ip, _lfid in projected_entries[cid][anchor_c]
            }
            for rf, cog_id, is_proto in candidate_groups[0][2]:
                if rf.form_id in seen_proj_fids:
                    continue
                if other_c_child_support >= 2:
                    proj_lex_fid = f"{rf.form_id}@shift:{anchor_c}"
                else:
                    proj_lex_fid = rf.form_id
                    suppressed_native_lex_fids[cid].add((chosen_other_c, rf.form_id))
                projected_entries[cid][anchor_c].append((rf, cog_id, is_proto, proj_lex_fid))
                seen_proj_fids.add(rf.form_id)

    # Pass 3: Build final LanguageLexicon & resolved_by_child maps.
    lexicons: list[LanguageLexicon] = []
    resolved_by_child: dict[str, dict[str, list[ResolvedNodeForm]]] = {}
    for cid in child_ids:
        indexed_resolved: dict[str, list[ResolvedNodeForm]] = defaultdict(list)
        lex_forms: list[LexicalForm] = []
        used_lex_fids: set[str] = set()
        all_concepts = sorted(
            set(native_entries[cid].keys()) | set(projected_entries[cid].keys())
        )
        for concept in all_concepts:
            if concept_filter and concept not in concept_filter:
                continue
            seen_fids: set[str] = set()
            combined: list[tuple[ResolvedNodeForm, str, bool, str, bool]] = [
                (rf, cog_id, is_proto, lex_fid, False)
                for rf, cog_id, is_proto, lex_fid in projected_entries[cid].get(concept, ())
            ] + [
                (
                    rf,
                    cog_id,
                    is_proto,
                    rf.form_id,
                    (concept, rf.form_id) in suppressed_native_lex_fids[cid],
                )
                for rf, cog_id, is_proto in native_entries[cid].get(concept, ())
            ]
            for f, lex_cog_id, _is_proto, raw_lex_fid, skip_lex_emit in combined:
                if f.form_id in seen_fids:
                    continue
                seen_fids.add(f.form_id)
                indexed_resolved[concept].append(f)
                if skip_lex_emit:
                    continue
                lex_fid = raw_lex_fid
                if lex_fid in used_lex_fids:
                    lex_fid = f"{raw_lex_fid}@{concept}"
                used_lex_fids.add(lex_fid)
                lex_forms.append(
                    LexicalForm(
                        form_id=lex_fid,
                        variety_id=cid,
                        concept_id=concept,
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
    """Align present clade child forms together with outgroup witnesses for one concept."""
    present_child_ids = tuple(cid for cid in child_ids if cid in child_forms_for_concept)
    if not present_child_ids:
        return None
    if not outgroup_forms_for_concept:
        return None
    ordered_keys: list[str] = list(present_child_ids)
    seqs: list[tuple[str, ...]] = [
        child_forms_for_concept[cid].phonetic_segments for cid in present_child_ids
    ]
    for og_id, og_segs in outgroup_forms_for_concept:
        if og_segs:
            ordered_keys.append(f"__og__:{og_id}")
            seqs.append(tuple(og_segs))
    if len(seqs) <= len(present_child_ids):
        return None
    if aligner_kind == "syllable_tier":
        aligned_rows, _roles, _score = align_sequences_syllable_tier(seqs)
    else:
        aligned_rows, _score = align_sequences_feature_msa(seqs)
    result = {k: tuple(row) for k, row in zip(ordered_keys, aligned_rows, strict=True)}
    width = len(aligned_rows[0]) if aligned_rows else 0
    for cid in child_ids:
        if cid not in result:
            result[cid] = (None,) * width
    return result


def _collect_homologous_outgroup_stats(
    joint_rows_by_concept: Mapping[str, dict[str, tuple[str | None, ...]]],
    child_ids: tuple[str, ...],
    target_reflexes: tuple[str | None, ...],
    concepts: Sequence[str],
    *,
    observed_segs: Sequence[str],
    branch_groups: Sequence[tuple[str, tuple[str, ...]]] | None = None,
) -> tuple[Counter[str], dict[str, float]]:
    """Count raw homologous outgroup hits and independent-branch fractions in ``[0, 1]``."""
    raw_counts: Counter[str] = Counter()
    obs_set = set(observed_segs)
    witness_to_branch: dict[str, str] = {}
    if branch_groups:
        for br_id, members in branch_groups:
            for mem in members:
                witness_to_branch[mem] = br_id

    branch_tok_weights: dict[str, defaultdict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    branch_event_totals: defaultdict[str, float] = defaultdict(float)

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
            per_branch_hits: dict[str, list[str]] = defaultdict(list)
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
                    raw_counts[tok] += 1
                    og_id = ok.split("__og__:", 1)[1]
                    br_id = witness_to_branch.get(og_id, og_id)
                    per_branch_hits[br_id].append(tok)
            for br_id, toks in per_branch_hits.items():
                if not toks:
                    continue
                w = 1.0 / float(len(toks))
                for tok in toks:
                    branch_tok_weights[br_id][tok] += w
                branch_event_totals[br_id] += 1.0

    active_branches = [br for br, tot in branch_event_totals.items() if tot > 0.0]
    og_fracs: dict[str, float] = {}
    if active_branches:
        denom = float(len(active_branches))
        all_toks = {
            tok for br in active_branches for tok in branch_tok_weights[br]
        }
        for tok in all_toks:
            frac = sum(
                branch_tok_weights[br].get(tok, 0.0) / branch_event_totals[br]
                for br in active_branches
            ) / denom
            og_fracs[tok] = min(1.0, max(0.0, frac))
    return raw_counts, og_fracs


def _collect_homologous_outgroup_tokens(
    joint_rows_by_concept: Mapping[str, dict[str, tuple[str | None, ...]]],
    child_ids: tuple[str, ...],
    target_reflexes: tuple[str | None, ...],
    concepts: Sequence[str],
    *,
    observed_segs: Sequence[str],
) -> Counter[str]:
    """Count outgroup tokens strictly at aligned columns homologous to ``target_reflexes``."""
    raw_counts, _ = _collect_homologous_outgroup_stats(
        joint_rows_by_concept,
        child_ids,
        target_reflexes,
        concepts,
        observed_segs=observed_segs,
    )
    return raw_counts


def _outgroup_branch_groups_for_node(
    workspace: FamilyWorkspace,
    node_id: str,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return deduplicated top-level independent external branches outside ``node_id``.

    Each entry is ``(branch_root_id, witness_node_ids)``:
    - If a sibling/external branch is a leaf or has a committed proto-lexicon,
      it is represented strictly by itself (NEVER double-counting descendant leaves).
    - If an external branch is an uncommitted internal clade, its witnesses are the
      deduplicated committed sub-clades and remaining uncommitted leaves beneath it,
      grouped under that single top-level branch so leaf count cannot inflate weight.
    """
    snap = workspace.current_snapshot
    if node_id == "Root" or node_id not in snap.nodes:
        return ()

    def _collect_branch_witnesses(branch_id: str) -> tuple[str, ...]:
        node = snap.nodes.get(branch_id)
        if node is None:
            return ()
        if node.is_leaf:
            return (branch_id,)
        lex = snap.node_proto_lexicons.get(branch_id)
        if lex is not None and lex.proto_forms_by_concept:
            return (branch_id,)
        witnesses: list[str] = []
        for ch in node.children:
            for w in _collect_branch_witnesses(ch):
                if w not in witnesses:
                    witnesses.append(w)
        return tuple(witnesses)

    groups: list[tuple[str, tuple[str, ...]]] = []
    seen_witnesses: set[str] = set()
    cur = node_id
    visited_anc: set[str] = {cur}
    while True:
        parent_id = snap.nodes[cur].parent_id
        if parent_id is None or parent_id in visited_anc:
            break
        visited_anc.add(parent_id)
        for sib in snap.nodes[parent_id].children:
            if sib == cur:
                continue
            wits = tuple(w for w in _collect_branch_witnesses(sib) if w not in seen_witnesses)
            if wits:
                groups.append((sib, wits))
                seen_witnesses.update(wits)
        cur = parent_id
    return tuple(groups)


def _outgroup_witnesses_for_node(
    workspace: FamilyWorkspace,
    node_id: str,
) -> tuple[str, ...]:
    """Return deduplicated top-level independent external witness IDs outside ``node_id``."""
    groups = _outgroup_branch_groups_for_node(workspace, node_id)
    outgroups: list[str] = []
    for _br, wits in groups:
        for w in wits:
            if w not in outgroups:
                outgroups.append(w)
    return tuple(outgroups)


def _extract_boundary_fusion_summary(
    aln_map: MultipleAlignmentMap,
    child_ids: tuple[str, ...],
) -> tuple[str, ...]:
    """Summarize partial width-1 boundary columns (e.g. fused vs explicit '-' suffixes)."""
    # Key: (side, boundary_tok, affix_shape) -> tracking counts, segmented/fused children, samples.
    stats: dict[tuple[str, str, str], dict[str, Any]] = {}
    for aln in aln_map.alignments:
        members_by_v = {m.variety_id: m for m in aln.members if not m.is_anchor}
        if not all(cid in members_by_v for cid in child_ids):
            continue
        present = tuple(
            cid
            for cid in child_ids
            if not members_by_v[cid].form_id.startswith("missing:")
            and any(t is not None for t in members_by_v[cid].aligned_segments)
        )
        if len(present) < 2:
            continue
        by_v = {cid: members_by_v[cid].aligned_segments for cid in present}
        width = len(by_v[present[0]])
        for c_idx in range(width):
            col = [by_v[cid][c_idx] for cid in present]
            # Restrict affix-fusion scanning strictly to '-' affix boundary columns
            # (exclude '+' compound boundaries so compounds like 'i f a + k o k - e'
            # are never emitted as bogus fused prefixes/suffixes).
            if not all(tok is None or tok == "-" for tok in col):
                continue
            seg_ch = [
                cid
                for cid, tok in zip(present, col)
                if tok == "-"
            ]
            # Filter fused_ch strictly to children with non-empty phonetic tokens on BOTH
            # sides of c_idx (prevents prefixless/suffixless children from inflating fused counts).
            fused_ch = [
                cid
                for cid, tok in zip(present, col)
                if tok is None
                and any(
                    t is not None and t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                    for t in by_v[cid][:c_idx]
                )
                and any(
                    t is not None and t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                    for t in by_v[cid][c_idx + 1 :]
                )
            ]
            if not seg_ch or not fused_ch:
                continue
            btok = "-"
            left_seg = [
                tuple(
                    t
                    for t in by_v[cid][:c_idx]
                    if t is not None and t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                )
                for cid in seg_ch
            ]
            right_seg = [
                tuple(
                    t
                    for t in by_v[cid][c_idx + 1 :]
                    if t is not None and t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                )
                for cid in seg_ch
            ]
            left_fused = [
                tuple(
                    t
                    for t in by_v[cid][:c_idx]
                    if t is not None and t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                )
                for cid in fused_ch
            ]
            right_fused = [
                tuple(
                    t
                    for t in by_v[cid][c_idx + 1 :]
                    if t is not None and t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                )
                for cid in fused_ch
            ]
            has_right = any(right_seg) and any(right_fused)
            has_left = any(left_seg) and any(left_fused)
            side: str | None = None
            affix_shape = ""
            if has_left and has_right:
                # Disambiguate prefix vs suffix when both sides are populated by comparing
                # shorter affix side (e.g. 'u-teɟip' -> prefix 'u-' instead of suffix '-teɟip').
                med_l = statistics.median(len(x) for x in left_seg if x)
                med_r = statistics.median(len(x) for x in right_seg if x)
                if med_l < med_r and med_l <= 3:
                    non_empty_l = ["".join(lf) for lf in left_seg if lf]
                    if non_empty_l:
                        affix_shape = Counter(non_empty_l).most_common(1)[0][0]
                        side = "prefix"
                else:
                    non_empty_r = ["".join(r) for r in right_seg if r]
                    if non_empty_r:
                        affix_shape = Counter(non_empty_r).most_common(1)[0][0]
                        side = "suffix"
            elif has_right:
                non_empty_r = ["".join(r) for r in right_seg if r]
                if non_empty_r:
                    affix_shape = Counter(non_empty_r).most_common(1)[0][0]
                    side = "suffix"
            elif has_left:
                non_empty_l = ["".join(lf) for lf in left_seg if lf]
                if non_empty_l:
                    affix_shape = Counter(non_empty_l).most_common(1)[0][0]
                    side = "prefix"
            if side is None or not affix_shape:
                continue
            key = (side, btok, affix_shape)
            entry = stats.setdefault(
                key,
                {
                    "concepts": set(),
                    "seg_counts": Counter(),
                    "fused_counts": Counter(),
                },
            )
            entry["concepts"].add(aln.concept_id)
            for cid in seg_ch:
                entry["seg_counts"][cid] += 1
            for cid in fused_ch:
                entry["fused_counts"][cid] += 1

    if not stats:
        return ()
    ranked = sorted(
        stats.items(),
        key=lambda kv: (-len(kv[1]["concepts"]), kv[0]),
    )
    lines: list[str] = []
    for (side, btok, shape), entry in ranked[:10]:
        c_sorted = sorted(entry["concepts"])
        seg_list = [cid for cid, _ in entry["seg_counts"].most_common(6)]
        fused_list = [cid for cid, _ in entry["fused_counts"].most_common(6)]
        label = f"{btok}{shape}" if side == "suffix" else f"{shape}{btok}"
        lines.append(
            f"{side} '{label}' ({len(c_sorted)} concepts): segmented in {seg_list}; "
            f"fused in {fused_list} (samples: {c_sorted[:4]})"
        )
    return tuple(lines)


def _classify_unaligned_concepts_for_node(
    workspace: FamilyWorkspace,
    node_id: str,
    child_ids: tuple[str, ...],
    aligned_concept_ids: set[str],
) -> tuple[dict[str, int], dict[str, tuple[str, ...]]]:
    """Classify unaligned concepts on ``node_id`` by reason using observer-aware borrowing checks."""
    snap = workspace.current_snapshot
    all_concepts = tuple(workspace.wordlist_input.concept_ids)
    missing_concepts = tuple(cid for cid in all_concepts if cid not in aligned_concept_ids)
    if not missing_concepts:
        return {}, {}

    form_to_cluster: dict[str, Any] = {}
    for cg in sorted(snap.cognate_clusters.values(), key=lambda x: x.cluster_id):
        for fid in cg.form_ids:
            form_to_cluster[fid] = cg

    # Per concept: list of (child_id, form_id, cluster_id, is_excluded_borrowed)
    entries_by_c: dict[str, list[tuple[str, str, str | None, bool]]] = defaultdict(list)
    for cid in child_ids:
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
                    excl = is_borrowing_excluded_for_observer(
                        workspace, b_ann, observer_node_id=node_id
                    )
                    cg = form_to_cluster.get(rf.form_id)
                    entries_by_c[c_id].append(
                        (cid, rf.form_id, cg.cluster_id if cg is not None else None, excl)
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
                        entries_by_c[c_id].append((cid, rf.form_id, dom_cg, False))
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
                            excl = is_borrowing_excluded_for_observer(
                                workspace, b_ann, observer_node_id=node_id
                            )
                            cg = form_to_cluster.get(rf.form_id)
                            entries_by_c[c_id].append(
                                (cid, rf.form_id, cg.cluster_id if cg is not None else None, excl)
                            )

    reason_counts: Counter[str] = Counter()
    reason_samples: dict[str, list[str]] = defaultdict(list)
    for c_id in missing_concepts:
        c_entries = entries_by_c.get(c_id, ())
        non_borrowed = [e for e in c_entries if not e[3]]
        non_borrowed_children = {e[0] for e in non_borrowed}
        borrowed_children = {e[0] for e in c_entries if e[3]}
        all_children_present = {e[0] for e in c_entries}
        shifted_anchors = [
            snap.cognate_clusters[e[2]].concept_id
            for e in non_borrowed
            if e[2] is not None
            and e[2] in snap.cognate_clusters
            and snap.cognate_clusters[e[2]].origin == "semantic_shift"
            and snap.cognate_clusters[e[2]].concept_id != c_id
        ]
        if not c_entries:
            key = "unattested_in_children"
        elif (
            len(non_borrowed_children) < 2
            and bool(borrowed_children)
            and (len(all_children_present) >= 2 or len(non_borrowed_children) == 0)
        ):
            key = "excluded_by_borrowing_quarantine"
        elif shifted_anchors:
            key = "linked_to_semantic_shift_anchor"
        elif len(non_borrowed_children) == 1:
            key = "single_child_attested"
        else:
            has_multi = any(
                e[2] is not None
                and e[2] in snap.cognate_clusters
                and len(snap.cognate_clusters[e[2]].form_ids) >= 2
                for e in non_borrowed
            )
            key = (
                "split_across_cognate_clusters"
                if has_multi
                else "split_across_singleton_cognate_clusters"
            )
        reason_counts[key] += 1
        if len(reason_samples[key]) < 8:
            reason_samples[key].append(c_id)

    return (
        {k: reason_counts[k] for k in sorted(reason_counts)},
        {k: tuple(v) for k, v in sorted(reason_samples.items())},
    )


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
    boundary_fusion_summary: tuple[str, ...] = ()
    unaligned_concept_summary: dict[str, int] = Field(default_factory=dict)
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

    supports_stress = node_supports_proto_stress(workspace, args.node_id)

    # Sample concepts, genuine-deletion flags, and present-child counts per pattern reflexes.
    concepts_by_reflexes: dict[tuple[str | None, ...], list[str]] = defaultdict(list)
    has_real_deletion_by_reflexes: dict[tuple[str | None, ...], bool] = defaultdict(bool)
    present_indices_by_reflexes: dict[tuple[str | None, ...], set[int]] = defaultdict(set)
    for aln in aln_map.alignments:
        members_by_v = {m.variety_id: m for m in aln.members if not m.is_anchor}
        if not all(cid in members_by_v for cid in child_ids):
            continue
        by_v = {cid: members_by_v[cid].aligned_segments for cid in child_ids}
        is_present_child = [
            not members_by_v[cid].form_id.startswith("missing:") for cid in child_ids
        ]
        width = len(by_v[child_ids[0]])
        for c_idx in range(width):
            tup = tuple(by_v[cid][c_idx] for cid in child_ids)
            has_real_deletion_by_reflexes.setdefault(tup, False)
            if len(concepts_by_reflexes[tup]) < 5 and aln.concept_id not in concepts_by_reflexes[tup]:
                concepts_by_reflexes[tup].append(aln.concept_id)
            for idx, (seg, present) in enumerate(zip(tup, is_present_child)):
                if present:
                    present_indices_by_reflexes[tup].add(idx)
                    if seg is None:
                        has_real_deletion_by_reflexes[tup] = True

    # Outgroup reflex hints via homologous aligned columns over deduplicated independent branches.
    outgroup_branch_groups = _outgroup_branch_groups_for_node(workspace, args.node_id)
    outgroup_ids = tuple(w for _br, wits in outgroup_branch_groups for w in wits)
    outgroup_forms_by_c: dict[str, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
    for og_id in outgroup_ids[:12]:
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
        eff_non_null = (
            non_null
            if supports_stress
            else {
                strip_stress_marks(seg)
                for seg in non_null
                if strip_stress_marks(seg)
            }
        )
        has_real_del = has_real_deletion_by_reflexes.get(
            cset.segments,
            any(seg is None for seg in cset.segments),
        )
        samples = tuple(concepts_by_reflexes.get(cset.segments, ())[:4])
        if len(eff_non_null) <= 1 and not has_real_del:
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
                og_counts, og_fracs = _collect_homologous_outgroup_stats(
                    joint_rows_cache,
                    child_ids,
                    cset.segments,
                    samples,
                    observed_segs=sorted(non_null),
                    branch_groups=outgroup_branch_groups,
                )
                if og_counts:
                    n_present = len(
                        present_indices_by_reflexes.get(cset.segments) or range(len(child_ids))
                    )
                    # Enforce 3-regime subclade parsimony rule for outgroup_hint:
                    if len(eff_non_null) <= 1:
                        # Regime 1: all attesting children agree on 1 segment (with a deletion on a present child).
                        # Never emit an unattested outgroup override; emit ancestor_innovation_cue only when
                        # >= 2 children attest the segment (a single attester is a parsimony tie).
                        in_seg = next(iter(sorted(eff_non_null))) if eff_non_null else ""
                        top_s, top_n = min(
                            og_counts.items(),
                            key=lambda kv: (-og_fracs.get(kv[0], 0.0), -kv[1], kv[0]),
                        )
                        top_s_eff = top_s if supports_stress else (strip_stress_marks(top_s) or top_s)
                        n_att = sum(
                            1
                            for s in cset.segments
                            if s is not None and (supports_stress or strip_stress_marks(s))
                        )
                        if in_seg and top_s_eff != in_seg:
                            if n_att >= 2:
                                og_hint = (
                                    f"ancestor_innovation_cue: all attesting children agree on '{in_seg}' "
                                    f"(outgroups attest '{top_s}' — likely parent->{args.node_id} shift; "
                                    f"reconstruct *{in_seg} here and *{top_s} at parent)"
                                )
                            else:
                                og_hint = (
                                    f"outgroups attest '{top_s}' ({top_n} homologous hits; "
                                    "single attesting child: node-level vs child-level shift ambiguous)"
                                )
                        elif in_seg and top_s_eff == in_seg:
                            og_hint = f"outgroups attest '{top_s}' ({top_n} homologous hits)"
                    elif len(eff_non_null) < n_present:
                        # Regime 2: 2 <= len(eff_non_null_in_clade) < len(present_children):
                        # restrict outgroup_hint strictly to states attested inside node_id.
                        in_clade_ranked = sorted(
                            (
                                (s, cnt)
                                for s, cnt in og_counts.items()
                                if (s if supports_stress else (strip_stress_marks(s) or s)) in eff_non_null
                            ),
                            key=lambda kv: (-og_fracs.get(kv[0], 0.0), -kv[1], kv[0]),
                        )
                        if in_clade_ranked:
                            top_s, top_n = in_clade_ranked[0]
                            og_hint = f"outgroups attest '{top_s}' ({top_n} homologous hits)"
                    else:
                        # Regime 3: every present child distinct (len(eff_non_null) == n_present >= 2):
                        # admit top homologous outgroup state only when in-clade OR exceeding ingroup
                        # outgroup support OR og_frac >= 0.5.
                        max_in_frac = max(
                            (
                                og_fracs.get(s, 0.0)
                                for s in og_counts
                                if (s if supports_stress else (strip_stress_marks(s) or s)) in eff_non_null
                            ),
                            default=0.0,
                        )
                        ranked_all = sorted(
                            og_counts.items(),
                            key=lambda kv: (-og_fracs.get(kv[0], 0.0), -kv[1], kv[0]),
                        )
                        for cand_s, cand_n in ranked_all:
                            c_frac = og_fracs.get(cand_s, 0.0)
                            cand_eff = cand_s if supports_stress else (strip_stress_marks(cand_s) or cand_s)
                            if cand_eff in eff_non_null or c_frac > max_in_frac or c_frac >= 0.5:
                                og_hint = f"outgroups attest '{cand_s}' ({cand_n} homologous hits)"
                                break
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
        concept_forms_for_cons = {
            cid: {
                concept: flist[0].segments
                for concept, flist in resolved_by_child[cid].items()
                if flist
            }
            for cid in child_ids
        }
        corr_tuples = [cset.segments for cset in pattern_sets for _ in range(min(cset.support, 5))]
        conservatism_reports = compute_child_conservatism_reports(
            forms_for_cons,
            correspondence_tuples=corr_tuples,
            taxon_order=child_ids,
            concept_forms_by_taxon=concept_forms_for_cons,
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

    aligned_cids = {aln.concept_id for aln in aln_map.alignments}
    unaligned_counts, unaligned_samples = _classify_unaligned_concepts_for_node(
        workspace,
        args.node_id,
        child_ids,
        aligned_cids,
    )
    boundary_fusion_summary = _extract_boundary_fusion_summary(aln_map, child_ids)

    if args.node_id != "Root":
        og_corrob = _collect_outgroup_corroborated_single_child_concepts(
            workspace,
            args.node_id,
            child_ids,
            resolved_by_child,
            already_present_concepts=aligned_cids,
        )
        if og_corrob:
            sample_og = sorted(og_corrob)[:6]
            alerts.append(
                f"outgroup_corroborated_single_child:{len(og_corrob)} concept(s) "
                f"{sample_og} attested in 1 child of {args.node_id} + external outgroup/ancestor "
                "(automatically retained during test_proto_assembly)."
            )
    elif unaligned_samples.get("single_child_attested"):
        sample_root_sc = list(unaligned_samples["single_child_attested"][:6])
        alerts.append(
            f"root_single_child_attested:{unaligned_counts['single_child_attested']} concept(s) "
            f"{sample_root_sc} attested in only 1 direct child of Root "
            "(inspect via get_alignments; single-lexeme concepts may be retained during assembly)."
        )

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
        boundary_fusion_summary=boundary_fusion_summary,
        unaligned_concept_summary=unaligned_counts,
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
                        if b_ann is not None and is_borrowing_excluded_for_observer(
                            workspace, b_ann, observer_node_id=args.node_id
                        ):
                            b_status: str | None = "borrowed"
                            row_badge = f"{base_badge} [borrowed-loan]"
                        elif b_ann is not None and b_ann.status == "suspect":
                            b_status = "suspect"
                            row_badge = f"{base_badge} [suspect-loan]"
                        else:
                            b_status = None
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
                                if b_ann is not None and is_borrowing_excluded_for_observer(
                                    workspace, b_ann, observer_node_id=args.node_id
                                ):
                                    b_status = "borrowed"
                                elif b_ann is not None and b_ann.status == "suspect":
                                    b_status = "suspect"
                                else:
                                    b_status = None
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
                has_multi_taxon_cluster = any(
                    cf.cluster_id is not None
                    and cf.cluster_id in snap.cognate_clusters
                    and len(snap.cognate_clusters[cf.cluster_id].form_ids) >= 2
                    for cf in non_borrowed
                )
                if has_multi_taxon_cluster:
                    reason = (
                        "split_across_cognate_clusters "
                        "(multiple multi-taxon cognate clusters exist across children; inspect for "
                        "cross-clade lexical replacement, mark_borrowing, link_semantic_shift, or "
                        "edit_cognate_clusters action='merge_forms')"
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
    outgroup_branch_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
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
    supports_stress = node_supports_proto_stress(workspace, args.node_id)
    matched_concepts: list[str] = []
    # Collect per-present-child flanking phonological contexts (ref, left, right, word_final)
    # and genuine present-child deletions across all matched occurrences of target_reflexes.
    contexts_by_child_pos: dict[int, list[tuple[str | None, str | None, str | None, bool]]] = defaultdict(list)
    has_genuine_deletion = False
    for aln in aln_map.alignments:
        members_by_v = {m.variety_id: m for m in aln.members if not m.is_anchor}
        if not all(cid in members_by_v for cid in child_ids):
            continue
        by_v = {cid: members_by_v[cid].aligned_segments for cid in child_ids}
        is_present_child = [
            not members_by_v[cid].form_id.startswith("missing:") for cid in child_ids
        ]
        width = len(by_v[child_ids[0]])
        matched_in_aln = False
        for c_idx in range(width):
            if tuple(by_v[cid][c_idx] for cid in child_ids) != target_reflexes:
                continue
            matched_in_aln = True
            for ch_pos, (ch_id, is_pres) in enumerate(zip(child_ids, is_present_child)):
                if not is_pres:
                    continue
                row = by_v[ch_id]
                ref_tok = row[c_idx]
                if ref_tok is None:
                    has_genuine_deletion = True
                left_tok: str | None = None
                for k in range(c_idx - 1, -1, -1):
                    t_k = row[k]
                    if t_k is not None and t_k not in MORPHOLOGICAL_BOUNDARY_TOKENS:
                        left_tok = t_k
                        break
                right_tok: str | None = None
                for k in range(c_idx + 1, width):
                    t_k = row[k]
                    if t_k is not None and t_k not in MORPHOLOGICAL_BOUNDARY_TOKENS:
                        right_tok = t_k
                        break
                contexts_by_child_pos[ch_pos].append(
                    (ref_tok, left_tok, right_tok, right_tok is None)
                )
        if matched_in_aln and aln.concept_id not in matched_concepts:
            matched_concepts.append(aln.concept_id)

    if not contexts_by_child_pos and any(r is None for r in target_reflexes):
        has_genuine_deletion = True

    outgroup_branch_groups = _outgroup_branch_groups_for_node(workspace, args.node_id)
    outgroup_ids = tuple(w for _br, wits in outgroup_branch_groups for w in wits)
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

    outgroup_counts, outgroup_fracs = _collect_homologous_outgroup_stats(
        joint_rows_by_concept,
        child_ids,
        target_reflexes,
        matched_concepts,
        observed_segs=observed_segs,
        branch_groups=outgroup_branch_groups,
    )

    # Opt-in paradigm internal reconstruction signals (0 CPU when include_paradigms=False!).
    # Strict 4-condition gate:
    # (a) sig.variety_id descends from some child ch_pos of args.node_id;
    # (b) that child's reflex in this pattern equals sig.neutralized_segment
    #     (stripping stress when not supports_stress);
    # (c) sig.proposed_underlying_segment is attested in observed_segs (never inject unattested IR);
    # (d) concept overlap with matched_concepts (without overlap, scale bonus weight by 0.5).
    ir_signals: tuple[InternalReconstructionSignal, ...] = ()
    ir_weight_by_cand: dict[str, float] = {}
    if workspace.wordlist_input.include_paradigms and workspace.wordlist_input.paradigms:
        desc_leaves = sorted(workspace.descendant_leaves(args.node_id))
        report = analyze_family_paradigms(
            workspace.wordlist_input.paradigms,
            variety_ids=desc_leaves,
        )
        leaf_to_child_pos: dict[str, int] = {}
        for ch_pos, ch_id in enumerate(child_ids):
            for leaf in workspace.descendant_leaves(ch_id):
                leaf_to_child_pos[leaf] = ch_pos

        def _norm_ir_seg(seg: str) -> str:
            if supports_stress:
                return seg
            return strip_stress_marks(seg) or seg

        observed_norm_to_cands: dict[str, list[str]] = defaultdict(list)
        for seg in observed_segs:
            observed_norm_to_cands[_norm_ir_seg(seg)].append(seg)
        matched_concept_set = set(matched_concepts)

        relevant_sigs: list[InternalReconstructionSignal] = []
        for sig in report.signals:
            ch_pos = leaf_to_child_pos.get(sig.variety_id)
            if ch_pos is None or ch_pos >= len(target_reflexes):
                continue
            ch_reflex = target_reflexes[ch_pos]
            if ch_reflex is None:
                continue
            if _norm_ir_seg(ch_reflex) != _norm_ir_seg(sig.neutralized_segment):
                continue
            prop_norm = _norm_ir_seg(sig.proposed_underlying_segment)
            matched_cands = observed_norm_to_cands.get(prop_norm)
            if not matched_cands:
                continue
            relevant_sigs.append(sig)
            ir_w = min(1.0, max(0.0, float(sig.log_bayes_factor)) / 3.0)
            if not (set(sig.alternating_concept_ids) & matched_concept_set):
                ir_w *= 0.5
            for cand_seg in matched_cands:
                if ir_w > ir_weight_by_cand.get(cand_seg, 0.0):
                    ir_weight_by_cand[cand_seg] = ir_w
        ir_signals = tuple(relevant_sigs)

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

    # 3-regime subclade parsimony rule for candidate pool admission:
    non_null_in_clade = set(observed_segs)
    eff_non_null_in_clade = (
        non_null_in_clade
        if supports_stress
        else {strip_stress_marks(s) for s in non_null_in_clade if strip_stress_marks(s)}
    )
    n_present = len(contexts_by_child_pos) if contexts_by_child_pos else len(target_reflexes)
    extra_ambig_pool = {opt for opts in ambig_options_by_child_idx.values() for opt in opts}
    admitted_outgroup_pool: set[str] = set()
    ancestor_innovation_cue: str | None = None

    if len(eff_non_null_in_clade) <= 1:
        # Regime 1: unanimous across all attesting children (incl. partial-presence (None,'o','o')).
        # NEVER inject unattested outgroup overrides; emit explicit ancestor_innovation_cue only
        # when >= 2 children attest the segment (a single attester is a parsimony tie).
        if outgroup_counts and eff_non_null_in_clade:
            in_seg = next(iter(sorted(eff_non_null_in_clade)))
            top_og_s, top_og_n = min(
                outgroup_counts.items(),
                key=lambda kv: (-outgroup_fracs.get(kv[0], 0.0), -kv[1], kv[0]),
            )
            top_og_eff = top_og_s if supports_stress else (strip_stress_marks(top_og_s) or top_og_s)
            n_att = sum(
                1
                for s in target_reflexes
                if s is not None and (supports_stress or strip_stress_marks(s))
            )
            if top_og_eff != in_seg:
                if n_att >= 2:
                    ancestor_innovation_cue = (
                        f"ancestor_innovation_cue: all attesting children agree on '{in_seg}' "
                        f"(outgroups attest '{top_og_s}' — likely parent->{args.node_id} shift; "
                        f"reconstruct *{in_seg} here and *{top_og_s} at parent)"
                    )
                else:
                    ancestor_innovation_cue = (
                        f"outgroups attest '{top_og_s}' ({top_og_n} homologous hits; "
                        "single attesting child: node-level vs child-level shift ambiguous)"
                    )
    elif len(eff_non_null_in_clade) < n_present:
        # Regime 2: 2 <= len(eff_non_null_in_clade) < len(present_children):
        # restrict outgroup pool strictly to in-clade reflexes (+ ambiguous_slots).
        admitted_outgroup_pool = set()
    elif len(eff_non_null_in_clade) == n_present and n_present >= 2:
        # Regime 3: every present child has a distinct reflex (e.g. ('t','d')):
        # admit top homologous outgroup state(s) only when exceeding ingroup outgroup support
        # OR og_frac >= 0.5.
        max_in_og_frac = max(
            (
                outgroup_fracs.get(s, 0.0)
                for s in outgroup_counts
                if (s if supports_stress else (strip_stress_marks(s) or s)) in eff_non_null_in_clade
            ),
            default=0.0,
        )
        ranked_og = sorted(
            outgroup_counts.items(),
            key=lambda kv: (-outgroup_fracs.get(kv[0], 0.0), -kv[1], kv[0]),
        )
        for og_s, _og_n in ranked_og[:4]:
            o_frac = outgroup_fracs.get(og_s, 0.0)
            og_eff = og_s if supports_stress else (strip_stress_marks(og_s) or og_s)
            if og_eff not in eff_non_null_in_clade and (o_frac > max_in_og_frac or o_frac >= 0.5):
                admitted_outgroup_pool.add(og_s)

    base_pool = set(observed_segs) | extra_ambig_pool | admitted_outgroup_pool
    if has_genuine_deletion:
        base_pool.add("Ø")
    candidate_pool = sorted(base_pool)
    max_cand_og_frac = max(
        (outgroup_fracs.get(c, 0.0) for c in candidate_pool if c != "Ø"),
        default=0.0,
    )

    scored_cands: list[PolarizeCandidateScore] = []
    for cand in candidate_pool:
        cand_src: str | None = None if cand == "Ø" else cand
        nat_log_p = 0.0
        if contexts_by_child_pos:
            for ch_pos, obs_contexts in sorted(contexts_by_child_pos.items()):
                amb_opts = ambig_options_by_child_idx.get(ch_pos)
                col_sum = 0.0
                for ref_tok, left_tok, right_tok, is_wf in obs_contexts:
                    if amb_opts and cand_src is not None and cand_src in amb_opts:
                        col_sum += log_naturalness_prior(cand_src, cand_src)
                    else:
                        col_sum += log_naturalness_prior(
                            cand_src,
                            ref_tok,
                            left=left_tok,
                            right=right_tok,
                            word_final=is_wf,
                        )
                nat_log_p += col_sum / float(len(obs_contexts))
        else:
            for ch_pos, ref in enumerate(target_reflexes):
                amb_opts = ambig_options_by_child_idx.get(ch_pos)
                if amb_opts and cand_src is not None and cand_src in amb_opts:
                    nat_log_p += log_naturalness_prior(cand_src, cand_src)
                else:
                    nat_log_p += log_naturalness_prior(cand_src, ref)
        og_cnt = outgroup_counts.get(cand, 0) if cand != "Ø" else 0
        og_frac = outgroup_fracs.get(cand, 0.0) if cand != "Ø" else 0.0
        raw_ir_w = ir_weight_by_cand.get(cand, 0.0)
        ir_vetoed = og_frac == 0.0 and max_cand_og_frac >= 0.5
        eff_ir_w = 0.0 if ir_vetoed else raw_ir_w
        ir_hit = eff_ir_w > 0.0
        combined = round(nat_log_p + 3.0 * og_frac + 1.0 * eff_ir_w, 4)
        scored_cands.append(
            PolarizeCandidateScore(
                candidate_segment=cand,
                outgroup_attestation_count=og_cnt,
                outgroup_branch_fraction=round(og_frac, 4),
                naturalness_log_prior=round(nat_log_p, 4),
                paradigm_ir_supported=ir_hit,
                combined_score=combined,
            )
        )
    scored_cands.sort(key=lambda c: (-c.combined_score, c.candidate_segment))

    note = (
        f"Polarized {resolved_pid or target_reflexes} across {len(matched_concepts)} concept(s) "
        f"with {len(outgroup_branch_groups)} independent outgroup branch(es)"
        + (f" ({len(outgroup_ids)} witness(es))" if len(outgroup_ids) != len(outgroup_branch_groups) else "")
        + (f" and {len(ir_signals)} paradigm IR signal(s)" if ir_signals else "")
        + (f"; {ancestor_innovation_cue}" if ancestor_innovation_cue else "")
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

    @field_validator("proto_segment", mode="before")
    @classmethod
    def _validate_proto_segment(cls, value: object, info: ValidationInfo) -> object:
        return validate_live_proto_segment(value, info)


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
    drop_concept_overrides: tuple[NonEmptyStr, ...] = ()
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

    @field_validator("concept_overrides", mode="after")
    @classmethod
    def _normalize_concept_overrides(
        cls, value: dict[str, tuple[str, ...]]
    ) -> dict[str, tuple[str, ...]]:
        normalized: dict[str, tuple[str, ...]] = {}
        for cid, segs in value.items():
            clean = sanitize_assembled_boundaries(
                reattach_standalone_stress_tokens(segs)
            )
            if not clean:
                raise ValueError(
                    f"concept_overrides[{cid!r}] must contain at least one non-boundary "
                    "segment after boundary sanitization."
                )
            normalized[cid] = clean
        return normalized


class AssembledConceptPreview(WorkbenchModel):
    concept_id: NonEmptyStr
    top1_segments: tuple[str, ...]
    candidate_count: int = Field(ge=1)
    top_candidates: tuple[tuple[str, ...], ...] = ()
    unaccounted_columns: int = Field(default=0, ge=0)
    changed_from_base: bool = False
    source_kind: Literal[
        "aligned",
        "outgroup_single_child",
        "cross_subtree",
        "binary_root_etymon_tie_candidate",
        "override",
    ] = "aligned"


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
    target_concept_count: int = Field(default=0, ge=0)
    missing_concept_ids: tuple[NonEmptyStr, ...] = ()
    changed_concept_count: int = Field(default=0, ge=0)
    changed_by_patch_count: int = Field(default=0, ge=0)
    changed_vs_committed_count: int | None = Field(default=None, ge=0)
    rebound_drift_concept_ids: tuple[NonEmptyStr, ...] = ()
    legacy_rebound_baseline: bool = False
    unaccounted_column_rate: float = Field(ge=0.0, le=1.0)
    tie_break_policy: str
    residue_witness_child_id: NonEmptyStr | None = None
    residue_policy: Literal["retain_from_witness", "drop"] | None = None
    fallback_witness_concept_counts: dict[str, int] = Field(default_factory=dict)
    top_unaccounted_patterns: tuple[str, ...] = ()
    concepts: tuple[AssembledConceptPreview, ...] = ()
    advisories: tuple[str, ...] = ()


HIGH_UNACCOUNTED_COLUMN_RATE_ADVISORY_THRESHOLD = 0.22


def _compile_workspace_forward_engine(
    workspace: FamilyWorkspace,
    extra_lexicons: Mapping[str, NodeProtoLexiconState] | None = None,
    branch_rules_override: Mapping[str, Sequence[Any]] | None = None,
) -> tuple[ForwardRuleEngine, dict[str, tuple[Any, ...]]]:
    """Build (or retrieve cached) ``ForwardRuleEngine`` and compiled edge-rule map for ``workspace``."""
    snap = workspace.current_snapshot
    use_cache = extra_lexicons is None and branch_rules_override is None
    cache_key = (id(workspace), snap.rev)
    if use_cache:
        entry = _WORKSPACE_ENGINE_CACHE.get(cache_key)
        if entry is not None:
            ws_ref, snap_ref, cached_val = entry
            if ws_ref() is workspace and snap_ref() is snap:
                _WORKSPACE_ENGINE_CACHE.move_to_end(cache_key)
                return cached_val
            _WORKSPACE_ENGINE_CACHE.pop(cache_key, None)

    lex_source = extra_lexicons if extra_lexicons is not None else snap.node_proto_lexicons
    rules_source = (
        branch_rules_override
        if branch_rules_override is not None
        else snap.branch_rules
    )
    all_tokens = sorted(
        {unicodedata.normalize("NFC", tok) for f in workspace.wordlist_input.forms for tok in f.segments}
        | {
            unicodedata.normalize("NFC", tok)
            for lp in lex_source.values()
            for segs in lp.proto_forms_by_concept.values()
            for tok in segs
        }
    )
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
        candidate_inventory=all_tokens,
    )
    compiled_by_edge: dict[str, tuple[Any, ...]] = {}
    for edge_key, raw_rules in rules_source.items():
        parsed_list: list[Any] = []
        for r in raw_rules:
            try:
                parsed_list.append(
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
        compiled_by_edge[edge_key] = tuple(parsed_list)
    result = (engine, compiled_by_edge)
    if use_cache:
        _WORKSPACE_ENGINE_CACHE[cache_key] = (
            weakref.ref(workspace),
            weakref.ref(snap),
            result,
        )
        while len(_WORKSPACE_ENGINE_CACHE) > _WORKSPACE_CACHE_MAXSIZE:
            _WORKSPACE_ENGINE_CACHE.popitem(last=False)
    return result


def _cascade_edge_path(
    engine: ForwardRuleEngine,
    compiled_by_edge: Mapping[str, tuple[Any, ...]],
    edge_keys: Sequence[str],
    segments: Sequence[str],
    *,
    concept_id: str,
) -> tuple[str, ...]:
    """Cascade ``segments`` forward through every directed edge in ``edge_keys``."""
    cur = tuple(unicodedata.normalize("NFC", t) for t in segments)
    for ek in edge_keys:
        rules = compiled_by_edge.get(ek, ())
        if rules and cur:
            cur = engine.apply_cascade(rules, cur, concept_id=concept_id).predicted_segments
    return cur


def _edge_path_between(
    snap: Any,
    ancestor_id: str,
    descendant_id: str,
    *,
    nodes_override: Mapping[str, Any] | None = None,
) -> tuple[str, ...] | None:
    """Return directed edge keys ``('A->X', ..., 'Y->D')`` if ``ancestor_id`` is an ancestor of ``descendant_id``."""
    if ancestor_id == descendant_id:
        return ()
    nodes_map = nodes_override if nodes_override is not None else snap.nodes
    edges_rev: list[str] = []
    cur: str | None = descendant_id
    seen: set[str] = set()
    while cur is not None and cur not in seen:
        seen.add(cur)
        node = nodes_map.get(cur)
        if node is None or node.parent_id is None:
            return None
        parent = node.parent_id
        edges_rev.append(f"{parent}->{cur}")
        if parent == ancestor_id:
            edges_rev.reverse()
            return tuple(edges_rev)
        cur = parent
    return None


def _lowest_common_ancestor(
    snap: Any,
    node_a: str,
    node_b: str,
    *,
    nodes_override: Mapping[str, Any] | None = None,
) -> str | None:
    """Return the lowest common ancestor node_id of ``node_a`` and ``node_b``."""
    nodes_map = nodes_override if nodes_override is not None else snap.nodes
    ancestors_a: set[str] = set()
    cur: str | None = node_a
    while cur is not None and cur not in ancestors_a:
        ancestors_a.add(cur)
        node = nodes_map.get(cur)
        cur = node.parent_id if node is not None else None
    cur = node_b
    seen_b: set[str] = set()
    while cur is not None and cur not in seen_b:
        if cur in ancestors_a:
            return cur
        seen_b.add(cur)
        node = nodes_map.get(cur)
        cur = node.parent_id if node is not None else None
    return None


def _is_wanderwort_vetoed(
    snap: Any,
    engine: ForwardRuleEngine | None,
    compiled_by_edge: Mapping[str, tuple[Any, ...]],
    *,
    child_node_id: str,
    ch_phon: tuple[str, ...],
    ext_node_id: str,
    ext_phon: tuple[str, ...],
    concept_id: str,
    nodes_override: Mapping[str, Any] | None = None,
    child_stress_transcribed: bool = False,
    ext_stress_transcribed: bool = False,
) -> bool:
    """Detect unflagged horizontal loans / Wanderwörter across deep splits.

    Vetoes Dollo inheritance recovery when ``ch_phon`` and ``ext_phon`` (both ``len >= 3``)
    are suspiciously near-identical (``raw_feature_ned <= 0.06``) YET active branch sound
    laws on the child lineage (or external lineage) would alter the surface form if it were
    ancestral and predict divergence rather than deriving it.
    """
    if engine is None or not compiled_by_edge:
        return False
    if len(ch_phon) < 3 or len(ext_phon) < 3:
        return False
    raw_ned = stress_aware_feature_ned(
        ch_phon,
        ext_phon,
        target_stress_transcribed=(child_stress_transcribed and ext_stress_transcribed),
    )
    if raw_ned > 0.06:
        return False
    lca = _lowest_common_ancestor(
        snap, child_node_id, ext_node_id, nodes_override=nodes_override
    )
    if lca is None:
        return False

    child_path = (
        _edge_path_between(snap, lca, child_node_id, nodes_override=nodes_override) or ()
    )
    if any(compiled_by_edge.get(ek) for ek in child_path):
        pred_ch_self = _phonetic_tokens(
            _cascade_edge_path(engine, compiled_by_edge, child_path, ch_phon, concept_id=concept_id)
        )
        ch_self_unchanged, _ = segments_match_target(
            pred_ch_self,
            ch_phon,
            target_stress_transcribed=child_stress_transcribed,
        )
        if not ch_self_unchanged:
            pred_ext_to_ch = _phonetic_tokens(
                _cascade_edge_path(
                    engine, compiled_by_edge, child_path, ext_phon, concept_id=concept_id
                )
            )
            exact_ext_to_ch, _ = segments_match_target(
                pred_ext_to_ch,
                ch_phon,
                target_stress_transcribed=child_stress_transcribed,
            )
            if (
                not exact_ext_to_ch
                and stress_aware_feature_ned(
                    pred_ext_to_ch,
                    ch_phon,
                    target_stress_transcribed=child_stress_transcribed,
                )
                > raw_ned + 1e-6
            ):
                return True

    ext_path = (
        _edge_path_between(snap, lca, ext_node_id, nodes_override=nodes_override) or ()
    )
    if any(compiled_by_edge.get(ek) for ek in ext_path):
        pred_ext_self = _phonetic_tokens(
            _cascade_edge_path(engine, compiled_by_edge, ext_path, ext_phon, concept_id=concept_id)
        )
        ext_self_unchanged, _ = segments_match_target(
            pred_ext_self,
            ext_phon,
            target_stress_transcribed=ext_stress_transcribed,
        )
        if not ext_self_unchanged:
            pred_ch_to_ext = _phonetic_tokens(
                _cascade_edge_path(
                    engine, compiled_by_edge, ext_path, ch_phon, concept_id=concept_id
                )
            )
            exact_ch_to_ext, _ = segments_match_target(
                pred_ch_to_ext,
                ext_phon,
                target_stress_transcribed=ext_stress_transcribed,
            )
            if (
                not exact_ch_to_ext
                and stress_aware_feature_ned(
                    pred_ch_to_ext,
                    ext_phon,
                    target_stress_transcribed=ext_stress_transcribed,
                )
                > raw_ned + 1e-6
            ):
                return True

    return False


def _invert_single_rule_candidates(
    engine: ForwardRuleEngine,
    rule: Any,
    form: tuple[str, ...],
    reference_tokens: Sequence[str],
    *,
    max_candidates: int = 12,
) -> list[tuple[str, ...]]:
    """Generate forward-verified 1-rule pre-images of ``form`` under ``rule``."""
    from cognate_reconstruction.schemas.forward import ForwardRuleOperation

    seen: set[tuple[str, ...]] = {form}
    candidates: list[tuple[str, ...]] = [form]

    if is_stress_shift_rule(rule) or is_syllable_grammar_rule(rule):
        return candidates

    def _try_add(cand: tuple[str, ...]) -> None:
        if not cand or cand in seen or len(candidates) >= max_candidates:
            return
        seen.add(cand)
        step = engine.apply_rule(rule, cand)
        if step.applied and _phonetic_tokens(step.output_segments) == form:
            candidates.append(cand)

    inv_pool = list(reference_tokens)
    if engine.candidate_inventory:
        for tok in engine.candidate_inventory:
            if tok not in inv_pool:
                inv_pool.append(tok)
                if len(inv_pool) >= 48:
                    break

    op = rule.operation
    if op == ForwardRuleOperation.SUBSTITUTE and len(rule.targets) == 1 and len(rule.replacements) == 1:
        tgt = rule.targets[0]
        rep = rule.replacements[0]
        if rep.kind == "literal" and rep.literal is not None:
            match_positions = [i for i, tok in enumerate(form) if tok == rep.literal]
            if match_positions:
                if tgt.kind in ("literal", "disjunction"):
                    target_toks = [t for t in tgt.literals if t != rep.literal]
                else:
                    target_toks = [
                        t
                        for t in inv_pool
                        if t != rep.literal and engine._matches_token(tgt, t)
                    ][:16]
                for t_tok in target_toks:
                    # Replace all occurrences together first, then each individual occurrence.
                    if len(match_positions) > 1:
                        all_rep = list(form)
                        for pos in match_positions:
                            all_rep[pos] = t_tok
                        _try_add(tuple(all_rep))
                    for pos in match_positions:
                        single_rep = list(form)
                        single_rep[pos] = t_tok
                        _try_add(tuple(single_rep))
        elif rep.kind == "feature_delta":
            target_toks = [t for t in inv_pool if engine._matches_token(tgt, t)][:24]
            for pos in range(len(form)):
                for t_tok in target_toks:
                    if t_tok == form[pos]:
                        continue
                    single_rep = list(form)
                    single_rep[pos] = t_tok
                    _try_add(tuple(single_rep))
    elif op == ForwardRuleOperation.DELETE and len(rule.targets) == 1:
        tgt = rule.targets[0]
        if tgt.kind in ("literal", "disjunction"):
            target_toks = list(tgt.literals)
        else:
            target_toks = [t for t in reference_tokens if engine._matches_token(tgt, t)][:12]
        if rule.word_final:
            positions = [len(form)]
        elif rule.word_initial:
            positions = [0]
        else:
            positions = list(range(len(form) + 1))
        for t_tok in target_toks:
            for pos in positions:
                _try_add(form[:pos] + (t_tok,) + form[pos:])
    elif op == ForwardRuleOperation.EPENTHESIS and len(rule.replacements) == 1:
        rep = rule.replacements[0]
        if rep.kind == "literal" and rep.literal is not None:
            for pos, tok in enumerate(form):
                if tok == rep.literal and len(form) > 1:
                    _try_add(form[:pos] + form[pos + 1 :])
    elif op == ForwardRuleOperation.SPLIT and len(rule.targets) == 1 and len(rule.replacements) >= 2:
        if all(r.kind == "literal" and r.literal is not None for r in rule.replacements):
            rep_seq = tuple(r.literal for r in rule.replacements if r.literal is not None)
            rlen = len(rep_seq)
            tgt = rule.targets[0]
            if tgt.kind in ("literal", "disjunction"):
                target_toks = list(tgt.literals)
            else:
                target_toks = [t for t in reference_tokens if engine._matches_token(tgt, t)][:12]
            for pos in range(len(form) - rlen + 1):
                if form[pos : pos + rlen] == rep_seq:
                    for t_tok in target_toks:
                        _try_add(form[:pos] + (t_tok,) + form[pos + rlen :])
    elif op == ForwardRuleOperation.METATHESIS and len(rule.targets) == 2:
        for pos in range(len(form) - 1):
            _try_add(form[:pos] + (form[pos + 1], form[pos]) + form[pos + 2 :])

    return candidates


def _find_best_rule_preimage(
    engine: ForwardRuleEngine,
    compiled_by_edge: Mapping[str, tuple[Any, ...]],
    edge_key: str,
    ch_phon: tuple[str, ...],
    ext_phons: Sequence[tuple[str, ...]],
    *,
    concept_id: str,
    child_stress_transcribed: bool = False,
    strip_proto_stress: bool = False,
) -> tuple[tuple[str, ...], float, bool, float, bool] | None:
    """Find best pre-image candidate at parent node deriving ``ch_phon`` along ``edge_key``.

    Returns ``(cand_proto, forward_ned, forward_exact, min_ext_ned, ext_phonetic_compat)``
    or ``None`` if no candidate derives ``ch_phon`` within calibrated ``feature_ned <= 0.20``.
    """
    edge_rules = compiled_by_edge.get(edge_key, ())
    if not edge_rules or not ext_phons:
        return None
    norm_ext_phons = (
        [strip_stress_from_segments(ep) for ep in ext_phons if strip_stress_from_segments(ep)]
        if strip_proto_stress
        else list(ext_phons)
    )
    if not norm_ext_phons:
        return None
    ref_tokens = tuple(dict.fromkeys(tok for ep in norm_ext_phons for tok in ep))
    seed_ch = strip_stress_from_segments(ch_phon) if strip_proto_stress else ch_phon
    beam: list[tuple[str, ...]] = [seed_ch] if seed_ch else [ch_phon]
    if strip_proto_stress and ch_phon != seed_ch:
        beam.append(ch_phon)
    for rule in reversed(edge_rules[:12]):
        expanded: dict[tuple[str, ...], float] = {}
        for form in beam:
            for cand in _invert_single_rule_candidates(engine, rule, form, ref_tokens):
                out_cand = strip_stress_from_segments(cand) if strip_proto_stress else cand
                if out_cand and out_cand not in expanded:
                    expanded[out_cand] = min(
                        stress_aware_feature_ned(
                            out_cand, ep, target_stress_transcribed=False
                        )
                        for ep in norm_ext_phons
                    )
        beam = sorted(expanded.keys(), key=lambda c: (round(expanded[c], 6), c))[:16]
        if seed_ch and seed_ch not in beam:
            beam.append(seed_ch)

    raw_pool = list(dict.fromkeys([*beam, *norm_ext_phons]))
    cand_pool: list[tuple[str, ...]] = list(
        dict.fromkeys(
            (strip_stress_from_segments(c) if strip_proto_stress else c) for c in raw_pool
        )
    )
    best_key: tuple[Any, ...] | None = None
    best_out: tuple[tuple[str, ...], float, bool, float, bool] | None = None
    for cand in cand_pool:
        if not cand:
            continue
        pred = _phonetic_tokens(
            _cascade_edge_path(engine, compiled_by_edge, (edge_key,), cand, concept_id=concept_id)
        )
        eff_stress = child_stress_transcribed and (
            not strip_proto_stress
            or any(ch in tok for tok in pred for ch in STRESS_MARKS)
        )
        exact, _ = segments_match_target(
            pred, ch_phon, target_stress_transcribed=eff_stress
        )
        fwd_ned = (
            0.0
            if exact
            else stress_aware_feature_ned(
                pred, ch_phon, target_stress_transcribed=eff_stress
            )
        )
        if not (exact or _is_close_phonetic_cognate(pred, ch_phon, max_feature_ned=0.20)):
            continue
        ext_ned = min(
            stress_aware_feature_ned(cand, ep, target_stress_transcribed=False)
            for ep in norm_ext_phons
        )
        ext_compat = any(
            _is_close_phonetic_cognate(cand, ep, max_feature_ned=0.20) for ep in norm_ext_phons
        )
        rank = (
            0 if exact else 1,
            round(fwd_ned, 6),
            0 if ext_compat else 1,
            round(ext_ned, 6),
            0 if cand != seed_ch else 1,
            cand,
        )
        if best_key is None or rank < best_key:
            best_key = rank
            best_out = (cand, fwd_ned, exact, ext_ned, ext_compat)
    return best_out


def _invert_path_preimage_candidates(
    engine: ForwardRuleEngine | None,
    compiled_by_edge: Mapping[str, tuple[Any, ...]],
    edge_path: Sequence[str],
    leaf_phon: tuple[str, ...],
    ref_phons: Sequence[tuple[str, ...]],
    *,
    concept_id: str,
    leaf_stress_transcribed: bool = False,
    strip_proto_stress: bool = False,
    max_candidates: int = 12,
) -> list[tuple[str, ...]]:
    """Invert a multi-edge rule cascade ``node_id -> ... -> leaf`` into verified pre-images."""
    seed = strip_stress_from_segments(leaf_phon) if strip_proto_stress else leaf_phon
    if not seed:
        return []
    path_rules = (
        tuple(r for ek in edge_path for r in compiled_by_edge.get(ek, ()))
        if engine is not None
        else ()
    )
    if not path_rules or engine is None:
        return [seed]

    norm_refs = (
        [strip_stress_from_segments(rp) for rp in ref_phons if strip_stress_from_segments(rp)]
        if strip_proto_stress
        else [rp for rp in ref_phons if rp]
    )
    ref_tokens = tuple(dict.fromkeys(tok for rp in (*norm_refs, seed) for tok in rp))
    beam: list[tuple[str, ...]] = [seed]
    if strip_proto_stress and leaf_phon != seed:
        beam.append(leaf_phon)
    for rule in reversed(path_rules[:16]):
        expanded: dict[tuple[str, ...], float] = {}
        for form in beam:
            for cand in _invert_single_rule_candidates(engine, rule, form, ref_tokens):
                out_cand = strip_stress_from_segments(cand) if strip_proto_stress else cand
                if out_cand and out_cand not in expanded:
                    expanded[out_cand] = (
                        min(
                            stress_aware_feature_ned(
                                out_cand, rp, target_stress_transcribed=False
                            )
                            for rp in norm_refs
                        )
                        if norm_refs
                        else 0.0
                    )
        beam = sorted(expanded.keys(), key=lambda c: (round(expanded[c], 6), c))[:16]
        if seed not in beam:
            beam.append(seed)

    pool = list(
        dict.fromkeys(
            (strip_stress_from_segments(c) if strip_proto_stress else c)
            for c in (*beam, *norm_refs)
            if c
        )
    )
    verified: list[tuple[tuple[Any, ...], tuple[str, ...]]] = []
    for cand in pool:
        if not cand:
            continue
        pred = _phonetic_tokens(
            _cascade_edge_path(engine, compiled_by_edge, edge_path, cand, concept_id=concept_id)
        )
        eff_stress = leaf_stress_transcribed and (
            not strip_proto_stress
            or any(ch in tok for tok in pred for ch in STRESS_MARKS)
        )
        exact, _ = segments_match_target(
            pred, leaf_phon, target_stress_transcribed=eff_stress
        )
        fwd_ned = (
            0.0
            if exact
            else stress_aware_feature_ned(
                pred, leaf_phon, target_stress_transcribed=eff_stress
            )
        )
        if exact or fwd_ned <= 0.25:
            ref_ned = (
                min(
                    stress_aware_feature_ned(cand, rp, target_stress_transcribed=False)
                    for rp in norm_refs
                )
                if norm_refs
                else 0.0
            )
            verified.append(
                ((0 if exact else 1, round(fwd_ned, 6), round(ref_ned, 6), cand), cand)
            )
    if not verified:
        return [seed]
    verified.sort(key=lambda item: item[0])
    return [c for _k, c in verified[:max_candidates]]


def _collect_outgroup_corroborated_single_child_concepts(
    workspace: FamilyWorkspace,
    node_id: str,
    child_ids: tuple[str, ...],
    resolved_by_child: Mapping[str, Mapping[str, Sequence[ResolvedNodeForm]]],
    *,
    already_present_concepts: set[str],
    residue_witness_child_id: str | None = None,
    allow_auto_stress: bool | None = None,
) -> dict[str, tuple[tuple[str, ...], list[tuple[tuple[str, ...], float]], str, str | None]]:
    """Recover Dollo-corroborated 1-child inherited concepts at non-Root internal node ``node_id``.

    Rule-aware & Wanderwort-guarded Meillet + Dollo inheritance:
    1. Excludes all forms marked ``borrowed`` / ``suspect`` / ``uncertain_borrowing``.
    2. Applies a Wanderwort / horizontal-loan veto: near-identical forms (``feature_ned <= 0.06``,
       ``len >= 3``) across clades that violate active branch sound laws (which predict divergence)
       are rejected even if co-clustered.
    3. When an ancestor ``A`` is committed for ``C``, projects ``proj_X = cascade(A => X)`` and
       ``proj_child = cascade(X => child)``, accepting fast-branch reflexes within
       ``feature_ned <= 0.22`` (and setting ``best_proto = proj_X``).
    4. When no ancestor is committed yet, accepts corroboration via non-vetoed shared ``cg*``
       cluster OR rule-aware pre-image compatibility along ``X -> child`` (within
       ``feature_ned <= 0.20``, reconstructing the rule-inverted pre-image instead of raw
       mutated ``ch_phon``), or calibrated phonetic match (``feature_ned <= 0.18``, ``len >= 2``
       or exact ``len == 1``) when ``rules(X -> child)`` is empty.
    """
    if node_id == "Root":
        return {}
    snap = workspace.current_snapshot
    desc_leaves = workspace.descendant_leaves(node_id)
    outside_leaves = sorted(tid for tid in workspace.taxa_by_id if tid not in desc_leaves)

    # Walk ancestors of node_id from immediate parent up to Root.
    ancestors: list[tuple[str, tuple[str, ...]]] = []
    cur = snap.nodes[node_id].parent_id
    seen_anc: set[str] = set()
    while cur is not None and cur not in seen_anc:
        seen_anc.add(cur)
        epath = _edge_path_between(snap, cur, node_id)
        if epath is not None:
            ancestors.append((cur, epath))
        cur = snap.nodes[cur].parent_id

    if not outside_leaves and not ancestors:
        return {}

    cand_concepts: set[str] = set()
    for ch in child_ids:
        for cid, flist in resolved_by_child.get(ch, {}).items():
            if cid not in already_present_concepts and any(
                rf.concept_id == cid
                and (
                    rf.is_node_proto
                    or not _is_borrowed_or_uncertain_form(
                        snap, rf.form_id, workspace=workspace, observer_node_id=node_id
                    )
                )
                for rf in flist
            ):
                cand_concepts.add(cid)
    if not cand_concepts:
        return {}

    supports_stress = (
        bool(allow_auto_stress)
        if allow_auto_stress is not None
        else node_supports_proto_stress(workspace, node_id)
    )

    form_to_cluster: dict[str, Any] = {}
    for cg in sorted(snap.cognate_clusters.values(), key=lambda x: x.cluster_id):
        for fid in cg.form_ids:
            form_to_cluster[fid] = cg

    cand_tuple = tuple(sorted(cand_concepts))
    # Each external witness entry: (ext_node_id, ext_phon, ext_cg_id, is_leaf_lineage)
    ext_witnesses_by_c: dict[str, list[tuple[str, tuple[str, ...], str | None, bool]]] = defaultdict(
        list
    )

    # 1. Non-borrowed / non-suspect external leaf witnesses strictly in native concept C.
    for tid in outside_leaves:
        lf_map, _ = resolve_leaf_active_forms(
            workspace,
            tid,
            concept_ids=cand_tuple,
            exclude_borrowed=True,
            apply_morpheme_patterns=True,
            apply_semantic_shifts=False,
        )
        for cid, flist in lf_map.items():
            for rf in flist:
                if rf.concept_id != cid or _is_borrowed_or_uncertain_form(snap, rf.form_id):
                    continue
                phon = rf.phonetic_segments
                if not phon:
                    continue
                cg = form_to_cluster.get(rf.form_id)
                ext_witnesses_by_c[cid].append(
                    (tid, phon, cg.cluster_id if cg is not None else None, True)
                )

    # 2. Committed ancestors and non-overlapping committed sister internal nodes in concept C.
    has_committed_ancestor_match = False
    for anc_id, _epath in ancestors:
        anc_lex = snap.node_proto_lexicons.get(anc_id)
        if anc_lex is None:
            continue
        for cid in cand_tuple:
            if cid in anc_lex.proto_forms_by_concept:
                has_committed_ancestor_match = True
                a_phon = _phonetic_tokens(anc_lex.proto_forms_by_concept[cid])
                if not a_phon:
                    continue
                a_cg = _dominant_cluster_for_internal_child(workspace, anc_id, cid)
                ext_witnesses_by_c[cid].append((anc_id, a_phon, a_cg, False))

    for nid, n_state in sorted(snap.nodes.items()):
        if n_state.is_leaf or nid in ("Root", node_id):
            continue
        if nid not in snap.node_proto_lexicons:
            continue
        if workspace.descendant_leaves(nid) & desc_leaves:
            continue
        sis_lex = snap.node_proto_lexicons[nid]
        for cid in cand_tuple:
            if cid in sis_lex.proto_forms_by_concept:
                s_phon = _phonetic_tokens(sis_lex.proto_forms_by_concept[cid])
                if not s_phon:
                    continue
                s_cg = _dominant_cluster_for_internal_child(workspace, nid, cid)
                ext_witnesses_by_c[cid].append((nid, s_phon, s_cg, False))

    has_any_rules = any(bool(rlist) for rlist in snap.branch_rules.values())
    engine: ForwardRuleEngine | None = None
    compiled_by_edge: dict[str, tuple[Any, ...]] = {}
    if has_committed_ancestor_match or has_any_rules:
        engine, compiled_by_edge = _compile_workspace_forward_engine(workspace)

    recovered: dict[str, tuple[tuple[str, ...], list[tuple[tuple[str, ...], float]], str, str | None]] = {}
    for cid in cand_tuple:
        ext_entries = ext_witnesses_by_c.get(cid, ())
        if not ext_entries:
            continue

        scored: list[
            tuple[tuple[Any, ...], tuple[str, ...], list[tuple[tuple[str, ...], float]], str, str | None]
        ] = []
        for ch_idx, ch in enumerate(child_ids):
            edge_key = f"{node_id}->{ch}"
            has_child_rules = bool(compiled_by_edge.get(edge_key))
            for rf in resolved_by_child.get(ch, {}).get(cid, ()):
                if rf.concept_id != cid:
                    continue
                if not rf.is_node_proto and _is_borrowed_or_uncertain_form(
                    snap, rf.form_id, workspace=workspace, observer_node_id=node_id
                ):
                    continue
                ch_phon = rf.phonetic_segments
                if not ch_phon:
                    continue
                if rf.is_node_proto:
                    ch_cg_id = _dominant_cluster_for_internal_child(workspace, ch, cid)
                    ch_cg = snap.cognate_clusters.get(ch_cg_id) if ch_cg_id is not None else None
                else:
                    ch_cg = form_to_cluster.get(rf.form_id)
                    ch_cg_id = ch_cg.cluster_id if ch_cg is not None else None

                is_ejected_singleton = bool(
                    ch_cg is not None
                    and ch_cg.origin == "agent_edited"
                    and len(ch_cg.form_ids) == 1
                )

                # Filter external witnesses through Wanderwort / horizontal-loan veto.
                ch_stress = taxon_has_explicit_stress(workspace, ch)
                valid_ext_entries: list[tuple[str, tuple[str, ...], str | None, bool]] = []
                for ext_nid, ext_phon, ext_cg_id, is_leaf_ext in ext_entries:
                    ext_stress = taxon_has_explicit_stress(workspace, ext_nid)
                    if _is_wanderwort_vetoed(
                        snap,
                        engine,
                        compiled_by_edge,
                        child_node_id=ch,
                        ch_phon=ch_phon,
                        ext_node_id=ext_nid,
                        ext_phon=ext_phon,
                        concept_id=cid,
                        child_stress_transcribed=ch_stress,
                        ext_stress_transcribed=ext_stress,
                    ):
                        continue
                    valid_ext_entries.append((ext_nid, ext_phon, ext_cg_id, is_leaf_ext))

                valid_ext_cgs = {
                    ext_cg_id for _, _, ext_cg_id, _ in valid_ext_entries if ext_cg_id is not None
                }
                valid_ext_phons = [ext_phon for _, ext_phon, _, _ in valid_ext_entries]
                valid_lineage_support = len(
                    {
                        ext_nid
                        for ext_nid, _, ext_cg_id, is_leaf_ext in valid_ext_entries
                        if is_leaf_ext and ch_cg_id is not None and ext_cg_id == ch_cg_id
                    }
                )
                cluster_match = bool(ch_cg_id is not None and ch_cg_id in valid_ext_cgs)

                anc_corroborated = False
                best_proto = ch_phon
                runner_ups: list[tuple[str, ...]] = []
                corroborated = False
                eff_ext_ned = min(
                    (sequence_feature_ned(ch_phon, ep) for ep in valid_ext_phons),
                    default=1.0,
                )

                # Branch 1: Rule-projected corroboration when an ancestor A is already committed.
                if engine is not None:
                    for anc_id, path_anc_to_node in ancestors:
                        anc_lex = snap.node_proto_lexicons.get(anc_id)
                        if anc_lex is None or cid not in anc_lex.proto_forms_by_concept:
                            continue
                        anc_segs = _phonetic_tokens(anc_lex.proto_forms_by_concept[cid])
                        if not anc_segs:
                            continue
                        proj_node = _phonetic_tokens(
                            _cascade_edge_path(
                                engine, compiled_by_edge, path_anc_to_node, anc_segs, concept_id=cid
                            )
                        )
                        proj_child = _phonetic_tokens(
                            _cascade_edge_path(
                                engine,
                                compiled_by_edge,
                                (edge_key,),
                                proj_node,
                                concept_id=cid,
                            )
                        )
                        ch_stress = taxon_has_explicit_stress(workspace, ch)
                        exact_child, _ = segments_match_target(
                            proj_child,
                            ch_phon,
                            target_stress_transcribed=ch_stress,
                        )
                        anc_vetoed = (not exact_child) and _is_wanderwort_vetoed(
                            snap,
                            engine,
                            compiled_by_edge,
                            child_node_id=ch,
                            ch_phon=ch_phon,
                            ext_node_id=anc_id,
                            ext_phon=anc_segs,
                            concept_id=cid,
                            child_stress_transcribed=ch_stress,
                            ext_stress_transcribed=taxon_has_explicit_stress(workspace, anc_id),
                        )
                        if anc_vetoed:
                            break
                        proj_child_ned = (
                            0.0
                            if exact_child
                            else stress_aware_feature_ned(
                                proj_child,
                                ch_phon,
                                target_stress_transcribed=ch_stress,
                            )
                        )
                        proj_match = (not is_ejected_singleton) and (
                            exact_child
                            or _is_close_phonetic_cognate(
                                proj_child, ch_phon, max_feature_ned=0.22
                            )
                            or (
                                proj_child != anc_segs
                                and len(proj_child) >= 2
                                and len(ch_phon) >= 2
                                and proj_child_ned <= 0.22
                            )
                        )
                        if exact_child or proj_match:
                            anc_corroborated = True
                            corroborated = True
                            eff_ext_ned = min(eff_ext_ned, proj_child_ned)
                            if proj_node:
                                best_proto = proj_node
                                if ch_phon != best_proto:
                                    runner_ups.append(ch_phon)
                        break

                # Branch 2: Bottom-up (no committed ancestor corroborated yet).
                if not anc_corroborated:
                    if not valid_ext_entries:
                        continue
                    if has_child_rules and engine is not None and valid_ext_phons:
                        pre = _find_best_rule_preimage(
                            engine,
                            compiled_by_edge,
                            edge_key,
                            ch_phon,
                            valid_ext_phons,
                            concept_id=cid,
                            child_stress_transcribed=ch_stress,
                            strip_proto_stress=(not supports_stress),
                        )
                        if pre is not None:
                            cand_proto, fwd_ned, fwd_exact, cand_ext_ned, cand_ext_compat = pre
                            if cluster_match or (not is_ejected_singleton and cand_ext_compat):
                                corroborated = True
                                eff_ext_ned = min(eff_ext_ned, cand_ext_ned, fwd_ned)
                                if fwd_exact or fwd_ned <= 0.20:
                                    best_proto = cand_proto
                                    if ch_phon != best_proto:
                                        runner_ups.append(ch_phon)
                        elif cluster_match:
                            corroborated = True
                    else:
                        ned_match = (not is_ejected_singleton) and any(
                            _is_close_phonetic_cognate(ch_phon, ep, max_feature_ned=0.18)
                            for ep in valid_ext_phons
                        )
                        if cluster_match or ned_match:
                            corroborated = True

                if not corroborated:
                    continue

                if not supports_stress:
                    best_proto = strip_stress_from_segments(best_proto) or best_proto
                    runner_ups = list(
                        dict.fromkeys(
                            stripped
                            for ru in runner_ups
                            if (stripped := strip_stress_from_segments(ru))
                            and stripped != best_proto
                        )
                    )

                if valid_ext_phons:
                    closest_ext = min(
                        valid_ext_phons,
                        key=lambda es: (sequence_feature_ned(best_proto, es), es),
                    )
                    if not supports_stress:
                        closest_ext = strip_stress_from_segments(closest_ext) or closest_ext
                    if closest_ext != best_proto and closest_ext not in runner_ups:
                        runner_ups.append(closest_ext)

                beam: list[tuple[tuple[str, ...], float]] = [
                    (best_proto, 0.90 if runner_ups else 1.0)
                ]
                if runner_ups:
                    rem_share = round(0.10 / float(len(runner_ups[:2])), 6)
                    for ru in runner_ups[:2]:
                        beam.append((ru, rem_share))

                cg_size = len(ch_cg.form_ids) if ch_cg is not None else 0
                rank_key = (
                    0 if anc_corroborated else 1,
                    0 if cluster_match else 1,
                    -valid_lineage_support,
                    -cg_size,
                    round(eff_ext_ned, 6),
                    0 if ch == residue_witness_child_id else 1,
                    ch_idx,
                )
                scored.append((rank_key, best_proto, beam, ch, ch_cg_id))

        if scored:
            scored.sort(key=lambda item: item[0])
            _, chosen_proto, chosen_beam, chosen_ch, chosen_cg_id = scored[0]
            recovered[cid] = (chosen_proto, chosen_beam, chosen_ch, chosen_cg_id)

    return recovered


def _recover_cross_subtree_and_singleton_root_concepts(
    workspace: FamilyWorkspace,
    node_id: str,
    child_ids: tuple[str, ...],
    *,
    already_present_concepts: set[str],
    conservatism_rank: Mapping[str, tuple[int, int, float, int]] | None = None,
    allow_auto_stress: bool | None = None,
    source_kind_out: dict[str, str] | None = None,
) -> dict[str, tuple[tuple[str, ...], list[tuple[tuple[str, ...], float]], str | None]]:
    """Recover missing concepts via cross-subtree >=2-branch cluster retention or single-lexeme Root attestation.

    - Case A (all internal nodes including ``Root``): if a non-borrowed, non-suspect cognate cluster
      ``cg`` is attested in ``>= 2`` distinct immediate child subtrees of ``node_id`` and best rule
      pre-images across ``>= 2`` non-Wanderwort child subtrees converge within
      ``sequence_feature_ned <= 0.25``, reconstruct ``proto[concept]`` minimizing mean forward &
      pre-image feature NED (tie-broken by naturalness and child conservatism).
    - Case B (``node_id == "Root"`` only): if strictly 1 non-borrowed cognate cluster is attested
      anywhere in the family (all other taxa missing or marked borrowed — zero competing native
      clusters!), project its best rule pre-image to ``Root``. Never fabricates a guess when ``>= 2``
      competing clusters exist with zero cross-branch overlap.
    """
    snap = workspace.current_snapshot
    target_concepts = [
        cid
        for cid in workspace.wordlist_input.concept_ids
        if cid not in already_present_concepts
    ]
    if not target_concepts:
        return {}

    desc_leaves = workspace.descendant_leaves(node_id)
    if not desc_leaves:
        return {}

    leaf_to_child: dict[str, str] = {}
    for ch in child_ids:
        for lid in workspace.descendant_leaves(ch):
            leaf_to_child[lid] = ch

    form_to_cluster: dict[str, str] = {}
    for cg_id, cg in sorted(snap.cognate_clusters.items()):
        for fid in cg.form_ids:
            form_to_cluster[fid] = cg_id

    supports_stress = (
        bool(allow_auto_stress)
        if allow_auto_stress is not None
        else node_supports_proto_stress(workspace, node_id)
    )
    target_tuple = tuple(target_concepts)

    # Resolve active non-borrowed (and non-suspect) leaf forms under node_id.
    active_by_concept: dict[str, list[tuple[str, str, ResolvedNodeForm, str]]] = defaultdict(list)
    for lid in sorted(desc_leaves):
        ch = leaf_to_child.get(lid)
        if ch is None:
            continue
        lf_map, _ = resolve_leaf_active_forms(
            workspace,
            lid,
            concept_ids=target_tuple,
            exclude_borrowed=True,
            apply_morpheme_patterns=True,
            apply_semantic_shifts=False,
            observer_node_id=node_id,
        )
        for cid, flist in lf_map.items():
            for rf in flist:
                if rf.concept_id != cid:
                    continue
                if _is_borrowed_or_uncertain_form(
                    snap, rf.form_id, workspace=workspace, observer_node_id=node_id
                ):
                    continue
                if not rf.phonetic_segments:
                    continue
                cg_id = form_to_cluster.get(rf.form_id, f"__singleton__:{rf.form_id}")
                active_by_concept[cid].append((ch, lid, rf, cg_id))

    if not active_by_concept:
        return {}

    # Track ALL non-borrowed native clusters family-wide for Root Case B competition check.
    all_non_borrowed_cgs_by_concept: dict[str, set[str]] = defaultdict(set)
    if node_id == "Root":
        target_set = set(target_concepts)
        for wf in workspace.wordlist_input.forms:
            if wf.concept_id not in target_set or wf.witness_role == "relic_archaism":
                continue
            b_ann = snap.borrowings.get(wf.form_id)
            if b_ann is not None and b_ann.status == "borrowed":
                continue
            cg_id = form_to_cluster.get(wf.form_id, f"__singleton__:{wf.form_id}")
            all_non_borrowed_cgs_by_concept[wf.concept_id].add(cg_id)

    has_any_rules = any(bool(rlist) for rlist in snap.branch_rules.values())
    engine: ForwardRuleEngine | None = None
    compiled_by_edge: dict[str, tuple[Any, ...]] = {}
    if has_any_rules:
        engine, compiled_by_edge = _compile_workspace_forward_engine(workspace)

    leaf_stress_cache: dict[str, bool] = {
        lid: taxon_has_explicit_stress(workspace, lid) for lid in desc_leaves
    }
    edge_path_cache: dict[str, tuple[str, ...]] = {
        lid: (_edge_path_between(snap, node_id, lid) or ()) for lid in desc_leaves
    }
    cons_rank = conservatism_rank or {}

    recovered: dict[str, tuple[tuple[str, ...], list[tuple[tuple[str, ...], float]], str | None]] = {}

    for cid in target_concepts:
        entries = active_by_concept.get(cid, ())
        if not entries:
            continue

        # Group by cognate cluster -> immediate child subtree -> list of (lid, rf).
        by_cg: dict[str, dict[str, list[tuple[str, ResolvedNodeForm]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for ch, lid, rf, cg_id in entries:
            by_cg[cg_id][ch].append((lid, rf))

        # --- Case A: >= 2 distinct immediate child subtrees attest cg_id ---
        best_case_a: tuple[
            tuple[Any, ...],
            tuple[str, ...],
            list[tuple[tuple[str, ...], float]],
            str | None,
        ] | None = None
        wanderwort_vetoed_any = False

        for cg_id, subtrees_map in sorted(by_cg.items()):
            if cg_id.startswith("__singleton__:"):
                continue
            if len(subtrees_map) < 2:
                continue

            sub_keys = sorted(subtrees_map.keys())
            all_cg_phons = [
                rf.phonetic_segments
                for ch in sub_keys
                for _lid, rf in subtrees_map[ch]
            ]

            # Compute pre-image candidates at node_id for each leaf in each attesting subtree.
            preimages_by_leaf: dict[tuple[str, str], list[tuple[str, ...]]] = {}
            preimages_by_sub: dict[str, list[tuple[str, ...]]] = {}
            for ch in sub_keys:
                other_phons = [
                    rf.phonetic_segments
                    for o_ch in sub_keys
                    if o_ch != ch
                    for _o_lid, rf in subtrees_map[o_ch]
                ]
                sub_cands: list[tuple[str, ...]] = []
                for lid, rf in subtrees_map[ch]:
                    cands = _invert_path_preimage_candidates(
                        engine,
                        compiled_by_edge,
                        edge_path_cache.get(lid, ()),
                        rf.phonetic_segments,
                        other_phons,
                        concept_id=cid,
                        leaf_stress_transcribed=leaf_stress_cache.get(lid, False),
                        strip_proto_stress=(not supports_stress),
                    )
                    preimages_by_leaf[(ch, lid)] = cands
                    for c in cands:
                        if c not in sub_cands:
                            sub_cands.append(c)
                preimages_by_sub[ch] = sub_cands

            # Phonological pre-image convergence (NED <= 0.25) + Wanderwort guard across >= 2 subtrees.
            converging_subtrees: set[str] = set()
            for i in range(len(sub_keys)):
                c1 = sub_keys[i]
                for j in range(i + 1, len(sub_keys)):
                    c2 = sub_keys[j]
                    pair_converged = False
                    for l1, rf1 in subtrees_map[c1]:
                        for l2, rf2 in subtrees_map[c2]:
                            if _is_wanderwort_vetoed(
                                snap,
                                engine,
                                compiled_by_edge,
                                child_node_id=l1,
                                ch_phon=rf1.phonetic_segments,
                                ext_node_id=l2,
                                ext_phon=rf2.phonetic_segments,
                                concept_id=cid,
                                child_stress_transcribed=leaf_stress_cache.get(l1, False),
                                ext_stress_transcribed=leaf_stress_cache.get(l2, False),
                            ):
                                wanderwort_vetoed_any = True
                                continue
                            p1_list = preimages_by_leaf.get((c1, l1), ())
                            p2_list = preimages_by_leaf.get((c2, l2), ())
                            if any(
                                stress_aware_feature_ned(
                                    p1, p2, target_stress_transcribed=False
                                )
                                <= 0.25
                                for p1 in p1_list
                                for p2 in p2_list
                            ):
                                pair_converged = True
                                break
                        if pair_converged:
                            break
                    if pair_converged:
                        converging_subtrees.add(c1)
                        converging_subtrees.add(c2)

            if len(converging_subtrees) < 2:
                continue

            conv_subs = sorted(converging_subtrees)
            cand_origin: dict[tuple[str, ...], tuple[int, int, float, int]] = {}
            cand_pool: list[tuple[str, ...]] = []
            for ch in conv_subs:
                ch_rank = cons_rank.get(
                    ch, (0, 1, 0.0, child_ids.index(ch) if ch in child_ids else 99)
                )
                for cand in preimages_by_sub.get(ch, ()):
                    norm_cand = strip_stress_from_segments(cand) if not supports_stress else cand
                    if not norm_cand:
                        continue
                    if norm_cand not in cand_origin or ch_rank < cand_origin[norm_cand]:
                        cand_origin[norm_cand] = ch_rank
                    if norm_cand not in cand_pool:
                        cand_pool.append(norm_cand)

            if not cand_pool:
                continue

            conv_leaf_phons = [
                strip_stress_from_segments(rf.phonetic_segments)
                if not supports_stress
                else rf.phonetic_segments
                for ch in conv_subs
                for _lid, rf in subtrees_map[ch]
            ]

            scored_cands: list[tuple[tuple[Any, ...], float, tuple[str, ...]]] = []
            for cand in cand_pool:
                sub_fwd_neds: list[float] = []
                sub_pre_neds: list[float] = []
                for ch in conv_subs:
                    leaf_neds: list[float] = []
                    for lid, rf in subtrees_map[ch]:
                        epath = edge_path_cache.get(lid, ())
                        pred = (
                            _phonetic_tokens(
                                _cascade_edge_path(
                                    engine, compiled_by_edge, epath, cand, concept_id=cid
                                )
                            )
                            if (engine is not None and any(compiled_by_edge.get(ek) for ek in epath))
                            else cand
                        )
                        eff_s = leaf_stress_cache.get(lid, False) and supports_stress
                        leaf_neds.append(
                            stress_aware_feature_ned(
                                pred, rf.phonetic_segments, target_stress_transcribed=eff_s
                            )
                        )
                    sub_fwd_neds.append(min(leaf_neds) if leaf_neds else 1.0)
                    p_cands = preimages_by_sub.get(ch, ())
                    sub_pre_neds.append(
                        min(
                            (
                                stress_aware_feature_ned(
                                    cand, p, target_stress_transcribed=False
                                )
                                for p in p_cands
                            ),
                            default=1.0,
                        )
                    )
                mean_fwd = sum(sub_fwd_neds) / float(len(sub_fwd_neds))
                mean_pre = sum(sub_pre_neds) / float(len(sub_pre_neds))
                nat_sc = candidate_naturalness_score(cand, conv_leaf_phons)
                c_key = (
                    round(mean_fwd, 6),
                    round(mean_pre, 6),
                    -round(nat_sc, 6),
                    cand_origin.get(cand, (0, 1, 0.0, 99)),
                    cand,
                )
                scored_cands.append((c_key, mean_fwd, cand))

            scored_cands.sort(key=lambda item: item[0])
            best_mean_fwd = scored_cands[0][1]
            best_proto = scored_cands[0][2]
            runner_ups = [c for _k, _mf, c in scored_cands[1:3] if c != best_proto]
            beam: list[tuple[tuple[str, ...], float]] = [
                (best_proto, 0.90 if runner_ups else 1.0)
            ]
            if runner_ups:
                rem = round(0.10 / float(len(runner_ups)), 6)
                for ru in runner_ups:
                    beam.append((ru, rem))

            total_att_leaves = sum(len(subtrees_map[ch]) for ch in conv_subs)
            cg_rank = (
                -len(conv_subs),
                round(best_mean_fwd, 6),
                -total_att_leaves,
                cg_id,
            )
            if best_case_a is None or cg_rank < best_case_a[0]:
                best_case_a = (
                    cg_rank,
                    best_proto,
                    beam,
                    cg_id if cg_id in snap.cognate_clusters else None,
                )

        if best_case_a is not None:
            recovered[cid] = (best_case_a[1], best_case_a[2], best_case_a[3])
            continue

        # --- Case B: Single-lexeme family-wide attestation at Root ---
        if node_id == "Root":
            non_borrowed_cgs = all_non_borrowed_cgs_by_concept.get(cid, set())
            if len(non_borrowed_cgs) == 1:
                only_cg_id = next(iter(non_borrowed_cgs))
                subtrees_map = by_cg.get(only_cg_id)
                if not subtrees_map:
                    continue
                leaf_items = [
                    (ch, lid, rf)
                    for ch in sorted(subtrees_map)
                    for lid, rf in subtrees_map[ch]
                ]
                if not leaf_items:
                    continue
                all_phons = [rf.phonetic_segments for _ch, _lid, rf in leaf_items]
                cand_pool_b: list[tuple[str, ...]] = []
                cand_origin_b: dict[tuple[str, ...], tuple[int, int, float, int]] = {}
                for ch, lid, rf in leaf_items:
                    ch_rank = cons_rank.get(
                        ch, (0, 1, 0.0, child_ids.index(ch) if ch in child_ids else 99)
                    )
                    cands = _invert_path_preimage_candidates(
                        engine,
                        compiled_by_edge,
                        edge_path_cache.get(lid, ()),
                        rf.phonetic_segments,
                        all_phons,
                        concept_id=cid,
                        leaf_stress_transcribed=leaf_stress_cache.get(lid, False),
                        strip_proto_stress=(not supports_stress),
                    )
                    for cand in cands:
                        norm_cand = (
                            strip_stress_from_segments(cand) if not supports_stress else cand
                        )
                        if not norm_cand:
                            continue
                        if norm_cand not in cand_origin_b or ch_rank < cand_origin_b[norm_cand]:
                            cand_origin_b[norm_cand] = ch_rank
                        if norm_cand not in cand_pool_b:
                            cand_pool_b.append(norm_cand)
                if not cand_pool_b:
                    continue
                norm_leaf_phons = [
                    strip_stress_from_segments(p) if not supports_stress else p
                    for p in all_phons
                ]
                norm_leaf_set = set(norm_leaf_phons)
                scored_b: list[tuple[tuple[Any, ...], tuple[str, ...]]] = []
                for cand in cand_pool_b:
                    fwd_neds: list[float] = []
                    for _ch, lid, rf in leaf_items:
                        epath = edge_path_cache.get(lid, ())
                        pred = (
                            _phonetic_tokens(
                                _cascade_edge_path(
                                    engine, compiled_by_edge, epath, cand, concept_id=cid
                                )
                            )
                            if (engine is not None and any(compiled_by_edge.get(ek) for ek in epath))
                            else cand
                        )
                        eff_s = leaf_stress_cache.get(lid, False) and supports_stress
                        fwd_neds.append(
                            stress_aware_feature_ned(
                                pred, rf.phonetic_segments, target_stress_transcribed=eff_s
                            )
                        )
                    mean_fwd = sum(fwd_neds) / float(len(fwd_neds))
                    nat_sc = candidate_naturalness_score(cand, norm_leaf_phons)
                    is_nontrivial_preimage = cand not in norm_leaf_set
                    scored_b.append(
                        (
                            (
                                round(mean_fwd, 6),
                                0 if is_nontrivial_preimage else 1,
                                -round(nat_sc, 6),
                                cand_origin_b.get(cand, (0, 1, 0.0, 99)),
                                cand,
                            ),
                            cand,
                        )
                    )
                scored_b.sort(key=lambda item: item[0])
                best_proto_b = scored_b[0][1]
                runner_ups_b = [c for _k, c in scored_b[1:3] if c != best_proto_b]
                beam_b: list[tuple[tuple[str, ...], float]] = [
                    (best_proto_b, 0.90 if runner_ups_b else 1.0)
                ]
                if runner_ups_b:
                    rem_b = round(0.10 / float(len(runner_ups_b)), 6)
                    for ru in runner_ups_b:
                        beam_b.append((ru, rem_b))
                recovered[cid] = (
                    best_proto_b,
                    beam_b,
                    only_cg_id if only_cg_id in snap.cognate_clusters else None,
                )
                if source_kind_out is not None:
                    source_kind_out[cid] = "cross_subtree"
                continue

            # --- Case C: Binary Root competing-etymon tie candidate (STRICTLY Root & len(child_ids) == 2) ---
            # When both root branches carry competing non-borrowed native clusters with no
            # cross-branch cognate overlap, emit a tie candidate ranked by
            # (has_committed_or_multi_leaf_support, distinct_attesting_leaves, conservatism_rank)
            # while preserving BOTH branch pre-images in beam_by_concept (0.55 / 0.45).
            # Exclude concepts targeted by an active cross-concept semantic shift (anchored on
            # another concept_id != cid) so shifted clade targets never pollute Root!
            if len(child_ids) == 2 and len(non_borrowed_cgs) >= 2 and not wanderwort_vetoed_any:
                has_incoming_shift_target = any(
                    (cg_obj := snap.cognate_clusters.get(cg_id)) is not None
                    and cg_obj.origin == "semantic_shift"
                    and cg_obj.concept_id != cid
                    for cg_id in non_borrowed_cgs
                )
                if has_incoming_shift_target:
                    continue
                branch_candidates: list[
                    tuple[tuple[Any, ...], tuple[str, ...], str | None, str]
                ] = []
                for ch_idx, ch in enumerate(child_ids):
                    ch_entries_by_cg: dict[str, list[tuple[str, ResolvedNodeForm]]] = defaultdict(list)
                    for e_ch, lid, rf, cg_id in entries:
                        if e_ch == ch:
                            ch_entries_by_cg[cg_id].append((lid, rf))
                    committed_lex = snap.node_proto_lexicons.get(ch)
                    committed_proto = (
                        committed_lex.proto_forms_by_concept.get(cid)
                        if committed_lex is not None
                        else None
                    )
                    committed_cg = (
                        committed_lex.source_cluster_by_concept.get(cid)
                        if committed_lex is not None
                        else None
                    )
                    if not ch_entries_by_cg and committed_proto is None:
                        continue

                    chosen_cg_ch: str | None = None
                    chosen_leaf_items: list[tuple[str, ResolvedNodeForm]] = []
                    if committed_cg and committed_cg in ch_entries_by_cg:
                        chosen_cg_ch = committed_cg
                        chosen_leaf_items = ch_entries_by_cg[committed_cg]
                    elif ch_entries_by_cg:
                        chosen_cg_ch = min(
                            ch_entries_by_cg.items(),
                            key=lambda kv: (
                                -len({lid for lid, _ in kv[1]}),
                                -len(kv[1]),
                                kv[0],
                            ),
                        )[0]
                        chosen_leaf_items = ch_entries_by_cg[chosen_cg_ch]
                    else:
                        chosen_cg_ch = committed_cg

                    distinct_leaves = len({lid for lid, _ in chosen_leaf_items})
                    has_multi_or_committed = bool(
                        committed_proto is not None or distinct_leaves >= 2
                    )
                    # An internal clade child only supplies a Root etymon candidate when it
                    # has an established clade-level etymon (committed proto-form or >= 2
                    # attesting leaves); isolated singletons inside uncommitted clades stay
                    # missing under the suppletion guard.
                    if not snap.nodes[ch].is_leaf and not has_multi_or_committed:
                        continue

                    cand_proto_ch: tuple[str, ...] | None = None
                    if committed_proto is not None:
                        c_phon = _phonetic_tokens(committed_proto)
                        if c_phon:
                            edge_key_ch = f"Root->{ch}"
                            if engine is not None and compiled_by_edge.get(edge_key_ch):
                                c_pre = _invert_path_preimage_candidates(
                                    engine,
                                    compiled_by_edge,
                                    (edge_key_ch,),
                                    c_phon,
                                    (c_phon,),
                                    concept_id=cid,
                                    leaf_stress_transcribed=taxon_has_explicit_stress(
                                        workspace, ch
                                    ),
                                    strip_proto_stress=(not supports_stress),
                                )
                                cand_proto_ch = c_pre[0] if c_pre else c_phon
                            else:
                                cand_proto_ch = c_phon
                    if cand_proto_ch is None and chosen_leaf_items:
                        all_ch_phons = [rf.phonetic_segments for _lid, rf in chosen_leaf_items]
                        cand_pool_ch: list[tuple[str, ...]] = []
                        for lid, rf in chosen_leaf_items:
                            cands_leaf = _invert_path_preimage_candidates(
                                engine,
                                compiled_by_edge,
                                edge_path_cache.get(lid, ()),
                                rf.phonetic_segments,
                                all_ch_phons,
                                concept_id=cid,
                                leaf_stress_transcribed=leaf_stress_cache.get(lid, False),
                                strip_proto_stress=(not supports_stress),
                            )
                            for c_item in cands_leaf:
                                nc = (
                                    strip_stress_from_segments(c_item)
                                    if not supports_stress
                                    else c_item
                                )
                                if nc and nc not in cand_pool_ch:
                                    cand_pool_ch.append(nc)
                        if cand_pool_ch:
                            norm_ch_phons = [
                                strip_stress_from_segments(p) if not supports_stress else p
                                for p in all_ch_phons
                            ]
                            cand_proto_ch = min(
                                cand_pool_ch,
                                key=lambda cand: (
                                    round(
                                        sum(
                                            stress_aware_feature_ned(
                                                _phonetic_tokens(
                                                    _cascade_edge_path(
                                                        engine,
                                                        compiled_by_edge,
                                                        edge_path_cache.get(lid, ()),
                                                        cand,
                                                        concept_id=cid,
                                                    )
                                                )
                                                if (
                                                    engine is not None
                                                    and any(
                                                        compiled_by_edge.get(ek)
                                                        for ek in edge_path_cache.get(lid, ())
                                                    )
                                                )
                                                else cand,
                                                rf.phonetic_segments,
                                                target_stress_transcribed=(
                                                    leaf_stress_cache.get(lid, False)
                                                    and supports_stress
                                                ),
                                            )
                                            for lid, rf in chosen_leaf_items
                                        )
                                        / float(len(chosen_leaf_items)),
                                        6,
                                    ),
                                    -round(candidate_naturalness_score(cand, norm_ch_phons), 6),
                                    cand,
                                ),
                            )

                    if cand_proto_ch is not None:
                        if not supports_stress:
                            cand_proto_ch = (
                                strip_stress_from_segments(cand_proto_ch) or cand_proto_ch
                            )
                        c_rank_ch = cons_rank.get(ch, (1, 99, 0.0, ch_idx))
                        rank_key_ch = (
                            0 if has_multi_or_committed else 1,
                            -distinct_leaves,
                            c_rank_ch,
                            ch_idx,
                        )
                        branch_candidates.append(
                            (
                                rank_key_ch,
                                cand_proto_ch,
                                chosen_cg_ch
                                if (chosen_cg_ch and chosen_cg_ch in snap.cognate_clusters)
                                else None,
                                ch,
                            )
                        )

                if len(branch_candidates) == 2 and any(
                    item[0][0] == 0 for item in branch_candidates
                ):
                    branch_candidates.sort(key=lambda item: item[0])
                    win_proto = branch_candidates[0][1]
                    win_cg = branch_candidates[0][2]
                    lose_proto = branch_candidates[1][1]
                    if lose_proto != win_proto:
                        beam_tie: list[tuple[tuple[str, ...], float]] = [
                            (win_proto, 0.55),
                            (lose_proto, 0.45),
                        ]
                    else:
                        beam_tie = [(win_proto, 1.0)]
                    recovered[cid] = (win_proto, beam_tie, win_cg)
                    if source_kind_out is not None:
                        source_kind_out[cid] = "binary_root_etymon_tie_candidate"

    return recovered


def backfill_ancestor_descendant_proto_gaps(
    workspace: FamilyWorkspace,
    node_proto_lexicons: Mapping[str, NodeProtoLexiconState],
    *,
    branch_rules_override: Mapping[str, Sequence[Any]] | None = None,
    nodes_override: Mapping[str, Any] | None = None,
) -> tuple[dict[str, NodeProtoLexiconState], tuple[tuple[str, str, tuple[str, ...]], ...]]:
    """Deterministically project ``proto(A, C)`` down ``branch_rules(A => X)`` with provenance tracking.

    For every non-Root internal node ``X`` that already has a committed ``NodeProtoLexiconState``,
    evaluates BOTH missing concepts AND previously backfilled slots (``cur_lex.backfilled_concepts``):
    - Never overwrites agent-committed/overridden concepts (outside ``backfilled_concepts``).
    - Re-projects ``projected = apply_forward_rules(proto(A, C), branch_rules(A => X))`` on every
      invocation (including ``edit_branch_rules``, ``commit_node_proto_lexicon``, and pre-R07
      ``finalize_reconstruction``) so Phase-4 -> Phase-5 rule additions immediately replace stale
      unshifted forms!
    - Verifies cascading ``projected`` down ``X => D`` matches at least one non-borrowed,
      non-Wanderwort descendant ``D`` via shared cognate cluster OR close rule-projected match
      (``feature_ned <= 0.22``).
    - Updates ``X[C] = projected`` (tagged in ``backfilled_concepts``), or removes any stale
      previously backfilled ``C`` that is no longer corroborated!
    """
    snap = workspace.current_snapshot
    nodes_map = nodes_override if nodes_override is not None else snap.nodes
    updated: dict[str, NodeProtoLexiconState] = dict(node_proto_lexicons)
    if "Root" not in nodes_map or len(updated) < 2:
        return updated, ()

    # Top-down BFS over internal non-Root nodes that already have a committed lexicon.
    bfs_internals: list[str] = []
    q: deque[str] = deque(["Root"])
    while q:
        cur = q.popleft()
        for ch in nodes_map[cur].children:
            if not nodes_map[ch].is_leaf:
                if ch in updated:
                    bfs_internals.append(ch)
                q.append(ch)
    if not bfs_internals:
        return updated, ()

    def _desc_leaves(nid: str) -> frozenset[str]:
        if nodes_override is None:
            return workspace.descendant_leaves(nid)
        leaves: set[str] = set()
        stack = [nid]
        while stack:
            cur_n = stack.pop()
            st_node = nodes_map.get(cur_n)
            if st_node is None:
                continue
            if st_node.is_leaf:
                leaves.add(cur_n)
            else:
                stack.extend(st_node.children)
        return frozenset(leaves)

    form_to_cluster: dict[str, Any] = {}
    for cg in sorted(snap.cognate_clusters.values(), key=lambda x: x.cluster_id):
        for fid in cg.form_ids:
            form_to_cluster[fid] = cg

    engine: ForwardRuleEngine | None = None
    compiled_by_edge: dict[str, tuple[Any, ...]] = {}
    leaf_forms_cache: dict[str, dict[str, list[ResolvedNodeForm]]] = {}

    def _get_leaf_forms(lid: str) -> dict[str, list[ResolvedNodeForm]]:
        if lid not in leaf_forms_cache:
            lf_map, _ = resolve_leaf_active_forms(
                workspace,
                lid,
                exclude_borrowed=True,
                apply_morpheme_patterns=True,
                apply_semantic_shifts=False,
            )
            leaf_forms_cache[lid] = lf_map
        return leaf_forms_cache[lid]

    filled: list[tuple[str, str, tuple[str, ...]]] = []

    for node_id in bfs_internals:
        cur_lex = updated[node_id]
        existing_backfilled = set(cur_lex.backfilled_concepts) & set(
            cur_lex.proto_forms_by_concept
        )
        agent_committed = set(cur_lex.proto_forms_by_concept) - existing_backfilled

        # Gather committed ancestors from nearest parent up to Root.
        ancestors: list[tuple[str, tuple[str, ...]]] = []
        anc = nodes_map[node_id].parent_id
        seen_anc: set[str] = set()
        while anc is not None and anc not in seen_anc:
            seen_anc.add(anc)
            if anc in updated:
                epath = _edge_path_between(snap, anc, node_id, nodes_override=nodes_map)
                if epath is not None:
                    ancestors.append((anc, epath))
            anc = nodes_map[anc].parent_id

        ancestor_cids = {
            cid
            for anc_id, _ in ancestors
            for cid in updated[anc_id].proto_forms_by_concept
        }
        candidate_cids = sorted((ancestor_cids - agent_committed) | existing_backfilled)
        if not candidate_cids:
            continue

        if engine is None:
            engine, compiled_by_edge = _compile_workspace_forward_engine(
                workspace,
                extra_lexicons=updated,
                branch_rules_override=branch_rules_override,
            )

        desc_leaves = _desc_leaves(node_id)
        # Collect committed internal descendants of node_id (BFS).
        desc_internals: list[tuple[str, tuple[str, ...]]] = []
        dq: deque[str] = deque([node_id])
        while dq:
            cur_d = dq.popleft()
            for ch in nodes_map[cur_d].children:
                if not nodes_map[ch].is_leaf:
                    if ch in updated:
                        dpath = _edge_path_between(snap, node_id, ch, nodes_override=nodes_map)
                        if dpath is not None:
                            desc_internals.append((ch, dpath))
                    dq.append(ch)

        new_forms = dict(cur_lex.proto_forms_by_concept)
        new_source_clusters = dict(cur_lex.source_cluster_by_concept)
        new_beams = dict(cur_lex.beam_candidates_by_concept)
        new_backfilled = set(existing_backfilled)
        lex_changed = False

        for cid in candidate_cids:
            # Find nearest ancestor carrying cid.
            nearest_anc: tuple[str, tuple[str, ...]] | None = None
            for anc_id, epath in ancestors:
                if cid in updated[anc_id].proto_forms_by_concept:
                    nearest_anc = (anc_id, epath)
                    break
            if nearest_anc is None:
                if cid in existing_backfilled:
                    new_forms.pop(cid, None)
                    new_source_clusters.pop(cid, None)
                    new_beams.pop(cid, None)
                    new_backfilled.discard(cid)
                    lex_changed = True
                continue
            anc_id, path_anc_to_node = nearest_anc
            anc_segs = _phonetic_tokens(updated[anc_id].proto_forms_by_concept[cid])
            if not anc_segs:
                if cid in existing_backfilled:
                    new_forms.pop(cid, None)
                    new_source_clusters.pop(cid, None)
                    new_beams.pop(cid, None)
                    new_backfilled.discard(cid)
                    lex_changed = True
                continue
            pred_node = _phonetic_tokens(
                _cascade_edge_path(
                    engine, compiled_by_edge, path_anc_to_node, anc_segs, concept_id=cid
                )
            )
            if not pred_node:
                if cid in existing_backfilled:
                    new_forms.pop(cid, None)
                    new_source_clusters.pop(cid, None)
                    new_beams.pop(cid, None)
                    new_backfilled.discard(cid)
                    lex_changed = True
                continue

            # Cognate clusters attested in cid among non-node_id non-borrowed descendants of anc_id.
            anc_other_leaves = _desc_leaves(anc_id) - desc_leaves
            anc_ext_cgs: set[str] = set()
            for o_lid in sorted(anc_other_leaves):
                for o_rf in _get_leaf_forms(o_lid).get(cid, ()):
                    if o_rf.concept_id != cid or _is_borrowed_or_uncertain_form(snap, o_rf.form_id):
                        continue
                    o_cg = form_to_cluster.get(o_rf.form_id)
                    if o_cg is not None:
                        anc_ext_cgs.add(o_cg.cluster_id)

            has_consistent_descendant = False
            # Check agent-committed (non-backfilled) internal descendants first (e.g. Proto_13).
            for d_nid, path_node_to_d in desc_internals:
                d_lex = updated[d_nid]
                if cid not in d_lex.proto_forms_by_concept or cid in d_lex.backfilled_concepts:
                    continue
                d_segs = _phonetic_tokens(d_lex.proto_forms_by_concept[cid])
                if not d_segs:
                    continue
                pred_d = _phonetic_tokens(
                    _cascade_edge_path(
                        engine, compiled_by_edge, path_node_to_d, pred_node, concept_id=cid
                    )
                )
                d_stress = taxon_has_explicit_stress(workspace, d_nid)
                anc_stress = taxon_has_explicit_stress(workspace, anc_id)
                exact_d, _ = segments_match_target(
                    pred_d, d_segs, target_stress_transcribed=d_stress
                )
                if (not exact_d) and _is_wanderwort_vetoed(
                    snap,
                    engine,
                    compiled_by_edge,
                    child_node_id=d_nid,
                    ch_phon=d_segs,
                    ext_node_id=anc_id,
                    ext_phon=anc_segs,
                    concept_id=cid,
                    nodes_override=nodes_map,
                    child_stress_transcribed=d_stress,
                    ext_stress_transcribed=anc_stress,
                ):
                    continue
                d_cg = _dominant_cluster_for_internal_child(workspace, d_nid, cid)
                proj_d_ned = (
                    0.0
                    if exact_d
                    else stress_aware_feature_ned(
                        pred_d, d_segs, target_stress_transcribed=d_stress
                    )
                )
                proj_d_match = exact_d or _is_close_phonetic_cognate(
                    pred_d, d_segs, max_feature_ned=0.22
                ) or (
                    pred_d != anc_segs
                    and len(pred_d) >= 2
                    and len(d_segs) >= 2
                    and proj_d_ned <= 0.22
                )
                if proj_d_match or (d_cg is not None and d_cg in anc_ext_cgs):
                    has_consistent_descendant = True
                    break

            # Also check non-borrowed / non-suspect native descendant leaves under node_id.
            if not has_consistent_descendant:
                for lid in sorted(desc_leaves):
                    l_forms = _get_leaf_forms(lid).get(cid, ())
                    if not l_forms:
                        continue
                    path_node_to_lid = _edge_path_between(
                        snap, node_id, lid, nodes_override=nodes_map
                    )
                    if path_node_to_lid is None:
                        continue
                    pred_lid = _phonetic_tokens(
                        _cascade_edge_path(
                            engine, compiled_by_edge, path_node_to_lid, pred_node, concept_id=cid
                        )
                    )
                    for rf in l_forms:
                        if rf.concept_id != cid or _is_borrowed_or_uncertain_form(snap, rf.form_id):
                            continue
                        d_segs = rf.phonetic_segments
                        if not d_segs:
                            continue
                        lid_stress = taxon_has_explicit_stress(workspace, lid)
                        anc_stress = taxon_has_explicit_stress(workspace, anc_id)
                        exact_d, _ = segments_match_target(
                            pred_lid, d_segs, target_stress_transcribed=lid_stress
                        )
                        if (not exact_d) and _is_wanderwort_vetoed(
                            snap,
                            engine,
                            compiled_by_edge,
                            child_node_id=lid,
                            ch_phon=d_segs,
                            ext_node_id=anc_id,
                            ext_phon=anc_segs,
                            concept_id=cid,
                            nodes_override=nodes_map,
                            child_stress_transcribed=lid_stress,
                            ext_stress_transcribed=anc_stress,
                        ):
                            continue
                        d_cg_obj = form_to_cluster.get(rf.form_id)
                        d_cg = d_cg_obj.cluster_id if d_cg_obj is not None else None
                        is_ejected = bool(
                            d_cg_obj is not None
                            and d_cg_obj.origin == "agent_edited"
                            and len(d_cg_obj.form_ids) == 1
                        )
                        proj_lid_ned = (
                            0.0
                            if exact_d
                            else stress_aware_feature_ned(
                                pred_lid, d_segs, target_stress_transcribed=lid_stress
                            )
                        )
                        proj_lid_match = exact_d or (
                            not is_ejected
                            and (
                                _is_close_phonetic_cognate(
                                    pred_lid, d_segs, max_feature_ned=0.22
                                )
                                or (
                                    pred_lid != anc_segs
                                    and len(pred_lid) >= 2
                                    and len(d_segs) >= 2
                                    and proj_lid_ned <= 0.22
                                )
                            )
                        )
                        if proj_lid_match or (d_cg is not None and d_cg in anc_ext_cgs):
                            has_consistent_descendant = True
                            break
                    if has_consistent_descendant:
                        break

            if has_consistent_descendant:
                if new_forms.get(cid) != pred_node or cid not in existing_backfilled:
                    lex_changed = True
                    filled.append((node_id, cid, pred_node))
                new_forms[cid] = pred_node
                anc_src_cg = updated[anc_id].source_cluster_by_concept.get(cid)
                if anc_src_cg is not None and anc_src_cg in snap.cognate_clusters:
                    new_source_clusters[cid] = anc_src_cg
                new_beams[cid] = ((pred_node, 1.0),)
                new_backfilled.add(cid)
            elif cid in existing_backfilled:
                new_forms.pop(cid, None)
                new_source_clusters.pop(cid, None)
                new_beams.pop(cid, None)
                new_backfilled.discard(cid)
                lex_changed = True

        if lex_changed:
            updated[node_id] = cur_lex.model_copy(
                update={
                    "proto_forms_by_concept": new_forms,
                    "source_cluster_by_concept": new_source_clusters,
                    "beam_candidates_by_concept": new_beams,
                    "backfilled_concepts": tuple(sorted(new_backfilled)),
                    "reconstructed_concept_count": len(new_forms),
                }
            )

    return updated, tuple(filled)


def _norm_redup_segment(tok: str) -> str:
    """Normalize segment for reduplication copy matching (strip stress & length marks)."""
    return strip_stress_marks(tok).replace("ː", "").replace("ˑ", "")


def _is_reduplicant_affix(
    affix_phon: Sequence[str],
    stem_phon: Sequence[str],
    position: Literal["prefix", "suffix"],
) -> bool:
    """Return True iff ``affix_phon`` is a partial/full reduplicant copying ``stem_phon``."""
    if not affix_phon or not stem_phon or len(affix_phon) > len(stem_phon):
        return False
    target = (
        stem_phon[: len(affix_phon)]
        if position == "prefix"
        else stem_phon[-len(affix_phon) :]
    )
    norm_a = tuple(_norm_redup_segment(t) for t in affix_phon)
    norm_t = tuple(_norm_redup_segment(t) for t in target)
    if norm_a == norm_t:
        return True
    if len(affix_phon) >= 2:
        if sequence_feature_ned(affix_phon, target) <= 0.12:
            # Verify consonant skeleton copies closely (allows fixed-vowel Ci+CVCV or minor
            # voicing/lenition assimilation while rejecting unrelated CV prefixes like ka+tapa).
            c_pairs = [
                (a_t, t_t)
                for a_t, t_t in zip(affix_phon, target, strict=True)
                if is_consonant_segment(a_t) or is_consonant_segment(t_t)
            ]
            if c_pairs and all(
                is_consonant_segment(a_t)
                and is_consonant_segment(t_t)
                and sequence_feature_ned((a_t,), (t_t,)) <= 0.05
                for a_t, t_t in c_pairs
            ):
                return True
    return False


def _detect_boundary_affix_spans(
    ordered_children: tuple[str, ...],
    present_children: tuple[str, ...],
    by_v: Mapping[str, tuple[str | None, ...]],
    norm_rows: Mapping[str, tuple[str | None, ...]],
    claim_by_reflexes: Mapping[tuple[str | None, ...], WorkspaceSharedClaimSpec],
    width: int,
) -> dict[
    int,
    tuple[
        int,
        int,
        Literal["prefix", "suffix", "infix"],
        tuple[str, ...],
        dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
    ],
]:
    """Detect non-overlapping gapped boundary-anchored affix/reduplication spans.

    Handles peripheral (``prefix +`` / ``+ suffix``), stacked multi-affix runs
    (e.g. ``A+B+C`` vs ``C`` or ``A``), shifted medial reduplicants
    (e.g. ``TaxonA: ('χ','a','+','χ','a','j','aː')`` vs ``TaxonB: ('χ','a',None,None,None,'j','aː')``),
    interior-``+`` fixed-vowel reduplicants (e.g. ``('k','i','+','k','a','j','aː')`` vs
    ``('k',None,None,None,'a','j','aː')`` where ``cols 1..3 = ('i','+','k')``), and
    boundary-enclosed infixes (``+infix+``).

    Algebraic safety invariant: for every affix-carrying daughter ``a in A``, removing
    ``cols = [s..e]`` from ``a``'s row MUST equal either the exact post-boundary stem ``S``
    (prefix drop) or the exact pre-boundary stem ``P`` (suffix drop) — or ``cols`` is
    enclosed by boundary tokens on both ends — guaranteeing ``DROP(cols)`` never emits
    spliced hybrids and preserving exact ``(affix, stem)`` pairs for reduplication checks.
    """
    if width < 2 or len(present_children) < 2:
        return {}

    has_claim = [
        tuple(by_v[ch][c] for ch in ordered_children) in claim_by_reflexes
        for c in range(width)
    ]
    used_cols: set[int] = set()
    spans_by_start: dict[
        int,
        tuple[
            int,
            int,
            Literal["prefix", "suffix", "infix"],
            tuple[str, ...],
            dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
        ],
    ] = {}

    for b_col in range(width):
        if b_col in used_cols or has_claim[b_col]:
            continue
        affix_children = tuple(
            ch for ch in present_children if norm_rows[ch][b_col] is not None
        )
        if not (0 < len(affix_children) < len(present_children)):
            continue
        if not all(
            norm_rows[ch][b_col] in MORPHOLOGICAL_BOUNDARY_TOKENS
            for ch in affix_children
        ):
            continue

        bare_children = tuple(
            ch for ch in present_children if ch not in affix_children
        )

        # Expand maximal contiguous gapped run containing b_col where every bare child is None.
        g_start = b_col
        while (
            g_start > 0
            and (g_start - 1) not in used_cols
            and not has_claim[g_start - 1]
            and all(norm_rows[ch][g_start - 1] is None for ch in bare_children)
            and any(norm_rows[ch][g_start - 1] is not None for ch in affix_children)
        ):
            g_start -= 1

        g_end = b_col
        while (
            g_end + 1 < width
            and (g_end + 1) not in used_cols
            and not has_claim[g_end + 1]
            and all(norm_rows[ch][g_end + 1] is None for ch in bare_children)
            and any(norm_rows[ch][g_end + 1] is not None for ch in affix_children)
        ):
            g_end += 1

        if g_end - g_start + 1 < 2:
            continue

        # Collect every boundary column inside the maximal gapped run [g_start..g_end]
        # so stacked multi-affix runs (e.g. A+B+C vs C or A) test the full maximal run
        # against every internal boundary before falling back to partial sub-runs.
        run_b_cols = [
            c
            for c in range(g_start, g_end + 1)
            if not has_claim[c]
            and all(
                norm_rows[ch][c] in MORPHOLOGICAL_BOUNDARY_TOKENS
                for ch in affix_children
            )
        ]

        # Pass 1: full maximal run (g_start, g_end) against every boundary column in the run
        # (covers peripheral, stacked A+B+C, medial, interior-+, and bounded infix).
        candidate_specs: list[tuple[int, int, int]] = [
            (g_start, g_end, bc) for bc in run_b_cols
        ]
        # Pass 2: boundary-anchored sub-runs (largest span first) if extra non-affix gapped
        # segments adjoin the run on either side.
        partial_specs: list[tuple[int, int, int]] = []
        for bc in run_b_cols:
            if g_start < bc:
                partial_specs.append((g_start, bc, bc))
            if bc < g_end:
                partial_specs.append((bc, g_end, bc))
        partial_specs.sort(key=lambda item: (-(item[1] - item[0] + 1), item[0], item[2]))
        candidate_specs.extend(partial_specs)

        matched_span: (
            tuple[
                int,
                int,
                Literal["prefix", "suffix", "infix"],
                dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
            ]
            | None
        ) = None

        for s, e, anchor_b_col in candidate_specs:
            if e - s + 1 < 2:
                continue
            per_child_kinds: set[Literal["prefix", "suffix", "infix"]] = set()
            per_child_meta: dict[
                str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]
            ] = {}
            valid_all = True
            for ch in affix_children:
                row = norm_rows[ch]
                full_ch = tuple(t for t in row if t is not None)
                b_pos = sum(1 for c in range(anchor_b_col) if row[c] is not None)
                p_side = full_ch[:b_pos]
                s_side = full_ch[b_pos + 1 :]
                dropped_ch = tuple(
                    row[c]
                    for c in range(width)
                    if (c < s or c > e) and row[c] is not None
                )
                if not any(t not in MORPHOLOGICAL_BOUNDARY_TOKENS for t in dropped_ch):
                    valid_all = False
                    break

                # Prefix drop: removing [s..e] yields exact post-boundary stem S.
                if (
                    p_side
                    and any(t not in MORPHOLOGICAL_BOUNDARY_TOKENS for t in p_side)
                    and dropped_ch == s_side
                ):
                    affix_phon = tuple(
                        t for t in p_side if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                    )
                    # Immediate adjacent stem morpheme after '+' (stop at any later boundary).
                    adj_stem: list[str] = []
                    for t in s_side:
                        if t in MORPHOLOGICAL_BOUNDARY_TOKENS:
                            break
                        adj_stem.append(t)
                    per_child_kinds.add("prefix")
                    per_child_meta[ch] = (
                        affix_phon,
                        tuple(adj_stem),
                        tuple(t for t in dropped_ch if t not in MORPHOLOGICAL_BOUNDARY_TOKENS),
                        tuple(t for t in full_ch if t not in MORPHOLOGICAL_BOUNDARY_TOKENS),
                    )
                # Suffix drop: removing [s..e] yields exact pre-boundary stem P.
                elif (
                    s_side
                    and any(t not in MORPHOLOGICAL_BOUNDARY_TOKENS for t in s_side)
                    and dropped_ch == p_side
                ):
                    affix_phon = tuple(
                        t for t in s_side if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                    )
                    # Immediate adjacent stem morpheme before '+' (stop at any earlier boundary).
                    adj_stem_rev: list[str] = []
                    for t in reversed(p_side):
                        if t in MORPHOLOGICAL_BOUNDARY_TOKENS:
                            break
                        adj_stem_rev.append(t)
                    adj_stem_rev.reverse()
                    per_child_kinds.add("suffix")
                    per_child_meta[ch] = (
                        affix_phon,
                        tuple(adj_stem_rev),
                        tuple(t for t in dropped_ch if t not in MORPHOLOGICAL_BOUNDARY_TOKENS),
                        tuple(t for t in full_ch if t not in MORPHOLOGICAL_BOUNDARY_TOKENS),
                    )
                # Bounded infix drop: span starts and ends with boundary tokens enclosing >=1 segment.
                elif (
                    e - s + 1 >= 3
                    and row[s] in MORPHOLOGICAL_BOUNDARY_TOKENS
                    and row[e] in MORPHOLOGICAL_BOUNDARY_TOKENS
                    and any(
                        row[c] is not None and row[c] not in MORPHOLOGICAL_BOUNDARY_TOKENS
                        for c in range(s + 1, e)
                    )
                ):
                    infix_phon = tuple(
                        row[c]
                        for c in range(s + 1, e)
                        if row[c] is not None
                        and row[c] not in MORPHOLOGICAL_BOUNDARY_TOKENS
                    )
                    per_child_kinds.add("infix")
                    per_child_meta[ch] = (
                        infix_phon,
                        tuple(t for t in dropped_ch if t not in MORPHOLOGICAL_BOUNDARY_TOKENS),
                        tuple(t for t in dropped_ch if t not in MORPHOLOGICAL_BOUNDARY_TOKENS),
                        tuple(t for t in full_ch if t not in MORPHOLOGICAL_BOUNDARY_TOKENS),
                    )
                else:
                    valid_all = False
                    break

            if valid_all and len(per_child_kinds) == 1:
                matched_span = (s, e, next(iter(per_child_kinds)), per_child_meta)
                break

        if matched_span is not None:
            s, e, kind, meta = matched_span
            spans_by_start[s] = (s, e, kind, affix_children, meta)
            used_cols.update(range(s, e + 1))

    return spans_by_start


_ARCHAIC_ENRICHMENT_MARKS: frozenset[str] = frozenset(
    {"ː", "ʰ", "ʼ", "ʷ", "ʲ", "\u0303", "ˤ"}
)
_UVULAR_VELAR_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {("q", "k"), ("ɢ", "g"), ("χ", "x"), ("ʁ", "ɣ")}
)
_LENITED_TARGET_SEGMENTS: frozenset[str] = frozenset(
    {"h", "ʔ", "r", "ɾ", "w", "j", "s", "x", "ɣ", "β", "ð"}
)


def _is_archaic_witness_retention(w_seg: str, maj_seg: str) -> bool:
    """Return True when ``w_seg`` preserves an archaic phonological feature lost in ``maj_seg``."""
    w_nfd = unicodedata.normalize("NFD", w_seg)
    m_nfd = unicodedata.normalize("NFD", maj_seg)
    w_marks = {ch for ch in w_nfd if ch in _ARCHAIC_ENRICHMENT_MARKS}
    m_marks = {ch for ch in m_nfd if ch in _ARCHAIC_ENRICHMENT_MARKS}
    if w_marks - m_marks:
        return True
    w_clean = strip_stress_marks(w_seg)
    m_clean = strip_stress_marks(maj_seg)
    if (w_clean, m_clean) in _UVULAR_VELAR_PAIRS:
        return True
    w_is_stop_or_aff = (
        segment_matches_builtin_class(w_clean, "STOP")
        or segment_matches_builtin_class(w_clean, "AFFRICATE")
    ) and w_clean != "ʔ"
    if w_is_stop_or_aff:
        m_is_lenited = (
            m_clean in _LENITED_TARGET_SEGMENTS
            or segment_matches_builtin_class(m_clean, "FRICATIVE")
            or segment_matches_builtin_class(m_clean, "LIQUID")
            or segment_matches_builtin_class(m_clean, "GLIDE")
            or segment_matches_builtin_class(m_clean, "LARYNGEAL")
        )
        if m_is_lenited:
            return True
    return False


def _extract_rule_sub_pairs(parsed_rule: Any) -> list[tuple[str, str]]:
    """Extract simple 1-to-1 ``(src, dst)`` substitution pairs with ``src != dst`` from a parsed rule."""
    if (
        getattr(parsed_rule, "operation", None) != ForwardRuleOperation.SUBSTITUTE
        or is_stress_shift_rule(parsed_rule)
        or is_syllable_grammar_rule(parsed_rule)
        or len(getattr(parsed_rule, "targets", ())) != 1
        or len(getattr(parsed_rule, "replacements", ())) != 1
    ):
        return []
    target = parsed_rule.targets[0]
    rep = parsed_rule.replacements[0]
    pairs: list[tuple[str, str]] = []
    if rep.kind == "set_map" and rep.set_map:
        for src, dst in rep.set_map:
            if src and dst and src != dst:
                pairs.append((src, dst))
    elif rep.kind == "literal" and rep.literal:
        if target.kind in {"literal", "disjunction"} and target.literals:
            for src in target.literals:
                if src and src != rep.literal:
                    pairs.append((src, rep.literal))
    return list(dict.fromkeys(pairs))


def _assemble_aligned_rows(
    ordered_children: tuple[str, ...],
    present_children: tuple[str, ...],
    by_v: Mapping[str, tuple[str | None, ...]],
    claim_by_reflexes: Mapping[tuple[str | None, ...], WorkspaceSharedClaimSpec],
    *,
    residue_policy: Literal["retain_from_witness", "drop"],
    witness_idx: int,
    tie_break_policy: str,
    adaptive_policy: AdaptiveBeamRetentionPolicy,
    allow_auto_stress: bool = True,
    outgroup_forms: Sequence[tuple[str, ...]] = (),
    conservatism_rank: Mapping[str, tuple[int, int, float, int]] | None = None,
    projected_claim_by_present_reflexes: Mapping[
        tuple[str | None, ...], WorkspaceSharedClaimSpec
    ]
    | None = None,
    projected_norm_claim_by_present_reflexes: Mapping[
        tuple[str | None, ...], WorkspaceSharedClaimSpec
    ]
    | None = None,
    confirmed_witness_innovations: Mapping[str, frozenset[tuple[str, str]]] | None = None,
    claimed_proto_with_peer_by_witness: Mapping[str, frozenset[tuple[str, str]]] | None = None,
    lone_witness_pair_concepts: Mapping[tuple[str, str, str], int] | None = None,
    descendant_leaf_counts: Mapping[str, int] | None = None,
    out_diagnostics: dict[str, Any] | None = None,
) -> tuple[tuple[str, ...], list[tuple[tuple[str, ...], float]], int, int]:
    """Assemble top-1 proto-form, adaptive beam, unaccounted count, and width for aligned rows."""
    width = len(by_v[ordered_children[0]]) if ordered_children else 0
    present_indices = [ordered_children.index(ch) for ch in present_children]
    daughter_forms = [
        tuple(t for t in by_v[ch] if t is not None) for ch in present_children
    ]

    # Pick an effective residue witness index guaranteed to be present in this cognate component,
    # ranking fallback candidates by conservatism score (never blindly falling back to index 0).
    eff_witness_idx = witness_idx
    if ordered_children[witness_idx] not in present_children and present_indices:
        if conservatism_rank is not None:
            best_present_ch = min(
                present_children,
                key=lambda ch: conservatism_rank.get(
                    ch, (1, 99, 0.0, ordered_children.index(ch))
                ),
            )
            eff_witness_idx = ordered_children.index(best_present_ch)
        else:
            eff_witness_idx = present_indices[0]
    eff_witness_ch = ordered_children[eff_witness_idx] if ordered_children else ""

    def _maybe_strip(seg: str | None) -> str | None:
        if seg is None or allow_auto_stress:
            return seg
        cleaned = strip_stress_marks(seg)
        return cleaned if cleaned else None

    norm_rows: dict[str, tuple[str | None, ...]] = {
        ch: tuple(_maybe_strip(by_v[ch][c]) for c in range(width))
        for ch in present_children
    }
    boundary_spans = _detect_boundary_affix_spans(
        ordered_children,
        present_children,
        by_v,
        norm_rows,
        claim_by_reflexes,
        width,
    )

    step_options: list[list[tuple[tuple[str, ...], float]]] = []
    concept_unacc = 0
    unacc_reflexes_list: list[tuple[str | None, ...]] = []
    leaked_stress = 0
    leaked_length = 0
    leaked_boundary = 0
    witness_innovation_override_count = 0
    col_idx = 0

    def _emit_claim_options(
        claim_spec: WorkspaceSharedClaimSpec,
        non_null_vals: Sequence[str],
    ) -> list[tuple[tuple[str, ...], float]]:
        # Always preserve stress marks explicitly supplied by the agent in shared_claims!
        p_tok = () if claim_spec.proto_segment is None else (claim_spec.proto_segment,)
        opts_out: list[tuple[tuple[str, ...], float]] = [
            (p_tok, math.log(max(1e-6, claim_spec.confidence)))
        ]
        if claim_spec.confidence < 0.99:
            rem = max(1e-6, 1.0 - claim_spec.confidence)
            alt_segs = [
                s_clean
                for s in dict.fromkeys(non_null_vals)
                if (s_clean := _maybe_strip(s)) is not None
                and s_clean != claim_spec.proto_segment
            ]
            alt_segs = list(dict.fromkeys(alt_segs))
            if alt_segs:
                share = rem / float(len(alt_segs))
                for alt in alt_segs[:2]:
                    opts_out.append(((alt,), math.log(share)))
        return opts_out

    while col_idx < width:
        span_info = boundary_spans.get(col_idx)
        if span_info is not None:
            s_col, e_col, span_kind, affix_children, span_meta = span_info
            span_len = e_col - s_col + 1
            concept_unacc += span_len
            if out_diagnostics is not None:
                for sc_i in range(s_col, e_col + 1):
                    unacc_reflexes_list.append(
                        tuple(by_v[ch][sc_i] for ch in ordered_children)
                    )

            if residue_policy == "drop":
                step_options.append([((), math.log(0.25))])
                col_idx = e_col + 1
                continue

            # Collect clean atomic RETAIN tuples (witness first if in affix_children).
            ordered_affix_ch = (
                (eff_witness_ch, *(ch for ch in affix_children if ch != eff_witness_ch))
                if eff_witness_ch in affix_children
                else affix_children
            )
            retain_tuples: list[tuple[str, ...]] = []
            for ch in ordered_affix_ch:
                span_toks = tuple(
                    t
                    for t in norm_rows[ch][s_col : e_col + 1]
                    if t is not None
                )
                if span_toks and span_toks not in retain_tuples:
                    retain_tuples.append(span_toks)
            if not retain_tuples:
                step_options.append([((), math.log(0.25))])
                col_idx = e_col + 1
                continue

            n_affix = len(affix_children)
            n_pres = len(present_children)
            if 2 * n_affix < n_pres:
                # Strict minority (< 50%) carries the boundary-delimited affix -> bare stem wins.
                prefer_drop = True
            elif 2 * n_affix > n_pres:
                # Strict majority (> 50%) carries the affix -> full affix + stem wins.
                prefer_drop = False
            else:
                # Exact 50%-50% tie (e.g. 1-vs-1 on a binary clade):
                # (a) Reduplicant copying adjacent stem -> bare stem wins regardless of witness!
                is_redup = span_kind in ("prefix", "suffix") and any(
                    _is_reduplicant_affix(
                        span_meta[ch][0], span_meta[ch][1], span_kind
                    )
                    for ch in affix_children
                )
                if is_redup:
                    prefer_drop = True
                elif outgroup_forms:
                    # (b) Outgroup attestation tie-breaker on non-reduplicant 50%-50% ties.
                    rep_ch = ordered_affix_ch[0]
                    bare_phon = span_meta[rep_ch][2]
                    full_phon = span_meta[rep_ch][3]
                    og_bare = 0
                    og_full = 0
                    for og_phon in outgroup_forms:
                        if not og_phon:
                            continue
                        d_bare = sequence_feature_ned(og_phon, bare_phon)
                        d_full = sequence_feature_ned(og_phon, full_phon)
                        if min(d_bare, d_full) > 0.25:
                            continue
                        if d_bare + 0.05 < d_full:
                            og_bare += 1
                        elif d_full + 0.05 < d_bare:
                            og_full += 1
                    if og_bare > og_full:
                        prefer_drop = True
                    elif og_full > og_bare:
                        prefer_drop = False
                    else:
                        prefer_drop = eff_witness_ch not in affix_children
                else:
                    # (c) Unresolved 1-vs-1 tie: witness wins #1, opposite clean form is #2!
                    prefer_drop = eff_witness_ch not in affix_children

            if prefer_drop:
                span_opts: list[tuple[tuple[str, ...], float]] = [((), math.log(0.25))]
                for r_i, r_toks in enumerate(retain_tuples[:2], start=1):
                    span_opts.append((r_toks, math.log(0.25) - 0.45 * r_i))
            else:
                span_opts = [
                    (retain_tuples[0], math.log(0.25)),
                    ((), math.log(0.25) - 0.45),
                ]
                for r_toks in retain_tuples[1:2]:
                    span_opts.append((r_toks, math.log(0.25) - 0.90))
            step_options.append(span_opts)
            col_idx = e_col + 1
            continue

        reflexes = tuple(by_v[ch][col_idx] for ch in ordered_children)
        present_reflexes = tuple(reflexes[i] for i in present_indices)
        non_null = [s for s in present_reflexes if s is not None]
        if not non_null:
            step_options.append([((), 0.0)])
            col_idx += 1
            continue

        claim = claim_by_reflexes.get(reflexes)
        if claim is not None:
            step_options.append(_emit_claim_options(claim, non_null))
            col_idx += 1
            continue

        norm_present_reflexes = tuple(norm_rows[ch][col_idx] for ch in present_children)
        norm_non_null = [s for s in norm_present_reflexes if s is not None]
        if not norm_non_null:
            step_options.append([((), 0.0)])
            col_idx += 1
            continue

        # Unanimous non-null column across ALL attesting witnesses resolves as identity!
        if len(set(norm_non_null)) == 1 and all(s is not None for s in norm_present_reflexes):
            step_options.append([((norm_non_null[0],), 0.0)])
            col_idx += 1
            continue

        # Partial-presence claim projection: generalize full-node shared_claims onto
        # disagreeing/gapped partial-presence rows whenever unambiguous.
        if len(present_children) < len(ordered_children):
            proj_claim: WorkspaceSharedClaimSpec | None = None
            if projected_claim_by_present_reflexes is not None:
                proj_claim = projected_claim_by_present_reflexes.get(present_reflexes)
            if (
                proj_claim is None
                and not allow_auto_stress
                and projected_norm_claim_by_present_reflexes is not None
            ):
                proj_claim = projected_norm_claim_by_present_reflexes.get(
                    norm_present_reflexes
                )
            if proj_claim is not None:
                step_options.append(_emit_claim_options(proj_claim, non_null))
                col_idx += 1
                continue

        # Width-1 morphological boundary-only column ('-' and/or '+' vs fused None):
        # retain majority boundary token when structural interior/shared-affix criteria hold,
        # without inflating concept_unacc.
        if (
            all(s is None or s in MORPHOLOGICAL_BOUNDARY_TOKENS for s in present_reflexes)
            and any(s in MORPHOLOGICAL_BOUNDARY_TOKENS for s in present_reflexes)
        ):
            n_bnd = sum(
                1 for s in present_reflexes if s in MORPHOLOGICAL_BOUNDARY_TOKENS
            )
            n_pres = len(present_children)
            bnd_children = [
                ch
                for ch, s in zip(present_children, present_reflexes)
                if s in MORPHOLOGICAL_BOUNDARY_TOKENS
            ]
            fused_children = [
                ch for ch, s in zip(present_children, present_reflexes) if s is None
            ]
            has_shared_suffix = (
                bool(fused_children)
                and any(
                    by_v[ch][k] is not None
                    and by_v[ch][k] not in MORPHOLOGICAL_BOUNDARY_TOKENS
                    for ch in bnd_children
                    for k in range(col_idx + 1, width)
                )
                and any(
                    by_v[ch][k] is not None
                    and by_v[ch][k] not in MORPHOLOGICAL_BOUNDARY_TOKENS
                    for ch in fused_children
                    for k in range(col_idx + 1, width)
                )
            )
            has_interior_bnd_child = any(
                any(
                    by_v[ch][k] is not None
                    and by_v[ch][k] not in MORPHOLOGICAL_BOUNDARY_TOKENS
                    for k in range(0, col_idx)
                )
                and any(
                    by_v[ch][k] is not None
                    and by_v[ch][k] not in MORPHOLOGICAL_BOUNDARY_TOKENS
                    for k in range(col_idx + 1, width)
                )
                for ch in bnd_children
            )
            if n_pres == 2 and n_bnd == 1:
                # On binary width-1 boundary columns, require EITHER phonological compatibility
                # on the shared affix side OR witness membership in bnd_children before
                # retaining the boundary (kills unaligned stray boundary artifacts while
                # preserving kat-s/kats and omi+tɬ/omitɬ).
                d_ch = bnd_children[0]
                f_ch = fused_children[0]
                r_bnd = tuple(
                    t
                    for t in by_v[d_ch][col_idx + 1 :]
                    if t is not None and t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                )
                r_fused = tuple(
                    t
                    for t in by_v[f_ch][col_idx + 1 :]
                    if t is not None and t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                )
                l_bnd = tuple(
                    t
                    for t in by_v[d_ch][:col_idx]
                    if t is not None and t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                )
                l_fused = tuple(
                    t
                    for t in by_v[f_ch][:col_idx]
                    if t is not None and t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                )
                suffix_compat = (
                    bool(r_bnd and r_fused)
                    and abs(len(r_bnd) - len(r_fused)) <= 1
                    and (
                        sequence_feature_ned(r_bnd, r_fused) <= 0.30
                        or r_bnd[-len(r_fused) :] == r_fused
                        or r_fused[-len(r_bnd) :] == r_bnd
                    )
                )
                prefix_compat = (
                    bool(l_bnd and l_fused)
                    and len(l_bnd) <= 3
                    and abs(len(l_bnd) - len(l_fused)) <= 1
                    and (
                        sequence_feature_ned(l_bnd, l_fused) <= 0.30
                        or l_bnd[: len(l_fused)] == l_fused
                        or l_fused[: len(l_bnd)] == l_bnd
                    )
                )
                retain_bnd = has_interior_bnd_child and (
                    suffix_compat or prefix_compat or eff_witness_ch in bnd_children
                )
            else:
                retain_bnd = has_interior_bnd_child and (
                    2 * n_bnd >= n_pres or (n_bnd >= 2 and has_shared_suffix)
                )
            if retain_bnd:
                bnd_tok_by_ch = {
                    ch: s
                    for ch, s in zip(present_children, present_reflexes)
                    if s in MORPHOLOGICAL_BOUNDARY_TOKENS
                }
                bnd_counts = Counter(bnd_tok_by_ch.values())
                max_bnd_cnt = max(bnd_counts.values())
                top_bnd_toks = [
                    tok for tok, cnt in bnd_counts.items() if cnt == max_bnd_cnt
                ]
                if len(top_bnd_toks) == 1:
                    chosen_bnd = top_bnd_toks[0]
                elif (
                    eff_witness_ch in bnd_tok_by_ch
                    and bnd_tok_by_ch[eff_witness_ch] in top_bnd_toks
                ):
                    chosen_bnd = bnd_tok_by_ch[eff_witness_ch]
                elif "-" in top_bnd_toks:
                    chosen_bnd = "-"
                else:
                    chosen_bnd = sorted(top_bnd_toks)[0]
                step_options.append([((chosen_bnd,), 0.0)])
            else:
                step_options.append([((), 0.0)])
            col_idx += 1
            continue

        # Unaccounted / residue column.
        concept_unacc += 1
        if out_diagnostics is not None:
            unacc_reflexes_list.append(reflexes)
        if residue_policy == "drop":
            step_options.append([((), math.log(0.25))])
        else:
            w_seg = _maybe_strip(reflexes[eff_witness_idx])
            override_seg: str | None = None
            if w_seg is not None and w_seg not in MORPHOLOGICAL_BOUNDARY_TOKENS:
                non_null_items = [
                    (ch, norm_rows[ch][col_idx])
                    for ch in present_children
                    if norm_rows[ch][col_idx] is not None
                ]
                nn_counts = Counter(
                    seg
                    for _, seg in non_null_items
                    if seg is not None and seg not in MORPHOLOGICAL_BOUNDARY_TOKENS
                )
                w_count = nn_counts.get(w_seg, 0)
                peer_counts = {
                    seg: cnt for seg, cnt in nn_counts.items() if seg != w_seg
                }
                max_peer_count = max(peer_counts.values(), default=0)

                # (7b-i) Claim / rule-backed witness innovation override (merger-safe):
                witness_innovs = (
                    confirmed_witness_innovations.get(eff_witness_ch, frozenset())
                    if confirmed_witness_innovations is not None
                    else frozenset()
                )
                if witness_innovs and w_count < max_peer_count:
                    matching_xs = [
                        x
                        for x, cnt in peer_counts.items()
                        if cnt >= 2 and (x, w_seg) in witness_innovs
                    ]
                    if len(matching_xs) == 1:
                        override_seg = matching_xs[0]

                # (7b-ii) Lone-witness supermajority lenition guard (recurrence + archaic-preserver safe):
                if override_seg is None and w_count == 1:
                    other_items = [
                        (ch, seg)
                        for ch, seg in non_null_items
                        if ch != eff_witness_ch and seg is not None
                    ]
                    other_segs = {seg for _, seg in other_items}
                    if len(other_segs) == 1:
                        maj_seg = next(iter(other_segs))
                        if (
                            maj_seg != w_seg
                            and maj_seg not in MORPHOLOGICAL_BOUNDARY_TOKENS
                        ):
                            n_other_children = len(other_items)
                            if descendant_leaf_counts is not None:
                                other_leaves = sum(
                                    descendant_leaf_counts.get(ch, 1)
                                    for ch, _ in other_items
                                )
                                total_nn_leaves = other_leaves + descendant_leaf_counts.get(
                                    eff_witness_ch, 1
                                )
                            else:
                                other_leaves = n_other_children
                                total_nn_leaves = n_other_children + 1
                            cond1_supermajority = n_other_children >= 3 or (
                                n_other_children >= 2
                                and other_leaves >= 3
                                and (4 * other_leaves >= 3 * total_nn_leaves)
                            )
                            cond2_recurrent = (
                                lone_witness_pair_concepts is not None
                                and lone_witness_pair_concepts.get(
                                    (eff_witness_ch, w_seg, maj_seg), 0
                                )
                                >= 2
                            )
                            witness_claimed_peers = (
                                claimed_proto_with_peer_by_witness.get(
                                    eff_witness_ch, frozenset()
                                )
                                if claimed_proto_with_peer_by_witness is not None
                                else frozenset()
                            )
                            cond3_not_claimed_w = (w_seg, maj_seg) not in witness_claimed_peers
                            cond4_not_archaic = not _is_archaic_witness_retention(
                                w_seg, maj_seg
                            )
                            if (
                                cond1_supermajority
                                and cond2_recurrent
                                and cond3_not_claimed_w
                                and cond4_not_archaic
                            ):
                                # Contextual column directional naturalness score (avoids
                                # 1-token word_final=True false final-devoicing distortion).
                                def _col_nat_score(cand_seg: str) -> float:
                                    tot_lp = 0.0
                                    cnt_lp = 0
                                    for ch_i, obs_i in non_null_items:
                                        if (
                                            obs_i is None
                                            or obs_i in MORPHOLOGICAL_BOUNDARY_TOKENS
                                        ):
                                            continue
                                        row_i = norm_rows[ch_i]
                                        l_tok: str | None = None
                                        for k in range(col_idx - 1, -1, -1):
                                            tk = row_i[k]
                                            if (
                                                tk is not None
                                                and tk not in MORPHOLOGICAL_BOUNDARY_TOKENS
                                            ):
                                                l_tok = tk
                                                break
                                        r_tok: str | None = None
                                        for k in range(col_idx + 1, width):
                                            tk = row_i[k]
                                            if (
                                                tk is not None
                                                and tk not in MORPHOLOGICAL_BOUNDARY_TOKENS
                                            ):
                                                r_tok = tk
                                                break
                                        tot_lp += log_naturalness_prior(
                                            cand_seg,
                                            obs_i,
                                            left=l_tok,
                                            right=r_tok,
                                            word_initial=(l_tok is None),
                                            word_final=(r_tok is None),
                                        )
                                        cnt_lp += 1
                                    return tot_lp / float(cnt_lp) if cnt_lp else 0.0

                                if _col_nat_score(maj_seg) >= _col_nat_score(w_seg):
                                    override_seg = maj_seg

            if override_seg is not None:
                witness_innovation_override_count += 1
                ranked_segs = list(
                    dict.fromkeys([override_seg, w_seg, *norm_present_reflexes])
                )
            else:
                ranked_segs = list(dict.fromkeys([w_seg, *norm_present_reflexes]))
            top_seg_diag = ranked_segs[0] if ranked_segs else None
            if out_diagnostics is not None and top_seg_diag is not None:
                if any(m in top_seg_diag for m in STRESS_MARKS):
                    leaked_stress += 1
                if "ː" in top_seg_diag:
                    leaked_length += 1
                if top_seg_diag in MORPHOLOGICAL_BOUNDARY_TOKENS:
                    leaked_boundary += 1
            opts = []
            for r_i, seg in enumerate(ranked_segs[:3]):
                penalty = 0.0 if r_i == 0 else -0.45 * r_i
                opts.append((() if seg is None else (seg,), math.log(0.25) + penalty))
            step_options.append(opts)
        col_idx += 1

    paths: list[tuple[tuple[str, ...], float]] = [((), 0.0)]
    for opts in step_options:
        next_paths: dict[tuple[str, ...], float] = {}
        for prefix, sc in paths:
            for toks, log_m in opts:
                nxt = _append_boundary_safe(prefix, toks) if toks else prefix
                cand_sc = sc + log_m
                prev_sc = next_paths.get(nxt)
                if prev_sc is None:
                    next_paths[nxt] = cand_sc
                else:
                    hi = max(prev_sc, cand_sc)
                    next_paths[nxt] = hi + math.log(math.exp(prev_sc - hi) + math.exp(cand_sc - hi))
        paths = sorted(next_paths.items(), key=lambda kv: (-kv[1], kv[0]))[:32]

    # Strip any pending trailing boundary tokens post-DP and merge colliding paths
    # via exact log-sum-exp before tie-breaking and adaptive beam retention.
    merged_paths: dict[tuple[str, ...], float] = {}
    for segs, sc in paths:
        clean_segs = sanitize_assembled_boundaries(segs)
        prev_sc = merged_paths.get(clean_segs)
        if prev_sc is None:
            merged_paths[clean_segs] = sc
        else:
            hi = max(prev_sc, sc)
            merged_paths[clean_segs] = hi + math.log(
                math.exp(prev_sc - hi) + math.exp(sc - hi)
            )
    paths = sorted(merged_paths.items(), key=lambda kv: (-kv[1], kv[0]))

    non_empty = [(segs, sc) for segs, sc in paths if segs]
    if not non_empty:
        fallback = sanitize_assembled_boundaries(
            tuple(t for t in by_v[ordered_children[eff_witness_idx]] if t is not None)
        )
        if not fallback:
            fallback = next(
                (
                    clean_df
                    for df in daughter_forms
                    if (clean_df := sanitize_assembled_boundaries(df))
                ),
                (),
            )
        if not fallback:
            fallback = tuple(t for t in by_v[ordered_children[eff_witness_idx]] if t is not None)
            if not fallback:
                fallback = next((df for df in daughter_forms if df), ())
        if not allow_auto_stress:
            fallback = strip_stress_from_segments(fallback) or fallback
        fallback = (
            sanitize_assembled_boundaries(fallback)
            or tuple(t for t in fallback if t not in MORPHOLOGICAL_BOUNDARY_TOKENS)
            or fallback
        )
        non_empty = [(fallback, -2.0)]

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

    bucketed = [((segs, ""), sc) for segs, sc in non_empty]
    retained = adaptive_policy.select(bucketed)
    max_sc = max(sc for _, sc in retained)
    lse = max_sc + math.log(sum(math.exp(sc - max_sc) for _, sc in retained))
    normalized = [
        (key[0], round(math.exp(min(0.0, sc - lse)), 6))
        for key, sc in retained
    ]
    if out_diagnostics is not None:
        out_diagnostics["effective_witness_child_id"] = eff_witness_ch
        out_diagnostics["unaccounted_reflexes"] = unacc_reflexes_list
        out_diagnostics["leaked_stress_count"] = leaked_stress
        out_diagnostics["leaked_length_count"] = leaked_length
        out_diagnostics["leaked_boundary_count"] = leaked_boundary
        out_diagnostics["witness_innovation_override_count"] = (
            witness_innovation_override_count
        )
    return normalized[0][0], normalized, concept_unacc, width


def _project_claims_to_subset(
    child_ids: tuple[str, ...],
    sub_children: tuple[str, ...],
    claim_by_reflexes: Mapping[tuple[str | None, ...], WorkspaceSharedClaimSpec],
) -> dict[tuple[str | None, ...], WorkspaceSharedClaimSpec]:
    """Project full-node claims onto ``sub_children`` when every matching claim agrees."""
    sub_indices = tuple(child_ids.index(ch) for ch in sub_children)
    grouped: dict[tuple[str | None, ...], list[WorkspaceSharedClaimSpec]] = defaultdict(list)
    for full_ref, spec in claim_by_reflexes.items():
        if len(full_ref) != len(child_ids):
            continue
        proj = tuple(full_ref[idx] for idx in sub_indices)
        grouped[proj].append(spec)
    projected: dict[tuple[str | None, ...], WorkspaceSharedClaimSpec] = {}
    for proj_ref, specs in grouped.items():
        proto_vals = {s.proto_segment for s in specs}
        if len(proto_vals) == 1:
            projected[proj_ref] = max(specs, key=lambda s: s.confidence)
    return projected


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
    resolved_by_child: Mapping[str, Mapping[str, Sequence[ResolvedNodeForm]]] | None = None,
    aligner_kind: Literal["feature_msa", "syllable_tier"] = "feature_msa",
    assembly_meta: dict[str, Any] | None = None,
) -> tuple[
    dict[str, tuple[str, ...]],
    dict[str, list[tuple[tuple[str, ...], float]]],
    dict[str, int],
    float,
    list[str],
    dict[str, str],
]:
    """Deterministically assemble proto-forms, adaptive top-K beam, advisories, and cluster provenance."""
    snap_cur = workspace.current_snapshot
    supports_stress = node_supports_proto_stress(workspace, node_id)
    witness_idx = (
        child_ids.index(residue_witness_child_id)
        if residue_witness_child_id in child_ids
        else 0
    )
    default_witness_ch = child_ids[witness_idx] if child_ids else ""
    any_claim_has_explicit_stress = any(
        has_stress_mark(spec.proto_segment)
        for spec in claims_by_pattern.values()
        if spec.proto_segment
    )
    default_witness_has_stress = bool(
        default_witness_ch and taxon_has_explicit_stress(workspace, default_witness_ch)
    )
    effective_auto_stress = supports_stress and (
        default_witness_has_stress or any_claim_has_explicit_stress
    )
    inv = build_correspondence_sets(aln_map, node_ids=child_ids)
    pat_sets = inv.recurrence_patterns if inv.recurrence_patterns else inv.sets
    claim_by_reflexes: dict[tuple[str | None, ...], WorkspaceSharedClaimSpec] = {}
    pat_id_by_reflexes: dict[tuple[str | None, ...], str] = {}
    for cset in pat_sets:
        pat_id_by_reflexes[cset.segments] = cset.set_id
        if cset.set_id in claims_by_pattern:
            claim_by_reflexes[cset.segments] = claims_by_pattern[cset.set_id]

    projected_claims_cache: dict[
        tuple[str, ...],
        tuple[
            dict[tuple[str | None, ...], WorkspaceSharedClaimSpec],
            dict[tuple[str | None, ...], WorkspaceSharedClaimSpec],
        ],
    ] = {}

    def _get_projected_claims(
        pres_children: tuple[str, ...],
    ) -> tuple[
        dict[tuple[str | None, ...], WorkspaceSharedClaimSpec],
        dict[tuple[str | None, ...], WorkspaceSharedClaimSpec],
    ]:
        cached = projected_claims_cache.get(pres_children)
        if cached is not None:
            return cached
        raw_proj = _project_claims_to_subset(child_ids, pres_children, claim_by_reflexes)
        norm_proj: dict[tuple[str | None, ...], WorkspaceSharedClaimSpec] = {}
        if not effective_auto_stress and raw_proj:
            grouped_norm: dict[
                tuple[str | None, ...], list[WorkspaceSharedClaimSpec]
            ] = defaultdict(list)
            for pref, spec in raw_proj.items():
                nref = tuple(
                    None if s is None else (strip_stress_marks(s) or None)
                    for s in pref
                )
                grouped_norm[nref].append(spec)
            for nref, specs in grouped_norm.items():
                if len({s.proto_segment for s in specs}) == 1:
                    norm_proj[nref] = max(specs, key=lambda s: s.confidence)
        result = (raw_proj, norm_proj)
        projected_claims_cache[pres_children] = result
        return result

    # Lazily cached child conservatism ranking & outgoing branch-rule engine for outlier guard.
    cons_rank_by_child: dict[str, tuple[int, int, float, int]] | None = None
    guard_engine_loaded = False
    guard_engine: ForwardRuleEngine | None = None
    guard_compiled_by_edge: dict[str, tuple[Any, ...]] = {}

    def _get_conservatism_rank() -> dict[str, tuple[int, int, float, int]]:
        nonlocal cons_rank_by_child
        if cons_rank_by_child is not None:
            return cons_rank_by_child
        if resolved_by_child is not None:
            forms_for_cons = {
                ch: [
                    f.segments
                    for flist in resolved_by_child.get(ch, {}).values()
                    for f in flist
                ]
                for ch in child_ids
            }
            concept_forms_for_cons: dict[str, dict[str, tuple[str, ...]]] = {
                ch: {
                    concept: flist[0].segments
                    for concept, flist in resolved_by_child.get(ch, {}).items()
                    if flist
                }
                for ch in child_ids
            }
        else:
            forms_by_ch: dict[str, list[tuple[str, ...]]] = {ch: [] for ch in child_ids}
            concept_forms_for_cons = {ch: {} for ch in child_ids}
            for a_item in aln_map.alignments:
                for m in a_item.members:
                    if not m.is_anchor and m.variety_id in forms_by_ch and not m.form_id.startswith("missing:"):
                        toks = tuple(t for t in m.aligned_segments if t is not None)
                        if toks:
                            forms_by_ch[m.variety_id].append(toks)
                            concept_forms_for_cons[m.variety_id].setdefault(
                                a_item.concept_id, toks
                            )
            forms_for_cons = forms_by_ch
        corresp_tuples = [
            cset.segments for cset in pat_sets for _ in range(max(1, cset.support))
        ]
        cons_reports = compute_child_conservatism_reports(
            forms_for_cons,
            correspondence_tuples=corresp_tuples,
            taxon_order=child_ids,
            concept_forms_by_taxon=concept_forms_for_cons,
        )
        cons_rank_by_child = {
            rep.taxon_id: (
                len(rep.erosion_flags),
                0 if rep.recommended_witness else 1,
                -round(rep.conservatism_score, 6),
                child_ids.index(rep.taxon_id),
            )
            for rep in cons_reports
        }
        return cons_rank_by_child

    def _get_guard_engine() -> tuple[ForwardRuleEngine | None, dict[str, tuple[Any, ...]]]:
        nonlocal guard_engine_loaded, guard_engine, guard_compiled_by_edge
        if not guard_engine_loaded:
            guard_engine_loaded = True
            snap_now = workspace.current_snapshot
            if any(snap_now.branch_rules.get(f"{node_id}->{ch}") for ch in child_ids):
                guard_engine, guard_compiled_by_edge = _compile_workspace_forward_engine(
                    workspace
                )
        return guard_engine, guard_compiled_by_edge

    def _is_rule_explained_witness(
        ex_ch: str,
        ex_phon: tuple[str, ...],
        base_forms: Sequence[tuple[str, ...]],
        concept_id: str,
    ) -> bool:
        g_eng, g_comp = _get_guard_engine()
        edge_key = f"{node_id}->{ex_ch}"
        if g_eng is None or not g_comp.get(edge_key) or not ex_phon:
            return False
        for base in base_forms:
            if not base:
                continue
            pred_ex = _phonetic_tokens(
                _cascade_edge_path(g_eng, g_comp, (edge_key,), base, concept_id=concept_id)
            )
            if not pred_ex or pred_ex == base:
                continue
            ex_stress = taxon_has_explicit_stress(workspace, ex_ch)
            exact_ex, _ = segments_match_target(
                pred_ex, ex_phon, target_stress_transcribed=ex_stress
            )
            if exact_ex:
                return True
            pred_ned = stress_aware_feature_ned(
                pred_ex, ex_phon, target_stress_transcribed=ex_stress
            )
            raw_ned = stress_aware_feature_ned(
                base, ex_phon, target_stress_transcribed=ex_stress
            )
            if pred_ned <= 0.20 and pred_ned + 0.05 < raw_ned:
                return True
        return False

    def _enumerate_coherent_subsets(
        present: tuple[str, ...],
        ned_mat: Mapping[tuple[str, str], float],
    ) -> list[tuple[str, ...]]:
        """Enumerate coherent subsets (size 2..n-1) via complete/average-linkage + single-drop."""
        idx_pos = {ch: i for i, ch in enumerate(present)}
        found: set[tuple[str, ...]] = set()

        # 1. Single-drop subsets (size n - 1).
        for drop_ch in present:
            sub = tuple(ch for ch in present if ch != drop_ch)
            if len(sub) >= 2:
                found.add(sub)

        # 2. Agglomerative complete-linkage (max pairwise NED <= 0.35) & average-linkage (mean <= 0.35).
        for linkage in ("complete", "average"):
            clusters: list[list[str]] = [[ch] for ch in present]
            while len(clusters) > 1:
                best_pair: tuple[float, int, int] | None = None
                for i in range(len(clusters)):
                    for j in range(i + 1, len(clusters)):
                        cross = [
                            ned_mat[(a, b)]
                            for a in clusters[i]
                            for b in clusters[j]
                        ]
                        if linkage == "complete":
                            dist = max(cross)
                        else:
                            combined = clusters[i] + clusters[j]
                            all_pairs = [
                                ned_mat[(combined[x], combined[y])]
                                for x in range(len(combined))
                                for y in range(x + 1, len(combined))
                            ]
                            dist = sum(all_pairs) / float(len(all_pairs))
                        if dist <= 0.35 and (best_pair is None or dist < best_pair[0]):
                            best_pair = (dist, i, j)
                if best_pair is None:
                    break
                _, mi, mj = best_pair
                merged = sorted(clusters[mi] + clusters[mj], key=lambda c: idx_pos[c])
                if 2 <= len(merged) < len(present):
                    found.add(tuple(merged))
                clusters[mi] = merged
                clusters.pop(mj)

        return sorted(found, key=lambda s: (-len(s), s))

    # Precompute witness-innovation guard inputs across node_id alignments, shared_claims,
    # and committed outgoing branch rules (Packages 7b-i & 7b-ii).
    def _norm_tok(seg: str | None) -> str | None:
        if seg is None or effective_auto_stress:
            return seg
        cleaned = strip_stress_marks(seg)
        return cleaned if cleaned else None

    claimed_proto_with_peer_by_witness: dict[str, set[tuple[str, str]]] = {
        ch: set() for ch in child_ids
    }
    for full_ref, c_spec in claim_by_reflexes.items():
        if c_spec.proto_segment is None or len(full_ref) != len(child_ids):
            continue
        p_norm = _norm_tok(c_spec.proto_segment)
        if p_norm is None or p_norm in MORPHOLOGICAL_BOUNDARY_TOKENS:
            continue
        norm_full = tuple(_norm_tok(s) for s in full_ref)
        for w_i, w_ch in enumerate(child_ids):
            for j, peer_s in enumerate(norm_full):
                if j == w_i or peer_s is None or peer_s in MORPHOLOGICAL_BOUNDARY_TOKENS:
                    continue
                claimed_proto_with_peer_by_witness[w_ch].add((p_norm, peer_s))

    confirmed_witness_innovations_mut: dict[str, set[tuple[str, str]]] = {
        ch: set() for ch in child_ids
    }
    # (7b-i-a) Claim-backed witness innovations: >=1 claim with witness_reflex==w, >=2 peers==x,
    # proto_segment==x, and 0 claims with proto_segment==w when any peer has x.
    for full_ref, c_spec in claim_by_reflexes.items():
        if c_spec.proto_segment is None or len(full_ref) != len(child_ids):
            continue
        p_norm = _norm_tok(c_spec.proto_segment)
        if p_norm is None or p_norm in MORPHOLOGICAL_BOUNDARY_TOKENS:
            continue
        norm_full = tuple(_norm_tok(s) for s in full_ref)
        for w_i, w_ch in enumerate(child_ids):
            w_ref = norm_full[w_i]
            if (
                w_ref is None
                or w_ref == p_norm
                or w_ref in MORPHOLOGICAL_BOUNDARY_TOKENS
            ):
                continue
            peer_x_cnt = sum(
                1 for j, s in enumerate(norm_full) if j != w_i and s == p_norm
            )
            if (
                peer_x_cnt >= 2
                and (w_ref, p_norm) not in claimed_proto_with_peer_by_witness[w_ch]
            ):
                confirmed_witness_innovations_mut[w_ch].add((p_norm, w_ref))

    # (7b-i-b) Rule-backed witness innovations: branch_rules[node_id->w_ch] has 1-to-1 x -> w
    # while < 2 sibling edges have w -> x.
    if any(snap_cur.branch_rules.get(f"{node_id}->{ch}") for ch in child_ids):
        _, compiled_edge_rules = _get_guard_engine()
        sub_pairs_by_ch: dict[str, set[tuple[str, str]]] = {
            ch: set() for ch in child_ids
        }
        for ch in child_ids:
            for pr in compiled_edge_rules.get(f"{node_id}->{ch}", ()):
                for src_s, dst_s in _extract_rule_sub_pairs(pr):
                    ns = _norm_tok(src_s)
                    nd = _norm_tok(dst_s)
                    if (
                        ns is not None
                        and nd is not None
                        and ns != nd
                        and ns not in MORPHOLOGICAL_BOUNDARY_TOKENS
                        and nd not in MORPHOLOGICAL_BOUNDARY_TOKENS
                    ):
                        sub_pairs_by_ch[ch].add((ns, nd))
        for w_ch in child_ids:
            for x_s, w_s in sub_pairs_by_ch[w_ch]:
                rev_sib_cnt = sum(
                    1
                    for sib in child_ids
                    if sib != w_ch and (w_s, x_s) in sub_pairs_by_ch[sib]
                )
                if rev_sib_cnt < 2:
                    confirmed_witness_innovations_mut[w_ch].add((x_s, w_s))

    confirmed_witness_innovations: dict[str, frozenset[tuple[str, str]]] = {
        ch: frozenset(pairs) for ch, pairs in confirmed_witness_innovations_mut.items()
    }
    claimed_proto_with_peer_frozen: dict[str, frozenset[tuple[str, str]]] = {
        ch: frozenset(pairs)
        for ch, pairs in claimed_proto_with_peer_by_witness.items()
    }

    # Precompute lone-witness discrepancy recurrence counts across all alignments at node_id.
    lone_witness_cids: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for aln_scan in aln_map.alignments:
        cid_scan = aln_scan.concept_id
        m_scan = {m.variety_id: m for m in aln_scan.members if not m.is_anchor}
        if not all(ch in m_scan for ch in child_ids):
            continue
        pres_scan = tuple(
            ch
            for ch in child_ids
            if not m_scan[ch].form_id.startswith("missing:")
            and any(t is not None for t in m_scan[ch].aligned_segments)
        )
        if len(pres_scan) < 3:
            continue
        w_scan = len(m_scan[pres_scan[0]].aligned_segments)
        for c_i in range(w_scan):
            nn_scan = [
                (ch, ns)
                for ch in pres_scan
                if (ns := _norm_tok(m_scan[ch].aligned_segments[c_i])) is not None
            ]
            if len(nn_scan) < 3:
                continue
            seg_counts = Counter(seg for _, seg in nn_scan)
            if len(seg_counts) != 2:
                continue
            singles = [
                (ch, seg) for ch, seg in nn_scan if seg_counts[seg] == 1
            ]
            if len(singles) != 1:
                continue
            w_ch_s, w_seg_s = singles[0]
            maj_seg_s = next(s for s in seg_counts if s != w_seg_s)
            if (
                w_seg_s not in MORPHOLOGICAL_BOUNDARY_TOKENS
                and maj_seg_s not in MORPHOLOGICAL_BOUNDARY_TOKENS
            ):
                lone_witness_cids[(w_ch_s, w_seg_s, maj_seg_s)].add(cid_scan)

    lone_witness_pair_concepts: dict[tuple[str, str, str], int] = {
        key: len(cids) for key, cids in lone_witness_cids.items()
    }
    descendant_leaf_counts: dict[str, int] = {
        ch: max(1, len(workspace.descendant_leaves(ch))) for ch in child_ids
    }

    proto_by_concept: dict[str, tuple[str, ...]] = {}
    beam_by_concept: dict[str, list[tuple[tuple[str, ...], float]]] = {}
    unaccounted_by_concept: dict[str, int] = {}
    support_by_concept: dict[str, tuple[int, int]] = {}
    cols_by_concept: dict[str, tuple[int, int]] = {}
    median_len_by_concept: dict[str, float] = {}
    source_cluster_by_concept: dict[str, str] = {}
    source_kind_by_concept: dict[
        str,
        Literal[
            "aligned",
            "outgroup_single_child",
            "cross_subtree",
            "binary_root_etymon_tie_candidate",
            "override",
        ],
    ] = {}
    fallback_witness_by_concept: dict[str, str] = {}
    unacc_reflexes_by_concept: dict[str, list[tuple[str | None, ...]]] = {}
    leaked_by_concept: dict[str, tuple[int, int, int]] = {}
    witness_override_by_concept: dict[str, int] = {}
    guard_advisory_by_concept: dict[str, str] = {}
    assembly_advisories: list[str] = []

    form_to_cg: dict[str, str] = {
        fid: cg_id
        for cg_id, cg in sorted(snap_cur.cognate_clusters.items())
        for fid in cg.form_ids
    }

    def _pick_majority_cg(counts: Counter[str]) -> str | None:
        if not counts:
            return None
        return min(
            counts.items(),
            key=lambda kv: (
                -kv[1],
                -len(snap_cur.cognate_clusters[kv[0]].form_ids),
                kv[0],
            ),
        )[0]

    def _winning_component_cluster_id(
        aln_obj: Any,
        members_map: Mapping[str, Any],
        active_children: Sequence[str],
        concept_id: str,
    ) -> str | None:
        if not snap_cur.cognate_clusters:
            return None

        # 1. Direct mapping of the winning component's attesting children/members to snap.cognate_clusters.
        cg_counts: Counter[str] = Counter()
        for ch in active_children:
            m = members_map.get(ch)
            if m is None:
                continue
            cg_val: str | None = getattr(m, "cognate_set_id", None)
            if cg_val is None or cg_val not in snap_cur.cognate_clusters:
                cg_val = None
                raw_fid = str(getattr(m, "form_id", "")).split("@shift:", 1)[0]
                if raw_fid in form_to_cg:
                    cg_val = form_to_cg[raw_fid]
                else:
                    ch_node = snap_cur.nodes.get(ch)
                    if ch_node is not None and not ch_node.is_leaf:
                        ch_proto = snap_cur.node_proto_lexicons.get(ch)
                        if ch_proto is not None:
                            prov = ch_proto.source_cluster_by_concept.get(concept_id)
                            if prov is not None and _cluster_has_descendant_member(
                                workspace, ch, prov
                            ):
                                cg_val = prov
                        if cg_val is None:
                            cg_val = _dominant_cluster_for_internal_child(
                                workspace, ch, concept_id
                            )
                    if cg_val is None and resolved_by_child is not None:
                        for rf in resolved_by_child.get(ch, {}).get(concept_id, ()):
                            if rf.form_id == raw_fid and rf.cognate_set_id in snap_cur.cognate_clusters:
                                cg_val = rf.cognate_set_id
                                break
            if cg_val is not None and cg_val in snap_cur.cognate_clusters:
                cg_counts[cg_val] += 1
        if cg_counts:
            return _pick_majority_cg(cg_counts)

        # 2. Check EvidenceColumn.etymon_id (and column PieceSource.cognate_set_id) on aln.evidence_columns.
        col_counts: Counter[str] = Counter()
        src_counts: Counter[str] = Counter()
        for col in getattr(aln_obj, "evidence_columns", ()) or ():
            col_etymon = getattr(col, "etymon_id", None)
            if col_etymon is not None and col_etymon in snap_cur.cognate_clusters:
                col_counts[str(col_etymon)] += 1
            for src in getattr(col, "sources", ()) or ():
                src_cg = getattr(src, "cognate_set_id", None)
                if src_cg is not None and src_cg in snap_cur.cognate_clusters:
                    src_counts[str(src_cg)] += 1
        if col_counts:
            return _pick_majority_cg(col_counts)
        if src_counts:
            return _pick_majority_cg(src_counts)

        # 3. Legacy/synthetic fallback for objects carrying a direct etymon_id attribute.
        etymon = getattr(aln_obj, "etymon_id", None)
        if etymon is not None and etymon in snap_cur.cognate_clusters:
            return str(etymon)
        return None

    # Lazily cached outgroup phonetic forms by concept (loaded ONLY when a non-Root clade
    # actually encounters a boundary-delimited '+'/'-' affix alignment).
    outgroup_forms_by_concept: dict[str, tuple[tuple[str, ...], ...]] | None = None

    def _get_outgroup_forms(concept_id: str) -> tuple[tuple[str, ...], ...]:
        nonlocal outgroup_forms_by_concept
        if node_id == "Root":
            return ()
        if outgroup_forms_by_concept is None:
            desc_leaves = workspace.descendant_leaves(node_id)
            og_leaves = sorted(set(workspace.taxa_by_id) - desc_leaves)
            grouped_og: dict[str, list[tuple[str, ...]]] = defaultdict(list)
            for og_lid in og_leaves:
                og_map, _ = resolve_leaf_active_forms(
                    workspace,
                    og_lid,
                    exclude_borrowed=True,
                    apply_morpheme_patterns=True,
                )
                for og_cid, og_flist in og_map.items():
                    for rf in og_flist:
                        if rf.concept_id == og_cid and rf.phonetic_segments:
                            grouped_og[og_cid].append(rf.phonetic_segments)
            outgroup_forms_by_concept = {
                k: tuple(v) for k, v in grouped_og.items()
            }
        return outgroup_forms_by_concept.get(concept_id, ())

    for aln in aln_map.alignments:
        cid = aln.concept_id
        members_by_v = {m.variety_id: m for m in aln.members if not m.is_anchor}
        by_v = {v: m.aligned_segments for v, m in members_by_v.items()}
        if not all(ch in by_v for ch in child_ids):
            continue

        present_children = tuple(
            ch
            for ch in child_ids
            if not members_by_v[ch].form_id.startswith("missing:")
            and any(t is not None for t in by_v[ch])
        )
        if not present_children:
            continue

        if cid in concept_overrides:
            override_segs = sanitize_assembled_boundaries(
                reattach_standalone_stress_tokens(concept_overrides[cid])
            )
            if not override_segs:
                raise ValueError(
                    f"concept_overrides[{cid!r}] must contain at least one non-boundary "
                    "segment after boundary sanitization."
                )
            proto_by_concept[cid] = override_segs
            beam_by_concept[cid] = [(override_segs, 1.0)]
            unaccounted_by_concept[cid] = 0
            cols_by_concept[cid] = (0, 0)
            support_by_concept[cid] = (len(present_children), 0)
            source_kind_by_concept[cid] = "override"
            fallback_witness_by_concept.pop(cid, None)
            unacc_reflexes_by_concept.pop(cid, None)
            leaked_by_concept.pop(cid, None)
            guard_advisory_by_concept.pop(cid, None)
            ovr_phon = _phonetic_tokens(override_segs)
            if ovr_phon:
                close_children = tuple(
                    ch
                    for ch in present_children
                    if (
                        (ch_phon := _phonetic_tokens(tuple(t for t in by_v[ch] if t is not None)))
                        and sequence_feature_ned(ovr_phon, ch_phon) <= 0.35
                    )
                )
                if close_children:
                    ovr_cg = _winning_component_cluster_id(
                        aln, members_by_v, close_children, cid
                    )
                    if ovr_cg is not None:
                        source_cluster_by_concept[cid] = ovr_cg
            continue

        has_boundary_tok = any(
            tok in MORPHOLOGICAL_BOUNDARY_TOKENS
            for ch in present_children
            for tok in by_v[ch]
            if tok is not None
        )
        og_forms_for_cid = _get_outgroup_forms(cid) if has_boundary_tok else ()

        cons_ranks_for_row = (
            _get_conservatism_rank()
            if default_witness_ch not in present_children
            else None
        )
        proj_raw, proj_norm = (
            _get_projected_claims(present_children)
            if len(present_children) < len(child_ids) and claim_by_reflexes
            else (None, None)
        )
        row_diag: dict[str, Any] = {}
        top1, normalized, concept_unacc, width = _assemble_aligned_rows(
            child_ids,
            present_children,
            by_v,
            claim_by_reflexes,
            residue_policy=residue_policy,
            witness_idx=witness_idx,
            tie_break_policy=tie_break_policy,
            adaptive_policy=adaptive_policy,
            allow_auto_stress=effective_auto_stress,
            outgroup_forms=og_forms_for_cid,
            conservatism_rank=cons_ranks_for_row,
            projected_claim_by_present_reflexes=proj_raw,
            projected_norm_claim_by_present_reflexes=proj_norm,
            confirmed_witness_innovations=confirmed_witness_innovations,
            claimed_proto_with_peer_by_witness=claimed_proto_with_peer_frozen,
            lone_witness_pair_concepts=lone_witness_pair_concepts,
            descendant_leaf_counts=descendant_leaf_counts,
            out_diagnostics=row_diag,
        )
        eff_witness_used = str(row_diag.get("effective_witness_child_id", default_witness_ch))
        row_unacc_reflexes: list[tuple[str | None, ...]] = list(
            row_diag.get("unaccounted_reflexes", ())
        )
        row_leaked = (
            int(row_diag.get("leaked_stress_count", 0)),
            int(row_diag.get("leaked_length_count", 0)),
            int(row_diag.get("leaked_boundary_count", 0)),
        )
        row_witness_overrides = int(
            row_diag.get("witness_innovation_override_count", 0)
        )

        # Generalized multi-outlier truncation guard: if >= 3 witnesses collapse to a severe stub
        # (or hit >= 65% unaccounted-column chaos from 1..n-2 divergent non-cognate outliers),
        # find the maximal coherent witness subset of size >= 2 (pairwise feature_ned <= 0.35),
        # skipping exclusion of any witness already explained within feature_ned <= 0.20 by active
        # node -> child branch rules (e.g. eroded short cognates like French /o/ < *akwa), and
        # choosing the highest-conservatism surviving witness when the default witness was excluded.
        phon_by_ch = {
            ch: _phonetic_tokens(tuple(t for t in by_v[ch] if t is not None))
            for ch in present_children
        }
        witness_lengths = [len(phon_by_ch[ch]) for ch in present_children if phon_by_ch[ch]]
        median_len = float(statistics.median(witness_lengths)) if witness_lengths else 0.0
        top1_phon_len = len(_phonetic_tokens(top1))
        severely_truncated = (
            len(present_children) >= 3
            and median_len >= 2.0
            and (
                (top1_phon_len <= 1 and median_len >= 3.0)
                or (top1_phon_len < 0.5 * median_len and concept_unacc >= 3)
            )
        )
        high_unacc_outlier_chaos = (
            len(present_children) >= 3
            and median_len >= 2.0
            and width > 0
            and concept_unacc >= 3
            and (concept_unacc / float(width)) >= 0.65
        )
        effective_median_len = median_len
        winning_children = present_children
        pending_guard_advisory: str | None = None
        if severely_truncated or high_unacc_outlier_chaos:
            ned_mat: dict[tuple[str, str], float] = {}
            for i, a in enumerate(present_children):
                ned_mat[(a, a)] = 0.0
                for b in present_children[i + 1 :]:
                    d_ab = sequence_feature_ned(phon_by_ch[a], phon_by_ch[b])
                    ned_mat[(a, b)] = d_ab
                    ned_mat[(b, a)] = d_ab

            cons_ranks = _get_conservatism_rank()
            cand_subsets = _enumerate_coherent_subsets(present_children, ned_mat)
            evaluated_effective_subs: set[tuple[str, ...]] = set()
            best_sub: tuple[
                tuple[Any, ...],
                tuple[str, ...],
                dict[str, float],
                tuple[str, ...],
                list[tuple[tuple[str, ...], float]],
                int,
                int,
                float,
                str,
                list[tuple[str | None, ...]],
                tuple[int, int, int],
                int,
            ] | None = None

            for raw_sub in cand_subsets:
                raw_pair_neds = [
                    ned_mat[(raw_sub[i], raw_sub[j])]
                    for i in range(len(raw_sub))
                    for j in range(i + 1, len(raw_sub))
                ]
                mean_raw_sub_ned = sum(raw_pair_neds) / float(len(raw_pair_neds))
                if mean_raw_sub_ned > 0.35:
                    continue

                raw_sub_set = set(raw_sub)
                raw_base_forms = [phon_by_ch[s] for s in raw_sub if phon_by_ch[s]]

                # Protect any witness already explained by node -> child branch rules OR
                # sharing a clear cognate stem (bidirectional prefix/suffix containment or
                # consonant-skeleton match against >= 50% of core peers, e.g. affix/syncope
                # asymmetry such as ceb/cebij, ɲawik/ɲawiɟegub, ikuptʃe/ikup, tinkap/tinegap).
                def _is_cognate_stem_or_skeleton_match(
                    ex_raw_phon: tuple[str, ...],
                    core_forms: Sequence[tuple[str, ...]],
                ) -> bool:
                    ex_clean = strip_stress_from_segments(ex_raw_phon)
                    if len(ex_clean) < 2 or not core_forms:
                        return False
                    ex_c = tuple(t for t in ex_clean if is_consonant_segment(t))
                    hits = 0
                    for s_raw in core_forms:
                        s_clean = strip_stress_from_segments(s_raw)
                        if len(s_clean) < 2:
                            continue
                        matched = False
                        # (i) Bidirectional prefix/suffix stem containment WITH consonant-skeleton verification
                        shorter, longer = (
                            (ex_clean, s_clean)
                            if len(ex_clean) <= len(s_clean)
                            else (s_clean, ex_clean)
                        )
                        if len(shorter) >= 3 and len(longer) > len(shorter):
                            k_len = len(shorter)
                            c_sh_toks = tuple(t for t in shorter if is_consonant_segment(t))
                            for win in (longer[:k_len], longer[-k_len:]):
                                if sequence_feature_ned(shorter, win) <= 0.15:
                                    c_win_toks = tuple(t for t in win if is_consonant_segment(t))
                                    if (
                                        len(c_sh_toks) >= 2
                                        and len(c_win_toks) >= 2
                                        and sequence_feature_ned(c_sh_toks, c_win_toks) <= 0.10
                                    ):
                                        matched = True
                                        break
                        # (ii) Consonant-skeleton match (full or >=3-C prefix containment)
                        if not matched and len(ex_c) >= 2:
                            s_c = tuple(t for t in s_clean if is_consonant_segment(t))
                            if len(s_c) >= 2:
                                if sequence_feature_ned(ex_c, s_c) <= 0.25:
                                    matched = True
                                elif min(len(ex_c), len(s_c)) >= 3 and len(ex_c) != len(s_c):
                                    c_sh, c_lg = (
                                        (ex_c, s_c) if len(ex_c) < len(s_c) else (s_c, ex_c)
                                    )
                                    if sequence_feature_ned(c_sh, c_lg[: len(c_sh)]) <= 0.15:
                                        matched = True
                        if matched:
                            hits += 1
                    return hits * 2 >= len(core_forms)

                kept_rule_explained: set[str] = set()
                for ex_ch in present_children:
                    if ex_ch in raw_sub_set:
                        continue
                    if _is_rule_explained_witness(ex_ch, phon_by_ch[ex_ch], raw_base_forms, cid):
                        kept_rule_explained.add(ex_ch)
                    elif not severely_truncated and _is_cognate_stem_or_skeleton_match(
                        phon_by_ch[ex_ch], raw_base_forms
                    ):
                        kept_rule_explained.add(ex_ch)

                sub_children = tuple(
                    ch for ch in present_children if ch in raw_sub_set or ch in kept_rule_explained
                )
                excluded = tuple(ch for ch in present_children if ch not in sub_children)
                if not excluded or sub_children in evaluated_effective_subs:
                    continue
                evaluated_effective_subs.add(sub_children)

                # Every excluded witness must be genuinely divergent from the coherent core.
                drop_ned_by_ch: dict[str, float] = {}
                all_excluded_divergent = True
                for ex_ch in excluded:
                    ex_neds = [ned_mat[(ex_ch, s)] for s in raw_sub]
                    ex_mean_ned = sum(ex_neds) / float(len(ex_neds))
                    if ex_mean_ned <= mean_raw_sub_ned + 0.15:
                        all_excluded_divergent = False
                        break
                    if not severely_truncated and ex_mean_ned < 0.35:
                        all_excluded_divergent = False
                        break
                    drop_ned_by_ch[ex_ch] = ex_mean_ned
                if not all_excluded_divergent:
                    continue

                sub_seqs = [
                    tuple(t for t in by_v[ch] if t is not None) for ch in sub_children
                ]
                if aligner_kind == "syllable_tier":
                    sub_aligned_rows, _roles, _sc = align_sequences_syllable_tier(sub_seqs)
                else:
                    sub_aligned_rows, _sc = align_sequences_feature_msa(sub_seqs)
                sub_by_v = {
                    ch: tuple(row)
                    for ch, row in zip(sub_children, sub_aligned_rows, strict=True)
                }
                sub_claims = _project_claims_to_subset(
                    child_ids, sub_children, claim_by_reflexes
                )
                if residue_witness_child_id in sub_children:
                    sub_witness_idx = sub_children.index(residue_witness_child_id)
                else:
                    # Rank surviving coherent witnesses by conservatism score instead of index 0!
                    best_surviving_w = min(
                        sub_children,
                        key=lambda ch: cons_ranks.get(ch, (1, 99, 0.0, child_ids.index(ch))),
                    )
                    sub_witness_idx = sub_children.index(best_surviving_w)

                sub_diag: dict[str, Any] = {}
                sub_top1, sub_beam, sub_unacc, sub_width = _assemble_aligned_rows(
                    sub_children,
                    sub_children,
                    sub_by_v,
                    sub_claims,
                    residue_policy=residue_policy,
                    witness_idx=sub_witness_idx,
                    tie_break_policy=tie_break_policy,
                    adaptive_policy=adaptive_policy,
                    allow_auto_stress=effective_auto_stress,
                    outgroup_forms=og_forms_for_cid,
                    conservatism_rank=cons_ranks,
                    confirmed_witness_innovations=confirmed_witness_innovations,
                    claimed_proto_with_peer_by_witness=claimed_proto_with_peer_frozen,
                    lone_witness_pair_concepts=lone_witness_pair_concepts,
                    descendant_leaf_counts=descendant_leaf_counts,
                    out_diagnostics=sub_diag,
                )
                sub_lengths = [len(phon_by_ch[ch]) for ch in sub_children if phon_by_ch[ch]]
                sub_median_len = float(statistics.median(sub_lengths)) if sub_lengths else 0.0
                sub_top1_len = len(_phonetic_tokens(sub_top1))
                # If caller used residue_policy='drop' and unmodeled regular shifts among the
                # coherent majority still trimmed below 0.75 * median, fall back to retaining
                # from the most conservative surviving witness while keeping sub_unacc honest.
                if (
                    residue_policy == "drop"
                    and sub_top1_len < 0.75 * sub_median_len
                ):
                    sub_diag = {}
                    sub_top1, sub_beam, sub_unacc, sub_width = _assemble_aligned_rows(
                        sub_children,
                        sub_children,
                        sub_by_v,
                        sub_claims,
                        residue_policy="retain_from_witness",
                        witness_idx=sub_witness_idx,
                        tie_break_policy=tie_break_policy,
                        adaptive_policy=adaptive_policy,
                        allow_auto_stress=effective_auto_stress,
                        outgroup_forms=og_forms_for_cid,
                        conservatism_rank=cons_ranks,
                        confirmed_witness_innovations=confirmed_witness_innovations,
                        claimed_proto_with_peer_by_witness=claimed_proto_with_peer_frozen,
                        lone_witness_pair_concepts=lone_witness_pair_concepts,
                        descendant_leaf_counts=descendant_leaf_counts,
                        out_diagnostics=sub_diag,
                    )
                    sub_top1_len = len(_phonetic_tokens(sub_top1))

                # Also check rule-explained protection against the reconstructed proto-form sub_top1!
                if any(
                    _is_rule_explained_witness(ex_ch, phon_by_ch[ex_ch], (_phonetic_tokens(sub_top1),), cid)
                    for ex_ch in excluded
                ):
                    continue

                if sub_top1_len < 0.75 * sub_median_len:
                    continue
                if severely_truncated and sub_top1_len <= top1_phon_len:
                    continue
                if not severely_truncated and sub_unacc > concept_unacc - 2:
                    continue
                cand_key = (
                    -len(sub_children),
                    round(mean_raw_sub_ned, 6),
                    sub_unacc,
                    -sub_top1_len,
                    excluded,
                )
                if best_sub is None or cand_key < best_sub[0]:
                    sub_unacc_full: list[tuple[str | None, ...]] = []
                    for s_ref in sub_diag.get("unaccounted_reflexes", ()):
                        full_row = [None] * len(child_ids)
                        for s_ch, s_val in zip(sub_children, s_ref):
                            full_row[child_ids.index(s_ch)] = s_val
                        sub_unacc_full.append(tuple(full_row))
                    best_sub = (
                        cand_key,
                        excluded,
                        drop_ned_by_ch,
                        sub_top1,
                        sub_beam,
                        sub_unacc,
                        sub_width,
                        sub_median_len,
                        str(sub_diag.get("effective_witness_child_id", sub_children[sub_witness_idx])),
                        sub_unacc_full,
                        (
                            int(sub_diag.get("leaked_stress_count", 0)),
                            int(sub_diag.get("leaked_length_count", 0)),
                            int(sub_diag.get("leaked_boundary_count", 0)),
                        ),
                        int(sub_diag.get("witness_innovation_override_count", 0)),
                    )

            if best_sub is not None:
                (
                    _,
                    excluded,
                    drop_ned_by_ch,
                    sub_top1,
                    sub_beam,
                    sub_unacc,
                    sub_width,
                    sub_median_len,
                    sub_eff_witness,
                    sub_unacc_full,
                    sub_leaked,
                    sub_witness_overrides,
                ) = best_sub
                winning_children = tuple(ch for ch in present_children if ch not in excluded)
                orig_top1_txt = "".join(top1)
                sub_top1_txt = "".join(sub_top1)
                orig_unacc = concept_unacc
                orig_width = width
                top1 = sub_top1
                normalized = sub_beam
                concept_unacc = sub_unacc
                width = sub_width
                effective_median_len = sub_median_len
                eff_witness_used = sub_eff_witness
                row_unacc_reflexes = sub_unacc_full
                row_leaked = sub_leaked
                row_witness_overrides = sub_witness_overrides

                # Stage advisory per cid (emitted ONLY for winning component); distinguish
                # stub_truncation_guard vs outlier_chaos_guard and suppress no-op orig == sub
                # (except under residue_policy='drop' total-column-drop fallback where orig_unacc == orig_width)!
                empty_drop_fallback = (
                    residue_policy == "drop" and orig_width > 0 and orig_unacc >= orig_width
                )
                if orig_top1_txt != sub_top1_txt or empty_drop_fallback:
                    guard_tag = (
                        "stub_truncation_guard"
                        if severely_truncated
                        else "outlier_chaos_guard"
                    )
                    reason_phrase = (
                        f"to prevent stub truncation ({orig_top1_txt!r} -> {sub_top1_txt!r})"
                        if severely_truncated
                        else (
                            f"due to high unaccounted outlier divergence "
                            f"({orig_top1_txt!r} -> {sub_top1_txt!r}, unaccounted {orig_unacc} -> {sub_unacc})"
                        )
                    )
                    if len(excluded) == 1:
                        drop_ch = excluded[0]
                        pending_guard_advisory = (
                            f"outlier_truncation_guard [{guard_tag}] ({cid}): excluded divergent witness {drop_ch!r} "
                            f"('{''.join(phon_by_ch[drop_ch])}', mean_NED={drop_ned_by_ch[drop_ch]:.2f}) "
                            f"{reason_phrase}; consider "
                            f"edit_cognate_clusters(concept_id={cid!r}, action='eject_false_cognate', ...) "
                            "if this form is permanently non-cognate."
                        )
                    else:
                        ex_desc = ", ".join(
                            f"{ch!r} ('{''.join(phon_by_ch[ch])}', mean_NED={drop_ned_by_ch[ch]:.2f})"
                            for ch in excluded
                        )
                        pending_guard_advisory = (
                            f"outlier_truncation_guard [{guard_tag}] ({cid}): excluded {len(excluded)} divergent witnesses "
                            f"[{ex_desc}] {reason_phrase}; "
                            f"consider edit_cognate_clusters(concept_id={cid!r}, action='eject_false_cognate', ...) "
                            "if these forms are permanently non-cognate."
                        )

        # If multiple cognate components exist for the same concept_id, prefer higher child support.
        cand_support = (len(present_children), -concept_unacc)
        if cid in support_by_concept and cand_support <= support_by_concept[cid]:
            continue
        proto_by_concept[cid] = top1
        beam_by_concept[cid] = normalized
        unaccounted_by_concept[cid] = concept_unacc
        cols_by_concept[cid] = (width, concept_unacc)
        support_by_concept[cid] = cand_support
        median_len_by_concept[cid] = effective_median_len
        source_kind_by_concept[cid] = "aligned"
        unacc_reflexes_by_concept[cid] = row_unacc_reflexes
        leaked_by_concept[cid] = row_leaked
        witness_override_by_concept[cid] = row_witness_overrides
        if eff_witness_used and eff_witness_used != default_witness_ch:
            fallback_witness_by_concept[cid] = eff_witness_used
        else:
            fallback_witness_by_concept.pop(cid, None)
        if pending_guard_advisory is not None:
            guard_advisory_by_concept[cid] = pending_guard_advisory
        else:
            guard_advisory_by_concept.pop(cid, None)
        win_cg = _winning_component_cluster_id(aln, members_by_v, winning_children, cid)
        if win_cg is not None:
            source_cluster_by_concept[cid] = win_cg
        else:
            source_cluster_by_concept.pop(cid, None)

    for g_cid in sorted(guard_advisory_by_concept):
        assembly_advisories.append(guard_advisory_by_concept[g_cid])

    # Dollo / outgroup-corroborated single-child recovery for non-Root clades (Fix B1).
    if node_id != "Root":
        eff_resolved = resolved_by_child
        if eff_resolved is None:
            _, _, eff_resolved = _resolve_child_lexicons_for_node(workspace, node_id)
        already = set(proto_by_concept.keys()) | set(concept_overrides.keys())
        og_recovered = _collect_outgroup_corroborated_single_child_concepts(
            workspace,
            node_id,
            child_ids,
            eff_resolved,
            already_present_concepts=already,
            residue_witness_child_id=residue_witness_child_id,
            allow_auto_stress=effective_auto_stress,
        )
        for cid, (rec_proto, rec_beam, _chosen_ch, rec_cg_id) in sorted(og_recovered.items()):
            proto_by_concept[cid] = rec_proto
            beam_by_concept[cid] = rec_beam
            unaccounted_by_concept[cid] = 0
            source_kind_by_concept[cid] = "outgroup_single_child"
            if rec_cg_id is not None and rec_cg_id in snap_cur.cognate_clusters:
                source_cluster_by_concept[cid] = rec_cg_id

    # Cross-subtree >=2-branch descendant-cluster retention recovery (incl. Root),
    # single-lexeme family-wide Root recovery (Item 6.2), and binary Root tie candidates.
    already_after_og = set(proto_by_concept.keys()) | set(concept_overrides.keys())
    cross_source_kinds: dict[str, str] = {}
    cross_recovered = _recover_cross_subtree_and_singleton_root_concepts(
        workspace,
        node_id,
        child_ids,
        already_present_concepts=already_after_og,
        conservatism_rank=_get_conservatism_rank(),
        allow_auto_stress=effective_auto_stress,
        source_kind_out=cross_source_kinds,
    )
    binary_root_tie_cids: list[str] = []
    for cid, (rec_proto, rec_beam, rec_cg_id) in sorted(cross_recovered.items()):
        proto_by_concept[cid] = rec_proto
        beam_by_concept[cid] = rec_beam
        unaccounted_by_concept[cid] = 0
        sk = cross_source_kinds.get(cid, "cross_subtree")
        if sk == "binary_root_etymon_tie_candidate":
            source_kind_by_concept[cid] = "binary_root_etymon_tie_candidate"
            binary_root_tie_cids.append(cid)
        else:
            source_kind_by_concept[cid] = "cross_subtree"
        if rec_cg_id is not None and rec_cg_id in snap_cur.cognate_clusters:
            source_cluster_by_concept[cid] = rec_cg_id

    if binary_root_tie_cids:
        assembly_advisories.append(
            f"binary_root_etymon_tie_candidates ({node_id}): {len(binary_root_tie_cids)} concept(s) "
            f"{binary_root_tie_cids[:8]} had competing non-borrowed etymons across the 2 root "
            "branches; top-1 was ranked by committed/multi-leaf support and conservatism with "
            "both branch pre-images retained in beam_by_concept — inspect or record via "
            "declare_ambiguity / concept_overrides if an alternative etymon is preferred."
        )

    # Honor explicit concept_overrides even for concepts without a multi-witness alignment at node_id.
    for cid, raw_override in sorted(concept_overrides.items()):
        if cid in proto_by_concept:
            continue
        override_segs = sanitize_assembled_boundaries(
            reattach_standalone_stress_tokens(raw_override)
        )
        if not override_segs:
            raise ValueError(
                f"concept_overrides[{cid!r}] must contain at least one non-boundary "
                "segment after boundary sanitization."
            )
        proto_by_concept[cid] = override_segs
        beam_by_concept[cid] = [(override_segs, 1.0)]
        unaccounted_by_concept[cid] = 0
        source_kind_by_concept[cid] = "override"

    total_cols = sum(w for w, _u in cols_by_concept.values())
    total_unaccounted = sum(u for _w, u in cols_by_concept.values())
    unacc_rate = round(total_unaccounted / float(max(1, total_cols)), 6)

    top_unacc_lines: list[str] = []
    if unacc_rate > HIGH_UNACCOUNTED_COLUMN_RATE_ADVISORY_THRESHOLD:
        unacc_pat_counts: Counter[tuple[str | None, ...]] = Counter()
        for ref_list in unacc_reflexes_by_concept.values():
            unacc_pat_counts.update(ref_list)
        total_leaked_stress = sum(v[0] for v in leaked_by_concept.values())
        total_leaked_length = sum(v[1] for v in leaked_by_concept.values())
        total_leaked_boundary = sum(v[2] for v in leaked_by_concept.values())
        ranked_unacc = sorted(
            unacc_pat_counts.items(),
            key=lambda kv: (-kv[1], pat_id_by_reflexes.get(kv[0], "ZZZ"), str(kv[0])),
        )
        for ref_tup, cnt in ranked_unacc[:8]:
            pid_lbl = pat_id_by_reflexes.get(ref_tup)
            share = cnt / float(max(1, total_unaccounted))
            prefix = f"{pid_lbl} " if pid_lbl else ""
            top_unacc_lines.append(
                f"{prefix}{list(ref_tup)}: {cnt} cols ({share:.1%} of unaccounted)"
            )
        leak_parts: list[str] = []
        if total_leaked_stress:
            leak_parts.append(f"stress={total_leaked_stress}")
        if total_leaked_length:
            leak_parts.append(f"length={total_leaked_length}")
        if total_leaked_boundary:
            leak_parts.append(f"boundary={total_leaked_boundary}")
        leak_suffix = (
            f" Witness-copied residue diacritics: {', '.join(leak_parts)}."
            if leak_parts
            else ""
        )
        assembly_advisories.append(
            f"high_unaccounted_column_rate ({node_id}): unaccounted_column_rate={unacc_rate:.1%} "
            f"(> {HIGH_UNACCOUNTED_COLUMN_RATE_ADVISORY_THRESHOLD:.0%}) — check survey_node_dossier "
            "for unmodeled vowel/segment correspondences or [segment, None] deletion patterns to "
            "commit in shared_claims, or verify residue_witness_child_id / non-cognate outliers."
            + leak_suffix
        )
    remaining_stubs = sorted(
        cid
        for cid, segs in proto_by_concept.items()
        if cid not in concept_overrides
        and median_len_by_concept.get(cid, 0.0) >= 3.0
        and len(_phonetic_tokens(segs)) <= 1
    )
    if remaining_stubs:
        assembly_advisories.append(
            f"stub_truncation_warning ({node_id}): {len(remaining_stubs)} concept(s) "
            f"{remaining_stubs[:8]} collapsed to <= 1 segment against >= 3-segment witnesses — "
            "inspect alignments via get_alignments, check residue_policy / "
            "residue_witness_child_id / [segment, None] claims, or eject non-cognate outliers."
        )

    if assembly_meta is not None:
        assembly_meta["source_kind_by_concept"] = source_kind_by_concept
        assembly_meta["fallback_witness_concept_counts"] = dict(
            sorted(Counter(fallback_witness_by_concept.values()).items())
        )
        assembly_meta["top_unaccounted_patterns"] = tuple(top_unacc_lines)
        assembly_meta["witness_innovation_override_count"] = sum(
            witness_override_by_concept.values()
        )

    return (
        proto_by_concept,
        beam_by_concept,
        unaccounted_by_concept,
        unacc_rate,
        assembly_advisories,
        source_cluster_by_concept,
    )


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
            _, _, rebind_resolved = _resolve_child_lexicons_for_node(workspace, node_id)
            res_witness = hyp.get("residue_witness_child_id")
            if res_witness not in child_ids:
                res_witness = _select_default_residue_witness(
                    child_ids, rebind_resolved, pat_sets_new
                )
                hyp["residue_witness_child_id"] = res_witness
            hyp_aligner_kind: Literal["feature_msa", "syllable_tier"] = (
                "syllable_tier" if hyp.get("aligner_kind") == "syllable_tier" else "feature_msa"
            )
            (
                proto_by_c,
                beam_by_c,
                _,
                unacc_rate,
                _,
                rebound_source_clusters,
            ) = _assemble_node_proto_candidates(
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
                resolved_by_child=rebind_resolved,
                aligner_kind=hyp_aligner_kind,
            )
            # NEVER overwrite hyp["displayed_proto_forms_by_concept"] — it remains the immutable
            # snapshot of what was displayed to the agent when this h* was created!
            hyp["proto_forms_by_concept"] = dict(proto_by_c)
            hyp["source_cluster_by_concept"] = dict(rebound_source_clusters)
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
    concept_forms_for_cons = {
        cid: {
            concept: flist[0].segments
            for concept, flist in resolved_by_child.get(cid, {}).items()
            if flist
        }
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
        concept_forms_by_taxon=concept_forms_for_cons,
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

    # Load and validate base_record BEFORE _build_node_units_v3_map so omitted
    # aligner_kind / tie_break_policy inherit seamlessly from base_record!
    base_record: dict[str, Any] | None = None
    effective_aligner_kind: Literal["feature_msa", "syllable_tier"] = args.aligner_kind
    effective_tie_break_policy: str = args.tie_break_policy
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
        if "aligner_kind" not in args.model_fields_set:
            base_ak = base_record.get("aligner_kind")
            if base_ak in ("feature_msa", "syllable_tier"):
                effective_aligner_kind = base_ak
        if "tie_break_policy" not in args.model_fields_set:
            base_tbp = base_record.get("tie_break_policy")
            if base_tbp in (FEATURE_NATURALNESS_TIE_BREAK_POLICY, "segment-lexicographic"):
                effective_tie_break_policy = base_tbp

    child_ids, aln_map, resolved_by_child, _ = _build_node_units_v3_map(
        workspace, args.node_id, aligner_kind=effective_aligner_kind
    )
    if base_record is not None:
        base_children = tuple(base_record.get("child_ids") or ())
        if base_children and base_children != tuple(child_ids):
            raise ToolInputError(
                f"base_hypothesis_id {args.base_hypothesis_id!r} for node {args.node_id!r} "
                f"is stale after topology change: built for children {list(base_children)}, "
                f"but current children are {list(child_ids)}.",
                code="hypothesis-stale",
                remediation=(
                    f"Run a fresh test_proto_assembly(node_id={args.node_id!r}) without "
                    "base_hypothesis_id against the updated topology."
                ),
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

    claims_map: dict[str, WorkspaceSharedClaimSpec] = {}
    concept_overrides: dict[str, tuple[str, ...]] = {}
    res_policy: Literal["retain_from_witness", "drop"] = "retain_from_witness"
    res_witness: str | None = (
        _select_default_residue_witness(child_ids, resolved_by_child, pat_sets_cur)
        if args.base_hypothesis_id is None and args.residue_witness_child_id is None
        else child_ids[0]
    )
    pruned_pattern_ids: list[str] = []
    pruned_local_set_ids: list[str] = []

    if base_record is not None:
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
                else:
                    pruned_pattern_ids.append(pid)
            elif pid in pat_reflexes_by_id or base_record.get("evidence_revision") == aln_map.evidence_revision:
                claims_map[pid] = sc_obj
            else:
                pruned_pattern_ids.append(pid)
        concept_overrides = {
            cid: clean_ovr
            for cid, segs in base_record["concept_overrides"].items()
            if (
                clean_ovr := sanitize_assembled_boundaries(
                    reattach_standalone_stress_tokens(segs)
                )
            )
        }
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
        if drop_pid in pruned_pattern_ids:
            pruned_pattern_ids = [p for p in pruned_pattern_ids if p != drop_pid]
    for drop_cid in args.drop_concept_overrides:
        concept_overrides.pop(drop_cid, None)
    for sc in args.shared_claims:
        claims_map[sc.pattern_id] = sc
    for pid in sorted(list(claims_map.keys())):
        if pid not in pat_reflexes_by_id:
            claims_map.pop(pid, None)
            if pid in local_set_ids_cur:
                pruned_local_set_ids.append(pid)
            else:
                pruned_pattern_ids.append(pid)
    for cid, segs in args.concept_overrides.items():
        clean_ovr = sanitize_assembled_boundaries(
            reattach_standalone_stress_tokens(segs)
        )
        if not clean_ovr:
            raise ValueError(
                f"concept_overrides[{cid!r}] must contain at least one non-boundary "
                "segment after boundary sanitization."
            )
        concept_overrides[cid] = clean_ovr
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
    assembly_meta: dict[str, Any] = {}
    (
        proto_by_concept,
        beam_by_concept,
        unacc_by_concept,
        unacc_rate,
        assembly_advisories,
        source_cluster_by_concept,
    ) = _assemble_node_proto_candidates(
        workspace,
        args.node_id,
        child_ids,
        aln_map,
        claims_map,
        concept_overrides=concept_overrides,
        residue_policy=res_policy,
        residue_witness_child_id=res_witness,
        tie_break_policy=effective_tie_break_policy,
        adaptive_policy=adaptive_policy,
        resolved_by_child=resolved_by_child,
        aligner_kind=effective_aligner_kind,
        assembly_meta=assembly_meta,
    )
    source_kind_by_concept: dict[
        str,
        Literal[
            "aligned",
            "outgroup_single_child",
            "cross_subtree",
            "binary_root_etymon_tie_candidate",
            "override",
        ],
    ] = assembly_meta.get("source_kind_by_concept", {})
    fallback_witness_concept_counts: dict[str, int] = assembly_meta.get(
        "fallback_witness_concept_counts", {}
    )
    top_unaccounted_patterns: tuple[str, ...] = assembly_meta.get(
        "top_unaccounted_patterns", ()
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
        "displayed_proto_forms_by_concept": dict(proto_by_concept),
        "source_cluster_by_concept": dict(source_cluster_by_concept),
        "source_kind_by_concept": dict(source_kind_by_concept),
        "beam_by_concept": dict(beam_by_concept),
        "unaccounted_column_rate": unacc_rate,
        "tie_break_policy": effective_tie_break_policy,
        "aligner_kind": effective_aligner_kind,
    }
    workspace._node_hypotheses[h_id] = hyp_record

    # Lightweight non-blocking R07 real_run_substance_v2 pre-commit advisories.
    from cognate_reconstruction.evaluation.substance_critic import (
        evaluate_node_substance_v2_advisories,
    )

    advisories: list[str] = []
    if pruned_local_set_ids:
        advisories.append(
            f"Pruned local unit-set ID(s) {sorted(dict.fromkeys(pruned_local_set_ids))} from shared_claims: "
            "test_proto_assembly shared_claims only apply to recurrence pattern IDs (P*); "
            "supply the matching P* pattern_id from survey_node_dossier/summarize_correspondences "
            "or use per-concept concept_overrides instead."
        )
    if pruned_pattern_ids:
        advisories.append(
            f"Pruned unmatched pattern_id(s) {sorted(dict.fromkeys(pruned_pattern_ids))} not present at "
            f"current evidence_revision={aln_map.evidence_revision}."
        )
    advisories.extend(assembly_advisories)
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
    legacy_rebound_baseline = False
    if base_record is not None:
        raw_displayed = base_record.get("displayed_proto_forms_by_concept")
        if raw_displayed:
            displayed_base: Mapping[str, tuple[str, ...]] = raw_displayed
        else:
            displayed_base = base_record["proto_forms_by_concept"]
            legacy_rebound_baseline = True
        rebound_base: Mapping[str, tuple[str, ...]] = base_record["proto_forms_by_concept"]
    else:
        displayed_base = {}
        rebound_base = {}

    rebound_drift_concept_ids: tuple[str, ...] = ()
    if base_record is not None and not legacy_rebound_baseline:
        rebound_drift_concept_ids = tuple(
            sorted(
                cid
                for cid in (set(displayed_base) | set(rebound_base))
                if displayed_base.get(cid) != rebound_base.get(cid)
            )
        )

    previews: list[AssembledConceptPreview] = []
    changed_count = 0
    changed_by_patch_count = 0
    for cid in sorted(proto_by_concept):
        top1 = proto_by_concept[cid]
        changed = base_record is not None and displayed_base.get(cid) != top1
        if changed:
            changed_count += 1
        if base_record is not None and rebound_base.get(cid) != top1:
            changed_by_patch_count += 1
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
                    source_kind=source_kind_by_concept.get(cid, "aligned"),
                )
            )
    if base_record is not None:
        changed_count += len(set(displayed_base) - set(proto_by_concept))
        changed_by_patch_count += len(set(rebound_base) - set(proto_by_concept))

    committed_lex = workspace.current_snapshot.node_proto_lexicons.get(args.node_id)
    changed_vs_committed_count: int | None = None
    if committed_lex is not None:
        committed_protos = committed_lex.proto_forms_by_concept
        changed_vs_committed_count = sum(
            1
            for cid in (set(proto_by_concept) | set(committed_protos))
            if proto_by_concept.get(cid) != committed_protos.get(cid)
        )

    all_target_concepts = workspace.wordlist_input.concept_ids
    missing_concept_ids = tuple(
        cid for cid in all_target_concepts if cid not in proto_by_concept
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
        target_concept_count=len(all_target_concepts),
        missing_concept_ids=missing_concept_ids,
        changed_concept_count=changed_count,
        changed_by_patch_count=changed_by_patch_count,
        changed_vs_committed_count=changed_vs_committed_count,
        rebound_drift_concept_ids=rebound_drift_concept_ids,
        legacy_rebound_baseline=legacy_rebound_baseline,
        unaccounted_column_rate=unacc_rate,
        tie_break_policy=effective_tie_break_policy,
        residue_witness_child_id=res_witness,
        residue_policy=res_policy,
        fallback_witness_concept_counts=fallback_witness_concept_counts,
        top_unaccounted_patterns=top_unaccounted_patterns,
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
    backfilled_node_ids: tuple[str, ...] = ()
    backfilled_slot_counts: dict[str, int] = Field(default_factory=dict)
    rebound_changed_concept_count: int = Field(default=0, ge=0)
    rebound_changed_concepts: tuple[NonEmptyStr, ...] = ()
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
        children_changed = tuple(hyp.get("child_ids", ())) != current_children
        raise ToolInputError(
            f"hypothesis_id {args.hypothesis_id!r} for node {args.node_id!r} is stale "
            f"(built at evidence_revision={hyp.get('evidence_revision')!r}, "
            f"children={list(hyp.get('child_ids', ()))}; "
            f"current evidence_revision={current_map.evidence_revision!r}, "
            f"children={list(current_children)}).",
            code="hypothesis-stale",
            remediation=(
                f"Run a fresh test_proto_assembly(node_id={args.node_id!r}) without "
                "base_hypothesis_id against the updated topology before committing."
                if children_changed
                else (
                    f"Re-run test_proto_assembly(node_id={args.node_id!r}, "
                    f"base_hypothesis_id={args.hypothesis_id!r}) against the updated evidence before committing."
                )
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
    source_clusters: dict[str, str] = {
        cid: cg_id
        for cid, cg_id in hyp.get("source_cluster_by_concept", {}).items()
        if cid in proto_forms and cg_id in snap.cognate_clusters
    }
    displayed_protos: Mapping[str, tuple[str, ...]] = (
        hyp.get("displayed_proto_forms_by_concept") or {}
    )
    rebound_changed: list[str] = []
    if displayed_protos:
        for cid in sorted(set(displayed_protos) | set(proto_forms)):
            if displayed_protos.get(cid) != proto_forms.get(cid):
                rebound_changed.append(cid)
    beam_payload: dict[str, tuple[tuple[tuple[str, ...], float], ...]] = {
        cid: tuple((tuple(segs), float(prob)) for segs, prob in cands)
        for cid, cands in hyp.get("beam_by_concept", {}).items()
    }
    unacc_rate: float = float(hyp["unaccounted_column_rate"])
    total_targets = len(workspace.wordlist_input.concept_ids)
    hyp_source_kinds = hyp.get("source_kind_by_concept")
    if isinstance(hyp_source_kinds, Mapping):
        override_count = sum(1 for v in hyp_source_kinds.values() if v == "override")
    else:
        override_count = sum(
            1 for cid in hyp.get("concept_overrides", {}) if cid in proto_forms
        )
    revision_count = (
        (prev_state.revision_count + 1)
        if (prev_state is not None and is_revision)
        else (prev_state.revision_count if prev_state is not None else 0)
    )

    backfilled_nodes_holder: list[str] = []

    def _delta(cur_snap: Any, alloc: Any) -> dict[str, Any]:
        nonlocal parent_marked
        alloc.observe("hypothesis", args.hypothesis_id)
        new_lexicons = dict(cur_snap.node_proto_lexicons)
        new_status: Literal["draft", "verified", "needs_revision", "finalized"] = "draft"
        new_lexicons[args.node_id] = NodeProtoLexiconState(
            node_id=args.node_id,
            hypothesis_id=args.hypothesis_id,
            committed_at_rev=cur_snap.rev + 1,
            proto_forms_by_concept=proto_forms,
            source_cluster_by_concept=source_clusters,
            beam_candidates_by_concept=beam_payload,
            backfilled_concepts=(),
            anomalies=tuple(args.anomalies),
            reconstructed_concept_count=len(proto_forms),
            total_target_concepts=total_targets,
            unaccounted_column_rate=unacc_rate,
            override_count=override_count,
            revision_count=revision_count,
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
        # Top-down ancestor-descendant pass-through backfill (Dollo inheritance):
        # re-evaluate missing & previously backfilled slots across all non-Root internal nodes.
        pre_bf_lexicons = dict(new_lexicons)
        new_lexicons, _filled_gaps = backfill_ancestor_descendant_proto_gaps(
            workspace, new_lexicons
        )
        backfilled_nodes_holder.clear()
        backfilled_nodes_holder.extend(
            sorted(
                nid
                for nid in set(new_lexicons) | set(pre_bf_lexicons)
                if new_lexicons.get(nid) != pre_bf_lexicons.get(nid)
            )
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
    cur_lexicons = workspace.current_snapshot.node_proto_lexicons
    final_committed_count = cur_lexicons[args.node_id].reconstructed_concept_count
    backfilled_node_ids = tuple(backfilled_nodes_holder)
    backfilled_slot_counts = {
        bf_nid: len(cur_lexicons[bf_nid].backfilled_concepts)
        for bf_nid in backfilled_node_ids
        if bf_nid in cur_lexicons
    }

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

    # Refresh cached alignment maps for parents of any intermediate clades updated via top-down backfill.
    if backfilled_nodes_holder:
        cur_snap = workspace.current_snapshot
        bf_parents = {
            cur_snap.nodes[bf_nid].parent_id
            for bf_nid in backfilled_nodes_holder
            if bf_nid != args.node_id and bf_nid in cur_snap.nodes
        }
        for bf_parent in sorted(p for p in bf_parents if p is not None and p != parent_id):
            for ak in ("feature_msa", "syllable_tier"):
                ck = f"{bf_parent}:{ak}"
                if ck in workspace._node_alignment_maps:
                    _build_node_units_v3_map(
                        workspace, bf_parent, aligner_kind=ak, use_rebind_cache=True
                    )

    final_summary = (
        f"{'Revised' if is_revision else 'Committed'} proto-lexicon for {args.node_id} "
        f"({args.hypothesis_id}, {final_committed_count} concepts, unaccounted={unacc_rate:.1%})"
        + (
            f"; backfilled {backfilled_slot_counts}"
            if backfilled_slot_counts
            else ""
        )
        + (
            f"; {len(rebound_changed)} concept(s) adjusted by post-preview rebind"
            if rebound_changed
            else ""
        )
    )
    return CommitNodeProtoLexiconResult(
        rev=commit.rev,
        node_id=args.node_id,
        hypothesis_id=args.hypothesis_id,
        previous_hypothesis_id=prev_hyp_id,
        is_in_place_revision=is_revision,
        reconstructed_concept_count=final_committed_count,
        unaccounted_column_rate=unacc_rate,
        parent_marked_needs_revision=parent_marked,
        backfilled_node_ids=backfilled_node_ids,
        backfilled_slot_counts=backfilled_slot_counts,
        rebound_changed_concept_count=len(rebound_changed),
        rebound_changed_concepts=tuple(rebound_changed[:25]),
        summary=final_summary,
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
        resolved_fid = workspace.resolve_form_ref(item.form_id)
        if resolved_fid in seen_fids:
            raise ToolInputError(
                f"Duplicate form_id {resolved_fid!r} in segment_morphemes.",
                code="overlay-invalid-edit",
                remediation="Edit each form_id at most once per segment_morphemes call.",
            )
        seen_fids.add(resolved_fid)
        orig = workspace.forms_by_id[resolved_fid]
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
        em = workspace.current_snapshot.orthography_emendations.get(resolved_fid)
        base_raw_segs = em.emended_segments if em is not None else orig.segments
        orig_phon = tuple(
            t
            for t in reattach_standalone_stress_tokens(base_raw_segs)
            if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
        )
        new_segs = reattach_standalone_stress_tokens(item.segments)
        new_phon = tuple(t for t in new_segs if t not in MORPHOLOGICAL_BOUNDARY_TOKENS)
        if orig_phon != new_phon:
            raise ToolInputError(
                f"segment_morphemes must preserve exact phonetic segments on {resolved_fid!r}: "
                f"expected {list(orig_phon)}, got {list(new_phon)}.",
                code="overlay-invalid-edit",
                remediation="Insert or remove only '+' or '-' boundary tokens.",
            )
        updates[resolved_fid] = new_segs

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
    "HIGH_UNACCOUNTED_COLUMN_RATE_ADVISORY_THRESHOLD",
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
    "backfill_ancestor_descendant_proto_gaps",
    "commit_node_proto_lexicon",
    "node_assembly_tool_specs",
    "register_node_assembly_tools",
    "sanitize_assembled_boundaries",
    "survey_node_dossier",
    "workspace_get_alignments",
    "workspace_polarize",
    "workspace_realign",
    "workspace_segment_morphemes",
    "workspace_summarize_correspondences",
    "workspace_test_proto_assembly",
]
