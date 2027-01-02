"""Workspace blind cognate candidate scanner and real-time cognate cluster editor.

Provides:
- ``inspect_cognate_candidates``: read-only deterministic scanner surfacing borderline
  within-concept pairs (0.25 <= P_PMI < 0.62), cluster/forward-rule outliers, and
  cross-concept forward-projection shift candidates (Dist_BIPA <= 0.15).
- ``edit_cognate_clusters``: rationale-first mutation (``merge_forms``, ``split_form``,
  ``eject_false_cognate``) updating ``FamilyWorkspace.cognate_clusters`` (``cg*``) and
  triggering localized ``units-v3`` Merkle re-binding for ``concept_id`` only.
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, NoReturn

from cognate_reconstruction.alignment.short_ids import (
    WorkspaceIdAllocator,
    is_cognate_cluster_id,
)
from cognate_reconstruction.cognacy.bootstrap import (
    DEFAULT_BORDERLINE_MIN,
    DEFAULT_TAU_SEED,
    CognacyFormRecord,
    LexStatPmiScorer,
)
from cognate_reconstruction.forward.synthesizer import (
    ResolvedNodeForm,
    resolve_leaf_active_forms,
)
from cognate_reconstruction.forward.verifier import _stress_aware_segmental_ned
from cognate_reconstruction.phonology.features import (
    STRESS_MARKS,
    is_consonant_segment,
    sequence_feature_ned,
    strip_stress_marks,
)
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.schemas.cognacy import (
    BorderlineCognatePair,
    ClusterOutlierCandidate,
    CognateEditAction,
    CrossConceptShiftCandidate,
    EditCognateClustersResult,
    InspectCognateCandidatesResult,
)
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.workspace import (
    CognateClusterState,
    OrderedSoundRule,
    WorkspaceSnapshot,
)

if TYPE_CHECKING:
    from cognate_reconstruction.workspace.state import FamilyWorkspace

CROSS_CONCEPT_MAX_NED: float = 0.15
OUTLIER_MAX_MEAN_PMI: float = 0.50
OUTLIER_FORWARD_NED_THRESHOLD: float = 0.30
REGULAR_FORWARD_MAX_FEAT_NED: float = 0.15
REGULAR_FORWARD_MAX_SEG_NED: float = 0.34
REGULAR_FORWARD_CLOSE_SHIFT_MAX_FEAT_NED: float = 0.07
TWO_TIER_FAIL_MIN_SEG_NED: float = 0.75
TWO_TIER_FAIL_MIN_FEAT_NED: float = 0.09


def _segmental_ned(a: Sequence[str], b: Sequence[str]) -> float:
    """Compute stress- and boundary-stripped segmental token NED in ``[0.0, 1.0]``."""
    return round(
        _stress_aware_segmental_ned(a, b, target_stress_transcribed=False), 6
    )


def _stress_adjusted_fned(pred: Sequence[str], obs: Sequence[str]) -> float:
    """Compute BIPA feature NED, stripping stress when ``pred`` lacks stress while ``obs`` carries stress."""
    pred_stressed = any(ch in tok for tok in pred for ch in STRESS_MARKS)
    obs_stressed = any(ch in tok for tok in obs for ch in STRESS_MARKS)
    if not pred_stressed and obs_stressed:
        p_cmp = tuple(c for tok in pred if (c := strip_stress_marks(tok)))
        o_cmp = tuple(c for tok in obs if (c := strip_stress_marks(tok)))
        return round(sequence_feature_ned(p_cmp, o_cmp), 6)
    return round(sequence_feature_ned(pred, obs), 6)


def _is_regular_forward_fit(feature_ned: float, segmental_ned: float) -> bool:
    """Two-tier regularity predicate preventing unrelated equal-length CVCV pairs
    (low BIPA feature_ned ~0.08-0.15 despite 50%-100% segmental token mismatch) from
    masquerading as regular native derivations, while keeping 0-1 segment minor diffs
    (<= 1/3 segments with feature_ned < 0.15) and close articulatory shifts (< 0.07)."""
    return (
        feature_ned < REGULAR_FORWARD_MAX_FEAT_NED
        and segmental_ned <= REGULAR_FORWARD_MAX_SEG_NED
    ) or feature_ned < REGULAR_FORWARD_CLOSE_SHIFT_MAX_FEAT_NED


def _is_failed_forward_fit(feature_ned: float, segmental_ned: float) -> bool:
    """Two-tier derivation-mismatch predicate: triggers on feature_ned >= 0.30 OR
    high segmental token mismatch (seg_ned >= 0.75) with non-trivial feature_ned >= 0.09."""
    return feature_ned >= OUTLIER_FORWARD_NED_THRESHOLD or (
        segmental_ned >= TWO_TIER_FAIL_MIN_SEG_NED
        and feature_ned >= TWO_TIER_FAIL_MIN_FEAT_NED
    )


def _raise_tool_error(
    message: str,
    *,
    code: str,
    remediation: str | None = None,
) -> NoReturn:
    from cognate_reconstruction.agent.error_codes import ToolInputError

    raise ToolInputError(message, code=code, remediation=remediation)


def _lineage_path(
    snap: WorkspaceSnapshot,
    ancestor_id: str,
    descendant_id: str,
) -> list[str] | None:
    """Return directed node path ``[ancestor_id, ..., descendant_id]`` or ``None``."""
    cur: str | None = descendant_id
    rev_path: list[str] = []
    seen: set[str] = set()
    while cur is not None:
        if cur in seen:
            return None
        seen.add(cur)
        rev_path.append(cur)
        if cur == ancestor_id:
            rev_path.reverse()
            return rev_path
        node = snap.nodes.get(cur)
        if node is None:
            return None
        cur = node.parent_id
    return None


def _path_ordered_rules(
    snap: WorkspaceSnapshot,
    path: Sequence[str],
) -> tuple[OrderedSoundRule, ...]:
    rules: list[OrderedSoundRule] = []
    for idx in range(len(path) - 1):
        edge_key = f"{path[idx]}->{path[idx + 1]}"
        rules.extend(snap.branch_rules.get(edge_key, ()))
    return tuple(rules)


def _compile_rules_safe(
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


def _active_leaf_forms_all(
    workspace: FamilyWorkspace,
) -> tuple[dict[str, ResolvedNodeForm], dict[str, dict[str, list[ResolvedNodeForm]]]]:
    """Return ``(by_form_id, by_taxon_concept)`` over all active non-borrowed leaf forms."""
    by_fid: dict[str, ResolvedNodeForm] = {}
    by_taxon_concept: dict[str, dict[str, list[ResolvedNodeForm]]] = {}
    for tid in sorted(workspace.taxa_by_id):
        forms_map, _ = resolve_leaf_active_forms(
            workspace,
            tid,
            exclude_borrowed=True,
            apply_morpheme_patterns=True,
            morpheme_pattern_mode="stem",
        )
        by_taxon_concept[tid] = forms_map
        for flist in forms_map.values():
            for rf in flist:
                by_fid[rf.form_id] = rf
    return by_fid, by_taxon_concept


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _fisher_one_sided_enrichment(a: int, b: int, c: int, d: int) -> float:
    """Exact one-sided Fisher enrichment p-value ``P(X >= a)`` for donor vs. recipient counts."""
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if r1 <= 0 or r2 <= 0 or c1 <= 0 or (b + d) <= 0:
        return 1.0
    denom = _log_comb(n, c1)
    hi = min(r1, c1)
    total = 0.0
    for k in range(max(a, c1 - r2), hi + 1):
        total += math.exp(_log_comb(r1, k) + _log_comb(r2, c1 - k) - denom)
    return min(1.0, total)


def _draft_or_committed_proto_forms(
    workspace: FamilyWorkspace,
    node_id: str,
) -> dict[str, tuple[str, ...]]:
    """Return committed proto-forms for ``node_id``, falling back to latest stored ``h*`` draft."""
    snap = workspace.current_snapshot
    proto = snap.node_proto_lexicons.get(node_id)
    if proto is not None and proto.proto_forms_by_concept:
        return {
            cid: tuple(unicodedata.normalize("NFC", t) for t in segs)
            for cid, segs in proto.proto_forms_by_concept.items()
        }
    node_hyps = [
        h
        for h in getattr(workspace, "_node_hypotheses", {}).values()
        if h.get("node_id") == node_id and h.get("proto_forms_by_concept")
    ]
    if node_hyps:
        # Pick highest hypothesis_id deterministically (most recent draft).
        latest = max(
            node_hyps,
            key=lambda h: (
                int("".join(ch for ch in str(h.get("hypothesis_id", "0")) if ch.isdigit()) or 0),
                str(h.get("hypothesis_id", "")),
            ),
        )
        return {
            cid: tuple(unicodedata.normalize("NFC", t) for t in segs)
            for cid, segs in latest["proto_forms_by_concept"].items()
        }
    return {}


def inspect_cognate_candidates(
    workspace: FamilyWorkspace,
    *,
    concept_ids: Sequence[str] = (),
    include_cross_concept_shifts: bool = True,
    category: Literal["all", "borderline_pairs", "cluster_outliers", "cross_concept_shifts"] = "all",
    offset: int = 0,
    limit: int = 25,
) -> InspectCognateCandidatesResult:
    """Scan active forms for borderline cognate pairs, cluster outliers & cross-concept shifts."""
    snap = workspace.current_snapshot
    valid_concepts = set(workspace.wordlist_input.concept_ids)
    if concept_ids:
        unknown = [c for c in concept_ids if c not in valid_concepts]
        if unknown:
            _raise_tool_error(
                f"Unknown concept_ids in inspect_cognate_candidates: {unknown}.",
                code="empty-scope",
                remediation="Supply concept_ids present in WordlistInput.concept_ids.",
            )
        target_concepts = tuple(dict.fromkeys(concept_ids))
    else:
        target_concepts = workspace.wordlist_input.concept_ids
    target_set = set(target_concepts)

    by_fid, by_taxon_concept = _active_leaf_forms_all(workspace)
    records = [
        CognacyFormRecord(
            form_id=rf.form_id,
            taxon_id=rf.taxon_id,
            concept_id=rf.concept_id,
            segments=rf.phonetic_segments,
        )
        for rf in sorted(by_fid.values(), key=lambda x: x.form_id)
        if rf.phonetic_segments
    ]
    scorer = LexStatPmiScorer(records)

    # Map form_id -> CognateClusterState
    form_to_cluster: dict[str, CognateClusterState] = {}
    for cg in sorted(snap.cognate_clusters.values(), key=lambda x: x.cluster_id):
        for fid in cg.form_ids:
            form_to_cluster[fid] = cg

    # Group active forms by surface concept_id
    by_concept: dict[str, list[ResolvedNodeForm]] = defaultdict(list)
    for rf in sorted(by_fid.values(), key=lambda x: x.form_id):
        by_concept[rf.concept_id].append(rf)

    # ------------------------------------------------------------------
    # (a) Borderline within-concept pairs (0.25 <= P_PMI < 0.62)
    # ------------------------------------------------------------------
    borderline_raw: list[tuple[tuple[float, str, str, str], BorderlineCognatePair]] = []
    for cid in sorted(target_set):
        c_forms = by_concept.get(cid, [])
        if len(c_forms) < 2:
            continue
        for i in range(len(c_forms)):
            fa = c_forms[i]
            cg_a = form_to_cluster.get(fa.form_id)
            for j in range(i + 1, len(c_forms)):
                fb = c_forms[j]
                if fa.taxon_id == fb.taxon_id:
                    continue
                cg_b = form_to_cluster.get(fb.form_id)
                if cg_a is not None and cg_b is not None and cg_a.cluster_id == cg_b.cluster_id:
                    continue
                pmi = scorer.score_forms(fa.form_id, fb.form_id)
                if DEFAULT_BORDERLINE_MIN <= pmi < DEFAULT_TAU_SEED:
                    ned = round(
                        sequence_feature_ned(fa.phonetic_segments, fb.phonetic_segments),
                        6,
                    )
                    target_cg = cg_a.cluster_id if cg_a is not None else (
                        cg_b.cluster_id if cg_b is not None else None
                    )
                    hint = (
                        f"Inspect alignments; if regular correspondences match, merge via "
                        f"edit_cognate_clusters(concept_id={cid!r}, action='merge_forms', "
                        f"form_ids=[{fa.form_id!r}, {fb.form_id!r}]"
                        + (f", target_cluster_id={target_cg!r}" if target_cg else "")
                        + ")."
                    )
                    borderline_raw.append(
                        (
                            (-pmi, cid, fa.form_id, fb.form_id),
                            BorderlineCognatePair(
                                concept_id=cid,
                                form_a_id=fa.form_id,
                                taxon_a=fa.taxon_id,
                                segments_a=fa.phonetic_segments,
                                cluster_a_id=cg_a.cluster_id if cg_a else None,
                                form_b_id=fb.form_id,
                                taxon_b=fb.taxon_id,
                                segments_b=fb.phonetic_segments,
                                cluster_b_id=cg_b.cluster_id if cg_b else None,
                                pmi_score=pmi,
                                feature_ned=ned,
                                suggestion=hint,
                            ),
                        )
                    )
    borderline_raw.sort(key=lambda item: item[0])
    total_borderline = len(borderline_raw)
    borderline_pairs = (
        tuple(item[1] for item in borderline_raw[offset : offset + limit])
        if category in {"all", "borderline_pairs"}
        else ()
    )

    # Prepare ForwardRuleEngine for outlier & cross-concept forward projections.
    all_tokens = sorted(
        {tok for rf in by_fid.values() for tok in rf.segments if tok not in MORPHOLOGICAL_BOUNDARY_TOKENS}
        | {
            tok
            for lp in snap.node_proto_lexicons.values()
            for segs in lp.proto_forms_by_concept.values()
            for tok in segs
            if tok not in MORPHOLOGICAL_BOUNDARY_TOKENS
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
    compiled_by_edge: dict[str, tuple[Any, ...]] = {
        edge_key: _compile_rules_safe(engine, edge_rules)
        for edge_key, edge_rules in snap.branch_rules.items()
    }

    def _compiled_path_rules(path: Sequence[str]) -> tuple[Any, ...]:
        out: list[Any] = []
        for idx in range(len(path) - 1):
            out.extend(compiled_by_edge.get(f"{path[idx]}->{path[idx + 1]}", ()))
        return tuple(out)

    proto_by_node: dict[str, dict[str, tuple[str, ...]]] = {
        nid: _draft_or_committed_proto_forms(workspace, nid)
        for nid, node in snap.nodes.items()
        if not node.is_leaf
    }

    n_concepts = max(1, len(workspace.wordlist_input.concept_ids))
    max_substrate_occ = max(2, int(round(0.045 * n_concepts)))

    # Precompute median witness length per (node_id, concept_id) for relative stub filtering:
    # only drop 1-segment proto-forms when attesting witnesses are genuinely multi-segment
    # (median_witness_len >= 2.5), never dropping genuine monosegmental roots (*o, *i, *a).
    median_witness_len_cache: dict[tuple[str, str], float] = {}

    def _median_witness_len(node_id: str, concept_id: str) -> float:
        key = (node_id, concept_id)
        cached = median_witness_len_cache.get(key)
        if cached is not None:
            return cached
        lens: list[int] = []
        if node_id in snap.nodes:
            for lid in workspace.descendant_leaves(node_id):
                for rf in by_taxon_concept.get(lid, {}).get(concept_id, ()):
                    if rf.phonetic_segments:
                        lens.append(len(rf.phonetic_segments))
        if not lens:
            for rf in by_concept.get(concept_id, ()):
                if rf.phonetic_segments:
                    lens.append(len(rf.phonetic_segments))
        if not lens:
            med = 0.0
        else:
            lens.sort()
            mid = len(lens) // 2
            med = float(lens[mid]) if len(lens) % 2 == 1 else 0.5 * (lens[mid - 1] + lens[mid])
        median_witness_len_cache[key] = med
        return med

    # Precompute per-pair accepted cognate NED distributions to calibrate donor ceilings
    # adaptively (tight for close dialects, relaxed for deeply diverged branches).
    pair_cognate_neds: dict[tuple[str, str], list[float]] = defaultdict(list)
    for cg in snap.cognate_clusters.values():
        c_members = [by_fid[fid] for fid in cg.form_ids if fid in by_fid and by_fid[fid].phonetic_segments]
        if len(c_members) < 2:
            continue
        for i in range(len(c_members)):
            fa = c_members[i]
            for j in range(i + 1, len(c_members)):
                fb = c_members[j]
                if fa.taxon_id == fb.taxon_id:
                    continue
                pair_key = (fa.taxon_id, fb.taxon_id) if fa.taxon_id < fb.taxon_id else (fb.taxon_id, fa.taxon_id)
                pair_cognate_neds[pair_key].append(
                    sequence_feature_ned(fa.phonetic_segments, fb.phonetic_segments)
                )
    for ds in pair_cognate_neds.values():
        ds.sort()

    nearest_proj_cache: dict[
        tuple[str, str, str | None],
        tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None,
    ] = {}
    all_anc_proj_cache: dict[
        tuple[str, str, str | None],
        tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...],
    ] = {}

    def _project_from_all_ancestors(
        leaf_id: str,
        concept_id: str,
        *,
        strictly_above_node: str | None = None,
    ) -> tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...]:
        """Return ``((anc_id, proto_segs, predicted_segs, applied_rule_ids), ...)``
        from nearest committed/drafted ancestor strictly above ``strictly_above_node`` up to ``Root``."""
        cache_key = (leaf_id, concept_id, strictly_above_node)
        cached = all_anc_proj_cache.get(cache_key)
        if cached is not None:
            return cached

        start_node = strictly_above_node if strictly_above_node is not None else leaf_id
        cur = snap.nodes[start_node].parent_id if start_node in snap.nodes else None
        results: list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = []
        while cur is not None:
            p_segs = proto_by_node.get(cur, {}).get(concept_id)
            if p_segs:
                p_phon = tuple(
                    t for t in p_segs if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                )
                # Witness-relative stub filter: skip degenerate 1-segment reconstructed proto
                # stubs (e.g. ['l'] from lahuji) only when attesting witnesses have median
                # length >= 2.5, preserving genuine monosegmental roots (*o, *i, *a).
                if not p_phon or (len(p_phon) < 2 and _median_witness_len(cur, concept_id) >= 2.5):
                    cur = snap.nodes[cur].parent_id
                    continue
                path = _lineage_path(snap, cur, leaf_id)
                if path is not None:
                    compiled = _compiled_path_rules(path)
                    trace = engine.apply_cascade(compiled, p_segs, concept_id=concept_id)
                    applied = tuple(st.rule_id for st in trace.steps if st.applied)
                    pred_phon = tuple(
                        t for t in trace.predicted_segments if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                    )
                    results.append((cur, p_segs, pred_phon, applied))
            cur = snap.nodes[cur].parent_id

        res_tuple = tuple(results)
        all_anc_proj_cache[cache_key] = res_tuple
        if cache_key not in nearest_proj_cache:
            nearest_proj_cache[cache_key] = res_tuple[0] if res_tuple else None
        return res_tuple

    def _project_from_nearest_ancestor(
        leaf_id: str,
        concept_id: str,
        *,
        strictly_above_node: str | None = None,
    ) -> tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None:
        """Return ``(anc_id, proto_segs, predicted_segs, applied_rule_ids)`` from nearest ancestor with proto."""
        cache_key = (leaf_id, concept_id, strictly_above_node)
        if cache_key in nearest_proj_cache:
            return nearest_proj_cache[cache_key]
        start_node = strictly_above_node if strictly_above_node is not None else leaf_id
        cur = snap.nodes[start_node].parent_id if start_node in snap.nodes else None
        while cur is not None:
            p_segs = proto_by_node.get(cur, {}).get(concept_id)
            if p_segs:
                p_phon = tuple(
                    t for t in p_segs if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                )
                # Witness-relative stub filter: skip degenerate 1-segment reconstructed proto
                # stubs (e.g. ['l'] from lahuji) only when attesting witnesses have median
                # length >= 2.5, preserving genuine monosegmental roots (*o, *i, *a).
                if not p_phon or (len(p_phon) < 2 and _median_witness_len(cur, concept_id) >= 2.5):
                    cur = snap.nodes[cur].parent_id
                    continue
                path = _lineage_path(snap, cur, leaf_id)
                if path is not None:
                    compiled = _compiled_path_rules(path)
                    trace = engine.apply_cascade(compiled, p_segs, concept_id=concept_id)
                    applied = tuple(st.rule_id for st in trace.steps if st.applied)
                    pred_phon = tuple(
                        t for t in trace.predicted_segments if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                    )
                    res = (cur, p_segs, pred_phon, applied)
                    nearest_proj_cache[cache_key] = res
                    return res
            cur = snap.nodes[cur].parent_id
        nearest_proj_cache[cache_key] = None
        return None

    def _is_direct_sister(taxon_a: str, taxon_b: str) -> bool:
        na = snap.nodes.get(taxon_a)
        nb = snap.nodes.get(taxon_b)
        return (
            na is not None
            and nb is not None
            and na.parent_id is not None
            and na.parent_id != "Root"
            and na.parent_id == nb.parent_id
        )

    def _adaptive_donor_ned_ceiling(taxon_a: str, taxon_b: str) -> float:
        """Calibrate cross-taxon direct-donor NED ceiling from accepted cognate distances."""
        is_sister = _is_direct_sister(taxon_a, taxon_b)
        pair_key = (taxon_a, taxon_b) if taxon_a < taxon_b else (taxon_b, taxon_a)
        ds = pair_cognate_neds.get(pair_key, ())
        if len(ds) < 5:
            return 0.22 if is_sister else 0.30
        n_d = len(ds)
        q25 = ds[n_d // 4]
        q75 = ds[(3 * n_d) // 4]
        if is_sister:
            return round(max(0.14, min(0.25, 0.14 + 0.30 * q25 + 0.25 * q75)), 4)
        return round(max(0.18, min(0.34, 0.18 + 0.40 * q25 + 0.35 * q75)), 4)

    def _should_skip_semantic_shift_sister(
        m: ResolvedNodeForm,
        m_cluster: CognateClusterState | None,
        *,
        other_taxon_id: str,
        other_form: ResolvedNodeForm | None = None,
    ) -> bool:
        """Skip direct clade sisters of ``m`` ONLY inside ``semantic_shift`` clusters.

        Cross-clade and ``bootstrap`` same-cluster donor corroboration stays intact.
        """
        if (
            m_cluster is None
            or m_cluster.origin != "semantic_shift"
            or not _is_direct_sister(m.taxon_id, other_taxon_id)
        ):
            return False
        if other_form is not None:
            if other_form.form_id in m_cluster.form_ids:
                return True
            return bool(
                other_form.concept_id == m.concept_id
                and other_form.phonetic_segments
                and sequence_feature_ned(
                    m.phonetic_segments, other_form.phonetic_segments
                )
                <= 0.15
            )
        for fid in m_cluster.form_ids:
            rf = by_fid.get(fid)
            if rf is not None and rf.taxon_id == other_taxon_id:
                return True
        for rf in by_taxon_concept.get(other_taxon_id, {}).get(m.concept_id, ()):
            if (
                rf.phonetic_segments
                and sequence_feature_ned(m.phonetic_segments, rf.phonetic_segments)
                <= 0.15
            ):
                return True
        return False

    def _evaluate_donor_corroboration(
        m: ResolvedNodeForm,
        fwd_ned: float,
        *,
        fwd_sned: float | None = None,
        m_cluster: CognateClusterState | None = None,
    ) -> tuple[bool, float, float, list[str]]:
        """Check whether divergent form ``m`` has plausible external donor corroboration.

        Returns ``(is_loan_candidate, donor_rank_ned, best_external_ned, donor_reasons)``.
        Separates donor-corroborated loans from uncorroborated lexical-replacement coinages.
        """
        same_concept_others = [
            other
            for other in by_concept.get(m.concept_id, [])
            if other.taxon_id != m.taxon_id
            and other.phonetic_segments
            and not _should_skip_semantic_shift_sister(
                m, m_cluster, other_taxon_id=other.taxon_id, other_form=other
            )
        ]
        best_external_ned = 1.0
        best_direct: tuple[float, float, ResolvedNodeForm, float] | None = None
        for other in same_concept_others:
            d_ned = round(sequence_feature_ned(m.phonetic_segments, other.phonetic_segments), 6)
            if d_ned < best_external_ned:
                best_external_ned = d_ned
            max_direct_ned = _adaptive_donor_ned_ceiling(m.taxon_id, other.taxon_id)
            d_pmi = scorer.score_forms(m.form_id, other.form_id)
            d_sned = _segmental_ned(m.phonetic_segments, other.phonetic_segments)
            beats_fwd = d_ned < fwd_ned - 0.08 or (
                fwd_sned is not None
                and fwd_sned >= TWO_TIER_FAIL_MIN_SEG_NED
                and d_sned <= 0.25
                and d_ned <= 0.06
            )
            donor_similar = (d_pmi >= 0.55 and d_sned <= 0.67) or (
                d_ned <= 0.08 and d_sned <= 0.50
            )
            if d_ned <= max_direct_ned and beats_fwd and donor_similar:
                cand = (d_ned, -d_pmi, other, max_direct_ned)
                if best_direct is None or cand[:2] < best_direct[:2]:
                    best_direct = cand

        if best_direct is not None:
            d_ned, neg_pmi, donor_rf, max_direct_ned = best_direct
            return (
                True,
                d_ned,
                best_external_ned,
                [
                    f"close cross-taxon donor match {donor_rf.taxon_id}:{donor_rf.form_id} "
                    f"'{''.join(donor_rf.phonetic_segments)}' on {m.concept_id} "
                    f"(NED={d_ned:.2f} <= pair_cap={max_direct_ned:.2f}, "
                    f"fwd_NED={fwd_ned:.2f}, PMI={-neg_pmi:.2f})"
                ],
            )

        from cognate_reconstruction.workspace.contact import check_loan_stratum

        stratum = check_loan_stratum(workspace, form_id=m.form_id)
        donor_reasons: list[str] = []
        is_loan = False
        rank_ned = best_external_ned

        filtered_cands = [
            cand
            for cand in stratum.candidates
            if not _should_skip_semantic_shift_sister(
                m,
                m_cluster,
                other_taxon_id=cand.donor_id,
                other_form=(
                    by_fid.get(cand.donor_form_id) if cand.donor_form_id else None
                ),
            )
        ]
        best_cand = filtered_cands[0] if filtered_cands else None
        if best_cand is not None and best_cand.feature_ned <= 0.18:
            cand_sned = _segmental_ned(
                m.phonetic_segments, best_cand.predicted_recipient_segments
            )
            cand_beats_fwd = best_cand.feature_ned < fwd_ned - 0.08 or (
                fwd_sned is not None
                and fwd_sned >= TWO_TIER_FAIL_MIN_SEG_NED
                and cand_sned <= 0.25
                and best_cand.feature_ned <= 0.06
            )
            if cand_beats_fwd:
                donor_pmi = 0.0
                if best_cand.donor_form_id and best_cand.donor_form_id in by_fid:
                    donor_pmi = scorer.score_forms(m.form_id, best_cand.donor_form_id)
                else:
                    donor_pmi = max(
                        (
                            scorer.score_forms(m.form_id, o.form_id)
                            for o in same_concept_others
                            if o.taxon_id == best_cand.donor_id
                        ),
                        default=0.0,
                    )
                if (best_cand.feature_ned <= 0.08 and cand_sned <= 0.50) or (
                    donor_pmi >= 0.65
                    and cand_sned <= 0.67
                    and best_cand.feature_ned < fwd_ned - 0.12
                ):
                    is_loan = True
                    rank_ned = min(rank_ned, best_cand.feature_ned)
                    donor_reasons.append(
                        f"donor stratum match {best_cand.donor_id} "
                        f"(predicted '{''.join(best_cand.predicted_recipient_segments)}', "
                        f"NED={best_cand.feature_ned:.2f} <= 0.18)"
                    )

        # Corpus-scaled singleton-taxon rare substrate segments qualify as external-substrate
        # loan signals when fwd_ned >= 0.35 — never pan-family native phonemes!
        true_exotic = [
            mp
            for mp in stratum.exotic_segment_signals
            if mp.is_singleton_taxon
            and mp.occurrence_count <= max_substrate_occ
            and mp.relative_frequency < 0.025
            and fwd_ned >= 0.35
        ]
        if true_exotic:
            is_loan = True
            rank_ned = min(rank_ned, 0.25)
            exotic_segs = [mp.segment for mp in true_exotic[:4]]
            donor_reasons.append(f"exotic/marginal singleton-taxon substrate signal(s): {exotic_segs}")

        return (is_loan, rank_ned, best_external_ned, donor_reasons)

    # ------------------------------------------------------------------
    # (b) Cluster outliers:
    #   Tier 0: Asymmetric donor-phoneme loan signals (highest precision)
    #   Tier 1a: Corroborated monophyletic subclade loan candidates
    #   Tier 1b: Single-leaf donor-corroborated / external-substrate loan outliers
    #   Tier 2: Uncorroborated multi-member false cognates (eject_false_cognate)
    #   Tier 3: Uncorroborated divergent singletons (non-cognate lexical innovations)
    # ------------------------------------------------------------------
    outliers_raw: list[
        tuple[tuple[int, int, float, float, str, str], ClusterOutlierCandidate]
    ] = []
    emitted_outlier_fids: set[str] = set()
    protected_donor_fids: set[str] = set()

    # Precompute per-taxon stress-stripped segment counts once for both (b.0) subclade
    # external-substrate detection and (b.1) Tier-0 asymmetric donor-phoneme scanning.
    taxon_seg_token_counts: dict[str, Counter[str]] = defaultdict(Counter)
    taxon_seg_form_counts: dict[str, Counter[str]] = defaultdict(Counter)
    taxon_total_tokens: Counter[str] = Counter()
    for rf in by_fid.values():
        phon = tuple(
            cleaned
            for tok in rf.phonetic_segments
            if (cleaned := strip_stress_marks(tok))
        )
        if not phon:
            continue
        taxon_total_tokens[rf.taxon_id] += len(phon)
        taxon_seg_token_counts[rf.taxon_id].update(phon)
        taxon_seg_form_counts[rf.taxon_id].update(set(phon))

    def _provably_skipped_branch_rules(
        proj: tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None,
        obs_phon: Sequence[str],
        taxon_id: str,
        concept_id: str,
        form_id: str,
    ) -> tuple[str, ...]:
        """Return rule IDs applied in ``proj`` that ``obs_phon`` provably skipped."""
        if proj is None or not proj[3]:
            return ()
        anc_id, proto_segs, pred_phon, applied_rules = proj
        if _segmental_ned(pred_phon, obs_phon) == 0.0:
            return ()
        path = _lineage_path(snap, anc_id, taxon_id)
        if path is None:
            return ()
        comp = _compiled_path_rules(path)
        applied_set = set(applied_rules)
        skipped: list[str] = []
        for cr in comp:
            if cr.rule_id in applied_set:
                st = engine.apply_rule(cr, obs_phon, form_id=form_id)
                if st.applied:
                    skipped.append(cr.rule_id)
        if not skipped:
            full_ned = _stress_adjusted_fned(pred_phon, obs_phon)
            for p_i in range(len(comp)):
                p_tr = engine.apply_cascade(comp[:p_i], proto_segs, concept_id=concept_id)
                p_ph = tuple(
                    t
                    for t in p_tr.predicted_segments
                    if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                )
                if _stress_adjusted_fned(p_ph, obs_phon) + 1e-6 < full_ned:
                    skipped.append(comp[p_i].rule_id)
                    break
        return tuple(skipped)

    # (b.0) Monophyletic-subclade loan scanning + genealogical & donor-regularity direction guard
    all_leaf_set = set(workspace.taxa_by_id)
    max_subclade_leaves = max(2, len(all_leaf_set) // 3)
    candidate_subclades = sorted(
        (
            nid
            for nid, node in snap.nodes.items()
            if not node.is_leaf
            and nid != "Root"
            and 2 <= len(workspace.descendant_leaves(nid)) <= max_subclade_leaves
        ),
        key=lambda nid: (-len(workspace.descendant_leaves(nid)), nid),
    )
    tier1a_by_clade: dict[
        str,
        list[tuple[bool, tuple[float, float, str, str], ClusterOutlierCandidate]],
    ] = defaultdict(list)

    def _lineage_replaced_superclade(
        target_node: str,
        target_cg_id: str | None,
        concept_id: str,
    ) -> bool:
        """Return True iff target_node's closer sisters inside parent(target_node) share a
        different native cognate cluster with outgroups outside parent(target_node),
        without target_node sharing target_cg_id with sisters or strictly outnumbering
        sister independent outgroup lineages."""
        t_node = snap.nodes.get(target_node)
        if t_node is None or t_node.parent_id is None:
            return False
        parent_id = t_node.parent_id
        target_leaves = workspace.descendant_leaves(target_node)
        parent_leaves = workspace.descendant_leaves(parent_id)
        sister_leaves = parent_leaves - target_leaves
        outgroup_leaves = all_leaf_set - parent_leaves
        if not sister_leaves or not outgroup_leaves:
            return False

        sister_all_cgs = {
            form_to_cluster[rf.form_id].cluster_id
            for tid in sister_leaves
            for rf in by_taxon_concept.get(tid, {}).get(concept_id, ())
            if rf.form_id in form_to_cluster
        }
        # Guard 1 (partial-sister retention): if any sister leaf inside parent(target_node)
        # retains target_cg_id, target_node did NOT replace parent(target_node).
        if target_cg_id is not None and target_cg_id in sister_all_cgs:
            return False

        sister_other_cgs = (
            sister_all_cgs - {target_cg_id}
            if target_cg_id is not None
            else sister_all_cgs
        )
        if not sister_other_cgs:
            return False

        # Partition outgroup_leaves into independent top-level outgroup lineages (highest
        # ancestor of each outgroup leaf that is not an ancestor of parent_id).
        parent_ancestors: set[str] = set()
        cur_a: str | None = parent_id
        while cur_a is not None and cur_a not in parent_ancestors:
            parent_ancestors.add(cur_a)
            a_node = snap.nodes.get(cur_a)
            cur_a = a_node.parent_id if a_node is not None else None

        outgroup_clades_by_cg: dict[str, set[str]] = defaultdict(set)
        for tid in outgroup_leaves:
            clade_rep = tid
            cur_o: str | None = tid
            seen_o: set[str] = set()
            while cur_o is not None and cur_o not in seen_o:
                seen_o.add(cur_o)
                o_node = snap.nodes.get(cur_o)
                if (
                    o_node is None
                    or o_node.parent_id is None
                    or o_node.parent_id in parent_ancestors
                ):
                    clade_rep = cur_o
                    break
                cur_o = o_node.parent_id
            for rf in by_taxon_concept.get(tid, {}).get(concept_id, ()):
                if rf.form_id in form_to_cluster:
                    outgroup_clades_by_cg[form_to_cluster[rf.form_id].cluster_id].add(
                        clade_rep
                    )

        shared_sister_cgs = sister_other_cgs & set(outgroup_clades_by_cg)
        if not shared_sister_cgs:
            return False

        # Guard 2 (independent outgroup-lineage count, strictly no raw leaf-count tiebreak):
        # if target_cg_id spans >= 2 independent outgroup lineages and strictly more than
        # every shared sister cluster, target_cg_id is ancestral (the sister replaced parent_id).
        if target_cg_id is not None:
            target_outgroup_clades = len(outgroup_clades_by_cg.get(target_cg_id, ()))
            max_sister_outgroup_clades = max(
                len(outgroup_clades_by_cg[cg_id]) for cg_id in shared_sister_cgs
            )
            if (
                target_outgroup_clades >= 2
                and target_outgroup_clades > max_sister_outgroup_clades
            ):
                return False

        return True

    if candidate_subclades:
        for cid in sorted(target_set):
            c_all_forms = by_concept.get(cid, ())
            if len(c_all_forms) < 3:
                continue
            for clade_id in candidate_subclades:
                c_leaves = workspace.descendant_leaves(clade_id)
                c_forms = [
                    rf
                    for rf in c_all_forms
                    if rf.taxon_id in c_leaves and rf.phonetic_segments
                ]
                if len({rf.taxon_id for rf in c_forms}) < 2:
                    continue
                if any(rf.form_id in emitted_outlier_fids for rf in c_forms):
                    continue

                # Require all attested leaves of C to share a cluster or coherent stem (NED <= 0.20, seg_NED <= 0.50).
                c_cg_ids = {
                    form_to_cluster[rf.form_id].cluster_id
                    for rf in c_forms
                    if rf.form_id in form_to_cluster
                }
                shared_cg_id = next(iter(c_cg_ids)) if len(c_cg_ids) == 1 else None
                stem_coherent = shared_cg_id is not None or all(
                    sequence_feature_ned(
                        c_forms[i].phonetic_segments, c_forms[j].phonetic_segments
                    )
                    <= 0.20
                    and _segmental_ned(
                        c_forms[i].phonetic_segments, c_forms[j].phonetic_segments
                    )
                    <= 0.50
                    for i in range(len(c_forms))
                    for j in range(i + 1, len(c_forms))
                )
                if not stem_coherent:
                    continue

                # Project C's forms from ALL committed/drafted ancestors STRICTLY ABOVE clade_id.
                anc_order_above: list[str] = []
                anc_projs_by_anc: dict[
                    str, list[tuple[ResolvedNodeForm, str, tuple[str, ...], float, float]]
                ] = defaultdict(list)
                for rf in c_forms:
                    for anc_id, _, pred_phon, _ in _project_from_all_ancestors(
                        rf.taxon_id, cid, strictly_above_node=clade_id
                    ):
                        if anc_id not in anc_projs_by_anc:
                            anc_order_above.append(anc_id)
                        f_ned = round(
                            sequence_feature_ned(pred_phon, rf.phonetic_segments), 6
                        )
                        s_ned = _segmental_ned(pred_phon, rf.phonetic_segments)
                        anc_projs_by_anc[anc_id].append(
                            (rf, anc_id, pred_phon, f_ned, s_ned)
                        )

                # Native-retention guard (two-tier): if EVERY committed ancestor strictly above
                # clade_id derives clade_id regularly (both feature_ned and segmental_ned low),
                # clade_id is natively inherited and must never be accused as a subclade loan.
                c_regular_all_above = bool(anc_order_above) and all(
                    any(
                        _is_regular_forward_fit(item[3], item[4])
                        for item in anc_projs_by_anc[anc_id]
                    )
                    and not any(
                        _is_failed_forward_fit(item[3], item[4])
                        for item in anc_projs_by_anc[anc_id]
                    )
                    for anc_id in anc_order_above
                )
                if c_regular_all_above:
                    continue

                # Detect failure from ANY committed ancestor strictly above clade_id (so a true
                # subclade loan stays detected even when an immediate superclade was corrupted
                # from the loan while Root/higher superclade retains the native form).
                failing_anc_id = next(
                    (
                        anc_id
                        for anc_id in anc_order_above
                        if all(
                            _is_failed_forward_fit(item[3], item[4])
                            for item in anc_projs_by_anc[anc_id]
                        )
                    ),
                    None,
                )
                # Track the highest committed ancestor strictly below failing_anc_id that
                # derives clade_id regularly. If clade_id derives regularly from an
                # intermediate superclade reg_anc (e.g. Proto_LongV) and only fails a higher
                # ancestor (e.g. Root), then:
                #   (1) if a sister inside reg_anc shares the exact same cluster/stem, the
                #       trait belongs to reg_anc as a whole rather than clade_id alone; and
                #   (2) any corroborating external donor must lie strictly outside reg_anc
                #       (never a co-descendant sister inside reg_anc!).
                donor_exclude_leaves = c_leaves
                if failing_anc_id is not None and anc_order_above:
                    fail_pos = anc_order_above.index(failing_anc_id)
                    highest_reg_below_fail: str | None = None
                    for reg_cand in anc_order_above[:fail_pos]:
                        if (
                            any(
                                _is_regular_forward_fit(item[3], item[4])
                                for item in anc_projs_by_anc[reg_cand]
                            )
                            and not any(
                                _is_failed_forward_fit(item[3], item[4])
                                for item in anc_projs_by_anc[reg_cand]
                            )
                        ):
                            highest_reg_below_fail = reg_cand
                    if highest_reg_below_fail is not None:
                        reg_leaves = workspace.descendant_leaves(highest_reg_below_fail)
                        reg_sister_leaves = reg_leaves - c_leaves
                        sister_shares_trait = False
                        for sid in reg_sister_leaves:
                            for srf in by_taxon_concept.get(sid, {}).get(cid, ()):
                                s_cg = form_to_cluster.get(srf.form_id)
                                if (
                                    shared_cg_id is not None
                                    and s_cg is not None
                                    and s_cg.cluster_id == shared_cg_id
                                ):
                                    sister_shares_trait = True
                                    break
                                if srf.phonetic_segments and any(
                                    sequence_feature_ned(
                                        cf.phonetic_segments, srf.phonetic_segments
                                    )
                                    <= 0.20
                                    and _segmental_ned(
                                        cf.phonetic_segments, srf.phonetic_segments
                                    )
                                    <= 0.50
                                    for cf in c_forms
                                ):
                                    sister_shares_trait = True
                                    break
                            if sister_shares_trait:
                                break
                        if sister_shares_trait:
                            continue
                        donor_exclude_leaves = reg_leaves

                c_projs: list[
                    tuple[ResolvedNodeForm, str, tuple[str, ...], float, float]
                ] = (
                    anc_projs_by_anc[failing_anc_id]
                    if failing_anc_id is not None
                    else (anc_projs_by_anc[anc_order_above[0]] if anc_order_above else [])
                )
                c_fails_above = failing_anc_id is not None
                c_replaced = _lineage_replaced_superclade(clade_id, shared_cg_id, cid)

                # Evaluate external donor candidates strictly outside clade_id (and outside
                # any regular intermediate superclade below failing_anc_id).
                ext_forms = [
                    rf
                    for rf in c_all_forms
                    if rf.taxon_id not in donor_exclude_leaves and rf.phonetic_segments
                ]
                if not ext_forms:
                    continue

                best_donor_hit: (
                    tuple[
                        tuple[int, int, float, int, str],
                        tuple[float, ResolvedNodeForm, float, bool, bool, bool, bool, bool],
                    ]
                    | None
                ) = None
                for ext_rf in ext_forms:
                    ext_cg_obj = form_to_cluster.get(ext_rf.form_id)
                    ext_cg_id = ext_cg_obj.cluster_id if ext_cg_obj is not None else None
                    same_disjunct_cluster = bool(
                        shared_cg_id is not None and ext_cg_id == shared_cg_id
                    )
                    # Find closest match between ext_rf and C's forms within adaptive ceiling.
                    best_pair_ned = 1.0
                    best_pair_cap = 0.0
                    best_pair_sned = 1.0
                    best_pair_pmi = 0.0
                    for cf in c_forms:
                        d_ned = round(
                            sequence_feature_ned(
                                cf.phonetic_segments, ext_rf.phonetic_segments
                            ),
                            6,
                        )
                        cap = _adaptive_donor_ned_ceiling(cf.taxon_id, ext_rf.taxon_id)
                        if d_ned < best_pair_ned:
                            best_pair_ned = d_ned
                            best_pair_cap = cap
                            best_pair_sned = _segmental_ned(
                                cf.phonetic_segments, ext_rf.phonetic_segments
                            )
                            best_pair_pmi = scorer.score_forms(cf.form_id, ext_rf.form_id)

                    if not same_disjunct_cluster:
                        if best_pair_ned > best_pair_cap:
                            continue
                        if not c_fails_above:
                            continue
                        if not (
                            (best_pair_pmi >= 0.55 and best_pair_sned <= 0.67)
                            or (best_pair_ned <= 0.08 and best_pair_sned <= 0.50)
                        ):
                            continue
                        min_c_fned = min(item[3] for item in c_projs)
                        min_c_sned = min(item[4] for item in c_projs)
                        beats_c_fwd = best_pair_ned < min_c_fned - 0.08 or (
                            min_c_sned >= TWO_TIER_FAIL_MIN_SEG_NED
                            and best_pair_sned <= 0.25
                            and best_pair_ned <= 0.06
                        )
                        if not beats_c_fwd:
                            continue

                    # Direction guard on donor ext_rf: check D's own parent derivation & superclade retention.
                    d_proj = _project_from_nearest_ancestor(ext_rf.taxon_id, cid)
                    d_fwd_ned = (
                        _stress_adjusted_fned(d_proj[2], ext_rf.phonetic_segments)
                        if d_proj is not None
                        else None
                    )
                    d_fwd_sned = (
                        _segmental_ned(d_proj[2], ext_rf.phonetic_segments)
                        if d_proj is not None
                        else None
                    )
                    d_skipped_rules = _provably_skipped_branch_rules(
                        d_proj, ext_rf.phonetic_segments, ext_rf.taxon_id, cid, ext_rf.form_id
                    )
                    d_regular = (
                        d_fwd_ned is not None
                        and d_fwd_sned is not None
                        and not d_skipped_rules
                        and _is_regular_forward_fit(d_fwd_ned, d_fwd_sned)
                    )
                    d_fails = (
                        d_fwd_ned is not None
                        and d_fwd_sned is not None
                        and _is_failed_forward_fit(d_fwd_ned, d_fwd_sned)
                    )
                    d_replaced = _lineage_replaced_superclade(
                        ext_rf.taxon_id, shared_cg_id, cid
                    )

                    # Do NOT accuse C if D itself provably skipped its own branch rule while C did not fail above!
                    if d_skipped_rules and not c_fails_above:
                        continue

                    # Do NOT accuse C if D itself is the clear borrower (D replaced its superclade
                    # and fails parent(D), while C did not replace its superclade).
                    if d_fails and d_replaced and not c_replaced and not d_regular:
                        continue

                    if same_disjunct_cluster:
                        # On disjunct {C, D} cluster, require at least one clear directional signal:
                        # C fails above OR (C replaced superclade & D did not) OR (D regular & C replaced)
                        # OR (C replaced superclade & C failed regularity against committed ancestor(s),
                        # covering innovation-then-borrowing pairs where both C and D replaced superclades).
                        if not (
                            c_fails_above
                            or (c_replaced and not d_replaced)
                            or (c_replaced and d_regular)
                            or (c_replaced and bool(anc_order_above))
                        ):
                            continue

                    cand_hit = (
                        best_pair_ned,
                        ext_rf,
                        best_pair_cap,
                        d_regular,
                        same_disjunct_cluster,
                        d_fails,
                        d_replaced,
                        bool(d_skipped_rules),
                    )
                    # Prefer genuinely close regular donors first, then disjunct-cluster donors,
                    # then smallest donor NED — preventing distant unrelated d_regular forms from
                    # shadowing exact disjunct donors!
                    cand_key = (
                        0 if (d_regular and best_pair_ned <= 0.08) else 1,
                        0 if same_disjunct_cluster else 1,
                        best_pair_ned,
                        0 if d_regular else 1,
                        ext_rf.form_id,
                    )
                    if best_donor_hit is None or cand_key < best_donor_hit[0]:
                        best_donor_hit = (cand_key, cand_hit)

                if best_donor_hit is None:
                    # External-substrate subclade fallback: when C fails derivation from above
                    # and carries a clade-exclusive rare exotic segment absent everywhere outside C,
                    # surface C as an EXT_SUBSTRATE subclade loan candidate.
                    if c_fails_above and c_projs:
                        max_clade_sub_forms = max(2, int(round(0.04 * n_concepts)))
                        non_c_leaves = all_leaf_set - c_leaves
                        clade_seg_hits: Counter[str] = Counter()
                        for cf in c_forms:
                            cf_segs = {
                                cleaned
                                for tok in cf.phonetic_segments
                                if (cleaned := strip_stress_marks(tok))
                            }
                            clade_seg_hits.update(cf_segs)
                        exotic_clade_segs = sorted(
                            seg
                            for seg, leaf_cnt in clade_seg_hits.items()
                            if leaf_cnt >= 2
                            and all(
                                taxon_seg_form_counts[ot].get(seg, 0) == 0
                                for ot in non_c_leaves
                            )
                            and all(
                                taxon_seg_form_counts[lt].get(seg, 0) <= max_clade_sub_forms
                                for lt in c_leaves
                            )
                        )
                        if exotic_clade_segs:
                            co_fids = tuple(sorted(rf.form_id for rf in c_forms))
                            rep_rf = c_forms[0]
                            rep_proj = next(
                                (item for item in c_projs if item[0].form_id == rep_rf.form_id),
                                None,
                            )
                            rep_pred = rep_proj[2] if rep_proj is not None else None
                            rep_fwd_ned = rep_proj[3] if rep_proj is not None else None
                            rep_anc = (
                                rep_proj[1]
                                if rep_proj is not None
                                else snap.nodes[clade_id].parent_id
                            )
                            other_all = [o for o in c_all_forms if o.taxon_id not in c_leaves]
                            mean_pmi = (
                                round(
                                    sum(
                                        scorer.score_forms(rep_rf.form_id, o.form_id)
                                        for o in other_all
                                    )
                                    / float(len(other_all)),
                                    6,
                                )
                                if other_all
                                else 0.0
                            )
                            sub_reason = (
                                f"monophyletic subclade external-substrate loan candidate on {clade_id} "
                                f"(co_recipients={list(co_fids)}); failed derivation from {rep_anc} "
                                f"(NED={(rep_fwd_ned or 0.35):.2f}); clade-exclusive rare exotic segment(s): "
                                f"{exotic_clade_segs[:4]}; call check_loan_stratum / "
                                f"mark_borrowing(recipient_node_id={clade_id!r}, donor='EXT_SUBSTRATE')"
                            )
                            tier1a_by_clade[clade_id].append(
                                (
                                    c_replaced,
                                    (0.25, -(rep_fwd_ned or 0.5), cid, rep_rf.form_id),
                                    ClusterOutlierCandidate(
                                        concept_id=cid,
                                        cluster_id=shared_cg_id or cid,
                                        form_id=rep_rf.form_id,
                                        taxon_id=rep_rf.taxon_id,
                                        segments=rep_rf.phonetic_segments,
                                        mean_cluster_pmi=mean_pmi,
                                        forward_predicted_segments=rep_pred,
                                        forward_feature_ned=rep_fwd_ned,
                                        recommended_action="check_loan_stratum",
                                        inferred_recipient_clade=clade_id,
                                        co_recipient_form_ids=co_fids,
                                        reason=sub_reason,
                                    ),
                                )
                            )
                            emitted_outlier_fids.update(co_fids)
                    continue

                _, (
                    d_ned,
                    donor_rf,
                    d_cap,
                    d_regular,
                    is_disjunct,
                    d_fails,
                    d_replaced,
                    d_skipped,
                ) = best_donor_hit
                # Protect regular/genealogically-supported donor D from false outlier accusation,
                # without silently hiding a donor that fails its own parent derivation or
                # provably skipped an active branch rule!
                if (
                    is_disjunct
                    and not d_skipped
                    and (d_regular or (c_replaced and not d_fails and not d_replaced))
                ):
                    for ext_rf in ext_forms:
                        ext_cg_obj = form_to_cluster.get(ext_rf.form_id)
                        if (
                            ext_cg_obj is not None
                            and ext_cg_obj.cluster_id == shared_cg_id
                        ):
                            if ext_rf.form_id == donor_rf.form_id:
                                protected_donor_fids.add(ext_rf.form_id)
                            else:
                                ext_proj = _project_from_nearest_ancestor(ext_rf.taxon_id, cid)
                                if not _provably_skipped_branch_rules(
                                    ext_proj,
                                    ext_rf.phonetic_segments,
                                    ext_rf.taxon_id,
                                    cid,
                                    ext_rf.form_id,
                                ):
                                    protected_donor_fids.add(ext_rf.form_id)

                co_fids = tuple(sorted(rf.form_id for rf in c_forms))
                rep_rf = c_forms[0]
                rep_proj = next((item for item in c_projs if item[0].form_id == rep_rf.form_id), None)
                rep_pred = rep_proj[2] if rep_proj is not None else None
                rep_fwd_ned = rep_proj[3] if rep_proj is not None else None
                rep_fwd_sned = rep_proj[4] if rep_proj is not None else None
                rep_anc = rep_proj[1] if rep_proj is not None else snap.nodes[clade_id].parent_id
                other_all = [o for o in c_all_forms if o.taxon_id not in c_leaves]
                mean_pmi = (
                    round(
                        sum(scorer.score_forms(rep_rf.form_id, o.form_id) for o in other_all)
                        / float(len(other_all)),
                        6,
                    )
                    if other_all
                    else 0.0
                )
                reason_parts = [
                    f"monophyletic subclade loan candidate on {clade_id} "
                    f"(co_recipients={list(co_fids)})"
                ]
                if rep_pred is not None and rep_fwd_ned is not None:
                    if rep_fwd_ned >= OUTLIER_FORWARD_NED_THRESHOLD:
                        reason_parts.append(
                            f"failed derivation from {rep_anc} above {clade_id} "
                            f"(predicted '{''.join(rep_pred)}' vs observed "
                            f"'{''.join(rep_rf.phonetic_segments)}', NED={rep_fwd_ned:.2f})"
                        )
                    elif rep_fwd_sned is not None and _is_failed_forward_fit(
                        rep_fwd_ned, rep_fwd_sned
                    ):
                        reason_parts.append(
                            f"segmental derivation mismatch from {rep_anc} above {clade_id} "
                            f"(predicted '{''.join(rep_pred)}' vs observed "
                            f"'{''.join(rep_rf.phonetic_segments)}', "
                            f"feature_NED={rep_fwd_ned:.2f}, seg_NED={rep_fwd_sned:.2f})"
                        )
                if c_replaced:
                    reason_parts.append(
                        f"{clade_id}'s sisters inside {snap.nodes[clade_id].parent_id} retain a "
                        "native cluster shared with outgroups"
                    )
                cmp = "<=" if d_ned <= d_cap else ">"
                reason_parts.append(
                    f"corroborated by external donor {donor_rf.taxon_id}:{donor_rf.form_id} "
                    f"'{''.join(donor_rf.phonetic_segments)}' (NED={d_ned:.2f} {cmp} cap={d_cap:.2f}"
                    + (", admitted via same disjunct cluster" if d_ned > d_cap else "")
                    + (", regular in donor lineage" if d_regular else "")
                    + f"); call check_loan_stratum / mark_borrowing(recipient_node_id={clade_id!r}, donor={donor_rf.taxon_id!r})"
                )
                tier1a_by_clade[clade_id].append(
                    (
                        bool(c_replaced and is_disjunct),
                        (d_ned, -(rep_fwd_ned or 0.5), cid, rep_rf.form_id),
                        ClusterOutlierCandidate(
                            concept_id=cid,
                            cluster_id=shared_cg_id or cid,
                            form_id=rep_rf.form_id,
                            taxon_id=rep_rf.taxon_id,
                            segments=rep_rf.phonetic_segments,
                            mean_cluster_pmi=mean_pmi,
                            forward_predicted_segments=rep_pred,
                            forward_feature_ned=rep_fwd_ned,
                            recommended_action="check_loan_stratum",
                            inferred_recipient_clade=clade_id,
                            co_recipient_form_ids=co_fids,
                            reason="; ".join(reason_parts),
                        ),
                    )
                )
                emitted_outlier_fids.update(co_fids)

    # Round-robin global cap on unreplaced Tier-1a subclade hits (global_cap = max(3, limit // 4),
    # per-clade cap <= 2 when >= 2 clades have unreplaced hits, or min(global_cap, 5) when 1 clade)
    # plus a global cap on proven-replaced / EXT_SUBSTRATE Tier-1a hits (max(4, (limit * 3) // 5))
    # so systemic clade drift or a mis-rooted tree cannot starve Tier-1b single-leaf loans.
    global_unreplaced_cap = max(3, limit // 4)
    global_proven_cap = max(4, (limit * 3) // 5)

    proven_by_clade: dict[str, list[tuple[tuple[Any, ...], ClusterOutlierCandidate]]] = {}
    unreplaced_by_clade: dict[str, list[tuple[tuple[Any, ...], ClusterOutlierCandidate]]] = {}
    for clade_id, clade_items in tier1a_by_clade.items():
        p_items = sorted(
            (
                (sub_key, cand_obj)
                for is_rep, sub_key, cand_obj in clade_items
                if is_rep or "EXT_SUBSTRATE" in cand_obj.reason
            ),
            key=lambda x: x[0],
        )
        u_items = sorted(
            (
                (sub_key, cand_obj)
                for is_rep, sub_key, cand_obj in clade_items
                if not is_rep and "EXT_SUBSTRATE" not in cand_obj.reason
            ),
            key=lambda x: x[0],
        )
        if p_items:
            proven_by_clade[clade_id] = p_items
        if u_items:
            unreplaced_by_clade[clade_id] = u_items

    # 1. Distribute proven-replaced Tier-1a round-robin up to global_proven_cap.
    proven_clade_order = sorted(
        proven_by_clade, key=lambda cid_k: (proven_by_clade[cid_k][0][0], cid_k)
    )
    proven_promoted_idx: dict[str, set[int]] = {cid_k: set() for cid_k in proven_clade_order}
    proven_kept = 0
    if proven_clade_order:
        max_p_len = max(len(proven_by_clade[c]) for c in proven_clade_order)
        for rnd in range(max_p_len):
            if proven_kept >= global_proven_cap:
                break
            for cid_k in proven_clade_order:
                if proven_kept >= global_proven_cap:
                    break
                if rnd < len(proven_by_clade[cid_k]):
                    proven_promoted_idx[cid_k].add(rnd)
                    proven_kept += 1
    for cid_k, p_items in proven_by_clade.items():
        kept_set = proven_promoted_idx[cid_k]
        for idx_p, (sub_key, cand_obj) in enumerate(p_items):
            tier_sub = 0 if idx_p in kept_set else 2
            outliers_raw.append(((1, tier_sub, *sub_key), cand_obj))

    # 2. Distribute unreplaced Tier-1a round-robin up to global_unreplaced_cap.
    unrep_clade_order = sorted(
        unreplaced_by_clade, key=lambda cid_k: (unreplaced_by_clade[cid_k][0][0], cid_k)
    )
    per_clade_unrep_cap = (
        min(global_unreplaced_cap, 5)
        if len(unrep_clade_order) == 1
        else 2
    )
    unrep_promoted_idx: dict[str, set[int]] = {cid_k: set() for cid_k in unrep_clade_order}
    unrep_kept = 0
    for rnd in range(per_clade_unrep_cap):
        if unrep_kept >= global_unreplaced_cap:
            break
        for cid_k in unrep_clade_order:
            if unrep_kept >= global_unreplaced_cap:
                break
            if rnd < len(unreplaced_by_clade[cid_k]):
                unrep_promoted_idx[cid_k].add(rnd)
                unrep_kept += 1
    for cid_k, u_items in unreplaced_by_clade.items():
        kept_set = unrep_promoted_idx[cid_k]
        for idx_u, (sub_key, cand_obj) in enumerate(u_items):
            tier_sub = 0 if idx_u in kept_set else 2
            outliers_raw.append(((1, tier_sub, *sub_key), cand_obj))

    # (b.1) Tier 0 — Corpus-scaled per-taxon asymmetric donor-phoneme loan signal:
    # runs FIRST so Tier-0 donor-phoneme signals are never shadowed by cluster scans.
    max_rec_forms = max(1, int(round(0.025 * n_concepts)))
    max_rec_toks = max(2, int(round(0.035 * n_concepts)))
    min_donor_toks = max(4, int(round(0.06 * n_concepts)))
    max_rec_freq = 0.018
    min_donor_freq = 0.025
    min_freq_ratio = 6.0

    for m in sorted(by_fid.values(), key=lambda x: x.form_id):
        if (
            m.concept_id not in target_set
            or m.form_id in emitted_outlier_fids
            or m.form_id in protected_donor_fids
        ):
            continue
        m_phon = m.phonetic_segments
        m_phon_norm = tuple(
            cleaned
            for tok in m_phon
            if (cleaned := strip_stress_marks(tok))
        )
        rec_total = taxon_total_tokens.get(m.taxon_id, 0)
        if not m_phon_norm or rec_total <= 0:
            continue
        same_concept_others = [
            other
            for other in by_concept.get(m.concept_id, [])
            if other.taxon_id != m.taxon_id and other.phonetic_segments
        ]
        if not same_concept_others:
            continue

        m_all_anc_projs: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] | None = None
        m_fails_nearest_anc: bool | None = None
        m_anc_proto_segs: set[str] | None = None
        m_fned_dir: float | None = None
        m_comp_root: tuple[Any, ...] | None = None
        m_dir_ready = False

        def _ensure_m_anc_projs() -> tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...]:
            nonlocal m_all_anc_projs
            if m_all_anc_projs is None:
                m_all_anc_projs = _project_from_all_ancestors(m.taxon_id, m.concept_id)
            return m_all_anc_projs

        def _ensure_m_sprachbund_info() -> tuple[bool, set[str]]:
            nonlocal m_fails_nearest_anc, m_anc_proto_segs
            if m_fails_nearest_anc is None or m_anc_proto_segs is None:
                projs = _ensure_m_anc_projs()
                nearest = projs[0] if projs else None
                m_fails_nearest_anc = bool(
                    nearest is not None
                    and (
                        _is_failed_forward_fit(
                            _stress_adjusted_fned(nearest[2], m_phon),
                            _segmental_ned(nearest[2], m_phon),
                        )
                        or bool(
                            _provably_skipped_branch_rules(
                                nearest, m_phon, m.taxon_id, m.concept_id, m.form_id
                            )
                        )
                    )
                )
                segs_acc: set[str] = set()
                for _aid, p_segs, pred_p, _apps in projs:
                    for tok in (*p_segs, *pred_p):
                        cleaned_tok = strip_stress_marks(tok)
                        if cleaned_tok and cleaned_tok not in MORPHOLOGICAL_BOUNDARY_TOKENS:
                            segs_acc.add(cleaned_tok)
                m_anc_proto_segs = segs_acc
            return m_fails_nearest_anc, m_anc_proto_segs

        def _ensure_m_dir_info() -> tuple[float | None, tuple[Any, ...]]:
            nonlocal m_fned_dir, m_comp_root, m_dir_ready
            if not m_dir_ready:
                projs = _ensure_m_anc_projs()
                dir_proj = next((p for p in projs if p[0] == "Root"), projs[0] if projs else None)
                m_fned_dir = (
                    _stress_adjusted_fned(dir_proj[2], m_phon)
                    if dir_proj is not None
                    else None
                )
                m_path_root = _lineage_path(snap, "Root", m.taxon_id)
                m_comp_root = _compiled_path_rules(m_path_root) if m_path_root else ()
                m_dir_ready = True
            return m_fned_dir, m_comp_root or ()

        best_asym: (
            tuple[float, int, str, int, int, float, ResolvedNodeForm, int, float, bool] | None
        ) = None
        for seg in dict.fromkeys(m_phon_norm):
            rec_forms = taxon_seg_form_counts[m.taxon_id].get(seg, 0)
            rec_toks = taxon_seg_token_counts[m.taxon_id].get(seg, 0)
            rec_freq = rec_toks / float(rec_total)
            passes_strict = (
                rec_forms <= max_rec_forms
                and rec_toks <= max_rec_toks
                and rec_freq <= max_rec_freq
            )
            passes_sprachbund = not passes_strict and rec_freq <= 0.05
            if not (passes_strict or passes_sprachbund):
                continue
            for donor_rf in same_concept_others:
                d_tid = donor_rf.taxon_id
                d_total = taxon_total_tokens.get(d_tid, 0)
                if d_total <= 0:
                    continue
                d_toks = taxon_seg_token_counts[d_tid].get(seg, 0)
                d_freq = d_toks / float(d_total)
                req_ratio = min_freq_ratio if passes_strict else 4.0
                req_p = 0.065 if passes_strict else 0.01
                if not (
                    d_toks >= min_donor_toks
                    and d_freq >= min_donor_freq
                    and (d_freq / max(rec_freq, 1e-9)) >= req_ratio
                ):
                    continue
                donor_phon_norm = tuple(
                    cleaned
                    for tok in donor_rf.phonetic_segments
                    if (cleaned := strip_stress_marks(tok))
                )
                # Strictly require donor's form in this concept to actually contain seg!
                if not donor_phon_norm or seg not in donor_phon_norm:
                    continue
                p_enrich = _fisher_one_sided_enrichment(
                    d_toks,
                    d_total - d_toks,
                    rec_toks,
                    rec_total - rec_toks,
                )
                if p_enrich > req_p:
                    continue
                d_ned = round(sequence_feature_ned(m_phon_norm, donor_phon_norm), 6)
                if d_ned > 0.15:
                    continue
                if passes_sprachbund:
                    if _segmental_ned(m_phon_norm, donor_phon_norm) > 0.34:
                        continue
                    fails_near, anc_segs = _ensure_m_sprachbund_info()
                    if not (fails_near and seg not in anc_segs):
                        continue

                # Bidirectional donor-vs-recipient direction guard: do not accuse m as borrowing
                # from donor_rf when donor_rf itself violates its own branch rules or fails its
                # ancestor cascade strictly worse than m!
                m_fned_cur, m_comp_cur = _ensure_m_dir_info()
                d_all_projs = _project_from_all_ancestors(d_tid, m.concept_id)
                d_near_proj = d_all_projs[0] if d_all_projs else None
                if passes_sprachbund and d_near_proj is not None:
                    d_near_fned = _stress_adjusted_fned(
                        d_near_proj[2], donor_rf.phonetic_segments
                    )
                    d_near_sned = _segmental_ned(
                        d_near_proj[2], donor_rf.phonetic_segments
                    )
                    if _is_failed_forward_fit(d_near_fned, d_near_sned):
                        continue
                d_dir_proj = next(
                    (p for p in d_all_projs if p[0] == "Root"),
                    d_near_proj,
                )
                d_fned_dir = (
                    _stress_adjusted_fned(d_dir_proj[2], donor_rf.phonetic_segments)
                    if d_dir_proj is not None
                    else None
                )
                d_path_root = _lineage_path(snap, "Root", d_tid)
                d_comp_root = _compiled_path_rules(d_path_root) if d_path_root else ()
                m_skips_own = bool(
                    m_comp_cur
                    and _stress_adjusted_fned(
                        tuple(
                            t
                            for t in engine.apply_cascade(
                                m_comp_cur,
                                donor_rf.phonetic_segments,
                                concept_id=m.concept_id,
                            ).predicted_segments
                            if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                        ),
                        m_phon,
                    )
                    > d_ned + 0.01
                )
                d_skips_own = bool(
                    d_comp_root
                    and _stress_adjusted_fned(
                        tuple(
                            t
                            for t in engine.apply_cascade(
                                d_comp_root, m_phon, concept_id=m.concept_id
                            ).predicted_segments
                            if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                        ),
                        donor_rf.phonetic_segments,
                    )
                    > d_ned + 0.01
                )
                if (d_skips_own and not m_skips_own) or (
                    d_fned_dir is not None
                    and m_fned_cur is not None
                    and d_fned_dir >= m_fned_cur + 0.10
                    and not m_skips_own
                ):
                    continue

                cand_tuple = (
                    d_ned,
                    -d_toks,
                    seg,
                    rec_forms,
                    rec_toks,
                    rec_freq,
                    donor_rf,
                    d_toks,
                    d_freq,
                    passes_sprachbund,
                )
                if best_asym is None or (
                    cand_tuple[0],
                    cand_tuple[1],
                    cand_tuple[2],
                    cand_tuple[6].form_id,
                ) < (
                    best_asym[0],
                    best_asym[1],
                    best_asym[2],
                    best_asym[6].form_id,
                ):
                    best_asym = cand_tuple

        if best_asym is None:
            continue

        # Multi-ancestor stress-stripped exact-segmental suppression (Fix 2): if EVERY
        # committed ancestor above m.taxon_id derives m_phon with exact seg_ned == 0.0 and
        # stress-stripped feature_ned <= 0.03 (preserving unexplained single-phoneme loans
        # with seg_ned > 0 such as Case B!), suppress already-solved native retentions.
        committed_anc_projs = [
            item
            for item in _ensure_m_anc_projs()
            if item[0] in snap.node_proto_lexicons
        ]
        if committed_anc_projs and all(
            _segmental_ned(pred_p, m_phon) == 0.0
            and round(
                sequence_feature_ned(
                    tuple(c for tok in pred_p if (c := strip_stress_marks(tok))),
                    m_phon_norm,
                ),
                6,
            )
            <= 0.03
            for _aid, _ps, pred_p, _apps in committed_anc_projs
        ):
            corroborated_native = any(aid == "Root" for aid, *_ in committed_anc_projs)
            if not corroborated_native:
                nearest_aid = committed_anc_projs[0][0]
                for sib_tid in workspace.descendant_leaves(nearest_aid):
                    if sib_tid == m.taxon_id:
                        continue
                    sib_forms = by_taxon_concept.get(sib_tid, {}).get(m.concept_id, ())
                    if not sib_forms:
                        continue
                    sib_match = next(
                        (
                            item
                            for item in _project_from_all_ancestors(sib_tid, m.concept_id)
                            if item[0] == nearest_aid
                        ),
                        None,
                    )
                    if sib_match is None:
                        continue
                    sib_pred = sib_match[2]
                    if any(
                        srf.phonetic_segments
                        and _is_regular_forward_fit(
                            round(sequence_feature_ned(sib_pred, srf.phonetic_segments), 6),
                            _segmental_ned(sib_pred, srf.phonetic_segments),
                        )
                        for srf in sib_forms
                    ):
                        corroborated_native = True
                        break
            if corroborated_native:
                continue

        d_ned, _, seg, rec_forms, rec_toks, rec_freq, donor_rf, d_toks, d_freq, via_sprachbund = best_asym
        cg_m = form_to_cluster.get(m.form_id)
        cg_id = cg_m.cluster_id if cg_m is not None else m.concept_id
        other_for_pmi = (
            [by_fid[fid] for fid in cg_m.form_ids if fid in by_fid and fid != m.form_id]
            if cg_m is not None
            else []
        ) or same_concept_others
        mean_pmi = (
            round(
                sum(scorer.score_forms(m.form_id, o.form_id) for o in other_for_pmi)
                / float(len(other_for_pmi)),
                6,
            )
            if other_for_pmi
            else 0.0
        )
        proj = _project_from_nearest_ancestor(m.taxon_id, m.concept_id)
        pred_segs = proj[2] if proj is not None else None
        fwd_ned = (
            round(sequence_feature_ned(pred_segs, m_phon), 6)
            if pred_segs is not None
            else None
        )
        signal_prefix = (
            "sprachbund donor-phoneme enrichment loan signal"
            if via_sprachbund
            else "asymmetric donor-phoneme loan signal"
        )
        asym_reason = (
            f"{signal_prefix} on '{seg}': occurs in {rec_forms} form(s) "
            f"({rec_toks} tok, {100.0 * rec_freq:.2f}%) in {m.taxon_id} vs "
            f"{d_toks} tok ({100.0 * d_freq:.2f}%) in donor {donor_rf.taxon_id}, "
            f"matching {donor_rf.form_id} '{''.join(donor_rf.phonetic_segments)}' "
            f"at NED={d_ned:.3f}"
        )
        outliers_raw.append(
            (
                (0, 0, d_ned, -float(d_toks), m.concept_id, m.form_id),
                ClusterOutlierCandidate(
                    concept_id=m.concept_id,
                    cluster_id=cg_id,
                    form_id=m.form_id,
                    taxon_id=m.taxon_id,
                    segments=m_phon,
                    mean_cluster_pmi=mean_pmi,
                    forward_predicted_segments=pred_segs,
                    forward_feature_ned=fwd_ned,
                    recommended_action="check_loan_stratum",
                    reason=asym_reason,
                ),
            )
        )
        emitted_outlier_fids.add(m.form_id)

    # (b.2) Cognate-cluster forward-derivation & PMI outlier scan (Tiers 1b, 2, 3)
    anc_fails_root_cache: dict[tuple[str, str], bool] = {}

    def _ancestor_fails_root(anc_id: str, proj_cid: str) -> bool:
        if anc_id == "Root":
            return False
        ck = (anc_id, proj_cid)
        cached = anc_fails_root_cache.get(ck)
        if cached is not None:
            return cached
        root_segs = proto_by_node.get("Root", {}).get(proj_cid)
        anc_segs = proto_by_node.get(anc_id, {}).get(proj_cid)
        if not root_segs or not anc_segs:
            anc_fails_root_cache[ck] = False
            return False
        r_path = _lineage_path(snap, "Root", anc_id)
        if r_path is None:
            anc_fails_root_cache[ck] = False
            return False
        r_comp = _compiled_path_rules(r_path)
        tr = engine.apply_cascade(r_comp, root_segs, concept_id=proj_cid)
        pred_anc = tuple(
            t for t in tr.predicted_segments if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
        )
        obs_anc = tuple(
            t for t in anc_segs if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
        )
        fails = _is_failed_forward_fit(
            _stress_adjusted_fned(pred_anc, obs_anc),
            _segmental_ned(pred_anc, obs_anc),
        )
        anc_fails_root_cache[ck] = fails
        return fails

    def _best_member_projection(
        m: ResolvedNodeForm,
        cluster_concept_id: str,
    ) -> tuple[
        tuple[str, ...],
        float,
        float,
        tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]],
        bool,
    ] | None:
        """Project ``m`` on ``m.concept_id`` (and ``cluster_concept_id`` when different).

        Also checks ``Root`` when the nearest ancestor derives ``m`` cleanly yet itself
        fails ``Root`` derivation (exposing clade-absorbed loans). Returns
        ``(pred_phon, feature_ned, segmental_ned, raw_proj, failed_nearest)``.
        """
        concept_candidates = (
            (m.concept_id,)
            if m.concept_id == cluster_concept_id
            else (m.concept_id, cluster_concept_id)
        )
        best: tuple[
            tuple[str, ...],
            float,
            float,
            tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]],
            bool,
        ] | None = None
        for proj_cid in concept_candidates:
            all_projs = _project_from_all_ancestors(m.taxon_id, proj_cid)
            if not all_projs:
                continue
            proj = all_projs[0]
            anc_id, _, pred_phon_cand, _ = proj
            f_ned_cand = _stress_adjusted_fned(pred_phon_cand, m.phonetic_segments)
            s_ned_cand = _segmental_ned(pred_phon_cand, m.phonetic_segments)
            failed_nearest = _is_failed_forward_fit(f_ned_cand, s_ned_cand)
            if (
                anc_id != "Root"
                and _is_regular_forward_fit(f_ned_cand, s_ned_cand)
                and _ancestor_fails_root(anc_id, proj_cid)
            ):
                root_proj = next((p for p in all_projs if p[0] == "Root"), None)
                if root_proj is not None:
                    r_pred = root_proj[2]
                    r_fned = _stress_adjusted_fned(r_pred, m.phonetic_segments)
                    r_sned = _segmental_ned(r_pred, m.phonetic_segments)
                    if _is_failed_forward_fit(r_fned, r_sned):
                        proj = root_proj
                        pred_phon_cand = r_pred
                        f_ned_cand = r_fned
                        s_ned_cand = r_sned
            if best is None or (f_ned_cand, s_ned_cand) < (best[1], best[2]):
                best = (pred_phon_cand, f_ned_cand, s_ned_cand, proj, failed_nearest)
        return best

    def _detect_rule_skipping_internal_loan(
        m: ResolvedNodeForm,
        raw_proj: tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]],
        fwd_ned: float,
        fwd_sned: float,
        m_cluster: CognateClusterState | None,
    ) -> tuple[float, ResolvedNodeForm, tuple[str, ...]] | None:
        """Detect 1-rule-skipping same-etymon internal loans (0 < fwd_ned < 0.30, seg_ned > 0)
        matching a non-sister regular donor at d_ned < 0.5 * fwd_ned."""
        if not (0.0 < fwd_ned < OUTLIER_FORWARD_NED_THRESHOLD and fwd_sned > 0.0):
            return None
        skipped_rules = _provably_skipped_branch_rules(
            raw_proj, m.phonetic_segments, m.taxon_id, m.concept_id, m.form_id
        )
        if not skipped_rules:
            # Also check higher committed ancestors (e.g., clade-level rule on Root->N1
            # skipped by leaf L1 even when N1->L1 itself has 0 rules!).
            for anc_proj in _project_from_all_ancestors(m.taxon_id, m.concept_id):
                if anc_proj[0] == raw_proj[0]:
                    continue
                skipped_rules = _provably_skipped_branch_rules(
                    anc_proj, m.phonetic_segments, m.taxon_id, m.concept_id, m.form_id
                )
                if skipped_rules:
                    break
        if not skipped_rules:
            return None
        m_norm = tuple(
            c for tok in m.phonetic_segments if (c := strip_stress_marks(tok))
        )
        best_hit: tuple[float, ResolvedNodeForm, tuple[str, ...]] | None = None
        for other in by_concept.get(m.concept_id, ()):
            if other.taxon_id == m.taxon_id or not other.phonetic_segments:
                continue
            if _is_direct_sister(m.taxon_id, other.taxon_id):
                continue
            if _should_skip_semantic_shift_sister(
                m, m_cluster, other_taxon_id=other.taxon_id, other_form=other
            ):
                continue
            o_norm = tuple(
                c for tok in other.phonetic_segments if (c := strip_stress_marks(tok))
            )
            d_ned = round(sequence_feature_ned(m_norm, o_norm), 6)
            if d_ned >= 0.5 * fwd_ned:
                continue
            if _segmental_ned(m_norm, o_norm) > 0.34:
                continue
            # Require donor D to be regular in its own lineage (no skipped rules).
            d_proj = _project_from_nearest_ancestor(other.taxon_id, m.concept_id)
            if d_proj is not None:
                d_fned = _stress_adjusted_fned(d_proj[2], other.phonetic_segments)
                d_sned = _segmental_ned(d_proj[2], other.phonetic_segments)
                if not _is_regular_forward_fit(d_fned, d_sned):
                    continue
                if _provably_skipped_branch_rules(
                    d_proj, other.phonetic_segments, other.taxon_id, m.concept_id, other.form_id
                ):
                    continue
            if best_hit is None or (d_ned, other.form_id) < (
                best_hit[0],
                best_hit[1].form_id,
            ):
                best_hit = (d_ned, other, skipped_rules)
        return best_hit

    for cg in sorted(snap.cognate_clusters.values(), key=lambda x: x.cluster_id):
        if cg.concept_id not in target_set:
            continue
        members = [by_fid[fid] for fid in cg.form_ids if fid in by_fid]
        if not members:
            continue
        if len(members) == 1:
            m = members[0]
            if m.form_id in emitted_outlier_fids or m.form_id in protected_donor_fids:
                continue
            best_proj = _best_member_projection(m, cg.concept_id)
            if best_proj is None:
                continue
            pred_phon, fwd_ned, fwd_sned, raw_proj, _failed_nearest = best_proj
            if not _is_failed_forward_fit(fwd_ned, fwd_sned):
                rs_hit = _detect_rule_skipping_internal_loan(
                    m, raw_proj, fwd_ned, fwd_sned, cg
                )
                if rs_hit is not None:
                    d_ned, donor_rf, skipped_rids = rs_hit
                    other_concept_forms = [
                        o for o in by_concept.get(cg.concept_id, []) if o.form_id != m.form_id
                    ]
                    mean_pmi = (
                        round(
                            sum(
                                scorer.score_forms(m.form_id, o.form_id)
                                for o in other_concept_forms
                            )
                            / float(len(other_concept_forms)),
                            6,
                        )
                        if other_concept_forms
                        else 0.0
                    )
                    outliers_raw.append(
                        (
                            (1, 1, d_ned, -fwd_ned, cg.concept_id, m.form_id),
                            ClusterOutlierCandidate(
                                concept_id=cg.concept_id,
                                cluster_id=cg.cluster_id,
                                form_id=m.form_id,
                                taxon_id=m.taxon_id,
                                segments=m.phonetic_segments,
                                mean_cluster_pmi=mean_pmi,
                                forward_predicted_segments=pred_phon,
                                forward_feature_ned=fwd_ned,
                                recommended_action="check_loan_stratum",
                                reason=(
                                    f"rule-skipping internal loan candidate: skipped active branch "
                                    f"rule(s) {list(skipped_rids)} (predicted '{''.join(pred_phon)}' "
                                    f"vs observed '{''.join(m.phonetic_segments)}', fwd_NED={fwd_ned:.3f}) "
                                    f"while matching non-sister regular donor "
                                    f"{donor_rf.taxon_id}:{donor_rf.form_id} "
                                    f"'{''.join(donor_rf.phonetic_segments)}' at NED={d_ned:.3f}"
                                ),
                            ),
                        )
                    )
                    emitted_outlier_fids.add(m.form_id)
                continue

            is_loan_candidate, donor_rank_ned, best_ext_ned, donor_reasons = (
                _evaluate_donor_corroboration(m, fwd_ned, fwd_sned=fwd_sned, m_cluster=cg)
            )
            other_concept_forms = [
                o for o in by_concept.get(cg.concept_id, []) if o.form_id != m.form_id
            ]
            mean_pmi = (
                round(
                    sum(scorer.score_forms(m.form_id, o.form_id) for o in other_concept_forms)
                    / float(len(other_concept_forms)),
                    6,
                )
                if other_concept_forms
                else 0.0
            )
            ned_detail = (
                f"NED={fwd_ned:.2f}"
                if fwd_ned >= OUTLIER_FORWARD_NED_THRESHOLD
                else f"feature_NED={fwd_ned:.2f}, seg_NED={fwd_sned:.2f}"
            )
            if is_loan_candidate:
                reasons = [
                    f"singleton cluster forward derivation mismatch (predicted '{''.join(pred_phon)}' vs "
                    f"observed '{''.join(m.phonetic_segments)}', {ned_detail})",
                    *donor_reasons,
                ]
                outliers_raw.append(
                    (
                        (1, 1, donor_rank_ned, -fwd_ned, cg.concept_id, m.form_id),
                        ClusterOutlierCandidate(
                            concept_id=cg.concept_id,
                            cluster_id=cg.cluster_id,
                            form_id=m.form_id,
                            taxon_id=m.taxon_id,
                            segments=m.phonetic_segments,
                            mean_cluster_pmi=mean_pmi,
                            forward_predicted_segments=pred_phon,
                            forward_feature_ned=fwd_ned,
                            recommended_action="check_loan_stratum",
                            reason="; ".join(reasons),
                        ),
                    )
                )
            else:
                non_loan_reason = (
                    f"singleton lexical replacement/innovation (predicted '{''.join(pred_phon)}' vs "
                    f"observed '{''.join(m.phonetic_segments)}', {ned_detail}); "
                    f"no close external donor witness (best_external_ned={best_ext_ned:.2f}); "
                    "keep separate as non-cognate lexical innovation via edit_cognate_clusters "
                    "rather than mark_borrowing"
                )
                outliers_raw.append(
                    (
                        (3, 0, mean_pmi, -fwd_ned, cg.concept_id, m.form_id),
                        ClusterOutlierCandidate(
                            concept_id=cg.concept_id,
                            cluster_id=cg.cluster_id,
                            form_id=m.form_id,
                            taxon_id=m.taxon_id,
                            segments=m.phonetic_segments,
                            mean_cluster_pmi=mean_pmi,
                            forward_predicted_segments=pred_phon,
                            forward_feature_ned=fwd_ned,
                            recommended_action="eject_false_cognate",
                            reason=non_loan_reason,
                        ),
                    )
                )
            emitted_outlier_fids.add(m.form_id)
            continue

        fwd_by_fid: dict[
            str,
            tuple[
                tuple[str, ...],
                float,
                float,
                tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]],
                bool,
            ],
        ] = {}
        for m in members:
            best_proj = _best_member_projection(m, cg.concept_id)
            if best_proj is not None:
                fwd_by_fid[m.form_id] = best_proj
        any_member_regular = (
            any(_is_regular_forward_fit(val[1], val[2]) for val in fwd_by_fid.values())
            if fwd_by_fid
            else True
        )

        for m in members:
            if m.form_id in emitted_outlier_fids or m.form_id in protected_donor_fids:
                continue
            others = [o for o in members if o.form_id != m.form_id]
            if not others:
                continue
            mean_pmi = round(
                sum(scorer.score_forms(m.form_id, o.form_id) for o in others) / float(len(others)),
                6,
            )
            pred_segs: tuple[str, ...] | None = None
            fwd_ned: float | None = None
            fwd_sned: float | None = None
            raw_proj_m: (
                tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None
            ) = None
            failed_nearest_m = False
            if m.form_id in fwd_by_fid:
                pred_segs, fwd_ned, fwd_sned, raw_proj_m, failed_nearest_m = fwd_by_fid[
                    m.form_id
                ]

            low_pmi = mean_pmi < OUTLIER_MAX_MEAN_PMI
            failed_fwd_m = (
                fwd_ned is not None
                and fwd_sned is not None
                and _is_failed_forward_fit(fwd_ned, fwd_sned)
            )
            bad_forward = failed_fwd_m and any_member_regular

            # Rule-skipping internal-loan detector on multi-member clusters (0 < fwd_ned < 0.30)
            if (
                not bad_forward
                and not low_pmi
                and raw_proj_m is not None
                and fwd_ned is not None
                and fwd_sned is not None
            ):
                rs_hit = _detect_rule_skipping_internal_loan(
                    m, raw_proj_m, fwd_ned, fwd_sned, cg
                )
                if rs_hit is not None:
                    d_ned, donor_rf, skipped_rids = rs_hit
                    outliers_raw.append(
                        (
                            (1, 1, d_ned, -fwd_ned, cg.concept_id, m.form_id),
                            ClusterOutlierCandidate(
                                concept_id=cg.concept_id,
                                cluster_id=cg.cluster_id,
                                form_id=m.form_id,
                                taxon_id=m.taxon_id,
                                segments=m.phonetic_segments,
                                mean_cluster_pmi=mean_pmi,
                                forward_predicted_segments=pred_segs,
                                forward_feature_ned=fwd_ned,
                                recommended_action="check_loan_stratum",
                                reason=(
                                    f"rule-skipping internal loan candidate: skipped active branch "
                                    f"rule(s) {list(skipped_rids)} (predicted '{''.join(pred_segs or ())}' "
                                    f"vs observed '{''.join(m.phonetic_segments)}', fwd_NED={fwd_ned:.3f}) "
                                    f"while matching non-sister regular donor "
                                    f"{donor_rf.taxon_id}:{donor_rf.form_id} "
                                    f"'{''.join(donor_rf.phonetic_segments)}' at NED={d_ned:.3f}"
                                ),
                            ),
                        )
                    )
                    emitted_outlier_fids.add(m.form_id)
                    continue

            # Failed multi-member cluster (not any_member_regular): evaluate non-sister peers
            # via bidirectional donor/rule-skipping asymmetry (strictly requiring seg_ned <= 0.50
            # or verified stratum match so unrelated false cognates stay eject_false_cognate!).
            if not (low_pmi or bad_forward):
                if failed_fwd_m and not any_member_regular and fwd_ned is not None:
                    close_peer_tids = sorted(
                        {
                            o.taxon_id
                            for o in others
                            if o.taxon_id != m.taxon_id
                            and not _is_direct_sister(m.taxon_id, o.taxon_id)
                            and _segmental_ned(m.phonetic_segments, o.phonetic_segments)
                            <= 0.50
                            and _stress_adjusted_fned(
                                m.phonetic_segments, o.phonetic_segments
                            )
                            <= 0.25
                        }
                    )
                    if close_peer_tids:
                        from cognate_reconstruction.workspace.contact import check_loan_stratum

                        peer_stratum = check_loan_stratum(
                            workspace,
                            form_id=m.form_id,
                            candidate_donor_ids=tuple(close_peer_tids),
                        )
                        top_p = (
                            peer_stratum.candidates[0]
                            if peer_stratum.candidates
                            else None
                        )
                        top_p_sned = (
                            _segmental_ned(
                                m.phonetic_segments,
                                top_p.predicted_recipient_segments,
                            )
                            if top_p is not None
                            else 1.0
                        )
                        is_asym_borrower = (
                            peer_stratum.direction_verdict == "forward_supported"
                            and peer_stratum.suggested_donor in close_peer_tids
                            and top_p is not None
                            and top_p.feature_ned <= 0.18
                            and top_p_sned <= 0.50
                        )
                        is_disjunct_contact = (
                            peer_stratum.direction_verdict == "ambiguous_symmetric"
                            and failed_nearest_m
                            and top_p is not None
                            and top_p.feature_ned <= 0.18
                            and top_p_sned <= 0.50
                        )
                        if is_asym_borrower or is_disjunct_contact:
                            assert top_p is not None
                            skipped_txt = (
                                f", skipped={list(top_p.recipient_rules_skipped)}"
                                if top_p.recipient_rules_skipped
                                else ""
                            )
                            outliers_raw.append(
                                (
                                    (1, 1, top_p.feature_ned, -fwd_ned, cg.concept_id, m.form_id),
                                    ClusterOutlierCandidate(
                                        concept_id=cg.concept_id,
                                        cluster_id=cg.cluster_id,
                                        form_id=m.form_id,
                                        taxon_id=m.taxon_id,
                                        segments=m.phonetic_segments,
                                        mean_cluster_pmi=mean_pmi,
                                        forward_predicted_segments=pred_segs,
                                        forward_feature_ned=fwd_ned,
                                        recommended_action="check_loan_stratum",
                                        reason=(
                                            f"non-Root cluster peer contact asymmetry "
                                            f"({peer_stratum.direction_verdict}; predicted "
                                            f"'{''.join(pred_segs or ())}' vs observed "
                                            f"'{''.join(m.phonetic_segments)}', fwd_NED={fwd_ned:.2f}); "
                                            f"peer donor={top_p.donor_id} (NED={top_p.feature_ned:.2f}{skipped_txt})"
                                        ),
                                    ),
                                )
                            )
                            emitted_outlier_fids.add(m.form_id)
                continue

            is_loan_candidate = False
            donor_rank_ned = 1.0
            donor_reasons: list[str] = []
            if bad_forward and fwd_ned is not None:
                is_loan_candidate, donor_rank_ned, _, donor_reasons = (
                    _evaluate_donor_corroboration(
                        m, fwd_ned, fwd_sned=fwd_sned, m_cluster=cg
                    )
                )

            rec_action: Literal["eject_false_cognate", "check_loan_stratum"] = (
                "check_loan_stratum" if is_loan_candidate else "eject_false_cognate"
            )
            reasons = []
            if low_pmi:
                reasons.append(f"low mean cluster LexStat-PMI ({mean_pmi:.2f} < {OUTLIER_MAX_MEAN_PMI:.2f})")
            if bad_forward and pred_segs is not None and fwd_ned is not None:
                ned_detail = (
                    f"NED={fwd_ned:.2f}"
                    if fwd_ned >= OUTLIER_FORWARD_NED_THRESHOLD
                    else f"feature_NED={fwd_ned:.2f}, seg_NED={fwd_sned:.2f}"
                )
                reasons.append(
                    f"forward derivation mismatch (predicted '{''.join(pred_segs)}' vs "
                    f"observed '{''.join(m.phonetic_segments)}', {ned_detail})"
                )
            reasons.extend(donor_reasons)
            sort_key = (
                (1, 1, donor_rank_ned, -(fwd_ned or 0.0), cg.concept_id, m.form_id)
                if is_loan_candidate
                else (2, 0, mean_pmi, -(fwd_ned or 0.0), cg.concept_id, m.form_id)
            )
            outliers_raw.append(
                (
                    sort_key,
                    ClusterOutlierCandidate(
                        concept_id=cg.concept_id,
                        cluster_id=cg.cluster_id,
                        form_id=m.form_id,
                        taxon_id=m.taxon_id,
                        segments=m.phonetic_segments,
                        mean_cluster_pmi=mean_pmi,
                        forward_predicted_segments=pred_segs,
                        forward_feature_ned=fwd_ned,
                        recommended_action=rec_action,
                        reason="; ".join(reasons),
                    ),
                )
            )
            emitted_outlier_fids.add(m.form_id)

    # (b.3) Multi-form external-substrate stratum promotion:
    # Promote uncorroborated anomalous forms that share a recurring non-inherited exotic
    # segment or alien consonant cluster absent from inherited family vocabulary, while
    # leaving native-phoneme coinages/compounds in Tier 2/3.
    def _cand_has_forward_mismatch(cand: ClusterOutlierCandidate) -> bool:
        if cand.forward_feature_ned is None:
            return False
        if cand.forward_feature_ned >= OUTLIER_FORWARD_NED_THRESHOLD:
            return True
        if cand.forward_predicted_segments is None:
            return False
        return _is_failed_forward_fit(
            cand.forward_feature_ned,
            _segmental_ned(cand.forward_predicted_segments, cand.segments),
        )

    fwd_mismatch_fids = {
        cand.form_id
        for _sk, cand in outliers_raw
        if _cand_has_forward_mismatch(cand)
    }

    # Identify multi-taxon clusters whose members ALL fail Root derivation so:
    # (1) their substrate phonemes/clusters never pollute inherited_fids / reg_segs_family, and
    # (2) multi-taxon (>= 2) substrate/wanderwort clusters can be promoted cleanly in b.3!
    root_failing_multi_clusters: list[
        tuple[CognateClusterState, list[tuple[ResolvedNodeForm, tuple[str, ...], float]]]
    ] = []
    root_failing_cluster_fids: set[str] = set()
    if "Root" in proto_by_node:
        for cg in sorted(snap.cognate_clusters.values(), key=lambda x: x.cluster_id):
            cg_members = [by_fid[fid] for fid in cg.form_ids if fid in by_fid]
            if len({rf.taxon_id for rf in cg_members}) < 2:
                continue
            member_root_fails: list[tuple[ResolvedNodeForm, tuple[str, ...], float]] = []
            all_checked_fail = True
            checked_any = False
            for rf in cg_members:
                r_projs = _project_from_all_ancestors(rf.taxon_id, cg.concept_id)
                r_proj = next((p for p in r_projs if p[0] == "Root"), None)
                if r_proj is None:
                    continue
                checked_any = True
                r_fned = _stress_adjusted_fned(r_proj[2], rf.phonetic_segments)
                r_sned = _segmental_ned(r_proj[2], rf.phonetic_segments)
                if _is_failed_forward_fit(r_fned, r_sned):
                    member_root_fails.append((rf, r_proj[2], r_fned))
                else:
                    all_checked_fail = False
                    break
            if checked_any and all_checked_fail and member_root_fails:
                root_failing_cluster_fids.update(rf.form_id for rf, _, _ in member_root_fails)
                if cg.concept_id in target_set:
                    root_failing_multi_clusters.append((cg, member_root_fails))

    if fwd_mismatch_fids or root_failing_multi_clusters:
        # Build inherited family baseline strictly from accepted multi-taxon cognate clusters
        # (excluding forward-mismatch outliers AND clusters failing Root derivation) so
        # singleton or multi-taxon substrate/wanderwort loans never pollute inherited phonemes.
        inherited_fids: set[str] = set()
        for cg in snap.cognate_clusters.values():
            cg_members = [by_fid[fid] for fid in cg.form_ids if fid in by_fid]
            if len({rf.taxon_id for rf in cg_members}) >= 2:
                for rf in cg_members:
                    if (
                        rf.form_id not in fwd_mismatch_fids
                        and rf.form_id not in root_failing_cluster_fids
                    ):
                        inherited_fids.add(rf.form_id)
        if not inherited_fids:
            inherited_fids = {
                fid
                for fid in by_fid
                if fid not in fwd_mismatch_fids and fid not in root_failing_cluster_fids
            }

        reg_segs_family: Counter[str] = Counter()
        reg_clusters_family: Counter[tuple[str, str]] = Counter()
        for fid in inherited_fids:
            p = tuple(
                c
                for tok in by_fid[fid].phonetic_segments
                if (c := strip_stress_marks(tok))
            )
            reg_segs_family.update(p)
            for idx in range(len(p) - 1):
                if is_consonant_segment(p[idx]) and is_consonant_segment(p[idx + 1]):
                    reg_clusters_family[(p[idx], p[idx + 1])] += 1

        # Group forward-mismatch anomalies without an intra-family donor match by taxon
        anom_indices_by_taxon: dict[str, list[int]] = defaultdict(list)
        for o_idx, (_sk, cand) in enumerate(outliers_raw):
            if (
                _cand_has_forward_mismatch(cand)
                and (
                    cand.recommended_action != "check_loan_stratum"
                    or "exotic/marginal singleton-taxon substrate" in cand.reason
                )
            ):
                anom_indices_by_taxon[cand.taxon_id].append(o_idx)

        promoted_markers: dict[int, list[str]] = defaultdict(list)
        for tid, idx_list in anom_indices_by_taxon.items():
            if len(idx_list) < 2:
                continue
            seg_to_indices: dict[str, list[int]] = defaultdict(list)
            # Track (cluster, pos_slot) as well as position-agnostic cluster hits
            cluster_to_indices: dict[tuple[str, str], list[int]] = defaultdict(list)
            cluster_pos_to_indices: dict[tuple[tuple[str, str], str], list[int]] = defaultdict(list)
            for o_idx in idx_list:
                p = tuple(
                    c
                    for tok in outliers_raw[o_idx][1].segments
                    if (c := strip_stress_marks(tok))
                )
                for seg in set(p):
                    if reg_segs_family[seg] == 0:
                        seg_to_indices[seg].append(o_idx)
                seen_cl: set[tuple[str, str]] = set()
                seen_cl_pos: set[tuple[tuple[str, str], str]] = set()
                for c_i in range(len(p) - 1):
                    if is_consonant_segment(p[c_i]) and is_consonant_segment(p[c_i + 1]):
                        cl = (p[c_i], p[c_i + 1])
                        if reg_clusters_family[cl] != 0:
                            continue
                        pos = (
                            "initial"
                            if c_i == 0
                            else ("final" if c_i + 2 == len(p) else "medial")
                        )
                        if cl not in seen_cl:
                            seen_cl.add(cl)
                            cluster_to_indices[cl].append(o_idx)
                        if (cl, pos) not in seen_cl_pos:
                            seen_cl_pos.add((cl, pos))
                            cluster_pos_to_indices[(cl, pos)].append(o_idx)

            for seg, hit_indices in sorted(seg_to_indices.items()):
                if len(hit_indices) >= 2:
                    label = f"segment '{seg}' ({len(hit_indices)} forms in {tid})"
                    for o_idx in hit_indices:
                        promoted_markers[o_idx].append(label)

            # Alien consonant cluster shared across >= 2 anomalous forms at the same position,
            # or across >= 3 anomalous forms regardless of position.
            confirmed_clusters: set[tuple[str, str]] = {
                cl
                for cl, hit_indices in cluster_to_indices.items()
                if len(hit_indices) >= 3
            } | {
                cl
                for (cl, _pos), hit_indices in cluster_pos_to_indices.items()
                if len(hit_indices) >= 2
            }
            for cl in sorted(confirmed_clusters):
                hit_indices = cluster_to_indices[cl]
                label = f"cluster '{''.join(cl)}' ({len(hit_indices)} forms in {tid})"
                for o_idx in hit_indices:
                    promoted_markers[o_idx].append(label)

        for o_idx, markers in promoted_markers.items():
            _old_sk, cand = outliers_raw[o_idx]
            f_ned = cand.forward_feature_ned or 0.35
            pred_txt = "".join(cand.forward_predicted_segments or ())
            obs_txt = "".join(cand.segments)
            sub_reason = (
                f"external-substrate stratum mismatch (predicted '{pred_txt}' vs "
                f"observed '{obs_txt}', NED={f_ned:.2f}); recurring non-inherited "
                f"exotic marker(s): {', '.join(markers[:3])}"
            )
            outliers_raw[o_idx] = (
                (1, 1, 0.25, -f_ned, cand.concept_id, cand.form_id),
                cand.model_copy(
                    update={
                        "recommended_action": "check_loan_stratum",
                        "reason": sub_reason,
                    }
                ),
            )

        # Promote multi-taxon (>= 2) Root-failing substrate / wanderwort clusters carrying
        # non-inherited exotic segments or consonant clusters (absent from reg_segs_family).
        if root_failing_multi_clusters:
            # Count how many distinct Root-failing multi-taxon concepts carry each alien marker
            multi_seg_concepts: dict[str, set[str]] = defaultdict(set)
            multi_cl_concepts: dict[tuple[str, str], set[str]] = defaultdict(set)
            for cg, m_fails in root_failing_multi_clusters:
                for rf, _, _ in m_fails:
                    p = tuple(
                        c
                        for tok in rf.phonetic_segments
                        if (c := strip_stress_marks(tok))
                    )
                    for seg in set(p):
                        if reg_segs_family[seg] == 0:
                            multi_seg_concepts[seg].add(cg.concept_id)
                    for c_i in range(len(p) - 1):
                        if is_consonant_segment(p[c_i]) and is_consonant_segment(p[c_i + 1]):
                            cl = (p[c_i], p[c_i + 1])
                            if reg_clusters_family[cl] == 0:
                                multi_cl_concepts[cl].add(cg.concept_id)

            for cg, m_fails in root_failing_multi_clusters:
                # If a member of cg was already emitted as a directed internal-loan borrower
                # in b.0/b.1/b.2, do not turn around and accuse its remaining peer(s) here!
                if any(rf.form_id in emitted_outlier_fids for rf, _, _ in m_fails):
                    continue
                unemitted = [
                    (rf, r_pred, r_fned)
                    for rf, r_pred, r_fned in m_fails
                    if rf.form_id not in emitted_outlier_fids
                    and rf.form_id not in protected_donor_fids
                ]
                if not unemitted:
                    continue
                cluster_taxa = {rf.taxon_id for rf, _, _ in m_fails}
                # Check if cluster spans >= 2 taxa with an exotic non-inherited segment/cluster
                for rf, r_pred, r_fned in unemitted:
                    p = tuple(
                        c
                        for tok in rf.phonetic_segments
                        if (c := strip_stress_marks(tok))
                    )
                    alien_segs = sorted(
                        seg
                        for seg in set(p)
                        if reg_segs_family[seg] == 0
                        and len(multi_seg_concepts[seg]) >= 2
                    )
                    alien_cls = sorted(
                        "".join(cl)
                        for c_i in range(len(p) - 1)
                        if is_consonant_segment(p[c_i])
                        and is_consonant_segment(p[c_i + 1])
                        and reg_clusters_family[(p[c_i], p[c_i + 1])] == 0
                        and len(multi_cl_concepts[(p[c_i], p[c_i + 1])]) >= 2
                        for cl in ((p[c_i], p[c_i + 1]),)
                    )
                    if not (alien_segs or alien_cls):
                        continue
                    marker_bits = [f"segment '{s}'" for s in alien_segs[:3]] + [
                        f"cluster '{c}'" for c in alien_cls[:2]
                    ]
                    other_c = [o for o in by_concept.get(cg.concept_id, ()) if o.form_id != rf.form_id]
                    mean_pmi_m = (
                        round(
                            sum(scorer.score_forms(rf.form_id, o.form_id) for o in other_c)
                            / float(len(other_c)),
                            6,
                        )
                        if other_c
                        else 0.0
                    )
                    outliers_raw.append(
                        (
                            (1, 1, 0.25, -r_fned, cg.concept_id, rf.form_id),
                            ClusterOutlierCandidate(
                                concept_id=cg.concept_id,
                                cluster_id=cg.cluster_id,
                                form_id=rf.form_id,
                                taxon_id=rf.taxon_id,
                                segments=rf.phonetic_segments,
                                mean_cluster_pmi=mean_pmi_m,
                                forward_predicted_segments=r_pred,
                                forward_feature_ned=r_fned,
                                recommended_action="check_loan_stratum",
                                reason=(
                                    f"multi-taxon ({len(cluster_taxa)} taxa) external-substrate/wanderwort "
                                    f"cluster failing Root derivation (predicted '{''.join(r_pred)}' vs "
                                    f"observed '{''.join(rf.phonetic_segments)}', NED={r_fned:.2f}); "
                                    f"non-inherited exotic marker(s): {', '.join(marker_bits[:3])}"
                                ),
                            ),
                        )
                    )
                    emitted_outlier_fids.add(rf.form_id)

    outliers_raw.sort(key=lambda item: item[0])
    total_outliers = len(outliers_raw)
    cluster_outliers = (
        tuple(item[1] for item in outliers_raw[offset : offset + limit])
        if category in {"all", "cluster_outliers"}
        else ()
    )

    # ------------------------------------------------------------------
    # (c) Cross-concept forward-projection shift candidates (Dist_BIPA <= 0.15)
    # ------------------------------------------------------------------
    shift_candidates: tuple[CrossConceptShiftCandidate, ...] = ()
    total_shifts = 0
    if include_cross_concept_shifts and category in {"all", "cross_concept_shifts"}:
        already_linked_pairs: set[tuple[str, str]] = set()
        for sh in snap.semantic_shifts:
            for fid in sh.linked_form_ids:
                already_linked_pairs.add((sh.source_concept_id, fid))
                already_linked_pairs.add((sh.target_concept_id, fid))

        all_taxa = tuple(sorted(workspace.taxa_by_id))
        num_taxa = len(all_taxa)
        # Identify dominant cognate cluster per concept (largest multi-taxon cluster).
        dominant_cluster_by_concept: dict[str, CognateClusterState] = {}
        for cg in sorted(snap.cognate_clusters.values(), key=lambda x: x.cluster_id):
            active_members = [by_fid[fid] for fid in cg.form_ids if fid in by_fid]
            taxa_in_cg = {rf.taxon_id for rf in active_members}
            if len(taxa_in_cg) < 2:
                continue
            prev_dom = dominant_cluster_by_concept.get(cg.concept_id)
            if prev_dom is None:
                dominant_cluster_by_concept[cg.concept_id] = cg
            else:
                prev_taxa = {by_fid[fid].taxon_id for fid in prev_dom.form_ids if fid in by_fid}
                if len(taxa_in_cg) > len(prev_taxa):
                    dominant_cluster_by_concept[cg.concept_id] = cg

        # Precompute pan-family cluster flags once (avoid rebuilding sets inside 100k inner loop).
        pan_family_cg_ids: set[str] = {
            cg.cluster_id
            for cg in snap.cognate_clusters.values()
            if len({by_fid[fid].taxon_id for fid in cg.form_ids if fid in by_fid}) >= num_taxa
        }
        shift_ned_cache: dict[tuple[tuple[str, ...], tuple[str, ...]], float] = {}

        best_by_key: dict[
            tuple[str, str],
            tuple[tuple[float, int, str, str], CrossConceptShiftCandidate],
        ] = {}

        for src_cid in sorted(target_set):
            dom_cg = dominant_cluster_by_concept.get(src_cid)
            dom_member_forms = (
                [by_fid[fid] for fid in dom_cg.form_ids if fid in by_fid]
                if dom_cg is not None
                else by_concept.get(src_cid, [])
            )
            dom_taxa = {rf.taxon_id for rf in dom_member_forms}
            dom_member_fids = tuple(sorted(rf.form_id for rf in dom_member_forms))
            dom_member_fid_set = set(dom_member_fids)

            # Probe ALL taxa: both absent taxa (replacement shift) and present taxa (colexification shift).
            for probe_tid in all_taxa:
                is_colexification = probe_tid in dom_taxa
                if is_colexification and dom_cg is None:
                    # Without a multi-taxon cognate cluster on src_cid, skip same-taxon singleton homonyms.
                    continue

                # Build projections for (src_cid -> probe_tid):
                # Priority 0: Root or nearest ancestor committed/drafted proto-form cascaded forward.
                # Priority 1/2: Own retained reflex (colexification) or sister form fallback.
                projections: list[
                    tuple[int, str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]
                ] = []

                # Reuse cached _project_from_all_ancestors (preferring Root first, then nearer clades).
                all_anc_projs = _project_from_all_ancestors(probe_tid, src_cid)
                ordered_anc_projs = [
                    item for item in all_anc_projs if item[0] == "Root"
                ] + [item for item in all_anc_projs if item[0] != "Root"]
                for anc_id, p_segs, pred_phon, applied in ordered_anc_projs:
                    if len(pred_phon) >= 2 or (
                        len(pred_phon) == 1 and _median_witness_len(anc_id, src_cid) < 2.5
                    ):
                        projections.append((0, anc_id, p_segs, pred_phon, applied))

                if is_colexification:
                    # Also include probe_tid's own retained src_cid reflex at priority 1 so
                    # colexification shifts surface even before all branch rules/protos are committed.
                    for own_rf in sorted(dom_member_forms, key=lambda x: x.form_id):
                        if own_rf.taxon_id != probe_tid:
                            continue
                        own_phon = own_rf.phonetic_segments
                        if len(own_phon) >= 2:
                            projections.append((1, probe_tid, own_phon, own_phon, ()))
                elif not projections and dom_member_forms:
                    # Sister-stem fallback (also catches shifts BEFORE proto-forms are drafted!)
                    parent_of_probe = (
                        snap.nodes[probe_tid].parent_id if probe_tid in snap.nodes else None
                    )
                    leaf_edge_rules = (
                        compiled_by_edge.get(f"{parent_of_probe}->{probe_tid}", ())
                        if parent_of_probe is not None
                        else ()
                    )
                    for sis in sorted(dom_member_forms, key=lambda x: x.form_id):
                        sis_phon = sis.phonetic_segments
                        if len(sis_phon) < 2:
                            continue
                        # Project sister stem through probe_tid's terminal rules if any
                        if leaf_edge_rules:
                            trace = engine.apply_cascade(
                                leaf_edge_rules, sis_phon, concept_id=src_cid
                            )
                            pred_phon = tuple(
                                t
                                for t in trace.predicted_segments
                                if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                            )
                            applied = tuple(st.rule_id for st in trace.steps if st.applied)
                            if len(pred_phon) >= 2:
                                projections.append((1, sis.taxon_id, sis_phon, pred_phon, applied))
                        projections.append((2, sis.taxon_id, sis_phon, sis_phon, ()))

                if not projections:
                    continue

                # Scan probe_tid's active forms across OTHER concepts
                for tgt_cid, tgt_forms in sorted(by_taxon_concept.get(probe_tid, {}).items()):
                    if tgt_cid == src_cid:
                        continue
                    for cand in tgt_forms:
                        if cand.form_id in dom_member_fid_set:
                            continue
                        if (src_cid, cand.form_id) in already_linked_pairs:
                            continue
                        cand_phon = cand.phonetic_segments
                        if not cand_phon:
                            continue
                        # Focus on unclustered forms, singletons, or non-pan-family clusters
                        cand_cg = form_to_cluster.get(cand.form_id)
                        if cand_cg is not None and cand_cg.cluster_id in pan_family_cg_ids:
                            continue

                        len_cand = len(cand_phon)
                        for prio, src_node, src_stem, pred_phon, applied in projections:
                            len_pred = len(pred_phon)
                            if len_pred < 2 or len_cand < 2:
                                # Genuine monosegmental roots require exact identity to avoid
                                # noisy fuzzy 1-segment vowel homophony across concepts.
                                if not (
                                    len_pred == 1
                                    and len_cand == 1
                                    and pred_phon == cand_phon
                                ):
                                    continue
                                ned = 0.0
                            else:
                                # Exact mathematical lower bound (indel cost == 1.0 in sequence_feature_ned):
                                # |len_pred - len_cand| / max(len_pred, len_cand) <= sequence_feature_ned.
                                if (
                                    abs(len_pred - len_cand)
                                    > CROSS_CONCEPT_MAX_NED * max(len_pred, len_cand) + 1e-9
                                ):
                                    continue
                                ned_key = (pred_phon, cand_phon)
                                ned_cached = shift_ned_cache.get(ned_key)
                                if ned_cached is None:
                                    ned_cached = round(
                                        sequence_feature_ned(pred_phon, cand_phon), 6
                                    )
                                    shift_ned_cache[ned_key] = ned_cached
                                ned = ned_cached
                                if ned > CROSS_CONCEPT_MAX_NED:
                                    continue
                            key = (src_cid, cand.form_id)
                            sort_key = (ned, prio, src_cid, tgt_cid, cand.form_id)
                            prev_best = best_by_key.get(key)
                            if prev_best is not None and sort_key >= prev_best[0]:
                                continue
                            shift_note = " (colexification shift)" if is_colexification else ""
                            linked_hint_ids = [*dom_member_fids, cand.form_id]
                            expl = (
                                f"Projecting {src_node} *{''.join(src_stem)} ({src_cid}) "
                                f"to {probe_tid} yields '{''.join(pred_phon)}'"
                                + (f" via {list(applied)}" if applied else "")
                                + f", matching {cand.form_id} '{''.join(cand_phon)}' "
                                f"({tgt_cid}) at BIPA NED={ned:.3f} <= {CROSS_CONCEPT_MAX_NED:.2f}"
                                f"{shift_note}. Link via link_semantic_shift("
                                f"rationale=..., source_concept_id={src_cid!r}, "
                                f"target_concept_id={tgt_cid!r}, "
                                f"linked_form_ids={linked_hint_ids!r}, "
                                f"root_concept_candidates={[src_cid, tgt_cid]!r})."
                            )
                            best_by_key[key] = (
                                sort_key,
                                CrossConceptShiftCandidate(
                                    source_concept_id=src_cid,
                                    source_cluster_id=dom_cg.cluster_id if dom_cg else None,
                                    source_node_id=src_node,
                                    source_proto_or_stem=src_stem,
                                    target_concept_id=tgt_cid,
                                    candidate_form_id=cand.form_id,
                                    candidate_taxon_id=probe_tid,
                                    candidate_segments=cand_phon,
                                    projected_segments=pred_phon,
                                    applied_rule_ids=applied,
                                    feature_ned=ned,
                                    source_member_form_ids=dom_member_fids,
                                    explanation=expl,
                                ),
                            )

        ordered_shifts = sorted(best_by_key.values(), key=lambda item: item[0])
        total_shifts = len(ordered_shifts)
        shift_candidates = tuple(item[1] for item in ordered_shifts[offset : offset + limit])

    active_totals: list[int] = []
    if category in {"all", "borderline_pairs"}:
        active_totals.append(total_borderline)
    if category in {"all", "cluster_outliers"}:
        active_totals.append(total_outliers)
    if include_cross_concept_shifts and category in {"all", "cross_concept_shifts"}:
        active_totals.append(total_shifts)
    max_active_total = max(active_totals) if active_totals else 0
    next_offset = (offset + limit) if (offset + limit < max_active_total) else None

    summary = (
        f"Scanned {len(target_set)} concept(s) (category={category}, offset={offset}): "
        f"{len(borderline_pairs)}/{total_borderline} borderline pair(s) (0.25<=P_PMI<0.62), "
        f"{len(cluster_outliers)}/{total_outliers} cluster outlier(s), "
        f"{len(shift_candidates)}/{total_shifts} cross-concept shift candidate(s) (Dist_BIPA<=0.15)."
    )
    return InspectCognateCandidatesResult(
        rev=workspace.rev,
        tau_seed=DEFAULT_TAU_SEED,
        borderline_min=DEFAULT_BORDERLINE_MIN,
        cross_concept_max_ned=CROSS_CONCEPT_MAX_NED,
        scanned_concept_count=len(target_set),
        category=category,
        offset=offset,
        total_borderline_pairs=total_borderline,
        total_cluster_outliers=total_outliers,
        total_cross_concept_shift_candidates=total_shifts,
        next_offset=next_offset,
        borderline_pairs=borderline_pairs,
        cluster_outliers=cluster_outliers,
        cross_concept_shift_candidates=shift_candidates,
        summary=summary,
    )


def edit_cognate_clusters(
    workspace: FamilyWorkspace,
    *,
    rationale: str,
    concept_id: str,
    action: CognateEditAction,
    form_ids: Sequence[str],
    target_cluster_id: str | None = None,
) -> EditCognateClustersResult:
    """Mutate ``workspace.cognate_clusters`` (``cg*``) for ``concept_id`` + localized ``units-v3`` re-bind."""
    snap = workspace.current_snapshot
    if concept_id not in set(workspace.wordlist_input.concept_ids):
        _raise_tool_error(
            f"Unknown concept_id {concept_id!r} in edit_cognate_clusters.",
            code="invalid-cognate-edit",
            remediation="Pass a valid concept_id from WordlistInput.concept_ids.",
        )

    if not form_ids:
        _raise_tool_error(
            "edit_cognate_clusters requires at least one form_id.",
            code="invalid-cognate-edit",
            remediation="Supply one or more valid form_ids.",
        )
    ordered_fids = tuple(workspace.resolve_form_ref(fid) for fid in form_ids)
    if len(set(ordered_fids)) != len(ordered_fids):
        _raise_tool_error(
            f"Duplicate form_ids in edit_cognate_clusters: {list(ordered_fids)}.",
            code="invalid-cognate-edit",
            remediation="List each form_id at most once.",
        )

    # Allow forms natively in concept_id OR currently member of a semantic-shift cluster anchored at concept_id.
    shift_members_for_concept: set[str] = set()
    for cg in snap.cognate_clusters.values():
        if cg.concept_id == concept_id:
            shift_members_for_concept.update(cg.form_ids)

    touched_taxa: set[str] = set()
    for fid in ordered_fids:
        form = workspace.forms_by_id[fid]
        if form.concept_id != concept_id and fid not in shift_members_for_concept:
            _raise_tool_error(
                f"Form {fid!r} belongs to concept {form.concept_id!r}, not {concept_id!r}.",
                code="invalid-cognate-edit",
                remediation=(
                    "For cross-concept cognate linking, use link_semantic_shift; "
                    "for within-concept editing, pass forms matching concept_id."
                ),
            )
        touched_taxa.add(form.taxon_id)

    if target_cluster_id is not None:
        if not is_cognate_cluster_id(target_cluster_id) or target_cluster_id not in snap.cognate_clusters:
            _raise_tool_error(
                f"Unknown target_cluster_id {target_cluster_id!r} in edit_cognate_clusters.",
                code="unknown-cognate-cluster",
                remediation=(
                    "Query existing cluster IDs via query_workspace_ledger(kind='cognate_clusters') "
                    "or omit target_cluster_id to mint a fresh cg* ID."
                ),
            )
        tgt_cg = snap.cognate_clusters[target_cluster_id]
        if tgt_cg.concept_id != concept_id:
            _raise_tool_error(
                f"target_cluster_id {target_cluster_id!r} belongs to concept {tgt_cg.concept_id!r}, "
                f"not {concept_id!r}.",
                code="invalid-cognate-edit",
                remediation="Choose a target_cluster_id for the same concept_id or use link_semantic_shift.",
            )

    if action == "merge_forms":
        if len(ordered_fids) < 2 and target_cluster_id is None:
            _raise_tool_error(
                "merge_forms requires at least 2 form_ids (or 1 form_id plus an existing target_cluster_id).",
                code="invalid-cognate-edit",
                remediation="Pass >= 2 form_ids or specify an existing target_cluster_id.",
            )
    elif action == "split_form":
        if target_cluster_id is None:
            # Verify at least one form currently shares a cluster with another form.
            in_multi = any(
                fid in cg.form_ids and len(cg.form_ids) > 1
                for fid in ordered_fids
                for cg in snap.cognate_clusters.values()
            )
            if not in_multi and any(
                fid in cg.form_ids and set(cg.form_ids) == set(ordered_fids)
                for fid in ordered_fids
                for cg in snap.cognate_clusters.values()
            ):
                _raise_tool_error(
                    f"split_form is a no-op: {list(ordered_fids)} already form an isolated cluster.",
                    code="invalid-cognate-edit",
                    remediation="Select a subset of a multi-member cluster to split out.",
                )

    # Also include taxa of cluster peers and any affected semantic-shift links so all ancestors rebind cleanly.
    fid_set = set(ordered_fids)
    for cg in snap.cognate_clusters.values():
        if cg.concept_id == concept_id or (fid_set & set(cg.form_ids)):
            for mf in cg.form_ids:
                if mf in workspace.forms_by_id:
                    touched_taxa.add(workspace.forms_by_id[mf].taxon_id)
    for sh in snap.semantic_shifts:
        if fid_set & set(sh.linked_form_ids):
            for mf in sh.linked_form_ids:
                if mf in workspace.forms_by_id:
                    touched_taxa.add(workspace.forms_by_id[mf].taxon_id)

    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        rebind_affected_units_v3_maps,
        snapshot_affected_units_v3_maps,
    )

    pre_maps = snapshot_affected_units_v3_maps(workspace, touched_taxa)

    affected_ids_holder: list[str] = []
    removed_ids_holder: list[str] = []
    updated_clusters_holder: list[CognateClusterState] = []

    def _delta(prev_snap: WorkspaceSnapshot, alloc: WorkspaceIdAllocator) -> dict[str, Any]:
        next_clusters = dict(prev_snap.cognate_clusters)
        affected_ids: list[str] = []
        removed_ids: list[str] = []
        next_rev = prev_snap.rev + 1

        def _remove_fids_from_all(
            fids_to_pull: set[str], *, keep_cluster_id: str | None = None
        ) -> None:
            for cid_key in list(next_clusters.keys()):
                if cid_key == keep_cluster_id:
                    continue
                cg = next_clusters[cid_key]
                remaining = tuple(f for f in cg.form_ids if f not in fids_to_pull)
                if len(remaining) == len(cg.form_ids):
                    continue
                if not remaining:
                    del next_clusters[cid_key]
                    removed_ids.append(cid_key)
                else:
                    rem_native_concepts = {
                        workspace.forms_by_id[f].concept_id
                        for f in remaining
                        if f in workspace.forms_by_id
                    }
                    still_cross_concept = (
                        cg.origin == "semantic_shift"
                        and len(remaining) >= 2
                        and len(rem_native_concepts) >= 2
                    )
                    new_origin: Literal["bootstrap", "agent_edited", "human_steered", "semantic_shift"] = (
                        "semantic_shift" if still_cross_concept else "agent_edited"
                    )
                    new_concept_id = (
                        next(iter(rem_native_concepts))
                        if (not still_cross_concept and len(rem_native_concepts) == 1)
                        else cg.concept_id
                    )
                    next_clusters[cid_key] = cg.model_copy(
                        update={
                            "concept_id": new_concept_id,
                            "form_ids": remaining,
                            "origin": new_origin,
                            "rationale": rationale,
                            "updated_at_rev": next_rev,
                        }
                    )
                    affected_ids.append(cid_key)

        if action == "merge_forms":
            dest_id = target_cluster_id
            if dest_id is None:
                # Reuse first existing cluster containing ordered_fids[0] for this concept if present.
                for cg_id_cand, cg_cand in sorted(next_clusters.items()):
                    if cg_cand.concept_id == concept_id and ordered_fids[0] in cg_cand.form_ids:
                        dest_id = cg_id_cand
                        break
            if dest_id is None:
                dest_id = alloc.next_cognate_cluster_id()

            existing_dest = next_clusters.get(dest_id)
            base_members = list(existing_dest.form_ids) if existing_dest is not None else []
            _remove_fids_from_all(fid_set, keep_cluster_id=dest_id)
            merged_members = tuple(dict.fromkeys([*base_members, *ordered_fids]))
            merged_native_concepts = {
                workspace.forms_by_id[f].concept_id
                for f in merged_members
                if f in workspace.forms_by_id
            }
            next_clusters[dest_id] = CognateClusterState(
                cluster_id=dest_id,
                concept_id=concept_id,
                form_ids=merged_members,
                origin=(
                    "semantic_shift"
                    if (
                        existing_dest is not None
                        and existing_dest.origin == "semantic_shift"
                        and len(merged_native_concepts) >= 2
                    )
                    else "agent_edited"
                ),
                rationale=rationale,
                updated_at_rev=next_rev,
            )
            affected_ids.append(dest_id)

        elif action == "split_form":
            if target_cluster_id is not None:
                dest_id = target_cluster_id
                existing_dest = next_clusters[dest_id]
                _remove_fids_from_all(fid_set, keep_cluster_id=dest_id)
                merged_members = tuple(dict.fromkeys([*existing_dest.form_ids, *ordered_fids]))
                merged_native_concepts = {
                    workspace.forms_by_id[f].concept_id
                    for f in merged_members
                    if f in workspace.forms_by_id
                }
                next_clusters[dest_id] = existing_dest.model_copy(
                    update={
                        "form_ids": merged_members,
                        "origin": (
                            "semantic_shift"
                            if (
                                existing_dest.origin == "semantic_shift"
                                and len(merged_native_concepts) >= 2
                            )
                            else "agent_edited"
                        ),
                        "rationale": rationale,
                        "updated_at_rev": next_rev,
                    }
                )
                affected_ids.append(dest_id)
            else:
                _remove_fids_from_all(fid_set)
                # Group split forms by native form.concept_id so cross-concept ejections
                # return cleanly to their native concept!
                by_native_concept: dict[str, list[str]] = defaultdict(list)
                for fid in sorted(ordered_fids):
                    by_native_concept[workspace.forms_by_id[fid].concept_id].append(fid)
                for nat_cid, grp_fids in sorted(by_native_concept.items()):
                    new_cg_id = alloc.next_cognate_cluster_id()
                    next_clusters[new_cg_id] = CognateClusterState(
                        cluster_id=new_cg_id,
                        concept_id=nat_cid,
                        form_ids=tuple(grp_fids),
                        origin="agent_edited",
                        rationale=rationale,
                        updated_at_rev=next_rev,
                    )
                    affected_ids.append(new_cg_id)

        elif action == "eject_false_cognate":
            # Partition ordered_fids into:
            # (a) forms already sole member of an existing singleton cluster -> promote in place
            #     (keeping cluster_id, idempotent even if already origin='agent_edited');
            # (b) forms in multi-member clusters (or unclustered) -> pull and mint fresh singletons.
            clusters_by_fid: dict[str, list[CognateClusterState]] = defaultdict(list)
            for cg_id_cand, cg_cand in sorted(next_clusters.items()):
                for member_fid in cg_cand.form_ids:
                    if member_fid in fid_set:
                        clusters_by_fid[member_fid].append(cg_cand)

            singleton_cg_by_fid: dict[str, CognateClusterState] = {}
            multi_or_unclustered_fids: list[str] = []
            for fid in ordered_fids:
                cgs_for_fid = clusters_by_fid.get(fid, ())
                if len(cgs_for_fid) == 1 and cgs_for_fid[0].form_ids == (fid,):
                    singleton_cg_by_fid[fid] = cgs_for_fid[0]
                else:
                    multi_or_unclustered_fids.append(fid)

            for fid in ordered_fids:
                existing_singleton = singleton_cg_by_fid.get(fid)
                if existing_singleton is None:
                    continue
                native_cid = workspace.forms_by_id[fid].concept_id
                next_clusters[existing_singleton.cluster_id] = existing_singleton.model_copy(
                    update={
                        "concept_id": native_cid,
                        "origin": "agent_edited",
                        "rationale": rationale,
                        "updated_at_rev": next_rev,
                    }
                )
                affected_ids.append(existing_singleton.cluster_id)

            if multi_or_unclustered_fids:
                _remove_fids_from_all(set(multi_or_unclustered_fids))
                for fid in multi_or_unclustered_fids:
                    native_cid = workspace.forms_by_id[fid].concept_id
                    new_cg_id = alloc.next_cognate_cluster_id()
                    next_clusters[new_cg_id] = CognateClusterState(
                        cluster_id=new_cg_id,
                        concept_id=native_cid,
                        form_ids=(fid,),
                        origin="agent_edited",
                        rationale=rationale,
                        updated_at_rev=next_rev,
                    )
                    affected_ids.append(new_cg_id)

        # Synchronize semantic_shifts against updated cognate_clusters:
        # update linked_form_ids or retract links that no longer span both concepts & >= 2 taxa.
        next_shifts = []
        shifts_changed = False
        for sh in prev_snap.semantic_shifts:
            if not (fid_set & set(sh.linked_form_ids)) and (
                sh.target_cognate_cluster_id is None
                or sh.target_cognate_cluster_id in next_clusters
            ):
                next_shifts.append(sh)
                continue
            if sh.target_cognate_cluster_id is not None:
                tgt_cg = next_clusters.get(sh.target_cognate_cluster_id)
                kept_fids = tuple(
                    f for f in sh.linked_form_ids if tgt_cg is not None and f in tgt_cg.form_ids
                )
            else:
                kept_fids = tuple(f for f in sh.linked_form_ids if f not in fid_set)

            kept_concepts = {
                workspace.forms_by_id[f].concept_id
                for f in kept_fids
                if f in workspace.forms_by_id
            }
            kept_taxa = {
                workspace.forms_by_id[f].taxon_id
                for f in kept_fids
                if f in workspace.forms_by_id
            }
            if (
                len(kept_fids) >= 2
                and len(kept_taxa) >= 2
                and {sh.source_concept_id, sh.target_concept_id} <= kept_concepts
            ):
                if kept_fids != sh.linked_form_ids:
                    next_shifts.append(sh.model_copy(update={"linked_form_ids": kept_fids}))
                    shifts_changed = True
                else:
                    next_shifts.append(sh)
            else:
                shifts_changed = True
                # Ensure orphaned cluster is no longer tagged semantic_shift if no other shift targets it.
                if (
                    sh.target_cognate_cluster_id is not None
                    and sh.target_cognate_cluster_id in next_clusters
                ):
                    cg_orphan = next_clusters[sh.target_cognate_cluster_id]
                    if cg_orphan.origin == "semantic_shift":
                        orphan_concepts = {
                            workspace.forms_by_id[f].concept_id
                            for f in cg_orphan.form_ids
                            if f in workspace.forms_by_id
                        }
                        if len(orphan_concepts) < 2:
                            next_clusters[sh.target_cognate_cluster_id] = cg_orphan.model_copy(
                                update={
                                    "concept_id": (
                                        next(iter(orphan_concepts))
                                        if len(orphan_concepts) == 1
                                        else cg_orphan.concept_id
                                    ),
                                    "origin": "agent_edited",
                                    "updated_at_rev": next_rev,
                                }
                            )
                            affected_ids.append(sh.target_cognate_cluster_id)

        dedup_affected = list(dict.fromkeys(affected_ids))
        affected_ids_holder.clear()
        affected_ids_holder.extend(dedup_affected)
        removed_ids_holder.clear()
        removed_ids_holder.extend(dict.fromkeys(removed_ids))
        updated_clusters_holder.clear()
        updated_clusters_holder.extend(
            next_clusters[cid_k] for cid_k in dedup_affected if cid_k in next_clusters
        )
        updates: dict[str, Any] = {"cognate_clusters": next_clusters}
        if shifts_changed:
            updates["semantic_shifts"] = tuple(next_shifts)
        return updates

    summary = (
        f"edit_cognate_clusters({action}) on {concept_id}: "
        f"{len(ordered_fids)} form(s) updated."
    )
    commit = workspace.commit_mutation(
        "edit_cognate_clusters",
        rationale,
        _delta,
        summary=summary,
    )
    rebind_summary = rebind_affected_units_v3_maps(workspace, pre_maps)
    return EditCognateClustersResult(
        rev=commit.rev,
        concept_id=concept_id,
        action=action,
        affected_cluster_ids=tuple(affected_ids_holder),
        updated_clusters=tuple(updated_clusters_holder),
        removed_cluster_ids=tuple(removed_ids_holder),
        rebind_summary=rebind_summary,
        summary=(
            f"edit_cognate_clusters({action}) on {concept_id}: "
            f"clusters={list(affected_ids_holder)}"
            + (f", removed={list(removed_ids_holder)}" if removed_ids_holder else "")
        ),
        board_delta=commit.board_delta,
    )


__all__ = [
    "CROSS_CONCEPT_MAX_NED",
    "OUTLIER_FORWARD_NED_THRESHOLD",
    "OUTLIER_MAX_MEAN_PMI",
    "edit_cognate_clusters",
    "inspect_cognate_candidates",
]
