"""Active form synthesis and resolution for ``FamilyWorkspace`` forward verification & node assembly."""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from cognate_reconstruction.phonology.features import (
    PRIMARY_STRESS_MARK,
    apply_stress_mark,
    expand_stress_for_display,
    sequence_feature_ned,
    strip_stress_from_segment,
    strip_stress_from_segments,
    strip_stress_marks,
)
from cognate_reconstruction.phonology.prosody import normalize_stress_to_nucleus
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.wordlist_input import InputForm, TaxonOrigin
from cognate_reconstruction.schemas.workspace import MorphemePatternRule, WorkspaceSnapshot

if TYPE_CHECKING:
    from cognate_reconstruction.workspace.state import FamilyWorkspace


@dataclass(frozen=True)
class ResolvedNodeForm:
    """Resolved active form for a leaf or internal node in ``FamilyWorkspace``."""

    form_id: str
    taxon_id: str
    concept_id: str
    segments: tuple[str, ...]
    origin: TaxonOrigin
    ambiguous_slots: Mapping[int, tuple[str, ...]]
    witness_role: str | None = None
    witness_support_count: int | None = None
    candidate_rank: int | None = None
    confidence: float | None = None
    is_node_proto: bool = False
    pos: str | None = None

    @property
    def phonetic_segments(self) -> tuple[str, ...]:
        return tuple(t for t in self.segments if t not in MORPHOLOGICAL_BOUNDARY_TOKENS)


def _apply_morpheme_patterns_to_segments(
    form_id: str,
    taxon_id: str,
    segments: tuple[str, ...],
    patterns: Sequence[MorphemePatternRule],
    *,
    pos: str | None = None,
) -> tuple[str, ...]:
    """Non-destructively strip active workspace ``MorphemePatternRule``s (all 5 kinds)."""
    from cognate_reconstruction.workspace.lexical_repairs import (
        apply_morpheme_patterns_to_segments,
    )

    return apply_morpheme_patterns_to_segments(
        form_id, taxon_id, segments, patterns, pos=pos
    )


def resolve_leaf_active_forms(
    workspace: FamilyWorkspace,
    taxon_id: str,
    *,
    concept_ids: Sequence[str] = (),
    exclude_borrowed: bool = True,
    apply_morpheme_patterns: bool = True,
    include_relic_archaisms: bool = False,
    apply_semantic_shifts: bool = False,
) -> tuple[dict[str, list[ResolvedNodeForm]], int]:
    """Resolve active forms for leaf taxon ``taxon_id`` applying all non-destructive overlays.

    Returns ``(forms_by_concept, excluded_borrowed_count)``.
    """
    snap: WorkspaceSnapshot = workspace.current_snapshot
    c_filter = set(concept_ids)

    # Map form_id -> anchor_concept_id for explicit cross-concept semantic shift clusters.
    shift_anchor_by_fid: dict[str, str] = {}
    shift_anchors_active_for_taxon: set[str] = set()
    effective_c_filter = set(c_filter)
    if apply_semantic_shifts:
        for cg in snap.cognate_clusters.values():
            if cg.origin != "semantic_shift":
                continue
            for fid in cg.form_ids:
                f_obj = workspace.forms_by_id.get(fid)
                if f_obj is None or f_obj.taxon_id != taxon_id:
                    continue
                shift_anchor_by_fid[fid] = cg.concept_id
                shift_anchors_active_for_taxon.add(cg.concept_id)
                if c_filter and cg.concept_id in c_filter:
                    effective_c_filter.add(f_obj.concept_id)

    seg_overlays: Mapping[str, Mapping[str, tuple[str, ...]]] = (
        snap.segmentation_overlays
        if snap.segmentation_overlays
        else getattr(workspace, "_segmentation_overlays", {})
    )
    active_seg_overlay = (
        seg_overlays.get(snap.active_segmentation_overlay_id, {})
        if snap.active_segmentation_overlay_id
        else {}
    )

    by_concept: dict[str, list[ResolvedNodeForm]] = defaultdict(list)
    excluded_borrowed = 0

    for form in workspace.wordlist_input.forms:
        if form.taxon_id != taxon_id:
            continue
        if effective_c_filter and form.concept_id not in effective_c_filter:
            continue
        if not include_relic_archaisms and form.witness_role == "relic_archaism":
            continue
        b_ann = snap.borrowings.get(form.form_id)
        if exclude_borrowed and b_ann is not None and b_ann.status == "borrowed":
            excluded_borrowed += 1
            continue

        segs: tuple[str, ...] = tuple(unicodedata.normalize("NFC", t) for t in form.segments)
        amb_slots: dict[int, tuple[str, ...]] = dict(form.ambiguous_slots)

        # 1. Promoted proto revision (strictly for origin == "llm_reconstructed").
        pr_key = f"{form.taxon_id}:{form.concept_id}"
        if (
            form.origin == "llm_reconstructed"
            and form.witness_role != "relic_archaism"
            and pr_key in snap.promoted_proto_revisions
        ):
            segs = tuple(
                unicodedata.normalize("NFC", t)
                for t in snap.promoted_proto_revisions[pr_key].revised_segments
            )
            amb_slots = {}

        # 2. Orthography emendation (strictly for origin == "attested").
        if form.origin == "attested" and form.form_id in snap.orthography_emendations:
            segs = tuple(
                unicodedata.normalize("NFC", t)
                for t in snap.orthography_emendations[form.form_id].emended_segments
            )

        # 3. Active workspace segmentation overlay (m*) — apply only if phonetic content still
        # matches current active segments (preserving any newer e* orthography emendation!).
        if form.form_id in active_seg_overlay:
            ov_segs = tuple(
                unicodedata.normalize("NFC", t) for t in active_seg_overlay[form.form_id]
            )
            cur_phon = tuple(t for t in segs if t not in MORPHOLOGICAL_BOUNDARY_TOKENS)
            ov_phon = tuple(t for t in ov_segs if t not in MORPHOLOGICAL_BOUNDARY_TOKENS)
            if cur_phon == ov_phon:
                segs = ov_segs

        # 4. Non-destructive lexicon-wide morpheme patterns (all 5 kinds).
        if apply_morpheme_patterns and snap.morpheme_patterns:
            segs = _apply_morpheme_patterns_to_segments(
                form.form_id,
                form.taxon_id,
                segs,
                snap.morpheme_patterns,
                pos=form.pos,
            )

        target_cid = (
            shift_anchor_by_fid[form.form_id]
            if apply_semantic_shifts and form.form_id in shift_anchor_by_fid
            else form.concept_id
        )
        by_concept[target_cid].append(
            ResolvedNodeForm(
                form_id=form.form_id,
                taxon_id=form.taxon_id,
                concept_id=form.concept_id,
                segments=segs,
                origin=form.origin,
                ambiguous_slots=amb_slots,
                witness_role=form.witness_role,
                witness_support_count=form.witness_support_count,
                candidate_rank=form.candidate_rank,
                confidence=form.confidence,
                is_node_proto=False,
                pos=form.pos,
            )
        )

    if apply_semantic_shifts and shift_anchors_active_for_taxon:
        # For concepts that have an explicit semantic-shift cognate for this taxon, prefer
        # those linked cognate member(s) over an unshifted lexical replacement in that slot.
        for anchor_cid in shift_anchors_active_for_taxon:
            flist = by_concept.get(anchor_cid)
            if not flist or len(flist) <= 1:
                continue
            shifted_only = [rf for rf in flist if rf.form_id in shift_anchor_by_fid]
            if shifted_only:
                by_concept[anchor_cid] = shifted_only

    if c_filter:
        by_concept = defaultdict(
            list, {cid: flist for cid, flist in by_concept.items() if cid in c_filter}
        )

    return dict(by_concept), excluded_borrowed


def resolve_node_forms(
    workspace: FamilyWorkspace,
    node_id: str,
    *,
    concept_ids: Sequence[str] = (),
    exclude_borrowed: bool = True,
    apply_morpheme_patterns: bool = True,
    include_relic_archaisms: bool = False,
    apply_semantic_shifts: bool = False,
) -> tuple[dict[str, list[ResolvedNodeForm]], int]:
    """Resolve active forms for ANY node (leaf taxon OR internal clade/Root with proto-lexicon)."""
    snap = workspace.current_snapshot
    if node_id not in snap.nodes:
        raise KeyError(f"Unknown workspace node_id: {node_id!r}")
    node = snap.nodes[node_id]
    if node.is_leaf:
        return resolve_leaf_active_forms(
            workspace,
            node_id,
            concept_ids=concept_ids,
            exclude_borrowed=exclude_borrowed,
            apply_morpheme_patterns=apply_morpheme_patterns,
            include_relic_archaisms=include_relic_archaisms,
            apply_semantic_shifts=apply_semantic_shifts,
        )

    c_filter = set(concept_ids)
    proto_state = snap.node_proto_lexicons.get(node_id)
    if proto_state is None:
        return {}, 0

    by_concept: dict[str, list[ResolvedNodeForm]] = {}
    # Prefer checkpoint-persisted adaptive beam runner-ups on NodeProtoLexiconState.
    beam_candidates: Mapping[str, Mapping[str, Sequence[tuple[tuple[str, ...], float]]]] = getattr(
        workspace, "_node_beam_candidates", {}
    )
    node_beam = (
        proto_state.beam_candidates_by_concept
        if proto_state.beam_candidates_by_concept
        else beam_candidates.get(node_id, {})
    )

    for cid, segs in sorted(proto_state.proto_forms_by_concept.items()):
        if c_filter and cid not in c_filter:
            continue
        norm_segs = tuple(unicodedata.normalize("NFC", t) for t in segs)
        entries = [
            ResolvedNodeForm(
                form_id=f"{node_id}:{cid}:p1",
                taxon_id=node_id,
                concept_id=cid,
                segments=norm_segs,
                origin="llm_reconstructed",
                ambiguous_slots={},
                witness_role="primary_proto",
                witness_support_count=len(workspace.descendant_leaves(node_id)),
                candidate_rank=1,
                confidence=1.0,
                is_node_proto=True,
            )
        ]
        # Preserve top-1 primary proto form cleanly (beam runner-ups available via node_beam).
        if cid in node_beam:
            for rank_idx, (cand_segs, prob) in enumerate(node_beam[cid], start=1):
                if rank_idx == 1:
                    entries[0] = ResolvedNodeForm(
                        form_id=f"{node_id}:{cid}:p1",
                        taxon_id=node_id,
                        concept_id=cid,
                        segments=norm_segs,
                        origin="llm_reconstructed",
                        ambiguous_slots={},
                        witness_role="primary_proto",
                        witness_support_count=len(workspace.descendant_leaves(node_id)),
                        candidate_rank=1,
                        confidence=min(1.0, max(1e-6, float(prob))),
                        is_node_proto=True,
                    )
                    break
        by_concept[cid] = entries
    return by_concept, 0


def taxon_has_explicit_stress(
    workspace: FamilyWorkspace,
    node_id: str,
) -> bool:
    """Return True iff ``node_id`` carries explicit primary stress ``ˈ`` in its active forms.

    - For leaf doculects: checks all non-borrowed active forms (with any active
      orthography emendations / promoted revisions applied).
    - For internal proto-nodes: checks committed ``NodeProtoLexiconState`` forms.
    """
    snap = workspace.current_snapshot
    node = snap.nodes.get(node_id)
    if node is None:
        return False
    if not node.is_leaf:
        proto = snap.node_proto_lexicons.get(node_id)
        if proto is None:
            return False
        return any(
            PRIMARY_STRESS_MARK in tok
            for segs in proto.proto_forms_by_concept.values()
            for tok in segs
        )

    for form in workspace.wordlist_input.forms:
        if form.taxon_id != node_id:
            continue
        if form.witness_role == "relic_archaism":
            continue
        b_ann = snap.borrowings.get(form.form_id)
        if b_ann is not None and b_ann.status == "borrowed":
            continue
        segs: Sequence[str] = form.segments
        pr_key = f"{form.taxon_id}:{form.concept_id}"
        if (
            form.origin == "llm_reconstructed"
            and pr_key in snap.promoted_proto_revisions
        ):
            segs = snap.promoted_proto_revisions[pr_key].revised_segments
        elif form.origin == "attested" and form.form_id in snap.orthography_emendations:
            segs = snap.orthography_emendations[form.form_id].emended_segments
        if any(PRIMARY_STRESS_MARK in tok for tok in segs):
            return True
    return False


def _prepare_pair_for_stress_comparison(
    predicted: Sequence[str],
    observed: Sequence[str],
    *,
    target_stress_transcribed: bool | None,
    ambiguous_slots: Mapping[int, Sequence[str]] | None = None,
    ignore_boundaries: bool = True,
) -> tuple[
    list[str],
    list[tuple[int, str]],
    dict[int, tuple[str, ...]] | None,
]:
    """Normalize ``(predicted, observed, ambiguous_slots)`` for fieldwork-asymmetric stress matching."""
    if target_stress_transcribed is False:
        pred = [
            cleaned
            for t in predicted
            if (not ignore_boundaries or t not in MORPHOLOGICAL_BOUNDARY_TOKENS)
            and (cleaned := strip_stress_marks(t))
        ]
        obs_indexed: list[tuple[int, str]] = []
        for idx, t in enumerate(observed):
            if ignore_boundaries and t in MORPHOLOGICAL_BOUNDARY_TOKENS:
                continue
            cleaned = strip_stress_marks(t)
            if cleaned:
                obs_indexed.append((idx, cleaned))
        norm_ambig = (
            {
                idx: tuple(
                    cleaned
                    for x in opts
                    if (cleaned := strip_stress_marks(x))
                )
                for idx, opts in ambiguous_slots.items()
            }
            if ambiguous_slots
            else None
        )
        return pred, obs_indexed, norm_ambig

    if target_stress_transcribed is True:
        pred_norm = normalize_stress_to_nucleus(predicted)
        obs_norm = normalize_stress_to_nucleus(observed)
        pred = [
            t
            for t in pred_norm
            if not ignore_boundaries or t not in MORPHOLOGICAL_BOUNDARY_TOKENS
        ]
        # Preserve original indices when token count is unchanged (standard attached-stress case).
        obs_indexed = [
            (idx, t)
            for idx, t in enumerate(obs_norm)
            if not ignore_boundaries or t not in MORPHOLOGICAL_BOUNDARY_TOKENS
        ]
        norm_ambig = None
        if ambiguous_slots and len(obs_norm) == len(observed):
            norm_ambig = {}
            for idx, opts in ambiguous_slots.items():
                _, o_stress = (
                    strip_stress_from_segment(obs_norm[idx])
                    if 0 <= idx < len(obs_norm)
                    else ("", "")
                )
                expanded: list[str] = []
                for x in opts:
                    xn = unicodedata.normalize("NFC", x)
                    expanded.append(xn)
                    if o_stress:
                        expanded.append(apply_stress_mark(xn, o_stress))
                norm_ambig[idx] = tuple(dict.fromkeys(expanded))
        elif ambiguous_slots:
            norm_ambig = {
                idx: tuple(unicodedata.normalize("NFC", x) for x in opts)
                for idx, opts in ambiguous_slots.items()
            }
        return pred, obs_indexed, norm_ambig

    # Legacy exact token comparison when target_stress_transcribed is unspecified.
    pred = [
        unicodedata.normalize("NFC", t)
        for t in predicted
        if not ignore_boundaries or t not in MORPHOLOGICAL_BOUNDARY_TOKENS
    ]
    obs_indexed = [
        (idx, unicodedata.normalize("NFC", t))
        for idx, t in enumerate(observed)
        if not ignore_boundaries or t not in MORPHOLOGICAL_BOUNDARY_TOKENS
    ]
    norm_ambig = (
        {
            idx: tuple(unicodedata.normalize("NFC", x) for x in opts)
            for idx, opts in ambiguous_slots.items()
        }
        if ambiguous_slots
        else None
    )
    return pred, obs_indexed, norm_ambig


def segments_match_target(
    predicted: Sequence[str],
    observed: Sequence[str],
    *,
    ambiguous_slots: Mapping[int, Sequence[str]] | None = None,
    ignore_boundaries: bool = True,
    target_stress_transcribed: bool | None = None,
) -> tuple[bool, bool]:
    """Check whether ``predicted`` matches ``observed``, honoring ``InputForm.ambiguous_slots``.

    When ``target_stress_transcribed`` is ``False``, strips ``ˈ``/``ˌ`` from both sides
    so stress-bearing predictions match unmarked fieldwork doculects cleanly.
    When ``target_stress_transcribed`` is ``True``, normalizes ``ˈ`` to syllable vowel
    nuclei on both sides so onset-attached (``ˈt a``) and nucleus-attached (``t ˈa``)
    conventions agree while stressing the wrong syllable is flagged as a mismatch.

    Returns ``(is_match, used_ambiguous_slot)``.
    """
    pred, obs_indexed, norm_ambig = _prepare_pair_for_stress_comparison(
        predicted,
        observed,
        target_stress_transcribed=target_stress_transcribed,
        ambiguous_slots=ambiguous_slots,
        ignore_boundaries=ignore_boundaries,
    )
    if len(pred) != len(obs_indexed):
        return False, False
    used_ambig = False
    for p_tok, (orig_idx, o_tok) in zip(pred, obs_indexed, strict=True):
        if p_tok == o_tok:
            continue
        opts = norm_ambig.get(orig_idx) if norm_ambig else None
        if opts and p_tok in opts:
            used_ambig = True
            continue
        return False, False
    return True, used_ambig


def stress_aware_feature_ned(
    predicted: Sequence[str],
    observed: Sequence[str],
    *,
    target_stress_transcribed: bool | None = None,
    ambiguous_slots_b: Mapping[int, Sequence[str]] | None = None,
    ignore_boundaries: bool = True,
) -> float:
    """Compute fieldwork-asymmetric 28-feature NED in ``[0.0, 1.0]``."""
    if target_stress_transcribed is False:
        pred_s = strip_stress_from_segments(predicted)
        obs_s = strip_stress_from_segments(observed)
        ambig_s = (
            {
                idx: tuple(
                    c for x in opts if (c := strip_stress_marks(x))
                )
                for idx, opts in ambiguous_slots_b.items()
            }
            if ambiguous_slots_b and len(obs_s) == len(observed)
            else None
        )
        return sequence_feature_ned(
            pred_s,
            obs_s,
            ignore_boundaries=ignore_boundaries,
            ambiguous_slots_b=ambig_s,
        )
    if target_stress_transcribed is True:
        pred_n = normalize_stress_to_nucleus(predicted)
        obs_n = normalize_stress_to_nucleus(observed)
        ambig_n = None
        if ambiguous_slots_b and len(obs_n) == len(observed):
            ambig_n = {}
            for idx, opts in ambiguous_slots_b.items():
                _, o_stress = (
                    strip_stress_from_segment(obs_n[idx])
                    if 0 <= idx < len(obs_n)
                    else ("", "")
                )
                expanded: list[str] = []
                for x in opts:
                    xn = unicodedata.normalize("NFC", x)
                    expanded.append(xn)
                    if o_stress:
                        expanded.append(apply_stress_mark(xn, o_stress))
                ambig_n[idx] = tuple(dict.fromkeys(expanded))
        return sequence_feature_ned(
            pred_n,
            obs_n,
            ignore_boundaries=ignore_boundaries,
            ambiguous_slots_b=ambig_n,
        )
    return sequence_feature_ned(
        predicted,
        observed,
        ignore_boundaries=ignore_boundaries,
        ambiguous_slots_b=ambiguous_slots_b,
    )


def format_taxon_badge(workspace: FamilyWorkspace, node_id: str) -> str:
    """Render visible epistemic provenance badge for a taxon or internal clade."""
    snap = workspace.current_snapshot
    if node_id in workspace.taxa_by_id:
        tspec = workspace.taxa_by_id[node_id]
        if tspec.origin == "llm_reconstructed":
            return f"*{node_id} [LLM-RECON {tspec.subsession_id} | {len(tspec.member_leaf_ids)} lgs]"
        if tspec.origin == "human_steered":
            return f"{node_id} [HUMAN-STEERED]"
        return f"{node_id} [ATTESTED]"
    proto = snap.node_proto_lexicons.get(node_id)
    leaves = workspace.descendant_leaves(node_id)
    if proto is not None:
        return f"*{node_id} [CLADE-PROTO rev={proto.committed_at_rev} {proto.status} | {len(leaves)} lgs]"
    return f"*{node_id} [INTERNAL | {len(leaves)} lgs]"


def render_form_with_ambiguous_slots(form: InputForm | ResolvedNodeForm) -> str:
    """Render segments inline with ``*A[a|o]`` merger notation when ``ambiguous_slots`` is set."""
    parts: list[str] = []
    for idx, seg in enumerate(form.segments):
        opts = form.ambiguous_slots.get(idx)
        if opts:
            parts.append(f"*{seg.upper()}[{'|'.join(opts)}]")
        else:
            parts.extend(expand_stress_for_display((seg,)))
    rendered = " ".join(parts)
    if form.witness_role == "relic_archaism":
        n = form.witness_support_count or 1
        rendered += f" [relic_archaism, n={n}]"
    return rendered


__all__ = [
    "ResolvedNodeForm",
    "format_taxon_badge",
    "render_form_with_ambiguous_slots",
    "resolve_leaf_active_forms",
    "resolve_node_forms",
    "segments_match_target",
    "stress_aware_feature_ned",
    "taxon_has_explicit_stress",
]
