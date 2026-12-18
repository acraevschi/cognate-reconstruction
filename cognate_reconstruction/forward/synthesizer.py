"""Active form synthesis and resolution for ``FamilyWorkspace`` forward verification & node assembly."""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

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
    """Non-destructively strip active workspace prefix/suffix ``MorphemePatternRule``s."""
    phon = [unicodedata.normalize("NFC", t) for t in segments if t not in MORPHOLOGICAL_BOUNDARY_TOKENS]
    if not phon:
        return segments
    cur = list(phon)
    for pat in patterns:
        if pat.language_id != taxon_id:
            continue
        if form_id in pat.exclude_form_ids:
            continue
        if pat.affected_form_ids and form_id not in pat.affected_form_ids:
            continue
        if pat.pos_filter is not None and pos is not None and pat.pos_filter != pos:
            continue
        aff = [unicodedata.normalize("NFC", t) for t in pat.affix_segments]
        k = len(aff)
        if k == 0 or len(cur) - k < pat.min_stem_length:
            continue
        if pat.pattern_kind == "prefix" and cur[:k] == aff:
            cur = cur[k:]
        elif pat.pattern_kind == "suffix" and cur[-k:] == aff:
            cur = cur[:-k]
    return tuple(cur) if cur else tuple(phon)


def resolve_leaf_active_forms(
    workspace: FamilyWorkspace,
    taxon_id: str,
    *,
    concept_ids: Sequence[str] = (),
    exclude_borrowed: bool = True,
    apply_morpheme_patterns: bool = True,
    include_relic_archaisms: bool = False,
) -> tuple[dict[str, list[ResolvedNodeForm]], int]:
    """Resolve active forms for leaf taxon ``taxon_id`` applying all non-destructive overlays.

    Returns ``(forms_by_concept, excluded_borrowed_count)``.
    """
    snap: WorkspaceSnapshot = workspace.current_snapshot
    c_filter = set(concept_ids)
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
        if c_filter and form.concept_id not in c_filter:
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

        # 3. Active workspace segmentation overlay (m*).
        if form.form_id in active_seg_overlay:
            segs = tuple(
                unicodedata.normalize("NFC", t) for t in active_seg_overlay[form.form_id]
            )

        # 4. Non-destructive lexicon-wide morpheme patterns.
        if apply_morpheme_patterns and snap.morpheme_patterns:
            segs = _apply_morpheme_patterns_to_segments(
                form.form_id,
                form.taxon_id,
                segs,
                snap.morpheme_patterns,
                pos=form.pos,
            )

        by_concept[form.concept_id].append(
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

    return dict(by_concept), excluded_borrowed


def resolve_node_forms(
    workspace: FamilyWorkspace,
    node_id: str,
    *,
    concept_ids: Sequence[str] = (),
    exclude_borrowed: bool = True,
    apply_morpheme_patterns: bool = True,
    include_relic_archaisms: bool = False,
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


def segments_match_target(
    predicted: Sequence[str],
    observed: Sequence[str],
    *,
    ambiguous_slots: Mapping[int, Sequence[str]] | None = None,
    ignore_boundaries: bool = True,
) -> tuple[bool, bool]:
    """Check whether ``predicted`` matches ``observed``, honoring ``InputForm.ambiguous_slots``.

    Returns ``(is_match, used_ambiguous_slot)``.
    """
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
    if len(pred) != len(obs_indexed):
        return False, False
    used_ambig = False
    for p_tok, (orig_idx, o_tok) in zip(pred, obs_indexed, strict=True):
        if p_tok == o_tok:
            continue
        opts = ambiguous_slots.get(orig_idx) if ambiguous_slots else None
        if opts and p_tok in {unicodedata.normalize("NFC", x) for x in opts}:
            used_ambig = True
            continue
        return False, False
    return True, used_ambig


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
            parts.append(seg)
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
]
