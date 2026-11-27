"""Retrieve outgroup tokens for exact approved child columns via sequence-to-profile DP.

Each outgroup form is aligned directly against the fixed child MSA profile
(`alignment.members` + `alignment.evidence_columns`), scoring segment identity
and SCA sound-class similarity against gap penalties. Because the child profile
is never re-aligned from scratch:

- `AlignmentOverride`s are honored automatically (child columns never shift).
- Identical `(child_profile, out_tokens)` queries are deduplicated in O(1).
- Unknown IPA/tone tokens never crash alignment.
- Massive outgroup sets are capped deterministically by phylogenetic proximity /
  attestation priority so large trees never hit the 250k column cap.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence
from functools import lru_cache

from cognate_reconstruction.agent.schemas import LocalOutgroupWitness
from cognate_reconstruction.agent.tools.errors import ToolInputError
from cognate_reconstruction.alignment.units import (
    MAX_NODE_TUPLES,
    MAX_PROJECTED_COLUMNS,
    source_analyses,
)
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.evidence import PieceSource
from cognate_reconstruction.schemas.traversal import EvidenceKind, EvidenceRelation

MAX_OUTGROUP_VARIETIES_PER_QUERY: int = 32
"""Cap on outside varieties aligned per `local_witnesses` query (prioritizing closest outgroups)."""

_GAP_PROFILE_PENALTY: float = -2.0
_GAP_PROFILE_PARTIAL_PENALTY: float = -1.5
_GAP_OUTGROUP_PENALTY: float = -2.0
_EXACT_MATCH_SCORE: float = 12.0
_BOUNDARY_EXACT_SCORE: float = 8.0
_BOUNDARY_OTHER_SCORE: float = 6.0
_BOUNDARY_MISMATCH_SCORE: float = -12.0
_UNKNOWN_MISMATCH_SCORE: float = -3.0

_SCA_MODEL = None
_SCA_LOAD_ATTEMPTED = False


def _get_sca_model():
    global _SCA_MODEL, _SCA_LOAD_ATTEMPTED
    if not _SCA_LOAD_ATTEMPTED:
        _SCA_LOAD_ATTEMPTED = True
        try:
            from lingpy.data.model import Model

            _SCA_MODEL = Model("sca")
        except Exception:
            _SCA_MODEL = None
    return _SCA_MODEL


@lru_cache(maxsize=8192)
def _sca_class(token: str) -> str:
    if token in MORPHOLOGICAL_BOUNDARY_TOKENS:
        return "_"
    model = _get_sca_model()
    if model is None:
        return "0"
    try:
        from lingpy.sequence.sound_classes import tokens2class

        classes = tokens2class([token], model)
        return str(classes[0]) if classes else "0"
    except Exception:
        return "0"


@lru_cache(maxsize=32768)
def _token_similarity(left: str, right: str) -> float:
    left_boundary = left in MORPHOLOGICAL_BOUNDARY_TOKENS
    right_boundary = right in MORPHOLOGICAL_BOUNDARY_TOKENS
    if left_boundary or right_boundary:
        if left_boundary and right_boundary:
            return _BOUNDARY_EXACT_SCORE if left == right else _BOUNDARY_OTHER_SCORE
        return _BOUNDARY_MISMATCH_SCORE
    if left == right:
        return _EXACT_MATCH_SCORE
    c_left = _sca_class(left)
    c_right = _sca_class(right)
    if c_left in ("0", "_") or c_right in ("0", "_"):
        return _UNKNOWN_MISMATCH_SCORE
    model = _get_sca_model()
    if model is not None:
        try:
            return float(model.scorer[c_left, c_right])
        except Exception:
            pass
    return 6.0 if c_left == c_right else -4.0


def _column_match_score(
    col_tokens: tuple[str | None, ...],
    out_token: str,
) -> float:
    present = [tok for tok in col_tokens if tok is not None]
    if not present:
        return -10.0
    sims = [_token_similarity(tok, out_token) for tok in present]
    mean_sim = sum(sims) / len(sims)
    max_sim = max(sims)
    return 0.5 * max_sim + 0.5 * mean_sim


def align_sequence_to_profile(
    profile: tuple[tuple[str | None, ...], ...],
    out_tokens: tuple[str, ...],
) -> tuple[int | None, ...]:
    """Globally align `out_tokens` against fixed child MSA `profile` via Needleman-Wunsch DP.

    Returns a tuple of length `len(profile)` where entry `j` is the 0-based
    index into `out_tokens` aligned to fixed profile column `j`, or `None` if
    the outgroup has a gap at column `j`.
    """
    m = len(profile)
    n = len(out_tokens)
    if m == 0:
        return ()
    if n == 0:
        return (None,) * m

    gap_col = [
        _GAP_PROFILE_PARTIAL_PENALTY if None in col else _GAP_PROFILE_PENALTY
        for col in profile
    ]

    # dp[j][i] = best score aligning profile[:j] with out_tokens[:i]
    # back[j][i]: 0 = match (j-1, i-1), 1 = gap in outgroup (j-1, i), 2 = gap in profile (j, i-1)
    neg_inf = float("-inf")
    dp = [[neg_inf] * (n + 1) for _ in range(m + 1)]
    back = [[0] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = 0.0
    for j in range(1, m + 1):
        dp[j][0] = dp[j - 1][0] + gap_col[j - 1]
        back[j][0] = 1
    for i in range(1, n + 1):
        dp[0][i] = dp[0][i - 1] + _GAP_OUTGROUP_PENALTY
        back[0][i] = 2

    for j in range(1, m + 1):
        col = profile[j - 1]
        g_col = gap_col[j - 1]
        dp_j = dp[j]
        dp_prev = dp[j - 1]
        back_j = back[j]
        for i in range(1, n + 1):
            match_score = dp_prev[i - 1] + _column_match_score(col, out_tokens[i - 1])
            del_score = dp_prev[i] + g_col
            ins_score = dp_j[i - 1] + _GAP_OUTGROUP_PENALTY
            # Deterministic tie-breaking: match > gap-in-outgroup > gap-in-profile
            best = match_score
            move = 0
            if del_score > best:
                best = del_score
                move = 1
            if ins_score > best:
                best = ins_score
                move = 2
            dp_j[i] = best
            back_j[i] = move

    mapping: list[int | None] = [None] * m
    j, i = m, n
    while j > 0 or i > 0:
        move = back[j][i]
        if move == 0:
            mapping[j - 1] = i - 1
            j -= 1
            i -= 1
        elif move == 1:
            mapping[j - 1] = None
            j -= 1
        else:
            i -= 1
    return tuple(mapping)


def _tree_hop_distances(tree: object, target_node_id: str) -> dict[str, int]:
    """Compute unweighted topological hop distances from `target_node_id` on a tree if available."""
    if tree is None:
        return {}
    root = getattr(tree, "root", tree)
    adj: dict[str, list[str]] = defaultdict(list)

    def _walk(node: object) -> None:
        nid = getattr(node, "node_id", None) or getattr(node, "name", None)
        children = getattr(node, "children", ()) or ()
        for child in children:
            cid = getattr(child, "node_id", None) or getattr(child, "name", None)
            if nid and cid:
                adj[str(nid)].append(str(cid))
                adj[str(cid)].append(str(nid))
            _walk(child)

    _walk(root)
    if target_node_id not in adj:
        return {}
    dist = {target_node_id: 0}
    queue = deque([target_node_id])
    while queue:
        curr = queue.popleft()
        for nxt in adj[curr]:
            if nxt not in dist:
                dist[nxt] = dist[curr] + 1
                queue.append(nxt)
    return dist


def _select_outside_varieties(
    context,
    outside: Sequence,
    reading_concepts: set[str],
    *,
    max_outgroups: int = MAX_OUTGROUP_VARIETIES_PER_QUERY,
) -> tuple:
    """Select up to `max_outgroups` outside varieties, prioritizing closest outgroups."""
    if len(outside) <= max_outgroups:
        return tuple(outside)
    distances = _tree_hop_distances(
        getattr(context, "tree", None),
        getattr(context, "node_id", ""),
    )

    def _rank_key(indexed_item: tuple[int, object]) -> tuple[int, int, int, int, int]:
        orig_idx, item = indexed_item
        is_outgroup = 0 if item.relation is EvidenceRelation.OUTGROUP else 1
        hop = distances.get(item.node_id, 10**6)
        is_observed = 0 if item.kind is EvidenceKind.OBSERVED else 1
        shared = len(
            {form.concept_id for form in item.lexicon.forms} & reading_concepts
        )
        return (is_outgroup, hop, is_observed, -shared, orig_idx)

    ranked = sorted(enumerate(outside), key=_rank_key)
    return tuple(item for _, item in ranked[:max_outgroups])


def local_witnesses(
    context,
    reading,
    outside,
    *,
    segmentation_overlay_id=None,
    column_ids=None,
    absence_observations=None,
    max_outgroups: int = MAX_OUTGROUP_VARIETIES_PER_QUERY,
):
    if column_ids is not None and not column_ids:
        return (), {
            "unit_form_pairs": 0,
            "projected_columns": 0,
            "alignment_calls": 0,
            "outgroups_considered": 0,
            "outgroups_total": len(outside),
        }

    reading_concepts = {alignment.concept_id for alignment in reading.alignments}
    selected_outside = _select_outside_varieties(
        context,
        outside,
        reading_concepts,
        max_outgroups=max_outgroups,
    )
    outside_forms = {
        item.node_id: [
            (form, analysis)
            for form in context.evidence_lexicon(
                item.node_id, segmentation_overlay_id
            ).forms
            if form.concept_id in reading_concepts
            for analysis in source_analyses(form)
        ]
        for item in selected_outside
    }
    outside_forms_by_concept: dict[tuple[str, str], list] = defaultdict(list)
    for node_id, pairs in outside_forms.items():
        for form, analysis in pairs:
            outside_forms_by_concept[(node_id, form.concept_id)].append(
                (form, analysis)
            )

    jobs = []
    projected = 0
    for alignment in reading.alignments:
        rows = {m.variety_id: m.aligned_segments for m in alignment.members}
        width = len(alignment.members[0].aligned_segments) if alignment.members else 0
        units = defaultdict(list)
        for index, col in enumerate(alignment.evidence_columns):
            units[col.unit_id].append(index)
        for unit, indices in units.items():
            if column_ids is not None and not any(
                alignment.evidence_columns[i].column_id in column_ids for i in indices
            ):
                continue
            local = alignment.evidence_columns[indices[0]]
            profile = tuple(
                tuple(
                    rows[node][i]
                    if node in rows and i < len(rows[node])
                    else None
                    for node in reading.variety_ids
                )
                for i in indices
            )
            # A single unknown whole unit may be compared with an unknown whole
            # outgroup form. Known or partial units require a supplied matching ID.
            unknown_whole = (
                len(units) == 1
                and local.kind == "whole"
                and local.etymon_id is None
            )
            for item in selected_outside:
                for form, analysis in outside_forms_by_concept.get(
                    (item.node_id, alignment.concept_id), ()
                ):
                    pieces = [p for p in analysis.pieces if p.unit_id == unit]
                    if (
                        not pieces
                        and unknown_whole
                        and len(analysis.pieces) == 1
                        and analysis.pieces[0].kind == "whole"
                    ):
                        pieces = list(analysis.pieces)
                    if not pieces:
                        continue
                    piece = pieces[0]
                    if local.etymon_id is not None and piece.cognate_set_id != local.etymon_id:
                        continue
                    out_tokens = tuple(form.segments[i] for i in piece.segment_indices)
                    if not out_tokens:
                        continue
                    projected += len(indices)
                    jobs.append(
                        (
                            alignment,
                            indices,
                            profile,
                            item.node_id,
                            form,
                            piece,
                            out_tokens,
                        )
                    )
                    if len(jobs) > MAX_NODE_TUPLES or projected > MAX_PROJECTED_COLUMNS:
                        raise ToolInputError(
                            f"outgroup comparison requires at least {len(jobs)} unit/form pairs and "
                            f"{projected} projected columns; limits {MAX_NODE_TUPLES}/{MAX_PROJECTED_COLUMNS}; "
                            "no alignment run or alternatives discarded",
                            code="alignment-failed",
                        )

    found = {}
    dp_cache: dict[
        tuple[tuple[tuple[str | None, ...], ...], tuple[str, ...]],
        tuple[int | None, ...],
    ] = {}
    for alignment, indices, profile, outside_id, form, piece, out_tokens in jobs:
        key = (profile, out_tokens)
        mapping = dp_cache.get(key)
        if mapping is None:
            mapping = align_sequence_to_profile(profile, out_tokens)
            dp_cache[key] = mapping
        for prof_pos, col_idx in enumerate(indices):
            local = alignment.evidence_columns[col_idx]
            if column_ids is not None and local.column_id not in column_ids:
                continue
            out_idx = mapping[prof_pos]
            if out_idx is None:
                if absence_observations is not None:
                    absence_observations[
                        (local.column_id, outside_id, form.form_id, piece.unit_id)
                    ] = (alignment.concept_id, outside_id)
                continue
            out_token = out_tokens[out_idx]
            out_position = piece.segment_indices[out_idx]
            source = PieceSource(
                form_id=form.form_id,
                membership_id=next(
                    (s.membership_id for s in piece.sources if s.form_id == form.form_id),
                    None,
                ),
                cognate_set_id=piece.cognate_set_id,
                segment_indices=(out_position,),
            )
            witness = LocalOutgroupWitness(
                concept_id=alignment.concept_id,
                unit_id=local.unit_id,
                evidence_column_id=local.column_id,
                node_id=outside_id,
                segment=out_token,
                source_positions=(*local.sources, source),
            )
            found[(local.column_id, outside_id, source)] = witness

    return tuple(found.values()), {
        "unit_form_pairs": len(jobs),
        "projected_columns": projected,
        "alignment_calls": len(dp_cache),
        "outgroups_considered": len(selected_outside),
        "outgroups_total": len(outside),
    }


__all__ = [
    "MAX_OUTGROUP_VARIETIES_PER_QUERY",
    "align_sequence_to_profile",
    "local_witnesses",
]
