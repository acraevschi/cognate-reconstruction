"""Deterministic reduplication detection and occurrence-indexed ``FormAnalysis`` builder.

Supports full reduplication (``ʔone+ʔone``, ``efu+efu``), partial CV/CVC
prefixal/suffixal reduplication (``loː+loa``, ``pa-pata``), and discontinuous
morpheme group tagging with ``(unit_id, occurrence_index)`` and ``piece_role``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from cognate_reconstruction.phonology.features import feature_distance
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    NonEmptyStr,
    WorkbenchModel,
)
from cognate_reconstruction.schemas.evidence import EvidencePiece, FormAnalysis


class ReduplicationAnalysis(WorkbenchModel):
    """Structured result of deterministic reduplication detection on one form."""

    is_reduplicated: bool = False
    kind: Literal["none", "full", "partial_prefix", "partial_suffix"] = "none"
    reduplicant_indices: tuple[int, ...] = ()
    base_indices: tuple[int, ...] = ()
    simplex_segments: tuple[NonEmptyStr, ...] = ()
    similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    form_analysis: FormAnalysis | None = None


def _span_similarity(a: Sequence[str], b: Sequence[str]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    total = sum(1.0 - feature_distance(x, y) for x, y in zip(a, b, strict=True))
    return total / float(len(a))


def detect_reduplication(
    segments: Sequence[str],
    *,
    unit_id: str = "cog:stem",
    cognate_set_id: str | None = None,
    boundary_tokens: frozenset[str] = MORPHOLOGICAL_BOUNDARY_TOKENS,
    similarity_threshold: float = 0.80,
) -> ReduplicationAnalysis:
    """Detect full or partial reduplication and emit occurrence-indexed ``FormAnalysis``."""
    segs = tuple(segments)
    if len(segs) < 3:
        return ReduplicationAnalysis(simplex_segments=segs)

    phon_indexed = [
        (idx, tok) for idx, tok in enumerate(segs) if tok not in boundary_tokens
    ]
    n = len(phon_indexed)
    if n < 3:
        return ReduplicationAnalysis(simplex_segments=tuple(t for _, t in phon_indexed))

    phon_toks = [t for _, t in phon_indexed]
    best_kind: Literal["none", "full", "partial_prefix", "partial_suffix"] = "none"
    best_red_pos: tuple[int, ...] = ()
    best_base_pos: tuple[int, ...] = ()
    best_sim = 0.0

    # 1. Full reduplication: XY where len(X) == len(Y) >= 2.
    if n >= 4 and n % 2 == 0:
        half = n // 2
        left = phon_toks[:half]
        right = phon_toks[half:]
        sim = _span_similarity(left, right)
        if sim >= similarity_threshold:
            best_kind = "full"
            best_red_pos = tuple(phon_indexed[i][0] for i in range(half))
            best_base_pos = tuple(phon_indexed[i][0] for i in range(half, n))
            best_sim = sim

    # 2. Partial prefixal reduplication: prefix of length k (2..n//2) matches prefix of remaining base.
    if best_kind == "none":
        for k in range(min(3, n // 2), 1, -1):
            if n - k < k:
                continue
            pref = phon_toks[:k]
            base_head = phon_toks[k : 2 * k]
            sim = _span_similarity(pref, base_head)
            if sim >= similarity_threshold:
                best_kind = "partial_prefix"
                best_red_pos = tuple(phon_indexed[i][0] for i in range(k))
                best_base_pos = tuple(phon_indexed[i][0] for i in range(k, n))
                best_sim = sim
                break

    # 3. Partial suffixal reduplication: suffix of length k matches tail of preceding base.
    if best_kind == "none":
        for k in range(min(3, n // 2), 1, -1):
            if n - k < k:
                continue
            suf = phon_toks[n - k :]
            base_tail = phon_toks[n - 2 * k : n - k]
            sim = _span_similarity(base_tail, suf)
            if sim >= similarity_threshold:
                best_kind = "partial_suffix"
                best_base_pos = tuple(phon_indexed[i][0] for i in range(0, n - k))
                best_red_pos = tuple(phon_indexed[i][0] for i in range(n - k, n))
                best_sim = sim
                break

    if best_kind == "none":
        return ReduplicationAnalysis(
            is_reduplicated=False,
            kind="none",
            simplex_segments=tuple(phon_toks),
        )

    # Build occurrence-indexed FormAnalysis partitioning 0..len(segs)-1 cleanly.
    pieces: list[EvidencePiece] = []
    red_set = set(best_red_pos)
    base_set = set(best_base_pos)
    boundary_idxs = [i for i in range(len(segs)) if i not in red_set and i not in base_set]

    piece_kind: Literal["cognate", "unknown"] = "cognate" if cognate_set_id else "unknown"
    raw_chunks: list[tuple[int, EvidencePiece]] = []
    if best_kind == "partial_suffix":
        raw_chunks.append(
            (
                best_base_pos[0],
                EvidencePiece(
                    unit_id=unit_id,
                    cognate_set_id=cognate_set_id,
                    kind=piece_kind,
                    segment_indices=best_base_pos,
                    occurrence_index=1,
                    piece_role="root",
                ),
            )
        )
        raw_chunks.append(
            (
                best_red_pos[0],
                EvidencePiece(
                    unit_id=unit_id,
                    cognate_set_id=cognate_set_id,
                    kind=piece_kind,
                    segment_indices=best_red_pos,
                    occurrence_index=2,
                    piece_role="reduplicant",
                ),
            )
        )
    else:
        raw_chunks.append(
            (
                best_red_pos[0],
                EvidencePiece(
                    unit_id=unit_id,
                    cognate_set_id=cognate_set_id,
                    kind=piece_kind,
                    segment_indices=best_red_pos,
                    occurrence_index=2,
                    piece_role="reduplicant",
                ),
            )
        )
        raw_chunks.append(
            (
                best_base_pos[0],
                EvidencePiece(
                    unit_id=unit_id,
                    cognate_set_id=cognate_set_id,
                    kind=piece_kind,
                    segment_indices=best_base_pos,
                    occurrence_index=1,
                    piece_role="root",
                ),
            )
        )
    for b_idx in boundary_idxs:
        raw_chunks.append(
            (
                b_idx,
                EvidencePiece(
                    unit_id=f"boundary:redup:{b_idx}",
                    cognate_set_id=None,
                    kind="boundary",
                    segment_indices=(b_idx,),
                ),
            )
        )

    raw_chunks.sort(key=lambda item: item[0])
    pieces = [p for _, p in raw_chunks]
    analysis = FormAnalysis(
        pieces=tuple(pieces),
        order_status="model_claim",
        claim="model",
        notes=(f"reduplication:{best_kind}",),
    )
    simplex = tuple(segs[i] for i in best_base_pos)
    return ReduplicationAnalysis(
        is_reduplicated=True,
        kind=best_kind,
        reduplicant_indices=best_red_pos,
        base_indices=best_base_pos,
        simplex_segments=simplex,
        similarity=round(best_sim, 4),
        form_analysis=analysis,
    )


__all__ = [
    "ReduplicationAnalysis",
    "detect_reduplication",
]
