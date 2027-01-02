"""Lexicon-wide morpheme pattern consistency & conservative ``attested``-only orthography overlays.

Provides:
- Unified 5-kind morpheme pattern matcher/splitter (``prefix``, ``suffix``, ``infix``,
  ``circumfix``, ``reduplication``) shared across ``workspace``, ``forward/synthesizer.py``,
  ``workspace/topology.py``, ``forward/verifier.py``, and ``alignment/units.py`` via ``m*`` overlays.
- ``apply_morpheme_pattern``: dry-run preview (Class C) & lexicon-wide commit (Class A1)
  enforcing ``matched_count >= 3`` unless ``irregular_exception=True`` with ``exception_form_ids``.
- ``remove_morpheme_pattern``: clean retraction of ``mp*`` + active ``m*`` rebuild + localized re-bind.
- ``emend_form_orthography``: strict ``origin == 'attested'`` guard + stale-read guard + non-destructive ``e*``.
- ``revert_orthography_emendation``: clean retraction of ``e*`` + localized ``units-v3`` re-bind.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NoReturn

from cognate_reconstruction.alignment.short_ids import WorkspaceIdAllocator
from cognate_reconstruction.morphology.reduplication import detect_reduplication
from cognate_reconstruction.phonology.features import (
    STRESS_MARKS,
    parse_bipa_segment,
    reattach_standalone_stress_tokens,
    sequence_feature_ned,
    strip_stress_marks,
)
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.evidence import EvidencePiece, FormAnalysis
from cognate_reconstruction.schemas.lexical_repairs import (
    ApplyMorphemePatternResult,
    EmendFormOrthographyResult,
    MorphemeBoundaryMarker,
    MorphemePatternKind,
    MorphemePatternSampleSplit,
    OrthographyErrorKind,
    RemoveMorphemePatternResult,
    RevertOrthographyEmendationResult,
)
from cognate_reconstruction.schemas.workspace import (
    MorphemePatternRule,
    OrthographyEmendation,
    WorkspaceSnapshot,
)

if TYPE_CHECKING:
    from cognate_reconstruction.workspace.state import FamilyWorkspace

MIN_LEXICON_WIDE_PATTERN_MATCHES: int = 3
EMENDATION_OVERUSE_WARNING_RATIO: float = 0.02

_CIRCUMFIX_SEPARATORS: frozenset[str] = frozenset({"...", "_", "*", "~", "+", "-"})
_REDUP_FULL_TAGS: frozenset[str] = frozenset({"FULL", "STEM", "RED"})
_REDUP_CV_TAGS: frozenset[str] = frozenset({"CV"})
_REDUP_CVC_TAGS: frozenset[str] = frozenset({"CVC"})
_REDUP_AUTO_TAGS: frozenset[str] = frozenset({"AUTO", "PARTIAL", "PREFIX_PARTIAL"})


@dataclass(frozen=True)
class MorphemePatternMatch:
    """Deterministic match & split outcome for one form against one morpheme pattern."""

    matched: bool
    stem_segments: tuple[str, ...]
    segmented_segments: tuple[str, ...]
    skipped_reason: str | None = None
    affix_positions: tuple[int, ...] = ()
    stem_positions: tuple[int, ...] = ()


def _raise_tool_error(
    message: str,
    *,
    code: str,
    remediation: str | None = None,
) -> NoReturn:
    from cognate_reconstruction.agent.error_codes import ToolInputError

    raise ToolInputError(message, code=code, remediation=remediation)


def _norm_tok(token: str) -> str:
    return unicodedata.normalize("NFC", token)


def _strip_boundaries(segments: Sequence[str]) -> tuple[str, ...]:
    return tuple(_norm_tok(t) for t in segments if t not in MORPHOLOGICAL_BOUNDARY_TOKENS)


def parse_circumfix_spec(
    affix_segments: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Parse ``affix_segments`` into ``(prefix_segments, suffix_segments)`` for ``circumfix``.

    Accepted formats:
    1. Explicit interior separator token (``"..."``, ``"_"``, ``"*"``, ``"~"``, ``"+"``, ``"-"``),
       e.g., ``("k", "a", "...", "a", "n") -> (("k", "a"), ("a", "n"))``.
    2. Single compound token containing ``"..."`` or ``"_"``, e.g., ``("ka...an",)`` or
       ``("k a...a n",)`` (split by whitespace or character segments).
    3. Exact 2-segment pair ``(prefix_seg, suffix_seg)`` when no separator token is used,
       e.g., ``("k", "n") -> (("k",), ("n",))``.
    """
    normed = tuple(_norm_tok(t) for t in affix_segments)
    sep_indices = [i for i, tok in enumerate(normed) if tok in _CIRCUMFIX_SEPARATORS]
    if sep_indices:
        if len(sep_indices) != 1:
            _raise_tool_error(
                f"Circumfix affix_segments {list(normed)} must contain exactly one interior separator.",
                code="invalid-morpheme-pattern",
                remediation="Use e.g. ['k', 'a', '...', 'a', 'n'] with a single '...' separator.",
            )
        idx = sep_indices[0]
        pref = normed[:idx]
        suff = normed[idx + 1 :]
        if not pref or not suff:
            _raise_tool_error(
                f"Circumfix affix_segments {list(normed)} must have non-empty prefix and suffix around separator.",
                code="invalid-morpheme-pattern",
                remediation="Provide >= 1 segment before and after '...' (e.g., ['k', 'a', '...', 'a', 'n']).",
            )
        return pref, suff

    if len(normed) == 1:
        raw = normed[0]
        for delim in ("...", "_"):
            if delim in raw:
                left_s, right_s = raw.split(delim, 1)
                left_toks = tuple(left_s.split()) if " " in left_s else tuple(left_s)
                right_toks = tuple(right_s.split()) if " " in right_s else tuple(right_s)
                if left_toks and right_toks:
                    return left_toks, right_toks
        _raise_tool_error(
            f"Circumfix affix_segments {list(normed)} must specify both prefix and suffix.",
            code="invalid-morpheme-pattern",
            remediation="Use an interior '...' separator (e.g., ['k', 'a', '...', 'a', 'n']) or a 2-segment pair ['k', 'n'].",
        )

    if len(normed) == 2:
        return (normed[0],), (normed[1],)

    _raise_tool_error(
        f"Ambiguous circumfix affix_segments {list(normed)} with {len(normed)} tokens and no separator.",
        code="invalid-morpheme-pattern",
        remediation="Insert an explicit '...' or '_' separator between prefix and suffix segments (e.g., ['k', 'a', '...', 'a', 'n']).",
    )


def _is_vowel_seg(seg: str) -> bool:
    parsed = parse_bipa_segment(seg)
    return parsed.features.get("syllabic") == "+"


def _is_consonant_seg(seg: str) -> bool:
    parsed = parse_bipa_segment(seg)
    return parsed.features.get("consonantal") == "+" or parsed.features.get("syllabic") == "-"


def validate_morpheme_pattern_spec(
    pattern_kind: MorphemePatternKind,
    affix_segments: Sequence[str],
) -> None:
    """Validate ``affix_segments`` syntax for any of the 5 ``pattern_kind``s."""
    if not affix_segments:
        _raise_tool_error(
            "affix_segments must contain at least 1 segment.",
            code="invalid-morpheme-pattern",
            remediation="Provide >= 1 non-empty segment tokens.",
        )
    if pattern_kind == "circumfix":
        parse_circumfix_spec(affix_segments)
        return
    if pattern_kind in {"prefix", "suffix", "infix"}:
        if any(t in MORPHOLOGICAL_BOUNDARY_TOKENS for t in affix_segments):
            _raise_tool_error(
                f"affix_segments for {pattern_kind!r} must contain phonetic segments only, not '+'/'-': {list(affix_segments)}.",
                code="invalid-morpheme-pattern",
                remediation="Pass bare affix segments (e.g., ['t', 'a']) and configure boundary_marker separately.",
            )


def match_morpheme_pattern(
    segments: Sequence[str],
    *,
    pattern_kind: MorphemePatternKind,
    affix_segments: Sequence[str],
    boundary_marker: MorphemeBoundaryMarker = "-",
    min_stem_length: int = 2,
) -> MorphemePatternMatch:
    """Deterministically match and segment one form across all 5 ``pattern_kind``s.

    Works uniformly on raw or previously segmented forms (operates over phonetic tokens).
    When ``affix_segments`` carries no stress mark, matching is stress-insensitive while
    preserving original stress marks in ``stem_segments`` and ``segmented_segments``.
    """
    phon = _strip_boundaries(reattach_standalone_stress_tokens(segments))
    if not phon:
        return MorphemePatternMatch(False, phon, tuple(segments))

    aff = reattach_standalone_stress_tokens(affix_segments)
    k = len(aff)
    n = len(phon)
    aff_has_stress = any(ch in tok for tok in aff for ch in STRESS_MARKS)
    phon_cmp = phon if aff_has_stress else tuple(strip_stress_marks(t) for t in phon)

    if pattern_kind == "prefix":
        if k == 0 or n <= k or phon_cmp[:k] != aff:
            return MorphemePatternMatch(False, phon, phon)
        matched_aff = phon[:k]
        stem = phon[k:]
        if len(stem) < min_stem_length:
            return MorphemePatternMatch(False, phon, phon, skipped_reason="below_min_stem_length")
        segmented = (*matched_aff, boundary_marker, *stem)
        return MorphemePatternMatch(
            matched=True,
            stem_segments=stem,
            segmented_segments=segmented,
            affix_positions=tuple(range(0, k)),
            stem_positions=tuple(range(k, n)),
        )

    if pattern_kind == "suffix":
        if k == 0 or n <= k or phon_cmp[-k:] != aff:
            return MorphemePatternMatch(False, phon, phon)
        stem = phon[:-k]
        matched_aff = phon[-k:]
        if len(stem) < min_stem_length:
            return MorphemePatternMatch(False, phon, phon, skipped_reason="below_min_stem_length")
        segmented = (*stem, boundary_marker, *matched_aff)
        return MorphemePatternMatch(
            matched=True,
            stem_segments=stem,
            segmented_segments=segmented,
            affix_positions=tuple(range(n - k, n)),
            stem_positions=tuple(range(0, n - k)),
        )

    if pattern_kind == "infix":
        if k == 0 or n < k + 2:
            return MorphemePatternMatch(False, phon, phon)
        # Strict interior match: 1 <= pos <= n - k - 1 (earliest post-onset site first)
        for pos in range(1, n - k):
            if phon_cmp[pos : pos + k] == aff:
                left = phon[:pos]
                matched_aff = phon[pos : pos + k]
                right = phon[pos + k :]
                stem = left + right
                if len(stem) < min_stem_length:
                    return MorphemePatternMatch(
                        False, phon, phon, skipped_reason="below_min_stem_length"
                    )
                segmented = (*left, boundary_marker, *matched_aff, boundary_marker, *right)
                return MorphemePatternMatch(
                    matched=True,
                    stem_segments=stem,
                    segmented_segments=segmented,
                    affix_positions=tuple(range(pos, pos + k)),
                    stem_positions=tuple(range(0, pos)) + tuple(range(pos + k, n)),
                )
        return MorphemePatternMatch(False, phon, phon)

    if pattern_kind == "circumfix":
        pref, suff = parse_circumfix_spec(aff)
        lp, ls = len(pref), len(suff)
        if n <= lp + ls:
            return MorphemePatternMatch(False, phon, phon)
        circ_has_stress = any(ch in tok for tok in (*pref, *suff) for ch in STRESS_MARKS)
        circ_phon_cmp = phon if circ_has_stress else tuple(strip_stress_marks(t) for t in phon)
        if circ_phon_cmp[:lp] != pref or circ_phon_cmp[-ls:] != suff:
            return MorphemePatternMatch(False, phon, phon)
        matched_pref = phon[:lp]
        stem = phon[lp : n - ls]
        matched_suff = phon[n - ls :]
        if len(stem) < min_stem_length:
            return MorphemePatternMatch(False, phon, phon, skipped_reason="below_min_stem_length")
        segmented = (*matched_pref, boundary_marker, *stem, boundary_marker, *matched_suff)
        return MorphemePatternMatch(
            matched=True,
            stem_segments=stem,
            segmented_segments=segmented,
            affix_positions=tuple(range(0, lp)) + tuple(range(n - ls, n)),
            stem_positions=tuple(range(lp, n - ls)),
        )

    # pattern_kind == "reduplication"
    phon_nostress = tuple(strip_stress_marks(t) for t in phon)
    upper_joined = "".join(t.upper() for t in aff)
    if (len(aff) == 1 and aff[0].upper() in _REDUP_FULL_TAGS) or upper_joined in _REDUP_FULL_TAGS:
        if n >= 4 and n % 2 == 0:
            half = n // 2
            if phon_nostress[:half] == phon_nostress[half:]:
                stem = phon[half:]
                if len(stem) < min_stem_length:
                    return MorphemePatternMatch(
                        False, phon, phon, skipped_reason="below_min_stem_length"
                    )
                segmented = (*phon[:half], boundary_marker, *stem)
                return MorphemePatternMatch(
                    matched=True,
                    stem_segments=stem,
                    segmented_segments=segmented,
                    affix_positions=tuple(range(0, half)),
                    stem_positions=tuple(range(half, n)),
                )
        return MorphemePatternMatch(False, phon, phon)

    if upper_joined in _REDUP_CV_TAGS:
        if (
            n >= 4
            and phon_nostress[0:2] == phon_nostress[2:4]
            and _is_consonant_seg(phon_nostress[0])
            and _is_vowel_seg(phon_nostress[1])
        ):
            stem = phon[2:]
            if len(stem) < min_stem_length:
                return MorphemePatternMatch(
                    False, phon, phon, skipped_reason="below_min_stem_length"
                )
            segmented = (*phon[:2], boundary_marker, *stem)
            return MorphemePatternMatch(
                matched=True,
                stem_segments=stem,
                segmented_segments=segmented,
                affix_positions=(0, 1),
                stem_positions=tuple(range(2, n)),
            )
        return MorphemePatternMatch(False, phon, phon)

    if upper_joined in _REDUP_CVC_TAGS:
        if (
            n >= 6
            and phon_nostress[0:3] == phon_nostress[3:6]
            and _is_consonant_seg(phon_nostress[0])
            and _is_vowel_seg(phon_nostress[1])
            and _is_consonant_seg(phon_nostress[2])
        ):
            stem = phon[3:]
            if len(stem) < min_stem_length:
                return MorphemePatternMatch(
                    False, phon, phon, skipped_reason="below_min_stem_length"
                )
            segmented = (*phon[:3], boundary_marker, *stem)
            return MorphemePatternMatch(
                matched=True,
                stem_segments=stem,
                segmented_segments=segmented,
                affix_positions=(0, 1, 2),
                stem_positions=tuple(range(3, n)),
            )
        return MorphemePatternMatch(False, phon, phon)

    if len(aff) == 1 and aff[0].upper() in _REDUP_AUTO_TAGS:
        red = detect_reduplication(phon, similarity_threshold=0.88)
        if not red.is_reduplicated:
            return MorphemePatternMatch(False, phon, phon)
        if aff[0].upper() == "PREFIX_PARTIAL" and red.kind != "partial_prefix":
            return MorphemePatternMatch(False, phon, phon)
        stem = tuple(red.simplex_segments)
        if len(stem) < min_stem_length:
            return MorphemePatternMatch(
                False, phon, phon, skipped_reason="below_min_stem_length"
            )
        red_segs = tuple(phon[i] for i in red.reduplicant_indices)
        if red.kind == "partial_suffix":
            segmented = (*stem, boundary_marker, *red_segs)
        else:
            segmented = (*red_segs, boundary_marker, *stem)
        return MorphemePatternMatch(
            matched=True,
            stem_segments=stem,
            segmented_segments=segmented,
            affix_positions=red.reduplicant_indices,
            stem_positions=red.base_indices,
        )

    # Explicit literal reduplicant copy (e.g., ('p','a') matching 'p a p a t' or 't a p a p a')
    if n >= 2 * k and phon_cmp[:k] == aff and phon_cmp[k : 2 * k] == aff:
        stem = phon[k:]
        if len(stem) < min_stem_length:
            return MorphemePatternMatch(
                False, phon, phon, skipped_reason="below_min_stem_length"
            )
        segmented = (*phon[:k], boundary_marker, *stem)
        return MorphemePatternMatch(
            matched=True,
            stem_segments=stem,
            segmented_segments=segmented,
            affix_positions=tuple(range(0, k)),
            stem_positions=tuple(range(k, n)),
        )
    if n >= 2 * k and phon_cmp[-k:] == aff and phon_cmp[-2 * k : -k] == aff:
        stem = phon[:-k]
        if len(stem) < min_stem_length:
            return MorphemePatternMatch(
                False, phon, phon, skipped_reason="below_min_stem_length"
            )
        segmented = (*stem, boundary_marker, *phon[-k:])
        return MorphemePatternMatch(
            matched=True,
            stem_segments=stem,
            segmented_segments=segmented,
            affix_positions=tuple(range(n - k, n)),
            stem_positions=tuple(range(0, n - k)),
        )
    return MorphemePatternMatch(False, phon, phon)


def build_morpheme_pattern_form_analysis(
    match: MorphemePatternMatch,
    *,
    pattern_id: str,
    pattern_kind: MorphemePatternKind,
    cognate_set_id: str | None = None,
) -> FormAnalysis | None:
    """Build an occurrence-/role-annotated ``FormAnalysis`` over ``match.segmented_segments``."""
    if not match.matched:
        return None
    segs = match.segmented_segments
    # Map phonetic index -> segmented index
    phon_to_seg_idx = [
        idx for idx, tok in enumerate(segs) if tok not in MORPHOLOGICAL_BOUNDARY_TOKENS
    ]
    stem_seg_idxs = tuple(phon_to_seg_idx[i] for i in match.stem_positions)
    affix_seg_idxs = tuple(phon_to_seg_idx[i] for i in match.affix_positions)
    boundary_seg_idxs = [
        idx for idx, tok in enumerate(segs) if tok in MORPHOLOGICAL_BOUNDARY_TOKENS
    ]

    # Split index lists into contiguous runs so FormAnalysis pieces are strictly contiguous!
    def _contiguous_runs(indices: Sequence[int]) -> list[tuple[int, ...]]:
        if not indices:
            return []
        ordered = sorted(indices)
        runs: list[list[int]] = [[ordered[0]]]
        for val in ordered[1:]:
            if val == runs[-1][-1] + 1:
                runs[-1].append(val)
            else:
                runs.append([val])
        return [tuple(r) for r in runs]

    stem_runs = _contiguous_runs(stem_seg_idxs)
    affix_runs = _contiguous_runs(affix_seg_idxs)
    root_unit = f"cog:{cognate_set_id}" if cognate_set_id else f"stem:{pattern_id}"
    piece_kind: Literal["cognate", "unknown"] = "cognate" if cognate_set_id else "unknown"
    stem_group = f"disc:stem:{pattern_id}" if len(stem_runs) > 1 else None
    affix_group = f"disc:affix:{pattern_id}" if len(affix_runs) > 1 else None

    raw_pieces: list[tuple[int, EvidencePiece]] = []
    for idx_run, run in enumerate(stem_runs, start=1):
        uid = root_unit if idx_run == 1 else f"{root_unit}#{idx_run}"
        raw_pieces.append(
            (
                run[0],
                EvidencePiece(
                    unit_id=uid,
                    cognate_set_id=cognate_set_id,
                    kind=piece_kind,
                    segment_indices=run,
                    occurrence_index=idx_run,
                    piece_role="root",
                    discontinuous_group_id=stem_group,
                ),
            )
        )

    for idx_run, run in enumerate(affix_runs, start=1):
        if pattern_kind == "reduplication":
            role: Literal["prefix", "suffix", "infix", "reduplicant"] = "reduplicant"
            uid = f"redup:{pattern_id}"
        elif pattern_kind == "circumfix":
            role = "prefix" if idx_run == 1 else "suffix"
            uid = f"affix:{pattern_id}" if idx_run == 1 else f"affix:{pattern_id}#{idx_run}"
        elif pattern_kind == "prefix":
            role = "prefix"
            uid = f"affix:{pattern_id}"
        elif pattern_kind == "suffix":
            role = "suffix"
            uid = f"affix:{pattern_id}"
        else:
            role = "infix"
            uid = f"affix:{pattern_id}"
        raw_pieces.append(
            (
                run[0],
                EvidencePiece(
                    unit_id=uid,
                    cognate_set_id=None,
                    kind="unknown",
                    segment_indices=run,
                    occurrence_index=2 if pattern_kind == "reduplication" else idx_run,
                    piece_role=role,
                    discontinuous_group_id=affix_group,
                ),
            )
        )

    for b_idx in boundary_seg_idxs:
        raw_pieces.append(
            (
                b_idx,
                EvidencePiece(
                    unit_id=f"boundary:{pattern_id}:{b_idx}",
                    cognate_set_id=None,
                    kind="boundary",
                    segment_indices=(b_idx,),
                ),
            )
        )

    raw_pieces.sort(key=lambda item: item[0])
    return FormAnalysis(
        pieces=tuple(p for _, p in raw_pieces),
        order_status="model_claim",
        claim="model",
        notes=(f"morpheme_pattern:{pattern_id}:{pattern_kind}",),
    )


def _sanitize_segmented_tokens(segments: Sequence[str]) -> tuple[str, ...]:
    """Normalize tokens, reattach standalone stress, collapse duplicate boundaries, and trim edges."""
    normed = reattach_standalone_stress_tokens(tuple(_norm_tok(t) for t in segments))
    out: list[str] = []
    for tok in normed:
        if tok in MORPHOLOGICAL_BOUNDARY_TOKENS:
            if not out:
                continue
            if out[-1] in MORPHOLOGICAL_BOUNDARY_TOKENS:
                if tok == "+":
                    out[-1] = "+"
                continue
        out.append(tok)
    while out and out[-1] in MORPHOLOGICAL_BOUNDARY_TOKENS:
        out.pop()
    return tuple(out)


def _initial_stem_map(segmented: Sequence[str]) -> tuple[int, ...]:
    return tuple(
        idx for idx, tok in enumerate(segmented) if tok not in MORPHOLOGICAL_BOUNDARY_TOKENS
    )


def _apply_pattern_preserving_boundaries(
    running_seg: tuple[str, ...],
    stem_map: tuple[int, ...],
    *,
    pattern_kind: MorphemePatternKind,
    affix_segments: Sequence[str],
    boundary_marker: MorphemeBoundaryMarker = "-",
    min_stem_length: int = 2,
) -> tuple[MorphemePatternMatch, tuple[str, ...], tuple[int, ...]]:
    """Match a pattern against the current stem phones while preserving existing boundaries.

    - Maps stem-relative affix/stem cut points onto ``running_seg`` via ``stem_map``.
    - Rejects with ``skipped_reason='affix_straddles_boundary'`` if an existing boundary
      falls strictly inside an affix run.
    - Inserts ``boundary_marker`` at each affix/stem cut point ONLY when no boundary token
      already sits between those two phones (preserving existing ``+``/``-`` boundaries).
    """
    stem_phones = tuple(running_seg[i] for i in stem_map)
    m = match_morpheme_pattern(
        stem_phones,
        pattern_kind=pattern_kind,
        affix_segments=affix_segments,
        boundary_marker=boundary_marker,
        min_stem_length=min_stem_length,
    )
    if not m.matched:
        return m, running_seg, stem_map

    affix_set = set(m.affix_positions)
    insert_at: set[int] = set()
    for p in range(len(stem_map) - 1):
        p_in_aff = p in affix_set
        next_in_aff = (p + 1) in affix_set
        left_idx = stem_map[p]
        right_idx = stem_map[p + 1]
        has_bnd_between = any(
            tok in MORPHOLOGICAL_BOUNDARY_TOKENS
            for tok in running_seg[left_idx + 1 : right_idx]
        )
        if p_in_aff and next_in_aff:
            if has_bnd_between:
                return (
                    MorphemePatternMatch(
                        matched=False,
                        stem_segments=stem_phones,
                        segmented_segments=running_seg,
                        skipped_reason="affix_straddles_boundary",
                    ),
                    running_seg,
                    stem_map,
                )
        elif p_in_aff != next_in_aff:
            if not has_bnd_between:
                insert_at.add(right_idx)

    if insert_at:
        new_seg_list: list[str] = []
        old_to_new: dict[int, int] = {}
        for idx, tok in enumerate(running_seg):
            if idx in insert_at:
                new_seg_list.append(boundary_marker)
            old_to_new[idx] = len(new_seg_list)
            new_seg_list.append(tok)
        new_seg = tuple(new_seg_list)
        new_stem_map = tuple(old_to_new[stem_map[p]] for p in m.stem_positions)
    else:
        new_seg = running_seg
        new_stem_map = tuple(stem_map[p] for p in m.stem_positions)

    preserved_match = MorphemePatternMatch(
        matched=True,
        stem_segments=m.stem_segments,
        segmented_segments=new_seg,
        skipped_reason=None,
        affix_positions=m.affix_positions,
        stem_positions=m.stem_positions,
    )
    return preserved_match, new_seg, new_stem_map


_SHARED_MORPHEME_PAIRS_CACHE_MAXSIZE: int = 32
_SHARED_MORPHEME_PAIRS_CACHE: OrderedDict[
    tuple[int, int],
    tuple[
        weakref.ReferenceType[Any],
        weakref.ReferenceType[Any],
        frozenset[tuple[str, str]],
    ],
] = OrderedDict()


def shared_morpheme_pattern_pairs(
    workspace: FamilyWorkspace,
) -> frozenset[tuple[str, str]]:
    """Return ``(pattern_id, form_id)`` pairs representing affixes shared across ``>= 2`` languages.

    A ``(pattern_id, form_id)`` pair is shared iff at least two distinct ``language_id``s have
    active ``morpheme_patterns`` of the same ``pattern_kind`` whose ``affected_form_ids`` fall
    in the same cognate cluster (or the same ``concept_id`` when ``form_id`` is unclustered).
    Cached per ``(id(workspace), snap.rev)`` using weakrefs to avoid leaking workspace references.
    """
    snap = workspace.current_snapshot
    if not snap.morpheme_patterns:
        return frozenset()

    key = (id(workspace), snap.rev)
    cached = _SHARED_MORPHEME_PAIRS_CACHE.get(key)
    if cached is not None:
        ws_ref, snap_ref, cached_pairs = cached
        if ws_ref() is workspace and snap_ref() is snap:
            _SHARED_MORPHEME_PAIRS_CACHE.move_to_end(key)
            return cached_pairs
        _SHARED_MORPHEME_PAIRS_CACHE.pop(key, None)

    form_clusters: dict[str, list[str]] = defaultdict(list)
    for cg_id, cg in snap.cognate_clusters.items():
        for fid in cg.form_ids:
            form_clusters[fid].append(cg_id)

    bucket_langs: dict[tuple[str, tuple[str, str]], set[str]] = defaultdict(set)
    bucket_pairs: dict[tuple[str, tuple[str, str]], list[tuple[str, str]]] = defaultdict(list)
    for pat in snap.morpheme_patterns:
        for fid in pat.affected_form_ids:
            cgs = form_clusters.get(fid)
            if cgs:
                gkeys = [("cg", cg_id) for cg_id in cgs]
            else:
                form = workspace.forms_by_id.get(fid)
                if form is None:
                    continue
                gkeys = [("concept", form.concept_id)]
            for gk in gkeys:
                bkey = (pat.pattern_kind, gk)
                bucket_langs[bkey].add(pat.language_id)
                bucket_pairs[bkey].append((pat.pattern_id, fid))

    shared: set[tuple[str, str]] = set()
    for bkey, langs in bucket_langs.items():
        if len(langs) >= 2:
            shared.update(bucket_pairs[bkey])

    result = frozenset(shared)
    _SHARED_MORPHEME_PAIRS_CACHE[key] = (
        weakref.ref(workspace),
        weakref.ref(snap),
        result,
    )
    while len(_SHARED_MORPHEME_PAIRS_CACHE) > _SHARED_MORPHEME_PAIRS_CACHE_MAXSIZE:
        _SHARED_MORPHEME_PAIRS_CACHE.popitem(last=False)
    return result


def apply_morpheme_patterns_to_segments(
    form_id: str,
    taxon_id: str,
    segments: Sequence[str],
    patterns: Sequence[MorphemePatternRule],
    *,
    pos: str | None = None,
    keep_pairs: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[str, ...]:
    """Non-destructively apply active ``MorphemePatternRule``s (all 5 kinds) while preserving boundaries.

    - Unmatched forms (including taxa with no active patterns) are returned unchanged as
      ``tuple(segments)``, preserving all ``-``/``+`` boundaries.
    - Matched patterns whose ``(pattern_id, form_id)`` is in ``keep_pairs`` retain their affix
      material as segmented tokens (e.g. ``stem-affix``), while private affixes are stripped.
    - Surviving inner ``+``/``-`` boundaries whose nearest left and right phones both survive
      are preserved, whereas boundaries adjacent to stripped affix phones are dropped.
    """
    cur_seg = _sanitize_segmented_tokens(segments)
    cur_smap = _initial_stem_map(cur_seg)
    if not cur_smap:
        return tuple(segments)
    surviving_phones: set[int] = set(cur_smap)
    any_matched = False
    for pat in patterns:
        if pat.language_id != taxon_id:
            continue
        if form_id in pat.exclude_form_ids:
            continue
        if pat.irregular_exception:
            allowed = pat.exception_form_ids or pat.affected_form_ids
            if allowed and form_id not in allowed:
                continue
        if pat.pos_filter is not None and pos is not None and pat.pos_filter != pos:
            continue
        if pat.pos_filter is not None and pos is None:
            continue
        m, next_seg, next_smap = _apply_pattern_preserving_boundaries(
            cur_seg,
            cur_smap,
            pattern_kind=pat.pattern_kind,
            affix_segments=pat.affix_segments,
            boundary_marker=pat.boundary_marker,
            min_stem_length=pat.min_stem_length,
        )
        if m.matched and m.stem_segments:
            old_all_phones = _initial_stem_map(cur_seg)
            new_all_phones = _initial_stem_map(next_seg)
            phone_old_to_new = dict(zip(old_all_phones, new_all_phones, strict=True))
            surviving_phones = {phone_old_to_new[i] for i in surviving_phones}
            if (pat.pattern_id, form_id) not in keep_pairs:
                removed_phones = {
                    phone_old_to_new[cur_smap[p]] for p in m.affix_positions
                }
                surviving_phones -= removed_phones
            cur_seg = next_seg
            cur_smap = next_smap
            any_matched = True

    if not any_matched:
        return tuple(segments)
    if not surviving_phones:
        return tuple(segments)

    n = len(cur_seg)
    prev_phone: list[int | None] = [None] * n
    last_p: int | None = None
    for idx, tok in enumerate(cur_seg):
        prev_phone[idx] = last_p
        if tok not in MORPHOLOGICAL_BOUNDARY_TOKENS:
            last_p = idx

    next_phone: list[int | None] = [None] * n
    next_p: int | None = None
    for idx in range(n - 1, -1, -1):
        next_phone[idx] = next_p
        if cur_seg[idx] not in MORPHOLOGICAL_BOUNDARY_TOKENS:
            next_p = idx

    out_tokens: list[str] = []
    for idx, tok in enumerate(cur_seg):
        if tok in MORPHOLOGICAL_BOUNDARY_TOKENS:
            lp = prev_phone[idx]
            rp = next_phone[idx]
            if (
                lp is not None
                and rp is not None
                and lp in surviving_phones
                and rp in surviving_phones
            ):
                out_tokens.append(tok)
        elif idx in surviving_phones:
            out_tokens.append(tok)

    sanitized_out = _sanitize_segmented_tokens(out_tokens)
    return sanitized_out if sanitized_out else tuple(segments)


def _base_attested_segments_for_form(
    workspace: FamilyWorkspace,
    form_id: str,
    snap: WorkspaceSnapshot,
) -> tuple[str, ...]:
    """Return NFC-normalized active segments prior to morpheme-pattern stripping (honoring e*)."""
    form = workspace.forms_by_id[form_id]
    if form.origin == "attested" and form_id in snap.orthography_emendations:
        return tuple(_norm_tok(t) for t in snap.orthography_emendations[form_id].emended_segments)
    return tuple(_norm_tok(t) for t in form.segments)


def synchronize_morpheme_patterns_and_overlays(
    workspace: FamilyWorkspace,
    *,
    prev_snap: WorkspaceSnapshot,
    alloc: WorkspaceIdAllocator,
    morpheme_patterns: Sequence[MorphemePatternRule],
    orthography_emendations: Mapping[str, OrthographyEmendation],
    borrowings: Mapping[str, Any],
    base_active_overlay_id: str | None,
    base_segmentation_overlays: Mapping[str, Mapping[str, tuple[str, ...]]],
) -> tuple[
    tuple[MorphemePatternRule, ...],
    str | None,
    dict[str, dict[str, tuple[str, ...]]],
]:
    """Recompute active ``MorphemePatternRule.affected_form_ids`` and ``m*`` overlay cleanly.

    Guarantees complete order-independence across ``apply_morpheme_pattern``,
    ``emend_form_orthography``, ``revert_orthography_emendation``, ``mark_borrowing``,
    and ``revert_workspace(preserve_lexical_annotations=True)`` while preserving manual
    ``segment_morphemes`` edits, existing inner ``+``/``-`` boundaries, and cumulative
    boundaries across sequential patterns on the same form.
    """
    prev_mp_fids: set[str] = set()
    for mp in (*prev_snap.morpheme_patterns, *morpheme_patterns):
        prev_mp_fids.update(mp.affected_form_ids)

    # Active non-borrowed base segments (preserving raw `+`/`-` boundaries) under updated e*.
    base_seg_by_fid: dict[str, tuple[str, ...]] = {}
    base_phon_by_fid: dict[str, tuple[str, ...]] = {}
    for form in workspace.wordlist_input.forms:
        if form.witness_role == "relic_archaism":
            continue
        b_ann = borrowings.get(form.form_id)
        if b_ann is not None and getattr(b_ann, "status", None) == "borrowed":
            continue
        if form.origin == "attested" and form.form_id in orthography_emendations:
            raw_segs = orthography_emendations[form.form_id].emended_segments
        else:
            raw_segs = form.segments
        sanitized = _sanitize_segmented_tokens(raw_segs)
        base_seg_by_fid[form.form_id] = sanitized
        base_phon_by_fid[form.form_id] = _strip_boundaries(sanitized)

    # Keep manual segment_morphemes entries (excluding forms owned by morpheme_patterns).
    manual_entries: dict[str, tuple[str, ...]] = {}
    if base_active_overlay_id and base_active_overlay_id in base_segmentation_overlays:
        for fid, segs in base_segmentation_overlays[base_active_overlay_id].items():
            if fid in prev_mp_fids:
                continue
            cur_phon = base_phon_by_fid.get(fid)
            if cur_phon is None:
                continue
            ov_norm = _sanitize_segmented_tokens(segs)
            if _strip_boundaries(ov_norm) == cur_phon:
                manual_entries[fid] = ov_norm

    running_seg: dict[str, tuple[str, ...]] = {
        fid: manual_entries.get(fid, base_seg)
        for fid, base_seg in base_seg_by_fid.items()
    }
    stem_map: dict[str, tuple[int, ...]] = {
        fid: _initial_stem_map(segs) for fid, segs in running_seg.items()
    }
    pattern_segmented: dict[str, tuple[str, ...]] = {}
    rebuilt_patterns: list[MorphemePatternRule] = []

    for pat in morpheme_patterns:
        new_affected: list[str] = []
        exc_allow = set(pat.exception_form_ids or pat.affected_form_ids) if pat.irregular_exception else None
        excl_set = set(pat.exclude_form_ids)
        for form in workspace.wordlist_input.forms:
            if form.taxon_id != pat.language_id:
                continue
            fid = form.form_id
            if fid not in running_seg:
                continue
            if fid in excl_set:
                continue
            if exc_allow is not None and fid not in exc_allow:
                continue
            if pat.pos_filter is not None and form.pos != pat.pos_filter:
                continue
            m, next_seg, next_smap = _apply_pattern_preserving_boundaries(
                running_seg[fid],
                stem_map[fid],
                pattern_kind=pat.pattern_kind,
                affix_segments=pat.affix_segments,
                boundary_marker=pat.boundary_marker,
                min_stem_length=pat.min_stem_length,
            )
            if m.matched:
                new_affected.append(fid)
                running_seg[fid] = next_seg
                stem_map[fid] = next_smap
                pattern_segmented[fid] = next_seg
        rebuilt_patterns.append(
            pat.model_copy(update={"affected_form_ids": tuple(new_affected)})
        )

    combined_overlay: dict[str, tuple[str, ...]] = {**manual_entries, **pattern_segmented}
    next_overlays: dict[str, dict[str, tuple[str, ...]]] = {
        ov_id: {fid: tuple(segs) for fid, segs in entries.items()}
        for ov_id, entries in base_segmentation_overlays.items()
    }

    if not combined_overlay:
        final_patterns = tuple(
            pat.model_copy(update={"segmentation_overlay_id": None})
            for pat in rebuilt_patterns
        )
        return final_patterns, None, next_overlays

    # Reuse existing active overlay ID if content is already identical; else mint fresh monotonic m*.
    if (
        base_active_overlay_id is not None
        and base_active_overlay_id in next_overlays
        and next_overlays[base_active_overlay_id] == combined_overlay
    ):
        next_active_id: str | None = base_active_overlay_id
    else:
        next_active_id = alloc.next_seg_overlay_id()
        next_overlays[next_active_id] = combined_overlay

    final_patterns = tuple(
        pat.model_copy(update={"segmentation_overlay_id": next_active_id})
        if pat.affected_form_ids
        else pat.model_copy(update={"segmentation_overlay_id": None})
        for pat in rebuilt_patterns
    )
    return final_patterns, next_active_id, next_overlays


def _rebuild_segmentation_overlay_for_patterns(
    workspace: FamilyWorkspace,
    snap: WorkspaceSnapshot,
    patterns: Sequence[MorphemePatternRule],
    *,
    drop_pattern_ids: frozenset[str] = frozenset(),
) -> dict[str, tuple[str, ...]]:
    """Recompute active segmentation overlay preserving manual ``segment_morphemes`` edits and inner boundaries."""
    # Identify forms previously managed strictly by active/dropped patterns so manual edits survive.
    managed_mp_fids: set[str] = set()
    for mp in snap.morpheme_patterns:
        managed_mp_fids.update(mp.affected_form_ids)
    for mp in patterns:
        managed_mp_fids.update(mp.affected_form_ids)

    manual_overlay: dict[str, tuple[str, ...]] = {}
    if snap.active_segmentation_overlay_id:
        prior = snap.segmentation_overlays.get(
            snap.active_segmentation_overlay_id,
            getattr(workspace, "_segmentation_overlays", {}).get(
                snap.active_segmentation_overlay_id, {}
            ),
        )
        for fid, segs in prior.items():
            if fid in managed_mp_fids:
                continue
            manual_overlay[fid] = _sanitize_segmented_tokens(segs)

    running_seg: dict[str, tuple[str, ...]] = {}
    stem_map: dict[str, tuple[int, ...]] = {}
    pattern_overlay: dict[str, tuple[str, ...]] = {}

    # Re-apply remaining active patterns deterministically preserving raw and cumulative boundaries.
    for pat in patterns:
        for fid in pat.affected_form_ids:
            form = workspace.forms_by_id.get(fid)
            if form is None:
                continue
            if fid not in running_seg:
                init_seg = manual_overlay.get(
                    fid,
                    _sanitize_segmented_tokens(
                        _base_attested_segments_for_form(workspace, fid, snap)
                    ),
                )
                running_seg[fid] = init_seg
                stem_map[fid] = _initial_stem_map(init_seg)
            m, next_seg, next_smap = _apply_pattern_preserving_boundaries(
                running_seg[fid],
                stem_map[fid],
                pattern_kind=pat.pattern_kind,
                affix_segments=pat.affix_segments,
                boundary_marker=pat.boundary_marker,
                min_stem_length=pat.min_stem_length,
            )
            if m.matched:
                running_seg[fid] = next_seg
                stem_map[fid] = next_smap
                pattern_overlay[fid] = next_seg

    return {**manual_overlay, **pattern_overlay}


# ---------------------------------------------------------------------------
# 1. apply_morpheme_pattern (dry_run=True Class C; dry_run=False Class A1)
# ---------------------------------------------------------------------------


def _format_affix_label(
    pattern_kind: MorphemePatternKind,
    affix_segments: Sequence[str],
    boundary_marker: str,
) -> str:
    joined = "".join(affix_segments)
    if pattern_kind == "prefix":
        return f"{joined}{boundary_marker}"
    if pattern_kind == "suffix":
        return f"{boundary_marker}{joined}"
    if pattern_kind == "infix":
        return f"{boundary_marker}{joined}{boundary_marker}"
    if pattern_kind == "reduplication":
        return f"{joined}{boundary_marker}"
    return joined


def apply_morpheme_pattern(
    workspace: FamilyWorkspace,
    *,
    rationale: str,
    language_id: str,
    pattern_kind: MorphemePatternKind,
    affix_segments: Sequence[str],
    boundary_marker: MorphemeBoundaryMarker = "-",
    pos_filter: str | None = None,
    min_stem_length: int = 2,
    exclude_form_ids: Sequence[str] = (),
    exclude_rationales: Mapping[str, str] | None = None,
    irregular_exception: bool = False,
    exception_form_ids: Sequence[str] = (),
    dry_run: bool = True,
) -> ApplyMorphemePatternResult:
    """Preview or commit a recurring morpheme pattern consistently across an attested lexicon."""
    snap = workspace.current_snapshot
    taxon = workspace.taxa_by_id.get(language_id)
    if taxon is None:
        _raise_tool_error(
            f"Unknown language_id {language_id!r} in apply_morpheme_pattern.",
            code="unknown-node",
            remediation=f"Choose an attested taxon from {sorted(k for k, v in workspace.taxa_by_id.items() if v.origin == 'attested')}.",
        )
    if taxon.origin != "attested":
        _raise_tool_error(
            f"apply_morpheme_pattern operates strictly on origin='attested' taxa; "
            f"{language_id!r} has origin={taxon.origin!r}.",
            code="invalid-morpheme-pattern",
            remediation="Use inspect_clade_witnesses / revise_promoted_proto_form for llm_reconstructed taxa.",
        )

    norm_affix = reattach_standalone_stress_tokens(affix_segments)
    validate_morpheme_pattern_spec(pattern_kind, norm_affix)

    from cognate_reconstruction.agent.error_codes import ToolInputError

    excl_fids = tuple(
        dict.fromkeys(workspace.resolve_form_ref(fid) for fid in exclude_form_ids)
    )
    excl_rat_map: dict[str, str] = {}
    for raw_k, raw_v in (exclude_rationales or {}).items():
        try:
            resolved_k = workspace.resolve_form_ref(raw_k)
        except ToolInputError:
            resolved_k = raw_k
        excl_rat_map[resolved_k] = raw_v
    for fid in excl_fids:
        f_obj = workspace.forms_by_id[fid]
        if f_obj.taxon_id != language_id:
            _raise_tool_error(
                f"exclude_form_ids contains {fid!r} from taxon {f_obj.taxon_id!r}, not {language_id!r}.",
                code="invalid-morpheme-pattern",
                remediation="Only exclude forms belonging to language_id.",
            )
        rat = excl_rat_map.get(fid, "").strip()
        if not rat:
            _raise_tool_error(
                f"Excluded form {fid!r} is missing a non-empty justification in exclude_rationales.",
                code="invalid-morpheme-pattern",
                remediation=f"Provide exclude_rationales[{fid!r}] explaining why the sequence is root-internal.",
            )
    extra_rat_keys = sorted(set(excl_rat_map) - set(excl_fids))
    if extra_rat_keys:
        _raise_tool_error(
            f"exclude_rationales contains keys not listed in exclude_form_ids: {extra_rat_keys}.",
            code="invalid-morpheme-pattern",
            remediation="List every justified form_id in exclude_form_ids as well.",
        )

    if not irregular_exception and exception_form_ids:
        _raise_tool_error(
            "exception_form_ids is forbidden when irregular_exception=False.",
            code="invalid-morpheme-pattern",
            remediation="Omit exception_form_ids for regular lexicon-wide patterns, or set irregular_exception=True for documented fossils.",
        )
    if irregular_exception and not exception_form_ids:
        _raise_tool_error(
            "irregular_exception=True requires explicit exception_form_ids.",
            code="invalid-morpheme-pattern",
            remediation="Specify the exact fossilized form_id(s) in exception_form_ids.",
        )
    exc_fids = tuple(
        dict.fromkeys(workspace.resolve_form_ref(fid) for fid in exception_form_ids)
    )
    for fid in exc_fids:
        f_obj = workspace.forms_by_id[fid]
        if f_obj.taxon_id != language_id:
            _raise_tool_error(
                f"exception_form_ids contains {fid!r} from taxon {f_obj.taxon_id!r}, not {language_id!r}.",
                code="invalid-morpheme-pattern",
                remediation="All exception_form_ids must belong to language_id.",
            )

    # Precompute active sister stems per concept for sister-root corroboration scoring
    sister_forms_by_concept: dict[str, list[tuple[str, ...]]] = {}
    for other_form in workspace.wordlist_input.forms:
        if other_form.taxon_id == language_id:
            continue
        b_other = snap.borrowings.get(other_form.form_id)
        if b_other is not None and b_other.status == "borrowed":
            continue
        other_segs = _base_attested_segments_for_form(workspace, other_form.form_id, snap)
        other_stem = _strip_boundaries(
            apply_morpheme_patterns_to_segments(
                other_form.form_id,
                other_form.taxon_id,
                other_segs,
                snap.morpheme_patterns,
                pos=other_form.pos,
            )
        )
        if other_stem:
            sister_forms_by_concept.setdefault(other_form.concept_id, []).append(other_stem)

    excl_set = set(excl_fids)
    exc_set = set(exc_fids)

    matched_entries: list[tuple[str, str, str | None, tuple[str, ...], MorphemePatternMatch, bool]] = []
    excluded_matched_count = 0
    skipped_short: list[str] = []
    already_segmented_count = 0
    replaces_existing_boundary_count = 0

    active_prior_ov: Mapping[str, tuple[str, ...]] = {}
    if snap.active_segmentation_overlay_id:
        active_prior_ov = snap.segmentation_overlays.get(
            snap.active_segmentation_overlay_id,
            getattr(workspace, "_segmentation_overlays", {}).get(
                snap.active_segmentation_overlay_id, {}
            ),
        )

    prior_mp_fids: set[str] = {
        fid for mp in snap.morpheme_patterns for fid in mp.affected_form_ids
    }

    for form in workspace.wordlist_input.forms:
        if form.taxon_id != language_id:
            continue
        if form.witness_role == "relic_archaism":
            continue
        b_ann = snap.borrowings.get(form.form_id)
        if b_ann is not None and b_ann.status == "borrowed":
            continue
        if irregular_exception and form.form_id not in exc_set:
            continue
        if pos_filter is not None and form.pos != pos_filter:
            continue

        # Base segments include any orthography emendation and prior morpheme patterns
        # (replayed with boundary preservation so inner '+'/'-' and prior affixes stay intact).
        base_segs = _base_attested_segments_for_form(workspace, form.form_id, snap)
        pre_pattern_segs = reattach_standalone_stress_tokens(
            active_prior_ov.get(form.form_id, base_segs)
        )
        base_sanitized = _sanitize_segmented_tokens(base_segs)
        if (
            form.form_id not in prior_mp_fids
            and form.form_id in active_prior_ov
            and _strip_boundaries(active_prior_ov[form.form_id]) == _strip_boundaries(base_sanitized)
        ):
            cur_seg = _sanitize_segmented_tokens(active_prior_ov[form.form_id])
        else:
            cur_seg = base_sanitized
        cur_smap = _initial_stem_map(cur_seg)
        for prior_pat in snap.morpheme_patterns:
            if prior_pat.language_id != form.taxon_id:
                continue
            if form.form_id in prior_pat.exclude_form_ids:
                continue
            if prior_pat.irregular_exception:
                allowed = prior_pat.exception_form_ids or prior_pat.affected_form_ids
                if allowed and form.form_id not in allowed:
                    continue
            if prior_pat.pos_filter is not None and form.pos != prior_pat.pos_filter:
                continue
            pm, next_seg, next_smap = _apply_pattern_preserving_boundaries(
                cur_seg,
                cur_smap,
                pattern_kind=prior_pat.pattern_kind,
                affix_segments=prior_pat.affix_segments,
                boundary_marker=prior_pat.boundary_marker,
                min_stem_length=prior_pat.min_stem_length,
            )
            if pm.matched and pm.stem_segments:
                cur_seg = next_seg
                cur_smap = next_smap

        cur_stem = tuple(cur_seg[i] for i in cur_smap)
        m, next_seg, _next_smap = _apply_pattern_preserving_boundaries(
            cur_seg,
            cur_smap,
            pattern_kind=pattern_kind,
            affix_segments=norm_affix,
            boundary_marker=boundary_marker,
            min_stem_length=min_stem_length,
        )
        if not m.matched:
            if m.skipped_reason == "below_min_stem_length":
                skipped_short.append(form.form_id)
            continue
        if form.form_id in excl_set:
            excluded_matched_count += 1
            continue

        has_pre_boundary = any(t in MORPHOLOGICAL_BOUNDARY_TOKENS for t in pre_pattern_segs)
        if has_pre_boundary:
            if pre_pattern_segs == next_seg:
                already_segmented_count += 1
            else:
                replaces_existing_boundary_count += 1

        # Sister corroboration: a sister in the same concept lacks the affix and stripping
        # strictly lowers either normalized BIPA NED or unnormalized feature edit distance.
        sisters = sister_forms_by_concept.get(form.concept_id, [])
        corroborated = False
        for sis in sisters:
            sis_has_affix = match_morpheme_pattern(
                sis,
                pattern_kind=pattern_kind,
                affix_segments=norm_affix,
                boundary_marker=boundary_marker,
                min_stem_length=min_stem_length,
            ).matched
            if sis_has_affix:
                continue
            raw_ned = sequence_feature_ned(cur_stem, sis)
            stem_ned = sequence_feature_ned(m.stem_segments, sis)
            raw_ed = raw_ned * max(len(cur_stem), len(sis))
            stem_ed = stem_ned * max(len(m.stem_segments), len(sis))
            stem_k = len(m.stem_segments)
            is_exact_stem_anchor = (
                stem_k >= 2
                and len(sis) >= stem_k
                and (sis[:stem_k] == m.stem_segments or sis[-stem_k:] == m.stem_segments)
                and stem_ed <= raw_ed + 1e-6
            )
            if stem_ned + 1e-6 < raw_ned or stem_ed + 0.05 < raw_ed or is_exact_stem_anchor:
                corroborated = True
                break

        matched_entries.append(
            (form.form_id, form.concept_id, form.pos, pre_pattern_segs, m, corroborated)
        )

    if irregular_exception:
        unmatched_exc = [
            fid for fid in exc_fids if fid not in {item[0] for item in matched_entries}
        ]
        if unmatched_exc:
            _raise_tool_error(
                f"exception_form_ids {unmatched_exc} did not match pattern "
                f"({pattern_kind}, {list(norm_affix)}, min_stem_length={min_stem_length}).",
                code="invalid-morpheme-pattern",
                remediation="Verify affix_segments, pattern_kind, pos_filter, and min_stem_length on exception_form_ids.",
            )

    matched_count = len(matched_entries)
    corroborated_count = sum(1 for item in matched_entries if item[5])
    affected_fids = tuple(item[0] for item in matched_entries)
    sample_splits = tuple(
        MorphemePatternSampleSplit(
            form_id=fid,
            concept_id=cid,
            pos=pos_val,
            original_segments=orig_s,
            segmented_segments=m_obj.segmented_segments,
            stem_segments=m_obj.stem_segments,
            sister_corroborated=corr,
        )
        for fid, cid, pos_val, orig_s, m_obj, corr in matched_entries[:25]
    )

    hash_payload = {
        "rev": snap.rev,
        "language_id": language_id,
        "pattern_kind": pattern_kind,
        "affix_segments": list(norm_affix),
        "boundary_marker": boundary_marker,
        "pos_filter": pos_filter,
        "min_stem_length": min_stem_length,
        "exclude_form_ids": list(excl_fids),
        "irregular_exception": irregular_exception,
        "exception_form_ids": list(exc_fids),
        "splits": [
            [fid, list(m_obj.segmented_segments), list(m_obj.stem_segments)]
            for fid, _, _, _, m_obj, _ in matched_entries
        ],
    }
    preview_hash = hashlib.sha256(
        json.dumps(hash_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()[:16]

    consistency_passed = irregular_exception or (matched_count >= MIN_LEXICON_WIDE_PATTERN_MATCHES)

    if dry_run:
        boundary_note = ""
        if already_segmented_count or replaces_existing_boundary_count:
            boundary_note = (
                f", already_segmented={already_segmented_count}, "
                f"replaces_existing_boundary={replaces_existing_boundary_count}"
            )
        affix_label = _format_affix_label(pattern_kind, norm_affix, boundary_marker)
        summary = (
            f"[dry_run] apply_morpheme_pattern({language_id}, {pattern_kind} "
            f"{affix_label}): matched={matched_count}, "
            f"sister_corroborated={corroborated_count}{boundary_note}, skipped_short={len(skipped_short)}, "
            f"consistency_gate={'PASS' if consistency_passed else 'FAIL (<3 matches)'}."
        )
        return ApplyMorphemePatternResult(
            rev=workspace.rev,
            status="preview",
            dry_run=True,
            language_id=language_id,
            pattern_kind=pattern_kind,
            affix_segments=norm_affix,
            boundary_marker=boundary_marker,
            pattern_id=None,
            segmentation_overlay_id=None,
            matched_count=matched_count,
            sister_corroborated_count=corroborated_count,
            already_segmented_count=already_segmented_count,
            replaces_existing_boundary_count=replaces_existing_boundary_count,
            excluded_count=excluded_matched_count,
            skipped_short_stem_count=len(skipped_short),
            skipped_short_stem_form_ids=tuple(skipped_short),
            affected_form_ids=affected_fids,
            sample_splits=sample_splits,
            pattern_preview_hash=preview_hash,
            consistency_gate_passed=consistency_passed,
            pattern_rule=None,
            rebind_summary=None,
            summary=summary,
            board_delta=None,
        )

    # dry_run=False: enforce lexicon-wide consistency gate!
    if matched_count == 0:
        _raise_tool_error(
            f"apply_morpheme_pattern matched 0 forms in {language_id!r} for "
            f"{pattern_kind} {list(norm_affix)}.",
            code="empty-scope",
            remediation="Inspect forms in language_id or adjust affix_segments / pos_filter / min_stem_length.",
        )
    if not consistency_passed:
        _raise_tool_error(
            f"Lexicon-wide consistency gate rejected apply_morpheme_pattern on {language_id!r}: "
            f"pattern {pattern_kind} {list(norm_affix)} matched only {matched_count} form(s) "
            f"(< {MIN_LEXICON_WIDE_PATTERN_MATCHES} required to prevent single-word cherry-picking).",
            code="morpheme-pattern-insufficient-support",
            remediation=(
                f"Provide broader lexicon-wide evidence (>= {MIN_LEXICON_WIDE_PATTERN_MATCHES} matches) "
                "or set irregular_exception=True with explicit exception_form_ids for a documented fossil."
            ),
        )

    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        rebind_affected_units_v3_maps,
        snapshot_affected_units_v3_maps,
    )

    pre_maps = snapshot_affected_units_v3_maps(workspace, {language_id})

    rule_holder: list[MorphemePatternRule] = []
    seg_id_holder: list[str] = []

    def _delta(prev_snap: WorkspaceSnapshot, alloc: WorkspaceIdAllocator) -> dict[str, Any]:
        next_rev = prev_snap.rev + 1
        mp_id = alloc.next_morpheme_pattern_id()
        seg_ov_id = alloc.next_seg_overlay_id()

        # Build segmentation overlay preserving prior active segmentations + adding all matched splits.
        prior_ov: dict[str, tuple[str, ...]] = {}
        if prev_snap.active_segmentation_overlay_id:
            raw_prior = prev_snap.segmentation_overlays.get(
                prev_snap.active_segmentation_overlay_id,
                getattr(workspace, "_segmentation_overlays", {}).get(
                    prev_snap.active_segmentation_overlay_id, {}
                ),
            )
            prior_ov = {k: tuple(v) for k, v in raw_prior.items()}

        new_ov = dict(prior_ov)
        for fid, _cid, _pos, _orig_s, m_obj, _corr in matched_entries:
            new_ov[fid] = m_obj.segmented_segments

        new_overlays = dict(prev_snap.segmentation_overlays)
        new_overlays[seg_ov_id] = new_ov

        mp_rule = MorphemePatternRule(
            pattern_id=mp_id,
            language_id=language_id,
            pattern_kind=pattern_kind,
            affix_segments=norm_affix,
            boundary_marker=boundary_marker,
            pos_filter=pos_filter,
            min_stem_length=min_stem_length,
            exclude_form_ids=excl_fids,
            exclude_rationales={k: excl_rat_map[k].strip() for k in excl_fids},
            irregular_exception=irregular_exception,
            exception_form_ids=exc_fids,
            affected_form_ids=affected_fids,
            segmentation_overlay_id=seg_ov_id,
            rationale=rationale,
            created_at_rev=next_rev,
        )
        rule_holder.clear()
        rule_holder.append(mp_rule)
        seg_id_holder.clear()
        seg_id_holder.append(seg_ov_id)
        return {
            "morpheme_patterns": (*prev_snap.morpheme_patterns, mp_rule),
            "active_segmentation_overlay_id": seg_ov_id,
            "segmentation_overlays": new_overlays,
        }

    affix_label = _format_affix_label(pattern_kind, norm_affix, boundary_marker)
    summary = (
        f"Applied lexicon-wide {pattern_kind} {affix_label} "
        f"on {language_id} across {matched_count} form(s) (sister_corroborated={corroborated_count})."
    )
    commit = workspace.commit_mutation(
        "apply_morpheme_pattern",
        rationale,
        _delta,
        summary=summary,
    )
    rebind_summary = rebind_affected_units_v3_maps(workspace, pre_maps)
    mp_obj = rule_holder[0]
    seg_ov_id_out = seg_id_holder[0]

    return ApplyMorphemePatternResult(
        rev=commit.rev,
        status="committed",
        dry_run=False,
        language_id=language_id,
        pattern_kind=pattern_kind,
        affix_segments=norm_affix,
        boundary_marker=boundary_marker,
        pattern_id=mp_obj.pattern_id,
        segmentation_overlay_id=seg_ov_id_out,
        matched_count=matched_count,
        sister_corroborated_count=corroborated_count,
        already_segmented_count=already_segmented_count,
        replaces_existing_boundary_count=replaces_existing_boundary_count,
        excluded_count=excluded_matched_count,
        skipped_short_stem_count=len(skipped_short),
        skipped_short_stem_form_ids=tuple(skipped_short),
        affected_form_ids=affected_fids,
        sample_splits=sample_splits,
        pattern_preview_hash=preview_hash,
        consistency_gate_passed=True,
        pattern_rule=mp_obj,
        rebind_summary=rebind_summary,
        summary=(
            f"{mp_obj.pattern_id} (overlay {seg_ov_id_out}) on {language_id}: "
            f"{pattern_kind} {affix_label} applied to {matched_count} form(s)."
        ),
        board_delta=commit.board_delta,
    )


# ---------------------------------------------------------------------------
# 2. remove_morpheme_pattern (Class A2; rationale key #1)
# ---------------------------------------------------------------------------


def remove_morpheme_pattern(
    workspace: FamilyWorkspace,
    *,
    rationale: str,
    pattern_id: str,
) -> RemoveMorphemePatternResult:
    """Retract ``pattern_id`` (``mp*``), rebuild active ``m*`` overlay, and re-bind ``units-v3``."""
    snap = workspace.current_snapshot
    target = next((mp for mp in snap.morpheme_patterns if mp.pattern_id == pattern_id), None)
    if target is None:
        valid_ids = [mp.pattern_id for mp in snap.morpheme_patterns]
        _raise_tool_error(
            f"Unknown morpheme pattern_id {pattern_id!r} in remove_morpheme_pattern; "
            f"active patterns: {valid_ids}.",
            code="invalid-morpheme-pattern",
            remediation="Query active pattern IDs via query_workspace_ledger(kind='morpheme_patterns').",
        )

    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        rebind_affected_units_v3_maps,
        snapshot_affected_units_v3_maps,
    )

    pre_maps = snapshot_affected_units_v3_maps(workspace, {target.language_id})

    new_seg_id_holder: list[str | None] = []

    def _delta(prev_snap: WorkspaceSnapshot, alloc: WorkspaceIdAllocator) -> dict[str, Any]:
        remaining_mps = tuple(
            mp for mp in prev_snap.morpheme_patterns if mp.pattern_id != pattern_id
        )
        rebuilt_overlay = _rebuild_segmentation_overlay_for_patterns(
            workspace,
            prev_snap,
            remaining_mps,
            drop_pattern_ids=frozenset({pattern_id}),
        )
        new_overlays = dict(prev_snap.segmentation_overlays)
        if rebuilt_overlay:
            next_seg_id: str | None = alloc.next_seg_overlay_id()
            assert next_seg_id is not None
            new_overlays[next_seg_id] = rebuilt_overlay
        else:
            next_seg_id = None
        new_seg_id_holder.clear()
        new_seg_id_holder.append(next_seg_id)
        return {
            "morpheme_patterns": remaining_mps,
            "active_segmentation_overlay_id": next_seg_id,
            "segmentation_overlays": new_overlays,
        }

    summary = (
        f"Removed morpheme pattern {pattern_id} on {target.language_id} "
        f"(restored {len(target.affected_form_ids)} form(s))."
    )
    commit = workspace.commit_mutation(
        "remove_morpheme_pattern",
        rationale,
        _delta,
        summary=summary,
    )
    rebind_summary = rebind_affected_units_v3_maps(workspace, pre_maps)
    return RemoveMorphemePatternResult(
        rev=commit.rev,
        removed_pattern_id=pattern_id,
        language_id=target.language_id,
        restored_form_count=len(target.affected_form_ids),
        active_segmentation_overlay_id=new_seg_id_holder[0] if new_seg_id_holder else None,
        rebind_summary=rebind_summary,
        summary=summary,
        board_delta=commit.board_delta,
    )


# ---------------------------------------------------------------------------
# 3. emend_form_orthography (Class A2; strict origin=='attested' guard)
# ---------------------------------------------------------------------------


def emend_form_orthography(
    workspace: FamilyWorkspace,
    *,
    rationale: str,
    ruling_out_untouched_retention: str,
    ruling_out_unrecognized_conditioning: str,
    ruling_out_borrowing_or_analogy: str,
    form_id: str,
    error_kind: OrthographyErrorKind,
    original_segments: Sequence[str],
    emended_segments: Sequence[str],
) -> EmendFormOrthographyResult:
    """Record a conservative, non-destructive orthography overlay (``e*``) strictly on ``origin == 'attested'`` forms."""
    snap = workspace.current_snapshot
    form_id = workspace.resolve_form_ref(form_id)
    form = workspace.forms_by_id[form_id]

    # STRICT EPISTEMIC GUARD FIRST (§7.3): NEVER allow orthography emendation on non-attested forms!
    if form.origin != "attested":
        _raise_tool_error(
            f"emend_form_orthography is restricted strictly to origin='attested' forms; "
            f"{form.form_id} is an {form.origin} clade hypothesis. Inspect daughter witnesses "
            f"with inspect_clade_witnesses(taxon_id={form.taxon_id!r}, concept_id={form.concept_id!r}) "
            f"and update via revise_promoted_proto_form.",
            code="orthography-emendation-forbidden-origin",
            remediation=(
                f"Call inspect_clade_witnesses(taxon_id={form.taxon_id!r}, "
                f"concept_id={form.concept_id!r}) and update via revise_promoted_proto_form."
            ),
        )

    # Stale-read & no-op guard: original_segments must match raw InputForm.segments verbatim!
    raw_segs = reattach_standalone_stress_tokens(form.segments)
    orig_segs = reattach_standalone_stress_tokens(original_segments)
    new_segs = reattach_standalone_stress_tokens(emended_segments)

    if orig_segs != raw_segs:
        _raise_tool_error(
            f"Stale-read guard failed on {form_id!r}: original_segments {list(orig_segs)} "
            f"does not match raw InputForm.segments {list(raw_segs)} verbatim.",
            code="orthography-stale-read",
            remediation=f"Pass exact raw InputForm.segments {list(raw_segs)} as original_segments.",
        )
    if new_segs == orig_segs:
        _raise_tool_error(
            f"No-op orthography emendation rejected on {form_id!r}: "
            f"emended_segments {list(new_segs)} is identical to original_segments.",
            code="orthography-stale-read",
            remediation="Supply genuinely corrected emended_segments differing from original_segments.",
        )

    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        rebind_affected_units_v3_maps,
        snapshot_affected_units_v3_maps,
    )

    pre_maps = snapshot_affected_units_v3_maps(workspace, {form.taxon_id})

    em_holder: list[OrthographyEmendation] = []
    act_holder: list[Literal["created", "updated_in_place"]] = []

    def _delta(prev_snap: WorkspaceSnapshot, alloc: WorkspaceIdAllocator) -> dict[str, Any]:
        next_rev = prev_snap.rev + 1
        next_em = dict(prev_snap.orthography_emendations)
        prev_em = next_em.get(form_id)
        if prev_em is not None:
            em_id = prev_em.emendation_id
            act_holder.clear()
            act_holder.append("updated_in_place")
        else:
            em_id = alloc.next_orthography_emendation_id()
            act_holder.clear()
            act_holder.append("created")

        em_obj = OrthographyEmendation(
            emendation_id=em_id,
            form_id=form_id,
            taxon_id=form.taxon_id,
            concept_id=form.concept_id,
            error_kind=error_kind,
            original_segments=raw_segs,
            emended_segments=new_segs,
            rationale=rationale,
            ruling_out_untouched_retention=ruling_out_untouched_retention,
            ruling_out_unrecognized_conditioning=ruling_out_unrecognized_conditioning,
            ruling_out_borrowing_or_analogy=ruling_out_borrowing_or_analogy,
            created_at_rev=next_rev,
        )
        next_em[form_id] = em_obj
        em_holder.clear()
        em_holder.append(em_obj)
        updates: dict[str, Any] = {"orthography_emendations": next_em}

        # Synchronize active MorphemePatternRules and m* segmentation overlay with the emended form!
        has_taxon_patterns = any(
            mp.language_id == form.taxon_id for mp in prev_snap.morpheme_patterns
        )
        in_active_overlay = (
            prev_snap.active_segmentation_overlay_id is not None
            and form_id in prev_snap.segmentation_overlays.get(
                prev_snap.active_segmentation_overlay_id, {}
            )
        )
        if has_taxon_patterns or in_active_overlay:
            synced_mps, synced_ov_id, synced_ovs = synchronize_morpheme_patterns_and_overlays(
                workspace,
                prev_snap=prev_snap,
                alloc=alloc,
                morpheme_patterns=prev_snap.morpheme_patterns,
                orthography_emendations=next_em,
                borrowings=prev_snap.borrowings,
                base_active_overlay_id=prev_snap.active_segmentation_overlay_id,
                base_segmentation_overlays=prev_snap.segmentation_overlays,
            )
            updates["morpheme_patterns"] = synced_mps
            updates["active_segmentation_overlay_id"] = synced_ov_id
            updates["segmentation_overlays"] = synced_ovs

        return updates

    total_attested = sum(1 for f in workspace.wordlist_input.forms if f.origin == "attested")
    projected_count = len(snap.orthography_emendations) + (
        0 if form_id in snap.orthography_emendations else 1
    )
    em_rate = projected_count / float(max(1, total_attested))
    diags: list[str] = []
    if em_rate > EMENDATION_OVERUSE_WARNING_RATIO:
        diags.append(
            f"unjustified_orthography_emendation advisory: {projected_count}/{total_attested} "
            f"attested forms emended ({em_rate:.2%} > 2.0%); confirm each edit is a genuine artifact."
        )

    summary_text = (
        f"emend_form_orthography on {form_id} ({form.taxon_id}, {form.concept_id}) "
        f"[{error_kind}]: {''.join(raw_segs)} -> {''.join(new_segs)}."
    )
    commit = workspace.commit_mutation(
        "emend_form_orthography",
        rationale,
        _delta,
        summary=summary_text,
        diagnostics=diags,
    )
    rebind_summary = rebind_affected_units_v3_maps(workspace, pre_maps)
    em_obj = em_holder[0]

    return EmendFormOrthographyResult(
        rev=commit.rev,
        action=act_holder[0] if act_holder else "created",
        emendation_id=em_obj.emendation_id,
        form_id=form_id,
        taxon_id=form.taxon_id,
        concept_id=form.concept_id,
        error_kind=error_kind,
        original_segments=raw_segs,
        emended_segments=new_segs,
        emendation=em_obj,
        attested_emendation_rate=round(em_rate, 6),
        rebind_summary=rebind_summary,
        diagnostics=tuple(diags),
        summary=(
            f"{em_obj.emendation_id} ({act_holder[0]}): {form_id} [{error_kind}] "
            f"{''.join(raw_segs)} -> {''.join(new_segs)} (non-destructive overlay)."
        ),
        board_delta=commit.board_delta,
    )


# ---------------------------------------------------------------------------
# 4. revert_orthography_emendation (Class A2; rationale key #1)
# ---------------------------------------------------------------------------


def revert_orthography_emendation(
    workspace: FamilyWorkspace,
    *,
    rationale: str,
    emendation_id: str,
) -> RevertOrthographyEmendationResult:
    """Retract orthography overlay ``emendation_id`` (``e*``) and re-bind ``units-v3``."""
    snap = workspace.current_snapshot
    target = next(
        (em for em in snap.orthography_emendations.values() if em.emendation_id == emendation_id),
        None,
    )
    if target is None:
        valid_ids = sorted(em.emendation_id for em in snap.orthography_emendations.values())
        _raise_tool_error(
            f"Unknown orthography emendation_id {emendation_id!r}; active emendations: {valid_ids}.",
            code="unknown-orthography-emendation",
            remediation="Query active emendation IDs via query_workspace_ledger(kind='orthography_emendations').",
        )

    raw_form = workspace.forms_by_id[target.form_id]
    raw_segs = tuple(_norm_tok(t) for t in raw_form.segments)

    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        rebind_affected_units_v3_maps,
        snapshot_affected_units_v3_maps,
    )

    pre_maps = snapshot_affected_units_v3_maps(workspace, {target.taxon_id})

    def _delta(prev_snap: WorkspaceSnapshot, alloc: WorkspaceIdAllocator) -> dict[str, Any]:
        next_em = dict(prev_snap.orthography_emendations)
        next_em.pop(target.form_id, None)
        updates: dict[str, Any] = {"orthography_emendations": next_em}

        # Synchronize active MorphemePatternRules and m* segmentation overlay after reverting e*!
        has_taxon_patterns = any(
            mp.language_id == target.taxon_id for mp in prev_snap.morpheme_patterns
        )
        in_active_overlay = (
            prev_snap.active_segmentation_overlay_id is not None
            and target.form_id in prev_snap.segmentation_overlays.get(
                prev_snap.active_segmentation_overlay_id, {}
            )
        )
        if has_taxon_patterns or in_active_overlay:
            synced_mps, synced_ov_id, synced_ovs = synchronize_morpheme_patterns_and_overlays(
                workspace,
                prev_snap=prev_snap,
                alloc=alloc,
                morpheme_patterns=prev_snap.morpheme_patterns,
                orthography_emendations=next_em,
                borrowings=prev_snap.borrowings,
                base_active_overlay_id=prev_snap.active_segmentation_overlay_id,
                base_segmentation_overlays=prev_snap.segmentation_overlays,
            )
            updates["morpheme_patterns"] = synced_mps
            updates["active_segmentation_overlay_id"] = synced_ov_id
            updates["segmentation_overlays"] = synced_ovs

        return updates

    summary_text = (
        f"Reverted orthography emendation {emendation_id} on {target.form_id} "
        f"(restored raw {''.join(raw_segs)})."
    )
    commit = workspace.commit_mutation(
        "revert_orthography_emendation",
        rationale,
        _delta,
        summary=summary_text,
    )
    rebind_summary = rebind_affected_units_v3_maps(workspace, pre_maps)
    return RevertOrthographyEmendationResult(
        rev=commit.rev,
        reverted_emendation_id=emendation_id,
        form_id=target.form_id,
        taxon_id=target.taxon_id,
        concept_id=target.concept_id,
        restored_raw_segments=raw_segs,
        rebind_summary=rebind_summary,
        summary=summary_text,
        board_delta=commit.board_delta,
    )


__all__ = [
    "EMENDATION_OVERUSE_WARNING_RATIO",
    "MIN_LEXICON_WIDE_PATTERN_MATCHES",
    "MorphemePatternMatch",
    "apply_morpheme_pattern",
    "apply_morpheme_patterns_to_segments",
    "build_morpheme_pattern_form_analysis",
    "emend_form_orthography",
    "match_morpheme_pattern",
    "parse_circumfix_spec",
    "remove_morpheme_pattern",
    "revert_orthography_emendation",
    "shared_morpheme_pattern_pairs",
    "synchronize_morpheme_patterns_and_overlays",
    "validate_morpheme_pattern_spec",
]
