"""Autosegmental syllable-template analyzer and ``SyllableTierAligner``.

Deterministically derives ``ProsodicWordStructure`` (Onset, Medial, Nucleus,
Coda, Tone/Phonation, Register, Stress, SyllableType) from flat IPA segments
without mutating ``LexicalForm.segments`` hashes, and aligns syllable-to-syllable
then strictly slot-to-slot (structurally forbidding tone-to-consonant alignment).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations
import unicodedata

from cognate_reconstruction.alignment.lingpy_adapter import (
    INCLUDE_BOUNDARIES_BY_DEFAULT,
    _AlignmentInput,
    _LazyMultipleAlignmentMap,
    _alignment_inputs,
    _pairwise_map,
    _reinsert_boundaries,
    _selection_tag,
    _strip_boundaries,
)
from cognate_reconstruction.phonology.features import (
    PRIMARY_STRESS_MARK,
    STRESS_MARKS,
    apply_stress_mark,
    feature_distance,
    is_tone_token,
    is_vowel_segment,
    parse_bipa_segment,
    strip_stress_marks,
)
from cognate_reconstruction.schemas.alignment import (
    AlignmentMember,
    AlignmentResult,
    CorrespondenceDetail,
    CorrespondenceMap,
    MultipleAlignmentMap,
)
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.prosody import (
    PhonationState,
    ProsodicSlotRole,
    ProsodicWordStructure,
    RegisterState,
    SyllableTemplate,
    SyllableType,
)

_MEDIAL_SEGMENTS = frozenset({"j", "w", "ɥ", "r", "l", "ɾ", "ɹ", "ɰ"})


def _classify_coda(coda_tokens: Sequence[str]) -> SyllableType:
    if not coda_tokens:
        return "open"
    for tok in reversed(coda_tokens):
        parsed = parse_bipa_segment(tok)
        feats = parsed.features
        # Oral stops & glottal stop -> checked_stop_coda.
        if (
            feats["sonorant"] == "-"
            and feats["continuant"] == "-"
            and feats["delayed_release"] == "-"
        ) or parsed.base == "ʔ":
            return "checked_stop_coda"
    return "sonorant_coda"


def _infer_register(
    onset_tokens: Sequence[str],
    tone_value: str | None,
    phonation: PhonationState,
) -> RegisterState | None:
    if tone_value:
        parsed_tone = parse_bipa_segment(tone_value)
        if parsed_tone.register is not None:
            return parsed_tone.register
    if phonation in {"breathy", "creaky"}:
        return "L"
    if onset_tokens:
        p0 = parse_bipa_segment(onset_tokens[0])
        if p0.features["sonorant"] == "-" and p0.features["voice"] == "+":
            return "L"
        if p0.features["sonorant"] == "-" and p0.features["voice"] == "-":
            return "H"
    return None


def _syllabify_domain(
    indices: list[int],
    segments: Sequence[str],
    start_syl_index: int,
    *,
    domain_has_explicit_stress: bool | None = None,
) -> list[SyllableTemplate]:
    """Syllabify one boundary-free contiguous span using Maximal Onset Principle."""
    if not indices:
        return []

    # Identify vowel/syllabic nuclei (grouping contiguous diphthongs/tone-bearing vowels).
    nuclei_spans: list[list[int]] = []
    pos = 0
    while pos < len(indices):
        idx = indices[pos]
        if is_vowel_segment(segments[idx]):
            span = [idx]
            # Keep immediately adjacent vowel as single diphthong nucleus only if no tone separates them.
            if pos + 1 < len(indices) and is_vowel_segment(segments[indices[pos + 1]]):
                p1 = parse_bipa_segment(segments[idx])
                p2 = parse_bipa_segment(segments[indices[pos + 1]])
                # Two distinct full vowels like V1 V2 in CVV -> treat second high glide-like vowel as diphthong nucleus.
                if p2.features["high"] == "+" and p1.tone is None and p2.tone is None:
                    span.append(indices[pos + 1])
                    pos += 1
            nuclei_spans.append(span)
        pos += 1

    # Degenerate vowelless domain (e.g., lone consonant/clitic): single degenerate syllable.
    if not nuclei_spans:
        tone_idxs = [i for i in indices if is_tone_token(segments[i])]
        seg_idxs = [i for i in indices if not is_tone_token(segments[i])]
        coda_type = _classify_coda([segments[i] for i in seg_idxs])
        tone_val = "".join(segments[i] for i in tone_idxs) if tone_idxs else None
        return [
            SyllableTemplate(
                syllable_index=start_syl_index,
                onset_indices=tuple(seg_idxs),
                medial_indices=(),
                nucleus_indices=(),
                coda_indices=(),
                tone_indices=tuple(tone_idxs),
                phonation="modal",
                register=_infer_register([segments[i] for i in seg_idxs], tone_val, "modal"),
                stressed=(start_syl_index == 0),
                syllable_type=coda_type,
                tone_value=tone_val,
            )
        ]

    # Map each token index in `indices` to its position inside `indices`.
    pos_of = {tok_idx: p for p, tok_idx in enumerate(indices)}
    num_syls = len(nuclei_spans)
    onset_bins: list[list[int]] = [[] for _ in range(num_syls)]
    medial_bins: list[list[int]] = [[] for _ in range(num_syls)]
    coda_bins: list[list[int]] = [[] for _ in range(num_syls)]
    tone_bins: list[list[int]] = [[] for _ in range(num_syls)]

    # Leading tokens before first nucleus.
    first_nuc_pos = pos_of[nuclei_spans[0][0]]
    leading = [indices[p] for p in range(0, first_nuc_pos)]
    leading_seg = [i for i in leading if not is_tone_token(segments[i])]
    leading_tone = [i for i in leading if is_tone_token(segments[i])]
    tone_bins[0].extend(leading_tone)
    if len(leading_seg) >= 2 and parse_bipa_segment(segments[leading_seg[-1]]).base in _MEDIAL_SEGMENTS:
        onset_bins[0].extend(leading_seg[:-1])
        medial_bins[0].append(leading_seg[-1])
    else:
        onset_bins[0].extend(leading_seg)

    # Intervocalic material between syllable s and s+1.
    for s in range(num_syls - 1):
        left_end = pos_of[nuclei_spans[s][-1]] + 1
        right_start = pos_of[nuclei_spans[s + 1][0]]
        between = [indices[p] for p in range(left_end, right_start)]
        if not between:
            continue
        # Separate tone tokens attached right after syllable s's nucleus/coda.
        # A tone token belongs to syllable s if it occurs before the next syllable's onset.
        tone_split_idx = -1
        for k, tok_idx in enumerate(between):
            if is_tone_token(segments[tok_idx]):
                tone_split_idx = k
        if tone_split_idx >= 0:
            # Everything up through the tone token belongs to syllable s (coda + tone);
            # everything after belongs to syllable s+1's onset/medial!
            for tok_idx in between[: tone_split_idx + 1]:
                if is_tone_token(segments[tok_idx]):
                    tone_bins[s].append(tok_idx)
                else:
                    coda_bins[s].append(tok_idx)
            after_tone = [t for t in between[tone_split_idx + 1 :] if not is_tone_token(segments[t])]
            if len(after_tone) >= 2 and parse_bipa_segment(segments[after_tone[-1]]).base in _MEDIAL_SEGMENTS:
                onset_bins[s + 1].extend(after_tone[:-1])
                medial_bins[s + 1].append(after_tone[-1])
            else:
                onset_bins[s + 1].extend(after_tone)
        else:
            # No tone separator: Maximal Onset Principle (1 consonant -> onset; 2+ -> 1st coda, rest onset/medial).
            if len(between) == 1:
                onset_bins[s + 1].append(between[0])
            elif len(between) == 2:
                # Check if C1 C2 is a valid stop/fricative + medial cluster (e.g., p r, k w, m j) vs coda + onset.
                p0 = parse_bipa_segment(segments[between[0]])
                p1 = parse_bipa_segment(segments[between[1]])
                if (
                    p0.features["sonorant"] == "-"
                    and p1.base in _MEDIAL_SEGMENTS
                ):
                    onset_bins[s + 1].append(between[0])
                    medial_bins[s + 1].append(between[1])
                else:
                    coda_bins[s].append(between[0])
                    onset_bins[s + 1].append(between[1])
            else:
                coda_bins[s].append(between[0])
                rem = between[1:]
                if len(rem) >= 2 and parse_bipa_segment(segments[rem[-1]]).base in _MEDIAL_SEGMENTS:
                    onset_bins[s + 1].extend(rem[:-1])
                    medial_bins[s + 1].append(rem[-1])
                else:
                    onset_bins[s + 1].extend(rem)

    # Trailing tokens after last nucleus.
    last_nuc_end = pos_of[nuclei_spans[-1][-1]] + 1
    for tok_idx in [indices[p] for p in range(last_nuc_end, len(indices))]:
        if is_tone_token(segments[tok_idx]):
            tone_bins[-1].append(tok_idx)
        else:
            coda_bins[-1].append(tok_idx)

    # Build SyllableTemplates.
    templates: list[SyllableTemplate] = []
    explicit_stress_found = (
        domain_has_explicit_stress
        if domain_has_explicit_stress is not None
        else any("ˈ" in segments[i] for i in indices)
    )
    for s in range(num_syls):
        onset_toks = [segments[i] for i in onset_bins[s]]
        nuc_toks = [segments[i] for i in nuclei_spans[s]]
        coda_toks = [segments[i] for i in coda_bins[s]]
        tone_toks = [segments[i] for i in tone_bins[s]]

        # Inline tone on nucleus if no standalone tone token.
        inline_tones = [
            parse_bipa_segment(tok).tone
            for tok in (*nuc_toks, *coda_toks)
            if parse_bipa_segment(tok).tone is not None
        ]
        tone_val = (
            "".join(tone_toks)
            if tone_toks
            else ("".join(t for t in inline_tones if t) if inline_tones else None)
        )

        # Phonation priority from nucleus then onset/coda.
        phonation: PhonationState = "modal"
        for tok in (*nuc_toks, *onset_toks, *coda_toks):
            p = parse_bipa_segment(tok)
            if p.phonation != "modal":
                phonation = p.phonation
                break

        syl_type = _classify_coda(coda_toks)
        register = _infer_register(onset_toks, tone_val, phonation)
        all_s_idxs = (*onset_bins[s], *medial_bins[s], *nuclei_spans[s], *coda_bins[s], *tone_bins[s])
        stressed = (
            any("ˈ" in segments[i] for i in all_s_idxs)
            if explicit_stress_found
            else (start_syl_index + s == 0)
        )
        templates.append(
            SyllableTemplate(
                syllable_index=start_syl_index + s,
                onset_indices=tuple(onset_bins[s]),
                medial_indices=tuple(medial_bins[s]),
                nucleus_indices=tuple(nuclei_spans[s]),
                coda_indices=tuple(coda_bins[s]),
                tone_indices=tuple(tone_bins[s]),
                phonation=phonation,
                register=register,
                stressed=stressed,
                syllable_type=syl_type,
                tone_value=tone_val,
            )
        )
    return templates


def analyze_prosodic_word(
    segments: Sequence[str],
    *,
    form_id: str | None = None,
    boundary_tokens: frozenset[str] = MORPHOLOGICAL_BOUNDARY_TOKENS,
) -> ProsodicWordStructure:
    """Deterministically decompose ``segments`` into a ``ProsodicWordStructure``.

    Never mutates ``segments`` or any ``LexicalForm`` hash.
    """
    segs = tuple(segments)
    if not segs:
        raise ValueError("Cannot analyze empty segment sequence")

    boundary_indices: list[int] = []
    # Group sub-domains by opaque '+' prosodic domain so explicit ˈ across '-' affixes
    # suppresses default syllable-0 stress on an unstressed prefix in the same prosodic word.
    plus_groups: list[list[list[int]]] = []
    cur_group: list[list[int]] = []
    current: list[int] = []
    for idx, tok in enumerate(segs):
        if tok in boundary_tokens:
            boundary_indices.append(idx)
            if current:
                cur_group.append(current)
                current = []
            if tok == "+":
                if cur_group:
                    plus_groups.append(cur_group)
                    cur_group = []
        else:
            current.append(idx)
    if current:
        cur_group.append(current)
    if cur_group:
        plus_groups.append(cur_group)

    syllables: list[SyllableTemplate] = []
    for grp in plus_groups:
        grp_has_stress = any(
            PRIMARY_STRESS_MARK in segs[i] for dom in grp for i in dom
        )
        for dom in grp:
            syllables.extend(
                _syllabify_domain(
                    dom,
                    segs,
                    start_syl_index=len(syllables),
                    domain_has_explicit_stress=grp_has_stress,
                )
            )

    roles: list[ProsodicSlotRole] = ["onset"] * len(segs)
    for b_idx in boundary_indices:
        roles[b_idx] = "boundary"
    for syl in syllables:
        for idx in syl.onset_indices:
            roles[idx] = "onset"
        for idx in syl.medial_indices:
            roles[idx] = "medial"
        for idx in syl.nucleus_indices:
            roles[idx] = "nucleus"
        for idx in syl.coda_indices:
            roles[idx] = "coda"
        for idx in syl.tone_indices:
            roles[idx] = "tone"

    return ProsodicWordStructure(
        form_id=form_id,
        segments=segs,
        syllables=tuple(syllables),
        boundary_indices=tuple(boundary_indices),
        slot_roles=tuple(roles),
    )


def explicit_stressed_syllable_indices(
    segments: Sequence[str],
    *,
    boundary_tokens: frozenset[str] = MORPHOLOGICAL_BOUNDARY_TOKENS,
) -> tuple[int, ...]:
    """Return 0-based syllable indices carrying an explicit primary stress mark ``ˈ``.

    Syllabifies transparently across affix ``-`` while splitting at compound ``+``.
    Returns ``()`` when no token contains ``ˈ`` (never defaults to syllable 0).
    """
    segs = tuple(unicodedata.normalize("NFC", s) for s in segments)
    if not segs or not any(PRIMARY_STRESS_MARK in tok for tok in segs):
        return ()

    plus_domains: list[list[int]] = []
    cur: list[int] = []
    for idx, tok in enumerate(segs):
        if tok == "+":
            if cur:
                plus_domains.append(cur)
                cur = []
        elif tok in boundary_tokens:
            continue
        else:
            cur.append(idx)
    if cur:
        plus_domains.append(cur)

    stressed_indices: list[int] = []
    syl_offset = 0
    for dom in plus_domains:
        syls = _syllabify_domain(
            dom,
            segs,
            start_syl_index=syl_offset,
            domain_has_explicit_stress=True,
        )
        for syl in syls:
            if any(PRIMARY_STRESS_MARK in segs[i] for i in syl.all_indices):
                stressed_indices.append(syl.syllable_index)
        syl_offset += len(syls)
    return tuple(stressed_indices)


def explicit_stressed_vowel_indices(
    segments: Sequence[str],
    *,
    boundary_tokens: frozenset[str] = MORPHOLOGICAL_BOUNDARY_TOKENS,
) -> tuple[int, ...]:
    """Return 0-based ordinals among vowel tokens carrying explicit primary stress ``ˈ``.

    Invariant to hiatus ``VV`` vs. diphthong syllabification differences (e.g.
    ``("l", "aː", "ˈi")`` -> ``(1,)``; ``("ˈl", "aː", "i")`` -> ``(0,)``).
    Returns ``()`` when no token carries ``ˈ`` (never defaults to 0).
    """
    segs = tuple(unicodedata.normalize("NFC", s) for s in segments)
    if not segs or not any(PRIMARY_STRESS_MARK in tok for tok in segs):
        return ()
    norm = normalize_stress_to_nucleus(segs, boundary_tokens=boundary_tokens)
    stressed_ordinals: list[int] = []
    vowel_ord = 0
    for tok in norm:
        if tok in boundary_tokens:
            continue
        if is_vowel_segment(tok):
            if PRIMARY_STRESS_MARK in tok:
                stressed_ordinals.append(vowel_ord)
            vowel_ord += 1
    return tuple(stressed_ordinals)


def normalize_stress_to_nucleus(
    segments: Sequence[str],
    *,
    boundary_tokens: frozenset[str] = MORPHOLOGICAL_BOUNDARY_TOKENS,
) -> tuple[str, ...]:
    """Normalize explicit ``ˈ`` onto each stressed syllable's vowel nucleus.

    - If ``ˈ`` is already attached to a vowel token inside a syllable's nucleus
      (including the second vowel of a hiatus ``VV`` span like ``l aː ˈi``), keeps
      ``ˈ`` on that exact vowel token.
    - Moves ``ˈ`` from non-syllabic onset/medial/coda tokens (``ˈt a`` -> ``t ˈa``)
      onto the syllable's primary vowel nucleus.
    - Strips ``ˌ`` and never invents ``ˈ`` on unmarked forms.
    """
    segs = tuple(unicodedata.normalize("NFC", s) for s in segments)
    if not segs:
        return ()
    if not any(ch in STRESS_MARKS for tok in segs for ch in tok):
        return segs

    out = [
        tok if tok in boundary_tokens else strip_stress_marks(tok)
        for tok in segs
    ]
    if any(PRIMARY_STRESS_MARK in tok for tok in segs):
        plus_domains: list[list[int]] = []
        cur: list[int] = []
        for idx, tok in enumerate(segs):
            if tok == "+":
                if cur:
                    plus_domains.append(cur)
                    cur = []
            elif tok in boundary_tokens:
                continue
            else:
                cur.append(idx)
        if cur:
            plus_domains.append(cur)

        for dom in plus_domains:
            syls = _syllabify_domain(
                dom,
                segs,
                start_syl_index=0,
                domain_has_explicit_stress=True,
            )
            for syl in syls:
                if not any(PRIMARY_STRESS_MARK in segs[i] for i in syl.all_indices):
                    continue
                stressed_nuc_indices = [
                    idx
                    for idx in syl.nucleus_indices
                    if PRIMARY_STRESS_MARK in segs[idx]
                ]
                if stressed_nuc_indices:
                    for nuc_idx in stressed_nuc_indices:
                        if out[nuc_idx]:
                            out[nuc_idx] = apply_stress_mark(
                                out[nuc_idx], PRIMARY_STRESS_MARK
                            )
                elif syl.nucleus_indices:
                    nuc_idx = syl.nucleus_indices[0]
                    if out[nuc_idx]:
                        out[nuc_idx] = apply_stress_mark(
                            out[nuc_idx], PRIMARY_STRESS_MARK
                        )
                elif syl.segmental_indices:
                    for seg_idx in syl.segmental_indices:
                        if out[seg_idx]:
                            out[seg_idx] = apply_stress_mark(
                                out[seg_idx], PRIMARY_STRESS_MARK
                            )
                            break
    return tuple(tok for tok in out if tok)


# ---------------------------------------------------------------------------
# SyllableTierAligner: syllable-to-syllable then strict slot-to-slot alignment
# ---------------------------------------------------------------------------

_SLOT_ORDER: tuple[str, ...] = (
    "onset_indices",
    "medial_indices",
    "nucleus_indices",
    "coda_indices",
    "tone_indices",
)


def _syllable_tokens(
    struct: ProsodicWordStructure,
    syl: SyllableTemplate,
    slot_attr: str,
) -> tuple[str, ...]:
    return tuple(struct.segments[i] for i in getattr(syl, slot_attr))


def _syllable_similarity(
    struct_a: ProsodicWordStructure,
    syl_a: SyllableTemplate,
    struct_b: ProsodicWordStructure,
    syl_b: SyllableTemplate,
) -> float:
    """Compute similarity between two syllables across matched prosodic slots."""
    weights = {
        "onset_indices": 1.3,
        "medial_indices": 0.6,
        "nucleus_indices": 1.5,
        "coda_indices": 1.2,
        "tone_indices": 0.6,
    }
    score = 0.0
    for attr, w in weights.items():
        ta = _syllable_tokens(struct_a, syl_a, attr)
        tb = _syllable_tokens(struct_b, syl_b, attr)
        if not ta and not tb:
            score += 0.25 * w
        elif not ta or not tb:
            score -= 0.55 * w
        else:
            pair_dist = feature_distance(ta[0], tb[0])
            score += w * (1.0 - 2.0 * pair_dist)
    return score


def _align_syllable_profiles(
    prof_a: tuple[tuple[tuple[ProsodicWordStructure, SyllableTemplate] | None, ...], ...],
    prof_b: tuple[tuple[tuple[ProsodicWordStructure, SyllableTemplate] | None, ...], ...],
    *,
    gap_penalty: float = -1.6,
) -> tuple[tuple[tuple[tuple[ProsodicWordStructure, SyllableTemplate] | None, ...], ...], float]:
    """Needleman-Wunsch alignment of syllable-sequence profiles."""
    rows_a = len(prof_a)
    rows_b = len(prof_b)
    len_a = len(prof_a[0]) if rows_a else 0
    len_b = len(prof_b[0]) if rows_b else 0

    if len_a == 0 and len_b == 0:
        return ((),) * (rows_a + rows_b), 0.0
    if len_a == 0:
        return (tuple((None,) * len_b for _ in range(rows_a)) + prof_b), gap_penalty * len_b
    if len_b == 0:
        return (prof_a + tuple((None,) * len_a for _ in range(rows_b))), gap_penalty * len_a

    cols_a = [tuple(prof_a[r][c] for r in range(rows_a)) for c in range(len_a)]
    cols_b = [tuple(prof_b[r][c] for r in range(rows_b)) for c in range(len_b)]

    dp = [[0.0] * (len_b + 1) for _ in range(len_a + 1)]
    bt = [[0] * (len_b + 1) for _ in range(len_a + 1)]
    for i in range(1, len_a + 1):
        dp[i][0] = i * gap_penalty
        bt[i][0] = 1
    for j in range(1, len_b + 1):
        dp[0][j] = j * gap_penalty
        bt[0][j] = 2

    for i in range(1, len_a + 1):
        ca = [item for item in cols_a[i - 1] if item is not None]
        for j in range(1, len_b + 1):
            cb = [item for item in cols_b[j - 1] if item is not None]
            if ca and cb:
                sim = sum(
                    _syllable_similarity(sa, sya, sb, syb)
                    for sa, sya in ca
                    for sb, syb in cb
                ) / float(len(ca) * len(cb))
            else:
                sim = gap_penalty * 0.5
            diag = dp[i - 1][j - 1] + sim
            up = dp[i - 1][j] + gap_penalty
            left = dp[i][j - 1] + gap_penalty
            if diag >= up and diag >= left:
                dp[i][j] = diag
                bt[i][j] = 0
            elif up >= left:
                dp[i][j] = up
                bt[i][j] = 1
            else:
                dp[i][j] = left
                bt[i][j] = 2

    out_cols: list[tuple[tuple[ProsodicWordStructure, SyllableTemplate] | None, ...]] = []
    i, j = len_a, len_b
    gap_a = (None,) * rows_a
    gap_b = (None,) * rows_b
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == 0:
            out_cols.append(cols_a[i - 1] + cols_b[j - 1])
            i -= 1
            j -= 1
        elif move == 1:
            out_cols.append(cols_a[i - 1] + gap_b)
            i -= 1
        else:
            out_cols.append(gap_a + cols_b[j - 1])
            j -= 1
    out_cols.reverse()
    width = len(out_cols)
    merged = tuple(
        tuple(out_cols[c][r] for c in range(width))
        for r in range(rows_a + rows_b)
    )
    return merged, dp[len_a][len_b]


def align_sequences_syllable_tier(
    sequences: Sequence[tuple[str, ...]],
) -> tuple[tuple[tuple[str | None, ...], ...], tuple[ProsodicSlotRole, ...], float]:
    """Align words syllable-to-syllable then strictly slot-to-slot.

    Guarantees structural separation of ``onset``, ``medial``, ``nucleus``,
    ``coda``, and ``tone`` columns — a tone token can NEVER align with a
    consonant or vowel!
    """
    n = len(sequences)
    if n == 0:
        return (), (), 0.0

    structs = [
        analyze_prosodic_word(seq) if seq else None
        for seq in sequences
    ]
    syl_rows: list[tuple[tuple[ProsodicWordStructure, SyllableTemplate] | None, ...]] = [
        tuple((st, syl) for syl in st.syllables) if st is not None else ()
        for st in structs
    ]

    if n == 1:
        row = tuple(sequences[0])
        roles = structs[0].slot_roles if structs[0] is not None else ()
        return (row,), roles, 0.0

    # Progressive syllable-level alignment longest-first.
    order = sorted(range(n), key=lambda idx: (-len(syl_rows[idx]), idx))
    syl_profile: tuple[tuple[tuple[ProsodicWordStructure, SyllableTemplate] | None, ...], ...] = (
        syl_rows[order[0]],
    )
    total_score = 0.0
    for idx in order[1:]:
        syl_profile, step_score = _align_syllable_profiles(syl_profile, (syl_rows[idx],))
        total_score += step_score

    # Restore original row ordering at syllable level.
    ordered_syl_rows: list[tuple[tuple[ProsodicWordStructure, SyllableTemplate] | None, ...]] = [()] * n
    for pos, orig_idx in enumerate(order):
        ordered_syl_rows[orig_idx] = syl_profile[pos]

    syl_width = len(ordered_syl_rows[0]) if ordered_syl_rows else 0
    row_buffers: list[list[str | None]] = [[] for _ in range(n)]
    col_roles: list[ProsodicSlotRole] = []

    slot_role_map: dict[str, ProsodicSlotRole] = {
        "onset_indices": "onset",
        "medial_indices": "medial",
        "nucleus_indices": "nucleus",
        "coda_indices": "coda",
        "tone_indices": "tone",
    }

    for syl_col in range(syl_width):
        for slot_attr in _SLOT_ORDER:
            slot_seqs: list[tuple[str, ...]] = []
            for r in range(n):
                cell = ordered_syl_rows[r][syl_col]
                if cell is None:
                    slot_seqs.append(())
                else:
                    st, syl = cell
                    slot_seqs.append(_syllable_tokens(st, syl, slot_attr))
            if not any(slot_seqs):
                continue
            max_slot_len = max(len(s) for s in slot_seqs)
            if max_slot_len == 1:
                for r in range(n):
                    row_buffers[r].append(slot_seqs[r][0] if slot_seqs[r] else None)
                col_roles.append(slot_role_map[slot_attr])
            else:
                from cognate_reconstruction.alignment.feature_aligner import (
                    align_sequences_feature_msa,
                )

                non_empty_indices = [r for r in range(n) if slot_seqs[r]]
                sub_aligned, _ = align_sequences_feature_msa(
                    [slot_seqs[r] for r in non_empty_indices]
                )
                sub_width = len(sub_aligned[0]) if sub_aligned else 0
                sub_map = {
                    orig_r: sub_aligned[pos]
                    for pos, orig_r in enumerate(non_empty_indices)
                }
                for r in range(n):
                    row_buffers[r].extend(sub_map.get(r, (None,) * sub_width))
                col_roles.extend([slot_role_map[slot_attr]] * sub_width)

    aligned_rows = tuple(tuple(buf) for buf in row_buffers)
    return aligned_rows, tuple(col_roles), round(total_score / float(max(1, n - 1)), 6)


class SyllableTierAligner:
    """Autosegmental syllable-and-slot tier aligner implementing ``AlignmentProvider``."""

    def __init__(self, *, method: str = "syllable_tier", mode: str = "global") -> None:
        self.method = method
        self.mode = mode

    def _align_group(
        self,
        alignment_id: str,
        concept_id: str,
        cognate_set_id: str | None,
        items: Sequence[_AlignmentInput],
    ) -> AlignmentResult:
        stripped = [
            _strip_boundaries(item.segments, item.form.morphological_boundary_tokens)
            for item in items
        ]
        phonetic_rows = [row for row, _ in stripped]
        seams_list = [seams for _, seams in stripped]

        if all(not row for row in phonetic_rows):
            aligned_rows: tuple[tuple[str | None, ...], ...] = tuple(() for _ in phonetic_rows)
            score = 0.0
        else:
            aligned_rows, _roles, score = align_sequences_syllable_tier(phonetic_rows)

        reinserted = _reinsert_boundaries(
            aligned_rows,
            seams_list,
            [item.segments for item in items],
        )
        members = tuple(
            AlignmentMember(
                form_id=item.form.form_id,
                variety_id=item.form.variety_id,
                concept_id=item.form.concept_id,
                aligned_segments=row,
                is_anchor=item.is_anchor,
                membership_id=item.membership_id,
                membership_scope=item.membership_scope,
                membership_interpretation=item.membership_interpretation,
                source_segment_indices=item.source_segment_indices,
                source_slice_unit=item.source_slice_unit,
            )
            for item, row in zip(items, reinserted, strict=True)
        )
        return AlignmentResult(
            alignment_id=alignment_id,
            concept_id=concept_id,
            members=members,
            cognate_set_id=cognate_set_id,
            alignment_score=score,
            method="syllable_tier",
            mode="global",
        )

    def align_multiple(
        self,
        lexicons: Sequence[LanguageLexicon],
        anchors: Sequence[LexicalForm] = (),
        *,
        respect_cognate_sets: bool = True,
        correspondence_detail: CorrespondenceDetail = CorrespondenceDetail.FULL,
        include_boundaries: bool = INCLUDE_BOUNDARIES_BY_DEFAULT,
    ) -> MultipleAlignmentMap:
        correspondence_detail = CorrespondenceDetail(correspondence_detail)
        if len(lexicons) < 2:
            raise ValueError("multiple alignment requires at least two lexicons")
        variety_ids = tuple(lexicon.variety_id for lexicon in lexicons)
        if len(set(variety_ids)) != len(variety_ids):
            raise ValueError("multiple alignment lexicons must have unique variety IDs")

        groups: dict[tuple[str, str | None], list[_AlignmentInput]] = defaultdict(list)
        for lexicon in lexicons:
            for form in lexicon.forms:
                for item in _alignment_inputs(
                    form,
                    is_anchor=False,
                    respect_cognate_sets=respect_cognate_sets,
                    include_boundaries=include_boundaries,
                ):
                    groups[(form.concept_id, item.cognate_set_id)].append(item)

        anchor_inputs_by_concept: dict[str, list[_AlignmentInput]] = defaultdict(list)
        for anchor in anchors:
            for item in _alignment_inputs(
                anchor,
                is_anchor=True,
                respect_cognate_sets=respect_cognate_sets,
                include_boundaries=include_boundaries,
            ):
                anchor_inputs_by_concept[anchor.concept_id].append(item)

        selection_tag = _selection_tag(variety_ids)
        alignments: list[AlignmentResult] = []
        for (concept_id, cognate_set_id), items in sorted(
            groups.items(), key=lambda pair: (pair[0][0], pair[0][1] or "")
        ):
            distinct_varieties = {item.form.variety_id for item in items}
            if len(distinct_varieties) < 2:
                continue
            attached_anchors = tuple(
                item
                for item in anchor_inputs_by_concept.get(concept_id, ())
                if not respect_cognate_sets
                or item.cognate_set_id is None
                or cognate_set_id is None
                or item.cognate_set_id == cognate_set_id
            )
            group_suffix = cognate_set_id or "all"
            alignment_id = f"{selection_tag}:{concept_id}:{group_suffix}"
            alignments.append(
                self._align_group(
                    alignment_id,
                    concept_id,
                    cognate_set_id,
                    tuple(items) + attached_anchors,
                )
            )

        alignments_tuple = tuple(alignments)
        if correspondence_detail is CorrespondenceDetail.SUMMARY:
            return _LazyMultipleAlignmentMap(
                variety_ids=variety_ids,
                alignments=alignments_tuple,
                pairwise_correspondences=(),
                detail=correspondence_detail,
            )
        pairwise = tuple(
            _pairwise_map(left_id, right_id, alignments_tuple, correspondence_detail)
            for left_id, right_id in combinations(variety_ids, 2)
        )
        return MultipleAlignmentMap(
            variety_ids=variety_ids,
            alignments=alignments_tuple,
            pairwise_correspondences=pairwise,
            detail=correspondence_detail,
        )

    def align(
        self,
        left: LanguageLexicon,
        right: LanguageLexicon,
        anchors: Sequence[LexicalForm] = (),
        *,
        include_boundaries: bool = INCLUDE_BOUNDARIES_BY_DEFAULT,
    ) -> CorrespondenceMap:
        multiple = self.align_multiple(
            (left, right),
            anchors,
            respect_cognate_sets=True,
            correspondence_detail=CorrespondenceDetail.FULL,
            include_boundaries=include_boundaries,
        )
        return multiple.pairwise_correspondences[0]


__all__ = [
    "SyllableTierAligner",
    "align_sequences_syllable_tier",
    "analyze_prosodic_word",
    "explicit_stressed_syllable_indices",
    "explicit_stressed_vowel_indices",
    "normalize_stress_to_nucleus",
]
