"""Blind witness conservatism diagnostics and marginal segment profiles.

Purely data-driven (zero language-name priors or textbook heuristics): computes
phoneme entropy, coda contrast entropy, mean word length, correspondence
collapse ratio, erosion flags, and ``< 2%`` singleton-leaf marginal segment
profiles for ``survey_node_dossier`` and Stage-2 ``relic_archaism`` promotion.
"""

from __future__ import annotations

import math
import statistics
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import Field

from cognate_reconstruction.phonology.features import (
    feature_distance,
    has_stress_mark,
    is_consonant_segment,
    is_tone_token,
    is_vowel_segment,
    reattach_standalone_stress_tokens,
    segment_matches_builtin_class,
    sequence_feature_ned,
    strip_stress_marks,
)
from cognate_reconstruction.phonology.tonal import is_chao_tone_token, parse_chao_tone
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    NonEmptyStr,
    WorkbenchModel,
)


class ChildConservatismReport(WorkbenchModel):
    """Blind structural conservatism profile for one child taxon of a node."""

    taxon_id: NonEmptyStr
    form_count: int = Field(ge=0)
    unique_segment_count: int = Field(ge=0)
    phoneme_entropy_bits: float = Field(ge=0.0)
    coda_segment_count: int = Field(ge=0)
    coda_entropy_bits: float = Field(ge=0.0)
    mean_word_length: float = Field(ge=0.0)
    mean_vowel_count: float = Field(default=0.0, ge=0.0)
    mean_consonant_count: float = Field(default=0.0, ge=0.0)
    correspondence_collapse_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    final_apocope_exposure_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    final_coda_loss_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    erosion_flags: tuple[str, ...] = ()
    conservatism_score: float = Field(default=0.0)
    recommended_witness: bool = False


class MarginalSegmentProfile(WorkbenchModel):
    """Rare (< 2% relative frequency) or singleton-taxon segment diagnostic."""

    segment: NonEmptyStr
    taxon_ids: tuple[NonEmptyStr, ...] = Field(min_length=1)
    occurrence_count: int = Field(ge=1)
    relative_frequency: float = Field(ge=0.0, le=1.0)
    is_singleton_taxon: bool = False
    classification: Literal["relic_archaism_candidate", "loan_or_substrate_hint"]
    sample_concept_ids: tuple[NonEmptyStr, ...] = ()
    note: NonEmptyStr


def _shannon_entropy(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _fisher_exact_2x2(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher hypergeometric p-value for ``[[a, b], [c, d]]``."""
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if r1 <= 0 or r2 <= 0 or c1 <= 0 or (b + d) <= 0:
        return 1.0
    denom = _log_comb(n, c1)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_obs = math.exp(_log_comb(r1, a) + _log_comb(r2, c1 - a) - denom)
    tol = p_obs * (1.0 + 1e-12)
    p_total = 0.0
    for k in range(lo, hi + 1):
        pk = math.exp(_log_comb(r1, k) + _log_comb(r2, c1 - k) - denom)
        if pk <= tol:
            p_total += pk
    return min(1.0, p_total)


_FRONT_ROUNDED_HARMONY_BASES: Mapping[str, tuple[str, ...]] = {
    "y": ("u", "i"),
    "ø": ("o", "e"),
    "œ": ("ɔ", "ɛ", "o", "e"),
    "ʏ": ("ʊ", "ɪ", "u", "i"),
    "ɶ": ("ɑ", "a", "ɔ", "ɛ"),
}
_UNITARY_PALATAL_STOP_BASES: Mapping[str, str] = {
    "c": "k",
    "ɟ": "g",
}
_PALATAL_ADJ_CONSONANTS: frozenset[str] = frozenset(
    {"j", "ɲ", "ʎ", "c", "ɟ", "ç", "ʝ", "ʃ", "ʒ", "tʃ", "dʒ", "ɕ", "ʑ", "tɕ", "dʑ"}
)


def _is_front_vowel_seg(tok: str) -> bool:
    return bool(tok) and tok != "#" and is_vowel_segment(tok) and segment_matches_builtin_class(
        tok, "FRONT_VOWEL"
    )


def _is_low_vowel_seg(tok: str) -> bool:
    return bool(tok) and tok != "#" and is_vowel_segment(tok) and segment_matches_builtin_class(
        tok, "LOW_VOWEL"
    )


def _is_round_vowel_seg(tok: str) -> bool:
    return bool(tok) and tok != "#" and is_vowel_segment(tok) and segment_matches_builtin_class(
        tok, "ROUND_VOWEL"
    )


def _is_nasal_seg(tok: str) -> bool:
    return bool(tok) and tok != "#" and segment_matches_builtin_class(tok, "NASAL")


def _is_palatal_adj_consonant(tok: str) -> bool:
    return bool(tok) and tok != "#" and (tok in {"j", "ɲ", "ʎ", "ɥ"} or "ʲ" in tok)


def _is_labial_glide_adj(tok: str) -> bool:
    return bool(tok) and tok != "#" and (tok in {"w", "ɥ"} or "ʷ" in tok)


def _strip_combining_nasal_tilde(seg: str) -> str | None:
    """If ``seg`` carries Unicode combining tilde (U+0303) in NFD, return NFC oral base."""
    nfd = unicodedata.normalize("NFD", seg)
    if "\u0303" not in nfd:
        return None
    stripped = unicodedata.normalize("NFC", nfd.replace("\u0303", ""))
    return stripped if (stripped and stripped != seg) else None


def _is_contour_tone(tok: str) -> bool:
    """Return True iff ``tok`` is a contour tone (distinct pitch targets, e.g. ²¹, ³⁵, ¹³)."""
    if is_chao_tone_token(tok):
        return len(set(parse_chao_tone(tok))) >= 2
    return tok in {"HL", "LH", "HLH", "LHL"}


def _tone_register_bucket(tok: str) -> str | None:
    """Map tone token to coarse upper ('H') vs lower ('L') register for onset-tone correlation."""
    if is_chao_tone_token(tok):
        lvls = parse_chao_tone(tok)
        return "H" if max(lvls) >= 4 else "L"
    if tok in {"H", "H1", "H2", "HL", "A", "B", "D1"}:
        return "H"
    if tok in {"L", "L1", "L2", "LH", "C", "D2"}:
        return "L"
    return None


def _compute_taxon_tonal_stats(
    raw_forms: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """Compute per-taxon tonal inventory, contour rate, onset-tone correlation, and voiced-stop rate."""
    tone_counts: Counter[str] = Counter()
    tonal_forms = 0
    total_forms = 0
    contour_tokens = 0
    total_tone_tokens = 0
    voiced_stops = 0
    total_consonants = 0
    # Onset voicing vs tone register 2x2 counts: [voiced_H, voiced_L, voiceless_H, voiceless_L]
    onset_tone_counts: Counter[tuple[str, str]] = Counter()
    onset_by_tone: dict[str, Counter[str]] = defaultdict(Counter)

    for raw_form in raw_forms:
        if not raw_form:
            continue
        total_forms += 1
        form_tones: list[str] = []
        # Walk form tracking most recent onset obstruent before each vowel/tone
        cur_onset_voice: str | None = None
        seen_vowel_since_onset = False
        for raw_tok in reattach_standalone_stress_tokens(raw_form):
            if raw_tok in MORPHOLOGICAL_BOUNDARY_TOKENS:
                cur_onset_voice = None
                seen_vowel_since_onset = False
                continue
            if is_tone_token(raw_tok):
                form_tones.append(raw_tok)
                tone_counts[raw_tok] += 1
                total_tone_tokens += 1
                if _is_contour_tone(raw_tok):
                    contour_tokens += 1
                if cur_onset_voice is not None:
                    reg = _tone_register_bucket(raw_tok)
                    if reg is not None:
                        onset_tone_counts[(cur_onset_voice, reg)] += 1
                    onset_by_tone[raw_tok][cur_onset_voice] += 1
                continue
            cleaned = _normalize_segment_token(raw_tok)
            if cleaned is None:
                continue
            if is_vowel_segment(cleaned):
                seen_vowel_since_onset = True
            elif is_consonant_segment(cleaned):
                total_consonants += 1
                if segment_matches_builtin_class(cleaned, "VOICED_STOP"):
                    voiced_stops += 1
                if seen_vowel_since_onset:
                    # Starting a new syllable onset
                    cur_onset_voice = None
                    seen_vowel_since_onset = False
                if segment_matches_builtin_class(cleaned, "VOICED_OBSTRUENT"):
                    cur_onset_voice = "V"
                elif segment_matches_builtin_class(cleaned, "VOICELESS_OBSTRUENT"):
                    cur_onset_voice = "U"
        if form_tones:
            tonal_forms += 1

    # Fisher test for onset-tone correlation (registrogenesis signature)
    min_onset_tone_p = 1.0
    v_h = onset_tone_counts[("V", "H")]
    v_l = onset_tone_counts[("V", "L")]
    u_h = onset_tone_counts[("U", "H")]
    u_l = onset_tone_counts[("U", "L")]
    if (v_h + v_l) >= 4 and (u_h + u_l) >= 4:
        min_onset_tone_p = min(min_onset_tone_p, _fisher_exact_2x2(v_h, v_l, u_h, u_l))
    total_v = sum(c["V"] for c in onset_by_tone.values())
    total_u = sum(c["U"] for c in onset_by_tone.values())
    if total_v >= 4 and total_u >= 4 and len(onset_by_tone) >= 2:
        for t_tok, vc in onset_by_tone.items():
            tv = vc["V"]
            tu = vc["U"]
            if (tv + tu) >= 4:
                p_t = _fisher_exact_2x2(tv, total_v - tv, tu, total_u - tu)
                if p_t < min_onset_tone_p:
                    min_onset_tone_p = p_t

    return {
        "tonal_form_rate": (tonal_forms / float(total_forms)) if total_forms > 0 else 0.0,
        "n_tones": len(tone_counts),
        "tone_ent": _shannon_entropy(tone_counts),
        "contour_rate": (contour_tokens / float(total_tone_tokens)) if total_tone_tokens > 0 else 0.0,
        "voiced_stop_rate": (voiced_stops / float(total_consonants)) if total_consonants > 0 else 0.0,
        "onset_tone_corr_p": min_onset_tone_p,
    }


def _extract_stress_annotated_segments(raw_form: Sequence[str]) -> list[tuple[str, bool]]:
    """Strip boundaries/tones while preserving syllable-level stress on vowels."""
    reattached = reattach_standalone_stress_tokens(raw_form)
    out: list[tuple[str, bool]] = []
    pending_onset_stress = False
    for tok in reattached:
        if tok in MORPHOLOGICAL_BOUNDARY_TOKENS or is_tone_token(tok):
            if tok == "+":
                pending_onset_stress = False
            continue
        tok_has_stress = has_stress_mark(tok)
        cleaned = _normalize_segment_token(tok)
        if cleaned is None:
            continue
        if is_vowel_segment(cleaned):
            is_str = tok_has_stress or pending_onset_stress
            pending_onset_stress = False
            out.append((cleaned, is_str))
        else:
            if tok_has_stress:
                pending_onset_stress = True
            out.append((cleaned, False))
    return out


def _build_taxon_segment_env_profiles(
    raw_forms: Sequence[Sequence[str]],
) -> tuple[dict[str, dict[str, Counter[str]]], bool]:
    """Collect per-segment phonological environment histograms within one taxon."""
    profiles: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    taxon_has_stress = False
    for raw_form in raw_forms:
        seq = _extract_stress_annotated_segments(raw_form)
        if not seq:
            continue
        v_indices = [idx for idx, (s, _) in enumerate(seq) if is_vowel_segment(s)]
        v_pos_map = {idx: pos for pos, idx in enumerate(v_indices)}
        n_v = len(v_indices)
        n_seq = len(seq)
        for idx, (seg, is_str) in enumerate(seq):
            if is_str:
                taxon_has_stress = True
            ltok = seq[idx - 1][0] if idx > 0 else "#"
            rtok = seq[idx + 1][0] if idx + 1 < n_seq else "#"
            p = profiles[seg]
            p["left_coarse"][
                "#" if ltok == "#" else ("V" if is_vowel_segment(ltok) else "C")
            ] += 1
            p["right_coarse"][
                "#" if rtok == "#" else ("V" if is_vowel_segment(rtok) else "C")
            ] += 1
            p["left_front"]["V_front" if _is_front_vowel_seg(ltok) else "other"] += 1
            p["right_front"]["V_front" if _is_front_vowel_seg(rtok) else "other"] += 1
            p["left_low"]["V_low" if _is_low_vowel_seg(ltok) else "other"] += 1
            p["right_low"]["V_low" if _is_low_vowel_seg(rtok) else "other"] += 1
            p["left_nasal"]["N" if _is_nasal_seg(ltok) else "other"] += 1
            p["right_nasal"]["N" if _is_nasal_seg(rtok) else "other"] += 1
            p["intervocalic"][
                "V_V" if (is_vowel_segment(ltok) and is_vowel_segment(rtok)) else "other"
            ] += 1
            if idx in v_pos_map:
                vp = v_pos_map[idx]
                def _is_unrounded_front_trigger(v: str) -> bool:
                    base_v = (_strip_combining_nasal_tilde(v) or v).replace("ː", "")
                    return _is_front_vowel_seg(base_v) and base_v not in _FRONT_ROUNDED_HARMONY_BASES

                def _is_back_round_trigger(v: str) -> bool:
                    base_v = (_strip_combining_nasal_tilde(v) or v).replace("ː", "")
                    return _is_round_vowel_seg(base_v) and base_v not in _FRONT_ROUNDED_HARMONY_BASES

                other_vowels = [seq[v_indices[k]][0] for k in range(n_v) if k != vp]
                has_adj_front = (
                    any(_is_unrounded_front_trigger(ov) for ov in other_vowels)
                    or _is_palatal_adj_consonant(ltok)
                    or _is_palatal_adj_consonant(rtok)
                )
                has_adj_round = (
                    any(_is_back_round_trigger(ov) for ov in other_vowels)
                    or _is_labial_glide_adj(ltok)
                    or _is_labial_glide_adj(rtok)
                )
                p["adj_vowel_front"]["adj_front" if has_adj_front else "other"] += 1
                p["adj_vowel_round"]["adj_round" if has_adj_round else "other"] += 1
                p["stressed"]["stressed" if is_str else "unstressed"] += 1
                p["initial_syllable"]["init" if vp == 0 else "other"] += 1
                p["final_syllable"]["final" if vp == n_v - 1 else "other"] += 1
                p["penultimate_syllable"][
                    "penult" if (n_v >= 2 and vp == n_v - 2) else "other"
                ] += 1
    return profiles, taxon_has_stress


def _is_conditioned_split_in_taxon(
    profiles: Mapping[str, Mapping[str, Counter[str]]],
    taxon_has_stress: bool,
    seg1: str,
    seg2: str,
    *,
    min_n: int = 2,
    p_thresh: float = 0.02,
    tvd_thresh: float = 0.50,
    allow_complete_comp: bool = True,
) -> bool:
    """Return True iff ``seg1`` and ``seg2`` are in conditioned complementary distribution."""
    e1 = profiles.get(seg1)
    e2 = profiles.get(seg2)
    if not e1 or not e2:
        return False
    n1 = sum(e1["right_coarse"].values())
    n2 = sum(e2["right_coarse"].values())
    if n1 < min_n or n2 < min_n:
        return False

    views: list[tuple[str, tuple[str, ...]]] = [
        ("right_coarse", ("C", "V", "#")),
        ("left_coarse", ("C", "V", "#")),
        ("right_front", ("V_front",)),
        ("left_front", ("V_front",)),
        ("right_low", ("V_low",)),
        ("left_low", ("V_low",)),
        ("intervocalic", ("V_V",)),
    ]
    if is_vowel_segment(seg1) and is_vowel_segment(seg2):
        views.extend(
            (
                ("initial_syllable", ("init",)),
                ("final_syllable", ("final",)),
                ("penultimate_syllable", ("penult",)),
            )
        )
        if taxon_has_stress:
            views.append(("stressed", ("stressed",)))

    for vname, cats in views:
        c1 = e1.get(vname)
        c2 = e2.get(vname)
        if not c1 or not c2:
            continue
        t1 = sum(c1.values())
        t2 = sum(c2.values())
        is_low_view = vname in {"right_low", "left_low"}
        req_min_n = max(min_n, 3) if is_low_view else min_n
        if t1 < req_min_n or t2 < req_min_n:
            continue
        for cat in cats:
            a_in = c1.get(cat, 0)
            b_in = c2.get(cat, 0)
            tvd = abs((a_in / float(t1)) - (b_in / float(t2)))
            if not is_low_view and allow_complete_comp and tvd >= 0.90 and min(t1, t2) >= 2:
                return True
            if tvd >= tvd_thresh:
                p_val = _fisher_exact_2x2(a_in, t1 - a_in, b_in, t2 - b_in)
                if p_val < (min(p_thresh, 0.02) if is_low_view else p_thresh):
                    return True
    return False


def _extract_medial_anaptyxis_vowels(
    self_w: Sequence[str], peer_w: Sequence[str]
) -> tuple[tuple[str, bool, bool], ...]:
    """Return ``(vowel, is_echo, has_adjacent_vowel)`` for each medial vowel breaking an intact ``peer_w`` cluster.

    Returns an empty tuple if ``self_w`` vs. ``peer_w`` does not show consonant-frame-preserving
    medial cluster breaking (rejecting equal/shorter forms, whole-word compounding, coda changes,
    and apocope-exposed pairs).
    """
    if len(self_w) <= len(peer_w) or not _are_comparable_length(self_w, peer_w):
        return ()
    cc_peer = sum(
        1
        for k in range(len(peer_w) - 1)
        if is_consonant_segment(peer_w[k]) and is_consonant_segment(peer_w[k + 1])
    )
    if cc_peer == 0:
        return ()
    cc_self = sum(
        1
        for k in range(len(self_w) - 1)
        if is_consonant_segment(self_w[k]) and is_consonant_segment(self_w[k + 1])
    )
    if cc_peer <= cc_self:
        return ()
    c_self_pos = [
        (idx, tok) for idx, tok in enumerate(self_w) if is_consonant_segment(tok)
    ]
    c_peer_pos = [
        (idx, tok) for idx, tok in enumerate(peer_w) if is_consonant_segment(tok)
    ]
    if len(c_self_pos) < 2 or len(c_self_pos) != len(c_peer_pos):
        return ()
    v_self = sum(1 for t in self_w if is_vowel_segment(t))
    v_peer = sum(1 for t in peer_w if is_vowel_segment(t))
    if v_self <= v_peer:
        return ()
    if _is_apocope_exposed_pair(peer_w, self_w):
        return ()
    c_self = tuple(tok for _, tok in c_self_pos)
    c_peer = tuple(tok for _, tok in c_peer_pos)
    if sequence_feature_ned(c_self, c_peer) > 0.25:
        return ()

    extracted: list[tuple[str, bool, bool]] = []
    for k in range(len(c_peer_pos) - 1):
        if c_peer_pos[k + 1][0] != c_peer_pos[k][0] + 1:
            continue
        i0 = c_self_pos[k][0]
        i1 = c_self_pos[k + 1][0]
        if i1 <= i0 + 1:
            continue
        mid_vowels = [
            self_w[p] for p in range(i0 + 1, i1) if is_vowel_segment(self_w[p])
        ]
        if not mid_vowels:
            continue
        prev_v = next(
            (self_w[p] for p in range(i0 - 1, -1, -1) if is_vowel_segment(self_w[p])),
            None,
        )
        next_v = next(
            (
                self_w[p]
                for p in range(i1 + 1, len(self_w))
                if is_vowel_segment(self_w[p])
            ),
            None,
        )
        has_adj = prev_v is not None or next_v is not None
        for v_tok in mid_vowels:
            is_echo = (prev_v is not None and v_tok == prev_v) or (
                next_v is not None and v_tok == next_v
            )
            extracted.append((v_tok, is_echo, has_adj))
    return tuple(extracted)


def _is_medial_anaptyxis_pair(self_w: Sequence[str], peer_w: Sequence[str]) -> bool:
    """True iff ``self_w`` inserted a medial vowel breaking a consonant cluster intact in ``peer_w``."""
    return bool(_extract_medial_anaptyxis_vowels(self_w, peer_w))


def _normalize_segment_token(tok: str | None) -> str | None:
    """Return stress-stripped non-boundary, non-tone segment token, or ``None``."""
    if tok is None or tok in MORPHOLOGICAL_BOUNDARY_TOKENS or is_tone_token(tok):
        return None
    cleaned = strip_stress_marks(tok)
    if (
        not cleaned
        or cleaned in MORPHOLOGICAL_BOUNDARY_TOKENS
        or is_tone_token(cleaned)
    ):
        return None
    return cleaned


def _clean_non_tone(segments: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    for tok in segments:
        cleaned = _normalize_segment_token(tok)
        if cleaned is not None:
            out.append(cleaned)
    return tuple(out)


def _prev_vowel_before_penult(word: Sequence[str]) -> str | None:
    """Return nearest vowel preceding the penultimate consonant of a ``...C V#`` word."""
    for idx in range(len(word) - 3, -1, -1):
        if is_vowel_segment(word[idx]):
            return word[idx]
    return None


def _is_predictable_paragoge_peer(cleaned_forms: Sequence[tuple[str, ...]]) -> bool:
    """Return True iff ``cleaned_forms`` exhibits uniform or echo-vowel paragoge word-finally."""
    n_nonempty = 0
    final_v_counts: Counter[str] = Counter()
    echo_hits = 0
    echo_eligible = 0
    for w in cleaned_forms:
        if not w:
            continue
        n_nonempty += 1
        if not is_vowel_segment(w[-1]):
            continue
        final_v_counts[w[-1]] += 1
        if len(w) >= 3 and is_consonant_segment(w[-2]):
            pv = _prev_vowel_before_penult(w)
            if pv is not None:
                echo_eligible += 1
                if pv == w[-1]:
                    echo_hits += 1
    n_vf = sum(final_v_counts.values())
    if n_nonempty == 0 or (n_vf / float(n_nonempty)) < 0.70:
        return False
    if n_vf >= 4 and (max(final_v_counts.values()) / float(n_vf)) >= 0.80:
        return True
    if echo_eligible >= 4 and (echo_hits / float(echo_eligible)) >= 0.78:
        return True
    return False


def _edge_aware_dist(a: Sequence[str], b: Sequence[str]) -> float:
    """Minimum feature NED allowing a single word-final segment drop on either form."""
    d = sequence_feature_ned(a, b)
    if len(b) >= 2:
        d = min(d, sequence_feature_ned(a, b[:-1]))
    if len(a) >= 2:
        d = min(d, sequence_feature_ned(a[:-1], b))
    return d


def _are_comparable_length(a: Sequence[str], b: Sequence[str]) -> bool:
    """Reject whole-word compounding length asymmetries (``len_peer >= 2 * len_self + 2``)."""
    return len(b) < (2 * len(a) + 2) and len(a) < (2 * len(b) + 2)


def _is_cv_suffix_pair(self_w: Sequence[str], peer_w: Sequence[str]) -> bool:
    """True iff ``peer_w`` carries a ``>= 2``-segment trailing suffix (e.g. ``-ku``, ``-ka``) on an intact ``self_w``."""
    return (
        len(self_w) >= 2
        and len(peer_w) >= len(self_w) + 2
        and sequence_feature_ned(self_w, peer_w[: len(self_w)]) <= 0.15
    )


def _is_apocope_exposed_pair(self_w: Sequence[str], peer_w: Sequence[str]) -> bool:
    """True iff ``self_w`` ends in ``...C#`` exposed by losing a trailing vowel present in ``peer_w`` ``...C' V#``."""
    if len(self_w) < 2 or len(peer_w) < 2 or not _are_comparable_length(self_w, peer_w):
        return False
    if not (
        is_consonant_segment(self_w[-1])
        and is_vowel_segment(peer_w[-1])
        and is_consonant_segment(peer_w[-2])
    ):
        return False
    # Reject -CV suffixes on peer (e.g. baxʷejad vs baxʷejadku, jet vs jetku) where
    # peer has >= 2 extra trailing segments after an intact copy of self_w.
    if _is_cv_suffix_pair(self_w, peer_w):
        return False
    d_edge = feature_distance(self_w[-1], peer_w[-2])
    if d_edge > 0.30:
        return False
    peer_trim = peer_w[:-1]
    ned_trim = sequence_feature_ned(self_w, peer_trim)
    ned_full = sequence_feature_ned(self_w, peer_w)
    ned_coda_drop = sequence_feature_ned(self_w[:-1], peer_w)
    if not (ned_trim < ned_full and ned_trim < ned_coda_drop and ned_trim <= 0.25):
        return False
    # Require pre-edge consonant-skeleton agreement so unrelated lexical replacements
    # (e.g. ʔuːkub/bawelu, konet/liceʃi, lutes/sojuka) never false-match via vowel similarity,
    # while genuine cognates with regular consonant shifts (e.g. mauːn/fauna, tʃunun/tʃornuna) pass.
    if len(peer_w) >= 3:
        c_self = tuple(s for s in self_w[:-1] if is_consonant_segment(s))
        c_peer = tuple(s for s in peer_w[:-2] if is_consonant_segment(s))
        if c_self and c_peer:
            c_ned = sequence_feature_ned(c_self, c_peer)
            if c_ned > 0.35:
                return False
            min_cd = min(feature_distance(s1, s2) for s1 in c_self for s2 in c_peer)
            if ned_trim <= 0.18:
                return min_cd <= 0.25 or d_edge <= 0.12
            return min_cd <= 0.05 or d_edge <= 0.12
        return (
            sequence_feature_ned(self_w[:-1], peer_w[:-2]) <= 0.35
            or (d_edge <= 0.12 and ned_trim <= 0.18)
        )
    return d_edge <= 0.15


def _is_coda_loss_pair(self_w: Sequence[str], peer_w: Sequence[str]) -> bool:
    """True iff ``peer_w`` ends in ``...V C#`` while ``self_w`` lost or glottalized that final consonant."""
    if len(self_w) < 1 or len(peer_w) < 2 or not _are_comparable_length(self_w, peer_w):
        return False
    if not (is_consonant_segment(peer_w[-1]) and is_vowel_segment(peer_w[-2])):
        return False
    # Case 1: Glottal coda neutralization (e.g. Burmish -p/-t/-k > -ʔ / -h).
    if (
        len(self_w) >= 2
        and self_w[-1] in {"ʔ", "h"}
        and peer_w[-1] not in {"ʔ", "h", "ɦ"}
        and sequence_feature_ned(self_w[:-1], peer_w[:-1]) <= 0.30
    ):
        return True
    # Case 2: Coda deletion (...V C# > ...V'#), robust to added prefixes/suffixes/diphthongs.
    if not is_vowel_segment(self_w[-1]):
        return False
    # Exclude open-syllable retention / paragoge where peer's final C is still present as self[-2]
    # (using the exact symmetric apocope test so prefixed coda-loss like a-ta vs tal is NOT excluded).
    if _is_apocope_exposed_pair(peer_w, self_w):
        return False
    peer_stem = peer_w[:-1]
    ned_stem = sequence_feature_ned(self_w, peer_stem)
    ned_full = sequence_feature_ned(self_w, peer_w)
    if ned_stem <= 0.36 and ned_stem < ned_full:
        return True
    # Handle added vocalic prefix (e.g. a-pu vs puk) or vocalic suffix (e.g. pu-a vs puk),
    # while ensuring peer_w itself is NOT still intact inside self_w (e.g. compound puk-talo).
    if len(peer_stem) < len(self_w) <= len(peer_w) + 1:
        pw_len = len(peer_w)
        peer_intact = any(
            sequence_feature_ned(self_w[start : start + pw_len], peer_w) <= 0.22
            for start in range(0, len(self_w) - pw_len + 1)
        )
        if not peer_intact:
            stem_len = len(peer_stem)
            win_ned = min(
                sequence_feature_ned(self_w[-stem_len:], peer_stem),
                sequence_feature_ned(self_w[:stem_len], peer_stem),
            )
            if win_ned <= 0.22:
                return True
    return False


def _match_form_pairs_blind(
    forms_a: Sequence[tuple[str, ...]],
    forms_b: Sequence[tuple[str, ...]],
) -> list[tuple[int, tuple[str, ...], tuple[str, ...]]]:
    """Pair concept-matched forms between two taxa when explicit concept IDs are unavailable."""
    na = len(forms_a)
    nb = len(forms_b)
    if na == 0 or nb == 0:
        return []

    # Fast path: equal-length parallel concept lists (standard across internal callers & tests).
    if na == nb:
        if na <= 4:
            return [(i, forms_a[i], forms_b[i]) for i in range(na)]
        plausible = sum(
            1
            for i in range(na)
            if _are_comparable_length(forms_a[i], forms_b[i])
            and _edge_aware_dist(forms_a[i], forms_b[i]) <= 0.45
        )
        if (plausible / float(na)) >= 0.25:
            return [(i, forms_a[i], forms_b[i]) for i in range(na)]

    # Fallback: deterministic 1-to-1 greedy stem matching for unequal lengths / shuffled inputs.
    candidates: list[tuple[float, float, int, int]] = []
    use_window = na > 120 or nb > 120
    for i, wa in enumerate(forms_a):
        if use_window:
            center = int(round((i * nb) / float(max(1, na))))
            j_lo = max(0, center - 25)
            j_hi = min(nb, center + 26)
            j_iter = range(j_lo, j_hi)
        else:
            j_iter = range(nb)
        for j in j_iter:
            wb = forms_b[j]
            if not _are_comparable_length(wa, wb):
                continue
            if not any(feature_distance(s1, s2) <= 0.14 for s1 in wa for s2 in wb):
                continue
            d = _edge_aware_dist(wa, wb)
            if d <= 0.36:
                pos_diff = abs((i / float(na)) - (j / float(nb)))
                candidates.append((d, pos_diff, i, j))
    candidates.sort()
    used_a: set[int] = set()
    used_b: set[int] = set()
    matched: list[tuple[int, tuple[str, ...], tuple[str, ...]]] = []
    for _d, _pos, i, j in candidates:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matched.append((i, forms_a[i], forms_b[j]))
    matched.sort(key=lambda item: item[0])
    return matched


def compute_child_conservatism_reports(
    forms_by_taxon: Mapping[str, Sequence[Sequence[str]]],
    *,
    correspondence_tuples: Sequence[tuple[str | None, ...]] = (),
    taxon_order: Sequence[str] | None = None,
    concept_forms_by_taxon: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
) -> tuple[ChildConservatismReport, ...]:
    """Compute blind ``ChildConservatismReport``s across children of a node.

    Parameters
    ----------
    forms_by_taxon:
        Mapping ``taxon_id -> sequence of segment tuples``.
    correspondence_tuples:
        Optional aligned correspondence column tuples ordered by ``taxon_order``
        used to measure ``correspondence_collapse_ratio`` (how many distinct
        sister contrasts merge to the same reflex in each child).
    concept_forms_by_taxon:
        Optional explicit ``taxon_id -> {concept_id: segments}`` mapping for
        exact concept-aligned word-final apocope vs. coda-loss diagnostics.
    """
    ordered_taxa = tuple(taxon_order) if taxon_order is not None else tuple(sorted(forms_by_taxon))
    if not ordered_taxa:
        return ()

    # Measure raw metrics per taxon.
    seg_counts_by_taxon: dict[str, Counter[str]] = {}
    coda_counts_by_taxon: dict[str, Counter[str]] = {}
    coda_rate_by_taxon: dict[str, float] = {}
    mean_len_by_taxon: dict[str, float] = {}
    mean_v_by_taxon: dict[str, float] = {}
    mean_c_by_taxon: dict[str, float] = {}
    form_count_by_taxon: dict[str, int] = {}
    cleaned_forms_by_taxon: dict[str, list[tuple[str, ...]]] = {}

    for tid in ordered_taxa:
        forms = forms_by_taxon.get(tid, ())
        seg_counts: Counter[str] = Counter()
        coda_counts: Counter[str] = Counter()
        lengths: list[int] = []
        v_counts: list[int] = []
        c_counts: list[int] = []
        cleaned_list: list[tuple[str, ...]] = []
        coda_hits = 0
        for raw_form in forms:
            non_tone = _clean_non_tone(raw_form)
            if not non_tone:
                continue
            cleaned_list.append(non_tone)
            lengths.append(len(non_tone))
            v_counts.append(sum(1 for t in non_tone if is_vowel_segment(t)))
            c_counts.append(sum(1 for t in non_tone if is_consonant_segment(t)))
            seg_counts.update(non_tone)
            # Word-final consonant is a direct blind proxy for surface codas.
            if is_consonant_segment(non_tone[-1]):
                coda_counts[non_tone[-1]] += 1
                coda_hits += 1
        n_valid = len(lengths)
        cleaned_forms_by_taxon[tid] = cleaned_list
        seg_counts_by_taxon[tid] = seg_counts
        coda_counts_by_taxon[tid] = coda_counts
        coda_rate_by_taxon[tid] = (coda_hits / float(n_valid)) if n_valid else 0.0
        mean_len_by_taxon[tid] = (sum(lengths) / float(n_valid)) if n_valid else 0.0
        mean_v_by_taxon[tid] = (sum(v_counts) / float(n_valid)) if n_valid else 0.0
        mean_c_by_taxon[tid] = (sum(c_counts) / float(n_valid)) if n_valid else 0.0
        form_count_by_taxon[tid] = len(forms)

    # Measure direct word-final correspondence asymmetries across comparable shared concepts:
    # - final_apocope_exposure_rate: self ends in ...C# while >= 1 non-paragogic peer ends in
    #   matching ...C' V# (proving final C was exposed by apocope rather than CVV>CV monophthongization
    #   or medial syncope).
    # - final_coda_loss_rate: >= 1 peer ends in ...V C# while self ends in ...V'# or glottal ...ʔ#/h#
    #   without matching final consonant (even if self added a vocalic prefix or suffix!).
    paragogic_peer: dict[str, bool] = {
        tid: _is_predictable_paragoge_peer(cleaned_forms_by_taxon[tid])
        for tid in ordered_taxa
    }
    shared_slots_by_taxon: dict[str, set[object]] = {tid: set() for tid in ordered_taxa}
    cog_slots_by_taxon: dict[str, set[object]] = {tid: set() for tid in ordered_taxa}
    apoc_slots_by_taxon: dict[str, set[object]] = {tid: set() for tid in ordered_taxa}
    coda_loss_slots_by_taxon: dict[str, set[object]] = {tid: set() for tid in ordered_taxa}
    anaptyxis_slots_by_taxon: dict[str, set[object]] = {tid: set() for tid in ordered_taxa}
    anaptyxis_peers_by_taxon: dict[str, set[str]] = {tid: set() for tid in ordered_taxa}
    pair_apoc_rate: dict[tuple[str, str], float] = {}
    pair_coda_loss_rate: dict[tuple[str, str], float] = {}
    pair_cond_apoc_rate: dict[tuple[str, str], float] = {}
    pair_n_apoc: dict[tuple[str, str], int] = {}
    pair_n_cog: dict[tuple[str, str], int] = {}
    pair_non_apoc_codas: dict[tuple[str, str], Counter[str]] = {}

    if len(ordered_taxa) >= 2:
        cleaned_by_concept: dict[str, dict[str, tuple[str, ...]]] | None = None
        if concept_forms_by_taxon is not None:
            cleaned_by_concept = {
                tid: {
                    cid: cleaned
                    for cid, raw in concept_forms_by_taxon.get(tid, {}).items()
                    if (cleaned := _clean_non_tone(raw))
                }
                for tid in ordered_taxa
            }
        for tid in ordered_taxa:
            for peer in ordered_taxa:
                if peer == tid:
                    continue
                if cleaned_by_concept is not None:
                    common_cids = sorted(
                        set(cleaned_by_concept[tid]) & set(cleaned_by_concept[peer])
                    )
                    pairs: list[tuple[object, tuple[str, ...], tuple[str, ...]]] = [
                        (cid, cleaned_by_concept[tid][cid], cleaned_by_concept[peer][cid])
                        for cid in common_cids
                    ]
                else:
                    pairs = [
                        (idx, wa, wb)
                        for idx, wa, wb in _match_form_pairs_blind(
                            cleaned_forms_by_taxon[tid], cleaned_forms_by_taxon[peer]
                        )
                    ]
                n_comp = 0
                n_cog = 0
                n_apoc = 0
                n_closs = 0
                n_pvf_cog = 0
                non_apoc_codas: Counter[str] = Counter()
                peer_is_paragogic = paragogic_peer.get(peer, False)
                pair_anap_slots: set[object] = set()
                pair_anap_v_counts: Counter[str] = Counter()
                pair_anap_echo_hits = 0
                pair_anap_echo_elig = 0
                for slot_key, wa, wb in pairs:
                    if not _are_comparable_length(wa, wb):
                        continue
                    n_comp += 1
                    shared_slots_by_taxon[tid].add(slot_key)
                    is_apoc = (not peer_is_paragogic) and _is_apocope_exposed_pair(wa, wb)
                    is_closs = _is_coda_loss_pair(wa, wb)
                    is_cog = is_apoc or is_closs or (_edge_aware_dist(wa, wb) <= 0.25)
                    if is_cog:
                        n_cog += 1
                        cog_slots_by_taxon[tid].add(slot_key)
                        if (
                            not peer_is_paragogic
                            and is_vowel_segment(wb[-1])
                            and not _is_cv_suffix_pair(wa, wb)
                        ):
                            c_wa = tuple(s for s in wa if is_consonant_segment(s))
                            c_wb = tuple(s for s in wb if is_consonant_segment(s))
                            if (
                                is_apoc
                                or is_closs
                                or len(c_wa) < 2
                                or len(c_wb) < 2
                                or sequence_feature_ned(c_wa, c_wb) <= 0.35
                            ):
                                n_pvf_cog += 1
                        if not is_apoc and is_consonant_segment(wa[-1]):
                            non_apoc_codas[wa[-1]] += 1
                    if is_apoc:
                        n_apoc += 1
                        apoc_slots_by_taxon[tid].add(slot_key)
                    if is_closs:
                        n_closs += 1
                        coda_loss_slots_by_taxon[tid].add(slot_key)
                    ins_vowels = _extract_medial_anaptyxis_vowels(wa, wb)
                    if ins_vowels:
                        pair_anap_slots.add(slot_key)
                        for v_tok, is_echo, has_adj in ins_vowels:
                            pair_anap_v_counts[v_tok] += 1
                            if has_adj:
                                pair_anap_echo_elig += 1
                                if is_echo:
                                    pair_anap_echo_hits += 1
                denom = n_cog if n_cog >= min(n_comp, 4) else n_comp
                pair_apoc_rate[(tid, peer)] = (n_apoc / float(denom)) if denom > 0 else 0.0
                pair_coda_loss_rate[(tid, peer)] = (n_closs / float(denom)) if denom > 0 else 0.0
                pair_cond_apoc_rate[(tid, peer)] = (
                    (n_apoc / float(n_pvf_cog))
                    if (n_pvf_cog >= 6 and n_apoc >= 3)
                    else 0.0
                )
                pair_n_apoc[(tid, peer)] = n_apoc
                pair_n_cog[(tid, peer)] = n_cog
                pair_non_apoc_codas[(tid, peer)] = non_apoc_codas
                # Mirror _is_predictable_paragoge_peer: only treat medial cluster-breaking
                # against ``peer`` as epenthetic anaptyxis when the inserted medial vowels
                # show predictable quality (>= 70% single epenthetic vowel or >= 70% adjacent
                # echo vowel across >= 2 instances), never when high-entropy contrastive proto-
                # vowels are retained against a syncopating peer.
                n_ins_v = sum(pair_anap_v_counts.values())
                if n_ins_v >= 2 and (
                    (max(pair_anap_v_counts.values()) / float(n_ins_v)) >= 0.70
                    or (
                        pair_anap_echo_elig >= 2
                        and (pair_anap_echo_hits / float(pair_anap_echo_elig)) >= 0.70
                    )
                ):
                    anaptyxis_slots_by_taxon[tid].update(pair_anap_slots)
                    anaptyxis_peers_by_taxon[tid].add(peer)

    # Build per-taxon segment environment profiles (preserving raw stress before normalization)
    # for conditioned-split detection in both the lone-preserver collapse guard and secondary-split
    # entropy folding.
    env_profiles_by_taxon: dict[str, dict[str, dict[str, Counter[str]]]] = {}
    taxon_has_stress_map: dict[str, bool] = {}
    tonal_stats_by_taxon: dict[str, dict[str, Any]] = {}
    for tid in ordered_taxa:
        raw_t_forms = forms_by_taxon.get(tid, ())
        prof, has_str = _build_taxon_segment_env_profiles(raw_t_forms)
        env_profiles_by_taxon[tid] = prof
        taxon_has_stress_map[tid] = has_str
        tonal_stats_by_taxon[tid] = _compute_taxon_tonal_stats(raw_t_forms)

    # Compute scale-invariant pairwise recurrent collapse ratio with Opus lone-preserver
    # asymmetry guard:
    # - med_collapse_i = median_{j != i} pair_collapse(i | j) (immune to combinatorial K-way blowup)
    # - minority_uncond_collapse_i = max_{j != i} uncond_collapse(i | j), counting ONLY strictly
    #   asymmetric recurrent 2-to-1 collapses (v_j1, v_j2) -> v_i whose reflexes in j are NOT in
    #   conditioned complementary distribution (so a lone archaic preserver ranks #1 against 9
    #   merged sisters, while a lone conditioned splitter does NOT penalize conservative sisters).
    collapse_ratio_by_taxon: dict[str, float] = {tid: 0.0 for tid in ordered_taxa}
    split_candidates_by_taxon: dict[str, dict[str, set[str]]] = {
        tid: defaultdict(set) for tid in ordered_taxa
    }
    if correspondence_tuples and len(ordered_taxa) >= 2:
        normalized_tuples = [
            tuple(_normalize_segment_token(cell) for cell in tup)
            for tup in correspondence_tuples
        ]
        n_taxa = len(ordered_taxa)
        pair_counts_all: dict[tuple[int, int], Counter[tuple[str, str]]] = {}
        for i in range(n_taxa):
            for j in range(n_taxa):
                if i == j:
                    continue
                pc: Counter[tuple[str, str]] = Counter()
                for tup in normalized_tuples:
                    if i < len(tup) and j < len(tup):
                        vi, vj = tup[i], tup[j]
                        if vi is not None and vj is not None:
                            pc[(vi, vj)] += 1
                pair_counts_all[(i, j)] = pc

        for i, tid in enumerate(ordered_taxa):
            pair_scores: list[float] = []
            uncond_scores: list[float] = []
            for j, peer in enumerate(ordered_taxa):
                if i == j:
                    continue
                pc = pair_counts_all[(i, j)]
                if not pc:
                    continue
                total_occ = sum(pc.values())
                n_repeat = sum(1 for c in pc.values() if c >= 2)
                min_sup = 2 if (total_occ >= 30 and n_repeat >= 5) else 1
                rec_pairs = [(vi, vj) for (vi, vj), cnt in pc.items() if cnt >= min_sup]
                if not rec_pairs:
                    pair_scores.append(0.0)
                    uncond_scores.append(0.0)
                    continue

                by_vi: dict[str, set[str]] = defaultdict(set)
                by_vj: dict[str, set[str]] = defaultdict(set)
                for vi, vj in rec_pairs:
                    by_vi[vi].add(vj)
                    by_vj[vj].add(vi)

                total_distinct = sum(len(vjs) for vjs in by_vi.values())
                collapsed_all = sum(max(0, len(vjs) - 1) for vjs in by_vi.values())
                pair_scores.append(
                    min(1.0, collapsed_all / float(max(1, total_distinct)))
                )

                # Track correspondence-linked candidate splits inside peer (j) for entropy folding
                for vjs in by_vi.values():
                    if len(vjs) >= 2:
                        sorted_vjs = sorted(vjs)
                        for a_idx in range(len(sorted_vjs)):
                            for b_idx in range(a_idx + 1, len(sorted_vjs)):
                                va, vb = sorted_vjs[a_idx], sorted_vjs[b_idx]
                                split_candidates_by_taxon[peer][va].add(vb)
                                split_candidates_by_taxon[peer][vb].add(va)

                # Lone-preserver guard: strictly asymmetric unconditioned collapses in (i | j)
                uncond_collapsed = 0
                peer_prof = env_profiles_by_taxon[peer]
                peer_has_stress = taxon_has_stress_map[peer]
                for vi, vjs in by_vi.items():
                    if len(vjs) < 2:
                        continue
                    asym_vjs = sorted(
                        (vj for vj in vjs if len(by_vj[vj]) == 1),
                        key=lambda vj: (-pc[(vi, vj)], vj),
                    )
                    if len(asym_vjs) < 2:
                        continue
                    kept_uncond: list[str] = []
                    for vj in asym_vjs:
                        # Exclude reflexes in conditioned complementary distribution in peer
                        if all(
                            not _is_conditioned_split_in_taxon(
                                peer_prof, peer_has_stress, vj, kv
                            )
                            for kv in kept_uncond
                        ):
                            kept_uncond.append(vj)
                    uncond_collapsed += max(0, len(kept_uncond) - 1)
                uncond_scores.append(
                    min(1.0, uncond_collapsed / float(max(1, total_distinct)))
                )

            med_collapse = statistics.median(pair_scores) if pair_scores else 0.0
            minority_uncond = max(uncond_scores, default=0.0)
            collapse_ratio_by_taxon[tid] = max(med_collapse, minority_uncond)

    # Compute raw reported phoneme entropy (exact stress-stripped Shannon entropy) AND
    # internal effective entropy with conditioned secondary splits (e.g. stressed V > Vː,
    # push-chain a > æː, velar palatalization k > kʲ) folded into their primary base.
    phoneme_ent_by_taxon = {tid: _shannon_entropy(seg_counts_by_taxon[tid]) for tid in ordered_taxa}
    eff_phoneme_ent_by_taxon: dict[str, float] = {}
    folded_splits_by_taxon: dict[str, int] = {tid: 0 for tid in ordered_taxa}
    seg_taxa_presence: dict[str, set[str]] = defaultdict(set)
    for tid in ordered_taxa:
        for seg in seg_counts_by_taxon[tid]:
            seg_taxa_presence[seg].add(tid)

    def _is_view_enriched(
        e1: Mapping[str, Counter[str]] | None,
        e2: Mapping[str, Counter[str]] | None,
        views: Sequence[tuple[str, str]],
        *,
        is_singleton: bool,
        allow_complete_small_n2: bool = False,
    ) -> bool:
        if not e1 or not e2:
            return False
        for vn, cat in views:
            c1 = e1.get(vn)
            c2 = e2.get(vn)
            if not c1 or not c2:
                continue
            t1 = sum(c1.values())
            t2 = sum(c2.values())
            a_in = c1.get(cat, 0)
            b_in = c2.get(cat, 0)
            if t1 < 2 or t2 < 1:
                continue
            enrichment = (b_in / float(t2)) - (a_in / float(t1))
            if enrichment <= 0.0:
                continue
            if allow_complete_small_n2 and t1 >= 3 and t2 >= 2 and b_in == t2:
                if _fisher_exact_2x2(a_in, t1 - a_in, b_in, t2 - b_in) < 0.02:
                    return True
            if is_singleton:
                if t2 >= 2 and enrichment >= 0.90:
                    return True
                if t2 >= 2 and enrichment >= 0.50:
                    if _fisher_exact_2x2(a_in, t1 - a_in, b_in, t2 - b_in) < 0.02:
                        return True
            else:
                if t1 >= 3 and t2 >= 3 and enrichment >= 0.65:
                    if _fisher_exact_2x2(a_in, t1 - a_in, b_in, t2 - b_in) < 0.005:
                        return True
        return False

    def _merge_env_profiles(
        dst_prof: dict[str, Counter[str]], src_prof: Mapping[str, Counter[str]]
    ) -> None:
        for vn, cnt in src_prof.items():
            dst_prof.setdefault(vn, Counter()).update(cnt)

    for tid in ordered_taxa:
        raw_counts = seg_counts_by_taxon[tid]
        eff_counts: Counter[str] = Counter(raw_counts)
        if len(ordered_taxa) >= 2 and raw_counts:
            # Copy per-taxon profile map locally so chained folds (e.g. ỹ -> y -> u,
            # ø̃ -> ø -> o) accumulate merged environment counts cleanly.
            t_prof: dict[str, dict[str, Counter[str]]] = {
                s: {vn: Counter(cnt) for vn, cnt in vmap.items()}
                for s, vmap in env_profiles_by_taxon[tid].items()
            }
            t_has_stress = taxon_has_stress_map[tid]

            # Pass 1: NFD combining-tilde vowel nasalization adjacent to $NASAL
            # (runs BEFORE front-rounded harmony so ỹ -> y -> u and ø̃ -> ø -> o chain cleanly).
            # Unconditioned VN > Ṽ coda-loss nasal vowels have ~0 adjacent-nasal enrichment and won't fold.
            for seg in sorted(list(eff_counts), key=lambda s: (eff_counts[s], s)):
                if seg not in eff_counts or eff_counts[seg] <= 0:
                    continue
                if not is_vowel_segment(seg):
                    continue
                oral_base = _strip_combining_nasal_tilde(seg)
                if oral_base is None or oral_base not in eff_counts:
                    continue
                is_singleton = len(seg_taxa_presence[seg]) == 1
                e_base = t_prof.get(oral_base)
                e_seg = t_prof.get(seg)
                nasal_views = (("left_nasal", "N"), ("right_nasal", "N"))
                is_cond = _is_view_enriched(
                    e_base,
                    e_seg,
                    nasal_views,
                    is_singleton=is_singleton,
                    allow_complete_small_n2=True,
                )
                # Also fold singleton 1-token nasalized vowel (e.g. ũ=1 in L05) strictly when
                # 100% adjacent to $NASAL and the oral base occurs outside nasal context.
                if not is_cond and is_singleton and e_base and e_seg:
                    for vn, cat in nasal_views:
                        c1 = e_base.get(vn)
                        c2 = e_seg.get(vn)
                        if c1 and c2:
                            t1 = sum(c1.values())
                            t2 = sum(c2.values())
                            if t2 == 1 and c2.get(cat, 0) == 1 and t1 >= 4 and (c1.get(cat, 0) / float(t1)) <= 0.35:
                                is_cond = True
                                break
                if is_cond:
                    eff_counts[oral_base] += eff_counts.pop(seg)
                    if oral_base in t_prof and seg in t_prof:
                        _merge_env_profiles(t_prof[oral_base], t_prof[seg])
                    folded_splits_by_taxon[tid] += 1

            # Pass 2: Front-rounded vowel harmony (y, ø, œ, ʏ, ɶ -> back-rounded or front-unrounded base)
            # triggered by adjacent front vowel/palatal OR adjacent round vowel/labial glide.
            for seg in sorted(list(eff_counts), key=lambda s: (eff_counts[s], s)):
                if seg not in eff_counts or eff_counts[seg] <= 0:
                    continue
                plain_v = seg.replace("ː", "")
                if plain_v not in _FRONT_ROUNDED_HARMONY_BASES:
                    continue
                is_singleton = len(seg_taxa_presence[seg]) == 1
                cand_bases: list[str] = []
                # Prefer stripping ː first if the short front-rounded vowel exists
                if "ː" in seg and plain_v in eff_counts:
                    cand_bases.append(plain_v)
                for b in _FRONT_ROUNDED_HARMONY_BASES[plain_v]:
                    b_cand = f"{b}ː" if ("ː" in seg and f"{b}ː" in eff_counts) else b
                    if b_cand in eff_counts and b_cand != seg and b_cand not in cand_bases:
                        cand_bases.append(b_cand)
                harmony_views = (
                    ("adj_vowel_front", "adj_front"),
                    ("adj_vowel_round", "adj_round"),
                )
                for base in cand_bases:
                    is_cond = _is_view_enriched(
                        t_prof.get(base),
                        t_prof.get(seg),
                        harmony_views,
                        is_singleton=is_singleton,
                        allow_complete_small_n2=True,
                    )
                    if is_cond:
                        eff_counts[base] += eff_counts.pop(seg)
                        if base in t_prof and seg in t_prof:
                            _merge_env_profiles(t_prof[base], t_prof[seg])
                        folded_splits_by_taxon[tid] += 1
                        break

            # Pass 3: Secondary length (ː), palatalization (ʲ), and unitary palatal stops (c->k, ɟ->g).
            for seg in sorted(list(eff_counts), key=lambda s: (eff_counts[s], s)):
                if seg not in eff_counts or eff_counts[seg] <= 0:
                    continue
                is_length = "ː" in seg
                is_pal_diac = "ʲ" in seg
                unitary_base = _UNITARY_PALATAL_STOP_BASES.get(seg)
                if not (is_length or is_pal_diac or unitary_base is not None):
                    continue
                is_singleton = len(seg_taxa_presence[seg]) == 1
                candidate_bases: list[str] = []
                if is_length or is_pal_diac:
                    stripped_sec = seg.replace("ː", "").replace("ʲ", "")
                    if stripped_sec != seg and stripped_sec in eff_counts:
                        candidate_bases.append(stripped_sec)
                    if is_singleton:
                        for partner in sorted(
                            split_candidates_by_taxon[tid].get(seg, ()),
                            key=lambda p: (-raw_counts.get(p, 0), p),
                        ):
                            if (
                                partner in eff_counts
                                and partner != seg
                                and partner not in candidate_bases
                                and is_vowel_segment(partner) == is_vowel_segment(seg)
                            ):
                                candidate_bases.append(partner)
                elif unitary_base is not None and unitary_base in eff_counts:
                    candidate_bases.append(unitary_base)

                for base in candidate_bases:
                    if unitary_base is not None and not is_length and not is_pal_diac:
                        # Unitary palatal stops c->k, ɟ->g fold ONLY on front-vowel enrichment.
                        is_cond = _is_view_enriched(
                            t_prof.get(base),
                            t_prof.get(seg),
                            (("right_front", "V_front"), ("left_front", "V_front")),
                            is_singleton=is_singleton,
                            allow_complete_small_n2=True,
                        )
                    elif is_singleton:
                        is_cond = _is_conditioned_split_in_taxon(
                            t_prof,
                            t_has_stress,
                            base,
                            seg,
                            min_n=2,
                            p_thresh=0.02,
                            tvd_thresh=0.50,
                            allow_complete_comp=True,
                        )
                    else:
                        # Non-singleton ː/ʲ: check front-vowel conditioning (allowing t2 >= 2
                        # when 100% conditioned for ʲ) plus stress/initial/penultimate/final/#
                        # conditioning for vocalic length ː.
                        check_views: list[tuple[str, str]] = [
                            ("right_front", "V_front"),
                            ("left_front", "V_front"),
                        ]
                        if is_vowel_segment(base) and is_vowel_segment(seg):
                            check_views.extend(
                                [
                                    ("initial_syllable", "init"),
                                    ("penultimate_syllable", "penult"),
                                    ("final_syllable", "final"),
                                    ("right_coarse", "#"),
                                ]
                            )
                            if t_has_stress:
                                check_views.append(("stressed", "stressed"))
                        is_cond = _is_view_enriched(
                            t_prof.get(base),
                            t_prof.get(seg),
                            check_views,
                            is_singleton=False,
                            allow_complete_small_n2=is_pal_diac,
                        )
                    if is_cond:
                        eff_counts[base] += eff_counts.pop(seg)
                        if base in t_prof and seg in t_prof:
                            _merge_env_profiles(t_prof[base], t_prof[seg])
                        folded_splits_by_taxon[tid] += 1
                        break
        eff_phoneme_ent_by_taxon[tid] = _shannon_entropy(eff_counts)

    coda_ent_by_taxon = {tid: _shannon_entropy(coda_counts_by_taxon[tid]) for tid in ordered_taxa}
    coda_types_by_taxon = {tid: len(coda_counts_by_taxon[tid]) for tid in ordered_taxa}
    rec_coda_types_by_taxon: dict[str, int] = {}
    for tid in ordered_taxa:
        total_codas_t = sum(coda_counts_by_taxon[tid].values())
        min_rec_coda = max(2, 0.05 * total_codas_t)
        rec_coda_types_by_taxon[tid] = sum(
            1 for cnt in coda_counts_by_taxon[tid].values() if cnt >= min_rec_coda
        )

    max_eff_phoneme_ent = max(eff_phoneme_ent_by_taxon.values(), default=0.0)
    max_mean_len = max(mean_len_by_taxon.values(), default=0.0)
    med_len = statistics.median(mean_len_by_taxon.values()) if ordered_taxa else 0.0
    med_c = statistics.median(mean_c_by_taxon.values()) if ordered_taxa else 0.0
    med_v = statistics.median(mean_v_by_taxon.values()) if ordered_taxa else 0.0
    ref_len = med_len if len(ordered_taxa) >= 3 else max_mean_len

    # Precompute taxon-level apocope / coda-loss rates so is_true_coda_erosion can reject
    # any peer whose surface codas were exposed by final-vowel apocope globally (even when
    # comparing against an equal-length syncopated sister where pairwise apocope is 0.0).
    final_apocope_rate_by_taxon: dict[str, float] = {}
    final_cond_apocope_rate_by_taxon: dict[str, float] = {}
    final_coda_loss_by_taxon: dict[str, float] = {}
    non_apoc_coda_ent_by_taxon: dict[str, float | None] = {}
    for tid in ordered_taxa:
        n_shared_tid = len(shared_slots_by_taxon[tid])
        n_cog_tid = len(cog_slots_by_taxon[tid])
        union_denom = n_cog_tid if n_cog_tid >= min(n_shared_tid, 4) else n_shared_tid
        union_apoc = (
            (len(apoc_slots_by_taxon[tid]) / float(union_denom))
            if union_denom > 0
            else 0.0
        )
        max_peer_apoc = max(
            (
                pair_apoc_rate[(tid, p)]
                for p in ordered_taxa
                if p != tid
                and (pair_n_apoc.get((tid, p), 0) >= 3 or pair_n_cog.get((tid, p), 0) < 8)
            ),
            default=0.0,
        )
        final_apocope_rate_by_taxon[tid] = max(union_apoc, max_peer_apoc)
        final_cond_apocope_rate_by_taxon[tid] = max(
            (pair_cond_apoc_rate.get((tid, p), 0.0) for p in ordered_taxa if p != tid),
            default=0.0,
        )
        final_coda_loss_by_taxon[tid] = (
            (len(coda_loss_slots_by_taxon[tid]) / float(union_denom))
            if union_denom > 0
            else 0.0
        )
        apoc_peers = [
            p for p in ordered_taxa if p != tid and pair_n_apoc.get((tid, p), 0) >= 3
        ]
        if apoc_peers:
            # Prefer a confirmed vowel-retaining peer (pair_cond_apoc_rate >= 0.40)
            # over a coda-deleting peer whose eroded vowel-final words inflate raw
            # n_apoc at lower conditional apocope rate.
            best_apoc_peer = max(
                apoc_peers,
                key=lambda p: (
                    1 if pair_cond_apoc_rate.get((tid, p), 0.0) >= 0.40 else 0,
                    pair_cond_apoc_rate.get((tid, p), 0.0)
                    if pair_cond_apoc_rate.get((tid, p), 0.0) >= 0.40
                    else pair_apoc_rate.get((tid, p), 0.0),
                    pair_n_apoc[(tid, p)],
                ),
            )
            non_apoc_coda_ent_by_taxon[tid] = _shannon_entropy(
                pair_non_apoc_codas[(tid, best_apoc_peer)]
            )
        else:
            non_apoc_coda_ent_by_taxon[tid] = None

    min_anap_corrob_peers = max(2, (len(ordered_taxa) - 1) // 3)
    min_peer_collapse = (
        min(collapse_ratio_by_taxon.values())
        if len(ordered_taxa) >= 2
        else 0.0
    )
    collapse_flag_threshold = max(0.35, min_peer_collapse + 0.06)
    raw_scores: dict[str, float] = {}
    drafts: list[dict[str, object]] = []
    for tid in ordered_taxa:
        p_ent = phoneme_ent_by_taxon[tid]
        eff_p_ent = eff_phoneme_ent_by_taxon[tid]
        c_ent = coda_ent_by_taxon[tid]
        non_apoc_c_ent = non_apoc_coda_ent_by_taxon[tid]
        eff_c_ent = min(c_ent, non_apoc_c_ent) if non_apoc_c_ent is not None else c_ent
        c_types = coda_types_by_taxon[tid]
        c_rate = coda_rate_by_taxon[tid]
        m_len = mean_len_by_taxon[tid]
        m_v = mean_v_by_taxon[tid]
        m_c = mean_c_by_taxon[tid]
        collapse = collapse_ratio_by_taxon[tid]

        n_shared = len(shared_slots_by_taxon[tid])
        n_apoc_slots = len(apoc_slots_by_taxon[tid])
        n_anap_slots = len(anaptyxis_slots_by_taxon[tid])
        final_apocope_rate = final_apocope_rate_by_taxon[tid]
        final_cond_apoc = final_cond_apocope_rate_by_taxon[tid]
        final_coda_loss = final_coda_loss_by_taxon[tid]
        raw_medial_anaptyxis_rate = (n_anap_slots / float(n_shared)) if n_shared > 0 else 0.0
        # Gate medial anaptyxis against a single syncopating outlier when K >= 3:
        # require surplus mean vowels above the sibling median AND corroboration from
        # >= min_corrob_peers intact-cluster peers (protecting conservative sisters even
        # against single-vowel syncope like *i > Ø / C _ C).
        anaptyxis_corroborated = len(ordered_taxa) < 3 or (
            m_v > med_v + 1e-6
            and len(anaptyxis_peers_by_taxon[tid]) >= min_anap_corrob_peers
        )
        medial_anaptyxis_rate = (
            raw_medial_anaptyxis_rate if anaptyxis_corroborated else 0.0
        )

        flags: list[str] = []
        eff_cr = max(0.0, c_rate - final_apocope_rate)
        # True coda erosion: require peer to actually have substantial non-apocopated codas
        # (coda_rate >= 0.20, non-apocope coda rate >= 0.15, and apocope < 35% of peer's codas)
        # on BOTH branches, using peer_apoc = max(pairwise, global) so an apocopated peer
        # cannot stamp false coda_erosion onto an equal-length syncopated sister.
        # Branch 1 detects entropy drop backed by either pairwise coda loss or recurrent
        # coda-rate/place reduction (filtering singleton noise codas). Branch 2 detects
        # direct prevalence loss independent of conditional coda entropy (e.g. fusional -s
        # deletion where residual codas have higher conditional entropy than intact -s!).
        is_true_coda_erosion = False
        for peer in ordered_taxa:
            if peer == tid:
                continue
            peer_apoc = max(
                pair_apoc_rate.get((peer, tid), 0.0),
                final_apocope_rate_by_taxon[peer],
            )
            peer_cond_apoc = max(
                pair_cond_apoc_rate.get((peer, tid), 0.0),
                final_cond_apocope_rate_by_taxon[peer],
            )
            peer_eff_cr = max(0.0, coda_rate_by_taxon[peer] - peer_apoc)
            if not (
                coda_rate_by_taxon[peer] >= 0.20
                and peer_eff_cr >= 0.15
                and peer_apoc < 0.35 * coda_rate_by_taxon[peer]
            ):
                continue
            pair_closs = pair_coda_loss_rate.get((tid, peer), 0.0)
            # Branch 1: entropy-drop + actual loss or recurrent place neutralization
            branch_1 = (
                coda_ent_by_taxon[peer] >= 0.8
                and (
                    c_ent < 0.60 * coda_ent_by_taxon[peer]
                    or (
                        coda_types_by_taxon[peer] >= 4
                        and c_types <= int(0.65 * coda_types_by_taxon[peer])
                        and c_ent < 0.72 * coda_ent_by_taxon[peer]
                    )
                )
                and (
                    (pair_closs >= 0.20 and pair_closs > peer_apoc)
                    or (
                        peer_apoc < 0.20
                        and peer_cond_apoc < 0.40
                        and pair_apoc_rate.get((tid, peer), 0.0) < 0.20
                        and m_len <= mean_len_by_taxon[peer] + 0.05
                        and m_v <= mean_v_by_taxon[peer] + 0.15
                        and not (
                            mean_v_by_taxon[peer] < m_v - 0.12
                            and mean_c_by_taxon[peer] <= m_c + 0.10
                        )
                        and (
                            (
                                eff_cr < 0.75 * peer_eff_cr
                                and pair_closs >= 0.12
                                and pair_closs > peer_apoc
                            )
                            or (
                                peer_apoc < 0.10
                                and rec_coda_types_by_taxon[peer] >= 4
                                and rec_coda_types_by_taxon[tid]
                                <= int(0.65 * rec_coda_types_by_taxon[peer])
                            )
                        )
                    )
                )
            )
            # Branch 2: direct prevalence-loss clause independent of conditional c_ent
            branch_2 = (
                pair_closs >= 0.35
                and pair_closs > peer_apoc + 0.15
                and eff_cr <= 0.55 * peer_eff_cr
            )
            if branch_1 or branch_2:
                is_true_coda_erosion = True
                break
        if is_true_coda_erosion:
            flags.append("coda_erosion")
        if max_eff_phoneme_ent >= 1.5 and eff_p_ent < 0.80 * max_eff_phoneme_ent:
            flags.append("inventory_reduction")
        if ref_len >= 2.5 and m_len < 0.80 * ref_len:
            flags.append("length_truncation")
        # Edge-aligned final-vowel apocope: taxon ends in ...C# where >= 1 non-paragogic
        # sibling ends in matching ...C' V# (unaffected by CVV>CV monophthongization,
        # medial syncope, compounding, prothesis, or paragoge).
        is_vowel_apocope = (
            (n_apoc_slots >= 3 and final_apocope_rate >= 0.25)
            or (0 < n_shared < 8 and n_apoc_slots >= 2 and final_apocope_rate >= 0.40)
            or (
                n_apoc_slots >= 5
                and final_apocope_rate >= 0.12
                and final_cond_apoc >= 0.40
            )
        )
        if is_vowel_apocope:
            flags.append("vowel_apocope")
        if collapse + 1e-9 >= collapse_flag_threshold:
            flags.append("contrast_collapse")

        # Tone-aware conservatism flags & capped tonal-contrast bonus:
        # 1. `tone_loss`: atonal sister (< 10% tonal forms) when strictly > 50% (and >= 2)
        #    of sisters are genuinely tonal (>= 50% tonal forms, >= 2 tones, tone_ent >= 0.50),
        #    GUARDED against flagging a conservative atonal sister that retains voiced stops
        #    devoiced by tonogenesis in the tonal sisters.
        # 2. `tone_split_explosion`: >= 2 tonal peers share a compact inventory (median <= 3),
        #    taxon has >= 2 * median_peer_tones (and >= 4 tones), AND either a contour jump
        #    (>= 0.25 vs peer median <= 0.05) OR onset-tone correlation (Fisher p < 0.01).
        t_stat = tonal_stats_by_taxon[tid]
        peer_t_stats = [tonal_stats_by_taxon[p] for p in ordered_taxa if p != tid]
        tonal_peers = [
            ps
            for ps in peer_t_stats
            if ps["tonal_form_rate"] >= 0.50 and ps["n_tones"] >= 2 and ps["tone_ent"] >= 0.50
        ]
        is_tone_loss = False
        if (
            len(peer_t_stats) >= 2
            and t_stat["tonal_form_rate"] < 0.10
            and len(tonal_peers) >= 2
            and (len(tonal_peers) / float(len(peer_t_stats))) > 0.50
        ):
            med_peer_vstop = statistics.median(ps["voiced_stop_rate"] for ps in tonal_peers)
            is_voiced_stop_conservator = (
                t_stat["voiced_stop_rate"] >= 0.08 and med_peer_vstop < 0.03
            )
            if not is_voiced_stop_conservator:
                is_tone_loss = True
                flags.append("tone_loss")

        is_tone_split_explosion = False
        if t_stat["tonal_form_rate"] >= 0.50 and len(tonal_peers) >= 2:
            med_peer_tones = statistics.median(ps["n_tones"] for ps in tonal_peers)
            med_peer_contour = statistics.median(ps["contour_rate"] for ps in tonal_peers)
            if (
                med_peer_tones <= 3.0
                and t_stat["n_tones"] >= max(4, int(math.ceil(2.0 * med_peer_tones)))
                and (
                    (t_stat["contour_rate"] >= 0.25 and med_peer_contour <= 0.05)
                    or t_stat["onset_tone_corr_p"] < 0.01
                )
            ):
                is_tone_split_explosion = True
                flags.append("tone_split_explosion")

        tonal_contrast_bonus = (
            0.35 * min(1.5, t_stat["tone_ent"])
            if (
                t_stat["tonal_form_rate"] >= 0.50
                and t_stat["n_tones"] >= 2
                and not is_tone_split_explosion
            )
            else 0.0
        )
        tone_split_penalty = 0.45 if is_tone_split_explosion else 0.0

        # Product coda scale: jointly penalize apocope-exposed codas AND sparse secondary codas
        # (so open-syllable families and heavily apocopated sisters get ~0 bonus while true CVC gets 1.0).
        coda_apocope_scale = (
            ((eff_cr / max(c_rate, 1e-6)) ** 2) * (min(1.0, eff_cr / 0.25) ** 2)
            if c_rate > 0.0
            else 0.0
        )
        if is_vowel_apocope:
            coda_apocope_scale *= max(0.0, 1.0 - final_cond_apoc) ** 2

        # Evidence-gated consonant/vowel length credit:
        # - Preserve full 0.45 weight on retained consonants AND vowels (so vowel apocope is
        #   properly penalized relative to vowel-retaining sisters), while attenuating surplus
        #   consonants only by apocope exposure and surplus vowels by medial anaptyxis/paragoge.
        apoc_c_atten = (
            min(1.0, max(final_apocope_rate / 0.25, final_cond_apoc / 0.50))
            if is_vowel_apocope
            else min(1.0, final_apocope_rate / 0.25)
        )
        m_c_eff = m_c - max(0.0, m_c - med_c) * apoc_c_atten
        v_ins_signal = (
            1.0
            if paragogic_peer.get(tid, False)
            else min(1.0, medial_anaptyxis_rate / 0.15)
        )
        m_v_eff = m_v - max(0.0, m_v - med_v) * v_ins_signal
        anaptyxis_penalty = (
            0.75 * medial_anaptyxis_rate if medial_anaptyxis_rate >= 0.15 else 0.0
        )

        score = (
            eff_p_ent
            + 0.85 * coda_apocope_scale * eff_c_ent
            + 0.45 * (m_c_eff + m_v_eff)
            + tonal_contrast_bonus
            - 2.2 * collapse
            - 0.35 * len(flags)
            - anaptyxis_penalty
            - tone_split_penalty
        )
        raw_scores[tid] = score
        drafts.append(
            {
                "taxon_id": tid,
                "form_count": form_count_by_taxon[tid],
                "unique_segment_count": len(seg_counts_by_taxon[tid]),
                "phoneme_entropy_bits": round(p_ent, 4),
                "coda_segment_count": len(coda_counts_by_taxon[tid]),
                "coda_entropy_bits": round(c_ent, 4),
                "mean_word_length": round(m_len, 4),
                "mean_vowel_count": round(m_v, 4),
                "mean_consonant_count": round(m_c, 4),
                "correspondence_collapse_ratio": round(collapse, 4),
                "final_apocope_exposure_rate": round(final_apocope_rate, 4),
                "final_coda_loss_rate": round(final_coda_loss, 4),
                "erosion_flags": tuple(flags),
                "conservatism_score": round(score, 4),
            }
        )

    best_tid = max(
        ordered_taxa,
        key=lambda t: (
            round(raw_scores[t], 6),
            -folded_splits_by_taxon[t],
            -ordered_taxa.index(t),
        ),
    )
    reports = tuple(
        ChildConservatismReport(
            **d,  # type: ignore[arg-type]
            recommended_witness=(d["taxon_id"] == best_tid),
        )
        for d in drafts
    )
    return reports


def compute_marginal_segment_profiles(
    forms_by_taxon: Mapping[str, Sequence[tuple[str, Sequence[str]]]],
    *,
    conservatism_reports: Sequence[ChildConservatismReport] = (),
    frequency_threshold: float = 0.02,
) -> tuple[MarginalSegmentProfile, ...]:
    """Identify ``< 2%`` or singleton-taxon segments as loan/substrate hints or relic archaisms.

    Parameters
    ----------
    forms_by_taxon:
        Mapping ``taxon_id -> sequence of (concept_id, segments)``.
    """
    conservative_taxa = {
        r.taxon_id
        for r in conservatism_reports
        if r.recommended_witness or not r.erosion_flags
    }

    seg_total_counts: Counter[str] = Counter()
    seg_taxa: dict[str, set[str]] = defaultdict(set)
    seg_concepts: dict[str, list[str]] = defaultdict(list)
    grand_total = 0

    for tid in sorted(forms_by_taxon):
        for concept_id, raw_segs in forms_by_taxon[tid]:
            for tok in _clean_non_tone(raw_segs):
                grand_total += 1
                seg_total_counts[tok] += 1
                seg_taxa[tok].add(tid)
                if len(seg_concepts[tok]) < 6 and concept_id not in seg_concepts[tok]:
                    seg_concepts[tok].append(concept_id)

    if grand_total == 0:
        return ()

    num_taxa = len(forms_by_taxon)
    profiles: list[MarginalSegmentProfile] = []
    for seg, count in sorted(seg_total_counts.items(), key=lambda item: (item[1], item[0])):
        rel_freq = count / float(grand_total)
        taxa = tuple(sorted(seg_taxa[seg]))
        is_singleton = num_taxa >= 2 and len(taxa) == 1
        if rel_freq >= frequency_threshold and not is_singleton:
            continue
        if is_singleton and taxa[0] in conservative_taxa:
            classification: Literal["relic_archaism_candidate", "loan_or_substrate_hint"] = (
                "relic_archaism_candidate"
            )
            note = (
                f"Singleton segment {seg!r} occurs exclusively in conservative taxon {taxa[0]} "
                f"({count} tokens, {rel_freq:.2%}); candidate relic archaism or unmerged contrast."
            )
        else:
            classification = "loan_or_substrate_hint"
            note = (
                f"Marginal segment {seg!r} ({count} tokens, {rel_freq:.2%}, taxa={list(taxa)}); "
                "inspect for borrowing, substrate, or orthographic anomaly."
            )
        profiles.append(
            MarginalSegmentProfile(
                segment=seg,
                taxon_ids=taxa,
                occurrence_count=count,
                relative_frequency=round(rel_freq, 6),
                is_singleton_taxon=is_singleton,
                classification=classification,
                sample_concept_ids=tuple(seg_concepts[seg]),
                note=note,
            )
        )
    return tuple(profiles)


__all__ = [
    "ChildConservatismReport",
    "MarginalSegmentProfile",
    "compute_child_conservatism_reports",
    "compute_marginal_segment_profiles",
]
