"""Blind witness conservatism diagnostics and marginal segment profiles.

Purely data-driven (zero language-name priors or textbook heuristics): computes
phoneme entropy, coda contrast entropy, mean word length, correspondence
collapse ratio, erosion flags, and ``< 2%`` singleton-leaf marginal segment
profiles for ``survey_node_dossier`` and Stage-2 ``relic_archaism`` promotion.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import Field

from cognate_reconstruction.phonology.features import (
    feature_distance,
    is_consonant_segment,
    is_tone_token,
    is_vowel_segment,
    sequence_feature_ned,
    strip_stress_marks,
)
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
    final_v_counts: Counter[str] = Counter()
    echo_hits = 0
    echo_eligible = 0
    for w in cleaned_forms:
        if not w or not is_vowel_segment(w[-1]):
            continue
        final_v_counts[w[-1]] += 1
        if len(w) >= 3 and is_consonant_segment(w[-2]):
            pv = _prev_vowel_before_penult(w)
            if pv is not None:
                echo_eligible += 1
                if pv == w[-1]:
                    echo_hits += 1
    n_vf = sum(final_v_counts.values())
    if n_vf >= 4 and (max(final_v_counts.values()) / float(n_vf)) >= 0.80:
        return True
    if echo_eligible >= 4 and (echo_hits / float(echo_eligible)) >= 0.78:
        return True
    return False


def _are_comparable_length(a: Sequence[str], b: Sequence[str]) -> bool:
    """Reject whole-word compounding length asymmetries (``len_peer >= 2 * len_self + 2``)."""
    return len(b) < (2 * len(a) + 2) and len(a) < (2 * len(b) + 2)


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
    d_edge = feature_distance(self_w[-1], peer_w[-2])
    if d_edge > 0.30:
        return False
    peer_trim = peer_w[:-1]
    ned_trim = sequence_feature_ned(self_w, peer_trim)
    ned_full = sequence_feature_ned(self_w, peer_w)
    ned_coda_drop = sequence_feature_ned(self_w[:-1], peer_w)
    if not (ned_trim < ned_full and ned_trim < ned_coda_drop and ned_trim <= 0.40):
        return False
    # Require plausible pre-edge stem overlap so unrelated lexical replacements don't false-match.
    if len(peer_w) >= 3:
        return any(
            feature_distance(s1, s2) <= 0.16
            for s1 in self_w[:-1]
            for s2 in peer_w[:-2]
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

    def _edge_aware_dist(a: tuple[str, ...], b: tuple[str, ...]) -> float:
        d = sequence_feature_ned(a, b)
        if len(b) >= 2:
            d = min(d, sequence_feature_ned(a, b[:-1]))
        if len(a) >= 2:
            d = min(d, sequence_feature_ned(a[:-1], b))
        return d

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
    apoc_slots_by_taxon: dict[str, set[object]] = {tid: set() for tid in ordered_taxa}
    coda_loss_slots_by_taxon: dict[str, set[object]] = {tid: set() for tid in ordered_taxa}
    pair_apoc_rate: dict[tuple[str, str], float] = {}
    pair_coda_loss_rate: dict[tuple[str, str], float] = {}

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
                n_apoc = 0
                n_closs = 0
                peer_is_paragogic = paragogic_peer.get(peer, False)
                for slot_key, wa, wb in pairs:
                    if not _are_comparable_length(wa, wb):
                        continue
                    n_comp += 1
                    shared_slots_by_taxon[tid].add(slot_key)
                    if not peer_is_paragogic and _is_apocope_exposed_pair(wa, wb):
                        n_apoc += 1
                        apoc_slots_by_taxon[tid].add(slot_key)
                    if _is_coda_loss_pair(wa, wb):
                        n_closs += 1
                        coda_loss_slots_by_taxon[tid].add(slot_key)
                pair_apoc_rate[(tid, peer)] = (n_apoc / float(n_comp)) if n_comp > 0 else 0.0
                pair_coda_loss_rate[(tid, peer)] = (n_closs / float(n_comp)) if n_comp > 0 else 0.0

    # Compute correspondence collapse ratio from sister correspondence tuples.
    collapse_ratio_by_taxon: dict[str, float] = {tid: 0.0 for tid in ordered_taxa}
    if correspondence_tuples and len(ordered_taxa) >= 2:
        normalized_tuples = [
            tuple(_normalize_segment_token(cell) for cell in tup)
            for tup in correspondence_tuples
        ]
        for idx, tid in enumerate(ordered_taxa):
            reflex_to_others: dict[str, set[tuple[str | None, ...]]] = defaultdict(set)
            total_non_null = 0
            for tup in normalized_tuples:
                if idx >= len(tup):
                    continue
                val = tup[idx]
                if val is None:
                    continue
                other = tuple(tup[j] for j in range(len(tup)) if j != idx)
                if any(o is not None for o in other):
                    total_non_null += 1
                    reflex_to_others[val].add(other)
            if total_non_null > 0 and reflex_to_others:
                collapsed_patterns = sum(
                    max(0, len(others) - 1) for others in reflex_to_others.values()
                )
                total_distinct = sum(len(others) for others in reflex_to_others.values())
                collapse_ratio_by_taxon[tid] = min(
                    1.0,
                    collapsed_patterns / float(max(1, total_distinct)),
                )

    phoneme_ent_by_taxon = {tid: _shannon_entropy(seg_counts_by_taxon[tid]) for tid in ordered_taxa}
    coda_ent_by_taxon = {tid: _shannon_entropy(coda_counts_by_taxon[tid]) for tid in ordered_taxa}
    coda_types_by_taxon = {tid: len(coda_counts_by_taxon[tid]) for tid in ordered_taxa}

    max_phoneme_ent = max(phoneme_ent_by_taxon.values(), default=0.0)
    max_mean_len = max(mean_len_by_taxon.values(), default=0.0)

    raw_scores: dict[str, float] = {}
    drafts: list[dict[str, object]] = []
    for tid in ordered_taxa:
        p_ent = phoneme_ent_by_taxon[tid]
        c_ent = coda_ent_by_taxon[tid]
        c_types = coda_types_by_taxon[tid]
        c_rate = coda_rate_by_taxon[tid]
        m_len = mean_len_by_taxon[tid]
        m_v = mean_v_by_taxon[tid]
        m_c = mean_c_by_taxon[tid]
        collapse = collapse_ratio_by_taxon[tid]

        n_shared = len(shared_slots_by_taxon[tid])
        n_apoc_slots = len(apoc_slots_by_taxon[tid])
        n_closs_slots = len(coda_loss_slots_by_taxon[tid])
        final_apocope_rate = (n_apoc_slots / float(n_shared)) if n_shared > 0 else 0.0
        final_coda_loss = (n_closs_slots / float(n_shared)) if n_shared > 0 else 0.0

        flags: list[str] = []
        # True coda erosion: either direct edge-aligned coda deletion/glottalization
        # (robust to added vocalic prefixes/suffixes/diphthongs), OR oral coda
        # neutralization without apocope illusion.
        is_true_coda_erosion = any(
            peer != tid
            and coda_ent_by_taxon[peer] >= 0.8
            and (
                c_ent < 0.60 * coda_ent_by_taxon[peer]
                or (
                    coda_types_by_taxon[peer] >= 4
                    and c_types <= int(0.65 * coda_types_by_taxon[peer])
                    and c_ent < 0.72 * coda_ent_by_taxon[peer]
                )
            )
            and (
                (
                    pair_coda_loss_rate.get((tid, peer), 0.0) >= 0.20
                    and pair_coda_loss_rate.get((tid, peer), 0.0)
                    > pair_apoc_rate.get((peer, tid), 0.0)
                )
                or (
                    pair_apoc_rate.get((peer, tid), 0.0) < 0.20
                    and pair_apoc_rate.get((tid, peer), 0.0) < 0.20
                    and m_len <= mean_len_by_taxon[peer] + 0.05
                    and m_v <= mean_v_by_taxon[peer] + 0.15
                )
            )
            for peer in ordered_taxa
        )
        if is_true_coda_erosion:
            flags.append("coda_erosion")
        if max_phoneme_ent >= 1.5 and p_ent < 0.80 * max_phoneme_ent:
            flags.append("inventory_reduction")
        if max_mean_len >= 2.5 and m_len < 0.80 * max_mean_len:
            flags.append("length_truncation")
        # Edge-aligned final-vowel apocope: taxon ends in ...C# where >= 1 non-paragogic
        # sibling ends in matching ...C' V# (unaffected by CVV>CV monophthongization,
        # medial syncope, compounding, prothesis, or paragoge).
        is_vowel_apocope = (n_apoc_slots >= 3 and final_apocope_rate >= 0.25) or (
            0 < n_shared < 8 and n_apoc_slots >= 2 and final_apocope_rate >= 0.40
        )
        if is_vowel_apocope:
            flags.append("vowel_apocope")
        if collapse >= 0.35:
            flags.append("contrast_collapse")

        # Attenuate coda_entropy_bits strictly by directly measured final-vowel apocope
        # exposure rate (leaving genuine ancestral codas under CVV>CV monophthongization
        # or medial syncope at 100% credit).
        coda_apocope_scale = 1.0
        if c_rate > 0.0 and final_apocope_rate > 0.0:
            coda_apocope_scale = max(
                0.0,
                min(1.0, (c_rate - final_apocope_rate) / max(c_rate, 1e-6)),
            )

        score = (
            p_ent
            + 0.85 * coda_apocope_scale * c_ent
            + 0.45 * m_len
            - 2.2 * collapse
            - 0.35 * len(flags)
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

    best_tid = max(ordered_taxa, key=lambda t: (raw_scores[t], -ordered_taxa.index(t)))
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
