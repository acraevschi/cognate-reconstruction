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
    is_consonant_segment,
    is_tone_token,
    is_vowel_segment,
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


def _strip_boundaries(segments: Sequence[str]) -> tuple[str, ...]:
    return tuple(tok for tok in segments if tok not in MORPHOLOGICAL_BOUNDARY_TOKENS)


def compute_child_conservatism_reports(
    forms_by_taxon: Mapping[str, Sequence[Sequence[str]]],
    *,
    correspondence_tuples: Sequence[tuple[str | None, ...]] = (),
    taxon_order: Sequence[str] | None = None,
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

    for tid in ordered_taxa:
        forms = forms_by_taxon.get(tid, ())
        seg_counts: Counter[str] = Counter()
        coda_counts: Counter[str] = Counter()
        lengths: list[int] = []
        v_counts: list[int] = []
        c_counts: list[int] = []
        coda_hits = 0
        for raw_form in forms:
            toks = _strip_boundaries(raw_form)
            non_tone = [t for t in toks if not is_tone_token(t)]
            if not non_tone:
                continue
            lengths.append(len(non_tone))
            v_counts.append(sum(1 for t in non_tone if is_vowel_segment(t)))
            c_counts.append(sum(1 for t in non_tone if is_consonant_segment(t)))
            seg_counts.update(non_tone)
            # Word-final consonant is a direct blind proxy for surface codas.
            if is_consonant_segment(non_tone[-1]):
                coda_counts[non_tone[-1]] += 1
                coda_hits += 1
        n_valid = len(lengths)
        seg_counts_by_taxon[tid] = seg_counts
        coda_counts_by_taxon[tid] = coda_counts
        coda_rate_by_taxon[tid] = (coda_hits / float(n_valid)) if n_valid else 0.0
        mean_len_by_taxon[tid] = (sum(lengths) / float(n_valid)) if n_valid else 0.0
        mean_v_by_taxon[tid] = (sum(v_counts) / float(n_valid)) if n_valid else 0.0
        mean_c_by_taxon[tid] = (sum(c_counts) / float(n_valid)) if n_valid else 0.0
        form_count_by_taxon[tid] = len(forms)

    # Compute correspondence collapse ratio from sister correspondence tuples.
    collapse_ratio_by_taxon: dict[str, float] = {tid: 0.0 for tid in ordered_taxa}
    if correspondence_tuples and len(ordered_taxa) >= 2:
        for idx, tid in enumerate(ordered_taxa):
            reflex_to_others: dict[str, set[tuple[str | None, ...]]] = defaultdict(set)
            total_non_null = 0
            for tup in correspondence_tuples:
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
    max_mean_v = max(mean_v_by_taxon.values(), default=0.0)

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

        v_ratio = (m_v / max_mean_v) if max_mean_v > 0.0 else 1.0
        len_ratio = (m_len / max_mean_len) if max_mean_len > 0.0 else 1.0
        vowel_deficit = max(0.0, max_mean_v - m_v)
        len_deficit = max(0.0, max_mean_len - m_len)

        flags: list[str] = []
        # True coda erosion only occurs relative to a high-coda peer that is NOT
        # merely shorter / vowel-apocopated (e.g. *puk > pu or -p/-t/-k > -ʔ, NOT
        # open-syllable retention *puki > puk where the low-coda taxon is longer
        # and retains more vowels per word).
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
            and m_len <= mean_len_by_taxon[peer] + 0.05
            and m_v <= mean_v_by_taxon[peer] + 0.15
            for peer in ordered_taxa
        )
        if is_true_coda_erosion:
            flags.append("coda_erosion")
        if max_phoneme_ent >= 1.5 and p_ent < 0.80 * max_phoneme_ent:
            flags.append("inventory_reduction")
        if max_mean_len >= 2.5 and m_len < 0.80 * max_mean_len:
            flags.append("length_truncation")
        # Vowel apocope/syncope: taxon lost a disproportionate share of vowels
        # (and overall word length) relative to a vowel-retaining sibling,
        # exposing medial consonants as surface pseudo-codas.
        is_vowel_apocope = (
            max_mean_v >= 1.2
            and v_ratio < 0.80
            and len_ratio < 0.92
            and v_ratio < len_ratio
        )
        if is_vowel_apocope:
            flags.append("vowel_apocope")
        if collapse >= 0.35:
            flags.append("contrast_collapse")

        # Attenuate coda_entropy_bits credit when surface codas are plausibly
        # newly exposed by vowel apocope/syncope rather than ancestral codas:
        # every deleted final vowel lowers mean_vowel_count by 1/N and raises
        # surface coda rate by at most 1/N, so (coda_rate - vowel_deficit) / coda_rate
        # bounds the genuinely ancestral coda fraction.
        coda_apocope_scale = 1.0
        if (
            max_mean_v >= 1.2
            and vowel_deficit >= 0.25
            and len_deficit >= 0.20
            and v_ratio < len_ratio
            and c_rate > 0.0
        ):
            coda_apocope_scale = max(0.0, min(1.0, (c_rate - vowel_deficit) / c_rate))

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
            for tok in _strip_boundaries(raw_segs):
                if is_tone_token(tok):
                    continue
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
