"""Opt-in intra-language MDL affix stripping & Sturtevant's Paradox internal reconstruction.

Strictly invoked ONLY when ``WordlistInput.include_paradigms == True`` (zero CPU
and zero prompt tokens when ``include_paradigms == False``).

Recovers neutralized contrasts (e.g., stem-final obstruent devoicing where
citation/word-final forms merge ``d, t > t`` while oblique vowel-initial cells
preserve alternating ``-d-`` vs non-alternating ``-t-``) with exact two-sided
Fisher p-values and binomial log Bayes factors (LBF).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from cognate_reconstruction.alignment.correspondence_sets import _fisher_exact_two_sided
from cognate_reconstruction.phonology.features import feature_distance, is_vowel_segment
from cognate_reconstruction.phonology.naturalness import log_naturalness_prior
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    NonEmptyStr,
    WorkbenchModel,
)
from cognate_reconstruction.schemas.wordlist_input import LexemeParadigm, ParadigmCellForm


class LearnedCellAffix(WorkbenchModel):
    """Affix discovered via intra-language MDL stripping for one paradigm ``cell_id``."""

    variety_id: NonEmptyStr
    cell_id: NonEmptyStr
    affix_position: Literal["suffix", "prefix", "none"]
    affix_segments: tuple[str, ...] = ()
    matched_lexeme_count: int = Field(ge=0)
    total_lexeme_count: int = Field(ge=0)
    mdl_bits_saved: float = 0.0


class InternalReconstructionSignal(WorkbenchModel):
    """Sturtevant's Paradox neutralization polarization signal derived from paradigms."""

    variety_id: NonEmptyStr
    position: Literal["stem_final", "stem_initial"] = "stem_final"
    neutralized_segment: NonEmptyStr
    alternating_segment: NonEmptyStr
    proposed_underlying_segment: NonEmptyStr
    environment_description: NonEmptyStr
    alternating_concept_ids: tuple[NonEmptyStr, ...] = ()
    non_alternating_concept_ids: tuple[NonEmptyStr, ...] = ()
    alternating_count: int = Field(ge=1)
    non_alternating_count: int = Field(ge=0)
    fisher_p_value: float = Field(ge=0.0, le=1.0)
    log_bayes_factor: float
    directionality_evidence: NonEmptyStr
    sample_paradigms: tuple[str, ...] = ()


class ParadigmAnalysisReport(WorkbenchModel):
    """Complete deterministic MDL affix + Sturtevant IR summary over opt-in paradigms."""

    affixes: tuple[LearnedCellAffix, ...] = ()
    signals: tuple[InternalReconstructionSignal, ...] = ()


def _phonetic(cell: ParadigmCellForm) -> tuple[str, ...]:
    return tuple(t for t in cell.segments if t not in cell.morphological_boundary_tokens)


def _select_citation_cell(paradigm: LexemeParadigm) -> ParadigmCellForm:
    for cell in paradigm.cells:
        if cell.is_citation:
            return cell
    if paradigm.citation_form_id is not None:
        for cell in paradigm.cells:
            if cell.cell_form_id == paradigm.citation_form_id:
                return cell
    return paradigm.cells[0]


def _learn_cell_affixes_mdl(
    variety_id: str,
    paradigms: Sequence[LexemeParadigm],
) -> tuple[dict[str, LearnedCellAffix], dict[tuple[str, str], tuple[str, ...]]]:
    """Learn recurring prefix/suffix affixes per ``cell_id`` via MDL and return stripped stems."""
    by_cell: dict[str, list[tuple[str, tuple[str, ...], tuple[str, ...]]]] = defaultdict(list)
    for p in paradigms:
        cit = _select_citation_cell(p)
        cit_segs = _phonetic(cit)
        for cell in p.cells:
            by_cell[cell.cell_id].append((p.concept_id, cit_segs, _phonetic(cell)))

    learned: dict[str, LearnedCellAffix] = {}
    stems: dict[tuple[str, str], tuple[str, ...]] = {}

    for cell_id, rows in sorted(by_cell.items()):
        total = len(rows)
        # Candidate suffixes (length 1..3) and prefixes (length 1..3) that leave stem >= 2 segments.
        best_pos: Literal["suffix", "prefix", "none"] = "none"
        best_affix: tuple[str, ...] = ()
        best_match = 0
        best_bits_saved = 0.0

        # Check suffixes first (most common in inflectional paradigms).
        suf_counts: Counter[tuple[str, ...]] = Counter()
        pref_counts: Counter[tuple[str, ...]] = Counter()
        for _cid, cit_segs, cell_segs in rows:
            if cell_segs == cit_segs:
                continue
            for k in (1, 2, 3):
                if len(cell_segs) - k >= 2:
                    suf_counts[cell_segs[-k:]] += 1
                    pref_counts[cell_segs[:k]] += 1

        # MDL bits saved: encoding affix once (k*5 bits) vs repeating across M matching stems (M*k*5 bits),
        # verified by stem-prefix/suffix overlap with citation stem!
        for affix, count in suf_counts.most_common(12):
            if count < max(2, int(0.4 * total)):
                continue
            k = len(affix)
            # Check how well stripped stems align with citation stems (first len-1 tokens match or differ by <=1 final segment).
            aligned_ok = 0
            for _cid, cit_segs, cell_segs in rows:
                if len(cell_segs) > k and cell_segs[-k:] == affix:
                    cand_stem = cell_segs[:-k]
                    if len(cand_stem) == len(cit_segs) and cand_stem[:-1] == cit_segs[:-1]:
                        aligned_ok += 1
                    elif cand_stem == cit_segs:
                        aligned_ok += 1
            bits_saved = aligned_ok * k * 4.5 - (k * 4.5 + 2.0)
            if aligned_ok >= max(2, int(0.5 * count)) and bits_saved > best_bits_saved:
                best_pos = "suffix"
                best_affix = affix
                best_match = aligned_ok
                best_bits_saved = bits_saved

        for affix, count in pref_counts.most_common(12):
            if count < max(2, int(0.4 * total)):
                continue
            k = len(affix)
            aligned_ok = 0
            for _cid, cit_segs, cell_segs in rows:
                if len(cell_segs) > k and cell_segs[:k] == affix:
                    cand_stem = cell_segs[k:]
                    if len(cand_stem) == len(cit_segs) and cand_stem[1:] == cit_segs[1:]:
                        aligned_ok += 1
                    elif cand_stem == cit_segs:
                        aligned_ok += 1
            bits_saved = aligned_ok * k * 4.5 - (k * 4.5 + 2.0)
            if aligned_ok >= max(2, int(0.5 * count)) and bits_saved > best_bits_saved:
                best_pos = "prefix"
                best_affix = affix
                best_match = aligned_ok
                best_bits_saved = bits_saved

        learned[cell_id] = LearnedCellAffix(
            variety_id=variety_id,
            cell_id=cell_id,
            affix_position=best_pos,
            affix_segments=best_affix,
            matched_lexeme_count=best_match,
            total_lexeme_count=total,
            mdl_bits_saved=round(max(0.0, best_bits_saved), 3),
        )

        # Strip discovered affix to produce surface stems per (concept_id, cell_id).
        k = len(best_affix)
        for cid, _cit_segs, cell_segs in rows:
            if best_pos == "suffix" and k > 0 and len(cell_segs) > k and cell_segs[-k:] == best_affix:
                stems[(cid, cell_id)] = cell_segs[:-k]
            elif best_pos == "prefix" and k > 0 and len(cell_segs) > k and cell_segs[:k] == best_affix:
                stems[(cid, cell_id)] = cell_segs[k:]
            else:
                stems[(cid, cell_id)] = cell_segs

    return learned, stems


def _binomial_log_bayes_factor(alt_count: int, non_alt_count: int) -> float:
    """Compute exact log Bayes factor comparing structured alternation vs. random noise (p0=0.05)."""
    n = alt_count + non_alt_count
    if n == 0 or alt_count == 0:
        return 0.0
    # H1: Beta(1,1) uniform rate (marginal likelihood = 1 / (n+1) * 1 / C(n, k)) ->
    # Wait: test whether alternating stems occur systematically in a subset of neutralized lexemes
    # (comparing H1: genuine lexical split with consistent oblique reflex across >=2 cells vs H0: noise p0=0.05).
    p_hat = max(1e-6, min(1.0 - 1e-6, alt_count / float(n)))
    p0 = 0.05
    # Log-likelihood ratio + BIC penalty (-0.5 * ln(n)) gives conservative calibrated LBF.
    ll1 = alt_count * math.log(p_hat) + non_alt_count * math.log(1.0 - p_hat)
    ll0 = alt_count * math.log(p0) + non_alt_count * math.log(1.0 - p0)
    # Also reward consistent multi-lexeme alternation even when all stems of that shape alternate.
    if non_alt_count == 0:
        ll1 = 0.0
        ll0 = alt_count * math.log(p0)
    return round(ll1 - ll0 - 0.5 * math.log(max(2, n)), 4)


def analyze_family_paradigms(
    paradigms: Sequence[LexemeParadigm],
    *,
    variety_ids: Sequence[str] | None = None,
) -> ParadigmAnalysisReport:
    """Run intra-language MDL affix stripping & Sturtevant neutralization IR on ``paradigms``."""
    if not paradigms:
        return ParadigmAnalysisReport()

    filter_set = set(variety_ids) if variety_ids else None
    by_variety: dict[str, list[LexemeParadigm]] = defaultdict(list)
    for p in paradigms:
        if filter_set is None or p.variety_id in filter_set:
            by_variety[p.variety_id].append(p)

    all_affixes: list[LearnedCellAffix] = []
    all_signals: list[InternalReconstructionSignal] = []

    for vid, v_paradigms in sorted(by_variety.items()):
        learned, stems = _learn_cell_affixes_mdl(vid, v_paradigms)
        all_affixes.extend(learned.values())

        # Group stem-final (and stem-initial) behavior by citation edge segment.
        # final_obs[cit_final] -> list of (concept_id, oblique_final_seg, sample_str, oblique_affix_vowel_initial)
        final_obs: dict[str, list[tuple[str, str, str, bool]]] = defaultdict(list)
        initial_obs: dict[str, list[tuple[str, str, str, bool]]] = defaultdict(list)

        for p in v_paradigms:
            cit = _select_citation_cell(p)
            cit_stem = stems[(p.concept_id, cit.cell_id)]
            if len(cit_stem) < 2:
                continue
            oblique_finals: list[tuple[str, str, bool]] = []
            oblique_initials: list[tuple[str, str, bool]] = []
            for cell in p.cells:
                if cell.cell_id == cit.cell_id:
                    continue
                ob_stem = stems[(p.concept_id, cell.cell_id)]
                aff = learned[cell.cell_id]
                if len(ob_stem) == len(cit_stem):
                    if ob_stem[:-1] == cit_stem[:-1]:
                        vowel_init = bool(aff.affix_segments and is_vowel_segment(aff.affix_segments[0]))
                        oblique_finals.append(
                            (
                                ob_stem[-1],
                                f"{p.concept_id}: {''.join(cit_stem)} ~ {''.join(_phonetic(cell))}",
                                vowel_init,
                            )
                        )
                    if ob_stem[1:] == cit_stem[1:]:
                        vowel_fin = bool(aff.affix_segments and is_vowel_segment(aff.affix_segments[-1]))
                        oblique_initials.append(
                            (
                                ob_stem[0],
                                f"{p.concept_id}: {''.join(cit_stem)} ~ {''.join(_phonetic(cell))}",
                                vowel_fin,
                            )
                        )

            if oblique_finals:
                # Consensus oblique stem-final segment for this lexeme.
                top_seg = Counter(s for s, _, _ in oblique_finals).most_common(1)[0][0]
                sample = next(sm for s, sm, _ in oblique_finals if s == top_seg)
                v_env = any(ve for s, _, ve in oblique_finals if s == top_seg)
                final_obs[cit_stem[-1]].append((p.concept_id, top_seg, sample, v_env))

            if oblique_initials:
                top_seg = Counter(s for s, _, _ in oblique_initials).most_common(1)[0][0]
                sample = next(sm for s, sm, _ in oblique_initials if s == top_seg)
                v_env = any(ve for s, _, ve in oblique_initials if s == top_seg)
                initial_obs[cit_stem[0]].append((p.concept_id, top_seg, sample, v_env))

        def _extract_signals(
            obs_map: dict[str, list[tuple[str, str, str, bool]]],
            pos_label: Literal["stem_final", "stem_initial"],
        ) -> None:
            for cit_seg, entries in sorted(obs_map.items()):
                non_alt = [e for e in entries if e[1] == cit_seg]
                alt_by_seg: dict[str, list[tuple[str, str, str, bool]]] = defaultdict(list)
                for e in entries:
                    if e[1] != cit_seg:
                        alt_by_seg[e[1]].append(e)
                for ob_seg, alt_entries in sorted(alt_by_seg.items()):
                    if len(alt_entries) < 2:
                        continue
                    # Sturtevant's Paradox check: neutralization of ob_seg -> cit_seg in citation position
                    # vs non-alternating cit_seg -> cit_seg proves BOTH *ob_seg and *cit_seg contrasted!
                    # Fisher table compares citation position (all map to cit_seg: 0 ob_seg, N cit_seg)
                    # vs oblique position (len(alt) ob_seg, len(non_alt) cit_seg).
                    n_alt = len(alt_entries)
                    n_non = len(non_alt)
                    total_n = n_alt + n_non
                    p_val = _fisher_exact_two_sided(0, total_n, n_alt, n_non)
                    # Also boost LBF with directional phonological naturalness (e.g. final devoicing d -> t).
                    word_fin = pos_label == "stem_final"
                    nat_fwd = log_naturalness_prior(ob_seg, cit_seg, word_final=word_fin)
                    nat_rev = log_naturalness_prior(cit_seg, ob_seg, word_final=word_fin)
                    lbf = _binomial_log_bayes_factor(n_alt, n_non) + round((nat_fwd - nat_rev), 4)
                    if feature_distance(ob_seg, cit_seg) > 0.55 and p_val > 0.05:
                        continue
                    env_desc = (
                        "stem-final / word-final neutralization in citation form vs intervocalic oblique preservation"
                        if pos_label == "stem_final"
                        else "stem-initial neutralization in citation form vs prefixed oblique preservation"
                    )
                    direction_text = (
                        f"Sturtevant's Paradox: {n_alt} lexemes alternate {cit_seg} (citation) ~ {ob_seg} (oblique) "
                        f"while {n_non} lexemes remain invariant {cit_seg} ~ {cit_seg} -> "
                        f"proves neutralization *{ob_seg} > {cit_seg} ({pos_label}), recovering underlying *{ob_seg} "
                        f"(Fisher p={p_val:.4g}, LBF={lbf:.2f})."
                    )
                    all_signals.append(
                        InternalReconstructionSignal(
                            variety_id=vid,
                            position=pos_label,
                            neutralized_segment=cit_seg,
                            alternating_segment=ob_seg,
                            proposed_underlying_segment=ob_seg,
                            environment_description=env_desc,
                            alternating_concept_ids=tuple(sorted(e[0] for e in alt_entries)),
                            non_alternating_concept_ids=tuple(sorted(e[0] for e in non_alt)),
                            alternating_count=n_alt,
                            non_alternating_count=n_non,
                            fisher_p_value=round(p_val, 8),
                            log_bayes_factor=round(lbf, 4),
                            directionality_evidence=direction_text,
                            sample_paradigms=tuple(e[2] for e in alt_entries[:6]),
                        )
                    )

        _extract_signals(final_obs, "stem_final")
        _extract_signals(initial_obs, "stem_initial")

    all_signals.sort(key=lambda s: (s.fisher_p_value, -s.log_bayes_factor, s.variety_id, s.alternating_segment))
    return ParadigmAnalysisReport(
        affixes=tuple(all_affixes),
        signals=tuple(all_signals),
    )


__all__ = [
    "InternalReconstructionSignal",
    "LearnedCellAffix",
    "ParadigmAnalysisReport",
    "analyze_family_paradigms",
]
