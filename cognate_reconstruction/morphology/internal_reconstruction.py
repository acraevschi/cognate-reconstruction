"""Opt-in intra-language MDL affix stripping & Sturtevant's Paradox internal reconstruction.

Strictly invoked ONLY when ``WordlistInput.include_paradigms == True`` (zero CPU
and zero prompt tokens when ``include_paradigms == False``).

Recovers neutralized contrasts (e.g., stem-final obstruent devoicing where
citation/word-final forms merge ``d, t > t`` while oblique vowel-initial cells
preserve alternating ``-d-`` vs non-alternating ``-t-``) with exact two-sided
Fisher p-values and binomial log Bayes factors (LBF).

Supports multi-class fusional paradigms (distinct citation cells, citation
affixes, phonologically conditioned allomorphs, stress shifts, and explicit
``-`` inflectional boundaries) while gating Sturtevant neutralization signals
strictly per paired oblique cell(s) with ``non_alternating_count >= 1`` and an
invariant cell-affix rejection filter.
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
from cognate_reconstruction.phonology.prosody import strip_stress_marks
from cognate_reconstruction.schemas.common import (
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


_CommutationRule = tuple[Literal["suffix", "prefix"], tuple[str, ...], tuple[str, ...]]


def _phonetic(cell: ParadigmCellForm) -> tuple[str, ...]:
    """Return stress-stripped phonetic segments of ``cell`` (excluding boundary tokens)."""
    out: list[str] = []
    for tok in cell.segments:
        if tok in cell.morphological_boundary_tokens:
            continue
        cleaned = strip_stress_marks(tok)
        if cleaned:
            out.append(cleaned)
    return tuple(out)


def _explicit_dash_split(
    cell: ParadigmCellForm,
) -> tuple[Literal["suffix", "prefix"], tuple[str, ...], tuple[str, ...]] | None:
    """Extract ``(pos, stem, affix)`` from an explicit ``-`` boundary (ignoring ``+``)."""
    # Preserve explicit '-' while stripping stress and skipping compound '+' / other boundaries.
    other_boundaries = cell.morphological_boundary_tokens - {"-"}
    tokens: list[str] = []
    for tok in cell.segments:
        if tok == "-":
            tokens.append("-")
            continue
        if tok in other_boundaries:
            continue
        cleaned = strip_stress_marks(tok)
        if cleaned:
            tokens.append(cleaned)
    if "-" not in tokens:
        return None

    # Prefer rightmost '-' when it detaches a 1..3-segment suffix from a >=2-segment stem.
    ridx = len(tokens) - 1 - tokens[::-1].index("-")
    right_suf = tuple(t for t in tokens[ridx + 1 :] if t != "-")
    left_stem = tuple(t for t in tokens[:ridx] if t != "-")
    if 1 <= len(right_suf) <= 3 and len(left_stem) >= 2:
        return ("suffix", left_stem, right_suf)

    # Otherwise check leftmost '-' for a 1..3-segment prefix on a >=2-segment stem.
    lidx = tokens.index("-")
    left_pre = tuple(t for t in tokens[:lidx] if t != "-")
    right_stem = tuple(t for t in tokens[lidx + 1 :] if t != "-")
    if 1 <= len(left_pre) <= 3 and len(right_stem) >= 2:
        return ("prefix", right_stem, left_pre)

    return None


def _select_citation_cell(paradigm: LexemeParadigm) -> ParadigmCellForm:
    for cell in paradigm.cells:
        if cell.is_citation:
            return cell
    if paradigm.citation_form_id is not None:
        for cell in paradigm.cells:
            if cell.cell_form_id == paradigm.citation_form_id:
                return cell
    return paradigm.cells[0]


def _lcp_len(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def _lcs_len(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[len(a) - 1 - i] == b[len(b) - 1 - i]:
        i += 1
    return i


def _match_commutation_rule(
    cit_segs: tuple[str, ...],
    cell_segs: tuple[str, ...],
    rule: _CommutationRule,
) -> tuple[bool, tuple[str, ...], tuple[str, ...]] | None:
    """Apply ``(pos, cit_aff, cell_aff)`` to ``(cit_segs, cell_segs)``.

    Returns ``(is_exact_stem_match, cit_stem, cell_stem)`` if the stripped stems
    have equal length (>= 2) and match everywhere except at most the single edge
    segment adjacent to the affix; otherwise returns ``None``.
    """
    pos, cit_aff, cell_aff = rule
    k_cit = len(cit_aff)
    k_cell = len(cell_aff)
    if pos == "suffix":
        if len(cit_segs) - k_cit < 2 or len(cell_segs) - k_cell < 2:
            return None
        if k_cit > 0 and cit_segs[-k_cit:] != cit_aff:
            return None
        if k_cell > 0 and cell_segs[-k_cell:] != cell_aff:
            return None
        cit_stem = cit_segs[:-k_cit] if k_cit > 0 else cit_segs
        cell_stem = cell_segs[:-k_cell] if k_cell > 0 else cell_segs
        if len(cit_stem) != len(cell_stem):
            return None
        if cit_stem == cell_stem:
            return (True, cit_stem, cell_stem)
        if cit_stem[:-1] == cell_stem[:-1]:
            return (False, cit_stem, cell_stem)
        return None

    # prefix
    if len(cit_segs) - k_cit < 2 or len(cell_segs) - k_cell < 2:
        return None
    if k_cit > 0 and cit_segs[:k_cit] != cit_aff:
        return None
    if k_cell > 0 and cell_segs[:k_cell] != cell_aff:
        return None
    cit_stem = cit_segs[k_cit:] if k_cit > 0 else cit_segs
    cell_stem = cell_segs[k_cell:] if k_cell > 0 else cell_segs
    if len(cit_stem) != len(cell_stem):
        return None
    if cit_stem == cell_stem:
        return (True, cit_stem, cell_stem)
    if cit_stem[1:] == cell_stem[1:]:
        return (False, cit_stem, cell_stem)
    return None


def _learn_cell_affixes_mdl(
    variety_id: str,
    paradigms: Sequence[LexemeParadigm],
) -> tuple[
    dict[str, LearnedCellAffix],
    dict[tuple[str, str], tuple[str, ...]],
    dict[tuple[str, str, str], tuple[Literal["suffix", "prefix", "none"], tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
]:
    """Learn multi-class, allomorph-aware ``(cit_affix, cell_affix)`` commutation rules via MDL.

    Returns:
      - ``learned``: summary ``LearnedCellAffix`` per ``cell_id``
      - ``stems``: per-``(concept_id, cell_id)`` stripped stem (best consensus)
      - ``paired_stems``: per-``(concept_id, cit_cell_id, ob_cell_id)`` tuple of
        ``(affix_pos, cit_stem, ob_stem, ob_affix_segments)``
    """
    # Group rows by (cit_cell_id, cell_id) so distinct inflectional classes with
    # different citation cells never pollute one another's affix learning.
    by_pair: dict[
        tuple[str, str],
        list[
            tuple[
                str,
                tuple[str, ...],
                tuple[str, ...],
                tuple[Literal["suffix", "prefix"], tuple[str, ...], tuple[str, ...]] | None,
                tuple[Literal["suffix", "prefix"], tuple[str, ...], tuple[str, ...]] | None,
            ]
        ],
    ] = defaultdict(list)
    by_cell_total: Counter[str] = Counter()
    explicit_cell_affixes: dict[str, Counter[tuple[Literal["suffix", "prefix"], tuple[str, ...]]]] = defaultdict(Counter)

    for p in paradigms:
        cit = _select_citation_cell(p)
        cit_segs = _phonetic(cit)
        cit_dash = _explicit_dash_split(cit)
        if cit_dash is not None:
            explicit_cell_affixes[cit.cell_id][(cit_dash[0], cit_dash[2])] += 1
        for cell in p.cells:
            by_cell_total[cell.cell_id] += 1
            cell_segs = _phonetic(cell)
            cell_dash = _explicit_dash_split(cell)
            if cell_dash is not None:
                explicit_cell_affixes[cell.cell_id][(cell_dash[0], cell_dash[2])] += 1
            by_pair[(cit.cell_id, cell.cell_id)].append(
                (p.concept_id, cit_segs, cell_segs, cit_dash, cell_dash)
            )

    paired_stems: dict[
        tuple[str, str, str],
        tuple[Literal["suffix", "prefix", "none"], tuple[str, ...], tuple[str, ...], tuple[str, ...]],
    ] = {}
    stems: dict[tuple[str, str], tuple[str, ...]] = {}
    # Track best LearnedCellAffix candidate per cell_id across classes.
    cell_best_summary: dict[str, tuple[float, Literal["suffix", "prefix", "none"], tuple[str, ...], int]] = {}
    # Also accumulate citation affix hits discovered via commutation pairs.
    cit_affix_votes: dict[str, Counter[tuple[Literal["suffix", "prefix"], tuple[str, ...]]]] = defaultdict(Counter)
    ob_affix_votes: dict[str, Counter[tuple[Literal["suffix", "prefix"], tuple[str, ...]]]] = defaultdict(Counter)
    ob_bits_saved: dict[str, float] = defaultdict(float)

    for (cit_cell_id, cell_id), rows in sorted(by_pair.items()):
        if cell_id == cit_cell_id:
            for cid, cit_segs, _cell_segs, cit_dash, _cell_dash in rows:
                stems[(cid, cell_id)] = cit_dash[1] if cit_dash is not None else cit_segs
            continue

        # 1. Collect explicit-'-'-seeded commutation pairs and general commutation candidates.
        explicit_rule_counts: Counter[_CommutationRule] = Counter()
        cand_exact_cids: dict[_CommutationRule, set[str]] = defaultdict(set)
        cand_all_cids: dict[_CommutationRule, set[str]] = defaultdict(set)

        for cid, cit_segs, cell_segs, cit_dash, cell_dash in rows:
            # Explicit '-' seeding (when both or one side carries explicit '-').
            if cit_dash is not None and cell_dash is not None and cit_dash[0] == cell_dash[0]:
                pos = cit_dash[0]
                c_stem, c_aff = cit_dash[1], cit_dash[2]
                o_stem, o_aff = cell_dash[1], cell_dash[2]
                if len(c_stem) == len(o_stem) and (
                    c_stem == o_stem
                    or (pos == "suffix" and c_stem[:-1] == o_stem[:-1])
                    or (pos == "prefix" and c_stem[1:] == o_stem[1:])
                ):
                    rule: _CommutationRule = (pos, c_aff, o_aff)
                    explicit_rule_counts[rule] += 1
                    cand_all_cids[rule].add(cid)
                    if c_stem == o_stem:
                        cand_exact_cids[rule].add(cid)
            elif cit_dash is not None:
                pos, c_stem, c_aff = cit_dash
                if pos == "suffix" and 0 <= len(cell_segs) - len(c_stem) <= 3:
                    o_stem = cell_segs[: len(c_stem)]
                    o_aff = cell_segs[len(c_stem) :]
                    if len(o_stem) == len(c_stem) and (o_stem == c_stem or o_stem[:-1] == c_stem[:-1]):
                        rule = ("suffix", c_aff, o_aff)
                        explicit_rule_counts[rule] += 1
                        cand_all_cids[rule].add(cid)
                        if o_stem == c_stem:
                            cand_exact_cids[rule].add(cid)
                elif pos == "prefix" and 0 <= len(cell_segs) - len(c_stem) <= 3:
                    k_o = len(cell_segs) - len(c_stem)
                    o_aff = cell_segs[:k_o]
                    o_stem = cell_segs[k_o:]
                    if len(o_stem) == len(c_stem) and (o_stem == c_stem or o_stem[1:] == c_stem[1:]):
                        rule = ("prefix", c_aff, o_aff)
                        explicit_rule_counts[rule] += 1
                        cand_all_cids[rule].add(cid)
                        if o_stem == c_stem:
                            cand_exact_cids[rule].add(cid)
            elif cell_dash is not None:
                pos, o_stem, o_aff = cell_dash
                if pos == "suffix" and 0 <= len(cit_segs) - len(o_stem) <= 3:
                    c_stem = cit_segs[: len(o_stem)]
                    c_aff = cit_segs[len(o_stem) :]
                    if len(c_stem) == len(o_stem) and (c_stem == o_stem or c_stem[:-1] == o_stem[:-1]):
                        rule = ("suffix", c_aff, o_aff)
                        explicit_rule_counts[rule] += 1
                        cand_all_cids[rule].add(cid)
                        if c_stem == o_stem:
                            cand_exact_cids[rule].add(cid)
                elif pos == "prefix" and 0 <= len(cit_segs) - len(o_stem) <= 3:
                    k_c = len(cit_segs) - len(o_stem)
                    c_aff = cit_segs[:k_c]
                    c_stem = cit_segs[k_c:]
                    if len(c_stem) == len(o_stem) and (c_stem == o_stem or c_stem[1:] == o_stem[1:]):
                        rule = ("prefix", c_aff, o_aff)
                        explicit_rule_counts[rule] += 1
                        cand_all_cids[rule].add(cid)
                        if c_stem == o_stem:
                            cand_exact_cids[rule].add(cid)

            if cit_segs == cell_segs:
                continue

            # General suffix commutation candidates (length 0..3 each, stem >= 2).
            lcp = _lcp_len(cit_segs, cell_segs)
            for stem_len in (lcp, lcp + 1):
                if stem_len < 2 or stem_len > len(cit_segs) or stem_len > len(cell_segs):
                    continue
                c_aff = cit_segs[stem_len:]
                o_aff = cell_segs[stem_len:]
                if len(c_aff) <= 3 and len(o_aff) <= 3 and (c_aff or o_aff):
                    rule = ("suffix", c_aff, o_aff)
                    cand_all_cids[rule].add(cid)
                    if stem_len == lcp:
                        cand_exact_cids[rule].add(cid)

            # General prefix commutation candidates (length 0..3 each, stem >= 2).
            lcs = _lcs_len(cit_segs, cell_segs)
            for stem_len in (lcs, lcs + 1):
                if stem_len < 2 or stem_len > len(cit_segs) or stem_len > len(cell_segs):
                    continue
                c_aff = cit_segs[: len(cit_segs) - stem_len]
                o_aff = cell_segs[: len(cell_segs) - stem_len]
                if len(c_aff) <= 3 and len(o_aff) <= 3 and (c_aff or o_aff):
                    rule = ("prefix", c_aff, o_aff)
                    cand_all_cids[rule].add(cid)
                    if stem_len == lcs:
                        cand_exact_cids[rule].add(cid)

        # 2. Prune non-explicit stem-eating over-segmentations (e.g. ("t", "da") when ("", "a") covers more).
        valid_rules: list[_CommutationRule] = []
        for rule, all_cids in cand_all_cids.items():
            if len(all_cids) < 2 and explicit_rule_counts[rule] < 2:
                continue
            pos, c_aff, o_aff = rule
            is_explicit = explicit_rule_counts[rule] >= 2
            if not is_explicit:
                # Reject non-explicit candidates with zero exact stem matches unless overwhelmingly frequent.
                if len(cand_exact_cids[rule]) == 0 and len(all_cids) < 4:
                    continue
                # Check trimmed inner sub-pair to prevent absorbing an alternating stem segment into the affix.
                sub_rule: _CommutationRule | None = None
                if pos == "suffix" and len(c_aff) >= 1 and len(o_aff) >= 1:
                    sub_c, sub_o = c_aff[1:], o_aff[1:]
                    if sub_c or sub_o:
                        sub_rule = ("suffix", sub_c, sub_o)
                elif pos == "prefix" and len(c_aff) >= 1 and len(o_aff) >= 1:
                    sub_c, sub_o = c_aff[:-1], o_aff[:-1]
                    if sub_c or sub_o:
                        sub_rule = ("prefix", sub_c, sub_o)
                if sub_rule is not None and sub_rule in cand_all_cids:
                    sub_all = cand_all_cids[sub_rule]
                    sub_exact = cand_exact_cids[sub_rule]
                    # Bare-stem alternation guard: e.g. ("t", "da") vs ("", "a")
                    if (
                        len(c_aff) == 1
                        and len(o_aff) >= 2
                        and c_aff[0] != o_aff[0]
                        and len(sub_all) > len(all_cids)
                    ):
                        continue
                    # General stem-segment eating guard: if trimmed sub-pair covers strictly
                    # more exact stems AND covers every exact stem of the longer rule.
                    if len(sub_exact) > len(cand_exact_cids[rule]) and cand_exact_cids[rule].issubset(sub_all):
                        continue
            valid_rules.append(rule)

        # 3. Greedy MDL multi-allomorph selection (multiple allomorph pairs allowed per (cit_cell, cell)
        # when each saves positive MDL bits across >= 2 uncovered lexemes).
        selected_rules: list[_CommutationRule] = []
        uncovered_cids = {cid for cid, *_ in rows}
        # Reserve rows that have an exact match under any candidate so shorter alt-only
        # rules cannot steal C-final stems from an exact C-final allomorph (e.g. (-ed,-at) vs (-d,-t)).
        exact_owners: dict[str, set[_CommutationRule]] = defaultdict(set)
        for rule in valid_rules:
            for cid in cand_exact_cids[rule]:
                exact_owners[cid].add(rule)

        pair_bits_saved_total = 0.0
        while len(selected_rules) < 6 and uncovered_cids:
            best_rule: _CommutationRule | None = None
            best_key: tuple[float, int, float, int] | None = None
            best_cover: set[str] = set()
            best_bits = 0.0

            for rule in valid_rules:
                if rule in selected_rules:
                    continue
                pos, c_aff, o_aff = rule
                k_eff = len(c_aff) + len(o_aff)
                if k_eff == 0:
                    continue
                exact_uncov = cand_exact_cids[rule] & uncovered_cids
                # Alt matches only count uncovered rows that aren't exact-owned by another unselected rule.
                alt_uncov = {
                    cid
                    for cid in (cand_all_cids[rule] & uncovered_cids) - exact_uncov
                    if not (exact_owners.get(cid, set()) - set(selected_rules))
                }
                cover = exact_uncov | alt_uncov
                if len(cover) < 2 and explicit_rule_counts[rule] < 2:
                    continue
                bits_saved = len(cover) * k_eff * 4.5 - (k_eff * 4.5 + 2.0)
                if bits_saved <= 0.0:
                    continue
                eff_cov = len(exact_uncov) + 0.85 * len(alt_uncov)
                score_key = (
                    eff_cov,
                    1 if explicit_rule_counts[rule] >= 2 else 0,
                    bits_saved,
                    -len(c_aff),
                )
                if best_key is None or score_key > best_key:
                    best_key = score_key
                    best_rule = rule
                    best_cover = cover
                    best_bits = bits_saved

            if best_rule is None:
                break
            selected_rules.append(best_rule)
            uncovered_cids -= best_cover
            pair_bits_saved_total += best_bits

        # 4. Strip stems for every row in this (cit_cell_id, cell_id) pair.
        for cid, cit_segs, cell_segs, cit_dash, cell_dash in rows:
            chosen_pos: Literal["suffix", "prefix", "none"] = "none"
            chosen_c_stem = cit_dash[1] if cit_dash is not None else cit_segs
            chosen_o_stem = cell_dash[1] if cell_dash is not None else cell_segs
            chosen_o_aff: tuple[str, ...] = cell_dash[2] if cell_dash is not None else ()
            chosen_c_aff: tuple[str, ...] = cit_dash[2] if cit_dash is not None else ()

            # Priority 1: Both forms have explicit '-' on the same side with aligned stems.
            if (
                cit_dash is not None
                and cell_dash is not None
                and cit_dash[0] == cell_dash[0]
                and len(cit_dash[1]) == len(cell_dash[1])
                and (
                    cit_dash[1] == cell_dash[1]
                    or (cit_dash[0] == "suffix" and cit_dash[1][:-1] == cell_dash[1][:-1])
                    or (cit_dash[0] == "prefix" and cit_dash[1][1:] == cell_dash[1][1:])
                )
            ):
                chosen_pos = cit_dash[0]
                chosen_c_stem, chosen_c_aff = cit_dash[1], cit_dash[2]
                chosen_o_stem, chosen_o_aff = cell_dash[1], cell_dash[2]
            else:
                # Priority 2: Best matching selected commutation rule (preferring exact stem match,
                # explicit-'-' consistency, then selection order).
                best_app: tuple[int, int, int, Literal["suffix", "prefix"], tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None = None
                for r_idx, rule in enumerate(selected_rules):
                    res = _match_commutation_rule(cit_segs, cell_segs, rule)
                    if res is None:
                        continue
                    is_exact, c_stem, o_stem = res
                    pos, c_aff, o_aff = rule
                    dash_agree = 0
                    if cit_dash is not None and cit_dash[0] == pos and cit_dash[2] == c_aff:
                        dash_agree += 1
                    if cell_dash is not None and cell_dash[0] == pos and cell_dash[2] == o_aff:
                        dash_agree += 1
                    cand_app = (
                        1 if is_exact else 0,
                        dash_agree,
                        -r_idx,
                        pos,
                        c_stem,
                        o_stem,
                        c_aff,
                        o_aff,
                    )
                    if best_app is None or cand_app[:3] > best_app[:3]:
                        best_app = cand_app

                if best_app is not None:
                    _, _, _, chosen_pos, chosen_c_stem, chosen_o_stem, chosen_c_aff, chosen_o_aff = best_app
                elif cit_dash is not None and cell_dash is None:
                    # Single-side explicit '-' on citation form; check if oblique has 0..3 segment affix on same stem.
                    pos, c_stem, c_aff = cit_dash
                    if pos == "suffix" and 0 <= len(cell_segs) - len(c_stem) <= 3:
                        o_stem = cell_segs[: len(c_stem)]
                        if len(o_stem) == len(c_stem) and (o_stem == c_stem or o_stem[:-1] == c_stem[:-1]):
                            chosen_pos = "suffix"
                            chosen_c_stem, chosen_c_aff = c_stem, c_aff
                            chosen_o_stem, chosen_o_aff = o_stem, cell_segs[len(c_stem) :]
                    elif pos == "prefix" and 0 <= len(cell_segs) - len(c_stem) <= 3:
                        k_o = len(cell_segs) - len(c_stem)
                        o_stem = cell_segs[k_o:]
                        if len(o_stem) == len(c_stem) and (o_stem == c_stem or o_stem[1:] == c_stem[1:]):
                            chosen_pos = "prefix"
                            chosen_c_stem, chosen_c_aff = c_stem, c_aff
                            chosen_o_stem, chosen_o_aff = o_stem, cell_segs[:k_o]
                elif cell_dash is not None and cit_dash is None:
                    pos, o_stem, o_aff = cell_dash
                    if pos == "suffix" and 0 <= len(cit_segs) - len(o_stem) <= 3:
                        c_stem = cit_segs[: len(o_stem)]
                        if len(c_stem) == len(o_stem) and (c_stem == o_stem or c_stem[:-1] == o_stem[:-1]):
                            chosen_pos = "suffix"
                            chosen_c_stem, chosen_c_aff = c_stem, cit_segs[len(o_stem) :]
                            chosen_o_stem, chosen_o_aff = o_stem, o_aff
                    elif pos == "prefix" and 0 <= len(cit_segs) - len(o_stem) <= 3:
                        k_c = len(cit_segs) - len(o_stem)
                        c_stem = cit_segs[k_c:]
                        if len(c_stem) == len(o_stem) and (c_stem == o_stem or c_stem[1:] == o_stem[1:]):
                            chosen_pos = "prefix"
                            chosen_c_stem, chosen_c_aff = c_stem, cit_segs[:k_c]
                            chosen_o_stem, chosen_o_aff = o_stem, o_aff

            paired_stems[(cid, cit_cell_id, cell_id)] = (
                chosen_pos,
                chosen_c_stem,
                chosen_o_stem,
                chosen_o_aff,
            )
            stems[(cid, cell_id)] = chosen_o_stem
            if chosen_pos != "none":
                if chosen_o_aff:
                    ob_affix_votes[cell_id][(chosen_pos, chosen_o_aff)] += 1
                if chosen_c_aff:
                    cit_affix_votes[cit_cell_id][(chosen_pos, chosen_c_aff)] += 1
        ob_bits_saved[cell_id] += pair_bits_saved_total

    # Build summary LearnedCellAffix per cell_id for API/report compatibility.
    learned: dict[str, LearnedCellAffix] = {}
    for cell_id, total in sorted(by_cell_total.items()):
        votes: Counter[tuple[Literal["suffix", "prefix"], tuple[str, ...]]] = Counter()
        votes.update(ob_affix_votes.get(cell_id, ()))
        if not votes:
            votes.update(cit_affix_votes.get(cell_id, ()))
        if not votes:
            votes.update(explicit_cell_affixes.get(cell_id, ()))
        if votes:
            (best_pos, best_affix), best_match = votes.most_common(1)[0]
            bits = ob_bits_saved.get(cell_id, 0.0)
            if bits <= 0.0 and best_match >= 2:
                k = len(best_affix)
                bits = max(0.0, best_match * k * 4.5 - (k * 4.5 + 2.0))
            learned[cell_id] = LearnedCellAffix(
                variety_id=variety_id,
                cell_id=cell_id,
                affix_position=best_pos,
                affix_segments=best_affix,
                matched_lexeme_count=min(best_match, total),
                total_lexeme_count=total,
                mdl_bits_saved=round(max(0.0, bits), 3),
            )
        else:
            learned[cell_id] = LearnedCellAffix(
                variety_id=variety_id,
                cell_id=cell_id,
                affix_position="none",
                affix_segments=(),
                matched_lexeme_count=0,
                total_lexeme_count=total,
                mdl_bits_saved=0.0,
            )

    return learned, stems, paired_stems


def _binomial_log_bayes_factor(alt_count: int, non_alt_count: int) -> float:
    """Compute exact log Bayes factor comparing structured alternation vs. random noise (p0=0.05).

    Strictly requires ``non_alt_count >= 1`` (a 100% 1-to-1 bijection with
    ``non_alt_count == 0`` is NEVER a Sturtevant neutralization split).
    """
    n = alt_count + non_alt_count
    if n == 0 or alt_count == 0 or non_alt_count == 0:
        return 0.0
    p_hat = max(1e-6, min(1.0 - 1e-6, alt_count / float(n)))
    p0 = 0.05
    ll1 = alt_count * math.log(p_hat) + non_alt_count * math.log(1.0 - p_hat)
    ll0 = alt_count * math.log(p0) + non_alt_count * math.log(1.0 - p0)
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
        learned, _stems, paired_stems = _learn_cell_affixes_mdl(vid, v_paradigms)
        all_affixes.extend(learned.values())

        # Collect paired cell-level observations keyed by (pos_label, cit_cell_id, ob_cell_id).
        # Each entry: (concept_id, cit_edge, ob_edge, sample_str, vowel_env)
        cell_obs: dict[
            tuple[Literal["stem_final", "stem_initial"], str, str],
            list[tuple[str, str, str, str, bool]],
        ] = defaultdict(list)

        for p in v_paradigms:
            cit = _select_citation_cell(p)
            for cell in p.cells:
                if cell.cell_id == cit.cell_id:
                    continue
                pair_info = paired_stems.get((p.concept_id, cit.cell_id, cell.cell_id))
                if pair_info is None:
                    continue
                aff_pos, cit_stem, ob_stem, ob_aff = pair_info
                if len(cit_stem) < 2 or len(ob_stem) != len(cit_stem):
                    continue
                sample_str = f"{p.concept_id}: {''.join(cit_stem)} ~ {''.join(_phonetic(cell))}"
                if ob_stem[:-1] == cit_stem[:-1] and aff_pos != "prefix":
                    vowel_init = bool(ob_aff and is_vowel_segment(ob_aff[0]))
                    cell_obs[("stem_final", cit.cell_id, cell.cell_id)].append(
                        (p.concept_id, cit_stem[-1], ob_stem[-1], sample_str, vowel_init)
                    )
                if ob_stem[1:] == cit_stem[1:] and aff_pos != "suffix":
                    vowel_fin = bool(ob_aff and is_vowel_segment(ob_aff[-1]))
                    cell_obs[("stem_initial", cit.cell_id, cell.cell_id)].append(
                        (p.concept_id, cit_stem[0], ob_stem[0], sample_str, vowel_fin)
                    )

        # Invariant cell-edge filter: reject any ob_seg that is constant on >= 80%
        # of lexemes in that (pos_label, cit_cell_id, ob_cell_id) cell pair
        # (prevents unstripped invariant cell suffixes/prefixes like -k/-h/-t/-d
        # from ever emitting a spurious Sturtevant signal).
        invariant_edges: dict[tuple[Literal["stem_final", "stem_initial"], str, str], set[str]] = {}
        for cell_key, rows in cell_obs.items():
            total_cell = len(rows)
            if total_cell >= 4:
                edge_counts = Counter(ob_edge for _, _, ob_edge, _, _ in rows)
                invariant_edges[cell_key] = {
                    seg
                    for seg, cnt in edge_counts.items()
                    if (cnt / float(total_cell)) >= 0.80
                }
            else:
                invariant_edges[cell_key] = set()

        # Evaluate paired cell-level Sturtevant splits:
        # For each (pos_label, cit_cell_id, cit_seg, ob_seg), aggregate ONLY over
        # oblique cells in which `ob_seg` actually alternates with `cit_seg` AND is NOT
        # an invariant cell-edge residue, and evaluate non-alternating lexemes strictly
        # within those SAME oblique cell(s) so cross-cell / cross-class pooling is impossible.
        by_class_pair: dict[
            tuple[Literal["stem_final", "stem_initial"], str, str, str],
            set[str],
        ] = defaultdict(set)
        for (pos_label, cit_cid, ob_cid), rows in cell_obs.items():
            inv_set = invariant_edges[(pos_label, cit_cid, ob_cid)]
            for _cid, cit_seg, ob_seg, _sample, _venv in rows:
                if ob_seg != cit_seg and ob_seg not in inv_set:
                    by_class_pair[(pos_label, cit_cid, cit_seg, ob_seg)].add(ob_cid)

        # Deduplicate across distinct cit_cell_ids by keeping the strongest signal per
        # (pos_label, cit_seg, ob_seg) for this variety.
        best_signal_by_key: dict[
            tuple[Literal["stem_final", "stem_initial"], str, str],
            InternalReconstructionSignal,
        ] = {}

        for (pos_label, cit_cid, cit_seg, ob_seg), active_ob_cells in sorted(by_class_pair.items()):
            # Gather per-lexeme observations restricted strictly to active_ob_cells!
            lexeme_alt_samples: dict[str, str] = {}
            lexeme_non_alt: set[str] = set()
            for ob_cid in sorted(active_ob_cells):
                for cid, row_cit, row_ob, sample_str, _venv in cell_obs[(pos_label, cit_cid, ob_cid)]:
                    if row_cit != cit_seg:
                        continue
                    if row_ob == ob_seg:
                        lexeme_alt_samples.setdefault(cid, sample_str)
                    elif row_ob == cit_seg:
                        lexeme_non_alt.add(cid)

            # A lexeme that alternates in at least one active cell is alternating;
            # non-alternating lexemes are invariant across those same active cells.
            non_alt_cids = sorted(lexeme_non_alt - set(lexeme_alt_samples))
            alt_cids = sorted(lexeme_alt_samples)
            n_alt = len(alt_cids)
            n_non = len(non_alt_cids)

            # Strict Sturtevant's Paradox gate: MUST have >= 2 alternating lexemes AND
            # >= 1 non-alternating lexeme in the SAME oblique cell(s)!
            if n_alt < 2 or n_non < 1:
                continue

            total_n = n_alt + n_non
            p_val = _fisher_exact_two_sided(0, total_n, n_alt, n_non)
            word_fin = pos_label == "stem_final"
            nat_fwd = log_naturalness_prior(ob_seg, cit_seg, word_final=word_fin)
            nat_rev = log_naturalness_prior(cit_seg, ob_seg, word_final=word_fin)
            lbf = _binomial_log_bayes_factor(n_alt, n_non) + round((nat_fwd - nat_rev), 4)
            if feature_distance(ob_seg, cit_seg) > 0.55 and p_val > 0.05:
                continue
            if round(p_val, 8) > 0.10 and round(lbf, 4) < 3.0:
                continue

            env_desc = (
                "stem-final / word-final neutralization in citation form vs oblique preservation"
                if pos_label == "stem_final"
                else "stem-initial neutralization in citation form vs prefixed oblique preservation"
            )
            direction_text = (
                f"Sturtevant's Paradox: {n_alt} lexemes alternate {cit_seg} (citation) ~ {ob_seg} (oblique) "
                f"while {n_non} lexemes remain invariant {cit_seg} ~ {cit_seg} -> "
                f"proves neutralization *{ob_seg} > {cit_seg} ({pos_label}), recovering underlying *{ob_seg} "
                f"(Fisher p={p_val:.4g}, LBF={lbf:.2f})."
            )
            sig = InternalReconstructionSignal(
                variety_id=vid,
                position=pos_label,
                neutralized_segment=cit_seg,
                alternating_segment=ob_seg,
                proposed_underlying_segment=ob_seg,
                environment_description=env_desc,
                alternating_concept_ids=tuple(alt_cids),
                non_alternating_concept_ids=tuple(non_alt_cids),
                alternating_count=n_alt,
                non_alternating_count=n_non,
                fisher_p_value=round(p_val, 8),
                log_bayes_factor=round(lbf, 4),
                directionality_evidence=direction_text,
                sample_paradigms=tuple(lexeme_alt_samples[cid] for cid in alt_cids[:6]),
            )
            sig_key = (pos_label, cit_seg, ob_seg)
            prev = best_signal_by_key.get(sig_key)
            if prev is None or (sig.fisher_p_value, -sig.log_bayes_factor) < (
                prev.fisher_p_value,
                -prev.log_bayes_factor,
            ):
                best_signal_by_key[sig_key] = sig

        all_signals.extend(best_signal_by_key.values())

    all_signals.sort(
        key=lambda s: (s.fisher_p_value, -s.log_bayes_factor, s.variety_id, s.alternating_segment)
    )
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
