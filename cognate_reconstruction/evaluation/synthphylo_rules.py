"""Polytomy-aware branch rule matching, relative chronology & 28-feature BIPA distance.

Zero runtime dependency on ``conlang_cognate_generation`` or ``scipy``: implements
exact Kuhn–Munkres / Jonker–Volgenant Hungarian bipartite matching, tie-adjusted
Kendall's tau-b, and a self-contained 28-feature BIPA phonological distance metric.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
import json
import logging
import math
import re
import statistics
from typing import Any, Literal
import unicodedata

from pydantic import Field

from cognate_reconstruction.alignment.correspondence_sets import (
    BUILTIN_IPA_NATURAL_CLASSES,
)
from cognate_reconstruction.evaluation.metrics import (
    align as levenshtein_align,
    normalized_edit_distance,
)
from cognate_reconstruction.ingestion.synthphylo import (
    SynthPhyloBranchRule,
    SynthPhyloProtoForm,
    SynthPhyloRuleExtensionRecord,
    SynthPhyloSimulationEvent,
    SynthPhyloTruthBundle,
)
from cognate_reconstruction.phonology.features import (
    BUILTIN_BIPA_NATURAL_CLASSES,
    PRIMARY_STRESS_MARK,
    SECONDARY_STRESS_MARK,
    apply_stress_mark,
    has_stress_mark,
    is_tone_token,
    is_vowel_segment,
    normalize_stress_spacing_in_dsl,
    segment_matches_features,
    strip_stress_from_segment,
    strip_stress_from_segments,
    strip_stress_marks,
)
from cognate_reconstruction.phonology.prosody import (
    DEFAULT_SYLLABLE_GRAMMAR,
    SyllableGrammar,
    analyze_prosodic_word,
    normalize_stress_to_nucleus,
)
from cognate_reconstruction.phonology.tonal import (
    ToneConstraintConfig,
    extract_nucleus_docked_tones,
    identify_affix_token_roles,
    is_chao_tone_token,
    reconcile_and_constrain_tones,
    serialize_bare_with_docked_tones,
)
from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    is_stress_shift_dsl,
    is_stress_shift_rule,
    is_syllable_grammar_dsl,
    is_syllable_grammar_rule,
)
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    NonEmptyStr,
    WorkbenchModel,
)
from cognate_reconstruction.schemas.forward import (
    ForwardFormStep,
    ForwardRuleOperation,
    ParsedForwardRule,
)

_LOGGER = logging.getLogger(__name__)
_STATIC_BUILTIN_CLASS_MEMBERS: dict[str, frozenset[str]] = {
    cls_def.class_id: frozenset(cls_def.members)
    for cls_def in BUILTIN_IPA_NATURAL_CLASSES
}

ALL_RULE_OPERATIONS: tuple[str, ...] = (
    "substitute",
    "delete",
    "epenthesis",
    "coalesce",
    "split",
    "metathesis",
    "compensatory_lengthening",
    "vowel_harmony",
    "tonogenesis_coda",
    "registrogenesis_onset",
)

_GAP_LITERALS: frozenset[str] = frozenset({"Ø", "∅", "0", ""})
_CHAO_SUPERSCRIPTS: dict[str, int] = {"¹": 1, "²": 2, "³": 3, "⁴": 4, "⁵": 5}
_CHAO_BARS: dict[str, int] = {"˩": 1, "˨": 2, "˧": 3, "˦": 4, "˥": 5}
_CLASS_REF_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")


# ---------------------------------------------------------------------------
# 1. Pure-Python Exact Hungarian Matching & Kendall's tau-b (Zero scipy)
# ---------------------------------------------------------------------------


def hungarian_max_weight_matching(
    weights: Sequence[Sequence[float]],
) -> list[tuple[int, int, float]]:
    """Solve rectangular maximum-weight bipartite matching exactly in O(n^3) pure Python.

    Uses the Jonker–Volgenant / Kuhn–Munkres shortest-augmenting-path formulation
    over a padded square non-negative cost matrix. Returns matched ``(row, col, weight)``
    triples sorted by ``row`` for all original ``row < n_rows`` and ``col < n_cols``.
    """
    n_rows = len(weights)
    if n_rows == 0:
        return []
    n_cols = len(weights[0])
    if n_cols == 0:
        return []
    for row in weights:
        if len(row) != n_cols:
            raise ValueError("weights matrix must be rectangular")

    size = max(n_rows, n_cols)
    max_w = max(
        0.0,
        max(float(val) for row in weights for val in row),
    )
    # Build 1-indexed square cost matrix to minimize: cost = max_w - weight >= 0
    cost: list[list[float]] = [[max_w] * (size + 1) for _ in range(size + 1)]
    for i in range(n_rows):
        for j in range(n_cols):
            cost[i + 1][j + 1] = max_w - float(weights[i][j])

    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)

    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, size + 1):
                if not used[j]:
                    cur = cost[i0][j] - u[i0] - v[j]
                    if cur < minv[j] - 1e-15:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta - 1e-15:
                        delta = minv[j]
                        j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col: dict[int, int] = {}
    for j in range(1, size + 1):
        if p[j] != 0:
            row_to_col[p[j] - 1] = j - 1

    matched: list[tuple[int, int, float]] = []
    for r in range(n_rows):
        c = row_to_col.get(r)
        if c is not None and c < n_cols:
            matched.append((r, c, float(weights[r][c])))
    return matched


def kendall_tau_b(
    x: Sequence[float],
    y: Sequence[float],
) -> float | None:
    """Compute exact tie-adjusted Kendall's tau-b in pure Python (zero scipy)."""
    if len(x) != len(y):
        raise ValueError("kendall_tau_b inputs must have equal length")
    n = len(x)
    if n < 2:
        return None
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                ties_x += 1
                ties_y += 1
            elif dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                concordant += 1
            else:
                discordant += 1
    n0 = n * (n - 1) // 2
    denom_sq = (n0 - ties_x) * (n0 - ties_y)
    if denom_sq <= 0:
        return None
    return (concordant - discordant) / math.sqrt(denom_sq)


# ---------------------------------------------------------------------------
# 2. Self-Contained 28-Feature BIPA Phonological Distance
# ---------------------------------------------------------------------------

_VOWEL_BASES: dict[str, tuple[str, str, str, str, str]] = {
    # symbol: (high, low, back, round, tense)
    "i": ("+", "-", "-", "-", "+"),
    "y": ("+", "-", "-", "+", "+"),
    "ɨ": ("+", "-", "0", "-", "+"),
    "ʉ": ("+", "-", "0", "+", "+"),
    "ɯ": ("+", "-", "+", "-", "+"),
    "u": ("+", "-", "+", "+", "+"),
    "ɪ": ("+", "-", "-", "-", "-"),
    "ʏ": ("+", "-", "-", "+", "-"),
    "ʊ": ("+", "-", "+", "+", "-"),
    "e": ("-", "-", "-", "-", "+"),
    "ø": ("-", "-", "-", "+", "+"),
    "ɘ": ("-", "-", "0", "-", "+"),
    "ɵ": ("-", "-", "0", "+", "+"),
    "ɤ": ("-", "-", "+", "-", "+"),
    "o": ("-", "-", "+", "+", "+"),
    "ə": ("-", "-", "0", "-", "-"),
    "ɛ": ("-", "-", "-", "-", "-"),
    "œ": ("-", "-", "-", "+", "-"),
    "ɜ": ("-", "-", "0", "-", "-"),
    "ɞ": ("-", "-", "0", "+", "-"),
    "ʌ": ("-", "-", "+", "-", "-"),
    "ɔ": ("-", "-", "+", "+", "-"),
    "æ": ("-", "+", "-", "-", "-"),
    "ɐ": ("-", "+", "0", "-", "-"),
    "a": ("-", "+", "-", "-", "+"),
    "ɶ": ("-", "+", "-", "+", "+"),
    "ɑ": ("-", "+", "+", "-", "+"),
    "ɒ": ("-", "+", "+", "+", "+"),
}

_CONSONANT_BASES: dict[str, dict[str, str]] = {
    # Stops
    "p": {"labial": "+", "continuant": "-", "voice": "-", "sonorant": "-"},
    "b": {"labial": "+", "continuant": "-", "voice": "+", "sonorant": "-"},
    "t": {"coronal": "+", "anterior": "+", "continuant": "-", "voice": "-", "sonorant": "-"},
    "d": {"coronal": "+", "anterior": "+", "continuant": "-", "voice": "+", "sonorant": "-"},
    "ʈ": {"coronal": "+", "anterior": "-", "continuant": "-", "voice": "-", "sonorant": "-"},
    "ɖ": {"coronal": "+", "anterior": "-", "continuant": "-", "voice": "+", "sonorant": "-"},
    "c": {"coronal": "+", "dorsal": "+", "high": "+", "continuant": "-", "voice": "-", "sonorant": "-"},
    "ɟ": {"coronal": "+", "dorsal": "+", "high": "+", "continuant": "-", "voice": "+", "sonorant": "-"},
    "k": {"dorsal": "+", "high": "+", "continuant": "-", "voice": "-", "sonorant": "-"},
    "g": {"dorsal": "+", "high": "+", "continuant": "-", "voice": "+", "sonorant": "-"},
    "ɡ": {"dorsal": "+", "high": "+", "continuant": "-", "voice": "+", "sonorant": "-"},
    "q": {"dorsal": "+", "high": "-", "back": "+", "continuant": "-", "voice": "-", "sonorant": "-"},
    "ɢ": {"dorsal": "+", "high": "-", "back": "+", "continuant": "-", "voice": "+", "sonorant": "-"},
    "ʔ": {"consonantal": "-", "constricted_glottis": "+", "continuant": "-", "voice": "-", "sonorant": "-"},
    # Affricates
    "ts": {"coronal": "+", "anterior": "+", "continuant": "-", "delayed_release": "+", "strident": "+", "voice": "-", "sonorant": "-"},
    "dz": {"coronal": "+", "anterior": "+", "continuant": "-", "delayed_release": "+", "strident": "+", "voice": "+", "sonorant": "-"},
    "tʃ": {"coronal": "+", "anterior": "-", "continuant": "-", "delayed_release": "+", "strident": "+", "voice": "-", "sonorant": "-"},
    "dʒ": {"coronal": "+", "anterior": "-", "continuant": "-", "delayed_release": "+", "strident": "+", "voice": "+", "sonorant": "-"},
    "tɕ": {"coronal": "+", "anterior": "-", "high": "+", "continuant": "-", "delayed_release": "+", "strident": "+", "voice": "-", "sonorant": "-"},
    "dʑ": {"coronal": "+", "anterior": "-", "high": "+", "continuant": "-", "delayed_release": "+", "strident": "+", "voice": "+", "sonorant": "-"},
    "pf": {"labial": "+", "labiodental": "+", "continuant": "-", "delayed_release": "+", "voice": "-", "sonorant": "-"},
    # Fricatives
    "ɸ": {"labial": "+", "continuant": "+", "voice": "-", "sonorant": "-"},
    "β": {"labial": "+", "continuant": "+", "voice": "+", "sonorant": "-"},
    "f": {"labial": "+", "labiodental": "+", "continuant": "+", "strident": "+", "voice": "-", "sonorant": "-"},
    "v": {"labial": "+", "labiodental": "+", "continuant": "+", "strident": "+", "voice": "+", "sonorant": "-"},
    "θ": {"coronal": "+", "anterior": "+", "distributed": "+", "continuant": "+", "strident": "-", "voice": "-", "sonorant": "-"},
    "ð": {"coronal": "+", "anterior": "+", "distributed": "+", "continuant": "+", "strident": "-", "voice": "+", "sonorant": "-"},
    "s": {"coronal": "+", "anterior": "+", "continuant": "+", "strident": "+", "voice": "-", "sonorant": "-"},
    "z": {"coronal": "+", "anterior": "+", "continuant": "+", "strident": "+", "voice": "+", "sonorant": "-"},
    "ʃ": {"coronal": "+", "anterior": "-", "continuant": "+", "strident": "+", "voice": "-", "sonorant": "-"},
    "ʒ": {"coronal": "+", "anterior": "-", "continuant": "+", "strident": "+", "voice": "+", "sonorant": "-"},
    "ʂ": {"coronal": "+", "anterior": "-", "distributed": "-", "continuant": "+", "strident": "+", "voice": "-", "sonorant": "-"},
    "ʐ": {"coronal": "+", "anterior": "-", "distributed": "-", "continuant": "+", "strident": "+", "voice": "+", "sonorant": "-"},
    "ɕ": {"coronal": "+", "anterior": "-", "high": "+", "continuant": "+", "strident": "+", "voice": "-", "sonorant": "-"},
    "ʑ": {"coronal": "+", "anterior": "-", "high": "+", "continuant": "+", "strident": "+", "voice": "+", "sonorant": "-"},
    "ç": {"coronal": "+", "dorsal": "+", "high": "+", "continuant": "+", "voice": "-", "sonorant": "-"},
    "ʝ": {"coronal": "+", "dorsal": "+", "high": "+", "continuant": "+", "voice": "+", "sonorant": "-"},
    "x": {"dorsal": "+", "high": "+", "continuant": "+", "voice": "-", "sonorant": "-"},
    "ɣ": {"dorsal": "+", "high": "+", "continuant": "+", "voice": "+", "sonorant": "-"},
    "χ": {"dorsal": "+", "high": "-", "back": "+", "continuant": "+", "voice": "-", "sonorant": "-"},
    "ʁ": {"dorsal": "+", "high": "-", "back": "+", "continuant": "+", "voice": "+", "sonorant": "-"},
    "ħ": {"pharyngeal": "+", "continuant": "+", "voice": "-", "sonorant": "-"},
    "ʕ": {"pharyngeal": "+", "continuant": "+", "voice": "+", "sonorant": "-"},
    "h": {"consonantal": "-", "spread_glottis": "+", "continuant": "+", "voice": "-", "sonorant": "-"},
    "ɦ": {"consonantal": "-", "spread_glottis": "+", "continuant": "+", "voice": "+", "sonorant": "-"},
    "ɬ": {"coronal": "+", "lateral": "+", "continuant": "+", "voice": "-", "sonorant": "-"},
    "ɮ": {"coronal": "+", "lateral": "+", "continuant": "+", "voice": "+", "sonorant": "-"},
    # Nasals
    "m": {"labial": "+", "nasal": "+", "continuant": "-", "voice": "+", "sonorant": "+"},
    "ɱ": {"labial": "+", "labiodental": "+", "nasal": "+", "continuant": "-", "voice": "+", "sonorant": "+"},
    "n": {"coronal": "+", "anterior": "+", "nasal": "+", "continuant": "-", "voice": "+", "sonorant": "+"},
    "ɳ": {"coronal": "+", "anterior": "-", "nasal": "+", "continuant": "-", "voice": "+", "sonorant": "+"},
    "ɲ": {"coronal": "+", "dorsal": "+", "high": "+", "nasal": "+", "continuant": "-", "voice": "+", "sonorant": "+"},
    "ŋ": {"dorsal": "+", "high": "+", "nasal": "+", "continuant": "-", "voice": "+", "sonorant": "+"},
    "ɴ": {"dorsal": "+", "high": "-", "back": "+", "nasal": "+", "continuant": "-", "voice": "+", "sonorant": "+"},
    # Liquids & Glides
    "l": {"coronal": "+", "anterior": "+", "lateral": "+", "continuant": "+", "voice": "+", "sonorant": "+"},
    "ɭ": {"coronal": "+", "anterior": "-", "lateral": "+", "continuant": "+", "voice": "+", "sonorant": "+"},
    "ʎ": {"coronal": "+", "dorsal": "+", "high": "+", "lateral": "+", "continuant": "+", "voice": "+", "sonorant": "+"},
    "r": {"coronal": "+", "anterior": "+", "continuant": "+", "voice": "+", "sonorant": "+", "trill": "+"},
    "ɾ": {"coronal": "+", "anterior": "+", "continuant": "+", "voice": "+", "sonorant": "+", "tap": "+"},
    "ɽ": {"coronal": "+", "anterior": "-", "continuant": "+", "voice": "+", "sonorant": "+", "tap": "+"},
    "ɹ": {"coronal": "+", "anterior": "+", "continuant": "+", "voice": "+", "sonorant": "+"},
    "ɻ": {"coronal": "+", "anterior": "-", "continuant": "+", "voice": "+", "sonorant": "+"},
    "ʀ": {"dorsal": "+", "back": "+", "continuant": "+", "voice": "+", "sonorant": "+", "trill": "+"},
    "j": {"consonantal": "-", "coronal": "+", "dorsal": "+", "high": "+", "continuant": "+", "voice": "+", "sonorant": "+"},
    "w": {"consonantal": "-", "labial": "+", "round": "+", "dorsal": "+", "high": "+", "back": "+", "continuant": "+", "voice": "+", "sonorant": "+"},
    "ɥ": {"consonantal": "-", "labial": "+", "round": "+", "coronal": "+", "dorsal": "+", "high": "+", "continuant": "+", "voice": "+", "sonorant": "+"},
    "ʋ": {"consonantal": "-", "labial": "+", "labiodental": "+", "continuant": "+", "voice": "+", "sonorant": "+"},
    "ɰ": {"consonantal": "-", "dorsal": "+", "high": "+", "back": "+", "continuant": "+", "voice": "+", "sonorant": "+"},
    # Implosives
    "ɓ": {"labial": "+", "continuant": "-", "voice": "+", "sonorant": "-", "implosive": "+"},
    "ɗ": {"coronal": "+", "anterior": "+", "continuant": "-", "voice": "+", "sonorant": "-", "implosive": "+"},
    "ɠ": {"dorsal": "+", "high": "+", "continuant": "-", "voice": "+", "sonorant": "-", "implosive": "+"},
}

_FEATURE_KEYS: tuple[str, ...] = (
    "syllabic",
    "consonantal",
    "sonorant",
    "continuant",
    "delayed_release",
    "lateral",
    "nasal",
    "strident",
    "voice",
    "spread_glottis",
    "constricted_glottis",
    "labial",
    "round",
    "labiodental",
    "coronal",
    "anterior",
    "distributed",
    "dorsal",
    "high",
    "low",
    "back",
    "tense",
    "long",
    "implosive",
    "click",
    "trill",
    "tap",
    "pharyngeal",
)


def _is_chao_tone(token: str) -> bool:
    return bool(token) and all(ch in _CHAO_SUPERSCRIPTS or ch in _CHAO_BARS for ch in token)


def _chao_levels(token: str) -> tuple[int, ...]:
    out: list[int] = []
    for ch in token:
        if ch in _CHAO_SUPERSCRIPTS:
            out.append(_CHAO_SUPERSCRIPTS[ch])
        elif ch in _CHAO_BARS:
            out.append(_CHAO_BARS[ch])
    return tuple(out)


def _chao_tone_distance(left: str, right: str) -> float:
    l_lvls = _chao_levels(left)
    r_lvls = _chao_levels(right)
    if not l_lvls or not r_lvls:
        return 0.0 if left == right else 1.0
    l_start, l_end = l_lvls[0], l_lvls[-1]
    r_start, r_end = r_lvls[0], r_lvls[-1]
    l_mean = sum(l_lvls) / len(l_lvls)
    r_mean = sum(r_lvls) / len(r_lvls)
    dist = (abs(l_start - r_start) + abs(l_end - r_end) + abs(l_mean - r_mean)) / 12.0
    return min(1.0, dist)


def segment_feature_vector(token: str) -> dict[str, str]:
    """Derive a 28-feature ternary BIPA dictionary for a canonical IPA segment token."""
    tok = unicodedata.normalize("NFC", token)
    vec: dict[str, str] = {k: "-" for k in _FEATURE_KEYS}
    decomposed = unicodedata.normalize("NFD", tok)
    has_nasal_mark = "\u0303" in decomposed
    has_voiceless_mark = "\u0325" in decomposed or "\u030a" in decomposed
    has_voiced_mark = "\u032c" in decomposed
    has_breathy_mark = "\u0324" in decomposed or "ʱ" in tok
    has_creaky_mark = "\u0330" in decomposed or "ˀ" in tok
    has_long = "ː" in tok or "ˑ" in tok
    has_asp = "ʰ" in tok
    has_ej = "ʼ" in tok
    has_lab = "ʷ" in tok
    has_pal = "ʲ" in tok
    has_vel = "ˠ" in tok
    has_phar = "ˤ" in tok

    stripped = "".join(
        ch
        for ch in decomposed
        if unicodedata.category(ch) != "Mn"
        and ch not in "ːˑʰʱʲʷˠˤʼˀⁿˡᵐᵑᵊˈˌ"
    )
    stripped = unicodedata.normalize("NFC", stripped)
    # Remove tie bars in affricates like t͡ʃ -> tʃ
    stripped_no_tie = stripped.replace("\u0361", "").replace("\u035c", "")

    if stripped_no_tie in _VOWEL_BASES:
        hi, lo, bk, rd, tn = _VOWEL_BASES[stripped_no_tie]
        vec["syllabic"] = "+"
        vec["consonantal"] = "-"
        vec["sonorant"] = "+"
        vec["continuant"] = "+"
        vec["voice"] = "+"
        vec["high"] = hi
        vec["low"] = lo
        vec["back"] = bk
        vec["round"] = rd
        vec["tense"] = tn
    elif stripped_no_tie in _CONSONANT_BASES:
        vec["consonantal"] = "+"
        for k, v in _CONSONANT_BASES[stripped_no_tie].items():
            vec[k] = v
    elif stripped_no_tie and stripped_no_tie[0] in _VOWEL_BASES:
        hi, lo, bk, rd, tn = _VOWEL_BASES[stripped_no_tie[0]]
        vec["syllabic"] = "+"
        vec["consonantal"] = "-"
        vec["sonorant"] = "+"
        vec["continuant"] = "+"
        vec["voice"] = "+"
        vec["high"] = hi
        vec["low"] = lo
        vec["back"] = bk
        vec["round"] = rd
        vec["tense"] = tn
    elif stripped_no_tie and stripped_no_tie[0] in _CONSONANT_BASES:
        vec["consonantal"] = "+"
        for k, v in _CONSONANT_BASES[stripped_no_tie[0]].items():
            vec[k] = v

    if has_nasal_mark:
        vec["nasal"] = "+"
    if has_long:
        vec["long"] = "+"
    if has_asp or has_breathy_mark:
        vec["spread_glottis"] = "+"
    if has_ej or has_creaky_mark:
        vec["constricted_glottis"] = "+"
    if has_lab:
        vec["labial"] = "+"
        vec["round"] = "+"
    if has_pal:
        vec["coronal"] = "+"
        vec["high"] = "+"
    if has_vel:
        vec["dorsal"] = "+"
        vec["back"] = "+"
    if has_phar:
        vec["pharyngeal"] = "+"
    if has_voiceless_mark:
        vec["voice"] = "-"
    if has_voiced_mark:
        vec["voice"] = "+"
    return vec


def segment_feature_distance(left: str, right: str) -> float:
    """Compute normalized 28-feature BIPA distance in [0.0, 1.0]."""
    l_tok = unicodedata.normalize("NFC", left)
    r_tok = unicodedata.normalize("NFC", right)
    if l_tok == r_tok:
        return 0.0
    if _is_chao_tone(l_tok) and _is_chao_tone(r_tok):
        return _chao_tone_distance(l_tok, r_tok)
    if _is_chao_tone(l_tok) != _is_chao_tone(r_tok):
        return 1.0
    if l_tok in MORPHOLOGICAL_BOUNDARY_TOKENS or r_tok in MORPHOLOGICAL_BOUNDARY_TOKENS:
        return 1.0
    l_base, l_stress = strip_stress_from_segment(l_tok)
    r_base, r_stress = strip_stress_from_segment(r_tok)
    if l_base == r_base:
        return 0.05 if l_stress != r_stress else 0.0
    lv = segment_feature_vector(l_base)
    rv = segment_feature_vector(r_base)
    diffs = 0.0
    for k in _FEATURE_KEYS:
        if lv[k] != rv[k]:
            diffs += 0.5 if ("0" in (lv[k], rv[k])) else 1.0
    dist = diffs / len(_FEATURE_KEYS)
    if l_stress != r_stress:
        dist += 0.05
    return min(1.0, dist)


def feature_normalized_edit_distance(
    left: Sequence[str],
    right: Sequence[str],
) -> float:
    """Weighted 28-feature BIPA normalized edit distance in [0.0, 1.0]."""
    if not left and not right:
        return 0.0
    rows, cols = len(left), len(right)
    dp = [[0.0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(1, rows + 1):
        dp[i][0] = float(i)
    for j in range(1, cols + 1):
        dp[0][j] = float(j)
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            sub_cost = segment_feature_distance(left[i - 1], right[j - 1])
            dp[i][j] = min(
                dp[i - 1][j - 1] + sub_cost,
                dp[i - 1][j] + 1.0,
                dp[i][j - 1] + 1.0,
            )
    return dp[rows][cols] / max(rows, cols)


# ---------------------------------------------------------------------------
# 3. Rule Schemas & Change-Extension Matching (Axis 2)
# ---------------------------------------------------------------------------


class PrecisionRecallF1(WorkbenchModel):
    """Standard set-level precision, recall, F1, and TP/FP/FN counts."""

    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    true_positives: int = Field(default=0, ge=0)
    false_positives: int = Field(default=0, ge=0)
    false_negatives: int = Field(default=0, ge=0)


def compute_prf(tp: int, fp: int, fn: int) -> PrecisionRecallF1:
    """Compute PrecisionRecallF1 cleanly with well-defined zero-count behavior."""
    if tp == 0 and fp == 0 and fn == 0:
        return PrecisionRecallF1(
            precision=1.0, recall=1.0, f1=1.0, true_positives=0, false_positives=0, false_negatives=0
        )
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    denom = precision + recall
    f1 = (2.0 * precision * recall / denom) if (denom > 0 and tp > 0) else 0.0
    return PrecisionRecallF1(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
    )


class RuleFormChange(WorkbenchModel):
    """One atomic form transformation attributed to an inferred rule."""

    concept_id: NonEmptyStr
    before_tokens: tuple[NonEmptyStr, ...] = ()
    after_tokens: tuple[NonEmptyStr, ...] = ()
    source_segment: str = ""
    target_segment: str = ""


class InferredBranchRule(WorkbenchModel):
    """One ordered branch sound-change rule submitted by a reconstruction solver."""

    rule_id: NonEmptyStr
    parent_id: NonEmptyStr
    child_id: NonEmptyStr
    step_order: int = Field(ge=0)
    operation: Literal[
        "substitute",
        "delete",
        "epenthesis",
        "coalesce",
        "split",
        "metathesis",
        "compensatory_lengthening",
        "vowel_harmony",
        "tonogenesis_coda",
        "registrogenesis_onset",
    ] = "substitute"
    dsl: NonEmptyStr
    tier: NonEmptyStr = "segmental"
    target_symbols: tuple[NonEmptyStr, ...] = ()
    output_symbols: tuple[NonEmptyStr, ...] = ()
    affected_form_changes: tuple[RuleFormChange, ...] = ()
    referenced_class_ids: tuple[NonEmptyStr, ...] = ()
    natural_class_members: tuple[NonEmptyStr, ...] = ()


class MatchedRulePair(WorkbenchModel):
    """One Hungarian-matched ``(inferred_rule, true_rule)`` pair on a branch or compressed path."""

    inferred_rule_id: NonEmptyStr
    true_rule_id: NonEmptyStr
    inferred_branch: NonEmptyStr
    true_branch: NonEmptyStr
    true_operation: NonEmptyStr
    similarity: float = Field(ge=0.0, le=1.0)
    inferred_order: int = Field(ge=0)
    true_order: int = Field(ge=0)
    true_time_from_root_ky: float = Field(ge=0.0)
    natural_class_f1: float | None = Field(default=None, ge=0.0, le=1.0)


class CoalescedRuleMatch(WorkbenchModel):
    """One post-Hungarian coalesced truth-rule match (1-to-1, expanded, or rescued composite)."""

    true_rule_id: NonEmptyStr
    true_branch: NonEmptyStr
    inferred_branch: NonEmptyStr
    true_operation: NonEmptyStr
    constituent_rule_ids: tuple[NonEmptyStr, ...] = Field(min_length=1)
    constituent_branches: tuple[NonEmptyStr, ...] = Field(min_length=1)
    constituent_orders: tuple[int, ...] = Field(min_length=1)
    similarity: float = Field(ge=0.0, le=1.0)
    true_order: int = Field(ge=0)
    true_time_from_root_ky: float = Field(ge=0.0)
    was_rescued: bool = False
    was_expanded: bool = False


class RuleChronologyEvaluation(WorkbenchModel):
    """Axis 2 evaluation report: rule extension matching, chronology & forward derivation."""

    rule_extension_overall: PrecisionRecallF1
    per_operation: dict[NonEmptyStr, PrecisionRecallF1] = Field(default_factory=dict)
    natural_class_generalization_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    relative_order_precedence_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    relative_order_kendall_tau_b: float | None = Field(default=None, ge=-1.0, le=1.0)
    interacting_pair_count: int = Field(default=0, ge=0)
    matched_interacting_pair_count: int = Field(default=0, ge=0)
    concordant_interacting_pair_count: int = Field(default=0, ge=0)
    forward_leaf_exact_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    forward_leaf_token_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    forward_leaf_feature_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    matched_rules: tuple[MatchedRulePair, ...] = ()
    inferred_to_true_rule_map: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)
    true_rule_time_map: dict[NonEmptyStr, float] = Field(default_factory=dict)
    unparseable_rule_errors: dict[NonEmptyStr, str] = Field(default_factory=dict)
    n_truth_rules_unobservable_in_scope: int = Field(default=0, ge=0)
    # Additive post-Hungarian residual-absorption series-coalescing metrics
    coalesced_matched_truth_count: int = Field(default=0, ge=0)
    coalesced_inferred_unit_count: int = Field(default=0, ge=0)
    coalesced_extensional_precision: float = Field(default=0.0, ge=0.0, le=1.0)
    coalesced_extensional_recall: float = Field(default=0.0, ge=0.0, le=1.0)
    coalesced_extensional_f1: float = Field(default=0.0, ge=0.0, le=1.0)
    series_generalization_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    coalesced_ordering_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    coalesced_ordering_kendall_tau_b: float | None = Field(default=None, ge=-1.0, le=1.0)
    coalesced_matched_interacting_pair_count: int = Field(default=0, ge=0)
    coalesced_concordant_interacting_pair_count: int = Field(default=0, ge=0)
    coalesced_matches: tuple[CoalescedRuleMatch, ...] = ()
    coalesced_inferred_to_true_rule_map: dict[NonEmptyStr, NonEmptyStr] = Field(
        default_factory=dict
    )
    # Additive loan-stratified commuting rule-pair diagnostics (not folded into RelOrderAcc)
    loan_stratified_commuting_pair_count: int = Field(default=0, ge=0)
    matched_loan_stratified_commuting_pair_count: int = Field(default=0, ge=0)
    concordant_loan_stratified_commuting_pair_count: int = Field(default=0, ge=0)
    loan_stratified_ordering_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    loan_stratified_commuting_pairs: tuple[NonEmptyStr, ...] = ()


# ---------------------------------------------------------------------------
# 4. Lightweight 10-Op DSL Parser & Extension Extractor
# ---------------------------------------------------------------------------


def _build_class_catalog(truth: SynthPhyloTruthBundle) -> dict[str, frozenset[str]]:
    catalog: dict[str, set[str]] = {}
    for cls_def in BUILTIN_IPA_NATURAL_CLASSES:
        catalog[cls_def.class_id] = set(cls_def.members)
    # Convenient single-letter shorthands commonly used in linguistic DSL rules
    catalog.setdefault("V", set(catalog.get("VOWEL", ())))
    catalog.setdefault("C", set(catalog.get("CONSONANT", ())))
    if truth.full_phoneme_classes is not None:
        for cls_def in truth.full_phoneme_classes.resolved_classes():
            catalog[cls_def.class_id] = set(cls_def.members)
    return {k: frozenset(v) for k, v in catalog.items()}


def is_stress_bookkeeper_rule(rule: InferredBranchRule) -> bool:
    """Return True iff ``rule`` is a syllable-tier ``STRESS > ...`` or ``SYLLABLE_GRAMMAR > ...`` directive."""
    return (
        rule.tier == "syllable"
        or is_stress_shift_dsl(rule.dsl)
        or is_syllable_grammar_dsl(rule.dsl)
    )


def _extract_slot_anchor_and_atom(
    atom: str,
) -> tuple[str, str, tuple[str, ...]]:
    """Split optional ``@anchor[...]:`` prefix and ``[+feat, @anchor[...]]`` suffix from a DSL token."""
    text = atom.strip()
    anchor = "any"
    m_pref = re.match(r"^@([a-zA-Z_]+(?::[a-zA-Z_]+)?)(?:\[[^\]]+\])?:(.+)$", text)
    if m_pref:
        raw_a = m_pref.group(1).strip().lower()
        anchor = raw_a.split(":", 1)[1] if raw_a.startswith("syllable_type:") else raw_a
        text = m_pref.group(2).strip()
    feats: list[str] = []
    if text.endswith("]") and "[" in text:
        lb = text.index("[")
        inner = text[lb + 1 : -1]
        text = text[:lb].strip()
        for part in inner.split(","):
            p = part.strip()
            if not p:
                continue
            if p.startswith("@"):
                raw_a = p[1:].split("[", 1)[0].strip().lower()
                anchor = raw_a.split(":", 1)[1] if raw_a.startswith("syllable_type:") else raw_a
            else:
                feats.append(p)
    if text == f"{PRIMARY_STRESS_MARK}V":
        text = "V"
        anchor = "stressed"
    return text, anchor, tuple(feats)


def _expand_dsl_atom(atom: str, catalog: Mapping[str, frozenset[str]]) -> frozenset[str]:
    text, _anchor, feats = _extract_slot_anchor_and_atom(atom)
    if not text or text in _GAP_LITERALS:
        return frozenset()
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1]
        out: set[str] = set()
        for part in inner.split(","):
            p = part.strip()
            if p.startswith("$"):
                out.update(catalog.get(p[1:], ()))
            elif p:
                out.add(strip_stress_marks(p))
        expanded: frozenset[str] = frozenset(out)
    elif text.startswith("$"):
        expanded = catalog.get(text[1:], frozenset())
    elif text in ("V", "C") and text in catalog:
        expanded = catalog[text]
    else:
        expanded = frozenset({strip_stress_marks(text)})
    if feats and expanded:
        try:
            expanded = frozenset(
                seg for seg in expanded if segment_matches_features(seg, feats)
            )
        except ValueError:
            pass
    return expanded


def _tokenize_dsl_expr(expr: str) -> list[str]:
    """Split a DSL side like ``'{p, t} a'`` or ``'$VOWEL[@stressed] _ #'`` preserving braces/brackets."""
    expr = normalize_stress_spacing_in_dsl(expr)
    tokens: list[str] = []
    buf: list[str] = []
    brace_depth = 0
    bracket_depth = 0
    for ch in expr.strip():
        if ch == "{":
            brace_depth += 1
            buf.append(ch)
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
            buf.append(ch)
        elif ch == "[":
            bracket_depth += 1
            buf.append(ch)
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
            buf.append(ch)
        elif ch.isspace() and brace_depth == 0 and bracket_depth == 0:
            if buf:
                tokens.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


def _parse_dsl_parts(
    dsl: str,
    catalog: Mapping[str, frozenset[str]],
) -> tuple[
    list[frozenset[str]],
    list[str],
    list[frozenset[str]],
    list[frozenset[str]],
    bool,
    bool,
]:
    """Parse ``LHS > RHS / LEFT _ RIGHT`` into (lhs_slots, rhs_raw, left_ctx, right_ctx, word_init, word_final)."""
    (
        lhs_slots,
        rhs_tokens,
        left_ctx,
        right_ctx,
        word_initial,
        word_final,
        _env_anchor,
        _lhs_anchors,
        _left_anchors,
        _right_anchors,
    ) = _parse_dsl_parts_with_prosody(dsl, catalog)
    return lhs_slots, rhs_tokens, left_ctx, right_ctx, word_initial, word_final


_STANDALONE_ENV_ANCHOR_RE = re.compile(
    r"^@([a-zA-Z_]+(?::[a-zA-Z_]+)?)(?:\[[^\]]*\])?$"
)


def _parse_standalone_env_anchor(tok: str) -> str | None:
    """Return normalized standalone prosodic environment anchor, or None for prefixed token matchers.

    Accepts ``@<anchor>`` and ``@syllable_type:<anchor>`` (with optional trailing
    ``[key=val]`` grammar override brackets), while returning ``None`` for prefixed
    token matchers such as ``@coda:t``, ``@initial_syllable:a``, or ``@stressed:$VOWEL``.
    """
    m = _STANDALONE_ENV_ANCHOR_RE.match(tok.strip())
    if not m:
        return None
    raw_a = m.group(1).strip().lower()
    if ":" in raw_a:
        prefix, rest = raw_a.split(":", 1)
        if prefix == "syllable_type" and rest and ":" not in rest:
            return rest
        return None
    return raw_a


def _parse_dsl_parts_with_prosody(
    dsl: str,
    catalog: Mapping[str, frozenset[str]],
) -> tuple[
    list[frozenset[str]],
    list[str],
    list[frozenset[str]],
    list[frozenset[str]],
    bool,
    bool,
    str,
    list[str],
    list[str],
    list[str],
]:
    """Parse ``LHS > RHS / LEFT _ RIGHT`` preserving ``@stressed``/``@unstressed``/``@onset``/``@coda``."""
    main_part, env_part = (dsl.split("/", 1) + [""])[:2]
    if ">" in main_part:
        lhs_str, rhs_str = main_part.split(">", 1)
    else:
        lhs_str, rhs_str = main_part, ""
    rhs_clean = re.sub(r"\[\s*tier\s*=\s*[a-zA-Z_]+\s*\]", "", rhs_str.split("&", 1)[0]).strip()

    lhs_tokens = _tokenize_dsl_expr(lhs_str.strip())
    lhs_slots: list[frozenset[str]] = []
    lhs_anchors: list[str] = []
    for t in lhs_tokens:
        if t in _GAP_LITERALS:
            continue
        _stem, anc, _feats = _extract_slot_anchor_and_atom(t)
        lhs_slots.append(_expand_dsl_atom(t, catalog))
        lhs_anchors.append(anc)
    rhs_tokens = [t for t in _tokenize_dsl_expr(rhs_clean) if t not in _GAP_LITERALS]

    left_ctx: list[frozenset[str]] = []
    right_ctx: list[frozenset[str]] = []
    left_anchors: list[str] = []
    right_anchors: list[str] = []
    word_initial = False
    word_final = False
    env_anchor = "any"
    env_clean = re.sub(r"\[\s*tier\s*=\s*[a-zA-Z_]+\s*\]", "", env_part).strip()

    # Locate standalone focus '_' (outside brackets and class names).
    focus_idx: int | None = None
    in_bracket = 0
    for idx, ch in enumerate(env_clean):
        if ch == "[":
            in_bracket += 1
        elif ch == "]":
            in_bracket = max(0, in_bracket - 1)
        elif ch == "_" and in_bracket == 0:
            prev_ch = env_clean[idx - 1] if idx > 0 else " "
            next_ch = env_clean[idx + 1] if idx + 1 < len(env_clean) else " "
            if (prev_ch.isalnum() or prev_ch == ":") and (next_ch.isalnum() or next_ch == ":"):
                if not (
                    prev_ch in {"V", "C"}
                    and next_ch in {"V", "C"}
                    and (idx < 2 or env_clean[idx - 2].isspace())
                ):
                    continue
            focus_idx = idx
            break

    if focus_idx is not None:
        l_env = env_clean[:focus_idx]
        r_env = env_clean[focus_idx + 1 :]
        for tok in _tokenize_dsl_expr(l_env):
            if tok == "#":
                word_initial = True
            else:
                standalone_anc = _parse_standalone_env_anchor(tok)
                if standalone_anc is not None:
                    env_anchor = standalone_anc
                else:
                    _stem, anc, _feats = _extract_slot_anchor_and_atom(tok)
                    left_ctx.append(_expand_dsl_atom(tok, catalog))
                    left_anchors.append(anc)
        for tok in _tokenize_dsl_expr(r_env):
            if tok == "#":
                word_final = True
            else:
                standalone_anc = _parse_standalone_env_anchor(tok)
                if standalone_anc is not None:
                    env_anchor = standalone_anc
                else:
                    _stem, anc, _feats = _extract_slot_anchor_and_atom(tok)
                    right_ctx.append(_expand_dsl_atom(tok, catalog))
                    right_anchors.append(anc)
    elif env_clean:
        for tok in _tokenize_dsl_expr(env_clean):
            standalone_anc = _parse_standalone_env_anchor(tok)
            if standalone_anc is not None:
                env_anchor = standalone_anc
    return (
        lhs_slots,
        rhs_tokens,
        left_ctx,
        right_ctx,
        word_initial,
        word_final,
        env_anchor,
        lhs_anchors,
        left_anchors,
        right_anchors,
    )


def _matches_predicate(symbol: str, predicate: Mapping[str, str]) -> bool:
    if not predicate:
        return True
    vec = segment_feature_vector(symbol)
    for feat, expected in predicate.items():
        if vec.get(feat) != expected:
            return False
    return True


def _resolve_node_syllable_grammar(
    truth: SynthPhyloTruthBundle,
    node_id: str | None,
) -> SyllableGrammar | None:
    """Resolve ``SyllableGrammar`` for ``node_id`` from ``truth.proto_lexicons.node_syllable_grammars``."""
    if not node_id:
        return None
    gram_map = truth.proto_lexicons.node_syllable_grammars
    if not gram_map:
        return None
    raw = gram_map.get(node_id)
    if raw is None:
        stripped = truth.strip_family_prefix(node_id)
        raw = gram_map.get(stripped)
    if raw is None:
        return None
    return SyllableGrammar.from_mapping(raw)


def _resolve_branch_syllable_grammar(
    truth: SynthPhyloTruthBundle,
    branch_id: str | None,
    fallback_node_id: str | None = None,
) -> SyllableGrammar | None:
    """Resolve default ``SyllableGrammar`` for a directed true branch (e.g. ``'N05->L07'``)."""
    if branch_id and "->" in branch_id:
        parent_raw, child_raw = branch_id.split("->", 1)
        gram = _resolve_node_syllable_grammar(truth, parent_raw.strip())
        if gram is not None:
            return gram
        gram = _resolve_node_syllable_grammar(truth, child_raw.strip())
        if gram is not None:
            return gram
    return _resolve_node_syllable_grammar(truth, fallback_node_id)


def _normalize_node_tone_entry(
    raw: Sequence[str] | Mapping[str, str] | None,
) -> dict[str, str] | None:
    if not raw:
        return None
    if isinstance(raw, Mapping):
        cleaned = {str(k): str(v) for k, v in raw.items() if k and v}
        return cleaned or None
    cleaned_seq = {str(tok): str(tok) for tok in raw if tok}
    return cleaned_seq or None


def _resolve_node_tone_inventory(
    truth: SynthPhyloTruthBundle,
    node_id: str | None,
    *,
    node_tone_inventories: Mapping[str, Sequence[str] | Mapping[str, str]] | None = None,
) -> dict[str, str] | None:
    """Resolve ``tone_realization_map`` for ``node_id`` from overrides or ``truth.proto_lexicons``."""
    if not node_id:
        return None
    stripped = truth.strip_family_prefix(node_id)
    if node_tone_inventories:
        raw = node_tone_inventories.get(node_id)
        if raw is None:
            raw = node_tone_inventories.get(stripped)
        norm = _normalize_node_tone_entry(raw)
        if norm is not None:
            return norm
    tone_map = truth.proto_lexicons.node_tone_realizations
    if not tone_map:
        return None
    raw_truth = tone_map.get(node_id)
    if raw_truth is None:
        raw_truth = tone_map.get(stripped)
    return _normalize_node_tone_entry(raw_truth)


def _resolve_branch_tone_inventory(
    truth: SynthPhyloTruthBundle,
    branch_id: str | None,
    *,
    step_order: int | None = None,
    fallback_node_id: str | None = None,
    node_tone_inventories: Mapping[str, Sequence[str] | Mapping[str, str]] | None = None,
) -> dict[str, str] | None:
    """Resolve active ``tone_realization_map`` for a directed true branch (replaying mid-branch events when ``step_order`` is set)."""
    parent_raw: str | None = None
    child_raw: str | None = None
    if branch_id and "->" in branch_id:
        p_str, c_str = branch_id.split("->", 1)
        parent_raw = p_str.strip()
        child_raw = c_str.strip()

    if branch_id and step_order is not None:
        active_map: dict[str, str] | None = _resolve_node_tone_inventory(
            truth,
            parent_raw,
            node_tone_inventories=node_tone_inventories,
        )
        branch_tonal_events = [
            ev
            for ev in truth.events.events
            if ev.branch_id == branch_id
            and ev.event_kind in ("tonogenesis", "tone_drift")
            and ev.step_order <= step_order
        ]
        branch_tonal_events.sort(
            key=lambda e: (e.step_order, e.time_from_root_ky, e.event_id)
        )
        for ev in branch_tonal_events:
            details = ev.details or {}
            raw_json = details.get("tone_map_json")
            if isinstance(raw_json, str) and raw_json.strip():
                try:
                    parsed_map = json.loads(raw_json)
                except ValueError:
                    parsed_map = None
                if isinstance(parsed_map, Mapping):
                    active_map = {
                        str(k): str(v) for k, v in parsed_map.items() if k and v
                    }
        if active_map:
            return active_map

    # Prefer child's tone realization map when available (reflects post-tonogenesis/split
    # tones on the branch), falling back to parent / fallback_node_id (e.g. tonoexodus).
    for cand_node in (child_raw, parent_raw, fallback_node_id):
        resolved = _resolve_node_tone_inventory(
            truth,
            cand_node,
            node_tone_inventories=node_tone_inventories,
        )
        if resolved is not None:
            return resolved
    return None


_BASE_DETERMINISTIC_STRESS_POLICIES: frozenset[str] = frozenset(
    {"initial", "penultimate", "final", "weight_sensitive"}
)
_DETERMINISTIC_STRESS_POLICIES: frozenset[str] = (
    _BASE_DETERMINISTIC_STRESS_POLICIES
    | frozenset(f"{p}_polysyllabic" for p in _BASE_DETERMINISTIC_STRESS_POLICIES)
)
_SYLLABLE_GRAMMAR_DETAIL_KEYS: frozenset[str] = frozenset(
    {
        "max_onset",
        "max_coda",
        "allow_medial_glide",
        "medial_glide_only",
        "sonority_sequencing",
        "allow_s_appendix",
        "allow_initial_geminates",
        "allow_medial_liquid",
        "compound_boundary_opaque",
        "affix_boundary_transparent",
    }
)


def _normalize_deterministic_stress_policy(raw: str | None) -> str | None:
    """Return canonical deterministic stress policy or ``None`` for ``lexical``/``none``/missing."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    if cleaned in _DETERMINISTIC_STRESS_POLICIES:
        return cleaned
    return None


def _resolve_node_stress_policy(
    truth: SynthPhyloTruthBundle,
    node_id: str | None,
) -> str | None:
    """Resolve active deterministic stress policy for ``node_id`` from ``truth.proto_lexicons``."""
    if not node_id:
        return None
    stress_map = truth.proto_lexicons.node_stress_systems
    if not stress_map:
        return None
    raw = stress_map.get(node_id)
    if raw is None:
        raw = stress_map.get(truth.strip_family_prefix(node_id))
    return _normalize_deterministic_stress_policy(raw)


def _extract_prosody_stress_shift_target(
    ev: SynthPhyloSimulationEvent,
) -> str | None:
    """Return canonical target stress policy if ``ev`` is an actual stress-shift event, else ``None``."""
    details = ev.details or {}
    reason = str(details.get("reason") or "").strip().lower()
    if reason == "syllable_grammar_drift":
        return None
    raw_target = (
        details.get("reanalyzed_stress_system")
        or details.get("to_stress")
        or details.get("stress_system")
    )
    if not isinstance(raw_target, str) or not raw_target.strip():
        return None
    target_norm = raw_target.strip().lower()
    raw_prev = details.get("previous_stress_system") or details.get("from_stress")
    if isinstance(raw_prev, str) and raw_prev.strip():
        if raw_prev.strip().lower() == target_norm:
            return None
    return target_norm


def _apply_prosody_event_to_state(
    ev: SynthPhyloSimulationEvent,
    cur_grammar: SyllableGrammar,
    cur_stress_policy: str | None,
) -> tuple[SyllableGrammar, str | None, str | None]:
    """Update ``(cur_grammar, cur_stress_policy)`` from one ``prosody_shift``/``tone_loss`` event.

    Returns ``(new_grammar, new_deterministic_stress_policy, raw_new_stress_if_changed)``.
    """
    details = ev.details or {}
    gram_updates = {
        k: v
        for k, v in details.items()
        if k in _SYLLABLE_GRAMMAR_DETAIL_KEYS and v is not None
    }
    new_grammar = cur_grammar.with_overrides(gram_updates) if gram_updates else cur_grammar
    raw_stress = (
        details.get("reanalyzed_stress_system")
        or details.get("to_stress")
        or details.get("stress_system")
    )
    if isinstance(raw_stress, str) and raw_stress.strip():
        raw_clean = raw_stress.strip().lower()
        return new_grammar, _normalize_deterministic_stress_policy(raw_clean), raw_clean
    return new_grammar, cur_stress_policy, None


def _resolve_node_tone_constraint_config(
    truth: SynthPhyloTruthBundle,
    node_id: str | None,
) -> dict[str, Any] | None:
    """Resolve ``tone_constraint_config`` dict for ``node_id`` from ``truth.proto_lexicons``."""
    if not node_id:
        return None
    stripped = truth.strip_family_prefix(node_id)
    cfg_map = truth.proto_lexicons.node_tone_constraint_configs
    raw_cfg = cfg_map.get(node_id)
    if raw_cfg is None:
        raw_cfg = cfg_map.get(stripped)

    reg_map = truth.proto_lexicons.node_tone_regimes
    dom_map = truth.proto_lexicons.node_tone_domains
    raw_reg = reg_map.get(node_id) if reg_map else None
    if raw_reg is None and reg_map:
        raw_reg = reg_map.get(stripped)
    raw_dom = dom_map.get(node_id) if dom_map else None
    if raw_dom is None and dom_map:
        raw_dom = dom_map.get(stripped)

    if isinstance(raw_cfg, Mapping) and raw_cfg:
        out = dict(raw_cfg)
        if raw_reg and "tone_regime" not in out:
            out["tone_regime"] = raw_reg
        if raw_dom and "tone_domain" not in out:
            out["tone_domain"] = raw_dom
        if str(out.get("tone_regime", "")).strip().lower() == "atonal":
            return None
        return out

    # Legacy bundles without node_tone_constraint_configs: construct base config for tonal nodes.
    if isinstance(raw_reg, str) and raw_reg.strip().lower() in ("simple", "complex"):
        out_legacy: dict[str, Any] = {"tone_regime": raw_reg.strip().lower()}
        if isinstance(raw_dom, str) and raw_dom.strip():
            out_legacy["tone_domain"] = raw_dom.strip().lower()
        return out_legacy
    return None


_CHECKED_TONE_CFG_KEYS: frozenset[str] = frozenset(
    {
        "checked_tone_categories",
        "checked_opening_map",
        "checked_opening_chao_map",
        "checked_chao_tones",
    }
)


def _normalize_str_list_field(raw: Any) -> list[str]:
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [str(s).strip() for s in parsed if str(s).strip()]
            except ValueError:
                pass
        return [s.strip() for s in stripped.split(",") if s.strip()]
    if isinstance(raw, Iterable) and not isinstance(raw, (bytes, bytearray, Mapping)):
        return [str(s).strip() for s in raw if str(s).strip()]
    return []


def _normalize_str_map_field(raw: Any) -> dict[str, str] | None:
    if isinstance(raw, Mapping):
        return {str(k): str(v) for k, v in raw.items() if k and v}
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
        except ValueError:
            return None
        if isinstance(parsed, Mapping):
            return {str(k): str(v) for k, v in parsed.items() if k and v}
    return None


def _merge_tone_constraint_event_details(
    active_cfg: dict[str, Any] | None,
    ev: SynthPhyloSimulationEvent,
) -> dict[str, Any] | None:
    """Apply chronological ``tonogenesis``/``tone_drift``/``tone_loss``/``prosody_shift`` event details.

    Uses strict replace-not-union semantics on checked-tone fields
    (``checked_tone_categories``, ``checked_opening_map``, ``checked_opening_chao_map``,
    ``checked_chao_tones``) so stale pre-drift/pre-split entries never survive into
    later steps or shadow canonical fields via leftover ``*_json`` keys.
    """
    details = ev.details or {}
    if ev.event_kind == "tone_loss" or str(details.get("tone_regime", "")).strip().lower() == "atonal":
        return None

    updated: dict[str, Any] = dict(active_cfg) if active_cfg is not None else {}
    touched = False
    explicit_checked_replaced: set[str] = set()

    def _apply_cfg_snapshot(snap: Mapping[str, Any]) -> None:
        nonlocal touched
        for k, v in snap.items():
            if k in _CHECKED_TONE_CFG_KEYS:
                if k in ("checked_opening_map", "checked_opening_chao_map"):
                    norm_m = _normalize_str_map_field(v)
                    updated[k] = norm_m if norm_m is not None else {}
                else:
                    updated[k] = _normalize_str_list_field(v) if v is not None else []
                explicit_checked_replaced.add(k)
            else:
                updated[k] = v
        touched = True

    raw_cfg_json = details.get("tone_constraint_config_json")
    if isinstance(raw_cfg_json, str) and raw_cfg_json.strip():
        try:
            parsed_cfg = json.loads(raw_cfg_json)
        except ValueError:
            parsed_cfg = None
        if isinstance(parsed_cfg, Mapping):
            _apply_cfg_snapshot(parsed_cfg)
    raw_cfg_dict = details.get("tone_constraint_config")
    if isinstance(raw_cfg_dict, Mapping):
        _apply_cfg_snapshot(raw_cfg_dict)

    for key in (
        "float_dock_direction",
        "max_targets_per_tbu",
        "affix_tone_policy",
        "sandhi_regime",
        "allow_contour_on_checked",
        "minor_presyllable_neutral",
        "tone_domain",
        "tone_regime",
    ):
        if key in details and details[key] is not None:
            updated[key] = details[key]
            touched = True

    # Replace-not-union updates for checked-tone fields and their *_json shadow keys.
    if "checked_tone_categories" in details and details["checked_tone_categories"] is not None:
        updated["checked_tone_categories"] = _normalize_str_list_field(
            details["checked_tone_categories"]
        )
        explicit_checked_replaced.add("checked_tone_categories")
        touched = True
    elif (
        "checked_tone_categories_json" in details
        and details["checked_tone_categories_json"] is not None
    ):
        updated["checked_tone_categories"] = _normalize_str_list_field(
            details["checked_tone_categories_json"]
        )
        explicit_checked_replaced.add("checked_tone_categories")
        touched = True

    if "checked_opening_map" in details and details["checked_opening_map"] is not None:
        norm_om = _normalize_str_map_field(details["checked_opening_map"])
        if norm_om is not None:
            updated["checked_opening_map"] = norm_om
            explicit_checked_replaced.add("checked_opening_map")
            touched = True
    elif (
        "checked_opening_map_json" in details
        and details["checked_opening_map_json"] is not None
    ):
        norm_om = _normalize_str_map_field(details["checked_opening_map_json"])
        if norm_om is not None:
            updated["checked_opening_map"] = norm_om
            explicit_checked_replaced.add("checked_opening_map")
            touched = True

    if (
        "checked_opening_chao_map" in details
        and details["checked_opening_chao_map"] is not None
    ):
        norm_ocm = _normalize_str_map_field(details["checked_opening_chao_map"])
        if norm_ocm is not None:
            updated["checked_opening_chao_map"] = norm_ocm
            explicit_checked_replaced.add("checked_opening_chao_map")
            touched = True
    elif (
        "checked_opening_chao_map_json" in details
        and details["checked_opening_chao_map_json"] is not None
    ):
        norm_ocm = _normalize_str_map_field(details["checked_opening_chao_map_json"])
        if norm_ocm is not None:
            updated["checked_opening_chao_map"] = norm_ocm
            explicit_checked_replaced.add("checked_opening_chao_map")
            touched = True

    if "checked_chao_tones" in details and details["checked_chao_tones"] is not None:
        updated["checked_chao_tones"] = _normalize_str_list_field(
            details["checked_chao_tones"]
        )
        explicit_checked_replaced.add("checked_chao_tones")
        touched = True

    # Drop stale *_json shadow keys whenever canonical checked keys were updated.
    for shadow_key, canon_key in (
        ("checked_tone_categories_json", "checked_tone_categories"),
        ("checked_opening_map_json", "checked_opening_map"),
        ("checked_opening_chao_map_json", "checked_opening_chao_map"),
    ):
        if canon_key in explicit_checked_replaced or canon_key in updated:
            updated.pop(shadow_key, None)

    # If tone_map_json or category-level checked fields changed without explicit new
    # Chao-level checked fields, replace stale Chao values by re-deriving (never union).
    ev_tone_map = _normalize_str_map_field(details.get("tone_map_json"))
    if ev_tone_map is None and isinstance(details.get("tone_map"), Mapping):
        ev_tone_map = _normalize_str_map_field(details.get("tone_map"))
    if ev_tone_map is not None or (
        explicit_checked_replaced & {"checked_tone_categories", "checked_opening_map"}
    ):
        if "checked_chao_tones" not in explicit_checked_replaced:
            if ev_tone_map is not None:
                cur_cc = updated.get("checked_tone_categories")
                if cur_cc is not None:
                    cc_list = _normalize_str_list_field(cur_cc)
                else:
                    cc_list = [
                        c
                        for c in ev_tone_map
                        if c == "D" or (c.startswith("D") and len(c) >= 2 and c[1:].isdigit())
                    ]
                new_cch: list[str] = []
                for c in cc_list:
                    ch = ev_tone_map.get(c)
                    if ch and ch not in new_cch:
                        new_cch.append(ch)
                updated["checked_chao_tones"] = new_cch
                touched = True
            elif "checked_chao_tones" in updated:
                updated["checked_chao_tones"] = []
                touched = True

        if "checked_opening_chao_map" not in explicit_checked_replaced:
            if ev_tone_map is not None:
                cur_om = updated.get("checked_opening_map")
                new_ocm: dict[str, str] = {}
                if isinstance(cur_om, Mapping):
                    for src_c, dst_c in cur_om.items():
                        if src_c in ev_tone_map and dst_c in ev_tone_map:
                            new_ocm[ev_tone_map[src_c]] = ev_tone_map[dst_c]
                updated["checked_opening_chao_map"] = new_ocm
                touched = True
            elif "checked_opening_chao_map" in updated:
                updated["checked_opening_chao_map"] = {}
                touched = True

    if not touched:
        return active_cfg
    if str(updated.get("tone_regime", "")).strip().lower() == "atonal":
        return None
    return updated


def _resolve_branch_tone_constraint_config(
    truth: SynthPhyloTruthBundle,
    branch_id: str | None,
    *,
    step_order: int | None = None,
    fallback_node_id: str | None = None,
) -> dict[str, Any] | None:
    """Resolve active ``tone_constraint_config`` for a branch (replaying chronological events by ``step_order``)."""
    parent_raw: str | None = None
    child_raw: str | None = None
    if branch_id and "->" in branch_id:
        p_str, c_str = branch_id.split("->", 1)
        parent_raw = p_str.strip()
        child_raw = c_str.strip()

    if branch_id is not None:
        active_cfg = _resolve_node_tone_constraint_config(truth, parent_raw)
        tonal_events = [
            ev
            for ev in truth.events.events
            if ev.branch_id == branch_id
            and ev.event_kind in ("tonogenesis", "tone_drift", "tone_loss", "prosody_shift")
            and (step_order is None or ev.step_order <= step_order)
        ]
        tonal_events.sort(
            key=lambda e: (e.step_order, e.time_from_root_ky, e.event_id)
        )
        for ev in tonal_events:
            active_cfg = _merge_tone_constraint_event_details(active_cfg, ev)
        if active_cfg is not None:
            return active_cfg
        if step_order is not None:
            parent_stripped = (
                truth.strip_family_prefix(parent_raw) if parent_raw else None
            )
            parent_known = bool(
                parent_raw
                and (
                    parent_raw in truth.proto_lexicons.node_tone_constraint_configs
                    or (
                        parent_stripped
                        and parent_stripped
                        in truth.proto_lexicons.node_tone_constraint_configs
                    )
                    or parent_raw in truth.proto_lexicons.node_tone_regimes
                    or (
                        parent_stripped
                        and parent_stripped in truth.proto_lexicons.node_tone_regimes
                    )
                )
            )
            if parent_known or tonal_events:
                return None

    for cand_node in (child_raw, parent_raw, fallback_node_id):
        resolved = _resolve_node_tone_constraint_config(truth, cand_node)
        if resolved is not None:
            return resolved
    return None


def _is_truth_rule_unobservable_in_scope(
    ext_rec: SynthPhyloRuleExtensionRecord | None,
) -> bool:
    """Return True iff ``ext_rec`` has citation scope recorded and 0 primary citation hits."""
    return (
        ext_rec is not None
        and ext_rec.citation_extension_triples is not None
        and len(ext_rec.citation_extension_triples) == 0
    )


def _build_forward_engine_for_catalog(
    catalog: Mapping[str, frozenset[str]],
    *,
    candidate_inventory: Iterable[str] | None = None,
    syllable_grammar: SyllableGrammar | None = None,
    tone_inventory: Sequence[str] | Mapping[str, str] | None = None,
    tone_constraint_config: Mapping[str, Any] | None = None,
) -> ForwardRuleEngine:
    """Build a ``ForwardRuleEngine`` threading custom/bundle ``$CLASS`` definitions from ``catalog``.

    Static fallback lists from ``BUILTIN_IPA_NATURAL_CLASSES`` are omitted when they were
    not overridden by bundle-specific ``full_phoneme_classes`` so ``ForwardRuleEngine``
    uses its compositional 28-feature ``BUILTIN_BIPA_NATURAL_CLASSES`` (covering modified
    BIPA tokens such as ``aː``, ``lʲ``, ``dʰ``).
    """
    phoneme_classes: dict[str, tuple[str, ...]] = {}
    for cid, members in catalog.items():
        if cid in ("V", "C"):
            continue
        if (
            cid in BUILTIN_BIPA_NATURAL_CLASSES
            and members == _STATIC_BUILTIN_CLASS_MEMBERS.get(cid)
        ):
            continue
        phoneme_classes[cid] = tuple(sorted(members))
    return ForwardRuleEngine(
        phoneme_classes=phoneme_classes,
        candidate_inventory=candidate_inventory,
        syllable_grammar=syllable_grammar,
        tone_inventory=tone_inventory,
        tone_constraint_config=tone_constraint_config,
    )


def _parse_dsl_with_forward_engine(
    engine: ForwardRuleEngine,
    dsl: str,
    operation: str,
    *,
    explicit_mapping: Mapping[str, str] | None = None,
    rule_id: str = "r1",
) -> tuple[ParsedForwardRule | None, str | None]:
    """Parse ``dsl`` directly with ``ForwardRuleEngine.parse`` (zero regex fallback)."""
    op_enum: ForwardRuleOperation | None = None
    if operation:
        try:
            op_enum = ForwardRuleOperation(operation.strip().lower())
        except ValueError:
            op_enum = None

    try:
        return engine.parse(dsl, operation=op_enum, rule_id=rule_id), None
    except ValueError as err:
        # Structured ground-truth rules with legacy class-to-braced projections
        # (e.g. `$VOICELESS_STOP > {b, d, g} / ...` accompanied by explicit_mapping)
        # can still be lowered deterministically to paired-brace DSL and executed by
        # ForwardRuleEngine without any bespoke regex applier.
        if explicit_mapping and ">" in dsl:
            items = sorted(explicit_mapping.items())
            lhs_braced = "{" + ", ".join(k for k, _ in items) + "}"
            rhs_braced = "{" + ", ".join(v for _, v in items) + "}"
            env_suffix = f" / {dsl.split('/', 1)[1].strip()}" if "/" in dsl else ""
            paired_dsl = f"{lhs_braced} > {rhs_braced}{env_suffix}"
            try:
                return engine.parse(paired_dsl, operation=op_enum, rule_id=rule_id), None
            except ValueError:
                pass
        _LOGGER.warning("Unparseable DSL rule %r (op=%s): %s", dsl, operation, err)
        return None, str(err)


def _is_tone_change_triple(triple: tuple[str, str, str]) -> bool:
    """Return True iff ``(concept_id, before, after)`` represents a tone-tier mutation."""
    _cid, bef, aft = triple
    bef_toks = [t for t in bef.split() if t not in _GAP_LITERALS]
    aft_toks = [t for t in aft.split() if t not in _GAP_LITERALS]
    if not bef_toks and not aft_toks:
        return False
    return all(is_tone_token(t) for t in (*bef_toks, *aft_toks))


def _select_dual_channel_true_ext(
    inferred_ext: frozenset[tuple[str, str, str]],
    true_seg_ext: frozenset[tuple[str, str, str]],
    true_tone_ext: frozenset[tuple[str, str, str]],
) -> frozenset[tuple[str, str, str]]:
    """Select segmental, tonal, or combined truth extension for dual-channel rules.

    Preserves 100% parity for purely segmental inferred rules (scored strictly against
    ``true_seg_ext``), scores purely tonal inferred rules against ``true_tone_ext``,
    and scores mixed segmental+tonal inferred rules against ``true_seg_ext | true_tone_ext``.
    """
    if not true_tone_ext or not inferred_ext:
        return true_seg_ext
    has_tone = any(_is_tone_change_triple(t) for t in inferred_ext)
    has_seg = any(not _is_tone_change_triple(t) for t in inferred_ext)
    if has_tone and has_seg:
        return true_seg_ext | true_tone_ext
    if has_tone:
        return true_tone_ext
    return true_seg_ext


@dataclass(frozen=True)
class _EffectiveTruthRulesAndExtensions:
    """Unified ground-truth rules, extensions, dual-channel tone extensions, and observability."""

    rules: tuple[SynthPhyloBranchRule, ...]
    rule_ext_by_branch_rule: dict[tuple[str, str], SynthPhyloRuleExtensionRecord]
    tone_ext_by_branch_rule: dict[tuple[str, str], frozenset[tuple[str, str, str]]]
    unobservable_true_keys: frozenset[tuple[str, str]]


def _derive_tone_drift_chao_map(
    ev: SynthPhyloSimulationEvent,
    prev_tmap: Mapping[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(chao_map, new_tmap)`` for one ``tone_drift`` event."""
    details = ev.details or {}
    parsed_new_tmap = _normalize_str_map_field(details.get("tone_map_json"))
    if parsed_new_tmap is None and isinstance(details.get("tone_map"), Mapping):
        parsed_new_tmap = _normalize_str_map_field(details.get("tone_map"))
    new_tmap: dict[str, str] = (
        dict(parsed_new_tmap) if parsed_new_tmap is not None else dict(prev_tmap)
    )

    chao_map: dict[str, str] = {}
    kind = str(details.get("kind") or "").strip().lower()
    if kind == "contour_shift":
        cat = str(details.get("category") or "").strip()
        old_ch = str(details.get("old_chao") or (prev_tmap.get(cat) if cat else "") or "").strip()
        new_ch = str(details.get("new_chao") or (new_tmap.get(cat) if cat else "") or "").strip()
        if old_ch and new_ch and old_ch != new_ch:
            chao_map[unicodedata.normalize("NFC", old_ch)] = unicodedata.normalize("NFC", new_ch)
            if cat and parsed_new_tmap is None:
                new_tmap[cat] = unicodedata.normalize("NFC", new_ch)
    elif kind == "flip_flop":
        cat_a = str(details.get("cat_a") or "").strip()
        cat_b = str(details.get("cat_b") or "").strip()
        new_a = str(details.get("new_a") or (new_tmap.get(cat_a) if cat_a else "") or "").strip()
        new_b = str(details.get("new_b") or (new_tmap.get(cat_b) if cat_b else "") or "").strip()
        old_a = str((prev_tmap.get(cat_a) if cat_a else "") or new_b or "").strip()
        old_b = str((prev_tmap.get(cat_b) if cat_b else "") or new_a or "").strip()
        if old_a and new_a and old_a != new_a:
            chao_map[unicodedata.normalize("NFC", old_a)] = unicodedata.normalize("NFC", new_a)
            if cat_a and parsed_new_tmap is None:
                new_tmap[cat_a] = unicodedata.normalize("NFC", new_a)
        if old_b and new_b and old_b != new_b:
            chao_map[unicodedata.normalize("NFC", old_b)] = unicodedata.normalize("NFC", new_b)
            if cat_b and parsed_new_tmap is None:
                new_tmap[cat_b] = unicodedata.normalize("NFC", new_b)
    elif details.get("merged_from") is not None and details.get("merged_into") is not None:
        src_cat = str(details["merged_from"]).strip()
        dst_cat = str(details["merged_into"]).strip()
        old_src = str(prev_tmap.get(src_cat) or "").strip()
        new_dst = str(details.get("surface_chao") or new_tmap.get(dst_cat) or "").strip()
        if old_src and new_dst and old_src != new_dst:
            chao_map[unicodedata.normalize("NFC", old_src)] = unicodedata.normalize("NFC", new_dst)
        if parsed_new_tmap is None:
            new_tmap.pop(src_cat, None)
            if dst_cat and new_dst:
                new_tmap[dst_cat] = unicodedata.normalize("NFC", new_dst)
        if bool(details.get("demoted_to_simple")) and prev_tmap and new_tmap:
            for cat, prev_ch in sorted(prev_tmap.items()):
                if cat == src_cat:
                    continue
                nxt_ch = new_tmap.get(cat)
                if nxt_ch and prev_ch != nxt_ch:
                    chao_map.setdefault(
                        unicodedata.normalize("NFC", prev_ch),
                        unicodedata.normalize("NFC", nxt_ch),
                    )
    else:
        for cat, prev_ch in sorted(prev_tmap.items()):
            nxt_ch = new_tmap.get(cat)
            if nxt_ch and prev_ch != nxt_ch:
                chao_map.setdefault(
                    unicodedata.normalize("NFC", prev_ch),
                    unicodedata.normalize("NFC", nxt_ch),
                )

    return chao_map, new_tmap


def _effective_truth_rules_and_extensions(
    truth: SynthPhyloTruthBundle,
) -> _EffectiveTruthRulesAndExtensions:
    """Return effective truth rules (including virtual ``tone_drift`` rules) & extensions.

    Shared by both :func:`evaluate_branch_rules_axis` and
    :func:`_evaluate_branch_rules_with_chains` so ``all_true_keys``,
    ``unobservable_true_keys``, and ``true_by_op`` can never desync.

    When a bundle has 0 ``tone_drift`` events and 0 ``tonogenesis_coda`` /
    ``registrogenesis_onset`` rules (all atonal families), returns exact original
    ``truth.branch_rules.rules`` and ``truth.rule_extensions`` with zero overhead
    and 100% bit-for-bit parity.
    """
    base_rules = tuple(truth.branch_rules.rules)
    rule_ext_by_branch_rule: dict[tuple[str, str], SynthPhyloRuleExtensionRecord] = {}
    if truth.rule_extensions is not None:
        for rec in truth.rule_extensions.rule_extensions:
            rule_ext_by_branch_rule[(rec.branch_id, rec.rule_id)] = rec

    tone_drift_events = [
        ev for ev in truth.events.events if ev.event_kind == "tone_drift"
    ]
    tone_loss_events = [
        ev for ev in truth.events.events if ev.event_kind == "tone_loss"
    ]
    dual_channel_rules = [
        tr
        for tr in base_rules
        if tr.operation in ("tonogenesis_coda", "registrogenesis_onset")
    ]
    if not tone_drift_events and not tone_loss_events and not dual_channel_rules:
        unobs_atonal = frozenset(
            (tr.branch_id, tr.rule_id)
            for tr in base_rules
            if _is_truth_rule_unobservable_in_scope(
                rule_ext_by_branch_rule.get((tr.branch_id, tr.rule_id))
            )
        )
        return _EffectiveTruthRulesAndExtensions(
            rules=base_rules,
            rule_ext_by_branch_rule=rule_ext_by_branch_rule,
            tone_ext_by_branch_rule={},
            unobservable_true_keys=unobs_atonal,
        )

    tone_ext_by_branch_rule: dict[tuple[str, str], frozenset[tuple[str, str, str]]] = {}
    branches_needing_replay: set[str] = {
        ev.branch_id for ev in tone_drift_events
    } | {ev.branch_id for ev in tone_loss_events}
    for tr in dual_channel_rules:
        key = (tr.branch_id, tr.rule_id)
        ext_rec = rule_ext_by_branch_rule.get(key)
        if ext_rec is not None and ext_rec.citation_tone_extension_triples is not None:
            tone_ext_by_branch_rule[key] = frozenset(
                (
                    truth.strip_family_prefix(cid),
                    strip_stress_marks(bef),
                    strip_stress_marks(aft),
                )
                for cid, bef, aft in ext_rec.citation_tone_extension_triples
                if strip_stress_marks(bef) != strip_stress_marks(aft)
            )
        else:
            branches_needing_replay.add(tr.branch_id)

    effective_rules: list[SynthPhyloBranchRule] = list(base_rules)
    existing_rule_keys: set[tuple[str, str]] = {
        (tr.branch_id, tr.rule_id) for tr in base_rules
    }

    if branches_needing_replay:
        catalog = _build_class_catalog(truth)
        family_segments: set[str] = set()
        for inv in truth.proto_lexicons.node_inventories.values():
            family_segments.update(inv)
        for pf in truth.proto_lexicons.proto_forms:
            family_segments.update(
                t for t in pf.tokens if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
            )
        for row in truth.cldf_truth.forms_loans:
            family_segments.update(
                t for t in row.segments if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
            )
        eng = _build_forward_engine_for_catalog(
            catalog,
            candidate_inventory=sorted(family_segments) if family_segments else None,
        )

        node_stress_systems = truth.proto_lexicons.node_stress_systems
        proto_by_node: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
        for pf in truth.proto_lexicons.proto_forms:
            raw_node_stress = (
                node_stress_systems.get(pf.node_id)
                or node_stress_systems.get(truth.strip_family_prefix(pf.node_id))
            )
            norm_det_stress = _normalize_deterministic_stress_policy(raw_node_stress)
            node_gram = _resolve_node_syllable_grammar(truth, pf.node_id)
            if (
                norm_det_stress is not None
                and "+" in pf.tokens
                and not pf.stressed_vowel_indices
                and not pf.stressed_syllable_indices
            ):
                seeded = pf.tokens
            elif (
                isinstance(raw_node_stress, str)
                and raw_node_stress.strip().lower() == "none"
            ):
                seeded = pf.tokens
            else:
                seeded = seed_proto_form_stress_marks(pf, syllable_grammar=node_gram)
            proto_by_node[pf.node_id][truth.strip_family_prefix(pf.concept_id)] = seeded

        leaf_by_node: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
        for row in truth.cldf_truth.forms_loans:
            if not row.segments:
                continue
            cid_s = truth.strip_family_prefix(row.parameter_id)
            if row.raw_form_id.endswith("_citation") or cid_s not in leaf_by_node[row.raw_language_id]:
                leaf_by_node[row.raw_language_id][cid_s] = tuple(row.segments)

        bundle_uses_citation_suffix = any(
            "_citation" in pf.form_id for pf in truth.proto_lexicons.proto_forms
        ) or any(
            "_citation" in row.raw_form_id for row in truth.cldf_truth.forms_loans
        )

        rules_by_branch: dict[str, list[SynthPhyloBranchRule]] = defaultdict(list)
        for tr in base_rules:
            rules_by_branch[tr.branch_id].append(tr)
        evs_by_branch: dict[str, list[SynthPhyloSimulationEvent]] = defaultdict(list)
        for ev in truth.events.events:
            evs_by_branch[ev.branch_id].append(ev)

        for bid in sorted(branches_needing_replay):
            p_node = bid.split("->", 1)[0].strip() if "->" in bid else ""
            c_node = bid.split("->", 1)[1].strip() if "->" in bid else ""
            cur_forms: dict[str, tuple[str, ...]] = dict(proto_by_node.get(p_node, {}))
            child_forms: Mapping[str, tuple[str, ...]] = (
                proto_by_node.get(c_node) or leaf_by_node.get(c_node, {})
            )
            cur_tmap: dict[str, str] = dict(
                _resolve_node_tone_inventory(truth, p_node) or {}
            )
            cur_cfg_dict: dict[str, Any] | None = _resolve_node_tone_constraint_config(
                truth, p_node
            )
            cur_gram: SyllableGrammar = (
                _resolve_branch_syllable_grammar(truth, bid, fallback_node_id=p_node)
                or DEFAULT_SYLLABLE_GRAMMAR
            )
            cur_stress: str | None = _resolve_node_stress_policy(truth, p_node)
            if cur_stress in _DETERMINISTIC_STRESS_POLICIES and cur_forms:
                cur_forms = {
                    cid: (
                        eng._apply_stress_policy_to_segments(
                            toks,
                            cur_stress,
                            syllable_grammar=cur_gram,
                        )
                        if toks and not any(has_stress_mark(t) for t in toks)
                        else toks
                    )
                    for cid, toks in cur_forms.items()
                }

            ev_by_rule_id: dict[str, SynthPhyloSimulationEvent] = {
                ev.rule_id: ev
                for ev in evs_by_branch.get(bid, ())
                if ev.rule_id is not None
            }

            # Build chronological timeline for this branch.
            timeline: list[tuple[int, float, int, str, str, Any]] = []
            for tr in rules_by_branch.get(bid, ()):
                timeline.append(
                    (tr.step_order, float(tr.time_from_root_ky), 0, tr.rule_id, "rule", tr)
                )
            for ev in evs_by_branch.get(bid, ()):
                if ev.event_kind in (
                    "tone_drift",
                    "tone_loss",
                    "prosody_shift",
                    "semantic_shift",
                    "lexical_replacement",
                    "borrowing",
                    "morphology",
                ):
                    pri = (
                        1
                        if ev.event_kind in ("tone_drift", "tone_loss", "prosody_shift")
                        else 2
                    )
                    timeline.append(
                        (
                            ev.step_order,
                            float(ev.time_from_root_ky),
                            pri,
                            ev.event_id,
                            ev.event_kind,
                            ev,
                        )
                    )
            timeline.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

            # Precompute tone transformations along timeline so flip_flop inverse lookup
            # from child_forms accurately inverts downstream tone_drift and register splits.
            parsed_rule_cache: dict[str, ParsedForwardRule | None] = {}
            pre_tmap_sim = dict(cur_tmap)
            pre_cfg_sim = dict(cur_cfg_dict) if cur_cfg_dict is not None else None
            timeline_tone_ops: list[tuple[str, Any]] = []
            for _so, _t, _pri, _item_id, kind, obj in timeline:
                if kind == "rule":
                    tr_s: SynthPhyloBranchRule = obj
                    p_tr, _ = _parse_dsl_with_forward_engine(
                        eng,
                        tr_s.dsl_projection,
                        tr_s.operation,
                        explicit_mapping=tr_s.explicit_mapping,
                        rule_id=tr_s.rule_id,
                    )
                    parsed_rule_cache[tr_s.rule_id] = p_tr
                    if (
                        tr_s.operation == "registrogenesis_onset"
                        and p_tr is not None
                        and (p_tr.tone_split_high or p_tr.tone_split_low)
                    ):
                        timeline_tone_ops.append(
                            ("reg_split", (dict(p_tr.tone_split_high), dict(p_tr.tone_split_low)))
                        )
                        reg_ev = ev_by_rule_id.get(tr_s.rule_id)
                        if reg_ev is not None:
                            pre_cfg_sim = _merge_tone_constraint_event_details(
                                pre_cfg_sim, reg_ev
                            )
                            ev_tm = _normalize_str_map_field(
                                (reg_ev.details or {}).get("tone_map_json")
                            )
                            if ev_tm is not None:
                                pre_tmap_sim = dict(ev_tm)
                            else:
                                cfg_obj_s = (
                                    ToneConstraintConfig.from_mapping(pre_cfg_sim)
                                    if pre_cfg_sim
                                    else None
                                )
                                pre_tmap_sim = eng._evolve_tone_inventory_for_register_split(
                                    pre_tmap_sim,
                                    p_tr,
                                    checked_tone_categories=(
                                        cfg_obj_s.checked_tone_categories
                                        if cfg_obj_s is not None
                                        else None
                                    ),
                                )
                        else:
                            cfg_obj_s = (
                                ToneConstraintConfig.from_mapping(pre_cfg_sim)
                                if pre_cfg_sim
                                else None
                            )
                            pre_tmap_sim = eng._evolve_tone_inventory_for_register_split(
                                pre_tmap_sim,
                                p_tr,
                                checked_tone_categories=(
                                    cfg_obj_s.checked_tone_categories
                                    if cfg_obj_s is not None
                                    else None
                                ),
                            )
                    else:
                        timeline_tone_ops.append(("none", None))
                        if tr_s.operation == "tonogenesis_coda":
                            t_ev = ev_by_rule_id.get(tr_s.rule_id)
                            if t_ev is not None:
                                pre_cfg_sim = _merge_tone_constraint_event_details(
                                    pre_cfg_sim, t_ev
                                )
                                ev_tm = _normalize_str_map_field(
                                    (t_ev.details or {}).get("tone_map_json")
                                )
                                if ev_tm is not None:
                                    pre_tmap_sim = dict(ev_tm)
                elif kind == "tone_drift":
                    cm_s, nxt_tm_s = _derive_tone_drift_chao_map(obj, pre_tmap_sim)
                    timeline_tone_ops.append(("tone_drift", cm_s))
                    pre_tmap_sim = nxt_tm_s
                    pre_cfg_sim = _merge_tone_constraint_event_details(pre_cfg_sim, obj)
                elif kind == "tone_loss":
                    timeline_tone_ops.append(("tone_loss", None))
                    pre_tmap_sim = {}
                    pre_cfg_sim = None
                else:
                    timeline_tone_ops.append(("none", None))

            replaced_cids: set[str] = set()
            for t_pos, (_so, _t, _pri, _item_id, kind, obj) in enumerate(timeline):
                if kind in ("semantic_shift", "lexical_replacement", "borrowing", "morphology"):
                    for c_raw in obj.affected_concept_ids:
                        replaced_cids.add(truth.strip_family_prefix(c_raw))
                    continue
                if kind == "prosody_shift":
                    prev_g = cur_gram
                    cur_gram, cur_stress, raw_new_s = _apply_prosody_event_to_state(
                        obj, cur_gram, cur_stress
                    )
                    cur_cfg_dict = _merge_tone_constraint_event_details(cur_cfg_dict, obj)
                    if raw_new_s in (*_DETERMINISTIC_STRESS_POLICIES, "none") and cur_forms:
                        cur_forms = {
                            cid: eng._apply_stress_policy_to_segments(
                                toks, raw_new_s, syllable_grammar=cur_gram
                            )
                            for cid, toks in cur_forms.items()
                        }
                    elif cur_gram != prev_g and cur_stress in _DETERMINISTIC_STRESS_POLICIES:
                        cur_forms = {
                            cid: (
                                eng._apply_stress_policy_to_segments(
                                    toks, cur_stress, syllable_grammar=cur_gram
                                )
                                if toks and any(has_stress_mark(tok) for tok in toks)
                                else toks
                            )
                            for cid, toks in cur_forms.items()
                        }
                    continue
                if kind == "tone_loss":
                    ev_tl: SynthPhyloSimulationEvent = obj
                    del_triples_list: list[tuple[str, str, str]] = []
                    deleted_tones: set[str] = set()
                    for cid in sorted(cur_forms):
                        for tok in cur_forms[cid]:
                            if is_tone_token(tok):
                                t_nfc = unicodedata.normalize("NFC", tok)
                                del_triples_list.append((cid, t_nfc, "Ø"))
                                deleted_tones.add(t_nfc)
                    del_triples = tuple(dict.fromkeys(del_triples_list))
                    del_cids_sorted = tuple(sorted({c for c, _, _ in del_triples}))
                    target_tones_sorted = tuple(sorted(deleted_tones))
                    if len(target_tones_sorted) == 1:
                        tl_dsl = f"{target_tones_sorted[0]} > Ø"
                    elif len(target_tones_sorted) >= 2:
                        lhs_t = ", ".join(target_tones_sorted)
                        tl_dsl = f"{{{lhs_t}}} > Ø"
                    else:
                        tl_dsl = "³³ > Ø"
                    tl_key = (ev_tl.branch_id, ev_tl.event_id)
                    if tl_key not in existing_rule_keys:
                        existing_rule_keys.add(tl_key)
                        effective_rules.append(
                            SynthPhyloBranchRule(
                                rule_id=ev_tl.event_id,
                                branch_id=ev_tl.branch_id,
                                step_order=ev_tl.step_order,
                                time_from_root_ky=ev_tl.time_from_root_ky,
                                rule_family="tone_loss",
                                operation="delete",
                                target_symbols=target_tones_sorted,
                                explicit_mapping={t: "Ø" for t in target_tones_sorted},
                                dsl_projection=tl_dsl,
                                affected_form_count=len(del_cids_sorted),
                                caused_merger=False,
                            )
                        )
                        rule_ext_by_branch_rule[tl_key] = SynthPhyloRuleExtensionRecord(
                            branch_id=ev_tl.branch_id,
                            rule_id=ev_tl.event_id,
                            step_order=ev_tl.step_order,
                            operation="delete",
                            affected_concept_ids=del_cids_sorted,
                            extension_triples=del_triples,
                            citation_affected_concept_ids=del_cids_sorted,
                            citation_extension_triples=del_triples,
                        )
                    cur_tmap = {}
                    cur_cfg_dict = None
                    cur_forms = {
                        cid: tuple(tok for tok in toks if not is_tone_token(tok))
                        for cid, toks in cur_forms.items()
                    }
                    continue
                if kind == "rule":
                    tr_cur: SynthPhyloBranchRule = obj
                    parsed_cur = parsed_rule_cache.get(tr_cur.rule_id)
                    if parsed_cur is None:
                        continue
                    tr_key = (tr_cur.branch_id, tr_cur.rule_id)
                    need_retro_tone = (
                        tr_cur.operation in ("registrogenesis_onset", "tonogenesis_coda")
                        and tr_key not in tone_ext_by_branch_rule
                    )
                    retro_tone_triples: set[tuple[str, str, str]] = set()
                    next_forms: dict[str, tuple[str, ...]] = {}
                    for cid, toks in cur_forms.items():
                        step = eng.apply_rule(
                            parsed_cur,
                            toks,
                            syllable_grammar=cur_gram,
                            tone_inventory=cur_tmap or None,
                            tone_constraint_config=cur_cfg_dict,
                            active_stress_policy=cur_stress,
                        )
                        next_forms[cid] = step.output_segments
                        if need_retro_tone and step.applied:
                            for bef_s, aft_s in _extract_step_changes(step, parsed_cur):
                                bef_c = strip_stress_marks(bef_s)
                                aft_c = strip_stress_marks(aft_s)
                                triple = (cid, bef_c, aft_c)
                                if bef_c != aft_c and _is_tone_change_triple(triple):
                                    retro_tone_triples.add(triple)
                    cur_forms = next_forms
                    if need_retro_tone:
                        tone_ext_by_branch_rule[tr_key] = frozenset(retro_tone_triples)
                    if tr_cur.operation == "registrogenesis_onset" and (
                        parsed_cur.tone_split_high or parsed_cur.tone_split_low
                    ):
                        prev_tm = dict(cur_tmap)
                        cfg_obj_c = (
                            ToneConstraintConfig.from_mapping(cur_cfg_dict)
                            if cur_cfg_dict
                            else None
                        )
                        cur_tmap = eng._evolve_tone_inventory_for_register_split(
                            prev_tm,
                            parsed_cur,
                            checked_tone_categories=(
                                cfg_obj_c.checked_tone_categories
                                if cfg_obj_c is not None
                                else None
                            ),
                        )
                        reg_ev_c = ev_by_rule_id.get(tr_cur.rule_id)
                        if reg_ev_c is not None:
                            cur_cfg_dict = _merge_tone_constraint_event_details(
                                cur_cfg_dict, reg_ev_c
                            )
                            ev_tm_c = _normalize_str_map_field(
                                (reg_ev_c.details or {}).get("tone_map_json")
                            )
                            if ev_tm_c is not None:
                                cur_tmap = dict(ev_tm_c)
                    elif tr_cur.operation == "tonogenesis_coda":
                        t_ev_c = ev_by_rule_id.get(tr_cur.rule_id)
                        if t_ev_c is not None:
                            cur_cfg_dict = _merge_tone_constraint_event_details(
                                cur_cfg_dict, t_ev_c
                            )
                            ev_tm_c = _normalize_str_map_field(
                                (t_ev_c.details or {}).get("tone_map_json")
                            )
                            if ev_tm_c is not None:
                                cur_tmap = dict(ev_tm_c)
                    continue

                if kind == "tone_drift":
                    ev_td: SynthPhyloSimulationEvent = obj
                    td_details = ev_td.details or {}
                    chao_map, new_tmap = _derive_tone_drift_chao_map(ev_td, cur_tmap)

                    # 1. Explicit citation_tone_triples_json (new SynthPhylo bundles)
                    explicit_cit_triples: list[tuple[str, str, str]] | None = None
                    raw_cit_json = td_details.get("citation_tone_triples_json")
                    if isinstance(raw_cit_json, str):
                        try:
                            parsed_cit = json.loads(raw_cit_json)
                        except ValueError:
                            parsed_cit = None
                        if isinstance(parsed_cit, list):
                            explicit_cit_triples = []
                            for item in parsed_cit:
                                if isinstance(item, (list, tuple)) and len(item) == 3:
                                    c_s = unicodedata.normalize("NFC", str(item[0]).strip())
                                    b_s = unicodedata.normalize("NFC", str(item[1]).strip())
                                    a_s = unicodedata.normalize("NFC", str(item[2]).strip())
                                    if c_s and b_s != a_s:
                                        explicit_cit_triples.append((c_s, b_s, a_s))

                    if explicit_cit_triples is not None:
                        cit_triples = tuple(dict.fromkeys(explicit_cit_triples))
                    else:
                        # 2. Retroactive reconstruction from cur_tmap + cur_forms (+ child_forms for lexrep flip-flops)
                        aff_cids = {
                            truth.strip_family_prefix(c) for c in ev_td.affected_concept_ids
                        }
                        if ev_td.affected_form_ids and bundle_uses_citation_suffix:
                            cit_fids = [
                                fid for fid in ev_td.affected_form_ids if "_citation" in fid
                            ]
                            target_cids: set[str] = {
                                cid_cand
                                for cid_cand in aff_cids
                                if any(f"_{cid_cand}_" in f"_{fid}_" for fid in cit_fids)
                            }
                        else:
                            target_cids = set(aff_cids) if aff_cids else set(cur_forms)

                        # Build descendant-tone -> (old_chao, new_chao) inverse map across
                        # downstream tone events on this branch for multi-pair (flip-flop) lexrep recovery.
                        desc_to_ev_pair: dict[str, tuple[str, str]] = {}
                        if len(chao_map) >= 2:
                            ev_val_to_desc: dict[str, set[str]] = {
                                new_v: {new_v} for new_v in chao_map.values()
                            }
                            for fut_kind, fut_data in timeline_tone_ops[t_pos + 1 :]:
                                if fut_kind == "tone_drift" and isinstance(fut_data, Mapping):
                                    for ev_v in list(ev_val_to_desc):
                                        ev_val_to_desc[ev_v] = {
                                            fut_data.get(tok, tok)
                                            for tok in ev_val_to_desc[ev_v]
                                        }
                                elif fut_kind == "reg_split" and isinstance(fut_data, tuple):
                                    sh_map, sl_map = fut_data
                                    for ev_v in list(ev_val_to_desc):
                                        nxt_set: set[str] = set()
                                        for tok in ev_val_to_desc[ev_v]:
                                            matched_any = False
                                            for smap in (sh_map, sl_map):
                                                if tok in smap:
                                                    nxt_set.add(smap[tok])
                                                    matched_any = True
                                                elif f"{tok}@checked" in smap:
                                                    nxt_set.add(smap[f"{tok}@checked"])
                                                    matched_any = True
                                            if not matched_any:
                                                nxt_set.add(tok)
                                        ev_val_to_desc[ev_v] = nxt_set
                                elif fut_kind == "tone_loss":
                                    ev_val_to_desc = {ev_v: set() for ev_v in ev_val_to_desc}
                                    break
                            inv_chao = {v: k for k, v in chao_map.items()}
                            desc_owners: dict[str, set[str]] = defaultdict(set)
                            for ev_v, d_set in ev_val_to_desc.items():
                                for d_tok in d_set:
                                    desc_owners[d_tok].add(ev_v)
                            for d_tok, owners in desc_owners.items():
                                if len(owners) == 1:
                                    sole_ev_v = next(iter(owners))
                                    if sole_ev_v in inv_chao:
                                        desc_to_ev_pair[d_tok] = (
                                            inv_chao[sole_ev_v],
                                            sole_ev_v,
                                        )

                        recon_triples: list[tuple[str, str, str]] = []
                        for cid in sorted(target_cids):
                            toks = cur_forms.get(cid)
                            hit_cur = False
                            if toks is not None and cid not in replaced_cids:
                                for tok in toks:
                                    if tok in chao_map:
                                        recon_triples.append((cid, tok, chao_map[tok]))
                                        hit_cur = True
                            if not hit_cur and (cid in replaced_cids or toks is None):
                                if len(chao_map) == 1:
                                    oc, nc = next(iter(chao_map.items()))
                                    recon_triples.append((cid, oc, nc))
                                elif len(chao_map) >= 2 and cid in child_forms:
                                    for c_tok in child_forms[cid]:
                                        pair_hit = desc_to_ev_pair.get(c_tok)
                                        if pair_hit is not None:
                                            recon_triples.append(
                                                (cid, pair_hit[0], pair_hit[1])
                                            )
                        cit_triples = tuple(dict.fromkeys(recon_triples))

                    # Synthesize virtual SynthPhyloBranchRule + extension record for this tone_drift event.
                    pairs = sorted(
                        (
                            unicodedata.normalize("NFC", k),
                            unicodedata.normalize("NFC", v),
                        )
                        for k, v in chao_map.items()
                        if k and v and k != v
                    )
                    if not pairs and cit_triples:
                        pairs = sorted(
                            {
                                (
                                    unicodedata.normalize("NFC", b),
                                    unicodedata.normalize("NFC", a),
                                )
                                for _, b, a in cit_triples
                                if b and a and b != a
                            }
                        )
                    if len(pairs) == 1:
                        dsl_proj = f"{pairs[0][0]} > {pairs[0][1]}"
                    elif len(pairs) >= 2:
                        lhs_s = ", ".join(k for k, _ in pairs)
                        rhs_s = ", ".join(v for _, v in pairs)
                        dsl_proj = f"{{{lhs_s}}} > {{{rhs_s}}}"
                    else:
                        dsl_proj = "³³ > ³³"

                    cit_cids_sorted = tuple(sorted({c for c, _, _ in cit_triples}))
                    td_key = (ev_td.branch_id, ev_td.event_id)
                    if td_key not in existing_rule_keys:
                        existing_rule_keys.add(td_key)
                        effective_rules.append(
                            SynthPhyloBranchRule(
                                rule_id=ev_td.event_id,
                                branch_id=ev_td.branch_id,
                                step_order=ev_td.step_order,
                                time_from_root_ky=ev_td.time_from_root_ky,
                                rule_family="tone_drift",
                                operation="substitute",
                                target_symbols=tuple(dict.fromkeys(k for k, _ in pairs)),
                                explicit_mapping=dict(pairs),
                                dsl_projection=dsl_proj,
                                affected_form_count=len(cit_cids_sorted),
                                caused_merger=(
                                    "merged_from" in td_details
                                    or str(td_details.get("kind") or "").strip().lower()
                                    == "merger"
                                ),
                            )
                        )
                        rule_ext_by_branch_rule[td_key] = SynthPhyloRuleExtensionRecord(
                            branch_id=ev_td.branch_id,
                            rule_id=ev_td.event_id,
                            step_order=ev_td.step_order,
                            operation="substitute",
                            affected_concept_ids=cit_cids_sorted,
                            extension_triples=cit_triples,
                            citation_affected_concept_ids=cit_cids_sorted,
                            citation_extension_triples=cit_triples,
                        )

                    # Advance branch tonal state & cur_forms for downstream rules/events.
                    cur_tmap = dict(new_tmap)
                    cur_cfg_dict = _merge_tone_constraint_event_details(
                        cur_cfg_dict, ev_td
                    )
                    cur_cfg_obj = (
                        ToneConstraintConfig.from_mapping(cur_cfg_dict)
                        if cur_cfg_dict
                        else None
                    )
                    if chao_map and cur_forms and (
                        explicit_cit_triples is None or len(explicit_cit_triples) > 0
                    ):
                        stress_is_pos = bool(
                            cur_stress and cur_stress in _DETERMINISTIC_STRESS_POLICIES
                        )
                        next_td_forms: dict[str, tuple[str, ...]] = {}
                        for cid, toks in cur_forms.items():
                            remapped = tuple(
                                chao_map.get(tok, tok) if is_chao_tone_token(tok) else tok
                                for tok in toks
                            )
                            if cur_cfg_obj is not None and remapped != toks:
                                pros = analyze_prosodic_word(
                                    remapped, syllable_grammar=cur_gram
                                )
                                bare, _orig, docked, was_chk, _ht, _bp = (
                                    extract_nucleus_docked_tones(remapped, pros)
                                )
                                tones_in = {nid: (None, ch) for nid, ch in docked.items()}
                                aff_r = identify_affix_token_roles(
                                    bare,
                                    docked_tone_by_idx=tones_in,
                                    stress_is_positional=stress_is_pos,
                                )
                                tones_out = reconcile_and_constrain_tones(
                                    bare,
                                    tones_in,
                                    was_checked_by_nuc=was_chk,
                                    tone_map=cur_tmap,
                                    config=cur_cfg_obj,
                                    syllable_grammar=cur_gram,
                                    affix_roles=aff_r,
                                    stress_is_positional=stress_is_pos,
                                )
                                remapped = serialize_bare_with_docked_tones(
                                    bare,
                                    {nid: ch for nid, (_, ch) in tones_out.items()},
                                    syllable_grammar=cur_gram,
                                )
                            next_td_forms[cid] = remapped
                        cur_forms = next_td_forms

    unobservable_true_keys = frozenset(
        (tr.branch_id, tr.rule_id)
        for tr in effective_rules
        if _is_truth_rule_unobservable_in_scope(
            rule_ext_by_branch_rule.get((tr.branch_id, tr.rule_id))
        )
        and not tone_ext_by_branch_rule.get((tr.branch_id, tr.rule_id))
    )
    return _EffectiveTruthRulesAndExtensions(
        rules=tuple(effective_rules),
        rule_ext_by_branch_rule=rule_ext_by_branch_rule,
        tone_ext_by_branch_rule=tone_ext_by_branch_rule,
        unobservable_true_keys=unobservable_true_keys,
    )


def _extract_step_changes(
    step: ForwardFormStep,
    parsed_rule: ParsedForwardRule,
) -> list[tuple[str, str]]:
    """Extract segmental and explicit tonal ``(before, after)`` change pairs from one ``ForwardFormStep``."""
    if (
        is_stress_shift_rule(parsed_rule)
        or is_syllable_grammar_rule(parsed_rule)
        or not step.applied
        or not step.locations
    ):
        return []

    in_segs = step.input_segments
    out_segs = step.output_segments
    targets_explicit_tone = ForwardRuleEngine._rule_targets_explicit_tone(parsed_rule)
    replaces_explicit_tone = ForwardRuleEngine._rule_replaces_explicit_tone(parsed_rule)
    is_chao_tonogenesis = (
        parsed_rule.operation == ForwardRuleOperation.TONOGENESIS_CODA
        and parsed_rule.coupled_tone_value is not None
        and _is_chao_tone(parsed_rule.coupled_tone_value)
    )
    is_chao_registrogenesis = (
        parsed_rule.operation == ForwardRuleOperation.REGISTROGENESIS_ONSET
        and bool(parsed_rule.tone_split_high or parsed_rule.tone_split_low)
    )
    skip_tones = not (
        targets_explicit_tone
        or replaces_explicit_tone
        or is_chao_tonogenesis
        or is_chao_registrogenesis
    )
    split_dual_channels = (not skip_tones) and (
        is_chao_tonogenesis or is_chao_registrogenesis
    )
    in_cursor = 0
    out_cursor = 0
    changes: list[tuple[str, str]] = []
    for loc in step.locations:
        out_cursor += loc.start_token - in_cursor
        rep_len = loc.replacement_length if loc.replacement_length is not None else 0
        bef_clean = [
            stripped
            for tok in in_segs[loc.start_token : loc.end_token]
            if tok not in MORPHOLOGICAL_BOUNDARY_TOKENS
            and not (skip_tones and is_tone_token(tok))
            for stripped in (strip_stress_marks(tok),)
            if stripped
        ]
        aft_clean = [
            stripped
            for tok in out_segs[out_cursor : out_cursor + rep_len]
            if tok not in MORPHOLOGICAL_BOUNDARY_TOKENS
            and not (skip_tones and is_tone_token(tok))
            for stripped in (strip_stress_marks(tok),)
            if stripped
        ]
        in_cursor = loc.end_token
        out_cursor += rep_len
        if not bef_clean and not aft_clean:
            continue
        if split_dual_channels:
            bef_seg = [t for t in bef_clean if not is_tone_token(t)]
            aft_seg = [t for t in aft_clean if not is_tone_token(t)]
            if bef_seg or aft_seg:
                min_b_s = 0 if parsed_rule.operation == ForwardRuleOperation.EPENTHESIS else 1
                min_a_s = (
                    0
                    if parsed_rule.operation
                    in (ForwardRuleOperation.DELETE, ForwardRuleOperation.TONOGENESIS_CODA)
                    else 1
                )
                while (
                    len(bef_seg) > min_b_s
                    and len(aft_seg) > min_a_s
                    and bef_seg[0] == aft_seg[0]
                ):
                    bef_seg.pop(0)
                    aft_seg.pop(0)
                while (
                    len(bef_seg) > min_b_s
                    and len(aft_seg) > min_a_s
                    and bef_seg[-1] == aft_seg[-1]
                ):
                    bef_seg.pop()
                    aft_seg.pop()
                bs_str = " ".join(bef_seg) if bef_seg else "Ø"
                as_str = " ".join(aft_seg) if aft_seg else "Ø"
                if bs_str != as_str:
                    changes.append((bs_str, as_str))

            bef_tone = [t for t in bef_clean if is_tone_token(t)]
            aft_tone = [t for t in aft_clean if is_tone_token(t)]
            while bef_tone and aft_tone and bef_tone[0] == aft_tone[0]:
                bef_tone.pop(0)
                aft_tone.pop(0)
            while bef_tone and aft_tone and bef_tone[-1] == aft_tone[-1]:
                bef_tone.pop()
                aft_tone.pop()
            if bef_tone or aft_tone:
                bt_str = " ".join(bef_tone) if bef_tone else "Ø"
                at_str = " ".join(aft_tone) if aft_tone else "Ø"
                if bt_str != at_str:
                    changes.append((bt_str, at_str))
            continue
        # Trim unchanged common prefix/suffix tokens when stress transfer widens
        # MatchLocation (e.g. `ˈu a -> w ˈa` => `('u', 'w')`), while preserving
        # SPLIT (`a -> a j`) / COALESCE (`a a -> a`) spans and DELETE/EPENTHESIS (`Ø`).
        min_bef = 0 if parsed_rule.operation == ForwardRuleOperation.EPENTHESIS else 1
        min_aft = 0 if parsed_rule.operation == ForwardRuleOperation.DELETE else 1
        while (
            len(bef_clean) > min_bef
            and len(aft_clean) > min_aft
            and bef_clean[0] == aft_clean[0]
        ):
            bef_clean.pop(0)
            aft_clean.pop(0)
        while (
            len(bef_clean) > min_bef
            and len(aft_clean) > min_aft
            and bef_clean[-1] == aft_clean[-1]
        ):
            bef_clean.pop()
            aft_clean.pop()
        bef_str = " ".join(bef_clean) if bef_clean else "Ø"
        aft_str = " ".join(aft_clean) if aft_clean else "Ø"
        if bef_str != aft_str:
            changes.append((bef_str, aft_str))
    return changes


def _apply_dsl_rule_to_tokens(
    tokens: Sequence[str],
    dsl: str,
    operation: str,
    catalog: Mapping[str, frozenset[str]],
    *,
    explicit_mapping: Mapping[str, str] | None = None,
    feature_delta: Mapping[str, str] | None = None,
    syllable_position: str = "any",
    insert_symbol: str | None = None,
    split_outputs: tuple[str, str] | None = None,
    candidate_inventory: Iterable[str] | None = None,
    engine: ForwardRuleEngine | None = None,
    parsed_rule: ParsedForwardRule | None = None,
    parse_errors: list[str] | None = None,
    raise_on_parse_error: bool = False,
    syllable_grammar: SyllableGrammar | None = None,
    tone_inventory: Sequence[str] | Mapping[str, str] | None = None,
    tone_constraint_config: Mapping[str, Any] | None = None,
    active_stress_policy: str | None = None,
) -> tuple[tuple[str, ...], list[tuple[str, str]]]:
    """Apply one DSL rule via ``ForwardRuleEngine``, returning ``(new_tokens, [(before, after), ...])``.

    Unparseable DSL strings are reported cleanly (logged, recorded in ``parse_errors``
    if supplied, or raised when ``raise_on_parse_error=True``) with zero legacy regex fallback.
    """
    _ = (feature_delta, syllable_position, insert_symbol, split_outputs)
    if not tokens:
        return tuple(tokens), []

    eng = (
        engine
        if engine is not None
        else _build_forward_engine_for_catalog(
            catalog,
            candidate_inventory=candidate_inventory,
            syllable_grammar=syllable_grammar,
            tone_inventory=tone_inventory,
            tone_constraint_config=tone_constraint_config,
        )
    )
    if parsed_rule is not None:
        parsed = parsed_rule
        parse_err = None
    else:
        parsed, parse_err = _parse_dsl_with_forward_engine(
            eng,
            dsl,
            operation,
            explicit_mapping=explicit_mapping,
        )

    if parsed is None:
        err_msg = parse_err or f"Unparseable DSL rule: {dsl!r}"
        if parse_errors is not None:
            parse_errors.append(err_msg)
        if raise_on_parse_error:
            raise ValueError(err_msg)
        return tuple(tokens), []

    norm_stress = _normalize_deterministic_stress_policy(active_stress_policy)
    work_tokens = tuple(tokens)
    init_applied = False
    if (
        norm_stress is not None
        and not is_stress_shift_rule(parsed)
        and not is_syllable_grammar_rule(parsed)
        and not any(has_stress_mark(tok) for tok in work_tokens)
    ):
        eff_gram = eng._resolve_rule_grammar(parsed, syllable_grammar)
        work_tokens = eng._apply_stress_policy_to_segments(
            work_tokens,
            norm_stress,
            respect_compound_boundary=parsed.respect_compound_boundary,
            syllable_grammar=eff_gram,
        )
        init_applied = True

    step = eng.apply_rule(
        parsed,
        work_tokens,
        syllable_grammar=syllable_grammar,
        tone_inventory=tone_inventory,
        tone_constraint_config=tone_constraint_config,
        active_stress_policy=norm_stress,
    )
    if not step.applied and init_applied:
        return tuple(tokens), []
    changes = _extract_step_changes(step, parsed)
    return step.output_segments, changes


def _extract_true_rule_alphabets(
    rule: SynthPhyloBranchRule,
    catalog: Mapping[str, frozenset[str]],
    family_segments: frozenset[str],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Return ``(target_set, output_set, context_set)`` for a ground-truth rule."""
    targets: set[str] = set(rule.target_symbols)
    targets.update(rule.explicit_mapping.keys())
    if rule.target_predicate and not targets:
        targets.update(
            seg for seg in family_segments if _matches_predicate(seg, rule.target_predicate)
        )
    lhs_slots, rhs_tokens, left_ctx, right_ctx, _, _ = _parse_dsl_parts(
        rule.dsl_projection, catalog
    )
    if not targets:
        for slot in lhs_slots:
            targets.update(slot)

    outputs: set[str] = set(rule.explicit_mapping.values())
    if rule.insert_symbol:
        outputs.add(rule.insert_symbol)
    if rule.split_outputs:
        outputs.update(rule.split_outputs)
    if rule.feature_delta and targets:
        rhs_pred = dict(rule.target_predicate)
        rhs_pred.update(rule.feature_delta)
        outputs.update(
            seg for seg in family_segments if _matches_predicate(seg, rhs_pred)
        )
    if not outputs:
        for r_tok in rhs_tokens:
            outputs.update(_expand_dsl_atom(r_tok, catalog))

    contexts: set[str] = set()
    for ctx_pred in (rule.left_context_predicate, rule.right_context_predicate):
        if ctx_pred:
            contexts.update(
                seg for seg in family_segments if _matches_predicate(seg, ctx_pred)
            )
    if rule.syllable_position == "intervocalic":
        contexts.update(catalog.get("VOWEL", ()))
    for slot in (*left_ctx, *right_ctx):
        contexts.update(slot)

    return frozenset(targets), frozenset(outputs), frozenset(contexts)


def _extract_inferred_rule_target_class(
    rule: InferredBranchRule,
    catalog: Mapping[str, frozenset[str]],
) -> frozenset[str]:
    if rule.natural_class_members:
        return frozenset(strip_stress_marks(m) for m in rule.natural_class_members if strip_stress_marks(m))
    if rule.target_symbols:
        return frozenset(strip_stress_marks(m) for m in rule.target_symbols if strip_stress_marks(m))
    lhs_slots, _, _, _, _, _ = _parse_dsl_parts(rule.dsl, catalog)
    if lhs_slots:
        return lhs_slots[0]
    if rule.affected_form_changes:
        return frozenset(
            strip_stress_marks(c.source_segment)
            for c in rule.affected_form_changes
            if c.source_segment and strip_stress_marks(c.source_segment)
        )
    return frozenset()


def _extension_dice(
    ext_a: frozenset[tuple[str, str, str]],
    ext_b: frozenset[tuple[str, str, str]],
) -> float:
    """Compute Dice/F1 similarity strictly over ``(concept_id, before, after)`` extensions."""
    if not ext_a or not ext_b:
        return 0.0
    inter = len(ext_a & ext_b)
    if inter == 0:
        return 0.0
    return (2.0 * inter) / (len(ext_a) + len(ext_b))


def _residual_absorption_pass(
    *,
    true_exts: Sequence[frozenset[tuple[str, str, str]]],
    inf_exts: Sequence[frozenset[tuple[str, str, str]]],
    observable_true_indices: set[int],
    hungarian_true_to_inf: Mapping[int, int],
    hungarian_true_to_sim: Mapping[int, float],
    match_threshold: float = 0.50,
    subset_precision_threshold: float = 0.70,
    true_tone_exts: Sequence[frozenset[tuple[str, str, str]]] | None = None,
    blocked_inf_indices_for_true: Mapping[int, AbstractSet[int]] | None = None,
) -> dict[int, tuple[tuple[int, ...], float]]:
    """Run deterministic post-Hungarian residual absorption for split series rules.

    1. Seeds each 1-to-1 Hungarian matched truth rule ``T`` with ``{r_0}`` (and
       each unmatched observable ``T`` with ``∅``).
    2. Greedily absorbs leftover unmatched inferred rules ``r_u`` having
       ``|ext(r_u)| >= 1``, subset precision ``|ext(r_u) ∩ ext(T)| / |ext(r_u)| >= 0.70``,
       extension-disjointness ``ext(r_u) ∩ E == ∅``, and strict Dice gain
       ``Dice(E ∪ ext(r_u), ext(T)) > Dice(E, ext(T))`` (ordered by highest subset
       precision, then Dice gain, then deterministic rule index).
    3. Accepts a rescued composite for a previously unmatched ``T`` iff it contains
       ``>= 2`` constituent inferred rules and achieves ``Dice(E_final, ext(T)) >= match_threshold``.
    """
    available_unmatched: set[int] = set(range(len(inf_exts))) - set(
        hungarian_true_to_inf.values()
    )
    matched_groups: dict[int, list[int]] = {}
    matched_ext: dict[int, frozenset[tuple[str, str, str]]] = {}
    matched_sim: dict[int, float] = {}

    for t_idx, i_idx in sorted(hungarian_true_to_inf.items()):
        matched_groups[t_idx] = [i_idx]
        matched_ext[t_idx] = inf_exts[i_idx]
        matched_sim[t_idx] = float(hungarian_true_to_sim[t_idx])

    def _tone_ext_for(t_idx: int) -> frozenset[tuple[str, str, str]]:
        if true_tone_exts is not None and t_idx < len(true_tone_exts):
            return true_tone_exts[t_idx]
        return frozenset()

    def _is_blocked(t_idx: int, i_idx: int) -> bool:
        return bool(
            blocked_inf_indices_for_true is not None
            and i_idx in blocked_inf_indices_for_true.get(t_idx, ())
        )

    # Pass 1: Expand already 1-to-1 matched truth rules with disjoint high-precision residuals.
    while available_unmatched and matched_groups:
        best_expand: tuple[float, float, int, int, float] | None = None
        for t_idx in sorted(matched_groups):
            if t_idx not in observable_true_indices:
                continue
            ext_t_seg = true_exts[t_idx]
            ext_t_tone = _tone_ext_for(t_idx)
            if not ext_t_seg and not ext_t_tone:
                continue
            cur_ext = matched_ext[t_idx]
            cur_eff_t = _select_dual_channel_true_ext(cur_ext, ext_t_seg, ext_t_tone)
            cur_dice = max(_extension_dice(cur_ext, cur_eff_t), matched_sim[t_idx])
            for i_idx in sorted(available_unmatched):
                if _is_blocked(t_idx, i_idx):
                    continue
                ext_u = inf_exts[i_idx]
                if not ext_u or not ext_u.isdisjoint(cur_ext):
                    continue
                combined_ext = cur_ext | ext_u
                eff_t = _select_dual_channel_true_ext(
                    combined_ext, ext_t_seg, ext_t_tone
                )
                if not eff_t:
                    continue
                subset_prec = len(ext_u & eff_t) / len(ext_u)
                if subset_prec + 1e-12 < subset_precision_threshold:
                    continue
                new_dice = _extension_dice(combined_ext, eff_t)
                dice_gain = new_dice - cur_dice
                if dice_gain <= 1e-12:
                    continue
                cand = (-subset_prec, -dice_gain, i_idx, t_idx, new_dice)
                if best_expand is None or cand[:4] < best_expand[:4]:
                    best_expand = cand
        if best_expand is None:
            break
        _, _, best_i, best_t, best_new_dice = best_expand
        matched_groups[best_t].append(best_i)
        matched_ext[best_t] = matched_ext[best_t] | inf_exts[best_i]
        matched_sim[best_t] = best_new_dice
        available_unmatched.remove(best_i)

    # Pass 2: Rescue previously unmatched observable truth rules with >= 2 constituents & Dice >= match_threshold.
    unmatched_obs_true = sorted(
        t_idx
        for t_idx in observable_true_indices
        if t_idx not in matched_groups
        and (len(true_exts[t_idx]) >= 1 or len(_tone_ext_for(t_idx)) >= 1)
    )
    while len(available_unmatched) >= 2 and unmatched_obs_true:
        best_rescue: tuple[float, float, int, list[int]] | None = None
        for t_idx in unmatched_obs_true:
            if t_idx in matched_groups:
                continue
            ext_t_seg = true_exts[t_idx]
            ext_t_tone = _tone_ext_for(t_idx)
            # Candidate channels: single channel when no dual-channel tone ext;
            # pure-seg, pure-tone, and mixed channels when dual-channel tone ext exists.
            channel_specs: list[tuple[str, frozenset[tuple[str, str, str]]]] = []
            if not ext_t_tone:
                if ext_t_seg:
                    channel_specs.append(("any", ext_t_seg))
            else:
                if ext_t_seg:
                    channel_specs.append(("seg", ext_t_seg))
                channel_specs.append(("tone", ext_t_tone))
                if ext_t_seg:
                    channel_specs.append(("mixed", ext_t_seg | ext_t_tone))

            for ch_mode, ext_t in channel_specs:
                cur_ext: frozenset[tuple[str, str, str]] = frozenset()
                cur_dice = 0.0
                group: list[int] = []
                prec_sum = 0.0
                pool = {
                    i_idx
                    for i_idx in available_unmatched
                    if not _is_blocked(t_idx, i_idx)
                }
                while pool:
                    best_step: tuple[float, float, int, float, float] | None = None
                    for i_idx in sorted(pool):
                        ext_u = inf_exts[i_idx]
                        if not ext_u or not ext_u.isdisjoint(cur_ext):
                            continue
                        if ch_mode == "seg" and any(
                            _is_tone_change_triple(tr) for tr in ext_u
                        ):
                            continue
                        if ch_mode == "tone" and any(
                            not _is_tone_change_triple(tr) for tr in ext_u
                        ):
                            continue
                        subset_prec = len(ext_u & ext_t) / len(ext_u)
                        if subset_prec + 1e-12 < subset_precision_threshold:
                            continue
                        new_dice = _extension_dice(cur_ext | ext_u, ext_t)
                        dice_gain = new_dice - cur_dice
                        if dice_gain <= 1e-12:
                            continue
                        step = (-subset_prec, -dice_gain, i_idx, subset_prec, new_dice)
                        if best_step is None or step[:3] < best_step[:3]:
                            best_step = step
                    if best_step is None:
                        break
                    _, _, chosen_i, chosen_prec, chosen_dice = best_step
                    group.append(chosen_i)
                    cur_ext = cur_ext | inf_exts[chosen_i]
                    cur_dice = chosen_dice
                    prec_sum += chosen_prec
                    pool.remove(chosen_i)
                if len(group) >= 2 and cur_dice + 1e-12 >= match_threshold:
                    if ch_mode == "mixed":
                        has_t = any(_is_tone_change_triple(tr) for tr in cur_ext)
                        has_s = any(not _is_tone_change_triple(tr) for tr in cur_ext)
                        if not (has_t and has_s):
                            continue
                    rescue_cand = (cur_dice, prec_sum / len(group), -t_idx, group)
                    if best_rescue is None or rescue_cand[:3] > best_rescue[:3]:
                        best_rescue = rescue_cand
        if best_rescue is None:
            break
        rescue_dice, _, neg_t, rescue_group = best_rescue
        rescue_t = -neg_t
        matched_groups[rescue_t] = rescue_group
        matched_sim[rescue_t] = rescue_dice
        available_unmatched.difference_update(rescue_group)

    return {
        t_idx: (tuple(sorted(group)), matched_sim[t_idx])
        for t_idx, group in sorted(matched_groups.items())
    }


def _rule_extension_similarity(
    inferred_ext: frozenset[tuple[str, str, str]],
    true_ext: frozenset[tuple[str, str, str]],
    inferred_concepts: frozenset[str],
    true_concepts: frozenset[str],
    inferred_op: str,
    true_op: str,
) -> float:
    """Compute Dice/F1 similarity between inferred and true rule change extensions."""
    if inferred_ext and true_ext:
        exact_inter = len(inferred_ext & true_ext)
        return (2.0 * exact_inter) / (len(inferred_ext) + len(true_ext))
    # Fallback strictly for abstract/prosodic rules without concrete segmental triples
    if (
        inferred_concepts
        and true_concepts
        and inferred_op == true_op
        and (
            (not inferred_ext and not true_ext)
            or inferred_op in {"tonogenesis_coda", "registrogenesis_onset"}
        )
    ):
        inter = len(inferred_concepts & true_concepts)
        if inter > 0:
            return (2.0 * inter) / (len(inferred_concepts) + len(true_concepts))
    return 0.0


def _rules_empirically_interact(
    r_a: SynthPhyloBranchRule,
    r_b: SynthPhyloBranchRule,
    alpha_a: tuple[frozenset[str], frozenset[str], frozenset[str]],
    alpha_b: tuple[frozenset[str], frozenset[str], frozenset[str]],
    concepts_a: frozenset[str],
    concepts_b: frozenset[str],
    parent_forms: Mapping[str, tuple[str, ...]],
    catalog: Mapping[str, frozenset[str]],
    *,
    engine: ForwardRuleEngine | None = None,
    syllable_grammar: SyllableGrammar | None = None,
    tone_inventory: Sequence[str] | Mapping[str, str] | None = None,
    tone_constraint_config: Mapping[str, Any] | None = None,
    active_stress_policy: str | None = None,
    syllable_grammar_b: SyllableGrammar | None = None,
    tone_inventory_b: Sequence[str] | Mapping[str, str] | None = None,
    tone_constraint_config_b: Mapping[str, Any] | None = None,
    active_stress_policy_b: str | None = None,
    parsed_a: ParsedForwardRule | None = None,
    parsed_b: ParsedForwardRule | None = None,
) -> bool:
    """Decide whether ordered true rule pair ``(r_a, r_b)`` is empirically order-identifiable."""
    ta, oa, ca = alpha_a
    tb, ob, cb = alpha_b
    structural_ops = {
        "delete",
        "epenthesis",
        "coalesce",
        "split",
        "metathesis",
        "compensatory_lengthening",
        "tonogenesis_coda",
    }

    alphabet_overlap = bool(
        (oa & (tb | cb))
        or (ta & (tb | ob | cb))
        or (ob & (ta | ca))
        or (tb & ca)
    )
    has_structural_op = (
        r_a.operation in structural_ops or r_b.operation in structural_ops
    )
    alphabet_interaction = bool(
        alphabet_overlap or (has_structural_op and bool(concepts_a & concepts_b))
    )

    eng = engine if engine is not None else _build_forward_engine_for_catalog(catalog)
    p_a = parsed_a
    if p_a is None:
        p_a, _ = _parse_dsl_with_forward_engine(
            eng,
            r_a.dsl_projection,
            r_a.operation,
            explicit_mapping=r_a.explicit_mapping,
            rule_id=r_a.rule_id,
        )
    p_b = parsed_b
    if p_b is None:
        p_b, _ = _parse_dsl_with_forward_engine(
            eng,
            r_b.dsl_projection,
            r_b.operation,
            explicit_mapping=r_b.explicit_mapping,
            rule_id=r_b.rule_id,
        )

    # Fallback for non-DSL / abstract prosodic rules that cannot be parsed into ForwardRuleEngine.
    if p_a is None or p_b is None:
        return bool(alphabet_interaction and (concepts_a & concepts_b))

    # Pure tone_drift rules operate strictly on the tonal tier and cannot empirically
    # interact with purely segmental rules (preventing pre/post tone_inventory clamping
    # or asymmetric sandhi artifacts in counterfactual reverse-order checks).
    a_is_td = r_a.rule_family == "tone_drift"
    b_is_td = r_b.rule_family == "tone_drift"
    if a_is_td or b_is_td:
        if a_is_td and b_is_td:
            if not alphabet_overlap:
                return False
        else:
            other_r, other_p = (r_b, p_b) if a_is_td else (r_a, p_a)
            if other_r.operation not in (
                "tonogenesis_coda",
                "registrogenesis_onset",
            ) and not ForwardRuleEngine._rule_references_explicit_tone(other_p):
                return False

    def _is_prosody_or_tone_coupled(pr: ParsedForwardRule) -> bool:
        return bool(
            pr.coupled_tone_value
            or pr.tone_split_high
            or pr.tone_split_low
            or pr.coupled_register_value
            or pr.environment_prosodic_anchor != "any"
            or any(
                m.prosodic_slot != "any"
                for m in (*pr.targets, *pr.left_context, *pr.right_context)
            )
            or pr.syllable_grammar_overrides
        )

    if not (
        alphabet_overlap
        or has_structural_op
        or _is_prosody_or_tone_coupled(p_a)
        or _is_prosody_or_tone_coupled(p_b)
    ):
        return False

    # Fallback when a synthetic fixture supplies no parent/stage forms at all.
    if not parent_forms:
        return bool(alphabet_interaction and (concepts_a & concepts_b))

    gram_b = syllable_grammar_b if syllable_grammar_b is not None else syllable_grammar
    tone_inv_a_eff = None if a_is_td else tone_inventory
    tone_cfg_a_eff = None if a_is_td else tone_constraint_config
    tone_inv_b_eff = (
        None
        if b_is_td
        else (tone_inventory_b if tone_inventory_b is not None else tone_inventory)
    )
    tone_cfg_b_eff = (
        None
        if b_is_td
        else (
            tone_constraint_config_b
            if tone_constraint_config_b is not None
            else tone_constraint_config
        )
    )
    stress_b = (
        active_stress_policy_b
        if active_stress_policy_b is not None
        else active_stress_policy
    )

    for _concept_id, toks in parent_forms.items():
        ab_mid, _ = _apply_dsl_rule_to_tokens(
            toks,
            r_a.dsl_projection,
            r_a.operation,
            catalog,
            explicit_mapping=r_a.explicit_mapping,
            engine=eng,
            parsed_rule=p_a,
            syllable_grammar=syllable_grammar,
            tone_inventory=tone_inv_a_eff,
            tone_constraint_config=tone_cfg_a_eff,
            active_stress_policy=active_stress_policy,
        )
        ba_mid, _ = _apply_dsl_rule_to_tokens(
            toks,
            r_b.dsl_projection,
            r_b.operation,
            catalog,
            explicit_mapping=r_b.explicit_mapping,
            engine=eng,
            parsed_rule=p_b,
            syllable_grammar=gram_b,
            tone_inventory=tone_inv_b_eff,
            tone_constraint_config=tone_cfg_b_eff,
            active_stress_policy=stress_b,
        )
        if ab_mid == toks and ba_mid == toks:
            continue
        ab_out = (
            ba_mid
            if ab_mid == toks
            else _apply_dsl_rule_to_tokens(
                ab_mid,
                r_b.dsl_projection,
                r_b.operation,
                catalog,
                explicit_mapping=r_b.explicit_mapping,
                engine=eng,
                parsed_rule=p_b,
                syllable_grammar=gram_b,
                tone_inventory=tone_inv_b_eff,
                tone_constraint_config=tone_cfg_b_eff,
                active_stress_policy=stress_b,
            )[0]
        )
        ba_out = (
            ab_mid
            if ba_mid == toks
            else _apply_dsl_rule_to_tokens(
                ba_mid,
                r_a.dsl_projection,
                r_a.operation,
                catalog,
                explicit_mapping=r_a.explicit_mapping,
                engine=eng,
                parsed_rule=p_a,
                syllable_grammar=syllable_grammar,
                tone_inventory=tone_inv_a_eff,
                tone_constraint_config=tone_cfg_a_eff,
                active_stress_policy=active_stress_policy,
            )[0]
        )
        if ab_out != ba_out:
            return True
    return False


def seed_proto_form_stress_marks(
    pf: SynthPhyloProtoForm,
    *,
    syllable_grammar: SyllableGrammar | None = None,
) -> tuple[str, ...]:
    """Seed ``pf.tokens`` with ``ˈ`` (primary) and ``ˌ`` (secondary) stress marks from truth indices.

    Prefers 0-based vowel-token ordinals (``stressed_vowel_indices`` /
    ``stressed_vowel_index``) over syllable ordinals (``stressed_syllable_indices`` /
    ``stressed_syllable_index``) so hiatus VV spans stay invariant across syllabifiers.
    When ``stressed_vowel_indices`` has ``>= 2`` indices (e.g. a multi-domain ``+``
    compound), stamps primary ``ˈ`` on the head domain (``pf.stressed_vowel_index``,
    defaulting to the first entry) and secondary ``ˌ`` on all remaining indices.
    """
    tokens = tuple(pf.tokens)
    if not tokens or any(has_stress_mark(tok) for tok in tokens):
        return tokens

    vowel_positions = [i for i, tok in enumerate(tokens) if is_vowel_segment(tok)]
    if pf.stressed_vowel_indices or pf.stressed_vowel_index is not None:
        if pf.stressed_vowel_indices:
            primary_v = (
                pf.stressed_vowel_index
                if pf.stressed_vowel_index is not None
                else pf.stressed_vowel_indices[0]
            )
            indices_v: list[int] = list(pf.stressed_vowel_indices)
            if primary_v not in indices_v:
                indices_v.append(primary_v)
        else:
            assert pf.stressed_vowel_index is not None
            primary_v = pf.stressed_vowel_index
            indices_v = [primary_v]

        out = list(tokens)
        for v_ord in indices_v:
            if 0 <= v_ord < len(vowel_positions):
                tok_idx = vowel_positions[v_ord]
                mark = PRIMARY_STRESS_MARK if v_ord == primary_v else SECONDARY_STRESS_MARK
                out[tok_idx] = apply_stress_mark(out[tok_idx], mark)
        return tuple(out)

    if pf.stressed_syllable_indices or pf.stressed_syllable_index is not None:
        gram = (
            syllable_grammar
            if syllable_grammar is not None
            else DEFAULT_SYLLABLE_GRAMMAR
        )
        prosody = analyze_prosodic_word(tokens, syllable_grammar=gram)
        if pf.stressed_syllable_indices:
            primary_s = (
                pf.stressed_syllable_index
                if pf.stressed_syllable_index is not None
                else pf.stressed_syllable_indices[0]
            )
            indices_s: list[int] = list(pf.stressed_syllable_indices)
            if primary_s not in indices_s:
                indices_s.append(primary_s)
        else:
            assert pf.stressed_syllable_index is not None
            primary_s = pf.stressed_syllable_index
            indices_s = [primary_s]

        out = list(tokens)
        for s_ord in indices_s:
            if 0 <= s_ord < len(prosody.syllables) and prosody.syllables[s_ord].nucleus_indices:
                tok_idx = prosody.syllables[s_ord].nucleus_indices[0]
                mark = PRIMARY_STRESS_MARK if s_ord == primary_s else SECONDARY_STRESS_MARK
                out[tok_idx] = apply_stress_mark(out[tok_idx], mark)
        return tuple(out)

    return tokens


def _normalize_branch_id_for_truth(
    branch_id: str,
    truth: SynthPhyloTruthBundle,
) -> str:
    if "->" in branch_id:
        p_raw, c_raw = branch_id.split("->", 1)
        return (
            f"{truth.strip_family_prefix(p_raw.strip())}"
            f"->{truth.strip_family_prefix(c_raw.strip())}"
        )
    return truth.strip_family_prefix(branch_id.strip())


def _extract_explicit_loan_entry_tokens(
    ev: SynthPhyloSimulationEvent,
) -> tuple[str, ...] | None:
    """Return adapted recipient entry tokens if explicitly embedded on ``ev.details``."""
    details = ev.details or {}
    for key in (
        "adapted_tokens",
        "entry_tokens",
        "borrowed_tokens",
        "recipient_tokens",
        "post_borrowing_tokens",
    ):
        val = details.get(key)
        if isinstance(val, str):
            toks = tuple(
                unicodedata.normalize("NFC", t) for t in val.split() if t.strip()
            )
            if toks:
                return toks
        elif isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
            toks = tuple(
                unicodedata.normalize("NFC", str(t))
                for t in val
                if str(t).strip()
            )
            if toks:
                return toks
    return None


def _reverse_single_triple_on_tokens(
    tokens: tuple[str, ...],
    bef_str: str,
    aft_str: str,
    *,
    rule: SynthPhyloBranchRule,
    parsed_rule: ParsedForwardRule | None,
    catalog: Mapping[str, frozenset[str]],
    engine: ForwardRuleEngine,
    syllable_grammar: SyllableGrammar | None = None,
    tone_inventory: Sequence[str] | Mapping[str, str] | None = None,
    tone_constraint_config: Mapping[str, Any] | None = None,
    active_stress_policy: str | None = None,
) -> tuple[tuple[str, ...], bool]:
    """Attempt to invert one post-loan ``(bef, aft)`` change triple on ``tokens``."""
    bef_toks = () if bef_str in _GAP_LITERALS else tuple(bef_str.split())
    aft_toks = () if aft_str in _GAP_LITERALS else tuple(aft_str.split())
    if not aft_toks and not bef_toks:
        return tokens, True

    def _replace_span(pos: int, span_len: int, repl: tuple[str, ...]) -> tuple[str, ...]:
        if span_len == 1 and len(repl) == 1:
            _, orig_stress = strip_stress_from_segment(tokens[pos])
            new_tok = apply_stress_mark(repl[0], orig_stress) if orig_stress else repl[0]
            return tokens[:pos] + (new_tok,) + tokens[pos + 1 :]
        return tokens[:pos] + repl + tokens[pos + span_len :]

    def _recovers_forward(cand: tuple[str, ...]) -> bool:
        if parsed_rule is None:
            return False
        fwd_out, _ = _apply_dsl_rule_to_tokens(
            cand,
            rule.dsl_projection,
            rule.operation,
            catalog,
            explicit_mapping=rule.explicit_mapping,
            engine=engine,
            parsed_rule=parsed_rule,
            syllable_grammar=syllable_grammar,
            tone_inventory=tone_inventory,
            tone_constraint_config=tone_constraint_config,
            active_stress_policy=active_stress_policy,
        )
        return strip_stress_from_segments(fwd_out) == strip_stress_from_segments(tokens)

    # Deletion (aft empty, bef non-empty): verify unique re-insertion position via forward replay.
    if not aft_toks:
        if parsed_rule is None:
            return tokens, False
        valid_cands: list[tuple[str, ...]] = []
        for pos in range(len(tokens) + 1):
            cand = tokens[:pos] + bef_toks + tokens[pos:]
            if _recovers_forward(cand):
                valid_cands.append(cand)
        if len(valid_cands) == 1:
            return valid_cands[0], True
        return tokens, False

    span_len = len(aft_toks)
    stripped_cur = tuple(strip_stress_marks(t) for t in tokens)
    match_positions = [
        pos
        for pos in range(len(stripped_cur) - span_len + 1)
        if stripped_cur[pos : pos + span_len] == aft_toks
    ]
    if not match_positions:
        return tokens, False
    if len(match_positions) == 1:
        return _replace_span(match_positions[0], span_len, bef_toks), True

    if parsed_rule is not None:
        valid_cands = []
        for pos in match_positions:
            cand = _replace_span(pos, span_len, bef_toks)
            if _recovers_forward(cand):
                valid_cands.append(cand)
        if len(valid_cands) == 1:
            return valid_cands[0], True
    return tokens, False


def _reconstruct_loan_entry_from_branch_end(
    end_tokens: tuple[str, ...],
    *,
    concept_id: str,
    ev_time_ky: float,
    branch_rules: Sequence[SynthPhyloBranchRule],
    rule_ext_by_branch_rule: Mapping[tuple[str, str], SynthPhyloRuleExtensionRecord],
    event_concepts_by_branch_rule: Mapping[tuple[str, str], set[str]],
    truth: SynthPhyloTruthBundle,
    catalog: Mapping[str, frozenset[str]],
    family_seg_set: frozenset[str],
    engine: ForwardRuleEngine,
    rule_ctx_by_key: Mapping[
        tuple[str, str],
        tuple[
            SyllableGrammar,
            Sequence[str] | Mapping[str, str] | None,
            Mapping[str, Any] | None,
            str | None,
            ParsedForwardRule | None,
        ],
    ],
) -> tuple[tuple[str, ...], set[str]]:
    """Invert post-``ev_time_ky`` rules on ``norm_ev_branch`` to recover the loan entry form.

    Returns ``(reconstructed_tokens, unreversed_post_loan_outputs)`` where any post-loan
    rule output segment that could not be unambiguously reversed is placed in
    ``unreversed_post_loan_outputs`` so downstream counterfactual ``r_a`` checks never
    false-trigger on segments introduced after loan entry.
    """
    post_rules = sorted(
        (r for r in branch_rules if float(r.time_from_root_ky) > ev_time_ky),
        key=lambda r: (float(r.time_from_root_ky), r.step_order, r.rule_id),
        reverse=True,
    )
    cur_tokens = end_tokens
    unreversed_outputs: set[str] = set()

    for rk in post_rules:
        r_key = (rk.branch_id, rk.rule_id)
        ext_rec = rule_ext_by_branch_rule.get(r_key)
        ctx = rule_ctx_by_key.get(r_key)
        if ctx is not None:
            rk_gram, rk_tone_inv, rk_tone_cfg, rk_stress, rk_parsed = ctx
        else:
            rk_gram = _resolve_branch_syllable_grammar(truth, rk.branch_id)
            rk_tone_inv = _resolve_branch_tone_inventory(
                truth, rk.branch_id, step_order=rk.step_order
            )
            rk_tone_cfg = _resolve_branch_tone_constraint_config(
                truth, rk.branch_id, step_order=rk.step_order
            )
            rk_stress = _resolve_node_stress_policy(
                truth,
                rk.branch_id.split("->", 1)[0].strip() if "->" in rk.branch_id else None,
            )
            rk_parsed, _ = _parse_dsl_with_forward_engine(
                engine,
                rk.dsl_projection,
                rk.operation,
                explicit_mapping=rk.explicit_mapping,
                rule_id=rk.rule_id,
            )

        if ext_rec is not None:
            raw_triples = (
                ext_rec.citation_extension_triples
                if ext_rec.citation_extension_triples is not None
                else ext_rec.extension_triples
            )
            cid_triples = [
                (strip_stress_marks(bef), strip_stress_marks(aft))
                for c_raw, bef, aft in raw_triples
                if truth.strip_family_prefix(c_raw) == concept_id
            ]
            for bef_s, aft_s in reversed(cid_triples):
                next_tokens, ok = _reverse_single_triple_on_tokens(
                    cur_tokens,
                    bef_s,
                    aft_s,
                    rule=rk,
                    parsed_rule=rk_parsed,
                    catalog=catalog,
                    engine=engine,
                    syllable_grammar=rk_gram,
                    tone_inventory=rk_tone_inv,
                    tone_constraint_config=rk_tone_cfg,
                    active_stress_policy=rk_stress,
                )
                if ok:
                    cur_tokens = next_tokens
                elif aft_s not in _GAP_LITERALS:
                    unreversed_outputs.add(aft_s)
                    unreversed_outputs.update(aft_s.split())
        elif concept_id in event_concepts_by_branch_rule.get(r_key, ()):
            # No rule_extensions record for rk, but events.json confirms rk affected concept_id:
            # conservatively guard all output segments of rk against false counterfactual triggers.
            _, rk_outputs, _ = _extract_true_rule_alphabets(rk, catalog, family_seg_set)
            unreversed_outputs.update(strip_stress_marks(s) for s in rk_outputs if s)

    return cur_tokens, unreversed_outputs


@dataclass
class _ChainEvalState:
    """Intermediate per-chain state between Phase 1 (Hungarian) and Phase 1b/2 (pinning & chronology)."""

    inf_branch: tuple[str, str]
    true_path: tuple[str, ...]
    path_true_rules: list[SynthPhyloBranchRule]
    true_exts: list[frozenset[tuple[str, str, str]]]
    true_tone_exts: list[frozenset[tuple[str, str, str]]]
    true_concepts_list: list[frozenset[str]]
    true_alphas: list[tuple[frozenset[str], frozenset[str], frozenset[str]]]
    stage_forms_before_rule: list[dict[str, tuple[str, ...]]]
    true_rule_eval_ctx: list[
        tuple[
            SyllableGrammar,
            Sequence[str] | Mapping[str, str] | None,
            Mapping[str, Any] | None,
            str | None,
            ParsedForwardRule | None,
        ]
    ]
    seg_inf_rules: list[InferredBranchRule]
    inf_exts: list[frozenset[tuple[str, str, str]]]
    inf_concepts_list: list[frozenset[str]]
    observable_true_indices: set[int]
    true_idx_to_inf_idx: dict[int, int]
    true_idx_to_sim: dict[int, float]
    coalesced_true_to_inf: dict[int, tuple[tuple[int, ...], float]]


def evaluate_branch_rules_axis(
    *,
    truth: SynthPhyloTruthBundle,
    inferred_rules: Sequence[InferredBranchRule],
    branch_to_true_path: Mapping[tuple[str, str], tuple[str, ...]],
    inferred_node_proto_forms: Mapping[str, Mapping[str, Sequence[str]]],
    matched_node_map: Mapping[str, str],
    forward_leaf_predictions: Mapping[str, Mapping[str, Sequence[str]]] = (),  # type: ignore[assignment]
    match_threshold: float = 0.50,
    node_tone_inventories: Mapping[str, Sequence[str] | Mapping[str, str]] | None = None,
    chain_orig_key_map: Mapping[tuple[str, str], tuple[str, str, str]] | None = None,
    composed_chain_branches: frozenset[tuple[str, str]] | None = None,
) -> RuleChronologyEvaluation:
    """Evaluate Axis 2: Hungarian rule extension matching, relative chronology & forward derivation.

    Parameters
    ----------
    branch_to_true_path:
        Maps each aligned inferred branch ``(inferred_parent, inferred_child)`` to the
        ordered tuple of true ``branch_id`` strings along its compressed path
        ``P*(u* ~> v*)`` (length 1 for exact edge match; length >= 2 for unresolved polytomies).
    """
    catalog = _build_class_catalog(truth)
    family_segments: set[str] = set()
    for inv in truth.proto_lexicons.node_inventories.values():
        family_segments.update(inv)
    for pf in truth.proto_lexicons.proto_forms:
        family_segments.update(
            t for t in pf.tokens if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
        )
    for row in truth.cldf_truth.forms_loans:
        family_segments.update(
            t for t in row.segments if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
        )
    family_seg_set = frozenset(family_segments)
    fwd_engine = _build_forward_engine_for_catalog(
        catalog,
        candidate_inventory=sorted(family_seg_set) if family_seg_set else None,
    )
    unparseable_rule_errors: dict[str, str] = {}

    # Index true parent proto-forms by (true_node_id, concept_id), seeding truth stress
    # marks (primary ˈ + secondary ˌ for multi-domain compounds) when recorded.
    node_stress_systems = truth.proto_lexicons.node_stress_systems
    true_proto_by_node: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
    proto_tokens_by_node_form_id: dict[tuple[str, str], tuple[str, ...]] = {}
    for pf in truth.proto_lexicons.proto_forms:
        raw_node_stress = (
            node_stress_systems.get(pf.node_id)
            or node_stress_systems.get(truth.strip_family_prefix(pf.node_id))
        )
        norm_det_stress = _normalize_deterministic_stress_policy(raw_node_stress)
        node_gram = _resolve_node_syllable_grammar(truth, pf.node_id)
        if (
            norm_det_stress is not None
            and "+" in pf.tokens
            and not pf.stressed_vowel_indices
            and not pf.stressed_syllable_indices
        ):
            seeded = pf.tokens
        elif (
            isinstance(raw_node_stress, str)
            and raw_node_stress.strip().lower() == "none"
        ):
            seeded = pf.tokens
        else:
            seeded = seed_proto_form_stress_marks(pf, syllable_grammar=node_gram)
        true_proto_by_node[pf.node_id][pf.concept_id] = seeded
        proto_tokens_by_node_form_id[(pf.node_id, pf.form_id)] = seeded

    # Index leaf loan forms strictly scoped by raw_language_id so a descendant leaf never
    # overwrites another leaf or substitutes for an internal recipient node.
    leaf_loan_tokens_by_lang_event: dict[tuple[str, str], tuple[str, ...]] = {}
    leaf_tokens_by_lang_form_id: dict[tuple[str, str], tuple[str, ...]] = {}
    leaf_loan_tokens_by_lang_concept: dict[tuple[str, str], tuple[str, ...]] = {}
    for row in truth.cldf_truth.forms_loans:
        if not row.segments:
            continue
        leaf_tokens_by_lang_form_id[(row.raw_language_id, row.raw_form_id)] = (
            row.segments
        )
        if row.loan_event_id:
            leaf_loan_tokens_by_lang_event[(row.raw_language_id, row.loan_event_id)] = (
                row.segments
            )
        if row.is_loan:
            leaf_loan_tokens_by_lang_concept[(row.raw_language_id, row.parameter_id)] = (
                row.segments
            )

    # Index true rule events -> affected concepts and prosody_shift / tone_loss / borrowing events by branch
    event_concepts_by_branch_rule: dict[tuple[str, str], set[str]] = defaultdict(set)
    prosody_events_by_branch: dict[str, list[SynthPhyloSimulationEvent]] = defaultdict(list)
    truth_prosody_timeline_by_branch: dict[str, list[SynthPhyloSimulationEvent]] = defaultdict(list)
    borrowing_events_by_branch: dict[str, list[SynthPhyloSimulationEvent]] = defaultdict(list)
    borrowing_times_by_branch_concept: dict[tuple[str, str], list[float]] = defaultdict(list)
    for ev in truth.events.events:
        norm_ev_branch = _normalize_branch_id_for_truth(ev.branch_id, truth)
        if ev.rule_id is not None:
            event_concepts_by_branch_rule[(ev.branch_id, ev.rule_id)].update(
                truth.strip_family_prefix(c) for c in ev.affected_concept_ids
            )
        if ev.event_kind == "prosody_shift":
            prosody_events_by_branch[ev.branch_id].append(ev)
            truth_prosody_timeline_by_branch[ev.branch_id].append(ev)
        elif ev.event_kind == "tone_loss":
            truth_prosody_timeline_by_branch[ev.branch_id].append(ev)
        elif ev.event_kind == "borrowing":
            borrowing_events_by_branch[norm_ev_branch].append(ev)
            ev_cids = [truth.strip_family_prefix(c) for c in ev.affected_concept_ids]
            if not ev_cids and isinstance(ev.details.get("concept_id"), str):
                raw_det_cid = str(ev.details["concept_id"]).strip()
                if raw_det_cid:
                    ev_cids = [truth.strip_family_prefix(raw_det_cid)]
            for cid_b in ev_cids:
                borrowing_times_by_branch_concept[(norm_ev_branch, cid_b)].append(
                    float(ev.time_from_root_ky)
                )
    for b_id in prosody_events_by_branch:
        prosody_events_by_branch[b_id].sort(
            key=lambda e: (e.step_order, e.time_from_root_ky, e.event_id)
        )
    for b_id in truth_prosody_timeline_by_branch:
        truth_prosody_timeline_by_branch[b_id].sort(
            key=lambda e: (e.step_order, e.time_from_root_ky, e.event_id)
        )
    for b_id in borrowing_events_by_branch:
        borrowing_events_by_branch[b_id].sort(
            key=lambda e: (e.time_from_root_ky, e.step_order, e.event_id)
        )
    for bc_key in borrowing_times_by_branch_concept:
        borrowing_times_by_branch_concept[bc_key].sort()

    # Index exact ground-truth rule extensions & virtual tone_drift rules via shared helper
    eff_truth = _effective_truth_rules_and_extensions(truth)
    effective_true_rules = eff_truth.rules
    rule_ext_by_branch_rule = eff_truth.rule_ext_by_branch_rule
    tone_ext_by_branch_rule = eff_truth.tone_ext_by_branch_rule
    unobservable_true_keys: set[tuple[str, str]] = set(eff_truth.unobservable_true_keys)

    # Group true rules by branch_id in chronological order
    true_rules_by_branch: dict[str, list[SynthPhyloBranchRule]] = defaultdict(list)
    true_rules_by_norm_branch: dict[str, list[SynthPhyloBranchRule]] = defaultdict(list)
    true_rule_time_map: dict[str, float] = {}
    for tr in effective_true_rules:
        true_rules_by_branch[tr.branch_id].append(tr)
        true_rules_by_norm_branch[_normalize_branch_id_for_truth(tr.branch_id, truth)].append(tr)
        true_rule_time_map[f"{tr.branch_id}:{tr.rule_id}"] = tr.time_from_root_ky
        true_rule_time_map.setdefault(tr.rule_id, tr.time_from_root_ky)
    for b_id in true_rules_by_branch:
        true_rules_by_branch[b_id].sort(key=lambda r: (r.step_order, r.time_from_root_ky, r.rule_id))
    for b_id in true_rules_by_norm_branch:
        true_rules_by_norm_branch[b_id].sort(
            key=lambda r: (r.step_order, r.time_from_root_ky, r.rule_id)
        )

    # Group inferred rules by (parent_id, child_id) in step_order
    inferred_by_branch: dict[tuple[str, str], list[InferredBranchRule]] = defaultdict(list)
    for ir in inferred_rules:
        inferred_by_branch[(ir.parent_id, ir.child_id)].append(ir)
    for b_key in inferred_by_branch:
        inferred_by_branch[b_key].sort(key=lambda r: (r.step_order, r.rule_id))

    matched_pairs: list[MatchedRulePair] = []
    inferred_to_true_rule_map: dict[str, str] = {}
    matched_true_keys: set[tuple[str, str]] = set()
    matched_inferred_keys: set[tuple[str, str, str]] = set()
    matched_true_by_op: dict[str, set[tuple[str, str]]] = defaultdict(set)
    matched_inferred_by_op: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    nat_class_f1s: list[float] = []

    coalesced_matches: list[CoalescedRuleMatch] = []
    coalesced_inferred_to_true_rule_map: dict[str, str] = {}
    coalesced_matched_true_keys: set[tuple[str, str]] = set()
    coalesced_matched_inferred_keys: set[tuple[str, str, str]] = set()
    coalesced_matched_unit_groups: set[frozenset[tuple[str, str, str]]] = set()
    visited_true_keys: set[tuple[str, str]] = set()
    multi_target_true_keys: set[tuple[str, str]] = set()

    interacting_pair_count = 0
    matched_interacting_pair_count = 0
    concordant_interacting_pair_count = 0
    tau_values: list[float] = []
    coalesced_matched_interacting_pair_count = 0
    coalesced_concordant_interacting_pair_count = 0
    coalesced_tau_values: list[float] = []
    # Deduplicated across compressed paths by true pair key (norm_ra_branch, ra_id, norm_rb_branch, rb_id):
    # maps key -> [earliest_witness_label, matched_occurrences, concordant_occurrences]
    loan_strat_pair_records: dict[
        tuple[str, str, str, str], tuple[str, int, int]
    ] = {}
    chain_states: list[_ChainEvalState] = []

    for inf_branch, true_path in sorted(branch_to_true_path.items()):
        inf_parent, inf_child = inf_branch
        true_parent = matched_node_map.get(inf_parent)
        branch_default_grammar = _resolve_branch_syllable_grammar(
            truth,
            true_path[0] if true_path else None,
            fallback_node_id=true_parent,
        )
        branch_default_tone_inv = _resolve_branch_tone_inventory(
            truth,
            true_path[-1] if true_path else None,
            fallback_node_id=true_parent,
            node_tone_inventories=node_tone_inventories,
        )
        branch_default_tone_cfg = _resolve_branch_tone_constraint_config(
            truth,
            true_path[-1] if true_path else None,
            fallback_node_id=true_parent,
        )

        # Concatenate true rules along the compressed path P*(u* ~> v*)
        path_true_rules: list[SynthPhyloBranchRule] = []
        for tb_id in true_path:
            path_true_rules.extend(true_rules_by_branch.get(tb_id, ()))

        branch_inf_rules = inferred_by_branch.get(inf_branch, [])

        # Determine starting forms at parent node for forward extension extraction
        base_true_forms: dict[str, tuple[str, ...]] = (
            dict(true_proto_by_node.get(true_parent, {})) if true_parent else {}
        )
        has_inferred_parent_forms = bool(
            inferred_node_proto_forms.get(inf_parent)
        )
        base_inf_forms: dict[str, tuple[str, ...]] = {
            cid: tuple(segs)
            for cid, segs in inferred_node_proto_forms.get(inf_parent, {}).items()
        } or dict(base_true_forms)

        # Compute true rule extensions sequentially along P* (preferring exact truth/rule_extensions.json).
        # If any rule along P* lacks a sidecar record (partial rule_extensions.json), advance
        # cur_true_forms even on recorded rules so downstream fallback replay never sees stale forms.
        has_missing_ext = any(
            (tr.branch_id, tr.rule_id) not in rule_ext_by_branch_rule
            and not (truth.rule_extensions is not None and tr.affected_form_count == 0)
            for tr in path_true_rules
        )
        true_exts: list[frozenset[tuple[str, str, str]]] = []
        true_tone_exts: list[frozenset[tuple[str, str, str]]] = []
        true_concepts_list: list[frozenset[str]] = []
        true_alphas: list[tuple[frozenset[str], frozenset[str], frozenset[str]]] = []
        track_interact_stages = len(path_true_rules) >= 2
        stage_forms_before_rule: list[dict[str, tuple[str, ...]]] = []
        true_rule_eval_ctx: list[
            tuple[
                SyllableGrammar,
                Sequence[str] | Mapping[str, str] | None,
                Mapping[str, Any] | None,
                str | None,
                ParsedForwardRule | None,
            ]
        ] = []
        cur_true_forms = dict(base_true_forms)
        interact_forms: dict[str, tuple[str, ...]] = (
            dict(base_true_forms) if track_interact_stages else {}
        )
        cur_true_branch_id: str | None = None
        cur_true_grammar: SyllableGrammar = (
            branch_default_grammar
            if branch_default_grammar is not None
            else DEFAULT_SYLLABLE_GRAMMAR
        )
        cur_true_stress_policy: str | None = _resolve_node_stress_policy(truth, true_parent)
        cur_true_prosody_cursor = 0
        if (
            cur_true_stress_policy in _DETERMINISTIC_STRESS_POLICIES
            and base_true_forms
            and (has_missing_ext or track_interact_stages)
        ):
            seeded_initial_forms = {
                cid: (
                    fwd_engine._apply_stress_policy_to_segments(
                        toks,
                        cur_true_stress_policy,
                        syllable_grammar=cur_true_grammar,
                    )
                    if toks and not any(has_stress_mark(t) for t in toks)
                    else toks
                )
                for cid, toks in base_true_forms.items()
            }
            if has_missing_ext:
                cur_true_forms = dict(seeded_initial_forms)
            if track_interact_stages:
                interact_forms = dict(seeded_initial_forms)

        for tr in path_true_rules:
            if tr.branch_id != cur_true_branch_id:
                cur_true_branch_id = tr.branch_id
                tb_parent = (
                    tr.branch_id.split("->", 1)[0].strip()
                    if "->" in tr.branch_id
                    else true_parent
                )
                cur_true_grammar = (
                    _resolve_branch_syllable_grammar(
                        truth, tr.branch_id, fallback_node_id=tb_parent or true_parent
                    )
                    or branch_default_grammar
                    or DEFAULT_SYLLABLE_GRAMMAR
                )
                cur_true_stress_policy = _resolve_node_stress_policy(
                    truth, tb_parent or true_parent
                )
                cur_true_prosody_cursor = 0
                if track_interact_stages and tb_parent and true_proto_by_node.get(tb_parent):
                    interact_forms = dict(true_proto_by_node[tb_parent])
                if cur_true_stress_policy in _DETERMINISTIC_STRESS_POLICIES:
                    if has_missing_ext and cur_true_forms:
                        cur_true_forms = {
                            cid: (
                                fwd_engine._apply_stress_policy_to_segments(
                                    toks,
                                    cur_true_stress_policy,
                                    syllable_grammar=cur_true_grammar,
                                )
                                if toks and not any(has_stress_mark(t) for t in toks)
                                else toks
                            )
                            for cid, toks in cur_true_forms.items()
                        }
                    if track_interact_stages and interact_forms:
                        interact_forms = {
                            cid: (
                                fwd_engine._apply_stress_policy_to_segments(
                                    toks,
                                    cur_true_stress_policy,
                                    syllable_grammar=cur_true_grammar,
                                )
                                if toks and not any(has_stress_mark(t) for t in toks)
                                else toks
                            )
                            for cid, toks in interact_forms.items()
                        }

            # Chronologically replay any mid-branch prosody_shift / tone_loss events up to tr.step_order.
            tb_prosody_evs = truth_prosody_timeline_by_branch.get(tr.branch_id, ())
            while (
                cur_true_prosody_cursor < len(tb_prosody_evs)
                and tb_prosody_evs[cur_true_prosody_cursor].step_order <= tr.step_order
            ):
                pev_t = tb_prosody_evs[cur_true_prosody_cursor]
                cur_true_prosody_cursor += 1
                prev_gram = cur_true_grammar
                cur_true_grammar, cur_true_stress_policy, raw_new_stress = (
                    _apply_prosody_event_to_state(
                        pev_t, cur_true_grammar, cur_true_stress_policy
                    )
                )
                if raw_new_stress is not None and raw_new_stress in (
                    *_DETERMINISTIC_STRESS_POLICIES,
                    "none",
                ):
                    if has_missing_ext and cur_true_forms:
                        cur_true_forms = {
                            cid: fwd_engine._apply_stress_policy_to_segments(
                                toks,
                                raw_new_stress,
                                syllable_grammar=cur_true_grammar,
                            )
                            for cid, toks in cur_true_forms.items()
                        }
                    if track_interact_stages and interact_forms:
                        interact_forms = {
                            cid: fwd_engine._apply_stress_policy_to_segments(
                                toks,
                                raw_new_stress,
                                syllable_grammar=cur_true_grammar,
                            )
                            for cid, toks in interact_forms.items()
                        }
                elif (
                    cur_true_grammar != prev_gram
                    and cur_true_stress_policy in _DETERMINISTIC_STRESS_POLICIES
                ):
                    if has_missing_ext and cur_true_forms:
                        cur_true_forms = {
                            cid: (
                                fwd_engine._apply_stress_policy_to_segments(
                                    toks,
                                    cur_true_stress_policy,
                                    syllable_grammar=cur_true_grammar,
                                )
                                if toks and any(has_stress_mark(t) for t in toks)
                                else toks
                            )
                            for cid, toks in cur_true_forms.items()
                        }
                    if track_interact_stages and interact_forms:
                        interact_forms = {
                            cid: (
                                fwd_engine._apply_stress_policy_to_segments(
                                    toks,
                                    cur_true_stress_policy,
                                    syllable_grammar=cur_true_grammar,
                                )
                                if toks and any(has_stress_mark(t) for t in toks)
                                else toks
                            )
                            for cid, toks in interact_forms.items()
                        }

            tr_grammar = cur_true_grammar
            tr_tone_inv = (
                _resolve_branch_tone_inventory(
                    truth,
                    tr.branch_id,
                    step_order=tr.step_order,
                    fallback_node_id=true_parent,
                    node_tone_inventories=node_tone_inventories,
                )
                or branch_default_tone_inv
            )
            tr_tone_cfg = _resolve_branch_tone_constraint_config(
                truth,
                tr.branch_id,
                step_order=tr.step_order,
                fallback_node_id=true_parent,
            )
            ext_rec = rule_ext_by_branch_rule.get((tr.branch_id, tr.rule_id))
            parsed_tr_stage: ParsedForwardRule | None = None
            parsed_tr_err: str | None = None
            need_parse = (
                track_interact_stages
                or (ext_rec is not None and has_missing_ext)
                or (
                    ext_rec is None
                    and not (truth.rule_extensions is not None and tr.affected_form_count == 0)
                )
            )
            if need_parse:
                parsed_tr_stage, parsed_tr_err = _parse_dsl_with_forward_engine(
                    fwd_engine,
                    tr.dsl_projection,
                    tr.operation,
                    explicit_mapping=tr.explicit_mapping,
                    rule_id=tr.rule_id,
                )

            if track_interact_stages:
                stage_forms_before_rule.append(dict(interact_forms))
                true_rule_eval_ctx.append(
                    (
                        tr_grammar,
                        tr_tone_inv,
                        tr_tone_cfg,
                        cur_true_stress_policy,
                        parsed_tr_stage,
                    )
                )
                if parsed_tr_stage is not None and interact_forms:
                    interact_forms = {
                        cid: _apply_dsl_rule_to_tokens(
                            toks,
                            tr.dsl_projection,
                            tr.operation,
                            catalog,
                            explicit_mapping=tr.explicit_mapping,
                            engine=fwd_engine,
                            parsed_rule=parsed_tr_stage,
                            syllable_grammar=tr_grammar,
                            tone_inventory=tr_tone_inv,
                            tone_constraint_config=tr_tone_cfg,
                            active_stress_policy=cur_true_stress_policy,
                        )[0]
                        for cid, toks in interact_forms.items()
                    }

            if ext_rec is not None:
                if ext_rec.citation_extension_triples is not None:
                    ext = frozenset(
                        (
                            truth.strip_family_prefix(cid),
                            strip_stress_marks(bef),
                            strip_stress_marks(aft),
                        )
                        for cid, bef, aft in ext_rec.citation_extension_triples
                    )
                    if ext_rec.citation_affected_concept_ids is not None:
                        ev_cids = {
                            truth.strip_family_prefix(c)
                            for c in ext_rec.citation_affected_concept_ids
                        } | {cid for cid, _, _ in ext}
                    else:
                        ev_cids = {cid for cid, _, _ in ext}
                else:
                    ext = frozenset(
                        (
                            truth.strip_family_prefix(cid),
                            strip_stress_marks(bef),
                            strip_stress_marks(aft),
                        )
                        for cid, bef, aft in ext_rec.extension_triples
                    )
                    ev_cids = (
                        {truth.strip_family_prefix(c) for c in ext_rec.affected_concept_ids}
                        | {cid for cid, _, _ in ext}
                        | set(event_concepts_by_branch_rule.get((tr.branch_id, tr.rule_id), ()))
                    )
                if has_missing_ext and parsed_tr_stage is not None:
                    cur_true_forms = {
                        cid: _apply_dsl_rule_to_tokens(
                            toks,
                            tr.dsl_projection,
                            tr.operation,
                            catalog,
                            explicit_mapping=tr.explicit_mapping,
                            engine=fwd_engine,
                            parsed_rule=parsed_tr_stage,
                            syllable_grammar=tr_grammar,
                            tone_inventory=tr_tone_inv,
                            tone_constraint_config=tr_tone_cfg,
                            active_stress_policy=cur_true_stress_policy,
                        )[0]
                        for cid, toks in cur_true_forms.items()
                    }
                t_tone_ext = tone_ext_by_branch_rule.get(
                    (tr.branch_id, tr.rule_id), frozenset()
                )
                if t_tone_ext:
                    ev_cids = set(ev_cids) | {cid for cid, _, _ in t_tone_ext}
                true_exts.append(ext)
                true_tone_exts.append(t_tone_ext)
                true_concepts_list.append(frozenset(ev_cids))
                true_alphas.append(_extract_true_rule_alphabets(tr, catalog, family_seg_set))
                continue
            if truth.rule_extensions is not None and tr.affected_form_count == 0:
                t_tone_ext = tone_ext_by_branch_rule.get(
                    (tr.branch_id, tr.rule_id), frozenset()
                )
                ev_cids = set(
                    event_concepts_by_branch_rule.get((tr.branch_id, tr.rule_id), ())
                ) | {cid for cid, _, _ in t_tone_ext}
                true_exts.append(frozenset())
                true_tone_exts.append(t_tone_ext)
                true_concepts_list.append(frozenset(ev_cids))
                true_alphas.append(_extract_true_rule_alphabets(tr, catalog, family_seg_set))
                continue

            ext = set()
            fallback_tone_ext: set[tuple[str, str, str]] = set()
            is_dual_op = tr.operation in ("tonogenesis_coda", "registrogenesis_onset")
            ev_cids = set(event_concepts_by_branch_rule.get((tr.branch_id, tr.rule_id), ()))
            parsed_tr = parsed_tr_stage
            tr_err = parsed_tr_err
            if parsed_tr is None:
                if tr_err:
                    unparseable_rule_errors[f"truth:{tr.branch_id}:{tr.rule_id}"] = tr_err
            else:
                next_forms: dict[str, tuple[str, ...]] = {}
                for cid, toks in cur_true_forms.items():
                    new_toks, changes = _apply_dsl_rule_to_tokens(
                        toks,
                        tr.dsl_projection,
                        tr.operation,
                        catalog,
                        explicit_mapping=tr.explicit_mapping,
                        engine=fwd_engine,
                        parsed_rule=parsed_tr,
                        syllable_grammar=tr_grammar,
                        tone_inventory=tr_tone_inv,
                        tone_constraint_config=tr_tone_cfg,
                        active_stress_policy=cur_true_stress_policy,
                    )
                    next_forms[cid] = new_toks
                    for bef, aft in changes:
                        triple = (cid, strip_stress_marks(bef), strip_stress_marks(aft))
                        if is_dual_op and _is_tone_change_triple(triple):
                            fallback_tone_ext.add(triple)
                        else:
                            ext.add(triple)
                        ev_cids.add(cid)
                cur_true_forms = next_forms
            t_tone_ext = (
                tone_ext_by_branch_rule.get((tr.branch_id, tr.rule_id), frozenset())
                | frozenset(fallback_tone_ext)
            )
            if t_tone_ext:
                ev_cids |= {cid for cid, _, _ in t_tone_ext}
            true_exts.append(frozenset(ext))
            true_tone_exts.append(t_tone_ext)
            true_concepts_list.append(frozenset(ev_cids))
            true_alphas.append(_extract_true_rule_alphabets(tr, catalog, family_seg_set))

        # Compute inferred rule extensions sequentially along (inf_parent -> inf_child),
        # threading branch `node_syllable_grammars` and `node_stress_systems[true_parent]`
        # as defaults and handling syllable-tier `STRESS > ...` and `SYLLABLE_GRAMMAR > ...`
        # directives without segmental FP penalties.
        path_stress_shift_events: list[tuple[SynthPhyloSimulationEvent, str]] = []
        for tb_id in true_path:
            for pev_cand in prosody_events_by_branch.get(tb_id, ()):
                pev_target = _extract_prosody_stress_shift_target(pev_cand)
                if pev_target is not None:
                    path_stress_shift_events.append((pev_cand, pev_target))
        used_stress_shift_ev_indices: set[int] = set()
        is_composed_chain = (
            composed_chain_branches is not None
            and inf_branch in composed_chain_branches
        )
        branch_key_str = f"{inf_parent}->{inf_child}"
        first_composed_orig_edge: tuple[str, str] | None = None
        cur_composed_orig_edge: tuple[str, str] | None = None
        has_upstream_edge_rule = False
        pending_edge_has_rule = False
        upstream_removed_segs: set[tuple[str, str]] = set()
        pending_edge_removed_segs: set[tuple[str, str]] = set()

        seg_inf_rules: list[InferredBranchRule] = []
        inf_exts: list[frozenset[tuple[str, str, str]]] = []
        inf_concepts_list: list[frozenset[str]] = []
        cur_inf_forms = dict(base_inf_forms)
        cur_inf_grammar: SyllableGrammar = (
            branch_default_grammar
            if branch_default_grammar is not None
            else DEFAULT_SYLLABLE_GRAMMAR
        )
        cur_inf_stress_policy: str | None = _resolve_node_stress_policy(truth, true_parent)
        if cur_inf_stress_policy in _DETERMINISTIC_STRESS_POLICIES and cur_inf_forms:
            cur_inf_forms = {
                cid: (
                    fwd_engine._apply_stress_policy_to_segments(
                        toks,
                        cur_inf_stress_policy,
                        syllable_grammar=cur_inf_grammar,
                    )
                    if toks and not any(has_stress_mark(t) for t in toks)
                    else toks
                )
                for cid, toks in cur_inf_forms.items()
            }
        for ir in branch_inf_rules:
            if is_stress_bookkeeper_rule(ir):
                if is_syllable_grammar_dsl(ir.dsl):
                    parsed_sg, sg_err = _parse_dsl_with_forward_engine(
                        fwd_engine, ir.dsl, ir.operation, rule_id=ir.rule_id
                    )
                    if parsed_sg is None:
                        if sg_err:
                            unparseable_rule_errors[
                                f"{inf_parent}->{inf_child}:{ir.rule_id}"
                            ] = sg_err
                    else:
                        cur_inf_grammar = cur_inf_grammar.with_overrides(
                            parsed_sg.syllable_grammar_overrides
                        )
                        if (
                            cur_inf_stress_policy in _DETERMINISTIC_STRESS_POLICIES
                            and cur_inf_forms
                        ):
                            cur_inf_forms = {
                                cid: (
                                    fwd_engine._apply_stress_policy_to_segments(
                                        toks,
                                        cur_inf_stress_policy,
                                        respect_compound_boundary=parsed_sg.respect_compound_boundary,
                                        syllable_grammar=cur_inf_grammar,
                                    )
                                    if toks and any(has_stress_mark(t) for t in toks)
                                    else toks
                                )
                                for cid, toks in cur_inf_forms.items()
                            }
                    continue
                # Replay stress shift onto cur_inf_forms so downstream @stressed/@unstressed rules see updated stress.
                inferred_stress_target: str | None = None
                if is_stress_shift_dsl(ir.dsl):
                    parsed_st, st_err = _parse_dsl_with_forward_engine(
                        fwd_engine, ir.dsl, ir.operation, rule_id=ir.rule_id
                    )
                    if parsed_st is None:
                        if st_err:
                            unparseable_rule_errors[
                                f"{inf_parent}->{inf_child}:{ir.rule_id}"
                            ] = st_err
                    else:
                        raw_lit = parsed_st.replacements[0].literal.strip().lower()
                        inferred_stress_target = raw_lit or None
                        cur_inf_stress_policy = _normalize_deterministic_stress_policy(
                            raw_lit
                        )
                        if cur_inf_forms:
                            next_inf_s: dict[str, tuple[str, ...]] = {}
                            for cid, toks in cur_inf_forms.items():
                                new_toks, _ = _apply_dsl_rule_to_tokens(
                                    toks,
                                    ir.dsl,
                                    ir.operation,
                                    catalog,
                                    engine=fwd_engine,
                                    parsed_rule=parsed_st,
                                    syllable_grammar=cur_inf_grammar,
                                    tone_inventory=branch_default_tone_inv,
                                    tone_constraint_config=branch_default_tone_cfg,
                                )
                                next_inf_s[cid] = new_toks
                            cur_inf_forms = next_inf_s
                if inferred_stress_target is not None:
                    matched_pev_idx: int | None = None
                    for pev_idx, (pev_cand, pev_target) in enumerate(
                        path_stress_shift_events
                    ):
                        if pev_idx in used_stress_shift_ev_indices:
                            continue
                        if pev_target == inferred_stress_target:
                            matched_pev_idx = pev_idx
                            break
                    if matched_pev_idx is not None:
                        used_stress_shift_ev_indices.add(matched_pev_idx)
                        pev = path_stress_shift_events[matched_pev_idx][0]
                        pev_key = f"{pev.branch_id}:{pev.event_id}"
                        true_rule_time_map[pev_key] = pev.time_from_root_ky
                        true_rule_time_map.setdefault(
                            pev.event_id, pev.time_from_root_ky
                        )
                        inferred_to_true_rule_map[ir.rule_id] = pev_key
                        inferred_to_true_rule_map[
                            f"{inf_parent}->{inf_child}:{ir.rule_id}"
                        ] = pev_key
                        coalesced_inferred_to_true_rule_map[ir.rule_id] = pev_key
                        coalesced_inferred_to_true_rule_map[
                            f"{inf_parent}->{inf_child}:{ir.rule_id}"
                        ] = pev_key
                continue

            seg_inf_rules.append(ir)
            ext = set()
            cids: set[str] = set()

            ir_orig_edge: tuple[str, str] | None = None
            if is_composed_chain and chain_orig_key_map is not None:
                o_info = chain_orig_key_map.get((branch_key_str, ir.rule_id))
                if o_info is not None:
                    ir_orig_edge = (o_info[0], o_info[1])
            if is_composed_chain and ir_orig_edge is not None:
                if first_composed_orig_edge is None:
                    first_composed_orig_edge = ir_orig_edge
                    cur_composed_orig_edge = ir_orig_edge
                elif ir_orig_edge != cur_composed_orig_edge:
                    if pending_edge_has_rule:
                        has_upstream_edge_rule = True
                    upstream_removed_segs.update(pending_edge_removed_segs)
                    pending_edge_has_rule = False
                    pending_edge_removed_segs.clear()
                    cur_composed_orig_edge = ir_orig_edge

            parsed_composed: ParsedForwardRule | None = None
            composed_parse_err: str | None = None
            replayed_ext: set[tuple[str, str, str]] = set()
            replayed_cids: set[str] = set()
            ran_composed_replay = False
            if is_composed_chain and has_inferred_parent_forms and cur_inf_forms:
                parsed_composed, composed_parse_err = _parse_dsl_with_forward_engine(
                    fwd_engine, ir.dsl, ir.operation, rule_id=ir.rule_id
                )
                if parsed_composed is not None:
                    ran_composed_replay = True
                    next_inf_c: dict[str, tuple[str, ...]] = {}
                    for cid, toks in cur_inf_forms.items():
                        new_toks, changes = _apply_dsl_rule_to_tokens(
                            toks,
                            ir.dsl,
                            ir.operation,
                            catalog,
                            engine=fwd_engine,
                            parsed_rule=parsed_composed,
                            syllable_grammar=cur_inf_grammar,
                            tone_inventory=branch_default_tone_inv,
                            tone_constraint_config=branch_default_tone_cfg,
                            active_stress_policy=cur_inf_stress_policy,
                        )
                        next_inf_c[cid] = new_toks
                        for bef, aft in changes:
                            bef_c = strip_stress_marks(bef)
                            aft_c = strip_stress_marks(aft)
                            if bef_c != aft_c:
                                replayed_ext.add((cid, bef_c, aft_c))
                                replayed_cids.add(cid)
                                if bef_c and bef_c != "Ø":
                                    pending_edge_removed_segs.add((cid, bef_c))
                    cur_inf_forms = next_inf_c
                pending_edge_has_rule = True

            is_downstream_after_upstream = (
                is_composed_chain
                and has_inferred_parent_forms
                and ran_composed_replay
                and has_upstream_edge_rule
                and (
                    ir_orig_edge is None
                    or ir_orig_edge != first_composed_orig_edge
                )
            )

            local_src_segs: set[str] = set()
            if is_downstream_after_upstream and ir.affected_form_changes:
                for ch_s in ir.affected_form_changes:
                    if ch_s.source_segment:
                        s_c = strip_stress_marks(ch_s.source_segment)
                        if s_c and s_c != "Ø":
                            local_src_segs.add(s_c)
                    elif ch_s.before_tokens or ch_s.after_tokens:
                        b_c = strip_stress_from_segments(ch_s.before_tokens)
                        a_c = strip_stress_from_segments(ch_s.after_tokens)
                        al_s, ar_s = levenshtein_align(b_c, a_c)
                        for a_s, b_s in zip(al_s, ar_s, strict=True):
                            if a_s != b_s and a_s and a_s != "Ø":
                                local_src_segs.add(a_s)
            upstream_removed_types = {seg for _c, seg in upstream_removed_segs}
            bled_to_zero_by_upstream = (
                is_downstream_after_upstream
                and not replayed_ext
                and bool(local_src_segs & upstream_removed_types)
            )

            if bled_to_zero_by_upstream:
                # Downstream rule on a multi-edge composed chain was 100% bled to 0 e2e
                # applications by upstream chain rules that eliminated its target segments
                # (stale intermediate proto-lexicon).
                pass
            elif ir.affected_form_changes:
                for ch in ir.affected_form_changes:
                    cid_clean = truth.strip_family_prefix(ch.concept_id)
                    if ch.source_segment or ch.target_segment:
                        src_c = strip_stress_marks(ch.source_segment)
                        tgt_c = strip_stress_marks(ch.target_segment)
                        if src_c != tgt_c:
                            triple = (cid_clean, src_c, tgt_c)
                            if (
                                is_downstream_after_upstream
                                and (cid_clean, src_c) in upstream_removed_segs
                                and triple not in replayed_ext
                            ):
                                continue
                            ext.add(triple)
                            cids.add(cid_clean)
                    elif ch.before_tokens or ch.after_tokens:
                        b_clean = strip_stress_from_segments(ch.before_tokens)
                        a_clean = strip_stress_from_segments(ch.after_tokens)
                        al, ar = levenshtein_align(b_clean, a_clean)
                        for a, b in zip(al, ar, strict=True):
                            if a != b:
                                src_c = a or "Ø"
                                tgt_c = b or "Ø"
                                triple = (cid_clean, src_c, tgt_c)
                                if (
                                    is_downstream_after_upstream
                                    and (cid_clean, src_c) in upstream_removed_segs
                                    and triple not in replayed_ext
                                ):
                                    continue
                                ext.add(triple)
                                cids.add(cid_clean)
            elif ran_composed_replay:
                ext.update(replayed_ext)
                cids.update(replayed_cids)
            else:
                if is_composed_chain and has_inferred_parent_forms and cur_inf_forms:
                    parsed_ir, ir_err = parsed_composed, composed_parse_err
                else:
                    parsed_ir, ir_err = _parse_dsl_with_forward_engine(
                        fwd_engine, ir.dsl, ir.operation, rule_id=ir.rule_id
                    )
                if parsed_ir is None:
                    if ir_err:
                        unparseable_rule_errors[
                            f"{inf_parent}->{inf_child}:{ir.rule_id}"
                        ] = ir_err
                else:
                    next_inf: dict[str, tuple[str, ...]] = {}
                    for cid, toks in cur_inf_forms.items():
                        new_toks, changes = _apply_dsl_rule_to_tokens(
                            toks,
                            ir.dsl,
                            ir.operation,
                            catalog,
                            engine=fwd_engine,
                            parsed_rule=parsed_ir,
                            syllable_grammar=cur_inf_grammar,
                            tone_inventory=branch_default_tone_inv,
                            tone_constraint_config=branch_default_tone_cfg,
                            active_stress_policy=cur_inf_stress_policy,
                        )
                        next_inf[cid] = new_toks
                        for bef, aft in changes:
                            bef_c = strip_stress_marks(bef)
                            aft_c = strip_stress_marks(aft)
                            if bef_c != aft_c:
                                ext.add((cid, bef_c, aft_c))
                                cids.add(cid)
                    cur_inf_forms = next_inf
            inf_exts.append(frozenset(ext))
            inf_concepts_list.append(frozenset(cids))

        # Track observable multi-target truth rules with non-empty extension for series_generalization_rate
        observable_true_indices: set[int] = set()
        for t_idx, tr in enumerate(path_true_rules):
            t_key = (tr.branch_id, tr.rule_id)
            visited_true_keys.add(t_key)
            if t_key not in unobservable_true_keys:
                observable_true_indices.add(t_idx)
                if len(true_alphas[t_idx][0]) >= 2 and (
                    len(true_exts[t_idx]) > 0 or len(true_tone_exts[t_idx]) > 0
                ):
                    multi_target_true_keys.add(t_key)

        # Phase 1: Build threshold-gated dual-channel similarity matrix & run pure-Python Hungarian matching
        true_idx_to_inf_idx: dict[int, int] = {}
        true_idx_to_sim: dict[int, float] = {}
        if seg_inf_rules and path_true_rules:
            sim_matrix: list[list[float]] = []
            for i_idx, ir in enumerate(seg_inf_rules):
                row_sims: list[float] = []
                for t_idx, tr in enumerate(path_true_rules):
                    if (tr.branch_id, tr.rule_id) in unobservable_true_keys:
                        row_sims.append(0.0)
                        continue
                    eff_true_ext = _select_dual_channel_true_ext(
                        inf_exts[i_idx],
                        true_exts[t_idx],
                        true_tone_exts[t_idx],
                    )
                    sim = _rule_extension_similarity(
                        inf_exts[i_idx],
                        eff_true_ext,
                        inf_concepts_list[i_idx],
                        true_concepts_list[t_idx],
                        ir.operation,
                        tr.operation,
                    )
                    # Zero out sub-threshold edges BEFORE Hungarian matching so two sub-threshold
                    # edges (e.g. 0.49 + 0.49 = 0.98) can never steal a valid >= threshold match (0.60).
                    row_sims.append(sim if sim >= match_threshold else 0.0)
                sim_matrix.append(row_sims)

            assignments = hungarian_max_weight_matching(sim_matrix)
            for i_idx, t_idx, sim in assignments:
                if sim < match_threshold:
                    continue
                true_idx_to_inf_idx[t_idx] = i_idx
                true_idx_to_sim[t_idx] = sim

        chain_states.append(
            _ChainEvalState(
                inf_branch=inf_branch,
                true_path=true_path,
                path_true_rules=path_true_rules,
                true_exts=true_exts,
                true_tone_exts=true_tone_exts,
                true_concepts_list=true_concepts_list,
                true_alphas=true_alphas,
                stage_forms_before_rule=stage_forms_before_rule,
                true_rule_eval_ctx=true_rule_eval_ctx,
                seg_inf_rules=seg_inf_rules,
                inf_exts=inf_exts,
                inf_concepts_list=inf_concepts_list,
                observable_true_indices=observable_true_indices,
                true_idx_to_inf_idx=true_idx_to_inf_idx,
                true_idx_to_sim=true_idx_to_sim,
                coalesced_true_to_inf={},
            )
        )

    def _orig_key_for(state: _ChainEvalState, i_idx: int) -> tuple[str, str, str]:
        inf_p, inf_c = state.inf_branch
        ir = state.seg_inf_rules[i_idx]
        if chain_orig_key_map is None:
            return (inf_p, inf_c, ir.rule_id)
        return chain_orig_key_map.get(
            (f"{inf_p}->{inf_c}", ir.rule_id),
            (inf_p, inf_c, ir.rule_id),
        )

    # Step A (Cross-chain 1-to-1 Hungarian pinning when chain_orig_key_map is supplied):
    # Pin each original submission rule orig_key to AT MOST ONE winning (true_branch, true_rule_id)
    # target T*, retaining all chains that share the SAME winning T* (e.g. shared ancestor branch)
    # while eliminating divergent cross-chain duplicate matches.
    pinned_orig_to_true: dict[tuple[str, str, str], tuple[str, str]] = {}
    if chain_orig_key_map is not None:
        # orig_key -> t_key -> list[(sim, inf_order, true_order)]
        p1_candidates: dict[
            tuple[str, str, str],
            dict[tuple[str, str], list[tuple[float, int, int]]],
        ] = defaultdict(lambda: defaultdict(list))
        for st in chain_states:
            for t_idx, i_idx in st.true_idx_to_inf_idx.items():
                tr = st.path_true_rules[t_idx]
                orig_k = _orig_key_for(st, i_idx)
                t_key = (tr.branch_id, tr.rule_id)
                p1_candidates[orig_k][t_key].append(
                    (st.true_idx_to_sim[t_idx], i_idx, t_idx)
                )
        for orig_k, targets_map in p1_candidates.items():
            winning_t_key = max(
                targets_map.keys(),
                key=lambda tk: (
                    round(max(rec[0] for rec in targets_map[tk]), 12),
                    len(targets_map[tk]),
                    -min(rec[1] for rec in targets_map[tk]),
                    -min(rec[2] for rec in targets_map[tk]),
                    tk[0],
                    tk[1],
                ),
            )
            pinned_orig_to_true[orig_k] = winning_t_key
        for st in chain_states:
            for t_idx in list(st.true_idx_to_inf_idx.keys()):
                i_idx = st.true_idx_to_inf_idx[t_idx]
                tr = st.path_true_rules[t_idx]
                orig_k = _orig_key_for(st, i_idx)
                win_t = pinned_orig_to_true.get(orig_k)
                if win_t is not None and (tr.branch_id, tr.rule_id) != win_t:
                    del st.true_idx_to_inf_idx[t_idx]
                    st.true_idx_to_sim.pop(t_idx, None)

    # Step B (Per-chain residual absorption + cross-chain rescue/expansion pinning):
    for st in chain_states:
        if st.seg_inf_rules and st.path_true_rules:
            blocked_for_true: dict[int, set[int]] | None = None
            if chain_orig_key_map is not None and pinned_orig_to_true:
                blocked_for_true = {}
                for t_idx, tr in enumerate(st.path_true_rules):
                    t_key = (tr.branch_id, tr.rule_id)
                    b_set = {
                        i_idx
                        for i_idx in range(len(st.seg_inf_rules))
                        if (
                            (win_t := pinned_orig_to_true.get(_orig_key_for(st, i_idx)))
                            is not None
                            and win_t != t_key
                        )
                    }
                    if b_set:
                        blocked_for_true[t_idx] = b_set
            st.coalesced_true_to_inf = _residual_absorption_pass(
                true_exts=st.true_exts,
                inf_exts=st.inf_exts,
                observable_true_indices=st.observable_true_indices,
                hungarian_true_to_inf=st.true_idx_to_inf_idx,
                hungarian_true_to_sim=st.true_idx_to_sim,
                match_threshold=match_threshold,
                true_tone_exts=st.true_tone_exts,
                blocked_inf_indices_for_true=blocked_for_true,
            )

    if chain_orig_key_map is not None:
        # Resolve any cross-chain residual absorption conflict where a previously unpinned
        # orig_key was absorbed/rescued into multiple distinct true targets T_a != T_b.
        p1b_candidates: dict[
            tuple[str, str, str],
            dict[tuple[str, str], list[tuple[float, int, int]]],
        ] = defaultdict(lambda: defaultdict(list))
        for st in chain_states:
            for t_idx, (inf_indices, c_sim) in st.coalesced_true_to_inf.items():
                tr = st.path_true_rules[t_idx]
                t_key = (tr.branch_id, tr.rule_id)
                for i_idx in inf_indices:
                    orig_k = _orig_key_for(st, i_idx)
                    if orig_k in pinned_orig_to_true:
                        continue
                    p1b_candidates[orig_k][t_key].append((c_sim, i_idx, t_idx))

        p1b_winners: dict[tuple[str, str, str], tuple[str, str]] = {}
        for orig_k, targets_map in p1b_candidates.items():
            if len(targets_map) > 1:
                p1b_winners[orig_k] = max(
                    targets_map.keys(),
                    key=lambda tk: (
                        round(max(rec[0] for rec in targets_map[tk]), 12),
                        len(targets_map[tk]),
                        -min(rec[1] for rec in targets_map[tk]),
                        -min(rec[2] for rec in targets_map[tk]),
                        tk[0],
                        tk[1],
                    ),
                )

        if p1b_winners:
            for st in chain_states:
                for t_idx in list(st.coalesced_true_to_inf.keys()):
                    inf_indices, _c_sim = st.coalesced_true_to_inf[t_idx]
                    tr = st.path_true_rules[t_idx]
                    t_key = (tr.branch_id, tr.rule_id)
                    kept_indices = tuple(
                        i_idx
                        for i_idx in inf_indices
                        if (
                            (win_t := p1b_winners.get(_orig_key_for(st, i_idx))) is None
                            or win_t == t_key
                        )
                    )
                    if len(kept_indices) == len(inf_indices):
                        continue
                    if not kept_indices:
                        del st.coalesced_true_to_inf[t_idx]
                        continue
                    if t_idx in st.true_idx_to_inf_idx:
                        if len(kept_indices) == 1:
                            new_sim = st.true_idx_to_sim[t_idx]
                        else:
                            union_ext = frozenset().union(
                                *(st.inf_exts[i] for i in kept_indices)
                            )
                            eff_t = _select_dual_channel_true_ext(
                                union_ext,
                                st.true_exts[t_idx],
                                st.true_tone_exts[t_idx],
                            )
                            new_sim = max(
                                _extension_dice(union_ext, eff_t),
                                st.true_idx_to_sim[t_idx],
                            )
                        st.coalesced_true_to_inf[t_idx] = (kept_indices, new_sim)
                    else:
                        union_ext = frozenset().union(
                            *(st.inf_exts[i] for i in kept_indices)
                        )
                        eff_t = _select_dual_channel_true_ext(
                            union_ext,
                            st.true_exts[t_idx],
                            st.true_tone_exts[t_idx],
                        )
                        new_sim = _extension_dice(union_ext, eff_t)
                        if new_sim + 1e-12 >= match_threshold:
                            st.coalesced_true_to_inf[t_idx] = (kept_indices, new_sim)
                        else:
                            del st.coalesced_true_to_inf[t_idx]

    # Step C: Emit pinned Phase 1 / Phase 1b matches & run Phase 2 chronology strictly over pinned matches.
    for st in chain_states:
        inf_parent, inf_child = st.inf_branch
        true_path = st.true_path
        path_true_rules = st.path_true_rules
        true_concepts_list = st.true_concepts_list
        true_alphas = st.true_alphas
        stage_forms_before_rule = st.stage_forms_before_rule
        true_rule_eval_ctx = st.true_rule_eval_ctx
        seg_inf_rules = st.seg_inf_rules
        true_idx_to_inf_idx = st.true_idx_to_inf_idx
        true_idx_to_sim = st.true_idx_to_sim
        coalesced_true_to_inf = st.coalesced_true_to_inf

        for i_idx, t_idx in sorted(
            ((i_val, t_val) for t_val, i_val in true_idx_to_inf_idx.items())
        ):
            sim = true_idx_to_sim[t_idx]
            ir = seg_inf_rules[i_idx]
            tr = path_true_rules[t_idx]
            matched_true_keys.add((tr.branch_id, tr.rule_id))
            matched_inferred_keys.add((inf_parent, inf_child, ir.rule_id))
            matched_true_by_op[tr.operation].add((tr.branch_id, tr.rule_id))
            matched_inferred_by_op[ir.operation].add((inf_parent, inf_child, ir.rule_id))
            inferred_to_true_rule_map[ir.rule_id] = f"{tr.branch_id}:{tr.rule_id}"
            inferred_to_true_rule_map[f"{inf_parent}->{inf_child}:{ir.rule_id}"] = (
                f"{tr.branch_id}:{tr.rule_id}"
            )

            # Natural-class generalization F1 for concerted natural-class rules
            true_targets = true_alphas[t_idx][0]
            inf_targets = _extract_inferred_rule_target_class(ir, catalog)
            nc_f1: float | None = None
            if len(true_targets) >= 2 or len(inf_targets) >= 2 or ir.referenced_class_ids:
                if true_targets and inf_targets:
                    inter = len(true_targets & inf_targets)
                    nc_f1 = (2.0 * inter) / (len(true_targets) + len(inf_targets))
                    nat_class_f1s.append(nc_f1)

            matched_pairs.append(
                MatchedRulePair(
                    inferred_rule_id=ir.rule_id,
                    true_rule_id=tr.rule_id,
                    inferred_branch=f"{inf_parent}->{inf_child}",
                    true_branch=tr.branch_id,
                    true_operation=tr.operation,
                    similarity=sim,
                    inferred_order=i_idx,
                    true_order=t_idx,
                    true_time_from_root_ky=tr.time_from_root_ky,
                    natural_class_f1=nc_f1,
                )
            )

        if coalesced_true_to_inf:
            inf_branch_str = f"{inf_parent}->{inf_child}"
            for t_idx, (inf_indices, c_sim) in sorted(coalesced_true_to_inf.items()):
                tr = path_true_rules[t_idx]
                t_key = (tr.branch_id, tr.rule_id)
                t_target_str = f"{tr.branch_id}:{tr.rule_id}"
                coalesced_matched_true_keys.add(t_key)
                unit_keys = frozenset(
                    (inf_parent, inf_child, seg_inf_rules[i].rule_id)
                    for i in inf_indices
                )
                coalesced_matched_inferred_keys.update(unit_keys)
                coalesced_matched_unit_groups.add(unit_keys)
                for i_c in inf_indices:
                    ir_c = seg_inf_rules[i_c]
                    coalesced_inferred_to_true_rule_map[ir_c.rule_id] = t_target_str
                    coalesced_inferred_to_true_rule_map[
                        f"{inf_branch_str}:{ir_c.rule_id}"
                    ] = t_target_str
                coalesced_matches.append(
                    CoalescedRuleMatch(
                        true_rule_id=tr.rule_id,
                        true_branch=tr.branch_id,
                        inferred_branch=inf_branch_str,
                        true_operation=tr.operation,
                        constituent_rule_ids=tuple(
                            seg_inf_rules[i].rule_id for i in inf_indices
                        ),
                        constituent_branches=tuple(
                            inf_branch_str for _ in inf_indices
                        ),
                        constituent_orders=inf_indices,
                        similarity=min(1.0, max(0.0, float(c_sim))),
                        true_order=t_idx,
                        true_time_from_root_ky=tr.time_from_root_ky,
                        was_rescued=(t_idx not in true_idx_to_inf_idx),
                        was_expanded=(
                            t_idx in true_idx_to_inf_idx and len(inf_indices) > 1
                        ),
                    )
                )

        # Evaluate relative chronology strictly over empirically order-identifiable interacting pairs
        # (and separately record loan-stratified commuting rule-pair diagnostics without folding them
        # into relative_order_precedence_accuracy).
        branch_interacting_true_ranks: list[int] = []
        branch_interacting_inf_ranks: list[int] = []
        branch_matched_interacting_indices: set[int] = set()
        coalesced_branch_matched_interacting_indices: set[int] = set()
        path_borrowing_events: list[tuple[str, SynthPhyloSimulationEvent]] = []
        path_borrowing_times_by_concept: dict[str, list[float]] = defaultdict(list)
        for tb_id in true_path:
            norm_tb = _normalize_branch_id_for_truth(tb_id, truth)
            for bev in borrowing_events_by_branch.get(norm_tb, ()):
                path_borrowing_events.append((norm_tb, bev))
                bev_cids = [truth.strip_family_prefix(c) for c in bev.affected_concept_ids]
                if not bev_cids and isinstance(bev.details.get("concept_id"), str):
                    raw_bc = str(bev.details["concept_id"]).strip()
                    if raw_bc:
                        bev_cids = [truth.strip_family_prefix(raw_bc)]
                for bc_id in bev_cids:
                    path_borrowing_times_by_concept[bc_id].append(float(bev.time_from_root_ky))
        path_borrowing_events.sort(
            key=lambda item: (
                item[1].time_from_root_ky,
                item[1].step_order,
                item[1].event_id,
            )
        )
        for bc_id in path_borrowing_times_by_concept:
            path_borrowing_times_by_concept[bc_id].sort()
        path_rule_ctx_by_key = {
            (path_true_rules[idx].branch_id, path_true_rules[idx].rule_id): true_rule_eval_ctx[idx]
            for idx in range(len(path_true_rules))
            if idx < len(true_rule_eval_ctx)
        }
        reconstructed_entry_cache: dict[
            tuple[str, str, str], tuple[tuple[str, ...], set[str]]
        ] = {}
        for a in range(len(path_true_rules) - 1):
            if (path_true_rules[a].branch_id, path_true_rules[a].rule_id) in unobservable_true_keys:
                continue
            gram_a, tone_inv_a, tone_cfg_a, stress_a, p_a = true_rule_eval_ctx[a]
            stage_a_forms = stage_forms_before_rule[a]
            for b in range(a + 1, len(path_true_rules)):
                if (path_true_rules[b].branch_id, path_true_rules[b].rule_id) in unobservable_true_keys:
                    continue
                gram_b, tone_inv_b, tone_cfg_b, stress_b, p_b = true_rule_eval_ctx[b]
                if not _rules_empirically_interact(
                    path_true_rules[a],
                    path_true_rules[b],
                    true_alphas[a],
                    true_alphas[b],
                    true_concepts_list[a],
                    true_concepts_list[b],
                    stage_a_forms,
                    catalog,
                    engine=fwd_engine,
                    syllable_grammar=gram_a,
                    tone_inventory=tone_inv_a,
                    tone_constraint_config=tone_cfg_a,
                    active_stress_policy=stress_a,
                    syllable_grammar_b=gram_b,
                    tone_inventory_b=tone_inv_b,
                    tone_constraint_config_b=tone_cfg_b,
                    active_stress_policy_b=stress_b,
                    parsed_a=p_a,
                    parsed_b=p_b,
                ):
                    # Diagnostic-only check: does a loan enter strictly between commuting (r_a, r_b)
                    # that would have undergone r_a AND subsequently underwent r_b?
                    if path_borrowing_events and p_a is not None:
                        ra = path_true_rules[a]
                        rb = path_true_rules[b]
                        t_a = float(ra.time_from_root_ky)
                        t_b = float(rb.time_from_root_ky)
                        if t_a < t_b:
                            norm_ra_branch = _normalize_branch_id_for_truth(ra.branch_id, truth)
                            norm_rb_branch = _normalize_branch_id_for_truth(rb.branch_id, truth)
                            has_exact_rb_ext = (
                                (rb.branch_id, rb.rule_id) in rule_ext_by_branch_rule
                                or (
                                    truth.rule_extensions is not None
                                    and rb.affected_form_count == 0
                                )
                            )
                            witness_label: str | None = None
                            for norm_ev_branch, bev in path_borrowing_events:
                                t_ev = float(bev.time_from_root_ky)
                                if not (t_a < t_ev < t_b):
                                    continue
                                ev_cids = [
                                    truth.strip_family_prefix(c)
                                    for c in bev.affected_concept_ids
                                ]
                                if not ev_cids and isinstance(bev.details.get("concept_id"), str):
                                    raw_det_c = str(bev.details["concept_id"]).strip()
                                    if raw_det_c:
                                        ev_cids = [truth.strip_family_prefix(raw_det_c)]
                                ev_child = (
                                    norm_ev_branch.split("->", 1)[1]
                                    if "->" in norm_ev_branch
                                    else norm_ev_branch
                                )
                                ev_child_is_internal = ev_child in true_proto_by_node
                                explicit_toks = _extract_explicit_loan_entry_tokens(bev)
                                for cid_l in ev_cids:
                                    # Skip if a later borrowing anywhere along true_path overwrote cid_l before r_b.
                                    later_path_overwrite = any(
                                        t_ev < t_other < t_b
                                        for t_other in path_borrowing_times_by_concept.get(
                                            cid_l, ()
                                        )
                                    )
                                    if later_path_overwrite:
                                        continue
                                    is_explicit_entry = explicit_toks is not None
                                    entry_toks = explicit_toks
                                    unreversed_outputs: set[str] = set()
                                    if entry_toks is None:
                                        has_later_same_branch = any(
                                            t_other > t_ev
                                            for t_other in borrowing_times_by_branch_concept.get(
                                                (norm_ev_branch, cid_l), ()
                                            )
                                        )
                                        end_toks: tuple[str, ...] | None = None
                                        if ev_child_is_internal:
                                            for raw_fid in bev.affected_form_ids:
                                                end_toks = proto_tokens_by_node_form_id.get(
                                                    (ev_child, raw_fid)
                                                )
                                                if end_toks is not None:
                                                    break
                                            if end_toks is None and not has_later_same_branch:
                                                end_toks = true_proto_by_node.get(
                                                    ev_child, {}
                                                ).get(cid_l)
                                        else:
                                            end_toks = leaf_loan_tokens_by_lang_event.get(
                                                (ev_child, bev.event_id)
                                            )
                                            if end_toks is None:
                                                for raw_fid in bev.affected_form_ids:
                                                    end_toks = leaf_tokens_by_lang_form_id.get(
                                                        (ev_child, raw_fid)
                                                    )
                                                    if end_toks is not None:
                                                        break
                                            if end_toks is None and not has_later_same_branch:
                                                end_toks = leaf_loan_tokens_by_lang_concept.get(
                                                    (ev_child, cid_l)
                                                )
                                        if not end_toks:
                                            continue
                                        cache_key = (norm_ev_branch, bev.event_id, cid_l)
                                        if cache_key not in reconstructed_entry_cache:
                                            reconstructed_entry_cache[cache_key] = (
                                                _reconstruct_loan_entry_from_branch_end(
                                                    end_toks,
                                                    concept_id=cid_l,
                                                    ev_time_ky=t_ev,
                                                    branch_rules=true_rules_by_norm_branch.get(
                                                        norm_ev_branch, ()
                                                    ),
                                                    rule_ext_by_branch_rule=rule_ext_by_branch_rule,
                                                    event_concepts_by_branch_rule=event_concepts_by_branch_rule,
                                                    truth=truth,
                                                    catalog=catalog,
                                                    family_seg_set=family_seg_set,
                                                    engine=fwd_engine,
                                                    rule_ctx_by_key=path_rule_ctx_by_key,
                                                )
                                            )
                                        entry_toks, unreversed_outputs = (
                                            reconstructed_entry_cache[cache_key]
                                        )
                                    if not entry_toks:
                                        continue
                                    _, ch_a = _apply_dsl_rule_to_tokens(
                                        entry_toks,
                                        ra.dsl_projection,
                                        ra.operation,
                                        catalog,
                                        explicit_mapping=ra.explicit_mapping,
                                        engine=fwd_engine,
                                        parsed_rule=p_a,
                                        syllable_grammar=gram_a,
                                        tone_inventory=tone_inv_a,
                                        tone_constraint_config=tone_cfg_a,
                                        active_stress_policy=stress_a,
                                    )
                                    if not ch_a:
                                        continue
                                    if unreversed_outputs and all(
                                        strip_stress_marks(bef_c) in unreversed_outputs
                                        for bef_c, _ in ch_a
                                    ):
                                        continue
                                    underwent_b = cid_l in true_concepts_list[b]
                                    if (
                                        not underwent_b
                                        and not has_exact_rb_ext
                                        and p_b is not None
                                        and (is_explicit_entry or norm_ev_branch != norm_rb_branch)
                                    ):
                                        _, ch_b = _apply_dsl_rule_to_tokens(
                                            entry_toks,
                                            rb.dsl_projection,
                                            rb.operation,
                                            catalog,
                                            explicit_mapping=rb.explicit_mapping,
                                            engine=fwd_engine,
                                            parsed_rule=p_b,
                                            syllable_grammar=gram_b,
                                            tone_inventory=tone_inv_b,
                                            tone_constraint_config=tone_cfg_b,
                                            active_stress_policy=stress_b,
                                        )
                                        underwent_b = bool(ch_b)
                                    if underwent_b:
                                        branch_lbl = (
                                            norm_ra_branch
                                            if norm_ra_branch == norm_rb_branch
                                            else norm_ev_branch
                                        )
                                        witness_label = (
                                            f"{branch_lbl}:{ra.rule_id}"
                                            f"<{cid_l}@{t_ev:.3f}ky<{rb.rule_id}"
                                        )
                                        break
                                if witness_label is not None:
                                    break
                            if witness_label is not None:
                                pair_key = (
                                    norm_ra_branch,
                                    ra.rule_id,
                                    norm_rb_branch,
                                    rb.rule_id,
                                )
                                is_pair_matched = (
                                    a in true_idx_to_inf_idx and b in true_idx_to_inf_idx
                                )
                                is_pair_conc = (
                                    is_pair_matched
                                    and true_idx_to_inf_idx[a] < true_idx_to_inf_idx[b]
                                )
                                prev_rec = loan_strat_pair_records.get(pair_key)
                                if prev_rec is None:
                                    loan_strat_pair_records[pair_key] = (
                                        witness_label,
                                        1 if is_pair_matched else 0,
                                        1 if is_pair_conc else 0,
                                    )
                                else:
                                    loan_strat_pair_records[pair_key] = (
                                        prev_rec[0],
                                        prev_rec[1] + (1 if is_pair_matched else 0),
                                        prev_rec[2] + (1 if is_pair_conc else 0),
                                    )
                    continue
                interacting_pair_count += 1
                if a in true_idx_to_inf_idx and b in true_idx_to_inf_idx:
                    matched_interacting_pair_count += 1
                    ia = true_idx_to_inf_idx[a]
                    ib = true_idx_to_inf_idx[b]
                    if ia < ib:
                        concordant_interacting_pair_count += 1
                    branch_matched_interacting_indices.add(a)
                    branch_matched_interacting_indices.add(b)
                if a in coalesced_true_to_inf and b in coalesced_true_to_inf:
                    coalesced_matched_interacting_pair_count += 1
                    idxs_a = coalesced_true_to_inf[a][0]
                    idxs_b = coalesced_true_to_inf[b][0]
                    if max(idxs_a) < min(idxs_b):
                        coalesced_concordant_interacting_pair_count += 1
                    coalesced_branch_matched_interacting_indices.add(a)
                    coalesced_branch_matched_interacting_indices.add(b)

        if len(branch_matched_interacting_indices) >= 2:
            for t_idx in sorted(branch_matched_interacting_indices):
                branch_interacting_true_ranks.append(t_idx)
                branch_interacting_inf_ranks.append(true_idx_to_inf_idx[t_idx])
            tau = kendall_tau_b(
                branch_interacting_true_ranks, branch_interacting_inf_ranks
            )
            if tau is not None:
                tau_values.append(tau)

        if len(coalesced_branch_matched_interacting_indices) >= 2:
            sorted_c_t = sorted(coalesced_branch_matched_interacting_indices)
            # Median constituent index, tie-broken conservatively (against truth order) when equal
            ranked_c_t = sorted(
                sorted_c_t,
                key=lambda t_i: (
                    float(statistics.median(coalesced_true_to_inf[t_i][0])),
                    -t_i,
                ),
            )
            c_rank_lookup = {t_i: rank for rank, t_i in enumerate(ranked_c_t)}
            c_tau = kendall_tau_b(
                sorted_c_t,
                [c_rank_lookup[t_i] for t_i in sorted_c_t],
            )
            if c_tau is not None:
                coalesced_tau_values.append(c_tau)

    # Include multi-target observable truth rules on any unaligned true branches in series_generalization_rate
    for tr in effective_true_rules:
        t_key = (tr.branch_id, tr.rule_id)
        if t_key in visited_true_keys or t_key in unobservable_true_keys:
            continue
        t_targets = _extract_true_rule_alphabets(tr, catalog, family_seg_set)[0]
        if len(t_targets) < 2:
            continue
        ext_rec = rule_ext_by_branch_rule.get(t_key)
        if ext_rec is not None:
            triples = (
                ext_rec.citation_extension_triples
                if ext_rec.citation_extension_triples is not None
                else ext_rec.extension_triples
            )
            has_nonempty_ext = len(triples) > 0 or bool(
                tone_ext_by_branch_rule.get(t_key)
            )
        elif truth.rule_extensions is not None and tr.affected_form_count == 0:
            has_nonempty_ext = bool(tone_ext_by_branch_rule.get(t_key))
        elif tr.affected_form_count > 0 or bool(event_concepts_by_branch_rule.get(t_key)):
            has_nonempty_ext = True
        else:
            has_nonempty_ext = bool(tone_ext_by_branch_rule.get(t_key))
            if not has_nonempty_ext and "->" in tr.branch_id:
                p_node = tr.branch_id.split("->", 1)[0].strip()
                p_forms = true_proto_by_node.get(p_node, {})
                if p_forms:
                    parsed_tr, _ = _parse_dsl_with_forward_engine(
                        fwd_engine,
                        tr.dsl_projection,
                        tr.operation,
                        explicit_mapping=tr.explicit_mapping,
                        rule_id=tr.rule_id,
                    )
                    if parsed_tr is not None:
                        for toks in p_forms.values():
                            _, ch = _apply_dsl_rule_to_tokens(
                                toks,
                                tr.dsl_projection,
                                tr.operation,
                                catalog,
                                explicit_mapping=tr.explicit_mapping,
                                engine=fwd_engine,
                                parsed_rule=parsed_tr,
                            )
                            if ch:
                                has_nonempty_ext = True
                                break
        if has_nonempty_ext:
            multi_target_true_keys.add(t_key)

    # Compute overall & per-operation P/R/F1 safely under polytomy path compression
    # (excluding non-segmental syllable-tier STRESS > ... bookkeepers from segmental FP counts
    # and excluding 0-citation-hit unobservable truth rules from citation-scope denominators).
    all_true_keys = {
        (tr.branch_id, tr.rule_id)
        for tr in effective_true_rules
        if (tr.branch_id, tr.rule_id) not in unobservable_true_keys
    }
    segmental_inferred_rules = [
        ir for ir in inferred_rules if not is_stress_bookkeeper_rule(ir)
    ]
    all_inf_keys = {
        (ir.parent_id, ir.child_id, ir.rule_id) for ir in segmental_inferred_rules
    }

    def _safe_set_prf(
        n_matched_inf: int,
        n_total_inf: int,
        n_matched_true: int,
        n_total_true: int,
    ) -> PrecisionRecallF1:
        if n_total_inf == 0 and n_total_true == 0:
            return PrecisionRecallF1(
                precision=1.0,
                recall=1.0,
                f1=1.0,
                true_positives=0,
                false_positives=0,
                false_negatives=0,
            )
        precision = (n_matched_inf / n_total_inf) if n_total_inf > 0 else 1.0
        recall = (n_matched_true / n_total_true) if n_total_true > 0 else 0.0
        denom = precision + recall
        f1 = (2.0 * precision * recall / denom) if (denom > 0 and precision > 0.0 and recall > 0.0) else 0.0
        return PrecisionRecallF1(
            precision=precision,
            recall=recall,
            f1=f1,
            true_positives=n_matched_true,
            false_positives=max(0, n_total_inf - n_matched_inf),
            false_negatives=max(0, n_total_true - n_matched_true),
        )

    overall_prf = _safe_set_prf(
        len(matched_inferred_keys),
        len(all_inf_keys),
        len(matched_true_keys),
        len(all_true_keys),
    )

    true_by_op: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for tr in effective_true_rules:
        if (tr.branch_id, tr.rule_id) not in unobservable_true_keys:
            true_by_op[tr.operation].add((tr.branch_id, tr.rule_id))
    inf_by_op: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    for ir in segmental_inferred_rules:
        inf_by_op[ir.operation].add((ir.parent_id, ir.child_id, ir.rule_id))

    per_operation: dict[str, PrecisionRecallF1] = {
        op: _safe_set_prf(
            len(matched_inferred_by_op[op]),
            len(inf_by_op[op]),
            len(matched_true_by_op[op]),
            len(true_by_op[op]),
        )
        for op in ALL_RULE_OPERATIONS
    }

    rel_acc = (
        concordant_interacting_pair_count / matched_interacting_pair_count
        if matched_interacting_pair_count > 0
        else None
    )
    rel_tau = statistics.fmean(tau_values) if tau_values else None
    nat_f1_mean = statistics.fmean(nat_class_f1s) if nat_class_f1s else None

    coalesced_unmatched_inf_count = len(all_inf_keys - coalesced_matched_inferred_keys)
    coalesced_inferred_unit_count = (
        len(coalesced_matched_unit_groups) + coalesced_unmatched_inf_count
    )
    coalesced_prf = _safe_set_prf(
        len(coalesced_matched_unit_groups),
        coalesced_inferred_unit_count,
        len(coalesced_matched_true_keys),
        len(all_true_keys),
    )
    expanded_true_keys: set[tuple[str, str]] = {
        (cm.true_branch, cm.true_rule_id)
        for cm in coalesced_matches
        if cm.was_expanded or len(cm.constituent_rule_ids) > 1
    }
    generalized_multi_target_true_keys = (
        multi_target_true_keys & matched_true_keys
    ) - expanded_true_keys
    series_generalization_rate = (
        len(generalized_multi_target_true_keys) / len(multi_target_true_keys)
        if multi_target_true_keys
        else None
    )
    coalesced_rel_acc = (
        coalesced_concordant_interacting_pair_count
        / coalesced_matched_interacting_pair_count
        if coalesced_matched_interacting_pair_count > 0
        else None
    )
    coalesced_rel_tau = (
        statistics.fmean(coalesced_tau_values) if coalesced_tau_values else None
    )
    loan_stratified_commuting_pair_count = len(loan_strat_pair_records)
    matched_loan_stratified_commuting_pair_count = sum(
        1 for _, m_cnt, _ in loan_strat_pair_records.values() if m_cnt > 0
    )
    concordant_loan_stratified_commuting_pair_count = sum(
        1
        for _, m_cnt, c_cnt in loan_strat_pair_records.values()
        if m_cnt > 0 and c_cnt == m_cnt
    )
    loan_stratified_commuting_pairs = [
        lbl for lbl, _, _ in loan_strat_pair_records.values()
    ]
    loan_stratified_ord_acc = (
        concordant_loan_stratified_commuting_pair_count
        / matched_loan_stratified_commuting_pair_count
        if matched_loan_stratified_commuting_pair_count > 0
        else None
    )

    # Forward leaf exact rate & token/28-feature NED
    fwd_exact_hits = 0
    fwd_total = 0
    fwd_token_neds: list[float] = []
    fwd_feat_neds: list[float] = []

    if forward_leaf_predictions:
        # Index true leaf forms by (raw_leaf_id, concept_id)
        true_leaf_by_pair: dict[tuple[str, str], list[tuple[str, ...]]] = defaultdict(list)
        observed_stressed_leaves: set[str] = set()
        for row in truth.cldf_truth.forms_loans:
            if not row.is_loan and row.segments:
                true_leaf_by_pair[(row.raw_language_id, row.parameter_id)].append(row.segments)
                if any(PRIMARY_STRESS_MARK in tok for tok in row.segments):
                    observed_stressed_leaves.add(row.raw_language_id)

        stress_flags = truth.proto_lexicons.leaf_stress_transcribed

        def _is_leaf_stress_transcribed(raw_lid: str, solver_lid: str) -> bool:
            if raw_lid in stress_flags:
                return bool(stress_flags[raw_lid])
            stripped_solver = truth.strip_family_prefix(solver_lid)
            if stripped_solver in stress_flags:
                return bool(stress_flags[stripped_solver])
            return raw_lid in observed_stressed_leaves

        for solver_leaf, concept_map in sorted(forward_leaf_predictions.items()):
            raw_leaf = truth.remap_blind_leaf_id(solver_leaf)
            leaf_stressed = _is_leaf_stress_transcribed(raw_leaf, solver_leaf)
            for concept_id, pred_segs in sorted(concept_map.items()):
                gold_alts = true_leaf_by_pair.get((raw_leaf, truth.strip_family_prefix(concept_id)))
                if not gold_alts:
                    continue
                pred_tuple = tuple(unicodedata.normalize("NFC", s) for s in pred_segs)
                if leaf_stressed:
                    pred_cmp = normalize_stress_to_nucleus(pred_tuple)
                    gold_alts_cmp = [normalize_stress_to_nucleus(g) for g in gold_alts]
                else:
                    pred_cmp = strip_stress_from_segments(pred_tuple)
                    gold_alts_cmp = [strip_stress_from_segments(g) for g in gold_alts]
                best_gold = min(
                    gold_alts_cmp,
                    key=lambda g: (normalized_edit_distance(pred_cmp, g), g),
                )
                fwd_total += 1
                if pred_cmp == best_gold:
                    fwd_exact_hits += 1
                fwd_token_neds.append(normalized_edit_distance(pred_cmp, best_gold))
                fwd_feat_neds.append(feature_normalized_edit_distance(pred_cmp, best_gold))

    return RuleChronologyEvaluation(
        rule_extension_overall=overall_prf,
        per_operation=per_operation,
        natural_class_generalization_f1=nat_f1_mean,
        relative_order_precedence_accuracy=rel_acc,
        relative_order_kendall_tau_b=rel_tau,
        interacting_pair_count=interacting_pair_count,
        matched_interacting_pair_count=matched_interacting_pair_count,
        concordant_interacting_pair_count=concordant_interacting_pair_count,
        forward_leaf_exact_rate=(fwd_exact_hits / fwd_total if fwd_total > 0 else None),
        forward_leaf_token_ned=(statistics.fmean(fwd_token_neds) if fwd_token_neds else None),
        forward_leaf_feature_ned=(statistics.fmean(fwd_feat_neds) if fwd_feat_neds else None),
        matched_rules=tuple(matched_pairs),
        inferred_to_true_rule_map=inferred_to_true_rule_map,
        true_rule_time_map=true_rule_time_map,
        unparseable_rule_errors=unparseable_rule_errors,
        n_truth_rules_unobservable_in_scope=len(unobservable_true_keys),
        coalesced_matched_truth_count=len(coalesced_matched_true_keys),
        coalesced_inferred_unit_count=coalesced_inferred_unit_count,
        coalesced_extensional_precision=coalesced_prf.precision,
        coalesced_extensional_recall=coalesced_prf.recall,
        coalesced_extensional_f1=coalesced_prf.f1,
        series_generalization_rate=series_generalization_rate,
        coalesced_ordering_accuracy=coalesced_rel_acc,
        coalesced_ordering_kendall_tau_b=coalesced_rel_tau,
        coalesced_matched_interacting_pair_count=coalesced_matched_interacting_pair_count,
        coalesced_concordant_interacting_pair_count=coalesced_concordant_interacting_pair_count,
        coalesced_matches=tuple(coalesced_matches),
        coalesced_inferred_to_true_rule_map=coalesced_inferred_to_true_rule_map,
        loan_stratified_commuting_pair_count=loan_stratified_commuting_pair_count,
        matched_loan_stratified_commuting_pair_count=matched_loan_stratified_commuting_pair_count,
        concordant_loan_stratified_commuting_pair_count=concordant_loan_stratified_commuting_pair_count,
        loan_stratified_ordering_accuracy=loan_stratified_ord_acc,
        loan_stratified_commuting_pairs=tuple(sorted(loan_stratified_commuting_pairs)),
    )


__all__ = [
    "ALL_RULE_OPERATIONS",
    "CoalescedRuleMatch",
    "InferredBranchRule",
    "MatchedRulePair",
    "PrecisionRecallF1",
    "RuleChronologyEvaluation",
    "RuleFormChange",
    "compute_prf",
    "evaluate_branch_rules_axis",
    "feature_normalized_edit_distance",
    "hungarian_max_weight_matching",
    "is_stress_bookkeeper_rule",
    "kendall_tau_b",
    "seed_proto_form_stress_marks",
    "segment_feature_distance",
    "segment_feature_vector",
]
