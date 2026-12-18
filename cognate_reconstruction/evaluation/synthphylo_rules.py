"""Polytomy-aware branch rule matching, relative chronology & 28-feature BIPA distance.

Zero runtime dependency on ``conlang_cognate_generation`` or ``scipy``: implements
exact Kuhn–Munkres / Jonker–Volgenant Hungarian bipartite matching, tie-adjusted
Kendall's tau-b, and a self-contained 28-feature BIPA phonological distance metric.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import math
import re
import statistics
from typing import Literal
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
    SynthPhyloTruthBundle,
)
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    NonEmptyStr,
    WorkbenchModel,
)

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
        and ch not in "ːˑʰʱʲʷˠˤʼˀⁿˡᵐᵑᵊ"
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
    lv = segment_feature_vector(l_tok)
    rv = segment_feature_vector(r_tok)
    diffs = 0.0
    for k in _FEATURE_KEYS:
        if lv[k] != rv[k]:
            diffs += 0.5 if ("0" in (lv[k], rv[k])) else 1.0
    return min(1.0, diffs / len(_FEATURE_KEYS))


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


def _expand_dsl_atom(atom: str, catalog: Mapping[str, frozenset[str]]) -> frozenset[str]:
    text = atom.strip()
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
                out.add(unicodedata.normalize("NFC", p))
        return frozenset(out)
    if text.startswith("$"):
        return catalog.get(text[1:], frozenset())
    if text in ("V", "C") and text in catalog:
        return catalog[text]
    return frozenset({unicodedata.normalize("NFC", text)})


def _tokenize_dsl_expr(expr: str) -> list[str]:
    """Split a DSL side like ``'{p, t} a'`` or ``'$VOWEL _ #'`` preserving braces."""
    tokens: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in expr.strip():
        if ch == "{":
            depth += 1
            buf.append(ch)
        elif ch == "}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch.isspace() and depth == 0:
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
    main_part, env_part = (dsl.split("/", 1) + [""])[:2]
    if ">" in main_part:
        lhs_str, rhs_str = main_part.split(">", 1)
    else:
        lhs_str, rhs_str = main_part, ""
    # Strip auxiliary "& TONE:=..." or "[tier=...]" suffixes if present
    rhs_clean = rhs_str.split("&", 1)[0].split("[", 1)[0].strip()
    lhs_clean = re.sub(r"^@[a-z_]+:", "", lhs_str.strip())

    lhs_tokens = _tokenize_dsl_expr(lhs_clean)
    lhs_slots = [_expand_dsl_atom(t, catalog) for t in lhs_tokens if t not in _GAP_LITERALS]
    rhs_tokens = [t for t in _tokenize_dsl_expr(rhs_clean) if t not in _GAP_LITERALS]

    left_ctx: list[frozenset[str]] = []
    right_ctx: list[frozenset[str]] = []
    word_initial = False
    word_final = False
    env_clean = env_part.split("[", 1)[0].strip()
    if "_" in env_clean:
        l_env, r_env = env_clean.split("_", 1)
        for tok in _tokenize_dsl_expr(l_env):
            if tok == "#":
                word_initial = True
            elif not tok.startswith("@"):
                left_ctx.append(_expand_dsl_atom(tok, catalog))
        for tok in _tokenize_dsl_expr(r_env):
            if tok == "#":
                word_final = True
            elif not tok.startswith("@"):
                right_ctx.append(_expand_dsl_atom(tok, catalog))
    return lhs_slots, rhs_tokens, left_ctx, right_ctx, word_initial, word_final


def _matches_predicate(symbol: str, predicate: Mapping[str, str]) -> bool:
    if not predicate:
        return True
    vec = segment_feature_vector(symbol)
    for feat, expected in predicate.items():
        if vec.get(feat) != expected:
            return False
    return True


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
) -> tuple[tuple[str, ...], list[tuple[str, str]]]:
    """Apply one rule cleanly to a token sequence, returning ``(new_tokens, [(before, after), ...])``."""
    lhs_slots, rhs_tokens, left_ctx, right_ctx, word_init, word_final = _parse_dsl_parts(
        dsl, catalog
    )
    if syllable_position == "word_initial":
        word_init = True
    elif syllable_position == "word_final":
        word_final = True
    elif syllable_position == "intervocalic" and not left_ctx and not right_ctx:
        vset = catalog.get("VOWEL", frozenset())
        if vset:
            left_ctx = [vset]
            right_ctx = [vset]

    phon_indices = [
        idx for idx, tok in enumerate(tokens) if tok not in MORPHOLOGICAL_BOUNDARY_TOKENS
    ]
    phon_segs = [tokens[i] for i in phon_indices]
    n = len(phon_segs)
    if n == 0:
        return tuple(tokens), []

    def _ctx_ok(pos: int, span: int) -> bool:
        if word_init and pos != 0:
            return False
        if word_final and pos + span != n:
            return False
        if left_ctx:
            if pos < len(left_ctx):
                return False
            for offset, allowed in enumerate(left_ctx):
                seg = phon_segs[pos - len(left_ctx) + offset]
                if allowed and seg not in allowed:
                    return False
        if right_ctx:
            if pos + span + len(right_ctx) > n:
                return False
            for offset, allowed in enumerate(right_ctx):
                seg = phon_segs[pos + span + offset]
                if allowed and seg not in allowed:
                    return False
        return True

    # Handle epenthesis (zero-width match)
    if operation == "epenthesis" or (not lhs_slots and rhs_tokens):
        ins = insert_symbol or (rhs_tokens[0] if rhs_tokens else None)
        if not ins:
            return tuple(tokens), []
        out_segs: list[str] = []
        changes: list[tuple[str, str]] = []
        for pos in range(n + 1):
            if _ctx_ok(pos, 0):
                out_segs.append(ins)
                changes.append(("Ø", ins))
            if pos < n:
                out_segs.append(phon_segs[pos])
        return tuple(out_segs), changes

    span = max(1, len(lhs_slots))
    out_segs = []
    changes = []
    i = 0
    while i < n:
        matched = False
        if i + span <= n and _ctx_ok(i, span):
            if all(
                (not lhs_slots[k]) or (phon_segs[i + k] in lhs_slots[k])
                for k in range(span)
            ):
                matched = True
        if not matched:
            out_segs.append(phon_segs[i])
            i += 1
            continue

        before_chunk = " ".join(phon_segs[i : i + span])
        if operation == "delete" or not rhs_tokens:
            if len(out_segs) + (n - (i + span)) >= 1:
                changes.append((before_chunk, "Ø"))
            else:
                out_segs.extend(phon_segs[i : i + span])
            i += span
        elif operation == "metathesis" and span == 2:
            swapped = [phon_segs[i + 1], phon_segs[i]]
            out_segs.extend(swapped)
            changes.append((before_chunk, " ".join(swapped)))
            i += 2
        elif operation == "split" and split_outputs is not None:
            out_segs.extend(split_outputs)
            changes.append((before_chunk, " ".join(split_outputs)))
            i += span
        elif explicit_mapping and phon_segs[i] in explicit_mapping and span == 1:
            rep = explicit_mapping[phon_segs[i]]
            out_segs.append(rep)
            if rep != phon_segs[i]:
                changes.append((phon_segs[i], rep))
            i += 1
        else:
            rep_tokens: list[str] = []
            for r_tok in rhs_tokens:
                if r_tok.startswith("$") or r_tok.startswith("{"):
                    expanded = sorted(_expand_dsl_atom(r_tok, catalog))
                    if expanded:
                        # Choose closest segment in RHS class by 28-feature BIPA distance!
                        best = min(
                            expanded,
                            key=lambda cand: (segment_feature_distance(phon_segs[i], cand), cand),
                        )
                        rep_tokens.append(best)
                elif r_tok in ("\\1", "\\2"):
                    idx_ref = int(r_tok[1:]) - 1
                    if 0 <= idx_ref < span:
                        rep_tokens.append(phon_segs[i + idx_ref])
                else:
                    rep_tokens.append(unicodedata.normalize("NFC", r_tok))
            if not rep_tokens:
                rep_tokens = list(phon_segs[i : i + span])
            out_segs.extend(rep_tokens)
            after_chunk = " ".join(rep_tokens)
            if after_chunk != before_chunk:
                changes.append((before_chunk, after_chunk))
            i += span

    return tuple(out_segs), changes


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
        return frozenset(unicodedata.normalize("NFC", m) for m in rule.natural_class_members)
    if rule.target_symbols:
        return frozenset(unicodedata.normalize("NFC", m) for m in rule.target_symbols)
    lhs_slots, _, _, _, _, _ = _parse_dsl_parts(rule.dsl, catalog)
    if lhs_slots:
        return lhs_slots[0]
    if rule.affected_form_changes:
        return frozenset(
            c.source_segment for c in rule.affected_form_changes if c.source_segment
        )
    return frozenset()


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
        if exact_inter > 0:
            return (2.0 * exact_inter) / (len(inferred_ext) + len(true_ext))
    # Fallback for abstract/prosodic rules where only concept set & operation match
    if inferred_concepts and true_concepts and inferred_op == true_op:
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

    alphabet_interaction = bool(
        (oa & (tb | cb))
        or (ta & (tb | ob | cb))
        or (ob & (ta | ca))
        or (tb & ca)
        or (
            (r_a.operation in structural_ops or r_b.operation in structural_ops)
            and bool(concepts_a & concepts_b)
        )
    )
    if not alphabet_interaction:
        return False

    # Empirically order-identifiable if they co-affect at least one concept OR swapping order alters output
    if concepts_a & concepts_b:
        return True

    for concept_id, toks in parent_forms.items():
        ab_mid, _ = _apply_dsl_rule_to_tokens(
            toks,
            r_a.dsl_projection,
            r_a.operation,
            catalog,
            explicit_mapping=r_a.explicit_mapping,
            feature_delta=r_a.feature_delta,
            syllable_position=r_a.syllable_position,
            insert_symbol=r_a.insert_symbol,
            split_outputs=r_a.split_outputs,
        )
        ab_out, _ = _apply_dsl_rule_to_tokens(
            ab_mid,
            r_b.dsl_projection,
            r_b.operation,
            catalog,
            explicit_mapping=r_b.explicit_mapping,
            feature_delta=r_b.feature_delta,
            syllable_position=r_b.syllable_position,
            insert_symbol=r_b.insert_symbol,
            split_outputs=r_b.split_outputs,
        )
        ba_mid, _ = _apply_dsl_rule_to_tokens(
            toks,
            r_b.dsl_projection,
            r_b.operation,
            catalog,
            explicit_mapping=r_b.explicit_mapping,
            feature_delta=r_b.feature_delta,
            syllable_position=r_b.syllable_position,
            insert_symbol=r_b.insert_symbol,
            split_outputs=r_b.split_outputs,
        )
        ba_out, _ = _apply_dsl_rule_to_tokens(
            ba_mid,
            r_a.dsl_projection,
            r_a.operation,
            catalog,
            explicit_mapping=r_a.explicit_mapping,
            feature_delta=r_a.feature_delta,
            syllable_position=r_a.syllable_position,
            insert_symbol=r_a.insert_symbol,
            split_outputs=r_a.split_outputs,
        )
        if ab_out != ba_out:
            return True
    return False


def evaluate_branch_rules_axis(
    *,
    truth: SynthPhyloTruthBundle,
    inferred_rules: Sequence[InferredBranchRule],
    branch_to_true_path: Mapping[tuple[str, str], tuple[str, ...]],
    inferred_node_proto_forms: Mapping[str, Mapping[str, Sequence[str]]],
    matched_node_map: Mapping[str, str],
    forward_leaf_predictions: Mapping[str, Mapping[str, Sequence[str]]] = (),  # type: ignore[assignment]
    match_threshold: float = 0.50,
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

    # Index true parent proto-forms by (true_node_id, concept_id)
    true_proto_by_node: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
    for pf in truth.proto_lexicons.proto_forms:
        true_proto_by_node[pf.node_id][pf.concept_id] = pf.tokens

    # Index true rule events -> affected concepts
    event_concepts_by_branch_rule: dict[tuple[str, str], set[str]] = defaultdict(set)
    for ev in truth.events.events:
        if ev.rule_id is not None:
            event_concepts_by_branch_rule[(ev.branch_id, ev.rule_id)].update(
                ev.affected_concept_ids
            )

    # Group true rules by branch_id in chronological order
    true_rules_by_branch: dict[str, list[SynthPhyloBranchRule]] = defaultdict(list)
    true_rule_time_map: dict[str, float] = {}
    for tr in truth.branch_rules.rules:
        true_rules_by_branch[tr.branch_id].append(tr)
        true_rule_time_map[f"{tr.branch_id}:{tr.rule_id}"] = tr.time_from_root_ky
        true_rule_time_map.setdefault(tr.rule_id, tr.time_from_root_ky)
    for b_id in true_rules_by_branch:
        true_rules_by_branch[b_id].sort(key=lambda r: (r.step_order, r.time_from_root_ky, r.rule_id))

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

    interacting_pair_count = 0
    matched_interacting_pair_count = 0
    concordant_interacting_pair_count = 0
    tau_values: list[float] = []

    for inf_branch, true_path in sorted(branch_to_true_path.items()):
        inf_parent, inf_child = inf_branch
        true_parent = matched_node_map.get(inf_parent)

        # Concatenate true rules along the compressed path P*(u* ~> v*)
        path_true_rules: list[SynthPhyloBranchRule] = []
        for tb_id in true_path:
            path_true_rules.extend(true_rules_by_branch.get(tb_id, ()))

        branch_inf_rules = inferred_by_branch.get(inf_branch, [])

        # Determine starting forms at parent node for forward extension extraction
        base_true_forms: dict[str, tuple[str, ...]] = (
            dict(true_proto_by_node.get(true_parent, {})) if true_parent else {}
        )
        base_inf_forms: dict[str, tuple[str, ...]] = {
            cid: tuple(segs)
            for cid, segs in inferred_node_proto_forms.get(inf_parent, {}).items()
        } or dict(base_true_forms)

        # Compute true rule extensions sequentially along P*
        true_exts: list[frozenset[tuple[str, str, str]]] = []
        true_concepts_list: list[frozenset[str]] = []
        true_alphas: list[tuple[frozenset[str], frozenset[str], frozenset[str]]] = []
        cur_true_forms = dict(base_true_forms)
        for tr in path_true_rules:
            ext: set[tuple[str, str, str]] = set()
            ev_cids = set(event_concepts_by_branch_rule.get((tr.branch_id, tr.rule_id), ()))
            next_forms: dict[str, tuple[str, ...]] = {}
            for cid, toks in cur_true_forms.items():
                new_toks, changes = _apply_dsl_rule_to_tokens(
                    toks,
                    tr.dsl_projection,
                    tr.operation,
                    catalog,
                    explicit_mapping=tr.explicit_mapping,
                    feature_delta=tr.feature_delta,
                    syllable_position=tr.syllable_position,
                    insert_symbol=tr.insert_symbol,
                    split_outputs=tr.split_outputs,
                )
                next_forms[cid] = new_toks
                for bef, aft in changes:
                    ext.add((cid, bef, aft))
                    ev_cids.add(cid)
            cur_true_forms = next_forms
            true_exts.append(frozenset(ext))
            true_concepts_list.append(frozenset(ev_cids))
            true_alphas.append(_extract_true_rule_alphabets(tr, catalog, family_seg_set))

        # Compute inferred rule extensions sequentially along (inf_parent -> inf_child)
        inf_exts: list[frozenset[tuple[str, str, str]]] = []
        inf_concepts_list: list[frozenset[str]] = []
        cur_inf_forms = dict(base_inf_forms)
        for ir in branch_inf_rules:
            ext = set()
            cids: set[str] = set()
            if ir.affected_form_changes:
                for ch in ir.affected_form_changes:
                    cid_clean = truth.strip_family_prefix(ch.concept_id)
                    cids.add(cid_clean)
                    if ch.source_segment or ch.target_segment:
                        ext.add((cid_clean, ch.source_segment, ch.target_segment))
                    elif ch.before_tokens or ch.after_tokens:
                        al, ar = levenshtein_align(ch.before_tokens, ch.after_tokens)
                        for a, b in zip(al, ar, strict=True):
                            if a != b:
                                ext.add((cid_clean, a or "Ø", b or "Ø"))
            else:
                next_inf: dict[str, tuple[str, ...]] = {}
                for cid, toks in cur_inf_forms.items():
                    new_toks, changes = _apply_dsl_rule_to_tokens(
                        toks,
                        ir.dsl,
                        ir.operation,
                        catalog,
                    )
                    next_inf[cid] = new_toks
                    for bef, aft in changes:
                        ext.add((cid, bef, aft))
                        cids.add(cid)
                cur_inf_forms = next_inf
            inf_exts.append(frozenset(ext))
            inf_concepts_list.append(frozenset(cids))

        # Build threshold-gated similarity matrix & run pure-Python Hungarian matching
        true_idx_to_inf_idx: dict[int, int] = {}
        if branch_inf_rules and path_true_rules:
            sim_matrix: list[list[float]] = []
            for i_idx, ir in enumerate(branch_inf_rules):
                row_sims: list[float] = []
                for t_idx, tr in enumerate(path_true_rules):
                    sim = _rule_extension_similarity(
                        inf_exts[i_idx],
                        true_exts[t_idx],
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
                ir = branch_inf_rules[i_idx]
                tr = path_true_rules[t_idx]
                true_idx_to_inf_idx[t_idx] = i_idx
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

        # Evaluate relative chronology strictly over empirically order-identifiable interacting pairs
        branch_interacting_true_ranks: list[int] = []
        branch_interacting_inf_ranks: list[int] = []
        branch_matched_interacting_indices: set[int] = set()
        for a in range(len(path_true_rules)):
            for b in range(a + 1, len(path_true_rules)):
                if not _rules_empirically_interact(
                    path_true_rules[a],
                    path_true_rules[b],
                    true_alphas[a],
                    true_alphas[b],
                    true_concepts_list[a],
                    true_concepts_list[b],
                    base_true_forms,
                    catalog,
                ):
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

        if len(branch_matched_interacting_indices) >= 2:
            for t_idx in sorted(branch_matched_interacting_indices):
                branch_interacting_true_ranks.append(t_idx)
                branch_interacting_inf_ranks.append(true_idx_to_inf_idx[t_idx])
            tau = kendall_tau_b(
                branch_interacting_true_ranks, branch_interacting_inf_ranks
            )
            if tau is not None:
                tau_values.append(tau)

    # Compute overall & per-operation P/R/F1 safely under polytomy path compression
    all_true_keys = {(tr.branch_id, tr.rule_id) for tr in truth.branch_rules.rules}
    all_inf_keys = {(ir.parent_id, ir.child_id, ir.rule_id) for ir in inferred_rules}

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
    for tr in truth.branch_rules.rules:
        true_by_op[tr.operation].add((tr.branch_id, tr.rule_id))
    inf_by_op: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    for ir in inferred_rules:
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

    # Forward leaf exact rate & token/28-feature NED
    fwd_exact_hits = 0
    fwd_total = 0
    fwd_token_neds: list[float] = []
    fwd_feat_neds: list[float] = []

    if forward_leaf_predictions:
        # Index true leaf forms by (raw_leaf_id, concept_id)
        true_leaf_by_pair: dict[tuple[str, str], list[tuple[str, ...]]] = defaultdict(list)
        for row in truth.cldf_truth.forms_loans:
            if not row.is_loan and row.segments:
                true_leaf_by_pair[(row.raw_language_id, row.parameter_id)].append(row.segments)

        for solver_leaf, concept_map in sorted(forward_leaf_predictions.items()):
            raw_leaf = truth.remap_blind_leaf_id(solver_leaf)
            for concept_id, pred_segs in sorted(concept_map.items()):
                gold_alts = true_leaf_by_pair.get((raw_leaf, truth.strip_family_prefix(concept_id)))
                if not gold_alts:
                    continue
                pred_tuple = tuple(unicodedata.normalize("NFC", s) for s in pred_segs)
                best_gold = min(
                    gold_alts,
                    key=lambda g: (normalized_edit_distance(pred_tuple, g), g),
                )
                fwd_total += 1
                if pred_tuple == best_gold:
                    fwd_exact_hits += 1
                fwd_token_neds.append(normalized_edit_distance(pred_tuple, best_gold))
                fwd_feat_neds.append(feature_normalized_edit_distance(pred_tuple, best_gold))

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
    )


__all__ = [
    "ALL_RULE_OPERATIONS",
    "InferredBranchRule",
    "MatchedRulePair",
    "PrecisionRecallF1",
    "RuleChronologyEvaluation",
    "RuleFormChange",
    "compute_prf",
    "evaluate_branch_rules_axis",
    "feature_normalized_edit_distance",
    "hungarian_max_weight_matching",
    "kendall_tau_b",
    "segment_feature_distance",
    "segment_feature_vector",
]
