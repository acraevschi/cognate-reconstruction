"""Self-contained 28-feature ternary BIPA phonology engine and natural classes.

Provides compositional IPA parsing (base segments + combining/spacing diacritics
``ʰʷʲˠˤʼː`` + tone/phonation), weighted feature distance ``d_feat in [0, 1]``,
feature-delta synthesis, sequence feature-NED, and 32+ built-in natural classes
with zero external dependencies (no ``scipy``, no ``panphon``, no cross-repo
imports).
"""

from __future__ import annotations

import functools
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS

TernaryValue = Literal["+", "-", "0"]
PhonationKind = Literal["modal", "breathy", "creaky", "glottalized", "voiceless"]
RegisterKind = Literal["H", "L"]

# Exactly 28 distinctive features in canonical order.
BIPA_FEATURE_NAMES: tuple[str, ...] = (
    "syllabic",
    "consonantal",
    "sonorant",
    "continuant",
    "delayed_release",
    "lateral",
    "nasal",
    "trill",
    "tap",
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
    "front",
    "back",
    "tense",
    "radical",
    "long",
    "high_tone",
)
assert len(BIPA_FEATURE_NAMES) == 28

_FEATURE_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(BIPA_FEATURE_NAMES)
}

# Canonical feature aliases accepted in DSL / PhonemeClassDefinition.features.
FEATURE_ALIASES: Mapping[str, str] = {
    "syl": "syllabic",
    "cons": "consonantal",
    "son": "sonorant",
    "cont": "continuant",
    "delrel": "delayed_release",
    "del_rel": "delayed_release",
    "lat": "lateral",
    "nas": "nasal",
    "strid": "strident",
    "voi": "voice",
    "voiced": "voice",
    "sg": "spread_glottis",
    "aspirated": "spread_glottis",
    "cg": "constricted_glottis",
    "glottalized": "constricted_glottis",
    "lab": "labial",
    "rnd": "round",
    "rounded": "round",
    "cor": "coronal",
    "ant": "anterior",
    "distr": "distributed",
    "dor": "dorsal",
    "hi": "high",
    "lo": "low",
    "fr": "front",
    "bk": "back",
    "atr": "tense",
    "rad": "radical",
    "pharyngeal": "radical",
    "len": "long",
    "hitone": "high_tone",
}

# Weights emphasizing major class & place/manner over minor diacritics.
FEATURE_WEIGHTS: Mapping[str, float] = {
    "syllabic": 3.0,
    "consonantal": 2.0,
    "sonorant": 2.0,
    "continuant": 1.4,
    "delayed_release": 1.0,
    "lateral": 1.0,
    "nasal": 1.4,
    "trill": 0.9,
    "tap": 0.9,
    "strident": 0.9,
    "voice": 1.1,
    "spread_glottis": 0.8,
    "constricted_glottis": 0.9,
    "labial": 1.5,
    "round": 1.0,
    "labiodental": 0.6,
    "coronal": 1.5,
    "anterior": 0.9,
    "distributed": 0.7,
    "dorsal": 1.5,
    "high": 1.1,
    "low": 1.1,
    "front": 1.1,
    "back": 1.1,
    "tense": 0.7,
    "radical": 1.0,
    "long": 0.6,
    "high_tone": 0.7,
}
_TOTAL_FEATURE_WEIGHT = sum(FEATURE_WEIGHTS[name] for name in BIPA_FEATURE_NAMES)

_CHAO_CHARS = frozenset("˥˦˧˨˩")
_SUPERSCRIPT_TONE_DIGITS = frozenset("⁰¹²³⁴⁵⁶⁷⁸⁹")
_ASCII_TONE_DIGITS = frozenset("0123456789")
_TONE_CATEGORY_CHARS = _CHAO_CHARS | _SUPERSCRIPT_TONE_DIGITS
_COMBINING_TONE_MARKS = frozenset({"\u0300", "\u0301", "\u0302", "\u0304", "\u030c", "\u030b", "\u030f"})
_STRESS_MARKS = frozenset({"ˈ", "ˌ"})
STRESS_MARKS = _STRESS_MARKS
PRIMARY_STRESS_MARK = "ˈ"
SECONDARY_STRESS_MARK = "ˌ"
_DSL_STRESS_SPACE_RE = re.compile(
    r"([ˈˌ])[ \t]+(?=[^\s>/_#|&,}\]$@{\[\(\):=\\+\-Ø∅˥˦˧˨˩⁰¹²³⁴⁵⁶⁷⁸⁹ˈˌ])"
)
_HIGH_TONE_MARKERS = frozenset({"˥", "˦", "⁵", "⁴", "5", "4", "\u0301", "\u030b", "H"})
_LOW_TONE_MARKERS = frozenset({"˨", "˩", "²", "¹", "2", "1", "\u0300", "\u030f", "L"})

_ZERO_VEC: dict[str, TernaryValue] = {name: "0" for name in BIPA_FEATURE_NAMES}


def _vec(**overrides: TernaryValue) -> dict[str, TernaryValue]:
    out = dict(_ZERO_VEC)
    for k, v in overrides.items():
        if k not in _FEATURE_INDEX:
            raise KeyError(f"Unknown BIPA feature: {k!r}")
        out[k] = v
    return out


def _cons(**overrides: TernaryValue) -> dict[str, TernaryValue]:
    base: dict[str, TernaryValue] = {
        "syllabic": "-",
        "consonantal": "+",
        "sonorant": "-",
        "continuant": "-",
        "delayed_release": "-",
        "lateral": "-",
        "nasal": "-",
        "trill": "-",
        "tap": "-",
        "strident": "-",
        "voice": "-",
        "spread_glottis": "-",
        "constricted_glottis": "-",
        "labial": "-",
        "round": "-",
        "labiodental": "-",
        "coronal": "-",
        "anterior": "0",
        "distributed": "0",
        "dorsal": "-",
        "high": "-",
        "low": "-",
        "front": "-",
        "back": "-",
        "tense": "0",
        "radical": "-",
        "long": "-",
        "high_tone": "0",
    }
    base.update(overrides)
    return _vec(**base)


def _vow(**overrides: TernaryValue) -> dict[str, TernaryValue]:
    base: dict[str, TernaryValue] = {
        "syllabic": "+",
        "consonantal": "-",
        "sonorant": "+",
        "continuant": "+",
        "delayed_release": "0",
        "lateral": "-",
        "nasal": "-",
        "trill": "-",
        "tap": "-",
        "strident": "-",
        "voice": "+",
        "spread_glottis": "-",
        "constricted_glottis": "-",
        "labial": "-",
        "round": "-",
        "labiodental": "-",
        "coronal": "-",
        "anterior": "0",
        "distributed": "0",
        "dorsal": "+",
        "high": "-",
        "low": "-",
        "front": "-",
        "back": "-",
        "tense": "+",
        "radical": "-",
        "long": "-",
        "high_tone": "0",
    }
    base.update(overrides)
    return _vec(**base)


# Comprehensive base IPA consonant & vowel table (~135 symbols).
_BASE_SEGMENTS: dict[str, dict[str, TernaryValue]] = {
    # --- Plosives / Stops ---
    "p": _cons(labial="+"),
    "b": _cons(labial="+", voice="+"),
    "t": _cons(coronal="+", anterior="+", distributed="-"),
    "d": _cons(coronal="+", anterior="+", distributed="-", voice="+"),
    "ʈ": _cons(coronal="+", anterior="-", distributed="-"),
    "ɖ": _cons(coronal="+", anterior="-", distributed="-", voice="+"),
    "c": _cons(dorsal="+", high="+", front="+", back="-", coronal="+", anterior="-", distributed="+"),
    "ɟ": _cons(dorsal="+", high="+", front="+", back="-", coronal="+", anterior="-", distributed="+", voice="+"),
    "k": _cons(dorsal="+", high="+", back="+"),
    "g": _cons(dorsal="+", high="+", back="+", voice="+"),
    "ɡ": _cons(dorsal="+", high="+", back="+", voice="+"),
    "q": _cons(dorsal="+", high="-", back="+", radical="+"),
    "ɢ": _cons(dorsal="+", high="-", back="+", radical="+", voice="+"),
    "ʔ": _cons(consonantal="-", constricted_glottis="+", continuant="-", voice="-"),
    "ʡ": _cons(radical="+", constricted_glottis="+"),
    "kp": _cons(labial="+", dorsal="+", high="+", back="+"),
    "k͡p": _cons(labial="+", dorsal="+", high="+", back="+"),
    "gb": _cons(labial="+", dorsal="+", high="+", back="+", voice="+"),
    "ɡ͡b": _cons(labial="+", dorsal="+", high="+", back="+", voice="+"),
    "ɓ": _cons(labial="+", voice="+", constricted_glottis="+"),
    "ɗ": _cons(coronal="+", anterior="+", distributed="-", voice="+", constricted_glottis="+"),
    "ᶑ": _cons(coronal="+", anterior="-", distributed="-", voice="+", constricted_glottis="+"),
    "ʄ": _cons(dorsal="+", high="+", front="+", voice="+", constricted_glottis="+"),
    "ɠ": _cons(dorsal="+", high="+", back="+", voice="+", constricted_glottis="+"),
    "ʛ": _cons(dorsal="+", high="-", back="+", radical="+", voice="+", constricted_glottis="+"),
    # --- Nasals ---
    "m": _cons(sonorant="+", nasal="+", voice="+", labial="+"),
    "ɱ": _cons(sonorant="+", nasal="+", voice="+", labial="+", labiodental="+"),
    "n": _cons(sonorant="+", nasal="+", voice="+", coronal="+", anterior="+", distributed="-"),
    "ɳ": _cons(sonorant="+", nasal="+", voice="+", coronal="+", anterior="-", distributed="-"),
    "ɲ": _cons(sonorant="+", nasal="+", voice="+", dorsal="+", high="+", front="+", coronal="+", anterior="-", distributed="+"),
    "ŋ": _cons(sonorant="+", nasal="+", voice="+", dorsal="+", high="+", back="+"),
    "ɴ": _cons(sonorant="+", nasal="+", voice="+", dorsal="+", high="-", back="+", radical="+"),
    "ŋm": _cons(sonorant="+", nasal="+", voice="+", labial="+", dorsal="+", high="+", back="+"),
    # --- Fricatives ---
    "ɸ": _cons(continuant="+", labial="+"),
    "β": _cons(continuant="+", labial="+", voice="+"),
    "f": _cons(continuant="+", strident="+", labial="+", labiodental="+"),
    "v": _cons(continuant="+", strident="+", labial="+", labiodental="+", voice="+"),
    "θ": _cons(continuant="+", coronal="+", anterior="+", distributed="+"),
    "ð": _cons(continuant="+", coronal="+", anterior="+", distributed="+", voice="+"),
    "s": _cons(continuant="+", strident="+", coronal="+", anterior="+", distributed="-"),
    "z": _cons(continuant="+", strident="+", coronal="+", anterior="+", distributed="-", voice="+"),
    "ʃ": _cons(continuant="+", strident="+", coronal="+", anterior="-", distributed="+", high="+"),
    "ʒ": _cons(continuant="+", strident="+", coronal="+", anterior="-", distributed="+", high="+", voice="+"),
    "ʂ": _cons(continuant="+", strident="+", coronal="+", anterior="-", distributed="-"),
    "ʐ": _cons(continuant="+", strident="+", coronal="+", anterior="-", distributed="-", voice="+"),
    "ɕ": _cons(continuant="+", strident="+", coronal="+", anterior="-", distributed="+", dorsal="+", high="+", front="+"),
    "ʑ": _cons(continuant="+", strident="+", coronal="+", anterior="-", distributed="+", dorsal="+", high="+", front="+", voice="+"),
    "ç": _cons(continuant="+", dorsal="+", high="+", front="+"),
    "ʝ": _cons(continuant="+", dorsal="+", high="+", front="+", voice="+"),
    "x": _cons(continuant="+", dorsal="+", high="+", back="+"),
    "ɣ": _cons(continuant="+", dorsal="+", high="+", back="+", voice="+"),
    "χ": _cons(continuant="+", dorsal="+", high="-", back="+", radical="+"),
    "ʁ": _cons(continuant="+", dorsal="+", high="-", back="+", radical="+", voice="+"),
    "ħ": _cons(continuant="+", radical="+", low="+"),
    "ʕ": _cons(continuant="+", radical="+", low="+", voice="+"),
    "h": _cons(consonantal="-", continuant="+", spread_glottis="+", voice="-"),
    "ɦ": _cons(consonantal="-", continuant="+", spread_glottis="+", voice="+"),
    "ɬ": _cons(continuant="+", lateral="+", coronal="+", anterior="+", distributed="-"),
    "ɮ": _cons(continuant="+", lateral="+", coronal="+", anterior="+", distributed="-", voice="+"),
    "ʍ": _cons(continuant="+", labial="+", round="+", dorsal="+", high="+", back="+"),
    # --- Affricates ---
    "pf": _cons(delayed_release="+", strident="+", labial="+", labiodental="+"),
    "bv": _cons(delayed_release="+", strident="+", labial="+", labiodental="+", voice="+"),
    "ts": _cons(delayed_release="+", strident="+", coronal="+", anterior="+", distributed="-"),
    "t͡s": _cons(delayed_release="+", strident="+", coronal="+", anterior="+", distributed="-"),
    "ʦ": _cons(delayed_release="+", strident="+", coronal="+", anterior="+", distributed="-"),
    "dz": _cons(delayed_release="+", strident="+", coronal="+", anterior="+", distributed="-", voice="+"),
    "d͡z": _cons(delayed_release="+", strident="+", coronal="+", anterior="+", distributed="-", voice="+"),
    "ʣ": _cons(delayed_release="+", strident="+", coronal="+", anterior="+", distributed="-", voice="+"),
    "tʃ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="+", high="+"),
    "t͡ʃ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="+", high="+"),
    "ʧ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="+", high="+"),
    "dʒ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="+", high="+", voice="+"),
    "d͡ʒ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="+", high="+", voice="+"),
    "ʤ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="+", high="+", voice="+"),
    "tɕ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="+", dorsal="+", high="+", front="+"),
    "t͡ɕ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="+", dorsal="+", high="+", front="+"),
    "ʨ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="+", dorsal="+", high="+", front="+"),
    "dʑ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="+", dorsal="+", high="+", front="+", voice="+"),
    "d͡ʑ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="+", dorsal="+", high="+", front="+", voice="+"),
    "ʥ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="+", dorsal="+", high="+", front="+", voice="+"),
    "tʂ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="-"),
    "dʐ": _cons(delayed_release="+", strident="+", coronal="+", anterior="-", distributed="-", voice="+"),
    "kx": _cons(delayed_release="+", dorsal="+", high="+", back="+"),
    "qχ": _cons(delayed_release="+", dorsal="+", high="-", back="+", radical="+"),
    "tɬ": _cons(delayed_release="+", lateral="+", coronal="+", anterior="+", distributed="-"),
    # --- Liquids (Rhotics & Laterals) ---
    "r": _cons(sonorant="+", continuant="+", trill="+", voice="+", coronal="+", anterior="+", distributed="-"),
    "ɾ": _cons(sonorant="+", continuant="+", tap="+", voice="+", coronal="+", anterior="+", distributed="-"),
    "ɽ": _cons(sonorant="+", continuant="+", tap="+", voice="+", coronal="+", anterior="-", distributed="-"),
    "ɹ": _cons(sonorant="+", continuant="+", voice="+", coronal="+", anterior="+", distributed="-"),
    "ɻ": _cons(sonorant="+", continuant="+", voice="+", coronal="+", anterior="-", distributed="-"),
    "ʀ": _cons(sonorant="+", continuant="+", trill="+", voice="+", dorsal="+", high="-", back="+", radical="+"),
    "ʙ": _cons(sonorant="+", continuant="+", trill="+", voice="+", labial="+"),
    "l": _cons(sonorant="+", continuant="+", lateral="+", voice="+", coronal="+", anterior="+", distributed="-"),
    "ɺ": _cons(sonorant="+", continuant="-", lateral="+", tap="+", voice="+", coronal="+", anterior="+", distributed="-"),
    "ɭ": _cons(sonorant="+", continuant="+", lateral="+", voice="+", coronal="+", anterior="-", distributed="-"),
    "ʎ": _cons(sonorant="+", continuant="+", lateral="+", voice="+", dorsal="+", high="+", front="+", coronal="+", anterior="-", distributed="+"),
    "ʟ": _cons(sonorant="+", continuant="+", lateral="+", voice="+", dorsal="+", high="+", back="+"),
    # --- Glides / Approximants ---
    "j": _cons(consonantal="-", sonorant="+", continuant="+", voice="+", dorsal="+", high="+", front="+", back="-"),
    "w": _cons(consonantal="-", sonorant="+", continuant="+", voice="+", labial="+", round="+", dorsal="+", high="+", back="+"),
    "ɥ": _cons(consonantal="-", sonorant="+", continuant="+", voice="+", labial="+", round="+", dorsal="+", high="+", front="+"),
    "ʋ": _cons(consonantal="-", sonorant="+", continuant="+", voice="+", labial="+", labiodental="+"),
    "ɰ": _cons(consonantal="-", sonorant="+", continuant="+", voice="+", dorsal="+", high="+", back="+"),
    # --- Vowels ---
    "i": _vow(high="+", front="+", back="-", tense="+"),
    "y": _vow(high="+", front="+", back="-", labial="+", round="+", tense="+"),
    "ɪ": _vow(high="+", front="+", back="-", tense="-"),
    "ʏ": _vow(high="+", front="+", back="-", labial="+", round="+", tense="-"),
    "ɨ": _vow(high="+", front="-", back="-", tense="+"),
    "ʉ": _vow(high="+", front="-", back="-", labial="+", round="+", tense="+"),
    "ɯ": _vow(high="+", front="-", back="+", tense="+"),
    "u": _vow(high="+", front="-", back="+", labial="+", round="+", tense="+"),
    "ʊ": _vow(high="+", front="-", back="+", labial="+", round="+", tense="-"),
    "e": _vow(high="-", low="-", front="+", back="-", tense="+"),
    "ø": _vow(high="-", low="-", front="+", back="-", labial="+", round="+", tense="+"),
    "ɛ": _vow(high="-", low="-", front="+", back="-", tense="-"),
    "œ": _vow(high="-", low="-", front="+", back="-", labial="+", round="+", tense="-"),
    "ɘ": _vow(high="-", low="-", front="-", back="-", tense="+"),
    "ɵ": _vow(high="-", low="-", front="-", back="-", labial="+", round="+", tense="+"),
    "ə": _vow(high="-", low="-", front="-", back="-", tense="-"),
    "ɜ": _vow(high="-", low="-", front="-", back="-", tense="-"),
    "ɞ": _vow(high="-", low="-", front="-", back="-", labial="+", round="+", tense="-"),
    "ɤ": _vow(high="-", low="-", front="-", back="+", tense="+"),
    "o": _vow(high="-", low="-", front="-", back="+", labial="+", round="+", tense="+"),
    "ʌ": _vow(high="-", low="-", front="-", back="+", tense="-"),
    "ɔ": _vow(high="-", low="-", front="-", back="+", labial="+", round="+", tense="-"),
    "æ": _vow(high="-", low="+", front="+", back="-", tense="-"),
    "ɐ": _vow(high="-", low="+", front="-", back="-", tense="-"),
    "a": _vow(high="-", low="+", front="-", back="-", tense="+"),
    "ɶ": _vow(high="-", low="+", front="+", back="-", labial="+", round="+", tense="+"),
    "ɑ": _vow(high="-", low="+", front="-", back="+", tense="+"),
    "ɒ": _vow(high="-", low="+", front="-", back="+", labial="+", round="+", tense="+"),
}

# Longest-first base keys for compositional prefix parsing.
_SORTED_BASE_KEYS: tuple[str, ...] = tuple(
    sorted(_BASE_SEGMENTS.keys(), key=lambda s: (-len(s), s))
)

# Spacing & combining diacritic feature modifiers.
_DIACRITIC_DELTAS: Mapping[str, dict[str, TernaryValue]] = {
    "ʰ": {"spread_glottis": "+"},
    "ʱ": {"spread_glottis": "+", "voice": "+"},
    "ʷ": {"labial": "+", "round": "+"},
    "ʲ": {"dorsal": "+", "high": "+", "front": "+"},
    "ˠ": {"dorsal": "+", "high": "+", "back": "+"},
    "ˤ": {"radical": "+"},
    "ʼ": {"constricted_glottis": "+"},
    "ˀ": {"constricted_glottis": "+"},
    "ː": {"long": "+"},
    ":": {"long": "+"},
    "ˑ": {"long": "+"},
    "ⁿ": {"nasal": "+"},
    "ᵐ": {"nasal": "+", "labial": "+"},
    "ᵑ": {"nasal": "+", "dorsal": "+"},
    "ˡ": {"lateral": "+"},
    "\u0303": {"nasal": "+"},  # combining tilde
    "\u0325": {"voice": "-"},  # combining ring below (voiceless)
    "\u030a": {"voice": "-"},  # combining ring above (voiceless)
    "\u032c": {"voice": "+"},  # combining caron below (voiced)
    "\u0324": {"spread_glottis": "+", "voice": "+"},  # breathy
    "\u0330": {"constricted_glottis": "+"},  # creaky
    "\u0329": {"syllabic": "+"},  # syllabic
    "\u030d": {"syllabic": "+"},  # syllabic above
    "\u032f": {"syllabic": "-"},  # non-syllabic
    "\u032a": {"coronal": "+", "anterior": "+", "distributed": "+"},  # dental
    "\u033a": {"distributed": "-"},  # apical
    "\u033b": {"distributed": "+"},  # laminal
    "\u0318": {"tense": "+"},  # ATR
    "\u0319": {"tense": "-"},  # RTR
    "\u031f": {"front": "+"},  # advanced
    "\u0320": {"back": "+"},  # retracted
    "\u0334": {"dorsal": "+", "back": "+"},  # velarized/pharyngealized
}

_PRENASAL_PREFIXES: Mapping[str, dict[str, TernaryValue]] = {
    "ᵐ": {"nasal": "+", "labial": "+"},
    "ⁿ": {"nasal": "+"},
    "ᵑ": {"nasal": "+", "dorsal": "+"},
}


@dataclass(frozen=True)
class ParsedBipaSegment:
    """Compositional 28-feature BIPA analysis of one segment or tone token."""

    raw: str
    base: str
    features: Mapping[str, TernaryValue]
    diacritics: tuple[str, ...]
    tone: str | None
    phonation: PhonationKind
    register: RegisterKind | None
    is_tone_only: bool
    is_boundary: bool
    is_recognized: bool

    def feature_tuple(self) -> tuple[TernaryValue, ...]:
        return tuple(self.features[name] for name in BIPA_FEATURE_NAMES)


def normalize_feature_name(name: str) -> str:
    """Normalize a canonical feature name or PanPhon-style shorthand."""
    cleaned = name.strip().lower().replace("-", "_")
    return FEATURE_ALIASES.get(cleaned, cleaned)


def parse_feature_spec(spec: str) -> tuple[str, TernaryValue]:
    """Parse ``'+voice'``, ``'-back'``, ``'0anterior'`` into ``(feature, value)``."""
    stripped = spec.strip()
    if len(stripped) < 2 or stripped[0] not in ("+", "-", "0"):
        raise ValueError(
            f"Feature predicate must begin with '+', '-', or '0', got {spec!r}"
        )
    value: TernaryValue = stripped[0]  # type: ignore[assignment]
    fname = normalize_feature_name(stripped[1:])
    if fname not in _FEATURE_INDEX:
        raise ValueError(f"Unknown BIPA feature {fname!r} in {spec!r}")
    return fname, value


def _classify_tone_register(tone_text: str | None) -> tuple[TernaryValue, RegisterKind | None]:
    if not tone_text:
        return "0", None
    first = tone_text[0]
    if first in {"˥", "˦", "⁵", "⁴", "5", "4", "H", "\u0301", "\u030b"}:
        return "+", "H"
    if first in {"˨", "˩", "²", "¹", "2", "1", "L", "\u0300", "\u030f"}:
        return "-", "L"
    if first in {"˧", "³", "3", "\u0304"}:
        if len(tone_text) >= 2:
            last = tone_text[-1]
            if last in {"˥", "˦", "⁵", "⁴", "5", "4"}:
                return "+", "H"
            if last in {"˨", "˩", "²", "¹", "2", "1"}:
                return "-", "L"
        return "0", "H"
    if any(ch in _HIGH_TONE_MARKERS for ch in tone_text):
        return "+", "H"
    if any(ch in _LOW_TONE_MARKERS for ch in tone_text):
        return "-", "L"
    return "0", None


def is_tone_token(token: str) -> bool:
    """Return True iff ``token`` is a standalone tone/register token."""
    cleaned = token.strip()
    if not cleaned:
        return False
    if cleaned in {"H", "L", "M", "HL", "LH", "R", "F"}:
        return True
    if len(cleaned) >= 2 and cleaned[0] == "T" and cleaned[1:].isdigit():
        return True
    if all(ch in (_TONE_CATEGORY_CHARS | _ASCII_TONE_DIGITS | _COMBINING_TONE_MARKS) for ch in cleaned):
        return True
    return False


@functools.lru_cache(maxsize=4096)
def parse_bipa_segment(token: str) -> ParsedBipaSegment:
    """Parse a BIPA segment token into its 28-feature vector + prosodic metadata."""
    raw = unicodedata.normalize("NFC", token)
    if raw in MORPHOLOGICAL_BOUNDARY_TOKENS:
        return ParsedBipaSegment(
            raw=raw,
            base=raw,
            features=dict(_ZERO_VEC),
            diacritics=(),
            tone=None,
            phonation="modal",
            register=None,
            is_tone_only=False,
            is_boundary=True,
            is_recognized=True,
        )

    if is_tone_token(raw):
        hi_val, reg = _classify_tone_register(raw)
        feats = _vec(high_tone=hi_val)
        return ParsedBipaSegment(
            raw=raw,
            base="",
            features=feats,
            diacritics=(),
            tone=raw,
            phonation="modal",
            register=reg,
            is_tone_only=True,
            is_boundary=False,
            is_recognized=True,
        )

    # Strip leading stress marks cleanly before base lookup.
    work = "".join(ch for ch in raw if ch not in _STRESS_MARKS)
    nfd = unicodedata.normalize("NFD", work)

    diacritics: list[str] = []
    tone_chars: list[str] = []

    # Separate prenasalization prefix if present before a consonant.
    prenasal_delta: dict[str, TernaryValue] = {}
    if nfd and nfd[0] in _PRENASAL_PREFIXES and len(nfd) > 1:
        diacritics.append(nfd[0])
        prenasal_delta = dict(_PRENASAL_PREFIXES[nfd[0]])
        nfd = nfd[1:]

    # Extract combining & trailing tone characters while keeping segmental body.
    body_chars: list[str] = []
    for ch in nfd:
        if ch in _TONE_CATEGORY_CHARS or ch in _COMBINING_TONE_MARKS:
            tone_chars.append(ch)
        elif ch in _ASCII_TONE_DIGITS:
            tone_chars.append(ch)
        elif ch in _DIACRITIC_DELTAS and body_chars:
            diacritics.append(ch)
        elif ch == "\u0361" or ch == "\u035c":
            # Tie bar inside affricates/coarticulations: drop during base match.
            continue
        elif ch == "\u0327" and body_chars and body_chars[-1] == "c":
            # Recompose NFD 'c' + combining cedilla back to palatal fricative 'ç'.
            body_chars[-1] = "ç"
        elif unicodedata.category(ch) == "Mn":
            diacritics.append(ch)
        else:
            body_chars.append(ch)

    body = unicodedata.normalize("NFC", "".join(body_chars))
    if not body and tone_chars:
        tone_str = "".join(tone_chars)
        hi_val, reg = _classify_tone_register(tone_str)
        return ParsedBipaSegment(
            raw=raw,
            base="",
            features=_vec(high_tone=hi_val),
            diacritics=tuple(diacritics),
            tone=tone_str,
            phonation="modal",
            register=reg,
            is_tone_only=True,
            is_boundary=False,
            is_recognized=True,
        )

    base = ""
    base_feats: dict[str, TernaryValue] | None = None
    if body in _BASE_SEGMENTS:
        base = body
        base_feats = dict(_BASE_SEGMENTS[body])
    else:
        for candidate in _SORTED_BASE_KEYS:
            if body.startswith(candidate):
                base = candidate
                base_feats = dict(_BASE_SEGMENTS[candidate])
                remainder = body[len(candidate) :]
                for ch in remainder:
                    if ch in _DIACRITIC_DELTAS:
                        diacritics.append(ch)
                break

    recognized = base_feats is not None
    if base_feats is None:
        # Fallback heuristic for unrecognized orthography/digraph glyphs.
        base = body or raw
        lowered = base.lower()
        if any(v in lowered for v in "aeiouyæøœəɛɔɪʊɑɒɨɯʌɤ"):
            base_feats = _vow()
        else:
            base_feats = _cons()

    for k, v in prenasal_delta.items():
        base_feats[k] = v

    for dia in diacritics:
        delta = _DIACRITIC_DELTAS.get(dia)
        if delta:
            for k, v in delta.items():
                base_feats[k] = v

    tone_str = "".join(tone_chars) if tone_chars else None
    hi_val, reg = _classify_tone_register(tone_str)
    if tone_str is not None:
        base_feats["high_tone"] = hi_val

    # Determine phonation state from laryngeal features.
    if base_feats["constricted_glottis"] == "+":
        phonation: PhonationKind = "creaky" if base_feats["syllabic"] == "+" else "glottalized"
    elif base_feats["spread_glottis"] == "+" and base_feats["voice"] == "+":
        phonation = "breathy"
    elif base_feats["voice"] == "-" and base_feats["syllabic"] == "+":
        phonation = "voiceless"
    else:
        phonation = "modal"

    return ParsedBipaSegment(
        raw=raw,
        base=base,
        features=base_feats,
        diacritics=tuple(diacritics),
        tone=tone_str,
        phonation=phonation,
        register=reg,
        is_tone_only=False,
        is_boundary=False,
        is_recognized=recognized,
    )


def segment_features(token: str) -> Mapping[str, TernaryValue]:
    """Return the 28-feature ternary map for ``token``."""
    return parse_bipa_segment(token).features


def strip_stress_marks(token: str) -> str:
    """Strip IPA primary/secondary stress marks (``ˈ``, ``ˌ``) from ``token``."""
    raw = unicodedata.normalize("NFC", token)
    if not any(ch in _STRESS_MARKS for ch in raw):
        return raw
    return "".join(ch for ch in raw if ch not in _STRESS_MARKS)


def strip_stress_from_segment(token: str) -> tuple[str, str]:
    """Return ``(segment_without_stress, extracted_stress_mark)`` for ``token``."""
    raw = unicodedata.normalize("NFC", token)
    stress = ""
    if PRIMARY_STRESS_MARK in raw:
        stress = PRIMARY_STRESS_MARK
    elif SECONDARY_STRESS_MARK in raw:
        stress = SECONDARY_STRESS_MARK
    if not stress:
        return raw, ""
    return "".join(ch for ch in raw if ch not in _STRESS_MARKS), stress


def strip_stress_from_segments(segments: Sequence[str]) -> tuple[str, ...]:
    """Strip ``ˈ``/``ˌ`` from every token in ``segments`` (dropping bare stress tokens)."""
    out: list[str] = []
    for tok in segments:
        cleaned = strip_stress_marks(tok)
        if cleaned:
            out.append(cleaned)
    return tuple(out)


def apply_stress_mark(token: str, stress_mark: str) -> str:
    """Prepend ``stress_mark`` (e.g. ``ˈ``) onto a segmental token without duplicating marks."""
    if not stress_mark:
        return unicodedata.normalize("NFC", token)
    cleaned = strip_stress_marks(token)
    if not cleaned or cleaned in MORPHOLOGICAL_BOUNDARY_TOKENS or is_tone_token(cleaned):
        return unicodedata.normalize("NFC", token)
    return f"{stress_mark}{cleaned}"


def has_stress_mark(token: str) -> bool:
    """Return True iff ``token`` carries primary ``ˈ`` or secondary ``ˌ`` stress."""
    return any(ch in _STRESS_MARKS for ch in token)


def has_primary_stress(token: str) -> bool:
    """Return True iff ``token`` carries primary stress ``ˈ``."""
    return PRIMARY_STRESS_MARK in token


def expand_stress_for_display(segments: Sequence[str]) -> tuple[str, ...]:
    """Split leading IPA stress marks (``ˈ``, ``ˌ``) onto separate tokens for space-joined display.

    For space-separated text grids and prose previews, turns attached ``"ˈu"`` into
    ``("ˈ", "u")`` and ``"ˌaː"`` into ``("ˌ", "aː")`` while leaving tokens without
    leading stress and bare ``"ˈ"``/``"ˌ"`` tokens unchanged.
    """
    out: list[str] = []
    for raw_tok in segments:
        tok = unicodedata.normalize("NFC", raw_tok)
        if len(tok) > 1 and tok[0] in _STRESS_MARKS:
            rest = tok[1:].lstrip()
            if rest:
                out.append(tok[0])
                out.append(rest)
            else:
                out.append(tok[0])
        else:
            out.append(tok)
    return tuple(out)


def reattach_standalone_stress_tokens(segments: Sequence[str]) -> tuple[str, ...]:
    """Re-attach spaced or standalone IPA stress tokens onto the following segment.

    - NFC-normalizes every token.
    - Collapses internal horizontal whitespace immediately after leading ``ˈ``/``ˌ``
      inside a single string token (e.g. ``"ˈ u"`` -> ``"ˈu"``, ``"ˌ  aː"`` -> ``"ˌaː"``).
    - Merges any standalone ``"ˈ"`` or ``"ˌ"`` token onto the immediately following
      non-boundary (``not in {"+", "-"}``), non-tone segmental token.
    - If multiple stress marks stack (e.g. ``("ˌ", "ˈ", "a")`` or ``("ˈ", "ˈa")``),
      keeps the last cleanly without duplicating ``ˈˈ``.
    - Never merges onto standalone tone tokens (e.g. ``"⁵⁵"``), boundaries, or ``"*"``.
    """
    out: list[str] = []
    pending_stress = ""
    for raw_tok in segments:
        tok = unicodedata.normalize("NFC", raw_tok)
        stripped_ws = tok.strip(" \t")
        if stripped_ws and all(ch in _STRESS_MARKS for ch in stripped_ws):
            pending_stress = stripped_ws[-1]
            continue

        tok_l = tok.lstrip(" \t")
        if tok_l and tok_l[0] in _STRESS_MARKS:
            idx = 0
            last_mark = ""
            while idx < len(tok_l) and tok_l[idx] in _STRESS_MARKS:
                last_mark = tok_l[idx]
                idx += 1
            rest = tok_l[idx:].strip(" \t")
            if (
                rest
                and rest not in MORPHOLOGICAL_BOUNDARY_TOKENS
                and not is_tone_token(rest)
                and rest != "*"
            ):
                tok = f"{last_mark}{rest}"
            elif not rest:
                pending_stress = last_mark
                continue

        if pending_stress:
            if (
                tok in MORPHOLOGICAL_BOUNDARY_TOKENS
                or is_tone_token(tok)
                or tok == "*"
            ):
                out.append(pending_stress)
                pending_stress = ""
                out.append(tok)
            else:
                if tok and tok[0] in _STRESS_MARKS:
                    out.append(tok)
                else:
                    out.append(apply_stress_mark(tok, pending_stress))
                pending_stress = ""
        else:
            out.append(tok)

    if pending_stress:
        out.append(pending_stress)
    return tuple(out)


def normalize_stress_spacing_in_dsl(dsl: str) -> str:
    """Collapse horizontal whitespace after ``ˈ``/``ˌ`` before segment/shorthand tokens in rule DSL.

    Converts e.g. ``"ˈ a > ˈ o"`` -> ``"ˈa > ˈo"``, ``"{ˈ a, ˈ e}"`` -> ``"{ˈa, ˈe}"``,
    and ``"a > ə / ˈ V _"`` -> ``"a > ə / ˈV _"``, without touching rule operators,
    boundaries, tone symbols, or newlines.
    """
    if PRIMARY_STRESS_MARK not in dsl and SECONDARY_STRESS_MARK not in dsl:
        return dsl
    nfc = unicodedata.normalize("NFC", dsl)
    return _DSL_STRESS_SPACE_RE.sub(r"\1", nfc)


def strip_tone_from_segment(token: str) -> tuple[str, str | None]:
    """Return ``(segment_without_tone, extracted_tone)`` for ``token``."""
    parsed = parse_bipa_segment(token)
    if parsed.is_tone_only:
        return "", parsed.tone
    if parsed.tone is None:
        return parsed.raw, None
    nfd = unicodedata.normalize("NFD", parsed.raw)
    kept = [
        ch
        for ch in nfd
        if ch not in _TONE_CATEGORY_CHARS
        and ch not in _COMBINING_TONE_MARKS
        and ch not in _ASCII_TONE_DIGITS
    ]
    return unicodedata.normalize("NFC", "".join(kept)), parsed.tone


def is_vowel_segment(token: str) -> bool:
    parsed = parse_bipa_segment(token)
    return not parsed.is_boundary and not parsed.is_tone_only and parsed.features["syllabic"] == "+"


def is_consonant_segment(token: str) -> bool:
    parsed = parse_bipa_segment(token)
    return not parsed.is_boundary and not parsed.is_tone_only and parsed.features["syllabic"] == "-"


@functools.lru_cache(maxsize=16384)
def feature_distance(seg_a: str | None, seg_b: str | None) -> float:
    """Weighted 28-feature BIPA distance strictly bounded in ``[0.0, 1.0]``."""
    if seg_a == seg_b:
        return 0.0
    if seg_a is None or seg_b is None:
        return 1.0
    pa = parse_bipa_segment(seg_a)
    pb = parse_bipa_segment(seg_b)
    if pa.is_boundary or pb.is_boundary:
        return 0.0 if pa.raw == pb.raw else 1.0
    if pa.is_tone_only != pb.is_tone_only:
        return 1.0
    if pa.is_tone_only and pb.is_tone_only:
        if pa.tone == pb.tone:
            return 0.0
        return 0.35 if pa.register is not None and pa.register == pb.register else 0.75

    fa = pa.features
    fb = pb.features
    diff = 0.0
    for name in BIPA_FEATURE_NAMES:
        va = fa[name]
        vb = fb[name]
        if va == vb:
            continue
        w = FEATURE_WEIGHTS[name]
        if va == "0" or vb == "0":
            diff += 0.5 * w
        else:
            diff += w
    dist = diff / _TOTAL_FEATURE_WEIGHT
    # Subtle penalty when two distinct segments share a feature vector (e.g. tone contour difference).
    if dist == 0.0 and pa.raw != pb.raw:
        dist = 0.05
    return min(1.0, max(0.0, dist))


def sequence_feature_ned(
    seq_a: Sequence[str],
    seq_b: Sequence[str],
    *,
    ignore_boundaries: bool = True,
    ambiguous_slots_b: Mapping[int, Sequence[str]] | None = None,
) -> float:
    """Normalized feature-weighted edit distance in ``[0.0, 1.0]``.

    When ``ambiguous_slots_b`` is provided (e.g., ``InputForm.ambiguous_slots``
    on ``llm_reconstructed`` targets), position ``j`` in ``seq_b`` matches with
    minimum distance across all allowed merger options at ``j``.
    """
    if ignore_boundaries:
        a = [t for t in seq_a if t not in MORPHOLOGICAL_BOUNDARY_TOKENS]
        b_indexed = [
            (idx, t)
            for idx, t in enumerate(seq_b)
            if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
        ]
    else:
        a = list(seq_a)
        b_indexed = list(enumerate(seq_b))

    m = len(a)
    n = len(b_indexed)
    if m == 0 and n == 0:
        return 0.0
    if m == 0 or n == 0:
        return 1.0

    # Fast exact check including ambiguous_slots compatibility.
    if m == n:
        all_match = True
        for i in range(m):
            orig_j, tok_b = b_indexed[i]
            opts = ambiguous_slots_b.get(orig_j) if ambiguous_slots_b else None
            if opts:
                if a[i] not in opts and a[i] != tok_b:
                    all_match = False
                    break
            elif a[i] != tok_b:
                all_match = False
                break
        if all_match:
            return 0.0

    prev = [float(j) for j in range(n + 1)]
    for i in range(1, m + 1):
        curr = [float(i)] + [0.0] * n
        tok_a = a[i - 1]
        for j in range(1, n + 1):
            orig_j, tok_b = b_indexed[j - 1]
            opts = ambiguous_slots_b.get(orig_j) if ambiguous_slots_b else None
            if opts:
                sub_cost = min(feature_distance(tok_a, opt) for opt in (*opts, tok_b))
            else:
                sub_cost = feature_distance(tok_a, tok_b)
            curr[j] = min(
                prev[j] + 1.0,
                curr[j - 1] + 1.0,
                prev[j - 1] + sub_cost,
            )
        prev = curr
    return min(1.0, max(0.0, prev[n] / float(max(m, n))))


def segment_matches_features(
    token: str,
    predicates: Sequence[str] | Mapping[str, TernaryValue],
) -> bool:
    """Return True iff ``token`` satisfies every ``±feature`` predicate."""
    parsed = parse_bipa_segment(token)
    if parsed.is_boundary or parsed.is_tone_only:
        if isinstance(predicates, Mapping):
            return all(parsed.features.get(normalize_feature_name(k)) == v for k, v in predicates.items())
        parsed_preds = [parse_feature_spec(p) for p in predicates]
        return bool(parsed_preds) and all(parsed.features[k] == v for k, v in parsed_preds)

    if isinstance(predicates, Mapping):
        items = [(normalize_feature_name(k), v) for k, v in predicates.items()]
    else:
        items = [parse_feature_spec(p) for p in predicates]
    return all(parsed.features[fname] == fval for fname, fval in items)


# Canonical segments used when synthesizing feature deltas outside a fixed inventory.
_SYNTHESIS_POOL: tuple[str, ...] = (
    "p", "b", "t", "d", "ʈ", "ɖ", "c", "ɟ", "k", "g", "q", "ɢ", "ʔ",
    "pʰ", "tʰ", "kʰ", "qʰ", "bʱ", "dʱ", "gʱ", "pʼ", "tʼ", "kʼ", "qʼ",
    "pʷ", "kʷ", "gʷ", "qʷ", "pʲ", "tʲ", "kʲ",
    "m", "n", "ɳ", "ɲ", "ŋ", "ɴ",
    "ɸ", "β", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "ʂ", "ʐ", "ɕ", "ʑ",
    "ç", "ʝ", "x", "ɣ", "χ", "ʁ", "ħ", "ʕ", "h", "ɦ", "ɬ", "ɮ",
    "ts", "dz", "tʃ", "dʒ", "tɕ", "dʑ", "pf", "bv",
    "r", "ɾ", "ɹ", "ʀ", "l", "ɭ", "ʎ", "j", "w", "ɥ",
    "i", "y", "ɪ", "ɨ", "ɯ", "u", "ʊ", "e", "ø", "ɛ", "œ", "ə", "ɤ", "o", "ʌ", "ɔ", "æ", "ɐ", "a", "ɑ", "ɒ",
    "iː", "yː", "ɯː", "uː", "eː", "øː", "ɛː", "əː", "ɤː", "oː", "ɔː", "æː", "aː", "ɑː",
    "ĩ", "ĩː", "ỹ", "ỹː", "ɨ̃", "ɨ̃ː", "ɯ̃", "ɯ̃ː", "ũ", "ũː",
    "ẽ", "ẽː", "ø̃", "ø̃ː", "ɛ̃", "ɛ̃ː", "œ̃", "œ̃ː", "ə̃", "ə̃ː",
    "ɤ̃", "ɤ̃ː", "õ", "õː", "ʌ̃", "ʌ̃ː", "ɔ̃", "ɔ̃ː", "æ̃", "æ̃ː",
    "ɐ̃", "ɐ̃ː", "ã", "ãː", "ɑ̃", "ɑ̃ː", "ɒ̃", "ɒ̃ː",
)


def apply_feature_delta(
    segment: str,
    delta: Sequence[str] | Mapping[str, TernaryValue],
    *,
    candidate_inventory: Iterable[str] | None = None,
) -> str:
    """Apply ``[+feature]/[-feature]`` deltas to ``segment`` compositionally.

    Prefers exact matches in ``candidate_inventory`` (if provided), then
    compositional IPA diacritic updates (e.g. ``+long`` -> ``ː``,
    ``+nasal`` -> combining tilde ``\u0303`` before ``ː``,
    ``+spread_glottis`` -> ``ʰ``) or nearest canonical BIPA segment preserving
    ``syllabic``.
    """
    parsed = parse_bipa_segment(segment)
    if parsed.is_boundary or parsed.is_tone_only:
        return segment

    base_seg, stress_mark = strip_stress_from_segment(parsed.raw)

    if isinstance(delta, Mapping):
        updates = {normalize_feature_name(k): v for k, v in delta.items()}
    else:
        updates = dict(parse_feature_spec(item) for item in delta)

    if not updates:
        return segment

    # Clean compositional shortcuts for pure length / vowel-nasalization deltas.
    if set(updates) == {"long"}:
        stem, tone = strip_tone_from_segment(base_seg)
        if updates["long"] == "+":
            if not stem.endswith("ː"):
                return apply_stress_mark(f"{stem}ː{tone or ''}", stress_mark)
            return parsed.raw
        if updates["long"] == "-":
            shortened = stem.replace("ː", "").replace("ˑ", "")
            return apply_stress_mark(f"{shortened}{tone or ''}", stress_mark)

    if (
        parsed.features["syllabic"] == "+"
        and "nasal" in updates
        and set(updates) <= {"nasal", "long"}
        and updates["nasal"] in ("+", "-")
    ):
        stem, tone = strip_tone_from_segment(base_seg)
        length_suffix = ""
        while stem and stem[-1] in ("ː", "ˑ", ":"):
            length_suffix = stem[-1] + length_suffix
            stem = stem[:-1]
        if "long" in updates:
            if updates["long"] == "+":
                if not length_suffix:
                    length_suffix = "ː"
            elif updates["long"] == "-":
                length_suffix = ""
        nfd_stem = unicodedata.normalize("NFD", stem)
        if updates["nasal"] == "+":
            if "\u0303" not in nfd_stem:
                nfd_stem = f"{nfd_stem}\u0303"
        else:
            nfd_stem = nfd_stem.replace("\u0303", "")
        composed_stem = unicodedata.normalize("NFC", nfd_stem)
        return apply_stress_mark(
            f"{composed_stem}{length_suffix}{tone or ''}", stress_mark
        )

    # Deterministic palatalization composition for `[-back, +high]` on `[+consonantal]`
    # segments: non-dorsal consonants compose `Cʲ` (`tʲ, dʲ, sʲ, zʲ, nʲ, lʲ`), while plain
    # back dorsals map directly to their true palatal counterparts (`k->c, g->ɟ, ŋ->ɲ,
    # x->ç, ɣ->ʝ`), mirroring SynthPhylo's `apply_feature_delta` without polluting
    # `_SYNTHESIS_POOL` for full-palatal deltas.
    if (
        updates == {"back": "-", "high": "+"}
        and parsed.is_recognized
        and parsed.features["syllabic"] == "-"
        and parsed.features["consonantal"] == "+"
        and parsed.features["radical"] == "-"
    ):
        if "ʲ" in parsed.diacritics:
            return parsed.raw
        stem, tone = strip_tone_from_segment(base_seg)
        if parsed.features["dorsal"] == "-":
            length_suffix = ""
            while stem and stem[-1] in ("ː", "ˑ", ":"):
                length_suffix = stem[-1] + length_suffix
                stem = stem[:-1]
            cand = f"{stem}ʲ{length_suffix}"
            if parse_bipa_segment(cand).is_recognized:
                return apply_stress_mark(f"{cand}{tone or ''}", stress_mark)
        elif parsed.features["back"] == "+" and not parsed.diacritics:
            _dorsal_palatal_map = {
                "k": "c",
                "g": "ɟ",
                "ɡ": "ɟ",
                "q": "c",
                "ɢ": "ɟ",
                "ŋ": "ɲ",
                "ɴ": "ɲ",
                "x": "ç",
                "χ": "ç",
                "ɣ": "ʝ",
                "ʁ": "ʝ",
                "ʟ": "ʎ",
            }
            pal_target = _dorsal_palatal_map.get(stem)
            if pal_target is not None:
                return apply_stress_mark(f"{pal_target}{tone or ''}", stress_mark)

    target = dict(parsed.features)
    target.update(updates)
    # Harmonize front/back polarity cleanly when back/front changes on vowels.
    if target["syllabic"] == "+":
        if "back" in updates and updates["back"] == "+" and "front" not in updates:
            target["front"] = "-"
        elif "back" in updates and updates["back"] == "-" and "front" not in updates:
            target["front"] = "+"
        elif "front" in updates and updates["front"] == "+" and "back" not in updates:
            target["back"] = "-"
        elif "front" in updates and updates["front"] == "-" and "back" not in updates:
            target["back"] = "+"

    def _dist_to_target(cand_tok: str) -> tuple[int, float, int, str]:
        cp = parse_bipa_segment(cand_tok)
        if cp.is_boundary or cp.is_tone_only:
            return (2, 10.0, 1, cand_tok)
        # Preserve syllabic unless explicitly changed.
        syl_mismatch = 0 if cp.features["syllabic"] == target["syllabic"] else 1
        # Count explicit requested-delta violations heavily.
        req_miss = sum(1 for k, v in updates.items() if cp.features[k] != v)
        d = 0.0
        for name in BIPA_FEATURE_NAMES:
            if name == "high_tone":
                continue
            va = target[name]
            vb = cp.features[name]
            if va != vb:
                d += (0.5 if (va == "0" or vb == "0") else 1.0) * FEATURE_WEIGHTS[name]
        # Prefer exact match on unchanged features (e.g. roundness, height).
        return (req_miss + syl_mismatch * 10, d, 0 if cand_tok != base_seg else 1, cand_tok)

    # First check candidate inventory for an exact delta-satisfying match (stress-stripped
    # so unstressed targets never inherit stray stress from inventory tokens).
    if candidate_inventory:
        inv_pool = [
            s
            for s in dict.fromkeys(
                strip_stress_marks(t)
                for t in candidate_inventory
                if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
            )
            if s
        ]
        if inv_pool:
            best_inv = min(inv_pool, key=_dist_to_target)
            if _dist_to_target(best_inv)[0] == 0 and _dist_to_target(best_inv)[1] <= 1.2:
                return apply_stress_mark(best_inv, stress_mark)

    # Fall back to canonical BIPA synthesis pool, preserving any attached tone and stress.
    _, tone = strip_tone_from_segment(base_seg)
    best_canon = min(_SYNTHESIS_POOL, key=_dist_to_target)
    if tone and not parse_bipa_segment(best_canon).tone:
        return apply_stress_mark(f"{best_canon}{tone}", stress_mark)
    return apply_stress_mark(best_canon, stress_mark)


# 38 built-in BIPA natural classes defined purely via 28-feature predicates (>= 32 required).
BUILTIN_BIPA_NATURAL_CLASSES: Mapping[str, tuple[str, ...]] = {
    "VOWEL": ("+syllabic", "-consonantal"),
    "CONSONANT": ("-syllabic",),
    "OBSTRUENT": ("-syllabic", "-sonorant"),
    "SONORANT": ("+sonorant",),
    "CONSONANTAL_SONORANT": ("-syllabic", "+sonorant"),
    "STOP": ("-syllabic", "-sonorant", "-continuant", "-delayed_release"),
    "PLOSIVE": ("-syllabic", "+consonantal", "-sonorant", "-continuant", "-delayed_release"),
    "VOICELESS_STOP": ("-syllabic", "-sonorant", "-continuant", "-delayed_release", "-voice"),
    "VOICED_STOP": ("-syllabic", "-sonorant", "-continuant", "-delayed_release", "+voice"),
    "ASPIRATED_STOP": ("-syllabic", "-sonorant", "-continuant", "+spread_glottis"),
    "EJECTIVE": ("-syllabic", "-sonorant", "-voice", "+constricted_glottis"),
    "FRICATIVE": ("-syllabic", "-sonorant", "+continuant"),
    "VOICELESS_FRICATIVE": ("-syllabic", "-sonorant", "+continuant", "-voice"),
    "VOICED_FRICATIVE": ("-syllabic", "-sonorant", "+continuant", "+voice"),
    "SIBILANT": ("-syllabic", "+strident", "+coronal"),
    "AFFRICATE": ("-syllabic", "-sonorant", "+delayed_release"),
    "NASAL": ("+nasal", "+sonorant", "-syllabic"),
    "LIQUID": ("-syllabic", "+consonantal", "+sonorant", "-nasal"),
    "RHOTIC": ("-syllabic", "+consonantal", "+sonorant", "-nasal", "-lateral"),
    "LATERAL": ("+lateral",),
    "GLIDE": ("-syllabic", "-consonantal", "+sonorant"),
    "LABIAL": ("+labial", "-syllabic"),
    "CORONAL": ("+coronal", "-syllabic"),
    "DORSAL": ("+dorsal", "-syllabic"),
    "VELAR": ("+dorsal", "+high", "+back", "-syllabic"),
    "UVULAR": ("+dorsal", "-high", "+back", "+radical", "-syllabic"),
    "PALATAL": ("+dorsal", "+high", "+front", "-syllabic"),
    "LARYNGEAL": ("-syllabic", "-consonantal", "-sonorant"),
    "VOICED_OBSTRUENT": ("-syllabic", "-sonorant", "+voice"),
    "VOICELESS_OBSTRUENT": ("-syllabic", "-sonorant", "-voice"),
    "FRONT_VOWEL": ("+syllabic", "+front"),
    "BACK_VOWEL": ("+syllabic", "+back"),
    "CENTRAL_VOWEL": ("+syllabic", "-front", "-back"),
    "HIGH_VOWEL": ("+syllabic", "+high"),
    "LOW_VOWEL": ("+syllabic", "+low"),
    "MID_VOWEL": ("+syllabic", "-high", "-low"),
    "ROUND_VOWEL": ("+syllabic", "+round"),
    "UNROUND_VOWEL": ("+syllabic", "-round"),
    "LONG_VOWEL": ("+syllabic", "+long"),
    "SHORT_VOWEL": ("+syllabic", "-long"),
    "NASAL_VOWEL": ("+syllabic", "+nasal"),
}
assert len(BUILTIN_BIPA_NATURAL_CLASSES) >= 32


def resolve_builtin_class(
    class_id: str,
    input_visible_segments: Iterable[str],
) -> tuple[str, ...]:
    """Resolve a built-in natural class strictly over ``input_visible_segments`` (zero leakage)."""
    predicates = BUILTIN_BIPA_NATURAL_CLASSES.get(class_id)
    if predicates is None:
        raise KeyError(f"Unknown built-in BIPA natural class: {class_id!r}")
    return resolve_segments_from_features(predicates, input_visible_segments)


def resolve_segments_from_features(
    features: Sequence[str],
    input_visible_segments: Iterable[str],
) -> tuple[str, ...]:
    """Select sorted unique segments from ``input_visible_segments`` matching ``features``."""
    if not features:
        return ()
    parsed_preds = [parse_feature_spec(item) for item in features]
    matched: list[str] = []
    for raw_tok in input_visible_segments:
        tok = unicodedata.normalize("NFC", raw_tok)
        if tok in MORPHOLOGICAL_BOUNDARY_TOKENS:
            continue
        parsed = parse_bipa_segment(tok)
        if parsed.is_boundary:
            continue
        if parsed.is_tone_only and not any(fname == "high_tone" for fname, _ in parsed_preds):
            continue
        if all(parsed.features[fname] == fval for fname, fval in parsed_preds):
            matched.append(tok)
    return tuple(sorted(set(matched)))


def segment_matches_builtin_class(token: str, class_id: str) -> bool:
    """Return True iff ``token`` belongs to built-in BIPA natural class ``class_id``."""
    if class_id == "TONE":
        return is_tone_token(token)
    predicates = BUILTIN_BIPA_NATURAL_CLASSES.get(class_id)
    if predicates is None:
        return False
    parsed = parse_bipa_segment(token)
    if parsed.is_boundary or parsed.is_tone_only:
        return False
    return segment_matches_features(token, predicates)


__all__ = [
    "BIPA_FEATURE_NAMES",
    "BUILTIN_BIPA_NATURAL_CLASSES",
    "FEATURE_ALIASES",
    "FEATURE_WEIGHTS",
    "PRIMARY_STRESS_MARK",
    "ParsedBipaSegment",
    "PhonationKind",
    "RegisterKind",
    "SECONDARY_STRESS_MARK",
    "STRESS_MARKS",
    "TernaryValue",
    "apply_feature_delta",
    "apply_stress_mark",
    "expand_stress_for_display",
    "feature_distance",
    "has_primary_stress",
    "has_stress_mark",
    "is_consonant_segment",
    "is_tone_token",
    "is_vowel_segment",
    "normalize_feature_name",
    "normalize_stress_spacing_in_dsl",
    "parse_bipa_segment",
    "parse_feature_spec",
    "reattach_standalone_stress_tokens",
    "resolve_builtin_class",
    "resolve_segments_from_features",
    "segment_features",
    "segment_matches_builtin_class",
    "segment_matches_features",
    "sequence_feature_ned",
    "strip_stress_from_segment",
    "strip_stress_from_segments",
    "strip_stress_marks",
    "strip_tone_from_segment",
]
