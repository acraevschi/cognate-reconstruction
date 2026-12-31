"""Autosegmental Chao-tone docking, floating-tone redocking, and 4-pass intraword constraints.

Zero-dependency port of SynthPhylo's autosegmental tonal execution layer
(``resolve_floating_tones_on_deletion``, ``reconcile_checked_tones_on_form``,
``apply_intraword_tone_constraints``, ``_dock_tones_on_new_nuclei``, and
``WordForm.serialize_tokens``) for ``ForwardRuleEngine`` differential parity.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import json
from typing import Any, Literal
import unicodedata

from cognate_reconstruction.phonology.features import (
    PRIMARY_STRESS_MARK,
    has_stress_mark,
    is_vowel_segment,
    parse_bipa_segment,
    strip_stress_marks,
)
from cognate_reconstruction.phonology.prosody import (
    DEFAULT_SYLLABLE_GRAMMAR,
    SyllableGrammar,
    analyze_prosodic_word,
    opaque_compound_boundary_indices,
)
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.evidence import FormAnalysis
from cognate_reconstruction.schemas.prosody import ProsodicWordStructure, SyllableTemplate
from cognate_reconstruction.schemas.rules import MatchLocation

ToneLevel = Literal["H", "M", "L"]

_CHAO_SUPERSCRIPT_TO_INT: Mapping[str, int] = {
    "¹": 1,
    "²": 2,
    "³": 3,
    "⁴": 4,
    "⁵": 5,
}
_CHAO_BAR_TO_INT: Mapping[str, int] = {
    "˩": 1,
    "˨": 2,
    "˧": 3,
    "˦": 4,
    "˥": 5,
}
_INT_TO_CHAO_SUPERSCRIPT: Mapping[int, str] = {
    1: "¹",
    2: "²",
    3: "³",
    4: "⁴",
    5: "⁵",
}
_INT_TO_CHAO_BAR: Mapping[int, str] = {
    1: "˩",
    2: "˨",
    3: "˧",
    4: "˦",
    5: "˥",
}
_DEFAULT_CHAO_REALIZATION_TABLE: Mapping[tuple[ToneLevel, ...], str] = {
    ("H",): "⁵⁵",
    ("M",): "³³",
    ("L",): "¹¹",
    ("H", "L"): "⁵¹",
    ("H", "M"): "⁵³",
    ("M", "H"): "³⁵",
    ("M", "L"): "³¹",
    ("L", "H"): "¹⁵",
    ("L", "M"): "¹³",
    ("M", "L", "H"): "²¹⁴",
    ("H", "L", "H"): "⁴¹⁴",
    ("L", "H", "L"): "²⁴²",
    ("L", "M", "L"): "¹³¹",
    ("M", "H", "M"): "³⁵³",
    ("H", "M", "H"): "⁵³⁵",
    ("L", "M", "H"): "¹³⁵",
    ("H", "M", "L"): "⁵³¹",
}
_SYMBOLIC_TONE_CHAO_FALLBACK: Mapping[str, str] = {
    "H": "⁵⁵",
    "M": "³³",
    "L": "¹¹",
    "HL": "⁵¹",
    "LH": "¹⁵",
    "H1": "⁵⁵",
    "H2": "³⁵",
    "L1": "³¹",
    "L2": "²¹",
    "A": "³³",
    "B": "³⁵",
    "C": "³¹",
    "D": "⁴⁴",
    "D1": "⁴⁴",
    "D2": "²²",
}
_REDUCED_MINOR_VOWELS: frozenset[str] = frozenset({"ə", "ɨ"})
_IMPLOSIVE_BASES: frozenset[str] = frozenset({"ɓ", "ɗ", "ᶑ", "ʄ", "ɠ", "ʛ"})


# ---------------------------------------------------------------------------
# Core Chao Pitch & Autosegmental Target Primitives
# ---------------------------------------------------------------------------


def is_chao_tone_token(token: str) -> bool:
    """Return True iff ``token`` is a standalone 1–3 digit Chao pitch token (superscript or bar)."""
    if not (1 <= len(token) <= 3):
        return False
    return all(ch in _CHAO_SUPERSCRIPT_TO_INT for ch in token) or all(
        ch in _CHAO_BAR_TO_INT for ch in token
    )


def parse_chao_tone(token: str) -> tuple[int, ...]:
    """Parse a 1–3 digit standalone Chao tone token into integer pitch levels (1..5)."""
    if 1 <= len(token) <= 3:
        if all(ch in _CHAO_SUPERSCRIPT_TO_INT for ch in token):
            return tuple(_CHAO_SUPERSCRIPT_TO_INT[ch] for ch in token)
        if all(ch in _CHAO_BAR_TO_INT for ch in token):
            return tuple(_CHAO_BAR_TO_INT[ch] for ch in token)
    raise ValueError(
        f"Invalid Chao tone token {token!r}: expected 1–3 Chao digits (¹–⁵ or ˩–˥)"
    )


def format_chao_tone(levels: Sequence[int], *, use_bars: bool = False) -> str:
    """Format 1–3 integer pitch levels (1..5) into a standalone Chao tone token."""
    if not (1 <= len(levels) <= 3):
        raise ValueError(f"Chao tone requires 1–3 levels, got {len(levels)}")
    table = _INT_TO_CHAO_BAR if use_bars else _INT_TO_CHAO_SUPERSCRIPT
    chars: list[str] = []
    for lvl in levels:
        if isinstance(lvl, bool) or not isinstance(lvl, int) or lvl not in table:
            raise ValueError(f"Chao pitch level must be an int in 1..5, got {lvl!r}")
        chars.append(table[lvl])
    return "".join(chars)


def chao_tone_distance(tone_a: str, tone_b: str) -> float:
    """Normalized perceptual pitch-contour distance in ``[0.0, 1.0]`` (exact SynthPhylo port)."""
    la = parse_chao_tone(tone_a)
    lb = parse_chao_tone(tone_b)
    if la == lb:
        return 0.0

    def _sample_three(levels: tuple[int, ...]) -> tuple[float, float, float]:
        if len(levels) == 1:
            v = float(levels[0])
            return (v, v, v)
        if len(levels) == 2:
            return (float(levels[0]), 0.5 * (levels[0] + levels[1]), float(levels[1]))
        return (float(levels[0]), float(levels[1]), float(levels[2]))

    sa = _sample_three(la)
    sb = _sample_three(lb)
    height_diff = sum(abs(x - y) for x, y in zip(sa, sb, strict=True)) / 12.0
    slope_a = sa[2] - sa[0]
    slope_b = sb[2] - sb[0]
    slope_diff = abs(slope_a - slope_b) / 8.0
    curv_a = sa[1] - 0.5 * (sa[0] + sa[2])
    curv_b = sb[1] - 0.5 * (sb[0] + sb[2])
    curv_diff = abs(curv_a - curv_b) / 8.0
    return min(1.0, 0.65 * height_diff + 0.25 * slope_diff + 0.10 * curv_diff)


def normalize_tone_targets(
    targets: Sequence[ToneLevel],
    *,
    max_targets: int = 3,
    collapse_adjacent: bool = True,
) -> tuple[ToneLevel, ...]:
    """Normalize an ``H``/``M``/``L`` tone target sequence under ``max_targets`` (exact SynthPhylo port)."""
    if not (1 <= max_targets <= 3):
        raise ValueError(f"max_targets must be in 1..3, got {max_targets}")
    if not targets:
        raise ValueError("Tone autosegment sequence must be non-empty")
    validated: list[ToneLevel] = []
    for item in targets:
        if item not in ("H", "M", "L"):
            raise ValueError(
                f"Invalid tone autosegment level {item!r}; expected 'H', 'M', or 'L'"
            )
        if collapse_adjacent and validated and validated[-1] == item:
            continue
        validated.append(item)
    if len(validated) > max_targets:
        if max_targets == 1:
            validated = [validated[0]]
        elif max_targets == 2:
            validated = [validated[0], validated[-1]]
        else:
            validated = [validated[0], validated[len(validated) // 2], validated[-1]]
        if collapse_adjacent:
            deduped: list[ToneLevel] = []
            for item in validated:
                if not deduped or deduped[-1] != item:
                    deduped.append(item)
            validated = deduped
    return tuple(validated)


def chao_to_targets(chao: str, *, max_targets: int = 3) -> tuple[ToneLevel, ...]:
    """Convert a Chao pitch token (e.g. ``'¹³'``, ``'⁵⁵'``) into normalized ``H``/``M``/``L`` targets."""
    levels = parse_chao_tone(chao)
    raw: list[ToneLevel] = []
    for lvl in levels:
        if lvl >= 4:
            raw.append("H")
        elif lvl <= 2:
            raw.append("L")
        else:
            raw.append("M")
    return normalize_tone_targets(tuple(raw), max_targets=max_targets)


def realize_tone_autosegment(
    targets: Sequence[ToneLevel],
    *,
    max_targets: int = 3,
    use_bars: bool = False,
) -> str:
    """Realize an ``H``/``M``/``L`` autosegment sequence as a standalone Chao tone token."""
    norm = normalize_tone_targets(targets, max_targets=max_targets)
    if norm in _DEFAULT_CHAO_REALIZATION_TABLE:
        chao = _DEFAULT_CHAO_REALIZATION_TABLE[norm]
        if len(chao) > max_targets:
            chao = chao[0] if max_targets == 1 else chao[:max_targets]
        if use_bars:
            return format_chao_tone(parse_chao_tone(chao), use_bars=True)
        return chao
    level_map: dict[ToneLevel, int] = {"L": 1, "M": 3, "H": 5}
    if len(norm) == 1:
        lvl = level_map[norm[0]]
        return (
            format_chao_tone((lvl,), use_bars=use_bars)
            if max_targets == 1
            else format_chao_tone((lvl, lvl), use_bars=use_bars)
        )
    return format_chao_tone(tuple(level_map[t] for t in norm), use_bars=use_bars)


def _canonical_level_chao(
    level: int | ToneLevel,
    *,
    max_targets: int,
    use_bars: bool = False,
) -> str:
    if isinstance(level, str):
        lvl = {"H": 5, "M": 3, "L": 1}[level]
    else:
        lvl = int(level)
    return (
        format_chao_tone((lvl,), use_bars=use_bars)
        if max_targets == 1
        else format_chao_tone((lvl, lvl), use_bars=use_bars)
    )


def _ensure_canonical_chao(chao: str, *, max_targets: int) -> str:
    if max_targets >= 2 and len(chao) == 1 and is_chao_tone_token(chao):
        return chao + chao
    return chao


def _chao_levels_2digit(contour: str | None) -> tuple[int, ...] | None:
    if not contour or not is_chao_tone_token(contour):
        return None
    lvls = parse_chao_tone(contour)
    if not lvls:
        return None
    if len(lvls) == 1:
        return (lvls[0], lvls[0])
    return lvls


def _chao_pitch_endpoint_distance(
    lvls_a: tuple[int, ...],
    lvls_b: tuple[int, ...],
) -> float:
    mean_a = sum(lvls_a) / float(len(lvls_a))
    mean_b = sum(lvls_b) / float(len(lvls_b))
    return abs(mean_a - mean_b) + 0.5 * (
        abs(lvls_a[0] - lvls_b[0]) + abs(lvls_a[-1] - lvls_b[-1])
    )


def resolve_redocked_tone_category(
    source_contour: str | None,
    host_contour: str | None,
    tone_realization_map: Mapping[str, str] | None,
    *,
    fallback_category: str | None = None,
) -> str:
    """Map a coalesced/redocked tone onto the nearest active category in ``tone_realization_map``."""
    tmap = tone_realization_map or {}
    valid_items = [
        (cat, chao)
        for cat, chao in tmap.items()
        if cat and not cat.upper().startswith("REDOCKED")
    ]
    if not valid_items and tmap:
        valid_items = [(cat, chao) for cat, chao in tmap.items() if cat]

    if valid_items:
        src_lvls = _chao_levels_2digit(source_contour)
        host_lvls = _chao_levels_2digit(host_contour)
        primary_lvls = src_lvls if src_lvls is not None else host_lvls
        if primary_lvls is not None:
            scored: list[tuple[float, float, str]] = []
            for cat, chao in valid_items:
                cand_lvls = _chao_levels_2digit(chao)
                if cand_lvls is None:
                    continue
                d_primary = _chao_pitch_endpoint_distance(primary_lvls, cand_lvls)
                d_tie = (
                    _chao_pitch_endpoint_distance(host_lvls, cand_lvls)
                    if (src_lvls is not None and host_lvls is not None)
                    else 0.0
                )
                scored.append((d_primary, d_tie, cat))
            if scored:
                scored.sort(key=lambda item: (item[0], item[1], item[2]))
                return scored[0][2]
        for pref in ("A", "A1", "A2", "R1", "H", "M"):
            if any(cat == pref for cat, _ in valid_items):
                return pref
        return sorted(cat for cat, _ in valid_items)[0]

    if fallback_category and not fallback_category.upper().startswith("REDOCKED"):
        return fallback_category
    ref_lvls = _chao_levels_2digit(source_contour) or _chao_levels_2digit(host_contour)
    if ref_lvls is not None:
        if ref_lvls[0] > ref_lvls[-1]:
            return "C"
        if ref_lvls[0] < ref_lvls[-1]:
            return "B"
        mean_p = sum(ref_lvls) / float(len(ref_lvls))
        return "H" if mean_p >= 4.0 else ("L" if mean_p <= 2.0 else "A")
    return "A"


def merge_coalesced_tones(
    t_left: str,
    t_right: str,
    *,
    tone_map: Mapping[str, str] | None = None,
    max_targets: int | None = None,
) -> str:
    """Merge two coalesced vowel tones using SynthPhylo's exact 4-step temporal algorithm."""
    if not (is_chao_tone_token(t_left) and is_chao_tone_token(t_right)):
        if (
            t_left
            and t_right
            and set(t_left) <= {"H", "M", "L"}
            and set(t_right) <= {"H", "M", "L"}
        ):
            cap = max(1, min(3, int(max_targets))) if max_targets is not None else 2
            left_hml: tuple[ToneLevel, ...] = tuple(t_left)  # type: ignore[assignment]
            right_hml: tuple[ToneLevel, ...] = tuple(t_right)  # type: ignore[assignment]
            return "".join(
                normalize_tone_targets(left_hml + right_hml, max_targets=cap)
            )
        return t_left

    tmap: dict[str, str] = {
        str(k): str(v)
        for k, v in (tone_map or {}).items()
        if k and v and is_chao_tone_token(str(v))
    }
    use_bars = (
        all(ch in _CHAO_BAR_TO_INT for ch in t_left)
        and all(ch in _CHAO_BAR_TO_INT for ch in t_right)
        and not any(
            ch in _CHAO_SUPERSCRIPT_TO_INT for val in tmap.values() for ch in val
        )
    )
    if max_targets is not None:
        max_t = max(1, min(3, int(max_targets)))
    else:
        observed = [*tmap.values(), t_left, t_right]
        max_len = max((len(tok) for tok in observed), default=2)
        max_t = 3 if max_len >= 3 else (2 if max_len == 2 else 1)

    left_targets = chao_to_targets(t_left, max_targets=max_t)
    right_targets = chao_to_targets(t_right, max_targets=max_t)
    norm_targets = normalize_tone_targets(
        left_targets + right_targets,
        max_targets=max_t,
    )

    seq_key = "".join(norm_targets)
    if (
        seq_key in tmap
        and is_chao_tone_token(tmap[seq_key])
        and len(tmap[seq_key]) <= max_t
        and (max_t == 1 or len(tmap[seq_key]) >= 2)
    ):
        new_chao = tmap[seq_key]
    else:
        new_chao = realize_tone_autosegment(
            norm_targets,
            max_targets=max_t,
            use_bars=use_bars,
        )
        if max_t >= 2 and len(new_chao) == 1:
            new_chao = new_chao + new_chao

    if tmap:
        def _canon_chao(tok: str) -> str:
            return (
                tok + tok
                if (max_t >= 2 and len(tok) == 1 and is_chao_tone_token(tok))
                else tok
            )

        t_left_canon = _canon_chao(t_left)
        left_cat = next(
            (
                cat
                for cat, chao in tmap.items()
                if cat
                and not cat.upper().startswith("REDOCKED")
                and _canon_chao(chao) == t_left_canon
            ),
            None,
        )
        contour_changed = norm_targets != left_targets or new_chao != t_left
        if contour_changed or left_cat is None or left_cat not in tmap:
            new_cat = resolve_redocked_tone_category(
                new_chao,
                t_left,
                tmap,
                fallback_category=left_cat,
            )
        else:
            new_cat = left_cat
        if new_cat in tmap and is_chao_tone_token(tmap[new_cat]):
            new_chao = tmap[new_cat]
            if max_t >= 2 and len(new_chao) == 1:
                new_chao = new_chao + new_chao

    return new_chao


# ---------------------------------------------------------------------------
# ToneConstraintConfig & Syllable / Inventory Classifiers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToneConstraintConfig:
    """Declarative prosodic tone-constraint config matching SynthPhylo's per-node contract."""

    float_dock_direction: Literal["left", "right"] = "left"
    max_targets_per_tbu: int = 3
    affix_tone_policy: Literal["toneless", "stem_spread", "default_low", "polar"] = "toneless"
    sandhi_regime: Literal[
        "none", "meeussen_left", "meeussen_right", "right_dominant", "left_dominant"
    ] = "none"
    allow_contour_on_checked: bool = False
    minor_presyllable_neutral: bool = True
    checked_tone_categories: tuple[str, ...] | None = None
    checked_opening_map: Mapping[str, str] = field(default_factory=dict)
    checked_opening_chao_map: Mapping[str, str] = field(default_factory=dict)
    checked_chao_tones: tuple[str, ...] = ()
    tone_domain: str | None = None
    tone_regime: str | None = None
    enforce_checked_syllable_licensing: bool = True
    enforce_ocp_and_sandhi: bool = True

    @classmethod
    def from_mapping(
        cls,
        data: ToneConstraintConfig | Mapping[str, Any] | None,
    ) -> ToneConstraintConfig | None:
        if data is None:
            return None
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            return None

        raw_dir = str(data.get("float_dock_direction", "left") or "left").strip().lower()
        dock_dir: Literal["left", "right"] = "right" if raw_dir == "right" else "left"

        raw_max_t = data.get("max_targets_per_tbu", 3)
        max_t = max(1, min(3, int(raw_max_t))) if raw_max_t is not None else 3

        raw_aff = str(data.get("affix_tone_policy", "toneless") or "toneless").strip().lower()
        aff_pol: Literal["toneless", "stem_spread", "default_low", "polar"] = (
            raw_aff
            if raw_aff in ("toneless", "stem_spread", "default_low", "polar")
            else "toneless"
        )  # type: ignore[assignment]

        raw_sandhi = str(data.get("sandhi_regime", "none") or "none").strip().lower()
        sandhi: Literal[
            "none", "meeussen_left", "meeussen_right", "right_dominant", "left_dominant"
        ] = (
            raw_sandhi
            if raw_sandhi
            in ("none", "meeussen_left", "meeussen_right", "right_dominant", "left_dominant")
            else "none"
        )  # type: ignore[assignment]

        if "allow_contour_on_checked" in data and data["allow_contour_on_checked"] is not None:
            allow_checked_contour = bool(data["allow_contour_on_checked"])
        elif (
            "enforce_contour_crowding_simplification" in data
            and data["enforce_contour_crowding_simplification"] is not None
        ):
            allow_checked_contour = not bool(data["enforce_contour_crowding_simplification"])
        else:
            allow_checked_contour = False

        if "minor_presyllable_neutral" in data and data["minor_presyllable_neutral"] is not None:
            minor_neutral = bool(data["minor_presyllable_neutral"])
        elif (
            "keep_reduced_presyllables_toneless" in data
            and data["keep_reduced_presyllables_toneless"] is not None
        ):
            minor_neutral = bool(data["keep_reduced_presyllables_toneless"])
        else:
            minor_neutral = True

        checked_cats: tuple[str, ...] | None = None
        if "checked_tone_categories" in data:
            raw_cc = data["checked_tone_categories"]
            if raw_cc is None:
                checked_cats = None
            elif isinstance(raw_cc, str):
                checked_cats = tuple(s.strip() for s in raw_cc.split(",") if s.strip())
            else:
                checked_cats = tuple(str(s).strip() for s in raw_cc if str(s).strip())

        opening_map: dict[str, str] = {}
        raw_om = data.get("checked_opening_map")
        if isinstance(raw_om, Mapping):
            opening_map = {str(k): str(v) for k, v in raw_om.items() if k and v}
        elif isinstance(data.get("checked_opening_map_json"), str):
            raw_omj = str(data["checked_opening_map_json"]).strip()
            if raw_omj:
                try:
                    parsed_om = json.loads(raw_omj)
                    if isinstance(parsed_om, Mapping):
                        opening_map = {
                            str(k): str(v) for k, v in parsed_om.items() if k and v
                        }
                except ValueError:
                    pass

        opening_chao_map: dict[str, str] = {}
        raw_ocm = data.get("checked_opening_chao_map")
        if isinstance(raw_ocm, Mapping):
            opening_chao_map = {
                unicodedata.normalize("NFC", str(k)): unicodedata.normalize("NFC", str(v))
                for k, v in raw_ocm.items()
                if k and v
            }

        checked_chao: tuple[str, ...] = ()
        raw_cch = data.get("checked_chao_tones")
        if isinstance(raw_cch, str):
            checked_chao = tuple(
                unicodedata.normalize("NFC", s.strip())
                for s in raw_cch.split(",")
                if s.strip()
            )
        elif isinstance(raw_cch, Iterable):
            checked_chao = tuple(
                unicodedata.normalize("NFC", str(s).strip())
                for s in raw_cch
                if str(s).strip()
            )

        raw_dom = data.get("tone_domain")
        tone_dom = str(raw_dom).strip().lower() if isinstance(raw_dom, str) and raw_dom.strip() else None

        raw_reg = data.get("tone_regime")
        tone_reg = str(raw_reg).strip().lower() if isinstance(raw_reg, str) and raw_reg.strip() else None

        enf_chk = (
            bool(data["enforce_checked_syllable_licensing"])
            if "enforce_checked_syllable_licensing" in data
            and data["enforce_checked_syllable_licensing"] is not None
            else True
        )
        enf_ocp = (
            bool(data["enforce_ocp_and_sandhi"])
            if "enforce_ocp_and_sandhi" in data
            and data["enforce_ocp_and_sandhi"] is not None
            else True
        )

        return cls(
            float_dock_direction=dock_dir,
            max_targets_per_tbu=max_t,
            affix_tone_policy=aff_pol,
            sandhi_regime=sandhi,
            allow_contour_on_checked=allow_checked_contour,
            minor_presyllable_neutral=minor_neutral,
            checked_tone_categories=checked_cats,
            checked_opening_map=opening_map,
            checked_opening_chao_map=opening_chao_map,
            checked_chao_tones=checked_chao,
            tone_domain=tone_dom,
            tone_regime=tone_reg,
            enforce_checked_syllable_licensing=enf_chk,
            enforce_ocp_and_sandhi=enf_ocp,
        )


def is_checked_syllable_tokens(coda_tokens: Sequence[str]) -> bool:
    """Return True iff coda ends in an oral obstruent stop or glottal stop ``ʔ`` (exact SynthPhylo)."""
    if not coda_tokens:
        return False
    last_clean = strip_stress_marks(unicodedata.normalize("NFC", coda_tokens[-1]))
    if last_clean == "ʔ":
        return True
    parsed = parse_bipa_segment(last_clean)
    if parsed.base == "ʔ":
        return True
    fv = parsed.features
    return fv["sonorant"] == "-" and fv["continuant"] == "-"


def is_implosive_token(token: str) -> bool:
    """Return True iff ``token`` is a voiced glottalic implosive (``ɓ, ɗ, ᶑ, ʄ, ɠ, ʛ``)."""
    clean = strip_stress_marks(unicodedata.normalize("NFC", token))
    parsed = parse_bipa_segment(clean)
    return parsed.base in _IMPLOSIVE_BASES


def _is_checked_tone_category_name(cat: str | None) -> bool:
    if not cat:
        return False
    return cat == "D" or (cat.startswith("D") and len(cat) >= 2 and cat[1:].isdigit())


def _mean_chao_pitch(chao: str) -> float:
    lvls = parse_chao_tone(chao)
    return sum(lvls) / float(len(lvls))


def is_true_privative_zero_tone_system(
    tone_domain: str | None,
    tone_map: Mapping[str, str] | None,
) -> bool:
    """Exact port of SynthPhylo ``is_true_privative_zero_tone_system``."""
    if tone_domain != "syllable_privative":
        return False
    return sum(1 for v in (tone_map or {}).values() if str(v).strip()) <= 1


def is_equipollent_syllable_tone_system(
    tone_domain: str | None,
    tone_map: Mapping[str, str] | None,
) -> bool:
    """Exact port of SynthPhylo ``is_equipollent_syllable_tone_system``."""
    if tone_domain == "omnisyllabic_contour":
        return True
    if tone_domain == "syllable_privative":
        return not is_true_privative_zero_tone_system(tone_domain, tone_map)
    return False


def _is_privative_simple_system(
    tone_domain: str | None,
    tone_map: Mapping[str, str] | None,
) -> bool:
    tmap = tone_map or {}
    if tmap:
        overt_count = sum(1 for v in tmap.values() if str(v).strip())
        if overt_count > 1:
            return False
    if tone_domain == "word_culminative":
        return True
    if is_true_privative_zero_tone_system(tone_domain, tmap):
        return True
    if len(tmap) <= 1:
        return True
    return False


def _is_reduced_minor_presyllable(
    syl: SyllableTemplate,
    domain_len: int,
    syl_pos: int,
    bare_segments: Sequence[str],
    *,
    domain_has_explicit_stress: bool,
    minor_presyllable_neutral: bool,
) -> bool:
    """Exact port of SynthPhylo ``is_reduced_minor_presyllable``."""
    if not minor_presyllable_neutral:
        return False
    if domain_len < 2 or syl_pos >= domain_len - 1:
        return False
    syl_stressed = syl.stressed if domain_has_explicit_stress else False
    if syl_stressed or syl.coda_indices or not syl.nucleus_indices:
        return False
    nuc_tok = strip_stress_marks(
        unicodedata.normalize("NFC", bare_segments[syl.nucleus_indices[0]])
    )
    if nuc_tok not in _REDUCED_MINOR_VOWELS:
        return False
    return parse_bipa_segment(nuc_tok).features["long"] == "-"


def _local_max_targets_for_syllable(
    syl: SyllableTemplate,
    domain_len: int,
    syl_pos: int,
    bare_segments: Sequence[str],
    *,
    domain_has_explicit_stress: bool,
) -> int:
    """Exact port of SynthPhylo ``local_max_targets_for_syllable`` (``CVV > CVR > CVO > CV``)."""
    coda_toks = [bare_segments[i] for i in syl.coda_indices]
    if is_checked_syllable_tokens(coda_toks):
        return 1
    syl_stressed = syl.stressed if domain_has_explicit_stress else False
    is_long = False
    if syl.nucleus_indices:
        nuc_tok = bare_segments[syl.nucleus_indices[0]]
        is_long = (
            parse_bipa_segment(nuc_tok).features["long"] == "+"
            or "ː" in nuc_tok
            or "ˑ" in nuc_tok
        )
    if syl_pos == domain_len - 1 or syl_stressed or is_long:
        return 3
    return 2


def snap_tone_to_active_inventory(
    contour_or_cat: str | None,
    *,
    is_checked_syllable: bool = False,
    tone_realization_map: Mapping[str, str],
    tone_domain: str | None = None,
    checked_tone_categories: Sequence[str] | None = None,
    preferred_category: str | None = None,
) -> tuple[str, str] | None:
    """Exact port of SynthPhylo ``snap_tone_to_active_inventory``."""
    if not tone_realization_map:
        return None
    valid_map: dict[str, str] = {
        cat: chao
        for cat, chao in tone_realization_map.items()
        if cat and not cat.upper().startswith("REDOCKED") and is_chao_tone_token(chao)
    }
    if not valid_map:
        return None

    is_privative_h = (
        (
            is_true_privative_zero_tone_system(tone_domain, valid_map)
            or tone_domain == "word_culminative"
        )
        and set(valid_map) == {"H"}
    )
    if is_privative_h:
        h_chao = valid_map["H"]
        if contour_or_cat is None:
            return None
        if contour_or_cat == "H" or contour_or_cat == h_chao:
            return ("H", h_chao)
        if is_chao_tone_token(contour_or_cat):
            return ("H", h_chao) if _mean_chao_pitch(contour_or_cat) >= 3.5 else None
        if contour_or_cat in ("H1", "H2"):
            return ("H", h_chao)
        return None

    if checked_tone_categories is not None:
        checked_set = {c for c in checked_tone_categories if c in valid_map}
    else:
        checked_set = {c for c in valid_map if _is_checked_tone_category_name(c)}

    smooth_keys = [c for c in valid_map if c not in checked_set]
    checked_keys = [c for c in valid_map if c in checked_set]
    has_partition = bool(checked_keys) and bool(smooth_keys)

    if has_partition:
        eligible_keys = checked_keys if is_checked_syllable else smooth_keys
    else:
        eligible_keys = list(valid_map)
    eligible_set = set(eligible_keys)

    if contour_or_cat is not None and contour_or_cat in eligible_set:
        return (contour_or_cat, valid_map[contour_or_cat])

    reg_hint: str | None = None
    if (
        contour_or_cat is not None
        and not is_chao_tone_token(contour_or_cat)
        and len(contour_or_cat) >= 2
        and contour_or_cat[-1] in ("1", "2")
    ):
        reg_hint = contour_or_cat[-1]

    if (
        contour_or_cat is not None
        and contour_or_cat in checked_set
        and not is_checked_syllable
        and preferred_category is not None
        and preferred_category in eligible_set
    ):
        return (preferred_category, valid_map[preferred_category])

    if contour_or_cat is None:
        if preferred_category is not None and preferred_category in eligible_set:
            return (preferred_category, valid_map[preferred_category])
        if is_checked_syllable and checked_keys:
            for pref_c in ("D", "D1", "D2"):
                if pref_c in eligible_set:
                    return (pref_c, valid_map[pref_c])
            c0 = sorted(eligible_keys)[0]
            return (c0, valid_map[c0])
        for pref_s in ("A", "A1", "A2", "R1"):
            if pref_s in eligible_set:
                return (pref_s, valid_map[pref_s])
        target_chao = "³³"
    elif contour_or_cat in valid_map:
        target_chao = valid_map[contour_or_cat]
    elif is_chao_tone_token(contour_or_cat):
        exact_matches = [c for c in eligible_keys if valid_map[c] == contour_or_cat]
        if exact_matches:
            if preferred_category is not None and preferred_category in exact_matches:
                return (preferred_category, valid_map[preferred_category])
            if reg_hint is not None:
                reg_exact = [c for c in exact_matches if len(c) >= 2 and c[-1] == reg_hint]
                if reg_exact:
                    c0 = sorted(reg_exact)[0]
                    return (c0, valid_map[c0])
            c0 = sorted(exact_matches)[0]
            return (c0, valid_map[c0])
        target_chao = contour_or_cat
    else:
        target_chao = _SYMBOLIC_TONE_CHAO_FALLBACK.get(contour_or_cat, "³³")

    tgt_lvls = _chao_levels_2digit(target_chao) or (3, 3)
    scored: list[tuple[float, float, str]] = []
    for cat in eligible_keys:
        cand_chao = valid_map[cat]
        cand_lvls = _chao_levels_2digit(cand_chao) or (3, 3)
        dist_main = chao_tone_distance(target_chao, cand_chao)
        dist_ep = _chao_pitch_endpoint_distance(tgt_lvls, cand_lvls)
        reg_pen = 0.0
        if reg_hint is not None and any(len(c) >= 2 and c[-1] == reg_hint for c in eligible_keys):
            if not (len(cat) >= 2 and cat[-1] == reg_hint):
                reg_pen = 0.25
        pref_adj = -0.05 if (preferred_category is not None and cat == preferred_category) else 0.0
        scored.append((dist_main + reg_pen + pref_adj, dist_ep, cat))
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    best_cat = scored[0][2]
    return (best_cat, valid_map[best_cat])


def _checked_set_for_map(
    tmap: Mapping[str, str],
    checked_tone_categories: Sequence[str] | None,
    *,
    tone_regime: str | None = None,
    checked_opening_map: Mapping[str, str] | None = None,
) -> set[str]:
    if checked_tone_categories is None:
        return {c for c in tmap if _is_checked_tone_category_name(c)}
    checked = {c for c in checked_tone_categories if c in tmap}
    if (
        not checked_tone_categories
        and (tone_regime or "").strip().lower() == "complex"
        and not checked_opening_map
        and len(tmap) >= 3
    ):
        return {c for c in tmap if _is_checked_tone_category_name(c)}
    return checked


def _lowest_level_category_and_chao(
    tmap: Mapping[str, str],
    checked_set: set[str],
    max_targets: int,
    *,
    is_checked: bool = False,
) -> tuple[str, str]:
    smooth_keys = [c for c in tmap if c not in checked_set and is_chao_tone_token(tmap[c])]
    checked_keys = [c for c in tmap if c in checked_set and is_chao_tone_token(tmap[c])]
    has_part = bool(smooth_keys) and bool(checked_keys)
    pool_keys = checked_keys if (has_part and is_checked) else (smooth_keys if has_part else list(tmap))

    candidates: list[tuple[float, int, str, str]] = []
    for cat in pool_keys:
        chao = tmap.get(cat, "")
        if not is_chao_tone_token(chao) or len(chao) > max_targets:
            continue
        lvls = parse_chao_tone(chao)
        is_nonlevel = 0 if len(set(lvls)) == 1 else 1
        mean_pitch = sum(lvls) / len(lvls)
        candidates.append((mean_pitch + 0.5 * is_nonlevel, len(lvls), cat, chao))
    if not candidates:
        for cat in pool_keys:
            chao = tmap.get(cat, "")
            if is_chao_tone_token(chao):
                lvls = parse_chao_tone(chao)
                candidates.append((sum(lvls) / len(lvls), len(lvls), cat, chao))
    if candidates:
        candidates.sort()
        _, _, cat, chao = candidates[0]
        return cat, chao
    return "L", _canonical_level_chao("L", max_targets=max_targets)


def _right_dominant_dissimilate(
    chao: str,
    levels: tuple[int, ...],
    tmap: Mapping[str, str],
    checked_set: set[str],
    max_targets: int,
    *,
    is_checked: bool = False,
    min_chao_digits: int = 2,
    current_category: str | None = None,
) -> tuple[str | None, str]:
    """Exact port of SynthPhylo ``_right_dominant_dissimilate``."""
    if not tmap:
        return current_category, chao

    smooth_keys = [c for c in tmap if c not in checked_set and is_chao_tone_token(tmap[c])]
    checked_keys = [c for c in tmap if c in checked_set and is_chao_tone_token(tmap[c])]
    has_part = bool(smooth_keys) and bool(checked_keys)
    pool_keys = checked_keys if (has_part and is_checked) else (smooth_keys if has_part else list(tmap))

    if is_checked:
        ideal_chao = _canonical_level_chao(levels[0], max_targets=max(max_targets, min_chao_digits))
    elif len(levels) == 3 and levels[1] < levels[0] and levels[1] < levels[2]:
        ideal_chao = "³⁵" if max_targets >= 2 else "⁵"
    elif levels[0] > levels[-1]:
        if levels[0] >= 5:
            ideal_chao = "⁵⁵" if max_targets >= 2 else "⁵"
        elif levels[0] == 3:
            ideal_chao = "³³" if max_targets >= 2 else "³"
        elif levels[0] <= 2:
            ideal_chao = "²⁴" if max_targets >= 2 else "³"
        else:
            ideal_chao = (
                format_chao_tone((levels[0], levels[0]))
                if max_targets >= 2
                else format_chao_tone((levels[0],))
            )
    elif levels[0] < levels[-1]:
        if levels[0] <= 1:
            ideal_chao = "¹¹" if max_targets >= 2 else "¹"
        elif chao == "³⁵":
            ideal_chao = "³³" if max_targets >= 2 else "³"
        else:
            ideal_chao = (
                format_chao_tone((levels[0], levels[0]))
                if max_targets >= 2
                else format_chao_tone((levels[0],))
            )
    else:
        ideal_chao = _canonical_level_chao(levels[0], max_targets=max(max_targets, min_chao_digits))

    slope = levels[-1] - levels[0]
    scored: list[tuple[int, int, float, str, str]] = []
    for cat in sorted(pool_keys):
        cand = tmap.get(cat, "")
        if not is_chao_tone_token(cand):
            continue
        if cand == chao or (current_category is not None and cat == current_category):
            continue
        c_lvls = parse_chao_tone(cand)
        fits_cap = (
            0
            if (
                len(cand) <= max(max_targets, min_chao_digits)
                and len(chao_to_targets(cand, max_targets=3)) <= max_targets
            )
            else 1
        )
        c_slope = c_lvls[-1] - c_lvls[0]
        is_level = len(set(c_lvls)) == 1
        opposite_slope = (slope > 0 and c_slope < 0) or (slope < 0 and c_slope > 0)
        shape_rank = 0 if (is_level or opposite_slope) else 1
        dist_ideal = chao_tone_distance(ideal_chao, cand)
        scored.append((fits_cap, shape_rank, dist_ideal, cat, cand))

    if scored:
        scored.sort()
        _, _, _, best_cat, best_chao = scored[0]
        return best_cat, best_chao
    return current_category, chao


# ---------------------------------------------------------------------------
# Affix Chunk Identification & Pre-Rule Category Inference
# ---------------------------------------------------------------------------


def identify_affix_token_roles(
    bare_segments: Sequence[str],
    *,
    docked_tone_by_idx: Mapping[int, Any] | None = None,
    analysis: FormAnalysis | None = None,
    orig_idx_of_bare: Sequence[int] | None = None,
    respect_compound_boundary: bool = True,
    stress_is_positional: bool = False,
    syllable_grammar: SyllableGrammar | None = None,
) -> dict[int, Literal["prefix", "suffix", "infix"]]:
    """Identify affix token indices and roles (prefix/suffix/infix) within each ``+``-domain.

    If ``analysis`` explicitly marks ``affix`` pieces, uses them directly; otherwise
    splits each ``+``-domain on ``'-'`` and identifies the root chunk (preferring toned
    chunk if mixed toned/toneless, else longest segmental chunk, breaking ties by
    primary stress ``ˈ`` when ``stress_is_positional=False``, and finally leftmost),
    marking preceding chunks as ``'prefix'`` and following chunks as ``'suffix'``.
    """
    n = len(bare_segments)
    roles: dict[int, Literal["prefix", "suffix", "infix"]] = {}

    if analysis is not None and any(p.kind == "affix" for p in analysis.pieces):
        bare_by_orig: dict[int, int] = (
            {orig_i: b_i for b_i, orig_i in enumerate(orig_idx_of_bare)}
            if orig_idx_of_bare is not None
            else {i: i for i in range(n)}
        )
        root_bare_positions = sorted(
            bare_by_orig[idx]
            for p in analysis.pieces
            if p.kind in ("cognate", "whole")
            for idx in p.segment_indices
            if idx in bare_by_orig
        )
        first_root = root_bare_positions[0] if root_bare_positions else 0
        last_root = root_bare_positions[-1] if root_bare_positions else n - 1
        for p in analysis.pieces:
            if p.kind != "affix":
                continue
            b_idxs = [bare_by_orig[i] for i in p.segment_indices if i in bare_by_orig]
            if not b_idxs:
                continue
            if b_idxs[-1] < first_root:
                r_kind: Literal["prefix", "suffix", "infix"] = "prefix"
            elif b_idxs[0] > last_root:
                r_kind = "suffix"
            else:
                r_kind = "infix"
            for bi in b_idxs:
                roles[bi] = r_kind
        return roles

    if "-" not in bare_segments:
        return roles

    # Partition into opaque `+`-delimited domains.
    gram = syllable_grammar if syllable_grammar is not None else DEFAULT_SYLLABLE_GRAMMAR
    opaque_plus = (
        opaque_compound_boundary_indices(
            bare_segments,
            require_syllabic_members=gram.require_syllabic_compound_members,
        )
        if (respect_compound_boundary and gram.compound_boundary_opaque)
        else frozenset()
    )
    domains: list[tuple[int, int]] = []
    start = 0
    for idx, _tok in enumerate(bare_segments):
        if idx in opaque_plus:
            if idx > start:
                domains.append((start, idx))
            start = idx + 1
    if start < n:
        domains.append((start, n))

    toned_keys = set(docked_tone_by_idx.keys()) if docked_tone_by_idx else set()

    for dom_lo, dom_hi in domains:
        chunks: list[list[int]] = []
        cur: list[int] = []
        for idx in range(dom_lo, dom_hi):
            if bare_segments[idx] == "-":
                if cur:
                    chunks.append(cur)
                    cur = []
            elif bare_segments[idx] not in MORPHOLOGICAL_BOUNDARY_TOKENS:
                cur.append(idx)
        if cur:
            chunks.append(cur)
        if len(chunks) < 2:
            continue

        chunk_toned = [any(i in toned_keys for i in ch) for ch in chunks]
        chunk_primary_stressed = [
            (
                False
                if stress_is_positional
                else any(PRIMARY_STRESS_MARK in bare_segments[i] for i in ch)
            )
            for ch in chunks
        ]
        chunk_lens = [len(ch) for ch in chunks]

        if any(chunk_toned) and not all(chunk_toned):
            root_chunk_idx = max(
                range(len(chunks)),
                key=lambda ci: (chunk_toned[ci], chunk_lens[ci], -ci),
            )
        else:
            root_chunk_idx = max(
                range(len(chunks)),
                key=lambda ci: (chunk_lens[ci], chunk_primary_stressed[ci], -ci),
            )

        for ci, ch in enumerate(chunks):
            if ci == root_chunk_idx:
                continue
            r_kind = "prefix" if ci < root_chunk_idx else "suffix"
            for bi in ch:
                roles[bi] = r_kind

    return roles


def infer_tone_category(
    chao: str,
    *,
    is_checked: bool,
    tone_map: Mapping[str, str],
    checked_tone_categories: Sequence[str] | None = None,
    tone_regime: str | None = None,
    checked_opening_map: Mapping[str, str] | None = None,
) -> str | None:
    """Infer declared tone category from ``(chao, is_checked, tone_map)``."""
    if not tone_map:
        return None
    checked_set = _checked_set_for_map(
        tone_map,
        checked_tone_categories,
        tone_regime=tone_regime,
        checked_opening_map=checked_opening_map,
    )
    smooth_keys = [c for c in tone_map if c not in checked_set]
    checked_keys = [c for c in tone_map if c in checked_set]
    has_part = bool(checked_keys) and bool(smooth_keys)

    if has_part:
        primary_pool = checked_keys if is_checked else smooth_keys
        exact_prim = sorted(c for c in primary_pool if tone_map[c] == chao)
        if exact_prim:
            return exact_prim[0]
    exact_all = sorted(c for c, v in tone_map.items() if v == chao)
    if exact_all:
        return exact_all[0]
    return None


# ---------------------------------------------------------------------------
# Nucleus-Docked Extraction, Redocking, Constraints & Serialization
# ---------------------------------------------------------------------------


def extract_nucleus_docked_tones(
    segments: tuple[str, ...],
    prosody: ProsodicWordStructure,
) -> tuple[
    tuple[str, ...],
    tuple[int, ...],
    dict[int, str],
    dict[int, bool],
    frozenset[int],
    ProsodicWordStructure,
]:
    """Strip standalone Chao tone tokens into nucleus-docked bare-segment form.

    Returns ``(bare_segs, orig_idx_of_bare, docked_chao_by_bare, was_checked_by_bare,
    had_tone_after_bare, bare_prosody)``.
    """
    bare_list: list[str] = []
    orig_of_bare: list[int] = []
    bare_of_orig: dict[int, int] = {}
    had_tone_after: set[int] = set()

    for orig_idx, tok in enumerate(segments):
        if is_chao_tone_token(tok):
            if bare_list:
                had_tone_after.add(len(bare_list) - 1)
        else:
            b_idx = len(bare_list)
            bare_list.append(tok)
            orig_of_bare.append(orig_idx)
            bare_of_orig[orig_idx] = b_idx

    bare_segs = tuple(bare_list)
    docked_chao: dict[int, str] = {}
    was_checked: dict[int, bool] = {}

    bare_syllables: list[SyllableTemplate] = []
    for syl in prosody.syllables:
        b_onset = tuple(bare_of_orig[i] for i in syl.onset_indices if i in bare_of_orig)
        b_medial = tuple(bare_of_orig[i] for i in syl.medial_indices if i in bare_of_orig)
        b_nuc = tuple(bare_of_orig[i] for i in syl.nucleus_indices if i in bare_of_orig)
        b_coda = tuple(bare_of_orig[i] for i in syl.coda_indices if i in bare_of_orig)
        b_tone = tuple(bare_of_orig[i] for i in syl.tone_indices if i in bare_of_orig)

        chao_toks = [segments[i] for i in syl.tone_indices if is_chao_tone_token(segments[i])]
        coda_toks = [segments[i] for i in syl.coda_indices]
        syl_checked = is_checked_syllable_tokens(coda_toks)
        if b_nuc:
            was_checked[b_nuc[0]] = syl_checked
            if chao_toks:
                docked_chao[b_nuc[0]] = chao_toks[-1]

        bare_syllables.append(
            SyllableTemplate(
                syllable_index=syl.syllable_index,
                onset_indices=b_onset,
                medial_indices=b_medial,
                nucleus_indices=b_nuc,
                coda_indices=b_coda,
                tone_indices=b_tone,
                phonation=syl.phonation,
                register=syl.register,
                stressed=syl.stressed,
                syllable_type=syl.syllable_type,
                tone_value=syl.tone_value,
            )
        )

    bare_boundary_indices = tuple(
        bare_of_orig[i] for i in prosody.boundary_indices if i in bare_of_orig
    )
    bare_roles = tuple(prosody.slot_roles[orig_i] for orig_i in orig_of_bare)
    bare_prosody = ProsodicWordStructure(
        form_id=prosody.form_id,
        segments=bare_segs,
        syllables=tuple(bare_syllables),
        boundary_indices=bare_boundary_indices,
        slot_roles=bare_roles,
    )

    return (
        bare_segs,
        tuple(orig_of_bare),
        docked_chao,
        was_checked,
        frozenset(had_tone_after),
        bare_prosody,
    )


def _domain_ids_for_bare_segments(
    bare_segments: Sequence[str],
    *,
    respect_compound_boundary: bool = True,
    syllable_grammar: SyllableGrammar | None = None,
) -> list[int]:
    gram = syllable_grammar if syllable_grammar is not None else DEFAULT_SYLLABLE_GRAMMAR
    opaque_plus = (
        opaque_compound_boundary_indices(
            bare_segments,
            require_syllabic_members=gram.require_syllabic_compound_members,
        )
        if (respect_compound_boundary and gram.compound_boundary_opaque)
        else frozenset()
    )
    split_dash = not gram.affix_boundary_transparent
    dom_ids: list[int] = []
    cur = 0
    for idx, tok in enumerate(bare_segments):
        dom_ids.append(cur)
        if (idx in opaque_plus) or (tok == "-" and split_dash):
            cur += 1
    return dom_ids


def resolve_floating_tones_for_bare_deletion(
    bare_before: Sequence[str],
    bare_after: Sequence[str],
    kept_before_to_after: Mapping[int, int],
    deleted_before_indices: frozenset[int],
    tones_before: Mapping[int, tuple[str | None, str]],
    *,
    tone_map: Mapping[str, str] | None = None,
    config: ToneConstraintConfig | None = None,
    syllable_grammar: SyllableGrammar | None = None,
    respect_compound_boundary: bool = True,
) -> dict[int, tuple[str | None, str]]:
    """Exact port of SynthPhylo ``resolve_floating_tones_on_deletion`` on bare segment spans."""
    if not tones_before:
        return {}

    dom_of_before = _domain_ids_for_bare_segments(
        bare_before,
        respect_compound_boundary=respect_compound_boundary,
        syllable_grammar=syllable_grammar,
    )

    kept_by_host: dict[int, tuple[str | None, str]] = {}
    floating: list[tuple[int, str | None, str]] = []
    for old_idx, (cat, chao) in sorted(tones_before.items()):
        if old_idx in deleted_before_indices:
            floating.append((old_idx, cat, chao))
        elif old_idx in kept_before_to_after:
            kept_by_host[kept_before_to_after[old_idx]] = (cat, chao)

    if not floating or not bare_after:
        return kept_by_host

    surviving_vowels_by_domain: dict[int, list[tuple[int, int]]] = {}
    for old_idx, new_idx in sorted(kept_before_to_after.items()):
        if is_vowel_segment(bare_after[new_idx]):
            dom = dom_of_before[old_idx]
            surviving_vowels_by_domain.setdefault(dom, []).append((old_idx, new_idx))

    if not surviving_vowels_by_domain:
        return kept_by_host

    tmap: dict[str, str] = {
        str(k): str(v)
        for k, v in (tone_map or {}).items()
        if k and v and is_chao_tone_token(str(v))
    }
    dock_dir = config.float_dock_direction if config is not None else "left"
    if config is not None:
        max_t = int(config.max_targets_per_tbu)
    else:
        observed = [*tmap.values(), *(ch for _, ch in tones_before.values())]
        max_len = max((len(tok) for tok in observed), default=2)
        max_t = 3 if max_len >= 3 else (2 if max_len == 2 else 1)

    eff_domain = config.tone_domain if config is not None else None
    eff_checked_cats = config.checked_tone_categories if config is not None else None

    # Analyze post-deletion syllables for checked-host status & positional cap.
    local_cap_by_host: dict[int, int] = {}
    host_is_checked: dict[int, bool] = {}
    gram = syllable_grammar if syllable_grammar is not None else DEFAULT_SYLLABLE_GRAMMAR
    prosody_after = analyze_prosodic_word(bare_after, syllable_grammar=gram)
    after_doms = _group_syllables_by_domain(bare_after, prosody_after, gram)
    for dom_syls, dom_has_stress in after_doms:
        dlen = len(dom_syls)
        for spos, syl in enumerate(dom_syls):
            if syl.nucleus_indices:
                nid = syl.nucleus_indices[0]
                coda_toks = [bare_after[i] for i in syl.coda_indices]
                host_is_checked[nid] = is_checked_syllable_tokens(coda_toks)
                if config is not None and not config.allow_contour_on_checked:
                    local_cap_by_host[nid] = _local_max_targets_for_syllable(
                        syl, dlen, spos, bare_after, domain_has_explicit_stress=dom_has_stress
                    )

    use_bars = bool(tones_before) and all(
        all(ch in _CHAO_BAR_TO_INT for ch in chao)
        for _, chao in tones_before.values()
        if is_chao_tone_token(chao)
    ) and not any(ch in _CHAO_SUPERSCRIPT_TO_INT for v in tmap.values() for ch in v)

    def _realize_targets(targets: tuple[ToneLevel, ...], cap: int) -> str:
        seq_key = "".join(targets)
        if seq_key in tmap and is_chao_tone_token(tmap[seq_key]):
            cand = _ensure_canonical_chao(tmap[seq_key], max_targets=max_t)
            if len(cand) <= max_t and (cap > 1 or len(set(cand)) == 1):
                return cand
        if len(targets) == 1:
            return _canonical_level_chao(targets[0], max_targets=max_t, use_bars=use_bars)
        return _ensure_canonical_chao(
            realize_tone_autosegment(
                targets, max_targets=max(2 if max_t >= 2 else 1, cap), use_bars=use_bars
            ),
            max_targets=max_t,
        )

    assignments_by_host: dict[int, tuple[int, list[tuple[int, str | None, str]]]] = {}
    for del_old_idx, fl_cat, fl_chao in floating:
        dom = dom_of_before[del_old_idx]
        dom_hosts = surviving_vowels_by_domain.get(dom, ())
        if not dom_hosts:
            continue
        left_hosts = [(op, np) for op, np in dom_hosts if op < del_old_idx]
        right_hosts = [(op, np) for op, np in dom_hosts if op > del_old_idx]

        chosen: tuple[int, int] | None = None
        if dock_dir == "left":
            if left_hosts:
                chosen = left_hosts[-1]
            elif right_hosts:
                chosen = right_hosts[0]
        else:
            if right_hosts:
                chosen = right_hosts[0]
            elif left_hosts:
                chosen = left_hosts[-1]

        if chosen is None:
            continue
        host_old_pos, host_new_idx = chosen
        if host_new_idx not in assignments_by_host:
            assignments_by_host[host_new_idx] = (host_old_pos, [])
        assignments_by_host[host_new_idx][1].append((del_old_idx, fl_cat, fl_chao))

    for host_new_idx, (host_old_pos, assigned_floats) in sorted(
        assignments_by_host.items(), key=lambda kv: kv[1][0]
    ):
        assigned_floats.sort(key=lambda item: item[0])
        left_floats = [(p, c, ch) for p, c, ch in assigned_floats if p < host_old_pos]
        right_floats = [(p, c, ch) for p, c, ch in assigned_floats if p > host_old_pos]
        existing_host = kept_by_host.get(host_new_idx)

        combined: list[ToneLevel] = []
        for _, _, ch in left_floats:
            combined.extend(chao_to_targets(ch, max_targets=max_t))
        if existing_host is not None:
            combined.extend(chao_to_targets(existing_host[1], max_targets=max_t))
        for _, _, ch in right_floats:
            combined.extend(chao_to_targets(ch, max_targets=max_t))

        host_cap = min(max_t, local_cap_by_host.get(host_new_idx, max_t))
        host_checked = host_is_checked.get(host_new_idx, False)
        norm_targets = normalize_tone_targets(tuple(combined), max_targets=host_cap)
        new_chao = _realize_targets(norm_targets, host_cap)

        if existing_host is not None:
            host_cat, host_chao = existing_host
            if tmap:
                snapped = snap_tone_to_active_inventory(
                    new_chao,
                    is_checked_syllable=host_checked,
                    tone_realization_map=tmap,
                    tone_domain=eff_domain,
                    checked_tone_categories=eff_checked_cats,
                    preferred_category=host_cat,
                )
                if snapped is None:
                    kept_by_host.pop(host_new_idx, None)
                else:
                    kept_by_host[host_new_idx] = snapped
            else:
                kept_by_host[host_new_idx] = (host_cat, new_chao)
        else:
            _, prim_cat, prim_chao = assigned_floats[0]
            if tmap:
                query_fl = prim_chao if len(assigned_floats) == 1 else new_chao
                snapped = snap_tone_to_active_inventory(
                    query_fl,
                    is_checked_syllable=host_checked,
                    tone_realization_map=tmap,
                    tone_domain=eff_domain,
                    checked_tone_categories=eff_checked_cats,
                    preferred_category=prim_cat,
                )
                if snapped is not None:
                    kept_by_host[host_new_idx] = snapped
            else:
                can_reuse_primary = (
                    len(assigned_floats) == 1
                    and len(prim_chao) <= max_t
                    and (host_cap > 1 or len(set(parse_chao_tone(prim_chao))) == 1)
                )
                chao_out = (
                    _ensure_canonical_chao(prim_chao, max_targets=max_t)
                    if can_reuse_primary
                    else new_chao
                )
                kept_by_host[host_new_idx] = (prim_cat, chao_out)

    return kept_by_host


def _group_syllables_by_domain(
    bare_segments: Sequence[str],
    prosody: ProsodicWordStructure,
    grammar: SyllableGrammar,
) -> list[tuple[list[SyllableTemplate], bool]]:
    """Group syllables by prosodic domain, returning ``[(domain_syllables, has_explicit_stress), ...]``."""
    if not prosody.syllables:
        return []
    dom_of_idx = _domain_ids_for_bare_segments(
        bare_segments,
        respect_compound_boundary=True,
        syllable_grammar=grammar,
    )
    grouped: dict[int, list[SyllableTemplate]] = {}
    dom_has_stress: dict[int, bool] = {}
    for idx, tok in enumerate(bare_segments):
        d = dom_of_idx[idx]
        if has_stress_mark(tok):
            dom_has_stress[d] = True
    for syl in prosody.syllables:
        anchor = (
            syl.nucleus_indices[0]
            if syl.nucleus_indices
            else (syl.all_indices[0] if syl.all_indices else 0)
        )
        d = dom_of_idx[anchor] if anchor < len(dom_of_idx) else 0
        grouped.setdefault(d, []).append(syl)
    return [(grouped[d], dom_has_stress.get(d, False)) for d in sorted(grouped)]


def dock_tones_on_new_nuclei(
    bare_segments: Sequence[str],
    new_vowel_indices: set[int] | frozenset[int],
    tones_by_nuc: dict[int, tuple[str | None, str]],
    *,
    tone_map: Mapping[str, str] | None,
    config: ToneConstraintConfig | None,
    syllable_grammar: SyllableGrammar | None = None,
    affix_roles: Mapping[int, Literal["prefix", "suffix", "infix"]] | None = None,
) -> dict[int, tuple[str | None, str]]:
    """Exact port of SynthPhylo ``_dock_tones_on_new_nuclei`` (only docks in equipollent omnisyllabic systems)."""
    if not new_vowel_indices or config is None:
        return tones_by_nuc
    if config.tone_regime == "atonal" or config.tone_domain == "none":
        return tones_by_nuc
    tmap = {
        str(k): str(v)
        for k, v in (tone_map or {}).items()
        if k and v and is_chao_tone_token(str(v))
    }
    if not is_equipollent_syllable_tone_system(config.tone_domain, tmap):
        return tones_by_nuc
    if not tmap:
        return tones_by_nuc

    gram = syllable_grammar if syllable_grammar is not None else DEFAULT_SYLLABLE_GRAMMAR
    prosody = analyze_prosodic_word(bare_segments, syllable_grammar=gram)
    aff_map = affix_roles or {}
    skip_toneless_aff = config.affix_tone_policy == "toneless"
    max_t = int(config.max_targets_per_tbu)
    out = dict(tones_by_nuc)

    for syl in prosody.syllables:
        if not syl.nucleus_indices:
            continue
        nuc_idx = syl.nucleus_indices[0]
        if nuc_idx not in new_vowel_indices or nuc_idx in out:
            continue
        if skip_toneless_aff and nuc_idx in aff_map:
            continue
        coda_toks = [bare_segments[i] for i in syl.coda_indices]
        syl_checked = is_checked_syllable_tokens(coda_toks)
        snapped = snap_tone_to_active_inventory(
            None,
            is_checked_syllable=syl_checked,
            tone_realization_map=tmap,
            tone_domain=config.tone_domain,
            checked_tone_categories=config.checked_tone_categories,
        )
        if snapped is not None:
            out[nuc_idx] = snapped
        else:
            out[nuc_idx] = ("A", "³" if max_t == 1 else "³³")
    return out


def reconcile_and_constrain_tones(
    bare_segments: Sequence[str],
    tones_by_nuc: Mapping[int, tuple[str | None, str]],
    *,
    was_checked_by_nuc: Mapping[int, bool] | None = None,
    tone_map: Mapping[str, str] | None = None,
    config: ToneConstraintConfig,
    syllable_grammar: SyllableGrammar | None = None,
    affix_roles: Mapping[int, Literal["prefix", "suffix", "infix"]] | None = None,
    stress_is_positional: bool = False,
) -> dict[int, tuple[str | None, str]]:
    """Exact 4-pass deterministic SynthPhylo tone reconciliation & intraword constraints."""
    if not bare_segments:
        return {}
    if config.tone_regime == "atonal" or config.tone_domain == "none":
        return {}

    gram = syllable_grammar if syllable_grammar is not None else DEFAULT_SYLLABLE_GRAMMAR
    prosody = analyze_prosodic_word(bare_segments, syllable_grammar=gram)
    if not prosody.syllables:
        return {}

    tmap: dict[str, str] = {
        str(k): str(v)
        for k, v in (tone_map or {}).items()
        if k and v and is_chao_tone_token(str(v))
    }
    max_t = int(config.max_targets_per_tbu)
    was_chk = was_checked_by_nuc or {}
    aff_map = (
        affix_roles
        if affix_roles is not None
        else identify_affix_token_roles(
            bare_segments,
            docked_tone_by_idx=tones_by_nuc,
            respect_compound_boundary=gram.compound_boundary_opaque,
            stress_is_positional=stress_is_positional,
            syllable_grammar=gram,
        )
    )

    checked_cats = _checked_set_for_map(
        tmap,
        config.checked_tone_categories,
        tone_regime=config.tone_regime,
        checked_opening_map=config.checked_opening_map,
    )
    smooth_cats = [c for c in tmap if c not in checked_cats and is_chao_tone_token(tmap[c])]
    has_checked_partition = bool(checked_cats & set(tmap)) and bool(smooth_cats)
    fallback_smooth_cat = smooth_cats[0] if smooth_cats else (next(iter(tmap), "A"))

    # Effective checked Chao opening map (combining category-level & explicit Chao-level maps).
    chao_opening_map: dict[str, str] = {}
    for src_cat, dst_cat in config.checked_opening_map.items():
        if src_cat in tmap and dst_cat in tmap:
            chao_opening_map[tmap[src_cat]] = tmap[dst_cat]
    chao_opening_map.update(config.checked_opening_chao_map)
    checked_chao_set: set[str] = {tmap[c] for c in checked_cats if c in tmap} | set(
        config.checked_chao_tones
    )

    # Seed working tone table with inferred pre-rule categories when missing.
    tone_by_nuc: dict[int, tuple[str | None, str]] = {}
    for nid, (cat, chao) in tones_by_nuc.items():
        if cat is None and tmap:
            cat = infer_tone_category(
                chao,
                is_checked=was_chk.get(nid, False),
                tone_map=tmap,
                checked_tone_categories=config.checked_tone_categories,
                tone_regime=config.tone_regime,
                checked_opening_map=config.checked_opening_map,
            )
        tone_by_nuc[nid] = (cat, chao)

    # Pre-Pass: explicit checked-to-open Chao reopening when a checked syllable became open!
    for syl in prosody.syllables:
        if not syl.nucleus_indices:
            continue
        nid = syl.nucleus_indices[0]
        entry = tone_by_nuc.get(nid)
        if entry is None:
            continue
        cat, chao = entry
        coda_toks = [bare_segments[i] for i in syl.coda_indices]
        is_chk_now = is_checked_syllable_tokens(coda_toks)
        opened_from_checked = (
            not is_chk_now
            and (
                was_chk.get(nid, False)
                or (cat is not None and cat in checked_cats)
                or (chao in checked_chao_set and not tmap)
            )
        )
        if opened_from_checked:
            if cat is not None and cat in config.checked_opening_map and tmap:
                dst_cat = config.checked_opening_map[cat]
                if dst_cat in tmap:
                    tone_by_nuc[nid] = (dst_cat, tmap[dst_cat])
                    continue
            if chao in chao_opening_map:
                dst_chao = chao_opening_map[chao]
                dst_cat_inf = infer_tone_category(
                    dst_chao,
                    is_checked=False,
                    tone_map=tmap,
                    checked_tone_categories=config.checked_tone_categories,
                    tone_regime=config.tone_regime,
                    checked_opening_map=config.checked_opening_map,
                )
                tone_by_nuc[nid] = (dst_cat_inf, dst_chao)

    domains = _group_syllables_by_domain(bare_segments, prosody, gram)
    privative_simple = _is_privative_simple_system(config.tone_domain, tmap)
    equipollent = is_equipollent_syllable_tone_system(config.tone_domain, tmap)
    enforce_crowding = not config.allow_contour_on_checked

    def _is_high_for_meeussen(chao_val: str) -> bool:
        tgts = chao_to_targets(chao_val, max_targets=max_t)
        if tgts == ("H",):
            return True
        if config.tone_regime == "simple" and tgts and tgts[0] == "H":
            return True
        return False

    for dom_syls, dom_has_stress in domains:
        domain_len = len(dom_syls)
        dom_nucs = [s.nucleus_indices[0] for s in dom_syls if s.nucleus_indices]
        if not dom_nucs:
            continue

        for _fp_iter in range(3):
            dom_before = tuple(tone_by_nuc.get(nid) for nid in dom_nucs)

            # --- Pass 1: Closed-Inventory, Privative Hygiene, Checked (D) Licensing ---
            for syl in dom_syls:
                if not syl.nucleus_indices:
                    continue
                nid = syl.nucleus_indices[0]
                entry = tone_by_nuc.get(nid)
                if entry is None:
                    continue
                cat, chao = entry
                coda_toks = [bare_segments[i] for i in syl.coda_indices]
                checked = is_checked_syllable_tokens(coda_toks)

                if tmap:
                    if privative_simple and set(tmap) == {"H"}:
                        snapped_p = snap_tone_to_active_inventory(
                            cat if (cat is not None and cat in tmap) else chao,
                            is_checked_syllable=checked,
                            tone_realization_map=tmap,
                            tone_domain=config.tone_domain,
                            checked_tone_categories=config.checked_tone_categories,
                        )
                        if snapped_p is None:
                            tone_by_nuc.pop(nid, None)
                            continue
                        tone_by_nuc[nid] = snapped_p
                        continue

                    cat_in_map = (
                        cat is not None and cat in tmap and chao == tmap[cat]
                    )
                    part_ok = (
                        (not config.enforce_checked_syllable_licensing)
                        or (not has_checked_partition)
                        or (cat is not None and ((cat in checked_cats) == checked))
                    )
                    if not cat_in_map or not part_ok:
                        pref_open = (
                            config.checked_opening_map.get(cat, fallback_smooth_cat)
                            if (cat is not None and cat in checked_cats and not checked)
                            else None
                        )
                        query_tok = (
                            cat
                            if (cat is not None and cat in tmap)
                            else chao
                        )
                        snapped_c = snap_tone_to_active_inventory(
                            query_tok,
                            is_checked_syllable=checked,
                            tone_realization_map=tmap,
                            tone_domain=config.tone_domain,
                            checked_tone_categories=config.checked_tone_categories,
                            preferred_category=pref_open,
                        )
                        if snapped_c is None:
                            tone_by_nuc.pop(nid, None)
                            continue
                        cat, chao = snapped_c
                        tone_by_nuc[nid] = (cat, chao)

                    if (
                        config.enforce_checked_syllable_licensing
                        and enforce_crowding
                        and checked
                        and is_chao_tone_token(chao)
                    ):
                        lvls = parse_chao_tone(chao)
                        span = max(lvls) - min(lvls)
                        if len(lvls) > 2 or span > 1:
                            elig_chk = [
                                c
                                for c in (
                                    checked_cats & set(tmap)
                                    if has_checked_partition
                                    else set(tmap)
                                )
                                if is_chao_tone_token(tmap[c])
                                and len(parse_chao_tone(tmap[c])) <= 2
                                and (
                                    max(parse_chao_tone(tmap[c]))
                                    - min(parse_chao_tone(tmap[c]))
                                )
                                <= 1
                            ]
                            if elig_chk:
                                ideal_c = _canonical_level_chao(lvls[0], max_targets=max_t)
                                best_c = min(
                                    elig_chk,
                                    key=lambda c: (chao_tone_distance(ideal_c, tmap[c]), c),
                                )
                                tone_by_nuc[nid] = (best_c, tmap[best_c])
                elif config.enforce_checked_syllable_licensing and enforce_crowding:
                    if checked and is_chao_tone_token(chao):
                        lvls = parse_chao_tone(chao)
                        span = max(lvls) - min(lvls)
                        if len(lvls) > 2 or span > 1 or (max_t >= 2 and len(lvls) == 1):
                            if len(lvls) == 3 and abs(lvls[0] - lvls[1]) <= 1:
                                capped_lvls: tuple[int, ...] = (lvls[0], lvls[1])
                            else:
                                capped_lvls = (
                                    (lvls[0],) if max_t == 1 else (lvls[0], lvls[0])
                                )
                            tone_by_nuc[nid] = (cat, format_chao_tone(capped_lvls))

            # --- Pass 2: Minor Presyllable Neutrality & Affix Tone Policy ---
            if config.minor_presyllable_neutral and not equipollent:
                for syl_pos, syl in enumerate(dom_syls):
                    if not syl.nucleus_indices:
                        continue
                    if _is_reduced_minor_presyllable(
                        syl,
                        domain_len,
                        syl_pos,
                        bare_segments,
                        domain_has_explicit_stress=dom_has_stress,
                        minor_presyllable_neutral=True,
                    ):
                        tone_by_nuc.pop(syl.nucleus_indices[0], None)

            eff_affix_policy = (
                "toneless"
                if config.tone_domain == "word_culminative"
                else config.affix_tone_policy
            )
            for syl_pos, syl in enumerate(dom_syls):
                if not syl.nucleus_indices:
                    continue
                nid = syl.nucleus_indices[0]
                role = aff_map.get(nid)
                if role is None:
                    continue
                if _is_reduced_minor_presyllable(
                    syl,
                    domain_len,
                    syl_pos,
                    bare_segments,
                    domain_has_explicit_stress=dom_has_stress,
                    minor_presyllable_neutral=config.minor_presyllable_neutral,
                ):
                    tone_by_nuc.pop(nid, None)
                    continue
                if eff_affix_policy == "toneless":
                    tone_by_nuc.pop(nid, None)
                    continue

                # Locate adjacent toned root/stem syllable within the same domain.
                adj_chao: str | None = None
                if role == "prefix":
                    for j in range(syl_pos + 1, domain_len):
                        if not dom_syls[j].nucleus_indices:
                            continue
                        cand_nid = dom_syls[j].nucleus_indices[0]
                        if cand_nid not in aff_map and cand_nid in tone_by_nuc:
                            adj_chao = tone_by_nuc[cand_nid][1]
                            break
                elif role == "suffix":
                    for j in range(syl_pos - 1, -1, -1):
                        if not dom_syls[j].nucleus_indices:
                            continue
                        cand_nid = dom_syls[j].nucleus_indices[0]
                        if cand_nid not in aff_map and cand_nid in tone_by_nuc:
                            adj_chao = tone_by_nuc[cand_nid][1]
                            break
                else:
                    for offset in range(1, domain_len):
                        for j in (syl_pos - offset, syl_pos + offset):
                            if 0 <= j < domain_len and dom_syls[j].nucleus_indices:
                                cand_nid = dom_syls[j].nucleus_indices[0]
                                if cand_nid not in aff_map and cand_nid in tone_by_nuc:
                                    adj_chao = tone_by_nuc[cand_nid][1]
                                    break
                        if adj_chao is not None:
                            break
                if adj_chao is None:
                    continue

                aff_coda = [bare_segments[i] for i in syl.coda_indices]
                aff_checked = is_checked_syllable_tokens(aff_coda)
                if eff_affix_policy == "default_low":
                    if tmap and privative_simple and set(tmap) == {"H"}:
                        tone_by_nuc.pop(nid, None)
                        continue
                    tone_by_nuc[nid] = _lowest_level_category_and_chao(
                        tmap, checked_cats, max_t, is_checked=aff_checked
                    )
                else:
                    adj_tgts = chao_to_targets(adj_chao, max_targets=max_t)
                    edge_tgt: ToneLevel = adj_tgts[0] if role == "prefix" else adj_tgts[-1]
                    tgt_lvl: ToneLevel = (
                        edge_tgt
                        if eff_affix_policy == "stem_spread"
                        else ("L" if edge_tgt == "H" else "H")
                    )
                    desired_chao = _canonical_level_chao(tgt_lvl, max_targets=max_t)
                    if tmap:
                        snapped_aff = snap_tone_to_active_inventory(
                            desired_chao,
                            is_checked_syllable=aff_checked,
                            tone_realization_map=tmap,
                            tone_domain=config.tone_domain,
                            checked_tone_categories=config.checked_tone_categories,
                        )
                        if snapped_aff is None:
                            tone_by_nuc.pop(nid, None)
                        else:
                            tone_by_nuc[nid] = snapped_aff
                    else:
                        tone_by_nuc[nid] = (tgt_lvl, desired_chao)

            # --- Pass 3: Positional Contour-Crowding Simplification ---
            if enforce_crowding:
                for syl_pos, syl in enumerate(dom_syls):
                    if not syl.nucleus_indices:
                        continue
                    nid = syl.nucleus_indices[0]
                    entry = tone_by_nuc.get(nid)
                    if entry is None:
                        continue
                    cat, chao = entry
                    if not is_chao_tone_token(chao):
                        continue
                    local_cap = _local_max_targets_for_syllable(
                        syl,
                        domain_len,
                        syl_pos,
                        bare_segments,
                        domain_has_explicit_stress=dom_has_stress,
                    )
                    eff_cap = min(max_t, local_cap)
                    lvls = parse_chao_tone(chao)
                    coda_toks = [bare_segments[i] for i in syl.coda_indices]
                    syl_checked = is_checked_syllable_tokens(coda_toks)

                    if tmap:
                        needs_crowd_fix = (len(lvls) == 3 and eff_cap <= 2) or (
                            len(lvls) >= 2 and eff_cap == 1 and abs(lvls[0] - lvls[-1]) >= 2
                        )
                        if needs_crowd_fix:
                            elig_pool = (
                                [c for c in checked_cats if c in tmap and is_chao_tone_token(tmap[c])]
                                if (has_checked_partition and syl_checked)
                                else (
                                    [
                                        c
                                        for c in tmap
                                        if c not in checked_cats and is_chao_tone_token(tmap[c])
                                    ]
                                    if has_checked_partition
                                    else [c for c in tmap if is_chao_tone_token(tmap[c])]
                                )
                            )
                            ideal_lvls: tuple[int, ...] = (
                                lvls[:2]
                                if (len(lvls) == 3 and eff_cap == 2)
                                else ((lvls[0],) if max_t == 1 else (lvls[0], lvls[0]))
                            )
                            ideal_chao = format_chao_tone(ideal_lvls)
                            simpler_cands: list[tuple[float, str, str]] = []
                            for cand_cat in sorted(elig_pool):
                                cand_chao = tmap[cand_cat]
                                c_lvls = parse_chao_tone(cand_chao)
                                if eff_cap == 2 and len(c_lvls) > 2:
                                    continue
                                if eff_cap == 1 and (
                                    len(c_lvls) > 2 or (max(c_lvls) - min(c_lvls)) > 1
                                ):
                                    continue
                                simpler_cands.append(
                                    (chao_tone_distance(ideal_chao, cand_chao), cand_cat, cand_chao)
                                )
                            if simpler_cands:
                                simpler_cands.sort()
                                _, new_cat, new_chao = simpler_cands[0]
                                tone_by_nuc[nid] = (new_cat, new_chao)
                    else:
                        if len(lvls) == 3 and eff_cap <= 2:
                            new_lvls: tuple[int, ...] = lvls[:2]
                            if eff_cap == 1 and abs(new_lvls[0] - new_lvls[-1]) >= 2:
                                new_lvls = (
                                    (new_lvls[0],) if max_t == 1 else (new_lvls[0], new_lvls[0])
                                )
                            tone_by_nuc[nid] = (cat, format_chao_tone(new_lvls))
                        elif len(lvls) >= 2 and eff_cap == 1 and abs(lvls[0] - lvls[-1]) >= 2:
                            tone_by_nuc[nid] = (
                                cat,
                                _canonical_level_chao(lvls[0], max_targets=max_t),
                            )

            # --- Pass 4: WORD_CULMINATIVE <= 1 H, Meeussen's Rule & Directional Sandhi ---
            if config.enforce_ocp_and_sandhi:
                if config.tone_domain == "word_culminative":
                    h_syls = [
                        syl
                        for syl in dom_syls
                        if syl.nucleus_indices
                        and syl.nucleus_indices[0] in tone_by_nuc
                        and (
                            "H" in chao_to_targets(tone_by_nuc[syl.nucleus_indices[0]][1], max_targets=max_t)
                            or tone_by_nuc[syl.nucleus_indices[0]][0] == "H"
                        )
                    ]
                    if len(h_syls) > 1:
                        keeper = (
                            next((s for s in h_syls if s.stressed), h_syls[0])
                            if dom_has_stress
                            else h_syls[0]
                        )
                        keeper_nid = keeper.nucleus_indices[0]
                        for s in h_syls:
                            snid = s.nucleus_indices[0]
                            if snid != keeper_nid:
                                tone_by_nuc.pop(snid, None)

                sandhi = config.sandhi_regime
                if sandhi == "meeussen_left":
                    for i in range(domain_len - 1):
                        if not (dom_syls[i].nucleus_indices and dom_syls[i + 1].nucleus_indices):
                            continue
                        n_l = dom_syls[i].nucleus_indices[0]
                        n_r = dom_syls[i + 1].nucleus_indices[0]
                        e_l = tone_by_nuc.get(n_l)
                        e_r = tone_by_nuc.get(n_r)
                        if (
                            e_l is not None
                            and e_r is not None
                            and _is_high_for_meeussen(e_l[1])
                            and _is_high_for_meeussen(e_r[1])
                        ):
                            if privative_simple:
                                tone_by_nuc.pop(n_r, None)
                            else:
                                r_coda = [bare_segments[k] for k in dom_syls[i + 1].coda_indices]
                                r_chk = is_checked_syllable_tokens(r_coda)
                                tone_by_nuc[n_r] = _lowest_level_category_and_chao(
                                    tmap, checked_cats, max_t, is_checked=r_chk
                                )

                elif sandhi == "meeussen_right":
                    for i in range(domain_len - 2, -1, -1):
                        if not (dom_syls[i].nucleus_indices and dom_syls[i + 1].nucleus_indices):
                            continue
                        n_l = dom_syls[i].nucleus_indices[0]
                        n_r = dom_syls[i + 1].nucleus_indices[0]
                        e_l = tone_by_nuc.get(n_l)
                        e_r = tone_by_nuc.get(n_r)
                        if (
                            e_l is not None
                            and e_r is not None
                            and _is_high_for_meeussen(e_l[1])
                            and _is_high_for_meeussen(e_r[1])
                        ):
                            if privative_simple:
                                tone_by_nuc.pop(n_l, None)
                            else:
                                l_coda = [bare_segments[k] for k in dom_syls[i].coda_indices]
                                l_chk = is_checked_syllable_tokens(l_coda)
                                tone_by_nuc[n_l] = _lowest_level_category_and_chao(
                                    tmap, checked_cats, max_t, is_checked=l_chk
                                )

                elif sandhi == "right_dominant":
                    for i in range(domain_len - 2, -1, -1):
                        if not (dom_syls[i].nucleus_indices and dom_syls[i + 1].nucleus_indices):
                            continue
                        n_l = dom_syls[i].nucleus_indices[0]
                        n_r = dom_syls[i + 1].nucleus_indices[0]
                        e_l = tone_by_nuc.get(n_l)
                        e_r = tone_by_nuc.get(n_r)
                        if e_l is None or e_r is None:
                            continue
                        if e_l[1] == e_r[1] and is_chao_tone_token(e_l[1]):
                            lvls = parse_chao_tone(e_l[1])
                            if len(set(lvls)) >= 2:
                                eff_cap_l = (
                                    min(
                                        max_t,
                                        _local_max_targets_for_syllable(
                                            dom_syls[i],
                                            domain_len,
                                            i,
                                            bare_segments,
                                            domain_has_explicit_stress=dom_has_stress,
                                        ),
                                    )
                                    if enforce_crowding
                                    else max_t
                                )
                                l_coda = [bare_segments[k] for k in dom_syls[i].coda_indices]
                                checked_l = (
                                    config.enforce_checked_syllable_licensing
                                    and is_checked_syllable_tokens(l_coda)
                                )
                                new_cat, new_chao = _right_dominant_dissimilate(
                                    e_l[1],
                                    lvls,
                                    tmap,
                                    checked_cats,
                                    eff_cap_l,
                                    is_checked=checked_l,
                                    min_chao_digits=(1 if max_t == 1 else 2),
                                    current_category=e_l[0],
                                )
                                if new_cat != e_l[0] or new_chao != e_l[1]:
                                    tone_by_nuc[n_l] = (new_cat, new_chao)

                elif sandhi == "left_dominant" and domain_len >= 2:
                    head_idx: int | None = None
                    first_toned_idx: int | None = None
                    for cand_idx in range(domain_len):
                        if not dom_syls[cand_idx].nucleus_indices:
                            continue
                        n_cand = dom_syls[cand_idx].nucleus_indices[0]
                        if n_cand in tone_by_nuc:
                            if first_toned_idx is None:
                                first_toned_idx = cand_idx
                            if n_cand not in aff_map:
                                head_idx = cand_idx
                                break
                    if head_idx is None:
                        head_idx = first_toned_idx
                    if head_idx is not None and head_idx + 1 < domain_len:
                        head_chao = tone_by_nuc[dom_syls[head_idx].nucleus_indices[0]][1]
                        lvls_head = parse_chao_tone(head_chao)
                        if dom_syls[head_idx + 1].nucleus_indices:
                            n_next = dom_syls[head_idx + 1].nucleus_indices[0]
                            if n_next in tone_by_nuc:
                                ideal_ext = _canonical_level_chao(lvls_head[-1], max_targets=max_t)
                                next_coda = [
                                    bare_segments[k] for k in dom_syls[head_idx + 1].coda_indices
                                ]
                                next_chk = is_checked_syllable_tokens(next_coda)
                                if tmap:
                                    elig_next = (
                                        [
                                            c
                                            for c in checked_cats
                                            if c in tmap and is_chao_tone_token(tmap[c])
                                        ]
                                        if (has_checked_partition and next_chk)
                                        else (
                                            [
                                                c
                                                for c in tmap
                                                if c not in checked_cats
                                                and is_chao_tone_token(tmap[c])
                                            ]
                                            if has_checked_partition
                                            else [c for c in tmap if is_chao_tone_token(tmap[c])]
                                        )
                                    )
                                    level_next = [
                                        c
                                        for c in elig_next
                                        if len(set(parse_chao_tone(tmap[c]))) == 1
                                    ]
                                    search_pool = level_next if level_next else elig_next
                                    if search_pool:
                                        best_next = min(
                                            search_pool,
                                            key=lambda c: (chao_tone_distance(ideal_ext, tmap[c]), c),
                                        )
                                        tone_by_nuc[n_next] = (best_next, tmap[best_next])
                                else:
                                    tone_by_nuc[n_next] = (tone_by_nuc[n_next][0], ideal_ext)
                        for i in range(head_idx + 2, domain_len):
                            if not dom_syls[i].nucleus_indices:
                                continue
                            n_i = dom_syls[i].nucleus_indices[0]
                            if n_i in tone_by_nuc:
                                i_coda = [bare_segments[k] for k in dom_syls[i].coda_indices]
                                i_chk = is_checked_syllable_tokens(i_coda)
                                if tmap:
                                    tone_by_nuc[n_i] = _lowest_level_category_and_chao(
                                        tmap, checked_cats, max_t, is_checked=i_chk
                                    )
                                else:
                                    tone_by_nuc[n_i] = (
                                        tone_by_nuc[n_i][0],
                                        _canonical_level_chao("L", max_targets=max_t),
                                    )

            dom_after = tuple(tone_by_nuc.get(nid) for nid in dom_nucs)
            if dom_after == dom_before:
                break

    return tone_by_nuc


def serialize_bare_with_docked_tones(
    bare_segments: Sequence[str],
    docked_chao_by_nuc: Mapping[int, str],
    *,
    syllable_grammar: SyllableGrammar | None = None,
    fused_morph_breaks_after: frozenset[int] = frozenset(),
) -> tuple[str, ...]:
    """Serialize bare segments with nucleus-docked Chao tones placed post-coda (exact SynthPhylo port).

    Never crosses a ``-`` or ``+`` morphological boundary or a preserved fused-morph
    tone boundary when placing a syllable's tone.
    """
    if not bare_segments:
        return ()
    if not docked_chao_by_nuc:
        return tuple(bare_segments)

    gram = syllable_grammar if syllable_grammar is not None else DEFAULT_SYLLABLE_GRAMMAR
    prosody = analyze_prosodic_word(bare_segments, syllable_grammar=gram)

    tones_after_idx: dict[int, list[str]] = {}
    emitted_nucs: set[int] = set()

    for syl in prosody.syllables:
        if not syl.nucleus_indices:
            continue
        nuc_idx = syl.nucleus_indices[0]
        chao = docked_chao_by_nuc.get(nuc_idx)
        if chao is None:
            continue
        # Place tone after the rightmost tautomorphemic index of this syllable
        # (never crossing '-', '+', or a preserved fused-morph break).
        bounded = [
            pos
            for pos in syl.all_indices
            if pos >= nuc_idx
            and all(
                bare_segments[k] not in MORPHOLOGICAL_BOUNDARY_TOKENS
                for k in range(nuc_idx, pos + 1)
            )
            and all(k not in fused_morph_breaks_after for k in range(nuc_idx, pos))
        ]
        emit_idx = max(bounded) if bounded else nuc_idx
        tones_after_idx.setdefault(emit_idx, []).append(chao)
        emitted_nucs.add(nuc_idx)

    # Defensive fallback for any docked nucleus not emitted above.
    for nuc_idx, chao in sorted(docked_chao_by_nuc.items()):
        if nuc_idx not in emitted_nucs and 0 <= nuc_idx < len(bare_segments):
            tones_after_idx.setdefault(nuc_idx, []).append(chao)

    out: list[str] = []
    for idx, tok in enumerate(bare_segments):
        out.append(tok)
        for chao in tones_after_idx.get(idx, ()):
            out.append(chao)
    return tuple(out)


def build_anchored_match_locations(
    orig_segments: Sequence[str],
    out_segments: Sequence[str],
    unchanged_orig_to_out: Sequence[tuple[int, int]],
) -> tuple[MatchLocation, ...]:
    """Construct strictly monotonic non-overlapping ``MatchLocation``s mapping ``orig`` -> ``out``.

    Anchors on unchanged segmental ``(orig_idx, out_idx)`` pairs so ``FormAnalysis``
    remapping stays 100% lossless across tonal resyllabification and redocking, while
    trimming identical unchanged tones adjacent to edits.
    """
    anchors = [(-1, -1), *sorted(unchanged_orig_to_out), (len(orig_segments), len(out_segments))]
    locs: list[MatchLocation] = []
    for k in range(len(anchors) - 1):
        in_lo = anchors[k][0] + 1
        in_hi = anchors[k + 1][0]
        out_lo = anchors[k][1] + 1
        out_hi = anchors[k + 1][1]
        if in_lo > in_hi or out_lo > out_hi:
            continue
        # Trim matching prefix/suffix within the gap (e.g. unchanged tone tokens).
        while in_lo < in_hi and out_lo < out_hi and orig_segments[in_lo] == out_segments[out_lo]:
            in_lo += 1
            out_lo += 1
        while (
            in_hi > in_lo
            and out_hi > out_lo
            and orig_segments[in_hi - 1] == out_segments[out_hi - 1]
        ):
            in_hi -= 1
            out_hi -= 1
        if in_lo == in_hi and out_lo == out_hi:
            continue
        anchor_side: Literal["left_piece", "right_piece"] = (
            "left_piece" if in_lo > 0 else "right_piece"
        )
        locs.append(
            MatchLocation(
                start_token=in_lo,
                end_token=in_hi,
                replacement_length=out_hi - out_lo,
                insertion_anchor=anchor_side,
            )
        )
    return tuple(locs)


__all__ = [
    "ToneConstraintConfig",
    "ToneLevel",
    "build_anchored_match_locations",
    "chao_to_targets",
    "chao_tone_distance",
    "dock_tones_on_new_nuclei",
    "extract_nucleus_docked_tones",
    "format_chao_tone",
    "identify_affix_token_roles",
    "infer_tone_category",
    "is_chao_tone_token",
    "is_checked_syllable_tokens",
    "is_equipollent_syllable_tone_system",
    "is_implosive_token",
    "is_true_privative_zero_tone_system",
    "merge_coalesced_tones",
    "normalize_tone_targets",
    "parse_chao_tone",
    "realize_tone_autosegment",
    "reconcile_and_constrain_tones",
    "resolve_floating_tones_for_bare_deletion",
    "resolve_redocked_tone_category",
    "serialize_bare_with_docked_tones",
    "snap_tone_to_active_inventory",
]
