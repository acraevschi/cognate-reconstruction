"""12-feature log-linear directional sound-change naturalness prior and rule specificity weights.

Implements:
- ``log_naturalness_prior(src, dst, ...)``: 12-feature log-linear prior
  ``log P_nat(a -> b | env)`` encoding typologically grounded asymmetries
  (intervocalic lenition/voicing, palatalization, coda devoicing &
  debuccalization, nasal assimilation, deletion vs. epenthesis, fortition
  penalties, and 28-feature economy).
- ``rule_specificity_weight(...)``: anti-homoplasy specificity weight ``W(r)``
  in bits for ``test_clade_consistency`` and ``diagnose_root_asymmetries``.
- ``directional_change_cost(...)``: non-negative Sankoff step cost derived from
  ``-log_naturalness_prior``.
- ``candidate_naturalness_score(...)``: tie-breaking score powering
  ``TIE_BREAK_POLICY = "feature-naturalness-v1"``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from cognate_reconstruction.phonology.features import (
    feature_distance,
    is_consonant_segment,
    is_vowel_segment,
    parse_bipa_segment,
)

# 12 canonical log-linear directional features.
NATURALNESS_FEATURE_NAMES: tuple[str, ...] = (
    "identity_retention",
    "feature_economy",
    "intervocalic_voicing_lenition",
    "palatalization_before_front_high",
    "coda_final_devoicing",
    "coda_debuccalization_glottalization",
    "nasal_place_assimilation",
    "spirantization_lenition",
    "unnatural_fortition_reverse_lenition",
    "deletion_vs_epenthesis_asymmetry",
    "vowel_reduction_or_harmony",
    "place_merger_retraction_fronting",
)
assert len(NATURALNESS_FEATURE_NAMES) == 12

_FEATURE_LOG_WEIGHTS: Mapping[str, float] = {
    "identity_retention": 0.0,
    "feature_economy": -2.4,
    "intervocalic_voicing_lenition": 0.95,
    "palatalization_before_front_high": 0.90,
    "coda_final_devoicing": 0.85,
    "coda_debuccalization_glottalization": 0.75,
    "nasal_place_assimilation": 0.70,
    "spirantization_lenition": 0.55,
    "unnatural_fortition_reverse_lenition": -1.35,
    "deletion_vs_epenthesis_asymmetry": 0.75,
    "vowel_reduction_or_harmony": 0.45,
    "place_merger_retraction_fronting": 0.50,
}

_GLOTTALS = frozenset({"ʔ", "h", "ɦ"})
_HIGH_FRONT_VOWELS = frozenset({"i", "iː", "ɪ", "y", "yː", "e", "eː", "j"})


def _is_intervocalic(left: str | None, right: str | None) -> bool:
    return bool(left and right and is_vowel_segment(left) and is_vowel_segment(right))


def _is_coda_like(
    right: str | None,
    word_final: bool,
    syllable_pos: str | None,
) -> bool:
    if syllable_pos == "coda" or word_final:
        return True
    return bool(right and is_consonant_segment(right))


def extract_naturalness_features(
    src: str | None,
    dst: str | None,
    *,
    left: str | None = None,
    right: str | None = None,
    word_initial: bool = False,
    word_final: bool = False,
    syllable_pos: str | None = None,
) -> dict[str, float]:
    """Compute the 12 directional naturalness feature values for ``src -> dst | env``."""
    del word_initial
    feats: dict[str, float] = {name: 0.0 for name in NATURALNESS_FEATURE_NAMES}
    if src == dst:
        feats["identity_retention"] = 1.0
        return feats

    # Deletion vs. epenthesis asymmetry.
    if src is not None and dst is None:
        feats["feature_economy"] = 0.65
        coda_or_final = _is_coda_like(right, word_final, syllable_pos)
        if coda_or_final or src in _GLOTTALS or is_vowel_segment(src):
            feats["deletion_vs_epenthesis_asymmetry"] = 1.0
        else:
            feats["deletion_vs_epenthesis_asymmetry"] = 0.2
        return feats

    if src is None and dst is not None:
        # Unconditioned insertion is much rarer than deletion.
        feats["feature_economy"] = 1.0
        if dst in {"ə", "i", "u", "ʔ", "j", "w"} and (left is not None or right is not None):
            feats["deletion_vs_epenthesis_asymmetry"] = -0.8
        else:
            feats["deletion_vs_epenthesis_asymmetry"] = -2.0
        return feats

    assert src is not None and dst is not None
    ps = parse_bipa_segment(src)
    pd = parse_bipa_segment(dst)
    dist = feature_distance(src, dst)
    feats["feature_economy"] = dist

    fs = ps.features
    fd = pd.features
    intervocalic = _is_intervocalic(left, right)
    coda_like = _is_coda_like(right, word_final, syllable_pos)

    # Intervocalic voicing & lenition.
    if intervocalic and fs["syllabic"] == "-" and fd["syllabic"] == "-":
        if fs["voice"] == "-" and fd["voice"] == "+":
            feats["intervocalic_voicing_lenition"] = 1.0
        elif fs["continuant"] == "-" and fd["continuant"] == "+":
            feats["intervocalic_voicing_lenition"] = 0.9
        elif fs["voice"] == "+" and fd["voice"] == "-":
            feats["unnatural_fortition_reverse_lenition"] = 1.0

    # Palatalization before front/high vowel or glide.
    before_front = bool(right and (right in _HIGH_FRONT_VOWELS or (is_vowel_segment(right) and parse_bipa_segment(right).features["front"] == "+")))
    if (
        fs["syllabic"] == "-"
        and fs["dorsal"] == "+"
        and fs["back"] == "+"
        and (fd["coronal"] == "+" or (fd["dorsal"] == "+" and fd["front"] == "+"))
        and (fd["continuant"] == "+" or fd["delayed_release"] == "+")
    ):
        if before_front:
            feats["palatalization_before_front_high"] = 1.0
        elif right is None:
            feats["palatalization_before_front_high"] = 0.2
    elif (
        fs["syllabic"] == "-"
        and (fs["coronal"] == "+" and fs["anterior"] == "+")
        and (fd["coronal"] == "+" and fd["anterior"] == "-")
        and before_front
    ):
        feats["palatalization_before_front_high"] = 0.85
    # Reverse depalatalization penalty.
    if (
        (fs["coronal"] == "+" and fs["anterior"] == "-" and fs["strident"] == "+")
        and (fd["dorsal"] == "+" and fd["back"] == "+" and fd["continuant"] == "-")
    ):
        feats["unnatural_fortition_reverse_lenition"] = 1.0

    # Coda / word-final devoicing.
    if fs["syllabic"] == "-" and fs["sonorant"] == "-" and fs["voice"] == "+" and fd["voice"] == "-":
        if coda_like:
            feats["coda_final_devoicing"] = 1.0
        else:
            feats["coda_final_devoicing"] = 0.0
    elif coda_like and fs["syllabic"] == "-" and fs["sonorant"] == "-" and fs["voice"] == "-" and fd["voice"] == "+":
        feats["unnatural_fortition_reverse_lenition"] = max(feats["unnatural_fortition_reverse_lenition"], 0.9)

    # Coda debuccalization / glottalization (p,t,k -> ʔ/h; s -> h).
    if dst in _GLOTTALS and src not in _GLOTTALS and fs["syllabic"] == "-":
        feats["coda_debuccalization_glottalization"] = 1.0 if coda_like or fs["continuant"] == "+" else 0.55
    elif src in _GLOTTALS and dst not in _GLOTTALS and fd["syllabic"] == "-":
        feats["unnatural_fortition_reverse_lenition"] = max(feats["unnatural_fortition_reverse_lenition"], 1.0)

    # Nasal place assimilation before following consonant.
    if fs["nasal"] == "+" and fd["nasal"] == "+" and right and is_consonant_segment(right):
        pr = parse_bipa_segment(right).features
        place_matches = (
            (fd["labial"] == "+" and pr["labial"] == "+")
            or (fd["coronal"] == "+" and pr["coronal"] == "+")
            or (fd["dorsal"] == "+" and pr["dorsal"] == "+")
        )
        if place_matches:
            feats["nasal_place_assimilation"] = 1.0

    # General spirantization / lenition vs. fortition.
    if fs["syllabic"] == "-" and fd["syllabic"] == "-" and fs["sonorant"] == "-" and fd["sonorant"] == "-":
        if fs["continuant"] == "-" and fd["continuant"] == "+":
            feats["spirantization_lenition"] = 1.0
        elif fs["continuant"] == "+" and fd["continuant"] == "-":
            feats["unnatural_fortition_reverse_lenition"] = max(feats["unnatural_fortition_reverse_lenition"], 0.75)

    # Vowel reduction / harmony / raising-lowering.
    if fs["syllabic"] == "+" and fd["syllabic"] == "+":
        if dst == "ə":
            feats["vowel_reduction_or_harmony"] = 0.8
        elif fs["long"] == "+" and fd["long"] == "-":
            feats["vowel_reduction_or_harmony"] = 0.2
        elif left and is_vowel_segment(left):
            fl = parse_bipa_segment(left).features
            if (fl["back"] == fd["back"] and fs["back"] != fd["back"]) or (
                fl["round"] == fd["round"] and fs["round"] != fd["round"]
            ):
                feats["vowel_reduction_or_harmony"] = 1.0

    # Place fronting / retraction / uvular-to-velar merger (q > k, q > χ).
    if fs["radical"] == "+" and fs["dorsal"] == "+" and fd["dorsal"] == "+" and fd["radical"] == "-":
        feats["place_merger_retraction_fronting"] = 1.0
    elif fs["dorsal"] == "+" and fs["radical"] == "-" and fd["radical"] == "+" and fd["dorsal"] == "+":
        feats["unnatural_fortition_reverse_lenition"] = max(feats["unnatural_fortition_reverse_lenition"], 0.85)

    return feats


def log_naturalness_prior(
    src: str | None,
    dst: str | None,
    *,
    left: str | None = None,
    right: str | None = None,
    word_initial: bool = False,
    word_final: bool = False,
    syllable_pos: str | None = None,
) -> float:
    """Return log-linear directional naturalness prior ``log P_nat(src -> dst | env) <= 0.0``."""
    if src == dst:
        return 0.0
    feats = extract_naturalness_features(
        src,
        dst,
        left=left,
        right=right,
        word_initial=word_initial,
        word_final=word_final,
        syllable_pos=syllable_pos,
    )
    raw = sum(_FEATURE_LOG_WEIGHTS[name] * feats[name] for name in NATURALNESS_FEATURE_NAMES)
    # Any non-identity change incurs a baseline change penalty so retention is strictly >= change.
    return min(-0.05, raw - 0.65)


def directional_change_cost(
    src: str | None,
    dst: str | None,
    *,
    left: str | None = None,
    right: str | None = None,
    word_initial: bool = False,
    word_final: bool = False,
    syllable_pos: str | None = None,
) -> float:
    """Non-negative directional Sankoff cost derived from ``-log_naturalness_prior``."""
    if src == dst:
        return 0.0
    return max(0.05, -log_naturalness_prior(
        src,
        dst,
        left=left,
        right=right,
        word_initial=word_initial,
        word_final=word_final,
        syllable_pos=syllable_pos,
    ))


_PALATAL_ENV_RE = re.compile(r"_\s*(\{[^}]*[ijye][^}]*\}|[ijye]|\$FRONT_VOWEL|\$HIGH_VOWEL)")
_FINAL_ENV_RE = re.compile(r"(_\s*#|@coda)")
_INTERVOCALIC_ENV_RE = re.compile(r"(V|\$VOWEL)\s*_\s*(V|\$VOWEL)")


def rule_specificity_weight(
    *,
    operation: str = "substitute",
    dsl: str = "",
    src: str | None = None,
    dst: str | None = None,
    is_merger: bool = False,
    multi_context: bool = False,
    conditioned_env: str | None = None,
) -> float:
    """Return anti-homoplasy rule specificity weight ``W(r)`` in bits.

    Higher ``W(r)`` = less likely to arise independently by parallel drift
    (stronger subgrouping synapomorphy):
    - Conditioned palatalization / final apocope / final devoicing: ``2.4 - 2.8`` bits
    - Intervocalic lenition: ``3.0`` bits
    - Unconditioned or multi-context shift: ``5.5 - 6.5`` bits
    - Irreversible 2-to-1 merger / chain shift / tonogenesis / metathesis: ``7.5 - 8.5`` bits
    """
    env_text = conditioned_env if conditioned_env is not None else (
        dsl.split("/", 1)[1].strip() if "/" in dsl else ""
    )
    if is_merger:
        return 8.2

    op_lower = operation.lower()
    if op_lower in {"tonogenesis_coda", "registrogenesis_onset"}:
        return 7.4
    if op_lower in {"metathesis", "compensatory_lengthening", "coalesce", "split"}:
        return 6.8
    if op_lower == "vowel_harmony":
        return 5.8

    if _PALATAL_ENV_RE.search(env_text):
        return 2.4
    if _FINAL_ENV_RE.search(env_text):
        is_del = (
            op_lower == "delete"
            or "Ø" in dsl
            or "∅" in dsl
            or (src is not None and dst is None)
        )
        if is_del:
            return 2.5
        return 2.6
    if _INTERVOCALIC_ENV_RE.search(env_text):
        return 3.0

    unconditioned = env_text in {"", "_"}
    if unconditioned or multi_context:
        base = 6.2 if multi_context else 5.8
        if src is not None and dst is not None:
            # Less natural unconditioned changes are even stronger synapomorphies.
            nat = log_naturalness_prior(src, dst)
            base += min(1.5, max(0.0, (-nat - 1.2) * 0.5))
        return round(base, 3)

    return 4.5


def candidate_naturalness_score(
    candidate_segments: Sequence[str],
    daughter_forms: Sequence[Sequence[str]],
) -> float:
    """Score a candidate proto-form by mean directional naturalness to daughter reflexes.

    Higher (closer to 0.0) is more natural. Used by ``TIE_BREAK_POLICY =
    "feature-naturalness-v1"`` to break equal-mass beam ties linguistically
    instead of arbitrarily by Unicode code point.
    """
    if not candidate_segments or not daughter_forms:
        return 0.0
    total = 0.0
    count = 0
    cand = [t for t in candidate_segments if t not in {"+", "-"}]
    if not cand:
        return -10.0
    for form in daughter_forms:
        obs = [t for t in form if t not in {"+", "-"}]
        if not obs:
            continue
        max_len = max(len(cand), len(obs))
        form_log_p = 0.0
        for idx in range(max_len):
            s = cand[idx] if idx < len(cand) else None
            d = obs[idx] if idx < len(obs) else None
            left = cand[idx - 1] if idx > 0 and idx - 1 < len(cand) else None
            right = cand[idx + 1] if idx + 1 < len(cand) else None
            form_log_p += log_naturalness_prior(
                s,
                d,
                left=left,
                right=right,
                word_initial=(idx == 0),
                word_final=(idx == len(cand) - 1),
            )
        total += form_log_p / float(max_len)
        count += 1
    return total / float(count) if count else 0.0


__all__ = [
    "NATURALNESS_FEATURE_NAMES",
    "candidate_naturalness_score",
    "directional_change_cost",
    "extract_naturalness_features",
    "log_naturalness_prior",
    "rule_specificity_weight",
]
