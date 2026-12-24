"""Focused unit tests for positional braced ``set_map`` replacements and fail-loud
DSL syntax guards in ``ForwardRuleEngine``.
"""

from __future__ import annotations

import pytest

from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    _parse_replacement_atom,
)
from cognate_reconstruction.schemas.evidence import EvidencePiece, FormAnalysis
from cognate_reconstruction.schemas.forward import ForwardRuleOperation, ProsodicTier
from cognate_reconstruction.schemas.rules import ApplicationStatus


def test_bijective_braced_set_map_preserves_positional_alignment() -> None:
    """``{eː, oː} > {ɛː, ɔː}`` maps strictly positionally (never alphabetically reordered)."""
    assert len(ForwardRuleOperation) == 10
    engine = ForwardRuleEngine()

    rule = engine.parse("{eː, oː} > {ɛː, ɔː}", rule_id="LOWER_MID")
    assert rule.operation == ForwardRuleOperation.SUBSTITUTE
    assert len(rule.targets) == 1
    assert rule.targets[0].kind == "disjunction"
    assert rule.targets[0].literals == ("eː", "oː")
    assert len(rule.replacements) == 1
    assert rule.replacements[0].kind == "set_map"
    assert rule.replacements[0].set_map == (("eː", "ɛː"), ("oː", "ɔː"))

    step = engine.apply_rule(rule, ("p", "eː", "t", "oː", "k", "a"))
    assert step.applied is True
    assert step.status == ApplicationStatus.APPLIED
    assert step.output_segments == ("p", "ɛː", "t", "ɔː", "k", "a")
    assert [(loc.start_token, loc.end_token, loc.replacement_length) for loc in step.locations] == [
        (1, 2, 1),
        (3, 4, 1),
    ]

    # Reversed LHS order proves positional (NOT sorted/alphabetical) alignment!
    swapped = engine.parse("{oː, eː} > {ɛː, ɔː}", rule_id="SWAP_ORDER")
    assert swapped.replacements[0].set_map == (("oː", "ɛː"), ("eː", "ɔː"))
    swapped_step = engine.apply_rule(swapped, ("p", "eː", "t", "oː"))
    assert swapped_step.output_segments == ("p", "ɔː", "t", "ɛː")

    # Lossless FormAnalysis index remapping + `-` transparency + `+` compound blocking.
    env_rule = engine.parse("{eː, oː} > {ɛː, ɔː} / p _", rule_id="POST_P")
    analysis = FormAnalysis(
        pieces=(
            EvidencePiece(unit_id="cog:stem", cognate_set_id="stem", kind="cognate", segment_indices=(0, 1, 2)),
            EvidencePiece(unit_id="cog:comp", cognate_set_id="comp", kind="cognate", segment_indices=(3, 4, 5)),
        ),
        claim="source",
    )
    step_boundary = engine.apply_rule(
        env_rule, ("p", "-", "oː", "+", "p", "eː"), analysis=analysis
    )
    assert step_boundary.output_segments == ("p", "-", "ɔː", "+", "p", "ɛː")
    assert step_boundary.remapped_analysis is not None
    step_boundary.remapped_analysis.validate_segments(6)

    # Blocked across `+` compound boundary when trigger `p` is on left of `+`.
    blocked = engine.apply_rule(env_rule, ("p", "+", "oː"))
    assert blocked.applied is False
    assert blocked.output_segments == ("p", "+", "oː")


def test_non_bijective_merging_braced_set_map_keeps_duplicate_rhs_targets() -> None:
    """Many-to-fewer neutralization ``{b, p, pʰ, ʈ} > {d, t, tʰ, t}`` preserves repeated RHS ``t``."""
    engine = ForwardRuleEngine()

    rule = engine.parse("{b, p, pʰ, ʈ} > {d, t, tʰ, t}", rule_id="NEUT_COR")
    assert rule.operation == ForwardRuleOperation.SUBSTITUTE
    assert rule.replacements[0].kind == "set_map"
    assert rule.replacements[0].set_map == (
        ("b", "d"),
        ("p", "t"),
        ("pʰ", "tʰ"),
        ("ʈ", "t"),
    )

    step = engine.apply_rule(rule, ("b", "a", "p", "a", "pʰ", "a", "ʈ", "a"))
    assert step.applied is True
    assert step.status == ApplicationStatus.APPLIED
    assert step.output_segments == ("d", "a", "t", "a", "tʰ", "a", "t", "a")

    # Identity pair inside a set_map does not produce a vacuous edit location.
    partial_id = engine.parse("{p, t, k} > {f, t, x}", rule_id="PARTIAL_ID")
    step_id = engine.apply_rule(partial_id, ("p", "a", "t", "a", "k", "a"))
    assert step_id.output_segments == ("f", "a", "t", "a", "x", "a")
    assert [(loc.start_token, loc.end_token) for loc in step_id.locations] == [(0, 1), (4, 5)]
    vacuous = engine.apply_rule(partial_id, ("t", "a", "t"))
    assert vacuous.applied is False
    assert vacuous.status == ApplicationStatus.CONTEXT_MISMATCH

    # Positional set_map also works on intervocalic context, VOWEL_HARMONY, and REGISTROGENESIS_ONSET.
    voicing = engine.parse("{p, t, k} > {b, d, g} / $VOWEL _ $VOWEL", rule_id="IV_VOIC")
    assert engine.apply_rule(voicing, ("p", "a", "p", "a", "t", "u", "k")).output_segments == (
        "p", "a", "b", "a", "d", "u", "k"
    )

    vh = engine.parse(
        "{a, o, u} > {æ, ø, y} / {i, e, æ, ø, y} _ [tier=vowel]",
        rule_id="VH_SETMAP",
    )
    assert vh.operation == ForwardRuleOperation.VOWEL_HARMONY
    assert vh.tier == ProsodicTier.VOWEL
    assert engine.apply_rule(vh, ("k", "i", "t", "a", "p", "ˈu")).output_segments == (
        "k", "i", "t", "æ", "p", "ˈy"
    )

    reg = engine.parse(
        "@onset:{b, d, g} > {p, t, k} & REGISTER:=L",
        rule_id="RG_SETMAP",
    )
    assert reg.operation == ForwardRuleOperation.REGISTROGENESIS_ONSET
    assert engine.apply_rule(reg, ("d", "a", "t")).output_segments == ("t", "a", "t", "L")


def test_braced_set_map_stress_preservation_and_prosodic_anchors() -> None:
    """``{eː, oː} > {ɛː, ɔː} / @stressed`` preserves stress transparently and respects anchors."""
    engine = ForwardRuleEngine()

    # Standalone `/ @stressed` anchor (no explicit `_`) as well as `/ _ @stressed`.
    r_stressed = engine.parse("{eː, oː} > {ɛː, ɔː} / @stressed", rule_id="STRESSED_LOWER")
    assert r_stressed.operation == ForwardRuleOperation.SUBSTITUTE
    assert r_stressed.environment_prosodic_anchor == "stressed"
    step = engine.apply_rule(r_stressed, ("p", "ˈoː", "t", "eː"))
    assert step.applied is True
    assert step.output_segments == ("p", "ˈɔː", "t", "eː")

    r_stressed_focus = engine.parse("{eː, oː} > {ɛː, ɔː} / _ @stressed", rule_id="STRESSED_LOWER_2")
    assert engine.apply_rule(r_stressed_focus, ("p", "ˈoː", "t", "eː")).output_segments == (
        "p", "ˈɔː", "t", "eː"
    )

    # Opposite polarity `/ @unstressed` only lowers the unstressed `eː`.
    r_unstressed = engine.parse("{eː, oː} > {ɛː, ɔː} / @unstressed", rule_id="UNSTRESSED_LOWER")
    assert engine.apply_rule(r_unstressed, ("p", "ˈoː", "t", "eː")).output_segments == (
        "p", "ˈoː", "t", "ɛː"
    )

    # Secondary stress `ˌ` and primary stress `ˈ` both preserved transparently.
    r_uncond = engine.parse("{eː, oː} > {ɛː, ɔː}", rule_id="UNCOND_LOWER")
    assert engine.apply_rule(r_uncond, ("p", "ˌoː", "t", "ˈeː")).output_segments == (
        "p", "ˌɔː", "t", "ˈɛː"
    )

    # Explicit stress marks on LHS allow intentional destressing without re-adding ˈ.
    r_destress = engine.parse("{ˈeː, ˈoː} > {ɛː, ɔː}", rule_id="DESTRESS_MAP")
    assert engine.apply_rule(r_destress, ("p", "ˈoː", "t", "eː")).output_segments == (
        "p", "ɔː", "t", "eː"
    )

    # Consonant onset stress preserved under consonant set_map.
    r_cons = engine.parse("{b, p, pʰ, ʈ} > {d, t, tʰ, t}", rule_id="CONS_STRESS")
    assert engine.apply_rule(r_cons, ("ˈp", "a", "ʈ", "a")).output_segments == (
        "ˈt", "a", "t", "a"
    )

    # Standalone `/ @coda` anchor without explicit `_`.
    r_coda = engine.parse("{b, d, g} > {p, t, k} / @coda", rule_id="CODA_DEVOICE")
    assert engine.apply_rule(r_coda, ("b", "a", "d")).output_segments == ("b", "a", "t")


@pytest.mark.parametrize(
    "bad_dsl",
    [
        # Length mismatches
        "{a, e, i} > {o, u}",
        "{a, e} > {o, u, i}",
        # Duplicate LHS items
        "{a, a} > {e, o}",
        "{a, a} > e",
        # NFC-equivalent duplicates on LHS (e + combining acute vs precomposed é)
        "{e\u0301, \u00e9} > {i, o}",
        # Braced RHS when LHS is NOT an explicit braced list
        "a > {e, o}",
        "a > {e}",
        "$VOICELESS_STOP > {b, d, g}",
        "V > {a, e}",
        "[+voice] > {p, t}",
        "Ø > {a, e} / # _",
        # Multi-slot / length-changing ops with braced RHS
        "{a, e} i > {o, u}",
        "{eː, oː} > {i, u} {e, o}",
        # Empty or malformed braced lists / gap inside set_map
        "{} > {}",
        "{a, e} > {}",
        "{a, , e} > {o, u}",
        "{a, e} > {o, , u}",
        "{a, e} > {o, }",
        "{a, e} > {o, Ø}",
        # Fail-loud syntax guard: unparsed `{`, `}`, `,`, `$` in literal replacement tokens
        "a > $VOWEL",
        "$VOICED_OBSTRUENT > $VOICELESS_OBSTRUENT / # _",
        "a > {b",
        "a > b}",
        "a > b{c}",
        "a > {b}c",
        "a > b,c",
        "a > b, c",
        "a > p$q",
        "{a, e} > {{o}, u}",
        "{a, e} > {$VOWEL, u}",
        "{a, e} > {o}{u}",
    ],
)
def test_braced_set_map_and_syntax_guard_error_cases(bad_dsl: str) -> None:
    """Malformed braced lists, length mismatches, duplicate LHS, and unparsed syntax chars raise ``ValueError``."""
    engine = ForwardRuleEngine()
    with pytest.raises(ValueError):
        engine.parse(bad_dsl)


def test_direct_parse_replacement_atom_rejects_unpaired_braces_and_syntax_chars() -> None:
    """Direct ``_parse_replacement_atom`` calls fail loudly without silently returning literal ``'{d, t}'``."""
    for bad_atom in ("{d, t}", "{d, t, tʰ, t}", "$VOWEL", "a,b", "a{b", "a}b"):
        with pytest.raises(ValueError):
            _parse_replacement_atom(bad_atom)


def test_existing_single_literal_feature_delta_and_multitoken_rules_unaffected() -> None:
    """Regression check: non-braced RHS rules remain 100% backward-compatible."""
    engine = ForwardRuleEngine()

    # Many-to-one braced LHS -> single literal RHS
    assert engine.apply_rule(engine.parse("{a, o} > e"), ("p", "ˈa", "t", "o")).output_segments == (
        "p", "ˈe", "t", "e"
    )
    # $CLASS -> [+feature] delta
    assert engine.apply_rule(
        engine.parse("$VOICELESS_STOP > [+voice] / $VOWEL _ $VOWEL"),
        ("a", "p", "a", "t", "a"),
    ).output_segments == ("a", "b", "a", "d", "a")
    # Multi-token SPLIT, COALESCE, COMPENSATORY_LENGTHENING, METATHESIS
    assert engine.apply_rule(engine.parse("eː > i e"), ("p", "ˈeː", "t")).output_segments == (
        "p", "ˈi", "e", "t"
    )
    assert engine.apply_rule(engine.parse("a i > e"), ("p", "a", "i", "t")).output_segments == (
        "p", "e", "t"
    )
    assert engine.apply_rule(
        engine.parse("$VOWEL $STOP > \\1[+long] Ø / _ @coda"),
        ("k", "a", "t", "p", "a"),
    ).output_segments == ("k", "aː", "p", "a")
    assert engine.apply_rule(
        engine.parse("$LIQUID $VOWEL > \\2 \\1 / _ @coda"),
        ("k", "r", "a", "t"),
    ).output_segments == ("k", "a", "r", "t")
