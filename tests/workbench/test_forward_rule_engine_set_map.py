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

    # Blocked across `+` compound boundary when trigger `p` is on left of `+`
    # between syllabically minimal compound stems (`a p + oː`), whereas a vowelless
    # sub-minimal `p +` clitic integrates under default prosodic minimality unless
    # `require_syllabic_compound_members=False`.
    from cognate_reconstruction.phonology.prosody import SyllableGrammar

    blocked = engine.apply_rule(env_rule, ("a", "p", "+", "oː"))
    assert blocked.applied is False
    assert blocked.output_segments == ("a", "p", "+", "oː")

    strict_plus_engine = ForwardRuleEngine(
        syllable_grammar=SyllableGrammar(require_syllabic_compound_members=False)
    )
    blocked_degen = strict_plus_engine.apply_rule(env_rule, ("p", "+", "oː"))
    assert blocked_degen.applied is False
    assert blocked_degen.output_segments == ("p", "+", "oː")

    subminimal_plus = engine.apply_rule(env_rule, ("p", "+", "oː"))
    assert subminimal_plus.applied is True
    assert subminimal_plus.output_segments == ("p", "+", "ɔː")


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


def test_vowel_harmony_regressive_across_transparent_neutral_vowels() -> None:
    """Regressive ``VOWEL_HARMONY`` skips transparent neutral vowels while opaque harmonic vowels block."""
    engine = ForwardRuleEngine()

    # Supports `VOWEL_HARMONY:` prefix (with default/omitted/explicit operation) and `[tier=vowel]` form.
    rule = engine.parse("VOWEL_HARMONY: {o, u} > {ø, y} / _ {e, i, y, ø}", rule_id="VH_REG")
    assert rule.operation == ForwardRuleOperation.VOWEL_HARMONY
    assert rule.tier == ProsodicTier.VOWEL
    assert rule.left_context == ()
    assert len(rule.right_context) == 1
    assert rule.right_context[0].literals == ("e", "i", "y", "ø")

    # Schema-default operation="substitute" must not swallow the VOWEL_HARMONY: prefix.
    rule_from_default = engine.parse(
        "VOWEL_HARMONY: {o, u} > {ø, y} / _ {e, i, y, ø}",
        operation="substitute",
        rule_id="VH_REG_DEF",
    )
    assert rule_from_default.operation == ForwardRuleOperation.VOWEL_HARMONY
    assert rule_from_default.tier == ProsodicTier.VOWEL

    # Transparent `/a/` skipped between `o`/`u` and front trigger `i`:
    analysis = FormAnalysis(
        pieces=(
            EvidencePiece(
                unit_id="cog:stem",
                cognate_set_id="stem",
                kind="cognate",
                segment_indices=(0, 1, 2, 3, 4),
            ),
            EvidencePiece(
                unit_id="cog:suf",
                cognate_set_id="suf",
                kind="cognate",
                segment_indices=(5, 6),
            ),
        ),
        claim="source",
    )
    step_moramri = engine.apply_rule(
        rule, ("m", "o", "r", "a", "m", "r", "i"), analysis=analysis
    )
    assert step_moramri.applied is True
    assert step_moramri.status == ApplicationStatus.APPLIED
    assert step_moramri.output_segments == ("m", "ø", "r", "a", "m", "r", "i")
    assert [(loc.start_token, loc.end_token, loc.replacement_length) for loc in step_moramri.locations] == [
        (1, 2, 1),
    ]
    assert step_moramri.remapped_analysis is not None
    step_moramri.remapped_analysis.validate_segments(7)

    assert engine.apply_rule(rule, ("u", "a", "i")).output_segments == ("y", "a", "i")
    assert engine.apply_rule(rule, ("u", "a", "a", "i")).output_segments == ("y", "a", "a", "i")
    assert engine.apply_rule(rule, ("m", "ˈo", "r", "a", "m", "r", "ˈi")).output_segments == (
        "m", "ˈø", "r", "a", "m", "r", "ˈi"
    )

    # Cascading harmony: `o -> ø` becomes a front trigger in `{e, i, y, ø}`, fronting `u -> y`.
    assert engine.apply_rule(rule, ("u", "o", "i")).output_segments == ("y", "ø", "i")
    assert engine.apply_rule(rule, ("u", "a", "o", "a", "i")).output_segments == (
        "y", "a", "ø", "a", "i"
    )

    # Opaque harmonic blocking when intervening alternating vowel does NOT become a trigger:
    non_cascading = engine.parse("VOWEL_HARMONY: {o, u} > {ø, y} / _ {e, i}", rule_id="VH_NONCASC")
    assert engine.apply_rule(non_cascading, ("u", "a", "i")).output_segments == ("y", "a", "i")
    assert engine.apply_rule(non_cascading, ("u", "o", "i")).output_segments == ("u", "ø", "i")
    assert engine.apply_rule(non_cascading, ("u", "o", "a", "i")).output_segments == (
        "u", "ø", "a", "i"
    )

    # Prosodically blocked harmonic vowel `ˈo` remains opaque (blocks `u`), while stressed neutral `ˈa` stays transparent.
    unstressed_vh = engine.parse(
        "VOWEL_HARMONY: @unstressed:{o, u} > {ø, y} / _ {e, i, y, ø}",
        rule_id="VH_UNSTR",
    )
    assert engine.apply_rule(unstressed_vh, ("u", "ˈo", "i")).output_segments == ("u", "ˈo", "i")
    assert engine.apply_rule(unstressed_vh, ("u", "ˈa", "i")).output_segments == ("y", "ˈa", "i")

    # Identity pair (`a > a`) in `set_map` is also treated as neutral/transparent without vacuous edits.
    id_vh = engine.parse("VOWEL_HARMONY: {a, o, u} > {a, ø, y} / _ {e, i, y, ø}", rule_id="VH_ID")
    step_id = engine.apply_rule(id_vh, ("m", "o", "r", "a", "m", "r", "i"))
    assert step_id.output_segments == ("m", "ø", "r", "a", "m", "r", "i")
    assert [(loc.start_token, loc.end_token) for loc in step_id.locations] == [(1, 2)]

    # Transparent across `-`, blocked across `+` compound boundary, and no-op without front trigger.
    assert engine.apply_rule(rule, ("m", "o", "r", "a", "-", "m", "r", "i")).output_segments == (
        "m", "ø", "r", "a", "-", "m", "r", "i"
    )
    assert engine.apply_rule(rule, ("m", "o", "r", "a", "+", "m", "r", "i")).applied is False
    assert engine.apply_rule(rule, ("m", "o", "r", "a", "m", "r", "a")).applied is False
    assert engine.apply_rule(rule, ("p", "i", "h", "a", "m", "o", "r")).applied is False


def test_vowel_harmony_progressive_across_transparent_neutral_vowels() -> None:
    """Progressive ``VOWEL_HARMONY`` skips transparent neutral vowels while opaque harmonic vowels block."""
    engine = ForwardRuleEngine()

    rule = engine.parse("VOWEL_HARMONY: {o, u} > {ø, y} / {e, i, y, ø} _", rule_id="VH_PROG")
    assert rule.operation == ForwardRuleOperation.VOWEL_HARMONY
    assert rule.tier == ProsodicTier.VOWEL
    assert len(rule.left_context) == 1
    assert rule.right_context == ()

    # Transparent `/a/` skipped between front trigger `i` and target `o`/`u`:
    step_pihamor = engine.apply_rule(rule, ("p", "i", "h", "a", "m", "o", "r"))
    assert step_pihamor.applied is True
    assert step_pihamor.output_segments == ("p", "i", "h", "a", "m", "ø", "r")
    assert [(loc.start_token, loc.end_token) for loc in step_pihamor.locations] == [(5, 6)]

    assert engine.apply_rule(rule, ("i", "a", "u")).output_segments == ("i", "a", "y")
    assert engine.apply_rule(rule, ("i", "a", "a", "u")).output_segments == ("i", "a", "a", "y")
    assert engine.apply_rule(rule, ("i", "o", "u")).output_segments == ("i", "ø", "y")

    # Non-cascading progressive trigger `{e, i}`: `o -> ø` blocks `u`.
    non_casc = engine.parse("VOWEL_HARMONY: {o, u} > {ø, y} / {e, i} _", rule_id="VH_PROG_NC")
    assert engine.apply_rule(non_casc, ("i", "a", "u")).output_segments == ("i", "a", "y")
    assert engine.apply_rule(non_casc, ("i", "o", "u")).output_segments == ("i", "ø", "u")

    # Backing harmony across transparent neutral `/i/` and `/a/`, and rounding harmony across `/a/`.
    back_vh = engine.parse("VOWEL_HARMONY: {y, ø} > {u, o} / {o, u} _", rule_id="VH_BACK")
    assert engine.apply_rule(back_vh, ("u", "i", "y")).output_segments == ("u", "i", "u")
    assert engine.apply_rule(back_vh, ("u", "a", "y")).output_segments == ("u", "a", "u")
    assert engine.apply_rule(back_vh, ("i", "a", "y")).applied is False

    round_vh = engine.parse("VOWEL_HARMONY: {i, ɯ} > {y, u} / {o, u, y, ø} _", rule_id="VH_ROUND")
    assert engine.apply_rule(round_vh, ("o", "a", "i")).output_segments == ("o", "a", "y")
    assert engine.apply_rule(round_vh, ("o", "a", "ɯ")).output_segments == ("o", "a", "u")

    # No-op when no preceding trigger exists (neutral `/a/` alone does not trigger).
    assert engine.apply_rule(rule, ("a", "o", "u")).applied is False
    assert engine.apply_rule(rule, ("m", "o", "r", "a", "m", "r", "i")).applied is False


def test_registrogenesis_onset_initial_and_medial_execution_and_variants() -> None:
    """``REGISTROGENESIS_ONSET`` executes cleanly on both word-initial and word-medial ``@onset`` slots."""
    from cognate_reconstruction.phonology.features import is_tone_token
    from cognate_reconstruction.phonology.prosody import analyze_prosodic_word

    engine = ForwardRuleEngine()

    rule = engine.parse(
        "REGISTROGENESIS_ONSET: {b, d, g, ʐ} > {p, t, k, ʂ} / _ @onset & REGISTER:=L",
        rule_id="RG_ONSET",
    )
    assert rule.operation == ForwardRuleOperation.REGISTROGENESIS_ONSET
    assert rule.environment_prosodic_anchor == "onset"
    assert rule.coupled_register_value == "L"
    assert rule.word_initial is False

    # Word-initial onset: `b a -> p a L`
    s_init = engine.apply_rule(rule, ("b", "a"))
    assert s_init.applied is True
    assert s_init.output_segments == ("p", "a", "L")
    assert tuple(t for t in s_init.output_segments if not is_tone_token(t)) == ("p", "a")
    assert analyze_prosodic_word(s_init.output_segments).syllables[0].register == "L"

    # Word-medial intervocalic onset: `n æ b u -> n æ p u L`
    s_med = engine.apply_rule(rule, ("n", "æ", "b", "u"))
    assert s_med.applied is True
    assert s_med.output_segments == ("n", "æ", "p", "u", "L")
    assert tuple(t for t in s_med.output_segments if not is_tone_token(t)) == ("n", "æ", "p", "u")
    assert analyze_prosodic_word(s_med.output_segments).syllables[1].register == "L"

    # Word-medial VCCV cluster (`ab.da`): coda `b` stays voiced, onset `d` devoices -> `a b t a L`!
    s_vccv = engine.apply_rule(rule, ("a", "b", "d", "a"))
    assert s_vccv.applied is True
    assert s_vccv.output_segments == ("a", "b", "t", "a", "L")
    assert tuple(t for t in s_vccv.output_segments if not is_tone_token(t)) == ("a", "b", "t", "a")

    # Coda-only voiced obstruent (`ab.sa`) is NOT an onset -> unaffected.
    assert engine.apply_rule(rule, ("a", "b", "s", "a")).applied is False

    # Multiple voiced onsets incl. retroflex `ʐ`, with lossless FormAnalysis remap.
    fa = FormAnalysis(
        pieces=(
            EvidencePiece(unit_id="cog:r", cognate_set_id="r", kind="cognate", segment_indices=(0, 1, 2, 3)),
        ),
        claim="source",
    )
    s_multi = engine.apply_rule(rule, ("b", "a", "ʐ", "u"), analysis=fa)
    assert s_multi.output_segments == ("p", "a", "L", "ʂ", "u", "L")
    assert tuple(t for t in s_multi.output_segments if not is_tone_token(t)) == ("p", "a", "ʂ", "u")
    assert s_multi.remapped_analysis is not None
    s_multi.remapped_analysis.validate_segments(len(s_multi.output_segments))

    # Stressed onset preserves ˈ cleanly on both initial and medial syllables.
    assert engine.apply_rule(rule, ("ˈb", "a")).output_segments == ("ˈp", "a", "L")
    assert engine.apply_rule(rule, ("n", "æ", "ˈb", "u")).output_segments == ("n", "æ", "ˈp", "u", "L")

    # Aspirated variant `{b, d, g} > {pʰ, tʰ, kʰ} / _ @onset & REGISTER:=L`.
    rule_asp = engine.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {pʰ, tʰ, kʰ} / _ @onset & REGISTER:=L",
        rule_id="RG_ASP",
    )
    assert rule_asp.operation == ForwardRuleOperation.REGISTROGENESIS_ONSET
    assert engine.apply_rule(rule_asp, ("b", "a")).output_segments == ("pʰ", "a", "L")
    assert engine.apply_rule(rule_asp, ("n", "æ", "g", "u")).output_segments == ("n", "æ", "kʰ", "u", "L")
    assert engine.apply_rule(rule_asp, ("a", "b", "d", "a")).output_segments == ("a", "b", "tʰ", "a", "L")

    # Standalone `/ @onset & REGISTER:=L` (both with and without operation prefix).
    for dsl_variant in (
        "REGISTROGENESIS_ONSET: {b, d, g, ʐ} > {p, t, k, ʂ} / @onset & REGISTER:=L",
        "{b, d, g, ʐ} > {p, t, k, ʂ} / @onset & REGISTER:=L",
        "{b, d, g, ʐ} > {p, t, k, ʂ} / _ @onset & REGISTER:=L",
    ):
        r_var = engine.parse(dsl_variant, rule_id="RG_VAR")
        assert r_var.operation == ForwardRuleOperation.REGISTROGENESIS_ONSET
        assert r_var.environment_prosodic_anchor == "onset"
        assert engine.apply_rule(r_var, ("b", "a")).output_segments == ("p", "a", "L")
        assert engine.apply_rule(r_var, ("n", "æ", "b", "u")).output_segments == ("n", "æ", "p", "u", "L")
        assert engine.apply_rule(r_var, ("a", "b", "d", "a")).output_segments == ("a", "b", "t", "a", "L")

    # Explicit `# _` restricts to word-initial onset (unlike `/ _ @onset`).
    r_init_only = engine.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / # _ & REGISTER:=L",
        rule_id="RG_INIT_ONLY",
    )
    assert engine.apply_rule(r_init_only, ("b", "a")).output_segments == ("p", "a", "L")
    assert engine.apply_rule(r_init_only, ("n", "æ", "b", "u")).applied is False

    # Fail-loud parser guards on conflicting operation prefix or missing `& REGISTER:=H|L`.
    with pytest.raises(ValueError):
        engine.parse("REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset")
    with pytest.raises(ValueError):
        engine.parse(
            "VOWEL_HARMONY: {o, u} > {ø, y} / _ {e, i, y, ø}",
            operation=ForwardRuleOperation.DELETE,
        )


def test_registrogenesis_onset_devoices_all_voiced_obstruents_in_onset_cluster() -> None:
    """``REGISTROGENESIS_ONSET`` devoices every matched consonant in multi-C onsets with <=1 register edit per syllable."""
    from cognate_reconstruction.phonology.features import is_tone_token
    from cognate_reconstruction.phonology.prosody import analyze_prosodic_word

    engine = ForwardRuleEngine()
    rule = engine.parse(
        "REGISTROGENESIS_ONSET: {b, d, g, z, ɣ} > {p, t, k, s, x} / _ @onset & REGISTER:=L",
        rule_id="RG_CLUSTER",
    )
    assert rule.operation == ForwardRuleOperation.REGISTROGENESIS_ONSET

    # Full voiced-obstruent onset cluster: BOTH `z` and `g` devoice, with exactly ONE `L` token.
    fa_zge = FormAnalysis(
        pieces=(
            EvidencePiece(unit_id="cog:zge", cognate_set_id="zge", kind="cognate", segment_indices=(0, 1, 2)),
        ),
        claim="source",
    )
    s_zge = engine.apply_rule(rule, ("z", "g", "eː"), analysis=fa_zge)
    assert s_zge.applied is True
    assert s_zge.status == ApplicationStatus.APPLIED
    assert s_zge.output_segments == ("s", "k", "eː", "L")
    assert s_zge.output_segments.count("L") == 1
    assert tuple(t for t in s_zge.output_segments if not is_tone_token(t)) == ("s", "k", "eː")
    assert analyze_prosodic_word(s_zge.output_segments).syllables[0].register == "L"
    assert s_zge.remapped_analysis is not None
    s_zge.remapped_analysis.validate_segments(len(s_zge.output_segments))

    # Stress preserved on onset cluster.
    assert engine.apply_rule(rule, ("ˈz", "g", "eː")).output_segments == ("ˈs", "k", "eː", "L")

    # Voiceless + voiced obstruent onset cluster (`s b a -> s p a L`): second slot devoices, single `L`.
    s_sba = engine.apply_rule(rule, ("s", "b", "a"))
    assert s_sba.applied is True
    assert s_sba.output_segments == ("s", "p", "a", "L")
    assert s_sba.output_segments.count("L") == 1

    # Voiced obstruent + sonorant medial (`b l a -> p l a L` and `z g l a -> s k l a L`): sonorant stays voiced.
    s_bla = engine.apply_rule(rule, ("b", "l", "a"))
    assert s_bla.applied is True
    assert s_bla.output_segments == ("p", "l", "a", "L")
    assert engine.apply_rule(rule, ("z", "g", "l", "a")).output_segments == ("s", "k", "l", "a", "L")

    # Voiceless obstruent + sonorant (`p l a`): unchanged.
    s_pla = engine.apply_rule(rule, ("p", "l", "a"))
    assert s_pla.applied is False
    assert s_pla.status == ApplicationStatus.TARGET_ABSENT
    assert s_pla.output_segments == ("p", "l", "a")

    # Disyllabic forms:
    # 1) Unseparated `z g a d b u` syllabifies by MOP as `zgad.bu` (coda `d` stays voiced, onsets `zg` & `b` devoice).
    s_disyl_vccv = engine.apply_rule(rule, ("z", "g", "a", "d", "b", "u"))
    assert s_disyl_vccv.applied is True
    assert s_disyl_vccv.output_segments == ("s", "k", "a", "d", "L", "p", "u", "L")

    # 2) Transparent affix boundary `z g a - d b u` resyllabifies by MOP across `-` as `zga-d.bu`
    #    (coda `d` stays voiced, onsets `zg` & `b` devoice), whereas opaque compound `z g a + d b u`
    #    splits prosodic domains and places `d b` in syllable-2 onset -> `t p u L`.
    s_disyl_affix = engine.apply_rule(rule, ("z", "g", "a", "-", "d", "b", "u"))
    assert s_disyl_affix.applied is True
    assert s_disyl_affix.output_segments == ("s", "k", "a", "-", "d", "L", "p", "u", "L")

    s_disyl_comp = engine.apply_rule(rule, ("z", "g", "a", "+", "d", "b", "u"))
    assert s_disyl_comp.applied is True
    assert s_disyl_comp.output_segments == ("s", "k", "a", "L", "+", "t", "p", "u", "L")

    # 3) Word-medial VCCCV: under default SSP, `z g a r d b u` syllabifies as `zgard.bu`
    #    (`d b` is flat-sonority obstruent+obstruent, so `r d` stays in coda and `b` devoices),
    #    while licit rising medial onset `z g a r . b l u` puts `b l` in syl-2 onset, and
    #    disabling SSP (`@onset[sonority_sequencing=false]`) puts `d b` in syl-2 onset (`t p u L`).
    s_disyl_med_ssp = engine.apply_rule(rule, ("z", "g", "a", "r", "d", "b", "u"))
    assert s_disyl_med_ssp.applied is True
    assert s_disyl_med_ssp.output_segments == ("s", "k", "a", "r", "d", "L", "p", "u", "L")

    s_disyl_med_licit = engine.apply_rule(rule, ("z", "g", "a", "r", "b", "l", "u"))
    assert s_disyl_med_licit.applied is True
    assert s_disyl_med_licit.output_segments == ("s", "k", "a", "r", "L", "p", "l", "u", "L")

    rule_nossp = engine.parse(
        "REGISTROGENESIS_ONSET: {b, d, g, z, ɣ} > {p, t, k, s, x} / _ @onset[sonority_sequencing=false] & REGISTER:=L",
        rule_id="RG_CLUSTER_NOSSP",
    )
    s_disyl_med_cc = engine.apply_rule(rule_nossp, ("z", "g", "a", "r", "d", "b", "u"))
    assert s_disyl_med_cc.applied is True
    assert s_disyl_med_cc.output_segments == ("s", "k", "a", "r", "L", "t", "p", "u", "L")

    # 4) Existing register token is replaced once (never duplicated) on a multi-C onset.
    assert engine.apply_rule(rule, ("z", "g", "eː", "H")).output_segments == ("s", "k", "eː", "L")
    assert engine.apply_rule(rule, ("z", "g", "eː", "L")).output_segments == ("s", "k", "eː", "L")

    # Feature-delta `@onset:$VOICED_OBSTRUENT > [-voice] & REGISTER:=L` also devoices the full cluster.
    rule_feat = engine.parse(
        "@onset:$VOICED_OBSTRUENT > [-voice] & REGISTER:=L",
        rule_id="RG_CLUSTER_FEAT",
    )
    assert engine.apply_rule(rule_feat, ("z", "g", "eː")).output_segments == ("s", "k", "eː", "L")
    assert engine.apply_rule(rule_feat, ("s", "b", "a")).output_segments == ("s", "p", "a", "L")
    assert engine.apply_rule(rule_feat, ("b", "l", "a")).output_segments == ("p", "l", "a", "L")
    assert engine.apply_rule(rule_feat, ("p", "l", "a")).applied is False


def test_continuant_nonsyllabic_feature_predicate_contexts_parse_and_match() -> None:
    """``[+continuant, -syllabic]`` and ``[+continuant, -syllabic, +voice]`` predicates parse and match cleanly."""
    engine = ForwardRuleEngine()

    r_cont = engine.parse("s > z / [+continuant, -syllabic] _", rule_id="CONT_LEFT")
    assert r_cont.operation == ForwardRuleOperation.SUBSTITUTE
    assert len(r_cont.left_context) == 1
    assert r_cont.left_context[0].kind == "feature_predicate"
    assert r_cont.left_context[0].feature_predicates == ("+continuant", "-syllabic")

    r_vcont = engine.parse("s > z / [+continuant, -syllabic, +voice] _", rule_id="VCONT_LEFT")
    assert len(r_vcont.left_context) == 1
    assert r_vcont.left_context[0].kind == "feature_predicate"
    assert r_vcont.left_context[0].feature_predicates == ("+continuant", "-syllabic", "+voice")

    # Space-separated bracket form `[+continuant -syllabic]` parses identically.
    r_space = engine.parse("s > z / [+continuant -syllabic +voice] _", rule_id="VCONT_SPACE")
    assert r_space.left_context[0].feature_predicates == ("+continuant", "-syllabic", "+voice")

    # Voiced continuant consonants (voiced fricatives, liquids, glides, incl. stressed) match BOTH.
    for seg in ("v", "z", "ɣ", "l", "r", "j", "w", "ˈr"):
        assert engine.apply_rule(r_cont, (seg, "s", "a")).output_segments == (seg, "z", "a")
        assert engine.apply_rule(r_vcont, (seg, "s", "a")).output_segments == (seg, "z", "a")
        assert engine.apply_rule(r_space, (seg, "s", "a")).output_segments == (seg, "z", "a")

    # Voiceless continuant consonants match `[+continuant, -syllabic]` ONLY (not `+voice`).
    for seg in ("f", "s", "x", "h", "ˈf"):
        assert engine.apply_rule(r_cont, (seg, "s", "a")).output_segments == (seg, "z", "a")
        assert engine.apply_rule(r_vcont, (seg, "s", "a")).applied is False

    # Stops, nasals, affricates, and vowels match NEITHER.
    for seg in ("p", "b", "t", "d", "k", "g", "ʔ", "m", "n", "ts", "dʒ", "a", "i", "u"):
        assert engine.apply_rule(r_cont, (seg, "s", "a")).applied is False
        assert engine.apply_rule(r_vcont, (seg, "s", "a")).applied is False

    # Right-context form, `-` affix transparency, and `+` compound blocking.
    r_right = engine.parse("s > z / _ [+continuant, -syllabic, +voice]", rule_id="VCONT_RIGHT")
    assert engine.apply_rule(r_right, ("a", "s", "r", "a")).output_segments == ("a", "z", "r", "a")
    assert engine.apply_rule(r_right, ("a", "s", "-", "r", "a")).output_segments == ("a", "z", "-", "r", "a")
    assert engine.apply_rule(r_right, ("a", "s", "+", "r", "a")).applied is False
    assert engine.apply_rule(r_right, ("a", "s", "f", "a")).applied is False
    assert engine.apply_rule(r_right, ("a", "s", "p", "a")).applied is False
    assert engine.apply_rule(r_right, ("a", "s", "a")).applied is False

