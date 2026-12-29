"""Tests for first-class @initial_syllable, @final_syllable, and @penultimate_syllable anchors.

Covers:
1. All DSL syntactic forms in ``ForwardRuleEngine`` (standalone env without ``_``,
   combined env with ``_``, epenthesis, bracket slot modifier on LHS/context,
   prefix modifier, and grammar override brackets).
2. Monosyllable, disyllable, trisyllable, CCV cluster, and transparent ``-`` affix
   boundary semantics.
3. Compound ``+``-domain-aware semantics (``respect_compound_boundary=True`` vs
   ``False``) across environment anchors, slot matchers, vowel harmony, and
   prosodic-coupled rules.
4. Exact replay of ``run1_v3_div1_fusional_iso_10l`` Turn 53 rejected rules
   (``Proto_A->L02``, ``Proto_B->L01``, ``Proto_B->L05``).
5. ``synthphylo_rules.py`` prosodic parsing fixes (standalone ``/ @anchor``,
   ``@syllable_type:...``, prefixed token matchers, ``_is_prosody_or_tone_coupled``)
   and end-to-end ``evaluate_branch_rules_axis`` scoring.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cognate_reconstruction.evaluation.synthphylo_rules import (
    InferredBranchRule,
    _build_class_catalog,
    _extract_true_rule_alphabets,
    _parse_dsl_parts_with_prosody,
    _parse_standalone_env_anchor,
    _rules_empirically_interact,
    evaluate_branch_rules_axis,
)
from cognate_reconstruction.ingestion.synthphylo import (
    SynthPhyloBranchRule,
    SynthPhyloBranchRulesFile,
    SynthPhyloCldfTruth,
    SynthPhyloCognateTruthRow,
    SynthPhyloDerivationTracesFile,
    SynthPhyloEventsFile,
    SynthPhyloFormLoanTruthRow,
    SynthPhyloMorphemeSlice,
    SynthPhyloProtoForm,
    SynthPhyloProtoLexicons,
    SynthPhyloRuleExtensionRecord,
    SynthPhyloRuleExtensions,
    SynthPhyloTruthBundle,
)
from cognate_reconstruction.phonology.prosody import SyllableGrammar
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.schemas.forward import ForwardRuleOperation

_DIV1_CHECKPOINT = Path(
    "/Users/acraev/Work/cognate-reconstruction/runs/bench_muse_diverse/"
    "run1_v3_div1_fusional_iso_10l/checkpoint.json"
)


# ---------------------------------------------------------------------------
# 1. All syntactic forms for the 3 new syllable-position anchors
# ---------------------------------------------------------------------------


def test_standalone_env_without_underscore() -> None:
    eng = ForwardRuleEngine()

    r_init = eng.parse("a > æː / @initial_syllable", rule_id="R_INIT")
    assert r_init.environment_prosodic_anchor == "initial_syllable"
    assert eng.apply_rule(r_init, ("k", "a", "t", "a", "n", "a")).output_segments == (
        "k", "æː", "t", "a", "n", "a"
    )

    r_fin = eng.parse("a > aː / @final_syllable", rule_id="R_FIN")
    assert r_fin.environment_prosodic_anchor == "final_syllable"
    assert eng.apply_rule(r_fin, ("k", "a", "t", "a", "n", "a")).output_segments == (
        "k", "a", "t", "a", "n", "aː"
    )

    r_pen = eng.parse("i > e / @penultimate_syllable", rule_id="R_PEN")
    assert r_pen.environment_prosodic_anchor == "penultimate_syllable"
    assert eng.apply_rule(r_pen, ("p", "i", "t", "i", "k", "i")).output_segments == (
        "p", "i", "t", "e", "k", "i"
    )


def test_combined_env_with_underscore_and_epenthesis() -> None:
    eng = ForwardRuleEngine()

    r_init_c = eng.parse("a > æː / # C _ @initial_syllable", rule_id="R_INIT_C")
    assert r_init_c.word_initial is True
    assert r_init_c.environment_prosodic_anchor == "initial_syllable"
    assert eng.apply_rule(r_init_c, ("p", "a", "t", "a")).output_segments == (
        "p", "æː", "t", "a"
    )
    # Word-initial V does not match `# C _`.
    assert eng.apply_rule(r_init_c, ("a", "t", "a")).output_segments == ("a", "t", "a")

    r_fin_c = eng.parse("a > o / C _ @final_syllable", rule_id="R_FIN_C")
    assert r_fin_c.environment_prosodic_anchor == "final_syllable"
    assert eng.apply_rule(r_fin_c, ("k", "a", "t", "a")).output_segments == (
        "k", "a", "t", "o"
    )
    # Final hiatus vowel (not preceded by C) does not match.
    assert eng.apply_rule(r_fin_c, ("k", "i", "a")).output_segments == ("k", "i", "a")

    # Epenthesis with `_` and `@initial_syllable`
    r_epen = eng.parse(
        "Ø > i / # _ C @initial_syllable",
        operation=ForwardRuleOperation.EPENTHESIS,
        rule_id="R_EPEN",
    )
    assert r_epen.environment_prosodic_anchor == "initial_syllable"
    assert eng.apply_rule(r_epen, ("k", "l", "a", "t", "a")).output_segments == (
        "i", "k", "l", "a", "t", "a"
    )


def test_bracket_slot_modifier_on_lhs_and_context() -> None:
    eng = ForwardRuleEngine()

    r_v_init = eng.parse("$VOWEL[@initial_syllable] > [+long]", rule_id="R_V_INIT")
    assert r_v_init.targets[0].prosodic_slot == "initial_syllable"
    assert eng.apply_rule(r_v_init, ("k", "l", "a", "j", "-", "k", "a")).output_segments == (
        "k", "l", "aː", "j", "-", "k", "a"
    )

    r_lit_init = eng.parse("a[@initial_syllable] > æː", rule_id="R_LIT_INIT")
    assert r_lit_init.targets[0].prosodic_slot == "initial_syllable"
    assert eng.apply_rule(r_lit_init, ("k", "a", "t", "a")).output_segments == (
        "k", "æː", "t", "a"
    )

    # Context bracket slot modifier: raise `a` before C + final-syllable vowel.
    r_ctx_fin = eng.parse("a > o / _ C $VOWEL[@final_syllable]", rule_id="R_CTX_FIN")
    assert r_ctx_fin.right_context[1].prosodic_slot == "final_syllable"
    # In 3-syllable `p a t a k a`, only the middle `a` precedes `k` + final `a`!
    assert eng.apply_rule(r_ctx_fin, ("p", "a", "t", "a", "k", "a")).output_segments == (
        "p", "a", "t", "o", "k", "a"
    )


def test_prefix_modifier_and_grammar_override_brackets() -> None:
    eng = ForwardRuleEngine()

    r_pref_init = eng.parse("@initial_syllable:a > æː", rule_id="R_PREF_INIT")
    assert r_pref_init.targets[0].prosodic_slot == "initial_syllable"
    assert eng.apply_rule(r_pref_init, ("n", "w", "a", "p", "a")).output_segments == (
        "n", "w", "æː", "p", "a"
    )

    r_pref_pen = eng.parse("@penultimate_syllable:e > i", rule_id="R_PREF_PEN")
    assert r_pref_pen.targets[0].prosodic_slot == "penultimate_syllable"
    assert eng.apply_rule(r_pref_pen, ("t", "e", "k", "e", "m", "e")).output_segments == (
        "t", "e", "k", "i", "m", "e"
    )

    # Combined with grammar override brackets.
    r_gram = eng.parse("a > æː / @initial_syllable[max_onset=2]", rule_id="R_GRAM")
    assert r_gram.environment_prosodic_anchor == "initial_syllable"
    assert dict(r_gram.syllable_grammar_overrides) == {"max_onset": 2}
    assert eng.apply_rule(r_gram, ("k", "l", "a", "j", "-", "k", "a")).output_segments == (
        "k", "l", "æː", "j", "-", "k", "a"
    )

    # ASCII-letter prefixed token matchers in context position (`@initial_syllable:a`, `@coda:t`)
    # must fall through `_PROSODIC_STANDALONE_RE` into `_PROSODIC_PREFIX_RE` instead of failing.
    r_ctx_init_a = eng.parse("k > kʲ / _ @initial_syllable:a", rule_id="R_CTX_INIT_A")
    assert r_ctx_init_a.environment_prosodic_anchor == "any"
    assert r_ctx_init_a.right_context[0].prosodic_slot == "initial_syllable"
    assert r_ctx_init_a.right_context[0].literals == ("a",)
    assert eng.apply_rule(r_ctx_init_a, ("k", "a", "k", "a")).output_segments == (
        "kʲ", "a", "k", "a"
    )

    r_ctx_coda_t = eng.parse("a > o / _ @coda:t", rule_id="R_CTX_CODA_T")
    assert r_ctx_coda_t.environment_prosodic_anchor == "any"
    assert r_ctx_coda_t.right_context[0].prosodic_slot == "coda"
    assert r_ctx_coda_t.right_context[0].literals == ("t",)
    assert eng.apply_rule(r_ctx_coda_t, ("p", "a", "t", "p", "a", "t", "a")).output_segments == (
        "p", "o", "t", "p", "a", "t", "a"
    )


# ---------------------------------------------------------------------------
# 2. Monosyllable, disyllable, trisyllable, CCV, and transparent `-` semantics
# ---------------------------------------------------------------------------


def test_monosyllable_semantics() -> None:
    eng = ForwardRuleEngine()
    r_init = eng.parse("a > æː / @initial_syllable", rule_id="R_INIT")
    r_fin = eng.parse("a > aː / @final_syllable", rule_id="R_FIN")
    r_pen = eng.parse("a > o / @penultimate_syllable", rule_id="R_PEN")

    for mono in (("p", "a"), ("k", "l", "a", "j")):
        step_init = eng.apply_rule(r_init, mono)
        step_fin = eng.apply_rule(r_fin, mono)
        step_pen = eng.apply_rule(r_pen, mono)
        assert step_init.applied is True
        assert step_fin.applied is True
        assert step_pen.applied is False
        assert step_pen.output_segments == mono


def test_disyllable_trisyllable_transparent_affix_and_ccv() -> None:
    eng = ForwardRuleEngine()
    r_init = eng.parse("a > æː / @initial_syllable", rule_id="R_INIT")
    r_pen = eng.parse("a > o / @penultimate_syllable", rule_id="R_PEN")
    r_fin = eng.parse("aː > eː / @final_syllable", rule_id="R_FIN")

    # Transparent `-` affix boundary: `n w a p - aː` has 2 syllables in one domain
    # (syl 0 = `n w a p`, syl 1 = `aː`).
    affixed = ("n", "w", "a", "p", "-", "aː")
    assert eng.apply_rule(r_init, affixed).output_segments == ("n", "w", "æː", "p", "-", "aː")
    assert eng.apply_rule(r_pen, affixed).output_segments == ("n", "w", "o", "p", "-", "aː")
    assert eng.apply_rule(r_fin, affixed).output_segments == ("n", "w", "a", "p", "-", "eː")

    # CCV initial cluster with `-`: `k l a j - k a -> k l æː j - k a`
    assert eng.apply_rule(r_init, ("k", "l", "a", "j", "-", "k", "a")).output_segments == (
        "k", "l", "æː", "j", "-", "k", "a"
    )

    # Trisyllable: initial, penultimate, and final are all distinct syllables.
    trisyll = ("p", "a", "t", "a", "k", "a")
    assert eng.apply_rule(r_init, trisyll).output_segments == ("p", "æː", "t", "a", "k", "a")
    assert eng.apply_rule(r_pen, trisyll).output_segments == ("p", "a", "t", "o", "k", "a")
    r_fin_short = eng.parse("a > u / @final_syllable", rule_id="R_FIN_S")
    assert eng.apply_rule(r_fin_short, trisyll).output_segments == ("p", "a", "t", "a", "k", "u")

    # Consonants (onset/coda) inside syllables also resolve cleanly via syllable_for_index.
    r_onset_init = eng.parse("p > f / @initial_syllable", rule_id="R_ONS_INIT")
    assert eng.apply_rule(r_onset_init, ("p", "a", "p", "a")).output_segments == (
        "f", "a", "p", "a"
    )


# ---------------------------------------------------------------------------
# 3. Compound `+`-boundary semantics (respect_compound_boundary True vs False)
# ---------------------------------------------------------------------------


def test_compound_boundary_semantics_env_anchor_and_slot_matcher() -> None:
    eng = ForwardRuleEngine()
    compound = ("u", "r", "a", "+", "k", "i", "a")

    # respect_compound_boundary=True (default): each `+`-member has its own initial & final syl.
    r_fin_true = eng.parse("a > aː / @final_syllable", rule_id="R_FIN_T")
    r_init_true = eng.parse("{u, i} > {uː, iː} / @initial_syllable", rule_id="R_INIT_T")
    assert eng.apply_rule(r_fin_true, compound).output_segments == (
        "u", "r", "aː", "+", "k", "i", "aː"
    )
    assert eng.apply_rule(r_init_true, compound).output_segments == (
        "uː", "r", "a", "+", "k", "iː", "a"
    )
    tr_true = eng.apply_cascade((r_init_true, r_fin_true), compound)
    assert tr_true.predicted_segments == ("uː", "r", "aː", "+", "k", "iː", "aː")

    # respect_compound_boundary=False: word-global syllable indexing across `+`.
    r_fin_false = eng.parse(
        "a > aː / @final_syllable",
        rule_id="R_FIN_F",
        respect_compound_boundary=False,
    )
    r_init_false = eng.parse(
        "{u, i} > {uː, iː} / @initial_syllable",
        rule_id="R_INIT_F",
        respect_compound_boundary=False,
    )
    assert eng.apply_rule(r_fin_false, compound).output_segments == (
        "u", "r", "a", "+", "k", "i", "aː"
    )
    assert eng.apply_rule(r_init_false, compound).output_segments == (
        "uː", "r", "a", "+", "k", "i", "a"
    )

    # Slot matcher `$VOWEL[@initial_syllable]` also respects `respect_compound_boundary`!
    r_slot_true = eng.parse(
        "$VOWEL[@initial_syllable] > [+long]",
        rule_id="R_SLOT_T",
        respect_compound_boundary=True,
    )
    r_slot_false = eng.parse(
        "$VOWEL[@initial_syllable] > [+long]",
        rule_id="R_SLOT_F",
        respect_compound_boundary=False,
    )
    assert eng.apply_rule(r_slot_true, compound).output_segments == (
        "uː", "r", "a", "+", "k", "iː", "a"
    )
    assert eng.apply_rule(r_slot_false, compound).output_segments == (
        "uː", "r", "a", "+", "k", "i", "a"
    )

    # Penultimate syllable in compounds:
    # `u r a + k i a` has 2 syllables per member -> both `u` and `i` are penultimate locally,
    # whereas globally (4 syllables) only `k i` (syl index 2) is penultimate!
    r_pen_true = eng.parse(
        "{u, i} > {o, e} / @penultimate_syllable",
        rule_id="R_PEN_T",
        respect_compound_boundary=True,
    )
    r_pen_false = eng.parse(
        "{u, i} > {o, e} / @penultimate_syllable",
        rule_id="R_PEN_F",
        respect_compound_boundary=False,
    )
    assert eng.apply_rule(r_pen_true, compound).output_segments == (
        "o", "r", "a", "+", "k", "e", "a"
    )
    assert eng.apply_rule(r_pen_false, compound).output_segments == (
        "u", "r", "a", "+", "k", "e", "a"
    )

    # Monosyllabic first member + trisyllabic affixed second member (`n y + ɳ i m a ɭ - aː`).
    cmpd2 = ("n", "y", "+", "ɳ", "i", "m", "a", "ɭ", "-", "aː")
    r_init_v = eng.parse("$VOWEL[@initial_syllable] > [+long]", rule_id="R_INIT_V")
    assert eng.apply_rule(r_init_v, cmpd2).output_segments == (
        "n", "yː", "+", "ɳ", "iː", "m", "a", "ɭ", "-", "aː"
    )
    r_pen_a = eng.parse("a > o / @penultimate_syllable", rule_id="R_PEN_A")
    assert eng.apply_rule(r_pen_a, cmpd2).output_segments == (
        "n", "y", "+", "ɳ", "i", "m", "o", "ɭ", "-", "aː"
    )


def test_vowel_harmony_respects_environment_prosodic_anchor_and_compound_boundary() -> None:
    eng = ForwardRuleEngine()
    # Explicit VOWEL_HARMONY rule restricted to @final_syllable:
    # - In `i t a k u`, middle `a` is NOT @final_syllable so it stays `a`.
    # - In `i t u k a`, neutral `u` is transparent and final `a` IS @final_syllable -> `i t u k e`.
    r_vh = eng.parse(
        "VOWEL_HARMONY: a > e / i _ @final_syllable",
        rule_id="R_VH_FIN",
    )
    assert r_vh.operation == ForwardRuleOperation.VOWEL_HARMONY
    assert r_vh.environment_prosodic_anchor == "final_syllable"
    assert eng.apply_rule(r_vh, ("i", "t", "a", "k", "u")).output_segments == (
        "i", "t", "a", "k", "u"
    )
    assert eng.apply_rule(r_vh, ("i", "t", "u", "k", "a")).output_segments == (
        "i", "t", "u", "k", "e"
    )
    # Compound with two members: each member's final `a` harmonizes when respect_compound_boundary=True,
    # whereas only the word-final `a` harmonizes when respect_compound_boundary=False.
    assert eng.apply_rule(
        r_vh, ("i", "t", "a", "+", "i", "k", "a")
    ).output_segments == ("i", "t", "e", "+", "i", "k", "e")
    r_vh_global = eng.parse(
        "VOWEL_HARMONY: a > e / i _ @final_syllable",
        rule_id="R_VH_FIN_G",
        respect_compound_boundary=False,
    )
    assert eng.apply_rule(
        r_vh_global, ("i", "t", "a", "+", "i", "k", "a")
    ).output_segments == ("i", "t", "a", "+", "i", "k", "e")


# ---------------------------------------------------------------------------
# 4. Replay of run1_v3_div1_fusional_iso_10l Turn 53 rejected rules
# ---------------------------------------------------------------------------


def test_div1_turn53_rejected_rules_parse_and_hit_ccv_forms() -> None:
    """Exact Turn 53 rules from run1_v3_div1_fusional_iso_10l parse cleanly & cover CCV forms."""
    eng = ForwardRuleEngine()

    proto_a_l02_dsls = (
        "a > æː / @initial_syllable",
        "i > iː / @initial_syllable",
        "u > uː / @initial_syllable",
        "a > aː / _ #",
        "i > iː / _ #",
        "u > uː / _ #",
        "k > kʲ / _ $FRONT_VOWEL",
        "ŋ > ŋʲ / _ $FRONT_VOWEL",
    )
    proto_b_l01_dsls = (
        "a > aː / @initial_syllable",
        "i > eː / @initial_syllable",
        "u > uː / @initial_syllable",
        "t > tʲ / _ $FRONT_VOWEL",
        "p > pʲ / _ $FRONT_VOWEL",
        "b > p",
        "d > t",
        "r > l",
    )
    proto_b_l05_dsls = (
        "i > e / @initial_syllable",
        "p > b / $VOWEL _ $VOWEL",
        "t > d / $VOWEL _ $VOWEL",
        "k > g / $VOWEL _ $VOWEL",
        "t > tʲ / _ $FRONT_VOWEL",
        "p > pʲ / _ $FRONT_VOWEL",
    )

    rules_l02 = tuple(eng.parse(d, rule_id=f"l02_{i}") for i, d in enumerate(proto_a_l02_dsls))
    rules_l01 = tuple(eng.parse(d, rule_id=f"l01_{i}") for i, d in enumerate(proto_b_l01_dsls))
    rules_l05 = tuple(eng.parse(d, rule_id=f"l05_{i}") for i, d in enumerate(proto_b_l05_dsls))

    assert rules_l02[0].environment_prosodic_anchor == "initial_syllable"
    assert rules_l01[0].environment_prosodic_anchor == "initial_syllable"
    assert rules_l05[0].environment_prosodic_anchor == "initial_syllable"

    # CCV forms missed by the Turn 54 `# $CONSONANT _` + `# _` workaround:
    # Proto_A -> L02
    assert eng.apply_cascade(rules_l02, ("k", "l", "a", "j", "-", "k", "a")).predicted_segments == (
        "k", "l", "æː", "j", "-", "k", "aː"
    )
    assert eng.apply_cascade(rules_l02, ("n", "w", "a", "p", "-", "aː")).predicted_segments == (
        "n", "w", "æː", "p", "-", "aː"
    )
    assert eng.apply_cascade(rules_l02, ("s", "r", "ˈu", "p", "aː")).predicted_segments == (
        "s", "r", "ˈuː", "p", "aː"
    )
    # Compound in L02: both `+`-members lengthen/front initial syllable!
    assert eng.apply_cascade(
        rules_l02, ("u", "r", "a", "+", "k", "i", "a")
    ).predicted_segments == ("uː", "r", "aː", "+", "kʲ", "iː", "aː")

    # Proto_B -> L01
    assert eng.apply_cascade(rules_l01, ("k", "l", "a", "j", "k", "a")).predicted_segments == (
        "k", "l", "aː", "j", "k", "a"
    )
    assert eng.apply_cascade(rules_l01, ("n", "w", "a", "b", "a", "s")).predicted_segments == (
        "n", "w", "aː", "p", "a", "s"
    )
    assert eng.apply_cascade(rules_l01, ("m", "w", "a", "ŋ", "e", "s")).predicted_segments == (
        "m", "w", "aː", "ŋ", "e", "s"
    )

    # Proto_B -> L05 (`i > e / @initial_syllable` hits CCV initial `k l i p a`)
    assert eng.apply_cascade(rules_l05, ("k", "l", "i", "p", "a")).predicted_segments == (
        "k", "l", "e", "b", "a"
    )

    # Contrast with Turn 54 `# $CONSONANT _` + `# _` fallback, which misses `k l a j - k a`:
    fallback_l02 = (
        eng.parse("a > æː / # $CONSONANT _", rule_id="fb1"),
        eng.parse("a > æː / # _", rule_id="fb2"),
    )
    assert eng.apply_cascade(
        fallback_l02, ("k", "l", "a", "j", "-", "k", "a")
    ).predicted_segments == ("k", "l", "a", "j", "-", "k", "a")


@pytest.mark.skipif(
    not _DIV1_CHECKPOINT.is_file(),
    reason="On-disk DIV1 v3 checkpoint not present",
)
def test_div1_checkpoint_turn53_full_lexicon_replay() -> None:
    """Replay Turn 53 @initial_syllable rules over committed Proto_A & Proto_B forms on disk."""
    eng = ForwardRuleEngine()
    ck = json.loads(_DIV1_CHECKPOINT.read_text(encoding="utf-8"))
    ws = ck["workspace_session"]
    npl = ws["latest_snapshot"]["node_proto_lexicons"]
    hyps = ws["stored_node_hypotheses"]

    init_a_l02 = (
        eng.parse("a > æː / @initial_syllable", rule_id="a1"),
        eng.parse("i > iː / @initial_syllable", rule_id="a2"),
        eng.parse("u > uː / @initial_syllable", rule_id="a3"),
    )
    fb_a_l02 = (
        eng.parse("a > æː / # $CONSONANT _", rule_id="f1"),
        eng.parse("a > æː / # _", rule_id="f2"),
        eng.parse("i > iː / # $CONSONANT _", rule_id="f3"),
        eng.parse("i > iː / # _", rule_id="f4"),
        eng.parse("u > uː / # $CONSONANT _", rule_id="f5"),
        eng.parse("u > uː / # _", rule_id="f6"),
    )

    pa_forms = [
        tuple(segs)
        for segs in hyps[npl["Proto_A"]["hypothesis_id"]]["proto_forms_by_concept"].values()
        if segs
    ]
    pb_forms = [
        tuple(segs)
        for segs in hyps[npl["Proto_B"]["hypothesis_id"]]["proto_forms_by_concept"].values()
        if segs
    ]

    pa_anchor_hits = sum(
        1 for segs in pa_forms if eng.apply_cascade(init_a_l02, segs).predicted_segments != segs
    )
    pa_fb_hits = sum(
        1 for segs in pa_forms if eng.apply_cascade(fb_a_l02, segs).predicted_segments != segs
    )
    assert pa_anchor_hits == 48
    assert pa_fb_hits == 45

    init_b_l01 = (
        eng.parse("a > aː / @initial_syllable", rule_id="b1"),
        eng.parse("i > eː / @initial_syllable", rule_id="b2"),
        eng.parse("u > uː / @initial_syllable", rule_id="b3"),
    )
    fb_b_l01 = (
        eng.parse("a > aː / # $CONSONANT _", rule_id="bf1"),
        eng.parse("a > aː / # _", rule_id="bf2"),
        eng.parse("i > eː / # $CONSONANT _", rule_id="bf3"),
        eng.parse("i > eː / # _", rule_id="bf4"),
        eng.parse("u > uː / # $CONSONANT _", rule_id="bf5"),
        eng.parse("u > uː / # _", rule_id="bf6"),
    )
    pb_anchor_hits = sum(
        1 for segs in pb_forms if eng.apply_cascade(init_b_l01, segs).predicted_segments != segs
    )
    pb_fb_hits = sum(
        1 for segs in pb_forms if eng.apply_cascade(fb_b_l01, segs).predicted_segments != segs
    )
    assert pb_anchor_hits == 73
    assert pb_fb_hits == 70
    assert pb_anchor_hits - pb_fb_hits == 3


# ---------------------------------------------------------------------------
# 5. synthphylo_rules.py prosody parsing & full branch scoring
# ---------------------------------------------------------------------------


def test_parse_standalone_env_anchor_helper() -> None:
    # Standalone anchors & @syllable_type:<anchor> (with optional grammar override brackets)
    assert _parse_standalone_env_anchor("@initial_syllable") == "initial_syllable"
    assert _parse_standalone_env_anchor("@final_syllable") == "final_syllable"
    assert _parse_standalone_env_anchor("@penultimate_syllable") == "penultimate_syllable"
    assert _parse_standalone_env_anchor("@stressed") == "stressed"
    assert _parse_standalone_env_anchor("@checked_stop_coda") == "checked_stop_coda"
    assert _parse_standalone_env_anchor("@initial_syllable[max_onset=2]") == "initial_syllable"
    assert (
        _parse_standalone_env_anchor("@syllable_type:checked_stop_coda")
        == "checked_stop_coda"
    )
    assert (
        _parse_standalone_env_anchor("@syllable_type:checked_stop_coda[max_onset=1]")
        == "checked_stop_coda"
    )

    # Prefixed token matchers MUST return None (not hijacked as standalone env anchor).
    assert _parse_standalone_env_anchor("@coda:t") is None
    assert _parse_standalone_env_anchor("@initial_syllable:a") is None
    assert _parse_standalone_env_anchor("@stressed:$VOWEL") is None
    assert _parse_standalone_env_anchor("@coda[max_onset=1]:t") is None
    assert _parse_standalone_env_anchor("@syllable_type:checked_stop_coda:a") is None
    assert _parse_standalone_env_anchor("a[@initial_syllable]") is None
    assert _parse_standalone_env_anchor("#") is None


def test_parse_dsl_parts_with_prosody_fixes() -> None:
    catalog = {
        "VOWEL": frozenset({"a", "æː", "i", "u", "e", "o"}),
        "CONSONANT": frozenset({"p", "t", "k", "m", "n"}),
        "V": frozenset({"a", "æː", "i", "u", "e", "o"}),
        "C": frozenset({"p", "t", "k", "m", "n"}),
    }

    # Bug 1: standalone `/ @anchor` without `_` now extracts env_anchor accurately.
    for dsl, expected in (
        ("a > æː / @initial_syllable", "initial_syllable"),
        ("a > aː / @final_syllable", "final_syllable"),
        ("i > e / @penultimate_syllable", "penultimate_syllable"),
        ("a > æː / @stressed", "stressed"),
        ("³³ > ⁵⁵ / @checked_stop_coda", "checked_stop_coda"),
        ("a > æː / @initial_syllable[max_onset=2]", "initial_syllable"),
        ("³³ > ⁵⁵ / @syllable_type:checked_stop_coda", "checked_stop_coda"),
    ):
        parsed = _parse_dsl_parts_with_prosody(dsl, catalog)
        assert parsed[6] == expected, f"Failed for {dsl!r}: got {parsed[6]!r}"

    # Bug 2: `/ _ @syllable_type:checked_stop_coda` & `/ C _ @final_syllable`.
    p_st = _parse_dsl_parts_with_prosody("³³ > ⁵⁵ / _ @syllable_type:checked_stop_coda", catalog)
    assert p_st[6] == "checked_stop_coda"
    assert p_st[3] == []
    assert p_st[9] == []

    p_cf = _parse_dsl_parts_with_prosody("a > aː / C _ @final_syllable", catalog)
    assert p_cf[6] == "final_syllable"
    assert len(p_cf[2]) == 1

    # Prefixed token matchers stay token matchers and do NOT set env_anchor.
    p_coda_t = _parse_dsl_parts_with_prosody("a > o / _ @coda:t", catalog)
    assert p_coda_t[6] == "any"
    assert p_coda_t[3] == [frozenset({"t"})]
    assert p_coda_t[9] == ["coda"]

    p_init_a = _parse_dsl_parts_with_prosody("@initial_syllable:a > æː", catalog)
    assert p_init_a[6] == "any"
    assert p_init_a[0] == [frozenset({"a"})]
    assert p_init_a[7] == ["initial_syllable"]

    p_ctx_init_a = _parse_dsl_parts_with_prosody("k > kʲ / _ @initial_syllable:a", catalog)
    assert p_ctx_init_a[6] == "any"
    assert p_ctx_init_a[3] == [frozenset({"a"})]
    assert p_ctx_init_a[9] == ["initial_syllable"]


def _make_proto_form(
    node_id: str,
    concept_id: str,
    tokens: tuple[str, ...],
) -> SynthPhyloProtoForm:
    slices: list[SynthPhyloMorphemeSlice] = []
    start = 0
    m_idx = 0
    for idx, tok in enumerate(tokens):
        if tok in {"-", "+"}:
            if idx > start:
                m_idx += 1
                slices.append(
                    SynthPhyloMorphemeSlice(
                        morph_id=f"{node_id}_{concept_id}_m{m_idx}",
                        etymon_id=f"ET_{concept_id}",
                        role="root" if m_idx == 1 else "suffix",
                        start_index=start + 1,
                        end_index=idx,
                        tokens=tokens[start:idx],
                    )
                )
            start = idx + 1
    if start < len(tokens):
        m_idx += 1
        slices.append(
            SynthPhyloMorphemeSlice(
                morph_id=f"{node_id}_{concept_id}_m{m_idx}",
                etymon_id=f"ET_{concept_id}",
                role="root" if m_idx == 1 else "suffix",
                start_index=start + 1,
                end_index=len(tokens),
                tokens=tokens[start:],
            )
        )
    return SynthPhyloProtoForm(
        form_id=f"{node_id}_{concept_id}",
        node_id=node_id,
        concept_id=concept_id,
        tokens=tokens,
        morpheme_slices=tuple(slices),
        etymon_id=f"ET_{concept_id}",
    )


def _build_synthetic_anchor_truth_bundle() -> SynthPhyloTruthBundle:
    """Minimal synthetic truth bundle whose ground-truth branch has initial/final/penult shifts."""
    root_forms = (
        _make_proto_form("Root", "C1", ("k", "l", "a", "j", "-", "k", "a")),
        _make_proto_form("Root", "C2", ("p", "i", "t", "i", "k", "a")),
        _make_proto_form("Root", "C3", ("u", "r", "a", "+", "k", "i", "a")),
    )
    # Apply the 3 target rules to derive L1 truth outputs:
    # r1: a > æː / @initial_syllable
    # r2: i > e / @penultimate_syllable
    # r3: a > aː / @final_syllable
    # C1: k l a j - k a -> k l æː j - k a -> k l æː j - k a -> k l æː j - k aː
    # C2: p i t i k a -> p i t i k a -> p i t e k a -> p i t e k aː
    # C3: u r a + k i a -> u r a + k i a -> u r a + k e a -> u r aː + k e aː
    l1_forms = (
        _make_proto_form("L1", "C1", ("k", "l", "æː", "j", "-", "k", "aː")),
        _make_proto_form("L1", "C2", ("p", "i", "t", "e", "k", "aː")),
        _make_proto_form("L1", "C3", ("u", "r", "aː", "+", "k", "e", "aː")),
    )
    l2_forms = (
        _make_proto_form("L2", "C1", ("k", "l", "a", "j", "-", "k", "a")),
        _make_proto_form("L2", "C2", ("p", "i", "t", "i", "k", "a")),
        _make_proto_form("L2", "C3", ("u", "r", "a", "+", "k", "i", "a")),
    )

    branch_rules = (
        SynthPhyloBranchRule(
            rule_id="TR_1",
            branch_id="Root->L1",
            step_order=0,
            time_from_root_ky=0.2,
            rule_family="vowel_shift",
            operation="substitute",
            dsl_projection="a > æː / @initial_syllable",
            target_symbols=("a",),
            explicit_mapping={"a": "æː"},
            affected_form_count=1,
        ),
        SynthPhyloBranchRule(
            rule_id="TR_2",
            branch_id="Root->L1",
            step_order=1,
            time_from_root_ky=0.4,
            rule_family="vowel_shift",
            operation="substitute",
            dsl_projection="i > e / @penultimate_syllable",
            target_symbols=("i",),
            explicit_mapping={"i": "e"},
            affected_form_count=2,
        ),
        SynthPhyloBranchRule(
            rule_id="TR_3",
            branch_id="Root->L1",
            step_order=2,
            time_from_root_ky=0.6,
            rule_family="vowel_shift",
            operation="substitute",
            dsl_projection="a > aː / @final_syllable",
            target_symbols=("a",),
            explicit_mapping={"a": "aː"},
            affected_form_count=3,
        ),
    )

    rule_exts = SynthPhyloRuleExtensions(
        schema_version="synthphylo-truth-v1.1",
        family_id="TEST_ANCHORS",
        dataset_id="TEST_ANCHORS",
        rule_extensions=(
            SynthPhyloRuleExtensionRecord(
                branch_id="Root->L1",
                rule_id="TR_1",
                step_order=0,
                operation="substitute",
                affected_concept_ids=("C1",),
                extension_triples=(("C1", "a", "æː"),),
            ),
            SynthPhyloRuleExtensionRecord(
                branch_id="Root->L1",
                rule_id="TR_2",
                step_order=1,
                operation="substitute",
                affected_concept_ids=("C2", "C3"),
                extension_triples=(
                    ("C2", "i", "e"),
                    ("C3", "i", "e"),
                ),
            ),
            SynthPhyloRuleExtensionRecord(
                branch_id="Root->L1",
                rule_id="TR_3",
                step_order=2,
                operation="substitute",
                affected_concept_ids=("C1", "C2", "C3"),
                extension_triples=(
                    ("C1", "a", "aː"),
                    ("C2", "a", "aː"),
                    ("C3", "a", "aː"),
                ),
            ),
        ),
    )

    forms_loans = tuple(
        SynthPhyloFormLoanTruthRow(
            form_id=pf.form_id,
            raw_form_id=pf.form_id,
            language_id=pf.node_id,
            raw_language_id=pf.node_id,
            parameter_id=pf.concept_id,
            is_loan=False,
            segments=pf.tokens,
        )
        for pf in (*l1_forms, *l2_forms)
    )
    cognates = tuple(
        SynthPhyloCognateTruthRow(
            row_id=f"row_{pf.form_id}",
            form_id=pf.form_id,
            raw_form_id=pf.form_id,
            cognateset_id=f"COG_{pf.concept_id}",
            raw_etymon_id=f"ET_{pf.concept_id}",
            segment_slice=" ".join(pf.tokens),
        )
        for pf in (*l1_forms, *l2_forms)
    )

    return SynthPhyloTruthBundle(
        bundle_root="/tmp/test_anchors",
        truth_dir="/tmp/test_anchors/truth",
        family_id="TEST_ANCHORS",
        tree_newick="(L1:1.0,L2:1.0)Root;",
        proto_lexicons=SynthPhyloProtoLexicons(
            schema_version="synthphylo-truth-v1.1",
            family_id="TEST_ANCHORS",
            dataset_id="TEST_ANCHORS",
            root_node_id="Root",
            newick="(L1:1.0,L2:1.0)Root;",
            proto_forms=(*root_forms, *l1_forms, *l2_forms),
            node_inventories={
                "Root": ("k", "l", "a", "j", "p", "i", "t", "u", "r"),
                "L1": ("k", "l", "a", "aː", "æː", "j", "p", "i", "e", "t", "u", "r"),
                "L2": ("k", "l", "a", "j", "p", "i", "t", "u", "r"),
            },
            node_stress_systems={"Root": "none", "L1": "none", "L2": "none"},
        ),
        branch_rules=SynthPhyloBranchRulesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id="TEST_ANCHORS",
            rules=branch_rules,
        ),
        rule_extensions=rule_exts,
        events=SynthPhyloEventsFile(
            schema_version="synthphylo-truth-v1.1",
            family_id="TEST_ANCHORS",
            events=(),
        ),
        derivation_traces=SynthPhyloDerivationTracesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id="TEST_ANCHORS",
            edges=(),
        ),
        cldf_truth=SynthPhyloCldfTruth(
            forms_loans=forms_loans,
            cognates=cognates,
        ),
    )


def test_evaluate_branch_rules_axis_with_syllable_position_anchors() -> None:
    """Full evaluate_branch_rules_axis scoring with @initial_syllable / @penultimate_syllable / @final_syllable."""
    truth = _build_synthetic_anchor_truth_bundle()
    inferred_rules = (
        InferredBranchRule(
            parent_id="Root",
            child_id="L1",
            rule_id="inf_1",
            step_order=0,
            operation="substitute",
            dsl="a > æː / @initial_syllable",
        ),
        InferredBranchRule(
            parent_id="Root",
            child_id="L1",
            rule_id="inf_2",
            step_order=1,
            operation="substitute",
            dsl="i > e / @penultimate_syllable",
        ),
        InferredBranchRule(
            parent_id="Root",
            child_id="L1",
            rule_id="inf_3",
            step_order=2,
            operation="substitute",
            dsl="a > aː / @final_syllable",
        ),
    )

    ev = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=inferred_rules,
        branch_to_true_path={
            ("Root", "L1"): ("Root->L1",),
            ("Root", "L2"): ("Root->L2",),
        },
        inferred_node_proto_forms={
            "Root": {
                "C1": ("k", "l", "a", "j", "-", "k", "a"),
                "C2": ("p", "i", "t", "i", "k", "a"),
                "C3": ("u", "r", "a", "+", "k", "i", "a"),
            }
        },
        matched_node_map={"Root": "Root", "L1": "L1", "L2": "L2"},
    )

    assert ev.unparseable_rule_errors == {}
    assert ev.rule_extension_overall.precision == pytest.approx(1.0)
    assert ev.rule_extension_overall.recall == pytest.approx(1.0)
    assert ev.rule_extension_overall.f1 == pytest.approx(1.0)
    assert len(ev.matched_rules) == 3


def test_rules_empirically_interact_plain_disjoint_vs_prosodic_anchor_feeding() -> None:
    """Bug 3 regression: plain rules (anchor='any') don't spuriously couple, while @final_syllable feeding interacts."""
    truth = _build_synthetic_anchor_truth_bundle()
    catalog = _build_class_catalog(truth)
    fam_segs = frozenset({"p", "b", "t", "d", "k", "g", "a", "i", "u", "e", "o", "æː", "aː"})
    r_p = SynthPhyloBranchRule(
        rule_id="R_P",
        branch_id="Root->L1",
        step_order=0,
        time_from_root_ky=0.2,
        rule_family="consonant_shift",
        operation="substitute",
        dsl_projection="p > b",
        target_symbols=("p",),
        explicit_mapping={"p": "b"},
        affected_form_count=1,
    )
    r_k = SynthPhyloBranchRule(
        rule_id="R_K",
        branch_id="Root->L1",
        step_order=1,
        time_from_root_ky=0.4,
        rule_family="consonant_shift",
        operation="substitute",
        dsl_projection="k > g",
        target_symbols=("k",),
        explicit_mapping={"k": "g"},
        affected_form_count=1,
    )
    alpha_p = _extract_true_rule_alphabets(r_p, catalog, fam_segs)
    alpha_k = _extract_true_rule_alphabets(r_k, catalog, fam_segs)
    assert (
        _rules_empirically_interact(
            r_p,
            r_k,
            alpha_p,
            alpha_k,
            frozenset({"C1"}),
            frozenset({"C1"}),
            {"C1": ("p", "a", "k", "a")},
            catalog,
            syllable_grammar=SyllableGrammar(),
        )
        is False
    )

    # Prosodic anchor feeding: deleting final `e` turns `p a t e` -> `p a t`, making `a` final_syllable
    # so `a > aː / @final_syllable` fires in order (del, len) -> `p aː t` but NOT in (len, del) -> `p a t`!
    r_del_e = SynthPhyloBranchRule(
        rule_id="R_DEL_E",
        branch_id="Root->L1",
        step_order=0,
        time_from_root_ky=0.2,
        rule_family="apocope",
        operation="delete",
        dsl_projection="e > Ø / @final_syllable",
        target_symbols=("e",),
        affected_form_count=1,
    )
    r_len_a = SynthPhyloBranchRule(
        rule_id="R_LEN_A",
        branch_id="Root->L1",
        step_order=1,
        time_from_root_ky=0.4,
        rule_family="vowel_shift",
        operation="substitute",
        dsl_projection="a > aː / @final_syllable",
        target_symbols=("a",),
        explicit_mapping={"a": "aː"},
        affected_form_count=1,
    )
    alpha_del = _extract_true_rule_alphabets(r_del_e, catalog, fam_segs)
    alpha_len = _extract_true_rule_alphabets(r_len_a, catalog, fam_segs)
    assert (
        _rules_empirically_interact(
            r_del_e,
            r_len_a,
            alpha_del,
            alpha_len,
            frozenset({"C1"}),
            frozenset({"C1"}),
            {"C1": ("p", "a", "t", "e")},
            catalog,
            syllable_grammar=SyllableGrammar(),
        )
        is True
    )
