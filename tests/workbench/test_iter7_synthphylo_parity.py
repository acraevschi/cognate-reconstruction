"""Iteration-7 SynthPhylo execution-parity unit tests (CR1, CR2, CR3).

Covers:
- CR1(a): Transparent `-` affix boundaries in `analyze_prosodic_word` & `ForwardRuleEngine`
  (`@onset`, `@coda`, `COALESCE`, `COMPENSATORY_LENGTHENING`, orphaned `-` cleanup,
  tone-straddling `EPENTHESIS` deduplication).
- CR1(b): 1-vowel-token-per-syllable BIPA syllabification (`t a ˈi`, `l ˈa u w`, `m ˈiː ʊ t`).
- CR1(c): `+` compound secondary stress (`ˌ`) and per-member unmarked initial stress fallback.
- CR2: Deterministic secondary-palatalization composition (`[-back,+high]` -> `tʲ/dʲ/sʲ/zʲ/nʲ/lʲ`)
  without regressing full-palatal feature deltas (`ɲ/ʎ/c/ɟ/ʃ/dʒ`).
- CR3: Routing `synthphylo_rules._apply_dsl_rule_to_tokens` directly through `ForwardRuleEngine`
  (zero regex fallback; clean unparseable-rule reporting).
"""

from __future__ import annotations

import pytest

from cognate_reconstruction.evaluation.synthphylo_rules import (
    _apply_dsl_rule_to_tokens,
)
from cognate_reconstruction.phonology.features import apply_feature_delta
from cognate_reconstruction.phonology.prosody import analyze_prosodic_word
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.schemas.evidence import EvidencePiece, FormAnalysis
from cognate_reconstruction.schemas.forward import ForwardRuleOperation


# ---------------------------------------------------------------------------
# CR1(a): Transparent `-` affix boundaries & orphaned `-` cleanup
# ---------------------------------------------------------------------------


def test_cr1a_transparent_affix_boundary_syllabification_and_rules() -> None:
    """`-` is transparent for syllabification (role='boundary', never inside slot tuples)."""
    # 1. Stem-final consonant before `-V`: `b` in `n ˈa k a b - i w` is onset of syl 2, not coda.
    pw1 = analyze_prosodic_word(("n", "ˈa", "k", "a", "b", "-", "i", "w"))
    assert pw1.slot_roles[5] == "boundary"
    assert pw1.slot_roles[4] == "onset"
    assert len(pw1.syllables) == 3
    for syl in pw1.syllables:
        assert 5 not in syl.all_indices

    eng = ForwardRuleEngine()
    reg_rule = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {pʰ, tʰ, kʰ} / _ @onset & REGISTER:=L",
        rule_id="REG1",
    )
    reg_step = eng.apply_rule(reg_rule, ("n", "ˈa", "k", "a", "b", "-", "i", "w"))
    assert reg_step.applied is True
    assert reg_step.output_segments == ("n", "ˈa", "k", "a", "pʰ", "-", "i", "w", "L")

    # 2. `m ˈu ¹¹ d - u t`: `d` is onset of unstressed syl 1, NOT coda of stressed syl 0!
    pw2 = analyze_prosodic_word(("m", "ˈu", "¹¹", "d", "-", "u", "t"))
    assert pw2.slot_roles[3] == "onset"
    assert pw2.syllable_for_index(3) is not None
    assert pw2.syllable_for_index(3).syllable_index == 1
    assert pw2.syllable_for_index(3).stressed is False
    r_devoice_st = eng.parse("{b, d, g} > {p, t, k} / _ @stressed", rule_id="DEV_ST")
    assert eng.apply_rule(r_devoice_st, ("m", "ˈu", "¹¹", "d", "-", "u", "t")).applied is False

    # 3. `nʲ ˈa i n - i p`: `n` before `- i p` is onset, must NOT match `_ @coda` CL!
    r_cl = eng.parse(
        "{a, i, u} n > \\1[+long] / _ @coda",
        operation=ForwardRuleOperation.COMPENSATORY_LENGTHENING,
        rule_id="CL_N",
    )
    assert eng.apply_rule(r_cl, ("nʲ", "ˈa", "i", "n", "-", "i", "p")).applied is False

    # 4. Vowelless single-C suffixes (`x ˈʏ - k`, `n ˈa t o - d`, `j ˈi t i - n`) are codas!
    pw_k = analyze_prosodic_word(("x", "ˈʏ", "-", "k"))
    assert len(pw_k.syllables) == 1
    assert pw_k.slot_roles[2] == "boundary"
    assert pw_k.slot_roles[3] == "coda"
    assert pw_k.syllables[0].coda_indices == (3,)

    # `REGISTROGENESIS_ONSET` must NOT fire on coda `- d` in `n ˈa t o - d`.
    assert eng.apply_rule(reg_rule, ("n", "ˈa", "t", "o", "-", "d")).applied is False

    # `k > Ø / _ @coda` fires on `x ˈʏ - k` AND strips orphaned trailing `-`!
    r_del_k = eng.parse("k > Ø / _ @coda", operation=ForwardRuleOperation.DELETE, rule_id="DEL_K")
    step_k = eng.apply_rule(r_del_k, ("x", "ˈʏ", "-", "k"))
    assert step_k.applied is True
    assert step_k.output_segments == ("x", "ˈʏ")

    # `{a, i, u} n > \1[+long] / _ @coda` matches across `-` on `j ˈi t i - n -> j ˈi t iː`
    # and preserves `-` when suffix segments survive (`j ˈi t i - n t a -> j ˈi t iː - t a`).
    step_cl_end = eng.apply_rule(r_cl, ("j", "ˈi", "t", "i", "-", "n"))
    assert step_cl_end.applied is True
    assert step_cl_end.output_segments == ("j", "ˈi", "t", "iː")

    step_cl_cont = eng.apply_rule(r_cl, ("j", "ˈi", "t", "i", "-", "n", "t", "a"))
    assert step_cl_cont.applied is True
    assert step_cl_cont.output_segments == ("j", "ˈi", "t", "iː", "-", "t", "a")


def test_cr1a_orphaned_affix_boundary_cleanup_and_form_analysis_remap() -> None:
    """Emptied `-` boundaries (trailing, leading, doubled, adjacent to `+`) strip losslessly; `+` is never stripped."""
    eng = ForwardRuleEngine()

    # Trailing `-` with FormAnalysis remapping
    r_del_n = eng.parse("n > Ø / _ #", operation=ForwardRuleOperation.DELETE, rule_id="DEL_N")
    fa = FormAnalysis(
        pieces=(
            EvidencePiece(unit_id="cog:stem", cognate_set_id="stem", kind="cognate", segment_indices=(0, 1, 2, 3)),
            EvidencePiece(unit_id="bnd:-", kind="boundary", segment_indices=(4,)),
            EvidencePiece(unit_id="aff:n", cognate_set_id="aff_n", kind="cognate", segment_indices=(5,)),
        ),
        claim="source",
    )
    step_trail = eng.apply_rule(r_del_n, ("t", "ˈo", "g", "a", "-", "n"), analysis=fa)
    assert step_trail.output_segments == ("t", "ˈo", "g", "a")
    assert step_trail.remapped_analysis is not None
    step_trail.remapped_analysis.validate_segments(len(step_trail.output_segments))
    assert step_trail.remapped_analysis.pieces[0].segment_indices == (0, 1, 2, 3)

    # Leading `-`
    r_del_init = eng.parse("k > Ø / # _", operation=ForwardRuleOperation.DELETE, rule_id="DEL_INIT")
    assert eng.apply_rule(r_del_init, ("k", "-", "p", "a", "t", "a")).output_segments == (
        "p", "a", "t", "a"
    )

    # Doubled `- -` -> single `-`
    r_del_mid = eng.parse("k > Ø / a _ t", operation=ForwardRuleOperation.DELETE, rule_id="DEL_MID")
    assert eng.apply_rule(r_del_mid, ("p", "a", "-", "k", "-", "t", "a")).output_segments == (
        "p", "a", "-", "t", "a"
    )

    # `-` adjacent to `+`: strips `-`, NEVER strips `+`!
    assert eng.apply_rule(r_del_n, ("p", "a", "-", "n", "+", "t", "a")).output_segments == (
        "p", "a", "+", "t", "a"
    )
    assert eng.apply_rule(r_del_init, ("p", "a", "+", "k", "-", "t", "a")).output_segments == (
        "p", "a", "+", "t", "a"
    )

    # Coupled TONOGENESIS_CODA emptying affix before tone insertion
    r_tono = eng.parse(
        "k > Ø / _ @coda & TONE:=⁴",
        operation=ForwardRuleOperation.TONOGENESIS_CODA,
        rule_id="TONO_K",
    )
    assert eng.apply_rule(r_tono, ("p", "a", "-", "k")).output_segments == ("p", "a", "⁴")

    # EPENTHESIS across standalone tone token inserts ONCE (no double epenthesis straddling tone).
    r_epen = eng.parse("Ø > i / $CONSONANT _ $CONSONANT", rule_id="EP_I")
    step_ep = eng.apply_rule(r_epen, ("k", "ˈiː", "ŋ", "¹¹", "k", "a", "m", "¹¹"))
    assert step_ep.applied is True
    assert step_ep.output_segments.count("i") == 1


# ---------------------------------------------------------------------------
# CR1(b): 1-vowel-token-per-syllable BIPA syllabification
# ---------------------------------------------------------------------------


def test_cr1b_one_vowel_token_per_syllable_hiatus() -> None:
    """Space-tokenized adjacent vowels (`t a ˈi`, `l ˈa u w`, `m ˈiː ʊ t`) form separate syllables."""
    eng = ForwardRuleEngine()

    # `t a ˈi` -> syl 0 `t a` (unstressed), syl 1 `ˈi` (stressed)
    pw_tai = analyze_prosodic_word(("t", "a", "ˈi"))
    assert len(pw_tai.syllables) == 2
    assert pw_tai.syllables[0].stressed is False
    assert pw_tai.syllables[1].stressed is True
    r_len_st = eng.parse("{a, i} > {aː, iː} / _ @stressed", rule_id="LEN_ST")
    assert eng.apply_rule(r_len_st, ("t", "a", "ˈi")).output_segments == ("t", "a", "ˈiː")

    # `l ˈa u w` -> syl 0 `l ˈa` (stressed), syl 1 `u w` (unstressed)
    pw_lauw = analyze_prosodic_word(("l", "ˈa", "u", "w"))
    assert len(pw_lauw.syllables) == 2
    assert pw_lauw.syllables[0].stressed is True
    assert pw_lauw.syllables[1].stressed is False
    r_shift_st = eng.parse("{a, u} > {e, y} / _ @stressed", rule_id="SH_ST")
    assert eng.apply_rule(r_shift_st, ("l", "ˈa", "u", "w")).output_segments == (
        "l", "ˈe", "u", "w"
    )

    # `m ˈiː ʊ t` -> syl 0 `m ˈiː` (stressed), syl 1 `ʊ t` (unstressed)
    r_low_unst = eng.parse("ʊ > o / _ @unstressed", rule_id="LOW_U")
    assert eng.apply_rule(r_low_unst, ("m", "ˈiː", "ʊ", "t")).output_segments == (
        "m", "ˈiː", "o", "t"
    )

    # True single-token BIPA diphthong remains a single nucleus
    pw_diph = analyze_prosodic_word(("t", "aɪ", "k", "a"))
    assert len(pw_diph.syllables) == 2


# ---------------------------------------------------------------------------
# CR1(c): `+` compound secondary stress `ˌ` & per-member unmarked initial stress
# ---------------------------------------------------------------------------


def test_cr1c_compound_secondary_stress_and_per_member_initial_default() -> None:
    """Both `ˈ` and `ˌ` mark `@stressed` per `+`-member, and unmarked `+`-members default to local syl 0."""
    eng = ForwardRuleEngine()

    # 1. Explicit `ˈ` + `ˌ` across compound (`m ˈo l e + x j ˌe`)
    pw_sec = analyze_prosodic_word(("m", "ˈo", "l", "e", "+", "x", "j", "ˌe"))
    assert [s.stressed for s in pw_sec.syllables] == [True, False, True]

    # 2. Final-stress compound (`b e d ˌa m + j e ʔ ˈa`): `ˌ` suppresses initial default on member 0!
    pw_fin = analyze_prosodic_word(("b", "e", "d", "ˌa", "m", "+", "j", "e", "ʔ", "ˈa"))
    assert [s.stressed for s in pw_fin.syllables] == [False, True, False, True]
    r_raise_unst = eng.parse("{e, o} > {i, u} / _ @unstressed", rule_id="RAISE_U")
    assert eng.apply_rule(
        r_raise_unst, ("b", "e", "d", "ˌa", "m", "+", "j", "e", "ʔ", "ˈa")
    ).output_segments == ("b", "i", "d", "ˌa", "m", "+", "j", "i", "ʔ", "ˈa")

    # 3. Unmarked `+` compound (`ɪ t i r + l ɪ j - i n`): BOTH local syl 0s are stressed!
    pw_unm = analyze_prosodic_word(("ɪ", "t", "i", "r", "+", "l", "ɪ", "j", "-", "i", "n"))
    assert len(pw_unm.syllables) == 4
    assert [s.stressed for s in pw_unm.syllables] == [True, False, True, False]

    r_high_st = eng.parse("ɪ > i / _ @stressed", rule_id="HI_ST")
    assert eng.apply_rule(
        r_high_st, ("ɪ", "t", "i", "r", "+", "l", "ɪ", "j", "-", "i", "n")
    ).output_segments == ("i", "t", "i", "r", "+", "l", "i", "j", "-", "i", "n")

    # 4. Degenerate vowelless second `+` member:
    #    - With `require_syllabic_compound_members=False`: 2 prosodic domains, both get local syl 0 stress.
    #    - With default `SyllableGrammar()` (`require_syllabic_compound_members=True`): `+ k` is
    #      prosodically sub-minimal and integrates into 1 prosodic word (`pak`).
    from cognate_reconstruction.phonology.prosody import SyllableGrammar

    pw_degen = analyze_prosodic_word(
        ("p", "a", "+", "k"),
        syllable_grammar=SyllableGrammar(require_syllabic_compound_members=False),
    )
    assert len(pw_degen.syllables) == 2
    assert [s.stressed for s in pw_degen.syllables] == [True, True]

    pw_subminimal = analyze_prosodic_word(("p", "a", "+", "k"))
    assert len(pw_subminimal.syllables) == 1
    assert [s.stressed for s in pw_subminimal.syllables] == [True]
    assert pw_subminimal.syllables[0].coda_indices == (3,)


# ---------------------------------------------------------------------------
# CR2: Secondary-palatalization coalescence vs full-palatal feature deltas
# ---------------------------------------------------------------------------


def test_cr2_secondary_palatalization_vs_full_palatal_deltas() -> None:
    """`[-back, +high]` on non-dorsal consonants produces `Cʲ`; full-palatal deltas still yield `ɲ/ʎ/c/ɟ/ʃ/dʒ`."""
    parent_inv = ("p", "b", "t", "d", "k", "g", "s", "z", "n", "l", "ɲ", "ʎ", "ʃ", "ʒ", "dʒ", "c", "ɟ", "a", "j")

    # Direct apply_feature_delta: secondary palatalization -> Cʲ (with & without parent candidate_inventory)
    for src, expected in (
        ("t", "tʲ"),
        ("d", "dʲ"),
        ("s", "sʲ"),
        ("z", "zʲ"),
        ("n", "nʲ"),
        ("l", "lʲ"),
        ("p", "pʲ"),
        ("m", "mʲ"),
        ("r", "rʲ"),
    ):
        assert apply_feature_delta(src, ["-back", "+high"]) == expected
        assert apply_feature_delta(src, ["-back", "+high"], candidate_inventory=parent_inv) == expected
        # Idempotent when already palatalized
        assert apply_feature_delta(expected, ["-back", "+high"]) == expected

    # ForwardRuleEngine coalescence rule `[+anterior, +coronal, -syllabic] j > \1[-back,+high]`
    eng = ForwardRuleEngine(candidate_inventory=parent_inv)
    r_pal = eng.parse("[+anterior, +coronal, -syllabic] j > \\1[-back,+high]", rule_id="PAL_COAL")
    for c, c_pal in (("t", "tʲ"), ("d", "dʲ"), ("s", "sʲ"), ("z", "zʲ"), ("n", "nʲ"), ("l", "lʲ")):
        step = eng.apply_rule(r_pal, (c, "j", "a"))
        assert step.applied is True
        assert step.output_segments == (c_pal, "a")

    # Full-palatal feature deltas MUST still produce `ɲ, ʎ, c, ɟ, ʃ, dʒ` (no regression!)
    assert apply_feature_delta("n", ["+dorsal", "+high", "+front", "-anterior"]) == "ɲ"
    assert apply_feature_delta("l", ["+dorsal", "+high", "+front", "-anterior"]) == "ʎ"
    assert apply_feature_delta("k", ["-back", "+high"]) == "c"
    assert apply_feature_delta("g", ["-back", "+high"]) == "ɟ"
    assert apply_feature_delta("ŋ", ["-back", "+high"]) == "ɲ"
    assert apply_feature_delta("x", ["-back", "+high"]) == "ç"
    assert apply_feature_delta("ɣ", ["-back", "+high"]) == "ʝ"
    assert apply_feature_delta("k", ["+coronal", "-anterior", "+front", "-back"]) == "c"
    assert apply_feature_delta("g", ["+coronal", "-anterior", "+front", "-back"]) == "ɟ"
    assert apply_feature_delta("s", ["-anterior", "+distributed", "+high"]) == "ʃ"
    assert (
        apply_feature_delta("d", ["+delayed_release", "+strident", "-anterior", "+distributed", "+high"])
        == "dʒ"
    )


# ---------------------------------------------------------------------------
# CR3: `_apply_dsl_rule_to_tokens` routed through `ForwardRuleEngine`
# ---------------------------------------------------------------------------


def test_cr3_apply_dsl_rule_to_tokens_via_forward_engine_and_unparseable_handling() -> None:
    """`_apply_dsl_rule_to_tokens` executes via `ForwardRuleEngine` with `$CLASS` catalog & zero regex fallback."""
    catalog: dict[str, frozenset[str]] = {
        "ASPIRATED": frozenset({"pʰ", "tʰ", "kʰ"}),
        "VOWEL": frozenset({"a", "e", "i", "o", "u", "aː", "iː", "uː"}),
        "CONSONANT": frozenset({"p", "t", "k", "b", "d", "g", "n", "l", "j", "w", "pʰ", "tʰ", "kʰ"}),
    }

    # 1. [+feature] target + \1[-back,+high] coalescence
    out_pal, ch_pal = _apply_dsl_rule_to_tokens(
        ("n", "j", "ˈa", "l", "j", "a"),
        "[+anterior, +coronal, -syllabic] j > \\1[-back,+high]",
        "coalesce",
        catalog,
    )
    assert out_pal == ("nʲ", "ˈa", "lʲ", "a")
    assert ch_pal == [("n j", "nʲ"), ("l j", "lʲ")]

    # 2. VOWEL_HARMONY: non-local across consonants and transparent neutral `a`
    out_vh, ch_vh = _apply_dsl_rule_to_tokens(
        ("p", "i", "t", "a", "k", "u"),
        "VOWEL_HARMONY: {i} > {y} / _ {o, u, y}",
        "vowel_harmony",
        catalog,
    )
    assert out_vh == ("p", "y", "t", "a", "k", "u")
    assert ch_vh == [("i", "y")]

    # 3. REGISTROGENESIS_ONSET: transparent `-` boundary + segmental-only change extraction
    out_reg, ch_reg = _apply_dsl_rule_to_tokens(
        ("n", "ˈa", "k", "a", "b", "-", "i", "w"),
        "REGISTROGENESIS_ONSET: {b, d, g} > {pʰ, tʰ, kʰ} / _ @onset & REGISTER:=L",
        "registrogenesis_onset",
        catalog,
    )
    assert out_reg == ("n", "ˈa", "k", "a", "pʰ", "-", "i", "w", "L")
    assert ch_reg == [("b", "pʰ")]

    # 4. Custom $CLASS from catalog (`$ASPIRATED`) + feature context `[+syllabic, +high]`
    out_asp, ch_asp = _apply_dsl_rule_to_tokens(
        ("pʰ", "i", "tʰ", "a"),
        "$ASPIRATED > [-spread_glottis] / _ [+syllabic, +high]",
        "substitute",
        catalog,
    )
    assert out_asp == ("p", "i", "tʰ", "a")
    assert ch_asp == [("pʰ", "p")]

    # 5. Unparseable DSL fails cleanly with zero regex fallback
    errs: list[str] = []
    out_bad, ch_bad = _apply_dsl_rule_to_tokens(
        ("p", "a", "t", "a"),
        "not a valid rule without arrow",
        "substitute",
        catalog,
        parse_errors=errs,
    )
    assert out_bad == ("p", "a", "t", "a")
    assert ch_bad == []
    assert len(errs) == 1

    with pytest.raises(ValueError, match="must contain '>'"):
        _apply_dsl_rule_to_tokens(
            ("p", "a", "t", "a"),
            "not a valid rule without arrow",
            "substitute",
            catalog,
            raise_on_parse_error=True,
        )


def test_cr3_evaluate_branch_rules_axis_reports_unparseable_inferred_rule(tmp_path) -> None:
    """`evaluate_branch_rules_axis` records unparseable DSL rules in `unparseable_rule_errors` without regex fallback."""
    from tests.workbench.test_wordlist_input_and_synthphylo_eval import (
        _build_synthetic_blind_bundle_for_eval,
    )
    from cognate_reconstruction.evaluation.synthphylo_rules import (
        InferredBranchRule,
        evaluate_branch_rules_axis,
    )
    from cognate_reconstruction.ingestion.synthphylo import load_synthphylo_truth_bundle

    bundle_root = _build_synthetic_blind_bundle_for_eval(tmp_path / "SYNTH_UNPARSEABLE_TEST")
    truth = load_synthphylo_truth_bundle(bundle_root)
    res = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=(
            InferredBranchRule(
                rule_id="rBad",
                parent_id="Root",
                child_id="Proto_West",
                step_order=0,
                dsl="$UNKNOWN_CLASS > {f, v}",
            ),
        ),
        branch_to_true_path={("Root", "Proto_West"): ("N_Root->N_West",)},
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N_Root", "Proto_West": "N_West"},
        forward_leaf_predictions={},
    )
    assert "Root->Proto_West:rBad" in res.unparseable_rule_errors
    assert res.rule_extension_overall.true_positives == 0
    assert res.rule_extension_overall.false_positives == 1
