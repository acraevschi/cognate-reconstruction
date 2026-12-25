"""Iteration-11 cross-repo SynthPhylo prosody, tonal, feature & evaluator parity tests (CR-B1..B4).

Direct differential verification against ``conlang_cognate_generation`` plus
bundle-level cascade replay over ``SYNTH_V12_FAM_01..07`` covering:
- CR-B1: Deterministic stress init/resync (initial, penultimate, final, weight_sensitive),
  safe lexical/none handling, compound primary (``ˈ``) vs secondary (``ˌ``) stress
  (rightmost head for ``final``, leftmost otherwise), ``compound_boundary_opaque`` /
  ``affix_boundary_transparent`` domain splitting, ``@stressed`` matching ``ˌ``, and
  evaluator ``node_stress_systems`` + chronological ``prosody_shift`` replay.
- CR-B2: ``citation_extension_triples`` / ``citation_affected_concept_ids`` scoping,
  0-citation-hit unobservable rule exclusion + ``n_truth_rules_unobservable_in_scope``,
  and seamless legacy ``None`` fallback across direct & polytomy paths.
- CR-B3: Long & mid nasal vowels in ``_SYNTHESIS_POOL`` + compositional ``±nasal`` delta
  (``h eː n -> h ẽː`` with ``candidate_inventory=None``), legacy ``parse_rule`` ``@``
  modifier rejection, and opt-in ``compound_boundary_opaque`` in legacy ``RuleEngine``.
- CR-B4: Full autosegmental nucleus-docked tonal execution (``DELETE`` floating-tone
  redocking, ``EPENTHESIS`` / C-deletion tonal resyllabification, ``Cə-`` minor
  presyllable neutrality, checked Pass-3 crowding & ``checked_opening_map`` /
  ``checked_opening_chao_map`` reopening, Meeussen & right-dominant sandhi,
  ``TONOGENESIS_CODA`` ``& AFFIX_TONE:=toneless``, ``REGISTROGENESIS_ONSET``
  ``& TONE_SPLIT_H/L``, lossless ``FormAnalysis`` remap, and zero atonal overhead).
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import unicodedata

import pytest

from cognate_reconstruction.evaluation.synthphylo_eval import (
    _evaluate_branch_rules_with_chains,
)
from cognate_reconstruction.evaluation.synthphylo_rules import (
    InferredBranchRule,
    _apply_dsl_rule_to_tokens,
    _resolve_branch_tone_constraint_config,
    evaluate_branch_rules_axis,
)
from cognate_reconstruction.ingestion.synthphylo import (
    SynthPhyloBranchRule,
    SynthPhyloMorphemeSlice,
    SynthPhyloProtoForm,
    SynthPhyloRuleExtensionRecord,
    SynthPhyloRuleExtensions,
    SynthPhyloSimulationEvent,
    load_synthphylo_truth_bundle,
)
from cognate_reconstruction.phonology.features import (
    _SYNTHESIS_POOL,
    apply_feature_delta,
    is_tone_token,
    parse_bipa_segment,
    strip_stress_from_segments,
)
from cognate_reconstruction.phonology.prosody import (
    SyllableGrammar,
    analyze_prosodic_word,
)
from cognate_reconstruction.phonology.tonal import (
    ToneConstraintConfig,
    is_chao_tone_token,
)
from cognate_reconstruction.rules.engine import RuleEngine
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.rules.parser import parse_environment, parse_rule
from cognate_reconstruction.schemas.evidence import EvidencePiece, FormAnalysis
from cognate_reconstruction.schemas.forward import ForwardRuleOperation
from cognate_reconstruction.schemas.lexicon import LexicalForm

_V12_AUDIT_ROOT = Path("/Users/acraev/Work/cognate-reconstruction/runs/synthphylo_v12_audit")
_SYNTHPHYLO_SRC_CANDIDATES = (
    Path("/Users/acraev/Work/conlang_cognate_generation/src"),
    Path(__file__).resolve().parents[3] / "conlang_cognate_generation" / "src",
)


def _import_synthphylo():
    """Import SynthPhylo reference modules when available in this environment."""
    for cand in _SYNTHPHYLO_SRC_CANDIDATES:
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    try:
        from conlang_cognate_generation.export import cldf_writer as sp_cldf
        from conlang_cognate_generation.phonology import inventory as sp_inv
        from conlang_cognate_generation.phonology import prosody as sp_pros
        from conlang_cognate_generation.phonology import rules as sp_rules
        from conlang_cognate_generation.phonology import syllable as sp_syl
        from conlang_cognate_generation.schemas import common as sp_common
        from conlang_cognate_generation.schemas import config as sp_cfg
        from conlang_cognate_generation.schemas import word_state as sp_ws

        return sp_cldf, sp_inv, sp_pros, sp_rules, sp_syl, sp_common, sp_cfg, sp_ws
    except ImportError:
        return None


def _build_sp_wordform(
    sp_ws,
    sp_pros,
    sp_syl,
    chunks: list[tuple[str, str, list[str], str | None]],
    *,
    boundaries_between: list[str] = (),
    tone_map: dict[str, str] | None = None,
    grammar=None,
    stress_system: str = "none",
    max_targets: int = 3,
):
    """Build a SynthPhylo ``WordForm`` from ``[(morph_id, role_str, syms, chao_or_None_per_vowel)]``."""
    role_map = {
        "root": sp_ws.MorphRole.ROOT,
        "prefix": sp_ws.MorphRole.PREFIX,
        "suffix": sp_ws.MorphRole.SUFFIX,
        "compound_stem": sp_ws.MorphRole.COMPOUND_STEM,
    }
    slots = []
    morphs = []
    boundaries = []
    tones = []
    tmap = tone_map or {}
    rev_tmap = {v: k for k, v in tmap.items()}
    s_idx = 0
    for c_i, (mid, r_str, syms, chunk_tones) in enumerate(chunks):
        morphs.append(
            sp_ws.Morph(morph_id=mid, etymon_id=f"ETY_{mid}", role=role_map[r_str])
        )
        v_cursor = 0
        for sym in syms:
            sid = f"s{s_idx}"
            slots.append(sp_ws.SegSlot(slot_id=sid, symbol=sym, morph_id=mid))
            if parse_bipa_segment(sym).features["syllabic"] == "+":
                chao = None
                if isinstance(chunk_tones, (list, tuple)) and v_cursor < len(chunk_tones):
                    chao = chunk_tones[v_cursor]
                elif isinstance(chunk_tones, str) and v_cursor == 0:
                    chao = chunk_tones
                v_cursor += 1
                if chao:
                    cat = rev_tmap.get(chao, "A")
                    tones.append(
                        sp_ws.ToneAuto(
                            tone_id=f"t_{sid}",
                            targets=sp_pros.chao_to_targets(chao, max_targets=max_targets),
                            docked_nucleus_slot_id=sid,
                            surface_chao=chao,
                            tone_category=cat,
                        )
                    )
            s_idx += 1
        if c_i < len(boundaries_between):
            boundaries.append(
                sp_ws.BoundarySlot(
                    boundary_id=f"b{c_i}",
                    symbol=boundaries_between[c_i],
                    after_slot_index=s_idx - 1,
                    left_morph_id=mid,
                    right_morph_id=chunks[c_i + 1][0],
                )
            )
    wf = sp_ws.WordForm(
        form_id="F0",
        variety_id="V0",
        concept_id="C0",
        etymon_id="ETY_0",
        slots=tuple(slots),
        morphs=tuple(morphs),
        boundaries=tuple(boundaries),
        tones=tuple(tones),
    )
    return sp_syl.syllabify_word(wf, grammar=grammar, stress_system=stress_system)


# ---------------------------------------------------------------------------
# 1. CR-B1: Deterministic Stress Init/Resync & Compound Primary (ˈ) / Secondary (ˌ)
# ---------------------------------------------------------------------------


def test_cr_b1_deterministic_stress_init_resync_lexical_and_compound_secondary() -> None:
    """Verify all 4 deterministic policies, safe lexical/none no-ops, compound ˈ/ˌ, and domain flags."""
    eng = ForwardRuleEngine()

    # Safe lexical & none paths in _apply_stress_policy_to_segments (no assert-crash!)
    lex_toks = ("p", "a", "t", "ˈa", "k", "a")
    assert eng._apply_stress_policy_to_segments(lex_toks, "lexical") == lex_toks
    assert eng._apply_stress_policy_to_segments(("p", "a", "t", "a"), "lexical") == (
        "p", "a", "t", "a"
    )
    assert eng._apply_stress_policy_to_segments(lex_toks, "none") == (
        "p", "a", "t", "a", "k", "a"
    )
    with pytest.raises(ValueError, match="Unsupported stress policy"):
        eng._apply_stress_policy_to_segments(lex_toks, "antepenultimate")

    # Compound primary (ˈ) vs secondary (ˌ): rightmost head for `final`, leftmost otherwise!
    cmpd = ("t", "j", "o", "d", "²¹", "+", "l", "w", "a", "⁵⁵")
    assert eng._apply_stress_policy_to_segments(cmpd, "penultimate") == (
        "t", "j", "ˈo", "d", "²¹", "+", "l", "w", "ˌa", "⁵⁵"
    )
    assert eng._apply_stress_policy_to_segments(cmpd, "initial") == (
        "t", "j", "ˈo", "d", "²¹", "+", "l", "w", "ˌa", "⁵⁵"
    )
    assert eng._apply_stress_policy_to_segments(cmpd, "weight_sensitive") == (
        "t", "j", "ˈo", "d", "²¹", "+", "l", "w", "ˌa", "⁵⁵"
    )
    assert eng._apply_stress_policy_to_segments(cmpd, "final") == (
        "t", "j", "ˌo", "d", "²¹", "+", "l", "w", "ˈa", "⁵⁵"
    )

    # Multi-syllable final-stress compound: rightmost domain gets ˈ, left domain gets ˌ
    fin_cmpd = ("b", "e", "d", "a", "m", "+", "j", "e", "ʔ", "a")
    marked_fin = eng._apply_stress_policy_to_segments(fin_cmpd, "final")
    assert marked_fin == ("b", "e", "d", "ˌa", "m", "+", "j", "e", "ʔ", "ˈa")
    # `@stressed` MUST match BOTH ˈ and ˌ nuclei!
    pw_fin = analyze_prosodic_word(marked_fin)
    assert [s.stressed for s in pw_fin.syllables] == [False, True, False, True]
    r_raise_st = eng.parse("a > æ / _ @stressed", rule_id="R_ST")
    assert eng.apply_rule(r_raise_st, marked_fin).output_segments == (
        "b", "e", "d", "ˌæ", "m", "+", "j", "e", "ʔ", "ˈæ"
    )

    # `compound_boundary_opaque=False` merges '+' into one stress domain;
    # `affix_boundary_transparent=False` splits '-' into separate stress domains!
    assert eng._apply_stress_policy_to_segments(
        ("p", "a", "+", "t", "a"),
        "initial",
        syllable_grammar=SyllableGrammar(compound_boundary_opaque=False),
    ) == ("p", "ˈa", "+", "t", "a")
    assert eng._apply_stress_policy_to_segments(
        ("p", "a", "-", "t", "a"),
        "initial",
        syllable_grammar=SyllableGrammar(affix_boundary_transparent=False),
    ) == ("p", "ˈa", "-", "t", "ˌa")
    assert eng._apply_stress_policy_to_segments(
        ("p", "a", "-", "t", "a"),
        "final",
        syllable_grammar=SyllableGrammar(affix_boundary_transparent=False),
    ) == ("p", "ˌa", "-", "t", "ˈa")

    # Cascade init & post-rule resync across ALL 4 deterministic policies (not just weight_sensitive!):
    # Penultimate: apocope shifts penult leftward (`k a t ˈa n a -> k ˈa t a n`), then `@stressed` fires on syl 0!
    r_apoc = eng.parse("a > Ø / $VOWEL $CONSONANT _ @unstressed #", rule_id="APOC")
    r_len_st = eng.parse("a > aː / _ @stressed", rule_id="LEN_ST")
    tr_pen = eng.apply_cascade(
        (r_apoc, r_len_st),
        ("k", "a", "t", "a", "n", "a"),
        active_stress_policy="penultimate",
    )
    assert tr_pen.steps[0].output_segments == ("k", "ˈa", "t", "a", "n")
    assert tr_pen.predicted_segments == ("k", "ˈaː", "t", "a", "n")

    # Final: apocope shifts final leftward (`p a t ˈa -> p ˈa t`) -> lengthens `a` -> `p ˈaː t`
    r_apoc_any = eng.parse("o > Ø / _ #", rule_id="APOC_O")
    tr_fin = eng.apply_cascade(
        (r_apoc_any, r_len_st),
        ("p", "a", "t", "o"),
        active_stress_policy="final",
    )
    assert tr_fin.steps[0].output_segments == ("p", "ˈa", "t")
    assert tr_fin.predicted_segments == ("p", "ˈaː", "t")

    # Initial: prothesis shifts initial leftward (`t a -> e t a` -> `ˈe t a`)!
    r_proth = eng.parse("Ø > e / # _ t", rule_id="PROTH")
    tr_init = eng.apply_cascade(
        (r_proth,),
        ("t", "a", "k", "a"),
        active_stress_policy="initial",
    )
    assert tr_init.predicted_segments == ("ˈe", "t", "a", "k", "a")

    # Lexical policy in apply_cascade: preserves existing marks and NEVER overwrites!
    r_p_f = eng.parse("p > f", rule_id="PF")
    tr_lex = eng.apply_cascade(
        (r_p_f,),
        ("p", "a", "t", "ˈa"),
        active_stress_policy="lexical",
    )
    assert tr_lex.predicted_segments == ("f", "a", "t", "ˈa")

    # Differential comparison vs SynthPhylo cldf_writer.apply_stress_mark_to_form_tokens!
    sp = _import_synthphylo()
    if sp is not None:
        sp_cldf, _sp_inv, sp_pros, _sp_rules, sp_syl, _sp_common, _sp_cfg, sp_ws = sp
        for policy in ("initial", "penultimate", "final", "weight_sensitive"):
            wf = _build_sp_wordform(
                sp_ws,
                sp_pros,
                sp_syl,
                [
                    ("m0", "compound_stem", ["b", "e", "d", "a", "m"], None),
                    ("m1", "root", ["j", "e", "ʔ", "a"], None),
                ],
                boundaries_between=["+"],
                grammar=sp_syl.SyllabificationGrammar(max_onset=2, max_coda=2),
                stress_system=policy,
            )
            sp_marked = sp_cldf.apply_stress_mark_to_form_tokens(
                wf, transcribe_stress=True, stress_system=policy
            )
            cr_marked = eng._apply_stress_policy_to_segments(
                ("b", "e", "d", "a", "m", "+", "j", "e", "ʔ", "a"),
                policy,
                syllable_grammar=SyllableGrammar(max_onset=2, max_coda=2),
            )
            assert cr_marked == sp_marked, f"Compound stress mismatch for {policy}: {cr_marked} vs {sp_marked}"


# ---------------------------------------------------------------------------
# 2. CR-B3: Long Nasal Vowels & Legacy RuleParser / RuleEngine Guards
# ---------------------------------------------------------------------------


def test_cr_b3_long_nasal_vowels_and_legacy_parser_engine_guards() -> None:
    """Verify BIPA long/mid nasal synthesis (`h eː n -> h ẽː`), legacy `@` rejection, and opt-in `+`."""
    # All expected BIPA long & mid nasal vowels are present in _SYNTHESIS_POOL and recognized!
    expected_nasals = (
        "ãː", "ẽː", "ĩː", "õː", "ũː",
        "ɛ̃", "ɛ̃ː", "ɔ̃", "ɔ̃ː", "œ̃", "œ̃ː",
        "ɑ̃", "ɑ̃ː", "ỹ", "ỹː", "ɯ̃", "ɯ̃ː", "ə̃", "ə̃ː",
    )
    pool_set = set(_SYNTHESIS_POOL)
    for nv in expected_nasals:
        nv_nfc = unicodedata.normalize("NFC", nv)
        assert nv_nfc in pool_set, f"{nv_nfc!r} missing from _SYNTHESIS_POOL"
        p = parse_bipa_segment(nv_nfc)
        assert p.features["syllabic"] == "+"
        assert p.features["nasal"] == "+"
        if "ː" in nv_nfc:
            assert p.features["long"] == "+"

    # Compositional apply_feature_delta with candidate_inventory=None!
    assert apply_feature_delta("eː", ["+nasal"], candidate_inventory=None) == unicodedata.normalize("NFC", "ẽː")
    assert apply_feature_delta("aː", ["+nasal"], candidate_inventory=None) == unicodedata.normalize("NFC", "ãː")
    assert apply_feature_delta("ɛː", ["+nasal"], candidate_inventory=None) == unicodedata.normalize("NFC", "ɛ̃ː")
    assert apply_feature_delta("ˈeː", ["+nasal"], candidate_inventory=None) == unicodedata.normalize("NFC", "ˈẽː")
    assert apply_feature_delta("ẽː", ["-nasal"], candidate_inventory=None) == "eː"
    assert apply_feature_delta("ˈɛ̃ː", ["-nasal"], candidate_inventory=None) == "ˈɛː"

    # FAM_03 regression: `h eː n` under `[-nasal, +syllabic] $NASAL > \1[+nasal] / _ #` -> `h ẽː`!
    bare_eng = ForwardRuleEngine(candidate_inventory=None)
    r_nas = bare_eng.parse(
        "[-nasal, +syllabic] $NASAL > \\1[+nasal] / _ #",
        operation=ForwardRuleOperation.COALESCE,
        rule_id="NAS_COAL",
    )
    step = bare_eng.apply_rule(r_nas, ("h", "eː", "n"))
    assert step.applied is True
    assert step.output_segments == ("h", unicodedata.normalize("NFC", "ẽː"))

    # Legacy parser rejects @... prosodic modifiers cleanly instead of treating as literals!
    for bad_rule in (
        "a > o / _ @stressed",
        "t > d / _ @unstressed",
        "b > p / _ @onset",
        "k > Ø / _ @coda",
        "@stressed:a > o",
    ):
        with pytest.raises(ValueError, match="prosodic modifier"):
            parse_rule(bad_rule)
    with pytest.raises(ValueError, match="prosodic modifier"):
        parse_environment("_ @stressed")

    # Legacy RuleEngine: `+` is transparent by default (backward compatible), opaque ONLY when opted in!
    r_fin = parse_rule("t > d / _ #")
    r_init = parse_rule("k > g / # _")
    cmpd_form = LexicalForm(
        form_id="F1",
        variety_id="L1",
        concept_id="C1",
        segments=("p", "a", "t", "+", "k", "a"),
    )
    default_eng = RuleEngine()
    assert default_eng.apply_rule(r_fin, [cmpd_form]).results[0].output_segments == (
        "p", "a", "t", "+", "k", "a"
    )
    assert default_eng.apply_rule(r_init, [cmpd_form]).results[0].output_segments == (
        "p", "a", "t", "+", "k", "a"
    )
    opaque_eng = RuleEngine(compound_boundary_opaque=True)
    assert opaque_eng.apply_rule(r_fin, [cmpd_form]).results[0].output_segments == (
        "p", "a", "d", "+", "k", "a"
    )
    assert opaque_eng.apply_rule(r_init, [cmpd_form]).results[0].output_segments == (
        "p", "a", "t", "+", "g", "a"
    )


# ---------------------------------------------------------------------------
# 3. CR-B4: Direct Differential Tests vs SynthPhylo Tonal Execution
# ---------------------------------------------------------------------------


def test_cr_b4_differential_parity_vs_synthphylo_tonal_rules() -> None:
    """Direct differential checks against SynthPhylo for FAM_02, FAM_03, and FAM_04 tonal ops."""
    sp = _import_synthphylo()
    if sp is None:
        pytest.skip("conlang_cognate_generation not importable in this environment")
    _sp_cldf, sp_inv, sp_pros, sp_rules, sp_syl, sp_common, sp_cfg, sp_ws = sp

    # --- Case 1: FAM_02 Vowel-delete floating-tone redock + checked Pass-3 + Meeussen ---
    fam02_tmap = {"H": "⁵⁵", "HL": "⁵¹", "L": "²¹", "LH": "¹⁵"}
    fam02_inv = sp_inv.PhonemeInventory(
        consonants=("p", "t", "k", "f", "m", "n", "l", "r", "w", "j", "s", "ʔ"),
        vowels=("a", "ɐ", "e", "ə", "i", "u"),
        is_tonal=True,
        tone_regime=sp_common.ToneRegime.SIMPLE,
        tone_domain=sp_common.ToneDomain.WORD_MELODY,
        tone_categories=("H", "HL", "L", "LH"),
        tone_realization_map=fam02_tmap,
        affix_tone_policy=sp_common.AffixTonePolicy.TONELESS,
        sandhi_regime=sp_common.SandhiRegime.MEEUSSEN_LEFT,
    )
    fam02_sp_gram = sp_syl.SyllabificationGrammar(max_onset=2, max_coda=1, allow_medial_glide=True)
    fam02_cr_gram = SyllableGrammar(max_onset=2, max_coda=1, allow_medial_glide=True)
    fam02_sp_pcfg = sp_cfg.ProsodyToneConfig(
        stress_system="penultimate",
        max_targets_per_tbu=3,
        float_dock_direction="left",
        keep_reduced_presyllables_toneless=True,
        enforce_contour_crowding_simplification=True,
        enforce_ocp_and_sandhi=True,
    )
    fam02_cr_tcfg = {
        "float_dock_direction": "left",
        "max_targets_per_tbu": 3,
        "affix_tone_policy": "toneless",
        "sandhi_regime": "meeussen_left",
        "allow_contour_on_checked": False,
        "minor_presyllable_neutral": True,
        "tone_domain": "word_melody",
        "tone_regime": "simple",
    }
    eng02 = ForwardRuleEngine(
        syllable_grammar=fam02_cr_gram,
        tone_inventory=fam02_tmap,
        tone_constraint_config=fam02_cr_tcfg,
    )

    # 1a. FAM_02 N00->N01 CONCEPT_033: `k u ⁵⁵ f i ²¹ t a ⁵⁵` + apocope -> `k u ⁵⁵ f i t ²¹` (checked cap=1!)
    wf_c33 = _build_sp_wordform(
        sp_ws, sp_pros, sp_syl,
        [("r0", "root", ["k", "u", "f", "i", "t", "a"], ["⁵⁵", "²¹", "⁵⁵"])],
        tone_map=fam02_tmap, grammar=fam02_sp_gram, stress_system="penultimate",
    )
    sp_r_apoc = sp_rules.ExecutableSoundRule(
        rule_id="R_APOC",
        rule_family=sp_rules.RuleFamily.DELETION_EPENTHESIS,
        operation=sp_rules.RuleOperation.DELETE,
        target_predicate={"syllabic": "+", "long": "-"},
        left_context_predicate={"syllabic": "-"},
        syllable_position="word_final",
    )
    sp_c33_out, _, _ = sp_rules.apply_rule_to_form(
        wf_c33, sp_r_apoc, grammar=fam02_sp_gram, prosody_cfg=fam02_sp_pcfg,
        tone_map=fam02_tmap, inventory=fam02_inv,
    )
    sp_c33_out, _ = sp_pros.apply_intraword_tone_constraints(
        sp_c33_out, fam02_inv, fam02_sp_pcfg, grammar=fam02_sp_gram
    )
    cr_r_apoc = eng02.parse("[-long, +syllabic] > Ø / $VOWEL $CONSONANT _ @unstressed #", rule_id="R_APOC")
    cr_c33_tr = eng02.apply_cascade((cr_r_apoc,), wf_c33.serialize_tokens(), active_stress_policy="penultimate")
    assert strip_stress_from_segments(cr_c33_tr.predicted_segments) == sp_c33_out.serialize_tokens()
    assert strip_stress_from_segments(cr_c33_tr.predicted_segments) == ("k", "u", "⁵⁵", "f", "i", "t", "²¹")

    # 1b. FAM_02 N01->N02 CONCEPT_044: `m ɐ ²¹ l ɐ ⁵⁵ r a ²¹ l a ⁵⁵ - ʔ` + syncope -> `m ɐ ²¹ l ɐ r ⁵¹ l a ²¹ - ʔ` (redock HL + Meeussen!)
    wf_c44 = _build_sp_wordform(
        sp_ws, sp_pros, sp_syl,
        [("r0", "root", ["m", "ɐ", "l", "ɐ", "r", "a", "l", "a"], ["²¹", "⁵⁵", "²¹", "⁵⁵"]), ("s1", "suffix", ["ʔ"], None)],
        boundaries_between=["-"],
        tone_map=fam02_tmap, grammar=fam02_sp_gram, stress_system="weight_sensitive",
    )
    sp_r_sync = sp_rules.ExecutableSoundRule(
        rule_id="R_SYNC",
        rule_family=sp_rules.RuleFamily.DELETION_EPENTHESIS,
        operation=sp_rules.RuleOperation.DELETE,
        target_predicate={},
        target_symbols=("a",),
        left_context_predicate={"syllabic": "-"},
        right_context_predicate={"syllabic": "-"},
        syllable_position="unstressed",
    )
    sp_pcfg_ws = fam02_sp_pcfg.model_copy(update={"stress_system": "weight_sensitive"})
    sp_c44_out, _, _ = sp_rules.apply_rule_to_form(
        wf_c44, sp_r_sync, grammar=fam02_sp_gram, prosody_cfg=sp_pcfg_ws,
        tone_map=fam02_tmap, inventory=fam02_inv,
    )
    sp_c44_out, _ = sp_pros.apply_intraword_tone_constraints(
        sp_c44_out, fam02_inv, sp_pcfg_ws, grammar=fam02_sp_gram
    )
    cr_r_sync = eng02.parse("a > Ø / $VOWEL[@stressed] $CONSONANT _ $CONSONANT $VOWEL @unstressed", rule_id="R_SYNC")
    cr_c44_tr = eng02.apply_cascade((cr_r_sync,), wf_c44.serialize_tokens(), active_stress_policy="weight_sensitive")
    assert strip_stress_from_segments(cr_c44_tr.predicted_segments) == sp_c44_out.serialize_tokens()
    assert strip_stress_from_segments(cr_c44_tr.predicted_segments) == (
        "m", "ɐ", "²¹", "l", "ɐ", "r", "⁵¹", "l", "a", "²¹", "-", "ʔ"
    )

    # 1c. FAM_02 N00->N05 CONCEPT_014: `k e ²¹ r u ⁵⁵ ʔ i t ²¹` + `e > ə` -> `k ə r u ⁵⁵ ʔ i t ²¹` (Cə- minor presyllable neutrality!)
    wf_c14 = _build_sp_wordform(
        sp_ws, sp_pros, sp_syl,
        [("r0", "root", ["k", "e", "r", "u", "ʔ", "i", "t"], ["²¹", "⁵⁵", "²¹"])],
        tone_map=fam02_tmap, grammar=fam02_sp_gram, stress_system="penultimate",
    )
    sp_r_schwa = sp_rules.ExecutableSoundRule(
        rule_id="R_SCHWA",
        rule_family=sp_rules.RuleFamily.VOWEL_SHIFT,
        operation=sp_rules.RuleOperation.SUBSTITUTE,
        target_predicate={},
        explicit_mapping={"e": "ə"},
    )
    sp_c14_out, _, _ = sp_rules.apply_rule_to_form(
        wf_c14, sp_r_schwa, grammar=fam02_sp_gram, prosody_cfg=fam02_sp_pcfg,
        tone_map=fam02_tmap, inventory=fam02_inv,
    )
    sp_c14_out, _ = sp_pros.apply_intraword_tone_constraints(
        sp_c14_out, fam02_inv, fam02_sp_pcfg, grammar=fam02_sp_gram
    )
    cr_c14_tr = eng02.apply_cascade((eng02.parse("e > ə", rule_id="R_SCHWA"),), wf_c14.serialize_tokens(), active_stress_policy="penultimate")
    assert strip_stress_from_segments(cr_c14_tr.predicted_segments) == sp_c14_out.serialize_tokens()
    assert strip_stress_from_segments(cr_c14_tr.predicted_segments) == ("k", "ə", "r", "u", "⁵⁵", "ʔ", "i", "t", "²¹")

    # 1d. FAM_02 N04->L05 CONCEPT_021: `j u ⁵⁵ w u l ²¹ s l ɐ ²¹` + epenthesis -> `j u ⁵⁵ w u ²¹ l e s e l ɐ ²¹`!
    wf_c21 = _build_sp_wordform(
        sp_ws, sp_pros, sp_syl,
        [("r0", "root", ["j", "u", "w", "u", "l", "s", "l", "ɐ"], ["⁵⁵", "²¹", "²¹"])],
        tone_map=fam02_tmap, grammar=fam02_sp_gram, stress_system="penultimate",
    )
    sp_r_ep = sp_rules.ExecutableSoundRule(
        rule_id="R_EP",
        rule_family=sp_rules.RuleFamily.DELETION_EPENTHESIS,
        operation=sp_rules.RuleOperation.EPENTHESIS,
        target_predicate={"syllabic": "-"},
        right_context_predicate={"syllabic": "-"},
        insert_symbol="e",
        insert_side="after",
    )
    sp_c21_out, _, _ = sp_rules.apply_rule_to_form(
        wf_c21, sp_r_ep, grammar=fam02_sp_gram, prosody_cfg=fam02_sp_pcfg,
        tone_map=fam02_tmap, inventory=fam02_inv,
    )
    sp_c21_out, _ = sp_pros.apply_intraword_tone_constraints(
        sp_c21_out, fam02_inv, fam02_sp_pcfg, grammar=fam02_sp_gram
    )
    cr_r_ep = eng02.parse("Ø > e / $CONSONANT _ $CONSONANT", rule_id="R_EP")
    cr_c21_tr = eng02.apply_cascade((cr_r_ep,), wf_c21.serialize_tokens(), active_stress_policy="penultimate")
    assert strip_stress_from_segments(cr_c21_tr.predicted_segments) == sp_c21_out.serialize_tokens()
    assert strip_stress_from_segments(cr_c21_tr.predicted_segments) == (
        "j", "u", "⁵⁵", "w", "u", "²¹", "l", "e", "s", "e", "l", "ɐ", "²¹"
    )

    # 1e. C-deletion tonal resyllabification (`m i ⁵⁵ n i s ²¹ t r e ²¹` + `t > Ø` -> `m i ⁵⁵ n i ²¹ s r e ²¹`)
    bare_eng = ForwardRuleEngine()
    r_del_t = bare_eng.parse("t > Ø / $CONSONANT _ $CONSONANT", rule_id="DEL_T")
    s_cdel = bare_eng.apply_rule(r_del_t, ("m", "i", "⁵⁵", "n", "i", "s", "²¹", "t", "r", "e", "²¹"))
    assert s_cdel.output_segments == ("m", "i", "⁵⁵", "n", "i", "²¹", "s", "r", "e", "²¹")

    # 1f. Blind solver (`tone_constraint_config=None`): vowel deletion STILL redocks left without double tones!
    r_del_u = bare_eng.parse("u > Ø / _ #", rule_id="DEL_U")
    s_blind_del = bare_eng.apply_rule(r_del_u, ("n", "u", "⁵⁵", "f", "u", "²¹", "f", "u", "²¹"))
    assert s_blind_del.output_segments == ("n", "u", "⁵⁵", "f", "u", "f", "²¹")

    # --- Case 2: FAM_03 TONOGENESIS_CODA with & AFFIX_TONE:=toneless ---
    wf_aff = _build_sp_wordform(
        sp_ws, sp_pros, sp_syl,
        [("r0", "root", ["r", "a", "t"], None), ("s1", "suffix", ["u", "ʔ"], None)],
        boundaries_between=["-"],
        grammar=sp_syl.SyllabificationGrammar(max_onset=1, max_coda=1),
        stress_system="weight_sensitive",
    )
    sp_tono_pcfg = sp_cfg.ProsodyToneConfig(stress_system="weight_sensitive", max_targets_per_tbu=2)
    sp_aff_out, _, _ = sp_pros.apply_coda_tonogenesis_to_form(
        wf_aff,
        tone_map={"H": "⁵⁵"},
        prosody_cfg=sp_tono_pcfg,
        grammar=sp_syl.SyllabificationGrammar(max_onset=1, max_coda=1),
        target_regime=sp_common.ToneRegime.SIMPLE,
        tone_domain=sp_common.ToneDomain.WORD_CULMINATIVE,
        affix_tone_policy=sp_common.AffixTonePolicy.TONELESS,
    )
    eng03 = ForwardRuleEngine(syllable_grammar=SyllableGrammar(max_onset=1, max_coda=1))
    r_tono_aff = eng03.parse(
        "TONOGENESIS_CODA: {ʔ, h} > Ø / _ @coda[max_onset=1] & TONE:=⁵⁵ & AFFIX_TONE:=toneless",
        rule_id="TONO_AFF",
    )
    assert r_tono_aff.affix_tone_policy == "toneless"
    # Also supports bracketed `[affix_tone=toneless]` syntax!
    r_tono_aff_br = eng03.parse(
        "TONOGENESIS_CODA: {ʔ, h} > Ø / _ @coda[max_onset=1] & TONE:=⁵⁵ [affix_tone=toneless]",
        rule_id="TONO_AFF_BR",
    )
    assert r_tono_aff_br.affix_tone_policy == "toneless"
    assert eng03.apply_rule(r_tono_aff, wf_aff.serialize_tokens()).output_segments == sp_aff_out.serialize_tokens()
    assert eng03.apply_rule(r_tono_aff, wf_aff.serialize_tokens()).output_segments == ("r", "a", "t", "-", "u")
    # Root syllable with coda ʔ STILL receives ⁵⁵!
    assert eng03.apply_rule(r_tono_aff, ("k", "a", "ʔ")).output_segments == ("k", "a", "⁵⁵")

    # --- Case 3: FAM_04 REGISTROGENESIS_ONSET with & TONE_SPLIT_H/L + checked coda reopening ---
    n00_tmap = {"A": "⁵⁵", "B": "²¹³", "C": "¹³", "D": "⁴⁴"}
    n01_tmap = {
        "A1": "³⁵", "A2": "²¹", "B1": "⁴⁴", "B2": "¹¹",
        "C1": "⁵¹", "C2": "³¹", "D1": "⁵⁵", "D2": "²²",
    }
    fam04_inv_pre = sp_inv.PhonemeInventory(
        consonants=("p", "b", "t", "d", "k", "g", "pʰ", "tʰ", "kʰ", "s", "z", "ɸ", "β", "m", "n", "ŋ", "r", "l", "ʔ"),
        vowels=("a", "e", "i", "o", "u"),
        is_tonal=True,
        tone_regime=sp_common.ToneRegime.COMPLEX,
        tone_domain=sp_common.ToneDomain.OMNISYLLABIC_CONTOUR,
        tone_categories=("A", "B", "C", "D"),
        tone_realization_map=n00_tmap,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
        affix_tone_policy=sp_common.AffixTonePolicy.TONELESS,
        sandhi_regime=sp_common.SandhiRegime.RIGHT_DOMINANT,
    )
    fam04_inv_post = sp_inv.PhonemeInventory(
        consonants=fam04_inv_pre.consonants,
        vowels=fam04_inv_pre.vowels,
        is_tonal=True,
        tone_regime=sp_common.ToneRegime.COMPLEX,
        tone_domain=sp_common.ToneDomain.OMNISYLLABIC_CONTOUR,
        tone_categories=tuple(n01_tmap.keys()),
        tone_realization_map=n01_tmap,
        checked_tone_categories=("D1", "D2"),
        checked_opening_map={"D1": "B1", "D2": "C2"},
        affix_tone_policy=sp_common.AffixTonePolicy.TONELESS,
        sandhi_regime=sp_common.SandhiRegime.RIGHT_DOMINANT,
    )
    fam04_pcfg = sp_cfg.ProsodyToneConfig(stress_system="none", max_targets_per_tbu=3)
    fam04_sp_gram = sp_syl.SyllabificationGrammar(max_onset=2, max_coda=1)
    fam04_cr_tcfg = {
        "float_dock_direction": "left",
        "max_targets_per_tbu": 3,
        "affix_tone_policy": "toneless",
        "sandhi_regime": "right_dominant",
        "allow_contour_on_checked": False,
        "minor_presyllable_neutral": True,
        "checked_tone_categories": ["D1", "D2"],
        "checked_opening_map": {"D1": "B1", "D2": "C2"},
        "tone_domain": "omnisyllabic_contour",
        "tone_regime": "complex",
    }
    eng04 = ForwardRuleEngine(
        syllable_grammar=SyllableGrammar(max_onset=2, max_coda=1),
        tone_inventory=n01_tmap,
        tone_constraint_config=fam04_cr_tcfg,
    )
    r_reg_split = eng04.parse(
        "REGISTROGENESIS_ONSET: {b, d, g, z, β} > {pʰ, tʰ, kʰ, s, ɸ} / _ @onset "
        "& TONE_SPLIT_H:={⁵⁵>³⁵, ²¹³>⁴⁴, ¹³>⁵¹, ⁴⁴@checked>⁵⁵} "
        "& TONE_SPLIT_L:={⁵⁵>²¹, ²¹³>¹¹, ¹³>³¹, ⁴⁴@checked>²²} & AFFIX_TONE:=toneless",
        rule_id="REG_SPLIT",
    )
    assert r_reg_split.operation == ForwardRuleOperation.REGISTROGENESIS_ONSET
    assert len(r_reg_split.tone_split_high) == 4
    assert len(r_reg_split.tone_split_low) == 4

    for syms, tones_in in (
        (["g", "a", "m", "a"], ["¹³", "⁵⁵"]),       # voiced obstruent + voiced sonorant -> both L
        (["t", "e", "t"], ["⁴⁴"]),                   # voiceless obstruent checked -> H checked
        (["m", "o", "k", "s", "i"], ["⁴⁴", "¹³"]),   # sonorant checked L + voiceless H
        (["e", "g", "a", "t"], ["¹³", "⁴⁴"]),        # zero onset H + voiced checked L
    ):
        wf_r = _build_sp_wordform(
            sp_ws, sp_pros, sp_syl,
            [("r0", "root", syms, tones_in)],
            tone_map=n00_tmap, grammar=fam04_sp_gram, stress_system="none",
        )
        sp_reg_out, _, _ = sp_pros.apply_onset_registrogenesis_to_form(
            wf_r,
            tone_map=n01_tmap,
            prosody_cfg=fam04_pcfg,
            grammar=fam04_sp_gram,
            aspirate_devoiced=True,
            target_regime=sp_common.ToneRegime.COMPLEX,
            inventory=fam04_inv_post,
            sandhi_regime=sp_common.SandhiRegime.RIGHT_DOMINANT,
        )
        cr_reg_step = eng04.apply_rule(r_reg_split, wf_r.serialize_tokens())
        assert cr_reg_step.output_segments == sp_reg_out.serialize_tokens()
        assert "L" not in cr_reg_step.output_segments

    # Toneless-to-tonal register split (`Ø>⁵⁵` / `Ø>²¹`) with `& AFFIX_TONE:=toneless`:
    r_reg_from_zero = bare_eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset "
        "& TONE_SPLIT_H:={Ø>⁵⁵} & TONE_SPLIT_L:={Ø>²¹} & AFFIX_TONE:=toneless",
        rule_id="REG_ZERO",
    )
    assert bare_eng.apply_rule(r_reg_from_zero, ("b", "a", "t", "a", "-", "k", "u")).output_segments == (
        "p", "a", "²¹", "t", "a", "⁵⁵", "-", "k", "u"
    )

    # Checked-tone reopening on stop-coda deletion (`t e t ⁵⁵` (D1) -> `t e ⁴⁴` (B1); `m o k ²²` (D2) -> `m o ³¹` (C2))!
    sp_r_del_stop = sp_rules.ExecutableSoundRule(
        rule_id="DEL_STOP",
        rule_family=sp_rules.RuleFamily.DELETION_EPENTHESIS,
        operation=sp_rules.RuleOperation.DELETE,
        target_predicate={},
        target_symbols=("t", "k"),
        syllable_position="word_final",
    )
    cr_r_del_stop = eng04.parse("{t, k} > Ø / _ #", rule_id="DEL_STOP")
    for syms, cat_chao, expected in (
        (["t", "e", "t"], ["⁵⁵"], ("t", "e", "⁴⁴")),
        (["m", "o", "k"], ["²²"], ("m", "o", "³¹")),
    ):
        wf_chk = _build_sp_wordform(
            sp_ws, sp_pros, sp_syl,
            [("r0", "root", syms, cat_chao)],
            tone_map=n01_tmap, grammar=fam04_sp_gram, stress_system="none",
        )
        sp_open_out, _, _ = sp_rules.apply_rule_to_form(
            wf_chk, sp_r_del_stop, grammar=fam04_sp_gram, prosody_cfg=fam04_pcfg,
            tone_map=n01_tmap, inventory=fam04_inv_post,
        )
        sp_open_out, _ = sp_pros.apply_intraword_tone_constraints(
            sp_open_out, fam04_inv_post, fam04_pcfg, grammar=fam04_sp_gram
        )
        cr_open_step = eng04.apply_rule(cr_r_del_stop, wf_chk.serialize_tokens())
        assert cr_open_step.output_segments == sp_open_out.serialize_tokens() == expected

    # Standalone `checked_opening_chao_map` (even without category tone_map!) also reopens cleanly!
    eng_chao_only = ForwardRuleEngine(
        tone_constraint_config={
            "checked_opening_chao_map": {"⁴⁴": "³⁵", "²²": "³¹"},
            "checked_chao_tones": ["⁴⁴", "²²"],
            "tone_domain": "omnisyllabic_contour",
            "tone_regime": "complex",
        }
    )
    assert eng_chao_only.apply_rule(
        eng_chao_only.parse("k > Ø / _ #", rule_id="DEL_K"),
        ("p", "a", "k", "⁴⁴"),
        tone_inventory=(),
    ).output_segments == ("p", "a", "³⁵")

    # Equipollent `omnisyllabic_contour` epenthesis docks default active tone (vs word_melody leaving toneless)!
    wf_omni_ep = _build_sp_wordform(
        sp_ws, sp_pros, sp_syl,
        [("r0", "root", ["p", "a", "k", "t", "a"], ["⁵¹", "³⁵"])],
        tone_map=n01_tmap, grammar=fam04_sp_gram, stress_system="none",
    )
    sp_omni_ep_out, _, _ = sp_rules.apply_rule_to_form(
        wf_omni_ep, sp_r_ep, grammar=fam04_sp_gram, prosody_cfg=fam04_pcfg,
        tone_map=n01_tmap, inventory=fam04_inv_post,
    )
    sp_omni_ep_out, _ = sp_pros.apply_intraword_tone_constraints(
        sp_omni_ep_out, fam04_inv_post, fam04_pcfg, grammar=fam04_sp_gram
    )
    cr_omni_ep = eng04.apply_rule(eng04.parse("Ø > e / $CONSONANT _ $CONSONANT", rule_id="EP_O"), wf_omni_ep.serialize_tokens())
    assert cr_omni_ep.output_segments == sp_omni_ep_out.serialize_tokens()

    # Lossless FormAnalysis index remapping holds across tonal DELETE, EPENTHESIS, SUBSTITUTE, REGISTROGENESIS!
    for segs, rule_obj, engine_obj in (
        (("k", "u", "⁵⁵", "f", "i", "²¹", "t", "a", "⁵⁵"), cr_r_apoc, eng02),
        (("j", "u", "⁵⁵", "w", "u", "l", "²¹", "s", "l", "ɐ", "²¹"), cr_r_ep, eng02),
        (("g", "a", "¹³", "m", "a", "⁵⁵"), r_reg_split, eng04),
    ):
        fa = FormAnalysis(
            pieces=(
                EvidencePiece(
                    unit_id="cog:stem",
                    cognate_set_id="stem",
                    kind="cognate",
                    segment_indices=tuple(range(len(segs))),
                ),
            ),
            claim="source",
        )
        st = engine_obj.apply_rule(rule_obj, segs, analysis=fa)
        assert st.applied is True
        assert st.remapped_analysis is not None
        st.remapped_analysis.validate_segments(len(st.output_segments))


# ---------------------------------------------------------------------------
# 4. CR-B2 & CR-B1 Evaluator: Citation Scope, Unobservable Exclusion & Prosody Replay
# ---------------------------------------------------------------------------


def test_cr_b2_and_b1_evaluator_citation_scope_unobservable_and_prosody_replay(tmp_path: Path) -> None:
    """Verify citation_extension_triples, n_truth_rules_unobservable_in_scope, legacy fallback, and stress init/prosody_shift."""
    from tests.workbench.test_wordlist_input_and_synthphylo_eval import (
        _build_synthetic_blind_bundle_for_eval,
    )

    bundle_root = _build_synthetic_blind_bundle_for_eval(tmp_path / "SYNTH_CR_B2")
    truth = load_synthphylo_truth_bundle(bundle_root)

    # Create two truth rules:
    # - R_CIT: fires on C1 in citation + C2/C3 in oblique-only cells -> citation_extension_triples has ONLY C1!
    # - R_OBLIQUE_ONLY: fired ONLY in oblique paradigm cells -> citation_extension_triples == () (unobservable in citation scope!)
    r_cit = SynthPhyloBranchRule(
        branch_id="N_Root->N_West",
        rule_id="R_CIT",
        step_order=0,
        time_from_root_ky=0.4,
        rule_family="lenition",
        operation="substitute",
        target_symbols=("p",),
        explicit_mapping={"p": "f"},
        dsl_projection="p > f",
        affected_form_count=3,
    )
    r_obl = SynthPhyloBranchRule(
        branch_id="N_Root->N_West",
        rule_id="R_OBLIQUE_ONLY",
        step_order=1,
        time_from_root_ky=0.8,
        rule_family="lenition",
        operation="substitute",
        target_symbols=("k",),
        explicit_mapping={"k": "x"},
        dsl_projection="k > x",
        affected_form_count=2,
    )
    rec_cit = SynthPhyloRuleExtensionRecord(
        branch_id="N_Root->N_West",
        rule_id="R_CIT",
        step_order=0,
        operation="substitute",
        affected_concept_ids=("C1", "C2", "C3"),
        extension_triples=(("C1", "p", "f"), ("C2", "p", "f"), ("C3", "p", "f")),
        citation_affected_concept_ids=("C1",),
        citation_extension_triples=(("C1", "p", "f"),),
    )
    rec_obl = SynthPhyloRuleExtensionRecord(
        branch_id="N_Root->N_West",
        rule_id="R_OBLIQUE_ONLY",
        step_order=1,
        operation="substitute",
        affected_concept_ids=("C2", "C3"),
        extension_triples=(("C2", "k", "x"), ("C3", "k", "x")),
        citation_affected_concept_ids=(),
        citation_extension_triples=(),
    )
    truth_cit = truth.model_copy(
        update={
            "branch_rules": truth.branch_rules.model_copy(update={"rules": (r_cit, r_obl)}),
            "rule_extensions": SynthPhyloRuleExtensions(
                schema_version="synthphylo-truth-v1.1",
                family_id=truth.family_id,
                dataset_id=truth.family_id,
                rule_extensions=(rec_cit, rec_obl),
            ),
        }
    )

    # Solver infers only R_CIT on citation forms (C1: p a -> f a; C2: t a; C3: m a)
    inf_rule = InferredBranchRule(
        rule_id="r1",
        parent_id="Root",
        child_id="Proto_West",
        step_order=0,
        operation="substitute",
        dsl="p > f",
    )
    res_cit = evaluate_branch_rules_axis(
        truth=truth_cit,
        inferred_rules=(inf_rule,),
        branch_to_true_path={("Root", "Proto_West"): ("N_Root->N_West",)},
        inferred_node_proto_forms={
            "Root": {"C1": ("p", "a"), "C2": ("t", "a"), "C3": ("m", "a")}
        },
        matched_node_map={"Root": "N_Root", "Proto_West": "N_West"},
    )
    # Without citation scoping, similarity on R_CIT would be 2*1/(1+3)=0.50 (borderline) and R_OBLIQUE_ONLY would be a FN!
    # With citation scoping: similarity on R_CIT is 1.0, R_OBLIQUE_ONLY is excluded from denominator -> 1.0 F1, unobservable=1!
    assert res_cit.n_truth_rules_unobservable_in_scope == 1
    assert res_cit.rule_extension_overall.precision == pytest.approx(1.0)
    assert res_cit.rule_extension_overall.recall == pytest.approx(1.0)
    assert res_cit.rule_extension_overall.f1 == pytest.approx(1.0)
    assert res_cit.rule_extension_overall.false_negatives == 0
    assert res_cit.matched_rules[0].similarity == pytest.approx(1.0)

    # Multi-edge polytomy chain wrapper in synthphylo_eval.py ALSO excludes unobservable truth rules!
    res_chain = _evaluate_branch_rules_with_chains(
        truth=truth_cit,
        inferred_rules=(
            InferredBranchRule(
                rule_id="r1",
                parent_id="Root",
                child_id="Mid",
                step_order=0,
                operation="substitute",
                dsl="p > f",
            ),
        ),
        branch_to_true_path={("Root", "Proto_West"): ("N_Root->N_West",)},
        branch_chains={("Root", "Proto_West"): (("Root", "Mid"), ("Mid", "Proto_West"))},
        inferred_node_proto_forms={
            "Root": {"C1": ("p", "a"), "C2": ("t", "a"), "C3": ("m", "a")}
        },
        matched_node_map={"Root": "N_Root", "Proto_West": "N_West"},
        forward_leaf_predictions={},
        match_threshold=0.50,
    )
    assert res_chain.n_truth_rules_unobservable_in_scope == 1
    assert res_chain.rule_extension_overall.f1 == pytest.approx(1.0)
    assert res_chain.rule_extension_overall.false_negatives == 0

    # Legacy bundle (`citation_extension_triples=None`) falls back seamlessly to `extension_triples`!
    rec_legacy = SynthPhyloRuleExtensionRecord(
        branch_id="N_Root->N_West",
        rule_id="R_CIT",
        step_order=0,
        operation="substitute",
        affected_concept_ids=("C1",),
        extension_triples=(("C1", "p", "f"),),
        citation_affected_concept_ids=None,
        citation_extension_triples=None,
    )
    truth_legacy = truth.model_copy(
        update={
            "branch_rules": truth.branch_rules.model_copy(update={"rules": (r_cit,)}),
            "rule_extensions": SynthPhyloRuleExtensions(
                schema_version="synthphylo-truth-v1.1",
                family_id=truth.family_id,
                dataset_id=truth.family_id,
                rule_extensions=(rec_legacy,),
            ),
        }
    )
    res_leg = evaluate_branch_rules_axis(
        truth=truth_legacy,
        inferred_rules=(inf_rule,),
        branch_to_true_path={("Root", "Proto_West"): ("N_Root->N_West",)},
        inferred_node_proto_forms={"Root": {"C1": ("p", "a")}},
        matched_node_map={"Root": "N_Root", "Proto_West": "N_West"},
    )
    assert res_leg.n_truth_rules_unobservable_in_scope == 0
    assert res_leg.rule_extension_overall.f1 == pytest.approx(1.0)

    # Evaluator CR-B1: node_stress_systems init + chronological prosody_shift replay in fallback truth cascade!
    pf_st = SynthPhyloProtoForm(
        form_id="PF_ST",
        node_id="N_Root",
        concept_id="C1",
        tokens=("p", "a", "t", "a", "k", "a"),
        morpheme_slices=(
            SynthPhyloMorphemeSlice(
                morph_id="m1",
                etymon_id="E1",
                start_index=1,
                end_index=6,
                tokens=("p", "a", "t", "a", "k", "a"),
            ),
        ),
        etymon_id="E1",
    )
    r_pre_shift = SynthPhyloBranchRule(
        branch_id="N_Root->N_West",
        rule_id="R_PENULT_LEN",
        step_order=0,
        time_from_root_ky=0.3,
        rule_family="vowel_shift",
        operation="substitute",
        target_symbols=("a",),
        explicit_mapping={"a": "aː"},
        dsl_projection="a > aː / _ @stressed",
        affected_form_count=1,
    )
    r_post_shift = SynthPhyloBranchRule(
        branch_id="N_Root->N_West",
        rule_id="R_INIT_RAISE",
        step_order=2,
        time_from_root_ky=0.8,
        rule_family="vowel_shift",
        operation="substitute",
        target_symbols=("a",),
        explicit_mapping={"a": "o"},
        dsl_projection="a > o / _ @stressed",
        affected_form_count=1,
    )
    ev_shift = SynthPhyloSimulationEvent(
        event_id="EV_PS1",
        branch_id="N_Root->N_West",
        step_order=1,
        time_from_root_ky=0.5,
        event_kind="prosody_shift",
        details={"reanalyzed_stress_system": "initial"},
    )
    truth_ps = truth.model_copy(
        update={
            "proto_lexicons": truth.proto_lexicons.model_copy(
                update={
                    "proto_forms": (pf_st,),
                    "node_stress_systems": {"N_Root": "penultimate", "N_West": "initial"},
                }
            ),
            "branch_rules": truth.branch_rules.model_copy(
                update={"rules": (r_pre_shift, r_post_shift)}
            ),
            "events": truth.events.model_copy(update={"events": (ev_shift,)}),
            "rule_extensions": None,
        }
    )
    res_ps = evaluate_branch_rules_axis(
        truth=truth_ps,
        inferred_rules=(
            InferredBranchRule(
                rule_id="i0", parent_id="Root", child_id="Proto_West", step_order=0,
                operation="substitute", dsl="a > aː / _ @stressed",
            ),
            InferredBranchRule(
                rule_id="i1", parent_id="Root", child_id="Proto_West", step_order=1,
                operation="substitute", tier="syllable", dsl="STRESS > initial",
            ),
            InferredBranchRule(
                rule_id="i2", parent_id="Root", child_id="Proto_West", step_order=2,
                operation="substitute", dsl="a > o / _ @stressed",
            ),
        ),
        branch_to_true_path={("Root", "Proto_West"): ("N_Root->N_West",)},
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N_Root", "Proto_West": "N_West"},
    )
    assert res_ps.rule_extension_overall.f1 == pytest.approx(1.0)
    assert res_ps.rule_extension_overall.true_positives == 2

    # `_apply_dsl_rule_to_tokens` supports optional `active_stress_policy` resync post-step!
    out_st, ch_st = _apply_dsl_rule_to_tokens(
        ("k", "a", "t", "a", "n", "a"),
        "a > Ø / $VOWEL $CONSONANT _ @unstressed #",
        "delete",
        {},
        active_stress_policy="penultimate",
    )
    assert out_st == ("k", "ˈa", "t", "a", "n")
    assert ch_st == [("a", "Ø")]


# ---------------------------------------------------------------------------
# 5. Bundle-Level Cascade Replay Across SYNTH_V12_FAM_01..07
# ---------------------------------------------------------------------------


def test_bundle_level_cascade_replay_synth_v12_fam_01_to_07() -> None:
    """Verify 0 stress mismatches across FAM_01..07 and 0 tonal/long-nasal mismatches across FAM_01..07."""
    if not _V12_AUDIT_ROOT.is_dir():
        pytest.skip(f"Audit directory not present: {_V12_AUDIT_ROOT}")

    fam_dirs = sorted(_V12_AUDIT_ROOT.glob("SYNTH_V12_FAM_*"))
    assert len(fam_dirs) >= 7, f"Expected SYNTH_V12_FAM_01..07 under {_V12_AUDIT_ROOT}"

    total_stressed_leaves = 0
    total_stress_mismatches = 0
    total_internal_checked = 0
    total_leaf_checked = 0
    all_diffs: list[str] = []

    for fam in fam_dirs:
        truth = load_synthphylo_truth_bundle(fam)
        pl = truth.proto_lexicons
        proto_by_node: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
        etymon_by_node: dict[str, dict[str, str]] = defaultdict(dict)
        for pf in pl.proto_forms:
            proto_by_node[pf.node_id][pf.concept_id] = pf.tokens
            etymon_by_node[pf.node_id][pf.concept_id] = pf.etymon_id

        leaf_by_node: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
        for row in truth.cldf_truth.forms_loans:
            if not row.is_loan and row.parameter_id not in leaf_by_node[row.raw_language_id]:
                leaf_by_node[row.raw_language_id][row.parameter_id] = row.segments

        rules_by_branch: dict[str, list[SynthPhyloBranchRule]] = defaultdict(list)
        for r in truth.branch_rules.rules:
            rules_by_branch[r.branch_id].append(r)
        for b in rules_by_branch:
            rules_by_branch[b].sort(key=lambda r: (r.step_order, r.time_from_root_ky, r.rule_id))

        non_phon: dict[str, set[str]] = defaultdict(set)
        for ev in truth.events.events:
            if ev.event_kind not in ("sound_change", "sound_rule", "tonogenesis", "prosody_shift"):
                non_phon[ev.branch_id].update(ev.affected_concept_ids)
            if ev.event_kind in ("tone_drift", "tone_loss"):
                non_phon[ev.branch_id].add("__ALL_TONE__")

        eng = ForwardRuleEngine(
            phoneme_classes=(
                {c.class_id: tuple(c.members) for c in truth.full_phoneme_classes.resolved_classes()}
                if truth.full_phoneme_classes
                else {}
            )
        )

        for bid, brules in sorted(rules_by_branch.items()):
            p_id, c_id = bid.split("->", 1)
            if "__ALL_TONE__" in non_phon[bid]:
                continue
            gram = SyllableGrammar.from_mapping(pl.node_syllable_grammars.get(p_id))
            tinv = pl.node_tone_realizations.get(c_id) or pl.node_tone_realizations.get(p_id)
            tcfg = _resolve_branch_tone_constraint_config(truth, bid, fallback_node_id=p_id)
            if fam.name == "SYNTH_V12_FAM_02" and tcfg is not None and "sandhi_regime" not in tcfg:
                tcfg = {**tcfg, "sandhi_regime": "meeussen_left"}

            ps_evs = sorted(
                [e for e in truth.events.events if e.branch_id == bid and e.event_kind == "prosody_shift"],
                key=lambda e: e.step_order,
            )
            timeline = sorted(
                [(r.step_order, 0, "rule", r) for r in brules]
                + [(e.step_order, 1, "ps", e) for e in ps_evs],
                key=lambda x: (x[0], x[1]),
            )
            parsed = []
            for _, _, kind, obj in timeline:
                if kind == "rule":
                    parsed.append(eng.parse(obj.dsl_projection, operation=obj.operation, rule_id=obj.rule_id))
                else:
                    re_s = obj.details.get("reanalyzed_stress_system")
                    if isinstance(re_s, str) and re_s:
                        parsed.append(eng.parse(f"STRESS > {re_s}", rule_id=obj.event_id))

            # Leaf branches (exact including ˈ/ˌ on stress-transcribed leaves!)
            if p_id in proto_by_node and c_id in leaf_by_node:
                is_st = bool(pl.leaf_stress_transcribed.get(c_id, False))
                for cid, p_toks in sorted(proto_by_node[p_id].items()):
                    if cid not in leaf_by_node[c_id] or cid in non_phon[bid]:
                        continue
                    gold = leaf_by_node[c_id][cid]
                    tr = eng.apply_cascade(
                        parsed,
                        p_toks,
                        concept_id=cid,
                        syllable_grammar=gram,
                        active_stress_policy=pl.node_stress_systems.get(p_id),
                        tone_inventory=tinv,
                        tone_constraint_config=tcfg,
                    )
                    pred = tr.predicted_segments
                    total_leaf_checked += 1
                    if is_st:
                        total_stressed_leaves += 1
                    pred_cmp = pred if is_st else strip_stress_from_segments(pred)
                    gold_cmp = gold if is_st else strip_stress_from_segments(gold)
                    if pred_cmp != gold_cmp:
                        if is_st and strip_stress_from_segments(pred) == strip_stress_from_segments(gold):
                            total_stress_mismatches += 1
                        all_diffs.append(
                            f"{fam.name} LEAF {bid} {cid}: pred={' '.join(pred_cmp)!r} vs gold={' '.join(gold_cmp)!r}"
                        )

            # Internal branches (exact segmental + tonal parity!)
            if p_id in proto_by_node and c_id in proto_by_node:
                for cid, p_toks in sorted(proto_by_node[p_id].items()):
                    if cid not in proto_by_node[c_id] or cid in non_phon[bid]:
                        continue
                    if etymon_by_node[p_id].get(cid) != etymon_by_node[c_id].get(cid):
                        continue
                    gold_ns = strip_stress_from_segments(proto_by_node[c_id][cid])
                    tr = eng.apply_cascade(
                        parsed,
                        p_toks,
                        concept_id=cid,
                        syllable_grammar=gram,
                        active_stress_policy=pl.node_stress_systems.get(p_id),
                        tone_inventory=tinv,
                        tone_constraint_config=tcfg,
                    )
                    pred_ns = strip_stress_from_segments(tr.predicted_segments)
                    total_internal_checked += 1
                    if pred_ns != gold_ns:
                        all_diffs.append(
                            f"{fam.name} INT {bid} {cid}: pred={' '.join(pred_ns)!r} vs gold={' '.join(gold_ns)!r}"
                        )

    assert total_stressed_leaves >= 200
    assert total_internal_checked >= 900
    assert total_leaf_checked >= 900
    assert total_stress_mismatches == 0
    assert all_diffs == [], "Found cascade parity diffs across SYNTH_V12_FAM_01..07:\n" + "\n".join(all_diffs[:20])

    # Also verify FAM_04 N00->N01 (65/65) and N00->L06 (47/47) registrogenesis + checked reopening!
    fam04 = _V12_AUDIT_ROOT / "SYNTH_V12_FAM_04"
    truth04 = load_synthphylo_truth_bundle(fam04)
    pl04 = truth04.proto_lexicons
    proto04 = {
        (pf.node_id, pf.concept_id): pf.tokens for pf in pl04.proto_forms
    }
    ety04 = {
        (pf.node_id, pf.concept_id): pf.etymon_id for pf in pl04.proto_forms
    }
    eng04 = ForwardRuleEngine(
        phoneme_classes={
            c.class_id: tuple(c.members)
            for c in truth04.full_phoneme_classes.resolved_classes()
        },
        syllable_grammar=SyllableGrammar.from_mapping(pl04.node_syllable_grammars["N00"]),
    )
    non_phon_01 = {
        cid
        for ev in truth04.events.events
        if ev.branch_id == "N00->N01"
        and ev.event_kind not in ("sound_change", "sound_rule", "tonogenesis", "prosody_shift", "tone_drift")
        for cid in ev.affected_concept_ids
    }
    brules_01 = sorted(
        [r for r in truth04.branch_rules.rules if r.branch_id == "N00->N01"],
        key=lambda r: r.step_order,
    )
    tcfg_01 = _resolve_branch_tone_constraint_config(truth04, "N00->N01", step_order=99)
    n01_checked = 0
    for (nid, cid), p_toks in sorted(proto04.items()):
        if nid != "N00" or ("N01", cid) not in proto04 or cid in non_phon_01:
            continue
        if ety04[("N00", cid)] != ety04[("N01", cid)]:
            continue
        cur = p_toks
        cur_tmap = pl04.node_tone_realizations["N00"]
        cur_cfg: dict[str, object] = {
            "affix_tone_policy": "toneless",
            "sandhi_regime": "none",
            "checked_tone_categories": ["D"],
            "checked_opening_map": {"D": "A"},
            "tone_domain": "omnisyllabic_contour",
            "tone_regime": "complex",
        }
        drift_done = False
        for r in brules_01:
            if r.step_order >= 14 and not drift_done:
                cur = tuple("¹³" if t == "⁴²" else t for t in cur)
                cur_tmap = {"A": "⁵⁵", "B": "²¹³", "C": "¹³", "D": "⁴⁴"}
                drift_done = True
            if r.operation == "registrogenesis_onset":
                dsl = (
                    r.dsl_projection
                    + " & TONE_SPLIT_H:={⁵⁵>³⁵, ²¹³>⁴⁴, ¹³>⁵¹, ⁴⁴@checked>⁵⁵}"
                    + " & TONE_SPLIT_L:={⁵⁵>²¹, ²¹³>¹¹, ¹³>³¹, ⁴⁴@checked>²²}"
                    + " & AFFIX_TONE:=toneless"
                )
                cur_tmap = pl04.node_tone_realizations["N01"]
                cur_cfg = dict(tcfg_01 or {})
            else:
                dsl = r.dsl_projection
            pr = eng04.parse(dsl, operation=r.operation, rule_id=r.rule_id)
            cur = eng04.apply_rule(
                pr, cur, tone_inventory=cur_tmap, tone_constraint_config=cur_cfg
            ).output_segments
        assert cur == proto04[("N01", cid)], f"FAM_04 N00->N01 {cid}: {cur} != {proto04[('N01', cid)]}"
        n01_checked += 1
    assert n01_checked >= 60
