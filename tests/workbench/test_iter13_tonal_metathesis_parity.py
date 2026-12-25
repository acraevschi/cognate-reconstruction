"""Iteration-13 surgical parity & regression tests (Items 1.2, 3.1, 4.1–4.3).

Covers:
- Item 1.2: ``_checked_set_for_map`` unsplit ``"D"`` fallback mirroring SynthPhylo
  ``prosody.py:1334-1340`` (empty ``checked_tone_categories`` + ``tone_regime=="complex"``
  + empty ``checked_opening_map`` + ``len(tmap) >= 3``), preventing right-dominant
  sandhi from snapping smooth syllables onto checked ``"D"``.
- Item 3.1: Blocking ``METATHESIS`` across overt ``'-'`` affix boundaries in
  ``ForwardRuleEngine._find_target_span`` while preserving ``'-'`` transparency for
  ``COALESCE`` and ``COMPENSATORY_LENGTHENING``.
- Item 4.1: Auto-evolving pre-split ``tone_inventory`` on ``REGISTROGENESIS_ONSET``
  with ``TONE_SPLIT_H``/``TONE_SPLIT_L`` (both in ``_apply_prosodic_coupled`` before
  ``reconcile_and_constrain_tones`` and in ``apply_cascade`` even when
  ``explicit_tone_inv`` is set and ``step.applied`` is ``False``), preserving unsplit
  categories such as ``"D"``.
- Item 4.2: ``identify_affix_token_roles(..., stress_is_positional=...)`` suppressing
  positional primary-stress tie-breaking for deterministic stress policies while
  preserving lexical root-stress detection, threaded through ``ForwardRuleEngine``.
- Item 4.3: Additive ``stressed_syllable_indices`` / ``stressed_vowel_indices`` fields
  on ``SynthPhyloProtoForm`` and primary ``ˈ`` + secondary ``ˌ`` seeding in
  ``seed_proto_form_stress_marks`` / ``evaluate_branch_rules_axis`` for multi-domain
  lexical compounds (e.g. ``SYNTH_V14_FAM_01`` ``CONCEPT_062``).
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError
import pytest

from cognate_reconstruction.evaluation.synthphylo_rules import (
    InferredBranchRule,
    evaluate_branch_rules_axis,
    seed_proto_form_stress_marks,
)
from cognate_reconstruction.ingestion.synthphylo import (
    SynthPhyloBranchRule,
    SynthPhyloBranchRulesFile,
    SynthPhyloCldfTruth,
    SynthPhyloDerivationTracesFile,
    SynthPhyloEventsFile,
    SynthPhyloManifest,
    SynthPhyloMorphemeSlice,
    SynthPhyloProtoForm,
    SynthPhyloProtoLexicons,
    SynthPhyloTruthBundle,
)
from cognate_reconstruction.phonology.prosody import SyllableGrammar
from cognate_reconstruction.phonology.tonal import (
    ToneConstraintConfig,
    _checked_set_for_map,
    identify_affix_token_roles,
    infer_tone_category,
    reconcile_and_constrain_tones,
)
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.schemas.forward import ForwardRuleOperation

_V14_AUDIT_ROOT = Path("/Users/acraev/Work/cognate-reconstruction/runs/synthphylo_v14_audit")


# ---------------------------------------------------------------------------
# Item 1.2: _checked_set_for_map Unsplit "D" Fallback
# ---------------------------------------------------------------------------


def test_item12_checked_set_for_map_mirrors_synthphylo_fallback() -> None:
    """Empty checked_tone_categories falls back to D/D1/D2 iff complex & no opening_map & len>=3."""
    fam03_n03_map = {
        "A1": "³⁵",
        "A2": "²¹",
        "B1": "⁴⁴",
        "B2": "¹³",
        "C1": "⁵¹",
        "C2": "³¹",
        "D": "³³",
    }

    # 1. None always falls back by category name.
    assert _checked_set_for_map(fam03_n03_map, None) == {"D"}

    # 2. Empty sequence + complex + no checked_opening_map + len >= 3 -> falls back to {"D"}.
    assert (
        _checked_set_for_map(
            fam03_n03_map,
            (),
            tone_regime="complex",
            checked_opening_map={},
        )
        == {"D"}
    )
    assert (
        _checked_set_for_map(
            fam03_n03_map,
            [],
            tone_regime="COMPLEX",
            checked_opening_map=None,
        )
        == {"D"}
    )

    # 3. Does NOT fall back when tone_regime is not complex.
    assert (
        _checked_set_for_map(
            fam03_n03_map,
            (),
            tone_regime="simple",
            checked_opening_map={},
        )
        == set()
    )
    assert (
        _checked_set_for_map(
            fam03_n03_map,
            (),
            tone_regime=None,
            checked_opening_map={},
        )
        == set()
    )

    # 4. Does NOT fall back when checked_opening_map is non-empty.
    assert (
        _checked_set_for_map(
            fam03_n03_map,
            (),
            tone_regime="complex",
            checked_opening_map={"D": "A1"},
        )
        == set()
    )

    # 5. Does NOT fall back when len(tmap) < 3.
    small_map = {"A": "⁵⁵", "D": "³³"}
    assert (
        _checked_set_for_map(
            small_map,
            (),
            tone_regime="complex",
            checked_opening_map={},
        )
        == set()
    )

    # 6. Explicit non-empty checked_tone_categories is respected without fallback.
    d12_map = {"A1": "⁵⁵", "B1": "³⁵", "D1": "⁴⁴", "D2": "²²"}
    assert (
        _checked_set_for_map(
            d12_map,
            ("D1",),
            tone_regime="complex",
            checked_opening_map={},
        )
        == {"D1"}
    )

    # 7. infer_tone_category threads tone_regime & checked_opening_map.
    assert (
        infer_tone_category(
            "³³",
            is_checked=True,
            tone_map=fam03_n03_map,
            checked_tone_categories=(),
            tone_regime="complex",
            checked_opening_map={},
        )
        == "D"
    )


def test_item12_right_dominant_sandhi_excludes_unsplit_d_on_smooth_syllables() -> None:
    """In FAM_03 N03 (empty checked_tone_categories, complex), smooth sandhi never picks D:'³³'."""
    fam03_n03_map = {
        "A1": "³⁵",
        "A2": "²¹",
        "B1": "⁴⁴",
        "B2": "¹³",
        "C1": "⁵¹",
        "C2": "³¹",
        "D": "³³",
    }
    cfg = ToneConstraintConfig(
        tone_regime="complex",
        tone_domain="omnisyllabic_contour",
        sandhi_regime="right_dominant",
        checked_tone_categories=(),
        checked_opening_map={},
        minor_presyllable_neutral=False,
    )
    # Two identical smooth syllables carrying C2 ('³¹'): right-dominant dissimilation
    # targets ideal level '³³', which MUST NOT pick checked category 'D' ('³³').
    bare = ("t", "a", "p", "a")
    tones_in = {1: ("C2", "³¹"), 3: ("C2", "³¹")}
    tones_out = reconcile_and_constrain_tones(
        bare,
        tones_in,
        tone_map=fam03_n03_map,
        config=cfg,
    )
    assert tones_out[3] == ("C2", "³¹")
    assert tones_out[1][0] != "D"
    assert tones_out[1][1] != "³³"
    assert tones_out[1][0] in {"A1", "A2", "B1", "B2", "C1"}


# ---------------------------------------------------------------------------
# Item 3.1: Block METATHESIS Across Overt '-' Affix Boundaries
# ---------------------------------------------------------------------------


def test_item31_metathesis_blocks_overt_affix_boundary_while_coalesce_and_cl_stay_transparent() -> None:
    """METATHESIS never crosses or deletes '-', while COALESCE & COMPENSATORY_LENGTHENING keep '-' transparency."""
    eng = ForwardRuleEngine()
    meta_rule = eng.parse(
        r"[-continuant, -sonorant, -syllabic] $LIQUID > \2 \1",
        operation=ForwardRuleOperation.METATHESIS,
        rule_id="R_N00_to_L06_0006",
    )

    # 1. Overt '-' blocks METATHESIS (neither crosses nor deletes '-').
    segs_affix = ("m", "ˈi", "p", "-", "l̥", "a")
    step_affix = eng.apply_rule(meta_rule, segs_affix)
    assert step_affix.applied is False
    assert step_affix.output_segments == segs_affix

    # 2. Tonal word with overt '-' also blocks METATHESIS cleanly.
    segs_tonal = ("m", "ˈi", "p", "³³", "-", "l̥", "a", "⁵⁵")
    step_tonal = eng.apply_rule(meta_rule, segs_tonal)
    assert step_tonal.applied is False
    assert step_tonal.output_segments == segs_tonal

    # 3. Fused stem (no '-') still applies METATHESIS normally.
    segs_fused = ("m", "ˈi", "p", "l̥", "a")
    step_fused = eng.apply_rule(meta_rule, segs_fused)
    assert step_fused.applied is True
    assert step_fused.output_segments == ("m", "ˈi", "l̥", "p", "a")

    # 4. Overt '+' compound boundary still blocks METATHESIS.
    segs_comp = ("m", "ˈi", "p", "+", "l̥", "a")
    step_comp = eng.apply_rule(meta_rule, segs_comp)
    assert step_comp.applied is False
    assert step_comp.output_segments == segs_comp

    # 5. COALESCE across '-' remains completely intact.
    coal_rule = eng.parse("a u > o", operation=ForwardRuleOperation.COALESCE)
    step_coal = eng.apply_rule(coal_rule, ("p", "a", "-", "u", "t"))
    assert step_coal.applied is True
    assert step_coal.output_segments == ("p", "o", "t")

    # 6. COMPENSATORY_LENGTHENING across '-' remains completely intact.
    cl_rule = eng.parse(
        r"$VOWEL $NASAL > \1[+long] / _ @coda",
        operation=ForwardRuleOperation.COMPENSATORY_LENGTHENING,
    )
    step_cl = eng.apply_rule(cl_rule, ("p", "a", "-", "n", "t", "a"))
    assert step_cl.applied is True
    assert step_cl.output_segments == ("p", "aː", "-", "t", "a")


# ---------------------------------------------------------------------------
# Item 4.1: Auto-Evolve Pre-Split tone_inventory on REGISTROGENESIS_ONSET
# ---------------------------------------------------------------------------


def test_item41_registrogenesis_evolves_parent_tone_inventory_and_preserves_unsplit_d() -> None:
    """REGISTROGENESIS_ONSET evolves parent 3/4-tone inventory in apply_rule & apply_cascade without clamping."""
    parent_inv_fam01 = {"A": "⁴⁴", "B": "¹³", "C": "²⁴"}
    cfg_fam01 = ToneConstraintConfig(
        tone_regime="complex",
        tone_domain="omnisyllabic_contour",
        affix_tone_policy="toneless",
        sandhi_regime="right_dominant",
        minor_presyllable_neutral=False,
        checked_tone_categories=(),
    )
    gram_fam01 = SyllableGrammar(
        max_onset=1,
        max_coda=1,
        allow_medial_glide=False,
        allow_medial_liquid=False,
    )
    eng = ForwardRuleEngine(
        syllable_grammar=gram_fam01,
        tone_inventory=parent_inv_fam01,
        tone_constraint_config=cfg_fam01,
    )
    reg_fam01 = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g, z} > {p, t, k, s} / _ @onset[max_onset=1] "
        "& REGISTER:=L & TONE_SPLIT_H:={²⁴>⁵³,¹³>³⁵,Ø>⁵⁵,⁴⁴>⁵⁵} "
        "& TONE_SPLIT_L:={²⁴>¹¹,¹³>¹³,Ø>²²,⁴⁴>²²} & AFFIX_TONE:=toneless",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
        rule_id="R_N01_to_N02_0000_reg",
    )

    # 1. Single apply_rule with parent 3-tone inventory must NOT clamp newly split 6 tones!
    in_form = ("k", "ɛ", "⁴⁴", "z", "a", "²⁴", "b", "o", "⁴⁴")
    step = eng.apply_rule(reg_fam01, in_form, tone_inventory=parent_inv_fam01)
    assert step.applied is True
    assert step.output_segments == ("k", "ɛ", "⁵⁵", "s", "a", "¹¹", "p", "o", "²²")

    # 2. apply_cascade updates cur_tone_inv even when explicit_tone_inv is passed AND
    #    even when step.applied is False on a particular word!
    follow_rule = eng.parse("o > u", operation=ForwardRuleOperation.SUBSTITUTE)
    # Word with only voiceless/sonorant onset whose tone maps ¹³->¹³ under low sonorant
    # register, or directly test an unchanged word followed by a vowel shift:
    reg_son_low = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g, z} > {p, t, k, s} / _ @onset[max_onset=1] "
        "& REGISTER:=L & TONE_SPLIT_H:={²⁴>⁵³,¹³>³⁵,Ø>⁵⁵,⁴⁴>⁵⁵} "
        "& TONE_SPLIT_L:={²⁴>¹¹,¹³>¹³,Ø>²²,⁴⁴>²²} & SONORANT_REGISTER:=low & AFFIX_TONE:=toneless",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
    )
    # On ('m', 'o', '¹³'): m is low-register sonorant, ¹³ -> ¹³ (step.applied == False),
    # then o > u fires using evolved 6-tone inventory (not parent 3-tone inventory).
    tr_unapplied = eng.apply_cascade(
        [reg_son_low, follow_rule],
        ("m", "o", "¹³"),
        tone_inventory=parent_inv_fam01,
    )
    assert tr_unapplied.steps[0].applied is False
    assert tr_unapplied.steps[1].applied is True
    assert tr_unapplied.predicted_segments == ("m", "u", "¹³")

    # On a word where split produces ⁵⁵/¹¹/²² followed by o > u, post-split tones stay intact!
    tr_applied = eng.apply_cascade(
        [reg_fam01, follow_rule],
        in_form,
        tone_inventory=parent_inv_fam01,
    )
    assert tr_applied.predicted_segments == ("k", "ɛ", "⁵⁵", "s", "a", "¹¹", "p", "u", "²²")

    # 3. Formula preserves unsplit "D" both when D is omitted from split maps AND when D is ³³>³³.
    parent_with_d = {"A": "⁴⁴", "A1": "¹¹", "B": "⁵⁵", "C": "²¹", "D": "³³"}
    reg_fam03 = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset[max_onset=1] "
        "& REGISTER:=L & TONE_SPLIT_H:={²¹>⁵¹,³³>³³,¹¹>³⁵,Ø>³⁵,⁴⁴>³⁵,⁵⁵>⁴⁴} "
        "& TONE_SPLIT_L:={²¹>³¹,³³>³³,¹¹>²¹,Ø>²¹,⁴⁴>²¹,⁵⁵>¹³} & AFFIX_TONE:=toneless",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
        rule_id="R_N00_to_N03_0003_reg",
    )
    evolved_fam03 = ForwardRuleEngine._evolve_tone_inventory_for_register_split(
        parent_with_d, reg_fam03
    )
    assert evolved_fam03.get("D") == "³³"
    assert set(evolved_fam03.values()) == {"⁵¹", "³³", "³⁵", "⁴⁴", "³¹", "²¹", "¹³"}

    # When D is omitted completely from split maps (or only qualified with @checked), D survives!
    reg_omit_d = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset "
        "& REGISTER:=L & TONE_SPLIT_H:={⁴⁴>⁵⁵,⁵⁵>⁴⁴} & TONE_SPLIT_L:={⁴⁴>²²,⁵⁵>¹³}",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
    )
    evolved_omit_d = ForwardRuleEngine._evolve_tone_inventory_for_register_split(
        {"A": "⁴⁴", "B": "⁵⁵", "D": "³³"}, reg_omit_d
    )
    assert evolved_omit_d["D"] == "³³"
    assert set(evolved_omit_d.values()) == {"³³", "⁵⁵", "⁴⁴", "²²", "¹³"}

    # Qualified LHS (⁴⁴@checked) does NOT remove parent's unqualified ⁴⁴.
    reg_qual = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset "
        "& REGISTER:=L & TONE_SPLIT_H:={⁴⁴@checked>⁵⁵} & TONE_SPLIT_L:={⁴⁴@checked>²²}",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
    )
    evolved_qual = ForwardRuleEngine._evolve_tone_inventory_for_register_split(
        {"A": "⁴⁴", "D": "⁴⁴"}, reg_qual
    )
    assert set(evolved_qual.values()) == {"⁴⁴", "⁵⁵", "²²"}

    # FAM_03 unsplit D stays '³³' across REGISTROGENESIS_ONSET + subsequent vowel shift!
    cfg_fam03 = ToneConstraintConfig(
        tone_regime="complex",
        tone_domain="omnisyllabic_contour",
        affix_tone_policy="toneless",
        sandhi_regime="right_dominant",
        minor_presyllable_neutral=False,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
    )
    eng3 = ForwardRuleEngine(syllable_grammar=gram_fam01, tone_constraint_config=cfg_fam03)
    tr_d = eng3.apply_cascade(
        [reg_fam03, eng3.parse("{e, o} > {i, u}", operation=ForwardRuleOperation.SUBSTITUTE)],
        ("d", "o", "g", "³³"),
        tone_inventory=parent_with_d,
    )
    assert tr_d.predicted_segments == ("t", "u", "g", "³³")


@pytest.mark.skipif(
    not (_V14_AUDIT_ROOT / "SYNTH_V14_FAM_01" / "truth").is_dir(),
    reason="SYNTH_V14_FAM_01 audit bundle not present on disk",
)
def test_item41_synth_v14_fam01_n01_to_n02_54_of_54_and_fam03_n00_to_n03() -> None:
    """Live bundle regression: FAM_01 N01->N02 matches 54/54 with parent 3-tone inv; FAM_03 preserves D."""
    # --- FAM_01 N01->N02 (54/54 with parent 3-tone inventory) ---
    p1 = _V14_AUDIT_ROOT / "SYNTH_V14_FAM_01" / "truth"
    pl1 = json.loads((p1 / "proto_lexicons.json").read_text(encoding="utf-8"))
    br1 = json.loads((p1 / "branch_rules.json").read_text(encoding="utf-8"))
    ev1 = json.loads((p1 / "events.json").read_text(encoding="utf-8"))

    parent_inv1 = pl1["node_tone_realizations"]["N01"]
    assert parent_inv1 == {"A": "⁴⁴", "B": "¹³", "C": "²⁴"}
    gram1 = SyllableGrammar.from_mapping(pl1["node_syllable_grammars"]["N01"])
    cfg1 = {
        **pl1["node_tone_constraint_configs"]["N01"],
        "tone_regime": pl1["node_tone_regimes"]["N01"],
        "tone_domain": pl1["node_tone_domains"]["N01"],
    }
    eng1 = ForwardRuleEngine(syllable_grammar=gram1, tone_constraint_config=cfg1)
    reg1_rec = next(r for r in br1["rules"] if r["rule_id"] == "R_N01_to_N02_0000_reg")
    reg1 = eng1.parse(reg1_rec["dsl_projection"], operation=reg1_rec["operation"])

    n01_forms = {pf["concept_id"]: tuple(pf["tokens"]) for pf in pl1["proto_forms"] if pf["node_id"] == "N01"}
    n02_forms = {pf["concept_id"]: tuple(pf["tokens"]) for pf in pl1["proto_forms"] if pf["node_id"] == "N02"}
    n01_ety = {pf["concept_id"]: pf["etymon_id"] for pf in pl1["proto_forms"] if pf["node_id"] == "N01"}
    n02_ety = {pf["concept_id"]: pf["etymon_id"] for pf in pl1["proto_forms"] if pf["node_id"] == "N02"}
    non_sc1 = {
        cid
        for e in ev1["events"]
        if e["branch_id"] == "N01->N02"
        and e["event_kind"] in ("morphology", "noise", "semantic_shift", "borrowing")
        for cid in (e.get("affected_concept_ids") or ())
    }
    clean_cids1 = [
        c for c in n01_forms if c in n02_forms and n01_ety[c] == n02_ety[c] and c not in non_sc1
    ]
    assert len(clean_cids1) == 54
    for cid in clean_cids1:
        step = eng1.apply_rule(reg1, n01_forms[cid], tone_inventory=parent_inv1)
        assert step.output_segments == n02_forms[cid], f"FAM_01 {cid} mismatch"

    # --- FAM_03 N00->N03 (full 7-rule cascade from parent N00 inv preserves unsplit D) ---
    p3 = _V14_AUDIT_ROOT / "SYNTH_V14_FAM_03" / "truth"
    pl3 = json.loads((p3 / "proto_lexicons.json").read_text(encoding="utf-8"))
    br3 = json.loads((p3 / "branch_rules.json").read_text(encoding="utf-8"))
    ev3 = json.loads((p3 / "events.json").read_text(encoding="utf-8"))

    parent_inv3 = pl3["node_tone_realizations"]["N00"]
    gram3 = SyllableGrammar.from_mapping(pl3["node_syllable_grammars"]["N00"])
    cfg3 = {
        **pl3["node_tone_constraint_configs"]["N00"],
        "tone_regime": pl3["node_tone_regimes"]["N00"],
        "tone_domain": pl3["node_tone_domains"]["N00"],
    }
    eng3 = ForwardRuleEngine(syllable_grammar=gram3, tone_constraint_config=cfg3)
    rules3 = [
        eng3.parse(r["dsl_projection"], operation=r["operation"], rule_id=r["rule_id"])
        for r in sorted(
            (r for r in br3["rules"] if r["branch_id"] == "N00->N03"),
            key=lambda r: r["step_order"],
        )
    ]
    n00_forms = {pf["concept_id"]: tuple(pf["tokens"]) for pf in pl3["proto_forms"] if pf["node_id"] == "N00"}
    n03_forms = {pf["concept_id"]: tuple(pf["tokens"]) for pf in pl3["proto_forms"] if pf["node_id"] == "N03"}
    n00_ety = {pf["concept_id"]: pf["etymon_id"] for pf in pl3["proto_forms"] if pf["node_id"] == "N00"}
    n03_ety = {pf["concept_id"]: pf["etymon_id"] for pf in pl3["proto_forms"] if pf["node_id"] == "N03"}
    non_sc3 = {
        cid
        for e in ev3["events"]
        if e["branch_id"] == "N00->N03"
        and e["event_kind"] in ("morphology", "noise", "semantic_shift", "borrowing")
        for cid in (e.get("affected_concept_ids") or ())
    }
    clean_cids3 = [
        c for c in n00_forms if c in n03_forms and n00_ety[c] == n03_ety[c] and c not in non_sc3
    ]
    assert len(clean_cids3) == 63
    d_verified = 0
    for cid in clean_cids3:
        tr = eng3.apply_cascade(rules3, n00_forms[cid], tone_inventory=parent_inv3)
        assert tr.predicted_segments == n03_forms[cid], f"FAM_03 {cid} mismatch"
        if "³³" in n03_forms[cid]:
            d_verified += 1
    assert d_verified > 0


# ---------------------------------------------------------------------------
# Item 4.2: identify_affix_token_roles Positional Stress Flag
# ---------------------------------------------------------------------------


def test_item42_identify_affix_token_roles_positional_vs_lexical_stress() -> None:
    """Positional stress suppresses primary-stress tie-break so k ɔ stays root; lexical keeps it."""
    segs = ("k", "ɔ", "-", "m", "ˈi", "-", "n", "o")

    # 1. stress_is_positional=True: k ɔ is root (omitted from affix roles), -m ˈi and -n o are suffixes.
    pos_roles = identify_affix_token_roles(segs, stress_is_positional=True)
    assert 0 not in pos_roles and 1 not in pos_roles
    assert pos_roles == {3: "suffix", 4: "suffix", 6: "suffix", 7: "suffix"}

    # 2. stress_is_positional=False (default, lexical stress): m ˈi wins as stressed root.
    lex_roles = identify_affix_token_roles(segs, stress_is_positional=False)
    assert 3 not in lex_roles and 4 not in lex_roles
    assert lex_roles == {0: "prefix", 1: "prefix", 6: "suffix", 7: "suffix"}

    # 3. ForwardRuleEngine threads stress_is_positional=True for deterministic stress policies
    #    and False for lexical stress!
    cfg = ToneConstraintConfig(
        tone_regime="complex",
        tone_domain="omnisyllabic_contour",
        affix_tone_policy="toneless",
        minor_presyllable_neutral=False,
    )
    eng = ForwardRuleEngine(tone_constraint_config=cfg)
    reg_rule = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset "
        "& REGISTER:=L & TONE_SPLIT_H:={Ø>⁵⁵} & TONE_SPLIT_L:={Ø>²²} & AFFIX_TONE:=toneless",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
    )

    # Deterministic penultimate stress: root k ɔ receives tone ⁵⁵; suffixes -m ˈi, -n o stay toneless.
    step_penult = eng.apply_rule(
        reg_rule,
        segs,
        active_stress_policy="penultimate",
    )
    assert step_penult.applied is True
    assert step_penult.output_segments == ("k", "ɔ", "⁵⁵", "-", "m", "ˈi", "-", "n", "o")

    # Lexical stress: stressed chunk m ˈi is root (sonorant onset -> low register ²²);
    # k ɔ (prefix) and -n o (suffix) stay toneless.
    step_lex = eng.apply_rule(
        reg_rule,
        segs,
        active_stress_policy="lexical",
    )
    assert step_lex.applied is True
    assert step_lex.output_segments == ("k", "ɔ", "-", "m", "ˈi", "²²", "-", "n", "o")


# ---------------------------------------------------------------------------
# Item 4.3: SynthPhyloProtoForm Multi-Domain Stressed Indices & Seeding
# ---------------------------------------------------------------------------


def _make_compound_proto_form(
    *,
    node_id: str = "N02",
    concept_id: str = "CONCEPT_062",
    stressed_vowel_index: int | None = 1,
    stressed_vowel_indices: tuple[int, ...] = (1, 3),
    stressed_syllable_index: int | None = 1,
    stressed_syllable_indices: tuple[int, ...] = (1, 3),
) -> SynthPhyloProtoForm:
    toks = ("k", "o", "¹³", "h", "a", "⁵⁵", "+", "t", "i", "⁵³", "j", "a", "²²")
    return SynthPhyloProtoForm(
        form_id=f"F_{node_id}_{concept_id}",
        node_id=node_id,
        concept_id=concept_id,
        tokens=toks,
        morpheme_slices=(
            SynthPhyloMorphemeSlice(
                morph_id="M1",
                etymon_id="E1",
                role="compound_stem",
                start_index=1,
                end_index=6,
                tokens=toks[:6],
            ),
            SynthPhyloMorphemeSlice(
                morph_id="M2",
                etymon_id="E2",
                role="compound_stem",
                start_index=8,
                end_index=13,
                tokens=toks[7:],
            ),
        ),
        etymon_id="E_C062",
        stressed_syllable_index=stressed_syllable_index,
        stressed_vowel_index=stressed_vowel_index,
        stressed_syllable_indices=stressed_syllable_indices,
        stressed_vowel_indices=stressed_vowel_indices,
    )


def test_item43_proto_form_stressed_indices_validation_and_seeding() -> None:
    """SynthPhyloProtoForm validates >=0 sorted ascending indices and seeds primary ˈ + secondary ˌ."""
    # 1. Default additive fields remain () for legacy bundles.
    pf_default = _make_compound_proto_form(
        stressed_syllable_indices=(),
        stressed_vowel_indices=(),
    )
    assert pf_default.stressed_syllable_indices == ()
    assert pf_default.stressed_vowel_indices == ()

    # 2. Unsorted / duplicate indices normalize to sorted ascending unique tuples.
    pf_unsorted = _make_compound_proto_form(
        stressed_syllable_indices=(3, 1, 3),
        stressed_vowel_indices=(3, 1, 1),
    )
    assert pf_unsorted.stressed_syllable_indices == (1, 3)
    assert pf_unsorted.stressed_vowel_indices == (1, 3)

    # 3. Negative indices are rejected.
    with pytest.raises(ValidationError):
        _make_compound_proto_form(stressed_vowel_indices=(-1, 3))
    with pytest.raises(ValidationError):
        _make_compound_proto_form(stressed_syllable_indices=(-2, 1))

    # 4. Seeding leftmost-head lexical compound (SYNTH_V14_FAM_01 CONCEPT_062):
    #    primary ˈ on vowel 1 (h ˈa), secondary ˌ on vowel 3 (j ˌa).
    pf_c062 = _make_compound_proto_form(
        stressed_vowel_index=1,
        stressed_vowel_indices=(1, 3),
    )
    seeded = seed_proto_form_stress_marks(pf_c062)
    assert seeded == ("k", "o", "¹³", "h", "ˈa", "⁵⁵", "+", "t", "i", "⁵³", "j", "ˌa", "²²")

    # 5. Seeding rightmost-head final-stress compound (SP-C1 direction):
    #    primary ˈ on vowel 3 (j ˈa), secondary ˌ on vowel 1 (h ˌa).
    pf_final = _make_compound_proto_form(
        stressed_vowel_index=3,
        stressed_vowel_indices=(1, 3),
    )
    assert seed_proto_form_stress_marks(pf_final) == (
        "k", "o", "¹³", "h", "ˌa", "⁵⁵", "+", "t", "i", "⁵³", "j", "ˈa", "²²",
    )

    # 6. Replay N02->L03 unstressed vowel shifts on seeded CONCEPT_062: 0 mismatches!
    fam01_n02_tones = {
        "A1": "⁵⁵",
        "A2": "²²",
        "B1": "³⁵",
        "B2": "¹³",
        "C1": "⁵³",
        "C2": "¹¹",
    }
    cfg = ToneConstraintConfig(
        tone_regime="complex",
        tone_domain="omnisyllabic_contour",
        affix_tone_policy="toneless",
        sandhi_regime="right_dominant",
        minor_presyllable_neutral=False,
    )
    eng = ForwardRuleEngine(
        syllable_grammar=SyllableGrammar(max_onset=1, max_coda=1),
        tone_inventory=fam01_n02_tones,
        tone_constraint_config=cfg,
    )
    r_push = eng.parse("{i, u} > {ɨ, ʉ} / _ @unstressed", operation=ForwardRuleOperation.SUBSTITUTE)
    r_raise = eng.parse("{e, o, ɛ} > {i, u, ɪ} / _ @unstressed", operation=ForwardRuleOperation.SUBSTITUTE)
    trace = eng.apply_cascade([r_push, r_raise], seeded, tone_inventory=fam01_n02_tones)
    assert trace.predicted_segments == (
        "k", "u", "¹³", "h", "ˈa", "⁵⁵", "+", "t", "ɨ", "⁵³", "j", "ˌa", "²²",
    )


def test_item43_evaluate_branch_rules_axis_seeds_compound_secondary_stress() -> None:
    """evaluate_branch_rules_axis seeds primary ˈ + secondary ˌ before fallback replay on lexical compounds."""
    pf_n02 = _make_compound_proto_form(
        node_id="N02",
        concept_id="CONCEPT_062",
        stressed_vowel_index=1,
        stressed_vowel_indices=(1, 3),
        stressed_syllable_index=1,
        stressed_syllable_indices=(1, 3),
    )
    fam01_n02_tones = {
        "A1": "⁵⁵",
        "A2": "²²",
        "B1": "³⁵",
        "B2": "¹³",
        "C1": "⁵³",
        "C2": "¹¹",
    }
    truth = SynthPhyloTruthBundle(
        bundle_root="/tmp/fam_test",
        truth_dir="/tmp/fam_test/truth",
        family_id="FAM_TEST",
        tree_newick="(L03:1.0,L04:1.0)N02;",
        manifest=SynthPhyloManifest(
            schema_version="synthphylo-manifest-v1",
            generator_version="1.0.0",
            family_id="FAM_TEST",
            dataset_id="FAM_TEST",
            created_utc="2026-01-01T00:00:00Z",
            seed=1,
            preset="standard",
            cldf_files=("forms.csv",),
            num_leaves=2,
            num_concepts=1,
            num_forms=2,
        ),
        proto_lexicons=SynthPhyloProtoLexicons(
            schema_version="synthphylo-truth-v1.1",
            family_id="FAM_TEST",
            dataset_id="FAM_TEST",
            root_node_id="N02",
            newick="(L03:1.0,L04:1.0)N02;",
            proto_forms=(pf_n02,),
            node_inventories={"N02": ("k", "h", "t", "j", "o", "a", "i", "u", "ɨ")},
            node_tone_realizations={"N02": fam01_n02_tones, "L03": fam01_n02_tones},
            node_tone_regimes={"N02": "complex", "L03": "complex"},
            node_tone_domains={"N02": "omnisyllabic_contour", "L03": "omnisyllabic_contour"},
            node_stress_systems={"N02": "lexical", "L03": "lexical"},
        ),
        branch_rules=SynthPhyloBranchRulesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id="FAM_TEST",
            rules=(
                SynthPhyloBranchRule(
                    branch_id="N02->L03",
                    rule_id="R_N02_to_L03_0000_push",
                    step_order=0,
                    time_from_root_ky=0.5,
                    rule_family="vowel_shift",
                    operation="substitute",
                    dsl_projection="{i, u} > {ɨ, ʉ} / _ @unstressed",
                    target_symbols=("i", "u"),
                    explicit_mapping={"i": "ɨ", "u": "ʉ"},
                    affected_form_count=1,
                ),
                SynthPhyloBranchRule(
                    branch_id="N02->L03",
                    rule_id="R_N02_to_L03_0000",
                    step_order=1,
                    time_from_root_ky=0.6,
                    rule_family="vowel_shift",
                    operation="substitute",
                    dsl_projection="{e, o, ɛ} > {i, u, ɪ} / _ @unstressed",
                    target_symbols=("e", "o", "ɛ"),
                    explicit_mapping={"e": "i", "o": "u", "ɛ": "ɪ"},
                    affected_form_count=1,
                ),
            ),
        ),
        events=SynthPhyloEventsFile(
            schema_version="synthphylo-truth-v1.1",
            family_id="FAM_TEST",
            events=(),
        ),
        derivation_traces=SynthPhyloDerivationTracesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id="FAM_TEST",
            edges=(),
        ),
        cldf_truth=SynthPhyloCldfTruth(forms_loans=()),
        rule_extensions=None,
    )

    # Inferred rules match BOTH unstressed shifts (including i -> ɨ in compound domain 2,
    # which ONLY fires when secondary stress ˌ is seeded on j ˌa so t i is unstressed!).
    inferred = [
        InferredBranchRule(
            parent_id="N02",
            child_id="L03",
            rule_id="inf_1",
            step_order=0,
            operation="substitute",
            dsl="{i, u} > {ɨ, ʉ} / _ @unstressed",
        ),
        InferredBranchRule(
            parent_id="N02",
            child_id="L03",
            rule_id="inf_2",
            step_order=1,
            operation="substitute",
            dsl="{e, o, ɛ} > {i, u, ɪ} / _ @unstressed",
        ),
    ]
    res = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=inferred,
        branch_to_true_path={("N02", "L03"): ("N02->L03",)},
        inferred_node_proto_forms={},
        matched_node_map={"N02": "N02", "L03": "L03"},
    )
    assert res.rule_extension_overall.f1 == pytest.approx(1.0)
    assert len(res.matched_rules) == 2
