"""Iteration-14 cognate-reconstruction parity & regression tests (CR-1a, CR-1b, synthphylo_rules).

Covers:
1. CR-1a: Consonant-only ``METATHESIS`` across syllable-final standalone Chao tone
   tokens in ``ForwardRuleEngine._apply_segmental_with_autosegmental_tones``
   (keeping overt ``'-'`` and ``'+'`` boundaries and non-syllabic ``C+C -> C``
   ``COALESCE`` strictly blocked).
2. CR-1b: Category-preserving ``_evolve_tone_inventory_for_register_split`` matching
   SynthPhylo's ``_resolve_target`` (``{cat}1``/``{cat}2`` when ``h != l``, keeping
   ``cat: h`` when unsplit, checking ``<chao>@checked`` first for checked categories,
   and falling back to Chao-keyed evolution for raw Chao or already-split ``1``/``2``
   keys) + non-mutating ``dataclasses.replace`` evolution of ``ToneConstraintConfig``
   with strict replace-not-union semantics on checked-tone fields.
3. ``synthphylo_rules._merge_tone_constraint_event_details`` strict replace-not-union
   semantics on ``checked_tone_categories``, ``checked_opening_map``,
   ``checked_opening_chao_map``, and ``checked_chao_tones`` (plus cleanup of stale
   ``*_json`` shadow keys).
4. Live-bundle regressions against ``SYNTH_V15_FAM_02`` (all 3 ``METATHESIS`` rules
   ``8 / 8`` forms + ``evaluate_branch_rules_axis`` ``metathesis`` recall ``1.000``
   ``3 / 3``) and ``SYNTH_V15_FAM_04`` (``0 / 617`` mismatches across all 10 branches
   with parent ``tone_inventory`` auto-evolution across ``R_N03_to_L02_0004_reg``).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from cognate_reconstruction.evaluation.synthphylo_rules import (
    InferredBranchRule,
    _merge_tone_constraint_event_details,
    evaluate_branch_rules_axis,
)
from cognate_reconstruction.ingestion.synthphylo import (
    SynthPhyloSimulationEvent,
    load_synthphylo_truth_bundle,
)
from cognate_reconstruction.phonology.prosody import (
    SyllableGrammar,
    analyze_prosodic_word,
)
from cognate_reconstruction.phonology.tonal import (
    ToneConstraintConfig,
    extract_nucleus_docked_tones,
    identify_affix_token_roles,
    is_chao_tone_token,
    reconcile_and_constrain_tones,
    serialize_bare_with_docked_tones,
)
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.schemas.forward import ForwardRuleOperation

_V15_AUDIT_ROOT = Path("/Users/acraev/Work/cognate-reconstruction/runs/synthphylo_v15_audit")


# ---------------------------------------------------------------------------
# 1. CR-1a: Consonant-Only METATHESIS Across Syllable-Final Tone Tokens
# ---------------------------------------------------------------------------


def test_cr1a_consonant_metathesis_crosses_syllable_final_tone_and_preserves_blocks() -> None:
    """Consonant-only METATHESIS swaps coda/onset across Chao tone while keeping -/+/C+C blocked."""
    eng = ForwardRuleEngine()
    meta_rule = eng.parse(
        r"[-continuant, -sonorant, -syllabic] $LIQUID > \2 \1 / $VOWEL _",
        operation=ForwardRuleOperation.METATHESIS,
        rule_id="R_meta",
    )

    # 1. Basic consonant-only metathesis across syllable-final tone (no cfg):
    #    nucleus tone stays docked on ˈu and re-serializes after new coda r.
    step = eng.apply_rule(meta_rule, ("s", "ˈu", "k", "⁴⁴", "r", "i"))
    assert step.applied is True
    assert step.output_segments == ("s", "ˈu", "r", "⁴⁴", "k", "i")

    # 2. With checked-tone opening + left-dominant sandhi config:
    #    opening checked p -> r triggers D (⁴⁴) -> A (¹¹) and spreads ¹¹ to syllable 2.
    cfg = ToneConstraintConfig(
        tone_regime="complex",
        tone_domain="omnisyllabic_contour",
        affix_tone_policy="toneless",
        sandhi_regime="left_dominant",
        minor_presyllable_neutral=False,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
        checked_opening_chao_map={"⁴⁴": "¹¹"},
        checked_chao_tones=("⁴⁴",),
    )
    tinv = {"A": "¹¹", "B": "⁵⁵", "C": "³³", "D": "⁴⁴"}
    step_sandhi = eng.apply_rule(
        meta_rule,
        ("ⁿd", "a", "p", "⁴⁴", "r", "a", "ŋ", "⁵⁵"),
        tone_inventory=tinv,
        tone_constraint_config=cfg,
    )
    assert step_sandhi.applied is True
    assert step_sandhi.output_segments == ("ⁿd", "a", "r", "¹¹", "p", "a", "ŋ", "¹¹")

    # 3. Overt '-' and '+' boundaries remain strictly blocked (with or without tone).
    for blocked_segs in (
        ("s", "ˈu", "k", "-", "r", "i"),
        ("s", "ˈu", "k", "⁴⁴", "-", "r", "i"),
        ("s", "ˈu", "k", "+", "r", "i"),
        ("s", "ˈu", "k", "⁴⁴", "+", "r", "i"),
    ):
        step_blk = eng.apply_rule(meta_rule, blocked_segs)
        assert step_blk.applied is False
        assert step_blk.output_segments == blocked_segs

    # 4. Non-syllabic C+C -> C COALESCE across an intervening tone token remains blocked.
    coal_cc = eng.parse("k r > x", operation=ForwardRuleOperation.COALESCE)
    step_coal = eng.apply_rule(coal_cc, ("s", "ˈu", "k", "⁴⁴", "r", "i"))
    assert step_coal.applied is False
    assert step_coal.output_segments == ("s", "ˈu", "k", "⁴⁴", "r", "i")

    # 5. Vowel-involving METATHESIS across an internal tone token remains blocked.
    meta_vc = eng.parse(
        r"$VOWEL $LIQUID > \2 \1",
        operation=ForwardRuleOperation.METATHESIS,
    )
    step_vc = eng.apply_rule(meta_vc, ("s", "a", "⁴⁴", "r", "i", "⁵⁵"))
    assert step_vc.applied is False
    assert step_vc.output_segments == ("s", "a", "⁴⁴", "r", "i", "⁵⁵")


# ---------------------------------------------------------------------------
# 2. CR-1b: Category-Preserving Register Split Inventory & Config Replacement
# ---------------------------------------------------------------------------


def test_cr1b_evolve_tone_inventory_preserves_categories_and_handles_edge_cases() -> None:
    """_evolve_tone_inventory_for_register_split matches SynthPhylo category naming & fallbacks."""
    eng = ForwardRuleEngine()

    # 1. Exact FAM_04 N03->L02 split: {'A','B','C','D'} -> {'A1'..'D2'}.
    reg_fam04 = eng.parse(
        "REGISTROGENESIS_ONSET: {v, z, ɣ, ʒ} > {f, s, x, ʃ} / _ @onset "
        "& REGISTER:=L "
        "& TONE_SPLIT_H:={²²>⁴⁴,²⁴>⁵¹,³³>³⁵,Ø>⁵⁵,Ø@checked>⁴⁴,⁵⁵>⁵⁵} "
        "& TONE_SPLIT_L:={²²>²²,²⁴>³¹,³³>¹³,Ø>²¹,Ø@checked>²²,⁵⁵>²¹} "
        "& AFFIX_TONE:=toneless",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
        rule_id="R_N03_to_L02_0004_reg",
    )
    parent_n03 = {"A": "⁵⁵", "B": "³³", "C": "²⁴", "D": "²²"}
    evolved_l02 = ForwardRuleEngine._evolve_tone_inventory_for_register_split(
        parent_n03,
        reg_fam04,
        checked_tone_categories=("D",),
    )
    assert evolved_l02 == {
        "A1": "⁵⁵",
        "A2": "²¹",
        "B1": "³⁵",
        "B2": "¹³",
        "C1": "⁵¹",
        "C2": "³¹",
        "D1": "⁴⁴",
        "D2": "²²",
    }

    # Idempotent on already post-split inventory.
    assert (
        ForwardRuleEngine._evolve_tone_inventory_for_register_split(
            evolved_l02, reg_fam04, checked_tone_categories=("D1", "D2")
        )
        == evolved_l02
    )

    # 2. Checked/smooth Chao collision resolved via <chao>@checked first.
    reg_collision = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset "
        "& REGISTER:=L "
        "& TONE_SPLIT_H:={⁴⁴>⁵⁵,⁴⁴@checked>⁴⁴} "
        "& TONE_SPLIT_L:={⁴⁴>²¹,⁴⁴@checked>²²}",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
    )
    evolved_coll = ForwardRuleEngine._evolve_tone_inventory_for_register_split(
        {"A": "⁴⁴", "D": "⁴⁴"},
        reg_collision,
        checked_tone_categories=("D",),
    )
    assert evolved_coll == {"A1": "⁵⁵", "A2": "²¹", "D1": "⁴⁴", "D2": "²²"}

    # 3. Unsplit category (h == l or omitted) keeps cat: h / cat: old_chao.
    reg_unsplit_d = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset "
        "& REGISTER:=L "
        "& TONE_SPLIT_H:={⁵⁵>⁵⁵,²²>⁴⁴} "
        "& TONE_SPLIT_L:={⁵⁵>²¹,²²>⁴⁴}",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
    )
    evolved_unsplit = ForwardRuleEngine._evolve_tone_inventory_for_register_split(
        {"A": "⁵⁵", "B": "³³", "D": "²²"},
        reg_unsplit_d,
        checked_tone_categories=("D",),
    )
    assert evolved_unsplit == {"A1": "⁵⁵", "A2": "²¹", "B": "³³", "D": "⁴⁴"}

    # 4. Plain Chao-keyed parent map stays on Chao-keyed path (no '⁵⁵1'/'⁵⁵2').
    chao_parent = {"⁵⁵": "⁵⁵", "³³": "³³", "²⁴": "²⁴", "²²": "²²"}
    evolved_chao = ForwardRuleEngine._evolve_tone_inventory_for_register_split(
        chao_parent, reg_fam04
    )
    assert all(is_chao_tone_token(k) for k in evolved_chao)
    assert set(evolved_chao.values()) == {"⁵⁵", "²¹", "³⁵", "¹³", "⁵¹", "³¹", "⁴⁴", "²²"}

    # 4b. Category-keyed SIMPLE -> COMPLEX split with Ø@checked emits D1/D2 structurally.
    reg_s2c = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset "
        "& REGISTER:=L "
        "& TONE_SPLIT_H:={⁵⁵>⁵⁵,¹¹>³⁵,Ø>³⁵,Ø@checked>⁴⁴} "
        "& TONE_SPLIT_L:={⁵⁵>³¹,¹¹>¹¹,Ø>¹¹,Ø@checked>²²}",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
    )
    evolved_s2c = ForwardRuleEngine._evolve_tone_inventory_for_register_split(
        {"H": "⁵⁵", "L": "¹¹"}, reg_s2c
    )
    assert evolved_s2c == {
        "H1": "⁵⁵",
        "H2": "³¹",
        "L1": "³⁵",
        "L2": "¹¹",
        "D1": "⁴⁴",
        "D2": "²²",
    }

    # 5. Already-split 1/2 categories splitting again fall back cleanly without minting A11/A12.
    reg_resplit = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset "
        "& REGISTER:=L "
        "& TONE_SPLIT_H:={⁵⁵>⁵⁵,²¹>³¹} "
        "& TONE_SPLIT_L:={⁵⁵>⁴⁴,²¹>¹¹}",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
    )
    evolved_resplit = ForwardRuleEngine._evolve_tone_inventory_for_register_split(
        {"A1": "⁵⁵", "A2": "²¹", "D": "³³"},
        reg_resplit,
        checked_tone_categories=("D",),
    )
    assert evolved_resplit["D"] == "³³"
    assert not any(k.endswith(("11", "12", "21", "22")) for k in evolved_resplit)
    assert set(evolved_resplit.values()) == {"⁵⁵", "⁴⁴", "³¹", "¹¹", "³³"}


def test_cr1b_evolve_tone_constraint_config_replaces_stale_checked_fields_immutably() -> None:
    """eff_tone_cfg uses dataclasses.replace and replaces (never unions) stale checked Chao values."""
    eng = ForwardRuleEngine()

    # Collision scenario: pre-split checked D='⁴⁴' opened to A='¹¹'.
    # Post-split: A1='⁵⁵', A2='³¹', C1='⁴⁴', C2='²²', D1='³³', D2='¹¹'.
    # Notice pre-split checked '⁴⁴' is NOW smooth C1='⁴⁴'!
    # Stale checked_chao_tones=('⁴⁴',) and checked_opening_chao_map={'⁴⁴': '¹¹'} MUST be replaced!
    parent_inv = {"A": "¹¹", "C": "²⁴", "D": "⁴⁴"}
    parent_cfg = ToneConstraintConfig(
        tone_regime="complex",
        tone_domain="omnisyllabic_contour",
        affix_tone_policy="toneless",
        sandhi_regime="none",
        minor_presyllable_neutral=False,
        checked_tone_categories=("D",),
        checked_opening_map={"D": "A"},
        checked_opening_chao_map={"⁴⁴": "¹¹"},
        checked_chao_tones=("⁴⁴",),
    )
    reg_rule = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset "
        "& REGISTER:=L "
        "& TONE_SPLIT_H:={¹¹>⁵⁵,²⁴>⁴⁴,⁴⁴>³³,Ø>⁵⁵,Ø@checked>³³} "
        "& TONE_SPLIT_L:={¹¹>³¹,²⁴>²²,⁴⁴>¹¹,Ø>³¹,Ø@checked>¹¹} "
        "& AFFIX_TONE:=toneless",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
    )

    evolved_inv = ForwardRuleEngine._evolve_tone_inventory_for_register_split(
        parent_inv, reg_rule, checked_tone_categories=parent_cfg.checked_tone_categories
    )
    evolved_cfg = ForwardRuleEngine._evolve_tone_constraint_config_for_register_split(
        parent_cfg, parent_inv, evolved_inv, reg_rule
    )
    assert evolved_cfg is not None
    assert evolved_cfg is not parent_cfg

    # Original parent_cfg must be completely unmutated.
    assert parent_cfg.checked_tone_categories == ("D",)
    assert dict(parent_cfg.checked_opening_map) == {"D": "A"}
    assert dict(parent_cfg.checked_opening_chao_map) == {"⁴⁴": "¹¹"}
    assert parent_cfg.checked_chao_tones == ("⁴⁴",)

    # Evolved cfg must REPLACE stale values, never union them.
    assert evolved_cfg.checked_tone_categories == ("D1", "D2")
    assert dict(evolved_cfg.checked_opening_map) == {"D1": "A1", "D2": "A2"}
    assert evolved_cfg.checked_chao_tones == ("³³", "¹¹")
    assert "⁴⁴" not in evolved_cfg.checked_chao_tones
    assert dict(evolved_cfg.checked_opening_chao_map) == {"³³": "⁵⁵", "¹¹": "³¹"}
    assert "⁴⁴" not in evolved_cfg.checked_opening_chao_map

    # Cascade test: REGISTROGENESIS_ONSET followed by coda deletion (p > Ø / _ #).
    # 1) Checked word p a p ⁴⁴ -> p a p ³³ -> coda loss opens D1 ('³³') -> A1 ('⁵⁵')!
    # 2) Smooth word p a n ²⁴ -> p a n ⁴⁴ (C1) -> coda n > Ø MUST keep smooth C1 ('⁴⁴'),
    #    NOT wrongly reopen '⁴⁴' -> '¹¹' via stale pre-split checked_opening_chao_map!
    del_coda_p = eng.parse("p > Ø / _ #", operation=ForwardRuleOperation.DELETE)
    del_coda_n = eng.parse("n > Ø / _ #", operation=ForwardRuleOperation.DELETE)
    tr_checked = eng.apply_cascade(
        [reg_rule, del_coda_p],
        ("p", "a", "p", "⁴⁴"),
        tone_inventory=parent_inv,
        tone_constraint_config=parent_cfg,
    )
    assert tr_checked.predicted_segments == ("p", "a", "⁵⁵")

    tr_smooth = eng.apply_cascade(
        [reg_rule, del_coda_n],
        ("p", "a", "n", "²⁴"),
        tone_inventory=parent_inv,
        tone_constraint_config=parent_cfg,
    )
    assert tr_smooth.predicted_segments == ("p", "a", "⁴⁴")

    # Already post-split cfg (e.g. L02 with D1->B1, D2->C2) is preserved untouched.
    l02_inv = {
        "A1": "⁵⁵",
        "A2": "²¹",
        "B1": "³⁵",
        "B2": "¹³",
        "C1": "⁵¹",
        "C2": "³¹",
        "D1": "⁴⁴",
        "D2": "²²",
    }
    l02_cfg = ToneConstraintConfig(
        tone_regime="complex",
        tone_domain="omnisyllabic_contour",
        checked_tone_categories=("D1", "D2"),
        checked_opening_map={"D1": "B1", "D2": "C2"},
        checked_opening_chao_map={"⁴⁴": "³⁵", "²²": "³¹"},
        checked_chao_tones=("⁴⁴", "²²"),
    )
    reg_fam04 = eng.parse(
        "REGISTROGENESIS_ONSET: {v, z, ɣ, ʒ} > {f, s, x, ʃ} / _ @onset "
        "& REGISTER:=L "
        "& TONE_SPLIT_H:={²²>⁴⁴,²⁴>⁵¹,³³>³⁵,Ø>⁵⁵,Ø@checked>⁴⁴,⁵⁵>⁵⁵} "
        "& TONE_SPLIT_L:={²²>²²,²⁴>³¹,³³>¹³,Ø>²¹,Ø@checked>²²,⁵⁵>²¹}",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
    )
    kept_cfg = ForwardRuleEngine._evolve_tone_constraint_config_for_register_split(
        l02_cfg, l02_inv, l02_inv, reg_fam04
    )
    assert kept_cfg == l02_cfg


# ---------------------------------------------------------------------------
# 3. synthphylo_rules.py: Replace-Not-Union on tone_constraint_config_json
# ---------------------------------------------------------------------------


def test_synthphylo_rules_merge_tone_constraint_replaces_stale_checked_fields() -> None:
    """_merge_tone_constraint_event_details replaces checked fields & pops stale *_json shadows."""
    parent_cfg = {
        "affix_tone_policy": "toneless",
        "allow_contour_on_checked": False,
        "checked_chao_tones": ["⁴⁴"],
        "checked_opening_chao_map": {"⁴⁴": "¹¹"},
        "checked_opening_map": {"D": "A"},
        "checked_tone_categories": ["D"],
        "float_dock_direction": "left",
        "max_targets_per_tbu": 3,
        "minor_presyllable_neutral": False,
        "sandhi_regime": "left_dominant",
        "tone_domain": "omnisyllabic_contour",
        "tone_regime": "complex",
    }

    # 1. Tone drift updating checked_opening_chao_map (⁴⁴:¹¹ -> ⁴⁴:³⁴) via tone_constraint_config_json.
    ev_drift = SynthPhyloSimulationEvent(
        event_id="EVT_TDRIFT_1",
        branch_id="N05->L07",
        step_order=12,
        time_from_root_ky=2.0,
        event_kind="tone_drift",
        details={
            "checked_opening_map_json": '{"D": "A"}',
            "checked_tone_categories": "D",
            "tone_map_json": '{"A": "³⁴", "B": "³³", "C": "⁵⁵", "D": "⁴⁴"}',
            "tone_constraint_config_json": json.dumps(
                {
                    "checked_chao_tones": ["⁴⁴"],
                    "checked_opening_chao_map": {"⁴⁴": "³⁴"},
                    "checked_opening_map": {"D": "A"},
                    "checked_tone_categories": ["D"],
                }
            ),
        },
    )
    after_drift = _merge_tone_constraint_event_details(parent_cfg, ev_drift)
    assert after_drift is not None
    assert after_drift["checked_opening_chao_map"] == {"⁴⁴": "³⁴"}
    assert after_drift["checked_opening_map"] == {"D": "A"}
    assert after_drift["checked_tone_categories"] == ["D"]
    assert after_drift["checked_chao_tones"] == ["⁴⁴"]
    assert "checked_opening_map_json" not in after_drift
    # Parent dict must remain untouched.
    assert parent_cfg["checked_opening_chao_map"] == {"⁴⁴": "¹¹"}

    # 2. Register split replacing D -> D1, D2 and {⁴⁴:³⁴} -> {³³:³⁵, ¹¹:²²} (no union!).
    ev_split = SynthPhyloSimulationEvent(
        event_id="EVT_REG_2",
        branch_id="N05->L07",
        step_order=15,
        time_from_root_ky=2.5,
        event_kind="tonogenesis",
        details={
            "checked_opening_map_json": '{"D1": "B1", "D2": "C2"}',
            "checked_tone_categories": "D1,D2",
            "tone_constraint_config_json": json.dumps(
                {
                    "checked_chao_tones": ["³³", "¹¹"],
                    "checked_opening_chao_map": {"³³": "³⁵", "¹¹": "²²"},
                    "checked_opening_map": {"D1": "B1", "D2": "C2"},
                    "checked_tone_categories": ["D1", "D2"],
                }
            ),
        },
    )
    after_split = _merge_tone_constraint_event_details(after_drift, ev_split)
    assert after_split is not None
    assert after_split["checked_tone_categories"] == ["D1", "D2"]
    assert after_split["checked_opening_map"] == {"D1": "B1", "D2": "C2"}
    assert after_split["checked_opening_chao_map"] == {"³³": "³⁵", "¹¹": "²²"}
    assert after_split["checked_chao_tones"] == ["³³", "¹¹"]
    assert "D" not in after_split["checked_tone_categories"]
    assert "⁴⁴" not in after_split["checked_opening_chao_map"]

    # 3. Tone drift eliminating checked tones replaces all 4 checked fields with empty values.
    ev_drop_d = SynthPhyloSimulationEvent(
        event_id="EVT_TDRIFT_3",
        branch_id="N02->L03",
        step_order=0,
        time_from_root_ky=1.0,
        event_kind="tone_drift",
        details={
            "checked_opening_map_json": None,
            "checked_tone_categories": None,
            "tone_map_json": '{"A": "¹¹", "B": "⁵⁵", "C": "³³"}',
            "tone_constraint_config_json": json.dumps(
                {
                    "checked_chao_tones": [],
                    "checked_opening_chao_map": {},
                    "checked_opening_map": {},
                    "checked_tone_categories": [],
                }
            ),
        },
    )
    after_drop = _merge_tone_constraint_event_details(after_split, ev_drop_d)
    assert after_drop is not None
    assert after_drop["checked_tone_categories"] == []
    assert after_drop["checked_opening_map"] == {}
    assert after_drop["checked_opening_chao_map"] == {}
    assert after_drop["checked_chao_tones"] == []

    # 4. Legacy/minimal tone_drift event without tone_constraint_config_json re-derives
    #    checked_opening_chao_map & checked_chao_tones from tone_map_json (no stale ⁴⁴:¹¹!).
    ev_minimal_drift = SynthPhyloSimulationEvent(
        event_id="EVT_TDRIFT_MIN",
        branch_id="N05->L07",
        step_order=12,
        time_from_root_ky=2.0,
        event_kind="tone_drift",
        details={
            "checked_opening_map_json": '{"D": "A"}',
            "checked_tone_categories": "D",
            "tone_map_json": '{"A": "³⁴", "B": "³³", "C": "⁵⁵", "D": "⁴⁴"}',
        },
    )
    after_min = _merge_tone_constraint_event_details(parent_cfg, ev_minimal_drift)
    assert after_min is not None
    assert after_min["checked_opening_chao_map"] == {"⁴⁴": "³⁴"}
    assert after_min["checked_chao_tones"] == ["⁴⁴"]
    assert "checked_opening_map_json" not in after_min


# ---------------------------------------------------------------------------
# 4. Live-Bundle Regressions: SYNTH_V15_FAM_02 & SYNTH_V15_FAM_04
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_V15_AUDIT_ROOT / "SYNTH_V15_FAM_02" / "truth").is_dir(),
    reason="SYNTH_V15_FAM_02 audit bundle not present on disk",
)
def test_live_v15_fam02_metathesis_8_of_8_and_eval_recall_1_0() -> None:
    """SYNTH_V15_FAM_02: all 3 METATHESIS rules match 8/8 forms & evaluate_branch_rules_axis scores 3/3."""
    fam_dir = _V15_AUDIT_ROOT / "SYNTH_V15_FAM_02"
    truth = load_synthphylo_truth_bundle(fam_dir)
    pl = json.loads((fam_dir / "truth" / "proto_lexicons.json").read_text(encoding="utf-8"))
    br = json.loads((fam_dir / "truth" / "branch_rules.json").read_text(encoding="utf-8"))
    rext = json.loads((fam_dir / "truth" / "rule_extensions.json").read_text(encoding="utf-8"))
    fpc = json.loads((fam_dir / "truth" / "full_phoneme_classes.json").read_text(encoding="utf-8"))

    p_classes = {
        c["class_id"]: tuple(c["members"])
        for c in fpc.get("classes", [])
        if c["class_id"] not in ("V", "C")
    }
    proto_forms: dict[str, dict[str, tuple[str, ...]]] = {}
    for pf in pl["proto_forms"]:
        proto_forms.setdefault(pf["node_id"], {})[pf["concept_id"]] = tuple(pf["tokens"])

    # 1. Verify all 3 METATHESIS rules match 8 / 8 citation forms.
    meta_rule_ids = {"R_N05_to_L07_0002", "R_N02_to_L03_0003", "R_N03_to_L02_0003"}
    total_meta_forms = 0
    matched_meta_forms = 0
    for rec in rext["rule_extensions"]:
        if rec["rule_id"] not in meta_rule_ids:
            continue
        bid = rec["branch_id"]
        p_node, _c_node = bid.split("->")
        gram = SyllableGrammar.from_mapping(pl["node_syllable_grammars"][p_node])
        cfg = {
            **pl["node_tone_constraint_configs"][p_node],
            "tone_regime": pl["node_tone_regimes"][p_node],
            "tone_domain": pl["node_tone_domains"][p_node],
        }
        inv = pl["node_tone_realizations"][p_node]
        stress_pol = pl["node_stress_systems"][p_node]
        eng = ForwardRuleEngine(
            phoneme_classes=p_classes,
            syllable_grammar=gram,
            tone_inventory=inv,
            tone_constraint_config=cfg,
        )
        b_rules = sorted(
            (r for r in br["rules"] if r["branch_id"] == bid),
            key=lambda x: x["step_order"],
        )
        target_rec = next(r for r in b_rules if r["rule_id"] == rec["rule_id"])
        pre_rules = [
            eng.parse(r["dsl_projection"], operation=r["operation"], rule_id=r["rule_id"])
            for r in b_rules
            if r["step_order"] < target_rec["step_order"]
        ]
        meta_rule = eng.parse(
            target_rec["dsl_projection"],
            operation=target_rec["operation"],
            rule_id=target_rec["rule_id"],
        )
        cit_triples = rec.get("citation_extension_triples") or rec["extension_triples"]
        for cid, _bef, _aft in cit_triples:
            total_meta_forms += 1
            cur = proto_forms[p_node][cid]
            if pre_rules:
                cur = eng.apply_cascade(
                    pre_rules, cur, active_stress_policy=stress_pol
                ).predicted_segments
            step = eng.apply_rule(meta_rule, cur, active_stress_policy=stress_pol)
            if step.applied:
                matched_meta_forms += 1
    assert total_meta_forms == 8
    assert matched_meta_forms == 8

    # 2. Verify full N03->L02 CONCEPT_021 derivation: ⁿd a p ⁴⁴ r a ŋ ⁵⁵ -> ⁿdz ˈaː ¹¹ p a ŋ ¹¹.
    gram_n03 = SyllableGrammar.from_mapping(pl["node_syllable_grammars"]["N03"])
    cfg_n03 = {
        **pl["node_tone_constraint_configs"]["N03"],
        "tone_regime": pl["node_tone_regimes"]["N03"],
        "tone_domain": pl["node_tone_domains"]["N03"],
    }
    eng_n03 = ForwardRuleEngine(
        phoneme_classes=p_classes,
        syllable_grammar=gram_n03,
        tone_inventory=pl["node_tone_realizations"]["N03"],
        tone_constraint_config=cfg_n03,
    )
    rules_n03_l02 = [
        eng_n03.parse(r["dsl_projection"], operation=r["operation"], rule_id=r["rule_id"])
        for r in sorted(
            (x for x in br["rules"] if x["branch_id"] == "N03->L02"),
            key=lambda x: x["step_order"],
        )
    ]
    tr_c21 = eng_n03.apply_cascade(
        rules_n03_l02,
        proto_forms["N03"]["CONCEPT_021"],
        active_stress_policy=pl["node_stress_systems"]["N03"],
    )
    assert tr_c21.predicted_segments == ("ⁿdz", "ˈaː", "¹¹", "p", "a", "ŋ", "¹¹")

    # 3. Verify evaluate_branch_rules_axis scores metathesis recall == 1.000 (3 / 3).
    inferred_rules: list[InferredBranchRule] = []
    branch_to_true_path: dict[tuple[str, str], tuple[str, ...]] = {}
    all_nodes: set[str] = set()
    for r in sorted(
        truth.branch_rules.rules,
        key=lambda x: (x.branch_id, x.step_order, x.rule_id),
    ):
        p_n, c_n = r.branch_id.split("->")
        all_nodes.add(p_n)
        all_nodes.add(c_n)
        branch_to_true_path[(p_n, c_n)] = (r.branch_id,)
        inferred_rules.append(
            InferredBranchRule(
                rule_id=r.rule_id,
                parent_id=p_n,
                child_id=c_n,
                step_order=r.step_order,
                dsl=r.dsl_projection,
                operation=r.operation,
            )
        )
    eval_res = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=inferred_rules,
        branch_to_true_path=branch_to_true_path,
        inferred_node_proto_forms=proto_forms,
        matched_node_map={n: n for n in all_nodes},
    )
    meta_scores = eval_res.per_operation["metathesis"]
    assert meta_scores.true_positives == 3
    assert meta_scores.false_positives == 0
    assert meta_scores.false_negatives == 0
    assert meta_scores.recall == pytest.approx(1.0)
    assert meta_scores.precision == pytest.approx(1.0)


@pytest.mark.skipif(
    not (_V15_AUDIT_ROOT / "SYNTH_V15_FAM_04" / "truth").is_dir(),
    reason="SYNTH_V15_FAM_04 audit bundle not present on disk",
)
def test_live_v15_fam04_all_10_branches_0_of_617_mismatches_with_parent_tone_inv() -> None:
    """SYNTH_V15_FAM_04: ForwardRuleEngine auto-evolving parent tone_inventory matches 617/617 (0 mismatches)."""
    fam_dir = _V15_AUDIT_ROOT / "SYNTH_V15_FAM_04"
    truth = load_synthphylo_truth_bundle(fam_dir)
    pl = json.loads((fam_dir / "truth" / "proto_lexicons.json").read_text(encoding="utf-8"))
    ev_raw = json.loads((fam_dir / "truth" / "events.json").read_text(encoding="utf-8"))
    br = json.loads((fam_dir / "truth" / "branch_rules.json").read_text(encoding="utf-8"))
    fpc = json.loads((fam_dir / "truth" / "full_phoneme_classes.json").read_text(encoding="utf-8"))

    p_classes = {
        c["class_id"]: tuple(c["members"])
        for c in fpc.get("classes", [])
        if c["class_id"] not in ("V", "C")
    }
    node_forms: dict[str, dict[str, tuple[str, ...]]] = {}
    for pf in pl["proto_forms"]:
        node_forms.setdefault(pf["node_id"], {})[pf["concept_id"]] = tuple(pf["tokens"])
    with (fam_dir / "truth" / "cldf_truth" / "forms_loans.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["Raw_Form_ID"].endswith("_citation"):
                node_forms.setdefault(row["Raw_Language_ID"], {})[row["Parameter_ID"]] = tuple(
                    row["Segments"].split()
                )

    ev_by_id = {e.event_id: e for e in truth.events.events}
    branches = sorted({e["branch_id"] for e in ev_raw["events"] if e.get("branch_id")})
    assert len(branches) == 10

    total_checked = 0
    mismatches: list[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = []

    for bid in branches:
        p_n, c_n = bid.split("->")
        parent_inv = dict(pl["node_tone_realizations"][p_n])
        gram = SyllableGrammar.from_mapping(pl["node_syllable_grammars"][p_n])
        parent_cfg_dict = {
            **pl["node_tone_constraint_configs"][p_n],
            "tone_regime": pl["node_tone_regimes"][p_n],
            "tone_domain": pl["node_tone_domains"][p_n],
        }
        eng = ForwardRuleEngine(phoneme_classes=p_classes, syllable_grammar=gram)

        b_rules = sorted(
            (r for r in br["rules"] if r["branch_id"] == bid),
            key=lambda x: (x["step_order"], x["rule_id"]),
        )
        b_drifts = sorted(
            (
                e
                for e in ev_raw["events"]
                if e["branch_id"] == bid and e["event_kind"] == "tone_drift"
            ),
            key=lambda x: (x["step_order"], x["event_id"]),
        )
        parsed_by_id = {
            r["rule_id"]: eng.parse(
                r["dsl_projection"], operation=r["operation"], rule_id=r["rule_id"]
            )
            for r in b_rules
        }
        bad_cids = {
            cid
            for e in ev_raw["events"]
            if e["branch_id"] == bid
            and e["event_kind"] in ("borrowing", "semantic_shift", "noise", "morphology")
            for cid in (e.get("affected_concept_ids") or ())
        }
        cids = sorted(
            cid for cid in node_forms[p_n] if cid in node_forms[c_n] and cid not in bad_cids
        )

        # On branches without tone_drift (including N03->L02 with R_N03_to_L02_0004_reg!),
        # run apply_cascade directly from parent tone_inventory & parent tone_constraint_config!
        if not b_drifts:
            cascade_rules = [parsed_by_id[r["rule_id"]] for r in b_rules]
            for cid in cids:
                total_checked += 1
                tr = eng.apply_cascade(
                    cascade_rules,
                    node_forms[p_n][cid],
                    tone_inventory=parent_inv,
                    tone_constraint_config=parent_cfg_dict,
                )
                if tr.predicted_segments != node_forms[c_n][cid]:
                    mismatches.append((bid, cid, tr.predicted_segments, node_forms[c_n][cid]))
            continue

        # On branches with chronological tone_drift events, interleave rules & tone_drift.
        timeline: list[tuple[int, int, str, str, dict]] = []
        for r in b_rules:
            timeline.append((r["step_order"], 0, r["rule_id"], "rule", r))
        for e in b_drifts:
            timeline.append((e["step_order"], 1, e["event_id"], "tone_drift", e))
        timeline.sort()

        for cid in cids:
            total_checked += 1
            cur = node_forms[p_n][cid]
            cur_inv = dict(parent_inv)
            cur_cfg_dict = dict(parent_cfg_dict)
            cur_cfg = ToneConstraintConfig.from_mapping(cur_cfg_dict)
            for _step, _ord, _id, kind, obj in timeline:
                if kind == "rule":
                    parsed = parsed_by_id[obj["rule_id"]]
                    st = eng.apply_rule(
                        parsed,
                        cur,
                        syllable_grammar=gram,
                        tone_inventory=cur_inv,
                        tone_constraint_config=cur_cfg,
                    )
                    cur = st.output_segments
                    if parsed.operation == ForwardRuleOperation.REGISTROGENESIS_ONSET and (
                        parsed.tone_split_high or parsed.tone_split_low
                    ):
                        prev_inv = cur_inv
                        cur_inv = eng._evolve_tone_inventory_for_register_split(
                            prev_inv,
                            parsed,
                            checked_tone_categories=(
                                cur_cfg.checked_tone_categories if cur_cfg is not None else None
                            ),
                        )
                        cur_cfg = eng._evolve_tone_constraint_config_for_register_split(
                            cur_cfg, prev_inv, cur_inv, parsed
                        )
                else:
                    d = obj["details"]
                    new_inv = json.loads(d["tone_map_json"])
                    chao_remap: dict[str, str] = {}
                    if d.get("kind") == "flip_flop":
                        ca, cb = d["cat_a"], d["cat_b"]
                        chao_remap[cur_inv[ca]] = new_inv[ca]
                        chao_remap[cur_inv[cb]] = new_inv[cb]
                    elif d.get("kind") == "contour_shift":
                        cat = d["category"]
                        chao_remap[cur_inv[cat]] = new_inv[cat]
                    elif d.get("merged_from") and d.get("merged_into"):
                        chao_remap[cur_inv[d["merged_from"]]] = new_inv[d["merged_into"]]
                    cur_cfg_dict = _merge_tone_constraint_event_details(
                        cur_cfg_dict, ev_by_id[obj["event_id"]]
                    )
                    cur_cfg = ToneConstraintConfig.from_mapping(cur_cfg_dict)
                    remapped = tuple(
                        chao_remap.get(tok, tok) if is_chao_tone_token(tok) else tok
                        for tok in cur
                    )
                    if cur_cfg is not None:
                        pros = analyze_prosodic_word(remapped, syllable_grammar=gram)
                        bare, _orig, docked, was_chk, _ht, _bp = extract_nucleus_docked_tones(
                            remapped, pros
                        )
                        tones_in = {nid: (None, ch) for nid, ch in docked.items()}
                        aff = identify_affix_token_roles(bare, docked_tone_by_idx=tones_in)
                        tones_out = reconcile_and_constrain_tones(
                            bare,
                            tones_in,
                            was_checked_by_nuc=was_chk,
                            tone_map=new_inv,
                            config=cur_cfg,
                            syllable_grammar=gram,
                            affix_roles=aff,
                        )
                        cur = serialize_bare_with_docked_tones(
                            bare,
                            {nid: ch for nid, (_, ch) in tones_out.items()},
                            syllable_grammar=gram,
                        )
                    else:
                        cur = remapped
                    cur_inv = new_inv
            if cur != node_forms[c_n][cid]:
                mismatches.append((bid, cid, cur, node_forms[c_n][cid]))

    assert total_checked == 617
    assert mismatches == []

    # Spot-check the 4 previously failing N03->L02 left-dominant sandhi forms:
    # all must end in smooth A1 ('⁵⁵'), NEVER checked D2 ('²²').
    eng_n03 = ForwardRuleEngine(
        phoneme_classes=p_classes,
        syllable_grammar=SyllableGrammar.from_mapping(pl["node_syllable_grammars"]["N03"]),
    )
    rules_n03 = [
        eng_n03.parse(r["dsl_projection"], operation=r["operation"], rule_id=r["rule_id"])
        for r in sorted(
            (x for x in br["rules"] if x["branch_id"] == "N03->L02"),
            key=lambda x: (x["step_order"], x["rule_id"]),
        )
    ]
    n03_cfg = {
        **pl["node_tone_constraint_configs"]["N03"],
        "tone_regime": pl["node_tone_regimes"]["N03"],
        "tone_domain": pl["node_tone_domains"]["N03"],
    }
    for cid in ("CONCEPT_035", "CONCEPT_049", "CONCEPT_058", "CONCEPT_079"):
        tr = eng_n03.apply_cascade(
            rules_n03,
            node_forms["N03"][cid],
            tone_inventory=pl["node_tone_realizations"]["N03"],
            tone_constraint_config=n03_cfg,
        )
        assert tr.predicted_segments == node_forms["L02"][cid]
        assert tr.predicted_segments[-1] == "⁵⁵"
