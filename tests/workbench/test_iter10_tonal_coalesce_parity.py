"""Iteration-10 SynthPhylo tonal COALESCE & COMPENSATORY_LENGTHENING parity tests.

Covers Opus #316 consensus for SYNTH_V11_FAM_04 Bug 1:
- Exact 4-step SynthPhylo coalesced-vowel tone merge (`chao_to_targets` ->
  `normalize_tone_targets` -> `tmap` / `realize_tone_autosegment` ->
  `resolve_redocked_tone_category`), proving superiority over naive "contour beats level".
- Multi-slot target matching across standalone tone tokens for `V + V` and syllabic
  `V + C` `COALESCE` / `COMPENSATORY_LENGTHENING` while strictly blocking tone-skipping
  on non-syllabic (`V + C -> C`, `C + C -> C`) coalescence and across `+` boundaries.
- Open-syllable, closed-syllable (post-coda tone placement), one-sided tone, multi-match,
  `-` boundary retention/cleanup, and lossless `FormAnalysis` index remapping.
- Active tone inventory resolution (`tone_inventory` arg, engine default, `source_forms` /
  `TONE:=...` fallback, explicit empty `()` unconstrained mode) and `synthphylo_rules`
  `node_tone_inventories` threading + tone-stripped segmental change extraction.
"""

from __future__ import annotations

import pytest

from cognate_reconstruction.evaluation.synthphylo_eval import _infer_rule_change_segments
from cognate_reconstruction.evaluation.synthphylo_rules import (
    InferredBranchRule,
    _apply_dsl_rule_to_tokens,
    evaluate_branch_rules_axis,
)
from cognate_reconstruction.ingestion.synthphylo import (
    SynthPhyloBranchRule,
    SynthPhyloMorphemeSlice,
    SynthPhyloProtoForm,
    SynthPhyloRuleExtensionRecord,
    SynthPhyloRuleExtensions,
    load_synthphylo_truth_bundle,
)
from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    chao_to_targets,
    merge_coalesced_tones,
    normalize_tone_targets,
    realize_tone_autosegment,
    resolve_redocked_tone_category,
)
from cognate_reconstruction.schemas.evidence import EvidencePiece, FormAnalysis
from cognate_reconstruction.schemas.forward import ForwardRuleOperation

FAM04_L06_STEP29_TONE_MAP: dict[str, str] = {
    "A1": "⁵⁵",
    "A2": "²¹",
    "C1": "⁵¹",
    "C2": "¹³",
    "D1": "⁴⁴",
    "D2": "²²",
}


# ---------------------------------------------------------------------------
# 1. Exact 4-step SynthPhylo coalesced-vowel tone merge primitives
# ---------------------------------------------------------------------------


def test_synthphylo_4step_tone_merge_primitives() -> None:
    """Verify exact SynthPhylo 4-step temporal target merge vs naive heuristics."""
    assert chao_to_targets("¹³", max_targets=2) == ("L", "M")
    assert chao_to_targets("⁵⁵", max_targets=2) == ("H",)
    assert chao_to_targets("⁵¹", max_targets=2) == ("H", "L")
    assert normalize_tone_targets(("L", "M", "H"), max_targets=2) == ("L", "H")
    assert normalize_tone_targets(("H", "L", "M"), max_targets=2) == ("H", "M")
    assert realize_tone_autosegment(("L", "H"), max_targets=2) == "¹⁵"
    assert realize_tone_autosegment(("H", "M"), max_targets=2) == "⁵³"

    # FAM_04 CONCEPT_039: ¹³ (L,M) + ⁵⁵ (H) -> (L,H) = ¹⁵ -> snaps to C2='¹³'
    assert resolve_redocked_tone_category("¹⁵", "¹³", FAM04_L06_STEP29_TONE_MAP) == "C2"
    assert merge_coalesced_tones("¹³", "⁵⁵", tone_map=FAM04_L06_STEP29_TONE_MAP) == "¹³"

    # FAM_04 CONCEPT_042: ⁵⁵ (H) + ⁵¹ (H,L) -> (H,L) = ⁵¹ -> C1='⁵¹'
    assert merge_coalesced_tones("⁵⁵", "⁵¹", tone_map=FAM04_L06_STEP29_TONE_MAP) == "⁵¹"

    # ¹¹ + ⁵⁵ -> rising (L, H): unconstrained '¹⁵', snapped to rising '³⁵' or '¹³'
    assert merge_coalesced_tones("¹¹", "⁵⁵", tone_map={}) == "¹⁵"
    assert (
        merge_coalesced_tones(
            "¹¹", "⁵⁵", tone_map={"A1": "⁵⁵", "A2": "¹¹", "B1": "³⁵", "C1": "⁵¹"}
        )
        == "³⁵"
    )
    assert merge_coalesced_tones("¹¹", "⁵⁵", tone_map=FAM04_L06_STEP29_TONE_MAP) == "¹³"

    # ⁵⁵ + ¹³ -> (H, M) = '⁵³' (disproves naive "contour beats level" which would emit '¹³'!)
    assert merge_coalesced_tones("⁵⁵", "¹³", tone_map={}) == "⁵³"
    assert (
        merge_coalesced_tones(
            "⁵⁵", "¹³", tone_map={"A1": "⁵⁵", "B1": "⁵³", "C2": "¹³"}
        )
        == "⁵³"
    )
    # In L06 inventory without '⁵³', '⁵³' (mean 4.0) snaps to '⁴⁴' (d=1.0), not '¹³' (d=4.0)
    assert merge_coalesced_tones("⁵⁵", "¹³", tone_map=FAM04_L06_STEP29_TONE_MAP) == "⁴⁴"

    # Direct seq_key lookup in tone_map (e.g. {"LH": "²⁴"})
    assert (
        merge_coalesced_tones(
            "¹¹", "⁵⁵", tone_map={"H": "⁴⁴", "L": "²²", "LH": "²⁴", "HL": "⁴²"}
        )
        == "²⁴"
    )

    # Strictly 1-digit level tone inventory -> max_t=1 keeps first target
    assert merge_coalesced_tones("⁵", "¹", tone_map={"H": "⁵", "M": "³", "L": "¹"}) == "⁵"
    assert merge_coalesced_tones("¹", "⁵", tone_map={"H": "⁵", "M": "³", "L": "¹"}) == "¹"


# ---------------------------------------------------------------------------
# 2. V + V tonal COALESCE: open, closed, one-sided, multi-match, boundaries
# ---------------------------------------------------------------------------


def test_vv_tonal_coalesce_open_closed_onesided_and_boundaries() -> None:
    """Verify exact splicing across open/closed syllables, one-sided tones, and boundaries."""
    eng = ForwardRuleEngine(tone_inventory=FAM04_L06_STEP29_TONE_MAP)
    r_uu = eng.parse("u u > uː", operation=ForwardRuleOperation.COALESCE, rule_id="COAL_UU")

    # FAM_04 CONCEPT_039 & CONCEPT_042 (open + open)
    s39 = eng.apply_rule(r_uu, ("n", "u", "¹³", "u", "⁵⁵"))
    assert s39.applied is True
    assert s39.output_segments == ("n", "uː", "¹³")

    s42 = eng.apply_rule(r_uu, ("h", "u", "⁵⁵", "u", "⁵¹"))
    assert s42.applied is True
    assert s42.output_segments == ("h", "uː", "⁵¹")

    # Bare engine (no explicit tone_inventory) still resolves FAM_04 forms from attested tones
    bare = ForwardRuleEngine()
    assert bare.apply_rule(r_uu, ("n", "u", "¹³", "u", "⁵⁵")).output_segments == (
        "n",
        "uː",
        "¹³",
    )
    assert bare.apply_rule(r_uu, ("h", "u", "⁵⁵", "u", "⁵¹")).output_segments == (
        "h",
        "uː",
        "⁵¹",
    )

    # Explicit empty tone_inventory=() emits unconstrained SynthPhylo autosegmental contours
    assert eng.apply_rule(
        r_uu, ("p", "u", "¹¹", "u", "⁵⁵"), tone_inventory=()
    ).output_segments == ("p", "uː", "¹⁵")
    assert eng.apply_rule(
        r_uu, ("p", "u", "⁵⁵", "u", "¹³"), tone_inventory=()
    ).output_segments == ("p", "uː", "⁵³")

    # Closed second syllable: merged tone sits post-coda after 'k', no stale/duplicate tones!
    s_closed = eng.apply_rule(r_uu, ("n", "u", "¹³", "u", "k", "⁵⁵"))
    assert s_closed.applied is True
    assert s_closed.output_segments == ("n", "uː", "k", "¹³")

    # Closed second syllable followed by a third syllable: third syllable stays untouched
    s_closed_3 = eng.apply_rule(r_uu, ("n", "u", "¹³", "u", "k", "⁵⁵", "t", "a", "³³"))
    assert s_closed_3.applied is True
    assert s_closed_3.output_segments == ("n", "uː", "k", "¹³", "t", "a", "³³")

    # One-sided tones kept unchanged (Opus #316 (c))
    assert eng.apply_rule(r_uu, ("n", "u", "¹³", "u")).output_segments == (
        "n",
        "uː",
        "¹³",
    )
    assert eng.apply_rule(r_uu, ("n", "u", "¹³", "u", "k")).output_segments == (
        "n",
        "uː",
        "k",
        "¹³",
    )
    assert eng.apply_rule(r_uu, ("n", "u", "u", "⁵⁵")).output_segments == (
        "n",
        "uː",
        "⁵⁵",
    )
    assert eng.apply_rule(r_uu, ("n", "u", "u", "k", "⁵⁵")).output_segments == (
        "n",
        "uː",
        "k",
        "⁵⁵",
    )

    # Multiple matches and 3-vowel hiatus (left-to-right non-overlapping)
    assert eng.apply_rule(
        r_uu, ("n", "u", "¹³", "u", "⁵⁵", "t", "u", "⁵⁵", "u", "⁵¹")
    ).output_segments == ("n", "uː", "¹³", "t", "uː", "⁵¹")
    assert eng.apply_rule(
        r_uu, ("n", "u", "¹³", "u", "⁵⁵", "u", "⁵¹")
    ).output_segments == ("n", "uː", "¹³", "u", "⁵¹")

    # Boundaries: transparent across '-', strictly blocked across '+', tone stays before suffix '-'
    assert eng.apply_rule(r_uu, ("n", "u", "¹³", "-", "u", "⁵⁵")).output_segments == (
        "n",
        "uː",
        "¹³",
    )
    assert eng.apply_rule(
        r_uu, ("n", "u", "¹³", "u", "⁵⁵", "-", "k")
    ).output_segments == ("n", "uː", "¹³", "-", "k")
    s_cmpd = eng.apply_rule(r_uu, ("n", "u", "¹³", "+", "u", "⁵⁵"))
    assert s_cmpd.applied is False
    assert s_cmpd.output_segments == ("n", "u", "¹³", "+", "u", "⁵⁵")


# ---------------------------------------------------------------------------
# 3. V + C / C + C COALESCE & COMPENSATORY_LENGTHENING (Opus #316 (b), (d))
# ---------------------------------------------------------------------------


def test_vc_cc_coalesce_and_compensatory_lengthening_with_tones() -> None:
    """Verify V+C nasal coalescence, CL with tones & '-', and non-syllabic tone-skip guard."""
    eng = ForwardRuleEngine(tone_inventory=FAM04_L06_STEP29_TONE_MAP)

    # V + C tautomorphemic nasal coalescence: tone follows coda 'n'
    r_vn = eng.parse("u n > ũ / _ #", operation=ForwardRuleOperation.COALESCE, rule_id="VN")
    assert eng.apply_rule(r_vn, ("u", "n", "³⁵")).output_segments == ("ũ", "³⁵")
    # V + C across affix '-' where tone sits before '-'
    assert eng.apply_rule(r_vn, ("p", "u", "¹³", "-", "n")).output_segments == (
        "p",
        "ũ",
        "¹³",
    )

    # COMPENSATORY_LENGTHENING: tautomorphemic coda + tone, suffix coda with tone before '-',
    # and continuing affix retaining '-' + tone (Opus #316 (d))
    r_cl = eng.parse(
        "{a, i, u} s > \\1[+long] / _ @coda",
        operation=ForwardRuleOperation.COMPENSATORY_LENGTHENING,
        rule_id="CL_S",
    )
    assert eng.apply_rule(r_cl, ("t", "a", "s", "⁵⁵")).output_segments == (
        "t",
        "aː",
        "⁵⁵",
    )
    assert eng.apply_rule(r_cl, ("t", "a", "⁵⁵", "-", "s")).output_segments == (
        "t",
        "aː",
        "⁵⁵",
    )
    assert eng.apply_rule(
        r_cl, ("t", "a", "s", "⁵⁵", "t", "a", "¹³")
    ).output_segments == ("t", "aː", "⁵⁵", "t", "a", "¹³")

    # Continuing affix across '-' with internal tone on unconditioned CL
    r_cl_uncond = eng.parse(
        "a s > aː",
        operation=ForwardRuleOperation.COMPENSATORY_LENGTHENING,
        rule_id="CL_UNCOND",
    )
    assert eng.apply_rule(
        r_cl_uncond, ("t", "a", "⁵⁵", "-", "s", "t", "a", "³³")
    ).output_segments == ("t", "aː", "⁵⁵", "-", "t", "a", "³³")

    # V + V tagged as COMPENSATORY_LENGTHENING also merges tones cleanly
    r_cl_vv = eng.parse(
        "u u > uː",
        operation=ForwardRuleOperation.COMPENSATORY_LENGTHENING,
        rule_id="CL_VV",
    )
    assert eng.apply_rule(r_cl_vv, ("n", "u", "¹³", "u", "⁵⁵")).output_segments == (
        "n",
        "uː",
        "¹³",
    )

    # C + C -> C coalescence: adjacent onset+medial matches, tone-separated does NOT skip tone
    r_pal = eng.parse(
        "[+anterior, +coronal, -syllabic] j > \\1[-back,+high]",
        operation=ForwardRuleOperation.COALESCE,
        rule_id="PAL",
    )
    assert eng.apply_rule(r_pal, ("t", "j", "u", "³²")).output_segments == (
        "tʲ",
        "u",
        "³²",
    )
    s_cc_sep = eng.apply_rule(r_pal, ("p", "a", "t", "³⁵", "j", "a", "⁵⁵"))
    assert s_cc_sep.applied is False
    assert s_cc_sep.output_segments == ("p", "a", "t", "³⁵", "j", "a", "⁵⁵")

    # V + C -> C (coal_is_v == False): never skips intervening tone or docks tone on consonant
    r_vc_cons = eng.parse(
        "u t > d", operation=ForwardRuleOperation.COALESCE, rule_id="VC_CONS"
    )
    s_vc_cons = eng.apply_rule(r_vc_cons, ("p", "u", "³⁵", "t", "a", "⁵⁵"))
    assert s_vc_cons.applied is False
    assert s_vc_cons.output_segments == ("p", "u", "³⁵", "t", "a", "⁵⁵")


# ---------------------------------------------------------------------------
# 4. Lossless FormAnalysis remapping & apply_cascade fallback inventory
# ---------------------------------------------------------------------------


def test_tonal_coalesce_form_analysis_remap_and_cascade_inventory() -> None:
    """Lossless FormAnalysis remap and cascade source_forms tone inventory fallback."""
    eng = ForwardRuleEngine(tone_inventory=FAM04_L06_STEP29_TONE_MAP)
    r_uu = eng.parse("u u > uː", operation=ForwardRuleOperation.COALESCE, rule_id="COAL_UU")

    for segs, expected in (
        (("n", "u", "¹³", "u", "⁵⁵"), ("n", "uː", "¹³")),
        (("n", "u", "¹³", "u", "k", "⁵⁵"), ("n", "uː", "k", "¹³")),
        (("n", "u", "¹³", "u", "k"), ("n", "uː", "k", "¹³")),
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
        step = eng.apply_rule(r_uu, segs, analysis=fa)
        assert step.output_segments == expected
        assert step.remapped_analysis is not None
        step.remapped_analysis.validate_segments(len(expected))

    # apply_cascade fallback: collects attested Chao tones from source_forms automatically
    bare = ForwardRuleEngine()
    r_s = bare.parse("s > h", operation=ForwardRuleOperation.SUBSTITUTE, rule_id="R1")
    r_h = bare.parse(
        "h > Ø / $VOWEL _ $VOWEL", operation=ForwardRuleOperation.DELETE, rule_id="R2"
    )
    r_c = bare.parse("u u > uː", operation=ForwardRuleOperation.COALESCE, rule_id="R3")

    batch_forms = (
        ("n", "u", "¹³", "h", "u", "⁵⁵"),
        ("s", "u", "⁵⁵", "s", "u", "⁵¹"),
        ("p", "u", "¹¹", "h", "u", "⁵⁵"),
        ("k", "a", "³⁵"),
    )
    tr39 = bare.apply_cascade(
        (r_s, r_h, r_c), batch_forms[0], concept_id="C039", source_forms=batch_forms
    )
    tr42 = bare.apply_cascade(
        (r_s, r_h, r_c), batch_forms[1], concept_id="C042", source_forms=batch_forms
    )
    tr_rise = bare.apply_cascade(
        (r_s, r_h, r_c), batch_forms[2], concept_id="C_RISE", source_forms=batch_forms
    )
    assert tr39.predicted_segments == ("n", "uː", "¹³")
    assert tr42.predicted_segments == ("h", "uː", "⁵¹")
    # ¹¹ + ⁵⁵ -> ¹⁵ snaps onto attested rising tone ('¹³' beats '³⁵' via host '¹¹' tie-break)
    assert tr_rise.predicted_segments == ("p", "uː", "¹³")

    # When only '³⁵' is the rising tone in source_forms, ¹¹ + ⁵⁵ snaps to '³⁵'
    tr_rise_35 = bare.apply_cascade(
        (r_s, r_h, r_c),
        ("p", "u", "¹¹", "h", "u", "⁵⁵"),
        source_forms=(("p", "u", "¹¹", "h", "u", "⁵⁵"), ("k", "a", "³⁵")),
    )
    assert tr_rise_35.predicted_segments == ("p", "uː", "³⁵")


# ---------------------------------------------------------------------------
# 5. synthphylo_rules & synthphylo_eval integration (tone-free change extraction)
# ---------------------------------------------------------------------------


def test_synthphylo_rules_tonal_coalesce_change_extraction_and_eval(tmp_path) -> None:
    """`_apply_dsl_rule_to_tokens`, `_infer_rule_change_segments`, and `evaluate_branch_rules_axis`."""
    catalog: dict[str, frozenset[str]] = {
        "VOWEL": frozenset({"a", "e", "i", "o", "u", "uː"}),
        "CONSONANT": frozenset({"n", "h", "k", "s"}),
    }

    # Open & closed tonal COALESCE emit clean segmental ('u u', 'uː') changes
    out_open, ch_open = _apply_dsl_rule_to_tokens(
        ("n", "u", "¹³", "u", "⁵⁵"),
        "u u > uː",
        "coalesce",
        catalog,
        tone_inventory=FAM04_L06_STEP29_TONE_MAP,
    )
    assert out_open == ("n", "uː", "¹³")
    assert ch_open == [("u u", "uː")]

    out_closed, ch_closed = _apply_dsl_rule_to_tokens(
        ("n", "u", "¹³", "u", "k", "⁵⁵"),
        "u u > uː",
        "coalesce",
        catalog,
        tone_inventory=FAM04_L06_STEP29_TONE_MAP,
    )
    assert out_closed == ("n", "uː", "k", "¹³")
    assert ch_closed == [("u u", "uː")]

    # `_infer_rule_change_segments` strips tone tokens on COALESCE spans
    eng = ForwardRuleEngine(tone_inventory=FAM04_L06_STEP29_TONE_MAP)
    step = eng.apply_rule(
        eng.parse("u u > uː", operation=ForwardRuleOperation.COALESCE),
        ("n", "u", "¹³", "u", "⁵⁵"),
    )
    assert _infer_rule_change_segments(
        ("n", "u", "¹³", "u", "⁵⁵"), step.output_segments, step
    ) == ("u u", "uː")

    # End-to-end `evaluate_branch_rules_axis` with `node_tone_inventories`
    from tests.workbench.test_wordlist_input_and_synthphylo_eval import (
        _build_synthetic_blind_bundle_for_eval,
    )

    bundle_root = _build_synthetic_blind_bundle_for_eval(tmp_path / "SYNTH_TONAL_COAL")
    truth = load_synthphylo_truth_bundle(bundle_root)
    coal_true_rule = SynthPhyloBranchRule(
        branch_id="N_Root->N_West",
        rule_id="R_COAL_TONAL",
        step_order=0,
        time_from_root_ky=0.5,
        rule_family="deletion_epenthesis",
        operation="coalesce",
        dsl_projection="u u > uː",
        target_symbols=("u",),
        explicit_mapping={"u+u": "uː"},
        affected_form_count=2,
    )
    coal_ext_rec = SynthPhyloRuleExtensionRecord(
        branch_id="N_Root->N_West",
        rule_id="R_COAL_TONAL",
        step_order=0,
        operation="coalesce",
        affected_concept_ids=("C039", "C042"),
        extension_triples=(("C039", "u u", "uː"), ("C042", "u u", "uː")),
    )
    truth_tonal = truth.model_copy(
        update={
            "branch_rules": truth.branch_rules.model_copy(
                update={"rules": (coal_true_rule,)}
            ),
            "rule_extensions": SynthPhyloRuleExtensions(
                schema_version="synthphylo-truth-v1.1",
                family_id=truth.family_id,
                dataset_id=truth.family_id,
                rule_extensions=(coal_ext_rec,),
            ),
        }
    )
    res = evaluate_branch_rules_axis(
        truth=truth_tonal,
        inferred_rules=(
            InferredBranchRule(
                rule_id="rCoal",
                parent_id="Root",
                child_id="Proto_West",
                step_order=0,
                operation="coalesce",
                dsl="u u > uː",
            ),
        ),
        branch_to_true_path={("Root", "Proto_West"): ("N_Root->N_West",)},
        inferred_node_proto_forms={
            "Root": {
                "C039": ("n", "u", "¹³", "u", "⁵⁵"),
                "C042": ("h", "u", "⁵⁵", "u", "⁵¹"),
            }
        },
        matched_node_map={"Root": "N_Root", "Proto_West": "N_West"},
        node_tone_inventories={"N_West": FAM04_L06_STEP29_TONE_MAP},
    )
    assert res.per_operation["coalesce"].f1 == pytest.approx(1.0)
    assert res.per_operation["coalesce"].true_positives == 1
    assert res.rule_extension_overall.f1 == pytest.approx(1.0)

    # Also verify fallback replay (rule_extensions=None) on tonal proto_forms!
    pf39 = SynthPhyloProtoForm(
        form_id="PF_39",
        node_id="N_Root",
        concept_id="C039",
        tokens=("n", "u", "¹³", "u", "⁵⁵"),
        morpheme_slices=(
            SynthPhyloMorphemeSlice(
                morph_id="M39",
                etymon_id="ETY_39",
                start_index=1,
                end_index=5,
                tokens=("n", "u", "¹³", "u", "⁵⁵"),
            ),
        ),
        etymon_id="ETY_39",
    )
    pf42 = SynthPhyloProtoForm(
        form_id="PF_42",
        node_id="N_Root",
        concept_id="C042",
        tokens=("h", "u", "⁵⁵", "u", "⁵¹"),
        morpheme_slices=(
            SynthPhyloMorphemeSlice(
                morph_id="M42",
                etymon_id="ETY_42",
                start_index=1,
                end_index=5,
                tokens=("h", "u", "⁵⁵", "u", "⁵¹"),
            ),
        ),
        etymon_id="ETY_42",
    )
    truth_tonal_fallback = truth.model_copy(
        update={
            "proto_lexicons": truth.proto_lexicons.model_copy(
                update={
                    "proto_forms": (pf39, pf42),
                    "node_tone_realizations": {"N_West": FAM04_L06_STEP29_TONE_MAP},
                }
            ),
            "branch_rules": truth.branch_rules.model_copy(
                update={"rules": (coal_true_rule,)}
            ),
            "rule_extensions": None,
        }
    )
    res_fb = evaluate_branch_rules_axis(
        truth=truth_tonal_fallback,
        inferred_rules=(
            InferredBranchRule(
                rule_id="rCoal",
                parent_id="Root",
                child_id="Proto_West",
                step_order=0,
                operation="coalesce",
                dsl="u u > uː",
            ),
        ),
        branch_to_true_path={("Root", "Proto_West"): ("N_Root->N_West",)},
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N_Root", "Proto_West": "N_West"},
    )
    assert res_fb.per_operation["coalesce"].f1 == pytest.approx(1.0)
    assert res_fb.per_operation["coalesce"].true_positives == 1
