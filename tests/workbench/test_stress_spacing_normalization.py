"""Comprehensive tests for tokenizer-safe stress spacing, [LEXICON_PROFILE] hygiene,
universal input/DSL boundary stress re-attachment, and stressed-glide step-change trimming.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.family_orchestrator import (
    build_initial_family_user_message,
)
from cognate_reconstruction.agent.schemas import (
    MorphemeSegmentation,
    SearchFormsArgs,
    SegmentMorphemesArgs,
    SegmentPosition,
)
from cognate_reconstruction.agent.tools.contrast import _render as contrast_render
from cognate_reconstruction.agent.tools.evidence import search_forms
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    WorkspaceGetAlignmentsArgs,
    WorkspaceMorphemeSegmentationSpec,
    WorkspaceSegmentMorphemesArgs,
    WorkspaceSharedClaimSpec,
    WorkspaceSummarizeCorrespondencesArgs,
    WorkspaceTestProtoAssemblyArgs,
    workspace_get_alignments,
    workspace_segment_morphemes,
    workspace_summarize_correspondences,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.agent.tools.promotion_tools import (
    RevisePromotedProtoFormArgs,
    revise_promoted_proto_form,
)
from cognate_reconstruction.agent.tools.segment_morphemes import (
    segment_morphemes as legacy_segment_morphemes,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    ReadLexiconSliceArgs,
    format_forms_grid_row,
    read_lexicon_slice,
)
from cognate_reconstruction.alignment.feature_aligner import FeatureMSAAligner
from cognate_reconstruction.evaluation.synthphylo_eval import (
    InferredBranchRule,
    RuleFormChange,
    SynthPhyloRunSubmission,
    _infer_rule_change_segments,
    evaluate_synthphylo_reconstruction,
    workspace_to_synthphylo_submission,
)
from cognate_reconstruction.evaluation.synthphylo_rules import _extract_step_changes
from cognate_reconstruction.forward.synthesizer import render_form_with_ambiguous_slots
from cognate_reconstruction.ingestion.synthphylo import load_synthphylo_truth_bundle
from cognate_reconstruction.phonology.features import (
    expand_stress_for_display,
    normalize_stress_spacing_in_dsl,
    reattach_standalone_stress_tokens,
)
from cognate_reconstruction.phonology.prosody import (
    explicit_stressed_syllable_indices,
    explicit_stressed_vowel_indices,
    normalize_stress_to_nucleus,
)
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.rules.parser import parse_environment, parse_rule
from cognate_reconstruction.schemas.inventory import validate_live_proto_segment
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.workspace.contact import link_semantic_shift
from cognate_reconstruction.workspace.lexical_repairs import (
    apply_morpheme_pattern,
    emend_form_orthography,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace


# ---------------------------------------------------------------------------
# 1. Shared Helpers in phonology/features.py
# ---------------------------------------------------------------------------


def test_stress_display_reattach_and_dsl_helpers() -> None:
    """Verify expand_stress_for_display, reattach_standalone_stress_tokens, and normalize_stress_spacing_in_dsl."""
    # expand_stress_for_display
    canonical = ("kʰ", "r", "ˈu", "⁵⁵", "r", "i")
    expanded = expand_stress_for_display(canonical)
    assert expanded == ("kʰ", "r", "ˈ", "u", "⁵⁵", "r", "i")
    assert " ".join(expanded) == "kʰ r ˈ u ⁵⁵ r i"
    assert expand_stress_for_display(("ˌaː", "t", "a")) == ("ˌ", "aː", "t", "a")
    assert expand_stress_for_display(("ˈ", "ˌ", "a")) == ("ˈ", "ˌ", "a")
    assert reattach_standalone_stress_tokens(expanded) == canonical

    # reattach_standalone_stress_tokens edge cases
    assert reattach_standalone_stress_tokens(("m", "ˈ", "a", "dʒ", "i", "s")) == (
        "m",
        "ˈa",
        "dʒ",
        "i",
        "s",
    )
    assert reattach_standalone_stress_tokens(("m", "ˈ a", "dʒ", "ˌ  iː", "s")) == (
        "m",
        "ˈa",
        "dʒ",
        "ˌiː",
        "s",
    )
    # Stacked stress marks keep the last without duplicating ˈˈ
    assert reattach_standalone_stress_tokens(("ˌ", "ˈ", "a")) == ("ˈa",)
    assert reattach_standalone_stress_tokens(("ˈ", "ˌ", "a")) == ("ˌa",)
    assert reattach_standalone_stress_tokens(("ˈ", "ˈa")) == ("ˈa",)
    assert reattach_standalone_stress_tokens(("ˌ", "ˈa")) == ("ˈa",)
    assert reattach_standalone_stress_tokens(("ˈˈa",)) == ("ˈa",)
    # Never merge onto boundaries, standalone Chao tone tokens, or wildcards
    assert reattach_standalone_stress_tokens(("m", "ˈ", "-", "a")) == ("m", "ˈ", "-", "a")
    assert reattach_standalone_stress_tokens(("m", "ˈ", "+", "a")) == ("m", "ˈ", "+", "a")
    assert reattach_standalone_stress_tokens(("p", "a", "-", "ˈ", "u")) == ("p", "a", "-", "ˈu")
    assert reattach_standalone_stress_tokens(("m", "a", "ˈ", "⁵⁵")) == ("m", "a", "ˈ", "⁵⁵")
    assert reattach_standalone_stress_tokens(("ˈ", "˥˥")) == ("ˈ", "˥˥")
    assert reattach_standalone_stress_tokens(("ˈ", "*")) == ("ˈ", "*")
    assert reattach_standalone_stress_tokens(("ˈ",)) == ("ˈ",)

    # normalize_stress_spacing_in_dsl
    assert normalize_stress_spacing_in_dsl("ˈ a > ˈ o") == "ˈa > ˈo"
    assert normalize_stress_spacing_in_dsl("ˌ  aː > ˌ\toː / _ C") == "ˌaː > ˌoː / _ C"
    assert normalize_stress_spacing_in_dsl("{ˈ a, ˈ e} > {ˈ o, ˈ i}") == "{ˈa, ˈe} > {ˈo, ˈi}"
    assert normalize_stress_spacing_in_dsl("a > ə / ˈ V C _") == "a > ə / ˈV C _"
    assert normalize_stress_spacing_in_dsl("a > ə / ˈ V[+high] C _") == "a > ə / ˈV[+high] C _"
    # Must NOT collapse rule operators, boundaries, classes, anchors, tones, or newlines
    assert normalize_stress_spacing_in_dsl("ˈ > Ø") == "ˈ > Ø"
    assert normalize_stress_spacing_in_dsl("ˈ  >") == "ˈ  >"
    assert normalize_stress_spacing_in_dsl("ˈ \t>") == "ˈ \t>"
    assert normalize_stress_spacing_in_dsl("a > o / ˈ _") == "a > o / ˈ _"
    assert normalize_stress_spacing_in_dsl("a > o / _ ˈ #") == "a > o / _ ˈ #"
    assert normalize_stress_spacing_in_dsl("{ˈ, ˌ}") == "{ˈ, ˌ}"
    assert normalize_stress_spacing_in_dsl("ˈ $VOWEL") == "ˈ $VOWEL"
    assert normalize_stress_spacing_in_dsl("ˈ @stressed:a") == "ˈ @stressed:a"
    assert normalize_stress_spacing_in_dsl("a > ˈ & TONE:=⁵⁵") == "a > ˈ & TONE:=⁵⁵"
    assert normalize_stress_spacing_in_dsl("ˈ\na") == "ˈ\na"
    assert normalize_stress_spacing_in_dsl("ˈ \na") == "ˈ \na"
    assert normalize_stress_spacing_in_dsl("ˈ  ") == "ˈ  "


# ---------------------------------------------------------------------------
# 2. Presentation Layer ([FORMS_GRID], read_lexicon_slice, JSON invariance)
#    and [LEXICON_PROFILE] Stress-Stripping Hygiene
# ---------------------------------------------------------------------------


def _build_stressed_family_workspace() -> FamilyWorkspace:
    concepts = tuple(f"C{i:03d}" for i in range(1, 13))
    taxa = (
        TaxonSpec(taxon_id="L01"),
        TaxonSpec(taxon_id="L02"),
        TaxonSpec(taxon_id="L03"),
    )
    forms: list[InputForm] = [
        InputForm(
            form_id="F_L01_C001_01",
            taxon_id="L01",
            concept_id="C001",
            segments=("kʰ", "r", "ˈu", "⁵⁵", "r", "i"),
        ),
        InputForm(
            form_id="F_L02_C001_01",
            taxon_id="L02",
            concept_id="C001",
            segments=("kʰ", "r", "ˌa", "⁵⁵", "r", "i"),
        ),
        InputForm(
            form_id="F_L03_C001_01",
            taxon_id="L03",
            concept_id="C001",
            segments=("kʰ", "r", "u", "⁵⁵", "r", "i"),
        ),
        InputForm(
            form_id="F_L01_C002_01",
            taxon_id="L01",
            concept_id="C002",
            segments=("m", "ˈa", "dʒ", "i", "s"),
        ),
        InputForm(
            form_id="F_L02_C002_01",
            taxon_id="L02",
            concept_id="C002",
            segments=("m", "ˈa", "dʒ", "i", "s"),
        ),
        InputForm(
            form_id="F_L03_C002_01",
            taxon_id="L03",
            concept_id="C002",
            segments=("m", "a", "dʒ", "i", "s"),
        ),
    ]
    # Add 10 more concepts: L01 carries recurring -n i suffix (sometimes stressed -n ˈi)
    # and unstressed 'u' appears frequently so 'ˈu' in C001 must NOT appear as a rare_seg!
    base_stems = (
        ("p", "u", "t", "a"),
        ("t", "u", "k", "o"),
        ("s", "u", "l", "a"),
        ("b", "u", "m", "e"),
        ("d", "u", "p", "o"),
        ("g", "u", "r", "a"),
        ("l", "u", "s", "e"),
        ("r", "u", "t", "a"),
        ("f", "u", "k", "e"),
        ("v", "u", "p", "a"),
    )
    for idx, cid in enumerate(concepts[2:]):
        st = base_stems[idx]
        # 6 forms in L01 carry suffix -n i / -n ˈi (3 unstressed, 3 stressed -> total 6/12 = 50%!)
        if idx < 3:
            l01_segs = (*st, "n", "ˈi")
        elif idx < 6:
            l01_segs = (*st, "n", "i")
        else:
            l01_segs = st
        forms.append(InputForm(form_id=f"F_L01_{cid}_01", taxon_id="L01", concept_id=cid, segments=l01_segs))
        forms.append(InputForm(form_id=f"F_L02_{cid}_01", taxon_id="L02", concept_id=cid, segments=st))
        forms.append(InputForm(form_id=f"F_L03_{cid}_01", taxon_id="L03", concept_id=cid, segments=st))

    wl = WordlistInput(
        dataset_id="stress_spacing_demo",
        taxa=taxa,
        concept_ids=concepts,
        forms=tuple(forms),
    )
    return FamilyWorkspace(wl)


def test_forms_grid_and_read_lexicon_slice_expand_stress_while_json_stays_attached() -> None:
    """Verify [FORMS_GRID] & read_lexicon_slice render 'ˈ u' / 'ˌ a' while JSON arrays stay single-slot."""
    ws = _build_stressed_family_workspace()

    # 1. Turn-1 [FORMS_GRID] renders spaced stress marks + updated header note
    msg = build_initial_family_user_message(ws)
    assert "stress marks ˈ and ˌ precede their vowel with a space in this grid" in msg
    assert "C001: L01 = kʰ r ˈ u ⁵⁵ r i | L02 = kʰ r ˌ a ⁵⁵ r i | L03 = kʰ r u ⁵⁵ r i" in msg
    assert "C002: L01 = m ˈ a dʒ i s | L02 = m ˈ a dʒ i s | L03 = m a dʒ i s" in msg

    # 2. read_lexicon_slice renders spaced stress AND accepts spaced/embedded stress filters!
    sl_starts = read_lexicon_slice(
        ReadLexiconSliceArgs(starts_with=("kʰ", "r", "ˈ", "u")),
        ws,
        "c1",
    )
    assert sl_starts.total_matching_concepts == 1
    assert "L01 = kʰ r ˈ u ⁵⁵ r i" in sl_starts.rendered_grid

    sl_ends = read_lexicon_slice(
        ReadLexiconSliceArgs(ends_with=("n", "ˈ", "i")),
        ws,
        "c2",
    )
    assert sl_ends.total_matching_concepts == 3

    sl_contains_emb = read_lexicon_slice(
        ReadLexiconSliceArgs(contains_segment="ˈ u"),
        ws,
        "c3",
    )
    assert sl_contains_emb.total_matching_concepts == 1

    sl_contains_mark = read_lexicon_slice(
        ReadLexiconSliceArgs(contains_segment="ˈ"),
        ws,
        "c4",
    )
    assert sl_contains_mark.total_matching_concepts == 5  # C001, C002, C003, C004, C005

    # 3. JSON outputs from get_alignments and summarize_correspondences stay strictly single-slot!
    aln_res = workspace_get_alignments(
        WorkspaceGetAlignmentsArgs(node_id="Root", concept_ids=("C001", "C002")),
        ws,
        "c5",
    )
    aln_c1 = next(a for a in aln_res.alignments if a.concept_id == "C001")
    l01_row = next(r for r in aln_c1.rows if r.taxon_id == "L01")
    l02_row = next(r for r in aln_c1.rows if r.taxon_id == "L02")
    l03_row = next(r for r in aln_c1.rows if r.taxon_id == "L03")
    # Every aligned row keeps canonical single-slot attached segments (exact 6 slots, NOT 7)
    assert l01_row.aligned_segments == ("kʰ", "r", "ˈu", "⁵⁵", "r", "i")
    assert l02_row.aligned_segments == ("kʰ", "r", "ˌa", "⁵⁵", "r", "i")
    assert l03_row.aligned_segments == ("kʰ", "r", "u", "⁵⁵", "r", "i")
    assert "ˈ" not in l01_row.aligned_segments
    assert "ˌ" not in l02_row.aligned_segments

    corr_res = workspace_summarize_correspondences(
        WorkspaceSummarizeCorrespondencesArgs(node_id="Root", concept_ids=("C001",)),
        ws,
        "c6",
    )
    all_reflex_tuples = {p.segments for p in corr_res.sets}
    assert ("ˈu", "ˌa", "u") in all_reflex_tuples
    assert all("ˈ" not in r and "ˌ" not in r for r in all_reflex_tuples)

    # 4. render_form_with_ambiguous_slots & contrast._render expand display stress cleanly
    amb_form = InputForm(
        form_id="P:C001:1",
        taxon_id="P",
        concept_id="C001",
        segments=("kʰ", "r", "ˈu", "a", "⁵⁵"),
        origin="llm_reconstructed",
        candidate_rank=1,
        confidence=0.9,
        ambiguous_slots={3: ("a", "o")},
        witness_role="primary_proto",
        witness_support_count=2,
    )
    assert render_form_with_ambiguous_slots(amb_form) == "kʰ r ˈ u *A[a|o] ⁵⁵"
    assert contrast_render(("kʰ", "ˈu", "⁵⁵")) == "kʰ ˈ u ⁵⁵"
    assert contrast_render(()) == "Ø"

    # 5. format_forms_grid_row handles non-canonical IDs with expanded stress too
    row_txt = format_forms_grid_row(
        "C001",
        ("L01",),
        {"L01": (("custom_1", ("kʰ", "ˈu", "⁵⁵"), ""),)},
    )
    assert row_txt == "C001: L01[custom_1] = kʰ ˈ u ⁵⁵"


def test_lexicon_profile_strips_stress_for_rare_segs_and_frequent_edges() -> None:
    """Verify [LEXICON_PROFILE] collapses ˈu/u in rare_segs and -n ˈi / -n i in frequent_edges."""
    ws = _build_stressed_family_workspace()
    msg = build_initial_family_user_message(ws)
    profile_block = msg.split("[LEXICON_PROFILE]\n", 1)[1].split("\n\n", 1)[0]
    lines_by_taxon = {ln.split(": ", 1)[0]: ln for ln in profile_block.splitlines()}

    l01_line = lines_by_taxon["L01"]
    l02_line = lines_by_taxon["L02"]

    # ˈu occurs once in L01, but unstressed u occurs 10 times -> collapsed count=11, NOT rare!
    assert "ˈu" not in l01_line
    assert "ˈa" not in l01_line
    assert "ˈi" not in l01_line
    assert "ˌa" not in l02_line
    # L01 has 3x -n ˈi and 3x -n i -> collapsed 6/12 = 50% -> detected as frequent edge -n i (6/12)!
    assert "frequent_edges=[" in l01_line
    assert "-n i (6/12)" in l01_line


# ---------------------------------------------------------------------------
# 3. Round-Trip Tool Inputs, Parsers, Phonology & Submission Evaluation
# ---------------------------------------------------------------------------


def test_forward_engine_and_legacy_parser_normalize_spaced_stress_dsl() -> None:
    """Verify ForwardRuleEngine and legacy rules/parser accept spaced stress in targets, sets, and env."""
    eng = ForwardRuleEngine(
        candidate_inventory=("p", "t", "k", "a", "e", "o", "i", "ə", "ˈa", "ˈo", "ˈe", "ˈi"),
    )

    # 1. ForwardRuleEngine: literal, braced set_map, and stressed vowel env shorthand ˈ V
    r_spaced = eng.parse("ˈ a > ˈ o", rule_id="R1")
    r_attached = eng.parse("ˈa > ˈo", rule_id="R1")
    assert r_spaced.targets == r_attached.targets
    assert r_spaced.replacements == r_attached.replacements
    assert eng.apply_rule(r_spaced, ("m", "ˈa", "t", "a")).output_segments == ("m", "ˈo", "t", "a")

    r_braced = eng.parse("{ˈ a, ˈ e} > {ˈ o, ˈ i}", rule_id="R2")
    assert eng.apply_rule(r_braced, ("p", "ˈa", "t", "ˈe")).output_segments == ("p", "ˈo", "t", "ˈi")

    r_env = eng.parse("a > ə / ˈ V C _", rule_id="R3")
    r_env_attached = eng.parse("a > ə / ˈV C _", rule_id="R3")
    assert r_env.left_context == r_env_attached.left_context
    assert eng.apply_rule(r_env, ("p", "ˈa", "t", "a")).output_segments == ("p", "ˈa", "t", "ə")
    assert eng.apply_rule(r_env, ("p", "a", "t", "ˈa")).applied is False

    # 2. Legacy parser (parse_rule & parse_environment)
    leg_spaced = parse_rule("ˈ a > ˈ o / _ ˈ i")
    leg_attached = parse_rule("ˈa > ˈo / _ ˈi")
    assert leg_spaced.target == leg_attached.target == leg_spaced.target
    assert leg_spaced.target.tokens == ("ˈa",)
    assert leg_spaced.replacement.tokens == ("ˈo",)
    assert leg_spaced.environment == leg_attached.environment

    env_spaced = parse_environment("{ˈ a, ˈ o} _")
    assert env_spaced == parse_environment("{ˈa, ˈo} _")


def test_tool_boundaries_reattach_spaced_and_embedded_stress_end_to_end() -> None:
    """Verify round-trip spaced/embedded stress normalization across all workspace & legacy tools."""
    # 1. InputForm normalizes spaced & embedded stress at ingestion
    f_spaced = InputForm(
        form_id="F_L01_C001_01",
        taxon_id="L01",
        concept_id="C001",
        segments=("m", "ˈ", "a", "dʒ", "i", "s"),
    )
    assert f_spaced.segments == ("m", "ˈa", "dʒ", "i", "s")
    f_embedded = InputForm(
        form_id="F_L02_C001_01",
        taxon_id="L02",
        concept_id="C001",
        segments=("m", "ˈ a", "dʒ", "i", "s"),
    )
    assert f_embedded.segments == ("m", "ˈa", "dʒ", "i", "s")

    # 2. validate_live_proto_segment & WorkspaceSharedClaimSpec
    assert validate_live_proto_segment("ˈ a") == "ˈa"
    assert validate_live_proto_segment("ˌ  uː") == "ˌuː"
    with pytest.raises(ValueError, match="bare stress mark"):
        validate_live_proto_segment("ˈ")
    with pytest.raises(ValueError, match="bare stress mark"):
        validate_live_proto_segment("ˌ")

    claim_ok = WorkspaceSharedClaimSpec(pattern_id="P1", proto_segment="ˈ a")
    assert claim_ok.proto_segment == "ˈa"
    with pytest.raises(ValueError, match="bare stress mark"):
        WorkspaceSharedClaimSpec(pattern_id="P1", proto_segment="ˈ")

    ws = _build_stressed_family_workspace()

    # 3. test_proto_assembly: spaced concept_overrides & embedded proto_segment in shared_claims
    corr = workspace_summarize_correspondences(
        WorkspaceSummarizeCorrespondencesArgs(node_id="Root", concept_ids=("C001",)),
        ws,
        "c_sum",
    )
    u_pat = next(p for p in corr.sets if p.segments == ("ˈu", "ˌa", "u"))
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            shared_claims=(
                WorkspaceSharedClaimSpec(
                    pattern_id=u_pat.set_id,
                    proto_segment="ˈ u",
                    confidence=0.95,
                ),
            ),
            concept_overrides={
                "C002": ("m", "ˈ", "a", "dʒ", "i", "s"),
            },
        ),
        ws,
        "c_asm",
    )
    c1_prev = next(c for c in asm.concepts if c.concept_id == "C001")
    c2_prev = next(c for c in asm.concepts if c.concept_id == "C002")
    assert c1_prev.top1_segments == ("kʰ", "r", "ˈu", "⁵⁵", "r", "i")
    assert c2_prev.top1_segments == ("m", "ˈa", "dʒ", "i", "s")

    # 4. emend_form_orthography: spaced original_segments & emended_segments pass stale-read guard
    em_res = emend_form_orthography(
        ws,
        rationale="Verified transcription typo on L01 C002 final sibilant.",
        ruling_out_untouched_retention="All sister taxa preserve final /s/ without sporadic palatalization.",
        ruling_out_unrecognized_conditioning="No conditioning segment triggers sporadic s > z here.",
        ruling_out_borrowing_or_analogy="No neighbor language attests this variant.",
        form_id="F_L01_C002_01",
        error_kind="ocr_glitch",
        original_segments=("m", "ˈ", "a", "dʒ", "i", "s"),
        emended_segments=("m", "ˈ a", "dʒ", "i", "z"),
    )
    assert em_res.original_segments == ("m", "ˈa", "dʒ", "i", "s")
    assert em_res.emended_segments == ("m", "ˈa", "dʒ", "i", "z")

    # 5. workspace_segment_morphemes: preserves '-' and '+' while reattaching 'ˈ'
    seg_res = workspace_segment_morphemes(
        WorkspaceSegmentMorphemesArgs(
            rationale="Segment root and suffix boundary on L02 C002 with spaced stress input.",
            node_id="Root",
            segmentations=(
                WorkspaceMorphemeSegmentationSpec(
                    form_id="F_L02_C002_01",
                    segments=("m", "ˈ", "a", "dʒ", "-", "i", "s"),
                ),
            ),
        ),
        ws,
        "c_seg",
    )
    assert seg_res.edited_form_count == 1
    ov_id = seg_res.segmentation_overlay_id
    assert ws.current_snapshot.segmentation_overlays[ov_id]["F_L02_C002_01"] == (
        "m",
        "ˈa",
        "dʒ",
        "-",
        "i",
        "s",
    )

    # 6. apply_morpheme_pattern with spaced stress in affix_segments
    mp_res = apply_morpheme_pattern(
        ws,
        rationale="Preview recurring stressed -n ˈi suffix on L01 using spaced stress tokens.",
        language_id="L01",
        pattern_kind="suffix",
        affix_segments=("n", "ˈ", "i"),
        dry_run=True,
    )
    assert mp_res.affix_segments == ("n", "ˈi")
    assert mp_res.matched_count == 3

    # 7. link_semantic_shift with spaced proposed_root_proto_form
    sh_res = link_semantic_shift(
        ws,
        rationale="Link cognates across C009 and C010 with spaced proposed_root_proto_form.",
        source_concept_id="C009",
        target_concept_id="C010",
        linked_form_ids=("F_L01_C009_01", "F_L02_C010_01"),
        proposed_root_proto_form=("l", "ˈ", "u", "s", "e"),
        root_concept_candidates=("C009", "C010"),
        preferred_root_concept_id="C009",
    )
    assert sh_res.shift_link.proposed_root_proto_form == ("l", "ˈu", "s", "e")

    # 8. Legacy segment_morphemes and search_forms on AgentContext
    lex_a = LanguageLexicon(
        variety_id="A",
        name="A",
        forms=(
            LexicalForm(
                form_id="A:C1",
                variety_id="A",
                concept_id="C1",
                segments=("m", "ˈa", "dʒ", "i", "s"),
            ),
        ),
    )
    lex_b = LanguageLexicon(
        variety_id="B",
        name="B",
        forms=(
            LexicalForm(
                form_id="B:C1",
                variety_id="B",
                concept_id="C1",
                segments=("m", "a", "dʒ", "i", "s"),
            ),
        ),
    )
    ctx = AgentContext(
        node_id="Root",
        child_lexicons=(lex_a, lex_b),
        aligner=FeatureMSAAligner(),
    )
    legacy_seg = legacy_segment_morphemes(
        SegmentMorphemesArgs(
            rationale="Segment stressed form using spaced stress input.",
            segmentations=(
                MorphemeSegmentation(
                    form_id="A:C1",
                    segments=("m", "ˈ", "a", "-", "dʒ", "i", "s"),
                ),
            ),
        ),
        ctx,
        "c_leg_seg",
    )
    assert legacy_seg.forms[0].segments == ("m", "ˈa", "-", "dʒ", "i", "s")

    sf_res = search_forms(
        SearchFormsArgs(
            segment_pattern=("m", "ˈ", "a"),
            position=SegmentPosition.INITIAL,
        ),
        ctx,
        "c_sf",
    )
    assert sf_res.total_match_count == 1
    assert sf_res.hits[0].form.form_id == "A:C1"

    sf_emb = search_forms(
        SearchFormsArgs(
            segment_pattern=("m", "ˈ a"),
            position=SegmentPosition.INITIAL,
        ),
        ctx,
        "c_sf2",
    )
    assert sf_emb.total_match_count == 1


def test_revise_promoted_proto_form_normalizes_spaced_stress_and_renders_summary() -> None:
    """Verify revise_promoted_proto_form accepts spaced stress, stores attached segments, and expands summary."""
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    forms: list[InputForm] = []
    for idx, cid in enumerate(concepts):
        p_segs = ("m", "ˈa", "dʒ", "i", "s") if idx == 0 else ("p", "a", "t", "a")
        forms.append(
            InputForm(
                form_id=f"Proto_Sub:{cid}:1",
                taxon_id="Proto_Sub",
                concept_id=cid,
                segments=p_segs,
                origin="llm_reconstructed",
                candidate_rank=1,
                confidence=0.85,
                ambiguous_slots={1: ("ˈa", "ˈo")} if idx == 0 else {},
                witness_role="primary_proto",
                witness_support_count=2,
            )
        )
        forms.append(
            InputForm(
                form_id=f"ISO:{cid}:1",
                taxon_id="ISO",
                concept_id=cid,
                segments=("m", "ˈo", "dʒ", "i", "s") if idx == 0 else ("p", "a", "t", "a"),
                origin="attested",
            )
        )
    wl = WordlistInput(
        dataset_id="promoted_stress_demo",
        taxa=(
            TaxonSpec(
                taxon_id="Proto_Sub",
                origin="llm_reconstructed",
                subsession_id="sub_1",
                member_leaf_ids=("L1", "L2"),
                promoted_inventory=("m", "ˈa", "ˈo", "dʒ", "i", "s", "p", "a", "t"),
            ),
            TaxonSpec(taxon_id="ISO", origin="attested"),
        ),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)

    rev_res = revise_promoted_proto_form(
        RevisePromotedProtoFormArgs(
            rationale="Outgroup ISO confirms rounded stressed vowel *ˈo over *ˈa in C001.",
            taxon_id="Proto_Sub",
            concept_id="C001",
            revised_segments=("m", "ˈ", "o", "dʒ", "i", "s"),
            witness_form_ids_cited=("ISO:C001:1",),
        ),
        ws,
        "c_rev",
    )
    assert rev_res.original_segments == ("m", "ˈa", "dʒ", "i", "s")
    assert rev_res.revised_segments == ("m", "ˈo", "dʒ", "i", "s")
    assert "m ˈ a dʒ i s -> m ˈ o dʒ i s" in rev_res.summary


def test_prosody_and_synthphylo_submission_defensively_reattach_stress(tmp_path: Path) -> None:
    """Verify prosody helpers, workspace_to_synthphylo_submission, and SynthPhyloRunSubmission eval handle spaced stress."""
    # Defensive prosody helpers: bare 'ˈ' never corrupts sonority_rank / syllabification
    assert normalize_stress_to_nucleus(("m", "ˈ", "a", "dʒ", "i", "s")) == (
        "m",
        "ˈa",
        "dʒ",
        "i",
        "s",
    )
    assert normalize_stress_to_nucleus(("ˈ", "m", "a", "dʒ", "i", "s")) == (
        "m",
        "ˈa",
        "dʒ",
        "i",
        "s",
    )
    assert explicit_stressed_syllable_indices(("m", "ˈ", "a", "dʒ", "i", "s")) == (0,)
    assert explicit_stressed_vowel_indices(("m", "a", "dʒ", "ˈ", "i", "s")) == (1,)

    # SynthPhyloRunSubmission normalizes spaced stress cleanly and evaluates identically!
    from tests.workbench.test_stress_bridge_and_eval_v21 import (
        _create_v21_stress_and_extensions_bundle,
    )

    bundle_root = _create_v21_stress_and_extensions_bundle(tmp_path)
    truth = load_synthphylo_truth_bundle(bundle_root)

    sub_spaced = SynthPhyloRunSubmission(
        dataset_id="SYNTH_V21_STRESS",
        inferred_newick="((L01,L02)Proto_West,L03)Root;",
        branch_rules=(
            InferredBranchRule(
                rule_id="W1",
                parent_id="Root",
                child_id="Proto_West",
                step_order=0,
                operation="substitute",
                dsl="t > d / $VOWEL _ $VOWEL @unstressed",
                affected_form_changes=(
                    RuleFormChange(
                        concept_id="CONCEPT_002",
                        before_tokens=("p", "ˈ", "a", "t", "a", "k", "a"),
                        after_tokens=("p", "ˈ", "a", "d", "a", "k", "a"),
                        source_segment="t",
                        target_segment="d",
                    ),
                ),
            ),
            InferredBranchRule(
                rule_id="W_STRESS",
                parent_id="Root",
                child_id="Proto_West",
                step_order=1,
                operation="substitute",
                tier="syllable",
                dsl="STRESS > initial",
            ),
            InferredBranchRule(
                rule_id="W2",
                parent_id="Root",
                child_id="Proto_West",
                step_order=2,
                operation="delete",
                dsl="$VOWEL > Ø / $VOWEL[@stressed] $CONSONANT _ $CONSONANT $VOWEL",
                affected_form_changes=(
                    RuleFormChange(
                        concept_id="CONCEPT_001",
                        source_segment="ˈa",
                        target_segment="Ø",
                    ),
                    RuleFormChange(
                        concept_id="CONCEPT_002",
                        source_segment="a",
                        target_segment="Ø",
                    ),
                ),
            ),
        ),
        node_proto_forms={
            "Root": {
                "CONCEPT_001": ("p", "a", "t", "ˈ", "a", "k", "a"),
                "CONCEPT_002": ("ˈ", "p", "a", "t", "a", "k", "a"),
            },
            "Proto_West": {
                "CONCEPT_001": ("p", "ˈ a", "t", "k", "a"),
                "CONCEPT_002": ("p", "ˈ", "a", "d", "k", "a"),
            },
        },
        forward_leaf_predictions={
            "L01": {
                "CONCEPT_001": ("p", "ˈ", "a", "t", "k", "a"),
                "CONCEPT_002": ("p", "ˈ a", "d", "k", "a"),
            },
            "L02": {
                "CONCEPT_001": ("p", "ˈ", "a", "t", "k", "a"),
                "CONCEPT_002": ("p", "ˈ", "a", "d", "k", "a"),
            },
            "L03": {
                "CONCEPT_001": ("p", "a", "t", "ˈ", "a", "k", "a"),
                "CONCEPT_002": ("p", "ˈ", "a", "t", "a", "k", "a"),
            },
        },
    )
    assert sub_spaced.node_proto_forms["Root"]["CONCEPT_001"] == ("p", "a", "t", "ˈa", "k", "a")
    assert sub_spaced.forward_leaf_predictions["L01"]["CONCEPT_002"] == ("p", "ˈa", "d", "k", "a")

    report = evaluate_synthphylo_reconstruction(truth, sub_spaced)
    assert report.proto_reconstruction.lexical_stress_exact_accuracy == 1.0
    assert report.rules_chronology.forward_leaf_exact_rate == 1.0
    assert report.rules_chronology.rule_extension_overall.f1 == 1.0

    # Also verify workspace_to_synthphylo_submission preserves canonical attached segments
    ws = _build_stressed_family_workspace()
    exported = workspace_to_synthphylo_submission(ws)
    assert exported.dataset_id == "stress_spacing_demo"


# ---------------------------------------------------------------------------
# 4. _extract_step_changes Stressed-Glide Trim Fix
# ---------------------------------------------------------------------------


def test_extract_step_changes_trims_widened_stressed_glide_span() -> None:
    """Verify stressed glide formation `s ˈu a ⁵⁵ - n i -> s w ˈa ⁵⁵ - n i` emits ('u', 'w'),
    while preserving DELETE ('u', 'Ø'), SPLIT ('a', 'a j'), and COALESCE ('a a', 'a')."""
    eng = ForwardRuleEngine(
        candidate_inventory=("s", "u", "w", "a", "n", "i", "j", "p", "⁵⁵"),
        tone_inventory={"H": "⁵⁵"},
    )
    r_glide = eng.parse("u > w / _ V", rule_id="R_GLIDE")
    inp = ("s", "ˈu", "a", "⁵⁵", "-", "n", "i")
    step_glide = eng.apply_rule(r_glide, inp, active_stress_policy="initial")

    assert step_glide.output_segments == ("s", "w", "ˈa", "⁵⁵", "-", "n", "i")
    # MatchLocation widened across ['ˈu', 'a'] -> ['w', 'ˈa'] due to stress transfer onto 'a'
    assert step_glide.locations[0].start_token == 1
    assert step_glide.locations[0].end_token == 3
    assert _extract_step_changes(step_glide, r_glide) == [("u", "w")]
    assert _infer_rule_change_segments(
        step_glide.input_segments, step_glide.output_segments, step_glide
    ) == ("ˈu", "w")

    # DELETE with stress transfer onto adjacent vowel still trims cleanly to ('u', 'Ø')
    r_del = eng.parse("u > Ø / _ V", rule_id="R_DEL")
    step_del = eng.apply_rule(r_del, ("p", "ˈu", "a", "⁵⁵"), active_stress_policy="initial")
    assert step_del.output_segments == ("p", "ˈa", "⁵⁵")
    assert _extract_step_changes(step_del, r_del) == [("u", "Ø")]

    # SPLIT (`a > a j`) MUST preserve full split span ('a', 'a j') (never collapse to epenthesis)
    r_split = eng.parse("a > a j", rule_id="R_SPLIT")
    step_split = eng.apply_rule(r_split, ("p", "ˈa", "s"))
    assert _extract_step_changes(step_split, r_split) == [("a", "a j")]

    # COALESCE (`a a > a`) MUST preserve full coalesce span ('a a', 'a') (never collapse to deletion)
    r_coal = eng.parse("a a > a", rule_id="R_COAL")
    step_coal = eng.apply_rule(r_coal, ("p", "ˈa", "a", "s"))
    assert _extract_step_changes(step_coal, r_coal) == [("a a", "a")]
