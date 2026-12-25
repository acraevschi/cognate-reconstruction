"""Tests for stress-aware ForwardRuleEngine, fieldwork-asymmetric verification/R07,
prompt guidance, and synthphylo-eval-v2.1 (`truth/rule_extensions.json` + stress scoring).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from cognate_reconstruction.agent.instructions import load_family_workspace_instructions
from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    edit_branch_rules,
)
from cognate_reconstruction.agent.tools.contact_tools import (
    MarkBorrowingArgs,
    mark_borrowing_tool,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    CommitNodeProtoLexiconArgs,
    WorkspaceSharedClaimSpec,
    WorkspaceTestProtoAssemblyArgs,
    commit_node_proto_lexicon,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.agent.tools.topology_tools import OrderedSoundRuleSpec
from cognate_reconstruction.evaluation.substance_critic import (
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.evaluation.synthphylo_eval import (
    SYNTHPHYLO_EVAL_SCHEMA_VERSION,
    InferredBranchRule,
    RuleFormChange,
    SynthPhyloRunSubmission,
    evaluate_synthphylo_reconstruction,
    workspace_to_synthphylo_submission,
)
from cognate_reconstruction.forward.synthesizer import (
    segments_match_target,
    stress_aware_feature_ned,
    taxon_has_explicit_stress,
)
from cognate_reconstruction.forward.verifier import (
    verify_branch_derivation,
    verify_family_derivation,
)
from cognate_reconstruction.ingestion.synthphylo import (
    SynthPhyloRuleExtensionRecord,
    SynthPhyloRuleExtensions,
    load_synthphylo_truth_bundle,
)
from cognate_reconstruction.phonology.features import (
    apply_feature_delta,
    parse_bipa_segment,
    strip_stress_from_segments,
)
from cognate_reconstruction.evaluation.synthphylo_rules import (
    _apply_dsl_rule_to_tokens,
    _build_class_catalog,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    _find_best_rule_preimage,
    _is_wanderwort_vetoed,
)
from cognate_reconstruction.phonology.prosody import (
    SyllableTierAligner,
    align_sequences_syllable_tier,
    analyze_prosodic_word,
    explicit_stressed_syllable_indices,
    explicit_stressed_vowel_indices,
    normalize_stress_to_nucleus,
)
from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    is_stress_shift_dsl,
    is_stress_shift_rule,
)
from cognate_reconstruction.schemas.evidence import EvidencePiece, FormAnalysis
from cognate_reconstruction.schemas.forward import ForwardRuleOperation, ProsodicTier
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Stress-Transparent Segment Matching, Stress Preservation & STRESS > ...
# ---------------------------------------------------------------------------


def test_forward_engine_stress_transparent_matching_and_preservation() -> None:
    """Verify 10-op enum invariant, BIPA recognition, stress-transparent matching,
    stress preservation across ops, DELETE stress re-docking, and multi-slot @stressed."""
    # Exact 10 operations invariant strictly preserved (NO 11th enum member).
    assert len(ForwardRuleOperation) == 10

    # BIPA recognition of ˈ-prefixed segments.
    for tok in ("ˈa", "ˈi", "ˈoː", "ˈt"):
        parsed = parse_bipa_segment(tok)
        assert parsed.is_recognized, f"{tok!r} should parse as recognized BIPA"

    # apply_feature_delta preserves stress on stressed tokens and never leaks stress onto unstressed tokens.
    assert apply_feature_delta("ˈa", ["+long"], candidate_inventory=["a", "ˈa", "o"]) == "ˈaː"
    assert apply_feature_delta("ˈi", ["+back"], candidate_inventory=["ɯ", "ˈɯ"]) == "ˈɯ"
    assert apply_feature_delta("i", ["+back"], candidate_inventory=["ˈɯ", "ɯ"]) == "ɯ"

    engine = ForwardRuleEngine(
        phoneme_classes={"LOW_V": ("a", "ɑ")},
        candidate_inventory=("p", "t", "d", "k", "a", "o", "e", "i", "u", "ɯ", "aː", "ˈa"),
    )

    # SUBSTITUTE: literal, disjunction, custom class, builtin class, feature delta preserve ˈ.
    r_lit = engine.parse("a > o", rule_id="S_LIT")
    assert engine.apply_rule(r_lit, ("p", "a", "t", "ˈa", "k", "a")).output_segments == (
        "p", "o", "t", "ˈo", "k", "o"
    )
    r_disj = engine.parse("{a, o} > e", rule_id="S_DISJ")
    assert engine.apply_rule(r_disj, ("p", "ˈa", "t", "o")).output_segments == (
        "p", "ˈe", "t", "e"
    )
    r_cls = engine.parse("$LOW_V > o", rule_id="S_CLS")
    assert engine.apply_rule(r_cls, ("p", "ˈa", "t")).output_segments == ("p", "ˈo", "t")
    r_feat = engine.parse("$VOWEL[+low] > [+long]", rule_id="S_FEAT")
    assert engine.apply_rule(r_feat, ("p", "ˈa", "t")).output_segments == ("p", "ˈaː", "t")

    # Explicit stress target still matches strictly & allows destressing.
    r_destress = engine.parse("ˈa > a", rule_id="S_DESTRESS")
    assert engine.apply_rule(r_destress, ("p", "a", "t")).applied is False
    assert engine.apply_rule(r_destress, ("p", "ˈa", "t")).output_segments == ("p", "a", "t")

    # VOWEL_HARMONY preserves ˈ on target and matches ˈ on trigger.
    r_vh = engine.parse(
        "$VOWEL[-back] > [+back] / $VOWEL[+back] _ [tier=vowel]",
        operation=ForwardRuleOperation.VOWEL_HARMONY,
        rule_id="VH1",
    )
    vh_step = engine.apply_rule(r_vh, ("k", "u", "t", "ˈi"))
    assert vh_step.applied
    assert vh_step.output_segments == ("k", "u", "t", "ˈɯ")
    vh_trig = engine.apply_rule(r_vh, ("k", "ˈu", "t", "i"))
    assert vh_trig.applied
    assert vh_trig.output_segments == ("k", "ˈu", "t", "ɯ")

    # COMPENSATORY_LENGTHENING preserves ˈ.
    r_cl = engine.parse(
        "$VOWEL $STOP > \\1[+long] Ø / _ @coda",
        operation=ForwardRuleOperation.COMPENSATORY_LENGTHENING,
        rule_id="CL1",
    )
    assert engine.apply_rule(r_cl, ("k", "ˈa", "t", "p", "a")).output_segments == (
        "k", "ˈaː", "p", "a"
    )

    # COALESCE preserves ˈ whether first OR second input carried ˈ.
    r_coal = engine.parse("a i > e", operation=ForwardRuleOperation.COALESCE, rule_id="C1")
    assert engine.apply_rule(r_coal, ("p", "ˈa", "i", "t")).output_segments == ("p", "ˈe", "t")
    assert engine.apply_rule(r_coal, ("p", "a", "ˈi", "t")).output_segments == ("p", "ˈe", "t")

    # SPLIT places ˈ on the first vowel output.
    r_split = engine.parse("eː > i e", operation=ForwardRuleOperation.SPLIT, rule_id="SP1")
    assert engine.apply_rule(r_split, ("p", "ˈeː", "t")).output_segments == ("p", "ˈi", "e", "t")
    r_split_gv = engine.parse("eː > j e", operation=ForwardRuleOperation.SPLIT, rule_id="SP2")
    assert engine.apply_rule(r_split_gv, ("p", "ˈeː", "t")).output_segments == ("p", "j", "ˈe", "t")

    # DELETE re-docks ˈ onto nearest surviving vowel in the same prosodic domain (prefer preceding, else following).
    r_del_mid = engine.parse("a > Ø / t _ k", operation=ForwardRuleOperation.DELETE, rule_id="D_MID")
    del_analysis = FormAnalysis(
        pieces=(
            EvidencePiece(unit_id="cog:stem", cognate_set_id="stem", kind="cognate", segment_indices=(0, 1, 2, 3, 4, 5)),
        ),
        claim="source",
    )
    del_mid = engine.apply_rule(r_del_mid, ("p", "a", "t", "ˈa", "k", "a"), analysis=del_analysis)
    assert del_mid.output_segments == ("p", "ˈa", "t", "k", "a")
    assert del_mid.remapped_analysis is not None
    del_mid.remapped_analysis.validate_segments(5)

    # Preceding vowel absent -> re-docks onto following vowel.
    r_del_init = engine.parse("a > Ø / # p _", operation=ForwardRuleOperation.DELETE, rule_id="D_INIT")
    assert engine.apply_rule(r_del_init, ("p", "ˈa", "t", "a")).output_segments == ("p", "t", "ˈa")

    # Compound boundary '+' is opaque for re-docking (re-docks inside domain 0, not domain 1).
    r_del_fin = engine.parse("a > Ø / t _ #", operation=ForwardRuleOperation.DELETE, rule_id="D_FIN")
    assert engine.apply_rule(r_del_fin, ("p", "a", "t", "ˈa", "+", "k", "a")).output_segments == (
        "p", "ˈa", "t", "+", "k", "a"
    )

    # Pre-tonic & post-tonic multi-slot @stressed context syncope.
    r_pretonic = engine.parse(
        "$VOWEL > Ø / $VOWEL $CONSONANT _ $CONSONANT $VOWEL[@stressed]",
        operation=ForwardRuleOperation.DELETE,
        rule_id="SYNC_PRE",
    )
    assert engine.apply_rule(r_pretonic, ("p", "a", "t", "a", "k", "ˈa")).output_segments == (
        "p", "a", "t", "k", "ˈa"
    )
    assert engine.apply_rule(r_pretonic, ("p", "ˈa", "t", "a", "k", "a")).applied is False

    # M3a: Literal metathesis (`a r > r a`, `r a > a r`, `a r > r e`) keeps ˈ on the vowel, never on consonant `r`.
    assert engine.apply_rule(engine.parse("a r > r a"), ("p", "ˈa", "r", "t")).output_segments == (
        "p", "r", "ˈa", "t"
    )
    assert engine.apply_rule(engine.parse("r a > a r"), ("k", "r", "ˈa", "t")).output_segments == (
        "k", "ˈa", "r", "t"
    )
    assert engine.apply_rule(engine.parse("a r > r e"), ("p", "ˈa", "r", "t")).output_segments == (
        "p", "r", "ˈe", "t"
    )


def test_stress_shift_rules_and_verner_stress_syncope_cascade() -> None:
    """Verify all 5 STRESS > ... policies and end-to-end Verner + Stress Shift + Syncope cascade."""
    engine = ForwardRuleEngine()

    for policy in ("initial", "penultimate", "final", "weight_sensitive", "none"):
        parsed = engine.parse(f"STRESS > {policy}", rule_id=f"ST_{policy}")
        assert parsed.operation == ForwardRuleOperation.SUBSTITUTE
        assert parsed.tier == ProsodicTier.SYLLABLE
        assert is_stress_shift_rule(parsed)
        assert is_stress_shift_dsl(parsed.dsl)

    with pytest.raises(ValueError, match="Unsupported STRESS shift policy"):
        engine.parse("STRESS > antepenultimate_invalid")

    # Test all 5 policies on trisyllabic / tetrasyllabic / heavy / compound / affixed words.
    assert engine.apply_rule(engine.parse("STRESS > initial"), ("p", "a", "t", "ˈa", "k", "a")).output_segments == (
        "p", "ˈa", "t", "a", "k", "a"
    )
    assert engine.apply_rule(engine.parse("STRESS > penultimate"), ("p", "ˈa", "t", "a", "k", "a")).output_segments == (
        "p", "a", "t", "ˈa", "k", "a"
    )
    assert engine.apply_rule(engine.parse("STRESS > final"), ("p", "ˈa", "t", "a", "k", "a")).output_segments == (
        "p", "a", "t", "a", "k", "ˈa"
    )
    assert engine.apply_rule(engine.parse("STRESS > none"), ("p", "a", "t", "ˈa", "k", "a")).output_segments == (
        "p", "a", "t", "a", "k", "a"
    )
    # Compound '+' splits domains independently (ˈ on head domain, ˌ on non-head); '-' is transparent!
    assert engine.apply_rule(
        engine.parse("STRESS > initial"),
        ("p", "a", "-", "t", "ˈa", "+", "k", "a", "m", "ˈa"),
    ).output_segments == ("p", "ˈa", "-", "t", "a", "+", "k", "ˌa", "m", "a")

    # weight_sensitive (Latin/quantity-sensitive): heavy penult vs light penult -> antepenult.
    r_ws = engine.parse("STRESS > weight_sensitive")
    # Heavy penult by coda ('tan') -> penult
    assert engine.apply_rule(r_ws, ("p", "a", "t", "a", "n", "k", "a")).output_segments == (
        "p", "a", "t", "ˈa", "n", "k", "a"
    )
    # Heavy penult by long vowel ('taː') -> penult
    assert engine.apply_rule(r_ws, ("p", "a", "t", "aː", "k", "a")).output_segments == (
        "p", "a", "t", "ˈaː", "k", "a"
    )
    # Light penult hiatus ('pa.ta.i.ka') -> antepenult ('ta')
    assert engine.apply_rule(r_ws, ("p", "a", "t", "a", "i", "k", "a")).output_segments == (
        "p", "a", "t", "ˈa", "i", "k", "a"
    )
    # Light penult ('ta') in 4-syllable word -> antepenult (syl 1 'pa')
    assert engine.apply_rule(r_ws, ("k", "a", "p", "a", "t", "a", "k", "a")).output_segments == (
        "k", "a", "p", "ˈa", "t", "a", "k", "a"
    )
    # Disyllabic light -> syl 0
    assert engine.apply_rule(r_ws, ("p", "a", "t", "a")).output_segments == (
        "p", "ˈa", "t", "a"
    )

    # End-to-end Verner's Law + Stress Shift + Single-Site Post-Tonic Syncope cascade!
    cascade = (
        engine.parse("t > d / $VOWEL _ $VOWEL @unstressed", rule_id="R1_VERNER"),
        engine.parse("STRESS > initial", rule_id="R2_SHIFT"),
        engine.parse(
            "$VOWEL > Ø / $VOWEL[@stressed] $CONSONANT _ $CONSONANT $VOWEL",
            rule_id="R3_SYNCOPE",
        ),
    )

    # Word A: *p a t ˈa k a -> t is onset of stressed syllable (tˈa), resists Verner -> shifts to initial -> post-tonic syncope deletes ONLY syl 2!
    trace_a = engine.apply_cascade(cascade, ("p", "a", "t", "ˈa", "k", "a"), concept_id="C1")
    assert trace_a.steps[0].output_segments == ("p", "a", "t", "ˈa", "k", "a")
    assert trace_a.steps[1].output_segments == ("p", "ˈa", "t", "a", "k", "a")
    assert trace_a.steps[2].output_segments == ("p", "ˈa", "t", "k", "a")
    assert trace_a.predicted_segments == ("p", "ˈa", "t", "k", "a")

    # Word B: *ˈp a t a k a -> t is onset of unstressed syllable (ta), undergoes Verner (t > d) -> stays initial -> post-tonic syncope -> p ˈa d k a!
    trace_b = engine.apply_cascade(cascade, ("ˈp", "a", "t", "a", "k", "a"), concept_id="C2")
    assert trace_b.steps[0].output_segments == ("ˈp", "a", "d", "a", "k", "a")
    assert trace_b.steps[1].output_segments == ("p", "ˈa", "d", "a", "k", "a")
    assert trace_b.steps[2].output_segments == ("p", "ˈa", "d", "k", "a")
    assert trace_b.predicted_segments == ("p", "ˈa", "d", "k", "a")


# ---------------------------------------------------------------------------
# 2. Fieldwork-Asymmetric Stress Verification, R07, and Proto Assembly / Aligner
# ---------------------------------------------------------------------------


def _build_stress_workspace() -> FamilyWorkspace:
    """Build a 3-leaf, 10-concept workspace mixing unmarked, correctly marked (onset & nucleus), and wrong-stress leaves."""
    taxa = (
        TaxonSpec(taxon_id="L_UNMARKED", origin="attested"),
        TaxonSpec(taxon_id="L_MARKED_OK", origin="attested"),
        TaxonSpec(taxon_id="L_MARKED_WRONG", origin="attested"),
    )
    concepts = tuple(f"C{i}" for i in range(1, 11))
    # Concept templates: (unmarked, marked_ok, marked_wrong)
    rows: list[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = [
        ("C1", ("p", "a", "t", "k", "a"), ("ˈp", "a", "t", "k", "a"), ("p", "a", "t", "k", "ˈa")),
        ("C2", ("p", "a", "d", "k", "a"), ("p", "ˈa", "d", "k", "a"), ("p", "a", "d", "k", "ˈa")),
        ("C3", ("m", "a", "n", "t", "a"), ("m", "ˈa", "n", "t", "a"), ("m", "a", "n", "t", "ˈa")),
        ("C4", ("k", "a", "l", "m", "a"), ("ˈk", "a", "l", "m", "a"), ("k", "a", "l", "m", "ˈa")),
        ("C5", ("s", "a", "r", "p", "a"), ("s", "ˈa", "r", "p", "a"), ("s", "a", "r", "p", "ˈa")),
        ("C6", ("n", "a", "m", "k", "a"), ("n", "ˈa", "m", "k", "a"), ("n", "a", "m", "k", "ˈa")),
        ("C7", ("l", "a", "p", "n", "a"), ("ˈl", "a", "p", "n", "a"), ("l", "a", "p", "n", "ˈa")),
        ("C8", ("r", "a", "k", "m", "a"), ("r", "ˈa", "k", "m", "a"), ("r", "a", "k", "m", "ˈa")),
        ("C9", ("b", "a", "n", "k", "a"), ("b", "ˈa", "n", "k", "a"), ("b", "a", "n", "k", "ˈa")),
        ("C10", ("g", "a", "l", "p", "a"), ("g", "ˈa", "l", "p", "a"), ("g", "a", "l", "p", "ˈa")),
    ]
    forms: list[InputForm] = []
    for idx, (cid, seg_u, seg_ok, seg_w) in enumerate(rows, start=1):
        forms.append(InputForm(form_id=f"F_U{idx}", taxon_id="L_UNMARKED", concept_id=cid, segments=seg_u))
        forms.append(InputForm(form_id=f"F_M{idx}", taxon_id="L_MARKED_OK", concept_id=cid, segments=seg_ok))
        forms.append(InputForm(form_id=f"F_W{idx}", taxon_id="L_MARKED_WRONG", concept_id=cid, segments=seg_w))
    wl = WordlistInput(
        dataset_id="STRESS_BRIDGE_TEST",
        taxa=taxa,
        concept_ids=concepts,
        forms=tuple(forms),
    )
    return FamilyWorkspace(wl)


def test_fieldwork_asymmetric_verification_r07_and_proto_assembly() -> None:
    """Verify unmarked vs marked leaf stress comparison across verifier, R07, aligner, and proto assembly."""
    # Direct helper checks (including M2 hiatus VV preservation vs onset ˈ movement)
    assert normalize_stress_to_nucleus(("ˈp", "a", "t", "k", "a")) == ("p", "ˈa", "t", "k", "a")
    assert normalize_stress_to_nucleus(("p", "ˈa", "t", "k", "a")) == ("p", "ˈa", "t", "k", "a")
    assert normalize_stress_to_nucleus(("p", "a", "t", "k", "a")) == ("p", "a", "t", "k", "a")
    assert normalize_stress_to_nucleus(("l", "aː", "ˈi")) == ("l", "aː", "ˈi")
    assert normalize_stress_to_nucleus(("ˈl", "aː", "i")) == ("l", "ˈaː", "i")
    assert explicit_stressed_syllable_indices(("p", "a", "t", "k", "a")) == ()
    assert explicit_stressed_syllable_indices(("ˈp", "a", "t", "k", "a")) == (0,)
    assert explicit_stressed_syllable_indices(("p", "a", "t", "k", "ˈa")) == (1,)
    assert explicit_stressed_vowel_indices(("l", "aː", "ˈi")) == (1,)
    assert explicit_stressed_vowel_indices(("ˈl", "aː", "i")) == (0,)
    assert explicit_stressed_vowel_indices(("l", "aː", "i", "t", "ˈa")) == (2,)
    assert explicit_stressed_vowel_indices(("l", "aː", "i")) == ()

    ok_unm, _ = segments_match_target(
        ("p", "ˈa", "t", "k", "a"), ("p", "a", "t", "k", "a"), target_stress_transcribed=False
    )
    assert ok_unm is True
    assert stress_aware_feature_ned(
        ("p", "ˈa", "t", "k", "a"), ("p", "a", "t", "k", "a"), target_stress_transcribed=False
    ) == pytest.approx(0.0)

    ok_mk, _ = segments_match_target(
        ("p", "ˈa", "t", "k", "a"), ("ˈp", "a", "t", "k", "a"), target_stress_transcribed=True
    )
    assert ok_mk is True
    assert stress_aware_feature_ned(
        ("p", "ˈa", "t", "k", "a"), ("ˈp", "a", "t", "k", "a"), target_stress_transcribed=True
    ) == pytest.approx(0.0)

    ok_wrong, _ = segments_match_target(
        ("p", "ˈa", "t", "k", "a"), ("p", "a", "t", "k", "ˈa"), target_stress_transcribed=True
    )
    assert ok_wrong is False
    assert stress_aware_feature_ned(
        ("p", "ˈa", "t", "k", "a"), ("p", "a", "t", "k", "ˈa"), target_stress_transcribed=True
    ) > 0.0

    # SyllableTierAligner aligns ˈ-marked and unmarked cognates cleanly in the same nucleus column!
    rows, roles, _score = align_sequences_syllable_tier(
        [("p", "a", "t", "ˈa", "k", "a"), ("p", "a", "t", "a", "k", "a")]
    )
    assert rows[0] == ("p", "a", "t", "ˈa", "k", "a")
    assert rows[1] == ("p", "a", "t", "a", "k", "a")
    assert roles == ("onset", "nucleus", "onset", "nucleus", "onset", "nucleus")

    lex_a = LanguageLexicon(
        variety_id="A",
        name="A",
        forms=(LexicalForm(form_id="a1", variety_id="A", concept_id="C1", segments=("p", "a", "t", "ˈa", "k", "a")),),
    )
    lex_b = LanguageLexicon(
        variety_id="B",
        name="B",
        forms=(LexicalForm(form_id="b1", variety_id="B", concept_id="C1", segments=("p", "a", "t", "a", "k", "a")),),
    )
    aln_map = SyllableTierAligner().align_multiple((lex_a, lex_b), respect_cognate_sets=False)
    assert len(aln_map.alignments) == 1
    assert aln_map.alignments[0].members[0].aligned_segments[3] == "ˈa"
    assert aln_map.alignments[0].members[1].aligned_segments[3] == "a"

    # Full FamilyWorkspace: test_proto_assembly + commit_node_proto_lexicon + edit_branch_rules + verify_* + R07
    ws = _build_stress_workspace()
    assert taxon_has_explicit_stress(ws, "L_UNMARKED") is False
    assert taxon_has_explicit_stress(ws, "L_MARKED_OK") is True
    assert taxon_has_explicit_stress(ws, "L_MARKED_WRONG") is True

    # Assemble & commit ˈ-bearing proto-forms using SyllableTierAligner, shared_claims with ˈa, and concept_overrides!
    asm_claim = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            aligner_kind="syllable_tier",
            shared_claims=(
                WorkspaceSharedClaimSpec(
                    pattern_id="P1",
                    rationale="Test stressed vowel proto-segment acceptance in shared_claims.",
                    proto_segment="ˈa",
                ),
            ),
        ),
        ws,
        "call_asm_claim",
    )
    assert asm_claim.commit_ready

    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            aligner_kind="syllable_tier",
            concept_overrides={
                "C1": ("p", "a", "t", "ˈa", "k", "a"),
                "C2": ("p", "ˈa", "t", "a", "k", "a"),
                "C3": ("m", "ˈa", "n", "t", "a"),
                "C4": ("k", "ˈa", "l", "m", "a"),
                "C5": ("s", "ˈa", "r", "p", "a"),
                "C6": ("n", "ˈa", "m", "k", "a"),
                "C7": ("l", "ˈa", "p", "n", "a"),
                "C8": ("r", "ˈa", "k", "m", "a"),
                "C9": ("b", "ˈa", "n", "k", "a"),
                "C10": ("g", "ˈa", "l", "p", "a"),
            },
        ),
        ws,
        "call_asm",
    )
    assert asm.commit_ready
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit lexical-stress proto-forms at Root for Verner + syncope cascade.",
            node_id="Root",
            hypothesis_id=asm.hypothesis_id,
        ),
        ws,
        "call_commit",
    )
    assert taxon_has_explicit_stress(ws, "Root") is True

    cascade_specs = (
        OrderedSoundRuleSpec(
            rationale="Verner-like intervocalic voicing in unstressed syllable.",
            rule_id="V1",
            dsl="t > d / $VOWEL _ $VOWEL @unstressed",
        ),
        OrderedSoundRuleSpec(
            rationale="Stress retraction to word-initial syllable.",
            rule_id="S1",
            dsl="STRESS > initial",
        ),
        OrderedSoundRuleSpec(
            rationale="Post-tonic single-site medial vowel syncope.",
            rule_id="D1",
            dsl="$VOWEL > Ø / $VOWEL[@stressed] $CONSONANT _ $CONSONANT $VOWEL",
        ),
    )
    for prefix, child in (("U", "L_UNMARKED"), ("M", "L_MARKED_OK"), ("W", "L_MARKED_WRONG")):
        res_edit = edit_branch_rules(
            EditBranchRulesArgs(
                rationale=f"Install Verner + stress shift + syncope cascade on Root->{child}.",
                parent_id="Root",
                child_id=child,
                action="batch_set",
                rules=tuple(
                    spec.model_copy(update={"rule_id": f"{prefix}_{spec.rule_id}"})
                    for spec in cascade_specs
                ),
            ),
            ws,
            f"edit_{child}",
        )
        assert res_edit.status == "committed"

    # Verify stored tier for STRESS > initial is automatically "syllable".
    stored_stress_rule = ws.current_snapshot.branch_rules["Root->L_UNMARKED"][1]
    assert stored_stress_rule.operation == "substitute"
    assert stored_stress_rule.tier == "syllable"

    # 1. Stress-unmarked leaf ignores ˈ -> 100% exact, 0.0 feature NED!
    br_unm = verify_branch_derivation(ws, "Root", "L_UNMARKED", failures_only=False)
    assert br_unm.exact_match_rate == pytest.approx(1.0)
    assert br_unm.mean_feature_ned == pytest.approx(0.0)
    assert br_unm.residual_count == 0

    # 2. Stress-marked leaf with matching syllable (both onset ˈp a and nucleus p ˈa) -> 100% exact, 0.0 feature NED!
    br_ok = verify_branch_derivation(ws, "Root", "L_MARKED_OK", failures_only=False)
    assert br_ok.exact_match_rate == pytest.approx(1.0)
    assert br_ok.mean_feature_ned == pytest.approx(0.0)
    assert br_ok.residual_count == 0

    # 3. Stress-marked leaf stressing the WRONG syllable -> 0% exact, non-zero NED, clear ˈ diff!
    br_wrong = verify_branch_derivation(ws, "Root", "L_MARKED_WRONG", failures_only=True)
    assert br_wrong.exact_match_rate == pytest.approx(0.0)
    assert br_wrong.residual_count == 10
    assert br_wrong.mean_feature_ned > 0.0
    assert any("ˈ" in cl.mismatch_pattern for cl in br_wrong.recurring_residual_clusters)

    # 4. verify_family_derivation enforces per-leaf asymmetry end-to-end (20/30 exact: 10 unmarked + 10 marked_ok, 10 marked_wrong residuals).
    fam = verify_family_derivation(ws, failures_only=True)
    assert fam.evaluated_leaf_pairs == 30
    assert fam.end_to_end_exact_match_count == 20
    assert fam.end_to_end_residual_count == 10
    assert {a.leaf_id for a in fam.leaf_attributions} == {"L_MARKED_WRONG"}

    # 5. R07 substance critic: zero residual-mismatch on unmarked/marked_ok, flags unsupported zero-evidence loan on unmarked leaf!
    r07_clean = evaluate_real_run_substance_v2(ws)
    res_edges = {
        f.edge_key
        for f in r07_clean.findings
        if f.check_kind == "forward_cascade_residual_mismatch"
    }
    assert "Root->L_UNMARKED" not in res_edges
    assert "Root->L_MARKED_OK" not in res_edges
    assert "Root->L_MARKED_WRONG" in res_edges

    # Mark an unmarked leaf form that already matches stressed derivation as a zero-evidence loan -> R07 Check 6b blocks it!
    mark_borrowing_tool(
        MarkBorrowingArgs(
            rationale="Speculative loan tag on regular inherited form F_U1 to test R07 Check 6b.",
            form_id="F_U1",
            status="borrowed",
            donor="?",
        ),
        ws,
        "call_loan",
    )
    r07_loan = evaluate_real_run_substance_v2(ws)
    loan_blocks = [
        f
        for f in r07_loan.findings
        if f.check_kind == "unsupported_or_ignored_loan_quarantine"
        and f.severity == "blocking"
        and f.subject_id == "F_U1"
    ]
    assert len(loan_blocks) == 1


def test_family_workspace_prompt_contains_stress_bridge_guidance() -> None:
    prompt = load_family_workspace_instructions()
    assert "Prosodic Stress & Fieldwork Asymmetry" in prompt
    assert "STRESS > initial | penultimate | final | weight_sensitive | none" in prompt
    assert "$VOWEL[@stressed]" in prompt


# ---------------------------------------------------------------------------
# 3. synthphylo-eval-v2.1: truth/rule_extensions.json, Stress Scoring & Run11 Parity
# ---------------------------------------------------------------------------


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _create_v21_stress_and_extensions_bundle(tmp_path: Path) -> Path:
    """Create an on-disk SynthPhylo v1.1 bundle with truth/rule_extensions.json,
    lexical proto stress, prosody_shift event, and asymmetric leaf stress transcription."""
    bundle_root = tmp_path / "SYNTH_V21_STRESS"
    truth_dir = bundle_root / "truth"
    cldf_truth_dir = truth_dir / "cldf_truth"
    cldf_truth_dir.mkdir(parents=True, exist_ok=True)

    family_id = "SYNTH_V21_STRESS"
    # True tree: ((L_MARKED, L_UNMARKED)N_West, L_OUT)N_Root;
    newick = "((L_MARKED,L_UNMARKED)N_West,L_OUT)N_Root;"
    (truth_dir / "tree.nwk").write_text(newick + "\n", encoding="utf-8")

    # Truth proto_lexicons with lexical stress at N_Root, stressed_syllable_index, and leaf_stress_transcribed!
    proto_lex = {
        "schema_version": "synthphylo-truth-v1.1",
        "family_id": family_id,
        "dataset_id": family_id,
        "root_node_id": "N_Root",
        "newick": newick,
        "node_stress_systems": {
            "N_Root": "lexical",
            "N_West": "initial",
            "L_MARKED": "initial",
            "L_UNMARKED": "initial",
            "L_OUT": "lexical",
        },
        "leaf_stress_transcribed": {
            "L_MARKED": True,
            "L_UNMARKED": False,
            "L_OUT": False,
        },
        "node_inventories": {
            "N_Root": ["p", "t", "d", "k", "a", "m", "n"],
            "N_West": ["p", "t", "d", "k", "a", "m", "n"],
            "L_MARKED": ["p", "t", "d", "k", "a", "m", "n"],
            "L_UNMARKED": ["p", "t", "d", "k", "a", "m", "n"],
            "L_OUT": ["p", "t", "d", "k", "a", "m", "n"],
        },
        "blind_leaf_id_map": {
            "L01": "L_MARKED",
            "L02": "L_UNMARKED",
            "L03": "L_OUT",
        },
        "blind_form_id_map": {
            "F01": "RAW_M1",
            "F02": "RAW_M2",
            "F03": "RAW_U1",
            "F04": "RAW_U2",
            "F05": "RAW_O1",
            "F06": "RAW_O2",
        },
        "proto_forms": [
            {
                "form_id": "PF_R_C1",
                "node_id": "N_Root",
                "concept_id": "CONCEPT_001",
                "tokens": ["p", "a", "t", "a", "k", "a"],
                "stressed_syllable_index": 1,
                "morpheme_slices": [
                    {"morph_id": "m1", "etymon_id": "ETY_1", "start_index": 1, "end_index": 6, "tokens": ["p", "a", "t", "a", "k", "a"]}
                ],
                "etymon_id": "ETY_1",
                "validity_by_view": [
                    {"regime": "blind_observed__subtree_only", "view": "raw_tokens", "validity": "validated_target"}
                ],
            },
            {
                "form_id": "PF_R_C2",
                "node_id": "N_Root",
                "concept_id": "CONCEPT_002",
                "tokens": ["p", "a", "t", "a", "k", "a"],
                "stressed_syllable_index": 0,
                "morpheme_slices": [
                    {"morph_id": "m2", "etymon_id": "ETY_2", "start_index": 1, "end_index": 6, "tokens": ["p", "a", "t", "a", "k", "a"]}
                ],
                "etymon_id": "ETY_2",
                "validity_by_view": [
                    {"regime": "blind_observed__subtree_only", "view": "raw_tokens", "validity": "validated_target"}
                ],
            },
            {
                "form_id": "PF_W_C1",
                "node_id": "N_West",
                "concept_id": "CONCEPT_001",
                "tokens": ["p", "a", "t", "k", "a"],
                "stressed_syllable_index": 0,
                "morpheme_slices": [
                    {"morph_id": "m3", "etymon_id": "ETY_1", "start_index": 1, "end_index": 5, "tokens": ["p", "a", "t", "k", "a"]}
                ],
                "etymon_id": "ETY_1",
                "validity_by_view": [
                    {"regime": "blind_observed__subtree_only", "view": "raw_tokens", "validity": "validated_target"}
                ],
            },
            {
                "form_id": "PF_W_C2",
                "node_id": "N_West",
                "concept_id": "CONCEPT_002",
                "tokens": ["p", "a", "d", "k", "a"],
                "stressed_syllable_index": 0,
                "morpheme_slices": [
                    {"morph_id": "m4", "etymon_id": "ETY_2", "start_index": 1, "end_index": 5, "tokens": ["p", "a", "d", "k", "a"]}
                ],
                "etymon_id": "ETY_2",
                "validity_by_view": [
                    {"regime": "blind_observed__subtree_only", "view": "raw_tokens", "validity": "validated_target"}
                ],
            },
        ],
    }
    (truth_dir / "proto_lexicons.json").write_text(json.dumps(proto_lex, indent=2), encoding="utf-8")

    # True branch rules on N_Root->N_West: R1 (Verner voicing, fires ONLY on CONCEPT_002!) and R2 (syncope, fires on both).
    # Notice: approximate DSL replay without lexical stress on PF_R_C1/C2 would have fired R1 on BOTH or NEITHER;
    # truth/rule_extensions.json gives the exact empirical firing set!
    branch_rules = {
        "schema_version": "synthphylo-truth-v1.1",
        "family_id": family_id,
        "rules": [
            {
                "rule_id": "R_VERNER",
                "branch_id": "N_Root->N_West",
                "step_order": 0,
                "time_from_root_ky": 0.4,
                "rule_family": "lenition",
                "operation": "substitute",
                "target_symbols": ["t"],
                "explicit_mapping": {"t": "d"},
                "syllable_position": "unstressed",
                "dsl_projection": "t > d / $VOWEL _ $VOWEL @unstressed",
                "affected_form_count": 1,
            },
            {
                "rule_id": "R_SYNCOPE",
                "branch_id": "N_Root->N_West",
                "step_order": 1,
                "time_from_root_ky": 0.9,
                "rule_family": "deletion_epenthesis",
                "operation": "delete",
                "target_symbols": ["a"],
                "syllable_position": "unstressed",
                "dsl_projection": "$VOWEL > Ø / $VOWEL[@stressed] $CONSONANT _ $CONSONANT $VOWEL",
                "affected_form_count": 2,
            },
        ],
    }
    (truth_dir / "branch_rules.json").write_text(json.dumps(branch_rules, indent=2), encoding="utf-8")

    # Exact Contract-2 truth/rule_extensions.json
    rule_ext = {
        "schema_version": "synthphylo-truth-v1.1",
        "family_id": family_id,
        "dataset_id": family_id,
        "rule_extensions": [
            {
                "branch_id": "N_Root->N_West",
                "rule_id": "R_VERNER",
                "step_order": 0,
                "operation": "substitute",
                "affected_concept_ids": ["CONCEPT_002"],
                "extension_triples": [["CONCEPT_002", "t", "d"]],
            },
            {
                "branch_id": "N_Root->N_West",
                "rule_id": "R_SYNCOPE",
                "step_order": 1,
                "operation": "delete",
                "affected_concept_ids": ["CONCEPT_001", "CONCEPT_002"],
                "extension_triples": [
                    ["CONCEPT_001", "a", "Ø"],
                    ["CONCEPT_002", "a", "Ø"],
                ],
            },
        ],
    }
    (truth_dir / "rule_extensions.json").write_text(json.dumps(rule_ext, indent=2), encoding="utf-8")

    # truth/events.json including a prosody_shift event between R_VERNER and R_SYNCOPE!
    events = {
        "schema_version": "synthphylo-truth-v1.1",
        "family_id": family_id,
        "events": [
            {
                "event_id": "EV_1",
                "branch_id": "N_Root->N_West",
                "step_order": 0,
                "time_from_root_ky": 0.4,
                "event_kind": "sound_rule",
                "rule_id": "R_VERNER",
                "affected_concept_ids": ["CONCEPT_002"],
            },
            {
                "event_id": "EV_STRESS_SHIFT",
                "branch_id": "N_Root->N_West",
                "step_order": 1,
                "time_from_root_ky": 0.65,
                "event_kind": "prosody_shift",
                "affected_concept_ids": ["CONCEPT_001", "CONCEPT_002"],
                "details": {"from_stress": "lexical", "to_stress": "initial"},
            },
            {
                "event_id": "EV_2",
                "branch_id": "N_Root->N_West",
                "step_order": 2,
                "time_from_root_ky": 0.9,
                "event_kind": "sound_rule",
                "rule_id": "R_SYNCOPE",
                "affected_concept_ids": ["CONCEPT_001", "CONCEPT_002"],
            },
        ],
    }
    (truth_dir / "events.json").write_text(json.dumps(events, indent=2), encoding="utf-8")

    traces = {"schema_version": "synthphylo-truth-v1.1", "family_id": family_id, "edges": []}
    (truth_dir / "derivation_traces.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")

    _write_csv(
        cldf_truth_dir / "forms_loans.csv",
        ["Form_ID", "Raw_Form_ID", "Language_ID", "Raw_Language_ID", "Parameter_ID", "Loan", "Loan_Event_ID", "Segments"],
        [
            {"Form_ID": "F01", "Raw_Form_ID": "RAW_M1", "Language_ID": "L01", "Raw_Language_ID": "L_MARKED", "Parameter_ID": "CONCEPT_001", "Loan": "false", "Loan_Event_ID": "", "Segments": "ˈp a t k a"},
            {"Form_ID": "F02", "Raw_Form_ID": "RAW_M2", "Language_ID": "L01", "Raw_Language_ID": "L_MARKED", "Parameter_ID": "CONCEPT_002", "Loan": "false", "Loan_Event_ID": "", "Segments": "p ˈa d k a"},
            {"Form_ID": "F03", "Raw_Form_ID": "RAW_U1", "Language_ID": "L02", "Raw_Language_ID": "L_UNMARKED", "Parameter_ID": "CONCEPT_001", "Loan": "false", "Loan_Event_ID": "", "Segments": "p a t k a"},
            {"Form_ID": "F04", "Raw_Form_ID": "RAW_U2", "Language_ID": "L02", "Raw_Language_ID": "L_UNMARKED", "Parameter_ID": "CONCEPT_002", "Loan": "false", "Loan_Event_ID": "", "Segments": "p a d k a"},
            {"Form_ID": "F05", "Raw_Form_ID": "RAW_O1", "Language_ID": "L03", "Raw_Language_ID": "L_OUT", "Parameter_ID": "CONCEPT_001", "Loan": "false", "Loan_Event_ID": "", "Segments": "p a t a k a"},
            {"Form_ID": "F06", "Raw_Form_ID": "RAW_O2", "Language_ID": "L03", "Raw_Language_ID": "L_OUT", "Parameter_ID": "CONCEPT_002", "Loan": "false", "Loan_Event_ID": "", "Segments": "p a t a k a"},
        ],
    )
    _write_csv(
        cldf_truth_dir / "cognates.csv",
        ["ID", "Form_ID", "Raw_Form_ID", "Cognateset_ID", "Raw_Etymon_ID", "Segment_Slice", "Doubt"],
        [
            {"ID": "C1", "Form_ID": "F01", "Raw_Form_ID": "RAW_M1", "Cognateset_ID": "CG1", "Raw_Etymon_ID": "ETY_1", "Segment_Slice": "1:5", "Doubt": "false"},
            {"ID": "C2", "Form_ID": "F02", "Raw_Form_ID": "RAW_M2", "Cognateset_ID": "CG2", "Raw_Etymon_ID": "ETY_2", "Segment_Slice": "1:5", "Doubt": "false"},
            {"ID": "C3", "Form_ID": "F03", "Raw_Form_ID": "RAW_U1", "Cognateset_ID": "CG1", "Raw_Etymon_ID": "ETY_1", "Segment_Slice": "1:5", "Doubt": "false"},
            {"ID": "C4", "Form_ID": "F04", "Raw_Form_ID": "RAW_U2", "Cognateset_ID": "CG2", "Raw_Etymon_ID": "ETY_2", "Segment_Slice": "1:5", "Doubt": "false"},
            {"ID": "C5", "Form_ID": "F05", "Raw_Form_ID": "RAW_O1", "Cognateset_ID": "CG1", "Raw_Etymon_ID": "ETY_1", "Segment_Slice": "1:6", "Doubt": "false"},
            {"ID": "C6", "Form_ID": "F06", "Raw_Form_ID": "RAW_O2", "Cognateset_ID": "CG2", "Raw_Etymon_ID": "ETY_2", "Segment_Slice": "1:6", "Doubt": "false"},
        ],
    )
    return bundle_root


def test_synthphylo_eval_v21_rule_extensions_and_stress_scoring(tmp_path: Path) -> None:
    """Verify Contract 2 loading, exact rule_extensions matching, STRESS > ... FP immunity,
    stress-tolerant proto scoring, lexical_stress_exact_accuracy, and asymmetric Fwd Leaf Exact."""
    bundle_root = _create_v21_stress_and_extensions_bundle(tmp_path)
    truth = load_synthphylo_truth_bundle(bundle_root)

    assert truth.rule_extensions is not None
    assert isinstance(truth.rule_extensions, SynthPhyloRuleExtensions)
    assert len(truth.rule_extensions.rule_extensions) == 2
    assert isinstance(truth.rule_extensions.rule_extensions[0], SynthPhyloRuleExtensionRecord)
    assert truth.proto_lexicons.leaf_stress_transcribed == {
        "L_MARKED": True,
        "L_UNMARKED": False,
        "L_OUT": False,
    }
    assert truth.proto_lexicons.proto_forms[0].stressed_syllable_index == 1
    assert truth.proto_lexicons.proto_forms[1].stressed_syllable_index == 0

    # Submission reconstructing ˈ-marked proto-forms + Verner + STRESS > initial + syncope!
    sub = SynthPhyloRunSubmission(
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
                        before_tokens=("p", "ˈa", "t", "a", "k", "a"),
                        after_tokens=("p", "ˈa", "d", "a", "k", "a"),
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
                "CONCEPT_001": ("p", "a", "t", "ˈa", "k", "a"),  # syl 1 == truth stressed_syllable_index=1
                "CONCEPT_002": ("ˈp", "a", "t", "a", "k", "a"),  # syl 0 == truth stressed_syllable_index=0
            },
            "Proto_West": {
                "CONCEPT_001": ("p", "ˈa", "t", "k", "a"),
                "CONCEPT_002": ("p", "ˈa", "d", "k", "a"),
            },
        },
        forward_leaf_predictions={
            "L01": {
                # L01 (L_MARKED) has ˈp a t k a and p ˈa d k a -> nucleus-normalized exact match!
                "CONCEPT_001": ("p", "ˈa", "t", "k", "a"),
                "CONCEPT_002": ("p", "ˈa", "d", "k", "a"),
            },
            "L02": {
                # L02 (L_UNMARKED) has unmarked p a t k a -> ˈ stripped, 100% exact!
                "CONCEPT_001": ("p", "ˈa", "t", "k", "a"),
                "CONCEPT_002": ("p", "ˈa", "d", "k", "a"),
            },
            "L03": {
                "CONCEPT_001": ("p", "a", "t", "ˈa", "k", "a"),
                "CONCEPT_002": ("p", "ˈa", "t", "a", "k", "a"),
            },
        },
    )

    rep = evaluate_synthphylo_reconstruction(truth, sub)
    assert rep.schema_version == SYNTHPHYLO_EVAL_SCHEMA_VERSION == "synthphylo-eval-v2.1"

    # Stress-tolerant segmental proto scoring: 1.000 Exact, 0.000 Token & Feature NED!
    assert rep.proto_reconstruction.overall.raw_exact_rate == pytest.approx(1.0)
    assert rep.proto_reconstruction.overall.raw_mean_token_ned == pytest.approx(0.0)
    assert rep.proto_reconstruction.overall.raw_mean_feature_ned == pytest.approx(0.0)
    assert rep.proto_reconstruction.full_tree_validated_target is not None
    assert rep.proto_reconstruction.full_tree_validated_target.raw_exact_rate == pytest.approx(1.0)
    assert rep.proto_reconstruction.full_tree_validated_target.raw_mean_feature_ned == pytest.approx(0.0)

    # lexical_stress_exact_accuracy over N_Root (only node with node_stress_systems == "lexical"): 2/2 = 1.0!
    assert rep.proto_reconstruction.lexical_stress_exact_accuracy == pytest.approx(1.0)

    # Rule extension matching via truth/rule_extensions.json: 100% P/R/F1, ZERO FP penalty for STRESS > initial!
    assert rep.rules_chronology.rule_extension_overall.f1 == pytest.approx(1.0)
    assert rep.rules_chronology.rule_extension_overall.false_positives == 0
    assert rep.rules_chronology.rule_extension_overall.true_positives == 2
    assert rep.rules_chronology.inferred_to_true_rule_map["W_STRESS"] == "N_Root->N_West:EV_STRESS_SHIFT"

    # Also verify multi-edge polytomy compression (flat Root -> (L01, L02, L03) compressing N_Root->N_West->L_MARKED)
    # with truth/rule_extensions.json + STRESS > initial bookkeeper!
    sub_polytomy = sub.model_copy(
        update={
            "inferred_newick": "(L01,L02,L03)Root;",
            "branch_rules": (
                InferredBranchRule(
                    rule_id="P1_V",
                    parent_id="Root",
                    child_id="L01",
                    step_order=0,
                    operation="substitute",
                    dsl="t > d / $VOWEL _ $VOWEL @unstressed",
                    affected_form_changes=(
                        RuleFormChange(
                            concept_id="CONCEPT_002",
                            source_segment="t",
                            target_segment="d",
                        ),
                    ),
                ),
                InferredBranchRule(
                    rule_id="P1_S",
                    parent_id="Root",
                    child_id="L01",
                    step_order=1,
                    operation="substitute",
                    tier="syllable",
                    dsl="STRESS > initial",
                ),
                InferredBranchRule(
                    rule_id="P1_D",
                    parent_id="Root",
                    child_id="L01",
                    step_order=2,
                    operation="delete",
                    dsl="$VOWEL > Ø / $VOWEL[@stressed] $CONSONANT _ $CONSONANT $VOWEL",
                    affected_form_changes=(
                        RuleFormChange(concept_id="CONCEPT_001", source_segment="a", target_segment="Ø"),
                        RuleFormChange(concept_id="CONCEPT_002", source_segment="a", target_segment="Ø"),
                    ),
                ),
            ),
        }
    )
    rep_poly = evaluate_synthphylo_reconstruction(truth, sub_polytomy)
    assert rep_poly.rules_chronology.rule_extension_overall.f1 == pytest.approx(1.0)
    assert rep_poly.rules_chronology.rule_extension_overall.false_positives == 0
    assert rep_poly.rules_chronology.inferred_to_true_rule_map["P1_S"] == "N_Root->N_West:EV_STRESS_SHIFT"

    # Asymmetric Fwd Leaf Exact: 1.0 exact, 0.0 token & feature NED!
    assert rep.rules_chronology.forward_leaf_exact_rate == pytest.approx(1.0)
    assert rep.rules_chronology.forward_leaf_token_ned == pytest.approx(0.0)
    assert rep.rules_chronology.forward_leaf_feature_ned == pytest.approx(0.0)

    # Verify wrong-syllable stress on L01 (stress-marked) IS penalized while omitting ˈ on N_Root scores lexical_stress_exact_accuracy=0.0!
    sub_wrong_stress = sub.model_copy(
        update={
            "node_proto_forms": {
                "Root": {
                    "CONCEPT_001": ("p", "a", "t", "a", "k", "a"),  # unmarked -> 0 (no free syl-0 default!)
                    "CONCEPT_002": ("p", "a", "t", "a", "k", "a"),  # unmarked -> 0
                },
                "Proto_West": sub.node_proto_forms["Proto_West"],
            },
            "forward_leaf_predictions": {
                **sub.forward_leaf_predictions,
                "L01": {
                    "CONCEPT_001": ("p", "a", "t", "k", "ˈa"),  # wrong syllable on stress-marked leaf!
                    "CONCEPT_002": ("p", "ˈa", "d", "k", "a"),
                },
            },
        }
    )
    rep_wrong = evaluate_synthphylo_reconstruction(truth, sub_wrong_stress)
    assert rep_wrong.proto_reconstruction.overall.raw_exact_rate == pytest.approx(1.0)
    assert rep_wrong.proto_reconstruction.lexical_stress_exact_accuracy == pytest.approx(0.0)
    assert rep_wrong.rules_chronology.forward_leaf_exact_rate == pytest.approx(5.0 / 6.0)
    assert rep_wrong.rules_chronology.forward_leaf_feature_ned is not None
    assert rep_wrong.rules_chronology.forward_leaf_feature_ned > 0.0

    # Verify CLI tools/evaluate_synthphylo_run.py runs cleanly and emits synthphylo-eval-v2.1!
    sub_path = tmp_path / "submission.json"
    sub_path.write_text(sub.model_dump_json(indent=2), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "evaluate_synthphylo_run.py"),
            "--bundle",
            str(bundle_root),
            "--submission",
            str(sub_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_payload = json.loads(proc.stdout)
    assert cli_payload["report"]["schema_version"] == "synthphylo-eval-v2.1"
    assert cli_payload["report"]["proto_reconstruction"]["lexical_stress_exact_accuracy"] == pytest.approx(1.0)

    # Also verify workspace_to_synthphylo_submission preserves tier="syllable" for STRESS > ... rules.
    ws = _build_stress_workspace()
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            concept_overrides={"C1": ("p", "a", "t", "ˈa", "k", "a")},
        ),
        ws,
        "c_asm",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Root draft with stressed form for submission export test.",
            node_id="Root",
            hypothesis_id=asm.hypothesis_id,
        ),
        ws,
        "c_com",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add STRESS > initial rule to verify tier export in submission.",
            parent_id="Root",
            child_id="L_UNMARKED",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Retract stress to initial syllable.",
                    rule_id="ST1",
                    dsl="STRESS > initial",
                ),
            ),
        ),
        ws,
        "c_ed",
    )
    exported = workspace_to_synthphylo_submission(ws)
    assert len(exported.branch_rules) == 1
    assert exported.branch_rules[0].tier == "syllable"
    assert exported.branch_rules[0].dsl == "STRESS > initial"
    assert strip_stress_from_segments(exported.forward_leaf_predictions["L_UNMARKED"]["C1"]) == (
        "p", "a", "t", "a", "k", "a"
    )


def test_legacy_run11_rescore_fallback_parity() -> None:
    """Verify offline re-scoring of legacy dev run11 (lacking truth/rule_extensions.json)
    runs cleanly with zero crashes and exact Full-Tree Validated-Target parity."""
    bundle_dir = REPO_ROOT / "runs" / "unsloth_inkling_5lang" / "SYNTH_5LANG_BLIND_070"
    run_dir = REPO_ROOT / "runs" / "unsloth_inkling_5lang" / "run11_gemini_helium_medium_patched"
    sub_path = run_dir / "synthphylo_submission.json"
    if not (bundle_dir.is_dir() and sub_path.is_file()):
        pytest.skip("Legacy dev run11 artifacts not present on disk")

    truth = load_synthphylo_truth_bundle(bundle_dir)
    assert truth.rule_extensions is None
    sub = SynthPhyloRunSubmission.model_validate_json(sub_path.read_text(encoding="utf-8"))
    rep = evaluate_synthphylo_reconstruction(truth, sub)

    assert rep.schema_version == "synthphylo-eval-v2.1"
    assert rep.proto_reconstruction.lexical_stress_exact_accuracy is None
    assert rep.proto_reconstruction.full_tree_validated_target is not None
    assert rep.proto_reconstruction.full_tree_validated_target.count == 119
    assert rep.proto_reconstruction.full_tree_validated_target.raw_exact_rate == pytest.approx(
        0.8823529411764706
    )
    assert rep.proto_reconstruction.full_tree_validated_target.raw_mean_feature_ned == pytest.approx(
        0.0337484993997599
    )
    assert rep.rules_chronology.forward_leaf_exact_rate == pytest.approx(0.6850828729281768)


def test_review_m2_hiatus_and_m3_wanderwort_preimage_fallback_redock(tmp_path: Path) -> None:
    """Regression tests for Gate Review M2 (hiatus VV ordinal + stressed_vowel_index) and
    M3 (taxon-level stress in Wanderwort/pre-image, fallback DELETE ˈ re-dock, partial rule_extensions)."""
    # 1. M2: Hiatus VV scoring (`l aː ˈi` with stressed_vowel_index=1 AND fallback stressed_syllable_index=1)
    bundle_root = _create_v21_stress_and_extensions_bundle(tmp_path)
    proto_path = bundle_root / "truth" / "proto_lexicons.json"
    proto_data = json.loads(proto_path.read_text(encoding="utf-8"))
    # Turn CONCEPT_001 into hiatus `l aː i` (with stressed_vowel_index=1) and CONCEPT_002 into `l aː i t a` (fallback stressed_syllable_index=1, no stressed_vowel_index)
    proto_data["proto_forms"][0]["tokens"] = ["l", "aː", "i"]
    proto_data["proto_forms"][0]["stressed_syllable_index"] = 1
    proto_data["proto_forms"][0]["stressed_vowel_index"] = 1
    proto_data["proto_forms"][0]["morpheme_slices"][0]["end_index"] = 3
    proto_data["proto_forms"][0]["morpheme_slices"][0]["tokens"] = ["l", "aː", "i"]
    proto_data["proto_forms"][1]["tokens"] = ["l", "aː", "i", "t", "a"]
    proto_data["proto_forms"][1]["stressed_syllable_index"] = 1
    proto_data["proto_forms"][1]["morpheme_slices"][0]["end_index"] = 5
    proto_data["proto_forms"][1]["morpheme_slices"][0]["tokens"] = ["l", "aː", "i", "t", "a"]
    proto_path.write_text(json.dumps(proto_data, indent=2), encoding="utf-8")

    truth = load_synthphylo_truth_bundle(bundle_root)
    assert truth.proto_lexicons.proto_forms[0].stressed_vowel_index == 1
    assert truth.proto_lexicons.proto_forms[1].stressed_vowel_index is None

    sub_hiatus_exact = SynthPhyloRunSubmission(
        dataset_id="SYNTH_V21_STRESS",
        inferred_newick="((L01,L02)Proto_West,L03)Root;",
        node_proto_forms={
            "Root": {
                "CONCEPT_001": ("l", "aː", "ˈi"),
                "CONCEPT_002": ("l", "aː", "ˈi", "t", "a"),
            },
        },
    )
    rep_hiatus = evaluate_synthphylo_reconstruction(truth, sub_hiatus_exact)
    assert rep_hiatus.proto_reconstruction.lexical_stress_exact_accuracy == pytest.approx(1.0)

    # Wrong vowel stressed (`l aː i t ˈa`, ordinal 2 vs expected 1) MUST score 0.0 (no diphthong-merge false positive!).
    sub_hiatus_wrong = SynthPhyloRunSubmission(
        dataset_id="SYNTH_V21_STRESS",
        inferred_newick="((L01,L02)Proto_West,L03)Root;",
        node_proto_forms={
            "Root": {
                "CONCEPT_001": ("l", "ˈaː", "i"),
                "CONCEPT_002": ("l", "aː", "i", "t", "ˈa"),
            },
        },
    )
    rep_hiatus_wrong = evaluate_synthphylo_reconstruction(truth, sub_hiatus_wrong)
    assert rep_hiatus_wrong.proto_reconstruction.lexical_stress_exact_accuracy == pytest.approx(0.0)

    # 2. M3b: _is_wanderwort_vetoed and _find_best_rule_preimage use taxon-level stress & stress_aware_feature_ned.
    ws = _build_stress_workspace()
    eng = ForwardRuleEngine()
    compiled_ww = {"Root->L_UNMARKED": (eng.parse("p > f", rule_id="P2F"),)}
    assert _is_wanderwort_vetoed(
        ws.current_snapshot,
        eng,
        compiled_ww,
        child_node_id="L_UNMARKED",
        ch_phon=("p", "a", "t", "a"),
        ext_node_id="L_MARKED_OK",
        ext_phon=("p", "ˈa", "t", "a"),
        concept_id="C1",
        child_stress_transcribed=False,
        ext_stress_transcribed=True,
    ) is True

    # Stressed candidate pre-image deriving unmarked child via p > f matches with exact=True, fwd_ned=0.0.
    pre = _find_best_rule_preimage(
        eng,
        compiled_ww,
        "Root->L_UNMARKED",
        ("f", "a", "t", "a"),
        [("p", "ˈa", "t", "a")],
        concept_id="C1",
        child_stress_transcribed=False,
    )
    assert pre is not None
    cand_proto, fwd_ned, fwd_exact, ext_ned, _ext_compat = pre
    assert fwd_exact is True
    assert fwd_ned == pytest.approx(0.0)
    assert ext_ned == pytest.approx(0.0)
    assert strip_stress_from_segments(cand_proto) == ("p", "a", "t", "a")

    # 3. M3c: Fallback _apply_dsl_rule_to_tokens DELETE re-docks ˈ (preceding else following, same + domain).
    catalog = _build_class_catalog(truth)
    out_mid, ch_mid = _apply_dsl_rule_to_tokens(
        ("p", "a", "t", "ˈa", "k", "a"), "a > Ø / t _ k", "delete", catalog
    )
    assert out_mid == ("p", "ˈa", "t", "k", "a")
    assert ch_mid == [("a", "Ø")]
    out_init, _ = _apply_dsl_rule_to_tokens(
        ("p", "ˈa", "t", "a"), "a > Ø / # p _", "delete", catalog
    )
    assert out_init == ("p", "t", "ˈa")
    out_comp, _ = _apply_dsl_rule_to_tokens(
        ("p", "a", "t", "ˈa", "+", "k", "a"), "a > Ø / t _", "delete", catalog
    )
    assert out_comp == ("p", "ˈa", "t", "+", "k", "a")

    # 4. M3c: Partial truth/rule_extensions.json still advances cur_true_forms so downstream fallback sees fed forms!
    partial_bundle = tmp_path / "SYNTH_PARTIAL_EXT"
    partial_truth = partial_bundle / "truth"
    partial_cldf = partial_truth / "cldf_truth"
    partial_cldf.mkdir(parents=True, exist_ok=True)
    # Create minimal feeding cascade: R1 (`p > f`) recorded in rule_extensions.json, R2 (`f > h`) OMITTED from rule_extensions.json!
    (partial_truth / "tree.nwk").write_text("(L1,L2)N_Root;\n", encoding="utf-8")
    (partial_truth / "proto_lexicons.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-truth-v1.1",
                "family_id": "SYNTH_PARTIAL_EXT",
                "dataset_id": "SYNTH_PARTIAL_EXT",
                "root_node_id": "N_Root",
                "newick": "(L1,L2)N_Root;",
                "proto_forms": [
                    {
                        "form_id": "PF1",
                        "node_id": "N_Root",
                        "concept_id": "C1",
                        "tokens": ["p", "a", "t", "a"],
                        "morpheme_slices": [
                            {"morph_id": "m1", "etymon_id": "E1", "start_index": 1, "end_index": 4, "tokens": ["p", "a", "t", "a"]}
                        ],
                        "etymon_id": "E1",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (partial_truth / "branch_rules.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-truth-v1.1",
                "family_id": "SYNTH_PARTIAL_EXT",
                "rules": [
                    {
                        "rule_id": "R1",
                        "branch_id": "N_Root->L1",
                        "step_order": 0,
                        "time_from_root_ky": 0.3,
                        "rule_family": "lenition",
                        "operation": "substitute",
                        "target_symbols": ["p"],
                        "explicit_mapping": {"p": "f"},
                        "dsl_projection": "p > f",
                        "affected_form_count": 1,
                    },
                    {
                        "rule_id": "R2",
                        "branch_id": "N_Root->L1",
                        "step_order": 1,
                        "time_from_root_ky": 0.7,
                        "rule_family": "lenition",
                        "operation": "substitute",
                        "target_symbols": ["f"],
                        "explicit_mapping": {"f": "h"},
                        "dsl_projection": "f > h",
                        "affected_form_count": 1,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    # Partial sidecar: ONLY R1 present; R2 omitted!
    (partial_truth / "rule_extensions.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-truth-v1.1",
                "family_id": "SYNTH_PARTIAL_EXT",
                "dataset_id": "SYNTH_PARTIAL_EXT",
                "rule_extensions": [
                    {
                        "branch_id": "N_Root->L1",
                        "rule_id": "R1",
                        "step_order": 0,
                        "operation": "substitute",
                        "affected_concept_ids": ["C1"],
                        "extension_triples": [["C1", "p", "f"]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (partial_truth / "events.json").write_text(
        json.dumps({"schema_version": "synthphylo-truth-v1.1", "family_id": "SYNTH_PARTIAL_EXT", "events": []}),
        encoding="utf-8",
    )
    (partial_truth / "derivation_traces.json").write_text(
        json.dumps({"schema_version": "synthphylo-truth-v1.1", "family_id": "SYNTH_PARTIAL_EXT", "edges": []}),
        encoding="utf-8",
    )
    _write_csv(
        partial_cldf / "forms_loans.csv",
        ["Form_ID", "Raw_Form_ID", "Language_ID", "Raw_Language_ID", "Parameter_ID", "Loan", "Loan_Event_ID", "Segments"],
        [
            {"Form_ID": "F1", "Raw_Form_ID": "F1", "Language_ID": "L1", "Raw_Language_ID": "L1", "Parameter_ID": "C1", "Loan": "false", "Loan_Event_ID": "", "Segments": "h a t a"},
            {"Form_ID": "F2", "Raw_Form_ID": "F2", "Language_ID": "L2", "Raw_Language_ID": "L2", "Parameter_ID": "C1", "Loan": "false", "Loan_Event_ID": "", "Segments": "p a t a"},
        ],
    )
    _write_csv(
        partial_cldf / "cognates.csv",
        ["ID", "Form_ID", "Raw_Form_ID", "Cognateset_ID", "Raw_Etymon_ID", "Segment_Slice", "Doubt"],
        [
            {"ID": "CG1", "Form_ID": "F1", "Raw_Form_ID": "F1", "Cognateset_ID": "E1", "Raw_Etymon_ID": "E1", "Segment_Slice": "1:4", "Doubt": "false"},
            {"ID": "CG2", "Form_ID": "F2", "Raw_Form_ID": "F2", "Cognateset_ID": "E1", "Raw_Etymon_ID": "E1", "Segment_Slice": "1:4", "Doubt": "false"},
        ],
    )
    p_truth = load_synthphylo_truth_bundle(partial_bundle)
    p_sub = SynthPhyloRunSubmission(
        dataset_id="SYNTH_PARTIAL_EXT",
        inferred_newick="(L1,L2)Root;",
        branch_rules=(
            InferredBranchRule(
                rule_id="I1",
                parent_id="Root",
                child_id="L1",
                step_order=0,
                dsl="p > f",
                affected_form_changes=(RuleFormChange(concept_id="C1", source_segment="p", target_segment="f"),),
            ),
            InferredBranchRule(
                rule_id="I2",
                parent_id="Root",
                child_id="L1",
                step_order=1,
                dsl="f > h",
                affected_form_changes=(RuleFormChange(concept_id="C1", source_segment="f", target_segment="h"),),
            ),
        ),
        node_proto_forms={"Root": {"C1": ("p", "a", "t", "a")}},
    )
    p_rep = evaluate_synthphylo_reconstruction(p_truth, p_sub)
    assert p_rep.rules_chronology.rule_extension_overall.f1 == pytest.approx(1.0)
    assert p_rep.rules_chronology.rule_extension_overall.true_positives == 2
