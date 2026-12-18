"""Verification gates for linguistic core: 10-op ForwardRuleEngine, relative chronology,
28-feature BIPA, SyllableTierAligner, units-v3 Merkle re-binding, multi-pass clade
revision, and opt-in paradigm internal reconstruction.
"""

from __future__ import annotations

from typing import Any

import pytest

from cognate_reconstruction.agent.compaction import (
    InterruptibilityClass,
    classify_tool_interruptibility,
)
from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.family_orchestrator import FamilySessionOrchestrator
from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    WorkspaceCascadeRulePreviewSpec,
    WorkspaceTestRuleCascadeArgs,
    WorkspaceTestSoundLawArgs,
    edit_branch_rules,
    verify_branch_derivation_tool,
    verify_family_derivation_tool,
    workspace_test_rule_cascade,
    workspace_test_sound_law,
)
from cognate_reconstruction.agent.tools.inspect_paradigms import (
    InspectParadigmsArgs,
    inspect_paradigms,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    CommitNodeProtoLexiconArgs,
    SurveyNodeDossierArgs,
    WorkspaceAlignmentOverrideSpec,
    WorkspaceGetAlignmentsArgs,
    WorkspaceMorphemeSegmentationSpec,
    WorkspacePolarizeArgs,
    WorkspaceRealignArgs,
    WorkspaceSegmentMorphemesArgs,
    WorkspaceSharedClaimSpec,
    WorkspaceSummarizeCorrespondencesArgs,
    WorkspaceTestProtoAssemblyArgs,
    commit_node_proto_lexicon,
    survey_node_dossier,
    workspace_get_alignments,
    workspace_polarize,
    workspace_realign,
    workspace_segment_morphemes,
    workspace_summarize_correspondences,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.agent.tools.rebind import (
    rebind_hypothesis_claims,
    rebind_units_v3_correspondences,
)
from cognate_reconstruction.agent.tools.topology_tools import (
    OrderedSoundRuleSpec,
    ProposeCladeArgs,
    propose_clade_tool as propose_clade,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    default_workspace_tool_registry,
)
from cognate_reconstruction.alignment.correspondence_sets import (
    build_correspondence_sets,
    prosodic_context_association_pairs,
)
from cognate_reconstruction.alignment.feature_aligner import FeatureMSAAligner
from cognate_reconstruction.alignment.units import evidence_map
from cognate_reconstruction.morphology.internal_reconstruction import (
    analyze_family_paradigms,
)
from cognate_reconstruction.morphology.reduplication import detect_reduplication
from cognate_reconstruction.phonology.conservatism import (
    compute_child_conservatism_reports,
    compute_marginal_segment_profiles,
)
from cognate_reconstruction.phonology.features import (
    BIPA_FEATURE_NAMES,
    BUILTIN_BIPA_NATURAL_CLASSES,
    feature_distance,
    is_tone_token,
    parse_bipa_segment,
    sequence_feature_ned,
)
from cognate_reconstruction.phonology.naturalness import (
    NATURALNESS_FEATURE_NAMES,
    log_naturalness_prior,
    rule_specificity_weight,
)
from cognate_reconstruction.phonology.prosody import (
    SyllableTierAligner,
    align_sequences_syllable_tier,
    analyze_prosodic_word,
)
from cognate_reconstruction.rules.engine import remap_form_analysis_for_rule
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.schemas.beam import CandidateDerivation
from cognate_reconstruction.schemas.evidence import (
    UNITS_V3_CONTRACT_VERSION,
    EvidencePiece,
    FormAnalysis,
    PieceSource,
)
from cognate_reconstruction.schemas.forward import ForwardRuleOperation
from cognate_reconstruction.schemas.lexicon import (
    FormProvenance,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.phoneme_classes import PhonemeClassRegistry
from cognate_reconstruction.schemas.rules import (
    AnomalyReport,
    AnomalyType,
    ApplicationStatus,
    FormRuleResult,
    MatchLocation,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    LexemeParadigm,
    ParadigmCellForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    BorrowingAnnotation,
    NodeProtoLexiconState,
    VerifyBranchDerivationArgs,
    VerifyFamilyDerivationArgs,
)
from cognate_reconstruction.traversal.beam import (
    FEATURE_NATURALNESS_TIE_BREAK_POLICY,
    AdaptiveBeamRetentionPolicy,
    normalize_and_prune,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import diagnose_root_asymmetries


# ============================================================================
# Gate 1: All 10 ForwardRuleOperations + Lossless FormAnalysis Index Remapping
# ============================================================================


def test_forward_engine_all_10_ops_and_lossless_remap() -> None:
    """Verify all 10 ForwardRuleOperations, compound/empty guards, and lossless FormAnalysis remapping."""
    engine = ForwardRuleEngine()

    # 1. SUBSTITUTE: literal + [+feature] delta + `-` transparency + `+` compound blocking
    r_sub_lit = engine.parse("p > f / $VOWEL _ $VOWEL", rule_id="S1")
    assert r_sub_lit.operation == ForwardRuleOperation.SUBSTITUTE
    assert engine.apply_rule(r_sub_lit, ("a", "p", "a")).output_segments == ("a", "f", "a")
    # Transparent across `-` affix boundary:
    assert engine.apply_rule(r_sub_lit, ("a", "-", "p", "a")).output_segments == ("a", "-", "f", "a")
    # Blocked across `+` compound boundary (respect_compound_boundary=True):
    assert engine.apply_rule(r_sub_lit, ("a", "+", "p", "a")).output_segments == ("a", "+", "p", "a")

    r_sub_feat = engine.parse("$VOICELESS_STOP > [+voice] / $VOWEL _ $VOWEL", rule_id="S2")
    assert engine.apply_rule(r_sub_feat, ("a", "t", "a", "k", "u")).output_segments == (
        "a", "d", "a", "g", "u"
    )

    # 2. DELETE + WOULD_EMPTY_FORM guard
    r_del = engine.parse("V > Ø / _ #", operation=ForwardRuleOperation.DELETE, rule_id="D1")
    assert engine.apply_rule(r_del, ("f", "a", "ð", "a")).output_segments == ("f", "a", "ð")
    # Deleting sole segment refuses with WOULD_EMPTY_FORM:
    empty_step = engine.apply_rule(r_del, ("a",))
    assert empty_step.status == ApplicationStatus.WOULD_EMPTY_FORM
    assert empty_step.output_segments == ("a",)
    assert not empty_step.applied

    # 3. EPENTHESIS (zero-width MatchLocation + requires context)
    with pytest.raises(ValueError, match="EPENTHESIS"):
        engine.parse("Ø > ə / _", operation=ForwardRuleOperation.EPENTHESIS, rule_id="BAD_EP")
    r_ep = engine.parse("Ø > ə / $STOP _ $STOP", operation=ForwardRuleOperation.EPENTHESIS, rule_id="E1")
    ep_analysis = FormAnalysis(
        pieces=(
            EvidencePiece(unit_id="cog:root", cognate_set_id="root", kind="cognate", segment_indices=(0, 1)),
            EvidencePiece(unit_id="cog:suf", cognate_set_id="suf", kind="cognate", segment_indices=(2, 3)),
        ),
        claim="source",
    )
    ep_step = engine.apply_rule(r_ep, ("a", "p", "t", "a"), analysis=ep_analysis)
    assert ep_step.output_segments == ("a", "p", "ə", "t", "a")
    assert ep_step.locations[0].start_token == 2
    assert ep_step.locations[0].end_token == 2
    assert ep_step.locations[0].replacement_length == 1
    assert ep_step.remapped_analysis is not None
    ep_step.remapped_analysis.validate_segments(len(ep_step.output_segments))
    assert [p.unit_id for p in ep_step.remapped_analysis.pieces] == ["cog:root", "cog:suf"]
    assert ep_step.remapped_analysis.pieces[0].segment_indices == (0, 1, 2)
    assert ep_step.remapped_analysis.pieces[1].segment_indices == (3, 4)

    # Also test insertion_anchor="right_piece" directly on MatchLocation
    ep_right_res = FormRuleResult(
        form_id="f1",
        input_segments=("a", "p", "t", "a"),
        output_segments=("a", "p", "ə", "t", "a"),
        status=ApplicationStatus.APPLIED,
        locations=(MatchLocation(start_token=2, end_token=2, replacement_length=1, insertion_anchor="right_piece"),),
        explanation="epenthesis right anchor",
    )
    remapped_right = remap_form_analysis_for_rule(ep_analysis, r_ep, ep_right_res, lossless=True)
    assert remapped_right is not None
    assert remapped_right.pieces[0].segment_indices == (0, 1)
    assert remapped_right.pieces[1].segment_indices == (2, 3, 4)

    # 4. COALESCE (2 -> 1 fusion + cross-piece fused:<u1>+<u2> lossless remap!)
    r_coal = engine.parse("a i > e / _", operation=ForwardRuleOperation.COALESCE, rule_id="C1")
    coal_analysis = FormAnalysis(
        pieces=(
            EvidencePiece(
                unit_id="cog:stem",
                cognate_set_id="stem",
                kind="cognate",
                segment_indices=(0, 1),
                sources=(PieceSource(form_id="f1", cognate_set_id="stem", segment_indices=(0, 1)),),
            ),
            EvidencePiece(
                unit_id="cog:suff",
                cognate_set_id="suff",
                kind="cognate",
                segment_indices=(2, 3),
                sources=(PieceSource(form_id="f1", cognate_set_id="suff", segment_indices=(2, 3)),),
            ),
        ),
        claim="source",
    )
    coal_step = engine.apply_rule(r_coal, ("p", "a", "i", "t"), analysis=coal_analysis)
    assert coal_step.output_segments == ("p", "e", "t")
    assert coal_step.remapped_analysis is not None
    coal_step.remapped_analysis.validate_segments(3)
    assert len(coal_step.remapped_analysis.pieces) == 1
    assert coal_step.remapped_analysis.pieces[0].unit_id == "fused:cog:stem+cog:suff"
    assert coal_step.remapped_analysis.pieces[0].segment_indices == (0, 1, 2)
    assert len(coal_step.remapped_analysis.pieces[0].sources) == 2

    # 5. SPLIT (1 -> 2 diphthongization under @stressed)
    r_split = engine.parse("eː > i e / _ @stressed", operation=ForwardRuleOperation.SPLIT, rule_id="SP1")
    split_step = engine.apply_rule(r_split, ("p", "eː", "t", "a"))
    assert split_step.output_segments == ("p", "i", "e", "t", "a")
    assert split_step.locations[0].replacement_length == 2

    # 6. METATHESIS (indexed back-references \2 \1)
    r_meta = engine.parse("$LIQUID $VOWEL > \\2 \\1 / _ @coda", operation=ForwardRuleOperation.METATHESIS, rule_id="M1")
    meta_step = engine.apply_rule(r_meta, ("k", "r", "a", "t"))
    assert meta_step.output_segments == ("k", "a", "r", "t")

    # 7. COMPENSATORY_LENGTHENING ($VOWEL $STOP > \1[+long] Ø / _ @coda)
    r_cl = engine.parse(
        "$VOWEL $STOP > \\1[+long] Ø / _ @coda",
        operation=ForwardRuleOperation.COMPENSATORY_LENGTHENING,
        rule_id="CL1",
    )
    cl_step = engine.apply_rule(r_cl, ("k", "a", "t", "p", "a"))
    assert cl_step.output_segments == ("k", "aː", "p", "a")

    # 8. VOWEL_HARMONY (non-local [tier=vowel] skipping intervening consonants)
    r_vh = engine.parse(
        "$VOWEL[-back] > [+back] / $VOWEL[+back] _ [tier=vowel]",
        operation=ForwardRuleOperation.VOWEL_HARMONY,
        rule_id="VH1",
    )
    vh_step = engine.apply_rule(r_vh, ("k", "u", "t", "l", "i", "p", "e"))
    assert vh_step.applied
    # Both non-back vowels (`i`, `e`) harmonize to [+back] skipping `t, l, p`!
    assert parse_bipa_segment(vh_step.output_segments[4]).features["back"] == "+"
    assert parse_bipa_segment(vh_step.output_segments[6]).features["back"] == "+"
    assert vh_step.output_segments[2] == "t" and vh_step.output_segments[3] == "l"

    # 9. TONOGENESIS_CODA (@coda:{p, t, k, ʔ} > Ø & TONE:=⁴)
    r_tono = engine.parse(
        "@coda:{p, t, k, ʔ} > Ø & TONE:=⁴",
        operation=ForwardRuleOperation.TONOGENESIS_CODA,
        rule_id="TG1",
    )
    tono_step = engine.apply_rule(r_tono, ("m", "j", "u", "k"))
    assert tono_step.output_segments == ("m", "j", "u", "⁴")
    assert analyze_prosodic_word(tono_step.output_segments).syllables[0].tone_value == "⁴"

    # 10. REGISTROGENESIS_ONSET (@onset:$VOICED_OBSTRUENT > [-voice] & REGISTER:=L)
    r_reg = engine.parse(
        "@onset:$VOICED_OBSTRUENT > [-voice] & REGISTER:=L",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
        rule_id="RG1",
    )
    reg_step = engine.apply_rule(r_reg, ("b", "a", "t"))
    assert reg_step.output_segments == ("p", "a", "t", "L")
    assert analyze_prosodic_word(reg_step.output_segments).syllables[0].register == "L"

    # Complete piece deletion lossless remap: `deleted_piece:<unit_id>@<rule_id>`, NEVER `whole:unknown`!
    del_analysis = FormAnalysis(
        pieces=(
            EvidencePiece(unit_id="cog:root", cognate_set_id="root", kind="cognate", segment_indices=(0, 1, 2)),
            EvidencePiece(unit_id="cog:fv", cognate_set_id="fv", kind="cognate", segment_indices=(3,)),
        ),
        claim="source",
    )
    del_step = engine.apply_rule(r_del, ("f", "a", "ð", "a"), analysis=del_analysis)
    assert del_step.output_segments == ("f", "a", "ð")
    assert del_step.remapped_analysis is not None
    del_step.remapped_analysis.validate_segments(3)
    assert [p.unit_id for p in del_step.remapped_analysis.pieces] == ["cog:root"]
    assert del_step.remapped_analysis.pieces[0].segment_indices == (0, 1, 2)
    assert "deleted_piece:cog:fv@D1" in del_step.remapped_analysis.notes
    assert all(p.unit_id != "whole:unknown" for p in del_step.remapped_analysis.pieces)


# ============================================================================
# Gate 2: verify_branch_derivation Detects A1/A2 Counterbleeding Swap (rev=4)
# ============================================================================


def _build_4lang_counterbleeding_workspace() -> FamilyWorkspace:
    """Build the §11.1 canonical 4-language (A, B, C, D) family with 14 counterbleeding stems + loan."""
    # 14 Proto_West stems with intervocalic -θ- before final vowel (*faθa -> *faða -> fað in A, faθa in B)
    # + 2 palatalization stems (*k i l a -> ʃ i l in A, k i l a in B; C: ʃ i l a, D: k i l a)
    # + 1 borrowed form in A (`A:C017:1` = p i s a)
    # + 1 leveling-masked form in A (`A:C018:1` = f a θ a, leveled back to θ)
    stems_counterbleed = [
        ("C001", ("p", "a", "t", "a"), ("f", "a", "θ", "a"), ("f", "a", "ð"), ("f", "a", "θ", "a"), ("p", "a", "s", "a"), ("p", "a", "s", "a")),
        ("C002", ("m", "o", "t", "u"), ("m", "o", "θ", "u"), ("m", "o", "ð"), ("m", "o", "θ", "u"), ("m", "o", "s", "u"), ("m", "o", "s", "u")),
        ("C003", ("k", "a", "t", "a"), ("k", "a", "θ", "a"), ("k", "a", "ð"), ("k", "a", "θ", "a"), ("k", "a", "s", "a"), ("k", "a", "s", "a")),
        ("C004", ("l", "a", "t", "i"), ("l", "a", "θ", "i"), ("l", "a", "ð"), ("l", "a", "θ", "i"), ("l", "a", "s", "i"), ("l", "a", "s", "i")),
        ("C005", ("n", "u", "t", "a"), ("n", "u", "θ", "a"), ("n", "u", "ð"), ("n", "u", "θ", "a"), ("n", "u", "s", "a"), ("n", "o", "s", "a")),
        ("C006", ("s", "a", "t", "e"), ("s", "a", "θ", "e"), ("s", "a", "ð"), ("s", "a", "θ", "e"), ("s", "a", "s", "e"), ("s", "a", "s", "e")),
        ("C007", ("p", "e", "t", "o"), ("f", "e", "θ", "o"), ("f", "e", "ð"), ("f", "e", "θ", "o"), ("p", "e", "s", "o"), ("p", "e", "s", "o")),
        ("C008", ("r", "a", "t", "u"), ("r", "a", "θ", "u"), ("r", "a", "ð"), ("r", "a", "θ", "u"), ("r", "a", "s", "u"), ("r", "a", "s", "u")),
        ("C009", ("w", "a", "t", "a"), ("w", "a", "θ", "a"), ("w", "a", "ð"), ("w", "a", "θ", "a"), ("w", "a", "s", "a"), ("w", "a", "s", "a")),
        ("C010", ("p", "i", "t", "a"), ("f", "i", "θ", "a"), ("f", "i", "ð"), ("f", "i", "θ", "a"), ("p", "i", "s", "a"), ("p", "i", "s", "a")),
        ("C011", ("q", "a", "t", "a"), ("k", "a", "θ", "a"), ("k", "a", "ð"), ("k", "a", "θ", "a"), ("χ", "a", "s", "a"), ("χ", "a", "s", "a")),
        ("C012", ("q", "o", "t", "u"), ("k", "o", "θ", "u"), ("k", "o", "ð"), ("k", "o", "θ", "u"), ("χ", "o", "s", "u"), ("χ", "o", "s", "u")),
        ("C013", ("p", "o", "t", "e"), ("f", "o", "θ", "e"), ("f", "o", "ð"), ("f", "o", "θ", "e"), ("p", "o", "s", "e"), ("p", "o", "s", "e")),
        ("C014", ("m", "a", "t", "o"), ("m", "a", "θ", "o"), ("m", "a", "ð"), ("m", "a", "θ", "o"), ("m", "a", "s", "o"), ("m", "a", "s", "o")),
    ]
    extra_stems = [
        ("C015", ("k", "i", "l", "a"), ("k", "i", "l", "a"), ("ʃ", "i", "l"), ("k", "i", "l", "a"), ("ʃ", "i", "l", "a"), ("k", "i", "l", "a")),
        ("C016", ("k", "i", "m", "a"), ("k", "i", "m", "a"), ("ʃ", "i", "m"), ("k", "i", "m", "a"), ("ʃ", "i", "m", "a"), ("k", "i", "m", "a")),
        # C017: borrowed loan in A (p i s a violates W1, W2, A2)
        ("C017", ("p", "i", "t", "a"), ("f", "i", "θ", "a"), ("p", "i", "s", "a"), ("f", "i", "θ", "a"), ("p", "i", "s", "a"), ("p", "i", "s", "a")),
        # C018: morphological leveling exception in A
        ("C018", ("n", "a", "t", "a"), ("n", "a", "θ", "a"), ("n", "a", "θ", "a"), ("n", "a", "θ", "a"), ("n", "a", "s", "a"), ("n", "a", "s", "a")),
    ]
    all_rows = stems_counterbleed + extra_stems
    concept_ids = tuple(row[0] for row in all_rows)
    forms: list[InputForm] = []
    for cid, _root, _pw, a_seg, b_seg, c_seg, d_seg in all_rows:
        for tid, seg in (("A", a_seg), ("B", b_seg), ("C", c_seg), ("D", d_seg)):
            forms.append(InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=seg))

    wl = WordlistInput(
        dataset_id="canonical_4lang_chronology",
        taxa=(
            TaxonSpec(taxon_id="A"),
            TaxonSpec(taxon_id="B"),
            TaxonSpec(taxon_id="C"),
            TaxonSpec(taxon_id="D"),
        ),
        concept_ids=concept_ids,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)

    # Propose Proto_West(A, B) and Proto_East(C, D)
    propose_clade(
        ProposeCladeArgs(
            rationale="Shared innovations W1 (*p>f), W2 (*t>θ), and W3 (*q>k) unite A and B into Proto_West.",
            parent_id="Root",
            children=("A", "B"),
            proposed_node_id="Proto_West",
            defining_rules=(
                OrderedSoundRuleSpec(rationale="Labial stop spirantization p > f.", rule_id="W1", dsl="p > f / _"),
                OrderedSoundRuleSpec(rationale="Coronal stop spirantization t > θ.", rule_id="W2", dsl="t > θ / _"),
                OrderedSoundRuleSpec(rationale="Uvular merger q > k.", rule_id="W3", dsl="q > k / _"),
            ),
        ),
        ws,
        "call-pw",
    )
    propose_clade(
        ProposeCladeArgs(
            rationale="Shared innovations E1 (*t>s) and E2 (*q>χ) unite C and D into Proto_East.",
            parent_id="Root",
            children=("C", "D"),
            proposed_node_id="Proto_East",
            defining_rules=(
                OrderedSoundRuleSpec(rationale="Coronal stop assibilation t > s.", rule_id="E1", dsl="t > s / _"),
                OrderedSoundRuleSpec(rationale="Uvular spirantization q > χ.", rule_id="E2", dsl="q > χ / _"),
            ),
        ),
        ws,
        "call-pe",
    )

    # Seed committed proto-lexicons for Root, Proto_West, Proto_East and quarantine loan C017 in A
    pw_forms = {row[0]: row[2] for row in all_rows}
    root_forms = {row[0]: row[1] for row in all_rows}
    pe_forms = {row[0]: row[5] for row in all_rows}
    # For C015/C016 in Proto_East, C palatalized k>ʃ while D retained k -> Proto_East has k
    pe_forms["C015"] = ("k", "i", "l", "a")
    pe_forms["C016"] = ("k", "i", "m", "a")
    # For C005, D lowered u>o before C while C retained u -> Proto_East has u
    pe_forms["C005"] = ("n", "u", "s", "a")

    def _seed(snap, alloc):
        b_id = alloc.next_borrowing_id()
        return {
            "node_proto_lexicons": {
                "Root": NodeProtoLexiconState(
                    node_id="Root",
                    hypothesis_id="h_root",
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept=root_forms,
                    reconstructed_concept_count=len(root_forms),
                    total_target_concepts=len(concept_ids),
                    unaccounted_column_rate=0.0,
                    status="draft",
                ),
                "Proto_West": NodeProtoLexiconState(
                    node_id="Proto_West",
                    hypothesis_id="h_pw",
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept=pw_forms,
                    reconstructed_concept_count=len(pw_forms),
                    total_target_concepts=len(concept_ids),
                    unaccounted_column_rate=0.0,
                    status="draft",
                ),
                "Proto_East": NodeProtoLexiconState(
                    node_id="Proto_East",
                    hypothesis_id="h_pe",
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept=pe_forms,
                    reconstructed_concept_count=len(pe_forms),
                    total_target_concepts=len(concept_ids),
                    unaccounted_column_rate=0.0,
                    status="draft",
                ),
            },
            "borrowings": {
                "A:C017:1": BorrowingAnnotation(
                    borrowing_id=b_id,
                    form_id="A:C017:1",
                    taxon_id="A",
                    concept_id="C017",
                    status="borrowed",
                    donor="C",
                    rationale="Late loan from C retaining p- and final -a.",
                    updated_at_rev=snap.rev + 1,
                )
            },
        }

    ws.commit_mutation("seed_test", "Seed canonical 4-language proto-lexicons and loan.", _seed)
    # Register executable MORPHOLOGICAL_LEVELING mask on A:C018:1
    ws._node_anomalies["Proto_West"] = (
        AnomalyReport(
            form_id="A:C018:1",
            concept_id="C018",
            anomaly_type=AnomalyType.MORPHOLOGICAL_LEVELING,
            explanation="Stem leveled analogically against oblique vowel-final forms.",
        ),
    )
    return ws


def test_verify_branch_derivation_detects_a1_a2_counterbleeding_swap() -> None:
    """Verify bleeding order [A2, A1] triggers counterbleeding swap diagnostic (+14 exact), and reorder fixes it."""
    ws = _build_4lang_counterbleeding_workspace()

    # Author Proto_West -> A rules in WRONG (bleeding) order: A2 (apocope) before A1 (intervocalic voicing)!
    edit_res = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Testing initial branch rule order with final apocope A2 before intervocalic voicing A1.",
            parent_id="Proto_West",
            child_id="A",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Word-final vowel apocope deletes final vowels in A.",
                    rule_id="A2",
                    operation="delete",
                    dsl="V > Ø / _ #",
                ),
                OrderedSoundRuleSpec(
                    rationale="Intervocalic dental fricative voicing θ > ð between vowels.",
                    rule_id="A1",
                    operation="substitute",
                    dsl="θ > ð / V _ V",
                ),
                OrderedSoundRuleSpec(
                    rationale="Velar palatalization k > ʃ before high front vowel i.",
                    rule_id="A3",
                    operation="substitute",
                    dsl="k > ʃ / _ i",
                ),
            ),
        ),
        ws,
        "call-edit-bad",
    )
    assert edit_res.rule_ids == ("A2", "A1", "A3")
    assert ws.current_snapshot.nodes["A"].defining_rule_ids == ("A2", "A1", "A3")

    # Run read-only verify_branch_derivation (default failures_only=True)
    bad_report = verify_branch_derivation_tool(
        VerifyBranchDerivationArgs(parent_id="Proto_West", child_id="A"),
        ws,
        "call-ver-bad",
    )
    assert bad_report.excluded_borrowed_count == 1  # A:C017:1 quarantined
    assert bad_report.masked_leveling_count == 1  # A:C018:1 masked via executable MORPHOLOGICAL_LEVELING
    assert bad_report.evaluated_concept_count == 16  # leveled C018 excluded from denominator
    assert bad_report.residual_count == 14
    assert bad_report.exact_match_count == 2  # C015, C016 (masked C018 excluded from fit)
    assert bad_report.failures_only is True
    assert bad_report.omitted_passing_count == 2
    assert all(not entry.exact_match for entry in bad_report.entries)
    assert len(bad_report.recurring_residual_clusters) >= 1

    # Counterbleeding swap diagnostic MUST detect [A2, A1] -> [A1, A2] fixing 14/14 forms!
    cb_diag = next(
        d
        for d in bad_report.ordering_diagnostics
        if d.current_order == ("A2", "A1") and d.swapped_order == ("A1", "A2")
    )
    assert cb_diag.interaction_kind == "counterbleeding"
    assert cb_diag.exact_match_delta == 14
    assert len(cb_diag.improved_concept_ids) == 14
    assert cb_diag.swapped_exact_matches == 16
    assert "counterbleeds" in cb_diag.summary
    assert "counterbleedings" not in cb_diag.summary

    # Reorder via rationale-first edit_branch_rules(action="reorder") -> [A1, A2, A3]
    reorder_res = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="verify_branch_derivation proved A2 apocope bleeds A1 intervocalic voicing on 14 stems; reorder to counterbleeding A1 >> A2.",
            parent_id="Proto_West",
            child_id="A",
            action="reorder",
            new_rule_order=("A1", "A2", "A3"),
        ),
        ws,
        "call-reorder",
    )
    assert reorder_res.rule_ids == ("A1", "A2", "A3")

    good_report = verify_branch_derivation_tool(
        VerifyBranchDerivationArgs(parent_id="Proto_West", child_id="A"),
        ws,
        "call-ver-good",
    )
    assert good_report.exact_match_rate == 1.0
    assert good_report.residual_count == 0
    assert good_report.entries == ()  # exception-first omits all passing entries!
    assert good_report.omitted_passing_count == 16
    assert all(d.exact_match_delta <= 0 for d in good_report.ordering_diagnostics)

    # Also test pre-observing explicit rule_ids in a mixed [None, "r1"] batch (#58 Note 1)
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add C1 palatalization and test mixed auto-minted + explicit rule_id batch.",
            parent_id="Proto_East",
            child_id="C",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Palatalization of k before i in C.", rule_id=None, dsl="k > ʃ / _ i"),
                OrderedSoundRuleSpec(rationale="Identity placeholder rule testing r1 pre-observe.", rule_id="r1", dsl="x > χ / _"),
            ),
        ),
        ws,
        "call-preobs",
    )
    c_rule_ids = tuple(r.rule_id for r in ws.current_snapshot.branch_rules["Proto_East->C"])
    assert len(set(c_rule_ids)) == 2
    assert "r1" in c_rule_ids

    # Clean up Proto_East->C and add D1 on Proto_East->D, then run verify_family_derivation!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Remove vacuous placeholder rule r1 on Proto_East->C.",
            parent_id="Proto_East",
            child_id="C",
            action="remove",
            target_rule_id="r1",
        ),
        ws,
        "call-rm-r1",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Lowering u > o before consonants on Proto_East->D.",
            parent_id="Proto_East",
            child_id="D",
            action="append",
            rules=(OrderedSoundRuleSpec(rationale="Closed/pre-consonantal u > o in D.", rule_id="D1", dsl="u > o / _ C"),),
        ),
        ws,
        "call-d1",
    )
    fam_res = verify_family_derivation_tool(VerifyFamilyDerivationArgs(), ws, "call-fam")
    assert fam_res.end_to_end_exact_match_rate == 1.0
    assert fam_res.end_to_end_residual_count == 0
    assert fam_res.excluded_borrowed_count == 1
    assert len(fam_res.branch_rollups) == 6

    # Also test workspace preview tools test_sound_law & test_rule_cascade
    sl_preview = workspace_test_sound_law(
        WorkspaceTestSoundLawArgs(node_id="Proto_West", dsl="θ > ð / V _ V"),
        ws,
        "call-sl",
    )
    assert sl_preview.applied_count >= 14
    casc_preview = workspace_test_rule_cascade(
        WorkspaceTestRuleCascadeArgs(
            node_id="Proto_West",
            rules=(
                WorkspaceCascadeRulePreviewSpec(rule_id="p1", dsl="θ > ð / V _ V"),
                WorkspaceCascadeRulePreviewSpec(rule_id="p2", dsl="V > Ø / _ #"),
            ),
        ),
        ws,
        "call-casc",
    )
    assert casc_preview.applications_by_rule["p1"] >= 14
    assert casc_preview.applications_by_rule["p2"] >= 14


# ============================================================================
# Gate 3: SyllableTierAligner, Burmish Checked Tone *4, 28-Feature BIPA & Beam
# ============================================================================


def test_syllable_tier_aligner_burmish_checked_tone() -> None:
    """Verify SyllableTierAligner forbids tone-to-consonant alignment and recovers Burmish checked tone *4."""
    assert len(BIPA_FEATURE_NAMES) == 28
    assert len(BUILTIN_BIPA_NATURAL_CLASSES) >= 32
    assert len(NATURALNESS_FEATURE_NAMES) == 12

    # 28-feature BIPA distance & zero-leakage PhonemeClassRegistry.resolve_from_features
    assert feature_distance("p", "b") < feature_distance("p", "a")
    assert 0.0 <= feature_distance("k", "ʃ") <= 1.0
    visible_segs = ("p", "t", "k", "b", "d", "a", "i", "u")
    resolved_stops = PhonemeClassRegistry.resolve_from_features(
        ("-syllabic", "-sonorant", "-continuant", "-voice"),
        visible_segs,
    )
    assert resolved_stops == ("k", "p", "t")
    assert set(resolved_stops) <= set(visible_segs)  # zero-leakage: no unattested 'q'

    # Naturalness asymmetries
    assert log_naturalness_prior("p", "f", left="a", right="a") > log_naturalness_prior("f", "p", left="a", right="a")
    assert log_naturalness_prior("d", "t", word_final=True) > log_naturalness_prior("t", "d", word_final=True)
    assert rule_specificity_weight(dsl="k > ʃ / _ i") < rule_specificity_weight(dsl="q > k / _", is_merger=True)

    # Burmish-style tonal dataset: checked-stop-coda syllables carry checked tone reflexes (³¹/⁵⁵)
    # while open/sonorant syllables carry smooth tone reflexes (²¹/⁵¹)!
    checked_concepts = [
        ("C001", ("m", "j", "u", "k", "³¹"), ("m", "j", "u", "ʔ", "⁵⁵"), ("m", "j", "u", "k", "³¹")),
        ("C002", ("j", "a", "p", "³¹"), ("j", "a", "ʔ", "⁵⁵"), ("j", "a", "p", "³¹")),
        ("C003", ("ʃ", "u", "k", "³¹"), ("ʃ", "u", "ʔ", "⁵⁵"), ("ʃ", "u", "k", "³¹")),
        ("C004", ("n", "a", "p", "³¹"), ("n", "a", "ʔ", "⁵⁵"), ("n", "a", "p", "³¹")),
        ("C005", ("t", "a", "p", "³¹"), ("t", "a", "ʔ", "⁵⁵"), ("t", "a", "p", "³¹")),
        ("C006", ("k", "a", "t", "³¹"), ("k", "a", "ʔ", "⁵⁵"), ("k", "a", "t", "³¹")),
    ]
    smooth_concepts = [
        ("C007", ("l", "a", "²¹"), ("l", "a", "⁵¹"), ("l", "a", "²¹")),
        ("C008", ("m", "a", "²¹"), ("m", "a", "⁵¹"), ("m", "a", "²¹")),
        ("C009", ("n", "a", "ŋ", "²¹"), ("n", "a", "ŋ", "⁵¹"), ("n", "a", "ŋ", "²¹")),
        ("C010", ("k", "a", "m", "²¹"), ("k", "a", "m", "⁵¹"), ("k", "a", "m", "²¹")),
        ("C011", ("p", "u", "²¹"), ("p", "u", "⁵¹"), ("p", "u", "²¹")),
        ("C012", ("t", "i", "ŋ", "²¹"), ("t", "i", "ŋ", "⁵¹"), ("t", "i", "ŋ", "²¹")),
    ]
    all_burmish = checked_concepts + smooth_concepts

    # Verify ProsodicWordStructure classifies syllable_type accurately without altering segments
    st_checked = analyze_prosodic_word(("m", "j", "u", "k", "³¹"))
    assert st_checked.syllables[0].syllable_type == "checked_stop_coda"
    assert st_checked.slot_roles == ("onset", "medial", "nucleus", "coda", "tone")
    st_open = analyze_prosodic_word(("l", "a", "²¹"))
    assert st_open.syllables[0].syllable_type == "open"
    st_son = analyze_prosodic_word(("n", "a", "ŋ", "²¹"))
    assert st_son.syllables[0].syllable_type == "sonorant_coda"

    # Verify SyllableTierAligner structurally forbids tone-to-consonant alignment even with coda loss!
    aligned_rows, col_roles, _ = align_sequences_syllable_tier(
        [("m", "j", "u", "k", "³¹"), ("m", "j", "u", "⁵⁵"), ("m", "j", "u", "ʔ", "³¹")]
    )
    for col_idx, role in enumerate(col_roles):
        col_vals = [row[col_idx] for row in aligned_rows if row[col_idx] is not None]
        if role == "tone":
            assert all(is_tone_token(tok) for tok in col_vals)
        else:
            assert all(not is_tone_token(tok) for tok in col_vals)

    # Build LanguageLexicons and run SyllableTierAligner + coupled Fisher prosodic screening!
    def _mk_lex(vid: str, col_idx: int) -> LanguageLexicon:
        return LanguageLexicon(
            variety_id=vid,
            name=vid,
            forms=tuple(
                LexicalForm(
                    form_id=f"{vid}:{row[0]}:1",
                    variety_id=vid,
                    concept_id=row[0],
                    segments=row[col_idx],
                    cognate_set_id=row[0],
                    provenance=FormProvenance(dataset_id="burmish_test", source_form_id=f"{vid}:{row[0]}"),
                )
                for row in all_burmish
            ),
        )

    lex_a = _mk_lex("Atsi", 1)
    lex_b = _mk_lex("Rangoon", 2)
    lex_c = _mk_lex("Achang", 3)
    aln_map, _ = evidence_map(
        (lex_a, lex_b, lex_c),
        SyllableTierAligner(),
        evidence_contract_version=UNITS_V3_CONTRACT_VERSION,
    )
    # Zero tone-to-consonant misalignment across every aligned column!
    for aln in aln_map.alignments:
        width = len(aln.members[0].aligned_segments)
        for c_i in range(width):
            toks = [m.aligned_segments[c_i] for m in aln.members if m.aligned_segments[c_i] is not None]
            has_tone = any(is_tone_token(t) for t in toks)
            has_seg = any(not is_tone_token(t) for t in toks)
            assert not (has_tone and has_seg), f"Tone misaligned with segment in {aln.concept_id}: {toks}"

    assocs = prosodic_context_association_pairs(aln_map, min_support=2, alpha=0.05)
    assert len(assocs) >= 1
    checked_hits = [
        a
        for a in assocs
        if a.tier == "prosodic"
        and a.condition in {"@syllable_type:checked_stop_coda", "@coda:$STOP", "@syllable_type:open"}
        and a.fisher_p_value < 0.01
    ]
    assert len(checked_hits) >= 1, f"Expected significant Burmish checked-tone Fisher hit, got {assocs}"

    # Blind ChildConservatismReport flags Rangoon's coda erosion (-p/-t/-k -> -ʔ) vs Atsi/Achang!
    cons = compute_child_conservatism_reports(
        {
            "Atsi": [row[1] for row in all_burmish],
            "Rangoon": [row[2] for row in all_burmish],
            "Achang": [row[3] for row in all_burmish],
        },
        taxon_order=("Atsi", "Rangoon", "Achang"),
    )
    by_tid = {r.taxon_id: r for r in cons}
    assert "coda_erosion" in by_tid["Rangoon"].erosion_flags
    assert by_tid["Atsi"].conservatism_score > by_tid["Rangoon"].conservatism_score
    assert not by_tid["Rangoon"].recommended_witness

    # FeatureMSAAligner scales cleanly to 50 taxa with zero LingPy crashes
    fifty_lexes = tuple(
        LanguageLexicon(
            variety_id=f"L{i:02d}",
            name=f"L{i:02d}",
            forms=(
                LexicalForm(
                    form_id=f"L{i:02d}:C1:1",
                    variety_id=f"L{i:02d}",
                    concept_id="C1",
                    segments=("p" if i % 2 == 0 else "f", "a", "t", "a"),
                    cognate_set_id="C1",
                    provenance=FormProvenance(dataset_id="scale50", source_form_id=f"L{i:02d}:C1"),
                ),
            ),
        )
        for i in range(1, 51)
    )
    from cognate_reconstruction.schemas.alignment import CorrespondenceDetail

    msa50 = FeatureMSAAligner().align_multiple(
        fifty_lexes, correspondence_detail=CorrespondenceDetail.SUMMARY
    )
    assert len(msa50.variety_ids) == 50
    assert len(msa50.alignments) == 1

    # AdaptiveBeamRetentionPolicy reserves simplex-stem diversity slot (`*ʔone`) alongside affixed/reduplicated forms
    policy = AdaptiveBeamRetentionPolicy(
        target_cumulative_mass=0.98,
        min_candidates=3,
        max_candidates=4,
        reserve_simplex_stem_slot=True,
    )
    raw_cands = [
        (("ʔ", "o", "n", "e", "+", "ʔ", "o", "n", "e"), -0.1, CandidateDerivation(derivation_id="d1", child_candidate_ids=())),
        (("f", "a", "+", "ʔ", "o", "n", "e"), -0.4, CandidateDerivation(derivation_id="d2", child_candidate_ids=())),
        (("h", "o", "+", "ʔ", "o", "n", "e"), -0.6, CandidateDerivation(derivation_id="d3", child_candidate_ids=())),
        (("k", "a", "+", "ʔ", "o", "n", "e"), -0.8, CandidateDerivation(derivation_id="d4", child_candidate_ids=())),
        (("ʔ", "o", "n", "e"), -1.5, CandidateDerivation(derivation_id="d5", child_candidate_ids=())),  # simplex stem below top-4!
    ]
    dist = normalize_and_prune(
        "Root",
        "C671",
        raw_cands,
        beam_width=3,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        daughter_forms=[("ʔ", "o", "n", "e"), ("o", "n", "e")],
        adaptive_retention=policy,
    )
    retained_segs = {c.segments for c in dist.candidates}
    assert ("ʔ", "o", "n", "e") in retained_segs

    # Feature-naturalness tie-breaking picks natural `*p` over unnatural `*f` on equal-mass tie
    tied_dist = normalize_and_prune(
        "Root",
        "C_tie",
        [
            (("f", "a"), -0.5, CandidateDerivation(derivation_id="t1", child_candidate_ids=())),
            (("p", "a"), -0.5, CandidateDerivation(derivation_id="t2", child_candidate_ids=())),
        ],
        beam_width=2,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        daughter_forms=[("f", "a"), ("p", "a")],
    )
    assert tied_dist.candidates[0].segments == ("p", "a")

    # MarginalSegmentProfile flags <2% singleton-leaf segments
    marg = compute_marginal_segment_profiles(
        {
            "Atsi": [(f"C{i}", ("p", "a", "t") if i > 0 else ("q", "a", "t")) for i in range(40)],
            "Rangoon": [(f"C{i}", ("p", "a", "ʔ")) for i in range(40)],
        },
        conservatism_reports=cons,
    )
    q_prof = next(m for m in marg if m.segment == "q")
    assert q_prof.is_singleton_taxon
    assert q_prof.classification == "relic_archaism_candidate"


# ============================================================================
# Gate 4: units-v3 Merkle Re-Binding Preserves >= 99% of Unaffected Set IDs
# ============================================================================


def test_units_v3_rebind_preserves_99_percent_sets() -> None:
    """Editing 1 concept out of 120 under units-v3 preserves >= 99% of P*/U* IDs and rebinds claims."""
    onsets = ("p", "t", "k", "m", "n", "l", "r", "s")
    vowels = ("a", "e", "i", "o", "u")
    codas = ("p", "t", "k", "m", "n", "l")

    n_concepts = 120
    concept_ids = tuple(f"C{i:03d}" for i in range(1, n_concepts + 1))
    forms: list[InputForm] = []
    for idx, cid in enumerate(concept_ids):
        o = onsets[idx % len(onsets)]
        v = vowels[(idx // len(onsets)) % len(vowels)]
        c = codas[(idx // (len(onsets) * len(vowels))) % len(codas)]
        o_a = "f" if o == "p" else o
        forms.append(InputForm(form_id=f"A:{cid}:1", taxon_id="A", concept_id=cid, segments=(o_a, v, c)))
        forms.append(InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=(o, v, c)))

    wl = WordlistInput(
        dataset_id="units_v3_merkle_120",
        taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B")),
        concept_ids=concept_ids,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)

    # Initial survey establishes base units-v3 P*/U* IDs + stored hypothesis h1
    base_summary = workspace_summarize_correspondences(
        WorkspaceSummarizeCorrespondencesArgs(node_id="Root", reading="recurrence", limit=100),
        ws,
        "call-sum0",
    )
    base_pids = {s.set_id for s in base_summary.sets}
    old_map = ws._node_alignment_maps["Root:feature_msa"]
    assert old_map.contract_version == UNITS_V3_CONTRACT_VERSION
    assert len(old_map.concept_revisions) == n_concepts

    # Create stored hypothesis referencing top 5 base patterns
    h1_res = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            shared_claims=tuple(
                WorkspaceSharedClaimSpec(
                    pattern_id=s.set_id,
                    proto_segment=s.segments[1] or s.segments[0],
                    confidence=0.95,
                )
                for s in base_summary.sets[:5]
            ),
        ),
        ws,
        "call-h1",
    )
    assert h1_res.hypothesis_id == "h1"

    # Localized edit #1: realign strictly ONE concept (C001) via workspace realign!
    realign_res = workspace_realign(
        WorkspaceRealignArgs(
            rationale="Insert gap on C001 to verify localized units-v3 Merkle re-binding.",
            node_id="Root",
            overrides=(
                WorkspaceAlignmentOverrideSpec(
                    concept_id="C001",
                    rows=(("f", "a", "p", None), (None, "p", "a", "p")),
                ),
            ),
        ),
        ws,
        "call-realign",
    )
    rebind = realign_res.rebind_summary
    assert rebind.affected_concept_ids == ("C001",)
    assert rebind.unaffected_concept_count == n_concepts - 1
    assert rebind.preserved_pattern_ratio >= 0.99
    assert rebind.preserved_local_set_ratio >= 0.99
    assert rebind.rebound_shared_claim_count == 5
    assert rebind.dropped_claim_count == 0

    # Verify unaffected P* IDs remain identical on subsequent summarize_correspondences!
    after_summary = workspace_summarize_correspondences(
        WorkspaceSummarizeCorrespondencesArgs(node_id="Root", reading="recurrence", limit=100),
        ws,
        "call-sum1",
    )
    after_pids = {s.set_id for s in after_summary.sets}
    assert len(base_pids & after_pids) / float(len(base_pids)) >= 0.99

    # Localized edit #2: segment_morphemes on strictly ONE form (A:C002:1)!
    seg_res = workspace_segment_morphemes(
        WorkspaceSegmentMorphemesArgs(
            rationale="Mark morpheme seam on A:C002:1 while preserving >=99% unaffected correspondence IDs.",
            node_id="Root",
            segmentations=(
                WorkspaceMorphemeSegmentationSpec(
                    form_id="A:C002:1",
                    segments=("t", "a", "-", "p"),
                ),
            ),
        ),
        ws,
        "call-seg",
    )
    assert seg_res.rebind_summary.affected_concept_ids == ("C002",)
    assert seg_res.rebind_summary.preserved_pattern_ratio >= 0.99
    assert seg_res.rebind_summary.preserved_local_set_ratio >= 0.99

    # Also test occurrence-indexed repeated pieces (`occurrence_index`, `piece_role`, `discontinuous_group_id`)
    # & deterministic reduplication detector!
    redup = detect_reduplication(("ʔ", "o", "n", "e", "+", "ʔ", "o", "n", "e"), unit_id="cog:671", cognate_set_id="671")
    assert redup.is_reduplicated
    assert redup.kind == "full"
    assert redup.simplex_segments == ("ʔ", "o", "n", "e")
    assert redup.form_analysis is not None
    roles = [p.piece_role for p in redup.form_analysis.pieces if p.kind != "boundary"]
    occ_indices = [p.occurrence_index for p in redup.form_analysis.pieces if p.kind != "boundary"]
    assert set(roles) == {"root", "reduplicant"}
    assert set(occ_indices) == {1, 2}

    # Discontinuous morpheme group tagging validates cleanly on FormAnalysis
    disc_analysis = FormAnalysis(
        pieces=(
            EvidencePiece(unit_id="cog:root", kind="cognate", segment_indices=(0,), occurrence_index=1, piece_role="root", discontinuous_group_id="dg1"),
            EvidencePiece(unit_id="cog:um", kind="cognate", segment_indices=(1, 2), occurrence_index=1, piece_role="infix"),
            EvidencePiece(unit_id="cog:root", kind="cognate", segment_indices=(3, 4), occurrence_index=2, piece_role="root", discontinuous_group_id="dg1"),
        ),
        claim="model",
    )
    disc_analysis.validate_segments(5)


# ============================================================================
# Gate 5: Multi-Pass In-Place Clade Revision Fixes R05 a2 Disambiguation
# ============================================================================


def test_multipass_in_place_clade_revision_fixes_r05_a2() -> None:
    """Verify Pass 1 upward draft -> Root resolution -> in-place clade revision via delta_and_residuals."""
    # Classic R05 a2 scenario:
    # True Root: *k o t a (and 9 regular cognates).
    # Proto_West(A, B): A innovated o > e -> A has `k e t a`, B retained `k o t a` (local 1-vs-1 tie on C001!).
    # Proto_East(C, D): both C and D retain `k o t a` (unanimously disambiguating *o at Root!).
    concepts = [
        ("C001", ("k", "e", "t", "a"), ("k", "o", "t", "a"), ("k", "o", "t", "a"), ("k", "o", "t", "a")),
        ("C002", ("p", "e", "l", "a"), ("p", "o", "l", "a"), ("p", "o", "l", "a"), ("p", "o", "l", "a")),
        ("C003", ("m", "e", "n", "a"), ("m", "o", "n", "a"), ("m", "o", "n", "a"), ("m", "o", "n", "a")),
        ("C004", ("t", "a", "p", "a"), ("t", "a", "p", "a"), ("t", "a", "p", "a"), ("t", "a", "p", "a")),
        ("C005", ("s", "a", "l", "a"), ("s", "a", "l", "a"), ("s", "a", "l", "a"), ("s", "a", "l", "a")),
        ("C006", ("n", "a", "m", "a"), ("n", "a", "m", "a"), ("n", "a", "m", "a"), ("n", "a", "m", "a")),
        ("C007", ("l", "i", "m", "a"), ("l", "i", "m", "a"), ("l", "i", "m", "a"), ("l", "i", "m", "a")),
        ("C008", ("r", "u", "m", "a"), ("r", "u", "m", "a"), ("r", "u", "m", "a"), ("r", "u", "m", "a")),
        ("C009", ("w", "a", "k", "a"), ("w", "a", "k", "a"), ("w", "a", "k", "a"), ("w", "a", "k", "a")),
        ("C010", ("k", "u", "l", "a"), ("k", "u", "l", "a"), ("k", "u", "l", "a"), ("k", "u", "l", "a")),
    ]
    forms = [
        InputForm(form_id=f"{tid}:{row[0]}:1", taxon_id=tid, concept_id=row[0], segments=row[idx])
        for row in concepts
        for idx, tid in ((1, "A"), (2, "B"), (3, "C"), (4, "D"))
    ]
    wl = WordlistInput(
        dataset_id="r05_a2_multipass",
        taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B"), TaxonSpec(taxon_id="C"), TaxonSpec(taxon_id="D")),
        concept_ids=tuple(row[0] for row in concepts),
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)

    # Create clades Proto_West(A, B) and Proto_East(C, D)
    propose_clade(
        ProposeCladeArgs(
            rationale="Group A and B as Proto_West for multi-pass upward/downward disambiguation test.",
            parent_id="Root",
            children=("A", "B"),
            proposed_node_id="Proto_West",
        ),
        ws,
        "call-pw",
    )
    propose_clade(
        ProposeCladeArgs(
            rationale="Group C and D as Proto_East sister clade.",
            parent_id="Root",
            children=("C", "D"),
            proposed_node_id="Proto_East",
        ),
        ws,
        "call-pe",
    )

    # Pass 1 (Upward): Survey Proto_West dossier & draft Proto_West with WRONG local tie guess (*e instead of *o)!
    dossier_pw = survey_node_dossier(SurveyNodeDossierArgs(node_id="Proto_West"), ws, "call-dos-pw")
    assert dossier_pw.child_badges["A"] == "A [ATTESTED]"
    assert dossier_pw.child_badges["B"] == "B [ATTESTED]"
    eo_pat = next(p for p in dossier_pw.disagreeing_patterns if p.reflexes == ("e", "o"))

    pw_h1 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_West",
            shared_claims=(
                WorkspaceSharedClaimSpec(
                    pattern_id=eo_pat.pattern_id,
                    rationale="Initial local draft guesses *e before consulting Root/Proto_East.",
                    proto_segment="e",
                    confidence=0.75,
                ),
            ),
        ),
        ws,
        "call-pw-h1",
    )
    assert pw_h1.detail_mode == "summary"
    c1_pw = commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Pass-1 draft commit for Proto_West before Root and sister comparison.",
            node_id="Proto_West",
            hypothesis_id=pw_h1.hypothesis_id,
        ),
        ws,
        "call-pw-c1",
    )
    assert not c1_pw.is_in_place_revision
    assert ws.current_snapshot.node_proto_lexicons["Proto_West"].proto_forms_by_concept["C001"] == ("k", "e", "t", "a")

    # Draft Proto_East (unanimous *o) and Root (resolving *o from Proto_East!)
    pe_h = workspace_test_proto_assembly(WorkspaceTestProtoAssemblyArgs(node_id="Proto_East"), ws, "call-pe-h")
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit unanimous Proto_East proto-lexicon retaining *o.",
            node_id="Proto_East",
            hypothesis_id=pe_h.hypothesis_id,
        ),
        ws,
        "call-pe-c",
    )

    root_dos = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws, "call-dos-root")
    assert "[CLADE-PROTO" in root_dos.child_badges["Proto_West"]
    root_eo = next(p for p in root_dos.disagreeing_patterns if p.reflexes == ("e", "o"))
    root_h = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            shared_claims=(
                WorkspaceSharedClaimSpec(
                    pattern_id=root_eo.pattern_id,
                    rationale="Proto_East (*o) + B (*o) prove Root retained *o and A fronted *o > e.",
                    proto_segment="o",
                    confidence=0.95,
                ),
            ),
        ),
        ws,
        "call-root-h",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Root proto-lexicon with *o resolved by Proto_East sister agreement.",
            node_id="Root",
            hypothesis_id=root_h.hypothesis_id,
        ),
        ws,
        "call-root-c",
    )

    # Pass 1 (Downward): verify_family_derivation flags mismatch on Root->Proto_West and Proto_West->A!
    fam_pass1 = verify_family_derivation_tool(VerifyFamilyDerivationArgs(), ws, "call-fam-p1")
    assert fam_pass1.end_to_end_residual_count > 0
    assert any(a.first_diverging_branch == "Root->Proto_West" for a in fam_pass1.leaf_attributions)

    # Pass 2 (In-place Clade Revision on Proto_West using base_hypothesis_id -> default delta_and_residuals!)
    pw_h2 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_West",
            base_hypothesis_id=pw_h1.hypothesis_id,
            shared_claims=(
                WorkspaceSharedClaimSpec(
                    pattern_id=eo_pat.pattern_id,
                    rationale="Root and Proto_East confirm Proto_West retained *o; A innovated o > e.",
                    proto_segment="o",
                    confidence=0.95,
                ),
            ),
        ),
        ws,
        "call-pw-h2",
    )
    # Delta Payload Diet check: auto-defaults to delta_and_residuals and returns ONLY the 3 changed concepts!
    assert pw_h2.detail_mode == "delta_and_residuals"
    assert pw_h2.changed_concept_count == 3
    assert {c.concept_id for c in pw_h2.concepts} == {"C001", "C002", "C003"}

    c2_pw = commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="In-place Pass-2 revision of Proto_West restoring *o per Root and Proto_East evidence.",
            node_id="Proto_West",
            hypothesis_id=pw_h2.hypothesis_id,
        ),
        ws,
        "call-pw-c2",
    )
    assert c2_pw.is_in_place_revision is True
    assert c2_pw.previous_hypothesis_id == pw_h1.hypothesis_id
    assert c2_pw.parent_marked_needs_revision == "Root"
    assert ws.current_snapshot.node_proto_lexicons["Proto_West"].proto_forms_by_concept["C001"] == ("k", "o", "t", "a")
    assert ws.current_snapshot.node_proto_lexicons["Root"].status == "needs_revision"

    # Add o > e rule on Proto_West -> A and verify entire family converges to 100% exact match!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="A innovated mid back vowel fronting o > e after splitting from Proto_West.",
            parent_id="Proto_West",
            child_id="A",
            action="append",
            rules=(OrderedSoundRuleSpec(rationale="Fronting o > e in A.", rule_id="A1", dsl="o > e / _"),),
        ),
        ws,
        "call-a1",
    )
    fam_pass2 = verify_family_derivation_tool(VerifyFamilyDerivationArgs(), ws, "call-fam-p2")
    assert fam_pass2.end_to_end_exact_match_rate == 1.0
    assert fam_pass2.end_to_end_residual_count == 0

    # Verify get_alignments & polarize also work cleanly on the revised tree
    alns = workspace_get_alignments(
        WorkspaceGetAlignmentsArgs(node_id="Root", concept_ids=("C001", "C002")),
        ws,
        "call-ga",
    )
    assert len(alns.alignments) == 2


# ============================================================================
# Gate 6: Opt-In Paradigm IR Off by Default & Recovers Final Devoicing
# ============================================================================


def _build_devoicing_paradigm_wordlist(*, include_paradigms: bool) -> WordlistInput:
    """Build a 10-concept dataset where language A neutralizes stem-final *d/*t -> t in citation forms,
    while oblique suffixes (-a, -i) preserve alternating -d- on 5 stems vs invariant -t- on 5 stems."""
    # C001..C005: underlying *d (devoiced to t in A citation; retained d in B and A oblique -a/-i!)
    # C006..C010: underlying *t (t everywhere in A and B!)
    rows = [
        ("C001", ("r", "a", "t"), ("r", "a", "d"), True),
        ("C002", ("b", "a", "t"), ("b", "a", "d"), True),
        ("C003", ("l", "i", "t"), ("l", "i", "d"), True),
        ("C004", ("m", "o", "t"), ("m", "o", "d"), True),
        ("C005", ("k", "u", "t"), ("k", "u", "d"), True),
        ("C006", ("k", "a", "t"), ("k", "a", "t"), False),
        ("C007", ("p", "a", "t"), ("p", "a", "t"), False),
        ("C008", ("s", "i", "t"), ("s", "i", "t"), False),
        ("C009", ("n", "o", "t"), ("n", "o", "t"), False),
        ("C010", ("f", "u", "t"), ("f", "u", "t"), False),
    ]
    forms = []
    paradigms = []
    for cid, a_cit, b_cit, is_voiced in rows:
        forms.append(InputForm(form_id=f"A:{cid}:1", taxon_id="A", concept_id=cid, segments=a_cit))
        forms.append(InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=b_cit))
        if include_paradigms:
            stem = b_cit if is_voiced else a_cit
            paradigms.append(
                LexemeParadigm(
                    variety_id="A",
                    concept_id=cid,
                    citation_form_id=f"A:{cid}:nom",
                    cells=(
                        ParadigmCellForm(cell_form_id=f"A:{cid}:nom", cell_id="NOM", is_citation=True, segments=a_cit),
                        ParadigmCellForm(cell_form_id=f"A:{cid}:gen", cell_id="GEN", is_citation=False, segments=(*stem, "a")),
                        ParadigmCellForm(cell_form_id=f"A:{cid}:dat", cell_id="DAT", is_citation=False, segments=(*stem, "i")),
                    ),
                )
            )
    return WordlistInput(
        dataset_id="paradigm_devoicing_ir",
        taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B")),
        concept_ids=tuple(r[0] for r in rows),
        forms=tuple(forms),
        include_paradigms=include_paradigms,
        paradigms=tuple(paradigms),
    )


def test_paradigm_ir_off_by_default_and_recovers_devoicing() -> None:
    """Verify inspect_paradigms is unregistered when include_paradigms=False and recovers final devoicing when True."""
    # 1. Strictly OFF by default: unregistered (0 tokens, 0 CPU)
    reg_off = default_workspace_tool_registry()
    assert "inspect_paradigms" not in {d.name for d in reg_off.definitions()}
    ws_off = FamilyWorkspace(_build_devoicing_paradigm_wordlist(include_paradigms=False))
    with pytest.raises(ToolInputError):
        inspect_paradigms(InspectParadigmsArgs(), ws_off, "call-off")

    # Orchestrator with include_paradigms=False must NOT register inspect_paradigms
    class _DummyProvider:
        def complete(self, *args, **kwargs):  # pragma: no cover
            raise NotImplementedError

    orch_off = FamilySessionOrchestrator(_DummyProvider(), ws_off)  # type: ignore[arg-type]
    assert "inspect_paradigms" not in {d.name for d in orch_off.registry.definitions()}

    # 2. Opt-in include_paradigms=True: registers read-only inspect_paradigms (Class C)
    reg_on = default_workspace_tool_registry(include_paradigms=True)
    assert "inspect_paradigms" in {d.name for d in reg_on.definitions()}
    assert classify_tool_interruptibility("inspect_paradigms") == InterruptibilityClass.C

    ws_on = FamilyWorkspace(_build_devoicing_paradigm_wordlist(include_paradigms=True))
    orch_on = FamilySessionOrchestrator(_DummyProvider(), ws_on)  # type: ignore[arg-type]
    assert "inspect_paradigms" in {d.name for d in orch_on.registry.definitions()}

    # MDL affix stripping + Sturtevant's Paradox neutralization polarization recover *d > t / _ #!
    ir_res = inspect_paradigms(InspectParadigmsArgs(), ws_on, "call-ir")
    assert ir_res.paradigm_count == 10
    affix_by_cell = {a.cell_id: a for a in ir_res.affixes}
    assert affix_by_cell["GEN"].affix_position == "suffix"
    assert affix_by_cell["GEN"].affix_segments == ("a",)
    assert affix_by_cell["DAT"].affix_segments == ("i",)

    assert len(ir_res.signals) >= 1
    sig = ir_res.signals[0]
    assert sig.variety_id == "A"
    assert sig.neutralized_segment == "t"
    assert sig.alternating_segment == "d"
    assert sig.proposed_underlying_segment == "d"
    assert sig.alternating_count == 5
    assert sig.non_alternating_count == 5
    assert sig.fisher_p_value < 0.05
    assert sig.log_bayes_factor > 0.0

    # Feeds directly into polarize AND diagnose_root_asymmetries!
    pol_res = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Root", correspondence=("t", "d")),
        ws_on,
        "call-pol",
    )
    assert len(pol_res.internal_reconstruction_signals) >= 1
    assert pol_res.candidates[0].candidate_segment == "d"
    assert pol_res.candidates[0].paradigm_ir_supported is True

    root_diag = diagnose_root_asymmetries(ws_on, include_paradigms=True)
    assert len(root_diag["paradigm_ir_signals"]) >= 1
    assert any(
        s.get("proposed_underlying_segment") == "d"
        for s in root_diag["paradigm_ir_signals"]
    )


def test_ambiguous_slots_provenance_badges_vowel_tier_fisher_and_reorientation_clear() -> None:
    """Verify llm_reconstructed ambiguous_slots compatibility, badges, vowel-tier Fisher, and reorientation clearing."""
    # 1. Promoted clade (llm_reconstructed) with ambiguous_slots + relic_archaism + attested isolate
    concept_ids = tuple(f"C{i:03d}" for i in range(1, 11))
    forms: list[InputForm] = []
    for i, cid in enumerate(concept_ids):
        if i < 5:
            # Back-vowel root -> vowel harmony in L1 (`k u t o` vs `k u t e` in L2)
            forms.append(
                InputForm(
                    form_id=f"Proto_West:{cid}:k1",
                    taxon_id="Proto_West",
                    concept_id=cid,
                    segments=("k", "a", "l", "u") if i == 0 else ("p", "u", "t", "o"),
                    origin="llm_reconstructed",
                    candidate_rank=1,
                    confidence=0.82,
                    ambiguous_slots={1: ("a", "o")} if i == 0 else {},
                    witness_role="primary_proto",
                    witness_support_count=4,
                )
            )
            if i == 0:
                forms.append(
                    InputForm(
                        form_id="Proto_West:C001:k3",
                        taxon_id="Proto_West",
                        concept_id="C001",
                        segments=("q", "o", "l", "u"),
                        origin="llm_reconstructed",
                        candidate_rank=3,
                        confidence=0.12,
                        witness_role="relic_archaism",
                        witness_support_count=1,
                    )
                )
            forms.append(
                InputForm(
                    form_id=f"Lang_E:{cid}:1",
                    taxon_id="Lang_E",
                    concept_id=cid,
                    segments=("k", "o", "l", "u") if i == 0 else ("p", "u", "t", "e"),
                    origin="attested",
                )
            )
        else:
            # Front-vowel root -> no harmony (`p i t e` in both!)
            forms.append(
                InputForm(
                    form_id=f"Proto_West:{cid}:k1",
                    taxon_id="Proto_West",
                    concept_id=cid,
                    segments=("p", "i", "t", "e"),
                    origin="llm_reconstructed",
                    candidate_rank=1,
                    confidence=0.9,
                    witness_role="primary_proto",
                    witness_support_count=4,
                )
            )
            forms.append(
                InputForm(
                    form_id=f"Lang_E:{cid}:1",
                    taxon_id="Lang_E",
                    concept_id=cid,
                    segments=("p", "i", "t", "e"),
                    origin="attested",
                )
            )

    wl = WordlistInput(
        dataset_id="promoted_ambig_and_harmony",
        taxa=(
            TaxonSpec(
                taxon_id="Proto_West",
                origin="llm_reconstructed",
                subsession_id="s1",
                member_leaf_ids=("W1", "W2", "W3", "W4"),
                promoted_inventory=("p", "k", "q", "t", "l", "a", "i", "o", "u", "e"),
            ),
            TaxonSpec(taxon_id="Lang_E", origin="attested"),
        ),
        concept_ids=concept_ids,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)

    dossier = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws, "call-dos")
    assert dossier.child_badges["Proto_West"] == "*Proto_West [LLM-RECON s1 | 4 lgs]"
    assert dossier.child_badges["Lang_E"] == "Lang_E [ATTESTED]"
    assert any("*A[a|o]" in line for line in dossier.ambiguous_slot_forms)
    assert any("[relic_archaism, n=1]" in line for line in dossier.relic_archaism_forms)
    # Vowel-tier Fisher association discovers back-vowel trigger skipping intervening `t`!
    vowel_hits = [a for a in dossier.prosodic_associations if a.tier == "vowel" and a.fisher_p_value < 0.05]
    assert len(vowel_hits) >= 1

    # Commit Root *k o l u on C001 -> verify_branch_derivation accepts ambiguous_slots={1: ("a", "o")} as exact match!
    h_root = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            concept_overrides={"C001": ("k", "o", "l", "u")},
        ),
        ws,
        "call-hr",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Root with *k o l u disambiguated by Lang_E.",
            node_id="Root",
            hypothesis_id=h_root.hypothesis_id,
        ),
        ws,
        "call-cr",
    )
    br_pw = verify_branch_derivation_tool(
        VerifyBranchDerivationArgs(
            parent_id="Root",
            child_id="Proto_West",
            concept_ids=("C001",),
            include_passing=True,
        ),
        ws,
        "call-vpw",
    )
    assert br_pw.exact_match_rate == 1.0
    assert br_pw.entries[0].exact_match is True
    assert br_pw.entries[0].ambiguous_slot_compatible is True

    # Verify edit_branch_rules clears `needs_reorientation` status cleanly
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Seed a vowel harmony rule on Root -> Proto_West.",
            parent_id="Root",
            child_id="Proto_West",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Back vowel harmony across intervening consonants.",
                    rule_id="VH1",
                    operation="vowel_harmony",
                    dsl="$VOWEL[-back] > [+back] / $VOWEL[+back] _ [tier=vowel]",
                    tier="vowel",
                ),
            ),
        ),
        ws,
        "call-vh1",
    )
    # Simulate reroot marking VH1 needs_reorientation, then clear via edit_branch_rules
    ws.commit_mutation(
        "simulate_reroot_flag",
        "Mark VH1 needs_reorientation to test clearing on edit_branch_rules.",
        lambda snap, _a: {
            "branch_rules": {
                **snap.branch_rules,
                "Root->Proto_West": tuple(
                    r.model_copy(update={"status": "needs_reorientation"})
                    for r in snap.branch_rules["Root->Proto_West"]
                ),
            }
        },
    )
    assert ws.current_snapshot.branch_rules["Root->Proto_West"][0].status == "needs_reorientation"
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Re-confirm VH1 direction after reroot.",
            parent_id="Root",
            child_id="Proto_West",
            action="reorder",
            new_rule_order=("VH1",),
        ),
        ws,
        "call-reorient-clear",
    )
    assert ws.current_snapshot.branch_rules["Root->Proto_West"][0].status == "active"

    # Verify InterruptibilityClass mappings for all M4 tools
    assert classify_tool_interruptibility("edit_branch_rules") is InterruptibilityClass.A2
    assert classify_tool_interruptibility("commit_node_proto_lexicon") is InterruptibilityClass.A1
    assert classify_tool_interruptibility("realign") is InterruptibilityClass.A1
    assert classify_tool_interruptibility("segment_morphemes") is InterruptibilityClass.A1
    assert classify_tool_interruptibility("verify_branch_derivation") is InterruptibilityClass.C
    assert classify_tool_interruptibility("verify_family_derivation") is InterruptibilityClass.C
    assert classify_tool_interruptibility("survey_node_dossier") is InterruptibilityClass.C
    assert classify_tool_interruptibility("test_proto_assembly") is InterruptibilityClass.C


# ============================================================================
# Gate 4 Regression Tests (B1–B7 + §5 Polish)
# ============================================================================


def _make_wordlist_workspace(
    dataset_id: str,
    *,
    taxa: list[tuple[str, str]],
    forms: list[tuple[str, str, str, tuple[str, ...]]],
) -> FamilyWorkspace:
    cids = list(dict.fromkeys(cid for _, _, cid, _ in forms))
    pad_idx = 1
    while len(cids) < 10:
        cand = f"C_PAD_{pad_idx:02d}"
        if cand not in cids:
            cids.append(cand)
        pad_idx += 1
    return FamilyWorkspace(
        WordlistInput(
            dataset_id=dataset_id,
            taxa=tuple(TaxonSpec(taxon_id=tid, origin=orig) for tid, orig in taxa),  # type: ignore[arg-type]
            concept_ids=tuple(cids),
            forms=tuple(
                InputForm(
                    form_id=fid,
                    taxon_id=tid,
                    concept_id=cid,
                    segments=segs,
                    origin="attested",
                )
                for fid, tid, cid, segs in forms
            ),
        )
    )


def test_standalone_module_imports_and_zero_pydantic_warnings() -> None:
    """Verify standalone imports of forward/aligner/prosody modules succeed with -W error (zero cycles/warnings)."""
    import subprocess
    import sys

    modules = (
        "cognate_reconstruction.forward.synthesizer",
        "cognate_reconstruction.forward.verifier",
        "cognate_reconstruction.alignment.feature_aligner",
        "cognate_reconstruction.schemas.prosody",
    )
    for mod in modules:
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-c", f"import {mod}"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Standalone import of {mod} failed:\n{proc.stderr}"


def test_checkpoint_v4_resume_and_revert_preserve_hypotheses_overlays_and_anomalies(
    tmp_path: Any,
) -> None:
    """Verify FamilyCheckpoint v4.0 save/resume and revert_workspace preserve h*/m*/a*/anomalies/beam/units-v3 IDs."""
    from cognate_reconstruction.agent.family_orchestrator import FamilySessionOrchestrator
    from cognate_reconstruction.traversal.checkpoint import (
        CHECKPOINT_SCHEMA_VERSION_V4,
        CheckpointStore,
        FamilyCheckpoint,
    )
    from cognate_reconstruction.workspace.topology import revert_workspace

    class _DummyProvider:
        provider_name = "dummy"
        model_name = "dummy-model"

        def complete(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
            raise RuntimeError("unused in persistence test")

    ws = _make_wordlist_workspace(
        "ckpt_m4_persist",
        taxa=[("A", "attested"), ("B", "attested"), ("C", "attested")],
        forms=[
            ("A:C001:1", "A", "C001", ("p", "a", "t", "a")),
            ("B:C001:1", "B", "C001", ("b", "a", "d", "a")),
            ("C:C001:1", "C", "C001", ("p", "a", "t", "a")),
            ("A:C002:1", "A", "C002", ("p", "a", "k", "a")),
            ("B:C002:1", "B", "C002", ("b", "a", "g", "a")),
            ("C:C002:1", "C", "C002", ("p", "a", "k", "a")),
            ("A:C003:1", "A", "C003", ("m", "a", "p", "a")),
            ("B:C003:1", "B", "C003", ("m", "a", "b", "a")),
            ("C:C003:1", "C", "C003", ("m", "a", "p", "a")),
            ("A:C004:1", "A", "C004", ("k", "a", "t", "a")),
            ("B:C004:1", "B", "C004", ("k", "a", "t", "e")),  # leveled irregular vowel
            ("C:C004:1", "C", "C004", ("k", "a", "t", "a")),
        ],
    )
    propose_clade(
        ProposeCladeArgs(
            rationale="Group A and B into Proto_AB for persistence testing.",
            parent_id="Root",
            proposed_node_id="Proto_AB",
            children=("A", "B"),
        ),
        ws,
        "call-clade",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Voicing of stops in B from Proto_AB.",
            parent_id="Proto_AB",
            child_id="B",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Voicing of voiceless stops p>b in B.",
                    rule_id="B1",
                    dsl="p > b / _",
                ),
                OrderedSoundRuleSpec(
                    rationale="Voicing of t>d in B.",
                    rule_id="B2",
                    dsl="t > d / _",
                ),
                OrderedSoundRuleSpec(
                    rationale="Voicing of k>g in B.",
                    rule_id="B3",
                    dsl="k > g / _",
                ),
            ),
        ),
        ws,
        "call-rules",
    )

    # Apply m1 (segmentation overlay), a1 (alignment overlay), h1 (assembly), and commit with anomaly!
    seg_res = workspace_segment_morphemes(
        WorkspaceSegmentMorphemesArgs(
            rationale="Segment prefix ma- on A:C003:1 and B:C003:1.",
            node_id="Proto_AB",
            segmentations=(
                WorkspaceMorphemeSegmentationSpec(form_id="A:C003:1", segments=("m", "a", "-", "p", "a")),
                WorkspaceMorphemeSegmentationSpec(form_id="B:C003:1", segments=("m", "a", "-", "b", "a")),
            ),
        ),
        ws,
        "call-seg-m1",
    )
    assert seg_res.segmentation_overlay_id == "m1"

    real_res = workspace_realign(
        WorkspaceRealignArgs(
            rationale="Explicitly align C001 columns for Proto_AB overlay a1.",
            node_id="Proto_AB",
            overrides=(
                WorkspaceAlignmentOverrideSpec(
                    concept_id="C001",
                    rows=(("p", "a", "t", "a"), ("b", "a", "d", "a")),
                ),
            ),
        ),
        ws,
        "call-real-a1",
    )
    assert real_res.alignment_overlay_id == "a1"

    pre_sum = workspace_summarize_correspondences(
        WorkspaceSummarizeCorrespondencesArgs(node_id="Proto_AB"), ws, "call-sum-pre"
    )
    pre_pat_map = {s.segments: s.set_id for s in pre_sum.sets}

    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_AB",
            shared_claims=(
                WorkspaceSharedClaimSpec(pattern_id=pre_pat_map[("p", "b")], proto_segment="p", confidence=0.95),
                WorkspaceSharedClaimSpec(pattern_id=pre_pat_map[("t", "d")], proto_segment="t", confidence=0.95),
                WorkspaceSharedClaimSpec(pattern_id=pre_pat_map[("k", "g")], proto_segment="k", confidence=0.95),
            ),
            residue_witness_child_id="A",
        ),
        ws,
        "call-asm-h1",
    )
    assert asm.hypothesis_id == "h1"

    leveling_anomaly = AnomalyReport(
        form_id="B:C004:1",
        concept_id="C004",
        anomaly_type=AnomalyType.MORPHOLOGICAL_LEVELING,
        explanation="Leveled irregular final vowel -e in B:C004:1.",
    )
    commit_res = commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Proto_AB h1 with executable MORPHOLOGICAL_LEVELING mask on B:C004:1.",
            node_id="Proto_AB",
            hypothesis_id="h1",
            anomalies=(leveling_anomaly,),
        ),
        ws,
        "call-commit-h1",
    )
    committed_rev = commit_res.rev

    # Save v4.0 FamilyCheckpoint to disk and reload in a brand-new orchestrator!
    orch = FamilySessionOrchestrator(_DummyProvider(), ws)
    session_ckpt = orch.export_workspace_checkpoint_state()
    ckpt_path = tmp_path / "family_v4.json"
    store = CheckpointStore(ckpt_path)
    store.save(
        FamilyCheckpoint(
            schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
            run_id="run-m4-b1",
            input_sha256="a" * 64,
            configuration_sha256="b" * 64,
            normalized_tree_sha256="c" * 64,
            workspace_session=session_ckpt,
        )
    )
    loaded = store.load()
    assert loaded is not None and loaded.workspace_session is not None
    resumed_orch = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        _DummyProvider(), loaded.workspace_session
    )
    rws = resumed_orch.workspace

    # 1. Stored h1 survives resume: incremental patch & commit work cleanly!
    asm2 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_AB",
            base_hypothesis_id="h1",
        ),
        rws,
        "call-asm-post-resume",
    )
    assert asm2.hypothesis_id == "h2"
    recommit = commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Confirm h1 remains directly committable post-resume on unchanged evidence.",
            node_id="Proto_AB",
            hypothesis_id="h1",
            anomalies=(leveling_anomaly,),
        ),
        rws,
        "call-commit-post-resume",
    )
    assert recommit.hypothesis_id == "h1"

    # 2. m1, a1, beam candidates, and MORPHOLOGICAL_LEVELING anomaly all survive resume!
    assert "m1" in rws.current_snapshot.segmentation_overlays
    assert "A:C003:1" in rws.current_snapshot.segmentation_overlays["m1"]
    assert "a1" in rws.current_snapshot.alignment_overlays
    assert len(rws.current_snapshot.alignment_overlays["a1"]) == 1
    assert rws.current_snapshot.node_proto_lexicons["Proto_AB"].anomalies == (leveling_anomaly,)
    assert "C001" in rws.current_snapshot.node_proto_lexicons["Proto_AB"].beam_candidates_by_concept

    ver_post = verify_branch_derivation_tool(
        VerifyBranchDerivationArgs(parent_id="Proto_AB", child_id="B"),
        rws,
        "call-ver-post",
    )
    assert ver_post.masked_leveling_count == 1
    assert ver_post.evaluated_concept_count == 3  # C004 masked out of denominator

    post_sum = workspace_summarize_correspondences(
        WorkspaceSummarizeCorrespondencesArgs(node_id="Proto_AB"), rws, "call-sum-post"
    )
    post_pat_map = {s.segments: s.set_id for s in post_sum.sets}
    assert post_pat_map == pre_pat_map

    # 3. Extending a1 and m1 post-resume preserves prior overlay entries!
    real2 = workspace_realign(
        WorkspaceRealignArgs(
            rationale="Add alignment override on C002 chaining from persisted a1.",
            node_id="Proto_AB",
            overrides=(
                WorkspaceAlignmentOverrideSpec(
                    concept_id="C002",
                    rows=(("p", "a", "k", "a"), ("b", "a", "g", "a")),
                ),
            ),
            base_alignment_overlay_id="a1",
        ),
        rws,
        "call-real-a2",
    )
    assert real2.alignment_overlay_id == "a2"
    assert len(rws.current_snapshot.alignment_overlays["a2"]) == 2

    seg2 = workspace_segment_morphemes(
        WorkspaceSegmentMorphemesArgs(
            rationale="Add segmentation edit on A:C002:1 chaining from persisted m1.",
            node_id="Proto_AB",
            segmentations=(
                WorkspaceMorphemeSegmentationSpec(form_id="A:C002:1", segments=("p", "a", "-", "k", "a")),
            ),
            base_overlay_id="m1",
        ),
        rws,
        "call-seg-m2",
    )
    assert seg2.segmentation_overlay_id == "m2"
    assert "A:C003:1" in rws.current_snapshot.segmentation_overlays["m2"]
    assert "A:C002:1" in rws.current_snapshot.segmentation_overlays["m2"]

    # 4. revert_workspace rolls back m2 and restores exact m1/a1/anomalies/beam state!
    revert_workspace(
        rws,
        rationale="Roll back experimental m2 edit to committed_rev with m1/a1/anomalies intact.",
        to_rev=committed_rev,
    )
    assert rws.current_snapshot.active_segmentation_overlay_id == "m1"
    assert "m2" not in rws.current_snapshot.segmentation_overlays
    assert "A:C003:1" in rws.current_snapshot.segmentation_overlays["m1"]
    assert rws.current_snapshot.active_alignment_overlay_id == "a1"
    assert rws.current_snapshot.node_proto_lexicons["Proto_AB"].anomalies == (leveling_anomaly,)


def test_multipass_parent_rebind_prevents_pattern_swap_and_enforces_hypothesis_stale() -> None:
    """Verify child clade revision preserves parent P* IDs, blocks stale parent h* commit, and rebinds segment_morphemes."""
    ws = _make_wordlist_workspace(
        "b2_parent_rebind",
        taxa=[("A", "attested"), ("B", "attested"), ("C", "attested")],
        forms=[
            # C001 & C002: Proto_West *k vs C χ
            ("A:C001:1", "A", "C001", ("k", "a", "t", "a")),
            ("B:C001:1", "B", "C001", ("k", "a", "t", "a")),
            ("C:C001:1", "C", "C001", ("χ", "a", "t", "a")),
            ("A:C002:1", "A", "C002", ("k", "u", "m", "a")),
            ("B:C002:1", "B", "C002", ("k", "u", "m", "a")),
            ("C:C002:1", "C", "C002", ("χ", "u", "m", "a")),
            # C003 & C004: Proto_West *f vs C p
            ("A:C003:1", "A", "C003", ("f", "a", "n", "a")),
            ("B:C003:1", "B", "C003", ("f", "a", "n", "a")),
            ("C:C003:1", "C", "C003", ("p", "a", "n", "a")),
            ("A:C004:1", "A", "C004", ("f", "i", "l", "a")),
            ("B:C004:1", "B", "C004", ("f", "i", "l", "a")),
            ("C:C004:1", "C", "C004", ("p", "i", "l", "a")),
            # C005: initially reconstructed as Proto_West *f a l a (giving ('f','p') count=3 vs ('k','χ') count=2),
            # then revised in-place to *k a l a (flipping frequency counts to ('k','χ')=3 vs ('f','p')=2!).
            ("A:C005:1", "A", "C005", ("f", "a", "l", "a")),
            ("B:C005:1", "B", "C005", ("k", "a", "l", "a")),
            ("C:C005:1", "C", "C005", ("χ", "a", "l", "a")),
        ],
    )
    propose_clade(
        ProposeCladeArgs(
            rationale="Group A and B into Proto_West.",
            parent_id="Root",
            proposed_node_id="Proto_West",
            children=("A", "B"),
        ),
        ws,
        "call-pw",
    )
    # Draft 1 of Proto_West picks *f for C005 (giving ('f','p') support 3 > ('k','χ') support 2 at Root!)
    hw1 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_West",
            concept_overrides={"C005": ("f", "a", "l", "a")},
            residue_witness_child_id="A",
        ),
        ws,
        "call-hw1",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit initial Proto_West draft with C005 = *fala.",
            node_id="Proto_West",
            hypothesis_id=hw1.hypothesis_id,
        ),
        ws,
        "call-commit-hw1",
    )

    # Draft Root against Proto_West Draft 1: record exact P* IDs for ('f','p') and ('k','χ').
    root_sum1 = workspace_summarize_correspondences(
        WorkspaceSummarizeCorrespondencesArgs(node_id="Root"), ws, "call-rsum1"
    )
    id_by_ref1 = {s.segments: s.set_id for s in root_sum1.sets}
    pid_fp_before = id_by_ref1[("f", "p")]
    pid_kx_before = id_by_ref1[("k", "χ")]
    assert pid_fp_before != pid_kx_before

    hr1 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            shared_claims=(
                WorkspaceSharedClaimSpec(pattern_id=pid_fp_before, proto_segment="p", confidence=0.95),
                WorkspaceSharedClaimSpec(pattern_id=pid_kx_before, proto_segment="q", confidence=0.95),
            ),
            residue_witness_child_id="C",
        ),
        ws,
        "call-hr1",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Root Draft 1 with *p for ('f','p') and *q for ('k','χ').",
            node_id="Root",
            hypothesis_id=hr1.hypothesis_id,
        ),
        ws,
        "call-commit-hr1",
    )
    assert ws.current_snapshot.node_proto_lexicons["Root"].proto_forms_by_concept["C001"] == ("q", "a", "t", "a")
    assert ws.current_snapshot.node_proto_lexicons["Root"].proto_forms_by_concept["C003"] == ("p", "a", "n", "a")

    # Revise Proto_West IN-PLACE on C005 (*fala -> *kala), which flips frequency order at Root!
    hw2 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_West",
            base_hypothesis_id=hw1.hypothesis_id,
            concept_overrides={"C005": ("k", "a", "l", "a")},
        ),
        ws,
        "call-hw2",
    )
    rev_commit = commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Revise Proto_West C005 to *kala after observing outgroup C χala.",
            node_id="Proto_West",
            hypothesis_id=hw2.hypothesis_id,
        ),
        ws,
        "call-commit-hw2",
    )
    assert rev_commit.parent_marked_needs_revision == "Root"

    # 1. Root's P* IDs MUST stay pinned (NO P3 <-> P4 swap despite frequency reversal!).
    root_sum2 = workspace_summarize_correspondences(
        WorkspaceSummarizeCorrespondencesArgs(node_id="Root"), ws, "call-rsum2"
    )
    id_by_ref2 = {s.segments: s.set_id for s in root_sum2.sets}
    assert id_by_ref2[("f", "p")] == pid_fp_before
    assert id_by_ref2[("k", "χ")] == pid_kx_before

    # 2. Directly re-committing stale hr1 on Root MUST raise ToolInputError(code="hypothesis-stale")!
    with pytest.raises(ToolInputError) as exc_stale:
        commit_node_proto_lexicon(
            CommitNodeProtoLexiconArgs(
                rationale="Attempt to re-commit stale pre-revision Root hypothesis hr1.",
                node_id="Root",
                hypothesis_id=hr1.hypothesis_id,
            ),
            ws,
            "call-stale-hr1",
        )
    assert exc_stale.value.code == "hypothesis-stale"

    # 3. Patching Root from base_hypothesis_id=hr1 preserves C001=*qata & C003=*pana without flipping!
    hr2 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            base_hypothesis_id=hr1.hypothesis_id,
        ),
        ws,
        "call-hr2",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit updated Root hypothesis hr2 after Proto_West C005 revision.",
            node_id="Root",
            hypothesis_id=hr2.hypothesis_id,
        ),
        ws,
        "call-commit-hr2",
    )
    root_protos = ws.current_snapshot.node_proto_lexicons["Root"].proto_forms_by_concept
    assert root_protos["C001"] == ("q", "a", "t", "a")
    assert root_protos["C003"] == ("p", "a", "n", "a")
    assert root_protos["C005"] == ("q", "a", "l", "a")

    # 4. segment_morphemes re-binds stored Proto_West hypotheses (advancing evidence_revision cleanly)!
    old_hw2_rev = ws._node_hypotheses[hw2.hypothesis_id]["evidence_revision"]
    workspace_segment_morphemes(
        WorkspaceSegmentMorphemesArgs(
            rationale="Mark stem boundary on A:C001:1 and B:C001:1.",
            node_id="Proto_West",
            segmentations=(
                WorkspaceMorphemeSegmentationSpec(form_id="A:C001:1", segments=("k", "a", "-", "t", "a")),
                WorkspaceMorphemeSegmentationSpec(form_id="B:C001:1", segments=("k", "a", "-", "t", "a")),
            ),
        ),
        ws,
        "call-seg-rebind",
    )
    new_hw2_rev = ws._node_hypotheses[hw2.hypothesis_id]["evidence_revision"]
    assert new_hw2_rev != old_hw2_rev
    # Stored hw2 remains directly committable post-segment_morphemes because it was rebound!
    recommit_pw = commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit rebound hw2 immediately after localized segment_morphemes.",
            node_id="Proto_West",
            hypothesis_id=hw2.hypothesis_id,
        ),
        ws,
        "call-commit-rebound-hw2",
    )
    assert recommit_pw.status == "committed"


def test_default_operation_dsl_inference_and_epenthesis_boundary_semantics() -> None:
    """Verify B3 (omitted operation infers structural ops & keeps guards) and B4 (- and @coda epenthesis)."""
    ws = _make_wordlist_workspace(
        "b3_b4_engine",
        taxa=[("A", "attested"), ("B", "attested")],
        forms=[
            ("A:C001:1", "A", "C001", ("p", "ə", "t", "a")),
            ("B:C001:1", "B", "C001", ("p", "t", "a")),
            ("A:C002:1", "A", "C002", ("m", "a", "⁴")),
            ("B:C002:1", "B", "C002", ("m", "a", "k")),
            ("A:C003:1", "A", "C003", ("p", "a", "L")),
            ("B:C003:1", "B", "C003", ("b", "a")),
        ],
    )
    ws.commit_mutation(
        "seed_root",
        "Seed Root proto-forms for B3 default-op verification.",
        lambda snap, _a: {
            "node_proto_lexicons": {
                "Root": NodeProtoLexiconState(
                    node_id="Root",
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept={
                        "C001": ("p", "t", "a"),
                        "C002": ("m", "a", "k"),
                        "C003": ("b", "a"),
                    },
                    reconstructed_concept_count=3,
                    total_target_concepts=3,
                    unaccounted_column_rate=0.0,
                    status="draft",
                )
            }
        },
    )

    # B3a: Contextless epenthesis MUST still fail validation even when `operation` is omitted!
    with pytest.raises(ToolInputError) as exc_ep:
        edit_branch_rules(
            EditBranchRulesArgs(
                rationale="Attempt invalid contextless epenthesis omitting operation field.",
                parent_id="Root",
                child_id="A",
                action="batch_set",
                rules=(
                    OrderedSoundRuleSpec(
                        rationale="Missing context on zero-target epenthesis rule.",
                        rule_id="BAD1",
                        dsl="Ø > ə / _",
                    ),
                ),
            ),
            ws,
            "call-bad-ep",
        )
    assert exc_ep.value.code == "dsl-parse-error"

    # B3b: Omitting `operation` on EPENTHESIS, TONOGENESIS_CODA, and REGISTROGENESIS_ONSET
    # automatically resolves their true operations and executes end-to-end!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add epenthesis, tonogenesis, and registrogenesis rules omitting operation.",
            parent_id="Root",
            child_id="A",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Insert schwa between adjacent stops.",
                    rule_id="E1",
                    dsl="Ø > ə / $STOP _ $STOP",
                ),
                OrderedSoundRuleSpec(
                    rationale="Checked stop coda yields high tone ⁴.",
                    rule_id="T1",
                    dsl="@coda:{p, t, k} > Ø & TONE:=⁴",
                ),
                OrderedSoundRuleSpec(
                    rationale="Voiced obstruent onset devoicing yields low register L.",
                    rule_id="R1",
                    dsl="@onset:$VOICED_OBSTRUENT > [-voice] & REGISTER:=L",
                ),
            ),
        ),
        ws,
        "call-b3-ops",
    )
    stored_rules = ws.current_snapshot.branch_rules["Root->A"]
    assert [r.operation for r in stored_rules] == [
        "epenthesis",
        "tonogenesis_coda",
        "registrogenesis_onset",
    ]
    ver = verify_branch_derivation_tool(
        VerifyBranchDerivationArgs(parent_id="Root", child_id="A", include_passing=True),
        ws,
        "call-ver-b3",
    )
    assert ver.exact_match_rate == 1.0
    assert ver.exact_match_count == 3

    # B4: EPENTHESIS across transparent `-` affix boundary & side-aware `@coda` anchor!
    engine = ForwardRuleEngine()
    r_ep_cluster = engine.parse("Ø > ə / $STOP _ $STOP", rule_id="EP1")
    step_dash = engine.apply_rule(r_ep_cluster, ("a", "p", "-", "t", "a"))
    assert step_dash.output_segments == ("a", "p", "ə", "-", "t", "a")
    assert step_dash.output_segments.count("ə") == 1

    r_ep_before_coda = engine.parse("Ø > ə / _ @coda", rule_id="EP2")
    step_before_coda = engine.apply_rule(r_ep_before_coda, ("p", "a", "t"))
    assert step_before_coda.output_segments == ("p", "a", "ə", "t")
    assert step_before_coda.output_segments.count("ə") == 1

    r_ep_after_coda = engine.parse("Ø > ə / @coda _", rule_id="EP3")
    step_after_coda = engine.apply_rule(r_ep_after_coda, ("p", "a", "t"))
    assert step_after_coda.output_segments == ("p", "a", "t", "ə")
    assert step_after_coda.output_segments.count("ə") == 1


def test_nonadjacent_vacuous_and_disjoint_swap_suppression_and_leveling_denominator() -> None:
    """Verify B5 suppresses false non-adjacent vacuous/disjoint swaps and Polish #1 excludes leveling from denominator."""
    ws = _build_4lang_counterbleeding_workspace()

    # Cascade [A2 (bleeds A1), A1, V1 (vacuous z>ʒ), S1 (non-vacuous disjoint f>v / # _)]
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Author [A2, A1, V1(vacuous), S1(disjoint non-vacuous)] to test causal swap attribution.",
            parent_id="Proto_West",
            child_id="A",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Word-final apocope.", rule_id="A2", dsl="V > Ø / _ #"),
                OrderedSoundRuleSpec(rationale="Intervocalic voicing.", rule_id="A1", dsl="θ > ð / V _ V"),
                OrderedSoundRuleSpec(rationale="Vacuous rule with 0 hits.", rule_id="V1", dsl="z > ʒ / _"),
                OrderedSoundRuleSpec(rationale="Disjoint word-initial labial voicing f > v.", rule_id="S1", dsl="f > v / # _"),
            ),
        ),
        ws,
        "call-b5-rules",
    )
    report = verify_branch_derivation_tool(
        VerifyBranchDerivationArgs(parent_id="Proto_West", child_id="A"),
        ws,
        "call-b5-ver",
    )
    stats_by_id = {st.rule_id: st for st in report.rule_stats}
    assert stats_by_id["V1"].application_count == 0
    assert stats_by_id["S1"].application_count >= 1
    reported_pairs = [d.current_order for d in report.ordering_diagnostics]
    assert reported_pairs == [("A2", "A1")]
    assert "A1 counterbleeds A2." in report.ordering_diagnostics[0].summary
    assert "counterbleedings" not in report.ordering_diagnostics[0].summary

    # Polish #1 strict denominator test: 7 concepts total, 1 MORPHOLOGICAL_LEVELING masked, 0/6 unmasked match -> 0.0 (not 1/7)!
    ws_den = _make_wordlist_workspace(
        "leveling_denom",
        taxa=[("A", "attested"), ("B", "attested")],
        forms=[
            *(
                (f"A:C00{i}:1", "A", f"C00{i}", ("b", "a", "t"))
                for i in range(1, 8)
            ),
            *(
                (f"B:C00{i}:1", "B", f"C00{i}", ("p", "a", "t"))
                for i in range(1, 8)
            ),
        ],
    )
    ws_den.commit_mutation(
        "seed_root_denom",
        "Seed Root with 7 unshifted *pat forms and 1 MORPHOLOGICAL_LEVELING mask on A:C007:1.",
        lambda snap, _a: {
            "node_proto_lexicons": {
                "Root": NodeProtoLexiconState(
                    node_id="Root",
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept={f"C00{i}": ("p", "a", "t") for i in range(1, 8)},
                    anomalies=(
                        AnomalyReport(
                            form_id="A:C007:1",
                            concept_id="C007",
                            anomaly_type=AnomalyType.MORPHOLOGICAL_LEVELING,
                            explanation="Analogically leveled stem.",
                        ),
                    ),
                    reconstructed_concept_count=7,
                    total_target_concepts=7,
                    unaccounted_column_rate=0.0,
                    status="draft",
                )
            }
        },
    )
    den_res = verify_branch_derivation_tool(
        VerifyBranchDerivationArgs(parent_id="Root", child_id="A"),
        ws_den,
        "call-ver-denom",
    )
    assert den_res.masked_leveling_count == 1
    assert den_res.evaluated_concept_count == 6
    assert den_res.exact_match_count == 0
    assert den_res.residual_count == 6
    assert den_res.exact_match_rate == 0.0


def test_polarize_and_dossier_use_homologous_aligned_outgroup_columns() -> None:
    """Verify B6: outgroup polarization counts ONLY homologous aligned columns (onset 'p' never hijacks medial t/d)."""
    ws = _make_wordlist_workspace(
        "b6_outgroup_col",
        taxa=[("A", "attested"), ("B", "attested"), ("C", "attested")],
        forms=[
            ("A:C001:1", "A", "C001", ("p", "a", "t", "a")),
            ("B:C001:1", "B", "C001", ("p", "a", "d", "a")),
            ("C:C001:1", "C", "C001", ("p", "a", "θ", "a")),
            ("A:C002:1", "A", "C002", ("p", "i", "t", "i")),
            ("B:C002:1", "B", "C002", ("p", "i", "d", "i")),
            ("C:C002:1", "C", "C002", ("p", "i", "θ", "i")),
            ("A:C003:1", "A", "C003", ("p", "u", "t", "a")),
            ("B:C003:1", "B", "C003", ("p", "u", "d", "a")),
            ("C:C003:1", "C", "C003", ("p", "u", "θ", "a")),
            ("A:C004:1", "A", "C004", ("p", "o", "t", "e")),
            ("B:C004:1", "B", "C004", ("p", "o", "d", "e")),
            ("C:C004:1", "C", "C004", ("p", "o", "θ", "e")),
        ],
    )
    propose_clade(
        ProposeCladeArgs(
            rationale="Group A and B into Proto_AB with C as outgroup.",
            parent_id="Root",
            proposed_node_id="Proto_AB",
            children=("A", "B"),
        ),
        ws,
        "call-clade-ab",
    )

    pol = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_AB", correspondence=("t", "d")),
        ws,
        "call-pol-td",
    )
    by_seg = {c.candidate_segment: c for c in pol.candidates}
    assert "θ" in by_seg
    assert by_seg["θ"].outgroup_attestation_count == 4
    assert ("p" not in by_seg) or (by_seg["p"].outgroup_attestation_count == 0)
    assert pol.candidates[0].candidate_segment != "p"
    assert pol.candidates[0].candidate_segment == "θ"

    dossier = survey_node_dossier(
        SurveyNodeDossierArgs(node_id="Proto_AB"),
        ws,
        "call-dos-ab",
    )
    td_pat = next(p for p in dossier.disagreeing_patterns if p.reflexes == ("t", "d"))
    assert td_pat.outgroup_hint is not None
    assert "'θ'" in td_pat.outgroup_hint
    assert "'p'" not in td_pat.outgroup_hint


def test_polish_naturalness_chao_inline_tone_fisher_and_relic_alignments() -> None:
    """Verify §5 polish: front-vowel palatalization, bare @coda specificity, Chao tones, inline-tone Fisher, relic alignments."""
    from cognate_reconstruction.phonology.features import (
        _HIGH_TONE_MARKERS,
        parse_bipa_segment,
    )
    from cognate_reconstruction.phonology.naturalness import extract_naturalness_features

    # 1. Palatalization bonus strictly requires front vowel (back 'u' gets 0.0!) & bare @coda == 2.6
    assert extract_naturalness_features("k", "tʃ", right="u")["palatalization_before_front_high"] == 0.0
    assert extract_naturalness_features("k", "tʃ", right="i")["palatalization_before_front_high"] == 1.0
    assert rule_specificity_weight(dsl="d > t / @coda") == 2.6

    # 2. Chao ASCII tone classification & '¹' removed from _HIGH_TONE_MARKERS
    assert "¹" not in _HIGH_TONE_MARKERS
    p55 = parse_bipa_segment("55")
    assert p55.is_tone_only and p55.features["high_tone"] == "+" and p55.register == "H"
    p31 = parse_bipa_segment("31")
    assert p31.is_tone_only and p31.features["high_tone"] == "-" and p31.register == "L"
    assert is_tone_token("T5") is True

    # 3. Inline tone-bearing vowel column screening in prosodic_context_association_pairs
    inline_data = [
        ("C001", ("p", "a⁴", "k"), ("p", "a⁴", "ʔ")),
        ("C002", ("t", "a⁴", "p"), ("t", "a⁴", "ʔ")),
        ("C003", ("k", "a⁴", "t"), ("k", "a⁴", "ʔ")),
        ("C004", ("m", "a⁴", "k"), ("m", "a⁴", "ʔ")),
        ("C005", ("n", "a⁴", "p"), ("n", "a⁴", "ʔ")),
        ("C006", ("l", "a¹"), ("l", "a²")),
        ("C007", ("m", "a¹"), ("m", "a²")),
        ("C008", ("n", "a¹"), ("n", "a²")),
        ("C009", ("p", "a¹"), ("p", "a²")),
        ("C010", ("t", "a¹"), ("t", "a²")),
    ]

    def _mk_inline_lex(vid: str, col: int) -> LanguageLexicon:
        return LanguageLexicon(
            variety_id=vid,
            name=vid,
            forms=tuple(
                LexicalForm(
                    form_id=f"{vid}:{cid}:1",
                    variety_id=vid,
                    concept_id=cid,
                    segments=segs,
                    cognate_set_id=cid,
                    provenance=FormProvenance(dataset_id="inline_tone", source_form_id=f"{vid}:{cid}"),
                )
                for cid, s1, s2 in inline_data
                for segs in ((s1,) if col == 1 else (s2,))
            ),
        )

    aln_map, _ = evidence_map(
        (_mk_inline_lex("L1", 1), _mk_inline_lex("L2", 2)),
        SyllableTierAligner(),
        evidence_contract_version=UNITS_V3_CONTRACT_VERSION,
    )
    assocs = prosodic_context_association_pairs(aln_map, columns=("L1", "L2"), min_support=2)
    prosodic_hits = [a for a in assocs if a.tier == "prosodic" and a.fisher_p_value < 0.05]
    assert prosodic_hits
    assert any("checked_stop_coda" in a.condition or "@coda:$STOP" in a.condition for a in prosodic_hits)

    # 4. workspace_get_alignments surfaces relic_archaism rows on llm_reconstructed children
    w_relic = WordlistInput(
        dataset_id="relic_aln_test",
        taxa=(
            TaxonSpec(
                taxon_id="Proto_Sub",
                origin="llm_reconstructed",
                subsession_id="s2",
                member_leaf_ids=("L1", "L2", "L3", "L4"),
            ),
            TaxonSpec(taxon_id="Leaf_X", origin="attested"),
        ),
        concept_ids=tuple(f"C{i:03d}" for i in range(1, 11)),
        forms=(
            InputForm(
                form_id="Proto_Sub:C001:p1",
                taxon_id="Proto_Sub",
                concept_id="C001",
                segments=("p", "a", "t", "a"),
                origin="llm_reconstructed",
                witness_role="primary_proto",
                candidate_rank=1,
                confidence=0.9,
                witness_support_count=4,
            ),
            InputForm(
                form_id="Proto_Sub:C001:r1",
                taxon_id="Proto_Sub",
                concept_id="C001",
                segments=("p", "a", "t", "a", "k"),
                origin="llm_reconstructed",
                witness_role="relic_archaism",
                candidate_rank=2,
                confidence=0.2,
                witness_support_count=1,
            ),
            InputForm(
                form_id="Leaf_X:C001:1",
                taxon_id="Leaf_X",
                concept_id="C001",
                segments=("p", "a", "t", "a"),
                origin="attested",
            ),
        ),
    )
    ws_relic = FamilyWorkspace(w_relic)
    aln_res = workspace_get_alignments(
        WorkspaceGetAlignmentsArgs(node_id="Root", concept_ids=("C001",)),
        ws_relic,
        "call-relic-aln",
    )
    assert len(aln_res.alignments) == 1
    relic_rows = [r for r in aln_res.alignments[0].rows if r.form_id == "Proto_Sub:C001:r1"]
    assert len(relic_rows) == 1
    assert "[relic_archaism]" in relic_rows[0].badge
    assert relic_rows[0].rendered_with_slots is not None
    assert "relic_archaism" in relic_rows[0].rendered_with_slots
