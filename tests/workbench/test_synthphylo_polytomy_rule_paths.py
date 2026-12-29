"""Unit tests for multi-edge submission rule-path composition across over-resolved polytomies."""

from __future__ import annotations

import pytest

from cognate_reconstruction.evaluation.synthphylo_eval import (
    InferredBorrowing,
    SynthPhyloRunSubmission,
    evaluate_synthphylo_reconstruction,
)
from cognate_reconstruction.evaluation.synthphylo_rules import (
    InferredBranchRule,
    RuleFormChange,
    evaluate_branch_rules_axis,
)
from cognate_reconstruction.ingestion.synthphylo import (
    SynthPhyloBranchRule,
    SynthPhyloBranchRulesFile,
    SynthPhyloCldfTruth,
    SynthPhyloDerivationTracesFile,
    SynthPhyloEventsFile,
    SynthPhyloFormLoanTruthRow,
    SynthPhyloMorphemeSlice,
    SynthPhyloProtoForm,
    SynthPhyloProtoLexicons,
    SynthPhyloSimulationEvent,
    SynthPhyloTruthBundle,
)


def _make_proto_form(
    node_id: str,
    concept_id: str,
    tokens: tuple[str, ...],
) -> SynthPhyloProtoForm:
    return SynthPhyloProtoForm(
        form_id=f"PF_{node_id}_{concept_id}",
        node_id=node_id,
        concept_id=concept_id,
        tokens=tokens,
        morpheme_slices=(
            SynthPhyloMorphemeSlice(
                morph_id=f"M_{node_id}_{concept_id}",
                etymon_id=f"ET_{concept_id}",
                start_index=1,
                end_index=len(tokens),
                tokens=tokens,
            ),
        ),
        etymon_id=f"ET_{concept_id}",
    )


def _build_5lang_polytomy_truth(
    *,
    extra_rules: tuple[SynthPhyloBranchRule, ...] = (),
    replace_rules: tuple[SynthPhyloBranchRule, ...] | None = None,
    events: tuple[SynthPhyloSimulationEvent, ...] = (),
    forms_loans: tuple[SynthPhyloFormLoanTruthRow, ...] = (),
) -> SynthPhyloTruthBundle:
    """Build a 5-language truth bundle with a 3-way polytomy at N01 and blind leaf permutation.

    True tree: ``((tL01,tL02,tL03)N01,(tL04,tL05)N02)N00;``
    Blind map: ``L01->tL03, L02->tL05, L03->tL02, L04->tL04, L05->tL01``
    """
    family_id = "POLY_5LANG_TEST"
    newick = "((tL01,tL02,tL03)N01,(tL04,tL05)N02)N00;"
    blind_leaf_id_map = {
        "L01": "tL03",
        "L02": "tL05",
        "L03": "tL02",
        "L04": "tL04",
        "L05": "tL01",
    }

    base_forms = {
        "C1": ("p", "a", "d", "a"),
        "C2": ("d", "a", "t", "a"),
        "C3": ("a", "p", "a", "k"),
        "C4": ("o", "p", "a", "tʃ"),
        "C5": ("d", "o", "k", "a"),
        "C6": ("a", "t", "a", "k"),
        "C7": ("e", "t", "o", "n"),
        "C8": ("m", "o", "l", "i"),
    }
    proto_forms = tuple(
        _make_proto_form(nid, cid, toks)
        for nid in ("N00", "N01", "N02")
        for cid, toks in base_forms.items()
    )

    default_rules = (
        # N00 -> N01
        SynthPhyloBranchRule(
            rule_id="R_N01_0",
            branch_id="N00->N01",
            step_order=0,
            time_from_root_ky=0.5,
            rule_family="aspiration",
            dsl_projection="k > kʰ / # _",
            target_symbols=("k",),
            explicit_mapping={"k": "kʰ"},
            syllable_position="word_initial",
        ),
        # N01 -> tL01 (blind L05)
        SynthPhyloBranchRule(
            rule_id="R_L01_0",
            branch_id="N01->tL01",
            step_order=0,
            time_from_root_ky=2.0,
            rule_family="spirantization",
            dsl_projection="p > f",
            target_symbols=("p",),
            explicit_mapping={"p": "f"},
        ),
        # N01 -> tL02 (blind L03)
        SynthPhyloBranchRule(
            rule_id="R_L02_0",
            branch_id="N01->tL02",
            step_order=0,
            time_from_root_ky=2.1,
            rule_family="voicing",
            dsl_projection="p > b / $VOWEL _ $VOWEL",
            target_symbols=("p",),
            explicit_mapping={"p": "b"},
            syllable_position="intervocalic",
        ),
        SynthPhyloBranchRule(
            rule_id="R_L02_1",
            branch_id="N01->tL02",
            step_order=1,
            time_from_root_ky=2.5,
            rule_family="spirantization",
            dsl_projection="k > x / _ #",
            target_symbols=("k",),
            explicit_mapping={"k": "x"},
            syllable_position="word_final",
        ),
        # N01 -> tL03 (blind L01): interacting counterfeeding/feeding pair (d > n then t > d / V_V then d > ð)
        SynthPhyloBranchRule(
            rule_id="R_L03_0",
            branch_id="N01->tL03",
            step_order=0,
            time_from_root_ky=2.0,
            rule_family="nasalization",
            dsl_projection="d > n",
            target_symbols=("d",),
            explicit_mapping={"d": "n"},
        ),
        SynthPhyloBranchRule(
            rule_id="R_L03_1",
            branch_id="N01->tL03",
            step_order=1,
            time_from_root_ky=2.4,
            rule_family="voicing",
            dsl_projection="t > d / $VOWEL _ $VOWEL",
            target_symbols=("t",),
            explicit_mapping={"t": "d"},
            syllable_position="intervocalic",
        ),
        SynthPhyloBranchRule(
            rule_id="R_L03_2",
            branch_id="N01->tL03",
            step_order=2,
            time_from_root_ky=2.8,
            rule_family="lenition",
            dsl_projection="d > ð / _ a",
            target_symbols=("d",),
            explicit_mapping={"d": "ð"},
        ),
        # N00 -> N02
        SynthPhyloBranchRule(
            rule_id="R_N02_0",
            branch_id="N00->N02",
            step_order=0,
            time_from_root_ky=0.8,
            rule_family="deaffrication",
            dsl_projection="tʃ > ts",
            target_symbols=("tʃ",),
            explicit_mapping={"tʃ": "ts"},
        ),
    )

    rules = replace_rules if replace_rules is not None else (*default_rules, *extra_rules)

    return SynthPhyloTruthBundle(
        bundle_root="/tmp/poly_5lang_test",
        truth_dir="/tmp/poly_5lang_test/truth",
        family_id=family_id,
        tree_newick=newick,
        proto_lexicons=SynthPhyloProtoLexicons(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            dataset_id=family_id,
            root_node_id="N00",
            newick=newick,
            proto_forms=proto_forms,
            blind_leaf_id_map=blind_leaf_id_map,
            blind_form_id_map={
                "F_L01_C1_01": "F_tL03_C1_01",
                "F_L03_C1_01": "F_tL02_C1_01",
            },
        ),
        branch_rules=SynthPhyloBranchRulesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            rules=rules,
        ),
        events=SynthPhyloEventsFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            events=events,
        ),
        derivation_traces=SynthPhyloDerivationTracesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            edges=(),
        ),
        cldf_truth=SynthPhyloCldfTruth(
            forms_loans=forms_loans,
        ),
    )


def test_over_resolved_3way_polytomy_composes_multi_edge_rules_chronology_and_loans() -> None:
    """Over-resolving a 3-way polytomy still evaluates rules, chronology & loan strata on composed chains."""
    loan_event = SynthPhyloSimulationEvent(
        event_id="EV_LOAN_1",
        branch_id="N01->tL03",
        step_order=1,
        time_from_root_ky=2.2,
        event_kind="borrowing",
        donor_node_id="tL04",
        affected_form_ids=("F_tL03_C1_01",),
        details={"loan_age_fraction": 0.2},
    )
    loan_row = SynthPhyloFormLoanTruthRow(
        form_id="F_L01_C1_01",
        raw_form_id="F_tL03_C1_01",
        language_id="L01",
        raw_language_id="tL03",
        parameter_id="C1",
        is_loan=True,
        loan_event_id="EV_LOAN_1",
        segments=("p", "a", "d", "a"),
    )
    truth = _build_5lang_polytomy_truth(events=(loan_event,), forms_loans=(loan_row,))

    # Over-resolved Newick inserting unmatched intermediate subclade Proto_13 inside Proto_135 (N01)
    over_resolved_newick = "(((L01,L03)Proto_13,L05)Proto_135,(L02,L04)Proto_24)Root;"

    # Concordant submission: P13_1 (p>b/V_V) sits on shared prefix Proto_135->Proto_13;
    # Proto_13->L01 carries (d>n, t>d/V_V, d>ð) in exact chronological order;
    # Proto_13->L03 carries (k>x/_#).
    concordant_sub = SynthPhyloRunSubmission(
        dataset_id="POLY_5LANG_TEST",
        inferred_newick=over_resolved_newick,
        branch_rules=(
            InferredBranchRule(
                rule_id="P13_1",
                parent_id="Proto_135",
                child_id="Proto_13",
                step_order=0,
                dsl="p > b / $VOWEL _ $VOWEL",
                affected_form_changes=(
                    RuleFormChange(concept_id="C3", source_segment="p", target_segment="b"),
                    RuleFormChange(concept_id="C4", source_segment="p", target_segment="b"),
                ),
            ),
            InferredBranchRule(
                rule_id="L01_1",
                parent_id="Proto_13",
                child_id="L01",
                step_order=0,
                dsl="d > n",
                affected_form_changes=(
                    RuleFormChange(concept_id="C1", source_segment="d", target_segment="n"),
                    RuleFormChange(concept_id="C2", source_segment="d", target_segment="n"),
                    RuleFormChange(concept_id="C5", source_segment="d", target_segment="n"),
                ),
            ),
            InferredBranchRule(
                rule_id="L01_2",
                parent_id="Proto_13",
                child_id="L01",
                step_order=1,
                dsl="t > d / $VOWEL _ $VOWEL",
                affected_form_changes=(
                    RuleFormChange(concept_id="C2", source_segment="t", target_segment="d"),
                    RuleFormChange(concept_id="C6", source_segment="t", target_segment="d"),
                    RuleFormChange(concept_id="C7", source_segment="t", target_segment="d"),
                ),
            ),
            InferredBranchRule(
                rule_id="L01_3",
                parent_id="Proto_13",
                child_id="L01",
                step_order=2,
                dsl="d > ð / _ a",
                affected_form_changes=(
                    RuleFormChange(concept_id="C2", source_segment="d", target_segment="ð"),
                    RuleFormChange(concept_id="C6", source_segment="d", target_segment="ð"),
                ),
            ),
            InferredBranchRule(
                rule_id="L03_1",
                parent_id="Proto_13",
                child_id="L03",
                step_order=0,
                dsl="k > x / _ #",
                affected_form_changes=(
                    RuleFormChange(concept_id="C3", source_segment="k", target_segment="x"),
                    RuleFormChange(concept_id="C6", source_segment="k", target_segment="x"),
                ),
            ),
            InferredBranchRule(
                rule_id="L05_1",
                parent_id="Proto_135",
                child_id="L05",
                step_order=0,
                dsl="p > f",
                affected_form_changes=(
                    RuleFormChange(concept_id="C1", source_segment="p", target_segment="f"),
                    RuleFormChange(concept_id="C3", source_segment="p", target_segment="f"),
                    RuleFormChange(concept_id="C4", source_segment="p", target_segment="f"),
                ),
            ),
            InferredBranchRule(
                rule_id="P24_1",
                parent_id="Root",
                child_id="Proto_24",
                step_order=0,
                dsl="tʃ > ts",
                affected_form_changes=(
                    RuleFormChange(concept_id="C4", source_segment="tʃ", target_segment="ts"),
                ),
            ),
        ),
        borrowings=(
            # Loan at t=2.2 bracketed between L01_1 (t=2.0) and L01_2 (t=2.4) on Proto_13->L01!
            InferredBorrowing(
                form_id="F_L01_C1_01",
                status="borrowed",
                donor="L04",
                after_rule="L01_1",
                before_rule="L01_2",
            ),
        ),
    )

    rep = evaluate_synthphylo_reconstruction(truth, concordant_sub)

    # Axis 1 still penalizes the false split Proto_13
    assert rep.phylogeny.polytomy_calibration_rate == pytest.approx(0.0)
    assert rep.phylogeny.rooted_splits.false_positives == 1
    assert rep.phylogeny.compressed_branch_paths["Proto_135->Proto_13->L01"] == ("N01->tL03",)
    assert rep.phylogeny.compressed_branch_paths["Proto_135->Proto_13->L03"] == ("N01->tL02",)
    assert rep.phylogeny.compressed_branch_paths["Proto_135->L05"] == ("N01->tL01",)

    # Axis 2 recovers all 7 submitted rules across direct + multi-edge chains with ZERO double-FP
    ov = rep.rules_chronology.rule_extension_overall
    assert ov.true_positives == 7
    assert ov.false_positives == 0
    assert ov.false_negatives == 1  # Only R_N01_0 (N00->N01) was omitted
    assert ov.precision == pytest.approx(1.0)
    assert ov.recall == pytest.approx(7 / 8)

    # MatchedRulePair preserves original submission edges (for visualizer & Axis 3)
    matched_by_pair = {
        (m.inferred_branch, m.inferred_rule_id): f"{m.true_branch}:{m.true_rule_id}"
        for m in rep.rules_chronology.matched_rules
    }
    assert matched_by_pair[("Proto_135->Proto_13", "P13_1")] == "N01->tL02:R_L02_0"
    assert matched_by_pair[("Proto_13->L01", "L01_1")] == "N01->tL03:R_L03_0"
    assert matched_by_pair[("Proto_13->L01", "L01_2")] == "N01->tL03:R_L03_1"
    assert matched_by_pair[("Proto_13->L01", "L01_3")] == "N01->tL03:R_L03_2"
    assert matched_by_pair[("Proto_13->L03", "L03_1")] == "N01->tL02:R_L02_1"
    assert (
        rep.rules_chronology.inferred_to_true_rule_map["Proto_13->L01:L01_1"]
        == "N01->tL03:R_L03_0"
    )
    assert (
        rep.rules_chronology.inferred_to_true_rule_map["Proto_135->Proto_13:P13_1"]
        == "N01->tL02:R_L02_0"
    )

    # Relative chronology along composed chain Proto_135->Proto_13->L01 is concordant!
    assert rep.rules_chronology.matched_interacting_pair_count >= 2
    assert rep.rules_chronology.relative_order_precedence_accuracy == pytest.approx(1.0)
    assert rep.rules_chronology.relative_order_kendall_tau_b == pytest.approx(1.0)

    # Axis 3 relative stratum bracketing resolves rules on Proto_13->L01 via inferred_to_true_rule_map!
    assert rep.borrowing.relative_stratum_containment_rate == pytest.approx(1.0)

    # Reversing chronology: push late rule d>ð UP onto Proto_135->Proto_13 BEFORE early d>n on Proto_13->L01!
    discordant_sub = concordant_sub.model_copy(
        update={
            "branch_rules": (
                # Late rule pushed up onto ancestor edge Proto_135->Proto_13 (composed order 0!)
                InferredBranchRule(
                    rule_id="P13_late",
                    parent_id="Proto_135",
                    child_id="Proto_13",
                    step_order=0,
                    dsl="d > ð / _ a",
                    affected_form_changes=(
                        RuleFormChange(concept_id="C2", source_segment="d", target_segment="ð"),
                        RuleFormChange(concept_id="C6", source_segment="d", target_segment="ð"),
                    ),
                ),
                # Earlier rules placed later on child edge Proto_13->L01 (composed orders 1, 2!)
                InferredBranchRule(
                    rule_id="L01_mid",
                    parent_id="Proto_13",
                    child_id="L01",
                    step_order=0,
                    dsl="t > d / $VOWEL _ $VOWEL",
                    affected_form_changes=(
                        RuleFormChange(concept_id="C2", source_segment="t", target_segment="d"),
                        RuleFormChange(concept_id="C6", source_segment="t", target_segment="d"),
                        RuleFormChange(concept_id="C7", source_segment="t", target_segment="d"),
                    ),
                ),
                InferredBranchRule(
                    rule_id="L01_early",
                    parent_id="Proto_13",
                    child_id="L01",
                    step_order=1,
                    dsl="d > n",
                    affected_form_changes=(
                        RuleFormChange(concept_id="C1", source_segment="d", target_segment="n"),
                        RuleFormChange(concept_id="C2", source_segment="d", target_segment="n"),
                        RuleFormChange(concept_id="C5", source_segment="d", target_segment="n"),
                    ),
                ),
            ),
            "borrowings": (),
        }
    )
    rep_disc = evaluate_synthphylo_reconstruction(truth, discordant_sub)
    assert rep_disc.rules_chronology.matched_interacting_pair_count >= 2
    assert rep_disc.rules_chronology.relative_order_precedence_accuracy == pytest.approx(0.0)
    assert rep_disc.rules_chronology.relative_order_kendall_tau_b == pytest.approx(-1.0)


def test_shared_prefix_rule_deduplication_no_double_fp_and_parallel_matches() -> None:
    """Shared-prefix rules never double-count FPs and remain bounded in [0, 1] under parallel matches."""
    over_resolved_newick = "(((L01,L03)Proto_13,L05)Proto_135,(L02,L04)Proto_24)Root;"

    # 2a. Unmatched bogus rule on shared prefix Proto_135->Proto_13 (lies on BOTH L01 and L03 chains):
    #     must count as EXACTLY 1 FP (not 2!).
    truth_base = _build_5lang_polytomy_truth()
    bogus_sub = SynthPhyloRunSubmission(
        dataset_id="POLY_5LANG_TEST",
        inferred_newick=over_resolved_newick,
        branch_rules=(
            InferredBranchRule(
                rule_id="P13_bogus",
                parent_id="Proto_135",
                child_id="Proto_13",
                step_order=0,
                dsl="m > w",
                affected_form_changes=(
                    RuleFormChange(concept_id="C8", source_segment="m", target_segment="w"),
                ),
            ),
        ),
    )
    rep_bogus = evaluate_synthphylo_reconstruction(truth_base, bogus_sub)
    ov_b = rep_bogus.rules_chronology.rule_extension_overall
    assert ov_b.true_positives == 0
    assert ov_b.false_positives == 1  # Strictly 1 FP, NOT 2!
    assert ov_b.precision == pytest.approx(0.0)
    assert rep_bogus.rules_chronology.per_operation["substitute"].false_positives == 1

    # 2b. Shared-prefix rule on false clade Proto_13 against two independent parallel
    #     innovations (N01->tL02 and N01->tL03): pinned to at most 1 true rule so a false
    #     homoplasy clade cannot claim 2x recall from 1 rule -> P=1.0, R=0.5, F1=2/3, TP=1, FP=0, FN=1.
    parallel_rules = (
        SynthPhyloBranchRule(
            rule_id="R_PAR_L02",
            branch_id="N01->tL02",
            step_order=0,
            time_from_root_ky=2.1,
            rule_family="voicing",
            dsl_projection="p > b / $VOWEL _ $VOWEL",
            target_symbols=("p",),
            explicit_mapping={"p": "b"},
            syllable_position="intervocalic",
        ),
        SynthPhyloBranchRule(
            rule_id="R_PAR_L03",
            branch_id="N01->tL03",
            step_order=0,
            time_from_root_ky=2.2,
            rule_family="voicing",
            dsl_projection="p > b / $VOWEL _ $VOWEL",
            target_symbols=("p",),
            explicit_mapping={"p": "b"},
            syllable_position="intervocalic",
        ),
    )
    truth_par = _build_5lang_polytomy_truth(replace_rules=parallel_rules)
    par_sub = SynthPhyloRunSubmission(
        dataset_id="POLY_5LANG_TEST",
        inferred_newick=over_resolved_newick,
        branch_rules=(
            InferredBranchRule(
                rule_id="P13_shared",
                parent_id="Proto_135",
                child_id="Proto_13",
                step_order=0,
                dsl="p > b / $VOWEL _ $VOWEL",
                affected_form_changes=(
                    RuleFormChange(concept_id="C3", source_segment="p", target_segment="b"),
                    RuleFormChange(concept_id="C4", source_segment="p", target_segment="b"),
                ),
            ),
        ),
    )
    rep_par = evaluate_synthphylo_reconstruction(truth_par, par_sub)
    ov_p = rep_par.rules_chronology.rule_extension_overall
    assert ov_p.precision == pytest.approx(1.0)
    assert ov_p.recall == pytest.approx(0.5)
    assert ov_p.f1 == pytest.approx(2.0 / 3.0)
    assert ov_p.true_positives == 1
    assert ov_p.false_positives == 0
    assert ov_p.false_negatives == 1
    for op_prf in rep_par.rules_chronology.per_operation.values():
        assert 0.0 <= op_prf.precision <= 1.0
        assert 0.0 <= op_prf.recall <= 1.0
        assert 0.0 <= op_prf.f1 <= 1.0

    # 2c. Simultaneous over+under resolution where a shared-prefix rule matches the EXACT SAME
    #     true rule on TWO chains (Root->BadMid->L02 and Root->BadMid->L04 both compress N00->N02):
    #     must deduplicate MatchedRulePair & natural_class_f1 to 1 entry!
    truth_single_n02 = _build_5lang_polytomy_truth(
        replace_rules=(
            SynthPhyloBranchRule(
                rule_id="R_N02_CLS",
                branch_id="N00->N02",
                step_order=0,
                time_from_root_ky=0.8,
                rule_family="voicing",
                dsl_projection="$VOICELESS_STOP > {b, d, g} / $VOWEL _ $VOWEL",
                target_symbols=("p", "t"),
                explicit_mapping={"p": "b", "t": "d"},
                syllable_position="intervocalic",
            ),
        )
    )
    # BadMid groups (L02=tL05, L04=tL04, L05=tL01) -> unmatched!
    # So Root->BadMid->L02 compresses (N00->N02, N02->tL05) AND Root->BadMid->L04 compresses (N00->N02, N02->tL04)!
    simul_sub = SynthPhyloRunSubmission(
        dataset_id="POLY_5LANG_TEST",
        inferred_newick="((L01,L03)Bad13,(L02,L04,L05)BadMid)Root;",
        branch_rules=(
            InferredBranchRule(
                rule_id="S_mid",
                parent_id="Root",
                child_id="BadMid",
                step_order=0,
                dsl="{p, t} > {b, d} / $VOWEL _ $VOWEL",
                target_symbols=("p", "t"),
                affected_form_changes=(
                    RuleFormChange(concept_id="C2", source_segment="t", target_segment="d"),
                    RuleFormChange(concept_id="C3", source_segment="p", target_segment="b"),
                    RuleFormChange(concept_id="C4", source_segment="p", target_segment="b"),
                    RuleFormChange(concept_id="C6", source_segment="t", target_segment="d"),
                ),
            ),
        ),
    )
    rep_simul = evaluate_synthphylo_reconstruction(truth_single_n02, simul_sub)
    assert rep_simul.phylogeny.compressed_branch_paths["Root->BadMid->L02"] == (
        "N00->N02",
        "N02->tL05",
    )
    assert rep_simul.phylogeny.compressed_branch_paths["Root->BadMid->L04"] == (
        "N00->N02",
        "N02->tL04",
    )
    assert len(rep_simul.rules_chronology.matched_rules) == 1
    assert rep_simul.rules_chronology.rule_extension_overall.true_positives == 1
    assert rep_simul.rules_chronology.rule_extension_overall.false_positives == 0
    assert rep_simul.rules_chronology.natural_class_generalization_f1 == pytest.approx(1.0)


def test_deep_multi_edge_chain_dsl_simulation_and_reused_rule_ids() -> None:
    """3-edge chain across 2 nested unmatched clades supports DSL cascade & reused rule_ids."""
    family_id = "DEEP_POLY_4LANG"
    newick = "(L1,L2,L3,L4)N00;"
    base_forms = {
        "C1": ("p", "a", "d", "a"),
        "C2": ("d", "a", "t", "a"),
        "C3": ("a", "t", "a", "k"),
        "C4": ("e", "t", "o", "n"),
    }
    proto_forms = tuple(_make_proto_form("N00", cid, toks) for cid, toks in base_forms.items())
    true_rules = (
        SynthPhyloBranchRule(
            rule_id="T1",
            branch_id="N00->L1",
            step_order=0,
            time_from_root_ky=1.0,
            rule_family="nasalization",
            dsl_projection="d > n",
            target_symbols=("d",),
            explicit_mapping={"d": "n"},
        ),
        SynthPhyloBranchRule(
            rule_id="T2",
            branch_id="N00->L1",
            step_order=1,
            time_from_root_ky=2.0,
            rule_family="voicing",
            dsl_projection="t > d / $VOWEL _ $VOWEL",
            target_symbols=("t",),
            explicit_mapping={"t": "d"},
            syllable_position="intervocalic",
        ),
        SynthPhyloBranchRule(
            rule_id="T3",
            branch_id="N00->L1",
            step_order=2,
            time_from_root_ky=3.0,
            rule_family="lenition",
            dsl_projection="d > ð / _ a",
            target_symbols=("d",),
            explicit_mapping={"d": "ð"},
        ),
    )
    truth = SynthPhyloTruthBundle(
        bundle_root="/tmp/deep_poly",
        truth_dir="/tmp/deep_poly/truth",
        family_id=family_id,
        tree_newick=newick,
        proto_lexicons=SynthPhyloProtoLexicons(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            dataset_id=family_id,
            root_node_id="N00",
            newick=newick,
            proto_forms=proto_forms,
            blind_leaf_id_map={"L1": "L1", "L2": "L2", "L3": "L3", "L4": "L4"},
        ),
        branch_rules=SynthPhyloBranchRulesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            rules=true_rules,
        ),
        events=SynthPhyloEventsFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            events=(),
        ),
        derivation_traces=SynthPhyloDerivationTracesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            edges=(),
        ),
    )

    # 2 nested unmatched intermediate clades W1 and W2; all 3 edges reuse rule_id="r1" AND omit affected_form_changes!
    deep_sub = SynthPhyloRunSubmission(
        dataset_id=family_id,
        inferred_newick="(((L1,L2)W2,L3)W1,L4)Root;",
        node_proto_forms={"Root": base_forms},
        branch_rules=(
            InferredBranchRule(rule_id="r1", parent_id="Root", child_id="W1", step_order=0, dsl="d > n"),
            InferredBranchRule(
                rule_id="r1",
                parent_id="W1",
                child_id="W2",
                step_order=0,
                dsl="t > d / $VOWEL _ $VOWEL",
            ),
            InferredBranchRule(
                rule_id="r1", parent_id="W2", child_id="L1", step_order=0, dsl="d > ð / _ a"
            ),
        ),
    )
    rep = evaluate_synthphylo_reconstruction(truth, deep_sub)

    assert rep.phylogeny.compressed_branch_paths["Root->W1->W2->L1"] == ("N00->L1",)
    ov = rep.rules_chronology.rule_extension_overall
    assert ov.true_positives == 3
    assert ov.false_positives == 0
    assert ov.false_negatives == 0
    assert ov.f1 == pytest.approx(1.0)
    assert rep.rules_chronology.relative_order_precedence_accuracy == pytest.approx(1.0)
    assert rep.rules_chronology.relative_order_kendall_tau_b == pytest.approx(1.0)
    assert rep.rules_chronology.inferred_to_true_rule_map["Root->W1:r1"] == "N00->L1:T1"
    assert rep.rules_chronology.inferred_to_true_rule_map["W1->W2:r1"] == "N00->L1:T2"
    assert rep.rules_chronology.inferred_to_true_rule_map["W2->L1:r1"] == "N00->L1:T3"


def test_direct_edge_fast_path_stray_rules_empty_rules_and_root_alias() -> None:
    """Direct-edge fast path stays bit-for-bit identical; stray edges, empty rules & root alias stay exact."""
    truth = _build_5lang_polytomy_truth()

    # 1. Exact polytomy (all direct edges): bit-for-bit identical to direct evaluate_branch_rules_axis
    direct_rules = (
        InferredBranchRule(
            rule_id="r_p_f",
            parent_id="Proto_A",
            child_id="L05",
            step_order=0,
            dsl="p > f",
        ),
        InferredBranchRule(
            rule_id="r_d_n",
            parent_id="Proto_A",
            child_id="L01",
            step_order=0,
            dsl="d > n",
        ),
    )
    direct_sub = SynthPhyloRunSubmission(
        dataset_id="POLY_5LANG_TEST",
        inferred_newick="((L01,L03,L05)Proto_A,(L02,L04)Proto_B)Root;",
        branch_rules=direct_rules,
    )
    rep_direct = evaluate_synthphylo_reconstruction(truth, direct_sub)
    ref_axis2 = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=direct_rules,
        branch_to_true_path={
            ("Root", "Proto_A"): ("N00->N01",),
            ("Proto_A", "L01"): ("N01->tL03",),
            ("Proto_A", "L03"): ("N01->tL02",),
            ("Proto_A", "L05"): ("N01->tL01",),
            ("Root", "Proto_B"): ("N00->N02",),
            ("Proto_B", "L02"): ("N02->tL05",),
            ("Proto_B", "L04"): ("N02->tL04",),
        },
        inferred_node_proto_forms={},
        matched_node_map=rep_direct.phylogeny.matched_node_map,
        forward_leaf_predictions={},
    )
    assert rep_direct.rules_chronology == ref_axis2

    # 2. Over-resolved tree with stray rule on nonexistent edge + valid composed rule
    stray_sub = SynthPhyloRunSubmission(
        dataset_id="POLY_5LANG_TEST",
        inferred_newick="(((L01,L03)Proto_13,L05)Proto_135,(L02,L04)Proto_24)Root;",
        branch_rules=(
            InferredBranchRule(
                rule_id="r_valid",
                parent_id="Proto_13",
                child_id="L01",
                step_order=0,
                dsl="d > n",
            ),
            InferredBranchRule(
                rule_id="r_stray",
                parent_id="GhostNode",
                child_id="L01",
                step_order=0,
                dsl="p > f",
            ),
        ),
    )
    rep_stray = evaluate_synthphylo_reconstruction(truth, stray_sub)
    assert rep_stray.rules_chronology.rule_extension_overall.true_positives == 1
    assert rep_stray.rules_chronology.rule_extension_overall.false_positives == 1
    assert rep_stray.rules_chronology.rule_extension_overall.precision == pytest.approx(0.5)

    # 3. Over-resolved tree with zero submitted rules
    empty_sub = SynthPhyloRunSubmission(
        dataset_id="POLY_5LANG_TEST",
        inferred_newick="(((L01,L03)Proto_13,L05)Proto_135,(L02,L04)Proto_24)Root;",
        branch_rules=(),
    )
    rep_empty = evaluate_synthphylo_reconstruction(truth, empty_sub)
    assert rep_empty.rules_chronology.rule_extension_overall.true_positives == 0
    assert rep_empty.rules_chronology.rule_extension_overall.false_positives == 0
    assert rep_empty.rules_chronology.rule_extension_overall.false_negatives == 8
    assert rep_empty.rules_chronology.rule_extension_overall.precision == pytest.approx(1.0)
    assert rep_empty.rules_chronology.rule_extension_overall.recall == pytest.approx(0.0)

    # 4. Rootless Newick (root gets auto-ID "internal:root") while rules use parent_id="Root"
    rootless_sub = SynthPhyloRunSubmission(
        dataset_id="POLY_5LANG_TEST",
        inferred_newick="(((L01,L03)Proto_13,L05)Proto_135,(L02,L04)Proto_24);",
        branch_rules=(
            InferredBranchRule(
                rule_id="P24_root_alias",
                parent_id="Root",
                child_id="Proto_24",
                step_order=0,
                dsl="tʃ > ts",
            ),
            InferredBranchRule(
                rule_id="L01_1",
                parent_id="Proto_13",
                child_id="L01",
                step_order=0,
                dsl="d > n",
            ),
        ),
    )
    rep_rootless = evaluate_synthphylo_reconstruction(truth, rootless_sub)
    assert rep_rootless.rules_chronology.rule_extension_overall.true_positives == 2
    assert rep_rootless.rules_chronology.rule_extension_overall.false_positives == 0
    assert (
        rep_rootless.rules_chronology.inferred_to_true_rule_map["internal:root->Proto_24:P24_root_alias"]
        == "N00->N02:R_N02_0"
    )


def test_composed_chain_cross_operation_per_operation_bounds() -> None:
    """Cross-operation matches on multi-edge chains keep per_operation P/R/F1 strictly in [0, 1]."""
    del_rules = (
        SynthPhyloBranchRule(
            rule_id="R_DEL_L02",
            branch_id="N01->tL02",
            step_order=0,
            time_from_root_ky=2.0,
            rule_family="apocope",
            operation="delete",
            dsl_projection="a > Ø / _ #",
            target_symbols=("a",),
            syllable_position="word_final",
        ),
        SynthPhyloBranchRule(
            rule_id="R_DEL_L03",
            branch_id="N01->tL03",
            step_order=0,
            time_from_root_ky=2.1,
            rule_family="apocope",
            operation="delete",
            dsl_projection="a > Ø / _ #",
            target_symbols=("a",),
            syllable_position="word_final",
        ),
    )
    truth = _build_5lang_polytomy_truth(replace_rules=del_rules)
    sub = SynthPhyloRunSubmission(
        dataset_id="POLY_5LANG_TEST",
        inferred_newick="(((L01,L03)Proto_13,L05)Proto_135,(L02,L04)Proto_24)Root;",
        branch_rules=(
            InferredBranchRule(
                rule_id="L03_del",
                parent_id="Proto_13",
                child_id="L03",
                step_order=0,
                operation="delete",
                dsl="a > Ø / _ #",
                affected_form_changes=(
                    RuleFormChange(concept_id="C1", source_segment="a", target_segment="Ø"),
                    RuleFormChange(concept_id="C2", source_segment="a", target_segment="Ø"),
                    RuleFormChange(concept_id="C5", source_segment="a", target_segment="Ø"),
                ),
            ),
            # Submitted as operation="substitute" even though extension deletes word-final a!
            InferredBranchRule(
                rule_id="L01_del_as_sub",
                parent_id="Proto_13",
                child_id="L01",
                step_order=0,
                operation="substitute",
                dsl="a > Ø / _ #",
                affected_form_changes=(
                    RuleFormChange(concept_id="C1", source_segment="a", target_segment="Ø"),
                    RuleFormChange(concept_id="C2", source_segment="a", target_segment="Ø"),
                    RuleFormChange(concept_id="C5", source_segment="a", target_segment="Ø"),
                ),
            ),
        ),
    )
    rep = evaluate_synthphylo_reconstruction(truth, sub)
    rc = rep.rules_chronology
    assert rc.rule_extension_overall.true_positives == 2
    assert rc.rule_extension_overall.false_positives == 0
    assert rc.per_operation["delete"].precision == pytest.approx(1.0)
    assert rc.per_operation["delete"].recall == pytest.approx(1.0)
    assert rc.per_operation["substitute"].precision == pytest.approx(1.0)
    for op_prf in rc.per_operation.values():
        assert 0.0 <= op_prf.precision <= 1.0
        assert 0.0 <= op_prf.recall <= 1.0
        assert 0.0 <= op_prf.f1 <= 1.0

