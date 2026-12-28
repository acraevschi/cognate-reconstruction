"""Unit tests for Observable Reference Tree T*_obs, SetCons, CRS, and loan-stratified commuting rule pairs."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from cognate_reconstruction.evaluation.synthphylo_eval import (
    DEFAULT_CRS_WEIGHTS,
    OUTGROUP_ORACLE_REGIME,
    ComparativeReconstructionScoreSummary,
    PhylogenyRootingEvaluation,
    SynthPhyloEvalReport,
    SynthPhyloRunSubmission,
    evaluate_synthphylo_reconstruction,
)
from cognate_reconstruction.evaluation.synthphylo_rules import (
    InferredBranchRule,
    RuleFormChange,
)
from cognate_reconstruction.ingestion.synthphylo import (
    SynthPhyloBranchRule,
    SynthPhyloBranchRulesFile,
    SynthPhyloCldfTruth,
    SynthPhyloDerivationTracesFile,
    SynthPhyloEventsFile,
    SynthPhyloFormLoanTruthRow,
    SynthPhyloMorphemeSlice,
    SynthPhyloOracleNodeConceptSummary,
    SynthPhyloOracleSummary,
    SynthPhyloProtoForm,
    SynthPhyloProtoLexicons,
    SynthPhyloRuleExtensionRecord,
    SynthPhyloRuleExtensions,
    SynthPhyloSimulationEvent,
    SynthPhyloTruthBundle,
    SynthPhyloViewValidity,
)
from cognate_reconstruction.schemas.historical import TargetValidity
from cognate_reconstruction.tree import parse_newick

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_proto_form(
    node_id: str,
    concept_id: str,
    tokens: tuple[str, ...],
    *,
    etymon_id: str | None = None,
    validity_by_view: tuple[SynthPhyloViewValidity, ...] = (),
) -> SynthPhyloProtoForm:
    et = etymon_id or f"ETY_{concept_id}"
    non_boundary = [
        (idx, tok)
        for idx, tok in enumerate(tokens, start=1)
        if tok not in {"+", "-"}
    ]
    slices: list[SynthPhyloMorphemeSlice] = []
    if non_boundary:
        start_idx = non_boundary[0][0]
        cur_toks = [non_boundary[0][1]]
        prev_idx = start_idx
        part = 0
        for idx, tok in non_boundary[1:]:
            if idx == prev_idx + 1:
                cur_toks.append(tok)
                prev_idx = idx
            else:
                slices.append(
                    SynthPhyloMorphemeSlice(
                        morph_id=f"M_{node_id}_{concept_id}_{part}",
                        etymon_id=et,
                        start_index=start_idx,
                        end_index=prev_idx,
                        tokens=tuple(cur_toks),
                    )
                )
                part += 1
                start_idx = idx
                prev_idx = idx
                cur_toks = [tok]
        slices.append(
            SynthPhyloMorphemeSlice(
                morph_id=f"M_{node_id}_{concept_id}_{part}",
                etymon_id=et,
                start_index=start_idx,
                end_index=prev_idx,
                tokens=tuple(cur_toks),
            )
        )
    return SynthPhyloProtoForm(
        form_id=f"F_{node_id}_{concept_id}",
        node_id=node_id,
        concept_id=concept_id,
        tokens=tokens,
        morpheme_slices=tuple(slices),
        etymon_id=et,
        validity_by_view=validity_by_view,
    )


def _make_truth_bundle(
    *,
    family_id: str = "SYNTH_CRS_TEST",
    tree_newick: str,
    root_node_id: str = "N00",
    proto_forms: tuple[SynthPhyloProtoForm, ...],
    rules: tuple[SynthPhyloBranchRule, ...] = (),
    rule_extensions: tuple[SynthPhyloRuleExtensionRecord, ...] | None = None,
    events: tuple[SynthPhyloSimulationEvent, ...] = (),
    forms_loans: tuple[SynthPhyloFormLoanTruthRow, ...] = (),
    oracle_summary: SynthPhyloOracleSummary | None = None,
) -> SynthPhyloTruthBundle:
    return SynthPhyloTruthBundle(
        bundle_root="/tmp/synth_crs_test",
        truth_dir="/tmp/synth_crs_test/truth",
        family_id=family_id,
        tree_newick=tree_newick,
        proto_lexicons=SynthPhyloProtoLexicons(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            dataset_id=family_id,
            root_node_id=root_node_id,
            newick=tree_newick,
            proto_forms=proto_forms,
        ),
        branch_rules=SynthPhyloBranchRulesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            rules=rules,
        ),
        rule_extensions=(
            SynthPhyloRuleExtensions(
                schema_version="synthphylo-truth-v1.1",
                family_id=family_id,
                dataset_id=family_id,
                rule_extensions=rule_extensions,
            )
            if rule_extensions is not None
            else None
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
        oracle_summary=oracle_summary,
        cldf_truth=SynthPhyloCldfTruth(forms_loans=forms_loans),
    )


def test_observable_tree_zero_change_and_loan_only_contraction() -> None:
    """Contract 0-event edges AND pure loan-only edges into T*_obs with branch lengths summed."""
    tree_nwk = (
        "((L01:0.4,L02:0.4)N02:0.6,"
        "((L03:0.3,L04:0.3)N03:0.5,L05:0.8)N01:0.2,"
        "L06:1.0)N00;"
    )
    proto_forms = (
        # N00 (Root)
        _make_proto_form("N00", "CONCEPT_001", ("p", "a")),
        _make_proto_form("N00", "CONCEPT_002", ("t", "i")),
        # N01: 0 events, 100% identical to N00 -> MUST contract!
        _make_proto_form("N01", "CONCEPT_001", ("p", "a")),
        _make_proto_form("N01", "CONCEPT_002", ("t", "i")),
        # N03 (child of N01): ONLY CONCEPT_001 changed, and it was BORROWED -> MUST contract!
        _make_proto_form("N03", "CONCEPT_001", ("m", "u", "n")),
        _make_proto_form("N03", "CONCEPT_002", ("t", "i")),
        # N02 (child of N00): genuine inherited sound change p > f -> MUST be retained!
        _make_proto_form("N02", "CONCEPT_001", ("f", "a")),
        _make_proto_form("N02", "CONCEPT_002", ("t", "i")),
    )
    loan_ev = SynthPhyloSimulationEvent(
        event_id="EVT_LOAN_N01_to_N03_0_CONCEPT_001",
        branch_id="N01->N03",
        step_order=0,
        time_from_root_ky=0.5,
        event_kind="borrowing",
        donor_node_id="L06",
        affected_concept_ids=("CONCEPT_001",),
        affected_form_ids=("F_N03_CONCEPT_001",),
    )
    truth = _make_truth_bundle(
        tree_newick=tree_nwk,
        proto_forms=proto_forms,
        events=(loan_ev,),
    )

    # Solver outputs exact T*_obs (omitting both unidentifiable N01 and loan-only N03)
    sub = SynthPhyloRunSubmission(
        dataset_id="SYNTH_CRS_TEST",
        inferred_newick="((L01,L02)C_A,L03,L04,L05,L06)Root;",
        node_proto_forms={
            "Root": {"CONCEPT_001": ("p", "a"), "CONCEPT_002": ("t", "i")},
            "C_A": {"CONCEPT_001": ("f", "a"), "CONCEPT_002": ("t", "i")},
        },
    )
    rep = evaluate_synthphylo_reconstruction(truth, sub)
    p = rep.phylogeny

    assert p.contracted_zero_change_nodes == ("N01", "N03")
    assert p.observable_generalized_rf_similarity == pytest.approx(1.0)
    assert p.observable_rooted_splits.f1 == pytest.approx(1.0)
    assert p.observable_unrooted_splits.f1 == pytest.approx(1.0)
    assert p.observable_quartets.f1 == pytest.approx(1.0)
    # Raw chronological metrics stay untouched and see the 2 unrecovered chronological splits
    assert p.rooted_splits.recall == pytest.approx(1.0 / 3.0)
    assert p.generalized_rf_similarity < 1.0

    # Verify contracted observable_tree_newick structure & summed branch lengths
    obs_root = parse_newick(p.observable_tree_newick)
    assert obs_root.label == "N00"
    child_by_label = {ch.label: ch for ch in obs_root.children}
    assert set(child_by_label.keys()) == {"N02", "L03", "L04", "L05", "L06"}
    assert child_by_label["N02"].branch_length == pytest.approx(0.6)
    assert child_by_label["L05"].branch_length == pytest.approx(1.0)
    assert child_by_label["L03"].branch_length == pytest.approx(1.0)
    assert child_by_label["L04"].branch_length == pytest.approx(1.0)
    assert child_by_label["L06"].branch_length == pytest.approx(1.0)

    # View-aware contraction check: tone-only edge retained in raw_tokens, contracted in segmental_only
    tone_truth = _make_truth_bundle(
        tree_newick="((L01:0.5,L02:0.5)N01:0.5,L03:1.0,L04:1.0)N00;",
        proto_forms=(
            _make_proto_form("N00", "CONCEPT_001", ("p", "a", "⁵⁵")),
            _make_proto_form("N01", "CONCEPT_001", ("p", "a", "³³")),
        ),
    )
    star_sub = SynthPhyloRunSubmission(
        dataset_id="SYNTH_CRS_TEST",
        inferred_newick="(L01,L02,L03,L04)Root;",
        node_proto_forms={"Root": {"CONCEPT_001": ("p", "a", "⁵⁵")}},
    )
    rep_raw = evaluate_synthphylo_reconstruction(tone_truth, star_sub, view="raw_tokens")
    rep_seg = evaluate_synthphylo_reconstruction(tone_truth, star_sub, view="segmental_only")
    assert rep_raw.phylogeny.contracted_zero_change_nodes == ()
    assert rep_raw.phylogeny.observable_generalized_rf_similarity == pytest.approx(0.0)
    assert rep_seg.phylogeny.contracted_zero_change_nodes == ("N01",)
    assert rep_seg.phylogeny.observable_generalized_rf_similarity == pytest.approx(1.0)


def test_set_cons_strictly_bounded_and_fixes_tie_double_counting() -> None:
    """SetCons stays strictly in [0, 1] without >1.0 tie double-counting or cons_ub==0 leakage."""
    tree_nwk = "((L01:0.5,L02:0.5)N01:0.5,(L03:0.5,L04:0.5)N02:0.5)N00;"
    proto_forms = (
        # CONCEPT_001: uniquely validated
        _make_proto_form(
            "N00",
            "CONCEPT_001",
            ("p", "a"),
            validity_by_view=(
                SynthPhyloViewValidity(
                    regime=OUTGROUP_ORACLE_REGIME,
                    view="raw_tokens",
                    validity=TargetValidity.VALIDATED,
                ),
            ),
        ),
        # CONCEPT_002: 3-way lexical tie (cons_ub = 1/3 > 0; 3 alternatives)
        _make_proto_form(
            "N00",
            "CONCEPT_002",
            ("t", "a"),
            validity_by_view=(
                SynthPhyloViewValidity(
                    regime=OUTGROUP_ORACLE_REGIME,
                    view="raw_tokens",
                    validity=TargetValidity.UNDERDETERMINED,
                    tie_alternatives=(("k", "a"), ("s", "a")),
                ),
            ),
        ),
        # CONCEPT_003: parallel semantic shift homoplasy (cons_ub = 0.0 -> excluded from S_rec!)
        _make_proto_form(
            "N00",
            "CONCEPT_003",
            ("m", "a"),
            validity_by_view=(
                SynthPhyloViewValidity(
                    regime=OUTGROUP_ORACLE_REGIME,
                    view="raw_tokens",
                    validity=TargetValidity.UNDERDETERMINED,
                    tie_alternatives=(("n", "a"),),
                ),
            ),
        ),
        _make_proto_form("N01", "CONCEPT_001", ("f", "a")),
        _make_proto_form("N01", "CONCEPT_002", ("t", "a")),
        _make_proto_form("N01", "CONCEPT_003", ("m", "a")),
        _make_proto_form("N02", "CONCEPT_001", ("p", "a")),
        _make_proto_form("N02", "CONCEPT_002", ("d", "a")),
        _make_proto_form("N02", "CONCEPT_003", ("m", "a")),
    )

    def _orec(
        node_id: str,
        cid: str,
        cons_ub: float,
        bayes: float,
    ) -> SynthPhyloOracleNodeConceptSummary:
        return SynthPhyloOracleNodeConceptSummary(
            node_id=f"SYNTH_CRS_TEST:{node_id}",
            raw_node_id=node_id,
            concept_id=f"SYNTH_CRS_TEST:{cid}",
            raw_concept_id=cid,
            regime=OUTGROUP_ORACLE_REGIME,
            view="raw_tokens",
            etymon_identifiable=(cons_ub >= 1.0),
            num_competing_etymons=1 if cons_ub >= 1.0 else 3,
            etymon_tie_probability=bayes,
            fully_cognate_across_children=True,
            cognate_leaf_fraction=1.0,
            consistent_tie_upper_bound=cons_ub,
            bayes_tie_expectation=bayes,
        )

    oracle = SynthPhyloOracleSummary(
        schema_version="identifiability-oracle-v1",
        family_id="SYNTH_CRS_TEST",
        dataset_id="SYNTH_CRS_TEST",
        regime=OUTGROUP_ORACLE_REGIME,
        view="raw_tokens",
        k_max_alternatives=4,
        records=(
            _orec("N00", "CONCEPT_001", 1.0, 1.0),
            _orec("N00", "CONCEPT_002", 1.0 / 3.0, 1.0 / 3.0),
            _orec("N00", "CONCEPT_003", 0.0, 0.0),
            _orec("N01", "CONCEPT_001", 1.0, 1.0),
            _orec("N01", "CONCEPT_002", 1.0, 1.0),
            _orec("N01", "CONCEPT_003", 1.0, 1.0),
            _orec("N02", "CONCEPT_001", 1.0, 1.0),
            _orec("N02", "CONCEPT_002", 1.0, 1.0),
            _orec("N02", "CONCEPT_003", 1.0, 1.0),
        ),
    )
    truth = _make_truth_bundle(
        tree_newick=tree_nwk,
        proto_forms=proto_forms,
        oracle_summary=oracle,
    )

    # Predict tie alternative ('k','a') on CONCEPT_002 and ('m','a') on unrecoverable CONCEPT_003
    sub_perfect = SynthPhyloRunSubmission(
        dataset_id="SYNTH_CRS_TEST",
        inferred_newick="((L01,L02)C1,(L03,L04)C2)Root;",
        node_proto_forms={
            "Root": {
                "CONCEPT_001": ("p", "a"),
                "CONCEPT_002": ("k", "a"),
                "CONCEPT_003": ("m", "a"),
            },
            "C1": {
                "CONCEPT_001": ("f", "a"),
                "CONCEPT_002": ("t", "a"),
                "CONCEPT_003": ("m", "a"),
            },
            "C2": {
                "CONCEPT_001": ("p", "a"),
                "CONCEPT_002": ("d", "a"),
                "CONCEPT_003": ("m", "a"),
            },
        },
    )
    rep = evaluate_synthphylo_reconstruction(truth, sub_perfect)
    assert rep.comparative_reconstruction is not None
    # Legacy ratio exceeds 1.0 due to tie double-counting, while SetCons is strictly 1.0!
    assert rep.proto_reconstruction.full_tree_oracle_normalized_accuracy is not None
    assert rep.proto_reconstruction.full_tree_oracle_normalized_accuracy > 1.0
    assert rep.comparative_reconstruction.root_set_consistent_accuracy == pytest.approx(1.0)
    assert rep.proto_reconstruction.root_set_consistent_accuracy == pytest.approx(1.0)
    assert 0.0 <= rep.comparative_reconstruction.crs <= 1.0

    # Missing CONCEPT_002 tie alternative gives 1/2 = 0.5 (CONCEPT_003 excluded as cons_ub=0.0)
    sub_half = sub_perfect.model_copy(
        update={
            "node_proto_forms": {
                **sub_perfect.node_proto_forms,
                "Root": {
                    "CONCEPT_001": ("p", "a"),
                    "CONCEPT_002": ("z", "u"),
                    "CONCEPT_003": ("m", "a"),
                },
            }
        }
    )
    rep_half = evaluate_synthphylo_reconstruction(truth, sub_half)
    assert rep_half.comparative_reconstruction is not None
    assert rep_half.comparative_reconstruction.root_set_consistent_accuracy == pytest.approx(0.5)


def test_crs_anti_gaming_invariants_and_configurable_weights() -> None:
    """Verify Star-Tree cap, Root-Copier crush, 2x crossing vs compatible FP penalty, and weights."""
    tree_nwk = "((L01:0.5,L02:0.5)N02:0.5,(L03:0.5,L04:0.5)N03:0.5,L05:1.0,L06:1.0)N00;"
    proto_forms = (
        # N00
        _make_proto_form("N00", "CONCEPT_001", ("p", "a")),
        _make_proto_form("N00", "CONCEPT_002", ("k", "u")),
        _make_proto_form("N00", "CONCEPT_003", ("m", "i")),
        _make_proto_form("N00", "CONCEPT_004", ("n", "a")),
        # N02: inherited change on CONCEPT_001 (p > f), 3 retentions
        _make_proto_form("N02", "CONCEPT_001", ("f", "a")),
        _make_proto_form("N02", "CONCEPT_002", ("k", "u")),
        _make_proto_form("N02", "CONCEPT_003", ("m", "i")),
        _make_proto_form("N02", "CONCEPT_004", ("n", "a")),
        # N03: inherited change on CONCEPT_002 (k > x) + borrowed CONCEPT_004 (excluded from inh weight)
        _make_proto_form("N03", "CONCEPT_001", ("p", "a")),
        _make_proto_form("N03", "CONCEPT_002", ("x", "u")),
        _make_proto_form("N03", "CONCEPT_003", ("m", "i")),
        _make_proto_form("N03", "CONCEPT_004", ("s", "o", "l")),
    )
    rules = (
        SynthPhyloBranchRule(
            rule_id="R01",
            branch_id="N00->N02",
            step_order=0,
            time_from_root_ky=0.3,
            rule_family="lenition",
            operation="substitute",
            dsl_projection="p > f",
            target_symbols=("p",),
            explicit_mapping={"p": "f"},
            affected_form_count=1,
        ),
        SynthPhyloBranchRule(
            rule_id="R02",
            branch_id="N00->N03",
            step_order=0,
            time_from_root_ky=0.3,
            rule_family="lenition",
            operation="substitute",
            dsl_projection="k > x",
            target_symbols=("k",),
            explicit_mapping={"k": "x"},
            affected_form_count=1,
        ),
    )
    borr_n03 = SynthPhyloSimulationEvent(
        event_id="EVT_LOAN_N00_to_N03_CONCEPT_004",
        branch_id="N00->N03",
        step_order=1,
        time_from_root_ky=0.4,
        event_kind="borrowing",
        donor_node_id="L05",
        affected_concept_ids=("CONCEPT_004",),
        affected_form_ids=("F_N03_CONCEPT_004",),
    )
    truth = _make_truth_bundle(
        tree_newick=tree_nwk,
        proto_forms=proto_forms,
        rules=rules,
        events=(borr_n03,),
    )

    root_forms = {
        "CONCEPT_001": ("p", "a"),
        "CONCEPT_002": ("k", "u"),
        "CONCEPT_003": ("m", "i"),
        "CONCEPT_004": ("n", "a"),
    }
    n02_forms = {**root_forms, "CONCEPT_001": ("f", "a")}
    n03_forms = {
        **root_forms,
        "CONCEPT_002": ("x", "u"),
        "CONCEPT_004": ("s", "o", "l"),
    }

    # (a) Perfect reconstruction -> CRS = 1.0, Sub = 1.0, Topo = 1.0, Rules = 1.0
    sub_perfect = SynthPhyloRunSubmission(
        dataset_id="SYNTH_CRS_TEST",
        inferred_newick="((L01,L02)C2,(L03,L04)C3,L05,L06)Root;",
        branch_rules=(
            InferredBranchRule(
                rule_id="r1",
                parent_id="Root",
                child_id="C2",
                step_order=0,
                dsl="p > f",
                affected_form_changes=(
                    RuleFormChange(concept_id="CONCEPT_001", source_segment="p", target_segment="f"),
                ),
            ),
            InferredBranchRule(
                rule_id="r2",
                parent_id="Root",
                child_id="C3",
                step_order=0,
                dsl="k > x",
                affected_form_changes=(
                    RuleFormChange(concept_id="CONCEPT_002", source_segment="k", target_segment="x"),
                ),
            ),
        ),
        node_proto_forms={"Root": root_forms, "C2": n02_forms, "C3": n03_forms},
    )
    rep_perf = evaluate_synthphylo_reconstruction(truth, sub_perfect)
    c_perf = rep_perf.comparative_reconstruction
    assert c_perf is not None
    assert c_perf.crs == pytest.approx(1.0)
    assert c_perf.root_set_consistent_accuracy == pytest.approx(1.0)
    assert c_perf.subgroup_innovation_score == pytest.approx(1.0)
    assert c_perf.subgroup_topology_ceiling == pytest.approx(1.0)
    assert c_perf.coalesced_rule_f1 == pytest.approx(1.0)
    assert c_perf.false_clade_penalty_mass == pytest.approx(0.0)
    assert sum(c_perf.per_node_subgroup_weights.values()) == pytest.approx(1.0)
    # Borrowed CONCEPT_004 was excluded from N03 weight, so N02 (p->f) & N03 (k->x) have ~comparable weights
    assert c_perf.per_node_subgroup_weights["N03"] < 0.70

    # (b) Star-Tree Adversary: perfect Root, 0 clades, 0 rules -> capped at w_root^2
    sub_star = SynthPhyloRunSubmission(
        dataset_id="SYNTH_CRS_TEST",
        inferred_newick="(L01,L02,L03,L04,L05,L06)Root;",
        node_proto_forms={"Root": root_forms},
    )
    rep_star = evaluate_synthphylo_reconstruction(truth, sub_star)
    c_star = rep_star.comparative_reconstruction
    assert c_star is not None
    assert c_star.root_set_consistent_accuracy == pytest.approx(1.0)
    assert c_star.subgroup_innovation_score == pytest.approx(0.0)
    assert c_star.subgroup_topology_ceiling == pytest.approx(0.0)
    assert c_star.matched_internal_set_consistent_accuracy is None
    assert c_star.matched_internal_innovation_accuracy is None
    assert c_star.crs == pytest.approx(DEFAULT_CRS_WEIGHTS[0] ** 2)

    # Custom weights & automatic normalization
    rep_star_custom = evaluate_synthphylo_reconstruction(
        truth, sub_star, crs_weights=(0.40, 0.40, 0.20)
    )
    assert rep_star_custom.comparative_reconstruction is not None
    assert rep_star_custom.comparative_reconstruction.weights == pytest.approx(
        (0.40, 0.40, 0.20)
    )
    assert rep_star_custom.comparative_reconstruction.crs == pytest.approx(0.16)

    rep_star_unnorm = evaluate_synthphylo_reconstruction(
        truth, sub_star, crs_weights=(9.0, 7.0, 4.0)
    )
    assert rep_star_unnorm.comparative_reconstruction is not None
    assert rep_star_unnorm.comparative_reconstruction.weights == pytest.approx(
        DEFAULT_CRS_WEIGHTS
    )
    assert rep_star_unnorm.comparative_reconstruction.crs == pytest.approx(0.45 ** 2)

    # Invalid weights raise ValueError
    for bad_w in ((-0.1, 0.6, 0.5), (0.0, 0.0, 0.0), (math.nan, 0.5, 0.5)):
        with pytest.raises(ValueError):
            evaluate_synthphylo_reconstruction(truth, sub_star, crs_weights=bad_w)

    # (c) Root-Copier Adversary: perfect topology, copies Root forms to N02 & N03 -> q(u) = 0 -> Sub = 0!
    sub_copier = SynthPhyloRunSubmission(
        dataset_id="SYNTH_CRS_TEST",
        inferred_newick="((L01,L02)C2,(L03,L04)C3,L05,L06)Root;",
        node_proto_forms={"Root": root_forms, "C2": root_forms, "C3": root_forms},
    )
    rep_copier = evaluate_synthphylo_reconstruction(truth, sub_copier)
    c_copier = rep_copier.comparative_reconstruction
    assert c_copier is not None
    assert c_copier.subgroup_topology_ceiling == pytest.approx(1.0)
    assert c_copier.matched_internal_set_consistent_accuracy is not None
    assert c_copier.matched_internal_set_consistent_accuracy > 0.5
    assert c_copier.matched_internal_innovation_accuracy == pytest.approx(0.0)
    assert c_copier.subgroup_innovation_score == pytest.approx(0.0)
    assert c_copier.per_node_innovation_quality == {"N02": 0.0, "N03": 0.0}

    # (d) Crossing FP penalized exactly 2x compatible polytomy over-resolution of equal leaf size
    # Compatible 2-leaf FP: (L05, L06) over-resolves Root polytomy without crossing N02 or N03
    sub_compat_fp = SynthPhyloRunSubmission(
        dataset_id="SYNTH_CRS_TEST",
        inferred_newick="((L01,L02)C2,(L03,L04)C3,(L05,L06)C_FP)Root;",
        node_proto_forms={"Root": root_forms, "C2": n02_forms, "C3": n03_forms},
    )
    # Crossing 2-leaf FP: (L01, L03) crosses BOTH N02={L01,L02} and N03={L03,L04} (same size 2 -> same h!)
    sub_cross_fp = SynthPhyloRunSubmission(
        dataset_id="SYNTH_CRS_TEST",
        inferred_newick="((L01,L03)C_CROSS,L02,L04,L05,L06)Root;",
        node_proto_forms={"Root": root_forms},
    )
    rep_compat = evaluate_synthphylo_reconstruction(truth, sub_compat_fp)
    rep_cross = evaluate_synthphylo_reconstruction(truth, sub_cross_fp)
    assert rep_compat.comparative_reconstruction is not None
    assert rep_cross.comparative_reconstruction is not None
    assert rep_cross.comparative_reconstruction.false_clade_penalty_mass == pytest.approx(
        2.0 * rep_compat.comparative_reconstruction.false_clade_penalty_mass
    )

    # Also compare directly on same matched clade N02 + 1 compatible 2-leaf FP vs 1 crossing 2-leaf FP:
    # Compatible: N02=(L01,L02) + FP=(L05,L06) -> matches N02, 1 compatible FP (alpha=0.5)
    # Crossing:   N02=(L01,L02) + FP=(L03,L05) -> matches N02, 1 crossing FP (crosses N03={L03,L04}, alpha=1.0)
    sub_n02_compat = SynthPhyloRunSubmission(
        dataset_id="SYNTH_CRS_TEST",
        inferred_newick="((L01,L02)C2,(L05,L06)C_FP,L03,L04)Root;",
        node_proto_forms={"Root": root_forms, "C2": n02_forms},
    )
    sub_n02_cross = SynthPhyloRunSubmission(
        dataset_id="SYNTH_CRS_TEST",
        inferred_newick="((L01,L02)C2,(L03,L05)C_FP,L04,L06)Root;",
        node_proto_forms={"Root": root_forms, "C2": n02_forms},
    )
    rep_n02_compat = evaluate_synthphylo_reconstruction(truth, sub_n02_compat)
    rep_n02_cross = evaluate_synthphylo_reconstruction(truth, sub_n02_cross)
    c_nc = rep_n02_compat.comparative_reconstruction
    c_nx = rep_n02_cross.comparative_reconstruction
    assert c_nc is not None and c_nx is not None
    assert c_nx.false_clade_penalty_mass == pytest.approx(2.0 * c_nc.false_clade_penalty_mass)
    assert c_nx.subgroup_innovation_score < c_nc.subgroup_innovation_score
    assert c_nx.subgroup_topology_ceiling < c_nc.subgroup_topology_ceiling

    # (e) Pure star-tree ground truth (V*_sub empty): star submission gets Sub = Topo = 1.0
    star_truth = _make_truth_bundle(
        tree_newick="(L01:1.0,L02:1.0,L03:1.0,L04:1.0)N00;",
        proto_forms=(_make_proto_form("N00", "CONCEPT_001", ("p", "a")),),
    )
    rep_star_gt_ok = evaluate_synthphylo_reconstruction(
        star_truth,
        SynthPhyloRunSubmission(
            dataset_id="SYNTH_CRS_TEST",
            inferred_newick="(L01,L02,L03,L04)Root;",
            node_proto_forms={"Root": {"CONCEPT_001": ("p", "a")}},
        ),
    )
    rep_star_gt_fp = evaluate_synthphylo_reconstruction(
        star_truth,
        SynthPhyloRunSubmission(
            dataset_id="SYNTH_CRS_TEST",
            inferred_newick="((L01,L02)C_FP,L03,L04)Root;",
            node_proto_forms={"Root": {"CONCEPT_001": ("p", "a")}},
        ),
    )
    assert rep_star_gt_ok.comparative_reconstruction is not None
    assert rep_star_gt_ok.comparative_reconstruction.subgroup_innovation_score == pytest.approx(1.0)
    assert rep_star_gt_ok.comparative_reconstruction.subgroup_topology_ceiling == pytest.approx(1.0)
    assert rep_star_gt_fp.comparative_reconstruction is not None
    assert rep_star_gt_fp.comparative_reconstruction.false_clade_penalty_mass > 0.0
    assert rep_star_gt_fp.comparative_reconstruction.subgroup_innovation_score == pytest.approx(
        1.0 / (1.0 + rep_star_gt_fp.comparative_reconstruction.false_clade_penalty_mass)
    )


def test_loan_stratified_commuting_rule_pair_diagnostics() -> None:
    """Detect loans entering between two commuting sound laws without polluting RelOrderAcc."""
    tree_nwk = "(L01:2.0,L02:2.0,L03:2.0)N00;"
    # Inherited words on N00 -> L01 undergo two commuting rules:
    #   R01 (t=0.50): p > f   (affects CONCEPT_001: p a t -> f a t)
    #   R02 (t=1.50): k > x   (affects CONCEPT_002: k a m -> x a m, AND borrowed CONCEPT_012!)
    # Neither rule feeds or bleeds the other on inherited words!
    proto_forms = (
        _make_proto_form("N00", "CONCEPT_001", ("p", "a", "t")),
        _make_proto_form("N00", "CONCEPT_002", ("k", "a", "m")),
        _make_proto_form("N00", "CONCEPT_012", ("n", "i", "l")),
    )
    rules = (
        SynthPhyloBranchRule(
            rule_id="R01",
            branch_id="N00->L01",
            step_order=0,
            time_from_root_ky=0.50,
            rule_family="lenition",
            operation="substitute",
            dsl_projection="p > f",
            target_symbols=("p",),
            explicit_mapping={"p": "f"},
            affected_form_count=1,
        ),
        SynthPhyloBranchRule(
            rule_id="R02",
            branch_id="N00->L01",
            step_order=2,
            time_from_root_ky=1.50,
            rule_family="lenition",
            operation="substitute",
            dsl_projection="k > x",
            target_symbols=("k",),
            explicit_mapping={"k": "x"},
            affected_form_count=2,
        ),
    )
    rule_exts = (
        SynthPhyloRuleExtensionRecord(
            branch_id="N00->L01",
            rule_id="R01",
            step_order=0,
            operation="substitute",
            affected_concept_ids=("CONCEPT_001",),
            extension_triples=(("CONCEPT_001", "p", "f"),),
            citation_affected_concept_ids=("CONCEPT_001",),
            citation_extension_triples=(("CONCEPT_001", "p", "f"),),
        ),
        SynthPhyloRuleExtensionRecord(
            branch_id="N00->L01",
            rule_id="R02",
            step_order=2,
            operation="substitute",
            affected_concept_ids=("CONCEPT_002", "CONCEPT_012"),
            extension_triples=(("CONCEPT_002", "k", "x"), ("CONCEPT_012", "k", "x")),
            citation_affected_concept_ids=("CONCEPT_002", "CONCEPT_012"),
            citation_extension_triples=(
                ("CONCEPT_002", "k", "x"),
                ("CONCEPT_012", "k", "x"),
            ),
        ),
    )
    # Loan CONCEPT_012 enters at t=1.120ky as ('p','a','k') -> misses R01, undergoes R02 -> ('p','a','x')
    loan_ev = SynthPhyloSimulationEvent(
        event_id="EVT_LOAN_N00_to_L01_1_CONCEPT_012",
        branch_id="N00->L01",
        step_order=1,
        time_from_root_ky=1.120,
        event_kind="borrowing",
        donor_node_id="L02",
        affected_concept_ids=("CONCEPT_012",),
        affected_form_ids=("F_L01_CONCEPT_012_loan1",),
    )
    forms_loans = (
        SynthPhyloFormLoanTruthRow(
            form_id="F_L01_CONCEPT_012",
            raw_form_id="F_L01_CONCEPT_012_citation",
            language_id="L01",
            raw_language_id="L01",
            parameter_id="CONCEPT_012",
            is_loan=True,
            loan_event_id="EVT_LOAN_N00_to_L01_1_CONCEPT_012",
            segments=("p", "a", "x"),
        ),
    )
    truth = _make_truth_bundle(
        tree_newick=tree_nwk,
        proto_forms=proto_forms,
        rules=rules,
        rule_extensions=rule_exts,
        events=(loan_ev,),
        forms_loans=forms_loans,
    )

    inf_r1 = InferredBranchRule(
        rule_id="inf_p_f",
        parent_id="Root",
        child_id="L01",
        step_order=0,
        dsl="p > f",
        affected_form_changes=(
            RuleFormChange(concept_id="CONCEPT_001", source_segment="p", target_segment="f"),
        ),
    )
    inf_r2 = InferredBranchRule(
        rule_id="inf_k_x",
        parent_id="Root",
        child_id="L01",
        step_order=1,
        dsl="k > x",
        affected_form_changes=(
            RuleFormChange(concept_id="CONCEPT_002", source_segment="k", target_segment="x"),
            RuleFormChange(concept_id="CONCEPT_012", source_segment="k", target_segment="x"),
        ),
    )

    # 1. Concordant ordering: inf_p_f (0) < inf_k_x (1)
    rep_conc = evaluate_synthphylo_reconstruction(
        truth,
        SynthPhyloRunSubmission(
            dataset_id="SYNTH_CRS_TEST",
            inferred_newick="(L01,L02,L03)Root;",
            branch_rules=(inf_r1, inf_r2),
        ),
    )
    rc = rep_conc.rules_chronology
    # NOT folded into relative_order_precedence_accuracy!
    assert rc.interacting_pair_count == 0
    assert rc.relative_order_precedence_accuracy is None
    assert rc.loan_stratified_commuting_pair_count == 1
    assert rc.matched_loan_stratified_commuting_pair_count == 1
    assert rc.concordant_loan_stratified_commuting_pair_count == 1
    assert rc.loan_stratified_ordering_accuracy == pytest.approx(1.0)
    assert rc.loan_stratified_commuting_pairs == ("N00->L01:R01<CONCEPT_012@1.120ky<R02",)

    # 2. Discordant ordering: inf_k_x (0) < inf_p_f (1)
    rep_disc = evaluate_synthphylo_reconstruction(
        truth,
        SynthPhyloRunSubmission(
            dataset_id="SYNTH_CRS_TEST",
            inferred_newick="(L01,L02,L03)Root;",
            branch_rules=(
                inf_r2.model_copy(update={"step_order": 0}),
                inf_r1.model_copy(update={"step_order": 1}),
            ),
        ),
    )
    rd = rep_disc.rules_chronology
    assert rd.interacting_pair_count == 0
    assert rd.relative_order_precedence_accuracy is None
    assert rd.loan_stratified_commuting_pair_count == 1
    assert rd.matched_loan_stratified_commuting_pair_count == 1
    assert rd.concordant_loan_stratified_commuting_pair_count == 0
    assert rd.loan_stratified_ordering_accuracy == pytest.approx(0.0)

    # 3. Explicit adapted_tokens on ev.details works even without rule_extensions/forms_loans
    loan_ev_explicit = loan_ev.model_copy(
        update={"details": {"adapted_tokens": "p a k"}}
    )
    truth_explicit = _make_truth_bundle(
        tree_newick=tree_nwk,
        proto_forms=proto_forms,
        rules=rules,
        rule_extensions=None,
        events=(loan_ev_explicit,),
        forms_loans=(),
    )
    rep_exp = evaluate_synthphylo_reconstruction(
        truth_explicit,
        SynthPhyloRunSubmission(
            dataset_id="SYNTH_CRS_TEST",
            inferred_newick="(L01,L02,L03)Root;",
            branch_rules=(inf_r1, inf_r2),
        ),
    )
    assert rep_exp.rules_chronology.loan_stratified_commuting_pair_count == 1
    assert rep_exp.rules_chronology.loan_stratified_commuting_pairs == (
        "N00->L01:R01<CONCEPT_012@1.120ky<R02",
    )

    # 4. Negative controls: loan outside (t_a, t_b) or loan that wouldn't trigger R01 -> count == 0
    loan_no_p = loan_ev.model_copy(update={"details": {"adapted_tokens": "m a k"}})
    loan_late = loan_ev.model_copy(
        update={"time_from_root_ky": 1.80, "details": {"adapted_tokens": "p a k"}}
    )
    truth_neg = _make_truth_bundle(
        tree_newick=tree_nwk,
        proto_forms=proto_forms,
        rules=rules,
        rule_extensions=None,
        events=(loan_no_p, loan_late),
        forms_loans=(),
    )
    rep_neg = evaluate_synthphylo_reconstruction(
        truth_neg,
        SynthPhyloRunSubmission(
            dataset_id="SYNTH_CRS_TEST",
            inferred_newick="(L01,L02,L03)Root;",
            branch_rules=(inf_r1, inf_r2),
        ),
    )
    assert rep_neg.rules_chronology.loan_stratified_commuting_pair_count == 0
    assert rep_neg.rules_chronology.loan_stratified_ordering_accuracy is None


def test_cli_crs_weights_and_legacy_deserialization(tmp_path: Path) -> None:
    """Verify --crs-weights CLI flag, CRS printout, and backward-compatible JSON deserialization."""
    golden_bundle = (
        REPO_ROOT / "tests" / "fixtures" / "synthphylo_golden_001" / "SYNTH_GOLDEN_001"
    )
    from cognate_reconstruction.ingestion.synthphylo import load_synthphylo_truth_bundle

    truth = load_synthphylo_truth_bundle(golden_bundle)
    # Build minimal valid submission using solver leaf IDs from truth
    inv_map = truth.raw_to_blind_leaf_id_map
    l01 = inv_map.get("L01", "L01")
    l02 = inv_map.get("L02", "L02")
    l03 = inv_map.get("L03", "L03")
    l04 = inv_map.get("L04", "L04")
    sub = SynthPhyloRunSubmission(
        dataset_id=truth.family_id,
        inferred_newick=f"(({l01},{l02})C1,({l03},{l04})C2)Root;",
        node_proto_forms={
            "Root": {
                pf.concept_id: pf.tokens
                for pf in truth.proto_lexicons.proto_forms
                if pf.node_id == truth.proto_lexicons.root_node_id
            }
        },
    )
    sub_path = tmp_path / "sub.json"
    sub_path.write_text(sub.model_dump_json(indent=2), encoding="utf-8")

    # Text summary output with custom --crs-weights
    proc_txt = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "evaluate_synthphylo_run.py"),
            "--bundle",
            str(golden_bundle),
            "--submission",
            str(sub_path),
            "--crs-weights",
            "0.50,0.30,0.20",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Comparative Reconstruction Score" in proc_txt.stdout
    assert "CRS=" in proc_txt.stdout
    assert "gRF-Sim(T*_obs)=" in proc_txt.stdout
    assert "weights=0.50/0.30/0.20" in proc_txt.stdout

    # JSON output carries comparative_reconstruction with normalized custom weights
    proc_json = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "evaluate_synthphylo_run.py"),
            "--bundle",
            str(golden_bundle),
            "--submission",
            str(sub_path),
            "--crs-weights",
            "5,3,2",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc_json.stdout)
    crs_json = payload["report"]["comparative_reconstruction"]
    assert crs_json["weights"] == pytest.approx([0.5, 0.3, 0.2])
    assert 0.0 <= crs_json["crs"] <= 1.0

    # Invalid --crs-weights rejected cleanly by CLI
    proc_bad = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "evaluate_synthphylo_run.py"),
            "--bundle",
            str(golden_bundle),
            "--submission",
            str(sub_path),
            "--crs-weights",
            "-1,0.5,0.5",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode != 0

    # Fresh (unstripped) SynthPhyloEvalReport JSON round-trip preserves exact equality under strict=True
    rep = evaluate_synthphylo_reconstruction(truth, sub)
    roundtrip = SynthPhyloEvalReport.model_validate_json(rep.model_dump_json())
    assert roundtrip == rep

    # Strict Python-mode validation still rejects Python list for tuple fields
    from pydantic import ValidationError

    py_bad = rep.phylogeny.model_dump(mode="python")
    py_bad["contracted_zero_change_nodes"] = list(py_bad["contracted_zero_change_nodes"])
    with pytest.raises(ValidationError):
        PhylogenyRootingEvaluation.model_validate(py_bad)

    # Legacy JSON deserialization without new observable_* / comparative_reconstruction fields
    raw_dump = rep.model_dump(mode="json")
    raw_dump.pop("comparative_reconstruction", None)
    for k in (
        "observable_tree_newick",
        "contracted_zero_change_nodes",
        "observable_generalized_rf_similarity",
        "observable_rooted_splits",
        "observable_unrooted_splits",
        "observable_quartets",
    ):
        raw_dump["phylogeny"].pop(k, None)
    reloaded = SynthPhyloEvalReport.model_validate_json(json.dumps(raw_dump))
    assert reloaded.comparative_reconstruction is None
    assert reloaded.phylogeny.observable_generalized_rf_similarity == pytest.approx(
        reloaded.phylogeny.generalized_rf_similarity
    )
    assert isinstance(rep.comparative_reconstruction, ComparativeReconstructionScoreSummary)
    assert isinstance(reloaded.phylogeny, PhylogenyRootingEvaluation)


def test_review_fixes_root_fned_regime_invariance_and_loan_strat_edge_cases() -> None:
    """Cover all 4 rev-crs-cr gate findings + compressed-path witness deduplication."""
    # --- 1. root_mean_feature_ned is strictly invariant to CLI --regime under raw_tokens ---
    tree_reg = "((L01:0.5,L02:0.5)N01:0.5,(L03:0.5,L04:0.5)N02:0.5)N00;"
    pf_root = _make_proto_form(
        "N00",
        "CONCEPT_001",
        ("p", "a"),
        validity_by_view=(
            SynthPhyloViewValidity(
                regime="blind_observed__subtree_only",
                view="raw_tokens",
                validity=TargetValidity.UNDERDETERMINED,
                tie_alternatives=(("b", "a"),),
            ),
            SynthPhyloViewValidity(
                regime=OUTGROUP_ORACLE_REGIME,
                view="raw_tokens",
                validity=TargetValidity.VALIDATED,
            ),
        ),
    )
    truth_reg = _make_truth_bundle(
        tree_newick=tree_reg,
        proto_forms=(
            pf_root,
            _make_proto_form("N01", "CONCEPT_001", ("f", "a")),
            _make_proto_form("N02", "CONCEPT_001", ("b", "a")),
        ),
    )
    # Solver predicts ('b', 'a'): exact under subtree_only tie, non-zero FNED under outgroup oracle!
    sub_reg = SynthPhyloRunSubmission(
        dataset_id="SYNTH_CRS_TEST",
        inferred_newick="((L01,L02)C1,(L03,L04)C2)Root;",
        node_proto_forms={
            "Root": {"CONCEPT_001": ("b", "a")},
            "C1": {"CONCEPT_001": ("f", "a")},
            "C2": {"CONCEPT_001": ("b", "a")},
        },
    )
    rep_sub = evaluate_synthphylo_reconstruction(
        truth_reg, sub_reg, regime="blind_observed__subtree_only", view="raw_tokens"
    )
    rep_out = evaluate_synthphylo_reconstruction(
        truth_reg, sub_reg, regime=OUTGROUP_ORACLE_REGIME, view="raw_tokens"
    )
    assert rep_sub.comparative_reconstruction is not None
    assert rep_out.comparative_reconstruction is not None
    assert rep_sub.comparative_reconstruction.root_mean_feature_ned is not None
    assert rep_sub.comparative_reconstruction.root_mean_feature_ned > 0.0
    assert rep_sub.comparative_reconstruction.root_mean_feature_ned == pytest.approx(
        rep_out.comparative_reconstruction.root_mean_feature_ned
    )

    # --- 2. Internal-branch loan isolation: descendant leaf form must NOT pollute internal node ---
    tree_int = "((L01:1.0,L02:1.0)N01:1.0,L03:2.0)N00;"
    truth_int = _make_truth_bundle(
        tree_newick=tree_int,
        proto_forms=(
            _make_proto_form("N00", "CONCEPT_001", ("d", "a")),
            _make_proto_form("N00", "CONCEPT_002", ("m", "a")),
            # N01 borrowed CONCEPT_002 as ('k','a','t','i') — NO 'd', so R_N01_a (d>r) would NOT apply!
            _make_proto_form("N01", "CONCEPT_001", ("r", "a")),
            _make_proto_form("N01", "CONCEPT_002", ("k", "a", "t", "i")),
        ),
        rules=(
            SynthPhyloBranchRule(
                rule_id="R_N01_a",
                branch_id="N00->N01",
                step_order=0,
                time_from_root_ky=0.30,
                rule_family="lenition",
                operation="substitute",
                dsl_projection="d > r",
                target_symbols=("d",),
                explicit_mapping={"d": "r"},
                affected_form_count=1,
            ),
            SynthPhyloBranchRule(
                rule_id="R_L01_b",
                branch_id="N01->L01",
                step_order=0,
                time_from_root_ky=1.50,
                rule_family="palatalization",
                operation="substitute",
                dsl_projection="t > tʃ / _ i",
                target_symbols=("t",),
                explicit_mapping={"t": "tʃ"},
                affected_form_count=1,
            ),
            SynthPhyloBranchRule(
                rule_id="R_L02_b",
                branch_id="N01->L02",
                step_order=0,
                time_from_root_ky=1.50,
                rule_family="lenition",
                operation="substitute",
                dsl_projection="t > d",
                target_symbols=("t",),
                explicit_mapping={"t": "d"},
                affected_form_count=1,
            ),
        ),
        rule_extensions=(
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->N01",
                rule_id="R_N01_a",
                step_order=0,
                operation="substitute",
                affected_concept_ids=("CONCEPT_001",),
                extension_triples=(("CONCEPT_001", "d", "r"),),
                citation_affected_concept_ids=("CONCEPT_001",),
                citation_extension_triples=(("CONCEPT_001", "d", "r"),),
            ),
            SynthPhyloRuleExtensionRecord(
                branch_id="N01->L01",
                rule_id="R_L01_b",
                step_order=0,
                operation="substitute",
                affected_concept_ids=("CONCEPT_002",),
                extension_triples=(("CONCEPT_002", "t", "tʃ"),),
                citation_affected_concept_ids=("CONCEPT_002",),
                citation_extension_triples=(("CONCEPT_002", "t", "tʃ"),),
            ),
            SynthPhyloRuleExtensionRecord(
                branch_id="N01->L02",
                rule_id="R_L02_b",
                step_order=0,
                operation="substitute",
                affected_concept_ids=("CONCEPT_002",),
                extension_triples=(("CONCEPT_002", "t", "d"),),
                citation_affected_concept_ids=("CONCEPT_002",),
                citation_extension_triples=(("CONCEPT_002", "t", "d"),),
            ),
        ),
        events=(
            SynthPhyloSimulationEvent(
                event_id="EVT_LOAN_N00_N01_C2",
                branch_id="N00->N01",
                step_order=1,
                time_from_root_ky=0.80,
                event_kind="borrowing",
                donor_node_id="L03",
                affected_concept_ids=("CONCEPT_002",),
                affected_form_ids=("F_N01_CONCEPT_002_loan",),
            ),
        ),
        # Descendant leaf L02 inherits loan_event_id and later turns t>d -> ('k','a','d','i')!
        forms_loans=(
            SynthPhyloFormLoanTruthRow(
                form_id="F_L01_C2",
                raw_form_id="F_L01_C2",
                language_id="L01",
                raw_language_id="L01",
                parameter_id="CONCEPT_002",
                is_loan=True,
                loan_event_id="EVT_LOAN_N00_N01_C2",
                segments=("k", "a", "tʃ", "i"),
            ),
            SynthPhyloFormLoanTruthRow(
                form_id="F_L02_C2",
                raw_form_id="F_L02_C2",
                language_id="L02",
                raw_language_id="L02",
                parameter_id="CONCEPT_002",
                is_loan=True,
                loan_event_id="EVT_LOAN_N00_N01_C2",
                segments=("k", "a", "d", "i"),
            ),
        ),
    )
    rep_int_star = evaluate_synthphylo_reconstruction(
        truth_int,
        SynthPhyloRunSubmission(
            dataset_id="SYNTH_CRS_TEST",
            inferred_newick="(L01,L02,L03)Root;",
        ),
    )
    assert rep_int_star.rules_chronology.loan_stratified_commuting_pair_count == 0

    # --- 3. Post-loan rule entry-form reversal prevents false counterfactual r_a hits ---
    # Loan entered ending in long 'uː' ('k','a','w','uː') -> would NOT undergo r_a ('u > Ø / _ #')!
    # Post-loan rule r_short ('uː > u') turned it into ('k','a','w','u') and r_b ('k > x') turned it into ('x','a','w','u').
    truth_post_rule = _make_truth_bundle(
        tree_newick="(L01:2.0,L02:2.0,L03:2.0)N00;",
        proto_forms=(
            _make_proto_form("N00", "CONCEPT_001", ("p", "a", "t", "u")),
            _make_proto_form("N00", "CONCEPT_002", ("s", "oː")),
            _make_proto_form("N00", "CONCEPT_003", ("m", "i")),
        ),
        rules=(
            SynthPhyloBranchRule(
                rule_id="R_apocope",
                branch_id="N00->L01",
                step_order=0,
                time_from_root_ky=0.40,
                rule_family="deletion",
                operation="delete",
                dsl_projection="u > Ø / _ #",
                target_symbols=("u",),
                affected_form_count=1,
            ),
            SynthPhyloBranchRule(
                rule_id="R_shorten",
                branch_id="N00->L01",
                step_order=2,
                time_from_root_ky=1.20,
                rule_family="shortening",
                operation="substitute",
                dsl_projection="uː > u",
                target_symbols=("uː",),
                explicit_mapping={"uː": "u"},
                affected_form_count=1,
            ),
            SynthPhyloBranchRule(
                rule_id="R_lenite",
                branch_id="N00->L01",
                step_order=3,
                time_from_root_ky=1.60,
                rule_family="lenition",
                operation="substitute",
                dsl_projection="k > x",
                target_symbols=("k",),
                explicit_mapping={"k": "x"},
                affected_form_count=1,
            ),
        ),
        rule_extensions=(
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->L01",
                rule_id="R_apocope",
                step_order=0,
                operation="delete",
                affected_concept_ids=("CONCEPT_001",),
                extension_triples=(("CONCEPT_001", "u", "Ø"),),
                citation_affected_concept_ids=("CONCEPT_001",),
                citation_extension_triples=(("CONCEPT_001", "u", "Ø"),),
            ),
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->L01",
                rule_id="R_shorten",
                step_order=2,
                operation="substitute",
                affected_concept_ids=("CONCEPT_003",),
                extension_triples=(("CONCEPT_003", "uː", "u"),),
                citation_affected_concept_ids=("CONCEPT_003",),
                citation_extension_triples=(("CONCEPT_003", "uː", "u"),),
            ),
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->L01",
                rule_id="R_lenite",
                step_order=3,
                operation="substitute",
                affected_concept_ids=("CONCEPT_003",),
                extension_triples=(("CONCEPT_003", "k", "x"),),
                citation_affected_concept_ids=("CONCEPT_003",),
                citation_extension_triples=(("CONCEPT_003", "k", "x"),),
            ),
        ),
        events=(
            SynthPhyloSimulationEvent(
                event_id="EVT_LOAN_POST",
                branch_id="N00->L01",
                step_order=1,
                time_from_root_ky=0.80,
                event_kind="borrowing",
                donor_node_id="L02",
                affected_concept_ids=("CONCEPT_003",),
                affected_form_ids=("F_L01_C3",),
            ),
        ),
        forms_loans=(
            SynthPhyloFormLoanTruthRow(
                form_id="F_L01_C3",
                raw_form_id="F_L01_C3",
                language_id="L01",
                raw_language_id="L01",
                parameter_id="CONCEPT_003",
                is_loan=True,
                loan_event_id="EVT_LOAN_POST",
                segments=("x", "a", "w", "u"),
            ),
        ),
    )
    rep_post = evaluate_synthphylo_reconstruction(
        truth_post_rule,
        SynthPhyloRunSubmission(
            dataset_id="SYNTH_CRS_TEST",
            inferred_newick="(L01,L02,L03)Root;",
        ),
    )
    assert rep_post.rules_chronology.loan_stratified_commuting_pair_count == 0

    # --- 4. Downstream compressed-path overwrite + exact rule_extensions guard + witness deduplication ---
    # Shared internal branch N00->N01 has R01 (p>f, t=0.2), loan C2 ('p','a','k', t=0.5), R02 (k>x, t=0.8).
    # Plus downstream N01->L01 has R03 (t>s, t=1.6) with exact rule_extensions NOT affecting C2
    # (and a downstream re-borrowing of C2 on N01->L01 at t=1.2).
    # Under a star tree compressing N00->N01 into BOTH Root->L01 and Root->L02:
    # - (R01, R02) on N00->N01 must be reported ONCE (deduplicated across Root->L01 and Root->L02!).
    # - (R01, R03) must NOT be falsely reported despite N00->N01 loan having 't' (overwritten + exact ext!).
    truth_comp = _make_truth_bundle(
        tree_newick="((L01:1.0,L02:1.0)N01:1.0,L03:2.0)N00;",
        proto_forms=(
            _make_proto_form("N00", "CONCEPT_001", ("p", "a")),
            _make_proto_form("N00", "CONCEPT_002", ("m", "i")),
            _make_proto_form("N00", "CONCEPT_003", ("t", "u")),
            _make_proto_form("N01", "CONCEPT_001", ("f", "a")),
            _make_proto_form("N01", "CONCEPT_002", ("p", "a", "x", "t")),
            _make_proto_form("N01", "CONCEPT_003", ("t", "u")),
        ),
        rules=(
            SynthPhyloBranchRule(
                rule_id="R01",
                branch_id="N00->N01",
                step_order=0,
                time_from_root_ky=0.20,
                rule_family="lenition",
                operation="substitute",
                dsl_projection="p > f",
                target_symbols=("p",),
                explicit_mapping={"p": "f"},
                affected_form_count=1,
            ),
            SynthPhyloBranchRule(
                rule_id="R02",
                branch_id="N00->N01",
                step_order=2,
                time_from_root_ky=0.80,
                rule_family="lenition",
                operation="substitute",
                dsl_projection="k > x",
                target_symbols=("k",),
                explicit_mapping={"k": "x"},
                affected_form_count=1,
            ),
            SynthPhyloBranchRule(
                rule_id="R03",
                branch_id="N01->L01",
                step_order=1,
                time_from_root_ky=1.60,
                rule_family="lenition",
                operation="substitute",
                dsl_projection="t > s",
                target_symbols=("t",),
                explicit_mapping={"t": "s"},
                affected_form_count=1,
            ),
        ),
        rule_extensions=(
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->N01",
                rule_id="R01",
                step_order=0,
                operation="substitute",
                affected_concept_ids=("CONCEPT_001",),
                extension_triples=(("CONCEPT_001", "p", "f"),),
                citation_affected_concept_ids=("CONCEPT_001",),
                citation_extension_triples=(("CONCEPT_001", "p", "f"),),
            ),
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->N01",
                rule_id="R02",
                step_order=2,
                operation="substitute",
                affected_concept_ids=("CONCEPT_002",),
                extension_triples=(("CONCEPT_002", "k", "x"),),
                citation_affected_concept_ids=("CONCEPT_002",),
                citation_extension_triples=(("CONCEPT_002", "k", "x"),),
            ),
            SynthPhyloRuleExtensionRecord(
                branch_id="N01->L01",
                rule_id="R03",
                step_order=1,
                operation="substitute",
                affected_concept_ids=("CONCEPT_003",),
                extension_triples=(("CONCEPT_003", "t", "s"),),
                citation_affected_concept_ids=("CONCEPT_003",),
                citation_extension_triples=(("CONCEPT_003", "t", "s"),),
            ),
        ),
        events=(
            SynthPhyloSimulationEvent(
                event_id="EVT_LOAN_N01_C2",
                branch_id="N00->N01",
                step_order=1,
                time_from_root_ky=0.50,
                event_kind="borrowing",
                donor_node_id="L03",
                affected_concept_ids=("CONCEPT_002",),
                affected_form_ids=("F_N01_C2_loan",),
            ),
            SynthPhyloSimulationEvent(
                event_id="EVT_LOAN_L01_C2_OVERWRITE",
                branch_id="N01->L01",
                step_order=0,
                time_from_root_ky=1.20,
                event_kind="borrowing",
                donor_node_id="L03",
                affected_concept_ids=("CONCEPT_002",),
                affected_form_ids=("F_L01_C2_loan2",),
                details={"adapted_tokens": "m o l"},
            ),
        ),
    )
    rep_comp_star = evaluate_synthphylo_reconstruction(
        truth_comp,
        SynthPhyloRunSubmission(
            dataset_id="SYNTH_CRS_TEST",
            inferred_newick="(L01,L02,L03)Root;",
        ),
    )
    rc_comp = rep_comp_star.rules_chronology
    assert rc_comp.loan_stratified_commuting_pair_count == 1
    assert rc_comp.loan_stratified_commuting_pairs == (
        "N00->N01:R01<CONCEPT_002@0.500ky<R02",
    )
