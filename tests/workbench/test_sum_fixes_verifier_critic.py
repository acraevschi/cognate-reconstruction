"""Unit and historical-checkpoint replay tests for Worker 3 (Chronology, Verifier & Substance Critic)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.providers.litellm_provider import (
    _prepare_gemini_tool_parameters,
)
from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    WorkspaceCascadeRulePreviewSpec,
    WorkspaceTestRuleCascadeArgs,
    WorkspaceTestSoundLawArgs,
    edit_branch_rules,
    workspace_test_rule_cascade,
    workspace_test_sound_law,
)
from cognate_reconstruction.agent.tools.topology_tools import OrderedSoundRuleSpec
from cognate_reconstruction.evaluation.substance_critic import (
    _build_engine_for_workspace,
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.forward.verifier import (
    verify_branch_derivation,
    verify_family_derivation,
)
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassFileSpec,
    PhonemeEntrySpec,
)
from cognate_reconstruction.schemas.rules import AnomalyReport, AnomalyType
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    BorrowingAnnotation,
    CognateClusterState,
    MorphemePatternRule,
    NodeProtoLexiconState,
)
from cognate_reconstruction.traversal.checkpoint import (
    FamilyCheckpoint,
    WorkspaceSessionCheckpoint,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs" / "bench_muse_diverse"


def _make_ws(
    dataset_id: str,
    taxa: tuple[str, ...],
    concept_forms: dict[str, dict[str, tuple[str, ...]]],
    *,
    newick: str | None = None,
    cognate_clusters: dict[str, list[list[str]]] | None = None,
    leaf_phoneme_classes: PhonemeClassFileSpec | None = None,
) -> FamilyWorkspace:
    concepts_list = sorted(concept_forms.keys())
    pad_idx = 1
    while len(concepts_list) < 10:
        cand = f"PAD_{pad_idx:02d}"
        if cand not in concepts_list:
            concepts_list.append(cand)
        pad_idx += 1
    concepts = tuple(concepts_list)
    forms: list[InputForm] = []
    for cid in sorted(concept_forms.keys()):
        for tid in taxa:
            segs = concept_forms[cid].get(tid)
            if segs is not None:
                forms.append(
                    InputForm(
                        form_id=f"F_{tid}_{cid}",
                        taxon_id=tid,
                        concept_id=cid,
                        segments=segs,
                    )
                )
    priors = (
        PartialStructuredPriors(
            initial_tree_newick=newick,
            cognate_clusters=cognate_clusters or {},
        )
        if (newick is not None or cognate_clusters)
        else None
    )
    return FamilyWorkspace(
        WordlistInput(
            dataset_id=dataset_id,
            taxa=tuple(TaxonSpec(taxon_id=t) for t in taxa),
            concept_ids=concepts,
            forms=tuple(forms),
            partial_priors=priors,
            leaf_phoneme_classes=leaf_phoneme_classes,
        )
    )


def _commit_protos(
    ws: FamilyWorkspace,
    protos_by_node: dict[str, dict[str, tuple[str, ...]]],
    *,
    anomalies_by_node: dict[str, tuple[AnomalyReport, ...]] | None = None,
    source_clusters_by_node: dict[str, dict[str, str]] | None = None,
) -> None:
    total_c = len(ws.wordlist_input.concept_ids)
    anom_map = anomalies_by_node or {}
    sc_map = source_clusters_by_node or {}

    def _delta(snap: Any, _alloc: Any) -> dict[str, Any]:
        lex = dict(snap.node_proto_lexicons)
        for nid, pforms in protos_by_node.items():
            lex[nid] = NodeProtoLexiconState(
                node_id=nid,
                committed_at_rev=snap.rev + 1,
                proto_forms_by_concept=dict(pforms),
                source_cluster_by_concept=dict(sc_map.get(nid, {})),
                anomalies=anom_map.get(nid, ()),
                reconstructed_concept_count=len(pforms),
                total_target_concepts=total_c,
                unaccounted_column_rate=0.0,
                status="draft",
            )
        return {"node_proto_lexicons": lex}

    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Seed test proto-lexicons directly for deterministic unit testing.",
        _delta,
    )


def _load_checkpoint_ws(run_name: str) -> FamilyWorkspace:
    run_dir = RUNS_DIR / run_name
    cp_path = run_dir / "checkpoint.json"
    if not cp_path.exists():
        cp_path = run_dir / "workspace_checkpoint.json"
    if not cp_path.exists():
        pytest.skip(f"Historical checkpoint not available at {cp_path}")
    raw = cp_path.read_text(encoding="utf-8")
    try:
        sess = FamilyCheckpoint.model_validate_json(raw).workspace_session
    except Exception:
        sess = WorkspaceSessionCheckpoint.model_validate_json(raw)
    assert sess is not None
    return FamilyWorkspace.from_checkpoint_state(
        sess.wordlist_input,
        latest_snapshot=sess.latest_snapshot,
        delta_journal=sess.delta_journal,
        id_counters=sess.id_counters,
        stored_node_hypotheses=sess.stored_node_hypotheses,
        units_v3_id_maps=sess.units_v3_id_maps,
    )


# ============================================================================
# 1. verify_family_derivation: round-robin leaf_attributions, stress & e2e tracking
# ============================================================================


def test_verify_family_round_robin_leaf_attributions_and_branch_counts() -> None:
    """Round-robin stratified sampling prevents L01 from monopolizing max_residuals=15."""
    taxa = ("L01", "L02", "L03", "L04")
    concept_forms: dict[str, dict[str, tuple[str, ...]]] = {}
    root_protos: dict[str, tuple[str, ...]] = {}
    for idx in range(1, 21):
        cid = f"C{idx:02d}"
        root_protos[cid] = ("p", "a", "t", "a")
        # All 4 leaves mismatch on all 20 concepts (L01 would previously take all 15 slots).
        concept_forms[cid] = {
            "L01": ("b", "a", "t", "a") if idx <= 18 else ("b", "o", "d", "o"),
            "L02": ("p", "o", "t", "a"),
            "L03": ("p", "a", "d", "a"),
            "L04": ("f", "a", "t", "a"),
        }
    ws = _make_ws(
        "rr_fam",
        taxa,
        concept_forms,
        cognate_clusters={
            f"cg{idx}": tuple(f"F_{t}_C{idx:02d}" for t in taxa)
            for idx in range(1, 21)
        },
    )
    _commit_protos(ws, {"Root": root_protos})

    fam = verify_family_derivation(ws, failures_only=True, max_residuals=15)
    assert fam.end_to_end_residual_count == 80
    assert len(fam.leaf_attributions) == 15
    represented = {a.leaf_id for a in fam.leaf_attributions}
    assert represented == {"L01", "L02", "L03", "L04"}
    # Each leaf gets 3 or 4 slots in 15-item round-robin (never 15 for L01!).
    for lid in taxa:
        cnt = sum(1 for a in fam.leaf_attributions if a.leaf_id == lid)
        assert 3 <= cnt <= 4
    # Worst feature_ned on L01 (C19/C20: muki vs pata) comes first for L01.
    l01_first = next(a for a in fam.leaf_attributions if a.leaf_id == "L01")
    assert l01_first.concept_id in {"C19", "C20"}
    assert sum(fam.residuals_by_first_diverging_branch.values()) == 80
    assert set(fam.residuals_by_first_diverging_branch.keys()) == {
        f"Root->{lid}" for lid in taxa
    }


def test_verify_family_stress_adjustment_and_intermediate_first_diverging_branch() -> None:
    """Ignore stress-only intermediate divergence when cur_segs has no stress and no STRESS rule ran."""
    concept_forms = {
        "C1": {"L1": ("p", "ˈa", "t", "a"), "L2": ("p", "ˈa", "t", "a"), "L3": ("p", "a", "t", "a")},
        "C2": {"L1": ("k", "ˈa", "l", "u"), "L2": ("k", "ˈa", "l", "u"), "L3": ("k", "a", "l", "u")},
        "C3": {"L1": ("m", "ˈa", "n", "i"), "L2": ("m", "ˈa", "n", "o"), "L3": ("m", "a", "n", "i")},
        "C4": {"L1": ("t", "ˈo", "r", "a"), "L2": ("t", "ˈo", "r", "a"), "L3": ("t", "o", "r", "a")},
    }
    ws = _make_ws(
        "fam_stress_div",
        ("L1", "L2", "L3"),
        concept_forms,
        newick="((L1,L2)Proto_S,L3)Root;",
    )
    # Root is unstressed; Proto_S has stress transcribed; L2 diverges segmentally on C3 (i -> o).
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("k", "a", "l", "u"),
                "C3": ("m", "a", "n", "i"),
                "C4": ("t", "o", "r", "a"),
            },
            "Proto_S": {
                "C1": ("p", "ˈa", "t", "a"),
                "C2": ("k", "ˈa", "l", "u"),
                "C3": ("m", "ˈa", "n", "i"),
                "C4": ("t", "ˈo", "r", "a"),
            },
        },
    )

    fam = verify_family_derivation(ws, failures_only=True, max_residuals=20)
    # L3 passes 4/4; L1 has 4 stress-only residuals; L2 has 3 stress-only + 1 real segmental residual (C3).
    assert fam.evaluated_leaf_pairs == 12
    assert fam.end_to_end_exact_match_count == 4
    assert fam.stress_only_residual_count == 7
    assert fam.segmental_end_to_end_exact_match_rate == pytest.approx(11 / 12, abs=1e-5)

    # C3 on L2 matches Proto_S segmentally -> first_diverging_branch MUST be Proto_S->L2 (NOT Root->Proto_S!).
    c3_l2 = next(a for a in fam.leaf_attributions if a.leaf_id == "L2" and a.concept_id == "C3")
    assert c3_l2.first_diverging_branch == "Proto_S->L2"
    assert "Root->Proto_S" not in fam.residuals_by_first_diverging_branch


def test_verify_family_e2e_vacuous_rule_ids_and_advisory() -> None:
    """Detect daughter rules that fire locally on stale clade proto-lexicon but 0 times e2e from Root."""
    concept_forms = {
        "C1": {"L1": ("p", "e", "t", "a"), "L2": ("p", "e", "t", "a"), "L3": ("p", "i", "t", "a")},
        "C2": {"L1": ("k", "e", "n", "a"), "L2": ("k", "e", "n", "a"), "L3": ("k", "i", "n", "a")},
        "C3": {"L1": ("m", "e", "l", "a"), "L2": ("m", "e", "l", "a"), "L3": ("m", "i", "l", "a")},
        "C4": {"L1": ("s", "a", "r", "a"), "L2": ("s", "a", "r", "a"), "L3": ("s", "a", "r", "a")},
    }
    ws = _make_ws(
        "e2e_vac_test",
        ("L1", "L2", "L3"),
        concept_forms,
        newick="((L1,L2)Proto_C,L3)Root;",
    )
    # Root->Proto_C unconditionally lowers i > e, yet Proto_C's committed proto-lexicon is stale with 'i'.
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Unconditional i > e lowering on clade trunk Root->Proto_C.",
            parent_id="Root",
            child_id="Proto_C",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Lower all i to e.", rule_id="c1", dsl="i > e / _"),),
        ),
        ws,
        "e1",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Daughter rule i > e on Proto_C->L1 (redundant e2e).",
            parent_id="Proto_C",
            child_id="L1",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Lower i to e in L1.", rule_id="d1", dsl="i > e / _"),),
        ),
        ws,
        "e2",
    )
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("p", "i", "t", "a"),
                "C2": ("k", "i", "n", "a"),
                "C3": ("m", "i", "l", "a"),
                "C4": ("s", "a", "r", "a"),
            },
            "Proto_C": {
                "C1": ("p", "i", "t", "a"),
                "C2": ("k", "i", "n", "a"),
                "C3": ("m", "i", "l", "a"),
                "C4": ("s", "a", "r", "a"),
            },
        },
    )

    fam = verify_family_derivation(ws)
    rollup_l1 = next(r for r in fam.branch_rollups if r.edge_key == "Proto_C->L1")
    assert rollup_l1.vacuous_rule_ids == ()
    assert rollup_l1.e2e_vacuous_rule_ids == ("d1",)
    assert any("e2e_vacuous_rule:" in adv and "d1" in adv for adv in fam.advisories)


# ============================================================================
# 2. verify_branch_derivation: stress gating, prioritization, clusters, eligible, live hook
# ============================================================================


def test_branch_stress_prioritization_gating_clusters_eligible_and_live_hook() -> None:
    """Verify stress-only prioritization, prefix/suffix clustering, eligible_form_count, and live fit hook."""
    # 1. Unstressed parent -> stressed child with 18 stress-only + 4 real segmental (-as -> -aː) across varying lengths.
    concept_forms: dict[str, dict[str, tuple[str, ...]]] = {}
    root_protos: dict[str, tuple[str, ...]] = {}
    # 18 pure stress-only concepts (sorted first: C01..C18; odd ones have 'a' before 'n' -> 'ã' after rule)
    for i in range(1, 19):
        cid = f"C{i:02d}"
        if i % 2 == 0:
            root_protos[cid] = ("p", "a", "t", "a")
            concept_forms[cid] = {"L1": ("p", "ˈa", "t", "a"), "L2": ("p", "a", "t", "a")}
        else:
            root_protos[cid] = ("k", "a", "n", "a")
            concept_forms[cid] = {"L1": ("k", "ˈã", "n", "a"), "L2": ("k", "a", "n", "a")}
    # 4 real segmental residuals with varying lengths (5->4, 6->5, 7->6, 8->7), all ending in -as -> -aː
    seg_cases = [
        ("C19", ("p", "a", "t", "a", "s"), ("p", "ˈa", "t", "aː")),
        ("C20", ("m", "a", "l", "a", "t", "a", "s"), ("m", "ˈa", "l", "a", "t", "aː")),
        ("C21", ("w", "u", "r", "a", "t", "a", "s"), ("w", "ˈu", "r", "a", "t", "aː")),
        ("C22", ("k", "a", "r", "a", "m", "a", "t", "a", "s"), ("k", "ˈa", "r", "a", "m", "a", "t", "aː")),
    ]
    for cid, p_segs, l1_segs in seg_cases:
        root_protos[cid] = p_segs
        concept_forms[cid] = {"L1": l1_segs, "L2": p_segs}

    ws = _make_ws("br_stress_prio", ("L1", "L2"), concept_forms)
    _commit_protos(ws, {"Root": root_protos})
    # Add a conditioned rule a > ã / _ n so only forms with 'a' before 'n' are eligible (9 forms),
    # while ALL 22 forms have 'a' (target_present_form_count == 22)!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Conditioned nasalization before n to verify eligible_form_count vs target_present.",
            parent_id="Root",
            child_id="L1",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Nasalize a before n.", rule_id="r_nas", dsl="a > ã / _ n"),),
        ),
        ws,
        "edit-nas",
    )

    recorded_live: list[tuple[int, str, float]] = []
    ws.record_live_branch_fit = lambda rev, ek, rate: recorded_live.append((rev, ek, rate))  # type: ignore[attr-defined]

    br = verify_branch_derivation(ws, "Root", "L1", failures_only=True, max_residuals=10)
    # Segmental residuals C19..C22 MUST appear FIRST in entries ahead of C01..C18 stress-only!
    first_four_cids = [e.concept_id for e in br.entries[:4]]
    assert first_four_cids == ["C19", "C20", "C21", "C22"]
    # Pure stress-only items excluded from clusters, and all 4 unequal-length -as -> -aː collapse into 1 suffix cluster!
    assert len(br.recurring_residual_clusters) == 1
    assert br.recurring_residual_clusters[0].cluster_key == "suffix:as->aː"
    assert br.recurring_residual_clusters[0].count == 4
    # unassigned_leaf_stress fires because parent_has_stress=False
    assert any("unassigned_leaf_stress:" in a for a in br.advisories)
    # eligible_form_count excludes CONTEXT_MISMATCH (only 9 'a' before 'n'), target_present_form_count == 22!
    st = br.rule_stats[0]
    assert st.eligible_form_count == 9
    assert st.target_present_form_count == 22
    # Live fit hook was called with stress-adjusted eff_exact_rate (18/22)
    assert len(recorded_live) == 1
    assert recorded_live[0][1] == "Root->L1"
    assert recorded_live[0][2] == pytest.approx(18 / 22, abs=1e-5)

    # Filtered concept_ids probe MUST NOT clobber the live branch fit cache!
    recorded_live.clear()
    verify_branch_derivation(ws, "Root", "L1", concept_ids=("C01",))
    assert recorded_live == []

    # 2. Gate unassigned_leaf_stress advisory on not parent_has_stress:
    # When parent HAS explicit stress on some forms, an unstressed parent form vs stressed leaf MUST NOT emit it.
    ws_ps = _make_ws(
        "parent_has_stress_gate",
        ("L1", "L2"),
        {
            "C1": {"L1": ("p", "ˈa", "t", "a"), "L2": ("p", "ˈa", "t", "a")},
            "C2": {"L1": ("k", "ˈa", "n", "a"), "L2": ("k", "ˈa", "n", "a")},
            "C3": {"L1": ("m", "ˈi", "a"), "L2": ("m", "i", "a")},
        },
    )
    _commit_protos(
        ws_ps,
        {
            "Root": {
                "C1": ("p", "ˈa", "t", "a"),
                "C2": ("k", "ˈa", "n", "a"),
                "C3": ("m", "i", "a"),  # unstressed single item while parent_has_stress=True
            }
        },
    )
    br_ps = verify_branch_derivation(ws_ps, "Root", "L1")
    assert br_ps.stress_only_residual_count == 1
    assert not any("unassigned_leaf_stress:" in a for a in br_ps.advisories)
    # Parity in verify_family_derivation: when Root carries explicit stress, C3 is NOT counted as stress_only_residual_count.
    fam_ps = verify_family_derivation(ws_ps)
    assert fam_ps.stress_only_residual_count == 0


# ============================================================================
# 3. _detect_ordering_swaps: stress-adjusted, swap-to-vacuous guard, non-adjacent isolation
# ============================================================================


def test_ordering_swaps_stress_adjusted_and_swap_to_vacuous_guard() -> None:
    """Verify stress-adjusted swap delta AND swap-to-vacuous guard (no Check 5b reorder trap)."""
    # Part A: Unstressed parent -> stressed polysyllabic leaf; [u>i/_CV, i>u/_CV] needs swap to [i>u, u>i].
    concept_forms = {
        "C1": {"L1": ("p", "ˈi", "t", "a"), "L2": ("p", "u", "t", "a")},
        "C2": {"L1": ("k", "ˈi", "l", "a"), "L2": ("k", "u", "l", "a")},
        "C3": {"L1": ("m", "ˈi", "n", "a"), "L2": ("m", "u", "n", "a")},
        "C4": {"L1": ("t", "ˈu", "p", "a"), "L2": ("t", "i", "p", "a")},
    }
    ws = _make_ws("swap_stress_adj", ("L1", "L2"), concept_forms)
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("p", "u", "t", "a"),
                "C2": ("k", "u", "l", "a"),
                "C3": ("m", "u", "n", "a"),
                "C4": ("t", "i", "p", "a"),
            }
        },
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install feeding/bleeding vowel rules in wrong order on unstressed->stressed branch.",
            parent_id="Root",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Raise u to i before CV.", rule_id="rA", dsl="u > i / _ C V"),
                OrderedSoundRuleSpec(rationale="Back i to u before CV.", rule_id="rB", dsl="i > u / _ C V"),
            ),
        ),
        ws,
        "sw-1",
    )
    br = verify_branch_derivation(ws, "Root", "L1")
    assert len(br.ordering_diagnostics) == 1
    diag = br.ordering_diagnostics[0]
    # All 4 forms are polysyllabic stressed; under raw exactness delta would be 0, under stress-adjusted it is +2 (1 -> 3)!
    assert diag.current_exact_matches == 1
    assert diag.swapped_exact_matches == 3
    assert diag.exact_match_delta == 2
    assert set(diag.improved_concept_ids) == {"C1", "C2", "C3"}
    assert diag.causes_vacuous_rule_ids == ()

    # Part B: Swap-to-vacuous trap (run3_v2 Proto_BC->Proto_B reproduction):
    # r_bad (u > y / k _) hurts C1, while r_bleed (k > q / _) bleeds r_bad to 0 applications when moved before r_bad!
    ws_vac = _make_ws(
        "swap_to_vacuous",
        ("L1", "L2"),
        {
            "C1": {"L1": ("q", "u", "t", "a"), "L2": ("k", "u", "t", "a")},
            "C2": {"L1": ("q", "a", "t", "a"), "L2": ("k", "a", "t", "a")},
            "C3": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a")},
            "C4": {"L1": ("m", "a", "n", "a"), "L2": ("m", "a", "n", "a")},
        },
    )
    _commit_protos(
        ws_vac,
        {
            "Root": {
                "C1": ("k", "u", "t", "a"),
                "C2": ("k", "a", "t", "a"),
                "C3": ("p", "a", "t", "a"),
                "C4": ("m", "a", "n", "a"),
            }
        },
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install over-applying r_bad before r_bleed that bleeds r_bad to 0 applications.",
            parent_id="Root",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Over-applying fronting rule.", rule_id="r_bad", dsl="u > y / k _"),
                OrderedSoundRuleSpec(rationale="Velar uvularization.", rule_id="r_bleed", dsl="k > q / _"),
            ),
        ),
        ws_vac,
        "sw-vac",
    )
    br_vac = verify_branch_derivation(ws_vac, "Root", "L1")
    assert len(br_vac.ordering_diagnostics) == 1
    d_vac = br_vac.ordering_diagnostics[0]
    assert d_vac.exact_match_delta == 1
    assert d_vac.causes_vacuous_rule_ids == ("r_bad",)
    assert "remove or refine" in d_vac.summary.lower()
    assert "instead of reordering" in d_vac.summary.lower()

    fam_vac = verify_family_derivation(ws_vac)
    l1_rollup = next(r for r in fam_vac.branch_rollups if r.edge_key == "Root->L1")
    assert l1_rollup.beneficial_swap_count == 0

    rep_vac = evaluate_real_run_substance_v2(ws_vac)
    # NO Check 5b action='reorder' blocker!
    reorder_blocks = [
        f
        for f in rep_vac.findings
        if f.check_kind == "chronology_ordering_inconsistency"
        and "reorder" in f.remediation.lower()
    ]
    assert reorder_blocks == []
    # Check 4 remove/refine advisory IS emitted instead!
    c4_remove = [
        f
        for f in rep_vac.findings
        if f.check_kind == "forward_cascade_residual_mismatch"
        and f.subject_id == "over_applying_rule:r_bad"
    ]
    assert len(c4_remove) == 1
    assert "remove" in c4_remove[0].remediation.lower()


def test_ordering_swaps_nonadjacent_isolation_and_direct_traces() -> None:
    """Non-adjacent (j > i+1) pairs classify interaction from isolated [r_i, r_j] and filter traces."""
    ws = _make_ws(
        "nonadj_iso",
        ("L1", "L2"),
        {
            # Direct (r2, r6) witness: *sipi -> [r2>>r6] siv vs [r6>>r2] sip (L1 has sip)
            "C1": {"L1": ("s", "i", "p"), "L2": ("s", "i", "p", "i")},
            "C2": {"L1": ("l", "a", "p"), "L2": ("l", "a", "p", "i")},
            # Intervening-only witness (no 'p' at all!): *nenti interacts with r3 (t>dʒ/_i) & r6 (i>Ø/_#)
            "C3": {"L1": ("n", "e", "n", "dʒ"), "L2": ("n", "e", "n", "t", "i")},
            # Intervening-only witness: *tapa interacts with r5 (a>Ø/_#) & r6
            "C4": {"L1": ("t", "i", "a"), "L2": ("t", "i", "a")},
        },
    )
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("s", "i", "p", "i"),
                "C2": ("l", "a", "p", "i"),
                "C3": ("n", "e", "n", "t", "i"),
                "C4": ("t", "i", "a"),
            }
        },
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install non-adjacent cascade [r2, r3, r5, r6] to test isolated pair classification.",
            parent_id="Root",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Intervocalic p > v.", rule_id="r2", dsl="p > v / V _ V"),
                OrderedSoundRuleSpec(rationale="Palatalize t > dʒ before i.", rule_id="r3", dsl="t > dʒ / _ i"),
                OrderedSoundRuleSpec(rationale="Final a apocope.", rule_id="r5", dsl="a > Ø / _ #"),
                OrderedSoundRuleSpec(rationale="Final i apocope.", rule_id="r6", dsl="i > Ø / _ #"),
            ),
        ),
        ws,
        "nonadj-1",
    )
    br = verify_branch_derivation(ws, "Root", "L1")
    d_26 = next(d for d in br.ordering_diagnostics if d.current_order == ("r2", "r6"))
    # Isolated [r2, r6] vs [r6, r2]: moving r6 before r2 reduces r2's count -> bleeding/counterbleeding (NEVER counterfeeding!)
    assert d_26.interaction_kind in {"bleeding", "counterbleeding"}
    # Example traces must ONLY include direct (r2, r6) witnesses (C1, C2) — NEVER C3 (*nenti) or C4 (*tia)!
    assert d_26.example_traces
    assert all(
        trace.startswith(("C1:", "C2:")) for trace in d_26.example_traces
    )
    assert not any("nenti" in trace for trace in d_26.example_traces)


# ============================================================================
# 4. chronology_tools: candidate_inventory, target-delta mode, backfill & reorder reconcile
# ============================================================================


def test_chronology_tools_gemini_schema_and_target_delta_and_cascade_fields() -> None:
    """Verify Gemini wire schema safety, candidate_inventory parity, target-delta mode, and cascade advisories."""
    # 1. Gemini wire schema safety check
    for args_cls in (WorkspaceTestSoundLawArgs, WorkspaceTestRuleCascadeArgs):
        raw_schema = args_cls.model_json_schema()
        assert "rationale" not in raw_schema["properties"]
        gem_schema = _prepare_gemini_tool_parameters(raw_schema)
        assert "child_id" in gem_schema["properties"]
        assert "after_existing_branch_rules" in gem_schema["properties"]

    # 2. Target-delta mode + candidate_inventory parity + would_empty_count + advisories
    ws = _make_ws(
        "chron_preview_delta",
        ("L1", "L2"),
        {
            "C1": {"L1": ("ˈa", "β", "a"), "L2": ("a", "b", "a")},
            "C2": {"L1": ("ˈu", "β", "a"), "L2": ("u", "b", "a")},
            "C3": {"L1": ("ˈa", "p", "a"), "L2": ("a", "p", "a")},
            "C4": {"L1": ("a",), "L2": ("a",)},
        },
    )
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("a", "b", "a"),
                "C2": ("u", "b", "a"),
                "C3": ("a", "p", "a"),
                "C4": ("a",),
            }
        },
    )
    # Test single feature-delta rule with child_id on unstressed parent -> stressed child:
    # Candidate inventory has 'β' from L1 so b > [+continuant] synthesizes 'β' (matching verify_branch_derivation)!
    sl = workspace_test_sound_law(
        WorkspaceTestSoundLawArgs(
            node_id="Root",
            child_id="L1",
            dsl="b > [+continuant] / V _ V",
        ),
        ws,
        "sl-delta",
    )
    assert sl.child_id == "L1"
    assert sl.applied_count == 2
    assert all("β" in s.output_segments for s in sl.changed_samples)
    assert sl.branch_exact_match_delta == 2
    assert sl.branch_segmental_exact_match_delta == 2
    assert set(sl.helped_concepts) == {"C1", "C2"}
    assert sl.hurt_concepts == ()
    assert sl.before_exact_match_rate == pytest.approx(0.5)
    assert sl.after_exact_match_rate == pytest.approx(1.0)

    # Test cascade preview: would_empty_count + vowel_tier_consonant_context advisory + target delta!
    casc = workspace_test_rule_cascade(
        WorkspaceTestRuleCascadeArgs(
            node_id="Root",
            child_id="L1",
            rules=(
                WorkspaceCascadeRulePreviewSpec(rule_id="p1", dsl="a > Ø / # _ #"),
                WorkspaceCascadeRulePreviewSpec(
                    rule_id="p2",
                    dsl="b > [+continuant] / V _ V",
                ),
                WorkspaceCascadeRulePreviewSpec(
                    rule_id="p3",
                    dsl="VOWEL_HARMONY: e > i / p _",
                ),
            ),
        ),
        ws,
        "casc-delta",
    )
    assert casc.would_empty_count == 1
    assert any("vowel_tier_consonant_context" in adv for adv in casc.advisories)
    assert casc.branch_exact_match_delta == 2
    assert set(casc.helped_concepts) == {"C1", "C2"}

    # 3. Direct-child validation on child_id for both test_sound_law and test_rule_cascade
    ws_tree = _make_ws(
        "chron_direct_child_check",
        ("L1", "L2", "L3"),
        {
            "C1": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a"), "L3": ("p", "a", "t", "a")},
            "C2": {"L1": ("k", "a", "n", "a"), "L2": ("k", "a", "n", "a"), "L3": ("k", "a", "n", "a")},
            "C3": {"L1": ("m", "a", "l", "a"), "L2": ("m", "a", "l", "a"), "L3": ("m", "a", "l", "a")},
        },
        newick="((L1,L2)Proto_A,L3)Root;",
    )
    _commit_protos(
        ws_tree,
        {
            "Root": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("k", "a", "n", "a"),
                "C3": ("m", "a", "l", "a"),
            }
        },
    )
    with pytest.raises(ToolInputError) as exc_sl:
        workspace_test_sound_law(
            WorkspaceTestSoundLawArgs(node_id="Root", child_id="L1", dsl="p > f / _"),
            ws_tree,
            "sl-nonchild",
        )
    assert exc_sl.value.code == "invalid-topology-operation"
    with pytest.raises(ToolInputError) as exc_casc:
        workspace_test_rule_cascade(
            WorkspaceTestRuleCascadeArgs(
                node_id="Root",
                child_id="L1",
                rules=(WorkspaceCascadeRulePreviewSpec(rule_id="p1", dsl="p > f / _"),),
            ),
            ws_tree,
            "casc-nonchild",
        )
    assert exc_casc.value.code == "invalid-topology-operation"


def test_edit_branch_rules_backfill_reporting_and_reorder_borrowing_inversion() -> None:
    """Verify refreshed_backfill_nodes reporting and action='reorder' borrowing stratum inversion handling."""
    ws = _make_ws(
        "edit_backfill_reorder",
        ("L1", "L2", "L3"),
        {
            "C1": {"L1": ("f", "a", "t", "a"), "L2": ("f", "a", "t", "a"), "L3": ("p", "a", "t", "a")},
            "C2": {"L1": ("b", "a", "t", "a"), "L2": ("b", "a", "t", "a"), "L3": ("b", "a", "t", "a")},
            "C3": {"L1": ("m", "a", "n", "a"), "L2": ("m", "a", "n", "a"), "L3": ("m", "a", "n", "a")},
            "C4": {"L1": ("k", "a", "l", "a"), "L2": ("k", "a", "l", "a"), "L3": ("k", "a", "l", "a")},
        },
        newick="((L1,L2)Proto_W,L3)Root;",
    )
    # Proto_W is missing C1 so backfill fills C1 from Root via Root->Proto_W rules!
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("b", "a", "t", "a"),
                "C3": ("m", "a", "n", "a"),
                "C4": ("k", "a", "l", "a"),
            },
            "Proto_W": {
                "C2": ("b", "a", "t", "a"),
                "C3": ("m", "a", "n", "a"),
                "C4": ("k", "a", "l", "a"),
            },
        },
    )
    res_add = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install two ordered rules on Root->Proto_W to trigger backfill and later reorder.",
            parent_id="Root",
            child_id="Proto_W",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Lenite p > f.", rule_id="r1", dsl="p > f / _"),
                OrderedSoundRuleSpec(rationale="Devoice b > p.", rule_id="r2", dsl="b > p / _"),
            ),
        ),
        ws,
        "eb-1",
    )
    assert "Proto_W" in res_add.refreshed_backfill_nodes
    assert "Proto_W" in res_add.summary

    # Attach a borrowing on L1 bounded by after_rule='r1', before_rule='r2'.
    ws.commit_mutation(
        "mark_borrowing",
        "Attach stratum-bounded borrowing between r1 and r2 on Root->Proto_W.",
        lambda snap, _a: {
            "borrowings": {
                "F_L1_C4": BorrowingAnnotation(
                    borrowing_id="b1",
                    form_id="F_L1_C4",
                    taxon_id="L1",
                    concept_id="C4",
                    status="borrowed",
                    donor="L3",
                    after_rule="r1",
                    before_rule="r2",
                    rationale="Test stratum-bounded borrowing between r1 and r2.",
                    created_at_rev=snap.rev + 1,
                    updated_at_rev=snap.rev + 1,
                )
            }
        },
    )

    # Now reorder [r1, r2] -> [r2, r1]: idx(r1)=1 >= idx(r2)=0 -> inverted stratum must be reconciled!
    res_reord = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Reorder [r1, r2] -> [r2, r1] to test borrowing stratum inversion check.",
            parent_id="Root",
            child_id="Proto_W",
            action="reorder",
            new_rule_order=("r2", "r1"),
        ),
        ws,
        "eb-2",
    )
    assert any("b1" in ref for ref in res_reord.reconciled_borrowing_refs)
    assert any("borrowing_stratum_inverted" in adv for adv in res_reord.advisories)
    updated_b = ws.current_snapshot.borrowings["F_L1_C4"]
    assert updated_b.after_rule == "r1"
    assert updated_b.before_rule is None


# ============================================================================
# 5. substance_critic: resolved_classes, Check 4/5 scope parity, Check 5c e2e, Check 6b overlays
# ============================================================================


def test_substance_critic_resolved_classes_and_check45_lex_replacement_scope() -> None:
    """Verify .resolved_classes() in critic engine AND Check 4 vs 5 scope parity on lexical replacements."""
    # 1. Phoneme-first entry in PhonemeClassFileSpec (empty .classes, only resolved via .resolved_classes()!)
    pcr = PhonemeClassFileSpec(
        classes=(),
        phonemes=(
            PhonemeEntrySpec(
                token="b",
                classes=("VOICED_LABIAL_STOP",),
            ),
        ),
    )
    ws = _make_ws(
        "critic_scope_test",
        ("L1", "L2", "L3", "L4"),
        {
            "C1": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a"), "L3": ("p", "a", "t", "a"), "L4": ("p", "a", "t", "a")},
            "C2": {"L1": ("k", "a", "n", "a"), "L2": ("k", "a", "n", "a"), "L3": ("k", "a", "n", "a"), "L4": ("k", "a", "n", "a")},
            "C3": {"L1": ("m", "a", "l", "a"), "L2": ("m", "a", "l", "a"), "L3": ("m", "a", "l", "a"), "L4": ("m", "a", "l", "a")},
            # C4 is a confirmed singleton lexical replacement on L1 (disjoint cluster, high NED, 3 outside taxa)
            "C4": {"L1": ("x", "u", "r", "i"), "L2": ("b", "o", "t", "o"), "L3": ("b", "o", "t", "o"), "L4": ("b", "o", "t", "o")},
        },
        leaf_phoneme_classes=pcr,
    )
    eng = _build_engine_for_workspace(ws)
    assert "VOICED_LABIAL_STOP" in eng.phoneme_classes
    assert "b" in eng.phoneme_classes["VOICED_LABIAL_STOP"]

    # Wire explicit disjoint cognate clusters on C4 so C4 is excluded as a confirmed lexical replacement on Root->L1.
    def _set_clusters(snap: Any, _a: Any) -> dict[str, Any]:
        cgs = dict(snap.cognate_clusters)
        cgs["cg901"] = CognateClusterState(
            cluster_id="cg901",
            concept_id="C4",
            form_ids=("F_L2_C4", "F_L3_C4", "F_L4_C4"),
            origin="agent_edited",
        )
        cgs["cg902"] = CognateClusterState(
            cluster_id="cg902",
            concept_id="C4",
            form_ids=("F_L1_C4",),
            origin="agent_edited",
        )
        return {"cognate_clusters": cgs}

    ws.commit_mutation("edit_cognate_clusters", "Split C4 lexical replacement on L1.", _set_clusters)
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("k", "a", "n", "a"),
                "C3": ("m", "a", "l", "a"),
                "C4": ("b", "o", "t", "o"),
            }
        },
        source_clusters_by_node={"Root": {"C4": "cg901"}},
    )
    # Rule r_vac matches ONLY 'b' (which appears ONLY in excluded lexical replacement C4!).
    # Previously Check 4/5 saw C4 in raw shared_cids and misclassified r_vac as Check 5 "100%-bled"!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install vacuous rule matching only excluded lexical replacement C4.",
            parent_id="Root",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Rule targeting b only present in lexical replacement.",
                    rule_id="r_vac",
                    dsl="$VOICED_LABIAL_STOP > v / _",
                ),
            ),
        ),
        ws,
        "edit-rvac",
    )

    rep = evaluate_real_run_substance_v2(ws)
    vac_findings = [f for f in rep.findings if f.subject_id == "r_vac"]
    assert len(vac_findings) == 1
    assert vac_findings[0].check_kind == "forward_cascade_residual_mismatch"
    assert "Vacuous 0-application" in vac_findings[0].summary


def test_substance_critic_check5c_preserves_local_severity_and_emits_e2e_bled_advisory() -> None:
    """Check 5c preserves local severity while recording e2e_application_count and emitting e2e_bled advisory."""
    ws = _make_ws(
        "c5c_e2e_test",
        ("L1", "L2", "L3"),
        {
            "C1": {"L1": ("a", "β", "a"), "L2": ("a", "b", "a"), "L3": ("a", "b", "a")},
            "C2": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a"), "L3": ("b", "a", "t", "a")},
            "C3": {"L1": ("p", "o", "k", "a"), "L2": ("p", "o", "k", "a"), "L3": ("b", "o", "k", "a")},
            "C4": {"L1": ("m", "a", "n", "a"), "L2": ("m", "a", "n", "a"), "L3": ("m", "a", "n", "a")},
        },
        newick="((L1,L2)N_West,L3)Root;",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Clade rule b > p on Root->N_West.",
            parent_id="Root",
            child_id="N_West",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Devoice all b to p.", rule_id="W1", dsl="b > p / _"),),
        ),
        ws,
        "c5c-1",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Daughter rule b > β on N_West->L1.",
            parent_id="N_West",
            child_id="L1",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Intervocalic b > β.", rule_id="L1_1", dsl="b > β / $VOWEL _ $VOWEL"),),
        ),
        ws,
        "c5c-2",
    )
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("a", "b", "a"),
                "C2": ("b", "a", "t", "a"),
                "C3": ("b", "o", "k", "a"),
                "C4": ("m", "a", "n", "a"),
            },
            "N_West": {
                "C1": ("a", "b", "a"),  # stale local 'b' so L1_1 fires locally=1, e2e=0!
                "C2": ("p", "a", "t", "a"),
                "C3": ("p", "o", "k", "a"),
                "C4": ("m", "a", "n", "a"),
            },
        },
    )
    rep = evaluate_real_run_substance_v2(ws)
    c5c = [f for f in rep.findings if f.subject_id == "W1/L1_1"]
    assert len(c5c) == 1
    assert c5c[0].severity == "advisory"
    assert c5c[0].evidence["daughter_application_count"] == 1
    assert c5c[0].evidence["e2e_application_count"] == 0

    e2e_adv = [f for f in rep.findings if f.subject_id == "e2e_bled:L1_1"]
    assert len(e2e_adv) == 1
    assert e2e_adv[0].severity == "advisory"
    assert e2e_adv[0].evidence["local_application_count"] == 1
    assert e2e_adv[0].evidence["e2e_application_count"] == 0


def test_substance_critic_check6b_applies_morpheme_patterns_and_propagates_prosody() -> None:
    """Check 6b must strip active MorphemePatternRule affixes and propagate STRESS policy along paths."""
    ws = _make_ws(
        "c6b_morph_prosody",
        ("L1", "L2", "L3"),
        {
            # L1 has suffix -ka (stripped by MorphemePatternRule) + initial stress from Root->Proto_A!
            "C1": {"L1": ("p", "ˈa", "t", "a", "k", "a"), "L2": ("p", "ˈa", "t", "a"), "L3": ("p", "a", "t", "a")},
            "C2": {"L1": ("m", "ˈa", "n", "a", "k", "a"), "L2": ("m", "ˈa", "n", "a"), "L3": ("m", "a", "n", "a")},
            "C3": {"L1": ("k", "ˈo", "l", "a", "k", "a"), "L2": ("k", "ˈo", "l", "a"), "L3": ("k", "o", "l", "a")},
            "C4": {"L1": ("t", "ˈu", "r", "a", "k", "a"), "L2": ("t", "ˈu", "r", "a"), "L3": ("t", "u", "r", "a")},
        },
        newick="((L1,L2)Proto_A,L3)Root;",
    )
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("m", "a", "n", "a"),
                "C3": ("k", "o", "l", "a"),
                "C4": ("t", "u", "r", "a"),
            },
            "Proto_A": {
                "C1": ("p", "ˈa", "t", "a"),
                "C2": ("m", "ˈa", "n", "a"),
                "C3": ("k", "ˈo", "l", "a"),
                "C4": ("t", "ˈu", "r", "a"),
            },
        },
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install initial stress assignment on Root->Proto_A.",
            parent_id="Root",
            child_id="Proto_A",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Assign initial stress.", rule_id="s1", dsl="STRESS > initial"),),
        ),
        ws,
        "c6b-s1",
    )
    # Register active MorphemePatternRule stripping suffix -ka on L1 AND bogus zero-evidence loan on F_L1_C1!
    ws.commit_mutation(
        "apply_morpheme_pattern",
        "Add suffix -ka pattern on L1 and bogus zero-evidence loan on F_L1_C1.",
        lambda snap, _a: {
            "morpheme_patterns": (
                MorphemePatternRule(
                    pattern_id="mp1",
                    language_id="L1",
                    pattern_kind="suffix",
                    affix_segments=("k", "a"),
                    affected_form_ids=("F_L1_C1", "F_L1_C2", "F_L1_C3", "F_L1_C4"),
                    rationale="Productive nominal suffix -ka in L1.",
                    created_at_rev=snap.rev + 1,
                ),
            ),
            "borrowings": {
                "F_L1_C1": BorrowingAnnotation(
                    borrowing_id="b1",
                    form_id="F_L1_C1",
                    taxon_id="L1",
                    concept_id="C1",
                    status="borrowed",
                    donor="?",
                    rationale="Unsupported speculative loan tag on regular affixed form.",
                    created_at_rev=snap.rev + 1,
                    updated_at_rev=snap.rev + 1,
                )
            },
        },
    )

    rep = evaluate_real_run_substance_v2(ws)
    blocks = [
        f
        for f in rep.findings
        if f.check_kind == "unsupported_or_ignored_loan_quarantine"
        and f.severity == "blocking"
        and f.subject_id == "F_L1_C1"
    ]
    assert len(blocks) == 1


# ============================================================================
# 6. Historical-checkpoint in-memory replays (run1_v2 .. run5_v2)
# ============================================================================


@pytest.mark.parametrize(
    ("run_name", "expected_leaves"),
    [
        ("run1_v2_div1_fusional_iso_10l", 10),
        ("run2_v2_div2_sprachbund_10l", 10),
        ("run3_v2_div3_tonal_sino_10l", 10),
        ("run4_v2_scale4_hard_fusional_6l", 6),
        ("run5_v2_scale5_easy_atonal_15l", 15),
    ],
)
def test_historical_replay_verify_family_round_robin_all_5_runs(
    run_name: str, expected_leaves: int
) -> None:
    """Replay verify_family_derivation in-memory on run1_v2..run5_v2: L01 never monopolizes all 15 slots."""
    ws = _load_checkpoint_ws(run_name)
    fam = verify_family_derivation(ws, failures_only=True, max_residuals=15)
    assert len(fam.leaf_attributions) == 15
    assert len({a.leaf_id for a in fam.leaf_attributions}) == expected_leaves
    assert fam.residuals_by_first_diverging_branch
    assert sum(fam.residuals_by_first_diverging_branch.values()) == fam.end_to_end_residual_count


def test_historical_replay_run1_clusters_and_test_sound_law_parity() -> None:
    """Replay run1_v2: suffix:as->aː clusters cleanly and test_sound_law matches verify_branch_derivation."""
    ws = _load_checkpoint_ws("run1_v2_div1_fusional_iso_10l")
    br = verify_branch_derivation(ws, "Root", "L03", failures_only=True)
    assert br.recurring_residual_clusters[0].cluster_key == "suffix:as->aː"
    assert not any(c.cluster_key.startswith("shape:") for c in br.recurring_residual_clusters)

    sl = workspace_test_sound_law(
        WorkspaceTestSoundLawArgs(
            node_id="Root",
            child_id="L01",
            after_existing_branch_rules=False,
            dsl="$STOP > [+continuant] / V _ V",
            max_samples=50,
        ),
        ws,
        "replay-sl-parity",
    )
    sl_map = {s.concept_id: s.output_segments for s in sl.changed_samples}
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="In-memory parity replay against verify_branch_derivation on Root->L01.",
            parent_id="Root",
            child_id="L01",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Intervocalic stop lenition feature-delta.",
                    rule_id="t_par",
                    dsl="$STOP > [+continuant] / V _ V",
                ),
            ),
        ),
        ws,
        "replay-edit-parity",
    )
    br_l01 = verify_branch_derivation(
        ws, "Root", "L01", failures_only=False, include_passing=True, max_residuals=200
    )
    for entry in br_l01.entries:
        if entry.concept_id in sl_map:
            assert entry.predicted_segments == sl_map[entry.concept_id]


def test_historical_replay_run2_stress_prioritization_swaps_and_e2e_vacuous() -> None:
    """Replay run2_v2: Proto_East->L07 shows segmental residuals first, +13 swap delta, and e2e vacuous rules."""
    ws = _load_checkpoint_ws("run2_v2_div2_sprachbund_10l")
    br = verify_branch_derivation(ws, "Proto_East", "L07", failures_only=True, max_residuals=15)
    assert br.stress_only_residual_count == 78
    # First 7 entries must be the 7 real segmental residuals (not stress-only noise!).
    for entry in br.entries[:7]:
        assert not (
            "".join(entry.predicted_segments).replace("ˈ", "")
            == "".join(entry.observed_segments).replace("ˈ", "")
        )
    # Family e2e tracking catches all 4 known e2e-vacuous rules on run2_v2.
    fam = verify_family_derivation(ws)
    e2e_vac_map = {
        r.edge_key: set(r.e2e_vacuous_rule_ids)
        for r in fam.branch_rollups
        if r.e2e_vacuous_rule_ids
    }
    assert "r35" in e2e_vac_map.get("Proto_West2->L01", set())
    assert "r29" in e2e_vac_map.get("Proto_West2->Proto_SE", set())
    assert {"r19", "r21"} <= e2e_vac_map.get("Proto_East->L07", set())

    # Replay [rA(u>i/_CV), rB(i>u/_CV)] swap -> stress-adjusted delta == +13 (62 -> 75)!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="In-memory swap replay on Proto_East->L07.",
            parent_id="Proto_East",
            child_id="L07",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Test rule A u>i/_CV.", rule_id="rA", dsl="u > i / _ C V"),
                OrderedSoundRuleSpec(rationale="Test rule B i>u/_CV.", rule_id="rB", dsl="i > u / _ C V"),
            ),
        ),
        ws,
        "replay-r2-swap",
    )
    br_sw = verify_branch_derivation(ws, "Proto_East", "L07")
    assert br_sw.ordering_diagnostics[0].current_exact_matches == 62
    assert br_sw.ordering_diagnostics[0].swapped_exact_matches == 75
    assert br_sw.ordering_diagnostics[0].exact_match_delta == 13


def test_historical_replay_run5_eligible_counts_stress_gating_nonadj_and_e2e_bled() -> None:
    """Replay run5_v2: L14 stress gating, L10 eligible counts, Apocope non-adjacent traces, and e2e_bled."""
    ws = _load_checkpoint_ws("run5_v2_scale5_easy_atonal_15l")
    br_14 = verify_branch_derivation(ws, "Proto_Stress", "L14")
    assert not any("unassigned_leaf_stress:" in a for a in br_14.advisories)

    br_10 = verify_branch_derivation(ws, "Proto_Stress", "L10")
    st_by_id = {st.rule_id: st for st in br_10.rule_stats}
    assert st_by_id["r40"].application_count == 1
    assert st_by_id["r40"].eligible_form_count == 1
    assert st_by_id["r40"].target_present_form_count == 45
    assert st_by_id["r41"].application_count == 1
    assert st_by_id["r41"].eligible_form_count == 1
    assert st_by_id["r41"].target_present_form_count == 65

    br_apo = verify_branch_derivation(ws, "Root", "Proto_Apocope")
    d_62 = next(d for d in br_apo.ordering_diagnostics if d.current_order == ("r6", "r2"))
    assert d_62.interaction_kind == "bleeding"
    assert d_62.example_traces
    assert not any("nenti" in tr for tr in d_62.example_traces)

    rep = evaluate_real_run_substance_v2(ws)
    e2e_subjects = {
        f.subject_id
        for f in rep.findings
        if f.subject_id and f.subject_id.startswith("e2e_bled:")
    }
    assert {"e2e_bled:r68", "e2e_bled:r70", "e2e_bled:r71"} <= e2e_subjects
