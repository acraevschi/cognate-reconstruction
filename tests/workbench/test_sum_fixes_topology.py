"""Unit and historical-checkpoint replay tests for Worker 1 topology, rooting, chronology & playbook fixes."""

from __future__ import annotations

from pathlib import Path

import pytest

from cognate_reconstruction.agent.instructions import load_family_workspace_instructions
from cognate_reconstruction.agent.tools import default_workspace_tool_registry
from cognate_reconstruction.schemas.wordlist_input import InputForm, TaxonSpec, WordlistInput
from cognate_reconstruction.schemas.workspace import (
    BorrowingAnnotation,
    CognateClusterState,
    NodeProtoLexiconState,
    OrderedSoundRule,
)
from cognate_reconstruction.traversal.checkpoint import CheckpointStore
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    _extract_correspondence_patterns,
    diagnose_root_asymmetries,
    dissolve_clade,
    move_subclade,
    propose_clade,
    reroot_tree,
    test_clade_consistency as run_clade_consistency,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "runs" / "bench_muse_diverse"
RUN1_CKPT = BENCH_DIR / "run1_v2_div1_fusional_iso_10l" / "checkpoint.json"
RUN2_CKPT = BENCH_DIR / "run2_v2_div2_sprachbund_10l" / "checkpoint.json"
RUN3_CKPT = BENCH_DIR / "run3_v2_div3_tonal_sino_10l" / "checkpoint.json"
RUN4_CKPT = BENCH_DIR / "run4_v2_scale4_hard_fusional_6l" / "checkpoint.json"
RUN5_CKPT = BENCH_DIR / "run5_v2_scale5_easy_atonal_15l" / "checkpoint.json"


def _make_ws(
    dataset_id: str,
    taxa: tuple[str, ...],
    concepts: dict[str, dict[str, tuple[str, ...]]],
) -> FamilyWorkspace:
    padded = dict(concepts)
    pad_stems = (
        ("m", "a", "n", "a"),
        ("n", "o", "l", "o"),
        ("l", "u", "r", "a"),
        ("r", "e", "m", "i"),
        ("w", "a", "l", "u"),
        ("j", "o", "n", "a"),
        ("m", "i", "r", "o"),
        ("n", "a", "l", "i"),
        ("l", "o", "m", "u"),
        ("r", "a", "n", "e"),
    )
    pad_idx = 0
    while len(padded) < 10:
        cid = f"PAD{pad_idx + 1:02d}"
        stem = pad_stems[pad_idx % len(pad_stems)]
        padded[cid] = {t: stem for t in taxa}
        pad_idx += 1

    forms: list[InputForm] = []
    for cid, by_t in padded.items():
        for tid, segs in by_t.items():
            forms.append(
                InputForm(
                    form_id=f"{tid}:{cid}:1",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=segs,
                )
            )
    wl = WordlistInput(
        dataset_id=dataset_id,
        taxa=tuple(TaxonSpec(taxon_id=t, origin="attested") for t in taxa),
        concept_ids=tuple(padded.keys()),
        forms=tuple(forms),
    )
    return FamilyWorkspace(wl)


def _load_checkpoint_ws(ckpt_path: Path) -> FamilyWorkspace:
    cp = CheckpointStore(ckpt_path).load().workspace_session
    assert cp is not None
    return FamilyWorkspace.from_checkpoint_state(
        cp.wordlist_input,
        latest_snapshot=cp.latest_snapshot,
        delta_journal=cp.delta_journal,
        id_counters=cp.id_counters,
    )


# =============================================================================
# 1. Multistate Buneman/Fitch Conflict Rule & Minority-State Alt Suggestions
# =============================================================================


def test_multistate_fitch_conflict_rejects_single_state_retention_and_picks_minority_state() -> None:
    """1-state ancestral retention produces 0 conflicts; 2-state crossing picks minority derived state."""
    # Part A: Single shared retention 's' with private innovations 'x' in B and 'y' in D (cost 2 on all trees).
    c_ret: dict[str, dict[str, tuple[str, ...]]] = {}
    codas = ("l", "m", "n", "r")
    for i in range(6):
        coda = codas[i % 4]
        c_ret[f"C{i + 1:02d}"] = {
            "A": ("s", "a", coda, "a"),
            "B": ("x", "a", coda, "a"),
            "C": ("s", "a", coda, "a"),
            "D": ("y", "a", coda, "a"),
        }
    ws_ret = _make_ws("fitch_1state_retention", ("A", "B", "C", "D"), c_ret)
    propose_clade(
        ws_ret,
        rationale="Group A and B to verify 1-state retention is convex (0 conflicts).",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
    )
    audit_ret = run_clade_consistency(ws_ret, node_id="Proto_AB")
    assert audit_ret["total_cross_branch_conflict_patterns"] == 0
    assert audit_ret["conflicting_witness_total"] == 0
    assert audit_ret["alternative_clade_suggestions"] == []

    # Part B: Genuine 2-state conflict on 6 taxa: 4 conservative 'k' (A, B, D, E) vs 2 derived 'tʃ' (C, F)
    # where clade is (A, B, C) vs (D, E, F) -> shared_states = {'k', 'tʃ'}.
    # Minority/derived state 'tʃ' (size 2) must be picked as crossing_state, NOT majority 'k' (size 4).
    c_2st: dict[str, dict[str, tuple[str, ...]]] = {}
    for i in range(6):
        coda = codas[i % 4]
        c_2st[f"C{i + 1:02d}"] = {
            "A": ("k", "a", coda, "a"),
            "B": ("k", "a", coda, "a"),
            "C": ("tʃ", "a", coda, "a"),
            "D": ("k", "a", coda, "a"),
            "E": ("k", "a", coda, "a"),
            "F": ("tʃ", "a", coda, "a"),
        }
    ws_2st = _make_ws("fitch_2state_minority", ("A", "B", "C", "D", "E", "F"), c_2st)
    propose_clade(
        ws_2st,
        rationale="Group A, B, C across genuine 2-state conflict with D, E, F.",
        parent_id="Root",
        children=("A", "B", "C"),
        proposed_node_id="Proto_ABC",
    )
    audit_2st = run_clade_consistency(ws_2st, node_id="Proto_ABC")
    assert audit_2st["conflicting_witness_total"] == 6
    c0 = audit_2st["cross_branch_conflicts"][0]
    assert c0["crossing_state"] == "tʃ"
    assert c0["crossing_taxa"] == ["C", "F"]
    assert set(c0["shared_conflict_states"]) == {"k", "tʃ"}
    assert audit_2st["alternative_clade_suggestions"]
    assert audit_2st["alternative_clade_suggestions"][0]["partition"] == [
        ["A", "B", "D", "E"],
        ["C", "F"],
    ]


# =============================================================================
# 2. Synapomorphy Scoring: Direct-Children Span, Fitch 3-Regime, Collapsed Subclades
# =============================================================================


def test_synapomorphy_guards_single_non_null_leaf_singleton_outgroups_and_direct_children() -> None:
    """Rejects single-non-null ingroup leaf, 0-savings singleton outgroups, and 1-child subclade leakage."""
    codas = ("l", "m", "n", "r")

    # (a) Single non-null ingroup leaf (B has gap None) must NOT count as synapomorphy!
    c_gap: dict[str, dict[str, tuple[str, ...]]] = {}
    for i in range(5):
        coda = codas[i % 4]
        c_gap[f"G{i + 1:02d}"] = {
            "A": ("p", "a", coda, "a"),
            "B": ("p", "a", coda),
            "C": ("p", "a", coda, "u"),
            "D": ("p", "a", coda, "u"),
        }
    ws_gap = _make_ws("single_nn_ingroup", ("A", "B", "C", "D"), c_gap)
    propose_clade(
        ws_gap,
        rationale="Group A and B where B has word-final gap.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
    )
    audit_gap = run_clade_consistency(ws_gap, node_id="Proto_AB")
    assert audit_gap["consistent_synapomorphies"] == []

    # (b) 0-Fitch-savings singleton outgroups (len(outgroup)>=2, len(out_att_nn)>=2, max_O==1) MUST be rejected!
    c_zero: dict[str, dict[str, tuple[str, ...]]] = {}
    for i in range(5):
        coda = codas[i % 4]
        c_zero[f"Z{i + 1:02d}"] = {
            "A": ("f", "a", coda, "a"),
            "B": ("f", "a", coda, "a"),
            "C": ("p", "a", coda, "a"),
            "D": ("b", "a", coda, "a"),
        }
    ws_zero = _make_ws("zero_fitch_singleton_out", ("A", "B", "C", "D"), c_zero)
    propose_clade(
        ws_zero,
        rationale="Group A and B against two distinct singleton outgroups C and D.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
    )
    audit_zero = run_clade_consistency(ws_zero, node_id="Proto_AB")
    assert audit_zero["consistent_synapomorphies"] == []

    # (c) Uncommitted subclade-internal leakage guard:
    # Sub_BC(B, C) shares 'f', while sister A has 't' and outgroups D, E have 'p' ->
    # 'f' spans only 1 direct child of Super_ABC (Sub_BC), NOT >= 2 direct children!
    c_leak: dict[str, dict[str, tuple[str, ...]]] = {}
    for i in range(5):
        coda = codas[i % 4]
        c_leak[f"L{i + 1:02d}"] = {
            "A": ("t", "a", coda, "a"),
            "B": ("f", "a", coda, "a"),
            "C": ("f", "a", coda, "a"),
            "D": ("p", "a", coda, "a"),
            "E": ("p", "a", coda, "a"),
        }
    ws_leak = _make_ws("subclade_leak_guard", ("A", "B", "C", "D", "E"), c_leak)
    propose_clade(
        ws_leak,
        rationale="Group B and C under Sub_BC.",
        parent_id="Root",
        children=("B", "C"),
        proposed_node_id="Sub_BC",
    )
    propose_clade(
        ws_leak,
        rationale="False super-clade combining A with Sub_BC.",
        parent_id="Root",
        children=("A", "Sub_BC"),
        proposed_node_id="Super_ABC",
    )
    audit_leak = run_clade_consistency(ws_leak, node_id="Super_ABC")
    assert audit_leak["consistent_synapomorphies"] == []


def test_committed_subclade_collapsing_separates_true_vs_false_superclade() -> None:
    """Committed proto-lexicons collapse descendant subclades into single operational tips above K."""
    # True tree: ((L1, Proto_SE(L2, L3))Super_True, L4, L5)
    # Proto_SE underwent private t > s, while Super_True shared p > f (proto_SE kept *f!).
    # L2 and L3 ALSO diverged privately on vowel (a > i in L2, a > u in L3), while Proto_SE proto-form is *f a C a!
    codas = ("l", "m", "n", "r")
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    for i in range(6):
        coda = codas[i % 4]
        concepts[f"C{i + 1:02d}"] = {
            "L1": ("f", "a", coda, "a"),
            "L2": ("f", "i", coda, "a"),
            "L3": ("f", "u", coda, "a"),
            "L4": ("p", "a", coda, "a"),
            "L5": ("p", "a", coda, "a"),
        }
    ws = _make_ws("collapsed_superclade", ("L1", "L2", "L3", "L4", "L5"), concepts)
    propose_clade(
        ws,
        rationale="Group L2 and L3 as Proto_SE.",
        parent_id="Root",
        children=("L2", "L3"),
        proposed_node_id="Proto_SE",
    )
    # Commit Proto_SE proto-lexicon reconstructing *f a C a
    proto_forms = {f"C{i + 1:02d}": ("f", "a", codas[i % 4], "a") for i in range(6)}
    ws.commit_mutation(
        "commit_proto_se",
        "Commit Proto_SE proto-lexicon.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                **snap.node_proto_lexicons,
                "Proto_SE": NodeProtoLexiconState(
                    node_id="Proto_SE",
                    status="draft",
                    proto_forms_by_concept=proto_forms,
                    committed_at_rev=snap.rev + 1,
                    reconstructed_concept_count=len(proto_forms),
                    total_target_concepts=len(proto_forms),
                    unaccounted_column_rate=0.0,
                ),
            }
        },
    )

    # Whole-tree Root audit discovers candidate super-clade (L1, Proto_SE) over collapsed tips!
    root_audit = run_clade_consistency(ws, node_id="Root")
    assert any(
        alt.get("candidate_clade") == ["L1", "Proto_SE"]
        for alt in root_audit["alternative_clade_suggestions"]
    ), f"Expected candidate super-clade ['L1', 'Proto_SE'], got {root_audit['alternative_clade_suggestions']}"

    propose_clade(
        ws,
        rationale="Group L1 with committed Proto_SE.",
        parent_id="Root",
        children=("L1", "Proto_SE"),
        proposed_node_id="Super_True",
    )
    super_audit = run_clade_consistency(ws, node_id="Super_True")
    assert super_audit["consistent_witness_total"] >= 6
    assert super_audit["conflicting_witness_total"] == 0
    assert any(
        "Proto_SE" in syn["reflexes"] and "L2" not in syn["reflexes"]
        for syn in super_audit["consistent_synapomorphies"]
    )


def test_expanded_close_allophones_and_stressed_vowel_homoplasy_and_merger_boost_guard() -> None:
    """Close allophones (tʃ/ʃ, V/Vː, tone contours) admit Fitch synapomorphies; stressed V/Vː is homoplasy-prone."""
    codas = ("l", "m", "n", "r")
    # Secondary daughter drift tʃ/ʃ inside Proto_AB vs k in outgroup C, D
    c_alloph: dict[str, dict[str, tuple[str, ...]]] = {
        f"C{i + 1:02d}": {
            "A": ("tʃ", "a", codas[i % 4], "a"),
            "B": ("ʃ", "a", codas[i % 4], "a"),
            "C": ("k", "a", codas[i % 4], "a"),
            "D": ("k", "a", codas[i % 4], "a"),
        }
        for i in range(6)
    }
    ws_a = _make_ws("close_alloph_tsh_sh", ("A", "B", "C", "D"), c_alloph)
    propose_clade(
        ws_a,
        rationale="Group A and B sharing palatalization with secondary tʃ > ʃ drift.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
    )
    audit_a = run_clade_consistency(ws_a, node_id="Proto_AB")
    assert audit_a["consistent_witness_total"] == 6
    assert audit_a["consistent_synapomorphies"][0]["fitch_step_savings"] == 1

    # Stressed V / Vː lengthening: marked is_conditioned_homoplasy_prone=True and NOT 8.2-bit merger boosted!
    c_len: dict[str, dict[str, tuple[str, ...]]] = {
        f"V{i + 1:02d}": {
            "A": ("p", "ˈaː", codas[i % 4], "a"),
            "B": ("p", "ˈa", codas[i % 4], "a"),
            "C": ("p", "ˈa", codas[i % 4], "a"),
            "D": ("p", "ˈa", codas[i % 4], "a"),
        }
        for i in range(6)
    }
    ws_len = _make_ws("stressed_v_len", ("A", "B", "C", "D"), c_len)
    pats_len, _ = _extract_correspondence_patterns(ws_len)
    len_pats = [
        p for p in pats_len if set(p.reflexes.values()) == {"a", "aː"}
    ]
    assert len_pats
    assert all(p.is_conditioned_homoplasy_prone for p in len_pats)
    assert all(not p.is_merger_participant for p in len_pats)
    assert all(p.specificity_bits <= 3.0 for p in len_pats)


# =============================================================================
# 3. Flat-Root & Whole-Tree run_clade_consistency("Root")
# =============================================================================


def test_flat_root_scores_all_non_majority_states_by_fitch_savings_and_excludes_none() -> None:
    """Flat-Root mode never breaks on first state, excludes None, and ranks true Fitch-saving clades #1."""
    codas = ("l", "m", "n", "r")
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    for i in range(8):
        coda = codas[i % 4]
        # True clade (E, F) shares unconditioned p > f (Fitch savings = 1),
        # while A..D retain ancestral p; C and D also carry uninformative private vowels.
        concepts[f"C{i + 1:02d}"] = {
            "A": ("p", "a", coda, "a"),
            "B": ("p", "a", coda, "a"),
            "C": ("p", "e", coda, "a"),
            "D": ("p", "o", coda, "a"),
            "E": ("f", "a", coda, "a"),
            "F": ("f", "a", coda, "a"),
        }
    ws = _make_ws("flat_root_fitch_rank", ("A", "B", "C", "D", "E", "F"), concepts)
    flat = run_clade_consistency(ws, node_id="Root")
    assert flat["alternative_clade_suggestions"]
    top = flat["alternative_clade_suggestions"][0]
    assert top["candidate_clade"] == ["E", "F"]
    assert top["fitch_savings_total"] >= 8


# =============================================================================
# 4. diagnose_root_asymmetries: Steiner Neutralization, Lost-Trigger Guard, Partial-Gap Mergers
# =============================================================================


def test_diagnose_root_asymmetries_neutralizes_polytomy_steiner_dominance() -> None:
    """On a deg>=3 polytomy Root, split_edge(Root->Ci) gets 0 free Steiner naturalness bonus over promote_node:Root."""
    codas = ("l", "m", "n", "r")
    # 3-way polytomy Root(A, B, C) with parallel p > f in A and B (no irreversible merger).
    # Previously split_edge:Root->C beat promote_node:Root by inventing a free Former_Root(A, B)!
    concepts: dict[str, dict[str, tuple[str, ...]]] = {
        f"C{i + 1:02d}": {
            "A": ("f", "a", codas[i % 4], "a"),
            "B": ("f", "a", codas[i % 4], "a"),
            "C": ("p", "a", codas[i % 4], "a"),
        }
        for i in range(8)
    }
    ws = _make_ws("steiner_polytomy_guard", ("A", "B", "C"), concepts)
    diag = diagnose_root_asymmetries(ws)
    by_id = {c["candidate_id"]: c for c in diag["ranked_candidates"]}
    assert (
        by_id["split_edge:Root->C"]["directional_naturalness_score"]
        == by_id["promote_node:Root"]["directional_naturalness_score"]
    )
    assert diag["ranked_candidates"][0]["candidate_id"] == "promote_node:Root"
    assert diag["is_root_ambiguous"] is True


def test_diagnose_root_asymmetries_lost_trigger_medial_and_single_vowel_guards() -> None:
    """Rejects medial gaps on deleted taxa AND single-vowel lone-survivor veto, while keeping partial-gap mergers."""
    # (a) Single-vowel lone survivor (only -a preserved in A, medial gap in D on half the witnesses)
    concepts_lt: dict[str, dict[str, tuple[str, ...]]] = {
        "C01": {
            "A": ("p", "o", "a"),
            "B": ("p", "o"),
            "C": ("p", "o"),
            "D": ("p", "o", "h"),  # medial alignment gap -> right_context[D] == 'h' != '#'
        },
        "C02": {
            "A": ("k", "o", "a"),
            "B": ("k", "o"),
            "C": ("k", "o"),
            "D": ("k", "o"),
        },
    }
    ws_lt = _make_ws("lt_single_vowel_medial_guard", ("A", "B", "C", "D"), concepts_lt)
    diag_lt = diagnose_root_asymmetries(ws_lt)
    assert all(c["lost_trigger_score"] == 0.0 for c in diag_lt["ranked_candidates"])

    # (b) Partial-gap merger detection: q/k merged to k in (A, B), distinct q vs k in (C, D),
    # while E has a gap (None) in the q-pattern and is present in k-pattern -> >= 3 common non-null taxa!
    concepts_pg: dict[str, dict[str, tuple[str, ...]]] = {}
    stems_q = (("p", "a", "m"), ("t", "a", "n"), ("s", "a", "l"), ("m", "a", "r"))
    stems_k = (("p", "o", "m"), ("t", "o", "n"), ("s", "o", "l"), ("m", "o", "r"))
    for idx, (c1, v1, c2) in enumerate(stems_q, start=1):
        concepts_pg[f"Q{idx:02d}"] = {
            "A": ("k", v1, c2, "a"),
            "B": ("k", v1, c2, "a"),
            "C": ("q", v1, c2, "a"),
            "D": ("q", v1, c2, "a"),
            "E": (v1, c2, "a"),  # E dropped initial onset -> partial gap!
        }
    for idx, (c1, v1, c2) in enumerate(stems_k, start=1):
        concepts_pg[f"K{idx:02d}"] = {
            "A": ("k", v1, c2, "a"),
            "B": ("k", v1, c2, "a"),
            "C": ("k", v1, c2, "a"),
            "D": ("k", v1, c2, "a"),
            "E": ("k", v1, c2, "a"),
        }
    ws_pg = _make_ws("partial_gap_merger", ("A", "B", "C", "D", "E"), concepts_pg)
    diag_pg = diagnose_root_asymmetries(ws_pg)
    assert any(
        {"A", "B"} <= set(m["merged_taxa"])
        and {"C", "D"} <= set(m["distinguishing_taxa"])
        and m["merged_reflex"] == "k"
        for m in diag_pg["detected_merger_pairs"]
    ), f"Expected partial-gap *q/*k merger, got {diag_pg['detected_merger_pairs']}"


# =============================================================================
# 5. Chronology Case-1 Identical-Env Bleeding & Borrowing Rule-Ref Remapping
# =============================================================================


def test_chronology_case1_identical_environment_bleeding() -> None:
    """Identical-environment clade rule (u > o / _ #) bleeding daughter rule (u > Ø / _ #) is flagged."""
    concepts: dict[str, dict[str, tuple[str, ...]]] = {
        f"C{i + 1:02d}": {
            "A": ("p", "a", "t"),
            "B": ("p", "a", "t", "o"),
            "C": ("p", "a", "t", "u"),
        }
        for i in range(5)
    }
    ws = _make_ws("case1_same_env_bleed", ("A", "B", "C"), concepts)
    propose_clade(
        ws,
        rationale="Group A and B with final u > o / _ #.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=(
            {"rule_id": "R1", "dsl": "u > o / _ #", "rationale": "Final u lowering."},
        ),
    )
    ws.commit_mutation(
        "add_bled_daughter_rule",
        "Add daughter u > Ø / _ # bled by identical-env clade rule R1.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(
                        rule_id="D1",
                        dsl="u > Ø / _ #",
                        rationale="Final u apocope bled by R1.",
                    ),
                ),
            }
        },
    )
    audit = run_clade_consistency(ws, node_id="Proto_AB")
    assert any(
        v["violation_kind"] == "daughter_target_bled_by_clade_rule"
        and v["clade_rule_id"] == "R1"
        and v["daughter_rule_id"] == "D1"
        for v in audit["chronology_prefix_violations"]
    ), f"Expected identical-environment Case-1 violation, got {audit['chronology_prefix_violations']}"


def test_borrowing_rule_ref_remapping_in_move_subclade_and_reroot_tree() -> None:
    """move_subclade (edge rekey + unary collapse) and reroot_tree remap/clear borrowing rule refs."""
    concepts: dict[str, dict[str, tuple[str, ...]]] = {
        f"C{i + 1:02d}": {
            "A": ("f", "a", "l", "a"),
            "B": ("f", "a", "l", "a"),
            "C": ("p", "a", "l", "a"),
            "D": ("p", "a", "l", "a"),
        }
        for i in range(4)
    }
    ws = _make_ws("borrow_remap_move_reroot", ("A", "B", "C", "D"), concepts)
    propose_clade(
        ws,
        rationale="Create Proto_AB.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=({"rule_id": "AB1", "dsl": "p > f / _", "rationale": "Lenition."},),
    )
    propose_clade(
        ws,
        rationale="Create Proto_CD.",
        parent_id="Root",
        children=("C", "D"),
        proposed_node_id="Proto_CD",
        defining_rules=({"rule_id": "CD1", "dsl": "t > θ / _", "rationale": "Dental."},),
    )
    # Add daughter rule on Proto_AB->B and colliding rule_id on Proto_AB->A
    ws.commit_mutation(
        "seed_daughter_rules_and_borrowings",
        "Install daughter rules and stratified borrowings.",
        lambda s, a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(rule_id="A1", dsl="k > x / _", rationale="Velar shift in A."),
                ),
                "Proto_AB->B": (
                    OrderedSoundRule(rule_id="AB1", dsl="s > h / _", rationale="Colliding rule ID in B."),
                ),
            },
            "borrowings": {
                "A:C01:1": BorrowingAnnotation(
                    borrowing_id=a.next_borrowing_id(),
                    form_id="A:C01:1",
                    taxon_id="A",
                    concept_id="C01",
                    status="borrowed",
                    donor="C",
                    after_rule="Proto_AB->A:A1",
                    before_rule="Proto_AB->A:A1",
                    rationale="Stratified on Proto_AB->A:A1 before move_subclade.",
                ),
                "B:C02:1": BorrowingAnnotation(
                    borrowing_id=a.next_borrowing_id(),
                    form_id="B:C02:1",
                    taxon_id="B",
                    concept_id="C02",
                    status="borrowed",
                    donor="D",
                    after_rule="Proto_AB->B:AB1",
                    rationale="Stratified on colliding Proto_AB->B:AB1 before unary collapse.",
                ),
            },
        },
    )

    # 1. move_subclade(A -> Proto_CD) collapses unary Proto_AB and remints colliding AB1 on Root->B!
    move_subclade(
        ws,
        rationale="Move A under Proto_CD to test borrowing rule-ref remapping on unary collapse.",
        node_id="A",
        new_parent_id="Proto_CD",
        dissolve_unary_old_parent=True,
    )
    b_a = ws.current_snapshot.borrowings["A:C01:1"]
    assert b_a.after_rule == "Proto_CD->A:A1"
    assert b_a.before_rule == "Proto_CD->A:A1"

    b_b = ws.current_snapshot.borrowings["B:C02:1"]
    root_to_b_rules = ws.current_snapshot.branch_rules["Root->B"]
    s_to_h = next(r for r in root_to_b_rules if r.dsl == "s > h / _")
    assert b_b.after_rule == f"Root->B:{s_to_h.rule_id}"

    # 2. reroot_tree(split_edge, Proto_CD->A):
    # Proto_CD->A:A1 stays forward as Root->A:A1 (must remap!), while Root->Proto_CD:CD1 reverses
    # into needs_reorientation (borrowing pointing to CD1 must be cleared!).
    ws.commit_mutation(
        "add_borrowing_on_reversed_rule",
        "Anchor a borrowing on Root->Proto_CD:CD1 before reroot.",
        lambda s, a: {
            "borrowings": {
                **s.borrowings,
                "C:C03:1": BorrowingAnnotation(
                    borrowing_id=a.next_borrowing_id(),
                    form_id="C:C03:1",
                    taxon_id="C",
                    concept_id="C03",
                    status="borrowed",
                    donor="B",
                    after_rule="Root->Proto_CD:CD1",
                    rationale="Anchored on edge that will reverse on reroot.",
                ),
            }
        },
    )
    reroot_tree(
        ws,
        rationale="Reroot on Proto_CD->A to verify forward remapping and reversed clearing.",
        asymmetry_evidence_summary="Comparative asymmetry test for borrowing ref remapping.",
        target_mode="split_edge",
        edge_parent_id="Proto_CD",
        edge_child_id="A",
    )
    assert ws.current_snapshot.borrowings["A:C01:1"].after_rule == "Root->A:A1"
    assert ws.current_snapshot.borrowings["C:C03:1"].after_rule is None


def test_collapsed_subclade_proto_not_duplicated_across_split_cognate_clusters() -> None:
    """Split cognate clusters containing different leaves of a collapsed subclade inject proto_af at most once."""
    concepts: dict[str, dict[str, tuple[str, ...]]] = {
        "C01": {
            "L1": ("f", "a", "l", "a"),
            "L2": ("f", "a", "l", "a"),
            "L3": ("k", "u", "m", "u"),  # lexical replacement in L3 split into cg2!
            "L4": ("p", "a", "l", "a"),
            "L5": ("p", "a", "l", "a"),
            "L6": ("k", "u", "m", "u"),
        }
    }
    ws = _make_ws("split_cluster_no_dup", ("L1", "L2", "L3", "L4", "L5", "L6"), concepts)
    propose_clade(
        ws,
        rationale="Group L2 and L3 as Proto_SE.",
        parent_id="Root",
        children=("L2", "L3"),
        proposed_node_id="Proto_SE",
    )
    proto_forms = {"C01": ("f", "a", "l", "a")}
    ws.commit_mutation(
        "commit_proto_and_split_clusters",
        "Commit Proto_SE proto-form and split C01 across two cognate clusters.",
        lambda snap, alloc: {
            "node_proto_lexicons": {
                **snap.node_proto_lexicons,
                "Proto_SE": NodeProtoLexiconState(
                    node_id="Proto_SE",
                    status="draft",
                    proto_forms_by_concept=proto_forms,
                    committed_at_rev=snap.rev + 1,
                    reconstructed_concept_count=1,
                    total_target_concepts=1,
                    unaccounted_column_rate=0.0,
                ),
            },
            "cognate_clusters": {
                **snap.cognate_clusters,
                "cg1": CognateClusterState(
                    cluster_id="cg1",
                    concept_id="C01",
                    form_ids=("L1:C01:1", "L2:C01:1", "L4:C01:1", "L5:C01:1"),
                    origin="agent_edited",
                    updated_at_rev=snap.rev + 1,
                ),
                "cg2": CognateClusterState(
                    cluster_id="cg2",
                    concept_id="C01",
                    form_ids=("L3:C01:1", "L6:C01:1"),
                    origin="agent_edited",
                    updated_at_rev=snap.rev + 1,
                ),
            },
        },
    )
    pats, _ = _extract_correspondence_patterns(ws, collapsed_subclades=("Proto_SE",))
    c01_groups_with_proto = {
        w.group_id
        for p in pats
        for w in p.witnesses
        if w.concept_id == "C01" and "Proto_SE" in w.reflexes
    }
    assert c01_groups_with_proto == {"cg1"}, (
        f"Expected Proto_SE C01 proto-form only in cg1 (never duplicated in cg2), got {c01_groups_with_proto}"
    )


def test_borrowing_remap_never_crosses_lineage_or_steals_parallel_dsl_rule() -> None:
    """Deleted or reversed borrowing rule refs clear to None instead of matching parallel DSL on donor or unrelated edges."""
    concepts: dict[str, dict[str, tuple[str, ...]]] = {
        f"C{i + 1:02d}": {
            "A": ("f", "a", "l", "a"),
            "B": ("f", "a", "l", "a"),
            "C": ("f", "a", "l", "a"),
            "D": ("f", "a", "l", "a"),
        }
        for i in range(4)
    }

    def _build_parallel_dsl_ws() -> FamilyWorkspace:
        ws_p = _make_ws("parallel_dsl_no_steal", ("A", "B", "C", "D"), concepts)
        propose_clade(
            ws_p,
            rationale="Group A and B.",
            parent_id="Root",
            children=("A", "B"),
            proposed_node_id="Proto_AB",
            defining_rules=({"rule_id": "AB1", "dsl": "p > f / _", "rationale": "Parallel p>f in AB."},),
        )
        propose_clade(
            ws_p,
            rationale="Group C and D.",
            parent_id="Root",
            children=("C", "D"),
            proposed_node_id="Proto_CD",
            defining_rules=({"rule_id": "CD1", "dsl": "p > f / _", "rationale": "Parallel p>f in CD."},),
        )
        ws_p.commit_mutation(
            "seed_parallel_rules_and_borrowings",
            "Install parallel-DSL rules on unrelated daughter edge and donor lineage, plus anchored borrowings.",
            lambda s, a: {
                "branch_rules": {
                    **s.branch_rules,
                    "Proto_CD->C": (
                        OrderedSoundRule(
                            rule_id="C_PAR",
                            dsl="p > f / _",
                            rationale="Independent parallel p>f on daughter edge.",
                        ),
                    ),
                },
                "borrowings": {
                    "C:C01:1": BorrowingAnnotation(
                        borrowing_id=a.next_borrowing_id(),
                        form_id="C:C01:1",
                        taxon_id="C",
                        concept_id="C01",
                        status="borrowed",
                        donor="B",
                        after_rule="Root->Proto_CD:CD1",
                        before_rule="CD1",
                        rationale="Anchored on Root->Proto_CD:CD1 (recipient lineage).",
                    ),
                    "C:C02:1": BorrowingAnnotation(
                        borrowing_id=a.next_borrowing_id(),
                        form_id="C:C02:1",
                        taxon_id="C",
                        concept_id="C02",
                        status="borrowed",
                        donor="B",
                        after_rule="CD1",
                        rationale="Bare rule_id CD1 on recipient lineage (must not steal donor AB1).",
                    ),
                },
            },
        )
        return ws_p

    # Case 1: dissolve_clade(Proto_CD, keep_daughter_rules=False) drops CD1.
    # Edge-qualified after_rule and bare before_rule MUST clear to None (never stolen by daughter C_PAR or donor AB1!).
    ws_diss = _build_parallel_dsl_ws()
    dissolve_clade(
        ws_diss,
        rationale="Dissolve Proto_CD dropping clade rule CD1.",
        node_id="Proto_CD",
        conflict_evidence_summary="Test parallel-DSL non-stealing on dissolve.",
        keep_daughter_rules=False,
    )
    assert ws_diss.current_snapshot.borrowings["C:C01:1"].after_rule is None
    assert ws_diss.current_snapshot.borrowings["C:C01:1"].before_rule is None

    # Case 2: reroot_tree(split_edge, Proto_CD->C) reverses Root->Proto_CD:CD1 into needs_reorientation.
    # Neither donor's AB1 nor daughter's C_PAR (both identical DSL "p > f / _") may steal any anchor!
    ws_reroot = _build_parallel_dsl_ws()
    reroot_tree(
        ws_reroot,
        rationale="Reroot on Proto_CD->C reversing CD1.",
        asymmetry_evidence_summary="Test parallel-DSL non-stealing on reroot.",
        target_mode="split_edge",
        edge_parent_id="Proto_CD",
        edge_child_id="C",
    )
    assert ws_reroot.current_snapshot.borrowings["C:C01:1"].after_rule is None
    assert ws_reroot.current_snapshot.borrowings["C:C01:1"].before_rule is None
    assert ws_reroot.current_snapshot.borrowings["C:C02:1"].after_rule is None

    # Case 3: move_subclade(C -> Proto_AB) detaches C from Proto_CD (collapsing Proto_CD into Root->D).
    # C's borrowing anchored on Root->Proto_CD:CD1 / bare CD1 MUST clear to None (never stolen by AB1 or C_PAR)!
    ws_move = _build_parallel_dsl_ws()
    move_subclade(
        ws_move,
        rationale="Move C under Proto_AB to verify parallel-DSL non-stealing on move_subclade.",
        node_id="C",
        new_parent_id="Proto_AB",
        dissolve_unary_old_parent=True,
    )
    assert ws_move.current_snapshot.borrowings["C:C01:1"].after_rule is None
    assert ws_move.current_snapshot.borrowings["C:C01:1"].before_rule is None
    assert ws_move.current_snapshot.borrowings["C:C02:1"].after_rule is None


# =============================================================================
# 6. Playbook & Registry Invariants
# =============================================================================


def test_playbook_iterative_agglomerative_loop_and_registry_unchanged() -> None:
    """family_workspace_prompt.md specifies iterative bottom-up agglomerative Phase 2-3 loop with 35 tools."""
    prompt = load_family_workspace_instructions()
    assert 'test_clade_consistency(node_id="Root")' in prompt
    assert "Agglomerative super-clade check" in prompt
    assert "collapsed committed subclades" in prompt
    assert "diagnose_root_asymmetries()" in prompt
    assert len(default_workspace_tool_registry().definitions()) == 35


# =============================================================================
# 7. Historical Benchmark Checkpoint Replays (run1_v2..run5_v2, strictly read-only)
# =============================================================================


@pytest.mark.skipif(not RUN1_CKPT.exists(), reason="run1_v2 checkpoint not present on disk.")
def test_replay_div1_fitch_conflicts_and_polytomy_root_neutralization() -> None:
    ws1 = _load_checkpoint_ws(RUN1_CKPT)
    diag = diagnose_root_asymmetries(ws1)
    assert diag["ranked_candidates"][0]["candidate_id"] == "promote_node:Root"
    assert diag["is_root_ambiguous"] is True
    assert len(diag["detected_merger_pairs"]) >= 5

    # True N02 beats false paraphyletic Proto_East under exact Fitch scoring with far fewer fake conflicts
    ws_n02 = FamilyWorkspace(ws1.wordlist_input)
    propose_clade(
        ws_n02,
        rationale="Replay true N02.",
        parent_id="Root",
        children=("L02", "L07", "L09", "L10"),
        proposed_node_id="N02",
    )
    c_n02 = run_clade_consistency(ws_n02, node_id="N02")

    ws_pe = FamilyWorkspace(ws1.wordlist_input)
    propose_clade(
        ws_pe,
        rationale="Replay false Proto_East.",
        parent_id="Root",
        children=("L07", "L09", "L10"),
        proposed_node_id="Proto_East",
    )
    c_pe = run_clade_consistency(ws_pe, node_id="Proto_East")

    assert c_n02["conflicting_witness_total"] <= 35  # down from 109!
    assert c_n02["consistent_weighted_score"] > c_pe["consistent_weighted_score"]


@pytest.mark.skipif(not RUN2_CKPT.exists(), reason="run2_v2 checkpoint not present on disk.")
def test_replay_div2_flat_root_top_clade_not_bogus_retention_split() -> None:
    ws2 = _load_checkpoint_ws(RUN2_CKPT)
    ws2_flat = FamilyWorkspace(ws2.wordlist_input)
    flat = run_clade_consistency(ws2_flat, node_id="Root")
    assert flat["alternative_clade_suggestions"]
    assert flat["alternative_clade_suggestions"][0]["candidate_clade"] == ["L08", "L09"]
    assert not any(
        set(a["partition"][0]) == {"L01", "L03", "L05", "L06", "L08", "L09"}
        for a in flat["alternative_clade_suggestions"]
    )


@pytest.mark.skipif(not RUN3_CKPT.exists(), reason="run3_v2 checkpoint not present on disk.")
def test_replay_div3_n06_fake_conflict_elimination() -> None:
    ws3 = _load_checkpoint_ws(RUN3_CKPT)
    ws3_flat = FamilyWorkspace(ws3.wordlist_input)
    propose_clade(
        ws3_flat,
        rationale="Replay true N06.",
        parent_id="Root",
        children=("L01", "L04", "L08"),
        proposed_node_id="N06",
    )
    c_n06 = run_clade_consistency(ws3_flat, node_id="N06")
    assert c_n06["conflicting_witness_total"] <= 5  # down from 28!
    assert c_n06["consistent_weighted_score"] > c_n06["conflicting_weighted_score"] * 10


@pytest.mark.skipif(not RUN4_CKPT.exists(), reason="run4_v2 checkpoint not present on disk.")
def test_replay_scale4_p19_homoplasy_and_p41_lost_trigger_guard() -> None:
    ws4 = _load_checkpoint_ws(RUN4_CKPT)
    pats4, _ = _extract_correspondence_patterns(ws4)
    p19 = next(p for p in pats4 if p.pattern_id == "P19")
    assert p19.is_conditioned_homoplasy_prone is True
    assert p19.is_merger_participant is False
    assert p19.specificity_bits <= 3.0

    diag4 = diagnose_root_asymmetries(ws4)
    assert "P41" not in {lt["pattern_id"] for lt in diag4["lost_trigger_witnesses"]}
    by_id = {c["candidate_id"]: c for c in diag4["ranked_candidates"]}
    assert by_id["promote_node:Root"]["lost_trigger_score"] == 0.0
    assert (
        by_id["promote_node:Root"]["directional_naturalness_score"]
        == by_id["split_edge:Root->L01"]["directional_naturalness_score"]
    )
    rank_ids = [c["candidate_id"] for c in diag4["ranked_candidates"]]
    assert rank_ids.index("promote_node:Root") < rank_ids.index("split_edge:Root->L01")


@pytest.mark.skipif(not RUN5_CKPT.exists(), reason="run5_v2 checkpoint not present on disk.")
def test_replay_scale5_partial_gap_mergers_and_case1_same_env_bleeding() -> None:
    ws5 = _load_checkpoint_ws(RUN5_CKPT)
    diag5 = diagnose_root_asymmetries(ws5)
    assert len(diag5["detected_merger_pairs"]) >= 1

    c_pr = run_clade_consistency(ws5, node_id="Proto_Round")
    assert any(
        v["clade_rule_id"] == "r8"
        and v["daughter_edge"] == "Proto_Round->L02"
        and v["daughter_rule_id"] == "r71"
        and v["violation_kind"] == "daughter_target_bled_by_clade_rule"
        for v in c_pr["chronology_prefix_violations"]
    )
