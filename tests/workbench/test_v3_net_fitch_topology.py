"""Unit and empirical benchmark tests for v3 Fix A:
- Exact net-Fitch clade discovery (nontrivial split rule, canonicalization, exact half-split tie orientation)
- Negative-net filtering & dissolution guard (propose_clade quick_consistency_preview)
- TestCladeConsistencyResult & topology_tools.py Pydantic forwarding of net_weighted_score
- Prompt guidance for net-Fitch dissolution guard & syllable-position anchors
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cognate_reconstruction.agent.instructions import load_family_workspace_instructions
from cognate_reconstruction.agent.tools.topology_tools import (
    ProposeCladeArgs,
    TestCladeConsistencyArgs,
    propose_clade_tool,
    test_clade_consistency_tool as run_clade_consistency_tool,
)
from cognate_reconstruction.ingestion.synthphylo import load_synthphylo_solver_input
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import NodeProtoLexiconState
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    propose_clade,
    test_clade_consistency as run_clade_consistency,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DIV1_DIR = REPO_ROOT / "runs" / "bench_muse_diverse" / "SYNTH_DIV1_FUSIONAL_ISO_10L"
DIV2_DIR = REPO_ROOT / "runs" / "bench_muse_diverse" / "SYNTH_DIV2_SPRACHBUND_10L"
DIV3_DIR = REPO_ROOT / "runs" / "bench_muse_diverse" / "SYNTH_DIV3_TONAL_SINO_10L"
ATONAL100_DIR = REPO_ROOT / "runs" / "bench_10lang_open" / "SYNTH_10LANG_ATONAL_100"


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


# =============================================================================
# 1. Nontrivial Split Rule: K == 3 (2|1) vs K >= 4 (2..K-2)
# =============================================================================


def test_k3_basal_split_never_flips_singleton_outgroup_into_candidate_clade() -> None:
    """When K == 3, candidate_clade MUST be the 2-taxon clade, never the 1-taxon outgroup."""
    codas = ("l", "m", "n", "r")
    # Put outgroup 'A' lexicographically first to ensure no sorting/size flip puts ['A'] in candidate_clade!
    concepts: dict[str, dict[str, tuple[str, ...]]] = {
        f"C{i + 1:02d}": {
            "A": ("p", "a", coda, "a"),
            "B": ("f", "a", coda, "a"),
            "C": ("f", "a", coda, "a"),
        }
        for i, coda in enumerate([codas[j % 4] for j in range(6)])
    }
    ws = _make_ws("k3_basal_orientation", ("A", "B", "C"), concepts)
    res = run_clade_consistency(ws, node_id="Root")
    assert res["net_weighted_score"] == 0.0
    alts = res["alternative_clade_suggestions"]
    assert len(alts) == 1
    top = alts[0]
    assert top["candidate_clade"] == ["B", "C"]
    assert top["partition"] == [["B", "C"], ["A"]]
    assert top["net_weighted_score"] > 0.0
    assert top["conflicting_weighted_score"] == 0.0
    assert top["weighted_specificity_score"] == top["net_weighted_score"]
    assert top["resolves_conflicting_witnesses"] == top["consistent_witness_count"]

    # Verify exact 1-for-1 parity after propose_clade
    prop = propose_clade(
        ws,
        rationale="Propose 2-taxon basal clade (B, C) under 3-way Root.",
        parent_id="Root",
        children=("B", "C"),
        proposed_node_id="Proto_BC",
    )
    audit = run_clade_consistency(ws, node_id="Proto_BC")
    assert audit["net_weighted_score"] == top["net_weighted_score"]
    assert audit["consistent_weighted_score"] == top["consistent_weighted_score"]
    assert audit["conflicting_weighted_score"] == top["conflicting_weighted_score"]
    assert prop["quick_consistency_preview"]["consistency_verdict"] == "net_positive"


def test_k3_uncommitted_subclade_outgroup_matches_audit_single_clade_exactly() -> None:
    """When K_units == 3 at Root and the 3rd child is an uncommitted multi-leaf subclade,
    candidate scoring matches _audit_single_clade 1-for-1 (both internal-leakage guard and len(outgroup_tips)==2)."""
    codas = ("l", "m", "n", "r")
    # Root -> (A, B, Sub_CD(C, D)):
    # - A & B share 'f', while C='p' and D='b' (2 distinct singleton outgroup states -> len(outgroup_tips)==2, max_o==1 -> 0 Fitch savings!)
    # - Sub_CD's C & D share internal 'x' while A='t', B='k' -> must NOT leak into (A, Sub_CD)!
    concepts: dict[str, dict[str, tuple[str, ...]]] = {
        f"C{i + 1:02d}": {
            "A": ("f", "a", "t", "a"),
            "B": ("f", "a", "k", "a"),
            "C": ("p", "a", "x", "a"),
            "D": ("b", "a", "x", "a"),
        }
        for i in range(6)
    }
    ws = _make_ws("k3_uncommitted_outgroup", ("A", "B", "C", "D"), concepts)
    propose_clade(
        ws,
        rationale="Create uncommitted Sub_CD(C, D) so Root has 3 direct children.",
        parent_id="Root",
        children=("C", "D"),
        proposed_node_id="Sub_CD",
    )
    root_res = run_clade_consistency(ws, node_id="Root")
    root_cands = [
        alt for alt in root_res["alternative_clade_suggestions"] if alt.get("for_clade_id") == "Root"
    ]
    assert root_cands == [], f"Expected 0 net-positive Root candidates, got {root_cands}"

    # Verify proposing (A, B) actually gets 0 synapomorphies in _audit_single_clade too!
    ws2 = _make_ws("k3_uncommitted_outgroup_check", ("A", "B", "C", "D"), concepts)
    propose_clade(
        ws2,
        rationale="Create uncommitted Sub_CD(C, D).",
        parent_id="Root",
        children=("C", "D"),
        proposed_node_id="Sub_CD",
    )
    propose_clade(
        ws2,
        rationale="Propose Proto_AB against uncommitted Sub_CD.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
    )
    audit_ab = run_clade_consistency(ws2, node_id="Proto_AB")
    assert audit_ab["net_weighted_score"] == 0.0

    # Now commit Sub_CD proto-lexicon (*p a x a) so Root has 3 operational tips {A, B, Sub_CD}:
    # Now len(outgroup_tips) == 1 -> Regime (b) applies cleanly to (A, B) vs (Sub_CD)!
    proto_forms = {f"C{i + 1:02d}": ("p", "a", "x", "a") for i in range(6)}
    ws.commit_mutation(
        "commit_sub_cd",
        "Commit Sub_CD proto-lexicon.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                **snap.node_proto_lexicons,
                "Sub_CD": NodeProtoLexiconState(
                    node_id="Sub_CD",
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
    root_res_after = run_clade_consistency(ws, node_id="Root")
    root_cands_after = [
        alt for alt in root_res_after["alternative_clade_suggestions"] if alt.get("for_clade_id") == "Root"
    ]
    assert len(root_cands_after) == 1
    assert root_cands_after[0]["candidate_clade"] == ["A", "B"]
    assert root_cands_after[0]["net_weighted_score"] > 0.0


def test_k_ge_4_strictly_excludes_trivial_pendant_splits() -> None:
    """When K >= 4, trivial (K-1)|1 pendant splits are NEVER returned even with massive leaf autapomorphies."""
    codas = ("l", "m", "n", "r")
    # E has massive private autapomorphies (p>f, t>s, k>x, a>o) across 8 concepts,
    # while A, B, C, D are completely identical (no nontrivial 2|3 split has any support).
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    for i in range(8):
        coda = codas[i % 4]
        concepts[f"C{i + 1:02d}"] = {
            "A": ("p", "a", "t", coda, "k"),
            "B": ("p", "a", "t", coda, "k"),
            "C": ("p", "a", "t", coda, "k"),
            "D": ("p", "a", "t", coda, "k"),
            "E": ("f", "o", "s", coda, "x"),
        }
    ws = _make_ws("k5_pendant_exclusion", ("A", "B", "C", "D", "E"), concepts)
    res = run_clade_consistency(ws, node_id="Root")
    assert res["alternative_clade_suggestions"] == []


# =============================================================================
# 2. Negative-Net Filtering, Close-Allophone Complements, & Exact Half-Split Ties
# =============================================================================


def test_all_negative_net_candidates_are_filtered_out() -> None:
    """When every nontrivial bipartition has net_weighted_score <= 0, return [] cleanly."""
    codas = ("l", "m", "n", "r")
    # 4 taxa with equal conflicting 2|2 signals across all 3 splits:
    # - P_AB (4 concepts): A,B='f' vs C,D='p'
    # - P_AC (4 concepts): A,C='x' vs B,D='k'
    # - P_AD (4 concepts): A,D='s' vs B,C='t'
    # Each split gets 1 supporting pattern (4w) and 2 conflicting patterns (8w) -> net < 0!
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    for i in range(4):
        coda = codas[i % 4]
        concepts[f"AB{i + 1:02d}"] = {
            "A": ("f", "a", coda, "a"),
            "B": ("f", "a", coda, "a"),
            "C": ("p", "a", coda, "a"),
            "D": ("p", "a", coda, "a"),
        }
        concepts[f"AC{i + 1:02d}"] = {
            "A": ("x", "e", coda, "e"),
            "B": ("k", "e", coda, "e"),
            "C": ("x", "e", coda, "e"),
            "D": ("k", "e", coda, "e"),
        }
        concepts[f"AD{i + 1:02d}"] = {
            "A": ("s", "u", coda, "u"),
            "B": ("t", "u", coda, "u"),
            "C": ("t", "u", coda, "u"),
            "D": ("s", "u", coda, "u"),
        }
    ws = _make_ws("all_negative_net_4way", ("A", "B", "C", "D"), concepts)
    res = run_clade_consistency(ws, node_id="Root")
    assert res["alternative_clade_suggestions"] == []


def test_close_allophone_complement_harvesting_and_exact_half_split_tie_orientation() -> None:
    """Harvesting majority states + close-allophone complements surfaces [E, F] under 6 taxa,
    and exact K/2 ties orient candidate_clade to the higher net_weighted_score side."""
    codas = ("l", "m", "n", "r")
    # Part A: 6 taxa where A..D share 'k' (majority size 4) and E='tʃ', F='ʃ' (disjoint close allophones, size 1 each!)
    c_alloph: dict[str, dict[str, tuple[str, ...]]] = {
        f"C{i + 1:02d}": {
            "A": ("k", "a", codas[i % 4], "a"),
            "B": ("k", "a", codas[i % 4], "a"),
            "C": ("k", "a", codas[i % 4], "a"),
            "D": ("k", "a", codas[i % 4], "a"),
            "E": ("tʃ", "a", codas[i % 4], "a"),
            "F": ("ʃ", "a", codas[i % 4], "a"),
        }
        for i in range(6)
    }
    ws_alloph = _make_ws("close_alloph_comp_6l", ("A", "B", "C", "D", "E", "F"), c_alloph)
    res_alloph = run_clade_consistency(ws_alloph, node_id="Root")
    assert res_alloph["alternative_clade_suggestions"]
    assert res_alloph["alternative_clade_suggestions"][0]["candidate_clade"] == ["E", "F"]
    assert res_alloph["alternative_clade_suggestions"][0]["net_weighted_score"] > 0.0

    # Part B: Exact K/2 tie (4 taxa: 2|2):
    # A, B retain 'k' (lexicographically smaller side), while C='tʃ' and D='ʃ' (disjoint close allophones!).
    # Scoring (A, B) gets delta_fitch=0 (max_o=1 -> 0 synapomorphies, net=0.0),
    # while scoring (C, D) gets close-allophone eff_delta_fitch=1 (positive net!).
    # Exact tie-breaking MUST orient candidate_clade to ['C', 'D']!
    c_tie: dict[str, dict[str, tuple[str, ...]]] = {
        f"T{i + 1:02d}": {
            "A": ("k", "a", codas[i % 4], "a"),
            "B": ("k", "a", codas[i % 4], "a"),
            "C": ("tʃ", "a", codas[i % 4], "a"),
            "D": ("ʃ", "a", codas[i % 4], "a"),
        }
        for i in range(6)
    }
    ws_tie = _make_ws("exact_half_split_tie_4l", ("A", "B", "C", "D"), c_tie)
    res_tie = run_clade_consistency(ws_tie, node_id="Root")
    assert len(res_tie["alternative_clade_suggestions"]) == 1
    top_tie = res_tie["alternative_clade_suggestions"][0]
    assert top_tie["candidate_clade"] == ["C", "D"]
    assert top_tie["partition"] == [["C", "D"], ["A", "B"]]
    assert top_tie["net_weighted_score"] > 0.0


# =============================================================================
# 3. Tool Wrappers & Prompt Contract Verification
# =============================================================================


def test_topology_tools_forward_net_weighted_score_and_consistency_verdict() -> None:
    """TestCladeConsistencyResult and ProposeCladeResult expose net_weighted_score,
    consistency_verdict, and consistency_advisory without Pydantic stripping."""
    codas = ("l", "m", "n", "r")
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    for i in range(6):
        coda = codas[i % 4]
        concepts[f"P{i + 1:02d}"] = {
            "A": ("f", "a", coda, "a"),
            "B": ("f", "a", coda, "a"),
            "C": ("p", "a", coda, "a"),
            "D": ("p", "a", coda, "a"),
        }
    for i in range(2):
        coda = codas[i % 4]
        concepts[f"Q{i + 1:02d}"] = {
            "A": ("s", "u", coda, "u"),
            "B": ("t", "u", coda, "u"),
            "C": ("s", "u", coda, "u"),
            "D": ("t", "u", coda, "u"),
        }
    ws = _make_ws("tools_pydantic_forwarding", ("A", "B", "C", "D"), concepts)

    # 1. Flat Root via test_clade_consistency_tool
    flat_res = run_clade_consistency_tool(
        TestCladeConsistencyArgs(node_id="Root"), ws, "call_flat"
    )
    assert flat_res.net_weighted_score == 0.0
    assert flat_res.alternative_clade_suggestions
    top_alt = flat_res.alternative_clade_suggestions[0]
    assert top_alt["candidate_clade"] == ["A", "B"]
    assert top_alt["net_weighted_score"] > 0.0
    assert top_alt["consistent_weighted_score"] > top_alt["conflicting_weighted_score"]
    assert "net=+" in top_alt["summary"]

    # 2. Conflict-dominated clade via propose_clade_tool + test_clade_consistency_tool
    prop_bad = propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose conflict-dominated clade (A, C) to verify dissolution advisory.",
            parent_id="Root",
            children=("A", "C"),
            proposed_node_id="Proto_AC",
        ),
        ws,
        "call_prop_bad",
    )
    preview_bad = prop_bad.quick_consistency_preview
    assert preview_bad["net_weighted_score"] < 0.0
    assert preview_bad["consistency_verdict"] == "conflict_dominated"
    assert "dissolve_clade" in preview_bad["consistency_advisory"]
    assert "polytomy" in preview_bad["consistency_advisory"]

    audit_bad = run_clade_consistency_tool(
        TestCladeConsistencyArgs(node_id="Proto_AC"), ws, "call_audit_bad"
    )
    assert audit_bad.net_weighted_score == pytest.approx(
        round(audit_bad.consistent_weighted_score - audit_bad.conflicting_weighted_score, 2)
    )
    assert audit_bad.net_weighted_score < 0.0

    # Whole-tree Root with internal clade also exposes aggregate net_weighted_score
    root_with_clade = run_clade_consistency_tool(
        TestCladeConsistencyArgs(node_id="Root"), ws, "call_root_with_clade"
    )
    assert root_with_clade.net_weighted_score == audit_bad.net_weighted_score

    # 3. Net-positive clade via propose_clade_tool
    ws_good = _make_ws("tools_pydantic_good", ("A", "B", "C", "D"), concepts)
    prop_good = propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose true net-positive clade (A, B) supported by p > f.",
            parent_id="Root",
            children=("A", "B"),
            proposed_node_id="Proto_AB",
        ),
        ws_good,
        "call_prop_good",
    )
    preview_good = prop_good.quick_consistency_preview
    assert preview_good["net_weighted_score"] > 0.0
    assert preview_good["consistency_verdict"] == "net_positive"
    assert "test_clade_consistency" in preview_good["consistency_advisory"]


def test_family_workspace_prompt_contains_net_fitch_guard_and_syllable_position_anchors() -> None:
    """Prompt explicitly documents exact net-Fitch ranking, negative-net dissolution guard,
    and syllable-position anchors while keeping $VOWEL[@stressed] intact."""
    prompt = load_family_workspace_instructions()
    assert "net_weighted_score = consistent_weighted_score - conflicting_weighted_score" in prompt
    assert "quick_consistency_preview.net_weighted_score" in prompt
    assert "conflict_dominated" in prompt
    assert "dissolve_clade" in prompt
    assert "@initial_syllable" in prompt
    assert "@final_syllable" in prompt
    assert "@penultimate_syllable" in prompt
    assert "$VOWEL[@stressed]" in prompt


# =============================================================================
# 4. Empirical Benchmark Verification (DIV1, DIV2, DIV3, ATONAL100)
# =============================================================================


@pytest.mark.skipif(not DIV1_DIR.exists(), reason="SYNTH_DIV1_FUSIONAL_ISO_10L not on disk.")
def test_empirical_div1_eliminates_false_l02_l03_and_surfaces_true_clades_and_n01_tie() -> None:
    """On DIV1 rev=0: false [L02, L03] is eliminated; true N02, N03, N01 surface with net > 0;
    5|5 tie orients to true N01 (+0.62); propose_clade flags [L02, L03] as conflict_dominated."""
    wl = load_synthphylo_solver_input(DIV1_DIR)
    ws = FamilyWorkspace(wl)
    flat = run_clade_consistency(ws, node_id="Root")
    alts = flat["alternative_clade_suggestions"]
    assert len(alts) == 5

    cand_sets = [set(a["candidate_clade"]) for a in alts]
    # False [L02, L03] (net < 0) MUST NOT appear!
    assert {"L02", "L03"} not in cand_sets
    # No trivial (K-1)|1 split
    assert all(2 <= len(a["candidate_clade"]) <= len(wl.taxa) - 2 for a in alts)
    # Strictly positive net_weighted_score in descending order
    nets = [a["net_weighted_score"] for a in alts]
    assert all(n > 0.0 for n in nets)
    assert nets == sorted(nets, reverse=True)

    # True N02, N03, and 5|5 tie-oriented N01 all surface in top-5
    assert {"L02", "L07", "L09", "L10"} in cand_sets  # true N02
    assert {"L07", "L09"} in cand_sets  # true N03
    n01_alt = next(a for a in alts if set(a["candidate_clade"]) == {"L02", "L07", "L08", "L09", "L10"})
    assert n01_alt["net_weighted_score"] == pytest.approx(0.62, abs=0.05)

    # Exact 1-for-1 parity on true N02 + net_positive verdict
    ws_n02 = FamilyWorkspace(wl)
    prop_n02 = propose_clade(
        ws_n02,
        rationale="Propose true N02 on DIV1.",
        parent_id="Root",
        children=("L02", "L07", "L09", "L10"),
        proposed_node_id="N02",
    )
    n02_alt = next(a for a in alts if set(a["candidate_clade"]) == {"L02", "L07", "L09", "L10"})
    assert prop_n02["quick_consistency_preview"]["net_weighted_score"] == n02_alt["net_weighted_score"]
    assert prop_n02["quick_consistency_preview"]["consistency_verdict"] == "net_positive"

    # False [L02, L03] receives conflict_dominated verdict & dissolve_clade advisory
    ws_bad = FamilyWorkspace(wl)
    prop_bad = propose_clade(
        ws_bad,
        rationale="Propose false [L02, L03] on DIV1 to test negative-net guard.",
        parent_id="Root",
        children=("L02", "L03"),
        proposed_node_id="False_L02_L03",
    )
    prev_bad = prop_bad["quick_consistency_preview"]
    assert prev_bad["net_weighted_score"] < 0.0
    assert prev_bad["consistency_verdict"] == "conflict_dominated"
    assert "dissolve_clade" in prev_bad["consistency_advisory"]


@pytest.mark.skipif(not DIV2_DIR.exists(), reason="SYNTH_DIV2_SPRACHBUND_10L not on disk.")
def test_empirical_div2_ranks_true_n06_n05_n03_top3() -> None:
    """On DIV2 rev=0, top-3 candidates are 100% true clades: N06 #1, N05 #2, N03 #3."""
    wl = load_synthphylo_solver_input(DIV2_DIR)
    ws = FamilyWorkspace(wl)
    flat = run_clade_consistency(ws, node_id="Root")
    alts = flat["alternative_clade_suggestions"]
    assert len(alts) >= 3
    assert alts[0]["candidate_clade"] == ["L08", "L09"]  # true N06
    assert alts[1]["candidate_clade"] == ["L06", "L08", "L09"]  # true N05
    assert alts[2]["candidate_clade"] == ["L04", "L07", "L10"]  # true N03


@pytest.mark.skipif(not DIV3_DIR.exists(), reason="SYNTH_DIV3_TONAL_SINO_10L not on disk.")
def test_empirical_div3_ranks_true_n06_first() -> None:
    """On DIV3 rev=0, true N06=['L01', 'L04', 'L08'] ranks #1 with >400 net score."""
    wl = load_synthphylo_solver_input(DIV3_DIR)
    ws = FamilyWorkspace(wl)
    flat = run_clade_consistency(ws, node_id="Root")
    alts = flat["alternative_clade_suggestions"]
    assert alts
    assert alts[0]["candidate_clade"] == ["L01", "L04", "L08"]
    assert alts[0]["net_weighted_score"] > 400.0


@pytest.mark.skipif(not ATONAL100_DIR.exists(), reason="SYNTH_10LANG_ATONAL_100 not on disk.")
def test_empirical_atonal100_ranks_true_n02_first() -> None:
    """On ATONAL100 rev=0, true N02=['L03', 'L06', 'L07', 'L10'] ranks #1."""
    wl = load_synthphylo_solver_input(ATONAL100_DIR)
    ws = FamilyWorkspace(wl)
    flat = run_clade_consistency(ws, node_id="Root")
    alts = flat["alternative_clade_suggestions"]
    assert alts
    assert alts[0]["candidate_clade"] == ["L03", "L06", "L07", "L10"]
    assert alts[0]["net_weighted_score"] > 250.0
