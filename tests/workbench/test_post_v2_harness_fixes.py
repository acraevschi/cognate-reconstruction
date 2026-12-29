"""Unit and historical-checkpoint replay tests for post-v2 harness fixes (Fixes 1, 2a, 2b, 3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction.agent.family_orchestrator import FamilySessionOrchestrator
from cognate_reconstruction.agent.providers.litellm_provider import (
    _prepare_gemini_tool_parameters,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    CommitNodeProtoLexiconArgs,
    WorkspaceTestProtoAssemblyArgs,
    _build_node_units_v3_map,
    commit_node_proto_lexicon,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    FinalizeReconstructionArgs,
    _declares_root_placement_ambiguity,
    finalize_reconstruction,
)
from cognate_reconstruction.alignment.correspondence_sets import build_correspondence_sets
from cognate_reconstruction.evaluation.substance_critic import (
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.phonology.conservatism import (
    compute_child_conservatism_reports,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    WorkspaceEvent,
    WorkspaceSnapshot,
)
from cognate_reconstruction.traversal.checkpoint import FamilyCheckpoint
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    diagnose_root_asymmetries,
    propose_clade,
    revert_workspace,
    test_clade_consistency as run_clade_consistency,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_V2_DIR = REPO_ROOT / "runs" / "bench_muse_diverse"


def _load_v2_workspace(run_dirname: str) -> tuple[FamilyWorkspace, dict[str, Any]]:
    cp_path = BENCH_V2_DIR / run_dirname / "checkpoint.json"
    if not cp_path.exists():
        pytest.skip(f"Historical benchmark checkpoint not present: {cp_path}")
    raw_text = cp_path.read_text(encoding="utf-8")
    raw_json = json.loads(raw_text)
    cp = FamilyCheckpoint.model_validate_json(raw_text)
    ss = cp.workspace_session
    assert ss is not None
    ws = FamilyWorkspace.from_checkpoint_state(
        ss.wordlist_input,
        latest_snapshot=ss.latest_snapshot,
        delta_journal=ss.delta_journal,
        id_counters=ss.id_counters,
        stored_node_hypotheses=ss.stored_node_hypotheses,
        units_v3_id_maps=ss.units_v3_id_maps,
    )
    return ws, raw_json


def _make_wordlist(
    dataset_id: str,
    forms_by_taxon: dict[str, dict[str, tuple[str, ...]]],
) -> WordlistInput:
    taxa = tuple(TaxonSpec(taxon_id=tid, origin="attested") for tid in sorted(forms_by_taxon))
    concept_ids = tuple(
        sorted({cid for cmap in forms_by_taxon.values() for cid in cmap})
    )
    forms: list[InputForm] = []
    for tid in sorted(forms_by_taxon):
        for cid in concept_ids:
            segs = forms_by_taxon[tid].get(cid)
            if segs is not None:
                forms.append(
                    InputForm(
                        form_id=f"F_{tid}_{cid}_01",
                        taxon_id=tid,
                        concept_id=cid,
                        segments=segs,
                        origin="attested",
                    )
                )
    return WordlistInput(
        dataset_id=dataset_id,
        taxa=taxa,
        concept_ids=concept_ids,
        forms=tuple(forms),
    )


def _commit_simple_root_workspace(
    forms_by_taxon: dict[str, dict[str, tuple[str, ...]]],
    *,
    dataset_id: str = "test_simple",
    residue_witness_child_id: str | None = None,
) -> FamilyWorkspace:
    wl = _make_wordlist(dataset_id, forms_by_taxon)
    ws = FamilyWorkspace(wl)
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_policy="retain_from_witness",
            residue_witness_child_id=residue_witness_child_id,
        ),
        ws,
        "test_asm",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit baseline Root proto-lexicon for unit test verification.",
            node_id="Root",
            hypothesis_id=asm.hypothesis_id,
        ),
        ws,
        "test_commit",
    )
    return ws


# =============================================================================
# Fix 1 — propose_clade Quick Consistency Preview
# =============================================================================


def test_propose_clade_quick_preview_untruncated_conflicts_and_weighted_scores() -> None:
    """quick_consistency_preview must report untruncated conflict counts & weighted scores."""
    # True split: (A, B) vs (C, D) across 6 distinct shared-innovation patterns
    # (p>f, t>s, k>x, b>v, d>z, g>ɣ in AB) so proposing false clade (A, C) triggers >= 6
    # distinct cross-branch conflict patterns (> max_conflicts=3!).
    ab_map = {"p": "f", "t": "s", "k": "x", "b": "v", "d": "z", "g": "ɣ"}
    onsets = ("p", "t", "k", "b", "d", "g")
    vowels = ("a", "i", "u", "e", "o")
    codas = ("n", "l", "r", "m")
    forms_by_taxon: dict[str, dict[str, tuple[str, ...]]] = {t: {} for t in ("A", "B", "C", "D")}
    idx = 0
    for onset in onsets:
        for k in range(5):
            idx += 1
            cid = f"C{idx:03d}"
            v1 = vowels[k % len(vowels)]
            c2 = codas[k % len(codas)]
            v2 = vowels[(k + 2) % len(vowels)]
            base = (onset, v1, c2, v2)
            ab = (ab_map[onset], v1, c2, v2)
            forms_by_taxon["A"][cid] = ab
            forms_by_taxon["B"][cid] = ab
            forms_by_taxon["C"][cid] = base
            forms_by_taxon["D"][cid] = base

    ws_false = FamilyWorkspace(_make_wordlist("fix1_false", forms_by_taxon))
    prop_false = propose_clade(
        ws_false,
        rationale="Test false clade (A, C) to verify untruncated conflict count and weighted scores.",
        parent_id="Root",
        children=("A", "C"),
        proposed_node_id="Proto_AC",
    )
    full_false = run_clade_consistency(
        ws_false,
        node_id="Proto_AC",
        include_member_examples=False,
        max_conflicts=50,
    )
    preview_false = prop_false["quick_consistency_preview"]
    assert full_false["total_cross_branch_conflict_patterns"] >= 6
    assert preview_false["cross_branch_conflict_count"] == full_false["total_cross_branch_conflict_patterns"]
    assert preview_false["cross_branch_conflict_count"] > 3
    assert preview_false["consistent_weighted_score"] == full_false["consistent_weighted_score"]
    assert preview_false["conflicting_weighted_score"] == full_false["conflicting_weighted_score"]
    assert preview_false["net_weighted_score"] == round(
        full_false["consistent_weighted_score"] - full_false["conflicting_weighted_score"], 2
    )
    assert preview_false["net_weighted_score"] < 0.0

    ws_true = FamilyWorkspace(_make_wordlist("fix1_true", forms_by_taxon))
    prop_true = propose_clade(
        ws_true,
        rationale="Test true clade (A, B) to verify positive net_weighted_score and zero conflicts.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
    )
    full_true = run_clade_consistency(
        ws_true,
        node_id="Proto_AB",
        include_member_examples=False,
        max_conflicts=50,
    )
    preview_true = prop_true["quick_consistency_preview"]
    assert preview_true["cross_branch_conflict_count"] == 0
    assert preview_true["consistent_weighted_score"] == full_true["consistent_weighted_score"]
    assert preview_true["conflicting_weighted_score"] == full_true["conflicting_weighted_score"]
    assert preview_true["net_weighted_score"] == round(
        full_true["consistent_weighted_score"] - full_true["conflicting_weighted_score"], 2
    )
    assert preview_true["net_weighted_score"] > 0.0


# =============================================================================
# Fix 2a — Fusional -s coda_erosion Inversion
# =============================================================================


def test_conservatism_fusional_s_deletion_flags_deleter_not_retainer() -> None:
    """In a fusional -s family, -s retainers must not be flagged while -s deleters are flagged."""
    onsets = ("p", "t", "k", "m", "n", "l", "r", "s")
    vowels = ("a", "e", "i", "o", "u")
    medials = ("t", "k", "p", "n", "l", "r")
    singleton_noise = ("p", "t", "k", "m", "n", "r")
    n_concepts = 60

    forms_by_taxon: dict[str, list[tuple[str, ...]]] = {
        "Cons1": [],
        "Cons2": [],
        "Mutant_j": [],
        "Deleter": [],
    }
    concept_forms: dict[str, dict[str, tuple[str, ...]]] = {
        tid: {} for tid in forms_by_taxon
    }
    for i in range(n_concepts):
        cid = f"C{i:03d}"
        c1 = onsets[i % len(onsets)]
        v1 = vowels[i % len(vowels)]
        c2 = medials[(i * 3) % len(medials)]
        v2 = vowels[(i + 2) % len(vowels)]
        # 50/60 stems end in fusional -s; 6/60 end in varied stem codas; 4/60 open
        if i < 50:
            cons1 = (c1, v1, c2, v2, "s")
            cons2 = (c1, v1, c2, v2, "s")
            # Mutant_j shifts half of -s -> -j (2 recurrent coda types: s, j)
            mut = (c1, v1, c2, v2, "j" if i % 2 == 0 else "s")
            # Deleter drops -s completely on 48/50 stems (only keeps 2 -s forms)
            dele = (c1, v1, c2, v2) if i < 48 else (c1, v1, c2, v2, "s")
        elif i < 56:
            # 6 distinct singleton codas -> boosts raw coda types & conditional entropy in Mutant_j & Deleter
            noise_c = singleton_noise[i - 50]
            cons1 = (c1, v1, c2, v2, "s")
            cons2 = (c1, v1, c2, v2, "s")
            mut = (c1, v1, c2, v2, noise_c)
            dele = (c1, v1, c2, v2, noise_c)
        else:
            cons1 = (c1, v1, c2, v2)
            cons2 = (c1, v1, c2, v2)
            mut = (c1, v1, c2, v2)
            dele = (c1, v1, c2, v2)

        for tid, segs in (
            ("Cons1", cons1),
            ("Cons2", cons2),
            ("Mutant_j", mut),
            ("Deleter", dele),
        ):
            forms_by_taxon[tid].append(segs)
            concept_forms[tid][cid] = segs

    reports = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            forms_by_taxon,
            taxon_order=("Cons1", "Cons2", "Mutant_j", "Deleter"),
            concept_forms_by_taxon=concept_forms,
        )
    }
    # Cons1 and Cons2 retain fusional -s and must NOT be falsely flagged with coda_erosion
    assert "coda_erosion" not in reports["Cons1"].erosion_flags
    assert "coda_erosion" not in reports["Cons2"].erosion_flags
    # Deleter drops -s (high pair_coda_loss_rate, low eff_cr) despite high residual conditional coda entropy
    assert "coda_erosion" in reports["Deleter"].erosion_flags


def test_conservatism_recurrent_coda_place_neutralization_still_flags() -> None:
    """Multi-place coda families (e.g. -p/-t/-k/-m/-n/-ŋ) must still flag stop-neutralizers."""
    onsets = ("p", "t", "k", "m", "n", "l")
    vowels = ("a", "e", "i", "o", "u")
    codas = ("p", "t", "k", "m", "n", "ŋ")
    forms_by_taxon: dict[str, list[tuple[str, ...]]] = {
        "ConsA": [],
        "ConsB": [],
        "Neut": [],
    }
    concept_forms: dict[str, dict[str, tuple[str, ...]]] = {
        tid: {} for tid in forms_by_taxon
    }
    for i in range(60):
        cid = f"C{i:03d}"
        c1 = onsets[i % len(onsets)]
        v1 = vowels[i % len(vowels)]
        coda = codas[i % len(codas)]
        base = (c1, v1, coda)
        neut_coda = "ʔ" if coda in ("p", "t", "k") else "n"
        neut = (c1, v1, neut_coda)
        for tid, segs in (("ConsA", base), ("ConsB", base), ("Neut", neut)):
            forms_by_taxon[tid].append(segs)
            concept_forms[tid][cid] = segs

    reports = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            forms_by_taxon,
            taxon_order=("ConsA", "ConsB", "Neut"),
            concept_forms_by_taxon=concept_forms,
        )
    }
    assert "coda_erosion" not in reports["ConsA"].erosion_flags
    assert "coda_erosion" not in reports["ConsB"].erosion_flags
    assert "coda_erosion" in reports["Neut"].erosion_flags


def test_conservatism_replay_runs_1_to_5_in_memory() -> None:
    """In-memory replay on Runs 1-5 checkpoints verifies Fix 2a fixes Run 4 & Run 1 with 0 regressions."""
    # Run 4: clears false coda_erosion on L01 & L03; flags L02, L05 (leaves) & Proto_25 (Root)
    ws4, _ = _load_v2_workspace("run4_v2_scale4_hard_fusional_6l")
    taxa4 = sorted(ws4.taxa_by_id)
    cf4 = {t: {} for t in taxa4}
    fb4 = {t: [] for t in taxa4}
    for f in ws4.wordlist_input.forms:
        fb4[f.taxon_id].append(f.segments)
        cf4[f.taxon_id].setdefault(f.concept_id, f.segments)
    reps4 = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            fb4, taxon_order=taxa4, concept_forms_by_taxon=cf4
        )
    }
    assert "coda_erosion" not in reps4["L01"].erosion_flags
    assert "coda_erosion" not in reps4["L03"].erosion_flags
    assert "coda_erosion" in reps4["L02"].erosion_flags
    assert "coda_erosion" in reps4["L05"].erosion_flags

    # Also verify Root children on Run 4 (Proto_25 flagged, L01 & L03 clean of coda_erosion)
    cids4, aln4, res4, _ = _build_node_units_v3_map(ws4, "Root")
    inv4 = build_correspondence_sets(aln4, node_ids=cids4)
    pats4 = inv4.recurrence_patterns if inv4.recurrence_patterns else inv4.sets
    root_reps4 = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            {c: [f.segments for fl in res4[c].values() for f in fl] for c in cids4},
            correspondence_tuples=[cs.segments for cs in pats4 for _ in range(max(1, cs.support))],
            taxon_order=cids4,
            concept_forms_by_taxon={
                c: {cid: fl[0].segments for cid, fl in res4[c].items() if fl} for c in cids4
            },
        )
    }
    assert "coda_erosion" not in root_reps4["L01"].erosion_flags
    assert "coda_erosion" not in root_reps4["L03"].erosion_flags
    assert "coda_erosion" in root_reps4["Proto_25"].erosion_flags

    # Run 1: flags genuine -s deleters L02 & L03
    ws1, _ = _load_v2_workspace("run1_v2_div1_fusional_iso_10l")
    taxa1 = sorted(ws1.taxa_by_id)
    cf1 = {t: {} for t in taxa1}
    fb1 = {t: [] for t in taxa1}
    for f in ws1.wordlist_input.forms:
        fb1[f.taxon_id].append(f.segments)
        cf1[f.taxon_id].setdefault(f.concept_id, f.segments)
    reps1 = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            fb1, taxon_order=taxa1, concept_forms_by_taxon=cf1
        )
    }
    assert "coda_erosion" in reps1["L02"].erosion_flags
    assert "coda_erosion" in reps1["L03"].erosion_flags

    # Run 3: stop-eroding L05 & L07 remain flagged; conservative multi-place sisters clean
    ws3, _ = _load_v2_workspace("run3_v2_div3_tonal_sino_10l")
    taxa3 = sorted(ws3.taxa_by_id)
    cf3 = {t: {} for t in taxa3}
    fb3 = {t: [] for t in taxa3}
    for f in ws3.wordlist_input.forms:
        fb3[f.taxon_id].append(f.segments)
        cf3[f.taxon_id].setdefault(f.concept_id, f.segments)
    reps3 = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            fb3, taxon_order=taxa3, concept_forms_by_taxon=cf3
        )
    }
    assert "coda_erosion" in reps3["L05"].erosion_flags
    assert "coda_erosion" in reps3["L07"].erosion_flags
    for clean_tid in ("L01", "L02", "L03", "L04", "L06", "L08", "L09", "L10"):
        assert "coda_erosion" not in reps3[clean_tid].erosion_flags

    # Runs 2 & 5: zero coda_erosion false positives across all leaves
    for run_dir in ("run2_v2_div2_sprachbund_10l", "run5_v2_scale5_easy_atonal_15l"):
        ws, _ = _load_v2_workspace(run_dir)
        taxa = sorted(ws.taxa_by_id)
        cf = {t: {} for t in taxa}
        fb = {t: [] for t in taxa}
        for f in ws.wordlist_input.forms:
            fb[f.taxon_id].append(f.segments)
            cf[f.taxon_id].setdefault(f.concept_id, f.segments)
        reps = compute_child_conservatism_reports(
            fb, taxon_order=taxa, concept_forms_by_taxon=cf
        )
        assert all("coda_erosion" not in r.erosion_flags for r in reps)


# =============================================================================
# Fix 2b — Strict Flag-Cleanliness in eroding_residue_witness
# =============================================================================


def test_substance_critic_skips_eroding_witness_when_better_sister_shares_structural_flag() -> None:
    """Never recommend a sister carrying the same structural erosion flag (e.g. vowel_apocope)."""
    # Cons retains final vowel (but let's make BOTH ApocHi and ApocLo apocopate, with Cons
    # having lower score due to severe consonant collapse so ApocHi outranks Cons, OR test
    # directly with two apocopating sisters + one vowel-retaining sister that collapses contrasts).
    # Specifically: A_keep keeps final V but collapses all stops p,t,k,b,d,g -> t (contrast_collapse,
    # lower score than ApocHi); ApocHi and ApocLo both drop final V (vowel_apocope), with ApocHi
    # having a slightly richer vowel inventory than ApocLo. When ApocLo is chosen as witness,
    # ApocHi shares structural flag 'vowel_apocope' so MUST NOT be recommended, and A_keep has
    # lower score + different flag so MUST NOT be recommended either.
    onsets = ("p", "t", "k", "b", "d", "g")
    vowels = ("a", "e", "i", "o", "u")
    medials = ("m", "n", "l", "r")
    forms: dict[str, dict[str, tuple[str, ...]]] = {
        "ApocHi": {},
        "ApocLo": {},
        "A_keep": {},
    }
    for i in range(24):
        cid = f"C{i:03d}"
        c1 = onsets[i % len(onsets)]
        v1 = vowels[i % len(vowels)]
        c2 = medials[i % len(medials)]
        v2 = vowels[(i + 1) % len(vowels)]
        forms["A_keep"][cid] = ("t", v1, "n", v2)  # retains V2 but collapses onsets+medials!
        forms["ApocHi"][cid] = (c1, v1, c2)  # apocopates V2, keeps full consonant inventory
        # ApocLo also apocopates V2 and merges e->i (slightly lower entropy/score than ApocHi,
        # no extra structural flag, and slightly different reflexes to leave residue columns)
        v1_lo = "i" if v1 == "e" else v1
        forms["ApocLo"][cid] = (c1, v1_lo, c2)

    ws = _commit_simple_root_workspace(
        forms, dataset_id="fix2b_shared_apoc", residue_witness_child_id="ApocLo"
    )
    # Confirm our fixture actually sets up vowel_apocope on both ApocHi & ApocLo with ApocHi > ApocLo
    reps = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            {t: list(m.values()) for t, m in forms.items()},
            taxon_order=("A_keep", "ApocHi", "ApocLo"),
            concept_forms_by_taxon=forms,
        )
    }
    assert "vowel_apocope" in reps["ApocHi"].erosion_flags
    assert "vowel_apocope" in reps["ApocLo"].erosion_flags
    assert reps["ApocHi"].conservatism_score > reps["ApocLo"].conservatism_score + 0.05

    audit = evaluate_real_run_substance_v2(ws)
    erw = [f for f in audit.findings if f.check_kind == "eroding_residue_witness"]
    assert erw == []


def test_substance_critic_emits_eroding_witness_when_strictly_cleaner_sister_exists() -> None:
    """When a strictly flag-cleaner, higher-scoring sister exists, emit eroding_residue_witness."""
    onsets = ("p", "t", "k", "b", "d", "g")
    vowels = ("a", "e", "i", "o", "u")
    medials = ("m", "n", "l", "r")
    forms: dict[str, dict[str, tuple[str, ...]]] = {
        "Clean": {},
        "Apoc": {},
        "Sister": {},
    }
    for i in range(24):
        cid = f"C{i:03d}"
        c1 = onsets[i % len(onsets)]
        v1 = vowels[i % len(vowels)]
        c2 = medials[i % len(medials)]
        v2 = vowels[(i + 1) % len(vowels)]
        forms["Clean"][cid] = (c1, v1, c2, v2)
        forms["Sister"][cid] = (c1, v1, c2, v2)
        forms["Apoc"][cid] = (c1, v1, c2)

    ws = _commit_simple_root_workspace(
        forms, dataset_id="fix2b_clean_cand", residue_witness_child_id="Apoc"
    )
    audit = evaluate_real_run_substance_v2(ws)
    erw = [f for f in audit.findings if f.check_kind == "eroding_residue_witness"]
    assert len(erw) == 1
    assert erw[0].subject_id == "Apoc"
    assert erw[0].evidence["recommended_witness"] in ("Clean", "Sister")


def test_substance_critic_replay_run1_and_run2_eroding_residue_witness() -> None:
    """Run 1 Root detects apocopated Proto_East recommending clean L08; Run 2 Root keeps clean-L02 advisory."""
    ws1, _ = _load_v2_workspace("run1_v2_div1_fusional_iso_10l")
    rep1 = evaluate_real_run_substance_v2(ws1)
    erw1 = [f for f in rep1.findings if f.check_kind == "eroding_residue_witness"]
    assert len(erw1) == 1
    assert erw1[0].node_id == "Root"
    assert erw1[0].subject_id == "Proto_East"
    assert erw1[0].evidence["selected_erosion_flags"] == ["vowel_apocope"]
    assert erw1[0].evidence["recommended_witness"] == "L08"

    ws2, _ = _load_v2_workspace("run2_v2_div2_sprachbund_10l")
    rep2 = evaluate_real_run_substance_v2(ws2)
    erw2 = [f for f in rep2.findings if f.check_kind == "eroding_residue_witness"]
    assert len(erw2) == 1
    assert erw2[0].node_id == "Root"
    assert erw2[0].subject_id == "Proto_East"
    assert erw2[0].evidence["recommended_witness"] == "L02"


# =============================================================================
# Fix 3 (Workspace Side) — Persisting declared_ambiguities & root_ambiguity_declared
# =============================================================================


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Real Run 1, 2, 4, 5 root-placement ambiguity strings -> True
        (
            "Root placement: split_edge Root->L06 and Root->L03 tie within margin, no decisive merger asymmetry",
            True,
        ),
        (
            "Root placement ambiguous between West2 vs rest and L02 outgroup, per diagnose_root_asymmetries tie",
            True,
        ),
        (
            "Root placement ambiguous: diagnose_root_asymmetries top candidates Root->L01 and Root->L03 tie within margin; honest Root polytomy retained.",
            True,
        ),
        (
            "Root placement ambiguous: top candidates tie; honest Root polytomy retained.",
            True,
        ),
        (
            "Root placement: top asymmetry candidates tie, retained as honest 5-way polytomy",
            True,
        ),
        ("Root placement ambiguous, retained as polytomy", True),
        ("Honest 4-way root polytomy retained due to no decisive merger", True),
        ("Basal root polarity underdetermined; equally parsimonious across clades", True),
        ("Rooting is uncertain across the three primary branches", True),
        # Real Run 3 non-root-placement strings -> False
        (
            "Root to Proto_BC tone mapping is onset-conditioned and not fully captured by segmental tone rules",
            False,
        ),
        (
            "Root to Proto_BC tone mapping is onset-conditioned and only approximated by unconditioned tone rules",
            False,
        ),
        ("Root to Proto_BC tone mapping is ambiguous", False),
        ("Several concepts show lexical replacement across A vs BC", False),
        # Non-root-placement ambiguities from Runs 1, 2, 4, 5 -> False
        ("Semantic shift direction CONCEPT_054 <-> CONCEPT_095 ambiguous.", False),
        (
            "Root proto-forms for concepts with competing lexical replacements across the polytomy are uncertain",
            False,
        ),
        ("Proto_West2 internal structure is a polytomy", False),
        # Explicit negations -> False
        ("Root placement is not ambiguous", False),
        ("Root placement unambiguous based on *q,*k>k merger", False),
        ("No root ambiguity detected in asymmetry diagnostic", False),
        ("Rooting is unambiguous and well-rooted", False),
        ("Root placement has no ties", False),
        ("", False),
    ],
)
def test_declares_root_placement_ambiguity_parser(text: str, expected: bool) -> None:
    assert _declares_root_placement_ambiguity(text) is expected


def test_finalize_reconstruction_schema_rationale_first_order() -> None:
    expected_keys = [
        "rationale",
        "summary_notes",
        "declared_ambiguities",
        "declare_root_ambiguous",
    ]
    raw_schema = FinalizeReconstructionArgs.model_json_schema()
    gem_schema = _prepare_gemini_tool_parameters(raw_schema)
    for schema in (raw_schema, gem_schema):
        assert list(schema["properties"].keys()) == expected_keys
        assert schema["required"][0] == "rationale"
        assert schema["properties"]["rationale"]["minLength"] == 16


def _build_identical_converged_workspace(dataset_id: str) -> FamilyWorkspace:
    """Build a 3-taxon identical-form workspace that passes R07 v2 with 0 blocking defects."""
    stems = [
        ("p", "a", "t", "a"),
        ("k", "i", "n", "u"),
        ("t", "o", "l", "a"),
        ("m", "u", "r", "i"),
        ("s", "e", "k", "o"),
        ("n", "a", "p", "u"),
        ("l", "i", "m", "a"),
        ("r", "a", "k", "e"),
        ("p", "o", "m", "u"),
        ("t", "e", "n", "i"),
        ("k", "a", "l", "o"),
        ("m", "i", "s", "a"),
    ]
    forms: dict[str, dict[str, tuple[str, ...]]] = {t: {} for t in ("A", "B", "C")}
    for idx, segs in enumerate(stems, start=1):
        cid = f"C{idx:03d}"
        for t in ("A", "B", "C"):
            forms[t][cid] = segs
    return _commit_simple_root_workspace(forms, dataset_id=dataset_id)


def test_finalize_reconstruction_persists_ambiguities_notes_and_root_flag_and_revert() -> None:
    # (a) Explicit declare_root_ambiguous=True + session_finalized payload_excerpt
    events_a: list[WorkspaceEvent] = []
    ws_a = _build_identical_converged_workspace("fix3_explicit")
    ws_a.add_event_listener(events_a.append)
    pre_rev = ws_a.rev
    res_a = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="All nodes and forms converged; declaring root ambiguity explicitly.",
            summary_notes="Honest 3-way polytomy with zero divergence.",
            declared_ambiguities=(),
            declare_root_ambiguous=True,
        ),
        ws_a,
        "fin_a",
    )
    assert res_a.accepted is True
    assert ws_a.root_ambiguity_declared is True
    assert ws_a.declared_ambiguities == ()
    assert ws_a.final_summary_notes == "Honest 3-way polytomy with zero divergence."
    fin_events_a = [ev for ev in events_a if ev.kind == "session_finalized"]
    assert len(fin_events_a) == 1
    assert fin_events_a[0].payload_excerpt["root_ambiguity_declared"] is True
    assert fin_events_a[0].payload_excerpt["declared_ambiguities"] == []
    assert (
        fin_events_a[0].payload_excerpt["final_summary_notes"]
        == "Honest 3-way polytomy with zero divergence."
    )

    # Revert back to pre_rev cleanly resets declared_ambiguities, final_summary_notes, root_ambiguity_declared
    revert_workspace(
        ws_a,
        rationale="Rollback finalization to verify declared_ambiguities and notes reset cleanly.",
        to_rev=pre_rev,
    )
    assert ws_a.root_ambiguity_declared is False
    assert ws_a.declared_ambiguities == ()
    assert ws_a.final_summary_notes == ""

    # (b) Inferred root_ambiguity_declared from declared_ambiguities text
    ws_b = _build_identical_converged_workspace("fix3_inferred")
    res_b = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="All nodes converged; root tie recorded in declared_ambiguities.",
            summary_notes="Inferred root tie test.",
            declared_ambiguities=(
                "Root placement ambiguous: top candidates tie; honest Root polytomy retained.",
                "Semantic shift direction C001<->C002 ambiguous.",
            ),
            declare_root_ambiguous=False,
        ),
        ws_b,
        "fin_b",
    )
    assert res_b.accepted is True
    assert ws_b.root_ambiguity_declared is True
    assert ws_b.declared_ambiguities == (
        "Root placement ambiguous: top candidates tie; honest Root polytomy retained.",
        "Semantic shift direction C001<->C002 ambiguous.",
    )
    assert ws_b.final_summary_notes == "Inferred root tie test."

    # (c) Non-root ambiguity text does NOT falsely set root_ambiguity_declared=True
    ws_c = _build_identical_converged_workspace("fix3_nonroot")
    res_c = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="All nodes converged; only tonal mapping ambiguity declared.",
            summary_notes="Non-root ambiguity test.",
            declared_ambiguities=(
                "Root to Proto_BC tone mapping is onset-conditioned and only approximated by unconditioned tone rules",
            ),
            declare_root_ambiguous=False,
        ),
        ws_c,
        "fin_c",
    )
    assert res_c.accepted is True
    assert ws_c.root_ambiguity_declared is False
    assert len(ws_c.declared_ambiguities) == 1
    assert ws_c.final_summary_notes == "Non-root ambiguity test."

    # (d) Backward compatibility: old snapshot JSON missing new fields deserializes cleanly
    snap_dict = ws_c.current_snapshot.model_dump()
    snap_dict.pop("declared_ambiguities", None)
    snap_dict.pop("final_summary_notes", None)
    restored_snap = WorkspaceSnapshot.model_validate_json(json.dumps(snap_dict))
    assert restored_snap.declared_ambiguities == ()
    assert restored_snap.final_summary_notes == ""


def test_family_orchestrator_session_finalized_event_includes_ambiguity_payload() -> None:
    """Orchestrator-emitted session_finalized must carry declared_ambiguities/notes/root flag."""
    ws = _build_identical_converged_workspace("fix3_orch")
    events: list[WorkspaceEvent] = []
    ws.add_event_listener(events.append)

    class _SingleFinalizeProvider:
        model = "scripted/fix3-finalize"

        def __init__(self) -> None:
            self._calls = 0

        def complete(
            self, messages: Any, tools: Any, *, tool_choice: str = "auto", **kwargs: Any
        ) -> ProviderResponse:
            self._calls += 1
            if self._calls == 1:
                return ProviderResponse(
                    message=LLMMessage(
                        role=MessageRole.ASSISTANT,
                        tool_calls=(
                            LLMToolCall(
                                call_id="call_fin_1",
                                name="finalize_reconstruction",
                                arguments={
                                    "rationale": "Converged family reconstruction with honest root polytomy.",
                                    "summary_notes": "Orchestrator test summary.",
                                    "declared_ambiguities": [
                                        "Root placement ambiguous, retained as polytomy"
                                    ],
                                    "declare_root_ambiguous": False,
                                },
                            ),
                        ),
                    ),
                    metadata=ProviderResponseMetadata(
                        usage=ProviderUsage(input_tokens=100, output_tokens=50),
                    ),
                )
            return ProviderResponse(
                message=LLMMessage(role=MessageRole.ASSISTANT, content="Finalized."),
                metadata=ProviderResponseMetadata(
                    usage=ProviderUsage(input_tokens=50, output_tokens=10),
                ),
            )

    orch = FamilySessionOrchestrator(_SingleFinalizeProvider(), ws, max_turns=3)
    result = orch.run()
    assert result.finalized is True
    assert ws.root_ambiguity_declared is True
    assert ws.declared_ambiguities == ("Root placement ambiguous, retained as polytomy",)
    assert ws.final_summary_notes == "Orchestrator test summary."

    fin_events = [ev for ev in events if ev.kind == "session_finalized"]
    assert len(fin_events) == 1
    excerpt = fin_events[0].payload_excerpt
    assert excerpt["declared_ambiguities"] == [
        "Root placement ambiguous, retained as polytomy"
    ]
    assert excerpt["final_summary_notes"] == "Orchestrator test summary."
    assert excerpt["root_ambiguity_declared"] is True

    # Verify checkpoint export & resume preserves declared_ambiguities, final_summary_notes, root_ambiguity_declared
    ckpt_state = orch.export_workspace_checkpoint_state()
    resumed = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        _SingleFinalizeProvider(),
        ckpt_state,
    )
    assert resumed.workspace.root_ambiguity_declared is True
    assert resumed.workspace.declared_ambiguities == (
        "Root placement ambiguous, retained as polytomy",
    )
    assert resumed.workspace.final_summary_notes == "Orchestrator test summary."


def test_diagnose_root_asymmetries_guidance_mentions_finalize_reconstruction() -> None:
    """When root candidates tie, ambiguity_reason must mention finalize_reconstruction too."""
    ws = _build_identical_converged_workspace("fix3_diag_guidance")
    # Create two symmetric internal clades or flat polytomy so top candidates tie
    diag = diagnose_root_asymmetries(ws)
    assert diag["is_root_ambiguous"] is True
    reason = diag["ambiguity_reason"]
    assert reason is not None
    assert "declare_root_ambiguous=True" in reason
    assert "reroot_tree" in reason
    assert "finalize_reconstruction" in reason
