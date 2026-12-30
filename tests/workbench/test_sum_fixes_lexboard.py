"""Unit and historical-checkpoint replay tests for Worker 4 fixes:
1. Bidirectional check_loan_stratum (native-regular guard, LCA stage restriction, sister exclusion, reverse guard)
2. inspect_cognate_candidates (Tier 0 seg-in-donor + stress-stripped suppression + direction + Sprachbund;
   Tier 1a 5-per-clade cap + donor rule-skip guard + subclade EXT_SUBSTRATE;
   Tier 1b / b.2 Root check + failed multi-member asymmetry + rule-skipping internal loans;
   b.3 Root-failing exclusion + multi-taxon substrate/wanderwort promotion)
3. Stress-insensitive match_morpheme_pattern & read_lexicon_slice + pre-pattern '-' visibility
4. Turn-1 [LEXICON_PROFILE] (stress, tones, bounds/explicit_affixes, taxon-unique rare_segs)
5. O(1) live WorkingBoard.forward_fit_pct cache, clade-scoped borrowings ledger & stress-adjusted promotion.py
6. finalize_reconstruction Attempt-#2 structural-only loophole, regression refusal & provenance tag
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cognate_reconstruction.agent.compaction import compute_compaction_thresholds
from cognate_reconstruction.agent.family_orchestrator import (
    FamilySessionContext,
    build_initial_family_user_message,
)
from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    OrderedSoundRuleSpec,
    edit_branch_rules,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    FinalizeReconstructionArgs,
    ReadLexiconSliceArgs,
    finalize_reconstruction,
    read_lexicon_slice,
)
from cognate_reconstruction.phonology.features import is_tone_token
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    CognateClusterState,
    NodeProtoLexiconState,
)
from cognate_reconstruction.traversal.checkpoint import CheckpointStore
from cognate_reconstruction.workspace.cognacy import inspect_cognate_candidates
from cognate_reconstruction.workspace.contact import (
    _LOAN_STRATUM_CACHE,
    check_loan_stratum,
    mark_borrowing,
)
from cognate_reconstruction.workspace.lexical_repairs import (
    apply_morpheme_pattern,
    match_morpheme_pattern,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace

REPO_ROOT = Path(__file__).resolve().parents[2]
MUSE_DIR = REPO_ROOT / "runs" / "bench_muse_diverse"
RUN1_CKPT = MUSE_DIR / "run1_v2_div1_fusional_iso_10l" / "checkpoint.json"
RUN2_CKPT = MUSE_DIR / "run2_v2_div2_sprachbund_10l" / "checkpoint.json"
RUN3_CKPT = MUSE_DIR / "run3_v2_div3_tonal_sino_10l" / "checkpoint.json"
RUN4_CKPT = MUSE_DIR / "run4_v2_scale4_hard_fusional_6l" / "checkpoint.json"
RUN5_CKPT = MUSE_DIR / "run5_v2_scale5_easy_atonal_15l" / "checkpoint.json"

_PAD_STEMS: tuple[tuple[str, ...], ...] = (
    ("n", "a", "l", "a"),
    ("r", "o", "m", "a"),
    ("l", "u", "n", "a"),
    ("m", "e", "r", "a"),
    ("s", "o", "l", "a"),
    ("n", "u", "r", "i"),
    ("l", "a", "m", "o"),
    ("r", "a", "n", "i"),
    ("m", "o", "n", "a"),
    ("s", "u", "l", "i"),
)


def _make_ws(
    dataset_id: str,
    taxa: tuple[str, ...],
    concept_forms: dict[str, dict[str, tuple[str, ...]]],
    *,
    newick: str | None = None,
    min_concepts: int = 10,
) -> FamilyWorkspace:
    padded = dict(concept_forms)
    pad_idx = 0
    while len(padded) < min_concepts:
        cid = f"C_PAD_{pad_idx:02d}"
        stem = _PAD_STEMS[pad_idx % len(_PAD_STEMS)]
        padded[cid] = {t: stem for t in taxa}
        pad_idx += 1

    forms: list[InputForm] = []
    concept_ids = tuple(sorted(padded))
    for cid in concept_ids:
        for tid in taxa:
            segs = padded[cid].get(tid)
            if segs is None:
                continue
            forms.append(
                InputForm(
                    form_id=f"F_{tid}_{cid}_01",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=segs,
                )
            )
    priors = (
        PartialStructuredPriors(initial_tree_newick=newick)
        if newick is not None
        else None
    )
    wl = WordlistInput(
        dataset_id=dataset_id,
        taxa=tuple(TaxonSpec(taxon_id=t) for t in taxa),
        concept_ids=concept_ids,
        forms=tuple(forms),
        partial_priors=priors,
    )
    return FamilyWorkspace(wl)


def _commit_protos(
    ws: FamilyWorkspace,
    protos_by_node: dict[str, dict[str, tuple[str, ...]]],
) -> None:
    def _delta(snap, _alloc):
        lexs = dict(snap.node_proto_lexicons)
        for nid, pmap in protos_by_node.items():
            lexs[nid] = NodeProtoLexiconState(
                node_id=nid,
                committed_at_rev=snap.rev + 1,
                proto_forms_by_concept=dict(pmap),
                reconstructed_concept_count=len(pmap),
                total_target_concepts=len(ws.wordlist_input.concept_ids),
                unaccounted_column_rate=0.0,
                status="draft",
            )
        return {"node_proto_lexicons": lexs}

    ws.commit_mutation("commit_test_protos", "Commit test proto-lexicons.", _delta)


def _install_clusters(
    ws: FamilyWorkspace,
    specs: tuple[tuple[str, tuple[str, ...]], ...],
) -> None:
    managed = {cid for cid, _ in specs}

    def _delta(snap, alloc):
        next_cgs = {
            cid: cg
            for cid, cg in snap.cognate_clusters.items()
            if cg.concept_id not in managed
        }
        for cid, fids in specs:
            cg_id = alloc.next_cognate_cluster_id()
            next_cgs[cg_id] = CognateClusterState(
                cluster_id=cg_id,
                concept_id=cid,
                form_ids=fids,
                origin="bootstrap",
                rationale=f"Test cluster for {cid}.",
            )
        return {"cognate_clusters": next_cgs}

    ws.commit_mutation("install_clusters", "Install test cognate clusters.", _delta)


def _load_checkpoint_ws(ckpt_path: Path, *, at_rev: int | None = None) -> FamilyWorkspace:
    store = CheckpointStore(ckpt_path)
    cp = store.load()
    assert cp is not None and cp.workspace_session is not None
    sess = cp.workspace_session
    ws = FamilyWorkspace.from_checkpoint_state(
        wordlist_input=sess.wordlist_input,
        latest_snapshot=sess.latest_snapshot,
        delta_journal=sess.delta_journal,
        id_counters=sess.id_counters,
        stored_node_hypotheses=sess.stored_node_hypotheses,
        units_v3_id_maps=sess.units_v3_id_maps,
    )
    if at_rev is not None:
        snap_r = ws.get_snapshot(at_rev)
        return FamilyWorkspace.from_checkpoint_state(
            wordlist_input=sess.wordlist_input,
            latest_snapshot=snap_r,
            delta_journal=[d for d in sess.delta_journal if d.rev <= at_rev],
            id_counters=sess.id_counters,
            stored_node_hypotheses=sess.stored_node_hypotheses,
            units_v3_id_maps=sess.units_v3_id_maps,
        )
    return ws


# =============================================================================
# 1. Bidirectional check_loan_stratum
# =============================================================================


def test_check_loan_stratum_native_regular_sister_exclusion_lca_and_bidirectional() -> None:
    """Verify native-regular guard, direct-sister exclusion, LCA stage restriction, and reverse guard."""
    _LOAN_STRATUM_CACHE.clear()
    taxa = ("L1", "L2", "L3", "L4")
    concept_forms = {
        # C001: regular native retention across all leaves (L1 stressed, Root unstressed)
        "C001": {
            "L1": ("p", "ˈa", "t", "a"),
            "L2": ("p", "a", "t", "a"),
            "L3": ("p", "a", "t", "a"),
            "L4": ("p", "a", "t", "a"),
        },
        # C002: Ghost Root:p0 trap — L1 skipped j>tʃ (borrowed 'wenmuja' from N2/L3/L4),
        # while L2 has totally different etymon 'ʒibisgo'! L2 must NOT produce a Root:p0 ghost stage!
        "C002": {
            "L1": ("w", "e", "n", "m", "u", "j", "a"),
            "L2": ("ʒ", "i", "b", "i", "s", "g", "o"),
            "L3": ("w", "e", "n", "m", "u", "j", "a"),
            "L4": ("w", "e", "n", "m", "u", "j", "a"),
        },
        # C003: Run-5 CONCEPT_043 style — L1 borrowed 'huŋu' from L3 (skipping final vowel apocope R_APOC on N1->L1),
        # while Root='pava', N1='pava' (L2='pava', L4='pava'), L3 innovated 'huŋu' (no apocope on N2->L3).
        "C003": {
            "L1": ("h", "u", "ŋ", "u"),
            "L2": ("p", "a", "v", "a"),
            "L3": ("h", "u", "ŋ", "u"),
            "L4": ("p", "a", "v", "a"),
        },
    }
    ws = _make_ws("bidir_stratum", taxa, concept_forms, newick="((L1,L2)N1,(L3,L4)N2)Root;")
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add j>tʃ and final vowel apocope on N1->L1.",
            parent_id="N1",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Palatal affrication.", rule_id="R_JT", dsl="j > tʃ / _"),
                OrderedSoundRuleSpec(
                    rationale="Final u-apocope.", rule_id="R_APOC", operation="delete", dsl="u > Ø / _ #"
                ),
            ),
        ),
        ws,
        "rules-l1",
    )
    _commit_protos(
        ws,
        {
            "Root": {
                "C001": ("p", "a", "t", "a"),
                "C002": ("w", "e", "n", "m", "u", "j", "a"),
                "C003": ("p", "a", "v", "a"),
            },
            "N1": {
                "C001": ("p", "a", "t", "a"),
                "C002": ("w", "e", "n", "m", "u", "j", "a"),
                "C003": ("p", "a", "v", "a"),
            },
            "N2": {
                "C001": ("p", "a", "t", "a"),
                "C002": ("w", "e", "n", "m", "u", "j", "a"),
                "C003": ("p", "a", "v", "u"),
            },
        },
    )

    # 1. Native regular (even stress-asymmetric unstressed parent -> stressed L1!) -> native_regular, donor="?"
    #    and direct sister L2 excluded from default candidates!
    res_native = check_loan_stratum(ws, form_id="F_L1_C001_01")
    assert res_native.inherited_feature_ned == 0.0
    assert res_native.direction_verdict == "native_regular"
    assert res_native.suggested_donor == "?"
    assert all(c.donor_id != "L2" for c in res_native.candidates)

    # 2. LCA/etymon filter: on C002, L2 ('ʒibisgo') does NOT share 'wenmuja' -> must NOT beat L3/L4 via Root:p0!
    res_c002_l1 = check_loan_stratum(ws, form_id="F_L1_C002_01")
    assert res_c002_l1.direction_verdict == "forward_supported"
    assert res_c002_l1.suggested_donor in ("L3", "L4", "N2")
    assert res_c002_l1.suggested_after_rule == "R_JT"
    assert all(
        not (c.donor_id == "L2" and c.donor_form_id and ":p0" in c.donor_form_id)
        for c in res_c002_l1.candidates
    )

    # On C002 L3 (native regular): direct sister L4 excluded and direction_verdict == native_regular!
    res_c002_l3 = check_loan_stratum(ws, form_id="F_L3_C002_01")
    assert res_c002_l3.direction_verdict == "native_regular"
    assert res_c002_l3.suggested_donor == "?"
    assert all(c.donor_id != "L4" for c in res_c002_l3.candidates)

    # 3. Bidirectional asymmetry on C003:
    #    - Calling on true borrower L1 -> forward_supported, donor=L3, after_rule=R_APOC!
    res_c003_fwd = check_loan_stratum(ws, form_id="F_L1_C003_01")
    assert res_c003_fwd.direction_verdict == "forward_supported"
    assert res_c003_fwd.suggested_donor == "L3"
    assert res_c003_fwd.suggested_after_rule == "R_APOC"

    #    - Calling on true donor L3 -> reverse_supported, suggested_donor="?" (suppresses reversal!)
    res_c003_rev = check_loan_stratum(ws, form_id="F_L3_C003_01")
    assert res_c003_rev.direction_verdict == "reverse_supported"
    assert res_c003_rev.suggested_donor == "?"
    assert res_c003_rev.reverse_direction_feature_ned == 0.0
    assert res_c003_rev.donor_inherited_feature_ned is not None


# =============================================================================
# 2. inspect_cognate_candidates (Tier 0, Tier 1a, Tier 1b, b.2, b.3)
# =============================================================================


def test_cognacy_tier0_seg_in_donor_stress_suppression_direction_and_sprachbund() -> None:
    """Verify Tier-0 seg-in-donor, stress-only suppression, direction guard, and Sprachbund enrichment."""
    concepts = tuple(f"C{i:03d}" for i in range(1, 51))
    concept_forms: dict[str, dict[str, tuple[str, ...]]] = {}
    root_p: dict[str, tuple[str, ...]] = {}
    n1_p: dict[str, tuple[str, ...]] = {}
    n2_p: dict[str, tuple[str, ...]] = {}

    for idx, cid in enumerate(concepts):
        stem = _PAD_STEMS[idx % len(_PAD_STEMS)]
        # Make 'z' high-frequency in L3/L4 (25/50 words)
        l34 = ("z", *stem[1:]) if idx < 25 else stem
        root_p[cid] = stem
        n1_p[cid] = stem
        n2_p[cid] = l34
        concept_forms[cid] = {"L1": stem, "L2": stem, "L3": l34, "L4": l34}

    # Case 1 (seg NOT in donor form): C045 L1 has rare 'z' ('z a l a'), L3 has 's a l a' (no 'z' in L3 form!).
    # L3 has 25 tokens of 'z' overall, so old code matched L1 to L3 despite L3 lacking 'z' in C045!
    concept_forms["C045"] = {
        "L1": ("z", "a", "l", "a"),
        "L2": ("s", "a", "l", "a"),
        "L3": ("s", "a", "l", "a"),
        "L4": ("s", "a", "l", "a"),
    }
    root_p["C045"] = ("s", "a", "l", "a")
    n1_p["C045"] = ("s", "a", "l", "a")
    n2_p["C045"] = ("s", "a", "l", "a")

    # Case 2 (stress-only native retention): C046 L1 has rare 'χ' ('χ ˈa m a') matching Root/N1 *χama (seg_ned=0.0!)
    # Make 'χ' frequent in L3/L4 too (indices 25..36)
    for idx in range(25, 37):
        cid = concepts[idx]
        concept_forms[cid]["L3"] = ("χ", "a", "m", "a")
        concept_forms[cid]["L4"] = ("χ", "a", "m", "a")
        n2_p[cid] = ("χ", "a", "m", "a")
    concept_forms["C046"] = {
        "L1": ("χ", "ˈa", "m", "a"),
        "L2": ("χ", "a", "m", "a"),
        "L3": ("χ", "a", "m", "a"),
        "L4": ("χ", "a", "m", "a"),
    }
    root_p["C046"] = ("χ", "a", "m", "a")
    n1_p["C046"] = ("χ", "a", "m", "a")
    n2_p["C046"] = ("χ", "a", "m", "a")

    # Case 3 (Sprachbund relaxation): L1 borrows 4 'z' words (C047..C050) from L3/L4 (> max_rec_forms=1!),
    # failing forward derivation from Root/N1 (*p a t a -> z o l a). rec_freq = 4/200 = 0.020 <= 0.05!
    for cid in ("C047", "C048", "C049", "C050"):
        concept_forms[cid] = {
            "L1": ("z", "o", "l", "a"),
            "L2": ("p", "a", "t", "a"),
            "L3": ("z", "o", "l", "a"),
            "L4": ("z", "o", "l", "a"),
        }
        root_p[cid] = ("p", "a", "t", "a")
        n1_p[cid] = ("p", "a", "t", "a")
        n2_p[cid] = ("z", "o", "l", "a")

    ws = _make_ws("tier0_checks", ("L1", "L2", "L3", "L4"), concept_forms, newick="((L1,L2)N1,(L3,L4)N2)Root;", min_concepts=50)
    _commit_protos(ws, {"Root": root_p, "N1": n1_p, "N2": n2_p})

    scan = inspect_cognate_candidates(
        ws,
        concept_ids=("C045", "C046", "C047", "C048", "C049", "C050"),
        include_cross_concept_shifts=False,
        limit=30,
    )
    tier0_hits = [
        o
        for o in scan.cluster_outliers
        if "asymmetric donor-phoneme" in o.reason or "sprachbund donor-phoneme" in o.reason
    ]
    tier0_fids = {o.form_id for o in tier0_hits}

    # Case 1: C045 L3 has no 'z' -> NEVER matched as Tier 0!
    assert "F_L1_C045_01" not in tier0_fids
    # Case 2: C046 L1 'χˈama' matches Root/N1 *χama at seg_ned=0.0 -> suppressed!
    assert "F_L1_C046_01" not in tier0_fids
    # Case 3: Sprachbund relaxation rescues C047..C050!
    assert "F_L1_C047_01" in tier0_fids


def test_cognacy_tier1a_cap_5_per_clade_and_ext_substrate_subclade() -> None:
    """Tier 1a caps systemic unreplaced clade hits to 5 slots ahead of Tier 1b and surfaces subclade EXT_SUBSTRATE."""
    taxa = ("L01", "L02", "L03", "L04", "L05", "L06", "L07", "L08", "L09", "L10")
    newick = (
        "((L01,L02)Proto_A,(L04,L08)Proto_B,L05,"
        "(((L03,L10)Proto_Sub,(L06,L07)Proto_C)Proto_East,L09)Proto_CoreEast)Root;"
    )
    concept_forms: dict[str, dict[str, tuple[str, ...]]] = {}
    root_p: dict[str, tuple[str, ...]] = {}
    east_p: dict[str, tuple[str, ...]] = {}
    b_p: dict[str, tuple[str, ...]] = {}

    # 7 unreplaced basal subclade hits on Proto_A (parent=Root, c_replaced=False, mirroring Run 2 Proto_SE!)
    # matching regular donor clade Proto_B -> first 5 stay Tier 1a (ahead of Tier 1b), #6-#7 demote after Tier 1b!
    sub_loans = (
        ("C_S1", ("t", "u", "s", "i", "m", "a"), ("s", "i", "f", "i")),
        ("C_S2", ("k", "o", "m", "a", "r", "i"), ("p", "i", "l", "a")),
        ("C_S3", ("b", "e", "r", "u", "n", "a"), ("m", "a", "n", "u")),
        ("C_S4", ("g", "a", "n", "o", "l", "u"), ("t", "i", "r", "o")),
        ("C_S5", ("d", "u", "l", "e", "s", "a"), ("k", "a", "s", "e")),
        ("C_S6", ("v", "i", "n", "a", "t", "u"), ("p", "o", "k", "a")),
        ("C_S7", ("z", "e", "m", "i", "k", "o"), ("l", "u", "t", "i")),
    )
    cluster_specs: list[tuple[str, tuple[str, ...]]] = []
    for cid, loan_w, nat_w in sub_loans:
        concept_forms[cid] = {t: (loan_w if t in ("L01", "L02", "L04", "L08") else nat_w) for t in taxa}
        root_p[cid] = nat_w
        east_p[cid] = nat_w
        b_p[cid] = loan_w
        cluster_specs.append((cid, (f"F_L01_{cid}_01", f"F_L02_{cid}_01", f"F_L04_{cid}_01", f"F_L08_{cid}_01")))
        cluster_specs.append((cid, tuple(f"F_{t}_{cid}_01" for t in taxa if t not in ("L01", "L02", "L04", "L08"))))

    # 1 external-substrate subclade loan on Proto_Sub carrying clade-exclusive exotic 'ɬ'
    concept_forms["C_EXTSUB"] = {
        t: (("ɬ", "e", "k", "u") if t in ("L03", "L10") else ("p", "a", "t", "a"))
        for t in taxa
    }
    root_p["C_EXTSUB"] = ("p", "a", "t", "a")
    east_p["C_EXTSUB"] = ("p", "a", "t", "a")
    b_p["C_EXTSUB"] = ("p", "a", "t", "a")
    cluster_specs.append(("C_EXTSUB", ("F_L03_C_EXTSUB_01", "F_L10_C_EXTSUB_01")))
    cluster_specs.append(("C_EXTSUB", tuple(f"F_{t}_C_EXTSUB_01" for t in taxa if t not in ("L03", "L10"))))

    # 1 Tier-1b single-leaf exact loan on L05 matching Proto_B ('k u m o r i')
    concept_forms["C_LEAF"] = {
        t: (("k", "u", "m", "o", "r", "i") if t in ("L05", "L04", "L08") else ("p", "a", "t", "a"))
        for t in taxa
    }
    root_p["C_LEAF"] = ("p", "a", "t", "a")
    east_p["C_LEAF"] = ("p", "a", "t", "a")
    b_p["C_LEAF"] = ("k", "u", "m", "o", "r", "i")
    cluster_specs.append(("C_LEAF", ("F_L05_C_LEAF_01",)))
    cluster_specs.append(("C_LEAF", ("F_L04_C_LEAF_01", "F_L08_C_LEAF_01")))
    cluster_specs.append(("C_LEAF", tuple(f"F_{t}_C_LEAF_01" for t in taxa if t not in ("L05", "L04", "L08"))))

    ws = _make_ws("tier1a_cap", taxa, concept_forms, newick=newick, min_concepts=20)
    _install_clusters(ws, tuple(cluster_specs))
    _commit_protos(
        ws,
        {
            "Root": root_p,
            "Proto_CoreEast": root_p,
            "Proto_East": east_p,
            "Proto_B": b_p,
        },
    )

    cids = tuple(cid for cid, _, _ in sub_loans) + ("C_EXTSUB", "C_LEAF")
    scan = inspect_cognate_candidates(ws, concept_ids=cids, include_cross_concept_shifts=False, limit=20)
    sub_indices = [
        i for i, o in enumerate(scan.cluster_outliers) if o.inferred_recipient_clade == "Proto_A"
    ]
    leaf_idx = next(
        i for i, o in enumerate(scan.cluster_outliers) if o.form_id == "F_L05_C_LEAF_01"
    )
    # Round-robin global cap on unreplaced Tier-1a (global_cap = max(3, limit // 4) = 5 at limit=20;
    # per-clade cap <= 2 when >= 2 clades have unreplaced hits: Proto_A & Proto_B each get 2 ahead of
    # Tier-1b F_L05_C_LEAF_01, and the rest rank AFTER it!).
    assert sum(1 for i in sub_indices if i < leaf_idx) == 2
    assert sum(1 for i in sub_indices if i > leaf_idx) >= 5
    unrep_before_leaf = [
        o for o in scan.cluster_outliers[:leaf_idx]
        if o.inferred_recipient_clade is not None and "EXT_SUBSTRATE" not in o.reason
    ]
    assert len(unrep_before_leaf) <= max(3, 20 // 4)
    # External-substrate subclade loan on C_EXTSUB surfaced with EXT_SUBSTRATE!
    assert any(
        o.concept_id == "C_EXTSUB"
        and o.inferred_recipient_clade == "Proto_Sub"
        and "EXT_SUBSTRATE" in o.reason
        for o in scan.cluster_outliers
    )


def test_cognacy_b2_rule_skip_non_root_cluster_and_b3_multi_taxon_substrate() -> None:
    """Verify rule-skipping internal loan, failed csize>=2 peer asymmetry, and b.3 multi-taxon substrate."""
    taxa = ("L1", "L2", "L3", "L4")
    concept_forms = {
        # C_RSKIP: L1 skips k>x (fned ~0.006, seg_ned=0.25) matching non-sister regular L3/L4 ('k a t a')
        "C_RSKIP": {
            "L1": ("k", "a", "t", "a"),
            "L2": ("x", "a", "t", "a"),
            "L3": ("k", "a", "t", "a"),
            "L4": ("k", "a", "t", "a"),
        },
        # C_NONROOT: Failed csize=2 cluster {L1, L3}='h u ŋ u' where L1 skipped final u-apocope!
        "C_NONROOT": {
            "L1": ("h", "u", "ŋ", "u"),
            "L2": ("p", "a", "v", "a"),
            "L3": ("h", "u", "ŋ", "u"),
            "L4": ("p", "a", "v", "a"),
        },
        # C_SUB1 & C_SUB2: 2-taxon external-substrate / wanderwort clusters carrying exotic 'ɬ' failing Root!
        "C_SUB1": {
            "L1": ("ɬ", "e", "k", "u"),
            "L2": ("p", "a", "t", "a"),
            "L3": ("ɬ", "e", "k", "u"),
            "L4": ("p", "a", "t", "a"),
        },
        "C_SUB2": {
            "L1": ("ɬ", "o", "m", "a"),
            "L2": ("m", "o", "r", "i"),
            "L3": ("ɬ", "o", "m", "a"),
            "L4": ("m", "o", "r", "i"),
        },
    }
    ws = _make_ws("b2_b3_tests", taxa, concept_forms, newick="((L1,L2)N1,(L3,L4)N2)Root;", min_concepts=15)
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add k>x on Root->N1 and final u-apocope on N1->L1.",
            parent_id="Root",
            child_id="N1",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Velar spirantization.", rule_id="R_KX", dsl="k > x / _"),),
        ),
        ws,
        "rules-n1",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add final u-apocope on N1->L1.",
            parent_id="N1",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Final u-apocope.", rule_id="R_UAP", operation="delete", dsl="u > Ø / _ #"
                ),
            ),
        ),
        ws,
        "rules-l1",
    )
    _install_clusters(
        ws,
        (
            ("C_RSKIP", ("F_L1_C_RSKIP_01", "F_L2_C_RSKIP_01", "F_L3_C_RSKIP_01", "F_L4_C_RSKIP_01")),
            ("C_NONROOT", ("F_L1_C_NONROOT_01", "F_L3_C_NONROOT_01")),
            ("C_NONROOT", ("F_L2_C_NONROOT_01", "F_L4_C_NONROOT_01")),
            ("C_SUB1", ("F_L1_C_SUB1_01", "F_L3_C_SUB1_01")),
            ("C_SUB1", ("F_L2_C_SUB1_01", "F_L4_C_SUB1_01")),
            ("C_SUB2", ("F_L1_C_SUB2_01", "F_L3_C_SUB2_01")),
            ("C_SUB2", ("F_L2_C_SUB2_01", "F_L4_C_SUB2_01")),
        ),
    )
    _commit_protos(
        ws,
        {
            "Root": {
                "C_RSKIP": ("k", "a", "t", "a"),
                "C_NONROOT": ("p", "a", "v", "a"),
                "C_SUB1": ("p", "a", "t", "a"),
                "C_SUB2": ("m", "o", "r", "i"),
            },
            "N1": {
                "C_RSKIP": ("x", "a", "t", "a"),
                "C_NONROOT": ("p", "a", "v", "a"),
                "C_SUB1": ("p", "a", "t", "a"),
                "C_SUB2": ("m", "o", "r", "i"),
            },
            "N2": {
                "C_RSKIP": ("k", "a", "t", "a"),
                "C_NONROOT": ("p", "a", "v", "u"),
                "C_SUB1": ("p", "a", "t", "a"),
                "C_SUB2": ("m", "o", "r", "i"),
            },
        },
    )

    scan = inspect_cognate_candidates(
        ws,
        concept_ids=("C_RSKIP", "C_NONROOT", "C_SUB1", "C_SUB2"),
        include_cross_concept_shifts=False,
        limit=25,
    )
    by_fid = {o.form_id: o for o in scan.cluster_outliers}

    # 1. Rule-skipping internal loan on L1 C_RSKIP surfaced as Tier 1b!
    assert "F_L1_C_RSKIP_01" in by_fid
    assert by_fid["F_L1_C_RSKIP_01"].recommended_action == "check_loan_stratum"

    # 2. Failed csize=2 cluster on C_NONROOT surfaces true borrower L1 (NOT donor L3)!
    assert "F_L1_C_NONROOT_01" in by_fid
    assert by_fid["F_L1_C_NONROOT_01"].recommended_action == "check_loan_stratum"
    assert "F_L3_C_NONROOT_01" not in by_fid

    # 3. Multi-taxon substrate/wanderwort cluster C_SUB1/C_SUB2 promoted to check_loan_stratum!
    assert "F_L1_C_SUB1_01" in by_fid
    assert by_fid["F_L1_C_SUB1_01"].recommended_action == "check_loan_stratum"


# =============================================================================
# 3. Stress-Insensitive Morpheme Matching, read_lexicon_slice & '-' Visibility
# =============================================================================


def test_stress_insensitive_morpheme_matching_read_lexicon_slice_and_boundary_visibility() -> None:
    """Verify stress-insensitive matching (preserving stress), pre-pattern '-' visibility, and counters."""
    # Unit test match_morpheme_pattern across suffix/prefix/infix/circumfix/reduplication with stress
    m_suf = match_morpheme_pattern(
        ("k", "a", "n", "ˈaː"), pattern_kind="suffix", affix_segments=("aː",)
    )
    assert m_suf.matched is True
    assert m_suf.stem_segments == ("k", "a", "n")
    assert m_suf.segmented_segments == ("k", "a", "n", "-", "ˈaː")

    # Explicit stressed affix remains stress-sensitive
    m_suf_strict = match_morpheme_pattern(
        ("k", "a", "n", "aː"), pattern_kind="suffix", affix_segments=("ˈaː",)
    )
    assert m_suf_strict.matched is False

    m_pref = match_morpheme_pattern(
        ("ˈm", "a", "t", "a"), pattern_kind="prefix", affix_segments=("m",)
    )
    assert m_pref.matched is True
    assert m_pref.segmented_segments == ("ˈm", "-", "a", "t", "a")

    m_redup = match_morpheme_pattern(
        ("p", "ˈa", "p", "a"), pattern_kind="reduplication", affix_segments=("FULL",)
    )
    assert m_redup.matched is True
    assert m_redup.segmented_segments == ("p", "ˈa", "-", "p", "a")

    # Workspace test: pre-existing '-s' vs '-as' vs fused forms + stressed forms in read_lexicon_slice
    ws = _make_ws(
        "morph_vis",
        ("L1", "L2"),
        {
            "C001": {"L1": ("p", "ˈa", "t", "-", "s"), "L2": ("p", "a", "t")},
            "C002": {"L1": ("k", "o", "r", "-", "a", "s"), "L2": ("k", "o", "r")},
            "C003": {"L1": ("m", "i", "l", "ˈa", "s"), "L2": ("m", "i", "l")},
            "C004": {"L1": ("n", "u", "r", "a", "s"), "L2": ("n", "u", "r")},
        },
        min_concepts=10,
    )

    dry = apply_morpheme_pattern(
        ws,
        rationale="Preview -s suffix across L1 checking pre-existing boundaries.",
        language_id="L1",
        pattern_kind="suffix",
        affix_segments=("s",),
        dry_run=True,
    )
    assert dry.matched_count == 4
    assert dry.already_segmented_count == 1
    assert dry.replaces_existing_boundary_count == 1
    splits_by_fid = {sp.form_id: sp for sp in dry.sample_splits}
    # Original '-' boundaries are visible in sample_splits.original_segments!
    assert splits_by_fid["F_L1_C001_01"].original_segments == ("p", "ˈa", "t", "-", "s")
    assert splits_by_fid["F_L1_C002_01"].original_segments == ("k", "o", "r", "-", "a", "s")

    # read_lexicon_slice stress-insensitive ends_with=['a', 's'] matches stressed 'ˈa s' on C003!
    sl = read_lexicon_slice(
        ReadLexiconSliceArgs(taxon_ids=("L1",), ends_with=("a", "s")),
        ws,
        "slice-as",
    )
    assert sl.total_matching_concepts == 3  # C002, C003 (ˈa s), C004
    sl_strict = read_lexicon_slice(
        ReadLexiconSliceArgs(taxon_ids=("L1",), ends_with=("ˈa", "s")),
        ws,
        "slice-as-strict",
    )
    assert sl_strict.total_matching_concepts == 1  # Only C003


# =============================================================================
# 4. Turn-1 [LEXICON_PROFILE]
# =============================================================================


def test_lexicon_profile_stress_tones_bounds_affixes_and_taxon_unique_rare_segs() -> None:
    """Verify [LEXICON_PROFILE] emits stress, tones (excluded from edges/rare), bounds, explicit_affixes & unique rare_segs."""
    concepts = tuple(f"C{i:03d}" for i in range(1, 16))
    forms: list[InputForm] = []
    for idx, cid in enumerate(concepts):
        # L01: tonal language (tones ⁵⁵ / ³³), NO stress, NO boundaries -> tones MUST NOT appear in frequent_edges/rare_segs!
        t_tok = "⁵⁵" if idx < 10 else "³³"
        l01_segs = ("k", "a", "t", "a", t_tok) if idx < 14 else ("ɬ", "a", "t", "a", "²¹")
        # L02: 100% stressed + explicit '-s' boundaries on 8 forms + taxon-unique rare 'q' + pan-family rare 'ɣ'
        l02_segs = (
            ("p", "ˈa", "t", "-", "s")
            if idx < 8
            else (("q", "ˈa", "l", "a") if idx == 14 else ("m", "ˈo", "r", "i"))
        )
        # L03: unstressed, atonal, no boundaries (also has 1 'ɣ' so 'ɣ' is shared, NOT taxon-unique)
        l03_segs = ("ɣ", "a", "l", "a") if idx == 14 else ("p", "a", "t", "a")
        if idx == 13:
            l02_segs = ("ɣ", "ˈa", "l", "a")
        forms.extend(
            [
                InputForm(form_id=f"F_L01_{cid}_01", taxon_id="L01", concept_id=cid, segments=l01_segs),
                InputForm(form_id=f"F_L02_{cid}_01", taxon_id="L02", concept_id=cid, segments=l02_segs),
                InputForm(form_id=f"F_L03_{cid}_01", taxon_id="L03", concept_id=cid, segments=l03_segs),
            ]
        )

    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="prof_test",
            taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03")),
            concept_ids=concepts,
            forms=tuple(forms),
        )
    )
    msg = build_initial_family_user_message(ws)
    profile_block = msg.split("[LEXICON_PROFILE]\n", 1)[1].split("\n\n", 1)[0]
    by_tid = {ln.split(": ", 1)[0]: ln for ln in profile_block.splitlines()}

    # L01: tones emitted, excluded from frequent_edges and rare_segs!
    assert "tones=3 [⁵⁵, ³³, ²¹]" in by_tid["L01"]
    assert "stress=" not in by_tid["L01"]
    assert "-⁵⁵" not in by_tid["L01"]
    assert "²¹ (1)" not in by_tid["L01"]
    assert "rare_segs=[ɬ (1)" in by_tid["L01"]

    # L02: stress=100%, bounds='-':8,'+':0, explicit_affixes=[-s (8)], taxon-unique 'q (1)' ahead of shared 'ɣ (1)'!
    assert "stress=100%" in by_tid["L02"]
    assert "bounds='-':8,'+':0" in by_tid["L02"]
    assert "explicit_affixes=[-s (8)]" in by_tid["L02"]
    assert "ˈa" not in by_tid["L02"]
    rare_part = by_tid["L02"].split("rare_segs=[", 1)[1].split("]", 1)[0]
    assert rare_part.index("q (1)") < rare_part.index("ɣ (1)")

    # L03: clean baseline without optional zero fields
    assert "stress=" not in by_tid["L03"]
    assert "tones=" not in by_tid["L03"]
    assert "bounds=" not in by_tid["L03"]


# =============================================================================
# 5. O(1) Live WorkingBoard.forward_fit_pct & Clade-Scoped Ledger
# =============================================================================


def test_live_board_fit_cache_clade_scoped_ledger_and_board_clade_tag() -> None:
    """Verify O(1) _live_branch_fit_cache, eviction, fallback, clade-scoped query_ledger & board clade= tag."""
    ws = _make_ws(
        "board_live_fit",
        ("L1", "L2", "L3", "L4"),
        {
            "C001": {
                "L1": ("p", "a", "t", "a"),
                "L2": ("p", "a", "t", "a"),
                "L3": ("k", "u", "m", "i"),
                "L4": ("k", "u", "m", "i"),
            }
        },
        newick="((L1,L2)Proto_NW,(L3,L4)Proto_SE)Root;",
    )
    _commit_protos(
        ws,
        {
            "Root": {"C001": ("p", "a", "t", "a")},
            "Proto_NW": {"C001": ("p", "a", "t", "a")},
            "Proto_SE": {"C001": ("k", "u", "m", "i")},
        },
    )

    # Initially forward_fit_pct is None on Root & Proto_SE
    b0 = ws.render_working_board()
    assert next(r for r in b0.node_rollups if r.node_id == "Proto_SE").forward_fit_pct is None

    # Record live branch fits for current rev -> reflected immediately in O(1)!
    cur_rev = ws.rev
    ws.record_live_branch_fit(cur_rev, "Proto_SE->L3", 0.90)
    ws.record_live_branch_fit(cur_rev, "Proto_SE->L4", 0.80)
    b1 = ws.render_working_board()
    assert next(r for r in b1.node_rollups if r.node_id == "Proto_SE").forward_fit_pct == 85.0

    # Eviction: recording at rev + 5 evicts stale rev entries (r < rev - 2)
    ws.record_live_branch_fit(cur_rev + 5, "Proto_SE->L3", 0.95)
    assert (cur_rev, "Proto_SE->L3") not in ws._live_branch_fit_cache

    # Mark clade-level borrowing on Proto_SE -> query_ledger(scope="Proto_SE") & board clade=Proto_SE!
    mark_borrowing(
        ws,
        rationale="Proto_SE borrowed C001 kumi externally before splitting into L3 and L4.",
        form_id="F_L3_C001_01",
        status="borrowed",
        donor="EXT_SUBSTRATE",
        recipient_node_id="Proto_SE",
    )
    led_se = ws.query_ledger("borrowings", scope="Proto_SE")
    assert led_se["total_count"] == 2
    assert all(item["recipient_node_id"] == "Proto_SE" for item in led_se["items"])

    ws.set_board_focus("Focus Proto_SE to inspect clade borrowing line.", ["Proto_SE"])
    b2 = ws.render_working_board()
    assert any("clade=Proto_SE" in line for line in b2.focused_open_borrowings_and_shifts)


# =============================================================================
# 6. finalize_reconstruction Post-Repair Downgrade Loopholes
# =============================================================================


def test_finalize_post_repair_structural_only_loophole_regression_and_provenance() -> None:
    """Verify structural-only Attempt-#1 loophole fix, Attempt-#2 regression refusal, and provenance tag."""
    # Build workspace with 2 branches (Root->A, Root->B) over 10 concepts
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    root_p = {cid: _PAD_STEMS[i] for i, cid in enumerate(concepts)}
    concept_forms: dict[str, dict[str, tuple[str, ...]]] = {}
    for i, cid in enumerate(concepts):
        stem = _PAD_STEMS[i]
        # Give failing forms high phonetic error (mean_feature_ned > 0.10) so substance_critic
        # treats both Root->A (0.30) and Root->B (0.40) as blocking empirical shortfalls!
        if i == 3:
            # C004 ('m','e','r','a') -> A has ('k','e','r','a') so rule m>k/#_ fixes ONLY C004!
            a_form = ("k", "e", "r", "a")
        else:
            a_form = stem if i < 3 else ("q", "ʔ", "χ", "ɬ", "k", "t")
        b_form = stem if i < 4 else ("q", "ʔ", "χ", "ɬ", "k", "t")
        concept_forms[cid] = {"A": a_form, "B": b_form, "C": stem}

    # Case A: Structural-only Attempt #1 (0 empirical shortfalls) -> brand-new empirical shortfall on Attempt #2 MUST STAY BLOCKING!
    ws_struct = _make_ws(
        "fin_struct_only",
        ("A", "B", "C"),
        {cid: {"A": root_p[cid], "B": root_p[cid], "C": root_p[cid]} for cid in concepts},
        min_concepts=10,
    )
    _commit_protos(ws_struct, {"Root": root_p})
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add vacuous rule on Root->A for structural-only Attempt #1 rejection.",
            parent_id="Root",
            child_id="A",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Vacuous rule.", rule_id="R_VAC", dsl="q > χ / _"),),
        ),
        ws_struct,
        "add-vac",
    )
    ctx_struct = FamilySessionContext(ws_struct, thresholds=compute_compaction_thresholds())
    f1 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #1 rejected purely on structural vacuous rule."),
        ctx_struct,
        "s-fin-1",
    )
    assert f1.accepted is False
    assert getattr(ctx_struct, "last_finalize_branch_exact_rates") == {}
    assert ctx_struct.finalize_rejection_count == 1

    # Remove vacuous rule but break Root->A with a destructive rule (0/10 exact match -> brand-new empirical shortfall!)
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Replace vacuous rule with destructive a>o rule breaking Root->A empirically.",
            parent_id="Root",
            child_id="A",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Breaks all a-forms.", rule_id="R_BRK", dsl="a > o / _"),),
        ),
        ws_struct,
        "break-a",
    )
    f2 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #2 with brand-new empirical shortfall after structural-only Attempt #1."),
        ctx_struct,
        "s-fin-2",
    )
    assert f2.accepted is False
    assert any(d.edge_key == "Root->A" for d in f2.blocking_defects)

    # Case B: Branch A improves (0.30 -> 0.40) while Branch B REGRESSES (0.40 -> 0.10):
    # Attempt #2 MUST keep regressed Root->B blocking, while downgrading improved Root->A with provenance tag!
    ws_reg = _make_ws("fin_reg", ("A", "B", "C"), concept_forms, min_concepts=10)
    _install_clusters(
        ws_reg,
        tuple(
            (cid, (f"F_A_{cid}_01", f"F_B_{cid}_01", f"F_C_{cid}_01"))
            for cid in concepts
        ),
    )
    _commit_protos(ws_reg, {"Root": root_p})
    ctx_reg = FamilySessionContext(ws_reg, thresholds=compute_compaction_thresholds())

    r1 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #1 with both Root->A (0.30) and Root->B (0.40) failing."),
        ctx_reg,
        "reg-1",
    )
    assert r1.accepted is False
    assert {d.edge_key for d in r1.blocking_defects} == {"Root->A", "Root->B"}

    # Improve Root->A (m>k / #_ fixes C004 'mera'->'kera' raising A to 0.40) while REGRESSING Root->B (a>u breaks B!)
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Fix C004 on Root->A via m>k / #_.",
            parent_id="Root",
            child_id="A",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Fixes C004.", rule_id="R_FIXA", dsl="m > k / # _"),),
        ),
        ws_reg,
        "fix-a",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add bad rule a>u on Root->B causing empirical regression.",
            parent_id="Root",
            child_id="B",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Regresses B.", rule_id="R_REGB", dsl="a > u / _"),),
        ),
        ws_reg,
        "reg-b",
    )

    r2 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #2 after A improved and B regressed."),
        ctx_reg,
        "reg-2",
    )
    assert r2.accepted is False
    assert [d.edge_key for d in r2.blocking_defects] == ["Root->B"]
    a_adv = next(
        a for a in r2.advisory_warnings if a.edge_key == "Root->A"
    )
    assert a_adv.evidence.get("downgraded_post_repair") is True

    # Attempt #3 blocks strict regression vs Attempt #1 baseline (0.40 -> 0.10 on Root->B)!
    r3 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #3 with strictly regressed Root->B still blocking."),
        ctx_reg,
        "reg-3",
    )
    assert r3.accepted is False
    assert [d.edge_key for d in r3.blocking_defects] == ["Root->B"]

    # Attempt #4 escapes deadlock while recording regressed_downgraded_edges provenance!
    r4 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #4 deadlock escape with regression audit provenance."),
        ctx_reg,
        "reg-4",
    )
    assert r4.accepted is True
    assert r4.substance_v2_report.regressed_downgraded_edges == ("Root->B",)
    assert r4.substance_v2_report.downgraded_post_repair_count == 2
    b_adv = next(a for a in r4.advisory_warnings if a.edge_key == "Root->B")
    assert b_adv.evidence.get("downgraded_post_repair") is True
    assert b_adv.evidence.get("regressed_vs_baseline") is True


# =============================================================================
# 7. Historical Checkpoint In-Memory Replays (run1_v2..run5_v2)
# =============================================================================


@pytest.mark.skipif(not RUN1_CKPT.exists(), reason="run1_v2 checkpoint not present")
def test_replay_run1_v2_profile_boundary_visibility_and_read_lexicon_slice() -> None:
    """Replay run1_v2: stress/bounds in [LEXICON_PROFILE], -s boundary visibility, stress-insensitive slice."""
    ws = _load_checkpoint_ws(RUN1_CKPT)
    msg = build_initial_family_user_message(ws)
    profile = msg.split("[LEXICON_PROFILE]\n", 1)[1].split("\n\n", 1)[0]
    by_tid = {ln.split(": ", 1)[0]: ln for ln in profile.splitlines()}

    assert "stress=100%" in by_tid["L03"]
    assert "stress=100%" in by_tid["L09"]
    assert "stress=" not in by_tid["L01"]
    assert "bounds='-':" in by_tid["L03"]
    assert "explicit_affixes=[" in by_tid["L03"]

    # On L01, dry_run suffix -s reveals pre-existing -s and -as boundaries!
    dry = apply_morpheme_pattern(
        ws,
        rationale="Audit -s suffix boundary conflicts on run1_v2 L01.",
        language_id="L01",
        pattern_kind="suffix",
        affix_segments=("s",),
        dry_run=True,
    )
    assert dry.matched_count > 0
    assert dry.already_segmented_count > 0 or dry.replaces_existing_boundary_count > 0
    assert any("-" in sp.original_segments for sp in dry.sample_splits)

    # read_lexicon_slice on stress-marked L09 with unstressed ends_with=['a','s'] catches stressed ˈa s too!
    sl_nostress = read_lexicon_slice(
        ReadLexiconSliceArgs(taxon_ids=("L09",), ends_with=("a", "s"), limit=100),
        ws,
        "r1-l09-as",
    )
    assert sl_nostress.total_matching_concepts >= 39
    assert "ˈ a s" in sl_nostress.rendered_grid


@pytest.mark.skipif(not RUN2_CKPT.exists(), reason="run2_v2 checkpoint not present")
def test_replay_run2_v2_stratum_clade_ledger_and_tier1a_cap() -> None:
    """Replay run2_v2@r29 & finalized: native_regular guard, no ghost Proto_East Root:p0, clade ledger."""
    _LOAN_STRATUM_CACHE.clear()
    ws_r29 = _load_checkpoint_ws(RUN2_CKPT, at_rev=29)

    # At rev=29 (before LLM reversed CONCEPT_004), L08 must NOT falsely point to L02 or ghost Proto_East (Root:p0)
    res_l08 = check_loan_stratum(ws_r29, form_id="F_L08_CONCEPT_004_01")
    assert res_l08.suggested_donor == "?"
    assert res_l08.direction_verdict in ("native_regular", "reverse_supported")
    assert all(
        not (c.donor_id == "Proto_East" and c.donor_form_id and ":p0" in c.donor_form_id)
        for c in res_l08.candidates
    )

    # At rev=29, L02 CONCEPT_004 (skipped r3 j>tʃ) must NOT rank ghost Proto_East (Root:p0) #1!
    res_l02 = check_loan_stratum(ws_r29, form_id="F_L02_CONCEPT_004_01")
    assert res_l02.suggested_donor != "Proto_East"
    assert res_l02.direction_verdict == "forward_supported"
    assert all(
        not (c.donor_id == "Proto_East" and c.donor_form_id and ":p0" in c.donor_form_id)
        for c in res_l02.candidates
    )

    # Finalized checkpoint: clade-scoped query_ledger("borrowings", scope="Proto_SE") matches rollup!
    ws_fin = _load_checkpoint_ws(RUN2_CKPT)
    board = ws_fin.render_working_board()
    se_rollup = next(r for r in board.node_rollups if r.node_id == "Proto_SE")
    if se_rollup.quarantined_loan_count > 0:
        led = ws_fin.query_ledger("borrowings", scope="Proto_SE")
        assert led["total_count"] >= se_rollup.quarantined_loan_count


@pytest.mark.skipif(not RUN3_CKPT.exists(), reason="run3_v2 checkpoint not present")
def test_replay_run3_v2_tonal_profile_excludes_tones_from_edges() -> None:
    """Replay run3_v2: [LEXICON_PROFILE] reports tones=... and never mislabels tones as frequent_edges."""
    ws = _load_checkpoint_ws(RUN3_CKPT)
    msg = build_initial_family_user_message(ws)
    profile = msg.split("[LEXICON_PROFILE]\n", 1)[1].split("\n\n", 1)[0]
    for line in profile.splitlines():
        assert "tones=" in line
        if "frequent_edges=[" in line:
            edges_txt = line.split("frequent_edges=[", 1)[1].split("]", 1)[0]
            for tok in edges_txt.replace("-", " ").replace(",", " ").split():
                assert not is_tone_token(tok), f"Tone token leaked into frequent_edges: {line}"


@pytest.mark.skipif(not RUN4_CKPT.exists(), reason="run4_v2 checkpoint not present")
def test_replay_run4_v2_stress_insensitive_suffix_a_long() -> None:
    """Replay run4_v2: apply_morpheme_pattern(L05, suffix, ['aː'], dry_run=True) matches stressed -ˈaː forms!"""
    ws = _load_checkpoint_ws(RUN4_CKPT)
    dry = apply_morpheme_pattern(
        ws,
        rationale="Match final -aː suffix on stress-marked L05 in run4_v2.",
        language_id="L05",
        pattern_kind="suffix",
        affix_segments=("aː",),
        dry_run=True,
    )
    assert dry.matched_count >= 50


@pytest.mark.skipif(not RUN5_CKPT.exists(), reason="run5_v2 checkpoint not present")
def test_replay_run5_v2_concept_043_bidirectional_and_cognacy_scan() -> None:
    """Replay run5_v2@r41 & finalized: CONCEPT_043 reverses L02->L09 hallucination and flags true borrower L02."""
    _LOAN_STRATUM_CACHE.clear()
    ws_r41 = _load_checkpoint_ws(RUN5_CKPT, at_rev=41)

    # Reversed direction (L02 -> L09) MUST be flagged reverse_supported with suggested_donor="?"!
    res_l09 = check_loan_stratum(ws_r41, form_id="F_L09_CONCEPT_043_01")
    assert res_l09.direction_verdict == "reverse_supported"
    assert res_l09.suggested_donor == "?"

    # Forward direction (L09 -> L02) MUST be forward_supported with donor=L09 and after_rule=r8 (or r71 at fin)!
    res_l02 = check_loan_stratum(ws_r41, form_id="F_L02_CONCEPT_043_01")
    assert res_l02.direction_verdict == "forward_supported"
    assert res_l02.suggested_donor == "L09"
    assert res_l02.suggested_after_rule == "r8"

    # inspect_cognate_candidates on CONCEPT_043 must NOT falsely accuse L09 and MUST surface L02!
    scan = inspect_cognate_candidates(
        ws_r41, concept_ids=("CONCEPT_043",), include_cross_concept_shifts=False, limit=25
    )
    fids = {o.form_id for o in scan.cluster_outliers}
    assert "F_L09_CONCEPT_043_01" not in fids
    assert "F_L02_CONCEPT_043_01" in fids


def test_gate_review_fixes_donor_skip_protection_b3_recurrence_and_edge_resilience() -> None:
    """Regression tests for #523 gate-review items:
    1. b.0 donor protection must NOT hide a rule-skipping donor with 0 < fwd_ned < 0.30.
    2. b.3 single-concept 2-taxon cluster with one unique segment must NOT false-promote.
    3. _live_forward_fit_by_node works even if snap.branch_rules omits an empty edge key.
    4. read_lexicon_slice ignores standalone stress tokens cleanly in phon_nostress.
    """
    # 1. b.0 donor-skip protection guard: Proto_Sub=(L03,L10) replaces Proto_East with 'k a t a'
    #    matching external L01='k a t a' which skipped Root->N1 rule k>x (0 < fned < 0.30, d_fails=False)!
    #    L01 must NOT be protected by protected_donor_fids (still surfaces as rule-skipping loan)!
    taxa = ("L01", "L02", "L03", "L04", "L05", "L06", "L07", "L08", "L09", "L10")
    newick = (
        "((L01,L02)Proto_A,(L04,L08)Proto_B,L05,"
        "(((L03,L10)Proto_Sub,(L06,L07)Proto_C)Proto_East,L09)Proto_CoreEast)Root;"
    )
    concept_forms: dict[str, dict[str, tuple[str, ...]]] = {
        # Proto_Sub & L01 share 'k a t a', while Root/Proto_East/Proto_C/L09 have 'p u g i' -> c_replaced=True!
        # Proto_A has rule k>x so L01='k a t a' skipped k>x relative to Proto_A='k a t a'->pred 'x a t a'!
        "C_SKIPPROT": {
            "L01": ("k", "a", "t", "a"),
            "L02": ("x", "a", "t", "a"),
            "L03": ("k", "a", "t", "a"),
            "L04": ("k", "a", "t", "a"),
            "L05": ("p", "u", "g", "i"),
            "L06": ("p", "u", "g", "i"),
            "L07": ("p", "u", "g", "i"),
            "L08": ("p", "u", "g", "i"),
            "L09": ("p", "u", "g", "i"),
            "L10": ("k", "a", "t", "a"),
        },
        # Single-concept 2-taxon innovation with unique 'ɬ' ONLY in 1 concept -> b.3 MUST NOT false-promote!
        "C_ONE_EXOTIC": {
            "L01": ("ɬ", "e", "k", "u"),
            "L02": ("ɬ", "e", "k", "u"),
            "L03": ("p", "a", "t", "a"),
            "L04": ("p", "a", "t", "a"),
            "L05": ("p", "a", "t", "a"),
            "L06": ("p", "a", "t", "a"),
            "L07": ("p", "a", "t", "a"),
            "L08": ("p", "a", "t", "a"),
            "L09": ("p", "a", "t", "a"),
            "L10": ("p", "a", "t", "a"),
        },
    }
    ws = _make_ws("gate_rev_w4", taxa, concept_forms, newick=newick, min_concepts=15)
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add k>x on Proto_A->L01 so L01='kata' provably skips k>x.",
            parent_id="Proto_A",
            child_id="L01",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Velar spirantization.", rule_id="R_KX1", dsl="k > x / _"),),
        ),
        ws,
        "rules-l01",
    )
    _install_clusters(
        ws,
        (
            ("C_SKIPPROT", ("F_L01_C_SKIPPROT_01", "F_L03_C_SKIPPROT_01", "F_L10_C_SKIPPROT_01")),
            ("C_SKIPPROT", ("F_L02_C_SKIPPROT_01", "F_L04_C_SKIPPROT_01")),
            ("C_SKIPPROT", ("F_L05_C_SKIPPROT_01", "F_L06_C_SKIPPROT_01", "F_L07_C_SKIPPROT_01", "F_L08_C_SKIPPROT_01", "F_L09_C_SKIPPROT_01")),
            ("C_ONE_EXOTIC", ("F_L01_C_ONE_EXOTIC_01", "F_L02_C_ONE_EXOTIC_01")),
            ("C_ONE_EXOTIC", ("F_L03_C_ONE_EXOTIC_01", "F_L04_C_ONE_EXOTIC_01", "F_L05_C_ONE_EXOTIC_01", "F_L06_C_ONE_EXOTIC_01", "F_L07_C_ONE_EXOTIC_01", "F_L08_C_ONE_EXOTIC_01", "F_L09_C_ONE_EXOTIC_01", "F_L10_C_ONE_EXOTIC_01")),
        ),
    )
    _commit_protos(
        ws,
        {
            "Root": {"C_SKIPPROT": ("p", "u", "g", "i"), "C_ONE_EXOTIC": ("p", "a", "t", "a")},
            "Proto_CoreEast": {"C_SKIPPROT": ("p", "u", "g", "i"), "C_ONE_EXOTIC": ("p", "a", "t", "a")},
            "Proto_East": {"C_SKIPPROT": ("p", "u", "g", "i"), "C_ONE_EXOTIC": ("p", "a", "t", "a")},
            "Proto_A": {"C_SKIPPROT": ("k", "a", "t", "a"), "C_ONE_EXOTIC": ("ɬ", "e", "k", "u")},
        },
    )
    scan = inspect_cognate_candidates(
        ws,
        concept_ids=("C_SKIPPROT", "C_ONE_EXOTIC"),
        include_cross_concept_shifts=False,
        limit=25,
    )
    by_fid = {o.form_id: o for o in scan.cluster_outliers}
    # Rule-skipping L01 was NOT hidden by protected_donor_fids!
    assert "F_L01_C_SKIPPROT_01" in by_fid
    assert by_fid["F_L01_C_SKIPPROT_01"].recommended_action == "check_loan_stratum"
    # Single-concept 2-taxon cluster C_ONE_EXOTIC with 'ɬ' in only 1 concept NOT promoted by b.3!
    assert not any(
        o.concept_id == "C_ONE_EXOTIC" and "multi-taxon" in o.reason
        for o in scan.cluster_outliers
    )

    # 3. _live_forward_fit_by_node works even when branch_rules omits an empty edge key
    def _drop_empty_edge(snap, _alloc):
        br = {k: v for k, v in snap.branch_rules.items() if k != "Proto_A->L02"}
        return {"branch_rules": br}

    ws.commit_mutation("drop_empty_edge", "Verify live fit cache does not depend on empty branch_rules key.", _drop_empty_edge)
    ws.record_live_branch_fit(ws.rev, "Proto_A->L02", 0.88)
    assert ws._live_forward_fit_by_node(ws.rev).get("Proto_A") == 0.88

    # 4. read_lexicon_slice strips standalone stress tokens cleanly without '' artifacts
    ws_standalone = _make_ws(
        "standalone_stress_slice",
        ("L1", "L2"),
        {"C001": {"L1": ("m", "ˈ", "a", "s"), "L2": ("m", "a", "s")}},
        min_concepts=10,
    )
    sl = read_lexicon_slice(
        ReadLexiconSliceArgs(taxon_ids=("L1",), ends_with=("a", "s")),
        ws_standalone,
        "slice-standalone-stress",
    )
    assert sl.total_matching_concepts == 1
