"""Comprehensive multi-typology unit tests for de-overfitted Bucket C heuristics.

Covers all three panel-flagged de-overfitting fixes:
1. ``cognate_reconstruction/phonology/conservatism.py``:
   - Diphthong monophthongization (``CVV > CV``, e.g. ``pauk > pok``) & medial syncope
     (``CVCVC > CVCC``) keep 100% coda credit and zero ``vowel_apocope`` flag.
   - Conservative monosyllabic ``CVC`` alongside uniform vocalic suffixation, paragoge
     (uniform and echo-vowel), prothesis, and disyllabic compounding is never falsely
     tagged ``vowel_apocope``, while coda-dropping daughters with vocalic prefixes/suffixes
     still receive ``coda_erosion``.
   - Unequal-length blind form lists and explicit ``concept_forms_by_taxon`` matching.
2. ``cognate_reconstruction/workspace/topology.py`` (``diagnose_root_asymmetries``):
   - Small-sample (``n=3+3``) and moderately skewed (``5:1`` vs ``1:5``) unconditioned
     mergers are protected by ``n1 >= 3, n2 >= 3`` + exact Fisher Bonferroni (``p_bonf < 0.02``).
   - Merged-taxa environment check ensures a split is not discounted when the conditioning
     environment never occurs in the merged taxa.
   - Soft downweighting (``1 - 0.85 * TVD``) preserves non-zero merger polarization on
     multi-taxon distinguishing clades instead of hard ``0.0`` erasure.
   - 2-taxon diverse ``[V, None]`` lexical final-vowel retention is NEVER blindly marked
     ``paragoge_apocope_symmetric = True``.
   - Echo-vowel paragoge (``puk > puku, pit > piti, tal > tala``) IS recognized as
     ``paragoge_apocope_symmetric = True`` and cannot hijack root placement.
3. ``cognate_reconstruction/workspace/cognacy.py`` (``inspect_cognate_candidates``):
   - Corpus-size-normalized Tier-0 thresholds scale cleanly from 40 concepts to 250 concepts
     (4 loans sharing a borrowed phoneme in a 250-concept list all fire).
   - Per-pair adaptive donor NED ceiling tightens for closely related dialects and relaxes
     for deeply diverged external branches.
   - Multi-form external-substrate strata (recurring non-inherited exotic segment or alien
     onset consonant cluster) surface as ``check_loan_stratum``, while native-phoneme
     coinages/compounds stay strictly in Tier 3 (``eject_false_cognate``).
   - Witness-relative 1-segment stub filter (``len(p_phon) < 2 and median_witness_len >= 2.5``)
     preserves genuine monosegmental roots (``*o``, ``*i``) while suppressing truncation stubs.
"""

from __future__ import annotations

import pytest

from cognate_reconstruction.phonology.conservatism import compute_child_conservatism_reports
from cognate_reconstruction.schemas.wordlist_input import InputForm, TaxonSpec, WordlistInput
from cognate_reconstruction.schemas.workspace import NodeProtoLexiconState, OrderedSoundRule
from cognate_reconstruction.workspace.cognacy import (
    edit_cognate_clusters,
    inspect_cognate_candidates,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import diagnose_root_asymmetries, propose_clade


# =============================================================================
# Fix 1 — conservatism.py: Multi-Typology Edge-Aligned Apocope vs. Coda-Loss
# =============================================================================


def test_conservatism_diphthong_monophthongization_preserves_coda_credit_and_no_apocope_flag() -> None:
    """CVVC > CVC monophthongization (pauk > pok) keeps 100% coda credit and zero vowel_apocope."""
    diphthong_cvc = (
        ("p", "a", "u", "k"),
        ("t", "a", "i", "l"),
        ("k", "a", "u", "n"),
        ("m", "a", "i", "p"),
        ("r", "o", "u", "t"),
        ("s", "a", "i", "m"),
        ("b", "e", "u", "r"),
        ("l", "u", "i", "g"),
        ("n", "o", "u", "d"),
        ("d", "a", "i", "s"),
    )
    monophthong_cvc = (
        ("p", "o", "k"),
        ("t", "e", "l"),
        ("k", "o", "n"),
        ("m", "e", "p"),
        ("r", "o", "t"),
        ("s", "e", "m"),
        ("b", "o", "r"),
        ("l", "i", "g"),
        ("n", "o", "d"),
        ("d", "e", "s"),
    )
    # Coda-dropping sister retains diphthongs (mean_v=2.0, mean_len=3.0) while losing all codas!
    coda_eroded_diphthong = tuple(w[:-1] for w in diphthong_cvc)

    reports = compute_child_conservatism_reports(
        {
            "Diphthong_CVC": diphthong_cvc,
            "Monophthong_CVC": monophthong_cvc,
            "Coda_Eroded": coda_eroded_diphthong,
        },
        taxon_order=("Diphthong_CVC", "Monophthong_CVC", "Coda_Eroded"),
    )
    by_tid = {r.taxon_id: r for r in reports}

    # Monophthong_CVC did NOT expose pseudo-codas via final-vowel apocope!
    assert by_tid["Monophthong_CVC"].final_apocope_exposure_rate == pytest.approx(0.0)
    assert "vowel_apocope" not in by_tid["Monophthong_CVC"].erosion_flags
    assert "coda_erosion" not in by_tid["Monophthong_CVC"].erosion_flags
    # Coda_Eroded lost genuine codas even though its mean_v=2.0 > Monophthong_CVC's mean_v=1.0!
    assert by_tid["Coda_Eroded"].final_coda_loss_rate >= 0.9
    assert "coda_erosion" in by_tid["Coda_Eroded"].erosion_flags
    # Monophthong_CVC retains full coda credit and soundly beats Coda_Eroded!
    assert by_tid["Monophthong_CVC"].conservatism_score > by_tid["Coda_Eroded"].conservatism_score + 1.5
    assert by_tid["Diphthong_CVC"].recommended_witness is True


def test_conservatism_medial_syncope_preserves_coda_credit_and_no_apocope_flag() -> None:
    """Medial vowel syncope (CVCVC > CVCC) lowers mean_v without exposing new final pseudo-codas."""
    unsyncopated = (
        ("p", "a", "t", "u", "k"),
        ("k", "o", "n", "i", "l"),
        ("s", "a", "m", "e", "r"),
        ("b", "e", "p", "o", "d"),
        ("t", "u", "r", "a", "n"),
        ("m", "i", "k", "a", "s"),
        ("l", "a", "g", "u", "p"),
        ("n", "o", "d", "i", "m"),
        ("d", "a", "b", "u", "t"),
        ("r", "e", "s", "i", "g"),
    )
    medial_syncope = tuple(w[:3] + w[4:] for w in unsyncopated)
    reports = compute_child_conservatism_reports(
        {"Unsyncopated": unsyncopated, "Medial_Syncope": medial_syncope},
        taxon_order=("Unsyncopated", "Medial_Syncope"),
    )
    by_tid = {r.taxon_id: r for r in reports}

    assert by_tid["Medial_Syncope"].final_apocope_exposure_rate == pytest.approx(0.0)
    assert "vowel_apocope" not in by_tid["Medial_Syncope"].erosion_flags
    assert by_tid["Medial_Syncope"].coda_entropy_bits == pytest.approx(
        by_tid["Unsyncopated"].coda_entropy_bits
    )


def test_conservatism_monosyllabic_cvc_vs_suffixation_paragoge_compounding_and_prefixed_coda_loss() -> None:
    """Monosyllabic CVC avoids false vowel_apocope; coda-dropping prefixed/suffixed sister still flags coda_erosion."""
    cvc_base = (
        ("p", "u", "k"),
        ("k", "a", "n"),
        ("t", "a", "l"),
        ("m", "i", "p"),
        ("r", "o", "t"),
        ("s", "a", "m"),
        ("b", "e", "r"),
        ("l", "u", "g"),
        ("n", "o", "d"),
        ("d", "a", "s"),
    )

    # (a) Uniform paragoge / vocalic suffixation (puk > puki) & echo-vowel paragoge (puk > puku, mip > mipi)
    uniform_paragoge = tuple(w + ("i",) for w in cvc_base)
    echo_paragoge = tuple(w + (w[1],) for w in cvc_base)
    for peer_name, peer_forms in (("UniformParag", uniform_paragoge), ("EchoParag", echo_paragoge)):
        reps = compute_child_conservatism_reports(
            {"CVC_Core": cvc_base, peer_name: peer_forms},
            taxon_order=("CVC_Core", peer_name),
        )
        by_tid = {r.taxon_id: r for r in reps}
        assert by_tid["CVC_Core"].final_apocope_exposure_rate == pytest.approx(0.0)
        assert "vowel_apocope" not in by_tid["CVC_Core"].erosion_flags
        assert by_tid["CVC_Core"].recommended_witness is True
        assert by_tid["CVC_Core"].conservatism_score > by_tid[peer_name].conservatism_score

    # (b) Disyllabic compounding + vocalic-prefixed coda erosion (puk > a-pu raises mean_v to 2.0!)
    second_roots = (
        ("t", "a", "l", "o"),
        ("m", "e", "r", "i"),
        ("s", "o", "p", "a"),
        ("n", "a", "k", "u"),
        ("b", "i", "l", "e"),
        ("g", "o", "n", "a"),
        ("k", "u", "d", "i"),
        ("r", "e", "m", "o"),
        ("p", "i", "s", "a"),
        ("l", "o", "t", "u"),
    )
    compounded = tuple(w + r2 for w, r2 in zip(cvc_base, second_roots, strict=True))
    prefixed_coda_eroded = tuple(("a",) + w[:-1] for w in cvc_base)
    reps_b = compute_child_conservatism_reports(
        {
            "CVC_Core": cvc_base,
            "Compounded": compounded,
            "Prefixed_CV_Eroded": prefixed_coda_eroded,
        },
        taxon_order=("CVC_Core", "Compounded", "Prefixed_CV_Eroded"),
    )
    by_b = {r.taxon_id: r for r in reps_b}
    assert by_b["CVC_Core"].final_apocope_exposure_rate == pytest.approx(0.0)
    assert "vowel_apocope" not in by_b["CVC_Core"].erosion_flags
    assert by_b["CVC_Core"].recommended_witness is True
    assert by_b["Prefixed_CV_Eroded"].mean_vowel_count == pytest.approx(2.0)
    assert by_b["Prefixed_CV_Eroded"].final_coda_loss_rate >= 0.9
    assert "coda_erosion" in by_b["Prefixed_CV_Eroded"].erosion_flags
    assert "coda_erosion" not in by_b["Compounded"].erosion_flags

    # (c) Vocalic prothesis (puk > a-puk) + vocalic-suffixed coda erosion (puk > pu-a)
    prothetic = tuple(("a",) + w for w in cvc_base)
    suffixed_coda_eroded = tuple(w[:-1] + ("a",) for w in cvc_base)
    reps_c = compute_child_conservatism_reports(
        {
            "CVC_Core": cvc_base,
            "Prothetic": prothetic,
            "Suffixed_CV_Eroded": suffixed_coda_eroded,
        },
        taxon_order=("CVC_Core", "Prothetic", "Suffixed_CV_Eroded"),
    )
    by_c = {r.taxon_id: r for r in reps_c}
    assert by_c["CVC_Core"].final_apocope_exposure_rate == pytest.approx(0.0)
    assert "vowel_apocope" not in by_c["CVC_Core"].erosion_flags
    assert by_c["Suffixed_CV_Eroded"].final_coda_loss_rate >= 0.9
    assert "coda_erosion" in by_c["Suffixed_CV_Eroded"].erosion_flags


def test_conservatism_unequal_length_blind_matching_and_explicit_concept_map() -> None:
    """Unequal list lengths (e.g. quarantined loans) and explicit concept maps detect apocope accurately."""
    proto_cvcv = (
        ("p", "u", "k", "i"),
        ("ts", "a", "l", "o"),
        ("k", "a", "n", "e"),
        ("m", "u", "b", "i"),
        ("n", "u", "k", "u"),
        ("t", "a", "l", "i"),
        ("b", "o", "d", "a"),
        ("m", "e", "r", "o"),
        ("s", "i", "p", "a"),
        ("l", "o", "g", "i"),
    )
    apoc = tuple(w[:-1] for w in proto_cvcv)
    # Drop 2 forms from Conservative so list lengths differ (8 vs 10) and indices shift!
    reps_blind = compute_child_conservatism_reports(
        {"Conservative": proto_cvcv[2:], "Apocopated": apoc},
        taxon_order=("Conservative", "Apocopated"),
    )
    by_blind = {r.taxon_id: r for r in reps_blind}
    assert by_blind["Apocopated"].final_apocope_exposure_rate >= 0.75
    assert "vowel_apocope" in by_blind["Apocopated"].erosion_flags
    assert by_blind["Conservative"].recommended_witness is True

    # Explicit concept_forms_by_taxon matches strictly by concept key regardless of list order.
    cids = tuple(f"C{i:02d}" for i in range(1, len(proto_cvcv) + 1))
    reps_explicit = compute_child_conservatism_reports(
        {"Conservative": proto_cvcv, "Apocopated": tuple(reversed(apoc))},
        taxon_order=("Conservative", "Apocopated"),
        concept_forms_by_taxon={
            "Conservative": dict(zip(cids, proto_cvcv, strict=True)),
            "Apocopated": dict(zip(cids, apoc, strict=True)),
        },
    )
    by_exp = {r.taxon_id: r for r in reps_explicit}
    assert by_exp["Apocopated"].final_apocope_exposure_rate == pytest.approx(1.0)
    assert "vowel_apocope" in by_exp["Apocopated"].erosion_flags
    assert by_exp["Conservative"].recommended_witness is True


# =============================================================================
# Fix 2 — topology.py: Statistical Conditioning Guard, 2-Taxon [V, None] & Echo-Paragoge
# =============================================================================


def _make_abcd_merger_workspace(
    q_stems: tuple[tuple[str, ...], ...],
    k_stems: tuple[tuple[str, ...], ...],
    *,
    dataset_id: str,
    append_vowel_in_ab_on_final_k: bool = False,
) -> FamilyWorkspace:
    """Build 4-taxon tree Root->(A, Clade_BCD(B, Proto_East(C, D))) with *q/*k > k merger in A,B."""
    forms: list[InputForm] = []
    cids: list[str] = []
    idx = 0
    for stem in q_stems:
        idx += 1
        cid = f"Q{idx:02d}"
        cids.append(cid)
        ab_segs = tuple("k" if s == "q" else s for s in stem)
        if append_vowel_in_ab_on_final_k and ab_segs[-1] == "k":
            ab_segs = ab_segs + ("a",)
        cd_segs = stem  # retains q (distinct from k)
        for tid, segs in (("A", ab_segs), ("B", ab_segs), ("C", cd_segs), ("D", cd_segs)):
            forms.append(InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=segs))
    for stem in k_stems:
        idx += 1
        cid = f"K{idx:02d}"
        cids.append(cid)
        ab_segs = stem
        if append_vowel_in_ab_on_final_k and ab_segs[-1] == "k":
            ab_segs = ab_segs + ("a",)
        for tid, segs in (("A", ab_segs), ("B", ab_segs), ("C", stem), ("D", stem)):
            forms.append(InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=segs))

    filler_stems = (
        ("m", "a", "n", "a"),
        ("l", "o", "r", "i"),
        ("s", "e", "n", "u"),
        ("b", "i", "m", "a"),
        ("d", "u", "l", "o"),
        ("r", "a", "p", "i"),
    )
    f_idx = 0
    while len(cids) < 10:
        f_idx += 1
        cid = f"F{f_idx:02d}"
        cids.append(cid)
        fstem = filler_stems[(f_idx - 1) % len(filler_stems)]
        for tid in ("A", "B", "C", "D"):
            forms.append(InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=fstem))

    wl = WordlistInput(
        dataset_id=dataset_id,
        taxa=tuple(TaxonSpec(taxon_id=t) for t in ("A", "B", "C", "D")),
        concept_ids=tuple(cids),
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    propose_clade(
        ws,
        rationale="Group C and D under Proto_East.",
        parent_id="Root",
        children=("C", "D"),
        proposed_node_id="Proto_East",
    )
    # Deliberately mis-root inside (A, B): Root -> (A, Clade_BCD(B, Proto_East))
    propose_clade(
        ws,
        rationale="Temporarily root between A and (B, Proto_East) to test merger asymmetry recovery.",
        parent_id="Root",
        children=("B", "Proto_East"),
        proposed_node_id="Clade_BCD",
    )
    return ws


def test_diagnose_root_asymmetries_skewed_unconditioned_mergers_and_soft_downweighting() -> None:
    """Small-sample & phonotactically skewed *q/*k mergers are protected; merged-env & soft weights work."""
    # (0) Tiny samples (n1=2, n2=2 blocked by n>=3 guard; n1=3, n2=3 with purity=1.0 on one side:
    #     [[2,1],[0,3]] blocked by exact Fisher Bonferroni): previously old 834f9bf allowed N < 8
    #     whenever purity == 1.0, erasing small mergers!
    for label, q_t, k_t in (
        (
            "tiny_2x2_qk_merger",
            (("p", "a", "q"), ("q", "a", "l", "a")),
            (("k", "a", "m", "a"), ("k", "o", "n", "a")),
        ),
        (
            "tiny_3x3_qk_merger",
            (("p", "a", "q"), ("t", "o", "q"), ("q", "a", "l", "a")),
            (("k", "a", "m", "a"), ("k", "o", "n", "a"), ("k", "u", "l", "a")),
        ),
    ):
        ws_tiny = _make_abcd_merger_workspace(q_t, k_t, dataset_id=label)
        diag_tiny = diagnose_root_asymmetries(ws_tiny)
        qk_tiny = [
            m
            for m in diag_tiny["detected_merger_pairs"]
            if set(m["merged_taxa"]) == {"A", "B"}
            and set(m["distinguishing_taxa"]) == {"C", "D"}
            and m["merged_reflex"] == "k"
        ]
        assert qk_tiny, f"Expected *q/*k merger pair in {label}"
        assert all(m["is_conditioned_split"] is False for m in qk_tiny)
        assert all(m["conditioning_p_value"] >= 0.02 for m in qk_tiny)
        wrong_tiny = next(c for c in diag_tiny["ranked_candidates"] if c["is_current_root"])
        assert wrong_tiny["impossible_unconditioned_split_count"] >= 1

    # (a) Medium phonotactically skewed *q/*k merger (5:1 vs 1:5 => TVD=0.667, purity=0.833, N=12):
    # Previously old 834f9bf falsely zeroed this out! Exact Fisher Bonferroni p_bonf = 0.72 >> 0.02!
    q_skewed = (
        ("p", "a", "q"),
        ("t", "o", "q"),
        ("m", "a", "q"),
        ("n", "u", "q"),
        ("l", "e", "q"),
        ("q", "a", "l", "a"),  # 1 prevocalic *q gives shared context with *k
    )
    k_skewed = (
        ("k", "a", "m", "a"),
        ("k", "o", "n", "a"),
        ("k", "u", "l", "a"),
        ("k", "e", "r", "a"),
        ("k", "i", "s", "a"),
        ("s", "a", "k"),  # 1 word-final *k
    )
    ws_skew = _make_abcd_merger_workspace(q_skewed, k_skewed, dataset_id="skewed_qk_merger")
    diag_skew = diagnose_root_asymmetries(ws_skew)
    qk_pairs = [
        m
        for m in diag_skew["detected_merger_pairs"]
        if set(m["merged_taxa"]) == {"A", "B"}
        and set(m["distinguishing_taxa"]) == {"C", "D"}
        and m["merged_reflex"] == "k"
    ]
    assert qk_pairs, f"Expected *q/*k merger pair, got {diag_skew['detected_merger_pairs']}"
    assert all(m["is_conditioned_split"] is False for m in qk_pairs)
    assert all(m["conditioning_p_value"] >= 0.02 for m in qk_pairs)
    # Wrong root (A | B,C,D) gets impossible split; true basal root (A,B)|(C,D) ranks #1!
    wrong_cur = next(c for c in diag_skew["ranked_candidates"] if c["is_current_root"])
    assert wrong_cur["impossible_unconditioned_split_count"] >= 1
    best = diag_skew["ranked_candidates"][0]
    assert {frozenset(st) for st in best["primary_subtrees"]} == {
        frozenset({"A", "B"}),
        frozenset({"C", "D"}),
    }

    # (b) Merged-taxa environment check: *q and *k share identical left context (V _),
    #     with *q mostly in _ # (9/10) and *k mostly in _ V (9/10) in C,D — while in A,B
    #     merged 'k' NEVER occurs in _ # (A,B added final -a after final -k!).
    q_big = (
        ("p", "a", "q"),
        ("t", "o", "q"),
        ("m", "a", "q"),
        ("n", "u", "q"),
        ("l", "e", "q"),
        ("r", "a", "q"),
        ("s", "o", "q"),
        ("b", "u", "q"),
        ("d", "i", "q"),
        ("p", "a", "q", "a"),
    )
    k_big = (
        ("p", "a", "k", "a"),
        ("t", "o", "k", "a"),
        ("m", "a", "k", "a"),
        ("n", "u", "k", "a"),
        ("l", "e", "k", "a"),
        ("r", "a", "k", "a"),
        ("s", "o", "k", "a"),
        ("b", "u", "k", "a"),
        ("d", "i", "k", "a"),
        ("s", "a", "k"),
    )
    ws_env_miss = _make_abcd_merger_workspace(
        q_big,
        k_big,
        dataset_id="merged_env_missing_qk",
        append_vowel_in_ab_on_final_k=True,
    )
    diag_env = diagnose_root_asymmetries(ws_env_miss)
    qk_env = [
        m
        for m in diag_env["detected_merger_pairs"]
        if set(m["merged_taxa"]) == {"A", "B"}
        and set(m["distinguishing_taxa"]) == {"C", "D"}
        and m["merged_reflex"] == "k"
    ]
    assert qk_env
    # Because A,B NEVER have 'k' word-finally (_ #), the _ # environment check prevents discounting!
    assert all(m["is_conditioned_split"] is False for m in qk_env)

    # (c) Soft downweighting (never hard 0.0 skip): when A,B DO have 'k' in both _ # and _ V
    #     and C,D have 9:1 vs 1:9 (p_bonf < 0.02, TVD = 0.80 >= 0.65), imp_split is suppressed
    #     on the wrong root while basal (A,B)|(C,D) STILL gets positive soft merger credit!
    ws_soft = _make_abcd_merger_workspace(
        q_big,
        k_big,
        dataset_id="soft_downweight_qk",
        append_vowel_in_ab_on_final_k=False,
    )
    diag_soft = diagnose_root_asymmetries(ws_soft)
    qk_soft = [
        m
        for m in diag_soft["detected_merger_pairs"]
        if set(m["merged_taxa"]) == {"A", "B"}
        and set(m["distinguishing_taxa"]) == {"C", "D"}
        and m["merged_reflex"] == "k"
    ]
    assert qk_soft and all(m["conditioning_p_value"] < 0.02 for m in qk_soft)
    assert all(m["is_conditioned_split"] is True for m in qk_soft)
    wrong_soft = next(c for c in diag_soft["ranked_candidates"] if c["is_current_root"])
    assert wrong_soft["impossible_unconditioned_split_count"] == 0
    basal_soft = next(
        c
        for c in diag_soft["ranked_candidates"]
        if {frozenset(st) for st in c["primary_subtrees"]}
        == {frozenset({"A", "B"}), frozenset({"C", "D"})}
    )
    assert basal_soft["merger_asymmetry_score"] > 0.0


def test_diagnose_root_asymmetries_two_taxon_diverse_final_vowels_not_marked_paragoge() -> None:
    """2-taxon [V, None] diverse lexical final vowels (-a/-e/-i/-o/-u) MUST NOT be marked paragoge."""
    # All 15 stems have diverse unpredictable lexical final vowels (3 each of a, e, i, o, u; 0% echo).
    stems = (
        ("p", "u", "k", "a"),
        ("t", "i", "l", "a"),
        ("k", "o", "n", "a"),
        ("m", "a", "r", "e"),
        ("s", "u", "p", "e"),
        ("b", "o", "d", "e"),
        ("l", "a", "g", "i"),
        ("n", "u", "m", "i"),
        ("d", "o", "t", "i"),
        ("r", "a", "k", "o"),
        ("m", "i", "n", "o"),
        ("t", "e", "l", "o"),
        ("p", "a", "s", "u"),
        ("k", "e", "r", "u"),
        ("b", "i", "m", "u"),
    )
    cids = tuple(f"D{i:02d}" for i in range(1, len(stems) + 1))
    forms: list[InputForm] = []
    for cid, stem in zip(cids, stems, strict=True):
        forms.append(InputForm(form_id=f"A:{cid}:1", taxon_id="A", concept_id=cid, segments=stem))
        forms.append(InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=stem[:-1]))

    wl = WordlistInput(
        dataset_id="two_taxon_diverse_final_vowels",
        taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B")),
        concept_ids=cids,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    diag = diagnose_root_asymmetries(ws)
    a_lts = [lt for lt in diag["lost_trigger_witnesses"] if lt["preserved_taxa"] == ["A"]]
    assert len(a_lts) == 5, f"Expected 5 final vowel patterns (-a/-e/-i/-o/-u), got {a_lts}"
    # Previously the `if not v_counts:` bug blindly set paragoge_apocope_symmetric=True for 2 taxa!
    assert all(lt["paragoge_apocope_symmetric"] is False for lt in a_lts)


def test_diagnose_root_asymmetries_echo_vowel_paragoge_is_symmetric_and_does_not_hijack_root() -> None:
    """Echo-vowel paragoge (puk > puku, pit > piti, tal > tala) is symmetric and cannot hijack root."""
    # Root -> (Clade_AB(A, B), Clade_CD(C, D))
    # - Clade_AB shares natural p > f lenition
    # - D alone adds echo-vowel paragoge Ø > V_echo / V C _ # across 5 different vowels (20 stems)!
    stems = (
        ("p", "u", "k"), ("m", "u", "n"), ("l", "u", "r"), ("s", "u", "t"),
        ("p", "i", "t"), ("k", "i", "l"), ("m", "i", "n"), ("r", "i", "s"),
        ("p", "a", "l"), ("t", "a", "n"), ("k", "a", "m"), ("s", "a", "r"),
        ("p", "o", "t"), ("k", "o", "l"), ("m", "o", "r"), ("n", "o", "s"),
        ("p", "e", "n"), ("t", "e", "l"), ("k", "e", "r"), ("m", "e", "s"),
    )
    cids = tuple(f"E{i:02d}" for i in range(1, len(stems) + 1))
    forms: list[InputForm] = []
    for cid, stem in zip(cids, stems, strict=True):
        ab = tuple("f" if s == "p" else s for s in stem)
        c_form = stem
        d_form = stem + (stem[1],)  # exact echo vowel copy!
        for tid, segs in (("A", ab), ("B", ab), ("C", c_form), ("D", d_form)):
            forms.append(InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=segs))

    wl = WordlistInput(
        dataset_id="echo_vowel_paragoge_rooting",
        taxa=tuple(TaxonSpec(taxon_id=t) for t in ("A", "B", "C", "D")),
        concept_ids=cids,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    propose_clade(
        ws,
        rationale="Group A and B under Clade_AB via p > f.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Clade_AB",
    )
    propose_clade(
        ws,
        rationale="Group C and D under Clade_CD.",
        parent_id="Root",
        children=("C", "D"),
        proposed_node_id="Clade_CD",
    )
    diag = diagnose_root_asymmetries(ws)
    d_lts = [lt for lt in diag["lost_trigger_witnesses"] if lt["preserved_taxa"] == ["D"]]
    assert len(d_lts) == 5, f"Expected all 5 echo vowels (-a/-e/-i/-o/-u), got {d_lts}"
    assert all(lt["paragoge_apocope_symmetric"] is True for lt in d_lts)
    assert all("echo-vowel" in lt["description"] for lt in d_lts)

    by_id = {c["candidate_id"]: c for c in diag["ranked_candidates"]}
    basal = by_id["split_edge:Clade_AB<->Clade_CD"]
    wrong_d = by_id["split_edge:Clade_CD->D"]
    assert basal["lost_trigger_violations"] == []
    assert basal["impossible_unconditioned_split_count"] == 0
    assert basal["total_asymmetry_score"] >= wrong_d["total_asymmetry_score"]
    assert diag["ranked_candidates"][0]["candidate_id"] == "split_edge:Clade_AB<->Clade_CD"


# =============================================================================
# Fix 3 — cognacy.py: Corpus Scaling, Adaptive Donor Ceiling, Substrate Strata, Monosegmental Roots
# =============================================================================


def test_inspect_cognate_candidates_tier0_scales_to_250_and_40_concepts() -> None:
    """Corpus-scaled Tier-0 detects 4 loans sharing a borrowed phoneme in a 250-concept list & 1 in 40."""
    stems = (
        ("t", "a", "k", "a"),
        ("p", "a", "t", "a"),
        ("k", "o", "t", "u"),
        ("m", "a", "n", "i"),
        ("p", "o", "l", "u"),
    )

    # (a) 250-concept list: L01 keeps 't', L02/L03 shift t > ts; L01 borrows 4 words with 'ts'!
    cids_250 = tuple(f"C{i:03d}" for i in range(1, 251))
    loan_cids_250 = {"C247", "C248", "C249", "C250"}
    loan_forms_250 = {
        "C247": ("ts", "a", "k", "a"),
        "C248": ("ts", "o", "l", "u"),
        "C249": ("p", "a", "ts", "a"),
        "C250": ("k", "o", "ts", "u"),
    }
    forms_250: list[InputForm] = []
    for idx, cid in enumerate(cids_250):
        if cid in loan_cids_250:
            lform = loan_forms_250[cid]
            for tid in ("L01", "L02", "L03"):
                forms_250.append(
                    InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=lform)
                )
            continue
        base = stems[idx % len(stems)]
        bc = tuple("ts" if s == "t" else s for s in base)
        forms_250.append(InputForm(form_id=f"L01:{cid}:1", taxon_id="L01", concept_id=cid, segments=base))
        forms_250.append(InputForm(form_id=f"L02:{cid}:1", taxon_id="L02", concept_id=cid, segments=bc))
        forms_250.append(InputForm(form_id=f"L03:{cid}:1", taxon_id="L03", concept_id=cid, segments=bc))

    wl_250 = WordlistInput(
        dataset_id="tier0_250_concept_scaling",
        taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03")),
        concept_ids=cids_250,
        forms=tuple(forms_250),
    )
    ws_250 = FamilyWorkspace(wl_250)
    scan_250 = inspect_cognate_candidates(ws_250, include_cross_concept_shifts=False, limit=25)
    asym_250 = {o.form_id for o in scan_250.cluster_outliers if "asymmetric donor-phoneme" in o.reason}
    assert asym_250 == {f"L01:{cid}:1" for cid in loan_cids_250}

    # (b) 40-concept list: 1 loan carrying 'ts' still fires cleanly as Tier-0!
    cids_40 = tuple(f"K{i:03d}" for i in range(1, 41))
    forms_40: list[InputForm] = []
    for idx, cid in enumerate(cids_40):
        if cid == "K040":
            for tid in ("L01", "L02", "L03"):
                forms_40.append(
                    InputForm(
                        form_id=f"{tid}:{cid}:1",
                        taxon_id=tid,
                        concept_id=cid,
                        segments=("ts", "a", "k", "u"),
                    )
                )
            continue
        base = stems[idx % len(stems)]
        bc = tuple("ts" if s == "t" else s for s in base)
        forms_40.append(InputForm(form_id=f"L01:{cid}:1", taxon_id="L01", concept_id=cid, segments=base))
        forms_40.append(InputForm(form_id=f"L02:{cid}:1", taxon_id="L02", concept_id=cid, segments=bc))
        forms_40.append(InputForm(form_id=f"L03:{cid}:1", taxon_id="L03", concept_id=cid, segments=bc))

    wl_40 = WordlistInput(
        dataset_id="tier0_40_concept_scaling",
        taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03")),
        concept_ids=cids_40,
        forms=tuple(forms_40),
    )
    ws_40 = FamilyWorkspace(wl_40)
    scan_40 = inspect_cognate_candidates(ws_40, include_cross_concept_shifts=False, limit=15)
    asym_40 = [o.form_id for o in scan_40.cluster_outliers if "asymmetric donor-phoneme" in o.reason]
    assert asym_40 == ["L01:K040:1"]


def test_inspect_cognate_candidates_adaptive_per_pair_donor_ned_ceiling() -> None:
    """Adaptive per-pair NED ceiling relaxes up to 0.34 on diverged branches & tightens on close sisters."""
    concepts = tuple(f"C{i:03d}" for i in range(1, 26))
    stems = (
        ("p", "a", "t", "a"),
        ("k", "o", "n", "u"),
        ("m", "a", "l", "i"),
        ("s", "e", "r", "o"),
        ("t", "u", "m", "a"),
    )
    # Build deeply diverged external branch L01 (apocopated + prefixed 'o-' => high cognate NED ~0.35-0.45
    # against L02!) vs closely related direct sisters L02, L03 (nearly identical => cognate NED ~0.00-0.02).
    forms: list[InputForm] = []
    root_protos: dict[str, tuple[str, ...]] = {}
    bc_protos: dict[str, tuple[str, ...]] = {}

    for idx, cid in enumerate(concepts):
        stem = stems[idx % len(stems)]
        root_protos[cid] = stem
        if cid == "C024":
            # Adapted loan from diverged external branch L01 into L02 at NED ~ 0.333 (between 0.30 and 0.34!):
            # L01 has ('o', 'n', 'a', 'l', 'e', 'k'), Proto_BC innovated ('p', 'u', 'm', 'a', 'r', 'o', 't')
            # so L02's adapted loan ('n', 'a', 'l', 'e') has fwd_ned >= 0.45 and NED vs L01 = 0.333 <= 0.34!
            root_protos[cid] = ("o", "n", "a", "l", "e", "k")
            bc_protos[cid] = ("p", "u", "m", "a", "r", "o", "t")
            l01_segs: tuple[str, ...] = ("o", "n", "a", "l", "e", "k")
            l03_segs: tuple[str, ...] = ("p", "u", "m", "a", "r", "o", "t")
            l02_segs: tuple[str, ...] = ("n", "a", "l", "e")
        elif cid == "C025":
            # Close-sister tightening test: L02 & L03 are identical sisters (pair_cap ~ 0.14).
            # Proto_BC = ('p','a','k','a','m','o','r'), L03 has ('t','a','l','o'),
            # L02 has ('t','a','l','o','k') (NED vs L03 = 0.20 > tight sister cap ~0.14, < static 0.22!).
            root_protos[cid] = ("o", "p", "a", "k")
            bc_protos[cid] = ("p", "a", "k", "a", "m", "o", "r")
            l01_segs = ("o", "p", "a", "k")
            l03_segs = ("t", "a", "l", "o")
            l02_segs = ("t", "a", "l", "o", "k")
        else:
            bc_protos[cid] = stem
            l01_segs = ("o",) + stem[:-1]  # prefix + apocope => ~0.40 NED vs L02/L03
            l02_segs = stem
            l03_segs = stem

        forms.append(InputForm(form_id=f"L01:{cid}:1", taxon_id="L01", concept_id=cid, segments=l01_segs))
        forms.append(InputForm(form_id=f"L02:{cid}:1", taxon_id="L02", concept_id=cid, segments=l02_segs))
        forms.append(InputForm(form_id=f"L03:{cid}:1", taxon_id="L03", concept_id=cid, segments=l03_segs))

    wl = WordlistInput(
        dataset_id="adaptive_donor_ned_test",
        taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03")),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    propose_clade(
        ws,
        rationale="Group L02 and L03 as Proto_BC.",
        parent_id="Root",
        children=("L02", "L03"),
        proposed_node_id="Proto_BC",
    )

    # Ensure C024 L02 is singleton (as cold-start leaves divergent forms) and C001..C023 are merged cognates.
    for cid in concepts[:23]:
        edit_cognate_clusters(
            ws,
            rationale=f"Ensure accepted cognate cluster on {cid} for pairwise NED calibration.",
            concept_id=cid,
            action="merge_forms",
            form_ids=(f"L01:{cid}:1", f"L02:{cid}:1", f"L03:{cid}:1"),
        )
    for scid in ("C024", "C025"):
        cg = next((c for c in ws.current_snapshot.cognate_clusters.values() if f"L02:{scid}:1" in c.form_ids), None)
        if cg is not None and len(cg.form_ids) > 1:
            edit_cognate_clusters(
                ws,
                rationale=f"Split L02:{scid}:1 into singleton cluster.",
                concept_id=scid,
                action="split_form",
                form_ids=(f"L02:{scid}:1",),
            )

    def _install(snap, _alloc):
        lex = dict(snap.node_proto_lexicons)
        lex["Root"] = NodeProtoLexiconState(
            node_id="Root",
            committed_at_rev=snap.rev + 1,
            proto_forms_by_concept=root_protos,
            reconstructed_concept_count=len(root_protos),
            total_target_concepts=len(concepts),
            unaccounted_column_rate=0.0,
            status="draft",
        )
        lex["Proto_BC"] = NodeProtoLexiconState(
            node_id="Proto_BC",
            committed_at_rev=snap.rev + 1,
            proto_forms_by_concept=bc_protos,
            reconstructed_concept_count=len(bc_protos),
            total_target_concepts=len(concepts),
            unaccounted_column_rate=0.0,
            status="draft",
        )
        return {"node_proto_lexicons": lex}

    ws.commit_mutation("install_protos", "Install protos for adaptive NED test.", _install)
    scan = inspect_cognate_candidates(ws, concept_ids=("C024", "C025"), include_cross_concept_shifts=False)
    by_fid = {o.form_id: o for o in scan.cluster_outliers}
    assert "L02:C024:1" in by_fid
    # Adapted loan at NED=0.333 > old static 0.30 is now caught via adaptive pair_cap=0.34!
    assert by_fid["L02:C024:1"].recommended_action == "check_loan_stratum"
    assert "pair_cap=" in by_fid["L02:C024:1"].reason
    # Meanwhile, close sister L02-L03 tightens pair_cap to ~0.14 so NED=0.20 lookalike on C025
    # is NOT falsely corroborated by direct-sister match!
    assert "L02:C025:1" in by_fid
    assert "close cross-taxon donor match L03" not in by_fid["L02:C025:1"].reason


def test_inspect_cognate_candidates_external_substrate_strata_vs_native_coinages() -> None:
    """Multi-form external-substrate strata (exotic segment & alien onset cluster) surface as check_loan_stratum."""
    concepts = tuple(f"S{i:03d}" for i in range(1, 46))
    stems = (
        ("p", "a", "t", "a"),
        ("k", "o", "n", "u"),
        ("m", "a", "l", "i"),
        ("s", "e", "r", "o"),
        ("t", "u", "m", "a"),
        ("b", "a", "n", "a"),
        ("ʔ", "o", "l", "a"),
        ("g", "e", "r", "i"),
        ("h", "a", "m", "u"),
    )
    # 3 external-substrate loans sharing non-inherited exotic segment 'ɬ'
    exotic_seg_loans = {
        "S035": ("ɬ", "o", "r", "a", "m", "u"),
        "S036": ("ɬ", "e", "p", "u", "n", "a"),
        "S037": ("ɬ", "i", "k", "o", "r", "e"),
    }
    # 3 external-substrate loans sharing alien initial cluster 't l-' (family is strictly CVCV!)
    exotic_cluster_loans = {
        "S038": ("t", "l", "o", "k", "u", "n"),
        "S039": ("t", "l", "e", "m", "a", "r"),
        "S040": ("t", "l", "i", "p", "o", "n"),
    }
    # 4 ordinary native-phoneme coinages/compounds (must stay eject_false_cognate!)
    native_coinages = {
        "S041": ("p", "a", "ʔ", "e", "t", "a", "l", "o"),
        "S042": ("n", "o", "m", "a", "l", "k", "a"),
        "S043": ("u", "g", "i", "n"),
        "S044": ("m", "u", "b", "e", "r", "o"),
    }
    root_protos: dict[str, tuple[str, ...]] = {}
    forms: list[InputForm] = []
    for idx, cid in enumerate(concepts):
        stem = stems[idx % len(stems)]
        root_protos[cid] = stem
        if cid in exotic_seg_loans:
            l02_segs = exotic_seg_loans[cid]
        elif cid in exotic_cluster_loans:
            l02_segs = exotic_cluster_loans[cid]
        elif cid in native_coinages:
            l02_segs = native_coinages[cid]
        else:
            l02_segs = stem
        forms.append(InputForm(form_id=f"L01:{cid}:1", taxon_id="L01", concept_id=cid, segments=stem))
        forms.append(InputForm(form_id=f"L02:{cid}:1", taxon_id="L02", concept_id=cid, segments=l02_segs))
        forms.append(InputForm(form_id=f"L03:{cid}:1", taxon_id="L03", concept_id=cid, segments=stem))

    wl = WordlistInput(
        dataset_id="external_substrate_stratum_test",
        taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03")),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    for scid in (*exotic_seg_loans, *exotic_cluster_loans, *native_coinages):
        fid = f"L02:{scid}:1"
        cg = next((c for c in ws.current_snapshot.cognate_clusters.values() if fid in c.form_ids), None)
        if cg is not None and len(cg.form_ids) > 1:
            edit_cognate_clusters(
                ws,
                rationale=f"Isolate {fid} as singleton outlier.",
                concept_id=scid,
                action="split_form",
                form_ids=(fid,),
            )

    ws.commit_mutation(
        "install_root_protos",
        "Install Root proto-lexicon for substrate stratum scan.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": NodeProtoLexiconState(
                    node_id="Root",
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept=root_protos,
                    reconstructed_concept_count=len(root_protos),
                    total_target_concepts=len(concepts),
                    unaccounted_column_rate=0.0,
                    status="draft",
                )
            }
        },
    )

    scan = inspect_cognate_candidates(ws, include_cross_concept_shifts=False, limit=30)
    by_fid = {o.form_id: o for o in scan.cluster_outliers}

    # All 6 external-substrate stratum loans surface as check_loan_stratum!
    for cid in (*exotic_seg_loans, *exotic_cluster_loans):
        fid = f"L02:{cid}:1"
        assert fid in by_fid, f"Missing external-substrate candidate {fid}"
        assert by_fid[fid].recommended_action == "check_loan_stratum", (
            f"Expected check_loan_stratum for {fid}, got {by_fid[fid]}"
        )

    # All 4 native-phoneme coinages remain strictly eject_false_cognate and rank AFTER loans!
    loan_positions = [
        i for i, o in enumerate(scan.cluster_outliers) if o.recommended_action == "check_loan_stratum"
    ]
    coinage_positions = [
        i for i, o in enumerate(scan.cluster_outliers) if o.form_id in {f"L02:{c}:1" for c in native_coinages}
    ]
    assert loan_positions and coinage_positions
    assert max(loan_positions) < min(coinage_positions)
    for cid in native_coinages:
        fid = f"L02:{cid}:1"
        assert fid in by_fid
        assert by_fid[fid].recommended_action == "eject_false_cognate"


def test_inspect_cognate_candidates_witness_relative_stub_filter_preserves_monosegmental_roots() -> None:
    """Genuine monosegmental roots (*o, *i) are preserved while 1-seg truncation stubs ('l',) are dropped."""
    concepts = tuple(f"M{i:02d}" for i in range(1, 15))
    regular_stems = (
        ("p", "a", "t", "a"),
        ("k", "o", "n", "u"),
        ("m", "a", "l", "i"),
        ("s", "e", "r", "o"),
        ("t", "u", "m", "a"),
    )
    root_protos: dict[str, tuple[str, ...]] = {}
    forms: list[InputForm] = []

    for idx, cid in enumerate(concepts):
        if cid == "M11":
            # Genuine monosegmental root *o (median witness len = 1.0 < 2.5):
            # L01='o', L02='o', L03 borrowed multi-segment 'k a t a' -> MUST NOT drop *o!
            root_protos[cid] = ("o",)
            tri = (("o",), ("o",), ("k", "a", "t", "a"))
        elif cid == "M12":
            # Genuine monosegmental root *i (median witness len = 1.0 < 2.5) shifting semantically
            # to M13 in L03!
            root_protos[cid] = ("i",)
            tri = (("i",), ("i",), ("n", "u", "r", "a"))
        elif cid == "M13":
            # Target concept where L03 carries the shifted monosegmental reflex 'i'!
            root_protos[cid] = ("b", "e", "l", "o")
            tri = (("b", "e", "l", "o"), ("b", "e", "l", "o"), ("i",))
        elif cid == "M14":
            # Degenerate 1-segment truncation stub ('l',) on multi-segment witnesses (median len = 6.0 >= 2.5)!
            root_protos[cid] = ("l",)
            tri = (("l", "a", "h", "u", "j", "i"), ("l", "a", "h", "u", "j", "e"), ("l", "a", "h", "u", "j"))
        else:
            stem = regular_stems[idx % len(regular_stems)]
            root_protos[cid] = stem
            tri = (stem, stem, stem)
        for tid, segs in zip(("L01", "L02", "L03"), tri, strict=True):
            forms.append(InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=segs))

    wl = WordlistInput(
        dataset_id="witness_relative_stub_filter_test",
        taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03")),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    # Keep M11 L03='kata' and M13 L03='i' isolated as singletons, M12 L01+L02 merged as dominant cluster.
    edit_cognate_clusters(
        ws,
        rationale="Ensure M12 L01 and L02 form a dominant monosegmental cognate cluster.",
        concept_id="M12",
        action="merge_forms",
        form_ids=("L01:M12:1", "L02:M12:1"),
    )
    for scid in ("M11", "M13"):
        fid = f"L03:{scid}:1"
        cg = next((c for c in ws.current_snapshot.cognate_clusters.values() if fid in c.form_ids), None)
        if cg is not None and len(cg.form_ids) > 1:
            edit_cognate_clusters(
                ws,
                rationale=f"Isolate {fid} in a singleton cluster.",
                concept_id=scid,
                action="split_form",
                form_ids=(fid,),
            )

    ws.commit_mutation(
        "install_protos_mono",
        "Install Root protos with genuine monosegmental roots (*o, *i) and 1-seg stub ('l',).",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": NodeProtoLexiconState(
                    node_id="Root",
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept=root_protos,
                    reconstructed_concept_count=len(root_protos),
                    total_target_concepts=len(concepts),
                    unaccounted_column_rate=0.0,
                    status="draft",
                )
            }
        },
    )

    scan = inspect_cognate_candidates(ws, include_cross_concept_shifts=True, limit=30)
    out_by_fid = {o.form_id: o for o in scan.cluster_outliers}

    # 1. Genuine monosegmental root *o was NOT dropped: L03's 'kata' is flagged against pred ('o',)!
    assert "L03:M11:1" in out_by_fid
    assert out_by_fid["L03:M11:1"].forward_predicted_segments == ("o",)

    # 2. Genuine monosegmental root *i was NOT dropped from cross-concept semantic shift detection!
    assert any(
        sc.source_concept_id == "M12"
        and sc.target_concept_id == "M13"
        and sc.candidate_form_id == "L03:M13:1"
        and sc.source_proto_or_stem == ("i",)
        for sc in scan.cross_concept_shift_candidates
    ), f"Expected monosegmental *i shift M12->M13, got {scan.cross_concept_shift_candidates}"

    # 3. Degenerate 1-segment truncation stub ('l',) on M14 (median witness len=6.0) IS suppressed!
    assert "L01:M14:1" not in out_by_fid
    assert "L02:M14:1" not in out_by_fid
    assert "L03:M14:1" not in out_by_fid
    assert all(sc.source_concept_id != "M14" for sc in scan.cross_concept_shift_candidates)
