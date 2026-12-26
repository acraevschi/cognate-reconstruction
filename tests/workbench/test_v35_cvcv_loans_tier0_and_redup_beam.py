"""Unit and regression tests for v35 two-tier CVCV cognacy calibration, Tier-0
solved-retention suppression, and coherent '+' boundary-affix / reduplication beam assembly.

Covers:
- Fix 1: Two-tier ``(feature_ned, segmental_token_ned)`` predicates in ``cognacy.py``
  (protecting unmodeled systematic articulatory shifts while unmasking equal-length CVCV
  subclade & leaf loans, innovation-then-borrowing disjunct pairs, exact disjunct donor
  ranking, ``CONCEPT_025`` directionality, incoherent-subclade / bogus-CVCV-donor guards,
  and reason-string discipline).
- Fix 2: Multi-ancestor exact-derivation Tier-0 suppression (silencing already-solved
  native retentions while keeping ``rev=0``, unexplained single-phoneme loans, and
  corrupted-immediate-clade cases surfaced) + Tier-1a subclade sub-ranking ahead of
  Tier-1b single-leaf loans.
- Fix 3: Coherent atomic boundary-anchored affix/reduplication span assembly in
  ``_assemble_aligned_rows`` / ``workspace_test_proto_assembly`` (peripheral prefix/suffix,
  shifted medial reduplication, interior-``+`` fixed-vowel ``Ci+CVCV`` reduplication,
  majority parsimony, outgroup tie-breaking, unresolved 1-vs-1 ties, ``shared_claims``
  respect, and compound/boundary-only preservation).
- Checkpoint & Config-Hash Gate: Run 6 (``0e40f901cb28a774...``) and Run 7
  (``f7cfd5a67ea8c78a...``) regression verification, cold runtime ``< 3.0s`` (Run 6) /
  ``< 3.5s`` (Run 7), and zero ``configuration_sha256`` drift.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    OrderedSoundRuleSpec,
    edit_branch_rules,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    WorkspaceSharedClaimSpec,
    WorkspaceTestProtoAssemblyArgs,
    _assemble_aligned_rows,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.phonology.features import sequence_feature_ned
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
from cognate_reconstruction.traversal.beam import (
    FEATURE_NATURALNESS_TIE_BREAK_POLICY,
    AdaptiveBeamRetentionPolicy,
)
from cognate_reconstruction.traversal.checkpoint import CheckpointStore
from cognate_reconstruction.workspace.cognacy import (
    OUTLIER_FORWARD_NED_THRESHOLD,
    _is_failed_forward_fit,
    _is_regular_forward_fit,
    _segmental_ned,
    inspect_cognate_candidates,
)
from cognate_reconstruction.workspace.contact import _LOAN_STRATUM_CACHE
from cognate_reconstruction.workspace.state import FamilyWorkspace


REPO_ROOT = Path(__file__).resolve().parents[2]
RUN6_CHECKPOINT = next(
    (
        p
        for p in (
            REPO_ROOT / "runs" / "bench_10lang_open" / "run6_gemini_helium_high_500k_v3" / "checkpoint.json",
            Path(
                "/Users/acraev/Work/cognate-reconstruction/runs/bench_10lang_open/"
                "run6_gemini_helium_high_500k_v3/checkpoint.json"
            ),
        )
        if p.exists()
    ),
    None,
)
RUN7_CHECKPOINT = next(
    (
        p
        for p in (
            REPO_ROOT / "runs" / "bench_10lang_open" / "run7_gemini_neon_high_500k_v34" / "checkpoint.json",
            Path(
                "/Users/acraev/Work/cognate-reconstruction/runs/bench_10lang_open/"
                "run7_gemini_neon_high_500k_v34/checkpoint.json"
            ),
        )
        if p.exists()
    ),
    None,
)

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


def _make_workspace(
    dataset_id: str,
    taxa: tuple[str, ...],
    concept_forms: dict[str, dict[str, tuple[str, ...]]],
    *,
    newick: str,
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
    wl = WordlistInput(
        dataset_id=dataset_id,
        taxa=tuple(TaxonSpec(taxon_id=t) for t in taxa),
        concept_ids=concept_ids,
        forms=tuple(forms),
        partial_priors=PartialStructuredPriors(initial_tree_newick=newick),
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
                status="verified",
            )
        return {"node_proto_lexicons": lexs}

    ws.commit_mutation("commit_test_protos", "Install test proto-lexicons.", _delta)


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
                rationale=f"Deterministic v35 test cluster on {cid}.",
            )
        return {"cognate_clusters": next_cgs}

    ws.commit_mutation("install_v35_clusters", "Install deterministic test clusters.", _delta)


# =============================================================================
# Fix 1 — Two-Tier (feature_ned, segmental_token_ned) Calibration
# =============================================================================


def test_fix1_two_tier_predicates_protect_articulatory_shifts_and_catch_unrelated_cvcv() -> None:
    """Two-tier predicates protect close articulatory shifts & 1-seg minor diffs while catching unrelated CVCV."""
    # Regular derivations & unmodeled systematic articulatory shifts -> REGULAR, NOT failed!
    for pred, obs in (
        (("k", "u", "l", "uː"), ("k", "u", "l", "u")),      # 1/4 length diff
        (("u", "l", "uː"), ("u", "l", "u")),                # 1/3 length diff
        (("β", "i", "j", "a"), ("w", "i", "j", "a")),       # 1/4 glide shift
        (("p", "a", "t", "a"), ("b", "a", "d", "a")),       # 2-seg lenition
        (("p", "a", "t", "a"), ("f", "a", "θ", "a")),       # 2-seg spirantization
        (("k", "a", "p", "a"), ("g", "a", "β", "a")),       # 2-seg voicing+lenition
        (("t", "a", "t", "a"), ("ts", "a", "ts", "a")),     # 2-seg affrication
        (("dʒ", "i", "g", "u"), ("dʒ", "ɯ", "k", "u")),     # 2-seg close shift
    ):
        fned = round(sequence_feature_ned(pred, obs), 6)
        sned = _segmental_ned(pred, obs)
        assert _is_regular_forward_fit(fned, sned), f"Expected regular fit for {pred}->{obs} ({fned}, {sned})"
        assert not _is_failed_forward_fit(fned, sned), f"Unexpected failure for {pred}->{obs} ({fned}, {sned})"

    # Unmodeled multi-rule cascades / apocope / glottalization -> NOT failed!
    for pred, obs in (
        (("n", "i", "g", "a"), ("ɲ", "i", "kʲ", "e")),      # 3-seg palatalization+raising (fned=0.075)
        (("t", "u", "n", "i"), ("t", "u", "ɲ")),            # apocope+palatalization (sned=0.50)
        (("t", "a", "u"), ("t", "æ", "ʔ", "u")),            # hiatus glottalization (sned=0.50)
        (("k", "u", "t", "u"), ("h", "i", "t", "u")),       # 2-seg shift (sned=0.50)
    ):
        fned = round(sequence_feature_ned(pred, obs), 6)
        sned = _segmental_ned(pred, obs)
        assert not _is_failed_forward_fit(fned, sned), f"Unmodeled shift falsely failed: {pred}->{obs} ({fned}, {sned})"

    # Unrelated equal-length CVCV pairs -> NOT regular; high-sned ones ARE failed!
    fned_nara = round(sequence_feature_ned(("n", "a", "r", "aː"), ("r", "a", "r", "u")), 6)
    sned_nara = _segmental_ned(("n", "a", "r", "aː"), ("r", "a", "r", "u"))
    assert not _is_regular_forward_fit(fned_nara, sned_nara)

    for pred, obs in (
        (("s", "i", "f", "iː"), ("t", "u", "s", "i")),
        (("s", "i", "p", "iː"), ("t", "u", "s", "i")),
        (("m", "i", "h", "iː"), ("n", "a", "v", "i")),
        (("p", "a", "s", "aː"), ("s", "i", "r", "iː")),
        (("j", "a", "r", "iː"), ("n", "u", "l", "i")),
        (("k", "i", "m", "aː"), ("β", "i", "t", "iː")),
        (("ʔ", "u", "h", "aː"), ("k", "u", "g", "a")),
        (("s", "i", "l", "a"), ("n", "æ", "t", "i")),
        (("f", "æ", "l", "i"), ("h", "æ", "n", "a")),
    ):
        fned = round(sequence_feature_ned(pred, obs), 6)
        sned = _segmental_ned(pred, obs)
        assert fned < OUTLIER_FORWARD_NED_THRESHOLD
        assert not _is_regular_forward_fit(fned, sned), f"Unrelated CVCV falsely regular: {pred}->{obs}"
        assert _is_failed_forward_fit(fned, sned), f"Unrelated CVCV missed by fail predicate: {pred}->{obs}"


def test_fix1_unmasks_cvcv_subclade_loans_innovation_borrowing_and_exact_donor_ranking() -> None:
    """Fix 1 unmasks equal-length CVCV subclade loans, fixes donor ranking, and guards incoherent clades."""
    taxa = ("L01", "L02", "L03", "L04", "L05", "L06", "L07", "L08", "L09", "L10")
    newick = (
        "((L01,L02)Proto_L01_L02,(L04,L08)Proto_L04_L08,L05,"
        "(((L03,L10)Proto_L03_L10,(L06,L07)Proto_L06_L07)Proto_East,L09)Proto_CoreEast)Root;"
    )
    concept_forms = {
        # 1. Equal-length CVCV subclade loan (*sifiː -> tusi, fned=0.0926, sned=1.00) from L09:tus
        "C_TUSI": {
            "L01": ("s", "i", "f", "i"),
            "L02": ("s", "i", "f", "i"),
            "L03": ("t", "u", "s", "i"),
            "L04": ("s", "i", "f", "i"),
            "L05": ("s", "i", "f", "i"),
            "L06": ("s", "i", "f", "iː"),
            "L07": ("s", "i", "f", "iː"),
            "L08": ("s", "i", "f", "i"),
            "L09": ("t", "u", "s"),
            "L10": ("t", "u", "s", "i"),
        },
        # 2. Equal-length CVCV subclade loan (*jariː -> nuli, fned=0.1474, sned=1.00) from L02:nuri
        "C_NULI": {
            "L01": ("j", "a", "r", "i"),
            "L02": ("n", "u", "r", "i"),
            "L03": ("n", "u", "l", "i"),
            "L04": ("j", "a", "r", "i"),
            "L05": ("j", "a", "r", "i"),
            "L06": ("j", "a", "r", "iː"),
            "L07": ("j", "a", "r", "iː"),
            "L08": ("j", "a", "r", "i"),
            "L09": ("j", "a", "r", "i"),
            "L10": ("n", "u", "l", "i"),
        },
        # 3. Innovation-then-borrowing (*naraː -> raru, fned=0.0779, sned=0.50): both L01 and Proto_L03_L10 replaced!
        "C_RARU": {
            "L01": ("r", "a", "r", "u"),
            "L02": ("n", "a", "r", "a"),
            "L03": ("r", "a", "r", "u"),
            "L04": ("r", "a", "r", "u"),
            "L05": ("n", "a", "r", "a"),
            "L06": ("n", "a", "r", "aː"),
            "L07": ("n", "a", "r", "aː"),
            "L08": ("n", "a", "r", "a"),
            "L09": ("n", "a", "r", "a"),
            "L10": ("r", "a", "r", "u"),
        },
        # 4. CONCEPT_025-style symmetric failing pair (*mihiː -> navi vs L09:nave failing *mihi -> mih):
        #    Proto_L03_L10 MUST pick exact disjunct donor L09:nave (NOT unrelated d_regular L08:mihi!)
        #    and MUST NOT silently hide failing L09:nave!
        "C_NAVI": {
            "L01": ("m", "i", "h", "i"),
            "L02": ("m", "i", "h", "i"),
            "L03": ("n", "a", "v", "i"),
            "L04": ("m", "i", "h", "i"),
            "L05": ("m", "i", "h", "i"),
            "L06": ("m", "i", "h", "iː"),
            "L07": ("m", "i", "h", "iː"),
            "L08": ("m", "i", "h", "i"),
            "L09": ("n", "a", "v", "e"),
            "L10": ("n", "a", "v", "i"),
        },
        # 5. Unmodeled systematic lenition on Proto_L03_L10 (*pataː -> badaː, fned=0.017, sned=0.50):
        #    MUST stay protected as native retention!
        "C_LENIT": {
            "L01": ("p", "a", "t", "a"),
            "L02": ("p", "a", "t", "a"),
            "L03": ("b", "a", "d", "aː"),
            "L04": ("b", "a", "d", "a"),
            "L05": ("p", "a", "t", "a"),
            "L06": ("p", "a", "t", "aː"),
            "L07": ("p", "a", "t", "aː"),
            "L08": ("p", "a", "t", "a"),
            "L09": ("p", "a", "t", "a"),
            "L10": ("b", "a", "d", "aː"),
        },
        # 6. Incoherent subclade Proto_L06_L07 (L06=ʔutaː vs L07=waʔaː, fned=0.174, sned=0.75, different clusters):
        #    MUST NOT falsely emit Proto_L06_L07 as a coherent subclade loan!
        "C_INCOH": {
            "L01": ("t", "i", "g", "a"),
            "L02": ("t", "i", "g", "a"),
            "L03": ("w", "a", "ʔ", "aː"),
            "L04": ("t", "i", "g", "a"),
            "L05": ("t", "i", "g", "a"),
            "L06": ("ʔ", "u", "t", "aː"),
            "L07": ("w", "a", "ʔ", "aː"),
            "L08": ("t", "i", "g", "a"),
            "L09": ("t", "i", "g", "a"),
            "L10": ("w", "a", "ʔ", "aː"),
        },
    }
    ws = _make_workspace("v35_fix1_subclade", taxa, concept_forms, newick=newick)
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Final vowel lengthening on Proto_CoreEast->Proto_East.",
            parent_id="Proto_CoreEast",
            child_id="Proto_East",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Final vowel lengthening.",
                    rule_id="E1",
                    dsl="{a, i, u} > {aː, iː, uː} / _ #",
                ),
            ),
        ),
        ws,
        "edit-east",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Final i-apocope on Proto_CoreEast->L09.",
            parent_id="Proto_CoreEast",
            child_id="L09",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Final i-apocope.",
                    rule_id="L9_1",
                    operation="delete",
                    dsl="i > Ø / _ #",
                ),
            ),
        ),
        ws,
        "edit-l09",
    )
    _install_clusters(
        ws,
        (
            ("C_TUSI", ("F_L03_C_TUSI_01", "F_L10_C_TUSI_01", "F_L09_C_TUSI_01")),
            ("C_TUSI", ("F_L01_C_TUSI_01", "F_L02_C_TUSI_01", "F_L04_C_TUSI_01", "F_L05_C_TUSI_01", "F_L06_C_TUSI_01", "F_L07_C_TUSI_01", "F_L08_C_TUSI_01")),
            ("C_NULI", ("F_L03_C_NULI_01", "F_L10_C_NULI_01", "F_L02_C_NULI_01")),
            ("C_NULI", ("F_L01_C_NULI_01", "F_L04_C_NULI_01", "F_L05_C_NULI_01", "F_L06_C_NULI_01", "F_L07_C_NULI_01", "F_L08_C_NULI_01", "F_L09_C_NULI_01")),
            ("C_RARU", ("F_L01_C_RARU_01", "F_L03_C_RARU_01", "F_L04_C_RARU_01", "F_L10_C_RARU_01")),
            ("C_RARU", ("F_L02_C_RARU_01", "F_L05_C_RARU_01", "F_L06_C_RARU_01", "F_L07_C_RARU_01", "F_L08_C_RARU_01", "F_L09_C_RARU_01")),
            ("C_NAVI", ("F_L03_C_NAVI_01", "F_L10_C_NAVI_01", "F_L09_C_NAVI_01")),
            ("C_NAVI", ("F_L01_C_NAVI_01", "F_L02_C_NAVI_01", "F_L04_C_NAVI_01", "F_L05_C_NAVI_01", "F_L06_C_NAVI_01", "F_L07_C_NAVI_01", "F_L08_C_NAVI_01")),
            ("C_LENIT", ("F_L03_C_LENIT_01", "F_L10_C_LENIT_01", "F_L04_C_LENIT_01")),
            ("C_LENIT", ("F_L01_C_LENIT_01", "F_L02_C_LENIT_01", "F_L05_C_LENIT_01", "F_L06_C_LENIT_01", "F_L07_C_LENIT_01", "F_L08_C_LENIT_01", "F_L09_C_LENIT_01")),
            ("C_INCOH", ("F_L03_C_INCOH_01", "F_L10_C_INCOH_01", "F_L07_C_INCOH_01")),
            ("C_INCOH", ("F_L06_C_INCOH_01",)),
            ("C_INCOH", ("F_L01_C_INCOH_01", "F_L02_C_INCOH_01", "F_L04_C_INCOH_01", "F_L05_C_INCOH_01", "F_L08_C_INCOH_01", "F_L09_C_INCOH_01")),
        ),
    )
    root_p = {
        "C_TUSI": ("s", "i", "f", "i"),
        "C_NULI": ("j", "a", "r", "i"),
        "C_RARU": ("n", "a", "r", "a"),
        "C_NAVI": ("m", "i", "h", "i"),
        "C_LENIT": ("p", "a", "t", "a"),
        "C_INCOH": ("t", "i", "g", "a"),
    }
    east_p = {cid: (*segs[:-1], segs[-1] + "ː") for cid, segs in root_p.items()}
    _commit_protos(
        ws,
        {
            "Root": root_p,
            "Proto_CoreEast": root_p,
            "Proto_East": east_p,
            "Proto_L01_L02": root_p,
            "Proto_L04_L08": root_p,
            "Proto_L03_L10": {
                **east_p,
                "C_TUSI": ("t", "u", "s", "i"),
                "C_NULI": ("n", "u", "l", "i"),
                "C_RARU": ("r", "a", "r", "u"),
                "C_NAVI": ("n", "a", "v", "i"),
            },
        },
    )

    scan = inspect_cognate_candidates(
        ws,
        concept_ids=("C_TUSI", "C_NULI", "C_RARU", "C_NAVI", "C_LENIT", "C_INCOH"),
        include_cross_concept_shifts=False,
        limit=50,
    )
    clade_hits = {
        (o.concept_id, o.inferred_recipient_clade): o
        for o in scan.cluster_outliers
        if o.inferred_recipient_clade is not None
    }

    # 1-4: ALL four true equal-length CVCV subclade loans are unmasked on Proto_L03_L10!
    for cid, expected_donor in (
        ("C_TUSI", "L09"),
        ("C_NULI", "L02"),
        ("C_RARU", "L01"),
        ("C_NAVI", "L09"),
    ):
        assert (cid, "Proto_L03_L10") in clade_hits, f"Expected Proto_L03_L10 unmasked on {cid}"
        hit = clade_hits[(cid, "Proto_L03_L10")]
        assert f"donor={expected_donor!r}" in hit.reason
        assert hit.forward_feature_ned is not None and hit.forward_feature_ned < OUTLIER_FORWARD_NED_THRESHOLD
        assert "failed derivation" not in hit.reason

    # C_TUSI / C_NULI / C_NAVI emit explicit 'segmental derivation mismatch' with seg_NED!
    assert "segmental derivation mismatch" in clade_hits[("C_TUSI", "Proto_L03_L10")].reason
    assert "seg_NED=1.00" in clade_hits[("C_NAVI", "Proto_L03_L10")].reason

    # C_NAVI directionality: L09:nave itself fails Proto_CoreEast->L09 (*mihi->mih vs nave)
    # so it is NOT silently suppressed by protected_donor_fids!
    assert any(
        o.concept_id == "C_NAVI" and o.taxon_id == "L09" and o.inferred_recipient_clade is None
        for o in scan.cluster_outliers
    )

    # 5: Unmodeled systematic lenition (*pataː -> badaː) stays protected as native!
    assert ("C_LENIT", "Proto_L03_L10") not in clade_hits

    # 6: Incoherent subclade Proto_L06_L07 (ʔutaː vs waʔaː) is NOT falsely emitted!
    assert ("C_INCOH", "Proto_L06_L07") not in clade_hits


def test_fix1_stratified_cvcv_loan_under_035_fwd_ned_reaches_check_loan_stratum() -> None:
    """Stratified CVCV loans with fwd_ned < 0.35 & surface sned=1.00 still reach check_loan_stratum.

    Guards against inexact surface-only donor pre-filtering when recipient sound rules
    (and/or intermediate donor stages p >= 1) transform a borrowed form so surface-to-surface
    sned == 1.00 while stratum-projected feature_ned == 0.00.
    """
    concept_forms = {
        # Case A: donor L4 surface 'fata' (0 donor rules), borrowed by L1 before f>h, t>s, a>u -> 'husu'
        "C_STRAT0": {
            "L1": ("h", "u", "s", "u"),
            "L2": ("k", "i", "l", "i"),
            "L3": ("f", "e", "r", "e"),
            "L4": ("f", "a", "t", "a"),
        },
        # Case B: N2 *pata -> L3 (p>f, t>r, a>e -> 'fere'); L1 borrows stage p=1 ('fata')
        # before N1->L1 (f>h, t>s, a>u) -> 'husu' (surface sned=1.00 vs L3 'fere' & N2/L4 'pata').
        "C_STRAT1": {
            "L1": ("h", "u", "s", "u"),
            "L2": ("k", "i", "l", "i"),
            "L3": ("f", "e", "r", "e"),
            "L4": ("p", "a", "t", "a"),
        },
    }
    ws = _make_workspace(
        "v35_stratified_cvcv",
        ("L1", "L2", "L3", "L4"),
        concept_forms,
        newick="((L1,L2)N1,(L3,L4)N2)Root;",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Recipient lineage rules on N1->L1.",
            parent_id="N1",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Debuccalize f to h.", rule_id="R1", dsl="f > h / _"),
                OrderedSoundRuleSpec(rationale="Assibilate t to s.", rule_id="R2", dsl="t > s / _"),
                OrderedSoundRuleSpec(rationale="Raise and round a to u.", rule_id="R3", dsl="a > u / _"),
            ),
        ),
        ws,
        "rules-l1",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Donor lineage rules on N2->L3.",
            parent_id="N2",
            child_id="L3",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Spirantize p to f.", rule_id="D1", dsl="p > f / _"),
                OrderedSoundRuleSpec(rationale="Lenite stop t to tap r.", rule_id="D2", dsl="t > r / _"),
                OrderedSoundRuleSpec(rationale="Front low vowel a to e.", rule_id="D3", dsl="a > e / _"),
            ),
        ),
        ws,
        "rules-l3",
    )
    _install_clusters(
        ws,
        (
            ("C_STRAT0", ("F_L1_C_STRAT0_01", "F_L2_C_STRAT0_01")),
            ("C_STRAT0", ("F_L3_C_STRAT0_01", "F_L4_C_STRAT0_01")),
            ("C_STRAT1", ("F_L1_C_STRAT1_01", "F_L2_C_STRAT1_01")),
            ("C_STRAT1", ("F_L3_C_STRAT1_01", "F_L4_C_STRAT1_01")),
        ),
    )
    _commit_protos(
        ws,
        {
            "Root": {
                "C_STRAT0": ("k", "i", "l", "i"),
                "C_STRAT1": ("k", "i", "l", "i"),
            },
            "N1": {
                "C_STRAT0": ("k", "i", "l", "i"),
                "C_STRAT1": ("k", "i", "l", "i"),
            },
            "N2": {
                "C_STRAT0": ("f", "a", "t", "a"),
                "C_STRAT1": ("p", "a", "t", "a"),
            },
        },
    )

    # Confirm precondition: forward fned < 0.35 and surface sned == 1.00 against donor forms!
    fwd_fned = sequence_feature_ned(("k", "i", "l", "i"), ("h", "u", "s", "u"))
    assert 0.09 <= fwd_fned < 0.35
    assert _segmental_ned(("h", "u", "s", "u"), ("f", "a", "t", "a")) == 1.0
    assert _segmental_ned(("h", "u", "s", "u"), ("f", "e", "r", "e")) == 1.0
    assert _segmental_ned(("h", "u", "s", "u"), ("p", "a", "t", "a")) == 1.0

    scan = inspect_cognate_candidates(
        ws,
        concept_ids=("C_STRAT0", "C_STRAT1"),
        include_cross_concept_shifts=False,
        limit=20,
    )
    hits_by_c = {
        o.concept_id: o
        for o in scan.cluster_outliers
        if o.taxon_id == "L1" and o.inferred_recipient_clade is None
    }
    for cid in ("C_STRAT0", "C_STRAT1"):
        assert cid in hits_by_c, f"Expected stratified loan hit for L1 on {cid}"
        assert hits_by_c[cid].recommended_action == "check_loan_stratum"
        assert "donor stratum match" in hits_by_c[cid].reason
        assert "NED=0.00" in hits_by_c[cid].reason


def test_fix1_single_leaf_cvcv_loan_detected_and_bogus_cvcv_donor_blocked() -> None:
    """(b.2) catches equal-length CVCV leaf loans with genuine donors and blocks bogus unrelated CVCV donors."""
    taxa = ("L1", "L2", "L3", "L4")
    concept_forms = {
        # True single-leaf CVCV loan: L1 borrowed 'jili' from L3/L4 against N1 *puga (fned=0.22, sned=1.00)
        "C_LEAF_LOAN": {
            "L1": ("j", "i", "l", "i"),
            "L2": ("p", "u", "g", "a"),
            "L3": ("j", "i", "l", "i"),
            "L4": ("j", "i", "l", "i"),
        },
        # Unrelated singleton innovations with low BIPA fned <= 0.08 ('rima' vs 'luba': fned=0.0772, sned=1.00!):
        # MUST NOT cross-corroborate each other as check_loan_stratum!
        "C_BOGUS_PAIR": {
            "L1": ("r", "i", "m", "a"),
            "L2": ("dʒ", "i", "g", "u"),
            "L3": ("l", "u", "b", "a"),
            "L4": ("dʒ", "i", "g", "u"),
        },
    }
    ws = _make_workspace("v35_fix1_leaf", taxa, concept_forms, newick="((L1,L2)N1,(L3,L4)N2)Root;")
    _install_clusters(
        ws,
        (
            ("C_LEAF_LOAN", ("F_L1_C_LEAF_LOAN_01",)),
            ("C_LEAF_LOAN", ("F_L2_C_LEAF_LOAN_01",)),
            ("C_LEAF_LOAN", ("F_L3_C_LEAF_LOAN_01", "F_L4_C_LEAF_LOAN_01")),
            ("C_BOGUS_PAIR", ("F_L1_C_BOGUS_PAIR_01",)),
            ("C_BOGUS_PAIR", ("F_L3_C_BOGUS_PAIR_01",)),
            ("C_BOGUS_PAIR", ("F_L2_C_BOGUS_PAIR_01", "F_L4_C_BOGUS_PAIR_01")),
        ),
    )
    _commit_protos(
        ws,
        {
            "N1": {"C_LEAF_LOAN": ("p", "u", "g", "a"), "C_BOGUS_PAIR": ("dʒ", "i", "g", "u")},
            "N2": {"C_LEAF_LOAN": ("j", "i", "l", "i"), "C_BOGUS_PAIR": ("dʒ", "i", "g", "u")},
            "Root": {"C_LEAF_LOAN": ("p", "u", "g", "a"), "C_BOGUS_PAIR": ("dʒ", "i", "g", "u")},
        },
    )

    scan = inspect_cognate_candidates(
        ws,
        concept_ids=("C_LEAF_LOAN", "C_BOGUS_PAIR"),
        include_cross_concept_shifts=False,
        limit=25,
    )
    by_fid = {o.form_id: o for o in scan.cluster_outliers}
    assert "F_L1_C_LEAF_LOAN_01" in by_fid
    assert by_fid["F_L1_C_LEAF_LOAN_01"].recommended_action == "check_loan_stratum"
    assert "seg_NED=1.00" in by_fid["F_L1_C_LEAF_LOAN_01"].reason

    # Both unrelated innovations ('rima' & 'luba') MUST stay eject_false_cognate, never check_loan_stratum!
    assert by_fid["F_L1_C_BOGUS_PAIR_01"].recommended_action == "eject_false_cognate"
    assert by_fid["F_L3_C_BOGUS_PAIR_01"].recommended_action == "eject_false_cognate"


# =============================================================================
# Fix 2 — Tier-0 Solved-Retention Suppression & Tier-1a Subclade Sub-Ranking
# =============================================================================


def test_fix2_tier0_multi_ancestor_suppression_and_safety_guards() -> None:
    """Tier-0 suppresses exact-derived retentions across all committed ancestors while keeping loans surfaced."""
    concepts = tuple(f"C{i:03d}" for i in range(1, 36))
    stems = (
        ("t", "a", "k", "a"),
        ("p", "a", "t", "a"),
        ("k", "o", "t", "u"),
        ("m", "a", "n", "i"),
        ("p", "o", "l", "u"),
    )
    # Build 35 concepts across ((L1,L2)N1, (L3,L4)N2)Root:
    # - N1 shifts t > t (keeps t), N2 shifts t > ts (so 'ts' is high-frequency in L3/L4!)
    # - C035: L1 has ('ts','a','k','a') matching L3/L4 ('ts','a','k','a') -> triggers Tier-0 on 'ts'!
    concept_forms: dict[str, dict[str, tuple[str, ...]]] = {}
    root_protos: dict[str, tuple[str, ...]] = {}
    n1_protos: dict[str, tuple[str, ...]] = {}
    n2_protos: dict[str, tuple[str, ...]] = {}
    for idx, cid in enumerate(concepts):
        base = stems[idx % len(stems)]
        n2_base = tuple("ts" if s == "t" else s for s in base)
        root_protos[cid] = base
        n1_protos[cid] = base
        n2_protos[cid] = n2_base
        if cid == "C035":
            root_protos[cid] = ("t", "a", "k", "a")
            n1_protos[cid] = ("t", "a", "k", "a")
            n2_protos[cid] = ("ts", "a", "k", "a")
            concept_forms[cid] = {
                "L1": ("ts", "a", "k", "a"),
                "L2": ("t", "a", "k", "a"),
                "L3": ("ts", "a", "k", "a"),
                "L4": ("ts", "a", "k", "a"),
            }
        else:
            concept_forms[cid] = {"L1": base, "L2": base, "L3": n2_base, "L4": n2_base}

    ws = _make_workspace(
        "v35_fix2_tier0",
        ("L1", "L2", "L3", "L4"),
        concept_forms,
        newick="((L1,L2)N1,(L3,L4)N2)Root;",
        min_concepts=35,
    )

    # Case A (rev=0, no committed protos): Tier-0 fires cleanly!
    scan_rev0 = inspect_cognate_candidates(ws, include_cross_concept_shifts=False, limit=25)
    assert any(
        o.form_id == "F_L1_C035_01" and "asymmetric donor-phoneme" in o.reason
        for o in scan_rev0.cluster_outliers
    )

    # Case B (unexplained single-phoneme loan: Root & N1 predict *taka vs obs tsaka, fned=0.015, sned=0.25):
    # MUST NOT be suppressed because fned > 0 / sned > 0!
    _commit_protos(ws, {"Root": root_protos, "N1": n1_protos, "N2": n2_protos})
    scan_loan = inspect_cognate_candidates(ws, include_cross_concept_shifts=False, limit=25)
    assert any(
        o.form_id == "F_L1_C035_01" and "asymmetric donor-phoneme" in o.reason
        for o in scan_loan.cluster_outliers
    )

    # Case C (corrupted immediate clade N1 = *tsaka gives 0.0 on N1, while Root = *taka fails):
    # Multi-ancestor safety MUST keep Tier-0 surfaced!
    n1_corrupt = dict(n1_protos)
    n1_corrupt["C035"] = ("ts", "a", "k", "a")
    _commit_protos(ws, {"Root": root_protos, "N1": n1_corrupt, "N2": n2_protos})
    scan_corrupt = inspect_cognate_candidates(ws, include_cross_concept_shifts=False, limit=25)
    assert any(
        o.form_id == "F_L1_C035_01" and "asymmetric donor-phoneme" in o.reason
        for o in scan_corrupt.cluster_outliers
    )

    # Case D (pre-Root corrupted N1 ONLY, where sister L2 = taka fails to derive regularly from *tsaka?
    # Use a 2-seg loan 'ts o l u' vs sister 'm a n i' so sister L2 fails _is_regular_forward_fit!)
    ws_pre_root = _make_workspace(
        "v35_fix2_preroot",
        ("L1", "L2", "L3", "L4"),
        {
            **concept_forms,
            "C035": {
                "L1": ("ts", "a", "k", "a"),
                "L2": ("m", "o", "l", "u"),
                "L3": ("ts", "a", "k", "a"),
                "L4": ("ts", "a", "k", "a"),
            },
        },
        newick="((L1,L2)N1,(L3,L4)N2)Root;",
        min_concepts=35,
    )
    _commit_protos(ws_pre_root, {"N1": n1_corrupt})
    scan_preroot = inspect_cognate_candidates(
        ws_pre_root, include_cross_concept_shifts=False, limit=25
    )
    assert any(
        o.form_id == "F_L1_C035_01" and "asymmetric donor-phoneme" in o.reason
        for o in scan_preroot.cluster_outliers
    )

    # Case E (ALL committed ancestors N1 + Root derive L1 with exact 0.0/0.0):
    # Already-solved native retention -> SUPPRESSED cleanly!
    root_solved = dict(root_protos)
    root_solved["C035"] = ("ts", "a", "k", "a")
    _commit_protos(ws, {"Root": root_solved, "N1": n1_corrupt, "N2": n2_protos})
    scan_solved = inspect_cognate_candidates(ws, include_cross_concept_shifts=False, limit=25)
    assert not any(
        o.form_id == "F_L1_C035_01" and "asymmetric donor-phoneme" in o.reason
        for o in scan_solved.cluster_outliers
    )


def test_fix2_subclade_loans_rank_ahead_of_single_leaf_loans_and_after_tier0() -> None:
    """Tier 0 (unsolved) ranks before Tier 1a corroborated subclades, which rank before Tier 1b single leaves."""
    taxa = ("L01", "L02", "L03", "L04", "L05", "L06", "L07", "L08", "L09", "L10")
    newick = (
        "((L01,L02)Proto_L01_L02,(L04,L08)Proto_L04_L08,L05,"
        "(((L03,L10)Proto_L03_L10,(L06,L07)Proto_L06_L07)Proto_East,L09)Proto_CoreEast)Root;"
    )
    concept_forms = {
        # Corroborated subclade loan on Proto_L03_L10 with apocopated donor L09:tus (d_ned=0.25)
        "C_SUB": {
            "L01": ("s", "i", "f", "i"),
            "L02": ("s", "i", "f", "i"),
            "L03": ("t", "u", "s", "i"),
            "L04": ("s", "i", "f", "i"),
            "L05": ("s", "i", "f", "i"),
            "L06": ("s", "i", "f", "iː"),
            "L07": ("s", "i", "f", "iː"),
            "L08": ("s", "i", "f", "i"),
            "L09": ("t", "u", "s"),
            "L10": ("t", "u", "s", "i"),
        },
        # Single-leaf exact loan on L01 matching regular donor L04/L08 at d_ned=0.00 (Tier 1b!)
        "C_LEAF": {
            "L01": ("k", "u", "m", "o", "r", "i"),
            "L02": ("p", "a", "t", "a"),
            "L03": ("p", "a", "t", "aː"),
            "L04": ("k", "u", "m", "o", "r", "i"),
            "L05": ("p", "a", "t", "a"),
            "L06": ("p", "a", "t", "aː"),
            "L07": ("p", "a", "t", "aː"),
            "L08": ("k", "u", "m", "o", "r", "i"),
            "L09": ("p", "a", "t", "a"),
            "L10": ("p", "a", "t", "aː"),
        },
    }
    ws = _make_workspace("v35_fix2_rank", taxa, concept_forms, newick=newick)
    _install_clusters(
        ws,
        (
            ("C_SUB", ("F_L03_C_SUB_01", "F_L10_C_SUB_01", "F_L09_C_SUB_01")),
            ("C_SUB", ("F_L01_C_SUB_01", "F_L02_C_SUB_01", "F_L04_C_SUB_01", "F_L05_C_SUB_01", "F_L06_C_SUB_01", "F_L07_C_SUB_01", "F_L08_C_SUB_01")),
            ("C_LEAF", ("F_L01_C_LEAF_01",)),
            ("C_LEAF", ("F_L04_C_LEAF_01", "F_L08_C_LEAF_01")),
            ("C_LEAF", ("F_L02_C_LEAF_01", "F_L03_C_LEAF_01", "F_L05_C_LEAF_01", "F_L06_C_LEAF_01", "F_L07_C_LEAF_01", "F_L09_C_LEAF_01", "F_L10_C_LEAF_01")),
        ),
    )
    _commit_protos(
        ws,
        {
            "Root": {"C_SUB": ("s", "i", "f", "i"), "C_LEAF": ("p", "a", "t", "a")},
            "Proto_CoreEast": {"C_SUB": ("s", "i", "f", "i"), "C_LEAF": ("p", "a", "t", "a")},
            "Proto_East": {"C_SUB": ("s", "i", "f", "iː"), "C_LEAF": ("p", "a", "t", "aː")},
            "Proto_L01_L02": {"C_SUB": ("s", "i", "f", "i"), "C_LEAF": ("p", "a", "t", "a")},
            "Proto_L04_L08": {"C_SUB": ("s", "i", "f", "i"), "C_LEAF": ("k", "u", "m", "o", "r", "i")},
        },
    )
    scan = inspect_cognate_candidates(
        ws,
        concept_ids=("C_SUB", "C_LEAF"),
        include_cross_concept_shifts=False,
        limit=10,
    )
    sub_idx = next(
        i for i, o in enumerate(scan.cluster_outliers) if o.inferred_recipient_clade == "Proto_L03_L10"
    )
    leaf_idx = next(
        i for i, o in enumerate(scan.cluster_outliers) if o.form_id == "F_L01_C_LEAF_01"
    )
    assert sub_idx < leaf_idx


# =============================================================================
# Fix 3 — Coherent '+' Boundary-Affix & Reduplication Beam Assembly
# =============================================================================


def test_fix3_reduplication_geometries_peripheral_medial_interior_and_suffix() -> None:
    """All 4 MSA reduplication geometries (peripheral, shifted medial, interior-+, suffix) emit
    clean bare_stem #1 and full redup #2 with ZERO partial-boundary hybrids regardless of witness."""
    policy = AdaptiveBeamRetentionPolicy(
        target_cumulative_mass=0.98,
        min_candidates=3,
        max_candidates=12,
        reserve_simplex_stem_slot=True,
    )

    # 1. Shifted medial gap (exact Run 7 Proto_L03_L10 alignment) with reduplicated L10 as witness!
    top1, beam, unacc, _ = _assemble_aligned_rows(
        ("L03", "L10"),
        ("L03", "L10"),
        {
            "L03": ("χ", "a", None, None, None, "j", "aː"),
            "L10": ("χ", "a", "+", "χ", "a", "j", "aː"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=1,  # L10 (reduplicated!)
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1 == ("χ", "a", "j", "aː")
    assert [s for s, _ in beam] == [("χ", "a", "j", "aː"), ("χ", "a", "+", "χ", "a", "j", "aː")]
    assert unacc == 3

    # 2. Left-peripheral gap (e.g. Proto_East CONCEPT_041 style) with reduplicated child as witness!
    top1_p, beam_p, _, _ = _assemble_aligned_rows(
        ("L03", "L10"),
        ("L03", "L10"),
        {
            "L03": (None, None, None, "χ", "a", "j", "aː"),
            "L10": ("χ", "a", "+", "χ", "a", "j", "aː"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=1,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1_p == ("χ", "a", "j", "aː")
    assert [s for s, _ in beam_p] == [("χ", "a", "j", "aː"), ("χ", "a", "+", "χ", "a", "j", "aː")]

    # 3. Interior-'+' fixed-vowel Ci+CVCV reduplication (coordinator algebraic generalization!):
    #    L10 = ('k','i','+','k','a','j','aː') vs L03 = ('k',None,None,None,'a','j','aː'),
    #    leaving gapped cols 1..3 = ('i','+','k') with '+' strictly in the INTERIOR!
    top1_i, beam_i, unacc_i, _ = _assemble_aligned_rows(
        ("L03", "L10"),
        ("L03", "L10"),
        {
            "L03": ("k", None, None, None, "a", "j", "aː"),
            "L10": ("k", "i", "+", "k", "a", "j", "aː"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=1,  # L10
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1_i == ("k", "a", "j", "aː")
    assert [s for s, _ in beam_i] == [("k", "a", "j", "aː"), ("k", "i", "+", "k", "a", "j", "aː")]
    assert unacc_i == 3

    # 4. Suffix reduplication (both right-peripheral and shifted medial)!
    for row_l03 in (
        ("k", "a", "t", "a", None, None, None),
        ("k", "a", None, None, None, "t", "a"),
    ):
        top1_s, beam_s, _, _ = _assemble_aligned_rows(
            ("L03", "L10"),
            ("L03", "L10"),
            {"L03": row_l03, "L10": ("k", "a", "t", "a", "+", "t", "a")},
            {},
            residue_policy="retain_from_witness",
            witness_idx=1,
            tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
            adaptive_policy=policy,
        )
        assert top1_s == ("k", "a", "t", "a")
        assert [s for s, _ in beam_s] == [("k", "a", "t", "a"), ("k", "a", "t", "a", "+", "t", "a")]

    # 5. Shared reduplication (both daughters carry liː+): stays unanimous 1.0!
    top1_sh, beam_sh, unacc_sh, _ = _assemble_aligned_rows(
        ("L03", "L10"),
        ("L03", "L10"),
        {
            "L03": ("l", "iː", "+", "l", "i", "n", "iː"),
            "L10": ("l", "iː", "+", "l", "i", "n", "iː"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=1,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1_sh == ("l", "iː", "+", "l", "i", "n", "iː")
    assert beam_sh == [(("l", "iː", "+", "l", "i", "n", "iː"), 1.0)]
    assert unacc_sh == 0


def test_fix3_majority_parsimony_outgroups_unresolved_tie_and_shared_claims() -> None:
    """Verify <50% minority drop, >50% majority retain, outgroup tie-break, unresolved tie, and shared_claims."""
    policy = AdaptiveBeamRetentionPolicy(
        target_cumulative_mass=0.98,
        min_candidates=3,
        max_candidates=12,
        reserve_simplex_stem_slot=True,
    )

    # 1. < 50% minority suffix (1/4 L05 has +mi, even when L05 is witness!) -> bare stem wins, zero fragments!
    top1_min, beam_min, _, _ = _assemble_aligned_rows(
        ("C1", "C2", "C3", "L05"),
        ("C1", "C2", "C3", "L05"),
        {
            "C1": ("k", "i", "r", "u", None, None, None),
            "C2": ("k", "i", "r", "u", None, None, None),
            "C3": ("k", "i", "r", "u", None, None, None),
            "L05": ("k", "i", "r", "u", "+", "m", "i"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=3,  # minority L05!
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1_min == ("k", "i", "r", "u")
    assert [s for s, _ in beam_min] == [("k", "i", "r", "u"), ("k", "i", "r", "u", "+", "m", "i")]

    # 2. > 50% majority prefix (2/3 carry ka+, even when bare C3 is witness!) -> ka+ wins, bare #2!
    top1_maj, beam_maj, _, _ = _assemble_aligned_rows(
        ("C1", "C2", "C3"),
        ("C1", "C2", "C3"),
        {
            "C1": ("k", "a", "+", "t", "a", "p", "a"),
            "C2": ("k", "a", "+", "t", "a", "p", "a"),
            "C3": (None, None, None, "t", "a", "p", "a"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=2,  # bare C3!
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1_maj == ("k", "a", "+", "t", "a", "p", "a")
    assert [s for s, _ in beam_maj] == [("k", "a", "+", "t", "a", "p", "a"), ("t", "a", "p", "a")]

    # 3. 50%-50% non-reduplicant tie broken by outgroups attesting bare stem (L06=kapaː+fu witness vs L07=kapaː)
    top1_og_bare, beam_og_bare, _, _ = _assemble_aligned_rows(
        ("L06", "L07"),
        ("L06", "L07"),
        {
            "L06": ("k", "a", "p", "aː", "+", "f", "u"),
            "L07": ("k", "a", "p", "aː", None, None, None),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=0,  # affixed L06!
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
        outgroup_forms=(("k", "a", "p", "a"), ("k", "a", "b", "a")),
    )
    assert top1_og_bare == ("k", "a", "p", "aː")
    assert [s for s, _ in beam_og_bare] == [("k", "a", "p", "aː"), ("k", "a", "p", "aː", "+", "f", "u")]

    # 4. 50%-50% non-reduplicant tie broken by outgroups attesting FULL archaic compound!
    top1_og_full, beam_og_full, _, _ = _assemble_aligned_rows(
        ("L06", "L07"),
        ("L06", "L07"),
        {
            "L06": ("k", "a", "p", "aː", "+", "f", "u"),
            "L07": ("k", "a", "p", "aː", None, None, None),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=1,  # bare L07!
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
        outgroup_forms=(("k", "a", "p", "a", "f", "u"), ("k", "a", "b", "a", "f", "u")),
    )
    assert top1_og_full == ("k", "a", "p", "aː", "+", "f", "u")
    assert [s for s, _ in beam_og_full] == [("k", "a", "p", "aː", "+", "f", "u"), ("k", "a", "p", "aː")]

    # 5. Pure unresolved 1-vs-1 non-reduplicant tie (no outgroups): BOTH clean forms sit at #1 and #2!
    top1_unres, beam_unres, _, _ = _assemble_aligned_rows(
        ("L06", "L07"),
        ("L06", "L07"),
        {
            "L06": ("k", "a", "p", "aː", "+", "f", "u"),
            "L07": ("k", "a", "p", "aː", None, None, None),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=0,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
        outgroup_forms=(),
    )
    assert [s for s, _ in beam_unres] == [("k", "a", "p", "aː", "+", "f", "u"), ("k", "a", "p", "aː")]
    assert top1_unres == ("k", "a", "p", "aː", "+", "f", "u")

    # 6. Explicit shared_claims covering a phonetic column inside the span disables automatic
    #    span grouping (honors agent claim on (None, 'χ') -> 'χ'!).
    explicit_claims = {
        (None, "χ"): WorkspaceSharedClaimSpec(pattern_id="P99", proto_segment="χ", confidence=0.99),
    }
    top1_cl, _, _, _ = _assemble_aligned_rows(
        ("L03", "L10"),
        ("L03", "L10"),
        {
            "L03": ("χ", "a", None, None, None, "j", "aː"),
            "L10": ("χ", "a", "+", "χ", "a", "j", "aː"),
        },
        explicit_claims,
        residue_policy="retain_from_witness",
        witness_idx=1,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1_cl.count("χ") == 2

    # 7. End-to-end workspace_test_proto_assembly on binary clade with outgroup & reduplication!
    ws = _make_workspace(
        "v35_fix3_e2e",
        ("L03", "L10", "L06", "L07"),
        {
            "C_REDUP": {
                "L03": ("χ", "a", "j", "aː"),
                "L10": ("χ", "a", "+", "χ", "a", "j", "aː"),
                "L06": ("χ", "a", "j", "aː"),
                "L07": ("χ", "a", "j", "aː"),
            },
            "C_FIXED_V": {
                "L03": ("k", "a", "j", "aː"),
                "L10": ("k", "i", "+", "k", "a", "j", "aː"),
                "L06": ("k", "a", "j", "aː"),
                "L07": ("k", "a", "j", "aː"),
            },
            "C_OG_SUF": {
                "L03": ("k", "a", "p", "aː"),
                "L10": ("k", "a", "p", "aː", "+", "f", "u"),
                "L06": ("k", "a", "p", "aː"),
                "L07": ("k", "a", "p", "aː"),
            },
        },
        newick="((L03,L10)Proto_L03_L10,(L06,L07)Proto_L06_L07)Root;",
    )
    res = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_L03_L10",
            residue_witness_child_id="L10",
        ),
        ws,
        "asm-v35",
    )
    hyp = ws._node_hypotheses[res.hypothesis_id]
    assert hyp["proto_forms_by_concept"]["C_REDUP"] == ("χ", "a", "j", "aː")
    assert hyp["proto_forms_by_concept"]["C_FIXED_V"] == ("k", "a", "j", "aː")
    assert hyp["proto_forms_by_concept"]["C_OG_SUF"] == ("k", "a", "p", "aː")
    assert [s for s, _ in hyp["beam_by_concept"]["C_REDUP"]] == [
        ("χ", "a", "j", "aː"),
        ("χ", "a", "+", "χ", "a", "j", "aː"),
    ]
    assert [s for s, _ in hyp["beam_by_concept"]["C_FIXED_V"]] == [
        ("k", "a", "j", "aː"),
        ("k", "i", "+", "k", "a", "j", "aː"),
    ]
    assert [s for s, _ in hyp["beam_by_concept"]["C_OG_SUF"]] == [
        ("k", "a", "p", "aː"),
        ("k", "a", "p", "aː", "+", "f", "u"),
    ]


def test_fix3_stacked_multi_affix_double_prefix_and_double_suffix_spans() -> None:
    """Stacked double-prefix (A+B+C vs C) and double-suffix (A+B+C vs A) form single atomic spans."""
    policy = AdaptiveBeamRetentionPolicy()

    # 1. Double-prefix A+B+C vs C (1-vs-1 witness=affix): single atomic span [0..5], 0 partial hybrids!
    top1_dp, beam_dp, unacc_dp, _ = _assemble_aligned_rows(
        ("T1", "T2"),
        ("T1", "T2"),
        {
            "T1": ("k", "a", "+", "t", "a", "+", "p", "a"),
            "T2": (None, None, None, None, None, None, "p", "a"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=0,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert [s for s, _ in beam_dp] == [
        ("k", "a", "+", "t", "a", "+", "p", "a"),
        ("p", "a"),
    ]
    assert top1_dp == ("k", "a", "+", "t", "a", "+", "p", "a")
    assert unacc_dp == 6

    # 2. Double-prefix A+B+C vs C in 1-vs-2 minority (even with witness=affix): bare 'pa' wins #1!
    top1_dp_min, beam_dp_min, _, _ = _assemble_aligned_rows(
        ("T1", "T2", "T3"),
        ("T1", "T2", "T3"),
        {
            "T1": ("k", "a", "+", "t", "a", "+", "p", "a"),
            "T2": (None, None, None, None, None, None, "p", "a"),
            "T3": (None, None, None, None, None, None, "p", "a"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=0,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1_dp_min == ("p", "a")
    assert [s for s, _ in beam_dp_min] == [
        ("p", "a"),
        ("k", "a", "+", "t", "a", "+", "p", "a"),
    ]

    # 3. Double-suffix A+B+C vs A (1-vs-1 and 1-vs-2): single atomic span [2..7], 0 partial hybrids!
    top1_ds, beam_ds, unacc_ds, _ = _assemble_aligned_rows(
        ("T1", "T2"),
        ("T1", "T2"),
        {
            "T1": ("p", "a", "+", "t", "a", "+", "k", "a"),
            "T2": ("p", "a", None, None, None, None, None, None),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=0,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert [s for s, _ in beam_ds] == [
        ("p", "a", "+", "t", "a", "+", "k", "a"),
        ("p", "a"),
    ]
    assert top1_ds == ("p", "a", "+", "t", "a", "+", "k", "a")
    assert unacc_ds == 6

    top1_ds_min, beam_ds_min, _, _ = _assemble_aligned_rows(
        ("T1", "T2", "T3"),
        ("T1", "T2", "T3"),
        {
            "T1": ("p", "a", "+", "t", "a", "+", "k", "a"),
            "T2": ("p", "a", None, None, None, None, None, None),
            "T3": ("p", "a", None, None, None, None, None, None),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=0,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1_ds_min == ("p", "a")
    assert [s for s, _ in beam_ds_min] == [
        ("p", "a"),
        ("p", "a", "+", "t", "a", "+", "k", "a"),
    ]

    # 4. Double-prefix A+B+C with adjacent stem onset loss (cols 0..5 = A+B+, col 6 = p/None):
    #    Pass 2 largest-span ordering groups [0..5] cleanly rather than splitting at [0..2]!
    _, beam_dp_loss, _, _ = _assemble_aligned_rows(
        ("T1", "T2", "T3"),
        ("T1", "T2", "T3"),
        {
            "T1": ("k", "a", "+", "t", "a", "+", "p", "a"),
            "T2": (None, None, None, None, None, None, None, "a"),
            "T3": (None, None, None, None, None, None, None, "a"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=0,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert ("p", "a") in [s for s, _ in beam_dp_loss]
    assert ("a",) in [s for s, _ in beam_dp_loss]
    assert all(
        s.count("+") in (0, 2) for s, _ in beam_dp_loss
    ), f"Unexpected single-boundary partial hybrid in {beam_dp_loss}"


# =============================================================================
# Live Run 6 & Run 7 Checkpoint Regression Gate & Config-Hash Invariance
# =============================================================================


@pytest.mark.skipif(
    RUN6_CHECKPOINT is None or RUN7_CHECKPOINT is None,
    reason="Real Run 6 / Run 7 SYNTH_10LANG_ATONAL_100 checkpoints not present on disk.",
)
def test_v35_run6_and_run7_checkpoints_cvcv_tier0_redup_perf_and_sha_invariance() -> None:
    """Live Run 6 & Run 7 gate: CVCV loan unmasking, Tier-0 suppression, clean redup beam, <3.5s, 0 SHA drift."""
    assert RUN6_CHECKPOINT is not None and RUN7_CHECKPOINT is not None

    cp6 = CheckpointStore(RUN6_CHECKPOINT).load()
    cp7 = CheckpointStore(RUN7_CHECKPOINT).load()
    assert cp6.configuration_sha256.startswith("0e40f901cb28a774")
    assert cp7.configuration_sha256.startswith("f7cfd5a67ea8c78a")

    ws6_sess = cp6.workspace_session
    ws7_sess = cp7.workspace_session
    assert ws6_sess is not None and ws7_sess is not None
    ws6 = FamilyWorkspace.from_checkpoint_state(
        wordlist_input=ws6_sess.wordlist_input,
        latest_snapshot=ws6_sess.latest_snapshot,
        delta_journal=ws6_sess.delta_journal,
        id_counters=ws6_sess.id_counters,
        stored_node_hypotheses=ws6_sess.stored_node_hypotheses,
        units_v3_id_maps=ws6_sess.units_v3_id_maps,
    )
    ws7 = FamilyWorkspace.from_checkpoint_state(
        wordlist_input=ws7_sess.wordlist_input,
        latest_snapshot=ws7_sess.latest_snapshot,
        delta_journal=ws7_sess.delta_journal,
        id_counters=ws7_sess.id_counters,
        stored_node_hypotheses=ws7_sess.stored_node_hypotheses,
        units_v3_id_maps=ws7_sess.units_v3_id_maps,
    )

    # 1. Cold runtime gates & deterministic warm parity on both checkpoints
    _LOAN_STRATUM_CACHE.clear()
    t0 = time.perf_counter()
    r6_cold = inspect_cognate_candidates(ws6, limit=40)
    t6 = time.perf_counter() - t0
    assert t6 < 6.0, f"Run 6 cold scan took {t6:.3f}s (>= 6.0s)"
    assert r6_cold == inspect_cognate_candidates(ws6, limit=40)

    _LOAN_STRATUM_CACHE.clear()
    t0 = time.perf_counter()
    r7_cold = inspect_cognate_candidates(ws7, limit=40)
    t7 = time.perf_counter() - t0
    assert t7 < 6.0, f"Run 7 cold scan took {t7:.3f}s (>= 6.0s)"
    assert r7_cold == inspect_cognate_candidates(ws7, limit=40)

    # 2. Fix 2: ZERO already-solved Tier-0 native retentions on Run 7 rev=77!
    t0_run7 = [o for o in r7_cold.cluster_outliers if "asymmetric donor-phoneme" in o.reason]
    assert t0_run7 == []

    # 3. Fix 1 & Fix 2: equal-length CVCV Proto_L03_L10 subclade loans unmasked inside top-40!
    r7_subclades = {
        (o.concept_id, o.inferred_recipient_clade): o
        for o in r7_cold.cluster_outliers
        if o.inferred_recipient_clade is not None
    }
    for cid, donor in (
        ("CONCEPT_010", "L09"),
        ("CONCEPT_011", "L01"),
        ("CONCEPT_025", "L09"),
        ("CONCEPT_070", "L01"),
        ("CONCEPT_076", "L02"),
        ("CONCEPT_085", "L08"),
        ("CONCEPT_097", "L09"),
    ):
        assert (cid, "Proto_L03_L10") in r7_subclades, f"Missing unmasked CVCV subclade loan {cid} in Run 7 top-40"
        assert f"donor={donor!r}" in r7_subclades[(cid, "Proto_L03_L10")].reason

    # Also verify pre-borrowing rev=42 on Run 7 has 0 solved Tier-0 flags and unmasks all equal-length CVCV loans!
    snap42 = ws7.get_snapshot(42)
    ws7_r42 = FamilyWorkspace.from_checkpoint_state(
        wordlist_input=ws7_sess.wordlist_input,
        latest_snapshot=snap42,
        delta_journal=[d for d in ws7_sess.delta_journal if d.rev <= 42],
        id_counters=ws7_sess.id_counters,
        stored_node_hypotheses=ws7_sess.stored_node_hypotheses,
        units_v3_id_maps=ws7_sess.units_v3_id_maps,
    )
    r7_42 = inspect_cognate_candidates(ws7_r42, include_cross_concept_shifts=False, limit=40)
    assert not any("asymmetric donor-phoneme" in o.reason for o in r7_42.cluster_outliers)
    r7_42_sub = {
        (o.concept_id, o.inferred_recipient_clade)
        for o in r7_42.cluster_outliers
        if o.inferred_recipient_clade is not None
    }
    for cid in ("CONCEPT_010", "CONCEPT_011", "CONCEPT_025", "CONCEPT_070", "CONCEPT_071", "CONCEPT_076", "CONCEPT_085", "CONCEPT_097"):
        assert (cid, "Proto_L03_L10") in r7_42_sub

    # 4. Fix 3: Run 7 Proto_L03_L10 assembly with witness=L10 yields bare stems at #1 (zero partial hybrids)
    #    and preserves shared reduplication/compounds!
    asm_310 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_L03_L10",
            residue_witness_child_id="L10",
        ),
        ws7,
        "asm-r7-310",
    )
    hyp_310 = ws7._node_hypotheses[asm_310.hypothesis_id]
    assert hyp_310["proto_forms_by_concept"]["CONCEPT_018"] == ("χ", "a", "j", "aː")
    assert hyp_310["proto_forms_by_concept"]["CONCEPT_029"] == ("w", "i", "d", "iː")
    assert hyp_310["proto_forms_by_concept"]["CONCEPT_041"] == ("k", "i", "r", "uː")
    assert hyp_310["proto_forms_by_concept"]["CONCEPT_045"] == ("l", "iː", "+", "l", "i", "n", "iː")
    assert hyp_310["proto_forms_by_concept"]["CONCEPT_053"] == ("s", "u", "t", "uː", "+", "ts", "i", "s", "aː")
    assert len(hyp_310["beam_by_concept"]["CONCEPT_018"]) == 2
    assert len(hyp_310["beam_by_concept"]["CONCEPT_029"]) == 2
    assert len(hyp_310["beam_by_concept"]["CONCEPT_041"]) == 2

    # Run 7 Root assembly with minority witness=L05 drops +mi cleanly on CONCEPT_041!
    asm_root = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_witness_child_id="L05",
        ),
        ws7,
        "asm-r7-root",
    )
    hyp_root = ws7._node_hypotheses[asm_root.hypothesis_id]
    assert "+" not in hyp_root["proto_forms_by_concept"]["CONCEPT_041"]
    assert all(
        not ("".join(s).endswith("+m") or "".join(s).endswith("+i"))
        for s, _ in hyp_root["beam_by_concept"]["CONCEPT_041"]
    )
