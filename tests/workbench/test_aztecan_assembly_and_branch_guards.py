"""Tests for Packages 6 & 7: Aztecan proto-assembly guards, branch regression deltas, sticky board cache, and 3-strike audit guard."""

from __future__ import annotations

import pytest

from cognate_reconstruction.agent.compaction import compute_compaction_thresholds
from cognate_reconstruction.agent.family_orchestrator import FamilySessionContext
from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    edit_branch_rules,
    verify_branch_derivation_tool,
    verify_family_derivation_tool,
)
from cognate_reconstruction.workspace.contact import mark_borrowing
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    CommitNodeProtoLexiconArgs,
    WorkspaceSharedClaimSpec,
    WorkspaceTestProtoAssemblyArgs,
    _assemble_aligned_rows,
    commit_node_proto_lexicon,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.agent.tools.topology_tools import OrderedSoundRuleSpec
from cognate_reconstruction.agent.tools.workspace_tools import (
    FinalizeReconstructionArgs,
    finalize_reconstruction,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    CognateClusterState,
    NodeProtoLexiconState,
    VerifyBranchDerivationArgs,
    VerifyFamilyDerivationArgs,
)
from cognate_reconstruction.traversal.beam import (
    FEATURE_NATURALNESS_TIE_BREAK_POLICY,
    AdaptiveBeamRetentionPolicy,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace

_PAD_STEMS: tuple[tuple[str, ...], ...] = (
    ("p", "a", "t", "a"),
    ("t", "o", "k", "i"),
    ("s", "u", "n", "a"),
    ("m", "e", "r", "a"),
    ("l", "i", "p", "o"),
    ("n", "a", "k", "u"),
    ("w", "o", "s", "i"),
    ("r", "a", "m", "e"),
    ("p", "i", "l", "a"),
    ("t", "u", "m", "o"),
    ("k", "a", "l", "i"),
    ("s", "e", "p", "o"),
)


def _policy() -> AdaptiveBeamRetentionPolicy:
    return AdaptiveBeamRetentionPolicy(
        target_cumulative_mass=0.98,
        min_candidates=3,
        max_candidates=12,
        reserve_simplex_stem_slot=True,
    )


def _make_ws(
    dataset_id: str,
    taxa: tuple[str, ...],
    concept_forms: dict[str, dict[str, tuple[str, ...]]],
    *,
    newick: str | None = None,
    min_concepts: int = 10,
) -> FamilyWorkspace:
    padded = {cid: dict(tmap) for cid, tmap in concept_forms.items()}
    idx = 0
    while len(padded) < min_concepts:
        idx += 1
        cid = f"CPAD{idx:02d}"
        if cid in padded:
            continue
        stem = _PAD_STEMS[(idx - 1) % len(_PAD_STEMS)]
        padded[cid] = {t: stem for t in taxa}
    concept_ids = tuple(padded.keys())
    forms: list[InputForm] = []
    for cid, tmap in padded.items():
        for tid in taxa:
            segs = tmap.get(tid)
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
        partial_priors=(
            PartialStructuredPriors(initial_tree_newick=newick) if newick else None
        ),
    )
    return FamilyWorkspace(wl)


def _install_clusters(
    ws: FamilyWorkspace,
    entries: tuple[tuple[str, tuple[str, ...]], ...],
) -> None:
    managed = {cid for cid, _ in entries}

    def _delta(snap, alloc):
        clusters = {
            k: cg
            for k, cg in snap.cognate_clusters.items()
            if cg.concept_id not in managed
        }
        for cid, fids in entries:
            cg_id = alloc.next_cognate_cluster_id()
            clusters[cg_id] = CognateClusterState(
                cluster_id=cg_id,
                concept_id=cid,
                form_ids=fids,
                origin="bootstrap",
                rationale="Test cognate cluster.",
                updated_at_rev=snap.rev + 1,
            )
        return {"cognate_clusters": clusters}

    ws.commit_mutation("install_clusters", "Install test cognate clusters.", _delta)


def _commit_protos(
    ws: FamilyWorkspace,
    protos_by_node: dict[str, dict[str, tuple[str, ...]]],
    *,
    status: str = "verified",
) -> None:
    total = len(ws.wordlist_input.concept_ids)

    def _delta(snap, _alloc):
        lexs = dict(snap.node_proto_lexicons)
        for nid, pmap in protos_by_node.items():
            lexs[nid] = NodeProtoLexiconState(
                node_id=nid,
                committed_at_rev=snap.rev + 1,
                proto_forms_by_concept=pmap,
                reconstructed_concept_count=len(pmap),
                total_target_concepts=total,
                unaccounted_column_rate=0.0,
                status=status,  # type: ignore[arg-type]
            )
        return {"node_proto_lexicons": lexs}

    ws.commit_mutation("install_protos", "Install test proto-lexicons.", _delta)


# =============================================================================
# 1. Package 7a: '+' Boundary-Only Column Parity
# =============================================================================


def test_plus_boundary_only_columns_do_not_inflate_unaccounted_column_rate() -> None:
    """Width-1 '+' and mixed '+'/'-' boundary-only columns resolve cleanly with 0 unaccounted."""
    pol = _policy()

    # 3 of 5 children have interior '+' before absolutive 't', 2 fused -> retained '+', unacc == 0!
    top1, _beam, unacc, _width = _assemble_aligned_rows(
        ("C1", "C2", "C3", "C4", "C5"),
        ("C1", "C2", "C3", "C4", "C5"),
        {
            "C1": ("o", "m", "i", "+", "t"),
            "C2": ("o", "m", "i", "+", "t"),
            "C3": ("o", "m", "i", "+", "t"),
            "C4": ("o", "m", "i", None, "t"),
            "C5": ("o", "m", "i", None, "t"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=0,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=pol,
    )
    assert top1 == ("o", "m", "i", "+", "t")
    assert unacc == 0

    # Mixed '-' vs '+' tie (2 '-' vs 2 '+'): witness (C4, fused None) not in bnd_children -> '-' wins over '+'!
    top_tie, _, unacc_tie, _ = _assemble_aligned_rows(
        ("C1", "C2", "C3", "C4", "C5"),
        ("C1", "C2", "C3", "C4", "C5"),
        {
            "C1": ("o", "m", "i", "+", "t"),
            "C2": ("o", "m", "i", "+", "t"),
            "C3": ("o", "m", "i", "-", "t"),
            "C4": ("o", "m", "i", None, "t"),
            "C5": ("o", "m", "i", "-", "t"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=3,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=pol,
    )
    assert top_tie == ("o", "m", "i", "-", "t")
    assert unacc_tie == 0

    # Mixed tie where witness (C1) has '+' -> tie breaks to witness's token '+'!
    top_wtie, _, unacc_wtie, _ = _assemble_aligned_rows(
        ("C1", "C2", "C3", "C4"),
        ("C1", "C2", "C3", "C4"),
        {
            "C1": ("o", "m", "i", "+", "t"),
            "C2": ("o", "m", "i", "+", "t"),
            "C3": ("o", "m", "i", "-", "t"),
            "C4": ("o", "m", "i", "-", "t"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=0,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=pol,
    )
    assert top_wtie == ("o", "m", "i", "+", "t")
    assert unacc_wtie == 0

    # End-to-end test_proto_assembly: '+' boundary-only columns produce 0.0 unaccounted_column_rate!
    ws = _make_ws(
        "azt_plus_boundary",
        ("N1", "N2", "N3", "N4"),
        {
            "BONE": {
                "N1": ("o", "m", "i", "+", "t"),
                "N2": ("o", "m", "i", "+", "t"),
                "N3": ("o", "m", "i", "+", "t"),
                "N4": ("o", "m", "i", "t"),
            },
            "STONE": {
                "N1": ("t", "e", "+", "t"),
                "N2": ("t", "e", "+", "t"),
                "N3": ("t", "e", "+", "t"),
                "N4": ("t", "e", "t"),
            },
        },
        min_concepts=10,
    )
    res = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", residue_witness_child_id="N1"),
        ws,
        "plus-asm",
    )
    assert res.unaccounted_column_rate == 0.0
    hyp = ws._node_hypotheses[res.hypothesis_id]
    assert hyp["proto_forms_by_concept"]["BONE"] == ("o", "m", "i", "+", "t")
    assert hyp["proto_forms_by_concept"]["STONE"] == ("t", "e", "+", "t")


# =============================================================================
# 2. Package 7b: Aztecan 5-Branch Witness-Residue Innovation Guard & Archaic Protection
# =============================================================================


def _build_aztecan_5branch_workspace() -> FamilyWorkspace:
    """5-branch Aztecan Root: Proto_CoreNahuatl (3 lgs), Proto_JalupaPipil (2 lgs), Mecayapan, Pajapan, Pochutec."""
    taxa = (
        "Core1",
        "Core2",
        "Core3",
        "Jalupa",
        "Pipil",
        "Mecayapan",
        "Pajapan",
        "Pochutec",
    )
    newick = (
        "((Core1,Core2,Core3)Proto_CoreNahuatl,"
        "(Jalupa,Pipil)Proto_JalupaPipil,"
        "Mecayapan,Pajapan,Pochutec)Root;"
    )
    # Pajapan innovates *kʷ > b (in TREE, NEW, EAT_B) and *k > g (in YELLOW, FIRE, HOUSE)
    # while all 4 peer branches retain *kʷ and *k!
    concepts: dict[str, dict[str, tuple[str, ...]]] = {
        "TREE": {
            "Core1": ("kʷ", "a", "w", "i", "+", "t"),
            "Core2": ("kʷ", "a", "w", "i", "+", "t"),
            "Core3": ("kʷ", "a", "w", "i", "+", "t"),
            "Jalupa": ("kʷ", "a", "w", "i", "+", "t"),
            "Pipil": ("kʷ", "a", "w", "i", "+", "t"),
            "Mecayapan": ("kʷ", "a", "w", "i", "+", "t"),
            "Pajapan": ("b", "a", "w", "i", "+", "t"),
            "Pochutec": ("kʷ", "a", "w", "i", "+", "t"),
        },
        "NEW": {
            "Core1": ("j", "a", "n", "kʷ", "i", "+", "k"),
            "Core2": ("j", "a", "n", "kʷ", "i", "+", "k"),
            "Core3": ("j", "a", "n", "kʷ", "i", "+", "k"),
            "Jalupa": ("j", "a", "n", "kʷ", "i", "+", "k"),
            "Pipil": ("j", "a", "n", "kʷ", "i", "+", "k"),
            "Mecayapan": ("j", "a", "n", "kʷ", "i", "+", "k"),
            "Pajapan": ("j", "a", "n", "b", "i", "+", "k"),
            "Pochutec": ("j", "a", "n", "kʷ", "i", "+", "k"),
        },
        "YELLOW": {
            "Core1": ("k", "o", "s", "t", "i", "k"),
            "Core2": ("k", "o", "s", "t", "i", "k"),
            "Core3": ("k", "o", "s", "t", "i", "k"),
            "Jalupa": ("k", "o", "s", "t", "i", "k"),
            "Pipil": ("k", "o", "s", "t", "i", "k"),
            "Mecayapan": ("k", "o", "s", "t", "i", "k"),
            "Pajapan": ("g", "o", "s", "t", "i", "k"),
            "Pochutec": ("k", "o", "s", "t", "i", "k"),
        },
        "HOUSE": {
            "Core1": ("k", "a", "l", "i"),
            "Core2": ("k", "a", "l", "i"),
            "Core3": ("k", "a", "l", "i"),
            "Jalupa": ("k", "a", "l", "i"),
            "Pipil": ("k", "a", "l", "i"),
            "Mecayapan": ("k", "a", "l", "i"),
            "Pajapan": ("g", "a", "l", "i"),
            "Pochutec": ("k", "a", "l", "i"),
        },
        # Partial-presence concept where ONLY Proto_CoreNahuatl (3 leaves) + Proto_JalupaPipil (2 leaves)
        # + Pajapan (1 leaf) attest -> 2 non-witness direct children spanning 5/6 (83.3% >= 75%) leaves!
        "BITE": {
            "Core1": ("kʷ", "a", "s", "a"),
            "Core2": ("kʷ", "a", "s", "a"),
            "Core3": ("kʷ", "a", "s", "a"),
            "Jalupa": ("kʷ", "a", "s", "a"),
            "Pipil": ("kʷ", "a", "s", "a"),
            "Pajapan": ("b", "a", "s", "a"),
        },
        # Genuine *b retention where 3 peers also have 'b' (merger-safety check!)
        "GENUINE_B": {
            "Core1": ("b", "o", "t", "a"),
            "Core2": ("b", "o", "t", "a"),
            "Core3": ("b", "o", "t", "a"),
            "Jalupa": ("b", "o", "t", "a"),
            "Pipil": ("b", "o", "t", "a"),
            "Mecayapan": ("p", "o", "t", "a"),
            "Pajapan": ("b", "o", "t", "a"),
            "Pochutec": ("p", "o", "t", "a"),
        },
    }
    ws = _make_ws("aztecan_5branch", taxa, concepts, newick=newick, min_concepts=10)
    # Commit Proto_CoreNahuatl & Proto_JalupaPipil proto-lexicons so Root sees all 5 branches!
    core_protos = {
        cid: tmap["Core1"] for cid, tmap in concepts.items() if "Core1" in tmap
    }
    jp_protos = {
        cid: tmap["Jalupa"] for cid, tmap in concepts.items() if "Jalupa" in tmap
    }
    for i in range(1, 5):
        pad_cid = f"CPAD{i:02d}"
        if pad_cid in ws.wordlist_input.concept_ids:
            stem = _PAD_STEMS[(i - 1) % len(_PAD_STEMS)]
            core_protos[pad_cid] = stem
            jp_protos[pad_cid] = stem
    _commit_protos(
        ws,
        {
            "Proto_CoreNahuatl": core_protos,
            "Proto_JalupaPipil": jp_protos,
        },
    )
    return ws


def test_aztecan_5branch_root_reconstructs_kw_and_k_over_pajapan_witness_innovations() -> None:
    """7b-(ii) supermajority + 7b-(i) claim/rule innovation override fix Pajapan *b/*g leakage."""
    ws = _build_aztecan_5branch_workspace()

    # 1. Lone-witness supermajority guard (0 shared_claims, 0 branch_rules, Pajapan as witness):
    res_sup = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_witness_child_id="Pajapan",
        ),
        ws,
        "azt-sup",
    )
    hyp_sup = ws._node_hypotheses[res_sup.hypothesis_id]
    protos_sup = hyp_sup["proto_forms_by_concept"]
    assert protos_sup["TREE"] == ("kʷ", "a", "w", "i", "+", "t")
    assert protos_sup["NEW"] == ("j", "a", "n", "kʷ", "i", "+", "k")
    assert protos_sup["YELLOW"] == ("k", "o", "s", "t", "i", "k")
    assert protos_sup["HOUSE"] == ("k", "a", "l", "i")
    # 2 direct non-witness children spanning 5/6 (83.3% >= 75%) descendant leaves!
    assert protos_sup["BITE"] == ("kʷ", "a", "s", "a")
    # Pajapan's 'b' remains preserved as beam runner-up #2, and genuine *b (count(b)=3 > count(p)=2) stays *b!
    assert ("b", "a", "w", "i", "+", "t") in [s for s, _ in hyp_sup["beam_by_concept"]["TREE"][1:]]
    assert protos_sup["GENUINE_B"] == ("b", "o", "t", "a")

    # 2. Claim-backed witness innovation generalization (7b-i-a) via full workspace_test_proto_assembly!
    #    Use a workspace where TREE matches P5 ('kʷ','kʷ','kʷ','b','kʷ') and EAT_SPLIT has
    #    C3='w' (non-unanimous peers -> 7b-ii cannot fire, ONLY 7b-i-a fires!).
    taxa_c = ("C1", "C2", "C3", "Pajapan", "Pochutec")
    ws_p5 = _make_ws(
        "azt_p5_claim_gen",
        taxa_c,
        {
            "TREE": {
                "C1": ("kʷ", "a", "w", "i", "+", "t"),
                "C2": ("kʷ", "a", "w", "i", "+", "t"),
                "C3": ("kʷ", "a", "w", "i", "+", "t"),
                "Pajapan": ("b", "a", "w", "i", "+", "t"),
                "Pochutec": ("kʷ", "a", "w", "i", "+", "t"),
            },
            # Non-unanimous peers ('kʷ','kʷ','w','b','kʷ'): 7b-ii requires unanimous peers so it
            # does NOT fire here; ONLY 7b-i-a (claim-backed) generalizes P5 -> *kʷ onto this column!
            "EAT_SPLIT": {
                "C1": ("kʷ", "e", "l", "a"),
                "C2": ("kʷ", "e", "l", "a"),
                "C3": ("w", "e", "l", "a"),
                "Pajapan": ("b", "e", "l", "a"),
                "Pochutec": ("kʷ", "e", "l", "a"),
            },
        },
        min_concepts=10,
    )
    from cognate_reconstruction.agent.tools.node_assembly_tools import _build_node_units_v3_map
    from cognate_reconstruction.alignment.correspondence_sets import build_correspondence_sets

    c_ids_p5, aln_p5, _, _ = _build_node_units_v3_map(ws_p5, "Root")
    inv_p5 = build_correspondence_sets(aln_p5, node_ids=c_ids_p5)
    pat_sets_p5 = inv_p5.recurrence_patterns if inv_p5.recurrence_patterns else inv_p5.sets
    p5_id = next(
        cs.set_id
        for cs in pat_sets_p5
        if cs.segments == ("kʷ", "kʷ", "kʷ", "b", "kʷ")
    )
    # Without claim, EAT_SPLIT (1 concept, non-unanimous) retains witness 'b'
    res_no_claim = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", residue_witness_child_id="Pajapan"),
        ws_p5,
        "p5-none",
    )
    assert ws_p5._node_hypotheses[res_no_claim.hypothesis_id]["proto_forms_by_concept"]["EAT_SPLIT"] == (
        "b", "e", "l", "a",
    )
    # With P5 claim ('kʷ','kʷ','kʷ','b','kʷ') -> *kʷ, 7b-i-a generalizes *kʷ onto EAT_SPLIT too!
    res_with_p5 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_witness_child_id="Pajapan",
            shared_claims=(
                WorkspaceSharedClaimSpec(pattern_id=p5_id, proto_segment="kʷ", confidence=0.95),
            ),
        ),
        ws_p5,
        "p5-claimed",
    )
    assert ws_p5._node_hypotheses[res_with_p5.hypothesis_id]["proto_forms_by_concept"]["TREE"] == (
        "kʷ", "a", "w", "i", "+", "t",
    )
    assert ws_p5._node_hypotheses[res_with_p5.hypothesis_id]["proto_forms_by_concept"]["EAT_SPLIT"] == (
        "kʷ", "e", "l", "a",
    )

    # Also verify direct _assemble_aligned_rows diagnostics counter for 7b-i-a!
    pol = _policy()
    diag_claim: dict[str, object] = {}
    p5_claim = WorkspaceSharedClaimSpec(pattern_id="P5", proto_segment="kʷ", confidence=0.95)
    top_c, beam_c, unacc_c, _ = _assemble_aligned_rows(
        ("Proto_CoreNahuatl", "Proto_JalupaPipil", "Mecayapan", "Pajapan", "Pochutec"),
        ("Proto_CoreNahuatl", "Proto_JalupaPipil", "Mecayapan", "Pajapan", "Pochutec"),
        {
            "Proto_CoreNahuatl": ("kʷ", "a", "w", "i", "+", "t"),
            "Proto_JalupaPipil": ("kʷ", "a", "w", "i", "+", "t"),
            "Mecayapan": ("w", "a", "w", "i", "+", "t"),
            "Pajapan": ("b", "a", "w", "i", "+", "t"),
            "Pochutec": ("kʷ", "a", "w", "i", "+", "t"),
        },
        {("kʷ", "kʷ", "kʷ", "b", "kʷ"): p5_claim},
        residue_policy="retain_from_witness",
        witness_idx=3,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=pol,
        confirmed_witness_innovations={"Pajapan": frozenset({("kʷ", "b")})},
        out_diagnostics=diag_claim,
    )
    assert top_c == ("kʷ", "a", "w", "i", "+", "t")
    assert ("b", "a", "w", "i", "+", "t") == beam_c[1][0]
    assert unacc_c == 1
    assert diag_claim["witness_innovation_override_count"] == 1

    # 3. Rule-backed 7b-(i-b): Root->Pajapan rule `kʷ > b / _` fixes even a 1-concept non-unanimous residue!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add Pajapan labialization shift kʷ > b / _ to test rule-backed 7b-i-b.",
            parent_id="Root",
            child_id="Pajapan",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Pajapan shifts *kʷ > b.",
                    rule_id="PAJ_KWB",
                    dsl="kʷ > b / _",
                ),
            ),
        ),
        ws_p5,
        "add-paj-kwb",
    )
    res_rule = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_witness_child_id="Pajapan",
        ),
        ws_p5,
        "azt-rule",
    )
    assert ws_p5._node_hypotheses[res_rule.hypothesis_id]["proto_forms_by_concept"]["EAT_SPLIT"] == (
        "kʷ", "e", "l", "a",
    )


@pytest.mark.parametrize(
    ("archaic_seg", "lenited_seg"),
    [
        ("kʷ", "b"),
        ("kʼ", "k"),
        ("aː", "a"),
        ("q", "k"),
        ("t", "h"),
    ],
)
def test_lone_conservative_outgroup_archaic_witness_is_never_overridden(
    archaic_seg: str,
    lenited_seg: str,
) -> None:
    """Archaic-preserver protection keeps conservative lone witness (*kʷ, *kʼ, *aː, *q, *t) over 3 lenited peers."""
    # Provide 3 recurring concepts so recurrence >= 2 holds, testing specifically archaic protection!
    is_vowel = archaic_seg.startswith("a")
    if is_vowel:
        c_forms = {
            "C1": {
                "Outgroup": ("p", archaic_seg, "t", "i"),
                "S1": ("p", lenited_seg, "t", "i"),
                "S2": ("p", lenited_seg, "t", "i"),
                "S3": ("p", lenited_seg, "t", "i"),
            },
            "C2": {
                "Outgroup": ("m", archaic_seg, "n", "o"),
                "S1": ("m", lenited_seg, "n", "o"),
                "S2": ("m", lenited_seg, "n", "o"),
                "S3": ("m", lenited_seg, "n", "o"),
            },
            "C3": {
                "Outgroup": ("s", archaic_seg, "l", "u"),
                "S1": ("s", lenited_seg, "l", "u"),
                "S2": ("s", lenited_seg, "l", "u"),
                "S3": ("s", lenited_seg, "l", "u"),
            },
        }
    else:
        c_forms = {
            "C1": {
                "Outgroup": (archaic_seg, "a", "p", "i"),
                "S1": (lenited_seg, "a", "p", "i"),
                "S2": (lenited_seg, "a", "p", "i"),
                "S3": (lenited_seg, "a", "p", "i"),
            },
            "C2": {
                "Outgroup": (archaic_seg, "o", "m", "e"),
                "S1": (lenited_seg, "o", "m", "e"),
                "S2": (lenited_seg, "o", "m", "e"),
                "S3": (lenited_seg, "o", "m", "e"),
            },
            "C3": {
                "Outgroup": (archaic_seg, "u", "n", "a"),
                "S1": (lenited_seg, "u", "n", "a"),
                "S2": (lenited_seg, "u", "n", "a"),
                "S3": (lenited_seg, "u", "n", "a"),
            },
        }

    ws = _make_ws(
        f"archaic_{archaic_seg}_{lenited_seg}",
        ("Outgroup", "S1", "S2", "S3"),
        c_forms,
        min_concepts=10,
    )
    res = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_witness_child_id="Outgroup",
        ),
        ws,
        f"archaic-{archaic_seg}",
    )
    protos = ws._node_hypotheses[res.hypothesis_id]["proto_forms_by_concept"]
    assert archaic_seg in protos["C1"]
    assert archaic_seg in protos["C2"]
    assert archaic_seg in protos["C3"]


# =============================================================================
# 3. Package 6a & 7c: edit_branch_rules Regression Delta + PARENT_CONTAINS_DAUGHTER_INNOVATION
# =============================================================================


def test_edit_branch_rules_regression_delta_and_parent_contains_daughter_innovation() -> None:
    """Verify CL2 (i > Ø / C _ #) REGRESSION WARNING delta and PARENT_CONTAINS_DAUGHTER_INNOVATION advisory."""
    # Part A: CL2 (i > Ø / C _ #) breaking final-i concepts on a branch -> immediate delta + REGRESSION WARNING!
    concepts_cl2: dict[str, dict[str, tuple[str, ...]]] = {
        "C01": {"L1": ("k", "a", "l", "i"), "L2": ("k", "a", "l", "i"), "L3": ("k", "a", "l", "i")},
        "C02": {"L1": ("t", "o", "k", "i"), "L2": ("t", "o", "k", "i"), "L3": ("t", "o", "k", "i")},
        "C03": {"L1": ("w", "o", "s", "i"), "L2": ("w", "o", "s", "i"), "L3": ("w", "o", "s", "i")},
        "C04": {"L1": ("m", "a", "n", "i"), "L2": ("m", "a", "n", "i"), "L3": ("m", "a", "n", "i")},
        "C05": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a"), "L3": ("p", "a", "t", "a")},
        "C06": {"L1": ("s", "u", "n", "a"), "L2": ("s", "u", "n", "a"), "L3": ("s", "u", "n", "a")},
        "C07": {"L1": ("m", "e", "r", "a"), "L2": ("m", "e", "r", "a"), "L3": ("m", "e", "r", "a")},
        "C08": {"L1": ("l", "i", "p", "o"), "L2": ("l", "i", "p", "o"), "L3": ("l", "i", "p", "o")},
        "C09": {"L1": ("n", "a", "k", "u"), "L2": ("n", "a", "k", "u"), "L3": ("n", "a", "k", "u")},
        "C10": {"L1": ("r", "a", "m", "e"), "L2": ("r", "a", "m", "e"), "L3": ("r", "a", "m", "e")},
    }
    ws_cl2 = _make_ws("cl2_reg", ("L1", "L2", "L3"), concepts_cl2, min_concepts=10)
    _commit_protos(ws_cl2, {"Root": {cid: tmap["L1"] for cid, tmap in concepts_cl2.items()}})

    ed_res = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Test CL2 i-apocope rule that breaks 4 final-i forms on Root->L1.",
            parent_id="Root",
            child_id="L1",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Apocope of final i after consonant.",
                    rule_id="CL2",
                    dsl="i > Ø / C _ #",
                ),
            ),
        ),
        ws_cl2,
        "add-cl2",
    )
    assert ed_res.before_exact_match_rate == pytest.approx(1.0)
    assert ed_res.after_exact_match_rate == pytest.approx(0.6)
    assert ed_res.exact_match_delta == pytest.approx(-0.4)
    assert ed_res.before_mean_feature_ned == pytest.approx(0.0)
    assert ed_res.after_mean_feature_ned is not None and ed_res.after_mean_feature_ned > 0.0
    assert ed_res.newly_broken_concepts == ("C01", "C02", "C03", "C04")
    assert any("REGRESSION WARNING" in adv and "C01" in adv for adv in ed_res.advisories)
    assert "100.0% -> 60.0%" in ed_res.summary

    # Sticky live branch fit cache was immediately updated by edit_branch_rules!
    board = ws_cl2.render_working_board()
    assert next(r for r in board.node_rollups if r.node_id == "Root").forward_fit_pct == 60.0

    # Part B (7c): Root mistakenly holds Pajapan's *b in >=2 concepts, and Root->Pajapan adds `kʷ > b / _`!
    ws_pdi = _build_aztecan_5branch_workspace()
    # Deliberately commit polluted Root proto-forms containing Pajapan's 'b' for TREE, NEW, BITE.
    bad_root_protos = {
        "TREE": ("b", "a", "w", "i", "+", "t"),
        "NEW": ("j", "a", "n", "b", "i", "+", "k"),
        "YELLOW": ("k", "o", "s", "t", "i", "k"),
        "HOUSE": ("k", "a", "l", "i"),
        "BITE": ("b", "a", "s", "a"),
        "GENUINE_B": ("b", "o", "t", "a"),
    }
    _commit_protos(ws_pdi, {"Root": bad_root_protos})

    pdi_res = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add Pajapan *kʷ > b rule while Root still holds Pajapan's innovated b.",
            parent_id="Root",
            child_id="Pajapan",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Pajapan shifts *kʷ > b.",
                    rule_id="PAJ_B",
                    dsl="kʷ > b / _",
                ),
            ),
        ),
        ws_pdi,
        "add-paj-b",
    )
    pdi_advs = [a for a in pdi_res.advisories if "PARENT_CONTAINS_DAUGHTER_INNOVATION" in a]
    assert len(pdi_advs) == 1
    assert "TREE" in pdi_advs[0]
    assert "NEW" in pdi_advs[0]
    assert "BITE" in pdi_advs[0]
    assert "GENUINE_B" not in pdi_advs[0]
    assert "override_proto_forms" in pdi_advs[0]

    # Conditioned rule `kʷ > b / _ i` only fires on NEW (before i), NOT TREE/BITE (before a) ->
    # only 1 concept (< 2) matches -> MUST NOT false-fire PARENT_CONTAINS_DAUGHTER_INNOVATION!
    ws_pdi_cond = _build_aztecan_5branch_workspace()
    _commit_protos(ws_pdi_cond, {"Root": bad_root_protos})
    pdi_cond_res = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add narrow conditioned rule kʷ > b / _ i matching only 1 concept.",
            parent_id="Root",
            child_id="Pajapan",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Narrow conditioned kʷ > b / _ i.",
                    rule_id="PAJ_BI",
                    dsl="kʷ > b / _ i",
                ),
            ),
        ),
        ws_pdi_cond,
        "add-paj-bi",
    )
    assert not any("PARENT_CONTAINS_DAUGHTER_INNOVATION" in a for a in pdi_cond_res.advisories)

    # Verify verify_branch_derivation_tool and verify_family_derivation_tool populate sticky cache too!
    ws_v = _build_aztecan_5branch_workspace()
    _commit_protos(ws_v, {"Root": bad_root_protos})
    verify_branch_derivation_tool(
        VerifyBranchDerivationArgs(parent_id="Root", child_id="Mecayapan"),
        ws_v,
        "vb-1",
    )
    assert "Root->Mecayapan" in ws_v._live_branch_fit_cache
    verify_family_derivation_tool(
        VerifyFamilyDerivationArgs(),
        ws_v,
        "vf-1",
    )
    assert "Root->Pochutec" in ws_v._live_branch_fit_cache
    assert "Root->Pajapan" in ws_v._live_branch_fit_cache


# =============================================================================
# 4. Package 6b: Sticky WorkingBoard.forward_fit_pct & repair_count
# =============================================================================


def test_sticky_board_forward_fit_survives_unrelated_mutations_and_repair_count_tracks_proto_edits() -> None:
    """forward_fit_pct survives unrelated mark_borrowing & finalize_reconstruction; repair_count tracks overrides & revisions."""
    ws = _make_ws(
        "sticky_fit_rep",
        ("L1", "L2", "L3", "L4"),
        {
            "C01": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a"), "L3": ("k", "u", "m", "i"), "L4": ("k", "u", "m", "i")},
            "C02": {"L1": ("t", "o", "k", "i"), "L2": ("t", "o", "k", "i"), "L3": ("m", "a", "l", "a"), "L4": ("m", "a", "l", "a")},
        },
        newick="((L1,L2)Proto_NW,(L3,L4)Proto_SE)Root;",
        min_concepts=10,
    )

    # Assemble & commit Proto_NW with 1 concept_override -> override_count == 1, revision_count == 0
    h_nw1 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_NW",
            concept_overrides={"C01": ("p", "a", "t", "a")},
        ),
        ws,
        "nw-asm-1",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Initial commit of Proto_NW with 1 explicit concept override.",
            node_id="Proto_NW",
            hypothesis_id=h_nw1.hypothesis_id,
        ),
        ws,
        "nw-com-1",
    )
    assert ws.current_snapshot.node_proto_lexicons["Proto_NW"].override_count == 1
    assert ws.current_snapshot.node_proto_lexicons["Proto_NW"].revision_count == 0

    # Revise Proto_NW in place with 2 overrides -> override_count == 2, revision_count == 1
    h_nw2 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_NW",
            base_hypothesis_id=h_nw1.hypothesis_id,
            concept_overrides={"C02": ("t", "o", "k", "i")},
        ),
        ws,
        "nw-asm-2",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="In-place revision of Proto_NW adding second explicit concept override.",
            node_id="Proto_NW",
            hypothesis_id=h_nw2.hypothesis_id,
        ),
        ws,
        "nw-com-2",
    )
    assert ws.current_snapshot.node_proto_lexicons["Proto_NW"].override_count == 2
    assert ws.current_snapshot.node_proto_lexicons["Proto_NW"].revision_count == 1

    # Commit Proto_SE and Root cleanly without overrides (0 overrides, 0 revisions)
    for nid in ("Proto_SE", "Root"):
        h_n = workspace_test_proto_assembly(
            WorkspaceTestProtoAssemblyArgs(node_id=nid),
            ws,
            f"{nid}-asm",
        )
        commit_node_proto_lexicon(
            CommitNodeProtoLexiconArgs(
                rationale=f"Commit initial proto-lexicon for {nid}.",
                node_id=nid,
                hypothesis_id=h_n.hypothesis_id,
            ),
            ws,
            f"{nid}-com",
        )

    # Check repair_count rollup: Proto_NW = 2 + 1 = 3, Proto_SE = 0, Root = 3 (no double-counting!)
    b_rep = ws.render_working_board()
    by_nid = {r.node_id: r for r in b_rep.node_rollups}
    assert by_nid["Proto_NW"].repair_count == 3
    assert by_nid["Proto_SE"].repair_count == 0
    assert by_nid["Root"].repair_count == 3

    # Populate sticky fit cache for Proto_SE via verify_branch_derivation_tool!
    verify_branch_derivation_tool(
        VerifyBranchDerivationArgs(parent_id="Proto_SE", child_id="L3"),
        ws,
        "vb-se-l3",
    )
    verify_branch_derivation_tool(
        VerifyBranchDerivationArgs(parent_id="Proto_SE", child_id="L4"),
        ws,
        "vb-se-l4",
    )
    b0 = ws.render_working_board()
    assert next(r for r in b0.node_rollups if r.node_id == "Proto_SE").forward_fit_pct == 100.0

    # Unrelated mutation: mark_borrowing on L1 (in Proto_NW, NOT Proto_SE) advances rev -> Proto_SE fit STAYS sticky!
    mark_borrowing(
        ws,
        rationale="Quarantine unrelated L1 form C01 to verify Proto_SE sticky fit cache.",
        form_id="F_L1_C01_01",
        status="borrowed",
        donor="EXT_SUBSTRATE",
    )
    b1 = ws.render_working_board()
    assert next(r for r in b1.node_rollups if r.node_id == "Proto_SE").forward_fit_pct == 100.0
    # Unrelated focus change also preserves sticky fit!
    ws.set_board_focus("Inspect Proto_SE after unrelated borrowing.", ["Proto_SE"])
    b2 = ws.render_working_board()
    assert next(r for r in b2.node_rollups if r.node_id == "Proto_SE").forward_fit_pct == 100.0

    # Unrelated status transition: finalize_reconstruction changes status='finalized' -> Proto_SE fit STAYS sticky,
    # AND override_count/revision_count on Proto_NW are preserved!
    ctx = FamilySessionContext(ws, thresholds=compute_compaction_thresholds())
    # Ensure Proto_NW->L1/L2 & Root branches verify cleanly or finalize directly
    fin = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="Finalize clean workspace to verify sticky forward_fit_pct and preserved repair_count.",
        ),
        ctx,
        "fin-sticky",
    )
    assert fin.accepted is True, fin.summary
    b3 = ws.render_working_board()
    by_nid3 = {r.node_id: r for r in b3.node_rollups}
    assert by_nid3["Proto_SE"].forward_fit_pct == 100.0
    assert by_nid3["Proto_NW"].repair_count == 3
    assert by_nid3["Root"].repair_count == 3

    # Related mutation: mark_borrowing on L3 invalidates Proto_SE->L3's cached signature immediately!
    mark_borrowing(
        ws,
        rationale="Quarantine L3 form C01 to verify edge-scoped invalidation of Proto_SE->L3.",
        form_id="F_L3_C01_01",
        status="borrowed",
        donor="EXT_SUBSTRATE",
    )
    # Proto_SE->L3 signature no longer matches; Proto_SE->L4 still matches; if we also mark L4, fit becomes None!
    mark_borrowing(
        ws,
        rationale="Quarantine L4 form C01 to verify edge-scoped invalidation of Proto_SE->L4.",
        form_id="F_L4_C01_01",
        status="borrowed",
        donor="EXT_SUBSTRATE",
    )
    b4 = ws.render_working_board()
    assert next(r for r in b4.node_rollups if r.node_id == "Proto_SE").forward_fit_pct is None


# =============================================================================
# 5. Package 6c: 3-Strike Finalize Regression Guard & Audit Provenance
# =============================================================================


def test_finalize_3strike_blocks_regression_on_attempt3_and_escapes_with_provenance_on_attempt4() -> None:
    """Attempt #1 immutable baseline -> Attempt #3 blocks strict regression -> Attempt #4 escapes with audit provenance."""
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    root_p = {cid: _PAD_STEMS[i] for i, cid in enumerate(concepts)}
    concept_forms: dict[str, dict[str, tuple[str, ...]]] = {}
    for i, cid in enumerate(concepts):
        stem = _PAD_STEMS[i]
        a_form = stem if i < 3 else ("q", "ʔ", "χ", "ɬ", "k", "t")
        b_form = stem if i < 4 else ("q", "ʔ", "χ", "ɬ", "k", "t")
        concept_forms[cid] = {"A": a_form, "B": b_form, "C": stem}

    ws = _make_ws("fin_3strike_audit", ("A", "B", "C"), concept_forms, min_concepts=10)
    _install_clusters(
        ws,
        tuple(
            (cid, (f"F_A_{cid}_01", f"F_B_{cid}_01", f"F_C_{cid}_01"))
            for cid in concepts
        ),
    )
    _commit_protos(ws, {"Root": root_p})
    ctx = FamilySessionContext(ws, thresholds=compute_compaction_thresholds())

    # Attempt #1: Root->A (0.30, res=7), Root->B (0.40, res=6) -> captures immutable baseline!
    f1 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #1 capturing immutable baseline rates."),
        ctx,
        "f-1",
    )
    assert f1.accepted is False
    assert getattr(ctx, "first_finalize_branch_exact_rates") == {
        "Root->A": 0.3,
        "Root->B": 0.4,
    }
    assert getattr(ctx, "first_finalize_branch_residual_counts") == {
        "Root->A": 7,
        "Root->B": 6,
    }

    # Regress Root->B with destructive rule `a > u / _` (0.40 -> 0.10), leave Root->A flat at 0.30!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Introduce destructive rule a > u / _ regressing Root->B from 0.40 to 0.10.",
            parent_id="Root",
            child_id="B",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Destructive rule.", rule_id="BAD_B", dsl="a > u / _"),),
        ),
        ws,
        "reg-b-bad",
    )

    # Attempt #2: rejected; immutable first_finalize_branch_exact_rates MUST NOT be overwritten!
    f2 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #2 with flat Root->A and regressed Root->B."),
        ctx,
        "f-2",
    )
    assert f2.accepted is False
    assert getattr(ctx, "first_finalize_branch_exact_rates") == {
        "Root->A": 0.3,
        "Root->B": 0.4,
    }
    assert getattr(ctx, "last_finalize_branch_exact_rates")["Root->B"] < 0.35

    # Attempt #3 (prior_rejections == 2): Root->A (flat, non-regressed) downgrades with
    # zero_improvement_downgraded_edges=('Root->A',), while regressed Root->B STAYS BLOCKING!
    f3 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #3 where regressed Root->B must stay blocking."),
        ctx,
        "f-3",
    )
    assert f3.accepted is False
    assert [d.edge_key for d in f3.blocking_defects] == ["Root->B"]
    assert f3.substance_v2_report.zero_improvement_downgraded_edges == ("Root->A",)
    assert f3.substance_v2_report.regressed_downgraded_edges == ()
    assert f3.substance_v2_report.downgraded_post_repair_count == 1

    # Attempt #4 (prior_rejections == 3): deadlock escape succeeds with full audit provenance!
    f4 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #4 deadlock escape with complete audit provenance."),
        ctx,
        "f-4",
    )
    assert f4.accepted is True
    assert f4.substance_v2_report.downgraded_post_repair_count == 2
    assert f4.substance_v2_report.zero_improvement_downgraded_edges == ("Root->A",)
    assert f4.substance_v2_report.regressed_downgraded_edges == ("Root->B",)
