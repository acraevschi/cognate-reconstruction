"""Dedicated regression tests for Bucket C fixes (Fixes A, B, C, and D).

Covers:
- Fix A: Target-concept proto-lexicon preservation across ``link_semantic_shift``
  for both colexification and total-replacement shifts without polluting Root.
- Fix B: Dollo / Meillet outgroup-corroborated 1-child recovery at intermediate
  clades AND top-down ancestor-descendant pass-through backfill on commit/finalize.
- Fix C: Coherent majority sub-cluster fallback against 1-segment non-cognate
  outlier truncation AND high ``unaccounted_column_rate`` / remaining-stub advisories.
- Fix D: Attempt-#2 measurable-improvement guard in ``finalize_reconstruction``
  (with Attempt-#3 deadlock prevention) AND zero-innovation / single-rule
  agent-proposed subclade audit in ``evaluate_real_run_substance_v2``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cognate_reconstruction.agent.compaction import compute_compaction_thresholds
from cognate_reconstruction.agent.family_orchestrator import FamilySessionContext
from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    edit_branch_rules,
)
from cognate_reconstruction.agent.tools.cognacy_tools import (
    EditCognateClustersArgs,
    edit_cognate_clusters_tool,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    CommitNodeProtoLexiconArgs,
    SurveyNodeDossierArgs,
    WorkspaceSharedClaimSpec,
    WorkspaceTestProtoAssemblyArgs,
    backfill_ancestor_descendant_proto_gaps,
    commit_node_proto_lexicon,
    survey_node_dossier,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.agent.tools.topology_tools import (
    ProposeCladeArgs,
    propose_clade_tool,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    FinalizeReconstructionArgs,
    finalize_reconstruction,
)
from cognate_reconstruction.evaluation.substance_critic import (
    ALL_SUBSTANCE_V2_CHECKS,
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.evaluation.synthphylo_eval import SynthPhyloRunSubmission
from cognate_reconstruction.schemas.inventory import AssemblyDetail
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import NodeProtoLexiconState
from cognate_reconstruction.workspace.contact import link_semantic_shift
from cognate_reconstruction.workspace.state import FamilyWorkspace


_FILLER_STEMS: tuple[tuple[str, ...], ...] = (
    ("n", "a", "m", "a"),
    ("r", "u", "l", "o"),
    ("d", "o", "s", "i"),
    ("v", "i", "r", "a"),
    ("l", "i", "m", "o"),
    ("b", "a", "n", "o"),
    ("w", "e", "n", "u"),
    ("j", "a", "l", "i"),
    ("z", "o", "p", "e"),
    ("h", "u", "r", "a"),
)


def _mk_forms(
    rows: dict[str, dict[str, tuple[str, ...]]],
    *,
    min_concepts: int = 10,
) -> tuple[tuple[str, ...], tuple[InputForm, ...]]:
    full_rows = {cid: dict(tmap) for cid, tmap in rows.items()}
    taxa_sorted = sorted({tid for tmap in rows.values() for tid in tmap})
    pad_idx = 0
    while len(full_rows) < min_concepts:
        pad_idx += 1
        pad_cid = f"FILLER_{pad_idx:03d}"
        if pad_cid in full_rows:
            continue
        stem = _FILLER_STEMS[(pad_idx - 1) % len(_FILLER_STEMS)]
        full_rows[pad_cid] = {tid: stem for tid in taxa_sorted}
    concepts = tuple(sorted(full_rows.keys()))
    forms: list[InputForm] = []
    for cid in concepts:
        for tid in sorted(full_rows[cid].keys()):
            forms.append(
                InputForm(
                    form_id=f"F_{tid}_{cid}_01",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=full_rows[cid][tid],
                )
            )
    return concepts, tuple(forms)


def _claim_for_reflexes(
    ws: FamilyWorkspace,
    node_id: str,
    target_reflexes: tuple[str | None, ...],
    proto_segment: str,
) -> WorkspaceSharedClaimSpec:
    dos = survey_node_dossier(SurveyNodeDossierArgs(node_id=node_id, max_patterns=100), ws, f"dos-{node_id}")
    match = next(
        (p for p in dos.disagreeing_patterns if p.reflexes == target_reflexes),
        None,
    )
    assert match is not None, f"Pattern {target_reflexes} not found on {node_id}; got {[p.reflexes for p in dos.disagreeing_patterns]}"
    return WorkspaceSharedClaimSpec(
        pattern_id=match.pattern_id,
        rationale=f"Assign *{proto_segment} to pattern {match.pattern_id} {list(target_reflexes)}.",
        proto_segment=proto_segment,
    )


# =============================================================================
# FIX A: Semantic-shift target-concept preservation (colexification & total replacement)
# =============================================================================


def test_fix_a_colexification_shift_preserves_target_concept_without_polluting_root() -> None:
    """Colexification shifts (s11, s13, s6) reconstruct target concepts at Proto_135 without polluting Root."""
    rows: dict[str, dict[str, tuple[str, ...]]] = {
        # Regular core vocabulary (L01/L03/L05 aspirate #k > kʰ; L01 affricate tʃ > tsʰ; L03 final k > x)
        "CONCEPT_001": {
            "L01": ("p", "a", "t", "a"),
            "L02": ("p", "a", "t", "a"),
            "L03": ("p", "a", "t", "a"),
            "L04": ("p", "a", "t", "a"),
            "L05": ("p", "a", "t", "a"),
        },
        "CONCEPT_002": {
            "L01": ("kʰ", "a", "l", "a"),
            "L02": ("k", "a", "l", "a"),
            "L03": ("kʰ", "a", "l", "a"),
            "L04": ("k", "a", "l", "a"),
            "L05": ("kʰ", "a", "l", "a"),
        },
        "CONCEPT_003": {
            "L01": ("m", "o", "tsʰ"),
            "L02": ("m", "o", "tʃ"),
            "L03": ("m", "o", "tʃ"),
            "L04": ("m", "o", "tʃ"),
            "L05": ("m", "o", "tʃ"),
        },
        # s11 colexification: CONCEPT_062 -> CONCEPT_029 on Root->Proto_135
        # Proto_135 retains kʰetʃ in C062 AND shifts into C029 (L01=kʰetsʰ, L03=kʰetʃ, L05 coined tʃonimu)
        "CONCEPT_062": {
            "L01": ("kʰ", "e", "tsʰ"),
            "L02": ("k", "e", "tʃ"),
            "L03": ("kʰ", "e", "tʃ"),
            "L04": ("k", "e", "tʃ"),
            "L05": ("kʰ", "e", "tʃ"),
        },
        "CONCEPT_029": {
            "L01": ("kʰ", "e", "tsʰ"),
            "L02": ("w", "a", "p", "i"),
            "L03": ("kʰ", "e", "tʃ"),
            "L04": ("w", "a", "p", "i"),
            "L05": ("tʃ", "o", "n", "i", "m", "u"),
        },
        # s13: CONCEPT_025 <-> CONCEPT_063 (L03=ʔanerax, L05=ʔanerak in C063; L01 coined momo)
        "CONCEPT_025": {
            "L01": ("ʔ", "a", "n", "e", "r", "a", "k"),
            "L02": ("ʔ", "a", "n", "e", "r", "a", "k"),
            "L03": ("ʔ", "a", "n", "e", "r", "a", "x"),
            "L04": ("ʔ", "a", "n", "e", "r", "a", "k"),
            "L05": ("ʔ", "a", "n", "e", "r", "a", "k"),
        },
        "CONCEPT_063": {
            "L01": ("m", "o", "m", "o"),
            "L02": ("d", "u", "l", "i"),
            "L03": ("ʔ", "a", "n", "e", "r", "a", "x"),
            "L04": ("d", "u", "l", "i"),
            "L05": ("ʔ", "a", "n", "e", "r", "a", "k"),
        },
        # s6: CONCEPT_033 -> CONCEPT_068 (L05=tud, L01=tʰun in C068; L03 coined paki)
        "CONCEPT_033": {
            "L01": ("tʰ", "u", "n"),
            "L02": ("t", "u", "d"),
            "L03": ("t", "u", "d"),
            "L04": ("t", "u", "d"),
            "L05": ("t", "u", "d"),
        },
        "CONCEPT_068": {
            "L01": ("tʰ", "u", "n"),
            "L02": ("m", "a", "l", "u"),
            "L03": ("p", "a", "k", "i"),
            "L04": ("m", "a", "l", "u"),
            "L05": ("t", "u", "d"),
        },
    }
    concepts, forms = _mk_forms(rows)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix_a_colex",
            taxa=tuple(TaxonSpec(taxon_id=f"L0{i}") for i in range(1, 6)),
            concept_ids=concepts,
            forms=forms,
        )
    )

    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_135(L01, L03, L05) sharing initial velar aspiration k > kʰ.",
            parent_id="Root",
            children=("L01", "L03", "L05"),
            proposed_node_id="Proto_135",
        ),
        ws,
        "p-135",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_24(L02, L04) basal sister clade.",
            parent_id="Root",
            children=("L02", "L04"),
            proposed_node_id="Proto_24",
        ),
        ws,
        "p-24",
    )

    # Link all 3 semantic shifts (for s11, deliberately omit L01:C062 and L03:C062 from linked_form_ids
    # to verify contact.py preserves colexified forms in dest_cg_id rather than ejecting them!).
    link_semantic_shift(
        ws,
        rationale="Link s11 colexification shift CONCEPT_062 -> CONCEPT_029 in Proto_135.",
        source_concept_id="CONCEPT_062",
        target_concept_id="CONCEPT_029",
        linked_form_ids=("F_L02_CONCEPT_062_01", "F_L04_CONCEPT_062_01", "F_L01_CONCEPT_029_01", "F_L03_CONCEPT_029_01"),
        root_concept_candidates=("CONCEPT_062", "CONCEPT_029"),
        preferred_root_concept_id="CONCEPT_062",
    )
    link_semantic_shift(
        ws,
        rationale="Link s13 semantic shift CONCEPT_025 <-> CONCEPT_063 for L03/L05.",
        source_concept_id="CONCEPT_025",
        target_concept_id="CONCEPT_063",
        linked_form_ids=("F_L02_CONCEPT_025_01", "F_L04_CONCEPT_025_01", "F_L03_CONCEPT_063_01", "F_L05_CONCEPT_063_01"),
        root_concept_candidates=("CONCEPT_025", "CONCEPT_063"),
        preferred_root_concept_id="CONCEPT_025",
    )
    link_semantic_shift(
        ws,
        rationale="Link s6 semantic shift CONCEPT_033 -> CONCEPT_068 for L01/L05.",
        source_concept_id="CONCEPT_033",
        target_concept_id="CONCEPT_068",
        linked_form_ids=("F_L02_CONCEPT_033_01", "F_L04_CONCEPT_033_01", "F_L01_CONCEPT_068_01", "F_L05_CONCEPT_068_01"),
        root_concept_candidates=("CONCEPT_033", "CONCEPT_068"),
        preferred_root_concept_id="CONCEPT_033",
    )

    # Assemble Proto_135 with L05 as conservative witness + claims for L01 tsʰ/tʃ and L03 x/k.
    asm_135 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_135",
            residue_witness_child_id="L05",
            shared_claims=(
                _claim_for_reflexes(ws, "Proto_135", ("tsʰ", "tʃ", "tʃ"), "tʃ"),
                _claim_for_reflexes(ws, "Proto_135", ("tsʰ", "tʃ", None), "tʃ"),
                _claim_for_reflexes(ws, "Proto_135", (None, "x", "k"), "k"),
                _claim_for_reflexes(ws, "Proto_135", ("tʰ", None, "t"), "t"),
                _claim_for_reflexes(ws, "Proto_135", ("n", None, "d"), "d"),
            ),
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-135",
    )
    protos_135 = ws._node_hypotheses[asm_135.hypothesis_id]["proto_forms_by_concept"]
    # ALL THREE target concepts MUST be reconstructed at Proto_135 (not None!) AND source concepts preserved!
    assert protos_135["CONCEPT_029"] == ("kʰ", "e", "tʃ")
    assert protos_135["CONCEPT_062"] == ("kʰ", "e", "tʃ")
    assert protos_135["CONCEPT_063"] == ("ʔ", "a", "n", "e", "r", "a", "k")
    assert protos_135["CONCEPT_025"] == ("ʔ", "a", "n", "e", "r", "a", "k")
    assert protos_135["CONCEPT_068"] == ("t", "u", "d")
    assert protos_135["CONCEPT_033"] == ("t", "u", "d")

    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Proto_135 proto-lexicon with target-concept shifts preserved.",
            node_id="Proto_135",
            hypothesis_id=asm_135.hypothesis_id,
        ),
        ws,
        "cm-135",
    )

    asm_24 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Proto_24", detail=AssemblyDetail.FULL),
        ws,
        "asm-24",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Proto_24 proto-lexicon.",
            node_id="Proto_24",
            hypothesis_id=asm_24.hypothesis_id,
        ),
        ws,
        "cm-24",
    )

    # Assemble Root: source concepts reconstruct cleanly, while target concepts MUST NOT be polluted with Proto_135's shifted etyma!
    asm_root = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_witness_child_id="Proto_24",
            shared_claims=(
                _claim_for_reflexes(ws, "Root", ("kʰ", "k"), "k"),
            ),
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-root",
    )
    protos_root = ws._node_hypotheses[asm_root.hypothesis_id]["proto_forms_by_concept"]
    assert protos_root["CONCEPT_062"] == ("k", "e", "tʃ")
    assert protos_root["CONCEPT_025"] == ("ʔ", "a", "n", "e", "r", "a", "k")
    assert protos_root["CONCEPT_033"] == ("t", "u", "d")
    assert "CONCEPT_029" not in protos_root
    assert "CONCEPT_063" not in protos_root
    assert "CONCEPT_068" not in protos_root


def test_fix_a_total_replacement_shift_recovers_both_clade_target_and_root_source() -> None:
    """Total replacement shift (Proto_135 moves C062->C029 & innovates bubu in C062): Proto_135[C029] AND Root[C062] BOTH recover!"""
    rows: dict[str, dict[str, tuple[str, ...]]] = {
        "CONCEPT_001": {
            "L01": ("p", "a", "t", "a"),
            "L02": ("p", "a", "t", "a"),
            "L03": ("p", "a", "t", "a"),
            "L04": ("p", "a", "t", "a"),
            "L05": ("p", "a", "t", "a"),
        },
        "CONCEPT_002": {
            "L01": ("kʰ", "a", "l", "a"),
            "L02": ("k", "a", "l", "a"),
            "L03": ("kʰ", "a", "l", "a"),
            "L04": ("k", "a", "l", "a"),
            "L05": ("kʰ", "a", "l", "a"),
        },
        # Total replacement: Proto_135 replaced C062 with 'bubu' and shifted *ketʃ -> *kʰetʃ into C029!
        "CONCEPT_062": {
            "L01": ("b", "u", "b", "u"),
            "L02": ("k", "e", "tʃ"),
            "L03": ("b", "u", "b", "u"),
            "L04": ("k", "e", "tʃ"),
            "L05": ("b", "u", "b", "u"),
        },
        "CONCEPT_029": {
            "L01": ("kʰ", "e", "tsʰ"),
            "L02": ("w", "a", "p", "i"),
            "L03": ("kʰ", "e", "tʃ"),
            "L04": ("w", "a", "p", "i"),
            "L05": ("kʰ", "e", "tʃ"),
        },
    }
    concepts, forms = _mk_forms(rows)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix_a_total_repl",
            taxa=tuple(TaxonSpec(taxon_id=f"L0{i}") for i in range(1, 6)),
            concept_ids=concepts,
            forms=forms,
        )
    )

    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_135(L01, L03, L05) sharing k > kʰ.",
            parent_id="Root",
            children=("L01", "L03", "L05"),
            proposed_node_id="Proto_135",
        ),
        ws,
        "p-135",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_24(L02, L04) sister clade.",
            parent_id="Root",
            children=("L02", "L04"),
            proposed_node_id="Proto_24",
        ),
        ws,
        "p-24",
    )

    link_semantic_shift(
        ws,
        rationale="Link total replacement shift CONCEPT_062 -> CONCEPT_029 on Root->Proto_135.",
        source_concept_id="CONCEPT_062",
        target_concept_id="CONCEPT_029",
        linked_form_ids=(
            "F_L02_CONCEPT_062_01",
            "F_L04_CONCEPT_062_01",
            "F_L01_CONCEPT_029_01",
            "F_L03_CONCEPT_029_01",
            "F_L05_CONCEPT_029_01",
        ),
        root_concept_candidates=("CONCEPT_062", "CONCEPT_029"),
        preferred_root_concept_id="CONCEPT_062",
    )

    asm_135 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_135",
            residue_witness_child_id="L05",
            shared_claims=(
                _claim_for_reflexes(ws, "Proto_135", ("tsʰ", "tʃ", "tʃ"), "tʃ"),
            ),
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-135",
    )
    protos_135 = ws._node_hypotheses[asm_135.hypothesis_id]["proto_forms_by_concept"]
    assert protos_135["CONCEPT_029"] == ("kʰ", "e", "tʃ")
    assert protos_135["CONCEPT_062"] == ("b", "u", "b", "u")
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Proto_135 with shifted C029 *kʰetʃ and innovated C062 *bubu.",
            node_id="Proto_135",
            hypothesis_id=asm_135.hypothesis_id,
        ),
        ws,
        "cm-135",
    )

    asm_24 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Proto_24", detail=AssemblyDetail.FULL),
        ws,
        "asm-24",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Proto_24 retaining C062 *ketʃ and C029 *wapi.",
            node_id="Proto_24",
            hypothesis_id=asm_24.hypothesis_id,
        ),
        ws,
        "cm-24",
    )

    # Root MUST recover CONCEPT_062 = *ketʃ across Proto_24[C062] + Proto_135[C029],
    # AND MUST NOT pollute CONCEPT_029!
    asm_root = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_witness_child_id="Proto_24",
            shared_claims=(
                _claim_for_reflexes(ws, "Root", ("kʰ", "k"), "k"),
            ),
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-root",
    )
    protos_root = ws._node_hypotheses[asm_root.hypothesis_id]["proto_forms_by_concept"]
    assert protos_root["CONCEPT_062"] == ("k", "e", "tʃ")
    assert "CONCEPT_029" not in protos_root


def test_fix_a_and_b_nested_subclade_shift_composition() -> None:
    """Fix A + Fix B compose on nested Root -> (Proto_135(Proto_13(L01, L03), L05), Proto_24(L02, L04)):
    s13 (L03=ʔanerax, L05=ʔanerak in C063) & s6 (L01=tʰun, L05=tud in C068) recover at BOTH Proto_13 & Proto_135."""
    rows: dict[str, dict[str, tuple[str, ...]]] = {
        "CONCEPT_001": {
            "L01": ("p", "a", "t", "a"),
            "L02": ("p", "a", "t", "a"),
            "L03": ("p", "a", "t", "a"),
            "L04": ("p", "a", "t", "a"),
            "L05": ("p", "a", "t", "a"),
        },
        "CONCEPT_025": {
            "L01": ("ʔ", "a", "n", "e", "r", "a", "k"),
            "L02": ("ʔ", "a", "n", "e", "r", "a", "k"),
            "L03": ("ʔ", "a", "n", "e", "r", "a", "x"),
            "L04": ("ʔ", "a", "n", "e", "r", "a", "k"),
            "L05": ("ʔ", "a", "n", "e", "r", "a", "k"),
        },
        "CONCEPT_063": {
            "L01": ("m", "o", "m", "o"),
            "L02": ("d", "u", "l", "i"),
            "L03": ("ʔ", "a", "n", "e", "r", "a", "x"),
            "L04": ("d", "u", "l", "i"),
            "L05": ("ʔ", "a", "n", "e", "r", "a", "k"),
        },
        "CONCEPT_033": {
            "L01": ("tʰ", "u", "n"),
            "L02": ("t", "u", "d"),
            "L03": ("t", "u", "d"),
            "L04": ("t", "u", "d"),
            "L05": ("t", "u", "d"),
        },
        "CONCEPT_068": {
            "L01": ("tʰ", "u", "n"),
            "L02": ("m", "a", "l", "u"),
            "L03": ("p", "a", "k", "i"),
            "L04": ("m", "a", "l", "u"),
            "L05": ("t", "u", "d"),
        },
    }
    concepts, forms = _mk_forms(rows)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix_ab_nested_shifts",
            taxa=tuple(TaxonSpec(taxon_id=f"L0{i}") for i in range(1, 6)),
            concept_ids=concepts,
            forms=forms,
        )
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_135(L01, L03, L05).",
            parent_id="Root",
            children=("L01", "L03", "L05"),
            proposed_node_id="Proto_135",
        ),
        ws,
        "p-135",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose nested Proto_13(L01, L03) under Proto_135.",
            parent_id="Proto_135",
            children=("L01", "L03"),
            proposed_node_id="Proto_13",
        ),
        ws,
        "p-13",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_24(L02, L04).",
            parent_id="Root",
            children=("L02", "L04"),
            proposed_node_id="Proto_24",
        ),
        ws,
        "p-24",
    )
    link_semantic_shift(
        ws,
        rationale="Link s13 CONCEPT_025 <-> CONCEPT_063.",
        source_concept_id="CONCEPT_025",
        target_concept_id="CONCEPT_063",
        linked_form_ids=("F_L02_CONCEPT_025_01", "F_L04_CONCEPT_025_01", "F_L03_CONCEPT_063_01", "F_L05_CONCEPT_063_01"),
        root_concept_candidates=("CONCEPT_025", "CONCEPT_063"),
        preferred_root_concept_id="CONCEPT_025",
    )
    link_semantic_shift(
        ws,
        rationale="Link s6 CONCEPT_033 -> CONCEPT_068.",
        source_concept_id="CONCEPT_033",
        target_concept_id="CONCEPT_068",
        linked_form_ids=("F_L02_CONCEPT_033_01", "F_L04_CONCEPT_033_01", "F_L01_CONCEPT_068_01", "F_L05_CONCEPT_068_01"),
        root_concept_candidates=("CONCEPT_033", "CONCEPT_068"),
        preferred_root_concept_id="CONCEPT_033",
    )

    # At Proto_13(L01, L03): L03:C063 is corroborated in C063 by outgroup L05:C063,
    # and L01:C068 is corroborated in C068 by outgroup L05:C068!
    asm_13 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Proto_13", detail=AssemblyDetail.FULL),
        ws,
        "asm-13",
    )
    protos_13 = ws._node_hypotheses[asm_13.hypothesis_id]["proto_forms_by_concept"]
    assert protos_13["CONCEPT_063"] == ("ʔ", "a", "n", "e", "r", "a", "x")
    assert protos_13["CONCEPT_068"] == ("tʰ", "u", "n")
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Proto_13 with outgroup-corroborated shifted target concepts.",
            node_id="Proto_13",
            hypothesis_id=asm_13.hypothesis_id,
        ),
        ws,
        "cm-13",
    )

    # At Proto_135(Proto_13, L05): Proto_13 + L05 align directly on C063 and C068!
    asm_135 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_135",
            residue_witness_child_id="L05",
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-135",
    )
    protos_135 = ws._node_hypotheses[asm_135.hypothesis_id]["proto_forms_by_concept"]
    assert protos_135["CONCEPT_063"] == ("ʔ", "a", "n", "e", "r", "a", "k")
    assert protos_135["CONCEPT_068"] == ("t", "u", "d")


# =============================================================================
# FIX B: Outgroup-corroborated 1-child assembly & top-down ancestor-descendant pass-through
# =============================================================================


def _build_nested_proto135_workspace() -> FamilyWorkspace:
    """Build Root -> (Proto_135(Proto_13(L01, L03), L05), Proto_24(L02, L04)) modeling Run #10 CONCEPT_014."""
    rows: dict[str, dict[str, tuple[str, ...]]] = {
        "CONCEPT_001": {
            "L01": ("p", "a", "t", "a"),
            "L02": ("p", "a", "t", "a"),
            "L03": ("p", "a", "t", "a"),
            "L04": ("p", "a", "t", "a"),
            "L05": ("p", "a", "t", "a"),
        },
        "CONCEPT_002": {
            "L01": ("m", "o", "l", "u"),
            "L02": ("m", "o", "l", "u"),
            "L03": ("m", "o", "l", "u"),
            "L04": ("m", "o", "l", "u"),
            "L05": ("m", "o", "l", "u"),
        },
        "CONCEPT_003": {
            "L01": ("s", "e", "r", "i"),
            "L02": ("s", "e", "r", "i"),
            "L03": ("s", "e", "r", "i"),
            "L04": ("s", "e", "r", "i"),
            "L05": ("s", "e", "r", "i"),
        },
        "CONCEPT_004": {
            "L01": ("kʰ", "a", "n", "a"),
            "L02": ("k", "a", "n", "a"),
            "L03": ("kʰ", "a", "n", "a"),
            "L04": ("k", "a", "n", "a"),
            "L05": ("kʰ", "a", "n", "a"),
        },
        # Run #10 CONCEPT_014: L01=lahuji, L03=lahuje, L05=ugin (coined), L02=lahuji, L04=lhudʒ
        "CONCEPT_014": {
            "L01": ("l", "a", "h", "u", "j", "i"),
            "L02": ("l", "a", "h", "u", "j", "i"),
            "L03": ("l", "a", "h", "u", "j", "e"),
            "L04": ("l", "h", "u", "dʒ"),
            "L05": ("u", "g", "i", "n"),
        },
        # Uncorroborated single-child innovations inside Proto_135 (MUST stay None at Proto_135!)
        "CONCEPT_015": {
            "L01": ("b", "i", "m", "a"),
            "L02": ("w", "o", "t", "o"),
            "L03": ("b", "i", "m", "a"),
            "L04": ("w", "o", "t", "o"),
            "L05": ("z", "o", "k", "u"),
        },
        # Rule-bearing pass-through: Root *kala --(Root->Proto_135: k>kʰ/#_)--> *kʰala -> Proto_13 *kʰala, L05 coined momo
        "CONCEPT_016": {
            "L01": ("kʰ", "a", "l", "a"),
            "L02": ("k", "a", "l", "a"),
            "L03": ("kʰ", "a", "l", "a"),
            "L04": ("k", "a", "l", "a"),
            "L05": ("m", "o", "m", "o"),
        },
    }
    concepts, forms = _mk_forms(rows)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix_b_proto135",
            taxa=tuple(TaxonSpec(taxon_id=f"L0{i}") for i in range(1, 6)),
            concept_ids=concepts,
            forms=forms,
        )
    )
    # Cleanly unify CONCEPT_014 cognates (L01, L02, L03, L04) and eject L05 'ugin' as singleton!
    edit_cognate_clusters_tool(
        EditCognateClustersArgs(
            rationale="Merge lahuji/lahuje/lhudʒ cognates in CONCEPT_014.",
            concept_id="CONCEPT_014",
            action="merge_forms",
            form_ids=(
                "F_L01_CONCEPT_014_01",
                "F_L02_CONCEPT_014_01",
                "F_L03_CONCEPT_014_01",
                "F_L04_CONCEPT_014_01",
            ),
        ),
        ws,
        "m-c14",
    )
    edit_cognate_clusters_tool(
        EditCognateClustersArgs(
            rationale="Merge kʰala/kala cognates in CONCEPT_016.",
            concept_id="CONCEPT_016",
            action="merge_forms",
            form_ids=(
                "F_L01_CONCEPT_016_01",
                "F_L02_CONCEPT_016_01",
                "F_L03_CONCEPT_016_01",
                "F_L04_CONCEPT_016_01",
            ),
        ),
        ws,
        "m-c16",
    )
    for cid, outlier_fid, label in (
        ("CONCEPT_014", "F_L05_CONCEPT_014_01", "ugin"),
        ("CONCEPT_016", "F_L05_CONCEPT_016_01", "momo"),
    ):
        cg_out = next(
            (c for c in ws.current_snapshot.cognate_clusters.values() if outlier_fid in c.form_ids),
            None,
        )
        if cg_out is not None and len(cg_out.form_ids) > 1:
            edit_cognate_clusters_tool(
                EditCognateClustersArgs(
                    rationale=f"Eject non-cognate L05 {label!r} singleton in {cid}.",
                    concept_id=cid,
                    action="eject_false_cognate",
                    form_ids=(outlier_fid,),
                ),
                ws,
                f"e-{cid}",
            )

    # Build nested topology Root -> (Proto_135(Proto_13(L01, L03), L05), Proto_24(L02, L04))
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_135(L01, L03, L05).",
            parent_id="Root",
            children=("L01", "L03", "L05"),
            proposed_node_id="Proto_135",
        ),
        ws,
        "p-135",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose nested Proto_13(L01, L03) under Proto_135.",
            parent_id="Proto_135",
            children=("L01", "L03"),
            proposed_node_id="Proto_13",
        ),
        ws,
        "p-13",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_24(L02, L04).",
            parent_id="Root",
            children=("L02", "L04"),
            proposed_node_id="Proto_24",
        ),
        ws,
        "p-24",
    )
    return ws


def test_fix_b_bottom_up_outgroup_corroboration_and_singleton_exclusion() -> None:
    """Bottom-up assembly at Proto_135 recovers CONCEPT_014 *lahuji via outgroups L02/L04 while excluding L05 ugin & uncorroborated coinages."""
    ws = _build_nested_proto135_workspace()

    # Commit Proto_13 first (pure bottom-up: Root is NOT committed yet!)
    asm_13 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_13",
            residue_witness_child_id="L01",
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-13",
    )
    assert ws._node_hypotheses[asm_13.hypothesis_id]["proto_forms_by_concept"]["CONCEPT_014"] == (
        "l", "a", "h", "u", "j", "i"
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Proto_13 proto-lexicon bottom-up.",
            node_id="Proto_13",
            hypothesis_id=asm_13.hypothesis_id,
        ),
        ws,
        "cm-13",
    )

    # survey_node_dossier(Proto_135) surfaces outgroup-corroborated single-child concepts!
    dos_135 = survey_node_dossier(SurveyNodeDossierArgs(node_id="Proto_135"), ws, "dos-135")
    assert any(
        "outgroup_corroborated_single_child" in alert and "CONCEPT_014" in alert
        for alert in dos_135.structural_alerts
    )

    # test_proto_assembly(Proto_135) recovers CONCEPT_014 *lahuji & CONCEPT_016 *kʰala bottom-up,
    # NEVER promotes L05 'ugin'/'momo', and leaves uncorroborated CONCEPT_015 (bima vs zoku vs woto) excluded!
    asm_135 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Proto_135", detail=AssemblyDetail.FULL),
        ws,
        "asm-135",
    )
    protos_135 = ws._node_hypotheses[asm_135.hypothesis_id]["proto_forms_by_concept"]
    assert protos_135["CONCEPT_014"] == ("l", "a", "h", "u", "j", "i")
    assert protos_135["CONCEPT_016"] == ("kʰ", "a", "l", "a")
    assert "CONCEPT_015" not in protos_135


def test_fix_b_top_down_ancestor_descendant_passthrough_on_commit_and_finalize(
    tmp_path: Path,
) -> None:
    """Root(*lahuji) -> Proto_135(None) -> {Proto_13(*lahuji), L05(ugin)} backfills Proto_135 on commit & finalize."""
    ws = _build_nested_proto135_workspace()

    # Add Root->Proto_135 rule k > kʰ / #_ (so CONCEPT_016 passes through as *kʰala, NOT *kala!)
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Register initial velar aspiration k > kʰ / #_ on Root->Proto_135.",
            parent_id="Root",
            child_id="Proto_135",
            action="append",
            rules=(
                {
                    "rationale": "Proto_135 aspirates word-initial *k.",
                    "rule_id": "K_ASP",
                    "dsl": "k > kʰ / # _",
                },
            ),
        ),
        ws,
        "r-k-asp",
    )

    # Seed committed proto-lexicons simulating a pre-existing workspace where Proto_135 has None for C014 & C016!
    base_core_135 = {
        "CONCEPT_001": ("p", "a", "t", "a"),
        "CONCEPT_002": ("m", "o", "l", "u"),
        "CONCEPT_003": ("s", "e", "r", "i"),
        "CONCEPT_004": ("kʰ", "a", "n", "a"),
    }
    base_core_24 = {
        "CONCEPT_001": ("p", "a", "t", "a"),
        "CONCEPT_002": ("m", "o", "l", "u"),
        "CONCEPT_003": ("s", "e", "r", "i"),
        "CONCEPT_004": ("k", "a", "n", "a"),
    }
    proto13_forms = {
        **base_core_135,
        "CONCEPT_014": ("l", "a", "h", "u", "j", "i"),
        "CONCEPT_015": ("b", "i", "m", "a"),
        "CONCEPT_016": ("kʰ", "a", "l", "a"),
    }
    proto24_forms = {
        **base_core_24,
        "CONCEPT_014": ("l", "a", "h", "u", "j", "i"),
        "CONCEPT_015": ("w", "o", "t", "o"),
        "CONCEPT_016": ("k", "a", "l", "a"),
    }
    # Deliberately OMIT CONCEPT_014 and CONCEPT_016 from Proto_135!
    proto135_partial = dict(base_core_135)
    root_forms = {
        **base_core_24,
        "CONCEPT_014": ("l", "a", "h", "u", "j", "i"),
        "CONCEPT_016": ("k", "a", "l", "a"),
        # Also include a concept in Root whose Proto_135 descendants ALL replaced it -> MUST NOT backfill!
        "CONCEPT_015": ("w", "o", "t", "o"),
    }

    def _mk_state(nid: str, forms_map: dict[str, tuple[str, ...]], rev: int) -> NodeProtoLexiconState:
        return NodeProtoLexiconState(
            node_id=nid,
            committed_at_rev=rev,
            proto_forms_by_concept=forms_map,
            reconstructed_concept_count=len(forms_map),
            total_target_concepts=6,
            unaccounted_column_rate=0.0,
            status="draft",
        )

    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Seed Proto_13, Proto_24, partial Proto_135 (missing C014/C016), and Root.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Proto_13": _mk_state("Proto_13", proto13_forms, snap.rev + 1),
                "Proto_24": _mk_state("Proto_24", proto24_forms, snap.rev + 1),
                "Proto_135": _mk_state("Proto_135", proto135_partial, snap.rev + 1),
                "Root": _mk_state("Root", root_forms, snap.rev + 1),
            }
        },
    )
    assert "CONCEPT_014" not in ws.current_snapshot.node_proto_lexicons["Proto_135"].proto_forms_by_concept
    assert "CONCEPT_016" not in ws.current_snapshot.node_proto_lexicons["Proto_135"].proto_forms_by_concept

    # 1. Direct backfill helper verification
    backfilled, filled_triples = backfill_ancestor_descendant_proto_gaps(
        ws, ws.current_snapshot.node_proto_lexicons
    )
    bf_135 = backfilled["Proto_135"].proto_forms_by_concept
    assert bf_135["CONCEPT_014"] == ("l", "a", "h", "u", "j", "i")
    assert bf_135["CONCEPT_016"] == ("kʰ", "a", "l", "a")
    assert "CONCEPT_015" not in bf_135
    assert ("Proto_135", "CONCEPT_014", ("l", "a", "h", "u", "j", "i")) in filled_triples

    # 2. End-to-end finalize_reconstruction backfills Proto_135 into workspace AND synthphylo_submission.json!
    # Give Proto_135->Proto_13 a non-vacuous rule (or dissolve Proto_13? Keep Proto_13 with a non-vacuous
    # rule, wait: Proto_13 has no rules so mark Proto_13 origin='human_steered' for clean finalize test).
    ws.commit_mutation(
        "propose_clade",
        "Mark Proto_13 human_steered so finalize_reconstruction completes cleanly while testing backfill.",
        lambda snap, _alloc: {
            "nodes": {
                **snap.nodes,
                "Proto_13": snap.nodes["Proto_13"].model_copy(update={"origin": "human_steered"}),
            }
        },
    )
    ctx = FamilySessionContext(
        ws,
        thresholds=compute_compaction_thresholds(),
        run_dir=tmp_path,
    )
    fin = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="Finalize family reconstruction verifying top-down Dollo pass-through backfill.",
        ),
        ctx,
        "fin-bf",
    )
    assert fin.accepted is True, fin.summary
    final_135 = ws.current_snapshot.node_proto_lexicons["Proto_135"].proto_forms_by_concept
    assert final_135["CONCEPT_014"] == ("l", "a", "h", "u", "j", "i")
    assert final_135["CONCEPT_016"] == ("kʰ", "a", "l", "a")
    assert "CONCEPT_015" not in final_135

    sub_path = tmp_path / "synthphylo_submission.json"
    assert sub_path.exists()
    sub = SynthPhyloRunSubmission.model_validate_json(sub_path.read_text(encoding="utf-8"))
    assert sub.node_proto_forms["Proto_135"]["CONCEPT_014"] == ("l", "a", "h", "u", "j", "i")
    assert sub.node_proto_forms["Proto_135"]["CONCEPT_016"] == ("kʰ", "a", "l", "a")

    # 3. Also verify commit_node_proto_lexicon(Root) triggers top-down backfill automatically!
    ws2 = _build_nested_proto135_workspace()
    ws2.commit_mutation(
        "commit_node_proto_lexicon",
        "Seed Proto_13, Proto_24, and partial Proto_135 missing CONCEPT_014.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Proto_13": _mk_state("Proto_13", proto13_forms, snap.rev + 1),
                "Proto_24": _mk_state("Proto_24", proto24_forms, snap.rev + 1),
                "Proto_135": _mk_state("Proto_135", proto135_partial, snap.rev + 1),
            }
        },
    )
    asm_root = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_witness_child_id="Proto_24",
            detail=AssemblyDetail.FULL,
        ),
        ws2,
        "asm-root-bf",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Root to trigger automatic top-down ancestor-descendant backfill into Proto_135.",
            node_id="Root",
            hypothesis_id=asm_root.hypothesis_id,
        ),
        ws2,
        "cm-root-bf",
    )
    assert ws2.current_snapshot.node_proto_lexicons["Proto_135"].proto_forms_by_concept["CONCEPT_014"] == (
        "l", "a", "h", "u", "j", "i"
    )


# =============================================================================
# FIX C: Outlier truncation guard & high unaccounted / remaining stub advisories
# =============================================================================


def test_fix_c_outlier_truncation_guard_rescues_all_three_forensic_triples() -> None:
    """Un-ejected non-cognate singletons (ugin, bolu, tʃonimu) MUST NOT collapse top1 to 1-segment stubs."""
    rows: dict[str, dict[str, tuple[str, ...]]] = {
        # Regular 3-way cognates defining L01's regular shifts (t>ð, k>gʰ, tʃ>tsʰ) and L03's i>e
        "C001": {
            "L01": ("p", "a", "ð", "a"),
            "L03": ("p", "a", "t", "a"),
            "L05": ("p", "a", "t", "a"),
        },
        "C002": {
            "L01": ("m", "a", "gʰ", "a"),
            "L03": ("m", "a", "k", "a"),
            "L05": ("m", "a", "k", "a"),
        },
        "C003": {
            "L01": ("n", "o", "tsʰ"),
            "L03": ("n", "o", "tʃ"),
            "L05": ("n", "o", "tʃ"),
        },
        "C004": {
            "L01": ("s", "a", "m", "i"),
            "L03": ("s", "a", "m", "e"),
            "L05": ("s", "a", "m", "i"),
        },
        # Three Run #8 / Run #9 forensic triples where L05 is a non-cognate singleton left un-ejected!
        "C014": {
            "L01": ("l", "a", "h", "u", "j", "i"),
            "L03": ("l", "a", "h", "u", "j", "e"),
            "L05": ("u", "g", "i", "n"),
        },
        "C034": {
            "L01": ("ʔ", "i", "ð", "u", "gʰ", "a"),
            "L03": ("ʔ", "i", "t", "u", "k", "a"),
            "L05": ("b", "o", "l", "u"),
        },
        "C029": {
            "L01": ("kʰ", "e", "tsʰ"),
            "L03": ("kʰ", "e", "tʃ"),
            "L05": ("tʃ", "o", "n", "i", "m", "u"),
        },
    }
    concepts, forms = _mk_forms(rows)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix_c_outliers",
            taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L03"), TaxonSpec(taxon_id="L05")),
            concept_ids=concepts,
            forms=forms,
        )
    )
    # Force all 3 witnesses into a single cluster for C014, C034, C029 (modeling un-ejected singletons!)
    for cid in ("C014", "C034", "C029"):
        edit_cognate_clusters_tool(
            EditCognateClustersArgs(
                rationale=f"Force all 3 witnesses into one un-split cluster on {cid} to reproduce stub collapse.",
                concept_id=cid,
                action="merge_forms",
                form_ids=(f"F_L01_{cid}_01", f"F_L03_{cid}_01", f"F_L05_{cid}_01"),
            ),
            ws,
            f"merge-{cid}",
        )

    # Assemble with residue_policy='drop' + regular shared_claims (exact Run #8/#9 stub-collapse trigger!)
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_policy="drop",
            shared_claims=(
                _claim_for_reflexes(ws, "Root", ("ð", "t", "t"), "t"),
                _claim_for_reflexes(ws, "Root", ("gʰ", "k", "k"), "k"),
                _claim_for_reflexes(ws, "Root", ("tsʰ", "tʃ", "tʃ"), "tʃ"),
                _claim_for_reflexes(ws, "Root", ("i", "e", "i"), "i"),
            ),
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-drop",
    )
    protos = ws._node_hypotheses[asm.hypothesis_id]["proto_forms_by_concept"]
    assert protos["C014"] == ("l", "a", "h", "u", "j", "i")
    assert protos["C034"] == ("ʔ", "i", "t", "u", "k", "a")
    assert protos["C029"] == ("kʰ", "e", "tʃ")

    # Advisories MUST name the excluded divergent witness 'L05' and suggest edit_cognate_clusters!
    for cid in ("C014", "C034", "C029"):
        assert any(
            "outlier_truncation_guard" in adv
            and cid in adv
            and "'L05'" in adv
            and "edit_cognate_clusters" in adv
            for adv in asm.advisories
        ), f"Missing outlier_truncation_guard advisory for {cid}: {asm.advisories}"

    # Also test default residue_policy='retain_from_witness' when residue_witness_child_id IS the outlier 'L05'!
    asm_ret = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_policy="retain_from_witness",
            residue_witness_child_id="L05",
            shared_claims=(
                _claim_for_reflexes(ws, "Root", ("ð", "t", "t"), "t"),
                _claim_for_reflexes(ws, "Root", ("gʰ", "k", "k"), "k"),
                _claim_for_reflexes(ws, "Root", ("tsʰ", "tʃ", "tʃ"), "tʃ"),
                _claim_for_reflexes(ws, "Root", ("i", "e", "i"), "i"),
            ),
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-retain-outlier-witness",
    )
    protos_ret = ws._node_hypotheses[asm_ret.hypothesis_id]["proto_forms_by_concept"]
    assert protos_ret["C014"] == ("l", "a", "h", "u", "j", "i")
    assert protos_ret["C034"] == ("ʔ", "i", "t", "u", "k", "a")
    assert protos_ret["C029"] == ("kʰ", "e", "tʃ")
    for cid in ("C014", "C034", "C029"):
        assert any(
            "outlier_truncation_guard" in adv and cid in adv and "'L05'" in adv
            for adv in asm_ret.advisories
        )


def test_fix_c_high_unaccounted_rate_and_remaining_stub_advisories() -> None:
    """unaccounted_column_rate > 0.22 and remaining 1-segment stubs MUST emit actionable advisories."""
    rows: dict[str, dict[str, tuple[str, ...]]] = {
        # 2-child node where 3 out of 4 columns disagree on every word (unaccounted rate ~ 0.75 > 0.22)
        # and residue_policy='drop' leaves 1-segment stubs against 4-segment witnesses!
        "C001": {"L02": ("p", "a", "t", "a"), "L04": ("p", "o", "s", "u")},
        "C002": {"L02": ("k", "a", "n", "a"), "L04": ("k", "o", "ŋ", "u")},
        "C003": {"L02": ("m", "i", "l", "a"), "L04": ("m", "e", "r", "u")},
        "C004": {"L02": ("s", "u", "p", "i"), "L04": ("s", "o", "f", "e")},
    }
    concepts, forms = _mk_forms(rows)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix_c_high_unacc",
            taxa=(TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L04")),
            concept_ids=concepts,
            forms=forms,
        )
    )
    for cid in concepts:
        edit_cognate_clusters_tool(
            EditCognateClustersArgs(
                rationale=f"Ensure L02 and L04 align together on {cid}.",
                concept_id=cid,
                action="merge_forms",
                form_ids=(f"F_L02_{cid}_01", f"F_L04_{cid}_01"),
            ),
            ws,
            f"m-{cid}",
        )

    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_policy="drop",
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-unacc",
    )
    assert asm.unaccounted_column_rate > 0.22
    assert any("high_unaccounted_column_rate" in adv for adv in asm.advisories)
    assert any("stub_truncation_warning" in adv for adv in asm.advisories)


# =============================================================================
# FIX D: Attempt-#2 measurable improvement guard & zero-innovation subclade critic
# =============================================================================


def _build_imperfect_finalize_workspace(matching_count: int = 3) -> FamilyWorkspace:
    """Build Root(A, B, C) where Root->A has matching_count/10 exact matches and B/C match 10/10."""
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    stems = (
        ("p", "a", "t", "a"),
        ("k", "a", "n", "a"),
        ("m", "o", "l", "u"),
        ("s", "e", "r", "i"),
        ("t", "u", "p", "a"),
        ("n", "a", "k", "i"),
        ("l", "o", "p", "u"),
        ("r", "a", "s", "e"),
        ("b", "u", "m", "i"),
        ("d", "e", "n", "a"),
    )
    forms: list[InputForm] = []
    root_protos: dict[str, tuple[str, ...]] = {}
    for idx, (cid, stem) in enumerate(zip(concepts, stems, strict=True)):
        root_protos[cid] = stem
        if idx < matching_count:
            a_segs = stem
        elif idx == matching_count:
            # One single fixable sound change (p > f / #_ or t > s / #_) on concept #matching_count!
            a_segs = ("x", *stem[1:])
        else:
            a_segs = ("q", "o", "z", "u")
        forms.append(InputForm(form_id=f"A:{cid}:1", taxon_id="A", concept_id=cid, segments=a_segs))
        forms.append(InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=stem))
        forms.append(InputForm(form_id=f"C:{cid}:1", taxon_id="C", concept_id=cid, segments=stem))

    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id=f"fix_d1_{matching_count}",
            taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B"), TaxonSpec(taxon_id="C")),
            concept_ids=concepts,
            forms=tuple(forms),
        )
    )
    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Commit Root proto-lexicon for Attempt-#2 guard testing.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": NodeProtoLexiconState(
                    node_id="Root",
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept=root_protos,
                    reconstructed_concept_count=len(root_protos),
                    total_target_concepts=len(concepts),
                    unaccounted_column_rate=0.0,
                    status="verified",
                )
            }
        },
    )
    return ws


def test_fix_d1_finalize_attempt2_requires_improvement_and_attempt3_prevents_deadlock() -> None:
    """Attempt #2 keeps unimproved <0.50 branch blocking, accepts when improved, and Attempt #3 avoids deadlock."""
    # Case 1: Zero improvement between Attempt #1 and Attempt #2 (Helium Run #9 test-and-revert scenario)
    ws_noop = _build_imperfect_finalize_workspace(matching_count=3)
    ctx_noop = FamilySessionContext(ws_noop, thresholds=compute_compaction_thresholds())

    fin1 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #1 on unimproved Root->A (0.30 exact match)."),
        ctx_noop,
        "fin-1",
    )
    assert fin1.accepted is False
    assert [f.subject_id for f in fin1.blocking_defects] == ["Root->A"]
    assert ctx_noop.finalize_rejection_count == 1
    assert getattr(ctx_noop, "last_finalize_branch_exact_rates") == {"Root->A": 0.3}

    # Attempt #2 with ZERO improvement on Root->A -> MUST STAY BLOCKING!
    fin2 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #2 after reverting rule with identical 0.30 exact match."),
        ctx_noop,
        "fin-2",
    )
    assert fin2.accepted is False
    assert [f.subject_id for f in fin2.blocking_defects] == ["Root->A"]
    assert "Attempt #2 kept" in fin2.summary
    assert ctx_noop.finalize_rejection_count == 2

    # Attempt #3 (prior_rejections == 2) -> MUST downgrade to advisory & finalize (no infinite deadlock!)
    fin3 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #3 finalizing irreducible empirical residuals as advisory."),
        ctx_noop,
        "fin-3",
    )
    assert fin3.accepted is True
    assert fin3.status == "finalized"
    assert fin3.blocking_defects == ()
    assert any(
        f.subject_id == "Root->A" and f.severity == "advisory"
        for f in fin3.advisory_warnings
    )

    # Case 2: Measurable improvement (0.30 -> 0.40, residuals 7 -> 6) allows Attempt #2 downgrade & convergence!
    ws_imp = _build_imperfect_finalize_workspace(matching_count=3)
    ctx_imp = FamilySessionContext(ws_imp, thresholds=compute_compaction_thresholds())
    imp1 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #1 before genuine rule improvement on Root->A."),
        ctx_imp,
        "imp-1",
    )
    assert imp1.accepted is False
    assert ctx_imp.finalize_rejection_count == 1

    # Add a genuine rule fixing C004 (s > x / #_) -> raises Root->A from 3/10 (0.30) to 4/10 (0.40)!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add genuine sound change s > x / #_ improving Root->A from 0.30 to 0.40.",
            parent_id="Root",
            child_id="A",
            action="append",
            rules=(
                {
                    "rationale": "Fixes C004 s > x initially.",
                    "rule_id": "S_TO_X",
                    "dsl": "s > x / # _",
                },
            ),
        ),
        ws_imp,
        "add-s-to-x",
    )
    imp2 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #2 after genuine improvement (0.30 -> 0.40, residuals 7 -> 6)."),
        ctx_imp,
        "imp-2",
    )
    assert imp2.accepted is True, imp2.summary
    assert imp2.status == "finalized"
    assert imp2.blocking_defects == ()
    assert any(
        f.subject_id == "Root->A" and f.severity == "advisory"
        for f in imp2.advisory_warnings
    )


def test_fix_d2_zero_innovation_subclade_critic_nested_vs_basal_vs_single_rule() -> None:
    """Verify R07 critic Check 5d across nested 0-rule (blocking), nested 1-rule (advisory), and basal 0-rule (advisory)."""
    assert len(ALL_SUBSTANCE_V2_CHECKS) == 7

    rows: dict[str, dict[str, tuple[str, ...]]] = {
        "C001": {
            "L01": ("p", "a", "t", "a"),
            "L02": ("p", "a", "t", "a"),
            "L03": ("p", "a", "t", "a"),
            "L04": ("f", "a", "t", "a"),
            "L05": ("f", "a", "t", "a"),
        },
        "C002": {
            "L01": ("k", "a", "n", "a"),
            "L02": ("k", "a", "n", "a"),
            "L03": ("k", "a", "n", "a"),
            "L04": ("k", "a", "n", "a"),
            "L05": ("k", "a", "n", "a"),
        },
        "C003": {
            "L01": ("m", "o", "l", "u"),
            "L02": ("m", "o", "l", "u"),
            "L03": ("m", "o", "l", "u"),
            "L04": ("m", "o", "l", "u"),
            "L05": ("m", "o", "l", "u"),
        },
        "C004": {
            "L01": ("s", "e", "r", "i"),
            "L02": ("s", "e", "r", "i"),
            "L03": ("s", "e", "r", "i"),
            "L04": ("s", "e", "r", "i"),
            "L05": ("s", "e", "r", "i"),
        },
    }
    concepts, forms = _mk_forms(rows)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix_d2_subclade_critic",
            taxa=tuple(TaxonSpec(taxon_id=f"L0{i}") for i in range(1, 6)),
            concept_ids=concepts,
            forms=forms,
        )
    )

    # Root -> (Proto_A(L01, L02, L03), Proto_B(L04, L05))
    # Root -> Proto_B has p > f / #_; Root -> Proto_A has 0 rules (conservative basal complement!)
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose conservative basal clade Proto_A(L01, L02, L03).",
            parent_id="Root",
            children=("L01", "L02", "L03"),
            proposed_node_id="Proto_A",
        ),
        ws,
        "p-a",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose innovative basal clade Proto_B(L04, L05) sharing p > f.",
            parent_id="Root",
            children=("L04", "L05"),
            proposed_node_id="Proto_B",
            defining_rules=(
                {
                    "rationale": "Initial labial lenition p > f in Proto_B.",
                    "rule_id": "P_LEN",
                    "dsl": "p > f / # _",
                },
            ),
        ),
        ws,
        "p-b",
    )

    by_tc = {(f.taxon_id, f.concept_id): f.segments for f in ws.wordlist_input.forms}
    root_protos = {cid: by_tc[("L01", cid)] for cid in concepts}
    proto_a_protos = {cid: by_tc[("L01", cid)] for cid in concepts}
    proto_b_protos = {cid: by_tc[("L04", cid)] for cid in concepts}

    def _mk_lex(nid: str, pmap: dict[str, tuple[str, ...]], rev: int) -> NodeProtoLexiconState:
        return NodeProtoLexiconState(
            node_id=nid,
            committed_at_rev=rev,
            proto_forms_by_concept=pmap,
            reconstructed_concept_count=len(pmap),
            total_target_concepts=len(concepts),
            unaccounted_column_rate=0.0,
            status="verified",
        )

    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Commit Root, Proto_A, and Proto_B proto-lexicons.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": _mk_lex("Root", root_protos, snap.rev + 1),
                "Proto_A": _mk_lex("Proto_A", proto_a_protos, snap.rev + 1),
                "Proto_B": _mk_lex("Proto_B", proto_b_protos, snap.rev + 1),
            }
        },
    )

    # 1. Conservative direct child of Root ('Proto_A' with 0 rules) MUST be advisory ONLY (NEVER blocking!)
    rep_basal = evaluate_real_run_substance_v2(ws)
    assert rep_basal.passed is True
    assert rep_basal.blocking_count == 0
    basal_findings = [
        f for f in rep_basal.findings if f.subject_id == "zero_innovation_basal_clade:Proto_A"
    ]
    assert len(basal_findings) == 1
    assert basal_findings[0].severity == "advisory"
    assert basal_findings[0].evidence["opposite_basal_non_vacuous_rule_count"] == 1

    # 2. Nested agent-proposed subclade under Proto_A with 0 non-vacuous rules -> BLOCKING!
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Speculatively subdivide Proto_A into nested Proto_NorthEast(L01, L02) with 0 rules.",
            parent_id="Proto_A",
            children=("L01", "L02"),
            proposed_node_id="Proto_NorthEast",
        ),
        ws,
        "p-ne",
    )
    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Commit Proto_NorthEast proto-lexicon identical to Proto_A.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                **snap.node_proto_lexicons,
                "Proto_NorthEast": _mk_lex("Proto_NorthEast", proto_a_protos, snap.rev + 1),
            }
        },
    )
    rep_nested_zero = evaluate_real_run_substance_v2(ws)
    assert rep_nested_zero.passed is False
    nested_zero = [
        f
        for f in rep_nested_zero.findings
        if f.subject_id == "zero_innovation_subclade:Proto_NorthEast"
    ]
    assert len(nested_zero) == 1
    assert nested_zero[0].severity == "blocking"
    assert "dissolve_clade" in nested_zero[0].remediation

    # 3. Nested 2-leaf subclade with exactly 1 non-vacuous rule -> non-blocking ADVISORY!
    # Update L01/L02 & Proto_NorthEast so k > q / #_ applies once on Proto_A->Proto_NorthEast.
    proto_ne_shifted = {
        **proto_a_protos,
        "C002": ("q", "a", "n", "a"),
    }
    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Update Proto_NorthEast with one shared shift k > q.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                **snap.node_proto_lexicons,
                "Proto_NorthEast": _mk_lex("Proto_NorthEast", proto_ne_shifted, snap.rev + 1),
            }
        },
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add 1 non-vacuous rule k > q / #_ on Proto_A->Proto_NorthEast.",
            parent_id="Proto_A",
            child_id="Proto_NorthEast",
            action="append",
            rules=(
                {
                    "rationale": "Shared uvularization on Proto_A->Proto_NorthEast.",
                    "rule_id": "K_UVUL",
                    "dsl": "k > q / # _",
                },
            ),
        ),
        ws,
        "r-ne-1",
    )
    rep_nested_one = evaluate_real_run_substance_v2(ws)
    assert not any(
        f.subject_id == "zero_innovation_subclade:Proto_NorthEast"
        for f in rep_nested_one.findings
    )
    single_rule_hits = [
        f
        for f in rep_nested_one.findings
        if f.subject_id == "single_rule_nested_subclade:Proto_NorthEast"
    ]
    assert len(single_rule_hits) == 1
    assert single_rule_hits[0].severity == "advisory"
    assert "test_clade_consistency" in single_rule_hits[0].remediation

    # 4. Nested subclade with ONLY a vacuous 0-application rule still counts as 0 non-vacuous rules -> BLOCKING!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Replace K_UVUL with vacuous 0-application rule z > q / _.",
            parent_id="Proto_A",
            child_id="Proto_NorthEast",
            action="replace",
            target_rule_id="K_UVUL",
            rules=(
                {
                    "rationale": "Vacuous rule matching 0 forms.",
                    "rule_id": "VAC_NE",
                    "dsl": "z > q / _",
                },
            ),
        ),
        ws,
        "r-ne-vac",
    )
    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Restore Proto_NorthEast proto-lexicon matching Proto_A so VAC_NE is vacuous.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                **snap.node_proto_lexicons,
                "Proto_NorthEast": _mk_lex("Proto_NorthEast", proto_a_protos, snap.rev + 1),
            }
        },
    )
    rep_nested_vac = evaluate_real_run_substance_v2(ws)
    assert any(
        f.subject_id == "zero_innovation_subclade:Proto_NorthEast" and f.severity == "blocking"
        for f in rep_nested_vac.findings
    )

    # 5. human_steered nested subclade is exempt from agent_proposed zero-innovation blocking!
    ws.commit_mutation(
        "propose_clade",
        "Mark Proto_NorthEast human_steered to verify exemption.",
        lambda snap, _alloc: {
            "nodes": {
                **snap.nodes,
                "Proto_NorthEast": snap.nodes["Proto_NorthEast"].model_copy(
                    update={"origin": "human_steered"}
                ),
            }
        },
    )
    rep_human = evaluate_real_run_substance_v2(ws)
    assert not any(
        f.subject_id == "zero_innovation_subclade:Proto_NorthEast"
        for f in rep_human.findings
    )
