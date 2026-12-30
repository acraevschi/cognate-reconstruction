"""Regression & historical-checkpoint replay tests for Worker 2 (Assembly, Dossier & Polarize).

Covers all converged `#505` Worker 2 deliverables (`node_assembly_tools.py` & `naturalness.py`):
1. Subclade outgroup deduplication, bounded `+3.0 * og_frac` stem weight, and 3-regime parsimony.
2. `missing:<child>` partial-presence & stress-only filtering + partial-presence claim projection.
3. Highest-conservatism present fallback witness & `WorkspaceTestProtoAssemblyResult` transparency.
4. `naturalness.py` fixes (vowel palatalization gate, non-coda devoicing zeroing, V:->V reduction)
   & context-aware `polarize` with `"Ø"` deletion candidate.
5. Width-1 `"-"` boundary retention & `SurveyNodeDossierResult.boundary_fusion_summary`.
6. Incremental patching (`base_hypothesis_id`) `aligner_kind`/`tie_break_policy` inheritance via
   `model_fields_set` (strictly non-nullable Gemini schema), `drop_concept_overrides`, stale claim
   pruning advisories, and `U*` local-set pruning advisories.
7. `outlier_truncation_guard` winning-component dedup & chaos/no-op cleanup, `unaligned_concept_summary`,
   observer-aware `get_alignments` borrowing/cluster labels, `AssembledConceptPreview.source_kind`,
   and `commit_node_proto_lexicon` post-backfill summary/counts + `status="draft"` on recommit.
8. Read-only in-memory replays against `runs/bench_muse_diverse/run1_v2..run5_v2` checkpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    CommitNodeProtoLexiconArgs,
    SurveyNodeDossierArgs,
    WorkspaceGetAlignmentsArgs,
    WorkspacePolarizeArgs,
    WorkspaceSharedClaimSpec,
    WorkspaceTestProtoAssemblyArgs,
    _outgroup_witnesses_for_node,
    commit_node_proto_lexicon,
    survey_node_dossier,
    workspace_get_alignments,
    workspace_polarize,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.agent.tools.contact_tools import mark_borrowing_tool
from cognate_reconstruction.agent.tools.topology_tools import (
    ProposeCladeArgs,
    propose_clade_tool as propose_clade,
)
from cognate_reconstruction.phonology.naturalness import (
    extract_naturalness_features,
    log_naturalness_prior,
)
from cognate_reconstruction.schemas.contact import MarkBorrowingArgs
from cognate_reconstruction.schemas.inventory import AssemblyDetail
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.traversal.checkpoint import WorkspaceSessionCheckpoint
from cognate_reconstruction.workspace.state import FamilyWorkspace


def _mk_ws(
    dataset_id: str,
    rows: dict[str, dict[str, tuple[str, ...]]],
    *,
    taxa_order: tuple[str, ...] | None = None,
    min_concepts: int = 10,
) -> FamilyWorkspace:
    taxa = taxa_order or tuple(
        sorted({tid for row in rows.values() for tid in row})
    )
    concepts = list(sorted(rows.keys()))
    pad_idx = 1
    while len(concepts) < min_concepts:
        cid = f"C_PAD_{pad_idx:02d}"
        pad_idx += 1
        if cid not in rows:
            concepts.append(cid)
    forms: list[InputForm] = []
    for cid in sorted(rows.keys()):
        for tid in taxa:
            if tid in rows[cid]:
                forms.append(
                    InputForm(
                        form_id=f"{tid}:{cid}:1",
                        taxon_id=tid,
                        concept_id=cid,
                        segments=rows[cid][tid],
                    )
                )
    return FamilyWorkspace(
        WordlistInput(
            dataset_id=dataset_id,
            taxa=tuple(TaxonSpec(taxon_id=t) for t in taxa),
            concept_ids=tuple(concepts),
            forms=tuple(forms),
        )
    )


def _find_pattern_id(
    ws: FamilyWorkspace,
    node_id: str,
    reflexes: tuple[str | None, ...],
    *,
    aligner_kind: str = "feature_msa",
) -> str:
    dos = survey_node_dossier(
        SurveyNodeDossierArgs(
            node_id=node_id,
            max_patterns=100,
            aligner_kind=aligner_kind,  # type: ignore[arg-type]
        ),
        ws,
        "find-pat",
    )
    for pat in (*dos.disagreeing_patterns, *dos.unanimous_identities):
        if pat.reflexes == reflexes:
            return pat.pattern_id
    raise AssertionError(f"Pattern {reflexes} not found on {node_id}")


# ---------------------------------------------------------------------------
# 1. Subclade outgroup deduplication, bounded stem weight & 3-regime parsimony
# ---------------------------------------------------------------------------


def test_item1_outgroup_deduplication_and_bounded_three_regime_parsimony() -> None:
    """Outgroup witnesses deduplicate to top-level branches and obey the 3-regime parsimony rule."""
    # Proto_Target = (T1, T2, T3), Proto_Sister = (S1, S2, S3, S4)
    # 1) Unanimous in-clade ('o','o','o') vs outgroup 'u' (Regime 1 -> never inject 'u', emit cue)
    # 2) Majority in-clade ('e','i','i') vs outgroup 'a' (Regime 2 -> restrict to in-clade {'e','i'})
    # 3) Distinct binary clade Proto_Bin = (B1='t', B2='d') vs outgroup 'θ' (Regime 3 -> admit 'θ')
    rows: dict[str, dict[str, tuple[str, ...]]] = {}
    stems_t = [
        (("p", "o", "t", "e"), ("p", "o", "t", "i"), ("p", "o", "t", "i")),
        (("k", "o", "p", "e"), ("k", "o", "p", "i"), ("k", "o", "p", "i")),
        (("m", "o", "k", "e"), ("m", "o", "k", "i"), ("m", "o", "k", "i")),
        (("n", "o", "t", "e"), ("n", "o", "t", "i"), ("n", "o", "t", "i")),
        (("s", "o", "p", "e"), ("s", "o", "p", "i"), ("s", "o", "p", "i")),
    ]
    stems_s = [
        ("p", "u", "t", "a"),
        ("k", "u", "p", "a"),
        ("m", "u", "k", "a"),
        ("n", "u", "t", "a"),
        ("s", "u", "p", "a"),
    ]
    for idx, ((f1, f2, f3), fs) in enumerate(zip(stems_t, stems_s), start=1):
        cid = f"C{idx:03d}"
        rows[cid] = {
            "T1": f1,
            "T2": f2,
            "T3": f3,
            "S1": fs,
            "S2": fs,
            "S3": fs,
            "S4": fs,
        }
    ws = _mk_ws("item1_parsimony", rows, taxa_order=("T1", "T2", "T3", "S1", "S2", "S3", "S4"))
    propose_clade(
        ProposeCladeArgs(
            rationale="Group target clade T1, T2, T3 under Proto_Target.",
            parent_id="Root",
            proposed_node_id="Proto_Target",
            children=("T1", "T2", "T3"),
        ),
        ws,
        "clade-t",
    )
    propose_clade(
        ProposeCladeArgs(
            rationale="Group sister clade S1..S4 under Proto_Sister.",
            parent_id="Root",
            proposed_node_id="Proto_Sister",
            children=("S1", "S2", "S3", "S4"),
        ),
        ws,
        "clade-s",
    )
    # Commit Proto_Sister so it becomes a single top-level external branch witness.
    asm_s = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Proto_Sister"), ws, "asm-s"
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Proto_Sister proto-lexicon for outgroup deduplication test.",
            node_id="Proto_Sister",
            hypothesis_id=asm_s.hypothesis_id,
        ),
        ws,
        "com-s",
    )

    # Deduplication: ONLY ('Proto_Sister',), NEVER ('Proto_Sister', 'S1', 'S2', 'S3', 'S4')!
    assert _outgroup_witnesses_for_node(ws, "Proto_Target") == ("Proto_Sister",)

    # Regime 1: unanimous ('o','o','o') -> NEVER inject 'u', rank 'o' #1, emit ancestor_innovation_cue!
    pol_r1 = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_Target", correspondence=("o", "o", "o")),
        ws,
        "pol-r1",
    )
    assert [c.candidate_segment for c in pol_r1.candidates] == ["o"]
    assert "ancestor_innovation_cue" in pol_r1.note
    assert "'u'" in pol_r1.note

    # Regime 2: 2 <= len(non_null_in_clade) < len(present_children): ('e','i','i') -> NEVER inject 'a'!
    pol_r2 = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_Target", correspondence=("e", "i", "i")),
        ws,
        "pol-r2",
    )
    cand_segs_r2 = {c.candidate_segment for c in pol_r2.candidates}
    assert cand_segs_r2 == {"e", "i"}
    assert "a" not in cand_segs_r2

    dos_t = survey_node_dossier(SurveyNodeDossierArgs(node_id="Proto_Target"), ws, "dos-t")
    eii_pat = next(p for p in dos_t.disagreeing_patterns if p.reflexes == ("e", "i", "i"))
    assert eii_pat.outgroup_hint is None or "'a'" not in eii_pat.outgroup_hint

    # Regime 3: every present child distinct ('t','d') with outgroup 'θ' -> admits 'θ' with bounded +3.0*og_frac
    ws3 = _mk_ws(
        "item1_regime3",
        {
            "C001": {"A": ("p", "a", "t", "a"), "B": ("p", "a", "d", "a"), "C": ("p", "a", "θ", "a")},
            "C002": {"A": ("k", "a", "t", "a"), "B": ("k", "a", "d", "a"), "C": ("k", "a", "θ", "a")},
            "C003": {"A": ("m", "i", "t", "i"), "B": ("m", "i", "d", "i"), "C": ("m", "i", "θ", "i")},
        },
        taxa_order=("A", "B", "C"),
    )
    propose_clade(
        ProposeCladeArgs(
            rationale="Group A and B into Proto_AB leaving C as outgroup.",
            parent_id="Root",
            proposed_node_id="Proto_AB",
            children=("A", "B"),
        ),
        ws3,
        "clade-ab",
    )
    pol_r3 = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_AB", correspondence=("t", "d")),
        ws3,
        "pol-r3",
    )
    assert pol_r3.candidates[0].candidate_segment == "θ"
    assert pol_r3.candidates[0].outgroup_attestation_count == 3
    assert pol_r3.candidates[0].outgroup_branch_fraction == 1.0


def test_item1_regime2_stress_stripped_and_regime1_branch_normalized_parity() -> None:
    """Verify #523 Fix #3: unstressed ('o','ˈo','u') stays in Regime 2 & Regime 1 matches branch-normalized og_frac."""
    # 1. Stress-stripped Regime 2: Proto_S = (A='o', B='ˈo', C='u') with outgroup D='e' (supports_stress=False).
    # eff_non_null == {'o', 'u'} has len 2 < 3 -> MUST stay in Regime 2 (never admit unattested outgroup 'e'!).
    ws_s = _mk_ws(
        "item1_regime2_stress",
        {
            "C001": {"A": ("p", "o", "t", "a"), "B": ("p", "ˈo", "t", "a"), "C": ("p", "u", "t", "a"), "D": ("p", "e", "t", "a")},
            "C002": {"A": ("k", "o", "p", "a"), "B": ("k", "ˈo", "p", "a"), "C": ("k", "u", "p", "a"), "D": ("k", "e", "p", "a")},
            "C003": {"A": ("m", "o", "n", "a"), "B": ("m", "ˈo", "n", "a"), "C": ("m", "u", "n", "a"), "D": ("m", "e", "n", "a")},
        },
        taxa_order=("A", "B", "C", "D"),
    )
    propose_clade(
        ProposeCladeArgs(
            rationale="Group A, B, C into Proto_S with D as external outgroup.",
            parent_id="Root",
            proposed_node_id="Proto_S",
            children=("A", "B", "C"),
        ),
        ws_s,
        "clade-s2",
    )
    dos_s = survey_node_dossier(SurveyNodeDossierArgs(node_id="Proto_S"), ws_s, "dos-s2")
    oou_pat = next(p for p in dos_s.disagreeing_patterns if p.reflexes == ("o", "ˈo", "u"))
    assert oou_pat.outgroup_hint is None or "'e'" not in oou_pat.outgroup_hint

    pol_s = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_S", correspondence=("o", "ˈo", "u")),
        ws_s,
        "pol-s2",
    )
    assert "e" not in {c.candidate_segment for c in pol_s.candidates}
    assert pol_s.candidates[0].candidate_segment in {"o", "ˈo", "u"}

    # 2. Regime 1 branch-normalized tie-break parity between dossier and polarize:
    # Proto_T = (T1, T2, T3) has genuine deletion (None, 'o', 'o') (stays in disagreeing_patterns as Regime 1!).
    # External branch 1 (uncommitted Proto_B1 -> B1a='u', B1b='i', B1c='i', B1d='i'): 'i' raw=3 (0.75), 'u' raw=1 (0.25).
    # External branch 2 (leaf B2='u'): 'u' raw=1 (1.0).
    # Overall branch fraction: 'u' = (0.25 + 1.0)/2 = 0.625 > 'i' = (0.75 + 0.0)/2 = 0.375 (even though raw 'i'=3 > 'u'=2!).
    # BOTH survey_node_dossier AND workspace_polarize MUST name 'u'!
    ws_p = _mk_ws(
        "item1_regime1_branch_parity",
        {
            "C001": {
                "T1": ("p", "t", "a"),
                "T2": ("p", "o", "t", "a"),
                "T3": ("p", "o", "t", "a"),
                "B1a": ("p", "u", "t", "a"),
                "B1b": ("p", "i", "t", "a"),
                "B1c": ("p", "i", "t", "a"),
                "B1d": ("p", "i", "t", "a"),
                "B2": ("p", "u", "t", "a"),
            },
            "C002": {
                "T1": ("k", "p", "a"),
                "T2": ("k", "o", "p", "a"),
                "T3": ("k", "o", "p", "a"),
                "B1a": ("k", "u", "p", "a"),
                "B1b": ("k", "i", "p", "a"),
                "B1c": ("k", "i", "p", "a"),
                "B1d": ("k", "i", "p", "a"),
                "B2": ("k", "u", "p", "a"),
            },
            "C003": {
                "T1": ("m", "n", "a"),
                "T2": ("m", "o", "n", "a"),
                "T3": ("m", "o", "n", "a"),
                "B1a": ("m", "u", "n", "a"),
                "B1b": ("m", "i", "n", "a"),
                "B1c": ("m", "i", "n", "a"),
                "B1d": ("m", "i", "n", "a"),
                "B2": ("m", "u", "n", "a"),
            },
        },
        taxa_order=("T1", "T2", "T3", "B1a", "B1b", "B1c", "B1d", "B2"),
    )
    propose_clade(
        ProposeCladeArgs(
            rationale="Group target clade T1, T2, T3 under Proto_T.",
            parent_id="Root",
            proposed_node_id="Proto_T",
            children=("T1", "T2", "T3"),
        ),
        ws_p,
        "clade-pt",
    )
    propose_clade(
        ProposeCladeArgs(
            rationale="Group uncommitted external branch B1a..B1d under Proto_B1.",
            parent_id="Root",
            proposed_node_id="Proto_B1",
            children=("B1a", "B1b", "B1c", "B1d"),
        ),
        ws_p,
        "clade-b1",
    )
    dos_p = survey_node_dossier(SurveyNodeDossierArgs(node_id="Proto_T"), ws_p, "dos-pt")
    noo_pat = next(p for p in dos_p.disagreeing_patterns if p.reflexes == (None, "o", "o"))
    assert noo_pat.outgroup_hint is not None
    assert "ancestor_innovation_cue" in noo_pat.outgroup_hint
    assert "'u'" in noo_pat.outgroup_hint

    pol_p = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_T", correspondence=(None, "o", "o")),
        ws_p,
        "pol-pt",
    )
    assert "ancestor_innovation_cue" in pol_p.note
    assert "'u'" in pol_p.note
    assert pol_p.candidates[0].candidate_segment == "o"


# ---------------------------------------------------------------------------
# 2. missing:<child> partial-presence, stress-only filtering & claim projection
# ---------------------------------------------------------------------------


def test_item2_missing_partial_presence_stress_filtering_and_claim_projection() -> None:
    """Partial-presence & stress-only identities stay out of disagreeing_patterns; claims project cleanly."""
    rows: dict[str, dict[str, tuple[str, ...]]] = {
        # Full 4-child cognates with p/f split + stress-only diff on L2 (supports_stress=False because only 1/4 stressed)
        "C001": {
            "L1": ("p", "a", "t", "a"),
            "L2": ("p", "ˈa", "t", "a"),
            "L3": ("f", "a", "t", "a"),
            "L4": ("f", "a", "t", "a"),
        },
        "C002": {
            "L1": ("p", "i", "k", "a"),
            "L2": ("p", "ˈi", "k", "a"),
            "L3": ("f", "i", "k", "a"),
            "L4": ("f", "i", "k", "a"),
        },
        # Partial-presence concept (L4 missing!): has p/f split AND unanimous ('t','t','t',None)
        "C003": {
            "L1": ("p", "a", "t", "o"),
            "L2": ("p", "ˈa", "t", "o"),
            "L3": ("f", "a", "t", "o"),
        },
        # Partial-presence concept (L3 & L4 missing!): unanimous ('p','p') — must NOT be hijacked if claim is ('p','p','f','f')->*f!
        "C004": {
            "L1": ("p", "u", "n", "a"),
            "L2": ("p", "ˈu", "n", "a"),
        },
        # Genuine present-child deletion (L4 present and deletes final 'a') -> MUST stay in disagreeing_patterns!
        "C005": {
            "L1": ("m", "a", "n", "a"),
            "L2": ("m", "ˈa", "n", "a"),
            "L3": ("m", "a", "n", "a"),
            "L4": ("m", "a", "n"),
        },
    }
    ws = _mk_ws("item2_missing_proj", rows, taxa_order=("L1", "L2", "L3", "L4"))
    dos = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root", max_patterns=100), ws, "dos-i2")

    dis_refs = {p.reflexes for p in dos.disagreeing_patterns}
    unam_refs = {p.reflexes for p in dos.unanimous_identities}

    # Stress-only ('a','ˈa','a','a') and partial-presence unanimous ('t','t','t',None) are unanimous_identities!
    assert ("a", "ˈa", "a", "a") in unam_refs
    assert ("a", "ˈa", "a", "a") not in dis_refs
    assert ("t", "t", "t", None) in unam_refs
    assert ("t", "t", "t", None) not in dis_refs
    # Genuine deletion ('a','a','a',None) on C005 stays in disagreeing_patterns!
    assert ("a", "a", "a", None) in dis_refs

    # Claim ONLY full-presence ('p','p','f','f') -> *p; it must project onto C003's ('p','p','f',None)!
    p_pf = _find_pattern_id(ws, "Root", ("p", "p", "f", "f"))
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            shared_claims=(
                WorkspaceSharedClaimSpec(pattern_id=p_pf, proto_segment="p", confidence=0.95),
            ),
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-proj",
    )
    by_c = {c.concept_id: c for c in asm.concepts}
    assert by_c["C003"].top1_segments == ("p", "a", "t", "o")
    assert by_c["C003"].unaccounted_columns == 0

    # Also verify projecting ('p','p','f','f') -> *f does NOT hijack unanimous partial ('p','p',None,None) on C004!
    asm_f = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            shared_claims=(
                WorkspaceSharedClaimSpec(pattern_id=p_pf, proto_segment="f", confidence=0.95),
            ),
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-proj-f",
    )
    by_cf = {c.concept_id: c for c in asm_f.concepts}
    assert by_cf["C003"].top1_segments == ("f", "a", "t", "o")
    assert by_cf["C004"].top1_segments == ("p", "u", "n", "a")


# ---------------------------------------------------------------------------
# 3. Conservatism-ranked fallback witness & assembly transparency
# ---------------------------------------------------------------------------


def test_item3_conservatism_fallback_witness_and_assembly_transparency() -> None:
    """Absent witness falls back to highest-conservatism present child (not index 0) and reports metadata."""
    # L01 (index 0) erodes final codas; L02 (index 1) preserves codas; L03 (index 2) is explicit witness
    # but absent on C010, C011 -> fallback MUST pick L02, NOT eroding L01!
    stems = [
        ("p", "a", "t", "a", "k"),
        ("m", "o", "l", "u", "t"),
        ("s", "e", "r", "i", "p"),
        ("k", "a", "n", "a", "t"),
        ("d", "u", "m", "u", "k"),
        ("n", "i", "l", "i", "p"),
        ("b", "a", "r", "a", "k"),
        ("t", "o", "s", "i", "t"),
    ]
    rows: dict[str, dict[str, tuple[str, ...]]] = {}
    for idx, st in enumerate(stems, start=1):
        rows[f"C{idx:03d}"] = {
            "L01": st[:-1],  # Eroding index-0 child!
            "L02": st,       # Conservative fallback!
            "L03": st,       # Explicit witness
        }
    # Partial-presence concepts missing L03 with unaccounted coda disagreement (L01 eroded, L02 retained)
    rows["C009"] = {"L01": ("l", "a", "m", "u"), "L02": ("l", "a", "m", "u", "k")}
    rows["C010"] = {"L01": ("w", "e", "n", "i"), "L02": ("w", "e", "n", "i", "t")}
    ws = _mk_ws("item3_fallback", rows, taxa_order=("L01", "L02", "L03"))

    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_policy="retain_from_witness",
            residue_witness_child_id="L03",
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-i3",
    )
    by_c = {c.concept_id: c for c in asm.concepts}
    assert by_c["C009"].top1_segments == ("l", "a", "m", "u", "k")
    assert by_c["C010"].top1_segments == ("w", "e", "n", "i", "t")
    assert asm.residue_witness_child_id == "L03"
    assert asm.residue_policy == "retain_from_witness"
    assert asm.fallback_witness_concept_counts == {"L02": 2}
    # Low unaccounted rate here (<= 0.22) -> top_unaccounted_patterns empty.
    assert asm.unaccounted_column_rate <= 0.22
    assert asm.top_unaccounted_patterns == ()

    # High unaccounted rate (> 0.22) -> top_unaccounted_patterns MUST be populated!
    ws_hi = _mk_ws(
        "item3_high_unacc",
        {
            "C001": {"A": ("p", "a", "t", "a"), "B": ("f", "o", "s", "u")},
            "C002": {"A": ("p", "a", "t", "i"), "B": ("f", "o", "s", "e")},
            "C003": {"A": ("p", "a", "t", "u"), "B": ("f", "o", "s", "o")},
        },
        taxa_order=("A", "B"),
    )
    asm_hi = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root"), ws_hi, "asm-hi"
    )
    assert asm_hi.unaccounted_column_rate > 0.22
    assert len(asm_hi.top_unaccounted_patterns) >= 2


# ---------------------------------------------------------------------------
# 4. naturalness.py & context-aware polarize with "Ø" deletion candidate
# ---------------------------------------------------------------------------


def test_item4_naturalness_fixes_and_context_aware_polarize_with_null_candidate() -> None:
    """Verify vowel palatalization gate, non-coda devoicing=0, V:->V reduction, V_V voicing & Ø."""
    # 1. Vowel palatalization gated on fs["syllabic"] == "-"
    assert extract_naturalness_features("ɤ", "i")["palatalization_before_front_high"] == 0.0
    assert extract_naturalness_features("u", "y")["palatalization_before_front_high"] == 0.0
    assert extract_naturalness_features("k", "tʃ", right="i")["palatalization_before_front_high"] == 1.0

    # 2. Coda devoicing zeroed when not coda-like, preserved when word_final=True
    assert extract_naturalness_features("b", "p")["coda_final_devoicing"] == 0.0
    assert extract_naturalness_features("g", "k", left="a", right="a")["coda_final_devoicing"] == 0.0
    assert extract_naturalness_features("d", "t", word_final=True)["coda_final_devoicing"] == 1.0

    # 3. Unconditioned V: -> V reduced to 0.2 (keeping dst == "ə" at 0.8)
    assert extract_naturalness_features("iː", "i")["vowel_reduction_or_harmony"] == 0.2
    assert extract_naturalness_features("a", "ə")["vowel_reduction_or_harmony"] == 0.8
    # Short vowel beats 2-to-1 minority long vowel: 1*(i->i:) > 2*(i:->i)
    assert log_naturalness_prior("i", "iː") > 2.0 * log_naturalness_prior("iː", "i")

    # 4. Context-aware polarize on intervocalic V_V stop-voicing split ('g','k') and ('b','p','b')
    ws_vv = _mk_ws(
        "item4_vv",
        {
            "C001": {"A": ("a", "g", "a"), "B": ("a", "k", "a")},
            "C002": {"A": ("o", "g", "o"), "B": ("o", "k", "o")},
            "C003": {"A": ("u", "g", "a"), "B": ("u", "k", "a")},
        },
        taxa_order=("A", "B"),
    )
    pol_gk = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Root", correspondence=("g", "k")),
        ws_vv,
        "pol-gk",
    )
    assert pol_gk.candidates[0].candidate_segment == "k"

    # 5. Short vowel majority ('iː','i','i') ranks 'i' #1, and single-child epenthesis (None,None,'j') ranks 'Ø' #1
    ws_len_ep = _mk_ws(
        "item4_len_ep",
        {
            "C001": {"A": ("p", "iː", "a"), "B": ("p", "i", "a"), "C": ("p", "i", "j", "a")},
            "C002": {"A": ("t", "iː", "a"), "B": ("t", "i", "a"), "C": ("t", "i", "j", "a")},
            "C003": {"A": ("k", "iː", "a"), "B": ("k", "i", "a"), "C": ("k", "i", "j", "a")},
        },
        taxa_order=("A", "B", "C"),
    )
    pol_len = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Root", correspondence=("iː", "i", "i")),
        ws_len_ep,
        "pol-len",
    )
    assert pol_len.candidates[0].candidate_segment == "i"

    pol_ep = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Root", correspondence=(None, None, "j")),
        ws_len_ep,
        "pol-ep",
    )
    assert "Ø" in {c.candidate_segment for c in pol_ep.candidates}
    assert pol_ep.candidates[0].candidate_segment == "Ø"


# ---------------------------------------------------------------------------
# 5. Width-1 '-' boundary retention & boundary_fusion_summary
# ---------------------------------------------------------------------------


def test_item5_width1_hyphen_boundary_retention_and_dossier_fusion_summary() -> None:
    """Width-1 '-' boundaries are surfaced in boundary_fusion_summary and retained without unacc bloat."""
    ws = _mk_ws(
        "item5_boundary",
        {
            "C001": {
                "L1": ("k", "a", "t", "-", "s"),
                "L2": ("k", "a", "t", "-", "s"),
                "L3": ("k", "a", "t", "s"),
            },
            "C002": {
                "L1": ("p", "a", "n", "-", "s"),
                "L2": ("p", "a", "n", "-", "s"),
                "L3": ("p", "a", "n", "s"),
            },
            "C003": {
                "L1": ("m", "o", "l", "-", "s"),
                "L2": ("m", "o", "l", "-", "s"),
                "L3": ("m", "o", "l", "s"),
            },
        },
        taxa_order=("L1", "L2", "L3"),
    )
    dos = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws, "dos-i5")
    assert dos.boundary_fusion_summary
    assert any("'-s'" in line and "L3" in line for line in dos.boundary_fusion_summary)

    # Even when fused child L3 is explicitly selected as witness, 2/3 '-' retains '-' with 0 unaccounted!
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_witness_child_id="L3",
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-i5",
    )
    by_c = {c.concept_id: c for c in asm.concepts}
    assert by_c["C001"].top1_segments == ("k", "a", "t", "-", "s")
    assert by_c["C001"].unaccounted_columns == 0
    assert asm.unaccounted_column_rate == 0.0


# ---------------------------------------------------------------------------
# 6. Incremental patching (base_hypothesis_id), schema invariance & U* pruning
# ---------------------------------------------------------------------------


def test_item6_incremental_patching_aligner_inheritance_drop_overrides_and_u_star_pruning() -> None:
    """Verify non-nullable Gemini schema, model_fields_set inheritance, drop_concept_overrides & U* pruning."""
    # Strict Gemini schema invariant: aligner_kind & tie_break_policy MUST NOT have anyOf / null!
    schema = WorkspaceTestProtoAssemblyArgs.model_json_schema()
    props = schema["properties"]
    assert "anyOf" not in props["aligner_kind"]
    assert "anyOf" not in props["tie_break_policy"]
    assert "drop_concept_overrides" in props

    ws = _mk_ws(
        "item6_patch",
        {
            "C001": {"A": ("p", "a", "⁵⁵"), "B": ("b", "a", "⁵⁵"), "C": ("p", "a", "⁵⁵")},
            "C002": {"A": ("p", "i", "³³"), "B": ("b", "i", "³³"), "C": ("p", "i", "³³")},
            "C003": {"A": ("t", "a", "⁵⁵"), "B": ("t", "a", "⁵⁵"), "C": ("t", "a", "⁵⁵")},
        },
        taxa_order=("A", "B", "C"),
    )
    p_pb = _find_pattern_id(ws, "Root", ("p", "b", "p"), aligner_kind="syllable_tier")
    h1 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            aligner_kind="syllable_tier",
            tie_break_policy="segment-lexicographic",
            shared_claims=(
                WorkspaceSharedClaimSpec(pattern_id=p_pb, proto_segment="p", confidence=0.95),
            ),
            concept_overrides={"C003": ("d", "a", "⁵⁵")},
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-h1",
    )
    assert ws._node_hypotheses[h1.hypothesis_id]["aligner_kind"] == "syllable_tier"
    assert h1.tie_break_policy == "segment-lexicographic"
    assert {c.concept_id: c.top1_segments for c in h1.concepts}["C003"] == ("d", "a", "⁵⁵")

    # Patch h1 via JSON wire payload WITHOUT repeating aligner_kind or tie_break_policy, and drop C003 override!
    h2_args = WorkspaceTestProtoAssemblyArgs.model_validate_json(
        json.dumps(
            {
                "node_id": "Root",
                "base_hypothesis_id": h1.hypothesis_id,
                "drop_concept_overrides": ["C003"],
                "detail": "full",
            }
        )
    )
    h2 = workspace_test_proto_assembly(h2_args, ws, "asm-h2")
    assert ws._node_hypotheses[h2.hypothesis_id]["aligner_kind"] == "syllable_tier"
    assert h2.tie_break_policy == "segment-lexicographic"
    assert {c.concept_id: c.top1_segments for c in h2.concepts}["C003"] == ("t", "a", "⁵⁵")
    assert "C003" not in ws._node_hypotheses[h2.hypothesis_id]["concept_overrides"]

    # Local U* ID in shared_claims MUST be pruned with explicit advisory!
    h_u = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            shared_claims=(
                WorkspaceSharedClaimSpec(pattern_id="U1", proto_segment="p", confidence=0.95),
            ),
        ),
        ws,
        "asm-u1",
    )
    assert "U1" not in ws._node_hypotheses[h_u.hypothesis_id]["claims_by_pattern"]
    assert any("U1" in adv and "P*" in adv for adv in h_u.advisories)

    # Topology arity change: patching stale h1 after grouping (A, B) into Proto_AB
    # MUST reject base_hypothesis_id with code='hypothesis-stale'!
    propose_clade(
        ProposeCladeArgs(
            rationale="Group A and B under Proto_AB to test stale child_ids rejection.",
            parent_id="Root",
            proposed_node_id="Proto_AB",
            children=("A", "B"),
        ),
        ws,
        "clade-ab-i6",
    )
    with pytest.raises(ToolInputError) as stale_exc:
        workspace_test_proto_assembly(
            WorkspaceTestProtoAssemblyArgs(
                node_id="Root",
                base_hypothesis_id=h1.hypothesis_id,
            ),
            ws,
            "asm-h3-stale",
        )
    assert stale_exc.value.code == "hypothesis-stale"


# ---------------------------------------------------------------------------
# 7. Outlier dedup, unaligned summary, observer borrowing, source_kind & commit backfill
# ---------------------------------------------------------------------------


def test_item7_unaligned_summary_observer_borrowing_source_kind_and_commit_backfill() -> None:
    """Verify unaligned_concept_summary, observer-aware get_alignments, source_kind & commit backfill/status."""
    ws = _mk_ws(
        "item7_misc",
        {
            # Shared across all 4 leaves
            "C001": {"A": ("p", "a", "t", "a"), "B": ("p", "a", "t", "a"), "C": ("p", "a", "t", "a"), "D": ("p", "a", "t", "a")},
            "C002": {"A": ("k", "a", "n", "a"), "B": ("k", "a", "n", "a"), "C": ("k", "a", "n", "a"), "D": ("k", "a", "n", "a")},
            # Multi-taxon clade split at Root: Proto_AB=(m,i,l,a) vs Proto_CD=(z,o,g,u)
            "C003": {"A": ("m", "i", "l", "a"), "B": ("m", "i", "l", "a"), "C": ("z", "o", "g", "u"), "D": ("z", "o", "g", "u")},
            # Single-child Root attestation (only A & B under Proto_AB; absent in Proto_CD)
            "C004": {"A": ("t", "u", "m", "a"), "B": ("t", "u", "m", "a")},
            # Clade-internal inherited loan in Proto_AB (recipient_node_id='Proto_AB')
            "C005": {"A": ("b", "o", "r", "o"), "B": ("b", "o", "r", "o"), "C": ("s", "e", "l", "a"), "D": ("s", "e", "l", "a")},
            # Concept present in A + C + D (absent in B) so Root backfill can fill Proto_AB if Proto_AB missed it!
            "C006": {"A": ("n", "a", "m", "a"), "C": ("n", "a", "m", "a"), "D": ("n", "a", "m", "a")},
        },
        taxa_order=("A", "B", "C", "D"),
    )
    propose_clade(
        ProposeCladeArgs(
            rationale="Group A and B under Proto_AB.",
            parent_id="Root",
            proposed_node_id="Proto_AB",
            children=("A", "B"),
        ),
        ws,
        "clade-ab",
    )
    propose_clade(
        ProposeCladeArgs(
            rationale="Group C and D under Proto_CD.",
            parent_id="Root",
            proposed_node_id="Proto_CD",
            children=("C", "D"),
        ),
        ws,
        "clade-cd",
    )
    # Mark C005 forms in A & B as clade-level borrowed into Proto_AB
    for fid in ("A:C005:1", "B:C005:1"):
        mark_borrowing_tool(
            MarkBorrowingArgs(
                rationale="Clade-level loan into Proto_AB (inherited inside Proto_AB, excluded at Root).",
                form_id=fid,
                status="borrowed",
                donor="?",
                recipient_node_id="Proto_AB",
            ),
            ws,
            f"loan-{fid}",
        )

    # Commit Proto_AB & Proto_CD
    asm_ab = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_AB",
            concept_overrides={"C001": ("p", "a", "t", "a")},
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-ab",
    )
    ab_kinds = {c.concept_id: c.source_kind for c in asm_ab.concepts}
    assert ab_kinds["C001"] == "override"
    assert ab_kinds["C002"] == "aligned"
    assert ab_kinds["C006"] == "outgroup_single_child"

    com_ab_1 = commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Initial draft commit for Proto_AB.",
            node_id="Proto_AB",
            hypothesis_id=asm_ab.hypothesis_id,
        ),
        ws,
        "com-ab1",
    )
    assert ws.current_snapshot.node_proto_lexicons["Proto_AB"].status == "draft"
    # Recommit Proto_AB -> status MUST stay "draft" (not prematurely "verified"!)
    asm_ab2 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Proto_AB", base_hypothesis_id=asm_ab.hypothesis_id),
        ws,
        "asm-ab2",
    )
    com_ab_2 = commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="In-place revision commit for Proto_AB must remain draft.",
            node_id="Proto_AB",
            hypothesis_id=asm_ab2.hypothesis_id,
        ),
        ws,
        "com-ab2",
    )
    assert com_ab_2.is_in_place_revision is True
    assert ws.current_snapshot.node_proto_lexicons["Proto_AB"].status == "draft"

    asm_cd = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Proto_CD"), ws, "asm-cd"
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Proto_CD proto-lexicon.",
            node_id="Proto_CD",
            hypothesis_id=asm_cd.hypothesis_id,
        ),
        ws,
        "com-cd",
    )

    # Observer-aware get_alignments: inside Proto_AB, C005 is inherited (aligned, NOT borrowed!);
    # at Root, C003 is split_across_cognate_clusters (multi-taxon clusters, NOT singleton!).
    aln_ab = workspace_get_alignments(
        WorkspaceGetAlignmentsArgs(node_id="Proto_AB", concept_ids=("C005",)), ws, "ga-ab"
    )
    assert [a.concept_id for a in aln_ab.alignments] == ["C005"]

    aln_root = workspace_get_alignments(
        WorkspaceGetAlignmentsArgs(node_id="Root", concept_ids=("C003", "C004")), ws, "ga-r"
    )
    un_root = {u.concept_id: u for u in aln_root.unaligned_concepts}
    assert "split_across_cognate_clusters" in un_root["C003"].reason
    assert "split_across_singleton_cognate_clusters" not in un_root["C003"].reason
    assert "single_child_attested" in un_root["C004"].reason

    # Survey Root dossier: unaligned_concept_summary & Root single-child alert!
    dos_root = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws, "dos-r")
    assert dos_root.unaligned_concept_summary.get("split_across_cognate_clusters", 0) >= 1
    assert dos_root.unaligned_concept_summary.get("single_child_attested", 0) >= 1
    assert any("root_single_child_attested" in a for a in dos_root.structural_alerts)

    # Drop C006 from Proto_AB manually to verify Root commit backfills Proto_AB & reports it!
    ws._node_hypotheses[asm_ab2.hypothesis_id]["proto_forms_by_concept"].pop("C006", None)
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Proto_AB without C006 so Root commit triggers Dollo backfill.",
            node_id="Proto_AB",
            hypothesis_id=asm_ab2.hypothesis_id,
        ),
        ws,
        "com-ab-no6",
    )
    assert "C006" not in ws.current_snapshot.node_proto_lexicons["Proto_AB"].proto_forms_by_concept

    asm_root = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", detail=AssemblyDetail.FULL), ws, "asm-root"
    )
    root_kinds = {c.concept_id: c.source_kind for c in asm_root.concepts}
    assert root_kinds["C004"] == "cross_subtree"

    com_root = commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Root to trigger and report Proto_AB Dollo backfill.",
            node_id="Root",
            hypothesis_id=asm_root.hypothesis_id,
        ),
        ws,
        "com-root",
    )
    assert "Proto_AB" in com_root.backfilled_node_ids
    assert com_root.backfilled_slot_counts.get("Proto_AB", 0) >= 1
    assert f"{com_root.reconstructed_concept_count} concepts" in com_root.summary


# ---------------------------------------------------------------------------
# 8. In-memory historical checkpoint replays across run1_v2..run5_v2
# ---------------------------------------------------------------------------

_BENCH_ROOT = Path(__file__).resolve().parents[2] / "runs" / "bench_muse_diverse"
_RUN_DIRS = {
    "run1": _BENCH_ROOT / "run1_v2_div1_fusional_iso_10l" / "checkpoint.json",
    "run2": _BENCH_ROOT / "run2_v2_div2_sprachbund_10l" / "checkpoint.json",
    "run3": _BENCH_ROOT / "run3_v2_div3_tonal_sino_10l" / "checkpoint.json",
    "run4": _BENCH_ROOT / "run4_v2_scale4_hard_fusional_6l" / "checkpoint.json",
    "run5": _BENCH_ROOT / "run5_v2_scale5_easy_atonal_15l" / "checkpoint.json",
}


def _load_checkpoint_ws(ckpt_path: Path) -> FamilyWorkspace:
    data = json.loads(ckpt_path.read_text())
    ws_s = WorkspaceSessionCheckpoint.model_validate_json(
        json.dumps(data["workspace_session"])
    )
    return FamilyWorkspace.from_checkpoint_state(
        ws_s.wordlist_input,
        latest_snapshot=ws_s.latest_snapshot,
        delta_journal=ws_s.delta_journal,
        id_counters=ws_s.id_counters,
        stored_node_hypotheses=ws_s.stored_node_hypotheses,
        units_v3_id_maps=ws_s.units_v3_id_maps,
    )


@pytest.mark.skipif(
    not all(p.exists() for p in _RUN_DIRS.values()),
    reason="Historical bench_muse_diverse run1_v2..run5_v2 checkpoints not present.",
)
def test_historical_checkpoints_run1_to_run5_in_memory_replays() -> None:
    """Replay all 5 historical checkpoints read-only in memory to verify `#500` fixes."""
    # --- run5_v2: Proto_Round, Proto_Long, Root ---
    ws5 = _load_checkpoint_ws(_RUN_DIRS["run5"])
    assert _outgroup_witnesses_for_node(ws5, "Proto_Round") == (
        "Proto_Long",
        "Proto_Stress",
        "Proto_Mid",
        "Proto_Apocope",
    )
    dos5_pr = survey_node_dossier(SurveyNodeDossierArgs(node_id="Proto_Round"), ws5, "r5-pr")
    p4 = next(p for p in dos5_pr.disagreeing_patterns if p.reflexes == (None, "o", "o"))
    assert p4.outgroup_hint is not None and "ancestor_innovation_cue" in p4.outgroup_hint

    pol5_p4 = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_Round", correspondence=(None, "o", "o")),
        ws5,
        "r5-pol-p4",
    )
    assert pol5_p4.candidates[0].candidate_segment == "o"
    assert "u" not in {c.candidate_segment for c in pol5_p4.candidates}

    pol5_pl = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_Long", correspondence=("p", "ɸ")),
        ws5,
        "r5-pol-pl",
    )
    assert pol5_pl.candidates[0].candidate_segment == "p"

    pol5_r_len = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Root", correspondence=("iː", None, "i", "i", None)),
        ws5,
        "r5-pol-len",
    )
    assert pol5_r_len.candidates[0].candidate_segment == "i"

    pol5_r_ep = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Root", correspondence=(None, None, "j", None, None)),
        ws5,
        "r5-pol-ep",
    )
    assert pol5_r_ep.candidates[0].candidate_segment == "Ø"

    dos5_r = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws5, "r5-dos-r")
    assert dos5_r.total_disagreeing_pattern_count < 220

    asm5_r = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", residue_witness_child_id="Proto_Round"),
        ws5,
        "r5-asm-r",
    )
    # Fallback picks highest-conservatism Proto_Stress instead of index-0 Proto_Long!
    assert asm5_r.fallback_witness_concept_counts.get("Proto_Stress", 0) > asm5_r.fallback_witness_concept_counts.get("Proto_Long", 0)

    # --- run1_v2: Root partial-presence noise, boundary fusion, L01 fallback, intervocalic g/k, no-op guard ---
    ws1 = _load_checkpoint_ws(_RUN_DIRS["run1"])
    dos1_r = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws1, "r1-dos-r")
    assert dos1_r.total_disagreeing_pattern_count < 700
    assert len(dos1_r.boundary_fusion_summary) >= 2

    gk_pat = next(
        p for p in dos1_r.disagreeing_patterns if {s for s in p.reflexes if s is not None} == {"g", "k"}
    )
    pol1_gk = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Root", pattern_id=gk_pat.pattern_id),
        ws1,
        "r1-pol-gk",
    )
    assert pol1_gk.candidates[0].candidate_segment == "k"

    asm1_r = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root"), ws1, "r1-asm-r"
    )
    assert "L01" not in asm1_r.fallback_witness_concept_counts
    # Zero contradictory or orig == sub false-stub advisories!
    for adv in asm1_r.advisories:
        if "outlier_truncation_guard" in adv and " -> " in adv:
            # Verify before != after on every emitted advisory
            frag = adv.split("(", 2)[-1]
            if "' -> '" in frag:
                before_s, after_rest = frag.split("' -> '", 1)
                before_form = before_s.rsplit("'", 1)[-1]
                after_form = after_rest.split("'", 1)[0]
                assert before_form != after_form, f"No-op outlier advisory leaked: {adv}"

    # --- run2_v2: Proto_East outgroup dedup, Sprachbund 'o'/'ˈo' guard, Root unaligned summary ---
    ws2 = _load_checkpoint_ws(_RUN_DIRS["run2"])
    assert _outgroup_witnesses_for_node(ws2, "Proto_East") == ("Proto_West2", "L02")
    dos2_pe = survey_node_dossier(SurveyNodeDossierArgs(node_id="Proto_East"), ws2, "r2-dos-pe")
    o_pat = next(
        p for p in dos2_pe.disagreeing_patterns if {s for s in p.reflexes if s is not None} == {"o", "ˈo"}
    )
    pol2_o = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_East", pattern_id=o_pat.pattern_id),
        ws2,
        "r2-pol-o",
    )
    assert pol2_o.candidates[0].candidate_segment == "o"
    assert "u" not in {c.candidate_segment for c in pol2_o.candidates}

    dos2_r = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws2, "r2-dos-r")
    assert dos2_r.unaligned_concept_summary.get("split_across_cognate_clusters", 0) == 13
    asm2_r = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", detail=AssemblyDetail.FULL), ws2, "r2-asm-r"
    )
    assert any(c.source_kind == "cross_subtree" for c in asm2_r.concepts)

    # --- run3_v2: Proto_A outgroup dedup & tonal Regime-2 parsimony, Root unaligned summary ---
    ws3 = _load_checkpoint_ws(_RUN_DIRS["run3"])
    assert _outgroup_witnesses_for_node(ws3, "Proto_A") == ("Proto_BC",)
    dos3_pa = survey_node_dossier(SurveyNodeDossierArgs(node_id="Proto_A"), ws3, "r3-dos-pa")
    t_pat = next(
        p for p in dos3_pa.disagreeing_patterns if {s for s in p.reflexes if s is not None} == {"⁵⁵", "³³"}
    )
    pol3_t = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_A", pattern_id=t_pat.pattern_id),
        ws3,
        "r3-pol-t",
    )
    assert pol3_t.candidates[0].candidate_segment == "³³"
    assert "³⁵" not in {c.candidate_segment for c in pol3_t.candidates}

    dos3_r = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws3, "r3-dos-r")
    assert dos3_r.unaligned_concept_summary.get("split_across_cognate_clusters", 0) == 30

    # --- run4_v2: Root partial-presence noise, boundary fusion & fallback transparency ---
    ws4 = _load_checkpoint_ws(_RUN_DIRS["run4"])
    dos4_r = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws4, "r4-dos-r")
    assert dos4_r.total_disagreeing_pattern_count < 420
    assert len(dos4_r.boundary_fusion_summary) >= 2
    asm4_r = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", residue_witness_child_id="L06"),
        ws4,
        "r4-asm-r",
    )
    assert asm4_r.residue_witness_child_id == "L06"
    assert sum(asm4_r.fallback_witness_concept_counts.values()) >= 30
