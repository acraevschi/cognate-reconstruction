"""Tests for polytomy-first topology tools, zero-token duplicate guard, merger-asymmetry rooting & revert.

Covers all 6 required M3 verification gates plus edge cases for move_subclade,
rerooting modes (split_edge & promote_node_to_root), root ambiguity declaration,
paradigm-IR rooting hook, and FamilySessionOrchestrator end-to-end execution.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from cognate_reconstruction.agent.compaction import (
    InterruptibilityClass,
    classify_tool_interruptibility,
)
from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.family_orchestrator import (
    DEFAULT_FAMILY_SYSTEM_INSTRUCTIONS,
    FamilySessionOrchestrator,
)
from cognate_reconstruction.agent.instructions import (
    load_agent_instructions,
    load_family_workspace_instructions,
)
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
from cognate_reconstruction.agent.tools import (
    default_tool_registry,
    default_workspace_tool_registry,
)
from cognate_reconstruction.agent.tools.topology_tools import (
    DiagnoseRootAsymmetriesArgs,
    DissolveCladeArgs,
    MoveSubcladeArgs,
    OrderedSoundRuleSpec,
    ProposeCladeArgs,
    RerootTreeArgs,
    RevertWorkspaceArgs,
    TestCladeConsistencyArgs,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    LexemeParadigm,
    ParadigmCellForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    BorrowingAnnotation,
    CognateClusterState,
    MorphemePatternRule,
    NodeProtoLexiconState,
    OrderedSoundRule,
    OrthographyEmendation,
    PromotedProtoRevision,
    SemanticShiftLink,
    TreeNodeState,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    diagnose_root_asymmetries,
    dissolve_clade,
    move_subclade,
    propose_clade,
    reroot_tree,
    revert_workspace,
    test_clade_consistency as run_clade_consistency,
)


# =============================================================================
# Deterministic Linguistic Fixtures (Canonical 4-Lang ABCD & Multi-Taxon Sets)
# =============================================================================


def _apply_canonical_abcd_rules(root_segments: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Forward-derive canonical A, B, C, D reflexes from a proto-root without branch lengths.

    True tree: Root -> (Proto_West(A, B), Proto_East(C, D))
      - Proto_West: W1 p>f, W2 t>θ, W3 q>k (irreversible *q,*k>k merger!)
        - A: A1 θ>ð / V_V >> A2 V>Ø / _# >> A3 k>ʃ / _i
        - B: B1 θ>t / _#
      - Proto_East: E1 t>s, E2 q>χ (retains *q vs *k contrast as χ vs k!)
        - C: C1 k>ʃ / _i (parallel palatalization with A3!)
        - D: D1 u>o / _C
    """
    vowels = {"a", "e", "i", "o", "u"}

    # Proto_West: p>f, t>θ, q>k
    pw = tuple({"p": "f", "t": "θ", "q": "k"}.get(s, s) for s in root_segments)

    # A: A1 θ>ð / V_V -> A2 V>Ø / _# -> A3 k>ʃ / _i
    a_segs = list(pw)
    for i in range(1, len(a_segs) - 1):
        if a_segs[i] == "θ" and a_segs[i - 1] in vowels and a_segs[i + 1] in vowels:
            a_segs[i] = "ð"
    if len(a_segs) > 2 and a_segs[-1] in vowels:
        a_segs.pop()
    for i in range(len(a_segs) - 1):
        if a_segs[i] == "k" and a_segs[i + 1] == "i":
            a_segs[i] = "ʃ"

    # B: B1 θ>t / _#
    b_segs = list(pw)
    if b_segs and b_segs[-1] == "θ":
        b_segs[-1] = "t"

    # Proto_East: t>s, q>χ
    pe = tuple({"t": "s", "q": "χ"}.get(s, s) for s in root_segments)

    # C: C1 k>ʃ / _i
    c_segs = list(pe)
    for i in range(len(c_segs) - 1):
        if c_segs[i] == "k" and c_segs[i + 1] == "i":
            c_segs[i] = "ʃ"

    # D: D1 u>o / _C
    d_segs = list(pe)
    for i in range(len(d_segs) - 1):
        if d_segs[i] == "u" and d_segs[i + 1] not in vowels:
            d_segs[i] = "o"

    return {
        "A": tuple(a_segs),
        "B": tuple(b_segs),
        "C": tuple(c_segs),
        "D": tuple(d_segs),
    }


def _build_canonical_abcd_wordlist(
    *,
    include_promoted: bool = False,
    include_paradigms: bool = False,
) -> WordlistInput:
    """Build a blind zero-prior 4-language (A, B, C, D) WordlistInput matching §11.1."""
    # Construct 70 rich proto-stems giving exact witness distributions:
    # - 24 stems with *p (P1: A:f, B:f, C:p, D:p)
    # - 21 stems with *t (P2: 12 initial *t -> θ/θ/s/s + 9 intervocalic *t -> ð/θ/s/s)
    # - 9 stems with *k before *i (P3: A:ʃ, B:k, C:ʃ, D:k — conditioned parallel palatalization!)
    # - 16 stems with *q before non-i (P4: A:k, B:k, C:χ, D:χ)
    # - 12 stems with *k before non-i (Retained *k: A:k, B:k, C:k, D:k — proves *q,*k>k merger!)
    vowels_non_i = ("a", "o", "u", "e")
    codas = ("l", "m", "n", "r")
    stems: list[tuple[str, ...]] = []

    # 24 *p stems (varied environments)
    for idx in range(24):
        v1 = vowels_non_i[idx % len(vowels_non_i)]
        c2 = codas[idx % len(codas)]
        v2 = ("a", "u", "o")[idx % 3]
        stems.append(("p", v1, c2, v2))

    # 12 initial *t stems (A:θ, B:θ, C:s, D:s)
    for idx in range(12):
        v1 = vowels_non_i[idx % len(vowels_non_i)]
        c2 = codas[idx % len(codas)]
        v2 = ("a", "o", "u")[idx % 3]
        stems.append(("t", v1, c2, v2))

    # 9 intervocalic *t stems (A:ð + apocope, B:θ, C:s, D:s)
    for idx in range(9):
        c1 = ("m", "n", "l")[idx % 3]
        v1 = ("a", "o", "e")[idx % 3]
        v2 = ("a", "u", "o")[idx % 3]
        stems.append((c1, v1, "t", v2))

    # 9 *k before *i stems (P3: A:ʃ, B:k, C:ʃ, D:k)
    for idx in range(9):
        c2 = codas[idx % len(codas)]
        v2 = ("a", "o", "u")[idx % 3]
        stems.append(("k", "i", c2, v2))

    # 16 *q before non-i stems (P4: A:k, B:k, C:χ, D:χ)
    for idx in range(16):
        v1 = ("a", "o", "u", "e")[idx % 4]
        c2 = codas[idx % len(codas)]
        v2 = ("a", "u", "o")[idx % 3]
        stems.append(("q", v1, c2, v2))

    # 12 *k before non-i stems (A:k, B:k, C:k, D:k — non-complementary with P4!)
    for idx in range(12):
        v1 = ("a", "o", "u", "e")[idx % 4]
        c2 = codas[idx % len(codas)]
        v2 = ("a", "u", "o")[idx % 3]
        stems.append(("k", v1, c2, v2))

    concept_ids = tuple(f"C{i:03d}" for i in range(1, len(stems) + 1))
    taxa: list[TaxonSpec] = [
        TaxonSpec(taxon_id=tid, origin="attested") for tid in ("A", "B", "C", "D")
    ]
    if include_promoted:
        taxa.append(
            TaxonSpec(
                taxon_id="Proto_South",
                origin="llm_reconstructed",
                subsession_id="s1",
                member_leaf_ids=("S1", "S2"),
            )
        )

    forms: list[InputForm] = []
    for cid, root_stem in zip(concept_ids, stems, strict=True):
        derived = _apply_canonical_abcd_rules(root_stem)
        for tid in ("A", "B", "C", "D"):
            forms.append(
                InputForm(
                    form_id=f"{tid}:{cid}:1",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=derived[tid],
                    origin="attested",
                )
            )
        if include_promoted:
            forms.append(
                InputForm(
                    form_id=f"Proto_South:{cid}:1",
                    taxon_id="Proto_South",
                    concept_id=cid,
                    segments=root_stem,
                    origin="llm_reconstructed",
                    candidate_rank=1,
                    confidence=0.9,
                    witness_role="primary_proto",
                    witness_support_count=2,
                )
            )

    paradigms: tuple[LexemeParadigm, ...] = ()
    if include_paradigms:
        paradigms = (
            LexemeParadigm(
                variety_id="A",
                concept_id=concept_ids[0],
                citation_form_id="A:C001:sg",
                cells=(
                    ParadigmCellForm(
                        cell_form_id="A:C001:sg",
                        cell_id="NOM.SG",
                        is_citation=True,
                        segments=("f", "a", "t"),
                    ),
                    ParadigmCellForm(
                        cell_form_id="A:C001:pl",
                        cell_id="NOM.PL",
                        is_citation=False,
                        segments=("f", "a", "d", "-", "a"),
                    ),
                ),
            ),
        )

    return WordlistInput(
        dataset_id="canonical_abcd_family",
        taxa=tuple(taxa),
        concept_ids=concept_ids,
        forms=tuple(forms),
        include_paradigms=include_paradigms,
        paradigms=paradigms,
    )


def _build_many_taxa_wordlist(taxa_ids: tuple[str, ...]) -> WordlistInput:
    """Build a clean multi-taxon WordlistInput for off-screen archive & move_subclade tests."""
    concept_ids = tuple(f"C{i:03d}" for i in range(1, 13))
    taxa = tuple(TaxonSpec(taxon_id=t, origin="attested") for t in taxa_ids)
    forms: list[InputForm] = []
    for c_idx, cid in enumerate(concept_ids):
        v = ("a", "o", "u")[c_idx % 3]
        for tid in taxa_ids:
            forms.append(
                InputForm(
                    form_id=f"{tid}:{cid}:1",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=("p", v, "t", "a"),
                    origin="attested",
                )
            )
    return WordlistInput(
        dataset_id="multi_taxon_polytomy_family",
        taxa=taxa,
        concept_ids=concept_ids,
        forms=tuple(forms),
    )


def _build_symmetric_ambiguous_wordlist() -> WordlistInput:
    """Build a 4-language dataset with ONLY symmetric neutral vowel shifts (no rooting asymmetry)."""
    concept_ids = tuple(f"C{i:03d}" for i in range(1, 15))
    taxa = tuple(TaxonSpec(taxon_id=t, origin="attested") for t in ("A", "B", "C", "D"))
    forms: list[InputForm] = []
    codas = ("m", "n", "l", "r")
    for idx, cid in enumerate(concept_ids):
        c1 = ("m", "n", "l", "r")[idx % 4]
        c2 = codas[(idx + 1) % 4]
        for tid in ("A", "B"):
            forms.append(
                InputForm(
                    form_id=f"{tid}:{cid}:1",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=(c1, "o", c2, "a"),
                    origin="attested",
                )
            )
        for tid in ("C", "D"):
            forms.append(
                InputForm(
                    form_id=f"{tid}:{cid}:1",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=(c1, "a", c2, "a"),
                    origin="attested",
                )
            )
    return WordlistInput(
        dataset_id="symmetric_neutral_family",
        taxa=taxa,
        concept_ids=concept_ids,
        forms=tuple(forms),
    )


# =============================================================================
# Gate 1: Flat Polytomy Start, origin="initial_polytomy" & Polytomy Preservation
# =============================================================================


def test_flat_polytomy_start_origin_initial_polytomy_and_preservation() -> None:
    wl = _build_canonical_abcd_wordlist()
    ws = FamilyWorkspace(wl)
    snap0 = ws.current_snapshot

    # 1. Flat start rev=0 with zero numeric branch lengths
    assert ws.rev == 0
    assert "branch_length" not in TreeNodeState.model_fields
    assert not hasattr(snap0.nodes["Root"], "branch_length")
    assert snap0.nodes["Root"].children == ("A", "B", "C", "D")
    assert snap0.nodes["Root"].origin == "initial_polytomy"
    for tid in ("A", "B", "C", "D"):
        assert snap0.nodes[tid].origin == "initial_polytomy"
        assert snap0.nodes[tid].parent_id == "Root"
        assert snap0.nodes[tid].is_leaf is True

    # Seed an existing daughter rule on Root->A to verify re-keying on propose_clade
    ws.commit_mutation(
        "seed_rule",
        "Seed daughter rule on A before subgrouping.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Root->A": (
                    OrderedSoundRule(
                        rule_id="A3",
                        dsl="k > ʃ / _ i",
                        rationale="Daughter velar palatalization.",
                    ),
                ),
            }
        },
    )

    # 2. Propose Proto_West(A, B) -> preserves 3-way polytomy Root -> (Proto_West(A, B), C, D)!
    # Also verify pre-observing explicit 'r1' ahead of auto-minted None avoids collision (-> ('W1', 'r2', 'r1'))!
    res = propose_clade(
        ws,
        rationale="P1 (*p>f) and P2 (*t>θ) plus W3 (*q,*k>k) unite A and B as Proto_West.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_West",
        defining_rules=(
            OrderedSoundRuleSpec(
                rationale="Shared labial stop spirantization in Proto_West.",
                rule_id="W1",
                dsl="p > f / _",
            ),
            OrderedSoundRuleSpec(
                rationale="Auto-minted second defining shift t > θ.",
                dsl="t > θ / _",
            ),
            OrderedSoundRuleSpec(
                rationale="Explicit r1 rule in same batch after auto-minted rule.",
                rule_id="r1",
                dsl="q > k / _",
            ),
        ),
        supporting_pattern_ids=("P1", "P2"),
    )
    assert res["rev"] == 2
    assert res["new_branch_id"] == "Root->Proto_West"
    assert res["seeded_rule_ids"] == ("W1", "r2", "r1")

    snap2 = ws.current_snapshot
    assert snap2.nodes["Root"].children == ("Proto_West", "C", "D")
    assert snap2.nodes["Proto_West"].children == ("A", "B")
    assert snap2.nodes["Proto_West"].origin == "agent_proposed"
    assert snap2.nodes["C"].parent_id == "Root"
    assert snap2.nodes["D"].parent_id == "Root"
    assert snap2.active_focus_node_ids == ("Proto_West",)
    # Re-keyed daughter rule moved cleanly from Root->A to Proto_West->A
    assert "Root->A" not in snap2.branch_rules
    assert [r.rule_id for r in snap2.branch_rules["Proto_West->A"]] == ["A3"]
    assert [r.rule_id for r in snap2.branch_rules["Root->Proto_West"]] == ["W1", "r2", "r1"]

    # WorkingBoard Tier A flags Root as an honest polytomy node
    board = ws.render_working_board()
    assert "Root" in board.polytomy_nodes

    # 3. Precondition guards: reject grouping ALL children (unary wrapper), existing IDs, leaf parents
    with pytest.raises(ToolInputError) as exc_all:
        propose_clade(
            ws,
            rationale="Attempt redundant unary wrapper over all Root children.",
            parent_id="Root",
            children=("Proto_West", "C", "D"),
            proposed_node_id="Redundant_Wrapper",
        )
    assert exc_all.value.code == "invalid-topology-operation"

    with pytest.raises(ToolInputError) as exc_dup_name:
        propose_clade(
            ws,
            rationale="Attempt reusing existing node_id Proto_West.",
            parent_id="Root",
            children=("C", "D"),
            proposed_node_id="Proto_West",
        )
    assert exc_dup_name.value.code == "node-already-exists"

    with pytest.raises(ToolInputError) as exc_leaf:
        propose_clade(
            ws,
            rationale="Attempt attaching children under leaf taxon A.",
            parent_id="A",
            children=("C", "D"),
            proposed_node_id="Bad_Leaf_Clade",
        )
    assert exc_leaf.value.code == "invalid-topology-operation"

    with pytest.raises(ToolInputError) as exc_nondirect:
        propose_clade(
            ws,
            rationale="Attempt mixing indirect child A with Root child C.",
            parent_id="Root",
            children=("A", "C"),
            proposed_node_id="Cross_Level_Clade",
        )
    assert exc_nondirect.value.code == "invalid-topology-operation"


# =============================================================================
# Gate 2: Zero-Token Python Duplicate Guard (Off-Screen Archives & Reopen)
# =============================================================================


def test_propose_clade_python_duplicate_guard_blocks_offscreen_archive_unless_reopened() -> None:
    taxa = ("A", "B", "C", "D", "E", "F", "G", "H")
    wl = _build_many_taxa_wordlist(taxa)
    ws = FamilyWorkspace(wl)

    # Create & dissolve 12 distinct clades so arch1 (A, C) scrolls completely OFF Tier B's 10-tombstone cap!
    pairs_to_reject = [
        ("Proto_AC", ("A", "C"), "45 conflicts across P1+P2 against (A,C)."),
        ("Proto_AD", ("A", "D"), "Conflict summary for (A,D)."),
        ("Proto_AE", ("A", "E"), "Conflict summary for (A,E)."),
        ("Proto_AF", ("A", "F"), "Conflict summary for (A,F)."),
        ("Proto_AG", ("A", "G"), "Conflict summary for (A,G)."),
        ("Proto_AH", ("A", "H"), "Conflict summary for (A,H)."),
        ("Proto_BD", ("B", "D"), "Conflict summary for (B,D)."),
        ("Proto_BE", ("B", "E"), "Conflict summary for (B,E)."),
        ("Proto_BF", ("B", "F"), "Conflict summary for (B,F)."),
        ("Proto_BG", ("B", "G"), "Conflict summary for (B,G)."),
        ("Proto_BH", ("B", "H"), "Conflict summary for (B,H)."),
        ("Proto_CD", ("C", "D"), "Conflict summary for (C,D)."),
    ]
    for cname, pair, conflict_summary in pairs_to_reject:
        propose_clade(
            ws,
            rationale=f"Exploratory grouping test for {cname} over {pair}.",
            parent_id="Root",
            children=pair,
            proposed_node_id=cname,
        )
        dissolve_clade(
            ws,
            rationale=f"Falsified {cname}: cross-branch conflicts outweigh weak similarity.",
            node_id=cname,
            conflict_evidence_summary=conflict_summary,
        )

    assert len(ws.current_snapshot.archived_clades) == 12
    assert ws.current_snapshot.archived_clades[0].archive_id == "arch1"

    # Focus completely away from A and C so arch1 is both off-cap AND off-focus (0 prompt tokens!)
    ws.set_board_focus("Shift focus to G and H away from A and C.", ("G", "H"))
    board = ws.render_working_board()
    assert board.total_archived_clades == 12
    assert all("arch1 " not in line for line in board.focused_archived_clade_tombstones)

    # Attempt to silently repeat (C, A) -> HARD-BLOCKED by zero-token Python duplicate guard!
    with pytest.raises(ToolInputError) as exc:
        propose_clade(
            ws,
            rationale="Retry grouping C and A under a different clade name.",
            parent_id="Root",
            children=("C", "A"),
            proposed_node_id="Proto_CA_Sneaky",
        )
    assert exc.value.code == "duplicate-archived-clade"
    err_text = str(exc.value)
    assert "arch1" in err_text
    assert "Proto_AC" in err_text
    assert "45 conflicts across P1+P2" in err_text
    assert "Falsified Proto_AC" in err_text

    # Explicit reopen with reopen_archived_id="arch1" succeeds and records reopen audit note!
    reopened = propose_clade(
        ws,
        rationale="Quarantining 12 loans in B and D overturned the prior arch1 conflict.",
        parent_id="Root",
        children=("A", "C"),
        proposed_node_id="Proto_AC_Reopened",
        reopen_archived_id="arch1",
    )
    assert reopened["reopen_audit_note"] is not None
    assert "arch1" in reopened["reopen_audit_note"]
    assert "[reopened arch1]" in ws.current_snapshot.nodes["Proto_AC_Reopened"].rationale

    # If dissolved AGAIN (arch13), stale reopen_archived_id="arch1" must be blocked!
    diss2 = dissolve_clade(
        ws,
        rationale="Second test still shows insurmountable conflict on Proto_AC_Reopened.",
        node_id="Proto_AC_Reopened",
        conflict_evidence_summary="Second round still has 38 conflicts.",
    )
    assert diss2["archive_id"] == "arch13"
    with pytest.raises(ToolInputError) as exc_stale:
        propose_clade(
            ws,
            rationale="Attempt reopening using stale arch1 instead of arch13.",
            parent_id="Root",
            children=("A", "C"),
            proposed_node_id="Proto_AC_Third",
            reopen_archived_id="arch1",
        )
    assert exc_stale.value.code == "duplicate-archived-clade"
    assert "arch13" in str(exc_stale.value)

    # Descendant leaf-set duplicate guard: dissolve Proto_ABC(Proto_AB, C) -> dissolve Proto_AB -> block (A, B, C)!
    propose_clade(
        ws,
        rationale="Propose Proto_AB over A and B for nested leaf-set guard test.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
    )
    propose_clade(
        ws,
        rationale="Propose nested Proto_ABC over Proto_AB and C.",
        parent_id="Root",
        children=("Proto_AB", "C"),
        proposed_node_id="Proto_ABC",
    )
    diss_abc = dissolve_clade(
        ws,
        rationale="Dissolve nested Proto_ABC due to outgroup conflicts.",
        node_id="Proto_ABC",
        conflict_evidence_summary="Leaf set {A,B,C} splits synapomorphies.",
    )
    dissolve_clade(
        ws,
        rationale="Dissolve Proto_AB so A, B, C are all flat under Root.",
        node_id="Proto_AB",
        conflict_evidence_summary="Flatten for leaf-set duplicate check.",
    )
    with pytest.raises(ToolInputError) as exc_leafset:
        propose_clade(
            ws,
            rationale="Attempt recreating leaf set {A, B, C} flatly after nested dissolution.",
            parent_id="Root",
            children=("A", "B", "C"),
            proposed_node_id="Proto_ABC_Flat",
        )
    assert exc_leafset.value.code == "duplicate-archived-clade"
    assert diss_abc["archive_id"] in str(exc_leafset.value)


# =============================================================================
# Gate 3: Canonical §11.1 Trace — Propose, Test & Dissolve Proto_AC(A, C)
# =============================================================================


def test_propose_test_dissolve_proto_ac_archives_conflict() -> None:
    wl = _build_canonical_abcd_wordlist()
    ws = FamilyWorkspace(wl)

    # rev=1: Propose mistaken Proto_AC(A, C) based on salient conditioned palatalization P3 (k > ʃ / _ i)
    prop = propose_clade(
        ws,
        rationale="Pattern P3 shows shared conditioned palatalization k > ʃ / _ i in A and C.",
        parent_id="Root",
        children=("A", "C"),
        proposed_node_id="Proto_AC",
        defining_rules=(
            OrderedSoundRuleSpec(
                rationale="Shared velar palatalization before high front vowel i.",
                rule_id="AC1",
                dsl="k > ʃ / _ i",
            ),
        ),
        supporting_pattern_ids=("P3",),
    )
    assert prop["rev"] == 1
    assert ws.current_snapshot.active_focus_node_ids == ("Proto_AC",)
    assert prop["quick_consistency_preview"]["conflicting_witness_count"] >= 45

    # Read-only test_clade_consistency(Proto_AC) leaves rev unchanged and exposes 4-gamete conflicts
    audit_ac = run_clade_consistency(ws, node_id="Proto_AC")
    assert ws.rev == 1
    assert audit_ac["rev"] == 1
    assert audit_ac["member_leaves"] == ["A", "C"]
    assert audit_ac["outgroup_leaves"] == ["B", "D"]

    # P3 recognized as low-specificity conditioned palatalization
    assert len(audit_ac["consistent_synapomorphies"]) >= 1
    p3_syn = next(
        s
        for s in audit_ac["consistent_synapomorphies"]
        if s["reflexes"].get("A") == "ʃ" and s["reflexes"].get("C") == "ʃ"
    )
    assert p3_syn["is_conditioned_homoplasy_prone"] is True
    assert p3_syn["weighted_specificity"] <= 3.0

    # Cross-branch conflicts capture P1 (24), P2 (21: θ/θ/s/s + ð/θ/s/s), and P4 (16) -> >= 61 witnesses!
    assert audit_ac["conflicting_witness_total"] >= 45
    assert audit_ac["conflicting_weighted_score"] > audit_ac["consistent_weighted_score"] * 5
    # Alternative partition points directly to (A, B) vs (C, D)
    assert audit_ac["alternative_clade_suggestions"]
    top_alt = audit_ac["alternative_clade_suggestions"][0]
    assert top_alt["partition"] == [["A", "B"], ["C", "D"]]
    assert top_alt["resolves_conflicting_witnesses"] >= 45

    # Relative-chronology prefix violation check: add a daughter rule on Proto_AC->A bled by unconditional clade rule
    ws.commit_mutation(
        "add_prefix_violation_rules",
        "Inject clade + daughter rules to verify chronology prefix violation detector.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Root->Proto_AC": (
                    *s.branch_rules["Root->Proto_AC"],
                    OrderedSoundRule(
                        rule_id="AC2",
                        dsl="p > f / _",
                        rationale="Hypothetical unconditional clade rule.",
                    ),
                ),
                "Proto_AC->A": (
                    OrderedSoundRule(
                        rule_id="A_BLEED",
                        dsl="p > b / V _ V",
                        rationale="Daughter rule targeting p already eliminated by AC2.",
                    ),
                ),
            }
        },
    )
    audit_chron = run_clade_consistency(ws, node_id="Proto_AC")
    assert any(
        v["clade_rule_id"] == "AC2"
        and v["daughter_rule_id"] == "A_BLEED"
        and v["violation_kind"] == "daughter_target_bled_by_clade_rule"
        for v in audit_chron["chronology_prefix_violations"]
    )

    # rev=3: Surgical undo via dissolve_clade archives conflict and restores flat polytomy
    diss = dissolve_clade(
        ws,
        rationale="P3 (k > ʃ / _ i) is cheap parallel palatalization; Proto_AC creates >=45 conflicts against P1+P2+P4.",
        node_id="Proto_AC",
        conflict_evidence_summary="45+ conflicting witnesses across P1(24)+P2(21)+P4(16) favor (A,B) vs (C,D).",
        keep_daughter_rules=False,
    )
    assert diss["archive_id"] == "arch1"
    assert set(ws.current_snapshot.nodes["Root"].children) == {"A", "B", "C", "D"}
    assert ws.current_snapshot.nodes["Root"].children == ("A", "C", "B", "D")
    assert "Proto_AC" not in ws.current_snapshot.nodes
    assert len(ws.current_snapshot.archived_clades) == 1
    arch1 = ws.current_snapshot.archived_clades[0]
    assert arch1.dissolved_node_id == "Proto_AC"
    assert arch1.member_children == ("A", "C")
    assert "45+" in arch1.conflict_evidence_summary

    # Tier-B tombstone surfaced cleanly on WorkingBoard
    board = ws.render_working_board()
    assert any("arch1 Proto_AC(A,C)" in t for t in board.focused_archived_clade_tombstones)

    # Now propose true Proto_West(A, B) -> consistent weighted score dwarfs low-W P3!
    propose_clade(
        ws,
        rationale="P1 (*p>f, 24), P2 (*t>θ, 21), and irreversible merger W3 (*q,*k>k, P4) unite A and B.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_West",
        defining_rules=(
            OrderedSoundRuleSpec(rationale="Labial spirantization p > f.", rule_id="W1", dsl="p > f / _"),
            OrderedSoundRuleSpec(rationale="Dental spirantization t > θ.", rule_id="W2", dsl="t > θ / _"),
            OrderedSoundRuleSpec(rationale="Uvular merger q > k.", rule_id="W3", dsl="q > k / _"),
        ),
        supporting_pattern_ids=("P1", "P2", "P4"),
    )
    # Intermediate polytomy preserved!
    assert ws.current_snapshot.nodes["Root"].children == ("Proto_West", "C", "D")
    audit_west = run_clade_consistency(ws, node_id="Proto_West")
    assert audit_west["consistent_witness_total"] >= 45
    assert audit_west["consistent_weighted_score"] > audit_west["conflicting_weighted_score"] * 5
    # Whole-tree audit via node_id="Root" (including accurate truncated conflict count!)
    audit_root = run_clade_consistency(ws, node_id="Root")
    assert audit_root["audited_clade_ids"] == ["Proto_West"]
    audit_root_trunc = run_clade_consistency(ws, node_id="Root", max_conflicts=1)
    assert audit_root_trunc["total_cross_branch_conflict_patterns"] == audit_west["total_cross_branch_conflict_patterns"]
    assert audit_root_trunc["conflicts_truncated"] == (
        audit_west["total_cross_branch_conflict_patterns"] > 1
    )

    # Verify quarantined borrowings (status="borrowed") are excluded from test_clade_consistency
    loan_cids = tuple(f"L{i:02d}" for i in range(1, 13))
    loan_forms: list[InputForm] = []
    for idx, cid in enumerate(loan_cids):
        coda = ("l", "m", "n", "r")[idx % 4]
        if idx < 8:
            # True clade (A, B): f vs p
            segs = {"A": ("f", "a", coda, "a"), "B": ("f", "a", coda, "a"), "C": ("p", "a", coda, "a"), "D": ("p", "a", coda, "a")}
        else:
            # 4 loans in A borrowed from C's innovative s- (A:s, B:p, C:s, D:p) -> genuine 2-state {s, p} 4-gamete conflict against Proto_AB!
            segs = {"A": ("s", "a", coda, "a"), "B": ("p", "a", coda, "a"), "C": ("s", "a", coda, "a"), "D": ("p", "a", coda, "a")}
        for tid, s_tuple in segs.items():
            loan_forms.append(
                InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=s_tuple)
            )
    loan_ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="borrowing_exclusion_check",
            taxa=tuple(TaxonSpec(taxon_id=t, origin="attested") for t in ("A", "B", "C", "D")),
            concept_ids=loan_cids,
            forms=tuple(loan_forms),
        )
    )
    propose_clade(
        loan_ws,
        rationale="Group A and B before quarantining C->A loanwords.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
    )
    before_q = run_clade_consistency(loan_ws, node_id="Proto_AB")
    assert before_q["conflicting_witness_total"] == 4

    def _quarantine_loans(snap, alloc):
        return {
            "borrowings": {
                f"A:L{i:02d}:1": BorrowingAnnotation(
                    borrowing_id=alloc.next_borrowing_id(),
                    form_id=f"A:L{i:02d}:1",
                    taxon_id="A",
                    concept_id=f"L{i:02d}",
                    status="borrowed",
                    donor="?",
                    rationale="Anomalous unshifted p- loanword in A.",
                )
                for i in range(9, 13)
            }
        }

    loan_ws.commit_mutation("quarantine_loans", "Quarantine 4 loans in A.", _quarantine_loans)
    after_q = run_clade_consistency(loan_ws, node_id="Proto_AB")
    assert after_q["conflicting_witness_total"] == 0

    # Empirical daughter-bleeds-clade prefix violation:
    # Clade Proto_XY(X, Y) has clade rule k > ʃ / _ i, daughter Y has i > e / _ and keeps unshifted k e!
    cids = tuple(f"K{i:02d}" for i in range(1, 13))
    bleed_forms: list[InputForm] = []
    for idx, cid in enumerate(cids):
        coda = ("l", "m", "n", "r")[idx % 4]
        bleed_forms.extend(
            (
                InputForm(form_id=f"X:{cid}:1", taxon_id="X", concept_id=cid, segments=("ʃ", "i", coda, "a")),
                InputForm(form_id=f"Y:{cid}:1", taxon_id="Y", concept_id=cid, segments=("k", "e", coda, "a")),
                InputForm(form_id=f"Z:{cid}:1", taxon_id="Z", concept_id=cid, segments=("k", "i", coda, "a")),
            )
        )
    bleed_ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="empirical_bleeding_family",
            taxa=tuple(TaxonSpec(taxon_id=t, origin="attested") for t in ("X", "Y", "Z")),
            concept_ids=cids,
            forms=tuple(bleed_forms),
        )
    )
    propose_clade(
        bleed_ws,
        rationale="Test empirical bleeding detector on clade Proto_XY(X, Y).",
        parent_id="Root",
        children=("X", "Y"),
        proposed_node_id="Proto_XY",
        defining_rules=(
            OrderedSoundRuleSpec(
                rationale="Supposed clade palatalization k > ʃ / _ i.",
                rule_id="XY1",
                dsl="k > ʃ / _ i",
            ),
        ),
    )
    bleed_ws.commit_mutation(
        "add_bleeding_daughter_rule",
        "Add daughter vowel lowering i > e / _ on Proto_XY->Y.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_XY->Y": (
                    OrderedSoundRule(
                        rule_id="Y1",
                        dsl="i > e / _",
                        rationale="Daughter vowel lowering in Y.",
                    ),
                ),
            }
        },
    )
    bleed_audit = run_clade_consistency(bleed_ws, node_id="Proto_XY")
    assert any(
        v["clade_rule_id"] == "XY1"
        and v["daughter_rule_id"] == "Y1"
        and v["violation_kind"] == "daughter_bled_clade_rule"
        and v["witness_count"] >= 10
        for v in bleed_audit["chronology_prefix_violations"]
    )


# =============================================================================
# Gate 4: dissolve_clade Strictly Preserves All Lexical Annotations
# =============================================================================


def test_dissolve_clade_preserves_borrowings_and_morphemes() -> None:
    wl = _build_canonical_abcd_wordlist(include_promoted=True)
    ws = FamilyWorkspace(wl)

    propose_clade(
        ws,
        rationale="Propose temporary Proto_AC(A, C) before seeding lexical ledgers.",
        parent_id="Root",
        children=("A", "C"),
        proposed_node_id="Proto_AC",
        defining_rules=(
            OrderedSoundRuleSpec(
                rationale="Shared palatalization hypothesis.",
                rule_id="AC1",
                dsl="k > ʃ / _ i",
            ),
        ),
    )

    # Seed ALL 6 lexical ledgers + a Proto_AC draft lexicon + daughter rule
    def _seed_lexicals(snap, alloc):
        b1 = BorrowingAnnotation(
            borrowing_id=alloc.next_borrowing_id(),
            form_id="A:C001:1",
            taxon_id="A",
            concept_id="C001",
            status="borrowed",
            donor="C",
            after_rule="A2",
            rationale="Loanword retaining p- and -a after A2 apocope.",
        )
        shift = SemanticShiftLink(
            shift_id=alloc.next_semantic_shift_id(),
            source_concept_id="C002",
            target_concept_id="C003",
            linked_form_ids=("A:C002:1", "B:C003:1"),
            root_concept_candidates=("C002", "C003"),
            rationale="Regular semantic shift fire <-> warm.",
        )
        mp = MorphemePatternRule(
            pattern_id=alloc.next_morpheme_pattern_id(),
            language_id="A",
            pattern_kind="suffix",
            affix_segments=("t", "a"),
            affected_form_ids=("A:C004:1", "A:C005:1"),
            rationale="Recurring verbal suffix -ta in A.",
        )
        em = OrthographyEmendation(
            emendation_id=alloc.next_orthography_emendation_id(),
            form_id="B:C006:1",
            taxon_id="B",
            concept_id="C006",
            error_kind="digraph_typo",
            original_segments=("f", "a", "t", "h", "a"),
            emended_segments=("f", "a", "θ", "a"),
            rationale="Verified digraph typo th -> θ in B.",
            ruling_out_untouched_retention="No sister attests th cluster.",
            ruling_out_unrecognized_conditioning="Matches regular medial θ.",
            ruling_out_borrowing_or_analogy="No donor has fatha.",
        )
        pr = PromotedProtoRevision(
            revision_id=alloc.next_promoted_revision_id(),
            taxon_id="Proto_South",
            concept_id="C001",
            original_segments=("p", "a", "l", "a"),
            revised_segments=("p", "o", "l", "a"),
            selected_candidate_rank=2,
            witness_form_ids_cited=("C:C001:1",),
            rationale="Sister clades polarize ambiguous vowel.",
            revised_at_rev=snap.rev + 1,
        )
        cg = CognateClusterState(
            cluster_id=alloc.next_cognate_cluster_id(),
            concept_id="C002",
            form_ids=("A:C002:1", "B:C002:1", "C:C002:1", "D:C002:1"),
            rationale="Verified cognate set for C002.",
        )
        proto_draft = NodeProtoLexiconState(
            node_id="Proto_AC",
            committed_at_rev=snap.rev + 1,
            proto_forms_by_concept={"C001": ("p", "a", "l", "a")},
            reconstructed_concept_count=1,
            total_target_concepts=len(wl.concept_ids),
            unaccounted_column_rate=0.0,
            status="draft",
        )
        rules = dict(snap.branch_rules)
        rules["Proto_AC->A"] = (
            OrderedSoundRule(
                rule_id="A1",
                dsl="θ > ð / V _ V",
                rationale="Daughter intervocalic voicing.",
            ),
        )
        return {
            "borrowings": {"A:C001:1": b1},
            "semantic_shifts": (shift,),
            "morpheme_patterns": (mp,),
            "orthography_emendations": {"B:C006:1": em},
            "promoted_proto_revisions": {"Proto_South:C001": pr},
            "cognate_clusters": {cg.cluster_id: cg},
            "node_proto_lexicons": {"Proto_AC": proto_draft},
            "branch_rules": rules,
        }

    ws.commit_mutation("seed_lexicals", "Seed all 6 lexical annotation ledgers.", _seed_lexicals)
    before = ws.current_snapshot

    # Dissolve Proto_AC (keep_daughter_rules=False)
    dissolve_clade(
        ws,
        rationale="Dissolve Proto_AC while strictly keeping all lexical ledgers intact.",
        node_id="Proto_AC",
        conflict_evidence_summary="45 cross-branch conflicts falsify Proto_AC.",
        keep_daughter_rules=False,
    )
    after = ws.current_snapshot

    # All 6 lexical annotation ledgers preserved identically (copy-on-write untouched!)
    assert after.borrowings == before.borrowings
    assert after.semantic_shifts == before.semantic_shifts
    assert after.morpheme_patterns == before.morpheme_patterns
    assert after.orthography_emendations == before.orthography_emendations
    assert after.promoted_proto_revisions == before.promoted_proto_revisions
    assert after.cognate_clusters == before.cognate_clusters
    # Dissolved clade proto-lexicon and clade rule dropped; daughter rule re-keyed to Root->A
    assert "Proto_AC" not in after.node_proto_lexicons
    assert "Root->Proto_AC" not in after.branch_rules
    assert [r.rule_id for r in after.branch_rules["Root->A"]] == ["A1"]

    # Also test keep_daughter_rules=True prepends clade rules ahead of daughter rules
    propose_clade(
        ws,
        rationale="Propose Proto_West(A, B) to verify keep_daughter_rules=True.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_West",
        defining_rules=(
            OrderedSoundRuleSpec(rationale="Shared labial shift p > f.", rule_id="W1", dsl="p > f / _"),
        ),
    )
    dissolve_clade(
        ws,
        rationale="Test dissolving Proto_West while prepending W1 onto daughter branches.",
        node_id="Proto_West",
        conflict_evidence_summary="Testing keep_daughter_rules=True propagation.",
        keep_daughter_rules=True,
    )
    assert [r.rule_id for r in ws.current_snapshot.branch_rules["Root->A"]] == ["W1", "A1"]
    assert [r.rule_id for r in ws.current_snapshot.branch_rules["Root->B"]] == ["W1"]


# =============================================================================
# Gate 5: Merger-Asymmetry Rooting Without Branch Lengths & Reroot Modes
# =============================================================================


def test_reroot_merger_asymmetry_without_branch_lengths() -> None:
    wl = _build_canonical_abcd_wordlist(include_paradigms=True)
    ws = FamilyWorkspace(wl)

    # Construct the WRONG rooting inside Proto_West: Root -> (A, Clade_BCD(B, Proto_East(C, D)))
    # where A and B share the irreversible *q,*k>k merger!
    propose_clade(
        ws,
        rationale="Group C and D under Proto_East via E1 (*t>s) and E2 (*q>χ).",
        parent_id="Root",
        children=("C", "D"),
        proposed_node_id="Proto_East",
        defining_rules=(
            OrderedSoundRuleSpec(rationale="Dental assibilation t > s.", rule_id="E1", dsl="t > s / _"),
            OrderedSoundRuleSpec(rationale="Uvular spirantization q > χ.", rule_id="E2", dsl="q > χ / _"),
        ),
    )
    propose_clade(
        ws,
        rationale="Misroot test: group B with Proto_East under Clade_BCD leaving A as outgroup.",
        parent_id="Root",
        children=("B", "Proto_East"),
        proposed_node_id="Clade_BCD",
        defining_rules=(
            OrderedSoundRuleSpec(
                rationale="Temporary wrong-root rule on Root->Clade_BCD.",
                rule_id="M1",
                dsl="f > p / _",
            ),
        ),
    )
    assert ws.current_snapshot.nodes["Root"].children == ("A", "Clade_BCD")
    # Seed a verified proto-lexicon on Clade_BCD to confirm reroot marks reversed-path clades needs_revision
    ws.commit_mutation(
        "seed_clade_proto",
        "Seed verified proto-lexicon draft on Clade_BCD before rerooting.",
        lambda s, _a: {
            "node_proto_lexicons": {
                "Clade_BCD": NodeProtoLexiconState(
                    node_id="Clade_BCD",
                    committed_at_rev=s.rev + 1,
                    proto_forms_by_concept={"C001": ("p", "a", "l", "a")},
                    reconstructed_concept_count=1,
                    total_target_concepts=len(wl.concept_ids),
                    unaccounted_column_rate=0.0,
                    status="verified",
                )
            }
        },
    )

    # Run read-only diagnose_root_asymmetries (ZERO branch lengths!)
    diag = diagnose_root_asymmetries(ws, include_paradigms=True)
    assert diag["uses_branch_lengths"] is False
    assert diag["is_root_ambiguous"] is False
    # Detects irreversible 2-to-1 merger *q,*k>k in (A,B) vs k/χ in (C,D)!
    assert any(
        set(m["merged_taxa"]) == {"A", "B"}
        and set(m["distinguishing_taxa"]) == {"C", "D"}
        and m["merged_reflex"] == "k"
        for m in diag["detected_merger_pairs"]
    )
    # Optional paradigm-IR hook recovered final devoicing *d > t / _ # in A
    assert any(
        sig["variety_id"] == "A" and sig["inflected_stem_final"] == "d"
        for sig in diag["paradigm_ir_signals"]
    )
    # Rooting inside Proto_West (current root A | B,C,D) is flagged with impossible unconditioned split!
    wrong_root = next(
        c for c in diag["ranked_candidates"] if c["is_current_root"] is True
    )
    assert wrong_root["impossible_unconditioned_split_count"] >= 1
    assert any("impossible unconditioned split" in w for w in wrong_root["impossible_split_witnesses"])

    # #1 ranked root candidate cleanly separates {A, B} from {C, D}!
    best = diag["ranked_candidates"][0]
    assert best["impossible_unconditioned_split_count"] == 0
    assert best["target_mode"] == "split_edge"
    assert best["edge_parent_id"] == "Clade_BCD"
    assert best["edge_child_id"] == "Proto_East"
    assert {frozenset(st) for st in best["primary_subtrees"]} == {
        frozenset({"A", "B"}),
        frozenset({"C", "D"}),
    }

    # Apply reroot_tree(split_edge, Clade_BCD -> Proto_East)
    reroot = reroot_tree(
        ws,
        rationale="Irreversible merger *q,*k>k in A,B vs preserved k/χ in C,D rules out rooting inside Proto_West.",
        asymmetry_evidence_summary="Merger k vs {k,χ} + natural lenitions *p>f, *t>θ/s uniquely polarize Root between (A,B) and (C,D).",
        target_mode="split_edge",
        edge_parent_id="Clade_BCD",
        edge_child_id="Proto_East",
        declare_root_ambiguous=False,
    )
    assert reroot["declare_root_ambiguous"] is False
    assert ws.root_ambiguity_declared is False
    snap = ws.current_snapshot
    assert set(snap.nodes["Root"].children) == {"Proto_East", "Clade_BCD"}
    assert set(snap.nodes["Clade_BCD"].children) == {"A", "B"}
    assert set(snap.nodes["Proto_East"].children) == {"C", "D"}
    # Clade_BCD's incoming edge became empty () and its descendant leaf set flipped ({B,C,D} -> {A,B})!
    assert snap.nodes["Clade_BCD"].defining_rule_ids == ()
    assert snap.node_proto_lexicons["Clade_BCD"].status == "needs_revision"
    assert snap.nodes["Proto_East"].defining_rule_ids == ("E1", "E2")

    # Reversed rule M1 (formerly Root->Clade_BCD) moved onto Clade_BCD->A with status="needs_reorientation"!
    assert "Clade_BCD->A" in reroot["reversed_edges"]
    assert reroot["reorientation_diagnostics"]
    rev_rules = snap.branch_rules["Clade_BCD->A"]
    assert any(r.rule_id == "M1" and r.status == "needs_reorientation" for r in rev_rules)
    # WorkingBoard & unresolved ledger query surface needs_reorientation cleanly
    ws.set_board_focus("Inspect reversed edge on Clade_BCD.", ("Clade_BCD",))
    board = ws.render_working_board()
    assert any("[needs_reorientation]" in line for line in board.focused_branch_rules.get("Clade_BCD->A", ()))
    unresolved_rules = ws.query_ledger("branch_rules", unresolved_only=True)
    assert unresolved_rules["total_count"] >= 1
    assert any(item["rule_id"] == "M1" for item in unresolved_rules["items"])

    # Test promote_node_to_root -> promotes Clade_BCD to Root as an honest 3-way root polytomy!
    prom = reroot_tree(
        ws,
        rationale="Promote Clade_BCD to Root to test honest root polytomy re-orientation.",
        asymmetry_evidence_summary="Testing promote_node_to_root polytomy promotion without branch lengths.",
        target_mode="promote_node_to_root",
        promote_node_id="Clade_BCD",
    )
    assert prom["target_mode"] == "promote_node_to_root"
    assert set(ws.current_snapshot.nodes["Root"].children) == {"A", "B", "Proto_East"}
    assert "Root" in ws.render_working_board().polytomy_nodes

    # Test split_edge on a degree >= 3 Root polytomy -> preserves old Root as Former_Root clade!
    split_poly = reroot_tree(
        ws,
        rationale="Split edge (Root -> Proto_East) off a 3-way root polytomy preserving Former_Root(A, B).",
        asymmetry_evidence_summary="Preserving degree >= 3 Root as clade Former_Root(A, B) vs Proto_East(C, D).",
        target_mode="split_edge",
        edge_parent_id="Root",
        edge_child_id="Proto_East",
    )
    assert split_poly["preserved_former_root_id"] == "Former_Root"
    assert set(ws.current_snapshot.nodes["Root"].children) == {"Proto_East", "Former_Root"}
    assert set(ws.current_snapshot.nodes["Former_Root"].children) == {"A", "B"}

    # Test genuinely symmetric/ambiguous dataset -> is_root_ambiguous=True + declare_root_ambiguous=True!
    sym_ws = FamilyWorkspace(_build_symmetric_ambiguous_wordlist())
    propose_clade(
        sym_ws,
        rationale="Group A and B under Proto_AB for symmetric rooting tie test.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
    )
    propose_clade(
        sym_ws,
        rationale="Group C and D under Proto_CD for symmetric rooting tie test.",
        parent_id="Root",
        children=("C", "D"),
        proposed_node_id="Proto_CD",
    )
    sym_diag = diagnose_root_asymmetries(sym_ws)
    assert sym_diag["is_root_ambiguous"] is True
    assert sym_diag["ambiguity_reason"] is not None
    reroot_tree(
        sym_ws,
        rationale="No irreversible merger or directional asymmetry breaks the tie between Proto_AB and Proto_CD.",
        asymmetry_evidence_summary="Symmetric o/a correspondence leaves root position genuinely ambiguous.",
        target_mode="split_edge",
        edge_parent_id="Root",
        edge_child_id="Proto_AB",
        declare_root_ambiguous=True,
    )
    assert sym_ws.root_ambiguity_declared is True
    assert sym_ws.current_snapshot.root_ambiguity_declared is True


# =============================================================================
# Gate 6: revert_workspace Breadcrumb, Archive Preservation & Rationale-First Order
# =============================================================================


def test_revert_workspace_keeps_breadcrumb_and_rationale_first_order() -> None:
    wl = _build_canonical_abcd_wordlist()
    ws = FamilyWorkspace(wl)

    # rev=1: Propose Proto_West(A, B)
    propose_clade(
        ws,
        rationale="Group A and B as Proto_West based on P1 and P2.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_West",
    )
    assert ws.rev == 1

    # rev=2: Add a lexical borrowing + morpheme pattern + orthography emendation
    def _add_annotations(snap, alloc):
        return {
            "borrowings": {
                "A:C001:1": BorrowingAnnotation(
                    borrowing_id=alloc.next_borrowing_id(),
                    form_id="A:C001:1",
                    taxon_id="A",
                    concept_id="C001",
                    status="borrowed",
                    donor="?",
                    rationale="Anomalous unshifted stop quarantined immediately.",
                )
            },
            "morpheme_patterns": (
                MorphemePatternRule(
                    pattern_id=alloc.next_morpheme_pattern_id(),
                    language_id="A",
                    pattern_kind="suffix",
                    affix_segments=("a",),
                    affected_form_ids=("A:C002:1",),
                    rationale="Consistent suffix across A.",
                ),
            ),
            "orthography_emendations": {
                "B:C003:1": OrthographyEmendation(
                    emendation_id=alloc.next_orthography_emendation_id(),
                    form_id="B:C003:1",
                    taxon_id="B",
                    concept_id="C003",
                    error_kind="ocr_glitch",
                    original_segments=ws.forms_by_id["B:C003:1"].segments,
                    emended_segments=("f", "a", "θ", "a"),
                    rationale="Confirmed OCR glitch in attested form.",
                    ruling_out_untouched_retention="Isolated glitch absent in sisters.",
                    ruling_out_unrecognized_conditioning="Environment matches regular medial reflexes.",
                    ruling_out_borrowing_or_analogy="No plausible donor or paradigm analogy.",
                )
            },
        }

    ws.commit_mutation("annotate_lexicals", "Add post-rev1 lexical annotations.", _add_annotations)
    assert ws.rev == 2

    # rev=3 & rev=4: Propose & dissolve bad clade Proto_CD_Wrong -> creates arch1
    propose_clade(
        ws,
        rationale="Exploratory clade over C and D to archive before rollback.",
        parent_id="Root",
        children=("C", "D"),
        proposed_node_id="Proto_CD_Bad",
    )
    dissolve_clade(
        ws,
        rationale="Dissolve Proto_CD_Bad before creating a deep dead end.",
        node_id="Proto_CD_Bad",
        conflict_evidence_summary="Exploratory dead-end clade archived as arch1.",
    )
    assert ws.rev == 4

    # rev=5: Propose another clade (dead end we want to roll back)
    propose_clade(
        ws,
        rationale="Deep dead end grouping Proto_West with C.",
        parent_id="Root",
        children=("Proto_West", "C"),
        proposed_node_id="Proto_DeadEnd",
    )
    assert ws.rev == 5

    # rev=6: Revert to rev=1 with preserve_lexical_annotations=True
    rev_res = revert_workspace(
        ws,
        rationale="Proto_DeadEnd led to unresolvable downward residuals; roll back to rev=1.",
        to_rev=1,
        preserve_lexical_annotations=True,
    )
    assert rev_res["rev"] == 6  # monotonic — NEVER erases rev 0..5!
    assert rev_res["reverted_from_rev"] == 5
    assert rev_res["reverted_to_rev"] == 1
    assert ws.get_snapshot(5).nodes["Proto_DeadEnd"].node_id == "Proto_DeadEnd"

    # Restored topology matches rev=1
    assert ws.current_snapshot.nodes == ws.get_snapshot(1).nodes
    assert "Proto_DeadEnd" not in ws.current_snapshot.nodes

    # Breadcrumb appears on WorkingBoard.reverted_history_notes
    expected_crumb = "Reverted rev 5 -> rev 1: Proto_DeadEnd led to unresolvable downward residuals; roll back to rev=1."
    assert expected_crumb in ws.current_snapshot.reverted_history_notes
    board = ws.render_working_board()
    assert any("Reverted rev 5 -> rev 1:" in note for note in board.reverted_history_notes)

    # Archived clade arch1 SURVIVED rollback and duplicate guard STILL blocks (C, D)!
    assert any(rec.archive_id == "arch1" for rec in ws.current_snapshot.archived_clades)
    with pytest.raises(ToolInputError) as exc_dup:
        propose_clade(
            ws,
            rationale="Attempt silently repeating arch1 (C, D) after rollback.",
            parent_id="Root",
            children=("C", "D"),
            proposed_node_id="Proto_CD_Repeat",
        )
    assert exc_dup.value.code == "duplicate-archived-clade"

    # Post-rev=1 lexical annotations carried forward!
    assert "A:C001:1" in ws.current_snapshot.borrowings
    assert len(ws.current_snapshot.morpheme_patterns) == 1
    assert "B:C003:1" in ws.current_snapshot.orthography_emendations

    # Also test preserve_lexical_annotations=False drops post-to_rev lexicals while STILL keeping archives & breadcrumbs!
    rev_res2 = revert_workspace(
        ws,
        rationale="Full reset to rev=0 without carrying forward lexical annotations.",
        to_rev=0,
        preserve_lexical_annotations=False,
    )
    assert rev_res2["rev"] == 7
    assert ws.current_snapshot.nodes["Root"].children == ("A", "B", "C", "D")
    assert ws.current_snapshot.borrowings == {}
    assert ws.current_snapshot.morpheme_patterns == ()
    assert ws.current_snapshot.orthography_emendations == {}
    assert len(ws.current_snapshot.archived_clades) == 1  # archive STILL survives!
    assert len(ws.current_snapshot.reverted_history_notes) == 2

    # Reject invalid to_rev (>= current rev)
    with pytest.raises(ToolInputError) as exc_bad_rev:
        revert_workspace(
            ws,
            rationale="Attempt reverting to current revision 7.",
            to_rev=7,
        )
    assert exc_bad_rev.value.code == "invalid-revert-target"

    # Strict rationale-first ordering on RevertWorkspaceArgs & all mutating topology args
    reg = default_workspace_tool_registry()
    defs = {d.name: d.parameters for d in reg.definitions()}
    for name, cls in (
        ("propose_clade", ProposeCladeArgs),
        ("dissolve_clade", DissolveCladeArgs),
        ("move_subclade", MoveSubcladeArgs),
        ("reroot_tree", RerootTreeArgs),
        ("revert_workspace", RevertWorkspaceArgs),
    ):
        for schema in (
            cls.model_json_schema(),
            defs[name],
            _prepare_gemini_tool_parameters(defs[name]),
        ):
            assert list(schema["properties"].keys())[0] == "rationale"
            assert schema["required"][0] == "rationale"
    for name, cls in (
        ("test_clade_consistency", TestCladeConsistencyArgs),
        ("diagnose_root_asymmetries", DiagnoseRootAsymmetriesArgs),
    ):
        for schema in (
            cls.model_json_schema(),
            defs[name],
            _prepare_gemini_tool_parameters(defs[name]),
        ):
            assert "rationale" not in schema["properties"]


# =============================================================================
# Edge Cases: move_subclade (Unary Collapse, Acyclicity, Binary Root Guard)
# =============================================================================


def test_move_subclade_reparenting_unary_collapse_and_acyclicity() -> None:
    wl = _build_many_taxa_wordlist(("A", "B", "C", "D", "E"))
    ws = FamilyWorkspace(wl)

    propose_clade(
        ws,
        rationale="Group A and B into Proto_AB.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=(
            OrderedSoundRuleSpec(rationale="Clade rule AB1 on Proto_AB.", rule_id="AB1", dsl="p > f / _"),
        ),
    )
    propose_clade(
        ws,
        rationale="Group C and D into Proto_CD leaving E in Root polytomy.",
        parent_id="Root",
        children=("C", "D"),
        proposed_node_id="Proto_CD",
    )
    # Seed daughter rule on Proto_AB->B to verify prepending on unary collapse
    ws.commit_mutation(
        "seed_b_rule",
        "Add daughter rule B1 on Proto_AB->B.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->B": (
                    OrderedSoundRule(rule_id="B1", dsl="t > d / _", rationale="Daughter voicing in B."),
                ),
            }
        },
    )

    # 1. Acyclicity check: cannot move Proto_AB under itself or a descendant
    with pytest.raises(ToolInputError) as exc_cycle:
        move_subclade(
            ws,
            rationale="Attempt illegal self-cycle moving Proto_AB under Proto_AB.",
            node_id="Proto_AB",
            new_parent_id="Proto_AB",
        )
    assert exc_cycle.value.code == "topology-cycle"

    # 2. Relocate E from 3-child Root into Proto_CD (no unary collapse)
    mv1 = move_subclade(
        ws,
        rationale="Relocate E under Proto_CD based on shared innovations.",
        node_id="E",
        new_parent_id="Proto_CD",
    )
    assert mv1["collapsed_unary_parent_id"] is None
    assert ws.current_snapshot.nodes["Root"].children == ("Proto_AB", "Proto_CD")
    assert ws.current_snapshot.nodes["Proto_CD"].children == ("C", "D", "E")

    # 3. Binary Root guard: moving Proto_AB into Proto_CD would leave Root with 1 child -> REJECT!
    with pytest.raises(ToolInputError) as exc_bin_root:
        move_subclade(
            ws,
            rationale="Attempt moving Proto_AB out of binary Root into Proto_CD.",
            node_id="Proto_AB",
            new_parent_id="Proto_CD",
        )
    assert exc_bin_root.value.code == "invalid-topology-operation"

    # 4. Unary old parent rejection when dissolve_unary_old_parent=False
    with pytest.raises(ToolInputError) as exc_unary:
        move_subclade(
            ws,
            rationale="Move A out of 2-child Proto_AB with unary collapse disabled.",
            node_id="A",
            new_parent_id="Proto_CD",
            dissolve_unary_old_parent=False,
        )
    assert exc_unary.value.code == "invalid-topology-operation"

    # 5. Unary old parent auto-collapse when dissolve_unary_old_parent=True
    mv2 = move_subclade(
        ws,
        rationale="Move A to Proto_CD and auto-collapse unary Proto_AB into Root.",
        node_id="A",
        new_parent_id="Proto_CD",
        dissolve_unary_old_parent=True,
    )
    assert mv2["collapsed_unary_parent_id"] == "Proto_AB"
    assert mv2["collapsed_archive_id"] == "arch1"
    snap = ws.current_snapshot
    assert "Proto_AB" not in snap.nodes
    assert snap.nodes["Root"].children == ("B", "Proto_CD")
    assert snap.nodes["Proto_CD"].children == ("C", "D", "E", "A")
    # Collapsed Proto_AB rule AB1 prepended ahead of B1 on Root->B!
    assert [r.rule_id for r in snap.branch_rules["Root->B"]] == ["AB1", "B1"]

    # 6. Nested sibling-move unary collapse: Root -> (Outer(A, Inner(B, C)), D) moving A into Inner!
    ws2 = FamilyWorkspace(_build_many_taxa_wordlist(("A", "B", "C", "D")))
    propose_clade(
        ws2,
        rationale="Create Inner(B, C).",
        parent_id="Root",
        children=("B", "C"),
        proposed_node_id="Inner",
    )
    propose_clade(
        ws2,
        rationale="Create Outer(A, Inner).",
        parent_id="Root",
        children=("A", "Inner"),
        proposed_node_id="Outer",
        defining_rules=(
            OrderedSoundRuleSpec(rationale="Outer shift p > f.", rule_id="O1", dsl="p > f / _"),
        ),
    )
    mv_nested = move_subclade(
        ws2,
        rationale="Move A into its sibling clade Inner, auto-collapsing unary Outer.",
        node_id="A",
        new_parent_id="Inner",
        dissolve_unary_old_parent=True,
    )
    assert mv_nested["collapsed_unary_parent_id"] == "Outer"
    assert "Outer" not in ws2.current_snapshot.nodes
    assert set(ws2.current_snapshot.nodes["Root"].children) == {"Inner", "D"}
    assert set(ws2.current_snapshot.nodes["Inner"].children) == {"B", "C", "A"}
    assert [r.rule_id for r in ws2.current_snapshot.branch_rules["Root->Inner"]] == ["O1"]


# =============================================================================
# Integration: FamilySessionOrchestrator, Prompt Loader & Interruptibility
# =============================================================================


def test_family_session_orchestrator_executes_topology_tools_and_interruptibility() -> None:
    # 1. Verify InterruptibilityClass mappings for all 7 M3 topology tools
    assert classify_tool_interruptibility("propose_clade") is InterruptibilityClass.A2
    assert classify_tool_interruptibility("move_subclade") is InterruptibilityClass.A2
    assert classify_tool_interruptibility("reroot_tree") is InterruptibilityClass.A2
    assert classify_tool_interruptibility("dissolve_clade") is InterruptibilityClass.A1
    assert classify_tool_interruptibility("revert_workspace") is InterruptibilityClass.A1
    assert classify_tool_interruptibility("test_clade_consistency") is InterruptibilityClass.C
    assert classify_tool_interruptibility("diagnose_root_asymmetries") is InterruptibilityClass.C

    # 2. Verify dedicated family workspace prompt loader keeps fixed-tree instructions separate
    fam_prompt = load_family_workspace_instructions()
    fixed_prompt = load_agent_instructions()
    assert fam_prompt == DEFAULT_FAMILY_SYSTEM_INSTRUCTIONS
    assert fam_prompt != fixed_prompt
    for required_concept in (
        "initial_polytomy",
        "propose_clade",
        "test_clade_consistency",
        "dissolve_clade",
        "reopen_archived_id",
        "diagnose_root_asymmetries",
        "reroot_tree",
        "revert_workspace",
        "CompactionNotebook",
    ):
        assert required_concept in fam_prompt

    # Verify fixed-tree default_tool_registry() does not include workspace/topology-exclusive tools
    fixed_names = {d.name for d in default_tool_registry().definitions()}
    ws_names = {d.name for d in default_workspace_tool_registry().definitions()}
    topology_and_workspace_exclusive = {
        "read_working_board",
        "set_board_focus",
        "query_workspace_ledger",
        "compact_context",
        "propose_clade",
        "test_clade_consistency",
        "dissolve_clade",
        "move_subclade",
        "diagnose_root_asymmetries",
        "reroot_tree",
        "revert_workspace",
        "edit_branch_rules",
        "verify_branch_derivation",
        "verify_family_derivation",
        "survey_node_dossier",
        "commit_node_proto_lexicon",
    }
    assert topology_and_workspace_exclusive <= ws_names
    assert fixed_names.isdisjoint(topology_and_workspace_exclusive)

    # 3. Run FamilySessionOrchestrator through a full scripted topology exploration sequence
    wl = _build_canonical_abcd_wordlist()
    ws = FamilyWorkspace(wl)
    tool_outputs: list[dict[str, Any]] = []

    scripted_turns: list[tuple[LLMToolCall, ...]] = [
        (
            LLMToolCall(
                call_id="t1-propose-ac",
                name="propose_clade",
                arguments={
                    "rationale": "Test grouping A and C based on P3 palatalization k > ʃ / _ i.",
                    "parent_id": "Root",
                    "children": ["A", "C"],
                    "proposed_node_id": "Proto_AC",
                    "defining_rules": [
                        {
                            "rationale": "Shared velar palatalization before i.",
                            "rule_id": "AC1",
                            "dsl": "k > ʃ / _ i",
                        }
                    ],
                },
            ),
            LLMToolCall(
                call_id="t1-test-ac",
                name="test_clade_consistency",
                arguments={"node_id": "Proto_AC"},
            ),
        ),
        (
            LLMToolCall(
                call_id="t2-dissolve-ac",
                name="dissolve_clade",
                arguments={
                    "rationale": "Proto_AC creates >=45 cross-branch homoplasy conflicts across P1+P2+P4.",
                    "node_id": "Proto_AC",
                    "conflict_evidence_summary": "45+ conflicts supporting (A,B) vs (C,D).",
                },
            ),
            LLMToolCall(
                call_id="t2-propose-west",
                name="propose_clade",
                arguments={
                    "rationale": "P1 (*p>f), P2 (*t>θ), and merger W3 (*q,*k>k) unite A and B.",
                    "parent_id": "Root",
                    "children": ["A", "B"],
                    "proposed_node_id": "Proto_West",
                    "defining_rules": [
                        {"rationale": "Labial spirantization.", "rule_id": "W1", "dsl": "p > f / _"},
                        {"rationale": "Uvular merger.", "rule_id": "W3", "dsl": "q > k / _"},
                    ],
                },
            ),
            LLMToolCall(
                call_id="t2-propose-east",
                name="propose_clade",
                arguments={
                    "rationale": "E1 (*t>s) and E2 (*q>χ) unite C and D as Proto_East.",
                    "parent_id": "Root",
                    "children": ["C", "D"],
                    "proposed_node_id": "Proto_East",
                },
            ),
        ),
        (
            LLMToolCall(
                call_id="t3-diag-root",
                name="diagnose_root_asymmetries",
                arguments={},
            ),
            LLMToolCall(
                call_id="t3-reroot",
                name="reroot_tree",
                arguments={
                    "rationale": "Irreversible merger *q,*k>k in Proto_West vs χ/k in Proto_East confirms root between clades.",
                    "asymmetry_evidence_summary": "Merger asymmetry rules out rooting inside Proto_West.",
                    "target_mode": "split_edge",
                    "edge_parent_id": "Root",
                    "edge_child_id": "Proto_West",
                    "declare_root_ambiguous": False,
                },
            ),
        ),
    ]

    class _ScriptedTopologyProvider:
        model = "scripted/m3-topology-e2e"
        step = 0

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            for msg in messages:
                if msg.role.value == "tool" and msg.content:
                    try:
                        parsed = json.loads(msg.content)
                    except json.JSONDecodeError:
                        continue
                    if parsed not in tool_outputs:
                        tool_outputs.append(parsed)
            if self.step < len(scripted_turns):
                calls = scripted_turns[self.step]
                self.step += 1
                return ProviderResponse(
                    message=LLMMessage(role=MessageRole.ASSISTANT, tool_calls=calls),
                    metadata=ProviderResponseMetadata(
                        usage=ProviderUsage(
                            input_tokens=6_000 + self.step * 500,
                            output_tokens=200,
                        )
                    ),
                )
            return ProviderResponse(
                message=LLMMessage(
                    role=MessageRole.ASSISTANT,
                    content="Topology converged: Root -> (Proto_West(A, B), Proto_East(C, D)).",
                ),
                metadata=ProviderResponseMetadata(
                    usage=ProviderUsage(input_tokens=8_000, output_tokens=80)
                ),
            )

    orch = FamilySessionOrchestrator(_ScriptedTopologyProvider(), ws)
    res = orch.run()
    assert res.final_rev == 5  # propose_ac(1) -> dissolve_ac(2) -> propose_west(3) -> propose_east(4) -> reroot(5)
    assert set(ws.current_snapshot.nodes["Root"].children) == {"Proto_West", "Proto_East"}
    assert len(ws.current_snapshot.archived_clades) == 1
    assert ws.current_snapshot.archived_clades[0].dissolved_node_id == "Proto_AC"

    # Checkpoint v4.0 export & resume preserves topology, archives, and root_ambiguity_declared
    ckpt_state = orch.export_workspace_checkpoint_state()
    resumed = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        _ScriptedTopologyProvider(),
        ckpt_state,
    )
    assert resumed.workspace.rev == 5
    assert set(resumed.workspace.current_snapshot.nodes["Root"].children) == {
        "Proto_West",
        "Proto_East",
    }
    assert len(resumed.workspace.current_snapshot.archived_clades) == 1
    assert resumed.workspace.root_ambiguity_declared is False
