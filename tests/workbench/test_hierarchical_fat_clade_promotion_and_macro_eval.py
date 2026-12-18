"""Milestone 7 Verification Gates: Hierarchical 'Fat Clade' Scaling (> 15 Taxa),
PromotedCladeDossier, Epistemic Promotion Tools, Full-Family Stitching & 25+ Taxa SynthPhylo Eval.

Covers all 5 §10.2 M7 gates plus recursive Stage-3 decomposition, Stage-1 LLM triage,
and CLI --hierarchical-threshold / fixed-tree configuration_sha256 invariance:
1. test_promoted_clade_dossier_exports_topk_ambiguous_slots_and_relic_archaisms
2. test_emend_form_orthography_rejects_llm_reconstructed_points_to_revise_promoted
3. test_inspect_clade_witnesses_lazy_checkpoint_and_revise_promoted_proto_form
4. test_hierarchical_3stage_macro_family_25_taxa_preserves_isolates_and_stitches
5. test_macro_family_synthphylo_eval_end_to_end
6. test_recursive_stage3_decomposition_and_stage1_llm_triage
7. test_cli_hierarchical_threshold_and_fixed_tree_configuration_sha256_invariance
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import pycldf
import pytest
from pydantic import ValidationError

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.family_orchestrator import FamilySessionOrchestrator
from cognate_reconstruction.agent.hierarchical_orchestrator import (
    DEFAULT_HIERARCHICAL_THRESHOLD,
    HierarchicalFamilyOrchestrator,
    _save_workspace_v4_checkpoint,
    compute_macro_triage_diagnostics,
    propose_deterministic_macro_triage_partition,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)
from cognate_reconstruction.agent.tools.contact_tools import (
    MarkBorrowingArgs,
    mark_borrowing_tool as mark_borrowing,
)
from cognate_reconstruction.agent.tools.lexical_repair_tools import (
    EmendFormOrthographyArgs,
    emend_form_orthography_tool,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    WorkspaceGetAlignmentsArgs,
    WorkspacePolarizeArgs,
    WorkspaceSummarizeCorrespondencesArgs,
    workspace_get_alignments,
    workspace_polarize,
    workspace_summarize_correspondences,
)
from cognate_reconstruction.agent.tools.promotion_tools import (
    InspectCladeWitnessesArgs,
    RevisePromotedProtoFormArgs,
    inspect_clade_witnesses,
    revise_promoted_proto_form,
)
from cognate_reconstruction.agent.tools.topology_tools import (
    OrderedSoundRuleSpec,
    ProposeCladeArgs,
    TestCladeConsistencyArgs,
    propose_clade_tool as propose_clade,
    test_clade_consistency_tool as run_clade_consistency,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    default_workspace_tool_registry,
)
from cognate_reconstruction.evaluation.substance_critic import (
    audit_workspace_run_directory,
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.evaluation.synthphylo_eval import (
    evaluate_synthphylo_reconstruction,
    workspace_to_synthphylo_submission,
)
from cognate_reconstruction.forward.verifier import (
    verify_branch_derivation,
    verify_family_derivation,
)
from cognate_reconstruction.ingestion.synthphylo import (
    compute_cldf_directory_sha256,
    load_synthphylo_solver_input,
    load_synthphylo_truth_bundle,
    verify_zero_leakage_bundle,
)
from cognate_reconstruction.schemas.promotion import (
    HierarchicalRunManifest,
    MacroTriageCladeSpec,
    MacroTriagePartition,
    PromotedCladeDossier,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    CognateClusterState,
    NodeProtoLexiconState,
)
from cognate_reconstruction.traversal.checkpoint import CheckpointStore
from cognate_reconstruction.workspace.promotion import (
    compile_promoted_clade_dossier,
    compose_stage3_wordlist_input,
    stitch_hierarchical_workspace,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _mk_response(
    *,
    content: str = "",
    tool_calls: tuple[LLMToolCall, ...] = (),
    input_tokens: int = 8_000,
    output_tokens: int = 250,
) -> ProviderResponse:
    return ProviderResponse(
        message=LLMMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            tool_calls=tool_calls,
        ),
        metadata=ProviderResponseMetadata(
            provider_id="scripted",
            model_id="mock-m7-model",
            finish_reason="tool_calls" if tool_calls else "stop",
            usage=ProviderUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
                cost_usd=0.001,
            ),
        ),
    )


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _build_stage2_west_clade_workspace() -> FamilyWorkspace:
    """Build a realistic 7-daughter Stage-2 West clade (W01..W07) exhibiting all 4 §9.3 promotion invariants.

    - W01..W06 (Sub_Young) undergo o > a / _ (merging *a, *o > a) and q > k / _ and final-vowel apocope on some stems.
    - W07 (conservative mountain daughter) retains archaic uvular q and back vowel o (`q o l u` on C052,
      excluded from the majority cognate cluster of W01..W06 `k a l u`) and retains full stems.
    - W02:C010:1 is quarantined as an intra-clade loan from W01.
    - C012 has ALL daughter forms quarantined as intra-clade loans (must NOT be promoted!).
    """
    taxa = tuple(TaxonSpec(taxon_id=f"W0{i}", origin="attested") for i in range(1, 8))
    concept_ids = (
        "C001", "C002", "C003", "C004", "C005",
        "C006", "C007", "C008", "C009", "C010",
        "C052", "C012",
    )
    # Proto-forms at Stage-2 Root:
    # C001..C009: unambiguous inherited roots (W07 agrees with W01..W06 on vowel a in C001!)
    # C052: Stage-2 majority reconstructs rank-1 *k a l u (with beam rank-2 *k o l u, rank-3 *k e l u),
    #       while W01..W06 have `k a l u` and conservative W07 has `q o l u` (excluded from majority cluster!)
    base_roots: dict[str, tuple[str, ...]] = {
        "C001": ("f", "a", "θ", "a"),
        "C002": ("f", "i", "n", "a"),
        "C003": ("m", "a", "l", "u"),
        "C004": ("t", "i", "k", "a"),
        "C005": ("n", "u", "m", "a"),
        "C006": ("s", "a", "r", "i"),
        "C007": ("p", "i", "l", "u"),
        "C008": ("l", "a", "n", "u"),
        "C009": ("k", "i", "t", "a"),
        "C010": ("m", "i", "r", "a"),
        "C052": ("k", "a", "l", "u"),
        "C012": ("z", "e", "b", "u"),
    }

    forms: list[InputForm] = []
    for i in range(1, 8):
        tid = f"W0{i}"
        for cid in concept_ids:
            segs = base_roots[cid]
            if tid == "W07":
                if cid == "C052":
                    segs = ("q", "o", "l", "u")  # conservative archaic uvular q + unmerged o!
                elif cid == "C003":
                    segs = ("m", "a", "l", "u", "n")  # preserves archaic coda -n eroded in W01..W06!
            else:
                if cid == "C010" and tid == "W02":
                    segs = ("b", "e", "g", "a")  # intra-clade loan from W01
            forms.append(
                InputForm(
                    form_id=f"{tid}:{cid}:1",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=segs,
                    origin="attested",
                )
            )

    wl = WordlistInput(
        dataset_id="west_stage2_test",
        taxa=taxa,
        concept_ids=concept_ids,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)

    # Group W01..W06 under Sub_Young with defining merger rule o > a / _ (leaving W07 as conservative sister!)
    propose_clade(
        ProposeCladeArgs(
            rationale="W01..W06 share unconditioned vowel merger o > a / _ while conservative W07 retains o.",
            parent_id="Root",
            children=("W01", "W02", "W03", "W04", "W05", "W06"),
            proposed_node_id="Sub_Young",
            defining_rules=(
                OrderedSoundRuleSpec(
                    rationale="Shared merger of *o into a across Sub_Young daughters.",
                    rule_id="Y1",
                    operation="substitute",
                    dsl="o > a / _",
                ),
            ),
        ),
        ws,
        "call-propose-young",
    )

    # Quarantine intra-clade loan W02:C010:1 (from W01) and ALL forms of C012 as intra-clade loans
    mark_borrowing(
        MarkBorrowingArgs(
            rationale="W02:C010:1 is an intra-clade loanword borrowed from sister W01.",
            form_id="W02:C010:1",
            status="borrowed",
            donor="W01",
        ),
        ws,
        "call-loan-c010",
    )
    for i in range(1, 8):
        donor = "W02" if i == 1 else "W01"
        mark_borrowing(
            MarkBorrowingArgs(
                rationale=f"W0{i}:C012:1 is a late intra-clade wanderwort spread between West daughters.",
                form_id=f"W0{i}:C012:1",
                status="borrowed",
                donor=donor,
            ),
            ws,
            f"call-loan-c012-{i}",
        )

    # Ensure C052 has W01..W06 in majority cluster and W07 in its own singleton cluster (excluded from majority!)
    # and commit Root & Sub_Young proto-lexicons with top-K beam candidates on Root!
    def _set_clusters_and_protos(snap: Any, alloc: Any) -> dict[str, Any]:
        cgs = {
            cid_k: cg
            for cid_k, cg in snap.cognate_clusters.items()
            if cg.concept_id != "C052"
        }
        cg_maj = alloc.next_cognate_cluster_id()
        cgs[cg_maj] = CognateClusterState(
            cluster_id=cg_maj,
            concept_id="C052",
            form_ids=tuple(f"W0{i}:C052:1" for i in range(1, 7)),
            origin="agent_edited",
            rationale="Majority young-West cluster k a l u.",
            updated_at_rev=snap.rev + 1,
        )
        cg_rel = alloc.next_cognate_cluster_id()
        cgs[cg_rel] = CognateClusterState(
            cluster_id=cg_rel,
            concept_id="C052",
            form_ids=("W07:C052:1",),
            origin="agent_edited",
            rationale="Conservative single-daughter witness W07 q o l u.",
            updated_at_rev=snap.rev + 1,
        )

        # Also ensure C001 has ALL 7 daughters (including W07!) in one majority cluster so C001 is disambiguated!
        cgs = {k: v for k, v in cgs.items() if v.concept_id != "C001"}
        cg_c1 = alloc.next_cognate_cluster_id()
        cgs[cg_c1] = CognateClusterState(
            cluster_id=cg_c1,
            concept_id="C001",
            form_ids=tuple(f"W0{i}:C001:1" for i in range(1, 8)),
            origin="agent_edited",
            rationale="All 7 West daughters (including unmerged W07) attest vowel a in C001.",
            updated_at_rev=snap.rev + 1,
        )

        root_protos = {cid: segs for cid, segs in base_roots.items()}
        root_beam: dict[str, tuple[tuple[tuple[str, ...], float], ...]] = {
            cid: ((segs, 0.92),) for cid, segs in root_protos.items()
        }
        root_beam["C052"] = (
            (("k", "a", "l", "u"), 0.72),
            (("k", "o", "l", "u"), 0.21),
            (("k", "e", "l", "u"), 0.07),
        )
        sub_protos = {cid: segs for cid, segs in base_roots.items() if cid != "C012"}

        lexicons = dict(snap.node_proto_lexicons)
        lexicons["Sub_Young"] = NodeProtoLexiconState(
            node_id="Sub_Young",
            committed_at_rev=snap.rev + 1,
            proto_forms_by_concept=sub_protos,
            reconstructed_concept_count=len(sub_protos),
            total_target_concepts=len(concept_ids),
            unaccounted_column_rate=0.0,
            forward_exact_match_rate=0.98,
            status="finalized",
        )
        lexicons["Root"] = NodeProtoLexiconState(
            node_id="Root",
            committed_at_rev=snap.rev + 1,
            proto_forms_by_concept=root_protos,
            beam_candidates_by_concept=root_beam,
            reconstructed_concept_count=len(root_protos),
            total_target_concepts=len(concept_ids),
            unaccounted_column_rate=0.0,
            forward_exact_match_rate=0.95,
            status="finalized",
        )
        return {
            "cognate_clusters": cgs,
            "node_proto_lexicons": lexicons,
        }

    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Finalize Stage-2 Proto_West clade reconstruction with top-K beams.",
        _set_clusters_and_protos,
    )
    return ws


# ===========================================================================
# Gate 1: PromotedCladeDossier exports top-K, ambiguous_slots, loan stripping & relics
# ===========================================================================


def test_promoted_clade_dossier_exports_topk_ambiguous_slots_and_relic_archaisms() -> None:
    """§10.2 M7 Gate 1: All 4 Mandatory Promotion Invariants + strict schema validators."""
    ws = _build_stage2_west_clade_workspace()
    dossier = compile_promoted_clade_dossier(
        ws,
        subsession_id="s1",
        promoted_taxon_id="Proto_West",
        checkpoint_ref="/tmp/mock/subsessions/s1/checkpoint.json",
        top_k=5,
        r07_tier1_defects=0,
    )

    assert dossier.schema_version == "promoted-clade-dossier-v1"
    assert dossier.subsession_id == "s1"
    assert dossier.taxon_spec.taxon_id == "Proto_West"
    assert dossier.taxon_spec.origin == "llm_reconstructed"
    assert dossier.taxon_spec.subsession_id == "s1"
    assert len(dossier.taxon_spec.member_leaf_ids) == 7
    assert dossier.taxon_spec.subsession_checkpoint_ref == "/tmp/mock/subsessions/s1/checkpoint.json"
    assert "q" in dossier.taxon_spec.promoted_inventory
    assert "o" in dossier.taxon_spec.promoted_inventory

    # Invariant 1: Top-K candidate preservation (rank 1 in primary_forms, rank 2..K in runner_up_candidates)
    c052_primary = dossier.primary_form_for_concept("C052")
    assert c052_primary is not None
    assert c052_primary.candidate_rank == 1
    assert c052_primary.witness_role == "primary_proto"
    assert c052_primary.segments == ("k", "a", "l", "u")
    assert c052_primary.witness_support_count == 6

    c052_runners = [r for r in dossier.runner_up_candidates if r.concept_id == "C052"]
    assert len(c052_runners) == 2
    assert [r.candidate_rank for r in c052_runners] == [2, 3]
    assert c052_runners[0].segments == ("k", "o", "l", "u")
    assert c052_runners[1].segments == ("k", "e", "l", "u")

    # Invariant 2: Rule-derived + Root-beam ambiguous_slots merger tagging
    assert 1 in c052_primary.ambiguous_slots
    assert set(c052_primary.ambiguous_slots[1]) >= {"a", "o"}
    assert any("*a, *o > a" in line or "*o" in line for line in dossier.clade_internal_merger_summary)

    # Disambiguated concept C001 (where unmerged W07 IS in majority cluster with 'a') stays unambiguous!
    c001_primary = dossier.primary_form_for_concept("C001")
    assert c001_primary is not None
    assert c001_primary.ambiguous_slots == {}

    # Invariant 3: Pre-quarantined intra-clade loan stripping
    # W02:C010:1 + 7 forms in C012 = 8 intra-clade loans stripped; 100%-loaned C012 excluded from primary_forms!
    assert dossier.stripped_intra_clade_loan_count == 8
    assert dossier.primary_form_for_concept("C012") is None
    assert all(f.concept_id != "C012" for f in dossier.relic_archaism_forms)
    # Borrowed W02:C010:1 must NOT appear as a relic archaism!
    assert all(f.segments != ("b", "e", "g", "a") for f in dossier.relic_archaism_forms)

    # Invariant 4: Conservative relic_archaism witness promotion (W07 q o l u on C052 and coda-preserving m a l u n on C003!)
    c052_relics = [f for f in dossier.relic_archaism_forms if f.concept_id == "C052"]
    assert len(c052_relics) == 1
    assert c052_relics[0].origin == "llm_reconstructed"
    assert c052_relics[0].witness_role == "relic_archaism"
    assert c052_relics[0].witness_support_count == 1
    assert c052_relics[0].segments == ("q", "o", "l", "u")
    assert c052_relics[0].candidate_rank == 4  # right after rank 1 primary + ranks 2,3 runner-ups!

    # Strict schema validation checks on PromotedCladeDossier & MacroTriagePartition
    with pytest.raises(ValidationError):
        PromotedCladeDossier(
            subsession_id="s1",
            taxon_spec=TaxonSpec(taxon_id="Bad_Attested", origin="attested"),
            primary_forms=(c052_primary,),
        )
    with pytest.raises(ValidationError):
        MacroTriagePartition(
            rationale="Valid sixteen+ character triage rationale.",
            dataset_id="d1",
            hierarchical_threshold=3,
            fat_clades=(
                MacroTriageCladeSpec(
                    rationale="Oversized clade exceeding threshold of 3.",
                    clade_id="TooBig",
                    subsession_id="s1",
                    member_taxon_ids=("T1", "T2", "T3", "T4"),
                ),
            ),
            untouched_isolates=("T5",),
        )
    with pytest.raises(ValidationError):
        MacroTriagePartition(
            rationale="Duplicate taxon assigned to both clade and isolate.",
            dataset_id="d1",
            hierarchical_threshold=15,
            fat_clades=(
                MacroTriageCladeSpec(
                    rationale="Two taxa grouped together.",
                    clade_id="Clade_A",
                    subsession_id="s1",
                    member_taxon_ids=("T1", "T2"),
                ),
            ),
            untouched_isolates=("T2",),
        )


# ===========================================================================
# Gate 2: Bidirectional epistemic boundary (§7.1 & §7.3–7.4)
# ===========================================================================


def test_emend_form_orthography_rejects_llm_reconstructed_points_to_revise_promoted() -> None:
    """§10.2 M7 Gate 2: Strict bidirectional epistemic boundary between attested and llm_reconstructed."""
    concept_ids = tuple(f"C{i:03d}" for i in range(1, 11))
    forms: list[InputForm] = []
    for i, cid in enumerate(concept_ids):
        forms.append(
            InputForm(
                form_id=f"Proto_West:{cid}:k1",
                taxon_id="Proto_West",
                concept_id=cid,
                segments=("k", "a", "l", "u") if i == 0 else ("f", "a", "θ", "a"),
                origin="llm_reconstructed",
                candidate_rank=1,
                confidence=0.82,
                ambiguous_slots={1: ("a", "o")} if i == 0 else {},
                witness_role="primary_proto",
                witness_support_count=6,
            )
        )
        if i == 0:
            forms.append(
                InputForm(
                    form_id="Proto_West:C001:relic:W07",
                    taxon_id="Proto_West",
                    concept_id=cid,
                    segments=("q", "o", "l", "u"),
                    origin="llm_reconstructed",
                    candidate_rank=3,
                    confidence=0.20,
                    witness_role="relic_archaism",
                    witness_support_count=1,
                )
            )
        forms.append(
            InputForm(
                form_id=f"Lang_E:{cid}:1",
                taxon_id="Lang_E",
                concept_id=cid,
                segments=("q", "o", "l", "u") if i == 0 else ("p", "a", "t", "h", "a") if i == 1 else ("p", "a", "t", "a"),
                origin="attested",
            )
        )

    wl = WordlistInput(
        dataset_id="epistemic_boundary_test",
        taxa=(
            TaxonSpec(
                taxon_id="Proto_West",
                origin="llm_reconstructed",
                subsession_id="s1",
                member_leaf_ids=("W01", "W02", "W03", "W04", "W05", "W06"),
                promoted_inventory=("f", "k", "q", "θ", "l", "a", "o", "u"),
            ),
            TaxonSpec(taxon_id="Lang_E", origin="attested"),
        ),
        concept_ids=concept_ids,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)

    # 1. emend_form_orthography MUST hard-reject llm_reconstructed primary AND relic forms,
    #    explicitly pointing to inspect_clade_witnesses AND revise_promoted_proto_form!
    for forbidden_fid, orig_segs in (
        ("Proto_West:C001:k1", ("k", "a", "l", "u")),
        ("Proto_West:C001:relic:W07", ("q", "o", "l", "u")),
    ):
        with pytest.raises(ToolInputError) as exc_info:
            emend_form_orthography_tool(
                EmendFormOrthographyArgs(
                    rationale="Attempting to emend promoted proto form via orthography tool.",
                    ruling_out_untouched_retention="Claims this cannot be untouched retention across daughters.",
                    ruling_out_unrecognized_conditioning="Claims no conditioning environment produces this vowel.",
                    ruling_out_borrowing_or_analogy="Claims no contact donor exists for this lexical item.",
                    form_id=forbidden_fid,
                    error_kind="fieldwork_typo",
                    original_segments=orig_segs,
                    emended_segments=("q", "o", "l", "u"),
                ),
                ws,
                "call-bad-emend",
            )
        err = exc_info.value
        assert err.code == "orthography-emendation-forbidden-origin"
        assert "inspect_clade_witnesses" in str(err)
        assert "revise_promoted_proto_form" in str(err)

    # 2. Reverse direction: inspect_clade_witnesses & revise_promoted_proto_form MUST reject attested Lang_E!
    with pytest.raises(ToolInputError) as exc_inspect:
        inspect_clade_witnesses(
            InspectCladeWitnessesArgs(taxon_id="Lang_E", concept_id="C001"),
            ws,
            "call-bad-inspect",
        )
    assert exc_inspect.value.code == "promotion-tool-forbidden-origin"

    with pytest.raises(ToolInputError) as exc_revise:
        revise_promoted_proto_form(
            RevisePromotedProtoFormArgs(
                rationale="Trying to revise an attested isolate taxon via promotion tool.",
                taxon_id="Lang_E",
                concept_id="C001",
                revised_segments=("k", "o", "l", "u"),
            ),
            ws,
            "call-bad-revise",
        )
    assert exc_revise.value.code == "promotion-tool-forbidden-origin"

    # 3. Legitimate emend_form_orthography on attested Lang_E:C002:1 ('th' digraph) STILL succeeds!
    em_res = emend_form_orthography_tool(
        EmendFormOrthographyArgs(
            rationale="Isolated 'th' digraph transcription for /θ/ in attested Lang_E:C002:1.",
            ruling_out_untouched_retention="Lang_E lacks consonant cluster /t h/ everywhere else in the attested lexicon.",
            ruling_out_unrecognized_conditioning="All other medial coronal contexts in Lang_E use single segment t, never th.",
            ruling_out_borrowing_or_analogy="No sister clade has a /t h/ cluster; matches inherited *pata cognate.",
            form_id="Lang_E:C002:1",
            error_kind="digraph_typo",
            original_segments=("p", "a", "t", "h", "a"),
            emended_segments=("p", "a", "t", "a"),
        ),
        ws,
        "call-ok-emend",
    )
    assert em_res.emendation_id == "e1"

    # 4. Conditional tool registration: auto-registered when llm_reconstructed present, 0 tokens when pure attested!
    class _DummyProvider:
        def complete(self, *args: Any, **kwargs: Any) -> ProviderResponse:
            return _mk_response(content="stop")

    orch_stage3 = FamilySessionOrchestrator(_DummyProvider(), ws)  # type: ignore[arg-type]
    stage3_tool_names = {d.name for d in orch_stage3.registry.definitions()}
    assert "inspect_clade_witnesses" in stage3_tool_names
    assert "revise_promoted_proto_form" in stage3_tool_names

    pure_attested_ws = _build_stage2_west_clade_workspace()
    orch_stage2 = FamilySessionOrchestrator(_DummyProvider(), pure_attested_ws)  # type: ignore[arg-type]
    stage2_tool_names = {d.name for d in orch_stage2.registry.definitions()}
    assert "inspect_clade_witnesses" not in stage2_tool_names
    assert "revise_promoted_proto_form" not in stage2_tool_names


# ===========================================================================
# Gate 3: Lazy checkpoint drill-down + revise_promoted_proto_form + units-v3 rebind
# ===========================================================================


def test_inspect_clade_witnesses_lazy_checkpoint_and_revise_promoted_proto_form(
    tmp_path: Path,
) -> None:
    """§10.2 M7 Gate 3 + §11.2 Trace: Lazy v4.0 checkpoint drill-down, pr1 commit, localized units-v3 rebind."""
    # Archive Stage-2 Proto_West as a real FamilyCheckpoint v4.0 + dossier.json on disk
    west_ws = _build_stage2_west_clade_workspace()
    s1_dir = tmp_path / "subsessions" / "s1"
    s1_dir.mkdir(parents=True, exist_ok=True)
    s1_cp_path = s1_dir / "checkpoint.json"
    _save_workspace_v4_checkpoint(
        s1_cp_path,
        west_ws,
        run_id="test-s1",
        finalized=True,
    )
    west_dossier = compile_promoted_clade_dossier(
        west_ws,
        subsession_id="s1",
        promoted_taxon_id="Proto_West",
        checkpoint_ref=str(s1_cp_path),
        top_k=5,
        r07_tier1_defects=0,
    )
    (s1_dir / "dossier.json").write_text(
        west_dossier.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    # Build Stage-3 WordlistInput mixing Proto_West [LLM-RECON s1 | 7 lgs], Proto_East [LLM-RECON s2 | 8 lgs],
    # and untouched isolate Lang_E [ATTESTED]!
    stage3_concepts = tuple(f.concept_id for f in west_dossier.primary_forms)
    east_forms: list[InputForm] = []
    isolate_forms: list[InputForm] = []
    for p_form in west_dossier.primary_forms:
        cid = p_form.concept_id
        if cid == "C052":
            east_segs = ("χ", "o", "l", "u")
            iso_segs = ("q", "o", "l", "u")
        elif cid == "C001":
            east_segs = ("p", "a", "s", "a")
            iso_segs = ("p", "a", "t", "a")
        else:
            east_segs = p_form.segments
            iso_segs = p_form.segments
        east_forms.append(
            InputForm(
                form_id=f"Proto_East:{cid}:k1",
                taxon_id="Proto_East",
                concept_id=cid,
                segments=east_segs,
                origin="llm_reconstructed",
                candidate_rank=1,
                confidence=0.91,
                witness_role="primary_proto",
                witness_support_count=8,
            )
        )
        isolate_forms.append(
            InputForm(
                form_id=f"Lang_E:{cid}:1",
                taxon_id="Lang_E",
                concept_id=cid,
                segments=iso_segs,
                origin="attested",
            )
        )

    east_spec = TaxonSpec(
        taxon_id="Proto_East",
        origin="llm_reconstructed",
        subsession_id="s2",
        member_leaf_ids=tuple(f"E0{i}" for i in range(1, 9)),
        promoted_inventory=tuple(sorted({s for f in east_forms for s in f.segments})),
    )
    stage3_wl = WordlistInput(
        dataset_id="macro_stage3_bridge",
        taxa=(
            west_dossier.taxon_spec,
            east_spec,
            TaxonSpec(taxon_id="Lang_E", origin="attested"),
        ),
        concept_ids=stage3_concepts,
        forms=(
            *west_dossier.primary_forms,
            *west_dossier.relic_archaism_forms,
            *east_forms,
            *isolate_forms,
        ),
    )
    stage3_ws = FamilyWorkspace(stage3_wl)
    # Note: do NOT attach dossier in memory -> proves pure lazy disk read via subsession_checkpoint_ref!
    assert stage3_ws._subsession_checkpoint_cache == {}

    # 1. Pre-revision Stage-3 visibility: badges, *A[a|o], [relic_archaism], polarize & summarize_correspondences
    board_before = stage3_ws.render_working_board()
    assert "[LLM-RECON s1 | 7 lgs]" in board_before.topology_ascii
    assert "Lang_E [ATTESTED]" in board_before.topology_ascii

    sum_before = workspace_summarize_correspondences(
        WorkspaceSummarizeCorrespondencesArgs(node_id="Root", limit=100),
        stage3_ws,
        "call-sum-before",
    )
    assert any("*A[a|o]" in line for line in sum_before.ambiguous_slot_forms)
    assert any("[relic_archaism, n=1]" in line for line in sum_before.relic_archaism_forms)
    p_ids_before = {s.segments: s.set_id for s in sum_before.sets}

    aln_before = workspace_get_alignments(
        WorkspaceGetAlignmentsArgs(node_id="Root", concept_ids=("C052",)),
        stage3_ws,
        "call-aln-before",
    )
    assert any("*A[a|o]" in (r.rendered_with_slots or "") for r in aln_before.alignments[0].rows)
    assert any("[relic_archaism" in (r.rendered_with_slots or "") for r in aln_before.alignments[0].rows)

    # Polarize the (a, o, o) vowel correspondence on Root: ambiguous_slots={1: ('a', 'o')} makes 'o' score cleanly!
    pol_res = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Root", correspondence=("a", "o", "o")),
        stage3_ws,
        "call-pol",
    )
    assert pol_res.candidates[0].candidate_segment == "o"

    # 1b. Test clade consistency on Proto_WE, then capture Proto_WE's units-v3 P* IDs BEFORE pr1 revision!
    propose_clade(
        ProposeCladeArgs(
            rationale="Temporary grouping check over Proto_West and Proto_East.",
            parent_id="Root",
            children=("Proto_West", "Proto_East"),
            proposed_node_id="Proto_WE",
        ),
        stage3_ws,
        "call-prop-we",
    )
    cons_res = run_clade_consistency(
        TestCladeConsistencyArgs(node_id="Proto_WE"),
        stage3_ws,
        "call-cons",
    )
    assert cons_res.node_id == "Proto_WE"
    sum_we_before = workspace_summarize_correspondences(
        WorkspaceSummarizeCorrespondencesArgs(node_id="Proto_WE", limit=100),
        stage3_ws,
        "call-sum-we-before",
    )
    p_ids_we_before = {s.segments: s.set_id for s in sum_we_before.sets}

    # 2. Lazy zero-overhead checkpoint drill-down via inspect_clade_witnesses
    assert "Proto_West" not in stage3_ws._subsession_checkpoint_cache
    insp1 = inspect_clade_witnesses(
        InspectCladeWitnessesArgs(
            taxon_id="Proto_West",
            concept_id="C052",
            include_quarantined_loans=True,
            include_branch_derivations=True,
            max_candidates=5,
        ),
        stage3_ws,
        "call-inspect-1",
    )
    assert insp1.loaded_from_cache is False
    assert "Proto_West" in stage3_ws._subsession_checkpoint_cache
    assert insp1.active_segments == ("k", "a", "l", "u")
    assert "*A[a|o]" in insp1.active_rendered_with_slots
    assert len(insp1.candidates) == 4  # rank 1 primary, rank 2-3 runner-ups, rank 4 W07 relic!
    assert any(c.witness_role == "relic_archaism" and c.segments == ("q", "o", "l", "u") for c in insp1.candidates)
    assert len(insp1.attested_daughter_forms) == 7
    assert any(d.taxon_id == "W07" and d.segments == ("q", "o", "l", "u") for d in insp1.attested_daughter_forms)
    assert len(insp1.branch_derivations) == 7

    # Second call (on C010 with quarantined intra-clade loan W02:C010:1) hits RAM cache!
    insp2 = inspect_clade_witnesses(
        InspectCladeWitnessesArgs(
            taxon_id="Proto_West",
            concept_id="C010",
            include_quarantined_loans=True,
        ),
        stage3_ws,
        "call-inspect-2",
    )
    assert insp2.loaded_from_cache is True
    assert len(insp2.quarantined_intra_clade_loans) == 1
    assert insp2.quarantined_intra_clade_loans[0].form_id == "W02:C010:1"
    assert insp2.quarantined_intra_clade_loans[0].donor == "W01"

    # 3. Commit rationale-first revise_promoted_proto_form (elevating rank=4 relic q o l u!)
    raw_before = stage3_ws.forms_by_id["Proto_West:C052:k1"].segments
    rev_res = revise_promoted_proto_form(
        RevisePromotedProtoFormArgs(
            rationale=(
                "Proto_East (*χolu) and attested isolate Lang_E (qolu) independently agree on back "
                "vowel *o and initial uvular *q, disambiguating Proto_West ambiguous_slots and "
                "confirming conservative Stage-2 relic_archaism witness W07:C052:1."
            ),
            taxon_id="Proto_West",
            concept_id="C052",
            selected_candidate_rank=4,
            revised_segments=("q", "o", "l", "u"),
            witness_form_ids_cited=("W07:C052:1", "Proto_East:C052:k1", "Lang_E:C052:1"),
        ),
        stage3_ws,
        "call-revise-c052",
    )
    assert rev_res.revision_id == "pr1"
    assert rev_res.original_segments == ("k", "a", "l", "u")
    assert rev_res.revised_segments == ("q", "o", "l", "u")
    assert 1 in rev_res.cleared_ambiguous_slots
    # Raw InputForm.segments is strictly immutable (non-destructive overlay!)
    assert stage3_ws.forms_by_id["Proto_West:C052:k1"].segments == raw_before
    # Localized units-v3 Merkle re-binding affected ONLY C052 and preserved unaffected P* IDs!
    assert rev_res.rebind_summary is not None
    assert rev_res.rebind_summary.affected_concept_ids == ("C052",)
    assert rev_res.rebind_summary.unaffected_concept_count == len(stage3_concepts) - 1
    assert rev_res.rebind_summary.preserved_pattern_ratio >= 0.75

    # Active segments updated & ambiguous_slots cleared across alignments, dossier, board!
    aln_after = workspace_get_alignments(
        WorkspaceGetAlignmentsArgs(node_id="Proto_WE", concept_ids=("C052",)),
        stage3_ws,
        "call-aln-after",
    )
    pw_row = next(
        r
        for r in aln_after.alignments[0].rows
        if r.taxon_id == "Proto_West" and "[relic_archaism" not in (r.rendered_with_slots or "")
    )
    assert tuple(s for s in pw_row.aligned_segments if s is not None) == ("q", "o", "l", "u")
    assert "*A[" not in (pw_row.rendered_with_slots or "")

    sum_we_after = workspace_summarize_correspondences(
        WorkspaceSummarizeCorrespondencesArgs(node_id="Proto_WE", limit=100),
        stage3_ws,
        "call-sum-we-after",
    )
    # Unaffected correspondence patterns on Proto_WE kept their exact P* IDs!
    p_ids_we_after = {s.segments: s.set_id for s in sum_we_after.sets}
    shared_segs = set(p_ids_we_before) & set(p_ids_we_after)
    assert len(shared_segs) >= 5
    for seg_tuple in shared_segs:
        assert p_ids_we_after[seg_tuple] == p_ids_we_before[seg_tuple]

    board_after = stage3_ws.render_working_board()
    pw_rollup = next(r for r in board_after.node_rollups if r.node_id == "Proto_West")
    assert pw_rollup.repair_count == 1
    assert any("pr1 Proto_West:C052: kalu->qolu" in line for line in board_after.focused_repairs_summary)

    # Repeated revision on same (taxon_id, concept_id) updates pr1 in place keeping Stage-2 original_segments!
    rev2 = revise_promoted_proto_form(
        RevisePromotedProtoFormArgs(
            rationale="Test elevating runner-up rank 2 (*kolu) while verifying baseline original_segments preserved.",
            taxon_id="Proto_West",
            concept_id="C052",
            selected_candidate_rank=2,
            witness_form_ids_cited=("W07:C052:1",),
        ),
        stage3_ws,
        "call-revise-rank2",
    )
    assert rev2.revision_id == "pr1"
    assert rev2.original_segments == ("k", "a", "l", "u")
    assert rev2.revised_segments == ("k", "o", "l", "u")


# ===========================================================================
# 25-Language Macro-Family Synthetic Generator & Scripted Hierarchical Providers
# ===========================================================================


def _build_25_taxon_macro_family() -> tuple[
    WordlistInput,
    dict[str, tuple[str, ...]],  # root_forms
    dict[str, dict[str, tuple[str, ...]]],  # clade_true_protos: West, East, South
    dict[str, tuple[str, ...]],  # true_clade_leaves
]:
    """Construct a clean 25-language macro-family (8 West + 9 East + 7 South + 1 Isolate Lang_E).

    - Root -> Proto_West (8 lgs: W01..W08): p > f, t > θ, plus W01..W06 merge *q > k and *o > a on C015
      while conservative mountain daughter W07 retains `q o l u` (relic archaism!) and W08 matches majority!
    - Root -> Proto_East (9 lgs: E01..E09): t > s, q > χ
    - Root -> Proto_South (7 lgs: S01..S07): p > b, t > d, k > g
    - Lang_E (1 divergent archaic isolate): retains *p, *t, *q, *o on shared core concepts AND has
      divergent unique roots on 8 concepts so macro-triage cleanly preserves it as an untouched isolate!
    """
    concepts = tuple(f"C{i:03d}" for i in range(1, 17))
    root_forms: dict[str, tuple[str, ...]] = {
        "C001": ("p", "a", "t", "a"),
        "C002": ("p", "i", "t", "u"),
        "C003": ("p", "u", "n", "a"),
        "C004": ("t", "a", "m", "a"),
        "C005": ("t", "i", "n", "u"),
        "C006": ("k", "a", "m", "a"),
        "C007": ("k", "i", "n", "a"),
        "C008": ("m", "a", "t", "u"),
        "C009": ("n", "a", "p", "u"),
        "C010": ("l", "a", "t", "a"),
        "C011": ("s", "a", "p", "a"),
        "C012": ("r", "a", "k", "u"),
        "C013": ("m", "i", "n", "a"),
        "C014": ("n", "u", "l", "a"),
        "C015": ("q", "o", "l", "u"),  # Key Stage-3 revision concept!
        "C016": ("p", "o", "k", "u"),  # Evidence for Y1: o > a / _ in Stage-2 West!
    }

    def _apply_sub(segs: tuple[str, ...], mapping: dict[str, str]) -> tuple[str, ...]:
        return tuple(mapping.get(s, s) for s in segs)

    west_true = {c: _apply_sub(s, {"p": "f", "t": "θ"}) for c, s in root_forms.items()}
    east_true = {c: _apply_sub(s, {"t": "s", "q": "χ"}) for c, s in root_forms.items()}
    south_true = {c: _apply_sub(s, {"p": "b", "t": "d", "k": "g"}) for c, s in root_forms.items()}

    west_ids = tuple(f"W0{i}" for i in range(1, 9))
    east_ids = tuple(f"E0{i}" for i in range(1, 10))
    south_ids = tuple(f"S0{i}" for i in range(1, 8))

    # Divergent archaic isolate Lang_E: retains archaic *p, *t, *q, *o while undergoing
    # isolate-private regular shifts (m>w, n>ŋ) + 2 lexical replacements (C013, C014)
    # so macro-triage keeps it untouched AND Root->Lang_E achieves 87.5% forward fit!
    isolate_unique: dict[str, tuple[str, ...]] = {
        "C013": ("h", "e", "z", "i"),
        "C014": ("v", "e", "z", "o"),
    }

    all_taxa = (
        *(TaxonSpec(taxon_id=t, origin="attested") for t in west_ids),
        *(TaxonSpec(taxon_id=t, origin="attested") for t in east_ids),
        *(TaxonSpec(taxon_id=t, origin="attested") for t in south_ids),
        TaxonSpec(taxon_id="Lang_E", origin="attested"),
    )

    forms: list[InputForm] = []
    for cid in concepts:
        for tid in west_ids:
            if cid == "C015":
                # Conservative W07 preserves *q o l u; other 7 West daughters merged *q>k and *o>a -> k a l u!
                segs = ("q", "o", "l", "u") if tid == "W07" else ("k", "a", "l", "u")
            elif cid == "C016":
                # Conservative W07 preserves *o (`f o k u`) while younger sisters underwent Y1: o > a (`f a k u`)!
                segs = ("f", "o", "k", "u") if tid == "W07" else ("f", "a", "k", "u")
            else:
                segs = west_true[cid]
            forms.append(InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=segs, origin="attested"))
        for tid in east_ids:
            forms.append(InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=east_true[cid], origin="attested"))
        for tid in south_ids:
            forms.append(InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=south_true[cid], origin="attested"))
        iso_segs = isolate_unique.get(
            cid, _apply_sub(root_forms[cid], {"m": "w", "n": "ŋ"})
        )
        forms.append(InputForm(form_id=f"Lang_E:{cid}:1", taxon_id="Lang_E", concept_id=cid, segments=iso_segs, origin="attested"))

    wl = WordlistInput(
        dataset_id="macro_25_taxa_family",
        taxa=all_taxa,
        concept_ids=concepts,
        forms=tuple(forms),
    )
    return (
        wl,
        root_forms,
        {"West": west_true, "East": east_true, "South": south_true},
        {"West": west_ids, "East": east_ids, "South": south_ids},
    )


class _ScriptedStage2Provider:
    """Deterministic scripted provider running a clean Stage-2 FamilySessionOrchestrator for one Fat Clade."""

    def __init__(
        self,
        sub_input: WordlistInput,
        *,
        is_west_clade: bool = False,
        target_c015_id: str = "C015",
        conservative_leaf: str | None = None,
    ) -> None:
        self.sub_input = sub_input
        self.is_west_clade = is_west_clade
        self.target_c015_id = target_c015_id
        self.conservative_leaf = conservative_leaf
        self._step = 0
        self._hyp_id: str | None = None

    def _compute_majority_overrides(self) -> dict[str, list[str]]:
        by_c: dict[str, list[tuple[str, ...]]] = {}
        for f in self.sub_input.forms:
            by_c.setdefault(f.concept_id, []).append(f.segments)
        overrides: dict[str, list[str]] = {}
        for cid, seqs in sorted(by_c.items()):
            # Pick most frequent segment sequence in the clade (so on West C015, Stage 2 picks *k a l u!)
            counts: dict[tuple[str, ...], int] = {}
            for s in seqs:
                counts[s] = counts.get(s, 0) + 1
            best = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            overrides[cid] = list(best)
        return overrides

    def complete(
        self,
        messages: list[LLMMessage],
        tools: list[Any],
        *,
        tool_choice: str = "auto",
        max_tokens_override: int | None = None,
    ) -> ProviderResponse:
        del tools, tool_choice, max_tokens_override
        # Harvest hypothesis_id from tool result if present
        for m in reversed(messages):
            if m.role == MessageRole.TOOL and m.name == "test_proto_assembly":
                payload = json.loads(m.content)
                if payload.get("ok") and "result" in payload:
                    self._hyp_id = payload["result"].get("hypothesis_id")
                break

        self._step += 1
        if self._step == 1:
            calls: list[LLMToolCall] = [
                LLMToolCall(
                    call_id="s2-c1",
                    name="survey_node_dossier",
                    arguments={"node_id": "Root"},
                )
            ]
            # For West clade, also group younger daughters under Sub_Young with o > a / _ merger
            # so Stage-2 dossier exports ambiguous_slots={1: ('a', 'o')} AND W07 relic_archaism!
            if self.is_west_clade and self.conservative_leaf is not None:
                young_children = [
                    t.taxon_id
                    for t in self.sub_input.taxa
                    if t.taxon_id != self.conservative_leaf
                ]
                calls.append(
                    LLMToolCall(
                        call_id="s2-c2",
                        name="propose_clade",
                        arguments={
                            "rationale": "Younger West sisters share *o > a merger while conservative sister retains o and q.",
                            "parent_id": "Root",
                            "children": young_children,
                            "proposed_node_id": "Sub_Young",
                            "defining_rules": [
                                {
                                    "rationale": "Shared unconditioned back-vowel merger o > a across younger sisters.",
                                    "rule_id": "Y1",
                                    "operation": "substitute",
                                    "dsl": "o > a / _",
                                }
                            ],
                        },
                    )
                )
            return _mk_response(tool_calls=tuple(calls))

        if self._step == 2 and self.is_west_clade and self.conservative_leaf is not None:
            # Draft & commit Sub_Young first
            overrides = self._compute_majority_overrides()
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="s2-c3",
                        name="test_proto_assembly",
                        arguments={
                            "node_id": "Sub_Young",
                            "concept_overrides": overrides,
                        },
                    ),
                )
            )

        if self._step == 3 and self.is_west_clade and self.conservative_leaf is not None:
            assert self._hyp_id is not None
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="s2-c4",
                        name="commit_node_proto_lexicon",
                        arguments={
                            "rationale": "Sub_Young proto-lexicon matches 100% of younger daughter forms.",
                            "node_id": "Sub_Young",
                            "hypothesis_id": self._hyp_id,
                        },
                    ),
                )
            )

        if (self._step == 2 and not self.is_west_clade) or (
            self._step == 4 and self.is_west_clade
        ):
            overrides = self._compute_majority_overrides()
            # In Stage-2 West, C016/CONCEPT_016 retains unmerged *o at Root (W07 foku vs Sub_Young faku via Y1: o>a)!
            if self.is_west_clade and self.conservative_leaf is not None:
                c016_id = self.target_c015_id.replace("015", "016")
                if c016_id in overrides:
                    overrides[c016_id] = ["f", "o", "k", "u"]
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="s2-root-test",
                        name="test_proto_assembly",
                        arguments={
                            "node_id": "Root",
                            "concept_overrides": overrides,
                        },
                    ),
                )
            )

        if (self._step == 3 and not self.is_west_clade) or (
            self._step == 5 and self.is_west_clade
        ):
            assert self._hyp_id is not None
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="s2-root-commit",
                        name="commit_node_proto_lexicon",
                        arguments={
                            "rationale": "Clade Root proto-lexicon converges cleanly across attested daughters.",
                            "node_id": "Root",
                            "hypothesis_id": self._hyp_id,
                        },
                    ),
                )
            )

        if (self._step == 4 and not self.is_west_clade) or (
            self._step == 6 and self.is_west_clade
        ):
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="s2-fin",
                        name="finalize_reconstruction",
                        arguments={
                            "rationale": "Stage-2 clade proto-lexicon converged with 0 R07 blocking defects.",
                        },
                    ),
                )
            )

        return _mk_response(content="Stage-2 clade finalized.")


class _ScriptedStage3RootProvider:
    """Deterministic Stage-3 Root provider: inspects West witnesses lazily, commits pr1, rules, Root & finalizes."""

    def __init__(
        self,
        stage3_input: WordlistInput,
        *,
        west_clade_id: str,
        east_clade_id: str,
        south_clade_id: str,
        isolate_id: str,
        root_protos: dict[str, tuple[str, ...]],
        c015_id: str = "C015",
        conservative_leaf_id: str = "W07",
    ) -> None:
        self.stage3_input = stage3_input
        self.west_clade_id = west_clade_id
        self.east_clade_id = east_clade_id
        self.south_clade_id = south_clade_id
        self.isolate_id = isolate_id
        self.root_protos = root_protos
        self.c015_id = c015_id
        self.conservative_leaf_id = conservative_leaf_id
        self._step = 0
        self._hyp_id: str | None = None
        self.saw_promotion_tools = False
        self.inspect_result: dict[str, Any] | None = None

    def complete(
        self,
        messages: list[LLMMessage],
        tools: list[Any],
        *,
        tool_choice: str = "auto",
        max_tokens_override: int | None = None,
    ) -> ProviderResponse:
        del tool_choice, max_tokens_override
        tool_names = {t.name for t in tools}
        if "inspect_clade_witnesses" in tool_names and "revise_promoted_proto_form" in tool_names:
            self.saw_promotion_tools = True

        for m in reversed(messages):
            if m.role == MessageRole.TOOL:
                payload = json.loads(m.content)
                if m.name == "test_proto_assembly" and payload.get("ok"):
                    self._hyp_id = payload["result"].get("hypothesis_id")
                elif m.name == "inspect_clade_witnesses" and payload.get("ok"):
                    self.inspect_result = payload["result"]
                break

        self._step += 1
        if self._step == 1:
            # Lazily drill down into West clade checkpoint for C015!
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="s3-inspect",
                        name="inspect_clade_witnesses",
                        arguments={
                            "taxon_id": self.west_clade_id,
                            "concept_id": self.c015_id,
                            "include_quarantined_loans": True,
                            "include_branch_derivations": True,
                        },
                    ),
                )
            )
        if self._step == 2:
            # Revise West clade C015 from Stage-2 *k a l u -> *q o l u based on East *χ o l u + Lang_E q o l u + W07 relic!
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="s3-revise",
                        name="revise_promoted_proto_form",
                        arguments={
                            "rationale": (
                                f"{self.east_clade_id} (*χolu) and attested isolate {self.isolate_id} (qolu) "
                                f"confirm back vowel *o and uvular *q, disambiguating {self.west_clade_id} "
                                f"and confirming conservative daughter witness {self.conservative_leaf_id}:{self.c015_id}:1."
                            ),
                            "taxon_id": self.west_clade_id,
                            "concept_id": self.c015_id,
                            "revised_segments": ["q", "o", "l", "u"],
                            "witness_form_ids_cited": [
                                f"{self.conservative_leaf_id}:{self.c015_id}:1",
                                f"{self.east_clade_id}:{self.c015_id}:k1",
                                f"{self.isolate_id}:{self.c015_id}:1",
                            ],
                        },
                    ),
                )
            )
        if self._step == 3:
            # Add macro-level branch rules from Root -> West, Root -> East, Root -> South!
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="s3-rw",
                        name="edit_branch_rules",
                        arguments={
                            "rationale": "Proto_West underwent regular labial and coronal spirantization p>f and t>θ.",
                            "parent_id": "Root",
                            "child_id": self.west_clade_id,
                            "action": "append",
                            "rules": [
                                {"rationale": "Labial spirantization p > f.", "rule_id": "W1", "operation": "substitute", "dsl": "p > f / _"},
                                {"rationale": "Coronal spirantization t > θ.", "rule_id": "W2", "operation": "substitute", "dsl": "t > θ / _"},
                            ],
                        },
                    ),
                    LLMToolCall(
                        call_id="s3-re",
                        name="edit_branch_rules",
                        arguments={
                            "rationale": "Proto_East underwent regular coronal sibilantization t>s and uvular spirantization q>χ.",
                            "parent_id": "Root",
                            "child_id": self.east_clade_id,
                            "action": "append",
                            "rules": [
                                {"rationale": "Coronal sibilantization t > s.", "rule_id": "E1", "operation": "substitute", "dsl": "t > s / _"},
                                {"rationale": "Uvular spirantization q > χ.", "rule_id": "E2", "operation": "substitute", "dsl": "q > χ / _"},
                            ],
                        },
                    ),
                    LLMToolCall(
                        call_id="s3-rs",
                        name="edit_branch_rules",
                        arguments={
                            "rationale": "Proto_South underwent regular stop voicing p>b, t>d, k>g.",
                            "parent_id": "Root",
                            "child_id": self.south_clade_id,
                            "action": "append",
                            "rules": [
                                {"rationale": "Labial voicing p > b.", "rule_id": "S1", "operation": "substitute", "dsl": "p > b / _"},
                                {"rationale": "Coronal voicing t > d.", "rule_id": "S2", "operation": "substitute", "dsl": "t > d / _"},
                                {"rationale": "Velar voicing k > g.", "rule_id": "S3", "operation": "substitute", "dsl": "k > g / _"},
                            ],
                        },
                    ),
                    LLMToolCall(
                        call_id="s3-ri",
                        name="edit_branch_rules",
                        arguments={
                            "rationale": f"Isolate {self.isolate_id} retains *p,*t,*q,*o while shifting nasals m>w and n>ŋ.",
                            "parent_id": "Root",
                            "child_id": self.isolate_id,
                            "action": "append",
                            "rules": [
                                {"rationale": "Bilabial nasal lenition m > w.", "rule_id": "I1", "operation": "substitute", "dsl": "m > w / _"},
                                {"rationale": "Alveolar nasal backing n > ŋ.", "rule_id": "I2", "operation": "substitute", "dsl": "n > ŋ / _"},
                            ],
                        },
                    ),
                )
            )
        if self._step == 4:
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="s3-test-root",
                        name="test_proto_assembly",
                        arguments={
                            "node_id": "Root",
                            "concept_overrides": {
                                cid: list(segs) for cid, segs in sorted(self.root_protos.items())
                            },
                        },
                    ),
                )
            )
        if self._step == 5:
            assert self._hyp_id is not None
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="s3-commit-root",
                        name="commit_node_proto_lexicon",
                        arguments={
                            "rationale": "Root proto-lexicon derives all 3 promoted clades and attested isolate cleanly.",
                            "node_id": "Root",
                            "hypothesis_id": self._hyp_id,
                        },
                    ),
                )
            )
        if self._step == 6:
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="s3-fin",
                        name="finalize_reconstruction",
                        arguments={
                            "rationale": "Stage-3 deep-time Root reconstruction converged with pr1 disambiguation and 0 blocking defects.",
                        },
                    ),
                )
            )
        return _mk_response(content="Stage-3 Root finalized.")


# ===========================================================================
# Gate 4: 25-taxa 3-stage HierarchicalFamilyOrchestrator preserves isolates & stitches
# ===========================================================================


def test_hierarchical_3stage_macro_family_25_taxa_preserves_isolates_and_stitches(
    tmp_path: Path,
) -> None:
    """§10.2 M7 Gate 4: Full 25-taxa 3-stage pipeline preserves isolate Lang_E, runs Stage-2/3 & stitches cleanly."""
    wl25, root_forms, _clade_protos, true_clades = _build_25_taxon_macro_family()
    assert len(wl25.taxa) == 25

    # Track clade IDs dynamically discovered by Stage-1 Macro-Triage
    discovered_ids: dict[str, str] = {}
    stage3_providers: list[_ScriptedStage3RootProvider] = []

    def _provider_factory(
        stage: str,
        sub_id: str,
        clade_id: str,
        sub_input: WordlistInput,
    ) -> Any:
        del sub_id
        if stage == "stage2":
            member_set = set(sub_input.taxon_ids)
            is_west = member_set == set(true_clades["West"])
            if is_west:
                discovered_ids["West"] = clade_id
            elif member_set == set(true_clades["East"]):
                discovered_ids["East"] = clade_id
            elif member_set == set(true_clades["South"]):
                discovered_ids["South"] = clade_id
            return _ScriptedStage2Provider(
                sub_input,
                is_west_clade=is_west,
                target_c015_id="C015",
                conservative_leaf="W07" if is_west else None,
            )
        if stage == "stage3":
            p3 = _ScriptedStage3RootProvider(
                sub_input,
                west_clade_id=discovered_ids["West"],
                east_clade_id=discovered_ids["East"],
                south_clade_id=discovered_ids["South"],
                isolate_id="Lang_E",
                root_protos=root_forms,
                c015_id="C015",
                conservative_leaf_id="W07",
            )
            stage3_providers.append(p3)
            return p3
        raise AssertionError(f"Unexpected stage {stage!r}")

    class _UnusedDefaultProvider:
        def complete(self, *args: Any, **kwargs: Any) -> ProviderResponse:
            return _mk_response(content="unused")

    run_dir = tmp_path / "macro_25_run"
    orch = HierarchicalFamilyOrchestrator(
        _UnusedDefaultProvider(),  # type: ignore[arg-type]
        wl25,
        hierarchical_threshold=15,
        triage_mode="deterministic",
        provider_factory=_provider_factory,
        run_dir=run_dir,
        run_id="macro-25-test",
    )
    res = orch.run()

    # 1. Stage-1 Macro-Triage partitioned 25 taxa into 3 Fat Clades (8, 9, 7) + preserved Lang_E untouched!
    assert res.used_hierarchy is True
    assert res.finalized is True
    assert res.triage_partition is not None
    assert res.triage_partition.untouched_isolates == ("Lang_E",)
    assert len(res.triage_partition.fat_clades) == 3
    clade_member_sets = {frozenset(c.member_taxon_ids) for c in res.triage_partition.fat_clades}
    assert clade_member_sets == {
        frozenset(true_clades["West"]),
        frozenset(true_clades["East"]),
        frozenset(true_clades["South"]),
    }
    assert all(2 <= len(c.member_taxon_ids) <= 15 for c in res.triage_partition.fat_clades)

    # 2. Stage-2 isolated sub-sessions archived checkpoints & dossiers
    assert len(res.subsession_records) == 3
    assert len(res.promoted_dossiers) == 3
    for rec in res.subsession_records:
        assert rec.checkpoint_path is not None and Path(rec.checkpoint_path).exists()
        assert rec.dossier_path is not None and Path(rec.dossier_path).exists()

    # 3. Stage-3 auto-registered promotion tools, lazily inspected Stage-2 checkpoint & revised West C015
    assert len(stage3_providers) == 1
    assert stage3_providers[0].saw_promotion_tools is True
    assert stage3_providers[0].inspect_result is not None
    assert stage3_providers[0].inspect_result["loaded_from_cache"] is False
    assert any(
        d["taxon_id"] == "W07" and d["segments"] == ["q", "o", "l", "u"]
        for d in stage3_providers[0].inspect_result["attested_daughter_forms"]
    )

    # 4. Stitched full-family workspace covers ALL 25 attested leaves, preserves polytomy & reconciles pr1!
    stitched = orch.stitched_workspace
    assert stitched is not None
    stitched_leaves = stitched.descendant_leaves("Root")
    assert stitched_leaves == frozenset(wl25.taxon_ids)
    assert len(stitched_leaves) == 25
    # Lang_E remains attached directly under Root (honest polytomy, ZERO branch lengths!)
    assert stitched.current_snapshot.nodes["Lang_E"].parent_id == "Root"
    assert len(stitched.current_snapshot.nodes["Root"].children) == 4  # 3 clades + Lang_E!

    west_cid = discovered_ids["West"]
    # pr1 reconciled onto West clade's proto-lexicon AND preserved in promoted_proto_revisions!
    assert stitched.current_snapshot.node_proto_lexicons[west_cid].proto_forms_by_concept["C015"] == (
        "q", "o", "l", "u"
    )
    pr_key = f"{west_cid}:C015"
    assert pr_key in stitched.current_snapshot.promoted_proto_revisions
    pr = stitched.current_snapshot.promoted_proto_revisions[pr_key]
    assert pr.original_segments == ("k", "a", "l", "u")
    assert pr.revised_segments == ("q", "o", "l", "u")

    # Whole-family derivation & R07 real_run_substance_v2 audit pass cleanly!
    assert res.family_verification is not None
    assert res.family_verification.end_to_end_exact_match_rate >= 0.90
    assert res.substance_v2_report is not None
    assert res.substance_v2_report.blocking_count == 0
    assert res.substance_v2_report.passed is True

    # 5. All artifacts written & reloadable via CheckpointStore v4.0 + HierarchicalRunManifest!
    assert (run_dir / "triage_manifest.json").exists()
    assert (run_dir / "hierarchical_manifest.json").exists()
    assert (run_dir / "checkpoint.json").exists()
    assert (run_dir / "synthphylo_submission.json").exists()
    assert (run_dir / "substance_v2_audit.json").exists()
    manifest = HierarchicalRunManifest.model_validate_json(
        (run_dir / "hierarchical_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest.input_taxon_count == 25
    assert manifest.untouched_isolate_ids == ("Lang_E",)
    assert manifest.promoted_proto_revision_count == 1
    assert manifest.final_r07_passed is True
    loaded_cp = CheckpointStore(run_dir / "checkpoint.json").load()
    assert loaded_cp.schema_version == "4.0"
    assert loaded_cp.workspace_session is not None
    assert len(loaded_cp.workspace_session.wordlist_input.taxa) == 25
    offline_audit = audit_workspace_run_directory(run_dir)
    assert offline_audit.passed is True
    assert offline_audit.blocking_count == 0

    # 6. <= threshold fast path delegates cleanly to single-session FamilySessionOrchestrator!
    small_ws = _build_stage2_west_clade_workspace()
    small_provider = _ScriptedStage2Provider(small_ws.wordlist_input, is_west_clade=False)
    small_orch = HierarchicalFamilyOrchestrator(
        small_provider,  # type: ignore[arg-type]
        small_ws.wordlist_input,
        hierarchical_threshold=15,
    )
    small_res = small_orch.run()
    assert small_res.used_hierarchy is False
    assert small_res.finalized is True
    assert small_res.single_session_result is not None


# ===========================================================================
# Gate 5: 25-Language Blind SynthPhylo Macro-Family End-to-End Evaluation (All 6 Axes!)
# ===========================================================================


def _build_25_taxon_blind_synthphylo_bundle(bundle_root: Path) -> tuple[
    Path,
    dict[str, tuple[str, ...]],  # root_forms
    dict[str, str],              # raw_to_blind_leaf
]:
    """Build a zero-leakage 25-language SynthPhylo blind bundle (solver_input/ + truth/).

    True tree: ((T_W01..T_W08)N_West, (T_E01..T_E09)N_East, (T_S01..T_S07)N_South, T_Iso)N_Root;
    (4-way root polytomy with 3 Fat Clades + 1 archaic isolate T_Iso!)
    """
    solver_dir = bundle_root / "solver_input"
    truth_dir = bundle_root / "truth"
    cldf_truth_dir = truth_dir / "cldf_truth"
    cldf_dir = solver_dir / "cldf"
    cldf_dir.mkdir(parents=True, exist_ok=True)
    cldf_truth_dir.mkdir(parents=True, exist_ok=True)

    wl25, root_forms, clade_protos, true_clades = _build_25_taxon_macro_family()
    concepts = tuple(f"CONCEPT_{i:03d}" for i in range(1, 17))
    cid_map = {f"C{i:03d}": f"CONCEPT_{i:03d}" for i in range(1, 17)}

    raw_taxa_order = (
        *(f"T_{t}" for t in true_clades["West"]),
        *(f"T_{t}" for t in true_clades["East"]),
        *(f"T_{t}" for t in true_clades["South"]),
        "T_Iso",
    )
    # Deterministically shuffled blind leaf map L01..L25
    shuffled_raw = raw_taxa_order[5:] + raw_taxa_order[:5]
    blind_leaf_id_map = {
        f"L{idx:02d}": raw_lid for idx, raw_lid in enumerate(shuffled_raw, start=1)
    }
    raw_to_blind = {v: k for k, v in blind_leaf_id_map.items()}
    wl_to_raw = {
        **{t: f"T_{t}" for t in true_clades["West"]},
        **{t: f"T_{t}" for t in true_clades["East"]},
        **{t: f"T_{t}" for t in true_clades["South"]},
        "Lang_E": "T_Iso",
    }
    wl_form_lookup = {(f.taxon_id, f.concept_id): f.segments for f in wl25.forms}
    raw_to_wl = {v: k for k, v in wl_to_raw.items()}

    ds = pycldf.Wordlist.in_dir(cldf_dir)
    ds.properties["dc:identifier"] = "SYNTH_MACRO_25"
    ds.properties["dc:title"] = "Blind 25-language macro-family wordlist"
    ds.add_component("LanguageTable")
    ds.remove_columns("LanguageTable", "Latitude", "Longitude", "ISO639P3code", "Glottocode", "Macroarea")
    ds.add_component("ParameterTable")
    ds.remove_columns("ParameterTable", "Description", "ColumnSpec")
    ds.remove_columns("FormTable", "Comment", "Source")

    lang_rows = [{"ID": lid, "Name": lid} for lid in sorted(blind_leaf_id_map)]
    param_rows = [{"ID": cid, "Name": cid} for cid in concepts]
    solver_form_rows: list[dict[str, object]] = []
    truth_loan_rows: list[dict[str, object]] = []
    truth_cog_rows: list[dict[str, object]] = []
    blind_form_id_map: dict[str, str] = {}
    blind_cog_map: dict[str, str] = {}
    etymon_to_cog: dict[str, str] = {}

    def _cog_for(raw_et: str) -> str:
        if raw_et not in etymon_to_cog:
            cog_id = f"COG_{len(etymon_to_cog) + 1:04d}"
            etymon_to_cog[raw_et] = cog_id
            blind_cog_map[cog_id] = raw_et
        return etymon_to_cog[raw_et]

    for blind_lid in sorted(blind_leaf_id_map):
        raw_lid = blind_leaf_id_map[blind_lid]
        wl_tid = raw_to_wl[raw_lid]
        for old_cid, new_cid in cid_map.items():
            segs = wl_form_lookup[(wl_tid, old_cid)]
            blind_fid = f"F_{blind_lid}_{new_cid}_01"
            raw_fid = f"RAW_{raw_lid}_{new_cid}"
            blind_form_id_map[blind_fid] = raw_fid
            solver_form_rows.append(
                {
                    "ID": blind_fid,
                    "Language_ID": blind_lid,
                    "Parameter_ID": new_cid,
                    "Form": "".join(segs),
                    "Segments": list(segs),
                }
            )
            truth_loan_rows.append(
                {
                    "Form_ID": blind_fid,
                    "Raw_Form_ID": raw_fid,
                    "Language_ID": blind_lid,
                    "Raw_Language_ID": raw_lid,
                    "Parameter_ID": new_cid,
                    "Loan": "false",
                    "Loan_Event_ID": "",
                    "Segments": " ".join(segs),
                }
            )
            is_iso_unique = wl_tid == "Lang_E" and old_cid in {"C013", "C014"}
            raw_et = f"ETY_ISO_{new_cid}" if is_iso_unique else f"ETY_{new_cid}"
            truth_cog_rows.append(
                {
                    "ID": f"COG_{blind_fid}_01",
                    "Form_ID": blind_fid,
                    "Raw_Form_ID": raw_fid,
                    "Cognateset_ID": _cog_for(raw_et),
                    "Raw_Etymon_ID": raw_et,
                    "Segment_Slice": f"1:{len(segs)}",
                    "Doubt": "false",
                }
            )

    ds.write(LanguageTable=lang_rows, ParameterTable=param_rows, FormTable=solver_form_rows)
    leaf_tokens = sorted({tok for row in solver_form_rows for tok in row["Segments"]})  # type: ignore[union-attr]
    (solver_dir / "leaf_phoneme_classes.json").write_text(
        json.dumps(
            {
                "schema_version": "phoneme-classes-v1",
                "family_id": "SYNTH_MACRO_25",
                "classes": [],
                "phonemes": [
                    {"token": tok, "classes": [], "features": [], "scope_node_ids": []}
                    for tok in leaf_tokens
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (solver_dir / "blind_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-blind-input-v1",
                "dataset_id": "SYNTH_MACRO_25",
                "taxon_count": 25,
                "concept_count": 16,
                "form_count": len(solver_form_rows),
                "include_paradigms": False,
                "has_leaf_phoneme_classes": True,
                "cldf_sha256": compute_cldf_directory_sha256(cldf_dir),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    west_nwk = ",".join(f"T_{t}:1.0" for t in true_clades["West"])
    east_nwk = ",".join(f"T_{t}:1.0" for t in true_clades["East"])
    south_nwk = ",".join(f"T_{t}:1.0" for t in true_clades["South"])
    true_newick = f"(({west_nwk})N_West:1.0,({east_nwk})N_East:1.0,({south_nwk})N_South:1.0,T_Iso:2.0)N_Root;"
    (truth_dir / "tree.nwk").write_text(true_newick + "\n", encoding="utf-8")
    _write_csv(
        cldf_truth_dir / "trees.csv",
        ["ID", "Name", "Description", "Newick"],
        [{"ID": "T01", "Name": "SYNTH_MACRO_25", "Description": "True 25-taxon tree", "Newick": true_newick}],
    )
    _write_csv(
        cldf_truth_dir / "cognates.csv",
        ["ID", "Form_ID", "Raw_Form_ID", "Cognateset_ID", "Raw_Etymon_ID", "Segment_Slice", "Doubt"],
        truth_cog_rows,
    )
    _write_csv(
        cldf_truth_dir / "forms_loans.csv",
        ["Form_ID", "Raw_Form_ID", "Language_ID", "Raw_Language_ID", "Parameter_ID", "Loan", "Loan_Event_ID", "Segments"],
        truth_loan_rows,
    )
    _write_csv(
        cldf_truth_dir / "paradigms_etymons.csv",
        ["ID", "Language_ID", "Raw_Language_ID", "Parameter_ID", "Cell_ID", "Raw_Cell_ID", "Is_Citation", "Etymon_ID", "Raw_Etymon_ID"],
        [],
    )

    remapped_root = {cid_map[c]: s for c, s in root_forms.items()}
    remapped_west = {cid_map[c]: s for c, s in clade_protos["West"].items()}
    remapped_east = {cid_map[c]: s for c, s in clade_protos["East"].items()}
    remapped_south = {cid_map[c]: s for c, s in clade_protos["South"].items()}

    proto_forms_json: list[dict[str, object]] = []
    oracle_records: list[dict[str, object]] = []
    for nid, fmap in (
        ("N_Root", remapped_root),
        ("N_West", remapped_west),
        ("N_East", remapped_east),
        ("N_South", remapped_south),
    ):
        for cid, toks in sorted(fmap.items()):
            proto_forms_json.append(
                {
                    "form_id": f"PF_{nid}_{cid}",
                    "node_id": nid,
                    "concept_id": cid,
                    "cell_id": "citation",
                    "tokens": list(toks),
                    "morpheme_slices": [
                        {
                            "morph_id": "m1",
                            "etymon_id": f"ETY_{cid}",
                            "role": "root",
                            "start_index": 1,
                            "end_index": len(toks),
                            "tokens": list(toks),
                        }
                    ],
                    "etymon_id": f"ETY_{cid}",
                    "gold_evidence_kind": "synthetic",
                    "validity_by_view": [
                        {
                            "regime": "blind_observed__subtree_only",
                            "view": "raw_tokens",
                            "validity": "validated_target",
                            "note": None,
                            "tie_alternatives": [],
                        }
                    ],
                }
            )
            oracle_records.append(
                {
                    "node_id": nid,
                    "concept_id": cid,
                    "level_0": {
                        "etymon_identifiable": True,
                        "num_competing_etymons": 1,
                        "etymon_tie_probability": 1.0,
                        "parallel_semantic_shift_homoplasy": False,
                        "fully_cognate_across_children": True,
                        "cognate_leaf_fraction": 1.0,
                    },
                    "level_i_by_view": [
                        {
                            "regime": "blind_observed__subtree_only",
                            "view": "raw_tokens",
                            "candidate_inventory_size": len(leaf_tokens),
                            "exact_fiber_size": 1,
                            "consistent_tie_upper_bound": 1.0,
                            "bayes_tie_expectation": 1.0,
                            "dominant_failure_modes": ["identifiable"],
                            "recommended_validity": "validated_target",
                        }
                    ],
                    "level_ii_by_view": [
                        {
                            "regime": "blind_observed__subtree_only",
                            "view": "raw_tokens",
                            "sankoff_exact_match": False,
                            "sankoff_ned": 0.25,
                            "loo_ctmc_exact_match": False,
                            "loo_ctmc_ned": 0.20,
                        }
                    ],
                }
            )

    (truth_dir / "proto_lexicons.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-truth-v1.1",
                "family_id": "SYNTH_MACRO_25",
                "dataset_id": "SYNTH_MACRO_25",
                "root_node_id": "N_Root",
                "newick": true_newick,
                "proto_forms": proto_forms_json,
                "node_inventories": {
                    "N_Root": leaf_tokens,
                    "N_West": leaf_tokens,
                    "N_East": leaf_tokens,
                    "N_South": leaf_tokens,
                },
                "blind_leaf_id_map": blind_leaf_id_map,
                "blind_cognateset_map": blind_cog_map,
                "blind_form_id_map": blind_form_id_map,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    branch_rules_json = {
        "schema_version": "synthphylo-truth-v1.1",
        "family_id": "SYNTH_MACRO_25",
        "rules": [
            {
                "rule_id": "W1", "branch_id": "N_Root->N_West", "step_order": 0, "time_from_root_ky": 0.4,
                "rule_family": "lenition", "operation": "substitute",
                "target_predicate": {"labial": "+", "continuant": "-", "voice": "-"},
                "feature_delta": {"continuant": "+"}, "target_symbols": ["p"], "explicit_mapping": {"p": "f"},
                "dsl_projection": "p > f", "affected_form_count": 6,
            },
            {
                "rule_id": "W2", "branch_id": "N_Root->N_West", "step_order": 1, "time_from_root_ky": 0.6,
                "rule_family": "lenition", "operation": "substitute",
                "target_predicate": {"coronal": "+", "continuant": "-", "voice": "-"},
                "feature_delta": {"continuant": "+"}, "target_symbols": ["t"], "explicit_mapping": {"t": "θ"},
                "dsl_projection": "t > θ", "affected_form_count": 6,
            },
            {
                "rule_id": "E1", "branch_id": "N_Root->N_East", "step_order": 0, "time_from_root_ky": 0.4,
                "rule_family": "lenition", "operation": "substitute",
                "target_predicate": {"coronal": "+", "continuant": "-", "voice": "-"},
                "feature_delta": {"continuant": "+", "strident": "+"}, "target_symbols": ["t"], "explicit_mapping": {"t": "s"},
                "dsl_projection": "t > s", "affected_form_count": 6,
            },
            {
                "rule_id": "E2", "branch_id": "N_Root->N_East", "step_order": 1, "time_from_root_ky": 0.6,
                "rule_family": "lenition", "operation": "substitute",
                "target_predicate": {"dorsal": "+", "high": "-", "continuant": "-"},
                "feature_delta": {"continuant": "+"}, "target_symbols": ["q"], "explicit_mapping": {"q": "χ"},
                "dsl_projection": "q > χ", "affected_form_count": 1,
            },
            {
                "rule_id": "S1", "branch_id": "N_Root->N_South", "step_order": 0, "time_from_root_ky": 0.4,
                "rule_family": "lenition", "operation": "substitute",
                "target_predicate": {"labial": "+", "continuant": "-", "voice": "-"},
                "feature_delta": {"voice": "+"}, "target_symbols": ["p"], "explicit_mapping": {"p": "b"},
                "dsl_projection": "p > b", "affected_form_count": 6,
            },
            {
                "rule_id": "S2", "branch_id": "N_Root->N_South", "step_order": 1, "time_from_root_ky": 0.6,
                "rule_family": "lenition", "operation": "substitute",
                "target_predicate": {"coronal": "+", "continuant": "-", "voice": "-"},
                "feature_delta": {"voice": "+"}, "target_symbols": ["t"], "explicit_mapping": {"t": "d"},
                "dsl_projection": "t > d", "affected_form_count": 6,
            },
            {
                "rule_id": "S3", "branch_id": "N_Root->N_South", "step_order": 2, "time_from_root_ky": 0.8,
                "rule_family": "lenition", "operation": "substitute",
                "target_predicate": {"dorsal": "+", "continuant": "-", "voice": "-"},
                "feature_delta": {"voice": "+"}, "target_symbols": ["k"], "explicit_mapping": {"k": "g"},
                "dsl_projection": "k > g", "affected_form_count": 4,
            },
            {
                "rule_id": "I1", "branch_id": "N_Root->T_Iso", "step_order": 0, "time_from_root_ky": 0.5,
                "rule_family": "lenition", "operation": "substitute",
                "target_predicate": {"labial": "+", "nasal": "+"},
                "feature_delta": {"nasal": "-", "continuant": "+"}, "target_symbols": ["m"], "explicit_mapping": {"m": "w"},
                "dsl_projection": "m > w", "affected_form_count": 3,
            },
            {
                "rule_id": "I2", "branch_id": "N_Root->T_Iso", "step_order": 1, "time_from_root_ky": 0.7,
                "rule_family": "lenition", "operation": "substitute",
                "target_predicate": {"coronal": "+", "nasal": "+"},
                "feature_delta": {"dorsal": "+", "coronal": "-"}, "target_symbols": ["n"], "explicit_mapping": {"n": "ŋ"},
                "dsl_projection": "n > ŋ", "affected_form_count": 4,
            },
        ],
    }
    (truth_dir / "branch_rules.json").write_text(json.dumps(branch_rules_json, indent=2, sort_keys=True), encoding="utf-8")
    (truth_dir / "events.json").write_text(
        json.dumps({"schema_version": "synthphylo-truth-v1.1", "family_id": "SYNTH_MACRO_25", "events": []}, indent=2),
        encoding="utf-8",
    )
    (truth_dir / "derivation_traces.json").write_text(
        json.dumps({"schema_version": "synthphylo-truth-v1.1", "family_id": "SYNTH_MACRO_25", "edges": []}, indent=2),
        encoding="utf-8",
    )
    (truth_dir / "paradigms.json").write_text(
        json.dumps({"schema_version": "synthphylo-truth-v1.1", "family_id": "SYNTH_MACRO_25", "morphology_profile": "isolating", "paradigms": []}, indent=2),
        encoding="utf-8",
    )
    (truth_dir / "identifiability_oracle.json").write_text(
        json.dumps(
            {
                "schema_version": "identifiability-oracle-v1",
                "family_id": "SYNTH_MACRO_25",
                "dataset_id": "SYNTH_MACRO_25",
                "records": oracle_records,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return bundle_root, remapped_root, raw_to_blind


def test_macro_family_synthphylo_eval_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """§10.2 M7 Gate 5: 25-language blind SynthPhylo bundle -> 3-stage hierarchical run -> all 6 axes incl. Axis 6 net gain!"""
    bundle_root, remapped_root, raw_to_blind = _build_25_taxon_blind_synthphylo_bundle(
        tmp_path / "macro_25_bundle"
    )
    # 1. Verify zero leakage on the 25-language blind bundle
    leak_report = verify_zero_leakage_bundle(bundle_root)
    assert leak_report.ok is True, leak_report.violations

    # 2. Load strictly solver_input/ (blind L01..L25)
    solver_wl = load_synthphylo_solver_input(bundle_root)
    assert len(solver_wl.taxa) == 25
    assert all(t.origin == "attested" for t in solver_wl.taxa)

    west_blind = {raw_to_blind[f"T_W0{i}"] for i in range(1, 9)}
    east_blind = {raw_to_blind[f"T_E0{i}"] for i in range(1, 10)}
    south_blind = {raw_to_blind[f"T_S0{i}"] for i in range(1, 8)}
    iso_blind = raw_to_blind["T_Iso"]
    w07_blind = raw_to_blind["T_W07"]

    discovered: dict[str, str] = {}

    def _provider_factory(stage: str, sub_id: str, clade_id: str, sub_input: WordlistInput) -> Any:
        del sub_id
        if stage == "stage2":
            mset = set(sub_input.taxon_ids)
            is_west = mset == west_blind
            if is_west:
                discovered["West"] = clade_id
            elif mset == east_blind:
                discovered["East"] = clade_id
            elif mset == south_blind:
                discovered["South"] = clade_id
            return _ScriptedStage2Provider(
                sub_input,
                is_west_clade=is_west,
                target_c015_id="CONCEPT_015",
                conservative_leaf=w07_blind if is_west else None,
            )
        if stage == "stage3":
            return _ScriptedStage3RootProvider(
                sub_input,
                west_clade_id=discovered["West"],
                east_clade_id=discovered["East"],
                south_clade_id=discovered["South"],
                isolate_id=iso_blind,
                root_protos=remapped_root,
                c015_id="CONCEPT_015",
                conservative_leaf_id=w07_blind,
            )
        raise AssertionError(f"Unexpected stage {stage!r}")

    class _DummyProvider:
        def complete(self, *args: Any, **kwargs: Any) -> ProviderResponse:
            return _mk_response(content="unused")

    run_dir = tmp_path / "macro_25_eval_run"
    orch = HierarchicalFamilyOrchestrator(
        _DummyProvider(),  # type: ignore[arg-type]
        solver_wl,
        hierarchical_threshold=15,
        triage_mode="deterministic",
        provider_factory=_provider_factory,
        run_dir=run_dir,
        run_id="macro-25-eval",
    )
    h_res = orch.run()
    assert h_res.used_hierarchy is True
    assert h_res.finalized is True
    assert orch.stitched_workspace is not None

    # 3. Export SynthPhyloRunSubmission & score all 6 axes against held-out truth/
    truth = load_synthphylo_truth_bundle(bundle_root)
    submission = workspace_to_synthphylo_submission(orch.stitched_workspace)
    assert len(submission.promoted_proto_revisions) == 1
    assert set(submission.promoted_proto_revisions[0].member_leaf_ids) == west_blind
    assert submission.promoted_proto_revisions[0].before_segments == ("k", "a", "l", "u")
    assert submission.promoted_proto_revisions[0].after_segments == ("q", "o", "l", "u")

    report = evaluate_synthphylo_reconstruction(truth, submission)
    # Axis 1: Polytomy-aware phylogeny matches all 3 Fat Clades + Root exact!
    assert report.phylogeny.clade_matched_node_coverage == 1.0
    assert report.phylogeny.root_exact is True
    assert report.phylogeny.unrooted_splits.recall == 1.0
    # Axis 2: Branch rules matched!
    assert report.rules_chronology.rule_extension_overall.f1 >= 0.70
    # Axis 4: 0% false orthography emendation rate!
    assert report.cognacy_morphology_orthography.orthography_false_emendation_rate == 0.0
    # Axis 5: Strong proto-form reconstruction!
    assert report.proto_reconstruction.overall.raw_exact_rate >= 0.90
    # Axis 6: Positive promoted_proto_revision_net_gain from Stage-3 pr1 revision (*kalu -> *qolu)!
    assert report.macro_promotion is not None
    assert report.macro_promotion.total_revisions_evaluated == 1
    assert report.macro_promotion.improved_count == 1
    assert report.macro_promotion.regressed_count == 0
    assert report.macro_promotion.exact_before_rate == 0.0
    assert report.macro_promotion.exact_after_rate == 1.0
    assert report.macro_promotion.exact_net_gain == 1.0
    assert report.macro_promotion.promoted_proto_revision_net_gain > 0.0

    # 4. Also verify CLI tools/evaluate_synthphylo_run.py on BOTH run_dir AND stitched checkpoint.json!
    tools_dir = str(Path(__file__).resolve().parents[2] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import evaluate_synthphylo_run as eval_cli

    eval_out = tmp_path / "eval_report.json"
    rc = eval_cli.main(
        [
            "--bundle", str(bundle_root),
            "--submission", str(run_dir),
            "--output", str(eval_out),
        ]
    )
    assert rc == 0
    stdout_txt = capsys.readouterr().out
    assert "Axis 6 MacroPromotion:" in stdout_txt
    assert "NEDNetGain=+" in stdout_txt

    # Direct v4.0 stitched checkpoint loading produces identical Axis 6 metrics!
    cp_sub = eval_cli.load_submission_or_workspace_run(run_dir / "checkpoint.json")
    cp_report = evaluate_synthphylo_reconstruction(truth, cp_sub)
    assert cp_report.macro_promotion is not None
    assert cp_report.macro_promotion.promoted_proto_revision_net_gain == pytest.approx(
        report.macro_promotion.promoted_proto_revision_net_gain
    )


# ===========================================================================
# Bonus Regression Tests: Recursive Stage-3 Decomposition, Stage-1 LLM Triage & CLI
# ===========================================================================


def test_recursive_stage3_decomposition_and_stage1_llm_triage(tmp_path: Path) -> None:
    """Verify recursive decomposition when Stage 3 itself exceeds threshold + Stage-1 LLM commit_macro_triage."""
    # 10 taxa split by Stage 1 into 3 pairs + 2 isolates = 5 Stage-3 taxa (> threshold=4 -> recursive Stage 3!)
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    taxa = tuple(TaxonSpec(taxon_id=f"T{i:02d}", origin="attested") for i in range(1, 11))
    forms: list[InputForm] = []
    for i in range(1, 11):
        tid = f"T{i:02d}"
        for cid in concepts:
            # 3 tight pairs + 2 isolates + 1 pair
            if i in (1, 2):
                segs = ("f", "a", "t", "a")
            elif i in (3, 4):
                segs = ("p", "a", "s", "a")
            elif i in (5, 6):
                segs = ("b", "a", "d", "a")
            elif i in (7, 8):
                segs = ("b", "a", "t", "a")
            else:
                segs = ("p", "a", "t", "a")
            forms.append(InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=segs, origin="attested"))
    wl10 = WordlistInput(dataset_id="recursive_10", taxa=taxa, concept_ids=concepts, forms=tuple(forms))

    stage1_calls: list[int] = []

    class _Stage1LlmProvider:
        def complete(self, messages: list[LLMMessage], tools: list[Any], *, tool_choice: str = "auto", max_tokens_override: int | None = None) -> ProviderResponse:
            del messages, tools, tool_choice, max_tokens_override
            stage1_calls.append(1)
            if len(stage1_calls) == 1:
                # Level 0: 3 pairs + 4 isolates? Better: 3 pairs + 2 isolates? Need exact 10 cover:
                # 3 pairs (T01..T06) + 2 pair (T07,T08) + 2 isolates (T09,T10) -> 6 Stage-3 taxa > 4!
                return _mk_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="triage-d0",
                            name="commit_macro_triage",
                            arguments={
                                "rationale": "Stage-1 LLM macro-triage identifies 4 tight pairs and keeps T09, T10 as untouched isolates.",
                                "fat_clades": [
                                    {"rationale": "T01 and T02 share f a t a.", "clade_id": "Pair_A", "subsession_id": "s1", "member_taxon_ids": ["T01", "T02"]},
                                    {"rationale": "T03 and T04 share p a s a.", "clade_id": "Pair_B", "subsession_id": "s2", "member_taxon_ids": ["T03", "T04"]},
                                    {"rationale": "T05 and T06 share b a d a.", "clade_id": "Pair_C", "subsession_id": "s3", "member_taxon_ids": ["T05", "T06"]},
                                    {"rationale": "T07 and T08 share k i n u.", "clade_id": "Pair_D", "subsession_id": "s4", "member_taxon_ids": ["T07", "T08"]},
                                ],
                                "untouched_isolates": ["T09", "T10"],
                            },
                        ),
                    )
                )
            # Recursive Level 1 (6 Stage-3 taxa > threshold=4): group (Pair_A, Pair_B) and (Pair_C, Pair_D), keep T09, T10 -> 4 taxa <= 4!
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="triage-d1",
                        name="commit_macro_triage",
                        arguments={
                            "rationale": "Recursive macro-triage groups Pair_A+Pair_B and Pair_C+Pair_D while keeping T09, T10 flat.",
                            "fat_clades": [
                                {"rationale": "Group Pair_A and Pair_B.", "clade_id": "Macro_AB", "subsession_id": "d2_s1", "member_taxon_ids": ["Pair_A", "Pair_B"]},
                                {"rationale": "Group Pair_C and Pair_D.", "clade_id": "Macro_CD", "subsession_id": "d2_s2", "member_taxon_ids": ["Pair_C", "Pair_D"]},
                            ],
                            "untouched_isolates": ["T09", "T10"],
                        },
                    ),
                )
            )

    def _factory(stage: str, sub_id: str, clade_id: str, sub_input: WordlistInput) -> Any:
        del sub_id, clade_id
        if stage == "stage1":
            return _Stage1LlmProvider()
        return _ScriptedStage2Provider(sub_input, is_west_clade=False)

    orch = HierarchicalFamilyOrchestrator(
        _Stage1LlmProvider(),  # type: ignore[arg-type]
        wl10,
        hierarchical_threshold=4,
        triage_mode="llm",
        provider_factory=_factory,
        run_dir=tmp_path / "rec_run",
        run_id="rec-10",
    )
    res = orch.run()
    assert res.used_hierarchy is True
    assert len(stage1_calls) == 2  # Level 0 AND Recursive Level 1 both used Stage-1 LLM commit_macro_triage!
    assert orch.stitched_workspace is not None
    assert orch.stitched_workspace.descendant_leaves("Root") == frozenset(wl10.taxon_ids)
    # T09 and T10 remain flat under Root!
    assert orch.stitched_workspace.current_snapshot.nodes["T09"].parent_id == "Root"
    assert orch.stitched_workspace.current_snapshot.nodes["T10"].parent_id == "Root"


def test_cli_hierarchical_threshold_and_fixed_tree_configuration_sha256_invariance() -> None:
    """Verify --hierarchical-threshold CLI wiring, fixed-tree fast rejection, and configuration_sha256 invariance."""
    import cognate_reconstruction.cli as cli

    parser = cli._parser()
    ns_blind = parser.parse_args(
        [
            "infer",
            "--input", "dummy.json",
            "--output", "out.json",
            "--model", "mock-model",
            "--mode", "blind-workspace",
            "--hierarchical-threshold", "12",
        ]
    )
    assert ns_blind.hierarchical_threshold == 12
    assert "hierarchical_threshold" in ns_blind._explicit_cli_flags

    # Explicit --hierarchical-threshold with legacy --mode fixed-tree MUST reject fast!
    ns_bad = parser.parse_args(
        [
            "infer",
            "--input", "dummy.json",
            "--output", "out.json",
            "--model", "mock-model",
            "--mode", "fixed-tree",
            "--hierarchical-threshold", "10",
        ]
    )
    with pytest.raises(ValueError, match="--hierarchical-threshold"):
        cli._command_infer(ns_bad)

    # Legacy fixed-tree configuration_sha256 stays 100% invariant (default hierarchical_threshold not hashed into fixed-tree!)
    ns_ft_a = parser.parse_args(
        [
            "infer",
            "--input", "dummy.json",
            "--output", "out.json",
            "--model", "mock-model",
            "--mode", "fixed-tree",
            "--no-preflight",
        ]
    )
    _, sha_a, public_a, _ = cli._provider_and_configuration(ns_ft_a)
    assert "hierarchical_threshold" not in public_a
    assert "mode" not in public_a
    assert len(sha_a) == 64


def test_stitch_hierarchical_workspace_resolves_cross_subsession_internal_node_id_collisions() -> None:
    """Verify collision-free stitching when two Stage-2 clades both contain an internal node named 'Sub_Core'."""
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    taxa = (
        TaxonSpec(taxon_id="A1", origin="attested"),
        TaxonSpec(taxon_id="A2", origin="attested"),
        TaxonSpec(taxon_id="A3", origin="attested"),
        TaxonSpec(taxon_id="B1", origin="attested"),
        TaxonSpec(taxon_id="B2", origin="attested"),
        TaxonSpec(taxon_id="B3", origin="attested"),
    )
    forms = tuple(
        InputForm(
            form_id=f"{t.taxon_id}:{cid}:1",
            taxon_id=t.taxon_id,
            concept_id=cid,
            segments=("f", "a", "t", "a") if t.taxon_id.startswith("A") else ("p", "a", "s", "a"),
            origin="attested",
        )
        for t in taxa
        for cid in concepts
    )
    raw = WordlistInput(dataset_id="collision_test", taxa=taxa, concept_ids=concepts, forms=forms)

    def _make_sub(prefix: str, segs: tuple[str, ...]) -> FamilyWorkspace:
        sub_wl = WordlistInput(
            dataset_id=f"sub_{prefix}",
            taxa=tuple(TaxonSpec(taxon_id=f"{prefix}{i}", origin="attested") for i in (1, 2, 3)),
            concept_ids=concepts,
            forms=tuple(f for f in forms if f.taxon_id.startswith(prefix)),
        )
        ws = FamilyWorkspace(sub_wl)
        propose_clade(
            ProposeCladeArgs(
                rationale=f"Group {prefix}1 and {prefix}2 under identically named Sub_Core.",
                parent_id="Root",
                children=(f"{prefix}1", f"{prefix}2"),
                proposed_node_id="Sub_Core",
            ),
            ws,
            f"prop-{prefix}",
        )
        protos = {cid: segs for cid in concepts}
        ws.commit_mutation(
            "commit_node_proto_lexicon",
            f"Commit Sub_Core and Root for {prefix}.",
            lambda snap, _alloc: {
                "node_proto_lexicons": {
                    "Sub_Core": NodeProtoLexiconState(
                        node_id="Sub_Core", committed_at_rev=snap.rev + 1, proto_forms_by_concept=protos,
                        reconstructed_concept_count=len(protos), total_target_concepts=len(concepts),
                        unaccounted_column_rate=0.0, status="finalized",
                    ),
                    "Root": NodeProtoLexiconState(
                        node_id="Root", committed_at_rev=snap.rev + 1, proto_forms_by_concept=protos,
                        reconstructed_concept_count=len(protos), total_target_concepts=len(concepts),
                        unaccounted_column_rate=0.0, status="finalized",
                    ),
                }
            },
        )
        return ws

    ws_a = _make_sub("A", ("f", "a", "t", "a"))
    ws_b = _make_sub("B", ("p", "a", "s", "a"))
    dos_a = compile_promoted_clade_dossier(ws_a, subsession_id="s1", promoted_taxon_id="Clade_A", r07_tier1_defects=0)
    dos_b = compile_promoted_clade_dossier(ws_b, subsession_id="s2", promoted_taxon_id="Clade_B", r07_tier1_defects=0)
    part = MacroTriagePartition(
        rationale="Two 3-taxon clades both having an internal node named Sub_Core.",
        dataset_id="collision_test",
        hierarchical_threshold=15,
        fat_clades=(
            MacroTriageCladeSpec(rationale="Clade A members.", clade_id="Clade_A", subsession_id="s1", member_taxon_ids=("A1", "A2", "A3")),
            MacroTriageCladeSpec(rationale="Clade B members.", clade_id="Clade_B", subsession_id="s2", member_taxon_ids=("B1", "B2", "B3")),
        ),
        untouched_isolates=(),
    )
    s3_wl = compose_stage3_wordlist_input(raw, part, (dos_a, dos_b))
    s3_ws = FamilyWorkspace(s3_wl)
    stitched = stitch_hierarchical_workspace(raw, s3_ws, {"Clade_A": ws_a, "Clade_B": ws_b})
    assert "Sub_Core" in stitched.current_snapshot.nodes
    assert "Clade_B__Sub_Core" in stitched.current_snapshot.nodes
    assert stitched.descendant_leaves("Sub_Core") == frozenset({"A1", "A2"})
    assert stitched.descendant_leaves("Clade_B__Sub_Core") == frozenset({"B1", "B2"})
    assert stitched.descendant_leaves("Root") == frozenset({"A1", "A2", "A3", "B1", "B2", "B3"})


# ===========================================================================
# Gate 7 Regression Tests: Blockers 1–4 + §5 Polish Items
# ===========================================================================


def test_stitch_global_rule_id_dedup_borrowing_brackets_and_axis3_stratum(
    tmp_path: Path,
) -> None:
    """Gate 7 Blocker 1 + §5 Polish 1 & 2: Global rule-ID dedup, multi-edge PR* uniqueness,
    defining_rule_ids sync, bare & qualified BorrowingAnnotation remapping, real Axis 3 stratum
    containment (zero lineage shadowing), archived dissolved_node_id & SemanticShiftLink cluster preservation."""
    from cognate_reconstruction.agent.tools.chronology_tools import (
        EditBranchRulesArgs,
        edit_branch_rules as edit_branch_rules_tool,
    )
    from cognate_reconstruction.agent.tools.contact_tools import (
        LinkSemanticShiftArgs,
        link_semantic_shift_tool,
    )
    from cognate_reconstruction.agent.tools.topology_tools import (
        ProposeCladeArgs,
        propose_clade_tool,
    )
    from cognate_reconstruction.schemas.workspace import ArchivedCladeRecord, BorrowingAnnotation

    concepts = tuple(f"CONCEPT_{i:03d}" for i in range(1, 13))
    taxa = (
        TaxonSpec(taxon_id="A", origin="attested"),
        TaxonSpec(taxon_id="B", origin="attested"),
        TaxonSpec(taxon_id="E", origin="attested"),
        TaxonSpec(taxon_id="C", origin="attested"),
        TaxonSpec(taxon_id="D", origin="attested"),
    )
    # Topology:
    #   Root -> Clade_AB (r1: p > f / _ at t=0.5)
    #     Clade_AB -> Sub_AB (colliding Stage-2 r1: t > θ / _ at t=1.0; defining_rule_ids=("r1",))
    #       Sub_AB -> A (colliding Stage-2 r2: a > e / _ # at t=2.0)
    #       Sub_AB -> B
    #     Clade_AB -> E
    #   Root -> Clade_CD
    #     Clade_CD -> C (colliding Stage-2 r1: t > s / _ at t=1.1, r2: a > o / _ # at t=2.1)
    #     Clade_CD -> D
    # Plus Stage-3 revision on Clade_AB CONCEPT_001 (*f a t a -> *q a t a) reconciling q > f on BOTH
    # Clade_AB->Sub_AB (PR1) and Clade_AB->E (PR2)!
    forms: list[InputForm] = []
    for cid in concepts:
        if cid == "CONCEPT_001":
            row = {
                "A": ("f", "a", "θ", "e"),
                "B": ("f", "a", "θ", "a"),
                "E": ("f", "a", "t", "a"),
                "C": ("p", "a", "s", "o"),
                "D": ("p", "a", "t", "a"),
            }
        elif cid == "CONCEPT_002":
            row = {
                "A": ("p", "i", "s", "e"),
                "B": ("f", "i", "k", "a"),
                "E": ("f", "i", "k", "a"),
                "C": ("p", "i", "k", "o"),
                "D": ("p", "i", "k", "a"),
            }
        elif cid == "CONCEPT_003":
            row = {
                "A": ("m", "o", "θ", "u"),
                "B": ("m", "o", "θ", "u"),
                "E": ("m", "o", "t", "u"),
                "C": ("f", "o", "t", "o"),
                "D": ("m", "o", "t", "u"),
            }
        elif cid == "CONCEPT_004":
            row = {
                "A": ("k", "u", "n", "e"),
                "B": ("k", "u", "n", "a"),
                "E": ("k", "u", "n", "a"),
                "C": ("p", "u", "n", "o"),
                "D": ("p", "u", "n", "a"),
            }
        else:
            row = {
                "A": ("f", "a", "n", "e"),
                "B": ("f", "a", "n", "a"),
                "E": ("f", "a", "n", "a"),
                "C": ("p", "a", "n", "o"),
                "D": ("p", "a", "n", "a"),
            }
        for tid, segs in row.items():
            forms.append(InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=segs, origin="attested"))

    raw = WordlistInput(dataset_id="dedup_rules_test", taxa=taxa, concept_ids=concepts, forms=tuple(forms))

    # --- Build Stage-2 Clade_AB (A, B, E) with internal Sub_AB holding colliding defining_rule_ids=("r1",) ---
    sub_ab_wl = WordlistInput(
        dataset_id="sub_ABE",
        taxa=tuple(TaxonSpec(taxon_id=t, origin="attested") for t in ("A", "B", "E")),
        concept_ids=concepts,
        forms=tuple(f for f in forms if f.taxon_id in ("A", "B", "E")),
    )
    ws_ab = FamilyWorkspace(sub_ab_wl)
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Group A and B under Sub_AB defined by colliding rule r1 (t > θ).",
            parent_id="Root",
            children=("A", "B"),
            proposed_node_id="Sub_AB",
            defining_rules=(
                OrderedSoundRuleSpec(rationale="Shared coronal lenition r1.", rule_id="r1", operation="substitute", dsl="t > θ / _"),
            ),
        ),
        ws_ab,
        "prop-sub-ab",
    )
    assert ws_ab.current_snapshot.nodes["Sub_AB"].defining_rule_ids == ("r1",)
    edit_branch_rules_tool(
        EditBranchRulesArgs(
            rationale="Add colliding r2 (a > e / _ #) on Sub_AB->A.",
            parent_id="Sub_AB",
            child_id="A",
            action="append",
            rules=(
                OrderedSoundRuleSpec(rationale="Final vowel raising r2.", rule_id="r2", operation="substitute", dsl="a > e / _ #"),
            ),
        ),
        ws_ab,
        "ed-sub-a",
    )
    # Intra-clade loan A:CONCEPT_002:1 bracketed by bare [r1, r2]
    mark_borrowing(
        MarkBorrowingArgs(
            rationale="Quarantine A:CONCEPT_002:1 borrowed from E after r1 and before r2.",
            form_id="A:CONCEPT_002:1",
            status="borrowed",
            donor="E",
            after_rule="r1",
            before_rule="r2",
        ),
        ws_ab,
        "loan-a",
    )
    cg_ab_c5 = next(
        cg.cluster_id
        for cg in ws_ab.current_snapshot.cognate_clusters.values()
        if cg.concept_id == "CONCEPT_005"
    )
    link_semantic_shift_tool(
        LinkSemanticShiftArgs(
            rationale="Cross-concept shift link in Clade_AB for Polish 2 cluster preservation.",
            source_concept_id="CONCEPT_005",
            target_concept_id="CONCEPT_006",
            linked_form_ids=("A:CONCEPT_005:1", "E:CONCEPT_006:1"),
            target_cognate_cluster_id=cg_ab_c5,
            root_concept_candidates=("CONCEPT_005", "CONCEPT_006"),
            preferred_root_concept_id="CONCEPT_005",
        ),
        ws_ab,
        "shift-ab",
    )
    ab_root_protos = {
        cid: next(f.segments for f in sub_ab_wl.forms if f.taxon_id == "E" and f.concept_id == cid)
        for cid in concepts
    }
    sub_ab_protos = {
        cid: next(f.segments for f in sub_ab_wl.forms if f.taxon_id == "B" and f.concept_id == cid)
        for cid in concepts
    }
    ws_ab.commit_mutation(
        "commit_node_proto_lexicon",
        "Commit Root and Sub_AB proto-lexicons in Clade_AB.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": NodeProtoLexiconState(
                    node_id="Root",
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept=ab_root_protos,
                    reconstructed_concept_count=len(ab_root_protos),
                    total_target_concepts=len(concepts),
                    unaccounted_column_rate=0.0,
                    status="finalized",
                ),
                "Sub_AB": NodeProtoLexiconState(
                    node_id="Sub_AB",
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept=sub_ab_protos,
                    reconstructed_concept_count=len(sub_ab_protos),
                    total_target_concepts=len(concepts),
                    unaccounted_column_rate=0.0,
                    status="finalized",
                ),
            }
        },
    )

    # --- Build Stage-2 Clade_CD (C, D) with colliding r1/r2 + edge-qualified BorrowingAnnotation + ArchivedCladeRecord ---
    sub_cd_wl = WordlistInput(
        dataset_id="sub_CD",
        taxa=tuple(TaxonSpec(taxon_id=t, origin="attested") for t in ("C", "D")),
        concept_ids=concepts,
        forms=tuple(f for f in forms if f.taxon_id in ("C", "D")),
    )
    ws_cd = FamilyWorkspace(sub_cd_wl)
    edit_branch_rules_tool(
        EditBranchRulesArgs(
            rationale="Add colliding r1 and r2 on Root->C.",
            parent_id="Root",
            child_id="C",
            action="append",
            rules=(
                OrderedSoundRuleSpec(rationale="First rule r1.", rule_id="r1", operation="substitute", dsl="t > s / _"),
                OrderedSoundRuleSpec(rationale="Second rule r2.", rule_id="r2", operation="substitute", dsl="a > o / _ #"),
            ),
        ),
        ws_cd,
        "ed-cd-c",
    )
    # Mark bare loan first, then upgrade its refs to explicit edge-qualified "Root->C:r1"/"Root->C:r2"
    # to test edge-qualified BorrowingAnnotation remapping during stitching!
    mark_borrowing(
        MarkBorrowingArgs(
            rationale="Quarantine C:CONCEPT_003:1 between r1 and r2.",
            form_id="C:CONCEPT_003:1",
            status="borrowed",
            donor="D",
            after_rule="r1",
            before_rule="r2",
        ),
        ws_cd,
        "loan-c",
    )
    ws_cd.commit_mutation(
        "mark_borrowing",
        "Attach explicit branch-qualified rule refs on C:CONCEPT_003:1 to verify qualified remapping.",
        lambda snap, _alloc: {
            "borrowings": {
                **snap.borrowings,
                "C:CONCEPT_003:1": snap.borrowings["C:CONCEPT_003:1"].model_copy(
                    update={"after_rule": "Root->C:r1", "before_rule": "Root->C:r2"}
                ),
            }
        },
    )
    cg_cd_c5 = next(
        cg.cluster_id
        for cg in ws_cd.current_snapshot.cognate_clusters.values()
        if cg.concept_id == "CONCEPT_005"
    )
    link_semantic_shift_tool(
        LinkSemanticShiftArgs(
            rationale="Cross-concept shift link in Clade_CD for Polish 2 cluster preservation.",
            source_concept_id="CONCEPT_005",
            target_concept_id="CONCEPT_006",
            linked_form_ids=("C:CONCEPT_005:1", "D:CONCEPT_006:1"),
            target_cognate_cluster_id=cg_cd_c5,
            root_concept_candidates=("CONCEPT_005", "CONCEPT_006"),
            preferred_root_concept_id="CONCEPT_005",
        ),
        ws_cd,
        "shift-cd",
    )
    cd_root_protos = {
        cid: next(f.segments for f in sub_cd_wl.forms if f.taxon_id == "D" and f.concept_id == cid)
        for cid in concepts
    }
    ws_cd.commit_mutation(
        "commit_node_proto_lexicon",
        "Commit Root proto-lexicon for Clade_CD.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": NodeProtoLexiconState(
                    node_id="Root",
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept=cd_root_protos,
                    reconstructed_concept_count=len(cd_root_protos),
                    total_target_concepts=len(concepts),
                    unaccounted_column_rate=0.0,
                    status="finalized",
                )
            }
        },
    )
    ws_cd.commit_mutation(
        "dissolve_clade",
        "Record archived clade with colliding dissolved_node_id='Root' for Polish 1 remapping check.",
        lambda snap, alloc: {
            "archived_clades": (
                *snap.archived_clades,
                ArchivedCladeRecord(
                    archive_id=alloc.next_archived_clade_id(),
                    dissolved_node_id="Root",
                    member_children=("C", "D"),
                    member_leaf_ids=("C", "D"),
                    proposed_at_rev=0,
                    dissolved_at_rev=snap.rev + 1,
                    original_rationale="Simulated rejected test clade.",
                    conflict_evidence_summary="Conflicts with test split.",
                    dissolution_rationale="Dissolved cleanly.",
                ),
            )
        },
    )

    dos_ab = compile_promoted_clade_dossier(ws_ab, subsession_id="s1", promoted_taxon_id="Clade_AB", r07_tier1_defects=0)
    dos_cd = compile_promoted_clade_dossier(ws_cd, subsession_id="s2", promoted_taxon_id="Clade_CD", r07_tier1_defects=0)
    part = MacroTriagePartition(
        rationale="Two clades both minting colliding r1/r2 rules, defining_rule_ids, and borrowing brackets.",
        dataset_id="dedup_rules_test",
        hierarchical_threshold=15,
        fat_clades=(
            MacroTriageCladeSpec(rationale="Group A, B, E.", clade_id="Clade_AB", subsession_id="s1", member_taxon_ids=("A", "B", "E")),
            MacroTriageCladeSpec(rationale="Group C and D.", clade_id="Clade_CD", subsession_id="s2", member_taxon_ids=("C", "D")),
        ),
        untouched_isolates=(),
    )
    s3_wl = compose_stage3_wordlist_input(raw, part, (dos_ab, dos_cd))
    s3_ws = FamilyWorkspace(s3_wl)
    s3_ws.attach_promoted_clade_dossier(dos_ab)
    s3_ws.attach_promoted_clade_dossier(dos_cd)

    # Stage-3 ALSO mints colliding rule_id="r1" on Root->Clade_AB + Stage-3 clade loan with after_rule="r1"
    # + Stage-3 promoted revision on Clade_AB CONCEPT_001 (*f a t a -> *q a t a) forcing PR1 & PR2 on 2 sibling edges!
    edit_branch_rules_tool(
        EditBranchRulesArgs(
            rationale="Stage-3 labial spirantization r1 on Root->Clade_AB.",
            parent_id="Root",
            child_id="Clade_AB",
            action="append",
            rules=(
                OrderedSoundRuleSpec(rationale="Stage-3 p > f.", rule_id="r1", operation="substitute", dsl="p > f / _"),
            ),
        ),
        s3_ws,
        "s3-r1",
    )
    mark_borrowing(
        MarkBorrowingArgs(
            rationale="Stage-3 clade loan on Clade_AB CONCEPT_004 borrowed after Stage-3 r1.",
            form_id="Clade_AB:CONCEPT_004:k1",
            status="borrowed",
            donor="Clade_CD",
            after_rule="r1",
        ),
        s3_ws,
        "s3-loan",
    )
    revise_promoted_proto_form(
        RevisePromotedProtoFormArgs(
            rationale="Revise Clade_AB CONCEPT_001 initial to *q to test multi-edge PR1/PR2 global uniqueness.",
            taxon_id="Clade_AB",
            concept_id="CONCEPT_001",
            revised_segments=("q", "a", "t", "a"),
        ),
        s3_ws,
        "s3-rev",
    )
    s3_root_protos = {
        cid: next(f.segments for f in forms if f.taxon_id == "D" and f.concept_id == cid)
        for cid in concepts
    }
    s3_ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Commit Stage-3 Root proto-lexicon.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": NodeProtoLexiconState(
                    node_id="Root",
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept=s3_root_protos,
                    reconstructed_concept_count=len(s3_root_protos),
                    total_target_concepts=len(concepts),
                    unaccounted_column_rate=0.0,
                    status="finalized",
                )
            }
        },
    )

    stitched = stitch_hierarchical_workspace(raw, s3_ws, {"Clade_AB": ws_ab, "Clade_CD": ws_cd})
    snap = stitched.current_snapshot

    # 1. ALL rule IDs across EVERY edge in stitched workspace (including reconciled PR1/PR2!) MUST be globally unique!
    all_rule_ids = [r.rule_id for rules in snap.branch_rules.values() for r in rules]
    assert len(all_rule_ids) == len(set(all_rule_ids)) == 7
    # Stage-3 Root->Clade_AB kept primary "r1"!
    assert [r.rule_id for r in snap.branch_rules["Root->Clade_AB"]] == ["r1"]
    ab_sub_ids = [r.rule_id for r in snap.branch_rules["Clade_AB->Sub_AB"]]
    ab_e_ids = [r.rule_id for r in snap.branch_rules["Clade_AB->E"]]
    sub_a_ids = [r.rule_id for r in snap.branch_rules["Sub_AB->A"]]
    cd_c_ids = [r.rule_id for r in snap.branch_rules["Clade_CD->C"]]
    assert "r1" not in ab_sub_ids and "r1" not in cd_c_ids
    # Reconciled PR* rules on sibling edges Clade_AB->Sub_AB & Clade_AB->E have distinct globally unique IDs (PR1, PR2)!
    pr_ids = [rid for rid in all_rule_ids if rid.startswith("PR")]
    assert len(pr_ids) == 2 and len(set(pr_ids)) == 2
    assert any(rid.startswith("PR") for rid in ab_sub_ids)
    assert any(rid.startswith("PR") for rid in ab_e_ids)
    # TreeNodeState.defining_rule_ids on Sub_AB synced from colliding "r1" to the remapped rule ID!
    assert snap.nodes["Sub_AB"].defining_rule_ids == (ab_sub_ids[0],)
    assert snap.nodes["Sub_AB"].defining_rule_ids != ("r1",)

    # 2. BorrowingAnnotation.after_rule / before_rule cleanly remapped (both bare and edge-qualified)!
    loan_a = snap.borrowings["A:CONCEPT_002:1"]
    assert loan_a.after_rule == ab_sub_ids[0]
    assert loan_a.before_rule == sub_a_ids[0]
    loan_c = snap.borrowings["C:CONCEPT_003:1"]
    assert loan_c.after_rule == f"Clade_CD->C:{cd_c_ids[0]}"
    assert loan_c.before_rule == f"Clade_CD->C:{cd_c_ids[1]}"
    # Stage-3 propagated clade loan keeps after_rule="r1" (unshadowed because Clade_AB->Sub_AB no longer has "r1"!)
    loan_ab_c4 = snap.borrowings["A:CONCEPT_004:1"]
    assert loan_ab_c4.after_rule == "r1"

    # 3. Post-stitch edit_branch_rules(action="replace", target_rule_id="r1") succeeds without collision!
    edit_res = edit_branch_rules_tool(
        EditBranchRulesArgs(
            rationale="Post-stitch rule replacement on unique Stage-3 r1 must succeed cleanly.",
            parent_id="Root",
            child_id="Clade_AB",
            action="replace",
            target_rule_id="r1",
            rules=(
                OrderedSoundRuleSpec(rationale="Refined labial spirantization.", rule_id="r1", operation="substitute", dsl="p > f / _"),
            ),
        ),
        stitched,
        "post-stitch-edit",
    )
    assert edit_res.rev == 1

    # 4. Polish 1 & 2: archived_clades remapped dissolved_node_id ('Root' -> 'Clade_CD') and
    #    Stage-2 SemanticShiftLink preserved target_cognate_cluster_id pointing to a valid stitched cluster!
    assert any(rec.dissolved_node_id == "Clade_CD" for rec in stitched.current_snapshot.archived_clades)
    assert len(stitched.current_snapshot.semantic_shifts) == 2
    for shift in stitched.current_snapshot.semantic_shifts:
        assert shift.target_cognate_cluster_id is not None
        assert shift.target_cognate_cluster_id in stitched.current_snapshot.cognate_clusters

    # 5. Real end-to-end Axis 3 evaluate_synthphylo_reconstruction stratum containment check
    #    (proving A:CONCEPT_004:1 at t=0.8 with after_rule="r1" resolves to Root->Clade_AB:r1 at t=0.5
    #     instead of being shadowed by Clade_AB->Sub_AB at t=1.0, and both Stage-2 bare & qualified loans pass!)
    sub_eval = workspace_to_synthphylo_submission(stitched)
    truth_bundle_dir = tmp_path / "dedup_axis3_bundle"
    truth_dir = truth_bundle_dir / "truth"
    cldf_truth_dir = truth_dir / "cldf_truth"
    truth_dir.mkdir(parents=True, exist_ok=True)
    cldf_truth_dir.mkdir(parents=True, exist_ok=True)

    true_newick = "(((A:1.0,B:1.0)Sub_AB:1.0,E:2.0)Clade_AB:1.0,(C:2.0,D:2.0)Clade_CD:1.0)Root;"
    (truth_dir / "tree.nwk").write_text(true_newick + "\n", encoding="utf-8")
    _write_csv(
        cldf_truth_dir / "trees.csv",
        ["ID", "Name", "Description", "Newick"],
        [{"ID": "T01", "Name": "dedup_rules_test", "Description": "5-taxon dedup tree", "Newick": true_newick}],
    )
    cog_rows: list[dict[str, object]] = []
    loan_rows: list[dict[str, object]] = []
    blind_form_map: dict[str, str] = {}
    loan_event_map = {
        "A:CONCEPT_002:1": "EV_LOAN_A_C2",
        "C:CONCEPT_003:1": "EV_LOAN_C_C3",
        "A:CONCEPT_004:1": "EV_LOAN_AB_C4",
        "B:CONCEPT_004:1": "EV_LOAN_AB_C4",
        "E:CONCEPT_004:1": "EV_LOAN_AB_C4",
    }
    for idx, f in enumerate(forms, start=1):
        blind_form_map[f.form_id] = f.form_id
        ev_id = loan_event_map.get(f.form_id, "")
        cog_rows.append(
            {
                "ID": f"CG{idx:04d}",
                "Form_ID": f.form_id,
                "Raw_Form_ID": f.form_id,
                "Cognateset_ID": f"CS_{f.concept_id}",
                "Raw_Etymon_ID": f"ETY_{f.concept_id}",
                "Segment_Slice": f"1:{len(f.segments)}",
                "Doubt": "false",
            }
        )
        loan_rows.append(
            {
                "Form_ID": f.form_id,
                "Raw_Form_ID": f.form_id,
                "Language_ID": f.taxon_id,
                "Raw_Language_ID": f.taxon_id,
                "Parameter_ID": f.concept_id,
                "Loan": "true" if ev_id else "false",
                "Loan_Event_ID": ev_id,
                "Segments": " ".join(f.segments),
            }
        )
    _write_csv(
        cldf_truth_dir / "cognates.csv",
        ["ID", "Form_ID", "Raw_Form_ID", "Cognateset_ID", "Raw_Etymon_ID", "Segment_Slice", "Doubt"],
        cog_rows,
    )
    _write_csv(
        cldf_truth_dir / "forms_loans.csv",
        ["Form_ID", "Raw_Form_ID", "Language_ID", "Raw_Language_ID", "Parameter_ID", "Loan", "Loan_Event_ID", "Segments"],
        loan_rows,
    )
    _write_csv(
        cldf_truth_dir / "paradigms_etymons.csv",
        ["ID", "Language_ID", "Raw_Language_ID", "Parameter_ID", "Cell_ID", "Raw_Cell_ID", "Is_Citation", "Etymon_ID", "Raw_Etymon_ID"],
        [],
    )
    all_toks = sorted({seg for f in forms for seg in f.segments} | {"q"})
    pforms_json: list[dict[str, object]] = []
    oracles_json: list[dict[str, object]] = []
    for nid, fmap in (
        ("Root", s3_root_protos),
        ("Clade_AB", ab_root_protos),
        ("Sub_AB", sub_ab_protos),
        ("Clade_CD", cd_root_protos),
    ):
        for cid, toks in sorted(fmap.items()):
            pforms_json.append(
                {
                    "form_id": f"PF_{nid}_{cid}",
                    "node_id": nid,
                    "concept_id": cid,
                    "cell_id": "citation",
                    "tokens": list(toks),
                    "morpheme_slices": [
                        {"morph_id": "m1", "etymon_id": f"ETY_{cid}", "role": "root", "start_index": 1, "end_index": len(toks), "tokens": list(toks)}
                    ],
                    "etymon_id": f"ETY_{cid}",
                    "gold_evidence_kind": "synthetic",
                    "validity_by_view": [
                        {"regime": "blind_observed__subtree_only", "view": "raw_tokens", "validity": "validated_target", "note": None, "tie_alternatives": []}
                    ],
                }
            )
            oracles_json.append(
                {
                    "node_id": nid,
                    "concept_id": cid,
                    "level_0": {
                        "etymon_identifiable": True,
                        "num_competing_etymons": 1,
                        "etymon_tie_probability": 1.0,
                        "parallel_semantic_shift_homoplasy": False,
                        "fully_cognate_across_children": True,
                        "cognate_leaf_fraction": 1.0,
                    },
                    "level_i_by_view": [
                        {
                            "regime": "blind_observed__subtree_only",
                            "view": "raw_tokens",
                            "candidate_inventory_size": len(all_toks),
                            "exact_fiber_size": 1,
                            "consistent_tie_upper_bound": 1.0,
                            "bayes_tie_expectation": 1.0,
                            "dominant_failure_modes": ["identifiable"],
                            "recommended_validity": "validated_target",
                        }
                    ],
                    "level_ii_by_view": [],
                }
            )
    (truth_dir / "proto_lexicons.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-truth-v1.1",
                "family_id": "dedup_rules_test",
                "dataset_id": "dedup_rules_test",
                "root_node_id": "Root",
                "newick": true_newick,
                "proto_forms": pforms_json,
                "node_inventories": {n: all_toks for n in ("Root", "Clade_AB", "Sub_AB", "Clade_CD")},
                "blind_leaf_id_map": {t.taxon_id: t.taxon_id for t in taxa},
                "blind_cognateset_map": {f"CS_{c}": f"ETY_{c}" for c in concepts},
                "blind_form_id_map": blind_form_map,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (truth_dir / "branch_rules.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-truth-v1.1",
                "family_id": "dedup_rules_test",
                "rules": [
                    {
                        "rule_id": "TR_S3", "branch_id": "Root->Clade_AB", "step_order": 0, "time_from_root_ky": 0.5,
                        "rule_family": "lenition", "operation": "substitute", "target_predicate": {"labial": "+"},
                        "feature_delta": {"continuant": "+"}, "target_symbols": ["p"], "explicit_mapping": {"p": "f"},
                        "dsl_projection": "p > f / _", "affected_form_count": 10,
                    },
                    {
                        "rule_id": "TR_AB1", "branch_id": "Clade_AB->Sub_AB", "step_order": 0, "time_from_root_ky": 1.0,
                        "rule_family": "lenition", "operation": "substitute", "target_predicate": {"coronal": "+"},
                        "feature_delta": {"continuant": "+"}, "target_symbols": ["t"], "explicit_mapping": {"t": "θ"},
                        "dsl_projection": "t > θ / _", "affected_form_count": 3,
                    },
                    {
                        "rule_id": "TR_A2", "branch_id": "Sub_AB->A", "step_order": 0, "time_from_root_ky": 2.0,
                        "rule_family": "vowel_shift", "operation": "substitute", "target_predicate": {"low": "+"},
                        "feature_delta": {"low": "-"}, "target_symbols": ["a"], "explicit_mapping": {"a": "e"},
                        "dsl_projection": "a > e / _ #", "affected_form_count": 10,
                    },
                    {
                        "rule_id": "TR_C1", "branch_id": "Clade_CD->C", "step_order": 0, "time_from_root_ky": 1.1,
                        "rule_family": "lenition", "operation": "substitute", "target_predicate": {"coronal": "+"},
                        "feature_delta": {"strident": "+"}, "target_symbols": ["t"], "explicit_mapping": {"t": "s"},
                        "dsl_projection": "t > s / _", "affected_form_count": 3,
                    },
                    {
                        "rule_id": "TR_C2", "branch_id": "Clade_CD->C", "step_order": 1, "time_from_root_ky": 2.1,
                        "rule_family": "vowel_shift", "operation": "substitute", "target_predicate": {"low": "+"},
                        "feature_delta": {"round": "+"}, "target_symbols": ["a"], "explicit_mapping": {"a": "o"},
                        "dsl_projection": "a > o / _ #", "affected_form_count": 10,
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (truth_dir / "events.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-truth-v1.1",
                "family_id": "dedup_rules_test",
                "events": [
                    {
                        "event_id": "EV_LOAN_AB_C4",
                        "branch_id": "Root->Clade_AB",
                        "step_order": 1,
                        "time_from_root_ky": 0.8,
                        "event_kind": "borrowing",
                        "donor_node_id": "Clade_CD",
                        "affected_concept_ids": ["CONCEPT_004"],
                        "affected_form_ids": ["A:CONCEPT_004:1", "B:CONCEPT_004:1", "E:CONCEPT_004:1"],
                        "details": {"is_cryptic": True, "loan_age_fraction": 0.4, "is_external_substrate": False},
                    },
                    {
                        "event_id": "EV_LOAN_A_C2",
                        "branch_id": "Sub_AB->A",
                        "step_order": 1,
                        "time_from_root_ky": 1.5,
                        "event_kind": "borrowing",
                        "donor_node_id": "E",
                        "affected_concept_ids": ["CONCEPT_002"],
                        "affected_form_ids": ["A:CONCEPT_002:1"],
                        "details": {"is_cryptic": False, "loan_age_fraction": 0.75, "is_external_substrate": False},
                    },
                    {
                        "event_id": "EV_LOAN_C_C3",
                        "branch_id": "Clade_CD->C",
                        "step_order": 1,
                        "time_from_root_ky": 1.6,
                        "event_kind": "borrowing",
                        "donor_node_id": "D",
                        "affected_concept_ids": ["CONCEPT_003"],
                        "affected_form_ids": ["C:CONCEPT_003:1"],
                        "details": {"is_cryptic": False, "loan_age_fraction": 0.75, "is_external_substrate": False},
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (truth_dir / "derivation_traces.json").write_text(
        json.dumps({"schema_version": "synthphylo-truth-v1.1", "family_id": "dedup_rules_test", "edges": []}, indent=2),
        encoding="utf-8",
    )
    (truth_dir / "paradigms.json").write_text(
        json.dumps({"schema_version": "synthphylo-truth-v1.1", "family_id": "dedup_rules_test", "morphology_profile": "isolating", "paradigms": []}, indent=2),
        encoding="utf-8",
    )
    (truth_dir / "identifiability_oracle.json").write_text(
        json.dumps({"schema_version": "identifiability-oracle-v1", "family_id": "dedup_rules_test", "dataset_id": "dedup_rules_test", "records": oracles_json}, indent=2),
        encoding="utf-8",
    )
    truth_bundle = load_synthphylo_truth_bundle(truth_bundle_dir)
    eval_rep = evaluate_synthphylo_reconstruction(truth_bundle, sub_eval)
    assert eval_rep.borrowing.relative_stratum_specified_rate == pytest.approx(1.0)
    assert eval_rep.borrowing.relative_stratum_containment_rate == pytest.approx(1.0)


def test_cli_hierarchical_blind_workspace_run_and_v4_resume_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gate 7 Blocker 2: CLI --mode blind-workspace > threshold runs HierarchicalFamilyOrchestrator
    AND --resume on the written stitched v4.0 checkpoint succeeds with zero input_sha256 or empty-prompt errors!"""
    import cognate_reconstruction.cli as cli

    wl25, root_forms, _clade_protos, _true_clades = _build_25_taxon_macro_family()
    wl_path = tmp_path / "macro25_wordlist.json"
    wl_path.write_text(wl25.model_dump_json(indent=2), encoding="utf-8")

    # Simple provider that handles any Stage-2 / Stage-3 / resumed session cleanly
    class _CliMockProvider:
        completion_kwargs: dict[str, Any] = {}
        reasoning_decision: dict[str, Any] = {}

        def complete(
            self,
            messages: list[LLMMessage],
            tools: list[Any],
            *,
            tool_choice: str = "auto",
            max_tokens_override: int | None = None,
        ) -> ProviderResponse:
            del tool_choice, max_tokens_override
            assert len(messages) >= 2
            assert messages[0].role == MessageRole.SYSTEM
            assert messages[1].role == MessageRole.USER
            # Return stop message cleanly (Stage-2 uses deterministic draft fallback cleanly!)
            return _mk_response(content="Session step complete.")

    mock_prov = _CliMockProvider()
    orig_provider_and_cfg = cli._provider_and_configuration

    def _patched_provider_and_cfg(args: Any, *, compatibility_policy: str = "operational-retry-v1") -> Any:
        _real_prov, cfg_sha, public, comps = orig_provider_and_cfg(
            args, compatibility_policy=compatibility_policy
        )
        return mock_prov, cfg_sha, public, comps

    monkeypatch.setattr(cli, "_provider_and_configuration", _patched_provider_and_cfg)

    run_dir = tmp_path / "cli_hier_run"
    cp_path = run_dir / "checkpoint.json"
    out_path = run_dir / "result.json"
    parser = cli._parser()

    # 1. Fresh hierarchical CLI run (> 15 taxa)
    ns_run = parser.parse_args(
        [
            "infer",
            "--input", str(wl_path),
            "--output", str(out_path),
            "--checkpoint", str(cp_path),
            "--model", "mock-model",
            "--mode", "blind-workspace",
            "--hierarchical-threshold", "15",
            "--no-preflight",
        ]
    )
    cli._command_infer(ns_run)
    assert cp_path.exists()
    assert (run_dir / "triage_manifest.json").exists()
    assert (run_dir / "hierarchical_manifest.json").exists()
    assert (run_dir / "synthphylo_submission.json").exists()
    assert out_path.exists()

    # 2. Resume directly from the stitched hierarchical v4.0 checkpoint via CLI --resume!
    out_resumed = run_dir / "resumed_result.json"
    ns_resume = parser.parse_args(
        [
            "infer",
            "--input", str(wl_path),
            "--output", str(out_resumed),
            "--checkpoint", str(cp_path),
            "--resume",
            "--model", "mock-model",
            "--mode", "blind-workspace",
            "--hierarchical-threshold", "15",
            "--no-preflight",
        ]
    )
    cli._command_infer(ns_resume)
    assert out_resumed.exists()
    resumed_payload = json.loads(out_resumed.read_text(encoding="utf-8"))
    assert resumed_payload["dataset_id"] == wl25.dataset_id
    assert len(resumed_payload["prompt_messages"]) >= 2


def test_segment_morphemes_rejects_llm_reconstructed_and_dossier_tiebreak_and_unknown_donor_count() -> None:
    """Gate 7 Blocker 3 + §5 Polish 3: segment_morphemes attested-only guard, deterministic smallest
    cluster_id tie-break, and donor='?' counted in stripped_intra_clade_loan_count."""
    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        WorkspaceMorphemeSegmentationSpec,
        WorkspaceSegmentMorphemesArgs,
        workspace_segment_morphemes,
    )

    # 1. segment_morphemes MUST hard-reject llm_reconstructed forms (preserving ambiguous_slots!)
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    forms: list[InputForm] = []
    for i, cid in enumerate(concepts):
        forms.append(
            InputForm(
                form_id=f"Proto_West:{cid}:k1",
                taxon_id="Proto_West",
                concept_id=cid,
                segments=("p", "o", "t", "a"),
                origin="llm_reconstructed",
                candidate_rank=1,
                confidence=0.85,
                ambiguous_slots={1: ("o", "a")} if i == 0 else {},
                witness_role="primary_proto",
                witness_support_count=4,
            )
        )
        forms.append(
            InputForm(
                form_id=f"Lang_E:{cid}:1",
                taxon_id="Lang_E",
                concept_id=cid,
                segments=("p", "o", "t", "a"),
                origin="attested",
            )
        )
    wl_s3 = WordlistInput(
        dataset_id="seg_guard_test",
        taxa=(
            TaxonSpec(
                taxon_id="Proto_West",
                origin="llm_reconstructed",
                subsession_id="s1",
                member_leaf_ids=("W1", "W2", "W3", "W4"),
                promoted_inventory=("p", "t", "o", "a"),
            ),
            TaxonSpec(taxon_id="Lang_E", origin="attested"),
        ),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws_s3 = FamilyWorkspace(wl_s3)
    with pytest.raises(ToolInputError) as exc_seg:
        workspace_segment_morphemes(
            WorkspaceSegmentMorphemesArgs(
                rationale="Trying to manually segment an llm_reconstructed promoted proto form.",
                node_id="Root",
                segmentations=(
                    WorkspaceMorphemeSegmentationSpec(
                        form_id="Proto_West:C001:k1",
                        segments=("p", "-", "o", "t", "a"),
                    ),
                ),
            ),
            ws_s3,
            "call-bad-seg",
        )
    assert "inspect_clade_witnesses" in str(exc_seg.value)
    assert "revise_promoted_proto_form" in str(exc_seg.value)

    # 2. Tie-break in compile_promoted_clade_dossier picks lexicographically smallest cg1 (not cg2!)
    #    AND counts donor="?" quarantined loans in stripped_intra_clade_loan_count!
    ws_sub = _build_stage2_west_clade_workspace()
    mark_borrowing(
        MarkBorrowingArgs(
            rationale="Quarantine W03:C009:1 with unknown donor '?' during Stage 2.",
            form_id="W03:C009:1",
            status="borrowed",
            donor="?",
        ),
        ws_sub,
        "call-unknown-donor-loan",
    )
    # Create an exact equal-size tie on C008: cg1 (W01,W02) vs cg2 (W03,W04)
    def _tie_c008(snap: Any, _alloc: Any) -> dict[str, Any]:
        cgs = {k: v for k, v in snap.cognate_clusters.items() if v.concept_id != "C008"}
        cgs["cg901"] = CognateClusterState(
            cluster_id="cg901",
            concept_id="C008",
            form_ids=("W01:C008:1", "W02:C008:1"),
            origin="agent_edited",
            rationale="First tied cluster cg901.",
            updated_at_rev=snap.rev + 1,
        )
        cgs["cg902"] = CognateClusterState(
            cluster_id="cg902",
            concept_id="C008",
            form_ids=("W03:C008:1", "W04:C008:1"),
            origin="agent_edited",
            rationale="Second tied cluster cg902 (must NOT beat cg901!).",
            updated_at_rev=snap.rev + 1,
        )
        return {"cognate_clusters": cgs}

    ws_sub.commit_mutation("edit_cognate_clusters", "Set exact equal-size cluster tie on C008.", _tie_c008)
    dos = compile_promoted_clade_dossier(
        ws_sub, subsession_id="s1", promoted_taxon_id="Proto_West", r07_tier1_defects=0
    )
    # 8 prior intra-clade loans + 1 new donor="?" loan = 9!
    assert dos.stripped_intra_clade_loan_count == 9
    # Verify tie-break deterministically picked cg901 (W01, W02) so conservative W07 was NOT in cg901
    c008_primary = dos.primary_form_for_concept("C008")
    assert c008_primary is not None and c008_primary.witness_support_count == 2


def test_empty_root_non_reducing_triage_zero_sim_and_stage2_budget_stop_resilience(
    tmp_path: Path,
) -> None:
    """Gate 7 Blocker 4: empty Root lexicon guard, non-reducing all-isolates commit_macro_triage
    rejection, 0.0-similarity deterministic progress guarantee, and Stage-2 budget-stop draft fallback."""
    from cognate_reconstruction.agent.tools.promotion_tools import (
        CommitMacroTriageArgs,
        MacroTriageContext,
        commit_macro_triage,
    )
    from cognate_reconstruction.agent.hierarchical_orchestrator import (
        MacroTriageDiagnostics,
        TaxonNeighborSummary,
    )

    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    taxa6 = tuple(TaxonSpec(taxon_id=f"T{i}", origin="attested") for i in range(1, 7))
    forms6 = tuple(
        InputForm(
            form_id=f"T{i}:{cid}:1",
            taxon_id=f"T{i}",
            concept_id=cid,
            segments=("p", "a", "t", "a") if i <= 3 else ("b", "o", "d", "u"),
            origin="attested",
        )
        for i in range(1, 7)
        for cid in concepts
    )
    wl6 = WordlistInput(dataset_id="b4_test", taxa=taxa6, concept_ids=concepts, forms=forms6)

    # 1. commit_macro_triage MUST reject non-reducing all-isolates partition when len(taxa) > threshold!
    ctx = MacroTriageContext(wl6, hierarchical_threshold=4)
    with pytest.raises(ToolInputError) as exc_triage:
        commit_macro_triage(
            CommitMacroTriageArgs(
                rationale="Trying to leave every single taxon as an isolate without reducing count.",
                fat_clades=(),
                untouched_isolates=("T1", "T2", "T3", "T4", "T5", "T6"),
            ),
            ctx,
            "call-all-iso",
        )
    assert exc_triage.value.code == "invalid-macro-triage"

    # 2. propose_deterministic_macro_triage_partition on all-0.0 pairwise similarities STILL reduces < len(taxa)!
    zero_sim = {f"T{i}": {f"T{j}": (1.0 if i == j else 0.0) for j in range(1, 7)} for i in range(1, 7)}
    zero_innov = {f"T{i}": {f"T{j}": 0 for j in range(1, 7)} for i in range(1, 7)}
    zero_diag = MacroTriageDiagnostics(
        dataset_id="b4_test",
        taxon_ids=tuple(f"T{i}" for i in range(1, 7)),
        concept_count=10,
        pairwise_similarity=zero_sim,
        lexstat_pmi_similarity=zero_sim,
        shared_innovation_counts=zero_innov,
        taxon_summaries=tuple(
            TaxonNeighborSummary(
                taxon_id=f"T{i}",
                max_neighbor_similarity=0.0,
                nearest_neighbors=(),
                shared_innovation_degree=0.0,
                isolate_candidate=True,
            )
            for i in range(1, 7)
        ),
        suggested_merge_threshold=0.55,
    )
    part_zero = propose_deterministic_macro_triage_partition(
        wl6, hierarchical_threshold=4, diagnostics=zero_diag
    )
    assert len(part_zero.fat_clades) >= 1
    assert part_zero.stage3_taxon_count < len(wl6.taxa)

    # 3. Empty Root proto-lexicon (proto_forms_by_concept={}) in Stage-3 does NOT crash stitch_hierarchical_workspace!
    ws_s1 = FamilyWorkspace(
        WordlistInput(
            dataset_id="s1",
            taxa=taxa6[:3],
            concept_ids=concepts,
            forms=tuple(f for f in forms6 if f.taxon_id in {"T1", "T2", "T3"}),
        )
    )
    ws_s2 = FamilyWorkspace(
        WordlistInput(
            dataset_id="s2",
            taxa=taxa6[3:],
            concept_ids=concepts,
            forms=tuple(f for f in forms6 if f.taxon_id in {"T4", "T5", "T6"}),
        )
    )
    for ws_sub, segs in ((ws_s1, ("p", "a", "t", "a")), (ws_s2, ("b", "o", "d", "u"))):
        ws_sub.commit_mutation(
            "commit_node_proto_lexicon",
            "Commit Stage-2 Root proto-lexicon.",
            lambda snap, _alloc, _s=segs: {
                "node_proto_lexicons": {
                    "Root": NodeProtoLexiconState(
                        node_id="Root",
                        committed_at_rev=snap.rev + 1,
                        proto_forms_by_concept={cid: _s for cid in concepts},
                        reconstructed_concept_count=len(concepts),
                        total_target_concepts=len(concepts),
                        unaccounted_column_rate=0.0,
                        status="finalized",
                    )
                }
            },
        )
    d1 = compile_promoted_clade_dossier(ws_s1, subsession_id="s1", promoted_taxon_id="Clade_1", r07_tier1_defects=0)
    d2 = compile_promoted_clade_dossier(ws_s2, subsession_id="s2", promoted_taxon_id="Clade_2", r07_tier1_defects=0)
    part2 = MacroTriagePartition(
        rationale="Two 3-taxon clades for empty Root stitch test.",
        dataset_id="b4_test",
        hierarchical_threshold=4,
        fat_clades=(
            MacroTriageCladeSpec(rationale="First clade.", clade_id="Clade_1", subsession_id="s1", member_taxon_ids=("T1", "T2", "T3")),
            MacroTriageCladeSpec(rationale="Second clade.", clade_id="Clade_2", subsession_id="s2", member_taxon_ids=("T4", "T5", "T6")),
        ),
        untouched_isolates=(),
    )
    s3_empty_root = FamilyWorkspace(compose_stage3_wordlist_input(wl6, part2, (d1, d2)))
    s3_empty_root.commit_mutation(
        "commit_node_proto_lexicon",
        "Record an empty Root proto-lexicon entry.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": NodeProtoLexiconState(
                    node_id="Root",
                    committed_at_rev=snap.rev + 1,
                    proto_forms_by_concept={},
                    reconstructed_concept_count=0,
                    total_target_concepts=len(concepts),
                    unaccounted_column_rate=1.0,
                    status="draft",
                )
            }
        },
    )
    stitched_empty = stitch_hierarchical_workspace(wl6, s3_empty_root, {"Clade_1": ws_s1, "Clade_2": ws_s2})
    assert stitched_empty.descendant_leaves("Root") == frozenset(wl6.taxon_ids)

    # 4. Stage-2 hitting max_turns=1 before committing Root synthesizes deterministic draft Root fallback,
    #    stitches, saves checkpoint, and reports finalized=False cleanly without crashing!
    class _BudgetLoopProvider:
        def complete(self, messages: list[LLMMessage], tools: list[Any], *, tool_choice: str = "auto", max_tokens_override: int | None = None) -> ProviderResponse:
            del messages, tools, tool_choice, max_tokens_override
            return _mk_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="b-rwb",
                        name="read_working_board",
                        arguments={},
                    ),
                )
            )

    budget_dir = tmp_path / "budget_stop_run"
    budget_orch = HierarchicalFamilyOrchestrator(
        _BudgetLoopProvider(),  # type: ignore[arg-type]
        wl6,
        hierarchical_threshold=4,
        triage_mode="deterministic",
        max_turns=1,
        max_turns_explicit=True,
        run_dir=budget_dir,
        run_id="budget-stop-test",
    )
    budget_res = budget_orch.run()
    assert budget_res.used_hierarchy is True
    assert budget_res.finalized is False
    assert all(rec.finalized is False for rec in budget_res.subsession_records)
    assert budget_orch.stitched_workspace is not None
    assert budget_orch.stitched_workspace.descendant_leaves("Root") == frozenset(wl6.taxon_ids)
    assert (budget_dir / "checkpoint.json").exists()
    assert (budget_dir / "hierarchical_manifest.json").exists()
