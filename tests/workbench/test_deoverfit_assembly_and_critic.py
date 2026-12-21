"""Comprehensive unit tests for De-Overfitting Fixes 1-4 (Assembly, Backfill & Critic).

Covers:
- Fix 1: Phase-4 -> Phase-5 `backfill_ancestor_descendant_proto_gaps` ordering bug,
  `backfilled_concepts` provenance tracking, automatic refresh/pruning on
  `edit_branch_rules`, explicit agent re-commit override clearing provenance,
  checkpoint round-trip compatibility, pre-R07 backfill auditing in
  `finalize_reconstruction`, and transparent `backfilled_proto_slot_count` reporting.
- Fix 2: Wanderwort / horizontal-loan veto (blocking unflagged loans even when
  co-clustered, while preserving conditioned exceptions and chain shifts),
  borrowed/suspect exclusion, rule-projected fast-branch Dollo 1-child recovery,
  and bottom-up rule-inverted pre-image recovery.
- Fix 3: Multi-outlier sub-cluster truncation guard on wide polytomies (4-5 children
  with 2 outliers), conservatism-ranked fallback witness selection (replacing index 0),
  and short rule-explained cognate protection (e.g. French /o/ < *akwa).
- Fix 4: Check 5d non-phonological synapomorphy accounting (morphological, semantic-shift,
  and >= 3 exclusive lexical innovations vs missing-data guard) and 2D noise-resilient
  R07 branch residual gate (`exact_match_rate` x `mean_feature_ned`).
"""

from __future__ import annotations

import json
from pathlib import Path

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
from cognate_reconstruction.agent.tools.lexical_repair_tools import (
    apply_morpheme_pattern_tool,
)
from cognate_reconstruction.schemas.lexical_repairs import ApplyMorphemePatternArgs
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
    RealRunSubstanceV2Report,
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.schemas.inventory import AssemblyDetail
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import NodeProtoLexiconState
from cognate_reconstruction.traversal.checkpoint import WorkspaceSessionCheckpoint
from cognate_reconstruction.workspace.contact import (
    link_semantic_shift,
    mark_borrowing,
)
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


def _mk_lex(
    nid: str,
    pmap: dict[str, tuple[str, ...]],
    rev: int,
    *,
    total_targets: int | None = None,
    backfilled: tuple[str, ...] = (),
    status: str = "draft",
) -> NodeProtoLexiconState:
    return NodeProtoLexiconState(
        node_id=nid,
        committed_at_rev=rev,
        proto_forms_by_concept=pmap,
        backfilled_concepts=backfilled,
        reconstructed_concept_count=len(pmap),
        total_target_concepts=total_targets if total_targets is not None else len(pmap),
        unaccounted_column_rate=0.0,
        status=status,  # type: ignore[arg-type]
    )


def _claim_for_reflexes(
    ws: FamilyWorkspace,
    node_id: str,
    target_reflexes: tuple[str | None, ...],
    proto_segment: str,
) -> WorkspaceSharedClaimSpec:
    dos = survey_node_dossier(
        SurveyNodeDossierArgs(node_id=node_id, max_patterns=100), ws, f"dos-{node_id}"
    )
    match = next(
        (p for p in dos.disagreeing_patterns if p.reflexes == target_reflexes),
        None,
    )
    assert match is not None, (
        f"Pattern {target_reflexes} not found on {node_id}; got {[p.reflexes for p in dos.disagreeing_patterns]}"
    )
    return WorkspaceSharedClaimSpec(
        pattern_id=match.pattern_id,
        rationale=f"Assign *{proto_segment} to pattern {match.pattern_id} {list(target_reflexes)}.",
        proto_segment=proto_segment,
    )


# =============================================================================
# FIX 1: Phase-4 -> Phase-5 backfill refresh, provenance, checkpoint & pre-R07
# =============================================================================


def test_fix1_phase4_commit_then_phase5_rule_edit_refreshes_and_prunes_backfill() -> None:
    """Phase 3 (Proto_X) -> Phase 4 (Root before rules) -> Phase 5 (edit_branch_rules) refreshes stale backfill."""
    rows: dict[str, dict[str, tuple[str, ...]]] = {
        "C001": {
            "L1": ("p", "a", "t", "a"),
            "L2": ("p", "a", "t", "a"),
            "L3": ("p", "a", "t", "a"),
            "L4": ("p", "a", "t", "a"),
            "L5": ("p", "a", "t", "a"),
        },
        "C002": {
            "L1": ("ts", "a", "n", "a"),
            "L2": ("ts", "a", "n", "a"),
            "L3": ("ts", "a", "n", "a"),
            "L4": ("k", "a", "n", "a"),
            "L5": ("k", "a", "n", "a"),
        },
        # Concept missing from Proto_123 initially (L3 coined momo; Proto_12 has tsala; Root has kala).
        "C016": {
            "L1": ("ts", "a", "l", "a"),
            "L2": ("ts", "a", "l", "a"),
            "L3": ("m", "o", "m", "o"),
            "L4": ("k", "a", "l", "a"),
            "L5": ("k", "a", "l", "a"),
        },
    }
    concepts, forms = _mk_forms(rows)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix1_phase45_order",
            taxa=tuple(TaxonSpec(taxon_id=f"L{i}") for i in range(1, 6)),
            concept_ids=concepts,
            forms=forms,
        )
    )
    edit_cognate_clusters_tool(
        EditCognateClustersArgs(
            rationale="Merge tsala/kala cognates in C016.",
            concept_id="C016",
            action="merge_forms",
            form_ids=("F_L1_C016_01", "F_L2_C016_01", "F_L4_C016_01", "F_L5_C016_01"),
        ),
        ws,
        "merge-c16",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_123(L1, L2, L3) sharing k > ts / #_.",
            parent_id="Root",
            children=("L1", "L2", "L3"),
            proposed_node_id="Proto_123",
        ),
        ws,
        "p-123",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose nested Proto_12(L1, L2) under Proto_123.",
            parent_id="Proto_123",
            children=("L1", "L2"),
            proposed_node_id="Proto_12",
        ),
        ws,
        "p-12",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_45(L4, L5) basal sister.",
            parent_id="Root",
            children=("L4", "L5"),
            proposed_node_id="Proto_45",
        ),
        ws,
        "p-45",
    )

    # Phase 3: Seed Proto_12, Proto_45, and Proto_123 (deliberately missing C016).
    base_123 = {
        "C001": ("p", "a", "t", "a"),
        "C002": ("ts", "a", "n", "a"),
    }
    base_45 = {
        "C001": ("p", "a", "t", "a"),
        "C002": ("k", "a", "n", "a"),
        "C016": ("k", "a", "l", "a"),
    }
    proto12_forms = {**base_123, "C016": ("ts", "a", "l", "a")}
    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Seed Phase-3 Proto_12, Proto_45, and partial Proto_123 missing C016.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Proto_12": _mk_lex("Proto_12", proto12_forms, snap.rev + 1, total_targets=len(concepts)),
                "Proto_45": _mk_lex("Proto_45", base_45, snap.rev + 1, total_targets=len(concepts)),
                "Proto_123": _mk_lex("Proto_123", base_123, snap.rev + 1, total_targets=len(concepts)),
            }
        },
    )

    # Phase 4: Commit Root BEFORE installing Root->Proto_123 rules!
    asm_root = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_witness_child_id="Proto_45",
            concept_overrides={"C016": ("k", "a", "l", "a")},
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-root",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Phase 4: commit Root before installing Root->Proto_123 branch rules.",
            node_id="Root",
            hypothesis_id=asm_root.hypothesis_id,
        ),
        ws,
        "cm-root",
    )
    lex_123_phase4 = ws.current_snapshot.node_proto_lexicons["Proto_123"]
    # Temporarily backfilled unshifted *kala with explicit provenance tag!
    assert lex_123_phase4.proto_forms_by_concept["C016"] == ("k", "a", "l", "a")
    assert "C016" in lex_123_phase4.backfilled_concepts

    # Verify checkpoint round-trip preserves backfilled_concepts AND tolerates legacy JSON without it.
    ckpt_latest, ckpt_deltas, ckpt_counters = ws.export_checkpoint_state()
    ckpt = WorkspaceSessionCheckpoint(
        dataset_id=ws.dataset_id,
        wordlist_input=ws.wordlist_input,
        latest_snapshot=ckpt_latest,
        delta_journal=ckpt_deltas,
        id_counters=ckpt_counters,
    )
    ckpt_restored = WorkspaceSessionCheckpoint.model_validate_json(ckpt.model_dump_json())
    assert (
        ckpt_restored.latest_snapshot.node_proto_lexicons["Proto_123"].backfilled_concepts
        == lex_123_phase4.backfilled_concepts
    )
    assert "C016" in ckpt_restored.latest_snapshot.node_proto_lexicons["Proto_123"].backfilled_concepts
    ws_restored = FamilyWorkspace.from_checkpoint_state(
        ckpt_restored.wordlist_input,
        latest_snapshot=ckpt_restored.latest_snapshot,
        delta_journal=ckpt_restored.delta_journal,
        id_counters=ckpt_restored.id_counters,
    )
    assert (
        ws_restored.current_snapshot.node_proto_lexicons["Proto_123"].backfilled_concepts
        == lex_123_phase4.backfilled_concepts
    )
    legacy_payload = lex_123_phase4.model_dump(mode="json")
    legacy_payload.pop("backfilled_concepts", None)
    legacy_loaded = NodeProtoLexiconState.model_validate_json(json.dumps(legacy_payload))
    assert legacy_loaded.backfilled_concepts == ()

    # Phase 5: Install Root -> Proto_123 rule k > ts / #_ via edit_branch_rules!
    # Backfilled C016 MUST automatically refresh from stale *kala -> shifted *tsala!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Phase 5: install k > ts / #_ on Root->Proto_123; must refresh backfilled C016.",
            parent_id="Root",
            child_id="Proto_123",
            action="append",
            rules=(
                {
                    "rationale": "Initial velar affrication k > ts / #_.",
                    "rule_id": "K_AFF",
                    "dsl": "k > ts / # _",
                },
            ),
        ),
        ws,
        "r-k-aff",
    )
    lex_123_phase5 = ws.current_snapshot.node_proto_lexicons["Proto_123"]
    assert lex_123_phase5.proto_forms_by_concept["C016"] == ("ts", "a", "l", "a")
    assert "C016" in lex_123_phase5.backfilled_concepts

    # If Root is later revised to drop C016, stale backfilled C016 MUST be pruned from Proto_123!
    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Revise Root removing C016 to test stale backfill pruning.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                **snap.node_proto_lexicons,
                "Root": snap.node_proto_lexicons["Root"].model_copy(
                    update={
                        "proto_forms_by_concept": {
                            k: v
                            for k, v in snap.node_proto_lexicons["Root"].proto_forms_by_concept.items()
                            if k != "C016"
                        }
                    }
                ),
            }
        },
    )
    pruned_lex, _ = backfill_ancestor_descendant_proto_gaps(
        ws, ws.current_snapshot.node_proto_lexicons
    )
    assert "C016" not in pruned_lex["Proto_123"].proto_forms_by_concept
    assert "C016" not in pruned_lex["Proto_123"].backfilled_concepts

    # Restore Root[C016] and verify explicit agent re-commit on Proto_123 clears backfilled_concepts
    # so subsequent edit_branch_rules mutations NEVER overwrite agent-committed truth!
    asm_123_override = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_123",
            concept_overrides={"C016": ("tʃ", "a", "l", "a")},
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-123-ov",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Explicitly commit agent-assembled override *tʃala for C016 on Proto_123.",
            node_id="Proto_123",
            hypothesis_id=asm_123_override.hypothesis_id,
        ),
        ws,
        "cm-123-ov",
    )
    lex_123_agent = ws.current_snapshot.node_proto_lexicons["Proto_123"]
    assert lex_123_agent.proto_forms_by_concept["C016"] == ("tʃ", "a", "l", "a")
    assert "C016" not in lex_123_agent.backfilled_concepts

    # Mutate Root->Proto_123 rules again -> agent-committed C016 MUST stay untouched!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Replace k > ts with k > s / #_; agent-committed C016 must not be overwritten.",
            parent_id="Root",
            child_id="Proto_123",
            action="replace",
            target_rule_id="K_AFF",
            rules=(
                {
                    "rationale": "Test rule mutation on Root->Proto_123.",
                    "rule_id": "K_SIB",
                    "dsl": "k > s / # _",
                },
            ),
        ),
        ws,
        "r-k-sib",
    )
    assert ws.current_snapshot.node_proto_lexicons["Proto_123"].proto_forms_by_concept["C016"] == (
        "tʃ",
        "a",
        "l",
        "a",
    )


def test_fix1_finalize_runs_backfill_before_r07_and_reports_slot_counts(
    tmp_path: Path,
) -> None:
    """finalize_reconstruction runs backfill BEFORE R07 so projected forms are audited and reported."""
    # Root -> (Proto_A(Proto_Sub(L1, L2), L3), Proto_B(L4, L5))
    # Root has 6 concepts with #k; Root->Proto_A has k > x / #_, while Proto_Sub has #ts (so Proto_A->Proto_Sub
    # needs x > ts / #_!). Seed Proto_A missing 5 of the 6 concepts so BEFORE backfill Proto_A->Proto_Sub only
    # evaluates 1 concept (<3, so R07 wouldn't block), whereas AFTER pre-R07 backfill Proto_A->Proto_Sub
    # evaluates 6 concepts with 1/6 exact match and high feature NED -> R07 MUST CATCH AND REJECT!
    stems = (
        ("p", "a", "t", "a"),
        ("k", "a", "l", "a"),
        ("k", "o", "n", "a"),
        ("k", "u", "m", "i"),
        ("k", "i", "r", "a"),
        ("k", "e", "p", "u"),
    )
    cids = tuple(f"C{i:03d}" for i in range(1, 7))
    rows: dict[str, dict[str, tuple[str, ...]]] = {}
    for idx, (cid, st) in enumerate(zip(cids, stems, strict=True)):
        shifted = ("ts", "o", "z", "u") if idx >= 1 else st
        rows[cid] = {
            "L1": shifted,
            "L2": shifted,
            "L3": ("m", "u", "n", "u") if idx >= 1 else st,
            "L4": st,
            "L5": st,
        }
    concepts, forms = _mk_forms(rows, min_concepts=10)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix1_pre_r07_audit",
            taxa=tuple(TaxonSpec(taxon_id=f"L{i}") for i in range(1, 6)),
            concept_ids=concepts,
            forms=forms,
        )
    )
    for cid in cids[1:]:
        edit_cognate_clusters_tool(
            EditCognateClustersArgs(
                rationale=f"Link cognate L1/L2 with L4/L5 in {cid} while leaving L3 separate.",
                concept_id=cid,
                action="merge_forms",
                form_ids=(f"F_L1_{cid}_01", f"F_L2_{cid}_01", f"F_L4_{cid}_01", f"F_L5_{cid}_01"),
            ),
            ws,
            f"m-{cid}",
        )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_A(L1, L2, L3).",
            parent_id="Root",
            children=("L1", "L2", "L3"),
            proposed_node_id="Proto_A",
        ),
        ws,
        "p-a",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose nested Proto_Sub(L1, L2) under Proto_A.",
            parent_id="Proto_A",
            children=("L1", "L2"),
            proposed_node_id="Proto_Sub",
        ),
        ws,
        "p-sub",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_B(L4, L5).",
            parent_id="Root",
            children=("L4", "L5"),
            proposed_node_id="Proto_B",
        ),
        ws,
        "p-b",
    )
    # Mark Proto_Sub human_steered so Check 5d doesn't interfere with Check 4 R07 test.
    ws.commit_mutation(
        "propose_clade",
        "Mark Proto_Sub human_steered to isolate pre-R07 Check 4 backfill audit.",
        lambda snap, _alloc: {
            "nodes": {
                **snap.nodes,
                "Proto_Sub": snap.nodes["Proto_Sub"].model_copy(update={"origin": "human_steered"}),
            }
        },
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add k > x / #_ on Root->Proto_A.",
            parent_id="Root",
            child_id="Proto_A",
            action="append",
            rules=({"rationale": "Initial k > x.", "rule_id": "K_X", "dsl": "k > x / # _"},),
        ),
        ws,
        "r-kx",
    )

    root_map = {cid: st for cid, st in zip(cids, stems, strict=True)}
    proto_sub_map = {cid: (("ts", "o", "z", "u") if idx >= 1 else st) for idx, (cid, st) in enumerate(zip(cids, stems, strict=True))}
    # Seed Proto_A with ONLY C001 so C002..C006 are missing until backfill runs!
    proto_a_partial = {"C001": ("p", "a", "t", "a")}
    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Seed Root, Proto_B, Proto_Sub, and partial Proto_A missing C002..C006.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": _mk_lex("Root", root_map, snap.rev + 1, total_targets=6),
                "Proto_B": _mk_lex("Proto_B", root_map, snap.rev + 1, total_targets=6),
                "Proto_Sub": _mk_lex("Proto_Sub", proto_sub_map, snap.rev + 1, total_targets=6),
                "Proto_A": _mk_lex("Proto_A", proto_a_partial, snap.rev + 1, total_targets=6),
            }
        },
    )

    ctx = FamilySessionContext(ws, thresholds=compute_compaction_thresholds(), run_dir=tmp_path)
    fin_rej = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="Attempt finalization before Proto_A->Proto_Sub rules explain backfilled C002..C006.",
        ),
        ctx,
        "fin-pre-r07-rej",
    )
    # Pre-R07 backfill filled C002..C006 on Proto_A AND R07 immediately caught the mismatch on Proto_A->Proto_Sub!
    assert fin_rej.accepted is False
    assert fin_rej.backfilled_proto_slot_count == 5
    assert fin_rej.backfilled_proto_slots_by_node == {"Proto_A": 5}
    assert any(
        f.check_kind == "forward_cascade_residual_mismatch"
        and f.edge_key == "Proto_A->Proto_Sub"
        and f.severity == "blocking"
        for f in fin_rej.blocking_defects
    )

    # Now fix Proto_Sub/L1/L2 forms to match x > ts / #_ cleanly and finalize -> succeeds & reports counts!
    fixed_sub_map = {
        cid: (("ts", *st[1:]) if idx >= 1 else st)
        for idx, (cid, st) in enumerate(zip(cids, stems, strict=True))
    }
    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Update Proto_Sub so x > ts / #_ derives all backfilled C002..C006 cleanly.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                **snap.node_proto_lexicons,
                "Proto_Sub": _mk_lex("Proto_Sub", fixed_sub_map, snap.rev + 1, total_targets=6),
            }
        },
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install x > ts / #_ on Proto_A->Proto_Sub matching backfilled Proto_A forms.",
            parent_id="Proto_A",
            child_id="Proto_Sub",
            action="append",
            rules=({"rationale": "x > ts / #_.", "rule_id": "X_TS", "dsl": "x > ts / # _"},),
        ),
        ws,
        "r-xts",
    )
    # Also fix L1/L2 surface forms? Wait: Proto_Sub->L1/L2 has residual mismatch if L1/L2 are tsozu;
    # run Attempt #2/#3 or verify standalone R07 on Proto_A->Proto_Sub specifically has 0 defects!
    rep_after = evaluate_real_run_substance_v2(ws)
    assert rep_after.backfilled_proto_slot_count == 5
    assert rep_after.backfilled_proto_slots_by_node == {"Proto_A": 5}
    assert not any(
        f.edge_key == "Proto_A->Proto_Sub" for f in rep_after.findings
    )
    # Also verify a clean end-to-end accepted finalize_reconstruction writes backfilled_proto_slot_count
    # into FinalizeReconstructionResult AND substance_v2_audit.json!
    ws_clean_rows: dict[str, dict[str, tuple[str, ...]]] = {
        "C001": {f"L{i}": ("p", "a", "t", "a") for i in range(1, 6)},
        "C002": {
            "L1": ("x", "a", "l", "a"),
            "L2": ("x", "a", "l", "a"),
            "L3": ("m", "o", "m", "o"),
            "L4": ("k", "a", "l", "a"),
            "L5": ("k", "a", "l", "a"),
        },
        "C003": {
            "L1": ("x", "o", "n", "a"),
            "L2": ("x", "o", "n", "a"),
            "L3": ("b", "u", "b", "u"),
            "L4": ("k", "o", "n", "a"),
            "L5": ("k", "o", "n", "a"),
        },
    }
    cc_clean, ff_clean = _mk_forms(ws_clean_rows, min_concepts=10)
    ws_ok = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix1_clean_fin_report",
            taxa=tuple(TaxonSpec(taxon_id=f"L{i}") for i in range(1, 6)),
            concept_ids=cc_clean,
            forms=ff_clean,
        )
    )
    for cid in ("C002", "C003"):
        edit_cognate_clusters_tool(
            EditCognateClustersArgs(
                rationale=f"Link cognates L1/L2/L4/L5 in {cid}.",
                concept_id=cid,
                action="merge_forms",
                form_ids=(f"F_L1_{cid}_01", f"F_L2_{cid}_01", f"F_L4_{cid}_01", f"F_L5_{cid}_01"),
            ),
            ws_ok,
            f"mok-{cid}",
        )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_A(L1, L2, L3).",
            parent_id="Root",
            children=("L1", "L2", "L3"),
            proposed_node_id="Proto_A",
        ),
        ws_ok,
        "pok-a",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_Sub(L1, L2) under Proto_A.",
            parent_id="Proto_A",
            children=("L1", "L2"),
            proposed_node_id="Proto_Sub",
        ),
        ws_ok,
        "pok-sub",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_B(L4, L5).",
            parent_id="Root",
            children=("L4", "L5"),
            proposed_node_id="Proto_B",
        ),
        ws_ok,
        "pok-b",
    )
    ws_ok.commit_mutation(
        "propose_clade",
        "Mark Proto_Sub human_steered for clean finalization report test.",
        lambda snap, _alloc: {
            "nodes": {
                **snap.nodes,
                "Proto_Sub": snap.nodes["Proto_Sub"].model_copy(update={"origin": "human_steered"}),
            }
        },
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install k > x / #_ on Root->Proto_A.",
            parent_id="Root",
            child_id="Proto_A",
            action="append",
            rules=({"rationale": "k > x initially.", "rule_id": "KX_OK", "dsl": "k > x / # _"},),
        ),
        ws_ok,
        "rok-kx",
    )
    by_tc = {(f.taxon_id, f.concept_id): f.segments for f in ws_ok.wordlist_input.forms}
    root_ok = {cid: by_tc[("L4", cid)] for cid in cc_clean}
    sub_ok = {cid: by_tc[("L1", cid)] for cid in cc_clean}
    a_partial = {cid: by_tc[("L1", cid)] for cid in cc_clean if cid not in ("C002", "C003")}
    ws_ok.commit_mutation(
        "commit_node_proto_lexicon",
        "Seed Root, Proto_B, Proto_Sub, and Proto_A missing C002/C003.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": _mk_lex("Root", root_ok, snap.rev + 1, total_targets=len(cc_clean)),
                "Proto_B": _mk_lex("Proto_B", root_ok, snap.rev + 1, total_targets=len(cc_clean)),
                "Proto_Sub": _mk_lex("Proto_Sub", sub_ok, snap.rev + 1, total_targets=len(cc_clean)),
                "Proto_A": _mk_lex("Proto_A", a_partial, snap.rev + 1, total_targets=len(cc_clean)),
            }
        },
    )
    ok_dir = tmp_path / "clean_fin"
    ctx_ok = FamilySessionContext(ws_ok, thresholds=compute_compaction_thresholds(), run_dir=ok_dir)
    fin_ok = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="Finalize clean workspace verifying pre-R07 backfill count export.",
        ),
        ctx_ok,
        "fin-clean-ok",
    )
    assert fin_ok.accepted is True, fin_ok.summary
    assert fin_ok.backfilled_proto_slot_count == 2
    assert fin_ok.backfilled_proto_slots_by_node == {"Proto_A": 2}
    assert ws_ok.current_snapshot.node_proto_lexicons["Proto_A"].proto_forms_by_concept["C002"] == (
        "x",
        "a",
        "l",
        "a",
    )
    assert ws_ok.current_snapshot.node_proto_lexicons["Proto_A"].backfilled_concepts == (
        "C002",
        "C003",
    )
    audit_loaded = RealRunSubstanceV2Report.model_validate_json(
        (ok_dir / "substance_v2_audit.json").read_text(encoding="utf-8")
    )
    assert audit_loaded.backfilled_proto_slot_count == 2
    assert audit_loaded.backfilled_proto_slots_by_node == {"Proto_A": 2}


# =============================================================================
# FIX 2: Rule-Aware Dollo 1-Child Recovery + Wanderwort Veto
# =============================================================================


def test_fix2_wanderwort_veto_and_suspect_exclusion_vs_conditioned_and_chain_shift() -> None:
    """Wanderwort 'rilir' violating r > l is vetoed even when co-clustered; conditioned & chain shifts survive."""
    rows: dict[str, dict[str, tuple[str, ...]]] = {
        "C001": {
            "L1": ("p", "a", "t", "a"),
            "L2": ("p", "a", "t", "a"),
            "L3": ("p", "a", "t", "a"),
            "L4": ("p", "a", "t", "a"),
        },
        # Unflagged Wanderwort 'rilir' in L1 & outgroups L3/L4 while Proto_A->L1 has r > l / _!
        "C_WANDER": {
            "L1": ("r", "i", "l", "i", "r"),
            "L2": ("b", "o", "m", "a"),
            "L3": ("r", "i", "l", "i", "r"),
            "L4": ("r", "i", "l", "i", "r"),
        },
        # Conditioned exception: Proto_A->L1 has k > ts / _ i; 'kala' has k before a (blocked!), NOT a Wanderwort!
        "C_COND_OK": {
            "L1": ("k", "a", "l", "a"),
            "L2": ("d", "u", "n", "u"),
            "L3": ("k", "a", "l", "a"),
            "L4": ("k", "a", "l", "a"),
        },
        # Chain shift on Proto_A->L1: p > f / #_ then b > p / #_ derives L1='poma' from ext='boma' -> NOT a Wanderwort!
        "C_CHAIN_OK": {
            "L1": ("p", "o", "m", "a"),
            "L2": ("n", "i", "k", "u"),
            "L3": ("b", "o", "m", "a"),
            "L4": ("b", "o", "m", "a"),
        },
        # Suspect borrowing ('status="suspect"') MUST be excluded from Dollo recovery!
        "C_SUSPECT": {
            "L1": ("s", "u", "m", "a"),
            "L2": ("t", "e", "k", "i"),
            "L3": ("s", "u", "m", "a"),
            "L4": ("s", "u", "m", "a"),
        },
    }
    concepts, forms = _mk_forms(rows)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix2_wanderwort",
            taxa=tuple(TaxonSpec(taxon_id=f"L{i}") for i in range(1, 5)),
            concept_ids=concepts,
            forms=forms,
        )
    )
    # Co-cluster L1 + L3 + L4 on C_WANDER, C_COND_OK, C_CHAIN_OK, C_SUSPECT (simulate bootstrap clustering!)
    for cid in ("C_WANDER", "C_COND_OK", "C_CHAIN_OK", "C_SUSPECT"):
        edit_cognate_clusters_tool(
            EditCognateClustersArgs(
                rationale=f"Co-cluster L1, L3, L4 on {cid}.",
                concept_id=cid,
                action="merge_forms",
                form_ids=(f"F_L1_{cid}_01", f"F_L3_{cid}_01", f"F_L4_{cid}_01"),
            ),
            ws,
            f"m-{cid}",
        )
        cg_l2 = next(
            (c for c in ws.current_snapshot.cognate_clusters.values() if f"F_L2_{cid}_01" in c.form_ids),
            None,
        )
        if cg_l2 is not None and len(cg_l2.form_ids) > 1:
            edit_cognate_clusters_tool(
                EditCognateClustersArgs(
                    rationale=f"Keep L2 coinage separate on {cid}.",
                    concept_id=cid,
                    action="eject_false_cognate",
                    form_ids=(f"F_L2_{cid}_01",),
                ),
                ws,
                f"ej-{cid}",
            )

    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_A(L1, L2).",
            parent_id="Root",
            children=("L1", "L2"),
            proposed_node_id="Proto_A",
        ),
        ws,
        "p-a",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_B(L3, L4).",
            parent_id="Root",
            children=("L3", "L4"),
            proposed_node_id="Proto_B",
        ),
        ws,
        "p-b",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install r > l / _, k > ts / _ i, and chain shift p > f / #_, b > p / #_ on Proto_A->L1.",
            parent_id="Proto_A",
            child_id="L1",
            action="append",
            rules=(
                {"rationale": "Unconditioned r > l.", "rule_id": "R_LAT", "dsl": "r > l / _"},
                {"rationale": "Conditioned k > ts before i.", "rule_id": "K_PAL", "dsl": "k > ts / _ i"},
                {"rationale": "Chain step 1: p > f initially.", "rule_id": "P_LEN", "dsl": "p > f / # _"},
                {"rationale": "Chain step 2: b > p initially.", "rule_id": "B_DEV", "dsl": "b > p / # _"},
            ),
        ),
        ws,
        "r-l1",
    )
    mark_borrowing(
        ws,
        rationale="Mark L1:C_SUSPECT as suspect borrowing to verify exclusion from Dollo recovery.",
        form_id="F_L1_C_SUSPECT_01",
        status="suspect",
        donor="L3",
    )

    asm_a = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Proto_A", detail=AssemblyDetail.FULL),
        ws,
        "asm-a",
    )
    protos_a = ws._node_hypotheses[asm_a.hypothesis_id]["proto_forms_by_concept"]

    # 1. Unflagged Wanderwort 'rilir' MUST BE VETOED despite shared cg* cluster!
    assert "C_WANDER" not in protos_a
    # 2. Suspect borrowing MUST BE EXCLUDED!
    assert "C_SUSPECT" not in protos_a
    # 3. Conditioned exception 'kala' (k before a, NOT i) MUST recover cleanly!
    assert protos_a["C_COND_OK"] == ("k", "a", "l", "a")
    # 4. Chain-shift reflex L1='poma' from ext='boma' MUST recover pre-image *boma (NOT vetoed, NOT raw 'poma')!
    assert protos_a["C_CHAIN_OK"] == ("b", "o", "m", "a")

    # 5. Also verify backfill_ancestor_descendant_proto_gaps vetoes Wanderwort 'rilir' when Root has it!
    root_map = {"C001": ("p", "a", "t", "a"), "C_WANDER": ("r", "i", "l", "i", "r")}
    proto_a_map = {"C001": ("p", "a", "t", "a")}
    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Seed Root (with Wanderwort rilir) and Proto_A (missing C_WANDER).",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": _mk_lex("Root", root_map, snap.rev + 1, total_targets=len(concepts)),
                "Proto_A": _mk_lex("Proto_A", proto_a_map, snap.rev + 1, total_targets=len(concepts)),
            }
        },
    )
    bf_lex, _ = backfill_ancestor_descendant_proto_gaps(ws, ws.current_snapshot.node_proto_lexicons)
    assert "C_WANDER" not in bf_lex["Proto_A"].proto_forms_by_concept


def test_fix2_rule_projected_fast_branch_and_bottom_up_preimage_recovery() -> None:
    """Fast-evolving branch (pata > vað, raw NED=0.31, split cluster) recovers both top-down and bottom-up."""
    rows: dict[str, dict[str, tuple[str, ...]]] = {
        "C001": {
            "L1": ("m", "o", "l", "u"),
            "L2": ("m", "o", "l", "u"),
            "L3": ("m", "o", "l", "u"),
            "L4": ("m", "o", "l", "u"),
        },
        # Fast-evolving cognate: Root *pata --(Root->Proto_A: p>v/#_)--> *vata
        # --(Proto_A->L1: t>ð/V_V, a>Ø/_#)--> L1 'vað' (raw NED('pata','vað')=0.306 > 0.12!).
        # L2 coined 'bomi'; L3/L4 retain 'pata'.
        "C_FAST": {
            "L1": ("v", "a", "ð"),
            "L2": ("b", "o", "m", "i"),
            "L3": ("p", "a", "t", "a"),
            "L4": ("p", "a", "t", "a"),
        },
        # Bottom-up 1-rule pre-image without Root: Proto_A->L1 has k > ts / #_; L1='tsalo', L3/L4='kalo'.
        "C_PREIMG": {
            "L1": ("ts", "a", "l", "o"),
            "L2": ("d", "u", "n", "u"),
            "L3": ("k", "a", "l", "o"),
            "L4": ("k", "a", "l", "o"),
        },
        # 1-segment non-exact mismatch ('t' vs 'd') with empty rules -> MUST NOT falsely match!
        "C_ONE_SEG": {
            "L1": ("t",),
            "L2": ("m", "i", "n", "a"),
            "L3": ("d",),
            "L4": ("d",),
        },
    }
    concepts, forms = _mk_forms(rows)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix2_fast_preimage",
            taxa=tuple(TaxonSpec(taxon_id=f"L{i}") for i in range(1, 5)),
            concept_ids=concepts,
            forms=forms,
        )
    )
    # Keep L1 in its OWN bootstrap-like separate cluster on C_FAST, C_PREIMG, and C_ONE_SEG
    # (simulate clustering splitting fast-branch cognates!).
    for cid in ("C_FAST", "C_PREIMG", "C_ONE_SEG"):
        edit_cognate_clusters_tool(
            EditCognateClustersArgs(
                rationale=f"Group L3/L4 together on {cid}.",
                concept_id=cid,
                action="merge_forms",
                form_ids=(f"F_L3_{cid}_01", f"F_L4_{cid}_01"),
            ),
            ws,
            f"m34-{cid}",
        )
        # Ensure L1 is NOT in the L3/L4 cluster (keep origin='bootstrap' by splitting via fresh cluster?
        # Even simpler: check if L1 ended up in L3/L4's cluster, and if so separate it as bootstrap-style).
        for cg_id, cg in list(ws.current_snapshot.cognate_clusters.items()):
            if f"F_L1_{cid}_01" in cg.form_ids and len(cg.form_ids) > 1:
                ws.commit_mutation(
                    "edit_cognate_clusters",
                    f"Simulate split bootstrap cluster separating L1 from L3/L4 on {cid}.",
                    lambda snap, alloc, _cid=cid, _cg_id=cg_id: {
                        "cognate_clusters": {
                            **snap.cognate_clusters,
                            _cg_id: snap.cognate_clusters[_cg_id].model_copy(
                                update={
                                    "form_ids": tuple(
                                        f for f in snap.cognate_clusters[_cg_id].form_ids if f != f"F_L1_{_cid}_01"
                                    )
                                }
                            ),
                            (new_id := alloc.next_cognate_cluster_id()): snap.cognate_clusters[_cg_id].model_copy(
                                update={
                                    "cluster_id": new_id,
                                    "form_ids": (f"F_L1_{_cid}_01",),
                                    "origin": "bootstrap",
                                }
                            ),
                        }
                    },
                )

    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_A(L1, L2).",
            parent_id="Root",
            children=("L1", "L2"),
            proposed_node_id="Proto_A",
        ),
        ws,
        "p-a",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_B(L3, L4).",
            parent_id="Root",
            children=("L3", "L4"),
            proposed_node_id="Proto_B",
        ),
        ws,
        "p-b",
    )

    # Part 1 (Bottom-up, NO Root committed yet): Proto_A->L1 has p>v/#_, t>ð/V_V, a>Ø/_#, k>ts/#_.
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install fast-branch rules on Proto_A->L1.",
            parent_id="Proto_A",
            child_id="L1",
            action="append",
            rules=(
                {"rationale": "p > v initially.", "rule_id": "P_V", "dsl": "p > v / # _"},
                {"rationale": "t > ð intervocalically.", "rule_id": "T_DH", "dsl": "t > ð / V _ V"},
                {"rationale": "Final a apocope.", "rule_id": "A_APOC", "dsl": "a > Ø / _ #"},
                {"rationale": "Initial k > ts.", "rule_id": "K_TS", "dsl": "k > ts / # _"},
            ),
        ),
        ws,
        "r-l1-bu",
    )
    asm_bu = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Proto_A", detail=AssemblyDetail.FULL),
        ws,
        "asm-a-bu",
    )
    protos_bu = ws._node_hypotheses[asm_bu.hypothesis_id]["proto_forms_by_concept"]
    # Both C_FAST and C_PREIMG MUST recover rule-inverted pre-images, NOT mutated surface forms!
    assert protos_bu["C_FAST"] == ("p", "a", "t", "a")
    assert protos_bu["C_PREIMG"] == ("k", "a", "l", "o")
    # 1-segment non-exact 't' vs 'd' MUST NOT match!
    assert "C_ONE_SEG" not in protos_bu

    # Part 2 (Top-down with committed Root): split p>v onto Root->Proto_A and t>ð, a>Ø onto Proto_A->L1!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Move p > v / #_ onto Root->Proto_A.",
            parent_id="Root",
            child_id="Proto_A",
            action="append",
            rules=({"rationale": "Clade p > v initially.", "rule_id": "CL_PV", "dsl": "p > v / # _"},),
        ),
        ws,
        "r-root-a",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Keep only t > ð / V_V and a > Ø / _# on Proto_A->L1.",
            parent_id="Proto_A",
            child_id="L1",
            action="batch_set",
            rules=(
                {"rationale": "t > ð intervocalically.", "rule_id": "T_DH2", "dsl": "t > ð / V _ V"},
                {"rationale": "Final a apocope.", "rule_id": "A_APOC2", "dsl": "a > Ø / _ #"},
            ),
        ),
        ws,
        "r-l1-td",
    )
    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Commit Root with *pata for C_FAST.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": _mk_lex(
                    "Root",
                    {"C001": ("m", "o", "l", "u"), "C_FAST": ("p", "a", "t", "a")},
                    snap.rev + 1,
                    total_targets=len(concepts),
                )
            }
        },
    )
    asm_td = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Proto_A", detail=AssemblyDetail.FULL),
        ws,
        "asm-a-td",
    )
    protos_td = ws._node_hypotheses[asm_td.hypothesis_id]["proto_forms_by_concept"]
    # proj_X = cascade(Root->Proto_A, *pata) = *vata, proj_child = *vað == L1 -> recovers *vata!
    assert protos_td["C_FAST"] == ("v", "a", "t", "a")


# =============================================================================
# FIX 3: Multi-outlier sub-cluster guard, conservatism-ranked witness & French /o/
# =============================================================================


def test_fix3_multi_outlier_polytomy_excludes_two_non_cognates() -> None:
    """5-child polytomy with 3 cognates + 2 un-ejected outliers excludes BOTH outliers & rescues *ʔituka."""
    rows: dict[str, dict[str, tuple[str, ...]]] = {
        "C001": {
            "L1": ("p", "a", "ð", "a"),
            "L2": ("p", "a", "t", "a"),
            "L3": ("p", "a", "t", "a"),
            "L4": ("p", "a", "t", "a"),
            "L5": ("p", "a", "t", "a"),
        },
        "C002": {
            "L1": ("m", "a", "gʰ", "a"),
            "L2": ("m", "a", "k", "a"),
            "L3": ("m", "a", "k", "a"),
            "L4": ("m", "a", "k", "a"),
            "L5": ("m", "a", "k", "a"),
        },
        # 5-child concept with 3 cognates (L1, L2, L3) and TWO un-ejected non-cognates (L4=bolu, L5=ugin)!
        "C_MULTI": {
            "L1": ("ʔ", "i", "ð", "u", "gʰ", "a"),
            "L2": ("ʔ", "i", "t", "u", "k", "a"),
            "L3": ("ʔ", "i", "t", "u", "k", "a"),
            "L4": ("b", "o", "l", "u"),
            "L5": ("u", "g", "i", "n"),
        },
    }
    concepts, forms = _mk_forms(rows)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix3_multi_outlier",
            taxa=tuple(TaxonSpec(taxon_id=f"L{i}") for i in range(1, 6)),
            concept_ids=concepts,
            forms=forms,
        )
    )
    edit_cognate_clusters_tool(
        EditCognateClustersArgs(
            rationale="Merge all 5 witnesses into one cluster on C_MULTI to simulate 2 un-ejected outliers.",
            concept_id="C_MULTI",
            action="merge_forms",
            form_ids=tuple(f"F_L{i}_C_MULTI_01" for i in range(1, 6)),
        ),
        ws,
        "merge-multi",
    )
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_policy="drop",
            shared_claims=(
                _claim_for_reflexes(ws, "Root", ("ð", "t", "t", "t", "t"), "t"),
                _claim_for_reflexes(ws, "Root", ("gʰ", "k", "k", "k", "k"), "k"),
            ),
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-multi",
    )
    protos = ws._node_hypotheses[asm.hypothesis_id]["proto_forms_by_concept"]
    assert protos["C_MULTI"] == ("ʔ", "i", "t", "u", "k", "a")
    assert any(
        "outlier_truncation_guard" in adv
        and "C_MULTI" in adv
        and "'L4'" in adv
        and "'L5'" in adv
        for adv in asm.advisories
    ), f"Expected both L4 and L5 in outlier advisory, got: {asm.advisories}"

    # Also test a 4-child polytomy with 2 cognates (L1, L2) + 2 non-cognates (L3=ugin, L4=bolu)!
    rows4: dict[str, dict[str, tuple[str, ...]]] = {
        "C001": {f"L{i}": ("p", "a", "t", "a") for i in range(1, 5)},
        "C_QUAD": {
            "L1": ("l", "a", "h", "u", "j", "i"),
            "L2": ("l", "a", "h", "u", "j", "e"),
            "L3": ("u", "g", "i", "n"),
            "L4": ("b", "o", "l", "u"),
        },
    }
    concepts4, forms4 = _mk_forms(rows4)
    ws4 = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix3_quad_2of4",
            taxa=tuple(TaxonSpec(taxon_id=f"L{i}") for i in range(1, 5)),
            concept_ids=concepts4,
            forms=forms4,
        )
    )
    edit_cognate_clusters_tool(
        EditCognateClustersArgs(
            rationale="Merge all 4 witnesses on C_QUAD to simulate 2 outliers on a 4-child polytomy.",
            concept_id="C_QUAD",
            action="merge_forms",
            form_ids=tuple(f"F_L{i}_C_QUAD_01" for i in range(1, 5)),
        ),
        ws4,
        "merge-quad",
    )
    asm4 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_policy="drop",
            detail=AssemblyDetail.FULL,
        ),
        ws4,
        "asm-quad",
    )
    protos4 = ws4._node_hypotheses[asm4.hypothesis_id]["proto_forms_by_concept"]
    # Under residue_policy='drop' with no claim for i/e, 5 unanimous segments survive (length 5 vs stub <= 1)!
    assert protos4["C_QUAD"] == ("l", "a", "h", "u", "j")
    assert any(
        "outlier_truncation_guard" in adv
        and "C_QUAD" in adv
        and "'L3'" in adv
        and "'L4'" in adv
        for adv in asm4.advisories
    ), f"Expected both L3 and L4 excluded on 4-child polytomy, got: {asm4.advisories}"

    asm4_ret = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_policy="retain_from_witness",
            residue_witness_child_id="L3",
            detail=AssemblyDetail.FULL,
        ),
        ws4,
        "asm-quad-ret",
    )
    protos4_ret = ws4._node_hypotheses[asm4_ret.hypothesis_id]["proto_forms_by_concept"]
    assert protos4_ret["C_QUAD"] in {
        ("l", "a", "h", "u", "j", "i"),
        ("l", "a", "h", "u", "j", "e"),
    }
    assert any(
        "outlier_truncation_guard" in adv
        and "C_QUAD" in adv
        and "'L3'" in adv
        and "'L4'" in adv
        for adv in asm4_ret.advisories
    )


def test_fix3_conservatism_ranked_fallback_witness_beats_index_zero() -> None:
    """When outlier witness is dropped, surviving fallback ranks by conservatism score (NOT index 0!)."""
    # L1_ERO (index 0!) drops final codas across the lexicon (coda_erosion);
    # L2_CONS (index 1) preserves all codas; L3_OUT (index 2) is passed as residue_witness_child_id
    # AND is a non-cognate outlier on C_TARGET -> surviving subset (L1_ERO, L2_CONS) MUST pick L2_CONS!
    stems_with_codas = (
        ("p", "a", "t", "a", "k"),
        ("m", "o", "l", "u", "t"),
        ("s", "e", "r", "i", "p"),
        ("k", "a", "n", "a", "t"),
        ("d", "u", "m", "u", "k"),
        ("n", "i", "l", "i", "p"),
        ("b", "a", "r", "a", "k"),
        ("t", "o", "s", "i", "t"),
        ("w", "e", "n", "u", "p"),
    )
    rows: dict[str, dict[str, tuple[str, ...]]] = {}
    for idx, st in enumerate(stems_with_codas, start=1):
        cid = f"C{idx:03d}"
        rows[cid] = {
            "L1_ERO": st[:-1],  # Erodes every final coda -> open CV syllables!
            "L2_CONS": st,
            "L3_OUT": st,
        }
    rows["C_TARGET"] = {
        "L1_ERO": ("l", "a", "h", "u", "j", "i"),       # Eroded final coda -k
        "L2_CONS": ("l", "a", "h", "u", "j", "i", "k"),
        "L3_OUT": ("b", "o", "m", "i"),                 # Un-ejected non-cognate outlier!
    }
    concepts, forms = _mk_forms(rows, min_concepts=10)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix3_cons_rank",
            taxa=(
                TaxonSpec(taxon_id="L1_ERO"),
                TaxonSpec(taxon_id="L2_CONS"),
                TaxonSpec(taxon_id="L3_OUT"),
            ),
            concept_ids=concepts,
            forms=forms,
        )
    )
    edit_cognate_clusters_tool(
        EditCognateClustersArgs(
            rationale="Merge all 3 witnesses on C_TARGET so L3_OUT triggers outlier guard.",
            concept_id="C_TARGET",
            action="merge_forms",
            form_ids=("F_L1_ERO_C_TARGET_01", "F_L2_CONS_C_TARGET_01", "F_L3_OUT_C_TARGET_01"),
        ),
        ws,
        "merge-ct",
    )
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_policy="retain_from_witness",
            residue_witness_child_id="L3_OUT",
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-cons",
    )
    protos = ws._node_hypotheses[asm.hypothesis_id]["proto_forms_by_concept"]
    # L2_CONS (index 1) has strictly higher conservatism than L1_ERO (index 0) -> retains final -k!
    assert protos["C_TARGET"] == ("l", "a", "h", "u", "j", "i", "k")
    assert any(
        "outlier_truncation_guard" in adv and "C_TARGET" in adv and "'L3_OUT'" in adv
        for adv in asm.advisories
    )


def test_fix3_short_rule_explained_cognate_french_o_not_excluded() -> None:
    """Short eroded cognate (French /o/ < *akwa) explained by Root->French rules is NEVER excluded."""
    rows: dict[str, dict[str, tuple[str, ...]]] = {
        "C001": {
            "Italian": ("p", "a", "t", "a"),
            "Spanish": ("p", "a", "t", "a"),
            "French": ("p", "a", "t", "a"),
        },
        "C_WATER": {
            "Italian": ("a", "k", "w", "a"),
            "Spanish": ("a", "g", "w", "a"),
            "French": ("o",),
        },
    }
    concepts, forms = _mk_forms(rows)
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix3_french_o",
            taxa=(
                TaxonSpec(taxon_id="Italian"),
                TaxonSpec(taxon_id="Spanish"),
                TaxonSpec(taxon_id="French"),
            ),
            concept_ids=concepts,
            forms=forms,
        )
    )
    edit_cognate_clusters_tool(
        EditCognateClustersArgs(
            rationale="Unify Italian/Spanish/French cognates for C_WATER.",
            concept_id="C_WATER",
            action="merge_forms",
            form_ids=("F_Italian_C_WATER_01", "F_Spanish_C_WATER_01", "F_French_C_WATER_01"),
        ),
        ws,
        "merge-water",
    )
    # Install active branch rules on Root->French deriving ('o',) from ('a','k','w','a')!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install French erosion rules akwa > o on Root->French.",
            parent_id="Root",
            child_id="French",
            action="append",
            rules=(
                {"rationale": "Intervocalic k deletion.", "rule_id": "K_DEL", "dsl": "k > Ø / a _ w"},
                {"rationale": "Labial glide deletion.", "rule_id": "W_DEL", "dsl": "w > Ø / a _ a"},
                {"rationale": "Hiatus coalescence a a > o.", "rule_id": "AA_O", "dsl": "a a > o / _"},
            ),
        ),
        ws,
        "r-fr",
    )
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_policy="drop",
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-fr",
    )
    # French MUST NOT be excluded as a divergent outlier because Root->French rules explain /o/ < *akwa!
    assert not any(
        "outlier_truncation_guard" in adv and "C_WATER" in adv and "'French'" in adv
        for adv in asm.advisories
    ), f"French /o/ was falsely excluded as outlier: {asm.advisories}"

    # 4-child polytomy (Italian, Spanish, French + non-cognate Outlier 'bumi'):
    # MUST exclude ONLY 'Outlier' while keeping rule-explained 'French'!
    rows4: dict[str, dict[str, tuple[str, ...]]] = {
        "C001": {
            "Italian": ("p", "a", "t", "a"),
            "Spanish": ("p", "a", "t", "a"),
            "French": ("p", "a", "t", "a"),
            "Outlier": ("p", "a", "t", "a"),
        },
        "C_WATER": {
            "Italian": ("a", "k", "w", "a"),
            "Spanish": ("a", "g", "w", "a"),
            "French": ("o",),
            "Outlier": ("tʃ", "o", "n", "i", "m", "u"),
        },
    }
    concepts4, forms4 = _mk_forms(rows4)
    ws4 = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix3_french_o_plus_outlier",
            taxa=(
                TaxonSpec(taxon_id="Italian"),
                TaxonSpec(taxon_id="Spanish"),
                TaxonSpec(taxon_id="French"),
                TaxonSpec(taxon_id="Outlier"),
            ),
            concept_ids=concepts4,
            forms=forms4,
        )
    )
    edit_cognate_clusters_tool(
        EditCognateClustersArgs(
            rationale="Merge all 4 witnesses on C_WATER including non-cognate Outlier.",
            concept_id="C_WATER",
            action="merge_forms",
            form_ids=(
                "F_Italian_C_WATER_01",
                "F_Spanish_C_WATER_01",
                "F_French_C_WATER_01",
                "F_Outlier_C_WATER_01",
            ),
        ),
        ws4,
        "merge-w4",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install French erosion rules akwa > o on Root->French.",
            parent_id="Root",
            child_id="French",
            action="append",
            rules=(
                {"rationale": "Intervocalic k deletion.", "rule_id": "K_DEL", "dsl": "k > Ø / a _ w"},
                {"rationale": "Labial glide deletion.", "rule_id": "W_DEL", "dsl": "w > Ø / a _ a"},
                {"rationale": "Hiatus coalescence a a > o.", "rule_id": "AA_O", "dsl": "a a > o / _"},
            ),
        ),
        ws4,
        "r-fr4",
    )
    asm4 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_policy="drop",
            residue_witness_child_id="Italian",
            detail=AssemblyDetail.FULL,
        ),
        ws4,
        "asm-fr4",
    )
    assert any(
        "outlier_truncation_guard" in adv and "C_WATER" in adv and "'Outlier'" in adv and "'French'" not in adv
        for adv in asm4.advisories
    ), f"Expected ONLY Outlier excluded (keeping French), got: {asm4.advisories}"


# =============================================================================
# FIX 4: Check 5d non-phonological synapomorphies & 2D R07 branch residual gate
# =============================================================================


def _build_nested_subclade_workspace(
    *,
    exclusive_lex_count: int = 0,
    external_missing_for_lex: bool = False,
) -> FamilyWorkspace:
    """Build Root -> (Proto_A(Proto_Sub(L1, L2), L3), Proto_B(L4, L5)) with 0 trunk rules on Proto_Sub."""
    base_stems = (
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
    innov_stems = (
        ("z", "i", "k", "o"),
        ("v", "u", "g", "a"),
        ("h", "e", "b", "u"),
        ("ʃ", "o", "d", "i"),
    )
    rows: dict[str, dict[str, tuple[str, ...]]] = {}
    for idx, st in enumerate(base_stems, start=1):
        cid = f"C{idx:03d}"
        if idx <= exclusive_lex_count:
            inn = innov_stems[idx - 1]
            cell: dict[str, tuple[str, ...]] = {"L1": inn, "L2": inn}
            if not external_missing_for_lex:
                cell["L3"] = st
                cell["L4"] = st
                cell["L5"] = st
            rows[cid] = cell
        else:
            # Proto_B has p > f / #_ so Root->Proto_B is innovative
            b_st = ("f", *st[1:]) if st[0] == "p" else st
            rows[cid] = {"L1": st, "L2": st, "L3": st, "L4": b_st, "L5": b_st}

    concepts = tuple(sorted(rows.keys()))
    forms: list[InputForm] = []
    for cid in concepts:
        for tid in sorted(rows[cid].keys()):
            forms.append(
                InputForm(
                    form_id=f"F_{tid}_{cid}_01",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=rows[cid][tid],
                )
            )
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id=f"fix4_syn_{exclusive_lex_count}_{external_missing_for_lex}",
            taxa=tuple(TaxonSpec(taxon_id=f"L{i}") for i in range(1, 6)),
            concept_ids=concepts,
            forms=tuple(forms),
        )
    )
    # Ensure exclusive lexical clusters contain strictly L1+L2!
    for idx in range(1, exclusive_lex_count + 1):
        cid = f"C{idx:03d}"
        edit_cognate_clusters_tool(
            EditCognateClustersArgs(
                rationale=f"Group Proto_Sub exclusive lexical innovation in {cid}.",
                concept_id=cid,
                action="merge_forms",
                form_ids=(f"F_L1_{cid}_01", f"F_L2_{cid}_01"),
            ),
            ws,
            f"m-inn-{cid}",
        )
        if not external_missing_for_lex:
            edit_cognate_clusters_tool(
                EditCognateClustersArgs(
                    rationale=f"Keep external ancestral forms separate in {cid}.",
                    concept_id=cid,
                    action="merge_forms",
                    form_ids=(f"F_L3_{cid}_01", f"F_L4_{cid}_01", f"F_L5_{cid}_01"),
                ),
                ws,
                f"m-ext-{cid}",
            )

    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_A(L1, L2, L3).",
            parent_id="Root",
            children=("L1", "L2", "L3"),
            proposed_node_id="Proto_A",
        ),
        ws,
        "p-a",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose nested Proto_Sub(L1, L2) under Proto_A with 0 phonological rules.",
            parent_id="Proto_A",
            children=("L1", "L2"),
            proposed_node_id="Proto_Sub",
        ),
        ws,
        "p-sub",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_B(L4, L5) sharing p > f / #_.",
            parent_id="Root",
            children=("L4", "L5"),
            proposed_node_id="Proto_B",
            defining_rules=(
                {"rationale": "Initial p > f.", "rule_id": "P_F", "dsl": "p > f / # _"},
            ),
        ),
        ws,
        "p-b",
    )
    # Seed clean proto-lexicons on all internal nodes
    root_p = {cid: rows[cid].get("L3", rows[cid]["L1"]) for cid in concepts}
    sub_p = {cid: rows[cid]["L1"] for cid in concepts}
    b_p = {cid: rows[cid]["L4"] for cid in concepts if "L4" in rows[cid]}
    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Seed internal proto-lexicons for Check 5d synapomorphy testing.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": _mk_lex("Root", root_p, snap.rev + 1, total_targets=len(concepts), status="verified"),
                "Proto_A": _mk_lex("Proto_A", root_p, snap.rev + 1, total_targets=len(concepts), status="verified"),
                "Proto_Sub": _mk_lex("Proto_Sub", sub_p, snap.rev + 1, total_targets=len(concepts), status="verified"),
                "Proto_B": _mk_lex("Proto_B", b_p, snap.rev + 1, total_targets=len(concepts), status="verified"),
            }
        },
    )
    return ws


def test_fix4_check5d_non_phonological_synapomorphies_downgrade_to_advisory() -> None:
    """Check 5d downgrades 0-rule nested subclades carrying >=1 morph/shift or >=3 exclusive lexical innovations."""
    # 1. Only 2 exclusive lexical innovations (< 3) -> MUST STAY BLOCKING!
    ws_2 = _build_nested_subclade_workspace(exclusive_lex_count=2)
    rep_2 = evaluate_real_run_substance_v2(ws_2)
    f_2 = [f for f in rep_2.findings if f.subject_id == "zero_innovation_subclade:Proto_Sub"]
    assert len(f_2) == 1
    assert f_2[0].severity == "blocking"
    assert f_2[0].evidence["exclusive_lexical_innovations"] == 2

    # 2. 3 exclusive lexical innovations with external taxa attesting DIFFERENT words -> ADVISORY!
    ws_3 = _build_nested_subclade_workspace(exclusive_lex_count=3)
    rep_3 = evaluate_real_run_substance_v2(ws_3)
    f_3 = [f for f in rep_3.findings if f.subject_id == "zero_innovation_subclade:Proto_Sub"]
    assert len(f_3) == 1
    assert f_3[0].severity == "advisory"
    assert f_3[0].evidence["exclusive_lexical_innovations"] == 3
    assert f_3[0].evidence["downgraded_by_non_phonological_synapomorphies"] is True

    # 3. 3 clusters where external taxa have MISSING data (NOT replacement!) -> MUST STAY BLOCKING!
    ws_miss = _build_nested_subclade_workspace(exclusive_lex_count=3, external_missing_for_lex=True)
    rep_miss = evaluate_real_run_substance_v2(ws_miss)
    f_miss = [f for f in rep_miss.findings if f.subject_id == "zero_innovation_subclade:Proto_Sub"]
    assert len(f_miss) == 1
    assert f_miss[0].severity == "blocking"
    assert f_miss[0].evidence["exclusive_lexical_innovations"] == 0

    # 4. 1 shared morphological innovation (prefix ma- on L1 and L2, 0 outside) -> ADVISORY!
    base_rows = {
        f"C{i:03d}": {
            "L1": ("m", "a", *st),
            "L2": ("m", "a", *st),
            "L3": st,
            "L4": ("f", *st[1:]) if st[0] == "p" else st,
            "L5": ("f", *st[1:]) if st[0] == "p" else st,
        }
        for i, st in enumerate(
            (
                ("p", "a", "t", "a"),
                ("k", "a", "n", "a"),
                ("m", "o", "l", "u"),
                ("s", "e", "r", "i"),
                ("t", "u", "p", "a"),
            ),
            start=1,
        )
    }
    concepts_m, forms_m = _mk_forms(base_rows, min_concepts=10)
    ws_m = FamilyWorkspace(
        WordlistInput(
            dataset_id="fix4_morph_syn",
            taxa=tuple(TaxonSpec(taxon_id=f"L{i}") for i in range(1, 6)),
            concept_ids=concepts_m,
            forms=forms_m,
        )
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_A(L1, L2, L3).",
            parent_id="Root",
            children=("L1", "L2", "L3"),
            proposed_node_id="Proto_A",
        ),
        ws_m,
        "pm-a",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_Sub(L1, L2) sharing prefix ma-.",
            parent_id="Proto_A",
            children=("L1", "L2"),
            proposed_node_id="Proto_Sub",
        ),
        ws_m,
        "pm-sub",
    )
    propose_clade_tool(
        ProposeCladeArgs(
            rationale="Propose Proto_B(L4, L5) sharing p > f.",
            parent_id="Root",
            children=("L4", "L5"),
            proposed_node_id="Proto_B",
            defining_rules=({"rationale": "Initial p > f lenition.", "rule_id": "PF", "dsl": "p > f / # _"},),
        ),
        ws_m,
        "pm-b",
    )
    for lid in ("L1", "L2"):
        apply_morpheme_pattern_tool(
            ApplyMorphemePatternArgs(
                rationale=f"Register shared nominal prefix ma- in {lid}.",
                language_id=lid,
                pattern_kind="prefix",
                affix_segments=("m", "a"),
                dry_run=False,
            ),
            ws_m,
            f"mp-{lid}",
        )
    root_pm = {
        cid: (base_rows[cid]["L3"] if cid in base_rows else next(f.segments for f in forms_m if f.concept_id == cid and f.taxon_id == "L3"))
        for cid in concepts_m
    }
    b_pm = {
        cid: (base_rows[cid]["L4"] if cid in base_rows else next(f.segments for f in forms_m if f.concept_id == cid and f.taxon_id == "L4"))
        for cid in concepts_m
    }
    ws_m.commit_mutation(
        "commit_node_proto_lexicon",
        "Seed proto-lexicons for morphological synapomorphy Check 5d test.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                "Root": _mk_lex("Root", root_pm, snap.rev + 1, total_targets=len(concepts_m), status="verified"),
                "Proto_A": _mk_lex("Proto_A", root_pm, snap.rev + 1, total_targets=len(concepts_m), status="verified"),
                "Proto_Sub": _mk_lex("Proto_Sub", root_pm, snap.rev + 1, total_targets=len(concepts_m), status="verified"),
                "Proto_B": _mk_lex("Proto_B", b_pm, snap.rev + 1, total_targets=len(concepts_m), status="verified"),
            }
        },
    )
    rep_m = evaluate_real_run_substance_v2(ws_m)
    f_m = [f for f in rep_m.findings if f.subject_id == "zero_innovation_subclade:Proto_Sub"]
    assert len(f_m) == 1
    assert f_m[0].severity == "advisory"
    assert f_m[0].evidence["morph_innovations"] == 1

    # 5. 1 shared semantic-shift synapomorphy (L1+L2 shifted C001 -> C002, 0 outside) -> ADVISORY!
    ws_sh = _build_nested_subclade_workspace(exclusive_lex_count=0)
    link_semantic_shift(
        ws_sh,
        rationale="Link shared semantic shift C001 -> C002 exclusive to Proto_Sub(L1, L2).",
        source_concept_id="C001",
        target_concept_id="C002",
        linked_form_ids=("F_L3_C001_01", "F_L4_C001_01", "F_L1_C002_01", "F_L2_C002_01"),
        root_concept_candidates=("C001", "C002"),
        preferred_root_concept_id="C001",
    )
    rep_sh = evaluate_real_run_substance_v2(ws_sh)
    f_sh = [f for f in rep_sh.findings if f.subject_id == "zero_innovation_subclade:Proto_Sub"]
    assert len(f_sh) == 1
    assert f_sh[0].severity == "advisory"
    assert f_sh[0].evidence["shift_innovations"] == 1


def test_fix4_2d_noise_resilient_r07_branch_residual_gate() -> None:
    """Verify 2D (exact_match_rate x mean_feature_ned) R07 branch residual gate."""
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

    def _build_branch_ws(
        *,
        matching_count: int,
        high_error: bool,
    ) -> FamilyWorkspace:
        forms: list[InputForm] = []
        root_protos: dict[str, tuple[str, ...]] = {}
        for idx, (cid, st) in enumerate(zip(concepts, stems, strict=True)):
            root_protos[cid] = st
            if idx < matching_count:
                a_segs = st
            elif high_error:
                # Garbage derivation -> high BIPA feature NED (> 0.10 branch mean)
                a_segs = ("q", "o", "z", "u")
            else:
                # Minor 1-feature sporadic vowel/voicing transcription slip (low feature NED <= 0.10)
                last_v = "e" if st[-1] == "a" else "o"
                a_segs = (*st[:-1], last_v)
            forms.append(InputForm(form_id=f"A:{cid}:1", taxon_id="A", concept_id=cid, segments=a_segs))
            forms.append(InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=st))
            forms.append(InputForm(form_id=f"C:{cid}:1", taxon_id="C", concept_id=cid, segments=st))
        ws = FamilyWorkspace(
            WordlistInput(
                dataset_id=f"fix4_2d_{matching_count}_{high_error}",
                taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B"), TaxonSpec(taxon_id="C")),
                concept_ids=concepts,
                forms=tuple(forms),
            )
        )
        ws.commit_mutation(
            "commit_node_proto_lexicon",
            "Commit Root proto-lexicon for 2D R07 branch residual gate test.",
            lambda snap, _alloc: {
                "node_proto_lexicons": {
                    "Root": _mk_lex("Root", root_protos, snap.rev + 1, total_targets=10, status="verified")
                }
            },
        )
        return ws

    # Case 1: exact_match_rate = 0.20 < 0.30 -> ALWAYS blocking, even when mean_feature_ned <= 0.10!
    ws_hard = _build_branch_ws(matching_count=2, high_error=False)
    rep_hard = evaluate_real_run_substance_v2(ws_hard)
    assert rep_hard.passed is False
    assert rep_hard.blocking_count == 1
    assert rep_hard.findings[0].edge_key == "Root->A"
    assert rep_hard.findings[0].severity == "blocking"
    assert rep_hard.findings[0].evidence["exact_match_rate"] == 0.2
    assert rep_hard.findings[0].evidence["mean_feature_ned"] <= 0.10

    # Case 2: 0.30 <= exact_match_rate = 0.40 < 0.50 with LOW mean_feature_ned <= 0.10 -> ADVISORY!
    ws_noise = _build_branch_ws(matching_count=4, high_error=False)
    rep_noise = evaluate_real_run_substance_v2(ws_noise)
    assert rep_noise.passed is True
    assert rep_noise.blocking_count == 0
    assert rep_noise.advisory_count == 1
    assert rep_noise.findings[0].edge_key == "Root->A"
    assert rep_noise.findings[0].severity == "advisory"
    assert rep_noise.findings[0].evidence["exact_match_rate"] == 0.4
    assert rep_noise.findings[0].evidence["mean_feature_ned"] <= 0.10
    assert rep_noise.findings[0].evidence["downgraded_by_low_feature_ned"] is True

    # Case 3: 0.30 <= exact_match_rate = 0.40 < 0.50 with HIGH mean_feature_ned > 0.10 -> BLOCKING!
    ws_bad = _build_branch_ws(matching_count=4, high_error=True)
    rep_bad = evaluate_real_run_substance_v2(ws_bad)
    assert rep_bad.passed is False
    assert rep_bad.blocking_count == 1
    assert rep_bad.findings[0].edge_key == "Root->A"
    assert rep_bad.findings[0].severity == "blocking"
    assert rep_bad.findings[0].evidence["exact_match_rate"] == 0.4
    assert rep_bad.findings[0].evidence["mean_feature_ned"] > 0.10
