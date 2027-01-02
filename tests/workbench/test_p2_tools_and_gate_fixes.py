"""Targeted regression tests for Phase 2 Round 1 tools, checkpoint, and critic fixes.

Covers:
- B12 (`checkpoint.py`, `family_orchestrator.py`, `workspace_tools.py`):
  `first_finalize_rev` / `last_finalize_rev` persistence + filtering pre-existing rules
  bled by upstream edits out of `e2e_bled` Attempt #2/#3+ blocking, while keeping the
  anti-gaming parent-recommit guard intact.
- B2 (`node_assembly_tools.py`):
  Branch 1 of `_collect_outgroup_corroborated_single_child_concepts` adopts `proj_node`
  only on `exact_child or proj_match` (letting `cluster_match` alone fall through to
  Branch 2), and `test_proto_assembly` surfaces `rebound_drift_concept_ids`.
- B14 (`node_assembly_tools.py`):
  `ancestor_innovation_cue` gated on `n_att >= 2` in both `survey_node_dossier` and
  `workspace_polarize`, with neutral single-attester fallback.
- B7 (`chronology_tools.py`):
  `WorkspaceCascadeRulePreviewSpec`, `WorkspaceTestSoundLawArgs`, and
  `WorkspaceTestRuleCascadeArgs` silently strip optional `rationale`/`notes` via
  `model_validator(mode="before")` without exposing them in JSON schema.
- B16 (`chronology_tools.py`):
  `edit_branch_rules` computes `exact_match_delta` over the fixed intersection of
  concepts evaluated before and after, emitting `before_evaluated_concept_count`,
  `after_evaluated_concept_count`, and `readmitted_concept_ids`; `test_sound_law` and
  `test_rule_cascade` emit `evaluated_concept_count` and `evaluation_scope_note`.
- #16 minor (`substance_critic.py`):
  `unconditioned_prosodic_merger` selects `proto-tone` / `proto-vowel` / `proto-segment`
  from `pa_seg`, preserving literal `"KEEP single proto-tone"` for actual tone tokens.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from cognate_reconstruction.agent.compaction import compute_compaction_thresholds
from cognate_reconstruction.agent.family_orchestrator import (
    FamilySessionContext,
    FamilySessionOrchestrator,
)
from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    WorkspaceCascadeRulePreviewSpec,
    WorkspaceTestRuleCascadeArgs,
    WorkspaceTestSoundLawArgs,
    edit_branch_rules,
    workspace_test_rule_cascade,
    workspace_test_sound_law,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    AssemblyDetail,
    CommitNodeProtoLexiconArgs,
    SurveyNodeDossierArgs,
    WorkspacePolarizeArgs,
    WorkspaceSharedClaimSpec,
    WorkspaceTestProtoAssemblyArgs,
    commit_node_proto_lexicon,
    survey_node_dossier,
    workspace_polarize,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.agent.tools.topology_tools import OrderedSoundRuleSpec
from cognate_reconstruction.agent.tools.workspace_tools import (
    FinalizeReconstructionArgs,
    default_workspace_tool_registry,
    finalize_reconstruction,
)
from cognate_reconstruction.agent.schemas import LLMToolCall
from cognate_reconstruction.evaluation.substance_critic import (
    evaluate_real_run_substance_v2,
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
)
from cognate_reconstruction.traversal.checkpoint import (
    CheckpointStore,
    WorkspaceSessionCheckpoint,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace

REPO_ROOT = Path(__file__).resolve().parents[2]
ZHANG_CKPT = (
    REPO_ROOT
    / "runs"
    / "phase2_bughunt"
    / "p2r1_zhangrgyalrong_20270101_234251_91eb6e"
    / "checkpoint.json"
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

    concept_ids = tuple(sorted(padded))
    forms: list[InputForm] = []
    for cid in concept_ids:
        for tid in taxa:
            if tid in padded[cid]:
                forms.append(
                    InputForm(
                        form_id=f"F_{tid}_{cid}_01",
                        taxon_id=tid,
                        concept_id=cid,
                        segments=padded[cid][tid],
                    )
                )
    priors = (
        PartialStructuredPriors(initial_tree_newick=newick)
        if newick is not None
        else None
    )
    wl = WordlistInput(
        dataset_id=dataset_id,
        taxa=tuple(TaxonSpec(taxon_id=t, origin="attested") for t in taxa),
        concept_ids=concept_ids,
        forms=tuple(forms),
        partial_priors=priors,
    )
    return FamilyWorkspace(wl)


def _install_clusters(
    ws: FamilyWorkspace,
    concept_ids: tuple[str, ...],
    taxa: tuple[str, ...],
) -> None:
    def _delta(snap, alloc):
        next_cgs = dict(snap.cognate_clusters)
        for cid in concept_ids:
            cg_id = alloc.next_cognate_cluster_id()
            fids = tuple(
                f"F_{tid}_{cid}_01"
                for tid in taxa
                if f"F_{tid}_{cid}_01" in ws.forms_by_id
            )
            if fids:
                next_cgs[cg_id] = CognateClusterState(
                    cluster_id=cg_id,
                    concept_id=cid,
                    form_ids=fids,
                    origin="bootstrap",
                    rationale=f"Test cluster for {cid}.",
                )
        return {"cognate_clusters": next_cgs}

    ws.commit_mutation("install_clusters", "Install test cognate clusters.", _delta)


def _commit_protos(
    ws: FamilyWorkspace,
    protos_by_node: dict[str, dict[str, tuple[str, ...]]],
) -> object:
    total_targets = len(ws.wordlist_input.concept_ids)

    def _delta(snap, _alloc):
        next_lex = dict(snap.node_proto_lexicons)
        for nid, pmap in protos_by_node.items():
            next_lex[nid] = NodeProtoLexiconState(
                node_id=nid,
                committed_at_rev=snap.rev + 1,
                proto_forms_by_concept=dict(pmap),
                reconstructed_concept_count=len(pmap),
                total_target_concepts=total_targets,
                unaccounted_column_rate=0.0,
                status="draft",
            )
        return {"node_proto_lexicons": next_lex}

    return ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Commit test proto-lexicons.",
        _delta,
    )


# =============================================================================
# B12: Pre-existing rules bled by upstream edits + finalize_rev persistence
# =============================================================================


def _build_b12_upstream_bleed_ws(*, initial_matching_a: int) -> FamilyWorkspace:
    """Build ((A,B)Sub,C)Root with pre-existing Sub->A rule R_OLD before upstream bleed."""
    stems = [
        ("k", "a", "t", "a"),  # C01: matches
        ("t", "a", "n", "a"),  # C02: matches
        ("l", "u", "n", "a"),  # C03: matches
        ("p", "a", "m", "a"),  # C04: R_OLD target (p > b / # _ fires locally & e2e at Attempt #1!)
        ("p", "o", "n", "a"),  # C05: R_OLD target #2
        ("w", "o", "n", "a"),  # C06: genuine repair target (w > v / # _ on Sub->A)
        ("n", "u", "r", "i"),  # C07: divergent
        ("r", "a", "n", "i"),  # C08: divergent
        ("s", "o", "l", "a"),  # C09: divergent
        ("j", "u", "l", "i"),  # C10: divergent
    ]
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    root_p: dict[str, tuple[str, ...]] = {}
    sub_p: dict[str, tuple[str, ...]] = {}
    for idx, st in enumerate(stems, 1):
        cid = f"C{idx:02d}"
        root_p[cid] = st
        sub_p[cid] = st
        if idx <= initial_matching_a:
            a_form = st
        elif idx in (4, 5):
            a_form = ("b", *st[1:])
        elif idx == 6:
            a_form = ("v", *st[1:])
        else:
            a_form = ("q", "χ", "ʔ", "q", "χ", "ʔ")
        b_form = ("f", *st[1:]) if idx in (4, 5) else st
        concepts[cid] = {"A": a_form, "B": b_form, "C": st}

    ws = _make_ws("b12_upstream_bleed", ("A", "B", "C"), concepts, newick="((A,B)Sub,C)Root;")
    _install_clusters(ws, tuple(sorted(concepts)), ("A", "B", "C"))
    _commit_protos(ws, {"Root": root_p, "Sub": sub_p})
    # Pre-existing Sub->A rule R_OLD created BEFORE Attempt #1 (NOT e2e-bled yet because Root->Sub has no rules)
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install pre-existing Sub->A rule p > b / # _ before Attempt #1.",
            parent_id="Sub",
            child_id="A",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Pre-existing p>b rule.",
                    rule_id="R_OLD",
                    dsl="p > b / # _",
                ),
            ),
        ),
        ws,
        "pre-r-old",
    )
    return ws


def test_b12_preexisting_rule_bled_by_upstream_edit_not_falsely_blocked() -> None:
    """B12: pre-Attempt-#1 rule made e2e-bled by an upstream edit does not block genuine Attempt #2/#3+ gains."""
    # Case 1: Sub->A starts at 3/10 (C01 matches + C04,C05 matched by R_OLD => 3/10 = 0.30).
    # Upstream edit Root->Sub `p > f / # _` bleeds R_OLD; genuine Sub->A `w > v / # _` raises Sub->A 3/10 -> 4/10.
    ws = _build_b12_upstream_bleed_ws(initial_matching_a=1)
    ctx = FamilySessionContext(ws, thresholds=compute_compaction_thresholds())

    f1 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #1 with pre-existing R_OLD."),
        ctx,
        "b12-f1",
    )
    assert f1.accepted is False
    assert [d.edge_key for d in f1.blocking_defects] == ["Sub->A"]
    assert ctx.first_finalize_rev == ws.rev
    assert ctx.last_finalize_rev == ws.rev
    assert ctx.last_finalize_e2e_bled_rule_apps.get("Sub->A", {}) == {}

    # Upstream edit bleeds pre-existing R_OLD (created_at_rev <= last_finalize_rev), while genuine R_GEN fixes C06!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add upstream Root->Sub p > f / # _ (bleeds pre-existing Sub->A R_OLD).",
            parent_id="Root",
            child_id="Sub",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Upstream clade p>f.",
                    rule_id="UP_PF",
                    dsl="p > f / # _",
                ),
            ),
        ),
        ws,
        "b12-up",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add genuine Sub->A w > v / # _ fixing C06.",
            parent_id="Sub",
            child_id="A",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Genuine w>v shift.",
                    rule_id="R_GEN",
                    dsl="w > v / # _",
                ),
            ),
        ),
        ws,
        "b12-gen",
    )

    f2 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #2 after upstream bleed + genuine R_GEN."),
        ctx,
        "b12-f2",
    )
    assert f2.accepted is True, f2.summary
    assert f2.substance_v2_report.e2e_bled_crossed_edges == ()
    assert any(
        a.edge_key == "Sub->A" and a.evidence.get("downgraded_post_repair") is True
        for a in f2.advisory_warnings
    )

    # Case 2 (Attempt #3+ branch): Sub->A starts at 4/10 (C01,C02 + R_OLD on C04,C05), crosses to 5/10 via R_GEN
    # while R_OLD is bled by UP_PF. Neither Attempt #2 nor Attempt #3 should flag Sub->A in e2e_bled_crossed_edges!
    ws_cross = _build_b12_upstream_bleed_ws(initial_matching_a=2)
    ctx_cross = FamilySessionContext(ws_cross, thresholds=compute_compaction_thresholds())
    c1 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #1 at 0.40 before crossing."),
        ctx_cross,
        "b12-c1",
    )
    assert c1.accepted is False
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Upstream Root->Sub p > f / # _ bleeding R_OLD.",
            parent_id="Root",
            child_id="Sub",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Upstream p>f.", rule_id="UP_PF", dsl="p > f / # _"),),
        ),
        ws_cross,
        "b12-c-up",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Genuine Sub->A w > v / # _ crossing 0.40 -> 0.50.",
            parent_id="Sub",
            child_id="A",
            action="append",
            rules=(OrderedSoundRuleSpec(rationale="Genuine w>v.", rule_id="R_GEN", dsl="w > v / # _"),),
        ),
        ws_cross,
        "b12-c-gen",
    )
    c2 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #2 crossing 0.50 genuinely."),
        ctx_cross,
        "b12-c2",
    )
    assert c2.accepted is True, c2.summary
    assert c2.substance_v2_report.e2e_bled_crossed_edges == ()

    # Verify Attempt #3+ branch directly as well (simulate prior_rejections == 2 with first_finalize_rev recorded)
    ctx_cross.finalize_rejection_count = 2
    c3 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #3 verifying pre-existing R_OLD not flagged."),
        ctx_cross,
        "b12-c3",
    )
    assert c3.accepted is True
    assert c3.substance_v2_report.e2e_bled_crossed_edges == ()


def test_b12_anti_gaming_parent_recommit_still_blocks_e2e_bled() -> None:
    """B12 anti-gaming guard: re-committing parent proto after last_finalize_rev still counts newly e2e_bled rules."""
    # 10 concepts: C01..C04 match A directly (4/10 = 0.40 at Attempt #1);
    # C05, C06 have A='b...' while Sub starts with 'f...' (so R_OLD `p > b / # _` does NOT match C05/C06 at Attempt #1);
    # C07 has Root='p...', Sub='p...', A=divergent so R_OLD fires 1x locally AND 1x e2e at Attempt #1 (NOT vacuous, NOT e2e_bled!).
    # After Attempt #1, adding Root->Sub `p > f / # _` + re-committing Sub with stale 'p' on C05, C06 lets old R_OLD
    # farm +2 local matches (0.40 -> 0.60) with 0 e2e firing -> anti-gaming guard MUST block Attempt #2!
    stems = [
        ("k", "a", "t", "a"),  # C01: matches A
        ("t", "a", "n", "a"),  # C02: matches A
        ("l", "u", "n", "a"),  # C03: matches A
        ("s", "o", "l", "a"),  # C04: matches A
        ("p", "a", "m", "a"),  # C05: gaming target #1 (A has b-, Sub starts with f-, gamed to p-)
        ("p", "o", "n", "a"),  # C06: gaming target #2 (A has b-, Sub starts with f-, gamed to p-)
        ("p", "u", "r", "i"),  # C07: non-matching R_OLD witness at Attempt #1 (keeps R_OLD non-vacuous & non-bled)
        ("r", "a", "n", "i"),  # C08: divergent
        ("w", "o", "n", "a"),  # C09: divergent
        ("j", "u", "l", "i"),  # C10: divergent
    ]
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    root_p: dict[str, tuple[str, ...]] = {}
    sub_clean: dict[str, tuple[str, ...]] = {}
    for idx, st in enumerate(stems, 1):
        cid = f"C{idx:02d}"
        root_p[cid] = st
        sub_clean[cid] = ("f", *st[1:]) if idx in (5, 6) else st
        if idx <= 4:
            a_form = st
        elif idx in (5, 6):
            a_form = ("b", *st[1:])
        else:
            a_form = ("q", "χ", "ʔ", "q", "χ", "ʔ")
        b_form = ("f", *st[1:]) if idx in (5, 6, 7) else st
        concepts[cid] = {"A": a_form, "B": b_form, "C": st}

    ws = _make_ws("b12_anti_gaming", ("A", "B", "C"), concepts, newick="((A,B)Sub,C)Root;")
    _install_clusters(ws, tuple(sorted(concepts)), ("A", "B", "C"))
    _commit_protos(ws, {"Root": root_p, "Sub": sub_clean})
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install pre-existing Sub->A rule p > b / # _ before Attempt #1.",
            parent_id="Sub",
            child_id="A",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Pre-existing p>b.", rule_id="R_OLD", dsl="p > b / # _"),),
        ),
        ws,
        "ag-r-old",
    )

    ctx = FamilySessionContext(ws, thresholds=compute_compaction_thresholds())
    f1 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #1 with Sub->A at 0.40."),
        ctx,
        "ag-1",
    )
    assert f1.accepted is False
    assert [d.edge_key for d in f1.blocking_defects] == ["Sub->A"]
    assert ctx.last_finalize_rev == ws.rev
    assert ctx.last_finalize_e2e_bled_rule_apps.get("Sub->A", {}) == {}

    # Gaming attempt: bleed R_OLD via Root->Sub `p > f / # _` AND re-commit Sub with stale 'p' on C05,C06
    # so old R_OLD farms +2 local matches (0.40 -> 0.60) with 0 e2e firing!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Upstream Root->Sub p > f / # _.",
            parent_id="Root",
            child_id="Sub",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Upstream p>f.", rule_id="UP_PF", dsl="p > f / # _"),),
        ),
        ws,
        "ag-up",
    )
    sub_gamed = dict(sub_clean)
    sub_gamed["C05"] = ("p", "a", "m", "a")
    sub_gamed["C06"] = ("p", "o", "n", "a")
    _commit_protos(ws, {"Sub": sub_gamed})
    assert ws.current_snapshot.node_proto_lexicons["Sub"].committed_at_rev > ctx.last_finalize_rev

    f2 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #2 after parent-recommit e2e_bled gaming."),
        ctx,
        "ag-2",
    )
    assert f2.accepted is False
    assert any(
        d.subject_id == "e2e_bled:R_OLD"
        and d.evidence.get("blocked_e2e_bled_attempt2_repair") is True
        for d in f2.blocking_defects
    )
    assert f2.substance_v2_report.e2e_bled_crossed_edges == ("Sub->A",)


def test_b12_finalize_rev_checkpoint_roundtrip_and_legacy_fallback() -> None:
    """B12: first_finalize_rev and last_finalize_rev persist across checkpoint roundtrip and default None on legacy JSON."""
    ws = _build_b12_upstream_bleed_ws(initial_matching_a=1)

    class _DummyProvider:
        def complete(self, *args, **kwargs):  # pragma: no cover
            raise NotImplementedError

    orch = FamilySessionOrchestrator(_DummyProvider(), ws)  # type: ignore[arg-type]
    f1 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #1 populating finalize revs."),
        orch.session_context,
        "cp-f1",
    )
    assert f1.accepted is False
    expected_rev = ws.rev
    assert orch.session_context.first_finalize_rev == expected_rev
    assert orch.session_context.last_finalize_rev == expected_rev

    cp_state = orch.export_workspace_checkpoint_state()
    assert cp_state.first_finalize_rev == expected_rev
    assert cp_state.last_finalize_rev == expected_rev

    raw_json = cp_state.model_dump_json()
    reloaded = WorkspaceSessionCheckpoint.model_validate_json(raw_json)
    resumed = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        _DummyProvider(),  # type: ignore[arg-type]
        reloaded,
    )
    assert resumed.session_context.first_finalize_rev == expected_rev
    assert resumed.session_context.last_finalize_rev == expected_rev

    # Legacy JSON without first_finalize_rev / last_finalize_rev validates with None defaults
    legacy = json.loads(raw_json)
    legacy.pop("first_finalize_rev", None)
    legacy.pop("last_finalize_rev", None)
    legacy_cp = WorkspaceSessionCheckpoint.model_validate_json(json.dumps(legacy))
    assert legacy_cp.first_finalize_rev is None
    assert legacy_cp.last_finalize_rev is None
    resumed_legacy = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        _DummyProvider(),  # type: ignore[arg-type]
        legacy_cp,
    )
    assert resumed_legacy.session_context.first_finalize_rev is None
    assert resumed_legacy.session_context.last_finalize_rev is None


@pytest.mark.skipif(not ZHANG_CKPT.exists(), reason="p2r1_zhangrgyalrong checkpoint not present")
def test_b12_zhangrgyalrong_rev82_to_rev88_replay() -> None:
    """B12 replay: Proto_Sinitic->MiddleChinese (r46/r48/r49 created@76, r60@84) is NOT falsely flagged at rev 88."""
    cp = CheckpointStore(ZHANG_CKPT).load()
    assert cp.workspace_session is not None
    sess = cp.workspace_session

    def _load_at(target_rev: int) -> FamilyWorkspace:
        ws = FamilyWorkspace.from_checkpoint_state(
            wordlist_input=sess.wordlist_input,
            latest_snapshot=sess.latest_snapshot,
            delta_journal=sess.delta_journal,
            id_counters=sess.id_counters,
            stored_node_hypotheses=sess.stored_node_hypotheses,
            units_v3_id_maps=sess.units_v3_id_maps,
        )
        snap_r = ws.get_snapshot(target_rev)
        return FamilyWorkspace.from_checkpoint_state(
            wordlist_input=sess.wordlist_input,
            latest_snapshot=snap_r,
            delta_journal=[d for d in sess.delta_journal if d.rev <= target_rev],
            id_counters=sess.id_counters,
            stored_node_hypotheses=sess.stored_node_hypotheses,
            units_v3_id_maps=sess.units_v3_id_maps,
        )

    ws82 = _load_at(82)
    ws88 = _load_at(88)
    ctx = FamilySessionContext(ws82, thresholds=compute_compaction_thresholds())
    f1 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Zhangrgyalrong Attempt #1 at rev 82."),
        ctx,
        "zg-1",
    )
    assert f1.accepted is False
    assert ctx.first_finalize_rev == 82
    assert ctx.last_finalize_rev == 82
    assert any(d.edge_key == "Proto_Sinitic->MiddleChinese" for d in f1.blocking_defects)

    ctx.workspace = ws88
    f2 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Zhangrgyalrong Attempt #2 at rev 88."),
        ctx,
        "zg-2",
    )
    assert "Proto_Sinitic->MiddleChinese" not in {d.edge_key for d in f2.blocking_defects}
    assert f2.substance_v2_report.e2e_bled_crossed_edges == ()
    assert any(
        a.edge_key == "Proto_Sinitic->MiddleChinese"
        and a.evidence.get("downgraded_post_repair") is True
        for a in f2.advisory_warnings
    )


# =============================================================================
# B2: Branch 1 projection adoption gate + rebound_drift_concept_ids
# =============================================================================


def test_b2_single_child_cluster_match_does_not_overwrite_with_unrelated_ancestor() -> None:
    """B2: cluster_match alone falls through to Branch 2 instead of adopting unrelated Root projection."""
    concepts: dict[str, dict[str, tuple[str, ...]]] = {
        "C01": {"L04": ("p", "a", "t", "a"), "L06": ("p", "a", "t", "a"), "L05": ("p", "a", "t", "a")},
        "C02": {"L04": ("k", "o", "n", "a"), "L06": ("k", "o", "n", "a"), "L05": ("k", "o", "n", "a")},
        "C03": {"L04": ("m", "u", "l", "a"), "L06": ("m", "u", "l", "a"), "L05": ("m", "u", "l", "a")},
        # Single-child concept in Proto_L04_L06 (only L04 attests it): unrelated L05 etymon shares noisy cluster!
        "CONCEPT_028": {
            "L04": ("u", "k", "u", "e", "t", "i", "t"),
            "L05": ("y", "ẽ", "m", "i", "d"),
        },
        # Positive control: single-child concept where Root genuinely projects to L04 via rule!
        "CONCEPT_029": {
            "L04": ("f", "a", "n", "a"),
            "L05": ("p", "a", "n", "a"),
        },
    }
    ws = _make_ws(
        "b2_cluster_leak",
        ("L04", "L06", "L05"),
        concepts,
        newick="((L04,L06)Proto_L04_L06,L05)Root;",
    )
    _install_clusters(ws, tuple(ws.wordlist_input.concept_ids), ("L04", "L06", "L05"))
    _commit_protos(
        ws,
        {
            "Root": {
                "C01": ("p", "a", "t", "a"),
                "C02": ("k", "o", "n", "a"),
                "C03": ("m", "u", "l", "a"),
                "CONCEPT_028": ("y", "ẽ", "m", "i", "d"),
                "CONCEPT_029": ("p", "a", "n", "a"),
            }
        },
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add Proto_L04_L06->L04 p > f / # _ for positive projection test.",
            parent_id="Proto_L04_L06",
            child_id="L04",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Initial p>f in L04.",
                    rule_id="R_PF",
                    dsl="p > f / # _",
                ),
            ),
        ),
        ws,
        "b2-rule",
    )

    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Proto_L04_L06",
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "b2-asm",
    )
    by_cid = {c.concept_id: c for c in asm.concepts}
    assert "CONCEPT_028" in by_cid
    # Must NOT be overwritten by unrelated L05-tainted Root projection ('y', 'ẽ', 'm', 'i', 'd')!
    assert by_cid["CONCEPT_028"].top1_segments == ("u", "k", "u", "e", "t", "i", "t")
    assert by_cid["CONCEPT_028"].source_kind == "outgroup_single_child"
    # Positive control: exact_child projection from Root ('p','a','n','a') -> ('f','a','n','a') IS adopted!
    assert by_cid["CONCEPT_029"].top1_segments == ("p", "a", "n", "a")


def test_b2_rebound_drift_concept_ids_surfaced_on_base_hypothesis_patch() -> None:
    """B2: patching a base_hypothesis_id whose rebind drifted surfaces rebound_drift_concept_ids."""
    concepts = {
        "C01": {"A": ("p", "a", "t", "a"), "B": ("p", "a", "t", "a")},
        "C02": {"A": ("k", "o", "n", "a"), "B": ("k", "o", "n", "a")},
        "C03": {"A": ("m", "u", "l", "a"), "B": ("m", "u", "l", "a")},
    }
    ws = _make_ws("b2_drift", ("A", "B"), concepts)
    _install_clusters(ws, tuple(ws.wordlist_input.concept_ids), ("A", "B"))

    base = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", detail=AssemblyDetail.FULL),
        ws,
        "b2-base",
    )
    assert base.rebound_drift_concept_ids == ()

    # Simulate underlying rebind drift on C02 (proto_forms_by_concept mutated while displayed_proto_forms_by_concept stays frozen)
    base_rec = ws._node_hypotheses[base.hypothesis_id]
    base_rec["proto_forms_by_concept"] = {
        **base_rec["proto_forms_by_concept"],
        "C02": ("g", "o", "n", "a"),
    }

    patched = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            base_hypothesis_id=base.hypothesis_id,
            concept_overrides={"C01": ("b", "a", "t", "a")},
        ),
        ws,
        "b2-patch",
    )
    assert patched.rebound_drift_concept_ids == ("C02",)


# =============================================================================
# B14: Single-attester gate on ancestor_innovation_cue
# =============================================================================


def test_b14_single_attester_suppresses_ancestor_innovation_cue_in_survey_and_polarize() -> None:
    """B14: (None, 'a') (n_att=1) suppresses ancestor_innovation_cue in survey & polarize; n_att>=2 keeps it."""
    # Tree: ((A, B, C)Sub, O1, O2)Root
    # Pattern 1 (n_att=1): (None, None, 'a') inside Sub while O1, O2 attest 'l' -> parsimony tie!
    # Pattern 2 (n_att=2): (None, 'o', 'o') inside Sub while O1, O2 attest 'u' -> genuine ancestor_innovation_cue!
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    single_att_stems = [
        ("t", "k", "i"),
        ("p", "k", "i"),
        ("m", "k", "i"),
    ]
    for idx, (c1, c2, v2) in enumerate(single_att_stems, 1):
        concepts[f"S{idx}"] = {
            "A": (c1, c2, v2),
            "B": (c1, c2, v2),
            "C": (c1, "a", c2, v2),
            "O1": (c1, "l", c2, v2),
            "O2": (c1, "l", c2, v2),
        }
    multi_att_stems = [
        ("k", "t", "a"),
        ("p", "n", "a"),
        ("m", "r", "a"),
    ]
    for idx, (c1, c2, v2) in enumerate(multi_att_stems, 1):
        concepts[f"M{idx}"] = {
            "A": (c1, c2, v2),
            "B": (c1, "o", c2, v2),
            "C": (c1, "o", c2, v2),
            "O1": (c1, "u", c2, v2),
            "O2": (c1, "u", c2, v2),
        }

    ws = _make_ws(
        "b14_single_attester",
        ("A", "B", "C", "O1", "O2"),
        concepts,
        newick="((A,B,C)Sub,O1,O2)Root;",
    )
    _install_clusters(ws, tuple(ws.wordlist_input.concept_ids), ("A", "B", "C", "O1", "O2"))

    dos = survey_node_dossier(SurveyNodeDossierArgs(node_id="Sub"), ws, "b14-dos")
    p_single = next(
        p for p in dos.disagreeing_patterns if p.reflexes == (None, None, "a")
    )
    assert p_single.outgroup_hint is not None
    assert "ancestor_innovation_cue" not in p_single.outgroup_hint
    assert "outgroups attest 'l'" in p_single.outgroup_hint
    assert "single attesting child: node-level vs child-level shift ambiguous" in p_single.outgroup_hint

    pol_single = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Sub", pattern_id=p_single.pattern_id),
        ws,
        "b14-pol-single",
    )
    assert "ancestor_innovation_cue" not in pol_single.note
    assert "outgroups attest 'l'" in pol_single.note
    assert "single attesting child: node-level vs child-level shift ambiguous" in pol_single.note

    p_multi = next(
        p for p in dos.disagreeing_patterns if p.reflexes == (None, "o", "o")
    )
    assert p_multi.outgroup_hint is not None
    assert "ancestor_innovation_cue" in p_multi.outgroup_hint

    pol_multi = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Sub", pattern_id=p_multi.pattern_id),
        ws,
        "b14-pol-multi",
    )
    assert "ancestor_innovation_cue" in pol_multi.note


# =============================================================================
# B7: Preview schemas accept optional rationale/notes without adding schema fields
# =============================================================================


def test_b7_preview_schemas_accept_optional_rationale_without_exposing_in_schema() -> None:
    """B7: read-only preview models silently pop optional rationale/notes without adding them to JSON schema."""
    spec = WorkspaceCascadeRulePreviewSpec.model_validate(
        {
            "rule_id": "p1",
            "dsl": "p > f / # _",
            "rationale": "LLM habit rationale copied from edit_branch_rules.",
            "notes": "optional note",
        }
    )
    assert spec.dsl == "p > f / # _"
    assert spec.rule_id == "p1"

    casc_payload = {
        "node_id": "Root",
        "rationale": "Top-level rationale should be stripped.",
        "notes": "Top-level note.",
        "rules": [
            {
                "rule_id": "p1",
                "dsl": "p > f / # _",
                "rationale": "Per-rule rationale should be stripped.",
            }
        ],
    }
    # JSON wire validation (how MCP/LLM tool calls arrive) AND Python strict validation
    casc_args_json = WorkspaceTestRuleCascadeArgs.model_validate_json(json.dumps(casc_payload))
    assert casc_args_json.node_id == "Root"
    assert len(casc_args_json.rules) == 1
    assert casc_args_json.rules[0].dsl == "p > f / # _"

    casc_args = WorkspaceTestRuleCascadeArgs.model_validate(
        {**casc_payload, "rules": tuple(casc_payload["rules"])}
    )
    assert casc_args.node_id == "Root"
    assert len(casc_args.rules) == 1

    sl_args = WorkspaceTestSoundLawArgs.model_validate(
        {
            "node_id": "Root",
            "dsl": "p > f / # _",
            "rationale": "Sound law preview rationale should be stripped.",
            "notes": "note",
        }
    )
    assert sl_args.dsl == "p > f / # _"

    # Genuine unknown fields still rejected (extra="forbid" preserved)
    with pytest.raises(ValidationError):
        WorkspaceCascadeRulePreviewSpec.model_validate({"dsl": "p > f / # _", "bogus_key": 1})
    with pytest.raises(ValidationError):
        WorkspaceTestSoundLawArgs.model_validate({"node_id": "Root", "dsl": "p > f / # _", "bogus_key": 1})

    # End-to-end execution through ToolRegistry (JSON wire path used by MCP and orchestrator)
    ws_b7 = _make_ws("b7_wire", ("L1", "L2"), {"C01": {"L1": ("p", "a", "t", "a"), "L2": ("f", "a", "t", "a")}})
    _commit_protos(ws_b7, {"Root": {cid: ("p", "a", "t", "a") for cid in ws_b7.wordlist_input.concept_ids}})
    reg = default_workspace_tool_registry()
    res_sl = reg.execute(
        LLMToolCall(
            call_id="b7-reg-sl",
            name="test_sound_law",
            arguments={
                "node_id": "Root",
                "child_id": "L1",
                "dsl": "p > f / # _",
                "operation": "substitute",
                "tier": "segmental",
                "concept_ids": ["C01"],
                "rationale": "LLM rationale spillover",
                "notes": "optional note",
            },
        ),
        ws_b7,
    )
    assert res_sl.ok is True, res_sl.error
    assert res_sl.result["evaluated_concept_count"] == 1

    res_casc = reg.execute(
        LLMToolCall(
            call_id="b7-reg-casc",
            name="test_rule_cascade",
            arguments={
                "node_id": "Root",
                "child_id": "L1",
                "concept_ids": ["C01"],
                "rationale": "Top-level rationale spillover",
                "rules": [
                    {
                        "rule_id": "p1",
                        "dsl": "p > f / # _",
                        "operation": "substitute",
                        "tier": "segmental",
                        "rationale": "Per-rule rationale spillover",
                        "notes": "per-rule note",
                    }
                ],
            },
        ),
        ws_b7,
    )
    assert res_casc.ok is True, res_casc.error
    assert res_casc.result["evaluated_concept_count"] == 1

    # Top-level read-only JSON schemas MUST omit rationale and notes (preserving Class-C schema contract)
    for schema in (
        WorkspaceTestSoundLawArgs.model_json_schema(),
        WorkspaceTestRuleCascadeArgs.model_json_schema(),
    ):
        assert "rationale" not in schema["properties"]
        assert "notes" not in schema["properties"]
    # Nested WorkspaceCascadeRulePreviewSpec explicitly exposes optional rationale/notes so strict
    # client-side MCP JSON-Schema validators accept rule dicts copied from edit_branch_rules.
    cascade_defs = WorkspaceTestRuleCascadeArgs.model_json_schema()["$defs"]
    nested_spec_schema = cascade_defs["WorkspaceCascadeRulePreviewSpec"]
    assert "rationale" in nested_spec_schema["properties"]
    assert "notes" in nested_spec_schema["properties"]
    assert nested_spec_schema["required"] == ["dsl"]


# =============================================================================
# B16: Fixed-denominator exact_match_delta + preview evaluated_concept_count
# =============================================================================


def test_b16_edit_branch_rules_fixed_denominator_delta_and_preview_eval_count() -> None:
    """B16: readmitted concepts do not distort exact_match_delta; previews report evaluated_concept_count."""
    # Construct a branch Root->L1 where:
    # - C01..C05 are shared cognates in the same cluster (5 concepts evaluated before the edit; 3 pass, 2 fail).
    # - C06, C07 have L1 in a DIFFERENT cognate cluster from Root (unshared cluster -> eligible for
    #   _is_confirmed_lexical_replacement exclusion when predicted NED is high!).
    #   Before rule `p > f`: Root `p a t a` vs L1 `f o t o` / `p u k u` -> Wait: use 2-seg forms where
    #   `p > f / # _` brings NED below 0.50 on C06, C07 (so they get re-admitted as non-exact residuals!),
    #   while C04 (`p a t a` -> `f a t a`) becomes an EXACT match (+1 on the original 5-concept intersection)!
    concepts: dict[str, dict[str, tuple[str, ...]]] = {
        "C01": {"L1": ("k", "a", "t", "a"), "L2": ("k", "a", "t", "a")},
        "C02": {"L1": ("m", "a", "n", "a"), "L2": ("m", "a", "n", "a")},
        "C03": {"L1": ("l", "u", "n", "a"), "L2": ("l", "u", "n", "a")},
        "C04": {"L1": ("χ", "a", "t", "a"), "L2": ("p", "a", "t", "a")},
        "C05": {"L1": ("r", "o", "m", "a"), "L2": ("s", "o", "l", "a")},
        "C06": {"L1": ("n", "i", "r", "a"), "L2": ("n", "i", "r", "a")},
        "C07": {"L1": ("t", "o", "l", "a"), "L2": ("t", "o", "l", "a")},
        # Disjoint cluster concepts: before `p > χ`, excluded as lexical replacement;
        # after `p > χ`, NED drops below threshold (re-admitted!) yet still non-exact (different final vowel)!
        "C08": {"L1": ("χ", "χ", "χ", "i"), "L2": ("p", "p", "p", "a")},
        "C09": {"L1": ("χ", "χ", "χ", "i"), "L2": ("p", "p", "p", "a")},
        "C10": {"L1": ("χ", "χ", "χ", "e"), "L2": ("p", "p", "p", "a")},
    }
    ws = _make_ws("b16_fixed_denom", ("L1", "L2"), concepts)

    # Shared clusters for C01..C07; DISJOINT clusters for C08..C10 so verifier checks NED threshold!
    l2_cluster_by_cid: dict[str, str] = {}

    def _setup_cgs(snap, alloc):
        next_cgs: dict[str, CognateClusterState] = {}
        for cid in ("C01", "C02", "C03", "C04", "C05", "C06", "C07"):
            cg_id = alloc.next_cognate_cluster_id()
            l2_cluster_by_cid[cid] = cg_id
            next_cgs[cg_id] = CognateClusterState(
                cluster_id=cg_id,
                concept_id=cid,
                form_ids=(f"F_L1_{cid}_01", f"F_L2_{cid}_01"),
                origin="bootstrap",
                rationale=f"Shared cluster {cid}.",
            )
        for cid in ("C08", "C09", "C10"):
            for tid in ("L1", "L2"):
                cg_id = alloc.next_cognate_cluster_id()
                if tid == "L2":
                    l2_cluster_by_cid[cid] = cg_id
                next_cgs[cg_id] = CognateClusterState(
                    cluster_id=cg_id,
                    concept_id=cid,
                    form_ids=(f"F_{tid}_{cid}_01",),
                    origin="agent_edited" if tid == "L1" else "bootstrap",
                    rationale=f"Disjoint cluster {tid} {cid}.",
                )
        return {"cognate_clusters": next_cgs}

    ws.commit_mutation("setup_cgs", "Install mixed shared/disjoint clusters.", _setup_cgs)

    root_protos = {
        "C01": ("k", "a", "t", "a"),
        "C02": ("m", "a", "n", "a"),
        "C03": ("l", "u", "n", "a"),
        "C04": ("p", "a", "t", "a"),
        "C05": ("s", "o", "l", "a"),
        "C06": ("n", "i", "r", "a"),
        "C07": ("t", "o", "l", "a"),
        "C08": ("p", "p", "p", "a"),
        "C09": ("p", "p", "p", "a"),
        "C10": ("p", "p", "p", "a"),
    }

    def _commit_root_with_clusters(snap, _alloc):
        next_lex = dict(snap.node_proto_lexicons)
        next_lex["Root"] = NodeProtoLexiconState(
            node_id="Root",
            committed_at_rev=snap.rev + 1,
            proto_forms_by_concept=dict(root_protos),
            source_cluster_by_concept=dict(l2_cluster_by_cid),
            reconstructed_concept_count=len(root_protos),
            total_target_concepts=len(root_protos),
            unaccounted_column_rate=0.0,
            status="draft",
        )
        return {"node_proto_lexicons": next_lex}

    ws.commit_mutation("commit_root_with_cgs", "Commit Root with source clusters.", _commit_root_with_clusters)

    # Preview tools evaluate ALL 10 shared concepts and emit evaluated_concept_count + scope note!
    sl_prev = workspace_test_sound_law(
        WorkspaceTestSoundLawArgs(node_id="Root", child_id="L1", dsl="p > χ"),
        ws,
        "b16-sl",
    )
    assert sl_prev.evaluated_concept_count == 10
    assert sl_prev.evaluation_scope_note is not None
    assert "10 shared" in sl_prev.evaluation_scope_note

    casc_prev = workspace_test_rule_cascade(
        WorkspaceTestRuleCascadeArgs(
            node_id="Root",
            child_id="L1",
            rules=(WorkspaceCascadeRulePreviewSpec(rule_id="p1", dsl="p > χ"),),
        ),
        ws,
        "b16-casc",
    )
    assert casc_prev.evaluated_concept_count == 10
    assert casc_prev.evaluation_scope_note is not None
    assert "10 shared" in casc_prev.evaluation_scope_note

    # Commit rule `p > χ`: fixes C04 (+1 on C01..C07) AND re-admits C08, C09, C10 as residuals!
    # Raw rate DROPS from 5/7 (71.4%) to 6/10 (60.0%), whereas fixed-set delta over C01..C07 is +1/7 (+14.3%)!
    ed = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Apply p > χ to test fixed-denominator delta on concept readmission.",
            parent_id="Root",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Shift p > χ everywhere.",
                    rule_id="R_PX",
                    dsl="p > χ",
                ),
            ),
        ),
        ws,
        "b16-edit",
    )
    assert ed.before_evaluated_concept_count == 7
    assert ed.after_evaluated_concept_count == 10
    assert ed.readmitted_concept_ids == ("C08", "C09", "C10")
    assert ed.before_exact_match_rate == pytest.approx(5 / 7)
    assert ed.after_exact_match_rate == pytest.approx(6 / 10)
    # Fixed-denominator intersection (C01..C07) rose from 5/7 to 6/7 -> delta == +1/7 (> 0 even though raw rate fell!)
    assert ed.exact_match_delta == pytest.approx(1 / 7, abs=1e-5)
    assert ed.newly_broken_concepts == ()
    assert "readmitted=3" in ed.summary


# =============================================================================
# #16 minor: substance_critic unconditioned_prosodic_merger wording by segment kind
# =============================================================================


def _build_prosodic_split_ws(
    dataset_id: str,
    *,
    mode: str,
    proto_seg: str,
) -> FamilyWorkspace:
    """Build 2-leaf workspace with Fisher-significant tier='prosodic' conditioning."""
    voiceless_onsets = ("p", "t", "k", "s", "f", "x")
    voiced_onsets = ("b", "d", "g", "z", "v", "ɣ")
    codas = ("m", "n", "l", "r", "ŋ", "w")
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    if mode in ("tone", "cons_on_tone"):
        hi_ref, lo_ref = ("⁵⁵", "³³"), ("¹¹", "³³")
        for idx, (ons, cod) in enumerate(zip(voiceless_onsets, codas), 1):
            concepts[f"VL{idx}"] = {
                "L1": (ons, "a", cod, "⁵⁵"),
                "L2": (ons, "a", cod, "³³"),
            }
        for idx, (ons, cod) in enumerate(zip(voiced_onsets, codas), 1):
            concepts[f"VD{idx}"] = {
                "L1": (ons, "a", cod, "¹¹"),
                "L2": (ons, "a", cod, "³³"),
            }
    else:  # inline tone-bearing vowel split conditioned by onset voicing (L1 'á'/'à' vs L2 'a')
        hi_ref, lo_ref = ("á", "a"), ("à", "a")
        for idx, (ons, cod) in enumerate(zip(voiceless_onsets, codas), 1):
            concepts[f"VL{idx}"] = {
                "L1": (ons, "á", cod),
                "L2": (ons, "a", cod),
            }
        for idx, (ons, cod) in enumerate(zip(voiced_onsets, codas), 1):
            concepts[f"VD{idx}"] = {
                "L1": (ons, "à", cod),
                "L2": (ons, "a", cod),
            }
    ws = _make_ws(dataset_id, ("L1", "L2"), concepts)
    _install_clusters(ws, tuple(ws.wordlist_input.concept_ids), ("L1", "L2"))

    dos = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws, f"{dataset_id}-dos")
    p_hi = next(p for p in dos.disagreeing_patterns if p.reflexes == hi_ref)
    p_lo = next(p for p in dos.disagreeing_patterns if p.reflexes == lo_ref)

    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            shared_claims=(
                WorkspaceSharedClaimSpec(pattern_id=p_hi.pattern_id, proto_segment=proto_seg),
                WorkspaceSharedClaimSpec(pattern_id=p_lo.pattern_id, proto_segment=proto_seg),
            ),
        ),
        ws,
        f"{dataset_id}-asm",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale=f"Commit Root with merged {proto_seg!r} for prosodic wording test.",
            node_id="Root",
            hypothesis_id=asm.hypothesis_id,
        ),
        ws,
        f"{dataset_id}-commit",
    )
    return ws


def test_minor16_unconditioned_prosodic_merger_wording_by_segment_kind() -> None:
    """#16 minor: wording chooses proto-tone / proto-vowel / proto-segment from pa_seg."""
    # 1. Actual tone token -> preserves literal "KEEP single proto-tone"
    ws_tone = _build_prosodic_split_ws("m16_tone", mode="tone", proto_seg="³³")
    rep_tone = evaluate_real_run_substance_v2(ws_tone)
    f_tone = [f for f in rep_tone.findings if f.check_kind == "unconditioned_prosodic_merger"]
    assert f_tone
    assert all("single proto-tone" in f.summary for f in f_tone)
    assert all("KEEP single proto-tone" in f.remediation for f in f_tone)

    # 2. Vowel segment -> "proto-vowel", never "proto-tone"
    ws_vowel = _build_prosodic_split_ws("m16_vowel", mode="vowel", proto_seg="a")
    rep_vowel = evaluate_real_run_substance_v2(ws_vowel)
    f_vowel = [f for f in rep_vowel.findings if f.check_kind == "unconditioned_prosodic_merger"]
    assert f_vowel
    assert all("single proto-vowel" in f.summary for f in f_vowel)
    assert all("KEEP single proto-vowel" in f.remediation for f in f_vowel)
    assert all("proto-tone" not in f.summary and "proto-tone" not in f.remediation for f in f_vowel)

    # 3. Consonant segment (e.g. proto-laryngeal 'ʔ') -> "proto-segment", never "proto-tone"
    ws_cons = _build_prosodic_split_ws("m16_cons", mode="cons_on_tone", proto_seg="ʔ")
    rep_cons = evaluate_real_run_substance_v2(ws_cons)
    f_cons = [f for f in rep_cons.findings if f.check_kind == "unconditioned_prosodic_merger"]
    assert f_cons
    assert all("single proto-segment" in f.summary for f in f_cons)
    assert all("KEEP single proto-segment" in f.remediation for f in f_cons)
    assert all("proto-tone" not in f.summary and "proto-tone" not in f.remediation for f in f_cons)
