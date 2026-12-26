"""Comprehensive unit tests for Slice-2 items (1a, 3c-tool, 4, 5b, 6, 8, and 9a-chronology).

Covers:
1. Item 1a: R07 Check 5c 0-witness clade-vs-daughter downgrade unless daughter rule is vacuous.
2. Item 3c (tool layer): explicit vowel_harmony / tier='vowel' consonant-context advisories in
   ``edit_branch_rules`` and ``workspace_test_sound_law`` (without crashing replay).
3. Item 4: immutable ``displayed_proto_forms_by_concept``, patch vs. drift counts
   (``changed_concept_count``, ``changed_by_patch_count``, ``changed_vs_committed_count``,
   ``legacy_rebound_baseline``), ``commit_node_proto_lexicon`` rebind diff reporting,
   ``_rebind_stored_hypotheses_for_node`` witness fallback, and checkpoint persistence.
4. Item 5b: secondary stress in ``taxon_has_explicit_stress``, non-circular
   ``node_supports_proto_stress``, auto-stress stripping vs. agent-claim preservation, and
   Check-4 unassigned-leaf-stress handling (still blocking wrong-syllable & segmental errors).
5. Item 6: provenance-backed ``_dominant_cluster_for_internal_child`` & affinity-tier fallback,
   cross-subtree >=2-branch retention recovery (Case A), single-lexeme Root recovery (Case B),
   suppletion guard, lexical-replacement verification exclusion + anti-gaming guard, and
   ``target_concept_count`` / ``missing_concept_ids`` + ``finalize_reconstruction`` advisory.
6. Item 8: clade-level borrowings (``recipient_node_id`` validation & sister propagation,
   subtree-scoped active-form resolution, R07 Check 6b walk-above, ``check_loan_stratum``
   clade inference vs. native lexical replacement guard, and ``inspect_cognate_candidates``
   subclade scan + genealogical/donor-regularity direction guard).
7. Item 9a (chronology): ``edit_branch_rules`` borrowing ``after_rule`` / ``before_rule``
   reconciliation across ``replace``, ``remove``, and ``batch_set``.
"""

from __future__ import annotations

import pytest

from cognate_reconstruction.agent.compaction import compute_compaction_thresholds
from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.family_orchestrator import FamilySessionContext
from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    WorkspaceTestSoundLawArgs,
    edit_branch_rules,
    workspace_test_sound_law,
)
from cognate_reconstruction.agent.tools.contact_tools import (
    CheckLoanStratumArgs,
    MarkBorrowingArgs,
    check_loan_stratum_tool,
    mark_borrowing_tool,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    CommitNodeProtoLexiconArgs,
    WorkspaceRealignArgs,
    WorkspaceAlignmentOverrideSpec,
    WorkspaceSharedClaimSpec,
    WorkspaceTestProtoAssemblyArgs,
    _build_node_units_v3_map,
    _dominant_cluster_for_internal_child,
    _rebind_stored_hypotheses_for_node,
    commit_node_proto_lexicon,
    workspace_realign,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.agent.tools.topology_tools import OrderedSoundRuleSpec
from cognate_reconstruction.agent.tools.workspace_tools import (
    FinalizeReconstructionArgs,
    finalize_reconstruction,
)
from cognate_reconstruction.evaluation.substance_critic import (
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.forward.synthesizer import (
    node_supports_proto_stress,
    resolve_leaf_active_forms,
    resolve_node_forms,
    taxon_has_explicit_stress,
)
from cognate_reconstruction.forward.verifier import (
    verify_branch_derivation,
    verify_family_derivation,
)
from cognate_reconstruction.schemas.forward import ForwardRuleOperation, ProsodicTier
from cognate_reconstruction.schemas.inventory import AssemblyDetail
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    NodeProtoLexiconState,
    OrderedSoundRule,
)
from cognate_reconstruction.workspace.cognacy import (
    edit_cognate_clusters,
    inspect_cognate_candidates,
)
from cognate_reconstruction.workspace.contact import check_loan_stratum, mark_borrowing
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    test_clade_consistency as run_test_clade_consistency,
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
    newick: str | None = None,
    cognate_clusters: dict[str, tuple[str, ...]] | None = None,
    pad_forms: bool = False,
) -> FamilyWorkspace:
    """Build a deterministic ``FamilyWorkspace`` from ``concept_forms[cid][taxon] = segments``."""
    forms: list[InputForm] = []
    concepts_list = list(concept_forms.keys())
    pad_idx = 0
    padded_cids: list[str] = []
    while len(concepts_list) < 10:
        pad_idx += 1
        pcid = f"PAD_{pad_idx:02d}"
        concepts_list.append(pcid)
        padded_cids.append(pcid)

    for cid in concept_forms:
        for tid in taxa:
            segs = concept_forms[cid].get(tid)
            if segs is not None:
                forms.append(
                    InputForm(
                        form_id=f"F_{tid}_{cid}_01",
                        taxon_id=tid,
                        concept_id=cid,
                        segments=segs,
                    )
                )
    if pad_forms:
        for i, pcid in enumerate(padded_cids):
            stem = _PAD_STEMS[i % len(_PAD_STEMS)]
            for tid in taxa:
                forms.append(
                    InputForm(
                        form_id=f"F_{tid}_{pcid}_01",
                        taxon_id=tid,
                        concept_id=pcid,
                        segments=stem,
                    )
                )
    priors = (
        PartialStructuredPriors(
            initial_tree_newick=newick,
            cognate_clusters=cognate_clusters or {},
        )
        if (newick is not None or cognate_clusters)
        else None
    )
    return FamilyWorkspace(
        WordlistInput(
            dataset_id=dataset_id,
            taxa=tuple(TaxonSpec(taxon_id=t) for t in taxa),
            concept_ids=tuple(concepts_list),
            forms=tuple(forms),
            partial_priors=priors,
        )
    )


def _commit_protos(
    ws: FamilyWorkspace,
    protos_by_node: dict[str, dict[str, tuple[str, ...]]],
    *,
    source_clusters_by_node: dict[str, dict[str, str]] | None = None,
) -> None:
    total_c = len(ws.wordlist_input.concept_ids)
    sc_map = source_clusters_by_node or {}

    def _delta(snap, _alloc):
        lex = dict(snap.node_proto_lexicons)
        for nid, pforms in protos_by_node.items():
            lex[nid] = NodeProtoLexiconState(
                node_id=nid,
                committed_at_rev=snap.rev + 1,
                proto_forms_by_concept=dict(pforms),
                source_cluster_by_concept=dict(sc_map.get(nid, {})),
                reconstructed_concept_count=len(pforms),
                total_target_concepts=total_c,
                unaccounted_column_rate=0.0,
                status="verified",
            )
        return {"node_proto_lexicons": lex}

    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Commit test proto-lexicons directly for deterministic unit testing.",
        _delta,
    )


# ============================================================================
# 1. Item 1a — R07 Check 5c 0-witness downgrade unless daughter rule vacuous
# ============================================================================


def test_item1a_check5c_zero_witness_warning_downgraded_when_daughter_applies_and_blocking_when_vacuous() -> None:
    """0-witness daughter_target_bled_by_clade_rule is blocking ONLY if daughter_rule applied 0 times."""
    concept_forms = {
        "C1": {"L1": ("a", "β", "a"), "L2": ("a", "b", "a"), "L3": ("a", "b", "a")},
        "C2": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a"), "L3": ("b", "a", "t", "a")},
        "C3": {"L1": ("p", "o", "k", "a"), "L2": ("p", "o", "k", "a"), "L3": ("b", "o", "k", "a")},
        "C4": {"L1": ("m", "a", "n", "a"), "L2": ("m", "a", "n", "a"), "L3": ("m", "a", "n", "a")},
    }
    ws = _make_workspace(
        "item1a_test",
        ("L1", "L2", "L3"),
        concept_forms,
        newick="((L1,L2)N_West,L3)Root;",
    )
    # Install unconditional clade rule b > p on Root->N_West AND daughter rule b > β / V _ V on N_West->L1.
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install clade rule b > p on Root->N_West.",
            parent_id="Root",
            child_id="N_West",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Unconditional bilabial devoicing on clade trunk.",
                    rule_id="W1",
                    dsl="b > p / _",
                ),
            ),
        ),
        ws,
        "edit-w1",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install daughter intervocalic lenition b > β / V _ V on N_West->L1.",
            parent_id="N_West",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Intervocalic b lenition in L1.",
                    rule_id="L1_1",
                    dsl="b > β / $VOWEL _ $VOWEL",
                ),
            ),
        ),
        ws,
        "edit-l1",
    )

    cons = run_test_clade_consistency(ws, node_id="N_West", include_member_examples=False)
    zero_viols = [
        v
        for v in cons["chronology_prefix_violations"]
        if v["violation_kind"] == "daughter_target_bled_by_clade_rule"
        and v["witness_count"] == 0
    ]
    assert len(zero_viols) == 1

    # Case A: N_West has 'a b a' so daughter rule L1_1 actually applies 1 time in N_West->L1!
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("a", "b", "a"),
                "C2": ("b", "a", "t", "a"),
                "C3": ("b", "o", "k", "a"),
                "C4": ("m", "a", "n", "a"),
            },
            "N_West": {
                "C1": ("a", "b", "a"),
                "C2": ("p", "a", "t", "a"),
                "C3": ("p", "o", "k", "a"),
                "C4": ("m", "a", "n", "a"),
            },
        },
    )
    rep_applied = evaluate_real_run_substance_v2(ws)
    c5c_applied = [
        f
        for f in rep_applied.findings
        if f.check_kind == "chronology_ordering_inconsistency"
        and f.subject_id == "W1/L1_1"
    ]
    assert len(c5c_applied) == 1
    assert c5c_applied[0].severity == "advisory"
    assert c5c_applied[0].evidence["daughter_application_count"] == 1

    # Case B: N_West has NO 'b' (C1 is 'a p a'), so L1_1 has application_count == 0 -> BLOCKING!
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("a", "b", "a"),
                "C2": ("b", "a", "t", "a"),
                "C3": ("b", "o", "k", "a"),
                "C4": ("m", "a", "n", "a"),
            },
            "N_West": {
                "C1": ("a", "p", "a"),
                "C2": ("p", "a", "t", "a"),
                "C3": ("p", "o", "k", "a"),
                "C4": ("m", "a", "n", "a"),
            },
        },
    )
    rep_vac = evaluate_real_run_substance_v2(ws)
    c5c_vac = [
        f
        for f in rep_vac.findings
        if f.check_kind == "chronology_ordering_inconsistency"
        and f.subject_id == "W1/L1_1"
    ]
    assert len(c5c_vac) == 1
    assert c5c_vac[0].severity == "blocking"
    assert c5c_vac[0].evidence["daughter_application_count"] == 0


def test_item1a_check5c_nonzero_witness_violation_remains_blocking() -> None:
    """Empirical witness_count > 0 clade-vs-daughter violations remain severity='blocking'."""
    # Daughter L1 deletes final i (i > Ø / _ #) BEFORE clade palatalization k > tʃ / _ i:
    # L1 retains unshifted 'k' (pak), L2 has shifted 'tʃ' (patʃi), L3 outgroup has 'paki'.
    concept_forms = {
        "C1": {"L1": ("p", "a", "k"), "L2": ("p", "a", "tʃ", "i"), "L3": ("p", "a", "k", "i")},
        "C2": {"L1": ("m", "a", "k"), "L2": ("m", "a", "tʃ", "i"), "L3": ("m", "a", "k", "i")},
        "C3": {"L1": ("t", "a", "n", "a"), "L2": ("t", "a", "n", "a"), "L3": ("t", "a", "n", "a")},
        "C4": {"L1": ("s", "a", "l", "a"), "L2": ("s", "a", "l", "a"), "L3": ("s", "a", "l", "a")},
    }
    ws = _make_workspace(
        "item1a_nonzero",
        ("L1", "L2", "L3"),
        concept_forms,
        newick="((L1,L2)N_West,L3)Root;",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install clade palatalization k > tʃ / _ i on Root->N_West.",
            parent_id="Root",
            child_id="N_West",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Velar palatalization before i.",
                    rule_id="W1",
                    dsl="k > tʃ / _ i",
                ),
            ),
        ),
        ws,
        "edit-w1",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install daughter final-i deletion on N_West->L1.",
            parent_id="N_West",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Final i apocope in L1.",
                    rule_id="L1_1",
                    dsl="i > Ø / _ #",
                ),
            ),
        ),
        ws,
        "edit-l1",
    )
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("p", "a", "k", "i"),
                "C2": ("m", "a", "k", "i"),
                "C3": ("t", "a", "n", "a"),
                "C4": ("s", "a", "l", "a"),
            },
            "N_West": {
                "C1": ("p", "a", "tʃ", "i"),
                "C2": ("m", "a", "tʃ", "i"),
                "C3": ("t", "a", "n", "a"),
                "C4": ("s", "a", "l", "a"),
            },
        },
    )
    rep = evaluate_real_run_substance_v2(ws)
    c5c = [
        f
        for f in rep.findings
        if f.check_kind == "chronology_ordering_inconsistency"
        and f.subject_id == "W1/L1_1"
    ]
    assert len(c5c) == 1
    assert c5c[0].evidence["witness_count"] > 0
    assert c5c[0].severity == "blocking"


# ============================================================================
# 2. Item 3c Tool-Layer Advisory (chronology_tools.py)
# ============================================================================


def test_item3c_vowel_harmony_consonant_context_advisories() -> None:
    """Explicit vowel_harmony or tier='vowel' with consonant context emits segmental-tier advisory."""
    concept_forms = {
        "C1": {"L1": ("p", "i", "r", "uː"), "L2": ("p", "y", "r", "uː")},
        "C2": {"L1": ("p", "e", "t", "o"), "L2": ("p", "ø", "t", "o")},
        "C3": {"L1": ("k", "a", "m", "a"), "L2": ("k", "a", "m", "a")},
    }
    ws = _make_workspace("item3c_test", ("L1", "L2"), concept_forms)

    # 1. workspace_test_sound_law with explicit operation='vowel_harmony' and consonant literal 'r'
    res_vh = workspace_test_sound_law(
        WorkspaceTestSoundLawArgs(
            node_id="L1",
            dsl="i > y / _ r uː",
            operation=ForwardRuleOperation.VOWEL_HARMONY,
        ),
        ws,
        "tsl-vh",
    )
    assert len(res_vh.advisories) == 1
    assert "segmental" in res_vh.advisories[0].lower()

    # 2. workspace_test_sound_law with explicit tier='vowel' and consonant class '$CONSONANT'
    res_tier = workspace_test_sound_law(
        WorkspaceTestSoundLawArgs(
            node_id="L1",
            dsl="i > y / _ $CONSONANT $BACK_VOWEL",
            tier=ProsodicTier.VOWEL,
        ),
        ws,
        "tsl-tier",
    )
    assert len(res_tier.advisories) == 1
    assert "segmental" in res_tier.advisories[0].lower()

    # 3. Pure vowel-harmony rule (no consonant in conditioning env) -> ZERO advisories!
    res_pure = workspace_test_sound_law(
        WorkspaceTestSoundLawArgs(
            node_id="L1",
            dsl="e > ø / _ $ROUND_VOWEL",
            operation=ForwardRuleOperation.VOWEL_HARMONY,
            tier=ProsodicTier.VOWEL,
        ),
        ws,
        "tsl-pure",
    )
    assert res_pure.advisories == ()

    # 4. edit_branch_rules surfaces advisory without crashing replay!
    edit_res = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Test consonant-conditioned vowel rule advisory on edit_branch_rules.",
            parent_id="Root",
            child_id="L2",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Consonant-conditioned rounding accidentally tagged vowel tier.",
                    rule_id="V1",
                    operation="vowel_harmony",
                    tier="vowel",
                    dsl="i > y / _ r uː",
                ),
            ),
        ),
        ws,
        "edit-vh",
    )
    assert edit_res.status == "committed"
    assert len(edit_res.advisories) == 1
    assert "segmental" in edit_res.advisories[0].lower()


# ============================================================================
# 3. Item 4 — Immutable displayed_proto_forms_by_concept & Patch vs Drift
# ============================================================================


def test_item4_immutable_displayed_protos_patch_vs_drift_witness_fallback_and_checkpoint() -> None:
    """displayed_proto_forms_by_concept stays immutable across rebind; patch vs drift counts separate cleanly."""
    concept_forms = {
        "C1": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a"), "L3": ("p", "a", "t", "a")},
        "C2": {"L1": ("k", "a", "n", "a"), "L2": ("g", "a", "n", "a"), "L3": ("k", "a", "n", "a")},
        "C3": {"L1": ("m", "o", "l", "u"), "L2": ("m", "o", "l", "u"), "L3": ("m", "o", "l", "u")},
        "C4": {"L1": ("s", "a", "r", "i"), "L2": ("s", "a", "r", "i"), "L3": ("s", "a", "r", "i")},
    }
    ws = _make_workspace("item4_test", ("L1", "L2", "L3"), concept_forms)

    # Assemble initial h1 on Root with L1 as witness -> C2 = ('k', 'a', 'n', 'a')
    h1_res = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            residue_witness_child_id="L2",
        ),
        ws,
        "asm-h1",
    )
    h1_id = h1_res.hypothesis_id
    h1_rec = ws._node_hypotheses[h1_id]
    assert h1_rec["displayed_proto_forms_by_concept"] == h1_rec["proto_forms_by_concept"]
    assert h1_rec["displayed_proto_forms_by_concept"]["C2"] == ("g", "a", "n", "a")

    # Mutate C2 via mark_borrowing on L2:C2 -> triggers localized rebind on Root!
    # Because L2:C2 is now quarantined, h1 rebounds C2 to ('k', 'a', 'n', 'a'),
    # while displayed_proto_forms_by_concept MUST stay ('g', 'a', 'n', 'a')!
    mark_borrowing(
        ws,
        rationale="Quarantine L2:C2 to trigger localized units-v3 rebind of h1.",
        form_id="F_L2_C2_01",
        status="borrowed",
        donor="EXT_SUBSTRATE",
    )
    assert h1_rec["proto_forms_by_concept"]["C2"] == ("k", "a", "n", "a")
    assert h1_rec["displayed_proto_forms_by_concept"]["C2"] == ("g", "a", "n", "a")

    # Patch h1 with an explicit override on C3 ONLY:
    # - changed_concept_count MUST see BOTH C2 (rebind drift since displayed h1) AND C3 (this patch) == 2!
    # - delta_and_residuals concepts MUST include BOTH C2 and C3 with changed_from_base=True!
    # - changed_by_patch_count MUST isolate ONLY C3 == 1!
    h2_res = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            base_hypothesis_id=h1_id,
            concept_overrides={"C3": ("m", "u", "l", "u")},
        ),
        ws,
        "asm-h2",
    )
    assert h2_res.detail_mode == "delta_and_residuals"
    assert h2_res.legacy_rebound_baseline is False
    assert h2_res.changed_concept_count == 2
    assert h2_res.changed_by_patch_count == 1
    assert h2_res.changed_vs_committed_count is None
    changed_cids = {c.concept_id for c in h2_res.concepts if c.changed_from_base}
    assert changed_cids == {"C2", "C3"}

    # Commit h1 directly -> commit response MUST surface rebound_changed_concepts=['C2']!
    c1_res = commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit rebound h1 to verify post-preview rebind diff reporting.",
            node_id="Root",
            hypothesis_id=h1_id,
        ),
        ws,
        "commit-h1",
    )
    assert c1_res.rebound_changed_concept_count == 1
    assert c1_res.rebound_changed_concepts == ("C2",)

    # Now assemble h3 overriding C1 & C4 -> changed_vs_committed_count == 2!
    h3_res = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            base_hypothesis_id=h1_id,
            concept_overrides={"C1": ("b", "a", "t", "a"), "C4": ("z", "a", "r", "i")},
        ),
        ws,
        "asm-h3",
    )
    assert h3_res.changed_vs_committed_count == 2

    # Checkpoint roundtrip preserves displayed_proto_forms_by_concept; legacy empty {} sets legacy_rebound_baseline=True
    latest_snap, deltas, counters = ws.export_checkpoint_state()
    persisted_hyps, persisted_maps = ws.export_runtime_state()
    assert persisted_hyps[h1_id].displayed_proto_forms_by_concept["C2"] == ("g", "a", "n", "a")
    assert persisted_hyps[h1_id].proto_forms_by_concept["C2"] == ("k", "a", "n", "a")

    ws_restored = FamilyWorkspace.from_checkpoint_state(
        ws.wordlist_input,
        latest_snapshot=latest_snap,
        delta_journal=deltas,
        id_counters=counters,
        stored_node_hypotheses=persisted_hyps,
        units_v3_id_maps=persisted_maps,
    )
    assert ws_restored._node_hypotheses[h1_id]["displayed_proto_forms_by_concept"]["C2"] == (
        "g",
        "a",
        "n",
        "a",
    )

    # Simulate pre-fix legacy checkpoint with empty displayed_proto_forms_by_concept
    legacy_hyps = {
        k: v.model_copy(update={"displayed_proto_forms_by_concept": {}})
        for k, v in persisted_hyps.items()
    }
    ws_legacy = FamilyWorkspace.from_checkpoint_state(
        ws.wordlist_input,
        latest_snapshot=latest_snap,
        delta_journal=deltas,
        id_counters=counters,
        stored_node_hypotheses=legacy_hyps,
        units_v3_id_maps=persisted_maps,
    )
    leg_res = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            base_hypothesis_id=h1_id,
            concept_overrides={"C4": ("z", "a", "r", "i")},
        ),
        ws_legacy,
        "asm-legacy",
    )
    assert leg_res.legacy_rebound_baseline is True
    assert leg_res.changed_concept_count == 1


def test_item4_rebind_witness_fallback_uses_conservatism_not_index_zero() -> None:
    """When old residue_witness_child_id leaves child_ids, _rebind_stored_hypotheses_for_node picks conservative witness."""
    # ERODED (index 0) drops final codas; CONSERVATIVE (index 1) preserves full CVCVC stems.
    concept_forms = {
        "C1": {"ERODED": ("p", "a"), "CONSERVATIVE": ("p", "a", "t", "a", "k"), "SISTER": ("p", "a", "t", "a", "k")},
        "C2": {"ERODED": ("k", "a"), "CONSERVATIVE": ("k", "a", "n", "a", "p"), "SISTER": ("k", "a", "n", "a", "p")},
        "C3": {"ERODED": ("m", "o"), "CONSERVATIVE": ("m", "o", "l", "u", "t"), "SISTER": ("m", "o", "l", "u", "t")},
        "C4": {"ERODED": ("s", "e"), "CONSERVATIVE": ("s", "e", "r", "i", "k"), "SISTER": ("s", "e", "r", "i", "k")},
    }
    ws = _make_workspace("item4_witness_fallback", ("ERODED", "CONSERVATIVE", "SISTER"), concept_forms)
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", residue_witness_child_id="CONSERVATIVE"),
        ws,
        "asm-wf",
    )
    hyp = ws._node_hypotheses[asm.hypothesis_id]
    # Simulate a dissolved/stale witness ID no longer in child_ids
    hyp["residue_witness_child_id"] = "DISSOLVED_CLADE"
    child_ids, cur_map, _, _ = _build_node_units_v3_map(ws, "Root")
    assert child_ids[0] == "ERODED"
    _rebind_stored_hypotheses_for_node(
        ws,
        "Root",
        cur_map,
        cur_map,
        child_ids,
        advance_evidence_revision=True,
    )
    # Must fall back to conservative witness (NOT eroding child_ids[0]!)
    assert hyp["residue_witness_child_id"] != "ERODED"
    assert hyp["residue_witness_child_id"] in {"CONSERVATIVE", "SISTER"}


# ============================================================================
# 4. Item 5b — Non-Circular Stress Gate & Check-4 Unassigned-Leaf-Stress
# ============================================================================


def test_item5b_secondary_stress_and_non_circular_proto_stress_gate() -> None:
    """taxon_has_explicit_stress detects ˈ and ˌ; node_supports_proto_stress is strictly non-circular."""
    concept_forms = {
        "C1": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a"), "L3": ("p", "a", "t", "a"), "L4": ("p", "a", "t", "ˌa")},
        "C2": {"L1": ("k", "a", "n", "a"), "L2": ("k", "a", "n", "a"), "L3": ("k", "a", "n", "a"), "L4": ("k", "a", "n", "ˈa")},
        "C3": {"L1": ("m", "o", "l", "u"), "L2": ("m", "o", "l", "u"), "L3": ("m", "o", "l", "u"), "L4": ("m", "o", "l", "ˈu")},
        "C4": {"L1": ("s", "e", "r", "i"), "L2": ("s", "e", "r", "i"), "L3": ("s", "e", "r", "i"), "L4": ("s", "e", "r", "ˈi")},
    }
    ws = _make_workspace(
        "item5b_gate",
        ("L1", "L2", "L3", "L4"),
        concept_forms,
        newick="((L1,L2)N_West,(L3,L4)N_East)Root;",
    )
    # Secondary stress alone also triggers taxon_has_explicit_stress!
    ws_sec = _make_workspace(
        "item5b_sec",
        ("L1", "L2"),
        {"C1": {"L1": ("p", "a", "t", "ˌa"), "L2": ("p", "a", "t", "a")}},
    )
    assert taxon_has_explicit_stress(ws_sec, "L1") is True
    assert taxon_has_explicit_stress(ws_sec, "L2") is False

    # Only 1 leaf (L4) has stress -> neither N_East nor Root supports proto stress!
    assert node_supports_proto_stress(ws, "N_East") is False
    assert node_supports_proto_stress(ws, "Root") is False

    # Non-circularity: even if N_East has a committed stressed proto-lexicon, gate ignores internal stress!
    _commit_protos(
        ws,
        {"N_East": {"C1": ("p", "a", "t", "ˈa"), "C2": ("k", "a", "n", "ˈa")}},
    )
    assert taxon_has_explicit_stress(ws, "N_East") is True
    assert node_supports_proto_stress(ws, "N_East") is False
    assert node_supports_proto_stress(ws, "Root") is False

    # Pure RHS positional stress assignment (STRESS > final) does NOT trigger proto-stress support!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add pure RHS positional final stress assignment on N_East->L4.",
            parent_id="N_East",
            child_id="L4",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Assign predictable final stress in L4.",
                    rule_id="S1",
                    dsl="STRESS > final",
                ),
            ),
        ),
        ws,
        "edit-s1",
    )
    assert node_supports_proto_stress(ws, "N_East") is False
    assert node_supports_proto_stress(ws, "Root") is False

    # Stress-conditioned rule on LHS/environment DOES trigger condition (c) on ancestors above it!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add stress-conditioned voicing rule on N_East->L4.",
            parent_id="N_East",
            child_id="L4",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Verner-like voicing in unstressed environment.",
                    rule_id="V1",
                    dsl="t > d / $VOWEL _ $VOWEL @unstressed",
                ),
            ),
        ),
        ws,
        "edit-v1",
    )
    assert node_supports_proto_stress(ws, "N_East") is True
    assert node_supports_proto_stress(ws, "Root") is True

    # Condition (b): 1 child stressed (L4) + 1 outgroup leaf stressed (L1) -> True on N_East AND (a) on Root!
    ws_b = _make_workspace(
        "item5b_cond_b",
        ("L1", "L2", "L3", "L4"),
        {
            "C1": {
                "L1": ("p", "ˈa", "t", "a"),
                "L2": ("p", "a", "t", "a"),
                "L3": ("p", "a", "t", "a"),
                "L4": ("p", "a", "t", "ˈa"),
            }
        },
        newick="((L1,L2)N_West,(L3,L4)N_East)Root;",
    )
    assert node_supports_proto_stress(ws_b, "N_East") is True
    assert node_supports_proto_stress(ws_b, "N_West") is True
    assert node_supports_proto_stress(ws_b, "Root") is True


def test_item5b_auto_stress_stripping_agent_preservation_and_check4_unassigned_leaf_stress() -> None:
    """Single-leaf stress is stripped from auto-assembly (preserving agent overrides/claims) and never explodes Check 4."""
    concept_forms = {
        "C1": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a"), "L3": ("p", "a", "t", "a"), "L4": ("f", "a", "t", "ˈa")},
        "C2": {"L1": ("k", "a", "n", "a"), "L2": ("k", "a", "n", "a"), "L3": ("k", "a", "n", "a"), "L4": ("k", "a", "n", "ˈa")},
        "C3": {"L1": ("m", "o", "l", "u"), "L2": ("m", "o", "l", "u"), "L3": ("m", "o", "l", "u"), "L4": ("m", "o", "l", "ˈu")},
        "C4": {"L1": ("s", "e", "r", "i"), "L2": ("s", "e", "r", "i"), "L3": ("s", "e", "r", "i"), "L4": ("s", "e", "r", "ˈi")},
        # Single-child outgroup-corroborated concept under N_East (only L4 + outgroups L1/L2 attest it!)
        "C5": {"L1": ("p", "u", "n", "a"), "L2": ("p", "u", "n", "a"), "L4": ("f", "u", "n", "ˈa")},
    }
    ws = _make_workspace(
        "item5b_check4",
        ("L1", "L2", "L3", "L4"),
        concept_forms,
        newick="((L1,L2)N_West,(L3,L4)N_East)Root;",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install segmental p > f on N_East->L4 (no stress rule).",
            parent_id="N_East",
            child_id="L4",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Labial stop spirantization in L4.",
                    rule_id="R1",
                    dsl="p > f / _",
                ),
            ),
        ),
        ws,
        "edit-r1",
    )

    assert node_supports_proto_stress(ws, "N_East") is False

    # Auto-assembly using L4 as residue_witness MUST strip stress marks from all auto-assembled forms,
    # including C5 recovered via single-child outgroup-corroborated rule pre-image!
    asm_auto = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="N_East",
            residue_witness_child_id="L4",
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-auto",
    )
    auto_protos = ws._node_hypotheses[asm_auto.hypothesis_id]["proto_forms_by_concept"]
    assert "C5" in auto_protos
    for cid, segs in auto_protos.items():
        assert not any("ˈ" in tok or "ˌ" in tok for tok in segs), f"Leaked stress on {cid}: {segs}"
    assert auto_protos["C5"] == ("p", "u", "n", "a")

    # Agent-supplied stress in shared_claims AND concept_overrides MUST be preserved!
    from cognate_reconstruction.alignment.correspondence_sets import build_correspondence_sets

    ne_children, ne_map, _, _ = _build_node_units_v3_map(ws, "N_East")
    ne_inv = build_correspondence_sets(ne_map, node_ids=ne_children)
    ne_pats = ne_inv.recurrence_patterns if ne_inv.recurrence_patterns else ne_inv.sets
    stressed_a_pat = next(p.set_id for p in ne_pats if p.segments == ("a", "ˈa"))
    asm_claim_stress = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="N_East",
            shared_claims=(
                WorkspaceSharedClaimSpec(
                    pattern_id=stressed_a_pat,
                    rationale="Agent explicitly posits stressed *ˈa for pattern ('a', 'ˈa').",
                    proto_segment="ˈa",
                ),
            ),
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-claim-stress",
    )
    claim_protos = ws._node_hypotheses[asm_claim_stress.hypothesis_id]["proto_forms_by_concept"]
    assert claim_protos["C2"] == ("k", "a", "n", "ˈa")

    asm_override = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="N_East",
            concept_overrides={"C2": ("k", "a", "n", "ˈa")},
            detail=AssemblyDetail.FULL,
        ),
        ws,
        "asm-ovr",
    )
    assert ws._node_hypotheses[asm_override.hypothesis_id]["proto_forms_by_concept"]["C2"] == (
        "k",
        "a",
        "n",
        "ˈa",
    )

    # Commit unstressed protos at Root, N_West, and N_East (no stress rule on N_East->L4).
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("k", "a", "n", "a"),
                "C3": ("m", "o", "l", "u"),
                "C4": ("s", "e", "r", "i"),
                "C5": ("p", "u", "n", "a"),
            },
            "N_West": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("k", "a", "n", "a"),
                "C3": ("m", "o", "l", "u"),
                "C4": ("s", "e", "r", "i"),
                "C5": ("p", "u", "n", "a"),
            },
            "N_East": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("k", "a", "n", "a"),
                "C3": ("m", "o", "l", "u"),
                "C4": ("s", "e", "r", "i"),
                "C5": ("p", "u", "n", "a"),
            },
        },
    )

    br = verify_branch_derivation(ws, "N_East", "L4", failures_only=False)
    assert br.evaluated_concept_count == 5
    assert br.exact_match_count == 0
    assert br.stress_only_residual_count == 5
    assert br.segmental_exact_match_rate == pytest.approx(1.0)
    assert br.segmental_mean_feature_ned == pytest.approx(0.0)
    assert any("unassigned_leaf_stress:" in adv for adv in br.advisories)

    # R07 Check 4 passes with 0 blocking defects, emitting an advisory note for unassigned leaf stress!
    rep = evaluate_real_run_substance_v2(ws)
    assert rep.passed is True
    assert rep.blocking_count == 0
    stress_advs = [
        f for f in rep.findings if f.subject_id == "unassigned_leaf_stress:N_East->L4"
    ]
    assert len(stress_advs) == 1
    assert stress_advs[0].severity == "advisory"

    # Wrong-syllable stress (installing STRESS > initial on final-stressed L4) MUST still block!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install conflicting STRESS > initial rule on N_East->L4.",
            parent_id="N_East",
            child_id="L4",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Wrong initial stress policy.",
                    rule_id="S_BAD",
                    dsl="STRESS > initial",
                ),
            ),
        ),
        ws,
        "edit-sbad",
    )
    br_wrong = verify_branch_derivation(ws, "N_East", "L4")
    assert br_wrong.stress_only_residual_count == 0
    rep_wrong = evaluate_real_run_substance_v2(ws)
    assert rep_wrong.passed is False
    assert any(
        f.check_kind == "forward_cascade_residual_mismatch"
        and f.severity == "blocking"
        and f.edge_key == "N_East->L4"
        for f in rep_wrong.findings
    )


# ============================================================================
# 5. Item 6 — Provenance Dominant Cluster, Cross-Subtree Retention, Lex-Repl
# ============================================================================


def test_item6_1_provenance_and_affinity_tier_dominant_cluster() -> None:
    """_dominant_cluster_for_internal_child honors source_cluster_by_concept and affinity_tier + proj_ned."""
    # 5 leaves under N_Sub: L1 retains 'pata' (with rule p>f -> 'fata'), while L2..L5 innovated 'kumo'!
    concept_forms = {
        "C1": {
            "L1": ("f", "a", "t", "a"),
            "L2": ("k", "u", "m", "o"),
            "L3": ("k", "u", "m", "o"),
            "L4": ("k", "u", "m", "o"),
            "L5": ("k", "u", "m", "o"),
            "L6": ("p", "a", "t", "a"),
        }
    }
    ws = _make_workspace(
        "item6_1_test",
        ("L1", "L2", "L3", "L4", "L5", "L6"),
        concept_forms,
        newick="((L1,L2,L3,L4,L5)N_Sub,L6)Root;",
        cognate_clusters={
            "C1": ("F_L1_C1_01", "F_L6_C1_01"),
        },
    )
    # Add innovation cluster for L2..L5 explicitly so both clusters exist in snap.cognate_clusters
    edit_cognate_clusters(
        ws,
        rationale="Group L2..L5 shared lexical innovation 'kumo' into one cognate cluster.",
        concept_id="C1",
        action="merge_forms",
        form_ids=("F_L2_C1_01", "F_L3_C1_01", "F_L4_C1_01", "F_L5_C1_01"),
    )
    snap = ws.current_snapshot
    cg_ret = next(cg_id for cg_id, cg in snap.cognate_clusters.items() if "F_L1_C1_01" in cg.form_ids)
    cg_inn = next(cg_id for cg_id, cg in snap.cognate_clusters.items() if "F_L2_C1_01" in cg.form_ids)
    assert cg_ret != cg_inn

    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install p > f on N_Sub->L1 so *pata projects exactly to 'fata'.",
            parent_id="N_Sub",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Labial spirantization in L1.",
                    rule_id="R1",
                    dsl="p > f / _",
                ),
            ),
        ),
        ws,
        "edit-r1",
    )

    # 1. Fallback heuristic (empty source_cluster_by_concept): N_Sub proto is ('p','a','t','a').
    #    Projecting *pata -> 'fata' gives proj_ned = 0.0 (affinity_tier=2) vs 'kumo' (NED > 0.40, tier=0)!
    #    1-leaf retention MUST beat 4-leaf innovation!
    _commit_protos(ws, {"N_Sub": {"C1": ("p", "a", "t", "a")}})
    assert _dominant_cluster_for_internal_child(ws, "N_Sub", "C1") == cg_ret

    # 2. Provenance-first: explicit source_cluster_by_concept returns directly without heuristic.
    _commit_protos(
        ws,
        {"N_Sub": {"C1": ("k", "u", "m", "o")}},
        source_clusters_by_node={"N_Sub": {"C1": cg_inn}},
    )
    assert _dominant_cluster_for_internal_child(ws, "N_Sub", "C1") == cg_inn


def test_item6_2_and_6_3a_cross_subtree_retention_single_lexeme_root_suppletion_and_finalize() -> None:
    """Case A >=2-branch retention, Case B single-lexeme Root, suppletion guard, and finalize missing advisory."""
    # Tree: ((L1,L2,L3)N1, (L4,L5,L6)N2)Root
    # - C_CORE: pan-family cognate 'mana'
    # - C_CASE_A: L1 ('fata', p>f) & L4 ('pada', t>d) retain ancestral *pata across N1 & N2,
    #             while N1 committed innovation 'kumo' (L2,L3) and N2 committed 'seli' (L5,L6)!
    # - C_CASE_B: Only L1 attests 'fapa' (p>f -> *papa); L2..L6 missing or marked borrowed!
    # - C_SUPPL: L1='tako', L4='nemi' (2 competing singleton clusters, 0 cross-branch overlap) -> MISSING!
    concept_forms = {
        "C_CORE": {t: ("m", "a", "n", "a") for t in ("L1", "L2", "L3", "L4", "L5", "L6")},
        "C_CORE2": {t: ("s", "a", "l", "a") for t in ("L1", "L2", "L3", "L4", "L5", "L6")},
        "C_CORE3": {t: ("r", "a", "n", "u") for t in ("L1", "L2", "L3", "L4", "L5", "L6")},
        "C_CORE4": {t: ("n", "a", "l", "a") for t in ("L1", "L2", "L3", "L4", "L5", "L6")},
        "C_CORE5": {t: ("r", "o", "m", "a") for t in ("L1", "L2", "L3", "L4", "L5", "L6")},
        "C_CORE6": {
            "L1": ("f", "a", "k", "a"),
            "L2": ("p", "a", "k", "a"),
            "L3": ("p", "a", "k", "a"),
            "L4": ("p", "a", "k", "a"),
            "L5": ("p", "a", "k", "a"),
            "L6": ("p", "a", "k", "a"),
        },
        "C_CORE7": {
            "L1": ("m", "a", "t", "a"),
            "L2": ("m", "a", "t", "a"),
            "L3": ("m", "a", "t", "a"),
            "L4": ("m", "a", "d", "a"),
            "L5": ("m", "a", "t", "a"),
            "L6": ("m", "a", "t", "a"),
        },
        "C_CASE_A": {
            "L1": ("f", "a", "t", "a"),
            "L2": ("k", "u", "m", "o", "r", "i", "n"),
            "L3": ("k", "u", "m", "o", "r", "i", "n"),
            "L4": ("p", "a", "d", "a"),
            "L5": ("s", "e", "l", "i", "m", "a", "n"),
            "L6": ("s", "e", "l", "i", "m", "a", "n"),
        },
        "C_CASE_B": {
            "L1": ("f", "a", "l", "a"),
            "L4": ("z", "o", "r", "u"),  # will be marked borrowed!
        },
        "C_SUPPL": {
            "L1": ("t", "a", "k", "o"),
            "L4": ("n", "e", "m", "i"),
        },
    }
    ws = _make_workspace(
        "item6_2_test",
        ("L1", "L2", "L3", "L4", "L5", "L6"),
        concept_forms,
        newick="((L1,L2,L3)N1,(L4,L5,L6)N2)Root;",
    )
    # Unify ancestral retention cluster C_CASE_A across L1 and L4
    edit_cognate_clusters(
        ws,
        rationale="Link retained reflexes F_L1_C_CASE_A_01 and F_L4_C_CASE_A_01 across N1 and N2.",
        concept_id="C_CASE_A",
        action="merge_forms",
        form_ids=("F_L1_C_CASE_A_01", "F_L4_C_CASE_A_01"),
    )
    # Mark L4's C_CASE_B form as borrowed so only 1 native cluster remains family-wide!
    mark_borrowing(
        ws,
        rationale="Quarantine L4 external loan in C_CASE_B leaving single native lexeme in L1.",
        form_id="F_L4_C_CASE_B_01",
        status="borrowed",
        donor="EXT_SUBSTRATE",
    )
    # Install branch rules: N1->L1 (p>f), N2->L4 (t>d)
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install p > f on N1->L1.",
            parent_id="N1",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Labial spirantization in L1.", rule_id="R_L1", dsl="p > f / _"),
            ),
        ),
        ws,
        "edit-l1",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install t > d on N2->L4.",
            parent_id="N2",
            child_id="L4",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Intervocalic voicing in L4.", rule_id="R_L4", dsl="t > d / $VOWEL _ $VOWEL"),
            ),
        ),
        ws,
        "edit-l4",
    )
    # Commit N1 (with innovation 'kumo' on C_CASE_A) and N2 (with innovation 'seli' on C_CASE_A)
    snap = ws.current_snapshot
    cg_n1_a = next(cid for cid, cg in snap.cognate_clusters.items() if "F_L2_C_CASE_A_01" in cg.form_ids)
    cg_n2_a = next(cid for cid, cg in snap.cognate_clusters.items() if "F_L5_C_CASE_A_01" in cg.form_ids)
    cg_anc_a = next(cid for cid, cg in snap.cognate_clusters.items() if "F_L1_C_CASE_A_01" in cg.form_ids)
    _commit_protos(
        ws,
        {
            "N1": {
                "C_CORE": ("m", "a", "n", "a"),
                "C_CORE2": ("s", "a", "l", "a"),
                "C_CORE3": ("r", "a", "n", "u"),
                "C_CORE4": ("n", "a", "l", "a"),
                "C_CORE5": ("r", "o", "m", "a"),
                "C_CORE6": ("p", "a", "k", "a"),
                "C_CORE7": ("m", "a", "t", "a"),
                "C_CASE_A": ("k", "u", "m", "o", "r", "i", "n"),
            },
            "N2": {
                "C_CORE": ("m", "a", "n", "a"),
                "C_CORE2": ("s", "a", "l", "a"),
                "C_CORE3": ("r", "a", "n", "u"),
                "C_CORE4": ("n", "a", "l", "a"),
                "C_CORE5": ("r", "o", "m", "a"),
                "C_CORE6": ("p", "a", "k", "a"),
                "C_CORE7": ("m", "a", "t", "a"),
                "C_CASE_A": ("s", "e", "l", "i", "m", "a", "n"),
            },
        },
        source_clusters_by_node={"N1": {"C_CASE_A": cg_n1_a}, "N2": {"C_CASE_A": cg_n2_a}},
    )

    # Assemble Root!
    root_asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", detail=AssemblyDetail.FULL),
        ws,
        "asm-root",
    )
    root_hyp = ws._node_hypotheses[root_asm.hypothesis_id]
    root_protos = root_hyp["proto_forms_by_concept"]

    # Case A recovered *pata at Root with exact source_cluster provenance!
    assert root_protos["C_CASE_A"] == ("p", "a", "t", "a")
    assert root_hyp["source_cluster_by_concept"]["C_CASE_A"] == cg_anc_a

    # Case B recovered *pala at Root via rule pre-image inversion from single native cluster!
    assert root_protos["C_CASE_B"] == ("p", "a", "l", "a")

    # Suppletion guard: C_SUPPL MUST NOT be fabricated and MUST appear in missing_concept_ids!
    assert "C_SUPPL" not in root_protos
    assert root_asm.target_concept_count == 10
    assert root_asm.missing_concept_ids == ("C_SUPPL",)

    # Commit Root and check lexical-replacement exclusion on Root->N1 and Root->N2!
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Root proto-lexicon with Case A & B recovered concepts.",
            node_id="Root",
            hypothesis_id=root_asm.hypothesis_id,
        ),
        ws,
        "commit-root",
    )
    br_n1 = verify_branch_derivation(ws, "Root", "N1", failures_only=False)
    assert br_n1.excluded_lexical_replacement_count == 1
    assert br_n1.exact_match_rate == pytest.approx(1.0)

    # Finalize reconstruction: succeeds with non-blocking advisory listing missing_concept_ids!
    ctx = FamilySessionContext(ws, thresholds=compute_compaction_thresholds())
    fin = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="Finalize family reconstruction verifying missing_concept_ids advisory at Root."
        ),
        ctx,
        "fin-1",
    )
    assert fin.accepted is True
    missing_advs = [f for f in fin.advisory_warnings if f.subject_id == "missing_root_concepts"]
    assert len(missing_advs) == 1
    assert missing_advs[0].evidence["missing_concept_ids"] == ["C_SUPPL"]


def test_item6_2_lexical_replacement_antigaming_guard() -> None:
    """Anti-gaming guard: lexical replacements are NOT excluded if < 3 shared-cognate concepts remain."""
    concept_forms = {
        "C1": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a"), "L3": ("p", "a", "t", "a")},
        "C2": {"L1": ("k", "a", "n", "a"), "L2": ("k", "a", "n", "a"), "L3": ("k", "a", "n", "a")},
        "C3": {
            "L1": ("z", "u", "m", "o", "r", "i", "n"),
            "L2": ("z", "u", "m", "o", "r", "i", "n"),
            "L3": ("m", "a", "l", "i"),
        },
        "C4": {
            "L1": ("q", "o", "r", "u", "t", "a", "n"),
            "L2": ("q", "o", "r", "u", "t", "a", "n"),
            "L3": ("s", "e", "r", "i"),
        },
    }
    ws = _make_workspace(
        "item6_antigaming",
        ("L1", "L2", "L3"),
        concept_forms,
        newick="((L1,L2)N1,L3)Root;",
    )
    snap = ws.current_snapshot
    cg_n1_c3 = next(cid for cid, cg in snap.cognate_clusters.items() if "F_L1_C3_01" in cg.form_ids)
    cg_r_c3 = next(cid for cid, cg in snap.cognate_clusters.items() if "F_L3_C3_01" in cg.form_ids)
    cg_n1_c4 = next(cid for cid, cg in snap.cognate_clusters.items() if "F_L1_C4_01" in cg.form_ids)
    cg_r_c4 = next(cid for cid, cg in snap.cognate_clusters.items() if "F_L3_C4_01" in cg.form_ids)

    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("k", "a", "n", "a"),
                "C3": ("m", "a", "l", "i"),
                "C4": ("s", "e", "r", "i"),
            },
            "N1": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("k", "a", "n", "a"),
                "C3": ("z", "u", "m", "o", "r", "i", "n"),
                "C4": ("q", "o", "r", "u", "t", "a", "n"),
            },
        },
        source_clusters_by_node={
            "Root": {"C3": cg_r_c3, "C4": cg_r_c4},
            "N1": {"C3": cg_n1_c3, "C4": cg_n1_c4},
        },
    )
    # Only 2 shared-cognate concepts (C1, C2) remain (< 3) -> MUST NOT exclude C3/C4!
    br = verify_branch_derivation(ws, "Root", "N1", failures_only=False)
    assert br.excluded_lexical_replacement_count == 0
    assert br.evaluated_concept_count == 4
    assert br.exact_match_count == 2


# ============================================================================
# 6. Item 8 — Clade-Level Borrowings (recipient_node_id, stratum, 6b, cognacy)
# ============================================================================


def _build_clade_loan_workspace() -> FamilyWorkspace:
    """Tree: ((L1,L2)N_West, ((L3,L4)N_Sub, L5)N_East)Root.

    - C1..C4: pan-family inherited words (all 'pata', 'kana', 'molu', 'seri').
    - C_LOAN: Root/N_West(L2)/N_East(L5) have native 'tala'; L1 (donor, regular under N_West!)
      has 'iʒiː'; subclade N_Sub (L3, L4) borrowed '*iʒiː' from L1 and underwent N_Sub->L3/L4 rule iː > i!
    - C_REPL: native subclade lexical replacement in N_Sub (L3='kumo', L4='kumo'), Root/others='napa', NO donor!
    """
    concept_forms = {
        "C1": {t: ("p", "a", "t", "a") for t in ("L1", "L2", "L3", "L4", "L5")},
        "C2": {t: ("k", "a", "n", "a") for t in ("L1", "L2", "L3", "L4", "L5")},
        "C3": {t: ("m", "o", "l", "u") for t in ("L1", "L2", "L3", "L4", "L5")},
        "C4": {t: ("s", "e", "r", "i") for t in ("L1", "L2", "L3", "L4", "L5")},
        "C5": {t: ("r", "o", "m", "a") for t in ("L1", "L2", "L3", "L4", "L5")},
        "C6": {t: ("l", "u", "n", "a") for t in ("L1", "L2", "L3", "L4", "L5")},
        "C7": {t: ("m", "e", "r", "a") for t in ("L1", "L2", "L3", "L4", "L5")},
        "C8": {t: ("s", "o", "l", "a") for t in ("L1", "L2", "L3", "L4", "L5")},
        "C_LOAN": {
            "L1": ("i", "ʒ", "iː"),
            "L2": ("t", "a", "l", "a"),
            "L3": ("i", "ʒ", "i"),
            "L4": ("i", "ʒ", "i"),
            "L5": ("t", "a", "l", "a"),
        },
        "C_REPL": {
            "L1": ("n", "a", "p", "a"),
            "L2": ("n", "a", "p", "a"),
            "L3": ("k", "u", "m", "o"),
            "L4": ("k", "u", "m", "o"),
            "L5": ("n", "a", "p", "a"),
        },
    }
    ws = _make_workspace(
        "item8_clade_loan",
        ("L1", "L2", "L3", "L4", "L5"),
        concept_forms,
        newick="((L1,L2)N_West,((L3,L4)N_Sub,L5)N_East)Root;",
    )
    # Ensure L1, L3, L4 share a disjunct cluster for C_LOAN (classic clade-loan bootstrap artifact!)
    edit_cognate_clusters(
        ws,
        rationale="Cluster L1 donor with N_Sub co-recipients L3 and L4 on C_LOAN.",
        concept_id="C_LOAN",
        action="merge_forms",
        form_ids=("F_L1_C_LOAN_01", "F_L3_C_LOAN_01", "F_L4_C_LOAN_01"),
    )
    # Add regular shortening rule iː > i on N_Sub->L3 and N_Sub->L4
    for ch, rid in (("L3", "S_L3"), ("L4", "S_L4")):
        edit_branch_rules(
            EditBranchRulesArgs(
                rationale=f"Vowel shortening iː > i on N_Sub->{ch}.",
                parent_id="N_Sub",
                child_id=ch,
                action="batch_set",
                rules=(
                    OrderedSoundRuleSpec(
                        rationale="Long vowel shortening.",
                        rule_id=rid,
                        dsl="iː > i / _",
                    ),
                ),
            ),
            ws,
            f"edit-{ch}",
        )
    # Commit protos: N_West has 'iʒiː' (so L1 derives regularly from parent N_West!),
    # Root & N_East have native 'tala' & 'napa'; N_Sub has borrowed 'iʒiː' & native replacement 'kumo'.
    _commit_protos(
        ws,
        {
            "Root": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("k", "a", "n", "a"),
                "C3": ("m", "o", "l", "u"),
                "C4": ("s", "e", "r", "i"),
                "C5": ("r", "o", "m", "a"),
                "C6": ("l", "u", "n", "a"),
                "C7": ("m", "e", "r", "a"),
                "C8": ("s", "o", "l", "a"),
                "C_LOAN": ("t", "a", "l", "a"),
                "C_REPL": ("n", "a", "p", "a"),
            },
            "N_West": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("k", "a", "n", "a"),
                "C3": ("m", "o", "l", "u"),
                "C4": ("s", "e", "r", "i"),
                "C5": ("r", "o", "m", "a"),
                "C6": ("l", "u", "n", "a"),
                "C7": ("m", "e", "r", "a"),
                "C8": ("s", "o", "l", "a"),
                "C_LOAN": ("i", "ʒ", "iː"),
                "C_REPL": ("n", "a", "p", "a"),
            },
            "N_East": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("k", "a", "n", "a"),
                "C3": ("m", "o", "l", "u"),
                "C4": ("s", "e", "r", "i"),
                "C5": ("r", "o", "m", "a"),
                "C6": ("l", "u", "n", "a"),
                "C7": ("m", "e", "r", "a"),
                "C8": ("s", "o", "l", "a"),
                "C_LOAN": ("t", "a", "l", "a"),
                "C_REPL": ("n", "a", "p", "a"),
            },
            "N_Sub": {
                "C1": ("p", "a", "t", "a"),
                "C2": ("k", "a", "n", "a"),
                "C3": ("m", "o", "l", "u"),
                "C4": ("s", "e", "r", "i"),
                "C5": ("r", "o", "m", "a"),
                "C6": ("l", "u", "n", "a"),
                "C7": ("m", "e", "r", "a"),
                "C8": ("s", "o", "l", "a"),
                "C_LOAN": ("i", "ʒ", "iː"),
                "C_REPL": ("k", "u", "m", "o"),
            },
        },
    )
    return ws


def test_item8_check_loan_stratum_and_inspect_cognate_candidates_direction_guard() -> None:
    """check_loan_stratum and inspect_cognate_candidates detect clade loan N_Sub, reject native replacement, and protect donor L1."""
    ws = _build_clade_loan_workspace()

    # 1. check_loan_stratum on F_L3_C_LOAN_01 walks past N_Sub to N_East/Root and infers recipient_clade='N_Sub'!
    stratum_loan = check_loan_stratum_tool(
        CheckLoanStratumArgs(form_id="F_L3_C_LOAN_01"),
        ws,
        "cls-loan",
    )
    assert stratum_loan.inherited_feature_ned is not None
    assert stratum_loan.inherited_feature_ned >= 0.25
    assert stratum_loan.inferred_recipient_clade == "N_Sub"
    assert set(stratum_loan.co_recipient_form_ids) == {"F_L3_C_LOAN_01", "F_L4_C_LOAN_01"}
    assert stratum_loan.suggested_donor in {"L1", "N_West"}

    # 2. check_loan_stratum on native subclade lexical replacement C_REPL MUST NOT infer a clade loan!
    stratum_repl = check_loan_stratum(ws, form_id="F_L3_C_REPL_01")
    assert stratum_repl.inferred_recipient_clade is None
    assert stratum_repl.co_recipient_form_ids == ()

    # 3. inspect_cognate_candidates: detects N_Sub clade loan AND protects 1-leaf regular donor L1!
    scan = inspect_cognate_candidates(ws, concept_ids=("C_LOAN", "C_REPL"))
    loan_outliers = [o for o in scan.cluster_outliers if o.concept_id == "C_LOAN"]
    # Must NOT accuse 1-leaf donor L1!
    assert all(o.taxon_id != "L1" for o in loan_outliers)
    clade_hits = [o for o in loan_outliers if o.inferred_recipient_clade == "N_Sub"]
    assert len(clade_hits) == 1
    assert set(clade_hits[0].co_recipient_form_ids) == {"F_L3_C_LOAN_01", "F_L4_C_LOAN_01"}
    assert clade_hits[0].recommended_action == "check_loan_stratum"


def test_item8_mark_borrowing_clade_propagation_subtree_scoping_and_check6b() -> None:
    """Clade-level mark_borrowing validates, auto-propagates sisters, scopes visibility, and clears R07 Check 6b."""
    ws = _build_clade_loan_workspace()

    # Validation guards on recipient_node_id
    with pytest.raises(ToolInputError):
        mark_borrowing(
            ws,
            rationale="Invalid Root recipient clade should be rejected.",
            form_id="F_L3_C_LOAN_01",
            donor="L1",
            recipient_node_id="Root",
        )
    with pytest.raises(ToolInputError):
        mark_borrowing(
            ws,
            rationale="Non-ancestor clade N_West should be rejected for L3.",
            form_id="F_L3_C_LOAN_01",
            donor="L1",
            recipient_node_id="N_West",
        )
    with pytest.raises(ToolInputError):
        mark_borrowing(
            ws,
            rationale="Descendant donor L4 inside recipient clade N_Sub should be rejected.",
            form_id="F_L3_C_LOAN_01",
            donor="L4",
            recipient_node_id="N_Sub",
        )
    with pytest.raises(ToolInputError):
        mark_borrowing(
            ws,
            rationale="Ancestor donor N_East above recipient clade N_Sub should be rejected.",
            form_id="F_L3_C_LOAN_01",
            donor="N_East",
            recipient_node_id="N_Sub",
        )

    # Valid clade-level mark_borrowing -> auto-propagates to sister F_L4_C_LOAN_01!
    mb_res = mark_borrowing_tool(
        MarkBorrowingArgs(
            rationale="Loan *iʒiː entered N_East->N_Sub from L1 and co-inherited by L3 and L4.",
            form_id="F_L3_C_LOAN_01",
            status="borrowed",
            donor="L1",
            recipient_node_id="N_Sub",
        ),
        ws,
        "mb-clade",
    )
    assert mb_res.recipient_node_id == "N_Sub"
    assert mb_res.propagated_sister_form_ids == ("F_L4_C_LOAN_01",)
    snap = ws.current_snapshot
    assert snap.borrowings["F_L3_C_LOAN_01"].recipient_node_id == "N_Sub"
    assert snap.borrowings["F_L4_C_LOAN_01"].recipient_node_id == "N_Sub"
    assert snap.borrowings["F_L4_C_LOAN_01"].donor == "L1"

    # Subtree-scoped active-form resolution:
    # - Inside N_Sub (observer='N_Sub' or 'L3'): C_LOAN is INCLUDED!
    l3_in_sub, exc_in = resolve_leaf_active_forms(
        ws, "L3", exclude_borrowed=True, observer_node_id="N_Sub"
    )
    assert "C_LOAN" in l3_in_sub
    assert exc_in == 0

    # - Above N_Sub (observer='N_East', 'Root', or None): C_LOAN is EXCLUDED!
    l3_above, exc_above = resolve_leaf_active_forms(
        ws, "L3", exclude_borrowed=True, observer_node_id="N_East"
    )
    assert "C_LOAN" not in l3_above
    assert exc_above == 1

    # - N_Sub proto-form itself: INCLUDED at observer='N_Sub', EXCLUDED at observer='N_East'!
    sub_at_sub, sub_exc_in = resolve_node_forms(ws, "N_Sub", observer_node_id="N_Sub")
    assert "C_LOAN" in sub_at_sub
    assert sub_exc_in == 0
    sub_at_east, sub_exc_out = resolve_node_forms(ws, "N_Sub", observer_node_id="N_East")
    assert "C_LOAN" not in sub_at_east
    assert sub_exc_out == 1

    # - Assembly at N_Sub STILL assembles C_LOAN!
    asm_sub = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="N_Sub", detail=AssemblyDetail.FULL),
        ws,
        "asm-sub",
    )
    assert "C_LOAN" in ws._node_hypotheses[asm_sub.hypothesis_id]["proto_forms_by_concept"]

    # - verify_branch_derivation(N_Sub, L3) verifies C_LOAN (iː > i applied -> exact match!)
    br_sub_l3 = verify_branch_derivation(ws, "N_Sub", "L3", failures_only=False)
    assert br_sub_l3.excluded_borrowed_count == 0
    assert any(e.concept_id == "C_LOAN" and e.exact_match for e in br_sub_l3.entries)

    # - verify_branch_derivation(N_East, N_Sub) EXCLUDES C_LOAN (entered on N_East->N_Sub!)
    br_east_sub = verify_branch_derivation(ws, "N_East", "N_Sub", failures_only=False)
    assert br_east_sub.excluded_borrowed_count == 1
    assert all(e.concept_id != "C_LOAN" for e in br_east_sub.entries)

    # - verify_family_derivation(ws) excludes C_LOAN at Root->...->L3/L4 while verifying N_Sub->L3/L4!
    fam = verify_family_derivation(ws, failures_only=False)
    assert fam.excluded_borrowed_count == 2
    assert all(
        not (a.concept_id == "C_LOAN" and a.leaf_id in {"L3", "L4"})
        for a in fam.leaf_attributions
    )

    # - R07 Check 6b walks strictly ABOVE N_Sub -> ZERO false Check 6b findings on F_L3/F_L4!
    rep = evaluate_real_run_substance_v2(ws)
    c6b = [
        f
        for f in rep.findings
        if f.check_kind == "unsupported_or_ignored_loan_quarantine"
        and f.subject_id in {"F_L3_C_LOAN_01", "F_L4_C_LOAN_01"}
    ]
    assert c6b == []

    # Also test donor="?" with recipient_node_id=None when ALL leaves under N_Sub are borrowed:
    # Check 6b STILL walks past N_Sub (all attested descendants borrowed) to N_East/Root -> no false blocker!
    mark_borrowing(
        ws,
        rationale="Clear recipient_node_id on F_L3 to test all-descendants-borrowed Check 6b skip.",
        form_id="F_L3_C_LOAN_01",
        status="borrowed",
        donor="?",
        recipient_node_id=None,
    )
    mark_borrowing(
        ws,
        rationale="Clear recipient_node_id on F_L4 to test all-descendants-borrowed Check 6b skip.",
        form_id="F_L4_C_LOAN_01",
        status="borrowed",
        donor="?",
        recipient_node_id=None,
    )
    rep_all_b = evaluate_real_run_substance_v2(ws)
    c6b_all_b = [
        f
        for f in rep_all_b.findings
        if f.check_kind == "unsupported_or_ignored_loan_quarantine"
        and f.subject_id in {"F_L3_C_LOAN_01", "F_L4_C_LOAN_01"}
    ]
    assert c6b_all_b == []


# ============================================================================
# 7. Item 9a-chronology — Reconcile Borrowing after_rule / before_rule
# ============================================================================


def test_item9a_edit_branch_rules_reconciles_borrowing_refs_on_replace_remove_and_batch_set() -> None:
    """edit_branch_rules reconciles after_rule/before_rule across replace, remove (incl. cross-edge), and batch_set."""
    concept_forms = {
        "C1": {"L1": ("f", "a", "d", "a"), "L2": ("p", "a", "t", "a"), "L3": ("p", "a", "t", "a")},
        "C2": {"L1": ("k", "o", "z", "u"), "L2": ("m", "a", "n", "a"), "L3": ("m", "a", "n", "a")},
        "C3": {"L1": ("s", "e", "r", "i"), "L2": ("s", "e", "r", "i"), "L3": ("s", "e", "r", "i")},
    }
    ws = _make_workspace(
        "item9a_test",
        ("L1", "L2", "L3"),
        concept_forms,
        newick="((L1,L2)N_West,L3)Root;",
    )
    # Install upstream clade rule U1 on Root->N_West, and 3 rules R1, R2, R3 on N_West->L1.
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install upstream trunk rule U1 on Root->N_West.",
            parent_id="Root",
            child_id="N_West",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Upstream nasal assimilation.", rule_id="U1", dsl="n > ŋ / _ k"),
            ),
        ),
        ws,
        "edit-u1",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install ordered rules R1, R2, R3 on N_West->L1.",
            parent_id="N_West",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Labial lenition.", rule_id="R1", dsl="p > f / _"),
                OrderedSoundRuleSpec(rationale="Intervocalic voicing.", rule_id="R2", dsl="t > d / $VOWEL _ $VOWEL"),
                OrderedSoundRuleSpec(rationale="Velar fronting.", rule_id="R3", dsl="k > c / _ i"),
            ),
        ),
        ws,
        "edit-r123",
    )
    # Anchor borrowing b1 on F_L1_C2_01 with after_rule='R1', before_rule='R2'
    mark_borrowing(
        ws,
        rationale="Bracket loan F_L1_C2_01 between R1 and R2.",
        form_id="F_L1_C2_01",
        status="borrowed",
        donor="?",
        after_rule="R1",
        before_rule="R2",
    )

    # 1. replace: R2 -> R2B directly remaps before_rule 'R2' -> 'R2B'!
    res_rep = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Replace R2 with renamed R2B in the same chronological slot.",
            parent_id="N_West",
            child_id="L1",
            action="replace",
            target_rule_id="R2",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Intervocalic coronal voicing (renamed).",
                    rule_id="R2B",
                    dsl="t > d / $VOWEL _ $VOWEL",
                ),
            ),
        ),
        ws,
        "edit-rep",
    )
    b_after_rep = ws.current_snapshot.borrowings["F_L1_C2_01"]
    assert b_after_rep.after_rule == "R1"
    assert b_after_rep.before_rule == "R2B"
    assert len(res_rep.reconciled_borrowing_refs) == 1
    assert "R2->R2B" in res_rep.reconciled_borrowing_refs[0]

    # 2. remove R2B: widens before_rule forward to surviving neighbor 'R3'!
    res_rem1 = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Remove R2B and verify before_rule widens to R3.",
            parent_id="N_West",
            child_id="L1",
            action="remove",
            target_rule_id="R2B",
        ),
        ws,
        "edit-rem1",
    )
    b_after_rem1 = ws.current_snapshot.borrowings["F_L1_C2_01"]
    assert b_after_rem1.after_rule == "R1"
    assert b_after_rem1.before_rule == "R3"
    assert any("R2B->R3" in ref for ref in res_rem1.reconciled_borrowing_refs)

    # 3. remove R1 (first rule on N_West->L1): widens after_rule backward to upstream 'U1' on Root->N_West!
    res_rem2 = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Remove R1 and verify after_rule widens across edge to upstream U1.",
            parent_id="N_West",
            child_id="L1",
            action="remove",
            target_rule_id="R1",
        ),
        ws,
        "edit-rem2",
    )
    b_after_rem2 = ws.current_snapshot.borrowings["F_L1_C2_01"]
    assert b_after_rem2.after_rule == "U1"
    assert b_after_rem2.before_rule == "R3"
    assert any("R1->U1" in ref for ref in res_rem2.reconciled_borrowing_refs)

    # 4. batch_set:
    #    - R3 renamed to R3_NEW with identical normalized DSL -> remaps before_rule 'R3' -> 'R3_NEW'!
    res_bs1 = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Batch-set N_West->L1 renaming R3 to R3_NEW with identical normalized DSL.",
            parent_id="N_West",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Same velar fronting rule under new ID.",
                    rule_id="R3_NEW",
                    dsl="k > c  /  _ i",
                ),
            ),
        ),
        ws,
        "edit-bs1",
    )
    assert ws.current_snapshot.borrowings["F_L1_C2_01"].before_rule == "R3_NEW"
    assert any("R3->R3_NEW" in ref for ref in res_bs1.reconciled_borrowing_refs)

    # 5. batch_set reusing explicit rule_id 'R3_NEW' with CHANGED normalized DSL -> emits ref_rule_dsl_changed!
    res_bs2 = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Batch-set reusing R3_NEW with a different sound law DSL.",
            parent_id="N_West",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Different sound law reusing same rule_id.",
                    rule_id="R3_NEW",
                    dsl="s > h / _",
                ),
            ),
        ),
        ws,
        "edit-bs2",
    )
    assert any("ref_rule_dsl_changed" in adv for adv in res_bs2.advisories)

    # 6. batch_set dropping R3_NEW with no DSL match -> clears before_rule to None cleanly!
    res_bs3 = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Batch-set clearing N_West->L1 rules to verify clean unresolvable ref clearing.",
            parent_id="N_West",
            child_id="L1",
            action="batch_set",
            rules=(),
        ),
        ws,
        "edit-bs3",
    )
    b_final = ws.current_snapshot.borrowings["F_L1_C2_01"]
    assert b_final.after_rule == "U1"
    assert b_final.before_rule is None
    assert any("R3_NEW->None" in ref for ref in res_bs3.reconciled_borrowing_refs)


def test_item6_2_wanderwort_veto_and_agent_edited_leaf_lexical_replacement() -> None:
    """Case A Wanderwort guard blocks unshifted horizontal matches; agent-edited leaf replacements exclude cleanly."""
    concept_forms = {
        "C1": {t: ("m", "a", "n", "a") for t in ("L1", "L2", "L3", "L4", "L5", "L6")},
        "C2": {t: ("s", "a", "l", "a") for t in ("L1", "L2", "L3", "L4", "L5", "L6")},
        "C3": {t: ("r", "a", "n", "u") for t in ("L1", "L2", "L3", "L4", "L5", "L6")},
        "C4": {
            "L1": ("f", "a", "k", "a"),
            "L2": ("p", "a", "k", "a"),
            "L3": ("p", "a", "k", "a"),
            "L4": ("p", "a", "k", "a"),
            "L5": ("p", "a", "k", "a"),
            "L6": ("p", "a", "k", "a"),
        },
        # Wanderwort: L1 has UNSHIFTED 'pata' matching L4 'pata' even though N1->L1 has p > f!
        "C_WANDER": {
            "L1": ("p", "a", "t", "a"),
            "L2": ("k", "u", "m", "o", "r", "i", "n"),
            "L3": ("k", "u", "m", "o", "r", "i", "n"),
            "L4": ("p", "a", "t", "a"),
            "L5": ("s", "e", "l", "i", "m", "a", "n"),
            "L6": ("s", "e", "l", "i", "m", "a", "n"),
        },
    }
    ws = _make_workspace(
        "item6_wanderwort",
        ("L1", "L2", "L3", "L4", "L5", "L6"),
        concept_forms,
        newick="((L1,L2,L3)N1,(L4,L5,L6)N2)Root;",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install p > f on N1->L1 so unshifted 'pata' violates L1 sound laws.",
            parent_id="N1",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Labial spirantization in L1.", rule_id="R1", dsl="p > f / _"),
            ),
        ),
        ws,
        "edit-l1",
    )
    snap = ws.current_snapshot
    cg_n1_w = next(cid for cid, cg in snap.cognate_clusters.items() if "F_L2_C_WANDER_01" in cg.form_ids)
    cg_n2_w = next(cid for cid, cg in snap.cognate_clusters.items() if "F_L5_C_WANDER_01" in cg.form_ids)
    _commit_protos(
        ws,
        {
            "N1": {
                "C1": ("m", "a", "n", "a"),
                "C2": ("s", "a", "l", "a"),
                "C3": ("r", "a", "n", "u"),
                "C4": ("p", "a", "k", "a"),
                "C_WANDER": ("k", "u", "m", "o", "r", "i", "n"),
            },
            "N2": {
                "C1": ("m", "a", "n", "a"),
                "C2": ("s", "a", "l", "a"),
                "C3": ("r", "a", "n", "u"),
                "C4": ("p", "a", "k", "a"),
                "C_WANDER": ("s", "e", "l", "i", "m", "a", "n"),
            },
        },
        source_clusters_by_node={"N1": {"C_WANDER": cg_n1_w}, "N2": {"C_WANDER": cg_n2_w}},
    )
    root_asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", detail=AssemblyDetail.FULL),
        ws,
        "asm-root-w",
    )
    # Wanderwort guard vetoes C_WANDER cross-subtree recovery at Root!
    assert "C_WANDER" not in ws._node_hypotheses[root_asm.hypothesis_id]["proto_forms_by_concept"]

    # Also test agent-edited leaf lexical replacement exclusion on N1->L1:
    # Mark L1's C_WANDER as an explicitly split non-cognate replacement via edit_cognate_clusters!
    edit_cognate_clusters(
        ws,
        rationale="Eject L1:C_WANDER from multi-taxon cluster as a leaf-private lexical replacement.",
        concept_id="C_WANDER",
        action="eject_false_cognate",
        form_ids=("F_L1_C_WANDER_01",),
    )
    br_n1_l1 = verify_branch_derivation(ws, "N1", "L1", failures_only=False)
    assert br_n1_l1.excluded_lexical_replacement_count == 1
    assert br_n1_l1.exact_match_rate == pytest.approx(1.0)


# ============================================================================
# 8. Review-Fix Regressions (B2, B1, Advisory A, Advisory B)
# ============================================================================


def test_b2_normal_assembly_and_commit_populate_source_cluster_by_concept() -> None:
    """B2: Normal proto assembly & commit populate source_cluster_by_concept with all cg* IDs."""
    concept_forms = {
        "C1": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a"), "L3": ("p", "a", "t", "a")},
        "C2": {"L1": ("k", "a", "n", "a"), "L2": ("k", "a", "n", "a"), "L3": ("k", "a", "n", "a")},
        "C3": {"L1": ("m", "o", "l", "u"), "L2": ("m", "o", "l", "u"), "L3": ("m", "o", "l", "u")},
    }
    ws = _make_workspace(
        "b2_source_cluster_test",
        ("L1", "L2", "L3"),
        concept_forms,
        newick="((L1,L2)N1,L3)Root;",
    )
    snap0 = ws.current_snapshot
    expected_cg_by_concept = {
        cid: next(
            cg_id
            for cg_id, cg in snap0.cognate_clusters.items()
            if f"F_L1_{cid}_01" in cg.form_ids
        )
        for cid in ("C1", "C2", "C3")
    }
    assert len(expected_cg_by_concept) == 3

    # 1. Assemble & commit leaf-parent internal node N1.
    asm_n1 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="N1", detail=AssemblyDetail.FULL),
        ws,
        "b2-asm-n1",
    )
    hyp_n1 = ws._node_hypotheses[asm_n1.hypothesis_id]
    assert len(hyp_n1["source_cluster_by_concept"]) == 3
    assert hyp_n1["source_cluster_by_concept"] == expected_cg_by_concept

    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit N1 proto-lexicon to verify persisted source_cluster_by_concept.",
            node_id="N1",
            hypothesis_id=asm_n1.hypothesis_id,
        ),
        ws,
        "b2-commit-n1",
    )
    n1_committed = ws.current_snapshot.node_proto_lexicons["N1"]
    assert len(n1_committed.source_cluster_by_concept) == 3
    assert n1_committed.source_cluster_by_concept == expected_cg_by_concept

    # 2. Assemble & commit Root (whose children are internal node N1 + leaf L3).
    asm_root = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", detail=AssemblyDetail.FULL),
        ws,
        "b2-asm-root",
    )
    hyp_root = ws._node_hypotheses[asm_root.hypothesis_id]
    assert len(hyp_root["source_cluster_by_concept"]) == 3
    assert hyp_root["source_cluster_by_concept"] == expected_cg_by_concept

    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Root proto-lexicon using internal child N1 + leaf L3.",
            node_id="Root",
            hypothesis_id=asm_root.hypothesis_id,
        ),
        ws,
        "b2-commit-root",
    )
    root_committed = ws.current_snapshot.node_proto_lexicons["Root"]
    assert len(root_committed.source_cluster_by_concept) == 3
    assert root_committed.source_cluster_by_concept == expected_cg_by_concept


def test_b1_three_gate_lexical_replacement_guard_blocks_bootstrap_split_cognates_and_keeps_true_suppletion() -> None:
    """B1: Bootstrap-split exact (*widi->*widi) & unmodeled (*pata->*hoto) cognates stay in Check-4;
    genuine unrelated cross-clade suppletion (*sinu->*makota, NED > 0.35) is excluded cleanly."""
    # Tree: ((L1, L2)N1, (L3, L4)N2)Root
    # - C_ID1..C_ID3: shared exact cognates (keep >= 3 surviving concepts so anti-gaming guard doesn't fire)
    # - C_WIDI: *widi -> *widi split into disjoint bootstrap clusters cgA != cgB -> MUST NOT exclude!
    # - C_SHIFT: unmodeled p > h, a > o (*pata -> *hoto, NED = 0.117 <= 0.35) split into two 2-form
    #            bootstrap clusters -> MUST NOT exclude (residual MUST be caught by Check-4)!
    # - C_SUPPL: genuine unrelated clade innovation *sinu (L3, L4) -> *makota (L1, L2, NED = 0.458 > 0.35)
    #            -> MUST be excluded on Root->N1 AND in verify_family_derivation!
    concept_forms = {
        "C_ID1": {t: ("m", "a", "n", "a") for t in ("L1", "L2", "L3", "L4")},
        "C_ID2": {t: ("s", "a", "l", "a") for t in ("L1", "L2", "L3", "L4")},
        "C_ID3": {t: ("r", "o", "m", "a") for t in ("L1", "L2", "L3", "L4")},
        "C_WIDI": {t: ("w", "i", "d", "i") for t in ("L1", "L2", "L3", "L4")},
        "C_SHIFT": {
            "L1": ("h", "o", "t", "o"),
            "L2": ("h", "o", "t", "o"),
            "L3": ("p", "a", "t", "a"),
            "L4": ("p", "a", "t", "a"),
        },
        "C_SUPPL": {
            "L1": ("m", "a", "k", "o", "t", "a"),
            "L2": ("m", "a", "k", "o", "t", "a"),
            "L3": ("s", "i", "n", "u"),
            "L4": ("s", "i", "n", "u"),
        },
    }
    ws = _make_workspace(
        "b1_bootstrap_split_test",
        ("L1", "L2", "L3", "L4"),
        concept_forms,
        newick="((L1,L2)N1,(L3,L4)N2)Root;",
    )
    # Force disjoint bootstrap clusters for C_WIDI, C_SHIFT, and C_SUPPL (all origin='bootstrap')!
    from cognate_reconstruction.schemas.workspace import CognateClusterState

    def _force_bootstrap_clusters(snap, alloc):
        next_cgs = {
            cg_id: cg
            for cg_id, cg in snap.cognate_clusters.items()
            if cg.concept_id not in {"C_WIDI", "C_SHIFT", "C_SUPPL"}
        }
        for cid in ("C_WIDI", "C_SHIFT", "C_SUPPL"):
            cg_n1 = alloc.next_cognate_cluster_id()
            cg_n2 = alloc.next_cognate_cluster_id()
            next_cgs[cg_n1] = CognateClusterState(
                cluster_id=cg_n1,
                concept_id=cid,
                form_ids=(f"F_L1_{cid}_01", f"F_L2_{cid}_01"),
                origin="bootstrap",
                rationale="Simulated bootstrap split on N1.",
            )
            next_cgs[cg_n2] = CognateClusterState(
                cluster_id=cg_n2,
                concept_id=cid,
                form_ids=(f"F_L3_{cid}_01", f"F_L4_{cid}_01"),
                origin="bootstrap",
                rationale="Simulated bootstrap split on N2.",
            )
        return {"cognate_clusters": next_cgs}

    ws.commit_mutation(
        "edit_cognate_clusters",
        "Install deterministic bootstrap-split clusters for B1 regression testing.",
        _force_bootstrap_clusters,
    )
    snap = ws.current_snapshot
    cg_lookup = {
        (cid, "N1"): next(
            cg_id
            for cg_id, cg in snap.cognate_clusters.items()
            if cg.concept_id == cid and f"F_L1_{cid}_01" in cg.form_ids
        )
        for cid in ("C_WIDI", "C_SHIFT", "C_SUPPL")
    }
    cg_lookup.update(
        {
            (cid, "Root"): next(
                cg_id
                for cg_id, cg in snap.cognate_clusters.items()
                if cg.concept_id == cid and f"F_L3_{cid}_01" in cg.form_ids
            )
            for cid in ("C_WIDI", "C_SHIFT", "C_SUPPL")
        }
    )

    _commit_protos(
        ws,
        {
            "Root": {
                "C_ID1": ("m", "a", "n", "a"),
                "C_ID2": ("s", "a", "l", "a"),
                "C_ID3": ("r", "o", "m", "a"),
                "C_WIDI": ("w", "i", "d", "i"),
                "C_SHIFT": ("p", "a", "t", "a"),
                "C_SUPPL": ("s", "i", "n", "u"),
            },
            "N1": {
                "C_ID1": ("m", "a", "n", "a"),
                "C_ID2": ("s", "a", "l", "a"),
                "C_ID3": ("r", "o", "m", "a"),
                "C_WIDI": ("w", "i", "d", "i"),
                "C_SHIFT": ("h", "o", "t", "o"),
                "C_SUPPL": ("m", "a", "k", "o", "t", "a"),
            },
            "N2": {
                "C_ID1": ("m", "a", "n", "a"),
                "C_ID2": ("s", "a", "l", "a"),
                "C_ID3": ("r", "o", "m", "a"),
                "C_WIDI": ("w", "i", "d", "i"),
                "C_SHIFT": ("p", "a", "t", "a"),
                "C_SUPPL": ("s", "i", "n", "u"),
            },
        },
        source_clusters_by_node={
            "Root": {
                "C_WIDI": cg_lookup[("C_WIDI", "Root")],
                "C_SHIFT": cg_lookup[("C_SHIFT", "Root")],
                "C_SUPPL": cg_lookup[("C_SUPPL", "Root")],
            },
            "N1": {
                "C_WIDI": cg_lookup[("C_WIDI", "N1")],
                "C_SHIFT": cg_lookup[("C_SHIFT", "N1")],
                "C_SUPPL": cg_lookup[("C_SUPPL", "N1")],
            },
        },
    )

    br = verify_branch_derivation(ws, "Root", "N1", failures_only=False)
    eval_cids = {e.concept_id for e in br.entries}
    # ONLY C_SUPPL (*sinu -> *makota, NED > 0.35, attested in L1+L2 vs L3+L4) is excluded!
    assert br.excluded_lexical_replacement_count == 1
    assert "C_SUPPL" not in eval_cids
    # C_WIDI (*widi -> *widi, exact) and C_SHIFT (*pata -> *hoto, unmodeled NED <= 0.35) MUST remain!
    assert "C_WIDI" in eval_cids
    assert "C_SHIFT" in eval_cids
    widi_entry = next(e for e in br.entries if e.concept_id == "C_WIDI")
    shift_entry = next(e for e in br.entries if e.concept_id == "C_SHIFT")
    assert widi_entry.exact_match is True
    assert shift_entry.exact_match is False

    # Same 3-gate guard in verify_family_derivation:
    fam = verify_family_derivation(ws, failures_only=False)
    l1_attrs = {a.concept_id: a for a in fam.leaf_attributions if a.leaf_id == "L1"}
    assert "C_SUPPL" not in l1_attrs
    assert "C_WIDI" in l1_attrs and l1_attrs["C_WIDI"].exact_match is True
    assert "C_SHIFT" in l1_attrs and l1_attrs["C_SHIFT"].exact_match is False
    assert l1_attrs["C_SHIFT"].first_diverging_branch == "Root->N1"

    # Leaf branch guard: a bootstrap-only leaf cluster with NED > 0.35 is NOT excluded until
    # explicitly given non-bootstrap provenance (agent_edited / human_steered / semantic_shift).
    concept_forms_leaf = {
        "C1": {t: ("m", "a", "n", "a") for t in ("L1", "L2", "L3")},
        "C2": {t: ("s", "a", "l", "a") for t in ("L1", "L2", "L3")},
        "C3": {t: ("r", "o", "m", "a") for t in ("L1", "L2", "L3")},
        "C4": {
            "L1": ("m", "a", "k", "o", "t", "a"),
            "L2": ("s", "i", "n", "u"),
            "L3": ("m", "a", "k", "o", "t", "a"),
        },
    }
    ws_leaf = _make_workspace(
        "b1_leaf_bootstrap_test",
        ("L1", "L2", "L3"),
        concept_forms_leaf,
        newick="(L1,L2,L3)Root;",
    )
    snap_l = ws_leaf.current_snapshot
    cg_sinu = next(
        cg_id for cg_id, cg in snap_l.cognate_clusters.items() if "F_L2_C4_01" in cg.form_ids
    )
    cg_makota = next(
        cg_id for cg_id, cg in snap_l.cognate_clusters.items() if "F_L1_C4_01" in cg.form_ids
    )
    assert cg_sinu != cg_makota
    assert snap_l.cognate_clusters[cg_sinu].origin == "bootstrap"
    assert snap_l.cognate_clusters[cg_makota].origin == "bootstrap"
    _commit_protos(
        ws_leaf,
        {
            "Root": {
                "C1": ("m", "a", "n", "a"),
                "C2": ("s", "a", "l", "a"),
                "C3": ("r", "o", "m", "a"),
                "C4": ("s", "i", "n", "u"),
            }
        },
        source_clusters_by_node={"Root": {"C4": cg_sinu}},
    )
    # Multi-form bootstrap cluster on leaf L1 MUST NOT be excluded without non-bootstrap provenance!
    br_leaf_boot = verify_branch_derivation(ws_leaf, "Root", "L1", failures_only=False)
    assert br_leaf_boot.excluded_lexical_replacement_count == 0
    assert any(e.concept_id == "C4" and not e.exact_match for e in br_leaf_boot.entries)

    # Once explicitly marked agent_edited via edit_cognate_clusters, Gate 3 passes and C4 excludes!
    edit_cognate_clusters(
        ws_leaf,
        rationale="Confirm L1 C4 'makota' as non-cognate leaf lexical replacement.",
        concept_id="C4",
        action="eject_false_cognate",
        form_ids=("F_L1_C4_01",),
    )
    br_leaf_edited = verify_branch_derivation(ws_leaf, "Root", "L1", failures_only=False)
    assert br_leaf_edited.excluded_lexical_replacement_count == 1
    assert all(e.concept_id != "C4" for e in br_leaf_edited.entries)


def test_advisory_a_bounded_engine_and_dominant_cluster_caching() -> None:
    """Advisory A: _compile_workspace_forward_engine and _dominant_cluster_for_internal_child
    cache per (id(workspace), snap.rev) with bounded size <= 8 and invalidate on rev advance."""
    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        _DOMINANT_CLUSTER_CACHE,
        _WORKSPACE_CACHE_MAXSIZE,
        _WORKSPACE_ENGINE_CACHE,
        _compile_workspace_forward_engine,
    )

    concept_forms = {
        "C1": {"L1": ("f", "a", "t", "a"), "L2": ("p", "a", "t", "a"), "L3": ("p", "a", "t", "a")},
        "C2": {"L1": ("k", "a", "n", "a"), "L2": ("k", "a", "n", "a"), "L3": ("k", "a", "n", "a")},
    }
    ws = _make_workspace(
        "advisory_a_cache_test",
        ("L1", "L2", "L3"),
        concept_forms,
        newick="((L1,L2)N1,L3)Root;",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install p > f on N1->L1 to test engine caching.",
            parent_id="N1",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Labial spirantization.", rule_id="R1", dsl="p > f / _"),
            ),
        ),
        ws,
        "adv-a-r1",
    )
    # Commit legacy-style proto lexicon WITHOUT source_cluster_by_concept.
    _commit_protos(ws, {"N1": {"C1": ("p", "a", "t", "a"), "C2": ("k", "a", "n", "a")}})

    eng1, comp1 = _compile_workspace_forward_engine(ws)
    eng2, comp2 = _compile_workspace_forward_engine(ws)
    assert eng1 is eng2
    assert comp1 is comp2

    cg_first = _dominant_cluster_for_internal_child(ws, "N1", "C1")
    cg_second = _dominant_cluster_for_internal_child(ws, "N1", "C1")
    assert cg_first is not None and cg_first == cg_second
    assert (id(ws), ws.current_snapshot.rev) in _DOMINANT_CLUSTER_CACHE

    # Mutating workspace advances snap.rev and invalidates the old cache entry cleanly!
    old_rev = ws.current_snapshot.rev
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add a second rule on N1->L1 to advance snapshot revision.",
            parent_id="N1",
            child_id="L1",
            action="append",
            rules=(
                OrderedSoundRuleSpec(rationale="Dental lenition.", rule_id="R2", dsl="t > d / $VOWEL _ $VOWEL"),
            ),
        ),
        ws,
        "adv-a-r2",
    )
    assert ws.current_snapshot.rev > old_rev
    eng3, _ = _compile_workspace_forward_engine(ws)
    assert eng3 is not eng1

    # Bounded LRU/FIFO cap: creating > _WORKSPACE_CACHE_MAXSIZE workspaces never exceeds maxsize.
    extra_workspaces = []
    for i in range(_WORKSPACE_CACHE_MAXSIZE + 4):
        w_i = _make_workspace(
            f"adv_a_bound_{i}",
            ("L1", "L2", "L3"),
            concept_forms,
            newick="((L1,L2)N1,L3)Root;",
        )
        _commit_protos(w_i, {"N1": {"C1": ("p", "a", "t", "a")}})
        _compile_workspace_forward_engine(w_i)
        _dominant_cluster_for_internal_child(w_i, "N1", "C1")
        extra_workspaces.append(w_i)
    assert len(_WORKSPACE_ENGINE_CACHE) <= _WORKSPACE_CACHE_MAXSIZE
    assert len(_DOMINANT_CLUSTER_CACHE) <= _WORKSPACE_CACHE_MAXSIZE


def test_advisory_b_mark_borrowing_inherited_reverts_propagated_clade_sisters() -> None:
    """Advisory B: Reverting a clade-level loan to 'inherited' also reverts co-propagated sisters."""
    ws = _build_clade_loan_workspace()

    # 1. Mark clade-level borrowing on F_L3_C_LOAN_01 -> auto-propagates to F_L4_C_LOAN_01.
    mb_add = mark_borrowing(
        ws,
        rationale="Mark clade-level borrowing on N_Sub for C_LOAN from L1.",
        form_id="F_L3_C_LOAN_01",
        status="borrowed",
        donor="L1",
        recipient_node_id="N_Sub",
    )
    assert mb_add.propagated_sister_form_ids == ("F_L4_C_LOAN_01",)
    assert mb_add.reverted_sister_form_ids == ()
    assert "F_L3_C_LOAN_01" in ws.current_snapshot.borrowings
    assert "F_L4_C_LOAN_01" in ws.current_snapshot.borrowings

    # Also mark an independent leaf-level borrowing on another concept under N_Sub (must NOT be touched!).
    mark_borrowing(
        ws,
        rationale="Mark unrelated leaf-level borrowing on L4 C_REPL to verify scoping.",
        form_id="F_L4_C_REPL_01",
        status="borrowed",
        donor="?",
        recipient_node_id=None,
    )

    # 2. Revert F_L3_C_LOAN_01 to status='inherited' -> MUST also revert sister F_L4_C_LOAN_01!
    mb_rev = mark_borrowing(
        ws,
        rationale="Revert clade-level borrowing on F_L3_C_LOAN_01 back to inherited.",
        form_id="F_L3_C_LOAN_01",
        status="inherited",
    )
    assert mb_rev.action == "reverted_to_inherited"
    assert mb_rev.reverted_sister_form_ids == ("F_L4_C_LOAN_01",)
    assert "reverted_sisters=['F_L4_C_LOAN_01']" in mb_rev.summary
    snap_after = ws.current_snapshot
    assert "F_L3_C_LOAN_01" not in snap_after.borrowings
    assert "F_L4_C_LOAN_01" not in snap_after.borrowings
    # Independent leaf-level borrowing on C_REPL stays intact!
    assert "F_L4_C_REPL_01" in snap_after.borrowings

    # Both L3 and L4 C_LOAN forms are once again active above N_Sub!
    l3_forms, _ = resolve_leaf_active_forms(ws, "L3", exclude_borrowed=True, observer_node_id="Root")
    l4_forms, _ = resolve_leaf_active_forms(ws, "L4", exclude_borrowed=True, observer_node_id="Root")
    assert "C_LOAN" in l3_forms
    assert "C_LOAN" in l4_forms


