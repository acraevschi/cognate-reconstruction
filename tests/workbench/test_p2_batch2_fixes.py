"""Targeted regression tests for Phase 2 Batch 2 fixes (B1, B2, B3, B4a, B5).

Covers:
- B1 (`chronology_tools.py`):
  Locking stress-adjustment regime across `edit_branch_rules` before/after comparison
  (`lock_seg_adj = _uses_seg_stress_adj(before) or _uses_seg_stress_adj(after)`),
  preventing false `REGRESSION WARNING` when adding/removing `STRESS >` rules, emitting
  `STRESS_RULE_CHANGE` raw stress-strict delta info, preserving genuine segmental
  regression warnings with locked rates over `common_cids`, and keeping
  `record_live_branch_fit` on unlocked after-only metrics (matching `verifier.py`).
- B2 (`node_assembly_tools.py`):
  Strict 4-condition paradigm-IR gate in `workspace_polarize`:
  (a) descendant leaf membership, (b) child reflex equals `neutralized_segment`
  (stripping stress when `not supports_stress`), (c) `proposed_underlying_segment`
  attested in `observed_segs` (no unattested IR injection into `base_pool`),
  (d) concept overlap weighting (`×0.5` without overlap), `min(1.0, max(0, lbf)/3)`
  bonus cap, and outgroup veto (`og_frac(cand) == 0` when another candidate has `>= 0.5`).
- B3 (`substance_critic.py`):
  `unconditioned_prosodic_merger` suppresses advisory when an outgoing `segmental`-tier
  rule uses a prosodic anchor (`@syllable_type:open`, `@syllable_type:checked_stop_coda`,
  `@unstressed`, `@final_syllable`, or matcher `prosodic_slot`), while segmental positional
  anchors (`@onset`, `@coda`) do NOT falsely suppress it.
- B4a (`workspace_tools.py`):
  Attempt #1 `finalize_reconstruction` rejection states Attempt #2's actual per-edge rule
  verbatim (independent per-edge improvement, `e2e_bled` zero-fire exclusion, regressed
  edges stay blocking).
- B5 (`substance_critic.py`):
  `_inherited_stress_policy` walks `Root -> parent_id` edges tracking `STRESS >` policies
  (`none`/`lexical` -> `None`), gating `unassigned_leaf_stress` / `unassigned_child_stress`
  on `use_segmental_stress_gate and inherited_policy is None` while keeping the residual
  gate unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cognate_reconstruction.agent.compaction import compute_compaction_thresholds
from cognate_reconstruction.agent.family_orchestrator import FamilySessionContext
from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    edit_branch_rules,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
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
    finalize_reconstruction,
)
from cognate_reconstruction.evaluation.substance_critic import (
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.forward.verifier import verify_branch_derivation
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    LexemeParadigm,
    ParadigmCellForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    CognateClusterState,
    NodeProtoLexiconState,
)
from cognate_reconstruction.traversal.checkpoint import CheckpointStore
from cognate_reconstruction.workspace.state import FamilyWorkspace

REPO_ROOT = Path(__file__).resolve().parents[2]
P2R2_PARADIGM_CKPT = (
    REPO_ROOT
    / "runs"
    / "phase2_bughunt"
    / "p2r2_paradigm_fus_6l_20270102_003256_770e4e"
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
    include_paradigms: bool = False,
    paradigms: tuple[LexemeParadigm, ...] = (),
    min_concepts: int = 10,
) -> FamilyWorkspace:
    padded = dict(concept_forms)
    pad_idx = 0
    while len(padded) < min_concepts:
        cid = f"C_PAD_{pad_idx:02d}"
        stem = _PAD_STEMS[pad_idx % len(_PAD_STEMS)]
        padded[cid] = {t: stem for t in taxa}
        pad_idx += 1

    cids = tuple(sorted(padded))
    forms: list[InputForm] = []
    for cid in cids:
        tmap = padded[cid]
        for tid in taxa:
            if tid in tmap:
                forms.append(
                    InputForm(
                        form_id=f"F_{tid}_{cid}",
                        taxon_id=tid,
                        concept_id=cid,
                        segments=tmap[tid],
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
        concept_ids=cids,
        forms=tuple(forms),
        partial_priors=priors,
        include_paradigms=include_paradigms,
        paradigms=paradigms,
    )
    return FamilyWorkspace(wl)


def _install_clusters(
    ws: FamilyWorkspace,
    concept_ids: tuple[str, ...],
    taxa: tuple[str, ...],
) -> None:
    def _delta(cur_snap, alloc):
        clusters = dict(cur_snap.cognate_clusters)
        for cid in concept_ids:
            cg_id = alloc.next_cognate_cluster_id()
            members = tuple(
                f"F_{tid}_{cid}"
                for tid in taxa
                if f"F_{tid}_{cid}" in ws.forms_by_id
            )
            if members:
                clusters[cg_id] = CognateClusterState(
                    cluster_id=cg_id,
                    concept_id=cid,
                    form_ids=members,
                    origin="bootstrap",
                    rationale=f"Test cluster for {cid}.",
                )
        return {"cognate_clusters": clusters}

    ws.commit_mutation(
        "seed_clusters",
        "Seed cognate clusters for deterministic Batch 2 unit test.",
        _delta,
    )


def _commit_protos(
    ws: FamilyWorkspace,
    protos_by_node: dict[str, dict[str, tuple[str, ...]]],
) -> None:
    total_targets = len(ws.wordlist_input.concept_ids)

    def _delta(cur_snap, _alloc):
        lex = dict(cur_snap.node_proto_lexicons)
        for nid, pmap in protos_by_node.items():
            lex[nid] = NodeProtoLexiconState(
                node_id=nid,
                committed_at_rev=cur_snap.rev + 1,
                proto_forms_by_concept=dict(pmap),
                reconstructed_concept_count=len(pmap),
                total_target_concepts=total_targets,
                unaccounted_column_rate=0.0,
                status="draft",
            )
        return {"node_proto_lexicons": lex}

    ws.commit_mutation(
        "seed_protos",
        "Commit deterministic proto-lexicons for Batch 2 test.",
        _delta,
    )


# =============================================================================
# B1: edit_branch_rules locked stress-adjustment regime across STRESS> edits
# =============================================================================


def _build_b1_stress_transition_workspace() -> FamilyWorkspace:
    """Unmarked Root proto-forms; L1 has 6 initial-stressed + 4 penultimate-stressed forms."""
    stems: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
        # 6 forms with initial stress on L1 (match STRESS > initial)
        ("C01", ("k", "a", "t", "a", "n", "a"), ("k", "ˈa", "t", "a", "n", "a")),
        ("C02", ("k", "o", "l", "a", "m", "i"), ("k", "ˈo", "l", "a", "m", "i")),
        ("C03", ("k", "u", "n", "a", "p", "o"), ("k", "ˈu", "n", "a", "p", "o")),
        ("C04", ("k", "e", "r", "a", "s", "u"), ("k", "ˈe", "r", "a", "s", "u")),
        ("C05", ("p", "a", "t", "a", "l", "a"), ("p", "ˈa", "t", "a", "l", "a")),
        ("C06", ("t", "o", "m", "a", "n", "u"), ("t", "ˈo", "m", "a", "n", "u")),
        # 4 forms with penultimate stress on L1 (mismatch STRESS > initial, match segmentally)
        ("C07", ("m", "a", "l", "o", "n", "a"), ("m", "a", "l", "ˈo", "n", "a")),
        ("C08", ("n", "i", "r", "a", "t", "o"), ("n", "i", "r", "ˈa", "t", "o")),
        ("C09", ("s", "u", "p", "e", "l", "a"), ("s", "u", "p", "ˈe", "l", "a")),
        ("C10", ("l", "a", "m", "i", "s", "o"), ("l", "a", "m", "ˈi", "s", "o")),
    )
    concepts = {
        cid: {"L1": l1_segs, "L2": root_segs}
        for cid, root_segs, l1_segs in stems
    }
    ws = _make_ws("b1_stress_lock", ("L1", "L2"), concepts)
    _commit_protos(ws, {"Root": {cid: root_segs for cid, root_segs, _ in stems}})
    return ws


def test_b1_adding_stress_rule_locks_segmental_delta_and_emits_raw_info() -> None:
    """B1: Adding STRESS>initial must NOT emit bogus REGRESSION WARNING; live fit stays unlocked."""
    ws = _build_b1_stress_transition_workspace()

    # Before edit: Root has no stress, L1 has stress -> stress-adjusted fit = 100%, raw = 0%.
    ed_add = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add initial stress rule on Root->L1 where 6/10 forms have initial stress.",
            parent_id="Root",
            child_id="L1",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Assign predictable initial stress on L1.",
                    rule_id="S1",
                    dsl="STRESS > initial",
                ),
            ),
        ),
        ws,
        "b1-add-stress",
    )

    # Zero segmental breakage -> NO REGRESSION WARNING, delta == 0.0!
    assert ed_add.newly_broken_concepts == ()
    assert ed_add.exact_match_delta == pytest.approx(0.0)
    assert ed_add.before_exact_match_rate == pytest.approx(1.0)
    assert ed_add.after_exact_match_rate == pytest.approx(1.0)
    assert not any("REGRESSION WARNING" in adv for adv in ed_add.advisories)

    # Raw stress-strict delta info note IS emitted (0.0% -> 60.0%, +60.0%)!
    stress_notes = [adv for adv in ed_add.advisories if "STRESS_RULE_CHANGE" in adv]
    assert len(stress_notes) == 1
    assert "0.0% -> 60.0%" in stress_notes[0]
    assert "+60.0%" in stress_notes[0]

    # record_live_branch_fit MUST remain on unlocked after-only metric (0.6 == verifier.py)!
    ver_after = verify_branch_derivation(ws, "Root", "L1")
    assert ver_after.exact_match_rate == pytest.approx(0.6)
    cached = ws._live_branch_fit_cache["Root->L1"]
    assert cached[1] == pytest.approx(0.6)

    # Removing STRESS>initial locks the reverse direction too (no bogus warning, live fit -> 1.0).
    ed_rem = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Remove initial stress rule to test reverse stress-mode transition.",
            parent_id="Root",
            child_id="L1",
            action="remove",
            target_rule_id="S1",
        ),
        ws,
        "b1-rem-stress",
    )
    assert ed_rem.newly_broken_concepts == ()
    assert ed_rem.exact_match_delta == pytest.approx(0.0)
    assert not any("REGRESSION WARNING" in adv for adv in ed_rem.advisories)
    assert any("STRESS_RULE_CHANGE" in adv and "60.0% -> 0.0%" in adv for adv in ed_rem.advisories)
    assert ws._live_branch_fit_cache["Root->L1"][1] == pytest.approx(1.0)


def test_b1_adding_stress_rule_plus_bad_segmental_rule_still_warns_with_locked_rates() -> None:
    """B1: Genuine segmental breakage alongside a STRESS rule still emits accurate REGRESSION WARNING."""
    ws = _build_b1_stress_transition_workspace()

    # batch_set adds STRESS > initial AND k > p / _ (breaks C01..C04 segmentally!).
    ed_bad = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add STRESS>initial plus an overbroad k>p shift that breaks 4 k-initial forms.",
            parent_id="Root",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Assign initial stress.",
                    rule_id="S1",
                    dsl="STRESS > initial",
                ),
                OrderedSoundRuleSpec(
                    rationale="Overbroad k>p shift breaking C01..C04.",
                    rule_id="R_BAD",
                    dsl="k > p / _",
                ),
            ),
        ),
        ws,
        "b1-bad-seg-with-stress",
    )
    assert ed_bad.newly_broken_concepts == ("C01", "C02", "C03", "C04")
    assert ed_bad.exact_match_delta == pytest.approx(-0.4)
    reg_warns = [adv for adv in ed_bad.advisories if "REGRESSION WARNING" in adv]
    assert len(reg_warns) == 1
    # Locked segmental rates over common_cids: 100.0% -> 60.0% (-40.0%)!
    assert "100.0% -> 60.0% (-40.0%)" in reg_warns[0]
    assert "C01" in reg_warns[0]
    # Live branch fit still tracks unlocked stress-strict rate (only C05, C06 exact = 0.2)!
    assert ws._live_branch_fit_cache["Root->L1"][1] == pytest.approx(0.2)


# =============================================================================
# B2: strict 4-condition paradigm-IR gate + outgroup veto in workspace_polarize
# =============================================================================


def _make_stem_alternation_paradigms(
    variety_id: str,
    *,
    alt_cids: tuple[str, ...],
    non_alt_cids: tuple[str, ...],
    neut_seg: str,
    alt_seg: str,
) -> list[LexemeParadigm]:
    """Create minimal clean paradigms yielding a strong Sturtevant IR signal neut_seg ~ alt_seg."""
    # Alternating stems: NOM has neut_seg word-finally, GEN (-a) & DAT (-i) have alt_seg.
    # Non-alternating stems: NOM, GEN (-a), DAT (-i) all keep neut_seg.
    bases = (
        ("p", "a"),
        ("k", "o"),
        ("m", "u"),
        ("s", "e"),
        ("l", "i"),
        ("n", "a"),
        ("r", "o"),
        ("t", "u"),
        ("b", "a"),
        ("g", "i"),
    )
    out: list[LexemeParadigm] = []
    for idx, cid in enumerate(alt_cids):
        pref = bases[idx % len(bases)]
        out.append(
            LexemeParadigm(
                variety_id=variety_id,
                concept_id=cid,
                citation_form_id=f"{variety_id}:{cid}:nom",
                cells=(
                    ParadigmCellForm(
                        cell_form_id=f"{variety_id}:{cid}:nom",
                        cell_id="NOM",
                        is_citation=True,
                        segments=(*pref, neut_seg),
                    ),
                    ParadigmCellForm(
                        cell_form_id=f"{variety_id}:{cid}:gen",
                        cell_id="GEN",
                        is_citation=False,
                        segments=(*pref, alt_seg, "a"),
                    ),
                    ParadigmCellForm(
                        cell_form_id=f"{variety_id}:{cid}:dat",
                        cell_id="DAT",
                        is_citation=False,
                        segments=(*pref, alt_seg, "i"),
                    ),
                ),
            )
        )
    for idx, cid in enumerate(non_alt_cids):
        pref = bases[(idx + len(alt_cids)) % len(bases)]
        out.append(
            LexemeParadigm(
                variety_id=variety_id,
                concept_id=cid,
                citation_form_id=f"{variety_id}:{cid}:nom",
                cells=(
                    ParadigmCellForm(
                        cell_form_id=f"{variety_id}:{cid}:nom",
                        cell_id="NOM",
                        is_citation=True,
                        segments=(*pref, neut_seg),
                    ),
                    ParadigmCellForm(
                        cell_form_id=f"{variety_id}:{cid}:gen",
                        cell_id="GEN",
                        is_citation=False,
                        segments=(*pref, neut_seg, "a"),
                    ),
                    ParadigmCellForm(
                        cell_form_id=f"{variety_id}:{cid}:dat",
                        cell_id="DAT",
                        is_citation=False,
                        segments=(*pref, neut_seg, "i"),
                    ),
                ),
            )
        )
    return out


def test_b2_polarize_paradigm_ir_strict_4_condition_gate_and_outgroup_veto() -> None:
    """B2: Enforces conditions (a)-(d), drops unattested IR from base_pool, and applies OG veto."""
    # Tree: Root -> (OG1, OG2, Proto_In), Proto_In -> (L1, L2)
    # 1. Concepts C01..C05 have ('e', 'i') inside Proto_In while OG1 & OG2 attest 'i' (og_frac=1.0).
    #    L2 has an unrelated paradigm signal o~e (neut='o', prop='e'):
    #    -> FAILS condition (b) because L2's reflex in ('e','i') is 'i', NOT 'o'!
    # 2. Concepts C06..C10 have ('o', 'u') inside Proto_In.
    #    L1 has a paradigm signal o~a (neut='o', prop='a'):
    #    -> FAILS condition (c) because 'a' is NOT in observed_segs={'o','u'}!
    #    -> 'a' MUST NOT be injected into candidates!
    # 3. Concepts C11..C15 have ('t', 'd') inside Proto_In with OG1/OG2 split (no OG>=0.5).
    #    L1 has a qualifying paradigm signal t~d (neut='t', prop='d'):
    #    -> With concept overlap on C11..C15: full +1.0 bonus!
    #    -> When alternating concepts are disjoint (C16..C20): 0.5x bonus (+0.5)!
    # 4. Concepts C21..C25 have ('p', 'b') inside Proto_In where OG1 & OG2 BOTH attest 'p' (og_frac=1.0),
    #    and L1 has a qualifying signal p~b (neut='p', prop='b', overlapping C21..C25):
    #    -> VETOED because og_frac('b') == 0.0 while og_frac('p') >= 0.5!
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    # Pattern 1: ('e', 'i') at Proto_In, OG='i'
    for i in range(1, 6):
        c = f"C{i:02d}"
        concepts[c] = {
            "L1": ("m", "e", "n"),
            "L2": ("m", "i", "n"),
            "OG1": ("m", "i", "n"),
            "OG2": ("m", "i", "n"),
        }
    # Pattern 2: ('o', 'u') at Proto_In
    for i in range(6, 11):
        c = f"C{i:02d}"
        concepts[c] = {
            "L1": ("s", "o", "l"),
            "L2": ("s", "u", "l"),
            "OG1": ("s", "o", "l"),
            "OG2": ("s", "u", "l"),
        }
    # Pattern 3: ('t', 'd') at Proto_In, split OG ('t' vs 'd' -> og_frac=0.5 each, so IR is NOT vetoed)
    for i in range(11, 16):
        c = f"C{i:02d}"
        concepts[c] = {
            "L1": ("k", "a", "t"),
            "L2": ("k", "a", "d"),
            "OG1": ("k", "a", "t"),
            "OG2": ("k", "a", "d"),
        }
    # Extra concepts for non-overlapping paradigms
    for i in range(16, 21):
        c = f"C{i:02d}"
        concepts[c] = {
            "L1": ("r", "a", "t"),
            "L2": ("r", "a", "t"),
            "OG1": ("r", "a", "t"),
            "OG2": ("r", "a", "t"),
        }
    # Pattern 4: ('p', 'b') at Proto_In, OG='p' (og_frac=1.0 -> veto IR bonus for 'b')
    for i in range(21, 26):
        c = f"C{i:02d}"
        concepts[c] = {
            "L1": ("l", "a", "p"),
            "L2": ("l", "a", "b"),
            "OG1": ("l", "a", "p"),
            "OG2": ("l", "a", "p"),
        }
    # Extra non-alt filler concepts C26..C30
    for i in range(26, 31):
        c = f"C{i:02d}"
        concepts[c] = {
            "L1": ("n", "i", "m"),
            "L2": ("n", "i", "m"),
            "OG1": ("n", "i", "m"),
            "OG2": ("n", "i", "m"),
        }

    base_paradigms = [
        # L2 has o~e (neut='o', prop='e') -> wrong neutralized_segment for ('e','i')
        *_make_stem_alternation_paradigms(
            "L2",
            alt_cids=("C01", "C02", "C03", "C04", "C05"),
            non_alt_cids=("C26", "C27", "C28", "C29", "C30"),
            neut_seg="o",
            alt_seg="e",
        ),
        # L1 has o~a (neut='o', prop='a') -> unattested 'a' for ('o','u')
        *_make_stem_alternation_paradigms(
            "L1",
            alt_cids=("C06", "C07", "C08", "C09", "C10"),
            non_alt_cids=("C26", "C27", "C28", "C29", "C30"),
            neut_seg="o",
            alt_seg="a",
        ),
        # L1 has t~d overlapping C11..C15
        *_make_stem_alternation_paradigms(
            "L1",
            alt_cids=("C11", "C12", "C13", "C14", "C15"),
            non_alt_cids=("C16", "C17", "C18", "C19", "C20"),
            neut_seg="t",
            alt_seg="d",
        ),
        # L1 has p~b overlapping C21..C25 (will be vetoed by OG 'p' og_frac=1.0)
        *_make_stem_alternation_paradigms(
            "L1",
            alt_cids=("C21", "C22", "C23", "C24", "C25"),
            non_alt_cids=("C26", "C27", "C28", "C29", "C30"),
            neut_seg="p",
            alt_seg="b",
        ),
    ]

    newick = "(OG1,OG2,(L1,L2)Proto_In)Root;"
    ws = _make_ws(
        "b2_ir_gate",
        ("OG1", "OG2", "L1", "L2"),
        concepts,
        newick=newick,
        include_paradigms=True,
        paradigms=tuple(base_paradigms),
    )
    _install_clusters(ws, tuple(concepts.keys()), ("OG1", "OG2", "L1", "L2"))

    # Case 1: ('e', 'i') -> L2 o~e fails condition (b); 'i' wins cleanly!
    pol_ei = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_In", correspondence=("e", "i")),
        ws,
        "b2-ei",
    )
    assert pol_ei.candidates[0].candidate_segment == "i"
    assert pol_ei.internal_reconstruction_signals == ()
    assert all(not c.paradigm_ir_supported for c in pol_ei.candidates)

    # Case 2: ('o', 'u') -> L1 o~a fails condition (c); 'a' is NOT in candidates!
    pol_ou = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_In", correspondence=("o", "u")),
        ws,
        "b2-ou",
    )
    cand_ou = {c.candidate_segment for c in pol_ou.candidates}
    assert "a" not in cand_ou
    assert cand_ou == {"o", "u"}
    assert pol_ou.internal_reconstruction_signals == ()

    # Case 3a: ('t', 'd') with concept overlap -> full +1.0 IR bonus!
    pol_td_ov = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_In", correspondence=("t", "d")),
        ws,
        "b2-td-ov",
    )
    assert len(pol_td_ov.internal_reconstruction_signals) == 1
    d_ov = next(c for c in pol_td_ov.candidates if c.candidate_segment == "d")
    assert d_ov.paradigm_ir_supported is True
    assert d_ov.combined_score == pytest.approx(
        d_ov.naturalness_log_prior + 3.0 * d_ov.outgroup_branch_fraction + 1.0,
        abs=1e-4,
    )

    # Case 3b: ('t', 'd') WITHOUT concept overlap -> 0.5x IR bonus (+0.5)!
    non_ov_paradigms = _make_stem_alternation_paradigms(
        "L1",
        alt_cids=("C16", "C17", "C18", "C19", "C20"),
        non_alt_cids=("C26", "C27", "C28", "C29", "C30"),
        neut_seg="t",
        alt_seg="d",
    )
    ws_no_ov = _make_ws(
        "b2_ir_no_ov",
        ("OG1", "OG2", "L1", "L2"),
        concepts,
        newick=newick,
        include_paradigms=True,
        paradigms=tuple(non_ov_paradigms),
    )
    _install_clusters(ws_no_ov, tuple(concepts.keys()), ("OG1", "OG2", "L1", "L2"))
    pol_td_no_ov = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_In", correspondence=("t", "d")),
        ws_no_ov,
        "b2-td-no-ov",
    )
    assert len(pol_td_no_ov.internal_reconstruction_signals) == 1
    d_no_ov = next(c for c in pol_td_no_ov.candidates if c.candidate_segment == "d")
    assert d_no_ov.paradigm_ir_supported is True
    assert d_no_ov.combined_score == pytest.approx(
        d_no_ov.naturalness_log_prior + 3.0 * d_no_ov.outgroup_branch_fraction + 0.5,
        abs=1e-4,
    )
    assert d_ov.combined_score - d_no_ov.combined_score == pytest.approx(0.5, abs=1e-4)

    # Case 4: ('p', 'b') with OG='p' (og_frac=1.0 >= 0.5) and og_frac('b') == 0.0 -> IR VETOED!
    pol_pb = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_In", correspondence=("p", "b")),
        ws,
        "b2-pb-veto",
    )
    assert len(pol_pb.internal_reconstruction_signals) == 1  # passed (a)-(c)
    p_cand = next(c for c in pol_pb.candidates if c.candidate_segment == "p")
    b_cand = next(c for c in pol_pb.candidates if c.candidate_segment == "b")
    assert p_cand.outgroup_branch_fraction >= 0.5
    assert b_cand.outgroup_branch_fraction == 0.0
    assert b_cand.paradigm_ir_supported is False
    assert b_cand.combined_score == pytest.approx(b_cand.naturalness_log_prior, abs=1e-4)
    assert pol_pb.candidates[0].candidate_segment == "p"


@pytest.mark.skipif(
    not P2R2_PARADIGM_CKPT.exists(),
    reason="p2r2_paradigm_fus_6l checkpoint not present in checkout",
)
def test_b2_p2r2_paradigm_fus_6l_proto_west_p1_and_former_root_p17() -> None:
    """B2 live regression on p2r2_paradigm_fus_6l: Proto_West P1 (i wins), Former_Root P17 (no a/e)."""
    ckpt = CheckpointStore(P2R2_PARADIGM_CKPT).load()
    ws_ck = ckpt.workspace_session
    assert ws_ck is not None
    ws = FamilyWorkspace.from_checkpoint_state(
        ws_ck.wordlist_input,
        latest_snapshot=ws_ck.latest_snapshot,
        delta_journal=ws_ck.delta_journal,
        id_counters=ws_ck.id_counters,
    )

    p1 = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Proto_West", pattern_id="P1"),
        ws,
        "b2-live-p1",
    )
    assert p1.reflexes == ("e", "i")
    assert p1.candidates[0].candidate_segment == "i"
    assert p1.internal_reconstruction_signals == ()

    p17 = workspace_polarize(
        WorkspacePolarizeArgs(node_id="Former_Root", pattern_id="P17"),
        ws,
        "b2-live-p17",
    )
    assert p17.reflexes == ("o", "u")
    cand_segs = {c.candidate_segment for c in p17.candidates}
    assert "a" not in cand_segs and "e" not in cand_segs
    assert cand_segs == {"o", "u"}


# =============================================================================
# B3: unconditioned_prosodic_merger detects segmental-tier prosodic anchors
# =============================================================================


def _build_b3_open_vs_checked_vowel_split_ws(dataset_id: str) -> FamilyWorkspace:
    """Build 2-leaf workspace with prosodic split (open vs checked_stop_coda) on inline-tone vowels."""
    onsets = ("p", "t", "k", "m", "n", "l")
    stops = ("p", "t", "k", "p", "t", "k")
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    for idx, ons in enumerate(onsets, 1):
        # Open syllable -> L1 has 'á', L2 has 'a'
        concepts[f"OP{idx}"] = {
            "L1": (ons, "á"),
            "L2": (ons, "a"),
        }
    for idx, (ons, st) in enumerate(zip(onsets, stops), 1):
        # Checked stop coda -> L1 has 'à', L2 has 'a'
        concepts[f"CK{idx}"] = {
            "L1": (ons, "à", st),
            "L2": (ons, "a", st),
        }
    ws = _make_ws(dataset_id, ("L1", "L2"), concepts)
    _install_clusters(ws, tuple(concepts.keys()), ("L1", "L2"))

    dos = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws, f"{dataset_id}-dos")
    p_op = next(p for p in dos.disagreeing_patterns if p.reflexes == ("á", "a"))
    p_ck = next(p for p in dos.disagreeing_patterns if p.reflexes == ("à", "a"))
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            shared_claims=(
                WorkspaceSharedClaimSpec(pattern_id=p_op.pattern_id, proto_segment="a"),
                WorkspaceSharedClaimSpec(pattern_id=p_ck.pattern_id, proto_segment="a"),
            ),
        ),
        ws,
        f"{dataset_id}-asm",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit Root with merged *a for B3 prosodic-anchor critic test.",
            node_id="Root",
            hypothesis_id=asm.hypothesis_id,
        ),
        ws,
        f"{dataset_id}-commit",
    )
    return ws


@pytest.mark.parametrize(
    "prosodic_dsl",
    [
        "a > aː / _ @syllable_type:open",
        "a > ə / _ @syllable_type:checked_stop_coda",
        "a > ə / _ @unstressed",
        "a > aː / _ @final_syllable",
        "a[@stressed] > aː / _",
    ],
)
def test_b3_prosodic_anchor_on_segmental_tier_suppresses_unconditioned_prosodic_merger(
    prosodic_dsl: str,
) -> None:
    """B3: Segmental-tier rules with prosodic anchors clear unconditioned_prosodic_merger."""
    ws = _build_b3_open_vs_checked_vowel_split_ws("b3_pros_anchor")

    # Without outgoing prosodic rule, Check 2 fires.
    rep_before = evaluate_real_run_substance_v2(ws)
    assert any(
        f.check_kind == "unconditioned_prosodic_merger" for f in rep_before.findings
    )

    # Add a segmental-tier rule with a prosodic environment anchor -> Check 2 is suppressed!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Model open/checked/stress-conditioned vowel split on Root->L1.",
            parent_id="Root",
            child_id="L1",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Prosodically conditioned segmental vowel split.",
                    rule_id="PR1",
                    dsl=prosodic_dsl,
                ),
            ),
        ),
        ws,
        "b3-add-pros",
    )
    rep_after = evaluate_real_run_substance_v2(ws)
    assert not any(
        f.check_kind == "unconditioned_prosodic_merger" for f in rep_after.findings
    )


def test_b3_segmental_onset_coda_anchors_do_not_falsely_suppress_prosodic_merger() -> None:
    """B3: Plain segmental @onset/@coda anchors must NOT suppress unconditioned_prosodic_merger."""
    ws = _build_b3_open_vs_checked_vowel_split_ws("b3_seg_pos")
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add segmental-only @onset and @coda rules that are NOT prosodic anchors.",
            parent_id="Root",
            child_id="L1",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Onset voicing rule (segmental position, not prosodic).",
                    rule_id="SG1",
                    dsl="p > b / @onset _",
                ),
                OrderedSoundRuleSpec(
                    rationale="Coda lenition rule (segmental position, not prosodic).",
                    rule_id="SG2",
                    dsl="t > d / _ @coda",
                ),
            ),
        ),
        ws,
        "b3-add-seg",
    )
    rep = evaluate_real_run_substance_v2(ws)
    assert any(
        f.check_kind == "unconditioned_prosodic_merger" for f in rep.findings
    )


# =============================================================================
# B4a: Attempt #1 finalize_reconstruction wording matches Attempt #2 per-edge rule
# =============================================================================


def test_b4a_attempt1_finalize_rejection_states_actual_per_edge_attempt2_rule() -> None:
    """B4a: Attempt #1 rejection text states exact per-edge Attempt #2 rule, not vague global wording."""
    concepts: dict[str, dict[str, tuple[str, ...]]] = {
        f"C{i:02d}": {
            "L1": ("p", "a", "t", "a"),
            "L2": ("f", "e", "d", "u"),
        }
        for i in range(1, 11)
    }
    ws = _make_ws("b4a_msg", ("L1", "L2"), concepts)
    _commit_protos(ws, {"Root": {cid: ("p", "a", "t", "a") for cid in concepts}})
    ctx = FamilySessionContext(
        workspace=ws,
        thresholds=compute_compaction_thresholds(),
    )

    fin1 = finalize_reconstruction(
        FinalizeReconstructionArgs(
            rationale="Attempt #1 finalization with an empirical branch shortfall on Root->L2.",
        ),
        ctx,
        "b4a-fin1",
    )
    assert fin1.accepted is False
    expected_phrase = (
        "only for edges where each failing branch independently improves its "
        "exact_match_rate or residual_count since Attempt #1 "
        "(e2e_bled zero-fire gains don't count; regressed edges stay blocking)"
    )
    assert expected_phrase in fin1.summary
    assert "once measurable branch improvement is achieved" not in fin1.summary


# =============================================================================
# B5: _inherited_stress_policy suppresses contradictory unassigned_leaf_stress
# =============================================================================


def test_b5_inherited_ancestor_stress_policy_suppresses_contradictory_unassigned_leaf_stress() -> None:
    """B5: Ancestor STRESS> policy suppresses unassigned_leaf_stress while keeping residual gate."""
    # Tree: Root -> (L_OUT, Proto_A), Proto_A -> (L1, L2)
    # Root -> Proto_A defines STRESS > initial.
    # Proto_A proto-lexicon is unmarked (segmental); L1 & L2 have explicit initial stress.
    # Single-branch verifier sees stress_only_residual_count > 0 on Proto_A->L1,
    # but e2e already inherits STRESS > initial from Root->Proto_A!
    stems: dict[str, tuple[str, ...]] = {
        "C01": ("p", "a", "t", "a"),
        "C02": ("k", "o", "l", "a"),
        "C03": ("m", "u", "n", "i"),
        "C04": ("s", "e", "r", "o"),
        "C05": ("l", "a", "m", "u"),
        "C06": ("n", "i", "p", "o"),
        "C07": ("t", "u", "k", "a"),
        "C08": ("r", "o", "s", "i"),
    }
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    for cid, segs in stems.items():
        stressed = (segs[0], "ˈ" + segs[1], *segs[2:])
        concepts[cid] = {
            "L_OUT": stressed,  # Direct under Root with NO stress rule -> SHOULD still emit!
            "L1": stressed,     # Under Proto_A inheriting STRESS > initial -> suppressed!
            "L2": stressed,
        }
    ws = _make_ws(
        "b5_inherited_stress",
        ("L_OUT", "L1", "L2"),
        concepts,
        newick="(L_OUT,(L1,L2)Proto_A)Root;",
        min_concepts=10,
    )
    all_protos = {
        cid: stems[cid] if cid in stems else _PAD_STEMS[int(cid.split("_")[-1]) % len(_PAD_STEMS)]
        for cid in ws.wordlist_input.concept_ids
    }
    _commit_protos(ws, {"Root": dict(all_protos), "Proto_A": dict(all_protos)})
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Assign predictable initial stress on ancestor clade edge Root->Proto_A.",
            parent_id="Root",
            child_id="Proto_A",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Shared initial stress shift at Proto_A.",
                    rule_id="ST_CLADE",
                    dsl="STRESS > initial",
                ),
            ),
        ),
        ws,
        "b5-add-clade-stress",
    )

    rep = evaluate_real_run_substance_v2(ws)
    subjects = {f.subject_id for f in rep.findings}

    # Contradictory unassigned_leaf_stress on Proto_A->L1 and Proto_A->L2 are suppressed!
    assert "unassigned_leaf_stress:Proto_A->L1" not in subjects
    assert "unassigned_leaf_stress:Proto_A->L2" not in subjects
    # Residual gate STILL uses use_segmental_stress_gate -> NO blocking residual defects!
    assert not any(
        f.severity == "blocking" and f.edge_key in {"Proto_A->L1", "Proto_A->L2"}
        for f in rep.findings
    )
    # Direct branch Root->L_OUT (no ancestor stress policy) STILL emits unassigned_leaf_stress!
    assert "unassigned_leaf_stress:Root->L_OUT" in subjects


def test_b5_ancestor_stress_reset_to_none_restores_unassigned_leaf_stress() -> None:
    """B5: If an intermediate edge resets STRESS > none, descendant leaf edges still emit advisory."""
    stems: dict[str, tuple[str, ...]] = {
        f"C{i:02d}": ("p", "a", "t", "a") if i % 2 else ("k", "o", "l", "i")
        for i in range(1, 7)
    }
    concepts = {
        cid: {
            "L_OUT": segs,
            "L_MID": segs,
            "L1": (segs[0], "ˈ" + segs[1], *segs[2:]),
            "L2": (segs[0], "ˈ" + segs[1], *segs[2:]),
        }
        for cid, segs in stems.items()
    }
    ws = _make_ws(
        "b5_stress_reset",
        ("L_OUT", "L_MID", "L1", "L2"),
        concepts,
        newick="(L_OUT,(L_MID,(L1,L2)Proto_B)Proto_A)Root;",
        min_concepts=10,
    )
    all_protos = {
        cid: stems[cid] if cid in stems else _PAD_STEMS[int(cid.split("_")[-1]) % len(_PAD_STEMS)]
        for cid in ws.wordlist_input.concept_ids
    }
    _commit_protos(
        ws,
        {
            "Root": dict(all_protos),
            "Proto_A": dict(all_protos),
            "Proto_B": dict(all_protos),
        },
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Set initial stress on Root->Proto_A.",
            parent_id="Root",
            child_id="Proto_A",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Initial stress on Proto_A.",
                    rule_id="ST1",
                    dsl="STRESS > initial",
                ),
            ),
        ),
        ws,
        "b5-st1",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Reset stress policy to none on Proto_A->Proto_B.",
            parent_id="Proto_A",
            child_id="Proto_B",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Clear deterministic stress policy on Proto_B.",
                    rule_id="ST2",
                    dsl="STRESS > none",
                ),
            ),
        ),
        ws,
        "b5-st2",
    )

    rep = evaluate_real_run_substance_v2(ws)
    subjects = {f.subject_id for f in rep.findings}
    assert "unassigned_leaf_stress:Proto_B->L1" in subjects
    assert "unassigned_leaf_stress:Proto_B->L2" in subjects
