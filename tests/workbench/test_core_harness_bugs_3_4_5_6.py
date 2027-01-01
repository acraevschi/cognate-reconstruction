"""Targeted regression tests for Core Harness Bugs #3, #4, #5, and #6.

- Bug #4 (`state.py`): `board_delta.topology_changed` compares actual phylogenetic
  topology `(parent_id, children, is_leaf)` + node ID set only, staying `False` on
  `edit_branch_rules` / `commit_node_proto_lexicon` and `True` on `propose_clade`,
  `dissolve_clade`, `move_subclade`, and `reroot_tree`.
- Bug #3 (`topology.py`): `_detect_merger_pairs` polarity-consistent distinguishing_taxa
  prevents cross-polarity pollution/double-counting, and `diagnose_root_asymmetries`
  exact Dollo-excess guard suppresses false `impossible_unconditioned_split` penalties
  from polyphyletic parallel mergers/apocope.
- Bug #5 (`forward_engine.py`): `STRESS > <policy>_polysyllabic` and
  `STRESS > <policy> / polysyllabic` leave monosyllables unmarked for real-world CLDF
  fieldwork conventions while preserving 100% SynthPhylo parity on existing policies.
- Bug #6 (`workspace_tools.py`): `finalize_reconstruction` Attempt #2 enforces per-edge
  genuine improvement (closing the cross-edge loophole) and blocks illusory gains that
  rely solely on newly added `e2e_bled` zero-fire rules, while preserving Attempt #3/#4
  convergence without deadlock.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cognate_reconstruction.agent.compaction import compute_compaction_thresholds
from cognate_reconstruction.agent.family_orchestrator import FamilySessionContext
from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    OrderedSoundRuleSpec,
    edit_branch_rules,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    FinalizeReconstructionArgs,
    finalize_reconstruction,
)
from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    is_stress_shift_dsl,
    is_stress_shift_rule,
)
from cognate_reconstruction.schemas.forward import ForwardRuleOperation, ProsodicTier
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
from cognate_reconstruction.traversal.checkpoint import CheckpointStore
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    _extract_correspondence_patterns,
    diagnose_root_asymmetries,
    dissolve_clade,
    move_subclade,
    propose_clade,
    reroot_tree,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
AZTECAN_CKPT = (
    REPO_ROOT / "runs" / "davletshinaztecan_20261231_162513_cbe95e" / "checkpoint.json"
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

    forms: list[InputForm] = []
    concept_ids = tuple(sorted(padded))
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


def _load_aztecan_ws(at_rev: int | None = None) -> FamilyWorkspace:
    cp = CheckpointStore(AZTECAN_CKPT).load()
    assert cp is not None and cp.workspace_session is not None
    sess = cp.workspace_session
    ws = FamilyWorkspace.from_checkpoint_state(
        wordlist_input=sess.wordlist_input,
        latest_snapshot=sess.latest_snapshot,
        delta_journal=sess.delta_journal,
        id_counters=sess.id_counters,
        stored_node_hypotheses=sess.stored_node_hypotheses,
        units_v3_id_maps=sess.units_v3_id_maps,
    )
    if at_rev is not None:
        snap_r = ws.get_snapshot(at_rev)
        return FamilyWorkspace.from_checkpoint_state(
            wordlist_input=sess.wordlist_input,
            latest_snapshot=snap_r,
            delta_journal=[d for d in sess.delta_journal if d.rev <= at_rev],
            id_counters=sess.id_counters,
            stored_node_hypotheses=sess.stored_node_hypotheses,
            units_v3_id_maps=sess.units_v3_id_maps,
        )
    return ws


# =============================================================================
# Bug #4: board_delta.topology_changed tracks actual phylogenetic topology only
# =============================================================================


def test_bug4_topology_changed_tracks_structure_not_node_metrics() -> None:
    """edit_branch_rules & commit_node_proto_lexicon set topology_changed=False; structural ops set True."""
    concepts = {
        "C01": {
            "A": ("p", "a", "t", "a"),
            "B": ("p", "a", "t", "a"),
            "C": ("f", "a", "t", "a"),
            "D": ("f", "a", "t", "a"),
            "E": ("p", "a", "k", "a"),
        },
        "C02": {
            "A": ("p", "i", "n", "a"),
            "B": ("p", "i", "n", "a"),
            "C": ("f", "i", "n", "a"),
            "D": ("f", "i", "n", "a"),
            "E": ("p", "i", "n", "a"),
        },
    }
    ws = _make_ws("bug4_topo_changed", ("A", "B", "C", "D", "E"), concepts)

    # 1. propose_clade -> topology_changed=True & topology_ascii emitted
    prop_ab = propose_clade(
        ws,
        rationale="Group A and B under Proto_AB.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
    )
    assert prop_ab["board_delta"].topology_changed is True
    assert prop_ab["board_delta"].topology_ascii is not None

    prop_cd = propose_clade(
        ws,
        rationale="Group C and D under Proto_CD.",
        parent_id="Root",
        children=("C", "D"),
        proposed_node_id="Proto_CD",
    )
    assert prop_cd["board_delta"].topology_changed is True
    assert prop_cd["board_delta"].topology_ascii is not None

    # 2. edit_branch_rules (append, replace, remove, batch_set) updates defining_rule_ids on node
    #    but MUST keep topology_changed=False and topology_ascii=None!
    ed_append = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add p > f on Root->Proto_CD.",
            parent_id="Root",
            child_id="Proto_CD",
            action="append",
            rules=(OrderedSoundRuleSpec(rationale="Lenition p>f.", rule_id="R1", dsl="p > f / _"),),
        ),
        ws,
        "ed-1",
    )
    assert ed_append.board_delta.topology_changed is False
    assert ed_append.board_delta.topology_ascii is None
    assert "Root->Proto_CD" in ed_append.board_delta.updated_edges

    ed_batch = edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Batch-set rule on Proto_AB->A.",
            parent_id="Proto_AB",
            child_id="A",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Voicing lenition t > d.", rule_id="R2", dsl="t > d / _"),),
        ),
        ws,
        "ed-2",
    )
    assert ed_batch.board_delta.topology_changed is False
    assert ed_batch.board_delta.topology_ascii is None

    # 3. commit_node_proto_lexicon -> topology_changed=False & topology_ascii=None
    commit_res = _commit_protos(
        ws,
        {"Proto_AB": {"C01": ("p", "a", "t", "a"), "C02": ("p", "i", "n", "a")}},
    )
    assert commit_res.board_delta.topology_changed is False
    assert commit_res.board_delta.topology_ascii is None

    # 4. set_board_focus -> topology_changed=False
    focus_res = ws.set_board_focus("Focus on Proto_AB.", ("Proto_AB",))
    assert focus_res.board_delta.topology_changed is False
    assert focus_res.board_delta.topology_ascii is None

    # 5. move_subclade -> topology_changed=True & topology_ascii emitted
    mv = move_subclade(
        ws,
        rationale="Move E under Proto_AB.",
        node_id="E",
        new_parent_id="Proto_AB",
    )
    assert mv["board_delta"].topology_changed is True
    assert mv["board_delta"].topology_ascii is not None

    # 6. reroot_tree (split_edge & promote_node_to_root) -> topology_changed=True
    rr_split = reroot_tree(
        ws,
        rationale="Reroot on Proto_AB->E edge.",
        asymmetry_evidence_summary="Testing split_edge topology_changed flag.",
        target_mode="split_edge",
        edge_parent_id="Proto_AB",
        edge_child_id="E",
    )
    assert rr_split["board_delta"].topology_changed is True
    assert rr_split["board_delta"].topology_ascii is not None

    rr_prom = reroot_tree(
        ws,
        rationale="Promote Proto_AB to Root.",
        asymmetry_evidence_summary="Testing promote_node_to_root topology_changed flag.",
        target_mode="promote_node_to_root",
        promote_node_id="Proto_AB",
    )
    assert rr_prom["board_delta"].topology_changed is True
    assert rr_prom["board_delta"].topology_ascii is not None

    # 7. dissolve_clade -> topology_changed=True & topology_ascii emitted
    diss = dissolve_clade(
        ws,
        rationale="Dissolve Proto_CD.",
        node_id="Proto_CD",
        conflict_evidence_summary="Testing dissolve_clade topology_changed flag.",
    )
    assert diss["board_delta"].topology_changed is True
    assert diss["board_delta"].topology_ascii is not None


# =============================================================================
# Bug #3: diagnose_root_asymmetries polarity consistency & Dollo-excess guard
# =============================================================================


def test_bug3_merger_polarity_filtering_and_dollo_excess_guard() -> None:
    """Inverted-polarity single-leaf innovation never pollutes merger_pairs; polyphyletic parallel drift fires 0 impossible splits."""
    # Topology: (((A, B)N_AB, (C, D)N_CD)N_ABCD, E)Root
    # - True basal merger in N_ABCD: {*ɨ, *i} > i (E retains o vs i cleanly across 6+6 stems).
    # - Polyphyletic parallel vowel shortening *aː > a in {B, D, E} (1 leaf per subtree + outgroup E):
    #   minimum Dollo transitions = 3 on EVERY rooting -> MUST fire 0 impossible_unconditioned_split!
    # - Secondary cross-clade tɬ/t contrast on N_AB (tɬ vs t) with C innovating private t > r on 2 words:
    #   C's ('t', 'r') MUST NOT pollute ('tɬ', 't') distinguishing_taxa or cause double-counting!
    taxa = ("A", "B", "C", "D", "E")
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}

    # 6 stems with *ɨ (N_ABCD='i', E='o') and 6 stems with *i (all='i') -> true basal merger in N_ABCD!
    stems_yi = [
        ("m", "X", "k", "u"),
        ("p", "X", "l", "u"),
        ("k", "X", "n", "u"),
        ("s", "X", "m", "u"),
        ("n", "X", "p", "u"),
        ("w", "X", "l", "u"),
    ]
    for idx, st in enumerate(stems_yi, 1):
        concepts[f"YI_{idx}"] = {
            t: tuple(("o" if t == "E" else "i") if ch == "X" else ch for ch in st)
            for t in taxa
        }
    stems_i = [
        ("m", "i", "s", "u"),
        ("p", "i", "n", "u"),
        ("k", "i", "m", "u"),
        ("s", "i", "l", "u"),
        ("n", "i", "k", "u"),
        ("w", "i", "p", "u"),
    ]
    for idx, st in enumerate(stems_i, 1):
        concepts[f"II_{idx}"] = {t: st for t in taxa}

    # 4 stems with *aː shortened in parallel by polyphyletic {B, D, E} -> a, kept aː in {A, C};
    # paired with 4 stems with *a (all='a').
    stems_aa = [
        ("p", "A", "m", "u"),
        ("k", "A", "l", "u"),
        ("m", "A", "n", "u"),
        ("s", "A", "p", "u"),
    ]
    for idx, st in enumerate(stems_aa, 1):
        concepts[f"AA_{idx}"] = {
            t: tuple(("aː" if t in {"A", "C"} else "a") if ch == "A" else ch for ch in st)
            for t in taxa
        }
    stems_a = [
        ("p", "a", "k", "u"),
        ("k", "a", "m", "u"),
        ("m", "a", "l", "u"),
        ("s", "a", "n", "u"),
    ]
    for idx, st in enumerate(stems_a, 1):
        concepts[f"A_{idx}"] = {t: st for t in taxa}

    # 3 stems with tɬ in {A, B}, t in {C, D, E}; 3 stems with t everywhere;
    # plus 2 stems with t in {A, B, D, E} and private r in C!
    stems_tl = [("T", "o", "k", "u"), ("T", "u", "m", "u"), ("T", "e", "n", "u")]
    for idx, st in enumerate(stems_tl, 1):
        concepts[f"TL_{idx}"] = {
            t: tuple(("tɬ" if t in {"A", "B"} else "t") if ch == "T" else ch for ch in st)
            for t in taxa
        }
    stems_t = [("t", "o", "l", "u"), ("t", "u", "k", "u"), ("t", "e", "m", "u")]
    for idx, st in enumerate(stems_t, 1):
        concepts[f"TT_{idx}"] = {t: st for t in taxa}
    stems_tr = [("T", "o", "p", "u"), ("T", "e", "l", "u")]
    for idx, st in enumerate(stems_tr, 1):
        concepts[f"TR_{idx}"] = {
            t: tuple(("r" if t == "C" else "t") if ch == "T" else ch for ch in st)
            for t in taxa
        }

    ws = _make_ws(
        "bug3_polarity_and_dollo",
        taxa,
        concepts,
        newick="(((A,B)N_AB,(C,D)N_CD)N_ABCD,E)Root;",
    )
    _, mergers = _extract_correspondence_patterns(ws)
    # 1. Polarity guard: NO ('tɬ', 't') merger pair may include C in distinguishing_taxa,
    #    and only ONE canonical ('tɬ', 't') -> 't' pair survives after subsumption folding!
    tl_pairs = [
        m
        for m in mergers
        if m.merged_reflex == "t" and set(m.distinguished_reflexes) == {"tɬ", "t"}
    ]
    assert len(tl_pairs) == 1
    assert tl_pairs[0].distinguishing_taxa == frozenset({"A", "B"})
    assert "C" not in tl_pairs[0].distinguishing_taxa

    # 2. Dollo-excess guard: polyphyletic parallel vowel shortening {B, D, E} (a vs aː)
    #    MUST NOT fire impossible_unconditioned_split on ANY candidate rooting!
    diag = diagnose_root_asymmetries(ws, max_candidates=20)
    for cand in diag["ranked_candidates"]:
        assert not any(
            "a -> {a, aː}" in w or "a -> {aː, a}" in w
            for w in cand["impossible_split_witnesses"]
        ), f"Polyphyletic parallel shortening falsely fired imp on {cand['candidate_id']}: {cand['impossible_split_witnesses']}"

    # True basal root N_ABCD<->E ranks #1 cleanly!
    top = diag["ranked_candidates"][0]
    assert top["is_current_root"] is True
    assert {frozenset(st) for st in top["primary_subtrees"]} == {
        frozenset({"A", "B", "C", "D"}),
        frozenset({"E"}),
    }


@pytest.mark.skipif(not AZTECAN_CKPT.exists(), reason="Davletshin Aztecan checkpoint not present")
def test_bug3_aztecan_checkpoint_ranks_true_root_first_at_rev30_and_final() -> None:
    """Replay Davletshin Aztecan rev 30 and final: true root PGA<->Pochutec ranks #1."""
    for rev in (30, None):
        ws = _load_aztecan_ws(at_rev=rev)
        diag = diagnose_root_asymmetries(ws, max_candidates=20)
        top = diag["ranked_candidates"][0]
        assert top["candidate_id"] == "split_edge:Proto_General_Aztecan<->Pochutec"
        assert top["is_current_root"] is True
        # Neither corrupted duplicate P8+P46 nor polyphyletic P31+P34 may fire on true root
        assert not any("a -> {a, aː}" in w for w in top["impossible_split_witnesses"])
        assert sum("t -> {tɬ, t}" in w for w in top["impossible_split_witnesses"]) <= 1
        nahuatl = next(
            c
            for c in diag["ranked_candidates"]
            if c["candidate_id"] == "split_edge:Proto_General_Aztecan->Proto_Nahuatl"
        )
        assert top["impossible_unconditioned_split_count"] < nahuatl["impossible_unconditioned_split_count"]
        assert top["total_asymmetry_score"] > nahuatl["total_asymmetry_score"]


# =============================================================================
# Bug #5: Polysyllabic-only STRESS policies & backward-compatible monosyllables
# =============================================================================


def test_bug5_polysyllabic_stress_policies_and_cascade_resync() -> None:
    """Polysyllabic-only STRESS policies leave monosyllables unmarked while preserving SynthPhylo defaults."""
    eng = ForwardRuleEngine()

    # 1. Existing policies MUST still mark monosyllables (SynthPhylo English/Turkish parity!)
    for base_pol in ("initial", "penultimate", "final", "weight_sensitive"):
        r_base = eng.parse(f"STRESS > {base_pol}", rule_id=f"B_{base_pol}")
        assert eng.apply_rule(r_base, ("w", "i", "ts")).output_segments == ("w", "ˈi", "ts")
        assert eng.apply_rule(r_base, ("e", "s", "-", "t")).output_segments == ("ˈe", "s", "-", "t")

    # 2. All 4 *_polysyllabic policies AND `/ polysyllabic` / `/ @polysyllabic` aliases parse cleanly
    for base_pol in ("initial", "penultimate", "final", "weight_sensitive"):
        for dsl in (
            f"STRESS > {base_pol}_polysyllabic",
            f"STRESS > {base_pol} / polysyllabic",
            f"STRESS > {base_pol} / @polysyllabic",
        ):
            parsed = eng.parse(dsl, rule_id="ST_POLY")
            assert parsed.operation == ForwardRuleOperation.SUBSTITUTE
            assert parsed.tier == ProsodicTier.SYLLABLE
            assert is_stress_shift_dsl(dsl)
            assert is_stress_shift_rule(parsed)
            assert parsed.replacements[0].literal == f"{base_pol}_polysyllabic"

            # Monosyllables (bare, affixed, or pre-stressed) stay/become UNMARKED!
            assert eng.apply_rule(parsed, ("w", "i", "ts")).output_segments == ("w", "i", "ts")
            assert eng.apply_rule(parsed, ("o", "n")).output_segments == ("o", "n")
            assert eng.apply_rule(parsed, ("e", "s", "-", "t")).output_segments == ("e", "s", "-", "t")
            assert eng.apply_rule(parsed, ("ˈe", "s", "-", "t")).output_segments == ("e", "s", "-", "t")

    # Invalid stress rules remain rejected
    for bad_dsl in (
        "STRESS > none / polysyllabic",
        "STRESS > bogus / polysyllabic",
        "STRESS > final / _ #",
    ):
        with pytest.raises(ValueError):
            eng.parse(bad_dsl)

    # 3. Polysyllabic words & compounds receive exact base-policy stress placement
    assert eng.apply_rule(
        eng.parse("STRESS > final_polysyllabic"), ("n", "e", "k", "e", "s")
    ).output_segments == ("n", "e", "k", "ˈe", "s")
    assert eng.apply_rule(
        eng.parse("STRESS > initial / polysyllabic"), ("p", "a", "t", "ˈa", "k", "a")
    ).output_segments == ("p", "ˈa", "t", "a", "k", "a")
    assert eng.apply_rule(
        eng.parse("STRESS > penultimate / @polysyllabic"), ("p", "ˈa", "t", "a", "k", "a")
    ).output_segments == ("p", "a", "t", "ˈa", "k", "a")
    assert eng.apply_rule(
        eng.parse("STRESS > weight_sensitive_polysyllabic"), ("p", "a", "t", "a", "n", "k", "a")
    ).output_segments == ("p", "a", "t", "ˈa", "n", "k", "a")
    # 2-syllable compound p a + k a has total_word_syls == 2 -> right-headed primary ˈ for final_polysyllabic
    assert eng.apply_rule(
        eng.parse("STRESS > final_polysyllabic"), ("p", "a", "+", "k", "a")
    ).output_segments == ("p", "ˌa", "+", "k", "ˈa")

    # 4. Cascade resync: apocope reducing 2-syl -> 1-syl strips ˈ automatically under final_polysyllabic,
    #    while epenthesis expanding 1-syl -> 2-syl adds ˈ automatically!
    cascade_apocope = (
        eng.parse("STRESS > final_polysyllabic", rule_id="S1"),
        eng.parse("i > Ø / _ #", rule_id="R_APOC"),
    )
    tr_mono = eng.apply_cascade(cascade_apocope, ("e", "s", "-", "t", "i"), concept_id="BLOOD")
    assert tr_mono.steps[0].output_segments == ("e", "s", "-", "t", "ˈi")
    assert tr_mono.predicted_segments == ("e", "s", "-", "t")

    tr_poly = eng.apply_cascade(cascade_apocope, ("n", "e", "k", "e", "s", "i"), concept_id="EAR")
    assert tr_poly.predicted_segments == ("n", "e", "k", "ˈe", "s")

    cascade_epen = (
        eng.parse("STRESS > final / polysyllabic", rule_id="S2"),
        eng.parse("Ø > a / t _ #", rule_id="R_EPEN"),
    )
    tr_epen = eng.apply_cascade(cascade_epen, ("k", "a", "t"), concept_id="EP")
    assert tr_epen.steps[0].output_segments == ("k", "a", "t")
    assert tr_epen.predicted_segments == ("k", "a", "t", "ˈa")


# =============================================================================
# Bug #6: Attempt #2 per-edge improvement + e2e_bled guard in workspace_tools
# =============================================================================


def _build_two_failing_edges_ws() -> FamilyWorkspace:
    """Build Root(A, B, C) where Root->A = 3/10 (0.30) and Root->B = 3/10 (0.30), Root->C = 10/10."""
    stems = [
        ("p", "a", "t", "a"),  # C01: A/B match
        ("k", "a", "n", "a"),  # C02: A/B match
        ("l", "u", "n", "a"),  # C03: A/B match
        ("m", "e", "r", "a"),  # C04: A has k- (fixable with m>k/#_), B has x- (fixable with m>x/#_)
        ("s", "o", "l", "a"),  # C05: A/B diverge
        ("n", "u", "r", "i"),  # C06: A/B diverge
        ("l", "a", "m", "o"),  # C07: A/B diverge
        ("r", "a", "n", "i"),  # C08: A/B diverge
        ("w", "o", "n", "a"),  # C09: A/B diverge
        ("j", "u", "l", "i"),  # C10: A/B diverge
    ]
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    root_p: dict[str, tuple[str, ...]] = {}
    for idx, st in enumerate(stems, 1):
        cid = f"C{idx:02d}"
        root_p[cid] = st
        if idx <= 3:
            a_form, b_form = st, st
        elif idx == 4:
            a_form = ("k", *st[1:])
            b_form = ("x", *st[1:])
        else:
            a_form = ("q", "χ", "ʔ", "q", "χ", "ʔ")
            b_form = ("χ", "q", "ʔ", "χ", "q", "ʔ")
        concepts[cid] = {"A": a_form, "B": b_form, "C": st}
    ws = _make_ws("bug6_per_edge", ("A", "B", "C"), concepts)
    _install_clusters(ws, tuple(sorted(concepts)), ("A", "B", "C"))
    _commit_protos(ws, {"Root": root_p})
    return ws


def test_bug6_attempt2_requires_per_edge_improvement_and_blocks_untouched_edge() -> None:
    """Improving Root->A on Attempt #2 downgrades ONLY Root->A; untouched Root->B stays blocking until Attempt #3."""
    ws = _build_two_failing_edges_ws()
    ctx = FamilySessionContext(ws, thresholds=compute_compaction_thresholds())

    # Attempt #1: both Root->A (0.30) and Root->B (0.30) block
    f1 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #1 with two failing edges."),
        ctx,
        "b6-1",
    )
    assert f1.accepted is False
    assert {d.edge_key for d in f1.blocking_defects} == {"Root->A", "Root->B"}

    # Improve ONLY Root->A (0.30 -> 0.40); leave Root->B completely untouched (0.30)!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Fix C04 on Root->A only.",
            parent_id="Root",
            child_id="A",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="m>k initially.", rule_id="FIX_A", dsl="m > k / # _"),),
        ),
        ws,
        "fix-a-only",
    )

    # Attempt #2: Root->A downgrades cleanly, while UNTOUCHED Root->B STAYS BLOCKING!
    f2 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #2 after improving A only while leaving B untouched."),
        ctx,
        "b6-2",
    )
    assert f2.accepted is False
    assert [d.edge_key for d in f2.blocking_defects] == ["Root->B"]
    assert "Attempt #2 kept" in f2.summary
    assert any(
        a.edge_key == "Root->A" and a.evidence.get("downgraded_post_repair") is True
        for a in f2.advisory_warnings
    )

    # Attempt #3 (non-regressed): converges cleanly without infinite deadlock!
    f3 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #3 finalizing irreducible residuals."),
        ctx,
        "b6-3",
    )
    assert f3.accepted is True
    assert f3.blocking_defects == ()
    assert f3.substance_v2_report.zero_improvement_downgraded_edges == ("Root->B",)


def test_bug6_attempt2_blocks_e2e_bled_only_improvement_below_and_crossing_threshold() -> None:
    """Attempt #2 rejects edges whose ONLY gain since Attempt #1 came from newly added e2e_bled zero-fire rules."""

    def _build_e2e_bled_ws(*, initial_matching_a: int) -> FamilyWorkspace:
        # Tree: ((A, B)Sub, C)Root.
        # Root->Sub has `p > f / # _` so Root never sends initial `p` into Sub->A.
        # Stale Sub proto-lexicon STILL has `p` on C05 (and C06), whereas A has `b` on C05!
        # Adding `p > b / # _` on Sub->A fires locally from stale Sub proto (raising local exact
        # count by +1), while firing 0 times end-to-end from Root (`e2e_bled`)!
        stems = [
            ("k", "a", "t", "a"),  # C01
            ("t", "a", "n", "a"),  # C02
            ("l", "u", "n", "a"),  # C03
            ("s", "o", "l", "a"),  # C04
            ("p", "a", "m", "a"),  # C05: e2e_bled target! Root has p, Root->Sub has p>f, stale Sub has p, A has b!
            ("n", "u", "r", "i"),  # C06
            ("l", "a", "m", "o"),  # C07
            ("r", "a", "n", "i"),  # C08
            ("w", "o", "n", "a"),  # C09
            ("j", "u", "l", "i"),  # C10
        ]
        concepts: dict[str, dict[str, tuple[str, ...]]] = {}
        root_p: dict[str, tuple[str, ...]] = {}
        sub_p: dict[str, tuple[str, ...]] = {}
        for idx, st in enumerate(stems, 1):
            cid = f"C{idx:02d}"
            root_p[cid] = st
            sub_p[cid] = st  # stale on C05 (still 'p' despite Root->Sub p>f!)
            if idx <= initial_matching_a:
                a_form = st
            elif idx == 5:
                a_form = ("b", *st[1:])
            else:
                a_form = ("q", "χ", "ʔ", "q", "χ", "ʔ")
            b_form = ("f", *st[1:]) if idx == 5 else st
            concepts[cid] = {"A": a_form, "B": b_form, "C": st}
        ws = _make_ws("bug6_e2e_bled", ("A", "B", "C"), concepts, newick="((A,B)Sub,C)Root;")
        _install_clusters(ws, tuple(sorted(concepts)), ("A", "B", "C"))
        _commit_protos(ws, {"Root": root_p, "Sub": sub_p})
        edit_branch_rules(
            EditBranchRulesArgs(
                rationale="Root->Sub lenition p > f / # _ (bleeds downstream p-rules end-to-end).",
                parent_id="Root",
                child_id="Sub",
                action="batch_set",
                rules=(OrderedSoundRuleSpec(rationale="Clade p>f.", rule_id="CLADE_PF", dsl="p > f / # _"),),
            ),
            ws,
            "add-clade-pf",
        )
        return ws

    # Case A: Sub->A goes 0.30 -> 0.40 (still < 0.50) ONLY via e2e_bled rule -> Attempt #2 MUST STAY BLOCKING!
    ws_below = _build_e2e_bled_ws(initial_matching_a=3)
    ctx_below = FamilySessionContext(ws_below, thresholds=compute_compaction_thresholds())
    b1 = finalize_reconstruction(FinalizeReconstructionArgs(rationale="Attempt #1 below 0.50."), ctx_below, "eb-1")
    assert b1.accepted is False
    assert [d.edge_key for d in b1.blocking_defects] == ["Sub->A"]

    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add e2e-bled local rule p > b / # _ on Sub->A.",
            parent_id="Sub",
            child_id="A",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Bled rule.", rule_id="BLED_PB", dsl="p > b / # _"),),
        ),
        ws_below,
        "add-bled-below",
    )
    b2 = finalize_reconstruction(FinalizeReconstructionArgs(rationale="Attempt #2 with e2e_bled gain only."), ctx_below, "eb-2")
    assert b2.accepted is False
    assert [d.edge_key for d in b2.blocking_defects] == ["Sub->A"]
    assert "e2e_bled" in b2.summary

    # Case B: Sub->A crosses 0.40 -> 0.50 ONLY via e2e_bled rule -> Attempt #2 MUST block e2e_bled:BLED_PB!
    ws_cross = _build_e2e_bled_ws(initial_matching_a=4)
    ctx_cross = FamilySessionContext(ws_cross, thresholds=compute_compaction_thresholds())
    c1 = finalize_reconstruction(FinalizeReconstructionArgs(rationale="Attempt #1 at 0.40."), ctx_cross, "ec-1")
    assert c1.accepted is False
    assert [d.edge_key for d in c1.blocking_defects] == ["Sub->A"]

    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add e2e-bled rule p > b / # _ pushing Sub->A from 0.40 to 0.50 locally only.",
            parent_id="Sub",
            child_id="A",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Bled rule.", rule_id="BLED_PB", dsl="p > b / # _"),),
        ),
        ws_cross,
        "add-bled-cross",
    )
    c2 = finalize_reconstruction(FinalizeReconstructionArgs(rationale="Attempt #2 crossing 0.50 via e2e_bled."), ctx_cross, "ec-2")
    assert c2.accepted is False
    assert any(
        d.subject_id == "e2e_bled:BLED_PB" and d.evidence.get("blocked_e2e_bled_attempt2_repair") is True
        for d in c2.blocking_defects
    )
    assert "e2e_bled" in c2.summary

    # Attempt #3 does not deadlock!
    c3 = finalize_reconstruction(FinalizeReconstructionArgs(rationale="Attempt #3 non-deadlock escape."), ctx_cross, "ec-3")
    assert c3.accepted is True


@pytest.mark.skipif(not AZTECAN_CKPT.exists(), reason="Davletshin Aztecan checkpoint not present")
def test_bug6_aztecan_checkpoint_attempt2_blocks_untouched_and_e2e_bled_edges() -> None:
    """Replay Davletshin Aztecan rev 50 -> rev 53: Attempt #2 blocks untouched Pochutec/Jalupa + e2e_bled:r29."""
    ws50 = _load_aztecan_ws(at_rev=50)
    ctx = FamilySessionContext(ws50, thresholds=compute_compaction_thresholds())
    f1 = finalize_reconstruction(FinalizeReconstructionArgs(rationale="Aztecan Attempt #1."), ctx, "az-1")
    assert f1.accepted is False
    assert {d.edge_key for d in f1.blocking_defects} == {
        "Root->Pochutec",
        "Proto_General_Aztecan->Proto_Nahuat",
        "Proto_Nahuatl->ClassicalNahuatl",
        "Proto_Nahuat->JalupaNahuat",
        "Proto_Nahuat->MecayapanNahuat",
    }

    ctx.workspace = _load_aztecan_ws(at_rev=53)
    f2 = finalize_reconstruction(FinalizeReconstructionArgs(rationale="Aztecan Attempt #2."), ctx, "az-2")
    assert f2.accepted is False
    assert {d.subject_id for d in f2.blocking_defects} == {
        "Root->Pochutec",
        "Proto_Nahuat->JalupaNahuat",
        "e2e_bled:r29",
    }
    assert f2.substance_v2_report.downgraded_post_repair_count == 2
    assert f2.substance_v2_report.e2e_bled_crossed_edges == ("Proto_Nahuat->MecayapanNahuat",)

    f3 = finalize_reconstruction(FinalizeReconstructionArgs(rationale="Aztecan Attempt #3."), ctx, "az-3")
    assert f3.accepted is True
    assert f3.substance_v2_report.zero_improvement_downgraded_edges == (
        "Proto_Nahuat->JalupaNahuat",
        "Root->Pochutec",
    )
    assert f3.substance_v2_report.e2e_bled_crossed_edges == ("Proto_Nahuat->MecayapanNahuat",)


# =============================================================================
# Opus 5.5 Review Follow-Up Tests (#1-#5 + #8)
# =============================================================================


def test_review1_finalize_baselines_persist_across_orchestrator_checkpoint_roundtrip() -> None:
    """All 5 finalize baseline dicts persist in WorkspaceSessionCheckpoint (and old v4.0 JSON defaults cleanly)."""
    import json

    from cognate_reconstruction.agent.family_orchestrator import FamilySessionOrchestrator
    from cognate_reconstruction.traversal.checkpoint import WorkspaceSessionCheckpoint

    ws = _build_two_failing_edges_ws()

    class _DummyProvider:
        def complete(self, *args, **kwargs):  # pragma: no cover
            raise NotImplementedError

    orch = FamilySessionOrchestrator(_DummyProvider(), ws)  # type: ignore[arg-type]
    # Attempt #1 rejection populates first_* and last_* baselines
    f1 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #1 populating persisted finalize baselines."),
        orch.session_context,
        "r1-f1",
    )
    assert f1.accepted is False
    orch.session_context.last_finalize_e2e_bled_rule_apps = {"Root->A": {"R_BLED": 2}}

    cp_state = orch.export_workspace_checkpoint_state()
    assert cp_state.first_finalize_branch_exact_rates == {"Root->A": 0.3, "Root->B": 0.3}
    assert cp_state.first_finalize_branch_residual_counts == {"Root->A": 7, "Root->B": 7}
    assert cp_state.last_finalize_branch_exact_rates == {"Root->A": 0.3, "Root->B": 0.3}
    assert cp_state.last_finalize_branch_residual_counts == {"Root->A": 7, "Root->B": 7}
    assert cp_state.last_finalize_e2e_bled_rule_apps == {"Root->A": {"R_BLED": 2}}

    # Full JSON round-trip + resume preserves all 5 dicts
    raw_json = cp_state.model_dump_json()
    reloaded_state = WorkspaceSessionCheckpoint.model_validate_json(raw_json)
    resumed = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        _DummyProvider(),  # type: ignore[arg-type]
        reloaded_state,
    )
    assert resumed.session_context.finalize_rejection_count == 1
    assert resumed.session_context.first_finalize_branch_exact_rates == {"Root->A": 0.3, "Root->B": 0.3}
    assert resumed.session_context.first_finalize_branch_residual_counts == {"Root->A": 7, "Root->B": 7}
    assert resumed.session_context.last_finalize_branch_exact_rates == {"Root->A": 0.3, "Root->B": 0.3}
    assert resumed.session_context.last_finalize_branch_residual_counts == {"Root->A": 7, "Root->B": 7}
    assert resumed.session_context.last_finalize_e2e_bled_rule_apps == {"Root->A": {"R_BLED": 2}}

    # Backward compatibility: older v4.0 JSON without the 3 new fields validates with empty defaults
    legacy_dict = json.loads(raw_json)
    for k in (
        "last_finalize_branch_exact_rates",
        "last_finalize_branch_residual_counts",
        "last_finalize_e2e_bled_rule_apps",
    ):
        legacy_dict.pop(k, None)
    legacy_cp = WorkspaceSessionCheckpoint.model_validate_json(json.dumps(legacy_dict))
    assert legacy_cp.last_finalize_branch_exact_rates == {}
    assert legacy_cp.last_finalize_branch_residual_counts == {}
    assert legacy_cp.last_finalize_e2e_bled_rule_apps == {}

    # Attempt #2 AFTER resume STILL enforces per-edge improvement using restored baselines!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Fix C04 on Root->A only after checkpoint resume.",
            parent_id="Root",
            child_id="A",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Fix C04 m>k.", rule_id="FIX_A", dsl="m > k / # _"),),
        ),
        resumed.workspace,
        "resumed-fix-a",
    )
    f2 = finalize_reconstruction(
        FinalizeReconstructionArgs(rationale="Attempt #2 post-resume with A improved and B untouched."),
        resumed.session_context,
        "r1-f2",
    )
    assert f2.accepted is False
    assert [d.edge_key for d in f2.blocking_defects] == ["Root->B"]
    assert any(
        a.edge_key == "Root->A" and a.evidence.get("downgraded_post_repair") is True
        for a in f2.advisory_warnings
    )


def test_review2_polysyllabic_stress_discoverability_in_prompts_and_critic() -> None:
    """Prompts and substance_critic unassigned_leaf_stress surface *_polysyllabic / '/ polysyllabic'."""
    from cognate_reconstruction.agent.family_orchestrator import load_family_workspace_instructions
    from cognate_reconstruction.evaluation.substance_critic import evaluate_real_run_substance_v2

    ws_prompt = load_family_workspace_instructions()
    assert "STRESS > initial | penultimate | final | weight_sensitive | none" in ws_prompt
    assert "final_polysyllabic" in ws_prompt
    assert "STRESS > final / polysyllabic" in ws_prompt

    agent_md = (
        REPO_ROOT / ".agents" / "plugins" / "cognate-reconstructor" / "agents" / "comparative-reconstructor.md"
    ).read_text(encoding="utf-8")
    assert "STRESS > initial | penultimate | final | weight_sensitive | none" in agent_md
    assert "final_polysyllabic" in agent_md
    assert "STRESS > final / polysyllabic" in agent_md

    # Leaf L_FIELD marks final stress on 100% of polysyllables while leaving 100% of monosyllables unmarked
    concepts: dict[str, dict[str, tuple[str, ...]]] = {
        "C01": {"L_FIELD": ("p", "a", "t"), "L_BASE": ("p", "a", "t")},
        "C02": {"L_FIELD": ("k", "o", "n"), "L_BASE": ("k", "o", "n")},
        "C03": {"L_FIELD": ("w", "i", "ts"), "L_BASE": ("w", "i", "ts")},
        "C04": {"L_FIELD": ("e", "s", "-", "t"), "L_BASE": ("e", "s", "-", "t")},
        "C05": {"L_FIELD": ("n", "e", "k", "ˈe", "s"), "L_BASE": ("n", "e", "k", "e", "s")},
        "C06": {"L_FIELD": ("p", "a", "t", "ˈa"), "L_BASE": ("p", "a", "t", "a")},
        "C07": {"L_FIELD": ("k", "o", "m", "ˈa"), "L_BASE": ("k", "o", "m", "a")},
        "C08": {"L_FIELD": ("t", "u", "n", "ˈi"), "L_BASE": ("t", "u", "n", "i")},
        "C09": {"L_FIELD": ("m", "a", "l", "ˈo"), "L_BASE": ("m", "a", "l", "o")},
        "C10": {"L_FIELD": ("s", "i", "r", "ˈu"), "L_BASE": ("s", "i", "r", "u")},
    }
    ws = _make_ws("review2_poly_critic", ("L_FIELD", "L_BASE"), concepts)
    _install_clusters(ws, tuple(sorted(concepts)), ("L_FIELD", "L_BASE"))
    _commit_protos(ws, {"Root": {cid: concepts[cid]["L_BASE"] for cid in concepts}})

    rep = evaluate_real_run_substance_v2(ws)
    st_find = next(f for f in rep.findings if f.subject_id == "unassigned_leaf_stress:Root->L_FIELD")
    assert st_find.evidence.get("monosyllables_unmarked_convention") is True
    assert st_find.evidence.get("monosyllable_unmarked_count") == 4
    assert st_find.evidence.get("monosyllable_total_count") == 4
    assert "final_polysyllabic" in st_find.remediation
    assert "STRESS > final / polysyllabic" in st_find.remediation


def test_review3_diagnose_root_asymmetries_preserves_current_root_with_true_rank() -> None:
    """When current root ranks beyond max_candidates, diagnose_root_asymmetries preserves it with true 1-indexed rank."""
    # Root inside merged clade {A, B, C, D} (splitting on A vs rest) while {E, F} preserve *q vs *k!
    # With 6 taxa in a resolved tree, there are 11+ candidates and current root ranks well beyond top-3.
    taxa = ("A", "B", "C", "D", "E", "F")
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    q_stems = [
        ("q", "a", "m", "a"),
        ("q", "o", "n", "a"),
        ("q", "u", "l", "a"),
        ("q", "e", "r", "a"),
        ("q", "i", "s", "a"),
    ]
    k_stems = [
        ("k", "a", "p", "a"),
        ("k", "o", "t", "a"),
        ("k", "u", "m", "a"),
        ("k", "e", "n", "a"),
        ("k", "i", "l", "a"),
    ]
    for i, st in enumerate(q_stems, 1):
        concepts[f"Q{i}"] = {
            t: (("k", *st[1:]) if t in {"A", "B", "C", "D"} else st) for t in taxa
        }
    for i, st in enumerate(k_stems, 1):
        concepts[f"K{i}"] = {t: st for t in taxa}

    # Wrong current root puts A basal, splitting merged clade {A, B, C, D}
    ws = _make_ws(
        "review3_current_root_rank",
        taxa,
        concepts,
        newick="(A,(B,((C,D)N_CD,(E,F)N_EF)N_CDEF)N_BCDEF)Root;",
    )
    full = diagnose_root_asymmetries(ws, max_candidates=50)
    assert full["total_candidates_evaluated"] >= 9
    full_ranks = [c["rank"] for c in full["ranked_candidates"]]
    assert full_ranks == list(range(1, len(full["ranked_candidates"]) + 1))

    cur_full = next(c for c in full["ranked_candidates"] if c["is_current_root"])
    assert cur_full["rank"] > 3

    # Cut strictly below cur_full["rank"]: current root MUST still be returned with its true rank!
    cut3 = diagnose_root_asymmetries(ws, max_candidates=3)
    assert len(cut3["ranked_candidates"]) == 3
    assert [c["rank"] for c in cut3["ranked_candidates"][:2]] == [1, 2]
    assert cut3["ranked_candidates"][-1]["is_current_root"] is True
    assert cut3["ranked_candidates"][-1]["candidate_id"] == cur_full["candidate_id"]
    assert cut3["ranked_candidates"][-1]["rank"] == cur_full["rank"]


def test_review4_polarity_filter_excludes_swapped_only_and_preserves_shifted_outgroup() -> None:
    """_detect_merger_pairs drops swapped-polarity (True,False) intruders while preserving (False,False) shifted outgroups."""
    # A, B, C merge *tɬ, *t > t; D, E retain (tɬ, t) [(False, True)];
    # O is a shifted outgroup retaining the contrast as (l, d) [(False, False)];
    # C innovates private t > r on 2 words giving swapped polarity (t, r) [(True, False)] on P_tl + P_tr!
    taxa = ("A", "B", "C", "D", "E", "O")
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    tl_stems = [("T", "a", "m", "u"), ("T", "o", "k", "u"), ("T", "u", "n", "u"), ("T", "e", "p", "u")]
    for idx, st in enumerate(tl_stems, 1):
        concepts[f"TL{idx}"] = {
            t: tuple(
                ("tɬ" if t in {"D", "E"} else ("l" if t == "O" else "t")) if ch == "T" else ch
                for ch in st
            )
            for t in taxa
        }
    tr_stems = [("T", "a", "p", "u"), ("T", "o", "l", "u"), ("T", "e", "m", "u")]
    for idx, st in enumerate(tr_stems, 1):
        concepts[f"TR{idx}"] = {
            t: tuple(
                ("r" if t == "C" else ("d" if t == "O" else "t")) if ch == "T" else ch
                for ch in st
            )
            for t in taxa
        }

    ws = _make_ws("review4_shifted_outgroup", taxa, concepts)
    _, mergers = _extract_correspondence_patterns(ws)
    tl_pairs = [
        m
        for m in mergers
        if m.merged_reflex == "t" and set(m.distinguished_reflexes) == {"tɬ", "t"}
    ]
    assert tl_pairs
    # D, E kept AND shifted outgroup O [(False, False)] preserved; swapped-polarity C [(True, False)] excluded!
    assert any(
        {"D", "E", "O"} <= m.distinguishing_taxa and "C" not in m.distinguishing_taxa
        for m in tl_pairs
    ), f"Expected O preserved and C excluded in {tl_pairs}"


def test_review5_per_rule_id_e2e_bled_tracking_high_jump_and_attempt3_provenance() -> None:
    """Per-rule_id tracking avoids false blocks on pre-existing bled rules, catches >=0.75 jumps, and records Attempt #3 provenance."""
    # Part A: Edge jumps from 0.40 (< 0.50) straight to 0.80 (>= 0.75, emitting NO rate finding!)
    # ONLY via newly added e2e_bled rule `p > b / # _` (firing 4 times locally, 0 e2e)!
    stems = [
        ("k", "a", "t", "a"),  # C01: matches
        ("t", "a", "n", "a"),  # C02: matches
        ("l", "u", "n", "a"),  # C03: matches
        ("s", "o", "l", "a"),  # C04: matches
        ("p", "a", "m", "a"),  # C05: e2e_bled target #1
        ("p", "o", "n", "a"),  # C06: e2e_bled target #2
        ("p", "u", "l", "a"),  # C07: e2e_bled target #3
        ("p", "e", "r", "a"),  # C08: e2e_bled target #4
        ("w", "o", "n", "a"),  # C09: divergent
        ("j", "u", "l", "i"),  # C10: divergent
    ]
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    root_p: dict[str, tuple[str, ...]] = {}
    sub_p: dict[str, tuple[str, ...]] = {}
    for idx, st in enumerate(stems, 1):
        cid = f"C{idx:02d}"
        root_p[cid] = st
        sub_p[cid] = st  # stale p-initial on C05..C08
        if idx <= 4:
            a_form = st
        elif idx <= 8:
            a_form = ("b", *st[1:])
        else:
            a_form = ("q", "χ", "ʔ", "q", "χ", "ʔ")
        b_form = ("f", *st[1:]) if 5 <= idx <= 8 else st
        concepts[cid] = {"A": a_form, "B": b_form, "C": st}

    ws = _make_ws("review5_jump75", ("A", "B", "C"), concepts, newick="((A,B)Sub,C)Root;")
    _install_clusters(ws, tuple(sorted(concepts)), ("A", "B", "C"))
    _commit_protos(ws, {"Root": root_p, "Sub": sub_p})
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Root->Sub p > f / # _ bleeds all downstream p-initial rules.",
            parent_id="Root",
            child_id="Sub",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Clade p>f.", rule_id="CLADE_PF", dsl="p > f / # _"),),
        ),
        ws,
        "clade-pf",
    )

    ctx = FamilySessionContext(ws, thresholds=compute_compaction_thresholds())
    f1 = finalize_reconstruction(FinalizeReconstructionArgs(rationale="Attempt #1 at 0.40."), ctx, "j1")
    assert f1.accepted is False
    assert [d.edge_key for d in f1.blocking_defects] == ["Sub->A"]

    # Add e2e_bled rule jumping Sub->A straight from 0.40 -> 0.80 (>= 0.75, so no rate finding emitted!)
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add e2e_bled p > b / # _ jumping local fit from 0.40 to 0.80.",
            parent_id="Sub",
            child_id="A",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Bled p > b rule.", rule_id="BLED_BIG", dsl="p > b / # _"),),
        ),
        ws,
        "add-bled-big",
    )
    f2 = finalize_reconstruction(FinalizeReconstructionArgs(rationale="Attempt #2 jumping to 0.80 via e2e_bled."), ctx, "j2")
    assert f2.accepted is False
    assert any(
        d.subject_id == "e2e_bled:BLED_BIG" and d.evidence.get("blocked_e2e_bled_attempt2_repair") is True
        for d in f2.blocking_defects
    )
    assert f2.substance_v2_report.e2e_bled_crossed_edges == ("Sub->A",)

    # Attempt #3 finalizes cleanly WITHOUT deadlock while preserving e2e_bled_crossed_edges provenance!
    f3 = finalize_reconstruction(FinalizeReconstructionArgs(rationale="Attempt #3 preserving bled-crossed provenance."), ctx, "j3")
    assert f3.accepted is True
    assert f3.substance_v2_report.e2e_bled_crossed_edges == ("Sub->A",)

    # Part B: Pre-existing e2e_bled rule present at Attempt #1 whose local count grows during a genuine
    # repair MUST NOT falsely block Attempt #2!
    ws_pre = _make_ws("review5_preexisting_bled", ("A", "B", "C"), concepts, newick="((A,B)Sub,C)Root;")
    _install_clusters(ws_pre, tuple(sorted(concepts)), ("A", "B", "C"))
    # Sub proto starts with only C05 stale ('p'), C06..C08 already 'f', and BLED_OLD already on Sub->A
    sub_pre = {cid: (("f", *st[1:]) if 6 <= idx <= 8 else st) for idx, (cid, st) in enumerate(sorted(root_p.items()), 1)}
    # Make A have C01..C03 match (3/10) + C05 'b' (matched by BLED_OLD => 4/10 at Attempt #1), C09 fixable!
    concepts_pre = dict(concepts)
    concepts_pre["C04"] = {"A": ("q", "χ", "ʔ", "q", "χ", "ʔ"), "B": stems[3], "C": stems[3]}
    concepts_pre["C09"] = {"A": ("v", *stems[8][1:]), "B": stems[8], "C": stems[8]}
    ws_pre = _make_ws("review5_preexisting_bled2", ("A", "B", "C"), concepts_pre, newick="((A,B)Sub,C)Root;")
    _install_clusters(ws_pre, tuple(sorted(concepts_pre)), ("A", "B", "C"))
    _commit_protos(ws_pre, {"Root": root_p, "Sub": sub_pre})
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Clade p>f on Root->Sub.",
            parent_id="Root",
            child_id="Sub",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Clade p>f.", rule_id="CLADE_PF", dsl="p > f / # _"),),
        ),
        ws_pre,
        "pre-clade",
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Pre-existing e2e_bled rule BLED_OLD on Sub->A before Attempt #1.",
            parent_id="Sub",
            child_id="A",
            action="batch_set",
            rules=(OrderedSoundRuleSpec(rationale="Pre-existing bled rule.", rule_id="BLED_OLD", dsl="p > b / # _"),),
        ),
        ws_pre,
        "pre-bled",
    )
    ctx_pre = FamilySessionContext(ws_pre, thresholds=compute_compaction_thresholds())
    p1 = finalize_reconstruction(FinalizeReconstructionArgs(rationale="Attempt #1 with pre-existing BLED_OLD."), ctx_pre, "p1")
    assert p1.accepted is False
    assert ctx_pre.last_finalize_e2e_bled_rule_apps.get("Sub->A") == {"BLED_OLD": 1}

    # Genuine repair: add non-bled rule w > v / # _ fixing C09 AND touch Sub proto C06 so BLED_OLD count rises 1->2
    sub_pre_updated = dict(sub_pre)
    sub_pre_updated["C06"] = root_p["C06"]
    _commit_protos(ws_pre, {"Sub": sub_pre_updated})
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add genuine w > v / # _ rule on Sub->A.",
            parent_id="Sub",
            child_id="A",
            action="append",
            rules=(OrderedSoundRuleSpec(rationale="Genuine w>v shift.", rule_id="GEN_WV", dsl="w > v / # _"),),
        ),
        ws_pre,
        "pre-gen-wv",
    )
    p2 = finalize_reconstruction(FinalizeReconstructionArgs(rationale="Attempt #2 with genuine repair + pre-existing BLED_OLD."), ctx_pre, "p2")
    assert p2.accepted is True, p2.summary


def test_review8_synthphylo_rules_recognizes_polysyllabic_stress_policies() -> None:
    """synthphylo_rules._DETERMINISTIC_STRESS_POLICIES and normalizer include all 4 *_polysyllabic policies."""
    from cognate_reconstruction.evaluation.synthphylo_rules import (
        _DETERMINISTIC_STRESS_POLICIES,
        _normalize_deterministic_stress_policy,
    )

    for base in ("initial", "penultimate", "final", "weight_sensitive"):
        poly = f"{base}_polysyllabic"
        assert poly in _DETERMINISTIC_STRESS_POLICIES
        assert _normalize_deterministic_stress_policy(poly) == poly
        assert _normalize_deterministic_stress_policy(base) == base
    assert _normalize_deterministic_stress_policy("none") is None
    assert _normalize_deterministic_stress_policy("lexical") is None
