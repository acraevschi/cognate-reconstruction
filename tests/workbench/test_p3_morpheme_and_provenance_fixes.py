"""Regression tests for Phase 3 Item #6 (Parts A & B) and Item #1 fixes.

Covers:
1. Item #6 Part A (`lexical_repairs.py`):
   - Unmatched forms (and forms in taxa with no active patterns) keep all `-`/`+` boundaries.
   - Inner `+`/`-` boundaries survive on matched forms when private affixes are stripped,
     while affix-cut and infix-side boundaries vanish.
   - Empty-stem fallback preserves `tuple(segments)` rather than stripping boundaries.
   - Sister-corroboration in `apply_morpheme_pattern` still compares bare phonetic stems.
2. Item #6 Part B (`lexical_repairs.py`, `synthesizer.py`, `cognacy.py`, `contact.py`, prompts):
   - `shared_morpheme_pattern_pairs(ws)` identifies `(pattern_id, form_id)` pairs where
     >= 2 distinct `language_id`s have active patterns of the same `pattern_kind` in the
     same cognate cluster (or same `concept_id` if unclustered), cached safely per
     `(id(workspace), snap.rev)`.
   - Shared affixes produce `stem-affix` in leaf forms, `test_proto_assembly`, committed
     protos, `workspace_to_synthphylo_submission(...).node_proto_forms`, and
     `verify_branch_derivation`.
   - Single-taxon private affixes (e.g. a private prefix on a form that also carries a
     shared suffix, or a private suffix) remain stripped and excused in verification.
   - `"stem"` mode in `resolve_leaf_active_forms`, `cognacy._active_leaf_forms_all`, and
     `contact._get_loan_stratum_context` strips shared affixes for similarity scoring.
   - Both prompt files document shared-vs-private morpheme segmentation semantics.
3. Item #1 (`node_assembly_tools.py`, `synthesizer.py`, `verifier.py`):
   - `_cluster_has_descendant_member` rejects stale `prov_cg`/`hyp_cg` provenance after
     `split_form` / `eject` empties a clade's members from an old cluster that still exists.
   - Parent MSA (`get_alignments` at `Root`) no longer aligns the stale proto in the old cluster.
4. Replay verification on a copy of the `p3_div1_helium_xhigh` checkpoint.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from cognate_reconstruction.agent.tools.node_assembly_tools import (
    _cluster_has_descendant_member,
    _dominant_cluster_for_internal_child,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    default_workspace_tool_registry,
)
from cognate_reconstruction.evaluation.synthphylo_eval import (
    workspace_to_synthphylo_submission,
)
from cognate_reconstruction.forward.synthesizer import (
    resolve_leaf_active_forms,
    resolve_node_forms,
)
from cognate_reconstruction.forward.verifier import verify_branch_derivation
from cognate_reconstruction.agent.schemas import LLMToolCall
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    CognateClusterState,
    MorphemePatternRule,
    OrderedSoundRule,
)
from cognate_reconstruction.traversal.checkpoint import FamilyCheckpoint
from cognate_reconstruction.workspace.cognacy import (
    _active_leaf_forms_all,
    edit_cognate_clusters,
)
from cognate_reconstruction.workspace.contact import (
    _LOAN_STRATUM_CACHE,
    _get_loan_stratum_context,
)
from cognate_reconstruction.workspace.lexical_repairs import (
    _SHARED_MORPHEME_PAIRS_CACHE,
    apply_morpheme_pattern,
    apply_morpheme_patterns_to_segments,
    remove_morpheme_pattern,
    shared_morpheme_pattern_pairs,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import propose_clade

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_ws(
    forms_by_concept: dict[str, dict[str, tuple[str, ...] | list[tuple[str, ...]]]],
    *,
    dataset_id: str = "p3_morph_prov_test",
    min_concepts: int = 10,
    install_same_concept_clusters: bool = True,
) -> FamilyWorkspace:
    taxa_ids = sorted({tid for cmap in forms_by_concept.values() for tid in cmap})
    padded = dict(forms_by_concept)
    filler_idx = 1
    while len(padded) < min_concepts:
        fcid = f"Z_FILL_{filler_idx:02d}"
        filler_idx += 1
        if fcid in padded:
            continue
        padded[fcid] = {tid: ("m", "a", "n", "a") for tid in taxa_ids}

    concept_ids = tuple(sorted(padded.keys()))
    forms: list[InputForm] = []
    for cid in concept_ids:
        for tid in taxa_ids:
            val = padded[cid].get(tid)
            if val is None:
                continue
            variants = val if isinstance(val, list) else [val]
            for v_idx, segs in enumerate(variants, start=1):
                forms.append(
                    InputForm(
                        form_id=f"F_{tid}_{cid}_{v_idx:02d}",
                        taxon_id=tid,
                        concept_id=cid,
                        segments=tuple(segs),
                    )
                )
    ws = FamilyWorkspace(
        WordlistInput(
            dataset_id=dataset_id,
            taxa=tuple(TaxonSpec(taxon_id=tid, origin="attested") for tid in taxa_ids),
            concept_ids=concept_ids,
            forms=tuple(forms),
        )
    )
    if install_same_concept_clusters:
        clusters: dict[str, CognateClusterState] = {}
        for idx, cid in enumerate(concept_ids, start=1):
            cg_id = f"cg{idx}"
            fids = tuple(f.form_id for f in forms if f.concept_id == cid)
            clusters[cg_id] = CognateClusterState(
                cluster_id=cg_id,
                concept_id=cid,
                form_ids=fids,
                origin="bootstrap",
            )
        ws.commit_mutation(
            "seed_clusters",
            "Seed per-concept cognate clusters for test workspace.",
            lambda snap, _alloc: snap.model_copy(update={"cognate_clusters": clusters}),
            summary="Seeded per-concept cognate clusters.",
        )
    return ws


def _exec_tool(ws: FamilyWorkspace, name: str, arguments: dict[str, object]) -> dict[str, object]:
    registry = default_workspace_tool_registry(include_paradigms=False)
    res = registry.execute(
        LLMToolCall(call_id=f"call-{name}", name=name, arguments=arguments),
        ws,  # type: ignore[arg-type]
    )
    assert res.ok, f"{name} failed: {res.error}"
    return res.result


# =============================================================================
# 1. Item #6 Part A: Morpheme boundary preservation in apply_morpheme_patterns_to_segments
# =============================================================================


def test_part_a_preserves_boundaries_on_unmatched_forms_taxa_and_inner_compounds() -> None:
    """Part A: unmatched forms/taxa keep `-`/`+`; inner `+`/`-` survive stripping; empty fallback preserves segments."""
    pat_pref = MorphemePatternRule(
        pattern_id="mp1",
        language_id="L1",
        pattern_kind="prefix",
        affix_segments=("k", "ə"),
        boundary_marker="-",
        affected_form_ids=("F1", "F2"),
        rationale="Test prefix kə- in L1.",
    )
    pat_suff = MorphemePatternRule(
        pattern_id="mp2",
        language_id="L1",
        pattern_kind="suffix",
        affix_segments=("a", "s"),
        boundary_marker="-",
        affected_form_ids=("F3",),
        rationale="Test suffix -as in L1.",
    )
    pat_inf = MorphemePatternRule(
        pattern_id="mp3",
        language_id="L1",
        pattern_kind="infix",
        affix_segments=("u", "m"),
        boundary_marker="-",
        affected_form_ids=("F4",),
        rationale="Test infix -um- in L1.",
    )
    pat_circ = MorphemePatternRule(
        pattern_id="mp4",
        language_id="L1",
        pattern_kind="circumfix",
        affix_segments=("p", "a", "...", "a", "n"),
        boundary_marker="-",
        affected_form_ids=("F5",),
        rationale="Test circumfix pa...an in L1.",
    )
    pats = (pat_pref, pat_suff, pat_inf, pat_circ)

    # 1. Unmatched form in a taxon WITH patterns keeps `-` and `+` unchanged!
    assert apply_morpheme_patterns_to_segments(
        "F_UNMATCHED",
        "L1",
        ("s", "u", "ŋ", "a", "+", "g", "a", "-", "s"),
        pats,
    ) == ("s", "u", "ŋ", "a", "+", "g", "a", "-", "s")

    # 2. Form in a taxon WITH NO patterns keeps `-` and `+` unchanged!
    assert apply_morpheme_patterns_to_segments(
        "F_OTHER_TAXON",
        "L2",
        ("k", "ə", "-", "t", "a", "+", "k", "u", "-", "a", "s"),
        pats,
    ) == ("k", "ə", "-", "t", "a", "+", "k", "u", "-", "a", "s")

    # 3. Matched private prefix strips cut boundary `-`, keeps inner `+`!
    assert apply_morpheme_patterns_to_segments(
        "F1",
        "L1",
        ("k", "ə", "-", "t", "a", "+", "k", "u"),
        (pat_pref,),
    ) == ("t", "a", "+", "k", "u")

    # 4. Matched private suffix strips cut boundary `-`, keeps inner `+`!
    assert apply_morpheme_patterns_to_segments(
        "F3",
        "L1",
        ("d", "r", "i", "+", "t", "a", "-", "a", "s"),
        (pat_suff,),
    ) == ("d", "r", "i", "+", "t", "a")

    # 5. Matched private infix drops BOTH infix-side boundaries, keeps inner `+`!
    assert apply_morpheme_patterns_to_segments(
        "F4",
        "L1",
        ("p", "-", "u", "m", "-", "a", "+", "t", "a"),
        (pat_inf,),
    ) == ("p", "a", "+", "t", "a")

    # 6. Matched private circumfix drops outer boundaries, keeps inner `+`!
    assert apply_morpheme_patterns_to_segments(
        "F5",
        "L1",
        ("p", "a", "-", "b", "a", "+", "t", "u", "-", "a", "n"),
        (pat_circ,),
    ) == ("b", "a", "+", "t", "u")

    # 7. Boundary-only / empty-phone input falls back to tuple(segments) unchanged!
    assert apply_morpheme_patterns_to_segments(
        "F_EMPTY",
        "L1",
        ("-", "+"),
        pats,
    ) == ("-", "+")


def test_part_a_resolve_leaf_preserves_unmatched_taxon_and_sister_corroboration() -> None:
    """Part A in workspace: L2 (no patterns) keeps `-`/`+`, and L1 sister-corroboration still fires."""
    ws = _make_ws(
        {
            "C01": {"L1": ("t", "a", "k", "a", "n"), "L2": ("t", "a", "+", "k", "a")},
            "C02": {"L1": ("p", "o", "l", "a", "n"), "L2": ("p", "o", "-", "l", "a")},
            "C03": {"L1": ("m", "i", "r", "a", "n"), "L2": ("m", "i", "+", "r", "a")},
            "C04": {"L1": ("b", "a", "+", "t", "u"), "L2": ("b", "a", "+", "t", "u")},
        },
        min_concepts=10,
    )
    res = apply_morpheme_pattern(
        ws,
        rationale="Segment private -n suffix in L1 while L2 retains bare stems with boundaries.",
        language_id="L1",
        pattern_kind="suffix",
        affix_segments=("n",),
        dry_run=False,
    )
    assert res.matched_count == 3
    assert res.sister_corroborated_count == 3

    l1_forms, _ = resolve_leaf_active_forms(ws, "L1")
    l2_forms, _ = resolve_leaf_active_forms(ws, "L2")
    # L1 matched forms stripped; L1 unmatched compound C04 kept `+`!
    assert l1_forms["C01"][0].segments == ("t", "a", "k", "a")
    assert l1_forms["C04"][0].segments == ("b", "a", "+", "t", "u")
    # L2 (no patterns at all) kept ALL original `+` and `-` boundaries!
    assert l2_forms["C01"][0].segments == ("t", "a", "+", "k", "a")
    assert l2_forms["C02"][0].segments == ("p", "o", "-", "l", "a")
    assert l2_forms["C03"][0].segments == ("m", "i", "+", "r", "a")


# =============================================================================
# 2. Item #6 Part B: Shared inherited affixes vs private daughter affixes
# =============================================================================


def test_part_b_shared_suffix_reconstructed_and_verified_while_private_affixes_stripped() -> None:
    """Part B end-to-end: shared suffix survives leaf -> assembly -> proto -> export -> verifier;
    private prefix/suffix still stripped & excused; stem mode in cognacy/contact still strips."""
    _SHARED_MORPHEME_PAIRS_CACHE.clear()
    _LOAN_STRATUM_CACHE.clear()

    ws = _make_ws(
        {
            # C01..C04: L1 has BOTH private prefix `so-` (on C01..C03) AND shared suffix `-as`;
            # L2 has cognate shared suffix `-aː` (from `a s > aː`);
            # L3 has shared suffix `-as` on C01..C04 and a private suffix `-ko` on C05..C07.
            "C01": {
                "L1": ("s", "o", "d", "r", "i", "ʔ", "a", "s"),
                "L2": ("d", "r", "i", "ʔ", "aː"),
                "L3": ("d", "r", "i", "ʔ", "a", "s"),
            },
            "C02": {
                "L1": ("s", "o", "p", "a", "t", "a", "s"),
                "L2": ("p", "a", "t", "aː"),
                "L3": ("p", "a", "t", "a", "s"),
            },
            "C03": {
                "L1": ("s", "o", "k", "u", "m", "a", "s"),
                "L2": ("k", "u", "m", "aː"),
                "L3": ("k", "u", "m", "a", "s"),
            },
            "C04": {
                "L1": ("m", "e", "l", "a", "s"),
                "L2": ("m", "e", "l", "aː"),
                "L3": ("m", "e", "l", "a", "s"),
            },
            # C05..C07: ONLY L3 carries private suffix `-ko`; L1/L2 have bare roots!
            "C05": {
                "L1": ("t", "i", "n", "a"),
                "L2": ("t", "i", "n", "a"),
                "L3": ("t", "i", "n", "a", "k", "o"),
            },
            "C06": {
                "L1": ("b", "o", "r", "u"),
                "L2": ("b", "o", "r", "u"),
                "L3": ("b", "o", "r", "u", "k", "o"),
            },
            "C07": {
                "L1": ("n", "a", "l", "i"),
                "L2": ("n", "a", "l", "i"),
                "L3": ("n", "a", "l", "i", "k", "o"),
            },
        },
        min_concepts=10,
    )

    # Register suffix patterns across L1 (-as), L2 (-aː), L3 (-as), PLUS private L1 prefix (so-) & L3 suffix (-ko).
    mp_l1_as = apply_morpheme_pattern(
        ws,
        rationale="Segment recurring -as suffix across L1 nouns.",
        language_id="L1",
        pattern_kind="suffix",
        affix_segments=("a", "s"),
        dry_run=False,
    )
    mp_l2_aa = apply_morpheme_pattern(
        ws,
        rationale="Segment recurring -aː suffix across L2 nouns.",
        language_id="L2",
        pattern_kind="suffix",
        affix_segments=("aː",),
        dry_run=False,
    )
    mp_l3_as = apply_morpheme_pattern(
        ws,
        rationale="Segment recurring -as suffix across L3 nouns.",
        language_id="L3",
        pattern_kind="suffix",
        affix_segments=("a", "s"),
        dry_run=False,
    )
    mp_l1_so = apply_morpheme_pattern(
        ws,
        rationale="Segment private so- prefix across L1 forms.",
        language_id="L1",
        pattern_kind="prefix",
        affix_segments=("s", "o"),
        dry_run=False,
    )
    mp_l3_ko = apply_morpheme_pattern(
        ws,
        rationale="Segment private -ko suffix across L3 forms.",
        language_id="L3",
        pattern_kind="suffix",
        affix_segments=("k", "o"),
        dry_run=False,
    )

    pairs = shared_morpheme_pattern_pairs(ws)
    # Shared suffix pairs (C01..C04 across L1, L2, L3) ARE in keep_pairs!
    assert (mp_l1_as.pattern_id, "F_L1_C01_01") in pairs
    assert (mp_l2_aa.pattern_id, "F_L2_C01_01") in pairs
    assert (mp_l3_as.pattern_id, "F_L3_C01_01") in pairs
    # Private prefix (L1 so-) and private suffix (L3 -ko on C05..C07) are NOT in keep_pairs!
    assert (mp_l1_so.pattern_id, "F_L1_C01_01") not in pairs
    assert (mp_l3_ko.pattern_id, "F_L3_C05_01") not in pairs

    # Default "reconstruct" mode keeps shared suffix with `-`, strips private prefix/suffix!
    l1_rec, _ = resolve_leaf_active_forms(ws, "L1")
    l2_rec, _ = resolve_leaf_active_forms(ws, "L2")
    l3_rec, _ = resolve_leaf_active_forms(ws, "L3")
    assert l1_rec["C01"][0].segments == ("d", "r", "i", "ʔ", "-", "a", "s")
    assert l2_rec["C01"][0].segments == ("d", "r", "i", "ʔ", "-", "aː")
    assert l3_rec["C01"][0].segments == ("d", "r", "i", "ʔ", "-", "a", "s")
    assert l3_rec["C05"][0].segments == ("t", "i", "n", "a")  # Private -ko stripped!

    # Explicit "stem" mode strips ALL matched affixes!
    l1_stem, _ = resolve_leaf_active_forms(ws, "L1", morpheme_pattern_mode="stem")
    l2_stem, _ = resolve_leaf_active_forms(ws, "L2", morpheme_pattern_mode="stem")
    assert l1_stem["C01"][0].segments == ("d", "r", "i", "ʔ")
    assert l2_stem["C01"][0].segments == ("d", "r", "i", "ʔ")

    # cognacy.py and contact.py both use "stem" mode so shared affixes are stripped there!
    cog_by_fid, _ = _active_leaf_forms_all(ws)
    assert cog_by_fid["F_L1_C01_01"].segments == ("d", "r", "i", "ʔ")
    assert cog_by_fid["F_L2_C01_01"].segments == ("d", "r", "i", "ʔ")
    contact_ctx = _get_loan_stratum_context(ws, ws.current_snapshot)
    assert contact_ctx.leaf_forms_all["L1"]["C01"][0].segments == ("d", "r", "i", "ʔ")
    assert contact_ctx.leaf_forms_all["L2"]["C01"][0].segments == ("d", "r", "i", "ʔ")

    # Assemble & commit Root proto-lexicon: shared `-as` MUST appear in committed proto AND node_proto_forms!
    asm = _exec_tool(
        ws,
        "test_proto_assembly",
        {
            "node_id": "Root",
            "shared_claims": [],
            "residue_policy": "retain_from_witness",
            "residue_witness_child_id": "L1",
        },
    )
    hyp_id = str(asm["hypothesis_id"])
    _exec_tool(
        ws,
        "commit_node_proto_lexicon",
        {
            "rationale": "Commit Root proto-lexicon preserving inherited *-as citation forms.",
            "node_id": "Root",
            "hypothesis_id": hyp_id,
        },
    )
    root_lex = ws.current_snapshot.node_proto_lexicons["Root"]
    assert root_lex.proto_forms_by_concept["C01"] == ("d", "r", "i", "ʔ", "-", "a", "s")
    assert root_lex.proto_forms_by_concept["C02"] == ("p", "a", "t", "-", "a", "s")
    assert root_lex.proto_forms_by_concept["C05"] == ("t", "i", "n", "a")

    sub = workspace_to_synthphylo_submission(ws)
    assert sub.node_proto_forms["Root"]["C01"] == ("d", "r", "i", "ʔ", "-", "a", "s")
    assert sub.node_proto_forms["Root"]["C05"] == ("t", "i", "n", "a")

    # Install sound change `a s > aː` on Root->L2 and verify ALL 3 branches achieve 100% exact match!
    ws.commit_mutation(
        "install_l2_rule",
        "Install regular suffix contraction a s > aː on Root->L2.",
        lambda snap, _alloc: snap.model_copy(
            update={
                "branch_rules": {
                    **snap.branch_rules,
                    "Root->L2": (
                        OrderedSoundRule(
                            rule_id="r1",
                            dsl="a s > aː",
                            rationale="Regular *-as > -aː contraction in L2.",
                        ),
                    ),
                }
            }
        ),
        summary="Installed Root->L2 a s > aː.",
    )
    # L1 private prefix `so-` is stripped & excused -> 100% exact match with 0 rules!
    ver_l1 = verify_branch_derivation(ws, "Root", "L1", failures_only=False)
    assert ver_l1.exact_match_rate == 1.0
    # L2 shared suffix `-as > -aː` derived cleanly via branch rule -> 100% exact match!
    ver_l2 = verify_branch_derivation(ws, "Root", "L2", failures_only=False)
    assert ver_l2.exact_match_rate == 1.0
    # L3 private suffix `-ko` is stripped & excused, shared `-as` retained -> 100% exact match!
    ver_l3 = verify_branch_derivation(ws, "Root", "L3", failures_only=False)
    assert ver_l3.exact_match_rate == 1.0

    # Cache invalidates when patterns are removed (snap.rev advances):
    # removing L2 and L3 suffix patterns makes L1 -as private -> now stripped!
    remove_morpheme_pattern(
        ws,
        rationale="Remove L2 suffix pattern to test cache invalidation.",
        pattern_id=mp_l2_aa.pattern_id,
    )
    remove_morpheme_pattern(
        ws,
        rationale="Remove L3 suffix pattern so L1 -as becomes language-private.",
        pattern_id=mp_l3_as.pattern_id,
    )
    assert (mp_l1_as.pattern_id, "F_L1_C01_01") not in shared_morpheme_pattern_pairs(ws)
    l1_after_rem, _ = resolve_leaf_active_forms(ws, "L1")
    assert l1_after_rem["C01"][0].segments == ("d", "r", "i", "ʔ")


def test_part_b_unclustered_forms_fallback_to_concept_id() -> None:
    """Part B: when forms are unclustered, >=2 distinct languages with same pattern_kind & concept_id are shared."""
    ws = _make_ws(
        {
            "C01": {"L1": ("k", "a", "n", "a", "s"), "L2": ("k", "a", "n", "e", "s")},
            "C02": {"L1": ("p", "a", "t", "a", "s"), "L2": ("p", "a", "t", "e", "s")},
            "C03": {"L1": ("t", "u", "l", "a", "s"), "L2": ("t", "u", "l", "e", "s")},
            "C04": {"L1": ("m", "o", "r", "a", "s"), "L2": ("m", "o", "r", "u")},
        },
        min_concepts=10,
        install_same_concept_clusters=False,
    )
    ws.commit_mutation(
        "clear_clusters_for_unclustered_test",
        "Clear bootstrap clusters to test unclustered concept_id fallback.",
        lambda snap, _alloc: snap.model_copy(update={"cognate_clusters": {}}),
        summary="Cleared cognate clusters.",
    )
    assert not ws.current_snapshot.cognate_clusters

    mp1 = apply_morpheme_pattern(
        ws,
        rationale="Segment -as suffix in L1.",
        language_id="L1",
        pattern_kind="suffix",
        affix_segments=("a", "s"),
        dry_run=False,
    )
    mp2 = apply_morpheme_pattern(
        ws,
        rationale="Segment -es suffix in L2.",
        language_id="L2",
        pattern_kind="suffix",
        affix_segments=("e", "s"),
        dry_run=False,
    )
    pairs = shared_morpheme_pattern_pairs(ws)
    # C01..C03 have both L1 and L2 suffix patterns -> shared!
    assert (mp1.pattern_id, "F_L1_C01_01") in pairs
    assert (mp2.pattern_id, "F_L2_C01_01") in pairs
    # C04 has only L1 suffix pattern -> private!
    assert (mp1.pattern_id, "F_L1_C04_01") not in pairs

    l1_rec, _ = resolve_leaf_active_forms(ws, "L1")
    assert l1_rec["C01"][0].segments == ("k", "a", "n", "-", "a", "s")
    assert l1_rec["C04"][0].segments == ("m", "o", "r")


# =============================================================================
# 3. Item #1: Stale cluster provenance after split_form / eject
# =============================================================================


def test_item_1_stale_provenance_after_split_form_rejected_in_parent_msa() -> None:
    """Item #1: committing Proto_A then splitting its leaves out of cg1 prevents parent MSA
    from aligning Proto_A's stale proto in cg1 with L3/L4."""
    ws = _make_ws(
        {
            # C01: L1/L2 have unrelated root `zuba` initially over-lumped into cg1 with L3/L4 `pata`
            "C01": {
                "L1": ("z", "u", "b", "a"),
                "L2": ("z", "u", "b", "a"),
                "L3": ("p", "a", "t", "a"),
                "L4": ("p", "a", "t", "a"),
            },
            "C02": {
                "L1": ("k", "a", "m", "i"),
                "L2": ("k", "a", "m", "i"),
                "L3": ("k", "a", "m", "i"),
                "L4": ("k", "a", "m", "i"),
            },
            "C03": {
                "L1": ("t", "o", "l", "u"),
                "L2": ("t", "o", "l", "u"),
                "L3": ("t", "o", "l", "u"),
                "L4": ("t", "o", "l", "u"),
            },
        },
        min_concepts=10,
    )
    propose_clade(
        ws,
        rationale="Group L1 and L2 into Proto_A.",
        parent_id="Root",
        children=("L1", "L2"),
        proposed_node_id="Proto_A",
    )

    # Assemble & commit Proto_A while L1/L2 are STILL in cg1 -> records source_cluster_by_concept["C01"] == "cg1".
    asm = _exec_tool(
        ws,
        "test_proto_assembly",
        {
            "node_id": "Proto_A",
            "shared_claims": [],
            "residue_policy": "retain_from_witness",
            "residue_witness_child_id": "L1",
        },
    )
    _exec_tool(
        ws,
        "commit_node_proto_lexicon",
        {
            "rationale": "Commit Proto_A before splitting C01 non-cognates.",
            "node_id": "Proto_A",
            "hypothesis_id": str(asm["hypothesis_id"]),
        },
    )
    assert ws.current_snapshot.node_proto_lexicons["Proto_A"].source_cluster_by_concept["C01"] == "cg1"
    assert _cluster_has_descendant_member(ws, "Proto_A", "cg1") is True

    # Now split L1 and L2 out of cg1 (while cg1 stays alive with L3 and L4)!
    split1 = edit_cognate_clusters(
        ws,
        rationale="L1 C01 zuba is not cognate with L3/L4 pata.",
        concept_id="C01",
        action="split_form",
        form_ids=("F_L1_C01_01",),
    )
    new_cg_l1 = split1.affected_cluster_ids[-1]
    edit_cognate_clusters(
        ws,
        rationale="Merge L2 C01 zuba into the new Proto_A cluster separate from cg1.",
        concept_id="C01",
        action="merge_forms",
        form_ids=("F_L1_C01_01", "F_L2_C01_01"),
        target_cluster_id=new_cg_l1,
    )

    # cg1 STILL exists (with L3 & L4), and Proto_A's stored source_cluster_by_concept still mentions "cg1",
    # yet _cluster_has_descendant_member MUST return False!
    assert "cg1" in ws.current_snapshot.cognate_clusters
    assert set(ws.current_snapshot.cognate_clusters["cg1"].form_ids) == {
        "F_L3_C01_01",
        "F_L4_C01_01",
    }
    assert _cluster_has_descendant_member(ws, "Proto_A", "cg1") is False

    # Both _dominant_cluster_for_internal_child and resolve_node_forms MUST NOT return stale "cg1"!
    dom_cg = _dominant_cluster_for_internal_child(ws, "Proto_A", "C01")
    assert dom_cg == new_cg_l1
    assert dom_cg != "cg1"

    resolved_proto_a, _ = resolve_node_forms(ws, "Proto_A", concept_ids=("C01",))
    assert resolved_proto_a["C01"][0].cognate_set_id == new_cg_l1

    # Also verify hyp_cg path is gated when proto_state.source_cluster_by_concept is cleared.
    ws.commit_mutation(
        "clear_prov_to_test_hyp_cg",
        "Clear direct prov_cg on Proto_A to verify hyp_cg is also gated on descendant membership.",
        lambda snap, _alloc: snap.model_copy(
            update={
                "node_proto_lexicons": {
                    **snap.node_proto_lexicons,
                    "Proto_A": snap.node_proto_lexicons["Proto_A"].model_copy(
                        update={"source_cluster_by_concept": {}}
                    ),
                }
            }
        ),
        summary="Cleared prov_cg on Proto_A.",
    )
    assert _dominant_cluster_for_internal_child(ws, "Proto_A", "C01") == new_cg_l1

    # Parent MSA (`get_alignments` at Root for C01) MUST NOT align Proto_A with L3/L4 in cg1!
    aln_res = _exec_tool(
        ws,
        "get_alignments",
        {"node_id": "Root", "concept_ids": ["C01"]},
    )
    c01_alns = [a for a in aln_res["alignments"] if a["concept_id"] == "C01"]
    assert len(c01_alns) == 1
    proto_row = next(row for row in c01_alns[0]["rows"] if row["taxon_id"] == "Proto_A")
    assert proto_row["form_id"] == "missing:Proto_A"
    assert all(seg is None for seg in proto_row["aligned_segments"])
    aligned_taxa = {
        row["taxon_id"]
        for row in c01_alns[0]["rows"]
        if not str(row["form_id"]).startswith("missing:")
    }
    assert aligned_taxa == {"L3", "L4"}


# =============================================================================
# 4. Prompt documentation check (both files)
# =============================================================================


def test_prompts_document_shared_vs_private_morpheme_segmentation() -> None:
    """Both family_workspace_prompt.md and comparative-reconstructor.md explain shared vs private affixes."""
    paths = (
        REPO_ROOT / "cognate_reconstruction" / "agent" / "prompts" / "family_workspace_prompt.md",
        REPO_ROOT / ".agents" / "plugins" / "cognate-reconstructor" / "agents" / "comparative-reconstructor.md",
    )
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "*segments*" in text, f"Missing segmentation phrasing in {path}"
        assert "*-as" in text, f"Missing full citation proto example in {path}"
        assert "language-private affixes" in text, f"Missing private-affix distinction in {path}"
        assert "Strip recurring systematic affixes" not in text, f"Stale strip wording left in {path}"


# =============================================================================
# 5. Replay verification on a copy of p3_div1_helium_xhigh checkpoint
# =============================================================================


def _find_div1_helium_checkpoint() -> Path | None:
    bench_dir = REPO_ROOT / "runs" / "phase3_benchmark"
    if not bench_dir.exists():
        return None
    matches = sorted(bench_dir.glob("p3_div1_helium_xhigh*/checkpoint.json"))
    return matches[-1] if matches else None


def test_replay_div1_helium_checkpoint_preserves_boundaries_and_shared_as(
    tmp_path: Path,
) -> None:
    """Replay a copy of p3_div1_helium_xhigh checkpoint confirming boundaries & shared `-as` survive."""
    src_ckpt = _find_div1_helium_checkpoint()
    if src_ckpt is None:
        pytest.skip("p3_div1_helium_xhigh checkpoint not present in workspace")

    ckpt_copy = tmp_path / "checkpoint.json"
    shutil.copy2(src_ckpt, ckpt_copy)
    cp = FamilyCheckpoint.model_validate_json(ckpt_copy.read_text(encoding="utf-8"))
    sess = cp.workspace_session
    assert sess is not None
    ws = FamilyWorkspace.from_checkpoint_state(
        sess.wordlist_input,
        latest_snapshot=sess.latest_snapshot,
        delta_journal=sess.delta_journal,
        id_counters=sess.id_counters,
        stored_node_hypotheses=sess.stored_node_hypotheses,
        units_v3_id_maps=sess.units_v3_id_maps,
    )

    pairs = shared_morpheme_pattern_pairs(ws)
    assert len(pairs) > 200
    # mp10 is L06's private `so-` prefix -> zero shared pairs!
    assert not any(pid == "mp10" for pid, _fid in pairs)

    forms_with_bnd = 0
    forms_ending_dash_as = 0
    for tid in sorted(ws.taxa_by_id):
        rec_map, _ = resolve_leaf_active_forms(ws, tid)
        for flist in rec_map.values():
            for rf in flist:
                if any(tok in ("-", "+") for tok in rf.segments):
                    forms_with_bnd += 1
                if len(rf.segments) >= 3 and rf.segments[-3:] == ("-", "a", "s"):
                    forms_ending_dash_as += 1

    # Previously 0 forms had `-`/`+` boundaries; now hundreds preserve boundaries and shared `-as`!
    assert forms_with_bnd >= 400
    assert forms_ending_dash_as >= 150

    # Taxon L04 (no patterns) preserves its raw `-` and `+` boundaries!
    l04_map, _ = resolve_leaf_active_forms(ws, "L04")
    assert any(
        "+" in rf.segments for flist in l04_map.values() for rf in flist
    )
    assert any(
        "-" in rf.segments for flist in l04_map.values() for rf in flist
    )

    # L06 F_L06_CONCEPT_040_01 strips private `so-` prefix while keeping shared `-i` suffix!
    l06_map, _ = resolve_leaf_active_forms(ws, "L06", concept_ids=("CONCEPT_040",))
    f40 = next(rf for rf in l06_map["CONCEPT_040"] if rf.form_id == "F_L06_CONCEPT_040_01")
    assert f40.segments == ("n", "e", "w", "i", "b", "-", "i")

    # Stem mode still strips matched shared `-as` affixes while preserving boundaries on unmatched forms!
    l01_stem, _ = resolve_leaf_active_forms(ws, "L01", morpheme_pattern_mode="stem")
    assert l01_stem["CONCEPT_005"][0].segments[-2:] != ("a", "s")
    assert l01_stem["CONCEPT_011"][0].segments == ("s", "u", "ŋ", "a", "g", "a", "-", "s")
