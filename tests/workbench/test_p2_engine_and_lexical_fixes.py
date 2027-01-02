"""Targeted regression tests for Phase 2 core engine and lexical fixes.

Covers:
1. B1 (`topology.py`): side-aware static gate in `_pq_bleeds_env_set` + Case 2 sister
   trigger-slot witness gate in `_detect_chronology_prefix_violations`.
2. B10 (`forward_engine.py`): word-edge `#` inside outermost braced disjunction `{t, p, #}`
   at runtime (left & right, opaque compound domains, tone-skipping) + parse-time
   rejections (non-outermost / LHS) + standalone `{#}` normalization + vowel-tier demotion.
3. B11 (`lexical_repairs.py`): preserving existing inner `+`/`-` boundaries, fixing the
   multi-pattern overlay overwrite bug in `synchronize_morpheme_patterns_and_overlays`
   (and `apply_morpheme_pattern` / `remove_morpheme_pattern`), and rejecting affixes
   that straddle an existing boundary (`skipped_reason='affix_straddles_boundary'`).
4. B15 & S3 (`contact.py`): unstripped `(surface)` donor stage for leaf donors with active
   morpheme patterns, skipping unapplied p-stages (`if not st.applied: continue`) to fix
   p-stage relabelling & LCA leak while preserving p numbering, and `"stage from ancestor X
   of donor Y"` explanation wording.
5. S5 (`correspondence_sets.py`): skipping stress-only-different correspondence pairs in
   `_screen_bucket` while preserving real stress-conditioned segmental splits.
6. #16 minor (`cognacy.py:1374`): accurate `>` comparison operator and
   `", admitted via same disjunct cluster"` explanation when `d_ned > d_cap`.
"""

from __future__ import annotations

import pytest

from cognate_reconstruction.agent.tools.topology_tools import OrderedSoundRuleSpec
from cognate_reconstruction.alignment.correspondence_sets import (
    prosodic_context_association_pairs,
)
from cognate_reconstruction.alignment.short_ids import WorkspaceIdAllocator
from cognate_reconstruction.alignment.units import evidence_map
from cognate_reconstruction.phonology.prosody import SyllableTierAligner
from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    parse_forward_rule,
)
from cognate_reconstruction.schemas.evidence import UNITS_V3_CONTRACT_VERSION
from cognate_reconstruction.schemas.forward import ProsodicTier
from cognate_reconstruction.schemas.lexicon import (
    FormProvenance,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    CognateClusterState,
    NodeProtoLexiconState,
    OrderedSoundRule,
)
from cognate_reconstruction.workspace.cognacy import inspect_cognate_candidates
from cognate_reconstruction.workspace.contact import (
    _LOAN_STRATUM_CACHE,
    check_loan_stratum,
)
from cognate_reconstruction.workspace.lexical_repairs import (
    _apply_pattern_preserving_boundaries,
    _initial_stem_map,
    _sanitize_segmented_tokens,
    apply_morpheme_pattern,
    apply_morpheme_patterns_to_segments,
    emend_form_orthography,
    remove_morpheme_pattern,
    synchronize_morpheme_patterns_and_overlays,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    _parse_simple_dsl,
    _pq_bleeds_env_set,
    propose_clade,
    test_clade_consistency as run_clade_consistency,
)


def _proto_state(
    node_id: str,
    proto_forms: dict[str, tuple[str, ...]],
    committed_at_rev: int,
) -> NodeProtoLexiconState:
    return NodeProtoLexiconState(
        node_id=node_id,
        proto_forms_by_concept=proto_forms,
        reconstructed_concept_count=len(proto_forms),
        total_target_concepts=len(proto_forms),
        unaccounted_column_rate=0.0,
        committed_at_rev=committed_at_rev,
    )


def _make_ws(
    forms_by_concept: dict[str, dict[str, tuple[str, ...] | list[tuple[str, ...]]]],
    *,
    dataset_id: str = "p2_fix_test",
    min_concepts: int = 10,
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
    return FamilyWorkspace(
        WordlistInput(
            dataset_id=dataset_id,
            taxa=tuple(TaxonSpec(taxon_id=tid, origin="attested") for tid in taxa_ids),
            concept_ids=concept_ids,
            forms=tuple(forms),
        )
    )


# =============================================================================
# 1. B1: topology.py side-aware static gate & sister witness gate
# =============================================================================


def test_b1_static_side_gate_and_focus_tokens_compatibility() -> None:
    """_pq_bleeds_env_set rejects positionally incompatible edge/adjacent-slot rules."""
    inv = ("a", "b", "i", "k", "l", "m", "n", "p", "r", "t")
    pr_left = _parse_simple_dsl(
        OrderedSoundRule(rule_id="PR1", dsl="b > p / $CONSONANT _", rationale="test"),
        candidate_inventory=inv,
    )
    assert pr_left is not None and len(pr_left.left_seq) == 1

    # Word-final deletion `l > Ø / _ #` CANNOT fire immediately left of `b`!
    pq_final = _parse_simple_dsl(
        OrderedSoundRule(rule_id="PQ_FIN", dsl="l > Ø / _ #", rationale="test"),
        candidate_inventory=inv,
    )
    assert pq_final is not None
    assert (
        _pq_bleeds_env_set(
            pq_final, pr_left.left_seq[-1], side="left", focus_tokens=pr_left.target_tokens
        )
        is False
    )

    # `l > Ø / _ a` has right_seq[0] = {'a'}, disjoint from pr's target {'b'} -> False!
    pq_wrong_right = _parse_simple_dsl(
        OrderedSoundRule(rule_id="PQ_A", dsl="l > Ø / _ a", rationale="test"),
        candidate_inventory=inv,
    )
    assert pq_wrong_right is not None
    assert (
        _pq_bleeds_env_set(
            pq_wrong_right, pr_left.left_seq[-1], side="left", focus_tokens=pr_left.target_tokens
        )
        is False
    )

    # `l > Ø / _ {a, #}` (B10 interaction): right_seq[0] = {'a', '#'}, disjoint from {'b'} -> False!
    pq_brace_no_b = _parse_simple_dsl(
        OrderedSoundRule(rule_id="PQ_BA", dsl="l > Ø / _ {a, #}", rationale="test"),
        candidate_inventory=inv,
    )
    assert pq_brace_no_b is not None
    assert (
        _pq_bleeds_env_set(
            pq_brace_no_b, pr_left.left_seq[-1], side="left", focus_tokens=pr_left.target_tokens
        )
        is False
    )

    # `l > Ø / _ {b, #}`: right_seq[0] = {'b', '#'} intersects {'b'} -> True!
    pq_brace_with_b = _parse_simple_dsl(
        OrderedSoundRule(rule_id="PQ_BB", dsl="l > Ø / _ {b, #}", rationale="test"),
        candidate_inventory=inv,
    )
    assert pq_brace_with_b is not None
    assert (
        _pq_bleeds_env_set(
            pq_brace_with_b, pr_left.left_seq[-1], side="left", focus_tokens=pr_left.target_tokens
        )
        is True
    )

    # Mirror image on RIGHT side: `k > ʃ / _ $FRONT_VOWEL` with `i > Ø / # _` or `i > Ø / m _` -> False!
    pr_right = _parse_simple_dsl(
        OrderedSoundRule(rule_id="PR2", dsl="k > ʃ / _ $FRONT_VOWEL", rationale="test"),
        candidate_inventory=inv,
    )
    assert pr_right is not None and len(pr_right.right_seq) == 1
    pq_init = _parse_simple_dsl(
        OrderedSoundRule(rule_id="PQ_INIT", dsl="i > Ø / # _", rationale="test"),
        candidate_inventory=inv,
    )
    pq_wrong_left = _parse_simple_dsl(
        OrderedSoundRule(rule_id="PQ_M", dsl="i > Ø / m _", rationale="test"),
        candidate_inventory=inv,
    )
    pq_right_left = _parse_simple_dsl(
        OrderedSoundRule(rule_id="PQ_K", dsl="i > Ø / k _", rationale="test"),
        candidate_inventory=inv,
    )
    assert pq_init is not None and pq_wrong_left is not None and pq_right_left is not None
    assert (
        _pq_bleeds_env_set(
            pq_init, pr_right.right_seq[0], side="right", focus_tokens=pr_right.target_tokens
        )
        is False
    )
    assert (
        _pq_bleeds_env_set(
            pq_wrong_left, pr_right.right_seq[0], side="right", focus_tokens=pr_right.target_tokens
        )
        is False
    )
    assert (
        _pq_bleeds_env_set(
            pq_right_left, pr_right.right_seq[0], side="right", focus_tokens=pr_right.target_tokens
        )
        is True
    )


def test_b1_audit_repro_word_final_deletion_zero_false_and_unconditional_witness_gate() -> None:
    """Audit repro: `b > p / $CONSONANT _` + `l > Ø / _ #` yields 0; unconditional `l > Ø` yields only `l p`."""
    # 7 concepts where sister B has C + p (post-consonantal devoicing) and child A lost C + keeps b.
    # Only C01 (`l p`) actually has `l` in the sister's left trigger slot!
    triggers = [
        ("C01", "l"),
        ("C02", "r"),
        ("C03", "n"),
        ("C04", "m"),
        ("C05", "k"),
        ("C06", "t"),
        ("C07", "s"),
    ]
    forms: dict[str, dict[str, tuple[str, ...]]] = {}
    for idx, (cid, trig) in enumerate(triggers):
        tail = ("a", "t", "k", "n", "m", "r", "i")[idx]
        forms[cid] = {
            "A": ("b", "a", tail),
            "B": (trig, "p", "a", tail),
            "C": (trig, "b", "a", tail),
        }

    # 1. Word-final daughter rule `l > Ø / _ #` -> 0 false bleeding violations!
    ws_final = _make_ws(forms, dataset_id="b1_final_repro")
    propose_clade(
        ws_final,
        rationale="Post-consonantal devoicing clade rule.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=(
            OrderedSoundRuleSpec(
                rationale="b > p after consonant.",
                rule_id="R_BP",
                dsl="b > p / $CONSONANT _",
            ),
        ),
    )
    ws_final.commit_mutation(
        "add_final_l_del",
        "Add word-final l > Ø / _ # on Proto_AB->A.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(
                        rule_id="A_LFIN",
                        dsl="l > Ø / _ #",
                        rationale="Word-final l deletion.",
                    ),
                ),
            }
        },
    )
    audit_final = run_clade_consistency(ws_final, node_id="Proto_AB")
    bled_final = [
        v
        for v in audit_final["chronology_prefix_violations"]
        if v["violation_kind"] == "daughter_bled_clade_rule"
    ]
    assert bled_final == []

    # 2. Unconditional daughter rule `l > Ø / _` -> witness gate admits ONLY C01 (`l p`), not the 6 non-`l`!
    ws_uncond = _make_ws(forms, dataset_id="b1_uncond_repro")
    propose_clade(
        ws_uncond,
        rationale="Post-consonantal devoicing clade rule.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=(
            OrderedSoundRuleSpec(
                rationale="b > p after consonant.",
                rule_id="R_BP",
                dsl="b > p / $CONSONANT _",
            ),
        ),
    )
    ws_uncond.commit_mutation(
        "add_uncond_l_del",
        "Add unconditional l > Ø / _ on Proto_AB->A.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(
                        rule_id="A_LALL",
                        dsl="l > Ø / _",
                        rationale="Unconditional l deletion.",
                    ),
                ),
            }
        },
    )
    audit_uncond = run_clade_consistency(ws_uncond, node_id="Proto_AB")
    bled_uncond = [
        v
        for v in audit_uncond["chronology_prefix_violations"]
        if v["violation_kind"] == "daughter_bled_clade_rule"
    ]
    assert len(bled_uncond) == 1
    assert bled_uncond[0]["witness_count"] == 1
    assert bled_uncond[0]["example_concepts"] == ["C01"]


# =============================================================================
# 2. B10: forward_engine.py `#` inside outermost brace disjunction `{..., #}`
# =============================================================================


def test_b10_braced_word_edge_runtime_and_parse_validation() -> None:
    """Outermost `{..., #}` matches domain edges & segments; non-outermost / LHS rejected."""
    engine = ForwardRuleEngine()

    # Right-side outermost `{t, p, #}`
    r_right = parse_forward_rule("k > ʔ / _ {t, p, #}", rule_id="R_RIGHT")
    assert engine.apply_rule(r_right, ("p", "a", "k")).output_segments == ("p", "a", "ʔ")
    assert engine.apply_rule(r_right, ("p", "a", "k", "t", "a")).output_segments == (
        "p",
        "a",
        "ʔ",
        "t",
        "a",
    )
    assert engine.apply_rule(r_right, ("p", "a", "k", "p", "a")).output_segments == (
        "p",
        "a",
        "ʔ",
        "p",
        "a",
    )
    step_no_r = engine.apply_rule(r_right, ("p", "a", "k", "a"))
    assert step_no_r.applied is False
    assert step_no_r.output_segments == ("p", "a", "k", "a")
    # Word-final before trailing Chao tone token
    assert engine.apply_rule(r_right, ("p", "a", "k", "⁵⁵")).output_segments == (
        "p",
        "a",
        "ʔ",
        "⁵⁵",
    )
    # Opaque compound boundary `+` acts as prosodic domain edge
    assert engine.apply_rule(
        r_right, ("p", "a", "k", "+", "m", "a", "n")
    ).output_segments == ("p", "a", "ʔ", "+", "m", "a", "n")

    # Left-side outermost `{t, #}` and multi-token `{t, #} a _`
    r_left = parse_forward_rule("b > p / {t, #} _", rule_id="R_LEFT")
    assert engine.apply_rule(r_left, ("b", "a")).output_segments == ("p", "a")
    assert engine.apply_rule(r_left, ("t", "b", "a")).output_segments == ("t", "p", "a")
    assert engine.apply_rule(r_left, ("k", "b", "a")).applied is False

    r_left_2 = parse_forward_rule("b > p / {t, #} a _", rule_id="R_LEFT2")
    assert engine.apply_rule(r_left_2, ("a", "b", "a")).output_segments == ("a", "p", "a")
    assert engine.apply_rule(r_left_2, ("t", "a", "b", "a")).output_segments == (
        "t",
        "a",
        "p",
        "a",
    )
    assert engine.apply_rule(r_left_2, ("k", "a", "b", "a")).applied is False
    assert engine.apply_rule(r_left_2, ("b", "a")).applied is False

    # Multi-token right `_ a {t, #}`
    r_right_2 = parse_forward_rule("k > ʔ / _ a {t, #}", rule_id="R_RIGHT2")
    assert engine.apply_rule(r_right_2, ("p", "k", "a")).output_segments == ("p", "ʔ", "a")
    assert engine.apply_rule(r_right_2, ("p", "k", "a", "t")).output_segments == (
        "p",
        "ʔ",
        "a",
        "t",
    )
    assert engine.apply_rule(r_right_2, ("p", "k", "a", "m")).applied is False

    # Standalone `{#}` maps to word_initial / word_final
    r_solo_init = parse_forward_rule("b > p / {#} _", rule_id="R_SOLO_L")
    assert r_solo_init.word_initial is True
    assert r_solo_init.left_context == ()
    assert engine.apply_rule(r_solo_init, ("b", "a")).output_segments == ("p", "a")
    assert engine.apply_rule(r_solo_init, ("a", "b", "a")).applied is False

    r_solo_fin = parse_forward_rule("k > ʔ / _ {#}", rule_id="R_SOLO_R")
    assert r_solo_fin.word_final is True
    assert r_solo_fin.right_context == ()
    assert engine.apply_rule(r_solo_fin, ("p", "a", "k")).output_segments == ("p", "a", "ʔ")
    assert engine.apply_rule(r_solo_fin, ("p", "a", "k", "a")).applied is False

    # Vowel-tier rule with `{i, #}` demotes to segmental so `#` fires cleanly
    r_vt = parse_forward_rule("a > e / _ {i, #}", tier="vowel", rule_id="R_VT")
    assert r_vt.tier == ProsodicTier.SEGMENTAL
    assert engine.apply_rule(r_vt, ("p", "a")).output_segments == ("p", "e")
    assert engine.apply_rule(r_vt, ("p", "a", "i")).output_segments == ("p", "e", "i")

    # Parse-time rejections: non-outermost brace or LHS containing `#`
    for bad_dsl in (
        "b > p / a {t, #} _",
        "b > p / # {t, #} _",
        "k > ʔ / _ {t, #} a",
        "k > ʔ / _ {t, #} #",
        "{k, #} > ʔ / _",
        "# > ʔ / _",
    ):
        with pytest.raises(ValueError):
            parse_forward_rule(bad_dsl, rule_id="R_BAD")


# =============================================================================
# 3. B11: lexical_repairs.py boundary preservation & sequential pattern stacking
# =============================================================================


def test_b11_preserve_inner_boundaries_multi_pattern_stacking_and_straddle_guard() -> None:
    """Preserves inner `+`/`-`, prevents sequential pattern overwrite, and skips straddling affixes."""
    # Direct unit test of `_apply_pattern_preserving_boundaries` straddle rejection
    strad_seg = _sanitize_segmented_tokens(("t", "+", "ə", "p", "a", "k"))
    strad_m, out_seg, out_smap = _apply_pattern_preserving_boundaries(
        strad_seg,
        _initial_stem_map(strad_seg),
        pattern_kind="prefix",
        affix_segments=("t", "ə"),
        boundary_marker="-",
    )
    assert strad_m.matched is False
    assert strad_m.skipped_reason == "affix_straddles_boundary"
    assert out_seg == ("t", "+", "ə", "p", "a", "k")
    assert out_smap == (0, 2, 3, 4, 5)

    # Full workspace test: double prefixes `kə-` + `mə-`, inner compound `+`, cut-edge `+`, straddler
    ws = _make_ws(
        {
            "C01": {
                "L1": ("k", "ə", "m", "ə", "s", "ŋ", "a"),
                "L2": ("s", "ŋ", "a"),
            },
            "C02": {
                "L1": ("k", "ə", "m", "ə", "t", "a", "+", "k", "u"),
                "L2": ("t", "a", "+", "k", "u"),
            },
            "C03": {
                "L1": ("k", "ə", "+", "m", "ə", "p", "o", "r"),
                "L2": ("p", "o", "r"),
            },
            "C04": {
                "L1": ("k", "+", "ə", "m", "ə", "l", "a", "n"),  # k+ə straddles `kə`!
                "L2": ("l", "a", "n"),
            },
            "C05": {
                "L1": ("m", "ə", "b", "u", "+", "r", "i"),
                "L2": ("b", "u", "r", "i"),
            },
            "C06": {
                "L1": ("p", "a", "t", "a"),  # untouched form to trigger emend_form_orthography sync
                "L2": ("p", "a", "t", "a"),
            },
        },
        dataset_id="b11_boundary_stack",
    )

    # Apply pattern 1: `kə+`
    res1 = apply_morpheme_pattern(
        ws,
        rationale="Segment outer kə+ prefix across L1.",
        language_id="L1",
        pattern_kind="prefix",
        affix_segments=("k", "ə"),
        boundary_marker="+",
        dry_run=False,
    )
    assert res1.matched_count == 3  # C01, C02, C03; C04 skipped (straddles boundary!)
    assert "F_L1_C04_01" not in res1.affected_form_ids
    ov1 = ws.current_snapshot.segmentation_overlays[ws.current_snapshot.active_segmentation_overlay_id]
    assert ov1["F_L1_C01_01"] == ("k", "ə", "+", "m", "ə", "s", "ŋ", "a")
    assert ov1["F_L1_C02_01"] == ("k", "ə", "+", "m", "ə", "t", "a", "+", "k", "u")
    # Existing `+` at cut point kept without duplication!
    assert ov1["F_L1_C03_01"] == ("k", "ə", "+", "m", "ə", "p", "o", "r")

    # Apply pattern 2: `mə-` on the SAME forms (regression for latent :655-656 overwrite bug!)
    res2 = apply_morpheme_pattern(
        ws,
        rationale="Segment inner mə- prefix across L1.",
        language_id="L1",
        pattern_kind="prefix",
        affix_segments=("m", "ə"),
        boundary_marker="-",
        dry_run=False,
    )
    assert res2.matched_count == 4  # C01, C02, C03, C05
    ov2 = ws.current_snapshot.segmentation_overlays[ws.current_snapshot.active_segmentation_overlay_id]
    assert ov2["F_L1_C01_01"] == ("k", "ə", "+", "m", "ə", "-", "s", "ŋ", "a")
    assert ov2["F_L1_C02_01"] == ("k", "ə", "+", "m", "ə", "-", "t", "a", "+", "k", "u")
    assert ov2["F_L1_C03_01"] == ("k", "ə", "+", "m", "ə", "-", "p", "o", "r")
    assert ov2["F_L1_C05_01"] == ("m", "ə", "-", "b", "u", "+", "r", "i")

    # Trigger `synchronize_morpheme_patterns_and_overlays` via `emend_form_orthography` on C06:
    # previously :655-656 overwrote C01/C02/C03 losing `kə+` AND :611 stripped inner `+`!
    emend_form_orthography(
        ws,
        rationale="Fix transcription typo on C06 to trigger overlay synchronization.",
        ruling_out_untouched_retention="Isolated diacritic typo.",
        ruling_out_unrecognized_conditioning="No conditioning environment.",
        ruling_out_borrowing_or_analogy="Inherited core vocabulary.",
        form_id="F_L1_C06_01",
        error_kind="diacritic_omission",
        original_segments=("p", "a", "t", "a"),
        emended_segments=("pʰ", "a", "t", "a"),
    )
    snap_sync = ws.current_snapshot
    ov_sync = snap_sync.segmentation_overlays[snap_sync.active_segmentation_overlay_id]
    assert ov_sync["F_L1_C01_01"] == ("k", "ə", "+", "m", "ə", "-", "s", "ŋ", "a")
    assert ov_sync["F_L1_C02_01"] == ("k", "ə", "+", "m", "ə", "-", "t", "a", "+", "k", "u")
    assert ov_sync["F_L1_C03_01"] == ("k", "ə", "+", "m", "ə", "-", "p", "o", "r")
    assert ov_sync["F_L1_C05_01"] == ("m", "ə", "-", "b", "u", "+", "r", "i")
    assert "F_L1_C04_01" not in ov_sync

    # Direct `apply_morpheme_patterns_to_segments` agrees on straddler C04 (does NOT strip kə,
    # and preserves original `+` boundary on unmatched forms!).
    assert apply_morpheme_patterns_to_segments(
        "F_L1_C04_01",
        "L1",
        ("k", "+", "ə", "m", "ə", "l", "a", "n"),
        snap_sync.morpheme_patterns,
    ) == ("k", "+", "ə", "m", "ə", "l", "a", "n")
    # And strips BOTH private prefixes cleanly on C02 while preserving inner `+`!
    assert apply_morpheme_patterns_to_segments(
        "F_L1_C02_01",
        "L1",
        ov_sync["F_L1_C02_01"],
        snap_sync.morpheme_patterns,
    ) == ("t", "a", "+", "k", "u")

    # Removing pattern 2 cleanly restores pattern 1 + inner `+` boundaries!
    remove_morpheme_pattern(
        ws,
        rationale="Remove inner mə- prefix to verify overlay rebuild.",
        pattern_id=res2.pattern_id,
    )
    ov_rem = ws.current_snapshot.segmentation_overlays[
        ws.current_snapshot.active_segmentation_overlay_id
    ]
    assert ov_rem["F_L1_C01_01"] == ("k", "ə", "+", "m", "ə", "s", "ŋ", "a")
    assert ov_rem["F_L1_C02_01"] == ("k", "ə", "+", "m", "ə", "t", "a", "+", "k", "u")
    assert ov_rem["F_L1_C03_01"] == ("k", "ə", "+", "m", "ə", "p", "o", "r")
    assert "F_L1_C05_01" not in ov_rem

    # Direct call to `synchronize_morpheme_patterns_and_overlays` is idempotent on overlay content.
    synced_mps, synced_id, synced_ovs = synchronize_morpheme_patterns_and_overlays(
        ws,
        prev_snap=ws.current_snapshot,
        alloc=WorkspaceIdAllocator(),
        morpheme_patterns=ws.current_snapshot.morpheme_patterns,
        orthography_emendations=ws.current_snapshot.orthography_emendations,
        borrowings=ws.current_snapshot.borrowings,
        base_active_overlay_id=ws.current_snapshot.active_segmentation_overlay_id,
        base_segmentation_overlays=ws.current_snapshot.segmentation_overlays,
    )
    assert synced_id == ws.current_snapshot.active_segmentation_overlay_id
    assert synced_ovs[synced_id]["F_L1_C02_01"] == ("k", "ə", "+", "m", "ə", "t", "a", "+", "k", "u")
    assert len(synced_mps) == 1


# =============================================================================
# 4. B15 & S3: contact.py unstripped `(surface)` stage + unapplied p-stage fix
# =============================================================================


def test_b15_surface_donor_stage_beats_stripped_mismatch_for_prefixed_loan() -> None:
    """Donor leaf with morpheme pattern emits unstripped `(surface)` stage matching unstripped loan."""
    _LOAN_STRATUM_CACHE.clear()
    ws = _make_ws(
        {
            "BODY": {
                # Donor Situ has doublet: native `skru` AND prefixed `tə+ʃne` (mp strips `tə+` -> `ʃne`)
                "Situ": [("s", "k", "r", "u"), ("t", "ə", "ʃ", "n", "e")],
                # Recipient Japhug borrowed the FULL prefixed form `təsni` (no `tə-` pattern on Japhug!)
                "Japhug": ("t", "ə", "s", "n", "i"),
                # Sister Zbu retains native `skru`
                "Zbu": ("s", "k", "r", "u"),
            },
            "C02": {
                "Situ": ("t", "ə", "p", "a", "k"),
                "Japhug": ("p", "a", "k"),
                "Zbu": ("p", "a", "k"),
            },
            "C03": {
                "Situ": ("t", "ə", "m", "a", "n"),
                "Japhug": ("m", "a", "n"),
                "Zbu": ("m", "a", "n"),
            },
            "C04": {
                "Situ": ("t", "ə", "k", "o", "r"),
                "Japhug": ("k", "o", "r"),
                "Zbu": ("k", "o", "r"),
            },
        },
        dataset_id="b15_surface_loan",
    )

    apply_morpheme_pattern(
        ws,
        rationale="Strip Situ nominal prefix tə+.",
        language_id="Situ",
        pattern_kind="prefix",
        affix_segments=("t", "ə"),
        boundary_marker="+",
        dry_run=False,
    )
    ws.commit_mutation(
        "commit_root_proto",
        "Seed Root proto-form for BODY = skru so Japhug təsni fails inheritance.",
        lambda s, _a: {
            "node_proto_lexicons": {
                **s.node_proto_lexicons,
                "Root": _proto_state(
                    "Root",
                    {
                        "BODY": ("s", "k", "r", "u"),
                        "C02": ("p", "a", "k"),
                        "C03": ("m", "a", "n"),
                        "C04": ("k", "o", "r"),
                    },
                    s.rev + 1,
                ),
            }
        },
    )

    res = check_loan_stratum(ws, form_id="F_Japhug_BODY_01")
    situ_cand = next(c for c in res.candidates if c.donor_id == "Situ")
    assert situ_cand.donor_form_id == "F_Situ_BODY_02"
    assert situ_cand.donor_stage_segments == ("t", "ə", "ʃ", "n", "e")
    assert "(surface)" in situ_cand.explanation
    assert situ_cand.feature_ned < 0.15
    assert res.suggested_donor == "Situ"


def test_s3_skip_unapplied_p_stages_no_lca_leak_and_ancestor_explanation() -> None:
    """Unapplied p-stages are skipped (no LCA leak), p numbering kept, ancestor wording clarified."""
    _LOAN_STRATUM_CACHE.clear()
    ws = _make_ws(
        {
            # C001: Root=pata. On Root->East: R1 (x>y) does NOT apply; on East->E1: R3 (t>d) applies.
            # W1 keeps pata (inherited from Root, after skipping W-rule? No: W1 fails Root->West p>f).
            # Unapplied Root:C001:p1 (pata, baked=[]) MUST NOT leak as a loan stage from E1!
            "C001": {
                "E1": ("p", "a", "d", "a"),
                "E2": ("p", "a", "t", "a"),
                "W1": ("p", "a", "t", "a"),
                "W2": ("f", "a", "t", "a"),
            },
            # C002: Root=paka. On Root->East: R1 (x>y, unapplied) then R2 (p>f -> faka).
            # On East->E1: R3 (k>g -> faga). W1 borrowed intermediate stage `faka` (Root:C002:p2)!
            "C002": {
                "E1": ("f", "a", "g", "a"),
                "E2": ("f", "a", "k", "a"),
                "W1": ("f", "a", "k", "a"),
                "W2": ("p", "a", "k", "a"),
            },
        },
        dataset_id="s3_unapplied_p_stage",
    )

    propose_clade(
        ws,
        rationale="Group East(E1, E2).",
        parent_id="Root",
        children=("E1", "E2"),
        proposed_node_id="East",
        defining_rules=(
            OrderedSoundRuleSpec(rationale="No-op x>y rule.", rule_id="R_NOOP", dsl="x > y / _"),
            OrderedSoundRuleSpec(rationale="East p>f on C002.", rule_id="R_EPF", dsl="p > f / _ a k"),
        ),
    )
    propose_clade(
        ws,
        rationale="Group West(W1, W2).",
        parent_id="Root",
        children=("W1", "W2"),
        proposed_node_id="West",
        defining_rules=(
            OrderedSoundRuleSpec(rationale="West p>f before t.", rule_id="R_WPF", dsl="p > f / _ a t"),
        ),
    )
    ws.commit_mutation(
        "seed_branch_rules_and_root",
        "Add E1 voicing rules and Root proto-forms.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "East->E1": (
                    OrderedSoundRule(rule_id="R_E1_TD", dsl="t > d / _", rationale="E1 t>d."),
                    OrderedSoundRule(rule_id="R_E1_KG", dsl="k > g / _", rationale="E1 k>g."),
                ),
            },
            "node_proto_lexicons": {
                **s.node_proto_lexicons,
                "Root": _proto_state(
                    "Root",
                    {
                        "C001": ("p", "a", "t", "a"),
                        "C002": ("p", "a", "k", "a"),
                    },
                    s.rev + 1,
                ),
            },
        },
    )

    # 1. C001 on W1: E1 must NOT leak unmodified LCA Root:C001:p1 with baked=[]!
    res_c001 = check_loan_stratum(ws, form_id="F_W1_C001_01", candidate_donor_ids=("E1",))
    e1_c001 = [c for c in res_c001.candidates if c.donor_id == "E1"]
    assert all(
        not (c.donor_form_id == "Root:C001:p1" and c.donor_rules_baked_in == ())
        for c in e1_c001
    )
    assert all(c.donor_stage_segments != ("p", "a", "t", "a") for c in e1_c001)

    # 2. C002 on W1 with candidate_donor_ids=("E1",):
    #    R_NOOP (p=1) did NOT apply; R_EPF (p=2) DID apply producing `faka`!
    #    p numbering is preserved (`Root:C002:p2`), baked=('R_EPF',), and explanation names ancestor Root!
    res_c002 = check_loan_stratum(ws, form_id="F_W1_C002_01", candidate_donor_ids=("E1",))
    e1_c002 = next(c for c in res_c002.candidates if c.donor_id == "E1")
    assert e1_c002.donor_form_id == "Root:C002:p2"
    assert e1_c002.donor_stage_segments == ("f", "a", "k", "a")
    assert e1_c002.donor_rules_baked_in == ("R_EPF",)
    assert "stage from ancestor Root of donor E1" in e1_c002.explanation


# =============================================================================
# 5. S5: correspondence_sets.py skip stress-only-different pairs in _screen_bucket
# =============================================================================


def test_s5_screen_bucket_skips_stress_only_tautology_keeps_real_splits() -> None:
    """Pairs differing only in stress marks are skipped; real segmental splits survive."""
    rows: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
    # 6 words with stress-only tautology ('a','ˈa') vs ('a','a') AND symmetric ('ˈo','o') vs ('o','ˈo'),
    # plus a genuine stress-conditioned reduction split: stressed ('ˈa','a') vs unstressed ('ə','a')!
    onsets = ("p", "t", "k", "m", "n", "l")
    for idx, c1 in enumerate(onsets, start=1):
        # Stress-only tautology on L2: ('a', 'ˈa') vs ('a', 'a')
        rows.append((f"S{idx:02d}", (c1, "a", "t", "a"), (c1, "ˈa", "t", "a")))
        # Symmetric stress shift with no segmental difference: ('ˈo', 'o') vs ('o', 'ˈo')
        rows.append((f"O{idx:02d}", (c1, "ˈo", "p", "o"), (c1, "o", "p", "ˈo")))
        # Genuine stress-conditioned vowel reduction in L1: stressed ('ˈa','a') vs unstressed ('ə','a')
        rows.append((f"R{idx:02d}", (c1, "ˈa", "k", "ə"), (c1, "a", "k", "a")))

    lex1 = LanguageLexicon(
        variety_id="L1",
        name="L1",
        forms=tuple(
            LexicalForm(
                form_id=f"L1:{cid}:1",
                variety_id="L1",
                concept_id=cid,
                segments=s1,
                cognate_set_id=cid,
                provenance=FormProvenance(dataset_id="s5", source_form_id=f"L1:{cid}"),
            )
            for cid, s1, _ in rows
        ),
    )
    lex2 = LanguageLexicon(
        variety_id="L2",
        name="L2",
        forms=tuple(
            LexicalForm(
                form_id=f"L2:{cid}:1",
                variety_id="L2",
                concept_id=cid,
                segments=s2,
                cognate_set_id=cid,
                provenance=FormProvenance(dataset_id="s5", source_form_id=f"L2:{cid}"),
            )
            for cid, _, s2 in rows
        ),
    )
    aln_map, _ = evidence_map(
        (lex1, lex2),
        SyllableTierAligner(),
        evidence_contract_version=UNITS_V3_CONTRACT_VERSION,
    )
    assocs = prosodic_context_association_pairs(aln_map, columns=("L1", "L2"), min_support=2)

    # No stress-only tautology pairs emitted!
    for a in assocs:
        ra, rb = a.segments
        assert {ra, rb} != {("a", "a"), ("a", "ˈa")}
        assert {ra, rb} != {("ˈa", "a"), ("a", "a")}
        assert {ra, rb} != {("ˈo", "o"), ("o", "ˈo")}

    # Real segmental reduction split ('ˈa', 'a') vs ('ə', 'a') IS preserved!
    assert any(
        {a.segments[0], a.segments[1]} == {("ˈa", "a"), ("ə", "a")}
        and a.condition in {"@stressed", "@initial_syllable", "@final_syllable"}
        for a in assocs
    )


# =============================================================================
# 6. #16 minor: cognacy.py:1374 accurate `>` operator when d_ned > d_cap
# =============================================================================


def test_minor_16_cognacy_disjunct_cluster_comparison_operator() -> None:
    """When Tier-1a donor has d_ned > d_cap via same_disjunct_cluster, format `>` not `<=`."""
    # Tree: Root -> North(N1, N2) and Root -> South(S1, S2).
    # On C_LOAN: Root=pata; North replaced pata with loan cognate to South's S1,
    # while S1 and N1/N2 share explicit disjunct cognate cluster cg_loan with d_ned > 0.20!
    forms: dict[str, dict[str, tuple[str, ...]]] = {
        f"C{i:02d}": {
            "N1": (("p", "t", "k", "m", "n")[i % 5], "a", ("l", "r", "s", "t", "p")[i % 5], "a"),
            "N2": (("p", "t", "k", "m", "n")[i % 5], "a", ("l", "r", "s", "t", "p")[i % 5], "a"),
            "S1": (("p", "t", "k", "m", "n")[i % 5], "a", ("l", "r", "s", "t", "p")[i % 5], "a"),
            "S2": (("p", "t", "k", "m", "n")[i % 5], "a", ("l", "r", "s", "t", "p")[i % 5], "a"),
        }
        for i in range(1, 13)
    }
    # C_LOAN: Root=pata (retained in S2), while N1/N2 = `ʒubek` and S1 = `tʃupi`
    # -> feature NED between `ʒubek` and `tʃupi` is > 0.20 (above default cap ~0.20),
    # yet both belong to the same disjunct cluster `cg1`!
    forms["C_LOAN"] = {
        "N1": ("ʒ", "u", "b", "e", "k"),
        "N2": ("ʒ", "u", "b", "e", "k"),
        "S1": ("tʃ", "u", "p", "i"),
        "S2": ("p", "a", "t", "a"),
    }
    forms["C_CLOSE"] = {
        "N1": ("ʃ", "o", "r", "u"),
        "N2": ("ʃ", "o", "r", "u"),
        "S1": ("ʃ", "o", "r", "u"),
        "S2": ("k", "a", "m", "a"),
    }
    ws = _make_ws(forms, dataset_id="minor16_disjunct_fmt", min_concepts=12)
    propose_clade(
        ws,
        rationale="Group North(N1, N2).",
        parent_id="Root",
        children=("N1", "N2"),
        proposed_node_id="North",
        defining_rules=(),
    )
    propose_clade(
        ws,
        rationale="Group South(S1, S2).",
        parent_id="Root",
        children=("S1", "S2"),
        proposed_node_id="South",
        defining_rules=(),
    )
    ws.commit_mutation(
        "seed_root_and_disjunct_cluster",
        "Seed Root proto-lexicon and disjunct cognate clusters for C_LOAN and C_CLOSE.",
        lambda s, _a: {
            "node_proto_lexicons": {
                **s.node_proto_lexicons,
                "Root": _proto_state(
                    "Root",
                    {
                        **{cid: forms[cid]["S2"] for cid in forms},
                        "C_LOAN": ("p", "a", "t", "a"),
                        "C_CLOSE": ("k", "a", "m", "a"),
                    },
                    s.rev + 1,
                ),
            },
            "cognate_clusters": {
                **s.cognate_clusters,
                "cg1": CognateClusterState(
                    cluster_id="cg1",
                    concept_id="C_LOAN",
                    form_ids=("F_N1_C_LOAN_01", "F_N2_C_LOAN_01", "F_S1_C_LOAN_01"),
                    rationale="Disjunct loan cluster linking North and S1.",
                ),
                "cg2": CognateClusterState(
                    cluster_id="cg2",
                    concept_id="C_CLOSE",
                    form_ids=("F_N1_C_CLOSE_01", "F_N2_C_CLOSE_01", "F_S1_C_CLOSE_01"),
                    rationale="Close disjunct loan cluster linking North and S1.",
                ),
            },
        },
    )

    res = inspect_cognate_candidates(ws, concept_ids=("C_LOAN", "C_CLOSE"))
    by_cid = {
        o.concept_id: o
        for o in res.cluster_outliers
        if o.inferred_recipient_clade == "North"
    }
    assert "C_LOAN" in by_cid, f"Expected North Tier-1a outlier for C_LOAN, got {res.cluster_outliers}"
    loan_reason = by_cid["C_LOAN"].reason
    assert "> cap=" in loan_reason
    assert "<= cap=" not in loan_reason
    assert "admitted via same disjunct cluster" in loan_reason

    assert "C_CLOSE" in by_cid, f"Expected North Tier-1a outlier for C_CLOSE, got {res.cluster_outliers}"
    close_reason = by_cid["C_CLOSE"].reason
    assert "<= cap=" in close_reason
    assert "admitted via same disjunct cluster" not in close_reason
