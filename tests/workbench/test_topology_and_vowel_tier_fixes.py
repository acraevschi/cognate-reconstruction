"""Comprehensive unit tests for Items 1, 2, 3, 5a, and 9a-dissolve.

Covers:
1. `_ParsedSimpleRule` & `_parse_simple_dsl` (primary `parse_forward_rule` delegation,
   workspace `candidate_inventory` scoping, M3 fallback parser, `#_`/`_#`/`V_V`,
   `[+front]`, spaced `{p, t, k} > {b, d, g}`, `$FRONT_VOWEL _ $BACK_VOWEL`,
   prosodic/structural `has_extra_condition`).
2. `_detect_chronology_prefix_violations` tightening:
   - Case 1: word-initial `b > p / # _` + intervocalic `b > β / V _ V` zero false blocker,
     chain-shift target recreation guard (`t > d` followed by `θ > t`), identity pair guard.
   - Case 2: positional 1-hop context checks (`V _ V` requires both sides on sister,
     no cross-OR between left/right, 2-hop environments skipped).
   - Case 3: strict new-membership (`t > d` does NOT feed `$CONSONANT`), sister-already-shifted
     exclusion, 2-hop skip, boundary compatibility, AND true-positive 1-hop target/left/right feeding.
3. `ForwardRuleEngine` `tier="vowel"` vs. `VOWEL_HARMONY` demotion & runtime guard
   (atonal + Chao-toned paths, non-throwing explicit `VOWEL_HARMONY` with consonant context).
4. `topology.py` stress-stripping hygiene (`_is_vowel`, `_is_front_vowel`,
   `_directional_change_cost`, `_resolve_active_forms` with `"ˈa"` & standalone `"ˈ"` +
   `ambiguous_slots` index remapping, `_extract_paradigm_ir_signals`, zero fake conflicts).
5. `dissolve_clade` borrowing `after_rule`/`before_rule` remapping & widening.
"""

from __future__ import annotations

from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    parse_forward_rule,
)
from cognate_reconstruction.schemas.forward import (
    ForwardRuleOperation,
    ProsodicTier,
)
from cognate_reconstruction.schemas.rules import ApplicationStatus
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    LexemeParadigm,
    ParadigmCellForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    BorrowingAnnotation,
    OrderedSoundRule,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    _directional_change_cost,
    _extract_paradigm_ir_signals,
    _is_front_vowel,
    _is_vowel,
    _parse_simple_dsl,
    _resolve_active_forms,
    diagnose_root_asymmetries,
    dissolve_clade,
    propose_clade,
    test_clade_consistency as run_clade_consistency,
)


def _make_ws(
    forms_by_concept: dict[str, dict[str, tuple[str, ...]]],
    *,
    dataset_id: str = "test_ds",
    ambiguous_by_form_id: dict[str, dict[int, tuple[str, ...]]] | None = None,
    llm_taxa: set[str] | None = None,
    paradigms: tuple[LexemeParadigm, ...] = (),
) -> FamilyWorkspace:
    taxa_ids = sorted({tid for cmap in forms_by_concept.values() for tid in cmap})
    llm_set = llm_taxa or set()
    padded = dict(forms_by_concept)
    filler_idx = 1
    while len(padded) < 10:
        fcid = f"Z_FILL_{filler_idx:02d}"
        filler_idx += 1
        if fcid in padded:
            continue
        padded[fcid] = {tid: ("m", "a", "n", "a") for tid in taxa_ids}
    concept_ids = tuple(sorted(padded.keys()))
    forms: list[InputForm] = []
    amb_map = ambiguous_by_form_id or {}
    for cid in concept_ids:
        for tid in taxa_ids:
            segs = padded[cid].get(tid)
            if segs is None:
                continue
            fid = f"{tid}:{cid}:1"
            if tid in llm_set:
                forms.append(
                    InputForm(
                        form_id=fid,
                        taxon_id=tid,
                        concept_id=cid,
                        segments=segs,
                        origin="llm_reconstructed",
                        candidate_rank=1,
                        confidence=0.9,
                        witness_role="primary_proto",
                        witness_support_count=2,
                        ambiguous_slots=amb_map.get(fid, {}),
                    )
                )
            else:
                forms.append(
                    InputForm(
                        form_id=fid,
                        taxon_id=tid,
                        concept_id=cid,
                        segments=segs,
                    )
                )
    taxa_specs = tuple(
        TaxonSpec(
            taxon_id=t,
            origin="llm_reconstructed",
            subsession_id=f"sub_{t}",
            member_leaf_ids=(f"{t}_a", f"{t}_b"),
        )
        if t in llm_set
        else TaxonSpec(taxon_id=t, origin="attested")
        for t in taxa_ids
    )
    return FamilyWorkspace(
        WordlistInput(
            dataset_id=dataset_id,
            taxa=taxa_specs,
            concept_ids=concept_ids,
            forms=tuple(forms),
            include_paradigms=bool(paradigms),
            paradigms=paradigms,
        )
    )


# =============================================================================
# 1. _parse_simple_dsl (Primary Delegation, Inventory Scoping & Fallback)
# =============================================================================


def test_parse_simple_dsl_boundaries_features_braces_and_inventory_scoping() -> None:
    inv = ("p", "t", "k", "b", "d", "g", "β", "ʃ", "a", "e", "i", "o", "u")

    # Word-initial boundary sets requires_word_initial=True and is_unconditional=False
    r_init = _parse_simple_dsl(
        OrderedSoundRule(rule_id="C1", dsl="b > p / # _"),
        candidate_inventory=inv,
    )
    assert r_init is not None
    assert r_init.requires_word_initial is True
    assert r_init.requires_word_final is False
    assert r_init.is_unconditional is False
    assert r_init.mapping_pairs == (("b", "p"),)

    # Unspaced #_ and V_V
    r_init_compact = _parse_simple_dsl(
        OrderedSoundRule(rule_id="C1b", dsl="b > p / #_"),
        candidate_inventory=inv,
    )
    assert r_init_compact is not None
    assert r_init_compact.requires_word_initial is True
    assert r_init_compact.is_unconditional is False

    r_vv = _parse_simple_dsl(
        OrderedSoundRule(rule_id="D1", dsl="b > β / V_V"),
        candidate_inventory=inv,
    )
    assert r_vv is not None
    assert r_vv.is_unconditional is False
    assert len(r_vv.left_seq) == 1 and len(r_vv.right_seq) == 1
    assert r_vv.left_seq[0] == frozenset({"a", "e", "i", "o", "u"})
    assert r_vv.right_seq[0] == frozenset({"a", "e", "i", "o", "u"})

    # Feature-conditioned environment `/ _ [+front]` is NEVER truncated by `[` stripping
    r_front = _parse_simple_dsl(
        OrderedSoundRule(rule_id="F1", dsl="k > ʃ / _ [+front]"),
        candidate_inventory=inv,
    )
    assert r_front is not None
    assert r_front.is_unconditional is False
    assert len(r_front.right_seq) == 1
    assert {"i", "e"} <= r_front.right_seq[0]
    assert "a" not in r_front.right_seq[0]
    assert "u" not in r_front.right_seq[0]

    # Spaced braces `{p, t, k} > {b, d, g} / V _ V` preserve exact positional pairing
    r_braces = _parse_simple_dsl(
        OrderedSoundRule(rule_id="B1", dsl="{p, t, k} > {b, d, g} / V _ V"),
        candidate_inventory=inv,
    )
    assert r_braces is not None
    assert r_braces.target_tokens == frozenset({"p", "t", "k"})
    assert r_braces.replacement_tokens == frozenset({"b", "d", "g"})
    assert r_braces.mapping_pairs == (("p", "b"), ("t", "d"), ("k", "g"))
    assert r_braces.is_unconditional is False

    # Underscored class identifiers `$FRONT_VOWEL _ $BACK_VOWEL` split cleanly on focus `_`
    r_cls_env = _parse_simple_dsl(
        OrderedSoundRule(rule_id="E1", dsl="t > d / $FRONT_VOWEL _ $BACK_VOWEL"),
        candidate_inventory=inv,
    )
    assert r_cls_env is not None
    assert r_cls_env.is_unconditional is False
    assert r_cls_env.left_seq == (frozenset({"e", "i"}),)
    assert r_cls_env.right_seq == (frozenset({"o", "u"}),)

    # Workspace candidate_inventory scoping prevents expanding $CONSONANT to 737 symbols
    r_cons = _parse_simple_dsl(
        OrderedSoundRule(rule_id="K1", dsl="i > y / _ $CONSONANT $BACK_VOWEL"),
        candidate_inventory=inv,
    )
    assert r_cons is not None
    assert len(r_cons.right_seq) == 2
    assert r_cons.right_seq[0] == frozenset({"p", "t", "k", "b", "d", "g", "β", "ʃ"})
    assert r_cons.right_seq[1] == frozenset({"o", "u"})

    # Feature delta `$VOICELESS_STOP > [+voice] / _` resolves paired mapping_pairs
    r_delta = _parse_simple_dsl(
        OrderedSoundRule(rule_id="V1", dsl="$VOICELESS_STOP > [+voice] / _"),
        candidate_inventory=inv,
    )
    assert r_delta is not None
    assert r_delta.is_unconditional is True
    assert set(r_delta.mapping_pairs) == {("p", "b"), ("t", "d"), ("k", "g")}

    # Prosodic anchor forces has_extra_condition=True -> is_unconditional=False
    r_pros = _parse_simple_dsl(
        OrderedSoundRule(rule_id="P1", dsl="a > o / @stressed"),
        candidate_inventory=inv,
    )
    assert r_pros is not None
    assert r_pros.has_extra_condition is True
    assert r_pros.is_unconditional is False


def test_parse_simple_dsl_fallback_m3_syntax() -> None:
    """Free-form M3 rules (plural class aliases, unspaced #V_V, [tier=...]) use clean fallback."""
    inv = ("p", "t", "k", "b", "d", "g", "a", "e", "i", "o", "u")

    # $VOWELS triggers fallback (not in BUILTIN_BIPA_NATURAL_CLASSES), preserving [+front] & braces!
    r_fb = _parse_simple_dsl(
        OrderedSoundRule(
            rule_id="FB1",
            dsl="SUBSTITUTE: {p, t, k} > {b, d, g} / $VOWELS _ [+front] [tier=segmental]",
        ),
        candidate_inventory=inv,
    )
    assert r_fb is not None
    assert r_fb.is_unconditional is False
    assert r_fb.mapping_pairs == (("p", "b"), ("t", "d"), ("k", "g"))
    assert r_fb.left_seq == (frozenset({"a", "e", "i", "o", "u"}),)
    assert r_fb.right_seq == (frozenset({"e", "i"}),)

    # Unspaced #V_V# in fallback captures both word boundaries cleanly
    r_fb_bnd = _parse_simple_dsl(
        OrderedSoundRule(rule_id="FB2", dsl="$STOPS > b / #V_V#"),
        candidate_inventory=inv,
    )
    assert r_fb_bnd is not None
    assert r_fb_bnd.requires_word_initial is True
    assert r_fb_bnd.requires_word_final is True
    assert r_fb_bnd.is_unconditional is False
    assert len(r_fb_bnd.left_seq) == 1
    assert len(r_fb_bnd.right_seq) == 1


# =============================================================================
# 2. _detect_chronology_prefix_violations — Cases 1, 2, 3
# =============================================================================


def test_case1_word_initial_devoicing_and_intervocalic_lenition_no_false_blocker() -> None:
    """Word-initial `b > p / # _` + intervocalic `b > β / V _ V` produces ZERO prefix violations."""
    forms: dict[str, dict[str, tuple[str, ...]]] = {}
    for i in range(1, 7):
        cid = f"C{i:02d}"
        coda = ("l", "m", "n", "r")[i % 4]
        forms[cid] = {
            "A": ("p", "a", "β", "a", coda),
            "B": ("p", "a", "b", "a", coda),
            "C": ("b", "a", "b", "a", coda),
        }
    ws = _make_ws(forms, dataset_id="init_vs_intervoc")
    propose_clade(
        ws,
        rationale="Group A and B on shared word-initial b > p / # _.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=({"rule_id": "AB1", "dsl": "b > p / # _", "rationale": "Initial devoicing."},),
    )
    ws.commit_mutation(
        "add_daughter_lenition",
        "Add daughter intervocalic lenition b > β / V _ V on Proto_AB->A.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(
                        rule_id="A1",
                        dsl="b > β / V _ V",
                        rationale="Intervocalic lenition in A.",
                    ),
                ),
            }
        },
    )
    audit = run_clade_consistency(ws, node_id="Proto_AB")
    assert audit["chronology_prefix_violations"] == []

    # diagnose_root_asymmetries also must NOT list b > p / # _ as an unconditional merger hint
    root_diag = diagnose_root_asymmetries(ws)
    assert not any("AB1" in note for note in root_diag["branch_rule_merger_hints"])


def test_case1_chain_shift_target_recreation_guard() -> None:
    """Unconditional `t > d` followed by `θ > t` (on clade or daughter edge) does NOT falsely bleed `t > s`."""
    forms = {
        f"C{i:02d}": {
            "A": ("d", "a", "s", "i"),
            "B": ("d", "a", "t", "i"),
            "C": ("t", "a", "θ", "i"),
        }
        for i in range(1, 6)
    }
    ws = _make_ws(forms, dataset_id="chain_shift_clade")
    propose_clade(
        ws,
        rationale="Chain shift on clade edge: t > d then θ > t.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=(
            {"rule_id": "C1", "dsl": "t > d / _", "rationale": "Drag chain step 1."},
            {"rule_id": "C2", "dsl": "θ > t / _", "rationale": "Drag chain step 2 recreates t."},
        ),
    )
    ws.commit_mutation(
        "add_daughter_t_shift",
        "Add daughter rule t > s / _ i targeting recreated t.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(
                        rule_id="A1",
                        dsl="t > s / _ i",
                        rationale="Assibilate recreated t before i.",
                    ),
                ),
            }
        },
    )
    audit = run_clade_consistency(ws, node_id="Proto_AB")
    assert not any(
        v["violation_kind"] == "daughter_target_bled_by_clade_rule"
        for v in audit["chronology_prefix_violations"]
    )

    # Also verify recreation on daughter_edge BEFORE daughter_rule skips Case 1
    ws2 = _make_ws(forms, dataset_id="chain_shift_daughter")
    propose_clade(
        ws2,
        rationale="Unconditional t > d on clade edge.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=({"rule_id": "C1", "dsl": "t > d / _", "rationale": "Voicing."},),
    )
    ws2.commit_mutation(
        "add_daughter_recreation_then_shift",
        "Daughter recreates t from θ before assibilating t.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(rule_id="A1", dsl="θ > t / _", rationale="Recreates t."),
                    OrderedSoundRule(rule_id="A2", dsl="t > s / _ i", rationale="Targets recreated t."),
                ),
            }
        },
    )
    audit2 = run_clade_consistency(ws2, node_id="Proto_AB")
    assert not any(
        v["violation_kind"] == "daughter_target_bled_by_clade_rule"
        for v in audit2["chronology_prefix_violations"]
    )


def test_case3_eliminates_false_positives_and_detects_genuine_1hop_feeding() -> None:
    """Case 3 rejects `t > d` feeding `$CONSONANT`, sister-shifted & 2-hop; detects true 1-hop feeds."""
    # 1. False-positive guard: clade `i > y / _ $CONSONANT $BACK_VOWEL` + daughter `t > d / # _`
    fp_forms = {
        f"W{i:02d}": {
            "A": ("d", "y", "r", "u"),
            "B": ("t", "y", "r", "u"),
            "C": ("t", "i", "r", "u"),
        }
        for i in range(1, 7)
    }
    ws_fp = _make_ws(fp_forms, dataset_id="case3_fp_consonant")
    propose_clade(
        ws_fp,
        rationale="Shared umlaut before C + back vowel.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=(
            {
                "rule_id": "R1",
                "dsl": "i > y / _ $CONSONANT $BACK_VOWEL",
                "tier": "vowel",
                "rationale": "Rounding before C + back vowel.",
            },
        ),
    )
    ws_fp.commit_mutation(
        "add_initial_voicing",
        "Add daughter initial voicing t > d / # _.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(rule_id="A1", dsl="t > d / # _", rationale="Initial voicing."),
                ),
            }
        },
    )
    audit_fp = run_clade_consistency(ws_fp, node_id="Proto_AB")
    assert audit_fp["chronology_prefix_violations"] == []

    # 2. Sister-already-shifted exclusion: clade `k > ʃ / _ i`, daughter `e > i / _`,
    #    but BOTH A and B have `ʃ i` (sister already shifted -> NOT daughter-fed!).
    sister_shifted_forms = {
        f"S{i:02d}": {
            "A": ("ʃ", "i", "l", "a"),
            "B": ("ʃ", "i", "l", "a"),
            "C": ("k", "i", "l", "a"),
        }
        for i in range(1, 6)
    }
    ws_ss = _make_ws(sister_shifted_forms, dataset_id="case3_sister_shifted")
    propose_clade(
        ws_ss,
        rationale="Shared palatalization.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=({"rule_id": "R1", "dsl": "k > ʃ / _ i", "rationale": "Palatalization."},),
    )
    ws_ss.commit_mutation(
        "add_e_to_i",
        "Add e > i on A.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(rule_id="A1", dsl="e > i / _", rationale="Vowel raising."),
                ),
            }
        },
    )
    audit_ss = run_clade_consistency(ws_ss, node_id="Proto_AB")
    assert audit_ss["chronology_prefix_violations"] == []

    # 3. True positive — Right-env 1-hop feeding:
    #    clade `k > ʃ / _ i`, daughter A has `e > i / _` and shifts `*k e > k i > ʃ i`
    #    while sister B retains unshifted `k e`!
    tp_right_forms = {
        f"R{i:02d}": {
            "A": ("ʃ", "i", ("l", "m", "n", "r")[i % 4], "a"),
            "B": ("k", "e", ("l", "m", "n", "r")[i % 4], "a"),
            "C": ("k", "e", ("l", "m", "n", "r")[i % 4], "a"),
        }
        for i in range(1, 7)
    }
    ws_tp_r = _make_ws(tp_right_forms, dataset_id="case3_tp_right")
    propose_clade(
        ws_tp_r,
        rationale="Hypothetical clade palatalization k > ʃ / _ i.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=({"rule_id": "R1", "dsl": "k > ʃ / _ i", "rationale": "Palatalization."},),
    )
    ws_tp_r.commit_mutation(
        "add_raising_a",
        "Daughter A raises e > i, feeding k > ʃ / _ i.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(rule_id="A1", dsl="e > i / _", rationale="Raising in A."),
                ),
            }
        },
    )
    audit_tp_r = run_clade_consistency(ws_tp_r, node_id="Proto_AB")
    fed_r = [
        v
        for v in audit_tp_r["chronology_prefix_violations"]
        if v["violation_kind"] == "daughter_fed_clade_rule"
    ]
    assert len(fed_r) == 1
    assert fed_r[0]["clade_rule_id"] == "R1"
    assert fed_r[0]["daughter_rule_id"] == "A1"
    assert fed_r[0]["witness_count"] == 6

    # 4. True positive — Target feeding with boundary check:
    #    clade `k > ʃ / _ i`, daughter A has `q > k / # _`,
    #    witnesses have word-initial `# q i` in B vs `# ʃ i` in A!
    tp_tgt_forms = {
        f"T{i:02d}": {
            "A": ("ʃ", "i", ("l", "m", "n", "r")[i % 4], "a"),
            "B": ("q", "i", ("l", "m", "n", "r")[i % 4], "a"),
            "C": ("q", "i", ("l", "m", "n", "r")[i % 4], "a"),
        }
        for i in range(1, 6)
    }
    ws_tp_t = _make_ws(tp_tgt_forms, dataset_id="case3_tp_target")
    propose_clade(
        ws_tp_t,
        rationale="Hypothetical clade palatalization.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=({"rule_id": "R1", "dsl": "k > ʃ / _ i", "rationale": "Palatalization."},),
    )
    ws_tp_t.commit_mutation(
        "add_uvular_fronting_initial",
        "Daughter A fronts initial q > k / # _.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(rule_id="A1", dsl="q > k / # _", rationale="Initial fronting."),
                ),
            }
        },
    )
    audit_tp_t = run_clade_consistency(ws_tp_t, node_id="Proto_AB")
    fed_t = [
        v
        for v in audit_tp_t["chronology_prefix_violations"]
        if v["violation_kind"] == "daughter_fed_clade_rule"
    ]
    assert len(fed_t) == 1
    assert fed_t[0]["witness_count"] == 5

    # Boundary incompatibility rejects medial `p q i` vs `p ʃ i` when pq requires `# _`!
    medial_forms = {
        f"M{i:02d}": {
            "A": ("p", "a", "ʃ", "i"),
            "B": ("p", "a", "q", "i"),
            "C": ("p", "a", "q", "i"),
        }
        for i in range(1, 6)
    }
    ws_med = _make_ws(medial_forms, dataset_id="case3_boundary_reject")
    propose_clade(
        ws_med,
        rationale="Hypothetical clade palatalization.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=({"rule_id": "R1", "dsl": "k > ʃ / _ i", "rationale": "Palatalization."},),
    )
    ws_med.commit_mutation(
        "add_uvular_fronting_initial_med",
        "Daughter A fronts initial q > k / # _ only.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(rule_id="A1", dsl="q > k / # _", rationale="Initial fronting."),
                ),
            }
        },
    )
    audit_med = run_clade_consistency(ws_med, node_id="Proto_AB")
    assert audit_med["chronology_prefix_violations"] == []

    # 5. True positive — Left-env 1-hop feeding:
    #    clade `k > ʃ / i _`, daughter A has `e > i / _` and shifts `*e k > i k > i ʃ`
    #    while sister B retains unshifted `e k`!
    tp_left_forms = {
        f"L{i:02d}": {
            "A": ("p", "i", "ʃ", ("a", "o", "u", "a")[i % 4]),
            "B": ("p", "e", "k", ("a", "o", "u", "a")[i % 4]),
            "C": ("p", "e", "k", ("a", "o", "u", "a")[i % 4]),
        }
        for i in range(1, 6)
    }
    ws_tp_l = _make_ws(tp_left_forms, dataset_id="case3_tp_left")
    propose_clade(
        ws_tp_l,
        rationale="Hypothetical progressive palatalization k > ʃ / i _.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=({"rule_id": "R1", "dsl": "k > ʃ / i _", "rationale": "Prog palatalization."},),
    )
    ws_tp_l.commit_mutation(
        "add_left_raising_a",
        "Daughter A raises e > i, feeding k > ʃ / i _.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(rule_id="A1", dsl="e > i / _", rationale="Raising in A."),
                ),
            }
        },
    )
    audit_tp_l = run_clade_consistency(ws_tp_l, node_id="Proto_AB")
    fed_l = [
        v
        for v in audit_tp_l["chronology_prefix_violations"]
        if v["violation_kind"] == "daughter_fed_clade_rule"
    ]
    assert len(fed_l) == 1
    assert fed_l[0]["witness_count"] == 5


def test_case1_partial_identity_set_map_guard() -> None:
    """Simultaneous `{p, t} > {f, t}` does NOT eliminate `t`, but DOES eliminate `p`."""
    forms = {
        f"I{i:02d}": {
            "A": ("f", "a", "d", "a"),
            "B": ("f", "a", "t", "a"),
            "C": ("p", "a", "t", "a"),
        }
        for i in range(1, 6)
    }
    ws = _make_ws(forms, dataset_id="case1_identity_pair")
    propose_clade(
        ws,
        rationale="Partial identity set_map.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=({"rule_id": "C1", "dsl": "{p, t} > {f, t} / _", "rationale": "Keep t."},),
    )
    ws.commit_mutation(
        "add_t_and_p_rules",
        "Add daughter rules targeting preserved t and eliminated p.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(rule_id="A_T", dsl="t > d / V _ V", rationale="Targets preserved t."),
                    OrderedSoundRule(rule_id="A_P", dsl="p > b / V _ V", rationale="Targets eliminated p."),
                ),
            }
        },
    )
    viols = run_clade_consistency(ws, node_id="Proto_AB")["chronology_prefix_violations"]
    case1_ids = {
        v["daughter_rule_id"]
        for v in viols
        if v["violation_kind"] == "daughter_target_bled_by_clade_rule"
    }
    assert "A_T" not in case1_ids
    assert "A_P" in case1_ids


def test_case2_positional_1hop_both_sides_and_2hop_skip() -> None:
    """Case 2 checks exact side (no cross-OR), verifies both sides on `V _ V`, and skips >1-hop."""
    # 2-hop clade rule `i > y / _ $CONSONANT $BACK_VOWEL` with daughter `u > a / _` -> skipped (2-hop)
    forms_2hop = {
        f"H{i:02d}": {
            "A": ("p", "i", "r", "a"),
            "B": ("p", "y", "r", "u"),
            "C": ("p", "i", "r", "u"),
        }
        for i in range(1, 6)
    }
    ws_2hop = _make_ws(forms_2hop, dataset_id="case2_2hop_skip")
    propose_clade(
        ws_2hop,
        rationale="2-hop umlaut rule.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=(
            {
                "rule_id": "R1",
                "dsl": "i > y / _ $CONSONANT $BACK_VOWEL",
                "rationale": "2-hop umlaut.",
            },
        ),
    )
    ws_2hop.commit_mutation(
        "add_u_to_a",
        "Daughter lowers u > a.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(rule_id="A1", dsl="u > a / _", rationale="Lowering."),
                ),
            }
        },
    )
    assert run_clade_consistency(ws_2hop, node_id="Proto_AB")["chronology_prefix_violations"] == []

    # 1-hop two-sided `b > β / V _ V` with daughter final apocope `a > Ø / _ #`:
    # sister B has `p a β a` (satisfies BOTH sides of V _ V) while child A has `p a b` (lost right V) -> detected!
    forms_vv = {
        f"V{i:02d}": {
            "A": (("p", "t", "k", "m")[i % 4], "a", "b"),
            "B": (("p", "t", "k", "m")[i % 4], "a", "β", "a"),
            "C": (("p", "t", "k", "m")[i % 4], "a", "b", "a"),
        }
        for i in range(1, 7)
    }
    ws_vv = _make_ws(forms_vv, dataset_id="case2_vv_bleed")
    propose_clade(
        ws_vv,
        rationale="Intervocalic lenition.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=({"rule_id": "R1", "dsl": "b > β / V _ V", "rationale": "Lenition."},),
    )
    ws_vv.commit_mutation(
        "add_apocope_a",
        "Daughter A apocopates final a > Ø / _ #.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(rule_id="A1", dsl="a > Ø / _ #", rationale="Apocope."),
                ),
            }
        },
    )
    audit_vv = run_clade_consistency(ws_vv, node_id="Proto_AB")
    bled_vv = [
        v
        for v in audit_vv["chronology_prefix_violations"]
        if v["violation_kind"] == "daughter_bled_clade_rule"
    ]
    assert len(bled_vv) == 1
    assert bled_vv[0]["witness_count"] == 6

    # No cross-OR false positive: clade `k > ʃ / _ i` (right-side trigger ONLY) with daughter `i > e / _`;
    # if `i`/`e` appears ONLY on the left (`i ʃ a` vs `e k a`), NOT on the right, Case 2 must NOT fire!
    forms_wrong_side = {
        f"X{i:02d}": {
            "A": ("p", "e", "k", "a"),
            "B": ("p", "i", "ʃ", "a"),
            "C": ("p", "i", "k", "a"),
        }
        for i in range(1, 6)
    }
    ws_ws = _make_ws(forms_wrong_side, dataset_id="case2_no_cross_or")
    propose_clade(
        ws_ws,
        rationale="Right-conditioned palatalization k > ʃ / _ i.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=({"rule_id": "R1", "dsl": "k > ʃ / _ i", "rationale": "Right-env only."},),
    )
    ws_ws.commit_mutation(
        "add_i_to_e",
        "Daughter lowers i > e.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_AB->A": (
                    OrderedSoundRule(rule_id="A1", dsl="i > e / _", rationale="Lowering."),
                ),
            }
        },
    )
    assert run_clade_consistency(ws_ws, node_id="Proto_AB")["chronology_prefix_violations"] == []


# =============================================================================
# 3. ForwardRuleEngine: tier="vowel" vs. VOWEL_HARMONY
# =============================================================================


def test_vowel_tier_demotion_vs_genuine_vowel_harmony() -> None:
    engine = ForwardRuleEngine()

    # 1. Consonant in context (`i > y / _ r uː`) with tier="vowel" & op="substitute" -> demoted to SEGMENTAL!
    r_ru = parse_forward_rule(
        "i > y / _ r uː",
        operation="substitute",
        tier="vowel",
        rule_id="R_RU",
    )
    assert r_ru.operation == ForwardRuleOperation.SUBSTITUTE
    assert r_ru.tier == ProsodicTier.SEGMENTAL
    assert engine.apply_rule(r_ru, ("p", "i", "r", "uː")).output_segments == ("p", "y", "r", "uː")
    step_no_r = engine.apply_rule(r_ru, ("p", "i", "t", "uː"))
    assert step_no_r.applied is False
    assert step_no_r.output_segments == ("p", "i", "t", "uː")

    # 2. Multi-token context (`i > y / _ $CONSONANT $BACK_VOWEL`) with tier="vowel" -> demoted to SEGMENTAL!
    r_cbv = parse_forward_rule(
        "i > y / _ $CONSONANT $BACK_VOWEL",
        operation="substitute",
        tier="vowel",
        rule_id="R_CBV",
    )
    assert r_cbv.operation == ForwardRuleOperation.SUBSTITUTE
    assert r_cbv.tier == ProsodicTier.SEGMENTAL
    assert engine.apply_rule(r_cbv, ("p", "i", "t", "u")).output_segments == ("p", "y", "t", "u")
    # Two consonants between i and u must NOT match segmental `_ $CONSONANT $BACK_VOWEL`
    assert engine.apply_rule(r_cbv, ("p", "i", "t", "r", "u")).applied is False

    # 3. Deletion with word boundary (`a > Ø / _ #`) and tier="vowel" -> DELETE + SEGMENTAL!
    r_del = parse_forward_rule(
        "a > Ø / _ #",
        operation="substitute",
        tier="vowel",
        rule_id="R_DEL",
    )
    assert r_del.operation == ForwardRuleOperation.DELETE
    assert r_del.tier == ProsodicTier.SEGMENTAL
    assert engine.apply_rule(r_del, ("p", "a", "t", "a")).output_segments == ("p", "a", "t")

    # 4. Unconditional vowel shift with tier="vowel" -> SUBSTITUTE + SEGMENTAL (works on monosyllables!)
    r_uncond = parse_forward_rule(
        "a > o / _",
        operation="substitute",
        tier="vowel",
        rule_id="R_UNCOND",
    )
    assert r_uncond.operation == ForwardRuleOperation.SUBSTITUTE
    assert r_uncond.tier == ProsodicTier.SEGMENTAL
    assert engine.apply_rule(r_uncond, ("p", "a", "t")).output_segments == ("p", "o", "t")

    # 5. Genuine pure vowel-projection rule (`e > ø / _ $ROUND_VOWEL`) with tier="vowel"
    #    STAYS VOWEL_HARMONY + VOWEL and skips intervening consonants!
    r_vh = parse_forward_rule(
        "e > ø / _ $ROUND_VOWEL",
        operation="substitute",
        tier="vowel",
        rule_id="R_VH",
    )
    assert r_vh.operation == ForwardRuleOperation.VOWEL_HARMONY
    assert r_vh.tier == ProsodicTier.VOWEL
    step_vh = engine.apply_rule(r_vh, ("p", "e", "t", "r", "u"))
    assert step_vh.applied is True
    assert step_vh.output_segments == ("p", "ø", "t", "r", "u")

    # 6. Explicit VOWEL_HARMONY with consonant context NEVER raises ValueError on parse,
    #    and runtime guard falls back cleanly to segmental application (both atonal & Chao-toned)!
    r_explicit_cons = parse_forward_rule(
        "VOWEL_HARMONY: i > y / _ r uː",
        rule_id="R_EXP_VH_CONS",
    )
    assert r_explicit_cons.operation == ForwardRuleOperation.VOWEL_HARMONY
    assert engine.apply_rule(r_explicit_cons, ("p", "i", "r", "uː")).output_segments == (
        "p", "y", "r", "uː"
    )
    assert engine.apply_rule(r_explicit_cons, ("p", "i", "t", "uː")).applied is False
    # Chao-toned autosegmental path also respects the runtime guard!
    toned_step = engine.apply_rule(r_explicit_cons, ("p", "i", "⁵⁵", "r", "uː", "²¹"))
    assert toned_step.applied is True
    assert toned_step.output_segments == ("p", "y", "⁵⁵", "r", "uː", "²¹")
    assert engine.apply_rule(r_explicit_cons, ("p", "i", "⁵⁵", "t", "uː", "²¹")).applied is False

    # 7. Additional vowel-tier edge cases: inline [tier=vowel], consonant feature predicate,
    #    pure vowel feature predicate, and explicit operation="vowel_harmony" with $CONSONANT.
    r_inline = parse_forward_rule("i > y / _ r uː [tier=vowel]", rule_id="R_INLINE")
    assert r_inline.operation == ForwardRuleOperation.SUBSTITUTE
    assert r_inline.tier == ProsodicTier.SEGMENTAL

    r_cons_feat = parse_forward_rule(
        "i > y / _ [+consonantal]", operation="substitute", tier="vowel", rule_id="R_CF"
    )
    assert r_cons_feat.operation == ForwardRuleOperation.SUBSTITUTE
    assert r_cons_feat.tier == ProsodicTier.SEGMENTAL

    r_vow_feat = parse_forward_rule(
        "e > ø / _ [+syllabic, +round]", operation="substitute", tier="vowel", rule_id="R_VF"
    )
    assert r_vow_feat.operation == ForwardRuleOperation.VOWEL_HARMONY
    assert r_vow_feat.tier == ProsodicTier.VOWEL
    assert engine.apply_rule(r_vow_feat, ("p", "e", "t", "u")).output_segments == (
        "p", "ø", "t", "u"
    )

    r_exp_op_cons = parse_forward_rule(
        "i > y / _ $CONSONANT $BACK_VOWEL",
        operation="vowel_harmony",
        tier="vowel",
        rule_id="R_EXP_OP_CONS",
    )
    assert r_exp_op_cons.operation == ForwardRuleOperation.VOWEL_HARMONY
    assert engine.apply_rule(r_exp_op_cons, ("p", "i", "t", "u")).output_segments == (
        "p", "y", "t", "u"
    )
    assert engine.apply_rule(r_exp_op_cons, ("p", "i", "t", "r", "u")).applied is False

    # 8. propose_clade demotes accidental tier="vowel" on segmental rules cleanly too
    forms = {
        f"U{i:02d}": {
            "A": ("p", "y", "r", "uː"),
            "B": ("p", "y", "r", "uː"),
            "C": ("p", "i", "r", "uː"),
        }
        for i in range(1, 5)
    }
    ws = _make_ws(forms, dataset_id="propose_clade_vowel_tier_demote")
    propose_clade(
        ws,
        rationale="Test tier demotion inside propose_clade.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=(
            {
                "rule_id": "R1",
                "dsl": "i > y / _ r uː",
                "tier": "vowel",
                "rationale": "Rounding before r uː.",
            },
        ),
    )
    stored = ws.current_snapshot.branch_rules["Root->Proto_AB"][0]
    assert stored.operation == "substitute"
    assert stored.tier == "segmental"


# =============================================================================
# 4. Stress Stripping Hygiene in topology.py (Item 5a)
# =============================================================================


def test_topology_stress_stripping_hygiene_and_ambiguous_slots() -> None:
    # Low-level vowel / front-vowel / directional cost helpers strip stress marks
    assert _is_vowel("ˈa") is True
    assert _is_vowel("ˌiː") is True
    assert _is_vowel("ˈ") is False
    assert _is_front_vowel("ˈi") is True
    assert _is_front_vowel("ˌeː") is True
    assert _is_front_vowel("ˈa") is False
    assert _directional_change_cost("ˈa", "a") == (0.0, "retention")
    assert _directional_change_cost("ˈp", "f") == (1.0, "lenition_spirantization")

    # Clade consistency on forms where L04 has attached "ˈa" and standalone ("ˈ", "a")
    # must produce ZERO fake ˈa != a cross-branch conflicts and preserve remapped ambiguous_slots!
    forms: dict[str, dict[str, tuple[str, ...]]] = {}
    amb_by_fid: dict[str, dict[int, tuple[str, ...]]] = {}
    for i in range(1, 9):
        cid = f"C{i:02d}"
        coda = ("l", "m", "n", "r")[i % 4]
        if i % 2 == 0:
            # Attached primary stress on vowel in L04 and L02 (crossing the (L01, L02) vs (L03, L04) split!)
            l04_segs = ("p", "ˈa", coda, "a")
            l02_segs = ("f", "ˈa", coda, "a")
            amb_by_fid[f"L04:{cid}:1"] = {1: ("ˈa", "ˈo")}
        else:
            # Standalone bare stress token before boundary ("ˈ", "-", "a") stays bare after
            # InputForm validation, shifting raw index of "a" to 3!
            l04_segs = ("p", "ˈ", "-", "a", coda, "a")
            l02_segs = ("f", "ˌ", "-", "a", coda, "a")
            amb_by_fid[f"L04:{cid}:1"] = {3: ("ˈa", "o")}
        forms[cid] = {
            "L01": ("f", "a", coda, "a"),
            "L02": l02_segs,
            "L03": ("p", "a", coda, "a"),
            "L04": l04_segs,
        }

    # Include a paradigm with stressed segments to verify _extract_paradigm_ir_signals strips stress
    paradigm = LexemeParadigm(
        variety_id="L04",
        concept_id="C01",
        cells=(
            ParadigmCellForm(
                cell_form_id="L04:C01:nom",
                cell_id="NOM.SG",
                segments=("p", "ˈ", "-", "a", "t"),
                is_citation=True,
            ),
            ParadigmCellForm(
                cell_form_id="L04:C01:gen",
                cell_id="GEN.SG",
                segments=("p", "ˈa", "d", "a"),
                is_citation=False,
            ),
        ),
    )
    ws = _make_ws(
        forms,
        dataset_id="stress_hygiene_test",
        ambiguous_by_form_id=amb_by_fid,
        llm_taxa={"L04"},
        paradigms=(paradigm,),
    )

    active = _resolve_active_forms(ws)
    l04_c01 = next(f for f in active if f.form_id == "L04:C01:1")
    l04_c02 = next(f for f in active if f.form_id == "L04:C02:1")
    # Bare stress token dropped & stress marks stripped; ambiguous_slots remapped to index 1!
    assert l04_c01.segments == ("p", "a", "m", "a")
    assert l04_c01.ambiguous_slots == {1: ("a", "o")}
    assert l04_c02.segments == ("p", "a", "n", "a")
    assert l04_c02.ambiguous_slots == {1: ("a", "o")}

    # Paradigm IR detects final devoicing (*d > t / _ #) cleanly despite bare "ˈ" vs attached "ˈa"!
    ir_signals = _extract_paradigm_ir_signals(ws)
    assert any(
        sig["variety_id"] == "L04"
        and sig["citation_final"] == "t"
        and sig["inflected_stem_final"] == "d"
        for sig in ir_signals
    )

    # Grouping true clade (L01, L02) produces 0 cross-branch conflicts (no fake ˈa != a!)
    propose_clade(
        ws,
        rationale="Group L01 and L02 via *p > f.",
        parent_id="Root",
        children=("L01", "L02"),
        proposed_node_id="Proto_12",
    )
    audit = run_clade_consistency(ws, node_id="Proto_12")
    assert audit["conflicting_witness_total"] == 0
    assert audit["cross_branch_conflicts"] == []
    assert audit["consistent_witness_total"] >= 8


# =============================================================================
# 5. dissolve_clade Borrowing after_rule / before_rule Remapping (Item 9a)
# =============================================================================


def test_dissolve_clade_remaps_or_clears_invalidated_borrowing_rule_refs() -> None:
    forms = {
        f"C{i:02d}": {
            "A": ("f", "a", "l", "a"),
            "B": ("f", "a", "l", "a"),
            "C": ("p", "a", "l", "a"),
            "D": ("p", "a", "l", "a"),
        }
        for i in range(1, 5)
    }

    # Scenario A: keep_daughter_rules=False deletes clade rule W1.
    # - Loan 1 (on A, donor=C) has after_rule="W1" (same DSL as C's rule C1 -> remapped to "C1"!)
    #   and before_rule="A1" (survives on Root->A -> stays "A1"!).
    # - Loan 2 (on B, donor=D) has after_rule="W2" (no matching DSL survives -> cleared to None!)
    #   and before_rule="W2" (deleted -> cleared to None!).
    ws_a = _make_ws(forms, dataset_id="dissolve_remap_a")
    propose_clade(
        ws_a,
        rationale="Propose Proto_AB.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=(
            {"rule_id": "W1", "dsl": "p > f / _", "rationale": "Labial shift."},
            {"rule_id": "W2", "dsl": "t > θ / _", "rationale": "Dental shift."},
        ),
    )

    def _seed_a(snap, alloc):
        rules = dict(snap.branch_rules)
        rules["Proto_AB->A"] = (
            OrderedSoundRule(rule_id="A1", dsl="a > o / _", rationale="Raising in A."),
        )
        rules["Root->C"] = (
            OrderedSoundRule(rule_id="C1", dsl="p   >   f   /   _", rationale="Independent labial shift in C."),
        )
        b1 = BorrowingAnnotation(
            borrowing_id=alloc.next_borrowing_id(),
            form_id="A:C01:1",
            taxon_id="A",
            concept_id="C01",
            status="borrowed",
            donor="C",
            after_rule="W1",
            before_rule="A1",
            rationale="Loan after W1 before A1.",
        )
        b2 = BorrowingAnnotation(
            borrowing_id=alloc.next_borrowing_id(),
            form_id="B:C02:1",
            taxon_id="B",
            concept_id="C02",
            status="borrowed",
            donor="D",
            after_rule="W2",
            before_rule="W2",
            rationale="Loan referencing deleted clade rule W2.",
        )
        return {"branch_rules": rules, "borrowings": {"A:C01:1": b1, "B:C02:1": b2}}

    ws_a.commit_mutation("seed_a", "Seed branch rules and borrowings.", _seed_a)
    dissolve_clade(
        ws_a,
        rationale="Dissolve Proto_AB without keeping clade rules.",
        node_id="Proto_AB",
        conflict_evidence_summary="Testing borrowing rule-ref remap/clear.",
        keep_daughter_rules=False,
    )
    snap_a = ws_a.current_snapshot
    assert snap_a.borrowings["A:C01:1"].after_rule == "C1"
    assert snap_a.borrowings["A:C01:1"].before_rule == "A1"
    assert snap_a.borrowings["B:C02:1"].after_rule is None
    assert snap_a.borrowings["B:C02:1"].before_rule is None

    # Scenario B: keep_daughter_rules=True where daughter rule collides with clade rule_id="r1",
    # so _merge_rule_tuples_dedup_ids remints daughter's rule to a fresh ID, and an edge-qualified
    # borrowing ref `Proto_AB->A:r1` remaps cleanly to `Root->A:<new_id>`!
    ws_b = _make_ws(forms, dataset_id="dissolve_remap_b")
    propose_clade(
        ws_b,
        rationale="Propose Proto_AB with r1.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_AB",
        defining_rules=({"rule_id": "r1", "dsl": "p > f / _", "rationale": "Clade r1."},),
    )

    def _seed_b(snap, alloc):
        rules = dict(snap.branch_rules)
        rules["Proto_AB->A"] = (
            OrderedSoundRule(rule_id="r1", dsl="a > o / _", rationale="Colliding daughter r1."),
        )
        b_edge = BorrowingAnnotation(
            borrowing_id=alloc.next_borrowing_id(),
            form_id="A:C01:1",
            taxon_id="A",
            concept_id="C01",
            status="borrowed",
            donor="C",
            after_rule="Root->Proto_AB:r1",
            before_rule="Proto_AB->A:r1",
            rationale="Edge-qualified refs across colliding r1.",
        )
        return {"branch_rules": rules, "borrowings": {"A:C01:1": b_edge}}

    ws_b.commit_mutation("seed_b", "Seed colliding r1 and edge-qualified borrowing.", _seed_b)
    dissolve_clade(
        ws_b,
        rationale="Dissolve Proto_AB keeping clade rules on daughters.",
        node_id="Proto_AB",
        conflict_evidence_summary="Testing dedup remint borrowing remap.",
        keep_daughter_rules=True,
    )
    snap_b = ws_b.current_snapshot
    root_a_rules = snap_b.branch_rules["Root->A"]
    assert len(root_a_rules) == 2
    assert root_a_rules[0].rule_id == "r1"
    assert root_a_rules[0].dsl == "p > f / _"
    reminted_id = root_a_rules[1].rule_id
    assert reminted_id != "r1"
    assert root_a_rules[1].dsl == "a > o / _"
    assert snap_b.borrowings["A:C01:1"].after_rule == "Root->A:r1"
    assert snap_b.borrowings["A:C01:1"].before_rule == f"Root->A:{reminted_id}"
