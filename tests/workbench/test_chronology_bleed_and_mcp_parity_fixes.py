"""Regression tests for R07 daughter_bled_clade_rule false positives, prefix affix labels,
inspect_cognate_candidates / verify_branch_derivation pagination, and high-density MCP compaction."""

from __future__ import annotations

import json
from typing import Any

from cognate_reconstruction.evaluation.substance_critic import evaluate_real_run_substance_v2
from cognate_reconstruction.forward.verifier import verify_branch_derivation
from cognate_reconstruction.mcp_server import (
    MAX_MCP_INLINE_RESPONSE_BYTES,
    _render_mcp_initial_user_message,
    compact_mcp_tool_response,
)
from cognate_reconstruction.schemas.wordlist_input import InputForm, TaxonSpec, WordlistInput
from cognate_reconstruction.agent.tools.topology_tools import OrderedSoundRuleSpec
from cognate_reconstruction.schemas.workspace import NodeProtoLexiconState, OrderedSoundRule
from cognate_reconstruction.workspace.cognacy import inspect_cognate_candidates
from cognate_reconstruction.workspace.lexical_repairs import apply_morpheme_pattern
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    propose_clade,
    test_clade_consistency as run_clade_consistency,
)


def _make_ws(
    forms_by_concept: dict[str, dict[str, tuple[str, ...]]],
    *,
    dataset_id: str = "chron_bleed_test",
) -> FamilyWorkspace:
    taxa = sorted({t for cm in forms_by_concept.values() for t in cm})
    padded = dict(forms_by_concept)
    filler_idx = 0
    while len(padded) < 10:
        cid = f"FILL_{filler_idx:02d}"
        filler_idx += 1
        c = ("m", "n", "l", "r", "s", "w", "j", "h")[filler_idx % 8]
        v = ("a", "e", "i", "o", "u")[filler_idx % 5]
        padded[cid] = {t: (c, v, "n", "a") for t in taxa}
    concepts = sorted(padded)
    input_forms: list[InputForm] = []
    for cid in concepts:
        for tid in taxa:
            segs = padded[cid].get(tid)
            if segs:
                input_forms.append(
                    InputForm(
                        form_id=f"F_{tid}_{cid}_01",
                        taxon_id=tid,
                        concept_id=cid,
                        segments=segs,
                    )
                )
    wl = WordlistInput(
        dataset_id=dataset_id,
        taxa=tuple(TaxonSpec(taxon_id=t) for t in taxa),
        concept_ids=tuple(concepts),
        forms=tuple(input_forms),
    )
    return FamilyWorkspace(wl)


def _make_proto_state(
    nid: str,
    pforms: dict[str, tuple[str, ...]],
    total_c: int,
    rev: int,
) -> NodeProtoLexiconState:
    return NodeProtoLexiconState(
        node_id=nid,
        committed_at_rev=rev,
        proto_forms_by_concept=dict(pforms),
        reconstructed_concept_count=len(pforms),
        total_target_concepts=total_c,
        unaccounted_column_rate=0.0,
        status="verified",
    )


def test_daughter_bled_clade_rule_skips_daughter_reversal_and_non_firing_pq() -> None:
    """Case A (daughter b>p / d>t/_# reverses clade {p,t,k}>{b,d,g}) and Case B (pq never fires)
    must NOT trigger false-positive daughter_bled_clade_rule violations, while true bleeding still blocks."""
    # Case A: Root->Proto_West voices intervocalic {p,t,k}>{b,d,g}; Proto_West->L04 has b>p and
    # word-final -as deletion ($VOWEL s > Ø / _ #). L04 surface 'p' comes from b>p after -as deletion!
    forms = {
        "C01": {
            "L04": ("o", "s", "u", "j", "n", "u", "p"),
            "L05": ("o", "s", "u", "j", "n", "u", "b", "a", "s"),
            "L08": ("o", "s", "u", "j", "n", "u", "p", "a", "s"),
        },
        "C02": {
            "L04": ("t", "a", "p"),
            "L05": ("t", "a", "b", "a", "s"),
            "L08": ("t", "a", "p", "a", "s"),
        },
        "C03": {
            "L04": ("m", "w", "e", "t"),
            "L05": ("m", "w", "e", "d", "e", "k"),
            "L08": ("m", "w", "e", "d", "k", "a"),
        },
        "C04": {
            "L04": ("n", "a", "k", "a"),
            "L05": ("n", "a", "g", "a"),
            "L08": ("n", "a", "k", "a"),
        },
    }
    ws = _make_ws(forms, dataset_id="case_ab_repro")
    propose_clade(
        ws,
        rationale="Intervocalic voicing clade Proto_West.",
        parent_id="Root",
        children=("L04", "L05"),
        proposed_node_id="Proto_West",
        defining_rules=(
            OrderedSoundRuleSpec(
                rationale="Intervocalic stop voicing.",
                rule_id="r21",
                dsl="{p, t, k} > {b, d, g} / $VOWEL _ $VOWEL",
            ),
        ),
    )
    ws.commit_mutation(
        "install_l04_rules_and_protos",
        "Install L04 reversal + -Vs deletion and commit proto-lexicons.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_West->L04": (
                    OrderedSoundRule(
                        rule_id="r70",
                        dsl="b > p",
                        rationale="Devoice b > p in L04.",
                    ),
                    OrderedSoundRule(
                        rule_id="r71",
                        dsl="d > t / _ #",
                        rationale="Word-final d > t in L04.",
                    ),
                    OrderedSoundRule(
                        rule_id="r72",
                        dsl="$VOWEL s > Ø / _ #",
                        rationale="Drop final -Vs in L04.",
                    ),
                ),
            },
            "node_proto_lexicons": {
                **s.node_proto_lexicons,
                "Root": _make_proto_state(
                    "Root",
                    {
                        "C01": ("o", "s", "u", "j", "n", "u", "p", "a", "s"),
                        "C02": ("t", "a", "p", "a", "s"),
                        "C03": ("m", "w", "e", "d", "k", "a"),
                        "C04": ("n", "a", "k", "a"),
                    },
                    len(ws.wordlist_input.concept_ids),
                    s.rev + 1,
                ),
                "Proto_West": _make_proto_state(
                    "Proto_West",
                    {
                        "C01": ("o", "s", "u", "j", "n", "u", "b", "a", "s"),
                        "C02": ("t", "a", "b", "a", "s"),
                        "C03": ("m", "w", "e", "d", "k", "a"),
                        "C04": ("n", "a", "g", "a"),
                    },
                    len(ws.wordlist_input.concept_ids),
                    s.rev + 1,
                ),
            },
        },
    )
    cons = run_clade_consistency(ws, node_id="Proto_West")
    bled = [
        v for v in cons["chronology_prefix_violations"]
        if v["violation_kind"] == "daughter_bled_clade_rule"
    ]
    assert bled == [], f"Unexpected false-positive daughter_bled_clade_rule: {bled}"

    # Verify genuine bleeding (NO reversal rule b>p on Proto_West->L04) is STILL caught!
    ws_true = _make_ws(
        {
            "C01": {"L04": ("t", "a", "p"), "L05": ("t", "a", "b", "a"), "L08": ("t", "a", "p", "a")},
            "C02": {"L04": ("m", "a", "p"), "L05": ("m", "a", "b", "a"), "L08": ("m", "a", "p", "a")},
            "C03": {"L04": ("s", "a", "n", "a"), "L05": ("s", "a", "n", "a"), "L08": ("s", "a", "n", "a")},
        },
        dataset_id="true_bleed_check",
    )
    propose_clade(
        ws_true,
        rationale="Intervocalic p>b.",
        parent_id="Root",
        children=("L04", "L05"),
        proposed_node_id="Proto_West",
        defining_rules=(
            OrderedSoundRuleSpec(rationale="p>b intervocalic.", rule_id="R1", dsl="p > b / $VOWEL _ $VOWEL"),
        ),
    )
    ws_true.commit_mutation(
        "add_true_bleeder",
        "Add final a deletion without b>p reversal.",
        lambda s, _a: {
            "branch_rules": {
                **s.branch_rules,
                "Proto_West->L04": (
                    OrderedSoundRule(rule_id="D1", dsl="a > Ø / _ #", rationale="Apocope."),
                ),
            },
            "node_proto_lexicons": {
                **s.node_proto_lexicons,
                "Root": _make_proto_state(
                    "Root",
                    {
                        "C01": ("t", "a", "p", "a"),
                        "C02": ("m", "a", "p", "a"),
                        "C03": ("s", "a", "n", "a"),
                    },
                    len(ws_true.wordlist_input.concept_ids),
                    s.rev + 1,
                ),
                "Proto_West": _make_proto_state(
                    "Proto_West",
                    {
                        "C01": ("t", "a", "b", "a"),
                        "C02": ("m", "a", "b", "a"),
                        "C03": ("s", "a", "n", "a"),
                    },
                    len(ws_true.wordlist_input.concept_ids),
                    s.rev + 1,
                ),
            },
        },
    )
    cons_true = run_clade_consistency(ws_true, node_id="Proto_West")
    assert any(
        v["violation_kind"] == "daughter_bled_clade_rule" and v["witness_count"] == 2
        for v in cons_true["chronology_prefix_violations"]
    )
    rep_true = evaluate_real_run_substance_v2(ws_true)
    assert any(
        f.check_kind == "chronology_ordering_inconsistency" and f.severity == "blocking"
        for f in rep_true.findings
    )


def test_apply_morpheme_pattern_prefix_formats_trailing_hyphen() -> None:
    """Prefix dry-run and committed summaries render 'prefix so-' instead of 'prefix -so'."""
    forms = {
        f"C{i:02d}": {
            "L1": ("s", "o", "p", "a", "t", chr(ord("a") + i)),
            "L2": ("p", "a", "t", chr(ord("a") + i)),
            "L3": ("p", "a", "t", chr(ord("a") + i)),
        }
        for i in range(4)
    }
    ws = _make_ws(forms, dataset_id="prefix_label_test")
    preview = apply_morpheme_pattern(
        ws,
        rationale="Preview L1 prefix so-.",
        language_id="L1",
        pattern_kind="prefix",
        affix_segments=("s", "o"),
        dry_run=True,
    )
    assert "prefix so-" in preview.summary
    assert "prefix -so" not in preview.summary

    committed = apply_morpheme_pattern(
        ws,
        rationale="Commit L1 prefix so-.",
        language_id="L1",
        pattern_kind="prefix",
        affix_segments=("s", "o"),
        dry_run=False,
    )
    assert "prefix so-" in committed.summary
    assert "prefix -so" not in committed.summary
    assert "prefix so-" in committed.board_delta.summary


def test_inspect_cognate_candidates_and_verify_branch_pagination() -> None:
    """category + offset on inspect_cognate_candidates and residual_offset on verify_branch_derivation."""
    forms: dict[str, dict[str, tuple[str, ...]]] = {}
    vowels = ("a", "e", "i", "o", "u")
    onsets = ("p", "t", "k", "m", "n", "s", "l", "r")
    for idx in range(12):
        cid = f"C{idx:02d}"
        c = onsets[idx % len(onsets)]
        v = vowels[idx % len(vowels)]
        forms[cid] = {
            "L1": (c, v, "k", "a"),
            "L2": (c, v, "g", "a"),
            "L3": (c, v, "k", "a"),
        }
    ws = _make_ws(forms, dataset_id="pagination_test")
    # Inspect with category filter + offset
    res_all = inspect_cognate_candidates(ws, limit=5, offset=0, category="all")
    assert res_all.category == "all"
    assert res_all.offset == 0
    res_shifts_only = inspect_cognate_candidates(ws, limit=2, offset=0, category="cross_concept_shifts")
    assert res_shifts_only.borderline_pairs == ()
    assert res_shifts_only.cluster_outliers == ()

    # Commit Root proto-lexicon where L2 differs on all 12 concepts (k vs g) -> 12 residuals
    ws.commit_mutation(
        "commit_root_for_vbd",
        "Commit Root proto forms for pagination test.",
        lambda s, _a: {
            "node_proto_lexicons": {
                **s.node_proto_lexicons,
                "Root": _make_proto_state(
                    "Root",
                    {cid: forms[cid]["L1"] for cid in sorted(forms)},
                    len(ws.wordlist_input.concept_ids),
                    s.rev + 1,
                ),
            }
        },
    )
    page1 = verify_branch_derivation(ws, "Root", "L2", max_residuals=5, residual_offset=0)
    assert len(page1.entries) == 5
    assert page1.residual_offset == 0
    assert page1.next_residual_offset == 5
    assert page1.truncated_residual_count == 7

    page2 = verify_branch_derivation(ws, "Root", "L2", max_residuals=5, residual_offset=5)
    assert len(page2.entries) == 5
    assert page2.residual_offset == 5
    assert page2.next_residual_offset == 10
    assert {e.concept_id for e in page1.entries}.isdisjoint({e.concept_id for e in page2.entries})

    page3 = verify_branch_derivation(ws, "Root", "L2", max_residuals=5, residual_offset=10)
    assert len(page3.entries) == 2
    assert page3.next_residual_offset is None
    assert page3.truncated_residual_count == 0


def test_mcp_high_density_compactors_preserve_more_items_inline() -> None:
    """High-density MCP compactors fit 40+ candidates / 20 residuals / 40 concepts / full clade audits inline."""
    # 1. inspect_cognate_candidates (>60 raw schema items -> compact strings fitting 45+ candidates!)
    big_cand: dict[str, Any] = {
        "rev": 0,
        "tau_seed": 0.62,
        "borderline_min": 0.25,
        "cross_concept_max_ned": 0.15,
        "scanned_concept_count": 100,
        "cluster_outliers": [
            {
                "concept_id": f"CONCEPT_{i:03d}",
                "cluster_id": f"cg{i}",
                "form_id": f"F_L10_CONCEPT_{i:03d}_01",
                "taxon_id": "L10",
                "segments": ["r", "ˈu", "l", "uː", "b", "k", "a"],
                "mean_cluster_pmi": 0.986,
                "recommended_action": "check_loan_stratum",
                "reason": "asymmetric donor-phoneme loan signal on uː occurring once in L10",
            }
            for i in range(1, 6)
        ],
        "borderline_pairs": [
            {
                "concept_id": f"CONCEPT_{i:03d}",
                "form_a_id": f"F_L03_CONCEPT_{i:03d}_01",
                "taxon_a": "L03",
                "segments_a": ["ˈa", "k", "a", "n", "uː"],
                "cluster_a_id": f"cg{i}a",
                "form_b_id": f"F_L05_CONCEPT_{i:03d}_01",
                "taxon_b": "L05",
                "segments_b": ["s", "o", "g", "a", "j", "u", "s"],
                "cluster_b_id": f"cg{i}b",
                "pmi_score": 0.55,
                "feature_ned": 0.36,
                "suggestion": "Inspect alignments before merging.",
            }
            for i in range(1, 61)
        ],
        "cross_concept_shift_candidates": [
            {
                "source_concept_id": f"CONCEPT_{i:03d}",
                "source_cluster_id": f"cg{i}",
                "source_node_id": "L01",
                "source_proto_or_stem": ["l", "eː", "p", "a", "t", "a", "s"],
                "target_concept_id": f"CONCEPT_{i + 40:03d}",
                "candidate_form_id": f"F_L01_CONCEPT_{i + 40:03d}_01",
                "candidate_taxon_id": "L01",
                "candidate_segments": ["l", "eː", "p", "a", "t", "a", "s"],
                "projected_segments": ["l", "eː", "p", "a", "t", "a", "s"],
                "applied_rule_ids": [],
                "feature_ned": 0.0,
                "source_member_form_ids": [f"F_L0{j}_CONCEPT_{i:03d}_01" for j in range(1, 6)],
                "explanation": "Forward projection matches target concept cleanly.",
            }
            for i in range(1, 61)
        ],
        "summary": "Scanned 100 concepts.",
    }
    comp = compact_mcp_tool_response("inspect_cognate_candidates", big_cand)
    assert len(comp.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed = json.loads(comp)
    assert len(parsed["cluster_outliers"]) == 5
    assert len(parsed["borderline_pairs"]) >= 18
    assert len(parsed["cross_concept_shift_candidates"]) >= 25

    # 2. verify_branch_derivation fits ALL 20 residuals + 10 clusters + 4 swap diags inline
    big_vbd: dict[str, Any] = {
        "rev": 50,
        "parent_id": "Root",
        "child_id": "Proto_A",
        "rule_order": [f"r{i}" for i in range(1, 7)],
        "evaluated_concept_count": 87,
        "exact_match_count": 19,
        "residual_count": 68,
        "exact_match_rate": 0.218,
        "mean_feature_ned": 0.103,
        "rule_stats": [
            {"rule_id": f"r{i}", "operation": "substitute", "dsl": "a > e", "application_count": 10, "flag": "ok"}
            for i in range(1, 7)
        ],
        "recurring_residual_clusters": [
            {
                "cluster_key": f"sub:a->e@pos{i}",
                "count": 8,
                "mismatch_pattern": f"sub:a->e@pos{i}",
                "sample_concepts": [f"CONCEPT_{j:03d}" for j in range(1, 6)],
                "explanation": "8 residuals share this mismatch pattern across multiple concepts " * 3,
            }
            for i in range(10)
        ],
        "ordering_diagnostics": [
            {
                "rule_a_id": f"r{i}",
                "rule_b_id": f"r{i + 1}",
                "current_order": [f"r{i}", f"r{i + 1}"],
                "swapped_order": [f"r{i + 1}", f"r{i}"],
                "interaction_kind": "bleeding",
                "current_exact_matches": 19,
                "swapped_exact_matches": 18,
                "exact_match_delta": -1,
                "mean_feature_ned_delta": -0.0005,
                "improved_concept_ids": [],
                "regressed_concept_ids": ["CONCEPT_014"],
                "causes_vacuous_rule_ids": [],
                "causes_net_noop_rule_ids": [],
                "example_traces": ["long trace " * 40 for _ in range(3)],
                "summary": "Swapping loses 1 match.",
            }
            for i in range(1, 5)
        ],
        "entries": [
            {
                "concept_id": f"CONCEPT_{i:03d}",
                "child_form_id": f"Proto_A:CONCEPT_{i:03d}:p1",
                "parent_segments": ["t", "ˈe", "ŋ", "a", "m", "k", "a"],
                "predicted_segments": ["t", "ˈa", "ŋ", "a", "m", "k", "a"],
                "observed_segments": ["tʲ", "e", "ŋ", "a", "m", "k", "a"],
                "exact_match": False,
                "ambiguous_slot_compatible": False,
                "feature_ned": 0.026014,
                "leveling_masked": False,
                "suspect_loan": False,
                "flags": [],
                "applied_rule_ids": ["r1", "r2"],
                "step_trace": [],
            }
            for i in range(1, 21)
        ],
        "advisories": ["hoenigswald warning"],
    }
    comp_vbd = compact_mcp_tool_response("verify_branch_derivation", big_vbd)
    assert len(comp_vbd.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed_vbd = json.loads(comp_vbd)
    assert len(parsed_vbd["entries"]) == 20
    assert len(parsed_vbd["recurring_residual_clusters"]) == 10
    assert len(parsed_vbd["ordering_diagnostics"]) == 4
    assert len(parsed_vbd["rule_stats"]) == 6

    # 3. test_proto_assembly fits ALL 40 concepts inline and avoids misleading summary hint
    big_tpa: dict[str, Any] = {
        "rev": 10,
        "node_id": "Proto_A",
        "hypothesis_id": "h1",
        "detail_mode": "summary",
        "concepts": [
            {
                "concept_id": f"CONCEPT_{i:03d}",
                "top1_segments": ["t", "ˈi", "ŋ", "a", "m", "-", "k", "a"],
                "candidate_count": 3,
                "top_candidates": [
                    ["t", "ˈi", "ŋ", "a", "m", "-", "k", "a"],
                    ["t", "i", "ŋ", "a", "m", "-", "k", "a"],
                    ["ʃ", "ˈi", "ŋ", "a", "m", "-", "k", "a"],
                ],
                "unaccounted_columns": 0,
                "changed_from_base": False,
                "source_kind": "aligned",
            }
            for i in range(1, 41)
        ],
    }
    comp_tpa = compact_mcp_tool_response("test_proto_assembly", big_tpa)
    assert len(comp_tpa.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed_tpa = json.loads(comp_tpa)
    assert len(parsed_tpa["concepts"]) == 40
    assert "Use detail='summary'" not in (parsed_tpa.get("mcp_hint") or "")
    assert "pass concept_ids" not in (parsed_tpa.get("mcp_hint") or "")


def test_mcp_wire_schema_accepts_nested_cascade_rationale_and_tpa_hint_matches_schema() -> None:
    """test_rule_cascade MCP wire schema allows optional nested rationale; test_proto_assembly hint never suggests concept_ids."""
    from cognate_reconstruction.mcp_server import SubprocessWorkspaceSessionManager

    mgr = SubprocessWorkspaceSessionManager()
    cascade_schema = mgr.get_tool_input_schema("test_rule_cascade")
    assert cascade_schema is not None
    # Top-level read-only contract preserved
    assert "rationale" not in cascade_schema["properties"]
    # Nested WorkspaceCascadeRulePreviewSpec explicitly lists optional rationale/notes for strict MCP clients
    nested_spec = cascade_schema["$defs"]["WorkspaceCascadeRulePreviewSpec"]
    assert "rationale" in nested_spec["properties"]
    assert "notes" in nested_spec["properties"]
    assert nested_spec["required"] == ["dsl"]

    # Oversized test_proto_assembly summary triggers truncation + mcp_hint without suggesting nonexistent concept_ids
    huge_tpa: dict[str, Any] = {
        "rev": 10,
        "node_id": "Proto_A",
        "hypothesis_id": "h1",
        "detail_mode": "summary",
        "concepts": [
            {
                "concept_id": f"CONCEPT_{i:03d}",
                "top1_segments": ["t", "ˈi", "ŋ", "a", "m", "-", "k", "a", "l", "o"],
                "candidate_count": 3,
                "top_candidates": [
                    ["t", "ˈi", "ŋ", "a", "m", "-", "k", "a", "l", "o"],
                    ["t", "i", "ŋ", "a", "m", "-", "k", "a", "l", "o"],
                    ["ʃ", "ˈi", "ŋ", "a", "m", "-", "k", "a", "l", "o"],
                ],
                "unaccounted_columns": 1,
                "changed_from_base": True,
                "source_kind": "aligned",
            }
            for i in range(1, 101)
        ],
    }
    comp_huge = compact_mcp_tool_response("test_proto_assembly", huge_tpa)
    assert len(comp_huge.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed_huge = json.loads(comp_huge)
    tpa_schema = mgr.get_tool_input_schema("test_proto_assembly")
    assert tpa_schema is not None
    assert "concept_ids" not in tpa_schema["properties"]
    hint = parsed_huge.get("mcp_hint") or ""
    assert "concept_ids" not in hint
    assert "delta_and_residuals" in hint
