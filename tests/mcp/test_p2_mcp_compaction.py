"""Regression tests for Phase 2 Batch B MCP compaction fixes (B3, B4, B5, B6, B13, S4) and B12 wire."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction.mcp_server import (
    _PRESERVED_FIELD_HINTS,
    _TOOL_PROTECTED_KEYS,
    MAX_MCP_INLINE_RESPONSE_BYTES,
    SubprocessWorkspaceSessionManager,
    WorkspaceSessionManager,
    _render_mcp_initial_user_message,
    compact_mcp_tool_response,
)
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassDefinition,
    PhonemeClassFileSpec,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InitialPromptPriors,
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.traversal.checkpoint import CheckpointStore


def _build_many_taxon_wordlist(
    *,
    num_taxa: int = 10,
    num_concepts: int = 100,
    dataset_id: str = "many_taxa_family",
    with_classes: bool = True,
    with_priors: bool = True,
) -> WordlistInput:
    """Build a realistic N-taxon, M-concept WordlistInput with rich [LEXICON_PROFILE] features."""
    taxa = tuple(TaxonSpec(taxon_id=f"L{i:02d}", origin="attested") for i in range(1, num_taxa + 1))
    concepts = tuple(f"CONCEPT_{c:03d}" for c in range(1, num_concepts + 1))
    stems = [
        ("p", "a", "t", "a"),
        ("k", "i", "n", "u"),
        ("m", "o", "l", "e"),
        ("s", "u", "r", "a"),
        ("t", "e", "k", "i"),
        ("b", "a", "d", "o"),
        ("g", "u", "m", "a"),
        ("n", "i", "p", "o"),
    ]
    rare_by_taxon = [
        "q", "χ", "ɬ", "ʔ", "ɲ", "ŋ", "ʈ", "ɖ", "ʐ", "ʑ",
        "ʕ", "ħ", "ɓ", "ɗ", "ɠ", "ʄ", "θ", "ð", "ɣ", "β",
        "ɸ", "ʋ", "ɾ", "ɽ", "ɺ",
    ]
    tones = ("˧", "˥", "˩")
    forms: list[InputForm] = []
    for c_idx, cid in enumerate(concepts):
        base = stems[c_idx % len(stems)]
        for t_idx, taxon in enumerate(taxa):
            tid = taxon.taxon_id
            # Give each taxon distinctive frequent prefixes/suffixes, explicit affixes, stress, tones, rare segs
            seg_list: list[str] = []
            if t_idx % 2 == 0 and c_idx % 3 == 0:
                seg_list.extend(["k", "ə", "-"])
            seg_list.append("ˈ" + base[0] if t_idx % 3 == 0 else base[0])
            seg_list.extend(base[1:])
            if t_idx % 2 == 1 and c_idx % 3 == 0:
                seg_list.extend(["-", "n", "a"])
            if c_idx == 0:
                seg_list.append(rare_by_taxon[t_idx % len(rare_by_taxon)])
            if t_idx % 4 == 0:
                seg_list.append(tones[c_idx % len(tones)])
            forms.append(
                InputForm(
                    form_id=f"F_{tid}_{cid}_01",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=tuple(seg_list),
                )
            )
            # Add occasional doublet so doublets=... populates
            if c_idx < 3 and t_idx < 5:
                forms.append(
                    InputForm(
                        form_id=f"F_{tid}_{cid}_02",
                        taxon_id=tid,
                        concept_id=cid,
                        segments=tuple([*base, "s"]),
                    )
                )

    leaf_classes = (
        PhonemeClassFileSpec(
            classes=(
                PhonemeClassDefinition(class_id="LABIAL", members=("p", "b", "m")),
                PhonemeClassDefinition(class_id="VELAR", members=("k", "g")),
            )
        )
        if with_classes
        else None
    )
    prompt_priors = (
        InitialPromptPriors(
            free_text="Watch for archaic prefix retention in L01 and tone split in L05.",
            source_label="antigravity_mcp",
        )
        if with_priors
        else None
    )
    return WordlistInput(
        dataset_id=dataset_id,
        taxa=taxa,
        concept_ids=concepts,
        forms=tuple(forms),
        leaf_phoneme_classes=leaf_classes,
        prompt_priors=prompt_priors,
    )


# ---------------------------------------------------------------------------
# B5: load_wordlist_workspace [LEXICON_PROFILE] truncation on 10–12+ taxa
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_taxa", [10, 12])
def test_b5_load_wordlist_workspace_preserves_full_lexicon_profile_on_10_to_12_taxa(
    tmp_path: Path,
    num_taxa: int,
) -> None:
    """B5: 10T and 12T wordlists compact working_board so EVERY taxon line in [LEXICON_PROFILE] survives."""
    wl = _build_many_taxon_wordlist(
        num_taxa=num_taxa,
        num_concepts=100,
        dataset_id=f"family_{num_taxa}t",
        with_classes=True,
        with_priors=True,
    )
    wl_path = tmp_path / f"family_{num_taxa}t.json"
    wl_path.write_text(wl.model_dump_json(indent=2) + "\n", encoding="utf-8")

    mgr = WorkspaceSessionManager(
        status_file=tmp_path / f"status_{num_taxa}t.json",
        default_runs_dir=tmp_path / f"runs_{num_taxa}t",
        workspace_root=tmp_path,
    )
    res = mgr.call_tool(
        "load_wordlist_workspace",
        {"input_path": str(wl_path), "runs_dir": str(tmp_path / f"runs_{num_taxa}t")},
    )
    assert not res.is_error
    assert len(res.content) == 2

    meta_text = res.content[0].text
    initial_msg = res.content[1].text
    total_bytes = len(meta_text.encode("utf-8")) + len(initial_msg.encode("utf-8"))
    assert total_bytes <= MAX_MCP_INLINE_RESPONSE_BYTES

    meta = json.loads(meta_text)
    assert "note" in meta["working_board"]  # working_board was compacted to make room!

    # Every single taxon L01..L{num_taxa} MUST appear with a complete forms= profile line
    assert "[LEXICON_PROFILE]" in initial_msg
    for i in range(1, num_taxa + 1):
        tid = f"L{i:02d}"
        assert re.search(rf"^{tid}: forms=", initial_msg, flags=re.M), (
            f"Missing {tid} in [LEXICON_PROFILE]:\n{initial_msg}"
        )

    # Mandatory structural sections must NEVER be dropped
    assert "[LEAF_PHONEME_CLASSES]" in initial_msg
    assert "$LABIAL:" in initial_msg
    assert "[FORMS_GRID]" in initial_msg
    assert "[INITIAL_LINGUIST_PRIORS" in initial_msg
    assert "archaic prefix retention" in initial_msg
    assert "... [truncated for inline MCP budget" not in initial_msg


def test_b5_render_initial_message_section_aware_degradation_preserves_mandatory_sections(
    tmp_path: Path,
) -> None:
    """B5 defense-in-depth: 25-taxon tight budgets degrade cleanly by section, never byte-slicing."""
    from cognate_reconstruction.workspace.state import FamilyWorkspace

    wl = _build_many_taxon_wordlist(
        num_taxa=25,
        num_concepts=100,
        dataset_id="family_25t",
        with_classes=True,
        with_priors=True,
    )
    ws = FamilyWorkspace(wl)

    # Intermediate budget (~4200B): collapsing Concepts + compacting profile keeps ALL 25 taxa
    mid_msg = _render_mcp_initial_user_message(ws, max_bytes=4_200)
    assert len(mid_msg.encode("utf-8")) <= 4_200
    assert "[LEAF_PHONEME_CLASSES]" in mid_msg
    assert "[LEXICON_PROFILE]" in mid_msg
    assert "[FORMS_GRID]" in mid_msg
    assert "[FORMS_GRID_OVERFLOW:" in mid_msg
    assert "[INITIAL_LINGUIST_PRIORS" in mid_msg
    assert "... [truncated for inline MCP budget" not in mid_msg
    for i in range(1, 26):
        assert re.search(rf"^L{i:02d}: forms=", mid_msg, flags=re.M)

    # Very tight budget (1400B): line-aligned taxon cut with [LEXICON_PROFILE: k/25 taxa],
    # STILL preserving [LEAF_PHONEME_CLASSES], [FORMS_GRID] + overflow, and [INITIAL_LINGUIST_PRIORS]!
    tight_msg = _render_mcp_initial_user_message(ws, max_bytes=1_400)
    assert len(tight_msg.encode("utf-8")) <= 1_400
    assert "[LEAF_PHONEME_CLASSES]" in tight_msg
    assert "[LEXICON_PROFILE]" in tight_msg
    assert re.search(r"\[LEXICON_PROFILE: \d+/25 taxa\]", tight_msg)
    assert "[FORMS_GRID]" in tight_msg
    assert "[FORMS_GRID_OVERFLOW:" in tight_msg
    assert "[INITIAL_LINGUIST_PRIORS" in tight_msg
    assert "archaic prefix retention" in tight_msg
    # Every emitted Lxx line inside [LEXICON_PROFILE] is complete (no mid-line byte cut)
    for line in tight_msg.splitlines():
        if re.match(r"^L\d\d:", line):
            assert "forms=10" in line


# ---------------------------------------------------------------------------
# B6: read_lexicon_slice row-aligned compactor
# ---------------------------------------------------------------------------


def test_b6_read_lexicon_slice_row_aligned_pagination_end_to_end(tmp_path: Path) -> None:
    """B6: paginating read_lexicon_slice on 12 taxa returns complete rows with zero skips/dups."""
    wl = _build_many_taxon_wordlist(
        num_taxa=12,
        num_concepts=60,
        dataset_id="slice_12t",
        with_classes=False,
        with_priors=False,
    )
    wl_path = tmp_path / "slice_12t.json"
    wl_path.write_text(wl.model_dump_json(indent=2) + "\n", encoding="utf-8")

    mgr = WorkspaceSessionManager(
        status_file=tmp_path / "status_slice.json",
        default_runs_dir=tmp_path / "runs_slice",
        workspace_root=tmp_path,
    )
    load_res = mgr.call_tool(
        "load_wordlist_workspace",
        {"input_path": str(wl_path), "runs_dir": str(tmp_path / "runs_slice")},
    )
    assert not load_res.is_error

    seen_concepts: list[str] = []
    offset: int | None = 0
    pages = 0
    truncated_pages = 0
    while offset is not None:
        pages += 1
        assert pages <= 20, "Pagination loop did not terminate"
        res = mgr.call_tool("read_lexicon_slice", {"limit": 35, "offset": offset})
        assert not res.is_error
        raw_text = res.content[0].text
        assert len(raw_text.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
        parsed = json.loads(raw_text)

        grid = parsed["rendered_grid"]
        assert "… [truncated]" not in grid
        rows = grid.split("\n")
        assert len(rows) == parsed["returned_concept_count"]
        assert parsed["total_matching_concepts"] == 60
        for row in rows:
            # Every row must be complete from concept_id through L12
            assert ": L01 = " in row and "| L12 = " in row
            cid = row.split(":", 1)[0]
            seen_concepts.append(cid)

        if "mcp_truncated" in parsed:
            truncated_pages += 1
            assert "rendered_grid_rows" in parsed["mcp_truncated"]
            assert "rendered_grid" not in parsed["mcp_truncated"]

        expected_next = offset + len(rows) if offset + len(rows) < 60 else None
        assert parsed["next_offset"] == expected_next
        offset = parsed["next_offset"]

    assert truncated_pages >= 1
    assert seen_concepts == [f"CONCEPT_{c:03d}" for c in range(1, 61)]


def test_b6_read_lexicon_slice_last_page_offset_and_single_row_fallback() -> None:
    """B6: last-page next_offset=None recovers true offset, and 1-row overflow advances by 1."""
    # 1. Last page (offset=70, total=100, 30 rows, next_offset=None) overflows -> next_offset = 70 + k
    rows = [
        f"CONCEPT_{71 + i:03d}: " + " | ".join(f"L{t:02d} = p a t a k a" for t in range(1, 13))
        for i in range(30)
    ]
    payload = {
        "rev": 5,
        "total_matching_concepts": 100,
        "returned_concept_count": 30,
        "next_offset": None,
        "rendered_grid": "\n".join(rows),
    }
    comp = compact_mcp_tool_response("read_lexicon_slice", payload, max_bytes=3_000)
    assert len(comp.encode("utf-8")) <= 3_000
    parsed = json.loads(comp)
    k = parsed["returned_concept_count"]
    assert 1 <= k < 30
    assert len(parsed["rendered_grid"].split("\n")) == k
    assert parsed["next_offset"] == 70 + k
    assert parsed["mcp_truncated"]["rendered_grid_rows"] == {"shown": k, "total": 30}

    # 2. Single giant row overflows max_bytes -> char-trimmed with marker and advances by 1 (no loop!)
    giant_row = "CONCEPT_001: " + " | ".join(f"L{t:02d} = p a t a k a m a n a" for t in range(1, 45))
    giant_payload = {
        "rev": 5,
        "total_matching_concepts": 10,
        "returned_concept_count": 2,
        "next_offset": 4,  # offset = 4 - 2 = 2
        "rendered_grid": giant_row + "\n" + giant_row.replace("CONCEPT_001", "CONCEPT_002"),
    }
    comp_one = compact_mcp_tool_response("read_lexicon_slice", giant_payload, max_bytes=600)
    assert len(comp_one.encode("utf-8")) <= 600
    parsed_one = json.loads(comp_one)
    assert parsed_one["returned_concept_count"] == 1
    assert parsed_one["next_offset"] == 3  # offset 2 + 1 = 3
    assert parsed_one["rendered_grid"].endswith("… [row truncated]")
    assert parsed_one["mcp_truncated"]["rendered_grid_rows"]["row_char_trimmed"] is True


# ---------------------------------------------------------------------------
# B13 + B3/B4/S4: survey_node_dossier
# ---------------------------------------------------------------------------


def _make_large_survey_dossier_payload(*, num_children: int = 12) -> dict[str, Any]:
    children = [f"L{i:02d}" for i in range(1, num_children + 1)]
    unanimous = [
        {
            "pattern_id": f"P{i}",
            "reflexes": [None if i % 3 == 0 and c == 0 else ("n" if i % 2 == 0 else "t") for c in range(num_children)],
            "support": 12 - (i % 7),
            "sample_concepts": [f"CONCEPT_{i:03d}", f"CONCEPT_{i + 1:03d}"],
            "outgroup_hint": None,
        }
        for i in range(1, 26)
    ]
    disagreeing = [
        {
            "pattern_id": f"P{25 + i}",
            "reflexes": [None if c < 2 else ("i" if c % 2 == 0 else "e") for c in range(num_children)],
            "support": 9 - (i % 5),
            "sample_concepts": [f"CONCEPT_{i:03d}", f"CONCEPT_{i + 10:03d}", f"CONCEPT_{i + 20:03d}"],
            "outgroup_hint": f"outgroups attest 'i' (3/4 branches) for pattern P{25 + i}",
        }
        for i in range(1, 41)
    ]
    conservatism = [
        {
            "taxon_id": tid,
            "form_count": 100,
            "unique_segment_count": 28 + (idx % 5),
            "phoneme_entropy_bits": 4.123456 + idx * 0.01,
            "coda_segment_count": 8,
            "coda_entropy_bits": 2.345678,
            "mean_word_length": 5.4321,
            "mean_vowel_count": 2.21,
            "mean_consonant_count": 3.22,
            "correspondence_collapse_ratio": 0.123456 + idx * 0.01,
            "final_apocope_exposure_rate": 0.045678,
            "final_coda_loss_rate": 0.078912,
            "erosion_flags": ["coda_erosion"] if idx % 3 == 0 else [],
            "conservatism_score": 0.512345 + (0.45 if idx == num_children - 2 else 0.0),
            "recommended_witness": idx == num_children - 2,  # near end of list (L11)
        }
        for idx, tid in enumerate(children)
    ]
    msp = [
        {
            "segment": f"q{i}",
            "taxon_ids": [children[i % num_children]],
            "occurrence_count": 1,
            "relative_frequency": 0.0023456,
            "is_singleton_taxon": True,
            "classification": "relic_archaism_candidate" if i % 2 == 0 else "loan_or_substrate_hint",
            "sample_concept_ids": [f"CONCEPT_{i:03d}", f"CONCEPT_{i + 1:03d}", f"CONCEPT_{i + 2:03d}", f"CONCEPT_{i + 3:03d}"],
            "note": "Very verbose explanatory diagnostic note explaining why this singleton segment is rare " * 3,
        }
        for i in range(18)
    ]
    prosodic = [
        {
            "set_ids": [f"P{30 + i}", f"P{40 + i}"],
            "segments": [[None, "˥"] * (num_children // 2), ["˧", "˩"] * (num_children // 2)],
            "supports": [10, 8],
            "tier": "prosodic",
            "condition": "@onset:$VOICED_OBSTRUENT",
            "with_condition": [9, 1],
            "fisher_p_value": 0.000123456789,
            "contributing_node_ids": children,
            "explanation": f"Tone split P{30 + i} vs P{40 + i} strongly conditioned by voiced onset " + ("detail " * 15),
        }
        for i in range(10)
    ]
    return {
        "rev": 14,
        "node_id": "Root",
        "evidence_contract_version": "units-v3",
        "evidence_revision": "ev-0014",
        "child_node_ids": children,
        "child_badges": {tid: f"leaf({100 - idx}f)" for idx, tid in enumerate(children)},
        "total_concepts_aligned": 100,
        "unanimous_identities": unanimous,
        "disagreeing_patterns": disagreeing,
        "total_disagreeing_pattern_count": len(disagreeing),
        "ambiguous_slot_forms": [],
        "relic_archaism_forms": [],
        "conservatism_reports": conservatism,
        "marginal_segment_profiles": msp,
        "prosodic_associations": prosodic,
        "reduplicated_concept_ids": [],
        "boundary_fusion_summary": [],
        "unaligned_concept_summary": {},
        "structural_alerts": [],
    }


def test_b13_and_b3_survey_node_dossier_compaction_preserves_unanimous_and_conservatism() -> None:
    """B13 + B3/B4/S4: unanimous uses reflexes with pattern_id; all conservatism & badges survive."""
    payload = _make_large_survey_dossier_payload(num_children=12)
    assert len(json.dumps(payload).encode("utf-8")) > MAX_MCP_INLINE_RESPONSE_BYTES * 3

    comp = compact_mcp_tool_response("survey_node_dossier", payload)
    assert len(comp.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed = json.loads(comp)

    # B13: unanimous_identities rendered as "P1:t×11", "P2:n×10", NEVER "?:..."
    unans = parsed["unanimous_identities"]
    assert len(unans) == 25
    assert all(not u.startswith("?:") and ":?" not in u for u in unans)
    assert unans[0].startswith("P1:t×")
    assert unans[1].startswith("P2:n×")
    assert unans[2].startswith("P3:t×")  # leading reflex was None -> still extracted "t"!

    # B3/B4: ALL 12 conservatism_reports and child_badges protected; recommended_witness L11 survives!
    assert len(parsed["child_badges"]) == 12
    cons = parsed["conservatism_reports"]
    assert len(cons) == 12
    if isinstance(cons[0], dict):
        expected_keys = {
            "taxon_id",
            "conservatism_score",
            "recommended_witness",
            "erosion_flags",
            "collapse",
            "coda_loss",
            "apocope",
        }
        assert set(cons[0].keys()) == expected_keys
        assert cons[0]["collapse"] == 0.123
        witnesses = [c for c in cons if c["recommended_witness"]]
        assert len(witnesses) == 1 and witnesses[0]["taxon_id"] == "L11"
    else:
        assert any(isinstance(c, str) and c.startswith("L11*:") for c in cons)

    # Dead code fix: marginal_segment_profiles (a list!) was actually compacted
    msp = parsed["marginal_segment_profiles"]
    assert isinstance(msp, list)
    if msp:
        assert all(isinstance(x, str) or "note" not in x for x in msp)

    # disagreeing_patterns compacted to "P26:∅|∅|i|e|...×..." strings
    dis = parsed["disagreeing_patterns"]
    assert len(dis) >= 20
    assert isinstance(dis[0], str) and dis[0].startswith("P26:∅|∅|i|e")

    # prosodic_associations dropped segments & contributing_node_ids
    for pa in parsed["prosodic_associations"]:
        assert "segments" not in pa
        assert "contributing_node_ids" not in pa


def test_b3_survey_node_dossier_extreme_tight_budget_keeps_recommended_witness_and_badges() -> None:
    """Under extreme byte caps, conservatism drops to 1-string-per-child and NEVER drops recommended_witness."""
    payload = _make_large_survey_dossier_payload(num_children=12)
    comp = compact_mcp_tool_response("survey_node_dossier", payload, max_bytes=2_000)
    assert len(comp.encode("utf-8")) <= 2_000
    parsed = json.loads(comp)

    assert len(parsed["child_badges"]) == 12
    cons = parsed["conservatism_reports"]
    assert len(cons) >= 1
    assert all(isinstance(c, str) for c in cons)
    assert any(c.startswith("L11*:") for c in cons)


# ---------------------------------------------------------------------------
# B3/B4/S4: verify_family_derivation
# ---------------------------------------------------------------------------


def _make_large_verify_family_payload(*, num_edges: int = 18) -> dict[str, Any]:
    rollups = [
        {
            "edge_key": f"Root->L{i:02d}" if i <= 9 else f"Proto_A->L{i:02d}",
            "parent_id": "Root" if i <= 9 else "Proto_A",
            "child_id": f"L{i:02d}",
            "rule_count": 3 + (i % 5),
            "evaluated_concept_count": 92,
            "exact_match_rate": 0.5981234,
            "stress_adjusted_exact_match_rate": 0.6123,
            "segmental_exact_match_rate": 0.6423456,
            "mean_feature_ned": 0.0912345,
            "stress_adjusted_mean_feature_ned": 0.088,
            "segmental_mean_feature_ned": 0.081,
            "residual_count": 37,
            "stress_only_residual_count": 2,
            "tone_only_residual_count": 1,
            "vacuous_rule_ids": [f"r{i}"] if i % 4 == 0 else [],
            "e2e_vacuous_rule_ids": [],
            "beneficial_swap_count": 1 if i % 5 == 0 else 0,
        }
        for i in range(1, num_edges + 1)
    ]
    attributions = [
        {
            "leaf_id": f"L{(i % num_edges) + 1:02d}",
            "concept_id": f"CONCEPT_{i + 1:03d}",
            "root_segments": ["p", "a", "t", "a", "k", "a"],
            "predicted_leaf_segments": ["f", "a", "t", "a", "k", "a"],
            "observed_leaf_segments": ["f", "a", "d", "a", "g", "a"],
            "exact_match": False,
            "feature_ned": 0.25,
            "first_diverging_branch": f"Root->L{(i % 9) + 1:02d}",
            "path_trace": [f"step_{s}: p a t a -> f a t a (rule r{s})" for s in range(6)],
        }
        for i in range(40)
    ]
    return {
        "rev": 55,
        "evaluated_leaf_pairs": 1200,
        "excluded_borrowed_count": 12,
        "end_to_end_exact_match_count": 780,
        "end_to_end_residual_count": 420,
        "stress_only_residual_count": 10,
        "end_to_end_exact_match_rate": 0.65,
        "segmental_end_to_end_exact_match_rate": 0.68,
        "end_to_end_mean_feature_ned": 0.085,
        "failures_only": True,
        "omitted_passing_count": 780,
        "truncated_residual_count": 380,
        "branch_rollups": rollups,
        "leaf_attributions": attributions,
        "residuals_by_first_diverging_branch": {br["edge_key"]: 20 for br in rollups},
        "open_residual_concept_ids": [f"CONCEPT_{i:03d}" for i in range(1, 61)],
        "advisories": [f"Advisory #{i}: check edge fit and rule ordering detail " * 3 for i in range(25)],
    }


def test_b3_verify_family_derivation_protects_all_branch_rollups_even_on_26_edges() -> None:
    """B3/B4/S4: ALL branch_rollups survive (18 and 26 edges), switching to 1-line strings when tight."""
    # 18 edges at standard 8.8KB cap -> all 18 edges survive!
    p18 = _make_large_verify_family_payload(num_edges=18)
    comp18 = compact_mcp_tool_response("verify_family_derivation", p18)
    assert len(comp18.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed18 = json.loads(comp18)
    assert len(parsed18["branch_rollups"]) == 18
    assert parsed18["open_residual_concept_count"] == 60
    assert len(parsed18["open_residual_concept_ids"]) <= 15

    # 26 edges at tight 3.0KB cap -> ultra-compact 1-line strings keep ALL 26 edges intact!
    p26 = _make_large_verify_family_payload(num_edges=26)
    comp26 = compact_mcp_tool_response("verify_family_derivation", p26, max_bytes=3_000)
    assert len(comp26.encode("utf-8")) <= 3_000
    parsed26 = json.loads(comp26)
    assert len(parsed26["branch_rollups"]) == 26
    assert all(isinstance(row, str) for row in parsed26["branch_rollups"])
    assert parsed26["branch_rollups"][0].startswith("Root->L01: r=4 n=92 em=0.598 ned=0.091 res=37")


# ---------------------------------------------------------------------------
# B3/B4/S4: inspect_cognate_candidates
# ---------------------------------------------------------------------------


def test_b4_inspect_cognate_candidates_slims_items_and_water_fills_40_30_30() -> None:
    """B4: slimming prose/ID lists + 40/30/30 water-fill avoids starving shifts to 1 item."""
    payload = {
        "rev": 20,
        "tau_seed": 0.62,
        "borderline_min": 0.25,
        "cross_concept_max_ned": 0.15,
        "scanned_concept_count": 100,
        "cluster_outliers": [
            {
                "concept_id": f"CONCEPT_{i:03d}",
                "cluster_id": f"cg{i}",
                "form_id": f"F_L01_CONCEPT_{i:03d}_01",
                "taxon_id": "L01",
                "segments": ["p", "a", "t", "a"],
                "mean_cluster_pmi": 0.21,
                "forward_predicted_segments": ["f", "a", "t", "a"],
                "forward_feature_ned": 0.42,
                "recommended_action": "check_loan_stratum",
                "inferred_recipient_clade": "Proto_A",
                "co_recipient_form_ids": [f"F_L{j:02d}_CONCEPT_{i:03d}_01" for j in range(2, 12)],
                "reason": "Form shows large phonological divergence from cluster and matches neighbor stratum " * 4,
            }
            for i in range(1, 16)
        ],
        "borderline_pairs": [
            {
                "concept_id": f"CONCEPT_{i:03d}",
                "form_a_id": f"F_L01_CONCEPT_{i:03d}_01",
                "taxon_a": "L01",
                "segments_a": ["k", "a", "n", "a"],
                "cluster_a_id": f"cg{i}a",
                "form_b_id": f"F_L02_CONCEPT_{i:03d}_01",
                "taxon_b": "L02",
                "segments_b": ["g", "a", "n", "a"],
                "cluster_b_id": f"cg{i}b",
                "pmi_score": 0.48,
                "feature_ned": 0.18,
                "suggestion": "Inspect voiced/voiceless velar correspondence before merging these borderline forms " * 4,
            }
            for i in range(1, 16)
        ],
        "cross_concept_shift_candidates": [
            {
                "source_concept_id": f"CONCEPT_{i:03d}",
                "source_cluster_id": f"cg{i}",
                "source_node_id": "Root",
                "source_proto_or_stem": ["p", "a", "t", "a"],
                "target_concept_id": f"CONCEPT_{i + 50:03d}",
                "candidate_form_id": f"F_L03_CONCEPT_{i + 50:03d}_01",
                "candidate_taxon_id": "L03",
                "candidate_segments": ["f", "a", "t", "a"],
                "projected_segments": ["f", "a", "t", "a"],
                "applied_rule_ids": [f"r{k}" for k in range(1, 13)],
                "feature_ned": 0.05,
                "source_member_form_ids": [f"F_L{j:02d}_CONCEPT_{i:03d}_01" for j in range(1, 13)],
                "explanation": "Forward projection from Root matches target concept with near-zero feature NED " * 5,
            }
            for i in range(1, 26)
        ],
        "summary": "Found 15 outliers, 15 borderline pairs, and 25 cross-concept shift candidates.",
    }
    assert len(json.dumps(payload).encode("utf-8")) > 35_000

    comp = compact_mcp_tool_response("inspect_cognate_candidates", payload)
    assert len(comp.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed = json.loads(comp)

    # Balanced water-fill (40/30/30, min 3 each): ALL THREE buckets get >= 3 items (no shift starvation to 1!)
    assert len(parsed["cluster_outliers"]) >= 5
    assert len(parsed["borderline_pairs"]) >= 5
    assert len(parsed["cross_concept_shift_candidates"]) >= 3

    # Item slimming trimmed prose & capped ID lists with *_count
    first_out = parsed["cluster_outliers"][0]
    assert len(first_out["reason"]) <= 100
    assert len(first_out["co_recipient_form_ids"]) == 4
    assert first_out["co_recipient_form_ids_count"] == 10

    first_bp = parsed["borderline_pairs"][0]
    assert len(first_bp["suggestion"]) <= 100

    first_sh = parsed["cross_concept_shift_candidates"][0]
    assert len(first_sh["explanation"]) <= 100
    assert len(first_sh["applied_rule_ids"]) == 4
    assert first_sh["applied_rule_ids_count"] == 12
    assert len(first_sh["source_member_form_ids"]) == 4
    assert first_sh["source_member_form_ids_count"] == 12

    # Water-fill redistribution: when cluster_outliers has only 1 small item, it stays untouched
    # and its leftover 40% share flows into borderline_pairs and cross_concept_shift_candidates!
    small_out_payload = dict(payload)
    small_out_payload["cluster_outliers"] = [{"form_id": "F_L01_CONCEPT_001_01", "score": 0.99}]
    comp_redist = compact_mcp_tool_response("inspect_cognate_candidates", small_out_payload)
    assert len(comp_redist.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed_redist = json.loads(comp_redist)
    assert parsed_redist["cluster_outliers"] == small_out_payload["cluster_outliers"]
    assert len(parsed_redist["cross_concept_shift_candidates"]) > len(
        parsed["cross_concept_shift_candidates"]
    )


# ---------------------------------------------------------------------------
# B3/B4/S4: inspect_paradigms
# ---------------------------------------------------------------------------


def _make_large_inspect_paradigms_payload(
    *,
    num_signals: int = 10,
    num_affixes: int = 77,
    num_paradigms: int = 30,
) -> dict[str, Any]:
    signals = [
        {
            "variety_id": f"L{(i % 6) + 1:02d}",
            "position": "stem_final",
            "neutralized_segment": "t",
            "alternating_segment": "d",
            "proposed_underlying_segment": "d",
            "environment_description": f"Word-final obstruent devoicing vs oblique vowel-initial cell suffix #{i} " * 3,
            "alternating_concept_ids": [f"CONCEPT_{j:03d}" for j in range(1, 13)],
            "non_alternating_concept_ids": [f"CONCEPT_{j:03d}" for j in range(20, 32)],
            "alternating_count": 12,
            "non_alternating_count": 12,
            "fisher_p_value": 1.234567e-6,
            "log_bayes_factor": 14.56789,
            "directionality_evidence": "Sturtevant neutralization strictly favors underlying *d > t word-finally " * 3,
            "sample_paradigms": [
                f"CONCEPT_{k:03d}: CELL_01=b u t / CELL_02=b u d e (verbose paradigm sample {k}) " * 2
                for k in range(1, 5)
            ],
        }
        for i in range(num_signals)
    ]
    affixes = [
        {
            "variety_id": f"L{(i % 10) + 1:02d}",
            "cell_id": f"CELL_{(i % 8) + 1:02d}",
            "affix_position": "suffix" if i % 3 != 0 else "prefix",
            "affix_segments": ["b", "e"] if i % 2 == 0 else ["a"],
            "matched_lexeme_count": 29,
            "total_lexeme_count": 29,
            "mdl_bits_saved": float(100 + i * 10),
        }
        for i in range(num_affixes)
    ]
    # Include the exact example from #130 at highest mdl_bits_saved so it sorts #1!
    affixes[0] = {
        "variety_id": "L01",
        "cell_id": "CELL_02",
        "affix_position": "suffix",
        "affix_segments": ["b", "e"],
        "matched_lexeme_count": 29,
        "total_lexeme_count": 29,
        "mdl_bits_saved": 916.2,
    }
    paradigms = [
        {
            "variety_id": f"L{(i % 6) + 1:02d}",
            "concept_id": f"CONCEPT_{i + 1:03d}",
            "citation_form_id": f"P_L{(i % 6) + 1:02d}_C{i + 1:03d}_04",
            "cells": [
                {
                    "cell_form_id": f"P_L{(i % 6) + 1:02d}_C{i + 1:03d}_{c:02d}",
                    "cell_id": f"CELL_{c:02d}",
                    "is_citation": c == 4,
                    "segments": ["b", "ˈu", "d"] if c == 4 else ["b", "ˈu", "w", "e"],
                    "morphological_boundary_tokens": ["+", "-"],
                }
                for c in range(1, 7)
            ],
        }
        for i in range(num_paradigms)
    ]
    return {
        "rev": 9,
        "paradigm_count": num_paradigms,
        "returned_paradigm_count": num_paradigms,
        "affixes": affixes,
        "signals": signals,
        "paradigms": paradigms,
    }


def test_b4_inspect_paradigms_dedicated_compactor_balanced_and_updates_count() -> None:
    """B4/S4: inspect_paradigms compacts signals/affixes/paradigms cleanly without 1/30 & 1/77 collapse."""
    payload = _make_large_inspect_paradigms_payload(num_signals=10, num_affixes=77, num_paradigms=30)
    assert len(json.dumps(payload).encode("utf-8")) > 40_000

    comp = compact_mcp_tool_response("inspect_paradigms", payload)
    assert len(comp.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed = json.loads(comp)

    # Balanced representation across signals, affixes, and paradigms
    assert len(parsed["signals"]) >= 4
    assert len(parsed["affixes"]) >= 25
    assert len(parsed["paradigms"]) >= 12
    assert parsed["returned_paradigm_count"] == len(parsed["paradigms"])

    # Affixes sorted by mdl_bits_saved descending in exact compact format
    assert parsed["affixes"][0] == "L01 CELL_02 -b e 29/29 916b"

    # Signals slimmed cleanly
    s0 = parsed["signals"][0]
    assert len(s0["alternating_concept_ids"]) == 4
    assert len(s0["non_alternating_concept_ids"]) == 4
    assert len(s0["environment_description"]) <= 100
    assert len(s0["directionality_evidence"]) <= 100

    # Paradigms formatted as compact cell strings dropping cell_form_id & boundary tokens metadata
    p0 = parsed["paradigms"][0]
    assert isinstance(p0, str)
    assert p0.startswith("L01/CONCEPT_001: ")
    assert "CELL_04*=b ˈu d" in p0
    assert "morphological_boundary_tokens" not in comp
    assert "cell_form_id" not in comp

    # Hint must NOT reference nonexistent offset argument
    if "mcp_hint" in parsed:
        assert "offset" not in parsed["mcp_hint"]
        assert "variety_ids" in parsed["mcp_hint"]


def test_b4_inspect_paradigms_filtered_5_concepts_keeps_all_paradigms_and_affixes() -> None:
    """When user filters to 5 concepts, compacting affixes/signals lets all 5 paradigms survive."""
    payload = _make_large_inspect_paradigms_payload(num_signals=4, num_affixes=77, num_paradigms=5)
    assert len(json.dumps(payload).encode("utf-8")) > MAX_MCP_INLINE_RESPONSE_BYTES

    comp = compact_mcp_tool_response("inspect_paradigms", payload)
    assert len(comp.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed = json.loads(comp)
    assert len(parsed["paradigms"]) == 5
    assert parsed["returned_paradigm_count"] == 5
    assert len(parsed["signals"]) == 4
    assert len(parsed["affixes"]) == 77


# ---------------------------------------------------------------------------
# B12: first_finalize_rev and last_finalize_rev checkpoint persistence wire
# ---------------------------------------------------------------------------


def test_b12_finalize_revs_persist_across_mcp_checkpoint_save_reload_and_worker_respawn(
    tmp_path: Path,
) -> None:
    """B12: first_finalize_rev and last_finalize_rev survive save, reload, worker respawn, and None compat."""
    wl = _build_many_taxon_wordlist(
        num_taxa=4,
        num_concepts=12,
        dataset_id="b12_ckpt_family",
        with_classes=False,
        with_priors=False,
    )
    wl_path = tmp_path / "b12_ckpt_family.json"
    wl_path.write_text(wl.model_dump_json(indent=2) + "\n", encoding="utf-8")
    runs_dir = tmp_path / "runs_b12"

    mgr = WorkspaceSessionManager(
        status_file=tmp_path / "status_b12.json",
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
    )
    res = mgr.call_tool(
        "load_wordlist_workspace",
        {"input_path": str(wl_path), "runs_dir": str(runs_dir)},
    )
    assert not res.is_error
    assert mgr.session is not None

    ctx = mgr.session.context
    ctx.finalize_rejection_count = 2
    ctx.first_finalize_rev = 82
    ctx.last_finalize_rev = 85
    ctx.first_finalize_branch_exact_rates = {"Root->L01": 0.25}
    ctx.last_finalize_branch_exact_rates = {"Root->L01": 0.40}

    mgr._persist_checkpoint_and_status(mgr.session)
    ckpt_path = mgr.session.checkpoint_path

    # 1. Disk checkpoint carries both finalize revs
    ws_ckpt = CheckpointStore(ckpt_path).load().workspace_session
    assert ws_ckpt is not None
    assert ws_ckpt.first_finalize_rev == 82
    assert ws_ckpt.last_finalize_rev == 85

    # 2. In-process resume restores both finalize revs onto FamilySessionContext
    mgr2 = WorkspaceSessionManager(
        status_file=tmp_path / "status_b12_2.json",
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
    )
    res2 = mgr2.call_tool("load_wordlist_workspace", {"checkpoint_path": str(ckpt_path)})
    assert not res2.is_error
    assert mgr2.session is not None
    assert getattr(mgr2.session.context, "first_finalize_rev", None) == 82
    assert getattr(mgr2.session.context, "last_finalize_rev", None) == 85

    # 3. Subprocess worker respawn -> mutate -> re-save keeps both finalize revs intact
    with SubprocessWorkspaceSessionManager(
        status_file=tmp_path / "status_b12_sub.json",
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
        request_timeout=30.0,
    ) as sub_mgr:
        res_sub = sub_mgr.call_tool("load_wordlist_workspace", {"checkpoint_path": str(ckpt_path)})
        assert not res_sub.is_error
        mut_res = sub_mgr.call_tool(
            "set_board_focus",
            {"rationale": "Focus Root to trigger checkpoint save after worker respawn.", "node_ids": ["Root"]},
        )
        assert not mut_res.is_error

    reloaded_sub = CheckpointStore(ckpt_path).load().workspace_session
    assert reloaded_sub is not None
    assert reloaded_sub.first_finalize_rev == 82
    assert reloaded_sub.last_finalize_rev == 85

    # 4. Backward compatibility: legacy checkpoint JSON omitting first/last_finalize_rev loads as None
    raw_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    raw_ckpt["workspace_session"].pop("first_finalize_rev", None)
    raw_ckpt["workspace_session"].pop("last_finalize_rev", None)
    legacy_path = tmp_path / "legacy_checkpoint.json"
    legacy_path.write_text(json.dumps(raw_ckpt, indent=2) + "\n", encoding="utf-8")

    mgr3 = WorkspaceSessionManager(
        status_file=tmp_path / "status_b12_3.json",
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
    )
    res3 = mgr3.call_tool("load_wordlist_workspace", {"checkpoint_path": str(legacy_path)})
    assert not res3.is_error
    assert mgr3.session is not None
    assert getattr(mgr3.session.context, "first_finalize_rev", None) is None
    assert getattr(mgr3.session.context, "last_finalize_rev", None) is None


# ---------------------------------------------------------------------------
# Shared _TOOL_PROTECTED_KEYS & hot-reload schema invariance
# ---------------------------------------------------------------------------


def test_tool_protected_keys_honored_by_generic_and_final_safety_loops() -> None:
    """_TOOL_PROTECTED_KEYS protects key fields in BOTH generic fallback and final min_keep=0 loops."""
    assert "conservatism_reports" in _TOOL_PROTECTED_KEYS["survey_node_dossier"]
    assert "child_badges" in _TOOL_PROTECTED_KEYS["survey_node_dossier"]
    assert "branch_rollups" in _TOOL_PROTECTED_KEYS["verify_family_derivation"]
    assert "rendered_grid" in _TOOL_PROTECTED_KEYS["read_lexicon_slice"]

    # Construct a verify_family_derivation payload whose unprotected list ("extra_noise")
    # blows past max_bytes even after mcp_truncated is added, forcing the final min_keep=0 loop.
    payload = _make_large_verify_family_payload(num_edges=10)
    payload["extra_noise"] = ["noise_" + ("x" * 300) for _ in range(40)]
    comp = compact_mcp_tool_response("verify_family_derivation", payload, max_bytes=2_500)
    assert len(comp.encode("utf-8")) <= 2_500
    parsed = json.loads(comp)
    assert len(parsed["branch_rollups"]) == 10
    assert len(parsed["extra_noise"]) < 40


def test_wire_schemas_and_preserved_field_hints_hot_reload_safe(tmp_path: Path) -> None:
    """Confirm pagination args on inspect_cognate_candidates/verify_branch_derivation & _PRESERVED_FIELD_HINTS stay intact."""
    assert ("read_lexicon_slice", "limit") in _PRESERVED_FIELD_HINTS
    mgr = WorkspaceSessionManager(
        status_file=tmp_path / "status_schema_check.json",
        workspace_root=tmp_path,
    )
    cand_schema = mgr.get_tool_input_schema("inspect_cognate_candidates")
    assert cand_schema is not None
    assert "offset" in cand_schema.get("properties", {})
    assert "category" in cand_schema.get("properties", {})

    vbd_schema = mgr.get_tool_input_schema("verify_branch_derivation")
    assert vbd_schema is not None
    assert "residual_offset" in vbd_schema.get("properties", {})

    para_schema = mgr.get_tool_input_schema("inspect_paradigms")
    assert para_schema is not None
    assert "offset" not in para_schema.get("properties", {})


# ---------------------------------------------------------------------------
# Batch 2 B4b: finalize_reconstruction mcp_truncated advisory reporting
# ---------------------------------------------------------------------------


def test_b4b_finalize_reconstruction_omits_misleading_advisory_warnings_zero_shown() -> None:
    """B4b: No mcp_truncated['advisory_warnings']={shown:0} when all advisories are in advisory_summaries."""
    # Case 1: 4 advisories, all 4 represented in substance_v2_report.advisory_summaries (omitted == 0)
    # Use large blocking_defects to force compaction (> max_bytes) while all 4 advisories still fit.
    advisories_4 = [
        {
            "severity": "advisory",
            "check_kind": "forward_cascade_residual_mismatch",
            "edge_key": f"Root->L{i:02d}",
            "summary": f"Minor residual on L{i:02d}",
            "evidence": {"blob": "y" * 200},
        }
        for i in range(1, 5)
    ]
    payload_all_shown = {
        "accepted": False,
        "status": "rejected",
        "rev": 30,
        "blocking_defects": [
            {
                "check_kind": "forward_cascade_residual_mismatch",
                "severity": "blocking",
                "edge_key": "Root->L99",
                "summary": "Low fit 0.30",
                "remediation": "Fix rules",
                "evidence": {"blob": "z" * 400},
            }
        ],
        "advisory_warnings": advisories_4,
        "substance_v2_report": {
            "passed": False,
            "rev": 30,
            "blocking_count": 1,
            "advisory_count": 4,
            "counts_by_check": {"forward_cascade_residual_mismatch": 5},
            "downgraded_post_repair_count": 0,
            "findings": [
                {
                    "severity": "blocking",
                    "check_kind": "forward_cascade_residual_mismatch",
                    "edge_key": "Root->L99",
                    "summary": "Low fit 0.30",
                },
                *advisories_4,
            ],
        },
        "audit_report_path": "/tmp/substance_v2_audit.json",
        "summary": "Finalization rejected.",
    }
    raw_len = len(json.dumps(payload_all_shown, separators=(",", ":")).encode("utf-8"))
    comp1 = compact_mcp_tool_response(
        "finalize_reconstruction",
        payload_all_shown,
        max_bytes=raw_len - 100,
    )
    parsed1 = json.loads(comp1)
    assert "advisory_warnings" not in parsed1
    assert len(parsed1["substance_v2_report"]["advisory_summaries"]) == 4
    assert parsed1["substance_v2_report"]["advisories_omitted"] == 0
    trunc1 = parsed1.get("mcp_truncated", {})
    assert "advisory_warnings" not in trunc1
    assert "advisory_summaries" not in trunc1

    # Case 2: 14 advisories (10 shown in advisory_summaries, 4 omitted) -> advisory_summaries only!
    advisories_14 = [
        {
            "severity": "advisory",
            "check_kind": "forward_cascade_residual_mismatch",
            "edge_key": f"Root->L{i:02d}",
            "summary": f"Adv {i}",
            "evidence": {"blob": "y" * 200},
        }
        for i in range(1, 15)
    ]
    payload_14 = {
        **payload_all_shown,
        "advisory_warnings": advisories_14,
        "substance_v2_report": {
            **payload_all_shown["substance_v2_report"],
            "advisory_count": 14,
            "findings": [
                payload_all_shown["substance_v2_report"]["findings"][0],
                *advisories_14,
            ],
        },
    }
    comp2 = compact_mcp_tool_response("finalize_reconstruction", payload_14, max_bytes=4_500)
    parsed2 = json.loads(comp2)
    rep2 = parsed2["substance_v2_report"]
    assert len(rep2["advisory_summaries"]) == 10
    assert rep2["advisories_omitted"] == 4
    trunc2 = parsed2.get("mcp_truncated", {})
    assert "advisory_warnings" not in trunc2
    assert trunc2["advisory_summaries"] == {"shown": 10, "total": 14}

    # Case 3: Extra non-substance warnings (len(adv_w) > total_advisories) -> advisory_warnings kept!
    payload_extra = {
        **payload_all_shown,
        "advisory_warnings": [*advisories_4, {"summary": "Extra non-substance warning"}],
    }
    comp3 = compact_mcp_tool_response(
        "finalize_reconstruction",
        payload_extra,
        max_bytes=len(json.dumps(payload_extra, separators=(",", ":")).encode("utf-8")) - 100,
    )
    parsed3 = json.loads(comp3)
    assert parsed3["mcp_truncated"]["advisory_warnings"] == {"shown": 0, "total": 5}

    # Case 4: No substance_v2_report (total_advisories is None) -> advisory_warnings kept!
    payload_no_rep = {
        "accepted": False,
        "status": "rejected",
        "rev": 30,
        "blocking_defects": [],
        "advisory_warnings": [f"Warn #{i}: " + ("w" * 200) for i in range(6)],
        "summary": "Finalization rejected without report.",
    }
    comp4 = compact_mcp_tool_response(
        "finalize_reconstruction",
        payload_no_rep,
        max_bytes=len(json.dumps(payload_no_rep, separators=(",", ":")).encode("utf-8")) - 50,
    )
    parsed4 = json.loads(comp4)
    assert parsed4["mcp_truncated"]["advisory_warnings"] == {"shown": 0, "total": 6}


