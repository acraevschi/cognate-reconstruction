"""Unit & empirical replay tests for the converged Opus 5.5 + Neon real-proto panel refinements:

1. Opaque ``blind_dataset_id`` ingestion, prefix stripping, and bundle/submission validation.
2. Directional unconditioned-merger boost (8.2b merged vs 0.40x retention), secondary-split
   outgroup-environment safeguard, ``symplesiomorphy_retention_warning``, 1-for-1 parity,
   and verifier Hoenigswald unconditioned-split lint.
3. Actionable ``REGISTROGENESIS_ONSET`` advisory (3-way laryngeal classes, ``parent_tone``
   contingency incl. ``Ø``, Holm-corrected exact 2xC test, ``SONORANT_REGISTER`` high/low,
   pre-devoicing & upstream-ancestor checks).
4. ``cross_concept_shift`` live event-key fix (``source_core_concept_id`` + ``concept_id``),
   multi-concept ``root_etymon_to_root_concepts``, and ``t = 0`` identical-surface exemption
   with full-token (tone-preserving) equality and ``strict_cross_concept_shift`` side-by-side.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from cognate_reconstruction.agent.tools.topology_tools import (
    TestCladeConsistencyArgs,
    test_clade_consistency_tool as run_clade_consistency_tool,
)
from cognate_reconstruction.evaluation.synthphylo_eval import (
    InferredBranchRule,
    InferredSemanticShift,
    SynthPhyloRunSubmission,
    evaluate_synthphylo_reconstruction,
)
from cognate_reconstruction.forward.verifier import verify_branch_derivation
from cognate_reconstruction.ingestion.synthphylo import (
    SynthPhyloBranchRulesFile,
    SynthPhyloCldfTruth,
    SynthPhyloCognateTruthRow,
    SynthPhyloDerivationTracesFile,
    SynthPhyloEventsFile,
    SynthPhyloFormLoanTruthRow,
    SynthPhyloMorphemeSlice,
    SynthPhyloProtoForm,
    SynthPhyloProtoLexicons,
    SynthPhyloSimulationEvent,
    SynthPhyloTruthBundle,
    load_synthphylo_solver_input,
    load_synthphylo_truth_bundle,
    verify_zero_leakage_bundle,
)
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    NodeProtoLexiconState,
    OrderedSoundRule,
)
from cognate_reconstruction.traversal.checkpoint import FamilyCheckpoint
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    _extract_correspondence_patterns,
    propose_clade,
    test_clade_consistency as run_clade_consistency,
)
from tests.workbench.test_wordlist_input_and_synthphylo_eval import (
    _build_synthetic_blind_bundle_for_eval,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_PROTO_DIR = REPO_ROOT / "runs" / "bench_muse_real_proto_300k"
RP1_DIR = REAL_PROTO_DIR / "REAL_PROTO_1_ENGLISH_8L"
RP2_DIR = REAL_PROTO_DIR / "REAL_PROTO_2_TURKISH_8L"
RP3_DIR = REAL_PROTO_DIR / "SYNTH_RP3_8L"
RUN1_DIR = REAL_PROTO_DIR / "run1_real_proto_english_8l"
RUN2_DIR = REAL_PROTO_DIR / "run2_real_proto_turkish_8l"
RUN3_DIR = REAL_PROTO_DIR / "run3_real_proto_mandarin_8l"


def _make_ws(
    dataset_id: str,
    taxa: tuple[str, ...],
    concepts: dict[str, dict[str, tuple[str, ...]]],
) -> FamilyWorkspace:
    padded = dict(concepts)
    pad_stems = (
        ("m", "a", "n", "a"),
        ("n", "o", "l", "o"),
        ("l", "u", "r", "a"),
        ("r", "e", "m", "i"),
        ("w", "a", "l", "u"),
        ("j", "o", "n", "a"),
        ("m", "i", "r", "o"),
        ("n", "a", "l", "i"),
        ("l", "o", "m", "u"),
        ("r", "a", "n", "e"),
    )
    pad_idx = 0
    while len(padded) < 10:
        cid = f"PAD{pad_idx + 1:02d}"
        stem = pad_stems[pad_idx % len(pad_stems)]
        padded[cid] = {t: stem for t in taxa}
        pad_idx += 1

    forms: list[InputForm] = []
    for cid, by_t in padded.items():
        for tid, segs in by_t.items():
            forms.append(
                InputForm(
                    form_id=f"{tid}:{cid}:1",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=segs,
                )
            )
    wl = WordlistInput(
        dataset_id=dataset_id,
        taxa=tuple(TaxonSpec(taxon_id=t, origin="attested") for t in taxa),
        concept_ids=tuple(padded.keys()),
        forms=tuple(forms),
    )
    return FamilyWorkspace(wl)


def _commit_proto(
    ws: FamilyWorkspace,
    node_id: str,
    proto_forms: dict[str, tuple[str, ...]],
) -> None:
    ws.commit_mutation(
        f"commit_{node_id}",
        f"Commit proto-lexicon for {node_id}.",
        lambda snap, _alloc: {
            "node_proto_lexicons": {
                **snap.node_proto_lexicons,
                node_id: NodeProtoLexiconState(
                    node_id=node_id,
                    status="draft",
                    proto_forms_by_concept=proto_forms,
                    committed_at_rev=snap.rev + 1,
                    reconstructed_concept_count=len(proto_forms),
                    total_target_concepts=len(proto_forms),
                    unaccounted_column_rate=0.0,
                ),
            }
        },
    )


def _set_branch_rules(
    ws: FamilyWorkspace,
    edge_key: str,
    rules: tuple[OrderedSoundRule, ...],
) -> None:
    ws.commit_mutation(
        f"rules_{edge_key}",
        f"Set rules on {edge_key}.",
        lambda snap, _alloc: {"branch_rules": {**snap.branch_rules, edge_key: rules}},
    )


# =============================================================================
# 1. Opaque blind_dataset_id Support in Ingestion & Evaluation
# =============================================================================


def test_truth_bundle_loads_blind_dataset_id_from_manifest_and_solver_fallback(
    tmp_path: Path,
) -> None:
    """TruthBundle loads blind_dataset_id from generation_manifest.json or blind_manifest.json
    while verify_zero_leakage_bundle remains strictly solver_input/-only."""
    bundle_root = _build_synthetic_blind_bundle_for_eval(tmp_path / "SYNTH_EVAL_V2")

    # 1. Write explicit blind_dataset_id in truth/generation_manifest.json
    gm_path = bundle_root / "truth" / "generation_manifest.json"
    gm_obj = {
        "schema_version": "synthphylo-manifest-v1",
        "generator_version": "0.2.0",
        "family_id": "SYNTH_EVAL_V2",
        "dataset_id": "SYNTH_EVAL_V2",
        "blind_dataset_id": "SYNTH_BLIND_DEADBEEF",
        "created_utc": "2026-12-30T00:00:00Z",
        "seed": 42,
        "preset": "synthetic_eval",
        "cldf_files": ["forms.csv"],
        "num_leaves": 4,
        "num_concepts": 6,
        "num_forms": 24,
    }
    gm_path.write_text(json.dumps(gm_obj, indent=2), encoding="utf-8")

    truth = load_synthphylo_truth_bundle(bundle_root)
    assert truth.family_id == "SYNTH_EVAL_V2"
    assert truth.blind_dataset_id == "SYNTH_BLIND_DEADBEEF"
    assert truth.strip_family_prefix("SYNTH_BLIND_DEADBEEF:L01") == "L01"
    assert truth.strip_family_prefix("SYNTH_EVAL_V2:L01") == "L01"

    # 2. Fallback to solver_input/blind_manifest.json when generation_manifest omits blind_dataset_id
    gm_obj.pop("blind_dataset_id")
    gm_path.write_text(json.dumps(gm_obj, indent=2), encoding="utf-8")
    bm_path = bundle_root / "solver_input" / "blind_manifest.json"
    bm_obj = json.loads(bm_path.read_text(encoding="utf-8"))
    bm_obj["dataset_id"] = "SYNTH_BLIND_CAFEBABE"
    bm_path.write_text(json.dumps(bm_obj, indent=2), encoding="utf-8")

    truth_fallback = load_synthphylo_truth_bundle(bundle_root)
    assert truth_fallback.blind_dataset_id == "SYNTH_BLIND_CAFEBABE"

    # 3. verify_zero_leakage_bundle works strictly from solver_input/ without truth/
    isolated = tmp_path / "solver_only_opaque"
    shutil.copytree(bundle_root / "solver_input", isolated / "solver_input")
    assert not (isolated / "truth").exists()
    audit = verify_zero_leakage_bundle(isolated)
    assert audit.ok is True


def test_opaque_blind_dataset_id_prefix_stripping_and_validation(
    tmp_path: Path,
) -> None:
    """Evaluator accepts blind_dataset_id & legacy family_id, strips opaque prefixes everywhere,
    rejects mismatched dataset_id when blind_dataset_id is set, and keeps legacy None permissive."""
    bundle_root = _build_synthetic_blind_bundle_for_eval(tmp_path / "SYNTH_EVAL_V2")
    truth_base = load_synthphylo_truth_bundle(bundle_root)
    opaque_id = "SYNTH_BLIND_9F8E7D6C"
    truth_opaque = truth_base.model_copy(update={"blind_dataset_id": opaque_id})

    # Submission qualified with opaque_id: in Newick (quoted per Newick ':' rules), proto_forms, rules, semantic_shifts
    prefixed_sub = SynthPhyloRunSubmission(
        dataset_id=opaque_id,
        inferred_newick=(
            f"(('{opaque_id}:L03','{opaque_id}:L01')'{opaque_id}:Proto_West',"
            f"('{opaque_id}:L04','{opaque_id}:L02')'{opaque_id}:Proto_East')'{opaque_id}:Root';"
        ),
        node_proto_forms={
            f"{opaque_id}:Root": {
                f"{opaque_id}:CONCEPT_001": ("p", "a", "t", "a"),
            },
            f"{opaque_id}:Proto_West": {
                f"{opaque_id}:CONCEPT_001": ("f", "a", "θ", "a"),
            },
        },
        branch_rules=(
            InferredBranchRule(
                rule_id="rW1",
                parent_id=f"{opaque_id}:Root",
                child_id=f"{opaque_id}:Proto_West",
                step_order=0,
                dsl="p > f",
            ),
        ),
        semantic_shifts=(
            InferredSemanticShift(
                source_concept_id=f"{opaque_id}:CONCEPT_004",
                target_concept_id=f"{opaque_id}:CONCEPT_005",
                root_concept_candidates=(f"{opaque_id}:CONCEPT_004",),
            ),
        ),
    )

    rep_opaque = evaluate_synthphylo_reconstruction(truth_opaque, prefixed_sub)
    assert rep_opaque.dataset_id == opaque_id
    assert rep_opaque.family_id == "SYNTH_EVAL_V2"
    assert rep_opaque.phylogeny.root_exact is True
    assert rep_opaque.phylogeny.unrooted_splits.f1 == pytest.approx(1.0)
    assert rep_opaque.cognacy_morphology_orthography.cross_concept_shift.f1 == pytest.approx(1.0)

    # Legacy family_id still accepted alongside blind_dataset_id
    legacy_sub = prefixed_sub.model_copy(
        update={
            "dataset_id": "SYNTH_EVAL_V2",
            "inferred_newick": "((L03,L01)Proto_West,(L04,L02)Proto_East)Root;",
        }
    )
    rep_legacy = evaluate_synthphylo_reconstruction(truth_opaque, legacy_sub)
    assert rep_legacy.phylogeny.root_exact is True

    # Mismatched submission dataset_id raises ValueError when blind_dataset_id is set
    wrong_sub = legacy_sub.model_copy(update={"dataset_id": "WRONG_FAMILY_999"})
    with pytest.raises(ValueError, match="does not match truth family_id"):
        evaluate_synthphylo_reconstruction(truth_opaque, wrong_sub)

    # When blind_dataset_id is None (legacy in-memory test bundle), custom dataset_id is allowed
    # and its prefix is stripped cleanly
    truth_no_blind = truth_base.model_copy(update={"blind_dataset_id": None})
    custom_sub = prefixed_sub.model_copy(
        update={
            "dataset_id": "CUSTOM_UNIT_ID",
            "inferred_newick": "(('CUSTOM_UNIT_ID:L03','CUSTOM_UNIT_ID:L01')Proto_West,(L04,L02)Proto_East)Root;",
        }
    )
    rep_custom = evaluate_synthphylo_reconstruction(truth_no_blind, custom_sub)
    assert rep_custom.phylogeny.root_exact is True


# =============================================================================
# 2A. Directional Unconditioned-Merger Boost + Symplesiomorphy Guard
# =============================================================================


def test_directional_merger_boost_favors_merged_side_and_emits_retention_warning_with_parity() -> None:
    """Merged side receives 8.2b merger boost; retention side receives 0.40 * base_bits,
    triggers symplesiomorphy_retention_warning in both test_clade_consistency & propose_clade,
    and preserves exact 1-for-1 score parity with _discover_root_candidate_clades."""
    taxa = ("A", "B", "C", "D", "E", "F")
    # Unconditioned mergers in {D, E, F} (lexicographically larger half of 3|3 split!):
    #   *ə > i (merging into *i) AND *o > y (merging into *y)
    # Retention clade {A, B, C} retains archaic contrast ə != i and o != y.
    codas = ("m", "n", "l", "r")
    onsets = ("p", "t", "k", "s")
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    for i in range(4):
        c, o = codas[i % 4], onsets[i % 4]
        # *ə > i in D, E, F
        concepts[f"SCHWA_{i}"] = {
            t: ((o, "i", c, "a") if t in {"D", "E", "F"} else (o, "ə", c, "a"))
            for t in taxa
        }
        # *i = i everywhere (overlapping contexts!)
        concepts[f"II_{i}"] = {t: (o, "i", c, "u") for t in taxa}
        # *o > y in D, E, F
        concepts[f"OO_{i}"] = {
            t: ((o, "y", c, "a") if t in {"D", "E", "F"} else (o, "o", c, "a"))
            for t in taxa
        }
        # *y = y everywhere (overlapping contexts!)
        concepts[f"YY_{i}"] = {t: (o, "y", c, "u") for t in taxa}

    ws = _make_ws("directional_merger_6l", taxa, concepts)
    flat = run_clade_consistency(ws, node_id="Root")
    alts = flat["alternative_clade_suggestions"]
    assert alts, "Expected top candidate split"
    # Even though ['A','B','C'] is lexicographically first, 3|3 tie MUST pick derived merged ['D','E','F']!
    top = alts[0]
    assert top["candidate_clade"] == ["D", "E", "F"]

    # Check exact 1-for-1 parity on derived merged clade ['D', 'E', 'F']
    prop_merged = propose_clade(
        ws,
        rationale="Group derived merger clade D, E, F.",
        parent_id="Root",
        children=("D", "E", "F"),
        proposed_node_id="Merged_DEF",
    )
    aud_merged = run_clade_consistency(ws, node_id="Merged_DEF")
    assert aud_merged["net_weighted_score"] == top["net_weighted_score"]
    assert aud_merged["consistent_weighted_score"] == top["consistent_weighted_score"]
    assert aud_merged["conflicting_weighted_score"] == top["conflicting_weighted_score"]
    assert aud_merged["symplesiomorphy_retention_warning"] is None
    assert prop_merged["quick_consistency_preview"]["symplesiomorphy_retention_warning"] is None
    assert all(
        s["weighted_specificity"] == pytest.approx(8.2, abs=0.01)
        for s in aud_merged["consistent_synapomorphies"]
    )

    # Check contrast-retaining clade ['A', 'B', 'C'] gets 0.40x discount + retention warning!
    ws_ret = _make_ws("directional_merger_6l_ret", taxa, concepts)
    prop_ret = propose_clade(
        ws_ret,
        rationale="Group retention side A, B, C to verify discount and warning.",
        parent_id="Root",
        children=("A", "B", "C"),
        proposed_node_id="Ret_ABC",
    )
    aud_ret = run_clade_consistency(ws_ret, node_id="Ret_ABC")
    assert aud_ret["net_weighted_score"] < aud_merged["net_weighted_score"]
    assert all(s.get("is_symplesiomorphy_retention") is True for s in aud_ret["consistent_synapomorphies"])
    assert all(
        s["weighted_specificity"] == pytest.approx(round(6.2 * 0.40, 2), abs=0.01)
        for s in aud_ret["consistent_synapomorphies"]
    )
    assert aud_ret["symplesiomorphy_retention_warning"] is not None
    assert "archaic retention" in aud_ret["symplesiomorphy_retention_warning"]
    assert (
        prop_ret["quick_consistency_preview"]["symplesiomorphy_retention_warning"]
        == aud_ret["symplesiomorphy_retention_warning"]
    )

    # Verify TestCladeConsistencyResult Pydantic wrapper forwards symplesiomorphy_retention_warning
    tool_res = run_clade_consistency_tool(
        TestCladeConsistencyArgs(node_id="Ret_ABC"), ws_ret, "call_ret"
    )
    assert tool_res.symplesiomorphy_retention_warning == aud_ret["symplesiomorphy_retention_warning"]


def test_secondary_split_safeguard_detects_conditioning_in_outgroup_environments() -> None:
    """When C (4 taxa) had conditioned k > tɕ / _ i followed by trigger loss i > ə (synchronically
    unconditioned inside C, and <50% of taxa keep i), outgroup O (2 taxa) preserving k i vs k a
    prevents false unconditioned-merger classification."""
    taxa = ("A", "B", "C", "D", "E", "F")
    codas = ("m", "n", "l", "r", "p", "t")
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    # 6 palatalized items: O={E,F} keeps k i (only 2/6=33% front!), while C={A,B,C,D} has tɕ ə (trigger i lost!)
    for i in range(6):
        c = codas[i]
        concepts[f"PAL_{i}"] = {
            t: (("tɕ", "ə", c, "a") if t in {"A", "B", "C", "D"} else ("k", "i", c, "a"))
            for t in taxa
        }
    # 6 non-palatalized items: O={E,F} keeps k a, while C={A,B,C,D} has k ə (overlapping synchronically in C!)
    for i in range(6):
        c = codas[i]
        concepts[f"PLAIN_{i}"] = {
            t: (("k", "ə", c, "u") if t in {"A", "B", "C", "D"} else ("k", "a", c, "u"))
            for t in taxa
        }
    ws = _make_ws("secondary_split_safeguard", taxa, concepts)
    pats, mergers = _extract_correspondence_patterns(ws)
    k_mergers = [
        m
        for m in mergers
        if m.merged_reflex == "k" and set(m.distinguished_reflexes) == {"k", "tɕ"}
    ]
    assert k_mergers, f"Expected k/tɕ pair in mergers, got {mergers}"
    assert all(m.is_conditioned_split is True for m in k_mergers)
    assert any(
        m.conditioning_view is not None and m.conditioning_view.startswith("outgroup:")
        for m in k_mergers
    )
    # Clade {A, B, C, D} MUST NOT be falsely discounted as symplesiomorphy retention!
    propose_clade(
        ws,
        rationale="Propose secondary-split clade A, B, C, D.",
        parent_id="Root",
        children=("A", "B", "C", "D"),
        proposed_node_id="SecSplit_ABCD",
    )
    aud = run_clade_consistency(ws, node_id="SecSplit_ABCD")
    assert aud["symplesiomorphy_retention_warning"] is None
    tc_syn = next(
        s for s in aud["consistent_synapomorphies"] if s["ingroup_reflexes"] == ["tɕ"]
    )
    assert not tc_syn.get("is_symplesiomorphy_retention", False)
    assert tc_syn["weighted_specificity"] >= 5.0


# =============================================================================
# 2B. Hoenigswald Unconditioned-Split Lint in verify_branch_derivation
# =============================================================================


def test_hoenigswald_unconditioned_split_lint_fires_on_backwards_split_and_skips_clean_laws() -> None:
    """Unconditioned y > x causing >= 3 clashes against unchanged y triggers warning;
    clean laws and feeding chains do not false-positive."""
    taxa = ("L01", "L02", "L03")
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    root_forms: dict[str, tuple[str, ...]] = {}
    # 5 words where L01 retains ɕ, and 3 words where L01 has tɕ (overlapping # _ a / # _ i contexts!)
    for i, v in enumerate(("a", "i", "u", "a", "i")):
        cid = f"KEEP_{i}"
        root_forms[cid] = ("ɕ", v, "n")
        concepts[cid] = {t: ("ɕ", v, "n") for t in taxa}
    for i, v in enumerate(("a", "i", "u")):
        cid = f"AFF_{i}"
        root_forms[cid] = ("ɕ", v, "m")
        concepts[cid] = {
            "L01": ("tɕ", v, "m"),
            "L02": ("ɕ", v, "m"),
            "L03": ("ɕ", v, "m"),
        }

    ws = _make_ws("hoenigswald_lint_test", taxa, concepts)
    _commit_proto(ws, "Root", root_forms)
    _set_branch_rules(
        ws,
        "Root->L01",
        (
            OrderedSoundRule(
                rule_id="r_bad",
                operation="substitute",
                dsl="ɕ > tɕ",
                rationale="Backwards unconditioned affrication split.",
            ),
        ),
    )
    res_bad = verify_branch_derivation(ws, "Root", "L01")
    hoen_warns = [
        a for a in res_bad.advisories if a.startswith("hoenigswald_unconditioned_split_warning:")
    ]
    assert len(hoen_warns) == 1
    assert "r_bad" in hoen_warns[0]
    assert "ɕ>tɕ" in hoen_warns[0]
    assert "5 clashes vs 3 helped" in hoen_warns[0]

    # Clean feeding chain p > f >> f > h must NOT trigger Hoenigswald warning!
    clean_concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    clean_root: dict[str, tuple[str, ...]] = {}
    for i, v in enumerate(("a", "i", "u", "e", "o", "a")):
        cid = f"CLN_{i}"
        clean_root[cid] = ("p", v, "n")
        clean_concepts[cid] = {
            "L01": ("h", v, "n"),
            "L02": ("p", v, "n"),
            "L03": ("p", v, "n"),
        }
    ws_clean = _make_ws("hoenigswald_clean_chain", taxa, clean_concepts)
    _commit_proto(ws_clean, "Root", clean_root)
    _set_branch_rules(
        ws_clean,
        "Root->L01",
        (
            OrderedSoundRule(
                rule_id="r1",
                operation="substitute",
                dsl="p > f",
                rationale="Lenition step 1.",
            ),
            OrderedSoundRule(
                rule_id="r2",
                operation="substitute",
                dsl="f > h",
                rationale="Debuccalization step 2.",
            ),
        ),
    )
    res_clean = verify_branch_derivation(ws_clean, "Root", "L01")
    assert not any(
        a.startswith("hoenigswald_unconditioned_split_warning:") for a in res_clean.advisories
    )


# =============================================================================
# 3. Actionable REGISTROGENESIS_ONSET Advisory in verify_branch_derivation
# =============================================================================


def test_registrogenesis_advisory_recovers_parent_tone_across_merger_and_toneless_split() -> None:
    """Advisory inspects parent_tone (bypassing irreversible r1/r2 mergers), detects
    SONORANT_REGISTER=low split including toneless Ø, and emits an executable template."""
    taxa = ("L01", "L02", "L03")
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    root_forms: dict[str, tuple[str, ...]] = {}

    # H-register onsets (voiceless + zero onset): ⁵¹->³⁵, ³⁵->⁴⁴, Ø->⁴⁴
    # L-register onsets (voiced sonorants): ⁵¹->²², ³⁵->³¹, Ø->²²
    h_onsets = [("p",), ("t",), ("k",), ("s",), ("f",), ()]
    l_onsets = [("m",), ("n",), ("l",), ("w",), ("j",), ("ŋ",)]
    idx = 0
    for pt, h_out, l_out in (("⁵¹", "³⁵", "²²"), ("³⁵", "⁴⁴", "³¹"), ("Ø", "⁴⁴", "²²")):
        for ons in h_onsets:
            idx += 1
            cid = f"C{idx:02d}"
            p_seg = (*ons, "a") if pt == "Ø" else (*ons, "a", pt)
            c_seg = (*ons, "a", h_out)
            root_forms[cid] = p_seg
            concepts[cid] = {"L01": c_seg, "L02": p_seg, "L03": p_seg}
        for ons in l_onsets:
            idx += 1
            cid = f"C{idx:02d}"
            p_seg = (*ons, "a") if pt == "Ø" else (*ons, "a", pt)
            c_seg = (*ons, "a", l_out)
            root_forms[cid] = p_seg
            concepts[cid] = {"L01": c_seg, "L02": p_seg, "L03": p_seg}

    ws = _make_ws("reg_low_merger_test", taxa, concepts)
    _commit_proto(ws, "Root", root_forms)
    # Author irreversible unconditional tone merger r1, r2 collapsing ⁵¹ & ³⁵ -> ²²!
    _set_branch_rules(
        ws,
        "Root->L01",
        (
            OrderedSoundRule(
                rule_id="r1",
                operation="substitute",
                dsl="⁵¹ > ²²",
                tier="tone",
                rationale="Naive unconditional tone rule 1.",
            ),
            OrderedSoundRule(
                rule_id="r2",
                operation="substitute",
                dsl="³⁵ > ²²",
                tier="tone",
                rationale="Naive unconditional tone rule 2.",
            ),
        ),
    )

    res = verify_branch_derivation(ws, "Root", "L01")
    hints = [a for a in res.advisories if a.startswith("onset_conditioned_tone_split_hint:")]
    assert len(hints) == 1
    hint = hints[0]
    assert "SONORANT_REGISTER:=high" not in hint
    assert "Ø>⁴⁴" in hint and "Ø>²²" in hint
    assert "r1" in hint and "r2" in hint
    assert "no-op" in hint

    m_tpl = re.search(r"`(REGISTROGENESIS_ONSET: [^`]+)`", hint)
    assert m_tpl is not None
    tpl_dsl = m_tpl.group(1)

    # Verify ForwardRuleEngine executes the emitted template to 100% exact match!
    _set_branch_rules(
        ws,
        "Root->L01",
        (
            OrderedSoundRule(
                rule_id="r_reg",
                operation="registrogenesis_onset",
                dsl=tpl_dsl,
                tier="tone",
                rationale="Replace r1/r2 with suggested REGISTROGENESIS_ONSET.",
            ),
        ),
    )
    res_after = verify_branch_derivation(ws, "Root", "L01")
    assert res_after.exact_match_rate == pytest.approx(1.0)
    assert res_after.tone_only_residual_count == 0


def test_registrogenesis_advisory_sonorant_high_pre_devoicing_and_upstream_ancestor_note() -> None:
    """Case A: SONORANT_REGISTER:=high fires BEFORE devoicing rule is authored (matching ±voice).
    Case B: When parent has 0 voiced obstruents but grandparent has voiced obstruents, mentions ancestor."""
    taxa = ("L01", "L02", "L03")

    # Case A: vd_obs {b, d} -> devoiced {p, t} + L (²¹); vl_obs + sonorants -> H (⁵⁵)
    concepts_a: dict[str, dict[str, tuple[str, ...]]] = {}
    root_a: dict[str, tuple[str, ...]] = {}
    vd_items = [("b", "p"), ("b", "p"), ("b", "p"), ("d", "t"), ("d", "t"), ("d", "t")]
    h_items = ["p", "t", "k", "m", "n", "l", "w", "j"]
    idx = 0
    for src_c, dst_c in vd_items:
        idx += 1
        cid = f"V{idx:02d}"
        root_a[cid] = (src_c, "a", "³³")
        concepts_a[cid] = {
            "L01": (dst_c, "a", "²¹"),
            "L02": (src_c, "a", "³³"),
            "L03": (src_c, "a", "³³"),
        }
    for ons in h_items:
        idx += 1
        cid = f"H{idx:02d}"
        root_a[cid] = (ons, "a", "³³")
        concepts_a[cid] = {
            "L01": (ons, "a", "⁵⁵"),
            "L02": (ons, "a", "³³"),
            "L03": (ons, "a", "³³"),
        }

    ws_a = _make_ws("reg_high_pre_devoice", taxa, concepts_a)
    _commit_proto(ws_a, "Root", root_a)
    # Zero rules authored yet (voiced obstruents fail segmentally, NOT tone-only!)
    res_a = verify_branch_derivation(ws_a, "Root", "L01")
    hints_a = [a for a in res_a.advisories if a.startswith("onset_conditioned_tone_split_hint:")]
    assert len(hints_a) == 1
    assert "SONORANT_REGISTER:=high" in hints_a[0]
    m_tpl_a = re.search(r"`(REGISTROGENESIS_ONSET: [^`]+)`", hints_a[0])
    assert m_tpl_a is not None
    # Executing the emitted template devoicing {b, d} > {p, t} + SONORANT_REGISTER:=high gives 100%!
    _set_branch_rules(
        ws_a,
        "Root->L01",
        (
            OrderedSoundRule(
                rule_id="r_reg_high",
                operation="registrogenesis_onset",
                dsl=m_tpl_a.group(1),
                tier="tone",
                rationale="Apply suggested high-sonorant registrogenesis rule.",
            ),
        ),
    )
    res_a_after = verify_branch_derivation(ws_a, "Root", "L01")
    assert res_a_after.exact_match_rate == pytest.approx(1.0)

    # Case B: Grandparent Root retains voiced obstruents while Proto_Mid has 0 voiced obstruents
    concepts_b: dict[str, dict[str, tuple[str, ...]]] = {}
    root_b: dict[str, tuple[str, ...]] = {}
    mid_b: dict[str, tuple[str, ...]] = {}
    h_ons = ["p", "t", "k", "s", "f", "p"]
    l_ons = ["m", "n", "l", "w", "j", "ŋ"]
    for i, ons in enumerate(h_ons):
        cid = f"UH{i:02d}"
        # Root had voiced obstruents on first 3 items, devoiced upstream to Proto_Mid!
        root_b[cid] = (("b", "a", "⁵¹") if i < 3 else (ons, "a", "⁵¹"))
        mid_b[cid] = (ons, "a", "⁵¹")
        concepts_b[cid] = {
            "L01": (ons, "a", "³⁵"),
            "L02": (ons, "a", "⁵¹"),
            "L03": root_b[cid],
        }
    for i, ons in enumerate(l_ons):
        cid = f"UL{i:02d}"
        root_b[cid] = (ons, "a", "⁵¹")
        mid_b[cid] = (ons, "a", "⁵¹")
        concepts_b[cid] = {
            "L01": (ons, "a", "²²"),
            "L02": (ons, "a", "⁵¹"),
            "L03": (ons, "a", "⁵¹"),
        }
    ws_b = _make_ws("reg_upstream_ancestor", taxa, concepts_b)
    propose_clade(
        ws_b,
        rationale="Group L01 and L02 under Proto_Mid.",
        parent_id="Root",
        children=("L01", "L02"),
        proposed_node_id="Proto_Mid",
    )
    _commit_proto(ws_b, "Root", root_b)
    _commit_proto(ws_b, "Proto_Mid", mid_b)
    res_b = verify_branch_derivation(ws_b, "Proto_Mid", "L01")
    hints_b = [a for a in res_b.advisories if a.startswith("onset_conditioned_tone_split_hint:")]
    assert len(hints_b) == 1
    assert "Ancestor Root retains voiced obstruents" in hints_b[0]


# =============================================================================
# 4. cross_concept_shift Live Event-Key Fix + t = 0 Identical-Surface Exemption
# =============================================================================


def test_cross_concept_shift_live_event_keys_and_t0_identical_surface_exemption() -> None:
    """Verify source_core_concept_id/concept_id key reading, multi-concept root etymon sets,
    tone-aware t=0 identical-surface neutralization, and strict_cross_concept_shift reporting."""
    def _pf(cid: str, ety: str, toks: tuple[str, ...]) -> SynthPhyloProtoForm:
        return SynthPhyloProtoForm(
            form_id=f"PF_N00_{cid}",
            node_id="N00",
            concept_id=cid,
            tokens=toks,
            etymon_id=ety,
            morpheme_slices=(
                SynthPhyloMorphemeSlice(
                    morph_id=f"M_{cid}",
                    etymon_id=ety,
                    start_index=1,
                    end_index=len(toks),
                    tokens=toks,
                ),
            ),
        )

    proto_forms = (
        # Pair 1: t=0 identical surface ('a', 'j'), distinct etyma, ZERO shift event -> NEUTRALIZED!
        _pf("CONCEPT_001", "ETY_001", ("a", "j")),
        _pf("CONCEPT_002", "ETY_002", ("a", "j")),
        # Pair 2: tonal minimal pair differing ONLY in Chao tone -> NOT neutralized (fair FP if predicted!)
        _pf("CONCEPT_003", "ETY_003", ("tʂ", "ʊ", "ŋ", "⁵¹")),
        _pf("CONCEPT_004", "ETY_004", ("tʂ", "ʊ", "ŋ", "²¹⁴")),
        # Pair 3: t=0 identical surface ('m', 'a') WITH post-t=0 live core_colex_shift event -> KEPT as TRUE shift!
        _pf("CONCEPT_005", "ETY_005", ("m", "a")),
        _pf("CONCEPT_006", "ETY_006", ("m", "a")),
        # Pair 4: t=0 shared etymon ETY_SHARED with distinct surfaces -> multi-concept root_etymon_to_root_concepts!
        _pf("CONCEPT_007", "ETY_SHARED", ("k", "a")),
        _pf("CONCEPT_008", "ETY_SHARED", ("k", "a", "n")),
    )

    leaf_ids = ("L01", "L02", "L03", "L04")
    forms_loans: list[SynthPhyloFormLoanTruthRow] = []
    cognates: list[SynthPhyloCognateTruthRow] = []
    for lid in leaf_ids:
        for pf in proto_forms:
            fid = f"F_{lid}_{pf.concept_id}_01"
            # Post-t=0 shift copied ETY_005 into CONCEPT_006 on L01
            et = "ETY_005" if (lid == "L01" and pf.concept_id == "CONCEPT_006") else pf.etymon_id
            forms_loans.append(
                SynthPhyloFormLoanTruthRow(
                    form_id=fid,
                    raw_form_id=fid,
                    language_id=lid,
                    raw_language_id=lid,
                    parameter_id=pf.concept_id,
                    segments=pf.tokens,
                )
            )
            cognates.append(
                SynthPhyloCognateTruthRow(
                    row_id=f"COG_{fid}",
                    form_id=fid,
                    raw_form_id=fid,
                    cognateset_id=et,
                    raw_etymon_id=et,
                    segment_slice=f"1:{len(pf.tokens)}",
                )
            )

    # Live SynthPhylo semantic_shift event using source_core_concept_id + concept_id!
    live_shift_event = SynthPhyloSimulationEvent(
        event_id="EVT_COLEX_1",
        branch_id="N00->L01",
        step_order=0,
        time_from_root_ky=0.5,
        event_kind="semantic_shift",
        affected_concept_ids=("CONCEPT_006",),
        details={
            "mechanism": "core_colex_shift",
            "source_core_concept_id": "CONCEPT_005",
            "concept_id": "CONCEPT_006",
        },
    )

    truth = SynthPhyloTruthBundle(
        bundle_root="/tmp/mock_shift_bundle",
        truth_dir="/tmp/mock_shift_bundle/truth",
        family_id="SYNTH_SHIFT_TEST",
        tree_newick="((L01,L02)N01,(L03,L04)N02)N00;",
        proto_lexicons=SynthPhyloProtoLexicons(
            schema_version="synthphylo-truth-v1.1",
            family_id="SYNTH_SHIFT_TEST",
            dataset_id="SYNTH_SHIFT_TEST",
            root_node_id="N00",
            newick="((L01,L02)N01,(L03,L04)N02)N00;",
            proto_forms=proto_forms,
            blind_leaf_id_map={l: l for l in leaf_ids},
        ),
        branch_rules=SynthPhyloBranchRulesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id="SYNTH_SHIFT_TEST",
            rules=(),
        ),
        events=SynthPhyloEventsFile(
            schema_version="synthphylo-truth-v1.1",
            family_id="SYNTH_SHIFT_TEST",
            events=(live_shift_event,),
        ),
        derivation_traces=SynthPhyloDerivationTracesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id="SYNTH_SHIFT_TEST",
            edges=(),
        ),
        cldf_truth=SynthPhyloCldfTruth(
            cognates=tuple(cognates),
            forms_loans=tuple(forms_loans),
        ),
    )

    submission = SynthPhyloRunSubmission(
        dataset_id="SYNTH_SHIFT_TEST",
        inferred_newick="((L01,L02)C1,(L03,L04)C2)Root;",
        semantic_shifts=(
            # Neutralized t=0 identical homophone (dropped from primary FP, kept as strict FP!)
            InferredSemanticShift(
                source_concept_id="CONCEPT_001",
                target_concept_id="CONCEPT_002",
                root_concept_candidates=("CONCEPT_001",),
            ),
            # Tonal minimal pair (NOT t=0 identical -> stays FP in BOTH primary & strict!)
            InferredSemanticShift(
                source_concept_id="CONCEPT_003",
                target_concept_id="CONCEPT_004",
                root_concept_candidates=("CONCEPT_003",),
            ),
            # True post-t=0 core_colex_shift (TP in BOTH primary & strict!)
            InferredSemanticShift(
                source_concept_id="CONCEPT_005",
                target_concept_id="CONCEPT_006",
                root_concept_candidates=("CONCEPT_005",),
            ),
            # Shared-etymon pair picking CONCEPT_007 (which old dict[str,str] would have overwritten with CONCEPT_008!)
            InferredSemanticShift(
                source_concept_id="CONCEPT_007",
                target_concept_id="CONCEPT_008",
                root_concept_candidates=("CONCEPT_007",),
            ),
        ),
    )

    rep = evaluate_synthphylo_reconstruction(truth, submission)
    cmo = rep.cognacy_morphology_orthography
    assert cmo.neutral_t0_identical_pair_count == 1
    # Primary: 2 TP (005-006, 007-008), 1 FP (tonal minimal pair 003-004), 0 FN
    assert cmo.cross_concept_shift.true_positives == 2
    assert cmo.cross_concept_shift.false_positives == 1
    assert cmo.cross_concept_shift.false_negatives == 0
    # Strict: 2 TP, 2 FP (001-002 + 003-004), 0 FN
    assert cmo.strict_cross_concept_shift is not None
    assert cmo.strict_cross_concept_shift.true_positives == 2
    assert cmo.strict_cross_concept_shift.false_positives == 2
    assert cmo.strict_cross_concept_shift.false_negatives == 0
    # Both root concepts of ETY_SHARED preserved -> 100% root_concept_candidate_recall!
    assert cmo.root_concept_candidate_recall == pytest.approx(1.0)


# =============================================================================
# 5. Live Empirical Replay Verification on Real-Proto Bundles
# =============================================================================


@pytest.mark.skipif(
    not (RP3_DIR.exists() and RP1_DIR.exists()),
    reason="Real-proto benchmark bundles not present on disk.",
)
def test_empirical_rp3_ranks_true_n02_first_and_english_n01_stays_positive() -> None:
    """SYNTH_RP3_8L ranks true N02={L02,L04,L05,L06} #1 with exact 1-for-1 parity,
    and REAL_PROTO_1_ENGLISH_8L true N01={L02,L06,L08} stays strictly positive."""
    wl_rp3 = load_synthphylo_solver_input(RP3_DIR)
    ws_rp3 = FamilyWorkspace(wl_rp3)
    flat_rp3 = run_clade_consistency(ws_rp3, node_id="Root")
    top1 = flat_rp3["alternative_clade_suggestions"][0]
    assert top1["candidate_clade"] == ["L02", "L04", "L05", "L06"]

    propose_clade(
        ws_rp3,
        rationale="Replay true N02 on SYNTH_RP3_8L.",
        parent_id="Root",
        children=("L02", "L04", "L05", "L06"),
        proposed_node_id="N02",
    )
    aud_n02 = run_clade_consistency(ws_rp3, node_id="N02")
    assert aud_n02["net_weighted_score"] == top1["net_weighted_score"]

    wl_en = load_synthphylo_solver_input(RP1_DIR)
    ws_en = FamilyWorkspace(wl_en)
    flat_en = run_clade_consistency(ws_en, node_id="Root")
    n01_cand = next(
        a
        for a in flat_en["alternative_clade_suggestions"]
        if a["candidate_clade"] == ["L02", "L06", "L08"]
    )
    assert n01_cand["net_weighted_score"] > 0.0


@pytest.mark.skipif(
    not (RUN3_DIR / "checkpoint.json").exists(),
    reason="run3_real_proto_mandarin_8l checkpoint not present on disk.",
)
def test_empirical_run3_mandarin_verifier_hoenigswald_and_registrogenesis_replay() -> None:
    """Replay on run3_real_proto_mandarin_8l fires Hoenigswald lint on Proto_East->Proto_645
    and actionable REGISTROGENESIS_ONSET hint on Proto_East->L02 boosting exact matches."""
    cp = FamilyCheckpoint.model_validate_json(
        (RUN3_DIR / "checkpoint.json").read_text(encoding="utf-8")
    )
    ss = cp.workspace_session
    assert ss is not None
    ws = FamilyWorkspace.from_checkpoint_state(
        ss.wordlist_input,
        latest_snapshot=ss.latest_snapshot,
        delta_journal=ss.delta_journal,
        id_counters=ss.id_counters,
        stored_node_hypotheses=ss.stored_node_hypotheses,
        units_v3_id_maps=ss.units_v3_id_maps,
    )

    v_645 = verify_branch_derivation(ws, "Proto_East", "Proto_645")
    assert any(
        a.startswith("hoenigswald_unconditioned_split_warning:") and "r7" in a
        for a in v_645.advisories
    )

    v_l02 = verify_branch_derivation(ws, "Proto_East", "L02")
    hints = [a for a in v_l02.advisories if a.startswith("onset_conditioned_tone_split_hint:")]
    assert len(hints) == 1
    m_tpl = re.search(r"`(REGISTROGENESIS_ONSET: [^`]+)`", hints[0])
    assert m_tpl is not None
    tpl_dsl = m_tpl.group(1)
    assert ForwardRuleEngine().parse(tpl_dsl, operation="registrogenesis_onset", rule_id="r_reg")

    old_rules = ws.current_snapshot.branch_rules["Proto_East->L02"]
    new_rules = tuple(r for r in old_rules if r.rule_id not in {"r71", "r72", "r73"}) + (
        OrderedSoundRule(
            rule_id="r_reg",
            operation="registrogenesis_onset",
            dsl=tpl_dsl,
            tier="tone",
            rationale="Apply suggested REGISTROGENESIS_ONSET template.",
        ),
    )
    _set_branch_rules(ws, "Proto_East->L02", new_rules)
    v_l02_after = verify_branch_derivation(ws, "Proto_East", "L02")
    assert v_l02_after.exact_match_count >= v_l02.exact_match_count + 15
    assert v_l02_after.tone_only_residual_count <= v_l02.tone_only_residual_count - 15


@pytest.mark.skipif(
    not all(
        (d / "synthphylo_submission.json").exists() for d in (RUN1_DIR, RUN2_DIR, RUN3_DIR)
    ),
    reason="Real-proto run submissions not present on disk.",
)
def test_empirical_real_proto_runs_cross_concept_shift_neutral_counts() -> None:
    """English=2 (I/EYE, FIR/FUR), Turkish=2 (MONTH/MOON, GET/BUY), Mandarin=1 (重/种)."""
    expected = (
        (RP1_DIR, RUN1_DIR, 2),
        (RP2_DIR, RUN2_DIR, 2),
        (RP3_DIR, RUN3_DIR, 1),
    )
    for bdir, rdir, exp_neutral in expected:
        truth = load_synthphylo_truth_bundle(bdir)
        sub = SynthPhyloRunSubmission.model_validate_json(
            (rdir / "synthphylo_submission.json").read_text(encoding="utf-8")
        )
        rep = evaluate_synthphylo_reconstruction(truth, sub)
        cmo = rep.cognacy_morphology_orthography
        assert cmo.neutral_t0_identical_pair_count == exp_neutral
        assert cmo.strict_cross_concept_shift is not None
