"""Comprehensive unit and integration tests for native SynthPhylo v1 bundle ingestion."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import unicodedata

import pycldf
import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.tools.inventory_evidence import node_inventory
from cognate_reconstruction.agent.tools.proto_assembly import assemble_node
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.units import (
    concept_unit_components,
    source_analyses,
)
from cognate_reconstruction.evaluation.critic import audit_run_directory
from cognate_reconstruction.evaluation.diagnostics import (
    summarize_target_suprasegmental_stripped,
)
from cognate_reconstruction.evaluation.forward import (
    compute_corpus_contrast_equivalence,
)
from cognate_reconstruction.evaluation.run import (
    evaluate_run,
    evaluate_run_diagnostics,
)
from cognate_reconstruction.ingestion import (
    CLDFIngestionError,
    DEFAULT_K_MAX_ALTERNATIVES,
    DEFAULT_SYNTHPHYLO_REGIME,
    DEFAULT_SYNTHPHYLO_VIEW,
    compute_cldf_directory_sha256,
    ingest_payload,
    load_cldf_dataset,
    load_synthphylo_bundle,
    verify_workbench_payload_parity,
)
from cognate_reconstruction.rules.parser import parse_environment, parse_rule
from cognate_reconstruction.schemas.historical import (
    GoldEvidenceKind,
    HistoricalFormRole,
    TargetValidity,
)
from cognate_reconstruction.schemas.ingestion import TreeOrigin, WorkbenchPayload
from cognate_reconstruction.schemas.inventory import (
    CorrespondenceCommitment,
    ProtoInventorySpec,
    ResiduePolicy,
)
from cognate_reconstruction.schemas.lexicon import (
    CognateMembershipInterpretation,
    CognateMembershipScope,
)
from cognate_reconstruction.schemas.phoneme_classes import PhonemeClassRegistry
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
    NodeEvidence,
)
from cognate_reconstruction.traversal import RuleBasedReconstructor, TreeTraverser
from cognate_reconstruction.traversal.beam import BeamPolicy
from cognate_reconstruction.tree import assign_node_ids, parse_newick, postorder_groups


SEGMENT_SLICE_PROPERTY_URL = "http://cldf.clld.org/v1.0/terms.rdf#segmentSlice"


def _write_synthphylo_bundle(
    bundle_root: Path,
    *,
    family_id: str = "SYNTH_TEST_001",
    blind_mode: bool = True,
    expose_loans: bool = True,
    include_workbench_payload: bool = True,
    include_oracle: bool = True,
    include_phoneme_classes: bool = True,
    include_truth: bool = True,
    k_max_alternatives: int = 3,
    extra_manifest_fields: dict[str, object] | None = None,
    t02_newick: str | None = None,
) -> Path:
    """Write a complete, standalone SynthPhylo v1 bundle fixture using pycldf + JSON."""
    bundle_root.mkdir(parents=True, exist_ok=True)
    cldf_dir = bundle_root / "cldf"
    cldf_dir.mkdir(parents=True, exist_ok=True)

    # 4 leaves under 3 internal nodes: ((L01,L02)N01,(L03,L04)N02)N00;
    bare_newick = "((L01:1.0,L02:1.0)N01:1.0,(L03:1.0,L04:1.0)N02:1.0)N00;"
    scoped_newick = (
        f"(('{family_id}:L01':1.0,'{family_id}:L02':1.0)'{family_id}:N01':1.0,"
        f"('{family_id}:L03':1.0,'{family_id}:L04':1.0)'{family_id}:N02':1.0)'{family_id}:N00';"
    )

    raw_to_blind_cog = {
        "ETY_001": "COG_0001",
        "ETY_002_A": "COG_0002",
        "ETY_002_B": "COG_0003",
        "ETY_002_PRE": "COG_0004",
        "ETY_003_A": "COG_0005",
        "ETY_003_B": "COG_0006",
        "ETY_004_WEST": "COG_0007",
        "ETY_004_EAST": "COG_0008",
        "ETY_005_NATIVE": "COG_0009",
        "ETY_005_LOAN": "COG_0010",
    }
    blind_to_raw_cog = {v: k for k, v in raw_to_blind_cog.items()}

    def _cog(raw_id: str) -> str:
        return raw_to_blind_cog[raw_id] if blind_mode else raw_id

    # Deliberately include an NFD sequence ("e\u0301") in one leaf token to verify NFC normalization.
    nfd_e_acute = "e\u0301"
    nfc_e_acute = unicodedata.normalize("NFC", nfd_e_acute)
    assert nfd_e_acute != nfc_e_acute

    # Each form entry: (form_id, lang, concept, tokens, [(slice_1based, raw_etymon, doubt)], is_loan)
    leaf_specs: list[tuple[str, str, str, list[str], list[tuple[str, str, bool]], bool]] = [
        # CONCEPT_001: simple tonal cognate with superscript Chao tone + NFD->NFC vowel
        ("F_L01_C01_01", "L01", "CONCEPT_001", ["p", nfd_e_acute, "⁵⁵"], [("1:3", "ETY_001", False)], False),
        ("F_L02_C01_01", "L02", "CONCEPT_001", ["b", nfc_e_acute, "⁵⁵"], [("1:3", "ETY_001", False)], False),
        ("F_L03_C01_01", "L03", "CONCEPT_001", ["p", nfc_e_acute, "⁵⁵"], [("1:3", "ETY_001", False)], False),
        ("F_L04_C01_01", "L04", "CONCEPT_001", ["p", nfc_e_acute, "³³"], [("1:3", "ETY_001", False)], False),
        # CONCEPT_002: compound with '+' / '-' boundaries + single-witness peripheral prefix on L01
        (
            "F_L01_C02_01",
            "L01",
            "CONCEPT_002",
            ["m", "i", "+", "k", "a", "-", "t", "a"],
            [("1:2", "ETY_002_PRE", False), ("4:5", "ETY_002_A", False), ("7:8", "ETY_002_B", False)],
            False,
        ),
        (
            "F_L02_C02_01",
            "L02",
            "CONCEPT_002",
            ["k", "a", "-", "t", "a"],
            [("1:2", "ETY_002_A", False), ("4:5", "ETY_002_B", False)],
            False,
        ),
        (
            "F_L03_C02_01",
            "L03",
            "CONCEPT_002",
            ["k", "a", "-", "d", "a"],
            [("1:2", "ETY_002_A", False), ("4:5", "ETY_002_B", False)],
            False,
        ),
        (
            "F_L04_C02_01",
            "L04",
            "CONCEPT_002",
            ["k", "a", "-", "t", "a"],
            [("1:2", "ETY_002_A", False), ("4:5", "ETY_002_B", False)],
            False,
        ),
        # CONCEPT_003: fused multi-morpheme compound (no '+' boundary, two contiguous slices 1:3 and 4:6)
        (
            "F_L01_C03_01",
            "L01",
            "CONCEPT_003",
            ["k", "a", "p", "b", "a", "d"],
            [("1:3", "ETY_003_A", False), ("4:6", "ETY_003_B", False)],
            False,
        ),
        (
            "F_L02_C03_01",
            "L02",
            "CONCEPT_003",
            ["g", "a", "p", "b", "a", "d"],
            [("1:3", "ETY_003_A", False), ("4:6", "ETY_003_B", False)],
            False,
        ),
        (
            "F_L03_C03_01",
            "L03",
            "CONCEPT_003",
            ["k", "a", "p", "b", "a", "t"],
            [("1:3", "ETY_003_A", False), ("4:6", "ETY_003_B", False)],
            False,
        ),
        (
            "F_L04_C03_01",
            "L04",
            "CONCEPT_003",
            ["k", "a", "p", "b", "a", "d"],
            [("1:3", "ETY_003_A", False), ("4:6", "ETY_003_B", False)],
            False,
        ),
        # CONCEPT_004: split cognate concept (WEST etymon in N01 vs EAST etymon in N02) for P0 components
        ("F_L01_C04_01", "L01", "CONCEPT_004", ["s", "a", "l"], [("1:3", "ETY_004_WEST", False)], False),
        ("F_L02_C04_01", "L02", "CONCEPT_004", ["s", "a", "r"], [("1:3", "ETY_004_WEST", False)], False),
        ("F_L03_C04_01", "L03", "CONCEPT_004", ["m", "u", "n"], [("1:3", "ETY_004_EAST", False)], False),
        ("F_L04_C04_01", "L04", "CONCEPT_004", ["m", "o", "n"], [("1:3", "ETY_004_EAST", False)], False),
        # CONCEPT_005: flagged loan form in L02
        ("F_L01_C05_01", "L01", "CONCEPT_005", ["t", "i", "k"], [("1:3", "ETY_005_NATIVE", False)], False),
        ("F_L02_C05_01", "L02", "CONCEPT_005", ["z", "o", "g"], [("1:3", "ETY_005_LOAN", True)], True),
        ("F_L03_C05_01", "L03", "CONCEPT_005", ["t", "i", "k"], [("1:3", "ETY_005_NATIVE", False)], False),
        ("F_L04_C05_01", "L04", "CONCEPT_005", ["t", "i", "g"], [("1:3", "ETY_005_NATIVE", False)], False),
    ]

    leaf_specs.sort(key=lambda item: (item[1], item[2], item[0]))

    ds = pycldf.Wordlist.in_dir(cldf_dir)
    ds.properties["dc:identifier"] = family_id
    ds.add_component("LanguageTable")
    ds.remove_columns("LanguageTable", "Latitude", "Longitude", "ISO639P3code")
    ds.add_component("ParameterTable")
    ds.remove_columns("ParameterTable", "Description", "ColumnSpec")
    ds.add_columns("FormTable", {"name": "Loan", "datatype": "boolean"})
    ds.add_component("CognateTable")
    ds.add_columns("CognateTable", {"name": "Doubt", "datatype": "boolean"})
    ds.add_table(
        "trees.csv",
        {"name": "ID", "datatype": "string", "required": True},
        {"name": "Name", "datatype": "string", "required": True},
        {"name": "Description", "datatype": "string", "required": False},
        {"name": "Newick", "datatype": "string", "required": True},
        primaryKey="ID",
    )

    languages = [
        {"ID": lid, "Name": lid, "Macroarea": "", "Glottocode": ""}
        for lid in ("L01", "L02", "L03", "L04")
    ]
    concepts = [
        {"ID": cid, "Name": cid}
        for cid in sorted({spec[2] for spec in leaf_specs})
    ]
    form_rows: list[dict[str, object]] = []
    cog_rows: list[dict[str, object]] = []
    for fid, lid, cid, tokens, slices, is_loan in leaf_specs:
        surface = "".join(t for t in tokens if t not in {"+", "-"})
        form_rows.append(
            {
                "ID": fid,
                "Language_ID": lid,
                "Parameter_ID": cid,
                "Form": unicodedata.normalize("NFC", surface),
                "Segments": tokens,
                "Loan": bool(is_loan) if expose_loans else False,
                "Comment": "",
                "Source": [],
            }
        )
        for slice_idx, (sl_spec, raw_ety, doubt) in enumerate(slices, start=1):
            cog_rows.append(
                {
                    "ID": f"COG_{fid}_{slice_idx:02d}",
                    "Form_ID": fid,
                    "Cognateset_ID": _cog(raw_ety),
                    "Segment_Slice": [sl_spec],
                    "Alignment": [],
                    "Doubt": doubt,
                    "Source": [],
                }
            )

    tree_rows: list[dict[str, str]] = [
        {
            "ID": "T01",
            "Name": family_id,
            "Description": "Synthetic rooted tree",
            "Newick": bare_newick,
        }
    ]
    if t02_newick is not None:
        tree_rows.append(
            {
                "ID": "T02",
                "Name": f"{family_id}_effective",
                "Description": "Synthetic rooted tree with effective clock-scaled branch lengths",
                "Newick": t02_newick,
            }
        )

    ds.write(
        LanguageTable=languages,
        ParameterTable=concepts,
        FormTable=form_rows,
        CognateTable=cog_rows,
        **{"trees.csv": tree_rows},
    )

    (bundle_root / "tree.nwk").write_text(bare_newick + "\n", encoding="utf-8")
    (bundle_root / "tree_dataset_scoped.nwk").write_text(
        scoped_newick + "\n", encoding="utf-8"
    )

    if include_phoneme_classes:
        phoneme_classes_payload = {
            "schema_version": "phoneme-classes-v1",
            "family_id": family_id,
            "classes": [
                {
                    "class_id": "VOICELESS_STOP",
                    "features": ["-voice", "-continuant"],
                    "members": ["k", "p", "t"],
                    "scope_node_ids": [],
                    "description": "Family-wide voiceless stops",
                },
                {
                    "class_id": "VOICED_STOP",
                    "features": ["+voice", "-continuant"],
                    "members": ["b", "d", "g"],
                    "scope_node_ids": [f"{family_id}:N00", f"{family_id}:N01"],
                    "description": "Scoped voiced stops",
                },
            ],
            "phonemes": [
                {
                    "token": nfc_e_acute,
                    "classes": ["FRONT_VOWEL"],
                    "features": ["+syllabic", "+front"],
                    "scope_node_ids": [],
                },
                {
                    "token": "i",
                    "classes": ["FRONT_VOWEL"],
                    "features": ["+syllabic", "+front", "+high"],
                    "scope_node_ids": [],
                },
            ],
        }
        (bundle_root / "phoneme_classes.json").write_text(
            json.dumps(phoneme_classes_payload, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )

    proto_forms_data = [
        # Root N00: validated CONCEPT_001, validated CONCEPT_002, underdetermined fused CONCEPT_003
        {
            "form_id": "PF_N00_C01",
            "node_id": "N00",
            "concept_id": "CONCEPT_001",
            "cell_id": "citation",
            "tokens": ["p", nfc_e_acute, "⁵⁵"],
            "morpheme_slices": [
                {
                    "morph_id": "M1",
                    "etymon_id": "ETY_001",
                    "role": "root",
                    "start_index": 1,
                    "end_index": 3,
                    "tokens": ["p", nfc_e_acute, "⁵⁵"],
                }
            ],
            "etymon_id": "ETY_001",
            "gold_evidence_kind": "synthetic",
            "validity_by_view": [
                {
                    "regime": DEFAULT_SYNTHPHYLO_REGIME,
                    "view": DEFAULT_SYNTHPHYLO_VIEW,
                    "validity": "validated_target",
                    "note": None,
                    "tie_alternatives": [],
                }
            ],
        },
        {
            "form_id": "PF_N00_C02",
            "node_id": "N00",
            "concept_id": "CONCEPT_002",
            "cell_id": "citation",
            "tokens": ["k", "a", "-", "t", "a"],
            "morpheme_slices": [
                {
                    "morph_id": "M1",
                    "etymon_id": "ETY_002_A",
                    "role": "root",
                    "start_index": 1,
                    "end_index": 2,
                    "tokens": ["k", "a"],
                },
                {
                    "morph_id": "M2",
                    "etymon_id": "ETY_002_B",
                    "role": "suffix",
                    "start_index": 4,
                    "end_index": 5,
                    "tokens": ["t", "a"],
                },
            ],
            "etymon_id": "ETY_002_A",
            "gold_evidence_kind": "synthetic",
            "validity_by_view": [
                {
                    "regime": DEFAULT_SYNTHPHYLO_REGIME,
                    "view": DEFAULT_SYNTHPHYLO_VIEW,
                    "validity": "validated_target",
                    "note": None,
                    "tie_alternatives": [],
                }
            ],
        },
        {
            "form_id": "PF_N00_C03",
            "node_id": "N00",
            "concept_id": "CONCEPT_003",
            "cell_id": "citation",
            "tokens": ["k", "a", "p", "b", "a", "d"],
            "morpheme_slices": [
                {
                    "morph_id": "M1",
                    "etymon_id": "ETY_003_A",
                    "role": "root",
                    "start_index": 1,
                    "end_index": 3,
                    "tokens": ["k", "a", "p"],
                },
                {
                    "morph_id": "M2",
                    "etymon_id": "ETY_003_B",
                    "role": "root",
                    "start_index": 4,
                    "end_index": 6,
                    "tokens": ["b", "a", "d"],
                },
            ],
            "etymon_id": "ETY_003_A",
            "gold_evidence_kind": "synthetic",
            "validity_by_view": [
                {
                    "regime": DEFAULT_SYNTHPHYLO_REGIME,
                    "view": DEFAULT_SYNTHPHYLO_VIEW,
                    "validity": "underdetermined",
                    "note": "voicing tie on fused compound",
                    "tie_alternatives": [
                        # Duplicate of primary truth (must be deduplicated)
                        ["k", "a", "p", "b", "a", "d"],
                        # Same-length fused alternative (must preserve 2 morpheme slices with doubt=False)
                        ["g", "a", "p", "b", "a", "d"],
                        # Second distinct alternative
                        ["k", "a", "p", "b", "a", "t"],
                        # Third alternative beyond k_max=3 (must be capped)
                        ["g", "a", "p", "b", "a", "t"],
                    ],
                }
            ],
        },
        # Internal node N01: validated CONCEPT_001 + provisional_proxy CONCEPT_005
        {
            "form_id": "PF_N01_C01",
            "node_id": "N01",
            "concept_id": "CONCEPT_001",
            "cell_id": "citation",
            "tokens": ["p", nfc_e_acute, "⁵⁵"],
            "morpheme_slices": [
                {
                    "morph_id": "M1",
                    "etymon_id": "ETY_001",
                    "role": "root",
                    "start_index": 1,
                    "end_index": 3,
                    "tokens": ["p", nfc_e_acute, "⁵⁵"],
                }
            ],
            "etymon_id": "ETY_001",
            "gold_evidence_kind": "synthetic",
            "validity_by_view": [
                {
                    "regime": DEFAULT_SYNTHPHYLO_REGIME,
                    "view": DEFAULT_SYNTHPHYLO_VIEW,
                    "validity": "validated_target",
                    "note": None,
                    "tie_alternatives": [],
                }
            ],
        },
        {
            "form_id": "PF_N01_C05",
            "node_id": "N01",
            "concept_id": "CONCEPT_005",
            "cell_id": "citation",
            "tokens": ["t", "i", "k"],
            "morpheme_slices": [
                {
                    "morph_id": "M1",
                    "etymon_id": "ETY_005_NATIVE",
                    "role": "root",
                    "start_index": 1,
                    "end_index": 3,
                    "tokens": ["t", "i", "k"],
                }
            ],
            "etymon_id": "ETY_005_NATIVE",
            "gold_evidence_kind": "synthetic",
            "validity_by_view": [
                {
                    "regime": DEFAULT_SYNTHPHYLO_REGIME,
                    "view": DEFAULT_SYNTHPHYLO_VIEW,
                    "validity": "provisional_proxy",
                    "note": "partial loan interference",
                    "tie_alternatives": [],
                }
            ],
        },
        # Internal node N02: validated CONCEPT_001
        {
            "form_id": "PF_N02_C01",
            "node_id": "N02",
            "concept_id": "CONCEPT_001",
            "cell_id": "citation",
            "tokens": ["p", nfc_e_acute, "⁵⁵"],
            "morpheme_slices": [
                {
                    "morph_id": "M1",
                    "etymon_id": "ETY_001",
                    "role": "root",
                    "start_index": 1,
                    "end_index": 3,
                    "tokens": ["p", nfc_e_acute, "⁵⁵"],
                }
            ],
            "etymon_id": "ETY_001",
            "gold_evidence_kind": "synthetic",
            "validity_by_view": [
                {
                    "regime": DEFAULT_SYNTHPHYLO_REGIME,
                    "view": DEFAULT_SYNTHPHYLO_VIEW,
                    "validity": "validated_target",
                    "note": None,
                    "tie_alternatives": [],
                }
            ],
        },
    ]

    if include_truth:
        truth_dir = bundle_root / "truth"
        truth_dir.mkdir(parents=True, exist_ok=True)
        proto_payload = {
            "schema_version": "synthphylo-truth-v1",
            "family_id": family_id,
            "dataset_id": family_id,
            "root_node_id": "N00",
            "newick": bare_newick,
            "proto_forms": proto_forms_data,
            "blind_cognateset_map": blind_to_raw_cog if blind_mode else {},
            "blind_form_id_map": {},
        }
        (truth_dir / "proto_lexicons.json").write_text(
            json.dumps(proto_payload, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )

    if include_oracle:
        oracle_payload = {
            "schema_version": "identifiability-oracle-v1",
            "family_id": family_id,
            "dataset_id": family_id,
            "k_max_alternatives": k_max_alternatives,
            "level_i_scope_note": "Level I conditional on true regular cascade.",
            "summaries": [
                {
                    "regime": DEFAULT_SYNTHPHYLO_REGIME,
                    "view": DEFAULT_SYNTHPHYLO_VIEW,
                    "subset": "all_concepts",
                    "num_evaluated": 6,
                    "level_0_etymon_identifiable_rate": 0.8333,
                    "level_i_exact_identifiable_rate": 0.6667,
                    "level_i_up_to_relabel_rate": 0.8333,
                    "level_i_consistent_tie_upper_bound": 0.9167,
                    "level_i_bayes_tie_expectation": 0.8611,
                    "level_ii_sankoff_exact_rate": 0.6667,
                    "level_ii_sankoff_mean_ned": 0.11,
                    "level_ii_loo_ctmc_exact_rate": 0.8333,
                    "level_ii_loo_ctmc_mean_ned": 0.06,
                    "failure_mode_counts": {
                        "identifiable": 4,
                        "pan_clade_merger": 1,
                        "cryptic_loan_masking": 1,
                    },
                }
            ],
            "records": [
                {
                    "node_id": "N00",
                    "concept_id": "CONCEPT_001",
                    "level_0": {
                        "etymon_identifiable": True,
                        "num_competing_etymons": 1,
                        "etymon_tie_probability": 1.0,
                        "parallel_semantic_shift_homoplasy": False,
                        "fully_cognate_across_children": True,
                        "cognate_leaf_fraction": 1.0,
                    },
                    "level_i_by_view": [
                        {
                            "regime": DEFAULT_SYNTHPHYLO_REGIME,
                            "view": DEFAULT_SYNTHPHYLO_VIEW,
                            "candidate_inventory_size": 12,
                            "exact_fiber_size": 1,
                            "consistent_tie_upper_bound": 1.0,
                            "bayes_tie_expectation": 1.0,
                            "dominant_failure_modes": ["identifiable"],
                            "recommended_validity": "validated_target",
                            "validity_note": None,
                        }
                    ],
                    "level_ii_by_view": [
                        {
                            "regime": DEFAULT_SYNTHPHYLO_REGIME,
                            "view": DEFAULT_SYNTHPHYLO_VIEW,
                            "sankoff_exact_match": True,
                            "sankoff_ned": 0.0,
                            "loo_ctmc_exact_match": True,
                            "loo_ctmc_ned": 0.0,
                            "loo_ctmc_posterior_of_truth": 0.99,
                            "bcubed_f1": 1.0,
                        }
                    ],
                },
                {
                    "node_id": "N00",
                    "concept_id": "CONCEPT_003",
                    "level_0": {
                        "etymon_identifiable": True,
                        "num_competing_etymons": 1,
                        "etymon_tie_probability": 1.0,
                        "parallel_semantic_shift_homoplasy": False,
                        "fully_cognate_across_children": True,
                        "cognate_leaf_fraction": 1.0,
                    },
                    "level_i_by_view": [
                        {
                            "regime": DEFAULT_SYNTHPHYLO_REGIME,
                            "view": DEFAULT_SYNTHPHYLO_VIEW,
                            "candidate_inventory_size": 12,
                            "exact_fiber_size": 3,
                            "consistent_tie_upper_bound": 0.75,
                            "bayes_tie_expectation": 0.3333,
                            "dominant_failure_modes": ["pan_clade_merger"],
                            "recommended_validity": "underdetermined",
                            "validity_note": "voicing tie on fused compound",
                        }
                    ],
                    "level_ii_by_view": [
                        {
                            "regime": DEFAULT_SYNTHPHYLO_REGIME,
                            "view": DEFAULT_SYNTHPHYLO_VIEW,
                            "sankoff_exact_match": False,
                            "sankoff_ned": 0.1667,
                            "loo_ctmc_exact_match": True,
                            "loo_ctmc_ned": 0.0,
                            "loo_ctmc_posterior_of_truth": 0.41,
                            "bcubed_f1": 0.88,
                        }
                    ],
                },
            ],
        }
        (bundle_root / "identifiability_oracle.json").write_text(
            json.dumps(oracle_payload, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )

    dataset_sha = compute_cldf_directory_sha256(cldf_dir)
    cldf_files = sorted(p.name for p in cldf_dir.iterdir() if p.is_file())
    manifest_payload: dict[str, object] = {
        "schema_version": "synthphylo-manifest-v1",
        "generator_name": "conlang-cognate-generation",
        "generator_version": "0.1.0",
        "git_sha": "deadbeef" * 5,
        "family_id": family_id,
        "dataset_id": family_id,
        "created_utc": "2026-12-16T00:00:00Z",
        "seed": 42,
        "preset": "standard",
        "code_license": "Apache-2.0",
        "priors_license": "CC-BY-NC-SA-4.0",
        "prior_table_sha256": {},
        "held_out_datasets": [],
        "cldf_files": cldf_files,
        "has_paradigms_table": False,
        "has_phoneme_classes": include_phoneme_classes,
        "has_workbench_payload": include_workbench_payload,
        "truth_dir": "truth" if include_truth else None,
        "oracle_file": "identifiability_oracle.json" if include_oracle else None,
        "num_leaves": 4,
        "num_concepts": 5,
        "num_forms": len(form_rows),
        "blind_mode": blind_mode,
        "dataset_sha256": dataset_sha,
        "bundle_sha256": dataset_sha,
    }
    if extra_manifest_fields:
        manifest_payload.update(extra_manifest_fields)
    (bundle_root / "generation_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if include_workbench_payload:
        # Emit a matching workbench/<family_id>.payload.json for parity tests.
        loaded = load_synthphylo_bundle(bundle_root)
        wb_dir = bundle_root / "workbench"
        wb_dir.mkdir(parents=True, exist_ok=True)
        (wb_dir / f"{family_id}.payload.json").write_text(
            loaded.payload.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

    return bundle_root


# ---------------------------------------------------------------------------
# 1. Explicit dataset_id override in load_cldf_dataset
# ---------------------------------------------------------------------------


def test_load_cldf_dataset_explicit_dataset_id_override(tmp_path: Path) -> None:
    bundle = _write_synthphylo_bundle(tmp_path / "arbitrary_folder_name")
    default_loaded = load_cldf_dataset(bundle)
    assert default_loaded.dataset_id == "arbitrary_folder_name"
    assert all(
        lex.variety_id.startswith("arbitrary_folder_name:")
        for lex in default_loaded.lexicons
    )

    overridden = load_cldf_dataset(bundle, dataset_id="CANONICAL_FAM")
    assert overridden.dataset_id == "CANONICAL_FAM"
    assert all(
        lex.variety_id.startswith("CANONICAL_FAM:")
        for lex in overridden.lexicons
    )
    assert all(
        form.form_id.startswith("CANONICAL_FAM:")
        and form.concept_id.startswith("CANONICAL_FAM:")
        and all(
            m.cognate_set_id.startswith("CANONICAL_FAM:")
            for m in form.cognate_memberships
        )
        for lex in overridden.lexicons
        for form in lex.forms
    )
    assert all(
        concept.concept_id.startswith("CANONICAL_FAM:")
        for concept in overridden.concepts
    )

    with pytest.raises(CLDFIngestionError, match="non-empty string"):
        load_cldf_dataset(bundle, dataset_id="   ")
    with pytest.raises(CLDFIngestionError, match="non-empty string"):
        load_cldf_dataset(bundle, dataset_id="")


# ---------------------------------------------------------------------------
# 2. Bundle loading, entry points, rename invariance, tree fallbacks, tamper
# ---------------------------------------------------------------------------


def test_load_synthphylo_bundle_entry_points_and_rename_invariance(tmp_path: Path) -> None:
    orig_dir = _write_synthphylo_bundle(
        tmp_path / "SYNTH_TEST_001",
        extra_manifest_fields={"future_additive_key": "tolerated_gracefully"},
    )
    from_dir = load_synthphylo_bundle(orig_dir)
    from_manifest = load_synthphylo_bundle(orig_dir / "generation_manifest.json")
    from_metadata = load_synthphylo_bundle(orig_dir / "cldf" / "Wordlist-metadata.json")

    assert from_dir.family_id == "SYNTH_TEST_001"
    assert from_dir.payload == from_manifest.payload == from_metadata.payload
    assert from_dir.ingested == from_manifest.ingested == from_metadata.ingested

    # Rename folder completely: family_id, payload, and serialized SHA-256 must stay invariant.
    renamed_dir = tmp_path / "completely_different_folder_99"
    shutil.copytree(orig_dir, renamed_dir)
    from_renamed = load_synthphylo_bundle(renamed_dir)
    assert from_renamed.family_id == "SYNTH_TEST_001"
    assert from_renamed.payload == from_dir.payload
    assert (
        hashlib.sha256(from_renamed.payload.model_dump_json(indent=2).encode("utf-8")).hexdigest()
        == hashlib.sha256(from_dir.payload.model_dump_json(indent=2).encode("utf-8")).hexdigest()
    )
    assert [lex.variety_id for lex in from_renamed.payload.lexicons] == [
        lex.variety_id for lex in from_dir.payload.lexicons
    ]
    assert from_renamed.ingested.tree.newick == from_dir.ingested.tree.newick
    assert from_renamed.payload.historical_form_bindings == from_dir.payload.historical_form_bindings

    # Verify parity helper against workbench/<family_id>.payload.json.
    verify_workbench_payload_parity(orig_dir)
    verify_workbench_payload_parity(renamed_dir)

    # Perturb workbench payload and confirm parity check catches it.
    wb_path = renamed_dir / "workbench" / "SYNTH_TEST_001.payload.json"
    wb_data = json.loads(wb_path.read_text(encoding="utf-8"))
    wb_data["concepts"].pop()
    wb_path.write_text(json.dumps(wb_data, indent=2), encoding="utf-8")
    with pytest.raises(CLDFIngestionError, match="concepts mismatch"):
        verify_workbench_payload_parity(renamed_dir)


def test_load_synthphylo_bundle_tree_fallbacks_and_induced(tmp_path: Path) -> None:
    bundle = _write_synthphylo_bundle(tmp_path / "SYNTH_TEST_001")
    baseline = load_synthphylo_bundle(bundle)

    # 1. Remove tree_dataset_scoped.nwk -> falls back to tree.nwk and prefixes labels.
    (bundle / "tree_dataset_scoped.nwk").unlink()
    from_bare = load_synthphylo_bundle(bundle)
    assert from_bare.ingested.tree.newick == baseline.ingested.tree.newick
    assert len(from_bare.payload.historical_form_bindings) == len(
        baseline.payload.historical_form_bindings
    )

    # 2. Remove tree.nwk too -> falls back to cldf/trees.csv (T01).
    (bundle / "tree.nwk").unlink()
    from_trees_csv = load_synthphylo_bundle(bundle)
    assert from_trees_csv.ingested.tree.newick == baseline.ingested.tree.newick

    # 3. tree_source="induced" forbids include_targets=True, succeeds with include_targets=False.
    with pytest.raises(CLDFIngestionError, match="include_targets=False"):
        load_synthphylo_bundle(bundle, tree_source="induced", include_targets=True)

    induced = load_synthphylo_bundle(
        bundle,
        tree_source="induced",
        tree_method="upgma",
        include_targets=False,
    )
    assert induced.payload.newick is None
    assert induced.payload.historical_form_bindings == ()
    assert induced.ingested.tree.origin is TreeOrigin.INDUCED
    assert induced.ingested.tree.induction_method == "upgma"


def test_load_synthphylo_bundle_sha256_tamper_and_loan_exclusion(tmp_path: Path) -> None:
    bundle = _write_synthphylo_bundle(tmp_path / "SYNTH_TEST_001", expose_loans=True)

    # Loan flagging & exclusion.
    with_loans = load_synthphylo_bundle(bundle, exclude_flagged_loans=False)
    assert with_loans.flagged_loan_form_ids == ("SYNTH_TEST_001:F_L02_C05_01",)
    assert with_loans.excluded_loan_form_ids == ()
    l02_all = next(
        lex for lex in with_loans.payload.lexicons if lex.variety_id == "SYNTH_TEST_001:L02"
    )
    assert any(f.form_id == "SYNTH_TEST_001:F_L02_C05_01" for f in l02_all.forms)

    without_loans = load_synthphylo_bundle(bundle, exclude_flagged_loans=True)
    assert without_loans.flagged_loan_form_ids == ("SYNTH_TEST_001:F_L02_C05_01",)
    assert without_loans.excluded_loan_form_ids == ("SYNTH_TEST_001:F_L02_C05_01",)
    l02_filtered = next(
        lex for lex in without_loans.payload.lexicons if lex.variety_id == "SYNTH_TEST_001:L02"
    )
    assert all(f.form_id != "SYNTH_TEST_001:F_L02_C05_01" for f in l02_filtered.forms)

    # Tamper a valid field in cldf/languages.csv -> verify_dataset_sha256=True must reject.
    languages_csv = bundle / "cldf" / "languages.csv"
    original_lang_text = languages_csv.read_text(encoding="utf-8")
    languages_csv.write_text(
        original_lang_text.replace("L01,L01,", "L01,L01_tampered,", 1),
        encoding="utf-8",
    )
    with pytest.raises(CLDFIngestionError, match="SHA-256 mismatch"):
        load_synthphylo_bundle(bundle, verify_dataset_sha256=True)

    # Bypass check succeeds when verify_dataset_sha256=False.
    bypassed = load_synthphylo_bundle(bundle, verify_dataset_sha256=False)
    assert bypassed.family_id == "SYNTH_TEST_001"


def test_exclude_flagged_loans_rejects_emptied_variety(tmp_path: Path) -> None:
    bundle = _write_synthphylo_bundle(tmp_path / "SYNTH_LOAN_EMPTY", expose_loans=True)
    # Mark every L02 form as a loan in forms.csv via csv.DictReader/DictWriter.
    forms_csv = bundle / "cldf" / "forms.csv"
    with forms_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or ())
        rows = list(reader)
    for row in rows:
        if row["Language_ID"] == "L02":
            row["Loan"] = "true"
    with forms_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(CLDFIngestionError, match="removed all forms from variety"):
        load_synthphylo_bundle(
            bundle,
            exclude_flagged_loans=True,
            verify_dataset_sha256=False,
        )


def test_blind_cognateset_inversion_and_fused_underdetermined_ties(tmp_path: Path) -> None:
    blind_bundle = _write_synthphylo_bundle(tmp_path / "BLIND_FAM", family_id="BLIND_FAM", blind_mode=True)
    loaded_blind = load_synthphylo_bundle(blind_bundle)

    # Check counts: 4 validated (N00:C01, N00:C02, N01:C01, N02:C01), 1 provisional_proxy (N01:C05),
    # 3 underdetermined (N00:C03 primary + __alt1 + __alt2, capped at oracle k_max=3).
    assert loaded_blind.validated_target_form_count == 4
    assert loaded_blind.provisional_proxy_target_form_count == 1
    assert loaded_blind.underdetermined_target_form_count == 3

    # Verify oracle_summary parsing and lookup.
    assert loaded_blind.oracle_summary is not None
    assert loaded_blind.oracle_summary.k_max_alternatives == 3
    rec_c03 = loaded_blind.oracle_summary.record_for("N00", "CONCEPT_003")
    assert rec_c03 is not None
    assert rec_c03.recommended_validity is TargetValidity.UNDERDETERMINED
    assert rec_c03.exact_fiber_size == 3
    assert rec_c03.consistent_tie_upper_bound == pytest.approx(0.75)
    assert rec_c03.bayes_tie_expectation == pytest.approx(0.3333)
    assert rec_c03.sankoff_parsimony_exact is False
    assert rec_c03.loo_ctmc_posterior_exact is True
    assert rec_c03.failure_modes == ("pan_clade_merger",)
    assert loaded_blind.oracle_summary.record_for("BLIND_FAM:N00", "BLIND_FAM:CONCEPT_003") == rec_c03

    # Verify blind_cognateset_map inversion: proto forms use BLIND_FAM:COG_XXXX matching leaves.
    leaf_cog_ids = {
        m.cognate_set_id
        for lex in loaded_blind.payload.lexicons
        for form in lex.forms
        for m in form.cognate_memberships
    }
    underdet = next(
        b
        for b in loaded_blind.payload.historical_form_bindings
        if b.target_validity is TargetValidity.UNDERDETERMINED
    )
    assert underdet.source_variety_id == "synthetic:BLIND_FAM:N00:underdetermined"
    assert underdet.gold_evidence_kind is GoldEvidenceKind.SYNTHETIC
    assert underdet.role is HistoricalFormRole.TARGET
    assert [f.form_id for f in underdet.forms] == [
        "BLIND_FAM:PF_N00_C03",
        "BLIND_FAM:PF_N00_C03__alt1",
        "BLIND_FAM:PF_N00_C03__alt2",
    ]
    # Fused multi-morpheme compound alt1 ("g a p b a d") must preserve BOTH slices with doubt=False!
    alt1 = underdet.forms[1]
    assert alt1.segments == ("g", "a", "p", "b", "a", "d")
    assert len(alt1.cognate_memberships) == 2
    assert [m.segment_indices for m in alt1.cognate_memberships] == [(0, 1, 2), (3, 4, 5)]
    assert [m.cognate_set_id for m in alt1.cognate_memberships] == [
        "BLIND_FAM:COG_0005",
        "BLIND_FAM:COG_0006",
    ]
    assert all(m.provenance.doubt is False for m in alt1.cognate_memberships)
    assert all(m.cognate_set_id in leaf_cog_ids for m in alt1.cognate_memberships)

    # Non-blind bundle uses raw etymon IDs directly.
    nonblind_bundle = _write_synthphylo_bundle(
        tmp_path / "NONBLIND_FAM",
        family_id="NONBLIND_FAM",
        blind_mode=False,
    )
    loaded_nonblind = load_synthphylo_bundle(nonblind_bundle)
    nb_underdet = next(
        b
        for b in loaded_nonblind.payload.historical_form_bindings
        if b.target_validity is TargetValidity.UNDERDETERMINED
    )
    assert [m.cognate_set_id for m in nb_underdet.forms[1].cognate_memberships] == [
        "NONBLIND_FAM:ETY_003_A",
        "NONBLIND_FAM:ETY_003_B",
    ]


# ---------------------------------------------------------------------------
# 3. Downstream invariants: leaf beam None, NFC, alignment, P0, P3, P2-Slim
# ---------------------------------------------------------------------------


def test_downstream_invariants_alignment_p0_p3_and_p2_slim(tmp_path: Path) -> None:
    bundle = _write_synthphylo_bundle(tmp_path / "SYNTH_PIPE_001", family_id="SYNTH_PIPE_001")
    loaded = load_synthphylo_bundle(bundle)

    # Leaf beam None invariants & NFC normalization.
    nfc_e_acute = unicodedata.normalize("NFC", "e\u0301")
    for lex in loaded.payload.lexicons:
        for form in lex.forms:
            assert form.beam_rank is None
            assert form.beam_log_score is None
            assert form.prior_probability is None
            for seg in form.segments:
                assert seg == unicodedata.normalize("NFC", seg)
            for m in form.cognate_memberships:
                assert m.scope is CognateMembershipScope.SEGMENT_SLICE
                assert m.interpretation is CognateMembershipInterpretation.PARTIAL_COGNATE
                assert m.slice_unit == "segment"

    l01_c01 = next(
        f
        for lex in loaded.payload.lexicons
        if lex.variety_id == "SYNTH_PIPE_001:L01"
        for f in lex.forms
        if f.concept_id == "SYNTH_PIPE_001:CONCEPT_001"
    )
    assert l01_c01.segments == ("p", nfc_e_acute, "⁵⁵")

    # '+'/'-' boundary SEGMENT_SLICE source_analyses + LingPyAligner seam re-insertion.
    l01_c02 = next(
        f
        for lex in loaded.payload.lexicons
        if lex.variety_id == "SYNTH_PIPE_001:L01"
        for f in lex.forms
        if f.concept_id == "SYNTH_PIPE_001:CONCEPT_002"
    )
    l02_c02 = next(
        f
        for lex in loaded.payload.lexicons
        if lex.variety_id == "SYNTH_PIPE_001:L02"
        for f in lex.forms
        if f.concept_id == "SYNTH_PIPE_001:CONCEPT_002"
    )
    analyses_l01 = source_analyses(l01_c02)
    assert len(analyses_l01) == 1
    unit_ids = [piece.unit_id for piece in analyses_l01[0].pieces]
    assert any(uid.startswith("boundary:") for uid in unit_ids)
    assert any(uid.startswith("cog:SYNTH_PIPE_001:COG_") for uid in unit_ids)

    aligner = LingPyAligner()
    lex_by_id = {lex.variety_id: lex for lex in loaded.payload.lexicons}
    n01_lexicons = (lex_by_id["SYNTH_PIPE_001:L01"], lex_by_id["SYNTH_PIPE_001:L02"])
    # Cognate-unit fan-out alignment (respect_cognate_sets=True) aligns shared slices cleanly.
    multi_map_cog = aligner.align_multiple(n01_lexicons, respect_cognate_sets=True)
    c02_cog_alignments = [
        aln for aln in multi_map_cog.alignments if aln.concept_id == "SYNTH_PIPE_001:CONCEPT_002"
    ]
    assert len(c02_cog_alignments) == 2
    # Whole-form boundary-free SCA alignment (respect_cognate_sets=False) re-inserts '+'/'-' seams.
    multi_map_whole = aligner.align_multiple(n01_lexicons, respect_cognate_sets=False)
    c02_whole_alignments = [
        aln for aln in multi_map_whole.alignments if aln.concept_id == "SYNTH_PIPE_001:CONCEPT_002"
    ]
    assert len(c02_whole_alignments) == 1
    aligned_members = c02_whole_alignments[0].members
    assert len(aligned_members) == 2
    assert any("+" in m.aligned_segments for m in aligned_members)
    assert all("-" in m.aligned_segments for m in aligned_members)

    # P0 concept_unit_components cleanly separates WEST vs EAST etyma on CONCEPT_004.
    by_child_c04 = {
        lex.variety_id: tuple(
            f for f in lex.forms if f.concept_id == "SYNTH_PIPE_001:CONCEPT_004"
        )
        for lex in loaded.payload.lexicons
    }
    components = concept_unit_components(
        by_child_c04,
        tuple(by_child_c04),
        get_analysis=lambda form: source_analyses(form)[0],
    )
    assert len(components) == 2
    assert sorted(len(comp.attesting_child_ids) for comp in components) == [2, 2]

    # P3 cladistic_tie peripheral spans on N01 CONCEPT_002 (L01 has outer 'm i +' span, L02 does not).
    beam_policy = BeamPolicy(
        normalize_column_outcomes=True,
        expand_single_unit_residue_ties=True,
        peripheral_residue_policy="cladistic_tie",
    )
    n01_ctx = AgentContext(
        node_id="SYNTH_PIPE_001:N01",
        child_lexicons=n01_lexicons,
        aligner=LingPyAligner(),
        evidence=tuple(
            NodeEvidence(
                node_id=lx.variety_id,
                kind=EvidenceKind.OBSERVED,
                relation=EvidenceRelation.ACTIVE_CHILD,
                lexicon=lx,
            )
            for lx in n01_lexicons
        ),
        beam_policy=beam_policy,
    )
    inv, _ = node_inventory(
        n01_ctx,
        segmentation_overlay_id=None,
        alignment_overlay_id=None,
    )
    commitments = tuple(
        CorrespondenceCommitment(
            set_id=s.set_id,
            reflexes=s.segments,
            proto_segment=next(seg for seg in s.segments if seg is not None),
            support=s.support,
            confidence=0.95,
            rationale="shared core identity correspondence",
        )
        for s in inv.sets
        if sum(seg is not None for seg in s.segments) >= 2
    )
    spec = ProtoInventorySpec(
        child_node_ids=("SYNTH_PIPE_001:L01", "SYNTH_PIPE_001:L02"),
        commitments=commitments,
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id="SYNTH_PIPE_001:L02",
    )
    assembled, _ = assemble_node(
        n01_ctx,
        spec,
        node_id="SYNTH_PIPE_001:N01",
        segmentation_overlay_id=None,
    )
    c02_dist = next(
        d
        for d in assembled.output_beam.distributions
        if d.concept_id == "SYNTH_PIPE_001:CONCEPT_002"
    )
    assert len(c02_dist.candidates) >= 2
    candidate_segs = {c.segments for c in c02_dist.candidates}
    assert ("k", "a", "-", "t", "a") in candidate_segs
    assert ("m", "i", "+", "k", "a", "-", "t", "a") in candidate_segs

    # P2-Slim PhonemeClassRegistry across all (node_id, child_ids) + $CLASS_ID desugaring.
    assert loaded.phoneme_classes is not None
    resolved_classes = loaded.phoneme_classes.resolved_classes()
    root = parse_newick(loaded.ingested.tree.newick)
    node_ids = assign_node_ids(root)
    for children, parent in postorder_groups(root):
        pid = node_ids[id(parent)]
        cids = tuple(node_ids[id(c)] for c in children)
        registry = PhonemeClassRegistry(
            resolved_classes,
            node_id=pid,
            child_ids=cids,
        )
        assert "VOICELESS_STOP" in registry
        assert "FRONT_VOWEL" in registry
        parser_map = registry.as_parser_map()
        parsed_rule = parse_rule(
            "p > b / _ $FRONT_VOWEL",
            phoneme_classes=parser_map,
            phoneme_class_mode="file",
        )
        assert parsed_rule.target.tokens == ("p",)
        assert parsed_rule.replacement.tokens == ("b",)
        assert parsed_rule.environment.right is not None
        assert set(parsed_rule.environment.right.slots[0]) == {nfc_e_acute, "i"}
        parsed_env = parse_environment(
            "$VOICELESS_STOP _ $FRONT_VOWEL",
            phoneme_classes=parser_map,
            phoneme_class_mode="file",
        )
        assert parsed_env.left is not None
        assert set(parsed_env.left.slots[0]) == {"k", "p", "t"}
        assert parsed_env.right is not None
        assert set(parsed_env.right.slots[0]) == {nfc_e_acute, "i"}


# ---------------------------------------------------------------------------
# 4. End-to-end traversal + full evaluation & critic stack
# ---------------------------------------------------------------------------


def test_end_to_end_traversal_evaluation_and_critic_stack(tmp_path: Path) -> None:
    bundle = _write_synthphylo_bundle(tmp_path / "SYNTH_E2E_001", family_id="SYNTH_E2E_001")
    loaded = load_synthphylo_bundle(bundle)

    traverser = TreeTraverser(
        beam_width=5,
        reconstructor=RuleBasedReconstructor(beam_width=5),
    )
    snapshot = traverser.traverse(loaded.ingested)
    assert len(snapshot.steps) == 3

    result_dict = {
        "run_id": "synth-e2e-test",
        "snapshot": snapshot.model_dump(mode="json"),
    }

    # task02-v1 evaluation
    report = evaluate_run(loaded.payload, result_dict)
    assert len(report.targets) == 5  # N00(val, underdet), N01(val, proxy), N02(val)
    assert all(
        t.evaluation.gold_evidence_kind is GoldEvidenceKind.SYNTHETIC
        for t in report.targets
    )
    # validated_target_summary excludes underdetermined and provisional_proxy bindings
    assert report.validated_target_summary.planned_concepts < report.raw_target_summary.planned_concepts
    assert report.validated_target_summary.planned_concepts == 4
    assert report.raw_target_summary.planned_concepts == 6
    assert any("underdetermined" in x for x in report.excluded_from_validated_node_ids)
    assert any("provisional_proxy" in x for x in report.excluded_from_validated_node_ids)

    # ties-v1 + task01-v1 diagnostics
    diagnostics = evaluate_run_diagnostics(loaded.payload, result_dict, report=report)
    assert diagnostics["tie_diagnostics"]["version"] == "ties-v1"
    assert diagnostics["segment_only_diagnostics"]["version"] == "task01-v1"
    assert diagnostics["segment_only_diagnostics"]["has_superscript_tones_in_gold"] is True

    # suprasegmental-stripped-v1
    n00_val_target = next(
        t
        for t in report.targets
        if t.node_id == "SYNTH_E2E_001:N00"
        and t.evaluation.target_validity is TargetValidity.VALIDATED
    )
    n00_step = next(s for s in snapshot.steps if s.parent_node_id == "SYNTH_E2E_001:N00")
    supra = summarize_target_suprasegmental_stripped(n00_val_target.evaluation, n00_step)
    assert supra["version"] == "suprasegmental-stripped-v1"
    assert supra["evaluated_concepts"] == 2

    # r06-forward-v1 relabel-invariant corpus contrast equivalence
    inferred_map = {
        c.concept_id: c.top_candidate_segments
        for c in n00_val_target.evaluation.concepts
    }
    reference_map = {
        c.concept_id: c.target_segment_alternatives[0]
        for c in n00_val_target.evaluation.concepts
    }
    r06 = compute_corpus_contrast_equivalence(
        inferred_map,
        reference_map,
        list(reference_map),
    )
    assert "relabel_invariant_corpus_bcubed_f1" in r06
    assert 0.0 <= float(r06["relabel_invariant_corpus_bcubed_f1"]) <= 1.0

    # r07-critic-v1 deterministic_full audit over written run directory
    run_dir = tmp_path / "run_e2e"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "result.json").write_text(
        json.dumps(result_dict, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "trajectories.jsonl").write_text("", encoding="utf-8")
    audit_report = audit_run_directory(run_dir, payload=loaded.payload)
    assert audit_report["evaluator_version"] == "r07-critic-v1"
    assert set(audit_report["nodes_audited"]) == {
        "SYNTH_E2E_001:N00",
        "SYNTH_E2E_001:N01",
        "SYNTH_E2E_001:N02",
    }
    assert "defects" in audit_report


# ---------------------------------------------------------------------------
# 5. CLI prepare-synthphylo, infer directory input, and canonical digest check
# ---------------------------------------------------------------------------


def test_cli_prepare_synthphylo_and_summary(tmp_path: Path) -> None:
    bundle = _write_synthphylo_bundle(tmp_path / "SYNTH_CLI_001", family_id="SYNTH_CLI_001")
    out_payload = tmp_path / "out" / "payload.json"
    out_summary = tmp_path / "out" / "summary.json"

    parser = cli._parser()
    args = parser.parse_args(
        [
            "prepare-synthphylo",
            "--bundle",
            str(bundle),
            "--output",
            str(out_payload),
            "--exclude-flagged-loans",
            "--summary-json",
            str(out_summary),
        ]
    )
    args.handler(args)

    assert out_payload.is_file()
    assert out_summary.is_file()
    payload = WorkbenchPayload.model_validate_json(out_payload.read_text(encoding="utf-8"))
    ingested = ingest_payload(payload)
    assert ingested.tree.origin is TreeOrigin.PROVIDED
    assert len(payload.historical_form_bindings) == 5

    summary = json.loads(out_summary.read_text(encoding="utf-8"))
    assert summary["family_id"] == "SYNTH_CLI_001"
    assert summary["excluded_loan_form_ids"] == ["SYNTH_CLI_001:F_L02_C05_01"]
    assert summary["validated_target_form_count"] == 4
    assert summary["underdetermined_target_form_count"] == 3
    assert summary["provisional_proxy_target_form_count"] == 1
    assert summary["oracle_summary"]["k_max_alternatives"] == 3

    # Blind-only + induced tree mode
    out_blind = tmp_path / "out" / "blind_induced.json"
    args_blind = parser.parse_args(
        [
            "prepare-synthphylo",
            "--bundle",
            str(bundle),
            "--output",
            str(out_blind),
            "--blind-only",
            "--tree-source",
            "induced",
            "--tree-method",
            "neighbor",
        ]
    )
    args_blind.handler(args_blind)
    blind_payload = WorkbenchPayload.model_validate_json(
        out_blind.read_text(encoding="utf-8")
    )
    assert blind_payload.newick is None
    assert blind_payload.historical_form_bindings == ()


def test_cli_infer_accepts_synthphylo_directory_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `infer --input <bundle_dir>` ingests a SynthPhylo directory via load_synthphylo_bundle."""
    bundle = _write_synthphylo_bundle(tmp_path / "SYNTH_DIR_INFER", family_id="SYNTH_DIR_INFER")
    captured: dict[str, object] = {}

    class _StopAfterIngest(RuntimeError):
        pass

    def _fake_provider_and_config(args, **kwargs):
        captured["input_was_dir"] = Path(args.input).is_dir()
        raise _StopAfterIngest("reached provider config after successful directory ingest")

    original_ingest = cli.ingest_payload

    def _spy_ingest(payload):
        captured["payload"] = payload
        return original_ingest(payload)

    monkeypatch.setattr(cli, "ingest_payload", _spy_ingest)
    monkeypatch.setattr(cli, "_provider_and_configuration", _fake_provider_and_config)

    parser = cli._parser()
    args = parser.parse_args(
        [
            "infer",
            "--input",
            str(bundle),
            "--model",
            "dummy-model",
            "--no-preflight",
        ]
    )
    with pytest.raises(_StopAfterIngest):
        args.handler(args)

    assert captured["input_was_dir"] is True
    assert isinstance(captured["payload"], WorkbenchPayload)
    assert len(captured["payload"].lexicons) == 4
    assert len(captured["payload"].historical_form_bindings) == 5


def test_canonical_sha256_digests_unchanged_after_synthphylo_ingestion() -> None:
    """Ensure adding prepare-synthphylo and directory input leaves pinned SHA-256 digests intact."""
    parser = cli._parser()
    args = parser.parse_args(
        [
            "infer",
            "--input",
            "dummy.json",
            "--model",
            "dummy-model",
            "--no-preflight",
        ]
    )
    digests = cli._behavioural_input_digests(args)
    assert (
        digests["the evidence/assembly contract"]
        == "b1f459e783712306fab58d8a350a304ad52ba5b8db660d2444afc33a77e19ec7"
    )
    assert (
        digests["the agent instructions"]
        == "494eff2c3e666c359f3cfda920a785ea4fa3855cc3039c8dcedeb177d8079f21"
    )
    assert (
        digests["the node commit requirements"]
        == "1ddfc0fcf882c4d425b1bb09aeb0cd74f05c5e18d52e4d5c8e51282cd03c1e4c"
    )
    assert (
        digests["the tool schemas"]
        == "794869de2f0d1089802f4348f85af894e7529429bdc67de78466e63a3a7463bd"
    )

    # Full-payload digests remain pinned too.
    fp_args = parser.parse_args(
        [
            "infer",
            "--input",
            "dummy.json",
            "--model",
            "dummy-model",
            "--inventory-protocol",
            "full-payload",
            "--no-preflight",
        ]
    )
    fp_digests = cli._behavioural_input_digests(fp_args)
    assert (
        fp_digests["the agent instructions"]
        == "49d655fa8d66f87a62acc650dda9f49fa29a654d252fa436087010a7a614a477"
    )
    assert (
        fp_digests["the tool schemas"]
        == "ba3ee58b33c40d05dac9f6647282611ed80333ded0f51a70f7728bd18aaac62f"
    )


# ---------------------------------------------------------------------------
# 6. Vendored SynthPhylo golden CI fixture contract tests (SYNTH_GOLDEN_001)
# ---------------------------------------------------------------------------

GOLDEN_DIR = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "synthphylo_golden_001"
    / "SYNTH_GOLDEN_001"
)


def test_vendored_synth_golden_001_parity_views_and_blind_mode() -> None:
    """Verify 100% parity and multi-view loading on the vendored SYNTH_GOLDEN_001 fixture."""
    assert GOLDEN_DIR.is_dir(), f"Missing vendored golden fixture at {GOLDEN_DIR}"

    # 100% parity against vendored workbench/SYNTH_GOLDEN_001.payload.json
    verify_workbench_payload_parity(GOLDEN_DIR)

    # Load across all 3 SynthPhylo evaluation views under blind_observed__subtree_only.
    by_view = {}
    for view in ("raw_tokens", "segmental_only", "boundary_stripped_relabel"):
        loaded = load_synthphylo_bundle(
            GOLDEN_DIR,
            regime="blind_observed__subtree_only",
            view=view,
        )
        assert loaded.family_id == "SYNTH_GOLDEN_001"
        assert loaded.manifest is not None
        assert loaded.manifest.dataset_sha256 == compute_cldf_directory_sha256(
            GOLDEN_DIR / "cldf"
        )
        assert len(loaded.payload.lexicons) == 4
        assert len(loaded.payload.concepts) == 18
        assert loaded.oracle_summary is not None
        assert loaded.oracle_summary.k_max_alternatives == 4
        assert len(loaded.oracle_summary.summaries) == 18
        assert (
            loaded.oracle_summary.summary_for(
                regime="blind_observed__subtree_only",
                view=view,
                subset="all_concepts",
            )
            is not None
        )
        for lex in loaded.payload.lexicons:
            for form in lex.forms:
                assert form.beam_rank is None
                assert form.beam_log_score is None
                assert form.prior_probability is None
        assert loaded.payload.historical_form_bindings
        assert all(
            b.gold_evidence_kind is GoldEvidenceKind.SYNTHETIC
            for b in loaded.payload.historical_form_bindings
        )
        by_view[view] = loaded

    raw_loaded = by_view["raw_tokens"]
    assert raw_loaded.validated_target_form_count > 0
    assert raw_loaded.underdetermined_target_form_count > 0

    # Blind-only mode omits all historical_form_bindings while keeping leaf evidence identical.
    blind = load_synthphylo_bundle(GOLDEN_DIR, include_targets=False)
    assert blind.payload.historical_form_bindings == ()
    assert blind.validated_target_form_count == 0
    assert blind.underdetermined_target_form_count == 0
    assert blind.provisional_proxy_target_form_count == 0
    assert blind.payload.lexicons == raw_loaded.payload.lexicons
    assert blind.payload.concepts == raw_loaded.payload.concepts
    assert blind.ingested.tree.newick == raw_loaded.ingested.tree.newick


def test_vendored_synth_golden_001_phoneme_class_registry_and_desugaring() -> None:
    """Verify PhonemeClassRegistry across all internal nodes of vendored SYNTH_GOLDEN_001."""
    loaded = load_synthphylo_bundle(GOLDEN_DIR)
    assert loaded.phoneme_classes is not None
    assert loaded.phoneme_classes_path is not None

    # Phonemes list is populated with attested BIPA entries carrying classes=() so
    # resolved_classes() remains strictly unpolluted.
    assert len(loaded.phoneme_classes.phonemes) == 24
    assert all(entry.classes == () for entry in loaded.phoneme_classes.phonemes)

    resolved = loaded.phoneme_classes.resolved_classes()
    assert [c.class_id for c in resolved] == [
        "CONSONANT",
        "FRICATIVE",
        "FRONT_VOWEL",
        "NASAL",
        "OBSTRUENT",
        "SONORANT",
        "STOP",
        "VOWEL",
    ]
    front_vowel = next(c for c in resolved if c.class_id == "FRONT_VOWEL")
    assert set(front_vowel.members) == {"e", "i"}

    attested_glyphs = {
        seg
        for lex in loaded.payload.lexicons
        for form in lex.forms
        for seg in form.segments
    }
    root = parse_newick(loaded.ingested.tree.newick)
    node_ids = assign_node_ids(root)
    visited_internal: list[str] = []
    for children, parent in postorder_groups(root):
        pid = node_ids[id(parent)]
        cids = tuple(node_ids[id(c)] for c in children)
        visited_internal.append(pid)
        registry = PhonemeClassRegistry(resolved, node_id=pid, child_ids=cids)
        registry.validate_against_glyphs(attested_glyphs)
        assert len(registry) == 8
        parser_map = registry.as_parser_map()
        parsed_rule = parse_rule(
            "k > tʃ / _ $FRONT_VOWEL",
            phoneme_classes=parser_map,
            phoneme_class_mode="file",
        )
        assert parsed_rule.environment.right is not None
        assert set(parsed_rule.environment.right.slots[0]) == {"e", "i"}
        parsed_env = parse_environment(
            "$STOP _ $VOWEL",
            phoneme_classes=parser_map,
            phoneme_class_mode="file",
        )
        assert parsed_env.left is not None and parsed_env.right is not None
        assert {"p", "t", "k"} <= set(parsed_env.left.slots[0])

    assert set(visited_internal) == {
        "SYNTH_GOLDEN_001:N00",
        "SYNTH_GOLDEN_001:N01",
        "SYNTH_GOLDEN_001:N02",
    }


def test_vendored_synth_golden_001_end_to_end_traversal_eval_r06_r07(
    tmp_path: Path,
) -> None:
    """Run deterministic traversal + task02/ties/task01/supra/r06/r07 stack on SYNTH_GOLDEN_001."""
    loaded = load_synthphylo_bundle(GOLDEN_DIR)
    traverser = TreeTraverser(
        beam_width=5,
        reconstructor=RuleBasedReconstructor(beam_width=5),
    )
    snapshot = traverser.traverse(loaded.ingested)
    assert len(snapshot.steps) == 3

    result_dict = {
        "run_id": "synth-golden-001-ci",
        "snapshot": snapshot.model_dump(mode="json"),
    }

    # task02-v1 evaluation
    report = evaluate_run(loaded.payload, result_dict)
    assert len(report.targets) == len(loaded.payload.historical_form_bindings)
    assert all(
        t.evaluation.gold_evidence_kind is GoldEvidenceKind.SYNTHETIC
        for t in report.targets
    )
    assert (
        0
        < report.validated_target_summary.planned_concepts
        < report.raw_target_summary.planned_concepts
    )
    assert any("underdetermined" in x for x in report.excluded_from_validated_node_ids)
    underdet_targets = [
        t
        for t in report.targets
        if t.evaluation.target_validity is TargetValidity.UNDERDETERMINED
    ]
    assert underdet_targets
    assert any(
        len(c.target_segment_alternatives) > 1
        for t in underdet_targets
        for c in t.evaluation.concepts
    )

    # ties-v1 + task01-v1 diagnostics
    diagnostics = evaluate_run_diagnostics(loaded.payload, result_dict, report=report)
    assert diagnostics["tie_diagnostics"]["version"] == "ties-v1"
    assert diagnostics["segment_only_diagnostics"]["version"] == "task01-v1"

    # suprasegmental-stripped-v1 + r06-forward-v1 on root validated target
    n00_val = next(
        t
        for t in report.targets
        if t.node_id == "SYNTH_GOLDEN_001:N00"
        and t.evaluation.target_validity is TargetValidity.VALIDATED
    )
    n00_step = next(
        s for s in snapshot.steps if s.parent_node_id == "SYNTH_GOLDEN_001:N00"
    )
    supra = summarize_target_suprasegmental_stripped(n00_val.evaluation, n00_step)
    assert supra["version"] == "suprasegmental-stripped-v1"
    assert supra["evaluated_concepts"] == n00_val.evaluation.evaluated_concepts

    inferred_map = {
        c.concept_id: c.top_candidate_segments for c in n00_val.evaluation.concepts
    }
    reference_map = {
        c.concept_id: c.target_segment_alternatives[0]
        for c in n00_val.evaluation.concepts
    }
    r06 = compute_corpus_contrast_equivalence(
        inferred_map,
        reference_map,
        list(reference_map),
    )
    assert "relabel_invariant_corpus_bcubed_f1" in r06
    assert 0.0 <= float(r06["relabel_invariant_corpus_bcubed_f1"]) <= 1.0

    # r07-critic-v1 deterministic_full audit
    run_dir = tmp_path / "run_golden"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "result.json").write_text(
        json.dumps(result_dict, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "trajectories.jsonl").write_text("", encoding="utf-8")
    audit = audit_run_directory(run_dir, payload=loaded.payload)
    assert audit["evaluator_version"] == "r07-critic-v1"
    assert set(audit["nodes_audited"]) == {
        "SYNTH_GOLDEN_001:N00",
        "SYNTH_GOLDEN_001:N01",
        "SYNTH_GOLDEN_001:N02",
    }
    assert "defects" in audit


# ---------------------------------------------------------------------------
# 7. Audit remediation tests (MAJOR-1, MAJOR-2, MINOR-1, MINOR-2, MINOR-3, MINOR-5)
# ---------------------------------------------------------------------------


def test_non_blind_prefers_t02_effective_branch_lengths_and_blind_uses_t01(
    tmp_path: Path,
) -> None:
    """[MAJOR-1] Non-blind mode prefers cldf/trees.csv T02 over T01; blind mode keeps T01."""
    t02_bare = "((L01:2.5,L02:0.75)N01:1.25,(L03:3.0,L04:0.5)N02:1.75)N00;"

    def _branch_lengths(newick_str: str) -> dict[str | None, float | None]:
        root = parse_newick(newick_str)
        out: dict[str | None, float | None] = {}
        stack = [root]
        while stack:
            node = stack.pop()
            out[node.label] = node.branch_length
            stack.extend(node.children)
        return out

    # 1. Non-blind bundle with T02 row in cldf/trees.csv must pick T02 and match parity.
    nonblind_dir = _write_synthphylo_bundle(
        tmp_path / "NONBLIND_T02",
        family_id="NONBLIND_T02",
        blind_mode=False,
        t02_newick=t02_bare,
    )
    loaded_nb = load_synthphylo_bundle(nonblind_dir)
    assert loaded_nb.payload.newick is not None
    branch_lengths_nb = _branch_lengths(loaded_nb.payload.newick)
    assert branch_lengths_nb["NONBLIND_T02:L01"] == pytest.approx(2.5)
    assert branch_lengths_nb["NONBLIND_T02:L02"] == pytest.approx(0.75)
    assert branch_lengths_nb["NONBLIND_T02:N01"] == pytest.approx(1.25)
    assert branch_lengths_nb["NONBLIND_T02:L03"] == pytest.approx(3.0)
    assert branch_lengths_nb["NONBLIND_T02:L04"] == pytest.approx(0.5)
    assert branch_lengths_nb["NONBLIND_T02:N02"] == pytest.approx(1.75)
    verify_workbench_payload_parity(nonblind_dir)

    # 2. Unmanifested non-blind bundle (empty blind_cognateset_map in truth) still picks T02.
    unmanifested_nb = tmp_path / "UNMANIFESTED_NB_T02"
    shutil.copytree(nonblind_dir, unmanifested_nb)
    (unmanifested_nb / "generation_manifest.json").unlink()
    loaded_unman_nb = load_synthphylo_bundle(unmanifested_nb)
    assert loaded_unman_nb.family_id == "NONBLIND_T02"
    assert loaded_unman_nb.ingested.tree.newick == loaded_nb.ingested.tree.newick

    # 3. Non-blind bundle without a T02 row falls back cleanly to tree_dataset_scoped.nwk (T01).
    nonblind_t01_only = _write_synthphylo_bundle(
        tmp_path / "NONBLIND_T01_ONLY",
        family_id="NONBLIND_T01_ONLY",
        blind_mode=False,
        t02_newick=None,
    )
    loaded_t01_only = load_synthphylo_bundle(nonblind_t01_only)
    assert loaded_t01_only.payload.newick is not None
    branch_lengths_t01 = _branch_lengths(loaded_t01_only.payload.newick)
    assert branch_lengths_t01["NONBLIND_T01_ONLY:L01"] == pytest.approx(1.0)

    # 4. Blind bundle with a T02 row present still uses T01 (tree_dataset_scoped.nwk), never T02.
    blind_dir = _write_synthphylo_bundle(
        tmp_path / "BLIND_WITH_T02",
        family_id="BLIND_WITH_T02",
        blind_mode=True,
        t02_newick=t02_bare,
    )
    loaded_blind = load_synthphylo_bundle(blind_dir)
    assert loaded_blind.payload.newick is not None
    branch_lengths_blind = _branch_lengths(loaded_blind.payload.newick)
    assert branch_lengths_blind["BLIND_WITH_T02:L01"] == pytest.approx(1.0)
    verify_workbench_payload_parity(blind_dir)


def test_unknown_regime_or_view_rejected_when_validity_by_view_nonempty(
    tmp_path: Path,
) -> None:
    """[MAJOR-2] Unknown (regime, view) raises CLDFIngestionError when validity_by_view is non-empty."""
    # Vendored SYNTH_GOLDEN_001 supports all 9 valid (regime, view) pairs and rejects bogus ones.
    loaded_oracle = load_synthphylo_bundle(
        GOLDEN_DIR,
        regime="oracle_cognacy",
        view="raw_tokens",
    )
    assert loaded_oracle.validated_target_form_count > 0
    assert loaded_oracle.underdetermined_target_form_count > 0

    with pytest.raises(CLDFIngestionError) as exc_golden:
        load_synthphylo_bundle(
            GOLDEN_DIR,
            regime="bogus_regime",
            view="raw_tokens",
        )
    msg_golden = str(exc_golden.value)
    assert "bogus_regime" in msg_golden
    assert "raw_tokens" in msg_golden
    assert "blind_observed__subtree_only" in msg_golden

    # Synthetic bundle rejects unknown view or unknown regime and lists available pairs.
    bundle = _write_synthphylo_bundle(tmp_path / "SYNTH_REGIME_CHECK", family_id="SYNTH_REGIME_CHECK")
    with pytest.raises(CLDFIngestionError) as exc_view:
        load_synthphylo_bundle(bundle, regime=DEFAULT_SYNTHPHYLO_REGIME, view="nonexistent_view")
    msg_view = str(exc_view.value)
    assert "nonexistent_view" in msg_view
    assert DEFAULT_SYNTHPHYLO_REGIME in msg_view
    assert DEFAULT_SYNTHPHYLO_VIEW in msg_view

    # Retained fallback: when validity_by_view is empty (oracle disabled), defaults to VALIDATED.
    proto_path = bundle / "truth" / "proto_lexicons.json"
    proto_data = json.loads(proto_path.read_text(encoding="utf-8"))
    for pf in proto_data["proto_forms"]:
        pf["validity_by_view"] = []
    proto_path.write_text(json.dumps(proto_data, indent=2), encoding="utf-8")

    loaded_empty = load_synthphylo_bundle(bundle, regime="any_regime", view="any_view")
    assert loaded_empty.validated_target_form_count == len(proto_data["proto_forms"])
    assert loaded_empty.underdetermined_target_form_count == 0
    assert loaded_empty.provisional_proxy_target_form_count == 0
    assert all(
        b.target_validity is TargetValidity.VALIDATED
        for b in loaded_empty.payload.historical_form_bindings
    )


def test_leaf_source_reference_normalization_and_strict_rename_sha256_invariance(
    tmp_path: Path,
) -> None:
    """[MINOR-1] Leaf source_reference is bundle-relative POSIX; renamed bundles have identical payload & SHA-256."""
    dir_a = tmp_path / "alpha_location" / "dir_a"
    dir_b = tmp_path / "beta_location" / "totally_different_name"
    shutil.copytree(GOLDEN_DIR, dir_a)
    shutil.copytree(GOLDEN_DIR, dir_b)

    res_a = load_synthphylo_bundle(dir_a)
    res_b = load_synthphylo_bundle(dir_b)

    # Every leaf form and membership carries relative POSIX 'cldf/Wordlist-metadata.json'.
    for lex in res_a.payload.lexicons:
        assert lex.family == "SYNTH_GOLDEN_001"
        for form in lex.forms:
            assert form.provenance is not None
            assert form.provenance.source_reference == "cldf/Wordlist-metadata.json"
            for membership in form.cognate_memberships:
                assert membership.provenance is not None
                assert membership.provenance.source_reference == "cldf/Wordlist-metadata.json"

    # Strict Pydantic equality and serialized JSON SHA-256 invariance across renamed dirs.
    assert res_a.payload == res_b.payload
    sha_a = hashlib.sha256(res_a.payload.model_dump_json(indent=2).encode("utf-8")).hexdigest()
    sha_b = hashlib.sha256(res_b.payload.model_dump_json(indent=2).encode("utf-8")).hexdigest()
    assert sha_a == sha_b

    # Vendored SYNTH_GOLDEN_001 achieves total structural payload equality against workbench JSON.
    expected_golden = WorkbenchPayload.model_validate_json(
        (GOLDEN_DIR / "workbench" / "SYNTH_GOLDEN_001.payload.json").read_text(encoding="utf-8")
    )
    assert res_a.payload == expected_golden

    # Standalone CLDF metadata directly in root (no cldf/ subdir) normalizes to filename.
    flat_dir = tmp_path / "flat_bundle"
    shutil.copytree(GOLDEN_DIR / "cldf", flat_dir)
    (flat_dir / "tree_dataset_scoped.nwk").write_text(
        (GOLDEN_DIR / "tree_dataset_scoped.nwk").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    flat_res = load_synthphylo_bundle(flat_dir / "Wordlist-metadata.json", include_targets=False)
    for lex in flat_res.payload.lexicons:
        for form in lex.forms:
            assert form.provenance is not None
            assert form.provenance.source_reference == "Wordlist-metadata.json"
            for membership in form.cognate_memberships:
                assert membership.provenance is not None
                assert membership.provenance.source_reference == "Wordlist-metadata.json"


def test_k_max_alternatives_default_4_and_manifest_config_snapshot_fallback(
    tmp_path: Path,
) -> None:
    """[MINOR-2] DEFAULT_K_MAX_ALTERNATIVES == 4 and manifest config_snapshot fallback works."""
    assert DEFAULT_K_MAX_ALTERNATIVES == 4

    bundle = _write_synthphylo_bundle(
        tmp_path / "SYNTH_KMAX_TEST",
        family_id="SYNTH_KMAX_TEST",
        include_oracle=False,
        include_workbench_payload=False,
    )
    # Give CONCEPT_003 5 distinct alternatives (+ primary = 6 total) so k_max cap is observable.
    proto_path = bundle / "truth" / "proto_lexicons.json"
    proto_data = json.loads(proto_path.read_text(encoding="utf-8"))
    for pf in proto_data["proto_forms"]:
        if pf["form_id"] == "PF_N00_C03":
            pf["validity_by_view"][0]["tie_alternatives"] = [
                ["g", "a", "p", "b", "a", "d"],
                ["k", "a", "p", "b", "a", "t"],
                ["g", "a", "p", "b", "a", "t"],
                ["k", "a", "b", "b", "a", "d"],
                ["g", "a", "b", "b", "a", "t"],
            ]
    proto_path.write_text(json.dumps(proto_data, indent=2), encoding="utf-8")

    # 1. Without oracle and without config_snapshot -> defaults to DEFAULT_K_MAX_ALTERNATIVES = 4.
    loaded_default = load_synthphylo_bundle(bundle)
    assert loaded_default.underdetermined_target_form_count == 4
    underdet_default = next(
        b
        for b in loaded_default.payload.historical_form_bindings
        if b.target_validity is TargetValidity.UNDERDETERMINED
    )
    assert len(underdet_default.forms) == 4
    assert "K_max=4" in (underdet_default.target_validity_note or "")

    # 2. With config_snapshot.oracle.k_max_alternatives = 2 in manifest (still no oracle file) -> caps at 2.
    manifest_path = bundle / "generation_manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["config_snapshot"] = {"oracle": {"k_max_alternatives": 2}}
    manifest_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")

    loaded_snapshot = load_synthphylo_bundle(bundle)
    assert loaded_snapshot.underdetermined_target_form_count == 2
    underdet_snapshot = next(
        b
        for b in loaded_snapshot.payload.historical_form_bindings
        if b.target_validity is TargetValidity.UNDERDETERMINED
    )
    assert len(underdet_snapshot.forms) == 2
    assert "K_max=2" in (underdet_snapshot.target_validity_note or "")

    # 3. Explicit k_max_alternatives=5 overrides config_snapshot.
    loaded_explicit = load_synthphylo_bundle(bundle, k_max_alternatives=5)
    assert loaded_explicit.underdetermined_target_form_count == 5


def test_unmanifested_renamed_bundle_recovers_family_id_from_truth_and_dc_identifier(
    tmp_path: Path,
) -> None:
    """[MINOR-3] Unmanifested renamed bundles recover family_id from proto_lexicons or CLDF dc:identifier."""
    # Case A: Renamed blind-only unmanifested bundle (no manifest, no truth/) with tree_dataset_scoped.nwk.
    blind_renamed = tmp_path / "completely_renamed_blind_only"
    shutil.copytree(GOLDEN_DIR, blind_renamed)
    (blind_renamed / "generation_manifest.json").unlink()
    shutil.rmtree(blind_renamed / "truth")
    (blind_renamed / "identifiability_oracle.json").unlink()
    shutil.rmtree(blind_renamed / "workbench")

    res_blind_no_targets = load_synthphylo_bundle(blind_renamed, include_targets=False)
    assert res_blind_no_targets.family_id == "SYNTH_GOLDEN_001"
    assert res_blind_no_targets.manifest is None
    assert all(
        lex.variety_id.startswith("SYNTH_GOLDEN_001:")
        for lex in res_blind_no_targets.payload.lexicons
    )
    res_blind_with_targets = load_synthphylo_bundle(blind_renamed, include_targets=True)
    assert res_blind_with_targets.family_id == "SYNTH_GOLDEN_001"
    assert res_blind_with_targets.payload.historical_form_bindings == ()

    # Case B: Unmanifested renamed bundle with dc:identifier removed recovers family_id from proto_lexicons.json.
    truth_renamed = tmp_path / "completely_renamed_from_truth"
    shutil.copytree(GOLDEN_DIR, truth_renamed)
    (truth_renamed / "generation_manifest.json").unlink()
    meta_path = truth_renamed / "cldf" / "Wordlist-metadata.json"
    meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_data.pop("dc:identifier", None)
    meta_path.write_text(json.dumps(meta_data, indent=2), encoding="utf-8")

    res_from_truth = load_synthphylo_bundle(truth_renamed, include_targets=True)
    assert res_from_truth.family_id == "SYNTH_GOLDEN_001"
    assert len(res_from_truth.payload.historical_form_bindings) > 0

    # Case C: Without manifest, truth, or dc:identifier, falls back to bundle_root.name cleanly.
    fallback_dir = tmp_path / "FALLBACK_FOLDER_ID"
    shutil.copytree(truth_renamed, fallback_dir)
    shutil.rmtree(fallback_dir / "truth")
    (fallback_dir / "identifiability_oracle.json").unlink()
    (fallback_dir / "tree_dataset_scoped.nwk").unlink()
    res_fallback = load_synthphylo_bundle(fallback_dir, include_targets=False)
    assert res_fallback.family_id == "FALLBACK_FOLDER_ID"
    assert all(
        lex.variety_id.startswith("FALLBACK_FOLDER_ID:")
        for lex in res_fallback.payload.lexicons
    )


def test_verify_workbench_payload_parity_checks_family_random_seed_and_source_reference(
    tmp_path: Path,
) -> None:
    """[MINOR-5] verify_workbench_payload_parity catches random_seed, family, and source_reference drift."""
    bundle = tmp_path / "SYNTH_PARITY_TIGHT"
    shutil.copytree(GOLDEN_DIR, bundle)
    wb_path = bundle / "workbench" / "SYNTH_GOLDEN_001.payload.json"
    original_text = wb_path.read_text(encoding="utf-8")

    # Baseline passes cleanly.
    verify_workbench_payload_parity(bundle)

    # 1. random_seed mismatch.
    data = json.loads(original_text)
    data["random_seed"] = int(data["random_seed"]) + 1
    wb_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(CLDFIngestionError, match="random_seed mismatch"):
        verify_workbench_payload_parity(bundle)

    # 2. lexicon.family mismatch.
    data = json.loads(original_text)
    data["lexicons"][0]["family"] = "WRONG_FAMILY"
    wb_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(CLDFIngestionError, match="lexicon metadata mismatch"):
        verify_workbench_payload_parity(bundle)

    # 3. Leaf form provenance.source_reference mismatch.
    data = json.loads(original_text)
    data["lexicons"][0]["forms"][0]["provenance"]["source_reference"] = "/abs/path/Wordlist-metadata.json"
    wb_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(CLDFIngestionError, match="lexicon form mismatch"):
        verify_workbench_payload_parity(bundle)

    # 4. Leaf cognate_membership provenance.source_reference mismatch.
    data = json.loads(original_text)
    data["lexicons"][0]["forms"][0]["cognate_memberships"][0]["provenance"]["source_reference"] = "/abs/path/Wordlist-metadata.json"
    wb_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(CLDFIngestionError, match="lexicon form mismatch"):
        verify_workbench_payload_parity(bundle)

    # 5. HistoricalFormBinding source_reference mismatch.
    data = json.loads(original_text)
    data["historical_form_bindings"][0]["source_reference"] = "other/proto_lexicons.json"
    wb_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(CLDFIngestionError, match="historical_form_binding metadata mismatch"):
        verify_workbench_payload_parity(bundle)


