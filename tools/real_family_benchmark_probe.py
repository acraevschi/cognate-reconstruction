#!/usr/bin/env python3
"""Real-family benchmark driver (`B02` / `B04`): freeze, staged gate, resume & evaluation.

Supports both `B02` (`stored-hypothesis`, `max_tokens=32768`, uncached caps) and `B04`
(`stored-hypothesis-v2`, `max_tokens=49152` [`48k`], cached-aware caps) across `burmish`
(`benchmarks/burmish.json`, gate node `maruic`, tones 100% intact) and `polynesian`
(`benchmarks/polynesian.json`, gate node `tongic`, 7 internal nodes):
  - `freeze`: writes `inputs/{price-table.json,provider-config.json,<family>.payload.json}`,
    `source_manifest.json`, and `manifest.<stage>-<family>.json`.
  - `run-stage1`: launches `cli.py infer --stop-after-node <gate_node_id>`.
  - `gate-stage1`: runs `$0` `inspect_run` + `audit_run_directory` on `<gate_node_id>` and
    writes `<run_dir>/gate_stage1.json`.
  - `run-stage2-resume`: verifies `gate_stage1.json` (`usable == True`) and resumes the
    exact same checkpoint directory (`--resume`) under cumulative stage-2 caps.
  - `evaluate`: runs `$0` `audit_run_directory`, official `task02-v1` + `task04-units-v1`
    full-form evaluation, `R06` full-form `compute_corpus_contrast_equivalence`
    (`corpus_bcubed_f1`, `is_bijective_relabelling`), `$0` offline counterfactual assembly
    replay (`tied_confidence_threshold = None` vs `0.5`), and certified `batch_ledger.json`
    via `read_run_resources` (reporting both token-derived uncached upper-bound cost and
    cached-adjusted USD cost).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

try:
    import _bootstrap  # noqa: F401
except ModuleNotFoundError:
    from tools import _bootstrap  # noqa: F401

from cognate_reconstruction.agent.context import ALLOWED_REPORT_EXTENSIONS, AgentContext
from cognate_reconstruction.agent.instructions import (
    load_agent_instructions,
    normalize_inventory_protocol,
)
from cognate_reconstruction.agent.orchestrator import (
    AgentOrchestrator,
    validate_unknown_cost_reserve_usd,
)
from cognate_reconstruction.agent.providers.pricing import (
    load_price_table,
    price_for,
    priced_uncached_cost,
)
from cognate_reconstruction.agent.reconstructor import (
    AgenticNodeReconstructor,
    _apply_overlay,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
)
from cognate_reconstruction.agent.service import ReconstructionService
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.inventory_evidence import column_bindings
from cognate_reconstruction.agent.trajectory import TrajectoryDatasetBuilder
from cognate_reconstruction.alignment.correspondence_sets import (
    unit_set_id,
    unit_set_id_map,
)
from cognate_reconstruction.alignment.short_ids import (
    format_local_set_id,
    is_legacy_local_set_id,
    is_local_set_id,
    short_base36,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.units import evidence_map, source_analyses
from cognate_reconstruction.benchmarks import build_benchmark, definition_path, load_definition
from cognate_reconstruction.benchmarks.ledger import RunResources, batch_totals, read_run_resources
from cognate_reconstruction.evaluation.forward import compute_corpus_contrast_equivalence
from cognate_reconstruction.evaluation.run import (
    evaluate_run,
    evaluate_run_diagnostics,
    load_result_or_summary,
    step_from_artifact,
)
from cognate_reconstruction.evaluation.usability import tool_exchanges
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.inspect_run import inspect_run
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.historical import HistoricalFormRole
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.inventory import (
    AlignmentOverride,
    CommittedProtoInventory,
    tolerant_legacy_deserialization,
)
from cognate_reconstruction.schemas.lexicon import LexicalForm
from cognate_reconstruction.schemas.phoneme_classes import (
    PHONEME_CLASS_MODES,
    load_phoneme_classes_file,
)
from cognate_reconstruction.schemas.rules import AnchorPolicy
from cognate_reconstruction.schemas.traversal import ReconstructionStep
from cognate_reconstruction.synthesis.diagnostics import build_explicit_case, load_explicit_case
from cognate_reconstruction.traversal import (
    CheckpointStore,
    ProtoInventoryAssembler,
    RuleBasedReconstructor,
)
from cognate_reconstruction.traversal.assembly_provenance import identify_peripheral_spans
from cognate_reconstruction.traversal.beam import BeamPolicy, beam_to_lexicon, make_leaf_beam
from cognate_reconstruction.tree import assign_node_ids, parse_newick, postorder_groups

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_DIR = ROOT / "runs/experiments/b02-burmish-gemini-benchmark"
BURMISH_DEFINITION = ROOT / "benchmarks/burmish.json"
POLYNESIAN_DEFINITION = ROOT / "benchmarks/polynesian.json"
GEMINI_PRICE_TABLE = ROOT / "examples/pricing/gemini-3.8-flash.price-table.json"

LOCAL_ONLY = (
    "tools/failure_audit.py",
    "tests/workbench/test_failure_audit.py",
    "tests/fixtures/failure_audit/",
)

SUPPORTED_STAGES = ("B02", "B04", "B06", "B07", "B08", "B09")
B07_DEFAULT_REPORT_EXTENSIONS: tuple[str, ...] = (
    "assembly_provenance",
    "context_association",
)
SUPPORTED_FAMILIES = ("burmish", "polynesian")
SUPPORTED_PROTOCOLS = ("stored-hypothesis", "stored-hypothesis-v2")
B02_DEFAULT_PROTOCOL = "stored-hypothesis"
B04_DEFAULT_PROTOCOL = "stored-hypothesis"

ARM_NAME = "burmish-gemini"
POLYNESIAN_ARM_NAME = "polynesian-gemini"
RUN_ID = "b02-burmish-gemini"
MODEL = "gemini-3.8-flash"
PRESET = "gemini"
HARNESS_MODEL = "gemini/gemini-3.8-flash"
REASONING_EFFORT = "medium"
TEMPERATURE = 1.0
TIMEOUT_SECONDS = 300
MAX_OUTPUT_TOKENS = 32_768
B04_MAX_OUTPUT_TOKENS = 49_152
CONTEXT_LIMIT_TOKENS = 1_048_576
TIED_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_LIVE_BEAM_POLICY = BeamPolicy(
    tied_confidence_threshold=TIED_CONFIDENCE_THRESHOLD,
)
B08_DEFAULT_BEAM_POLICY = BeamPolicy(
    normalize_column_outcomes=True,
    soft_unequal_alternatives=True,
    expand_single_unit_residue_ties=True,
    tied_confidence_threshold=None,
)
B09_DEFAULT_BEAM_POLICY = BeamPolicy(
    normalize_column_outcomes=True,
    soft_unequal_alternatives=True,
    expand_single_unit_residue_ties=True,
    tied_confidence_threshold=None,
    survey_child_beam_top_k=3,
    max_group_deviations=1,
    peripheral_residue_policy="cladistic_tie",
)
B09_DEFAULT_PHONEME_CLASS_MODE = "model"
P3_CLADISTIC_TIE_BEAM_POLICY = BeamPolicy(
    normalize_column_outcomes=True,
    soft_unequal_alternatives=True,
    expand_single_unit_residue_ties=True,
    tied_confidence_threshold=None,
    peripheral_residue_policy="cladistic_tie",
)
COMPACTION_WATERMARK_TOKENS = 256_000
DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS = 400_000
LOCAL_QWEN_WATERMARK_TOKENS = 96_000
MAX_TURNS = 36
MAX_TOOL_CALLS = 64
MAX_TOTAL_TURNS = 108
POLYNESIAN_INTERNAL_NODE_COUNT = 7
POLYNESIAN_MAX_TOTAL_TURNS = MAX_TURNS * POLYNESIAN_INTERNAL_NODE_COUNT
BEAM_WIDTH = 5
GATE_NODE_ID = "maruic"
BURMISH_GATE_NODE_ID = "maruic"
POLYNESIAN_GATE_NODE_ID = "tongic"

STAGE1_CAPS = {
    "stop_after_node": GATE_NODE_ID,
    "max_turns": MAX_TURNS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "max_run_seconds": 1500.0,
    "max_total_cost_usd": 3.50,
}

STAGE2_CUMULATIVE_CAPS = {
    "stop_after_node": None,
    "max_turns": MAX_TURNS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "max_run_seconds": 3600.0,
    "max_total_cost_usd": 8.50,
}

B04_BURMISH_STAGE1_CAPS = {
    "stop_after_node": BURMISH_GATE_NODE_ID,
    "max_turns": MAX_TURNS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "max_run_seconds": 1500.0,
    "max_total_cost_usd": 2.50,
}

B04_BURMISH_STAGE2_CUMULATIVE_CAPS = {
    "stop_after_node": None,
    "max_turns": MAX_TURNS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "max_run_seconds": 3600.0,
    "max_total_cost_usd": 6.50,
}

POLYNESIAN_STAGE1_CAPS = {
    "stop_after_node": POLYNESIAN_GATE_NODE_ID,
    "max_turns": MAX_TURNS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "max_run_seconds": 1200.0,
    "max_total_cost_usd": 2.00,
}

POLYNESIAN_STAGE2_CUMULATIVE_CAPS = {
    "stop_after_node": None,
    "max_turns": MAX_TURNS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "max_run_seconds": 3600.0,
    "max_total_cost_usd": 6.00,
}

B06_POLYNESIAN_STAGE1_CAPS = {
    "stop_after_node": POLYNESIAN_GATE_NODE_ID,
    "max_turns": MAX_TURNS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "max_run_seconds": 1500.0,
    "max_total_cost_usd": 2.50,
}

B06_POLYNESIAN_STAGE2_CUMULATIVE_CAPS = {
    "stop_after_node": None,
    "max_turns": MAX_TURNS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "max_run_seconds": 3750.0,
    "max_total_cost_usd": 8.50,
}

B09_BURMISH_STAGE1_CAPS = {
    "stop_after_node": BURMISH_GATE_NODE_ID,
    "max_turns": MAX_TURNS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "max_run_seconds": 1500.0,
    "max_total_cost_usd": 1.75,
}

B09_BURMISH_STAGE2_CUMULATIVE_CAPS = {
    "stop_after_node": None,
    "max_turns": MAX_TURNS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "max_run_seconds": 3600.0,
    "max_total_cost_usd": 4.50,
}

B09_POLYNESIAN_STAGE1_CAPS = {
    "stop_after_node": POLYNESIAN_GATE_NODE_ID,
    "max_turns": MAX_TURNS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "max_run_seconds": 1500.0,
    "max_total_cost_usd": 1.75,
}

B09_POLYNESIAN_STAGE2_CUMULATIVE_CAPS = {
    "stop_after_node": None,
    "max_turns": MAX_TURNS,
    "max_tool_calls": MAX_TOOL_CALLS,
    "max_run_seconds": 3750.0,
    "max_total_cost_usd": 6.50,
}

HARD_COST_CEILING_USD = 10.00
HARD_WALL_CEILING_SECONDS = 3900.0
WALL_OVERHEAD_SECONDS = 150.0
LEDGER_VERSION = "r02-ledger-v1"
EVENTS_FILE = "batch_events.jsonl"
LEDGER_FILE = "batch_ledger.json"
GATE_FILE = "gate_stage1.json"
EVALUATION_FILE = "evaluation.json"

TONE_TOKEN_PATTERN = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+")

BURMISH_DATASET_SUMMARY: dict[str, Any] = {
    "definition_path": "benchmarks/burmish.json",
    "definition_sha256": "fb9cd9660f08dea3d4d69bf5b7e82a1c345b6143d8f08039b089041d1856128d",
    "normalized_tree_newick": (
        "(('hillburmish:Atsi','hillburmish:Bola','hillburmish:Lashi','hillburmish:Maru')maruic,"
        "('hillburmish:AchangLongchuan','hillburmish:Xiandao','hillburmish:Rangoon')burmic)proto_burmish;"
    ),
    "normalized_tree_sha256": "fa7b48177b087cf728295be4a5ef163b9001ab69b2f6f6f9aa7cb776d7343f5c",
    "tones_policy": "preserved_100_percent_intact_no_tone_stripping",
    "postorder_internal_nodes": [
        {
            "node_id": "maruic",
            "children": [
                "hillburmish:Atsi",
                "hillburmish:Bola",
                "hillburmish:Lashi",
                "hillburmish:Maru",
            ],
            "leaf_count": 4,
            "target_binding": None,
            "units_v2_leaf_beam_inventory": {
                "local_csu_sets": 738,
                "recurrence_csp_patterns": 320,
                "recurrence_support_ge_2": 113,
                "candidate_tuples": 91,
                "projected_columns": 2460,
            },
        },
        {
            "node_id": "burmic",
            "children": [
                "hillburmish:AchangLongchuan",
                "hillburmish:Xiandao",
                "hillburmish:Rangoon",
            ],
            "leaf_count": 3,
            "target_binding": {
                "source_variety_id": "hillburmish:OldBurmese",
                "gold_evidence_kind": "attested",
                "target_validity": "provisional_proxy",
                "concept_count": 37,
                "form_count": 38,
                "multi_variant_concept_count": 1,
            },
            "units_v2_leaf_beam_inventory": {
                "local_csu_sets": 543,
                "recurrence_csp_patterns": 210,
                "recurrence_support_ge_2": 90,
                "candidate_tuples": 57,
                "projected_columns": 926,
            },
        },
        {
            "node_id": "proto_burmish",
            "children": ["maruic", "burmic"],
            "leaf_count": 7,
            "target_binding": {
                "source_variety_id": "hillburmish:ProtoBurmish",
                "gold_evidence_kind": "reconstructed",
                "target_validity": "validated_target",
                "concept_count": 54,
                "form_count": 92,
                "multi_variant_concept_count": 23,
            },
            "units_v2_identity_child_beam_inventory": {
                "local_csu_sets": 1823,
                "recurrence_csp_patterns": 419,
                "recurrence_support_ge_2": 207,
                "candidate_tuples": 588,
                "projected_columns": 7720,
            },
        },
    ],
}

DETERMINISTIC_CEILINGS_TONES_INTACT: dict[str, Any] = {
    "beam_width": 5,
    "alignment_reading": (
        "LingPy global SCA, boundaries='include', tones 100% intact, "
        "legacy_whole_string leaf beams in oracle_ceiling.py"
    ),
    "proto_burmish": {
        "evaluated_concepts": 54,
        "selection_bar_exact": 0,
        "oracle_context_free": {
            "top_exact": 6,
            "top_exact_rate": 0.111111,
            "beam_exact": 15,
            "beam_exact_rate": 0.277778,
            "mean_top_ned": 0.440667,
            "mean_beam_ned": 0.291902,
            "mean_top_bcubed_f1": 0.917117,
            "rules_written": 233,
        },
        "oracle_contextual": {
            "top_exact": 23,
            "top_exact_rate": 0.425926,
            "beam_exact": 32,
            "beam_exact_rate": 0.592593,
            "mean_top_ned": 0.233113,
            "mean_beam_ned": 0.137654,
            "mean_top_bcubed_f1": 0.967266,
            "rules_written": 493,
            "fallback_branches": 1,
        },
        "oracle_assembly": {
            "top_exact": 49,
            "top_exact_rate": 0.907407,
            "beam_exact": 49,
            "beam_exact_rate": 0.907407,
            "mean_top_ned": 0.040432,
            "mean_beam_ned": 0.040432,
            "mean_top_bcubed_f1": 0.992593,
            "commitments_written": 527,
            "mean_unaccounted_column_rate": 0.0,
        },
        "assembly_ceiling": {
            "flat_reachable": 5,
            "flat_rate": 0.092593,
            "node_local_reachable": 6,
            "node_local_rate": 0.111111,
            "free_choice_vacuous": 54,
        },
    },
    "burmic_provisional_proxy": {
        "evaluated_concepts": 37,
        "selection_bar_exact": 0,
        "oracle_context_free": {
            "top_exact": 10,
            "top_exact_rate": 0.27027,
            "beam_exact": 16,
            "beam_exact_rate": 0.432432,
            "mean_top_ned": 0.324592,
            "mean_beam_ned": 0.208462,
            "mean_top_bcubed_f1": 0.966076,
            "rules_written": 179,
        },
        "oracle_contextual": {
            "top_exact": 13,
            "top_exact_rate": 0.351351,
            "beam_exact": 19,
            "beam_exact_rate": 0.513514,
            "mean_top_ned": 0.276737,
            "mean_beam_ned": 0.143962,
            "mean_top_bcubed_f1": 0.968754,
            "rules_written": 341,
            "fallback_branches": 0,
        },
        "oracle_assembly": {
            "top_exact": 27,
            "top_exact_rate": 0.72973,
            "beam_exact": 27,
            "beam_exact_rate": 0.72973,
            "mean_top_ned": 0.077917,
            "mean_beam_ned": 0.077917,
            "mean_top_bcubed_f1": 0.976605,
            "commitments_written": 323,
            "mean_unaccounted_column_rate": 0.167485,
        },
        "assembly_ceiling": {
            "flat_reachable": 4,
            "flat_rate": 0.108108,
            "node_local_reachable": 4,
            "node_local_rate": 0.108108,
            "free_choice_vacuous": 34,
        },
    },
}

PRE_R01_BANKED_SWEEPS: dict[str, Any] = {
    "model": "gemini/gemini-3.7-flash",
    "r06_reference_convention": (
        "per-concept TargetConceptEvaluation.nearest_target_segments from task02-v1 "
        "compare_to_nearest(top_candidate_segments, target_segment_alternatives), tones 100% intact"
    ),
    "seeds": {
        "burmish-gemini-t36-r2/seed-00": {
            "configuration_sha256": "147f4fe2334eb494e64dae0089adf373bacb8dfaab7879b4a3199fb93aef59ec",
            "nodes_committed": 2,
            "fallback_nodes": ["maruic"],
            "turns": 70,
            "tool_calls": 70,
            "failed_tool_calls": 14,
            "input_tokens": 10993316,
            "cached_input_tokens": 9068585,
            "output_tokens": 187813,
            "recorded_cost_usd": 2.827991,
            "proto_burmish": {
                "n": 54,
                "top_exact": 0,
                "beam_exact": 0,
                "mean_ned": 0.707279,
                "mean_beam_ned": 0.672083,
                "word_bcubed_f1": 0.861123,
                "cognate_unit_exact_scored": 0,
                "corpus_bcubed_precision": 0.436447,
                "corpus_bcubed_recall": 0.353021,
                "corpus_bcubed_f1": 0.390326,
                "is_bijective_relabelling": False,
            },
            "burmic": {
                "n": 37,
                "top_exact": 0,
                "beam_exact": 0,
                "mean_ned": 0.672351,
                "mean_beam_ned": 0.672351,
                "word_bcubed_f1": 0.9611,
                "cognate_unit_exact_scored": 0,
                "corpus_bcubed_precision": 0.497648,
                "corpus_bcubed_recall": 0.450734,
                "corpus_bcubed_f1": 0.473031,
                "is_bijective_relabelling": False,
            },
        },
        "burmish-gemini-t36-r2/seed-01": {
            "configuration_sha256": "147f4fe2334eb494e64dae0089adf373bacb8dfaab7879b4a3199fb93aef59ec",
            "nodes_committed": 3,
            "fallback_nodes": [],
            "turns": 68,
            "tool_calls": 68,
            "failed_tool_calls": 9,
            "input_tokens": 8603720,
            "cached_input_tokens": 7106853,
            "output_tokens": 144557,
            "recorded_cost_usd": 2.197753,
            "proto_burmish": {
                "n": 54,
                "top_exact": 0,
                "beam_exact": 0,
                "mean_ned": 0.706526,
                "mean_beam_ned": 0.706526,
                "word_bcubed_f1": 0.889002,
                "cognate_unit_exact_scored": 0,
                "corpus_bcubed_precision": 0.48792,
                "corpus_bcubed_recall": 0.458766,
                "corpus_bcubed_f1": 0.472894,
                "is_bijective_relabelling": False,
            },
            "burmic": {
                "n": 37,
                "top_exact": 1,
                "top_exact_rate": 0.027027,
                "beam_exact": 1,
                "mean_ned": 0.666645,
                "mean_beam_ned": 0.666645,
                "word_bcubed_f1": 0.9611,
                "cognate_unit_exact_scored": 0,
                "corpus_bcubed_precision": 0.509023,
                "corpus_bcubed_recall": 0.407705,
                "corpus_bcubed_f1": 0.452765,
                "is_bijective_relabelling": False,
            },
        },
        "burmish-gemini-t36-r3/seed-00": {
            "configuration_sha256": "517718f2f5fcf856ce0a4b00df2607ece3442d874b4d3fd9eb298894ee5c0234",
            "nodes_committed": 3,
            "fallback_nodes": [],
            "turns": 56,
            "tool_calls": 57,
            "failed_tool_calls": 7,
            "input_tokens": 6129945,
            "cached_input_tokens": 4685875,
            "output_tokens": 133648,
            "recorded_cost_usd": 1.935673,
            "proto_burmish": {
                "n": 54,
                "top_exact": 0,
                "beam_exact": 0,
                "mean_ned": 0.738608,
                "mean_beam_ned": 0.738608,
                "word_bcubed_f1": 0.857031,
                "cognate_unit_exact_scored": 0,
                "corpus_bcubed_precision": 0.438775,
                "corpus_bcubed_recall": 0.358123,
                "corpus_bcubed_f1": 0.394367,
                "is_bijective_relabelling": False,
            },
            "burmic": {
                "n": 37,
                "top_exact": 0,
                "beam_exact": 0,
                "mean_ned": 0.714843,
                "mean_beam_ned": 0.714843,
                "word_bcubed_f1": 0.957849,
                "cognate_unit_exact_scored": 0,
                "corpus_bcubed_precision": 0.478188,
                "corpus_bcubed_recall": 0.414191,
                "corpus_bcubed_f1": 0.443895,
                "is_bijective_relabelling": False,
            },
        },
        "burmish-gemini-t36-r3/seed-01": {
            "configuration_sha256": "517718f2f5fcf856ce0a4b00df2607ece3442d874b4d3fd9eb298894ee5c0234",
            "nodes_committed": 3,
            "fallback_nodes": [],
            "turns": 60,
            "tool_calls": 60,
            "failed_tool_calls": 5,
            "input_tokens": 7185950,
            "cached_input_tokens": 6092787,
            "output_tokens": 137682,
            "recorded_cost_usd": 1.793139,
            "proto_burmish": {
                "n": 54,
                "top_exact": 0,
                "beam_exact": 0,
                "mean_ned": 0.689469,
                "mean_beam_ned": 0.689469,
                "word_bcubed_f1": 0.890353,
                "cognate_unit_exact_scored": 0,
                "corpus_bcubed_precision": 0.472987,
                "corpus_bcubed_recall": 0.483164,
                "corpus_bcubed_f1": 0.478021,
                "is_bijective_relabelling": False,
            },
            "burmic": {
                "n": 37,
                "top_exact": 0,
                "beam_exact": 0,
                "mean_ned": 0.682561,
                "mean_beam_ned": 0.682561,
                "word_bcubed_f1": 0.961427,
                "cognate_unit_exact_scored": 0,
                "corpus_bcubed_precision": 0.520808,
                "corpus_bcubed_recall": 0.490494,
                "corpus_bcubed_f1": 0.505197,
                "is_bijective_relabelling": False,
            },
        },
    },
    "aggregate_4_seeds": {
        "nodes_committed_over_attempted": "11/12",
        "proto_burmish": {
            "repeated_evaluations": 216,
            "top_exact": 0,
            "beam_exact": 0,
            "mean_ned": 0.710471,
            "sd_ned": 0.020482,
            "mean_word_bcubed_f1": 0.874377,
            "sd_word_bcubed_f1": 0.017754,
            "mean_corpus_bcubed_precision": 0.459032,
            "mean_corpus_bcubed_recall": 0.413269,
            "mean_corpus_bcubed_f1": 0.433902,
            "sd_corpus_bcubed_f1": 0.048058,
            "any_bijective_relabelling": False,
        },
        "burmic": {
            "repeated_evaluations": 148,
            "top_exact": 1,
            "beam_exact": 1,
            "mean_ned": 0.6841,
            "sd_ned": 0.021527,
            "mean_word_bcubed_f1": 0.960369,
            "sd_word_bcubed_f1": 0.001687,
            "mean_corpus_bcubed_precision": 0.501417,
            "mean_corpus_bcubed_recall": 0.440781,
            "mean_corpus_bcubed_f1": 0.468722,
            "sd_corpus_bcubed_f1": 0.027203,
            "any_bijective_relabelling": False,
        },
    },
}


POLYNESIAN_DATASET_SUMMARY: dict[str, Any] = {
    "definition_path": "benchmarks/polynesian.json",
    "definition_sha256": "ad2c8648c1408c5a52272d02d7fd63421354e49fabb95533ab1dd63384e41fb1",
    "normalized_tree_newick": (
        "(('walworthpolynesian:Tongan','walworthpolynesian:Niuean')tongic,"
        "('walworthpolynesian:Samoan',('walworthpolynesian:EastFutuna','walworthpolynesian:EastUvea')futunic,"
        "(('walworthpolynesian:Hawaiian','walworthpolynesian:NorthMarquesan')marquesic,"
        "('walworthpolynesian:Maori','walworthpolynesian:Tahitian','walworthpolynesian:Rarotongan')tahitic)"
        "central_eastern)nuclear_polynesian)proto_polynesian;"
    ),
    "normalized_tree_sha256": "7f17a4852c01afd3f943c67b9cd8889f2c22d92fce298f6aea9596cc70413559",
    "tones_policy": "not_applicable_non_tonal_family",
    "postorder_internal_nodes": [
        {
            "node_id": "tongic",
            "children": ["walworthpolynesian:Tongan", "walworthpolynesian:Niuean"],
            "leaf_count": 2,
            "target_binding": None,
        },
        {
            "node_id": "futunic",
            "children": ["walworthpolynesian:EastFutuna", "walworthpolynesian:EastUvea"],
            "leaf_count": 2,
            "target_binding": None,
        },
        {
            "node_id": "marquesic",
            "children": ["walworthpolynesian:Hawaiian", "walworthpolynesian:NorthMarquesan"],
            "leaf_count": 2,
            "target_binding": None,
        },
        {
            "node_id": "tahitic",
            "children": [
                "walworthpolynesian:Maori",
                "walworthpolynesian:Tahitian",
                "walworthpolynesian:Rarotongan",
            ],
            "leaf_count": 3,
            "target_binding": None,
        },
        {
            "node_id": "central_eastern",
            "children": ["marquesic", "tahitic"],
            "leaf_count": 5,
            "target_binding": None,
        },
        {
            "node_id": "nuclear_polynesian",
            "children": ["walworthpolynesian:Samoan", "futunic", "central_eastern"],
            "leaf_count": 8,
            "target_binding": None,
        },
        {
            "node_id": "proto_polynesian",
            "children": ["tongic", "nuclear_polynesian"],
            "leaf_count": 10,
            "target_binding": {
                "source_variety_id": "walworthpolynesian:Polynesian",
                "gold_evidence_kind": "reconstructed",
                "target_validity": None,
                "concept_count": 46,
                "form_count": 50,
                "multi_variant_concept_count": 2,
            },
        },
    ],
}


@dataclass(frozen=True)
class BenchmarkProfile:
    stage: str
    family: str
    protocol: str
    max_output_tokens: int
    arm_name: str
    run_id: str
    gate_node_id: str
    payload_filename: str
    default_definition: Path
    max_total_turns: int
    stage1_caps: dict[str, Any]
    stage2_caps: dict[str, Any]
    expected_stage1_cached_range: tuple[float, float]
    expected_stage2_cached_range: tuple[float, float]
    tones_required: bool
    manifest_filename: str
    report_extensions: tuple[str, ...] = ()
    beam_policy: BeamPolicy = DEFAULT_LIVE_BEAM_POLICY
    phoneme_class_mode: str = "off"
    phoneme_classes_file: str | None = None


def _normalize_report_extensions(raw: Sequence[str]) -> tuple[str, ...]:
    if isinstance(raw, (str, bytes)):
        raise ValueError(
            "report_extensions must be a sequence of extension names, not a bare string"
        )
    normalized = tuple(sorted(set(raw)))
    unknown = sorted(set(normalized) - ALLOWED_REPORT_EXTENSIONS)
    if unknown:
        raise ValueError(
            f"Unsupported report extension(s): {unknown}; "
            f"allowed: {sorted(ALLOWED_REPORT_EXTENSIONS)}"
        )
    return normalized


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _load_instructions(protocol: str = B02_DEFAULT_PROTOCOL) -> str:
    try:
        return load_agent_instructions(inventory_protocol=protocol)
    except TypeError:
        return load_agent_instructions()


def postorder_internal_node_ids(payload: WorkbenchPayload) -> tuple[str, ...]:
    """Return internal node IDs in exact post-order traversal order (`parse_newick` + `postorder_groups`)."""
    dataset = ingest_payload(payload)
    root = parse_newick(dataset.tree.newick)
    ids = assign_node_ids(root)
    return tuple(ids[id(parent)] for _, parent in postorder_groups(root))


def _find_frozen_manifest(
    experiment_dir: Path,
    *,
    stage: str | None = None,
    family: str | None = None,
) -> dict[str, Any] | None:
    if not experiment_dir.is_dir():
        return None
    candidates = sorted(experiment_dir.glob("manifest.*.json"))
    if not candidates:
        return None
    if stage and family:
        exact = experiment_dir / f"manifest.{stage.lower()}-{family.lower()}.json"
        if exact.is_file():
            candidates = [exact]
    elif family:
        fam_matches = [p for p in candidates if f"-{family.lower()}.json" in p.name.lower()]
        if fam_matches:
            candidates = fam_matches
    elif stage:
        stg_matches = [p for p in candidates if f"manifest.{stage.lower()}-" in p.name.lower()]
        if stg_matches:
            candidates = stg_matches
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            return data
    return None


def _infer_family_from_manifest(manifest: Mapping[str, Any] | None) -> str | None:
    if not isinstance(manifest, Mapping):
        return None
    explicit = manifest.get("family")
    if isinstance(explicit, str) and explicit.lower() in SUPPORTED_FAMILIES:
        return explicit.lower()
    arm_map = manifest.get("arm")
    if isinstance(arm_map, Mapping):
        if POLYNESIAN_ARM_NAME in arm_map:
            return "polynesian"
        if ARM_NAME in arm_map:
            return "burmish"
    defn = str(manifest.get("definition") or "").lower()
    if "polynesian" in defn:
        return "polynesian"
    if "burmish" in defn:
        return "burmish"
    return None


def resolve_benchmark_profile(
    experiment_dir: Path = DEFAULT_EXPERIMENT_DIR,
    *,
    stage: str | None = None,
    family: str | None = None,
    protocol: str | None = None,
    max_output_tokens: int | None = None,
    report_extensions: Sequence[str] | None = None,
    beam_policy: BeamPolicy | None = None,
    phoneme_class_mode: str | None = None,
    phoneme_classes_file: str | None = None,
    definition: str | Path | None = None,
    ignore_frozen_manifest: bool = False,
) -> BenchmarkProfile:
    """Resolve stage (`B02`/`B04`/`B06`/`B07`/`B08`/`B09`), family (`burmish`/`polynesian`), protocol, and caps."""
    manifest = (
        None
        if ignore_frozen_manifest
        else _find_frozen_manifest(experiment_dir, stage=stage, family=family)
    )

    if stage is not None:
        resolved_stage = stage.upper()
    elif isinstance(manifest, Mapping) and str(manifest.get("stage", "")).upper() in SUPPORTED_STAGES:
        resolved_stage = str(manifest["stage"]).upper()
    elif experiment_dir.name.lower().startswith("b09"):
        resolved_stage = "B09"
    elif experiment_dir.name.lower().startswith("b08"):
        resolved_stage = "B08"
    elif experiment_dir.name.lower().startswith("b07"):
        resolved_stage = "B07"
    elif experiment_dir.name.lower().startswith("b06"):
        resolved_stage = "B06"
    elif experiment_dir.name.lower().startswith("b04-"):
        resolved_stage = "B04"
    else:
        resolved_stage = "B02"
    if resolved_stage not in SUPPORTED_STAGES:
        raise ValueError(f"Unsupported stage {stage!r}; expected one of {SUPPORTED_STAGES}")

    manifest_family = _infer_family_from_manifest(manifest)
    if family is not None:
        resolved_family = family.lower()
    elif manifest_family is not None:
        resolved_family = manifest_family
    elif definition is not None and "polynesian" in Path(definition).name.lower():
        resolved_family = "polynesian"
    elif (
        (experiment_dir / "inputs" / "polynesian.payload.json").is_file()
        and not (experiment_dir / "inputs" / "burmish.payload.json").is_file()
    ):
        resolved_family = "polynesian"
    elif "polynesian" in experiment_dir.name.lower():
        resolved_family = "polynesian"
    else:
        resolved_family = "burmish"
    if resolved_family not in SUPPORTED_FAMILIES:
        raise ValueError(f"Unsupported family {family!r}; expected one of {SUPPORTED_FAMILIES}")

    if protocol is not None:
        resolved_protocol = protocol
    elif isinstance(manifest, Mapping) and manifest.get("native_profile") in SUPPORTED_PROTOCOLS:
        resolved_protocol = str(manifest["native_profile"])
    elif resolved_stage in {"B04", "B06", "B07", "B08", "B09"}:
        resolved_protocol = B04_DEFAULT_PROTOCOL
    else:
        resolved_protocol = B02_DEFAULT_PROTOCOL
    if resolved_protocol not in SUPPORTED_PROTOCOLS:
        raise ValueError(f"Unsupported protocol {protocol!r}; expected one of {SUPPORTED_PROTOCOLS}")
    resolved_protocol = normalize_inventory_protocol(resolved_protocol)

    arm_name = POLYNESIAN_ARM_NAME if resolved_family == "polynesian" else ARM_NAME
    manifest_arm = (
        (manifest.get("arm") or {}).get(arm_name)
        if isinstance(manifest, Mapping) and isinstance(manifest.get("arm"), Mapping)
        else None
    )
    if max_output_tokens is not None:
        resolved_max_output = int(max_output_tokens)
    elif isinstance(manifest_arm, Mapping) and isinstance(manifest_arm.get("max_output_tokens"), int):
        resolved_max_output = int(manifest_arm["max_output_tokens"])
    elif resolved_stage in {"B04", "B06", "B07", "B08", "B09"}:
        resolved_max_output = B04_MAX_OUTPUT_TOKENS
    else:
        resolved_max_output = MAX_OUTPUT_TOKENS
    if resolved_max_output <= 0:
        raise ValueError(f"max_output_tokens must be positive, got {resolved_max_output}")

    manifest_upgrades = (
        manifest.get("runtime_upgrades")
        if isinstance(manifest, Mapping) and isinstance(manifest.get("runtime_upgrades"), Mapping)
        else None
    )
    manifest_extensions = (
        manifest_upgrades.get("report_extensions")
        if isinstance(manifest_upgrades, Mapping)
        else None
    )
    if report_extensions is not None:
        resolved_report_extensions = _normalize_report_extensions(report_extensions)
    elif isinstance(manifest_extensions, (list, tuple)):
        resolved_report_extensions = _normalize_report_extensions(manifest_extensions)
    elif resolved_stage in {"B07", "B08", "B09"}:
        resolved_report_extensions = B07_DEFAULT_REPORT_EXTENSIONS
    else:
        resolved_report_extensions = ()

    manifest_beam_policy = (
        manifest_upgrades.get("beam_policy")
        if isinstance(manifest_upgrades, Mapping)
        else None
    )
    if beam_policy is not None:
        if not isinstance(beam_policy, BeamPolicy):
            raise ValueError("beam_policy must be a BeamPolicy instance")
        resolved_beam_policy = beam_policy
    elif isinstance(manifest_beam_policy, Mapping):
        resolved_beam_policy = BeamPolicy(
            normalize_column_outcomes=bool(
                manifest_beam_policy.get("normalize_column_outcomes", False)
            ),
            soft_unequal_alternatives=bool(
                manifest_beam_policy.get("soft_unequal_alternatives", False)
            ),
            expand_single_unit_residue_ties=bool(
                manifest_beam_policy.get("expand_single_unit_residue_ties", False)
            ),
            tied_confidence_threshold=manifest_beam_policy.get(
                "tied_confidence_threshold", None
            ),
            survey_child_beam_top_k=manifest_beam_policy.get(
                "survey_child_beam_top_k", None
            ),
            max_group_deviations=manifest_beam_policy.get(
                "max_group_deviations", None
            ),
            peripheral_residue_policy=manifest_beam_policy.get(
                "peripheral_residue_policy", "witness_default"
            ),
        )
    elif resolved_stage == "B09":
        resolved_beam_policy = B09_DEFAULT_BEAM_POLICY
    elif resolved_stage == "B08":
        resolved_beam_policy = B08_DEFAULT_BEAM_POLICY
    else:
        resolved_beam_policy = DEFAULT_LIVE_BEAM_POLICY

    manifest_pclass_mode = (
        manifest_upgrades.get("phoneme_class_mode")
        if isinstance(manifest_upgrades, Mapping)
        else None
    )
    if phoneme_class_mode is not None:
        resolved_phoneme_class_mode = str(phoneme_class_mode)
    elif isinstance(manifest_pclass_mode, str) and manifest_pclass_mode:
        resolved_phoneme_class_mode = manifest_pclass_mode
    elif resolved_stage == "B09":
        resolved_phoneme_class_mode = B09_DEFAULT_PHONEME_CLASS_MODE
    else:
        resolved_phoneme_class_mode = "off"
    if resolved_phoneme_class_mode not in PHONEME_CLASS_MODES:
        raise ValueError(
            f"Unsupported phoneme_class_mode {resolved_phoneme_class_mode!r}; "
            f"expected one of {PHONEME_CLASS_MODES}"
        )

    manifest_pclass_file = (
        manifest_upgrades.get("phoneme_classes_file")
        if isinstance(manifest_upgrades, Mapping)
        else None
    )
    if phoneme_classes_file is not None:
        resolved_phoneme_classes_file: str | None = str(phoneme_classes_file)
    elif (
        resolved_phoneme_class_mode == "file"
        and isinstance(manifest_pclass_file, str)
        and manifest_pclass_file
    ):
        resolved_phoneme_classes_file = manifest_pclass_file
    else:
        resolved_phoneme_classes_file = None

    if resolved_phoneme_class_mode == "file" and not resolved_phoneme_classes_file:
        raise ValueError(
            "--phoneme-classes-file PATH is required when phoneme_class_mode='file'"
        )
    if resolved_phoneme_class_mode != "file" and resolved_phoneme_classes_file is not None:
        raise ValueError(
            "--phoneme-classes-file is only valid with phoneme_class_mode='file'"
        )

    default_run_prefix = (
        "b06b"
        if resolved_stage == "B06" and experiment_dir.name.lower().startswith("b06b-")
        else resolved_stage.lower()
    )
    run_id = (
        str(manifest_arm["run_id"])
        if isinstance(manifest_arm, Mapping) and isinstance(manifest_arm.get("run_id"), str)
        else f"{default_run_prefix}-{resolved_family}-gemini"
    )
    if resolved_family == "polynesian":
        gate_node_id = POLYNESIAN_GATE_NODE_ID
        payload_filename = "polynesian.payload.json"
        default_definition = POLYNESIAN_DEFINITION
        max_total_turns = POLYNESIAN_MAX_TOTAL_TURNS
        if resolved_stage == "B09":
            stage1_caps = dict(B09_POLYNESIAN_STAGE1_CAPS)
            stage2_caps = dict(B09_POLYNESIAN_STAGE2_CUMULATIVE_CAPS)
            expected_s1_range = (0.35, 0.90)
            expected_s2_range = (3.50, 5.50)
        elif resolved_stage in {"B06", "B07", "B08"}:
            stage1_caps = dict(B06_POLYNESIAN_STAGE1_CAPS)
            stage2_caps = dict(B06_POLYNESIAN_STAGE2_CUMULATIVE_CAPS)
            expected_s1_range = (0.35, 0.90)
            expected_s2_range = (3.50, 5.50)
        else:
            stage1_caps = dict(POLYNESIAN_STAGE1_CAPS)
            stage2_caps = dict(POLYNESIAN_STAGE2_CUMULATIVE_CAPS)
            expected_s1_range = (0.35, 0.90)
            expected_s2_range = (1.50, 3.50)
        tones_required = False
    else:
        gate_node_id = BURMISH_GATE_NODE_ID
        payload_filename = "burmish.payload.json"
        default_definition = BURMISH_DEFINITION
        max_total_turns = MAX_TOTAL_TURNS
        if resolved_stage == "B09":
            stage1_caps = dict(B09_BURMISH_STAGE1_CAPS)
            stage2_caps = dict(B09_BURMISH_STAGE2_CUMULATIVE_CAPS)
            expected_s1_range = (0.60, 1.50)
            expected_s2_range = (2.00, 4.00)
        elif resolved_stage in {"B04", "B06", "B07", "B08"}:
            stage1_caps = dict(B04_BURMISH_STAGE1_CAPS)
            stage2_caps = dict(B04_BURMISH_STAGE2_CUMULATIVE_CAPS)
            expected_s1_range = (0.60, 1.50)
            expected_s2_range = (2.00, 4.50)
        else:
            stage1_caps = dict(STAGE1_CAPS)
            stage2_caps = dict(STAGE2_CUMULATIVE_CAPS)
            expected_s1_range = (0.50, 0.90)
            expected_s2_range = (1.80, 2.80)
        tones_required = True

    return BenchmarkProfile(
        stage=resolved_stage,
        family=resolved_family,
        protocol=resolved_protocol,
        max_output_tokens=resolved_max_output,
        arm_name=arm_name,
        run_id=run_id,
        gate_node_id=gate_node_id,
        payload_filename=payload_filename,
        default_definition=default_definition,
        max_total_turns=max_total_turns,
        stage1_caps=stage1_caps,
        stage2_caps=stage2_caps,
        expected_stage1_cached_range=expected_s1_range,
        expected_stage2_cached_range=expected_s2_range,
        tones_required=tones_required,
        manifest_filename=f"manifest.{resolved_stage.lower()}-{resolved_family}.json",
        report_extensions=resolved_report_extensions,
        beam_policy=resolved_beam_policy,
        phoneme_class_mode=resolved_phoneme_class_mode,
        phoneme_classes_file=resolved_phoneme_classes_file,
    )


def default_run_dir(
    experiment_dir: Path,
    *,
    stage: str | None = None,
    family: str | None = None,
) -> Path:
    profile = resolve_benchmark_profile(experiment_dir, stage=stage, family=family)
    return experiment_dir / "runs" / profile.arm_name


def _has_tone_tokens(payload: WorkbenchPayload) -> bool:
    for lex in payload.lexicons:
        for form in lex.forms:
            if any(TONE_TOKEN_PATTERN.search(seg) for seg in form.segments):
                return True
    return False


def load_benchmark_payload(
    source: str | Path | None = None,
    *,
    experiment_dir: Path = DEFAULT_EXPERIMENT_DIR,
    family: str | None = None,
) -> tuple[WorkbenchPayload, Path, str]:
    """Load or build a benchmark `WorkbenchPayload` without altering tone tokens."""
    if source is None:
        profile = resolve_benchmark_profile(experiment_dir, family=family)
        frozen_payload = experiment_dir / "inputs" / profile.payload_filename
        if frozen_payload.exists():
            text = frozen_payload.read_text(encoding="utf-8")
            return WorkbenchPayload.model_validate_json(text), frozen_payload, _hash_text(text)
        source = profile.default_definition

    candidate = Path(source)
    if not candidate.exists() and isinstance(source, str) and not source.endswith(".json"):
        candidate = definition_path(source)
    if not candidate.exists():
        candidate = ROOT / str(source)
    candidate = candidate.resolve()

    raw_text = candidate.read_text(encoding="utf-8")
    raw_obj = json.loads(raw_text)
    if isinstance(raw_obj, dict) and "newick" in raw_obj and "lexicons" in raw_obj:
        return WorkbenchPayload.model_validate_json(raw_text), candidate, _hash_text(raw_text)
    if isinstance(raw_obj, dict) and ("suite_version" in raw_obj or "opportunities" in raw_obj):
        payload = build_explicit_case(load_explicit_case(candidate))
        rendered = payload.model_dump_json(indent=2) + "\n"
        return payload, candidate, _hash_text(rendered)

    definition = load_definition(candidate)
    built = build_benchmark(definition, base_path=candidate.parent)
    payload = built[0] if isinstance(built, tuple) else built
    rendered = payload.model_dump_json(indent=2) + "\n"
    return payload, candidate, _hash_text(rendered)


def source_manifest() -> dict[str, Any]:
    """Code identity: HEAD, tracked diff digest, and per-file hashes (local audit files excluded)."""
    git = lambda *a: subprocess.run(
        ["git", *a], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    roots = ("cognate_reconstruction", "tools", "tests", "skills", "benchmarks", "examples")
    files = [
        f
        for f in git("ls-files", "--cached", "--others", "--exclude-standard", *roots).split("\n")
        if f
        and not f.startswith(LOCAL_ONLY)
        and (ROOT / f).is_file()
        and "__pycache__" not in f
    ]
    return {
        "head": git("rev-parse", "HEAD").strip(),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
        "source_roots": list(roots),
        "tracked_diff_sha256": _hash_text(git("diff", "HEAD", "--binary", "--", *roots)),
        "dirty_paths": sorted(
            line[3:]
            for line in git("status", "--porcelain", "--", *roots).splitlines()
            if not line[3:].startswith(LOCAL_ONLY)
        ),
        "excluded_local_only": list(LOCAL_ONLY),
        "files": {f: _file_hash(ROOT / f) for f in sorted(files)},
    }


def behavioural_digests(
    protocol: str,
    instructions_path: Path | None = None,
    *,
    phoneme_class_mode: str = "off",
    phoneme_classes_file: str | None = None,
) -> dict[str, str]:
    from types import SimpleNamespace
    from cognate_reconstruction import cli

    args = SimpleNamespace(
        inventory_protocol=protocol,
        agent_instructions=str(instructions_path) if instructions_path else None,
        anchors=None,
        phoneme_class_mode=phoneme_class_mode,
        phoneme_classes_file=phoneme_classes_file,
    )
    return cli._behavioural_input_digests(args)


def first_node_prompt(
    payload: WorkbenchPayload,
    instructions: str,
    protocol: str,
    node_id: str,
    *,
    tied_confidence_threshold: float | None = TIED_CONFIDENCE_THRESHOLD,
    beam_policy: BeamPolicy | None = None,
    report_extensions: Sequence[str] = (),
    phoneme_class_mode: str = "off",
    phoneme_classes_file: str | None = None,
) -> dict[str, Any]:
    """Digest of the exact first request a session at `node_id` receives (`$0` scripted peek)."""
    captured: dict[str, dict[str, Any]] = {}

    class _PromptCaptured(Exception):
        pass

    class _PeekProvider:
        model = "scripted/b02-peek"

        def complete(self, messages, tools, **kwargs):
            prompt = messages[1].content
            match = re.search(r'"node_id":\s*"([^"]+)"', prompt)
            current = match.group(1) if match else ""
            if current == node_id and node_id not in captured:
                captured[node_id] = {
                    "system_sha256": _hash_text(messages[0].content or ""),
                    "node_prompt_sha256": _hash_text(prompt),
                    "tool_definitions_sha256": _hash_text(
                        json.dumps([t.model_dump(mode="json") for t in tools])
                    ),
                    "node_prompt_chars": len(prompt),
                }
                raise _PromptCaptured
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id=f"peek-{current}",
                        name="commit_reconstruction",
                        arguments={
                            "node_id": current,
                            "rules": [],
                            "anomalies": [],
                            "summary": "scripted prompt digest peek",
                        },
                    ),
                ),
            )

    phoneme_classes_spec = (
        load_phoneme_classes_file(Path(phoneme_classes_file).expanduser())
        if phoneme_class_mode == "file" and phoneme_classes_file
        else None
    )
    service = ReconstructionService(
        AgenticNodeReconstructor(
            AgentOrchestrator(
                _PeekProvider(),
                registry=default_tool_registry(inventory_protocol=protocol),
                instructions=instructions,
                run_id="b02-prompt-peek",
                configuration_sha256="b02-prompt-peek",
                compaction_watermark_tokens=COMPACTION_WATERMARK_TOKENS,
            ),
            tied_confidence_threshold=tied_confidence_threshold,
            beam_policy=beam_policy,
            report_extensions=tuple(report_extensions),
            phoneme_class_mode=phoneme_class_mode,
            phoneme_classes_spec=phoneme_classes_spec,
        )
    )
    try:
        service.reconstruct_family(ingest_payload(payload), stop_after_node=node_id)
    except Exception:
        if node_id not in captured:
            raise
    return captured[node_id]


def resource_bound(
    *,
    cost_cap_usd: float,
    max_run_seconds: float,
    max_turns_total: int,
    price,
    expected_cached_usd_range: Sequence[float],
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> dict[str, Any]:
    headroom = priced_uncached_cost(price, CONTEXT_LIMIT_TOKENS, max_output_tokens)
    assert headroom is not None
    worst = cost_cap_usd + headroom
    return {
        "paid": True,
        "cost_cap_usd": cost_cap_usd,
        "one_response_headroom_usd": round(headroom, 6),
        "headroom_basis": (
            f"{CONTEXT_LIMIT_TOKENS} input tokens (context limit) and "
            f"{max_output_tokens} output tokens at the uncached table price"
        ),
        "worst_case_upper_bound_usd": round(worst, 6),
        "cost_reservation_usd": round(worst + 0.005, 2),
        "within_10_usd_hard_ceiling": worst <= HARD_COST_CEILING_USD,
        "expected_cached_spend_usd_range": list(expected_cached_usd_range),
        "max_turns_total": max_turns_total,
        "worst_case_output_tokens": max_turns_total * max_output_tokens,
        "max_run_seconds": max_run_seconds,
        "wall_reservation_seconds": max_run_seconds + WALL_OVERHEAD_SECONDS,
    }


def _common_semantic_infer_flags(
    inputs_dir: Path,
    *,
    payload_path: Path | None = None,
    inventory_protocol: str = B02_DEFAULT_PROTOCOL,
    payload_filename: str = "burmish.payload.json",
    report_extensions: Sequence[str] = (),
    beam_policy: BeamPolicy = DEFAULT_LIVE_BEAM_POLICY,
    phoneme_class_mode: str = "off",
    phoneme_classes_file: str | None = None,
    compaction_watermark_tokens: int | None = None,
) -> list[str]:
    resolved_payload = payload_path or (inputs_dir / payload_filename)
    normalized_extensions = _normalize_report_extensions(report_extensions)
    extension_flags = [
        flag
        for ext in normalized_extensions
        for flag in ("--report-extension", ext)
    ]
    p3_flags: list[str] = []
    if beam_policy.normalize_column_outcomes:
        p3_flags.append("--normalize-column-outcomes")
    if beam_policy.soft_unequal_alternatives:
        p3_flags.append("--soft-unequal-alternatives")
    if beam_policy.expand_single_unit_residue_ties:
        p3_flags.append("--expand-single-unit-residue-ties")
    p3_flags.extend(
        [
            "--survey-child-beam-top-k",
            (
                str(beam_policy.survey_child_beam_top_k)
                if beam_policy.survey_child_beam_top_k is not None
                else "none"
            ),
            "--max-group-deviations",
            (
                str(beam_policy.max_group_deviations)
                if beam_policy.max_group_deviations is not None
                else "none"
            ),
        ]
    )
    if beam_policy.peripheral_residue_policy != "witness_default":
        p3_flags.extend(
            ["--peripheral-residue-policy", beam_policy.peripheral_residue_policy]
        )
    threshold_flags = (
        ["--tied-confidence-threshold", str(beam_policy.tied_confidence_threshold)]
        if beam_policy.tied_confidence_threshold is not None
        else []
    )
    pclass_flags: list[str] = []
    if phoneme_class_mode != "off":
        pclass_flags.extend(["--phoneme-class-mode", phoneme_class_mode])
        if phoneme_classes_file:
            pclass_flags.extend(["--phoneme-classes-file", phoneme_classes_file])
    return [
        "--input",
        str(resolved_payload),
        "--preset",
        PRESET,
        "--model",
        MODEL,
        "--reasoning-effort",
        REASONING_EFFORT,
        "--price-table",
        str(inputs_dir / "price-table.json"),
        "--provider-config",
        str(inputs_dir / "provider-config.json"),
        "--inventory-protocol",
        inventory_protocol,
        *threshold_flags,
        "--compaction-watermark-tokens",
        str(
            compaction_watermark_tokens
            if compaction_watermark_tokens is not None
            else COMPACTION_WATERMARK_TOKENS
        ),
        "--max-turns",
        str(MAX_TURNS),
        "--max-tool-calls",
        str(MAX_TOOL_CALLS),
        "--max-failed-nodes",
        "0",
        "--max-retries",
        "3",
        "--max-retry-seconds",
        str(TIMEOUT_SECONDS),
        "--timeout",
        str(TIMEOUT_SECONDS),
        "--reasoning-history",
        "auto",
        *p3_flags,
        *pclass_flags,
        *extension_flags,
    ]


def stage1_argv(
    experiment_dir: Path = DEFAULT_EXPERIMENT_DIR,
    *,
    run_dir: Path | None = None,
    payload_path: Path | None = None,
    python_executable: str = "{python}",
    extra_args: Sequence[str] = (),
    stage: str | None = None,
    family: str | None = None,
    protocol: str | None = None,
    max_output_tokens: int | None = None,
    report_extensions: Sequence[str] | None = None,
    beam_policy: BeamPolicy | None = None,
    phoneme_class_mode: str | None = None,
    phoneme_classes_file: str | None = None,
    compaction_watermark_tokens: int | None = None,
) -> list[str]:
    experiment_dir = experiment_dir.resolve()
    profile = resolve_benchmark_profile(
        experiment_dir,
        stage=stage,
        family=family,
        protocol=protocol,
        max_output_tokens=max_output_tokens,
        report_extensions=report_extensions,
        beam_policy=beam_policy,
        phoneme_class_mode=phoneme_class_mode,
        phoneme_classes_file=phoneme_classes_file,
    )
    inputs_dir = experiment_dir / "inputs"
    target_run = (
        run_dir or default_run_dir(experiment_dir, stage=profile.stage, family=profile.family)
    ).resolve()
    return [
        python_executable,
        "-m",
        "cognate_reconstruction.cli",
        "infer",
        *_common_semantic_infer_flags(
            inputs_dir,
            payload_path=payload_path,
            inventory_protocol=profile.protocol,
            payload_filename=profile.payload_filename,
            report_extensions=profile.report_extensions,
            beam_policy=profile.beam_policy,
            phoneme_class_mode=profile.phoneme_class_mode,
            phoneme_classes_file=profile.phoneme_classes_file,
            compaction_watermark_tokens=compaction_watermark_tokens,
        ),
        "--output",
        str(target_run / "result.json"),
        "--trajectories",
        str(target_run / "trajectories.jsonl"),
        "--events",
        str(target_run / "events.jsonl"),
        "--checkpoint",
        str(target_run / "checkpoint.json"),
        "--run-id",
        profile.run_id,
        "--stop-after-node",
        profile.gate_node_id,
        "--max-total-cost-usd",
        f"{profile.stage1_caps['max_total_cost_usd']:.2f}",
        "--max-run-seconds",
        str(int(profile.stage1_caps["max_run_seconds"])),
        "--quiet",
        *extra_args,
    ]


def stage2_resume_argv(
    experiment_dir: Path = DEFAULT_EXPERIMENT_DIR,
    *,
    run_dir: Path | None = None,
    payload_path: Path | None = None,
    python_executable: str = "{python}",
    extra_args: Sequence[str] = (),
    stage: str | None = None,
    family: str | None = None,
    protocol: str | None = None,
    max_output_tokens: int | None = None,
    report_extensions: Sequence[str] | None = None,
    beam_policy: BeamPolicy | None = None,
    phoneme_class_mode: str | None = None,
    phoneme_classes_file: str | None = None,
    compaction_watermark_tokens: int | None = None,
) -> list[str]:
    experiment_dir = experiment_dir.resolve()
    profile = resolve_benchmark_profile(
        experiment_dir,
        stage=stage,
        family=family,
        protocol=protocol,
        max_output_tokens=max_output_tokens,
        report_extensions=report_extensions,
        beam_policy=beam_policy,
        phoneme_class_mode=phoneme_class_mode,
        phoneme_classes_file=phoneme_classes_file,
    )
    inputs_dir = experiment_dir / "inputs"
    target_run = (
        run_dir or default_run_dir(experiment_dir, stage=profile.stage, family=profile.family)
    ).resolve()
    return [
        python_executable,
        "-m",
        "cognate_reconstruction.cli",
        "infer",
        *_common_semantic_infer_flags(
            inputs_dir,
            payload_path=payload_path,
            inventory_protocol=profile.protocol,
            payload_filename=profile.payload_filename,
            report_extensions=profile.report_extensions,
            beam_policy=profile.beam_policy,
            phoneme_class_mode=profile.phoneme_class_mode,
            phoneme_classes_file=profile.phoneme_classes_file,
            compaction_watermark_tokens=compaction_watermark_tokens,
        ),
        "--output",
        str(target_run / "result.json"),
        "--trajectories",
        str(target_run / "trajectories.jsonl"),
        "--events",
        str(target_run / "events.jsonl"),
        "--checkpoint",
        str(target_run / "checkpoint.json"),
        "--resume",
        "--max-total-cost-usd",
        f"{profile.stage2_caps['max_total_cost_usd']:.2f}",
        "--max-run-seconds",
        str(int(profile.stage2_caps["max_run_seconds"])),
        "--quiet",
        *extra_args,
    ]


def _collect_banked_critic_baselines(burmish_payload: WorkbenchPayload) -> dict[str, Any] | None:
    try:
        from cognate_reconstruction.evaluation.critic import audit_run_directory
    except ImportError:
        return None

    out: dict[str, Any] = {}
    stage_c_def = ROOT / "benchmarks/diagnostic/r04-stage-c-v1.json"
    if not stage_c_def.exists():
        stage_c_def = ROOT / "benchmarks/diagnostic/stage-c-multi-outgroup-v1.json"
    stage_c_payload = (
        build_explicit_case(load_explicit_case(stage_c_def)) if stage_c_def.exists() else None
    )

    stage_c_runs = {
        "r04_c_gemini": ROOT / "runs/experiments/r04-stage-c-20261029-v2/runs/c-gemini-r04",
        "r04_c_local_qwen36_35b": (
            ROOT / "runs/experiments/r04c-local-qwen36-35b-20261030/runs/c-local-qwen36-35b-r04"
        ),
    }
    for label, rdir in stage_c_runs.items():
        if rdir.exists() and stage_c_payload is not None:
            audit = audit_run_directory(rdir, payload=stage_c_payload)
            out[label] = {
                "run_dir": str(rdir.relative_to(ROOT)),
                "run_status": audit.get("run_status"),
                "nodes_audited": audit.get("nodes_audited"),
                "total_defect_count": audit.get("total_defect_count"),
                "defect_counts_by_category": audit.get("defect_counts_by_category"),
            }

    burmish_seeds = {
        "burmish-gemini-t36-r2/seed-00": ROOT / "runs/sweeps/burmish-gemini-t36-r2/seed-00",
        "burmish-gemini-t36-r2/seed-01": ROOT / "runs/sweeps/burmish-gemini-t36-r2/seed-01",
        "burmish-gemini-t36-r3/seed-00": ROOT / "runs/sweeps/burmish-gemini-t36-r3/seed-00",
        "burmish-gemini-t36-r3/seed-01": ROOT / "runs/sweeps/burmish-gemini-t36-r3/seed-01",
    }
    burmish_audits: dict[str, Any] = {}
    for seed_label, sdir in burmish_seeds.items():
        if sdir.exists():
            audit = audit_run_directory(sdir, payload=burmish_payload)
            nodes_summary = {
                nid: {
                    "is_root": ninfo.get("is_root"),
                    "committed": ninfo.get("committed"),
                    "failure_fallback": ninfo.get("failure_fallback"),
                    "residue_policy": ninfo.get("residue_policy"),
                    "unaccounted_column_count": ninfo.get("unaccounted_column_count"),
                    "assembled_column_count": ninfo.get("assembled_column_count"),
                    "unaccounted_column_rate": ninfo.get("unaccounted_column_rate"),
                    "uncovered_set_count": ninfo.get("uncovered_set_count"),
                    "uncovered_concept_count": ninfo.get("uncovered_concept_count"),
                    "defect_count": ninfo.get("defect_count", 0),
                }
                for nid, ninfo in (audit.get("nodes") or {}).items()
            }
            burmish_audits[seed_label] = {
                "run_status": audit.get("run_status"),
                "nodes_audited": audit.get("nodes_audited"),
                "fallback_node_ids": audit.get("fallback_node_ids"),
                "total_defect_count": audit.get("total_defect_count"),
                "defect_counts_by_category": audit.get("defect_counts_by_category"),
                "proto_burmish_defect_count": (
                    (audit.get("nodes") or {}).get("proto_burmish") or {}
                ).get("defect_count", 0),
                "nodes": nodes_summary,
            }
    if burmish_audits:
        out["pre_r01_burmish_sweeps"] = burmish_audits
    return out or None


def freeze(
    experiment_dir: Path = DEFAULT_EXPERIMENT_DIR,
    *,
    definition: Path | None = None,
    stage: str | None = None,
    family: str | None = None,
    protocol: str | None = None,
    max_output_tokens: int | None = None,
    report_extensions: Sequence[str] | None = None,
    beam_policy: BeamPolicy | None = None,
    phoneme_class_mode: str | None = None,
    phoneme_classes_file: str | None = None,
    price_table_source: Path = GEMINI_PRICE_TABLE,
    include_banked_critic_baselines: bool = True,
) -> dict[str, Any]:
    """Write frozen inputs, `source_manifest.json`, and `manifest.<stage>-<family>.json`."""
    experiment_dir = experiment_dir.resolve()
    profile = resolve_benchmark_profile(
        experiment_dir,
        stage=stage,
        family=family,
        protocol=protocol,
        max_output_tokens=max_output_tokens,
        report_extensions=report_extensions,
        beam_policy=beam_policy,
        phoneme_class_mode=phoneme_class_mode,
        phoneme_classes_file=phoneme_classes_file,
        definition=definition,
        ignore_frozen_manifest=True,
    )
    inputs_dir = experiment_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    resolved_def_arg = definition if definition is not None else profile.default_definition
    payload, resolved_def, _ = load_benchmark_payload(
        resolved_def_arg, experiment_dir=experiment_dir, family=profile.family
    )
    tones_present = _has_tone_tokens(payload)
    if profile.tones_required and not tones_present:
        raise ValueError("Frozen Burmish payload must preserve tone tokens intact")

    internal_nodes = postorder_internal_node_ids(payload)
    if not internal_nodes or internal_nodes[0] != profile.gate_node_id:
        raise ValueError(
            f"Expected first post-order internal node {profile.gate_node_id!r} "
            f"for family {profile.family!r}, got {internal_nodes[0] if internal_nodes else None!r}"
        )
    max_turns_total = MAX_TURNS * len(internal_nodes)

    payload_text = payload.model_dump_json(indent=2) + "\n"
    payload_out_path = inputs_dir / profile.payload_filename
    payload_out_path.write_text(payload_text, encoding="utf-8")
    (inputs_dir / "price-table.json").write_bytes(price_table_source.read_bytes())
    (inputs_dir / "provider-config.json").write_text(
        json.dumps({"max_tokens": profile.max_output_tokens}, indent=2) + "\n",
        encoding="utf-8",
    )

    table, table_sha = load_price_table(inputs_dir / "price-table.json")
    price = price_for(table, HARNESS_MODEL, date.today())

    sources = source_manifest()
    source_manifest_path = experiment_dir / "source_manifest.json"
    source_manifest_path.write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")

    input_hashes = {p.name: _file_hash(p) for p in sorted(inputs_dir.iterdir()) if p.is_file()}
    instructions = _load_instructions(profile.protocol)
    packaged_base_instructions = _load_instructions(B02_DEFAULT_PROTOCOL)
    stage1_bound = resource_bound(
        cost_cap_usd=profile.stage1_caps["max_total_cost_usd"],
        max_run_seconds=profile.stage1_caps["max_run_seconds"],
        max_turns_total=MAX_TURNS,
        price=price,
        expected_cached_usd_range=profile.expected_stage1_cached_range,
        max_output_tokens=profile.max_output_tokens,
    )
    stage2_bound = resource_bound(
        cost_cap_usd=profile.stage2_caps["max_total_cost_usd"],
        max_run_seconds=profile.stage2_caps["max_run_seconds"],
        max_turns_total=max_turns_total,
        price=price,
        expected_cached_usd_range=profile.expected_stage2_cached_range,
        max_output_tokens=profile.max_output_tokens,
    )

    critic_baselines = (
        _collect_banked_critic_baselines(payload)
        if include_banked_critic_baselines and profile.family == "burmish"
        else None
    )
    try:
        from cognate_reconstruction.evaluation.critic import CRITIC_EVALUATOR_VERSION
    except ImportError:
        CRITIC_EVALUATOR_VERSION = "r07-critic-v1"

    target_run = default_run_dir(experiment_dir, stage=profile.stage, family=profile.family)
    s1_argv = stage1_argv(
        experiment_dir,
        run_dir=target_run,
        stage=profile.stage,
        family=profile.family,
        protocol=profile.protocol,
        max_output_tokens=profile.max_output_tokens,
        report_extensions=profile.report_extensions,
        beam_policy=profile.beam_policy,
        phoneme_class_mode=profile.phoneme_class_mode,
        phoneme_classes_file=profile.phoneme_classes_file,
    )
    s2_argv = stage2_resume_argv(
        experiment_dir,
        run_dir=target_run,
        stage=profile.stage,
        family=profile.family,
        protocol=profile.protocol,
        max_output_tokens=profile.max_output_tokens,
        report_extensions=profile.report_extensions,
        beam_policy=profile.beam_policy,
        phoneme_class_mode=profile.phoneme_class_mode,
        phoneme_classes_file=profile.phoneme_classes_file,
    )

    try:
        rel_def = str(resolved_def.relative_to(ROOT))
    except ValueError:
        rel_def = str(resolved_def)

    driver_profile_flags = (
        []
        if (profile.stage == "B02" and profile.family == "burmish")
        else ["--stage", profile.stage, "--family", profile.family]
    )
    ext_clause = (
        f", report_extensions={list(profile.report_extensions)}"
        if profile.report_extensions
        else ""
    )
    p3_flag_names = [
        flag
        for enabled, flag in (
            (profile.beam_policy.normalize_column_outcomes, "--normalize-column-outcomes"),
            (profile.beam_policy.soft_unequal_alternatives, "--soft-unequal-alternatives"),
            (
                profile.beam_policy.expand_single_unit_residue_ties,
                "--expand-single-unit-residue-ties",
            ),
        )
        if enabled
    ]
    if profile.beam_policy.survey_child_beam_top_k is not None:
        p3_flag_names.append(
            f"--survey-child-beam-top-k {profile.beam_policy.survey_child_beam_top_k}"
        )
    if profile.beam_policy.max_group_deviations is not None:
        p3_flag_names.append(
            f"--max-group-deviations {profile.beam_policy.max_group_deviations}"
        )
    if profile.beam_policy.peripheral_residue_policy != "witness_default":
        p3_flag_names.append(
            f"--peripheral-residue-policy {profile.beam_policy.peripheral_residue_policy}"
        )
    has_p3_flags = bool(p3_flag_names)
    has_custom_beam_policy = (
        profile.stage in {"B08", "B09"}
        or has_p3_flags
        or profile.beam_policy.tied_confidence_threshold != TIED_CONFIDENCE_THRESHOLD
    )
    p3_clause = f", beam_policy=[{', '.join(p3_flag_names)}]" if p3_flag_names else ""
    pclass_clause = (
        f", phoneme_class_mode={profile.phoneme_class_mode}"
        if profile.phoneme_class_mode != "off"
        else ""
    )
    threshold_clause = (
        f"--tied-confidence-threshold {profile.beam_policy.tied_confidence_threshold}, "
        if profile.beam_policy.tied_confidence_threshold is not None
        else "tied_confidence_threshold=None, "
    )
    if profile.family == "polynesian":
        question = (
            f"On real CLDF Polynesian ({', '.join(internal_nodes)}; 46 root concepts, "
            f"10 daughters), how does {HARNESS_MODEL} ({REASONING_EFFORT} thinking, "
            f"max_tokens={profile.max_output_tokens}, protocol={profile.protocol}, "
            f"{threshold_clause}"
            f"--compaction-watermark-tokens {COMPACTION_WATERMARK_TOKENS}{p3_clause}{pclass_clause}{ext_clause}) perform on "
            "symbol-exact/NED metrics and R06 corpus-wide phonological contrast preservation?"
        )
        downstream_note = (
            "tongic, futunic, marquesic, and tahitic use leaf beams; central_eastern, "
            "nuclear_polynesian, and proto_polynesian depend on committed child beams"
        )
        dataset_summary = POLYNESIAN_DATASET_SUMMARY
    else:
        question = (
            "On real CLDF Burmish (maruic, burmic, proto_burmish; 54 root concepts, "
            "37 Old Burmese proxy concepts, morpheme-sliced cog:* units, and 4 contrastive "
            f"tone categories kept 100% intact), how does {HARNESS_MODEL} "
            f"({REASONING_EFFORT} thinking, max_tokens={profile.max_output_tokens}, "
            f"{threshold_clause}"
            f"--compaction-watermark-tokens {COMPACTION_WATERMARK_TOKENS}{p3_clause}{pclass_clause}{ext_clause}) perform against pre-R01 banked Gemini "
            "sweeps and deterministic ceilings on both symbol-exact/NED metrics and R06 "
            "corpus-wide phonological+tonal contrast preservation?"
        )
        downstream_note = (
            "burmic uses leaf beams; proto_burmish depends on committed maruic and burmic beams"
        )
        dataset_summary = BURMISH_DATASET_SUMMARY

    status_note = (
        "candidate manifest frozen in B01 ($0 offline); live paid execution "
        "deferred to Session B02 under strict <= US$10.00 upper-bound ceiling"
        if profile.stage == "B02"
        else (
            f"candidate manifest frozen for {profile.stage} {profile.family} ($0 offline); "
            "cached-aware spend caps with <= US$10.00 worst-case 0%-cache ceiling"
        )
    )

    manifest: dict[str, Any] = {
        "experiment": experiment_dir.name,
        "frozen_on": str(date.today()),
        "stage": profile.stage,
        "family": profile.family,
        "status": status_note,
        "source": {
            k: sources[k]
            for k in ("head", "branch", "source_roots", "tracked_diff_sha256", "dirty_paths")
        },
        "source_manifest_sha256": _file_hash(source_manifest_path),
        "definition": rel_def,
        "definition_sha256": _file_hash(resolved_def),
        "payload_path": str(payload_out_path),
        "payload_sha256": input_hashes[profile.payload_filename],
        "tones_preserved": tones_present,
        "question": question,
        "inputs": input_hashes,
        "price_table": {
            "source_path": "examples/pricing/gemini-3.8-flash.price-table.json",
            "sha256": table_sha,
            "entry": json.loads(price.model_dump_json()),
        },
        "evaluator_versions": {
            "task02": "task02-v1",
            "units": "task04-units-v1",
            "evidence_contract": "units-v2",
            "forward_contrast": "r06-forward-v1",
            "critic": CRITIC_EVALUATOR_VERSION,
            "critic_audit_mode": "real_run_provenance_v1",
            "ledger": LEDGER_VERSION,
            "usage_accounting": "abrupt-loss-v1",
        },
        "model_visible": {
            "instructions_sha256": _hash_text(instructions),
            "packaged_instructions_sha256": _hash_text(packaged_base_instructions),
            **behavioural_digests(
                profile.protocol,
                None,
                phoneme_class_mode=profile.phoneme_class_mode,
                phoneme_classes_file=profile.phoneme_classes_file,
            ),
            f"first_request_{profile.gate_node_id}": first_node_prompt(
                payload,
                instructions,
                profile.protocol,
                profile.gate_node_id,
                tied_confidence_threshold=profile.beam_policy.tied_confidence_threshold,
                beam_policy=profile.beam_policy,
                report_extensions=profile.report_extensions,
                phoneme_class_mode=profile.phoneme_class_mode,
                phoneme_classes_file=profile.phoneme_classes_file,
            ),
            "downstream_requests": downstream_note,
        },
        "native_profile": profile.protocol,
        "runtime_upgrades": {
            "tied_confidence_threshold": profile.beam_policy.tied_confidence_threshold,
            "compaction_watermark_tokens": COMPACTION_WATERMARK_TOKENS,
            "local_qwen_reserved_watermark_tokens": LOCAL_QWEN_WATERMARK_TOKENS,
            "report_extensions": list(profile.report_extensions),
            **(
                {"beam_policy": profile.beam_policy.settings_dict()}
                if has_custom_beam_policy
                else {}
            ),
            **(
                {
                    "phoneme_class_mode": profile.phoneme_class_mode,
                    **(
                        {"phoneme_classes_file": profile.phoneme_classes_file}
                        if profile.phoneme_classes_file
                        else {}
                    ),
                }
                if (profile.stage == "B09" or profile.phoneme_class_mode != "off")
                else {}
            ),
        },
        "trials": 1,
        "replication": (
            f"single staged checkpointed run (Stage 1 {profile.gate_node_id} gate "
            "-> Stage 2 --resume); no automatic reruns or seeds"
        ),
        "budget_ceiling": {
            "hard_upper_bound_usd": HARD_COST_CEILING_USD,
            "stage1_cost_cap_usd": profile.stage1_caps["max_total_cost_usd"],
            "stage2_cumulative_cost_cap_usd": profile.stage2_caps["max_total_cost_usd"],
            "one_response_headroom_usd": stage2_bound["one_response_headroom_usd"],
            "worst_case_cumulative_upper_bound_usd": stage2_bound["worst_case_upper_bound_usd"],
            "within_10_usd_hard_ceiling": stage2_bound["within_10_usd_hard_ceiling"],
            "expected_actual_cached_spend_usd_range": list(profile.expected_stage2_cached_range),
            "hard_wall_seconds": HARD_WALL_CEILING_SECONDS,
            "stage2_cumulative_max_run_seconds": profile.stage2_caps["max_run_seconds"],
        },
        "arm": {
            profile.arm_name: {
                "model": MODEL,
                "preset": PRESET,
                "harness_model": HARNESS_MODEL,
                "reasoning_effort": REASONING_EFFORT,
                "temperature": TEMPERATURE,
                "timeout": TIMEOUT_SECONDS,
                "max_output_tokens": profile.max_output_tokens,
                "tied_confidence_threshold": profile.beam_policy.tied_confidence_threshold,
                "compaction_watermark_tokens": COMPACTION_WATERMARK_TOKENS,
                "report_extensions": list(profile.report_extensions),
                **(
                    {"beam_policy": profile.beam_policy.settings_dict()}
                    if has_custom_beam_policy
                    else {}
                ),
                **(
                    {
                        "phoneme_class_mode": profile.phoneme_class_mode,
                        **(
                            {"phoneme_classes_file": profile.phoneme_classes_file}
                            if profile.phoneme_classes_file
                            else {}
                        ),
                    }
                    if (profile.stage == "B09" or profile.phoneme_class_mode != "off")
                    else {}
                ),
                "shared_run_dir": str(target_run),
                "run_id": profile.run_id,
                f"stage1_{profile.gate_node_id}_gate": {
                    "caps": profile.stage1_caps,
                    "resources": stage1_bound,
                    "argv": s1_argv,
                    "driver_argv": [
                        "{python}",
                        str(ROOT / "tools/real_family_benchmark_probe.py"),
                        "run-stage1",
                        "--experiment-dir",
                        str(experiment_dir),
                        *driver_profile_flags,
                    ],
                },
                "gate_stage1": {
                    "cost_usd": 0.0,
                    "checks": [
                        f"{profile.gate_node_id} in checkpoint.steps_by_node",
                        "not step.diagnostics.failure_fallback",
                        f"latest {profile.gate_node_id} trajectory completed with committed_reconstruction",
                        "inspect_run and audit_run_directory executed offline ($0)",
                    ],
                    "driver_argv": [
                        "{python}",
                        str(ROOT / "tools/real_family_benchmark_probe.py"),
                        "gate-stage1",
                        "--experiment-dir",
                        str(experiment_dir),
                        *driver_profile_flags,
                    ],
                },
                "stage2_full_tree_resume": {
                    "requires_stage1_gate_usable": True,
                    "resumes_shared_checkpoint": str(target_run / "checkpoint.json"),
                    "caps": profile.stage2_caps,
                    "resources": stage2_bound,
                    "argv": s2_argv,
                    "driver_argv": [
                        "{python}",
                        str(ROOT / "tools/real_family_benchmark_probe.py"),
                        "run-stage2-resume",
                        "--experiment-dir",
                        str(experiment_dir),
                        *driver_profile_flags,
                    ],
                },
                "evaluate": {
                    "cost_usd": 0.0,
                    "driver_argv": [
                        "{python}",
                        str(ROOT / "tools/real_family_benchmark_probe.py"),
                        "evaluate",
                        "--experiment-dir",
                        str(experiment_dir),
                        *driver_profile_flags,
                    ],
                },
            }
        },
        "dataset": dataset_summary,
        "deterministic_ceilings_tones_intact": (
            DETERMINISTIC_CEILINGS_TONES_INTACT if profile.family == "burmish" else None
        ),
        "pre_r01_banked_sweeps": PRE_R01_BANKED_SWEEPS if profile.family == "burmish" else None,
        "pre_r01_critic_audit_baselines": critic_baselines,
    }

    manifest_path = experiment_dir / profile.manifest_filename
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": _file_hash(manifest_path),
        "source_manifest_sha256": manifest["source_manifest_sha256"],
        "inputs": input_hashes,
        "budget_ceiling": manifest["budget_ceiling"],
        "model_visible": manifest["model_visible"],
    }


def _append_batch_event(experiment_dir: Path, record: Mapping[str, Any]) -> None:
    experiment_dir.mkdir(parents=True, exist_ok=True)
    with (experiment_dir / EVENTS_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"recorded_at": _now(), **record}, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_batch_events(experiment_dir: Path) -> list[dict[str, Any]]:
    path = experiment_dir / EVENTS_FILE
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def compute_cached_adjusted_cost_usd(
    resources: RunResources,
    price_table_path: Path | None = None,
) -> dict[str, Any]:
    """Compute cached-adjusted USD spend alongside the token-derived 0%-cache upper bound."""
    resolved_table = price_table_path or GEMINI_PRICE_TABLE
    if not resolved_table.exists():
        resolved_table = GEMINI_PRICE_TABLE
    table, table_sha = load_price_table(resolved_table)
    price = price_for(table, HARNESS_MODEL, date.today())

    input_tokens = max(0, int(resources.input_tokens))
    output_tokens = max(0, int(resources.output_tokens))
    cached_tokens = min(max(0, int(resources.cached_input_tokens or 0)), input_tokens)
    uncached_input_tokens = max(0, input_tokens - cached_tokens)
    cached_rate = float(price.cached_input_usd_per_million or 0.0)

    uncached_upper_bound = (
        input_tokens * price.input_usd_per_million
        + output_tokens * price.output_usd_per_million
    ) / 1_000_000
    if resources.responses_without_token_counts > 0 and resources.known_cost_usd > uncached_upper_bound:
        uncached_known = float(resources.known_cost_usd)
    else:
        uncached_known = uncached_upper_bound

    cached_adjusted_known = (
        uncached_input_tokens * price.input_usd_per_million
        + cached_tokens * cached_rate
        + output_tokens * price.output_usd_per_million
    ) / 1_000_000
    cache_hit_rate = (cached_tokens / input_tokens) if input_tokens > 0 else 0.0
    return {
        "price_table_sha256": table_sha,
        "input_usd_per_million": price.input_usd_per_million,
        "cached_input_usd_per_million": cached_rate,
        "output_usd_per_million": price.output_usd_per_million,
        "input_tokens": resources.input_tokens,
        "cached_input_tokens": cached_tokens,
        "uncached_input_tokens": uncached_input_tokens,
        "output_tokens": resources.output_tokens,
        "reasoning_output_tokens": resources.reasoning_output_tokens,
        "cache_hit_rate": round(cache_hit_rate, 6),
        "uncached_table_known_cost_usd": round(uncached_known, 6),
        "uncached_table_total_cost_usd": (
            round(uncached_known, 6) if resources.cost_known else None
        ),
        "cached_adjusted_known_cost_usd": round(cached_adjusted_known, 6),
        "cached_adjusted_total_cost_usd": (
            round(cached_adjusted_known, 6) if resources.cost_known else None
        ),
        "recorded_known_cost_usd": round(resources.known_cost_usd, 6),
        "recorded_total_cost_usd": (
            round(resources.total_cost_usd, 6) if resources.total_cost_usd is not None else None
        ),
    }


def write_batch_ledger(
    experiment_dir: Path,
    *,
    run_dir: Path | None = None,
    stage: str | None = None,
    family: str | None = None,
) -> dict[str, Any]:
    """Certify the single shared checkpointed run via `read_run_resources` and write `batch_ledger.json`."""
    experiment_dir = experiment_dir.resolve()
    profile = resolve_benchmark_profile(experiment_dir, stage=stage, family=family)
    target_run = (
        run_dir or default_run_dir(experiment_dir, stage=profile.stage, family=profile.family)
    ).resolve()
    resources = read_run_resources(target_run)
    events = _read_batch_events(experiment_dir)
    stage_walls = [
        float(ev["wall_seconds"])
        for ev in events
        if ev.get("run_dir") == str(target_run)
        and ev.get("event") in ("stage1_finished", "stage2_finished")
        and isinstance(ev.get("wall_seconds"), (int, float))
    ]
    if not resources.present:
        wall_seconds, wall_known = 0.0, True
    elif stage_walls:
        wall_seconds, wall_known = sum(stage_walls), True
    else:
        wall_seconds, wall_known = resources.elapsed_seconds, False

    gate_data = None
    if (target_run / GATE_FILE).exists():
        try:
            gate_data = json.loads((target_run / GATE_FILE).read_text(encoding="utf-8")).get(
                "stage_gate"
            )
        except (OSError, ValueError):
            gate_data = None

    price_table_path = experiment_dir / "inputs" / "price-table.json"
    cost_breakdown = compute_cached_adjusted_cost_usd(resources, price_table_path)
    totals = batch_totals([(profile.arm_name, resources)])
    for bucket in (
        totals["overall"],
        totals["arms"].setdefault(profile.arm_name, totals["overall"]),
    ):
        bucket["wall_seconds"] = wall_seconds
        bucket["wall_known"] = wall_known
        bucket["ledger_errors"] = 0
        bucket["uncached_table_known_cost_usd"] = cost_breakdown["uncached_table_known_cost_usd"]
        bucket["uncached_table_total_cost_usd"] = cost_breakdown["uncached_table_total_cost_usd"]
        bucket["cached_adjusted_known_cost_usd"] = cost_breakdown["cached_adjusted_known_cost_usd"]
        bucket["cached_adjusted_total_cost_usd"] = cost_breakdown["cached_adjusted_total_cost_usd"]

    ledger = {
        "ledger_version": LEDGER_VERSION,
        "written_at": _now(),
        "ceilings": {
            profile.arm_name: {
                "cost_usd": HARD_COST_CEILING_USD,
                "stage2_cumulative_cap_usd": profile.stage2_caps["max_total_cost_usd"],
                "wall_seconds": HARD_WALL_CEILING_SECONDS,
            }
        },
        "trials": [
            {
                "trial_id": profile.run_id,
                "arm": profile.arm_name,
                "run_dir": str(target_run),
                "wall_seconds": wall_seconds,
                "wall_known": wall_known,
                "stage_gate": gate_data,
                "resources": resources.as_dict(),
                "cost_breakdown": cost_breakdown,
            }
        ],
        "totals": totals,
        "ledger_errors": [],
    }
    ledger_path = experiment_dir / LEDGER_FILE
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ledger_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(ledger_path)
    return ledger


def _run_logged_subprocess(argv: Sequence[str], *, cwd: Path, run_dir: Path, prefix: str) -> int:
    run_dir.mkdir(parents=True, exist_ok=True)
    with (
        (run_dir / f"{prefix}stdout.log").open("ab") as out,
        (run_dir / f"{prefix}stderr.log").open("ab") as err,
    ):
        return subprocess.run(list(argv), cwd=cwd, stdout=out, stderr=err, check=False).returncode


def run_stage1(
    experiment_dir: Path = DEFAULT_EXPERIMENT_DIR,
    *,
    run_dir: Path | None = None,
    payload_path: Path | None = None,
    dry_run: bool = False,
    extra_infer_args: Sequence[str] = (),
    stage: str | None = None,
    family: str | None = None,
    protocol: str | None = None,
    max_output_tokens: int | None = None,
    report_extensions: Sequence[str] | None = None,
    beam_policy: BeamPolicy | None = None,
    phoneme_class_mode: str | None = None,
    phoneme_classes_file: str | None = None,
    compaction_watermark_tokens: int | None = None,
) -> dict[str, Any]:
    """Launch Stage 1 (`--stop-after-node <gate_node_id>`) into a clean shared `run_dir`."""
    experiment_dir = experiment_dir.resolve()
    profile = resolve_benchmark_profile(
        experiment_dir,
        stage=stage,
        family=family,
        protocol=protocol,
        max_output_tokens=max_output_tokens,
        report_extensions=report_extensions,
        beam_policy=beam_policy,
        phoneme_class_mode=phoneme_class_mode,
        phoneme_classes_file=phoneme_classes_file,
    )
    target_run = (
        run_dir or default_run_dir(experiment_dir, stage=profile.stage, family=profile.family)
    ).resolve()
    if target_run.exists() and any(target_run.iterdir()):
        reason = f"run_dir_not_empty: {target_run} already contains artifacts"
        if not dry_run:
            _append_batch_event(
                experiment_dir,
                {
                    "event": "stage1_refused",
                    "trial_id": profile.run_id,
                    "arm": profile.arm_name,
                    "run_dir": str(target_run),
                    "reason": reason,
                },
            )
        return {"launched": False, "refused": True, "reason": reason, "run_dir": str(target_run)}

    argv = stage1_argv(
        experiment_dir,
        run_dir=target_run,
        payload_path=payload_path,
        python_executable=sys.executable,
        extra_args=extra_infer_args,
        stage=profile.stage,
        family=profile.family,
        protocol=profile.protocol,
        max_output_tokens=profile.max_output_tokens,
        report_extensions=profile.report_extensions,
        beam_policy=profile.beam_policy,
        phoneme_class_mode=profile.phoneme_class_mode,
        phoneme_classes_file=profile.phoneme_classes_file,
        compaction_watermark_tokens=compaction_watermark_tokens,
    )
    if dry_run:
        return {"launched": False, "dry_run": True, "run_dir": str(target_run), "argv": argv}

    _append_batch_event(
        experiment_dir,
        {
            "event": "stage1_started",
            "trial_id": profile.run_id,
            "arm": profile.arm_name,
            "run_dir": str(target_run),
            "argv": argv,
        },
    )
    t0 = time.monotonic()
    rc = _run_logged_subprocess(argv, cwd=ROOT, run_dir=target_run, prefix="stage1.")
    wall = time.monotonic() - t0
    _append_batch_event(
        experiment_dir,
        {
            "event": "stage1_finished",
            "trial_id": profile.run_id,
            "arm": profile.arm_name,
            "run_dir": str(target_run),
            "exit_code": rc,
            "wall_seconds": round(wall, 4),
        },
    )
    ledger = write_batch_ledger(
        experiment_dir, run_dir=target_run, stage=profile.stage, family=profile.family
    )
    return {
        "launched": True,
        "exit_code": rc,
        "wall_seconds": round(wall, 4),
        "run_dir": str(target_run),
        "ledger": ledger,
    }


def gate_stage1(
    run_dir: Path | None = None,
    *,
    experiment_dir: Path = DEFAULT_EXPERIMENT_DIR,
    payload: WorkbenchPayload | None = None,
    gate_node_id: str | None = None,
    stage: str | None = None,
    family: str | None = None,
) -> dict[str, Any]:
    """Audit Stage 1 (`$0` `inspect_run` + `audit_run_directory`) and write `gate_stage1.json`."""
    from cognate_reconstruction.evaluation.critic import audit_run_directory

    experiment_dir = experiment_dir.resolve()
    profile = resolve_benchmark_profile(experiment_dir, stage=stage, family=family)
    resolved_gate_node = gate_node_id or profile.gate_node_id
    target_run = (
        run_dir or default_run_dir(experiment_dir, stage=profile.stage, family=profile.family)
    ).resolve()
    if payload is None:
        payload, _, _ = load_benchmark_payload(
            None, experiment_dir=experiment_dir, family=profile.family
        )

    inspect_text, _ = inspect_run(target_run)
    (target_run / "inspect_stage1.txt").write_text(inspect_text, encoding="utf-8")

    critic_report = audit_run_directory(target_run, payload=payload)
    checkpoint_path = target_run / "checkpoint.json"
    checkpoint = CheckpointStore(checkpoint_path).load() if checkpoint_path.exists() else None
    summary_path = target_run / "run_summary.json"
    run_summary = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )
    trajectories = (
        list(TrajectoryDatasetBuilder.read_jsonl(target_run / "trajectories.jsonl"))
        if (target_run / "trajectories.jsonl").exists()
        else []
    )
    gate_trajs = [t for t in trajectories if t.node_id == resolved_gate_node]
    latest_traj = gate_trajs[-1] if gate_trajs else None

    step = checkpoint.steps_by_node.get(resolved_gate_node) if checkpoint is not None else None
    in_checkpoint = step is not None
    not_fallback = bool(step is not None and not step.diagnostics.failure_fallback)
    traj_committed = bool(
        latest_traj is not None
        and latest_traj.completed
        and latest_traj.committed_reconstruction is not None
    )
    usable = in_checkpoint and not_fallback and traj_committed
    if not in_checkpoint:
        reason = f"{resolved_gate_node} missing from checkpoint.steps_by_node"
    elif not not_fallback:
        reason = f"{resolved_gate_node} fell back to identity reconstruction"
    elif not traj_committed:
        reason = f"{resolved_gate_node} trajectory did not complete with a model commitment"
    else:
        reason = f"{resolved_gate_node} committed cleanly without fallback"

    peak_input_tokens = max(
        (
            r.usage.input_tokens
            for t in gate_trajs
            for r in t.provider_responses
            if r.usage is not None and r.usage.input_tokens is not None
        ),
        default=None,
    )
    resources = read_run_resources(target_run)
    price_table_path = experiment_dir / "inputs" / "price-table.json"
    cost_breakdown = compute_cached_adjusted_cost_usd(resources, price_table_path)

    gate_payload: dict[str, Any] = {
        "gate_version": f"{profile.stage.lower()}-stage1-gate-v1",
        "evaluated_at": _now(),
        "run_dir": str(target_run),
        "gate_node_id": resolved_gate_node,
        "usable": usable,
        "stage_gate": {"usable": usable, "reason": reason},
        "checks": {
            "in_checkpoint_steps": in_checkpoint,
            "not_failure_fallback": not_fallback,
            "trajectory_committed": traj_committed,
        },
        "diagnostics": {
            "unaccounted_column_rate": (
                step.diagnostics.unaccounted_column_rate if step is not None else None
            ),
            "unaccounted_column_count": (
                step.diagnostics.unaccounted_column_count if step is not None else None
            ),
            "assembled_column_count": (
                step.diagnostics.assembled_column_count if step is not None else None
            ),
            "committed_set_count": (
                step.diagnostics.committed_set_count if step is not None else None
            ),
            "proto_phoneme_count": (
                step.diagnostics.proto_phoneme_count if step is not None else None
            ),
            "turns": latest_traj.metrics.turn_count if latest_traj is not None else 0,
            "tool_calls": latest_traj.metrics.tool_call_count if latest_traj is not None else 0,
            "failed_tool_calls": (
                latest_traj.metrics.failed_tool_call_count if latest_traj is not None else 0
            ),
            "compacted_tool_results": (
                latest_traj.metrics.compacted_tool_results if latest_traj is not None else 0
            ),
            "peak_prompt_input_tokens": peak_input_tokens,
            "compaction": run_summary.get("compaction"),
        },
        "critic_audit": {
            "total_defect_count": critic_report.get("total_defect_count", 0),
            "defect_counts_by_category": critic_report.get("defect_counts_by_category", {}),
            "node_audit": (critic_report.get("nodes") or {}).get(resolved_gate_node),
            "defects": [
                d
                for d in critic_report.get("defects", ())
                if d.get("node_id") == resolved_gate_node
            ],
        },
        "resources": resources.as_dict(),
        "cost_breakdown": cost_breakdown,
        "inspect_report_path": str(target_run / "inspect_stage1.txt"),
    }
    (target_run / GATE_FILE).write_text(
        json.dumps(gate_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_batch_ledger(
        experiment_dir, run_dir=target_run, stage=profile.stage, family=profile.family
    )
    return gate_payload


def _has_cli_flag(args: Sequence[str], flag: str) -> bool:
    """Return True if *flag* is present in *args* (`--flag val` or `--flag=val`)."""
    prefix = f"{flag}="
    return any(arg == flag or arg.startswith(prefix) for arg in args)


def run_stage2_resume(
    experiment_dir: Path = DEFAULT_EXPERIMENT_DIR,
    *,
    run_dir: Path | None = None,
    payload_path: Path | None = None,
    dry_run: bool = False,
    require_gate: bool = True,
    extra_infer_args: Sequence[str] = (),
    stage: str | None = None,
    family: str | None = None,
    protocol: str | None = None,
    max_output_tokens: int | None = None,
    report_extensions: Sequence[str] | None = None,
    beam_policy: BeamPolicy | None = None,
    phoneme_class_mode: str | None = None,
    phoneme_classes_file: str | None = None,
    unknown_cost_reserve_usd: float | None = None,
    resume_max_turns: int | None = None,
    resume_max_tool_calls: int | None = None,
    compaction_watermark_tokens: int | None = None,
    resume_compaction_watermark_tokens: int | None = None,
) -> dict[str, Any]:
    """Resume the Stage 1 checkpoint directory through the remaining family nodes."""
    from cognate_reconstruction.cli import (
        _validate_compaction_watermark_tokens,
        _validate_resume_loop_limit,
    )

    unknown_cost_reserve_usd = validate_unknown_cost_reserve_usd(
        unknown_cost_reserve_usd, name="--unknown-cost-reserve-usd"
    )
    resume_max_turns = _validate_resume_loop_limit(
        resume_max_turns,
        flag_name="--resume-max-turns",
        limit_label="per-node turn limit",
    )
    resume_max_tool_calls = _validate_resume_loop_limit(
        resume_max_tool_calls,
        flag_name="--resume-max-tool-calls",
        limit_label="per-node tool-call limit",
    )
    compaction_watermark_tokens = _validate_compaction_watermark_tokens(
        compaction_watermark_tokens,
        flag_name="--compaction-watermark-tokens",
    )
    resume_compaction_watermark_tokens = _validate_compaction_watermark_tokens(
        resume_compaction_watermark_tokens,
        flag_name="--resume-compaction-watermark-tokens",
    )
    experiment_dir = experiment_dir.resolve()
    profile = resolve_benchmark_profile(
        experiment_dir,
        stage=stage,
        family=family,
        protocol=protocol,
        max_output_tokens=max_output_tokens,
        report_extensions=report_extensions,
        beam_policy=beam_policy,
        phoneme_class_mode=phoneme_class_mode,
        phoneme_classes_file=phoneme_classes_file,
    )
    target_run = (
        run_dir or default_run_dir(experiment_dir, stage=profile.stage, family=profile.family)
    ).resolve()

    if (target_run / "result.json").exists():
        reason = f"already_completed: {target_run / 'result.json'} already exists"
        return {"launched": False, "refused": True, "reason": reason, "run_dir": str(target_run)}
    if not (target_run / "checkpoint.json").exists():
        reason = f"checkpoint_missing: {target_run / 'checkpoint.json'} does not exist"
        return {"launched": False, "refused": True, "reason": reason, "run_dir": str(target_run)}

    if require_gate:
        gate_path = target_run / GATE_FILE
        if not gate_path.exists():
            reason = f"stage1_gate_missing: run gate-stage1 first ({gate_path})"
            return {"launched": False, "refused": True, "reason": reason, "run_dir": str(target_run)}
        gate_data = json.loads(gate_path.read_text(encoding="utf-8"))
        if gate_data.get("usable") is not True:
            why = (gate_data.get("stage_gate") or {}).get("reason", "unusable")
            reason = f"stage1_gate_not_usable: {why}"
            if not dry_run:
                _append_batch_event(
                    experiment_dir,
                    {
                        "event": "stage2_refused",
                        "trial_id": profile.run_id,
                        "arm": profile.arm_name,
                        "run_dir": str(target_run),
                        "reason": reason,
                    },
                )
            return {"launched": False, "refused": True, "reason": reason, "run_dir": str(target_run)}

    prior_resources = read_run_resources(target_run)
    stage2_cap_usd = float(profile.stage2_caps["max_total_cost_usd"])
    effective_prior_cost = prior_resources.known_cost_usd
    if not prior_resources.cost_known:
        if unknown_cost_reserve_usd is None:
            reason = (
                f"stage1_cost_unknown: {prior_resources.unknown_cost_requests} request(s) of unknown cost"
            )
            return {"launched": False, "refused": True, "reason": reason, "run_dir": str(target_run)}
        effective_prior_cost += prior_resources.unknown_cost_requests * unknown_cost_reserve_usd
    if effective_prior_cost >= stage2_cap_usd:
        reason = (
            f"stage2_cap_exhausted: prior spend ${effective_prior_cost:.4f} "
            f"(reported ${prior_resources.known_cost_usd:.4f}, "
            f"unknown_cost_requests={prior_resources.unknown_cost_requests}) "
            f">= ${stage2_cap_usd:.2f}"
        )
        return {"launched": False, "refused": True, "reason": reason, "run_dir": str(target_run)}

    forwarded_extra_args = list(extra_infer_args)
    for flag, value in (
        ("--unknown-cost-reserve-usd", unknown_cost_reserve_usd),
        ("--resume-max-turns", resume_max_turns),
        ("--resume-max-tool-calls", resume_max_tool_calls),
        ("--resume-compaction-watermark-tokens", resume_compaction_watermark_tokens),
    ):
        if value is not None and not _has_cli_flag(forwarded_extra_args, flag):
            forwarded_extra_args.extend([flag, str(value)])

    argv = stage2_resume_argv(
        experiment_dir,
        run_dir=target_run,
        payload_path=payload_path,
        python_executable=sys.executable,
        extra_args=forwarded_extra_args,
        stage=profile.stage,
        family=profile.family,
        protocol=profile.protocol,
        max_output_tokens=profile.max_output_tokens,
        report_extensions=profile.report_extensions,
        beam_policy=profile.beam_policy,
        phoneme_class_mode=profile.phoneme_class_mode,
        phoneme_classes_file=profile.phoneme_classes_file,
        compaction_watermark_tokens=compaction_watermark_tokens,
    )
    if dry_run:
        return {"launched": False, "dry_run": True, "run_dir": str(target_run), "argv": argv}

    _append_batch_event(
        experiment_dir,
        {
            "event": "stage2_started",
            "trial_id": profile.run_id,
            "arm": profile.arm_name,
            "run_dir": str(target_run),
            "argv": argv,
        },
    )
    t0 = time.monotonic()
    rc = _run_logged_subprocess(argv, cwd=ROOT, run_dir=target_run, prefix="stage2.")
    wall = time.monotonic() - t0
    _append_batch_event(
        experiment_dir,
        {
            "event": "stage2_finished",
            "trial_id": profile.run_id,
            "arm": profile.arm_name,
            "run_dir": str(target_run),
            "exit_code": rc,
            "wall_seconds": round(wall, 4),
        },
    )
    ledger = write_batch_ledger(
        experiment_dir, run_dir=target_run, stage=profile.stage, family=profile.family
    )
    return {
        "launched": True,
        "exit_code": rc,
        "wall_seconds": round(wall, 4),
        "run_dir": str(target_run),
        "ledger": ledger,
    }


def compute_r06_contrast_by_target(eval_report) -> dict[str, dict[str, Any]]:
    """Compute R06 full-form `compute_corpus_contrast_equivalence` per target node (tones intact)."""
    out: dict[str, dict[str, Any]] = {}
    for target in eval_report.targets:
        evaluation = target.evaluation
        concept_ids = [c.concept_id for c in evaluation.concepts]
        inferred_forms = {c.concept_id: c.top_candidate_segments for c in evaluation.concepts}
        reference_forms = {
            c.concept_id: (
                c.nearest_target_segments
                if c.nearest_target_segments is not None
                else (
                    c.target_segment_alternatives[0] if c.target_segment_alternatives else None
                )
            )
            for c in evaluation.concepts
        }
        contrast = compute_corpus_contrast_equivalence(
            inferred_forms, reference_forms, concept_ids
        )
        tone_in_ref = any(
            seg is not None and bool(TONE_TOKEN_PATTERN.search(seg))
            for form in reference_forms.values()
            if form is not None
            for seg in form
        )
        tone_in_inf = any(
            seg is not None and bool(TONE_TOKEN_PATTERN.search(seg))
            for form in inferred_forms.values()
            if form is not None
            for seg in form
        )
        out[target.node_id] = {
            "target_validity": (
                evaluation.target_validity.value if evaluation.target_validity else None
            ),
            "output_kind": target.output_kind,
            "evaluated_concept_count": contrast["evaluated_concept_count"],
            "corpus_bcubed_precision": contrast["corpus_bcubed_precision"],
            "corpus_bcubed_recall": contrast["corpus_bcubed_recall"],
            "corpus_bcubed_f1": contrast["corpus_bcubed_f1"],
            "is_bijective_relabelling": contrast["is_bijective_relabelling"],
            "tone_tokens_in_reference": tone_in_ref,
            "tone_tokens_in_inferred": tone_in_inf,
        }
    return out


def join_assembly_provenance_with_targets(
    critic_report: Mapping[str, Any],
    eval_report,
) -> dict[str, Any]:
    """Join gold-free critic `assembly_provenance` against `eval_report` target hits/misses.

    Reports observational P1 locus precision/recall on misses vs hits per target node
    without ever passing gold into the critic.
    """
    diagnostics = critic_report.get("diagnostics")
    prov_by_node = (
        diagnostics.get("assembly_provenance")
        if isinstance(diagnostics, Mapping)
        else None
    )
    if not isinstance(prov_by_node, Mapping):
        return {"targets": {}}

    category_keys = (
        "provenance_flagged_any",
        "structural_locus_any",
        "single_clade_passthrough",
        "peripheral_single_witness",
        "multi_witness_uncommitted_mix",
        "uncommitted_multi_witness_core",
    )

    targets_out: dict[str, Any] = {}
    skipped_targets: dict[str, str] = {}
    for target in eval_report.targets:
        node_id = target.node_id
        node_prov = prov_by_node.get(node_id)
        if not isinstance(node_prov, Mapping):
            continue
        if target.output_kind != "committed":
            skipped_targets[node_id] = f"output_kind={target.output_kind}"
            continue
        if node_prov.get("columns_stripped", False):
            skipped_targets[node_id] = "columns_stripped"
            continue
        evaluated_ids = {c.concept_id for c in target.evaluation.concepts}
        misses = {c.concept_id for c in target.evaluation.concepts if not c.top_exact_match}
        hits = evaluated_ids - misses
        concept_ids_map = node_prov.get("concept_ids")
        if not isinstance(concept_ids_map, Mapping):
            concept_ids_map = {}

        categories: dict[str, Any] = {}
        for cat in category_keys:
            flagged = {
                str(cid) for cid in (concept_ids_map.get(cat) or ())
            } & evaluated_ids
            on_misses = sorted(flagged & misses)
            on_hits = sorted(flagged & hits)
            flagged_n = len(flagged)
            miss_n = len(misses)
            hit_n = len(hits)
            categories[cat] = {
                "flagged_evaluated_count": flagged_n,
                "flagged_on_misses": len(on_misses),
                "miss_count": miss_n,
                "miss_recall": (len(on_misses) / miss_n if miss_n else None),
                "flagged_on_hits": len(on_hits),
                "hit_count": hit_n,
                "hit_flag_rate": (len(on_hits) / hit_n if hit_n else None),
                "miss_precision": (len(on_misses) / flagged_n if flagged_n else None),
                "flagged_miss_concept_ids": on_misses,
                "flagged_hit_concept_ids": on_hits,
            }

        targets_out[node_id] = {
            "node_id": node_id,
            "target_validity": (
                target.evaluation.target_validity.value
                if target.evaluation.target_validity
                else None
            ),
            "evaluated_concepts": len(evaluated_ids),
            "top_exact_matches": len(hits),
            "top_miss_count": len(misses),
            "categories": categories,
        }

    return {"targets": targets_out, "skipped_targets": skipped_targets}


def _replay_node_overlays(
    node_id: str,
    child_beams: tuple[Any, ...],
    trajectory: Any | None,
    *,
    seg_overlay_id: str | None,
    aln_overlay_id: str | None,
    aligner: LingPyAligner,
    survey_child_beam_top_k: int | None = None,
) -> tuple[tuple[Any, ...], tuple[AlignmentOverride, ...], dict[str, Any]]:
    """Replay ``segment_morphemes`` and ``realign`` tool overlays from a node trajectory."""
    if (seg_overlay_id is None and aln_overlay_id is None) or trajectory is None:
        return (
            child_beams,
            (),
            {
                "segmentation_overlay_id": seg_overlay_id,
                "alignment_overlay_id": aln_overlay_id,
                "segmentation_replayed": False,
                "alignment_replayed": False,
            },
        )
    exchanges = tool_exchanges(trajectory)
    ctx = AgentContext(
        node_id=node_id,
        child_lexicons=tuple(beam_to_lexicon(b) for b in child_beams),
        child_beams=child_beams,
        aligner=aligner,
        survey_child_beam_top_k=survey_child_beam_top_k,
    )
    overlay_reg = default_tool_registry(inventory_protocol="full-payload")
    for ex in exchanges:
        if not ex.get("ok"):
            continue
        ex_name = ex.get("name")
        if ex_name not in ("segment_morphemes", "realign"):
            continue
        raw_args = dict(ex.get("arguments") or {})
        call_id = str(ex.get("call_id") or "replay-overlay")
        try:
            exec_res = overlay_reg.execute(
                LLMToolCall(
                    call_id=call_id,
                    name=str(ex_name),
                    arguments=raw_args,
                ),
                ctx,
            )
            if (
                not exec_res.ok
                and ex_name == "realign"
                and isinstance(raw_args.get("overrides"), (list, tuple))
            ):
                stripped_overrides = []
                changed = False
                for ov in raw_args["overrides"]:
                    if isinstance(ov, Mapping) and ov.get("joins_set_id") is not None:
                        ov_copy = dict(ov)
                        ov_copy["joins_set_id"] = None
                        stripped_overrides.append(ov_copy)
                        changed = True
                    else:
                        stripped_overrides.append(ov)
                if changed:
                    retry_args = dict(raw_args)
                    retry_args["overrides"] = stripped_overrides
                    exec_res = overlay_reg.execute(
                        LLMToolCall(
                            call_id=call_id,
                            name=str(ex_name),
                            arguments=retry_args,
                        ),
                        ctx,
                    )
            if exec_res.ok:
                recorded_res = ex.get("result")
                if isinstance(recorded_res, Mapping):
                    new_res = exec_res.result
                    if ex_name == "segment_morphemes":
                        recorded_id = recorded_res.get("segmentation_overlay_id")
                        new_id = (
                            new_res.get("segmentation_overlay_id")
                            if isinstance(new_res, Mapping)
                            else getattr(new_res, "segmentation_overlay_id", None)
                        )
                        if isinstance(recorded_id, str) and isinstance(new_id, str):
                            ctx.register_overlay_alias(recorded_id, new_id)
                    elif ex_name == "realign":
                        recorded_id = recorded_res.get(
                            "alignment_overlay_id"
                        ) or recorded_res.get("overlay_id")
                        new_id = (
                            new_res.get("alignment_overlay_id")
                            if isinstance(new_res, Mapping)
                            else getattr(new_res, "alignment_overlay_id", None)
                        )
                        if isinstance(recorded_id, str) and isinstance(new_id, str):
                            ctx.register_alignment_overlay_alias(recorded_id, new_id)
        except Exception:
            pass

    scored_children = child_beams
    seg_replayed = False
    if seg_overlay_id is not None:
        resolved_seg = ctx.resolve_overlay_id(seg_overlay_id)
        if resolved_seg in ctx.overlays:
            scored_children = tuple(
                _apply_overlay(beam, ctx, resolved_seg) for beam in child_beams
            )
            seg_replayed = True

    overrides: tuple[AlignmentOverride, ...] = ()
    aln_replayed = False
    if aln_overlay_id is not None:
        resolved_aln = ctx.resolve_alignment_overlay_id(aln_overlay_id)
        if resolved_aln in ctx.alignment_overlays:
            overrides = ctx.alignment_overrides(resolved_aln)
            aln_replayed = True
        else:
            # Fallback when upstream counterfactual beam shifts invalidated live joins_set_id:
            # recover the AlignmentOverride objects directly from the accepted realign exchange.
            matched_realign = None
            for ex in exchanges:
                if not ex.get("ok") or ex.get("name") != "realign":
                    continue
                res = ex.get("result") or {}
                if (
                    res.get("alignment_overlay_id") == aln_overlay_id
                    or res.get("overlay_id") == aln_overlay_id
                ):
                    matched_realign = ex
                    break
            if matched_realign is not None:
                raw_ovs = (matched_realign.get("arguments") or {}).get("overrides") or ()
                recovered: list[AlignmentOverride] = []
                for raw_ov in raw_ovs:
                    if isinstance(raw_ov, Mapping):
                        try:
                            recovered.append(AlignmentOverride.model_validate(raw_ov))
                        except Exception:
                            pass
                if recovered:
                    overrides = tuple(recovered)
                    aln_replayed = True

    return (
        scored_children,
        overrides,
        {
            "segmentation_overlay_id": seg_overlay_id,
            "alignment_overlay_id": aln_overlay_id,
            "segmentation_replayed": seg_replayed,
            "alignment_replayed": aln_replayed,
            "override_count": len(overrides),
        },
    )


def _legacy_peripheral_span_id(
    concept_id: str,
    position: str,
    witness_child_id: str,
    column_indices: Sequence[int],
    evidence_column_ids: Sequence[str | None],
) -> str:
    """Recompute the pre-Wave-1B coordinate-hashed ``pspan-*`` identifier for legacy runs."""
    col_keys = [
        ev_id if ev_id is not None else f"col:{k}"
        for k, ev_id in zip(column_indices, evidence_column_ids, strict=True)
    ]
    digest = hashlib.sha256(
        json.dumps(
            [concept_id, position, witness_child_id, col_keys],
            ensure_ascii=True,
        ).encode()
    ).hexdigest()[:12]
    return f"pspan-{digest}"


def _alignment_reflexes_by_column(
    aln: Any,
    child_ids: Sequence[str],
) -> tuple[tuple[str | None, ...], ...]:
    """Return column-major reflexes aligned to ``child_ids`` order for an ``AlignmentResult``."""
    members = getattr(aln, "members", ()) or ()
    if not members:
        return ()
    width = len(members[0].aligned_segments)
    by_var = {m.variety_id: m.aligned_segments for m in members}
    return tuple(
        tuple(by_var[cid][col_i] if cid in by_var else None for cid in child_ids)
        for col_i in range(width)
    )


def _spans_index_from_reading(
    reading: Any,
    child_ids: Sequence[str],
) -> tuple[
    dict[str, set[str]],
    dict[tuple[str, str, str, tuple[str, ...]], str],
    dict[str, tuple[str, str, str, tuple[str, ...]]],
]:
    """Build span-ID lookup tables for semantic and legacy coordinate ``pspan-*`` IDs."""
    span_ids_by_concept: dict[str, set[str]] = {}
    sig_to_semantic_id: dict[tuple[str, str, str, tuple[str, ...]], str] = {}
    any_id_to_sig: dict[str, tuple[str, str, str, tuple[str, ...]]] = {}
    if reading is None:
        return span_ids_by_concept, sig_to_semantic_id, any_id_to_sig
    for aln in reading.alignments:
        reflexes_by_col = _alignment_reflexes_by_column(aln, child_ids)
        width = len(reflexes_by_col)
        ev_col_ids = tuple(
            ecol.column_id for ecol in aln.evidence_columns
        ) if len(aln.evidence_columns) == width else None
        unit_ids = tuple(
            ecol.scope_id for ecol in aln.evidence_columns
        ) if len(aln.evidence_columns) == width else None
        spans = identify_peripheral_spans(
            aln.concept_id,
            child_ids,
            reflexes_by_col,
            evidence_column_ids=ev_col_ids,
            unit_ids=unit_ids,
            resolved_by_column=None,
        )
        for sp in spans:
            material = tuple(
                s for s in sp.segments if s not in MORPHOLOGICAL_BOUNDARY_TOKENS
            )
            sig = (sp.concept_id, sp.position, sp.witness_child_id, material)
            span_ids_by_concept.setdefault(sp.concept_id, set()).add(
                sp.peripheral_span_id
            )
            sig_to_semantic_id.setdefault(sig, sp.peripheral_span_id)
            any_id_to_sig[sp.peripheral_span_id] = sig
            leg_id = _legacy_peripheral_span_id(
                sp.concept_id,
                sp.position,
                sp.witness_child_id,
                sp.column_indices,
                sp.evidence_column_ids,
            )
            any_id_to_sig[leg_id] = sig
    return span_ids_by_concept, sig_to_semantic_id, any_id_to_sig


def _rebind_residue_dispositions(
    dispositions: Sequence[Any],
    *,
    reading: Any,
    live_reading: Any | None,
    committed_bindings: Sequence[Any],
    child_ids: Sequence[str] = (),
) -> tuple[tuple[Any, ...], dict[str, str]]:
    """Rebind ``ResidueDisposition`` column coordinates onto ``reading``."""
    if not dispositions:
        return (), {}
    old_col_meta: dict[str, tuple[str, str | None, tuple[str | None, ...], int]] = {}
    for b in committed_bindings:
        cid = getattr(b, "concept_id", None)
        col_id = getattr(b, "column_id", None)
        if cid and col_id:
            old_col_meta[col_id] = (
                cid,
                getattr(b, "scope_id", None),
                tuple(getattr(b, "reflexes", ())),
                int(getattr(b, "column_index", 0)),
            )
    if live_reading is not None:
        for aln in live_reading.alignments:
            order = child_ids or tuple(m.variety_id for m in aln.members)
            reflexes_by_col = _alignment_reflexes_by_column(aln, order)
            for col_i, ecol in enumerate(aln.evidence_columns):
                reflexes = reflexes_by_col[col_i] if col_i < len(reflexes_by_col) else ()
                old_col_meta.setdefault(
                    ecol.column_id,
                    (aln.concept_id, ecol.scope_id, reflexes, col_i),
                )

    new_cols_by_concept: dict[
        str, list[tuple[int, str, str | None, tuple[str | None, ...]]]
    ] = {}
    for aln in reading.alignments:
        order = child_ids or tuple(m.variety_id for m in aln.members)
        reflexes_by_col = _alignment_reflexes_by_column(aln, order)
        entries = new_cols_by_concept.setdefault(aln.concept_id, [])
        for col_i, ecol in enumerate(aln.evidence_columns):
            reflexes = reflexes_by_col[col_i] if col_i < len(reflexes_by_col) else ()
            entries.append((col_i, ecol.column_id, ecol.scope_id, reflexes))

    rebound: list[Any] = []
    rebound_map: dict[str, str] = {}
    seen_keys: set[tuple[str, int, str | None]] = set()
    for disp in dispositions:
        candidates = new_cols_by_concept.get(disp.concept_id, [])
        if not candidates:
            continue
        if disp.evidence_column_id is not None:
            exact_same = [
                c for c in candidates if c[1] == disp.evidence_column_id
            ]
            if exact_same:
                col_i, col_id, _, _ = exact_same[0]
                key = (disp.concept_id, col_i, col_id)
                if key not in seen_keys:
                    seen_keys.add(key)
                    rebound.append(
                        disp.model_copy(
                            update={"column_index": col_i, "evidence_column_id": col_id}
                        )
                    )
                continue
            meta = old_col_meta.get(disp.evidence_column_id)
            if meta is not None:
                _cid, old_scope, old_refs, old_idx = meta
                matched = [
                    c
                    for c in candidates
                    if c[2] == old_scope and c[3] == old_refs
                ] or [c for c in candidates if c[3] == old_refs]
                if matched:
                    best = min(matched, key=lambda c: abs(c[0] - old_idx))
                    col_i, col_id, _, _ = best
                    key = (disp.concept_id, col_i, col_id)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        rebound_map[disp.evidence_column_id] = col_id
                        rebound.append(
                            disp.model_copy(
                                update={
                                    "column_index": col_i,
                                    "evidence_column_id": col_id,
                                }
                            )
                        )
                continue
        else:
            max_idx = max(c[0] for c in candidates)
            if 0 <= disp.column_index <= max_idx:
                key = (disp.concept_id, disp.column_index, None)
                if key not in seen_keys:
                    seen_keys.add(key)
                    rebound.append(disp)
    return tuple(rebound), rebound_map


def _rebind_span_dispositions(
    dispositions: Sequence[Any],
    *,
    reading: Any,
    live_reading: Any | None,
    live_step: Any | None,
    child_ids: Sequence[str],
) -> tuple[tuple[Any, ...], dict[str, str]]:
    """Rebind ``SpanDisposition`` ``pspan-*`` IDs (including legacy coordinate hashes) onto ``reading``."""
    if not dispositions:
        return (), {}
    new_ids_by_concept, new_sig_to_id, new_any_to_sig = _spans_index_from_reading(
        reading, child_ids
    )
    old_id_to_sig: dict[str, tuple[str, str, str, tuple[str, ...]]] = dict(
        new_any_to_sig
    )
    if live_reading is not None:
        _, _, live_any_to_sig = _spans_index_from_reading(live_reading, child_ids)
        old_id_to_sig.update(live_any_to_sig)
    if live_step is not None:
        for rep in getattr(live_step, "assembly_reports", ()) or ():
            if not rep.columns:
                continue
            reflexes_by_col = tuple(col.reflexes for col in rep.columns)
            ev_col_ids = tuple(col.evidence_column_id for col in rep.columns)
            unit_ids = tuple(col.unit_id for col in rep.columns)
            spans = identify_peripheral_spans(
                rep.concept_id,
                child_ids,
                reflexes_by_col,
                evidence_column_ids=ev_col_ids,
                unit_ids=unit_ids,
                resolved_by_column=None,
            )
            for sp in spans:
                material = tuple(
                    s for s in sp.segments if s not in MORPHOLOGICAL_BOUNDARY_TOKENS
                )
                sig = (sp.concept_id, sp.position, sp.witness_child_id, material)
                old_id_to_sig.setdefault(sp.peripheral_span_id, sig)
                leg_id = _legacy_peripheral_span_id(
                    sp.concept_id,
                    sp.position,
                    sp.witness_child_id,
                    sp.column_indices,
                    sp.evidence_column_ids,
                )
                old_id_to_sig.setdefault(leg_id, sig)

    rebound: list[Any] = []
    rebound_map: dict[str, str] = {}
    seen_keys: set[tuple[str, str]] = set()
    for disp in dispositions:
        valid_ids = new_ids_by_concept.get(disp.concept_id, set())
        if disp.peripheral_span_id in valid_ids:
            key = (disp.concept_id, disp.peripheral_span_id)
            if key not in seen_keys:
                seen_keys.add(key)
                rebound.append(disp)
            continue
        sig = old_id_to_sig.get(disp.peripheral_span_id)
        if sig is not None:
            new_id = new_sig_to_id.get(sig)
            if new_id is not None:
                key = (disp.concept_id, new_id)
                if key not in seen_keys:
                    seen_keys.add(key)
                    rebound_map[disp.peripheral_span_id] = new_id
                    rebound.append(
                        disp.model_copy(update={"peripheral_span_id": new_id})
                    )
    return tuple(rebound), rebound_map


def counterfactual_assembly_replay(
    run_dir: Path,
    payload: WorkbenchPayload,
    *,
    beam_width: int = BEAM_WIDTH,
    anchor_policy: AnchorPolicy | str | None = None,
    anchor_match_factor: float | None = None,
    anchors_by_node: Mapping[str, Sequence[LexicalForm]] | None = None,
) -> dict[str, Any]:
    """$0 offline replay of saved node commits under `threshold=None`, `0.5`, and opt-in P3 `BeamPolicy`."""
    dataset = ingest_payload(payload)
    root = parse_newick(dataset.tree.newick)
    ids = assign_node_ids(root)
    lex_by_id = {lex.variety_id: lex for lex in dataset.lexicons}

    active_anchors: dict[str, list[LexicalForm]] = {}
    for binding in dataset.historical_form_bindings:
        if binding.role is HistoricalFormRole.ANCHOR:
            active_anchors.setdefault(binding.node_id, []).extend(binding.forms)
    for nid, forms in (anchors_by_node or {}).items():
        active_anchors.setdefault(nid, []).extend(forms)

    result_raw = load_result_or_summary(run_dir)
    summary_path = run_dir / "run_summary.json"
    run_summary = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )
    cfg = run_summary.get("configuration") if isinstance(run_summary, dict) else None
    resolved_anchor_policy = AnchorPolicy(
        anchor_policy
        if anchor_policy is not None
        else (cfg.get("anchor_policy") if isinstance(cfg, dict) and cfg.get("anchor_policy") else AnchorPolicy.ADVISORY)
    )
    resolved_anchor_factor = float(
        anchor_match_factor
        if anchor_match_factor is not None
        else (cfg.get("anchor_match_factor") if isinstance(cfg, dict) and cfg.get("anchor_match_factor") is not None else 100.0)
    )

    with tolerant_legacy_deserialization():
        checkpoint = (
            CheckpointStore(run_dir / "checkpoint.json").load()
            if (run_dir / "checkpoint.json").exists()
            else None
        )
        live_steps: dict[str, ReconstructionStep] = {}
        for raw_step in ((result_raw or {}).get("snapshot") or {}).get("steps", ()):
            step = step_from_artifact(raw_step)
            live_steps[step.parent_node_id] = step
        if checkpoint is not None:
            for node_id, step in checkpoint.steps_by_node.items():
                live_steps.setdefault(node_id, step)

        trajectories = (
            list(TrajectoryDatasetBuilder.read_jsonl(run_dir / "trajectories.jsonl"))
            if (run_dir / "trajectories.jsonl").exists()
            else []
        )
    latest_completed_trajs = {
        t.node_id: t
        for t in trajectories
        if t.completed and t.committed_reconstruction is not None
    }
    latest_committed = {
        nid: t.committed_reconstruction
        for nid, t in latest_completed_trajs.items()
    }

    aligner = LingPyAligner()
    leaf_beams = {
        ids[id(leaf)]: make_leaf_beam(lex_by_id[leaf.label], beam_width=beam_width)
        for leaf in root.get_leaves()
    }
    source_unit_scopes = {
        piece.unit_id
        for lex in dataset.lexicons
        for form in lex.forms
        for analysis in source_analyses(form)
        for piece in analysis.pieces
    }
    replay_policies: tuple[tuple[str, BeamPolicy], ...] = (
        ("single_winner_none", BeamPolicy(tied_confidence_threshold=None)),
        ("tied_beam_0_5", BeamPolicy(tied_confidence_threshold=0.5)),
        (
            "p3_norm_soft_res",
            BeamPolicy(
                normalize_column_outcomes=True,
                soft_unequal_alternatives=True,
                expand_single_unit_residue_ties=True,
                tied_confidence_threshold=None,
            ),
        ),
        ("p3_cladistic_tie", P3_CLADISTIC_TIE_BEAM_POLICY),
        ("b09_cladistic_tie", B09_DEFAULT_BEAM_POLICY),
    )
    policy_by_label = dict(replay_policies)
    regimes: dict[str, dict[str, ReconstructionStep]] = {}
    rebound_by_regime: dict[str, dict[str, dict[str, Any]]] = {}
    for label, policy in replay_policies:
        asm = ProtoInventoryAssembler(
            beam_width=beam_width,
            anchor_policy=resolved_anchor_policy,
            anchor_match_factor=resolved_anchor_factor,
            aligner=aligner,
            beam_policy=policy,
        )
        rule_rec = RuleBasedReconstructor(
            beam_width=beam_width,
            anchor_policy=resolved_anchor_policy,
            anchor_match_factor=resolved_anchor_factor,
            aligner=aligner,
        )
        beams = dict(leaf_beams)
        steps_out: dict[str, ReconstructionStep] = {}
        rebound_nodes: dict[str, dict[str, Any]] = {}
        for children, parent in postorder_groups(root):
            node_id = ids[id(parent)]
            child_ids = tuple(ids[id(c)] for c in children)
            if any(cid not in beams for cid in child_ids):
                continue
            child_beams = tuple(beams[cid] for cid in child_ids)
            node_anchors = tuple(active_anchors.get(node_id, ()))
            committed = latest_committed.get(node_id)
            node_traj = latest_completed_trajs.get(node_id)
            if isinstance(committed, CommittedProtoInventory):
                replay_inventory = committed
                seg_overlay_id = committed.request.segmentation_overlay_id
                aln_overlay_id = committed.request.alignment_overlay_id
                scored_children, overrides, overlay_info = _replay_node_overlays(
                    node_id,
                    child_beams,
                    node_traj,
                    seg_overlay_id=seg_overlay_id,
                    aln_overlay_id=aln_overlay_id,
                    aligner=aligner,
                    survey_child_beam_top_k=policy.survey_child_beam_top_k,
                )
                if committed.evidence_contract_version == "units-v2":
                    reading, _ = evidence_map(
                        tuple(beam_to_lexicon(b) for b in scored_children),
                        aligner,
                        unit_orders=committed.request.unit_orders,
                        overrides=overrides,
                        overlay_ids=(seg_overlay_id, aln_overlay_id),
                        survey_child_beam_top_k=policy.survey_child_beam_top_k,
                    )
                    live_reading = None
                    live_scopes: set[str | None] = set()
                    live_child_beams = tuple(
                        live_steps[cid].output_beam if cid in live_steps else leaf_beams[cid]
                        for cid in child_ids
                        if cid in live_steps or cid in leaf_beams
                    )
                    fresh_bindings = column_bindings(reading, child_ids)
                    bindings_shifted = {
                        b.column_id: tuple(b.reflexes) for b in fresh_bindings
                    } != {
                        b.column_id: tuple(b.reflexes)
                        for b in committed.column_bindings
                    }
                    needs_rebind = (
                        reading.evidence_revision != committed.evidence_revision
                        or bindings_shifted
                    )
                    has_span_disps = bool(committed.request.span_dispositions)
                    has_res_disps = bool(committed.request.residue_dispositions)
                    if (needs_rebind or has_span_disps or has_res_disps) and len(
                        live_child_beams
                    ) == len(child_ids):
                        live_scored, live_overrides, _ = _replay_node_overlays(
                            node_id,
                            live_child_beams,
                            node_traj,
                            seg_overlay_id=seg_overlay_id,
                            aln_overlay_id=aln_overlay_id,
                            aligner=aligner,
                            survey_child_beam_top_k=policy.survey_child_beam_top_k,
                        )
                        live_reading, _ = evidence_map(
                            tuple(beam_to_lexicon(b) for b in live_scored),
                            aligner,
                            unit_orders=committed.request.unit_orders,
                            overrides=live_overrides,
                            overlay_ids=(seg_overlay_id, aln_overlay_id),
                            survey_child_beam_top_k=policy.survey_child_beam_top_k,
                        )
                        live_scopes.update(
                            col.scope_id
                            for aln in live_reading.alignments
                            for col in aln.evidence_columns
                        )
                    rebound_res_disps, rebound_res_map = _rebind_residue_dispositions(
                        committed.request.residue_dispositions,
                        reading=reading,
                        live_reading=live_reading,
                        committed_bindings=committed.column_bindings,
                        child_ids=child_ids,
                    )
                    rebound_span_disps, rebound_span_map = _rebind_span_dispositions(
                        committed.request.span_dispositions,
                        reading=reading,
                        live_reading=live_reading,
                        live_step=live_steps.get(node_id),
                        child_ids=child_ids,
                    )
                    if needs_rebind:
                        rebind_tag = ""
                        if reading.evidence_revision != committed.evidence_revision:
                            base_tag = getattr(reading, "_id_revision_tag", "") or ""
                            rev_suffix = f"r{short_base36(reading.evidence_revision, 4)}"
                            rebind_tag = (
                                base_tag
                                if rev_suffix in base_tag
                                else f"{base_tag}{rev_suffix}"
                            )
                            object.__setattr__(reading, "_id_revision_tag", rebind_tag)
                        new_bindings = column_bindings(reading, child_ids)
                        scored_scopes = {
                            piece.unit_id
                            for beam in scored_children
                            for dist in beam.distributions
                            for cand in dist.candidates
                            if cand.analysis is not None
                            for piece in cand.analysis.pieces
                        }
                        all_scopes = (
                            {
                                col.scope_id
                                for aln in reading.alignments
                                for col in aln.evidence_columns
                            }
                            | {getattr(b, "scope_id", None) for b in committed.column_bindings}
                            | live_scopes
                            | scored_scopes
                            | {u for uo in committed.request.unit_orders for u in uo.unit_ids}
                            | source_unit_scopes
                            | {"whole:unknown", None}
                        )
                        old_to_new_scope: dict[str | None, str | None] = {
                            sc: sc for sc in all_scopes
                        }
                        for sc in list(all_scopes):
                            if isinstance(sc, str) and sc.startswith("boundary:cog:"):
                                rest = sc[len("boundary:cog:") :]
                                if ":cog:" in rest:
                                    left_cog, right_cog = rest.split(":cog:", 1)
                                    left_legacy = left_cog.split("#", 1)[0]
                                    right_legacy = right_cog.split("#", 1)[0]
                                    for btok in ("+", "-"):
                                        old_to_new_scope.setdefault(
                                            f"boundary:{left_legacy}:{right_legacy}:{btok}",
                                            sc,
                                        )
                        new_id_map = dict(unit_set_id_map(reading, tuple(child_ids)))
                        next_extra_idx = len(new_id_map) + 1
                        live_sid_to_scope: dict[str, str | None] = {}
                        if live_reading is not None:
                            for (_refs, sc), lsid in unit_set_id_map(
                                live_reading, tuple(child_ids)
                            ).items():
                                live_sid_to_scope[lsid] = sc
                        old_to_new_set_id: dict[str, str] = {}
                        for comm in committed.request.commitments:
                            matched_new_sc: str | None = None
                            found = False
                            if comm.set_id in live_sid_to_scope:
                                old_sc = live_sid_to_scope[comm.set_id]
                                matched_new_sc = old_to_new_scope.get(old_sc, old_sc)
                                found = True
                            if not found:
                                for old_sc, new_sc in old_to_new_scope.items():
                                    candidate_old = unit_set_id(
                                        comm.reflexes,
                                        old_sc,
                                        tuple(child_ids),
                                        committed.evidence_revision,
                                    )
                                    if candidate_old == comm.set_id:
                                        matched_new_sc = new_sc
                                        found = True
                                        break
                            if not found:
                                for (_refs, new_sc), nsid in new_id_map.items():
                                    if _refs == comm.reflexes and nsid == comm.set_id:
                                        matched_new_sc = new_sc
                                        found = True
                                        break
                            if (
                                not found
                                and is_local_set_id(comm.set_id)
                                and not is_legacy_local_set_id(comm.set_id)
                            ):
                                # Compact U* ID under changed revision tag when live_reading is unavailable.
                                comm_base = comm.set_id.split("-", 1)[0]
                                for (_refs, new_sc), nsid in new_id_map.items():
                                    if (
                                        _refs == comm.reflexes
                                        and nsid.split("-", 1)[0] == comm_base
                                    ):
                                        matched_new_sc = new_sc
                                        found = True
                                        break
                                if not found:
                                    same_reflex_scopes = [
                                        new_sc
                                        for (_refs, new_sc) in new_id_map
                                        if _refs == comm.reflexes
                                    ]
                                    if len(same_reflex_scopes) == 1:
                                        matched_new_sc = same_reflex_scopes[0]
                                        found = True
                            if found:
                                key = (comm.reflexes, matched_new_sc)
                                new_sid = new_id_map.get(key)
                                if new_sid is None:
                                    new_sid = format_local_set_id(
                                        next_extra_idx, rebind_tag
                                    )
                                    next_extra_idx += 1
                                    new_id_map[key] = new_sid
                                old_to_new_set_id[comm.set_id] = new_sid
                        rebound_commitments = tuple(
                            comm.model_copy(
                                update={
                                    "set_id": old_to_new_set_id[comm.set_id],
                                    "merges_with_set_id": (
                                        old_to_new_set_id.get(comm.merges_with_set_id)
                                        if comm.merges_with_set_id is not None
                                        else None
                                    ),
                                }
                            )
                            for comm in committed.request.commitments
                            if comm.set_id in old_to_new_set_id
                        )
                        rebound_shared_claims = tuple(
                            claim.model_copy(
                                update={
                                    "member_set_ids": mapped_members,
                                    "exclude_set_ids": tuple(
                                        old_to_new_set_id[sid]
                                        for sid in claim.exclude_set_ids
                                        if sid in old_to_new_set_id
                                    ),
                                }
                            )
                            for claim in committed.approved_shared_claims
                            if (
                                mapped_members := tuple(
                                    old_to_new_set_id[sid]
                                    for sid in (claim.member_set_ids or ())
                                    if sid in old_to_new_set_id
                                )
                            )
                        )
                        with tolerant_legacy_deserialization():
                            replay_inventory = CommittedProtoInventory.model_validate_json(
                                committed.model_copy(
                                    update={
                                        "evidence_revision": reading.evidence_revision,
                                        "column_bindings": new_bindings,
                                        "approved_shared_claims": rebound_shared_claims,
                                        "request": committed.request.model_copy(
                                            update={
                                                "commitments": rebound_commitments,
                                                "residue_dispositions": rebound_res_disps,
                                                "span_dispositions": rebound_span_disps,
                                            }
                                        ),
                                    }
                                ).model_dump_json()
                            )
                        rebound_nodes[node_id] = {
                            "original_evidence_revision": committed.evidence_revision,
                            "rebound_evidence_revision": reading.evidence_revision,
                            "overlay_replay": overlay_info,
                            "rebound_set_id_map": dict(old_to_new_set_id),
                            "rebound_residue_disposition_map": dict(rebound_res_map),
                            "rebound_span_disposition_map": dict(rebound_span_map),
                            "rebound_merges_with_pairs": [
                                {
                                    "set_id": c.set_id,
                                    "merges_with_set_id": c.merges_with_set_id,
                                }
                                for c in replay_inventory.request.commitments
                                if c.merges_with_set_id is not None
                            ],
                        }
                    elif (
                        rebound_res_disps != committed.request.residue_dispositions
                        or rebound_span_disps != committed.request.span_dispositions
                    ):
                        with tolerant_legacy_deserialization():
                            replay_inventory = CommittedProtoInventory.model_validate_json(
                                committed.model_copy(
                                    update={
                                        "request": committed.request.model_copy(
                                            update={
                                                "residue_dispositions": rebound_res_disps,
                                                "span_dispositions": rebound_span_disps,
                                            }
                                        ),
                                    }
                                ).model_dump_json()
                            )
                        rebound_nodes[node_id] = {
                            "original_evidence_revision": committed.evidence_revision,
                            "rebound_evidence_revision": reading.evidence_revision,
                            "overlay_replay": overlay_info,
                            "rebound_set_id_map": {},
                            "rebound_residue_disposition_map": dict(rebound_res_map),
                            "rebound_span_disposition_map": dict(rebound_span_map),
                            "rebound_merges_with_pairs": [],
                        }
                step = asm.reconstruct(
                    node_id,
                    scored_children,
                    inventory=replay_inventory,
                    anomalies=replay_inventory.request.anomalies,
                    anchors=node_anchors,
                    overrides=overrides,
                )
                if step.input_beams != child_beams:
                    step = step.model_copy(update={"input_beams": child_beams})
            elif committed is not None:
                rule_seg_overlay_id = getattr(
                    getattr(committed, "request", None),
                    "segmentation_overlay_id",
                    None,
                )
                scored_children, _, _ = _replay_node_overlays(
                    node_id,
                    child_beams,
                    node_traj,
                    seg_overlay_id=rule_seg_overlay_id,
                    aln_overlay_id=None,
                    aligner=aligner,
                    survey_child_beam_top_k=policy.survey_child_beam_top_k,
                )
                step = rule_rec.reconstruct(
                    node_id,
                    scored_children,
                    rules=committed.parsed_rules,
                    anomalies=committed.request.anomalies,
                    anchors=node_anchors,
                )
                if step.input_beams != child_beams:
                    step = step.model_copy(update={"input_beams": child_beams})
            elif node_id in live_steps:
                step = rule_rec.reconstruct(node_id, child_beams, anchors=node_anchors)
                if live_steps[node_id].diagnostics.failure_fallback:
                    step = step.model_copy(
                        update={
                            "diagnostics": step.diagnostics.model_copy(
                                update={"failure_fallback": True}
                            )
                        }
                    )
            else:
                continue
            steps_out[node_id] = step
            beams[node_id] = step.output_beam
        regimes[label] = steps_out
        rebound_by_regime[label] = rebound_nodes

    latest_trajs_by_node = {t.node_id: t for t in trajectories}
    live_node_failures = list((result_raw or {}).get("node_failures") or ())
    regime_summaries: dict[str, Any] = {}
    for label, steps_map in regimes.items():
        synthetic_result: dict[str, Any] = {
            "snapshot": {
                "steps": [
                    s.model_dump(mode="json", exclude_computed_fields=True)
                    for s in steps_map.values()
                ]
            },
            "node_failures": live_node_failures,
        }
        replay_trajectories = tuple(
            (
                traj.model_copy(update={"reconstruction_step": steps_map[nid]})
                if (
                    traj.completed
                    and traj.committed_reconstruction is not None
                    and nid in steps_map
                )
                else traj.model_copy(update={"reconstruction_step": None})
            )
            for nid, traj in latest_trajs_by_node.items()
            if nid in steps_map or not traj.completed
        )
        rep = evaluate_run(payload, synthetic_result, trajectories=replay_trajectories)
        r06 = compute_r06_contrast_by_target(rep)
        diag_rep = evaluate_run_diagnostics(
            payload, synthetic_result, trajectories=replay_trajectories, report=rep
        )
        regime_summaries[label] = {
            "beam_policy": policy_by_label[label].settings_dict(),
            "nodes_replayed": sorted(steps_map),
            "rebound_nodes": rebound_by_regime[label],
            "validated_target_summary": rep.validated_target_summary.model_dump(mode="json"),
            "raw_target_summary": rep.raw_target_summary.model_dump(mode="json"),
            "tie_diagnostics": diag_rep["tie_diagnostics"],
            "segment_only_diagnostics": diag_rep["segment_only_diagnostics"],
            "targets": {
                t.node_id: {
                    "top_exact_matches": t.evaluation.top_exact_matches,
                    "beam_exact_matches": t.evaluation.beam_exact_matches,
                    "evaluated_concepts": t.evaluation.evaluated_concepts,
                    "top_exact_rate": t.evaluation.top_exact_rate,
                    "beam_exact_rate": t.evaluation.beam_exact_rate,
                    "mean_top_ned": (
                        t.evaluation.graded.top_normalized_edit_distance.mean
                        if t.evaluation.graded
                        and t.evaluation.graded.top_normalized_edit_distance
                        else None
                    ),
                    "mean_beam_ned": (
                        t.evaluation.graded.beam_best_normalized_edit_distance.mean
                        if t.evaluation.graded
                        and t.evaluation.graded.beam_best_normalized_edit_distance
                        else None
                    ),
                    "r06_contrast": r06.get(t.node_id),
                    "tie_diagnostics": diag_rep["tie_diagnostics"]["by_target"].get(
                        t.node_id
                    ),
                    "segment_only": diag_rep["segment_only_diagnostics"][
                        "by_target"
                    ].get(t.node_id),
                }
                for t in rep.targets
            },
            "multi_candidate_concept_counts": {
                nid: sum(1 for d in step.output_beam.distributions if len(d.candidates) > 1)
                for nid, step in steps_map.items()
            },
        }

    node_deltas: dict[str, Any] = {}
    for nid in sorted(set(regimes["single_winner_none"]) & set(regimes["tied_beam_0_5"])):
        s_none = regimes["single_winner_none"][nid]
        s_tied = regimes["tied_beam_0_5"][nid]
        s_p3 = regimes.get("p3_norm_soft_res", {}).get(nid)
        s_b09 = regimes.get("b09_cladistic_tie", {}).get(nid)
        dist_none = {d.concept_id: d for d in s_none.output_beam.distributions}
        dist_tied = {d.concept_id: d for d in s_tied.output_beam.distributions}
        common = sorted(set(dist_none) & set(dist_tied))
        top_changed = [
            cid
            for cid in common
            if dist_none[cid].candidates[0].segments != dist_tied[cid].candidates[0].segments
        ]
        beam_changed = [
            cid
            for cid in common
            if [c.segments for c in dist_none[cid].candidates]
            != [c.segments for c in dist_tied[cid].candidates]
        ]
        p3_top_changed: list[str] = []
        p3_beam_changed: list[str] = []
        if s_p3 is not None:
            dist_p3 = {d.concept_id: d for d in s_p3.output_beam.distributions}
            common_p3 = sorted(set(dist_none) & set(dist_p3))
            p3_top_changed = [
                cid
                for cid in common_p3
                if dist_none[cid].candidates[0].segments
                != dist_p3[cid].candidates[0].segments
            ]
            p3_beam_changed = [
                cid
                for cid in common_p3
                if [c.segments for c in dist_none[cid].candidates]
                != [c.segments for c in dist_p3[cid].candidates]
            ]
        committed_obj = latest_committed.get(nid)
        low_conf_count = (
            sum(1 for c in committed_obj.request.commitments if c.confidence <= 0.5)
            if isinstance(committed_obj, CommittedProtoInventory)
            else 0
        )
        live_matches_tied = (
            live_steps[nid].output_beam.model_dump(mode="json")
            == s_tied.output_beam.model_dump(mode="json")
            if nid in live_steps
            else None
        )
        live_matches_p3 = (
            live_steps[nid].output_beam.model_dump(mode="json")
            == s_p3.output_beam.model_dump(mode="json")
            if s_p3 is not None and nid in live_steps
            else None
        )
        live_matches_b09 = (
            live_steps[nid].output_beam.model_dump(mode="json")
            == s_b09.output_beam.model_dump(mode="json")
            if s_b09 is not None and nid in live_steps
            else None
        )
        node_deltas[nid] = {
            "low_confidence_le_0_5_commitments": low_conf_count,
            "top_candidate_changed_concepts": top_changed,
            "beam_candidates_changed_concepts": beam_changed,
            "p3_top_candidate_changed_concepts": p3_top_changed,
            "p3_beam_candidates_changed_concepts": p3_beam_changed,
            "live_beam_matches_tied_0_5_replay": live_matches_tied,
            "live_beam_matches_p3_replay": live_matches_p3,
            "live_beam_matches_b09_cladistic_tie_replay": live_matches_b09,
        }

    return {
        "replay_cost_usd": 0.0,
        "regimes": regime_summaries,
        "node_deltas": node_deltas,
    }


def evaluate_benchmark_run(
    run_dir: Path | None = None,
    *,
    experiment_dir: Path = DEFAULT_EXPERIMENT_DIR,
    payload: WorkbenchPayload | None = None,
    stage: str | None = None,
    family: str | None = None,
    write_artifacts: bool = True,
) -> dict[str, Any]:
    """Full `$0` post-run evaluation: critic, `task02-v1`, `ties-v1`, `task01-v1` segment-only, `R06` contrast, P1 join, replay & ledger."""
    from cognate_reconstruction.evaluation.critic import audit_run_directory

    experiment_dir = experiment_dir.resolve()
    profile = resolve_benchmark_profile(experiment_dir, stage=stage, family=family)
    target_run = (
        run_dir or default_run_dir(experiment_dir, stage=profile.stage, family=profile.family)
    ).resolve()
    if payload is None:
        payload, _, _ = load_benchmark_payload(
            None, experiment_dir=experiment_dir, family=profile.family
        )
    tones_present = _has_tone_tokens(payload)
    if profile.tones_required and not tones_present:
        raise ValueError("Evaluation payload must preserve tone tokens intact")

    result_raw = load_result_or_summary(target_run)
    trajectories = (
        list(TrajectoryDatasetBuilder.read_jsonl(target_run / "trajectories.jsonl"))
        if (target_run / "trajectories.jsonl").exists()
        else []
    )
    summary_path = target_run / "run_summary.json"
    run_summary = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )

    task02_report = evaluate_run(payload, result_raw, trajectories)
    run_diagnostics = evaluate_run_diagnostics(
        payload, result_raw, trajectories, report=task02_report
    )
    r06_contrast = compute_r06_contrast_by_target(task02_report)
    critic_report = audit_run_directory(target_run, payload=payload)
    provenance_target_join = join_assembly_provenance_with_targets(
        critic_report, task02_report
    )
    replay_report = counterfactual_assembly_replay(target_run, payload)
    if write_artifacts:
        write_batch_ledger(
            experiment_dir, run_dir=target_run, stage=profile.stage, family=profile.family
        )
    resources = read_run_resources(target_run)
    cost_breakdown = compute_cached_adjusted_cost_usd(
        resources, experiment_dir / "inputs" / "price-table.json"
    )

    per_node_curves: dict[str, Any] = {}
    for traj in trajectories:
        resp_inputs = [
            r.usage.input_tokens
            for r in traj.provider_responses
            if r.usage is not None and r.usage.input_tokens is not None
        ]
        resp_cached = [
            r.usage.cached_input_tokens
            for r in traj.provider_responses
            if r.usage is not None and r.usage.cached_input_tokens is not None
        ]
        per_node_curves[traj.node_id] = {
            "trajectory_id": traj.trajectory_id,
            "completed": traj.completed,
            "turns": traj.metrics.turn_count,
            "tool_calls": traj.metrics.tool_call_count,
            "failed_tool_calls": traj.metrics.failed_tool_call_count,
            "compacted_tool_results": traj.metrics.compacted_tool_results,
            "peak_input_tokens": max(resp_inputs) if resp_inputs else None,
            "total_input_tokens": sum(resp_inputs) if resp_inputs else 0,
            "total_cached_input_tokens": sum(resp_cached) if resp_cached else 0,
            "fits_96k_local_qwen_watermark": (
                (max(resp_inputs) <= LOCAL_QWEN_WATERMARK_TOKENS) if resp_inputs else None
            ),
        }

    expected_internal_nodes = postorder_internal_node_ids(payload)
    expected_count = len(expected_internal_nodes)
    usable = (
        task02_report.run_status == "finished"
        and len(task02_report.completed_node_ids) == expected_count
    )
    raw_beam_policy = run_summary.get("beam_policy")
    if isinstance(raw_beam_policy, Mapping):
        resolved_beam_policy: dict[str, Any] | None = dict(raw_beam_policy)
    elif run_summary:
        resolved_beam_policy = BeamPolicy(
            normalize_column_outcomes=bool(run_summary.get("normalize_column_outcomes", False)),
            soft_unequal_alternatives=bool(run_summary.get("soft_unequal_alternatives", False)),
            expand_single_unit_residue_ties=bool(
                run_summary.get("expand_single_unit_residue_ties", False)
            ),
            tied_confidence_threshold=run_summary.get("tied_confidence_threshold"),
            survey_child_beam_top_k=run_summary.get("survey_child_beam_top_k"),
            max_group_deviations=run_summary.get("max_group_deviations"),
            peripheral_residue_policy=run_summary.get(
                "peripheral_residue_policy", "witness_default"
            ),
        ).settings_dict()
    else:
        resolved_beam_policy = None

    family_label = "Polynesian" if profile.family == "polynesian" else "Burmish"
    report: dict[str, Any] = {
        "evaluation_version": f"{profile.stage.lower()}-real-family-eval-v1",
        "evaluated_at": _now(),
        "run_dir": str(target_run),
        "family": profile.family,
        "tones_preserved": tones_present,
        "stage_gate": {
            "usable": usable,
            "reason": (
                f"all {expected_count} {family_label} internal nodes committed without fallback"
                if usable
                else f"run_status={task02_report.run_status}"
            ),
        },
        "runtime_metadata": {
            "tied_confidence_threshold": run_summary.get("tied_confidence_threshold"),
            "compaction_watermark_tokens": run_summary.get("compaction_watermark_tokens"),
            "compaction": run_summary.get("compaction"),
            "effective_run_caps": run_summary.get("effective_run_caps"),
            "report_extensions": run_summary.get("report_extensions"),
            "beam_policy": resolved_beam_policy,
            "phoneme_class_mode": run_summary.get("phoneme_class_mode", "off"),
        },
        "task02_evaluation": task02_report.model_dump(mode="json"),
        "tie_diagnostics": run_diagnostics["tie_diagnostics"],
        "segment_only_diagnostics": run_diagnostics["segment_only_diagnostics"],
        "r06_corpus_contrast_equivalence": r06_contrast,
        "critic_audit": critic_report,
        "assembly_provenance_target_join": provenance_target_join,
        "counterfactual_tied_beam_replay": replay_report,
        "per_node_prompt_cache_profile": per_node_curves,
        "resources": resources.as_dict(),
        "cost_breakdown": cost_breakdown,
        "batch_ledger_path": str(experiment_dir / LEDGER_FILE),
    }
    if write_artifacts:
        (target_run / EVALUATION_FILE).write_text(
            json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
        )
    return report


def _add_profile_args(subparser: argparse.ArgumentParser, *, include_protocol_and_tokens: bool) -> None:
    subparser.add_argument(
        "--stage",
        choices=SUPPORTED_STAGES,
        help="Benchmark stage profile (auto-detected from manifest or b04-*/b06-*/b07-*/b08-*/b09-* experiment dir when omitted)",
    )
    subparser.add_argument(
        "--family",
        choices=SUPPORTED_FAMILIES,
        help="Benchmark family (auto-detected from manifest or definition/experiment dir when omitted)",
    )
    if include_protocol_and_tokens:
        subparser.add_argument(
            "--protocol",
            choices=SUPPORTED_PROTOCOLS,
            help="Inventory protocol override (defaults to stored-hypothesis; stored-hypothesis-v2 accepted as an alias)",
        )
        subparser.add_argument(
            "--max-output-tokens",
            type=int,
            help="Max output tokens override (defaults to 32768 for B02, 49152 for B04/B06/B07/B08/B09)",
        )
        subparser.add_argument(
            "--report-extension",
            dest="report_extensions",
            action="append",
            choices=sorted(ALLOWED_REPORT_EXTENSIONS),
            help=(
                "Opt-in report extension(s) to forward to cli.py infer "
                "(repeatable; B07/B08/B09 default to assembly_provenance and context_association)"
            ),
        )
        subparser.add_argument(
            "--normalize-column-outcomes",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Override P3 BeamPolicy normalize_column_outcomes (B08/B09 default to enabled)",
        )
        subparser.add_argument(
            "--soft-unequal-alternatives",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Override P3 BeamPolicy soft_unequal_alternatives (B08/B09 default to enabled)",
        )
        subparser.add_argument(
            "--expand-single-unit-residue-ties",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Override P3 BeamPolicy expand_single_unit_residue_ties (B08/B09 default to enabled)",
        )
        subparser.add_argument(
            "--tied-confidence-threshold",
            type=float,
            default=None,
            help=(
                "Override BeamPolicy tied_confidence_threshold in [0.0, 1.0) "
                "(0.0 clears threshold to None; B02-B07 default 0.5, B08/B09 default to None)"
            ),
        )
        subparser.add_argument(
            "--survey-child-beam-top-k",
            default=None,
            help=(
                "Override BeamPolicy survey_child_beam_top_k (positive integer or "
                "none/all/0; B02-B08 default to None, B09 defaults to 3)"
            ),
        )
        subparser.add_argument(
            "--max-group-deviations",
            default=None,
            help=(
                "Override BeamPolicy max_group_deviations (non-negative integer or "
                "none/unlimited; B02-B08 default to None, B09 defaults to 1)"
            ),
        )
        subparser.add_argument(
            "--peripheral-residue-policy",
            choices=("witness_default", "cladistic_tie"),
            default=None,
            help=(
                "Override BeamPolicy peripheral_residue_policy "
                "('witness_default' or 'cladistic_tie'; B02-B08 default to 'witness_default', "
                "B09 defaults to 'cladistic_tie')"
            ),
        )
        subparser.add_argument(
            "--phoneme-class-mode",
            choices=PHONEME_CLASS_MODES,
            default=None,
            help=(
                "Override phoneme class conditioning mode forwarded to cli.py infer "
                "('off', 'model', or 'file'; B02-B08 default to 'off', B09 defaults to 'model')"
            ),
        )
        subparser.add_argument(
            "--phoneme-classes-file",
            type=str,
            default=None,
            help=(
                "Path to phoneme class spec JSON/YAML forwarded to cli.py infer "
                "(valid only with --phoneme-class-mode file)"
            ),
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    fr = sub.add_parser(
        "freeze",
        help="Write frozen benchmark inputs, source_manifest.json, and manifest.<stage>-<family>.json",
    )
    fr.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    fr.add_argument("--definition", type=Path, default=None)
    _add_profile_args(fr, include_protocol_and_tokens=True)

    s1 = sub.add_parser(
        "run-stage1",
        help="Launch Stage 1 (--stop-after-node <gate_node_id>)",
    )
    s1.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    s1.add_argument("--run-dir", type=Path)
    s1.add_argument("--payload", type=Path)
    s1.add_argument("--dry-run", action="store_true")
    s1.add_argument(
        "--compaction-watermark-tokens",
        type=int,
        default=None,
        help="Optional prompt-token compaction watermark forwarded to cli.py infer (>= 8192).",
    )
    _add_profile_args(s1, include_protocol_and_tokens=True)

    g1 = sub.add_parser(
        "gate-stage1",
        help="Run $0 inspect_run + audit_run_directory on Stage 1 and write gate_stage1.json",
    )
    g1.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    g1.add_argument("--run-dir", type=Path)
    g1.add_argument("--definition", type=str)
    _add_profile_args(g1, include_protocol_and_tokens=False)

    s2 = sub.add_parser(
        "run-stage2-resume",
        help="Resume Stage 1 checkpoint (--resume) through the remaining family nodes",
    )
    s2.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    s2.add_argument("--run-dir", type=Path)
    s2.add_argument("--payload", type=Path)
    s2.add_argument("--dry-run", action="store_true")
    s2.add_argument(
        "--unknown-cost-reserve-usd",
        type=float,
        default=None,
        help=(
            "Optional positive worst-case USD reserve per unknown-cost request "
            "forwarded to cli.py infer --resume."
        ),
    )
    s2.add_argument(
        "--resume-max-turns",
        type=int,
        default=None,
        help=(
            "Resume-only override for per-node model turn cap (0 = unlimited) "
            "forwarded to cli.py infer --resume."
        ),
    )
    s2.add_argument(
        "--resume-max-tool-calls",
        type=int,
        default=None,
        help=(
            "Resume-only override for per-node tool-call cap (0 = unlimited) "
            "forwarded to cli.py infer --resume."
        ),
    )
    s2.add_argument(
        "--compaction-watermark-tokens",
        type=int,
        default=None,
        help="Optional prompt-token compaction watermark forwarded to cli.py infer (>= 8192).",
    )
    s2.add_argument(
        "--resume-compaction-watermark-tokens",
        type=int,
        default=None,
        help=(
            "Resume-only advisory compaction watermark override (>= 8192, e.g. 400000 "
            "to resume a legacy 256000 checkpoint at 400k) forwarded to cli.py infer --resume."
        ),
    )
    _add_profile_args(s2, include_protocol_and_tokens=True)

    ev = sub.add_parser(
        "evaluate",
        help="Run $0 full evaluation (critic, task02-v1, R06 contrast, replay, certified ledger)",
    )
    ev.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT_DIR)
    ev.add_argument("--run-dir", type=Path)
    ev.add_argument("--definition", type=str)
    ev.add_argument(
        "--no-write",
        action="store_true",
        help="Compute evaluation read-only without writing batch_ledger.json or evaluation.json",
    )
    _add_profile_args(ev, include_protocol_and_tokens=False)

    return parser


def _resolve_cli_beam_policy_override(
    args: argparse.Namespace,
    *,
    ignore_frozen_manifest: bool = False,
) -> BeamPolicy | None:
    from cognate_reconstruction.cli import (
        _parse_max_group_deviations,
        _parse_survey_child_beam_top_k,
    )

    norm = getattr(args, "normalize_column_outcomes", None)
    soft = getattr(args, "soft_unequal_alternatives", None)
    expand = getattr(args, "expand_single_unit_residue_ties", None)
    threshold = getattr(args, "tied_confidence_threshold", None)
    top_k_raw = getattr(args, "survey_child_beam_top_k", None)
    max_dev_raw = getattr(args, "max_group_deviations", None)
    peripheral_raw = getattr(args, "peripheral_residue_policy", None)
    if (
        norm is None
        and soft is None
        and expand is None
        and threshold is None
        and top_k_raw is None
        and max_dev_raw is None
        and peripheral_raw is None
    ):
        return None
    if threshold is not None and (
        isinstance(threshold, bool)
        or not math.isfinite(threshold)
        or not (0.0 <= threshold < 1.0)
    ):
        raise ValueError("--tied-confidence-threshold must be finite and in [0.0, 1.0)")
    base = resolve_benchmark_profile(
        args.experiment_dir,
        stage=args.stage,
        family=args.family,
        protocol=args.protocol,
        max_output_tokens=args.max_output_tokens,
        report_extensions=args.report_extensions,
        definition=getattr(args, "definition", None),
        ignore_frozen_manifest=ignore_frozen_manifest,
    ).beam_policy
    resolved_soft = base.soft_unequal_alternatives if soft is None else bool(soft)
    resolved_expand = (
        base.expand_single_unit_residue_ties if expand is None else bool(expand)
    )
    resolved_top_k = (
        base.survey_child_beam_top_k
        if top_k_raw is None
        else _parse_survey_child_beam_top_k(top_k_raw)
    )
    resolved_max_dev = (
        base.max_group_deviations
        if max_dev_raw is None
        else _parse_max_group_deviations(
            max_dev_raw,
            soft_unequal_alternatives=resolved_soft,
            expand_single_unit_residue_ties=resolved_expand,
        )
    )
    return BeamPolicy(
        normalize_column_outcomes=base.normalize_column_outcomes if norm is None else bool(norm),
        soft_unequal_alternatives=resolved_soft,
        expand_single_unit_residue_ties=resolved_expand,
        tied_confidence_threshold=(
            base.tied_confidence_threshold if threshold is None else float(threshold)
        ),
        survey_child_beam_top_k=resolved_top_k,
        max_group_deviations=resolved_max_dev,
        peripheral_residue_policy=(
            base.peripheral_residue_policy
            if peripheral_raw is None
            else peripheral_raw
        ),
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "freeze":
        out = freeze(
            args.experiment_dir,
            definition=args.definition,
            stage=args.stage,
            family=args.family,
            protocol=args.protocol,
            max_output_tokens=args.max_output_tokens,
            report_extensions=args.report_extensions,
            beam_policy=_resolve_cli_beam_policy_override(args, ignore_frozen_manifest=True),
            phoneme_class_mode=args.phoneme_class_mode,
            phoneme_classes_file=args.phoneme_classes_file,
        )
        print(json.dumps(out, indent=2))
    elif args.command == "run-stage1":
        out = run_stage1(
            args.experiment_dir,
            run_dir=args.run_dir,
            payload_path=args.payload,
            dry_run=args.dry_run,
            stage=args.stage,
            family=args.family,
            protocol=args.protocol,
            max_output_tokens=args.max_output_tokens,
            report_extensions=args.report_extensions,
            beam_policy=_resolve_cli_beam_policy_override(args),
            phoneme_class_mode=args.phoneme_class_mode,
            phoneme_classes_file=args.phoneme_classes_file,
            compaction_watermark_tokens=args.compaction_watermark_tokens,
        )
        print(json.dumps(out, indent=2))
        if out.get("refused") or (out.get("launched") and out.get("exit_code", 0) != 0):
            raise SystemExit(1)
    elif args.command == "gate-stage1":
        payload = (
            load_benchmark_payload(
                args.definition, experiment_dir=args.experiment_dir, family=args.family
            )[0]
            if args.definition
            else None
        )
        out = gate_stage1(
            args.run_dir,
            experiment_dir=args.experiment_dir,
            payload=payload,
            stage=args.stage,
            family=args.family,
        )
        print(json.dumps(out["stage_gate"], indent=2))
        if not out["usable"]:
            raise SystemExit(1)
    elif args.command == "run-stage2-resume":
        out = run_stage2_resume(
            args.experiment_dir,
            run_dir=args.run_dir,
            payload_path=args.payload,
            dry_run=args.dry_run,
            stage=args.stage,
            family=args.family,
            protocol=args.protocol,
            max_output_tokens=args.max_output_tokens,
            report_extensions=args.report_extensions,
            beam_policy=_resolve_cli_beam_policy_override(args),
            phoneme_class_mode=args.phoneme_class_mode,
            phoneme_classes_file=args.phoneme_classes_file,
            unknown_cost_reserve_usd=args.unknown_cost_reserve_usd,
            resume_max_turns=args.resume_max_turns,
            resume_max_tool_calls=args.resume_max_tool_calls,
            compaction_watermark_tokens=args.compaction_watermark_tokens,
            resume_compaction_watermark_tokens=args.resume_compaction_watermark_tokens,
        )
        print(json.dumps(out, indent=2))
        if out.get("refused") or (out.get("launched") and out.get("exit_code", 0) != 0):
            raise SystemExit(1)
    elif args.command == "evaluate":
        payload = (
            load_benchmark_payload(
                args.definition, experiment_dir=args.experiment_dir, family=args.family
            )[0]
            if args.definition
            else None
        )
        out = evaluate_benchmark_run(
            args.run_dir,
            experiment_dir=args.experiment_dir,
            payload=payload,
            stage=args.stage,
            family=args.family,
            write_artifacts=not args.no_write,
        )
        print(
            json.dumps(
                {
                    "stage_gate": out["stage_gate"],
                    "r06_corpus_contrast_equivalence": out["r06_corpus_contrast_equivalence"],
                    "critic_total_defects": out["critic_audit"].get("total_defect_count"),
                    "cost_breakdown": out["cost_breakdown"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
