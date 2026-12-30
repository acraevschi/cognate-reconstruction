"""Offline tests for extracted `prompts/*.md` packaging and `stored-hypothesis` consolidation (`$0`)."""

from __future__ import annotations

import hashlib
import json
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from setuptools import Distribution
from setuptools.command.build_py import build_py

from cognate_reconstruction import cli
from cognate_reconstruction.agent import instructions as instructions_mod
from cognate_reconstruction.agent.instructions import (
    INVENTORY_PROTOCOLS,
    load_agent_instructions,
    normalize_inventory_protocol,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    MessageRole,
    NodeLexiconSummary,
    NodePromptPayload,
    SummarizeCorrespondencesArgs,
    SummarizeCorrespondencesV2Args,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools import stored_hypothesis as stored_hypothesis_mod
from cognate_reconstruction.agent.trajectory import AgentNodeMetrics, AgentTrajectory
from cognate_reconstruction.evaluation.critic import critic_system_instructions

ROOT = Path(__file__).resolve().parents[2]
AGENT_SYSTEM_PROMPT = ROOT / "cognate_reconstruction/agent/prompts/system_prompt.md"
AGENT_STORED_PROMPT = ROOT / "cognate_reconstruction/agent/prompts/stored_hypothesis.md"
CRITIC_SYSTEM_PROMPT = ROOT / "cognate_reconstruction/evaluation/prompts/critic_system.md"
LEGACY_SYSTEM_PROMPT = ROOT / "cognate_reconstruction/agent/system_prompt.md"
B04_POLY_TRAJECTORIES = (
    ROOT / "runs/experiments/b04-polynesian-gemini-b03-benchmark/runs/polynesian-gemini/trajectories.jsonl"
)

STORED_HYPOTHESIS_INSTRUCTION_SHA256 = (
    "79b813e15005cacdcfad92a3d7c1633f41ca1417820cd645b78e402199ac3fd0"
)
STORED_HYPOTHESIS_TOOL_SCHEMA_SHA256 = (
    "2593562fcad3b6547af064a24934ae015063f83c32fb5bacf9adc969426e8834"
)
FULL_PAYLOAD_INSTRUCTION_SHA256 = (
    "0911d93640cd77ce774b371c8d4795ace240dfeb7d537515ec68670fb2f8ad83"
)
FULL_PAYLOAD_TOOL_SCHEMA_SHA256 = (
    "7029413673a1791626306b0fae7c282d7b4d1962ff0dbcc51a51850c5e28a4d6"
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_extracted_prompt_files_and_legacy_cleanup() -> None:
    for path in (AGENT_SYSTEM_PROMPT, AGENT_STORED_PROMPT, CRITIC_SYSTEM_PROMPT):
        assert path.is_file(), f"Missing extracted prompt file: {path}"
        assert path.read_text(encoding="utf-8").strip(), f"Empty prompt file: {path}"

    stored_text = AGENT_STORED_PROMPT.read_text(encoding="utf-8")
    assert stored_text.startswith(
        "## Incremental Hypothesis Patching & Multi-Daughter Survey (stored-hypothesis)\n"
    )
    assert "stored-hypothesis-v2" not in stored_text

    assert not LEGACY_SYSTEM_PROMPT.exists()
    assert not hasattr(instructions_mod, "_STORED_HYPOTHESIS_V2_ADDENDUM")
    assert critic_system_instructions() == CRITIC_SYSTEM_PROMPT.read_text(
        encoding="utf-8"
    ).removesuffix("\n")


def test_pyproject_packages_py_typed_and_all_prompt_markdown_files() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = pyproject["tool"]["setuptools"]["package-data"]
    assert package_data["cognate_reconstruction"] == [
        "py.typed",
        "**/prompts/*.md",
        "ui/static/**/*",
        "mcp_app_static/**/*",
    ]

    dist = Distribution(
        {
            "name": pyproject["project"]["name"],
            "packages": ["cognate_reconstruction"],
            "package_data": package_data,
        }
    )
    cmd = build_py(dist)
    cmd.ensure_finalized()
    packaged_files = {
        filename
        for pkg, _, _, filenames in cmd.data_files
        if pkg == "cognate_reconstruction"
        for filename in filenames
    }
    required_core_files = {
        "py.typed",
        "agent/prompts/family_workspace_prompt.md",
        "agent/prompts/system_prompt.md",
        "agent/prompts/stored_hypothesis.md",
        "evaluation/prompts/critic_system.md",
    }
    assert required_core_files <= packaged_files
    extra_packaged = packaged_files - required_core_files
    assert all(
        path.startswith(("ui/static/", "mcp_app_static/"))
        for path in extra_packaged
    ), f"Unexpected packaged files: {sorted(extra_packaged)}"


def test_protocol_consolidation_digests_settings_and_v2_alias_equivalence() -> None:
    assert INVENTORY_PROTOCOLS == ("stored-hypothesis", "full-payload")
    assert normalize_inventory_protocol("stored-hypothesis") == "stored-hypothesis"
    assert normalize_inventory_protocol("stored-hypothesis-v2") == "stored-hypothesis"
    assert normalize_inventory_protocol("full-payload") == "full-payload"
    with pytest.raises(ValueError, match="unknown inventory protocol"):
        normalize_inventory_protocol("stored-hypothesis-v3")

    instr_default = load_agent_instructions()
    instr_sh = load_agent_instructions(inventory_protocol="stored-hypothesis")
    instr_v2 = load_agent_instructions(inventory_protocol="stored-hypothesis-v2")
    instr_full = load_agent_instructions(inventory_protocol="full-payload")
    assert instr_default == instr_sh == instr_v2
    assert _sha256_text(instr_sh) == STORED_HYPOTHESIS_INSTRUCTION_SHA256
    assert _sha256_text(instr_full) == FULL_PAYLOAD_INSTRUCTION_SHA256
    assert instr_full == AGENT_SYSTEM_PROMPT.read_text(encoding="utf-8")

    defs_sh = [
        d.model_dump(mode="json")
        for d in default_tool_registry(inventory_protocol="stored-hypothesis").definitions()
    ]
    defs_v2 = [
        d.model_dump(mode="json")
        for d in default_tool_registry(inventory_protocol="stored-hypothesis-v2").definitions()
    ]
    defs_full = [
        d.model_dump(mode="json")
        for d in default_tool_registry(inventory_protocol="full-payload").definitions()
    ]
    assert defs_sh == defs_v2
    assert len(defs_sh) == len(defs_full) == 13
    assert cli._hash_json(defs_sh) == STORED_HYPOTHESIS_TOOL_SCHEMA_SHA256
    assert cli._hash_json(defs_full) == FULL_PAYLOAD_TOOL_SCHEMA_SHA256

    digests_sh = cli._behavioural_input_digests(
        SimpleNamespace(inventory_protocol="stored-hypothesis", agent_instructions=None, anchors=None)
    )
    digests_v2 = cli._behavioural_input_digests(
        SimpleNamespace(inventory_protocol="stored-hypothesis-v2", agent_instructions=None, anchors=None)
    )
    assert digests_sh == digests_v2

    parser = cli._parser()
    base_argv = [
        "infer",
        "--input",
        "unused.json",
        "--model",
        "qwen/qwen3.5-35b-a3b",
        "--reasoning-history",
        "drop",
        "--no-preflight",
    ]
    _, sha_default, settings_default, _ = cli._provider_and_configuration(
        parser.parse_args(base_argv)
    )
    _, sha_sh, settings_sh, _ = cli._provider_and_configuration(
        parser.parse_args([*base_argv, "--inventory-protocol", "stored-hypothesis"])
    )
    _, sha_v2, settings_v2, _ = cli._provider_and_configuration(
        parser.parse_args([*base_argv, "--inventory-protocol", "stored-hypothesis-v2"])
    )
    assert sha_default == sha_sh == sha_v2
    assert settings_default == settings_sh == settings_v2
    assert settings_v2["inventory_protocol"] == "stored-hypothesis"


def test_historical_v2_trajectories_and_canonical_unsubclassed_schemas() -> None:
    # 1. Canonical un-subclassed models & backwards-compatible aliases:
    assert SummarizeCorrespondencesV2Args is SummarizeCorrespondencesArgs
    assert SummarizeCorrespondencesArgs.__name__ == "SummarizeCorrespondencesArgs"
    default_survey = SummarizeCorrespondencesArgs()
    assert default_survey.limit == 25
    assert default_survey.min_attested_children == 1
    assert default_survey.exclude_singleton_boundaries is True
    assert SummarizeCorrespondencesArgs(limit=50).limit == 50
    with pytest.raises(ValidationError):
        SummarizeCorrespondencesArgs(limit=51)

    assert stored_hypothesis_mod.StoredAssemblyV2Args is stored_hypothesis_mod.StoredAssemblyArgs
    assert stored_hypothesis_mod.StoredAssemblyArgs.__name__ == "StoredAssemblyArgs"
    assert "base_hypothesis_id" in stored_hypothesis_mod.StoredAssemblyArgs.model_fields
    assert "allow_high_drop_residue" in stored_hypothesis_mod.StoredAssemblyArgs.model_fields
    assert stored_hypothesis_mod.test_stored_assembly_v2 is stored_hypothesis_mod.test_stored_assembly
    assert stored_hypothesis_mod.describe_inventory_input_v2 is stored_hypothesis_mod.describe_inventory_input
    assert stored_hypothesis_mod.commit_stored_hypothesis_v2 is stored_hypothesis_mod.commit_stored_hypothesis

    # 2. Historical trajectories stamped with stored-hypothesis-v2 remain deserializable:
    now = datetime.now(UTC)
    synthetic_v2_traj = AgentTrajectory(
        trajectory_id="traj-legacy-v2",
        schema_version="5.0",
        run_id="legacy-v2-run",
        configuration_sha256="a" * 64,
        node_id="proto_x",
        provider_adapter="gemini",
        model_id="gemini/gemini-3.8-flash",
        instruction_sha256="c22613ddb5abd7e5f9a0563488e1d47444d9865e86af2cb70f838c0fca07eaea",
        tool_schema_sha256="068ddc84bebee95265fbcb0c20fabfc45a183fbbf5242e3433ba71decb3f4dbb",
        payload_schema_sha256="b" * 64,
        trajectory_schema_sha256="c" * 64,
        initial_payload=NodePromptPayload(
            node_id="proto_x",
            active_children=(
                NodeLexiconSummary(node_id="a", name="A", form_count=1, concept_count=1),
                NodeLexiconSummary(node_id="b", name="B", form_count=1, concept_count=1),
            ),
        ),
        tool_definitions=(),
        messages=(
            LLMMessage(
                role=MessageRole.SYSTEM,
                content="## Incremental Hypothesis Patching & Multi-Daughter Survey (stored-hypothesis-v2)",
            ),
        ),
        provider_responses=(),
        metrics=AgentNodeMetrics(
            started_at=now,
            finished_at=now,
            duration_seconds=1.0,
            turn_count=0,
            provider_attempts=0,
            retry_count=0,
            tool_call_count=0,
            inspection_tool_calls=0,
            sound_law_tests=0,
            cascade_tests=0,
            committed_rule_count=0,
            committed_anomaly_count=0,
            committed_without_inspection=False,
            identity_without_testing=False,
        ),
        completed=False,
        failure="planned stop",
    )
    reloaded = AgentTrajectory.model_validate_json(synthetic_v2_traj.model_dump_json())
    assert reloaded.trajectory_id == "traj-legacy-v2"
    assert "stored-hypothesis-v2" in (reloaded.messages[0].content or "")

    if B04_POLY_TRAJECTORIES.exists():
        first_line = B04_POLY_TRAJECTORIES.read_text(encoding="utf-8").splitlines()[0]
        assert "stored-hypothesis-v2" in first_line
        banked_traj = AgentTrajectory.model_validate_json(
            first_line,
            context={"legacy_tolerant": True},
        )
        assert banked_traj.node_id == "tongic"


def test_source_manifest_and_protocol_revision_probe_include_prompts_and_high_drop() -> None:
    from tools import protocol_revision_probe
    from tools.real_family_benchmark_probe import source_manifest

    manifest = source_manifest()
    files = set(manifest["files"])
    for rel in (
        "cognate_reconstruction/agent/prompts/system_prompt.md",
        "cognate_reconstruction/agent/prompts/stored_hypothesis.md",
        "cognate_reconstruction/evaluation/prompts/critic_system.md",
    ):
        assert rel in files, f"{rel} missing from source_manifest()['files']"

    measured = protocol_revision_probe.measure_saved_payloads()
    assert measured["instructions"]["sha256"] == STORED_HYPOTHESIS_INSTRUCTION_SHA256
    assert measured["saved_call_costs"]["expanded_commitments"] > 0
