"""Focused unit tests for Step 1 of B07 live benchmark driver preparation.

Verifies:
1. `resolve_benchmark_profile` auto-detection and defaults for `B07` Burmish and Polynesian.
2. `stage1_argv` and `stage2_resume_argv` `--report-extension` flags, Option A `BeamPolicy`
   (`--tied-confidence-threshold 0.5`, zero P3 beam flags), and zero-change on `B02`/`B04`/`B06`.
3. `$0` `freeze` + `--dry-run` `run_stage1` + `--dry-run` `run_stage2_resume` (`require_gate=False`)
   for both `B07` `burmish` and `B07` `polynesian`, asserting `within_10_usd_hard_ceiling is True`,
   manifest integrity, and `first_node_prompt` / `question` coverage.
4. `cli._provider_and_configuration` `configuration_sha256` invariance across Stage 1 and Stage 2
   `--resume`, plus end-to-end `$0` offline Stage 1 -> gate -> Stage 2 `--resume` -> `evaluate`
   verifying `runtime_metadata["report_extensions"]` and `runtime_metadata["beam_policy"]`.
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent.providers.litellm_provider import LiteLLMProvider
from cognate_reconstruction.schemas.historical import (
    GoldEvidenceKind,
    HistoricalFormBinding,
    HistoricalFormRole,
    TargetValidity,
)
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import (
    ConceptMetadata,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.traversal import CheckpointStore
from cognate_reconstruction.traversal.checkpoint import FamilyCheckpoint
from tools import real_family_benchmark_probe as probe


def _extract_flag_values(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, tok in enumerate(argv) if tok == flag and i + 1 < len(argv)]


def test_b07_resolve_benchmark_profile_defaults_and_validation(tmp_path: Path) -> None:
    assert "B07" in probe.SUPPORTED_STAGES
    assert probe.B07_DEFAULT_REPORT_EXTENSIONS == (
        "assembly_provenance",
        "context_association",
    )

    burm_dir = tmp_path / "b07-burmish-gemini-benchmark"
    burm = probe.resolve_benchmark_profile(burm_dir)
    assert burm.stage == "B07"
    assert burm.family == "burmish"
    assert burm.protocol == "stored-hypothesis"
    assert burm.max_output_tokens == 49_152
    assert burm.report_extensions == ("assembly_provenance", "context_association")
    assert burm.gate_node_id == "maruic"
    assert burm.run_id == "b07-burmish-gemini"
    assert burm.manifest_filename == "manifest.b07-burmish.json"
    assert burm.stage1_caps == probe.B04_BURMISH_STAGE1_CAPS
    assert burm.stage2_caps == probe.B04_BURMISH_STAGE2_CUMULATIVE_CAPS

    poly_dir = tmp_path / "b07-polynesian-gemini-benchmark"
    poly = probe.resolve_benchmark_profile(poly_dir)
    assert poly.stage == "B07"
    assert poly.family == "polynesian"
    assert poly.protocol == "stored-hypothesis"
    assert poly.max_output_tokens == 49_152
    assert poly.report_extensions == ("assembly_provenance", "context_association")
    assert poly.gate_node_id == "tongic"
    assert poly.run_id == "b07-polynesian-gemini"
    assert poly.manifest_filename == "manifest.b07-polynesian.json"
    assert poly.stage1_caps == probe.B06_POLYNESIAN_STAGE1_CAPS
    assert poly.stage2_caps == probe.B06_POLYNESIAN_STAGE2_CUMULATIVE_CAPS

    # Normalization + validation of explicit report_extensions
    custom = probe.resolve_benchmark_profile(
        burm_dir,
        report_extensions=["context_association", "assembly_provenance", "context_association"],
    )
    assert custom.report_extensions == ("assembly_provenance", "context_association")

    single = probe.resolve_benchmark_profile(burm_dir, report_extensions=["assembly_provenance"])
    assert single.report_extensions == ("assembly_provenance",)

    cleared = probe.resolve_benchmark_profile(burm_dir, report_extensions=())
    assert cleared.report_extensions == ()

    with pytest.raises(ValueError, match="Unsupported report extension"):
        probe.resolve_benchmark_profile(burm_dir, report_extensions=["nonexistent_ext"])

    with pytest.raises(ValueError, match="not a bare string"):
        probe.resolve_benchmark_profile(burm_dir, report_extensions="assembly_provenance")

    # Earlier stages stay extension-free by default
    for stage_name, dir_name in (
        ("B02", "b02-burmish-gemini-benchmark"),
        ("B04", "b04-burmish-gemini-benchmark"),
        ("B06", "b06-polynesian-gemini-benchmark"),
    ):
        old_prof = probe.resolve_benchmark_profile(tmp_path / dir_name)
        assert old_prof.stage == stage_name
        assert old_prof.report_extensions == ()


@pytest.mark.parametrize(
    ("dir_name", "expected_family"),
    [
        ("b07-burmish-gemini-benchmark", "burmish"),
        ("b07-polynesian-gemini-benchmark", "polynesian"),
    ],
)
def test_b07_stage_argv_flags_and_legacy_invariance(
    tmp_path: Path, dir_name: str, expected_family: str
) -> None:
    exp_dir = tmp_path / dir_name
    s1 = probe.stage1_argv(exp_dir)
    s2 = probe.stage2_resume_argv(exp_dir)

    for argv in (s1, s2):
        assert _extract_flag_values(argv, "--report-extension") == [
            "assembly_provenance",
            "context_association",
        ]
        assert _extract_flag_values(argv, "--tied-confidence-threshold") == ["0.5"]
        assert _extract_flag_values(argv, "--inventory-protocol") == ["stored-hypothesis"]
        # Option A: NO P3 beam flags in live CLI argv
        assert "--normalize-column-outcomes" not in argv
        assert "--soft-unequal-alternatives" not in argv
        assert "--expand-single-unit-residue-ties" not in argv

    # Verify Stage 1 and Stage 2 report extension slice matches byte-for-byte
    s1_pairs = [
        (tok, s1[i + 1])
        for i, tok in enumerate(s1)
        if tok == "--report-extension"
    ]
    s2_pairs = [
        (tok, s2[i + 1])
        for i, tok in enumerate(s2)
        if tok == "--report-extension"
    ]
    assert s1_pairs == s2_pairs == [
        ("--report-extension", "assembly_provenance"),
        ("--report-extension", "context_association"),
    ]

    # B04 and B06 emit zero --report-extension flags
    for legacy_dir_name in (
        f"b04-{expected_family}-gemini-benchmark",
        f"b06-{expected_family}-gemini-benchmark",
    ):
        legacy_dir = tmp_path / legacy_dir_name
        assert "--report-extension" not in probe.stage1_argv(legacy_dir)
        assert "--report-extension" not in probe.stage2_resume_argv(legacy_dir)


@pytest.mark.parametrize(
    ("family", "dir_name", "expected_gate_node", "expected_s1_cap", "expected_s2_cap"),
    [
        ("burmish", "b07-burmish-gemini-benchmark", "maruic", 2.50, 6.50),
        ("polynesian", "b07-polynesian-gemini-benchmark", "tongic", 2.50, 8.50),
    ],
)
def test_b07_freeze_and_dry_run_stage1_stage2_and_config_sha(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    dir_name: str,
    expected_gate_node: str,
    expected_s1_cap: float,
    expected_s2_cap: float,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "offline-b07-test-key")
    exp_dir = tmp_path / dir_name
    freeze_info = probe.freeze(
        exp_dir,
        include_banked_critic_baselines=False,
    )

    assert freeze_info["budget_ceiling"]["within_10_usd_hard_ceiling"] is True
    assert freeze_info["budget_ceiling"]["stage1_cost_cap_usd"] == expected_s1_cap
    assert freeze_info["budget_ceiling"]["stage2_cumulative_cost_cap_usd"] == expected_s2_cap

    manifest_path = exp_dir / f"manifest.b07-{family}.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["stage"] == "B07"
    assert manifest["family"] == family
    assert manifest["native_profile"] == "stored-hypothesis"
    assert manifest["runtime_upgrades"]["report_extensions"] == [
        "assembly_provenance",
        "context_association",
    ]
    assert "report_extensions=['assembly_provenance', 'context_association']" in manifest["question"]

    arm_name = f"{family}-gemini"
    arm = manifest["arm"][arm_name]
    assert arm["max_output_tokens"] == 49_152
    assert arm["tied_confidence_threshold"] == 0.5
    assert arm["report_extensions"] == ["assembly_provenance", "context_association"]

    provider_cfg = json.loads((exp_dir / "inputs" / "provider-config.json").read_text(encoding="utf-8"))
    assert provider_cfg == {"max_tokens": 49_152}

    # Dry-run Stage 1 (no manifest flags passed; auto-detected from manifest)
    s1_dry = probe.run_stage1(exp_dir, dry_run=True)
    assert s1_dry["dry_run"] is True
    assert s1_dry["launched"] is False
    assert _extract_flag_values(s1_dry["argv"], "--stop-after-node") == [expected_gate_node]
    assert _extract_flag_values(s1_dry["argv"], "--report-extension") == [
        "assembly_provenance",
        "context_association",
    ]
    assert "--normalize-column-outcomes" not in s1_dry["argv"]
    assert "--soft-unequal-alternatives" not in s1_dry["argv"]
    assert "--expand-single-unit-residue-ties" not in s1_dry["argv"]

    # Create valid minimal checkpoint + run_summary so dry-run Stage 2 proceeds
    run_dir = Path(s1_dry["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    CheckpointStore(run_dir / "checkpoint.json").save(
        FamilyCheckpoint(
            run_id=arm["run_id"],
            input_sha256="dummy-input-sha",
            configuration_sha256="dummy-cfg-sha",
            normalized_tree_sha256="dummy-tree-sha",
        )
    )
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "run_id": arm["run_id"],
                "configuration_sha256": "dummy-cfg-sha",
                "usage": {
                    "usage_accounting_version": "abrupt-loss-v1",
                    "reported_cost_usd": 0.5,
                    "responses_without_cost": 0,
                    "effort_counts_known": True,
                    "history_complete": True,
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "trajectories.jsonl").write_text("", encoding="utf-8")

    s2_dry = probe.run_stage2_resume(exp_dir, dry_run=True, require_gate=False)
    assert s2_dry["dry_run"] is True
    assert s2_dry["launched"] is False
    assert "--resume" in s2_dry["argv"]
    assert _extract_flag_values(s2_dry["argv"], "--report-extension") == [
        "assembly_provenance",
        "context_association",
    ]
    assert "--normalize-column-outcomes" not in s2_dry["argv"]
    assert "--soft-unequal-alternatives" not in s2_dry["argv"]
    assert "--expand-single-unit-residue-ties" not in s2_dry["argv"]

    # Verify cli._provider_and_configuration produces identical configuration_sha256
    # between Stage 1 and Stage 2 --resume (matching cli.py's resume cap-override logic).
    parser = cli._parser()
    s1_args = parser.parse_args([*s1_dry["argv"][3:], "--no-preflight"])
    s2_args = parser.parse_args([*s2_dry["argv"][3:], "--no-preflight"])
    s2_resume_config_args = copy.copy(s2_args)
    s2_resume_config_args.max_run_seconds = s1_args.max_run_seconds
    s2_resume_config_args.max_total_cost_usd = s1_args.max_total_cost_usd

    _, s1_sha, s1_public, s1_components = cli._provider_and_configuration(s1_args)
    _, s2_sha, s2_public, s2_components = cli._provider_and_configuration(s2_resume_config_args)
    assert s1_sha == s2_sha
    assert s1_public == s2_public
    assert s1_components == s2_components
    assert s1_public["report_extensions"] == ["assembly_provenance", "context_association"]
    assert s1_public["tied_confidence_threshold"] == 0.5
    assert "normalize_column_outcomes" not in s1_public
    assert "soft_unequal_alternatives" not in s1_public
    assert "expand_single_unit_residue_ties" not in s1_public


def test_b07_cli_report_extension_override_and_offline_resume_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "offline-b07-mini-key")

    payload = WorkbenchPayload(
        newick=(
            "(('walworthpolynesian:Tongan','walworthpolynesian:Niuean')tongic,"
            "('walworthpolynesian:Samoan','walworthpolynesian:Maori')nuclear_polynesian)"
            "proto_polynesian;"
        ),
        concepts=(ConceptMetadata(concept_id="c01", gloss="WATER"),),
        lexicons=tuple(
            LanguageLexicon(
                variety_id=vid,
                name=vid.split(":")[1],
                forms=(
                    LexicalForm(
                        form_id=f"{vid}:c01",
                        variety_id=vid,
                        concept_id="c01",
                        segments=("w", "a", "i"),
                        cognate_set_id="cog1",
                    ),
                ),
            )
            for vid in (
                "walworthpolynesian:Tongan",
                "walworthpolynesian:Niuean",
                "walworthpolynesian:Samoan",
                "walworthpolynesian:Maori",
            )
        ),
        historical_form_bindings=(
            HistoricalFormBinding(
                source_variety_id="walworthpolynesian:Polynesian",
                node_id="proto_polynesian",
                role=HistoricalFormRole.TARGET,
                gold_evidence_kind=GoldEvidenceKind.RECONSTRUCTED,
                target_validity=TargetValidity.VALIDATED,
                forms=(
                    LexicalForm(
                        form_id="proto_polynesian:c01",
                        variety_id="proto_polynesian",
                        concept_id="c01",
                        segments=("w", "a", "i"),
                    ),
                ),
            ),
        ),
    )
    def_path = tmp_path / "mini_polynesian.payload.json"
    def_path.write_text(payload.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # Test CLI freeze with single --report-extension override via probe.main
    exp_override = tmp_path / "b07-override-test"
    probe.main(
        [
            "freeze",
            "--experiment-dir",
            str(exp_override),
            "--definition",
            str(def_path),
            "--stage",
            "B07",
            "--family",
            "polynesian",
            "--report-extension",
            "assembly_provenance",
        ]
    )
    override_manifest = json.loads(
        (exp_override / "manifest.b07-polynesian.json").read_text(encoding="utf-8")
    )
    assert override_manifest["runtime_upgrades"]["report_extensions"] == ["assembly_provenance"]
    assert override_manifest["arm"]["polynesian-gemini"]["report_extensions"] == [
        "assembly_provenance"
    ]
    assert (
        probe.resolve_benchmark_profile(exp_override).report_extensions
        == ("assembly_provenance",)
    )

    # Full offline B07 Stage 1 -> gate -> Stage 2 --resume -> evaluate via CLI
    exp_dir = tmp_path / "b07-polynesian-rehearsal"
    probe.main(
        [
            "freeze",
            "--experiment-dir",
            str(exp_dir),
            "--definition",
            str(def_path),
            "--family",
            "polynesian",
        ]
    )

    def _scripted_completion(*, model, messages, tools, tool_choice, **options):
        assert options.get("max_tokens") == 49_152
        node = re.search(r'"node_id":\s*"([^"]+)"', messages[1]["content"]).group(1)
        tool_msgs = [json.loads(m["content"]) for m in messages if m.get("role") == "tool"]
        if len(tool_msgs) == 0:
            call_name = "summarize_correspondences"
            call_args = {
                "reading": "local",
                "min_support": 1,
                "min_attested_children": 2,
                "limit": 50,
            }
        elif len(tool_msgs) == 1:
            sets = tool_msgs[0]["result"]["sets"]
            call_name = "test_proto_assembly"
            call_args = {
                "choices": [
                    {
                        "set_id": s["set_id"],
                        "proto_segment": s["segments"][0],
                        "confidence": 1.0,
                        "rationale": "Unanimous retention.",
                    }
                    for s in sets
                ],
                "residue_policy": "drop",
            }
        else:
            call_name = "commit_reconstruction"
            call_args = {
                "node_id": node,
                "hypothesis_id": tool_msgs[1]["result"]["hypothesis_id"],
                "anomalies": [],
                "summary": f"Committed {node}.",
            }
        return {
            "id": f"resp-{node}-{len(tool_msgs)}",
            "model": model,
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call-{node}-{len(tool_msgs)}",
                                "type": "function",
                                "function": {
                                    "name": call_name,
                                    "arguments": json.dumps(call_args),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 10_000,
                "completion_tokens": 500,
                "total_tokens": 10_500,
                "prompt_tokens_details": {"cached_tokens": 8_000},
                "completion_tokens_details": {"reasoning_tokens": 200},
            },
        }

    real_provider = LiteLLMProvider
    monkeypatch.setattr(
        cli,
        "LiteLLMProvider",
        lambda model, **kw: real_provider(model, completion_fn=_scripted_completion, **kw),
    )

    run_dir = probe.default_run_dir(exp_dir)
    cli.main(probe.stage1_argv(exp_dir, run_dir=run_dir, extra_args=("--no-preflight",))[3:])
    probe.main(["gate-stage1", "--experiment-dir", str(exp_dir)])
    gate_doc = json.loads((run_dir / "gate_stage1.json").read_text(encoding="utf-8"))
    assert gate_doc["gate_version"] == "b07-stage1-gate-v1"
    assert gate_doc["usable"] is True

    # Real Stage 2 --resume must succeed with identical configuration_sha256
    cli.main(probe.stage2_resume_argv(exp_dir, run_dir=run_dir, extra_args=("--no-preflight",))[3:])
    probe.main(["evaluate", "--experiment-dir", str(exp_dir)])

    eval_doc = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert eval_doc["evaluation_version"] == "b07-real-family-eval-v1"
    assert eval_doc["stage_gate"]["usable"] is True
    assert eval_doc["runtime_metadata"]["report_extensions"] == [
        "assembly_provenance",
        "context_association",
    ]
    assert eval_doc["runtime_metadata"]["beam_policy"] == {
        "tied_confidence_threshold": 0.5
    }
    assert eval_doc["runtime_metadata"]["tied_confidence_threshold"] == 0.5
