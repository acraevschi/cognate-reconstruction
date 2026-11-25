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
from cognate_reconstruction.traversal.beam import BeamPolicy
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


def test_b08_resolve_benchmark_profile_defaults_and_validation(tmp_path: Path) -> None:
    assert "B08" in probe.SUPPORTED_STAGES
    assert probe.B08_DEFAULT_BEAM_POLICY == BeamPolicy(
        normalize_column_outcomes=True,
        soft_unequal_alternatives=True,
        expand_single_unit_residue_ties=True,
        tied_confidence_threshold=None,
    )

    burm_dir = tmp_path / "b08-burmish-gemini-benchmark"
    burm = probe.resolve_benchmark_profile(burm_dir)
    assert burm.stage == "B08"
    assert burm.family == "burmish"
    assert burm.protocol == "stored-hypothesis"
    assert burm.max_output_tokens == 49_152
    assert burm.report_extensions == ("assembly_provenance", "context_association")
    assert burm.beam_policy == probe.B08_DEFAULT_BEAM_POLICY
    assert burm.gate_node_id == "maruic"
    assert burm.run_id == "b08-burmish-gemini"
    assert burm.manifest_filename == "manifest.b08-burmish.json"
    assert burm.stage1_caps == probe.B04_BURMISH_STAGE1_CAPS
    assert burm.stage2_caps == probe.B04_BURMISH_STAGE2_CUMULATIVE_CAPS

    poly_dir = tmp_path / "b08-polynesian-gemini-benchmark"
    poly = probe.resolve_benchmark_profile(poly_dir)
    assert poly.stage == "B08"
    assert poly.family == "polynesian"
    assert poly.protocol == "stored-hypothesis"
    assert poly.max_output_tokens == 49_152
    assert poly.report_extensions == ("assembly_provenance", "context_association")
    assert poly.beam_policy == probe.B08_DEFAULT_BEAM_POLICY
    assert poly.gate_node_id == "tongic"
    assert poly.run_id == "b08-polynesian-gemini"
    assert poly.manifest_filename == "manifest.b08-polynesian.json"
    assert poly.stage1_caps == probe.B06_POLYNESIAN_STAGE1_CAPS
    assert poly.stage2_caps == probe.B06_POLYNESIAN_STAGE2_CUMULATIVE_CAPS

    custom_policy = BeamPolicy(
        normalize_column_outcomes=True,
        soft_unequal_alternatives=False,
        expand_single_unit_residue_ties=True,
        tied_confidence_threshold=0.5,
    )
    assert probe.resolve_benchmark_profile(burm_dir, beam_policy=custom_policy).beam_policy == custom_policy
    with pytest.raises(ValueError, match="BeamPolicy"):
        probe.resolve_benchmark_profile(burm_dir, beam_policy="invalid")  # type: ignore[arg-type]

    for stage_name, dir_name in (
        ("B02", "b02-burmish-gemini-benchmark"),
        ("B04", "b04-burmish-gemini-benchmark"),
        ("B06", "b06-polynesian-gemini-benchmark"),
        ("B07", "b07-polynesian-gemini-benchmark"),
    ):
        old_prof = probe.resolve_benchmark_profile(tmp_path / dir_name)
        assert old_prof.stage == stage_name
        assert old_prof.beam_policy == probe.DEFAULT_LIVE_BEAM_POLICY


@pytest.mark.parametrize(
    ("dir_name", "expected_family"),
    [
        ("b08-burmish-gemini-benchmark", "burmish"),
        ("b08-polynesian-gemini-benchmark", "polynesian"),
    ],
)
def test_b08_stage_argv_flags_and_legacy_invariance(
    tmp_path: Path, dir_name: str, expected_family: str
) -> None:
    exp_dir = tmp_path / dir_name
    s1 = probe.stage1_argv(exp_dir)
    s2 = probe.stage2_resume_argv(exp_dir)

    p3_flags = (
        "--normalize-column-outcomes",
        "--soft-unequal-alternatives",
        "--expand-single-unit-residue-ties",
    )
    for argv in (s1, s2):
        for flag in p3_flags:
            assert flag in argv
        assert _extract_flag_values(argv, "--report-extension") == [
            "assembly_provenance",
            "context_association",
        ]
        assert "--tied-confidence-threshold" not in argv
        assert _extract_flag_values(argv, "--inventory-protocol") == ["stored-hypothesis"]

    for legacy_dir_name in (
        f"b02-{expected_family}-gemini-benchmark",
        f"b04-{expected_family}-gemini-benchmark",
        f"b06-{expected_family}-gemini-benchmark",
        f"b07-{expected_family}-gemini-benchmark",
    ):
        legacy_dir = tmp_path / legacy_dir_name
        for legacy_argv in (probe.stage1_argv(legacy_dir), probe.stage2_resume_argv(legacy_dir)):
            for flag in p3_flags:
                assert flag not in legacy_argv
            assert _extract_flag_values(legacy_argv, "--tied-confidence-threshold") == ["0.5"]


@pytest.mark.parametrize(
    ("family", "dir_name", "expected_gate_node", "expected_s1_cap", "expected_s2_cap"),
    [
        ("burmish", "b08-burmish-gemini-benchmark", "maruic", 2.50, 6.50),
        ("polynesian", "b08-polynesian-gemini-benchmark", "tongic", 2.50, 8.50),
    ],
)
def test_b08_freeze_and_dry_run_stage1_stage2_and_config_sha(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    dir_name: str,
    expected_gate_node: str,
    expected_s1_cap: float,
    expected_s2_cap: float,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "offline-b08-test-key")
    exp_dir = tmp_path / dir_name
    freeze_info = probe.freeze(
        exp_dir,
        include_banked_critic_baselines=False,
    )

    assert freeze_info["budget_ceiling"]["within_10_usd_hard_ceiling"] is True
    assert freeze_info["budget_ceiling"]["stage1_cost_cap_usd"] == expected_s1_cap
    assert freeze_info["budget_ceiling"]["stage2_cumulative_cost_cap_usd"] == expected_s2_cap

    manifest_path = exp_dir / f"manifest.b08-{family}.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["stage"] == "B08"
    assert manifest["family"] == family
    assert manifest["native_profile"] == "stored-hypothesis"
    assert manifest["runtime_upgrades"]["report_extensions"] == [
        "assembly_provenance",
        "context_association",
    ]
    expected_policy_dict = probe.B08_DEFAULT_BEAM_POLICY.settings_dict()
    assert "tied_confidence_threshold" not in expected_policy_dict
    assert manifest["runtime_upgrades"]["tied_confidence_threshold"] is None
    assert manifest["runtime_upgrades"]["beam_policy"] == expected_policy_dict
    assert probe.resolve_benchmark_profile(exp_dir).beam_policy == probe.B08_DEFAULT_BEAM_POLICY
    assert "tied_confidence_threshold=None" in manifest["question"]
    assert "--tied-confidence-threshold" not in manifest["question"]
    assert "--normalize-column-outcomes" in manifest["question"]
    assert "--soft-unequal-alternatives" in manifest["question"]
    assert "--expand-single-unit-residue-ties" in manifest["question"]

    arm_name = f"{family}-gemini"
    arm = manifest["arm"][arm_name]
    assert arm["max_output_tokens"] == 49_152
    assert arm["tied_confidence_threshold"] is None
    assert arm["report_extensions"] == ["assembly_provenance", "context_association"]
    assert arm["beam_policy"] == expected_policy_dict

    s1_dry = probe.run_stage1(exp_dir, dry_run=True)
    assert s1_dry["dry_run"] is True
    assert _extract_flag_values(s1_dry["argv"], "--stop-after-node") == [expected_gate_node]
    assert "--tied-confidence-threshold" not in s1_dry["argv"]
    assert "--normalize-column-outcomes" in s1_dry["argv"]
    assert "--soft-unequal-alternatives" in s1_dry["argv"]
    assert "--expand-single-unit-residue-ties" in s1_dry["argv"]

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
    assert "--resume" in s2_dry["argv"]
    assert "--tied-confidence-threshold" not in s2_dry["argv"]
    assert "--normalize-column-outcomes" in s2_dry["argv"]
    assert "--soft-unequal-alternatives" in s2_dry["argv"]
    assert "--expand-single-unit-residue-ties" in s2_dry["argv"]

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
    assert "tied_confidence_threshold" not in s1_public
    assert s1_public["normalize_column_outcomes"] is True
    assert s1_public["soft_unequal_alternatives"] is True
    assert s1_public["expand_single_unit_residue_ties"] is True


def test_b08_cli_beam_policy_override_and_multilevel_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "offline-b08-mini-key")

    payload = WorkbenchPayload(
        newick=(
            "(('walworthpolynesian:Tongan','walworthpolynesian:Niuean')tongic,"
            "('walworthpolynesian:Samoan','walworthpolynesian:Maori')nuclear_polynesian)"
            "proto_polynesian;"
        ),
        concepts=(ConceptMetadata(concept_id="c01", gloss="WATER"),),
        lexicons=(
            LanguageLexicon(
                variety_id="walworthpolynesian:Tongan",
                name="Tongan",
                forms=(
                    LexicalForm(
                        form_id="walworthpolynesian:Tongan:c01",
                        variety_id="walworthpolynesian:Tongan",
                        concept_id="c01",
                        segments=("p", "a"),
                        cognate_set_id="cog1",
                    ),
                ),
            ),
            LanguageLexicon(
                variety_id="walworthpolynesian:Niuean",
                name="Niuean",
                forms=(
                    LexicalForm(
                        form_id="walworthpolynesian:Niuean:c01",
                        variety_id="walworthpolynesian:Niuean",
                        concept_id="c01",
                        segments=("t", "a"),
                        cognate_set_id="cog1",
                    ),
                ),
            ),
            LanguageLexicon(
                variety_id="walworthpolynesian:Samoan",
                name="Samoan",
                forms=(
                    LexicalForm(
                        form_id="walworthpolynesian:Samoan:c01",
                        variety_id="walworthpolynesian:Samoan",
                        concept_id="c01",
                        segments=("p", "a"),
                        cognate_set_id="cog1",
                    ),
                ),
            ),
            LanguageLexicon(
                variety_id="walworthpolynesian:Maori",
                name="Maori",
                forms=(
                    LexicalForm(
                        form_id="walworthpolynesian:Maori:c01",
                        variety_id="walworthpolynesian:Maori",
                        concept_id="c01",
                        segments=("p", "a"),
                        cognate_set_id="cog1",
                    ),
                ),
            ),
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
                        segments=("p", "a"),
                    ),
                ),
            ),
        ),
    )
    def_path = tmp_path / "mini_polynesian_p3.payload.json"
    def_path.write_text(payload.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # CLI override: turn off only soft_unequal_alternatives on B08
    exp_partial = tmp_path / "b08-partial-override"
    probe.main(
        [
            "freeze",
            "--experiment-dir",
            str(exp_partial),
            "--definition",
            str(def_path),
            "--stage",
            "B08",
            "--family",
            "polynesian",
            "--no-soft-unequal-alternatives",
        ]
    )
    partial_manifest = json.loads(
        (exp_partial / "manifest.b08-polynesian.json").read_text(encoding="utf-8")
    )
    assert partial_manifest["runtime_upgrades"]["tied_confidence_threshold"] is None
    assert partial_manifest["runtime_upgrades"]["beam_policy"] == {
        "normalize_column_outcomes": True,
        "expand_single_unit_residue_ties": True,
    }
    assert probe.resolve_benchmark_profile(exp_partial).beam_policy == BeamPolicy(
        normalize_column_outcomes=True,
        soft_unequal_alternatives=False,
        expand_single_unit_residue_ties=True,
        tied_confidence_threshold=None,
    )

    # CLI override: turn off all 3 P3 flags on B08 (must NOT revert to B08_DEFAULT_BEAM_POLICY)
    exp_all_off = tmp_path / "b08-all-off-override"
    probe.main(
        [
            "freeze",
            "--experiment-dir",
            str(exp_all_off),
            "--definition",
            str(def_path),
            "--stage",
            "B08",
            "--family",
            "polynesian",
            "--no-normalize-column-outcomes",
            "--no-soft-unequal-alternatives",
            "--no-expand-single-unit-residue-ties",
        ]
    )
    assert probe.resolve_benchmark_profile(exp_all_off).beam_policy == BeamPolicy(
        tied_confidence_threshold=None
    )

    # CLI override: explicit --tied-confidence-threshold 0.5 on B08 round-trips cleanly
    exp_thresh = tmp_path / "b08-thresh-override"
    probe.main(
        [
            "freeze",
            "--experiment-dir",
            str(exp_thresh),
            "--definition",
            str(def_path),
            "--stage",
            "B08",
            "--family",
            "polynesian",
            "--tied-confidence-threshold",
            "0.5",
        ]
    )
    assert probe.resolve_benchmark_profile(exp_thresh).beam_policy == BeamPolicy(
        normalize_column_outcomes=True,
        soft_unequal_alternatives=True,
        expand_single_unit_residue_ties=True,
        tied_confidence_threshold=0.5,
    )
    assert _extract_flag_values(
        probe.stage1_argv(exp_thresh), "--tied-confidence-threshold"
    ) == ["0.5"]

    # Full offline multi-level B08 Stage 1 -> gate -> Stage 2 --resume -> evaluate
    exp_dir = tmp_path / "b08-polynesian-rehearsal"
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
    frozen_manifest = json.loads(
        (exp_dir / "manifest.b08-polynesian.json").read_text(encoding="utf-8")
    )
    assert frozen_manifest["runtime_upgrades"]["tied_confidence_threshold"] is None
    assert probe.resolve_benchmark_profile(exp_dir).beam_policy.tied_confidence_threshold is None

    def _scripted_completion(*, model, messages, tools, tool_choice, **options):
        assert options.get("max_tokens") == 49_152
        prompt_text = messages[1]["content"]
        node = re.search(r'"node_id":\s*"([^"]+)"', prompt_text).group(1)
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
            # At tongic, leave (p, t) uncommitted under retain_from_witness so
            # expand_single_unit_residue_ties=True creates a 2-candidate beam
            # {('p', 'a'), ('t', 'a')} ONLY under P3!
            if node == "tongic":
                commit_sets = [s for s in sets if s["segments"] == ["a", "a"]]
                call_args = {
                    "commitments": [
                        {
                            "set_id": s["set_id"],
                            "reflexes": s["segments"],
                            "support": s["support"],
                            "proto_segment": "a",
                            "confidence": 1.0,
                            "rationale": "Unanimous retention.",
                        }
                        for s in commit_sets
                    ],
                    "residue_policy": "retain_from_witness",
                    "residue_witness_child_id": "walworthpolynesian:Tongan",
                    "detail": "summary",
                }
            else:
                call_args = {
                    "commitments": [
                        {
                            "set_id": s["set_id"],
                            "reflexes": s["segments"],
                            "support": s["support"],
                            "proto_segment": s["segments"][0],
                            "confidence": 1.0 if len(set(s["segments"])) == 1 else 0.85,
                            "rationale": "Scripted B08 test commitment.",
                        }
                        for s in sets
                    ],
                    "residue_policy": "drop",
                    "detail": "summary",
                }
            call_name = "test_proto_assembly"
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
    assert gate_doc["gate_version"] == "b08-stage1-gate-v1"
    assert gate_doc["usable"] is True

    cli.main(probe.stage2_resume_argv(exp_dir, run_dir=run_dir, extra_args=("--no-preflight",))[3:])
    probe.main(["evaluate", "--experiment-dir", str(exp_dir)])

    eval_doc = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert eval_doc["evaluation_version"] == "b08-real-family-eval-v1"
    assert eval_doc["stage_gate"]["usable"] is True
    assert eval_doc["runtime_metadata"]["report_extensions"] == [
        "assembly_provenance",
        "context_association",
    ]
    assert eval_doc["runtime_metadata"]["beam_policy"] == probe.B08_DEFAULT_BEAM_POLICY.settings_dict()
    assert eval_doc["runtime_metadata"]["tied_confidence_threshold"] is None

    replay = eval_doc["counterfactual_tied_beam_replay"]
    regimes = replay["regimes"]
    # P3 replay matches the live B08 run exactly with zero rebound nodes, and
    # confidence=0.85 (0.5 < c < 1.0) at proto_polynesian exercises soft_unequal_alternatives
    # with tied_confidence_threshold=None
    assert regimes["p3_norm_soft_res"]["rebound_nodes"] == {}
    assert regimes["p3_norm_soft_res"]["multi_candidate_concept_counts"]["tongic"] == 1
    assert regimes["p3_norm_soft_res"]["multi_candidate_concept_counts"]["proto_polynesian"] == 1
    for nid in ("tongic", "nuclear_polynesian", "proto_polynesian"):
        assert replay["node_deltas"][nid]["live_beam_matches_p3_replay"] is True

    # single_winner_none and tied_beam_0_5 collapsed tongic back to 1 candidate and
    # leave confidence=0.85 unexpanded at proto_polynesian
    assert regimes["single_winner_none"]["multi_candidate_concept_counts"]["tongic"] == 0
    assert regimes["tied_beam_0_5"]["multi_candidate_concept_counts"]["tongic"] == 0
    assert regimes["tied_beam_0_5"]["multi_candidate_concept_counts"]["proto_polynesian"] == 0
    assert "proto_polynesian" in regimes["single_winner_none"]["rebound_nodes"]
    assert "proto_polynesian" in regimes["tied_beam_0_5"]["rebound_nodes"]
    assert replay["node_deltas"]["tongic"]["live_beam_matches_tied_0_5_replay"] is False
    assert replay["node_deltas"]["proto_polynesian"]["live_beam_matches_tied_0_5_replay"] is False


def test_b09_resolve_benchmark_profile_defaults_and_validation(tmp_path: Path) -> None:
    assert "B09" in probe.SUPPORTED_STAGES
    assert probe.B09_DEFAULT_PHONEME_CLASS_MODE == "model"
    assert probe.B09_DEFAULT_BEAM_POLICY == BeamPolicy(
        normalize_column_outcomes=True,
        soft_unequal_alternatives=True,
        expand_single_unit_residue_ties=True,
        tied_confidence_threshold=None,
        survey_child_beam_top_k=3,
        max_group_deviations=1,
        peripheral_residue_policy="cladistic_tie",
    )

    burm_dir = tmp_path / "b09-burmish-gemini-benchmark"
    burm = probe.resolve_benchmark_profile(burm_dir)
    assert burm.stage == "B09"
    assert burm.family == "burmish"
    assert burm.protocol == "stored-hypothesis"
    assert burm.max_output_tokens == 49_152
    assert burm.report_extensions == ("assembly_provenance", "context_association")
    assert burm.beam_policy == probe.B09_DEFAULT_BEAM_POLICY
    assert burm.beam_policy.peripheral_residue_policy == "cladistic_tie"
    assert burm.beam_policy.survey_child_beam_top_k == 3
    assert burm.beam_policy.max_group_deviations == 1
    assert burm.phoneme_class_mode == "model"
    assert burm.gate_node_id == "maruic"
    assert burm.run_id == "b09-burmish-gemini"
    assert burm.manifest_filename == "manifest.b09-burmish.json"
    assert burm.stage1_caps == probe.B09_BURMISH_STAGE1_CAPS
    assert burm.stage2_caps == probe.B09_BURMISH_STAGE2_CUMULATIVE_CAPS
    assert burm.stage1_caps["max_total_cost_usd"] == 1.75
    assert burm.stage2_caps["max_total_cost_usd"] == 4.50
    assert burm.expected_stage1_cached_range == (0.60, 1.50)
    assert burm.expected_stage2_cached_range == (2.00, 4.00)

    poly_dir = tmp_path / "b09-polynesian-gemini-benchmark"
    poly = probe.resolve_benchmark_profile(poly_dir)
    assert poly.stage == "B09"
    assert poly.family == "polynesian"
    assert poly.protocol == "stored-hypothesis"
    assert poly.max_output_tokens == 49_152
    assert poly.report_extensions == ("assembly_provenance", "context_association")
    assert poly.beam_policy == probe.B09_DEFAULT_BEAM_POLICY
    assert poly.beam_policy.peripheral_residue_policy == "cladistic_tie"
    assert poly.beam_policy.survey_child_beam_top_k == 3
    assert poly.beam_policy.max_group_deviations == 1
    assert poly.phoneme_class_mode == "model"
    assert poly.gate_node_id == "tongic"
    assert poly.run_id == "b09-polynesian-gemini"
    assert poly.manifest_filename == "manifest.b09-polynesian.json"
    assert poly.stage1_caps == probe.B09_POLYNESIAN_STAGE1_CAPS
    assert poly.stage2_caps == probe.B09_POLYNESIAN_STAGE2_CUMULATIVE_CAPS
    assert poly.stage1_caps["max_total_cost_usd"] == 1.75
    assert poly.stage2_caps["max_total_cost_usd"] == 6.50
    assert poly.expected_stage1_cached_range == (0.35, 0.90)
    assert poly.expected_stage2_cached_range == (3.50, 5.50)

    # B02-B08 invariance: phoneme_class_mode="off", witness_default, unchanged caps
    for stage_name, dir_name, expected_policy in (
        ("B02", "b02-burmish-gemini-benchmark", probe.DEFAULT_LIVE_BEAM_POLICY),
        ("B04", "b04-burmish-gemini-benchmark", probe.DEFAULT_LIVE_BEAM_POLICY),
        ("B06", "b06-polynesian-gemini-benchmark", probe.DEFAULT_LIVE_BEAM_POLICY),
        ("B07", "b07-polynesian-gemini-benchmark", probe.DEFAULT_LIVE_BEAM_POLICY),
        ("B08", "b08-burmish-gemini-benchmark", probe.B08_DEFAULT_BEAM_POLICY),
        ("B08", "b08-polynesian-gemini-benchmark", probe.B08_DEFAULT_BEAM_POLICY),
    ):
        old_prof = probe.resolve_benchmark_profile(tmp_path / dir_name)
        assert old_prof.stage == stage_name
        assert old_prof.beam_policy == expected_policy
        assert old_prof.beam_policy.peripheral_residue_policy == "witness_default"
        assert old_prof.phoneme_class_mode == "off"


@pytest.mark.parametrize(
    ("family", "dir_name", "expected_gate_node", "expected_s1_cap", "expected_s2_cap"),
    [
        ("burmish", "b09-burmish-gemini-benchmark", "maruic", 1.75, 4.50),
        ("polynesian", "b09-polynesian-gemini-benchmark", "tongic", 1.75, 6.50),
    ],
)
def test_b09_stage_argv_freeze_and_config_sha(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    dir_name: str,
    expected_gate_node: str,
    expected_s1_cap: float,
    expected_s2_cap: float,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "offline-b09-test-key")
    exp_dir = tmp_path / dir_name

    for argv in (probe.stage1_argv(exp_dir), probe.stage2_resume_argv(exp_dir)):
        assert "--normalize-column-outcomes" in argv
        assert "--soft-unequal-alternatives" in argv
        assert "--expand-single-unit-residue-ties" in argv
        assert "--tied-confidence-threshold" not in argv
        assert _extract_flag_values(argv, "--peripheral-residue-policy") == ["cladistic_tie"]
        assert _extract_flag_values(argv, "--phoneme-class-mode") == ["model"]
        assert _extract_flag_values(argv, "--survey-child-beam-top-k") == ["3"]
        assert _extract_flag_values(argv, "--max-group-deviations") == ["1"]

    freeze_info = probe.freeze(exp_dir, include_banked_critic_baselines=False)
    assert freeze_info["budget_ceiling"]["within_10_usd_hard_ceiling"] is True
    assert freeze_info["budget_ceiling"]["stage1_cost_cap_usd"] == expected_s1_cap
    assert freeze_info["budget_ceiling"]["stage2_cumulative_cost_cap_usd"] == expected_s2_cap

    manifest_path = exp_dir / f"manifest.b09-{family}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["stage"] == "B09"
    assert manifest["runtime_upgrades"]["phoneme_class_mode"] == "model"
    assert manifest["runtime_upgrades"]["beam_policy"] == probe.B09_DEFAULT_BEAM_POLICY.settings_dict()
    arm_name = f"{family}-gemini"
    assert manifest["arm"][arm_name]["phoneme_class_mode"] == "model"
    assert manifest["arm"][arm_name]["beam_policy"] == probe.B09_DEFAULT_BEAM_POLICY.settings_dict()

    s1_dry = probe.run_stage1(exp_dir, dry_run=True)
    assert s1_dry["dry_run"] is True
    assert _extract_flag_values(s1_dry["argv"], "--stop-after-node") == [expected_gate_node]
    assert _extract_flag_values(s1_dry["argv"], "--max-total-cost-usd") == [f"{expected_s1_cap:.2f}"]

    run_dir = Path(s1_dry["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    CheckpointStore(run_dir / "checkpoint.json").save(
        FamilyCheckpoint(
            run_id=manifest["arm"][arm_name]["run_id"],
            input_sha256="dummy-input-sha",
            configuration_sha256="dummy-cfg-sha",
            normalized_tree_sha256="dummy-tree-sha",
        )
    )
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "run_id": manifest["arm"][arm_name]["run_id"],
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
    assert "--resume" in s2_dry["argv"]
    assert _extract_flag_values(s2_dry["argv"], "--max-total-cost-usd") == [f"{expected_s2_cap:.2f}"]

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
    assert s1_public["phoneme_class_mode"] == "model"
    assert s1_public["peripheral_residue_policy"] == "cladistic_tie"
    assert s1_public["survey_child_beam_top_k"] == 3
    assert s1_public["max_group_deviations"] == 1


def test_b09_freeze_override_roundtrip_and_offline_rehearsal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "offline-b09-mini-key")

    payload = WorkbenchPayload(
        newick=(
            "(('walworthpolynesian:Tongan','walworthpolynesian:Niuean')tongic,"
            "('walworthpolynesian:Samoan','walworthpolynesian:Maori')nuclear_polynesian)"
            "proto_polynesian;"
        ),
        concepts=(ConceptMetadata(concept_id="c01", gloss="WATER"),),
        lexicons=(
            LanguageLexicon(
                variety_id="walworthpolynesian:Tongan",
                name="Tongan",
                forms=(
                    LexicalForm(
                        form_id="walworthpolynesian:Tongan:c01",
                        variety_id="walworthpolynesian:Tongan",
                        concept_id="c01",
                        segments=("p", "a"),
                        cognate_set_id="cog1",
                    ),
                ),
            ),
            LanguageLexicon(
                variety_id="walworthpolynesian:Niuean",
                name="Niuean",
                forms=(
                    LexicalForm(
                        form_id="walworthpolynesian:Niuean:c01",
                        variety_id="walworthpolynesian:Niuean",
                        concept_id="c01",
                        segments=("t", "a"),
                        cognate_set_id="cog1",
                    ),
                ),
            ),
            LanguageLexicon(
                variety_id="walworthpolynesian:Samoan",
                name="Samoan",
                forms=(
                    LexicalForm(
                        form_id="walworthpolynesian:Samoan:c01",
                        variety_id="walworthpolynesian:Samoan",
                        concept_id="c01",
                        segments=("p", "a"),
                        cognate_set_id="cog1",
                    ),
                ),
            ),
            LanguageLexicon(
                variety_id="walworthpolynesian:Maori",
                name="Maori",
                forms=(
                    LexicalForm(
                        form_id="walworthpolynesian:Maori:c01",
                        variety_id="walworthpolynesian:Maori",
                        concept_id="c01",
                        segments=("p", "a"),
                        cognate_set_id="cog1",
                    ),
                ),
            ),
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
                        segments=("p", "a"),
                    ),
                ),
            ),
        ),
    )
    def_path = tmp_path / "mini_polynesian_b09.payload.json"
    def_path.write_text(payload.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # Explicit --phoneme-class-mode off and --peripheral-residue-policy witness_default on B09
    # must survive reload from frozen manifest without reverting to "model" or "cladistic_tie".
    exp_override = tmp_path / "b09-override-roundtrip"
    probe.main(
        [
            "freeze",
            "--experiment-dir",
            str(exp_override),
            "--definition",
            str(def_path),
            "--stage",
            "B09",
            "--family",
            "polynesian",
            "--phoneme-class-mode",
            "off",
            "--peripheral-residue-policy",
            "witness_default",
        ]
    )
    override_manifest = json.loads(
        (exp_override / "manifest.b09-polynesian.json").read_text(encoding="utf-8")
    )
    assert override_manifest["runtime_upgrades"]["phoneme_class_mode"] == "off"
    assert override_manifest["arm"]["polynesian-gemini"]["phoneme_class_mode"] == "off"
    assert "peripheral_residue_policy" not in override_manifest["runtime_upgrades"]["beam_policy"]

    reloaded_override = probe.resolve_benchmark_profile(exp_override)
    assert reloaded_override.phoneme_class_mode == "off"
    assert reloaded_override.beam_policy.peripheral_residue_policy == "witness_default"
    assert reloaded_override.beam_policy.survey_child_beam_top_k == 3
    assert reloaded_override.beam_policy.max_group_deviations == 1
    assert "--phoneme-class-mode" not in probe.stage1_argv(exp_override)
    assert "--peripheral-residue-policy" not in probe.stage1_argv(exp_override)

    # B08 manifest with default "off" still omits phoneme_class_mode
    exp_b08 = tmp_path / "b08-invariance-check"
    probe.main(
        [
            "freeze",
            "--experiment-dir",
            str(exp_b08),
            "--definition",
            str(def_path),
            "--stage",
            "B08",
            "--family",
            "polynesian",
        ]
    )
    b08_manifest = json.loads(
        (exp_b08 / "manifest.b08-polynesian.json").read_text(encoding="utf-8")
    )
    assert "phoneme_class_mode" not in b08_manifest["runtime_upgrades"]
    assert "phoneme_class_mode" not in b08_manifest["arm"]["polynesian-gemini"]

    # Full offline B09 Stage 1 -> gate-stage1 -> Stage 2 --resume -> evaluate
    exp_dir = tmp_path / "b09-polynesian-rehearsal"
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
        prompt_text = messages[1]["content"]
        node = re.search(r'"node_id":\s*"([^"]+)"', prompt_text).group(1)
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
            if node == "tongic":
                commit_sets = [s for s in sets if s["segments"] == ["a", "a"]]
                call_args = {
                    "commitments": [
                        {
                            "set_id": s["set_id"],
                            "reflexes": s["segments"],
                            "support": s["support"],
                            "proto_segment": "a",
                            "confidence": 1.0,
                            "rationale": "Unanimous retention.",
                        }
                        for s in commit_sets
                    ],
                    "residue_policy": "retain_from_witness",
                    "residue_witness_child_id": "walworthpolynesian:Tongan",
                    "detail": "summary",
                }
            else:
                call_args = {
                    "commitments": [
                        {
                            "set_id": s["set_id"],
                            "reflexes": s["segments"],
                            "support": s["support"],
                            "proto_segment": s["segments"][0],
                            "confidence": 1.0 if len(set(s["segments"])) == 1 else 0.85,
                            "rationale": "Scripted B09 test commitment.",
                        }
                        for s in sets
                    ],
                    "residue_policy": "drop",
                    "detail": "summary",
                }
            call_name = "test_proto_assembly"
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
    assert gate_doc["gate_version"] == "b09-stage1-gate-v1"
    assert gate_doc["usable"] is True

    cli.main(probe.stage2_resume_argv(exp_dir, run_dir=run_dir, extra_args=("--no-preflight",))[3:])
    probe.main(["evaluate", "--experiment-dir", str(exp_dir)])

    eval_doc = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert eval_doc["evaluation_version"] == "b09-real-family-eval-v1"
    assert eval_doc["stage_gate"]["usable"] is True
    assert eval_doc["runtime_metadata"]["phoneme_class_mode"] == "model"
    assert eval_doc["runtime_metadata"]["beam_policy"] == probe.B09_DEFAULT_BEAM_POLICY.settings_dict()
    assert eval_doc["runtime_metadata"]["tied_confidence_threshold"] is None

    replay = eval_doc["counterfactual_tied_beam_replay"]
    assert replay["regimes"]["b09_cladistic_tie"]["rebound_nodes"] == {}
    for nid in ("tongic", "nuclear_polynesian", "proto_polynesian"):
        assert replay["node_deltas"][nid]["live_beam_matches_b09_cladistic_tie_replay"] is True


