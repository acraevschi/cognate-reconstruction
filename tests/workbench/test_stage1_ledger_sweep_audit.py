"""Stage 1 Wave 1A audit tests for benchmarks/ledger.py (1A #14) and benchmarks/sweep.py (1A #18)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from cognate_reconstruction.agent.orchestrator import AgentOrchestrator
from cognate_reconstruction.agent.providers.errors import (
    ProviderError,
    ProviderFailureKind,
    ProviderFailureMetadata,
)
from cognate_reconstruction.agent.reconstructor import AgenticNodeReconstructor
from cognate_reconstruction.agent.request_journal import JsonlRequestJournal
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    LLMToolDefinition,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)
from cognate_reconstruction.agent.service import ReconstructionService
from cognate_reconstruction.agent.trajectory import (
    AgentNodeMetrics,
    AgentTrajectory,
    JsonlTrajectorySink,
)
from cognate_reconstruction.benchmarks.ledger import batch_totals, read_run_resources
from cognate_reconstruction.benchmarks.sweep import SeedOutcome, aggregate, read_seed
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.schemas.historical import (
    GoldEvidenceKind,
    HistoricalFormBinding,
    HistoricalFormRole,
)
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.traversal import CheckpointStore, FamilyCheckpoint


def _payload() -> WorkbenchPayload:
    lexicons = tuple(
        LanguageLexicon(
            variety_id=variety_id,
            name=variety_id,
            forms=(
                LexicalForm(
                    form_id=f"{variety_id}:water",
                    variety_id=variety_id,
                    concept_id="water",
                    segments=("p", "a"),
                ),
                LexicalForm(
                    form_id=f"{variety_id}:fire",
                    variety_id=variety_id,
                    concept_id="fire",
                    segments=("p", "u", "r") if variety_id != "C" else ("p", "u", "l"),
                ),
            ),
        )
        for variety_id in ("A", "B", "C")
    )
    bindings = (
        HistoricalFormBinding(
            node_id="INNER",
            role=HistoricalFormRole.TARGET,
            source_variety_id="gold:INNER",
            forms=(
                LexicalForm(form_id="gold:INNER:water", variety_id="INNER", concept_id="water", segments=("p", "a")),
                LexicalForm(form_id="gold:INNER:fire", variety_id="INNER", concept_id="fire", segments=("p", "u", "r")),
            ),
            gold_evidence_kind=GoldEvidenceKind.RECONSTRUCTED,
        ),
        HistoricalFormBinding(
            node_id="PROTO",
            role=HistoricalFormRole.TARGET,
            source_variety_id="gold:PROTO",
            forms=(
                LexicalForm(form_id="gold:PROTO:water", variety_id="PROTO", concept_id="water", segments=("p", "a")),
                LexicalForm(form_id="gold:PROTO:fire", variety_id="PROTO", concept_id="fire", segments=("p", "u", "r")),
            ),
            gold_evidence_kind=GoldEvidenceKind.RECONSTRUCTED,
        ),
    )
    return WorkbenchPayload(
        lexicons=lexicons,
        newick="((A,B)INNER,C)PROTO;",
        historical_form_bindings=bindings,
    )


class _ScriptedCommitProvider:
    model = "scripted/audit"

    def __init__(self, *, cost_usd: float | None = 0.25, with_polarize_no_outgroup: bool = False,
                 with_rule: bool = False) -> None:
        self.cost_usd = cost_usd
        self.with_polarize_no_outgroup = with_polarize_no_outgroup
        self.with_rule = with_rule
        self.polarize_sent: set[str] = set()
        self.rule_tested: set[str] = set()

    def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[LLMToolDefinition],
        *,
        tool_choice: str = "auto",
        max_tokens_override: int | None = None,
    ) -> ProviderResponse:
        content = messages[1].content or ""
        node_id = json.loads(content[content.index("{"):])["node_id"]
        if self.with_polarize_no_outgroup and node_id not in self.polarize_sent:
            self.polarize_sent.add(node_id)
            msg = LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id=f"pol-{node_id}",
                        name="polarize",
                        arguments={"node_id": node_id, "concept_id": "fire"},
                    ),
                ),
            )
        elif self.with_rule and node_id == "PROTO" and node_id not in self.rule_tested:
            self.rule_tested.add(node_id)
            msg = LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id=f"test-{node_id}",
                        name="test_sound_law",
                        arguments={
                            "dsl": "l > r / _ #",
                            "source_child_ids": ["C"],
                        },
                    ),
                ),
            )
        else:
            rules = []
            if self.with_rule and node_id == "PROTO":
                rules = [{
                    "dsl": "l > r / _ #",
                    "source_child_ids": ["C"],
                    "confidence": 0.9,
                    "directionality_rationale": "C shifted r to l at word end.",
                }]
            msg = LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id=f"commit-{node_id}",
                        name="commit_reconstruction",
                        arguments={
                            "node_id": node_id,
                            "rules": rules,
                            "anomalies": [],
                            "summary": f"Commit {node_id}",
                        },
                    ),
                ),
            )
        usage = ProviderUsage(
            cost_usd=self.cost_usd,
            input_tokens=100,
            output_tokens=20,
            total_tokens=120,
        )
        return ProviderResponse(message=msg, metadata=ProviderResponseMetadata(usage=usage))


def _run_offline_family(
    run_dir: Path,
    *,
    run_id: str,
    config_sha: str,
    cost_usd: float | None = 0.25,
    with_polarize_no_outgroup: bool = False,
    with_rule: bool = False,
    write_result: bool = True,
    write_checkpoint: bool = False,
    with_journal: bool = True,
):
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset = ingest_payload(_payload())
    journal = (
        JsonlRequestJournal(run_dir / "checkpoint.requests.jsonl", run_id=run_id, configuration_sha256=config_sha)
        if with_journal else None
    )
    if journal is not None:
        journal.record("journal_opened", resumed=False)
    service = ReconstructionService(
        AgenticNodeReconstructor(
            AgentOrchestrator(
                _ScriptedCommitProvider(
                    cost_usd=cost_usd,
                    with_polarize_no_outgroup=with_polarize_no_outgroup,
                    with_rule=with_rule,
                ),
                instructions="Commit.",
                trajectory_sink=JsonlTrajectorySink(run_dir / "trajectories.jsonl"),
                run_id=run_id,
                configuration_sha256=config_sha,
                request_journal=journal,
            )
        )
    )
    result = service.reconstruct_family(dataset)
    if write_result:
        (run_dir / "result.json").write_text(result.model_dump_json(), encoding="utf-8")
    if write_checkpoint:
        ckpt = FamilyCheckpoint(
            run_id=run_id,
            input_sha256="in-sha",
            configuration_sha256=config_sha,
            normalized_tree_sha256="tree-sha",
            completed_steps=tuple(
                traj.reconstruction_step
                for traj in result.trajectories
                if traj.reconstruction_step is not None
            ),
        )
        CheckpointStore(run_dir / "checkpoint.json").save(ckpt)
    return result


# ---------------------------------------------------------------------------
# 1A #14: benchmarks/ledger.py tests
# ---------------------------------------------------------------------------


def test_missing_or_empty_seed_dir_under_parent_void_is_not_run(tmp_path: Path) -> None:
    sweep_dir = tmp_path / "sweep"
    sweep_dir.mkdir()
    (sweep_dir / "VOID.txt").write_text("entire sweep excluded\n", encoding="utf-8")

    missing_seed = sweep_dir / "seed-00"
    empty_seed = sweep_dir / "seed-01"
    empty_seed.mkdir()

    present_seed = sweep_dir / "seed-02"
    _run_offline_family(present_seed, run_id="run-s2", config_sha="cfg-s2", cost_usd=0.25)

    res_missing = read_run_resources(missing_seed)
    assert res_missing.present is False
    assert res_missing.void is False
    assert res_missing.outcome == "not_run"
    assert res_missing.cost_known is True
    assert res_missing.total_cost_usd == 0.0

    res_empty = read_run_resources(empty_seed)
    assert res_empty.present is False
    assert res_empty.void is False
    assert res_empty.outcome == "not_run"

    res_present = read_run_resources(present_seed)
    assert res_present.present is True
    assert res_present.void is True
    assert res_present.outcome == "void"
    assert res_present.known_cost_usd == pytest.approx(0.5)

    totals = batch_totals([("arm", res_missing), ("arm", res_empty), ("arm", res_present)])
    assert totals["overall"]["outcomes"]["not_run"] == 2
    assert totals["overall"]["outcomes"]["void"] == 1
    assert totals["overall"]["linguistic_runs"] == 0


def test_ledger_without_summary_scopes_multi_run_trajectories_to_latest_run(tmp_path: Path) -> None:
    run_dir = tmp_path / "multi-traj"
    _run_offline_family(
        run_dir, run_id="run-1", config_sha="cfg-1", cost_usd=0.10,
        write_result=False, with_journal=False,
    )
    _run_offline_family(
        run_dir, run_id="run-2", config_sha="cfg-2", cost_usd=0.25,
        write_result=False, with_journal=False,
    )
    assert not (run_dir / "run_summary.json").exists()
    assert not (run_dir / "result.json").exists()

    res = read_run_resources(run_dir)
    assert res.run_id == "run-2"
    assert res.distinct_trajectories == 2
    assert res.duplicate_trajectory_records == 0
    assert res.turns == 2
    assert res.provider_requests == 2
    assert res.known_cost_usd == pytest.approx(0.50)
    assert res.input_tokens == 200
    assert res.output_tokens == 40


def test_ledger_without_summary_scopes_multi_run_journal_to_latest_run(tmp_path: Path) -> None:
    run_dir = tmp_path / "multi-journal"
    _run_offline_family(
        run_dir, run_id="run-1", config_sha="cfg-1", cost_usd=0.10,
        write_result=False, with_journal=True,
    )
    # Second run appends to both checkpoint.requests.jsonl and trajectories.jsonl, then crashes
    # before writing run_summary.json or result.json.
    _run_offline_family(
        run_dir, run_id="run-2", config_sha="cfg-2", cost_usd=0.30,
        write_result=False, with_journal=True,
    )
    # Add an unrecorded in-flight request in run-2 to simulate abrupt crash on run-2.
    journal2 = JsonlRequestJournal(run_dir / "checkpoint.requests.jsonl", run_id="run-2", configuration_sha256="cfg-2")
    journal2.record("turn", node_id="EXTRA", turn=1)
    journal2.record("request_start", node_id="EXTRA", trajectory_id="t-extra", attempt=1)

    res = read_run_resources(run_dir)
    assert res.run_id == "run-2"
    assert res.distinct_trajectories == 2
    assert res.turns == 3
    assert res.provider_requests == 3
    assert res.responses_with_cost == 2
    assert res.unknown_cost_requests == 1
    assert res.known_cost_usd == pytest.approx(0.60)
    assert res.cost_known is False
    assert res.total_cost_usd is None
    assert res.outcome == "abandoned"


def test_ledger_without_summary_uses_checkpoint_or_result_run_id_over_older_journal_entries(tmp_path: Path) -> None:
    run_dir = tmp_path / "ckpt-scoped"
    _run_offline_family(
        run_dir, run_id="run-1", config_sha="cfg-1", cost_usd=0.10,
        write_result=False, with_journal=True,
    )
    _run_offline_family(
        run_dir, run_id="run-2", config_sha="cfg-2", cost_usd=0.40,
        write_result=False, write_checkpoint=True, with_journal=True,
    )

    res = read_run_resources(run_dir)
    assert res.run_id == "run-2"
    assert res.distinct_trajectories == 2
    assert res.known_cost_usd == pytest.approx(0.80)
    assert res.turns == 2


def test_ledger_unknown_response_state_retryable_counts_as_unknown_cost(tmp_path: Path) -> None:
    run_dir = tmp_path / "unknown-retryable"
    run_dir.mkdir()
    journal = JsonlRequestJournal(run_dir / "checkpoint.requests.jsonl", run_id="run-u", configuration_sha256="cfg-u")
    journal.record("journal_opened", resumed=False)
    journal.record("turn", node_id="PROTO", turn=1)
    journal.record("request_start", node_id="PROTO", trajectory_id="t-u", attempt=1)
    journal.record(
        "request_end",
        node_id="PROTO",
        trajectory_id="t-u",
        attempt=1,
        outcome="error",
        duration_seconds=1.2,
        response_state="unknown",
        retryable=True,
    )
    # Write a legacy summary that under-reported responses_without_cost=0.
    (run_dir / "run_summary.json").write_text(
        json.dumps({
            "run_id": "run-u",
            "configuration_sha256": "cfg-u",
            "status": "interrupted",
            "usage": {
                "turns": 1,
                "tool_calls": 0,
                "reported_cost_usd": 0.0,
                "responses_without_cost": 0,
                "elapsed_seconds": 1.2,
                "unrecorded_requests": 0,
                "history_complete": True,
                "effort_counts_known": True,
            },
        }),
        encoding="utf-8",
    )
    res = read_run_resources(run_dir)
    assert res.unknown_cost_requests == 1
    assert res.cost_known is False
    assert res.total_cost_usd is None

    # Also verify legacy trajectory fallback (no journal) with retryable unknown failure.
    legacy_dir = tmp_path / "unknown-retryable-legacy"
    legacy_dir.mkdir()
    base_traj = AgentTrajectory.model_validate_json(
        (tmp_path / "multi-traj" / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()[0]
    ) if (tmp_path / "multi-traj" / "trajectories.jsonl").exists() else None
    if base_traj is None:
        _run_offline_family(
            tmp_path / "helper-seed", run_id="run-h", config_sha="cfg-h", cost_usd=0.1,
            write_result=False, with_journal=False,
        )
        base_traj = AgentTrajectory.model_validate_json(
            (tmp_path / "helper-seed" / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
    failed_traj = base_traj.model_copy(
        update={
            "trajectory_id": "traj-failed-u",
            "run_id": "run-legacy-u",
            "completed": False,
            "committed_reconstruction": None,
            "reconstruction_step": None,
            "provider_responses": (),
            "failure": "ProviderError: exhausted unknown state",
            "provider_failure": ProviderFailureMetadata(
                kind=ProviderFailureKind.UNKNOWN,
                retryable=True,
                response_state="unknown",
                evidence_source="adapter",
            ),
            "metrics": base_traj.metrics.model_copy(
                update={
                    "turn_count": 1,
                    "tool_call_count": 0,
                    "failed_tool_call_count": 0,
                    "protocol_failure_count": 0,
                    "inspection_tool_calls": 0,
                    "sound_law_tests": 0,
                    "cascade_tests": 0,
                    "committed_rule_count": 0,
                    "committed_anomaly_count": 0,
                    "committed_without_inspection": False,
                    "identity_without_testing": False,
                    "retry_count": 1,
                    "provider_attempts": 2,
                }
            ),
        }
    )
    (legacy_dir / "trajectories.jsonl").write_text(
        failed_traj.model_dump_json(exclude_computed_fields=True) + "\n",
        encoding="utf-8",
    )
    legacy_res = read_run_resources(legacy_dir)
    assert legacy_res.legacy is True
    assert legacy_res.unknown_cost_requests == 1
    assert legacy_res.cost_known is False
    assert legacy_res.total_cost_usd is None


# ---------------------------------------------------------------------------
# 1A #18: benchmarks/sweep.py tests
# ---------------------------------------------------------------------------


def test_sweep_aggregate_excludes_void_seeds_from_rule_convergence_and_directionality_rollups(
    tmp_path: Path,
) -> None:
    payload = _payload()
    valid_dir = tmp_path / "seed-00"
    _run_offline_family(valid_dir, run_id="seed-0", config_sha="cfg", with_rule=False)

    void_dir = tmp_path / "seed-01"
    _run_offline_family(
        void_dir,
        run_id="seed-1",
        config_sha="cfg",
        with_polarize_no_outgroup=True,
        with_rule=True,
    )
    (void_dir / "VOID.txt").write_text("operator: contaminated seed\n", encoding="utf-8")

    seed0 = read_seed(0, "seed-0", valid_dir, 0, payload=payload)
    seed1_raw = read_seed(1, "seed-1", void_dir, 0, payload=payload)
    # Give seed0 and seed1 distinct convergence/contrast/directionality values to prove no leakage.
    seed0_rich = SeedOutcome(
        **{
            **{k: getattr(seed0, k) for k in seed0.__dataclass_fields__},
            "committed_rules": 2,
            "contrast_reducing_rules": (1,),
            "held_out_convergence_rates": (0.8,),
            "directionality_claims_without_outgroup": ("PROTO",),
            "directionality_claims_without_polarize": (),
        }
    )
    seed1_void = SeedOutcome(
        **{
            **{k: getattr(seed1_raw, k) for k in seed1_raw.__dataclass_fields__},
            "committed_rules": 99,
            "contrast_reducing_rules": (50,),
            "held_out_convergence_rates": (0.05,),
            "directionality_claims_without_outgroup": ("INNER", "PROTO"),
            "directionality_claims_without_polarize": ("CHILD_NODE",),
        }
    )
    assert seed1_void.linguistic_exclusion_reason == "operator_marked_void"

    summary = aggregate([seed0_rich, seed1_void], benchmark="audit", model="scripted")

    # Rule, contrast-reduction, convergence, and directionality rollups must exclude VOID seed1.
    assert summary["committed_rules"]["count"] == 1
    assert summary["committed_rules"]["mean"] == pytest.approx(2.0)

    assert summary["contrast_reducing_rules_per_node"]["count"] == 1
    assert summary["contrast_reducing_rules_per_node"]["mean"] == pytest.approx(1.0)

    assert summary["held_out_convergence_rate_per_node"]["count"] == 1
    assert summary["held_out_convergence_rate_per_node"]["mean"] == pytest.approx(0.8)

    assert summary["directionality_claims_without_outgroup"] == ["PROTO"]
    assert summary["directionality_claims_without_outgroup_below_the_root"] == []
    assert summary["directionality_claims_without_polarize"] == []

    # Quality / target rollups also exclude VOID seed1.
    assert summary["gold_targets"]["scored_evaluations"] == 2
    assert summary["evaluation_views"]["raw_targets"]["planned_concepts"] == 4

    # Raw audit visibility is preserved.
    assert summary["seeds"] == 2
    assert summary["excluded_linguistic_seeds"] == [
        {"seed": 1, "run_id": "seed-1", "reason": "operator_marked_void"}
    ]
    assert summary["all_run_coverage"]["planned_concepts"] == 8
    assert summary["all_run_coverage"]["available_outputs"] == 8
    assert len(summary["seed_outcomes"]) == 2
    void_audit = summary["seed_outcomes"][1]
    assert void_audit["linguistic_exclusion_reason"] == "operator_marked_void"
    assert void_audit["committed_rules"] == 99
    assert void_audit["contrast_reducing_rules"] == [50]
    assert void_audit["held_out_convergence_rates"] == [0.05]
    assert void_audit["directionality_claims_without_outgroup"] == ["INNER", "PROTO"]
    assert void_audit["directionality_claims_without_polarize"] == ["CHILD_NODE"]


def test_sweep_aggregate_all_void_seeds_produces_empty_linguistic_rollups(tmp_path: Path) -> None:
    payload = _payload()
    void_dir = tmp_path / "parent" / "seed-00"
    _run_offline_family(
        void_dir,
        run_id="seed-0",
        config_sha="cfg",
        with_polarize_no_outgroup=True,
        with_rule=True,
    )
    (tmp_path / "parent" / "VOID.txt").write_text("parent void\n", encoding="utf-8")

    seed_void = read_seed(0, "seed-0", void_dir, 0, payload=payload)
    assert seed_void.linguistic_exclusion_reason == "operator_marked_void"
    assert seed_void.committed_rules >= 1
    assert "PROTO" in seed_void.directionality_claims_without_outgroup

    summary = aggregate([seed_void], benchmark="audit", model="scripted")
    assert summary["committed_rules"] is None
    assert summary["contrast_reducing_rules_per_node"] is None
    assert summary["held_out_convergence_rate_per_node"] is None
    assert summary["directionality_claims_without_outgroup"] == []
    assert summary["directionality_claims_without_outgroup_below_the_root"] == []
    assert summary["directionality_claims_without_polarize"] == []
    assert summary["gold_targets"]["scored_evaluations"] == 0
    assert summary["evaluation_views"]["raw_targets"] is None
    assert len(summary["excluded_linguistic_seeds"]) == 1
    assert len(summary["seed_outcomes"]) == 1
