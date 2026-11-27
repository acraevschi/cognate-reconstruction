"""Stage 1 Wave 1A persistence audit tests (1A #14 request journal, 1B #6 trajectory & checkpoint)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from cognate_reconstruction.agent.providers import ProviderError
from cognate_reconstruction.agent.providers.errors import ProviderFailureMetadata
from cognate_reconstruction.agent.request_journal import (
    JsonlRequestJournal,
    read_request_journal,
    reconcile_resume_usage,
    trajectory_usage,
)
from cognate_reconstruction.agent.trajectory import AgentTrajectory, TrajectoryDatasetBuilder
from cognate_reconstruction.benchmarks.ledger import read_run_resources
from cognate_reconstruction.traversal import CheckpointStore, FamilyCheckpoint, checkpoint as checkpoint_mod
from tests.workbench.test_abrupt_interruption import _crash, _infer, _prepare, _summary
from tests.workbench.test_provider_recovery import Fake, service as recovery_service
from tests.workbench.test_evaluation_contract import plan as eval_plan
from cognate_reconstruction.ingestion import ingest_payload

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_b09_polynesian_dir() -> Path:
    direct = REPO_ROOT / "runs/experiments/b09-polynesian-gemini-benchmark/runs/polynesian-gemini"
    if direct.exists():
        return direct
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
    except Exception:
        return direct
    main_repo = Path(common).resolve().parent
    return main_repo / "runs/experiments/b09-polynesian-gemini-benchmark/runs/polynesian-gemini"


B09_POLY_RUN = _resolve_b09_polynesian_dir()
PRE_CHANGE_TRAJECTORY = Path(__file__).parent / "fixtures" / "trajectory_real_pre_change.jsonl"


def _sample_trajectory() -> AgentTrajectory:
    return TrajectoryDatasetBuilder.read_jsonl(PRE_CHANGE_TRAJECTORY)[0]


# ---------------------------------------------------------------------------
# 1A #14: Request journal torn multi-byte UTF-8 tail & unknown-cost accounting
# ---------------------------------------------------------------------------


def test_read_request_journal_tolerates_torn_multibyte_utf8_at_eof(tmp_path, capsys) -> None:
    path = tmp_path / "checkpoint.requests.jsonl"
    good_1 = json.dumps(
        {"run_id": "r1", "configuration_sha256": "c1", "event": "turn", "trajectory_id": "t1", "note": "ă"},
        ensure_ascii=False,
    ).encode("utf-8")
    good_2 = json.dumps(
        {"run_id": "r1", "configuration_sha256": "c1", "event": "tool_call", "trajectory_id": "t1"},
        ensure_ascii=False,
    ).encode("utf-8")
    # Simulate crash mid-write of a 2-byte UTF-8 sequence (0xc4 0x83 for 'ă') at EOF.
    torn_tail = b'{"run_id": "r1", "configuration_sha256": "c1", "event": "turn", "note": "\xc4'
    path.write_bytes(good_1 + b"\n" + good_2 + b"\n" + torn_tail)

    records = read_request_journal(path, "r1", "c1")
    assert records is not None
    assert len(records) == 2
    assert [r["event"] for r in records] == ["turn", "tool_call"]
    assert "ignoring a torn final record" in capsys.readouterr().err

    # Appending a new record drops the torn UTF-8 bytes cleanly before writing.
    JsonlRequestJournal(path, run_id="r1", configuration_sha256="c1").record("turn", trajectory_id="t1")
    after = read_request_journal(path, "r1", "c1")
    assert after is not None
    assert len(after) == 3
    assert [r["event"] for r in after] == ["turn", "tool_call", "turn"]


def test_read_request_journal_rejects_corrupt_utf8_in_non_trailing_line(tmp_path) -> None:
    path = tmp_path / "checkpoint.requests.jsonl"
    good = json.dumps(
        {"run_id": "r1", "configuration_sha256": "c1", "event": "turn", "trajectory_id": "t1"}
    ).encode("utf-8")
    path.write_bytes(good + b"\n" + b'{"bad": "\xc4\n' + good + b"\n")

    with pytest.raises(ValueError, match="corrupt request journal .* line 2"):
        read_request_journal(path, "r1", "c1")


def test_abandoned_non_provider_error_preserves_responses_without_cost_across_resume(
    tmp_path, monkeypatch
) -> None:
    """When a non-ProviderError abandons a request and a failed trajectory is written
    without a run_summary/usage_recorded marker, resume must still count responses_without_cost=1."""
    base = _sample_trajectory()
    abandoned_traj = base.model_copy(
        update={
            "trajectory_id": "traj-abandoned",
            "run_id": "run-test",
            "configuration_sha256": "cfg",
            "completed": False,
            "committed_reconstruction": None,
            "reconstruction_step": None,
            "provider_responses": (),
            "provider_failure": None,
            "failure": "RuntimeError: boom",
            "failure_error_type": "RuntimeError",
            "failure_kind": "unknown",
        }
    )
    journal = [
        {"event": "turn", "trajectory_id": "traj-abandoned", "turn": 1},
        {"event": "request_start", "trajectory_id": "traj-abandoned", "attempt": 1},
        {
            "event": "request_end",
            "trajectory_id": "traj-abandoned",
            "attempt": 1,
            "outcome": "abandoned",
            "duration_seconds": 0.1,
        },
    ]
    resumed = reconcile_resume_usage(
        saved_usage={},
        trajectories=[abandoned_traj],
        journal=journal,
        journaled=True,
        checkpointed_node_ids=(),
    )
    assert resumed.usage["responses_without_cost"] == 1

    # Also verify CLI resume under --max-total-cost-usd refuses when a prior abandoned
    # trajectory + journal record exist without run_summary.json.
    _prepare(tmp_path)

    class BoomOnce:
        model = "test-model"

        def complete(self, messages, tools, **kwargs):
            raise RuntimeError("mid-request non-ProviderError failure")

    _infer(tmp_path, monkeypatch, "--run-id", "run-test", provider=BoomOnce())
    # Remove run_summary.json and trailing usage_recorded marker to simulate crash
    # after writing failed trajectory + abandoned journal record, before summary.
    (tmp_path / "run_summary.json").unlink()
    jpath = tmp_path / "checkpoint.requests.jsonl"
    kept_lines = [
        line for line in jpath.read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("event") != "usage_recorded"
    ]
    jpath.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")

    # Ledger must report cost_known=False.
    resources = read_run_resources(tmp_path)
    assert resources.cost_known is False
    assert resources.total_cost_usd is None
    assert resources.unknown_cost_requests >= 1

    # Resume with --max-total-cost-usd must refuse (cannot lose unknown cost).
    class NeverCalled:
        model = "test-model"

        def complete(self, *args, **kwargs):
            raise AssertionError("provider must not be called when prior cost is unknown")

    with pytest.raises(SystemExit):
        _infer(tmp_path, monkeypatch, "--resume", "--max-total-cost-usd", "10", provider=NeverCalled())
    summary = _summary(tmp_path)
    assert summary["usage"]["responses_without_cost"] >= 1
    assert "cost unavailable" in summary["interruption_reason"]


def test_exhausted_retryable_unknown_provider_error_increments_responses_without_cost(
    tmp_path, monkeypatch
) -> None:
    """ProviderError(response_state='unknown', retryable=True) that exhausts retries
    must increment responses_without_cost and make cost_known=False."""
    meta = ProviderFailureMetadata(response_state="unknown", retryable=True)
    base = _sample_trajectory()
    failed_traj = base.model_copy(
        update={
            "trajectory_id": "traj-retry-unknown",
            "completed": False,
            "committed_reconstruction": None,
            "reconstruction_step": None,
            "provider_responses": (),
            "provider_failure": meta,
            "failure": "ProviderError: unknown transient",
            "failure_error_type": "ProviderError",
            "failure_kind": "unknown_provider_failure",
        }
    )

    assert trajectory_usage([failed_traj])["responses_without_cost"] == 1

    # Even with a prior usage_recorded summary that missed it (saved_usage=0),
    # reconcile_resume_usage must still count it so cost_known becomes False.
    journal = [
        {"event": "turn", "trajectory_id": "traj-retry-unknown", "turn": 1},
        {"event": "request_start", "trajectory_id": "traj-retry-unknown", "attempt": 1},
        {
            "event": "request_end",
            "trajectory_id": "traj-retry-unknown",
            "attempt": 1,
            "outcome": "error",
            "response_state": "unknown",
            "retryable": True,
        },
        {"event": "request_start", "trajectory_id": "traj-retry-unknown", "attempt": 2},
        {
            "event": "request_end",
            "trajectory_id": "traj-retry-unknown",
            "attempt": 2,
            "outcome": "error",
            "response_state": "unknown",
            "retryable": True,
        },
        {"event": "usage_recorded", "usage": {"responses_without_cost": 0}},
    ]
    resumed_after_marker = reconcile_resume_usage(
        saved_usage={"turns": 1, "responses_without_cost": 0},
        trajectories=[failed_traj],
        journal=journal,
        journaled=True,
        checkpointed_node_ids=(),
    )
    assert resumed_after_marker.usage["responses_without_cost"] == 1

    # Also check unrecorded (lost) session whose terminal attempt ended in unknown+retryable.
    unrecorded_resumed = reconcile_resume_usage(
        saved_usage={},
        trajectories=[],
        journal=journal[:-1],
        journaled=True,
        checkpointed_node_ids=(),
    )
    assert unrecorded_resumed.usage["responses_without_cost"] == 1

    # Contrast: if a retryable unknown error was followed by a priced response and succeeded,
    # it did NOT exhaust retries and must NOT inflate responses_without_cost.
    recovered_journal = [
        {"event": "turn", "trajectory_id": "traj-recovered", "turn": 1},
        {"event": "request_start", "trajectory_id": "traj-recovered", "attempt": 1},
        {
            "event": "request_end",
            "trajectory_id": "traj-recovered",
            "attempt": 1,
            "outcome": "error",
            "response_state": "unknown",
            "retryable": True,
        },
        {"event": "request_start", "trajectory_id": "traj-recovered", "attempt": 2},
        {
            "event": "request_end",
            "trajectory_id": "traj-recovered",
            "attempt": 2,
            "outcome": "response",
            "cost_usd": 0.25,
        },
    ]
    recovered_resumed = reconcile_resume_usage(
        saved_usage={},
        trajectories=[],
        journal=recovered_journal,
        journaled=True,
        checkpointed_node_ids=(),
    )
    assert recovered_resumed.usage["responses_without_cost"] == 0
    assert recovered_resumed.usage["reported_cost_usd"] == pytest.approx(0.25)

    # Full CLI + ledger check: exhausted ProviderError(response_state="unknown", retryable=True).
    run_dir = tmp_path / "cli_run"
    run_dir.mkdir()
    _prepare(run_dir)
    err = ProviderError("unknown", metadata=ProviderFailureMetadata(response_state="unknown", retryable=True))
    with pytest.raises(SystemExit):
        _infer(
            run_dir,
            monkeypatch,
            "--run-id",
            "run-test",
            "--max-retries",
            "1",
            "--retry-backoff-seconds",
            "0",
            provider=Fake(errors=(err,), fail_node="X", persistent=True),
        )
    resources = read_run_resources(run_dir)
    assert resources.cost_known is False
    assert resources.total_cost_usd is None
    assert resources.unknown_cost_requests >= 1


# ---------------------------------------------------------------------------
# 1B #6: TrajectoryDatasetBuilder.read_jsonl torn trailing line & legacy context
# ---------------------------------------------------------------------------


def test_trajectory_read_jsonl_tolerates_torn_trailing_json_and_utf8_but_rejects_mid_file_corruption(
    tmp_path, capsys
) -> None:
    traj = _sample_trajectory()
    valid_bytes = (traj.model_dump_json(exclude_computed_fields=True) + "\n").encode("utf-8")

    # 1. Torn JSON trailing line (unterminated without trailing newline).
    torn_json_path = tmp_path / "torn_json.jsonl"
    torn_json_path.write_bytes(valid_bytes + b'{"trajectory_id": "partial", "node_i')
    loaded = TrajectoryDatasetBuilder.read_jsonl(torn_json_path)
    assert len(loaded) == 1
    assert loaded[0].trajectory_id == traj.trajectory_id
    assert "ignoring a torn final record" in capsys.readouterr().err

    # 1b. Newline-terminated corrupt final line must still raise ValueError.
    terminated_corrupt = tmp_path / "terminated_corrupt.jsonl"
    terminated_corrupt.write_bytes(valid_bytes + b'{"trajectory_id": "broken"}\n')
    with pytest.raises(ValueError, match="invalid trajectory JSONL at line 2"):
        TrajectoryDatasetBuilder.read_jsonl(terminated_corrupt)

    # 2. Torn multi-byte UTF-8 sequence at EOF.
    torn_utf8_path = tmp_path / "torn_utf8.jsonl"
    torn_utf8_path.write_bytes(valid_bytes + b'{"trajectory_id": "partial", "note": "\xe2\x82')
    loaded_utf8 = TrajectoryDatasetBuilder.read_jsonl(torn_utf8_path)
    assert len(loaded_utf8) == 1
    assert loaded_utf8[0].trajectory_id == traj.trajectory_id
    assert "ignoring a torn final record" in capsys.readouterr().err

    # 3. Corrupt JSON in the middle of the file must still raise ValueError.
    mid_corrupt_json = tmp_path / "mid_corrupt.jsonl"
    mid_corrupt_json.write_bytes(valid_bytes + b'{"corrupt_middle": true\n' + valid_bytes)
    with pytest.raises(ValueError, match="invalid trajectory JSONL at line 2"):
        TrajectoryDatasetBuilder.read_jsonl(mid_corrupt_json)

    # 4. Corrupt UTF-8 bytes in the middle of the file must still raise ValueError.
    mid_corrupt_utf8 = tmp_path / "mid_corrupt_utf8.jsonl"
    mid_corrupt_utf8.write_bytes(valid_bytes + b'{"bad": "\xc4\n' + valid_bytes)
    with pytest.raises(ValueError, match="invalid trajectory JSONL at line 2"):
        TrajectoryDatasetBuilder.read_jsonl(mid_corrupt_utf8)


def test_trajectory_read_jsonl_passes_legacy_tolerant_context(tmp_path, monkeypatch) -> None:
    traj = _sample_trajectory()
    path = tmp_path / "trajectories.jsonl"
    path.write_text(traj.model_dump_json(exclude_computed_fields=True) + "\n", encoding="utf-8")

    observed_contexts: list[object] = []
    original = AgentTrajectory.model_validate_json.__func__

    @classmethod  # type: ignore[misc]
    def spy_validate(cls, json_data, *args, **kwargs):
        observed_contexts.append(kwargs.get("context"))
        return original(cls, json_data, *args, **kwargs)

    monkeypatch.setattr(AgentTrajectory, "model_validate_json", spy_validate)
    loaded = TrajectoryDatasetBuilder.read_jsonl(path)
    assert len(loaded) == 1
    assert observed_contexts == [{"legacy_tolerant": True}]


@pytest.mark.skipif(
    not (B09_POLY_RUN / "trajectories.jsonl").exists(),
    reason="Banked B09 Polynesian trajectories.jsonl not present in checkout",
)
def test_read_only_banked_b09_polynesian_trajectories_load_cleanly() -> None:
    trajectories = TrajectoryDatasetBuilder.read_jsonl(B09_POLY_RUN / "trajectories.jsonl")
    assert len(trajectories) >= 7
    nuc = next(t for t in trajectories if t.node_id == "nuclear_polynesian")
    assert any(
        c.proto_segment == "null"
        for c in nuc.committed_reconstruction.request.commitments
    )


# ---------------------------------------------------------------------------
# 1B #6: Atomic CheckpointStore.save & tolerant CheckpointStore.load
# ---------------------------------------------------------------------------


def test_checkpoint_store_save_uses_unique_temp_name_fsyncs_and_replaces_atomically(
    tmp_path, monkeypatch
) -> None:
    ckpt_path = tmp_path / "nested" / "checkpoint.json"
    store = CheckpointStore(ckpt_path)
    checkpoint = FamilyCheckpoint(
        run_id="run-atomic",
        input_sha256="in-hash",
        configuration_sha256="cfg-hash",
        normalized_tree_sha256="tree-hash",
    )

    fsynced_fds: list[int] = []
    replace_calls: list[tuple[Path, Path]] = []
    dir_fsyncs: list[Path] = []
    orig_fsync = os.fsync
    orig_replace = os.replace
    orig_dir_fsync = checkpoint_mod._fsync_directory

    def spy_fsync(fd: int) -> None:
        fsynced_fds.append(fd)
        orig_fsync(fd)

    def spy_replace(src, dst) -> None:
        replace_calls.append((Path(src), Path(dst)))
        orig_replace(src, dst)

    def spy_dir_fsync(directory: Path) -> None:
        dir_fsyncs.append(directory)
        orig_dir_fsync(directory)

    monkeypatch.setattr(checkpoint_mod.os, "fsync", spy_fsync)
    monkeypatch.setattr(checkpoint_mod.os, "replace", spy_replace)
    monkeypatch.setattr(checkpoint_mod, "_fsync_directory", spy_dir_fsync)

    store.save(checkpoint)
    store.save(checkpoint)

    assert len(replace_calls) == 2
    temp_1, dst_1 = replace_calls[0]
    temp_2, dst_2 = replace_calls[1]
    assert dst_1 == ckpt_path and dst_2 == ckpt_path
    assert temp_1.parent == ckpt_path.parent
    assert temp_1.name != f".{ckpt_path.name}.{os.getpid()}.tmp"
    assert temp_1.name.startswith(f".{ckpt_path.name}.{os.getpid()}.")
    assert temp_1.name.endswith(".tmp")
    assert temp_1.name != temp_2.name
    # File was fsynced before replace in both saves, and directory was fsynced.
    assert len(fsynced_fds) >= 2
    assert dir_fsyncs == [ckpt_path.parent, ckpt_path.parent]
    # No leftover temporary files remain.
    assert list(ckpt_path.parent.glob("*.tmp")) == []


def test_checkpoint_store_save_cleans_temp_file_on_failure_and_ignores_dir_fsync_oserror(
    tmp_path, monkeypatch
) -> None:
    ckpt_path = tmp_path / "checkpoint.json"
    store = CheckpointStore(ckpt_path)
    checkpoint = FamilyCheckpoint(
        run_id="run-atomic-err",
        input_sha256="in-hash",
        configuration_sha256="cfg-hash",
        normalized_tree_sha256="tree-hash",
    )

    def fail_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(checkpoint_mod.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        store.save(checkpoint)
    assert list(tmp_path.glob("*.tmp")) == []

    # Directory fsync raising OSError must not break save.
    monkeypatch.undo()
    orig_open = os.open

    def fail_dir_open(path, flags, *args, **kwargs):
        if Path(path) == tmp_path:
            raise OSError("directory fsync unsupported")
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(checkpoint_mod.os, "open", fail_dir_open)
    store.save(checkpoint)
    assert store.load().run_id == "run-atomic-err"


def test_checkpoint_store_load_passes_legacy_tolerant_context(tmp_path, monkeypatch) -> None:
    ckpt_path = tmp_path / "checkpoint.json"
    store = CheckpointStore(ckpt_path)
    checkpoint = FamilyCheckpoint(
        run_id="run-ctx",
        input_sha256="in-hash",
        configuration_sha256="cfg-hash",
        normalized_tree_sha256="tree-hash",
    )
    store.save(checkpoint)

    observed_contexts: list[object] = []
    original = FamilyCheckpoint.model_validate_json.__func__

    @classmethod  # type: ignore[misc]
    def spy_validate(cls, json_data, *args, **kwargs):
        observed_contexts.append(kwargs.get("context"))
        return original(cls, json_data, *args, **kwargs)

    monkeypatch.setattr(FamilyCheckpoint, "model_validate_json", spy_validate)
    loaded = store.load()
    assert loaded.run_id == "run-ctx"
    assert observed_contexts == [{"legacy_tolerant": True}]


@pytest.mark.skipif(
    not (B09_POLY_RUN / "checkpoint.json").exists(),
    reason="Banked B09 Polynesian checkpoint.json not present in checkout",
)
def test_read_only_banked_b09_polynesian_checkpoint_loads_cleanly() -> None:
    ckpt = CheckpointStore(B09_POLY_RUN / "checkpoint.json").load()
    assert "nuclear_polynesian" in ckpt.steps_by_node
    assert "proto_polynesian" in ckpt.steps_by_node
    # Verify legacy persisted segments (including historical "null") survived intact.
    nuc_step = ckpt.steps_by_node["nuclear_polynesian"]
    assert any(
        "null" in cand.segments
        for dist in nuc_step.output_beam.distributions
        for cand in dist.candidates
    )
