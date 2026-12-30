"""M5 Resume-from-Checkpoint backend tests:
1. Resuming a crashed UI-launched run in-place (reuses run_dir, replaces cmd[0] with
   sys.executable, adds --resume and --ui-trace without duplicating across multiple
   resumes, strips/replaces --resume-max-*, rotates non-empty stderr/stdout logs,
   deletes .exit_status.json, clears stale last_error, writes fresh run.pid, and
   updates .ui_launched.json resume_count/resumed_utc/command_preview).
2. Resuming a stopped run with unread {"action": "stop"} / {"action": "pause"} after
   checkpoint.inbox_offset strips stale control records while preserving bytes
   0..inbox_offset verbatim and retaining unread human text steering messages
   (verified end-to-end against InterventionQueue).
3. Strict guard status codes: 409 Conflict on live/waiting/paused/finalized runs,
   404 when checkpoint.json or run_id is missing, 400 on external runs without
   .ui_launched.json or invalid command_preview, 422 on invalid budgets, 401 unauth.
4. Ephemeral api_key injected strictly into child subprocess env (by preset/model),
   never leaked to response JSON, command_preview, os.environ, or any file on disk.
5. Real subprocess daemon reaper on resumed child + sync def threadpool route check.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cognate_reconstruction.hitl.intervention import InterventionQueue
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.traversal.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION_V4,
    CheckpointStore,
    FamilyCheckpoint,
    WorkspaceSessionCheckpoint,
)
from cognate_reconstruction.ui.run_manager import RunManager
from cognate_reconstruction.ui.server import create_app
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import propose_clade

BASE_URL = "http://127.0.0.1:8765"
TOKEN = "test-m5-resume-checkpoint-token-0123456789abcdef"
HEADERS = {"X-Workbench-Token": TOKEN}


def _make_wordlist(
    dataset_id: str = "m5_fam", n_taxa: int = 4, n_concepts: int = 10
) -> WordlistInput:
    taxa = tuple(
        TaxonSpec(taxon_id=f"L{i:02d}", origin="attested")
        for i in range(1, n_taxa + 1)
    )
    concepts = tuple(f"C{c:03d}" for c in range(1, n_concepts + 1))
    forms = tuple(
        InputForm(
            form_id=f"f_{t.taxon_id}_{c}",
            taxon_id=t.taxon_id,
            concept_id=c,
            segments=("p", "a", "t", "a"),
            origin="attested",
        )
        for t in taxa
        for c in concepts
    )
    return WordlistInput(
        dataset_id=dataset_id,
        taxa=taxa,
        concept_ids=concepts,
        forms=forms,
    )


def _save_cp(
    ws: FamilyWorkspace,
    path: Path,
    *,
    finalized: bool = False,
    inbox_offset: int = 0,
) -> int:
    latest, deltas, counters = ws.export_checkpoint_state()
    sess = WorkspaceSessionCheckpoint(
        dataset_id=ws.dataset_id,
        wordlist_input=ws.wordlist_input,
        latest_snapshot=latest,
        delta_journal=deltas,
        id_counters=counters,
        active_focus_node_ids=latest.active_focus_node_ids,
        finalized=finalized,
        inbox_offset=inbox_offset,
    )
    cp = FamilyCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
        run_id=f"run-{ws.dataset_id}",
        input_sha256="a" * 64,
        configuration_sha256="b" * 64,
        normalized_tree_sha256="c" * 64,
        workspace_session=sess,
    )
    CheckpointStore(path).save(cp)
    return int(latest.rev)


class _FakeAliveProc:
    """Mock detached child process that appears alive until ``mark_exited`` is called."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self._rc: int | None = None

    def poll(self) -> int | None:
        return self._rc

    def mark_exited(self, rc: int) -> None:
        self._rc = rc


def _make_base_command(run_dir: Path, *, model: str = "anthropic/claude-sonnet-4-5", preset: str | None = "anthropic") -> list[str]:
    cmd = [
        "/stale/old/python",
        "-m",
        "cognate_reconstruction.cli",
        "infer",
        "--mode",
        "blind-workspace",
        "--input",
        str(run_dir / "input_wordlist.json"),
        "--output",
        str(run_dir / "reconstruction_result.json"),
        "--checkpoint",
        str(run_dir / "checkpoint.json"),
        "--model",
        model,
        "--hierarchical-threshold",
        "15",
    ]
    if preset is not None:
        cmd.extend(["--preset", preset])
    cmd.extend(["--max-turns", "120", "--max-tool-calls", "320"])
    return cmd


def _seed_crashed_ui_run(
    runs_dir: Path,
    run_name: str = "crashed_fam",
    *,
    preset: str | None = "anthropic",
    model: str = "anthropic/claude-sonnet-4-5",
    include_checkpoint: bool = True,
    include_ui_meta: bool = True,
    with_two_revs: bool = True,
) -> tuple[Path, int]:
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ws = FamilyWorkspace(_make_wordlist(run_name))
    if with_two_revs:
        propose_clade(
            ws,
            rationale="shared lenition",
            proposed_node_id="N01",
            parent_id="Root",
            children=("L01", "L02"),
        )
        propose_clade(
            ws,
            rationale="shared voicing",
            proposed_node_id="N02",
            parent_id="Root",
            children=("L03", "L04"),
        )
    rev = 0
    if include_checkpoint:
        rev = _save_cp(ws, run_dir / "checkpoint.json", finalized=False)

    dead_pid = 999_991
    (run_dir / "run.pid").write_text(f"{dead_pid}\n", encoding="utf-8")
    (run_dir / ".exit_status.json").write_text(
        json.dumps(
            {
                "pid": dead_pid,
                "exit_code": 1,
                "exited_utc": "2026-12-30T10:00:00Z",
                "forced_stop": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "subprocess.stderr.log").write_text(
        "Traceback (most recent call last):\nRuntimeError: provider connection reset\n",
        encoding="utf-8",
    )
    (run_dir / "subprocess.stdout.log").write_text(
        "old stdout progress line\n",
        encoding="utf-8",
    )
    (run_dir / "checkpoint.requests.jsonl").write_text(
        json.dumps(
            {
                "event": "request_start",
                "recorded_at": "2026-12-30T09:59:50Z",
                "pid": dead_pid,
            }
        )
        + "\n"
        + json.dumps(
            {
                "event": "request_end",
                "outcome": "error",
                "error": "HTTP 503 service unavailable",
                "recorded_at": "2026-12-30T09:59:58Z",
                "pid": dead_pid,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    if include_ui_meta:
        cmd = _make_base_command(run_dir, model=model, preset=preset)
        (run_dir / ".ui_launched.json").write_text(
            json.dumps(
                {
                    "launched_by": "cognate_ui",
                    "created_utc": "2026-12-30T09:50:00Z",
                    "pid": dead_pid,
                    "model": model,
                    "preset": preset,
                    "api_base": None,
                    "dataset_path": str(run_dir / "input_wordlist.json"),
                    "include_paradigms": False,
                    "enable_ask_linguist": True,
                    "max_ask_linguist_calls": 3,
                    "hierarchical_threshold": 15,
                    "command_preview": cmd,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return run_dir, rev


# ---------------------------------------------------------------------------
# 1. Resuming a crashed run (and resuming a second time without duplication)
# ---------------------------------------------------------------------------


def test_resume_crashed_run_reuses_dir_rotates_logs_clears_error_and_increments_count(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    run_dir, expected_rev = _seed_crashed_ui_run(runs_dir, "crashed_fam")
    assert expected_rev == 2

    spawned: list[dict[str, Any]] = []
    procs: list[_FakeAliveProc] = []
    next_pid = [42001]

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeAliveProc:
        pid = next_pid[0]
        next_pid[0] += 1
        proc = _FakeAliveProc(pid)
        procs.append(proc)
        spawned.append({"cmd": list(cmd), "kwargs": dict(kwargs)})
        return proc

    mgr = RunManager(runs_dir=runs_dir, datasets_dir=tmp_path / "ds", popen_factory=_fake_popen)
    app = create_app(run_manager=mgr, auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)

    # Pre-resume: crashed, can_resume_checkpoint=True on both summary and liveness, last_error present
    list_resp = client.get("/api/runs", headers=HEADERS)
    assert list_resp.status_code == 200
    summary_before = list_resp.json()["runs"][0]
    assert summary_before["status"] == "crashed"
    assert summary_before["can_resume_checkpoint"] is True

    detail_before = client.get("/api/runs/crashed_fam", headers=HEADERS)
    assert detail_before.status_code == 200
    d_before = detail_before.json()
    assert d_before["run"]["can_resume_checkpoint"] is True
    assert d_before["liveness"]["can_resume_checkpoint"] is True
    assert d_before["liveness"]["last_error"] is not None
    assert "connection reset" in d_before["liveness"]["last_error"]
    assert d_before["liveness"]["exit_code"] == 1

    # Resume with explicit budget overrides
    res = client.post(
        "/api/runs/crashed_fam/resume-checkpoint",
        headers=HEADERS,
        json={"resume_max_turns": 200, "resume_max_tool_calls": 500},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["run_id"] == "crashed_fam"
    assert body["run_dir"] == str(run_dir.resolve())
    assert body["pid"] == 42001
    assert body["resumed_from_rev"] == 2
    assert body["status"] == "live"

    cmd = body["command_preview"]
    assert cmd[0] == sys.executable
    assert cmd.count("--resume") == 1
    assert cmd.count("--ui-trace") == 1
    assert "--resume-max-turns" in cmd
    assert cmd[cmd.index("--resume-max-turns") + 1] == "200"
    assert "--resume-max-tool-calls" in cmd
    assert cmd[cmd.index("--resume-max-tool-calls") + 1] == "500"

    assert len(spawned) == 1
    assert spawned[0]["cmd"] == cmd
    assert spawned[0]["kwargs"]["start_new_session"] is True
    assert spawned[0]["kwargs"]["close_fds"] is True

    # Old logs rotated, new logs fresh & empty, .exit_status.json unlinked, run.pid updated
    rotated_stderr = list(run_dir.glob("subprocess.stderr.prev_*.log"))
    rotated_stdout = list(run_dir.glob("subprocess.stdout.prev_*.log"))
    assert len(rotated_stderr) == 1
    assert "connection reset" in rotated_stderr[0].read_text(encoding="utf-8")
    assert len(rotated_stdout) == 1
    assert "old stdout progress line" in rotated_stdout[0].read_text(encoding="utf-8")
    assert (run_dir / "subprocess.stderr.log").is_file()
    assert (run_dir / "subprocess.stderr.log").stat().st_size == 0
    assert (run_dir / "subprocess.stdout.log").is_file()
    assert (run_dir / "subprocess.stdout.log").stat().st_size == 0
    assert not (run_dir / ".exit_status.json").exists()
    assert (run_dir / "run.pid").read_text(encoding="utf-8").strip() == "42001"

    # .ui_launched.json metadata updated cleanly
    ui_meta = json.loads((run_dir / ".ui_launched.json").read_text(encoding="utf-8"))
    assert ui_meta["pid"] == 42001
    assert ui_meta["resume_count"] == 1
    assert isinstance(ui_meta["resumed_utc"], str) and ui_meta["resumed_utc"].endswith("Z")
    assert ui_meta["created_utc"] == "2026-12-30T09:50:00Z"
    assert ui_meta["command_preview"] == cmd

    # Post-resume inspection: live, last_error cleared, stderr_tail cleared, can_resume_checkpoint=False
    detail_after = client.get("/api/runs/crashed_fam", headers=HEADERS)
    assert detail_after.status_code == 200
    d_after = detail_after.json()
    assert d_after["run"]["status"] == "live"
    assert d_after["run"]["can_resume_checkpoint"] is False
    assert d_after["liveness"]["status"] == "live"
    assert d_after["liveness"]["pid"] == 42001
    assert d_after["liveness"]["pid_alive"] is True
    assert d_after["liveness"]["last_error"] is None
    assert d_after["liveness"]["stderr_tail"] is None
    assert d_after["liveness"]["exit_code"] is None
    assert d_after["liveness"]["can_resume_checkpoint"] is False

    # Simulate a second crash and resume again: --resume / --ui-trace MUST NOT duplicate,
    # old --resume-max-* flags MUST be stripped/replaced, and resume_count MUST become 2!
    procs[0].mark_exited(2)
    (run_dir / "subprocess.stderr.log").write_text("ValueError: boom again\n", encoding="utf-8")
    (run_dir / ".exit_status.json").write_text(
        json.dumps({"pid": 42001, "exit_code": 2, "forced_stop": False}) + "\n",
        encoding="utf-8",
    )

    res2 = client.post(
        "/api/runs/crashed_fam/resume-checkpoint",
        headers=HEADERS,
        json={"resume_max_turns": 350},
    )
    assert res2.status_code == 200
    body2 = res2.json()
    assert body2["pid"] == 42002
    cmd2 = body2["command_preview"]
    assert cmd2.count("--resume") == 1
    assert cmd2.count("--ui-trace") == 1
    assert cmd2.count("--resume-max-turns") == 1
    assert cmd2[cmd2.index("--resume-max-turns") + 1] == "350"
    assert "--resume-max-tool-calls" not in cmd2

    ui_meta2 = json.loads((run_dir / ".ui_launched.json").read_text(encoding="utf-8"))
    assert ui_meta2["resume_count"] == 2
    assert ui_meta2["pid"] == 42002
    assert len(list(run_dir.glob("subprocess.stderr.prev_*.log"))) == 2


# ---------------------------------------------------------------------------
# 2. Resuming a stopped run sanitizes unread inbox tail safely
# ---------------------------------------------------------------------------


def test_resume_stopped_run_strips_unread_stop_and_pause_while_preserving_prefix_and_steering(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "stopped_fam"
    run_dir.mkdir(parents=True)

    # Prefix bytes (0..inbox_offset): already consumed by Run 1, including UTF-8 IPA and an old consumed stop
    prefix_lines = (
        json.dumps(
            {
                "intervention_id": "ui_old_1",
                "timestamp_utc": "2026-12-30T09:51:00Z",
                "source": "web_ui",
                "text": "Consumed note: check *pʼ > f lenition",
                "pause_after_delivery": False,
            },
            ensure_ascii=False,
        )
        + "\n"
        + json.dumps({"action": "stop"})
        + "\n"
    )
    prefix_bytes = prefix_lines.encode("utf-8")
    inbox_offset = len(prefix_bytes)

    # Tail bytes ([inbox_offset:]): unread steering messages mixed with stale stop & pause records
    keep_msg_1 = {
        "intervention_id": "ui_unread_1",
        "timestamp_utc": "2026-12-30T09:55:00Z",
        "source": "web_ui",
        "text": "Focus on *kʷ > p labialization in West clade",
        "pause_after_delivery": False,
    }
    keep_msg_2 = {
        "intervention_id": "ui_unread_2",
        "timestamp_utc": "2026-12-30T09:56:00Z",
        "source": "web_ui",
        "text": "Check whether L03 borrowed 'water'",
        "pause_after_delivery": True,
    }
    tail_lines = (
        json.dumps(keep_msg_1, ensure_ascii=False)
        + "\n"
        + json.dumps({"action": "stop"})
        + "\n"
        + json.dumps({"action": "stop", "force": True})
        + "\n"
        + json.dumps({"action": "pause"})
        + "\n"
        + json.dumps(keep_msg_2, ensure_ascii=False)
        + "\n"
        + "Plain text file-drop steering note\n"
    )
    inbox_path = run_dir / "interventions_inbox.jsonl"
    inbox_path.write_bytes(prefix_bytes + tail_lines.encode("utf-8"))

    ws = FamilyWorkspace(_make_wordlist("stopped_fam"))
    propose_clade(
        ws,
        rationale="test clade",
        proposed_node_id="N01",
        parent_id="Root",
        children=("L01", "L02"),
    )
    rev = _save_cp(ws, run_dir / "checkpoint.json", finalized=False, inbox_offset=inbox_offset)
    assert rev == 1

    dead_pid = 999_992
    (run_dir / "run.pid").write_text(f"{dead_pid}\n", encoding="utf-8")
    (run_dir / ".exit_status.json").write_text(
        json.dumps({"pid": dead_pid, "exit_code": -15, "forced_stop": True}) + "\n",
        encoding="utf-8",
    )
    (run_dir / ".ui_launched.json").write_text(
        json.dumps(
            {
                "launched_by": "cognate_ui",
                "created_utc": "2026-12-30T09:50:00Z",
                "pid": dead_pid,
                "model": "openai/gpt-5",
                "preset": "openai",
                "command_preview": _make_base_command(run_dir, model="openai/gpt-5", preset="openai"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Also write a stale pre-resume session_paused event to ensure resume transitions cleanly to "live"
    (run_dir / "workspace_events.jsonl").write_text(
        json.dumps(
            {
                "event_id": 1,
                "timestamp_utc": "2026-12-30T09:54:00Z",
                "kind": "session_paused",
                "rev": 1,
                "summary": "Session paused",
                "payload_excerpt": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    mgr = RunManager(
        runs_dir=runs_dir,
        datasets_dir=tmp_path / "ds",
        popen_factory=lambda cmd, **kw: _FakeAliveProc(43001),
    )
    app = create_app(run_manager=mgr, auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)

    before = client.get("/api/runs/stopped_fam", headers=HEADERS).json()
    assert before["run"]["status"] == "stopped"
    assert before["run"]["can_resume_checkpoint"] is True
    assert before["liveness"]["can_resume_checkpoint"] is True

    # Empty POST body (no JSON body) should also be accepted cleanly
    res = client.post("/api/runs/stopped_fam/resume-checkpoint", headers=HEADERS)
    assert res.status_code == 200
    assert res.json()["resumed_from_rev"] == 1
    assert res.json()["status"] == "live"

    # Bytes 0..inbox_offset MUST be 100% byte-for-byte untouched!
    sanitized_bytes = inbox_path.read_bytes()
    assert sanitized_bytes[:inbox_offset] == prefix_bytes

    # Verify unread tail dropped stop/pause and retained all human steering messages
    sanitized_tail_text = sanitized_bytes[inbox_offset:].decode("utf-8")
    assert '"action": "stop"' not in sanitized_tail_text
    assert '"action": "pause"' not in sanitized_tail_text
    assert "Focus on *kʷ > p labialization in West clade" in sanitized_tail_text
    assert "Check whether L03 borrowed 'water'" in sanitized_tail_text
    assert "Plain text file-drop steering note" in sanitized_tail_text

    # End-to-end check with real InterventionQueue starting at checkpoint.inbox_offset
    iq = InterventionQueue(inbox_path=inbox_path, initial_inbox_offset=inbox_offset)
    assert iq.stop_requested is False
    assert iq.is_paused is False
    pending_texts = [m.text for m in iq.list_pending()]
    assert pending_texts == [
        "Focus on *kʷ > p labialization in West clade",
        "Check whether L03 borrowed 'water'",
        "Plain text file-drop steering note",
    ]

    # Run status immediately after resume must be "live" (not stuck in stale pre-resume "paused")
    after = client.get("/api/runs/stopped_fam", headers=HEADERS).json()
    assert after["run"]["status"] == "live"
    assert after["liveness"]["status"] == "live"
    assert after["run"]["can_resume_checkpoint"] is False


# ---------------------------------------------------------------------------
# 3. Conflict (409), Missing Checkpoint (404), External Run (400), Validation
# ---------------------------------------------------------------------------


def test_resume_checkpoint_guards_409_404_400_and_auth(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)

    # (a) Live run (current process PID is alive) -> 409 Conflict
    live_dir, _ = _seed_crashed_ui_run(runs_dir, "live_run")
    (live_dir / "run.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    (live_dir / ".exit_status.json").unlink()

    # (b) Paused live run -> 409 Conflict
    paused_dir, _ = _seed_crashed_ui_run(runs_dir, "paused_run")
    (paused_dir / "run.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    (paused_dir / ".exit_status.json").unlink()
    (paused_dir / "workspace_events.jsonl").write_text(
        json.dumps(
            {
                "event_id": 1,
                "timestamp_utc": "2026-12-30T10:01:00Z",
                "kind": "session_paused",
                "rev": 2,
                "summary": "paused",
                "payload_excerpt": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # (c) Waiting (ask_linguist) live run -> 409 Conflict
    waiting_dir, _ = _seed_crashed_ui_run(runs_dir, "waiting_run")
    (waiting_dir / "run.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    (waiting_dir / ".exit_status.json").unlink()
    (waiting_dir / "workspace_events.jsonl").write_text(
        json.dumps(
            {
                "event_id": 1,
                "timestamp_utc": "2026-12-30T10:01:00Z",
                "kind": "ask_linguist_waiting",
                "rev": 2,
                "summary": "waiting",
                "payload_excerpt": {
                    "question_category": "root_polarization_tie",
                    "rationale": "tie",
                    "what_was_checked_already": "checked",
                    "candidate_options": ["A", "B"],
                    "question": "Which root?",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # (d) Finalized run -> 409 Conflict
    fin_dir, _ = _seed_crashed_ui_run(runs_dir, "finalized_run", include_checkpoint=False)
    ws_fin = FamilyWorkspace(_make_wordlist("finalized_run"))
    _save_cp(ws_fin, fin_dir / "checkpoint.json", finalized=True)

    # (e) Crashed UI run with NO checkpoint.json -> 404 Not Found
    _seed_crashed_ui_run(runs_dir, "no_cp_run", include_checkpoint=False)

    # (f) External CLI crashed run with checkpoint.json but NO .ui_launched.json -> 400 Bad Request
    _seed_crashed_ui_run(runs_dir, "external_cli_run", include_checkpoint=True, include_ui_meta=False)

    # (g) Crashed UI run with invalid command_preview -> 400 Bad Request
    bad_meta_dir, _ = _seed_crashed_ui_run(runs_dir, "bad_meta_run")
    meta = json.loads((bad_meta_dir / ".ui_launched.json").read_text(encoding="utf-8"))
    meta["command_preview"] = ["only_one_arg"]
    (bad_meta_dir / ".ui_launched.json").write_text(json.dumps(meta), encoding="utf-8")

    spawn_calls: list[Any] = []
    mgr = RunManager(
        runs_dir=runs_dir,
        datasets_dir=tmp_path / "ds",
        popen_factory=lambda *a, **kw: spawn_calls.append((a, kw)) or _FakeAliveProc(999),
    )
    app = create_app(run_manager=mgr, auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)

    # Unauthenticated request -> 401
    assert client.post("/api/runs/live_run/resume-checkpoint").status_code == 401

    # None of these runs should report can_resume_checkpoint=True
    for rid in (
        "live_run",
        "paused_run",
        "waiting_run",
        "finalized_run",
        "no_cp_run",
        "external_cli_run",
        "bad_meta_run",
    ):
        d = client.get(f"/api/runs/{rid}", headers=HEADERS).json()
        assert d["run"]["can_resume_checkpoint"] is False, f"Expected can_resume_checkpoint=False for {rid}"
        assert d["liveness"]["can_resume_checkpoint"] is False

    # 409 Conflict on live, paused, waiting, finalized
    for rid in ("live_run", "paused_run", "waiting_run", "finalized_run"):
        r = client.post(f"/api/runs/{rid}/resume-checkpoint", headers=HEADERS, json={})
        assert r.status_code == 409, f"Expected 409 for {rid}, got {r.status_code}: {r.text}"

    # 404 on missing checkpoint.json and nonexistent run_id
    r_nocp = client.post("/api/runs/no_cp_run/resume-checkpoint", headers=HEADERS, json={})
    assert r_nocp.status_code == 404
    r_missing = client.post("/api/runs/does_not_exist/resume-checkpoint", headers=HEADERS, json={})
    assert r_missing.status_code == 404

    # 400 on external run without .ui_launched.json and invalid command_preview
    r_ext = client.post("/api/runs/external_cli_run/resume-checkpoint", headers=HEADERS, json={})
    assert r_ext.status_code == 400
    assert "UI-launched" in r_ext.json()["detail"]

    r_bad = client.post("/api/runs/bad_meta_run/resume-checkpoint", headers=HEADERS, json={})
    assert r_bad.status_code == 400

    # 422 on invalid resume_max_turns (< 1) or unknown extra field
    crashed_dir, _ = _seed_crashed_ui_run(runs_dir, "validation_run")
    assert crashed_dir.is_dir()
    assert (
        client.post(
            "/api/runs/validation_run/resume-checkpoint",
            headers=HEADERS,
            json={"resume_max_turns": 0},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/runs/validation_run/resume-checkpoint",
            headers=HEADERS,
            json={"unknown_field": True},
        ).status_code
        == 422
    )

    # Zero subprocesses should have been spawned by any failed request!
    assert spawn_calls == []


# ---------------------------------------------------------------------------
# 4. Ephemeral api_key injected strictly in child env, absent from disk & preview
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("preset", "model", "expected_env_var", "expect_api_key_env_flag"),
    [
        ("anthropic", "anthropic/claude-sonnet-4-5", "ANTHROPIC_API_KEY", False),
        ("gemini", "gemini/gemini-2.5-pro", "GEMINI_API_KEY", False),
        ("openai", "openai/gpt-5", "OPENAI_API_KEY", False),
        ("lm-studio", "qwen3-32b", "LM_STUDIO_API_KEY", True),
        (None, "gemini/gemini-2.5-pro", "GEMINI_API_KEY", True),
    ],
)
def test_resume_ephemeral_api_key_only_in_child_env_never_on_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    preset: str | None,
    model: str,
    expected_env_var: str,
    expect_api_key_env_flag: bool,
) -> None:
    monkeypatch.delenv(expected_env_var, raising=False)
    runs_dir = tmp_path / "runs"
    run_dir, _ = _seed_crashed_ui_run(
        runs_dir, "secret_resume_run", preset=preset, model=model
    )
    secret = "sk-ephemeral-resume-secret-do-not-persist-xyz987"
    captured: list[dict[str, Any]] = []

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeAliveProc:
        captured.append({"cmd": list(cmd), "env": dict(kwargs.get("env") or {})})
        return _FakeAliveProc(44001)

    mgr = RunManager(runs_dir=runs_dir, datasets_dir=tmp_path / "ds", popen_factory=_fake_popen)
    app = create_app(run_manager=mgr, auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)

    res = client.post(
        "/api/runs/secret_resume_run/resume-checkpoint",
        headers=HEADERS,
        json={"api_key": f"  {secret}  "},
    )
    assert res.status_code == 200
    assert secret not in res.text
    cmd = res.json()["command_preview"]
    assert all(secret not in arg for arg in cmd)

    if expect_api_key_env_flag:
        assert "--api-key-env" in cmd
        assert cmd[cmd.index("--api-key-env") + 1] == expected_env_var
    else:
        assert "--api-key-env" not in cmd

    # Secret MUST be present strictly in child env under expected_env_var, NOT in server os.environ
    assert len(captured) == 1
    assert captured[0]["env"].get(expected_env_var) == secret
    assert os.environ.get(expected_env_var) != secret

    # Secret MUST NOT exist in any file inside run_dir!
    for file_path in run_dir.rglob("*"):
        if file_path.is_file():
            content = file_path.read_bytes()
            assert secret.encode("utf-8") not in content, f"Secret leaked into {file_path}"


# ---------------------------------------------------------------------------
# 5. Real subprocess daemon reaper + sync def threadpool route check
# ---------------------------------------------------------------------------


def test_resume_route_runs_in_threadpool_and_reaps_real_child_process(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    run_dir, _ = _seed_crashed_ui_run(runs_dir, "real_reap_run")

    # Point saved command_preview at a tiny self-exiting python one-liner that
    # ignores the appended --resume / --ui-trace flags via trailing script args
    meta = json.loads((run_dir / ".ui_launched.json").read_text(encoding="utf-8"))
    meta["command_preview"] = [
        sys.executable,
        "-c",
        "import sys, time; time.sleep(0.05); sys.stderr.write('RuntimeError: resumed child failed\\n'); sys.exit(3)",
    ]
    (run_dir / ".ui_launched.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    mgr = RunManager(runs_dir=runs_dir, datasets_dir=tmp_path / "ds")
    app = create_app(run_manager=mgr, auth_token=TOKEN)

    # Confirm POST /api/runs/{run_id}/resume-checkpoint is a sync def threadpool route
    route = next(
        r
        for r in app.routes
        if getattr(r, "path", None) == "/api/runs/{run_id}/resume-checkpoint"
    )
    assert not inspect.iscoroutinefunction(route.endpoint)

    client = TestClient(app, base_url=BASE_URL)
    res = client.post("/api/runs/real_reap_run/resume-checkpoint", headers=HEADERS, json={})
    assert res.status_code == 200
    resumed_pid = res.json()["pid"]
    assert resumed_pid > 0

    # Wait up to 3s for the real child to exit and daemon reaper thread to record .exit_status.json
    deadline = time.monotonic() + 3.0
    detail_json: dict[str, Any] = {}
    while time.monotonic() < deadline:
        detail_json = client.get("/api/runs/real_reap_run", headers=HEADERS).json()
        if (
            detail_json["liveness"]["status"] == "crashed"
            and detail_json["liveness"]["exit_code"] == 3
        ):
            break
        time.sleep(0.05)

    assert detail_json["liveness"]["pid"] == resumed_pid
    assert detail_json["liveness"]["pid_alive"] is False
    assert detail_json["liveness"]["status"] == "crashed"
    assert detail_json["liveness"]["exit_code"] == 3
    assert detail_json["liveness"]["can_resume_checkpoint"] is True
    assert detail_json["liveness"]["last_error"] is not None
    assert "resumed child failed" in detail_json["liveness"]["last_error"]

    # Confirm .exit_status.json has the new PID and exit code 3
    es = json.loads((run_dir / ".exit_status.json").read_text(encoding="utf-8"))
    assert es["pid"] == resumed_pid
    assert es["exit_code"] == 3
    assert es["forced_stop"] is False
