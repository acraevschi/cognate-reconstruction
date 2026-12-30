"""M1 tests: security (auth token, HttpOnly cookie, Host/Origin validation, symlink/path 403),
external run Read-Only 403 lock + session-only unlock + inbox_offset acknowledgement warning,
detached subprocess launcher, queue edit/cancel + 409 Conflict, and 4-view hierarchical API."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from cognate_reconstruction.hitl.events import WorkspaceEventBus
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
from cognate_reconstruction.ui.server import AUTH_COOKIE_NAME, create_app
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import propose_clade

BASE_URL = "http://127.0.0.1:8765"
TOKEN = "test-sec-token-0123456789abcdef0123456789"


def _build_wordlist(dataset_id: str = "sec_fam") -> WordlistInput:
    taxa = tuple(TaxonSpec(taxon_id=f"L0{i}", origin="attested") for i in range(1, 5))
    concepts = tuple(f"C{c:02d}" for c in range(1, 11))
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


def _write_run_checkpoint(
    run_dir: Path,
    ws: FamilyWorkspace,
    *,
    finalized: bool = False,
    inbox_offset: int = 0,
) -> None:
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
        run_id="run-sec",
        input_sha256="a" * 64,
        configuration_sha256="b" * 64,
        normalized_tree_sha256="c" * 64,
        workspace_session=sess,
    )
    CheckpointStore(run_dir / "checkpoint.json").save(cp)


# ---------------------------------------------------------------------------
# 1. Auth Token, HttpOnly SameSite=Strict Cookie, Host & Origin Validation
# ---------------------------------------------------------------------------


def test_security_auth_token_cookie_host_and_origin(tmp_path: Path) -> None:
    app = create_app(
        runs_dir=tmp_path / "runs",
        datasets_dir=tmp_path / "datasets",
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)

    # /api/health is accessible on loopback
    assert client.get("/api/health").status_code == 200

    # Unauthenticated API request -> 401
    assert client.get("/api/runs").status_code == 401
    assert client.get("/api/runs", headers={"X-Workbench-Token": "wrong"}).status_code == 401

    # Valid header token -> 200
    assert client.get("/api/runs", headers={"X-Workbench-Token": TOKEN}).status_code == 200

    # ?token= on / redirects stripping token and sets HttpOnly; SameSite=Strict cookie
    boot = client.get(f"/?token={TOKEN}", follow_redirects=False)
    assert boot.status_code == 302
    assert boot.headers["location"] == "/"
    set_cookie = boot.headers["set-cookie"]
    assert f"{AUTH_COOKIE_NAME}={TOKEN}" in set_cookie
    assert "httponly" in set_cookie.lower()
    assert "samesite=strict" in set_cookie.lower()

    # Cookie now authenticates API calls cleanly
    assert client.get("/api/runs").status_code == 200

    # Invalid ?token= on / -> 401
    bad_boot = TestClient(app, base_url=BASE_URL).get("/?token=invalid", follow_redirects=False)
    assert bad_boot.status_code == 401

    # Host DNS-rebinding rejection -> 403
    evil_host = TestClient(app, base_url="http://evil.example:8765")
    assert evil_host.get("/api/health").status_code == 403

    # Cross-origin Origin header rejection -> 403
    evil_origin = client.get(
        "/api/runs",
        headers={"X-Workbench-Token": TOKEN, "Origin": "https://evil.example"},
    )
    assert evil_origin.status_code == 403

    # Loopback Origin header accepted -> 200
    ok_origin = client.get(
        "/api/runs",
        headers={"X-Workbench-Token": TOKEN, "Origin": "http://localhost:5173"},
    )
    assert ok_origin.status_code == 200


# ---------------------------------------------------------------------------
# 2. Strict Symlink-Resolved Path Allow-Listing & Artifact Guards (403)
# ---------------------------------------------------------------------------


def test_path_traversal_and_symlink_escape_rejected_403(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    datasets_dir = tmp_path / "datasets"
    outside_dir = tmp_path / "secret_outside"
    runs_dir.mkdir()
    datasets_dir.mkdir()
    outside_dir.mkdir()
    secret_file = outside_dir / "secret.json"
    secret_file.write_text('{"secret": true}', encoding="utf-8")

    # Symlink inside datasets_dir escaping to outside_dir
    ds_symlink = datasets_dir / "escape_link.json"
    ds_symlink.symlink_to(secret_file)

    # Symlink inside runs_dir escaping to outside_dir
    run_symlink = runs_dir / "escape_run"
    run_symlink.symlink_to(outside_dir)

    # Valid run with an escaping artifact symlink
    good_run = runs_dir / "good_run"
    good_run.mkdir()
    ws = FamilyWorkspace(_build_wordlist())
    _write_run_checkpoint(good_run, ws, finalized=True)
    (good_run / "run_summary.json").symlink_to(secret_file)

    app = create_app(
        runs_dir=runs_dir,
        datasets_dir=datasets_dir,
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)
    headers = {"X-Workbench-Token": TOKEN}

    # Dataset inspect outside datasets_dir -> 403
    assert (
        client.post(
            "/api/datasets/inspect",
            headers=headers,
            json={"dataset_path": str(secret_file)},
        ).status_code
        == 403
    )
    # Symlink escaping datasets_dir -> 403
    assert (
        client.post(
            "/api/datasets/inspect",
            headers=headers,
            json={"dataset_path": str(ds_symlink)},
        ).status_code
        == 403
    )
    # Symlink escaping runs_dir -> 403
    assert client.get("/api/runs/escape_run", headers=headers).status_code == 403
    # Non-allowlisted artifact (checkpoint.json) -> 403
    assert (
        client.get("/api/runs/good_run/artifacts/checkpoint.json", headers=headers).status_code
        == 403
    )
    # Path traversal in artifact name -> 403
    assert (
        client.get("/api/runs/good_run/artifacts/..%2Fsecret.json", headers=headers).status_code
        == 403
    )
    # Allowlisted artifact that is a symlink escaping run_dir -> 403
    assert (
        client.get("/api/runs/good_run/artifacts/run_summary.json", headers=headers).status_code
        == 403
    )
    # Dynamic tree.nwk export works -> 200
    nwk_resp = client.get("/api/runs/good_run/artifacts/tree.nwk", headers=headers)
    assert nwk_resp.status_code == 200
    assert nwk_resp.text.strip().endswith("Root;")


# ---------------------------------------------------------------------------
# 3. External Run Read-Only 403 Lock, Session-Only Unlock & Inbox-Ack Warning
# ---------------------------------------------------------------------------


def test_external_run_readonly_lock_session_unlock_and_inbox_ack_warning(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    ext_run = runs_dir / "external_live_cli"
    ext_run.mkdir(parents=True)
    ws = FamilyWorkspace(_build_wordlist())
    _write_run_checkpoint(ext_run, ws, finalized=False, inbox_offset=0)
    # Mark PID alive using current test process PID (NO .ui_launched.json -> external!)
    (ext_run / "checkpoint.requests.jsonl").write_text(
        json.dumps({"event": "journal_opened", "pid": os.getpid()}) + "\n",
        encoding="utf-8",
    )
    bus = WorkspaceEventBus(jsonl_path=ext_run / "workspace_events.jsonl")
    bus.publish(ws.emit_event("session_started", summary="External CLI started", board=ws.render_working_board()))

    app = create_app(
        runs_dir=runs_dir,
        datasets_dir=tmp_path / "datasets",
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)
    headers = {"X-Workbench-Token": TOKEN}

    detail = client.get("/api/runs/external_live_cli", headers=headers).json()
    assert detail["run"]["kind"] == "external"
    assert detail["run"]["is_external"] is True
    assert detail["run"]["read_only"] is True
    assert detail["run"]["status"] == "live"

    # ALL write endpoints MUST return 403 and NEVER create interventions_inbox.jsonl
    assert (
        client.post(
            "/api/runs/external_live_cli/interventions",
            headers=headers,
            json={"text": "Steer attempt"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/runs/external_live_cli/focus",
            headers=headers,
            json={"node_ids": ["L01"]},
        ).status_code
        == 403
    )
    assert client.post("/api/runs/external_live_cli/pause", headers=headers).status_code == 403
    assert client.post("/api/runs/external_live_cli/resume", headers=headers).status_code == 403
    assert client.post("/api/runs/external_live_cli/stop", headers=headers).status_code == 403
    assert (
        client.post(
            "/api/runs/external_live_cli/ask-linguist-answer",
            headers=headers,
            json={"text": "Option 1"},
        ).status_code
        == 403
    )
    assert not (ext_run / "interventions_inbox.jsonl").exists()

    # Session-only unlock -> returns exact inbox path + warning
    unlock = client.post(
        "/api/runs/external_live_cli/unlock-steering",
        headers=headers,
        json={"acknowledged_blind_warning": True},
    )
    assert unlock.status_code == 200
    assert unlock.json()["steering_unlocked"] is True
    assert unlock.json()["inbox_path"].endswith("interventions_inbox.jsonl")
    assert "Blind Benchmark Warning" in unlock.json()["warning"]

    # Now steering writes cleanly
    post_res = client.post(
        "/api/runs/external_live_cli/interventions",
        headers=headers,
        json={"text": "Check labial reflexes"},
    )
    assert post_res.status_code == 201
    assert (ext_run / "interventions_inbox.jsonl").is_file()

    # Simulate checkpoint progressing past a turn boundary WITHOUT advancing inbox_offset (0 < inbox_size)
    time.sleep(0.25)
    _write_run_checkpoint(ext_run, ws, finalized=False, inbox_offset=0)
    detail_after = client.get("/api/runs/external_live_cli", headers=headers).json()
    assert detail_after["liveness"]["inbox_size_bytes"] > 0
    assert detail_after["liveness"]["checkpoint_inbox_offset"] == 0
    assert detail_after["liveness"]["inbox_unacknowledged"] is True

    # Simulate server restart -> new create_app MUST restore 403 lock (never persisted!)
    restarted_app = create_app(
        runs_dir=runs_dir,
        datasets_dir=tmp_path / "datasets",
        auth_token=TOKEN,
    )
    restarted_client = TestClient(restarted_app, base_url=BASE_URL)
    assert (
        restarted_client.post(
            "/api/runs/external_live_cli/pause", headers=headers
        ).status_code
        == 403
    )


# ---------------------------------------------------------------------------
# 4. Detached Subprocess Launch, Queue Edit/Cancel/409 & Hierarchical 4-Views
# ---------------------------------------------------------------------------


def test_detached_subprocess_launch_and_intervention_edit_cancel_409(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    ds_dir = tmp_path / "datasets"
    runs_dir.mkdir()
    ds_dir.mkdir()

    wl_file = ds_dir / "mini.json"
    wl_file.write_text(_build_wordlist().model_dump_json(indent=2), encoding="utf-8")

    spawned: list[dict[str, Any]] = []

    class _FakeProc:
        pid = os.getpid()

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        spawned.append({"cmd": cmd, "kwargs": kwargs})
        return _FakeProc()

    mgr = RunManager(
        runs_dir=runs_dir,
        datasets_dir=ds_dir,
        popen_factory=_fake_popen,
    )
    app = create_app(run_manager=mgr, auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)
    headers = {"X-Workbench-Token": TOKEN}

    create_resp = client.post(
        "/api/runs",
        headers=headers,
        json={
            "dataset_path": str(wl_file),
            "run_name": "ui_test_run",
            "model": "openai/gpt-5",
            "max_turns": 80,
            "max_cost_usd": 2.5,
            "enable_ask_linguist": True,
            "initial_prior_text": "L01 and L02 likely form a northern clade.",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    run_id = created["run_id"]
    run_dir = Path(created["run_dir"])

    # Verify detached subprocess contract
    assert len(spawned) == 1
    cmd = spawned[0]["cmd"]
    assert spawned[0]["kwargs"]["start_new_session"] is True
    assert "--mode" in cmd and "blind-workspace" in cmd
    assert "--ui-trace" in cmd
    assert "--max-total-cost-usd" in cmd and "2.5" in cmd
    assert "--max-turns" in cmd and "80" in cmd
    assert (run_dir / "run.pid").read_text().strip() == str(os.getpid())

    # Verify InitialPromptPriors materialized with source_label="web_ui"
    mat_wl = WordlistInput.model_validate_json((run_dir / "input_wordlist.json").read_text())
    assert mat_wl.prompt_priors is not None
    assert mat_wl.prompt_priors.source_label == "web_ui"
    assert "northern clade" in mat_wl.prompt_priors.free_text

    # Enqueue -> Edit -> Cancel -> 409 on double-cancel
    enq = client.post(
        f"/api/runs/{run_id}/interventions",
        headers=headers,
        json={"text": "First hint", "pause_after_delivery": False},
    )
    assert enq.status_code == 201
    msg_id = enq.json()["intervention"]["intervention_id"]

    ed = client.patch(
        f"/api/runs/{run_id}/interventions/{msg_id}",
        headers=headers,
        json={"text": "Revised hint", "pause_after_delivery": True},
    )
    assert ed.status_code == 200
    assert ed.json()["intervention"]["text"] == "Revised hint"
    assert ed.json()["intervention"]["pause_after_delivery"] is True

    detail = client.get(f"/api/runs/{run_id}", headers=headers).json()
    assert len(detail["queued_interventions"]) == 1
    assert detail["queued_interventions"][0]["text"] == "Revised hint"

    canc = client.delete(
        f"/api/runs/{run_id}/interventions/{msg_id}", headers=headers
    )
    assert canc.status_code == 200
    assert canc.json()["intervention"]["status"] == "cancelled"

    # Editing or cancelling already-cancelled/drained item returns 409 Conflict!
    assert (
        client.patch(
            f"/api/runs/{run_id}/interventions/{msg_id}",
            headers=headers,
            json={"text": "Too late"},
        ).status_code
        == 409
    )

    # Enqueue another message, simulate delivery in workspace_events.jsonl, then verify 409 Conflict!
    enq2 = client.post(
        f"/api/runs/{run_id}/interventions",
        headers=headers,
        json={"text": "Will drain soon"},
    ).json()
    msg_id_2 = enq2["intervention"]["intervention_id"]
    ws = FamilyWorkspace(mat_wl)
    bus = WorkspaceEventBus(jsonl_path=run_dir / "workspace_events.jsonl")
    bus.publish(
        ws.emit_event(
            "human_intervention_injected",
            summary="Delivered",
            payload_excerpt={"intervention_id": msg_id_2, "text": "Will drain soon", "source": "web_ui"},
        )
    )
    assert (
        client.delete(
            f"/api/runs/{run_id}/interventions/{msg_id_2}", headers=headers
        ).status_code
        == 409
    )

    # Focus shift, pause, resume, ask_linguist_answer, stop all write cleanly to inbox
    assert (
        client.post(
            f"/api/runs/{run_id}/focus",
            headers=headers,
            json={"node_ids": ["L01", "L02"]},
        ).status_code
        == 200
    )
    assert client.post(f"/api/runs/{run_id}/pause", headers=headers).status_code == 200
    assert client.post(f"/api/runs/{run_id}/resume", headers=headers).status_code == 200
    assert (
        client.post(
            f"/api/runs/{run_id}/ask-linguist-answer",
            headers=headers,
            json={"text": "Option A", "selected_option_index": 0},
        ).status_code
        == 200
    )
    assert client.post(f"/api/runs/{run_id}/stop", headers=headers).status_code == 200


def test_hierarchical_4_view_api_and_wordlist_endpoint(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    hier_dir = runs_dir / "macro_run"
    (hier_dir / "subsessions" / "s1").mkdir(parents=True)
    (hier_dir / "stage3").mkdir(parents=True)

    wl = _build_wordlist("macro_fam")
    ws_s1 = FamilyWorkspace(wl)
    ws_s3 = FamilyWorkspace(wl)
    ws_stitched = FamilyWorkspace(wl)
    propose_clade(
        ws_stitched,
        rationale="Clade N01 in stitched tree.",
        proposed_node_id="N01",
        parent_id="Root",
        children=("L01", "L02"),
    )

    _write_run_checkpoint(hier_dir / "subsessions" / "s1", ws_s1, finalized=True)
    _write_run_checkpoint(hier_dir / "stage3", ws_s3, finalized=True)
    _write_run_checkpoint(hier_dir, ws_stitched, finalized=True)
    (hier_dir / "triage_manifest.json").write_text(
        json.dumps(
            {
                "rationale": "Stage-1 macro partition across test taxa.",
                "schema_version": "macro-triage-partition-v1",
                "dataset_id": "macro_fam",
                "hierarchical_threshold": 15,
                "fat_clades": [
                    {
                        "rationale": "Cohesive test clade s1.",
                        "clade_id": "Proto_Clade_1",
                        "subsession_id": "s1",
                        "member_taxon_ids": ["L01", "L02"],
                    }
                ],
                "untouched_isolates": ["L03", "L04"],
            }
        ),
        encoding="utf-8",
    )

    app = create_app(
        runs_dir=runs_dir,
        datasets_dir=tmp_path / "datasets",
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)
    headers = {"X-Workbench-Token": TOKEN}

    detail = client.get("/api/runs/macro_run", headers=headers).json()
    assert detail["hierarchical"]["is_hierarchical"] is True
    assert len(detail["hierarchical"]["views"]) == 4
    assert [v["stage"] for v in detail["hierarchical"]["views"]] == [
        "stage1",
        "stage2",
        "stage3",
        "stitched",
    ]
    assert len(detail["hierarchical"]["subsessions"]) == 1

    # Stage 2, Stage 3, and Stitched snapshots resolve independently!
    s2 = client.get(
        "/api/runs/macro_run/snapshot?stage=stage2&subsession=s1", headers=headers
    ).json()
    s3 = client.get(
        "/api/runs/macro_run/snapshot?stage=stage3", headers=headers
    ).json()
    stitched = client.get(
        "/api/runs/macro_run/snapshot?stage=stitched", headers=headers
    ).json()
    assert s2["watermark"]["stage"] == "stage2"
    assert s2["watermark"]["subsession_id"] == "s1"
    assert s3["watermark"]["stage"] == "stage3"
    assert stitched["watermark"]["rev"] == 1
    assert "N01" in stitched["snapshot"]["nodes"]

    # Wordlist endpoint returns attested forms cleanly
    wl_resp = client.get("/api/runs/macro_run/wordlist", headers=headers).json()
    assert wl_resp["dataset_id"] == "macro_fam"
    assert len(wl_resp["taxa"]) == 4
    assert len(wl_resp["forms"]) == 40


def test_legacy_run_detection_explicit_run_session_and_partial_priors_launch(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    ds_dir = tmp_path / "datasets"
    explicit_run = tmp_path / "attached_run"
    runs_dir.mkdir()
    ds_dir.mkdir()
    explicit_run.mkdir()

    # Legacy fixed-tree run (events.jsonl only, no workspace_events.jsonl)
    legacy_dir = runs_dir / "old_fixed_tree"
    legacy_dir.mkdir()
    (legacy_dir / "events.jsonl").write_text('{"kind": "node_started"}\n', encoding="utf-8")

    # Explicit attached --run directory outside runs_dir
    ws = FamilyWorkspace(_build_wordlist("attached_fam"))
    _write_run_checkpoint(explicit_run, ws, finalized=True)

    wl_file = ds_dir / "priors_test.json"
    wl_file.write_text(_build_wordlist("priors_fam").model_dump_json(indent=2), encoding="utf-8")

    class _FakeProc:
        pid = os.getpid()

    mgr = RunManager(
        runs_dir=runs_dir,
        explicit_runs=(explicit_run,),
        datasets_dir=ds_dir,
        popen_factory=lambda cmd, **kw: _FakeProc(),
    )
    app = create_app(run_manager=mgr, auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)
    headers = {"X-Workbench-Token": TOKEN}

    sess = client.get("/api/session", headers=headers).json()
    assert sess["authenticated"] is True
    assert sess["default_run_id"] == "attached_run"
    assert "attached_run" in sess["explicit_run_ids"]

    run_list = client.get("/api/runs", headers=headers).json()["runs"]
    by_id = {r["run_id"]: r for r in run_list}
    assert by_id["old_fixed_tree"]["kind"] == "legacy"
    assert by_id["old_fixed_tree"]["status"] == "legacy"
    assert by_id["old_fixed_tree"]["read_only"] is True
    assert by_id["attached_run"]["kind"] == "historical"

    # Launch with PartialStructuredPriors (JSON lists -> strict tuple/frozenset validation!)
    res = client.post(
        "/api/runs",
        headers=headers,
        json={
            "dataset_path": str(wl_file),
            "run_name": "with_priors",
            "model": "openai/gpt-5",
            "partial_priors": {
                "initial_tree_newick": "((L01,L02),(L03,L04));",
                "known_loan_form_ids": ["f_L01_C01"],
                "cognate_clusters": {"C01": ["f_L01_C01", "f_L02_C01"]},
            },
        },
    )
    assert res.status_code == 201
    mat_path = Path(res.json()["run_dir"]) / "input_wordlist.json"
    mat_wl = WordlistInput.model_validate_json(mat_path.read_text(encoding="utf-8"))
    assert mat_wl.partial_priors is not None
    assert mat_wl.partial_priors.known_loan_form_ids == frozenset({"f_L01_C01"})
    assert mat_wl.partial_priors.initial_tree_newick == "((L01,L02),(L03,L04));"

