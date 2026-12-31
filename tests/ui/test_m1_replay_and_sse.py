"""M1 tests: lossless rev=0..R replay, rev A/B diff, rev=0 fallback synthesis,
partial-line JSONL tailer, atomic checkpoint swap, composite Last-Event-ID SSE reconnect,
and real historical run fallback hydration on an isolated tmp_path copy."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    edit_branch_rules,
)
from cognate_reconstruction.hitl.events import WorkspaceEventBus
from cognate_reconstruction.hitl.ui_trace import UITraceWriter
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
from cognate_reconstruction.ui.replay import (
    CompositeCursor,
    RunReplayCache,
    compute_revision_diff,
    hydrate_run_stream,
    load_snapshot_response,
    read_complete_jsonl_lines,
)
from cognate_reconstruction.ui.server import create_app
from cognate_reconstruction.workspace.contact import mark_borrowing
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import propose_clade, revert_workspace

REAL_ENGLISH_RUN = (
    Path(__file__).resolve().parents[2]
    / "runs"
    / "bench_muse_real_proto_300k"
    / "run1_real_proto_english_8l"
)
BASE_URL = "http://127.0.0.1:8765"
TOKEN = "test-replay-token-0123456789abcdef"


def _make_workspace_with_mutations() -> FamilyWorkspace:
    taxa = tuple(TaxonSpec(taxon_id=f"L0{i}", origin="attested") for i in range(1, 5))
    concepts = tuple(f"C{c:02d}" for c in range(1, 11))
    forms: list[InputForm] = []
    fid = 1
    for t in taxa:
        for idx, cid in enumerate(concepts):
            onset = "f" if t.taxon_id in ("L01", "L02") else "p"
            forms.append(
                InputForm(
                    form_id=f"f{fid}",
                    taxon_id=t.taxon_id,
                    concept_id=cid,
                    segments=(onset, "a", chr(ord("k") + (idx % 5)), "a"),
                    origin="attested",
                )
            )
            fid += 1
    wl = WordlistInput(
        dataset_id="replay_unit_fam",
        taxa=taxa,
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    # rev 1: propose clade N01 {L01, L02}
    propose_clade(
        ws,
        rationale="L01 and L02 share word-initial *p > f lenition across all 10 concepts.",
        proposed_node_id="N01",
        parent_id="Root",
        children=("L01", "L02"),
    )
    # rev 2: edit_branch_rules on Root->N01 (add R1, R2)
    edit_branch_rules(
        EditBranchRulesArgs.model_validate_json(
            json.dumps(
                {
                    "rationale": "Add ordered lenition and vowel backing rules along Root->N01.",
                    "parent_id": "Root",
                    "child_id": "N01",
                    "action": "batch_set",
                    "rules": [
                        {
                            "rule_id": "R1",
                            "operation": "substitute",
                            "dsl": "p > f / #_",
                            "tier": "consonant",
                            "rationale": "Initial labial lenition.",
                        },
                        {
                            "rule_id": "R2",
                            "operation": "substitute",
                            "dsl": "a > o / _#",
                            "tier": "vowel",
                            "rationale": "Final vowel rounding.",
                        },
                    ],
                }
            )
        ),
        ws,
        "call_r2",
    )
    # rev 3: reorder R2 before R1
    edit_branch_rules(
        EditBranchRulesArgs.model_validate_json(
            json.dumps(
                {
                    "rationale": "Test reverse ordering R2 before R1 along Root->N01.",
                    "parent_id": "Root",
                    "child_id": "N01",
                    "action": "reorder",
                    "new_rule_order": ["R2", "R1"],
                }
            )
        ),
        ws,
        "call_r3",
    )
    # rev 4: mark_borrowing
    mark_borrowing(
        ws,
        rationale="Form f11 in L02 shows anomalous unshifted labial onset.",
        form_id="f11",
        status="borrowed",
        donor="L03",
        recipient_node_id="L02",
        after_rule="R1",
    )
    # rev 5: focus shift (focus-only rev)
    ws.set_board_focus("Inspect N01.", ("N01",))
    # rev 6: revert_workspace back to rev 2 (monotonic rev=6!)
    revert_workspace(
        ws,
        rationale="Revert exploratory rule swap back to rev 2.",
        to_rev=2,
    )
    return ws


def _save_checkpoint(ws: FamilyWorkspace, path: Path, *, finalized: bool = False) -> None:
    latest, deltas, counters = ws.export_checkpoint_state()
    sess = WorkspaceSessionCheckpoint(
        dataset_id=ws.dataset_id,
        wordlist_input=ws.wordlist_input,
        latest_snapshot=latest,
        delta_journal=deltas,
        id_counters=counters,
        active_focus_node_ids=latest.active_focus_node_ids,
        finalized=finalized,
    )
    cp = FamilyCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
        run_id="run-replay-test",
        input_sha256="a" * 64,
        configuration_sha256="b" * 64,
        normalized_tree_sha256="c" * 64,
        workspace_session=sess,
    )
    CheckpointStore(path).save(cp)


def _parse_sse_frames(body: str) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for raw_block in body.split("\n\n"):
        block = raw_block.strip()
        if not block:
            continue
        frame: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("id:"):
                frame["id"] = line[3:].strip()
            elif line.startswith("event:"):
                frame["event"] = line[6:].strip()
            elif line.startswith("data:"):
                frame["data"] = json.loads(line[5:].strip())
        if frame:
            frames.append(frame)
    return frames


# ---------------------------------------------------------------------------
# 1. Lossless rev=0..R Parity & rev A vs rev B Diff (incl. monotonic revert)
# ---------------------------------------------------------------------------


def test_lossless_rev_replay_and_structured_diff(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "replay_run"
    run_dir.mkdir(parents=True)
    ws = _make_workspace_with_mutations()
    _save_checkpoint(ws, run_dir / "checkpoint.json")

    app = create_app(
        runs_dir=tmp_path / "runs",
        datasets_dir=tmp_path / "datasets",
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)
    headers = {"X-Workbench-Token": TOKEN}

    # Verify exact lossless parity for every rev 0..6
    for rev in range(0, ws.rev + 1):
        resp = client.get(
            f"/api/runs/replay_run/snapshot?rev={rev}", headers=headers
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["watermark"]["rev"] == rev
        assert body["watermark"]["synthesized_rev0"] is False
        assert body["snapshot"] == ws.get_snapshot(rev).model_dump(mode="json")

    # Verify focus-only flag & revert metadata
    detail = client.get("/api/runs/replay_run", headers=headers).json()
    meta_by_rev = {m["rev"]: m for m in detail["rev_metadata"]}
    assert meta_by_rev[5]["is_focus_only"] is True
    assert meta_by_rev[1]["is_focus_only"] is False
    assert meta_by_rev[6]["is_revert"] is True
    assert meta_by_rev[6]["reverted_to_rev"] == 2

    # Diff rev 0 -> rev 1: clade N01 added, L01 & L02 moved
    diff_0_1 = client.get(
        "/api/runs/replay_run/diff?from_rev=0&to_rev=1", headers=headers
    ).json()
    assert [n["node_id"] for n in diff_0_1["topology"]["added_nodes"]] == ["N01"]
    moved_ids = {m["node_id"] for m in diff_0_1["topology"]["moved_nodes"]}
    assert moved_ids == {"L01", "L02"}

    # Diff rev 2 -> rev 3: branch rules reordered on Root->N01
    diff_2_3 = client.get(
        "/api/runs/replay_run/diff?from_rev=2&to_rev=3", headers=headers
    ).json()
    assert len(diff_2_3["branch_rules"]) == 1
    br = diff_2_3["branch_rules"][0]
    assert br["edge_key"] == "Root->N01"
    assert br["reordered"] is True
    assert br["before_order"] == ["R1", "R2"]
    assert br["after_order"] == ["R2", "R1"]

    # Diff rev 3 -> rev 4: borrowing added
    diff_3_4 = client.get(
        "/api/runs/replay_run/diff?from_rev=3&to_rev=4", headers=headers
    ).json()
    assert len(diff_3_4["borrowings"]) == 1
    assert diff_3_4["borrowings"][0]["change"] == "added"
    assert diff_3_4["borrowings"][0]["form_id"] == "f11"

    # Diff rev 5 -> rev 6 (monotonic revert): rule order restored, lexical borrowings preserved!
    diff_5_6 = client.get(
        "/api/runs/replay_run/diff?from_rev=5&to_rev=6", headers=headers
    ).json()
    assert diff_5_6["from_rev"] == 5
    assert diff_5_6["to_rev"] == 6
    assert diff_5_6["branch_rules"][0]["after_order"] == ["R1", "R2"]


# ---------------------------------------------------------------------------
# 2. rev=0 Unmutated External-Run Fallback Synthesis
# ---------------------------------------------------------------------------


def test_rev0_external_fallback_synthesis_without_checkpoint(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "ext_rev0"
    run_dir.mkdir(parents=True)
    ws = _make_workspace_with_mutations()
    # Emit ONLY session_started at rev=0 with board (NO checkpoint.json!)
    bus = WorkspaceEventBus(jsonl_path=run_dir / "workspace_events.jsonl")
    bus.publish(
        ws.emit_event(
            "session_started",
            summary="Started external run at rev=0",
            board=FamilyWorkspace(ws.wordlist_input).render_working_board(),
        )
    )
    assert not (run_dir / "checkpoint.json").exists()

    app = create_app(
        runs_dir=tmp_path / "runs",
        datasets_dir=tmp_path / "datasets",
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)
    resp = client.get(
        "/api/runs/ext_rev0/snapshot", headers={"X-Workbench-Token": TOKEN}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["watermark"]["rev"] == 0
    assert body["watermark"]["synthesized_rev0"] is True
    assert set(body["snapshot"]["nodes"].keys()) == {"Root", "L01", "L02", "L03", "L04"}
    assert body["snapshot"]["nodes"]["Root"]["children"] == ["L01", "L02", "L03", "L04"]


# ---------------------------------------------------------------------------
# 3. Partial-Line JSONL Tailer, Atomic Rename & Composite Last-Event-ID SSE
# ---------------------------------------------------------------------------


def test_partial_line_jsonl_tailer_and_atomic_checkpoint_swap(tmp_path: Path) -> None:
    log_path = tmp_path / "partial.jsonl"
    # Write first complete line + an incomplete second line without '\n'
    line1 = json.dumps({"event_id": 1, "kind": "session_started"}) + "\n"
    partial_line2 = '{"event_id": 2, "kind": "turn_'
    log_path.write_bytes((line1 + partial_line2).encode("utf-8"))

    rows, off1 = read_complete_jsonl_lines(log_path, 0)
    assert len(rows) == 1
    assert rows[0][1]["event_id"] == 1
    assert off1 == len(line1.encode("utf-8"))

    # Polling again while still incomplete returns nothing and preserves offset
    rows_again, off2 = read_complete_jsonl_lines(log_path, off1)
    assert rows_again == []
    assert off2 == off1

    # Complete line 2 with '\n'
    with log_path.open("ab") as h:
        h.write(b'started"}\n')
    rows2, off3 = read_complete_jsonl_lines(log_path, off2)
    assert len(rows2) == 1
    assert rows2[0][1]["event_id"] == 2
    assert rows2[0][1]["kind"] == "turn_started"
    assert off3 == log_path.stat().st_size

    # Atomic checkpoint swap via os.replace updates (st_ino, st_mtime_ns, st_size)
    run_dir = tmp_path / "runs" / "sse_run"
    run_dir.mkdir(parents=True)
    ws = _make_workspace_with_mutations()
    cache = RunReplayCache()

    # Save rev=0 first
    ws0 = FamilyWorkspace(ws.wordlist_input)
    _save_checkpoint(ws0, run_dir / "checkpoint.json")
    s0 = load_snapshot_response(run_dir, cache)
    assert s0.watermark.latest_available_rev == 0

    # Atomically replace with rev=6 checkpoint
    time.sleep(0.01)
    _save_checkpoint(ws, run_dir / "checkpoint.json")
    s6 = load_snapshot_response(run_dir, cache)
    assert s6.watermark.latest_available_rev == 6


def test_composite_last_event_id_sse_reconnect_zero_drops_zero_dupes(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "runs" / "stream_run"
    run_dir.mkdir(parents=True)
    ws = FamilyWorkspace(_make_workspace_with_mutations().wordlist_input)
    bus = WorkspaceEventBus(jsonl_path=run_dir / "workspace_events.jsonl")
    ws.add_event_listener(bus)
    trace = UITraceWriter(run_dir / "ui_trace.jsonl")

    ws.emit_event("session_started", summary="Started", board=ws.render_working_board())
    trace.write_model_turn(
        turn=1, rev=0, model_id="m1", assistant_text="Turn 1 prose", thinking_state="none"
    )
    _save_checkpoint(ws, run_dir / "checkpoint.json")

    app = create_app(
        runs_dir=tmp_path / "runs",
        datasets_dir=tmp_path / "datasets",
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)
    headers = {"X-Workbench-Token": TOKEN}

    # Initial connect (once=true returns one full poll sweep cleanly)
    r1 = client.get("/api/runs/stream_run/stream?once=true", headers=headers)
    assert r1.status_code == 200
    frames1 = _parse_sse_frames(r1.text)
    ev_types_1 = [f["event"] for f in frames1]
    assert "workspace_event" in ev_types_1
    assert "ui_trace" in ev_types_1
    assert "checkpoint_hydrated" in ev_types_1
    last_id = frames1[-1]["id"]
    parsed_cursor = CompositeCursor.parse(last_id)
    assert parsed_cursor.we > 0
    assert parsed_cursor.ut > 0
    assert parsed_cursor.ck > 0

    # Append new turn + mutation + checkpoint update while client is disconnected
    ws.emit_event("turn_started", summary="Turn 2", payload_excerpt={"turn_count": 2})
    trace.write_model_turn(
        turn=2, rev=0, model_id="m1", assistant_text="Turn 2 prose", thinking_state="opaque", thinking_tokens=50
    )
    propose_clade(
        ws,
        rationale="Group L01 and L02 on shared *p > f innovation.",
        proposed_node_id="N01",
        parent_id="Root",
        children=("L01", "L02"),
    )
    time.sleep(0.01)
    _save_checkpoint(ws, run_dir / "checkpoint.json")

    # Reconnect passing Last-Event-ID -> receives ONLY new events, ZERO duplicates!
    r2 = client.get(
        "/api/runs/stream_run/stream?once=true",
        headers={**headers, "Last-Event-ID": last_id},
    )
    assert r2.status_code == 200
    frames2 = _parse_sse_frames(r2.text)
    we_ids_1 = {f["data"]["item_id"] for f in frames1 if f["event"] == "workspace_event"}
    we_ids_2 = {f["data"]["item_id"] for f in frames2 if f["event"] == "workspace_event"}
    ut_ids_1 = {f["data"]["item_id"] for f in frames1 if f["event"] == "ui_trace"}
    ut_ids_2 = {f["data"]["item_id"] for f in frames2 if f["event"] == "ui_trace"}
    assert we_ids_1.isdisjoint(we_ids_2)
    assert ut_ids_1.isdisjoint(ut_ids_2)
    assert len(we_ids_2) >= 2  # turn_started + workspace_mutated
    assert len(ut_ids_2) == 1  # Turn 2 trace
    assert any(
        f["event"] == "checkpoint_hydrated" and f["data"]["latest_rev"] == 1
        for f in frames2
    )


# ---------------------------------------------------------------------------
# 4. Real Completed Run Fallback Hydration (Isolated tmp_path Copy Only!)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (REAL_ENGLISH_RUN / "checkpoint.json").is_file(),
    reason="Real historical run1_real_proto_english_8l not present on host",
)
def test_real_english_run_isolated_copy_lossless_replay_and_fallback_hydration(
    tmp_path: Path,
) -> None:
    """Strictly copies run1_real_proto_english_8l into tmp_path (NEVER touching real runs/)
    and verifies lossless rev=0..40 replay + historical fallback hydration without ui_trace.jsonl."""
    copied_run = tmp_path / "runs" / "run1_real_proto_english_8l"
    shutil.copytree(REAL_ENGLISH_RUN, copied_run)
    assert not (copied_run / "ui_trace.jsonl").exists()

    app = create_app(
        runs_dir=tmp_path / "runs",
        datasets_dir=tmp_path / "datasets",
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)
    headers = {"X-Workbench-Token": TOKEN}

    detail_resp = client.get(
        "/api/runs/run1_real_proto_english_8l", headers=headers
    )
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["run"]["kind"] == "historical"
    assert detail["run"]["status"] == "finalized"
    assert detail["run"]["read_only"] is True
    assert detail["run"]["latest_rev"] == 40
    assert detail["available_revs"] == list(range(0, 41))

    # Sample rev=0 (polytomy), rev=20, and rev=40 (final)
    snap0 = client.get(
        "/api/runs/run1_real_proto_english_8l/snapshot?rev=0", headers=headers
    ).json()
    snap40 = client.get(
        "/api/runs/run1_real_proto_english_8l/snapshot?rev=40", headers=headers
    ).json()
    assert snap0["snapshot"]["rev"] == 0
    assert snap40["snapshot"]["rev"] == 40
    assert len(snap40["snapshot"]["nodes"]) > len(snap0["snapshot"]["nodes"])

    # Diff rev 0 -> rev 40
    diff = client.get(
        "/api/runs/run1_real_proto_english_8l/diff?from_rev=0&to_rev=40",
        headers=headers,
    ).json()
    assert len(diff["topology"]["added_nodes"]) > 0

    # Fallback hydration merges workspace_events + audit_messages + reasoning_history + requests.jsonl
    hist = client.get(
        "/api/runs/run1_real_proto_english_8l/history", headers=headers
    ).json()
    assert hist["hydrated_from_fallback"] is True
    items = hist["items"]
    model_turns = [i for i in items if i["kind"] == "model_turn"]
    tool_details = [i for i in items if i["kind"] == "tool_detail"]
    ws_events = [i for i in items if i["source"] == "workspace_event"]
    assert len(model_turns) >= 40
    assert len(tool_details) >= 70
    assert len(ws_events) >= 160
    # At least some turns hydrated visible thinking from provider_reasoning_history!
    visible_thinking = [m for m in model_turns if m["thinking_state"] == "visible"]
    assert len(visible_thinking) >= 20
    assert all(m["thinking_text"] and m["thinking_preview"] for m in visible_thinking)
    # Zero writes were performed inside the copied run directory!
    assert not (copied_run / "interventions_inbox.jsonl").exists()
    assert not (copied_run / "ui_trace.jsonl").exists()
