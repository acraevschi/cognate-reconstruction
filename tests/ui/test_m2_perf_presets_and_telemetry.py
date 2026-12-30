"""M2 backend fix tests:
1. SSE stat-gated zero-CPU idle, zero spurious liveness frames, terminal backoff,
   RunReplayCache LRU max_entries=4, and threadpool execution of disk-heavy routes.
2. Fast Stage-A (<50ms) header inspection and Stage-B (<300ms) streaming forms.csv
   filter for large Lexibank CLDF datasets (including real ABVD if present).
3. Unsloth Studio / LM Studio preset CLI launch flags, loopback auto-preset, and
   GET /api/providers/local-models with strict loopback SSRF guard.
4. Zombie-proof PID liveness & child reaping, immediate subprocess crash surfacing
   (last_error + stderr_tail + exit_code), graceful vs force stop, and live
   WorkingBoard exposure on RunDetailResponse, SSE, and GET /api/runs/{id}/board.
"""

from __future__ import annotations

import asyncio
import http.server
import inspect
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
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
from cognate_reconstruction.ui import dataset_api
from cognate_reconstruction.ui.replay import RunReplayCache
from cognate_reconstruction.ui.run_manager import RunManager, _is_pid_alive
from cognate_reconstruction.ui.schemas import RunLivenessInfo
from cognate_reconstruction.ui.server import (
    _stable_liveness_signature,
    create_app,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import propose_clade

BASE_URL = "http://127.0.0.1:8765"
TOKEN = "test-m2-backend-fix-token-0123456789abcdef"
HEADERS = {"X-Workbench-Token": TOKEN}
REAL_ABVD_DIR = Path("/Users/acraev/Work/cognate-reconstruction/data/lexibank/abvd")
REAL_NELEX_DIR = Path(
    "/Users/acraev/Work/cognate-reconstruction/data/lexibank/northeuralex"
)


def _make_wordlist(dataset_id: str = "m2_fam", n_taxa: int = 4, n_concepts: int = 10) -> WordlistInput:
    taxa = tuple(TaxonSpec(taxon_id=f"L{i:02d}", origin="attested") for i in range(1, n_taxa + 1))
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


def _save_cp(ws: FamilyWorkspace, path: Path, *, finalized: bool = False) -> None:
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
        run_id=f"run-{ws.dataset_id}",
        input_sha256="a" * 64,
        configuration_sha256="b" * 64,
        normalized_tree_sha256="c" * 64,
        workspace_session=sess,
    )
    CheckpointStore(path).save(cp)


def _write_large_cldf(target_dir: Path, *, n_taxa: int = 30, n_concepts: int = 320) -> Path:
    cldf_dir = target_dir / "cldf"
    cldf_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "@context": ["http://www.w3.org/ns/csvw", {"@language": "en"}],
        "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#Wordlist",
        "tables": [
            {
                "url": "languages.csv",
                "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#LanguageTable",
                "tableSchema": {
                    "columns": [
                        {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id"},
                        {"name": "Name", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#name"},
                    ]
                },
            },
            {
                "url": "parameters.csv",
                "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#ParameterTable",
                "tableSchema": {
                    "columns": [
                        {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id"},
                        {"name": "Name", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#name"},
                    ]
                },
            },
            {
                "url": "forms.csv",
                "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#FormTable",
                "tableSchema": {
                    "columns": [
                        {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id"},
                        {"name": "Language_ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#languageReference"},
                        {"name": "Parameter_ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#parameterReference"},
                        {"name": "Form", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#form"},
                        {"name": "Segments", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#segments", "separator": " "},
                    ]
                },
            },
        ],
    }
    (cldf_dir / "cldf-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    lang_rows = ["ID,Name"] + [f"L{i:02d},Variety {i:02d}" for i in range(1, n_taxa + 1)]
    (cldf_dir / "languages.csv").write_text("\n".join(lang_rows) + "\n", encoding="utf-8")
    param_rows = ["ID,Name"] + [f"C{c:03d},gloss_{c:03d}" for c in range(1, n_concepts + 1)]
    (cldf_dir / "parameters.csv").write_text("\n".join(param_rows) + "\n", encoding="utf-8")
    form_rows = ["ID,Language_ID,Parameter_ID,Form,Segments"]
    fid = 1
    for c in range(1, n_concepts + 1):
        for t in range(1, n_taxa + 1):
            form_rows.append(f"f{fid},L{t:02d},C{c:03d},pata,p a t a")
            fid += 1
    (cldf_dir / "forms.csv").write_text("\n".join(form_rows) + "\n", encoding="utf-8")
    return target_dir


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
# Fix 1: Replay Cache LRU Cap (max_entries=4), Zero-Spurious SSE Liveness,
#        Terminal Backoff & Threadpool Endpoints
# ---------------------------------------------------------------------------


def test_replay_cache_default_lru_max_4_evicts_oldest(tmp_path: Path) -> None:
    cache = RunReplayCache()
    assert cache.max_entries == 4

    cp_paths: list[Path] = []
    for idx in range(1, 7):
        cp_path = tmp_path / f"run_{idx}" / "checkpoint.json"
        cp_path.parent.mkdir(parents=True)
        ws = FamilyWorkspace(_make_wordlist(f"fam_{idx}"))
        _save_cp(ws, cp_path, finalized=True)
        cp_paths.append(cp_path)

    # Load 1..5 -> size stays capped at 4, run_1 evicted
    for p in cp_paths[:5]:
        assert cache.get_or_load(p) is not None
    assert len(cache) == 4
    cached_paths = {k[0] for k in cache._entries.keys()}
    assert str(cp_paths[0].resolve()) not in cached_paths
    assert str(cp_paths[1].resolve()) in cached_paths

    # Touch run_2 so it becomes MRU, then load run_6 -> run_3 evicted, run_2 preserved!
    assert cache.get_or_load(cp_paths[1]) is not None
    assert cache.get_or_load(cp_paths[5]) is not None
    assert len(cache) == 4
    cached_paths_after = {k[0] for k in cache._entries.keys()}
    assert str(cp_paths[1].resolve()) in cached_paths_after
    assert str(cp_paths[2].resolve()) not in cached_paths_after
    assert str(cp_paths[5].resolve()) in cached_paths_after


def test_stable_liveness_signature_excludes_seconds_since_activity() -> None:
    a = RunLivenessInfo(status="live", pid=1234, pid_alive=True, seconds_since_activity=0.25)
    b = RunLivenessInfo(status="live", pid=1234, pid_alive=True, seconds_since_activity=99.75)
    c = RunLivenessInfo(
        status="crashed",
        pid=1234,
        pid_alive=False,
        seconds_since_activity=99.75,
        last_error="error: provider request failed",
    )
    assert _stable_liveness_signature(a) == _stable_liveness_signature(b)
    assert _stable_liveness_signature(a) != _stable_liveness_signature(c)


def test_disk_heavy_endpoints_run_in_threadpool(tmp_path: Path) -> None:
    app = create_app(runs_dir=tmp_path / "runs", datasets_dir=tmp_path / "ds", auth_token=TOKEN)
    sync_routes = {
        "/api/session",
        "/api/runs",
        "/api/runs/{run_id}",
        "/api/runs/{run_id}/history",
        "/api/runs/{run_id}/snapshot",
        "/api/runs/{run_id}/board",
        "/api/datasets/local",
        "/api/datasets/inspect",
        "/api/providers/local-models",
    }
    found: set[str] = set()
    for route in app.routes:
        path = getattr(route, "path", None)
        endpoint = getattr(route, "endpoint", None)
        if path in sync_routes and endpoint is not None:
            found.add(path)
            assert not inspect.iscoroutinefunction(endpoint), (
                f"Expected {path} ({endpoint.__name__}) to be a sync def threadpool route"
            )
    assert found == sync_routes


def test_sse_stat_gated_zero_spurious_liveness_and_terminal_backoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs_dir = tmp_path / "runs"
    final_dir = runs_dir / "finalized_run"
    final_dir.mkdir(parents=True)
    ws = FamilyWorkspace(_make_wordlist("term_fam"))
    _save_cp(ws, final_dir / "checkpoint.json", finalized=True)

    mgr = RunManager(runs_dir=runs_dir, datasets_dir=tmp_path / "ds")
    liveness_calls = 0
    orig_get_liveness = mgr.get_liveness

    def _counting_liveness(run_id: str) -> RunLivenessInfo:
        nonlocal liveness_calls
        liveness_calls += 1
        return orig_get_liveness(run_id)

    monkeypatch.setattr(mgr, "get_liveness", _counting_liveness)
    app = create_app(run_manager=mgr, auth_token=TOKEN)

    recorded_sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def _fast_sleep(delay: float) -> None:
        recorded_sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr("cognate_reconstruction.ui.server.asyncio.sleep", _fast_sleep)

    # Pull directly from the route's StreamingResponse body_iterator for 4 sweeps
    stream_route = next(
        r for r in app.routes if getattr(r, "path", None) == "/api/runs/{run_id}/stream"
    )

    class _DummyRequest:
        headers: dict[str, str] = {}

        def __init__(self, max_polls: int) -> None:
            self.polls = 0
            self.max_polls = max_polls

        async def is_disconnected(self) -> bool:
            self.polls += 1
            return self.polls > self.max_polls

    async def _run_terminal_sse() -> list[dict[str, Any]]:
        req = _DummyRequest(max_polls=4)
        resp = await stream_route.endpoint(
            request=req,
            run_id="finalized_run",
            stage="single",
            subsession=None,
            last_event_id=None,
            poll_interval=0.25,
            once=False,
        )
        chunks: list[str] = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk if isinstance(chunk, str) else chunk.decode("utf-8"))
        return _parse_sse_frames("".join(chunks))

    frames = asyncio.run(_run_terminal_sse())
    # Initial sweep emits checkpoint_hydrated (with embedded liveness) + board,
    # and ZERO spurious liveness frames across ticks 2..4!
    liveness_frames = [f for f in frames if f["event"] == "liveness"]
    assert len(liveness_frames) == 0
    assert any(f["event"] == "checkpoint_hydrated" for f in frames)
    # get_liveness was called ONLY ONCE across all 4 sweeps (ticks 2..4 are stat-only!)
    assert liveness_calls == 1
    # Terminal backoff slept >= 3.0s on every idle tick!
    assert len(recorded_sleeps) >= 3
    assert all(d >= 3.0 for d in recorded_sleeps)

    # Also verify live run with unchanged stat + mutating seconds_since_activity emits 0 extra liveness
    live_dir = runs_dir / "live_run"
    live_dir.mkdir()
    (live_dir / "run.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    (live_dir / ".ui_launched.json").write_text(
        json.dumps({"launched_by": "cognate_ui", "pid": os.getpid(), "model": "m1"}),
        encoding="utf-8",
    )
    liveness_calls = 0
    recorded_sleeps.clear()

    async def _run_live_sse() -> list[dict[str, Any]]:
        req = _DummyRequest(max_polls=5)
        resp = await stream_route.endpoint(
            request=req,
            run_id="live_run",
            stage="single",
            subsession=None,
            last_event_id=None,
            poll_interval=0.25,
            once=False,
        )
        chunks: list[str] = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk if isinstance(chunk, str) else chunk.decode("utf-8"))
        return _parse_sse_frames("".join(chunks))

    live_frames = asyncio.run(_run_live_sse())
    live_liveness_frames = [f for f in live_frames if f["event"] == "liveness"]
    assert len(live_liveness_frames) == 1
    assert liveness_calls == 1
    assert all(d == 0.25 for d in recorded_sleeps)


# ---------------------------------------------------------------------------
# Fix 2: Fast Stage-A Header & Stage-B Streaming CLDF Inspection (incl. ABVD)
# ---------------------------------------------------------------------------


def test_large_cldf_stage_a_header_and_stage_b_streaming_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds_root = tmp_path / "datasets"
    large_cldf = _write_large_cldf(ds_root / "macro_family", n_taxa=30, n_concepts=320)

    # Prove pycldf full loader is NEVER invoked on large CLDF Stage-A or Stage-B!
    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("load_cldf_dataset should not be called on large CLDF fast path!")

    monkeypatch.setattr(dataset_api, "load_cldf_dataset", _fail_if_called)

    app = create_app(runs_dir=tmp_path / "runs", datasets_dir=ds_root, auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)

    # Stage-A: no selected_taxa -> ultra-fast header only, needs_taxon_selection=True
    r_a = client.post(
        "/api/datasets/inspect",
        headers=HEADERS,
        json={"dataset_path": str(large_cldf)},
    )
    assert r_a.status_code == 200
    body_a = r_a.json()
    assert body_a["valid"] is False
    assert body_a["needs_taxon_selection"] is True
    assert body_a["total_available_taxa"] == 30
    assert body_a["total_available_concepts"] == 320
    assert body_a["total_forms_estimate"] is not None and body_a["total_forms_estimate"] > 0
    assert body_a["info_message"] and "30 taxa" in body_a["info_message"]
    assert len(body_a["varieties"]) == 30
    assert body_a["errors"] == []

    # Stage-B: with selected_taxa -> fast streaming forms.csv filter + Top-300 concept ranking
    r_b = client.post(
        "/api/datasets/inspect",
        headers=HEADERS,
        json={
            "dataset_path": str(large_cldf),
            "selected_taxa": ["L01", "L02", "L03", "L04"],
        },
    )
    assert r_b.status_code == 200
    body_b = r_b.json()
    assert body_b["valid"] is True
    assert body_b["needs_taxon_selection"] is False
    assert body_b["taxon_count"] == 4
    assert body_b["concept_count"] == 300
    assert body_b["needs_concept_subsetting"] is True
    assert body_b["total_available_taxa"] == 30
    # Full variety list preserved for checklist toggling!
    assert len(body_b["varieties"]) == 30
    assert len(body_b["preview_rows"]) == 5


@pytest.mark.skipif(
    not (REAL_ABVD_DIR / "cldf" / "cldf-metadata.json").is_file(),
    reason="Real ABVD dataset not present on host",
)
def test_real_abvd_stage_a_fast_inspect_under_500ms(tmp_path: Path) -> None:
    app = create_app(
        runs_dir=tmp_path / "runs",
        datasets_dir=REAL_ABVD_DIR.parent,
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)

    t0 = time.perf_counter()
    resp = client.post(
        "/api/datasets/inspect",
        headers=HEADERS,
        json={"dataset_path": str(REAL_ABVD_DIR)},
    )
    elapsed = time.perf_counter() - t0
    assert resp.status_code == 200
    assert elapsed < 0.5, f"ABVD Stage-A took {elapsed:.3f}s (expected < 0.5s)"
    body = resp.json()
    assert body["valid"] is False
    assert body["needs_taxon_selection"] is True
    assert body["total_available_taxa"] >= 1400
    assert body["total_forms_estimate"] is not None and body["total_forms_estimate"] >= 300_000
    assert body["info_message"] and "select 2–40 varieties" in body["info_message"]
    assert body["errors"] == []

    if (REAL_NELEX_DIR / "cldf" / "cldf-metadata.json").is_file():
        r_ne_a = client.post(
            "/api/datasets/inspect",
            headers=HEADERS,
            json={"dataset_path": str(REAL_NELEX_DIR)},
        ).json()
        assert r_ne_a["needs_taxon_selection"] is True
        pick = [v["taxon_id"] for v in r_ne_a["varieties"][:5]]
        t1 = time.perf_counter()
        r_ne_b = client.post(
            "/api/datasets/inspect",
            headers=HEADERS,
            json={"dataset_path": str(REAL_NELEX_DIR), "selected_taxa": pick},
        )
        elapsed_b = time.perf_counter() - t1
        assert r_ne_b.status_code == 200
        assert elapsed_b < 0.5, f"NorthEuraLex Stage-B took {elapsed_b:.3f}s"
        body_ne = r_ne_b.json()
        assert body_ne["valid"] is True
        assert body_ne["taxon_count"] == 5
        assert body_ne["concept_count"] == 300


# ---------------------------------------------------------------------------
# Fix 3: Unsloth Studio / LM Studio Preset Launch & Local Model Discovery SSRF
# ---------------------------------------------------------------------------


def test_unsloth_lm_studio_preset_launch_and_loopback_auto_preset(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    ds_dir = tmp_path / "datasets"
    runs_dir.mkdir()
    ds_dir.mkdir()
    wl_path = ds_dir / "mini.json"
    wl_path.write_text(_make_wordlist().model_dump_json(indent=2), encoding="utf-8")

    spawned_cmds: list[list[str]] = []

    class _FakeProc:
        pid = os.getpid()

    def _capture_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        spawned_cmds.append(list(cmd))
        return _FakeProc()

    mgr = RunManager(runs_dir=runs_dir, datasets_dir=ds_dir, popen_factory=_capture_popen)
    app = create_app(run_manager=mgr, auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)

    # 1. Explicit preset="unsloth-studio" + api_base
    r1 = client.post(
        "/api/runs",
        headers=HEADERS,
        json={
            "dataset_path": str(wl_path),
            "run_name": "unsloth_explicit",
            "model": "mlx-community/Muse-Glimmer-1.5-30B-oQ4e",
            "preset": "unsloth-studio",
            "api_base": "http://127.0.0.1:8000/v1",
        },
    )
    assert r1.status_code == 201
    cmd1 = spawned_cmds[-1]
    assert cmd1[cmd1.index("--preset") + 1] == "unsloth-studio"
    assert cmd1[cmd1.index("--api-base") + 1] == "http://127.0.0.1:8000/v1"
    assert "--provider-config" not in cmd1

    # 2. Defensive fallback: legacy provider_options.api_base on loopback WITHOUT preset
    r2 = client.post(
        "/api/runs",
        headers=HEADERS,
        json={
            "dataset_path": str(wl_path),
            "run_name": "unsloth_autodetect",
            "model": "mlx-community/Muse-Glimmer-1.5-30B-oQ4e",
            "provider_options": {"api_base": "http://127.0.0.1:8000/v1"},
        },
    )
    assert r2.status_code == 201
    cmd2 = spawned_cmds[-1]
    assert cmd2[cmd2.index("--preset") + 1] == "unsloth-studio"
    assert cmd2[cmd2.index("--api-base") + 1] == "http://127.0.0.1:8000/v1"
    assert "--provider-config" not in cmd2

    # 3. Port 1234 loopback auto-detects lm-studio
    r3 = client.post(
        "/api/runs",
        headers=HEADERS,
        json={
            "dataset_path": str(wl_path),
            "run_name": "lmstudio_autodetect",
            "model": "qwen3-32b",
            "api_base": "http://localhost:1234/v1/",
        },
    )
    assert r3.status_code == 201
    cmd3 = spawned_cmds[-1]
    assert cmd3[cmd3.index("--preset") + 1] == "lm-studio"
    assert cmd3[cmd3.index("--api-base") + 1] == "http://localhost:1234/v1"


def test_local_models_endpoint_discovery_and_strict_ssrf_guard(tmp_path: Path) -> None:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/models":
                body = json.dumps(
                    {
                        "data": [
                            {"id": "unloaded-model", "loaded": False},
                            {"id": "mlx-community/Muse-Glimmer-1.5-30B-oQ4e", "loaded": True},
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/redir/models":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data")
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        app = create_app(runs_dir=tmp_path / "runs", datasets_dir=tmp_path / "ds", auth_token=TOKEN)
        client = TestClient(app, base_url=BASE_URL)

        # Valid loopback discovery (loaded models listed first!)
        ok_resp = client.get(
            f"/api/providers/local-models?preset=unsloth-studio&api_base=http://127.0.0.1:{port}/v1",
            headers=HEADERS,
        )
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        assert body["ok"] is True
        assert body["models"] == [
            "mlx-community/Muse-Glimmer-1.5-30B-oQ4e",
            "unloaded-model",
        ]
        assert body["loaded_models"] == ["mlx-community/Muse-Glimmer-1.5-30B-oQ4e"]
        assert body["error"] is None

        # Redirects are NOT followed (SSRF redirect guard)
        redir_resp = client.get(
            f"/api/providers/local-models?preset=unsloth-studio&api_base=http://127.0.0.1:{port}/redir",
            headers=HEADERS,
        )
        assert redir_resp.status_code == 200
        assert redir_resp.json()["ok"] is False

        # Strict SSRF rejections -> HTTP 403
        for evil_url in (
            "http://169.254.169.254/v1",
            "http://evil.example/v1",
            "http://127.0.0.1.evil.example/v1",
            "http://127.0.0.1@evil.example/v1",
            "http://0.0.0.0:8000/v1",
            "file:///etc/passwd",
        ):
            r_evil = client.get(
                "/api/providers/local-models",
                params={"preset": "unsloth-studio", "api_base": evil_url},
                headers=HEADERS,
            )
            assert r_evil.status_code == 403, f"Expected 403 for {evil_url}, got {r_evil.status_code}"
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# Fix 4 & #53: Zombie Reaping, Immediate Crash Surfacing, Graceful+Force Stop,
#              and Live WorkingBoard Endpoint + SSE
# ---------------------------------------------------------------------------


def test_subprocess_crash_reaped_immediately_and_stderr_surfaced(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    ds_dir = tmp_path / "datasets"
    runs_dir.mkdir()
    ds_dir.mkdir()
    wl_path = ds_dir / "mini.json"
    wl_path.write_text(_make_wordlist().model_dump_json(indent=2), encoding="utf-8")

    # Spawn a real failing child process to test daemon reaper + .exit_status.json + stderr_tail!
    def _failing_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
        script = (
            "import sys; "
            "sys.stderr.write('reasoning history: no chat template\\n"
            "error: provider request failed: authentication_configuration\\n'); "
            "sys.stderr.flush(); sys.exit(1)"
        )
        return subprocess.Popen([sys.executable, "-c", script], **kwargs)

    mgr = RunManager(runs_dir=runs_dir, datasets_dir=ds_dir, popen_factory=_failing_popen)
    app = create_app(run_manager=mgr, auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)

    created = client.post(
        "/api/runs",
        headers=HEADERS,
        json={
            "dataset_path": str(wl_path),
            "run_name": "crash_test_run",
            "model": "mlx-community/Muse-Glimmer-1.5-30B-oQ4e",
            "preset": "unsloth-studio",
            "api_base": "http://127.0.0.1:8000/v1",
        },
    )
    assert created.status_code == 201
    run_id = created.json()["run_id"]
    run_dir = Path(created.json()["run_dir"])
    pid = created.json()["pid"]

    # Wait up to 3s for the child to exit and daemon reaper to write .exit_status.json
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not (run_dir / ".exit_status.json").is_file():
        time.sleep(0.05)

    assert (run_dir / ".exit_status.json").is_file()
    assert _is_pid_alive(pid) is False

    detail = client.get(f"/api/runs/{run_id}", headers=HEADERS).json()
    assert detail["run"]["status"] == "crashed"
    assert detail["liveness"]["status"] == "crashed"
    assert detail["liveness"]["pid_alive"] is False
    assert detail["liveness"]["exit_code"] == 1
    assert (
        detail["liveness"]["last_error"]
        == "error: provider request failed: authentication_configuration"
    )
    assert "authentication_configuration" in (detail["liveness"]["stderr_tail"] or "")
    assert detail["liveness"]["active_turn_started_utc"] is None

    # Clicking Stop on an already-crashed run returns true "crashed" status cleanly
    stop_res = client.post(f"/api/runs/{run_id}/stop", headers=HEADERS)
    assert stop_res.status_code == 200
    assert stop_res.json()["status"] == "crashed"
    assert stop_res.json()["pid_terminated"] is False


def test_zombie_pid_never_reported_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Real un-waited child zombie -> _is_pid_alive reaps and returns False!
    proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(0)"])
    time.sleep(0.15)
    assert _is_pid_alive(proc.pid) is False
    proc.wait()

    # 2. External non-child process in POSIX 'Z+' state -> _is_pid_alive returns False!
    monkeypatch.setattr(os, "waitpid", lambda pid, opts: (_ for _ in ()).throw(ChildProcessError()))
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)

    class _FakePsResult:
        returncode = 0
        stdout = "Z+\n"

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: _FakePsResult())
    assert _is_pid_alive(999999) is False


def test_graceful_and_force_stop_terminates_hung_subprocess(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    ds_dir = tmp_path / "datasets"
    runs_dir.mkdir()
    ds_dir.mkdir()
    wl_path = ds_dir / "mini.json"
    wl_path.write_text(_make_wordlist().model_dump_json(indent=2), encoding="utf-8")

    def _sleeping_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
        return subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            **kwargs,
        )

    mgr = RunManager(runs_dir=runs_dir, datasets_dir=ds_dir, popen_factory=_sleeping_popen)
    app = create_app(run_manager=mgr, auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)

    created = client.post(
        "/api/runs",
        headers=HEADERS,
        json={
            "dataset_path": str(wl_path),
            "run_name": "hung_run",
            "model": "openai/gpt-5",
        },
    ).json()
    run_id = created["run_id"]
    pid = created["pid"]

    try:
        detail_live = client.get(f"/api/runs/{run_id}", headers=HEADERS).json()
        assert detail_live["liveness"]["status"] == "live"
        assert detail_live["liveness"]["pid_alive"] is True

        # Graceful stop (force=False) writes inbox stop without killing immediately
        graceful = client.post(
            f"/api/runs/{run_id}/stop",
            headers=HEADERS,
            json={"force": False},
        ).json()
        assert graceful["ok"] is True
        assert graceful["pid_terminated"] is False
        assert graceful["inbox_size_bytes"] > 0

        # Force stop (force=True) sends SIGTERM, reaps child, and transitions to "stopped"
        forced = client.post(
            f"/api/runs/{run_id}/stop",
            headers=HEADERS,
            json={"force": True},
        ).json()
        assert forced["ok"] is True
        assert forced["pid_terminated"] is True
        assert forced["status"] == "stopped"

        detail_after = client.get(f"/api/runs/{run_id}", headers=HEADERS).json()
        assert detail_after["liveness"]["status"] == "stopped"
        assert detail_after["liveness"]["pid_alive"] is False
    finally:
        # Clean up just in case an assertion failed before force stop
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def test_working_board_endpoint_detail_and_sse_event_and_checkpoint_synthesis(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"

    # Case A: checkpoint-only run (NO workspace_events.jsonl) -> synthesizes WorkingBoard!
    cp_only = runs_dir / "cp_only_run"
    cp_only.mkdir(parents=True)
    ws = FamilyWorkspace(_make_wordlist("board_fam"))
    propose_clade(
        ws,
        rationale="Group L01 and L02 into N01.",
        proposed_node_id="N01",
        parent_id="Root",
        children=("L01", "L02"),
    )
    _save_cp(ws, cp_only / "checkpoint.json", finalized=True)

    # Case B: run with workspace_events.jsonl carrying live board
    ev_run = runs_dir / "ev_board_run"
    ev_run.mkdir(parents=True)
    ws2 = FamilyWorkspace(_make_wordlist("ev_fam"))
    bus = WorkspaceEventBus(jsonl_path=ev_run / "workspace_events.jsonl")
    bus.publish(
        ws2.emit_event(
            "session_started",
            summary="Started",
            board=ws2.render_working_board(context_tokens_used=12345),
        )
    )

    app = create_app(runs_dir=runs_dir, datasets_dir=tmp_path / "ds", auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)

    # Case A: RunDetailResponse.latest_board & GET /api/runs/{id}/board synthesize rev=1 board
    detail_a = client.get("/api/runs/cp_only_run", headers=HEADERS).json()
    assert detail_a["latest_board"] is not None
    assert detail_a["latest_board"]["rev"] == 1
    assert "N01" in detail_a["latest_board"]["topology_ascii"]

    board_a = client.get("/api/runs/cp_only_run/board", headers=HEADERS).json()
    assert board_a["source"] == "synthesized_checkpoint"
    assert board_a["rev"] == 1
    assert board_a["board"]["rev"] == 1
    assert any(r["node_id"] == "N01" for r in board_a["board"]["node_rollups"])

    # Historical rev=0 board synthesis works too
    board_a0 = client.get("/api/runs/cp_only_run/board?rev=0", headers=HEADERS).json()
    assert board_a0["rev"] == 0
    assert "N01" not in board_a0["board"]["topology_ascii"]

    # SSE emits checkpoint_hydrated with latest_board AND a board event!
    sse_a = client.get("/api/runs/cp_only_run/stream?once=true", headers=HEADERS)
    frames_a = _parse_sse_frames(sse_a.text)
    hyd = next(f for f in frames_a if f["event"] == "checkpoint_hydrated")
    assert hyd["data"]["latest_board"]["rev"] == 1
    board_ev = next(f for f in frames_a if f["event"] == "board")
    assert board_ev["data"]["board"]["rev"] == 1

    # Case B: workspace_events.jsonl board preserved with live context_tokens_used
    board_b = client.get("/api/runs/ev_board_run/board", headers=HEADERS).json()
    assert board_b["source"] == "workspace_event"
    assert board_b["rev"] == 0
    assert board_b["board"]["context_tokens_used"] == 12345
