"""M3 Batch 2 backend tests:
1. Live provider status (GET /api/providers/status?refresh=false), offline auto-detection
   with hard <= 0.8s budget + 20s TTL cache + .env discovery (never exposing secrets).
2. Live model discovery (POST /api/providers/models & GET /api/providers/local-models)
   across all 5 providers (Anthropic, OpenAI, Gemini, Unsloth Studio :8888, LM Studio :1234):
   non-chat model filtering, flagship/newest/loaded sorting, Unsloth auth token auto-read,
   ephemeral POST-body api_key, and strict loopback/cloud SSRF + no-redirect guards.
3. Unsloth Studio :8888 default launch, exact cli.py --preset verification, cloud model
   prefix normalization (gemini/, openai/, anthropic/ matching cli.py), and ephemeral
   in-memory CreateRunRequest.api_key passed STRICTLY via subprocess env (never written
   to .ui_launched.json, provider_config.json, command_preview, or logs).
4. Pure chronological descending run sorting in list_runs() across mixed statuses and names.
"""

from __future__ import annotations

import http.server
import inspect
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cognate_reconstruction import cli as cli_mod
from cognate_reconstruction.cli import (
    DEFAULT_LM_STUDIO_BASE,
    DEFAULT_UNSLOTH_STUDIO_BASE,
    _parser,
)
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
from cognate_reconstruction.ui import provider_api
from cognate_reconstruction.ui.run_manager import VALID_CLI_INFER_PRESETS, RunManager
from cognate_reconstruction.ui.server import create_app
from cognate_reconstruction.workspace.state import FamilyWorkspace

BASE_URL = "http://127.0.0.1:8765"
TOKEN = "test-m3-batch2-token-0123456789abcdef"
HEADERS = {"X-Workbench-Token": TOKEN}


def _make_wordlist(dataset_id: str = "m3_fam") -> WordlistInput:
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


@pytest.fixture(autouse=True)
def _reset_provider_cache_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    provider_api.clear_provider_status_cache()
    for var in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "UNSLOTH_STUDIO_API_KEY",
        "UNSLOTH_STUDIO_AUTH_TOKEN",
        "LM_STUDIO_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)


# ---------------------------------------------------------------------------
# 1. Provider Status, Offline Auto-Detection, 20s Cache, Hard Timeout & .env
# ---------------------------------------------------------------------------


def test_provider_status_offline_detection_caching_and_dotenv_without_leaking_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    # Write secrets into runs_dir.parent / ".env" — status must detect them as bools ONLY!
    secret_openai = "sk-proj-DO-NOT-LEAK-OPENAI-999"
    secret_unsloth = "unsloth-DO-NOT-LEAK-TOKEN-888"
    (tmp_path / ".env").write_text(
        f"OPENAI_API_KEY={secret_openai}\nUNSLOTH_STUDIO_AUTH_TOKEN={secret_unsloth}\n",
        encoding="utf-8",
    )

    probe_calls: list[tuple[str, int]] = []
    cloud_online = False

    def _fake_probe(host: str, port: int, timeout: float) -> bool:
        probe_calls.append((host, port))
        if host == "127.0.0.1" and port == 8888:
            return True
        if host in ("127.0.0.1", "::1") and port == 1234:
            return False
        return cloud_online

    monkeypatch.setattr(provider_api, "_tcp_probe_host", _fake_probe)

    app = create_app(runs_dir=runs_dir, datasets_dir=tmp_path / "ds", auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)

    # 1. Offline mode: internet_available=False, Unsloth :8888 reachable=True
    r1 = client.get("/api/providers/status", headers=HEADERS)
    assert r1.status_code == 200
    raw_text = r1.text
    assert secret_openai not in raw_text
    assert secret_unsloth not in raw_text

    body1 = r1.json()
    assert body1["internet_available"] is False
    assert body1["checked_utc"].endswith("Z")
    assert [p["id"] for p in body1["providers"]] == [
        "anthropic",
        "openai",
        "gemini",
        "unsloth-studio",
        "lm-studio",
    ]
    by_id = {p["id"]: p for p in body1["providers"]}
    assert by_id["openai"]["key_configured"] is True
    assert by_id["openai"]["is_local"] is False
    assert by_id["openai"]["reachable"] is False
    assert by_id["anthropic"]["key_configured"] is False
    assert by_id["unsloth-studio"]["default_api_base"] == DEFAULT_UNSLOTH_STUDIO_BASE == "http://127.0.0.1:8888/v1"
    assert by_id["unsloth-studio"]["is_local"] is True
    assert by_id["unsloth-studio"]["key_configured"] is True
    assert by_id["unsloth-studio"]["reachable"] is True
    assert by_id["lm-studio"]["default_api_base"] == DEFAULT_LM_STUDIO_BASE == "http://localhost:1234/v1"
    assert by_id["lm-studio"]["is_local"] is True
    assert by_id["lm-studio"]["reachable"] is False

    # 2. Cached within 20s when refresh=false -> zero additional TCP probes!
    first_probe_count = len(probe_calls)
    cloud_online = True
    r2 = client.get("/api/providers/status?refresh=false", headers=HEADERS)
    assert r2.status_code == 200
    assert r2.json()["internet_available"] is False
    assert len(probe_calls) == first_probe_count

    # 3. refresh=true (and ?refresh=1) bypasses 20s cache and sees online cloud!
    r3 = client.get("/api/providers/status?refresh=1", headers=HEADERS)
    assert r3.status_code == 200
    assert r3.json()["internet_available"] is True
    assert len(probe_calls) > first_probe_count


def test_provider_status_never_hangs_on_blackhole_dns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _hung_probe(host: str, port: int, timeout: float) -> bool:
        time.sleep(3.0)
        return False

    monkeypatch.setattr(provider_api, "_tcp_probe_host", _hung_probe)
    monkeypatch.setattr(provider_api, "_OVERALL_PROBE_BUDGET_SECONDS", 0.25)

    t0 = time.perf_counter()
    res = provider_api.get_providers_status(refresh=True, runs_dir=tmp_path / "runs")
    elapsed = time.perf_counter() - t0
    assert res.internet_available is False
    assert elapsed < 0.7, f"Offline probe hung for {elapsed:.2f}s (expected <= 0.7s)"


def test_provider_endpoints_run_in_threadpool(tmp_path: Path) -> None:
    app = create_app(runs_dir=tmp_path / "runs", datasets_dir=tmp_path / "ds", auth_token=TOKEN)
    for target in ("/api/providers/status", "/api/providers/models", "/api/providers/local-models"):
        route = next(r for r in app.routes if getattr(r, "path", None) == target)
        assert not inspect.iscoroutinefunction(route.endpoint)


# ---------------------------------------------------------------------------
# 2. POST /api/providers/models & GET /api/providers/local-models
# ---------------------------------------------------------------------------


def test_post_provider_models_all_5_providers_filtering_sorting_auth_and_ssrf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_headers: list[tuple[str, dict[str, str]]] = []

    class _MockProvidersHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            seen_headers.append((self.path, hdrs))

            if self.path == "/openai/v1/models":
                if hdrs.get("authorization") != "Bearer sk-ephemeral-openai":
                    self.send_response(401)
                    self.end_headers()
                    return
                payload: dict[str, Any] = {
                    "data": [
                        {"id": "text-embedding-3-large", "created": 1750000000},
                        {"id": "whisper-1", "created": 1700000000},
                        {"id": "tts-1-hd", "created": 1700000000},
                        {"id": "dall-e-3", "created": 1700000000},
                        {"id": "omni-moderation-latest", "created": 1740000000},
                        {"id": "gpt-4o-realtime-preview", "created": 1740000000},
                        {"id": "babbage-002", "created": 1690000000},
                        {"id": "davinci-002", "created": 1690000000},
                        {"id": "gpt-3.5-turbo-instruct", "created": 1690000000},
                        {"id": "gpt-4o-2024-08-06", "created": 1722902400},
                        {"id": "gpt-4o", "created": 1722902400},
                        {"id": "gpt-4.1", "created": 1744588800},
                        {"id": "o3", "created": 1744761600},
                        {"id": "gpt-5-2025-08-07", "created": 1754524800},
                        {"id": "gpt-5-mini", "created": 1754524800},
                        {"id": "gpt-5", "created": 1754524800},
                        {"id": "gpt-5.4", "created": 1770000000},
                    ]
                }
            elif self.path.startswith("/anthropic/v1/models"):
                if (
                    hdrs.get("x-api-key") != "sk-ant-ephemeral"
                    or hdrs.get("anthropic-version") != cli_mod.ANTHROPIC_API_VERSION
                ):
                    self.send_response(401)
                    self.end_headers()
                    return
                payload = {
                    "data": [
                        {"id": "claude-3-haiku-20240307", "display_name": "Claude 3 Haiku"},
                        {"id": "claude-3-7-sonnet-20250219", "display_name": "Claude 3.7 Sonnet"},
                        {"id": "claude-opus-4-20250514", "display_name": "Claude Opus 4"},
                        {"id": "claude-sonnet-4-5-20250929", "display_name": "Claude Sonnet 4.5"},
                        {"id": "claude-sonnet-4-6", "display_name": "Claude Sonnet 4.6"},
                        {"id": "claude-opus-4-6", "display_name": "Claude Opus 4.6"},
                    ]
                }
            elif self.path.startswith("/gemini/v1beta/models"):
                if hdrs.get("x-goog-api-key") != "AIza-ephemeral-gemini":
                    self.send_response(401)
                    self.end_headers()
                    return
                payload = {
                    "models": [
                        {
                            "name": "models/embedding-001",
                            "displayName": "Embedding 001",
                            "supportedGenerationMethods": ["embedContent"],
                        },
                        {
                            "name": "models/imagen-3.0-generate-002",
                            "displayName": "Imagen 3",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/veo-2.0-generate-001",
                            "displayName": "Veo 2",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/aqa",
                            "displayName": "AQA",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-2.5-flash-native-audio-preview",
                            "displayName": "Gemini 2.5 Audio",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-1.5-pro",
                            "displayName": "Gemini 1.5 Pro",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-2.5-flash",
                            "displayName": "Gemini 2.5 Flash",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-2.5-pro",
                            "displayName": "Gemini 2.5 Pro",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-3.1-pro-preview",
                            "displayName": "Gemini 3.1 Pro Preview",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                    ]
                }
            elif self.path == "/unsloth/v1/models":
                if hdrs.get("authorization") != "Bearer unsloth-secret-token":
                    self.send_response(401)
                    self.end_headers()
                    return
                payload = {
                    "data": [
                        {"id": "nomic-embed-text-v1.5", "loaded": False},
                        {"id": "qwen3-32b-unloaded", "loaded": False},
                        {"id": "mlx-community/Gemma-4-27B-Instruct", "loaded": True},
                    ]
                }
            elif self.path == "/lmstudio/v1/models":
                payload = {
                    "data": [
                        {"id": "bge-m3-embed", "state": "not-loaded"},
                        {"id": "llama-3.3-70b-instruct", "state": "loaded"},
                    ]
                }
            elif self.path == "/redir/models":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data")
                self.end_headers()
                return
            else:
                self.send_response(404)
                self.end_headers()
                return

            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _MockProvidersHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    try:
        runs_dir = tmp_path / "runs"
        runs_dir.mkdir()
        (tmp_path / ".env").write_text(
            "UNSLOTH_STUDIO_AUTH_TOKEN=unsloth-secret-token\n",
            encoding="utf-8",
        )
        app = create_app(runs_dir=runs_dir, datasets_dir=tmp_path / "ds", auth_token=TOKEN)
        client = TestClient(app, base_url=BASE_URL)

        # 1. OpenAI: ephemeral POST-body key, non-chat models filtered, newest flagship first
        r_oai = client.post(
            "/api/providers/models",
            headers=HEADERS,
            json={
                "provider": "openai",
                "api_base": f"http://127.0.0.1:{port}/openai/v1",
                "api_key": "sk-ephemeral-openai",
                "include_all": False,
            },
        )
        assert r_oai.status_code == 200
        b_oai = r_oai.json()
        assert b_oai["ok"] is True
        oai_ids = [m["id"] for m in b_oai["models"]]
        for excluded in (
            "text-embedding-3-large",
            "whisper-1",
            "tts-1-hd",
            "dall-e-3",
            "omni-moderation-latest",
            "gpt-4o-realtime-preview",
            "babbage-002",
            "davinci-002",
            "gpt-3.5-turbo-instruct",
        ):
            assert excluded not in oai_ids
        assert oai_ids[:4] == ["gpt-5.4", "gpt-5", "gpt-5-mini", "gpt-5-2025-08-07"]
        assert oai_ids.index("o3") < oai_ids.index("gpt-4.1") < oai_ids.index("gpt-4o")
        assert b_oai["models"][0]["recommended"] is True

        # include_all=True returns embeddings/whisper/etc.
        r_oai_all = client.post(
            "/api/providers/models",
            headers=HEADERS,
            json={
                "provider": "openai",
                "api_base": f"http://127.0.0.1:{port}/openai/v1",
                "api_key": "sk-ephemeral-openai",
                "include_all": True,
            },
        )
        all_oai_ids = [m["id"] for m in r_oai_all.json()["models"]]
        assert "text-embedding-3-large" in all_oai_ids
        assert "whisper-1" in all_oai_ids

        # 2. Anthropic: newest Claude 4.6 Opus -> Sonnet 4.6 -> Sonnet 4.5 -> Opus 4 -> 3.7 -> 3 Haiku
        r_ant = client.post(
            "/api/providers/models",
            headers=HEADERS,
            json={
                "provider": "anthropic",
                "api_base": f"http://127.0.0.1:{port}/anthropic/v1",
                "api_key": "sk-ant-ephemeral",
            },
        )
        assert r_ant.status_code == 200
        b_ant = r_ant.json()
        assert b_ant["ok"] is True
        assert [m["id"] for m in b_ant["models"]] == [
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "claude-sonnet-4-5-20250929",
            "claude-opus-4-20250514",
            "claude-3-7-sonnet-20250219",
            "claude-3-haiku-20240307",
        ]
        assert b_ant["models"][0]["label"] == "Claude Opus 4.6"
        assert b_ant["models"][0]["recommended"] is True

        # 3. Gemini: x-goog-api-key header, models/ stripped, non-chat filtered, newest first
        r_gem = client.post(
            "/api/providers/models",
            headers=HEADERS,
            json={
                "provider": "gemini",
                "api_base": f"http://127.0.0.1:{port}/gemini/v1beta",
                "api_key": "AIza-ephemeral-gemini",
            },
        )
        assert r_gem.status_code == 200
        b_gem = r_gem.json()
        assert b_gem["ok"] is True
        gem_ids = [m["id"] for m in b_gem["models"]]
        assert gem_ids == [
            "gemini-3.1-pro-preview",
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-1.5-pro",
        ]
        assert b_gem["models"][0]["label"] == "Gemini 3.1 Pro Preview"

        # 4. Unsloth Studio: automatically reads UNSLOTH_STUDIO_AUTH_TOKEN from .env,
        #    keeps Instruct models, filters embedders, sorts loaded=True first!
        r_uns = client.post(
            "/api/providers/models",
            headers=HEADERS,
            json={
                "provider": "unsloth-studio",
                "api_base": f"http://127.0.0.1:{port}/unsloth/v1",
            },
        )
        assert r_uns.status_code == 200
        b_uns = r_uns.json()
        assert b_uns["ok"] is True
        assert [m["id"] for m in b_uns["models"]] == [
            "mlx-community/Gemma-4-27B-Instruct",
            "qwen3-32b-unloaded",
        ]
        assert b_uns["models"][0]["loaded"] is True
        assert b_uns["models"][0]["recommended"] is True
        assert b_uns["models"][1]["loaded"] is False

        # Legacy GET /api/providers/local-models ALSO sends UNSLOTH_STUDIO_AUTH_TOKEN!
        r_loc = client.get(
            f"/api/providers/local-models?preset=unsloth-studio&api_base=http://127.0.0.1:{port}/unsloth/v1",
            headers=HEADERS,
        )
        assert r_loc.status_code == 200
        assert r_loc.json()["ok"] is True
        assert r_loc.json()["loaded_models"] == ["mlx-community/Gemma-4-27B-Instruct"]

        # 5. LM Studio: filters embedder, preserves -instruct chat model, parses state="loaded"
        r_lms = client.post(
            "/api/providers/models",
            headers=HEADERS,
            json={
                "provider": "lm-studio",
                "api_base": f"http://127.0.0.1:{port}/lmstudio/v1",
            },
        )
        assert r_lms.status_code == 200
        b_lms = r_lms.json()
        assert b_lms["ok"] is True
        assert [m["id"] for m in b_lms["models"]] == ["llama-3.3-70b-instruct"]
        assert b_lms["models"][0]["loaded"] is True

        # 6. Redirect blocked (no SSRF via 302!)
        r_redir = client.post(
            "/api/providers/models",
            headers=HEADERS,
            json={
                "provider": "unsloth-studio",
                "api_base": f"http://127.0.0.1:{port}/redir",
            },
        )
        assert r_redir.status_code == 200
        assert r_redir.json()["ok"] is False

        # 7. Strict loopback SSRF guard on POST /api/providers/models -> HTTP 403!
        for evil_url in (
            "http://169.254.169.254/v1",
            "http://evil.example/v1",
            "http://127.0.0.1@evil.example/v1",
            "http://0.0.0.0:8888/v1",
            "file:///etc/passwd",
        ):
            r_ssrf_local = client.post(
                "/api/providers/models",
                headers=HEADERS,
                json={"provider": "unsloth-studio", "api_base": evil_url},
            )
            assert r_ssrf_local.status_code == 403, f"Expected 403 for local {evil_url}"

            r_ssrf_lms = client.post(
                "/api/providers/models",
                headers=HEADERS,
                json={"provider": "lm-studio", "api_base": evil_url},
            )
            assert r_ssrf_lms.status_code == 403, f"Expected 403 for lm-studio {evil_url}"

        # Cloud SSRF guard also rejects metadata IP & plaintext remote http
        for evil_cloud in (
            "https://169.254.169.254/v1",
            "http://api.openai.com/v1",
            "https://user:pass@api.openai.com/v1",
        ):
            r_ssrf_cloud = client.post(
                "/api/providers/models",
                headers=HEADERS,
                json={"provider": "openai", "api_base": evil_cloud, "api_key": "sk-x"},
            )
            assert r_ssrf_cloud.status_code == 403, f"Expected 403 for cloud {evil_cloud}"

        # 8. Missing key for cloud provider returns clean ok=False (not 500!)
        r_nokey = client.post(
            "/api/providers/models",
            headers=HEADERS,
            json={"provider": "anthropic"},
        )
        assert r_nokey.status_code == 200
        assert r_nokey.json()["ok"] is False
        assert "ANTHROPIC_API_KEY" in (r_nokey.json()["error"] or "")
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 3. Unsloth :8888 Default Launch, cli.py --preset Sync, Cloud Prefixing &
#    Strictly Ephemeral Subprocess Env api_key (Zero Persistence!)
# ---------------------------------------------------------------------------


def test_valid_cli_infer_presets_matches_cli_parser_exactly() -> None:
    parser = _parser()
    subparsers_action = next(
        a for a in parser._actions if getattr(a, "choices", None) and "infer" in a.choices
    )
    infer_parser = subparsers_action.choices["infer"]
    preset_action = next(a for a in infer_parser._actions if "--preset" in a.option_strings)
    assert set(preset_action.choices) == set(VALID_CLI_INFER_PRESETS)


def test_unsloth_8888_launch_cloud_prefixes_and_ephemeral_api_key_never_persisted(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    ds_dir = tmp_path / "datasets"
    runs_dir.mkdir()
    ds_dir.mkdir()
    wl_path = ds_dir / "mini.json"
    wl_path.write_text(_make_wordlist().model_dump_json(indent=2), encoding="utf-8")

    spawned: list[dict[str, Any]] = []

    class _FakeProc:
        pid = os.getpid()

    def _capture_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        spawned.append({"cmd": list(cmd), "kwargs": dict(kwargs)})
        return _FakeProc()

    mgr = RunManager(runs_dir=runs_dir, datasets_dir=ds_dir, popen_factory=_capture_popen)
    app = create_app(run_manager=mgr, auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)

    # Case A: Unsloth Studio default api_base MUST be http://127.0.0.1:8888/v1 + ephemeral token in env ONLY
    secret_unsloth = "ephemeral-unsloth-secret-xyz987"
    r_uns = client.post(
        "/api/runs",
        headers=HEADERS,
        json={
            "dataset_path": str(wl_path),
            "run_name": "unsloth_default_8888",
            "model": "mlx-community/Gemma-4-27B-Instruct",
            "preset": "unsloth-studio",
            "api_key": secret_unsloth,
            "provider_options": {"temperature": 0.1},
        },
    )
    assert r_uns.status_code == 201
    b_uns = r_uns.json()
    cmd_uns = spawned[-1]["cmd"]
    env_uns = spawned[-1]["kwargs"].get("env")
    assert cmd_uns[cmd_uns.index("--preset") + 1] == "unsloth-studio"
    assert cmd_uns[cmd_uns.index("--api-base") + 1] == DEFAULT_UNSLOTH_STUDIO_BASE == "http://127.0.0.1:8888/v1"
    assert env_uns is not None and env_uns["UNSLOTH_STUDIO_API_KEY"] == secret_unsloth
    # Verify ZERO persistence of secret_unsloth anywhere on disk or in response!
    assert secret_unsloth not in json.dumps(b_uns)
    assert secret_unsloth not in json.dumps(cmd_uns)
    run_dir_uns = Path(b_uns["run_dir"])
    for fp in run_dir_uns.rglob("*"):
        if fp.is_file():
            content = fp.read_text(encoding="utf-8", errors="ignore")
            assert secret_unsloth not in content, f"Secret leaked into {fp}!"

    # Case B: Gemini preset auto-prefixes "gemini/" when unprefixed, passes GEMINI_API_KEY ONLY in env
    secret_gemini = "AIza-ephemeral-secret-abc123"
    r_gem = client.post(
        "/api/runs",
        headers=HEADERS,
        json={
            "dataset_path": str(wl_path),
            "run_name": "gemini_prefix_test",
            "model": "gemini-helium",
            "preset": "gemini",
            "api_key": secret_gemini,
        },
    )
    assert r_gem.status_code == 201
    b_gem = r_gem.json()
    cmd_gem = spawned[-1]["cmd"]
    env_gem = spawned[-1]["kwargs"].get("env")
    assert cmd_gem[cmd_gem.index("--preset") + 1] == "gemini"
    assert cmd_gem[cmd_gem.index("--model") + 1] == "gemini/gemini-helium"
    assert env_gem is not None and env_gem["GEMINI_API_KEY"] == secret_gemini
    assert secret_gemini not in json.dumps(b_gem)
    assert secret_gemini not in (Path(b_gem["run_dir"]) / ".ui_launched.json").read_text(encoding="utf-8")

    # Case C: Gemini preset with vertex_ai/ keeps vertex_ai/ untouched!
    r_vtx = client.post(
        "/api/runs",
        headers=HEADERS,
        json={
            "dataset_path": str(wl_path),
            "run_name": "gemini_vertex_test",
            "model": "vertex_ai/gemini-2.5-pro",
            "preset": "gemini",
        },
    )
    assert r_vtx.status_code == 201
    assert spawned[-1]["cmd"][spawned[-1]["cmd"].index("--model") + 1] == "vertex_ai/gemini-2.5-pro"

    # Case D: Anthropic & OpenAI presets prefix cleanly & inject respective env vars ONLY
    secret_ant = "sk-ant-ephemeral-777"
    r_ant = client.post(
        "/api/runs",
        headers=HEADERS,
        json={
            "dataset_path": str(wl_path),
            "run_name": "anthropic_test",
            "model": "claude-opus-4-6",
            "preset": "anthropic",
            "api_key": secret_ant,
        },
    )
    assert r_ant.status_code == 201
    cmd_ant = spawned[-1]["cmd"]
    assert cmd_ant[cmd_ant.index("--preset") + 1] == "anthropic"
    assert cmd_ant[cmd_ant.index("--model") + 1] == "anthropic/claude-opus-4-6"
    assert spawned[-1]["kwargs"]["env"]["ANTHROPIC_API_KEY"] == secret_ant
    assert secret_ant not in json.dumps(r_ant.json())

    secret_oai = "sk-openai-ephemeral-555"
    r_oai = client.post(
        "/api/runs",
        headers=HEADERS,
        json={
            "dataset_path": str(wl_path),
            "run_name": "openai_test",
            "model": "gpt-5.4",
            "preset": "openai",
            "api_key": secret_oai,
        },
    )
    assert r_oai.status_code == 201
    cmd_oai = spawned[-1]["cmd"]
    assert cmd_oai[cmd_oai.index("--preset") + 1] == "openai"
    assert cmd_oai[cmd_oai.index("--model") + 1] == "openai/gpt-5.4"
    assert spawned[-1]["kwargs"]["env"]["OPENAI_API_KEY"] == secret_oai
    assert secret_oai not in json.dumps(r_oai.json())

    # Case E: LM Studio with ephemeral key injects LM_STUDIO_API_KEY AND passes --api-key-env NAME (not value!)
    secret_lms = "lms-ephemeral-333"
    r_lms = client.post(
        "/api/runs",
        headers=HEADERS,
        json={
            "dataset_path": str(wl_path),
            "run_name": "lmstudio_key_test",
            "model": "qwen3-32b",
            "preset": "lm-studio",
            "api_key": secret_lms,
        },
    )
    assert r_lms.status_code == 201
    cmd_lms = spawned[-1]["cmd"]
    assert cmd_lms[cmd_lms.index("--preset") + 1] == "lm-studio"
    assert cmd_lms[cmd_lms.index("--api-base") + 1] == DEFAULT_LM_STUDIO_BASE
    assert cmd_lms[cmd_lms.index("--api-key-env") + 1] == "LM_STUDIO_API_KEY"
    assert spawned[-1]["kwargs"]["env"]["LM_STUDIO_API_KEY"] == secret_lms
    assert secret_lms not in json.dumps(r_lms.json())
    assert secret_lms not in json.dumps(cmd_lms)

    # Case F: Defensive stripping of api_key from provider_options + runs_dir.parent/.env fallback
    secret_dotenv_ant = "sk-ant-from-dotenv-only-444"
    (tmp_path / ".env").write_text(
        f"ANTHROPIC_API_KEY={secret_dotenv_ant}\n",
        encoding="utf-8",
    )
    r_dotenv = client.post(
        "/api/runs",
        headers=HEADERS,
        json={
            "dataset_path": str(wl_path),
            "run_name": "dotenv_fallback_test",
            "model": "claude-sonnet-4-6",
            "preset": "anthropic",
            "provider_options": {"api_key": "should-not-write", "temperature": 0.2},
        },
    )
    assert r_dotenv.status_code == 201
    assert spawned[-1]["kwargs"]["env"]["ANTHROPIC_API_KEY"] == secret_dotenv_ant
    cfg_written = json.loads(
        (Path(r_dotenv.json()["run_dir"]) / "provider_config.json").read_text(encoding="utf-8")
    )
    assert "api_key" not in cfg_written
    assert cfg_written == {"temperature": 0.2}
    assert secret_dotenv_ant not in json.dumps(r_dotenv.json())


# ---------------------------------------------------------------------------
# 4. Pure Chronological Descending Run Sorting in list_runs()
# ---------------------------------------------------------------------------


def test_list_runs_pure_chronological_descending_not_status_or_alphabetical_buckets(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    now = time.time()

    def _set_mtime(path: Path, ts: float) -> None:
        os.utime(path, (ts, ts))

    # 1. Oldest (5h ago) — "live" status + alphabetically FIRST ("aaa_old_live")
    r_old_live = runs_dir / "aaa_old_live"
    r_old_live.mkdir()
    (r_old_live / "run.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    (r_old_live / ".ui_launched.json").write_text(
        json.dumps({"launched_by": "cognate_ui", "pid": os.getpid(), "model": "m1"}),
        encoding="utf-8",
    )
    _set_mtime(r_old_live / "run.pid", now - 5 * 3600)
    _set_mtime(r_old_live / ".ui_launched.json", now - 5 * 3600)
    _set_mtime(r_old_live, now - 5 * 3600)

    # 2. 3h ago — "legacy" status ("mmm_legacy")
    r_legacy = runs_dir / "mmm_legacy"
    r_legacy.mkdir()
    (r_legacy / "events.jsonl").write_text('{"kind":"node_started"}\n', encoding="utf-8")
    _set_mtime(r_legacy / "events.jsonl", now - 3 * 3600)
    _set_mtime(r_legacy, now - 3 * 3600)

    # 3. 1h ago — "finalized" status ("bbb_finalized")
    r_final = runs_dir / "bbb_finalized"
    r_final.mkdir()
    _save_cp(FamilyWorkspace(_make_wordlist("fin")), r_final / "checkpoint.json", finalized=True)
    _set_mtime(r_final / "checkpoint.json", now - 1 * 3600)
    _set_mtime(r_final, now - 1 * 3600)

    # 4. Newest (5 min ago) — "crashed" status + alphabetically LAST ("zzz_recent_crashed")
    r_crashed = runs_dir / "zzz_recent_crashed"
    r_crashed.mkdir()
    (r_crashed / ".ui_launched.json").write_text(
        json.dumps({"launched_by": "cognate_ui", "pid": 999999, "model": "m2"}),
        encoding="utf-8",
    )
    (r_crashed / ".exit_status.json").write_text(
        json.dumps({"pid": 999999, "exit_code": 1, "forced_stop": False}),
        encoding="utf-8",
    )
    _set_mtime(r_crashed / ".ui_launched.json", now - 300)
    _set_mtime(r_crashed / ".exit_status.json", now - 300)
    _set_mtime(r_crashed, now - 300)

    app = create_app(runs_dir=runs_dir, datasets_dir=tmp_path / "ds", auth_token=TOKEN)
    client = TestClient(app, base_url=BASE_URL)
    resp = client.get("/api/runs", headers=HEADERS)
    assert resp.status_code == 200
    runs = resp.json()["runs"]
    ids = [r["run_id"] for r in runs]
    statuses = [r["status"] for r in runs]

    # Pure chronological descending order! Recent crashed run is FIRST, old live run is LAST!
    assert ids == [
        "zzz_recent_crashed",
        "bbb_finalized",
        "mmm_legacy",
        "aaa_old_live",
    ]
    assert statuses == ["crashed", "finalized", "legacy", "live"]
