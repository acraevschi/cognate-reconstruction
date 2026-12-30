"""Stateless FastAPI + SSE server for the Cognate Reconstruction Agent UI workbench.

Implements §7.2, §7.4, and §7.5 of ``ui_specification.md``:
- Loopback ``127.0.0.1`` binding by default + ``Host`` / ``Origin`` validation.
- Per-launch 256-bit auth token (``?token=`` -> ``HttpOnly; SameSite=Strict`` cookie +
  ``X-Workbench-Token`` header) enforced across all ``/api/*`` endpoints (except ``/api/health``).
- Composite byte-offset ``Last-Event-ID`` SSE stream (``we:...|ut:...|rq:...|ck:...``)
  with partial-line JSONL tailing and atomic-rename ``checkpoint.json`` detection.
- Strict symlink-resolved path allow-listing (``403`` outside configured roots).
- Server-side ``403`` Read-Only lock on external CLI runs until session-only unlock.
- Zero-Node static SPA serving from ``cognate_reconstruction/ui/static/``.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
from collections.abc import AsyncIterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles

from cognate_reconstruction.ui.dataset_api import (
    PathNotAllowedError,
    convert_custom_dataset_preview,
    inspect_dataset,
    list_local_datasets,
    stage_uploaded_files,
)
from cognate_reconstruction.ui.replay import (
    CompositeCursor,
    _matches_scope,
    compute_revision_diff,
    hydrate_run_stream,
    load_latest_working_board,
    load_snapshot_response,
    read_complete_jsonl_lines,
    resolve_stage_checkpoint_path,
    stat_checkpoint_file,
    ui_trace_dict_to_stream_item,
    workspace_event_dict_to_stream_item,
)
from cognate_reconstruction.ui.run_manager import (
    ExternalRunReadOnlyError,
    InterventionConflictError,
    RunManager,
    RunNotFoundError,
    snapshot_to_newick,
)
from cognate_reconstruction.ui.schemas import (
    AskLinguistAnswerRequest,
    CheckpointHydratedEventDTO,
    CreateRunRequest,
    CreateRunResponse,
    CustomConvertPreviewRequest,
    CustomConvertPreviewResponse,
    DatasetInspectRequest,
    DatasetInspectResponse,
    DatasetUploadResponse,
    EditInterventionRequest,
    EnqueueInterventionRequest,
    FocusShiftRequest,
    HealthResponse,
    HeartbeatEventDTO,
    HierarchicalStage,
    InterventionActionResponse,
    LifecycleControlRequest,
    LifecycleControlResponse,
    LocalDatasetsResponse,
    LocalModelsResponse,
    ProviderPreset,
    RevisionDiffResponse,
    RunDetailResponse,
    RunHistoryResponse,
    RunListResponse,
    RunLivenessInfo,
    SessionInfoResponse,
    SnapshotResponse,
    UnlockSteeringRequest,
    UnlockSteeringResponse,
    WordlistResponse,
    WorkingBoardResponse,
)

AUTH_COOKIE_NAME = "cognate_ui_token"
AUTH_HEADER_NAME = "x-workbench-token"
DEFAULT_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

_SSE_WATCHED_FILENAMES: tuple[str, ...] = (
    "workspace_events.jsonl",
    "ui_trace.jsonl",
    "checkpoint.requests.jsonl",
    "checkpoint.json",
    "interventions_inbox.jsonl",
    "subprocess.stderr.log",
    "run.pid",
    ".exit_status.json",
    "run_summary.json",
)
_TERMINAL_RUN_STATUSES: frozenset[str] = frozenset(
    {"finalized", "stopped", "crashed", "legacy"}
)
_LOCAL_PRESET_DEFAULT_BASES: dict[str, str] = {
    "unsloth-studio": "http://127.0.0.1:8888/v1",
    "lm-studio": "http://127.0.0.1:1234/v1",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _stat_sig(path: Path) -> tuple[int, int, int] | None:
    try:
        st = os.stat(path)
        return (st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _compute_run_stat_signature(
    run_dir: Path,
    cp_path: Path,
) -> tuple[tuple[int, int, int] | None, ...]:
    """Lightweight stat-only fingerprint across run files (zero file opens / zero JSON parses)."""
    sigs = [_stat_sig(run_dir / name) for name in _SSE_WATCHED_FILENAMES]
    if cp_path != run_dir / "checkpoint.json":
        sigs.append(_stat_sig(cp_path))
    return tuple(sigs)


def _stable_liveness_signature(liveness: RunLivenessInfo) -> str:
    """Serialize liveness excluding volatile ``seconds_since_activity`` to prevent spurious SSE frames."""
    return json.dumps(
        liveness.model_dump(mode="json", exclude={"seconds_since_activity"}),
        sort_keys=True,
        separators=(",", ":"),
    )


def _validate_loopback_base_url(raw_url: str) -> str:
    """Strict SSRF guard allowing ONLY loopback ``127.0.0.1`` / ``localhost`` / ``::1`` URLs."""
    cleaned = raw_url.strip()
    try:
        parsed = urlparse(cleaned)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid api_base URL: {raw_url!r}") from exc
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(
            status_code=403,
            detail=f"SSRF guard: unsupported URL scheme {parsed.scheme!r}; only http/https loopback URLs are allowed.",
        )
    if parsed.username or parsed.password:
        raise HTTPException(
            status_code=403,
            detail="SSRF guard: credentials in api_base URL are not allowed.",
        )
    host = (parsed.hostname or "").strip().lower()
    if host not in DEFAULT_LOOPBACK_HOSTS:
        raise HTTPException(
            status_code=403,
            detail=(
                f"SSRF guard: host {host!r} is not allowed. "
                "Local model discovery only permits 127.0.0.1, localhost, or ::1."
            ),
        )
    return cleaned.rstrip("/")


def _extract_host_without_port(raw_host: str) -> str:
    cleaned = raw_host.strip().lower()
    if not cleaned:
        return ""
    if cleaned.startswith("["):
        end = cleaned.find("]")
        if end != -1:
            return cleaned[1:end]
    host, _, _ = cleaned.partition(":")
    return host


def _extract_origin_host(raw_origin: str) -> str | None:
    try:
        parsed = urlparse(raw_origin.strip())
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https"):
        return None
    if not parsed.hostname:
        return None
    return parsed.hostname.lower()


def _format_sse_frame(event_name: str, data_json: str, *, event_id: str) -> str:
    return f"id: {event_id}\nevent: {event_name}\ndata: {data_json}\n\n"


def create_app(
    *,
    runs_dir: str | Path = "./runs",
    explicit_runs: Sequence[str | Path] = (),
    datasets_dir: str | Path | None = "./data/lexibank",
    examples_dir: str | Path | None = "./examples",
    synthphylo_roots: Sequence[str | Path] = (),
    upload_staging_dir: str | Path | None = None,
    auth_token: str | None = None,
    bind_host: str = "127.0.0.1",
    allowed_hosts: Sequence[str] | None = None,
    static_dir: str | Path | None = None,
    run_manager: RunManager | None = None,
    dev_mode: bool = False,
) -> FastAPI:
    """Build and configure the stateless FastAPI workbench application."""
    resolved_token = auth_token or secrets.token_urlsafe(32)
    effective_hosts = set(DEFAULT_LOOPBACK_HOSTS)
    if bind_host and bind_host not in ("0.0.0.0", "::"):
        effective_hosts.add(bind_host.strip().lower())
    if allowed_hosts:
        effective_hosts.update(h.strip().lower() for h in allowed_hosts if h.strip())

    manager = run_manager or RunManager(
        runs_dir=runs_dir,
        explicit_runs=explicit_runs,
        datasets_dir=datasets_dir,
        examples_dir=examples_dir,
        synthphylo_roots=synthphylo_roots,
        upload_staging_dir=upload_staging_dir,
    )

    resolved_static = (
        Path(static_dir).expanduser().resolve()
        if static_dir is not None
        else (Path(__file__).resolve().parent / "static")
    )

    app = FastAPI(
        title="Cognate Reconstruction Agent UI",
        version="0.2.0",
        docs_url=("/api/docs" if dev_mode else None),
        redoc_url=None,
    )
    app.state.auth_token = resolved_token
    app.state.run_manager = manager
    app.state.allowed_hosts = frozenset(effective_hosts)
    app.state.static_dir = resolved_static

    def _token_valid(candidate: str | None) -> bool:
        if not candidate or not isinstance(candidate, str):
            return False
        return secrets.compare_digest(candidate, resolved_token)

    @app.middleware("http")
    async def _security_middleware(request: Request, call_next: Any) -> Response:
        # 1. Host header validation (DNS rebinding guard)
        raw_host = request.headers.get("host", "")
        host_name = _extract_host_without_port(raw_host)
        if host_name not in effective_hosts:
            return JSONResponse(
                status_code=403,
                content={"detail": f"Disallowed Host header: {raw_host!r}"},
            )

        # 2. Origin header validation (CSRF / cross-origin guard)
        raw_origin = request.headers.get("origin")
        if raw_origin is not None:
            origin_host = _extract_origin_host(raw_origin)
            if origin_host is None or origin_host not in effective_hosts:
                return JSONResponse(
                    status_code=403,
                    content={"detail": f"Disallowed Origin header: {raw_origin!r}"},
                )

        # 3. Query-string ?token= -> HttpOnly; SameSite=Strict cookie bootstrap
        query_token = request.query_params.get("token")
        header_token = request.headers.get(AUTH_HEADER_NAME)
        cookie_token = request.cookies.get(AUTH_COOKIE_NAME)

        path = request.url.path
        is_api = path.startswith("/api/")
        is_health = path == "/api/health"

        if not is_api and query_token is not None:
            if not _token_valid(query_token):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Invalid session launch token."},
                )
            # Strip token from URL via 302 redirect while setting HttpOnly; SameSite=Strict cookie
            remaining_params = [
                (k, v) for k, v in request.query_params.multi_items() if k != "token"
            ]
            target_url = path
            if remaining_params:
                target_url = f"{path}?{urlencode(remaining_params)}"
            resp = RedirectResponse(url=target_url, status_code=302)
            resp.set_cookie(
                key=AUTH_COOKIE_NAME,
                value=resolved_token,
                httponly=True,
                samesite="strict",
                secure=False,
                path="/",
            )
            return resp

        if is_api and not is_health:
            authenticated = (
                _token_valid(header_token)
                or _token_valid(cookie_token)
                or _token_valid(query_token)
            )
            if not authenticated:
                return JSONResponse(
                    status_code=401,
                    content={
                        "detail": "Authentication required. Open the tokenized launch URL or pass X-Workbench-Token."
                    },
                )

        response: Response = await call_next(request)

        # If authenticated via ?token= on an API call, persist the HttpOnly cookie too.
        if is_api and not is_health and _token_valid(query_token) and not _token_valid(cookie_token):
            response.set_cookie(
                key=AUTH_COOKIE_NAME,
                value=resolved_token,
                httponly=True,
                samesite="strict",
                secure=False,
                path="/",
            )
        return response

    # ------------------------------------------------------------------
    # Exception Translation Helpers
    # ------------------------------------------------------------------

    def _raise_http(exc: Exception) -> None:
        if isinstance(exc, (PathNotAllowedError, ExternalRunReadOnlyError)):
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if isinstance(exc, InterventionConflictError):
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if isinstance(exc, (RunNotFoundError, FileNotFoundError, KeyError)):
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if isinstance(exc, ValueError):
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        raise exc

    # ------------------------------------------------------------------
    # Health & Session Bootstrap
    # ------------------------------------------------------------------

    @app.get("/api/health", response_model=HealthResponse)
    async def api_health() -> HealthResponse:
        return HealthResponse(ok=True, version="0.2.0", auth_required=True)

    @app.get("/api/session", response_model=SessionInfoResponse)
    def api_session() -> SessionInfoResponse:
        run_list = manager.list_runs()
        explicit_ids = [
            r.run_id
            for r in run_list.runs
            if Path(r.run_dir).resolve() in manager.explicit_runs
        ]
        return SessionInfoResponse(
            authenticated=True,
            runs_dir=str(manager.runs_dir),
            datasets_dir=(str(manager.datasets_dir) if manager.datasets_dir else None),
            default_run_id=manager.default_run_id or (explicit_ids[0] if explicit_ids else None),
            explicit_run_ids=explicit_ids,
        )

    # ------------------------------------------------------------------
    # Local Provider Model Discovery (Strict Loopback SSRF Guard)
    # ------------------------------------------------------------------

    @app.get("/api/providers/local-models", response_model=LocalModelsResponse)
    def api_local_models(
        preset: ProviderPreset = Query(default="unsloth-studio"),
        api_base: str | None = Query(default=None),
    ) -> LocalModelsResponse:
        raw_base = (
            api_base.strip()
            if isinstance(api_base, str) and api_base.strip()
            else _LOCAL_PRESET_DEFAULT_BASES.get(preset)
        )
        if not raw_base:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Preset {preset!r} has no default local api_base; "
                    "pass a loopback api_base or use preset=unsloth-studio / lm-studio."
                ),
            )
        base_url = _validate_loopback_base_url(raw_base)
        models_url = f"{base_url}/models"
        try:
            resp = httpx.get(
                models_url,
                headers={"Accept": "application/json"},
                timeout=2.5,
                follow_redirects=False,
            )
        except Exception as exc:
            return LocalModelsResponse(
                ok=False,
                api_base=base_url,
                models=[],
                loaded_models=[],
                error=f"Could not reach local model server at {base_url}: {exc}",
            )

        if resp.status_code < 200 or resp.status_code >= 300:
            return LocalModelsResponse(
                ok=False,
                api_base=base_url,
                models=[],
                loaded_models=[],
                error=f"Local model server returned HTTP {resp.status_code} for {models_url}.",
            )

        try:
            payload = resp.json()
        except Exception as exc:
            return LocalModelsResponse(
                ok=False,
                api_base=base_url,
                models=[],
                loaded_models=[],
                error=f"Invalid JSON from {models_url}: {exc}",
            )

        raw_entries: list[Any] = []
        if isinstance(payload, dict):
            if isinstance(payload.get("data"), list):
                raw_entries = payload["data"]
            elif isinstance(payload.get("models"), list):
                raw_entries = payload["models"]
        elif isinstance(payload, list):
            raw_entries = payload

        loaded: list[str] = []
        others: list[str] = []
        seen: set[str] = set()
        for entry in raw_entries:
            if isinstance(entry, str) and entry.strip():
                mid = entry.strip()
                if mid not in seen:
                    seen.add(mid)
                    others.append(mid)
            elif isinstance(entry, dict):
                raw_id = entry.get("id") or entry.get("name")
                if not raw_id:
                    continue
                mid = str(raw_id).strip()
                if not mid or mid in seen:
                    continue
                seen.add(mid)
                if entry.get("loaded") is True:
                    loaded.append(mid)
                else:
                    others.append(mid)

        ordered_models = [*loaded, *others]
        return LocalModelsResponse(
            ok=True,
            api_base=base_url,
            models=ordered_models,
            loaded_models=loaded,
            error=None,
        )

    # ------------------------------------------------------------------
    # Runs Discovery, Creation, Unlock & Metadata (§7.5)
    # ------------------------------------------------------------------

    @app.get("/api/runs", response_model=RunListResponse)
    def api_list_runs() -> RunListResponse:
        return manager.list_runs()

    @app.post("/api/runs", response_model=CreateRunResponse, status_code=201)
    def api_create_run(req: CreateRunRequest) -> CreateRunResponse:
        try:
            return manager.launch_run(req)
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.post(
        "/api/runs/{run_id}/unlock-steering",
        response_model=UnlockSteeringResponse,
    )
    def api_unlock_steering(
        run_id: str,
        req: UnlockSteeringRequest | None = None,
    ) -> UnlockSteeringResponse:
        if req is not None and not req.acknowledged_blind_warning:
            raise HTTPException(
                status_code=400,
                detail="Must acknowledge Blind Benchmark Warning to unlock external steering.",
            )
        try:
            return manager.unlock_external_steering(run_id)
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.get("/api/runs/{run_id}", response_model=RunDetailResponse)
    def api_get_run(run_id: str) -> RunDetailResponse:
        try:
            return manager.get_run_detail(run_id)
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.get("/api/runs/{run_id}/board", response_model=WorkingBoardResponse)
    def api_get_run_board(
        run_id: str,
        rev: int | None = Query(default=None, ge=0),
        stage: HierarchicalStage = Query(default="single"),
        subsession: str | None = Query(default=None),
    ) -> WorkingBoardResponse:
        try:
            return manager.get_working_board(
                run_id, stage=stage, subsession_id=subsession, rev=rev
            )
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.get("/api/runs/{run_id}/history", response_model=RunHistoryResponse)
    def api_get_run_history(
        run_id: str,
        stage: HierarchicalStage = Query(default="single"),
        subsession: str | None = Query(default=None),
    ) -> RunHistoryResponse:
        try:
            run_dir = manager.resolve_run_dir(run_id)
            items, cursor, from_fallback = hydrate_run_stream(
                run_dir,
                manager.replay_cache,
                stage=stage,
                subsession_id=subsession,
            )
            return RunHistoryResponse(
                run_id=run_id,
                stage=stage,
                subsession_id=subsession,
                items=items,
                cursor=cursor.encode(),
                hydrated_from_fallback=from_fallback,
            )
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.get("/api/runs/{run_id}/wordlist", response_model=WordlistResponse)
    def api_get_run_wordlist(
        run_id: str,
        stage: HierarchicalStage = Query(default="single"),
        subsession: str | None = Query(default=None),
    ) -> WordlistResponse:
        try:
            return manager.get_wordlist(
                run_id, stage=stage, subsession_id=subsession
            )
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    # ------------------------------------------------------------------
    # Lossless Snapshot, rev A vs rev B Diff & Allow-Listed Artifacts
    # ------------------------------------------------------------------

    @app.get("/api/runs/{run_id}/snapshot", response_model=SnapshotResponse)
    def api_get_snapshot(
        run_id: str,
        rev: int | None = Query(default=None, ge=0),
        stage: HierarchicalStage = Query(default="single"),
        subsession: str | None = Query(default=None),
    ) -> SnapshotResponse:
        try:
            run_dir = manager.resolve_run_dir(run_id)
            return load_snapshot_response(
                run_dir,
                manager.replay_cache,
                rev=rev,
                stage=stage,
                subsession_id=subsession,
            )
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.get("/api/runs/{run_id}/diff", response_model=RevisionDiffResponse)
    def api_get_diff(
        run_id: str,
        from_rev: int = Query(..., ge=0),
        to_rev: int = Query(..., ge=0),
        stage: HierarchicalStage = Query(default="single"),
        subsession: str | None = Query(default=None),
    ) -> RevisionDiffResponse:
        try:
            run_dir = manager.resolve_run_dir(run_id)
            cp_path = resolve_stage_checkpoint_path(
                run_dir, stage=stage, subsession_id=subsession
            )
            cached = manager.replay_cache.get_or_load(cp_path)
            if cached is None:
                raise FileNotFoundError(
                    f"Checkpoint not available for diff on run {run_id!r}."
                )
            if from_rev not in cached.snapshots_by_rev:
                raise KeyError(f"from_rev={from_rev} not found.")
            if to_rev not in cached.snapshots_by_rev:
                raise KeyError(f"to_rev={to_rev} not found.")
            return compute_revision_diff(
                cached.snapshots_by_rev[from_rev],
                cached.snapshots_by_rev[to_rev],
                stage=stage,
                subsession_id=subsession,
            )
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.get("/api/runs/{run_id}/artifacts/{name:path}")
    def api_get_artifact(run_id: str, name: str) -> Response:
        try:
            run_dir, artifact_path = manager.resolve_artifact_path(run_id, name)
            if name == "tree.nwk" and not artifact_path.is_file():
                cp_path = run_dir / "checkpoint.json"
                cached = manager.replay_cache.get_or_load(cp_path)
                if cached is None or cached.checkpoint.workspace_session is None:
                    raise FileNotFoundError("No checkpoint available to export tree.nwk.")
                nwk = snapshot_to_newick(cached.checkpoint.workspace_session.latest_snapshot)
                return PlainTextResponse(
                    content=nwk + "\n",
                    media_type="text/plain; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{run_id}.nwk"'},
                )
            if not artifact_path.is_file():
                raise FileNotFoundError(f"Artifact {name!r} does not exist for run {run_id!r}.")
            media_type = (
                "application/json"
                if artifact_path.suffix.lower() == ".json"
                else "text/plain; charset=utf-8"
            )
            return FileResponse(
                path=artifact_path,
                media_type=media_type,
                filename=artifact_path.name,
            )
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    # ------------------------------------------------------------------
    # Unified Composite-Cursor SSE Stream (§7.2, §7.5)
    # ------------------------------------------------------------------

    @app.get("/api/runs/{run_id}/stream")
    async def api_stream_run(
        request: Request,
        run_id: str,
        stage: HierarchicalStage = Query(default="single"),
        subsession: str | None = Query(default=None),
        last_event_id: str | None = Query(default=None),
        poll_interval: float = Query(default=0.25, ge=0.05, le=5.0),
        once: bool = Query(default=False),
    ) -> StreamingResponse:
        try:
            run_dir = manager.resolve_run_dir(run_id)
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

        raw_cursor = request.headers.get("last-event-id") or last_event_id
        cursor = CompositeCursor.parse(raw_cursor)

        we_path = run_dir / "workspace_events.jsonl"
        ut_path = run_dir / "ui_trace.jsonl"
        rq_path = run_dir / "checkpoint.requests.jsonl"
        cp_path = resolve_stage_checkpoint_path(
            run_dir, stage=stage, subsession_id=subsession
        )

        async def _event_generator() -> AsyncIterator[str]:
            nonlocal cursor
            last_cp_stamp = (
                stat_checkpoint_file(cp_path) if cursor.ck > 0 else None
            )
            if last_cp_stamp is not None and last_cp_stamp[1] != cursor.ck:
                last_cp_stamp = None
            last_stat_sig: tuple[tuple[int, int, int] | None, ...] | None = None
            last_liveness_sig: str | None = None
            last_liveness_obj: RunLivenessInfo | None = None
            last_board_json: str | None = None
            last_liveness_check = 0.0
            last_heartbeat = time.monotonic()
            first_sweep = True

            while True:
                if await request.is_disconnected():
                    break

                now_mono = time.monotonic()
                cur_stat_sig = _compute_run_stat_signature(run_dir, cp_path)
                stat_changed = first_sweep or (cur_stat_sig != last_stat_sig)
                is_terminal = (
                    last_liveness_obj is not None
                    and last_liveness_obj.status in _TERMINAL_RUN_STATUSES
                    and not last_liveness_obj.pid_alive
                )

                emitted_any = False
                liveness_checked_this_sweep = False

                if stat_changed:
                    last_stat_sig = cur_stat_sig

                    # 1. workspace_events.jsonl (partial-line safe byte-offset tail)
                    we_rows, new_we_off = await asyncio.to_thread(
                        read_complete_jsonl_lines, we_path, cursor.we
                    )
                    for end_off, raw in we_rows:
                        cursor = CompositeCursor(
                            we=end_off, ut=cursor.ut, rq=cursor.rq, ck=cursor.ck
                        )
                        item = workspace_event_dict_to_stream_item(raw)
                        if _matches_scope(
                            item.stage,
                            item.subsession_id,
                            target_stage=stage,
                            target_subsession=subsession,
                        ):
                            emitted_any = True
                            if item.board is not None:
                                last_board_json = json.dumps(
                                    item.board, sort_keys=True, separators=(",", ":")
                                )
                            yield _format_sse_frame(
                                "workspace_event",
                                item.model_dump_json(),
                                event_id=cursor.encode(),
                            )
                    if new_we_off != cursor.we:
                        cursor = CompositeCursor(
                            we=new_we_off, ut=cursor.ut, rq=cursor.rq, ck=cursor.ck
                        )

                    # 2. ui_trace.jsonl (partial-line safe byte-offset tail)
                    ut_rows, new_ut_off = await asyncio.to_thread(
                        read_complete_jsonl_lines, ut_path, cursor.ut
                    )
                    for end_off, raw in ut_rows:
                        cursor = CompositeCursor(
                            we=cursor.we, ut=end_off, rq=cursor.rq, ck=cursor.ck
                        )
                        try:
                            item = ui_trace_dict_to_stream_item(raw)
                        except Exception:
                            continue
                        if _matches_scope(
                            item.stage,
                            item.subsession_id,
                            target_stage=stage,
                            target_subsession=subsession,
                        ):
                            emitted_any = True
                            yield _format_sse_frame(
                                "ui_trace",
                                item.model_dump_json(),
                                event_id=cursor.encode(),
                            )
                    if new_ut_off != cursor.ut:
                        cursor = CompositeCursor(
                            we=cursor.we, ut=new_ut_off, rq=cursor.rq, ck=cursor.ck
                        )

                    # 3. checkpoint.requests.jsonl -> usage_update
                    rq_rows, new_rq_off = await asyncio.to_thread(
                        read_complete_jsonl_lines, rq_path, cursor.rq
                    )
                    if rq_rows or new_rq_off != cursor.rq:
                        cursor = CompositeCursor(
                            we=cursor.we, ut=cursor.ut, rq=new_rq_off, ck=cursor.ck
                        )
                        if rq_rows:
                            usage_dto = await asyncio.to_thread(
                                manager.get_usage_update, run_id
                            )
                            emitted_any = True
                            yield _format_sse_frame(
                                "usage_update",
                                usage_dto.model_dump_json(),
                                event_id=cursor.encode(),
                            )

                    # 4. checkpoint.json atomic-rename watcher (st_ino, st_mtime_ns, st_size)
                    cur_stamp = stat_checkpoint_file(cp_path)
                    if cur_stamp is not None and cur_stamp != last_cp_stamp:
                        try:
                            snap_resp = await asyncio.to_thread(
                                load_snapshot_response,
                                run_dir,
                                manager.replay_cache,
                                rev=None,
                                stage=stage,
                                subsession_id=subsession,
                            )
                            last_cp_stamp = cur_stamp
                            cursor = CompositeCursor(
                                we=cursor.we,
                                ut=cursor.ut,
                                rq=cursor.rq,
                                ck=cur_stamp[1],
                            )
                            liveness_now = await asyncio.to_thread(
                                manager.get_liveness, run_id
                            )
                            liveness_checked_this_sweep = True
                            last_liveness_check = now_mono
                            last_liveness_obj = liveness_now
                            last_liveness_sig = _stable_liveness_signature(liveness_now)
                            is_terminal = (
                                liveness_now.status in _TERMINAL_RUN_STATUSES
                                and not liveness_now.pid_alive
                            )

                            board_resp = await asyncio.to_thread(
                                load_latest_working_board,
                                run_dir,
                                manager.replay_cache,
                                run_id=run_id,
                                stage=stage,
                                subsession_id=subsession,
                            )
                            hyd_evt = CheckpointHydratedEventDTO(
                                watermark=snap_resp.watermark.model_copy(
                                    update={"hydrated_up_to_offset": cursor.encode()}
                                ),
                                available_revs=snap_resp.available_revs,
                                latest_rev=snap_resp.watermark.latest_available_rev,
                                rev_meta=snap_resp.rev_meta,
                                fallback_items_count=0,
                                liveness=liveness_now,
                                latest_board=board_resp.board,
                            )
                            emitted_any = True
                            yield _format_sse_frame(
                                "checkpoint_hydrated",
                                hyd_evt.model_dump_json(),
                                event_id=cursor.encode(),
                            )
                            if board_resp.board is not None:
                                b_json = json.dumps(
                                    board_resp.board,
                                    sort_keys=True,
                                    separators=(",", ":"),
                                )
                                if b_json != last_board_json:
                                    last_board_json = b_json
                                    yield _format_sse_frame(
                                        "board",
                                        board_resp.model_dump_json(),
                                        event_id=cursor.encode(),
                                    )
                        except Exception:
                            pass

                # 5. Liveness delta emission (stat-gated, volatile seconds_since_activity excluded!)
                should_check_liveness = not liveness_checked_this_sweep and (
                    stat_changed
                    or (not is_terminal and (now_mono - last_liveness_check) >= 3.0)
                )
                if should_check_liveness:
                    liveness_now = await asyncio.to_thread(
                        manager.get_liveness, run_id
                    )
                    last_liveness_check = now_mono
                    last_liveness_obj = liveness_now
                    liveness_sig = _stable_liveness_signature(liveness_now)
                    if liveness_sig != last_liveness_sig:
                        last_liveness_sig = liveness_sig
                        emitted_any = True
                        yield _format_sse_frame(
                            "liveness",
                            liveness_now.model_dump_json(),
                            event_id=cursor.encode(),
                        )
                    is_terminal = (
                        liveness_now.status in _TERMINAL_RUN_STATUSES
                        and not liveness_now.pid_alive
                    )

                first_sweep = False

                if once:
                    break

                if not emitted_any and (now_mono - last_heartbeat) >= 15.0:
                    last_heartbeat = now_mono
                    hb = HeartbeatEventDTO(
                        timestamp_utc=_utc_now_iso(),
                        cursor=cursor.encode(),
                    )
                    yield _format_sse_frame(
                        "heartbeat",
                        hb.model_dump_json(),
                        event_id=cursor.encode(),
                    )

                sleep_seconds = max(poll_interval, 3.0) if is_terminal else poll_interval
                await asyncio.sleep(sleep_seconds)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ------------------------------------------------------------------
    # Steering, Interventions, ask_linguist, Focus & Lifecycle Controls
    # ------------------------------------------------------------------

    @app.post(
        "/api/runs/{run_id}/interventions",
        response_model=InterventionActionResponse,
        status_code=201,
    )
    def api_enqueue_intervention(
        run_id: str,
        req: EnqueueInterventionRequest,
    ) -> InterventionActionResponse:
        try:
            return manager.enqueue_intervention(run_id, req)
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.patch(
        "/api/runs/{run_id}/interventions/{msg_id}",
        response_model=InterventionActionResponse,
    )
    def api_edit_intervention(
        run_id: str,
        msg_id: str,
        req: EditInterventionRequest,
    ) -> InterventionActionResponse:
        try:
            return manager.edit_intervention(run_id, msg_id, req)
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.delete(
        "/api/runs/{run_id}/interventions/{msg_id}",
        response_model=InterventionActionResponse,
    )
    def api_cancel_intervention(
        run_id: str,
        msg_id: str,
        subsession: str | None = Query(default=None),
        subsession_id: str | None = Query(default=None),
    ) -> InterventionActionResponse:
        try:
            return manager.cancel_intervention(
                run_id, msg_id, subsession_id=(subsession or subsession_id)
            )
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.post(
        "/api/runs/{run_id}/ask-linguist-answer",
        response_model=LifecycleControlResponse,
    )
    def api_ask_linguist_answer(
        run_id: str,
        req: AskLinguistAnswerRequest,
    ) -> LifecycleControlResponse:
        try:
            return manager.submit_ask_linguist_answer(run_id, req)
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.post(
        "/api/runs/{run_id}/focus",
        response_model=LifecycleControlResponse,
    )
    def api_focus_shift(
        run_id: str,
        req: FocusShiftRequest,
    ) -> LifecycleControlResponse:
        try:
            return manager.request_focus_shift(run_id, req)
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.post(
        "/api/runs/{run_id}/pause",
        response_model=LifecycleControlResponse,
    )
    def api_pause_run(
        run_id: str,
        req: LifecycleControlRequest | None = None,
    ) -> LifecycleControlResponse:
        try:
            return manager.send_lifecycle_action(
                run_id,
                "pause",
                subsession_id=(req.subsession_id if req else None),
            )
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.post(
        "/api/runs/{run_id}/resume",
        response_model=LifecycleControlResponse,
    )
    def api_resume_run(
        run_id: str,
        req: LifecycleControlRequest | None = None,
    ) -> LifecycleControlResponse:
        try:
            return manager.send_lifecycle_action(
                run_id,
                "resume",
                subsession_id=(req.subsession_id if req else None),
            )
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.post(
        "/api/runs/{run_id}/stop",
        response_model=LifecycleControlResponse,
    )
    def api_stop_run(
        run_id: str,
        req: LifecycleControlRequest | None = None,
    ) -> LifecycleControlResponse:
        try:
            return manager.send_lifecycle_action(
                run_id,
                "stop",
                subsession_id=(req.subsession_id if req else None),
                force=(req.force if req else False),
            )
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    # ------------------------------------------------------------------
    # Datasets, Uploads, Paradigms & Custom Format Converter v1 (§6, §7.5)
    # ------------------------------------------------------------------

    @app.get("/api/datasets/local", response_model=LocalDatasetsResponse)
    def api_local_datasets() -> LocalDatasetsResponse:
        return list_local_datasets(
            datasets_dir=manager.datasets_dir,
            examples_dir=manager.examples_dir,
            synthphylo_roots=manager.synthphylo_roots,
            upload_staging_dir=manager.upload_staging_dir,
        )

    @app.post("/api/datasets/inspect", response_model=DatasetInspectResponse)
    def api_inspect_dataset(
        req: DatasetInspectRequest,
    ) -> DatasetInspectResponse:
        try:
            return inspect_dataset(
                req, allowed_roots=manager.allowed_dataset_roots()
            )
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.post("/api/datasets/upload", response_model=DatasetUploadResponse)
    async def api_upload_dataset(
        files: list[UploadFile] = File(...),
        role: str | None = Form(default=None),
        include_paradigms: bool = Form(default=False),
    ) -> DatasetUploadResponse:
        try:
            payloads: list[tuple[str, bytes]] = []
            for upload in files:
                data = await upload.read()
                payloads.append((upload.filename or "uploaded_file", data))
            return await asyncio.to_thread(
                stage_uploaded_files,
                payloads,
                upload_staging_dir=manager.upload_staging_dir,
                allowed_roots=manager.allowed_dataset_roots(),
                role=role,
                include_paradigms=include_paradigms,
            )
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    @app.post(
        "/api/datasets/convert-preview",
        response_model=CustomConvertPreviewResponse,
    )
    def api_convert_preview(
        req: CustomConvertPreviewRequest,
    ) -> CustomConvertPreviewResponse:
        try:
            return convert_custom_dataset_preview(
                req,
                upload_staging_dir=manager.upload_staging_dir,
                allowed_roots=manager.allowed_dataset_roots(),
            )
        except Exception as exc:
            _raise_http(exc)
            raise AssertionError("unreachable")

    # ------------------------------------------------------------------
    # Static SPA Serving (Zero-Node Runtime)
    # ------------------------------------------------------------------

    assets_dir = resolved_static / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
    fonts_dir = resolved_static / "fonts"
    if fonts_dir.is_dir():
        app.mount("/fonts", StaticFiles(directory=str(fonts_dir)), name="fonts")

    def _serve_spa_index() -> Response:
        index_html = resolved_static / "index.html"
        if index_html.is_file():
            return FileResponse(index_html, media_type="text/html; charset=utf-8")
        return HTMLResponse(
            content=(
                "<!doctype html><html><head><title>Cognate Reconstruction Agent UI</title></head>"
                "<body><h1>Cognate Reconstruction Agent UI</h1>"
                "<p>Frontend static bundle is not built yet. Run <code>pnpm build</code> in <code>frontend/</code>.</p>"
                "</body></html>"
            ),
            status_code=200,
        )

    @app.get("/", include_in_schema=False)
    async def spa_root() -> Response:
        return _serve_spa_index()

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str) -> Response:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        # Serve static files strictly inside resolved_static if requested (e.g. favicon.svg)
        candidate = (resolved_static / full_path).resolve()
        if (
            resolved_static in candidate.parents
            and candidate.is_file()
        ):
            return FileResponse(candidate)
        return _serve_spa_index()

    return app


def run_ui_server(
    *,
    runs_dir: str | Path = "./runs",
    explicit_runs: Sequence[str | Path] = (),
    datasets_dir: str | Path | None = "./data/lexibank",
    examples_dir: str | Path | None = "./examples",
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    dev_mode: bool = False,
) -> None:
    """Launch the local FastAPI + Uvicorn server with a fresh 256-bit auth token."""
    import threading as _threading
    import webbrowser

    import uvicorn

    token = secrets.token_urlsafe(32)
    app = create_app(
        runs_dir=runs_dir,
        explicit_runs=explicit_runs,
        datasets_dir=datasets_dir,
        examples_dir=examples_dir,
        auth_token=token,
        bind_host=host,
        dev_mode=dev_mode,
    )

    display_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    launch_url = f"http://{display_host}:{port}/?token={token}"
    print(f"\nCognate Reconstruction Agent UI running at:\n  {launch_url}\n", flush=True)

    if open_browser:
        def _open() -> None:
            time.sleep(0.8)
            try:
                webbrowser.open(launch_url)
            except Exception:
                pass

        _threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(app, host=host, port=port, log_level="info")


__all__ = [
    "AUTH_COOKIE_NAME",
    "AUTH_HEADER_NAME",
    "DEFAULT_LOOPBACK_HOSTS",
    "create_app",
    "run_ui_server",
]
