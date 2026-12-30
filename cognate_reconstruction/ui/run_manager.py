"""Stateless run discovery, detached subprocess execution, PID liveness, and inbox IPC.

Implements §1.2, §7.1, and §7.4 of ``ui_specification.md``:
- Single Subprocess Execution Model: UI-launched runs spawn
  ``cognate-reconstruct infer --mode blind-workspace --ui-trace ...`` with
  ``start_new_session=True`` and write ``run.pid``; FastAPI holds zero orchestrator
  state and server restarts never kill active reconstructions.
- Strict symlink-resolved path allow-listing across ``--runs-dir`` and explicit ``--run``.
- Server-side Read-Only default on external CLI runs (``403 Forbidden``) with
  session-only in-memory unlock and ``inbox_offset`` acknowledgement detection.
- File-backed ``edit_pending`` / ``cancel_pending`` with ``409 Conflict`` if already drained.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from cognate_reconstruction.cli import (
    ANTHROPIC_MODEL_PREFIX,
    DEFAULT_LM_STUDIO_BASE,
    DEFAULT_UNSLOTH_STUDIO_BASE,
    GEMINI_MODEL_PREFIX,
    OPENAI_MODEL_PREFIX,
    _EXPLICIT_ANTHROPIC_PREFIXES,
    _EXPLICIT_GEMINI_PREFIXES,
    _EXPLICIT_OPENAI_PREFIXES,
)
from cognate_reconstruction.schemas.workspace import TreeNodeState, WorkspaceSnapshot
from cognate_reconstruction.ui.dataset_api import (
    PathNotAllowedError,
    materialize_run_input_wordlist,
    resolve_allowed_path,
)
from cognate_reconstruction.ui.provider_api import (
    PROVIDER_SPECS,
    provider_key_env_name,
    resolve_provider_api_key,
)
from cognate_reconstruction.ui.replay import (
    RunReplayCache,
    _enrich_rev_metadata_with_events,
    _extract_event_scope,
    build_working_board_from_checkpoint,
    get_live_board_rev,
    load_checkpoint_atomic,
    load_latest_working_board,
    read_complete_jsonl_lines,
    resolve_stage_checkpoint_path,
    stat_checkpoint_file,
)
from cognate_reconstruction.ui.schemas import (
    AskLinguistAnswerRequest,
    CreateRunRequest,
    CreateRunResponse,
    EditInterventionRequest,
    EnqueueInterventionRequest,
    FocusShiftRequest,
    HierarchicalStage,
    HierarchicalSummaryDTO,
    HierarchicalViewItem,
    InterventionActionResponse,
    LifecycleControlResponse,
    PendingAskLinguistDTO,
    ProviderPreset,
    QueuedInterventionDTO,
    ResumeCheckpointRequest,
    ResumeCheckpointResponse,
    RevisionMetaDTO,
    RunDetailResponse,
    RunKind,
    RunListResponse,
    RunLivenessInfo,
    RunStatus,
    RunSummaryDTO,
    RunUsageSummary,
    UnlockSteeringResponse,
    UsageUpdateEventDTO,
    WordlistResponse,
    WorkingBoardResponse,
)

ALLOWLISTED_ARTIFACT_FILES: frozenset[str] = frozenset(
    {
        "synthphylo_submission.json",
        "substance_v2_audit.json",
        "hierarchical_manifest.json",
        "triage_manifest.json",
        "run_summary.json",
        "reconstruction_result.json",
        "eval_report.json",
        "tree.nwk",
    }
)

_RUN_MARKER_FILES: tuple[str, ...] = (
    "workspace_events.jsonl",
    "checkpoint.json",
    "ui_trace.jsonl",
    ".ui_launched.json",
    "run.pid",
    "run_summary.json",
    "hierarchical_manifest.json",
    "events.jsonl",
    "trajectories.jsonl",
)

VALID_CLI_INFER_PRESETS: frozenset[str] = frozenset(
    {"lm-studio", "unsloth-studio", "gemini", "openai", "anthropic"}
)

_SLUG_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


class ExternalRunReadOnlyError(PermissionError):
    """Raised when a mutating steering/control action targets a locked external/historical run."""


class InterventionConflictError(RuntimeError):
    """Raised (HTTP 409) when editing or cancelling an intervention that was already drained."""


class RunNotFoundError(FileNotFoundError):
    """Raised (HTTP 404) when a requested run_id does not exist."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _mtime_to_iso(mtime: float | None) -> str | None:
    if mtime is None:
        return None
    return datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _is_pid_alive(pid: int | None) -> bool:
    """Zombie-proof POSIX PID liveness check (never reports ``Z <defunct>`` as alive)."""
    if pid is None or pid <= 0:
        return False
    if pid == os.getpid():
        return True
    # Attempt non-blocking reap if this PID is a direct child of the server.
    try:
        waited_pid, _ = os.waitpid(pid, os.WNOHANG)
        if waited_pid == pid:
            return False
    except (ChildProcessError, OSError):
        pass

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists, owned by another user; verify it is not a zombie.
        pass
    except OSError:
        return False

    # Linux /proc/<pid>/stat fast path
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.is_file():
        try:
            raw = proc_stat.read_text(encoding="utf-8", errors="ignore")
            rparen = raw.rfind(")")
            if rparen != -1:
                fields = raw[rparen + 1 :].strip().split()
                if fields and fields[0].upper() in ("Z", "X"):
                    return False
        except OSError:
            pass
        return True

    # macOS / BSD POSIX ps state check (zombies report state starting with 'Z')
    try:
        res = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if res.returncode != 0:
            return False
        state = res.stdout.strip().upper()
        if not state or state.startswith(("Z", "X")):
            return False
    except Exception:
        # Fall back to os.kill(pid, 0) result if ps is unavailable.
        pass
    return True


def _parse_loopback_api_base(raw_url: str | None) -> tuple[bool, str | None, int | None]:
    """Return ``(is_loopback, normalized_url, port)`` for an API base URL."""
    if not raw_url or not isinstance(raw_url, str):
        return False, None, None
    cleaned = raw_url.strip()
    if not cleaned:
        return False, None, None
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return False, None, None
    if parsed.scheme not in ("http", "https"):
        return False, None, None
    host = (parsed.hostname or "").strip().lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        return False, None, None
    return True, cleaned.rstrip("/"), parsed.port


_STDERR_ERROR_LINE_RE = re.compile(
    r"(?:^error\s*:|provider request failed|authentication_configuration|"
    r"traceback\s*\(|(?:value|runtime|key|type|os|connection|timeout|cldfingestion|validation)error\s*:|"
    r"exception\s*:|not reported by|not loaded in|could not query)",
    re.IGNORECASE,
)


def _read_stderr_tail(run_dir: Path, *, max_bytes: int = 2048) -> str | None:
    """Read the last ``max_bytes`` of ``subprocess.stderr.log`` safely."""
    stderr_path = run_dir / "subprocess.stderr.log"
    if not stderr_path.is_file():
        return None
    try:
        size = stderr_path.stat().st_size
        if size <= 0:
            return None
        with stderr_path.open("rb") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
            raw = handle.read(max_bytes)
        text = raw.decode("utf-8", errors="replace").strip()
        return text or None
    except OSError:
        return None


def _extract_last_error(
    stderr_tail: str | None,
    rq_rows: Sequence[Mapping[str, Any]],
    exit_code: int | None,
    *,
    forced_stop: bool = False,
    resumed_after_utc: str | None = None,
) -> str | None:
    """Extract a crisp 1-line error summary from stderr tail, request journal, or exit code."""
    if stderr_tail:
        lines = [ln.strip() for ln in stderr_tail.splitlines() if ln.strip()]
        for ln in reversed(lines):
            if _STDERR_ERROR_LINE_RE.search(ln):
                return ln[:300]

    # Inspect the latest request_end event (only treat as active error if no later
    # response succeeded and no newer resume/journal_opened superseded it).
    resumed_after_epoch = _iso_to_timestamp(resumed_after_utc)
    last_req_end: Mapping[str, Any] | None = None
    for rec in reversed(rq_rows):
        ev = rec.get("event")
        if ev == "journal_opened":
            break
        if ev == "request_end":
            if resumed_after_epoch is not None:
                rec_ts = _iso_to_timestamp(
                    str(rec.get("recorded_at")) if rec.get("recorded_at") else None
                )
                if rec_ts is not None and rec_ts < resumed_after_epoch:
                    break
            last_req_end = rec
            break
    if last_req_end is not None and last_req_end.get("outcome") == "error":
        for key in ("error", "error_message", "detail", "reason", "message"):
            val = last_req_end.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:300]
        rstate = str(last_req_end.get("response_state") or "rejected")
        retryable = last_req_end.get("retryable")
        return f"Provider request failed (outcome=error, response_state={rstate}, retryable={retryable})"

    if exit_code is not None and exit_code != 0 and not forced_stop:
        if stderr_tail:
            lines = [ln.strip() for ln in stderr_tail.splitlines() if ln.strip()]
            if lines:
                return lines[-1][:300]
        return f"Subprocess exited with code {exit_code}"
    return None


def _sanitize_run_slug(name: str) -> str:
    cleaned = _SLUG_UNSAFE_RE.sub("_", name.strip()).strip("._-")
    return cleaned or f"run_{uuid.uuid4().hex[:8]}"


def snapshot_to_newick(snapshot: WorkspaceSnapshot) -> str:
    """Serialize a ``WorkspaceSnapshot`` tree topology into a clean Newick string."""
    nodes: Mapping[str, TreeNodeState] = snapshot.nodes

    def _fmt(node_id: str) -> str:
        node = nodes.get(node_id)
        if node is None or node.is_leaf or not node.children:
            return node_id
        inner = ",".join(_fmt(child_id) for child_id in node.children)
        return f"({inner}){node_id}"

    return _fmt("Root") + ";"


def _looks_like_run_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any((path / marker).is_file() for marker in _RUN_MARKER_FILES)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _read_pid_from_run_dir(run_dir: Path) -> int | None:
    pid_file = run_dir / "run.pid"
    if pid_file.is_file():
        try:
            text = pid_file.read_text(encoding="utf-8").strip()
            pid = int(text)
            if pid > 0:
                return pid
        except (OSError, ValueError):
            pass
    # Fallback for external CLI runs: extract latest pid from checkpoint.requests.jsonl
    rq_path = run_dir / "checkpoint.requests.jsonl"
    if rq_path.is_file():
        rows, _ = read_complete_jsonl_lines(rq_path, 0)
        for _, rec in reversed(rows):
            raw_pid = rec.get("pid")
            if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 0:
                return raw_pid
    return None


def _latest_activity_mtime(run_dir: Path) -> float | None:
    mtimes: list[float] = []
    for name in (
        "workspace_events.jsonl",
        "ui_trace.jsonl",
        "checkpoint.requests.jsonl",
        "checkpoint.json",
        "run.pid",
        "run_summary.json",
        "subprocess.stderr.log",
        ".exit_status.json",
        ".ui_launched.json",
        "hierarchical_manifest.json",
        "reconstruction_result.json",
        "events.jsonl",
        "trajectories.jsonl",
    ):
        fp = run_dir / name
        if fp.is_file():
            try:
                mtimes.append(fp.stat().st_mtime)
            except OSError:
                continue
    if mtimes:
        return max(mtimes)
    try:
        return run_dir.stat().st_mtime
    except OSError:
        return None


def _iso_to_timestamp(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _run_sort_timestamp(summary: RunSummaryDTO) -> float:
    ts = _iso_to_timestamp(summary.last_activity_utc)
    if ts is not None:
        return ts
    ts = _iso_to_timestamp(summary.created_utc)
    if ts is not None:
        return ts
    try:
        return Path(summary.run_dir).stat().st_mtime
    except OSError:
        return 0.0


def _append_jsonl_atomic(path: Path, record: Mapping[str, Any]) -> int:
    """Append one compact JSONL line with flush + fsync and return resulting file size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    with path.open("ab") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
        return handle.tell()


def _sanitize_unread_inbox_tail(inbox_path: Path, inbox_offset: int) -> bool:
    """Drop stale unread ``stop`` / ``pause`` records after ``inbox_offset`` atomically.

    Bytes ``0..inbox_offset`` are preserved 100% verbatim so ``InterventionQueue``'s
    restored ``initial_inbox_offset`` remains exact, while unread human text steering
    messages (JSON or plain-text file drops) after ``inbox_offset`` are retained.
    """
    if not inbox_path.is_file():
        return False
    safe_offset = max(0, int(inbox_offset))
    try:
        raw_bytes = inbox_path.read_bytes()
    except OSError:
        return False
    if len(raw_bytes) <= safe_offset:
        return False

    prefix = raw_bytes[:safe_offset]
    tail = raw_bytes[safe_offset:]
    kept_chunks: list[bytes] = []
    changed = False

    for raw_line in tail.splitlines(keepends=True):
        is_complete = raw_line.endswith(b"\n")
        stripped = raw_line.strip()
        if not stripped:
            if is_complete:
                kept_chunks.append(raw_line)
            else:
                changed = True
            continue
        decoded = stripped.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(decoded)
        except json.JSONDecodeError:
            if is_complete:
                # Preserve plain-text human steering drops verbatim.
                kept_chunks.append(raw_line)
            else:
                # Drop unterminated torn trailing fragment safely.
                changed = True
            continue
        if isinstance(parsed, dict) and parsed.get("action") in ("stop", "pause"):
            changed = True
            continue
        if is_complete:
            kept_chunks.append(raw_line)
        else:
            kept_chunks.append(raw_line + b"\n")
            changed = True

    if not changed:
        return False

    new_bytes = prefix + b"".join(kept_chunks)
    tmp_path = inbox_path.with_name(f".interventions_inbox.{uuid.uuid4().hex}.tmp")
    with tmp_path.open("wb") as handle:
        handle.write(new_bytes)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, inbox_path)
    return True


def _rotate_subprocess_logs(run_dir: Path) -> None:
    """Rotate non-empty ``subprocess.{stderr,stdout}.log`` before resuming a run."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    for stream_name in ("stderr", "stdout"):
        log_path = run_dir / f"subprocess.{stream_name}.log"
        if not log_path.is_file():
            continue
        try:
            if log_path.stat().st_size <= 0:
                continue
            rotated = run_dir / f"subprocess.{stream_name}.prev_{stamp}.log"
            if rotated.exists():
                rotated = (
                    run_dir
                    / f"subprocess.{stream_name}.prev_{stamp}_{uuid.uuid4().hex[:6]}.log"
                )
            os.replace(log_path, rotated)
        except OSError:
            continue


def _build_resume_command(
    base_cmd: Sequence[str],
    *,
    resume_max_turns: int | None = None,
    resume_max_tool_calls: int | None = None,
    ephemeral_key_env_var: str | None = None,
    effective_preset: ProviderPreset | None = None,
) -> list[str]:
    """Derive a clean ``--resume`` CLI command from a saved ``command_preview``."""
    cmd = list(base_cmd)
    if len(cmd) < 2 or not all(isinstance(arg, str) and bool(arg) for arg in cmd):
        raise ValueError("Saved command_preview is invalid and cannot be resumed.")
    cmd[0] = sys.executable

    # Strip any older --resume-max-* flags (both two-token and --flag=val forms).
    cleaned: list[str] = []
    idx = 0
    while idx < len(cmd):
        token = cmd[idx]
        if token.startswith("--resume-max-"):
            if "=" in token:
                idx += 1
            else:
                idx += 2
            continue
        cleaned.append(token)
        idx += 1
    cmd = cleaned

    if "--resume" not in cmd:
        cmd.append("--resume")
    if "--ui-trace" not in cmd:
        cmd.append("--ui-trace")

    if (
        ephemeral_key_env_var is not None
        and effective_preset not in ("gemini", "openai", "anthropic", "unsloth-studio")
        and "--api-key-env" not in cmd
        and not any(tok.startswith("--api-key-env=") for tok in cmd)
    ):
        cmd.extend(["--api-key-env", ephemeral_key_env_var])

    if resume_max_turns is not None:
        cmd.extend(["--resume-max-turns", str(resume_max_turns)])
    if resume_max_tool_calls is not None:
        cmd.extend(["--resume-max-tool-calls", str(resume_max_tool_calls)])
    return cmd


class RunManager:
    """Stateless file-backed manager for run discovery, liveness, launching, and steering IPC."""

    def __init__(
        self,
        *,
        runs_dir: str | Path,
        explicit_runs: Sequence[str | Path] = (),
        datasets_dir: str | Path | None = None,
        examples_dir: str | Path | None = None,
        synthphylo_roots: Sequence[str | Path] = (),
        upload_staging_dir: str | Path | None = None,
        replay_cache: RunReplayCache | None = None,
        popen_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.runs_dir = Path(runs_dir).expanduser().resolve()
        self.explicit_runs: tuple[Path, ...] = tuple(
            Path(p).expanduser().resolve() for p in explicit_runs
        )
        self.datasets_dir: Path | None = (
            Path(datasets_dir).expanduser().resolve()
            if datasets_dir is not None
            else None
        )
        self.examples_dir: Path | None = (
            Path(examples_dir).expanduser().resolve()
            if examples_dir is not None
            else None
        )
        self.synthphylo_roots: tuple[Path, ...] = tuple(
            Path(p).expanduser().resolve() for p in synthphylo_roots
        )
        self.upload_staging_dir: Path = (
            Path(upload_staging_dir).expanduser().resolve()
            if upload_staging_dir is not None
            else (self.runs_dir / ".ui_uploads").resolve()
        )
        self.replay_cache = replay_cache or RunReplayCache()
        self._popen_factory = popen_factory or subprocess.Popen
        self._lock = threading.RLock()
        # Session-only in-memory set of external run_ids unlocked for file-drop steering.
        self._unlocked_external_runs: set[str] = set()
        # Tracked UI-launched child processes for immediate zombie-free reaping & polling.
        self._active_procs: dict[int, Any] = {}
        self._reaped_exit_codes: dict[int, int] = {}
        self._default_run_id: str | None = None
        if self.explicit_runs:
            mapping = self._discover_run_map()
            first_explicit = self.explicit_runs[0]
            for rid, rpath in mapping.items():
                if rpath == first_explicit:
                    self._default_run_id = rid
                    break

    @property
    def default_run_id(self) -> str | None:
        return self._default_run_id

    def allowed_dataset_roots(self) -> tuple[Path, ...]:
        roots: list[Path] = [self.upload_staging_dir]
        if self.datasets_dir is not None:
            roots.append(self.datasets_dir)
        if self.examples_dir is not None:
            roots.append(self.examples_dir)
        roots.extend(self.synthphylo_roots)
        return tuple(roots)

    def allowed_run_roots(self) -> tuple[Path, ...]:
        return (self.runs_dir, *self.explicit_runs)

    # ------------------------------------------------------------------
    # Discovery & Path Allow-Listing
    # ------------------------------------------------------------------

    def _discover_run_map(self) -> dict[str, Path]:
        discovered: dict[str, Path] = {}
        seen_resolved: set[Path] = set()

        def _register(run_dir: Path, preferred_id: str) -> None:
            resolved = run_dir.resolve()
            if resolved in seen_resolved:
                return
            seen_resolved.add(resolved)
            rid = _sanitize_run_slug(preferred_id)
            if rid in discovered:
                idx = 2
                while f"{rid}_{idx}" in discovered:
                    idx += 1
                rid = f"{rid}_{idx}"
            discovered[rid] = resolved

        # 1. Explicit --run targets first
        for exp in self.explicit_runs:
            if exp.is_dir():
                _register(exp, exp.name)

        # 2. Scan runs_dir (1-2 levels deep; skip hidden/staging/hierarchical subdirs)
        if self.runs_dir.is_dir():
            try:
                children = sorted(self.runs_dir.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                children = []
            for child in children:
                if child.name.startswith(".") or not child.is_dir():
                    continue
                if _looks_like_run_dir(child):
                    _register(child, child.name)
                else:
                    # Scan one level deeper for grouped benchmark dirs (e.g. runs/bench_.../run1_...)
                    try:
                        grand = sorted(child.iterdir(), key=lambda p: p.name.lower())
                    except OSError:
                        continue
                    for gc in grand:
                        if gc.name.startswith(".") or not gc.is_dir():
                            continue
                        if gc.name in ("subsessions", "stage3"):
                            continue
                        if _looks_like_run_dir(gc):
                            _register(gc, f"{child.name}__{gc.name}")

        return discovered

    def resolve_run_dir(self, run_id: str) -> Path:
        """Resolve ``run_id`` strictly within allow-listed run directories."""
        if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
            raise PathNotAllowedError(f"Invalid or disallowed run_id: {run_id!r}")
        run_map = self._discover_run_map()
        target = run_map.get(run_id)
        if target is None:
            # Also reject any symlink/direct path attempt outside allowed roots cleanly.
            candidate = self.runs_dir / run_id
            if candidate.exists() or candidate.is_symlink():
                # Raises PathNotAllowedError (403) if symlink escapes runs_dir!
                resolved = resolve_allowed_path(candidate, self.allowed_run_roots())
                if resolved.is_dir():
                    return resolved
            raise RunNotFoundError(f"Run {run_id!r} not found.")
        return resolve_allowed_path(target, self.allowed_run_roots())

    def resolve_artifact_path(self, run_id: str, artifact_name: str) -> tuple[Path, Path]:
        """Resolve an allow-listed artifact inside ``run_id``; returns ``(run_dir, artifact_path)``."""
        run_dir = self.resolve_run_dir(run_id)
        if (
            not artifact_name
            or "/" in artifact_name
            or "\\" in artifact_name
            or ".." in artifact_name
            or artifact_name not in ALLOWLISTED_ARTIFACT_FILES
        ):
            raise PathNotAllowedError(
                f"Artifact {artifact_name!r} is not in the allow-listed exports."
            )
        target = run_dir / artifact_name
        if target.exists() or target.is_symlink():
            target = resolve_allowed_path(target, (run_dir,))
        return run_dir, target

    # ------------------------------------------------------------------
    # Liveness, Usage, Interventions & Ask-Linguist State Reconstruction
    # ------------------------------------------------------------------

    def _compute_usage_and_active_turn(
        self,
        run_dir: Path,
        cp_session: Any | None,
        run_summary: Mapping[str, Any] | None,
        latest_board: Mapping[str, Any] | None,
    ) -> tuple[RunUsageSummary, int, int, str | None, str | None, str | None]:
        usage = RunUsageSummary()
        turn_count = 0
        tool_call_count = 0
        active_turn_started_utc: str | None = None
        active_model_id: str | None = None
        last_req_event: str | None = None

        if cp_session is not None:
            ut = cp_session.usage_totals
            usage.provider_turn_count = int(ut.provider_turn_count)
            usage.input_tokens = int(ut.input_tokens or 0)
            usage.cached_input_tokens = int(ut.cached_input_tokens or 0)
            usage.output_tokens = int(ut.output_tokens or 0)
            usage.reasoning_output_tokens = int(ut.reasoning_output_tokens or 0)
            usage.total_tokens = int(ut.total_tokens or 0)
            usage.cost_usd = float(cp_session.cumulative_cost_usd or 0.0)
            usage.elapsed_seconds = float(cp_session.cumulative_elapsed_seconds or 0.0)
            usage.compaction_count = int(cp_session.compaction_telemetry.total_compactions)
            turn_count = int(cp_session.turn_count)
            tool_call_count = int(cp_session.tool_call_count)
        elif run_summary is not None:
            ut = run_summary.get("usage_totals") or {}
            if isinstance(ut, Mapping):
                usage.provider_turn_count = int(ut.get("provider_turn_count") or 0)
                usage.input_tokens = int(ut.get("input_tokens") or 0)
                usage.cached_input_tokens = int(ut.get("cached_input_tokens") or 0)
                usage.output_tokens = int(ut.get("output_tokens") or 0)
                usage.reasoning_output_tokens = int(ut.get("reasoning_output_tokens") or 0)
                usage.total_tokens = int(ut.get("total_tokens") or 0)
            usage.cost_usd = float(run_summary.get("total_cost_usd") or 0.0)
            usage.elapsed_seconds = float(run_summary.get("elapsed_seconds") or 0.0)
            turn_count = int(run_summary.get("turn_count") or 0)
            tool_call_count = int(run_summary.get("tool_call_count") or 0)

        if latest_board is not None:
            usage.context_tokens_used = int(latest_board.get("context_tokens_used") or 0)
            usage.context_ceiling_tokens = int(
                latest_board.get("context_ceiling_tokens") or 400_000
            )
            usage.soft_compaction_watermark_tokens = int(
                latest_board.get("soft_compaction_watermark_tokens") or 330_000
            )
            usage.hard_reserve_watermark_tokens = int(
                latest_board.get("hard_reserve_watermark_tokens") or 388_000
            )
            usage.compaction_count = max(
                usage.compaction_count,
                int(latest_board.get("compaction_count") or 0),
            )

        # Supplement live metrics from checkpoint.requests.jsonl
        ui_meta = _read_json_if_exists(run_dir / ".ui_launched.json")
        resumed_after_epoch = _iso_to_timestamp(
            str(ui_meta.get("resumed_utc"))
            if (ui_meta and ui_meta.get("resumed_utc"))
            else None
        )
        rq_path = run_dir / "checkpoint.requests.jsonl"
        rq_dicts: list[dict[str, Any]] = []
        if rq_path.is_file():
            rq_rows, _ = read_complete_jsonl_lines(rq_path, 0)
            rq_dicts = [rec for _, rec in rq_rows]
            open_req_ts: str | None = None
            req_in = req_cached = req_out = req_reas = req_tot = req_turns = 0
            req_cost = req_elapsed = 0.0
            for rec in rq_dicts:
                ev_name = str(rec.get("event") or "")
                last_req_event = ev_name or last_req_event
                if ev_name == "journal_opened":
                    open_req_ts = None
                elif ev_name == "request_start":
                    open_req_ts = str(rec.get("recorded_at") or _utc_now_iso())
                elif ev_name == "request_end":
                    open_req_ts = None
                    if rec.get("outcome") == "response":
                        req_turns += 1
                        if isinstance(rec.get("input_tokens"), int):
                            req_in += rec["input_tokens"]
                            usage.context_tokens_used = max(
                                usage.context_tokens_used, rec["input_tokens"]
                            )
                        if isinstance(rec.get("cached_input_tokens"), int):
                            req_cached += rec["cached_input_tokens"]
                        if isinstance(rec.get("output_tokens"), int):
                            req_out += rec["output_tokens"]
                        if isinstance(rec.get("reasoning_output_tokens"), int):
                            req_reas += rec["reasoning_output_tokens"]
                        if isinstance(rec.get("total_tokens"), int):
                            req_tot += rec["total_tokens"]
                        if isinstance(rec.get("cost_usd"), (int, float)):
                            req_cost += float(rec["cost_usd"])
                        if isinstance(rec.get("duration_seconds"), (int, float)):
                            req_elapsed += float(rec["duration_seconds"])
            if open_req_ts is not None and resumed_after_epoch is not None:
                open_ts_epoch = _iso_to_timestamp(open_req_ts)
                if open_ts_epoch is not None and open_ts_epoch < resumed_after_epoch:
                    open_req_ts = None
            active_turn_started_utc = open_req_ts
            if req_turns > usage.provider_turn_count:
                usage.provider_turn_count = req_turns
                usage.input_tokens = max(usage.input_tokens, req_in)
                usage.cached_input_tokens = max(usage.cached_input_tokens, req_cached)
                usage.output_tokens = max(usage.output_tokens, req_out)
                usage.reasoning_output_tokens = max(
                    usage.reasoning_output_tokens, req_reas
                )
                usage.total_tokens = max(usage.total_tokens, req_tot)
                usage.cost_usd = max(usage.cost_usd, req_cost)
                usage.elapsed_seconds = max(usage.elapsed_seconds, req_elapsed)

        # Infer model_id from .ui_launched.json or ui_trace.jsonl
        if ui_meta and isinstance(ui_meta.get("model"), str):
            active_model_id = ui_meta["model"]
        else:
            ut_path = run_dir / "ui_trace.jsonl"
            if ut_path.is_file():
                ut_rows, _ = read_complete_jsonl_lines(ut_path, 0)
                for _, rec in reversed(ut_rows):
                    if isinstance(rec.get("model_id"), str) and rec["model_id"]:
                        active_model_id = rec["model_id"]
                        break

        return (
            usage,
            turn_count,
            tool_call_count,
            active_turn_started_utc,
            active_model_id,
            last_req_event,
            rq_dicts,
        )

    def _inspect_events_and_interventions(
        self,
        run_dir: Path,
        cp_session: Any | None,
    ) -> tuple[
        str | None,  # last_lifecycle_kind
        bool,  # finalized_in_events
        int,  # live_board_rev
        dict[str, Any] | None,  # latest_board
        int,  # turn_count_from_events
        int,  # tool_calls_from_events
        list[PendingAskLinguistDTO],
        list[QueuedInterventionDTO],
        list[QueuedInterventionDTO],
        float | None,  # last_turn_event_ts_epoch
    ]:
        we_path = run_dir / "workspace_events.jsonl"
        we_rows, _ = read_complete_jsonl_lines(we_path, 0)

        last_lifecycle: str | None = None
        last_lifecycle_ts: str | None = None
        finalized_in_events = False
        live_rev = 0
        latest_board: dict[str, Any] | None = None
        turn_count = 0
        tool_call_count = 0
        pending_asks: dict[tuple[str, str | None], PendingAskLinguistDTO] = {}
        delivered_by_id: dict[str, QueuedInterventionDTO] = {}
        last_turn_ts_str: str | None = None

        ui_meta = _read_json_if_exists(run_dir / ".ui_launched.json")
        max_ask_calls = int((ui_meta or {}).get("max_ask_linguist_calls") or 3)
        asks_used = int(getattr(cp_session, "ask_linguist_calls_used", 0) if cp_session else 0)

        for _, raw in we_rows:
            kind = str(raw.get("kind") or "")
            rev = raw.get("rev")
            if isinstance(rev, int) and not isinstance(rev, bool) and rev > live_rev:
                live_rev = rev
            raw_board = raw.get("board")
            if isinstance(raw_board, Mapping):
                latest_board = dict(raw_board)
            excerpt = raw.get("payload_excerpt")
            stage, sub_id = _extract_event_scope(excerpt)

            if kind == "turn_started":
                turn_count += 1
                last_lifecycle = "live"
                ts_val = raw.get("timestamp_utc")
                if isinstance(ts_val, str):
                    last_turn_ts_str = ts_val
                    last_lifecycle_ts = ts_val
            elif kind == "tool_called":
                tool_call_count += 1
                if raw.get("tool_name") == "ask_linguist":
                    pending_asks.pop((stage, sub_id), None)
            elif kind == "ask_linguist_waiting" and isinstance(excerpt, Mapping):
                cat = str(excerpt.get("question_category") or "root_polarization_tie")
                if cat not in (
                    "root_polarization_tie",
                    "crossing_dialect_continuum",
                    "ambiguous_orthography",
                    "semantic_shift_direction",
                    "contact_history",
                ):
                    cat = "root_polarization_tie"
                pending_asks[(stage, sub_id)] = PendingAskLinguistDTO(
                    event_id=int(raw.get("event_id") or 0) or None,
                    timestamp_utc=str(raw.get("timestamp_utc") or _utc_now_iso()),
                    stage=stage,
                    subsession_id=sub_id,
                    question_category=cat,  # type: ignore[arg-type]
                    rationale=str(excerpt.get("rationale") or ""),
                    what_was_checked_already=str(
                        excerpt.get("what_was_checked_already") or ""
                    ),
                    candidate_options=[
                        str(opt) for opt in (excerpt.get("candidate_options") or ())
                    ],
                    question=str(excerpt.get("question") or raw.get("summary") or ""),
                    calls_used=asks_used,
                    max_calls=max_ask_calls,
                )
                last_lifecycle = "waiting"
                if isinstance(raw.get("timestamp_utc"), str):
                    last_lifecycle_ts = str(raw["timestamp_utc"])
            elif kind in ("session_paused", "compaction_prespill_paused"):
                last_lifecycle = "paused"
                if isinstance(raw.get("timestamp_utc"), str):
                    last_lifecycle_ts = str(raw["timestamp_utc"])
            elif kind == "session_resumed":
                last_lifecycle = "live"
                if isinstance(raw.get("timestamp_utc"), str):
                    last_lifecycle_ts = str(raw["timestamp_utc"])
            elif kind == "session_finalized":
                pending_asks.pop((stage, sub_id), None)
                if stage in ("single", "stitched"):
                    finalized_in_events = True
                    last_lifecycle = "finalized"
                    if isinstance(raw.get("timestamp_utc"), str):
                        last_lifecycle_ts = str(raw["timestamp_utc"])
            elif kind == "human_intervention_injected" and isinstance(excerpt, Mapping):
                iid = str(excerpt.get("intervention_id") or "")
                if iid:
                    src = str(excerpt.get("source") or "web_ui")
                    if src not in ("cli_live", "web_ui", "file_drop", "ask_linguist"):
                        src = "web_ui"
                    raw_turn = excerpt.get("turn_count")
                    delivered_by_id[iid] = QueuedInterventionDTO(
                        intervention_id=iid,
                        timestamp_utc=str(raw.get("timestamp_utc") or _utc_now_iso()),
                        source=src,  # type: ignore[arg-type]
                        text=str(
                            excerpt.get("text")
                            or excerpt.get("text_preview")
                            or raw.get("summary")
                            or ""
                        ),
                        subsession_id=sub_id,
                        status="delivered",
                        delivered_at_rev=(int(rev) if isinstance(rev, int) else None),
                        delivered_at_turn=(
                            int(raw_turn) if isinstance(raw_turn, int) else None
                        ),
                    )

        # Merge delivered interventions persisted in checkpoint.json
        if cp_session is not None:
            for msg in cp_session.human_interventions_log:
                existing = delivered_by_id.get(msg.intervention_id)
                delivered_by_id[msg.intervention_id] = QueuedInterventionDTO(
                    intervention_id=msg.intervention_id,
                    timestamp_utc=msg.timestamp_utc,
                    source=msg.source,
                    text=msg.text,
                    pause_after_delivery=msg.pause_after_delivery,
                    subsession_id=existing.subsession_id if existing else None,
                    status="delivered",
                    delivered_at_rev=msg.delivered_at_rev,
                    delivered_at_turn=(existing.delivered_at_turn if existing else None),
                )

        # Reconstruct pending vs cancelled messages from interventions_inbox.jsonl
        inbox_path = run_dir / "interventions_inbox.jsonl"
        queued_map: dict[str, QueuedInterventionDTO] = {}
        queued_order: list[str] = []
        has_stop_action = False
        if inbox_path.is_file():
            inbox_rows, _ = read_complete_jsonl_lines(inbox_path, 0)
            for idx, (_, rec) in enumerate(inbox_rows, start=1):
                action = rec.get("action")
                if action == "stop":
                    has_stop_action = True
                    continue
                if action == "edit_pending":
                    tid = str(rec.get("intervention_id") or "").strip()
                    new_text = str(rec.get("text") or "").strip()
                    if tid in queued_map and new_text:
                        upd: dict[str, Any] = {"text": new_text}
                        if isinstance(rec.get("pause_after_delivery"), bool):
                            upd["pause_after_delivery"] = rec["pause_after_delivery"]
                        queued_map[tid] = queued_map[tid].model_copy(update=upd)
                elif action == "cancel_pending":
                    tid = str(rec.get("intervention_id") or "").strip()
                    queued_map.pop(tid, None)
                elif action in ("pause", "resume", "stop", "focus_shift", "ask_linguist_answer"):
                    continue
                else:
                    text = str(rec.get("text") or rec.get("message") or "").strip()
                    if not text:
                        continue
                    iid = str(rec.get("intervention_id") or f"inbox_{idx}").strip()
                    if iid in delivered_by_id:
                        continue
                    src = str(rec.get("source") or "web_ui")
                    if src not in ("cli_live", "web_ui", "file_drop", "ask_linguist"):
                        src = "web_ui"
                    raw_sub = rec.get("subsession_id")
                    sub_str = str(raw_sub).strip() if isinstance(raw_sub, str) and raw_sub.strip() else None
                    queued_map[iid] = QueuedInterventionDTO(
                        intervention_id=iid,
                        timestamp_utc=str(rec.get("timestamp_utc") or _utc_now_iso()),
                        source=src,  # type: ignore[arg-type]
                        text=text,
                        pause_after_delivery=bool(rec.get("pause_after_delivery", False)),
                        subsession_id=sub_str,
                        status="queued",
                    )
                    if iid not in queued_order:
                        queued_order.append(iid)

        queued_list = [
            queued_map[iid]
            for iid in queued_order
            if iid in queued_map and iid not in delivered_by_id
        ]
        delivered_list = list(delivered_by_id.values())

        last_turn_epoch: float | None = None
        if last_turn_ts_str:
            try:
                dt = datetime.fromisoformat(last_turn_ts_str.replace("Z", "+00:00"))
                last_turn_epoch = dt.timestamp()
            except ValueError:
                last_turn_epoch = None

        # Ignore stale pre-resume "paused" lifecycle events after a fresh checkpoint resume.
        resumed_epoch = _iso_to_timestamp(
            str(ui_meta.get("resumed_utc"))
            if (ui_meta and ui_meta.get("resumed_utc"))
            else None
        )
        if resumed_epoch is not None and last_lifecycle == "paused":
            lc_epoch = _iso_to_timestamp(last_lifecycle_ts)
            if lc_epoch is None or lc_epoch < resumed_epoch:
                last_lifecycle = "live"

        return (
            last_lifecycle,
            finalized_in_events,
            live_rev,
            latest_board,
            turn_count,
            tool_call_count,
            list(pending_asks.values()),
            queued_list,
            delivered_list,
            last_turn_epoch,
            has_stop_action,
        )

    def _build_hierarchical_summary(self, run_dir: Path) -> HierarchicalSummaryDTO:
        triage_data = _read_json_if_exists(run_dir / "triage_manifest.json")
        manifest_data = _read_json_if_exists(run_dir / "hierarchical_manifest.json")
        subs_dir = run_dir / "subsessions"
        stage3_dir = run_dir / "stage3"

        is_hier = bool(
            triage_data is not None
            or manifest_data is not None
            or (subs_dir.is_dir() and any(subs_dir.iterdir()))
            or stage3_dir.is_dir()
        )
        if not is_hier:
            return HierarchicalSummaryDTO(is_hierarchical=False)

        threshold = int(
            (manifest_data or {}).get("hierarchical_threshold")
            or (triage_data or {}).get("hierarchical_threshold")
            or 15
        )
        subsessions: list[HierarchicalViewItem] = []
        seen_sub_ids: set[str] = set()

        # Populate Stage-2 subsessions from manifest, triage partition, or subsessions/ dir
        if manifest_data and isinstance(manifest_data.get("subsessions"), list):
            for rec in manifest_data["subsessions"]:
                sid = str(rec.get("subsession_id") or "")
                if not sid:
                    continue
                seen_sub_ids.add(sid)
                subsessions.append(
                    HierarchicalViewItem(
                        stage="stage2",
                        subsession_id=sid,
                        clade_id=str(rec.get("clade_id") or sid),
                        label=f"{rec.get('clade_id') or sid} ({sid})",
                        member_leaf_ids=[
                            str(m) for m in (rec.get("member_leaf_ids") or ())
                        ],
                        latest_rev=int(rec.get("final_rev") or 0),
                        finalized=bool(rec.get("finalized", False)),
                        available=(subs_dir / sid / "checkpoint.json").is_file(),
                    )
                )
        elif triage_data and isinstance(triage_data.get("fat_clades"), list):
            for clade in triage_data["fat_clades"]:
                sid = str(clade.get("subsession_id") or "")
                if not sid:
                    continue
                seen_sub_ids.add(sid)
                sub_cp = subs_dir / sid / "checkpoint.json"
                sub_rev = 0
                sub_fin = False
                if sub_cp.is_file():
                    cp_obj, _ = load_checkpoint_atomic(sub_cp)
                    if cp_obj and cp_obj.workspace_session:
                        sub_rev = cp_obj.workspace_session.latest_snapshot.rev
                        sub_fin = cp_obj.workspace_session.finalized
                subsessions.append(
                    HierarchicalViewItem(
                        stage="stage2",
                        subsession_id=sid,
                        clade_id=str(clade.get("clade_id") or sid),
                        label=f"{clade.get('clade_id') or sid} ({sid})",
                        member_leaf_ids=[
                            str(m) for m in (clade.get("member_taxon_ids") or ())
                        ],
                        latest_rev=sub_rev,
                        finalized=sub_fin,
                        available=sub_cp.is_file(),
                    )
                )

        if subs_dir.is_dir():
            for child in sorted(subs_dir.iterdir(), key=lambda p: p.name):
                if child.is_dir() and child.name not in seen_sub_ids:
                    sub_cp = child / "checkpoint.json"
                    sub_rev = 0
                    sub_fin = False
                    if sub_cp.is_file():
                        cp_obj, _ = load_checkpoint_atomic(sub_cp)
                        if cp_obj and cp_obj.workspace_session:
                            sub_rev = cp_obj.workspace_session.latest_snapshot.rev
                            sub_fin = cp_obj.workspace_session.finalized
                    subsessions.append(
                        HierarchicalViewItem(
                            stage="stage2",
                            subsession_id=child.name,
                            clade_id=child.name,
                            label=child.name,
                            latest_rev=sub_rev,
                            finalized=sub_fin,
                            available=sub_cp.is_file(),
                        )
                    )

        stage3_cp = stage3_dir / "checkpoint.json"
        stage3_rev = 0
        stage3_fin = False
        if stage3_cp.is_file():
            s3_obj, _ = load_checkpoint_atomic(stage3_cp)
            if s3_obj and s3_obj.workspace_session:
                stage3_rev = s3_obj.workspace_session.latest_snapshot.rev
                stage3_fin = s3_obj.workspace_session.finalized

        root_cp = run_dir / "checkpoint.json"
        stitched_rev = 0
        stitched_fin = False
        if root_cp.is_file():
            r_obj, _ = load_checkpoint_atomic(root_cp)
            if r_obj and r_obj.workspace_session:
                stitched_rev = r_obj.workspace_session.latest_snapshot.rev
                stitched_fin = r_obj.workspace_session.finalized

        views: list[HierarchicalViewItem] = [
            HierarchicalViewItem(
                stage="stage1",
                subsession_id="stage1",
                label="1. Macro-Triage",
                available=(triage_data is not None),
                finalized=(triage_data is not None),
            ),
            HierarchicalViewItem(
                stage="stage2",
                subsession_id=(subsessions[0].subsession_id if subsessions else None),
                label=f"2. Clades ({len(subsessions)})",
                available=bool(subsessions),
                finalized=bool(subsessions) and all(s.finalized for s in subsessions),
            ),
            HierarchicalViewItem(
                stage="stage3",
                subsession_id="stage3",
                label="3. Root Session",
                latest_rev=stage3_rev,
                finalized=stage3_fin,
                available=stage3_cp.is_file(),
            ),
            HierarchicalViewItem(
                stage="stitched",
                subsession_id=None,
                label="4. Stitched Full Tree",
                latest_rev=stitched_rev,
                finalized=stitched_fin,
                available=root_cp.is_file(),
            ),
        ]
        return HierarchicalSummaryDTO(
            is_hierarchical=True,
            hierarchical_threshold=threshold,
            triage_partition=triage_data,
            manifest=manifest_data,
            views=views,
            subsessions=subsessions,
        )

    def _check_pid_alive(self, pid: int | None) -> tuple[bool, int | None]:
        """Check whether ``pid`` is alive (zombie-proof), returning ``(alive, exit_code)``."""
        if pid is None or pid <= 0:
            return False, None
        with self._lock:
            proc = self._active_procs.get(pid)
            reaped_rc = self._reaped_exit_codes.get(pid)
        if proc is not None:
            poll_fn = getattr(proc, "poll", None)
            if callable(poll_fn):
                try:
                    rc = poll_fn()
                except Exception:
                    rc = None
                if rc is not None:
                    rc_int = int(rc)
                    with self._lock:
                        self._active_procs.pop(pid, None)
                        self._reaped_exit_codes[pid] = rc_int
                    return False, rc_int
                return True, None
        if reaped_rc is not None:
            return False, reaped_rc
        return _is_pid_alive(pid), None

    def _write_exit_status(
        self,
        run_dir: Path,
        *,
        pid: int,
        exit_code: int | None,
        forced_stop: bool = False,
    ) -> None:
        payload: dict[str, Any] = {
            "pid": pid,
            "exit_code": exit_code,
            "exited_utc": _utc_now_iso(),
            "forced_stop": bool(forced_stop),
        }
        try:
            tmp = run_dir / f".exit_status.{uuid.uuid4().hex}.tmp"
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, run_dir / ".exit_status.json")
        except OSError:
            pass

    def _inspect_run_state(
        self,
        run_id: str,
        run_dir: Path,
        *,
        include_detail_extras: bool = False,
    ) -> tuple[RunSummaryDTO, RunLivenessInfo, RunDetailResponse | None]:
        has_we = (run_dir / "workspace_events.jsonl").is_file()
        has_ut = (run_dir / "ui_trace.jsonl").is_file()
        has_rq = (run_dir / "checkpoint.requests.jsonl").is_file()
        cp_path = run_dir / "checkpoint.json"
        has_cp = cp_path.is_file()
        ui_meta = _read_json_if_exists(run_dir / ".ui_launched.json")
        run_summary = _read_json_if_exists(run_dir / "run_summary.json")
        exit_status = _read_json_if_exists(run_dir / ".exit_status.json")

        cached = self.replay_cache.get_or_load(cp_path) if has_cp else None
        cp_session = (
            cached.checkpoint.workspace_session
            if (cached is not None and cached.checkpoint.workspace_session is not None)
            else None
        )

        is_legacy = bool(
            not has_we
            and not has_ut
            and ui_meta is None
            and cp_session is None
            and ((run_dir / "events.jsonl").is_file() or (run_dir / "trajectories.jsonl").is_file())
        )
        is_ui_launched = ui_meta is not None
        is_external = not is_ui_launched and not is_legacy

        (
            last_lifecycle,
            finalized_in_events,
            live_rev,
            latest_board,
            ev_turns,
            ev_calls,
            pending_asks,
            queued_list,
            delivered_list,
            last_turn_epoch,
            has_stop_action,
        ) = self._inspect_events_and_interventions(run_dir, cp_session)

        (
            usage,
            cp_turns,
            cp_calls,
            active_turn_started_utc,
            active_model_id,
            _,
            rq_dicts,
        ) = self._compute_usage_and_active_turn(
            run_dir, cp_session, run_summary, latest_board
        )

        pid = _read_pid_from_run_dir(run_dir)
        pid_alive, tracked_exit_code = self._check_pid_alive(pid)

        exit_code: int | None = tracked_exit_code
        forced_stop = False
        if exit_status is not None:
            es_pid = exit_status.get("pid")
            if pid is None or es_pid is None or es_pid == pid:
                raw_ec = exit_status.get("exit_code")
                if isinstance(raw_ec, int) and not isinstance(raw_ec, bool):
                    exit_code = raw_ec
                forced_stop = bool(exit_status.get("forced_stop", False))

        stderr_tail = _read_stderr_tail(run_dir)
        resumed_after_utc = (
            str(ui_meta.get("resumed_utc"))
            if (ui_meta and ui_meta.get("resumed_utc"))
            else None
        )
        last_error = _extract_last_error(
            stderr_tail,
            rq_dicts,
            exit_code,
            forced_stop=forced_stop,
            resumed_after_utc=resumed_after_utc,
        )

        last_mtime = _latest_activity_mtime(run_dir)
        now = time.time()
        secs_since = round(max(0.0, now - last_mtime), 2) if last_mtime is not None else None

        is_finalized = bool(
            finalized_in_events
            or (cp_session is not None and cp_session.finalized)
            or (run_summary is not None and bool(run_summary.get("finalized")))
        )

        # Determine RunStatus cleanly: dead/zombie PID MUST NEVER fall back to "live"
        status: RunStatus
        if is_legacy:
            status = "legacy"
        elif is_finalized:
            status = "finalized"
        elif pid is not None and not pid_alive:
            if forced_stop:
                status = "stopped"
            elif (exit_code is not None and exit_code != 0) or (
                last_error is not None and run_summary is None
            ):
                status = "crashed"
            elif has_stop_action or run_summary is not None or exit_code == 0:
                status = "stopped"
            else:
                status = "crashed"
        elif pending_asks and (
            pid_alive or (pid is None and secs_since is not None and secs_since < 180.0)
        ):
            status = "waiting"
        elif last_lifecycle == "paused" and (
            pid_alive or (pid is None and secs_since is not None and secs_since < 180.0)
        ):
            status = "paused"
        elif pid_alive or (pid is None and secs_since is not None and secs_since < 60.0):
            status = "live"
        elif forced_stop or run_summary is not None or (has_stop_action and not last_error):
            status = "stopped"
        elif has_we or has_cp or has_ut or has_rq or is_ui_launched:
            status = "crashed"
        else:
            status = "unknown"

        if status == "crashed" and last_error is None and stderr_tail:
            non_empty = [ln.strip() for ln in stderr_tail.splitlines() if ln.strip()]
            if non_empty:
                last_error = non_empty[-1][:300]

        if status != "live":
            active_turn_started_utc = None

        kind: RunKind
        if is_legacy:
            kind = "legacy"
        elif is_ui_launched:
            kind = "ui_launched"
        elif status in ("finalized", "stopped", "crashed") and not pid_alive:
            kind = "historical"
        else:
            kind = "external"

        with self._lock:
            steering_unlocked = run_id in self._unlocked_external_runs

        read_only = bool(
            kind in ("historical", "legacy")
            or status == "finalized"
            or (is_external and not steering_unlocked)
        )

        # Inbox acknowledgement check (§7.1)
        inbox_path = run_dir / "interventions_inbox.jsonl"
        inbox_size = inbox_path.stat().st_size if inbox_path.is_file() else 0
        cp_inbox_offset = int(cp_session.inbox_offset) if cp_session is not None else 0
        inbox_unacked = False
        if inbox_size > cp_inbox_offset and inbox_path.is_file():
            try:
                inbox_mtime = inbox_path.stat().st_mtime
            except OSError:
                inbox_mtime = now
            cp_mtime = cp_path.stat().st_mtime if has_cp else 0.0
            turn_passed_after_write = (
                (last_turn_epoch is not None and last_turn_epoch > inbox_mtime + 0.2)
                or (cp_mtime > inbox_mtime + 0.2)
                or (status == "live" and (now - inbox_mtime) > 15.0)
            )
            if turn_passed_after_write:
                inbox_unacked = True

        hydrated_rev = (
            cp_session.latest_snapshot.rev if cp_session is not None else (0 if has_we else None)
        )
        effective_latest_rev = max(
            hydrated_rev if hydrated_rev is not None else 0,
            live_rev,
        )
        dataset_id: str | None = None
        taxon_count = 0
        concept_count = 0
        include_paradigms = False
        if cp_session is not None:
            dataset_id = cp_session.dataset_id
            taxon_count = len(cp_session.wordlist_input.taxa)
            concept_count = len(cp_session.wordlist_input.concept_ids)
            include_paradigms = bool(cp_session.wordlist_input.include_paradigms)
        elif latest_board is not None:
            dataset_id = str(latest_board.get("dataset_id") or "") or None
            rollups = latest_board.get("node_rollups")
            if isinstance(rollups, list):
                taxon_count = sum(
                    1
                    for r in rollups
                    if isinstance(r, Mapping) and r.get("proto_status") == "leaf"
                )
        elif run_summary is not None:
            dataset_id = str(run_summary.get("dataset_id") or "") or None

        is_hierarchical = bool(
            (run_dir / "hierarchical_manifest.json").is_file()
            or (run_dir / "triage_manifest.json").is_file()
            or (run_dir / "subsessions").is_dir()
            or (run_dir / "stage3").is_dir()
        )

        can_resume_checkpoint = bool(
            has_cp
            and status in ("crashed", "stopped")
            and ui_meta is not None
            and isinstance(ui_meta.get("command_preview"), list)
            and len(ui_meta["command_preview"]) >= 2
            and all(isinstance(arg, str) and bool(arg) for arg in ui_meta["command_preview"])
        )

        summary_dto = RunSummaryDTO(
            run_id=run_id,
            display_name=run_dir.name,
            run_dir=str(run_dir),
            dataset_id=dataset_id,
            model_id=active_model_id,
            kind=kind,
            is_external=is_external,
            read_only=read_only,
            steering_unlocked=steering_unlocked,
            status=status,
            latest_rev=effective_latest_rev,
            hydrated_snapshot_rev=hydrated_rev,
            live_board_rev=live_rev if has_we else hydrated_rev,
            turn_count=max(cp_turns, ev_turns),
            tool_call_count=max(cp_calls, ev_calls),
            taxon_count=taxon_count,
            concept_count=concept_count,
            include_paradigms=include_paradigms,
            is_hierarchical=is_hierarchical,
            has_pending_ask_linguist=bool(pending_asks),
            created_utc=(
                str(ui_meta.get("created_utc"))
                if (ui_meta and ui_meta.get("created_utc"))
                else None
            ),
            last_activity_utc=_mtime_to_iso(last_mtime),
            can_resume_checkpoint=can_resume_checkpoint,
            usage=usage,
        )

        liveness_dto = RunLivenessInfo(
            status=status,
            pid=pid,
            pid_alive=pid_alive,
            last_activity_utc=_mtime_to_iso(last_mtime),
            seconds_since_activity=secs_since,
            has_ui_trace=has_ut,
            has_checkpoint=has_cp,
            has_workspace_events=has_we,
            has_request_journal=has_rq,
            is_legacy_fixed_tree=is_legacy,
            inbox_path=str(inbox_path),
            inbox_size_bytes=inbox_size,
            checkpoint_inbox_offset=cp_inbox_offset,
            inbox_unacknowledged=inbox_unacked,
            active_turn_started_utc=active_turn_started_utc,
            active_model_id=active_model_id,
            last_error=last_error,
            stderr_tail=stderr_tail,
            exit_code=exit_code,
            can_resume_checkpoint=can_resume_checkpoint,
        )

        if not include_detail_extras:
            return summary_dto, liveness_dto, None

        hierarchical = self._build_hierarchical_summary(run_dir)
        available_artifacts = [
            name
            for name in sorted(ALLOWLISTED_ARTIFACT_FILES)
            if (run_dir / name).is_file() or (name == "tree.nwk" and cp_session is not None)
        ]
        available_revs = (
            sorted(cached.snapshots_by_rev.keys())
            if cached is not None
            else ([0] if has_we else [])
        )
        rev_meta: list[RevisionMetaDTO] = (
            _enrich_rev_metadata_with_events(
                cached.rev_metadata,
                run_dir / "workspace_events.jsonl",
            )
            if cached is not None
            else []
        )
        substance_audit = _read_json_if_exists(run_dir / "substance_v2_audit.json")

        effective_latest_board: dict[str, Any] | None = latest_board
        cp_rev = cp_session.latest_snapshot.rev if cp_session is not None else None
        ev_board_rev = (
            int(latest_board.get("rev", 0))
            if isinstance(latest_board, Mapping)
            and isinstance(latest_board.get("rev"), int)
            else -1
        )
        if cp_session is not None and (
            effective_latest_board is None
            or (cp_rev is not None and cp_rev > ev_board_rev)
        ):
            try:
                effective_latest_board = build_working_board_from_checkpoint(cp_session)
            except Exception:
                pass

        detail = RunDetailResponse(
            run=summary_dto,
            liveness=liveness_dto,
            hierarchical=hierarchical,
            pending_ask_linguist=(pending_asks[0] if pending_asks else None),
            pending_ask_linguist_queue=pending_asks,
            queued_interventions=queued_list,
            delivered_interventions=delivered_list,
            available_artifacts=available_artifacts,
            available_revs=available_revs,
            rev_metadata=rev_meta,
            substance_v2_audit=substance_audit,
            latest_board=effective_latest_board,
        )
        return summary_dto, liveness_dto, detail

    def list_runs(self) -> RunListResponse:
        run_map = self._discover_run_map()
        summaries: list[RunSummaryDTO] = []
        for rid, rdir in run_map.items():
            try:
                summary, _, _ = self._inspect_run_state(rid, rdir)
                summaries.append(summary)
            except Exception:
                continue
        # Sort purely chronologically by most recent activity/date descending
        # (last_activity_utc -> created_utc -> run directory mtime), with run_id tie-breaker.
        summaries.sort(key=lambda s: (-_run_sort_timestamp(s), s.run_id.lower()))
        return RunListResponse(
            runs=summaries,
            runs_dir=str(self.runs_dir),
            explicit_runs=[str(p) for p in self.explicit_runs],
        )

    def get_run_detail(self, run_id: str) -> RunDetailResponse:
        run_dir = self.resolve_run_dir(run_id)
        _, _, detail = self._inspect_run_state(
            run_id, run_dir, include_detail_extras=True
        )
        assert detail is not None
        return detail

    def get_liveness(self, run_id: str) -> RunLivenessInfo:
        run_dir = self.resolve_run_dir(run_id)
        _, liveness, _ = self._inspect_run_state(run_id, run_dir)
        return liveness

    def get_usage_update(self, run_id: str) -> UsageUpdateEventDTO:
        run_dir = self.resolve_run_dir(run_id)
        cp_path = run_dir / "checkpoint.json"
        cached = self.replay_cache.get_or_load(cp_path) if cp_path.is_file() else None
        cp_session = (
            cached.checkpoint.workspace_session
            if (cached is not None and cached.checkpoint.workspace_session is not None)
            else None
        )
        run_summary = _read_json_if_exists(run_dir / "run_summary.json")
        _, _, _, latest_board, ev_turns, ev_calls, _, _, _, _, _ = (
            self._inspect_events_and_interventions(run_dir, cp_session)
        )
        (
            usage,
            cp_turns,
            cp_calls,
            active_turn_started_utc,
            active_model_id,
            last_req_event,
            _,
        ) = self._compute_usage_and_active_turn(
            run_dir, cp_session, run_summary, latest_board
        )
        return UsageUpdateEventDTO(
            usage=usage,
            turn_count=max(cp_turns, ev_turns),
            tool_call_count=max(cp_calls, ev_calls),
            active_turn_started_utc=active_turn_started_utc,
            active_model_id=active_model_id,
            last_request_event=last_req_event,
        )

    def get_working_board(
        self,
        run_id: str,
        *,
        stage: HierarchicalStage = "single",
        subsession_id: str | None = None,
        rev: int | None = None,
    ) -> WorkingBoardResponse:
        run_dir = self.resolve_run_dir(run_id)
        return load_latest_working_board(
            run_dir,
            self.replay_cache,
            run_id=run_id,
            stage=stage,
            subsession_id=subsession_id,
            rev=rev,
        )

    def get_wordlist(
        self,
        run_id: str,
        *,
        stage: HierarchicalStage = "single",
        subsession_id: str | None = None,
    ) -> WordlistResponse:
        run_dir = self.resolve_run_dir(run_id)
        cp_path = resolve_stage_checkpoint_path(
            run_dir, stage=stage, subsession_id=subsession_id
        )
        cached = self.replay_cache.get_or_load(cp_path)
        if cached is None or cached.checkpoint.workspace_session is None:
            raise FileNotFoundError(
                f"No checkpoint wordlist available for run {run_id!r} (stage={stage}, subsession={subsession_id})"
            )
        wl = cached.checkpoint.workspace_session.wordlist_input
        return WordlistResponse(
            dataset_id=wl.dataset_id,
            taxa=[t.model_dump(mode="json") for t in wl.taxa],
            concept_ids=list(wl.concept_ids),
            forms=[f.model_dump(mode="json") for f in wl.forms],
            include_paradigms=wl.include_paradigms,
            paradigms=[p.model_dump(mode="json") for p in wl.paradigms],
        )

    # ------------------------------------------------------------------
    # External Run Unlock & Write Guard (§7.4)
    # ------------------------------------------------------------------

    def unlock_external_steering(self, run_id: str) -> UnlockSteeringResponse:
        run_dir = self.resolve_run_dir(run_id)
        summary, _, _ = self._inspect_run_state(run_id, run_dir)
        if summary.kind in ("historical", "legacy") or summary.status == "finalized":
            raise ExternalRunReadOnlyError(
                f"Run {run_id!r} is {summary.kind}/{summary.status} and cannot be steered."
            )
        with self._lock:
            self._unlocked_external_runs.add(run_id)
        inbox_path = run_dir / "interventions_inbox.jsonl"
        return UnlockSteeringResponse(
            run_id=run_id,
            steering_unlocked=True,
            read_only=False,
            inbox_path=str(inbox_path),
            warning=(
                "Blind Benchmark Warning: steering this external CLI run writes to "
                f"{inbox_path} and compromises zero-prior benchmark integrity. "
                "Unlock is session-only and resets when the UI server restarts."
            ),
        )

    def _assert_writable(self, run_id: str) -> tuple[Path, RunSummaryDTO, RunLivenessInfo]:
        run_dir = self.resolve_run_dir(run_id)
        summary, liveness, _ = self._inspect_run_state(run_id, run_dir)
        if summary.read_only:
            if summary.is_external and summary.kind == "external":
                raise ExternalRunReadOnlyError(
                    f"External run {run_id!r} is Read-Only by default. "
                    "Call POST /api/runs/{id}/unlock-steering after reviewing the Blind Benchmark Warning."
                )
            raise ExternalRunReadOnlyError(
                f"Run {run_id!r} is Read-Only (kind={summary.kind}, status={summary.status})."
            )
        return run_dir, summary, liveness

    # ------------------------------------------------------------------
    # Detached Subprocess Launch & Checkpoint Resume (§1.2, §7.1)
    # ------------------------------------------------------------------

    def _resolve_ephemeral_api_key_env(
        self,
        *,
        raw_api_key: str | None,
        preset: ProviderPreset | None,
        model: str,
    ) -> tuple[str | None, str | None]:
        """Resolve ``(api_key, env_var_name)`` strictly for child ``env`` (never persisted)."""
        cleaned_api_key = (
            raw_api_key.strip()
            if isinstance(raw_api_key, str) and raw_api_key.strip()
            else None
        )
        # If no ephemeral api_key was provided and the env var is not already set in
        # os.environ, also check runs_dir.parent/.env so launches/resumes match /api/providers/status.
        if (
            cleaned_api_key is None
            and preset is not None
            and preset in PROVIDER_SPECS
            and (self.runs_dir.parent / ".env").is_file()
        ):
            candidates = PROVIDER_SPECS[preset].key_env_candidates
            if not any((os.environ.get(name) or "").strip() for name in candidates):
                dotenv_key = resolve_provider_api_key(
                    preset, runs_dir=self.runs_dir
                )
                if dotenv_key:
                    cleaned_api_key = dotenv_key

        env_var_name: str | None = (
            provider_key_env_name(preset, model)
            if cleaned_api_key is not None
            else None
        )
        return cleaned_api_key, env_var_name

    def _track_and_reap_process(
        self,
        proc: Any,
        pid: int,
        run_dir: Path,
    ) -> None:
        """Track a launched/resumed child process and attach a zombie-free daemon reaper."""
        with self._lock:
            self._active_procs[pid] = proc
            self._reaped_exit_codes.pop(pid, None)

        if callable(getattr(proc, "wait", None)):
            def _reap_child(p: Any, child_pid: int, rdir: Path) -> None:
                try:
                    rc = int(p.wait())
                except Exception:
                    return
                with self._lock:
                    self._active_procs.pop(child_pid, None)
                    self._reaped_exit_codes[child_pid] = rc
                # Never clobber .exit_status.json if a newer resumed PID now owns rdir.
                current_pid = _read_pid_from_run_dir(rdir)
                if current_pid is not None and current_pid != child_pid:
                    return
                # Preserve forced_stop=True if Force Stop already wrote .exit_status.json.
                existing = _read_json_if_exists(rdir / ".exit_status.json")
                was_forced = bool(
                    existing
                    and existing.get("forced_stop")
                    and existing.get("pid") in (None, child_pid)
                )
                self._write_exit_status(
                    rdir, pid=child_pid, exit_code=rc, forced_stop=was_forced
                )

            threading.Thread(
                target=_reap_child,
                args=(proc, pid, run_dir),
                name=f"reap-run-{pid}",
                daemon=True,
            ).start()

    def launch_run(self, req: CreateRunRequest) -> CreateRunResponse:
        allowed_ds = self.allowed_dataset_roots()
        dataset_path = resolve_allowed_path(req.dataset_path, allowed_ds)
        paradigms_path = (
            resolve_allowed_path(req.paradigms_path, allowed_ds)
            if req.paradigms_path
            else None
        )
        provider_cfg_path = (
            resolve_allowed_path(req.provider_config_path, (*allowed_ds, self.runs_dir))
            if req.provider_config_path
            else None
        )

        self.runs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        base_name = _sanitize_run_slug(
            req.run_name or f"{dataset_path.stem}_{stamp}"
        )
        run_dir = (self.runs_dir / base_name).resolve()
        if run_dir.exists():
            run_dir = (self.runs_dir / f"{base_name}_{uuid.uuid4().hex[:6]}").resolve()
        # Verify final run_dir stays strictly under runs_dir
        resolve_allowed_path(run_dir, (self.runs_dir,))
        run_dir.mkdir(parents=True, exist_ok=True)

        effective_input = materialize_run_input_wordlist(
            dataset_path=dataset_path,
            run_dir=run_dir,
            include_paradigms=req.include_paradigms,
            paradigms_path=paradigms_path,
            selected_taxa=req.selected_taxa,
            selected_concepts=req.selected_concepts,
            partial_priors=req.partial_priors,
            initial_prior_text=req.initial_prior_text,
        )

        merged_opts: dict[str, Any] = {}
        if provider_cfg_path is not None and provider_cfg_path.is_file():
            merged_opts = json.loads(provider_cfg_path.read_text(encoding="utf-8"))
        if req.provider_options:
            merged_opts.update(req.provider_options)

        raw_api_base = (
            req.api_base.strip()
            if isinstance(req.api_base, str) and req.api_base.strip()
            else (
                str(merged_opts.get("api_base")).strip()
                if isinstance(merged_opts.get("api_base"), str)
                and str(merged_opts.get("api_base")).strip()
                else None
            )
        )
        effective_api_base = raw_api_base.rstrip("/") if raw_api_base else None
        effective_preset: ProviderPreset | None = req.preset

        # Defensively auto-detect local preset for loopback URLs so LiteLLM
        # applies openai/ normalization, dummy local api_key, 900s timeout, and
        # never fails with authentication_configuration.
        if effective_preset is None and effective_api_base is not None:
            is_loopback, _, port = _parse_loopback_api_base(effective_api_base)
            if is_loopback:
                effective_preset = "lm-studio" if port == 1234 else "unsloth-studio"

        # Fill canonical local server defaults when omitted (Unsloth :8888, LM Studio :1234).
        if effective_preset == "unsloth-studio" and effective_api_base is None:
            effective_api_base = DEFAULT_UNSLOTH_STUDIO_BASE
        elif effective_preset == "lm-studio" and effective_api_base is None:
            effective_api_base = DEFAULT_LM_STUDIO_BASE

        # Match cli.py cloud model prefix normalization cleanly.
        effective_model = req.model.strip()
        if not effective_model:
            raise ValueError("Model identifier must not be empty.")
        if effective_preset == "gemini" and not effective_model.startswith(
            _EXPLICIT_GEMINI_PREFIXES
        ):
            effective_model = f"{GEMINI_MODEL_PREFIX}{effective_model}"
        elif effective_preset == "openai" and not effective_model.startswith(
            _EXPLICIT_OPENAI_PREFIXES
        ):
            effective_model = f"{OPENAI_MODEL_PREFIX}{effective_model}"
        elif effective_preset == "anthropic" and not effective_model.startswith(
            _EXPLICIT_ANTHROPIC_PREFIXES
        ):
            effective_model = f"{ANTHROPIC_MODEL_PREFIX}{effective_model}"

        # Pass api_base via CLI --api-base rather than duplicating in provider_config.json,
        # and ensure api_key is NEVER written into provider_config.json.
        if effective_api_base is not None:
            merged_opts.pop("api_base", None)
        merged_opts.pop("api_key", None)

        effective_provider_cfg: Path | None = None
        if merged_opts:
            cfg_out = run_dir / "provider_config.json"
            cfg_out.write_text(json.dumps(merged_opts, indent=2) + "\n", encoding="utf-8")
            effective_provider_cfg = cfg_out
        elif provider_cfg_path is not None and not req.provider_options and effective_api_base is None:
            effective_provider_cfg = provider_cfg_path

        cleaned_api_key, ephemeral_key_env_var = self._resolve_ephemeral_api_key_env(
            raw_api_key=req.api_key,
            preset=effective_preset,
            model=effective_model,
        )

        cmd: list[str] = [
            sys.executable,
            "-m",
            "cognate_reconstruction.cli",
            "infer",
            "--mode",
            "blind-workspace",
            "--ui-trace",
            "--input",
            str(effective_input),
            "--output",
            str(run_dir / "reconstruction_result.json"),
            "--checkpoint",
            str(run_dir / "checkpoint.json"),
            "--model",
            effective_model,
            "--hierarchical-threshold",
            str(req.hierarchical_threshold),
        ]
        if effective_preset is not None and effective_preset in VALID_CLI_INFER_PRESETS:
            cmd.extend(["--preset", effective_preset])
        if effective_api_base is not None:
            cmd.extend(["--api-base", effective_api_base])
        # cli.py auto-reads GEMINI/OPENAI/ANTHROPIC/UNSLOTH_STUDIO env vars for their
        # presets, while lm-studio and custom (preset=None) need --api-key-env NAME.
        if ephemeral_key_env_var is not None and effective_preset not in (
            "gemini",
            "openai",
            "anthropic",
            "unsloth-studio",
        ):
            cmd.extend(["--api-key-env", ephemeral_key_env_var])
        if req.include_paradigms:
            cmd.append("--include-paradigms")
        else:
            cmd.append("--no-include-paradigms")
        if req.enable_ask_linguist:
            cmd.extend(
                [
                    "--enable-ask-linguist",
                    "--max-ask-linguist-calls",
                    str(req.max_ask_linguist_calls),
                ]
            )
        if effective_provider_cfg is not None:
            cmd.extend(["--provider-config", str(effective_provider_cfg)])
        if req.reasoning_effort:
            cmd.extend(["--reasoning-effort", req.reasoning_effort])
        if req.reasoning_history:
            cmd.extend(["--reasoning-history", req.reasoning_history])
        if req.max_turns is not None:
            cmd.extend(["--max-turns", str(req.max_turns)])
        if req.max_tool_calls is not None:
            cmd.extend(["--max-tool-calls", str(req.max_tool_calls)])
        if req.max_cost_usd is not None:
            cmd.extend(["--max-total-cost-usd", str(req.max_cost_usd)])
        if req.max_run_seconds is not None:
            cmd.extend(["--max-run-seconds", str(req.max_run_seconds)])

        stdout_log = (run_dir / "subprocess.stdout.log").open("wb")
        stderr_log = (run_dir / "subprocess.stderr.log").open("wb")
        popen_kwargs: dict[str, Any] = {
            "stdout": stdout_log,
            "stderr": stderr_log,
            "start_new_session": True,
            "close_fds": True,
        }
        if cleaned_api_key is not None and ephemeral_key_env_var is not None:
            sub_env = dict(os.environ)
            sub_env[ephemeral_key_env_var] = cleaned_api_key
            popen_kwargs["env"] = sub_env
        try:
            proc = self._popen_factory(cmd, **popen_kwargs)
        finally:
            stdout_log.close()
            stderr_log.close()

        pid = int(proc.pid)
        (run_dir / "run.pid").write_text(f"{pid}\n", encoding="utf-8")
        self._track_and_reap_process(proc, pid, run_dir)

        # Ephemeral api_key is strictly excluded from .ui_launched.json, logs, and preview.
        launch_meta = {
            "launched_by": "cognate_ui",
            "created_utc": _utc_now_iso(),
            "pid": pid,
            "model": effective_model,
            "preset": effective_preset,
            "api_base": effective_api_base,
            "dataset_path": str(effective_input),
            "include_paradigms": req.include_paradigms,
            "enable_ask_linguist": req.enable_ask_linguist,
            "max_ask_linguist_calls": req.max_ask_linguist_calls,
            "hierarchical_threshold": req.hierarchical_threshold,
            "command_preview": cmd,
        }
        (run_dir / ".ui_launched.json").write_text(
            json.dumps(launch_meta, indent=2) + "\n", encoding="utf-8"
        )

        # Resolve assigned run_id from discovery map
        run_map = self._discover_run_map()
        assigned_id = next(
            (rid for rid, rpath in run_map.items() if rpath == run_dir),
            run_dir.name,
        )
        return CreateRunResponse(
            run_id=assigned_id,
            run_dir=str(run_dir),
            pid=pid,
            command_preview=cmd,
            status="live",
        )

    def resume_from_checkpoint(
        self,
        run_id: str,
        req: ResumeCheckpointRequest | None = None,
    ) -> ResumeCheckpointResponse:
        """Resume a crashed or stopped UI-launched run in-place from its ``checkpoint.json``."""
        effective_req = req or ResumeCheckpointRequest()
        with self._lock:
            run_dir = self.resolve_run_dir(run_id)
            summary, liveness, _ = self._inspect_run_state(run_id, run_dir)

            if (
                summary.status in ("live", "waiting", "paused", "finalized")
                or liveness.pid_alive
            ):
                raise InterventionConflictError(
                    f"Run {run_id!r} cannot be resumed from checkpoint while status is {summary.status!r}."
                )

            cp_path = run_dir / "checkpoint.json"
            if not cp_path.is_file():
                raise FileNotFoundError(
                    f"Checkpoint not found for run {run_id!r}; cannot resume from checkpoint."
                )

            ui_meta = _read_json_if_exists(run_dir / ".ui_launched.json")
            raw_cmd = ui_meta.get("command_preview") if ui_meta is not None else None
            if (
                ui_meta is None
                or not isinstance(raw_cmd, list)
                or len(raw_cmd) < 2
                or not all(isinstance(arg, str) and bool(arg) for arg in raw_cmd)
            ):
                raise ValueError(
                    f"Run {run_id!r} cannot be resumed in-place: only UI-launched runs with "
                    "saved launch metadata (.ui_launched.json with a valid command_preview) "
                    "can be resumed from checkpoint."
                )

            cached = self.replay_cache.get_or_load(cp_path)
            cp_session = (
                cached.checkpoint.workspace_session
                if (cached is not None and cached.checkpoint.workspace_session is not None)
                else None
            )
            if cp_session is None:
                cp_obj, _ = load_checkpoint_atomic(cp_path)
                cp_session = (
                    cp_obj.workspace_session
                    if (cp_obj is not None and cp_obj.workspace_session is not None)
                    else None
                )
            if cp_session is None:
                raise ValueError(
                    f"Checkpoint for run {run_id!r} does not contain a resumable blind-workspace session."
                )
            if cp_session.finalized:
                raise InterventionConflictError(
                    f"Run {run_id!r} is already finalized in checkpoint.json and cannot be resumed."
                )

            resumed_from_rev = int(cp_session.latest_snapshot.rev)
            inbox_offset = max(0, int(getattr(cp_session, "inbox_offset", 0) or 0))

            # 1. Sanitize unread inbox tail safely (bytes 0..inbox_offset stay 100% untouched).
            _sanitize_unread_inbox_tail(
                run_dir / "interventions_inbox.jsonl", inbox_offset
            )

            # 2. Rotate old non-empty subprocess logs & unlink stale .exit_status.json.
            _rotate_subprocess_logs(run_dir)
            exit_status_path = run_dir / ".exit_status.json"
            if exit_status_path.is_file():
                try:
                    exit_status_path.unlink()
                except OSError:
                    pass

            # 3. Resolve preset/model & ephemeral api_key strictly for child env (never written to disk).
            raw_preset = ui_meta.get("preset")
            effective_preset: ProviderPreset | None = (
                raw_preset
                if isinstance(raw_preset, str) and raw_preset in PROVIDER_SPECS
                else None
            )
            raw_model = ui_meta.get("model")
            effective_model = raw_model.strip() if isinstance(raw_model, str) else ""
            if not effective_model:
                for i, tok in enumerate(raw_cmd):
                    if tok == "--model" and i + 1 < len(raw_cmd):
                        effective_model = raw_cmd[i + 1].strip()
                        break
                    if tok.startswith("--model="):
                        effective_model = tok.split("=", 1)[1].strip()
                        break

            cleaned_api_key, ephemeral_key_env_var = self._resolve_ephemeral_api_key_env(
                raw_api_key=effective_req.api_key,
                preset=effective_preset,
                model=effective_model,
            )

            # 4. Build resume command from saved command_preview.
            cmd = _build_resume_command(
                raw_cmd,
                resume_max_turns=effective_req.resume_max_turns,
                resume_max_tool_calls=effective_req.resume_max_tool_calls,
                ephemeral_key_env_var=ephemeral_key_env_var,
                effective_preset=effective_preset,
            )

            # 5. Spawn detached subprocess with fresh log handles.
            stdout_log = (run_dir / "subprocess.stdout.log").open("wb")
            stderr_log = (run_dir / "subprocess.stderr.log").open("wb")
            popen_kwargs: dict[str, Any] = {
                "stdout": stdout_log,
                "stderr": stderr_log,
                "start_new_session": True,
                "close_fds": True,
            }
            if cleaned_api_key is not None and ephemeral_key_env_var is not None:
                sub_env = dict(os.environ)
                sub_env[ephemeral_key_env_var] = cleaned_api_key
                popen_kwargs["env"] = sub_env
            try:
                proc = self._popen_factory(cmd, **popen_kwargs)
            finally:
                stdout_log.close()
                stderr_log.close()

            pid = int(proc.pid)
            (run_dir / "run.pid").write_text(f"{pid}\n", encoding="utf-8")
            self._track_and_reap_process(proc, pid, run_dir)

            # 6. Atomically update .ui_launched.json (strictly excluding api_key).
            prev_count = ui_meta.get("resume_count")
            resume_count = (
                int(prev_count)
                if isinstance(prev_count, int)
                and not isinstance(prev_count, bool)
                and prev_count >= 0
                else 0
            ) + 1
            updated_meta = dict(ui_meta)
            updated_meta.pop("api_key", None)
            updated_meta["pid"] = pid
            updated_meta["resumed_utc"] = _utc_now_iso()
            updated_meta["resume_count"] = resume_count
            updated_meta["command_preview"] = cmd
            tmp_meta = run_dir / f".ui_launched.{uuid.uuid4().hex}.tmp"
            tmp_meta.write_text(
                json.dumps(updated_meta, indent=2) + "\n", encoding="utf-8"
            )
            os.replace(tmp_meta, run_dir / ".ui_launched.json")

            return ResumeCheckpointResponse(
                run_id=run_id,
                run_dir=str(run_dir),
                pid=pid,
                resumed_from_rev=resumed_from_rev,
                command_preview=cmd,
                status="live",
            )

    # ------------------------------------------------------------------
    # Mid-Run Steering, Queue Edit/Cancel, Focus & Lifecycle Controls
    # ------------------------------------------------------------------

    def enqueue_intervention(
        self,
        run_id: str,
        req: EnqueueInterventionRequest,
    ) -> InterventionActionResponse:
        run_dir, _, liveness = self._assert_writable(run_id)
        cleaned = req.text.strip()
        if not cleaned:
            raise ValueError("Intervention text must not be empty.")
        inbox_path = run_dir / "interventions_inbox.jsonl"
        msg_id = f"ui_{uuid.uuid4().hex[:10]}"
        ts = _utc_now_iso()
        record: dict[str, Any] = {
            "intervention_id": msg_id,
            "timestamp_utc": ts,
            "source": "web_ui",
            "text": cleaned,
            "pause_after_delivery": bool(req.pause_after_delivery),
        }
        if req.subsession_id:
            record["subsession_id"] = req.subsession_id
        if req.resume_if_paused:
            record["resume"] = True
        inbox_size = _append_jsonl_atomic(inbox_path, record)
        if req.resume_if_paused:
            resume_rec: dict[str, Any] = {"action": "resume"}
            if req.subsession_id:
                resume_rec["subsession_id"] = req.subsession_id
            inbox_size = _append_jsonl_atomic(inbox_path, resume_rec)
        warning = (
            "Inbox not acknowledged — external CLI process may not be polling interventions_inbox.jsonl"
            if liveness.inbox_unacknowledged
            else None
        )
        return InterventionActionResponse(
            ok=True,
            intervention=QueuedInterventionDTO(
                intervention_id=msg_id,
                timestamp_utc=ts,
                source="web_ui",
                text=cleaned,
                pause_after_delivery=bool(req.pause_after_delivery),
                subsession_id=req.subsession_id,
                status="queued",
            ),
            inbox_size_bytes=inbox_size,
            warning=warning,
        )

    def edit_intervention(
        self,
        run_id: str,
        msg_id: str,
        req: EditInterventionRequest,
    ) -> InterventionActionResponse:
        run_dir, _, liveness = self._assert_writable(run_id)
        detail = self.get_run_detail(run_id)
        delivered_ids = {m.intervention_id for m in detail.delivered_interventions}
        if msg_id in delivered_ids:
            raise InterventionConflictError(
                f"Intervention {msg_id!r} was already delivered and cannot be edited."
            )
        queued_match = next(
            (m for m in detail.queued_interventions if m.intervention_id == msg_id),
            None,
        )
        if queued_match is None:
            raise InterventionConflictError(
                f"Intervention {msg_id!r} is no longer pending (already drained or cancelled)."
            )
        cleaned = req.text.strip()
        if not cleaned:
            raise ValueError("Edited intervention text must not be empty.")
        inbox_path = run_dir / "interventions_inbox.jsonl"
        record: dict[str, Any] = {
            "action": "edit_pending",
            "intervention_id": msg_id,
            "text": cleaned,
        }
        if req.pause_after_delivery is not None:
            record["pause_after_delivery"] = bool(req.pause_after_delivery)
        if req.subsession_id or queued_match.subsession_id:
            record["subsession_id"] = req.subsession_id or queued_match.subsession_id
        inbox_size = _append_jsonl_atomic(inbox_path, record)
        updated = queued_match.model_copy(
            update={
                "text": cleaned,
                "pause_after_delivery": (
                    bool(req.pause_after_delivery)
                    if req.pause_after_delivery is not None
                    else queued_match.pause_after_delivery
                ),
            }
        )
        warning = (
            "Inbox not acknowledged — external CLI process may not be polling interventions_inbox.jsonl"
            if liveness.inbox_unacknowledged
            else None
        )
        return InterventionActionResponse(
            ok=True,
            intervention=updated,
            inbox_size_bytes=inbox_size,
            warning=warning,
        )

    def cancel_intervention(
        self,
        run_id: str,
        msg_id: str,
        *,
        subsession_id: str | None = None,
    ) -> InterventionActionResponse:
        run_dir, _, liveness = self._assert_writable(run_id)
        detail = self.get_run_detail(run_id)
        delivered_ids = {m.intervention_id for m in detail.delivered_interventions}
        if msg_id in delivered_ids:
            raise InterventionConflictError(
                f"Intervention {msg_id!r} was already delivered and cannot be cancelled."
            )
        queued_match = next(
            (m for m in detail.queued_interventions if m.intervention_id == msg_id),
            None,
        )
        if queued_match is None:
            raise InterventionConflictError(
                f"Intervention {msg_id!r} is no longer pending (already drained or cancelled)."
            )
        inbox_path = run_dir / "interventions_inbox.jsonl"
        record: dict[str, Any] = {
            "action": "cancel_pending",
            "intervention_id": msg_id,
        }
        if subsession_id or queued_match.subsession_id:
            record["subsession_id"] = subsession_id or queued_match.subsession_id
        inbox_size = _append_jsonl_atomic(inbox_path, record)
        cancelled = queued_match.model_copy(update={"status": "cancelled"})
        warning = (
            "Inbox not acknowledged — external CLI process may not be polling interventions_inbox.jsonl"
            if liveness.inbox_unacknowledged
            else None
        )
        return InterventionActionResponse(
            ok=True,
            intervention=cancelled,
            inbox_size_bytes=inbox_size,
            warning=warning,
        )

    def submit_ask_linguist_answer(
        self,
        run_id: str,
        req: AskLinguistAnswerRequest,
    ) -> LifecycleControlResponse:
        run_dir, _, liveness = self._assert_writable(run_id)
        cleaned = req.text.strip()
        if not cleaned:
            raise ValueError("ask_linguist answer text must not be empty.")
        inbox_path = run_dir / "interventions_inbox.jsonl"
        record: dict[str, Any] = {
            "action": "ask_linguist_answer",
            "text": cleaned,
            "selected_option_index": req.selected_option_index,
            "timestamp_utc": _utc_now_iso(),
        }
        if req.subsession_id:
            record["subsession_id"] = req.subsession_id
        inbox_size = _append_jsonl_atomic(inbox_path, record)
        return LifecycleControlResponse(
            ok=True,
            action="ask_linguist_answer",
            run_id=run_id,
            inbox_size_bytes=inbox_size,
            warning=(
                "Inbox not acknowledged — external CLI process may not be polling interventions_inbox.jsonl"
                if liveness.inbox_unacknowledged
                else None
            ),
        )

    def request_focus_shift(
        self,
        run_id: str,
        req: FocusShiftRequest,
    ) -> LifecycleControlResponse:
        run_dir, _, liveness = self._assert_writable(run_id)
        unique_nodes = list(
            dict.fromkeys(str(n).strip() for n in req.node_ids if str(n).strip())
        )
        if not (1 <= len(unique_nodes) <= 4):
            raise ValueError("focus_shift requires 1..4 unique non-empty node IDs.")
        inbox_path = run_dir / "interventions_inbox.jsonl"
        record: dict[str, Any] = {
            "action": "focus_shift",
            "node_ids": unique_nodes,
        }
        if req.subsession_id:
            record["subsession_id"] = req.subsession_id
        inbox_size = _append_jsonl_atomic(inbox_path, record)
        return LifecycleControlResponse(
            ok=True,
            action="focus_shift",
            run_id=run_id,
            inbox_size_bytes=inbox_size,
            warning=(
                "Inbox not acknowledged — external CLI process may not be polling interventions_inbox.jsonl"
                if liveness.inbox_unacknowledged
                else None
            ),
        )

    def send_lifecycle_action(
        self,
        run_id: str,
        action: str,
        *,
        subsession_id: str | None = None,
        force: bool = False,
    ) -> LifecycleControlResponse:
        if action not in ("pause", "resume", "stop"):
            raise ValueError(f"Unsupported lifecycle action: {action!r}")
        run_dir, summary, liveness = self._assert_writable(run_id)
        inbox_path = run_dir / "interventions_inbox.jsonl"

        if action == "stop":
            pid = liveness.pid
            alive, rc = self._check_pid_alive(pid)
            if not alive:
                if pid is not None and rc is not None:
                    self._write_exit_status(
                        run_dir, pid=pid, exit_code=rc, forced_stop=False
                    )
                _, fresh_liveness, _ = self._inspect_run_state(run_id, run_dir)
                return LifecycleControlResponse(
                    ok=True,
                    action="stop",
                    run_id=run_id,
                    inbox_size_bytes=fresh_liveness.inbox_size_bytes,
                    status=fresh_liveness.status,
                    pid_terminated=False,
                    warning=(
                        f"Process (PID {pid}) had already exited ({fresh_liveness.status})."
                        if pid is not None
                        else "No active subprocess running."
                    ),
                )

            if force:
                if pid is None or pid == os.getpid():
                    raise ValueError(
                        "Cannot force-stop: invalid or current server PID."
                    )
                record: dict[str, Any] = {"action": "stop", "force": True}
                if subsession_id:
                    record["subsession_id"] = subsession_id
                inbox_size = _append_jsonl_atomic(inbox_path, record)

                terminated = False
                try:
                    os.killpg(pid, signal.SIGTERM)
                    terminated = True
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        os.kill(pid, signal.SIGTERM)
                        terminated = True
                    except (ProcessLookupError, OSError):
                        terminated = False

                # Wait briefly (up to 1.0s) for clean termination & reap
                deadline = time.monotonic() + 1.0
                final_rc: int | None = None
                while time.monotonic() < deadline:
                    still_alive, polled_rc = self._check_pid_alive(pid)
                    if not still_alive:
                        final_rc = polled_rc
                        break
                    time.sleep(0.05)
                self._write_exit_status(
                    run_dir,
                    pid=pid,
                    exit_code=(final_rc if final_rc is not None else -int(signal.SIGTERM)),
                    forced_stop=True,
                )
                _, fresh_liveness, _ = self._inspect_run_state(run_id, run_dir)
                return LifecycleControlResponse(
                    ok=True,
                    action="stop",
                    run_id=run_id,
                    inbox_size_bytes=inbox_size,
                    status=fresh_liveness.status,
                    pid_terminated=terminated,
                    warning=(
                        "Force-stopped subprocess via SIGTERM."
                        if terminated
                        else None
                    ),
                )

        record = {"action": action}
        if subsession_id:
            record["subsession_id"] = subsession_id
        inbox_size = _append_jsonl_atomic(inbox_path, record)
        return LifecycleControlResponse(
            ok=True,
            action=action,  # type: ignore[arg-type]
            run_id=run_id,
            inbox_size_bytes=inbox_size,
            status=liveness.status,
            pid_terminated=False,
            warning=(
                "Inbox not acknowledged — external CLI process may not be polling interventions_inbox.jsonl"
                if liveness.inbox_unacknowledged
                else None
            ),
        )


__all__ = [
    "ALLOWLISTED_ARTIFACT_FILES",
    "ExternalRunReadOnlyError",
    "InterventionConflictError",
    "RunManager",
    "RunNotFoundError",
    "VALID_CLI_INFER_PRESETS",
    "snapshot_to_newick",
]
